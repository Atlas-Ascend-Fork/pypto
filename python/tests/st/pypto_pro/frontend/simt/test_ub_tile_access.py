# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""End-to-end tests for SIMT UB Tile access, runtime Valid Shape, and dynamic UB inference."""

import os

import pypto_pro.language as pl
import pytest
import torch

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"
TILE_ROWS = 8
TILE_COLS = 64
VALID_ROWS = 6
VALID_COLS = 37
THREADS = 256
TILE_BYTES = TILE_ROWS * TILE_COLS * 4
MIXED_ELEMENTS = 1024
MIXED_THREADS = 1024
MIXED_TILE_BYTES = MIXED_ELEMENTS * 4
MIXED_TILE_HIGH_WATER = 24 * 1024

@pl.vector_function(mode="simt", max_threads=THREADS)
def ub_tile_add(
    dst,
    src,
    delta,
):
    tid = pl.simt.linear_thread_idx()
    rows = src.valid_shape[0]
    cols = src.valid_shape[1]
    row = tid // cols
    col = tid % cols
    if row < rows:
        dst[row, col] = src[row, col] + delta

@pl.jit(auto_mutex=True)
def simt_ub_tile_access(
    x: pl.Tensor[[VALID_ROWS, VALID_COLS], pl.DT_FP32],
    out: pl.Tensor[[VALID_ROWS, VALID_COLS], pl.DT_FP32],
    valid_rows: pl.DT_UINT32,
    valid_cols: pl.DT_UINT32,
    delta: pl.DT_FP32,
):
    tile_type = pl.TileType(
        shape=[TILE_ROWS, TILE_COLS],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    src_group = pl.make_tile_group(
        type=tile_type,
        addrs=0,
        mutex_ids="auto",
        depth=1,
    )
    src = src_group.current()
    dst_group = pl.make_tile_group(
        type=tile_type,
        addrs=2048,
        mutex_ids="auto",
        depth=1,
    )
    dst = dst_group.current()
    with pl.section_vector():
        pl.set_validshape(src, [valid_rows, valid_cols])
        pl.set_validshape(dst, [valid_rows, valid_cols])
        pl.load(src, x, [0, 0])
        ub_tile_add[THREADS](dst, src, delta)
        pl.store(out, dst, [0, 0])

@pytest.mark.soc("950", "960")
@pytest.mark.parametrize(("valid_rows", "valid_cols"), [(1, 1), (VALID_ROWS, VALID_COLS)])
def test_ub_tile_access(valid_rows, valid_cols):
    torch.npu.set_device(ST_DEVICE)

    delta = 0.75
    sentinel = -7.0
    x = torch.arange(VALID_ROWS * VALID_COLS, dtype=torch.float32).reshape(VALID_ROWS, VALID_COLS).to(ST_DEVICE)
    out = torch.full_like(x, sentinel)

    simt_ub_tile_access(x, out, valid_rows, valid_cols, delta)
    torch.npu.synchronize()

    expected = torch.full((VALID_ROWS, VALID_COLS), sentinel, dtype=torch.float32)
    expected[:valid_rows, :valid_cols] = x.cpu()[:valid_rows, :valid_cols] + delta
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

# -----------------------------------------------------------------------------------------------------------

@pl.vector_function(mode="simt")
def _read_last_row(data, col):
    return data[data.shape[0] - 1, col]


@pl.vector_function(mode="simt", max_threads=THREADS)
def _copy_last_row(src, dst):
    col = pl.simt.linear_thread_idx()
    if col < src.shape[1]:
        dst[1, col] = _read_last_row(src, col)


@pl.jit
def _mixed_dynamic_gm(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT32],
    out: pl.Tensor[[2, pl.DYNAMIC], pl.DT_INT32],
):
    with pl.section_vector():
        _copy_last_row[THREADS](x, out)


@pytest.mark.soc("950", "960")
def test_simt_dynamic_tensor_last_row():
    torch.npu.set_device(ST_DEVICE)
    for rows, cols in ((1, 1), (2, 17), (5, 65), (3, THREADS + 1)):
        x = torch.arange(rows * cols, dtype=torch.int32).reshape(rows, cols)
        expected = torch.full((2, cols + 3), -1, dtype=torch.int32)
        out = expected.to(ST_DEVICE)
        _mixed_dynamic_gm[1](x.to(ST_DEVICE), out)
        torch.npu.synchronize()

        count = min(cols, THREADS)
        expected[1, :count] = x[-1, :count]
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pl.vector_function(mode="simt", max_threads=1)
def _probe_tile_storage(x, tile, flat, out):
    flat[0, 81] = -1
    tile[1, 17] = x[1, 17]
    out[0] = flat[0, 81]
    flat[0, 81] = x[2, 3]
    out[1] = tile[1, 17]


@pytest.mark.soc("950", "960")
@pytest.mark.parametrize("layout", [pl.DN, pl.NZ])
def test_simt_nz_tensor_coordinates_and_raw_tile_storage(layout):
    @pl.jit(auto_mutex=False, name=f"simt_raw_tile_{layout.name}")
    def kernel(x: pl.Tensor[[32, pl.DYNAMIC], pl.DT_INT32, pl.NZ], out: pl.Tensor[[2], pl.DT_INT32]):
        tile = pl.make_tile(pl.TileType(shape=[32, 64], dtype=pl.DT_INT32, layout=layout), addr=0)
        # Alias the same UB storage to check the physical offset 1 * 64 + 17 in both directions.
        flat = pl.make_tile(pl.TileType(shape=[1, 2048], dtype=pl.DT_INT32), addr=0)
        with pl.section_vector():
            _probe_tile_storage[1](x, tile, flat, out)

    torch.npu.set_device(ST_DEVICE)
    for cols in (32, 64):
        data = torch.arange(32 * cols, dtype=torch.int32).reshape(32, cols)
        # Pack GM as NZ while retaining the logical shape passed to the kernel.
        packed = data.view(32, cols // 8, 8).transpose(0, 1).contiguous().view_as(data)
        out = torch.full((2,), -1, dtype=torch.int32, device=ST_DEVICE)
        kernel[1](packed.to(ST_DEVICE), out)
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), data[[1, 2], [17, 3]], rtol=0, atol=0)


@pl.vector_function(mode="simt")
def _probe_valid_tile(tile, flat, out):
    # Guard the location that would be written if valid columns were used as the pitch.
    guard = tile.valid_shape[1] + 17
    flat[0, guard] = -7
    flat[0, 81] = -1
    tile[1, 17] = 42
    out[0] = pl.simt.cast(tile.valid_shape[0], pl.DT_INT32)
    out[1] = pl.simt.cast(tile.valid_shape[1], pl.DT_INT32)
    out[2] = flat[0, 81]
    out[3] = flat[0, guard]


@pl.vector_function(mode="simt", max_threads=1)
def _valid_tile_entry(tile, flat, out):
    _probe_valid_tile(tile, flat, out)


@pytest.mark.soc("950", "960")
@pytest.mark.parametrize("layout", [pl.DN, pl.NZ])
def test_simt_dynamic_valid_shape_preserves_tile_pitch(layout):
    @pl.jit(auto_mutex=False, name=f"simt_valid_tile_{layout.name}")
    def kernel(out: pl.Tensor[[4], pl.DT_INT32], rows: pl.DT_UINT32, cols: pl.DT_UINT32):
        tile_type = pl.TileType(shape=[32, 64], dtype=pl.DT_INT32, layout=layout, valid_shape=[-1, -1])
        tile = pl.make_tile(tile_type, addr=0)
        flat = pl.make_tile(pl.TileType(shape=[1, 2048], dtype=pl.DT_INT32), addr=0)
        with pl.section_vector():
            pl.set_validshape(tile, [rows, cols])
            _valid_tile_entry[1](tile, flat, out)

    torch.npu.set_device(ST_DEVICE)
    for rows, cols in ((16, 32), (32, 48)):
        out = torch.full((4,), -1, dtype=torch.int32, device=ST_DEVICE)
        kernel[1](out, rows, cols)
        torch.npu.synchronize()
        expected = torch.tensor([rows, cols, 42, -7], dtype=torch.int32)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pl.vector_function(mode="simt")
def _update_strided_views(src, dst):
    dst[1, 2] = src[1, 2]
    pl.simt.atomic_add(dst, [1, 1], src[1, 1])


@pl.vector_function(mode="simt", max_threads=1)
def _strided_entry(src, dst):
    _update_strided_views(src, dst)


@pl.jit
def _mixed_strided_views(
    x: pl.Tensor[[2, pl.DYNAMIC], pl.DT_INT32],
    out: pl.Tensor[[2, pl.DYNAMIC], pl.DT_INT32],
    step: pl.DT_INT64,
):
    with pl.section_vector():
        src = pl.tensor_view(x, [0, 1], [2, 3])
        dst = pl.make_tensor(out, [2, 3], [out.shape[1], step])
        _strided_entry[1](src, dst)


@pytest.mark.soc("950", "960")
def test_simt_strided_views_preserve_padding_across_helper_calls():
    torch.npu.set_device(ST_DEVICE)
    # The two views share a logical shape but have different physical pitches.
    for src_pitch, dst_pitch, step in ((7, 11, 2), (9, 13, 3)):
        x = torch.arange(2 * src_pitch, dtype=torch.int32).reshape(2, src_pitch)
        expected = torch.full((2, dst_pitch), -7, dtype=torch.int32)
        out = expected.to(ST_DEVICE)
        _mixed_strided_views[1](x.to(ST_DEVICE), out, step)
        torch.npu.synchronize()

        expected[1, 2 * step] = x[1, 3]
        expected[1, step] += x[1, 2]
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pl.vector_function(mode="simt")
def _update_dynamic_view(view, metadata):
    metadata[0] = view.shape[1]
    metadata[1] = view.stride[0]
    view[1, view.shape[1] - 1] = view[1, 0]


@pl.vector_function(mode="simt", max_threads=1)
def _dynamic_view_entry(view, metadata):
    _update_dynamic_view(view, metadata)


@pl.jit
def _mixed_dynamic_view(x: pl.Tensor[[2, pl.DYNAMIC], pl.DT_INT32], metadata: pl.Tensor[[2], pl.DT_INT64]):
    with pl.section_vector():
        view = pl.make_tensor(x, shape=[2, x.shape[1] - 1], stride=[x.shape[1], 1])
        _dynamic_view_entry[1](view, metadata)


@pytest.mark.soc("950", "960")
def test_simt_dynamic_view_preserves_explicit_row_stride():
    torch.npu.set_device(ST_DEVICE)
    for cols in (17, 33):
        expected = torch.arange(2 * (cols + 1), dtype=torch.int32).reshape(2, cols + 1)
        expected[:, -1] = -7
        data = expected.to(ST_DEVICE)
        metadata = torch.full((2,), -1, dtype=torch.int64, device=ST_DEVICE)
        _mixed_dynamic_view[1](data, metadata)
        torch.npu.synchronize()

        expected[1, cols - 1] = expected[1, 0]
        assert metadata.cpu().tolist() == [cols, cols + 1]
        torch.testing.assert_close(data.cpu(), expected, rtol=0, atol=0)


@pl.vector_function(mode="simt")
def _copy_to_tile(tile, data, index):
    row = index // tile.valid_shape[1]
    col = index % tile.valid_shape[1]
    if row < tile.valid_shape[0]:
        tile[row, col] = data[row, col]


@pl.vector_function(mode="simt", max_threads=THREADS)
def _dynamic_tile_vf(src, dst):
    _copy_to_tile(dst, src, pl.simt.linear_thread_idx())


@pl.jit(auto_mutex=True)
def _mixed_dynamic_tile(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    out: pl.Tensor[[TILE_ROWS, TILE_COLS], pl.DT_FP32],
):
    tile_type = pl.TileType(
        shape=[TILE_ROWS, TILE_COLS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]
    )
    group = pl.make_tile_group(type=tile_type, addrs=0, mutex_ids="auto", depth=1)
    dst = group.current()
    with pl.section_vector():
        pl.set_validshape(dst, [x.shape[0], x.shape[1] - 1])
        _dynamic_tile_vf[THREADS](x, dst)
        pl.store(out, dst, [0, 0])


@pytest.mark.soc("950", "960")
def test_simt_dynamic_tensor_and_tile_distinct_row_strides():
    torch.npu.set_device(ST_DEVICE)
    # GM pitch, valid columns and physical UB pitch are deliberately different.
    for rows, cols in ((2, 18), (6, 38)):
        x = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
        expected = torch.full((TILE_ROWS, TILE_COLS), -1.0, dtype=torch.float32)
        out = expected.to(ST_DEVICE)
        _mixed_dynamic_tile[1](x.to(ST_DEVICE), out)
        torch.npu.synchronize()

        expected[:rows, :cols - 1] = x[:, :-1]
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pl.vector_function(mode="simt", max_threads=MIXED_THREADS)
def copy_from_gm(src, out):
    tid = pl.simt.linear_thread_idx()
    out[0, tid] = src[0, tid]

@pl.jit(auto_mutex=True)
def mixed_simd_high_water_not_passed_to_simt(
    src: pl.Tensor[[1, MIXED_ELEMENTS], pl.DT_FP32],
    simd_out: pl.Tensor[[1, MIXED_ELEMENTS], pl.DT_FP32],
    simt_out: pl.Tensor[[1, MIXED_ELEMENTS], pl.DT_FP32],
):
    tile_type = pl.TileType(
        shape=[1, MIXED_ELEMENTS],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    scratch_group = pl.make_tile_group(
        type=tile_type,
        addrs=MIXED_TILE_HIGH_WATER - MIXED_TILE_BYTES,
        mutex_ids=[0],
    )
    scratch = scratch_group.current()
    with pl.section_vector():
        pl.load(scratch, src, [0, 0])
        pl.add(scratch, scratch, 0.0)
        pl.store(simd_out, scratch, [0, 0])
        copy_from_gm[MIXED_THREADS](src, simt_out)

@pytest.mark.soc("950", "960")
def test_mixed_kernel_infers_simd_tile_high_water_not_passed_to_simt():
    torch.npu.set_device(ST_DEVICE)

    src = torch.arange(MIXED_ELEMENTS, dtype=torch.float32).reshape(1, MIXED_ELEMENTS)
    src_device = src.to(ST_DEVICE)
    simd_out = torch.full_like(src_device, -1.0)
    simt_out = torch.full_like(src_device, -1.0)

    mixed_simd_high_water_not_passed_to_simt(src_device, simd_out, simt_out)
    torch.npu.synchronize()

    torch.testing.assert_close(simd_out.cpu(), src, rtol=0, atol=0)
    torch.testing.assert_close(simt_out.cpu(), src, rtol=0, atol=0)

# -----------------------------------------------------------------------------------------------------------

def make_mixed_large_tile(rows):
    @pl.jit(auto_mutex=True)
    def mixed_large_tile(
        src: pl.Tensor[[1, MIXED_ELEMENTS], pl.DT_FP32],
        out: pl.Tensor[[1, MIXED_ELEMENTS], pl.DT_FP32],
    ):
        # Declare the tile to exercise UB inference without accessing the high region.
        tile_type = pl.TileType(shape=[rows, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        _large_tile = pl.make_tile(tile_type, addr=0)
        with pl.section_vector():
            copy_from_gm[MIXED_THREADS](src, out)

    return mixed_large_tile

@pytest.mark.soc("950", "960")
def test_mixed_kernel_caps_dynamic_ub_for_large_tile():
    from pypto_pro.runtime.platform import NpuArch, get_platform_info

    torch.npu.set_device(ST_DEVICE)
    rows = {
        NpuArch.DAV_3510: 240,
        NpuArch.DAV_9201: 345,
    }[get_platform_info().arch]
    mixed_large_tile = make_mixed_large_tile(rows)

    expected = torch.arange(MIXED_ELEMENTS, dtype=torch.float32).reshape(1, MIXED_ELEMENTS)
    src = expected.to(ST_DEVICE)
    out = torch.full_like(src, -1.0)

    mixed_large_tile(src, out)
    torch.npu.synchronize()

    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
