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
from pathlib import Path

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
    rows, expected_ub_kib = {
        NpuArch.DAV_3510: (240, 208),
        NpuArch.DAV_9201: (345, 336),
    }[get_platform_info().arch]
    mixed_large_tile = make_mixed_large_tile(rows)

    expected = torch.arange(MIXED_ELEMENTS, dtype=torch.float32).reshape(1, MIXED_ELEMENTS)
    src = expected.to(ST_DEVICE)
    out = torch.full_like(src, -1.0)

    mixed_large_tile(src, out)
    torch.npu.synchronize()

    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    compiled = mixed_large_tile._ensure_compiled((src, out))
    caller = (Path(compiled.build_dir) / "call_kernel.cpp").read_text(encoding="utf-8")
    assert "ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE" in caller
    assert f"pyptoLaunchAttr.value.dynUBufSize = {expected_ub_kib * 1024};" in caller
    assert "aclrtLaunchKernelWithHostArgs(" in caller
    assert "stream, &pyptoLaunchConfig, packedArgs" in caller
