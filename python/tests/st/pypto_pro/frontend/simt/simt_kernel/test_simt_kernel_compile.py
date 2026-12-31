# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Minimal SIMT kernel compilation smoke test and call-site syntax coverage."""

import os

import pypto_pro.language as pl
import pytest
import torch

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"


@pl.jit(mode="simt", max_threads=32)
def simt_kernel_int32_write_one(out: pl.Tensor[[1], pl.DT_INT32]):
    out[0] = 1


@pytest.mark.soc("950", "960")
def test_simt_kernel_int32_write_one():
    torch.npu.set_device(ST_DEVICE)
    out = torch.zeros(1, dtype=torch.int32, device=ST_DEVICE)
    simt_kernel_int32_write_one[1, 1](out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.ones(1, dtype=torch.int32), rtol=0, atol=0)


THREADS = 64


@pl.vector_function(mode="simt")
def _copy_dynamic_row(src, dst, row, col):
    if col < src.shape[1]:
        dst[row, col] = src[row, col] + pl.simt.cast(src.stride[0], pl.DT_INT32)


@pl.jit(mode="simt", max_threads=THREADS)
def simt_kernel_dynamic_copy(
    src: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT32],
    dst: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT32],
):
    row = pl.simt.block_idx().x
    col = pl.simt.thread_idx().x
    if row < src.shape[0]:
        _copy_dynamic_row(src, dst, row, col)


@pytest.mark.soc("950", "960")
def test_simt_kernel_dynamic_tensor_reuses_compiled_variant():
    torch.npu.set_device(ST_DEVICE)
    for rows, cols in ((3, 17), (5, 41)):
        data = torch.arange(rows * cols, dtype=torch.int32).reshape(rows, cols)
        src = data.to(ST_DEVICE)
        dst = torch.full_like(src, -1)
        simt_kernel_dynamic_copy[rows, THREADS](src, dst)
        torch.npu.synchronize()
        torch.testing.assert_close(dst.cpu(), data + cols, rtol=0, atol=0)
    assert len(simt_kernel_dynamic_copy._compiled_by_signature) == 1


@pl.vector_function(mode="simt")
def _copy_annotated_tail(data: pl.Tensor[[pl.STATIC, pl.DYNAMIC, ...], pl.DT_INT32]):
    data[0, 0, 0] = data[data.shape[0] - 1, data.shape[1] - 1, data.shape[2] - 1]


@pl.vector_function(mode="simt", max_threads=1)
def _annotated_entry(data: pl.Tensor[[2, pl.DYNAMIC, 8], pl.DT_INT32]):
    _copy_annotated_tail(data)


@pl.jit
def _mixed_annotated_tensors(
    x: pl.Tensor[[2, pl.DYNAMIC, 8], pl.DT_INT32],
    y: pl.Tensor[[2, 32, 8], pl.DT_INT32],
):
    with pl.section_vector():
        _annotated_entry[1](x)
        _annotated_entry[1](y)


@pl.jit(mode="simt", max_threads=1)
def _simt_annotated_tensors(
    x: pl.Tensor[[pl.STATIC, pl.DYNAMIC, ...], pl.DT_INT32],
    y: pl.Tensor[[2, 32, 8], pl.DT_INT32],
):
    _copy_annotated_tail(x)
    _copy_annotated_tail(y)


@pytest.mark.soc("950", "960")
@pytest.mark.parametrize("pure_simt", [False, True], ids=["vf", "kernel"])
def test_simt_annotated_helper_accepts_dynamic_and_static_tensors(pure_simt):
    torch.npu.set_device(ST_DEVICE)
    for rows in (17, 33):
        x = torch.arange(2 * rows * 8, dtype=torch.int32).reshape(2, rows, 8)
        y = -torch.arange(2 * 32 * 8, dtype=torch.int32).reshape(2, 32, 8)
        x_device, y_device = x.to(ST_DEVICE), y.to(ST_DEVICE)
        if pure_simt:
            _simt_annotated_tensors[1, 1](x_device, y_device)
        else:
            _mixed_annotated_tensors[1](x_device, y_device)
        torch.npu.synchronize()

        x[0, 0, 0] = x[-1, -1, -1]
        y[0, 0, 0] = y[-1, -1, -1]
        torch.testing.assert_close(x_device.cpu(), x, rtol=0, atol=0)
        torch.testing.assert_close(y_device.cpu(), y, rtol=0, atol=0)


@pl.vector_function(mode="simt")
def _update_channel_first(x, y):
    x[1, 1, 1, 2] = y[1, 2, 3, y.shape[3] - 1, y.shape[4] - 1]
    y[1, 1, 2, 2, 3] = x[1, 2, x.shape[2] - 1, x.shape[3] - 1]
    x[0, 0, 0, 0] = pl.simt.cast(x.stride[0], pl.DT_INT32)
    y[0, 0, 0, 0, 0] = pl.simt.cast(y.stride[0], pl.DT_INT32)


@pl.vector_function(mode="simt", max_threads=1)
def _channel_first_entry(x, y):
    _update_channel_first(x, y)


@pl.jit
def _mixed_channel_first(
    x: pl.Tensor[[2, 3, pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT32, pl.NCHW],
    y: pl.Tensor[[2, 3, 4, pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT32, pl.NCDHW],
):
    with pl.section_vector():
        _channel_first_entry[1](x, y)


@pl.jit(mode="simt", max_threads=1)
def _simt_channel_first(
    x: pl.Tensor[[2, 3, pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT32, pl.NCHW],
    y: pl.Tensor[[2, 3, 4, pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT32, pl.NCDHW],
):
    _update_channel_first(x, y)


@pytest.mark.soc("950", "960")
@pytest.mark.parametrize("pure_simt", [False, True], ids=["vf", "kernel"])
def test_simt_dynamic_nchw_and_ncdhw_coordinates(pure_simt):
    torch.npu.set_device(ST_DEVICE)
    for h, w in ((5, 7), (9, 11)):
        # Swap H and W in the second input so each parameter needs its own metadata.
        x = torch.arange(2 * 3 * h * w, dtype=torch.int32).reshape(2, 3, h, w)
        y = -torch.arange(2 * 3 * 4 * w * h, dtype=torch.int32).reshape(2, 3, 4, w, h)
        x_device, y_device = x.to(ST_DEVICE), y.to(ST_DEVICE)
        if pure_simt:
            _simt_channel_first[1, 1](x_device, y_device)
        else:
            _mixed_channel_first[1](x_device, y_device)
        torch.npu.synchronize()

        x[1, 1, 1, 2] = y[1, 2, 3, -1, -1]
        y[1, 1, 2, 2, 3] = x[1, 2, -1, -1]
        x[0, 0, 0, 0] = x.stride(0)
        y[0, 0, 0, 0, 0] = y.stride(0)
        torch.testing.assert_close(x_device.cpu(), x, rtol=0, atol=0)
        torch.testing.assert_close(y_device.cpu(), y, rtol=0, atol=0)


@pl.jit(mode="simt", max_threads=32)
def simt_kernel_nz_update(x: pl.Tensor[[2, pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT32, pl.NZ]):
    col = pl.simt.thread_idx().x
    if col < x.shape[2]:
        pl.simt.atomic_add(x, [1, 1, col], x[0, 2, col])


@pytest.mark.soc("950", "960")
def test_simt_kernel_nz_update_preserves_batch_padding():
    torch.npu.set_device(ST_DEVICE)
    for rows, cols in ((17, 19), (48, 32)):
        # INT32 NZ storage is [batch, column panel, padded row, lane] with C0 = 8.
        panels = (cols + 7) // 8
        padded_rows = (rows + 15) // 16 * 16
        expected = torch.arange(2 * panels * padded_rows * 8, dtype=torch.int32).view(2, panels, padded_rows, 8)
        storage = expected.flatten().to(ST_DEVICE)
        x = storage[:2 * rows * cols].view(2, rows, cols)
        simt_kernel_nz_update[1, 32](x)
        torch.npu.synchronize()
        for col in range(cols):
            expected[1, col // 8, 1, col % 8] += expected[0, col // 8, 2, col % 8]
        torch.testing.assert_close(storage.cpu(), expected.flatten(), rtol=0, atol=0)


@pl.vector_function(mode="simt")
def _scale_store(dst, src, index: pl.DT_UINT32, scale: pl.DT_FP32):
    dst[0, index] = src[0, index] * scale


@pl.vector_function(mode="simt", max_threads=THREADS)
def _scale_store_entry(dst_positional, dst_keyword, src, scale: pl.DT_FP32):
    tid = pl.simt.linear_thread_idx()
    _scale_store(dst_positional, src, tid, scale)
    _scale_store(scale=scale, src=src, index=tid, dst=dst_keyword)


@pl.jit(auto_mutex=True)
def simt_kernel_keyword_call(
    x: pl.Tensor[[1, THREADS], pl.DT_FP32],
    positional: pl.Tensor[[1, THREADS], pl.DT_FP32],
    keyword: pl.Tensor[[1, THREADS], pl.DT_FP32],
    scale: pl.DT_FP32,
):
    tile_type = pl.TileType(shape=[1, THREADS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    src_group = pl.make_tile_group(type=tile_type, addrs=0, mutex_ids="auto", depth=1)
    positional_group = pl.make_tile_group(type=tile_type, addrs=1024, mutex_ids="auto", depth=1)
    keyword_group = pl.make_tile_group(type=tile_type, addrs=2048, mutex_ids="auto", depth=1)
    with pl.section_vector():
        src = src_group.current()
        positional_tile = positional_group.current()
        keyword_tile = keyword_group.current()
        pl.load(src, x, [0, 0])
        _scale_store_entry[THREADS](
            dst_keyword=keyword_tile,
            scale=scale,
            src=src,
            dst_positional=positional_tile,
        )
        pl.store(positional, positional_tile, [0, 0])
        pl.store(keyword, keyword_tile, [0, 0])


@pytest.mark.soc("950", "960")
def test_simt_kernel_keyword_arguments_and_inferred_dtypes():
    torch.npu.set_device(ST_DEVICE)
    scale = 2.5
    x = torch.arange(THREADS, dtype=torch.float32).reshape(1, THREADS).to(ST_DEVICE)
    positional = torch.full_like(x, -1.0)
    keyword = torch.full_like(x, -1.0)
    simt_kernel_keyword_call(x, positional, keyword, scale)
    torch.npu.synchronize()

    expected = x.cpu() * scale
    torch.testing.assert_close(positional.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(keyword.cpu(), expected, rtol=0, atol=0)
