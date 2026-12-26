#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""
Transform Operations Examples for PyPTO Pro

This file contains Pro transform operation examples.

Cases in this file:
- transpose
- cast
- view (basic and valid_shape)
- assemble (basic and different offsets/shapes)
- concat (basic, different dimensions, multiple tensors, different shapes)
- gather (flat-index API)
- scatter (flat-index API)

The test shapes use dimensions that are friendly to Pro tile alignment. The Tensor
examples use smaller shapes (for example transpose [2, 3] FP32); adjust the shapes here
only if the corresponding kernel implementation requires it.

Pro's pl.gather and pl.scatter use flat element indices and 2D Tiles. The outer tests
convert the Tensor-style dim-based indices to flat indices before launching the kernel.
The original 3D gather case is represented by a 2D dim=1 case.
"""

import argparse
import os
import sys

# PyPTO Pro examples target Ascend 950 and require Python 3.10+.
if sys.version_info < (3, 10):
    print(
        f"SKIP: {os.path.basename(__file__)} requires Python 3.10+ (pypto_pro); "
        f"current interpreter is {sys.version.split()[0]}"
    )
    raise SystemExit(0)

try:
    import pypto_pro.language as pl
except ImportError as exc:
    print(f"SKIP: pypto_pro is not available in this environment ({exc})")
    raise SystemExit(0)

try:
    import torch
    import torch_npu
except ImportError as exc:
    print(f"SKIP: torch or torch_npu is not available in this environment ({exc})")
    raise SystemExit(0)


# ============================================================================
# Core kernels
# ============================================================================


@pl.jit(auto_mutex=True)
def transpose_kernel(
    x: pl.Tensor[[8, 8], pl.DT_FP32],
    out: pl.Tensor[[8, 8], pl.DT_FP32],
):
    tt = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    tile_in = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    tile_out = pl.make_tile_group(type=tt, addrs=0x1000, mutex_ids=[1])

    with pl.section_vector():
        src = tile_in.current()
        dst = tile_out.current()

        pl.load(src, x, [0, 0])
        pl.transpose(dst, src)
        pl.store(out, dst, [0, 0])



@pl.jit(auto_mutex=True)
def cast_kernel(
    x: pl.Tensor[[8, 16], pl.DT_FP32],
    out: pl.Tensor[[8, 16], pl.DT_FP16],
):
    tt = pl.TileType(
        shape=[8, 16],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    to = pl.TileType(
        shape=[8, 16],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Vec,
    )
    tile_in = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    tile_out = pl.make_tile_group(type=to, addrs=0x1000, mutex_ids=[1])

    with pl.section_vector():
        src = tile_in.current()
        dst = tile_out.current()

        pl.load(src, x, [0, 0])
        pl.cast(dst, src)
        pl.store(out, dst, [0, 0])


@pl.jit(auto_mutex=True)
def view_basic_kernel(
    x: pl.Tensor[[8, 16], pl.DT_FP32],
    out: pl.Tensor[[8, 8], pl.DT_FP32],
):
    tt = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    tile_in = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    with pl.section_vector():
        src = tile_in.current()
        pl.load(src, x, [0, 8])
        pl.store(out, src, [0, 0])


@pl.jit(auto_mutex=True)
def view_valid_kernel(
    x: pl.Tensor[[16, 16], pl.DT_FP32],
    out: pl.Tensor[[8, 8], pl.DT_FP32],
):
    tt = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    tile_in = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    with pl.section_vector():
        src = tile_in.current()
        pl.set_validshape(src, [4, 8])
        pl.load(src, x, [8, 8])
        pl.store(out, src, [0, 0])


@pl.jit(auto_mutex=True)
def assemble_kernel(
    x: pl.Tensor[[8, 8], pl.DT_FP32],
    out: pl.Tensor[[16, 16], pl.DT_FP32],
    offset_m: pl.DT_INT64,
    offset_n: pl.DT_INT64,
):
    tt = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    tile_in = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    with pl.section_vector():
        src = tile_in.current()
        pl.load(src, x, [0, 0])
        pl.store(out, src, [offset_m, offset_n])


@pl.jit(auto_mutex=True)
def assemble_diff_shape_kernel(
    x: pl.Tensor[[8, 16], pl.DT_FP32],
    out: pl.Tensor[[16, 32], pl.DT_FP32],
    offset_m: pl.DT_INT64,
    offset_n: pl.DT_INT64,
):
    tt = pl.TileType(
        shape=[8, 16],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    tile_in = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    with pl.section_vector():
        src = tile_in.current()
        pl.load(src, x, [0, 0])
        pl.store(out, src, [offset_m, offset_n])


@pl.jit(auto_mutex=True)
def concat_dim0_kernel(
    a: pl.Tensor[[8, 8], pl.DT_FP32],
    b: pl.Tensor[[8, 8], pl.DT_FP32],
    out: pl.Tensor[[16, 8], pl.DT_FP32],
):
    tt = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    tile_a = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    tile_b = pl.make_tile_group(type=tt, addrs=0x1000, mutex_ids=[1])
    with pl.section_vector():
        src_a = tile_a.current()
        src_b = tile_b.current()
        pl.load(src_a, a, [0, 0])
        pl.load(src_b, b, [0, 0])
        pl.store(out, src_a, [0, 0])
        pl.store(out, src_b, [8, 0])


@pl.jit(auto_mutex=True)
def concat_dim1_kernel(
    a: pl.Tensor[[8, 8], pl.DT_FP32],
    b: pl.Tensor[[8, 8], pl.DT_FP32],
    out: pl.Tensor[[8, 16], pl.DT_FP32],
):
    tt = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    tile_a = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    tile_b = pl.make_tile_group(type=tt, addrs=0x1000, mutex_ids=[1])
    with pl.section_vector():
        src_a = tile_a.current()
        src_b = tile_b.current()
        pl.load(src_a, a, [0, 0])
        pl.load(src_b, b, [0, 0])
        pl.store(out, src_a, [0, 0])
        pl.store(out, src_b, [0, 8])


@pl.jit(auto_mutex=True)
def concat_three_kernel(
    a: pl.Tensor[[8, 8], pl.DT_FP32],
    b: pl.Tensor[[8, 8], pl.DT_FP32],
    c: pl.Tensor[[8, 8], pl.DT_FP32],
    out: pl.Tensor[[24, 8], pl.DT_FP32],
):
    tt = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    tile_a = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    tile_b = pl.make_tile_group(type=tt, addrs=0x1000, mutex_ids=[1])
    tile_c = pl.make_tile_group(type=tt, addrs=0x2000, mutex_ids=[2])
    with pl.section_vector():
        src_a = tile_a.current()
        src_b = tile_b.current()
        src_c = tile_c.current()
        pl.load(src_a, a, [0, 0])
        pl.load(src_b, b, [0, 0])
        pl.load(src_c, c, [0, 0])
        pl.store(out, src_a, [0, 0])
        pl.store(out, src_b, [8, 0])
        pl.store(out, src_c, [16, 0])


@pl.jit(auto_mutex=True)
def concat_diff_shapes_kernel(
    a: pl.Tensor[[16, 8], pl.DT_FP32],
    b: pl.Tensor[[8, 8], pl.DT_FP32],
    out: pl.Tensor[[24, 8], pl.DT_FP32],
):
    tt_a = pl.TileType(
        shape=[16, 8],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    tt_b = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    tile_a = pl.make_tile_group(type=tt_a, addrs=0x0000, mutex_ids=[0])
    tile_b = pl.make_tile_group(type=tt_b, addrs=0x4000, mutex_ids=[1])
    with pl.section_vector():
        src_a = tile_a.current()
        src_b = tile_b.current()
        pl.load(src_a, a, [0, 0])
        pl.load(src_b, b, [0, 0])
        pl.store(out, src_a, [0, 0])
        pl.store(out, src_b, [16, 0])


@pl.jit(auto_mutex=True)
def gather_flat_kernel(
    src: pl.Tensor[[8, 8], pl.DT_INT32],
    indices: pl.Tensor[[8, 8], pl.DT_INT32],
    out: pl.Tensor[[8, 8], pl.DT_INT32],
):
    tt = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_INT32,
        target_memory=pl.MemorySpace.Vec,
    )
    tile_src = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    tile_indices = pl.make_tile_group(type=tt, addrs=0x1000, mutex_ids=[1])
    tile_tmp = pl.make_tile_group(type=tt, addrs=0x2000, mutex_ids=[2])
    tile_out = pl.make_tile_group(type=tt, addrs=0x3000, mutex_ids=[3])
    with pl.section_vector():
        src_vec = tile_src.current()
        indices_vec = tile_indices.current()
        tmp_vec = tile_tmp.current()
        out_vec = tile_out.current()
        pl.load(src_vec, src, [0, 0])
        pl.load(indices_vec, indices, [0, 0])
        # out[i] = src[indices[i]]
        pl.gather(out_vec, src_vec, indices_vec, tmp_vec)
        pl.store(out, out_vec, [0, 0])


@pl.jit(auto_mutex=True)
def scatter_flat_kernel(
    x: pl.Tensor[[8, 8], pl.DT_FP32],
    indices: pl.Tensor[[8, 8], pl.DT_INT32],
    out: pl.Tensor[[8, 8], pl.DT_FP32],
    src_value: pl.DT_FP32,
):
    tt_int32 = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_INT32,
        target_memory=pl.MemorySpace.Vec,
    )
    tt_fp32 = pl.TileType(
        shape=[8, 8],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    tile_src = pl.make_tile_group(type=tt_fp32, addrs=0x0000, mutex_ids=[0])
    tile_indices = pl.make_tile_group(type=tt_int32, addrs=0x1000, mutex_ids=[1])
    tile_out = pl.make_tile_group(type=tt_fp32, addrs=0x3000, mutex_ids=[3])
    with pl.section_vector():
        src_vec = tile_src.current()
        indices_vec = tile_indices.current()
        out_vec = tile_out.current()
        pl.load(out_vec, x, [0, 0])
        pl.expands(src_vec, src_value)
        pl.load(indices_vec, indices, [0, 0])
        pl.scatter(out_vec, src_vec, indices_vec)
        pl.store(out, out_vec, [0, 0])


def check_close(out, expected, rtol=1e-3, atol=1e-3):
    """Compare a kernel result with a PyTorch reference."""
    max_diff = (out.float() - expected.float()).abs().max().item()
    torch.testing.assert_close(out, expected, rtol=rtol, atol=atol)
    print(f"Max difference: {max_diff:.6f}")


def _flatten_dim_index(index, dim):
    """Convert a 2D Tensor-style gather/scatter index to a flat index."""
    rows, cols = index.shape
    if dim < 0:
        dim += 2
    if dim == 0:
        col_offsets = torch.arange(cols, dtype=torch.int32, device=index.device).unsqueeze(0)
        return index.to(torch.int32) * cols + col_offsets
    if dim == 1:
        row_offsets = torch.arange(rows, dtype=torch.int32, device=index.device).unsqueeze(1) * cols
        return row_offsets + index.to(torch.int32)
    raise ValueError(f"Unsupported dim: {dim}")


def test_transpose(device):
    """Test transposing an 8x8 FP32 tensor."""
    torch.manual_seed(0)
    x = torch.randn((8, 8), dtype=torch.float32, device=device)
    out = torch.empty_like(x)
    transpose_kernel[None, 1](x, out)
    torch.npu.synchronize()
    check_close(out, x.transpose(0, 1).contiguous())


def test_cast(device):
    """Test casting an FP32 tensor to FP16."""
    torch.manual_seed(0)
    x = torch.randn((8, 16), dtype=torch.float32, device=device)
    out = torch.empty((8, 16), dtype=torch.float16, device=device)
    cast_kernel[None, 1](x, out)
    torch.npu.synchronize()
    check_close(out, x.to(torch.float16), rtol=1e-2, atol=1e-2)


def test_view_basic(device):
    """Test loading a [8, 8] tile from a [8, 16] tensor at offset [0, 8]."""
    x = torch.arange(8 * 16, dtype=torch.float32, device=device).reshape(8, 16)
    out = torch.empty((8, 8), dtype=torch.float32, device=device)
    view_basic_kernel[None, 1](x, out)
    torch.npu.synchronize()
    check_close(out, x[:, 8:16].contiguous())


def test_view_with_valid_shape(device):
    """Test loading with a valid shape while preserving the rest of out."""
    x = torch.arange(16 * 16, dtype=torch.float32, device=device).reshape(16, 16)
    out = torch.zeros((8, 8), dtype=torch.float32, device=device)
    expected = torch.zeros_like(out)
    expected[:4, :] = x[8:12, 8:16]

    view_valid_kernel[None, 1](x, out)
    torch.npu.synchronize()
    check_close(out, expected)


def test_assemble_basic(device):
    """Test writing an [8, 8] tile to the top-left of a [16, 16] output."""
    torch.manual_seed(0)
    x = torch.randn((8, 8), dtype=torch.float32, device=device)
    out = torch.zeros((16, 16), dtype=torch.float32, device=device)
    expected = torch.zeros_like(out)
    expected[0:8, 0:8] = x

    assemble_kernel[None, 1](x, out, 0, 0)
    torch.npu.synchronize()
    check_close(out, expected)


def test_assemble_different_offsets_shapes(device):
    """Test assemble with non-zero offsets and a non-square source shape."""
    torch.manual_seed(1)

    # Subcase 1: offset [8, 8] in a [16, 16] output.
    x1 = torch.randn((8, 8), dtype=torch.float32, device=device)
    out1 = torch.zeros((16, 16), dtype=torch.float32, device=device)
    expected1 = torch.zeros_like(out1)
    expected1[8:16, 8:16] = x1
    assemble_kernel[None, 1](x1, out1, 8, 8)
    torch.npu.synchronize()
    print("Subcase 1: offset [8, 8]")
    check_close(out1, expected1)

    # Subcase 2: [8, 16] tile assembled into a [16, 32] output.
    x2 = torch.randn((8, 16), dtype=torch.float32, device=device)
    out2 = torch.zeros((16, 32), dtype=torch.float32, device=device)
    expected2 = torch.zeros_like(out2)
    expected2[8:16, 8:24] = x2
    assemble_diff_shape_kernel[None, 1](x2, out2, 8, 8)
    torch.npu.synchronize()
    print("Subcase 2: different shape [8, 16] and offset [8, 8]")
    check_close(out2, expected2)


def test_concat_basic(device):
    """Test concatenating two [8, 8] tensors along dimension 0."""
    torch.manual_seed(0)
    a = torch.randn((8, 8), dtype=torch.float32, device=device)
    b = torch.randn((8, 8), dtype=torch.float32, device=device)
    out = torch.empty((16, 8), dtype=torch.float32, device=device)
    concat_dim0_kernel[None, 1](a, b, out)
    torch.npu.synchronize()
    check_close(out, torch.cat([a, b], dim=0))


def test_concat_different_dimensions(device):
    """Test concatenating two [8, 8] tensors along dimension 1."""
    torch.manual_seed(0)
    a = torch.randn((8, 8), dtype=torch.float32, device=device)
    b = torch.randn((8, 8), dtype=torch.float32, device=device)
    out = torch.empty((8, 16), dtype=torch.float32, device=device)
    concat_dim1_kernel[None, 1](a, b, out)
    torch.npu.synchronize()
    check_close(out, torch.cat([a, b], dim=1))


def test_concat_multiple_tensors(device):
    """Test concatenating three [8, 8] tensors along dimension 0."""
    torch.manual_seed(0)
    a = torch.randn((8, 8), dtype=torch.float32, device=device)
    b = torch.randn((8, 8), dtype=torch.float32, device=device)
    c = torch.randn((8, 8), dtype=torch.float32, device=device)
    out = torch.empty((24, 8), dtype=torch.float32, device=device)
    concat_three_kernel[None, 1](a, b, c, out)
    torch.npu.synchronize()
    check_close(out, torch.cat([a, b, c], dim=0))


def test_concat_different_shapes(device):
    """Test concatenating a [16, 8] tensor and an [8, 8] tensor along dimension 0."""
    torch.manual_seed(0)
    a = torch.randn((16, 8), dtype=torch.float32, device=device)
    b = torch.randn((8, 8), dtype=torch.float32, device=device)
    out = torch.empty((24, 8), dtype=torch.float32, device=device)
    concat_diff_shapes_kernel[None, 1](a, b, out)
    torch.npu.synchronize()
    check_close(out, torch.cat([a, b], dim=0))


def test_gather_basic(device):
    """Test flat-index gather corresponding to Tensor dim=0 gather."""
    torch.manual_seed(0)
    src = torch.randint(0, 100, (8, 8), dtype=torch.int32, device=device)
    index = torch.randint(0, 8, (8, 8), dtype=torch.int64, device=device)
    flat_index = _flatten_dim_index(index, dim=0)
    out = torch.empty_like(src)

    gather_flat_kernel[None, 1](src, flat_index, out)
    torch.npu.synchronize()
    check_close(out, torch.gather(src, 0, index))


def test_gather_different_dimensions(device):
    """Test flat-index gather corresponding to Tensor dim=1 gather."""
    torch.manual_seed(1)
    src = torch.randint(0, 100, (8, 8), dtype=torch.int32, device=device)
    index = torch.randint(0, 8, (8, 8), dtype=torch.int64, device=device)
    flat_index = _flatten_dim_index(index, dim=1)
    out = torch.empty_like(src)

    gather_flat_kernel[None, 1](src, flat_index, out)
    torch.npu.synchronize()
    check_close(out, torch.gather(src, 1, index))


def test_gather_negative_indexing(device):
    """Test flat-index gather corresponding to Tensor dim=-1 gather."""
    torch.manual_seed(2)
    src = torch.randint(0, 100, (8, 8), dtype=torch.int32, device=device)
    index = torch.randint(0, 8, (8, 8), dtype=torch.int64, device=device)
    flat_index = _flatten_dim_index(index, dim=-1)
    out = torch.empty_like(src)

    gather_flat_kernel[None, 1](src, flat_index, out)
    torch.npu.synchronize()
    check_close(out, torch.gather(src, -1, index))


def test_scatter(device):
    """Test flat-index scatter corresponding to Tensor dim=0 scatter."""
    torch.manual_seed(0)
    x = torch.randn((8, 8), dtype=torch.float32, device=device)
    # Pro scatter treats duplicate destination indices as undefined.
    # A per-column permutation makes every scattered destination unique.
    index = torch.argsort(torch.rand((8, 8), device=device), dim=0)
    flat_index = _flatten_dim_index(index, dim=0)
    src_value = 0.5
    out = torch.empty_like(x)

    scatter_flat_kernel[None, 1](x, flat_index, out, src_value)
    torch.npu.synchronize()
    check_close(out, torch.scatter(x, 0, index, src_value))


def test_scatter_update(device):
    """Test flat-index scatter corresponding to Tensor dim=-2 scatter."""
    torch.manual_seed(1)
    x = torch.randn((8, 8), dtype=torch.float32, device=device)
    # Pro scatter treats duplicate destination indices as undefined.
    # A per-column permutation makes every scattered destination unique.
    index = torch.argsort(torch.rand((8, 8), device=device), dim=0)
    flat_index = _flatten_dim_index(index, dim=-2)
    src_value = 2.0
    out = torch.empty_like(x)

    scatter_flat_kernel[None, 1](x, flat_index, out, src_value)
    torch.npu.synchronize()
    check_close(out, torch.scatter(x, -2, index, src_value))


# ============================================================================
# Device setup and command-line interface
# ============================================================================


SUPPORTED_DEVICE = "Ascend950"


def unsupported_device_reason(device_id):
    """Return a skip reason when the device cannot run PyPTO Pro samples."""
    try:
        name = torch_npu.npu.get_device_name(device_id)
    except (AttributeError, NotImplementedError) as exc:
        return f"device query is not supported in this environment: {exc}"
    if SUPPORTED_DEVICE not in name:
        return f"requires an {SUPPORTED_DEVICE} series device, got {name!r}"
    return None


def device_init():
    raw_device_id = os.environ.get("TILE_FWK_DEVICE_ID", "0")
    try:
        device_id = int(raw_device_id)
    except ValueError:
        print(f"ERROR: TILE_FWK_DEVICE_ID must be an integer, got: {raw_device_id}")
        raise SystemExit(1)
    reason = unsupported_device_reason(device_id)
    if reason:
        print(f"SKIP: {os.path.basename(__file__)}: {reason}")
        raise SystemExit(0)
    torch.npu.set_device(device_id)
    return f"npu:{device_id}"


def main():
    examples = {
        'transpose::test_transpose': {
            'name': 'Test transpose',
            'description': 'Transpose an 8x8 FP32 tensor',
            'function': test_transpose,
        },
        'cast::test_cast': {
            'name': 'Test cast',
            'description': 'Cast an FP32 tensor to FP16',
            'function': test_cast,
        },
        'view::test_view_basic': {
            'name': 'Test view basic',
            'description': 'Load a sub-tensor with offsets',
            'function': test_view_basic,
        },
        'view::test_view_with_valid_shape': {
            'name': 'Test view with valid shape',
            'description': 'Load a sub-tensor with a valid shape',
            'function': test_view_with_valid_shape,
        },
        'assemble::test_assemble_basic': {
            'name': 'Test assemble basic',
            'description': 'Write a tile into an output tensor',
            'function': test_assemble_basic,
        },
        'assemble::test_assemble_different_offsets_shapes': {
            'name': 'Test assemble with different offsets and shapes',
            'description': 'Assemble tiles with non-zero offsets and different shapes',
            'function': test_assemble_different_offsets_shapes,
        },
        'concat::test_concat_basic': {
            'name': 'Test concat basic',
            'description': 'Concatenate two tensors along dimension 0',
            'function': test_concat_basic,
        },
        'concat::test_concat_different_dimensions': {
            'name': 'Test concat along dimension 1',
            'description': 'Concatenate two tensors along dimension 1',
            'function': test_concat_different_dimensions,
        },
        'concat::test_concat_multiple_tensors': {
            'name': 'Test concat multiple tensors',
            'description': 'Concatenate three tensors along dimension 0',
            'function': test_concat_multiple_tensors,
        },
        'concat::test_concat_different_shapes': {
            'name': 'Test concat different shapes',
            'description': 'Concatenate tensors with different shapes along dimension 0',
            'function': test_concat_different_shapes,
        },
        'gather::test_gather_basic': {
            'name': 'Test gather basic',
            'description': 'Flat-index gather corresponding to dim=0 gather',
            'function': test_gather_basic,
        },
        'gather::test_gather_different_dimensions': {
            'name': 'Test gather different dimensions',
            'description': 'Flat-index gather corresponding to dim=1 gather',
            'function': test_gather_different_dimensions,
        },
        'gather::test_gather_negative_indexing': {
            'name': 'Test gather negative indexing',
            'description': 'Flat-index gather corresponding to dim=-1 gather',
            'function': test_gather_negative_indexing,
        },
        'scatter::test_scatter': {
            'name': 'Test scatter',
            'description': 'Flat-index scatter corresponding to dim=0 scatter',
            'function': test_scatter,
        },
        'scatter::test_scatter_update': {
            'name': 'Test scatter_update',
            'description': 'Flat-index scatter corresponding to dim=-2 scatter',
            'function': test_scatter_update,
        },
    }

    parser = argparse.ArgumentParser(
        description="PyPTO Pro Transform Operation Examples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                      Run all examples
  %(prog)s --list                               List all available examples
  %(prog)s transpose::test_transpose            Run one specific case
        """,
    )
    parser.add_argument(
        'example_id',
        type=str,
        nargs='?',
        help='Run a specific case (e.g., transpose::test_transpose). If omitted, all cases run.',
    )
    parser.add_argument('--list', action='store_true', help='List all available examples and exit')

    args = parser.parse_args()

    if args.list:
        print("\n" + "=" * 60)
        print("Available Examples")
        print("=" * 60 + "\n")
        for ex_id, ex_info in sorted(examples.items()):
            print(f"  ID: {ex_id}")
            print(f"     name: {ex_info['name']}")
            print(f"     description: {ex_info['description']}\n")
        return

    if args.example_id is not None:
        if args.example_id not in examples:
            print(f"ERROR: Invalid case: {args.example_id}")
            print(f"Valid cases are: {', '.join(sorted(examples.keys()))}")
            print("\nUse --list to see all available examples.")
            sys.exit(1)
        examples_to_run = [(args.example_id, examples[args.example_id])]
    else:
        examples_to_run = sorted(examples.items())

    print("\n" + "=" * 60)
    print("PyPTO Pro Transform Operation Examples")
    print("=" * 60 + "\n")

    device = device_init()

    try:
        for ex_id, ex_info in examples_to_run:
            print(f"Running Example {ex_id}: {ex_info['name']}")
            ex_info['function'](device)
            print(f"✓ {ex_id} passed")
            print()

        if len(examples_to_run) > 1:
            print("=" * 60)
            print("All transform tests passed!")
            print("=" * 60)

    except Exception as exc:
        print(f"\nError: {exc}")
        raise


if __name__ == "__main__":
    main()
