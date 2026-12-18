# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Two consecutive VCV loops use GM buffers for both cross-core transfers on Ascend 950."""

import os

import pypto_pro.language as pl
import pytest
import torch

pytestmark = pytest.mark.soc("950")
DEVICE = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
GROUPS = 2
TILE = 64
HALF = TILE // 2
SENTINEL = 0x7B
UNWRITTEN = -999.0
CAPACITY = 9

# Each CV group owns two 64 KiB regions. The FP16 slots are deliberately out of order.
# All workspace pointer arithmetic is in bytes.
REGION = 65536
GUARD = 512


def _cube_buffers():
    a = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat),
        addrs=0, mutex_ids=[0, 1])
    b = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat),
        addrs=0x10000, mutex_ids=[2, 3])
    left = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left),
        addrs=0, mutex_ids=[4])
    right = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
        addrs=0, mutex_ids=[5])
    acc = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
        addrs=0, mutex_ids=[6])
    return a, b, left, right, acc


@pl.pipeline.stage
def prepare(base, i, row, src, ub16, a):
    tile = ub16.next()
    pl.load(tile, src, [(base + i) * TILE + row, 0])
    pl.mul(tile, tile, 2.0)
    pl.store(a[(i + 1) % 3], tile, [row, 0])


@pl.pipeline.stage
def multiply(i, a, weight, b, mat_a, mat_b, left, right, acc):
    x = mat_a.next()
    w = mat_b.next()
    lhs = left.current()
    rhs = right.current()
    result = acc.current()
    pl.load(x, a[(i + 1) % 3], [0, 0])
    pl.load(w, weight, [0, 0])
    pl.move(lhs, x)
    pl.move(rhs, w)
    pl.matmul(result, lhs, rhs)
    pl.store(b.next(), result, [0, 0])


@pl.pipeline.stage
def finish(i, row, b, ub32, out):
    tile = ub32.next()
    pl.load(tile, b.next(), [row, 0])
    pl.mul(tile, tile, 0.5)
    pl.store(out, tile, [i * TILE + row, 0])


@pl.jit(arch="3510", auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=[0, 2]))
def vcv_kernel(src: pl.Tensor[[pl.DYNAMIC, TILE], pl.DT_FP16],
               weight: pl.Tensor[[TILE, TILE], pl.DT_FP16], ws: pl.Ptr[pl.DT_UINT8],
               out: pl.Tensor[[pl.DYNAMIC, TILE], pl.DT_FP32],
               split: pl.DT_INT64, n: pl.DT_INT64, pitch: pl.DT_INT64):
    group = pl.get_block_idx() // pl.get_subblock_num()
    base = group * CAPACITY
    p = pl.addptr(ws, group * (2 * REGION) + GUARD)
    a = pl.make_tensor_group([p + 40960, p, p + 18432], [TILE, TILE], [128, 1],
                             dtype=pl.DT_FP16, fwd_ids=[0], bwd_ids=[1])
    b = pl.make_tensor_group(p + REGION, [TILE, TILE], [pitch, 1], dtype=pl.DT_FP32,
                             depth=2, fwd_ids=[2, 3], bwd_ids=[4, 5])
    with pl.section_cube():
        mat_a, mat_b, left, right, acc = _cube_buffers()
    with pl.section_vector():
        row = pl.get_subblock_idx() * HALF
        ub16 = pl.make_tile_group(
            type=pl.TileType(shape=[HALF, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
            addrs=0, mutex_ids=[7, 8])
        ub32 = pl.make_tile_group(
            type=pl.TileType(shape=[HALF, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=0x8000, mutex_ids=[9, 10])
    for i in pl.range(0, split):
        with pl.section_vector():
            prepare(base, i, row, src, ub16, a)
        with pl.section_cube():
            multiply(i, a, weight, b, mat_a, mat_b, left, right, acc)
        with pl.section_vector():
            finish(base + i, row, b, ub32, out)
    for j in pl.range(split, n):
        with pl.section_vector():
            prepare(base, j, row, src, ub16, a)
        with pl.section_cube():
            multiply(j, a, weight, b, mat_a, mat_b, left, right, acc)
        with pl.section_vector():
            finish(base + j, row, b, ub32, out)


def _expected_workspace(x, product, n, pitch):
    """Replay both loops in task order, preserving row padding, gaps and guards."""
    expected = torch.full((GROUPS, 2, REGION), SENTINEL, dtype=torch.uint8)
    # Single-base groups advance by the span through the last element, excluding trailing padding.
    span = (TILE - 1) * pitch + TILE
    for group in range(GROUPS):
        a = expected[group, 0, GUARD:].view(torch.float16)
        b = expected[group, 1, GUARD:].view(torch.float32)
        for i in range(n):
            # A starts at slot 1 and cycles through slots 1, 2, 0. B starts at slot 0.
            a_offset = (0, 9216, 20480)[i % 3]
            b_offset = (i % 2) * span
            a[a_offset:].as_strided((TILE, TILE), (128, 1)).copy_(2 * x[group, i])
            b[b_offset:].as_strided((TILE, TILE), (pitch, 1)).copy_(2 * product[group, i])
    return expected


def test_bidirectional_gm_transfer():
    torch.npu.set_device(DEVICE)
    # Small integers give distinct tasks, rows and columns with exact FP16 inputs and FP32 sums.
    rng = torch.Generator().manual_seed(11)
    x = torch.randint(-8, 9, (GROUPS, CAPACITY, TILE, TILE), generator=rng).half()
    weight = torch.randint(-8, 9, (TILE, TILE), generator=rng).half()
    product = x.float() @ weight.float()
    src = x.reshape(-1, TILE).to(DEVICE)
    w = weight.to(DEVICE)
    # Empty, shorter than preload, then a split that wraps both groups without resetting either.
    for split, n, pitch in [(0, 0, 96), (1, 2, 96), (5, CAPACITY, 112)]:
        ws = torch.full((2 * GROUPS * REGION,), SENTINEL, dtype=torch.uint8, device=DEVICE)
        out = torch.full(src.shape, UNWRITTEN, dtype=torch.float32, device=DEVICE)
        vcv_kernel[None, GROUPS](src, w, ws, out, split, n, pitch)
        torch.npu.synchronize()
        expected = product.clone()
        expected[:, n:] = UNWRITTEN
        torch.testing.assert_close(out.cpu().reshape_as(expected), expected, rtol=0, atol=0)
        workspace = _expected_workspace(x, product, n, pitch)
        torch.testing.assert_close(ws.cpu().reshape_as(workspace), workspace, rtol=0, atol=0)
