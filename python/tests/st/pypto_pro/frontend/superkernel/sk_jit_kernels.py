# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""3510 kernels for SuperKernel argument packing and block geometry tests."""

import pypto_pro.language as pl
import torch

ROWS = 1024
COLS = 512
TILE_ROWS = 16
SLOT_BYTES = TILE_ROWS * COLS * 4
SMALL_GRID = 8
LARGE_GRID = 32
PROBE_SIZE = 4096


def _make_grid_kernel(name, cap, schedmode=None):
    @pl.jit(name=name, auto_mutex=True, sk_cap=cap, schedmode=schedmode)
    def grid_kernel(x: pl.Tensor[[ROWS, COLS], pl.DT_FP32], out: pl.Tensor[[ROWS, COLS], pl.DT_FP32]):
        # Encode the grid observed on device into every tile. A wrong grid may
        # still cover every row, so a plain copy would miss a scale-up bug.
        tile = pl.TileType(shape=[TILE_ROWS, COLS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        inputs = pl.make_tile_group(type=tile, addrs=[0, SLOT_BYTES], mutex_ids=[0, 1])
        outputs = pl.make_tile_group(type=tile, addrs=[2 * SLOT_BYTES, 3 * SLOT_BYTES], mutex_ids=[2, 3])
        with pl.section_vector():
            blocks = pl.get_block_num()
            for i in pl.range(pl.get_block_idx(), ROWS // TILE_ROWS, blocks):
                src = inputs.next()
                dst = outputs.next()
                pl.load(src, x, [i * TILE_ROWS, 0])
                if blocks == SMALL_GRID:
                    pl.add(dst, src, 1.0)
                elif blocks == LARGE_GRID:
                    pl.add(dst, src, 2.0)
                else:
                    pl.add(dst, src, -10.0)
                pl.store(out, dst, [i * TILE_ROWS, 0])

    return grid_kernel


GRID_KERNELS = {
    "sk_st_plain": _make_grid_kernel("sk_st_plain", pl.SkCap.CAP_0_SK_ONLY),
    "sk_st_batch": _make_grid_kernel("sk_st_batch", pl.SkCap.CAP_8_DISABLE_BATCHMODE_CHECK, schedmode=1),
    "sk_st_scale": _make_grid_kernel("sk_st_scale", pl.SkCap.CAP_16_BLOCKDIM_SCALE_UP),
}


@pl.jit(auto_mutex=True, sk_cap=pl.SkCap.CAP_4_DISABLE_DCCI_ALL)
def sk_st_scalar(
    x: pl.Tensor[[pl.DYNAMIC, COLS], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, COLS], pl.DT_FP32],
    signed_value: pl.DT_INT16,
    unsigned_value: pl.DT_UINT8,
):
    tile = pl.TileType(shape=[TILE_ROWS, COLS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    inputs = pl.make_tile_group(type=tile, addrs=[0, SLOT_BYTES], mutex_ids=[0, 1])
    outputs = pl.make_tile_group(type=tile, addrs=[2 * SLOT_BYTES, 3 * SLOT_BYTES], mutex_ids=[2, 3])
    with pl.section_vector():
        for i in pl.range(pl.get_block_idx(), x.shape[0] // TILE_ROWS, pl.get_block_num()):
            src = inputs.next()
            dst = outputs.next()
            pl.load(src, x, [i * TILE_ROWS, 0])
            # Both narrow ABI slots must reach the kernel, including their high bits.
            if signed_value == -257:
                if unsigned_value == 201:
                    pl.add(dst, src, 4.0)
                else:
                    pl.add(dst, src, -4.0)
            else:
                pl.add(dst, src, -8.0)
            pl.store(out, dst, [i * TILE_ROWS, 0])


@torch.library.custom_op("pypto_st_sk::grid", mutates_args=())
def grid(x: torch.Tensor, name: str, blocks: int) -> torch.Tensor:
    out = torch.empty_like(x)
    GRID_KERNELS[name][None, blocks](x, out)
    return out


@grid.register_fake
def _grid_fake(x, name, blocks):
    return torch.empty_like(x)


@torch.library.custom_op("pypto_st_sk::scalar", mutates_args=())
def scalar(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    sk_st_scalar[None, LARGE_GRID](x, out, -257, 201)
    return out


@scalar.register_fake
def _scalar_fake(x):
    return torch.empty_like(x)


@pl.jit(sk_cap=pl.SkCap.CAP_0_SK_ONLY)
def sk_st_mixed(cube: pl.Tensor[[PROBE_SIZE], pl.DT_INT32], vector: pl.Tensor[[PROBE_SIZE], pl.DT_INT32]):
    # Each worker owns one cache line. The untouched tail detects extra workers.
    with pl.section_cube():
        i = pl.get_block_idx() * 32
        cube[i] = pl.get_block_num()
        cube[i + 1] = pl.get_subblock_num()
    with pl.section_vector():
        i = pl.get_block_idx() * 32
        vector[i] = pl.get_block_num()
        vector[i + 1] = pl.get_subblock_num()


CUBE_ROWS = 512
TILE = 128


@pl.jit(auto_mutex=True, sk_cap=pl.SkCap.CAP_4_DISABLE_DCCI_ALL)
def sk_st_cube(
    a: pl.Tensor[[CUBE_ROWS, TILE], pl.DT_FP16],
    b: pl.Tensor[[TILE, TILE], pl.DT_FP16],
    out: pl.Tensor[[CUBE_ROWS, TILE], pl.DT_FP16],
):
    with pl.section_cube():
        mat = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
        left = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left)
        right = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right)
        acc = pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc)
        a_mat = pl.make_tile_group(type=mat, addrs=0, mutex_ids=[0, 1])
        b_mat = pl.make_tile_group(type=mat, addrs=0x20000, mutex_ids=[2, 3])
        a_left = pl.make_tile_group(type=left, addrs=0, mutex_ids=[4, 5])
        b_right = pl.make_tile_group(type=right, addrs=0, mutex_ids=[6, 7])
        accumulators = pl.make_tile_group(type=acc, addrs=0, mutex_ids=[8, 9])
        for row in pl.range(pl.get_block_idx(), CUBE_ROWS // TILE, pl.get_block_num()):
            a_tile = a_mat.next()
            b_tile = b_mat.next()
            pl.load_tile(a_tile, a, [row, 0])
            pl.load_tile(b_tile, b, [0, 0])
            lhs = a_left.next()
            rhs = b_right.next()
            pl.move(lhs, a_tile)
            pl.move(rhs, b_tile)
            result = accumulators.next()
            pl.matmul(result, lhs, rhs)
            pl.store_tile(out, result, [row, 0])


@torch.library.custom_op("pypto_st_sk::cube", mutates_args=())
def cube(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(a)
    sk_st_cube[None, CUBE_ROWS // TILE](a, b, out)
    return out


@cube.register_fake
def _cube_fake(a, b):
    return torch.empty_like(a)
