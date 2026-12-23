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
"""PyPTO Pro tiling examples: Vec add and Cube matmul.

Explicit TileType shapes and tile loops run over dynamic [rows, cols] /
[M, K, N] tensors; ``set_validshape`` narrows partial edge/tail tiles.
"""

import argparse
import os
import sys
import time

# Older interpreters or CANN packages without pypto_pro should skip cleanly.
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

import torch

try:
    import torch_npu
except ImportError as exc:
    print(f"SKIP: torch_npu is not available in this environment ({exc})")
    raise SystemExit(0)


# --- Constants ------------------------------------------------------
# Baseline shapes are also the first test case.
VEC_SHAPE = (64, 64)
CUBE_M = 64
CUBE_K = 64
CUBE_N = 64

# One compiled kernel serves all shapes.
VEC_TEST_SHAPES = (
    VEC_SHAPE,  # 64 x 64 baseline
    (70, 100),  # partial row/col tiles
    (17, 33),  # partial row/col tiles on both axes
)
CUBE_TEST_SHAPES = (
    (CUBE_M, CUBE_K, CUBE_N),  # (M, K, N) 64 x 64 x 64 baseline
    (72, 104, 72),  # partial M/K/N tail tiles
    (40, 40, 40),  # smaller than one M/N tile; K split for (32, 32, 64)
)

# Vec add: one (rows, cols) tile shape per kernel.
VEC_TILE_SHAPES = ((32, 64), (64, 32), (16, 64))

# Cube matmul: one (M, K, N) tile shape per kernel.
CUBE_TILE_SHAPES = ((32, 64, 32), (32, 32, 64))

BLOCK_DIM = 1
BENCH_ITERS = 5

SUPPORTED_DEVICES = ("Ascend950", "Ascend960")


# --- Vector (Vec) add kernels ------------------------------------------------


@pl.jit(auto_mutex=True)
def vec_add_32x64_kernel(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    y: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    """Vec add tiled with [32, 64] FP32 tiles on dynamic [rows, cols]."""
    tile_rows, tile_cols = VEC_TILE_SHAPES[0]
    tt = pl.TileType(
        shape=[tile_rows, tile_cols],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    tx = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    ty = pl.make_tile_group(type=tt, addrs=0x2000, mutex_ids=[1])
    to = pl.make_tile_group(type=tt, addrs=0x4000, mutex_ids=[2])
    with pl.section_vector():
        rows = x.shape[0]
        cols = x.shape[1]
        for row in pl.range(0, rows, tile_rows):
            valid_rows = pl.min(tile_rows, rows - row)
            for col in pl.range(0, cols, tile_cols):
                valid_cols = pl.min(tile_cols, cols - col)
                tile_x = tx.next()
                tile_y = ty.next()
                tile_out = to.next()
                pl.set_validshape(tile_x, [valid_rows, valid_cols])
                pl.set_validshape(tile_y, [valid_rows, valid_cols])
                pl.set_validshape(tile_out, [valid_rows, valid_cols])
                pl.load(tile_x, x, [row, col])
                pl.load(tile_y, y, [row, col])
                pl.add(tile_out, tile_x, tile_y)
                pl.store(out, tile_out, [row, col])


@pl.jit(auto_mutex=True)
def vec_add_64x32_kernel(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    y: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    """Vec add tiled with [64, 32] FP32 tiles on dynamic [rows, cols]."""
    tile_rows, tile_cols = VEC_TILE_SHAPES[1]
    tt = pl.TileType(
        shape=[tile_rows, tile_cols],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    tx = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    ty = pl.make_tile_group(type=tt, addrs=0x2000, mutex_ids=[1])
    to = pl.make_tile_group(type=tt, addrs=0x4000, mutex_ids=[2])
    with pl.section_vector():
        rows = x.shape[0]
        cols = x.shape[1]
        for row in pl.range(0, rows, tile_rows):
            valid_rows = pl.min(tile_rows, rows - row)
            for col in pl.range(0, cols, tile_cols):
                valid_cols = pl.min(tile_cols, cols - col)
                tile_x = tx.next()
                tile_y = ty.next()
                tile_out = to.next()
                pl.set_validshape(tile_x, [valid_rows, valid_cols])
                pl.set_validshape(tile_y, [valid_rows, valid_cols])
                pl.set_validshape(tile_out, [valid_rows, valid_cols])
                pl.load(tile_x, x, [row, col])
                pl.load(tile_y, y, [row, col])
                pl.add(tile_out, tile_x, tile_y)
                pl.store(out, tile_out, [row, col])


@pl.jit(auto_mutex=True)
def vec_add_16x64_kernel(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    y: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    """Vec add tiled with [16, 64] FP32 tiles on dynamic [rows, cols]."""
    tile_rows, tile_cols = VEC_TILE_SHAPES[2]
    tt = pl.TileType(
        shape=[tile_rows, tile_cols],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    tx = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    ty = pl.make_tile_group(type=tt, addrs=0x1000, mutex_ids=[1])
    to = pl.make_tile_group(type=tt, addrs=0x2000, mutex_ids=[2])
    with pl.section_vector():
        rows = x.shape[0]
        cols = x.shape[1]
        for row in pl.range(0, rows, tile_rows):
            valid_rows = pl.min(tile_rows, rows - row)
            for col in pl.range(0, cols, tile_cols):
                valid_cols = pl.min(tile_cols, cols - col)
                tile_x = tx.next()
                tile_y = ty.next()
                tile_out = to.next()
                pl.set_validshape(tile_x, [valid_rows, valid_cols])
                pl.set_validshape(tile_y, [valid_rows, valid_cols])
                pl.set_validshape(tile_out, [valid_rows, valid_cols])
                pl.load(tile_x, x, [row, col])
                pl.load(tile_y, y, [row, col])
                pl.add(tile_out, tile_x, tile_y)
                pl.store(out, tile_out, [row, col])


# --- Cube matmul kernels -----------------------------------------------------


@pl.jit(auto_mutex=True)
def cube_matmul_32x64x32_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    """Matmul tiled with (M=32, K=64, N=32) tiles on dynamic M/K/N."""
    m_tile, k_tile, n_tile = CUBE_TILE_SHAPES[0]
    a_l1 = pl.make_tile_group(
        type=pl.TileType(
            shape=[m_tile, k_tile],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            valid_shape=[-1, -1],
        ),
        addrs=0x00000,
        mutex_ids=[0],
    )
    b_l1 = pl.make_tile_group(
        type=pl.TileType(
            shape=[k_tile, n_tile],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            valid_shape=[-1, -1],
        ),
        addrs=0x10000,
        mutex_ids=[1],
    )
    a_l0a = pl.make_tile_group(
        type=pl.TileType(
            shape=[m_tile, k_tile],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Left,
            layout=pl.NZ,
            valid_shape=[-1, -1],
        ),
        addrs=0x0,
        mutex_ids=[2],
    )
    b_l0b = pl.make_tile_group(
        type=pl.TileType(
            shape=[k_tile, n_tile],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Right,
            layout=pl.ZN,
            valid_shape=[-1, -1],
        ),
        addrs=0x0,
        mutex_ids=[3],
    )
    c_l0c = pl.make_tile_group(
        type=pl.TileType(
            shape=[m_tile, n_tile],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            layout=pl.NZ,
            fractal=1024,
            valid_shape=[-1, -1],
        ),
        addrs=0x0,
        mutex_ids=[4],
    )
    with pl.section_cube():
        m_total = a.shape[0]
        k_total = a.shape[1]
        n_total = b.shape[1]
        for m in pl.range(0, m_total, m_tile):
            valid_m = pl.min(m_tile, m_total - m)
            for n in pl.range(0, n_total, n_tile):
                valid_n = pl.min(n_tile, n_total - n)
                ac = c_l0c.next()
                pl.set_validshape(ac, [valid_m, valid_n])
                for k in pl.range(0, k_total, k_tile):
                    valid_k = pl.min(k_tile, k_total - k)
                    cur_a = a_l1.next()
                    al = a_l0a.next()
                    pl.set_validshape(cur_a, [valid_m, valid_k])
                    pl.set_validshape(al, [valid_m, valid_k])
                    pl.load(cur_a, a, [m, k])
                    pl.move(al, cur_a)
                    cur_b = b_l1.next()
                    br = b_l0b.next()
                    pl.set_validshape(cur_b, [valid_k, valid_n])
                    pl.set_validshape(br, [valid_k, valid_n])
                    pl.load(cur_b, b, [k, n])
                    pl.move(br, cur_b)
                    # First K tile initializes the accumulator; later tiles accumulate.
                    if k == 0:
                        pl.matmul(ac, al, br)
                    else:
                        pl.matmul_acc(ac, ac, al, br)
                pl.store(out, ac, [m, n])


@pl.jit(auto_mutex=True)
def cube_matmul_32x32x64_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    """Matmul with (M=32, K=32, N=64) tiles on dynamic M/K/N (K accumulation)."""
    m_tile, k_tile, n_tile = CUBE_TILE_SHAPES[1]
    a_l1 = pl.make_tile_group(
        type=pl.TileType(
            shape=[m_tile, k_tile],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            valid_shape=[-1, -1],
        ),
        addrs=0x00000,
        mutex_ids=[0],
    )
    b_l1 = pl.make_tile_group(
        type=pl.TileType(
            shape=[k_tile, n_tile],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            valid_shape=[-1, -1],
        ),
        addrs=0x10000,
        mutex_ids=[1],
    )
    a_l0a = pl.make_tile_group(
        type=pl.TileType(
            shape=[m_tile, k_tile],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Left,
            layout=pl.NZ,
            valid_shape=[-1, -1],
        ),
        addrs=0x0,
        mutex_ids=[2],
    )
    b_l0b = pl.make_tile_group(
        type=pl.TileType(
            shape=[k_tile, n_tile],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Right,
            layout=pl.ZN,
            valid_shape=[-1, -1],
        ),
        addrs=0x0,
        mutex_ids=[3],
    )
    c_l0c = pl.make_tile_group(
        type=pl.TileType(
            shape=[m_tile, n_tile],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            layout=pl.NZ,
            fractal=1024,
            valid_shape=[-1, -1],
        ),
        addrs=0x0,
        mutex_ids=[4],
    )
    with pl.section_cube():
        m_total = a.shape[0]
        k_total = a.shape[1]
        n_total = b.shape[1]
        for m in pl.range(0, m_total, m_tile):
            valid_m = pl.min(m_tile, m_total - m)
            for n in pl.range(0, n_total, n_tile):
                valid_n = pl.min(n_tile, n_total - n)
                ac = c_l0c.next()
                pl.set_validshape(ac, [valid_m, valid_n])
                for k in pl.range(0, k_total, k_tile):
                    valid_k = pl.min(k_tile, k_total - k)
                    cur_a = a_l1.next()
                    al = a_l0a.next()
                    pl.set_validshape(cur_a, [valid_m, valid_k])
                    pl.set_validshape(al, [valid_m, valid_k])
                    pl.load(cur_a, a, [m, k])
                    pl.move(al, cur_a)
                    cur_b = b_l1.next()
                    br = b_l0b.next()
                    pl.set_validshape(cur_b, [valid_k, valid_n])
                    pl.set_validshape(br, [valid_k, valid_n])
                    pl.load(cur_b, b, [k, n])
                    pl.move(br, cur_b)
                    # First K tile initializes the accumulator; later tiles accumulate.
                    if k == 0:
                        pl.matmul(ac, al, br)
                    else:
                        pl.matmul_acc(ac, ac, al, br)
                pl.store(out, ac, [m, n])



# --- Runtime helpers ---------------------------------------------------------


def get_device_id() -> int:
    """Read and validate TILE_FWK_DEVICE_ID (defaults to 0)."""
    raw = os.environ.get("TILE_FWK_DEVICE_ID", "0")
    try:
        return int(raw)
    except ValueError:
        print(f"ERROR: TILE_FWK_DEVICE_ID must be an integer, got: {raw}")
        raise SystemExit(1)


def unsupported_device_reason(device_id: int) -> str | None:
    """Return why PyPTO Pro cannot run on this device, or None when supported."""
    device_count = torch_npu.npu.device_count()
    if device_count == 0:
        return "no NPU device available"
    if not 0 <= device_id < device_count:
        raise SystemExit(
            f"ERROR: TILE_FWK_DEVICE_ID={device_id} is out of range (device_count={device_count})"
        )
    name = torch_npu.npu.get_device_name(device_id)
    if not any(soc in name for soc in SUPPORTED_DEVICES):
        return f"PyPTO Pro requires an {'/'.join(SUPPORTED_DEVICES)} series device, got {name!r}"
    return None


def _activate_device(device_id: int | None) -> int:
    if device_id is None:
        return torch_npu.npu.current_device()
    torch_npu.npu.set_device(device_id)
    return device_id


def _benchmark(kernel, a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> float:
    """Warm up (JIT compile) and time ``BENCH_ITERS`` averaged launches."""
    kernel[None, BLOCK_DIM](a, b, out)
    torch_npu.npu.synchronize()

    start = time.perf_counter()
    for _ in range(BENCH_ITERS):
        kernel[None, BLOCK_DIM](a, b, out)
    torch_npu.npu.synchronize()
    return (time.perf_counter() - start) / BENCH_ITERS


def _make_vec_inputs(device: str, shape=VEC_SHAPE):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float, device=device)
    y = torch.randn(shape, dtype=torch.float, device=device)
    return x, y, x.cpu() + y.cpu()


def _make_cube_inputs(device: str, m=CUBE_M, k=CUBE_K, n=CUBE_N):
    torch.manual_seed(0)
    a = torch.randn((m, k), dtype=torch.float, device=device)
    b = torch.randn((k, n), dtype=torch.float, device=device)
    return a, b, a.cpu() @ b.cpu()


def _nan_out(shape) -> torch.Tensor:
    return torch.full(shape, float("nan"), dtype=torch.float)


# --- Cube tile tests ---------------------------------------------------------


def test_cube_matmul_tiling_basic(device_id: int | None = None):
    """Basic Cube matmul with (32, 64, 32) tiles across CUBE_TEST_SHAPES."""
    device_id = _activate_device(device_id)
    device = f"npu:{device_id}"
    for m, k, n in CUBE_TEST_SHAPES:
        a, b, golden = _make_cube_inputs(device, m, k, n)
        out = _nan_out((m, n)).to(device)

        cube_matmul_32x64x32_kernel[None, BLOCK_DIM](a, b, out)
        torch_npu.npu.synchronize()

        torch.testing.assert_close(out.cpu(), golden, atol=1e-3, rtol=1e-3)
        print(f"PASS: Cube matmul basic tiling {CUBE_TILE_SHAPES[0]} ({m}x{k}x{n})")


def test_cube_matmul_different_tile_shapes_result(device_id: int | None = None):
    """Check both Cube tile shapes match golden and each other."""
    device_id = _activate_device(device_id)
    device = f"npu:{device_id}"
    for m, k, n in CUBE_TEST_SHAPES:
        a, b, golden = _make_cube_inputs(device, m, k, n)
        outs = [_nan_out((m, n)).to(device) for _ in range(len(CUBE_TILE_SHAPES))]
        kernels = (cube_matmul_32x64x32_kernel, cube_matmul_32x32x64_kernel)

        for kernel, out in zip(kernels, outs):
            kernel[None, BLOCK_DIM](a, b, out)
        torch_npu.npu.synchronize()

        for cfg, out in zip(CUBE_TILE_SHAPES, outs):
            out_cpu = out.cpu()
            torch.testing.assert_close(out_cpu, golden, atol=1e-3, rtol=1e-3)
            print(f"shape=({m}, {k}, {n}) out[{cfg}] matches golden")
        for i in range(1, len(outs)):
            torch.testing.assert_close(outs[i].cpu(), outs[0].cpu(), atol=1e-3, rtol=1e-3)
    print("PASS: Cube matmul result consistency across tile shapes completed successfully")


def test_cube_matmul_different_tile_shapes_runtime(device_id: int | None = None):
    """Compare Cube matmul runtime between CUBE_TILE_SHAPES."""
    device_id = _activate_device(device_id)
    device = f"npu:{device_id}"
    for m, k, n in CUBE_TEST_SHAPES:
        a, b, golden = _make_cube_inputs(device, m, k, n)
        out_a = _nan_out((m, n)).to(device)
        out_b = _nan_out((m, n)).to(device)

        tile_a = _benchmark(cube_matmul_32x64x32_kernel, a, b, out_a)
        tile_b = _benchmark(cube_matmul_32x32x64_kernel, a, b, out_b)

        torch.testing.assert_close(out_a.cpu(), golden, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(out_b.cpu(), golden, atol=1e-3, rtol=1e-3)
        print(f"shape=({m}, {k}, {n}) runtime(tile {CUBE_TILE_SHAPES[0]}): {tile_a:.6f}s")
        print(f"shape=({m}, {k}, {n}) runtime(tile {CUBE_TILE_SHAPES[1]}): {tile_b:.6f}s")
    print("PASS: Cube matmul runtime comparison across tile shapes completed successfully")


# --- Vector tile tests -------------------------------------------------------


def test_vec_add_tiling_basic(device_id: int | None = None):
    """Basic Vec add with (32, 64) tiles across VEC_TEST_SHAPES."""
    device_id = _activate_device(device_id)
    device = f"npu:{device_id}"
    for shape in VEC_TEST_SHAPES:
        x, y, golden = _make_vec_inputs(device, shape)
        out = _nan_out(shape).to(device)

        vec_add_32x64_kernel[None, BLOCK_DIM](x, y, out)
        torch_npu.npu.synchronize()

        torch.testing.assert_close(out.cpu(), golden, atol=1e-3, rtol=1e-3)
        print(f"PASS: Vec add basic tiling {VEC_TILE_SHAPES[0]} shape={shape}")


def test_vec_add_different_tile_shapes_result(device_id: int | None = None):
    """Check all Vec tile shapes match golden and each other."""
    device_id = _activate_device(device_id)
    device = f"npu:{device_id}"
    for shape in VEC_TEST_SHAPES:
        x, y, golden = _make_vec_inputs(device, shape)
        outs = [_nan_out(shape).to(device) for _ in range(3)]
        kernels = (vec_add_32x64_kernel, vec_add_64x32_kernel, vec_add_16x64_kernel)

        for kernel, out in zip(kernels, outs):
            kernel[None, BLOCK_DIM](x, y, out)
        torch_npu.npu.synchronize()

        for cfg, out in zip(VEC_TILE_SHAPES, outs):
            out_cpu = out.cpu()
            torch.testing.assert_close(out_cpu, golden, atol=1e-3, rtol=1e-3)
            print(f"shape={shape} out[{cfg}] matches golden")
        for i in range(1, len(outs)):
            torch.testing.assert_close(outs[i].cpu(), outs[0].cpu(), atol=1e-3, rtol=1e-3)
    print("PASS: Vec add result consistency across tile shapes completed successfully")


def test_vec_add_different_tile_shapes_runtime(device_id: int | None = None):
    """Compare Vec add runtime between two tile shapes."""
    device_id = _activate_device(device_id)
    device = f"npu:{device_id}"
    for shape in VEC_TEST_SHAPES:
        x, y, golden = _make_vec_inputs(device, shape)
        out_a = _nan_out(shape).to(device)
        out_b = _nan_out(shape).to(device)

        tile_a = _benchmark(vec_add_32x64_kernel, x, y, out_a)
        tile_b = _benchmark(vec_add_64x32_kernel, x, y, out_b)

        torch.testing.assert_close(out_a.cpu(), golden, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(out_b.cpu(), golden, atol=1e-3, rtol=1e-3)
        print(f"shape={shape} runtime(tile {VEC_TILE_SHAPES[0]}): {tile_a:.6f}s")
        print(f"shape={shape} runtime(tile {VEC_TILE_SHAPES[1]}): {tile_b:.6f}s")
    print("PASS: Vec add runtime comparison across tile shapes completed successfully")


def main():
    """Run PyPTO Pro tiling examples."""
    parser = argparse.ArgumentParser(
        description="PyPTO Pro Tiling Operation Examples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                      Run all examples
  %(prog)s --list               List all available examples
  %(prog)s vec_tile::test_vec_add_tiling_basic    Run a specific case
        """,
    )
    parser.add_argument(
        "example_id",
        type=str,
        nargs="?",
        help="Run a specific case (e.g., vec_tile::test_vec_add_tiling_basic). If omitted, all cases run.",
    )
    parser.add_argument("--list", action="store_true", help="List all available examples and exit")
    parser.add_argument(
        "--run_mode",
        type=str,
        nargs="?",
        default="npu",
        choices=["npu", "sim"],
        help="Execution mode (default: npu; PyPTO Pro kernels only run on NPU)",
    )

    args = parser.parse_args()

    examples = {
        "cube_tile::test_cube_matmul_tiling_basic": {
            "name": "Cube matmul basic tiling",
            "description": "Matmul with a single (32, 64, 32) tile shape on dynamic M/K/N shapes",
            "function": test_cube_matmul_tiling_basic,
        },
        "cube_tile::test_cube_matmul_different_tile_shapes_result": {
            "name": "Cube matmul result consistency across tile shapes",
            "description": "Two Cube tile shapes produce the same matmul result on dynamic M/K/N shapes",
            "function": test_cube_matmul_different_tile_shapes_result,
        },
        "cube_tile::test_cube_matmul_different_tile_shapes_runtime": {
            "name": "Cube matmul runtime across tile shapes",
            "description": "Timing comparison for two Cube tile shapes on dynamic M/K/N shapes",
            "function": test_cube_matmul_different_tile_shapes_runtime,
        },
        "vec_tile::test_vec_add_tiling_basic": {
            "name": "Vec add basic tiling",
            "description": "Elementwise add with a single (32, 64) tile shape on dynamic shapes",
            "function": test_vec_add_tiling_basic,
        },
        "vec_tile::test_vec_add_different_tile_shapes_result": {
            "name": "Vec add result consistency across tile shapes",
            "description": "Three Vec tile shapes produce the same add result on dynamic shapes",
            "function": test_vec_add_different_tile_shapes_result,
        },
        "vec_tile::test_vec_add_different_tile_shapes_runtime": {
            "name": "Vec add runtime across tile shapes",
            "description": "Timing comparison for two Vec tile shapes on dynamic shapes",
            "function": test_vec_add_different_tile_shapes_runtime,
        },
    }

    if args.list:
        print("\n" + "=" * 60)
        print("Available Examples")
        print("=" * 60 + "\n")
        for ex_id, ex_info in sorted(examples.items()):
            print(f"  ID: {ex_id}")
            print(f"     name: {ex_info['name']}")
            print(f"     description: {ex_info['description']}\n")
        return

    if args.example_id:
        if args.example_id not in examples:
            print(f"ERROR: Invalid case: {args.example_id}")
            print(f"Valid cases are: {', '.join(sorted(examples.keys()))}")
            print("\nUse --list to see all available examples.")
            sys.exit(1)
        examples_to_run = [(args.example_id, examples[args.example_id])]
    else:
        examples_to_run = [(key, info) for key, info in sorted(examples.items())]

    if args.run_mode == "sim":
        print("SKIP: PyPTO Pro kernels do not support simulation mode; run with --run_mode npu on an NPU")
        return

    device_id = get_device_id()
    reason = unsupported_device_reason(device_id)
    if reason is not None:
        print(f"SKIP: {os.path.basename(__file__)}: {reason}")
        return

    print("\n" + "=" * 60)
    print("PyPTO Pro Tiling Operation Examples")
    print("=" * 60 + "\n")

    for ex_id, ex_info in examples_to_run:
        print(f"Running Example {ex_id}: {ex_info['name']}")
        ex_info["function"](device_id)

    if len(examples_to_run) > 1:
        print("=" * 60)
        print("All tiling tests passed!")
        print("=" * 60)


if __name__ == "__main__":
    main()
