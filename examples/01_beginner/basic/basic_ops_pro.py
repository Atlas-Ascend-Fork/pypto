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
Basic Operations Quick-Start for PyPTO Pro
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


@pl.jit(auto_mutex=True)
def add_kernel(
    a: pl.Tensor[[...], pl.DT_FP16],
    b: pl.Tensor[[...], pl.DT_FP16],
    out: pl.Tensor[[...], pl.DT_FP16],
):
    # shape of tensor
    vec_shape = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16,
                             target_memory=pl.MemorySpace.Vec)
    # 64 * 64 * 2 = 2^13 = 0x2000 (8192 bytes)
    group_a = pl.make_tile_group(type=vec_shape, addrs=0x0000, mutex_ids=[0])
    group_b = pl.make_tile_group(type=vec_shape, addrs=0x2000, mutex_ids=[1])
    group_out = pl.make_tile_group(type=vec_shape, addrs=0x4000, mutex_ids=[2])

    with pl.section_vector():
        vec_a = group_a.current()
        vec_b = group_b.current()
        vec_out = group_out.current()
        pl.load(vec_a, a, [0, 0]) # GM-->UB
        pl.load(vec_b, b, [0, 0]) # GM-->UB
        pl.add(vec_b, vec_a, vec_b)
        pl.mul(vec_out, vec_b, 2)
        pl.store(out, vec_out, [0, 0])


def test_add(device):
    shape = (64, 64)
    torch.manual_seed(0)

    a = torch.randn(shape, dtype=torch.float16, device=device)
    b = torch.randn(shape, dtype=torch.float16, device=device)
    out = torch.zeros(shape, dtype=torch.float16, device=device)

    add_kernel[None, 1](a, b, out)
    torch.npu.synchronize()

    torch.testing.assert_close(out, (a + b) * 2.0, atol=1e-3, rtol=1e-3)


@pl.jit(auto_mutex=True)
def matmul_kernel(
    a: pl.Tensor[[...], pl.DT_BF16],
    b: pl.Tensor[[...], pl.DT_BF16],
    out: pl.Tensor[[...], pl.DT_BF16],
):
    m, k, n = 64, 128, 64
    # a: 64*128*2 = 2^14 = 0x4000
    # b: 128*64*2 = 2^14 = 0x4000
    a_l1 = pl.make_tile_group(type=pl.TileType(shape=[m, k],
        dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat),
        addrs=0x00000, mutex_ids=[0])
    b_l1 = pl.make_tile_group(type=pl.TileType(shape=[k, n],
        dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat),
        addrs=0x04000, mutex_ids=[1])

    # L0A/L0B/L0C
    a_left = pl.make_tile_group(type=pl.TileType(shape=[m, k],
        dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Left),
        addrs=0x00000, mutex_ids=[2])
    b_right = pl.make_tile_group(type=pl.TileType(shape=[k, n],
        dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Right),
        addrs=0x00000, mutex_ids=[3])
    acc = pl.make_tile_group(type=pl.TileType(shape=[m, n],
        dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
        addrs=0x00000, mutex_ids=[4])

    with pl.section_cube():
        # GM--> L1
        pl.load(a_l1.current(), a, [0, 0])
        pl.load(b_l1.current(), b, [0, 0])
        # L1-->L0A
        pl.move(a_left.current(), a_l1.current())
        # L1-->L0B
        pl.move(b_right.current(), b_l1.current())
        # calculate  matmul
        pl.matmul(acc.current(), a_left.current(), b_right.current())
        pl.store(out, acc.current(), [0, 0])


def test_matmul(device):
    m, k, n = 64, 128, 64
    torch.manual_seed(0)

    a = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    b = torch.randn(k, n, dtype=torch.bfloat16, device=device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    matmul_kernel[None, 1](a, b, out)
    torch.npu.synchronize()

    torch.testing.assert_close(out, torch.matmul(a, b), atol=1e-2, rtol=1.6e-2)


@pl.jit(auto_mutex=True)
def sum_kernel(
    a: pl.Tensor[[2, 3], pl.DT_FP32],
    out: pl.Tensor[[2, 1], pl.DT_FP32]
):
    # shape of tensor
    vec_shape = pl.TileType(shape=[8, 8], dtype=pl.DT_FP32,
                            target_memory=pl.MemorySpace.Vec,
                            valid_shape=[2, 3])
    out_shape = pl.TileType(shape=[8, 8], dtype=pl.DT_FP32,
                            target_memory=pl.MemorySpace.Vec,
                            valid_shape=[2, 1])
    # 8*8*4=2^8=0x100
    group_a = pl.make_tile_group(type=vec_shape, addrs=0x000, mutex_ids=[0])
    group_tmp = pl.make_tile_group(type=vec_shape, addrs=0x100, mutex_ids=[1])
    group_out = pl.make_tile_group(type=out_shape, addrs=0x200, mutex_ids=[2])

    with pl.section_vector():
        vec_a = group_a.current()
        vec_tmp = group_tmp.current()
        vec_out = group_out.current()
        pl.load(vec_a, a, [0, 0]) # GM-->UB
        pl.sum(vec_out, vec_a, vec_tmp)     # Pro dim=0: reduce last axis (torch dim=-1)
        pl.store(out, vec_out, [0, 0])


def test_sum(device):
    torch.manual_seed(0)
    a = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32, device=device)
    out = torch.empty((2, 1), dtype=torch.float32, device=device)

    sum_kernel[None, 1](a, out)
    torch.npu.synchronize()

    torch.testing.assert_close(out, torch.sum(a, dim=-1, keepdim=True), atol=1e-3, rtol=1e-3)


@pl.jit(auto_mutex=True)
def dynamic_add_kernel(
    # `pl.DYNAMIC` marks a dynamic dimension support. Static and dynamic dimensions can be mixed.
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16],
    output: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16],
):
    tile_m, tile_n = 32, 32
    rows_x = x.shape[0]
    cols_x = x.shape[1]
    tile_shape = pl.TileType(shape=[tile_m, tile_n], dtype=pl.DT_FP16,
                             target_memory=pl.MemorySpace.Vec,
                             valid_shape=[-1, -1])
    x_val = pl.make_tile_group(type=tile_shape, addrs=0x0000, mutex_ids=[0])
    out_val = pl.make_tile_group(type=tile_shape, addrs=0x0800, mutex_ids=[1])

    with pl.section_vector():
        # two circles for each process.
        # tensor-->block-->tile  block is logical
        block_id = pl.get_block_idx()
        block_num = pl.get_block_num()
        row_tiles = (rows_x + tile_m - 1) // tile_m
        col_tiles = (cols_x + tile_n - 1) // tile_n

        for i in pl.range(block_id, row_tiles, block_num):
            row_offset = i * tile_m
            row_valid = pl.min(tile_m, rows_x - row_offset)
            for j in pl.range(0, col_tiles, 1):
                col_offset = j * tile_n
                col_valid = pl.min(tile_n, cols_x - col_offset)

                pl.set_validshape(x_val.current(),  [row_valid, col_valid])
                pl.set_validshape(out_val.current(),  [row_valid, col_valid])
                pl.load(x_val.current(), x, [row_offset, col_offset])
                pl.mul(out_val.current(), x_val.current(), 2)
                pl.store(output, out_val.current(), [row_offset, col_offset])


def test_dynamic_add(device):
    # Cover full tiles, row/col tails, and tensors smaller than one tile.
    shapes = [
        (512, 512),
        (777, 70),
        (1000, 33),
        (64, 64),
        (65, 33),
    ]

    torch.manual_seed(0)
    for m, n in shapes:
        x = torch.randn((m, n), dtype=torch.float16, device=device)
        out = torch.empty((m, n), dtype=torch.float16, device=device)

        dynamic_add_kernel[None, 8](x, out)
        torch.npu.synchronize()

        torch.testing.assert_close(out, x * 2.0, atol=1e-2, rtol=1e-2)


@pl.jit(mode="simt", max_threads=256)
def erfc_kernel(
    x: pl.Tensor[[64, 64], pl.DT_FP32],
    out: pl.Tensor[[64, 64], pl.DT_FP32],
):
    idx = pl.simt.block_idx().x * pl.simt.block_dim().x + pl.simt.linear_thread_idx()
    if idx < 64 * 64:
        row = idx // 64
        col = idx % 64
        out[row, col] = pl.simt.erfc(x[row, col])



def test_erfc(device):
    shape = (64, 64)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32, device=device)
    out = torch.zeros(shape, dtype=torch.float32, device=device)

    erfc_kernel[16, 256](x, out)
    torch.npu.synchronize()

    torch.testing.assert_close(out, torch.erfc(x), atol=1e-3, rtol=1e-3)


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
        "add": test_add,
        "matmul": test_matmul,
        "sum": test_sum,
        "dynamic_add": test_dynamic_add,
        "erfc": test_erfc,
    }
    parser = argparse.ArgumentParser(description="PyPTO Pro Basic Operations Quick-Start")
    parser.add_argument(
        "-t",
        "--tests",
        nargs="*",
        choices=examples.keys(),
        metavar="TEST",
        help="Test cases to run (default: all). Choices: %(choices)s",
    )
    args = parser.parse_args()
    if args.tests:
        selected = {test: examples[test] for test in args.tests}
    else:
        selected = examples

    device = device_init()
    for name, test_func in selected.items():
        print(f"Running test_{name} ...")
        test_func(device)
        print(f"✓ Test {name} completed successfully")


if __name__ == "__main__":
    main()
