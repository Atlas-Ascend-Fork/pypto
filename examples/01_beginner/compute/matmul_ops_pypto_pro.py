#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""
Matrix Multiplication Examples for PyPTO Pro

GM --load--> L1 Buffer --move--> L0A/L0B --matmul--> L0C --store--> GM

CASE:
    matmul::test_matmul_basic       基础矩阵乘
    matmul::test_matmul_batch
    matmul::test_matmul_broadcast
    matmul::test_matmul_broadcast_b
    matmul::test_matmul_trans
    matmul::test_matmul_bias

Usage:
    python matmul_ops_pypto_pro.py                     # Run all examples
    python matmul_ops_pypto_pro.py --list              # List all available examples
    python matmul_ops_pypto_pro.py matmul::test_matmul_basic    # Run a specific case
"""

import argparse
import os
import sys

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

from numpy.testing import assert_allclose
import torch

try:
    import torch_npu
except ImportError as exc:
    print(f"SKIP: torch_npu is not available in this environment ({exc})")
    raise SystemExit(0)

TILE_M = TILE_N = TILE_K = 32

SUPPORTED_DEVICES = ("Ascend950", "Ascend960")


def get_device_id():
    """
    Get and validate TILE_FWK_DEVICE_ID from environment variable.

    Returns:
        int: The device ID if valid, None otherwise.
    """
    if 'TILE_FWK_DEVICE_ID' not in os.environ:
        print("Please set the environment variable TILE_FWK_DEVICE_ID before running:")
        print("  export TILE_FWK_DEVICE_ID=0")
        return None

    try:
        device_id = int(os.environ['TILE_FWK_DEVICE_ID'])
        return device_id
    except ValueError:
        print(f"ERROR: TILE_FWK_DEVICE_ID must be an integer, got: {os.environ['TILE_FWK_DEVICE_ID']}")
        return None


def unsupported_device_reason(device_id: int) -> str | None:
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


# ============================================================================
# 片上缓冲区
# ============================================================================


def mm_tiles(a_transposed, b_transposed):
    a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_M, TILE_K], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat,
                         layout=pl.ZN if a_transposed else pl.NZ, valid_shape=[-1, -1]),
        addrs=0x00000, mutex_ids=[0, 1])
    b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_K, TILE_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat,
                         layout=pl.ZN if b_transposed else pl.NZ, valid_shape=[-1, -1]),
        addrs=0x02000, mutex_ids=[2, 3])
    a_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_M, TILE_K], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Left,
                         compact=1, valid_shape=[-1, -1]),
        addrs=0x0000, mutex_ids=[6])
    b_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_K, TILE_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Right,
                         compact=1, valid_shape=[-1, -1]),
        addrs=0x0000, mutex_ids=[7])
    c_l0c = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_M, TILE_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
                         compact=1, valid_shape=[-1, -1]),
        addrs=0x0000, mutex_ids=[9])
    return a_l1, b_l1, a_l0, b_l0, c_l0c


def bias_tiles():
    bias_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[1, TILE_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat,
                         valid_shape=[-1, -1]),
        addrs=0x04000, mutex_ids=[4, 5])
    bias_bt = pl.make_tile_group(
        type=pl.TileType(shape=[1, TILE_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Bias,
                         valid_shape=[-1, -1]),
        addrs=0x0000, mutex_ids=[8])
    return bias_l1, bias_bt


# ============================================================================
# MATMUL Examples
# ============================================================================


def set_mm_validshape(cur_l1a, cur_l1b, cur_l0a, cur_l0b, cur_l0c, valid_m, valid_k, valid_n):
    pl.set_validshape(cur_l1a, [valid_m, valid_k])
    pl.set_validshape(cur_l1b, [valid_k, valid_n])
    pl.set_validshape(cur_l0a, [valid_m, valid_k])
    pl.set_validshape(cur_l0b, [valid_k, valid_n])
    pl.set_validshape(cur_l0c, [valid_m, valid_n])


# ============================================================================
# MATMUL Examples
# ============================================================================


@pl.jit(auto_mutex=True)
def matmul_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],     # [batch_a, M, K]
    b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],     # [batch_b, K, N]
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],   # [max(batch_a, batch_b), M, N]
):
    a_l1, b_l1, a_l0, b_l0, c_l0c = mm_tiles(False, False)
    with pl.section_cube():
        n_batch = pl.max(a.shape[0], b.shape[0])
        a_last = a.shape[0] - 1
        b_last = b.shape[0] - 1
        m, k, n = a.shape[1], a.shape[2], b.shape[2]
        m_blks = (m + TILE_M - 1) // TILE_M
        n_blks = (n + TILE_N - 1) // TILE_N
        k_blks = (k + TILE_K - 1) // TILE_K
        core_id = pl.get_block_idx()
        core_num = pl.get_block_num()

        n_tasks = n_batch * m_blks
        for task_id in pl.range(core_id, n_tasks, core_num):
            bi = task_id // m_blks
            m_blk = task_id % m_blks
            valid_m = pl.min(m - m_blk * TILE_M, TILE_M)
            for n_blk in pl.range(0, n_blks, 1):
                valid_n = pl.min(n - n_blk * TILE_N, TILE_N)
                cur_l0c = c_l0c.current()
                pl.set_validshape(cur_l0c, [valid_m, valid_n])
                for k_blk in pl.range(0, k_blks, 1):
                    valid_k = pl.min(k - k_blk * TILE_K, TILE_K)
                    cur_l1a = a_l1.next()
                    cur_l1b = b_l1.next()
                    cur_l0a = a_l0.current()
                    cur_l0b = b_l0.current()
                    set_mm_validshape(cur_l1a, cur_l1b, cur_l0a, cur_l0b, cur_l0c, valid_m, valid_k, valid_n)
                    pl.load(cur_l1a, a, [pl.min(bi, a_last), m_blk * TILE_M, k_blk * TILE_K])
                    pl.load(cur_l1b, b, [pl.min(bi, b_last), k_blk * TILE_K, n_blk * TILE_N])
                    pl.move(cur_l0a, cur_l1a)
                    pl.move(cur_l0b, cur_l1b)
                    if k_blk == 0:
                        pl.matmul(cur_l0c, cur_l0a, cur_l0b)
                    else:
                        pl.matmul_acc(cur_l0c, cur_l0c, cur_l0a, cur_l0b)
                pl.store(out, cur_l0c, [bi, m_blk * TILE_M, n_blk * TILE_N])


@pl.jit(auto_mutex=True)
def matmul_trans_right_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],       # [M, K]
    b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],       # [N, K]
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],     # [M, N]
):
    a_l1, b_l1, a_l0, b_l0, c_l0c = mm_tiles(False, True)
    with pl.section_cube():
        m, k, n = a.shape[0], a.shape[1], b.shape[0]
        m_blks = (m + TILE_M - 1) // TILE_M
        n_blks = (n + TILE_N - 1) // TILE_N
        k_blks = (k + TILE_K - 1) // TILE_K
        core_id = pl.get_block_idx()
        core_num = pl.get_block_num()

        for m_blk in pl.range(core_id, m_blks, core_num):
            valid_m = pl.min(m - m_blk * TILE_M, TILE_M)
            for n_blk in pl.range(0, n_blks, 1):
                valid_n = pl.min(n - n_blk * TILE_N, TILE_N)
                cur_l0c = c_l0c.current()
                pl.set_validshape(cur_l0c, [valid_m, valid_n])
                for k_blk in pl.range(0, k_blks, 1):
                    valid_k = pl.min(k - k_blk * TILE_K, TILE_K)
                    cur_l1a = a_l1.next()
                    cur_l1b = b_l1.next()
                    cur_l0a = a_l0.current()
                    cur_l0b = b_l0.current()
                    set_mm_validshape(cur_l1a, cur_l1b, cur_l0a, cur_l0b, cur_l0c, valid_m, valid_k, valid_n)
                    pl.load(cur_l1a, a, [m_blk * TILE_M, k_blk * TILE_K])
                    pl.load(cur_l1b, b, [n_blk * TILE_N, k_blk * TILE_K], order=[1, 0])
                    pl.move(cur_l0a, cur_l1a)
                    pl.move(cur_l0b, cur_l1b)
                    if k_blk == 0:
                        pl.matmul(cur_l0c, cur_l0a, cur_l0b)
                    else:
                        pl.matmul_acc(cur_l0c, cur_l0c, cur_l0a, cur_l0b)
                pl.store(out, cur_l0c, [m_blk * TILE_M, n_blk * TILE_N])


@pl.jit(auto_mutex=True)
def matmul_trans_left_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],       # [K, M]
    b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],       # [K, N]
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],     # [M, N]
):
    a_l1, b_l1, a_l0, b_l0, c_l0c = mm_tiles(True, False)
    with pl.section_cube():
        k, n = a.shape[0], b.shape[1]
        m = a.shape[1]
        m_blks = (m + TILE_M - 1) // TILE_M
        n_blks = (n + TILE_N - 1) // TILE_N
        k_blks = (k + TILE_K - 1) // TILE_K
        core_id = pl.get_block_idx()
        core_num = pl.get_block_num()

        for m_blk in pl.range(core_id, m_blks, core_num):
            valid_m = pl.min(m - m_blk * TILE_M, TILE_M)
            for n_blk in pl.range(0, n_blks, 1):
                valid_n = pl.min(n - n_blk * TILE_N, TILE_N)
                cur_l0c = c_l0c.current()
                pl.set_validshape(cur_l0c, [valid_m, valid_n])
                for k_blk in pl.range(0, k_blks, 1):
                    valid_k = pl.min(k - k_blk * TILE_K, TILE_K)
                    cur_l1a = a_l1.next()
                    cur_l1b = b_l1.next()
                    cur_l0a = a_l0.current()
                    cur_l0b = b_l0.current()
                    set_mm_validshape(cur_l1a, cur_l1b, cur_l0a, cur_l0b, cur_l0c, valid_m, valid_k, valid_n)
                    pl.load(cur_l1a, a, [k_blk * TILE_K, m_blk * TILE_M], order=[1, 0])
                    pl.load(cur_l1b, b, [k_blk * TILE_K, n_blk * TILE_N])
                    pl.move(cur_l0a, cur_l1a)
                    pl.move(cur_l0b, cur_l1b)
                    if k_blk == 0:
                        pl.matmul(cur_l0c, cur_l0a, cur_l0b)
                    else:
                        pl.matmul_acc(cur_l0c, cur_l0c, cur_l0a, cur_l0b)
                pl.store(out, cur_l0c, [m_blk * TILE_M, n_blk * TILE_N])


@pl.jit(auto_mutex=True)
def matmul_bias_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],       # [M, K]
    b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],       # [K, N]
    bias: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],    # [1, N]
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],     # [M, N]
):
    a_l1, b_l1, a_l0, b_l0, c_l0c = mm_tiles(False, False)
    bias_l1, bias_bt = bias_tiles()
    with pl.section_cube():
        m, k, n = a.shape[0], a.shape[1], b.shape[1]
        m_blks = (m + TILE_M - 1) // TILE_M
        n_blks = (n + TILE_N - 1) // TILE_N
        k_blks = (k + TILE_K - 1) // TILE_K
        core_id = pl.get_block_idx()
        core_num = pl.get_block_num()

        for m_blk in pl.range(core_id, m_blks, core_num):
            valid_m = pl.min(m - m_blk * TILE_M, TILE_M)
            for n_blk in pl.range(0, n_blks, 1):
                valid_n = pl.min(n - n_blk * TILE_N, TILE_N)
                cur_l0c = c_l0c.current()
                pl.set_validshape(cur_l0c, [valid_m, valid_n])
                for k_blk in pl.range(0, k_blks, 1):
                    valid_k = pl.min(k - k_blk * TILE_K, TILE_K)
                    cur_l1a = a_l1.next()
                    cur_l1b = b_l1.next()
                    cur_l0a = a_l0.current()
                    cur_l0b = b_l0.current()
                    set_mm_validshape(cur_l1a, cur_l1b, cur_l0a, cur_l0b, cur_l0c, valid_m, valid_k, valid_n)
                    pl.load(cur_l1a, a, [m_blk * TILE_M, k_blk * TILE_K])
                    pl.load(cur_l1b, b, [k_blk * TILE_K, n_blk * TILE_N])
                    pl.move(cur_l0a, cur_l1a)
                    pl.move(cur_l0b, cur_l1b)
                    if k_blk == 0:
                        cur_bias_l1 = bias_l1.next()
                        cur_bias_bt = bias_bt.current()
                        pl.set_validshape(cur_bias_l1, [1, valid_n])
                        pl.set_validshape(cur_bias_bt, [1, valid_n])
                        pl.load(cur_bias_l1, bias, [0, n_blk * TILE_N])
                        pl.move(cur_bias_bt, cur_bias_l1)
                        pl.matmul(cur_l0c, cur_l0a, cur_l0b, cur_bias_bt)
                    else:
                        pl.matmul_acc(cur_l0c, cur_l0c, cur_l0a, cur_l0b)
                pl.store(out, cur_l0c, [m_blk * TILE_M, n_blk * TILE_N])


# ============================================================================
# Test Cases
# ============================================================================


_device = None
_cube_cores = 1


def launch(kernel, *tensors):
    kernel[None, _cube_cores](*tensors)
    torch.npu.synchronize()


def check(out, expected):
    out, expected = out.cpu(), expected.cpu()
    assert_allclose(out.numpy(), expected.numpy(), rtol=1e-3, atol=1e-3)
    print(f"Output:   {out}")
    print(f"Expected: {expected}")


def to_batch(*mats):
    return [x.unsqueeze(0) for x in mats]


M_PAD, K_PAD, N_PAD = 16, TILE_K, 16


def pad_to(x, rows, cols):
    return torch.nn.functional.pad(x, (0, cols - x.shape[-1], 0, rows - x.shape[-2]))


def f32(data):
    return torch.tensor(data, dtype=torch.float32, device=_device)


def test_matmul_basic():
    print("Test: Basic Matrix Multiplication")
    a = pad_to(f32([[1, 2], [3, 4]]), M_PAD, K_PAD)
    b = pad_to(f32([[5, 6], [7, 8]]), K_PAD, N_PAD)
    a3, b3 = to_batch(a, b)
    out = torch.empty(1, M_PAD, N_PAD, dtype=torch.float32, device=_device)
    launch(matmul_kernel, a3, b3, out)
    check(out[0, :2, :2], f32([[19, 22], [43, 50]]))
    print("✓ Basic matrix multiplication completed successfully\n")


def test_matmul_batch():
    print("Test: Batch Matrix Multiplication")
    a = pad_to(f32([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]), M_PAD, K_PAD)
    b = pad_to(f32([[[5, 6], [7, 8]], [[1, 2], [3, 4]]]), K_PAD, N_PAD)
    out = torch.empty(2, M_PAD, N_PAD, dtype=torch.float32, device=_device)
    launch(matmul_kernel, a, b, out)
    expected = f32([[[19, 22], [43, 50]], [[23, 34], [31, 46]]])
    check(out[:, :2, :2], expected)
    print("✓ Batch matrix multiplication completed successfully\n")


def test_matmul_broadcast():
    print("Test: Batch Matrix Multiplication with Broadcasting")
    a = pad_to(f32([[[1, 2], [3, 4]]]), M_PAD, K_PAD)
    b = pad_to(f32([[[5, 6], [7, 8]], [[1, 2], [3, 4]]]), K_PAD, N_PAD)
    out = torch.empty(2, M_PAD, N_PAD, dtype=torch.float32, device=_device)
    launch(matmul_kernel, a, b, out)
    expected = f32([[[19, 22], [43, 50]], [[7, 10], [15, 22]]])
    check(out[:, :2, :2], expected)
    print("✓ Batch matrix multiplication with broadcasting completed successfully\n")


def test_matmul_broadcast_b():
    print("Test: Batch Matrix Multiplication with Broadcasting (b)")
    a = pad_to(f32([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]), M_PAD, K_PAD)
    b = pad_to(f32([[[5, 6], [7, 8]]]), K_PAD, N_PAD)
    out = torch.empty(2, M_PAD, N_PAD, dtype=torch.float32, device=_device)
    launch(matmul_kernel, a, b, out)
    expected = f32([[[19, 22], [43, 50]], [[67, 78], [91, 106]]])
    check(out[:, :2, :2], expected)
    print("✓ Batch matrix multiplication with broadcasting (b) completed successfully\n")


def test_matmul_trans():
    print("Test: Matrix Multiplication with Transposition")
    expected = f32([[58, 64], [139, 154]])
    a = pad_to(f32([[1, 2, 3], [4, 5, 6]]), M_PAD, K_PAD)
    b = pad_to(f32([[7, 9, 11], [8, 10, 12]]), N_PAD, K_PAD)
    out = torch.empty(M_PAD, N_PAD, dtype=torch.float32, device=_device)
    launch(matmul_trans_right_kernel, a, b, out)
    print("Trans right:")
    check(out[:2, :2], expected)

    a = pad_to(f32([[1, 4], [2, 5], [3, 6]]), K_PAD, M_PAD)
    b = pad_to(f32([[7, 8], [9, 10], [11, 12]]), K_PAD, N_PAD)
    out = torch.empty(M_PAD, N_PAD, dtype=torch.float32, device=_device)
    launch(matmul_trans_left_kernel, a, b, out)
    print("Trans left:")
    check(out[:2, :2], expected)
    print("✓ Matrix multiplication with transposition completed successfully\n")


def test_matmul_bias():
    print("Test: Matrix Multiplication with Bias")
    a = pad_to(f32([[1, 2], [3, 4]]), M_PAD, K_PAD)
    b = pad_to(f32([[5, 6], [7, 8]]), K_PAD, N_PAD)
    bias = pad_to(f32([[1, 2]]), 1, N_PAD)
    out = torch.empty(M_PAD, N_PAD, dtype=torch.float32, device=_device)
    launch(matmul_bias_kernel, a, b, bias, out)
    check(out[:2, :2], f32([[20, 24], [44, 52]]))
    print("✓ Matrix multiplication with bias completed successfully\n")


def test_matmul_multi_block():
    print("Test: Matrix Multiplication with Multiple Blocks and Tail Tiles")
    m, k, n = 48, 64, 48
    a = torch.randn(m, k, dtype=torch.float32, device=_device)
    b = torch.randn(k, n, dtype=torch.float32, device=_device)
    a3, b3 = to_batch(a, b)
    out = torch.empty(1, m, n, dtype=torch.float32, device=_device)
    launch(matmul_kernel, a3, b3, out)
    expected = torch.matmul(a, b)
    max_diff = (out[0] - expected).abs().max().item()
    print(f"Max difference: {max_diff:.6f}")
    assert_allclose(out[0].cpu().numpy(), expected.cpu().numpy(), rtol=1e-3, atol=1e-3)
    print("✓ Matrix multiplication with multiple blocks and tail tiles completed successfully\n")


# ============================================================================
# Main Function
# ============================================================================


CASES = [
    # (用例名, 测试函数)
    ("matmul::test_matmul_basic", test_matmul_basic),
    ("matmul::test_matmul_batch", test_matmul_batch),
    ("matmul::test_matmul_broadcast", test_matmul_broadcast),
    ("matmul::test_matmul_broadcast_b", test_matmul_broadcast_b),
    ("matmul::test_matmul_trans", test_matmul_trans),
    ("matmul::test_matmul_bias", test_matmul_bias),
    ("matmul::test_matmul_multi_block", test_matmul_multi_block),
]


def main():
    """Run matrix multiplication examples.

    Usage:
        python matmul_ops_pypto_pro.py                     # Run all examples
        python matmul_ops_pypto_pro.py --list              # List all available examples
        python matmul_ops_pypto_pro.py matmul::test_matmul_basic    # Run a specific case
    """
    parser = argparse.ArgumentParser(
        description="PyPTO Pro Matrix Multiplication (matmul) Operation Examples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                              Run all examples
  %(prog)s --list                       List all available examples
  %(prog)s matmul::test_matmul_basic    Run a specific case
        """,
    )
    global _device, _cube_cores
    parser.add_argument("case", nargs="?", help="Case id, e.g. matmul::test_matmul_basic")
    parser.add_argument("--list", action="store_true", help="List all cases")
    args = parser.parse_args()

    if args.list:
        for name, _ in CASES:
            print(f"  {name}")
        return

    if args.case and args.case not in {name for name, _ in CASES}:
        parser.error(f"Invalid case: {args.case}. Use --list to see all available cases.")

    device_id = get_device_id()
    if device_id is None:
        return
    reason = unsupported_device_reason(device_id)
    if reason is not None:
        print(f"SKIP: {os.path.basename(__file__)}: {reason}")
        return
    _device = f"npu:{device_id}"
    torch.npu.set_device(_device)
    _cube_cores = torch.npu.get_stream_limit(torch.npu.current_stream())["cube_core_num"]

    print("\n" + "=" * 60)
    print("PyPTO Pro Matrix Multiplication Examples")
    print("=" * 60 + "\n")

    ran = 0
    for name, func in CASES:
        if args.case and name != args.case:
            continue
        print("=" * 60)
        ran += 1
        func()

    if ran > 1:
        print("=" * 60)
        print("All matmul tests passed!")
        print("=" * 60)


if __name__ == "__main__":
    main()
