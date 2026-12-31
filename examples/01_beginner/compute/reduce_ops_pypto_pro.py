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
Reduction Operation Examples for PyPTO Pro.

The PyPTO version reduces an N-D tensor with one line:
    out[:] = pypto.sum(a, dim=dim, keepdim=keepdim)

Usage:
    python reduce_ops_pypto_pro.py                         # Run all examples
    python reduce_ops_pypto_pro.py --list                  # List all available examples
    python reduce_ops_pypto_pro.py reduce::test_sum_basic  # Run a specific case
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

import torch

try:
    import torch_npu
except ImportError as exc:
    print(f"SKIP: torch_npu is not available in this environment ({exc})")
    raise SystemExit(0)

ROWS, COLS = 32, 64

SUM, MAX, MIN = 0, 1, 2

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


def range_rows(blocks):
    core_id = pl.get_block_idx() // pl.get_subblock_num()
    core_num = pl.get_block_num()
    per = (blocks + core_num - 1) // core_num
    start = core_id * per
    end = pl.min(start + per, blocks)
    return start, end


def reduce_tile(cur_part, cur_x, cur_tmp, kind, dim):
    if kind == SUM:
        pl.sum(cur_part, cur_x, cur_tmp, dim=dim)
    elif kind == MAX:
        pl.maximum(cur_part, cur_x, cur_tmp, dim=dim)
    else:
        pl.minimum(cur_part, cur_x, cur_tmp, dim=dim)


def accumulate(cur_acc, cur_part, kind):
    if kind == SUM:
        pl.add(cur_acc, cur_acc, cur_part)
    elif kind == MAX:
        pl.maximum(cur_acc, cur_acc, cur_part)
    else:
        pl.minimum(cur_acc, cur_acc, cur_part)


# ============================================================================
# Reduction kernels: along the last axis (output [M, 1]) and along the first axis (output [1, N])
# ============================================================================


def reduce_rows(x, out, kind):
    x_type = pl.TileType(shape=[ROWS, COLS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                         valid_shape=[-1, -1])
    blk_type = pl.TileType(shape=[ROWS, COLS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    pad_type = pl.TileType(shape=[ROWS, COLS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                           pad=pl.TilePad.zero if kind == SUM else
                                pl.TilePad.min if kind == MAX else pl.TilePad.max)
    res_type = pl.TileType(shape=[ROWS, 1], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                           layout=pl.DN, valid_shape=[-1, -1])
    x_blk = pl.make_tile_group(type=x_type, addrs=0x00000, mutex_ids=[0, 1])
    pad_blk = pl.make_tile_group(type=pad_type, addrs=0x04000, mutex_ids=[6])
    acc_blk = pl.make_tile_group(type=blk_type, addrs=0x06000, mutex_ids=[7])
    tmp_blk = pl.make_tile_group(type=blk_type, addrs=0x08000, mutex_ids=[2, 3])
    res_blk = pl.make_tile_group(type=res_type, addrs=0x10000, mutex_ids=[4])

    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        n_blks = (n + COLS - 1) // COLS
        start, end = range_rows((m + ROWS - 1) // ROWS)
        for i in pl.range(start, end, 1):
            valid_m = pl.min(m - i * ROWS, ROWS)
            cur_acc = acc_blk.current()
            for j in pl.range(0, n_blks, 1):
                valid_n = pl.min(n - j * COLS, COLS)
                cur_x = x_blk.next()
                cur_pad = pad_blk.current()
                pl.set_validshape(cur_x, [valid_m, valid_n])
                pl.load_tile(cur_x, x, [i, j])
                pl.fillpad(cur_pad, cur_x)
                if j == 0:
                    pl.move(cur_acc, cur_pad)
                else:
                    accumulate(cur_acc, cur_pad, kind)
            cur_res = res_blk.current()
            cur_tmp = tmp_blk.next()
            pl.set_validshape(cur_res, [valid_m, 1])
            reduce_tile(cur_res, cur_acc, cur_tmp, kind, 0)
            pl.store(out, cur_res, [i * ROWS, 0])


def reduce_cols(x, out, kind):
    x_type = pl.TileType(shape=[ROWS, COLS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                         valid_shape=[-1, -1])
    blk_type = pl.TileType(shape=[ROWS, COLS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    pad_type = pl.TileType(shape=[ROWS, COLS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                           pad=pl.TilePad.zero if kind == SUM else
                                pl.TilePad.min if kind == MAX else pl.TilePad.max)
    res_type = pl.TileType(shape=[1, COLS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                           valid_shape=[-1, -1])
    x_blk = pl.make_tile_group(type=x_type, addrs=0x00000, mutex_ids=[0, 1])
    pad_blk = pl.make_tile_group(type=pad_type, addrs=0x04000, mutex_ids=[6])
    acc_blk = pl.make_tile_group(type=blk_type, addrs=0x06000, mutex_ids=[7])
    tmp_blk = pl.make_tile_group(type=blk_type, addrs=0x08000, mutex_ids=[2, 3])
    res_blk = pl.make_tile_group(type=res_type, addrs=0x10000, mutex_ids=[4])

    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        m_blks = (m + ROWS - 1) // ROWS
        start, end = range_rows((n + COLS - 1) // COLS)
        for j in pl.range(start, end, 1):
            valid_n = pl.min(n - j * COLS, COLS)
            cur_acc = acc_blk.current()
            for i in pl.range(0, m_blks, 1):
                valid_m = pl.min(m - i * ROWS, ROWS)
                cur_x = x_blk.next()
                cur_pad = pad_blk.current()
                pl.set_validshape(cur_x, [valid_m, valid_n])
                pl.load_tile(cur_x, x, [i, j])
                pl.fillpad(cur_pad, cur_x)
                if i == 0:
                    pl.move(cur_acc, cur_pad)
                else:
                    accumulate(cur_acc, cur_pad, kind)
            cur_res = res_blk.current()
            cur_tmp = tmp_blk.next()
            pl.set_validshape(cur_res, [1, valid_n])
            reduce_tile(cur_res, cur_acc, cur_tmp, kind, 1)
            pl.store(out, cur_res, [0, j * COLS])


@pl.jit(auto_mutex=True)
def sum_rows_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    reduce_rows(x, out, SUM)


@pl.jit(auto_mutex=True)
def sum_cols_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    reduce_cols(x, out, SUM)


@pl.jit(auto_mutex=True)
def amax_rows_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                     out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    reduce_rows(x, out, MAX)


@pl.jit(auto_mutex=True)
def amax_cols_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                     out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    reduce_cols(x, out, MAX)


@pl.jit(auto_mutex=True)
def amin_rows_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                     out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    reduce_rows(x, out, MIN)


@pl.jit(auto_mutex=True)
def amin_cols_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                     out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    reduce_cols(x, out, MIN)


# ============================================================================
# Element-wise kernels: maximum / minimum of two tensors with the same shape
# ============================================================================


def maxmin_body(a, b, out, kind):
    """out[i, j] = element-wise max (kind=MAX) or min (kind=MIN) of a[i, j] and b[i, j]."""
    blk_type = pl.TileType(shape=[ROWS, COLS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                           valid_shape=[-1, -1])
    a_blk = pl.make_tile_group(type=blk_type, addrs=0x00000, mutex_ids=[0])
    b_blk = pl.make_tile_group(type=blk_type, addrs=0x08000, mutex_ids=[1])
    out_blk = pl.make_tile_group(type=blk_type, addrs=0x10000, mutex_ids=[2])
    with pl.section_vector():
        m, n = a.shape[0], a.shape[1]
        n_blks = (n + COLS - 1) // COLS
        start, end = range_rows((m + ROWS - 1) // ROWS)
        for i in pl.range(start, end, 1):
            valid_m = pl.min(m - i * ROWS, ROWS)
            for j in pl.range(0, n_blks, 1):
                valid_n = pl.min(n - j * COLS, COLS)
                cur_a, cur_b, cur_out = a_blk.next(), b_blk.next(), out_blk.next()
                pl.set_validshape(cur_a, [valid_m, valid_n])
                pl.set_validshape(cur_b, [valid_m, valid_n])
                pl.set_validshape(cur_out, [valid_m, valid_n])
                pl.load_tile(cur_a, a, [i, j])
                pl.load_tile(cur_b, b, [i, j])
                if kind == MAX:
                    pl.maximum(cur_out, cur_a, cur_b)
                else:
                    pl.minimum(cur_out, cur_a, cur_b)
                pl.store_tile(out, cur_out, [i, j])


@pl.jit(auto_mutex=True)
def maximum_kernel(a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                   b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                   out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    maxmin_body(a, b, out, MAX)


@pl.jit(auto_mutex=True)
def minimum_kernel(a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                   b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                   out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    maxmin_body(a, b, out, MIN)


# ============================================================================
# Host-side wrappers: handle dim, keepdim and the rank of the input
# ============================================================================


_device = None
_max_blocks = 1


def launch(kernel, blocks, *tensors):
    kernel[None, min(_max_blocks, blocks)](*tensors)
    torch.npu.synchronize()


def to_2d(t):
    return t.view(1, -1) if t.dim() == 1 else t


def reduce_op(a, dim, keepdim, rows_kernel, cols_kernel):
    dim = dim % a.dim()
    if dim == a.dim() - 1:
        rows = a.numel() // a.shape[-1]
        x = a.reshape(rows, a.shape[-1])
        out = torch.empty(rows, 1, dtype=torch.float32, device=a.device)
        launch(rows_kernel, (rows + ROWS - 1) // ROWS, x, out)
        out = out.reshape(list(a.shape[:-1]) + [1])
    else:
        perm = [dim] + [i for i in range(a.dim()) if i != dim]
        x = a.permute(perm).contiguous()
        rest_shape = list(x.shape[1:])
        x = x.reshape(a.shape[dim], -1)
        out = torch.empty(1, x.shape[1], dtype=torch.float32, device=a.device)
        launch(cols_kernel, (x.shape[1] + COLS - 1) // COLS, x, out)
        out = out.reshape([1] + rest_shape)
        inv = [perm.index(i) for i in range(a.dim())]
        out = out.permute(inv)
    return out if keepdim else out.squeeze(dim)


def sum_op(a, dim, keepdim=False):
    return reduce_op(a, dim, keepdim, sum_rows_kernel, sum_cols_kernel)


def amax_op(a, dim, keepdim=False):
    return reduce_op(a, dim, keepdim, amax_rows_kernel, amax_cols_kernel)


def amin_op(a, dim, keepdim=False):
    return reduce_op(a, dim, keepdim, amin_rows_kernel, amin_cols_kernel)


def maxmin_op(a, b, kernel):
    a2, b2 = to_2d(a), to_2d(b)
    out = torch.empty(a2.shape, dtype=torch.float32, device=a.device)
    launch(kernel, (a2.shape[0] + ROWS - 1) // ROWS, a2, b2, out)
    return out.reshape(a.shape)


def check(out, expected):
    out, expected = out.cpu(), expected.cpu()
    if out.numel() > 32:
        print(f"Shape:    {tuple(out.shape)}, Max diff: {(out - expected).abs().max().item():.6f}")
    else:
        print(f"Output:   {out}")
        print(f"Expected: {expected}")
    torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)


# ============================================================================
# Test Cases (same data as reduce_ops.py)
# ============================================================================


def f32(data):
    return torch.tensor(data, dtype=torch.float32, device=_device)


def test_sum_basic():
    print("Test: Basic Usage of sum Function")
    a = f32([[1, 2, 3], [4, 5, 6]])
    print("keepdim=False:")
    check(sum_op(a, -1, keepdim=False), f32([6, 15]))
    print("keepdim=True:")
    check(sum_op(a, -1, keepdim=True), f32([[6], [15]]))
    print("✓ Basic usage of sum function completed successfully\n")


def test_sum_different_dimensions():
    print("Test: Reducing Along Different Dimensions (sum)")
    a = f32([[[10, 20, 30, 40], [15, 25, 35, 45], [12, 22, 32, 42]],
             [[5, 28, 33, 41], [18, 21, 36, 44], [11, 29, 31, 43]]])
    print("dim=0:")
    check(sum_op(a, 0), f32([[15, 48, 63, 81], [33, 46, 71, 89], [23, 51, 63, 85]]))
    print("dim=1:")
    check(sum_op(a, 1), f32([[37, 67, 97, 127], [34, 78, 100, 128]]))
    print("dim=-1:")
    check(sum_op(a, -1), f32([[100, 120, 108], [107, 119, 114]]))
    print("✓ Reducing along different dimensions completed successfully\n")


def test_amax_basic():
    print("Test: Basic Usage of amax Function")
    a = f32([[1, 2, 3], [4, 5, 6]])
    print("keepdim=False:")
    check(amax_op(a, -1, keepdim=False), f32([3, 6]))
    print("keepdim=True:")
    check(amax_op(a, -1, keepdim=True), f32([[3], [6]]))
    print("✓ Basic usage of amax function completed successfully\n")


def test_amax_different_dimensions():
    print("Test: Reducing Along Different Dimensions (amax)")
    a = f32([[[10, 20, 30, 40], [15, 25, 35, 45], [12, 22, 32, 42]],
             [[5, 28, 33, 41], [18, 21, 36, 44], [11, 29, 31, 43]]])
    print("dim=0:")
    check(amax_op(a, 0), f32([[10, 28, 33, 41], [18, 25, 36, 45], [12, 29, 32, 43]]))
    print("dim=1:")
    check(amax_op(a, 1), f32([[15, 25, 35, 45], [18, 29, 36, 44]]))
    print("dim=-1:")
    check(amax_op(a, -1), f32([[40, 45, 42], [41, 44, 43]]))
    print("✓ Reducing along different dimensions completed successfully\n")


def test_amin_basic():
    print("Test: Basic Usage of amin Function")
    a = f32([[1, 2, 3], [4, 5, 6]])
    print("keepdim=False:")
    check(amin_op(a, -1, keepdim=False), f32([1, 4]))
    print("keepdim=True:")
    check(amin_op(a, -1, keepdim=True), f32([[1], [4]]))
    print("✓ Basic usage of amin function completed successfully\n")


def test_amin_different_dimensions():
    print("Test: Reducing Along Different Dimensions (amin)")
    a = f32([[[10, 20, 30, 40], [15, 25, 35, 45], [12, 22, 32, 42]],
             [[5, 28, 33, 41], [18, 21, 36, 44], [11, 29, 31, 43]]])
    print("dim=0:")
    check(amin_op(a, 0), f32([[5, 20, 30, 40], [15, 21, 35, 44], [11, 22, 31, 42]]))
    print("dim=1:")
    check(amin_op(a, 1), f32([[10, 20, 30, 40], [5, 21, 31, 41]]))
    print("dim=-1:")
    check(amin_op(a, -1), f32([[10, 15, 12], [5, 18, 11]]))
    print("✓ Reducing along different dimensions completed successfully\n")


def test_maximum_basic():
    print("Test: Basic Usage of maximum Function")
    print("1-D input:")
    check(maxmin_op(f32([0, 2, 4]), f32([3, 1, 3]), maximum_kernel), f32([3, 2, 4]))
    print("2-D input:")
    check(maxmin_op(f32([[1, 2, 3], [4, 5, 6]]), f32([[0, 9, 2], [1, 3, 10]]), maximum_kernel),
          f32([[1, 9, 3], [4, 5, 10]]))
    print("✓ Basic usage of maximum function completed successfully\n")


def test_minimum_basic():
    print("Test: Basic Usage of minimum Function")
    print("1-D input:")
    check(maxmin_op(f32([0, 2, 4]), f32([3, 1, 3]), minimum_kernel), f32([0, 1, 3]))
    print("2-D input:")
    check(maxmin_op(f32([[1, 2, 3], [4, 5, 6]]), f32([[0, 9, 2], [1, 3, 10]]), minimum_kernel),
          f32([[0, 2, 2], [1, 3, 6]]))
    print("✓ Basic usage of minimum function completed successfully\n")


def test_maximum_multi_block():
    print("Test: Element-wise maximum with multiple row and column blocks")
    a = torch.randn(70, 100, dtype=torch.float32, device=_device)
    b = torch.randn(70, 100, dtype=torch.float32, device=_device)
    check(maxmin_op(a, b, maximum_kernel), torch.maximum(a, b))
    print("✓ Element-wise maximum with multiple blocks completed successfully\n")


def test_minimum_multi_block():
    print("Test: Element-wise minimum with multiple row and column blocks")
    a = torch.randn(70, 100, dtype=torch.float32, device=_device)
    b = torch.randn(70, 100, dtype=torch.float32, device=_device)
    check(maxmin_op(a, b, minimum_kernel), torch.minimum(a, b))
    print("✓ Element-wise minimum with multiple blocks completed successfully\n")


# ============================================================================
# Main Function
# ============================================================================


CASES = [
    ("reduce::test_sum_basic", test_sum_basic),
    ("reduce::test_sum_different_dimensions", test_sum_different_dimensions),
    ("reduce::test_amax_basic", test_amax_basic),
    ("reduce::test_amax_different_dimensions", test_amax_different_dimensions),
    ("reduce::test_amin_basic", test_amin_basic),
    ("reduce::test_amin_different_dimensions", test_amin_different_dimensions),
    ("reduce::test_maximum_basic", test_maximum_basic),
    ("reduce::test_minimum_basic", test_minimum_basic),
    ("reduce::test_maximum_multi_block", test_maximum_multi_block),
    ("reduce::test_minimum_multi_block", test_minimum_multi_block),
]


def main():
    """Run reduction examples.

    Usage:
        python reduce_ops_pypto_pro.py                         # Run all examples
        python reduce_ops_pypto_pro.py --list                  # List all available examples
        python reduce_ops_pypto_pro.py reduce::test_sum_basic  # Run a specific case
    """
    parser = argparse.ArgumentParser(
        description="PyPTO Pro Reduction Operation Examples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                            Run all examples
  %(prog)s --list                     List all available examples
  %(prog)s reduce::test_sum_basic     Run a specific case
        """,
    )
    global _device, _max_blocks
    parser.add_argument("case", nargs="?", help="Case id, e.g. reduce::test_sum_basic")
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
    _max_blocks = torch.npu.get_stream_limit(torch.npu.current_stream())["vector_core_num"]
    torch.manual_seed(0)

    print("\n" + "=" * 60)
    print("PyPTO Pro Reduction Operation Examples")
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
        print("All reduce tests passed!")
        print("=" * 60)


if __name__ == "__main__":
    main()
