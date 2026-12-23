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
"""PyPTO Pro row-wise softmax example.

Flattens leading dims to dynamic ``[rows, cols]`` (``cols <= MAX_N``) and shows
two implementations: tile-op ``softmax_kernel`` and VF ``softmax_vf_kernel``.
"""

import argparse
import os
import sys

# Older interpreters or CANN packages without pypto_pro should skip cleanly.
if sys.version_info < (3, 10):
    print(
        f"SKIP: {os.path.basename(__file__)} requires Python 3.10+ (pypto_pro); "
        f"current interpreter is {sys.version.split()[0]}"
    )
    raise SystemExit(0)

try:
    import pypto_pro.language as pl
    from pypto_pro.language import Vf as vf  # noqa: N813
except ImportError as exc:
    print(f"SKIP: pypto_pro is not available in this environment ({exc})")
    raise SystemExit(0)

import torch

try:
    import torch_npu
except ImportError as exc:
    print(f"SKIP: torch_npu is not available in this environment ({exc})")
    raise SystemExit(0)


# --- Constants ---------------------------------
SOFTMAX_SHAPE = (32, 32, 1, 256)
# One compiled kernel serves all shapes.
TEST_SHAPES = (
    SOFTMAX_SHAPE,
    (4, 3, 1, 100),  # partial row tile + non-multiple-of-16 cols
    (7, 5, 1, 512),  # partial row tile + MAX_N cols
)

# Rows are dynamic; cols must stay within the tile width MAX_N.
TILE_ROWS = 16
MAX_N = 512
LANES = 64  # fp32 lanes per vector register
NEG_INF = -1e30  # reduce_max identity
BLOCK_DIM = 1

SUPPORTED_DEVICES = ("Ascend950", "Ascend960")

# UB layout (tile kernel): input/output slots + DN reduction result.
SLOT_BYTES = TILE_ROWS * MAX_N * 4
VA_IN = 0x0000
VA_OUT = VA_IN + SLOT_BYTES
VA_RED = VA_OUT + SLOT_BYTES

# UB layout (VF kernel): double-buffered in/out slots + per-row 1/sum stats.
VF_VA_IN0 = 0x0000
VF_VA_IN1 = VF_VA_IN0 + SLOT_BYTES
VF_VA_OUT0 = VF_VA_IN1 + SLOT_BYTES
VF_VA_OUT1 = VF_VA_OUT0 + SLOT_BYTES
VF_VA_STATS = VF_VA_OUT1 + SLOT_BYTES


# --- Softmax kernel ----------------------------------------------------------


@pl.jit(auto_mutex=True)
def softmax_kernel(
    input_tensor: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    output_tensor: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    """Tile-op row-wise softmax on dynamic [rows, cols] (cols <= MAX_N).

    ``set_validshape`` narrows each tile for partial row/col tails.
    """
    tile_type = pl.TileType(
        shape=[TILE_ROWS, MAX_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]
    )
    red_type = pl.TileType(
        shape=[TILE_ROWS, 1], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.DN, valid_shape=[-1, -1]
    )
    in_group = pl.make_tile_group(type=tile_type, addrs=VA_IN, mutex_ids=[0])
    out_group = pl.make_tile_group(type=tile_type, addrs=VA_OUT, mutex_ids=[1])
    red_group = pl.make_tile_group(type=red_type, addrs=VA_RED, mutex_ids=[2])
    with pl.section_vector():
        rows = input_tensor.shape[0]
        cols = input_tensor.shape[1]
        for row in pl.range(0, rows, TILE_ROWS):
            valid_rows = pl.min(TILE_ROWS, rows - row)
            input_tile = in_group.next()
            out_tile = out_group.next()
            red_tile = red_group.next()
            pl.set_validshape(input_tile, [valid_rows, cols])
            pl.set_validshape(out_tile, [valid_rows, cols])
            pl.set_validshape(red_tile, [valid_rows, 1])
            pl.load(input_tile, input_tensor, [row, 0])

            # stable softmax: x - max -> exp
            pl.maximum(red_tile, input_tile, out_tile, dim=0)
            pl.expand_sub(out_tile, input_tile, red_tile, dim=0)
            pl.exp(out_tile, out_tile)

            # normalize exp by row sum
            pl.sum(red_tile, out_tile, input_tile, dim=0)
            pl.expand_div(out_tile, out_tile, red_tile, dim=0)
            pl.store(output_tensor, out_tile, [row, 0])


# --- Softmax VF register-API kernel ------------------------------------------


@pl.vector_function
def softmax_rows_vf_aligned(in_tile, out_tile, stats_tile, n_rows: pl.DT_INT64, n_cols: pl.DT_INT64):
    """VF row-wise softmax for cols that are multiples of LANES (branch-free)."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    one = vf.full(1.0, preg, dtype=pl.DT_FP32)
    full_regs = n_cols // LANES
    for row in pl.range(0, n_rows):
        base = row * MAX_N

        row_max = vf.full(NEG_INF, preg, dtype=pl.DT_FP32)
        for r in pl.range(0, full_regs):
            reg = vf.load_align(in_tile, base + r * LANES)
            part = vf.reduce_max(reg, preg)
            row_max = vf.max(row_max, part, preg)
        row_max_b = vf.full(row_max, preg)

        row_sum = vf.full(0.0, preg, dtype=pl.DT_FP32)
        for r in pl.range(0, full_regs):
            reg = vf.load_align(in_tile, base + r * LANES)
            exp_reg = vf.exp_sub(reg, row_max_b, preg)
            vf.store_align(out_tile, exp_reg, preg, base + r * LANES)
            part = vf.reduce_sum(exp_reg, preg)
            row_sum = vf.add(row_sum, part, preg)
        row_sum_b = vf.full(row_sum, preg)
        row_sum_inv = vf.div(one, row_sum_b, preg)
        vf.store_align(stats_tile, row_sum_inv, preg, row * LANES)
    # Pass 3 reads exp back from out_tile: avoid VST -> VLD hazard.
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)

    for row in pl.range(0, n_rows):
        base = row * MAX_N
        row_sum_inv = vf.load_align(stats_tile, row * LANES)
        for r in pl.range(0, full_regs):
            exp_reg = vf.load_align(out_tile, base + r * LANES)
            out_reg = vf.mul(exp_reg, row_sum_inv, preg)
            vf.store_align(out_tile, out_reg, preg, base + r * LANES)


@pl.vector_function
def softmax_rows_vf_tail(in_tile, out_tile, stats_tile, n_rows: pl.DT_INT64, n_cols: pl.DT_INT64):
    """VF row-wise softmax with a partial tail chunk, masked by ``tail_mask``."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    one = vf.full(1.0, preg, dtype=pl.DT_FP32)
    full_regs = n_cols // LANES
    tail = n_cols - full_regs * LANES
    tail_mask = vf.update_mask(tail, dtype=pl.DT_FP32)

    for row in pl.range(0, n_rows):
        base = row * MAX_N

        row_max = vf.full(NEG_INF, preg, dtype=pl.DT_FP32)
        for r in pl.range(0, full_regs):
            reg = vf.load_align(in_tile, base + r * LANES)
            part = vf.reduce_max(reg, preg)
            row_max = vf.max(row_max, part, preg)
        reg = vf.load_align(in_tile, base + full_regs * LANES)
        part = vf.reduce_max(reg, tail_mask)
        row_max = vf.max(row_max, part, preg)
        row_max_b = vf.full(row_max, preg)

        row_sum = vf.full(0.0, preg, dtype=pl.DT_FP32)
        for r in pl.range(0, full_regs):
            reg = vf.load_align(in_tile, base + r * LANES)
            exp_reg = vf.exp_sub(reg, row_max_b, preg)
            vf.store_align(out_tile, exp_reg, preg, base + r * LANES)
            part = vf.reduce_sum(exp_reg, preg)
            row_sum = vf.add(row_sum, part, preg)
        reg = vf.load_align(in_tile, base + full_regs * LANES)
        exp_reg = vf.exp_sub(reg, row_max_b, tail_mask)
        vf.store_align(out_tile, exp_reg, tail_mask, base + full_regs * LANES)
        part = vf.reduce_sum(exp_reg, tail_mask)
        row_sum = vf.add(row_sum, part, preg)
        row_sum_b = vf.full(row_sum, preg)
        row_sum_inv = vf.div(one, row_sum_b, preg)
        vf.store_align(stats_tile, row_sum_inv, preg, row * LANES)
    # Pass 3 reads exp back from out_tile: avoid VST -> VLD hazard.
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)

    for row in pl.range(0, n_rows):
        base = row * MAX_N
        row_sum_inv = vf.load_align(stats_tile, row * LANES)
        for r in pl.range(0, full_regs):
            exp_reg = vf.load_align(out_tile, base + r * LANES)
            out_reg = vf.mul(exp_reg, row_sum_inv, preg)
            vf.store_align(out_tile, out_reg, preg, base + r * LANES)
        exp_reg = vf.load_align(out_tile, base + full_regs * LANES)
        out_reg = vf.mul(exp_reg, row_sum_inv, tail_mask)
        vf.store_align(out_tile, out_reg, tail_mask, base + full_regs * LANES)


@pl.jit(auto_mutex=True)
def softmax_vf_kernel(
    input_tensor: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    output_tensor: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    """VF row-wise softmax on dynamic [rows, cols] (cols <= MAX_N).

    Double-buffered input/output groups overlap MTE2/MTE3 with VF compute.
    """
    tile_type = pl.TileType(
        shape=[TILE_ROWS, MAX_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]
    )
    stats_type = pl.TileType(shape=[TILE_ROWS, LANES], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    in_group = pl.make_tile_group(type=tile_type, addrs=[VF_VA_IN0, VF_VA_IN1], mutex_ids=[0, 1])
    out_group = pl.make_tile_group(type=tile_type, addrs=[VF_VA_OUT0, VF_VA_OUT1], mutex_ids=[2, 3])
    stats_group = pl.make_tile_group(type=stats_type, addrs=VF_VA_STATS, mutex_ids=[4])
    with pl.section_vector():
        rows = input_tensor.shape[0]
        cols = input_tensor.shape[1]
        for row in pl.range(0, rows, TILE_ROWS):
            valid_rows = pl.min(TILE_ROWS, rows - row)
            in_tile = in_group.next()
            out_tile = out_group.next()
            stats_tile = stats_group.next()
            pl.set_validshape(in_tile, [valid_rows, cols])
            pl.set_validshape(out_tile, [valid_rows, cols])
            pl.load(in_tile, input_tensor, [row, 0])
            if cols % LANES == 0:
                softmax_rows_vf_aligned(in_tile, out_tile, stats_tile, valid_rows, cols)
            else:
                softmax_rows_vf_tail(in_tile, out_tile, stats_tile, valid_rows, cols)
            pl.store(output_tensor, out_tile, [row, 0])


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


# --- Test --------------------------------------------------------------------


def _run_softmax_test(kernel, pass_message: str, device_id: int | None = None) -> None:
    device_id = _activate_device(device_id)
    device = f"npu:{device_id}"
    torch.manual_seed(0)

    for shape in TEST_SHAPES:
        rows = shape[0] * shape[1] * shape[2]
        cols = shape[-1]
        if cols > MAX_N:
            print(f"ERROR: last dimension {cols} exceeds kernel MAX_N {MAX_N}")
            sys.exit(1)

        x = torch.rand(shape, dtype=torch.float, device=device)
        y = torch.full(shape, float("nan"), dtype=torch.float, device=device)

        kernel[None, BLOCK_DIM](x.view(rows, cols), y.view(rows, cols))
        torch_npu.npu.synchronize()

        golden = torch.softmax(x.cpu(), dim=-1)
        max_diff = (y.cpu() - golden).abs().max().item()
        torch.testing.assert_close(y.cpu(), golden, rtol=3e-3, atol=3e-3)

        print(f"Input shape: {tuple(x.shape)}")
        print(f"Output shape: {tuple(y.shape)}")
        print(f"Max difference: {max_diff:.6f}")

    print(pass_message)


def test_softmax(device_id: int | None = None) -> None:
    """Test tile-op softmax on TEST_SHAPES against ``torch.softmax``."""
    _run_softmax_test(softmax_kernel, "PASS: PyPTO Pro Softmax test passed", device_id)


def test_softmax_vf(device_id: int | None = None) -> None:
    """Test VF softmax on TEST_SHAPES against ``torch.softmax``."""
    _run_softmax_test(softmax_vf_kernel, "PASS: PyPTO Pro Softmax VF test passed", device_id)


def main():
    """Run PyPTO Pro softmax example."""
    parser = argparse.ArgumentParser(
        description="PyPTO Pro Softmax Example",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s softmax::test_softmax
            Run the softmax::test_softmax example
  %(prog)s --list       List all available examples
        """,
    )
    parser.add_argument(
        "example_id", type=str, nargs="?", help="Example ID to run (1). If not specified, the example will run."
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
        "softmax::test_softmax": {
            "name": "Softmax",
            "description": "Row-wise softmax with PyPTO Pro Vec tiles (dynamic [rows, cols], cols <= 512)",
            "function": test_softmax,
        },
        "softmax::test_softmax_vf": {
            "name": "Softmax (VF)",
            "description": "Row-wise softmax with PyPTO Pro VF register API (dynamic [rows, cols], cols <= 512)",
            "function": test_softmax_vf,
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

    if args.run_mode == "sim":
        print("SKIP: PyPTO Pro kernels do not support simulation mode; run with --run_mode npu on an NPU")
        return

    if args.example_id is not None and args.example_id not in examples:
        print(f"ERROR: Invalid example ID: {args.example_id}")
        print(f"Valid example IDs are: {', '.join(map(str, sorted(examples.keys())))}")
        print("\nUse --list to see all available examples.")
        sys.exit(1)

    examples_to_run = (
        [(args.example_id, examples[args.example_id])] if args.example_id is not None else list(examples.items())
    )

    device_id = get_device_id()
    reason = unsupported_device_reason(device_id)
    if reason is not None:
        print(f"SKIP: {os.path.basename(__file__)}: {reason}")
        return

    print("\n" + "=" * 60)
    print("PyPTO Pro Softmax Example")
    print("=" * 60 + "\n")

    for ex_id, ex_info in examples_to_run:
        print(f"Running Example {ex_id}: {ex_info['name']}")
        ex_info["function"](device_id)

    if len(examples_to_run) > 1:
        print("=" * 60)
        print("All softmax tests passed!")
        print("=" * 60)


if __name__ == "__main__":
    main()
