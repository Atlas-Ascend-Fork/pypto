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
"""PyPTO Pro LayerNorm and RMSNorm examples.

Both kernels run on dynamic [rows, cols] (cols <= MAX_N), narrowing row tiles
with ``set_validshape``; gamma/beta are [1, cols].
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
except ImportError as exc:
    print(f"SKIP: pypto_pro is not available in this environment ({exc})")
    raise SystemExit(0)

import torch

try:
    import torch_npu
except ImportError as exc:
    print(f"SKIP: torch_npu is not available in this environment ({exc})")
    raise SystemExit(0)


# --- Constants (mirror layer_norm.py) ---------------------------------------
BATCH_SIZE = 32
HIDDEN_SIZE = 128
SHAPE = (BATCH_SIZE, HIDDEN_SIZE)
EPS = 1e-6

# One compiled kernel serves all shapes.
TEST_SHAPES = (
    SHAPE,  # 32 rows, 128 cols baseline
    (12, 100),  # partial row tile + non-multiple-of-16 cols
    (35, 512),  # partial row tile + MAX_N cols
)

# Rows are dynamic; cols must stay within MAX_N.
TILE_ROWS = 16
MAX_N = 512
BLOCK_DIM = 1

SUPPORTED_DEVICES = ("Ascend950", "Ascend960")

SLOT_BYTES = TILE_ROWS * MAX_N * 4
ROW_SLOT_BYTES = TILE_ROWS * 1 * 4
PARAM_SLOT_BYTES = 1 * MAX_N * 4
VA_IN = 0x0000
VA_OUT = VA_IN + SLOT_BYTES
VA_WORK = VA_OUT + SLOT_BYTES
VA_RED = VA_WORK + SLOT_BYTES
VA_ROW = VA_RED + SLOT_BYTES
VA_GAMMA = VA_ROW + ROW_SLOT_BYTES
VA_BETA = VA_GAMMA + PARAM_SLOT_BYTES


# --- Normalization kernels ---------------------------------------------------


@pl.jit(auto_mutex=True)
def layer_norm_kernel(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    gamma: pl.Tensor[[1, pl.DYNAMIC], pl.DT_FP32],
    beta: pl.Tensor[[1, pl.DYNAMIC], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    """LayerNorm on dynamic [rows, cols]: y = (x - mean) / sqrt(var + eps) * gamma + beta."""
    tile_type = pl.TileType(
        shape=[TILE_ROWS, MAX_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]
    )
    row_type = pl.TileType(
        shape=[TILE_ROWS, 1], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.DN, valid_shape=[-1, -1]
    )
    # Row-major alias of the reduction buffer: scalar ops (mul/add/rsqrt) need row-major layout.
    row_rm_type = pl.TileType(
        shape=[1, TILE_ROWS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]
    )
    param_type = pl.TileType(
        shape=[1, MAX_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]
    )
    x_group = pl.make_tile_group(type=tile_type, addrs=VA_IN, mutex_ids=[0])
    out_group = pl.make_tile_group(type=tile_type, addrs=VA_OUT, mutex_ids=[1])
    work_group = pl.make_tile_group(type=tile_type, addrs=VA_WORK, mutex_ids=[2])
    red_group = pl.make_tile_group(type=tile_type, addrs=VA_RED, mutex_ids=[3])
    stat_group = pl.make_tile_group(type=row_type, addrs=VA_ROW, mutex_ids=[4])
    stat_rm_group = pl.make_tile_group(type=row_rm_type, addrs=VA_ROW, mutex_ids=[5])
    gamma_group = pl.make_tile_group(type=param_type, addrs=VA_GAMMA, mutex_ids=[6])
    beta_group = pl.make_tile_group(type=param_type, addrs=VA_BETA, mutex_ids=[7])

    with pl.section_vector():
        rows = x.shape[0]
        cols = x.shape[1]
        inv_cols = 1.0 / cols
        gamma_tile = gamma_group.current()
        beta_tile = beta_group.current()
        pl.set_validshape(gamma_tile, [1, cols])
        pl.set_validshape(beta_tile, [1, cols])
        pl.load(gamma_tile, gamma, [0, 0])
        pl.load(beta_tile, beta, [0, 0])

        for row in pl.range(0, rows, TILE_ROWS):
            valid_rows = pl.min(TILE_ROWS, rows - row)
            x_tile = x_group.next()
            work_tile = work_group.next()
            out_tile = out_group.next()
            reduce_tmp = red_group.next()
            row_stat = stat_group.next()
            row_stat_rm = stat_rm_group.next()
            pl.set_validshape(x_tile, [valid_rows, cols])
            pl.set_validshape(work_tile, [valid_rows, cols])
            pl.set_validshape(out_tile, [valid_rows, cols])
            pl.set_validshape(reduce_tmp, [valid_rows, cols])
            pl.set_validshape(row_stat, [valid_rows, 1])
            pl.set_validshape(row_stat_rm, [1, valid_rows])

            pl.load(x_tile, x, [row, 0])
            # mean = sum(x) / cols
            pl.sum(row_stat, x_tile, reduce_tmp, dim=0)
            pl.mul(row_stat_rm, row_stat_rm, inv_cols)
            # centered = x - mean
            pl.expand_sub(work_tile, x_tile, row_stat, dim=0)
            # rstd = 1 / sqrt(sum(centered^2) / cols + eps)
            pl.mul(out_tile, work_tile, work_tile)
            pl.sum(row_stat, out_tile, reduce_tmp, dim=0)
            pl.mul(row_stat_rm, row_stat_rm, inv_cols)
            pl.add(row_stat_rm, row_stat_rm, EPS)
            pl.rsqrt(row_stat_rm, row_stat_rm)
            # y = centered * rstd * gamma + beta
            pl.expand_mul(work_tile, work_tile, row_stat, dim=0)
            pl.expand_mul(work_tile, work_tile, gamma_tile, dim=1)
            pl.expand_add(out_tile, work_tile, beta_tile, dim=1)
            pl.store(out, out_tile, [row, 0])


@pl.jit(auto_mutex=True)
def rms_norm_kernel(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    gamma: pl.Tensor[[1, pl.DYNAMIC], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    """RMSNorm on dynamic [rows, cols]: y = x / sqrt(mean(x^2) + eps) * gamma."""
    tile_type = pl.TileType(
        shape=[TILE_ROWS, MAX_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]
    )
    row_type = pl.TileType(
        shape=[TILE_ROWS, 1], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.DN, valid_shape=[-1, -1]
    )
    row_rm_type = pl.TileType(
        shape=[1, TILE_ROWS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]
    )
    param_type = pl.TileType(
        shape=[1, MAX_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]
    )

    x_tg = pl.make_tile_group(type=tile_type, addrs=VA_IN, mutex_ids=[0])
    tmp_tg = pl.make_tile_group(type=tile_type, addrs=VA_RED, mutex_ids=[1])
    row_stat_tg = pl.make_tile_group(type=row_type, addrs=VA_ROW, mutex_ids=[2])
    row_stat_tg_rm = pl.make_tile_group(type=row_rm_type, addrs=VA_ROW, mutex_ids=[3])
    gamma_tg = pl.make_tile_group(type=param_type, addrs=VA_GAMMA, mutex_ids=[4])
    work_tg = pl.make_tile_group(type=tile_type, addrs=VA_WORK, mutex_ids=[5])

    with pl.section_vector():
        rows = x.shape[0]
        cols = x.shape[1]
        inv_cols = 1.0 / cols
        gamma_tile = gamma_tg.current()
        pl.set_validshape(gamma_tile, [1, cols])
        pl.load(gamma_tile, gamma, [0, 0])
        for row in pl.range(0, rows, TILE_ROWS):
            valid_rows = pl.min(TILE_ROWS, rows - row)
            x_tile = x_tg.next()
            work_tile = work_tg.next()
            tmp_tile = tmp_tg.next()
            row_stat = row_stat_tg.next()
            row_stat_rm = row_stat_tg_rm.next()
            pl.set_validshape(x_tile, [valid_rows, cols])
            pl.set_validshape(work_tile, [valid_rows, cols])
            pl.set_validshape(tmp_tile, [valid_rows, cols])
            pl.set_validshape(row_stat, [valid_rows, 1])
            pl.set_validshape(row_stat_rm, [1, valid_rows])
            pl.load(x_tile, x, [row, 0])
            pl.mul(work_tile, x_tile, x_tile)
            pl.sum(row_stat, work_tile, tmp_tile, dim=0)
            pl.mul(row_stat_rm, row_stat_rm, inv_cols)
            pl.add(row_stat_rm, row_stat_rm, EPS)
            pl.rsqrt(row_stat_rm, row_stat_rm)
            pl.expand_mul(work_tile, x_tile, row_stat, dim=0)
            pl.expand_mul(work_tile, work_tile, gamma_tile, dim=1)
            pl.store(out, work_tile, [row, 0])


# --- Golden references and runtime helpers ---------------------------------


def layernorm_golden(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """PyTorch reference implementation of LayerNorm."""
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    normalized = (x - mean) / torch.sqrt(var + eps)
    return normalized * gamma + beta


def rmsnorm_golden(x: torch.Tensor, gamma: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """PyTorch reference implementation of RMSNorm."""
    rms = torch.sqrt((x**2).mean(dim=-1, keepdim=True) + eps)
    return (x / rms) * gamma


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


# --- Tests -------------------------------------------------------------------


def test_layer_norm(device_id: int | None = None):
    """Test LayerNorm on TEST_SHAPES against the eager PyTorch reference."""
    device_id = _activate_device(device_id)
    device = f"npu:{device_id}"
    torch.manual_seed(0)

    for shape in TEST_SHAPES:
        cols = shape[-1]
        if cols > MAX_N:
            print(f"ERROR: last dimension {cols} exceeds kernel MAX_N {MAX_N}")
            sys.exit(1)

        x = torch.randn(shape, dtype=torch.float, device=device)
        gamma = torch.randn((1, cols), dtype=torch.float, device=device)
        beta = torch.randn((1, cols), dtype=torch.float, device=device)
        out = torch.full(shape, float("nan"), dtype=torch.float, device=device)

        layer_norm_kernel[None, BLOCK_DIM](x, gamma, beta, out)
        torch_npu.npu.synchronize()

        golden = layernorm_golden(x.cpu(), gamma.cpu(), beta.cpu())
        max_diff = (out.cpu() - golden).abs().max().item()
        torch.testing.assert_close(out.cpu(), golden, rtol=1e-3, atol=1e-3)

        print(f"Input shape: {tuple(x.shape)}")
        print(f"Output shape: {tuple(out.shape)}")
        print(f"Max difference: {max_diff:.6f}")

    print("PASS: PyPTO Pro LayerNorm test passed")


def test_rms_norm(device_id: int | None = None) -> None:
    """Test RMSNorm on TEST_SHAPES against the eager PyTorch reference."""
    device_id = _activate_device(device_id)
    device = f"npu:{device_id}"
    torch.manual_seed(0)

    for shape in TEST_SHAPES:
        cols = shape[-1]
        if cols > MAX_N:
            print(f"ERROR: last dimension {cols} exceeds kernel MAX_N {MAX_N}")
            sys.exit(1)

        x = torch.randn(shape, dtype=torch.float, device=device)
        gamma = torch.randn((1, cols), dtype=torch.float, device=device)
        out = torch.full(shape, float("nan"), dtype=torch.float, device=device)

        rms_norm_kernel[None, BLOCK_DIM](x, gamma, out)
        torch_npu.npu.synchronize()

        golden = rmsnorm_golden(x.cpu(), gamma.cpu())
        max_diff = (out.cpu() - golden).abs().max().item()
        torch.testing.assert_close(out.cpu(), golden, rtol=1e-3, atol=1e-3)

        print(f"Input shape: {tuple(x.shape)}")
        print(f"Output shape: {tuple(out.shape)}")
        print(f"Max difference: {max_diff:.6f}")

    print("PASS: PyPTO Pro RMSNorm test passed")


def main():
    """Run PyPTO Pro layer normalization examples."""
    parser = argparse.ArgumentParser(
        description="PyPTO Pro Layer Normalization Examples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s              Run all examples
  %(prog)s --list       List all available examples
  %(prog)s layer_norm::test_layer_norm    Run a specific example
        """,
    )
    parser.add_argument(
        "example_id", type=str, nargs="?", help="Example ID to run. If not specified, all examples will run."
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
        "layer_norm::test_layer_norm": {
            "name": "LayerNorm",
            "description": "Standard Layer Normalization (PyPTO Pro Vec tiles, dynamic [rows, cols], cols <= 512)",
            "function": test_layer_norm,
        },
        "rms_norm::test_rms_norm": {
            "name": "RMSNorm",
            "description": "RMS Normalization (PyPTO Pro Vec tiles, dynamic [rows, cols], cols <= 512)",
            "function": test_rms_norm,
        },
    }

    if args.list:
        print("\n" + "=" * 60)
        print("Available Examples")
        print("=" * 60 + "\n")
        for ex_id, ex_info in sorted(examples.items()):
            print(f"  ID: {ex_id}")
            print(f"    name: {ex_info['name']}")
            print(f"    description: {ex_info['description']}\n")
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
    print("PyPTO Pro Layer Normalization Examples")
    print("=" * 60 + "\n")

    for ex_id, ex_info in examples_to_run:
        print(f"Running Example {ex_id}: {ex_info['name']}")
        ex_info["function"](device_id)

    if len(examples_to_run) > 1:
        print("=" * 60)
        print("All layer normalization tests passed!")
        print("=" * 60)


if __name__ == "__main__":
    main()
