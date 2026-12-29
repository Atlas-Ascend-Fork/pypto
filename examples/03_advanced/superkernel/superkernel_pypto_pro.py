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
"""PyPTO Pro SuperKernel Early-Start example: exp -> add_one fusion.

Producer ``exp_tile_kernel`` signals ``set_next_task_start`` after its last
store; consumer ``add_one_tile_kernel`` waits via ``wait_pre_task_end`` before
loading. Both use dynamic [rows, cols] (cols <= MAX_N) with set_validshape.
"""

import argparse
import inspect
import os
import sys

# Skip on older interpreters or pypto_pro builds without pl.jit(sk_cap=...).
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
    supports_sk_cap = "sk_cap" in inspect.signature(pl.jit).parameters
except (TypeError, ValueError):
    supports_sk_cap = False
if not supports_sk_cap:
    print("SKIP: the installed pypto_pro does not support pl.jit(sk_cap=...); "
          "install the matching PyPTO Pro build to run this sample")
    raise SystemExit(0)

import torch

try:
    import torch_npu
except ImportError as exc:
    print(f"SKIP: torch_npu is not available in this environment ({exc})")
    raise SystemExit(0)

# Reuse shared problem constants and helpers from the sibling sample.
from superkernel import (
    BLOCK_DIM,
    MAX_N,
    SHAPE,
    TILE_ROWS,
    VA_IN0,
    VA_IN1,
    VA_OUT0,
    VA_OUT1,
    _assert_superkernel_fused,
    get_device_id,
    unsupported_device_reason,
)

EARLY_START_SET_CAP = pl.SkCap.CAP_2_EARLY_START_SET | pl.SkCap.CAP_4_DISABLE_DCCI_ALL
EARLY_START_WAIT_CAP = pl.SkCap.CAP_1_EARLY_START_WAIT | pl.SkCap.CAP_4_DISABLE_DCCI_ALL

# One compiled kernel pair serves all shapes.
TEST_SHAPES = (
    SHAPE,  # (1024, 512) baseline
    (35, 100),  # partial row tile + non-multiple-of-64 cols
    (70, 512),  # partial row tile + MAX_N cols
)


# --- Producer: PyPTO Pro SIMD exp with set_next_task_start ----------------


@pl.jit(auto_mutex=True, sk_cap=EARLY_START_SET_CAP)
def exp_tile_kernel(
    input_tensor: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    output_tensor: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    """Producer: elementwise exp; signals early start after the last store."""
    tile_type = pl.TileType(
        shape=[TILE_ROWS, MAX_N],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    in_group = pl.make_tile_group(type=tile_type, addrs=[VA_IN0, VA_IN1], mutex_ids=[0, 1])
    out_group = pl.make_tile_group(type=tile_type, addrs=[VA_OUT0, VA_OUT1], mutex_ids=[2, 3])
    with pl.section_vector():
        rows = input_tensor.shape[0]
        cols = input_tensor.shape[1]
        num_cores = pl.get_block_num()
        core_id = pl.get_block_idx()
        num_tiles = (rows + TILE_ROWS - 1) // TILE_ROWS
        for tile_id in pl.range(core_id, num_tiles, num_cores):
            row_off = tile_id * TILE_ROWS
            valid_rows = pl.min(TILE_ROWS, rows - row_off)
            in_slot = in_group.next()
            pl.set_validshape(in_slot, [valid_rows, cols])
            pl.load(in_slot, input_tensor, [row_off, 0])
            out_slot = out_group.next()
            pl.set_validshape(out_slot, [valid_rows, cols])
            pl.exp(out_slot, in_slot)
            pl.store(output_tensor, out_slot, [row_off, 0])
        # All stores issued: let the next sub-kernel overlap trailing work.
        pl.system.set_next_task_start(force=True)


# --- Consumer: PyPTO Pro SIMD add-one with wait_pre_task_end --------------


@pl.jit(auto_mutex=True, sk_cap=EARLY_START_WAIT_CAP)
def add_one_tile_kernel(
    input_tensor: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    output_tensor: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    """Consumer: elementwise add-one; waits for the producer before loading."""
    tile_type = pl.TileType(
        shape=[TILE_ROWS, MAX_N],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    in_group = pl.make_tile_group(type=tile_type, addrs=[VA_IN0, VA_IN1], mutex_ids=[0, 1])
    out_group = pl.make_tile_group(type=tile_type, addrs=[VA_OUT0, VA_OUT1], mutex_ids=[2, 3])
    with pl.section_vector():
        rows = input_tensor.shape[0]
        cols = input_tensor.shape[1]
        num_cores = pl.get_block_num()
        core_id = pl.get_block_idx()
        num_tiles = (rows + TILE_ROWS - 1) // TILE_ROWS
        # Loads below consume producer output: wait for it first.
        pl.system.wait_pre_task_end(force=True)
        for tile_id in pl.range(core_id, num_tiles, num_cores):
            row_off = tile_id * TILE_ROWS
            valid_rows = pl.min(TILE_ROWS, rows - row_off)
            in_slot = in_group.next()
            pl.set_validshape(in_slot, [valid_rows, cols])
            pl.load(in_slot, input_tensor, [row_off, 0])
            out_slot = out_group.next()
            pl.set_validshape(out_slot, [valid_rows, cols])
            pl.add(out_slot, in_slot, 1.0)
            pl.store(output_tensor, out_slot, [row_off, 0])


@torch.library.custom_op("pypto_sk_pro::exp", mutates_args=())
def _exp(x: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(x)
    exp_tile_kernel[None, BLOCK_DIM](x, output)
    return output


@_exp.register_fake
def _exp_fake(x):
    return torch.empty_like(x)


@torch.library.custom_op("pypto_sk_pro::add_one", mutates_args=())
def _add_one(x: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(x)
    add_one_tile_kernel[None, BLOCK_DIM](x, output)
    return output


@_add_one.register_fake
def _add_one_fake(x):
    return torch.empty_like(x)


class ExpAddOnePro(torch.nn.Module):
    """``exp(x) + 1``: two PyPTO Pro sub-kernels with Early-Start pairing."""

    def forward(self, x):
        return _add_one(_exp(x))


def test_superkernel_pro(device_id=None) -> None:
    if not device_id:
        device_id = torch_npu.npu.current_device()
    else:
        torch_npu.npu.set_device(device_id)
    device = f"npu:{device_id}"

    torch.manual_seed(0)
    # Numerical check: one compiled kernel pair serves all TEST_SHAPES.
    for shape in TEST_SHAPES:
        cols = shape[-1]
        if cols > MAX_N:
            print(f"ERROR: last dimension {cols} exceeds kernel MAX_N {MAX_N}")
            sys.exit(1)
        x = torch.randn(shape, dtype=torch.float, device=device)
        y = _add_one(_exp(x))
        torch_npu.npu.synchronize()

        golden = torch.exp(x.cpu()) + 1.0
        torch.testing.assert_close(y.cpu(), golden, rtol=1e-4, atol=1e-4)

        print(f"Input shape: {tuple(x.shape)}")
        print(f"Output shape: {tuple(y.shape)}")

    # Each dynamic kernel should have one compiled variant with its early-start bit intact.
    exp_caps = [compiled.sk_cap for compiled in exp_tile_kernel._compiled_by_signature.values()]
    add_one_caps = [compiled.sk_cap for compiled in add_one_tile_kernel._compiled_by_signature.values()]
    assert exp_caps == [EARLY_START_SET_CAP], exp_caps
    assert add_one_caps == [EARLY_START_WAIT_CAP], add_one_caps

    x = torch.randn(SHAPE, dtype=torch.float, device=device)

    # Warm up outside capture (first call JIT-compiles the kernels).
    _exp(x)
    _add_one(x)
    torch_npu.npu.synchronize()

    # Fuse both sub-kernels into one early-start superkernel via npugraph_ex.
    model = torch.compile(
        ExpAddOnePro(),
        backend="npugraph_ex",
        dynamic=False,
        fullgraph=True,
        options={
            "static_kernel_compile": True,
            "super_kernel_optimize": True,
            "super_kernel_optimize_options": {"early_start": 1},
            "clone_input": False,
        },
    )

    y = model(x)
    torch_npu.npu.synchronize()

    golden = torch.exp(x.cpu()) + 1.0
    torch.testing.assert_close(y.cpu(), golden, rtol=1e-4, atol=1e-4)

    verified = _assert_superkernel_fused(
        model, x, expected_subkernels=("exp_tile_kernel", "add_one_tile_kernel"), expect_early_start=True
    )
    if not verified:
        raise AssertionError("SuperKernel fusion verification unavailable: profiler produced no kernel summary data")

    print("PASS: SuperKernel PyPTO Pro early-start example passed (exp + add_one)")


def main():
    """Run the SuperKernel PyPTO Pro Early-Start example."""
    parser = argparse.ArgumentParser(
        description="PyPTO SuperKernel PyPTO Pro Early-Start example (exp + add_one)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s              Run the example
  %(prog)s --list       List all available examples
        """,
    )
    parser.add_argument(
        "example_id", type=str, nargs="?", help="Example ID to run. If not specified, the example will run."
    )
    parser.add_argument("--list", action="store_true", help="List all available examples and exit")

    args = parser.parse_args()

    examples = {
        "superkernel::test_superkernel_pro": {
            "name": "SuperKernel PyPTO Pro Early-Start",
            "description": "PyPTO Pro SIMD exp + add_one with paired early-start, fused by SuperKernel",
            "function": test_superkernel_pro,
            "requires_npu": True,
        }
    }

    if args.list:
        print("\n" + "=" * 60)
        print("Available Examples")
        print("=" * 60 + "\n")
        for ex_id, ex_info in sorted(examples.items()):
            npu_req = " (Requires NPU)" if ex_info["requires_npu"] else " (No NPU required)"
            print(f"  {ex_id}. {ex_info['name']}{npu_req}")
            print(f"     {ex_info['description']}\n")
        return

    if args.example_id is not None and args.example_id not in examples:
        print(f"ERROR: Invalid example ID: {args.example_id}")
        print(f"Valid example IDs are: {', '.join(map(str, sorted(examples.keys())))}")
        print("\nUse --list to see all available examples.")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("PyPTO SuperKernel PyPTO Pro Early-Start Example")
    print("=" * 60 + "\n")

    examples_to_run = (
        [(args.example_id, examples[args.example_id])] if args.example_id is not None else list(examples.items())
    )

    device_id = get_device_id()
    if device_id is None:
        return
    reason = unsupported_device_reason(device_id)
    if reason is not None:
        print(f"SKIP: {os.path.basename(__file__)}: {reason}")
        return
    torch_npu.npu.set_device(device_id)

    try:
        for ex_id, ex_info in examples_to_run:
            print(f"Running Example {ex_id}: {ex_info['name']}")
            ex_info["function"](device_id)
    except Exception as e:
        print(f"\nError: {e}")
        raise


if __name__ == "__main__":
    main()
