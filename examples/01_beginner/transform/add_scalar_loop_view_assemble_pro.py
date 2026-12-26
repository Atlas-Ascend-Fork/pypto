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
add_scalar_loop_view_assemble Example for PyPTO Pro

This sample is the Pro counterpart of the Tensor example with the same name.

It processes a [32, 32, 1, 256] FP32 tensor in a batch loop. Because Pro does
not have Tensor-level view/assemble APIs, each loop iteration loads a [32, 256]
Tile from the 4D input with order=[1, 3], computes the sum, and stores it back
to the corresponding batch slice.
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
def add_scalar_loop_view_assemble_kernel(
    input0: pl.Tensor[[32, 32, 1, 256], pl.DT_FP32],
    input1: pl.Tensor[[32, 32, 1, 256], pl.DT_FP32],
    output: pl.Tensor[[32, 32, 1, 256], pl.DT_FP32],
):
    tt = pl.TileType(shape=[32, 256], dtype=pl.DT_FP32,
                     target_memory=pl.MemorySpace.Vec)
    slot1 = 32 * 256 * 4
    tile_input0 = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    tile_input1 = pl.make_tile_group(type=tt, addrs=slot1, mutex_ids=[1])
    tile_output = pl.make_tile_group(type=tt, addrs=slot1*2, mutex_ids=[2])
    with pl.section_vector():
        for b in pl.range(0, 32, 1):
            pl.load(tile_input0.current(), input0, [b, 0, 0, 0], order=[1, 3])
            pl.load(tile_input1.current(), input1, [b, 0, 0, 0], order=[1, 3])
            pl.add(tile_output.current(), tile_input0.current(), tile_input1.current())
            pl.store(output, tile_output.current(), [b, 0, 0, 0], order=[1, 3])


def test_add_scalar_loop_view_assemble(device):
    """Test a batch loop over a [32, 32, 1, 256] FP32 tensor."""
    torch.manual_seed(0)
    input0 = torch.rand((32, 32, 1, 256), dtype=torch.float32, device=device)
    input1 = torch.rand((32, 32, 1, 256), dtype=torch.float32, device=device)
    output = torch.empty_like(input0)

    add_scalar_loop_view_assemble_kernel[None, 1](input0, input1, output)
    torch.npu.synchronize()

    expected = torch.add(input0, input1)
    max_diff = (output - expected).abs().max().item()
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)
    print(f"Max difference: {max_diff:.6f}")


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
        "add_scalar_loop_view_assemble::test_add_scalar_loop_view_assemble": {
            "name": "Test add_scalar_loop_view_assemble",
            "description": "Batch loop over a [32, 32, 1, 256] FP32 tensor",
            "function": test_add_scalar_loop_view_assemble,
        }
    }

    parser = argparse.ArgumentParser(
        description="PyPTO Pro add_scalar_loop_view_assemble Example",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                      Run all examples
  %(prog)s --list                               List all available examples
  %(prog)s add_scalar_loop_view_assemble::test_add_scalar_loop_view_assemble
        """,
    )
    parser.add_argument(
        'example_id',
        type=str,
        nargs='?',
        help='Run a specific case. If omitted, all cases run.',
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
    print("PyPTO Pro add_scalar_loop_view_assemble Example")
    print("=" * 60 + "\n")

    device = device_init()

    try:
        for ex_id, ex_info in examples_to_run:
            print(f"Running Example {ex_id}: {ex_info['name']}")
            ex_info['function'](device)
            print(f"✓ {ex_id} passed")
            print()

    except Exception as exc:
        print(f"\nError: {exc}")
        raise


if __name__ == "__main__":
    main()
