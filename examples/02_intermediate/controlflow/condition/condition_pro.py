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
Condition Function Examples for PyPTO Pro

This example demonstrates conditional control flow in PyPTO Pro kernels:

- Nested loops with conditional statements (if i == 0)
- Dynamic axis with a loop-invariant boolean scalar condition (if flag)
- Dynamic axis with a runtime loop-index condition (if b < 2)
- Dynamic axis with loop-boundary conditions (b == 0 / b == b_circles - 1)

Each case validates the kernel output against a PyTorch golden reference.

Note:
The Tensor version has a separate compile-time bool specialization; this Pro
example uses a runtime bool scalar.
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

import numpy as np
from numpy.testing import assert_allclose
import torch
import torch_npu  # noqa: F401


@pl.jit(auto_mutex=True)
def nested_loops_with_conditions_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    y: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    x_len = a.shape[0]
    y_len = a.shape[1]
    tt_for_vec_fp32 = pl.TileType(shape=[1, 8], dtype=pl.DT_FP32,
                             target_memory=pl.MemorySpace.Vec)
    a1 = pl.make_tile_group(type=tt_for_vec_fp32, addrs=0x0000, mutex_ids=[0])
    b1 = pl.make_tile_group(type=tt_for_vec_fp32, addrs=0x0020, mutex_ids=[1])
    y1 = pl.make_tile_group(type=tt_for_vec_fp32, addrs=0x0040, mutex_ids=[2])


    with pl.section_vector():
        for i in pl.range(0, x_len, 1):
            for j in pl.range(0, y_len, 1):
                pl.set_validshape(a1.current(),  [1, 1])
                pl.set_validshape(b1.current(),  [1, 1])
                pl.set_validshape(y1.current(),  [1, 1])
                pl.load(a1.current(), a, [i, j])
                pl.load(b1.current(), b, [i, j])
                if i == 0:
                    pl.add(y1.current(), a1.current(), b1.current())
                else:
                    pl.sub(y1.current(), a1.current(), b1.current())
                pl.store(y, y1.current(), [i, j])


def test_nested_loops_with_conditions(device):
    """Test nested loops with conditional statements."""
    print("=" * 60)
    print("Test: Nested Loops with Conditional Statements")
    print("=" * 60)

    shape = (2, 2)
    dtype = torch.float
    a = torch.rand(shape, dtype=dtype, device=device)
    b = torch.rand(shape, dtype=dtype, device=device)
    y = torch.zeros(shape, dtype=dtype, device=device)
    nested_loops_with_conditions_kernel[None, 1](a, b, y)
    golden = torch.zeros(shape, dtype=dtype, device=device)
    golden[0] = a[0] + b[0]
    golden[1] = a[1] - b[1]
    golden = golden.cpu()

    assert_allclose(y.cpu().numpy(), golden.cpu().numpy(), rtol=1e-3, atol=1e-3)
    print(f"Output: {y.cpu()}")
    print(f"Expected: {golden.cpu()}")
    print("✓ Nested loops with conditional statements completed successfully")
    print()


# Runtime-flag variant; Tensor has a separate compile-time specialization.
@pl.jit(auto_mutex=True)
def add_scalar_loop_dyn_axis_static_cond_kernel_dynamic(
    input0: pl.Tensor[[pl.DYNAMIC, 32, 1, 256], pl.DT_FP32],
    input1: pl.Tensor[[pl.DYNAMIC, 32, 1, 256], pl.DT_FP32],
    output: pl.Tensor[[pl.DYNAMIC, 32, 1, 256], pl.DT_FP32],
    val: pl.DT_FP32,
    flag: pl.DT_BOOL,
):
    b_circles = input0.shape[0]
    tt_for_vec = pl.TileType(shape=[32, 256], dtype=pl.DT_FP32,
                             target_memory=pl.MemorySpace.Vec)
    slot1 = 32 * 256 * 4
    input_0_vec = pl.make_tile_group(type=tt_for_vec, addrs=0x0000, mutex_ids=[0])
    input_1_vec = pl.make_tile_group(type=tt_for_vec, addrs=slot1, mutex_ids=[1])
    output_vec = pl.make_tile_group(type=tt_for_vec, addrs=slot1+slot1, mutex_ids=[2])

    with pl.section_vector():
        for b in pl.range(0, b_circles, 1):
            pl.load(input_0_vec.current(), input0, [b, 0, 0, 0], order=[1, 3])
            pl.load(input_1_vec.current(), input1, [b, 0, 0, 0], order=[1, 3])
            pl.add(output_vec.current(), input_0_vec.current(), input_1_vec.current())
            if flag:
                pl.add(output_vec.current(), output_vec.current(), val)
            pl.store(output, output_vec.current(), [b, 0, 0, 0], order=[1, 3])

def test_add_scalar_loop_dyn_axis_static_cond(device):
    """Test dynamic axis with a runtime bool condition."""
    print("=" * 60)
    print("Test: Dynamic Axis with Runtime Bool Condition")
    print("=" * 60)

    shape = (32, 32, 1, 256)
    val = 1.0
    input_data0 = torch.rand(shape, dtype=torch.float, device=device)
    input_data1 = torch.rand(shape, dtype=torch.float, device=device)
    print(f"Input0 shape: {input_data0.shape}")
    print(f"Input1 shape: {input_data1.shape}")

    output_data = torch.empty(shape, dtype=torch.float, device=device)
    add_scalar_loop_dyn_axis_static_cond_kernel_dynamic[None, 1](
        input_data0, input_data1, output_data, val, False
    )
    golden = torch.add(input_data0, input_data1)
    max_diff = np.abs(output_data.cpu().numpy() - golden.cpu().numpy()).max()
    print(f"Output shape (flag=False): {output_data.shape}")
    print(f"Max difference (flag=False): {max_diff:.6f}")
    assert_allclose(
        output_data.cpu().numpy(),
        golden.cpu().numpy(),
        rtol=3e-3,
        atol=3e-3
    )

    output_data2 = torch.empty(shape, dtype=torch.float, device=device)
    add_scalar_loop_dyn_axis_static_cond_kernel_dynamic[None, 1](
        input_data0, input_data1, output_data2, val, True
    )

    golden2 = torch.add(input_data0, input_data1) + val
    max_diff2 = np.abs(output_data2.cpu().numpy() - golden2.cpu().numpy()).max()
    print(f"Max difference (flag=True): {max_diff2:.6f}")
    assert_allclose(
        output_data2.cpu().numpy(),
        golden2.cpu().numpy(),
        rtol=3e-3,
        atol=3e-3,
    )

@pl.jit(auto_mutex=True)
def add_scalar_loop_dyn_axis_dyn_cond_kernel(
    input0: pl.Tensor[[pl.DYNAMIC, 32, 1, 256], pl.DT_FP32],
    input1: pl.Tensor[[pl.DYNAMIC, 32, 1, 256], pl.DT_FP32],
    output: pl.Tensor[[pl.DYNAMIC, 32, 1, 256], pl.DT_FP32],
    val: pl.DT_FP32,
):
    b_circles = input0.shape[0]
    tt_for_vec = pl.TileType(shape=[32, 256], dtype=pl.DT_FP32,
                             target_memory=pl.MemorySpace.Vec)
    slot1 = 32 * 256 * 4
    input_0_vec = pl.make_tile_group(type=tt_for_vec, addrs=0x0000, mutex_ids=[0])
    input_1_vec = pl.make_tile_group(type=tt_for_vec, addrs=slot1, mutex_ids=[1])
    output_vec = pl.make_tile_group(type=tt_for_vec, addrs=slot1+slot1, mutex_ids=[2])

    with pl.section_vector():
        for b in pl.range(0, b_circles, 1):
            pl.load(input_0_vec.current(), input0, [b, 0, 0, 0], order=[1, 3])
            pl.load(input_1_vec.current(), input1, [b, 0, 0, 0], order=[1, 3])
            pl.add(output_vec.current(), input_0_vec.current(), input_1_vec.current())
            if b < 2:
                pl.add(output_vec.current(), output_vec.current(), val)
            pl.store(output, output_vec.current(), [b, 0, 0, 0], order=[1, 3])

def test_add_scalar_loop_dynamic_axis_dynamic_cond(device):
    """Test dynamic axis with dynamic (runtime) condition."""
    print("=" * 60)
    print("Test: Dynamic Axis with Dynamic Condition")
    print("=" * 60)

    shape = (32, 32, 1, 256)
    val = 1.0
    input_data0 = torch.rand(shape, dtype=torch.float, device=device)
    input_data1 = torch.rand(shape, dtype=torch.float, device=device)
    output_data = torch.empty(shape, dtype=torch.float, device=device)
    add_scalar_loop_dyn_axis_dyn_cond_kernel[None, 1](input_data0, input_data1, output_data, val)

    golden = torch.add(input_data0, input_data1)
    golden[0:2, ...] = golden[0:2, ...] + val

    max_diff = np.abs(output_data.cpu().numpy() - golden.cpu().numpy()).max()
    print(f"Input0 shape: {input_data0.shape}")
    print(f"Input1 shape: {input_data1.shape}")
    print(f"Output shape: {output_data.shape}")
    print(f"Max difference: {max_diff:.6f}")

    assert_allclose(output_data.cpu().numpy(), golden.cpu().numpy(), rtol=3e-3, atol=3e-3)
    print("✓ add_scalar_loop_dyn_axis_dyn_cond test passed")
    print()


@pl.jit(auto_mutex=True)
def add_scalar_loop_dyn_axis_dyn_loop_cond_kernel(
    input0: pl.Tensor[[pl.DYNAMIC, 32, 1, 256], pl.DT_FP32],
    input1: pl.Tensor[[pl.DYNAMIC, 32, 1, 256], pl.DT_FP32],
    output: pl.Tensor[[pl.DYNAMIC, 32, 1, 256], pl.DT_FP32],
    val: pl.DT_FP32,
):
    b_circles = input0.shape[0]
    tt_for_vec = pl.TileType(shape=[32, 256], dtype=pl.DT_FP32,
                             target_memory=pl.MemorySpace.Vec)
    slot1 = 32 * 256 * 4
    input_0_vec = pl.make_tile_group(type=tt_for_vec, addrs=0x0000, mutex_ids=[0])
    input_1_vec = pl.make_tile_group(type=tt_for_vec, addrs=slot1, mutex_ids=[1])
    output_vec = pl.make_tile_group(type=tt_for_vec, addrs=slot1+slot1, mutex_ids=[2])

    with pl.section_vector():
        for b in pl.range(0, b_circles, 1):
            pl.load(input_0_vec.current(), input0, [b, 0, 0, 0], order=[1, 3])
            pl.load(input_1_vec.current(), input1, [b, 0, 0, 0], order=[1, 3])
            pl.add(output_vec.current(), input_0_vec.current(), input_1_vec.current())
            # Pro equivalent of loop-boundary checks: compare with first/last index.
            if b == 0:
                pl.add(output_vec.current(), output_vec.current(), val)
            elif b == b_circles - 1:
                pl.add(output_vec.current(), output_vec.current(), val)
                pl.add(output_vec.current(), output_vec.current(), 1.0)
            pl.store(output, output_vec.current(), [b, 0, 0, 0], order=[1, 3])


def test_add_scalar_loop_dynamic_axis_dynamic_loop_cond(device):
    print("=" * 60)
    print("Test: Dynamic Axis with Loop-Boundary Index Checks")
    print("=" * 60)

    shape = (32, 32, 1, 256)
    val = 1.0
    input_data0 = torch.rand(shape, dtype=torch.float, device=device)
    input_data1 = torch.rand(shape, dtype=torch.float, device=device)
    output_data = torch.empty(shape, dtype=torch.float, device=device)
    add_scalar_loop_dyn_axis_dyn_loop_cond_kernel[None, 1](input_data0, input_data1, output_data, val)

    golden = torch.add(input_data0, input_data1)
    golden[0:1, ...] = golden[0:1, ...] + val
    golden[31:32, ...] = golden[31:32, ...] + val + 1

    max_diff = np.abs(output_data.cpu().numpy() - golden.cpu().numpy()).max()
    print(f"Input0 shape: {input_data0.shape}")
    print(f"Input1 shape: {input_data1.shape}")
    print(f"Output shape: {output_data.shape}")
    print(f"Max difference: {max_diff:.6f}")

    assert_allclose(output_data.cpu().numpy(), golden.cpu().numpy(), rtol=3e-3, atol=3e-3)
    print("✓ add_scalar_loop_dyn_axis_dyn_loop_cond test passed")
    print()


def get_device():
    """
    Get and validate TILE_FWK_DEVICE_ID from environment variable.

    Returns:
        string: The device ID if valid, None otherwise.
    """
    if 'TILE_FWK_DEVICE_ID' not in os.environ:
        print("Please set the environment variable TILE_FWK_DEVICE_ID before running:")
        print("  export TILE_FWK_DEVICE_ID=0")
        return None

    try:
        device_id = int(os.environ['TILE_FWK_DEVICE_ID'])
        return f"npu:{device_id}"
    except ValueError:
        print(f"ERROR: TILE_FWK_DEVICE_ID must be an integer, got: {os.environ['TILE_FWK_DEVICE_ID']}")
        return None

SUPPORTED_DEVICE = "Ascend950"


def unsupported_device_reason(device_id):
    """Return a skip reason when the device cannot run PyPTO Pro samples."""
    try:
        if isinstance(device_id, str):
            device_id = int(device_id.rsplit(":", 1)[-1])
        name = torch_npu.npu.get_device_name(device_id)
    except Exception as exc:
        return f"cannot query NPU device: {exc}"
    if SUPPORTED_DEVICE not in name:
        return f"requires an {SUPPORTED_DEVICE} series device, got {name!r}"
    return None


def main():
    parser = argparse.ArgumentParser(
        description="PyPTO Pro Condition Function Examples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                                                          Run all examples
  %(prog)s nested_loops_with_conditions::test_nested_loops_with_conditions          Run nested loops example
  %(prog)s dyn_axis_static_cond::test_add_scalar_loop_dyn_axis_static_cond          Run bool condition example
  %(prog)s dyn_axis_dyn_cond::test_add_scalar_loop_dynamic_axis_dynamic_cond        Run dynamic condition example
  %(prog)s dyn_axis_dyn_loop_cond::test_add_scalar_loop_dynamic_axis_dynamic_loop_cond  Run loop-boundary example
  %(prog)s --list                                                                   List all examples
        """,
    )
    parser.add_argument('example_id', type=str, nargs='?', help='Run a specific case. If omitted, all cases run.')
    parser.add_argument('--list', action='store_true', help='List available examples')

    args = parser.parse_args()

    examples = {
        'nested_loops_with_conditions::test_nested_loops_with_conditions': {
            'name': 'Nested loops with conditional statements',
            'description': 'Basic if/else inside nested loops',
            'function': test_nested_loops_with_conditions,
        },
        'dyn_axis_static_cond::test_add_scalar_loop_dyn_axis_static_cond': {
            'name': 'Dynamic axis with runtime bool condition',
            'description': (
                'Runtime bool flag controls loop body behavior; '
                'Tensor compile-time specialization is not ported'
            ),
            'function': test_add_scalar_loop_dyn_axis_static_cond,
        },
        'dyn_axis_dyn_cond::test_add_scalar_loop_dynamic_axis_dynamic_cond': {
            'name': 'Dynamic axis with dynamic condition',
            'description': 'Runtime index comparison (if idx < 2) in loop',
            'function': test_add_scalar_loop_dynamic_axis_dynamic_cond,
        },
        'dyn_axis_dyn_loop_cond::test_add_scalar_loop_dynamic_axis_dynamic_loop_cond': {
            'name': 'Dynamic axis with loop-boundary index checks',
            'description': 'First/last iteration handled by index comparison',
            'function': test_add_scalar_loop_dynamic_axis_dynamic_loop_cond,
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

    if args.example_id is not None:
        if args.example_id not in examples:
            print(f"ERROR: Invalid example ID: {args.example_id}")
            print(f"Valid example IDs are: {', '.join(sorted(examples.keys()))}")
            sys.exit(1)

    print("\n" + "=" * 60)
    print("PyPTO Pro Condition Function Examples")
    print("=" * 60 + "\n")

    if args.example_id is not None:
        examples_to_run = [(args.example_id, examples[args.example_id])]
    else:
        examples_to_run = list(examples.items())

    device_id = get_device()
    if device_id is None:
        return
    reason = unsupported_device_reason(device_id)
    if reason:
        print(f"SKIP: {os.path.basename(__file__)}: {reason}")
        return
    torch.npu.set_device(device_id)

    try:
        for ex_id, ex_info in examples_to_run:
            print(f"Running Example {ex_id}: {ex_info['name']}")
            ex_info['function'](device_id)

        if len(examples_to_run) > 1:
            print("=" * 60)
            print("All condition tests passed!")
            print("=" * 60)

    except Exception as e:
        print(f"\nError: {e}")
        raise

if __name__ == "__main__":
    main()
