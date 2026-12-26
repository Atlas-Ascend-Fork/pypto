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
Loop Feature Examples for PyPTO Pro

This example demonstrates:
- Basic loop usage with start/stop/step (test_loop_basic)
- Loop with scalar addition (test_add_scalar_loop)
- Loop with dynamic axis (test_add_scalar_loop_dyn_axis)

Each case validates the kernel output against a PyTorch golden reference.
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
def loop_basic_kernel(
    input0: pl.Tensor[[512, 64], pl.DT_FP16],
    input1: pl.Tensor[[512, 64], pl.DT_FP16],
    output0: pl.Tensor[[512, 64], pl.DT_FP16],
    output1: pl.Tensor[[512, 64], pl.DT_FP16],
):
    tile0 = 64
    tile1 = 128
    tt_for_vec0 = pl.TileType(shape=[tile0, 64], dtype=pl.DT_FP16,
                             target_memory=pl.MemorySpace.Vec)
    tt_for_vec1 = pl.TileType(shape=[tile1, 64], dtype=pl.DT_FP16,
                             target_memory=pl.MemorySpace.Vec)
    vec0_size = tile0 * 64 * 2
    vec1_size = tile1 * 64 * 2
    input_0_0_vec = pl.make_tile_group(type=tt_for_vec0, addrs=0x0000, mutex_ids=[0])
    input_0_1_vec = pl.make_tile_group(type=tt_for_vec0, addrs=vec0_size, mutex_ids=[1])
    output_0_vec = pl.make_tile_group(type=tt_for_vec0, addrs=vec0_size*2, mutex_ids=[2])

    input_1_0_vec = pl.make_tile_group(type=tt_for_vec1, addrs=vec0_size*3, mutex_ids=[3])
    input_1_1_vec = pl.make_tile_group(type=tt_for_vec1, addrs=vec0_size*3 + vec1_size, mutex_ids=[4])
    output_1_vec = pl.make_tile_group(type=tt_for_vec1, addrs=vec0_size*3 + vec1_size*2, mutex_ids=[5])

    with pl.section_vector():
        circles_0 = input0.shape[0] // tile0
        for i in pl.range(0, circles_0, 1):
            pl.load(input_0_0_vec.current(), input0, [i * tile0, 0])
            pl.load(input_0_1_vec.current(), input1, [i * tile0, 0])
            pl.add(output_0_vec.current(), input_0_0_vec.current(), input_0_1_vec.current())
            pl.store(output0, output_0_vec.current(), [i * tile0, 0])
        circles_1 = input0.shape[0] // tile1
        for i in pl.range(0, circles_1, 1):
            pl.load(input_1_0_vec.current(), input0, [i * tile1, 0])
            pl.load(input_1_1_vec.current(), input1, [i * tile1, 0])
            pl.add(output_1_vec.current(), input_1_0_vec.current(), input_1_1_vec.current())
            pl.store(output1, output_1_vec.current(), [i * tile1, 0])


def test_loop_basic(device):
    """Test basic loop usage."""
    print("=" * 60)
    print("Test: Basic Loop Usage")
    print("=" * 60)

    s, n = 64, 8
    shape = (n * s, s)
    input_t1 = torch.randn(shape, dtype=torch.float16, device=device)
    input_t2 = torch.randn(shape, dtype=torch.float16, device=device)
    output1 = torch.empty(shape, dtype=torch.float16, device=device)
    output2 = torch.empty(shape, dtype=torch.float16, device=device)
    loop_basic_kernel[None, 1](input_t1, input_t2, output1, output2)

    expected = input_t1 + input_t2
    max_diff1 = (output1 - expected).abs().max().item()
    max_diff2 = (output2 - expected).abs().max().item()
    equal_output_1_2 = (output1 - output2).abs().max().item() < 1e-6
    print(f"Whether output1 equals output2: {equal_output_1_2}")
    assert max_diff1 < 1e-2, "Result mismatch!"
    assert max_diff2 < 1e-2, "Result mismatch!"
    print("✓ Basic loop usage completed successfully")
    print()


def test_add_scalar_loop_dyn_axis(device):
    """Test loop with dynamic axis."""
    print("=" * 60)
    print("Test: Loop with Dynamic Axis (add_scalar_loop_dyn_axis)")
    print("=" * 60)

    shape = (32, 32, 1, 256)
    val = 1.0
    input_data0 = torch.rand(shape, dtype=torch.float, device=device)
    input_data1 = torch.rand(shape, dtype=torch.float, device=device)
    output_data = torch.empty(shape, dtype=torch.float, device=device)
    add_kernel[None, 1](input_data0, input_data1, output_data, val)
    golden = torch.add(input_data0, input_data1) + val

    max_diff = np.abs(output_data.cpu().numpy() - golden.cpu().numpy()).max()
    print(f"Input0 shape: {input_data0.shape}")
    print(f"Input1 shape: {input_data1.shape}")
    print(f"Output shape: {output_data.shape}")
    print(f"Max difference: {max_diff:.6f}")

    assert_allclose(output_data.cpu().numpy(), golden.cpu().numpy(), rtol=3e-3, atol=3e-3)
    print("✓ add_scalar_loop_dyn_axis test passed")
    print()


# In Pro, the dynamic batch axis is loaded directly, so the Tensor
# add_scalar_loop and add_scalar_loop_dyn_axis examples share this kernel.
@pl.jit(auto_mutex=True)
def add_kernel(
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
            pl.add(output_vec.current(), output_vec.current(), val)
            pl.store(output, output_vec.current(), [b, 0, 0, 0], order=[1, 3])


def test_add_scalar_loop(device):
    """Test loop-based scalar addition."""
    print("=" * 60)
    print("Test: Loop with Scalar Addition (add_scalar_loop)")
    print("=" * 60)

    shape = (32, 32, 1, 256)
    val = 1.0
    x = torch.rand(shape, dtype=torch.float32, device=device)
    y = torch.rand(shape, dtype=torch.float32, device=device)
    z = torch.empty(shape, dtype=torch.float32, device=device)
    add_kernel[None, 1](x, y, z, val)
    golden = torch.add(x, y) + val

    max_diff = np.abs(z.cpu().numpy() - golden.cpu().numpy()).max()
    print(f"Input0 shape : {x.shape}")
    print(f"Input1 shape : {y.shape}")
    print(f"Output shape: {z.shape}")
    print(f"Max difference: {max_diff:.6f}")

    assert_allclose(z.cpu().numpy(), golden.cpu().numpy(), rtol=3e-3, atol=3e-3)
    print("✓ add_scalar_loop test passed")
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
        description="PyPTO Pro Loop Feature Examples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                              Run all examples
  %(prog)s loop_basic::test_loop_basic                  Run basic loop example
  %(prog)s add_scalar_loop::test_add_scalar_loop        Run scalar loop example
  %(prog)s add_scalar_loop_dyn_axis::test_add_scalar_loop_dyn_axis  Run dynamic-axis loop example
  %(prog)s --list                                       List all available examples
        """,
    )
    parser.add_argument('example_id', type=str, nargs='?', help='Run a specific case. If omitted, all cases run.')
    parser.add_argument('--list', action='store_true', help='List available examples')

    args = parser.parse_args()

    examples = {
        'loop_basic::test_loop_basic': {
            'name': 'Test basic loop usage',
            'description': 'Basic loop with start/stop/step',
            'function': test_loop_basic,
        },
        'add_scalar_loop::test_add_scalar_loop': {
            'name': 'Test add_scalar_loop',
            'description': 'Loop-based scalar addition with dynamic batch',
            'function': test_add_scalar_loop,
        },
        'add_scalar_loop_dyn_axis::test_add_scalar_loop_dyn_axis': {
            'name': 'Test add_scalar_loop with dynamic axis',
            'description': 'Loop over a dynamic batch axis',
            'function': test_add_scalar_loop_dyn_axis,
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
    print("PyPTO Pro Loop Examples")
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
            print("All loop tests passed!")
            print("=" * 60)

    except Exception as e:
        print(f"\nError: {e}")
        raise


if __name__ == "__main__":
    main()
