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
Kernel Input Argument Examples for PyPTO Pro

This example demonstrates:
- Explicit Tensor input and output arguments
- Dynamic tensor shapes
- Runtime scalar arguments

Note:
The Tensor kernel_input sample demonstrates kernel_unordered_input, which has
no direct Pro equivalent. Pro binds kernel arguments by position; this example
shows the standard Pro input-argument style.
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

from numpy.testing import assert_allclose
import torch
import torch_npu  # noqa: F401


@pl.jit(auto_mutex=True)
def input_args_dynamic_tensor_kernel(
    x: pl.Tensor[[pl.DYNAMIC, 128], pl.DT_FP32],
    y: pl.Tensor[[pl.DYNAMIC, 128], pl.DT_FP32],
    out_add: pl.Tensor[[pl.DYNAMIC, 128], pl.DT_FP32],
    out_mul: pl.Tensor[[pl.DYNAMIC, 128], pl.DT_FP32],
):
    m_size = x.shape[0]
    tile_m = 16
    tt_for_vec_fp32 = pl.TileType(shape=[tile_m, 128], dtype=pl.DT_FP32,
                             target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    slot1 = tile_m * 128 * 4
    x_vec = pl.make_tile_group(type=tt_for_vec_fp32, addrs=0x0000, mutex_ids=[0])
    y_vec = pl.make_tile_group(type=tt_for_vec_fp32, addrs=slot1, mutex_ids=[1])
    out_add_vec = pl.make_tile_group(type=tt_for_vec_fp32, addrs=slot1*2, mutex_ids=[2])
    out_mul_vec = pl.make_tile_group(type=tt_for_vec_fp32, addrs=slot1*3, mutex_ids=[3])
    with pl.section_vector():
        m_circles = (m_size + tile_m - 1) // tile_m
        for i in pl.range(0, m_circles, 1):
            m_loc = i * tile_m
            n_loc = 0
            m_valid = pl.min(m_size - m_loc, tile_m)
            n_valid = 128

            pl.set_validshape(x_vec.current(),  [m_valid, n_valid])
            pl.set_validshape(y_vec.current(),  [m_valid, n_valid])
            pl.set_validshape(out_add_vec.current(),  [m_valid, n_valid])
            pl.set_validshape(out_mul_vec.current(),  [m_valid, n_valid])

            pl.load(x_vec.current(), x, [m_loc, n_loc])
            pl.load(y_vec.current(), y, [m_loc, n_loc])
            pl.add(out_add_vec.current(), x_vec.current(), y_vec.current())
            pl.mul(out_mul_vec.current(), x_vec.current(), y_vec.current())
            pl.store(out_add, out_add_vec.current(), [m_loc, n_loc])
            pl.store(out_mul, out_mul_vec.current(), [m_loc, n_loc])


def test_input_args_dynamic_tensor(device_id=None):
    device = f"npu:{device_id}"

    for batch in [8, 16, 17]:
        x = torch.randn(batch, 128, dtype=torch.float32, device=device)
        y = torch.randn(batch, 128, dtype=torch.float32, device=device)

        out_add = torch.empty_like(x)
        out_mul = torch.empty_like(x)

        input_args_dynamic_tensor_kernel[None, 1](
            x, y, out_add, out_mul
        )

        torch.npu.synchronize()

        golden_add = x + y
        golden_mul = x * y

        assert_allclose(
            out_add.cpu().numpy(),
            golden_add.cpu().numpy(),
            rtol=1e-3,
            atol=1e-3,
        )
        assert_allclose(
            out_mul.cpu().numpy(),
            golden_mul.cpu().numpy(),
            rtol=1e-3,
            atol=1e-3,
        )

        print(f"batch_size={batch} passed")


@pl.jit(auto_mutex=True)
def input_args_scalar_kernel(
    x: pl.Tensor[[pl.DYNAMIC, 128], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, 128], pl.DT_FP32],
    val: pl.DT_FP32,
    flag: pl.DT_BOOL,
):
    m_size = x.shape[0]
    tile_m = 16
    tt_for_vec_fp32 = pl.TileType(shape=[tile_m, 128], dtype=pl.DT_FP32,
                             target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    slot1 = tile_m * 128 * 4
    x_vec = pl.make_tile_group(type=tt_for_vec_fp32, addrs=0x0000, mutex_ids=[0])
    out_vec = pl.make_tile_group(type=tt_for_vec_fp32, addrs=slot1, mutex_ids=[1])

    with pl.section_vector():
        m_circles = (m_size + tile_m - 1) // tile_m
        for i in pl.range(0, m_circles, 1):
            m_loc = i * tile_m
            n_loc = 0
            m_valid = pl.min(m_size - m_loc, tile_m)
            n_valid = 128

            pl.set_validshape(x_vec.current(),  [m_valid, n_valid])
            pl.set_validshape(out_vec.current(),  [m_valid, n_valid])

            pl.load(x_vec.current(), x, [m_loc, n_loc])
            pl.add(out_vec.current(), x_vec.current(), val)
            if flag:
                pl.mul(out_vec.current(), out_vec.current(), 2.0)
            pl.store(out, out_vec.current(), [m_loc, n_loc])


def test_input_args_scalar(device_id=None):
    device = f"npu:{device_id}"

    for flag in [False, True]:
        for batch in [8, 16, 17]:
            x = torch.randn(
                batch,
                128,
                dtype=torch.float32,
                device=device,
            )
            out = torch.empty_like(x)

            input_args_scalar_kernel[None, 1](
                x,
                out,
                1.0,
                flag,
            )

            torch.npu.synchronize()

            golden = x + 1.0
            if flag:
                golden = golden * 2.0

            assert_allclose(
                out.cpu().numpy(),
                golden.cpu().numpy(),
                rtol=1e-3,
                atol=1e-3,
            )

            print(
                f"batch_size={batch}, flag={flag} passed"
            )


def get_device_id():
    """
    Get and validate TILE_FWK_DEVICE_ID from environment variable.

    Returns:
        int: The device ID if valid, None otherwise.
    """
    if 'TILE_FWK_DEVICE_ID' not in os.environ:
        print("Please set the environment variable TILE_FWK_DEVICE_ID before running:")
        print("export TILE_FWK_DEVICE_ID=0")
        return None

    try:
        device_id = int(os.environ['TILE_FWK_DEVICE_ID'])
        return device_id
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
        description="PyPTO Pro Input Argument Examples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                       Run all examples
  %(prog)s input_args_dynamic_tensor::test_input_args_dynamic_tensor         Run dynamic tensor example
  %(prog)s input_args_scalar::test_input_args_scalar                         Run scalar argument example
  %(prog)s --list                                List all available examples
        """,
    )
    parser.add_argument(
        'example_id', type=str, nargs='?', help='Example ID to run. If not specified, all examples will run.'
    )
    parser.add_argument('--list', action='store_true', help='List all available examples and exit')
    args = parser.parse_args()

    # Define available examples
    examples = {
        'input_args_dynamic_tensor::test_input_args_dynamic_tensor': {
            'name': 'Dynamic tensor input arguments',
            'description': 'Explicit Tensor inputs and outputs with dynamic batch dimension',
            'function': test_input_args_dynamic_tensor,
        },
        'input_args_scalar::test_input_args_scalar': {
            'name': 'Scalar input arguments',
            'description': 'Runtime scalar arguments passed with Tensor arguments',
            'function': test_input_args_scalar,
        },
    }

    # List examples if requested
    if args.list:
        print("\n" + "=" * 60)
        print("Available Examples")
        print("=" * 60 + "\n")
        for ex_id, ex_info in sorted(examples.items()):
            print(f"  ID: {ex_id}")
            print(f"     name: {ex_info['name']}")
            print(f"     description: {ex_info['description']}\n")
        return

    # Validate example ID if provided
    if args.example_id is not None:
        if args.example_id not in examples:
            print(f"ERROR: Invalid example ID: {args.example_id}")
            print(f"Valid example IDs are: {', '.join(sorted(examples.keys()))}")
            print("\nUse --list to see all available examples.")
            sys.exit(1)

    print("\n" + "=" * 60)
    print("PyPTO Pro Input Argument Examples")
    print("=" * 60 + "\n")

    # Get and validate device ID
    examples_to_run = []

    if args.example_id is not None:
        examples_to_run = [(args.example_id, examples[args.example_id])]
    else:
        examples_to_run = list(examples.items())

    device_id = get_device_id()
    if device_id is None:
        return
    reason = unsupported_device_reason(device_id)
    if reason:
        print(f"SKIP: {os.path.basename(__file__)}: {reason}")
        return
    torch.npu.set_device(device_id)
    print("Running examples that require NPU hardware...")
    print("(Make sure CANN environment is configured and NPU is available)\n")

    try:
        for ex_id, ex_info in examples_to_run:
            print(f"Running Example {ex_id}: {ex_info['name']}")
            ex_info['function'](device_id)

        if len(examples_to_run) > 1:
            print("=" * 60)
            print("All input argument tests passed!")
            print("=" * 60)

    except Exception as e:
        print(f"\nError: {e}")
        raise


if __name__ == "__main__":
    main()
