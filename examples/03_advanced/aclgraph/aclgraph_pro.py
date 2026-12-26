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
ACLGraph Softmax Example for PyPTO Pro

This example demonstrates:
- A Pro softmax kernel with a dynamic batch dimension
- Eager warmup before graph capture
- Capturing the Pro kernel with torch.npu.NPUGraph
- Replaying the captured graph and validating the output
- Updating the captured input buffer and replaying the graph again

The kernel's batch dimension is dynamic, but graph capture records a concrete
shape. Re-capture the graph when changing the batch size.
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
def softmax_kernel(
    input_tensor: pl.Tensor[[pl.DYNAMIC, 32, 1, 256], pl.DT_FP32],
    output_tensor: pl.Tensor[[pl.DYNAMIC, 32, 1, 256], pl.DT_FP32],
):
    tile_b = 1
    bs_dyn, seqlen, _head, dim = input_tensor.shape  # head is fixed to 1 in this example
    b_loop = bs_dyn // tile_b

    tt_for_vec = pl.TileType(
        shape=[seqlen, dim],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    tt_for_reduce = pl.TileType(
        shape=[seqlen, 1],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        layout=pl.DN,
    )

    slot1 = seqlen * dim * 4
    slot2 = seqlen * 4
    x1 = pl.make_tile_group(type=tt_for_vec, addrs=0x00000, mutex_ids=[0])
    tmp_val = pl.make_tile_group(type=tt_for_vec, addrs=slot1, mutex_ids=[2])
    work_val = pl.make_tile_group(type=tt_for_vec, addrs=slot1 * 2, mutex_ids=[3])
    out_val = pl.make_tile_group(type=tt_for_vec, addrs=slot1 * 3, mutex_ids=[5])
    max_val = pl.make_tile_group(type=tt_for_reduce, addrs=slot1 * 4, mutex_ids=[1])
    sum_val = pl.make_tile_group(type=tt_for_reduce, addrs=slot1 * 4 + slot2, mutex_ids=[4])

    with pl.section_vector():
        src_tile = x1.current()
        max_tile = max_val.current()
        tmp_tile = tmp_val.current()
        work_tile = work_val.current()
        sum_tile = sum_val.current()
        out_tile = out_val.current()

        for b in pl.range(0, b_loop, 1):
            pl.load(src_tile, input_tensor, [b, 0, 0, 0], order=[1, 3])
            pl.maximum(max_tile, src_tile, tmp_tile, dim=0)
            pl.expand_sub(work_tile, src_tile, max_tile, dim=0)
            pl.exp(work_tile, work_tile)
            pl.sum(sum_tile, work_tile, tmp_tile, dim=0)
            pl.expand_div(out_tile, work_tile, sum_tile, dim=0)
            pl.store(output_tensor, out_tile, [b, 0, 0, 0], order=[1, 3])


def test_aclgraph_softmax(device_id=None):
    """Capture and replay a Pro softmax kernel with NPUGraph."""
    if device_id is None:
        device_id = torch.npu.current_device()
    else:
        torch.npu.set_device(device_id)

    device = f"npu:{device_id}"
    shape = (32, 32, 1, 256)
    x = torch.rand(shape, dtype=torch.float32, device=device)
    out = torch.empty_like(x)

    # Warm up and compile the kernel outside graph capture.
    softmax_kernel[None, 1](x, out)
    torch.npu.synchronize()

    golden = torch.softmax(x, dim=-1)
    eager_diff = (out - golden).abs().max().item()
    torch.testing.assert_close(out.cpu(), golden.cpu(), rtol=3e-3, atol=3e-3)
    print(f"Eager max diff: {eager_diff:.6f}")

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        softmax_kernel[None, 1](x, out)
    torch.npu.synchronize()

    # Clear the output after capture so replay must produce the result.
    out.zero_()
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()

    golden = torch.softmax(x, dim=-1)
    replay_diff = (out - golden).abs().max().item()
    torch.testing.assert_close(out.cpu(), golden.cpu(), rtol=3e-3, atol=3e-3)
    print(f"Capture replay max diff: {replay_diff:.6f}")

    # Replay again after updating the captured input buffer in place.
    for replay_idx in range(2):
        x.copy_(torch.randn_like(x))
        out.zero_()
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()

        golden = torch.softmax(x, dim=-1)
        replay_diff = (out - golden).abs().max().item()
        torch.testing.assert_close(out.cpu(), golden.cpu(), rtol=3e-3, atol=3e-3)
        print(f"Replay {replay_idx + 1} max diff: {replay_diff:.6f}")

    print("✓ ACLGraph softmax test passed")
    print()


def get_device_id():
    """Get TILE_FWK_DEVICE_ID from the environment, defaulting to device 0."""
    raw_device_id = os.environ.get("TILE_FWK_DEVICE_ID", "0")
    try:
        return int(raw_device_id)
    except ValueError:
        print(f"ERROR: TILE_FWK_DEVICE_ID must be an integer, got: {raw_device_id}")
        return None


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


def main():
    parser = argparse.ArgumentParser(
        description="PyPTO Pro ACLGraph Example",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s              Run the example
  %(prog)s --list       List all available examples
        """,
    )
    parser.add_argument(
        'example_id', type=str, nargs='?', help='Example ID to run. If not specified, the example will run.'
    )
    parser.add_argument('--list', action='store_true', help='List all available examples and exit')
    args = parser.parse_args()

    examples = {
        'aclgraph_pro::test_aclgraph_softmax': {
            'name': 'Softmax with ACLGraph',
            'description': 'Capture and replay a Pro softmax kernel with NPUGraph',
            'function': test_aclgraph_softmax,
        }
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

    if args.example_id is not None and args.example_id not in examples:
        print(f"ERROR: Invalid example ID: {args.example_id}")
        print(f"Valid example IDs are: {', '.join(sorted(examples.keys()))}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("PyPTO Pro ACLGraph Example")
    print("=" * 60 + "\n")

    examples_to_run = (
        [(args.example_id, examples[args.example_id])]
        if args.example_id is not None
        else list(examples.items())
    )

    device_id = get_device_id()
    if device_id is None:
        raise SystemExit(1)
    reason = unsupported_device_reason(device_id)
    if reason:
        print(f"SKIP: {os.path.basename(__file__)}: {reason}")
        return
    torch.npu.set_device(device_id)

    try:
        for ex_id, ex_info in examples_to_run:
            print(f"Running Example {ex_id}: {ex_info['name']}")
            ex_info['function'](device_id)

    except Exception as e:
        print(f"\nError: {e}")
        raise


if __name__ == "__main__":
    main()
