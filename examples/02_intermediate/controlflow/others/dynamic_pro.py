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
Dynamic Shape Examples for PyPTO Pro

This file demonstrates the usage of PyPTO Pro's dynamic shape feature, which allows
kernels to handle inputs with shapes that are not known at compile time.

Key Concepts:
  1. Define dynamic dimensions using pypto_pro.language.DYNAMIC
  2. Only make necessary dimensions dynamic; keep others as concrete values
  3. Use explicit tiling and boundary management on dynamic dimensions

Examples included:
  - dynamic_mul:       Basic dynamic batch dimension with tiling
  - dynamic_partial:   Partial dynamic dimensions (only batch is dynamic, others concrete)
  - dynamic_attention: Multi-head attention with dynamic batch and sequence lengths
  - dynamic_multi_dim: Multiple dynamic dimensions in a single kernel

Usage:
    python dynamic_pro.py                                   # Run all examples
    python dynamic_pro.py --list                            # List all available examples
    python dynamic_pro.py dynamic_mul::test_dynamic_mul     # Run a specific case
"""

import argparse
import os
import sys
from typing import Optional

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
def dynamic_mul_kernel(
    x: pl.Tensor[[pl.DYNAMIC, 128], pl.DT_FP16],
    output: pl.Tensor[[pl.DYNAMIC, 128], pl.DT_FP16],
):
    tile_m = 4
    tile_n = 128
    batch_size_dyn = x.shape[0]
    # Compute number of row tiles: ceil(batch_size / tile_m)
    b_loop = (batch_size_dyn + tile_m - 1) // tile_m

    tt_for_vec_fp16 = pl.TileType(shape=[tile_m, tile_n], dtype=pl.DT_FP16,
                             target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    slot1 = tile_m * tile_n * 2
    x_vec = pl.make_tile_group(type=tt_for_vec_fp16, addrs=0x0000, mutex_ids=[0])
    output_vec = pl.make_tile_group(type=tt_for_vec_fp16, addrs=slot1, mutex_ids=[1])

    with pl.section_vector():
        for b in pl.range(0, b_loop, 1):
            m_loc = b * tile_m
            n_loc = 0
            m_valid = pl.min(x.shape[0] - m_loc, tile_m)
            n_valid = tile_n

            pl.set_validshape(x_vec.current(),  [m_valid, n_valid])
            pl.set_validshape(output_vec.current(),  [m_valid, n_valid])

            pl.load(x_vec.current(), x, [m_loc, n_loc])
            pl.mul(output_vec.current(), x_vec.current(), 2.0)
            pl.store(output, output_vec.current(), [m_loc, n_loc])


def test_dynamic_mul(device_id: int = None):
    """Test dynamic mul with different batch sizes - same kernel, no recompilation."""
    print("=" * 60)
    print("Test: Dynamic Mul with different batch sizes")
    print("=" * 60)

    device = f'npu:{device_id}'
    test_batch_sizes = [8, 16, 17, 35]
    for bs in test_batch_sizes:
        x = torch.randn(bs, 128, dtype=torch.float16, device=device)
        result = torch.zeros(bs, 128, dtype=torch.float16, device=device)
        dynamic_mul_kernel[None, 1](x, result)
        torch.npu.synchronize()

        golden = x * 2.0
        assert_allclose(result.cpu().numpy(), golden.cpu().numpy(), rtol=1e-3, atol=1e-3)
        print(f"  batch_size={bs}: Input shape {x.shape} -> Output shape {result.shape}")

    print("✓ Dynamic mul passed for all batch sizes")
    print()


@pl.jit(auto_mutex=True)
def dynamic_add_kernel(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16],
    y: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16],
    output: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16],
):
    tile_m = 16
    tile_n = 64
    batch_size_dyn = x.shape[0]
    h_size_dyn = x.shape[1]

    # Compute number of row tiles: ceil(batch_size / tile_m)
    b_loop = (batch_size_dyn + tile_m - 1) // tile_m
    h_loop = (h_size_dyn + tile_n - 1) // tile_n
    tt_for_vec_fp16 = pl.TileType(shape=[tile_m, tile_n], dtype=pl.DT_FP16,
                             target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    slot1 = tile_m * tile_n * 2
    x_vec = pl.make_tile_group(type=tt_for_vec_fp16, addrs=0x0000, mutex_ids=[0])
    y_vec = pl.make_tile_group(type=tt_for_vec_fp16, addrs=slot1, mutex_ids=[1])
    output_vec = pl.make_tile_group(type=tt_for_vec_fp16, addrs=slot1*2, mutex_ids=[2])

    with pl.section_vector():
        for b in pl.range(0, b_loop, 1):
            m_loc = b * tile_m
            m_valid = pl.min(x.shape[0] - m_loc, tile_m)
            for h in pl.range(0, h_loop, 1):
                h_loc = h * tile_n
                h_valid = pl.min(x.shape[1] - h_loc, tile_n)

                pl.set_validshape(x_vec.current(),  [m_valid, h_valid])
                pl.set_validshape(y_vec.current(),  [m_valid, h_valid])
                pl.set_validshape(output_vec.current(),  [m_valid, h_valid])

                pl.load(x_vec.current(), x, [m_loc, h_loc])
                pl.load(y_vec.current(), y, [m_loc, h_loc])
                pl.add(output_vec.current(), x_vec.current(), y_vec.current())
                pl.store(output, output_vec.current(), [m_loc, h_loc])


def test_dynamic_multi_dim(device_id: int = None):
    """Test kernel with multiple dynamic dimensions."""
    print("=" * 60)
    print("Test: Multiple Dynamic Dimensions (add)")
    print("=" * 60)

    device = f'npu:{device_id}'
    test_cases = [
        (8, 64),
        (16, 128),
        (9, 70),
    ]
    for bs, hs in test_cases:
        x = torch.randn(bs, hs, dtype=torch.float16, device=device)
        y = torch.randn(bs, hs, dtype=torch.float16, device=device)

        result = torch.zeros(bs, hs, dtype=torch.float16, device=device)
        dynamic_add_kernel[None, 1](x, y, result)
        torch.npu.synchronize()

        golden = x + y
        assert_allclose(result.cpu().numpy(), golden.cpu().numpy(), rtol=1e-3, atol=1e-3)
        print(f"  batch={bs}, hidden={hs}: Input shapes {x.shape}, {y.shape} -> Output shape {result.shape}")

    print("✓ Multiple dynamic dimensions passed for all test cases")
    print()


@pl.jit(auto_mutex=True)
def softmax_kernel(
    input_tensor: pl.Tensor[[pl.DYNAMIC, 32, 1, 256], pl.DT_FP32],
    output_tensor: pl.Tensor[[pl.DYNAMIC, 32, 1, 256], pl.DT_FP32],
):
    tile_b = 1
    bs_dyn, seqlen, head, dim = input_tensor.shape
    b_loop = bs_dyn // tile_b

    tt_for_vec = pl.TileType(shape=[seqlen, dim], dtype=pl.DT_FP32,
                             target_memory=pl.MemorySpace.Vec)
    tt_for_reduce = pl.TileType(shape=[seqlen, 1], dtype=pl.DT_FP32,
                                target_memory=pl.MemorySpace.Vec, layout=pl.DN)
    slot1 = seqlen *dim * 4
    slot2 = seqlen * 4
    x1 = pl.make_tile_group(type=tt_for_vec, addrs=0x0000, mutex_ids=[0])
    tmp_val = pl.make_tile_group(type=tt_for_vec, addrs=slot1, mutex_ids=[2])
    work_val = pl.make_tile_group(type=tt_for_vec, addrs=slot1*2, mutex_ids=[3])
    out_val = pl.make_tile_group(type=tt_for_vec, addrs=slot1*3, mutex_ids=[5])
    max_val = pl.make_tile_group(type=tt_for_reduce, addrs=slot1*4, mutex_ids=[1])
    sum_val = pl.make_tile_group(type=tt_for_reduce, addrs=slot1*4+slot2, mutex_ids=[4])

    with pl.section_vector():
        src_tile = x1.current()
        max_tile = max_val.current()
        tmp_tile = tmp_val.current()
        work_tile = work_val.current()
        sum_tile = sum_val.current()
        out_tile = out_val.current()

        for b in pl.range(0, b_loop, 1):
            b_loc = b
            pl.load(src_tile, input_tensor, [b_loc, 0, 0, 0], order=[1, 3])
            pl.maximum(max_tile, src_tile, tmp_tile, dim=0)
            pl.expand_sub(work_tile, src_tile, max_tile, dim=0)
            pl.exp(work_tile, work_tile)
            # sum(exp(x - max(x)))
            pl.sum(sum_tile, work_tile, tmp_tile, dim=0)
            # exp(x - max(x)) / sum(exp(x - max(x)))
            pl.expand_div(out_tile, work_tile, sum_tile, dim=0)
            # UB -> GM
            pl.store(output_tensor, out_tile, [b_loc, 0, 0, 0], order=[1, 3])


def test_dynamic_partial(device_id: int = None):
    """Test softmax with partial dynamic dimensions (only batch is dynamic)."""
    print("=" * 60)
    print("Test: Partial Dynamic Dimensions (softmax)")
    print("=" * 60)

    device = f'npu:{device_id}'

    # Fixed non-batch dimensions
    seqlen, head, dim = 32, 1, 256

    test_batch_sizes = [3, 5, 8, 32]
    for bs in test_batch_sizes:
        shape = (bs, seqlen, head, dim)
        x = torch.rand(shape, dtype=torch.float32, device=device)
        y = torch.zeros(shape, dtype=torch.float32, device=device)

        softmax_kernel[None, 1](x, y)
        torch.npu.synchronize()

        golden = torch.softmax(x, dim=-1)
        assert_allclose(y.cpu().numpy(), golden.cpu().numpy(), rtol=1e-3, atol=1e-3)
        print(f"  batch_size={bs}: Input shape {x.shape} -> Output shape {y.shape}")

    print("✓ Partial dynamic softmax passed for all batch sizes")
    print()


def scaled_dot_product_attention_golden(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, attn_mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """PyTorch reference implementation of scaled dot-product attention."""
    scores = torch.matmul(q, k.transpose(-2, -1))
    scores = scores * scale
    if attn_mask is not None:
        scores = scores + attn_mask
    attn_weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, v)
    return output

@pl.jit(auto_mutex=True)
def attention_kernel(
    q: pl.Tensor[[pl.DYNAMIC, 8, pl.DYNAMIC, 64], pl.DT_FP32],
    k: pl.Tensor[[pl.DYNAMIC, 8, pl.DYNAMIC, 64], pl.DT_FP32],
    v: pl.Tensor[[pl.DYNAMIC, 8, pl.DYNAMIC, 64], pl.DT_FP32],
    output_tensor: pl.Tensor[[pl.DYNAMIC, 8, pl.DYNAMIC, 64], pl.DT_FP32],
):
    """Scaled dot-product attention with dynamic batch and sequence lengths.

    K and V must share the same Sk. This example supports Sq and Sk that are
    multiples of 16, with Sk <= 64.
    """
    heads_num = 8
    head_dim = 64
    batch_size = q.shape[0]
    q_size = q.shape[2]
    kv_size = k.shape[2]

    # FP32 Cube tiles require 16-row/16-column fractal alignment.
    # QK uses 16x16 tiles; the full Sk score row is capped at 64.
    q_tile = 16
    kv_tile = 16

    slot1 = q_tile * head_dim * 4
    slot4 = head_dim * kv_tile * 4
    q_tile_l1 = pl.make_tile_group(type=pl.TileType(shape=[q_tile, head_dim],
        dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat),
        addrs=0x00000, mutex_ids=[0])
    kv_tile_l1 = pl.make_tile_group(type=pl.TileType(shape=[head_dim, kv_tile],
        dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat),
        addrs=slot1, mutex_ids=[1])

    q_tile_left = pl.make_tile_group(type=pl.TileType(shape=[q_tile, head_dim],
        dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Left),
        addrs=0x00000, mutex_ids=[2])
    kv_tile_right = pl.make_tile_group(type=pl.TileType(shape=[head_dim, kv_tile],
        dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Right),
        addrs=0x00000, mutex_ids=[3])
    score_tile_acc = pl.make_tile_group(type=pl.TileType(shape=[q_tile, kv_tile],
        dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, fractal=1024,),
        addrs=0x00000, mutex_ids=[4])

    # The AIV needs the full score row for softmax (max Sk = 64).
    q_tile_in_vec = q_tile // 2
    kv_tile_in_vec = 64  # max Sk supported; valid_shape uses the actual Sk
    tt_for_vec_fp32 = pl.TileType(shape=[q_tile_in_vec, kv_tile_in_vec], dtype=pl.DT_FP32,
                             target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    tt_for_reduce_fp32 = pl.TileType(shape=[q_tile_in_vec, 1], dtype=pl.DT_FP32,
                             target_memory=pl.MemorySpace.Vec, layout=pl.DN, valid_shape=[-1, -1])
    tt_for_vec_fp32_nz = pl.TileType(shape=[q_tile_in_vec, kv_tile_in_vec], dtype=pl.DT_FP32,
                             target_memory=pl.MemorySpace.Vec, layout=pl.NZ, valid_shape=[-1, -1])
    tt_for_vec_fp32_tmp = pl.TileType(shape=[q_tile_in_vec, kv_tile], dtype=pl.DT_FP32,
                             target_memory=pl.MemorySpace.Vec)
    slot2 = q_tile_in_vec * kv_tile_in_vec * 4
    slot3 = 32  # 32B-aligned slot for reduce tiles
    score_vec = pl.make_tile_group(type=tt_for_vec_fp32, addrs=0x0000, mutex_ids=[5])
    max_vec = pl.make_tile_group(type=tt_for_reduce_fp32, addrs=slot2, mutex_ids=[6])
    tmp_vec = pl.make_tile_group(type=tt_for_vec_fp32, addrs=slot2+slot3, mutex_ids=[7])
    work_vec = pl.make_tile_group(type=tt_for_vec_fp32, addrs=slot2*2+slot3, mutex_ids=[8])
    sum_vec = pl.make_tile_group(type=tt_for_reduce_fp32, addrs=slot2*3+slot3, mutex_ids=[9])
    out_vec = pl.make_tile_group(type=tt_for_vec_fp32, addrs=slot2*3+slot3*2, mutex_ids=[10])
    out_vec_nz = pl.make_tile_group(type=tt_for_vec_fp32_nz, addrs=slot2*4+slot3*2, mutex_ids=[11])

    score_vec_tmp = pl.make_tile_group(type=tt_for_vec_fp32_tmp, addrs=slot2*5+slot3*2, mutex_ids=[12])

    slot5 = q_tile * kv_tile_in_vec * 4
    p_tile_l1 = pl.make_tile_group(type=pl.TileType(shape=[q_tile, kv_tile_in_vec],
        dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, compact=1, valid_shape=[-1, -1]),
        addrs=slot1+slot4, mutex_ids=[15])
    v_tile_l1 = pl.make_tile_group(type=pl.TileType(shape=[kv_tile_in_vec, head_dim],
        dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, compact=1, valid_shape=[-1, -1]),
        addrs=slot1+slot4+slot5, mutex_ids=[16])

    p_tile_left = pl.make_tile_group(type=pl.TileType(shape=[q_tile, kv_tile_in_vec],
        dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Left, compact=1, valid_shape=[-1, -1]),
        addrs=slot1, mutex_ids=[17])
    v_tile_right = pl.make_tile_group(type=pl.TileType(shape=[kv_tile_in_vec, head_dim],
        dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Right, compact=1, valid_shape=[-1, -1]),
        addrs=slot4, mutex_ids=[18])
    o_tile_acc = pl.make_tile_group(type=pl.TileType(shape=[q_tile, head_dim],
        dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, compact=1, valid_shape=[-1, -1]),
        addrs=slot5, mutex_ids=[19])

    with pl.section_cube():
        batch_circles = batch_size
        for b in pl.range(0, batch_circles, 1):
            batch_loc = b
            heads_circles = heads_num
            for h in pl.range(0, heads_circles, 1):
                heads_loc = h
                q_tiles = (q_size + q_tile - 1) // q_tile
                for q_c in pl.range(0, q_tiles, 1):
                    q_loc = q_c * q_tile
                    kv_tiles = (kv_size + kv_tile - 1) // kv_tile
                    for kv_c in pl.range(0, kv_tiles, 1):
                        kv_loc = kv_c * kv_tile
                        # scores = Q @ K^T
                        pl.load(q_tile_l1.current(), q, [batch_loc, heads_loc, q_loc, 0], order=[2, 3])
                        pl.load(kv_tile_l1.current(), k, [batch_loc, heads_loc, kv_loc, 0], order=[3, 2])
                        pl.move(q_tile_left.current(), q_tile_l1.current())
                        pl.move(kv_tile_right.current(), kv_tile_l1.current())
                        pl.matmul(score_tile_acc.current(), q_tile_left.current(), kv_tile_right.current())
                        pl.move(
                            score_vec_tmp.current(),  # [8, kv_tile]
                            score_tile_acc.current(), # [16, kv_tile]
                            acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM,
                        )
                        pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=2)
                        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=3)
                    # all QK tiles are ready; signal AIV that the full score row is available
                    pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=0)

                    # wait for AIV to write P into L1
                    pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=1)

                    # PV: P @ V with K = Sk; use valid_shape/compact for the K tail
                    v_dynamic_shape = v.shape[2]
                    pl.set_validshape(p_tile_l1.current(),  [q_tile, v_dynamic_shape])
                    pl.set_validshape(v_tile_l1.current(),  [v_dynamic_shape, head_dim])
                    pl.set_validshape(p_tile_left.current(),  [q_tile, v_dynamic_shape])
                    pl.set_validshape(v_tile_right.current(),  [v_dynamic_shape, head_dim])
                    pl.set_validshape(o_tile_acc.current(),  [q_tile, head_dim])

                    pl.load(v_tile_l1.current(), v, [batch_loc, heads_loc, 0, 0], order=[2, 3])
                    pl.move(p_tile_left.current(), p_tile_l1.current())
                    pl.move(v_tile_right.current(), v_tile_l1.current())
                    pl.matmul(o_tile_acc.current(), p_tile_left.current(), v_tile_right.current())

                    # store O tile to output
                    pl.store(output_tensor, o_tile_acc.current(), [batch_loc, heads_loc, q_loc, 0], order=[2, 3])


    with pl.section_vector():
        # AIV: softmax over the full Sk row and write P
        scale = 0.125  # 1 / sqrt(64)
        batch_circles = batch_size
        for b in pl.range(0, batch_circles, 1):
            heads_circles = heads_num
            for h in pl.range(0, heads_circles, 1):
                q_tiles = (q_size + q_tile - 1) // q_tile
                for q_c in pl.range(0, q_tiles, 1):
                    # receive QK score tiles from AIC
                    kv_tiles = (kv_size + kv_tile - 1) // kv_tile
                    for kv_c in pl.range(0, kv_tiles, 1):
                        kv_loc = kv_c * kv_tile
                        pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=2)
                        pl.insert(
                            score_vec.current(),          # [8, 64]
                            score_vec_tmp.current(),      # [8, kv_tile]
                            [0, kv_loc],
                        )
                        pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=3)

                    pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=0)

                    k_dynamic_shape = k.shape[2]
                    pl.set_validshape(score_vec.current(),  [q_tile_in_vec, k_dynamic_shape])
                    pl.set_validshape(tmp_vec.current(),  [q_tile_in_vec, k_dynamic_shape])
                    pl.set_validshape(work_vec.current(), [q_tile_in_vec, k_dynamic_shape])
                    pl.set_validshape(out_vec.current(),  [q_tile_in_vec, k_dynamic_shape])
                    pl.set_validshape(out_vec_nz.current(),  [q_tile_in_vec, k_dynamic_shape])
                    pl.set_validshape(max_vec.current(),  [q_tile_in_vec, 1])
                    pl.set_validshape(sum_vec.current(),  [q_tile_in_vec, 1])

                    pl.mul(score_vec.current(), score_vec.current(), scale)

                    pl.maximum(max_vec.current(), score_vec.current(), tmp_vec.current(), dim=0)  # reduce over Sk
                    pl.expand_sub(work_vec.current(), score_vec.current(), max_vec.current(), dim=0) # x=x-max(x)
                    pl.exp(work_vec.current(), work_vec.current()) # exp(x-max(x))
                    pl.sum(sum_vec.current(), work_vec.current(), tmp_vec.current(), dim=0) # sum(exp)
                    pl.expand_div(out_vec.current(), work_vec.current(), sum_vec.current(), dim=0) # exp/sum(exp)
                    # convert P from ND to NZ in UB
                    pl.move(out_vec_nz.current(), out_vec.current())
                    # write P tile from UB to L1
                    sub_id = pl.get_subblock_idx()
                    pl.move(
                        p_tile_l1.current(),
                        out_vec_nz.current(),
                        offset=[sub_id * q_tile_in_vec, 0],
                    )
                    pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=1)


def test_dynamic_attention(device_id):
    """Test attention with dynamic batch and sequence lengths."""
    print("=" * 60)
    print("Test: Dynamic Scaled Dot-Product Attention")
    print("=" * 60)

    device = f'npu:{device_id}'

    num_heads, head_dim = 8, 64

    test_cases = [
        (2, 16, 16),
        (4, 32, 32),
        (8, 64, 64),
    ]
    # batch_size: number of sequences
    # num_heads: number of heads
    # head_dim: per-head feature dimension
    # seq_len_q: query sequence length
    # seq_len_kv: key/value sequence length
    for batch_size, seq_len_q, seq_len_kv in test_cases:
        dtype = torch.float32
        q = torch.randn(batch_size, num_heads, seq_len_q, head_dim, dtype=dtype, device=device)
        k = torch.randn(batch_size, num_heads, seq_len_kv, head_dim, dtype=dtype, device=device)
        v = torch.randn(batch_size, num_heads, seq_len_kv, head_dim, dtype=dtype, device=device)

        out = torch.empty(batch_size, num_heads, seq_len_q, head_dim, dtype=dtype, device=device)
        attention_kernel[None, 1](q, k, v, out)

        torch.npu.synchronize()

        scale = 1.0 / (head_dim**0.5)
        golden = scaled_dot_product_attention_golden(q, k, v, scale).cpu()

        out_cpu = out.cpu()
        max_diff = (out_cpu - golden).abs().max().item()
        print(f"  Batch={batch_size}, SeqQ={seq_len_q}, SeqKV={seq_len_kv}, Max diff: {max_diff:.6f}")
        assert_allclose(out_cpu.numpy(), golden.numpy(), rtol=3e-3, atol=3e-3)
        print(f"  Input shape: {q.shape} -> Output shape: {out.shape}")

    print("✓ Dynamic attention passed for all test cases")
    print()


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
    """Run PyPTO Pro dynamic shape examples.

    Usage:
        python dynamic_pro.py                                  # Run all examples
        python dynamic_pro.py dynamic_mul::test_dynamic_mul    # Run a specific case
        python dynamic_pro.py --list                           # List all available examples
    """
    parser = argparse.ArgumentParser(
        description="PyPTO Pro Dynamic Shape Examples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                       Run all examples
  %(prog)s dynamic_mul::test_dynamic_mul         Run a specific case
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
        'dynamic_mul::test_dynamic_mul': {
            'name': 'Basic dynamic batch mul',
            'description': 'Single dynamic batch axis; tiled loop with set_validshape for tail batches (x * 2)',
            'function': test_dynamic_mul,
        },
        'dynamic_partial::test_dynamic_partial': {
            'name': 'Partial dynamic dimensions (softmax)',
            'description': 'Only batch is dynamic; seqlen, head and dim stay static; softmax over the last axis',
            'function': test_dynamic_partial,
        },
        'dynamic_attention::test_dynamic_attention': {
            'name': 'Dynamic attention',
            'description': 'Tiled attention with dynamic batch and sequence dimensions; heads and head_dim static',
            'function': test_dynamic_attention,
        },
        'dynamic_multi_dim::test_dynamic_multi_dim': {
            'name': 'Multiple dynamic dimensions',
            'description': 'Both batch and hidden dims are dynamic; nested tiling with tail valid_shape',
            'function': test_dynamic_multi_dim,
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
    print("PyPTO Pro Dynamic Shape Examples")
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
            print("All dynamic shape tests passed!")
            print("=" * 60)

    except Exception as e:
        print(f"\nError: {e}")
        raise


if __name__ == "__main__":
    main()
