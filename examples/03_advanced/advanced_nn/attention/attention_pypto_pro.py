#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""
Scaled Dot-Product Attention Example for PyPTO Pro

This example demonstrates:
- Implementing the matmul, transpose, mul and softmax operators used by attention.py as PyPTO Pro kernels
- Launching these kernels in the same order as attention.py from the attention entry functions
- Computing the transposed matmul operand through the load order instead of a transpose operator

Attention is the core mechanism in transformer architectures.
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
    from pypto_pro.language import Vf as vf  # noqa: N813
except ImportError as exc:
    print(f"SKIP: pypto_pro is not available in this environment ({exc})")
    raise SystemExit(0)

from numpy.testing import assert_allclose
import torch

try:
    import torch_npu
except ImportError as exc:
    print(f"SKIP: torch_npu is not available in this environment ({exc})")
    raise SystemExit(0)

BATCH_SIZE = 2
SEQ_LEN_Q = 16
SEQ_LEN_KV = 16
SEQ_LEN = 32
NUM_HEADS = 8
HEAD_DIM = 64
HIDDEN_SIZE = 512
SCALE = 1.0 / (HEAD_DIM**0.5)
TILE_M = TILE_N = TILE_K = 64
TILE_ROWS = 16
MAX_N = 64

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


def mm_tiles(b_transposed):
    a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_M, TILE_K], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat,
                         valid_shape=[-1, -1]),
        addrs=0x00000, mutex_ids=[0, 1])
    b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_K, TILE_N], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat,
                         layout=pl.ZN if b_transposed else pl.NZ, valid_shape=[-1, -1]),
        addrs=0x04000, mutex_ids=[2, 3])
    a_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_M, TILE_K], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Left,
                         compact=1, valid_shape=[-1, -1]),
        addrs=0x0000, mutex_ids=[6])
    b_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_K, TILE_N], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Right,
                         compact=1, valid_shape=[-1, -1]),
        addrs=0x0000, mutex_ids=[7])
    c_l0c = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_M, TILE_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
                         compact=1, valid_shape=[-1, -1]),
        addrs=0x0000, mutex_ids=[9])
    return a_l1, b_l1, a_l0, b_l0, c_l0c


def set_mm_validshape(cur_l1a, cur_l1b, cur_l0a, cur_l0b, cur_l0c, valid_m, valid_k, valid_n):
    pl.set_validshape(cur_l1a, [valid_m, valid_k])
    pl.set_validshape(cur_l1b, [valid_k, valid_n])
    pl.set_validshape(cur_l0a, [valid_m, valid_k])
    pl.set_validshape(cur_l0b, [valid_k, valid_n])
    pl.set_validshape(cur_l0c, [valid_m, valid_n])


@pl.jit(auto_mutex=True)
def matmul_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
):
    a_l1, b_l1, a_l0, b_l0, c_l0c = mm_tiles(False)
    with pl.section_cube():
        n_batch = pl.max(a.shape[0], b.shape[0])
        a_last = a.shape[0] - 1
        b_last = b.shape[0] - 1
        m, k, n = a.shape[1], a.shape[2], b.shape[2]
        m_blks = (m + TILE_M - 1) // TILE_M
        n_blks = (n + TILE_N - 1) // TILE_N
        k_blks = (k + TILE_K - 1) // TILE_K
        core_id = pl.get_block_idx()
        core_num = pl.get_block_num()

        n_tasks = n_batch * m_blks
        for task_id in pl.range(core_id, n_tasks, core_num):
            bi = task_id // m_blks
            m_blk = task_id % m_blks
            valid_m = pl.min(m - m_blk * TILE_M, TILE_M)
            for n_blk in pl.range(0, n_blks, 1):
                valid_n = pl.min(n - n_blk * TILE_N, TILE_N)
                cur_l0c = c_l0c.current()
                pl.set_validshape(cur_l0c, [valid_m, valid_n])
                for k_blk in pl.range(0, k_blks, 1):
                    valid_k = pl.min(k - k_blk * TILE_K, TILE_K)
                    cur_l1a = a_l1.next()
                    cur_l1b = b_l1.next()
                    cur_l0a = a_l0.current()
                    cur_l0b = b_l0.current()
                    set_mm_validshape(cur_l1a, cur_l1b, cur_l0a, cur_l0b, cur_l0c, valid_m, valid_k, valid_n)
                    pl.load(cur_l1a, a, [pl.min(bi, a_last), m_blk * TILE_M, k_blk * TILE_K])
                    pl.load(cur_l1b, b, [pl.min(bi, b_last), k_blk * TILE_K, n_blk * TILE_N])
                    pl.move(cur_l0a, cur_l1a)
                    pl.move(cur_l0b, cur_l1b)
                    if k_blk == 0:
                        pl.matmul(cur_l0c, cur_l0a, cur_l0b)
                    else:
                        pl.matmul_acc(cur_l0c, cur_l0c, cur_l0a, cur_l0b)
                pl.store(out, cur_l0c, [bi, m_blk * TILE_M, n_blk * TILE_N])


@pl.jit(auto_mutex=True)
def matmul_trans_right_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
):
    a_l1, b_l1, a_l0, b_l0, c_l0c = mm_tiles(True)
    with pl.section_cube():
        n_batch = pl.max(a.shape[0], b.shape[0])
        a_last = a.shape[0] - 1
        b_last = b.shape[0] - 1
        m, k, n = a.shape[1], a.shape[2], b.shape[1]
        m_blks = (m + TILE_M - 1) // TILE_M
        n_blks = (n + TILE_N - 1) // TILE_N
        k_blks = (k + TILE_K - 1) // TILE_K
        core_id = pl.get_block_idx()
        core_num = pl.get_block_num()

        n_tasks = n_batch * m_blks
        for task_id in pl.range(core_id, n_tasks, core_num):
            bi = task_id // m_blks
            m_blk = task_id % m_blks
            valid_m = pl.min(m - m_blk * TILE_M, TILE_M)
            for n_blk in pl.range(0, n_blks, 1):
                valid_n = pl.min(n - n_blk * TILE_N, TILE_N)
                cur_l0c = c_l0c.current()
                pl.set_validshape(cur_l0c, [valid_m, valid_n])
                for k_blk in pl.range(0, k_blks, 1):
                    valid_k = pl.min(k - k_blk * TILE_K, TILE_K)
                    cur_l1a = a_l1.next()
                    cur_l1b = b_l1.next()
                    cur_l0a = a_l0.current()
                    cur_l0b = b_l0.current()
                    set_mm_validshape(cur_l1a, cur_l1b, cur_l0a, cur_l0b, cur_l0c, valid_m, valid_k, valid_n)
                    pl.load(cur_l1a, a, [pl.min(bi, a_last), m_blk * TILE_M, k_blk * TILE_K])
                    pl.load(cur_l1b, b, [pl.min(bi, b_last), n_blk * TILE_N, k_blk * TILE_K], order=[2, 1])
                    pl.move(cur_l0a, cur_l1a)
                    pl.move(cur_l0b, cur_l1b)
                    if k_blk == 0:
                        pl.matmul(cur_l0c, cur_l0a, cur_l0b)
                    else:
                        pl.matmul_acc(cur_l0c, cur_l0c, cur_l0a, cur_l0b)
                pl.store(out, cur_l0c, [bi, m_blk * TILE_M, n_blk * TILE_N])


@pl.jit(auto_mutex=True)
def transpose_kernel(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
):
    tile_type = pl.TileType(shape=[SEQ_LEN, HEAD_DIM], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec,
                            valid_shape=[-1, -1])
    group = pl.make_tile_group(type=tile_type, addrs=0x00000, mutex_ids=[0])
    with pl.section_vector():
        for b in pl.range(0, x.shape[0], 1):
            for i in pl.range(0, x.shape[2], 1):
                tile = group.current()
                pl.set_validshape(tile, [x.shape[1], x.shape[3]])
                pl.load(tile, x, [b, 0, i, 0], order=[1, 3])
                pl.store(out, tile, [b, i, 0, 0], order=[2, 3])


@pl.jit(auto_mutex=True)
def mul_scalar_kernel(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    scalar: pl.DT_FP32,
):
    bf16_type = pl.TileType(shape=[TILE_ROWS, MAX_N], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec,
                            valid_shape=[-1, -1])
    fp32_type = pl.TileType(shape=[TILE_ROWS, MAX_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                            valid_shape=[-1, -1])
    in_group = pl.make_tile_group(type=bf16_type, addrs=0x00000, mutex_ids=[0])
    src_group = pl.make_tile_group(type=fp32_type, addrs=0x04000, mutex_ids=[1])
    out_group = pl.make_tile_group(type=fp32_type, addrs=0x08000, mutex_ids=[2])
    dst_group = pl.make_tile_group(type=bf16_type, addrs=0x0C000, mutex_ids=[3])
    with pl.section_vector():
        rows, cols = x.shape[0], x.shape[1]
        for row in pl.range(0, rows, TILE_ROWS):
            valid_rows = pl.min(TILE_ROWS, rows - row)
            in_tile, src_tile = in_group.next(), src_group.next()
            out_tile, dst_tile = out_group.next(), dst_group.next()
            pl.set_validshape(in_tile, [valid_rows, cols])
            pl.set_validshape(src_tile, [valid_rows, cols])
            pl.set_validshape(out_tile, [valid_rows, cols])
            pl.set_validshape(dst_tile, [valid_rows, cols])
            pl.load(in_tile, x, [row, 0])
            pl.cast(src_tile, in_tile)
            pl.mul(out_tile, src_tile, scalar)
            pl.cast(dst_tile, out_tile)
            pl.store(out, dst_tile, [row, 0])


@pl.jit(auto_mutex=True)
def softmax_kernel(
    input_tensor: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    output_tensor: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
):
    io_type = pl.TileType(shape=[TILE_ROWS, MAX_N], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    fp32_type = pl.TileType(shape=[TILE_ROWS, MAX_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                            valid_shape=[-1, -1])
    red_type = pl.TileType(shape=[TILE_ROWS, 1], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.DN,
                           valid_shape=[-1, -1])
    in_group = pl.make_tile_group(type=io_type, addrs=0x00000, mutex_ids=[0])
    src_group = pl.make_tile_group(type=fp32_type, addrs=0x04000, mutex_ids=[1])
    out_group = pl.make_tile_group(type=fp32_type, addrs=0x08000, mutex_ids=[2])
    dst_group = pl.make_tile_group(type=io_type, addrs=0x0C000, mutex_ids=[3])
    red_group = pl.make_tile_group(type=red_type, addrs=0x10000, mutex_ids=[4])
    with pl.section_vector():
        rows, cols = input_tensor.shape[0], input_tensor.shape[1]
        for row in pl.range(0, rows, TILE_ROWS):
            valid_rows = pl.min(TILE_ROWS, rows - row)
            in_tile, src_tile = in_group.next(), src_group.next()
            out_tile, dst_tile = out_group.next(), dst_group.next()
            red_tile = red_group.next()
            pl.set_validshape(in_tile, [valid_rows, cols])
            pl.set_validshape(src_tile, [valid_rows, cols])
            pl.set_validshape(out_tile, [valid_rows, cols])
            pl.set_validshape(dst_tile, [valid_rows, cols])
            pl.set_validshape(red_tile, [valid_rows, 1])
            pl.load(in_tile, input_tensor, [row, 0])
            pl.cast(src_tile, in_tile)

            pl.maximum(red_tile, src_tile, out_tile, dim=0)
            pl.expand_sub(out_tile, src_tile, red_tile, dim=0)
            pl.exp(out_tile, out_tile)

            pl.sum(red_tile, out_tile, src_tile, dim=0)
            pl.expand_div(out_tile, out_tile, red_tile, dim=0)
            pl.cast(dst_tile, out_tile)
            pl.store(output_tensor, dst_tile, [row, 0])


@pl.vector_function
def softmax_rows_vf(in_tile, out_tile, n_rows: pl.DT_INT64, n_cols: pl.DT_INT64):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    one = vf.full(1.0, preg, dtype=pl.DT_FP32)
    mask = vf.update_mask(n_cols, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    for row in pl.range(0, n_rows):
        reg = vf.muls(vf.load_align(in_tile, [row, 0]), SCALE, mask)
        row_max = vf.full(vf.reduce_max(reg, mask), preg)
        exp_reg = vf.exp_sub(reg, row_max, mask)
        row_sum = vf.full(vf.reduce_sum(exp_reg, mask), preg)
        vf.store_align(out_tile, vf.mul(exp_reg, vf.div(one, row_sum, preg), mask), mask, [row, 0])
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.jit(auto_mutex=True)
def softmax_vf_kernel(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
):
    bf16_type = pl.TileType(shape=[TILE_ROWS, MAX_N], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec,
                            valid_shape=[-1, -1])
    fp32_type = pl.TileType(shape=[TILE_ROWS, MAX_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                            valid_shape=[-1, -1])
    in_group = pl.make_tile_group(type=bf16_type, addrs=0x00000, mutex_ids=[0])
    src_group = pl.make_tile_group(type=fp32_type, addrs=0x04000, mutex_ids=[1])
    out_group = pl.make_tile_group(type=fp32_type, addrs=0x08000, mutex_ids=[2])
    dst_group = pl.make_tile_group(type=bf16_type, addrs=0x0C000, mutex_ids=[3])
    with pl.section_vector():
        rows, cols = x.shape[0], x.shape[1]
        for row in pl.range(0, rows, TILE_ROWS):
            valid_rows = pl.min(TILE_ROWS, rows - row)
            in_tile, src_tile = in_group.next(), src_group.next()
            out_tile, dst_tile = out_group.next(), dst_group.next()
            pl.set_validshape(in_tile, [valid_rows, cols])
            pl.set_validshape(src_tile, [valid_rows, cols])
            pl.set_validshape(out_tile, [valid_rows, cols])
            pl.set_validshape(dst_tile, [valid_rows, cols])
            pl.load(in_tile, x, [row, 0])
            pl.cast(src_tile, in_tile)
            softmax_rows_vf(src_tile, out_tile, valid_rows, cols)
            pl.cast(dst_tile, out_tile)
            pl.store(out, dst_tile, [row, 0])


def launch(kernel, cores, *args):
    kernel[None, cores](*args)
    torch.npu.synchronize()


def check_output(out, golden):
    max_diff = (out.float() - golden.float()).abs().max().item()
    print(f"Output shape: {out.shape}")
    print(f"Max difference: {max_diff:.6f}")
    assert_allclose(out.cpu().float(), golden.cpu().float(), rtol=3e-3, atol=3e-3)


def scaled_dot_product_attention_golden(q, k, v):
    scores = torch.matmul(q, k.transpose(-2, -1)) * SCALE
    return torch.matmul(torch.softmax(scores, dim=-1), v)


def attention_with_projection_golden(hidden_states, q_weight, k_weight, v_weight, out_weight):
    q = torch.matmul(hidden_states, q_weight).view(BATCH_SIZE, SEQ_LEN, NUM_HEADS, HEAD_DIM).transpose(1, 2)
    k = torch.matmul(hidden_states, k_weight).view(BATCH_SIZE, SEQ_LEN, NUM_HEADS, HEAD_DIM).transpose(1, 2)
    v = torch.matmul(hidden_states, v_weight).view(BATCH_SIZE, SEQ_LEN, NUM_HEADS, HEAD_DIM).transpose(1, 2)
    scores = torch.matmul(q, k.transpose(-2, -1)) * SCALE
    context = torch.matmul(torch.softmax(scores, dim=-1), v)
    context = context.transpose(1, 2).reshape(BATCH_SIZE, SEQ_LEN, NUM_HEADS * HEAD_DIM)
    return torch.matmul(context, out_weight)


def scaled_dot_product_attention_kernel(q, k, v, output, use_vf=False):
    bh, sq, d = q.shape[0] * q.shape[1], q.shape[2], q.shape[3]
    sk = k.shape[2]
    q, k, v, output = q.view(bh, sq, d), k.view(bh, sk, d), v.view(bh, sk, d), output.view(bh, sq, d)
    scores = torch.empty(bh, sq, sk, dtype=torch.bfloat16, device=_device)
    probs = scores.view(bh * sq, sk)

    launch(matmul_trans_right_kernel, _cube_cores, q, k, scores)
    if use_vf:
        launch(softmax_vf_kernel, 1, probs, probs)
    else:
        launch(mul_scalar_kernel, 1, probs, probs, SCALE)
        launch(softmax_kernel, 1, probs, probs)
    launch(matmul_kernel, _cube_cores, scores, v, output)


def attention_with_projection_kernel(hidden_states, q_weight, k_weight, v_weight, out_weight, output_tensor,
                                     use_vf=False):
    q_flat = torch.empty(BATCH_SIZE, SEQ_LEN, NUM_HEADS * HEAD_DIM, dtype=torch.bfloat16, device=_device)
    k_flat = torch.empty_like(q_flat)
    v_flat = torch.empty_like(q_flat)
    launch(matmul_kernel, _cube_cores, hidden_states, q_weight, q_flat)
    launch(matmul_kernel, _cube_cores, hidden_states, k_weight, k_flat)
    launch(matmul_kernel, _cube_cores, hidden_states, v_weight, v_flat)

    q = torch.empty(BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM, dtype=torch.bfloat16, device=_device)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    launch(transpose_kernel, 1, q_flat.view(BATCH_SIZE, SEQ_LEN, NUM_HEADS, HEAD_DIM), q)
    launch(transpose_kernel, 1, k_flat.view(BATCH_SIZE, SEQ_LEN, NUM_HEADS, HEAD_DIM), k)
    launch(transpose_kernel, 1, v_flat.view(BATCH_SIZE, SEQ_LEN, NUM_HEADS, HEAD_DIM), v)

    context = torch.empty_like(q)
    scaled_dot_product_attention_kernel(q, k, v, context, use_vf)

    context_flat = torch.empty_like(q_flat)
    launch(transpose_kernel, 1, context, context_flat.view(BATCH_SIZE, SEQ_LEN, NUM_HEADS, HEAD_DIM))
    launch(matmul_kernel, _cube_cores, context_flat, out_weight, output_tensor)


def test_scaled_dot_product_attention(use_vf=False):
    print("=" * 60)
    print("Test: Scaled Dot-Product Attention")
    print("=" * 60)

    q = torch.randn(BATCH_SIZE, NUM_HEADS, SEQ_LEN_Q, HEAD_DIM, dtype=torch.bfloat16, device=_device)
    k = torch.randn(BATCH_SIZE, NUM_HEADS, SEQ_LEN_KV, HEAD_DIM, dtype=torch.bfloat16, device=_device)
    v = torch.randn(BATCH_SIZE, NUM_HEADS, SEQ_LEN_KV, HEAD_DIM, dtype=torch.bfloat16, device=_device)
    out = torch.empty(BATCH_SIZE, NUM_HEADS, SEQ_LEN_Q, HEAD_DIM, dtype=torch.bfloat16, device=_device)

    scaled_dot_product_attention_kernel(q, k, v, out, use_vf)
    print(f"Input shape: {q.shape}")
    check_output(out, scaled_dot_product_attention_golden(q, k, v))
    print("✓ Scaled dot-product attention passed")
    print()


def test_scaled_dot_product_attention_vf():
    test_scaled_dot_product_attention(True)


def test_attention_with_projection(use_vf=False):
    print("=" * 60)
    print("Test: Attention with Projections")
    print("=" * 60)

    hidden_states = torch.randn(BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE, dtype=torch.bfloat16, device=_device)
    q_weight = torch.randn(1, HIDDEN_SIZE, NUM_HEADS * HEAD_DIM, dtype=torch.bfloat16, device=_device)
    k_weight = torch.randn(1, HIDDEN_SIZE, NUM_HEADS * HEAD_DIM, dtype=torch.bfloat16, device=_device)
    v_weight = torch.randn(1, HIDDEN_SIZE, NUM_HEADS * HEAD_DIM, dtype=torch.bfloat16, device=_device)
    out_weight = torch.randn(1, NUM_HEADS * HEAD_DIM, HIDDEN_SIZE, dtype=torch.bfloat16, device=_device)
    out = torch.empty(BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE, dtype=torch.bfloat16, device=_device)

    attention_with_projection_kernel(hidden_states, q_weight, k_weight, v_weight, out_weight, out, use_vf)

    print(f"Hidden states shape: {hidden_states.shape}")
    golden = attention_with_projection_golden(hidden_states, q_weight, k_weight, v_weight, out_weight)
    check_output(out, golden)
    print("✓ Attention with projections passed")
    print()


def test_attention_with_projection_vf():
    test_attention_with_projection(True)


CASES = [
    ("attention_dynamic::test_attention_dynamic", test_scaled_dot_product_attention),
    ("attention_dynamic::test_attention_dynamic_vf", test_scaled_dot_product_attention_vf),
    ("attention_with_projection::test_attention_with_projection", test_attention_with_projection),
    ("attention_with_projection::test_attention_with_projection_vf", test_attention_with_projection_vf),
]

_device = None
_cube_cores = 1


def main():
    global _device, _cube_cores
    parser = argparse.ArgumentParser(
        description="PyPTO Pro Attention Test Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s              Run all examples
  %(prog)s attention_dynamic::test_attention_dynamic
               Run example attention_dynamic::test_attention_dynamic
  %(prog)s --list       List all available examples
        """,
    )
    parser.add_argument("case", nargs="?", help="Case id, e.g. attention_dynamic::test_attention_dynamic")
    parser.add_argument("--list", action="store_true", help="List all cases")
    parser.add_argument(
        "--run_mode", type=str, nargs="?", default="npu", choices=["npu", "sim"], help="Run mode, npu or sim."
    )
    args = parser.parse_args()

    if args.list:
        for name, _ in CASES:
            print(f"  {name}")
        return

    if args.case and args.case not in {name for name, _ in CASES}:
        parser.error(f"Invalid case: {args.case}. Use --list to see all available cases.")

    if args.run_mode == "sim":
        print("SKIP: PyPTO Pro kernels do not support simulation mode; run with --run_mode npu on an NPU")
        return

    device_id = get_device_id()
    if device_id is None:
        return
    reason = unsupported_device_reason(device_id)
    if reason is not None:
        print(f"SKIP: {os.path.basename(__file__)}: {reason}")
        return
    _device = f"npu:{device_id}"
    torch.npu.set_device(_device)
    torch.manual_seed(0)
    stream_limit = torch.npu.get_stream_limit(torch.npu.current_stream())
    _cube_cores = stream_limit["cube_core_num"]

    print("\n" + "=" * 60)
    print("PyPTO Pro Attention Cases")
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
        print("All attention tests passed!")
        print("=" * 60)


if __name__ == "__main__":
    main()
