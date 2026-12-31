#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""
Test and Example Usage of FFN Module

This script demonstrates how to use the FFN module with different configurations
and validates the implementation against PyTorch reference.
"""

import argparse
from dataclasses import dataclass
import math
import os
import sys
from typing import Literal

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

# Constants
F_1 = 1.0
F_NEGA_1 = -1.0
GELU_COEFF = 1.702
GELU_NEG_COEFF = F_NEGA_1 * GELU_COEFF

TILE_M, TILE_K, TILE_N = 16, 32, 32
VEC_M, VEC_N = 16, 128
VF_LANES = 64

SUPPORTED_DEVICES = ("Ascend950", "Ascend960")


@dataclass
class FFNConfig:
    """Configuration for FFN module"""

    batch_size: int
    hidden_size: int
    intermediate_size: int
    activation: Literal["gelu", "swiglu", "relu"] = "gelu"
    dtype: torch.dtype = torch.float16
    use_dynamic_shape: bool = False
    basic_batch: int = 32  # For dynamic batching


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


def gelu_torch(x):
    """PyTorch reference for GELU"""
    return x * torch.sigmoid(1.702 * x)


def swiglu_torch(gate, up):
    """PyTorch reference for SwiGLU."""
    swish = gate * torch.sigmoid(gate)
    return swish * up


def ceil_div(a, b):
    """Calculate ceiling division: (a + b - 1) // b"""
    return (a + b - 1) // b


def mm_tiles(tile_m, tile_k, tile_n, dtype):
    a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[tile_m, tile_k], dtype=dtype, target_memory=pl.MemorySpace.Mat, layout=pl.NZ,
                         valid_shape=[-1, -1]),
        addrs=0x00000,
        mutex_ids=[0, 1],
    )
    b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[tile_k, tile_n], dtype=dtype, target_memory=pl.MemorySpace.Mat, layout=pl.NZ,
                         valid_shape=[-1, -1]),
        addrs=0x02000,
        mutex_ids=[2, 3],
    )
    a_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[tile_m, tile_k], dtype=dtype, target_memory=pl.MemorySpace.Left, compact=1,
                         valid_shape=[-1, -1]),
        addrs=0x0000,
        mutex_ids=[4],
    )
    b_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[tile_k, tile_n], dtype=dtype, target_memory=pl.MemorySpace.Right, compact=1,
                         valid_shape=[-1, -1]),
        addrs=0x0000,
        mutex_ids=[5],
    )
    c_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[tile_m, tile_n], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, compact=1,
                         valid_shape=[-1, -1]),
        addrs=0x0000,
        mutex_ids=[6],
    )
    return a_l1, b_l1, a_l0, b_l0, c_l0


def set_mm_validshape(cur_l1a, cur_l1b, cur_l0a, cur_l0b, cur_l0c, valid_m, valid_k, valid_n):
    pl.set_validshape(cur_l1a, [valid_m, valid_k])
    pl.set_validshape(cur_l1b, [valid_k, valid_n])
    pl.set_validshape(cur_l0a, [valid_m, valid_k])
    pl.set_validshape(cur_l0b, [valid_k, valid_n])
    pl.set_validshape(cur_l0c, [valid_m, valid_n])


def range_rows(m_blks):
    worker_id = pl.get_block_idx()
    worker_num = pl.get_block_num()
    per = (m_blks + worker_num - 1) // worker_num
    start = worker_id * per
    end = pl.min(start + per, m_blks)
    return start, end


def make_matmul_kernel(dtype, name):
    @pl.jit(auto_mutex=True, name=name)
    def matmul_kernel(
        a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], dtype],
        b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], dtype],
        out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], dtype],
    ):
        a_l1, b_l1, a_l0, b_l0, c_l0 = mm_tiles(TILE_M, TILE_K, TILE_N, dtype)
        with pl.section_cube():
            m, k, n = a.shape[0], a.shape[1], b.shape[1]
            m_blks = (m + TILE_M - 1) // TILE_M
            n_blks = (n + TILE_N - 1) // TILE_N
            k_blks = (k + TILE_K - 1) // TILE_K
            core_id = pl.get_block_idx()
            core_num = pl.get_block_num()

            for m_blk in pl.range(core_id, m_blks, core_num):
                valid_m = pl.min(m - m_blk * TILE_M, TILE_M)
                for n_blk in pl.range(0, n_blks, 1):
                    valid_n = pl.min(n - n_blk * TILE_N, TILE_N)
                    acc = c_l0.current()
                    pl.set_validshape(acc, [valid_m, valid_n])
                    for k_blk in pl.range(0, k_blks, 1):
                        valid_k = pl.min(k - k_blk * TILE_K, TILE_K)
                        cur_a_l1, cur_b_l1 = a_l1.next(), b_l1.next()
                        cur_a_l0, cur_b_l0 = a_l0.current(), b_l0.current()
                        set_mm_validshape(cur_a_l1, cur_b_l1, cur_a_l0, cur_b_l0, acc, valid_m, valid_k, valid_n)
                        pl.load(cur_a_l1, a, [m_blk * TILE_M, k_blk * TILE_K])
                        pl.load(cur_b_l1, b, [k_blk * TILE_K, n_blk * TILE_N])
                        pl.move(cur_a_l0, cur_a_l1)
                        pl.move(cur_b_l0, cur_b_l1)
                        if k_blk == 0:
                            pl.matmul(acc, cur_a_l0, cur_b_l0)
                        else:
                            pl.matmul_acc(acc, acc, cur_a_l0, cur_b_l0)
                    pl.store(out, acc, [m_blk * TILE_M, n_blk * TILE_N])

    return matmul_kernel


MATMUL_KERNELS = {
    torch.bfloat16: make_matmul_kernel(pl.DT_BF16, "ffn_matmul_bf16"),
    torch.float16: make_matmul_kernel(pl.DT_FP16, "ffn_matmul_fp16"),
}


def make_gelu_kernel(dtype, name):
    @pl.jit(auto_mutex=True, name=name)
    def gelu_kernel(
        x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], dtype],
        out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], dtype],
    ):
        tt = pl.TileType(shape=[VEC_M, VEC_N], dtype=dtype, target_memory=pl.MemorySpace.Vec,
                         valid_shape=[-1, -1])
        tt_fp32 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                              valid_shape=[-1, -1])
        t_x = pl.make_tile_group(type=tt, addrs=0x00000, mutex_ids=[0])
        t_x32 = pl.make_tile_group(type=tt_fp32, addrs=0x04000, mutex_ids=[1])
        t_s = pl.make_tile_group(type=tt_fp32, addrs=0x08000, mutex_ids=[2])
        t_e = pl.make_tile_group(type=tt_fp32, addrs=0x0C000, mutex_ids=[3])
        t_d = pl.make_tile_group(type=tt_fp32, addrs=0x10000, mutex_ids=[4])
        t_o = pl.make_tile_group(type=tt, addrs=0x14000, mutex_ids=[5])
        with pl.section_vector():
            m, n = x.shape[0], x.shape[1]
            m_blks = (m + VEC_M - 1) // VEC_M
            n_blks = (n + VEC_N - 1) // VEC_N
            start, end = range_rows(m_blks)
            for i in pl.range(start, end, 1):
                valid_m = pl.min(m - i * VEC_M, VEC_M)
                for j in pl.range(0, n_blks, 1):
                    valid_n = pl.min(n - j * VEC_N, VEC_N)
                    cur_x, cur_o = t_x.current(), t_o.current()
                    cur_x32, cur_s = t_x32.current(), t_s.current()
                    cur_e, cur_d = t_e.current(), t_d.current()
                    pl.set_validshape(cur_x, [valid_m, valid_n])
                    pl.set_validshape(cur_x32, [valid_m, valid_n])
                    pl.set_validshape(cur_s, [valid_m, valid_n])
                    pl.set_validshape(cur_e, [valid_m, valid_n])
                    pl.set_validshape(cur_d, [valid_m, valid_n])
                    pl.set_validshape(cur_o, [valid_m, valid_n])
                    pl.load(cur_x, x, [i * VEC_M, j * VEC_N])
                    pl.cast(cur_x32, cur_x)
                    pl.muls(cur_s, cur_x32, GELU_NEG_COEFF)
                    pl.exp(cur_e, cur_s)
                    pl.adds(cur_s, cur_e, F_1)
                    pl.expands(cur_d, F_1)
                    pl.div(cur_e, cur_d, cur_s)
                    pl.mul(cur_s, cur_x32, cur_e)
                    pl.cast(cur_o, cur_s)
                    pl.store(out, cur_o, [i * VEC_M, j * VEC_N])

    return gelu_kernel


GELU_KERNELS = {
    torch.bfloat16: make_gelu_kernel(pl.DT_BF16, "ffn_gelu_bf16"),
    torch.float16: make_gelu_kernel(pl.DT_FP16, "ffn_gelu_fp16"),
}


def make_swiglu_kernel(dtype, name):
    @pl.jit(auto_mutex=True, name=name)
    def swiglu_kernel(
        gate: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], dtype],
        up: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], dtype],
        out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], dtype],
    ):
        tt = pl.TileType(shape=[VEC_M, VEC_N], dtype=dtype, target_memory=pl.MemorySpace.Vec,
                         valid_shape=[-1, -1])
        tt_fp32 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                              valid_shape=[-1, -1])
        t_g = pl.make_tile_group(type=tt, addrs=0x00000, mutex_ids=[0])
        t_u = pl.make_tile_group(type=tt, addrs=0x04000, mutex_ids=[1])
        t_g32 = pl.make_tile_group(type=tt_fp32, addrs=0x08000, mutex_ids=[2])
        t_u32 = pl.make_tile_group(type=tt_fp32, addrs=0x0C000, mutex_ids=[3])
        t_s = pl.make_tile_group(type=tt_fp32, addrs=0x10000, mutex_ids=[4])
        t_e = pl.make_tile_group(type=tt_fp32, addrs=0x14000, mutex_ids=[5])
        t_d = pl.make_tile_group(type=tt_fp32, addrs=0x18000, mutex_ids=[6])
        t_o = pl.make_tile_group(type=tt, addrs=0x1C000, mutex_ids=[7])
        with pl.section_vector():
            m, n = gate.shape[0], gate.shape[1]
            m_blks = (m + VEC_M - 1) // VEC_M
            n_blks = (n + VEC_N - 1) // VEC_N
            start, end = range_rows(m_blks)
            for i in pl.range(start, end, 1):
                valid_m = pl.min(m - i * VEC_M, VEC_M)
                for j in pl.range(0, n_blks, 1):
                    valid_n = pl.min(n - j * VEC_N, VEC_N)
                    cur_g, cur_u, cur_o = t_g.current(), t_u.current(), t_o.current()
                    cur_g32, cur_u32 = t_g32.current(), t_u32.current()
                    cur_s, cur_e, cur_d = t_s.current(), t_e.current(), t_d.current()
                    pl.set_validshape(cur_g, [valid_m, valid_n])
                    pl.set_validshape(cur_u, [valid_m, valid_n])
                    pl.set_validshape(cur_g32, [valid_m, valid_n])
                    pl.set_validshape(cur_u32, [valid_m, valid_n])
                    pl.set_validshape(cur_s, [valid_m, valid_n])
                    pl.set_validshape(cur_e, [valid_m, valid_n])
                    pl.set_validshape(cur_d, [valid_m, valid_n])
                    pl.set_validshape(cur_o, [valid_m, valid_n])
                    pl.load(cur_g, gate, [i * VEC_M, j * VEC_N])
                    pl.load(cur_u, up, [i * VEC_M, j * VEC_N])
                    pl.cast(cur_g32, cur_g)
                    pl.cast(cur_u32, cur_u)
                    pl.muls(cur_s, cur_g32, F_NEGA_1)
                    pl.exp(cur_e, cur_s)
                    pl.adds(cur_s, cur_e, F_1)
                    pl.expands(cur_d, F_1)
                    pl.div(cur_e, cur_d, cur_s)
                    pl.mul(cur_s, cur_g32, cur_e)
                    pl.mul(cur_d, cur_s, cur_u32)
                    pl.cast(cur_o, cur_d)
                    pl.store(out, cur_o, [i * VEC_M, j * VEC_N])

    return swiglu_kernel


SWIGLU_KERNELS = {
    torch.bfloat16: make_swiglu_kernel(pl.DT_BF16, "ffn_swiglu_bf16"),
    torch.float16: make_swiglu_kernel(pl.DT_FP16, "ffn_swiglu_fp16"),
}


def make_relu_kernel(dtype, name):
    @pl.jit(auto_mutex=True, name=name)
    def relu_kernel(
        x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], dtype],
        out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], dtype],
    ):
        tt = pl.TileType(shape=[VEC_M, VEC_N], dtype=dtype, target_memory=pl.MemorySpace.Vec,
                         valid_shape=[-1, -1])
        t_x = pl.make_tile_group(type=tt, addrs=0x00000, mutex_ids=[0])
        t_o = pl.make_tile_group(type=tt, addrs=0x04000, mutex_ids=[1])
        with pl.section_vector():
            m, n = x.shape[0], x.shape[1]
            m_blks = (m + VEC_M - 1) // VEC_M
            n_blks = (n + VEC_N - 1) // VEC_N
            start, end = range_rows(m_blks)
            for i in pl.range(start, end, 1):
                valid_m = pl.min(m - i * VEC_M, VEC_M)
                for j in pl.range(0, n_blks, 1):
                    valid_n = pl.min(n - j * VEC_N, VEC_N)
                    cur_x, cur_o = t_x.current(), t_o.current()
                    pl.set_validshape(cur_x, [valid_m, valid_n])
                    pl.set_validshape(cur_o, [valid_m, valid_n])
                    pl.load(cur_x, x, [i * VEC_M, j * VEC_N])
                    pl.relu(cur_o, cur_x)
                    pl.store(out, cur_o, [i * VEC_M, j * VEC_N])

    return relu_kernel


RELU_KERNELS = {
    torch.bfloat16: make_relu_kernel(pl.DT_BF16, "ffn_relu_bf16"),
    torch.float16: make_relu_kernel(pl.DT_FP16, "ffn_relu_fp16"),
}


@pl.vector_function
def gelu_rows_vf(in_tile, out_tile, n_rows: pl.DT_INT64, n_cols: pl.DT_INT64):
    preg_all = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    one = vf.full(F_1, preg_all, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    for row in pl.range(0, n_rows):
        base = row * VEC_N
        for col in pl.range(0, n_cols, VF_LANES):
            preg = vf.update_mask(pl.min(n_cols - col, VF_LANES), dtype=pl.DT_FP32)
            off = base + col
            x = vf.load_align(in_tile, off)
            s = vf.muls(x, GELU_NEG_COEFF, preg)
            e = vf.exp(s, preg)
            s = vf.adds(e, F_1, preg)
            e = vf.div(one, s, preg)
            y = vf.mul(x, e, preg)
            vf.store_align(out_tile, y, preg, off)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def swiglu_rows_vf(gate_tile, up_tile, out_tile, n_rows: pl.DT_INT64, n_cols: pl.DT_INT64):
    preg_all = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    one = vf.full(F_1, preg_all, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    for row in pl.range(0, n_rows):
        base = row * VEC_N
        for col in pl.range(0, n_cols, VF_LANES):
            preg = vf.update_mask(pl.min(n_cols - col, VF_LANES), dtype=pl.DT_FP32)
            off = base + col
            g = vf.load_align(gate_tile, off)
            u = vf.load_align(up_tile, off)
            s = vf.muls(g, F_NEGA_1, preg)
            e = vf.exp(s, preg)
            s = vf.adds(e, F_1, preg)
            e = vf.div(one, s, preg)
            s = vf.mul(g, e, preg)
            y = vf.mul(s, u, preg)
            vf.store_align(out_tile, y, preg, off)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


def make_gelu_vf_kernel(dtype, name):
    @pl.jit(auto_mutex=True, name=name)
    def gelu_vf_kernel(
        x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], dtype],
        out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], dtype],
    ):
        tt = pl.TileType(shape=[VEC_M, VEC_N], dtype=dtype, target_memory=pl.MemorySpace.Vec,
                         valid_shape=[-1, -1])
        tt_fp32 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                              valid_shape=[-1, -1])
        t_x = pl.make_tile_group(type=tt, addrs=0x00000, mutex_ids=[0])
        t_x32 = pl.make_tile_group(type=tt_fp32, addrs=0x04000, mutex_ids=[1])
        t_o32 = pl.make_tile_group(type=tt_fp32, addrs=0x08000, mutex_ids=[2])
        t_o = pl.make_tile_group(type=tt, addrs=0x0C000, mutex_ids=[3])
        with pl.section_vector():
            m, n = x.shape[0], x.shape[1]
            m_blks = (m + VEC_M - 1) // VEC_M
            n_blks = (n + VEC_N - 1) // VEC_N
            start, end = range_rows(m_blks)
            for i in pl.range(start, end, 1):
                valid_m = pl.min(m - i * VEC_M, VEC_M)
                for j in pl.range(0, n_blks, 1):
                    valid_n = pl.min(n - j * VEC_N, VEC_N)
                    cur_x, cur_o = t_x.current(), t_o.current()
                    cur_x32, cur_o32 = t_x32.current(), t_o32.current()
                    pl.set_validshape(cur_x, [valid_m, valid_n])
                    pl.set_validshape(cur_x32, [valid_m, valid_n])
                    pl.set_validshape(cur_o32, [valid_m, valid_n])
                    pl.set_validshape(cur_o, [valid_m, valid_n])
                    pl.load(cur_x, x, [i * VEC_M, j * VEC_N])
                    pl.cast(cur_x32, cur_x)
                    gelu_rows_vf(cur_x32, cur_o32, valid_m, valid_n)
                    pl.cast(cur_o, cur_o32)
                    pl.store(out, cur_o, [i * VEC_M, j * VEC_N])

    return gelu_vf_kernel


GELU_VF_KERNELS = {
    torch.bfloat16: make_gelu_vf_kernel(pl.DT_BF16, "ffn_gelu_vf_bf16"),
    torch.float16: make_gelu_vf_kernel(pl.DT_FP16, "ffn_gelu_vf_fp16"),
}


def make_swiglu_vf_kernel(dtype, name):
    @pl.jit(auto_mutex=True, name=name)
    def swiglu_vf_kernel(
        gate: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], dtype],
        up: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], dtype],
        out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], dtype],
    ):
        tt = pl.TileType(shape=[VEC_M, VEC_N], dtype=dtype, target_memory=pl.MemorySpace.Vec,
                         valid_shape=[-1, -1])
        tt_fp32 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                              valid_shape=[-1, -1])
        t_g = pl.make_tile_group(type=tt, addrs=0x00000, mutex_ids=[0])
        t_u = pl.make_tile_group(type=tt, addrs=0x04000, mutex_ids=[1])
        t_g32 = pl.make_tile_group(type=tt_fp32, addrs=0x08000, mutex_ids=[2])
        t_u32 = pl.make_tile_group(type=tt_fp32, addrs=0x0C000, mutex_ids=[3])
        t_o32 = pl.make_tile_group(type=tt_fp32, addrs=0x10000, mutex_ids=[4])
        t_o = pl.make_tile_group(type=tt, addrs=0x14000, mutex_ids=[5])
        with pl.section_vector():
            m, n = gate.shape[0], gate.shape[1]
            m_blks = (m + VEC_M - 1) // VEC_M
            n_blks = (n + VEC_N - 1) // VEC_N
            start, end = range_rows(m_blks)
            for i in pl.range(start, end, 1):
                valid_m = pl.min(m - i * VEC_M, VEC_M)
                for j in pl.range(0, n_blks, 1):
                    valid_n = pl.min(n - j * VEC_N, VEC_N)
                    cur_g, cur_u, cur_o = t_g.current(), t_u.current(), t_o.current()
                    cur_g32, cur_u32 = t_g32.current(), t_u32.current()
                    cur_o32 = t_o32.current()
                    pl.set_validshape(cur_g, [valid_m, valid_n])
                    pl.set_validshape(cur_u, [valid_m, valid_n])
                    pl.set_validshape(cur_g32, [valid_m, valid_n])
                    pl.set_validshape(cur_u32, [valid_m, valid_n])
                    pl.set_validshape(cur_o32, [valid_m, valid_n])
                    pl.set_validshape(cur_o, [valid_m, valid_n])
                    pl.load(cur_g, gate, [i * VEC_M, j * VEC_N])
                    pl.load(cur_u, up, [i * VEC_M, j * VEC_N])
                    pl.cast(cur_g32, cur_g)
                    pl.cast(cur_u32, cur_u)
                    swiglu_rows_vf(cur_g32, cur_u32, cur_o32, valid_m, valid_n)
                    pl.cast(cur_o, cur_o32)
                    pl.store(out, cur_o, [i * VEC_M, j * VEC_N])

    return swiglu_vf_kernel


SWIGLU_VF_KERNELS = {
    torch.bfloat16: make_swiglu_vf_kernel(pl.DT_BF16, "ffn_swiglu_vf_bf16"),
    torch.float16: make_swiglu_vf_kernel(pl.DT_FP16, "ffn_swiglu_vf_fp16"),
}


def launch(kernel, cores, *args):
    kernel[None, cores](*args)
    torch.npu.synchronize()


def ffn_activation_kernel(
    hidden_states, gate_proj_weight, up_proj_weight, down_proj_weight, output, config, use_vf=False
):
    rows = hidden_states.shape[0]
    cols = up_proj_weight.shape[1]
    matmul_kernel = MATMUL_KERNELS[config.dtype]
    gelu_kernels = GELU_VF_KERNELS if use_vf else GELU_KERNELS
    swiglu_kernels = SWIGLU_VF_KERNELS if use_vf else SWIGLU_KERNELS
    up = torch.empty(rows, cols, dtype=config.dtype, device=_device)
    activated = torch.empty(rows, cols, dtype=config.dtype, device=_device)

    if config.activation == "gelu":
        launch(matmul_kernel, _cube_cores, hidden_states, up_proj_weight, up)
        launch(gelu_kernels[config.dtype], _vec_cores, up, activated)
    elif config.activation == "swiglu":
        gate = torch.empty(rows, cols, dtype=config.dtype, device=_device)
        launch(matmul_kernel, _cube_cores, hidden_states, gate_proj_weight, gate)
        launch(matmul_kernel, _cube_cores, hidden_states, up_proj_weight, up)
        launch(swiglu_kernels[config.dtype], _vec_cores, gate, up, activated)
    elif config.activation == "relu":
        launch(matmul_kernel, _cube_cores, hidden_states, up_proj_weight, up)
        launch(RELU_KERNELS[config.dtype], _vec_cores, up, activated)
    else:
        raise ValueError(f"Unsupported activation: {config.activation}")

    launch(matmul_kernel, _cube_cores, activated, down_proj_weight, output)


def dynamic_gelu_activation_core(hidden_states, up_proj_weight, down_proj_weight, output, config):
    batch_size = hidden_states.shape[0]
    cols = up_proj_weight.shape[1]
    basic_batch = config.basic_batch
    if basic_batch == 0:
        raise ValueError("basic_batch must be greater than 0")
    matmul_kernel = MATMUL_KERNELS[config.dtype]
    up = torch.empty(basic_batch, cols, dtype=config.dtype, device=_device)
    activated = torch.empty(basic_batch, cols, dtype=config.dtype, device=_device)

    num_iterations = ceil_div(batch_size, basic_batch)
    for idx in range(num_iterations):
        batch_offset = idx * basic_batch
        batch_end = min(batch_offset + basic_batch, batch_size)
        hidden_chunk = hidden_states[batch_offset:batch_end]
        up_chunk = up[:batch_end - batch_offset]
        activated_chunk = activated[:batch_end - batch_offset]
        launch(matmul_kernel, _cube_cores, hidden_chunk, up_proj_weight, up_chunk)
        launch(GELU_KERNELS[config.dtype], _vec_cores, up_chunk, activated_chunk)
        launch(matmul_kernel, _cube_cores, activated_chunk, down_proj_weight, output[batch_offset:batch_end])


def check_output(output, output_torch_ref):
    max_diff = (output.float() - output_torch_ref.float()).abs().max().item()
    print(f"Output shape: {output_torch_ref.shape}")
    print(f"Output range: [{output_torch_ref.min().item():.4f}, {output_torch_ref.max().item():.4f}]")
    print(f"Max difference: {max_diff:.6f}")
    assert_allclose(output.cpu().to(torch.float32), output_torch_ref.cpu().to(torch.float32), rtol=3e-3, atol=3e-3)


def test_ffn_static_gelu(use_vf=False):
    """Test static FFN with GELU activation."""
    suffix = " (VF)" if use_vf else ""
    print("=" * 60)
    print(f"Testing Static FFN with GELU Activation{suffix}")
    print("=" * 60)

    batch_size = 16
    hidden_size = 128
    intermediate_size = 1024
    dtype = torch.bfloat16

    config = FFNConfig(
        batch_size=batch_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation="gelu",
        dtype=dtype,
        use_dynamic_shape=False,
    )

    hidden_states_torch = torch.randn(batch_size, hidden_size, dtype=dtype, device=_device) / math.sqrt(batch_size)
    gate_proj_weight_torch = torch.randn(hidden_size, intermediate_size, dtype=dtype, device=_device) / math.sqrt(
        batch_size
    )
    up_proj_weight_torch = torch.randn(hidden_size, intermediate_size, dtype=dtype, device=_device) / math.sqrt(
        batch_size
    )
    down_proj_weight_torch = torch.randn(intermediate_size, hidden_size, dtype=dtype, device=_device) / math.sqrt(
        batch_size
    )

    print(f"Input shape: {hidden_states_torch.shape}")
    print(f"Gate weight shape: {gate_proj_weight_torch.shape}")
    print(f"up weight shape: {up_proj_weight_torch.shape}")
    print(f"Down weight shape: {down_proj_weight_torch.shape}")
    up_torch = torch.matmul(hidden_states_torch, up_proj_weight_torch)
    up_activated_torch = gelu_torch(up_torch.float()).to(dtype)
    output_torch_ref = torch.matmul(up_activated_torch, down_proj_weight_torch)
    output = torch.empty(batch_size, hidden_size, dtype=dtype, device=_device)

    ffn_activation_kernel(
        hidden_states_torch, gate_proj_weight_torch, up_proj_weight_torch, down_proj_weight_torch, output, config,
        use_vf,
    )
    check_output(output, output_torch_ref)
    print(f"✓ Static FFN with GELU test completed{suffix}")
    print()


def test_ffn_static_swiglu(use_vf=False):
    """Test static FFN with SwiGLU activation."""
    suffix = " (VF)" if use_vf else ""
    print("=" * 60)
    print(f"Testing Static FFN with SwiGLU Activation{suffix}")
    print("=" * 60)

    batch_size = 16
    hidden_size = 128
    intermediate_size = 1024
    dtype = torch.bfloat16
    config = FFNConfig(
        batch_size=batch_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation="swiglu",
        dtype=dtype,
        use_dynamic_shape=False,
    )
    # Create PyTorch tensors
    hidden_states_torch = torch.randn(batch_size, hidden_size, dtype=dtype, device=_device) / math.sqrt(batch_size)
    gate_proj_weight_torch = torch.randn(hidden_size, intermediate_size, dtype=dtype, device=_device) / math.sqrt(
        batch_size
    )
    up_proj_weight_torch = torch.randn(hidden_size, intermediate_size, dtype=dtype, device=_device) / math.sqrt(
        batch_size
    )
    down_proj_weight_torch = torch.randn(intermediate_size, hidden_size, dtype=dtype, device=_device) / math.sqrt(
        batch_size
    )

    # PyTorch reference computation
    gate_torch = torch.matmul(hidden_states_torch, gate_proj_weight_torch)
    up_torch = torch.matmul(hidden_states_torch, up_proj_weight_torch)
    activated_torch = swiglu_torch(gate_torch.float(), up_torch.float()).to(dtype)
    output_torch_ref = torch.matmul(activated_torch, down_proj_weight_torch)
    output = torch.empty(batch_size, hidden_size, dtype=dtype, device=_device)

    ffn_activation_kernel(
        hidden_states_torch, gate_proj_weight_torch, up_proj_weight_torch, down_proj_weight_torch, output, config,
        use_vf,
    )
    print(f"Input shape: {hidden_states_torch.shape}")
    print(f"Gate weight shape: {gate_proj_weight_torch.shape}")
    print(f"Up weight shape: {up_proj_weight_torch.shape}")
    print(f"Down weight shape: {down_proj_weight_torch.shape}")

    check_output(output, output_torch_ref)
    print(f"✓ Static FFN with SwiGLU test completed{suffix}")
    print()


def test_ffn_static_gelu_vf():
    test_ffn_static_gelu(use_vf=True)


def test_ffn_static_swiglu_vf():
    test_ffn_static_swiglu(use_vf=True)


def test_ffn_dynamic_gelu(dynamic: bool = True):
    """Test dynamic FFN with GELU activation."""
    print("=" * 60)
    print("Testing Dynamic FFN with GELU Activation")
    print("=" * 60)

    batch_size = 48  # Not a multiple of basic_batch, so the last chunk is partial
    hidden_size = 512
    intermediate_size = 1024
    basic_batch = 32
    dtype = torch.bfloat16

    config = FFNConfig(
        batch_size=batch_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation="gelu",
        dtype=dtype,
        use_dynamic_shape=dynamic,
        basic_batch=basic_batch,
    )

    # Create PyTorch tensors
    hidden_states_torch = torch.randn(batch_size, hidden_size, dtype=dtype, device=_device) / math.sqrt(batch_size)
    gate_proj_weight_torch = torch.randn(hidden_size, intermediate_size, dtype=dtype, device=_device) / math.sqrt(
        batch_size
    )
    up_proj_weight_torch = torch.randn(hidden_size, intermediate_size, dtype=dtype, device=_device) / math.sqrt(
        batch_size
    )
    down_proj_weight_torch = torch.randn(intermediate_size, hidden_size, dtype=dtype, device=_device) / math.sqrt(
        batch_size
    )

    # PyTorch reference computation
    up_torch = torch.matmul(hidden_states_torch, up_proj_weight_torch)
    up_activated_torch = gelu_torch(up_torch.float()).to(dtype)
    output_torch_ref = torch.matmul(up_activated_torch, down_proj_weight_torch)

    print(f"Input shape: {hidden_states_torch.shape} (dynamic batch size: {batch_size})")
    print(f"Basic batch size: {basic_batch}")
    print(f"Number of iterations: {ceil_div(batch_size, basic_batch)}")

    output = torch.empty(batch_size, hidden_size, dtype=dtype, device=_device)
    if config.use_dynamic_shape and config.activation == "gelu":
        dynamic_gelu_activation_core(hidden_states_torch, up_proj_weight_torch, down_proj_weight_torch, output, config)
    else:
        ffn_activation_kernel(
            hidden_states_torch, gate_proj_weight_torch, up_proj_weight_torch, down_proj_weight_torch, output, config
        )
    check_output(output, output_torch_ref)

    print("✓ Dynamic FFN with GELU test completed")
    print()


def test_ffn_static_relu():
    """Test static FFN with ReLU activation."""
    print("=" * 60)
    print("Testing Static FFN with ReLU Activation")
    print("=" * 60)

    batch_size = 16
    hidden_size = 128
    intermediate_size = 1024
    dtype = torch.float16

    config = FFNConfig(
        batch_size=batch_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation="relu",
        dtype=dtype,
        use_dynamic_shape=False,
    )

    # Create PyTorch tensors
    hidden_states_torch = torch.randn(batch_size, hidden_size, dtype=dtype, device=_device) / math.sqrt(batch_size)
    gate_proj_weight_torch = torch.randn(hidden_size, intermediate_size, dtype=dtype, device=_device) / math.sqrt(
        batch_size
    )
    up_proj_weight_torch = torch.randn(hidden_size, intermediate_size, dtype=dtype, device=_device) / math.sqrt(
        batch_size
    )
    down_proj_weight_torch = torch.randn(intermediate_size, hidden_size, dtype=dtype, device=_device) / math.sqrt(
        batch_size
    )

    # PyTorch reference computation
    up_torch = torch.matmul(hidden_states_torch, up_proj_weight_torch)
    up_activated_torch = torch.relu(up_torch)
    output_torch_ref = torch.matmul(up_activated_torch, down_proj_weight_torch)

    output = torch.empty(batch_size, hidden_size, dtype=dtype, device=_device)
    ffn_activation_kernel(
        hidden_states_torch, gate_proj_weight_torch, up_proj_weight_torch, down_proj_weight_torch, output, config
    )
    print(f"Input shape: {hidden_states_torch.shape}")
    check_output(output, output_torch_ref)
    print("✓ Static FFN with ReLU test completed")
    print()


# Define available examples
CASES = [
    ("ffn_static_gelu::test_ffn_static_gelu", test_ffn_static_gelu),
    ("ffn_static_swiglu::test_ffn_static_swiglu", test_ffn_static_swiglu),
    ("ffn_static_relu::test_ffn_static_relu", test_ffn_static_relu),
    ("ffn_dynamic_gelu::test_ffn_dynamic_gelu", test_ffn_dynamic_gelu),
    ("ffn_static_gelu_vf::test_ffn_static_gelu_vf", test_ffn_static_gelu_vf),
    ("ffn_static_swiglu_vf::test_ffn_static_swiglu_vf", test_ffn_static_swiglu_vf),
]

_device = None
_cube_cores = 1
_vec_cores = 1


def main():
    """Run FFN module examples.

    Usage:
        python ffn_module_pypto_pro.py          # Run all examples
        python ffn_module_pypto_pro.py --list   # List all examples
    """
    global _device, _cube_cores, _vec_cores
    parser = argparse.ArgumentParser(
        description="FFN Module Test Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s              Run all examples
  %(prog)s ffn_static_gelu::test_ffn_static_gelu
             Run example ffn_static_gelu::test_ffn_static_gelu
  %(prog)s --list       List all available examples
        """,
    )
    parser.add_argument("case", nargs="?", help="Case id, e.g. ffn_static_gelu::test_ffn_static_gelu")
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
    _vec_cores = stream_limit["vector_core_num"]

    print("\n" + "=" * 60)
    print("PyPTO Pro FFN Module Cases")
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
        print("All FFN tests passed!")
        print("=" * 60)


if __name__ == "__main__":
    main()
