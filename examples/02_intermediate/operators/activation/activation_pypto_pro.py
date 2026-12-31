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
Custom Activation Functions Example for PyPTO Pro

This example demonstrates how to implement custom activation functions with PyPTO Pro
(tile-level) kernels. It shows:
- SiLU (Swish) activation: x * sigmoid(x)
- GELU activation: x * 0.5 * (1 + erf(x / sqrt(2)))
- SwiGLU activation: Swish(gate) * up
- GeGLU activation: GELU(gate) * up

Each activation is provided twice: a tile-level kernel, and a Reg (VF) kernel that keeps
intermediate results in the vector register file.

These activations are commonly used in modern transformer architectures.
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

import torch

try:
    import torch_npu
except ImportError as exc:
    print(f"SKIP: torch_npu is not available in this environment ({exc})")
    raise SystemExit(0)

# Constants for element creation
F_1 = 1.0
F_NEGA_1 = -1.0
F_2 = 2.0
F_HALF = 0.5
SQRT1_2 = 0.7071067811865476
ERF_P = 0.3275911
ERF_A1 = 0.254829592
ERF_A2 = -0.284496736
ERF_A3 = 1.421413741
ERF_A4 = -1.453152027
ERF_A5 = 1.061405429

VEC_M, VEC_N = 16, 128
VF_LANES = 64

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


# Reference implementations for verification
def silu_golden(x: torch.Tensor) -> torch.Tensor:
    """PyTorch reference implementation of SiLU."""
    return x * torch.sigmoid(x)


def gelu_golden(x: torch.Tensor) -> torch.Tensor:
    """PyTorch reference implementation of GELU."""
    return torch.nn.functional.gelu(x)


def swiglu_golden(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """PyTorch reference implementation of SwiGLU."""
    return (gate * torch.sigmoid(gate)) * up


def geglu_golden(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """PyTorch reference implementation of GeGLU."""
    return torch.nn.functional.gelu(gate) * up


def range_rows(m_blks):
    worker_id = pl.get_block_idx()
    worker_num = pl.get_block_num()
    per = (m_blks + worker_num - 1) // worker_num
    start = worker_id * per
    end = pl.min(start + per, m_blks)
    return start, end


def gelu_fp32(cur_x, cur_u, cur_a, cur_t, cur_y, cur_e, cur_w, cur_m):
    pl.muls(cur_u, cur_x, SQRT1_2)
    pl.lt(cur_m, cur_u, 0.0)
    pl.abs(cur_a, cur_u)
    pl.mul(cur_t, cur_a, cur_a)
    pl.neg(cur_e, cur_t)
    pl.exp(cur_t, cur_e)
    pl.muls(cur_y, cur_a, ERF_P)
    pl.adds(cur_e, cur_y, F_1)
    pl.recip(cur_y, cur_e)
    pl.expands(cur_e, ERF_A5)
    pl.mul(cur_w, cur_e, cur_y)
    pl.adds(cur_e, cur_w, ERF_A4)
    pl.mul(cur_w, cur_e, cur_y)
    pl.adds(cur_e, cur_w, ERF_A3)
    pl.mul(cur_w, cur_e, cur_y)
    pl.adds(cur_e, cur_w, ERF_A2)
    pl.mul(cur_w, cur_e, cur_y)
    pl.adds(cur_e, cur_w, ERF_A1)
    pl.mul(cur_a, cur_e, cur_y)
    pl.mul(cur_w, cur_a, cur_t)
    pl.expands(cur_a, F_2)
    pl.sub(cur_t, cur_a, cur_w)
    pl.select(cur_u, cur_m, cur_w, cur_t, cur_y)
    pl.muls(cur_a, cur_x, F_HALF)
    pl.mul(cur_w, cur_a, cur_u)


@pl.jit(auto_mutex=True)
def silu_activation_kernel(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
):
    tt_bf16 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    tt_fp32 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    t_x = pl.make_tile_group(type=tt_bf16, addrs=0x00000, mutex_ids=[0])
    t_x32 = pl.make_tile_group(type=tt_fp32, addrs=0x04000, mutex_ids=[1])
    t_s = pl.make_tile_group(type=tt_fp32, addrs=0x08000, mutex_ids=[2])
    t_e = pl.make_tile_group(type=tt_fp32, addrs=0x0C000, mutex_ids=[3])
    t_d = pl.make_tile_group(type=tt_fp32, addrs=0x10000, mutex_ids=[4])
    t_o = pl.make_tile_group(type=tt_bf16, addrs=0x14000, mutex_ids=[5])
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
                pl.muls(cur_s, cur_x32, F_NEGA_1)
                pl.exp(cur_e, cur_s)
                pl.adds(cur_s, cur_e, F_1)
                pl.expands(cur_d, F_1)
                pl.div(cur_e, cur_d, cur_s)
                pl.mul(cur_s, cur_x32, cur_e)
                pl.cast(cur_o, cur_s)
                pl.store(out, cur_o, [i * VEC_M, j * VEC_N])


@pl.jit(auto_mutex=True)
def gelu_activation_kernel(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
):
    tt_bf16 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    tt_fp32 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    tt_mask = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    t_x = pl.make_tile_group(type=tt_bf16, addrs=0x00000, mutex_ids=[0])
    t_x32 = pl.make_tile_group(type=tt_fp32, addrs=0x04000, mutex_ids=[1])
    t_u = pl.make_tile_group(type=tt_fp32, addrs=0x08000, mutex_ids=[2])
    t_a = pl.make_tile_group(type=tt_fp32, addrs=0x0C000, mutex_ids=[3])
    t_t = pl.make_tile_group(type=tt_fp32, addrs=0x10000, mutex_ids=[4])
    t_y = pl.make_tile_group(type=tt_fp32, addrs=0x14000, mutex_ids=[5])
    t_e = pl.make_tile_group(type=tt_fp32, addrs=0x18000, mutex_ids=[6])
    t_w = pl.make_tile_group(type=tt_fp32, addrs=0x1C000, mutex_ids=[7])
    t_m = pl.make_tile_group(type=tt_mask, addrs=0x20000, mutex_ids=[8])
    t_o = pl.make_tile_group(type=tt_bf16, addrs=0x24000, mutex_ids=[9])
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
                cur_x32, cur_u = t_x32.current(), t_u.current()
                cur_a, cur_t = t_a.current(), t_t.current()
                cur_y, cur_e = t_y.current(), t_e.current()
                cur_w, cur_m = t_w.current(), t_m.current()
                pl.set_validshape(cur_x, [valid_m, valid_n])
                pl.set_validshape(cur_x32, [valid_m, valid_n])
                pl.set_validshape(cur_u, [valid_m, valid_n])
                pl.set_validshape(cur_a, [valid_m, valid_n])
                pl.set_validshape(cur_t, [valid_m, valid_n])
                pl.set_validshape(cur_y, [valid_m, valid_n])
                pl.set_validshape(cur_e, [valid_m, valid_n])
                pl.set_validshape(cur_w, [valid_m, valid_n])
                pl.set_validshape(cur_m, [valid_m, valid_n])
                pl.set_validshape(cur_o, [valid_m, valid_n])
                pl.load(cur_x, x, [i * VEC_M, j * VEC_N])
                pl.cast(cur_x32, cur_x)
                gelu_fp32(cur_x32, cur_u, cur_a, cur_t, cur_y, cur_e, cur_w, cur_m)
                pl.cast(cur_o, cur_w)
                pl.store(out, cur_o, [i * VEC_M, j * VEC_N])


@pl.jit(auto_mutex=True)
def swiglu_activation_kernel(
    gate: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    up: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
):
    tt_bf16 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    tt_fp32 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    t_g = pl.make_tile_group(type=tt_bf16, addrs=0x00000, mutex_ids=[0])
    t_u = pl.make_tile_group(type=tt_bf16, addrs=0x04000, mutex_ids=[1])
    t_g32 = pl.make_tile_group(type=tt_fp32, addrs=0x08000, mutex_ids=[2])
    t_u32 = pl.make_tile_group(type=tt_fp32, addrs=0x0C000, mutex_ids=[3])
    t_s = pl.make_tile_group(type=tt_fp32, addrs=0x10000, mutex_ids=[4])
    t_e = pl.make_tile_group(type=tt_fp32, addrs=0x14000, mutex_ids=[5])
    t_d = pl.make_tile_group(type=tt_fp32, addrs=0x18000, mutex_ids=[6])
    t_o = pl.make_tile_group(type=tt_bf16, addrs=0x1C000, mutex_ids=[7])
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


@pl.jit(auto_mutex=True)
def geglu_activation_kernel(
    gate: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    up: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
):
    tt_bf16 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    tt_fp32 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    tt_mask = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    t_g = pl.make_tile_group(type=tt_bf16, addrs=0x00000, mutex_ids=[0])
    t_up = pl.make_tile_group(type=tt_bf16, addrs=0x04000, mutex_ids=[1])
    t_g32 = pl.make_tile_group(type=tt_fp32, addrs=0x08000, mutex_ids=[2])
    t_up32 = pl.make_tile_group(type=tt_fp32, addrs=0x0C000, mutex_ids=[3])
    t_u = pl.make_tile_group(type=tt_fp32, addrs=0x10000, mutex_ids=[4])
    t_a = pl.make_tile_group(type=tt_fp32, addrs=0x14000, mutex_ids=[5])
    t_t = pl.make_tile_group(type=tt_fp32, addrs=0x18000, mutex_ids=[6])
    t_y = pl.make_tile_group(type=tt_fp32, addrs=0x1C000, mutex_ids=[7])
    t_e = pl.make_tile_group(type=tt_fp32, addrs=0x20000, mutex_ids=[8])
    t_w = pl.make_tile_group(type=tt_fp32, addrs=0x24000, mutex_ids=[9])
    t_m = pl.make_tile_group(type=tt_mask, addrs=0x28000, mutex_ids=[10])
    t_o = pl.make_tile_group(type=tt_bf16, addrs=0x2C000, mutex_ids=[11])
    with pl.section_vector():
        m, n = gate.shape[0], gate.shape[1]
        m_blks = (m + VEC_M - 1) // VEC_M
        n_blks = (n + VEC_N - 1) // VEC_N
        start, end = range_rows(m_blks)
        for i in pl.range(start, end, 1):
            valid_m = pl.min(m - i * VEC_M, VEC_M)
            for j in pl.range(0, n_blks, 1):
                valid_n = pl.min(n - j * VEC_N, VEC_N)
                cur_g, cur_up, cur_o = t_g.current(), t_up.current(), t_o.current()
                cur_g32, cur_up32 = t_g32.current(), t_up32.current()
                cur_u, cur_a = t_u.current(), t_a.current()
                cur_t, cur_y = t_t.current(), t_y.current()
                cur_e, cur_w = t_e.current(), t_w.current()
                cur_m = t_m.current()
                pl.set_validshape(cur_g, [valid_m, valid_n])
                pl.set_validshape(cur_up, [valid_m, valid_n])
                pl.set_validshape(cur_g32, [valid_m, valid_n])
                pl.set_validshape(cur_up32, [valid_m, valid_n])
                pl.set_validshape(cur_u, [valid_m, valid_n])
                pl.set_validshape(cur_a, [valid_m, valid_n])
                pl.set_validshape(cur_t, [valid_m, valid_n])
                pl.set_validshape(cur_y, [valid_m, valid_n])
                pl.set_validshape(cur_e, [valid_m, valid_n])
                pl.set_validshape(cur_w, [valid_m, valid_n])
                pl.set_validshape(cur_m, [valid_m, valid_n])
                pl.set_validshape(cur_o, [valid_m, valid_n])
                pl.load(cur_g, gate, [i * VEC_M, j * VEC_N])
                pl.load(cur_up, up, [i * VEC_M, j * VEC_N])
                pl.cast(cur_g32, cur_g)
                pl.cast(cur_up32, cur_up)
                gelu_fp32(cur_g32, cur_u, cur_a, cur_t, cur_y, cur_e, cur_w, cur_m)
                pl.mul(cur_t, cur_w, cur_up32)
                pl.cast(cur_o, cur_t)
                pl.store(out, cur_o, [i * VEC_M, j * VEC_N])


@pl.vector_function
def silu_rows_vf(in_tile, out_tile, n_rows: pl.DT_INT64, n_cols: pl.DT_INT64):
    preg_all = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    one = vf.full(F_1, preg_all, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    for row in pl.range(0, n_rows):
        base = row * VEC_N
        for col in pl.range(0, n_cols, VF_LANES):
            preg = vf.update_mask(pl.min(n_cols - col, VF_LANES), dtype=pl.DT_FP32)
            off = base + col
            x = vf.load_align(in_tile, off)
            s = vf.muls(x, F_NEGA_1, preg)
            e = vf.exp(s, preg)
            s = vf.adds(e, F_1, preg)
            e = vf.div(one, s, preg)
            y = vf.mul(x, e, preg)
            vf.store_align(out_tile, y, preg, off)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def gelu_rows_vf(in_tile, out_tile, n_rows: pl.DT_INT64, n_cols: pl.DT_INT64):
    preg_all = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    one = vf.full(F_1, preg_all, dtype=pl.DT_FP32)
    two = vf.full(F_2, preg_all, dtype=pl.DT_FP32)
    a5 = vf.full(ERF_A5, preg_all, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    for row in pl.range(0, n_rows):
        base = row * VEC_N
        for col in pl.range(0, n_cols, VF_LANES):
            preg = vf.update_mask(pl.min(n_cols - col, VF_LANES), dtype=pl.DT_FP32)
            off = base + col
            x = vf.load_align(in_tile, off)
            u = vf.muls(x, SQRT1_2, preg)
            neg = vf.lt(u, 0.0, preg)
            a = vf.abs(u, preg)
            t = vf.mul(a, a, preg)
            e = vf.neg(t, preg)
            t = vf.exp(e, preg)
            y = vf.muls(a, ERF_P, preg)
            e = vf.adds(y, F_1, preg)
            y = vf.div(one, e, preg)
            w = vf.mul(a5, y, preg)
            e = vf.adds(w, ERF_A4, preg)
            w = vf.mul(e, y, preg)
            e = vf.adds(w, ERF_A3, preg)
            w = vf.mul(e, y, preg)
            e = vf.adds(w, ERF_A2, preg)
            w = vf.mul(e, y, preg)
            e = vf.adds(w, ERF_A1, preg)
            a = vf.mul(e, y, preg)
            w = vf.mul(a, t, preg)
            t = vf.sub(two, w, preg)
            u = vf.select(w, t, neg)
            a = vf.muls(x, F_HALF, preg)
            y = vf.mul(a, u, preg)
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


@pl.vector_function
def geglu_rows_vf(gate_tile, up_tile, out_tile, n_rows: pl.DT_INT64, n_cols: pl.DT_INT64):
    preg_all = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    one = vf.full(F_1, preg_all, dtype=pl.DT_FP32)
    two = vf.full(F_2, preg_all, dtype=pl.DT_FP32)
    a5 = vf.full(ERF_A5, preg_all, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    for row in pl.range(0, n_rows):
        base = row * VEC_N
        for col in pl.range(0, n_cols, VF_LANES):
            preg = vf.update_mask(pl.min(n_cols - col, VF_LANES), dtype=pl.DT_FP32)
            off = base + col
            g = vf.load_align(gate_tile, off)
            u = vf.load_align(up_tile, off)
            v = vf.muls(g, SQRT1_2, preg)
            neg = vf.lt(v, 0.0, preg)
            a = vf.abs(v, preg)
            t = vf.mul(a, a, preg)
            e = vf.neg(t, preg)
            t = vf.exp(e, preg)
            y = vf.muls(a, ERF_P, preg)
            e = vf.adds(y, F_1, preg)
            y = vf.div(one, e, preg)
            w = vf.mul(a5, y, preg)
            e = vf.adds(w, ERF_A4, preg)
            w = vf.mul(e, y, preg)
            e = vf.adds(w, ERF_A3, preg)
            w = vf.mul(e, y, preg)
            e = vf.adds(w, ERF_A2, preg)
            w = vf.mul(e, y, preg)
            e = vf.adds(w, ERF_A1, preg)
            a = vf.mul(e, y, preg)
            w = vf.mul(a, t, preg)
            t = vf.sub(two, w, preg)
            v = vf.select(w, t, neg)
            a = vf.muls(g, F_HALF, preg)
            y = vf.mul(a, v, preg)
            y = vf.mul(y, u, preg)
            vf.store_align(out_tile, y, preg, off)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.jit(auto_mutex=True)
def silu_vf_kernel(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
):
    tt_bf16 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    tt_fp32 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    t_x = pl.make_tile_group(type=tt_bf16, addrs=0x00000, mutex_ids=[0])
    t_x32 = pl.make_tile_group(type=tt_fp32, addrs=0x04000, mutex_ids=[1])
    t_o32 = pl.make_tile_group(type=tt_fp32, addrs=0x08000, mutex_ids=[2])
    t_o = pl.make_tile_group(type=tt_bf16, addrs=0x0C000, mutex_ids=[3])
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
                silu_rows_vf(cur_x32, cur_o32, valid_m, valid_n)
                pl.cast(cur_o, cur_o32)
                pl.store(out, cur_o, [i * VEC_M, j * VEC_N])


@pl.jit(auto_mutex=True)
def gelu_vf_kernel(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
):
    tt_bf16 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    tt_fp32 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    t_x = pl.make_tile_group(type=tt_bf16, addrs=0x00000, mutex_ids=[0])
    t_x32 = pl.make_tile_group(type=tt_fp32, addrs=0x04000, mutex_ids=[1])
    t_o32 = pl.make_tile_group(type=tt_fp32, addrs=0x08000, mutex_ids=[2])
    t_o = pl.make_tile_group(type=tt_bf16, addrs=0x0C000, mutex_ids=[3])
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


@pl.jit(auto_mutex=True)
def swiglu_vf_kernel(
    gate: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    up: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
):
    tt_bf16 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    tt_fp32 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    t_g = pl.make_tile_group(type=tt_bf16, addrs=0x00000, mutex_ids=[0])
    t_u = pl.make_tile_group(type=tt_bf16, addrs=0x04000, mutex_ids=[1])
    t_g32 = pl.make_tile_group(type=tt_fp32, addrs=0x08000, mutex_ids=[2])
    t_u32 = pl.make_tile_group(type=tt_fp32, addrs=0x0C000, mutex_ids=[3])
    t_o32 = pl.make_tile_group(type=tt_fp32, addrs=0x10000, mutex_ids=[4])
    t_o = pl.make_tile_group(type=tt_bf16, addrs=0x14000, mutex_ids=[5])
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


@pl.jit(auto_mutex=True)
def geglu_vf_kernel(
    gate: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    up: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
):
    tt_bf16 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    tt_fp32 = pl.TileType(shape=[VEC_M, VEC_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                          valid_shape=[-1, -1])
    t_g = pl.make_tile_group(type=tt_bf16, addrs=0x00000, mutex_ids=[0])
    t_u = pl.make_tile_group(type=tt_bf16, addrs=0x04000, mutex_ids=[1])
    t_g32 = pl.make_tile_group(type=tt_fp32, addrs=0x08000, mutex_ids=[2])
    t_u32 = pl.make_tile_group(type=tt_fp32, addrs=0x0C000, mutex_ids=[3])
    t_o32 = pl.make_tile_group(type=tt_fp32, addrs=0x10000, mutex_ids=[4])
    t_o = pl.make_tile_group(type=tt_bf16, addrs=0x14000, mutex_ids=[5])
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
                geglu_rows_vf(cur_g32, cur_u32, cur_o32, valid_m, valid_n)
                pl.cast(cur_o, cur_o32)
                pl.store(out, cur_o, [i * VEC_M, j * VEC_N])


def launch(kernel, cores, *args):
    kernel[None, cores](*args)
    torch.npu.synchronize()


def check_output(out_torch, expected, name):
    max_diff = (out_torch.float() - expected.float()).abs().max().item()
    print(f"Output shape: {out_torch.shape}")
    print(f"Max difference: {max_diff:.6f}")
    assert max_diff < 1e-1, "Result mismatch!"
    print(f"✓ {name} passed")
    print()


def test_silu():
    """Test SiLU activation."""
    print("=" * 60)
    print("Test: SiLU Activation")
    print("=" * 60)

    shape = (32, 128)
    x_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    out_torch = torch.empty(shape, dtype=torch.bfloat16, device=_device)
    launch(silu_activation_kernel, _vec_cores, x_torch, out_torch)

    print(f"Input shape: {x_torch.shape}")
    check_output(out_torch, silu_golden(x_torch), "SiLU")


def test_gelu():
    """Test GELU activation."""
    print("=" * 60)
    print("Test: GELU Activation")
    print("=" * 60)

    shape = (32, 128)
    x_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    out_torch = torch.empty(shape, dtype=torch.bfloat16, device=_device)
    launch(gelu_activation_kernel, _vec_cores, x_torch, out_torch)

    print(f"Input shape: {x_torch.shape}")
    check_output(out_torch, gelu_golden(x_torch), "GELU")


def test_swiglu():
    """Test SwiGLU activation."""
    print("=" * 60)
    print("Test: SwiGLU Activation")
    print("=" * 60)

    shape = (32, 128)
    gate_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    up_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    out_torch = torch.empty(shape, dtype=torch.bfloat16, device=_device)
    launch(swiglu_activation_kernel, _vec_cores, gate_torch, up_torch, out_torch)

    print(f"Gate shape: {gate_torch.shape}")
    print(f"Up shape: {up_torch.shape}")
    check_output(out_torch, swiglu_golden(gate_torch, up_torch), "SwiGLU")


def test_geglu():
    """Test GeGLU activation."""
    print("=" * 60)
    print("Test: GeGLU Activation")
    print("=" * 60)

    shape = (32, 128)
    gate_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    up_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    out_torch = torch.empty(shape, dtype=torch.bfloat16, device=_device)
    launch(geglu_activation_kernel, _vec_cores, gate_torch, up_torch, out_torch)

    print(f"Gate shape: {gate_torch.shape}")
    print(f"Up shape: {up_torch.shape}")
    check_output(out_torch, geglu_golden(gate_torch, up_torch), "GeGLU")


def test_dynamic_shape():
    """Test all activations on a shape that is not a multiple of the tile shape."""
    print("=" * 60)
    print("Test: Dynamic Shape with Tail Tiles")
    print("=" * 60)

    shape = (70, 200)
    x_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    gate_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    up_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    print(f"Input shape: {shape} (tile shape: ({VEC_M}, {VEC_N}))")

    for name, kernel, inputs, golden_fn in (
        ("SiLU", silu_activation_kernel, (x_torch,), silu_golden),
        ("GELU", gelu_activation_kernel, (x_torch,), gelu_golden),
        ("SwiGLU", swiglu_activation_kernel, (gate_torch, up_torch), swiglu_golden),
        ("GeGLU", geglu_activation_kernel, (gate_torch, up_torch), geglu_golden),
    ):
        out_torch = torch.empty(shape, dtype=torch.bfloat16, device=_device)
        launch(kernel, _vec_cores, *inputs, out_torch)
        print(f"{name}:")
        check_output(out_torch, golden_fn(*inputs), name)


def test_silu_vf():
    print("=" * 60)
    print("Test: SiLU Activation (VF)")
    print("=" * 60)

    shape = (32, 128)
    x_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    out_torch = torch.empty(shape, dtype=torch.bfloat16, device=_device)
    launch(silu_vf_kernel, _vec_cores, x_torch, out_torch)

    print(f"Input shape: {x_torch.shape}")
    check_output(out_torch, silu_golden(x_torch), "SiLU (VF)")


def test_gelu_vf():
    print("=" * 60)
    print("Test: GELU Activation (VF)")
    print("=" * 60)

    shape = (32, 128)
    x_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    out_torch = torch.empty(shape, dtype=torch.bfloat16, device=_device)
    launch(gelu_vf_kernel, _vec_cores, x_torch, out_torch)

    print(f"Input shape: {x_torch.shape}")
    check_output(out_torch, gelu_golden(x_torch), "GELU (VF)")


def test_swiglu_vf():
    print("=" * 60)
    print("Test: SwiGLU Activation (VF)")
    print("=" * 60)

    shape = (32, 128)
    gate_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    up_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    out_torch = torch.empty(shape, dtype=torch.bfloat16, device=_device)
    launch(swiglu_vf_kernel, _vec_cores, gate_torch, up_torch, out_torch)

    print(f"Gate shape: {gate_torch.shape}")
    print(f"Up shape: {up_torch.shape}")
    check_output(out_torch, swiglu_golden(gate_torch, up_torch), "SwiGLU (VF)")


def test_geglu_vf():
    print("=" * 60)
    print("Test: GeGLU Activation (VF)")
    print("=" * 60)

    shape = (32, 128)
    gate_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    up_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    out_torch = torch.empty(shape, dtype=torch.bfloat16, device=_device)
    launch(geglu_vf_kernel, _vec_cores, gate_torch, up_torch, out_torch)

    print(f"Gate shape: {gate_torch.shape}")
    print(f"Up shape: {up_torch.shape}")
    check_output(out_torch, geglu_golden(gate_torch, up_torch), "GeGLU (VF)")


def test_dynamic_shape_vf():
    print("=" * 60)
    print("Test: Dynamic Shape with Tail Tiles (VF)")
    print("=" * 60)

    shape = (70, 200)
    x_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    gate_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    up_torch = torch.randn(shape, dtype=torch.bfloat16, device=_device)
    print(f"Input shape: {shape} (tile shape: ({VEC_M}, {VEC_N}))")

    for name, kernel, inputs, golden_fn in (
        ("SiLU", silu_vf_kernel, (x_torch,), silu_golden),
        ("GELU", gelu_vf_kernel, (x_torch,), gelu_golden),
        ("SwiGLU", swiglu_vf_kernel, (gate_torch, up_torch), swiglu_golden),
        ("GeGLU", geglu_vf_kernel, (gate_torch, up_torch), geglu_golden),
    ):
        out_torch = torch.empty(shape, dtype=torch.bfloat16, device=_device)
        launch(kernel, _vec_cores, *inputs, out_torch)
        print(f"{name}:")
        check_output(out_torch, golden_fn(*inputs), name)


# Define available examples
CASES = [
    ("gelu::test_gelu", test_gelu),
    ("silu::test_silu", test_silu),
    ("swiglu::test_swiglu", test_swiglu),
    ("geglu::test_geglu", test_geglu),
    ("dynamic_shape::test_dynamic_shape", test_dynamic_shape),
    ("silu_vf::test_silu_vf", test_silu_vf),
    ("gelu_vf::test_gelu_vf", test_gelu_vf),
    ("swiglu_vf::test_swiglu_vf", test_swiglu_vf),
    ("geglu_vf::test_geglu_vf", test_geglu_vf),
    ("dynamic_shape_vf::test_dynamic_shape_vf", test_dynamic_shape_vf),
]

_device = None
_vec_cores = 1


def main():
    """Run custom activation examples.

    Usage:
        python activation_pypto_pro.py          # Run all examples
        python activation_pypto_pro.py --list   # List all examples
    """
    global _device, _vec_cores
    parser = argparse.ArgumentParser(
        description="PyPTO Pro Custom Activation Functions Examples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s              Run all examples
  %(prog)s silu::test_silu
             Run example silu::test_silu
  %(prog)s --list       List all available examples
        """,
    )
    parser.add_argument("case", nargs="?", help="Case id, e.g. silu::test_silu")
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
    _vec_cores = torch.npu.get_stream_limit(torch.npu.current_stream())["vector_core_num"]

    print("\n" + "=" * 60)
    print("PyPTO Pro Custom Activation Functions Examples")
    print("=" * 60 + "\n")

    ran = 0
    for name, func in CASES:
        if args.case and name != args.case:
            continue
        ran += 1
        func()

    if ran > 1:
        print("=" * 60)
        print("All custom activation tests passed!")
        print("=" * 60)


if __name__ == "__main__":
    main()
