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
Element-wise Operation Examples for PyPTO PRO

Usage:
    python elementwise_ops_pypto_pro.py              # Run all examples
    python elementwise_ops_pypto_pro.py --list       # List all available examples
    python elementwise_ops_pypto_pro.py abs::test_abs_basic    # Run a specific case (name from --list)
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

TILE_M, TILE_N = 32, 64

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


def fp32_type():
    return pl.TileType(shape=[TILE_M, TILE_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                       valid_shape=[-1, -1])


def two_tiles():
    tt = fp32_type()
    a = pl.make_tile_group(type=tt, addrs=0x00000, mutex_ids=[0, 1])   # 0x00000、0x02000
    b = pl.make_tile_group(type=tt, addrs=0x04000, mutex_ids=[2, 3])   # 0x04000、0x06000
    return a, b


def three_tiles():
    tt = fp32_type()
    a = pl.make_tile_group(type=tt, addrs=0x00000, mutex_ids=[0, 1])
    b = pl.make_tile_group(type=tt, addrs=0x04000, mutex_ids=[2, 3])
    c = pl.make_tile_group(type=tt, addrs=0x08000, mutex_ids=[4, 5])
    return a, b, c


def cast_tiles():
    i32 = pl.TileType(shape=[TILE_M, TILE_N], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec,
                      valid_shape=[-1, -1])
    a = pl.make_tile_group(type=fp32_type(), addrs=0x00000, mutex_ids=[0, 1])
    k = pl.make_tile_group(type=i32, addrs=0x04000, mutex_ids=[2, 3])
    c = pl.make_tile_group(type=fp32_type(), addrs=0x08000, mutex_ids=[4, 5])
    return a, k, c


def range_rows(blocks):
    core_id = pl.get_block_idx() // pl.get_subblock_num()
    core_num = pl.get_block_num()
    per = (blocks + core_num - 1) // core_num
    start = core_id * per
    end = pl.min(start + per, blocks)
    return start, end


def load_bcast(tile, src, bi, src_rows, valid_rows, n):
    if src_rows == 1:
        row0 = tile[0:1, 0:TILE_N]
        pl.set_validshape(row0, [1, n])
        pl.load_tile(row0, src, [0, 0])
        for r in pl.range(1, valid_rows, 1):
            dst = tile[r:r + 1, 0:TILE_N]
            pl.set_validshape(dst, [1, n])
            pl.move(dst, row0)
        pl.set_validshape(tile, [valid_rows, n])
    else:
        pl.set_validshape(tile, [valid_rows, n])
        pl.load_tile(tile, src, [bi, 0])


# ============================================================================
# ABS Examples
# ============================================================================


@pl.jit(auto_mutex=True)
def abs_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
               out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    ta, tb = two_tiles()
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, b = ta.next(), tb.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(b, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            pl.abs(b, a)
            pl.store_tile(out, b, [bi, 0])


# ============================================================================
# ADD Examples
# ============================================================================


@pl.jit(auto_mutex=True)
def add_kernel(a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
               b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
               out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    ta, tb, tc = three_tiles()
    with pl.section_vector():
        m, n = a.shape[0], a.shape[1]
        b_rows = b.shape[0]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            x, y, z = ta.next(), tb.next(), tc.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(x, [valid_rows, n])
            pl.set_validshape(z, [valid_rows, n])
            pl.load_tile(x, a, [bi, 0])
            load_bcast(y, b, bi, b_rows, valid_rows, n)
            pl.add(z, x, y)
            pl.store_tile(out, z, [bi, 0])


@pl.jit(auto_mutex=True)
def add_scalar_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                      out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32], scalar: pl.DT_FP32):
    ta, tb = two_tiles()
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, b = ta.next(), tb.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(b, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            pl.add(b, a, scalar)
            pl.store_tile(out, b, [bi, 0])


# ============================================================================
# CLIP Examples
# ============================================================================

@pl.jit(auto_mutex=True)
def clip_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                min_: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                max_: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    tt = fp32_type()
    ta = pl.make_tile_group(type=tt, addrs=0x00000, mutex_ids=[0, 1])
    tlo = pl.make_tile_group(type=tt, addrs=0x04000, mutex_ids=[2, 3])
    thi = pl.make_tile_group(type=tt, addrs=0x08000, mutex_ids=[4, 5])
    tb = pl.make_tile_group(type=tt, addrs=0x0C000, mutex_ids=[6, 7])
    tc = pl.make_tile_group(type=tt, addrs=0x10000, mutex_ids=[8, 9])
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        lo_rows, hi_rows = min_.shape[0], max_.shape[0]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, lo, hi, b, c = ta.next(), tlo.next(), thi.next(), tb.next(), tc.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(b, [valid_rows, n])
            pl.set_validshape(c, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            load_bcast(lo, min_, bi, lo_rows, valid_rows, n)
            load_bcast(hi, max_, bi, hi_rows, valid_rows, n)
            pl.minimum(b, a, hi)
            pl.maximum(c, b, lo)
            pl.store_tile(out, c, [bi, 0])


# ============================================================================
# DIV Examples
# ============================================================================


@pl.jit(auto_mutex=True)
def div_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
               y: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
               out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    ta, tb, tc = three_tiles()
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        y_rows = y.shape[0]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, b, c = ta.next(), tb.next(), tc.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(c, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            load_bcast(b, y, bi, y_rows, valid_rows, n)
            pl.div(c, a, b)
            pl.store_tile(out, c, [bi, 0])


@pl.jit(auto_mutex=True)
def div_scalar_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                      out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32], scalar: pl.DT_FP32):
    ta, tb = two_tiles()
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, b = ta.next(), tb.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(b, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            pl.div(b, a, scalar)
            pl.store_tile(out, b, [bi, 0])


# ============================================================================
# EXP / LOG / NEG / RSQRT / SQRT Examples
# ============================================================================


@pl.jit(auto_mutex=True)
def exp_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
               out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    ta, tb = two_tiles()
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, b = ta.next(), tb.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(b, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            pl.exp(b, a)
            pl.store_tile(out, b, [bi, 0])


@pl.jit(auto_mutex=True)
def log_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
               out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    ta, tb = two_tiles()
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, b = ta.next(), tb.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(b, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            pl.log(b, a)
            pl.store_tile(out, b, [bi, 0])


@pl.jit(auto_mutex=True)
def neg_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
               out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    ta, tb = two_tiles()
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, b = ta.next(), tb.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(b, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            pl.neg(b, a)
            pl.store_tile(out, b, [bi, 0])


@pl.jit(auto_mutex=True)
def rsqrt_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                 out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    ta, tb = two_tiles()
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, b = ta.next(), tb.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(b, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            pl.rsqrt(b, a)
            pl.store_tile(out, b, [bi, 0])


@pl.jit(auto_mutex=True)
def sqrt_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    ta, tb = two_tiles()
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, b = ta.next(), tb.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(b, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            pl.sqrt(b, a)
            pl.store_tile(out, b, [bi, 0])


# ============================================================================
# MUL Examples
# ============================================================================


@pl.jit(auto_mutex=True)
def mul_kernel(a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
               b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
               out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    ta, tb, tc = three_tiles()
    with pl.section_vector():
        m, n = a.shape[0], a.shape[1]
        b_rows = b.shape[0]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            x, y, z = ta.next(), tb.next(), tc.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(x, [valid_rows, n])
            pl.set_validshape(z, [valid_rows, n])
            pl.load_tile(x, a, [bi, 0])
            load_bcast(y, b, bi, b_rows, valid_rows, n)
            pl.mul(z, x, y)
            pl.store_tile(out, z, [bi, 0])


@pl.jit(auto_mutex=True)
def mul_scalar_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                      out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32], scalar: pl.DT_FP32):
    ta, tb = two_tiles()
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, b = ta.next(), tb.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(b, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            pl.mul(b, a, scalar)
            pl.store_tile(out, b, [bi, 0])


# ============================================================================
# SUB Examples
# ============================================================================


@pl.jit(auto_mutex=True)
def sub_kernel(a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
               b: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
               out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    ta, tb, tc = three_tiles()
    with pl.section_vector():
        m, n = a.shape[0], a.shape[1]
        b_rows = b.shape[0]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            x, y, z = ta.next(), tb.next(), tc.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(x, [valid_rows, n])
            pl.set_validshape(z, [valid_rows, n])
            pl.load_tile(x, a, [bi, 0])
            load_bcast(y, b, bi, b_rows, valid_rows, n)
            pl.sub(z, x, y)
            pl.store_tile(out, z, [bi, 0])


@pl.jit(auto_mutex=True)
def sub_scalar_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                      out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32], scalar: pl.DT_FP32):
    ta, tb = two_tiles()
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, b = ta.next(), tb.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(b, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            pl.sub(b, a, scalar)
            pl.store_tile(out, b, [bi, 0])


# ============================================================================
# POW Examples: pow(x, b) = exp(b * log(x))，要求 x > 0
# ============================================================================


@pl.jit(auto_mutex=True)
def pow_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
               out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32], exponent: pl.DT_FP32):
    tt = fp32_type()
    ta = pl.make_tile_group(type=tt, addrs=0x00000, mutex_ids=[0, 1])
    tl = pl.make_tile_group(type=tt, addrs=0x04000, mutex_ids=[2, 3])
    ts = pl.make_tile_group(type=tt, addrs=0x08000, mutex_ids=[4, 5])
    tc = pl.make_tile_group(type=tt, addrs=0x0C000, mutex_ids=[6, 7])
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, lg, s, c = ta.next(), tl.next(), ts.next(), tc.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(lg, [valid_rows, n])
            pl.set_validshape(s, [valid_rows, n])
            pl.set_validshape(c, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            pl.log(lg, a)
            pl.mul(s, lg, exponent)
            pl.exp(c, s)
            pl.store_tile(out, c, [bi, 0])


# ============================================================================
# 取整类算子：FP32 --cast(舍入模式)--> INT32 --cast--> FP32
# ============================================================================


@pl.jit(auto_mutex=True)
def floor_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                 out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    ta, tk, tc = cast_tiles()
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, k, c = ta.next(), tk.next(), tc.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(k, [valid_rows, n])
            pl.set_validshape(c, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            pl.cast(k, a, mode=pl.RoundMode.CAST_FLOOR)
            pl.cast(c, k)
            pl.store_tile(out, c, [bi, 0])


@pl.jit(auto_mutex=True)
def ceil_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    ta, tk, tc = cast_tiles()
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, k, c = ta.next(), tk.next(), tc.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(k, [valid_rows, n])
            pl.set_validshape(c, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            pl.cast(k, a, mode=pl.RoundMode.CAST_CEIL)
            pl.cast(c, k)
            pl.store_tile(out, c, [bi, 0])


@pl.jit(auto_mutex=True)
def trunc_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                 out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32]):
    ta, tk, tc = cast_tiles()
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, k, c = ta.next(), tk.next(), tc.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(k, [valid_rows, n])
            pl.set_validshape(c, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            pl.cast(k, a, mode=pl.RoundMode.CAST_TRUNC)
            pl.cast(c, k)
            pl.store_tile(out, c, [bi, 0])


@pl.jit(auto_mutex=True)
def round_kernel(x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
                 out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32], scale: pl.DT_FP32):
    """round(x, decimals=d) = round(x * 10^d) / 10^d，scale 由 Host 传入 10^d。"""
    ti = pl.TileType(shape=[TILE_M, TILE_N], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec,
                     valid_shape=[-1, -1])
    ta = pl.make_tile_group(type=fp32_type(), addrs=0x00000, mutex_ids=[0, 1])
    ts = pl.make_tile_group(type=fp32_type(), addrs=0x04000, mutex_ids=[2, 3])
    tk = pl.make_tile_group(type=ti, addrs=0x08000, mutex_ids=[4, 5])
    tc = pl.make_tile_group(type=fp32_type(), addrs=0x0C000, mutex_ids=[6, 7])
    with pl.section_vector():
        m, n = x.shape[0], x.shape[1]
        blocks = (m + TILE_M - 1) // TILE_M
        start, end = range_rows(blocks)
        for bi in pl.range(start, end, 1):
            a, s, k, c = ta.next(), ts.next(), tk.next(), tc.next()
            valid_rows = pl.min(m - bi * TILE_M, TILE_M)
            pl.set_validshape(a, [valid_rows, n])
            pl.set_validshape(s, [valid_rows, n])
            pl.set_validshape(k, [valid_rows, n])
            pl.set_validshape(c, [valid_rows, n])
            pl.load_tile(a, x, [bi, 0])
            pl.mul(s, a, scale)
            pl.cast(k, s, mode=pl.RoundMode.CAST_RINT)
            pl.cast(s, k)
            pl.div(c, s, scale)
            pl.store_tile(out, c, [bi, 0])


# ============================================================================
# Main Function
# ============================================================================


_device = None
_max_blocks = 1


def _t2(data):
    if isinstance(data, torch.Tensor):
        return data if data.dim() > 1 else data.view(1, -1)
    t = torch.tensor(data, dtype=torch.float32, device=_device)
    if t.dim() == 1:
        t = t.view(1, -1)
    if t.shape[1] > TILE_N:
        raise ValueError(f"列数 {t.shape[1]} 超过 Tile 的列数 TILE_N={TILE_N}，当前实现最多支持 {TILE_N} 列")
    return t


def _rand(*shape):
    return lambda: torch.randn(*shape, device=_device)


def _pos(*shape):
    return lambda: torch.rand(*shape, device=_device) + 0.5


def _full(value, *shape):
    return lambda: torch.full(shape, value, device=_device)


def _clamp(a, lo, hi):
    return a.clamp(lo, hi)


def _round_scaled(a, scale):
    return torch.round(a * scale) / scale


CASES = [
    ("abs::test_abs_basic", abs_kernel, [[-1, -8, 2]], (), torch.abs),
    ("add::test_add_basic", add_kernel, [[1, 2, 3], [4, 5, 6]], (), torch.add),
    ("add::test_add_broadcast", add_kernel, [[[1, 2], [3, 4]], [1, 2]], (), torch.add),
    ("add::test_add_scalar", add_scalar_kernel, [[1, 2, 3]], (2.0,), torch.add),
    ("clip::test_clip_basic", clip_kernel, [[[0, 2, 4], [3, 4, 6]], [[1, 1, 1], [1, 1, 1]],
                                                        [[3, 3, 3], [3, 3, 3]]], (), _clamp),
    ("clip::test_clip_broadcast", clip_kernel, [[[0, 2, 4], [3, 4, 6]], [1, 1, 1], [3, 3, 3]], (), _clamp),
    ("div::test_div_basic", div_kernel, [[6, 10, 15], [2, 5, 3]], (), torch.div),
    ("div::test_div_broadcast", div_kernel, [[[1, 2], [3, 4]], [1, 2]], (), torch.div),
    ("div::test_div_scalar", div_scalar_kernel, [[1, 2, 3]], (2.0,), torch.div),
    ("exp::test_exp_basic", exp_kernel, [[0, 1, 2]], (), torch.exp),
    ("log::test_log_basic", log_kernel, [[1, 2, 3]], (), torch.log),
    ("mul::test_mul_basic", mul_kernel, [[1, 2, 3], [4, 5, 6]], (), torch.mul),
    ("mul::test_mul_broadcast", mul_kernel, [[[1, 2], [3, 4]], [1, 2]], (), torch.mul),
    ("mul::test_mul_scalar", mul_scalar_kernel, [[1, 2, 3]], (2.0,), torch.mul),
    ("neg::test_neg_basic", neg_kernel, [[[1, 4], [16, 9]]], (), torch.neg),
    ("pow::test_pow_basic", pow_kernel, [[3, 3]], (2.0,), torch.pow),
    ("round::test_round_basic", round_kernel, [[[1.21, 2.35], [3.65, 4.76]]], (10.0,), _round_scaled),
    ("rsqrt::test_rsqrt_basic", rsqrt_kernel, [[[1, 4], [16, 9]]], (), torch.rsqrt),
    ("ceil::test_ceil_basic", ceil_kernel, [[[1.2, 4.7], [-1.1, 9.0]]], (), torch.ceil),
    ("floor::test_floor_basic", floor_kernel, [[[1.2, 4.7], [-1.1, 9.0]]], (), torch.floor),
    ("trunc::test_trunc_basic", trunc_kernel, [[[1.2, 4.1], [16.8, 9.3]]], (), torch.trunc),
    ("sqrt::test_sqrt_basic", sqrt_kernel, [[[1, 4], [16, 9]]], (), torch.sqrt),
    ("sub::test_sub_basic", sub_kernel, [[4, 5, 6], [1, 2, 3]], (), torch.sub),
    ("sub::test_sub_broadcast", sub_kernel, [[[1, 2], [3, 4]], [1, 2]], (), torch.sub),
    ("sub::test_sub_scalar", sub_scalar_kernel, [[1, 2, 3]], (2.0,), torch.sub),
    ("abs::test_abs_multi_block", abs_kernel, [_rand(70, 40)], (), torch.abs),
    ("abs::test_abs_full_blocks", abs_kernel, [_rand(64, TILE_N)], (), torch.abs),
    ("add::test_add_multi_block", add_kernel, [_rand(70, TILE_N), _rand(70, TILE_N)], (), torch.add),
    ("add::test_add_broadcast_multi_block", add_kernel,
     [_rand(100, 33), _rand(1, 33)], (), torch.add),
    ("add::test_add_scalar_multi_block", add_scalar_kernel, [_rand(70, 17)], (2.0,), torch.add),
    ("clip::test_clip_broadcast_multi_block", clip_kernel,
     [_rand(70, TILE_N), _full(-0.5, 1, TILE_N), _full(0.5, 1, TILE_N)], (), _clamp),
    ("pow::test_pow_multi_block", pow_kernel, [_pos(70, TILE_N)], (2.0,), torch.pow),
    ("floor::test_floor_multi_block", floor_kernel, [_rand(70, 48)], (), torch.floor),
]


def run_case(name, kernel, inputs, scalars, golden_fn):
    tensors = [_t2(d() if callable(d) else d) for d in inputs]
    out = torch.empty_like(tensors[0])
    rows = tensors[0].shape[0]
    blocks = (rows + TILE_M - 1) // TILE_M
    kernel[None, min(_max_blocks, blocks)](*tensors, out, *scalars)
    torch.npu.synchronize()
    got, expected = out.cpu(), golden_fn(*tensors, *scalars).cpu()
    assert_allclose(got.numpy(), expected.numpy(), rtol=1e-3, atol=1e-3)
    if got.numel() > 32:
        print(f"Shape:    {tuple(got.shape)}, row blocks: {blocks}")
        print(f"Max diff: {(got - expected).abs().max().item():.6f}")
    else:
        print(f"Output:   {got}")
        print(f"Expected: {expected}")
    print(f"✓ {name} passed")


def main():
    """Run element-wise examples.

    Usage:
        python elementwise_ops_pypto_pro.py              # Run all examples
        python elementwise_ops_pypto_pro.py --list       # List all available examples
        python elementwise_ops_pypto_pro.py abs::test_abs_basic    # Run a specific case (name from --list)
    """
    parser = argparse.ArgumentParser(
        description="PyPTO Pro Element-wise Operation Examples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                      Run all examples
  %(prog)s --list               List all available examples
  %(prog)s abs::test_abs_basic    Run a specific case
        """,
    )
    global _device, _max_blocks
    parser.add_argument("case", nargs="?", help="Case id, e.g. add::test_add_basic")
    parser.add_argument("--list", action="store_true", help="List all cases")
    args = parser.parse_args()

    if args.list:
        for name, *_ in CASES:
            print(f"  {name}")
        return

    if args.case and args.case not in {name for name, *_ in CASES}:
        parser.error(f"Invalid case: {args.case}. Use --list to see all available cases.")

    device_id = get_device_id()
    if device_id is None:
        return
    reason = unsupported_device_reason(device_id)
    if reason is not None:
        print(f"SKIP: {os.path.basename(__file__)}: {reason}")
        return
    _device = f"npu:{device_id}"
    torch.npu.set_device(_device)
    _max_blocks = torch.npu.get_stream_limit(torch.npu.current_stream())["vector_core_num"]
    torch.manual_seed(0)

    for name, kernel, inputs, scalars, golden_fn in CASES:
        if args.case and name != args.case:
            continue
        print("=" * 60)
        print(f"Test: {name}")
        print("=" * 60)
        run_case(name, kernel, inputs, scalars, golden_fn)
        print()

    if args.case is None:
        print("=" * 60)
        print("All element-wise tests passed!")
        print("=" * 60)


if __name__ == "__main__":
    main()
