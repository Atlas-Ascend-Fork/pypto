#!/usr/bin/env python3
# coding=utf-8
# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------
"""ST for the 9201 new matmul / matmul_mx dtype combos (multi-tile shapes).

Covers the 11 new combos introduced by ``_9201_MATMUL_DTYPE_COMBOS`` /
``_9201_MX_INPUT_COMBOS``:
  - plain matmul:   fp16/bf16 x int8/e4m3                       (4)
  - matmul_mx HF4:  e4m3/fp16/bf16/hf4 x hf4                    (4)
  - matmul_mx e2m1: e4m3/fp16/bf16 x e2m1                       (3)

Redundant cases are trimmed: the pre-smoke stage keeps one representative per
family (basic function); the post-smoke stage runs the remaining combos, a
multi-tile shape, and two large shapes.
"""

import os
import sys

import numpy as np
import pypto_pro.language as pl
import pytest
import torch
import torch_npu  # noqa: F401

sys.path.insert(0, os.path.dirname(__file__))
import _hif4_golden as hif4_golden  # noqa: E402

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"

_A_MM = {"fp16": (pl.DT_FP16, torch.float16), "bf16": (pl.DT_BF16, torch.bfloat16)}
_B_MM = {"int8": pl.DT_INT8, "e4m3": pl.DT_FP8E4M3FN}
_A_MX = {"e4m3": pl.DT_FP8E4M3FN, "fp16": pl.DT_FP16, "bf16": pl.DT_BF16, "hf4": pl.DT_HF4}

# e2m1 codes -> value
_E2M1 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
_GROUP = 32


@pytest.fixture(scope="module")
def _dev():
    try:
        torch.npu.set_device(ST_DEVICE)
    except RuntimeError as exc:
        pytest.skip(f"NPU unavailable: {exc}")
    if "Ascend960" not in torch.npu.get_device_name():
        pytest.skip("requires 9201 (Ascend960)")
    return ST_DEVICE


# --------------------------------------------------------------------------------------
# plain matmul: fp16/bf16 x int8/e4m3  (tile M and K, N whole)
# --------------------------------------------------------------------------------------
def _matmul_kernel(a_kind, b_kind, m, k, n, mt, kt):
    a_dt, _ = _A_MM[a_kind]
    b_dt = _B_MM[b_kind]

    @pl.jit(auto_mutex=True, name=f"st_new_mm_{a_kind}_{b_kind}_{m}_{k}_{n}_{mt}_{kt}")
    def kernel(a: pl.Tensor[[m, k], a_dt], b: pl.Tensor[[k, n], b_dt], out: pl.Tensor[[m, n], pl.DT_FP32]):
        a_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[mt, kt], dtype=a_dt, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x0, mutex_ids=[0, 1])
        b_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[kt, n], dtype=b_dt, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x10000, mutex_ids=[2, 3])
        a_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[mt, kt], dtype=a_dt, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=0x0, mutex_ids=[4, 5])
        b_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[kt, n], dtype=b_dt, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
            addrs=0x0, mutex_ids=[6, 7])
        acc = pl.make_tile_group(
            type=pl.TileType(shape=[mt, n], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ,
                             fractal=1024),
            addrs=0x0, mutex_ids=[8])
        with pl.section_cube():
            ac = acc.current()
            for m0 in pl.range(0, m, mt):
                for k0 in pl.range(0, k, kt):
                    ca = a_l1.next()
                    cb = b_l1.next()
                    al = a_l0.next()
                    br = b_l0.next()
                    pl.load(ca, a, [m0, k0])
                    pl.load(cb, b, [k0, 0])
                    pl.move(al, ca)
                    pl.move(br, cb)
                    if k0 == 0 and k0 != k - kt:
                        pl.matmul(ac, al, br, phase=pl.AccPhase.Partial)
                    elif k0 == 0 and k0 == k - kt:
                        pl.matmul(ac, al, br, phase=pl.AccPhase.Final)
                    elif k0 < k - kt:
                        pl.matmul_acc(ac, ac, al, br, phase=pl.AccPhase.Partial)
                    else:
                        pl.matmul_acc(ac, ac, al, br, phase=pl.AccPhase.Final)
                pl.store(out, ac, [m0, 0], phase=pl.STPhase.Final)
    return kernel


def _matmul_run(a_kind, b_kind, m, k, n, mt, kt, device):
    torch.manual_seed(0)
    a = torch.randn(m, k, device=device).to(_A_MM[a_kind][1])
    if b_kind == "int8":
        b = torch.randint(-8, 8, (k, n), device=device, dtype=torch.int8)
    else:
        b = (torch.randn(k, n, device=device) * 0.5).to(torch.float8_e4m3fn)
    out = torch.zeros(m, n, dtype=torch.float32, device=device)
    _matmul_kernel(a_kind, b_kind, m, k, n, mt, kt)(a, b, out)
    torch.npu.synchronize()
    return (out - (a.float() @ b.float())).abs().max().item()


# --------------------------------------------------------------------------------------
# matmul_mx HF4 family: e4m3/fp16/bf16/hf4 x hf4  (tile M and N, K whole)
# --------------------------------------------------------------------------------------
def _mxhf4_std_kernel(a_kind, m, k, n, mt, nt):
    a_dt = _A_MX[a_kind]
    a_skc = k // 32
    bskc = (k // 64) * 4
    a_slot = (mt * k * (1 if a_kind == "e4m3" else 2)) >> 4
    b_slot = (k * nt // 2) >> 4

    @pl.jit(auto_mutex=True, name=f"st_new_mxhf4s_{a_kind}_{m}_{k}_{n}_{mt}_{nt}")
    def kernel(a: pl.Tensor[[m, k], a_dt], b: pl.Tensor[[k, n], pl.DT_HF4],
               scale_a: pl.Tensor[[m, k // 64, 2], pl.DT_FP8E8M0],
               scale_b: pl.Tensor[[k // 64, n], pl.DT_HF4_SCALE, pl.Layout.HIF4_SCALE_DN],
               out: pl.Tensor[[m, n], pl.DT_FP32]):
        a_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[mt, k], dtype=a_dt, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x0, mutex_ids=[0])
        b_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[k, nt], dtype=pl.DT_HF4, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x30000, mutex_ids=[1])
        sa_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[mt, a_skc], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.Mat,
                             layout=pl.ZZ),
            addrs=0x50000, mutex_ids=[2])
        sb_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[bskc, nt], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat,
                             layout=pl.NN, fractal=32),
            addrs=0x51000, mutex_ids=[3])
        a_l0a = pl.make_tile_group(
            type=pl.TileType(shape=[mt, k], dtype=a_dt, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=0x0, mutex_ids=[4, 5])
        b_l0b = pl.make_tile_group(
            type=pl.TileType(shape=[k, nt], dtype=pl.DT_HF4, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
            addrs=0x0, mutex_ids=[6, 7])
        sa_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[mt, a_skc], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.ScaleLeft,
                             layout=pl.ZZ),
            addrs=[0x0, a_slot], mutex_ids=[8, 9])
        sb_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[bskc, nt], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.ScaleRight,
                             layout=pl.NN),
            addrs=[0x0, b_slot], mutex_ids=[10, 11])
        c = pl.make_tile_group(
            type=pl.TileType(shape=[mt, nt], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ,
                             fractal=1024),
            addrs=0x0, mutex_ids=[12])
        with pl.section_cube():
            for m0 in pl.range(0, m, mt):
                pl.load(a_l1.current(), a, [m0, 0])
                pl.load(sa_l1.current(), scale_a, [m0, 0, 0])
                pl.move(a_l0a.current(), a_l1.current(), offset=[0, 0])
                pl.move(sa_l0.current(), sa_l1.current(), offset=[0, 0])
                for n0 in pl.range(0, n, nt):
                    pl.load(b_l1.current(), b, [0, n0])
                    pl.load(sb_l1.current(), scale_b, [0, n0])
                    pl.move(b_l0b.current(), b_l1.current(), offset=[0, 0])
                    pl.move(sb_l0.current(), sb_l1.current(), offset=[0, 0])
                    pl.matmul_mx(c.current(), a_l0a.current(), b_l0b.current(), sa_l0.current(),
                                 sb_l0.current())
                    pl.store(out, c.current(), [m0, n0])
    return kernel


def _mxhf4_hf4a_kernel(m, k, n, mt, nt):
    skc = (k // 64) * 4
    a_slot = (mt * k // 2) >> 4
    b_slot = (k * nt // 2) >> 4

    @pl.jit(auto_mutex=True, name=f"st_new_mxhf4a_{m}_{k}_{n}_{mt}_{nt}")
    def kernel(a: pl.Tensor[[m, k], pl.DT_HF4], b: pl.Tensor[[k, n], pl.DT_HF4],
               scale_a: pl.Tensor[[k // 64, m], pl.DT_HF4_SCALE, pl.Layout.HIF4_SCALE_ND],
               scale_b: pl.Tensor[[k // 64, n], pl.DT_HF4_SCALE, pl.Layout.HIF4_SCALE_DN],
               out: pl.Tensor[[m, n], pl.DT_FP32]):
        a_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[mt, k], dtype=pl.DT_HF4, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x0, mutex_ids=[0])
        b_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[k, nt], dtype=pl.DT_HF4, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x30000, mutex_ids=[1])
        sa_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[mt, skc], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat,
                             layout=pl.ZZ, fractal=32),
            addrs=0x50000, mutex_ids=[2])
        sb_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[skc, nt], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat,
                             layout=pl.NN, fractal=32),
            addrs=0x51000, mutex_ids=[3])
        a_l0a = pl.make_tile_group(
            type=pl.TileType(shape=[mt, k], dtype=pl.DT_HF4, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=0x0, mutex_ids=[4, 5])
        b_l0b = pl.make_tile_group(
            type=pl.TileType(shape=[k, nt], dtype=pl.DT_HF4, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
            addrs=0x0, mutex_ids=[6, 7])
        sa_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[mt, skc], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.ScaleLeft,
                             layout=pl.ZZ),
            addrs=[0x0, a_slot], mutex_ids=[8, 9])
        sb_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[skc, nt], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.ScaleRight,
                             layout=pl.NN),
            addrs=[0x0, b_slot], mutex_ids=[10, 11])
        c = pl.make_tile_group(
            type=pl.TileType(shape=[mt, nt], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ,
                             fractal=1024),
            addrs=0x0, mutex_ids=[12])
        with pl.section_cube():
            for m0 in pl.range(0, m, mt):
                pl.load(a_l1.current(), a, [m0, 0])
                pl.load(sa_l1.current(), scale_a, [0, m0])
                pl.move(a_l0a.current(), a_l1.current(), offset=[0, 0])
                pl.move(sa_l0.current(), sa_l1.current(), offset=[0, 0])
                for n0 in pl.range(0, n, nt):
                    pl.load(b_l1.current(), b, [0, n0])
                    pl.load(sb_l1.current(), scale_b, [0, n0])
                    pl.move(b_l0b.current(), b_l1.current(), offset=[0, 0])
                    pl.move(sb_l0.current(), sb_l1.current(), offset=[0, 0])
                    pl.matmul_mx(c.current(), a_l0a.current(), b_l0b.current(), sa_l0.current(),
                                 sb_l0.current())
                    pl.store(out, c.current(), [m0, n0])
    return kernel


def _mxhf4_run(a_kind, m, k, n, mt, nt, device):
    torch.manual_seed(0)
    np.random.seed(0)
    b_bf16 = hif4_golden.make_bf16_matrix(k, n, group_axis="col").astype(np.float32)
    b_data, b_scale = hif4_golden.quantize_hif4_b_dn(b_bf16)
    b_deq = hif4_golden.dequantize_hif4(b_bf16.T.copy()).T.astype(np.float32)
    b = torch.from_numpy(np.frombuffer(b_data, np.uint8).reshape(k, n // 2).copy()).to(device)
    sb = torch.from_numpy(np.frombuffer(b_scale, "<i4").copy().reshape(k // 64, n)).to(device)
    out = torch.zeros(m, n, dtype=torch.float32, device=device)
    if a_kind == "hf4":
        a_bf16 = hif4_golden.make_bf16_matrix(m, k, group_axis="row").astype(np.float32)
        data, scale = hif4_golden.quantize_hif4_a_nd(a_bf16)
        a = torch.from_numpy(np.frombuffer(data, np.uint8).reshape(m, k // 2).copy()).to(device)
        sa = torch.from_numpy(np.frombuffer(scale, "<i4").copy().reshape(k // 64, m)).to(device)
        a_deq = hif4_golden.dequantize_hif4(a_bf16).astype(np.float32)
        _mxhf4_hf4a_kernel(m, k, n, mt, nt)(a, b, sa, sb, out)
    else:
        v = {"e4m3": lambda: (torch.randn(m, k) * 0.5).to(torch.float8_e4m3fn),
             "fp16": lambda: torch.randn(m, k).to(torch.float16),
             "bf16": lambda: torch.randn(m, k).to(torch.bfloat16)}[a_kind]()
        a = v.to(device)
        a_deq = a.cpu().float().numpy()
        sa = torch.full((m, k // 64, 2), 127, dtype=torch.uint8, device=device)
        _mxhf4_std_kernel(a_kind, m, k, n, mt, nt)(a, b, sa, sb, out)
    torch.npu.synchronize()
    golden = torch.from_numpy(a_deq @ b_deq).to(torch.float32)
    return (out.cpu().float() - golden).abs().max().item()


# --------------------------------------------------------------------------------------
# matmul_mx e2m1 family: e4m3/fp16/bf16 x e2m1  (tile M and N, K whole)
# --------------------------------------------------------------------------------------
def _pack_fp4(codes):
    codes = np.asarray(codes, dtype=np.uint8)
    return ((codes[..., 0::2] & 0x0F) | ((codes[..., 1::2] & 0x0F) << 4)).astype(np.uint8)


def _pack_mx_scale_axis(e8m0, group_axis):
    scale = np.asarray(e8m0, dtype=np.uint8)
    group_axis %= scale.ndim
    groups = scale.shape[group_axis]
    assert groups % 2 == 0
    split_shape = list(scale.shape)
    split_shape[group_axis:group_axis + 1] = [groups // 2, 2]
    split = scale.reshape(split_shape)
    phase_axis = group_axis + 1
    physical_axes = [ax for ax in range(split.ndim) if ax != phase_axis] + [phase_axis]
    return np.ascontiguousarray(split.transpose(physical_axes))


def _e2m1_kernel(a_kind, m, k, n, mt, nt):
    a_dt = _A_MX[a_kind]
    sc = k // _GROUP

    @pl.jit(auto_mutex=True, name=f"st_new_e2m1_{a_kind}_{m}_{k}_{n}_{mt}_{nt}")
    def kernel(a: pl.Tensor[[m, k], a_dt], b: pl.Tensor[[k, n], pl.DT_FP4E2M1],
               scale_a: pl.Tensor[[m, k // 64, 2], pl.DT_FP8E8M0],
               scale_b: pl.Tensor[[k // 64, n, 2], pl.DT_FP8E8M0],
               out: pl.Tensor[[m, n], pl.DT_FP32]):
        a_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[mt, k], dtype=a_dt, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x0, mutex_ids=[0])
        b_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[k, nt], dtype=pl.DT_FP4E2M1, target_memory=pl.MemorySpace.Mat,
                             layout=pl.NZ),
            addrs=0x30000, mutex_ids=[1])
        sa_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[mt, sc], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.Mat,
                             layout=pl.ZZ),
            addrs=0x50000, mutex_ids=[2])
        sb_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[sc, nt], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.Mat,
                             layout=pl.NN),
            addrs=0x51000, mutex_ids=[3])
        a_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[mt, k], dtype=a_dt, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=0x0, mutex_ids=[4, 5])
        b_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[k, nt], dtype=pl.DT_FP4E2M1, target_memory=pl.MemorySpace.Right,
                             layout=pl.ZN),
            addrs=0x0, mutex_ids=[6, 7])
        a_slot = (mt * k * (1 if a_kind == "e4m3" else 2)) >> 4
        b_slot = (k * nt // 2) >> 4
        sa_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[mt, sc], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.ScaleLeft,
                             layout=pl.ZZ),
            addrs=[0x0, a_slot], mutex_ids=[8, 9])
        sb_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[sc, nt], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.ScaleRight,
                             layout=pl.NN),
            addrs=[0x0, b_slot], mutex_ids=[10, 11])
        c = pl.make_tile_group(
            type=pl.TileType(shape=[mt, nt], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ,
                             fractal=1024),
            addrs=0x0, mutex_ids=[12])
        with pl.section_cube():
            for m0 in pl.range(0, m, mt):
                pl.load(a_l1.current(), a, [m0, 0])
                pl.load(sa_l1.current(), scale_a, [m0, 0, 0])
                pl.move(a_l0.current(), a_l1.current(), offset=[0, 0])
                pl.move(sa_l0.current(), sa_l1.current(), offset=[0, 0])
                for n0 in pl.range(0, n, nt):
                    pl.load(b_l1.current(), b, [0, n0])
                    pl.load(sb_l1.current(), scale_b, [0, n0, 0])
                    pl.move(b_l0.current(), b_l1.current(), offset=[0, 0])
                    pl.move(sb_l0.current(), sb_l1.current(), offset=[0, 0])
                    pl.matmul_mx(c.current(), a_l0.current(), b_l0.current(), sa_l0.current(),
                                 sb_l0.current())
                    pl.store(out, c.current(), [m0, n0])
    return kernel


def _e2m1_run(a_kind, m, k, n, mt, nt, device):
    rng = np.random.default_rng(42)
    if a_kind == "fp16":
        a_t = torch.from_numpy(rng.uniform(-4.0, 4.0, (m, k)).astype(np.float32)).to(torch.float16)
        a = a_t.to(device)
        a_values = a_t.float().numpy()
    elif a_kind == "bf16":
        a_t = torch.from_numpy(rng.uniform(-4.0, 4.0, (m, k)).astype(np.float32)).to(torch.bfloat16)
        a = a_t.to(device)
        a_values = a_t.float().numpy()
    else:  # e4m3, neutral scale
        a_t = torch.from_numpy((rng.uniform(-4.0, 4.0, (m, k)) * 0.5).astype(np.float32)).to(
            torch.float8_e4m3fn)
        a = a_t.to(device)
        a_values = a_t.float().numpy()
    a_e8m0 = np.full((m, k // _GROUP), 127, dtype=np.uint8)
    scale_a = torch.from_numpy(_pack_mx_scale_axis(a_e8m0, 1).reshape(m, k // 64, 2).copy()).to(device)

    b_codes = rng.integers(0, 16, size=(k, n), dtype=np.uint8)
    b_e8m0 = rng.integers(126, 130, size=(k // _GROUP, n), dtype=np.uint8)
    b_sf = np.repeat(np.exp2(b_e8m0.astype(np.int16) - 127).astype(np.float32), _GROUP, axis=0)
    b_values = _E2M1[b_codes] * b_sf
    b = torch.from_numpy(_pack_fp4(b_codes).copy()).to(device)
    scale_b = torch.from_numpy(_pack_mx_scale_axis(b_e8m0, 0).reshape(k // 64, n, 2).copy()).to(device)

    out = torch.zeros(m, n, dtype=torch.float32, device=device)
    _e2m1_kernel(a_kind, m, k, n, mt, nt)(a, b, scale_a, scale_b, out)
    torch.npu.synchronize()
    golden = torch.from_numpy((a_values @ b_values).astype(np.float32)).to(torch.float32)
    return (out.cpu().float() - golden).abs().max().item()


# --------------------------------------------------------------------------------------
# Case matrix (minimal)
#   前冒烟 pre : one representative per family (basic function)
#   后冒烟 post: remaining combos + multi-tile shape + two large shapes
# --------------------------------------------------------------------------------------
# kind, a, b, m, k, n, (tile params)
_MM_PRE = [("fp16", "int8", 128, 128, 64, 64, 64)]
_MM_POST = [
    ("fp16", "int8", 128, 256, 128, 64, 128),
    ("bf16", "int8", 128, 256, 128, 64, 128),
    ("fp16", "e4m3", 128, 256, 128, 64, 128),
    ("bf16", "e4m3", 128, 256, 128, 64, 128),
    # large
    ("fp16", "int8", 512, 512, 256, 64, 128),
]
_MXHF4_PRE = [("e4m3", 64, 128, 64, 64, 64)]
_MXHF4_POST = [
    ("e4m3", 128, 128, 256, 64, 64),
    ("fp16", 128, 128, 256, 64, 64),
    ("bf16", 128, 128, 256, 64, 64),
    ("hf4", 128, 128, 256, 64, 64),
    # large
    ("e4m3", 512, 128, 512, 64, 128),
]
_MXE2M1_PRE = [("e4m3", 64, 128, 64, 64, 64)]
_MXE2M1_POST = [
    ("e4m3", 128, 128, 256, 64, 64),
    ("fp16", 128, 128, 256, 64, 64),
    ("bf16", 128, 128, 256, 64, 64),
]


def _ids(rows):
    # plain matmul rows: (a, b, m, k, n, mt, kt)
    return [f"{c[0]}x{c[1]}_{c[2]}x{c[3]}x{c[4]}" for c in rows]


def _ids_mx(rows):
    # mx rows: (a, m, k, n, mt, nt)
    return [f"{c[0]}_{c[1]}x{c[2]}x{c[3]}_t{c[4]}x{c[5]}" for c in rows]


@pytest.mark.soc("960")
@pytest.mark.parametrize("a,b,m,k,n,mt,kt", _MM_PRE, ids=_ids(_MM_PRE))
def test_matmul_new_dtypes_pre(a, b, m, k, n, mt, kt, _dev):
    max_abs = _matmul_run(a, b, m, k, n, mt, kt, _dev)
    assert max_abs < 2e-2, f"matmul {a}x{b} {m}x{k}x{n} max_abs={max_abs}"


@pytest.mark.soc("960")
@pytest.mark.post_smoke("9201 new mixed matmul: remaining combos + large shape")
@pytest.mark.parametrize("a,b,m,k,n,mt,kt", _MM_POST, ids=_ids(_MM_POST))
def test_matmul_new_dtypes_post(a, b, m, k, n, mt, kt, _dev):
    max_abs = _matmul_run(a, b, m, k, n, mt, kt, _dev)
    assert max_abs < 2e-2, f"matmul {a}x{b} {m}x{k}x{n} max_abs={max_abs}"


@pytest.mark.soc("960")
@pytest.mark.parametrize("a,m,k,n,mt,nt", _MXHF4_PRE, ids=_ids_mx(_MXHF4_PRE))
def test_matmul_mx_hf4_new_pre(a, m, k, n, mt, nt, _dev):
    max_abs = _mxhf4_run(a, m, k, n, mt, nt, _dev)
    assert max_abs < 1e-2, f"mx {a}xhf4 {m}x{k}x{n} max_abs={max_abs}"


@pytest.mark.soc("960")
@pytest.mark.post_smoke("9201 new matmul_mx HF4: remaining combos + large shape")
@pytest.mark.parametrize("a,m,k,n,mt,nt", _MXHF4_POST, ids=_ids_mx(_MXHF4_POST))
def test_matmul_mx_hf4_new_post(a, m, k, n, mt, nt, _dev):
    max_abs = _mxhf4_run(a, m, k, n, mt, nt, _dev)
    assert max_abs < 1e-2, f"mx {a}xhf4 {m}x{k}x{n} max_abs={max_abs}"


@pytest.mark.soc("960")
@pytest.mark.parametrize("a,m,k,n,mt,nt", _MXE2M1_PRE, ids=_ids_mx(_MXE2M1_PRE))
def test_matmul_mx_e2m1_new_pre(a, m, k, n, mt, nt, _dev):
    max_abs = _e2m1_run(a, m, k, n, mt, nt, _dev)
    assert max_abs < 1e-2, f"mx {a}xe2m1 {m}x{k}x{n} max_abs={max_abs}"


@pytest.mark.soc("960")
@pytest.mark.post_smoke("9201 new matmul_mx e2m1: remaining combos")
@pytest.mark.parametrize("a,m,k,n,mt,nt", _MXE2M1_POST, ids=_ids_mx(_MXE2M1_POST))
def test_matmul_mx_e2m1_new_post(a, m, k, n, mt, nt, _dev):
    max_abs = _e2m1_run(a, m, k, n, mt, nt, _dev)
    assert max_abs < 1e-2, f"mx {a}xe2m1 {m}x{k}x{n} max_abs={max_abs}"
