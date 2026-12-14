#!/usr/bin/env python3
# coding=utf-8
# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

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
_A_DTYPE = {"e4m3": pl.DT_FP8E4M3FN, "fp16": pl.DT_FP16, "bf16": pl.DT_BF16}

# Keep the case count small: one multi-K (K=128, two 64-scale groups) per A dtype
# plus one K=64 (single group) sanity. These guard the multi-scale-group path.
# Only the single-group (K=64) hf4 x hf4 sanity stays here; the multi-group and
# the other A dtypes are covered by test_matmul_9201_new_dtypes.py.
_CASES = [
    ("hf4", 64, 64, 64),
]


@pytest.fixture(scope="module")
def _hf4_dev():
    try:
        torch.npu.set_device(ST_DEVICE)
    except RuntimeError as exc:
        pytest.skip(f"NPU unavailable: {exc}")
    if "Ascend960" not in torch.npu.get_device_name():
        pytest.skip("requires 9201 (Ascend960)")
    return ST_DEVICE


def _make_std(a_kind, m, k, n):
    a_dt = _A_DTYPE[a_kind]
    a_skc = k // 32
    bskc = (k // 64) * 4
    a_slot = (m * k * (1 if a_kind == "e4m3" else 2)) >> 4
    b_slot = (k * n // 2) >> 4

    @pl.jit(auto_mutex=True, name=f"st_hf4_{a_kind}_{m}_{k}_{n}")
    def kernel(a: pl.Tensor[[m, k], a_dt], b: pl.Tensor[[k, n], pl.DT_HF4],
               scale_a: pl.Tensor[[m, k // 64, 2], pl.DT_FP8E8M0],
               scale_b: pl.Tensor[[k // 64, n], pl.DT_HF4_SCALE, pl.Layout.HIF4_SCALE_DN],
               out: pl.Tensor[[m, n], pl.DT_FP32]):
        a_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[m, k], dtype=a_dt, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x0, mutex_ids=[0])
        b_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[k, n], dtype=pl.DT_HF4, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x30000, mutex_ids=[1])
        sa_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[m, a_skc], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.Mat, layout=pl.ZZ),
            addrs=0x50000, mutex_ids=[2])
        sb_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[bskc, n], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat,
                             layout=pl.NN, fractal=32),
            addrs=0x51000, mutex_ids=[3])
        a_l0a = pl.make_tile_group(
            type=pl.TileType(shape=[m, k], dtype=a_dt, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=0x0, mutex_ids=[4, 5])
        b_l0b = pl.make_tile_group(
            type=pl.TileType(shape=[k, n], dtype=pl.DT_HF4, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
            addrs=0x0, mutex_ids=[6, 7])
        sa_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[m, a_skc], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.ScaleLeft,
                             layout=pl.ZZ),
            addrs=[0x0, a_slot], mutex_ids=[8, 9])
        sb_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[bskc, n], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.ScaleRight, layout=pl.NN),
            addrs=[0x0, b_slot], mutex_ids=[10, 11])
        c_l0c = pl.make_tile_group(
            type=pl.TileType(shape=[m, n], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
                             layout=pl.NZ, fractal=1024),
            addrs=0x0, mutex_ids=[12])
        with pl.section_cube():
            pl.load(a_l1.current(), a, [0, 0])
            pl.load(b_l1.current(), b, [0, 0])
            pl.load(sa_l1.current(), scale_a, [0, 0, 0])
            pl.load(sb_l1.current(), scale_b, [0, 0])
            pl.move(a_l0a.current(), a_l1.current())
            pl.move(b_l0b.current(), b_l1.current(), offset=[0, 0])
            pl.move(sa_l0.current(), sa_l1.current())
            pl.move(sb_l0.current(), sb_l1.current(), offset=[0, 0])
            pl.matmul_mx(c_l0c.current(), a_l0a.current(), b_l0b.current(), sa_l0.current(), sb_l0.current())
            pl.store(out, c_l0c.current(), [0, 0])
    return kernel


def _make_hf4a(m, k, n):
    skc = (k // 64) * 4
    a_slot = (m * k // 2) >> 4
    b_slot = (k * n // 2) >> 4

    @pl.jit(auto_mutex=True, name=f"st_hf4_hf4a_{m}_{k}_{n}")
    def kernel(a: pl.Tensor[[m, k], pl.DT_HF4], b: pl.Tensor[[k, n], pl.DT_HF4],
               scale_a: pl.Tensor[[k // 64, m], pl.DT_HF4_SCALE, pl.Layout.HIF4_SCALE_ND],
               scale_b: pl.Tensor[[k // 64, n], pl.DT_HF4_SCALE, pl.Layout.HIF4_SCALE_DN],
               out: pl.Tensor[[m, n], pl.DT_FP32]):
        a_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[m, k], dtype=pl.DT_HF4, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x0, mutex_ids=[0])
        b_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[k, n], dtype=pl.DT_HF4, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x30000, mutex_ids=[1])
        sa_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[m, skc], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat,
                             layout=pl.ZZ, fractal=32),
            addrs=0x50000, mutex_ids=[2])
        sb_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[skc, n], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat,
                             layout=pl.NN, fractal=32),
            addrs=0x51000, mutex_ids=[3])
        a_l0a = pl.make_tile_group(
            type=pl.TileType(shape=[m, k], dtype=pl.DT_HF4, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=0x0, mutex_ids=[4, 5])
        b_l0b = pl.make_tile_group(
            type=pl.TileType(shape=[k, n], dtype=pl.DT_HF4, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
            addrs=0x0, mutex_ids=[6, 7])
        sa_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[m, skc], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.ScaleLeft, layout=pl.ZZ),
            addrs=[0x0, a_slot], mutex_ids=[8, 9])
        sb_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[skc, n], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.ScaleRight, layout=pl.NN),
            addrs=[0x0, b_slot], mutex_ids=[10, 11])
        c_l0c = pl.make_tile_group(
            type=pl.TileType(shape=[m, n], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
                             layout=pl.NZ, fractal=1024),
            addrs=0x0, mutex_ids=[12])
        with pl.section_cube():
            pl.load(a_l1.current(), a, [0, 0])
            pl.load(b_l1.current(), b, [0, 0])
            pl.load(sa_l1.current(), scale_a, [0, 0])
            pl.load(sb_l1.current(), scale_b, [0, 0])
            pl.move(a_l0a.current(), a_l1.current(), offset=[0, 0])
            pl.move(b_l0b.current(), b_l1.current(), offset=[0, 0])
            pl.move(sa_l0.current(), sa_l1.current(), offset=[0, 0])
            pl.move(sb_l0.current(), sb_l1.current(), offset=[0, 0])
            pl.matmul_mx(c_l0c.current(), a_l0a.current(), b_l0b.current(), sa_l0.current(), sb_l0.current())
            pl.store(out, c_l0c.current(), [0, 0])
    return kernel


def _run(a_kind, m, k, n, device):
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
        _make_hf4a(m, k, n)(a, b, sa, sb, out)
    else:
        if a_kind == "e4m3":
            v = (torch.randn(m, k) * 0.5).to(torch.float8_e4m3fn)
        elif a_kind == "fp16":
            v = torch.randn(m, k).to(torch.float16)
        else:
            v = torch.randn(m, k).to(torch.bfloat16)
        a = v.to(device)
        a_deq = a.cpu().float().numpy()
        sa = torch.full((m, k // 64, 2), 127, dtype=torch.uint8, device=device)
        _make_std(a_kind, m, k, n)(a, b, sa, sb, out)
    torch.npu.synchronize()
    golden = torch.from_numpy(a_deq @ b_deq).to(torch.float32)
    return (out.cpu().float() - golden).abs().max().item()


@pytest.mark.soc("960")
@pytest.mark.parametrize("a_kind,m,k,n", _CASES, ids=[f"{c[0]}_k{c[2]}" for c in _CASES])
def test_matmul_mx_hif4(a_kind, m, k, n, _hf4_dev):
    max_abs = _run(a_kind, m, k, n, _hf4_dev)
    assert max_abs < 1e-2, f"{a_kind} {m}x{k}x{n} max_abs={max_abs}"
