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

"""ST for int64/uint64 shift amounts at/over the data width (64).

Per API docs, a left shift by >= 64 yields 0, an unsigned right shift by >= 64
yields 0, and a signed right shift by >= 64 yields -1 for negative inputs and 0
otherwise. Regression for the 9201 lowering that used to truncate the
amount with ``& 63`` (wrapping 64 back to a shift by 0).
"""

import os

import numpy as np
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
import pytest
import torch

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"

N = 32
DT = {"int64": (pl.DT_INT64, torch.int64), "uint64": (pl.DT_UINT64, torch.uint64)}
SIGNED_IN = [1, -1, 2, -2, 3, -3, 100, -100, 1 << 40, -(1 << 40)]
UNSIGNED_IN = [1, 0, 2, 3, 100, 1 << 40, 1 << 62, 1 << 63, 7, 255]


def _make_kernel(op, key, shift):
    dt_pl, _ = DT[key]
    name = f"st_shift_{op}_{key}_{shift}"

    @pl.vector_function
    def conv(src_tile, dst_tile):
        preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=dt_pl)
        reg = vf.load_align(src_tile, 0)
        if op == "left":
            out = vf.shift_left(reg, shift, preg)
        else:
            out = vf.shift_right(reg, shift, preg)
        vf.store_align(dst_tile, out, preg)

    @pl.jit(name=name)
    def kernel(a: pl.Tensor[[1, N], dt_pl], out: pl.Tensor[[1, N], dt_pl]):
        tile_type = pl.TileType(shape=[1, N], dtype=dt_pl, target_memory=pl.MemorySpace.Vec)
        in_a = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0]).current()
        t_out = pl.make_tile_group(type=tile_type, addrs=0x1000, mutex_ids=[1]).current()
        with pl.section_vector():
            pl.load(in_a, a, [0, 0])
            conv(in_a, t_out)
            pl.store(out, t_out, [0, 0])

    return kernel


@pytest.mark.soc("950", "960")
@pytest.mark.parametrize(
    "op,key,shift",
    [
        ("left", "int64", 63),
        ("left", "int64", 64),
        ("left", "int64", 65),
        ("right", "int64", 64),
        ("right", "int64", 65),
        ("left", "uint64", 64),
        ("right", "uint64", 64),
    ],
)
def test_vf_shift_int64_boundary(op, key, shift):
    torch.npu.set_device(ST_DEVICE)
    _, torch_dt = DT[key]
    base = SIGNED_IN if key == "int64" else UNSIGNED_IN
    a_cpu = torch.tensor((base * 4)[:N], dtype=torch_dt).reshape(1, N)
    out = torch.empty([1, N], dtype=torch_dt, device=ST_DEVICE)

    _make_kernel(op, key, shift)(a_cpu.to(ST_DEVICE), out)
    torch.npu.synchronize()

    arr = a_cpu.numpy().reshape(-1)
    if shift >= 64:
        # Do not rely on numpy's implementation-defined out-of-range shift.
        if op == "left" or key == "uint64":
            expected = np.zeros(N, dtype=arr.dtype)
        else:
            expected = np.where(arr < 0, -1, 0).astype(arr.dtype)
    else:
        amount = np.array(shift).astype(arr.dtype)
        if op == "left":
            expected = np.left_shift(arr, amount).astype(arr.dtype)
        else:
            expected = np.right_shift(arr, amount).astype(arr.dtype)

    actual = out.cpu().numpy().reshape(-1)
    mismatch = int(np.count_nonzero(actual != expected))
    assert mismatch == 0, (
        f"{op} {key} shift={shift}: {mismatch}/{N} mismatch; "
        f"npu[:4]={actual[:4].tolist()} expect[:4]={expected[:4].tolist()}"
    )
