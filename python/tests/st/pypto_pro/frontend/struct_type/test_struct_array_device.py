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

"""Device ST for declared ``@pl.struct`` arrays.

Covers dynamic element indices and loops, plus one consolidated case for the
whole feature surface: multidimensional storage, nested struct elements,
whole array-field literals, aggregate copies and alias write-through.
"""

from __future__ import annotations

import os

import pypto_pro.language as pl
import pytest
import torch

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"


def _require_npu():
    try:
        torch.npu.set_device(ST_DEVICE)
    except RuntimeError as exc:
        pytest.skip(f"NPU unavailable: {exc}")
    name = torch.npu.get_device_name()
    if not any(soc in name for soc in ("Ascend950", "Ascend960")):
        pytest.skip(f"Current device is {name}, not 3510/9201 (Ascend950/Ascend960). Skip.")


@pl.struct
class StArrayRec:
    tag: pl.DT_INT64


@pl.struct
class Pair:
    lo: pl.DT_INT64
    hi: pl.DT_INT64


@pl.struct
class Bucket:
    ident: pl.DT_INT64
    pair: Pair
    tags: pl.Array[2, pl.DT_INT64]


@pl.jit()
def dynamic_index_kernel(out: pl.Tensor[[5], pl.DT_INT64], idx: pl.DT_INT64):
    with pl.section_vector():
        arr = pl.array(4, type=StArrayRec)
        arr[0].tag = 1
        arr[1].tag = 11
        ref = arr[idx]
        idx = idx + 1
        ref.tag = 22
        arr[2].tag = 33
        alias = arr[1]
        alias.tag = 44
        out[0] = arr[0].tag
        out[1] = arr[1].tag
        out[2] = arr[2].tag
        out[3] = ref.tag
        out[4] = arr[idx].tag


@pl.jit()
def loop_kernel(out: pl.Tensor[[4], pl.DT_INT64]):
    with pl.section_vector():
        arr = pl.array(4, type=StArrayRec)
        for i in pl.range(0, 4):
            arr[i].tag = 100 + i
        for i in pl.range(0, 4):
            out[i] = arr[i].tag


@pl.jit()
def general_kernel(out: pl.Tensor[[8], pl.DT_INT64], row: pl.DT_INT64, col: pl.DT_INT64):
    with pl.section_vector():
        grid = pl.array((2, 2), type=Bucket)
        for i in pl.range(0, 2):
            for j in pl.range(0, 2):
                b = grid[i][j]
                b.ident = i * 2 + j
                b.pair.lo = i * 10 + j
                b.pair.hi = i * 10 + j + 1
                b.tags = [i, j]
        ref = grid[row][col]
        lo = ref.pair.lo
        ref.pair.lo = ref.pair.hi
        ref.pair.hi = lo
        grid[0][1] = grid[1][0]
        copied = pl.copy(grid[1][1])
        copied.ident = 99
        ref.tags = [7, 8]
        out[0] = grid[0][0].ident
        out[1] = grid[0][1].ident
        out[2] = grid[0][1].pair.lo
        out[3] = grid[0][1].pair.hi
        out[4] = grid[1][0].ident
        out[5] = grid[1][1].ident
        out[6] = copied.ident
        out[7] = ref.tags[1]


@pytest.mark.soc("950", "960")
def test_struct_array_dynamic_index_on_device():
    _require_npu()
    out = torch.zeros(5, device=ST_DEVICE, dtype=torch.int64)
    dynamic_index_kernel(out, 1)
    torch.npu.synchronize()
    # ``ref`` captures idx=1 and aliases that slot, so the later ``alias.tag = 44``
    # write is visible through it even after idx advances to 2.
    expected = torch.tensor([1, 44, 33, 44, 33], device=ST_DEVICE, dtype=torch.int64)
    assert torch.equal(out, expected), f"got {out.tolist()}, expected {expected.tolist()}"


@pytest.mark.soc("950", "960")
def test_struct_array_loop_on_device():
    _require_npu()
    out = torch.zeros(4, device=ST_DEVICE, dtype=torch.int64)
    loop_kernel(out)
    torch.npu.synchronize()
    expected = torch.tensor([100, 101, 102, 103], device=ST_DEVICE, dtype=torch.int64)
    assert torch.equal(out, expected), f"got {out.tolist()}, expected {expected.tolist()}"


@pytest.mark.soc("950", "960")
def test_struct_array_general_on_device():
    _require_npu()
    out = torch.zeros(8, device=ST_DEVICE, dtype=torch.int64)
    general_kernel(out, 1, 0)
    torch.npu.synchronize()
    expected = torch.tensor([0, 2, 11, 10, 2, 3, 99, 8], device=ST_DEVICE, dtype=torch.int64)
    assert torch.equal(out, expected), f"got {out.tolist()}, expected {expected.tolist()}"
