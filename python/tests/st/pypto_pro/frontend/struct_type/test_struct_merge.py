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

"""Device ST for normalized logical reference merges (if, loop, helper returns)."""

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
class StMergeRec:
    tag: pl.DT_INT64


def st_pick(arr, sel):
    if sel > 0:
        return arr[1]
    return arr[0]


@pl.jit()
def st_if_merge_kernel(out: pl.Tensor[[3], pl.DT_INT64], sel: pl.DT_INT64):
    with pl.section_vector():
        arr = pl.array(4, type=StMergeRec)
        arr[0].tag = 10
        arr[1].tag = 20
        ref = arr[0]
        snapshot = ref.tag
        if sel > 0:
            ref = arr[1]
        ref.tag = 99
        out[0] = arr[0].tag
        out[1] = arr[1].tag
        out[2] = snapshot


@pl.jit()
def st_loop_merge_kernel(out: pl.Tensor[[3], pl.DT_INT64]):
    with pl.section_vector():
        arr = pl.array(4, type=StMergeRec)
        arr[0].tag = 0
        arr[1].tag = 0
        ref = arr[0]
        for i in pl.range(0, 2):
            ref.tag = ref.tag + 1
            ref = arr[i]
        ref.tag = 9
        out[0] = arr[0].tag
        out[1] = arr[1].tag
        out[2] = ref.tag


@pl.jit()
def st_break_merge_kernel(out: pl.Tensor[[2], pl.DT_INT64]):
    with pl.section_vector():
        arr = pl.array(4, type=StMergeRec)
        arr[0].tag = 0
        ref = arr[0]
        for i in pl.range(0, 4):
            ref.tag = ref.tag + 1
            if i == 2:
                break
            ref = arr[i]
        ref.tag = 9
        out[0] = arr[0].tag
        out[1] = arr[1].tag


@pl.jit()
def st_helper_merge_kernel(out: pl.Tensor[[4], pl.DT_INT64], sel: pl.DT_INT64):
    with pl.section_vector():
        arr = pl.array(4, type=StMergeRec)
        arr[0].tag = 1
        arr[1].tag = 2
        ref = st_pick(arr, sel)
        picked = ref.tag
        ref.tag = 5
        out[0] = arr[0].tag
        out[1] = arr[1].tag
        out[2] = picked
        out[3] = ref.tag


@pytest.mark.soc("950", "960")
def test_if_merge_on_device():
    _require_npu()
    for sel, expected in ((1, [10, 99, 10]), (0, [99, 20, 10])):
        out = torch.zeros(3, device=ST_DEVICE, dtype=torch.int64)
        st_if_merge_kernel(out, sel)
        torch.npu.synchronize()
        want = torch.tensor(expected, device=ST_DEVICE, dtype=torch.int64)
        assert torch.equal(out, want), f"sel={sel}: got {out.tolist()}, expected {expected}"


@pytest.mark.soc("950", "960")
def test_loop_merge_on_device():
    _require_npu()
    out = torch.zeros(3, device=ST_DEVICE, dtype=torch.int64)
    st_loop_merge_kernel(out)
    torch.npu.synchronize()
    expected = torch.tensor([2, 9, 9], device=ST_DEVICE, dtype=torch.int64)
    assert torch.equal(out, expected), f"got {out.tolist()}, expected {expected.tolist()}"


@pytest.mark.soc("950", "960")
def test_break_merge_on_device():
    _require_npu()
    out = torch.zeros(2, device=ST_DEVICE, dtype=torch.int64)
    st_break_merge_kernel(out)
    torch.npu.synchronize()
    expected = torch.tensor([2, 9], device=ST_DEVICE, dtype=torch.int64)
    assert torch.equal(out, expected), f"got {out.tolist()}, expected {expected.tolist()}"


@pytest.mark.soc("950", "960")
def test_helper_merge_on_device():
    _require_npu()
    # st_pick returns by value: the selected element is copied, writes through the
    # result do not touch arr, and the copy keeps the selected value.
    for sel, expected in ((1, [1, 2, 2, 5]), (0, [1, 2, 1, 5])):
        out = torch.zeros(4, device=ST_DEVICE, dtype=torch.int64)
        st_helper_merge_kernel(out, sel)
        torch.npu.synchronize()
        want = torch.tensor(expected, device=ST_DEVICE, dtype=torch.int64)
        assert torch.equal(out, want), f"sel={sel}: got {out.tolist()}, expected {expected}"
