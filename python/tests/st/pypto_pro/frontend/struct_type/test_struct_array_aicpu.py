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

"""Device ST for struct arrays in AICPU (control-CPU) kernels.

The struct surface lowers to ``local.alloc``/``ptr.*``; target validation keeps
that surface core-independent, so the same storage, literal, alias and
branch-merged reference semantics must hold on the AICPU target.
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
class AicpuSlot:
    tag: pl.DT_INT64
    vals: pl.Array[2, pl.DT_INT64]


@pl.jit(mode="aicpu_kernel")
def general_kernel(out: pl.Tensor[[6], pl.DT_INT64], sel: pl.DT_INT64):
    arr = pl.array(3, type=AicpuSlot)
    for i in pl.range(0, 3):
        arr[i].tag = i
        arr[i].vals = [i * 10, i * 10 + 1]
    best = arr[0]
    for i in pl.range(1, 3):
        if arr[i].tag > best.tag:
            best = arr[i]
    best.vals = [7, 8]
    ref = arr[sel]
    ref.tag = ref.tag + best.vals[1]
    out[0] = best.tag
    out[1] = best.vals[0]
    out[2] = ref.tag
    out[3] = arr[0].vals[1]
    out[4] = arr[2].vals[0]
    out[5] = arr[sel].vals[0]


@pytest.mark.soc("950")
def test_aicpu_struct_array_general():
    _require_npu()
    out = torch.zeros(6, device=ST_DEVICE, dtype=torch.int64)
    general_kernel(out, 1)
    torch.npu.synchronize()
    expected = torch.tensor([2, 7, 9, 1, 7, 10], device=ST_DEVICE, dtype=torch.int64)
    assert torch.equal(out, expected), f"got {out.tolist()}, expected {expected.tolist()}"
