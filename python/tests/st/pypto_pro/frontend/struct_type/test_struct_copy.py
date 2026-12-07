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

"""Device ST for pl.copy, aggregate assignment and array-field copies."""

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
class StCopyChild:
    x: pl.DT_INT64
    y: pl.DT_INT64


@pl.struct
class StCopyOuter:
    child: StCopyChild
    flags: pl.Array[(2, 2), pl.DT_INT64]
    children: pl.Array[2, StCopyChild]


@pl.jit()
def st_struct_copy_kernel(out: pl.Tensor[[8], pl.DT_INT64]):
    with pl.section_vector():
        left = StCopyOuter(
            child=StCopyChild(x=1, y=2),
            flags=[[1, 2], [3, 4]],
            children=[StCopyChild(x=5, y=6), StCopyChild(x=7, y=8)],
        )
        right = pl.copy(left)
        left.child.x = 8
        right.child.x = 9
        left.flags[0][0] = 10
        right.flags[0][1] = 11
        left.children[1] = right.children[0]
        left.flags = right.flags

        alias = right
        alias.child.x = 12

        selfcopy = StCopyOuter(
            child=StCopyChild(x=1, y=2),
            flags=[[1, 2], [3, 4]],
            children=[StCopyChild(x=5, y=6), StCopyChild(x=7, y=8)],
        )
        selfcopy.child = selfcopy.child
        selfcopy.flags = selfcopy.flags

        arr_a = pl.array(2, type=StCopyChild)
        arr_b = pl.array(2, type=StCopyChild)
        arr_b[0].x = 21
        arr_a[1] = arr_b[0]

        out[0] = left.child.x
        out[1] = right.child.x
        out[2] = left.flags[0][0]
        out[3] = right.flags[0][1]
        out[4] = left.children[1].x
        out[5] = selfcopy.flags[0][0]
        out[6] = arr_a[1].x
        out[7] = left.flags[0][1]


@pytest.mark.soc("950", "960")
def test_struct_copy_on_device():
    _require_npu()
    out = torch.zeros(8, device=ST_DEVICE, dtype=torch.int64)
    st_struct_copy_kernel(out)
    torch.npu.synchronize()
    expected = torch.tensor([8, 12, 1, 11, 5, 1, 21, 11], device=ST_DEVICE, dtype=torch.int64)
    assert torch.equal(out, expected), f"got {out.tolist()}, expected {expected.tolist()}"
