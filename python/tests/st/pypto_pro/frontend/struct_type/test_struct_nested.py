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

"""Device ST for nested structs, array fields and multidimensional struct arrays."""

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
class StNestedChild:
    x: pl.DT_INT64
    y: pl.DT_INT64


@pl.struct
class StNestedOuter:
    child: StNestedChild
    flags: pl.Array[(2, 3), pl.DT_INT64]
    children: pl.Array[2, StNestedChild]


@pl.jit()
def st_nested_struct_kernel(out: pl.Tensor[[7], pl.DT_INT64]):
    with pl.section_vector():
        full = StNestedOuter(
            child=StNestedChild(x=1, y=2),
            flags=[[1, 2, 3], [4, 5, 6]],
            children=[StNestedChild(x=3, y=4), StNestedChild(x=5, y=6)],
        )
        full.flags[1][2] = 9
        full.children[1].y = 7
        alias = full.child
        alias.x = 8
        out[0] = full.child.x
        out[1] = full.children[1].y
        out[2] = full.flags[1][2]
        out[3] = alias.x

        empty = StNestedOuter()
        empty.child.x = 10
        empty.flags[0][1] = 11
        empty.children[0].y = 12
        out[4] = empty.child.x
        out[5] = empty.children[0].y

        matrix = pl.array((2, 2), type=StNestedChild)
        matrix[1][1].x = 5
        out[6] = matrix[1][1].x


@pytest.mark.soc("950", "960")
def test_nested_struct_on_device():
    _require_npu()
    out = torch.zeros(7, device=ST_DEVICE, dtype=torch.int64)
    st_nested_struct_kernel(out)
    torch.npu.synchronize()
    expected = torch.tensor([8, 7, 9, 8, 10, 12, 5], device=ST_DEVICE, dtype=torch.int64)
    assert torch.equal(out, expected), f"got {out.tolist()}, expected {expected.tolist()}"
