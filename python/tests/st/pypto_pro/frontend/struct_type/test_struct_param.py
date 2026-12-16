# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Device ST for declared @pl.struct kernel parameters passed by GM reference."""

from __future__ import annotations

import os

import pypto_pro.language as pl
import pytest
import torch

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"

pytestmark = pytest.mark.soc("950", "960")


def _require_npu():
    try:
        torch.npu.set_device(ST_DEVICE)
    except RuntimeError as exc:
        pytest.skip(f"NPU unavailable: {exc}")
    name = torch.npu.get_device_name()
    if not any(soc in name for soc in ("Ascend950", "Ascend960")):
        pytest.skip(f"Current device is {name}, not 3510/9201 (Ascend950/Ascend960). Skip.")


@pl.struct
class StParamFoo:
    a: pl.DT_UINT32
    b: pl.DT_UINT64


@pl.jit(auto_mutex=False)
def st_struct_param_kernel(state: StParamFoo):
    with pl.section_cube():
        state.b = pl.astype(state.a, pl.DT_UINT64)
        state.a = 1


def test_struct_param_roundtrip():
    _require_npu()
    size = pl.sizeof(StParamFoo)
    assert size == 16
    stream = torch.npu.current_stream()
    state = StParamFoo(a=37, b=0)
    buf = pl.to_torch(state, device=ST_DEVICE)
    assert buf.dtype == torch.uint8 and buf.numel() == size
    st_struct_param_kernel[stream, 1](buf)
    stream.synchronize()
    result = pl.from_torch(StParamFoo, buf)
    assert (result.a, result.b) == (1, 37)


def test_struct_param_oversized_view_preserves_sentinels():
    _require_npu()
    size = pl.sizeof(StParamFoo)
    backing = torch.full((size + 32,), 0xAA, dtype=torch.uint8, device=ST_DEVICE)
    view = backing[16:16 + size]
    state = StParamFoo(a=11, b=0)
    view.copy_(pl.to_torch(state, device=ST_DEVICE))
    stream = torch.npu.current_stream()
    st_struct_param_kernel[stream, 1](view)
    stream.synchronize()
    result = pl.from_torch(StParamFoo, view)
    assert (result.a, result.b) == (1, 11)
    assert bool((backing[:16] == 0xAA).all())
    assert bool((backing[16 + size:] == 0xAA).all())
