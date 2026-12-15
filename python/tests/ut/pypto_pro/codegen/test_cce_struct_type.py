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
"""CCE code-generation tests for declared @pl.struct local storage."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
import pytest
from test_common import capture_codegen_targets

_SRC_GOLDEN_DIR = Path(__file__).parent / "test_cce_struct_type_src"


def _compile_to_cce(kernel) -> str:
    from pypto_pro.runtime.jit import _assemble_cv_source

    cube, vector = capture_codegen_targets(kernel.to_kernel_def(), NpuArch.DAV_3510, "")
    return _assemble_cv_source(cube, vector).content


@pl.struct
class CceRec:
    tag: pl.DT_INT64
    ratio: pl.DT_FP32


@pl.struct
class CceRecPair:
    x: pl.DT_INT64
    y: pl.DT_INT64


@pl.jit(auto_mutex=False)
def cce_struct_type_kernel(
    out: pl.Tensor[[2], pl.DT_FP32], ints: pl.Tensor[[2], pl.DT_INT64], select: pl.DT_INT64
):
    with pl.section_vector():
        rec = CceRec()
        rec.tag = 7
        rec.ratio = 2.0
        snapshot = rec.ratio
        rec.ratio = 1.5
        alias = rec
        alias.tag = 9
        pair = CceRecPair(x=2, y=1)
        second = CceRecPair(x=3, y=4)
        if select > 0:
            pair.x = 5
        for i in pl.range(0, 2):
            pair.x = pair.x + i
        out[0] = snapshot
        out[1] = rec.ratio
        ints[0] = pair.x
        ints[1] = second.y


def test_struct_type_codegen_group():
    """Layout/access, snapshot ordering, control-flow merge and two allocations."""
    cpp = _compile_to_cce(cce_struct_type_kernel)
    golden = _SRC_GOLDEN_DIR / "cce_struct_type.pypto.cce"
    if os.environ.get("PYPTO_RENDER_IR"):
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(cpp.rstrip("\n") + "\n", encoding="utf-8")
    else:
        assert cpp.rstrip("\n") == golden.read_text(encoding="utf-8").rstrip("\n")
    # One definition per struct type, one storage slot per allocation.
    assert cpp.count("CceRecPair _struct_") == 2


@dataclass
class LegacyCtx:
    tag: int


def test_legacy_struct_name_collision_fails():
    """A tiling struct (legacy TupleType) and a call-form struct cannot share a name."""

    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Tensor[[1], pl.DT_INT64], tiling: LegacyCtx):
        with pl.section_vector():
            record = pl.struct("LegacyCtx", ratio=1.0)
            record.ratio = 2.0
            out[0] = tiling.tag

    with pytest.raises(Exception, match="collides with a legacy generated struct"):
        _compile_to_cce(kernel)
