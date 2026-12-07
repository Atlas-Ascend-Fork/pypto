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
import re

import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
import pytest
from test_common import capture_codegen_targets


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
def cce_struct_basic_kernel(out: pl.Tensor[[2], pl.DT_FP32]):
    with pl.section_vector():
        rec = CceRec()
        rec.tag = 7
        rec.ratio = 2.0
        snapshot = rec.ratio
        rec.ratio = 1.5
        alias = rec
        alias.tag = 9
        out[0] = snapshot
        out[1] = rec.ratio


@pl.jit(auto_mutex=False)
def cce_struct_full_kernel(out: pl.Tensor[[2], pl.DT_INT64]):
    with pl.section_vector():
        rec = CceRecPair(x=2, y=1)
        out[0] = rec.x
        out[1] = rec.y


@pl.jit(auto_mutex=False)
def cce_struct_control_flow_kernel(out: pl.Tensor[[2], pl.DT_INT64], select: pl.DT_INT64):
    with pl.section_vector():
        rec = CceRecPair(x=0, y=0)
        if select > 0:
            rec.x = 5
        for i in pl.range(0, 2):
            rec.x = rec.x + i
        out[0] = rec.x
        out[1] = rec.y


@pl.jit(auto_mutex=False)
def cce_struct_two_alloc_kernel(out: pl.Tensor[[2], pl.DT_INT64]):
    with pl.section_vector():
        first = CceRecPair(x=1, y=2)
        second = CceRecPair(x=3, y=4)
        out[0] = first.x
        out[1] = second.y


def test_struct_definition_and_symbolic_access():
    cpp = _compile_to_cce(cce_struct_basic_kernel)
    assert cpp.count("struct CceRec {") == 1
    assert "int64_t tag;" in cpp
    assert "float ratio;" in cpp
    assert "CceRec _struct_0_0_storage;" in cpp
    assert "CceRec *_struct_0_0 = &_struct_0_0_storage;" in cpp
    assert "_struct_0_0->tag = 7;" in cpp
    assert "_struct_0_0->ratio = 2.0f;" in cpp
    # The alias writes through the same object and declares nothing.
    assert "_struct_0_0->tag = 9;" in cpp
    assert not re.search(r"CceRec\s+alias", cpp)


def test_struct_load_materializes_snapshot_before_later_store():
    cpp = _compile_to_cce(cce_struct_basic_kernel)
    load_match = re.search(r"auto __pypto_load_\d+ = _struct_0_0->ratio;", cpp)
    assert load_match is not None
    assert load_match.start() < cpp.index("_struct_0_0->ratio = 1.5f;")
    assert "auto snapshot_0 = __pypto_load_" in cpp


def test_full_constructor_stores_in_declaration_order():
    cpp = _compile_to_cce(cce_struct_full_kernel)
    assert "CceRecPair _struct_0_0_storage;" in cpp
    assert cpp.index("_struct_0_0->x = 2;") < cpp.index("_struct_0_0->y = 1;")
    assert "= _struct_0_0->x" in cpp
    assert "= _struct_0_0->y" in cpp


def test_mutation_inside_branch_and_loop():
    cpp = _compile_to_cce(cce_struct_control_flow_kernel)
    assert cpp.count("struct CceRecPair {") == 1
    assert "_struct_0_0->x = 5;" in cpp
    assert "for (" in cpp
    # The loop re-reads at its own program point instead of hoisting a stale value.
    assert re.search(r"auto __pypto_load_\d+ = _struct_0_0->x;", cpp)


def test_two_allocations_share_one_definition():
    cpp = _compile_to_cce(cce_struct_two_alloc_kernel)
    assert cpp.count("struct CceRecPair {") == 1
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


def test_struct_codegen_lightweight_size():
    """One definition and one object per allocation: no per-field helper blow-up."""
    cpp = _compile_to_cce(cce_struct_full_kernel)
    assert cpp.count("struct CceRecPair {") == 1
    assert cpp.count("CceRecPair _struct_") == 1
    assert cpp.count("ptr.") == 0
