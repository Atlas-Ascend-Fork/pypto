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
"""CCE code-generation tests for nested structs, array fields and multidimensional arrays."""

from __future__ import annotations

import re

import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
from test_common import capture_codegen_targets


def _compile_to_cce(kernel) -> str:
    from pypto_pro.runtime.jit import _assemble_cv_source

    cube, vector = capture_codegen_targets(kernel.to_kernel_def(), NpuArch.DAV_3510, "")
    return _assemble_cv_source(cube, vector).content


@pl.struct
class CceChildN:
    x: pl.DT_INT64
    y: pl.DT_INT64


@pl.struct
class CceOuterN:
    child: CceChildN
    flags: pl.Array[(2, 3), pl.DT_UINT32]
    children: pl.Array[2, CceChildN]


@pl.jit(auto_mutex=False)
def cce_struct_nested_kernel(out: pl.Tensor[[4], pl.DT_INT64]):
    with pl.section_vector():
        full = CceOuterN(
            child=CceChildN(x=1, y=2),
            flags=[[1, 2, 3], [4, 5, 6]],
            children=[CceChildN(x=3, y=4), CceChildN(x=5, y=6)],
        )
        full.flags[1][2] = 9
        full.children[1].y = 7
        alias = full.child
        alias.x = 8
        out[0] = full.child.x
        out[1] = full.children[1].y
        out[2] = full.flags[1][2]
        out[3] = alias.x


@pl.jit(auto_mutex=False)
def cce_multidim_struct_array_kernel(out: pl.Tensor[[1], pl.DT_INT64]):
    with pl.section_vector():
        matrix = pl.array((2, 3), type=CceChildN)
        matrix[1][2].x = 5
        out[0] = matrix[1][2].x


def test_nested_struct_definitions_and_declarators():
    cpp = _compile_to_cce(cce_struct_nested_kernel)
    assert cpp.index("struct CceChildN {") < cpp.index("struct CceOuterN {")
    assert "CceChildN child;" in cpp
    assert "uint32_t flags[2][3];" in cpp
    assert "CceChildN children[2];" in cpp


def test_nested_access_paths():
    cpp = _compile_to_cce(cce_struct_nested_kernel)
    assert "_struct_0_0->child.x = 1;" in cpp
    assert "_struct_0_0->flags[0][1] = 2;" in cpp
    assert "_struct_0_0->children[1].x = 5;" in cpp
    assert "_struct_0_0->flags[1][2] = 9;" in cpp
    assert "_struct_0_0->children[1].y = 7;" in cpp
    assert "CceOuterN *_struct_0_0 = &_struct_0_0_storage;" in cpp


def test_multidimensional_struct_array_declarator():
    cpp = _compile_to_cce(cce_multidim_struct_array_kernel)
    assert cpp.count("struct CceChildN {") == 1
    assert re.search(r"CceChildN _array_\d+_0_storage\[2\]\[3\];", cpp)
    assert "].x = 5;" in cpp
