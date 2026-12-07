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
"""CCE code-generation tests for pl.copy and aggregate assignment."""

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
class CceCopyChild:
    x: pl.DT_INT64
    y: pl.DT_INT64


@pl.struct
class CceCopyOuter:
    child: CceCopyChild
    flags: pl.Array[(2, 2), pl.DT_INT64]
    children: pl.Array[2, CceCopyChild]


@pl.jit(auto_mutex=False)
def cce_struct_copy_kernel(out: pl.Tensor[[3], pl.DT_INT64]):
    with pl.section_vector():
        left = CceCopyOuter(
            child=CceCopyChild(x=1, y=2),
            flags=[[1, 2], [3, 4]],
            children=[CceCopyChild(x=5, y=6), CceCopyChild(x=7, y=8)],
        )
        right = pl.copy(left)
        right.flags[0][0] = 9
        left.children[1] = right.children[0]
        left.flags = right.flags
        out[0] = right.child.x
        out[1] = left.children[1].x
        out[2] = left.flags[0][0]


@pl.jit(auto_mutex=False)
def cce_struct_array_copy_kernel(out: pl.Tensor[[1], pl.DT_INT64]):
    with pl.section_vector():
        first = pl.array(2, type=CceCopyChild)
        second = pl.array(2, type=CceCopyChild)
        second[1].x = 3
        first[0] = second[1]
        out[0] = first[0].x


def test_struct_copy_and_field_assignment():
    cpp = _compile_to_cce(cce_struct_copy_kernel)
    assert cpp.count("struct CceCopyChild {") == 1
    assert cpp.count("struct CceCopyOuter {") == 1
    assert re.search(r"CceCopyOuter _copy_\d+_0_storage;", cpp)
    assert re.search(r"\(\*\(_copy_\d+_0\)\) = \(\*\(_struct_\d+_0\)\);", cpp)
    assert re.search(r"_struct_\d+_0->children\[1\] = _copy_\d+_0->children\[0\];", cpp)
    assert "__pypto_copy_i_" in cpp
    assert cpp.count("__pypto_copy_i_") >= 2
    assert "memcpy" not in cpp


def test_struct_array_element_copy():
    cpp = _compile_to_cce(cce_struct_array_copy_kernel)
    assert re.search(r"CceCopyChild _array_\d+_0_storage\[2\];", cpp)
    assert re.search(r"\(\*_array_\d+_0\)\[0\] = \(\*_array_\d+_0\)\[1\];", cpp)
