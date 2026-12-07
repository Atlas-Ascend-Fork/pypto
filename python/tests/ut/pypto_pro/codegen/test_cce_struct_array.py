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
"""CCE code-generation tests for declared struct arrays and ptr.index paths."""

from __future__ import annotations

import os
from pathlib import Path
import re

import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
from test_common import capture_codegen_targets

_SRC_GOLDEN_DIR = Path(__file__).parent / "test_cce_struct_array_src"


def _compile_to_cce(kernel) -> str:
    from pypto_pro.runtime.jit import _assemble_cv_source

    cube, vector = capture_codegen_targets(kernel.to_kernel_def(), NpuArch.DAV_3510, "")
    return _assemble_cv_source(cube, vector).content


@pl.struct
class CceRecArray:
    tag: pl.DT_INT64
    ratio: pl.DT_FP32


@pl.jit(auto_mutex=False)
def cce_struct_array_kernel(out: pl.Tensor[[3], pl.DT_INT64], idx: pl.DT_INT64):
    with pl.section_vector():
        arr = pl.array(4, type=CceRecArray)
        arr[1].tag = 7
        ref = arr[idx]
        idx = idx + 1
        ref.tag = 5
        arr[2].ratio = 1.5
        alias = arr[1]
        alias.ratio = 2.5
        out[0] = arr[1].tag
        out[1] = ref.tag
        out[2] = arr[2].tag


@pl.jit(auto_mutex=False)
def cce_struct_two_arrays_kernel(out: pl.Tensor[[2], pl.DT_INT64]):
    with pl.section_vector():
        first = pl.array(2, type=CceRecArray)
        second = pl.array(3, type=CceRecArray)
        first[0].tag = 1
        second[1].tag = 2
        out[0] = first[0].tag
        out[1] = second[1].tag


def test_struct_array_declaration_and_access():
    cpp = _compile_to_cce(cce_struct_array_kernel)
    assert cpp.count("struct CceRecArray {") == 1
    assert re.search(r"CceRecArray _array_\d+_0_storage\[4\];", cpp)
    assert "].tag = 7;" in cpp
    assert "].ratio = 1.5f;" in cpp
    assert not re.search(r"CceRecArray\s+_expr_tmp", cpp)


def test_dynamic_index_is_captured():
    cpp = _compile_to_cce(cce_struct_array_kernel)
    # The reference is formed with idx_0; the later idx_1 must not redirect it.
    assert re.search(r"\(\*_array_\d+_0\)\[idx_0\]\.tag = 5;", cpp)
    assert "auto idx_1" in cpp
    assert "[idx_1].tag = 5" not in cpp


def test_struct_array_read_materializes_value():
    cpp = _compile_to_cce(cce_struct_array_kernel)
    assert re.search(r"auto __pypto_load_\d+ = \(\*_array_\d+_0\)\[1\]\.tag;", cpp)


def test_two_arrays_share_one_definition():
    cpp = _compile_to_cce(cce_struct_two_arrays_kernel)
    assert cpp.count("struct CceRecArray {") == 1
    assert cpp.count("CceRecArray _array_") == 2
    assert re.search(r"CceRecArray _array_\d+_0_storage\[2\];", cpp)
    assert re.search(r"CceRecArray _array_\d+_0_storage\[3\];", cpp)


def test_struct_array_codegen_is_one_array_with_no_slot_copies():
    """The whole source is pinned: one C++ array, no per-slot temporary copies."""
    source = _compile_to_cce(cce_struct_array_kernel)
    golden = _SRC_GOLDEN_DIR / "cce_struct_array.pypto.cce"
    if os.environ.get("PYPTO_RENDER_IR"):
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(source.rstrip("\n") + "\n", encoding="utf-8")
    else:
        assert source.rstrip("\n") == golden.read_text(encoding="utf-8").rstrip("\n")
    assert source.count("CceRecArray _array_") == 1
    assert "CceRecArray _struct_" not in source
    assert "_array_0_0_storage[4];" in source
