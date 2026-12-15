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
"""CCE code-generation tests for declared struct arrays and ptr.index paths.

One representative kernel pins the whole generated source: array declaration
and slot access, a captured dynamic index, reference/alias writes, two arrays
sharing one struct definition, and a homogeneous pair of nested sub-arrays.
"""

from __future__ import annotations

import os
from pathlib import Path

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
def cce_struct_array_kernel(
    out: pl.Tensor[[5], pl.DT_INT64],
    nested_out: pl.Tensor[[2], pl.DT_INT32],
    idx: pl.DT_INT64,
):
    with pl.section_vector():
        # Declaration, slot access, captured dynamic index and alias write.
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

        # Two arrays of the same struct share one C++ definition.
        first = pl.array(2, type=CceRecArray)
        second = pl.array(3, type=CceRecArray)
        first[0].tag = 1
        second[1].tag = 2
        out[3] = first[0].tag
        out[4] = second[1].tag

        # A homogeneous pair of pointers to sub-arrays has no single C++ element
        # spelling, so it is handled element by element over the address-of form.
        ring = pl.array(2, type=pl.Array[4, pl.DT_INT32])
        ring[0][1] = 3
        ring[1][2] = 5
        x, y = ring[0], ring[1]
        nested_out[0] = x[1]
        nested_out[1] = y[2]


def test_struct_array_codegen_golden():
    """One kernel pins declaration/access, dynamic index, alias, two arrays and nested pairs."""
    cpp = _compile_to_cce(cce_struct_array_kernel)
    golden = _SRC_GOLDEN_DIR / "cce_struct_array.pypto.cce"
    if os.environ.get("PYPTO_RENDER_IR"):
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(cpp.rstrip("\n") + "\n", encoding="utf-8")
    else:
        assert cpp.rstrip("\n") == golden.read_text(encoding="utf-8").rstrip("\n")
