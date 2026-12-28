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

from pathlib import Path

import pypto_pro.language as pl
from test_common import assert_kernel_matches_dump

_SRC_GOLDEN_DIR = Path(__file__).parent / "test_cce_struct_nested_src"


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
def cce_struct_nested_kernel(out: pl.Tensor[[5], pl.DT_INT64]):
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
        matrix = pl.array((2, 3), type=CceChildN)
        matrix[1][2].x = 5
        out[0] = full.child.x
        out[1] = full.children[1].y
        out[2] = full.flags[1][2]
        out[3] = alias.x
        out[4] = matrix[1][2].x


def test_nested_struct_codegen_group():
    """Nested definitions/declarators, access paths and multidim array declarators."""
    # The whole source is pinned: field order, single struct definition, aggregate
    # initialisation paths, and the multidimensional struct array storage.
    assert_kernel_matches_dump(cce_struct_nested_kernel, _SRC_GOLDEN_DIR / "cce_struct_nested.pypto.cce")
