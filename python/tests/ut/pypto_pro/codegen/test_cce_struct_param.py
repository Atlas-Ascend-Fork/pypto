# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CCE code-generation test for a GM struct kernel parameter."""

from __future__ import annotations

from pathlib import Path

import pypto_pro.language as pl
from test_common import assert_kernel_matches_dump

_SRC_GOLDEN_DIR = Path(__file__).parent / "test_cce_struct_param_src"


@pl.struct
class CceParamFoo:
    a: pl.DT_UINT32
    b: pl.DT_UINT64


@pl.jit(auto_mutex=False)
def cce_struct_param_kernel(state: CceParamFoo):
    with pl.section_cube():
        state.b = pl.astype(state.a, pl.DT_UINT64)
        state.a = 1


def test_struct_param_codegen():
    assert_kernel_matches_dump(cce_struct_param_kernel, _SRC_GOLDEN_DIR / "cube.pypto.cce")
