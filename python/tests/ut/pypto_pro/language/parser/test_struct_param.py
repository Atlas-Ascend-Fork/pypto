# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""UT for declared @pl.struct kernel-entry parameters passed by GM reference."""

from pathlib import Path

from pypto_pro import ir
from pypto_pro._errors import InvalidType
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from test_common import assert_ir_matches_dump

_GOLDEN_DIR = Path(__file__).with_name("test_struct_param_ir")


@pl.struct
class ParamChild:
    x: pl.DT_INT64
    y: pl.DT_UINT32


@pl.struct
class ParamFoo:
    a: pl.DT_UINT32
    b: pl.DT_UINT64
    child: ParamChild


@pl.jit(auto_mutex=False)
def struct_param_kernel(state: ParamFoo):
    with pl.section_cube():
        state.b = pl.astype(state.a, pl.DT_UINT64)
        state.a = 1


class ParamDerived(ParamFoo):
    pass


@pl.jit(auto_mutex=False)
def derived_struct_param_kernel(state: ParamDerived):
    _x = state


def _parse_program(kernel, target=ir.SectionKind.Cube):
    return parse_target_program(kernel, target).program


def _parse(kernel, target=ir.SectionKind.Cube):
    return _parse_program(kernel, target).get_function(kernel.__name__)


def test_struct_param_ir_lowering():
    assert_ir_matches_dump(_parse_program(struct_param_kernel), _GOLDEN_DIR / "param.pypto")


def test_inherited_struct_param_rejected():
    with pytest.raises(InvalidType, match="explicitly declared with @pl.struct"):
        _parse(derived_struct_param_kernel)
