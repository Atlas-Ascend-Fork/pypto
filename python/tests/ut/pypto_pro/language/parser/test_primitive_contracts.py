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
"""Public scalar aliases and core-side barriers have complete DSL contracts."""

from pypto_pro import ir
from pypto_pro._errors import InvalidShape
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest


@pl.jit(arch="3510", auto_mutex=False)
def cube_barriers(x: pl.Tensor[[1], pl.DT_FP32]):
    with pl.section_cube():
        pl.system.bar_m()
        pl.system.bar_mte1()
        pl.system.bar_fix()


def _vector_barrier(which):
    @pl.jit(arch="3510", auto_mutex=False)
    def kernel(x: pl.Tensor[[1], pl.DT_FP32]):
        with pl.section_vector():
            if which == 0:
                pl.system.bar_m()
            elif which == 1:
                pl.system.bar_mte1()
            else:
                pl.system.bar_fix()
    return kernel


def test_cube_barriers_remain_supported():
    assert parse_target_program(cube_barriers, ir.SectionKind.Cube).matched


@pytest.mark.parametrize("which", [0, 1, 2])
def test_cube_only_barriers_parse_before_target_validation(which):
    parsed = parse_target_program(_vector_barrier(which), ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched
    assert matched and program is not None


def test_init_output_bounds_checked_before_cube_placement():
    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Tensor[[1, 64], pl.DT_FP32]):
        with pl.section_cube():
            pl.init_output(out, offset=1, size=64, value=0)

    with pytest.raises(InvalidShape, match="exceeds tensor element count"):
        parse_target_program(kernel, ir.SectionKind.Cube)
