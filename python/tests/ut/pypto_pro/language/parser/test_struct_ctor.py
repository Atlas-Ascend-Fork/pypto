# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""UT for scalar ``@pl.struct`` construction, field access and reference rules.

Positive cases are grouped into one combined program per theme; rejection
cases share one looped test so a single failure still identifies the kernel.
"""

from pathlib import Path

from pypto_pro import ir
from pypto_pro._errors import (
    InvalidType,
    InvalidVal,
    NameNotFound,
    NotSupported,
    OutOfRange,
)
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from test_common import assert_ir_matches_dump

_GOLDEN_DIR = Path(__file__).with_name("test_struct_ctor_ir")


def _parse_program(kernel):
    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    return program


def _parse(kernel):
    return _parse_program(kernel).get_function(kernel.__name__)


def _combine(kernels):
    funcs = [_parse_program(kernel).get_function(kernel.__name__) for kernel in kernels]
    return ir.Program(funcs, "main", ir.Span.unknown())


def _expect_group_errors(cases):
    for kernel, error_type, expected in cases:
        with pytest.raises(error_type) as exc_info:
            _parse(kernel)
        span = exc_info.value.span
        assert span is not None and span["line"] > 0, kernel.__name__
        if expected is not None:
            assert expected in str(exc_info.value), (kernel.__name__, str(exc_info.value))


@pl.struct
class CtorRecBasic:
    tag: pl.DT_INT64
    ratio: pl.DT_FP32


@pl.struct
class CtorRecU32:
    size: pl.DT_UINT32


@pl.struct
class CtorRecAgg:
    tag: pl.DT_INT64
    flags: pl.Array[8, pl.DT_UINT32]


@pl.jit(auto_mutex=False)
def kernel_full(_jit_entry: pl.DT_INT64):
    rec = CtorRecBasic(tag=1, ratio=2.0)
    first = rec.tag
    rec.ratio = 3.0
    second = rec.ratio
    _test_result = first + second


@pl.jit(auto_mutex=False)
def kernel_empty_alias(_jit_entry: pl.DT_INT64):
    rec = CtorRecBasic()
    rec.tag = 7
    alias = rec
    alias.tag = 9
    _test_result = rec.tag


@pl.jit(auto_mutex=False)
def kernel_declaration_order(_jit_entry: pl.DT_INT64):
    base = CtorRecBasic(tag=5, ratio=1.0)
    nxt = CtorRecBasic(ratio=base.ratio, tag=base.tag)
    _test_result = nxt.tag


@pl.jit(auto_mutex=False)
def kernel_branch_unknown(_jit_entry: pl.DT_INT64):
    rec = CtorRecBasic()
    if _jit_entry > 0:
        rec.tag = 1
    _test_result = rec.tag


@pl.jit(auto_mutex=False)
def kernel_loop_mutation(_jit_entry: pl.DT_INT64):
    rec = CtorRecBasic()
    for i in pl.range(0, 2):
        rec.tag = i
    _test_result = rec.tag


@pl.jit(auto_mutex=False)
def kernel_literal_dtype(_jit_entry: pl.DT_INT64):
    rec = CtorRecU32(size=1)
    _test_result = rec.size


@pl.jit(auto_mutex=False)
def kernel_branch_local(_jit_entry: pl.DT_INT64):
    if _jit_entry > 0:
        rec = CtorRecBasic(tag=1, ratio=2.0)
        alias = rec
        _test_result = alias.tag


@pl.jit(auto_mutex=False)
def kernel_aggregate_empty(_jit_entry: pl.DT_INT64):
    rec = CtorRecAgg()
    rec.tag = 1
    _test_result = rec.tag


def test_construction_group():
    """Constructor forms, field mutation and branch/loop scoping in one dump."""
    assert_ir_matches_dump(
        _combine([
            kernel_full,
            kernel_empty_alias,
            kernel_declaration_order,
            kernel_branch_unknown,
            kernel_loop_mutation,
            kernel_literal_dtype,
            kernel_branch_local,
            kernel_aggregate_empty,
        ]),
        _GOLDEN_DIR / "construction.pypto",
    )


_EXPANSION_FIELDS = {"tag": 1, "ratio": 2.0}


def test_constructor_rejections():
    """All invalid constructor/field/reference forms, one looped rejection test."""

    @pl.jit(auto_mutex=False)
    def partial(_jit_entry: pl.DT_INT64):
        _rec = CtorRecBasic(tag=1)

    @pl.jit(auto_mutex=False)
    def positional(_jit_entry: pl.DT_INT64):
        _rec = CtorRecBasic(1, 2.0)

    @pl.jit(auto_mutex=False)
    def expansion(_jit_entry: pl.DT_INT64):
        _rec = CtorRecBasic(**_EXPANSION_FIELDS)

    @pl.jit(auto_mutex=False)
    def unknown_ctor_field(_jit_entry: pl.DT_INT64):
        _rec = CtorRecBasic(tag=1, ratio=2.0, extra=3)

    @pl.jit(auto_mutex=False)
    def nonliteral_dtype(_jit_entry: pl.DT_INT64):
        _rec = CtorRecU32(size=_jit_entry)

    @pl.jit(auto_mutex=False)
    def literal_out_of_range(_jit_entry: pl.DT_INT64):
        _rec = CtorRecU32(size=1 << 40)

    @pl.jit(auto_mutex=False)
    def unknown_field_read(_jit_entry: pl.DT_INT64):
        rec = CtorRecBasic(tag=1, ratio=1.0)
        _test_result = rec.missing

    @pl.jit(auto_mutex=False)
    def unknown_field_write(_jit_entry: pl.DT_INT64):
        rec = CtorRecBasic(tag=1, ratio=1.0)
        rec.missing = 1

    @pl.jit(auto_mutex=False)
    def fresh_reference_if_merge(_jit_entry: pl.DT_INT64):
        rec = CtorRecBasic(tag=1, ratio=1.0)
        if _jit_entry > 0:
            rec = CtorRecBasic(tag=2, ratio=2.0)
        _test_result = rec.tag

    @pl.jit(auto_mutex=False)
    def fresh_reference_loop_carry(_jit_entry: pl.DT_INT64):
        rec = CtorRecBasic(tag=1, ratio=1.0)
        for _i in pl.range(0, 2):
            rec = CtorRecBasic(tag=2, ratio=2.0)
        _test_result = rec.tag

    @pl.jit(auto_mutex=False)
    def branch_local_escape(_jit_entry: pl.DT_INT64):
        if _jit_entry > 0:
            rec = CtorRecBasic(tag=1, ratio=1.0)
        _test_result = rec.tag

    @pl.jit(auto_mutex=False)
    def single_pass_loop(_jit_entry: pl.DT_INT64):
        # The loop runs once, so its storage outlives it.
        while True:
            rec = CtorRecBasic(tag=1, ratio=1.0)
            break
        _test_result = rec.tag

    _expect_group_errors([
        (partial, InvalidVal, "missing: ratio"),
        (positional, NotSupported, "keyword arguments only"),
        (expansion, NotSupported, "**kwargs"),
        (unknown_ctor_field, InvalidVal, "has no field 'extra'"),
        (nonliteral_dtype, InvalidType, "pl.astype"),
        (literal_out_of_range, OutOfRange, None),
        (unknown_field_read, InvalidVal, "available fields: tag, ratio"),
        (unknown_field_write, InvalidVal, "has no field 'missing'"),
        (fresh_reference_loop_carry, NotSupported, "escapes its iteration"),
        (branch_local_escape, NameNotFound, None),
    ])
    # A reference merged over two storage objects, or kept after a loop that runs
    # once, is valid: the storage is declared before the branch or the loop.
    for kernel in (fresh_reference_if_merge, single_pass_loop):
        _parse_program(kernel)
