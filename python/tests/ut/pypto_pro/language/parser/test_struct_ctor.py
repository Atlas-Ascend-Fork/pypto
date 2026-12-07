# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""UT for scalar ``@pl.struct`` construction, field access and reference rules."""

from pathlib import Path

from pypto_pro import ir
from pypto_pro._errors import (
    InvalidOperation,
    InvalidType,
    InvalidVal,
    NameNotFound,
    NotSupported,
    OutOfRange,
)
import pypto_pro.language as pl
import pytest
from test_common import assert_ir_matches_dump

_GOLDEN_DIR = Path(__file__).with_name("test_struct_ctor_ir")


def _parse_program(kernel):
    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    return program


def _parse(kernel):
    return _parse_program(kernel).get_function(kernel.__name__)


def _expect_parse_error(kernel, error_type):
    with pytest.raises(error_type) as exc_info:
        _parse(kernel)
    span = exc_info.value.span
    assert span is not None and span["line"] > 0
    return exc_info.value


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


_EXPANSION_FIELDS = {"tag": 1, "ratio": 2.0}


def test_full_constructor_and_mutation():
    assert_ir_matches_dump(_parse_program(kernel_full), _GOLDEN_DIR / "construct_full.pypto")


def test_empty_construction_and_alias():
    assert_ir_matches_dump(_parse_program(kernel_empty_alias), _GOLDEN_DIR / "empty_alias.pypto")


def test_initializer_evaluation_precedes_declaration_order_stores():
    assert_ir_matches_dump(_parse_program(kernel_declaration_order), _GOLDEN_DIR / "declaration_order.pypto")


def test_loop_mutation_leaves_state_unknown():
    assert_ir_matches_dump(_parse_program(kernel_loop_mutation), _GOLDEN_DIR / "loop_mutation.pypto")


def test_literal_adopts_field_dtype():
    assert_ir_matches_dump(_parse_program(kernel_literal_dtype), _GOLDEN_DIR / "literal_dtype.pypto")


def test_local_construction_inside_branch_is_allowed():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        if _jit_entry > 0:
            rec = CtorRecBasic(tag=1, ratio=2.0)
            alias = rec
            _test_result = alias.tag

    func = _parse(kernel)
    text = str(func)
    assert "local.alloc" in text
    assert "ptr.load" in text


def test_err_partial_constructor():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        _rec = CtorRecBasic(tag=1)

    error = _expect_parse_error(kernel, InvalidVal)
    assert "missing: ratio" in str(error)


def test_err_positional_constructor():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        _rec = CtorRecBasic(1, 2.0)

    error = _expect_parse_error(kernel, NotSupported)
    assert "keyword arguments only" in str(error)


def test_err_argument_expansion():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        _rec = CtorRecBasic(**_EXPANSION_FIELDS)

    error = _expect_parse_error(kernel, NotSupported)
    assert "**kwargs" in str(error)


def test_err_unknown_constructor_field():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        _rec = CtorRecBasic(tag=1, ratio=2.0, extra=3)

    error = _expect_parse_error(kernel, InvalidVal)
    assert "has no field 'extra'" in str(error)


def test_empty_construction_with_aggregate_fields():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        rec = CtorRecAgg()
        rec.tag = 1
        _test_result = rec.tag

    func = _parse(kernel)
    assert "local.alloc" in str(func)


def test_err_nonliteral_field_dtype_mismatch():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        _rec = CtorRecU32(size=_jit_entry)

    error = _expect_parse_error(kernel, InvalidType)
    assert "pl.astype" in str(error)


def test_err_literal_out_of_range():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        _rec = CtorRecU32(size=1 << 40)

    _expect_parse_error(kernel, OutOfRange)


def test_err_unknown_field_read():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        rec = CtorRecBasic(tag=1, ratio=1.0)
        _test_result = rec.missing

    error = _expect_parse_error(kernel, InvalidVal)
    assert "available fields: tag, ratio" in str(error)


def test_err_unknown_field_write():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        rec = CtorRecBasic(tag=1, ratio=1.0)
        rec.missing = 1

    error = _expect_parse_error(kernel, InvalidVal)
    assert "has no field 'missing'" in str(error)


def test_err_fresh_reference_if_merge():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        rec = CtorRecBasic(tag=1, ratio=1.0)
        if _jit_entry > 0:
            rec = CtorRecBasic(tag=2, ratio=2.0)
        _test_result = rec.tag

    error = _expect_parse_error(kernel, InvalidOperation)
    assert "same allocation root" in str(error)


def test_err_fresh_reference_loop_carry():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        rec = CtorRecBasic(tag=1, ratio=1.0)
        for _i in pl.range(0, 2):
            rec = CtorRecBasic(tag=2, ratio=2.0)
        _test_result = rec.tag

    error = _expect_parse_error(kernel, InvalidOperation)
    assert "same allocation root" in str(error)


def test_err_branch_local_reference_escape():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        if _jit_entry > 0:
            rec = CtorRecBasic(tag=1, ratio=1.0)
        _test_result = rec.tag

    _expect_parse_error(kernel, NameNotFound)


def test_err_reference_escapes_scope():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        while True:
            rec = CtorRecBasic(tag=1, ratio=1.0)
            break
        _test_result = rec.tag

    error = _expect_parse_error(kernel, NotSupported)
    assert "escapes the scope" in str(error)
