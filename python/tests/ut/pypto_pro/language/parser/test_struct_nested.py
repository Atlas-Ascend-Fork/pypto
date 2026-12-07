# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""UT for nested struct fields, array fields and multidimensional aggregate arrays."""

from pathlib import Path

from pypto_pro import ir
from pypto_pro._errors import InvalidVal, NotSupported
import pypto_pro.language as pl
import pytest
from test_common import assert_ir_matches_dump

_GOLDEN_DIR = Path(__file__).with_name("test_struct_nested_ir")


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
class NestedChild:
    x: pl.DT_INT64
    y: pl.DT_INT64


@pl.struct
class NestedOuter:
    child: NestedChild
    flags: pl.Array[(2, 3), pl.DT_UINT32]
    children: pl.Array[2, NestedChild]


@pl.struct
class NestedPtr:
    value: pl.DT_INT64
    ptr: pl.Ptr[pl.DT_UINT32]


@pl.struct
class NestedOtherChild:
    x: pl.DT_INT64
    y: pl.DT_INT64


@pl.jit(auto_mutex=False)
def kernel_nested_full(_jit_entry: pl.DT_INT64):
    outer = NestedOuter(
        child=NestedChild(x=1, y=2),
        flags=[[1, 2, 3], [4, 5, 6]],
        children=[NestedChild(x=3, y=4), NestedChild(x=5, y=6)],
    )
    first = outer.child.x
    outer.flags[1][2] = 9
    outer.children[1].y = 7
    alias = outer.child
    alias.x = 8
    _test_result = first + outer.children[1].y


@pl.jit(auto_mutex=False)
def kernel_nested_empty(_jit_entry: pl.DT_INT64):
    outer = NestedOuter()
    outer.child.x = 1
    outer.flags[0][0] = 2
    outer.children[1].y = 3
    _test_result = outer.child.x


@pl.jit(auto_mutex=False)
def kernel_multidim_struct_array(_jit_entry: pl.DT_INT64):
    matrix = pl.array((2, 3), type=NestedChild)
    matrix[1][2].x = 5
    ref = matrix[1][2]
    ref.y = 6
    _test_result = matrix[1][2].y


def test_nested_full_initialization():
    assert_ir_matches_dump(_parse_program(kernel_nested_full), _GOLDEN_DIR / "nested_init.pypto")


def test_nested_empty_then_field_writes():
    assert_ir_matches_dump(_parse_program(kernel_nested_empty), _GOLDEN_DIR / "nested_empty.pypto")


def test_multidimensional_struct_array():
    assert_ir_matches_dump(_parse_program(kernel_multidim_struct_array), _GOLDEN_DIR / "multidim_array.pypto")


def test_err_pointer_field_construction():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        _outer = NestedPtr(value=1)

    error = _expect_parse_error(kernel, NotSupported)
    assert "pointer field" in str(error)


def test_err_non_literal_nested_struct_initializer():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        child = NestedChild(x=1, y=2)
        _outer = NestedOuter(
            child=child,
            flags=[[1, 2, 3], [4, 5, 6]],
            children=[NestedChild(x=3, y=4), NestedChild(x=5, y=6)],
        )

    error = _expect_parse_error(kernel, NotSupported)
    assert "must be initialized with a" in str(error)


def test_err_non_literal_array_initializer():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        child = NestedChild(x=1, y=2)
        flags = pl.array(6, type=pl.DT_UINT32)
        _outer = NestedOuter(
            child=child,
            flags=flags,
            children=[NestedChild(x=3, y=4), NestedChild(x=5, y=6)],
        )

    _expect_parse_error(kernel, NotSupported)


def test_err_array_rank_mismatch():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        _outer = NestedOuter(
            child=NestedChild(x=1, y=2),
            flags=[[1, 2, 3]],
            children=[NestedChild(x=3, y=4), NestedChild(x=5, y=6)],
        )

    _expect_parse_error(kernel, InvalidVal)


def test_err_array_length_mismatch():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        _outer = NestedOuter(
            child=NestedChild(x=1, y=2),
            flags=[[1, 2, 3], [4, 5, 6, 7]],
            children=[NestedChild(x=3, y=4), NestedChild(x=5, y=6)],
        )

    _expect_parse_error(kernel, InvalidVal)


def test_aggregate_field_assignment_copies_contents():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        left = NestedOuter(
            child=NestedChild(x=1, y=2),
            flags=[[1, 2, 3], [4, 5, 6]],
            children=[NestedChild(x=3, y=4), NestedChild(x=5, y=6)],
        )
        right = NestedOuter(
            child=NestedChild(x=7, y=8),
            flags=[[7, 8, 9], [10, 11, 12]],
            children=[NestedChild(x=7, y=8), NestedChild(x=9, y=10)],
        )
        left.child = right.child
        left.flags = right.flags
        _test_result = left.child.x

    func = _parse(kernel)
    text = str(func)
    assert text.count("ptr.copy") == 2


def test_err_nested_struct_type_mismatch():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        _outer = NestedOuter(
            child=NestedOtherChild(x=1, y=2),
            flags=[[1, 2, 3], [4, 5, 6]],
            children=[NestedChild(x=3, y=4), NestedChild(x=5, y=6)],
        )

    _expect_parse_error(kernel, NotSupported)


def test_err_multidim_scalar_array():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        _arr = pl.array((2, 3), type=pl.DT_UINT32)

    _expect_parse_error(kernel, NotSupported)
