# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""UT for nested struct fields, array fields and multidimensional aggregate arrays.

Positive cases share one combined dump; rejection cases share one looped test.
"""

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


@pl.jit(auto_mutex=False)
def kernel_aggregate_copy(_jit_entry: pl.DT_INT64):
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


def test_struct_nested_group():
    """Full/empty nested initialization, multidim arrays and aggregate field copies."""
    assert_ir_matches_dump(
        _combine([kernel_nested_full, kernel_nested_empty, kernel_multidim_struct_array, kernel_aggregate_copy]),
        _GOLDEN_DIR / "nested.pypto",
    )


def test_struct_nested_rejections():
    """Pointer fields, non-literal initializers, rank/length/type mismatches."""

    @pl.jit(auto_mutex=False)
    def pointer_field_ctor(_jit_entry: pl.DT_INT64):
        _outer = NestedPtr(value=1)

    @pl.jit(auto_mutex=False)
    def nonliteral_struct_initializer(_jit_entry: pl.DT_INT64):
        child = NestedChild(x=1, y=2)
        _outer = NestedOuter(
            child=child,
            flags=[[1, 2, 3], [4, 5, 6]],
            children=[NestedChild(x=3, y=4), NestedChild(x=5, y=6)],
        )

    @pl.jit(auto_mutex=False)
    def nonliteral_array_initializer(_jit_entry: pl.DT_INT64):
        child = NestedChild(x=1, y=2)
        flags = pl.array(6, type=pl.DT_UINT32)
        _outer = NestedOuter(
            child=child,
            flags=flags,
            children=[NestedChild(x=3, y=4), NestedChild(x=5, y=6)],
        )

    @pl.jit(auto_mutex=False)
    def array_rank_mismatch(_jit_entry: pl.DT_INT64):
        _outer = NestedOuter(
            child=NestedChild(x=1, y=2),
            flags=[[1, 2, 3]],
            children=[NestedChild(x=3, y=4), NestedChild(x=5, y=6)],
        )

    @pl.jit(auto_mutex=False)
    def array_length_mismatch(_jit_entry: pl.DT_INT64):
        _outer = NestedOuter(
            child=NestedChild(x=1, y=2),
            flags=[[1, 2, 3], [4, 5, 6, 7]],
            children=[NestedChild(x=3, y=4), NestedChild(x=5, y=6)],
        )

    @pl.jit(auto_mutex=False)
    def nested_struct_type_mismatch(_jit_entry: pl.DT_INT64):
        _outer = NestedOuter(
            child=NestedOtherChild(x=1, y=2),
            flags=[[1, 2, 3], [4, 5, 6]],
            children=[NestedChild(x=3, y=4), NestedChild(x=5, y=6)],
        )

    @pl.jit(auto_mutex=False)
    def multidim_scalar_array(_jit_entry: pl.DT_INT64):
        _arr = pl.array((2, 3), type=pl.DT_UINT32)

    _expect_group_errors([
        (pointer_field_ctor, NotSupported, "pointer field"),
        (nonliteral_struct_initializer, NotSupported, "must be initialized with a"),
        (nonliteral_array_initializer, NotSupported, None),
        (array_rank_mismatch, InvalidVal, None),
        (array_length_mismatch, InvalidVal, None),
        (nested_struct_type_mismatch, NotSupported, None),
        (multidim_scalar_array, NotSupported, None),
    ])
