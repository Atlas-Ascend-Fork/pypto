# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""UT for declared ``@pl.struct`` arrays and ``ptr.index`` element access.

Positive cases share one combined dump; rejection cases share one looped test.
"""

from pathlib import Path

from pypto_pro import ir
from pypto_pro._errors import InvalidType, InvalidVal, NameNotFound, NotSupported, OutOfRange
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from test_common import assert_ir_matches_dump

_GOLDEN_DIR = Path(__file__).with_name("test_struct_array_ir")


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
class ArrayRec:
    tag: pl.DT_INT64
    ratio: pl.DT_FP32


@pl.struct
class ArrayPtrRec:
    tag: pl.DT_INT64
    ptr: pl.Ptr[pl.DT_UINT32]


@pl.struct
class ArrayNestedPtrRec:
    inner: ArrayPtrRec


@pl.jit(auto_mutex=False)
def kernel_array_access(_jit_entry: pl.DT_INT64):
    arr = pl.array(4, type=ArrayRec)
    arr[1].tag = 7
    ref = arr[1]
    ref.ratio = 1.5
    _test_result = arr[1].tag


@pl.jit(auto_mutex=False)
def kernel_dynamic_capture(idx: pl.DT_INT64):
    arr = pl.array(4, type=ArrayRec)
    ref = arr[idx]
    idx = idx + 1
    ref.tag = 5
    arr[idx].ratio = 2.0
    _test_result = arr[0].tag


@pl.jit(auto_mutex=False)
def kernel_loop_index(_jit_entry: pl.DT_INT64):
    arr = pl.array(4, type=ArrayRec)
    for i in pl.range(0, 4):
        arr[i].tag = i
    _test_result = arr[3].tag


@pl.jit(auto_mutex=False)
def kernel_inline_subscript(_jit_entry: pl.DT_INT64):
    arr = pl.array(2, type=ArrayRec)
    pl.array(2, type=ArrayRec)[0].tag = 1
    arr[0].tag = 2
    _test_result = arr[0].tag


@pl.jit(auto_mutex=False)
def kernel_element_copy(_jit_entry: pl.DT_INT64):
    arr = pl.array(4, type=ArrayRec)
    other = pl.array(4, type=ArrayRec)
    other[1].tag = 1
    arr[0] = other[1]
    _test_result = arr[0].tag


def test_struct_array_group():
    """Access, captured indices, loop indices, inline subscripts and element copies."""
    assert_ir_matches_dump(
        _combine([kernel_array_access, kernel_dynamic_capture, kernel_loop_index, kernel_inline_subscript,
                  kernel_element_copy]),
        _GOLDEN_DIR / "array.pypto",
    )


def test_struct_array_rejections():
    """Out-of-range/non-integer indices, pointer fields and escaped array locals."""

    @pl.jit(auto_mutex=False)
    def constant_oob(_jit_entry: pl.DT_INT64):
        arr = pl.array(4, type=ArrayRec)
        _test_result = arr[4].tag

    @pl.jit(auto_mutex=False)
    def non_integer_index(_jit_entry: pl.DT_INT64):
        arr = pl.array(4, type=ArrayRec)
        _test_result = arr[1.0].tag

    @pl.jit(auto_mutex=False)
    def pointer_field_access(_jit_entry: pl.DT_INT64):
        arr = pl.array(2, type=ArrayPtrRec)
        _test_result = arr[0].ptr

    @pl.jit(auto_mutex=False)
    def nested_pointer_allocation(_jit_entry: pl.DT_INT64):
        _arr = pl.array(2, type=ArrayNestedPtrRec)

    @pl.jit(auto_mutex=False)
    def multidim_pointer_allocation(_jit_entry: pl.DT_INT64):
        _arr = pl.array((2, 2), type=ArrayPtrRec)

    @pl.jit(auto_mutex=False)
    def branch_local_escape(_jit_entry: pl.DT_INT64):
        if _jit_entry > 0:
            arr = pl.array(2, type=ArrayRec)
            arr[0].tag = 1
        _test_result = arr[0].tag

    @pl.jit(auto_mutex=False)
    def unknown_field(_jit_entry: pl.DT_INT64):
        arr = pl.array(2, type=ArrayRec)
        arr[0].missing = 1

    _expect_group_errors([
        (constant_oob, OutOfRange, None),
        (non_integer_index, InvalidType, None),
        (pointer_field_access, NotSupported, "pointer field"),
        (nested_pointer_allocation, NotSupported, "pointer field"),
        (multidim_pointer_allocation, NotSupported, "pointer field"),
        (branch_local_escape, NameNotFound, None),
        (unknown_field, InvalidVal, "has no field 'missing'"),
    ])
