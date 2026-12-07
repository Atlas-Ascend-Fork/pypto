# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""UT for declared ``@pl.struct`` arrays and ``ptr.index`` element access."""

from pathlib import Path

from pypto_pro import ir
from pypto_pro._errors import InvalidType, InvalidVal, NameNotFound, NotSupported, OutOfRange
import pypto_pro.language as pl
import pytest
from test_common import assert_ir_matches_dump

_GOLDEN_DIR = Path(__file__).with_name("test_struct_array_ir")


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


def test_array_access_and_alias():
    assert_ir_matches_dump(_parse_program(kernel_array_access), _GOLDEN_DIR / "array_access.pypto")


def test_dynamic_index_is_captured():
    assert_ir_matches_dump(_parse_program(kernel_dynamic_capture), _GOLDEN_DIR / "dynamic_capture.pypto")


def test_loop_index():
    assert_ir_matches_dump(_parse_program(kernel_loop_index), _GOLDEN_DIR / "loop_index.pypto")


def test_inline_array_subscript():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        arr = pl.array(2, type=ArrayRec)
        pl.array(2, type=ArrayRec)[0].tag = 1
        arr[0].tag = 2
        _test_result = arr[0].tag

    func = _parse(kernel)
    assert "local.alloc" in str(func)


def test_err_constant_index_out_of_bounds():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        arr = pl.array(4, type=ArrayRec)
        _test_result = arr[4].tag

    _expect_parse_error(kernel, OutOfRange)


def test_err_non_integer_index():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        arr = pl.array(4, type=ArrayRec)
        _test_result = arr[1.0].tag

    _expect_parse_error(kernel, InvalidType)


def test_element_assignment_copies_contents():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        arr = pl.array(4, type=ArrayRec)
        other = pl.array(4, type=ArrayRec)
        other[1].tag = 1
        arr[0] = other[1]
        _test_result = arr[0].tag

    func = _parse(kernel)
    assert "ptr.copy" in str(func)


def test_err_pointer_field_access():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        arr = pl.array(2, type=ArrayPtrRec)
        _test_result = arr[0].ptr

    error = _expect_parse_error(kernel, NotSupported)
    assert "pointer field" in str(error)


def test_err_nested_pointer_field_array_allocation():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        _arr = pl.array(2, type=ArrayNestedPtrRec)

    error = _expect_parse_error(kernel, NotSupported)
    assert "pointer field" in str(error)


def test_err_multidimensional_pointer_field_array_allocation():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        _arr = pl.array((2, 2), type=ArrayPtrRec)

    error = _expect_parse_error(kernel, NotSupported)
    assert "pointer field" in str(error)


def test_err_branch_local_array_escape():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        if _jit_entry > 0:
            arr = pl.array(2, type=ArrayRec)
            arr[0].tag = 1
        _test_result = arr[0].tag

    _expect_parse_error(kernel, NameNotFound)


def test_err_unknown_struct_array_field():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        arr = pl.array(2, type=ArrayRec)
        arr[0].missing = 1

    error = _expect_parse_error(kernel, InvalidVal)
    assert "has no field 'missing'" in str(error)
