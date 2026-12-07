# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""UT for ``pl.copy`` and aggregate content assignment."""

from pathlib import Path

from pypto_pro import ir
from pypto_pro._errors import InvalidArgument, InvalidType, NotSupported
import pypto_pro.language as pl
import pytest
from test_common import assert_ir_matches_dump

_GOLDEN_DIR = Path(__file__).with_name("test_struct_copy_ir")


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
class CopyRec:
    tag: pl.DT_INT64
    ratio: pl.DT_FP32


@pl.struct
class CopyChild:
    x: pl.DT_INT64
    y: pl.DT_INT64


@pl.struct
class CopyOther:
    x: pl.DT_INT64
    y: pl.DT_INT64


@pl.struct
class CopyOuter:
    child: CopyChild
    flags: pl.Array[(2, 2), pl.DT_INT64]
    children: pl.Array[2, CopyChild]


@pl.struct
class CopyPtrRec:
    value: pl.DT_INT64
    ptr: pl.Ptr[pl.DT_UINT32]


@pl.jit(auto_mutex=False)
def kernel_copy_alias(_jit_entry: pl.DT_INT64):
    source = CopyRec(tag=1, ratio=2.0)
    copied = pl.copy(source)
    source.tag = 9
    copied.tag = 5
    _test_result = source.tag + copied.tag


@pl.jit(auto_mutex=False)
def kernel_copy_nested(_jit_entry: pl.DT_INT64):
    left = CopyOuter(
        child=CopyChild(x=1, y=2),
        flags=[[1, 2], [3, 4]],
        children=[CopyChild(x=5, y=6), CopyChild(x=7, y=8)],
    )
    right = pl.copy(left)
    right.flags[0][0] = 9
    left.child.x = 8
    child_copy = pl.copy(left.child)
    left.children[1] = right.children[0]
    left.flags = right.flags
    _test_result = child_copy.x + right.child.x


@pl.jit(auto_mutex=False)
def kernel_self_copy(_jit_entry: pl.DT_INT64):
    outer = CopyOuter(
        child=CopyChild(x=1, y=2),
        flags=[[1, 2], [3, 4]],
        children=[CopyChild(x=5, y=6), CopyChild(x=7, y=8)],
    )
    outer.child = outer.child
    _test_result = outer.child.x


def test_copy_creates_independent_storage():
    assert_ir_matches_dump(_parse_program(kernel_copy_alias), _GOLDEN_DIR / "copy_alias.pypto")


def test_nested_and_array_copies():
    assert_ir_matches_dump(_parse_program(kernel_copy_nested), _GOLDEN_DIR / "copy_nested.pypto")


def test_self_copy_is_allowed():
    func = _parse(kernel_self_copy)
    assert "ptr.copy" in str(func)


def test_copy_of_fully_initialized_struct_is_readable():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        source = CopyRec(tag=1, ratio=2.0)
        copied = pl.copy(source)
        _test_result = copied.tag + copied.ratio

    _parse(kernel)


def test_err_copy_scalar():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        _copied = pl.copy(1)

    _expect_parse_error(kernel, InvalidType)


def test_err_copy_legacy_scalar_array():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        legacy = pl.array(2, type=pl.DT_INT32)
        _copied = pl.copy(legacy)

    _expect_parse_error(kernel, InvalidType)


def test_err_copy_keyword_argument():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        ref = CopyRec(tag=1, ratio=2.0)
        _copied = pl.copy(obj=ref)

    error = _expect_parse_error(kernel, InvalidArgument)
    assert getattr(error, "hint", None) == "write it by position: pl.copy(obj)"


def test_err_copy_pointer_containing_struct():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        arr = pl.array(2, type=CopyPtrRec)
        _copied = pl.copy(arr[0])

    error = _expect_parse_error(kernel, NotSupported)
    assert "pointer field" in str(error)


def test_err_copy_type_mismatch():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        left = CopyOuter(
            child=CopyChild(x=1, y=2),
            flags=[[1, 2], [3, 4]],
            children=[CopyChild(x=5, y=6), CopyChild(x=7, y=8)],
        )
        left.child = left.flags

    _expect_parse_error(kernel, InvalidType)


def test_err_array_element_type_mismatch():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        first = pl.array(2, type=CopyChild)
        second = pl.array(2, type=CopyOther)
        first[0] = second[0]

    _expect_parse_error(kernel, InvalidType)


def test_err_literal_aggregate_assignment():
    @pl.jit(auto_mutex=False)
    def kernel(_jit_entry: pl.DT_INT64):
        outer = CopyOuter(
            child=CopyChild(x=1, y=2),
            flags=[[1, 2], [3, 4]],
            children=[CopyChild(x=5, y=6), CopyChild(x=7, y=8)],
        )
        outer.flags = [1, 2, 3, 4]

    _expect_parse_error(kernel, InvalidType)
