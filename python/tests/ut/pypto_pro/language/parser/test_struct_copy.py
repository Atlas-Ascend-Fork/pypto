# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""UT for ``pl.copy`` and aggregate content assignment.

Positive cases share one combined dump; rejection cases share one looped test.
"""

from pathlib import Path

from pypto_pro import ir
from pypto_pro._errors import InvalidArgument, InvalidType, NotSupported
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from test_common import assert_ir_matches_dump

_GOLDEN_DIR = Path(__file__).with_name("test_struct_copy_ir")


def _parse_program(kernel):
    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    return program


def _parse(kernel):
    return _parse_program(kernel).get_function(kernel.__name__)


def _combine(kernels):
    funcs = [_parse_program(kernel).get_function(kernel.__name__) for kernel in kernels]
    return ir.Program(funcs, "main", ir.Span.unknown())


def _contains(text):
    return lambda error: text in str(error)


def _expect_group_errors(cases):
    for kernel, error_type, check in cases:
        with pytest.raises(error_type) as exc_info:
            _parse(kernel)
        span = exc_info.value.span
        assert span is not None and span["line"] > 0, kernel.__name__
        if check is not None:
            check(exc_info.value)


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


@pl.jit(auto_mutex=False)
def kernel_read_after_copy(_jit_entry: pl.DT_INT64):
    source = CopyRec(tag=1, ratio=2.0)
    copied = pl.copy(source)
    _test_result = copied.tag + copied.ratio


@pl.jit(auto_mutex=False)
def kernel_copy_scalar_array(_jit_entry: pl.DT_INT64):
    source = pl.array(4, type=pl.DT_INT32)
    source[0] = 7
    copied = pl.copy(source)
    copied[0] = 9
    _test_result = source[0] + copied[0]


def test_struct_copy_group():
    """Independent copies, nested/scalar-array copies, self-copy and reads after copy."""
    assert_ir_matches_dump(
        _combine([
            kernel_copy_alias, kernel_copy_nested, kernel_self_copy,
            kernel_read_after_copy, kernel_copy_scalar_array,
        ]),
        _GOLDEN_DIR / "copy.pypto",
    )


def test_struct_copy_rejections():
    """Scalar/pointer-holding copies and aggregate assignment mismatches."""

    @pl.jit(auto_mutex=False)
    def copy_scalar(_jit_entry: pl.DT_INT64):
        _copied = pl.copy(1)

    @pl.jit(auto_mutex=False)
    def copy_keyword(_jit_entry: pl.DT_INT64):
        ref = CopyRec(tag=1, ratio=2.0)
        _copied = pl.copy(obj=ref)

    @pl.jit(auto_mutex=False)
    def copy_pointer_struct(_jit_entry: pl.DT_INT64):
        arr = pl.array(2, type=CopyPtrRec)
        _copied = pl.copy(arr[0])

    @pl.jit(auto_mutex=False)
    def copy_type_mismatch(_jit_entry: pl.DT_INT64):
        left = CopyOuter(
            child=CopyChild(x=1, y=2),
            flags=[[1, 2], [3, 4]],
            children=[CopyChild(x=5, y=6), CopyChild(x=7, y=8)],
        )
        left.child = left.flags

    @pl.jit(auto_mutex=False)
    def element_type_mismatch(_jit_entry: pl.DT_INT64):
        first = pl.array(2, type=CopyChild)
        second = pl.array(2, type=CopyOther)
        first[0] = second[0]

    @pl.jit(auto_mutex=False)
    def literal_aggregate_assignment(_jit_entry: pl.DT_INT64):
        outer = CopyOuter(
            child=CopyChild(x=1, y=2),
            flags=[[1, 2], [3, 4]],
            children=[CopyChild(x=5, y=6), CopyChild(x=7, y=8)],
        )
        outer.flags = [1, 2, 3, 4]

    _expect_group_errors([
        (copy_scalar, InvalidType, None),
        (copy_keyword, InvalidArgument,
         lambda error:getattr(error, "hint", None) == "write it by position: pl.copy(obj)"),
        (copy_pointer_struct, NotSupported, _contains("pointer field")),
        (copy_type_mismatch, InvalidType, None),
        (element_type_mismatch, InvalidType, None),
        (literal_aggregate_assignment, InvalidType, None),
    ])
