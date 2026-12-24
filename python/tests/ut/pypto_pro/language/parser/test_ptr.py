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

# ruff: noqa: F841

"""Parser tests for pointer syntax: pl.Ptr annotations, null checks, pointer
arithmetic and tensor re-views, with memory space carried by the pointer type.

Pointer parameters and the data pointer read from a tensor parameter address
global memory (DDR); the text dump omits the space for DDR and prints it for any
other space, so the ``.pypto`` golden pins the whole contract.
"""

from pathlib import Path

from pypto_pro import ir
from pypto_pro._errors import InvalidShape, InvalidType, InvalidVal, NotSupported
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from test_common import assert_ir_matches_dump

_GOLDEN_DIR = Path(__file__).parent / "test_ptr_ir"


def _parse(kernel, target=ir.SectionKind.Vector):
    program = parse_target_program(kernel, target).program
    return program.get_function(kernel.__name__)


# =============================================================================
# Typical lowering — one kernel covering the pointer surface, one golden
# =============================================================================


@pl.jit(arch="3510", auto_mutex=False)
def kernel(p: pl.Ptr[pl.DT_UINT8], i8: pl.Ptr[pl.DT_INT8], entry: pl.DT_INT64,
           src: pl.Tensor[[64, 128], pl.DT_FP16], t: pl.Tensor[[64, 128], pl.DT_FP32],
           lin: pl.Tensor[[1024], pl.DT_FP16]):
    with pl.section_vector():
        # Null checks: a pl.Ptr tests the pointer, a tensor tests its GM data pointer.
        if p is None:
            pl.printf("null\n")
        if src is None:
            src[0, 0] = 0.0

        # make_ptr: reinterpret the element dtype, identity, and a tensor source.
        fp16_ptr = pl.make_ptr(p, dtype=pl.DT_FP16)
        same = pl.make_ptr(p)
        from_tensor = pl.make_ptr(src)
        same_tensor = pl.make_ptr(src, dtype=pl.DT_FP16)
        cast_tensor = pl.make_ptr(src, dtype=pl.DT_UINT8)
        from_i8 = pl.make_ptr(i8, dtype=pl.DT_FP32)

        # Pointer arithmetic: the `ptr + offset` sugar and the explicit op both
        # emit ptr.addptr and keep the source pointer's memory space.
        bumped = fp16_ptr + 64 * 128
        bumped2 = pl.addptr(fp16_ptr, 16)

        # make_tensor: pointer source, dtype reinterpretation, tensor source and
        # a view of a view.
        view = pl.make_tensor(bumped, [64, 128], [128, 1])
        wide = pl.make_tensor(fp16_ptr, [64, 256], [256, 1], dtype=pl.DT_UINT8)
        reshaped = pl.make_tensor(src, [128, 64], [64, 1])
        view_of_view = pl.make_tensor(reshaped, [64, 128], [128, 1])

        # Explicit stride reads: declared, row-major, runtime and parameter forms.
        row_major = pl.make_tensor(fp16_ptr, [4, 64, 128])
        leading = pl.make_tensor(fp16_ptr, [4, 2], [row_major.stride[0], row_major.stride[1]])
        trailing = pl.make_tensor(fp16_ptr, [4, 2], [row_major.stride[-2], row_major.stride[-1]])
        runtime_extent = pl.make_tensor(fp16_ptr, [4, entry, 128])
        past_runtime = pl.make_tensor(fp16_ptr, [4, 2],
                                      [runtime_extent.stride[0], runtime_extent.stride[1]])
        param_axes = pl.make_tensor(fp16_ptr, [4, 2], [t.stride[0], t.stride[1]])
        pitched = pl.make_tensor(fp16_ptr, [64, 128], [256, 1])
        whole_declared = pl.make_tensor(fp16_ptr, [64, 128], pitched.stride)
        whole_row_major = pl.make_tensor(fp16_ptr, [4, 64, 128], row_major.stride)
        whole_param = pl.make_tensor(fp16_ptr, [64, 128], t.stride)

        # tensor_view: coordinate and scalar offsets, and inheriting a padded stride.
        sub = pl.tensor_view(src, [16, 32], [32, 64])
        linear = pl.tensor_view(lin, entry, [256])
        padded = pl.make_tensor(src, [64, 128], [256, 1])
        sub_of_padded = pl.tensor_view(padded, [1, 2], [32, 64])


def test_ptr_ir():
    """Whole parsed function text (memref ids normalized) vs the ``.pypto`` golden."""
    assert_ir_matches_dump(_parse(kernel), _GOLDEN_DIR / "test_ptr.pypto")


# =============================================================================
# Parse-time errors — table driven
# =============================================================================


@pl.jit(auto_mutex=False)
def none_not_simple(_jit_entry: pl.DT_INT64):
    x: pl.DT_INT32 = 42
    if (x + 1) is None:
        pass


@pl.jit(auto_mutex=False)
def none_on_scalar(x: pl.DT_INT64):
    if x is None:
        pass


@pl.jit(auto_mutex=False)
def stride_non_nd_index(t: pl.Tensor[[64, 128], pl.DT_FP32, pl.NZ]):
    n = t.stride[0]


@pl.jit(auto_mutex=False)
def stride_non_nd_whole(t: pl.Tensor[[64, 128], pl.DT_FP32, pl.NZ]):
    n = t.stride


@pl.jit(auto_mutex=False)
def stride_out_of_range(p: pl.Ptr[pl.DT_FP32]):
    v = pl.make_tensor(p, [64, 128], [128, 1])
    n = v.stride[5]


@pl.jit(auto_mutex=False)
def stride_out_of_range_implicit(p: pl.Ptr[pl.DT_FP32]):
    v = pl.make_tensor(p, [64, 128])
    n = v.stride[5]


@pl.jit(auto_mutex=False)
def stride_runtime_axis(p: pl.Ptr[pl.DT_FP32], i: pl.DT_INT64):
    v = pl.make_tensor(p, [64, 128], [128, 1])
    n = v.stride[i]


@pl.jit(auto_mutex=False)
def tensor_view_offset_rank(src: pl.Tensor[[64, 128], pl.DT_FP16]):
    view = pl.tensor_view(src, [16], [32, 64])


@pl.jit(auto_mutex=False)
def tensor_view_shape_rank(src: pl.Tensor[[64, 128], pl.DT_FP16]):
    view = pl.tensor_view(src, [0, 0], [32])


@pl.jit(auto_mutex=False)
def addptr_int4(p: pl.Ptr[pl.DT_INT4]):
    bumped = pl.addptr(p, 8)


@pl.jit(auto_mutex=False)
def plus_offset_fp4(p: pl.Ptr[pl.DT_FP4]):
    bumped = p + 8


@pl.jit(auto_mutex=False)
def addptr_reinterpreted_int4(p: pl.Ptr[pl.DT_UINT8]):
    i4 = pl.make_ptr(p, dtype=pl.DT_INT4)
    bumped = pl.addptr(i4, 8)


def test_ptr_parse_errors():
    cases = [
        ("none-not-simple", none_not_simple, InvalidVal, "only supported on simple variable names"),
        ("none-on-scalar", none_on_scalar, InvalidVal, "pl.Ptr and pl.Tensor"),
        ("stride-non-nd-index", stride_non_nd_index, InvalidType, "requires an explicit stride"),
        ("stride-non-nd-whole", stride_non_nd_whole, InvalidType, "requires an explicit stride"),
        ("stride-out-of-range", stride_out_of_range, InvalidShape,
         "stride index 5 out of range for tensor of rank 2"),
        ("stride-out-of-range-implicit", stride_out_of_range_implicit, InvalidShape,
         "stride index 5 out of range for tensor of rank 2"),
        ("stride-runtime-axis", stride_runtime_axis, InvalidType, "index must be a compile-time integer"),
        ("tensor-view-offset-rank", tensor_view_offset_rank, InvalidShape, "offset has 1 coordinates"),
        ("tensor-view-shape-rank", tensor_view_shape_rank, InvalidShape, "shape rank (1) must match"),
        ("addptr-int4", addptr_int4, InvalidType, "sub-byte"),
        ("plus-offset-fp4", plus_offset_fp4, NotSupported, "sub-byte"),
        ("addptr-reinterpreted-int4", addptr_reinterpreted_int4, InvalidType, "sub-byte"),
    ]
    for case_id, kernel, exc_type, message in cases:
        with pytest.raises(exc_type) as caught:
            _parse(kernel)
        assert message in str(caught.value), f"{case_id}: expected {message!r} in {caught.value}"
