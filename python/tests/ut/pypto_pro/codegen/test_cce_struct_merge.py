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
"""CCE code-generation tests for merged logical references.

A reference merged across control flow is a pointer-typed SSA value; codegen
materializes it as a C++ pointer that holds the address of the selected local
storage. Unmerged references stay structured storage paths. An inlined helper
that returns an aggregate gets caller-owned storage, so the call result points
at a copy rather than at the returned reference.
"""

from __future__ import annotations

import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
from test_common import capture_codegen_targets


def _compile_to_cce(kernel) -> str:
    from pypto_pro.runtime.jit import _assemble_cv_source

    cube, vector = capture_codegen_targets(kernel.to_kernel_def(), NpuArch.DAV_3510, "")
    return _assemble_cv_source(cube, vector).content


@pl.struct
class CceMergeRec:
    tag: pl.DT_INT64


def cce_pick(arr, sel):
    if sel > 0:
        return arr[1]
    return arr[0]


def cce_make_point(x):
    return CceMergeRec(tag=x)


@pl.jit(auto_mutex=False)
def cce_if_merge_kernel(out: pl.Tensor[[2], pl.DT_INT64], sel: pl.DT_INT64):
    with pl.section_vector():
        arr = pl.array(4, type=CceMergeRec)
        arr[0].tag = 10
        arr[1].tag = 20
        ref = arr[0]
        if sel > 0:
            ref = arr[1]
        ref.tag = 99
        out[0] = arr[0].tag
        out[1] = arr[1].tag


@pl.jit(auto_mutex=False)
def cce_loop_merge_kernel(out: pl.Tensor[[2], pl.DT_INT64]):
    with pl.section_vector():
        arr = pl.array(4, type=CceMergeRec)
        arr[0].tag = 0
        ref = arr[0]
        for i in pl.range(0, 2):
            ref.tag = ref.tag + 1
            ref = arr[i]
        ref.tag = 9
        out[0] = arr[0].tag
        out[1] = ref.tag


@pl.jit(auto_mutex=False)
def cce_helper_merge_kernel(out: pl.Tensor[[2], pl.DT_INT64], sel: pl.DT_INT64):
    with pl.section_vector():
        arr = pl.array(4, type=CceMergeRec)
        arr[0].tag = 1
        arr[1].tag = 2
        ref = cce_pick(arr, sel)
        ref.tag = 5
        out[0] = ref.tag
        out[1] = sel


@pl.jit(auto_mutex=False)
def cce_ctor_return_kernel(out: pl.Tensor[[2], pl.DT_INT64], x: pl.DT_INT64):
    with pl.section_vector():
        rec = cce_make_point(x)
        out[0] = rec.tag
        out[1] = x


def test_if_merge_materializes_a_pointer(assert_golden):
    assert_golden(_compile_to_cce(cce_if_merge_kernel), "cce")


def test_loop_merge_carries_a_pointer(assert_golden):
    assert_golden(_compile_to_cce(cce_loop_merge_kernel), "cce")


def test_helper_merge_carries_a_pointer(assert_golden):
    """An aggregate helper return is copied into caller-owned storage."""
    assert_golden(_compile_to_cce(cce_helper_merge_kernel), "cce")


def test_ctor_return_initializes_the_caller_slot(assert_golden):
    """A constructor return initializes a caller-owned slot before the helper body."""
    assert_golden(_compile_to_cce(cce_ctor_return_kernel), "cce")


@pl.jit(auto_mutex=False)
def cce_loop_narrow_index_kernel(out: pl.Tensor[[1], pl.DT_INT32], i8: pl.DT_INT8):
    with pl.section_vector():
        arr = pl.array(300, type=CceMergeRec)
        arr[0].tag = 0
        ref = arr[i8]
        for i in pl.range(0, 2):
            ref = arr[256]
        ref.tag = 9
        out[0] = arr[256].tag


@pl.jit(auto_mutex=False)
def cce_loop_if_merge_narrow_index_kernel(out: pl.Tensor[[2], pl.DT_INT64], flag: pl.DT_INT64, i8: pl.DT_INT8):
    with pl.section_vector():
        arr = pl.array(300, type=CceMergeRec)
        ref = arr[i8]
        for _i in pl.range(0, 2):
            if flag > 0:
                ref = arr[256]
            else:
                ref = arr[257]
        ref.tag = 9
        out[0] = arr[0].tag
        out[1] = arr[256].tag


@pl.jit(auto_mutex=False)
def cce_loop_post_if_join_kernel(out: pl.Tensor[[2], pl.DT_INT64], flag: pl.DT_INT64, flag2: pl.DT_INT64,
                                 u1: pl.DT_UINT32, u2: pl.DT_UINT32):
    with pl.section_vector():
        arr = pl.array(300, type=CceMergeRec)
        ref = arr[u1]
        for _i in pl.range(0, 2):
            if flag > 0:
                ref = arr[u1]
            else:
                ref = arr[u2]
        if flag2 > 0:
            ref = arr[u1]
        ref.tag = 9
        out[0] = arr[0].tag
        out[1] = arr[256].tag


@pl.jit(auto_mutex=False)
def cce_loop_uint64_seed_kernel(out: pl.Tensor[[1], pl.DT_INT64], flag: pl.DT_INT64, wide: pl.DT_UINT64):
    with pl.section_vector():
        arr = pl.array(300, type=CceMergeRec)
        ref = arr[wide]
        for _i in pl.range(0, 2):
            if flag > 0:
                ref = arr[256]
            else:
                ref = arr[257]
        ref.tag = 9
        out[0] = arr[256].tag


@pl.jit(auto_mutex=False)
def cce_if_merge_uint64_join_kernel(out: pl.Tensor[[1], pl.DT_INT64], flag: pl.DT_INT64, wide: pl.DT_UINT64,
                                    a: pl.DT_INT64):
    with pl.section_vector():
        arr = pl.array(300, type=CceMergeRec)
        ref = arr[wide]
        if flag > 0:
            ref = arr[a]
        ref.tag = 9
        out[0] = arr[wide].tag


def test_merge_indices_keep_their_own_dtypes(assert_golden):
    """A merged reference is a pointer, so branch indices need no common type."""

    for kernel in (
        cce_loop_narrow_index_kernel,
        cce_loop_if_merge_narrow_index_kernel,
        cce_loop_post_if_join_kernel,
        cce_loop_uint64_seed_kernel,
        cce_if_merge_uint64_join_kernel,
    ):
        assert_golden(_compile_to_cce(kernel), f"{kernel.__name__}-cce")


@pl.vector_function(mode="simt", max_threads=256)
def cce_simt_merge_callee(dst, sel):
    tid = pl.simt.linear_thread_idx()
    rec = CceMergeRec()
    ref = rec
    if sel > 0:
        ref = rec
    ref.tag = 7
    dst[0, tid] = ref.tag


@pl.jit(auto_mutex=False)
def cce_simt_merge_kernel(out: pl.Tensor[[1, 32], pl.DT_INT64], sel: pl.DT_INT64):
    with pl.section_vector():
        cce_simt_merge_callee[256](out, sel)


def test_simt_merge_materializes_a_pointer(assert_golden):
    """SIMT bodies keep the supported pointer merge; only SIMD VF bodies reject it."""
    assert_golden(_compile_to_cce(cce_simt_merge_kernel), "cce")
