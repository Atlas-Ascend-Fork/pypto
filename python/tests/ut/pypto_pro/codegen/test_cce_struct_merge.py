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
returns the original address, including references carried in tuples.

Each feature group is anchored by one representative kernel whose complete
generated CCE source is stored as a golden under ``test_cce_struct_merge_src``.
Set ``PYPTO_RENDER_IR=1`` to rewrite the goldens.
"""

from __future__ import annotations

import os
from pathlib import Path

import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
from test_common import capture_codegen_targets

_SRC_GOLDEN_DIR = Path(__file__).parent / "test_cce_struct_merge_src"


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


@pl.vector_function(mode="simt", max_threads=256)
def cce_simt_merge_callee(dst, sel):
    tid = pl.simt.linear_thread_idx()
    rec = CceMergeRec()
    ref = rec
    if sel > 0:
        ref = rec
    ref.tag = 7
    dst[0, tid] = ref.tag


def cce_make_array():
    arr = pl.array(4, type=CceMergeRec)
    arr[0].tag = 1
    return arr


def cce_element_pair(arr, i):
    return arr[i], i


def cce_ring_pair(ring):
    return ring[0], ring[1]


@pl.jit(auto_mutex=False)
def cce_control_flow_merge_kernel(out: pl.Tensor[[9], pl.DT_INT64],
                                  simt_out: pl.Tensor[[1, 32], pl.DT_INT64],
                                  sel: pl.DT_INT64, flag: pl.DT_INT64, flag2: pl.DT_INT64,
                                  u1: pl.DT_UINT32, u2: pl.DT_UINT32,
                                  wide: pl.DT_UINT64, a: pl.DT_INT64, i8: pl.DT_INT8):
    with pl.section_vector():
        # If/else merge: ref_if is a pointer assigned the selected branch address.
        arr_if = pl.array(4, type=CceMergeRec)
        arr_if[0].tag = 10
        arr_if[1].tag = 20
        ref_if = arr_if[0]
        if sel > 0:
            ref_if = arr_if[1]
        ref_if.tag = 99
        out[0] = arr_if[0].tag
        out[1] = arr_if[1].tag

        # Loop-carried merge: the seed pointer is reassigned every iteration.
        arr_loop = pl.array(4, type=CceMergeRec)
        arr_loop[0].tag = 0
        ref_loop = arr_loop[0]
        for i in pl.range(0, 2):
            ref_loop.tag = ref_loop.tag + 1
            ref_loop = arr_loop[i]
        ref_loop.tag = 9
        out[2] = arr_loop[0].tag
        out[3] = ref_loop.tag

        # int8 index seed: narrow indices need no common type with branch indices.
        arr_narrow = pl.array(300, type=CceMergeRec)
        arr_narrow[0].tag = 0
        ref_narrow = arr_narrow[i8]
        for i in pl.range(0, 2):
            ref_narrow = arr_narrow[256]
        ref_narrow.tag = 9
        out[4] = arr_narrow[256].tag

        # int8 seed merged with int literal indices inside a loop/if.
        ref_narrow_if = arr_narrow[i8]
        for i in pl.range(0, 2):
            if flag > 0:
                ref_narrow_if = arr_narrow[256]
            else:
                ref_narrow_if = arr_narrow[257]
        ref_narrow_if.tag = 9
        out[5] = arr_narrow[0].tag

        # uint32 indices plus a post-loop if that joins two pointer values.
        ref_join = arr_narrow[u1]
        for i in pl.range(0, 2):
            if flag > 0:
                ref_join = arr_narrow[u1]
            else:
                ref_join = arr_narrow[u2]
        if flag2 > 0:
            ref_join = arr_narrow[u1]
        ref_join.tag = 9
        out[6] = arr_narrow[257].tag

        # uint64 seed merged with int literal indices inside a loop/if.
        ref_wide = arr_narrow[wide]
        for i in pl.range(0, 2):
            if flag > 0:
                ref_wide = arr_narrow[256]
            else:
                ref_wide = arr_narrow[257]
        ref_wide.tag = 9
        out[7] = arr_narrow[256].tag

        # uint64 seed merged with an int64 branch index.
        ref_wide_if = arr_narrow[wide]
        if flag > 0:
            ref_wide_if = arr_narrow[a]
        ref_wide_if.tag = 9
        out[8] = arr_narrow[wide].tag

        # Both SIMT branches select the same address.
        cce_simt_merge_callee[256](simt_out, sel)


@pl.jit(auto_mutex=False)
def cce_helper_aggregate_merge_kernel(out: pl.Tensor[[6], pl.DT_INT64],
                                      ring_out: pl.Tensor[[2], pl.DT_INT32],
                                      sel: pl.DT_INT64, x: pl.DT_INT64):
    with pl.section_vector():
        # The helper selects an element of the original array.
        arr = pl.array(4, type=CceMergeRec)
        arr[0].tag = 1
        arr[1].tag = 2
        ref = cce_pick(arr, sel)
        ref.tag = 5
        out[0] = ref.tag
        out[1] = sel

        # The constructed object remains live in the caller.
        rec = cce_make_point(x)
        out[2] = rec.tag
        out[3] = x

        # An array return preserves its storage.
        made = cce_make_array()
        out[4] = made[0].tag

        # The tuple carries the original element address.
        pair_ref, idx = cce_element_pair(arr, sel)
        out[5] = pair_ref.tag + idx

        # Both tuple elements refer to rows of the same ring.
        ring = pl.array(2, type=pl.Array[4, pl.DT_INT32])
        ring[0][1] = 3
        ring[1][2] = 5
        rx, ry = cce_ring_pair(ring)
        ring_out[0] = rx[1]
        ring_out[1] = ry[2]


def test_control_flow_merges_match_golden():
    """If/loop/SIMT merges and narrow index dtypes, pinned as one full CCE source."""
    cpp = _compile_to_cce(cce_control_flow_merge_kernel)
    golden = _SRC_GOLDEN_DIR / "cce_control_flow_merge.pypto.cce"
    if os.environ.get("PYPTO_RENDER_IR"):
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(cpp.rstrip("\n") + "\n", encoding="utf-8")
    else:
        assert cpp.rstrip("\n") == golden.read_text(encoding="utf-8").rstrip("\n")


def test_helper_aggregate_returns_match_golden():
    """Aggregate and tuple returns preserve the selected storage."""
    cpp = _compile_to_cce(cce_helper_aggregate_merge_kernel)
    assert "__pypto_copy_i_" not in cpp
    assert cpp.count("CceMergeRec _struct_") == 1
    golden = _SRC_GOLDEN_DIR / "cce_helper_aggregate_merge.pypto.cce"
    if os.environ.get("PYPTO_RENDER_IR"):
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(cpp.rstrip("\n") + "\n", encoding="utf-8")
    else:
        assert cpp.rstrip("\n") == golden.read_text(encoding="utf-8").rstrip("\n")


def _update_record(record, value):
    record.tag = value
    return record


def test_return_argument_and_fresh_storage():
    @pl.jit(auto_mutex=False)
    def in_place(out: pl.Tensor[[1], pl.DT_INT64], sel: pl.DT_INT64):
        with pl.section_vector():
            record = CceMergeRec(tag=0)
            if sel > 1:
                record = _update_record(record, sel)
            out[0] = record.tag

    @pl.jit(auto_mutex=False)
    def fresh(out: pl.Tensor[[2], pl.DT_INT64], sel: pl.DT_INT64):
        with pl.section_vector():
            record = CceMergeRec(tag=0)
            before = record
            if sel > 1:
                record = cce_make_point(sel)
            record.tag = 7
            out[0] = before.tag
            out[1] = record.tag

    direct = _compile_to_cce(in_place)
    assert direct.count("CceMergeRec _struct_") == 1
    assert "CceMergeRec *" not in direct
    assert "_storage.tag = sel_" in direct

    selected = _compile_to_cce(fresh)
    assert selected.count("CceMergeRec _struct_") == 2
    assert selected.count("CceMergeRec *") == 1
    assert selected.index("if (") < selected.index("_storage.tag = sel_")
    assert "->tag = 7" in selected
