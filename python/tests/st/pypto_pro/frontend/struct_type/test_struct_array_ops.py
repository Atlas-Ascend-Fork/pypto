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

"""Device ST for struct arrays, nested aggregate access and merged references."""

from __future__ import annotations

import os

import pypto_pro.language as pl
import pytest
import torch

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"


def _require_npu():
    try:
        torch.npu.set_device(ST_DEVICE)
    except RuntimeError as exc:
        pytest.skip(f"NPU unavailable: {exc}")
    name = torch.npu.get_device_name()
    if not any(soc in name for soc in ("Ascend950", "Ascend960")):
        pytest.skip(f"Current device is {name}, not 3510/9201 (Ascend950/Ascend960). Skip.")


@pl.struct
class AicpuSlot:
    tag: pl.DT_INT64
    vals: pl.Array[2, pl.DT_INT64]


@pl.struct
class StArrayRec:
    tag: pl.DT_INT64


@pl.struct
class Pair:
    lo: pl.DT_INT64
    hi: pl.DT_INT64


@pl.struct
class Bucket:
    ident: pl.DT_INT64
    pair: Pair
    tags: pl.Array[2, pl.DT_INT64]


@pl.struct
class StNestedChild:
    x: pl.DT_INT64
    y: pl.DT_INT64


@pl.struct
class StNestedOuter:
    child: StNestedChild
    flags: pl.Array[(2, 3), pl.DT_INT64]
    children: pl.Array[2, StNestedChild]


@pl.struct
class StMergeRec:
    tag: pl.DT_INT64


@pl.jit(mode="aicpu_kernel")
def aicpu_general_kernel(out: pl.Tensor[[6], pl.DT_INT64], sel: pl.DT_INT64):
    arr = pl.array(3, type=AicpuSlot)
    for i in pl.range(0, 3):
        arr[i].tag = i
        arr[i].vals = [i * 10, i * 10 + 1]
    best = arr[0]
    for i in pl.range(1, 3):
        if arr[i].tag > best.tag:
            best = arr[i]
    best.vals = [7, 8]
    ref = arr[sel]
    ref.tag = ref.tag + best.vals[1]
    out[0] = best.tag
    out[1] = best.vals[0]
    out[2] = ref.tag
    out[3] = arr[0].vals[1]
    out[4] = arr[2].vals[0]
    out[5] = arr[sel].vals[0]


@pl.jit()
def dynamic_index_kernel(out: pl.Tensor[[5], pl.DT_INT64], idx: pl.DT_INT64):
    with pl.section_vector():
        arr = pl.array(4, type=StArrayRec)
        arr[0].tag = 1
        arr[1].tag = 11
        ref = arr[idx]
        idx = idx + 1
        ref.tag = 22
        arr[2].tag = 33
        alias = arr[1]
        alias.tag = 44
        out[0] = arr[0].tag
        out[1] = arr[1].tag
        out[2] = arr[2].tag
        out[3] = ref.tag
        out[4] = arr[idx].tag


@pl.jit()
def loop_kernel(out: pl.Tensor[[4], pl.DT_INT64]):
    with pl.section_vector():
        arr = pl.array(4, type=StArrayRec)
        for i in pl.range(0, 4):
            arr[i].tag = 100 + i
        for i in pl.range(0, 4):
            out[i] = arr[i].tag


@pl.jit()
def array_general_kernel(out: pl.Tensor[[8], pl.DT_INT64], row: pl.DT_INT64, col: pl.DT_INT64):
    with pl.section_vector():
        grid = pl.array((2, 2), type=Bucket)
        for i in pl.range(0, 2):
            for j in pl.range(0, 2):
                b = grid[i][j]
                b.ident = i * 2 + j
                b.pair.lo = i * 10 + j
                b.pair.hi = i * 10 + j + 1
                b.tags = [i, j]
        ref = grid[row][col]
        lo = ref.pair.lo
        ref.pair.lo = ref.pair.hi
        ref.pair.hi = lo
        grid[0][1] = grid[1][0]
        copied = pl.copy(grid[1][1])
        copied.ident = 99
        ref.tags = [7, 8]
        out[0] = grid[0][0].ident
        out[1] = grid[0][1].ident
        out[2] = grid[0][1].pair.lo
        out[3] = grid[0][1].pair.hi
        out[4] = grid[1][0].ident
        out[5] = grid[1][1].ident
        out[6] = copied.ident
        out[7] = ref.tags[1]


@pl.jit()
def st_nested_struct_kernel(out: pl.Tensor[[7], pl.DT_INT64]):
    with pl.section_vector():
        full = StNestedOuter(
            child=StNestedChild(x=1, y=2),
            flags=[[1, 2, 3], [4, 5, 6]],
            children=[StNestedChild(x=3, y=4), StNestedChild(x=5, y=6)],
        )
        full.flags[1][2] = 9
        full.children[1].y = 7
        alias = full.child
        alias.x = 8
        out[0] = full.child.x
        out[1] = full.children[1].y
        out[2] = full.flags[1][2]
        out[3] = alias.x

        empty = StNestedOuter()
        empty.child.x = 10
        empty.flags[0][1] = 11
        empty.children[0].y = 12
        out[4] = empty.child.x
        out[5] = empty.children[0].y

        matrix = pl.array((2, 2), type=StNestedChild)
        matrix[1][1].x = 5
        out[6] = matrix[1][1].x


def st_pick(arr, sel):
    if sel > 0:
        return arr[1]
    return arr[0]


@pl.jit()
def st_if_merge_kernel(out: pl.Tensor[[3], pl.DT_INT64], sel: pl.DT_INT64):
    with pl.section_vector():
        arr = pl.array(4, type=StMergeRec)
        arr[0].tag = 10
        arr[1].tag = 20
        ref = arr[0]
        snapshot = ref.tag
        if sel > 0:
            ref = arr[1]
        ref.tag = 99
        out[0] = arr[0].tag
        out[1] = arr[1].tag
        out[2] = snapshot


@pl.jit()
def st_loop_merge_kernel(out: pl.Tensor[[3], pl.DT_INT64]):
    with pl.section_vector():
        arr = pl.array(4, type=StMergeRec)
        arr[0].tag = 0
        arr[1].tag = 0
        ref = arr[0]
        for i in pl.range(0, 2):
            ref.tag = ref.tag + 1
            ref = arr[i]
        ref.tag = 9
        out[0] = arr[0].tag
        out[1] = arr[1].tag
        out[2] = ref.tag


@pl.jit()
def st_break_merge_kernel(out: pl.Tensor[[2], pl.DT_INT64]):
    with pl.section_vector():
        arr = pl.array(4, type=StMergeRec)
        arr[0].tag = 0
        ref = arr[0]
        for i in pl.range(0, 4):
            ref.tag = ref.tag + 1
            if i == 2:
                break
            ref = arr[i]
        ref.tag = 9
        out[0] = arr[0].tag
        out[1] = arr[1].tag


@pl.jit()
def st_helper_merge_kernel(out: pl.Tensor[[4], pl.DT_INT64], sel: pl.DT_INT64):
    with pl.section_vector():
        arr = pl.array(4, type=StMergeRec)
        arr[0].tag = 1
        arr[1].tag = 2
        ref = st_pick(arr, sel)
        picked = ref.tag
        ref.tag = 5
        out[0] = arr[0].tag
        out[1] = arr[1].tag
        out[2] = picked
        out[3] = ref.tag


def st_make_tuple_state(seed):
    cursor = pl.struct("StTupleStateCursor", batch=pl.const(0, pl.DT_INT64))
    return pl.make_tuple(cursor=cursor, seed=seed)


@pl.jit()
def st_tuple_return_kernel(out: pl.Tensor[[3], pl.DT_INT64], seed: pl.DT_INT64):
    with pl.section_vector():
        state = st_make_tuple_state(seed)
        initial = state.cursor.batch
        state.cursor.batch = seed + 7
        out[0] = initial
        out[1] = state.cursor.batch
        out[2] = state.seed


@pytest.mark.soc("950")
def test_aicpu_struct_array_on_device():
    _require_npu()
    out = torch.zeros(6, device=ST_DEVICE, dtype=torch.int64)
    aicpu_general_kernel(out, 1)
    torch.npu.synchronize()
    expected = torch.tensor([2, 7, 9, 1, 7, 10], device=ST_DEVICE, dtype=torch.int64)
    assert torch.equal(out, expected), f"got {out.tolist()}, expected {expected.tolist()}"


@pytest.mark.soc("950", "960")
def test_struct_arrays_on_device():
    """Dynamic index capture, loop writes and multidimensional aggregate arrays."""
    _require_npu()
    dynamic = torch.zeros(5, device=ST_DEVICE, dtype=torch.int64)
    dynamic_index_kernel(dynamic, 1)
    loop = torch.zeros(4, device=ST_DEVICE, dtype=torch.int64)
    loop_kernel(loop)
    general = torch.zeros(8, device=ST_DEVICE, dtype=torch.int64)
    array_general_kernel(general, 1, 0)
    torch.npu.synchronize()
    dynamic_expected = torch.tensor([1, 44, 33, 44, 33], device=ST_DEVICE, dtype=torch.int64)
    loop_expected = torch.tensor([100, 101, 102, 103], device=ST_DEVICE, dtype=torch.int64)
    general_expected = torch.tensor([0, 2, 11, 10, 2, 3, 99, 8], device=ST_DEVICE, dtype=torch.int64)
    assert torch.equal(dynamic, dynamic_expected), f"got {dynamic.tolist()}, expected {dynamic_expected.tolist()}"
    assert torch.equal(loop, loop_expected), f"got {loop.tolist()}, expected {loop_expected.tolist()}"
    assert torch.equal(general, general_expected), f"got {general.tolist()}, expected {general_expected.tolist()}"


@pytest.mark.soc("950", "960")
def test_nested_struct_on_device():
    _require_npu()
    out = torch.zeros(7, device=ST_DEVICE, dtype=torch.int64)
    st_nested_struct_kernel(out)
    torch.npu.synchronize()
    expected = torch.tensor([8, 7, 9, 8, 10, 12, 5], device=ST_DEVICE, dtype=torch.int64)
    assert torch.equal(out, expected), f"got {out.tolist()}, expected {expected.tolist()}"


@pytest.mark.soc("950", "960")
def test_merge_on_device():
    """If/loop/break/helper/tuple returns keep the selected reference or value semantics."""
    _require_npu()
    for sel, expected in ((1, [10, 99, 10]), (0, [99, 20, 10])):
        out = torch.zeros(3, device=ST_DEVICE, dtype=torch.int64)
        st_if_merge_kernel(out, sel)
        torch.npu.synchronize()
        want = torch.tensor(expected, device=ST_DEVICE, dtype=torch.int64)
        assert torch.equal(out, want), f"sel={sel}: got {out.tolist()}, expected {expected}"

    loop = torch.zeros(3, device=ST_DEVICE, dtype=torch.int64)
    st_loop_merge_kernel(loop)
    torch.npu.synchronize()
    loop_expected = torch.tensor([2, 9, 9], device=ST_DEVICE, dtype=torch.int64)
    assert torch.equal(loop, loop_expected), f"got {loop.tolist()}, expected {loop_expected.tolist()}"

    brk = torch.zeros(2, device=ST_DEVICE, dtype=torch.int64)
    st_break_merge_kernel(brk)
    torch.npu.synchronize()
    break_expected = torch.tensor([2, 9], device=ST_DEVICE, dtype=torch.int64)
    assert torch.equal(brk, break_expected), f"got {brk.tolist()}, expected {break_expected.tolist()}"

    # st_pick returns by reference: the selected element is not copied, so writes
    # through the result change arr.
    for sel, expected in ((1, [1, 5, 2, 5]), (0, [5, 2, 1, 5])):
        helper = torch.zeros(4, device=ST_DEVICE, dtype=torch.int64)
        st_helper_merge_kernel(helper, sel)
        torch.npu.synchronize()
        want = torch.tensor(expected, device=ST_DEVICE, dtype=torch.int64)
        assert torch.equal(helper, want), f"sel={sel}: got {helper.tolist()}, expected {expected}"

    tuple_out = torch.zeros(3, device=ST_DEVICE, dtype=torch.int64)
    st_tuple_return_kernel(tuple_out, 42)
    torch.npu.synchronize()
    tuple_expected = torch.tensor([0, 49, 42], device=ST_DEVICE, dtype=torch.int64)
    assert torch.equal(tuple_out, tuple_expected), f"got {tuple_out.tolist()}, expected {tuple_expected.tolist()}"
