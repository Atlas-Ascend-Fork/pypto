# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""UT for aggregate references: control-flow merges, helper returns and storage extent.

A merge of aggregate references is a merge of pointers, whatever storage they point
to, and an inline helper returns the reference itself. The cases are grouped by
behavior and share one combined dump each; every rejection shares one looped test.
"""

from pathlib import Path

from pypto_pro import ir
from pypto_pro._errors import InvalidOperation, InvalidType, NameNotFound, NotSupported
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from test_common import assert_ir_matches_dump

_GOLDEN_DIR = Path(__file__).with_name("test_struct_merge_ir")


def _parse_program(kernel):
    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    return program


def _parse(kernel):
    program = _parse_program(kernel)
    return program, program.get_function(kernel.__name__)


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


# A module constant a helper local shadows; the helper's fall-through guard must not
# fold the local to this value (see helper_shadowed_constant in test_merge_rejections).
LIMIT = 4


@pl.struct
class MergeRec:
    tag: pl.DT_INT64


@pl.struct
class MergeChild:
    x: pl.DT_INT64


@pl.struct
class MergeOuter:
    left: MergeChild
    right: MergeChild
    children: pl.Array[2, MergeChild]


def pick_ref(arr, sel):
    if sel > 0:
        return arr[1]
    return arr[0]


def pick_two_roots(sel, first, second):
    if sel > 0:
        return first[0]
    return second[0]


@pl.jit(auto_mutex=False)
def kernel_if_select(sel: pl.DT_INT64):
    arr = pl.array(4, type=MergeRec)
    arr[0].tag = 1
    arr[1].tag = 2
    ref = arr[0]
    if sel > 0:
        ref = arr[1]
    ref.tag = 5
    _test_result = ref.tag


@pl.jit(auto_mutex=False)
def kernel_if_preserve(sel: pl.DT_INT64):
    arr = pl.array(4, type=MergeRec)
    arr[0].tag = 1
    arr[1].tag = 2
    ref = arr[0]
    if sel > 0:
        ref = arr[1]
    ref.tag = 5
    _test_result = ref.tag


@pl.jit(auto_mutex=False)
def kernel_captured_index(sel: pl.DT_INT64):
    arr = pl.array(2, type=MergeRec)
    idx = pl.array(1, type=pl.DT_INT64)
    idx[0] = 0
    arr[0].tag = 1
    arr[1].tag = 2
    ref = arr[idx[0]]
    idx[0] = 1
    if sel > 0:
        selected = arr[1]
    else:
        selected = ref
    ref.tag = 5
    selected.tag = 6
    _test_result = arr[0].tag


@pl.jit(auto_mutex=False)
def kernel_nested_path(sel: pl.DT_INT64):
    outer = MergeOuter(
        left=MergeChild(x=1),
        right=MergeChild(x=2),
        children=[MergeChild(x=3), MergeChild(x=4)],
    )
    ref = outer.children[0]
    if sel > 0:
        ref = outer.children[1]
    ref.x = 9
    _test_result = ref.x


@pl.jit(auto_mutex=False)
def kernel_loop_carry():
    arr = pl.array(4, type=MergeRec)
    arr[0].tag = 0
    ref = arr[0]
    for i in pl.range(0, 2):
        ref.tag = ref.tag + 1
        ref = arr[i]
    ref.tag = 9
    _test_result = ref.tag


@pl.jit(auto_mutex=False)
def kernel_loop_break():
    arr = pl.array(4, type=MergeRec)
    arr[0].tag = 0
    ref = arr[0]
    for i in pl.range(0, 4):
        ref.tag = ref.tag + 1
        if i == 2:
            break
        ref = arr[i]
    ref.tag = 9
    _test_result = ref.tag


@pl.jit(auto_mutex=False)
def kernel_loop_continue():
    arr = pl.array(4, type=MergeRec)
    arr[0].tag = 0
    arr[1].tag = 0
    ref = arr[0]
    for i in pl.range(0, 4):
        if i == 2:
            ref = arr[1]
            continue
        ref.tag = ref.tag + 1
    ref.tag = 9
    _test_result = ref.tag


@pl.jit(auto_mutex=False)
def kernel_zero_trip_loop():
    arr = pl.array(4, type=MergeRec)
    arr[0].tag = 0
    ref = arr[0]
    for i in pl.range(0, 0):
        ref = arr[i]
    ref.tag = 9
    _test_result = ref.tag


@pl.jit(auto_mutex=False)
def kernel_helper_ref(sel: pl.DT_INT64):
    arr = pl.array(4, type=MergeRec)
    arr[0].tag = 1
    arr[1].tag = 2
    ref = pick_ref(arr, sel)
    ref.tag = 5
    _test_result = ref.tag


@pl.jit(auto_mutex=False)
def kernel_helper_ref_two_roots(sel: pl.DT_INT64):
    first = pl.array(2, type=MergeRec)
    second = pl.array(2, type=MergeRec)
    ref = pick_two_roots(sel, first, second)
    ref.tag = 5
    _test_result = ref.tag


# ---- References to different storage merged across control flow ----


@pl.jit(auto_mutex=False)
def kernel_merge_different_roots(sel: pl.DT_INT64):
    first = pl.array(2, type=MergeRec)
    second = pl.array(2, type=MergeRec)
    first[0].tag = 1
    second[0].tag = 2
    ref = first[0]
    if sel > 0:
        ref = second[0]
    ref.tag = 5
    _test_result = ref.tag


@pl.jit(auto_mutex=False)
def kernel_merge_field_path(sel: pl.DT_INT64):
    outer = MergeOuter(
        left=MergeChild(x=1),
        right=MergeChild(x=2),
        children=[MergeChild(x=3), MergeChild(x=4)],
    )
    ref = outer.left
    if sel > 0:
        ref = outer.right
    ref.x = 5
    _test_result = ref.x


@pl.jit(auto_mutex=False)
def kernel_merge_fresh_and_reference(sel: pl.DT_INT64):
    arr = pl.array(2, type=MergeRec)
    arr[0].tag = 1
    ref = arr[0]
    if sel > 0:
        ref = MergeRec(tag=2)
    ref.tag = 5
    _test_result = ref.tag


def tune_in_place(record, tag):
    record.tag = tag
    return record


@pl.jit(auto_mutex=False)
def kernel_return_argument_storage(out: pl.Tensor[[2], pl.DT_INT64], sel: pl.DT_INT64):
    record = MergeRec(tag=0)
    before = record
    if sel > 1:
        record = tune_in_place(record, sel)
    out[0] = before.tag
    out[1] = record.tag


def make_record(tag):
    return MergeRec(tag=tag)


@pl.jit(auto_mutex=False)
def kernel_return_fresh_storage(out: pl.Tensor[[2], pl.DT_INT64], sel: pl.DT_INT64):
    record = MergeRec(tag=0)
    before = record
    if sel > 1:
        record = make_record(sel)
    record.tag = 7
    out[0] = before.tag
    out[1] = record.tag


@pl.jit(auto_mutex=False)
def kernel_single_pass_loop_storage(out: pl.Tensor[[1], pl.DT_INT64], n: pl.DT_INT64):
    # Every path of the loop breaks, so it runs once and its storage outlives it.
    record = MergeRec(tag=0)
    while True:
        record = MergeRec(tag=n)
        break
    out[0] = record.tag


@pl.jit(auto_mutex=False)
def kernel_loop_carry_if_merge(out: pl.Tensor[[2], pl.DT_INT64], flag: pl.DT_INT64, seed: pl.DT_INT8):
    arr = pl.array(300, type=MergeRec)
    ref = arr[seed]
    for _i in pl.range(0, 2):
        if flag > 0:
            ref = arr[256]
        else:
            ref = arr[257]
    ref.tag = 9
    out[0] = arr[0].tag
    out[1] = arr[256].tag


# ---- Helpers returning aggregates by reference ----


def pick_fresh(sel, base):
    if sel > 0:
        return MergeRec(tag=base)
    return MergeRec(tag=base + 1)


@pl.jit(auto_mutex=False)
def kernel_helper_fresh_return(sel: pl.DT_INT64):
    record = pick_fresh(sel, 1)
    _test_result = record.tag


def pick_local(sel):
    record = MergeRec()
    record.tag = 1
    if sel > 0:
        return record
    return record


@pl.jit(auto_mutex=False)
def kernel_helper_local_return(sel: pl.DT_INT64):
    record = pick_local(sel)
    _test_result = record.tag


def first_local():
    arr = pl.array(4, type=MergeRec)
    arr[0].tag = 1
    return arr[0]


@pl.jit(auto_mutex=False)
def kernel_helper_local_array_element(sel: pl.DT_INT64):
    record = first_local()
    record.tag = 5
    _test_result = record.tag


def make_local_array():
    arr = pl.array(4, type=MergeRec)
    arr[0].tag = 1
    return arr


@pl.jit(auto_mutex=False)
def kernel_helper_local_array(sel: pl.DT_INT64):
    arr = make_local_array()
    _test_result = arr[0].tag


def make_ctor(sel):
    return MergeRec(tag=sel)


@pl.jit(auto_mutex=False)
def kernel_helper_ctor_return(sel: pl.DT_INT64):
    record = make_ctor(sel)
    _test_result = record.tag


def identity_arg(a):
    return a


@pl.jit(auto_mutex=False)
def kernel_helper_arg_return(sel: pl.DT_INT64):
    record = MergeRec(tag=sel)
    out = identity_arg(record)
    out.tag = 5
    _test_result = out.tag


def left_of(outer):
    return outer.left


@pl.jit(auto_mutex=False)
def kernel_helper_field_return(sel: pl.DT_INT64):
    outer = MergeOuter(
        left=MergeChild(x=1),
        right=MergeChild(x=2),
        children=[MergeChild(x=3), MergeChild(x=4)],
    )
    child = left_of(outer)
    child.x = 5
    _test_result = child.x


def element_of(arr, i):
    return arr[i]


@pl.jit(auto_mutex=False)
def kernel_helper_element_return(sel: pl.DT_INT64):
    arr = pl.array(4, type=MergeRec)
    arr[0].tag = 1
    record = element_of(arr, sel)
    record.tag = 5
    _test_result = record.tag


def make_nested_helper(sel):
    return MergeRec(tag=sel)


def outer_nested_helper(sel):
    return make_nested_helper(sel)


@pl.jit(auto_mutex=False)
def kernel_helper_nested_helper(sel: pl.DT_INT64):
    record = outer_nested_helper(sel)
    _test_result = record.tag


@pl.jit(auto_mutex=False)
def kernel_helper_call_in_if(sel: pl.DT_INT64):
    if sel > 0:
        record = make_ctor(sel)
        _test_result = record.tag


@pl.jit(auto_mutex=False)
def kernel_helper_call_in_loop(sel: pl.DT_INT64):
    for _i in pl.range(0, 2):
        record = make_ctor(sel)
        _test_result = record.tag


def keep_or_rebuild(record, sel):
    if sel > 0:
        return record
    return MergeRec(tag=9)


@pl.jit(auto_mutex=False)
def kernel_helper_return_argument_or_fresh(out: pl.Tensor[[1], pl.DT_INT64], sel: pl.DT_INT64):
    record = MergeRec(tag=0)
    record = keep_or_rebuild(record, sel)
    out[0] = record.tag


# ---- Loop-carried and index-dtype merges ----


@pl.jit(auto_mutex=False)
def kernel_index_dtypes_carry(out: pl.Tensor[[1], pl.DT_INT32], i8: pl.DT_INT8):
    arr = pl.array(300, type=MergeRec)
    arr[0].tag = 0
    ref = arr[i8]
    for _i in pl.range(0, 2):
        ref = arr[256]
    ref.tag = 9
    out[0] = arr[256].tag


@pl.jit(auto_mutex=False)
def kernel_loop_carried_nested_if(out: pl.Tensor[[1], pl.DT_INT64], flag: pl.DT_INT64, seed: pl.DT_INT8):
    arr = pl.array(300, type=MergeRec)
    ref = arr[seed]
    for i in pl.range(0, 2):
        if flag > 0:
            if i > 0:
                ref = arr[256]
            else:
                ref = arr[257]
        else:
            ref = arr[258]
    ref.tag = 9
    out[0] = arr[256].tag


@pl.jit(auto_mutex=False)
def kernel_loop_carry_post_if_merge(out: pl.Tensor[[2], pl.DT_INT64], flag: pl.DT_INT64, flag2: pl.DT_INT64,
                                    u1: pl.DT_UINT32, u2: pl.DT_UINT32):
    arr = pl.array(300, type=MergeRec)
    ref = arr[u1]
    for i in pl.range(0, 2):
        if flag > 0:
            ref = arr[u1]
        else:
            ref = arr[u2]
    if flag2 > 0:
        ref = arr[u1]
    ref.tag = 9
    out[0] = arr[0].tag
    out[1] = arr[256].tag


def _pick_mixed(arr, sel, narrow):
    if sel > 0:
        return arr[256]
    return arr[narrow]


@pl.jit(auto_mutex=False)
def kernel_loop_local_storage(out: pl.Tensor[[8], pl.DT_INT64], n: pl.DT_INT64):
    # Storage created in a loop lives for one iteration of it.
    for i in pl.range(n):
        record = MergeRec(tag=i)
        out[i] = record.tag


def make_loop_record(i):
    return MergeRec(tag=i + 1)


@pl.jit(auto_mutex=False)
def kernel_loop_local_helper_storage(out: pl.Tensor[[8], pl.DT_INT64], n: pl.DT_INT64):
    for i in pl.range(n):
        record = make_loop_record(i)
        out[i] = record.tag



@pl.jit(auto_mutex=False)
def kernel_loop_carry_helper_post_if(out: pl.Tensor[[1], pl.DT_INT64], flag: pl.DT_INT64, flag2: pl.DT_INT64,
                                     u1: pl.DT_UINT32, u2: pl.DT_UINT32):
    arr = pl.array(300, type=MergeRec)
    ref = arr[u1]
    for _i in pl.range(0, 2):
        ref = _pick_mixed(arr, flag, u2)
    if flag2 > 0:
        ref = arr[u1]
    ref.tag = 9
    out[0] = arr[u1].tag


@pl.jit(auto_mutex=False)
def kernel_loop_carry_nested_loop_post_if(out: pl.Tensor[[1], pl.DT_INT64], flag: pl.DT_INT64,
                                          flag2: pl.DT_INT64, u1: pl.DT_UINT32, u2: pl.DT_UINT32):
    arr = pl.array(300, type=MergeRec)
    ref = arr[u1]
    for _i in pl.range(0, 2):
        for _j in pl.range(0, 2):
            if flag > 0:
                ref = arr[u1]
            else:
                ref = arr[u2]
        if flag2 > 0:
            ref = arr[u1]
    ref.tag = 9
    out[0] = arr[u1].tag


@pl.jit(auto_mutex=False)
def kernel_loop_carry_uint64_if_merge(out: pl.Tensor[[1], pl.DT_INT64], flag: pl.DT_INT64, wide: pl.DT_UINT64):
    arr = pl.array(300, type=MergeRec)
    ref = arr[wide]
    for _i in pl.range(0, 2):
        if flag > 0:
            ref = arr[256]
        else:
            ref = arr[257]
    ref.tag = 9
    out[0] = arr[256].tag


@pl.jit(auto_mutex=False)
def kernel_uint64_int64_index_branches(out: pl.Tensor[[1], pl.DT_INT64], wide: pl.DT_UINT64, a: pl.DT_INT64):
    arr = pl.array(300, type=MergeRec)
    ref = arr[wide]
    for _i in pl.range(0, 2):
        ref = arr[a]
    ref.tag = 9
    out[0] = arr[a].tag


@pl.jit(auto_mutex=False)
def kernel_if_merge_uint64_int64_indices(out: pl.Tensor[[1], pl.DT_INT64], flag: pl.DT_INT64, wide: pl.DT_UINT64,
                                         a: pl.DT_INT64):
    arr = pl.array(300, type=MergeRec)
    ref = arr[wide]
    if flag > 0:
        ref = arr[a]
    ref.tag = 9
    out[0] = arr[wide].tag


# ---- Value tuples carrying aggregate references returned from an inline helper ----


def make_tuple_state(seed):
    cursor = pl.struct("Cursor", batch=pl.const(0, pl.DT_INT64))
    return pl.make_tuple(cursor=cursor, seed=seed)


def make_tuple_pair(seed):
    first = pl.struct("TupleFirst", tag=seed)
    second = pl.struct("TupleSecond", tag=seed + 1)
    return pl.make_tuple(first=first, second=second)


def make_tuple_nested(seed):
    cursor = pl.struct("NestedTupleCursor", batch=seed)
    return pl.make_tuple(inner=pl.make_tuple(cursor=cursor))


def make_tuple_slot(idx, seed):
    slots = pl.struct_array(2, "TupleSlot", v=0)
    slots[0].v = seed
    return pl.make_tuple(slot=slots[idx], seed=seed)


def pick_tuple(base, sel):
    record = MergeRec(tag=base)
    return record, sel > 0


@pl.jit(auto_mutex=False)
def kernel_helper_tuple_returns(
    out: pl.Tensor[[6], pl.DT_INT64],
    seed: pl.DT_INT64,
    idx: pl.DT_INT64,
    sel: pl.DT_INT64,
):
    state = make_tuple_state(seed)
    out[0] = state.cursor.batch
    pair = make_tuple_pair(seed)
    out[1] = pair.first.tag + pair.second.tag
    nested = make_tuple_nested(seed)
    out[2] = nested.inner.cursor.batch
    slot_state = make_tuple_slot(idx, seed)
    out[3] = slot_state.slot.v
    record, _taken = pick_tuple(1, sel)
    out[4] = record.tag
    if sel > 0:
        dead = make_tuple_state(seed)
        out[5] = dead.cursor.batch


def pick_tuple_two_exits(sel, seed):
    cursor = pl.struct("TwoExitTupleCursor", batch=seed)
    if sel > 0:
        return pl.make_tuple(cursor=cursor)
    return pl.make_tuple(cursor=cursor)


@pl.jit(auto_mutex=False)
def kernel_tuple_reference_two_exits(out: pl.Tensor[[1], pl.DT_INT64], sel: pl.DT_INT64, seed: pl.DT_INT64):
    state = pick_tuple_two_exits(sel, seed)
    out[0] = state.cursor.batch


def make_merge_tuple_state(seed):
    cursor = pl.struct("MergeTupleCursor", batch=seed)
    return pl.make_tuple(cursor=cursor, seed=seed)


@pl.jit(auto_mutex=False)
def kernel_tuple_reference_live_merge(out: pl.Tensor[[1], pl.DT_INT64], sel: pl.DT_INT64, seed: pl.DT_INT64):
    state = make_merge_tuple_state(seed)
    if sel > 0:
        state = make_merge_tuple_state(seed)
    out[0] = state.cursor.batch


_TUPLE_RETURN_CASES = [
    kernel_helper_tuple_returns,
    kernel_tuple_reference_two_exits,
    kernel_tuple_reference_live_merge,
]

_REF_MERGE_CASES = [
    kernel_if_select,
    kernel_if_preserve,
    kernel_captured_index,
    kernel_nested_path,
    kernel_loop_carry,
    kernel_loop_break,
    kernel_loop_continue,
    kernel_zero_trip_loop,
    kernel_helper_ref,
    kernel_helper_ref_two_roots,
    kernel_merge_different_roots,
    kernel_merge_field_path,
    kernel_merge_fresh_and_reference,
    kernel_return_argument_storage,
    kernel_return_fresh_storage,
    kernel_single_pass_loop_storage,
]

# Helper inlining emits an `__inline_*_return_val_0` iter binding that the text
# loader does not rebuild, so the round-trip check covers the non-inline cases.
_REF_ROUNDTRIP_CASES = _REF_MERGE_CASES[:8]

_HELPER_RETURN_CASES = [
    kernel_helper_fresh_return,
    kernel_helper_local_return,
    kernel_helper_local_array_element,
    kernel_helper_local_array,
    kernel_helper_ctor_return,
    kernel_helper_arg_return,
    kernel_helper_field_return,
    kernel_helper_element_return,
    kernel_helper_nested_helper,
    kernel_helper_call_in_if,
    kernel_helper_call_in_loop,
    kernel_helper_return_argument_or_fresh,
]

_LOOP_CARRIED_CASES = [
    kernel_index_dtypes_carry,
    kernel_loop_carry_if_merge,
    kernel_loop_carried_nested_if,
    kernel_loop_carry_post_if_merge,
    kernel_loop_carry_nested_loop_post_if,
    kernel_loop_carry_helper_post_if,
    kernel_loop_carry_uint64_if_merge,
    kernel_uint64_int64_index_branches,
    kernel_if_merge_uint64_int64_indices,
    kernel_loop_local_storage,
    kernel_loop_local_helper_storage,
]


def test_reference_merges_group():
    """If/loop/helper reference merges, one combined dump; the dump round-trips."""
    assert_ir_matches_dump(_combine(_REF_MERGE_CASES), _GOLDEN_DIR / "ref_merges.pypto")
    text = str(_combine(_REF_ROUNDTRIP_CASES))
    assert ir.text_dump(ir.text_load_program(text)) == text


def test_helper_returns_group():
    """Every aggregate-returning helper shape, one combined dump."""
    assert_ir_matches_dump(_combine(_HELPER_RETURN_CASES), _GOLDEN_DIR / "helper_returns.pypto")


def test_loop_carried_merges_group():
    """Loop-carried, post-if and mixed-width index merges stay pointer references."""
    program = _combine(_LOOP_CARRIED_CASES)
    assert_ir_matches_dump(program, _GOLDEN_DIR / "loop_carried.pypto")
    for kernel in (kernel_loop_carry_if_merge, kernel_loop_carry_post_if_merge, kernel_loop_carry_uint64_if_merge):
        text = str(_parse(kernel)[1])
        assert "ptr<struct<MergeRec" in text, kernel.__name__
        assert "__pypto_ref" not in text, kernel.__name__
    assert "ptr.store(ptr.field(" in str(_parse(kernel_loop_carry_post_if_merge)[1])


def test_tuple_returns_group():
    """Value tuples carrying aggregate references: helper returns, two exits and a live merge."""
    assert_ir_matches_dump(_combine(_TUPLE_RETURN_CASES), _GOLDEN_DIR / "tuple_returns.pypto")


def test_in_place_return_preserves_other_if_results():
    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Tensor[[1], pl.DT_INT64], sel: pl.DT_INT64):
        record = MergeRec(tag=0)
        scale = 1
        if sel > 1:
            record = tune_in_place(record, sel)
            scale = 2
        out[0] = record.tag * scale

    _, func = _parse(kernel)
    branch = next(stmt for stmt in func.body.stmts if isinstance(stmt, ir.IfStmt))
    assert len(branch.return_vars) == 1
    assert isinstance(branch.return_vars[0].type, ir.ScalarType)
    for body in (branch.then_body, branch.else_body):
        yielded = body.stmts[-1].value
        assert len(yielded) == 1
        assert isinstance(yielded[0].type, ir.ScalarType)


def test_loop_carries_only_selected_tuple_element():
    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Tensor[[1], pl.DT_INT64], n: pl.DT_INT64):
        record = MergeRec(tag=0)
        for i in pl.range(n):
            pair = (record, MergeRec(tag=i))
            record, _ = pair
        out[0] = record.tag

    _parse(kernel)


def test_physical_pointer_merge_is_untouched():
    @pl.jit(auto_mutex=False)
    def kernel(p: pl.Ptr[pl.DT_UINT8], sel: pl.DT_INT64):
        _ref = p
        if sel > 0:
            _ref = pl.make_ptr(p, dtype=pl.DT_UINT8)
        _test_result = sel

    _program, func = _parse(kernel)
    text = str(func)
    assert "ptr<uint8_t>" in text
    assert "if " in text


def test_merge_rejections():
    """Every invalid merge, helper return and loop-boundary form, one looped rejection test."""

    @pl.jit(auto_mutex=False)
    def loop_carry_with_old_alias(out: pl.Tensor[[8], pl.DT_INT64], n: pl.DT_INT64):
        record = MergeRec(tag=0)
        for i in pl.range(n):
            old = record
            record = MergeRec(tag=i)
            out[i] = old.tag

    @pl.jit(auto_mutex=False)
    def loop_carry_without_old_alias(out: pl.Tensor[[8], pl.DT_INT64]):
        record = MergeRec(tag=0)
        for i in pl.range(8):
            record = MergeRec(tag=i)
            out[i] = record.tag

    @pl.jit(auto_mutex=False)
    def helper_reference_on_continue(out: pl.Tensor[[8], pl.DT_INT64], n: pl.DT_INT64):
        record = MergeRec(tag=0)
        for i in pl.range(n):
            if i > 0:
                record = make_loop_record(i)
                continue
            out[i] = record.tag

    @pl.jit(auto_mutex=False)
    def fresh_reference_on_break(out: pl.Tensor[[1], pl.DT_INT64], n: pl.DT_INT64):
        record = MergeRec(tag=0)
        i = 0
        while i < n:
            if i == 1:
                record = MergeRec(tag=i)
                break
            i += 1
        out[0] = record.tag

    @pl.jit(auto_mutex=False)
    def copy_carried(out: pl.Tensor[[1], pl.DT_INT64], n: pl.DT_INT64):
        record = MergeRec(tag=0)
        for _i in pl.range(n):
            record = pl.copy(record)
        out[0] = record.tag

    def pack(record):
        return pl.make_tuple(record=record, flag=1)

    @pl.jit(auto_mutex=False)
    def tuple_alias_carried(out: pl.Tensor[[1], pl.DT_INT64], n: pl.DT_INT64):
        state = pack(MergeRec(tag=0))
        for i in pl.range(n):
            state = pack(MergeRec(tag=i))
        out[0] = state.record.tag

    @pl.jit(auto_mutex=False)
    def tuple_element_carried(out: pl.Tensor[[1], pl.DT_INT64], n: pl.DT_INT64):
        record = MergeRec(tag=0)
        for i in pl.range(n):
            pair = (record, MergeRec(tag=i))
            _, record = pair
        out[0] = record.tag

    @pl.jit(auto_mutex=False)
    def nested_loop_carry(out: pl.Tensor[[1], pl.DT_INT64], n: pl.DT_INT64):
        record = MergeRec(tag=0)
        for i in pl.range(n):
            local = MergeRec(tag=i)
            candidate = record
            for _j in pl.range(2):
                # On the second inner iteration, candidate points to the outer loop's local.
                record = candidate
                candidate = local
        out[0] = record.tag

    @pl.jit(auto_mutex=False)
    def loop_local_element_carried(out: pl.Tensor[[1], pl.DT_INT64], n: pl.DT_INT64):
        base = pl.array(2, type=MergeRec)
        ref = base[0]
        for _i in pl.range(n):
            local = pl.array(2, type=MergeRec)
            ref = local[0]
        out[0] = ref.tag

    def make_inside_own_loop(n):
        for i in pl.range(n):
            if i == 2:
                return MergeRec(tag=i)
        return MergeRec(tag=0)

    @pl.jit(auto_mutex=False)
    def helper_return_from_own_loop(out: pl.Tensor[[1], pl.DT_INT64], n: pl.DT_INT64):
        record = make_inside_own_loop(n)
        out[0] = record.tag

    @pl.jit(auto_mutex=False)
    def tuple_held_reference(sel: pl.DT_INT64):
        arr = pl.array(2, type=MergeRec)
        bounds = (arr[0], arr[1])
        first = bounds[sel]
        _test_result = first.tag

    def pick_missing(sel, base):
        if sel > 0:
            return MergeRec(tag=base)

    @pl.jit(auto_mutex=False)
    def helper_missing_return(sel: pl.DT_INT64):
        record = pick_missing(sel, 1)
        _test_result = record.tag

    def pick_shadowed_constant(limit):
        LIMIT = limit  # noqa: N806 - the point is that this local shadows the module constant
        if LIMIT:
            return MergeRec(tag=1)

    @pl.jit(auto_mutex=False)
    def helper_shadowed_constant(sel: pl.DT_INT64):
        record = pick_shadowed_constant(sel)
        _test_result = record.tag

    def pick_mixed_aggregate(sel, base):
        if sel > 0:
            return MergeRec(tag=base)
        return base

    @pl.jit(auto_mutex=False)
    def helper_mixed_aggregate_then_scalar(sel: pl.DT_INT64):
        value = pick_mixed_aggregate(sel, 1)
        _test_result = value.tag

    def pick_scalar_first(sel, base):
        if sel > 0:
            return base
        return MergeRec(tag=base)

    @pl.jit(auto_mutex=False)
    def helper_scalar_then_aggregate(sel: pl.DT_INT64):
        value = pick_scalar_first(sel, 1)
        _test_result = value.tag

    def pick_inconsistent(sel, base):
        if sel > 0:
            return MergeRec(tag=base)
        return MergeChild(x=base)

    @pl.jit(auto_mutex=False)
    def helper_inconsistent_aggregate(sel: pl.DT_INT64):
        value = pick_inconsistent(sel, 1)
        _test_result = value.tag

    def make_dead_state(seed):
        cursor = pl.struct("DeadTupleCursor", batch=seed)
        return pl.make_tuple(cursor=cursor, seed=seed)

    @pl.jit(auto_mutex=False)
    def tuple_state_after_one_sided_if(out: pl.Tensor[[1], pl.DT_INT64], sel: pl.DT_INT64, seed: pl.DT_INT64):
        if sel > 0:
            state = make_dead_state(seed)
        out[0] = state.cursor.batch

    def pick_mixed_tuple_value(sel, seed):
        cursor = pl.struct("MixTupleCursor", batch=seed)
        if sel > 0:
            return cursor
        return pl.make_tuple(cursor=cursor)

    @pl.jit(auto_mutex=False)
    def mixed_aggregate_and_tuple_returns(out: pl.Tensor[[1], pl.DT_INT64], sel: pl.DT_INT64, seed: pl.DT_INT64):
        state = pick_mixed_tuple_value(sel, seed)
        out[0] = state.cursor.batch

    def make_tuple_value_state(seed, idx):
        cursor = pl.struct("TupleValueCursor", batch=seed)
        pair = pl.make_tuple(a=pl.make_tuple(cursor=cursor), b=pl.make_tuple(cursor=cursor))
        inner = pair[idx]
        return pl.make_tuple(inner=inner)

    @pl.jit(auto_mutex=False)
    def tuple_reachable_only_through_tuple_value(out: pl.Tensor[[1], pl.DT_INT64], seed: pl.DT_INT64,
                                                 idx: pl.DT_INT64):
        state = make_tuple_value_state(seed, idx)
        out[0] = state.inner.cursor.batch

    _expect_group_errors([
        (loop_carry_with_old_alias, NotSupported, "escapes its iteration"),
        (loop_carry_without_old_alias, NotSupported, "escapes its iteration"),
        (helper_reference_on_continue, NotSupported, "escapes its iteration"),
        (fresh_reference_on_break, NotSupported, "escapes its iteration"),
        (copy_carried, NotSupported, "escapes its iteration"),
        (tuple_alias_carried, NotSupported, "escapes its iteration"),
        (tuple_element_carried, NotSupported, "escapes its iteration"),
        (nested_loop_carry, NotSupported, "escapes its iteration"),
        (loop_local_element_carried, NotSupported, "escapes its iteration"),
        (helper_return_from_own_loop, NotSupported, "escapes its iteration"),
        (tuple_held_reference, NotSupported, "value tuple"),
        (helper_missing_return, InvalidOperation, "may fall through"),
        (helper_shadowed_constant, InvalidOperation, "may fall through"),
        (helper_mixed_aggregate_then_scalar, InvalidType, "non-aggregate"),
        (helper_scalar_then_aggregate, InvalidType, "Cannot mix aggregate"),
        (helper_inconsistent_aggregate, InvalidType, "expects type"),
        (tuple_state_after_one_sided_if, NameNotFound, "potentially undefined variable"),
        (mixed_aggregate_and_tuple_returns, InvalidType, "Cannot mix"),
        (tuple_reachable_only_through_tuple_value, NotSupported, "value tuple"),
    ])
