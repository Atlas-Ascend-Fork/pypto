# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""UT for normalized logical reference merges (if/loop/helper)."""

from pathlib import Path

from pypto_pro import ir
from pypto_pro._errors import InvalidOperation, NotSupported
import pypto_pro.language as pl
import pytest
from test_common import assert_ir_matches_dump

_GOLDEN_DIR = Path(__file__).with_name("test_struct_merge_ir")


def _parse_program(kernel):
    program, _ = kernel.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    return program


def _parse(kernel):
    program = _parse_program(kernel)
    return program, program.get_function(kernel.__name__)


def _expect_parse_error(kernel, error_type):
    with pytest.raises(error_type) as exc_info:
        _parse(kernel)
    span = exc_info.value.span
    assert span is not None and span["line"] > 0
    return exc_info.value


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


@pl.jit(auto_mutex=False)
def kernel_helper_ref(sel: pl.DT_INT64):
    arr = pl.array(4, type=MergeRec)
    arr[0].tag = 1
    arr[1].tag = 2
    ref = pick_ref(arr, sel)
    ref.tag = 5
    _test_result = ref.tag


def test_if_select():
    assert_ir_matches_dump(_parse_program(kernel_if_select), _GOLDEN_DIR / "if_select.pypto")


def test_if_implicit_else_preserves_original():
    assert_ir_matches_dump(_parse_program(kernel_if_preserve), _GOLDEN_DIR / "if_preserve.pypto")


def test_captured_index_from_mutable_array():
    assert_ir_matches_dump(_parse_program(kernel_captured_index), _GOLDEN_DIR / "captured_index.pypto")


def test_nested_path_selection():
    assert_ir_matches_dump(_parse_program(kernel_nested_path), _GOLDEN_DIR / "nested_path.pypto")


def test_loop_carried_reference():
    assert_ir_matches_dump(_parse_program(kernel_loop_carry), _GOLDEN_DIR / "loop_carry.pypto")


def test_loop_break_reference():
    assert_ir_matches_dump(_parse_program(kernel_loop_break), _GOLDEN_DIR / "loop_break.pypto")


def test_loop_continue_reference():
    @pl.jit(auto_mutex=False)
    def kernel():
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

    program, _ = _parse(kernel)
    assert_ir_matches_dump(program, _GOLDEN_DIR / "loop_continue.pypto")


def test_zero_trip_loop_reference():
    @pl.jit(auto_mutex=False)
    def kernel():
        arr = pl.array(4, type=MergeRec)
        arr[0].tag = 0
        ref = arr[0]
        for i in pl.range(0, 0):
            ref = arr[i]
        ref.tag = 9
        _test_result = ref.tag

    program, _ = _parse(kernel)
    assert_ir_matches_dump(program, _GOLDEN_DIR / "zero_trip_loop.pypto")


def test_helper_caller_owned_reference():
    assert_ir_matches_dump(_parse_program(kernel_helper_ref), _GOLDEN_DIR / "helper_ref.pypto")


def test_merge_ir_round_trips():
    program, _func = _parse(kernel_if_select)
    text = str(program)
    assert ir.text_dump(ir.text_load_program(text)) == text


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


def test_err_different_roots():
    @pl.jit(auto_mutex=False)
    def kernel(sel: pl.DT_INT64):
        first = pl.array(2, type=MergeRec)
        second = pl.array(2, type=MergeRec)
        first[0].tag = 1
        second[0].tag = 2
        ref = first[0]
        if sel > 0:
            ref = second[0]
        ref.tag = 5
        _test_result = ref.tag

    error = _expect_parse_error(kernel, InvalidOperation)
    assert "same allocation root" in str(error)


def test_err_field_path_mismatch():
    @pl.jit(auto_mutex=False)
    def kernel(sel: pl.DT_INT64):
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

    error = _expect_parse_error(kernel, InvalidOperation)
    assert "same allocation root" in str(error)


def test_err_mixed_fresh_and_reference():
    @pl.jit(auto_mutex=False)
    def kernel(sel: pl.DT_INT64):
        arr = pl.array(2, type=MergeRec)
        arr[0].tag = 1
        ref = arr[0]
        if sel > 0:
            ref = MergeRec(tag=2)
        ref.tag = 5
        _test_result = ref.tag

    _expect_parse_error(kernel, InvalidOperation)


def test_err_tuple_held_reference():
    """A struct reference read out of a value tuple is not representable."""

    @pl.jit(auto_mutex=False)
    def kernel(sel: pl.DT_INT64):
        arr = pl.array(2, type=MergeRec)
        bounds = (arr[0], arr[1])
        first = bounds[sel]
        _test_result = first.tag

    error = _expect_parse_error(kernel, NotSupported)
    assert "value tuple" in str(error)


def test_err_fresh_struct_helper_return_merge():
    """A helper returning a freshly constructed struct from two exits is a different-root merge."""

    def pick(sel, base):
        if sel > 0:
            return MergeRec(tag=base)
        return MergeRec(tag=base + 1)

    @pl.jit(auto_mutex=False)
    def kernel(sel: pl.DT_INT64):
        record = pick(sel, 1)
        _test_result = record.tag

    error = _expect_parse_error(kernel, InvalidOperation)
    assert "same allocation root" in str(error)


def test_err_helper_shared_fresh_struct_escapes_loop_scope():
    """A helper returning one fresh struct from both exits must not leak its storage."""

    def pick(sel):
        record = MergeRec()
        record.tag = 1
        if sel > 0:
            return record
        return record

    @pl.jit(auto_mutex=False)
    def kernel(sel: pl.DT_INT64):
        record = pick(sel)
        _test_result = record.tag

    error = _expect_parse_error(kernel, NotSupported)
    assert "escapes the scope" in str(error)


def test_err_struct_in_returned_tuple():
    """A helper returning a struct inside a value tuple is rejected when the tuple is unpacked."""

    def pick(sel, base):
        if sel > 0:
            return MergeRec(tag=base), True
        return MergeRec(tag=base + 1), False

    @pl.jit(auto_mutex=False)
    def kernel(sel: pl.DT_INT64):
        record, _taken = pick(sel, 1)
        _test_result = record.tag

    error = _expect_parse_error(kernel, NotSupported)
    assert "value tuple" in str(error)


def test_index_dtypes_do_not_need_a_common_carry_type():
    """A merged reference is a pointer; branch indices keep their own dtypes."""

    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Tensor[[1], pl.DT_INT32], i8: pl.DT_INT8):
        arr = pl.array(300, type=MergeRec)
        arr[0].tag = 0
        ref = arr[i8]
        for _i in pl.range(0, 2):
            ref = arr[256]
        ref.tag = 9
        out[0] = arr[256].tag

    program, _ = _parse(kernel)
    assert_ir_matches_dump(program, _GOLDEN_DIR / "index_dtypes_carry.pypto")


def test_loop_carried_if_merge_keeps_pointer_reference():
    program, func = _parse(kernel_loop_carry_if_merge)
    text = str(func)
    assert "ptr<struct<MergeRec" in text
    assert "__pypto_ref" not in text
    assert_ir_matches_dump(program, _GOLDEN_DIR / "loop_carry_if_merge.pypto")


def test_loop_carried_nested_if_merge_keeps_pointer_reference():
    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Tensor[[1], pl.DT_INT64], flag: pl.DT_INT64, seed: pl.DT_INT8):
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

    program, _ = _parse(kernel)
    assert_ir_matches_dump(program, _GOLDEN_DIR / "loop_carried_nested_if_merge.pypto")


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


def test_loop_carried_post_if_merge_keeps_pointer_reference():
    program, func = _parse(kernel_loop_carry_post_if_merge)
    text = str(func)
    assert "ptr<struct<MergeRec" in text
    assert "ptr.store(ptr.field(" in text
    assert "__pypto_ref" not in text
    assert_ir_matches_dump(program, _GOLDEN_DIR / "loop_carry_post_if_merge.pypto")


def test_post_if_merge_ir_round_trips():
    program, _func = _parse(kernel_loop_carry_post_if_merge)
    text = str(program)
    assert ir.text_dump(ir.text_load_program(text)) == text


def test_loop_carried_helper_post_if_merge_keeps_pointer_reference():
    program, _ = _parse(kernel_loop_carry_helper_post_if)
    assert_ir_matches_dump(program, _GOLDEN_DIR / "loop_carry_helper_post_if.pypto")


def test_loop_carried_nested_loop_post_if_merge_keeps_pointer_reference():
    program, _ = _parse(kernel_loop_carry_nested_loop_post_if)
    assert_ir_matches_dump(program, _GOLDEN_DIR / "loop_carry_nested_loop_post_if.pypto")


def test_loop_carried_uint64_seed_and_int64_if_merge():
    program, func = _parse(kernel_loop_carry_uint64_if_merge)
    text = str(func)
    assert "ptr<struct<MergeRec" in text
    assert "__pypto_ref" not in text
    assert_ir_matches_dump(program, _GOLDEN_DIR / "loop_carry_uint64_if_merge.pypto")


def test_uint64_and_int64_index_branches_parse():
    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Tensor[[1], pl.DT_INT64], wide: pl.DT_UINT64, a: pl.DT_INT64):
        arr = pl.array(300, type=MergeRec)
        ref = arr[wide]
        for _i in pl.range(0, 2):
            ref = arr[a]
        ref.tag = 9
        out[0] = arr[a].tag

    program, _ = _parse(kernel)
    assert_ir_matches_dump(program, _GOLDEN_DIR / "uint64_int64_index_branches.pypto")


def test_if_merge_uint64_and_int64_indices_parse():
    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Tensor[[1], pl.DT_INT64], flag: pl.DT_INT64, wide: pl.DT_UINT64, a: pl.DT_INT64):
        arr = pl.array(300, type=MergeRec)
        ref = arr[wide]
        if flag > 0:
            ref = arr[a]
        ref.tag = 9
        out[0] = arr[wide].tag

    program, _ = _parse(kernel)
    assert_ir_matches_dump(program, _GOLDEN_DIR / "if_merge_uint64_int64_indices.pypto")
