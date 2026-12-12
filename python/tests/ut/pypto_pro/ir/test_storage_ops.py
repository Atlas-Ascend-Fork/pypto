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
# ruff: noqa: E501
"""UT for kernel-local logical storage ops: typing, text round-trip and validation."""

from pypto_pro import ir
from pypto_pro.ir import IRBuilder
from pypto_pro.ir.op import local
import pytest


def _segment():
    return ir.StructType(
        "Segment",
        [
            ir.StructField("src", ir.ScalarType(ir.INT64)),
            ir.StructField("flags", ir.ArrayType(ir.ScalarType(ir.UINT32), 8)),
        ],
    )


def _int(value, dtype=ir.INT64):
    return ir.ConstInt(value, dtype, ir.Span.unknown())


def test_storage_ops_function_roundtrip():
    segment = _segment()
    ib = IRBuilder()
    with ib.function("storage") as f:
        arena = ib.let("arena", local.alloc(ir.ArrayType(segment, 4)))
        slot = ib.let("slot", local.index(arena, _int(2)))
        flags = ib.let("flags", local.field(slot, "flags"))
        elem = ib.let("elem", local.index(flags, _int(0)))
        ib.let("value", local.load(elem))
        ib.assign([], local.store(elem, _int(7, ir.UINT32)))
        scratch = ib.let("scratch", local.alloc(segment))
        ib.assign([], local.copy(scratch, slot))

    expected_function = """function storage incast() outcast() #entry(false) #type(pro) {
    ptr<array<struct<Segment>, 4>, Local> %arena_0 = local.alloc(type=array<struct<Segment>, 4>);
    ptr<struct<Segment>, Local> %slot_0 = ptr.index(%arena_0, 2);
    ptr<array<uint32_t, 8>, Local> %flags_0 = ptr.field(%slot_0, field=flags);
    ptr<uint32_t, Local> %elem_0 = ptr.index(%flags_0, 0);
    uint32_t %value_0 = ptr.load(%elem_0);
    ptr.store(%elem_0, 7);
    ptr<struct<Segment>, Local> %scratch_0 = local.alloc(type=struct<Segment>);
    ptr.copy(%scratch_0, %slot_0);
}"""
    text = ir.text_dump(f.get_result())
    assert text == expected_function

    indented_function = "\n".join("    " + line for line in expected_function.splitlines())
    expected_program = ("program #entry() {\n"
                        "    struct<Segment> {\n"
                        "        int64_t src;\n"
                        "        array<uint32_t, 8> flags;\n"
                        "    }\n"
                        "\n" + indented_function + "\n}")
    program = ir.Program([f.get_result()], "main", ir.Span.unknown())
    program_text = ir.text_dump(program)
    assert program_text == expected_program
    assert ir.text_dump(ir.text_load_program(program_text)) == program_text


def test_program_declares_structs_once_for_all_functions():
    text = """program #entry() {
    struct<S> {
        int32_t x;
    }

    function first incast() outcast() #entry(false) #type(pro) {
        ptr<struct<S>> %a_0 = local.alloc(type=struct<S>);
    }
    function second incast() outcast() #entry(false) #type(pro) {
        ptr<struct<S>> %b_0 = local.alloc(type=struct<S>);
    }
}"""
    dumped = ir.text_dump(ir.text_load_program(text))
    assert dumped.count("struct<S> {") == 1
    assert ir.text_dump(ir.text_load_program(dumped)) == dumped


def test_text_load_rejects_conflicting_struct_declarations():
    text = """program #entry() {
    struct<S> {
        int32_t x;
    }
    struct<S> {
        float x;
    }

    function one incast() outcast() #entry(false) #type(pro) {
        ptr<struct<S>> %a_0 = local.alloc(type=struct<S>);
    }
}"""
    with pytest.raises(RuntimeError, match="Conflicting schema for struct 'S'"):
        ir.text_load_program(text)


def test_local_alloc_equality_uses_type_attr():
    first = local.alloc(ir.ArrayType(ir.ScalarType(ir.INT32), 4))
    same = local.alloc(ir.ArrayType(ir.ScalarType(ir.INT32), 4))
    other = local.alloc(ir.ArrayType(ir.ScalarType(ir.INT32), 5))
    assert ir.structural_equal(first, same, enable_auto_mapping=False)
    assert not ir.structural_equal(first, other, enable_auto_mapping=False)
    assert ir.structural_hash(first) == ir.structural_hash(same)
    assert ir.structural_hash(first) != ir.structural_hash(other)


def test_local_alloc_checks():
    with pytest.raises(ValueError, match="Missing kwarg: type"):
        ir.create_op_call("local.alloc", [], {}, ir.Span.unknown())
    with pytest.raises(RuntimeError, match="local.alloc type must be a storable struct or array type"):
        local.alloc(ir.ScalarType(ir.INT32))
    with pytest.raises(RuntimeError, match="local.alloc type must be a storable struct or array type"):
        local.alloc(ir.TensorType([4], ir.INT32))


def test_ptr_field_checks():
    with pytest.raises(RuntimeError, match="has no field 'missing'"):
        local.field(local.alloc(_segment()), "missing")
    with pytest.raises(RuntimeError, match="requires base to point at a StructType"):
        local.field(local.alloc(ir.ArrayType(ir.ScalarType(ir.INT32), 4)), "x")


def test_ptr_index_checks():
    arena = local.alloc(ir.ArrayType(ir.ScalarType(ir.INT32), 4))
    with pytest.raises(RuntimeError, match="out of bounds"):
        local.index(arena, _int(4))
    with pytest.raises(RuntimeError, match="integer scalar"):
        local.index(arena, ir.ConstFloat(1.0, ir.FP32, ir.Span.unknown()))
    with pytest.raises(RuntimeError, match="requires base to point at an ArrayType"):
        local.index(local.alloc(_segment()), _int(0))


def test_ptr_load_store_checks():
    arena = local.alloc(ir.ArrayType(ir.ScalarType(ir.INT32), 4))
    elem = local.index(arena, _int(0))
    with pytest.raises(RuntimeError, match="scalar pointee"):
        local.load(arena)
    with pytest.raises(RuntimeError, match="scalar pointee"):
        local.store(arena, _int(1))
    with pytest.raises(RuntimeError, match="does not match pointee dtype"):
        local.store(elem, _int(1, ir.UINT32))


def test_ptr_copy_checks():
    segment = _segment()
    other = ir.StructType(
        "Other",
        [
            ir.StructField("src", ir.ScalarType(ir.INT64)),
            ir.StructField("flags", ir.ArrayType(ir.ScalarType(ir.UINT32), 8)),
        ],
    )
    elem = local.index(local.alloc(ir.ArrayType(ir.ScalarType(ir.INT32), 4)), _int(0))
    with pytest.raises(RuntimeError, match="requires an aggregate dst"):
        local.copy(elem, elem)
    with pytest.raises(RuntimeError, match="identical dst and src types"):
        local.copy(local.alloc(other), local.alloc(segment))
    with pytest.raises(RuntimeError, match="identical dst and src types"):
        local.copy(local.alloc(ir.ArrayType(segment, 4)), local.alloc(segment))
