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
"""Type-valued op attributes: construction, text round-trip, equality and hash."""

from pypto_pro import ir


def _call(type_):
    return ir.Call("test.op", [], {"type": type_}, ir.Span.unknown())


def test_type_attr_text_roundtrip():
    array_type = ir.ArrayType(ir.ScalarType(ir.INT32), 4)
    call = _call(array_type)
    assert call.kwargs["type"] == array_type
    # The generic attribute reader must expose type-valued kwargs too.
    assert ir.get_attributes(call)["type"] == array_type

    text = ir.text_dump(call)
    assert text == "test.op(type=array<int32_t, 4>)"

    loaded = ir.text_load_expr(text)
    assert ir.text_dump(loaded) == text
    assert ir.structural_equal(call, loaded, enable_auto_mapping=False)


def test_struct_type_attr_text_dump():
    struct_type = ir.StructType("UtAttr", [ir.StructField("x", ir.ScalarType(ir.INT32))])
    text = ir.text_dump(_call(struct_type))
    # Struct references carry only the name; declarations live in program dumps.
    assert text == "test.op(type=struct<UtAttr>)"


def test_tuple_type_attr_text_roundtrip():
    tuple_type = ir.TupleType([ir.ScalarType(ir.INT32), ir.ScalarType(ir.FP32)])
    call = _call(tuple_type)
    assert call.kwargs["type"] == tuple_type
    text = ir.text_dump(call)
    assert text == "test.op(type=tuple<int32_t, float>)"
    loaded = ir.text_load_expr(text)
    assert ir.text_dump(loaded) == text
    assert ir.structural_equal(call, loaded, enable_auto_mapping=False)


def test_type_attr_equality_and_hash():
    lhs = _call(ir.ArrayType(ir.ScalarType(ir.INT32), 4))
    rhs = _call(ir.ArrayType(ir.ScalarType(ir.INT32), 4))
    other = _call(ir.ArrayType(ir.ScalarType(ir.INT32), 5))
    assert ir.structural_equal(lhs, rhs, enable_auto_mapping=False)
    assert not ir.structural_equal(lhs, other, enable_auto_mapping=False)
    assert ir.structural_hash(lhs) == ir.structural_hash(rhs)
    assert ir.structural_hash(lhs) != ir.structural_hash(other)


def test_type_attr_as_python_uses_text_dump():
    call = _call(ir.ArrayType(ir.ScalarType(ir.INT32), 4))
    assert call.as_python() == "test.op(type=array<int32_t, 4>)"
    assert call.as_python(prefix="ignored") == ir.text_dump(call)
