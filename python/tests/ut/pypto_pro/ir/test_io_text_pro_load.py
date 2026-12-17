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
"""pypto_pro text load: calls, kwargs, mutex_tile, restored value types and dynamic shape symbols."""

from pathlib import Path

from pypto.pypto_impl import ir

_DIR = Path(__file__).parent


def _load(name):
    text = (_DIR / name).read_text(encoding="utf-8")
    return ir.text_load_function(text), text


def test_pro_text_roundtrip():
    func, text = _load("test_io_text_pro_load.pypto")
    assert str(func).rstrip("\n") == text.rstrip("\n")
    value = func.body.stmts[0].value
    assert isinstance(value, ir.Call) and value.name == "block.make_mutex_tile"


def test_pro_value_types_are_restored():
    func, text = _load("test_io_text_pro_values.pypto")
    assert str(func).rstrip("\n") == text.rstrip("\n")
    body = func.body.stmts
    kwargs = body[0].value.kwargs
    assert kwargs["dtype"] == ir.DataType.INT64
    assert kwargs["target_memory"] == ir.MemorySpace.Vec
    assert kwargs["dims"] == [1, 2, 3]
    assert kwargs["callee"] == "bar"
    assert kwargs["name"] == "Baz"
    assert kwargs["field"] == "cursor"
    assert kwargs["fields"] == ["a", "b"]


def test_pro_float_constant_loads_as_fp32():
    func, text = _load("test_io_text_pro_values.pypto")
    consts = [stmt.value for stmt in func.body.stmts[1:]]
    assert all(isinstance(const, ir.ConstFloat) and const.dtype == ir.DataType.FP32 for const in consts)
    expected = [1.5, 0.1, 123456.789, 0.001234567890123456, 1.0000000000000002, 1e-08, 1000.0]
    assert [const.value for const in consts] == expected
    assert str(func).rstrip("\n") == text.rstrip("\n")
