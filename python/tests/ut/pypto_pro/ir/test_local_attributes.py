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
"""Local Tile attribute serialization and integer-list binding contracts."""

from pathlib import Path

from pypto_pro import ir
import pytest


def test_local_attribute_roundtrip():
    text = (Path(__file__).with_suffix("") / "local_attributes.pypto").read_text()
    function = ir.text_load_function(text)
    assert ir.get_attributes(function)["local"] == [0, 2]
    assert not function.has_attr("output")
    assert ir.text_dump(function).rstrip("\n") == text.rstrip("\n")
    restored = ir.text_load_function(ir.text_dump(function))
    assert ir.structural_equal(function, restored)
    assert ir.structural_hash(function) == ir.structural_hash(restored)


@pytest.mark.parametrize("value", ["0", "[0, 1.5]", '["dst"]', "true"])
def test_local_attribute_rejects_non_integer_list(value):
    text = f"function invalid_local incast() outcast() #entry(false) #local({value}) #type(SimdTileVF) {{ return; }}"
    with pytest.raises(RuntimeError, match="local must be an integer list"):
        ir.text_load_function(text)


@pytest.mark.parametrize("value", [-(1 << 63), -(1 << 31) - 1, 1 << 31, (1 << 63) - 1])
def test_function_integer_list_attributes_preserve_int64(value):
    span = ir.Span.unknown()
    function = ir.Function("metadata", [], [], ir.SeqStmts(span), span, attrs={"ids": [value]})
    assert ir.get_attributes(function)["ids"] == [value]
