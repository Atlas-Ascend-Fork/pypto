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
"""UCG codegen tests for IR containing token values built with the IR builder."""

import importlib.util
from pathlib import Path

import pytest

from pypto.pypto_impl import codegen

DATA = Path(__file__).with_name("test_ucg_token_data")
GENERATORS = {
    "func": codegen.ucg_function,
    "prog": codegen.ucg_program,
    "stmt": codegen.ucg_stmt,
}


def _load_build(path):
    spec = importlib.util.spec_from_file_location(path.stem.replace(".", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build


CASES = {}
for _path in sorted(DATA.glob("*.py")):
    _kind, _, _ = _path.stem.partition(".")
    assert _kind in GENERATORS, f"Unknown UCG token case prefix: {_path.name}"
    CASES[_path.stem] = (_kind, _load_build(_path))


@pytest.mark.parametrize("case", sorted(CASES))
def test_ucg_token(case):
    kind, build = CASES[case]
    node = build()
    expected_ir = (DATA / f"{case}.pypto").read_text(encoding="utf-8")
    assert str(node).rstrip() == expected_ir.rstrip()

    expected_codegen = (DATA / f"{case}.pypto.ucg.cce").read_text(encoding="utf-8")
    assert GENERATORS[kind](node).rstrip() == expected_codegen.rstrip()
