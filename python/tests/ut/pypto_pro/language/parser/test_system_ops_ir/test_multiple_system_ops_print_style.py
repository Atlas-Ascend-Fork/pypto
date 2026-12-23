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
"""Extracted from test_system_ops.py: test_multiple_system_ops_print_style.

The sibling ``.pypto`` file holds the IR produced by ``str(<ir.Function>)``.
"""

from pathlib import Path

from pypto_pro import ir
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program


def test_multiple_system_ops_print_style():
    """Test unified printing with multiple system ops in a single function."""

    @pl.jit(auto_mutex=False)
    def main(x: pl.Tensor[[64], pl.DT_FP32]):
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
        pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=0)
        pl.system.bar_all()
        _test_result = x

    main_program = parse_target_program(main, ir.SectionKind.Vector).program
    main = main_program.get_function(main.__name__)

    printed = str(main)
    golden = Path(__file__).with_suffix(".pypto").read_text(encoding="utf-8")
    assert printed.rstrip("\n") == golden.rstrip("\n")
