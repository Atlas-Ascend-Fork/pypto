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
"""Compile-time debug output for AI Core kernels."""
import importlib

import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
import pytest

jit = importlib.import_module("pypto_pro.runtime.jit")


def _make_debug_kernel(enabled):
    @pl.jit(arch="3510", auto_mutex=False, compile_timeout=30, enable_debug_print=enabled)
    def probe(out: pl.Tensor[[1, 8], pl.DT_INT32]):
        with pl.section_vector():
            tile = pl.make_tile(
                pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=0,
            )
            pl.load(tile, out, [0, 0])
            pl.printf("COMPILE_DEBUG_MARKER\n", loc=True)
            pl.dump_data(out, flag="GM_DUMP_MARKER", loc=True)
            pl.dump_data(tile, flag="UB_DUMP_MARKER", loc=True)
            pl.store(out, tile, [0, 0])
    return probe


@pytest.mark.parametrize("enabled,expected", [(None, True), (True, True), (False, False)])
def test_shared_codegen_tracks_debug_output_without_changing_abi(tmp_path, enabled, expected):
    cg = jit._codegen(jit._parse_ir(_make_debug_kernel(enabled), NpuArch.DAV_3510, build_dir=str(tmp_path)))
    assert cg.needs_print_debug is expected
    # Debug control must not add parameters; generated variable names are internal.
    assert [(typ, is_ptr) for typ, _, is_ptr in cg.entry_params] == [("int32_t", True)]


@pytest.mark.parametrize("value", [0, 1, "false"])
def test_debug_option_requires_bool_or_none(value):
    with pytest.raises(TypeError, match="enable_debug_print must be a bool or None"):
        pl.jit(enable_debug_print=value)


@pytest.mark.parametrize("value", [True, False])
def test_aicpu_rejects_debug_option(value):
    with pytest.raises(NotImplementedError, match="enable_debug_print"):
        pl.jit(mode="aicpu_kernel", enable_debug_print=value)
