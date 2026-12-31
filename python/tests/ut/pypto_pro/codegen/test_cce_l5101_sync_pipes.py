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

"""DAV_5101 (kirin9050) flag-based synchronization.

kirin9050 keeps cube and vector inside one SU, so there is no cross-core handshake, and a macro
instruction's result is consumed by the MTE3 store of L1->OUT (kirin has no hardware unit_flag).
The 3510 tables forbid that edge; 5101 must accept it.
"""

from pypto_pro._errors import NotSupported
import pypto_pro.language as pl
import pytest


def _codegen(arch, set_pipe, wait_pipe) -> str:
    import tempfile

    from pypto_pro.runtime.jit import _codegen as generate
    from pypto_pro.runtime.jit import _parse_ir
    from pypto_pro.runtime.platform import normalize_arch

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor([64, 64], pl.DT_FP16), out: pl.Tensor([64, 64], pl.DT_FP16, pl.Output)):
        with pl.section_cube():
            tile = pl.make_tile(
                pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat), addr=0
            )
            pl.load(tile, a, [0, 0])
            pl.system.sync_src(set_pipe=set_pipe, wait_pipe=wait_pipe, event_id=0)
            pl.system.sync_dst(set_pipe=set_pipe, wait_pipe=wait_pipe, event_id=0)
            pl.store(out, tile, [0, 0])

    with tempfile.TemporaryDirectory() as build_dir:
        return generate(_parse_ir(main, normalize_arch(arch), build_dir=build_dir)).content


def test_l5101_syncs_macro_result_into_the_mte3_store(monkeypatch):
    """L1->OUT is an MTE3 store on kirin9050, so M -> MTE3 must be expressible."""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    source = _codegen("5101", pl.PipeType.M, pl.PipeType.MTE3)
    assert "set_flag(PIPE_M, PIPE_MTE3, (event_t)0);" in source
    assert "wait_flag(PIPE_M, PIPE_MTE3, (event_t)0);" in source


def test_a5_keeps_rejecting_macro_result_into_an_mte3_store(monkeypatch):
    """The kirin9050 relaxation must not leak into the 3510 tables."""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")
    with pytest.raises(NotSupported, match="unsupported synchronization path on AIC"):
        _codegen("3510", pl.PipeType.M, pl.PipeType.MTE3)
