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
"""Each kernel selects diagnostics at compile time and reuses its loaded binary."""
import ctypes
import importlib
import os
import re
import time
from unittest.mock import Mock

import pypto_pro.language as pl
import pytest
import torch


def _make_kernels(enabled):
    @pl.jit(enable_debug_print=enabled, name="compile_debug_on" if enabled else "compile_debug_off")
    def compile_debug_kernel(
        inp: pl.Tensor[[1, 8], pl.DT_INT32], out: pl.Tensor[[1, 8], pl.DT_INT32], phase: pl.DT_INT32,
    ):
        with pl.section_vector():
            if pl.get_subblock_idx() == 0:
                for i in pl.range(0, 8):
                    out[0, i] = inp[0, i]
                pl.printf("PYPTO_COMPILE_PRINTF_MARKER phase=%d\n", phase)
                pl.dump_data(out, flag="PYPTO_COMPILE_DUMP_MARKER", loc=True)
                pl.printf("PYPTO_COMPILE_END_MARKER phase=%d\n", phase)
                pl.pto_assert(phase < 0, "PYPTO_ASSERT_RETAINED phase=%d\n", phase)

    @pl.jit(auto_mutex=True, enable_debug_print=enabled,
            name="compile_debug_tile_on" if enabled else "compile_debug_tile_off")
    def compile_debug_tile_kernel(
        inp: pl.Tensor[[1, 8], pl.DT_INT32], out: pl.Tensor[[1, 8], pl.DT_INT32], phase: pl.DT_INT32,
    ):
        tile_type = pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
        tiles = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0])
        with pl.section_vector():
            tile = tiles.current()
            pl.load(tile, inp, [0, 0])
            if pl.get_subblock_idx() == 0:
                pl.printf("PYPTO_COMPILE_PRINTF_MARKER phase=%d\n", phase)
                pl.dump_data(tile, flag="PYPTO_COMPILE_DUMP_MARKER", loc=True)
                pl.printf("PYPTO_COMPILE_END_MARKER phase=%d\n", phase)
                pl.store(out, tile, [0, 0])
                pl.pto_assert(phase < 0, "PYPTO_ASSERT_RETAINED phase=%d\n", phase)
    return compile_debug_kernel, compile_debug_tile_kernel


def _dump_values(output):
    # These distinctive input values occur only in dump data, not printf or metadata.
    return [int(value) for value in re.findall(r"\b31415[0-7]\b", output)]


def _has_debug_output(output):
    return ("PYPTO_COMPILE_" in output or "[dump_tensor]" in output
            or "[dump_tile]" in output or bool(_dump_values(output)))


def _read_debug_output(capfd, phase, enabled, dump_kind):
    # Allow for buffered native stdio and delayed Host-side print consumption
    # after device synchronization. A flag alone does not prove the dump completed.
    flush = ctypes.CDLL(None).fflush
    flush.argtypes = [ctypes.c_void_p]
    flush.restype = ctypes.c_int
    deadline = time.monotonic() + 10
    assert_marker = f"PYPTO_ASSERT_RETAINED phase={phase}"
    output = ""
    while True:
        flush(None)
        captured = capfd.readouterr()
        output += captured.out + captured.err
        if not enabled and _has_debug_output(output):
            return output
        if assert_marker in output:
            if not enabled:
                return output
            if (f"PYPTO_COMPILE_END_MARKER phase={phase}" in output
                    and dump_kind in output and len(_dump_values(output)) >= 8):
                return output
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return output
        time.sleep(min(0.05, remaining))


@pytest.mark.soc("950", "960")
@pytest.mark.skip_jit_discovery(reason="Requires device output during the test")
@pytest.mark.parametrize("tile", [False, True])
def test_device_debug_is_per_kernel(monkeypatch, capfd, tile):
    monkeypatch.delenv("ASCEND_DUMP_PATH", raising=False)
    jit = importlib.import_module("pypto_pro.runtime.jit")
    build = Mock(wraps=jit._build_jit_so)
    monkeypatch.setattr(jit, "_build_jit_so", build)
    kernels = {enabled: _make_kernels(enabled)[int(tile)] for enabled in (True, False)}
    dump_kind = "[dump_tile]" if tile else "[dump_tensor]"
    torch.npu.set_device(int(os.environ.get("TILE_FWK_DEVICE_ID", "0")))
    inp = torch.arange(314150, 314158, dtype=torch.int32, device="npu").reshape(1, 8)
    out = torch.zeros_like(inp)
    for phase, printing in enumerate((True, False, True, False)):
        kernel = kernels[printing]
        out.zero_()
        kernel[1](inp, out, phase)
        torch.npu.synchronize()
        output = _read_debug_output(capfd, phase, printing, dump_kind)
        details = f"phase={phase}, enable_debug_print={printing}, captured={output!r}"
        assert f"PYPTO_ASSERT_RETAINED phase={phase}" in output, details
        expected_phases = [str(phase)] if printing else []
        assert re.findall(r"PYPTO_COMPILE_PRINTF_MARKER phase=(\d+)", output) == expected_phases, details
        assert re.findall(r"PYPTO_COMPILE_END_MARKER phase=(\d+)", output) == expected_phases, details
        assert ("PYPTO_COMPILE_DUMP_MARKER" in output) == printing, details
        assert (dump_kind in output) == printing, details
        assert _dump_values(output) == (list(range(314150, 314158)) if printing else []), details
        if not printing:
            assert not _has_debug_output(output), details
        assert build.call_count == min(phase + 1, 2)
        torch.testing.assert_close(out, inp)
