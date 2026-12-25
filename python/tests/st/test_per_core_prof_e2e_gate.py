#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A
# PARTICULAR PURPOSE. See LICENSE in the root of the software repository for the full text of
# the License.
# -----------------------------------------------------------------------------------------------------------
"""E2E per-core prof dump gate (device_launcher.cpp aicore launch epilogue).

PerCoreProfDumpE2EOnly() (the "AICore End-to-End Time" line) must only run when Calendar timing
is needed (calendar_dump / calendar device execution) and the prof buffer is allocated. With
Calendar off, a data-dump-only launch must sync streams without touching per-core counters:
pre-fix it printed the E2E line and computed read addresses from the null prof base.

Each mode runs in a subprocess: the child stdout carries the C-level fprintf output, and the
env var (PYPTO_DATADUMP_ENABLE) is cached statically on the C++ side per process.
"""

import subprocess
import sys
import textwrap

import pytest

_SUBPROCESS_SCRIPT = textwrap.dedent(
    """\
    import os
    import sys

    import torch
    import torch_npu  # noqa: F401 -- registers torch.npu

    import pypto

    mode = sys.argv[1]  # "calendar" | "datadump"
    if mode == "datadump":
        os.environ["PYPTO_DATADUMP_ENABLE"] = "true"

    torch.npu.set_device(int(os.environ.get("TILE_FWK_DEVICE_ID", "0")))


    @pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})
    def fill_kernel(out: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_FP32)):
        pypto.set_vec_tile_shapes(1, 128)
        for row in pypto.loop(0, out.shape[0], 1, name="LOOP_L0", idx_name="row"):
            result = pypto.full([1, 128], 1.0, pypto.DT_FP32)
            pypto.assemble(result, [row, 0], out)

    if mode == "calendar":
        pypto.set_options(runtime_options={"calendar_dump": True})

    out = torch.zeros(64, 128, dtype=torch.float32).npu()
    fill_kernel(out)
    torch.npu.synchronize()
    assert (out.cpu().numpy() == 1.0).all(), out
    print("KERNEL_OK")
    """
)


def _run_child(mode):
    # The child kernel must live in a real file: the pypto frontend reads kernel sources
    # via inspect.getsourcelines, which fails for `python -c` strings (test_onboard_dump.py
    # uses the same temp-file pattern for the same reason).
    import os
    import tempfile

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(_SUBPROCESS_SCRIPT)
        child_path = f.name
    try:
        return subprocess.run(
            [sys.executable, child_path, mode],
            capture_output=True,
            text=True,
            timeout=600,
        )
    finally:
        os.unlink(child_path)


E2E_LINE = "AICore End-to-End Time"


@pytest.mark.parametrize(
    "mode,expect_e2e",
    [
        pytest.param("calendar", True, id="calendar_dump_prints_e2e"),
        pytest.param("datadump", False, id="data_dump_only_no_e2e"),
    ],
)
def test_per_core_prof_e2e_gate(mode, expect_e2e):
    result = _run_child(mode)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "KERNEL_OK" in result.stdout, result.stdout + result.stderr
    has_e2e = E2E_LINE in result.stdout
    assert has_e2e == expect_e2e, (
        f"mode={mode}: E2E line {'missing' if expect_e2e else 'unexpectedly printed'}\n"
        f"stdout tail:\n{result.stdout[-2000:]}"
    )
