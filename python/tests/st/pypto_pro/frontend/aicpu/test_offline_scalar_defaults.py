# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile an offline AICPU adapter with non-finite FP32 scalar defaults."""

import os
from pathlib import Path
import platform
import subprocess

import pypto_pro.language as pl
from pypto_pro.runtime.opc.aclnn_aicpu_codegen import prepare_aicpu_kernel_sources
import pytest


@pl.jit(mode="aicpu_kernel")
def write_scalar_defaults(
    out: pl.Tensor[[3], pl.DT_FP32, pl.Output],
    nan_value: pl.DT_FP32 = float("nan"),
    pos_inf: pl.DT_FP32 = float("inf"),
    neg_inf: pl.DT_FP32 = float("-inf"),
):
    pl.setval(out, 0, nan_value)
    pl.setval(out, 1, pos_inf)
    pl.setval(out, 2, neg_inf)


@pytest.fixture
def aicpu_cxx():
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home:
        pytest.skip("ASCEND_HOME_PATH is required to compile an offline AICPU adapter")
    toolkit = Path(home)
    for hcc in (toolkit / "toolkit/toolchain/hcc", toolkit / "tools/hcc"):
        compiler = hcc / "bin/aarch64-target-linux-gnu-g++"
        if compiler.is_file():
            break
    else:
        pytest.skip("CANN AICPU cross-compiler is unavailable")

    include_dirs = (
        "include", "include/external", "include/aicpu", "include/aicpu/context/common",
        "pkg_inc/aicpu", "pkg_inc/aicpu/common", "pkg_inc/aicpu/cpu_kernels",
        "pkg_inc/aicpu/aicpu_schedule", "pkg_inc/aicpu/queue_schedule", "pkg_inc/aicpu/tsd",
    )
    roots = (toolkit, toolkit / f"{platform.machine()}-linux")
    return [str(compiler), "-std=c++17", *(f"-I{root / inc}" for root in roots for inc in include_dirs)]


@pytest.mark.soc("950")
@pytest.mark.skip_jit_discovery(reason="compiles the offline CpuKernel adapter")
def test_compile_nonfinite_fp32_defaults(tmp_path, aicpu_cxx):
    sources = prepare_aicpu_kernel_sources(__file__, out_dir=str(tmp_path))
    subprocess.run([*aicpu_cxx, "-c", sources.kernel_cpp_path, "-o", tmp_path / "kernel.o"], check=True)
