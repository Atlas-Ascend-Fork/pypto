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

"""Kirin CCE driver options for PyPTO Pro JIT."""

from pypto import pypto_impl

from ..platform import NpuArch

# Only these targets use the CCE driver. Older native builds lack the platform query.
TARGETS = (
    (NpuArch.DAV_5101,)
    if hasattr(pypto_impl, "GetNpuArchSpec") and hasattr(NpuArch, "DAV_5101")
    else ()
)


MIXED_AIV = 1
MEMORY_ARCH_FLAG = "-DREGISTER_BASE"

COMPILE_FLAGS = (
    "-x",
    "cce",
    "--cce-aicore-only",
    "--cce-long-call=true",
    "-fno-jump-tables",
    "-D__LITE_NPU",
    "{mem_arch}",
    "--cce-aicore-arch={npu_arch}",
    "-fPIC",
    "-shared",
    "-O3",
    "-std=c++17",
)

# Keep PTO header warnings out of -Werror while checking generated code strictly.
SYSTEM_INCLUDE_DIRS = {NpuArch.DAV_5101: ("{toolkit_home}/include",)} if TARGETS else {}

# dav-l510 uses the shared LLVM options without stack sizes or a forced kernel_operator.h include.
LLVM_ARCH_ARGS = (
    "-O3",
    "--cce-disable-kernel-global-attr-check",
    "-Wno-parentheses-equality",
    "-Wno-unused-command-line-argument",
    "-Werror",
    "-Wno-cce-compat",
)
