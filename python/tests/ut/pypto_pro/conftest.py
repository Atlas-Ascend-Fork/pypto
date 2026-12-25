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
"""Shared fixtures for unit tests."""

from __future__ import annotations

import ctypes
from pathlib import Path
import re
import subprocess

import pytest


@pytest.fixture(scope="session")
def _simd_test_libs(tmp_path_factory):
    """Exercise the real dlopen/dlsym path with both generated SIMD signatures."""
    root = tmp_path_factory.mktemp("simd_launch")
    libs = {}

    def build(arity):
        if arity not in libs:
            params = "uint32_t blocks, void *stream" + (", uint64_t *args" if arity == 3 else "")
            args = "blocks, stream" + (", args" if arity == 3 else "")
            source = (
                "#include <stdint.h>\n"
                'extern "C" {\n'
                f"int64_t (*record_launch)({params});\n"
                f"int64_t call_kernel({params}) {{ return record_launch({args}); }}\n"
                "}\n"
            )
            path = root / f"test_launch_{len(libs)}.so"
            subprocess.run(["c++", "-std=c++17", "-shared", "-fPIC", "-x", "c++", "-", "-o", str(path)],
                           input=source, text=True, check=True)
            libs[arity] = ctypes.CDLL(str(path))
        return libs[arity]

    return build


@pytest.fixture
def simd_library(_simd_test_libs):
    """Keep the Python recorders alive until the test's last native call."""
    callbacks = []

    def install(callback):
        lib = _simd_test_libs(len(callback.argtypes))
        callbacks.append((lib, callback))
        ctypes.c_void_p.in_dll(lib, "record_launch").value = ctypes.cast(callback, ctypes.c_void_p).value
        return lib._name

    yield install
    for lib, _ in callbacks:
        ctypes.c_void_p.in_dll(lib, "record_launch").value = None


def duration_estimate(seconds: float):
    """Annotate a test case with an estimated duration."""

    def decorator(func):
        func.duration_estimate = seconds
        return func

    return decorator


GOLDEN_SUFFIX = {"ir": ".pypto", "cce": ".pypto.cce", "entry": ".pypto.cce", "caller": ".pypto.cpp"}


@pytest.fixture
def assert_golden(request):
    """Compare the complete regression output with its checked-in golden."""
    def check(actual, label="ir", *, case=None):
        printed = re.sub(r"memref_id=\d+", "memref_id=<id>", str(actual))
        suffix = GOLDEN_SUFFIX.get(label.rsplit("-", 1)[-1], ".pypto")
        path = Path(request.path).with_suffix("") / f"{case or request.node.name}-{label}{suffix}"
        golden = path.read_text(encoding="utf-8")
        assert printed.rstrip("\n") == golden.rstrip("\n")

    return check
