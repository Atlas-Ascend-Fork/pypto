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
from test_common import assert_ir_and_cce_match_dumps, capture_codegen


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
        if label == "caller":
            # Keep clang-format from rewriting generated launchers in .pypto.cpp files.
            golden = golden.removeprefix("// clang-format off\n")
        assert printed.rstrip("\n") == golden.rstrip("\n")

    return check


@pytest.fixture
def assert_ir_and_cce(request):
    """Pair the generated source with the IR that produced it."""
    def check(programs, source, *, case=None, label="cce"):
        path = Path(request.path).with_suffix("") / f"{case or request.node.name}-{label}.pypto.cce"
        assert_ir_and_cce_match_dumps(programs, source, path)

    return check


@pytest.fixture
def assert_codegen(assert_ir_and_cce):
    """Compare assembled or single-target CCE and the corresponding codegen input."""
    from pypto_pro import ir
    from pypto_pro.runtime.jit import _assemble_cv_source
    from pypto_pro.runtime.platform import normalize_arch

    def check(kernel, *, case=None, arch="3510", target=None):
        programs, (cube, vector) = capture_codegen(kernel, normalize_arch(arch), "")
        if target is None:
            source = _assemble_cv_source(cube, vector).content
            assert_ir_and_cce(programs.values(), source, case=case)
        else:
            source = (cube if target == ir.SectionKind.Cube else vector).content
            assert_ir_and_cce([programs[target]], source, case=case)
        return source

    return check


@pytest.fixture
def assert_kernel_source(assert_ir_and_cce, tmp_path):
    """Check the translation unit including the kernel header."""
    from pypto_pro.runtime.jit import _codegen, _parse_ir
    from pypto_pro.runtime.platform import normalize_arch

    def check(kernel, *, arch="3510", case=None):
        prepared = _parse_ir(kernel, normalize_arch(arch), build_dir=str(tmp_path))
        source = _codegen(prepared).content
        assert_ir_and_cce(prepared.programs.values(), "\n".join(line.rstrip() for line in source.splitlines()),
                          case=case)
        return source

    return check
