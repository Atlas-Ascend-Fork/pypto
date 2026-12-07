# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
"""DSL notes supplement only failed, located C++ compiler errors."""

import importlib
import json
import shutil
import subprocess
from types import SimpleNamespace

from pypto_pro._errors import RuntimeFailure
from pypto_pro.runtime import aicpu_compile, compiler_diagnostics
import pytest


def test_nearest_source_comment_and_unknown_boundary(tmp_path):
    dsl = tmp_path / '源码 "quoted"\\path.py'
    dsl.write_text("first()\nsecond()\n", encoding="utf-8")
    cpp = tmp_path / "kernel.cpp"
    cpp.write_text(
        f"// line 1 {json.dumps(str(dsl), ensure_ascii=False)}\nfirst_cpp();\n"
        f"    // line 2 {json.dumps(str(dsl), ensure_ascii=False)}\nsecond_cpp(\n    missing);\n"
        "// line 0\nwrapper();\n",
        encoding="utf-8",
    )
    stderr = f"{cpp}:5:5: error: missing symbol\n{cpp}:7: fatal error: wrapper failed\n"
    actual = compiler_diagnostics.append_dsl_source_notes(stderr)
    assert actual == (
        stderr + f"\nnote: DSL source: {dsl}:2 (C++: {cpp}:5)\n    second()\n"
        f"note: DSL source: <unknown>:0 (C++: {cpp}:7)"
    )


@pytest.mark.parametrize("diagnostic", [
    "kernel.cpp:5:3: warning: warning text",
    "kernel.cpp:5:3: note: in instantiation requested here",
    "failure.hpp:5:3: error: template failure",
    "kernel.cpp: error: no line number",
    "ld: error: undefined symbol",
    "no diagnostics",
])
def test_unlocated_errors_and_non_errors_do_not_read_sources(diagnostic, monkeypatch):
    def unexpected_read(filename):
        pytest.fail(f"Unexpected source lookup: {filename}")

    monkeypatch.setattr(compiler_diagnostics, "source_lines_of", unexpected_read)
    assert compiler_diagnostics.append_dsl_source_notes(diagnostic) == diagnostic


@pytest.mark.parametrize("source", [None, "no_source_comment();\n", "// line 2 \"missing.py\"\n"])
def test_unavailable_cpp_location_preserves_diagnostic(tmp_path, source):
    cpp = tmp_path / "kernel.cpp"
    if source is not None:
        cpp.write_text(source, encoding="utf-8")
    diagnostic = f"{cpp}:3:1: error: missing symbol"
    assert compiler_diagnostics.append_dsl_source_notes(diagnostic) == diagnostic


def test_disabled_mapping_preserves_diagnostic(tmp_path):
    cpp = tmp_path / "kernel.cpp"
    cpp.write_text("first_cpp();\nmissing();\n", encoding="utf-8")
    diagnostic = f"{cpp}:2:1: error: missing symbol"
    assert compiler_diagnostics.append_dsl_source_notes(diagnostic) == diagnostic


def test_error_chains_map_all_cpp_locations_and_exclude_warning_notes(tmp_path):
    dsl = tmp_path / "kernel.py"
    dsl.write_text("inner()\nouter()\nother()\n")
    cpp = tmp_path / "kernel.cpp"
    cpp.write_text("".join(
        f"// line {line} {json.dumps(str(dsl))}\noperation();\n" for line in range(1, 4)
    ))
    stderr = (
        f"{cpp}:2:1: note: standalone note\n"
        "failure.hpp:2:1: error: template failed\n"
        "failure.hpp:4:1: note: in instantiation requested here\n"
        f"{cpp}:2:1: note: in instantiation requested here\n"
        f"{cpp}:4:1: note: in instantiation requested here\n"
        "failure.hpp:6:1: warning: deprecated API\n"
        f"{cpp}:6:1: note: in instantiation requested here\n"
        f"{cpp}:6:1: error: missing symbol\n"
    )
    actual = compiler_diagnostics.append_dsl_source_notes(stderr)
    assert actual == (
        stderr + f"\nnote: DSL source: {dsl}:1 (C++: {cpp}:2)\n    inner()\n"
        f"note: DSL source: {dsl}:2 (C++: {cpp}:4)\n    outer()\n"
        f"note: DSL source: {dsl}:3 (C++: {cpp}:6)\n    other()"
    )


@pytest.mark.parametrize("flags", [
    pytest.param([], id="default"),
    pytest.param(["-fno-show-column"], id="no-column"),
    pytest.param(["-fcolor-diagnostics"], id="color"),
    pytest.param(["-fdiagnostics-print-source-range-info"], id="ranges"),
    pytest.param(["-fcolor-diagnostics", "-fdiagnostics-print-source-range-info"], id="color-ranges"),
    pytest.param(["-fmessage-length=30"], id="wrapped"),
    pytest.param(["-fdiagnostics-format=msvc"], id="msvc"),
    pytest.param(["-fdiagnostics-format=msvc", "-fno-show-column"], id="msvc-no-column"),
    pytest.param(["-fdiagnostics-format=vi"], id="vi"),
    pytest.param(["-fdiagnostics-format=vi", "-fno-show-column"], id="vi-no-column"),
])
@pytest.mark.parametrize("failure", ["direct", "template"])
def test_real_bisheng_diagnostic_formats(failure, flags, tmp_path):
    compiler = shutil.which("bisheng")
    if compiler is None:
        pytest.skip("bisheng is required for compiler diagnostic integration")
    dsl = tmp_path / "kernel.py"
    dsl.write_text("bad_operation()\n")
    cpp = tmp_path / "kernel with spaces.cpp"
    if failure == "template":
        (tmp_path / "failure.hpp").write_text(
            'template<int N> void inner() { static_assert(N == 0, "unsupported"); }\n'
            'template<int N> void outer() { inner<N>(); }\n'
        )
        source = '#include "failure.hpp"\n'
        source += f"// line 1 {json.dumps(str(dsl))}\nvoid kernel() {{ outer<1>(); }}\n"
        cpp_line = 3
    else:
        source = f"// line 1 {json.dumps(str(dsl))}\nvoid kernel() {{ int *value = 1; }}\n"
        cpp_line = 2
    cpp.write_text(source)
    result = subprocess.run(
        [compiler, "-x", "c++", "-std=c++17", "-fsyntax-only", *flags, str(cpp)],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode != 0
    actual = compiler_diagnostics.append_dsl_source_notes(result.stderr)
    assert actual == result.stderr + f"\nnote: DSL source: {dsl}:1 (C++: {cpp}:{cpp_line})\n    bad_operation()"


@pytest.mark.parametrize("backend", ["aicore", "aicpu"])
@pytest.mark.parametrize("returncode", [0, 1])
def test_source_lookup_runs_only_after_compile_failure(backend, returncode, monkeypatch, caplog):
    jit = importlib.import_module("pypto_pro.runtime.jit")
    diagnostic = "kernel.cpp:2:1: error: missing symbol"
    lookups = []

    def supplement(stderr):
        lookups.append(stderr)
        return stderr + "\nnote: DSL source: kernel.py:7"

    if backend == "aicore":
        monkeypatch.setattr(jit, "append_dsl_source_notes", supplement)
        monkeypatch.setattr(jit.subprocess, "run", lambda *a, **kw: SimpleNamespace(
            returncode=returncode, stdout=b"", stderr=diagnostic.encode(),
        ))
        monkeypatch.setattr(jit, "_build_llvm_args", lambda arch: [])
        paths = jit.CompilePaths("build", "kernel.cpp", "call_kernel.cpp")
        assert jit._run_bisheng("bisheng", [], None, paths, [], 60, "kernel.so") is (returncode == 0)
        if returncode:
            assert diagnostic in caplog.text
            assert "note: DSL source: kernel.py:7" in caplog.text
    else:
        monkeypatch.setattr(aicpu_compile, "append_dsl_source_notes", supplement)
        monkeypatch.setattr(aicpu_compile.subprocess, "run", lambda *a, **kw: SimpleNamespace(
            returncode=returncode, stdout="", stderr=diagnostic,
        ))
        if returncode:
            with pytest.raises(RuntimeFailure, match="note: DSL source: kernel.py:7") as exc_info:
                aicpu_compile.run_aicpu_build_step("kernel compile", ["bisheng"], "kernel", 60)
            assert diagnostic in str(exc_info.value)
        else:
            aicpu_compile.run_aicpu_build_step("kernel compile", ["bisheng"], "kernel", 60)
    assert lookups == ([diagnostic] if returncode else [])


def test_aicpu_link_failure_does_not_look_up_source(monkeypatch):
    def unexpected_lookup(filename):
        pytest.fail("Linking must not look up DSL sources")

    monkeypatch.setattr(compiler_diagnostics, "source_lines_of", unexpected_lookup)
    monkeypatch.setattr(aicpu_compile.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=1, stdout="", stderr="ld: error: undefined symbol",
    ))
    with pytest.raises(RuntimeFailure, match="ld: error: undefined symbol"):
        aicpu_compile.run_aicpu_build_step("link", ["bisheng"], "kernel", 60)
