# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Concurrency at the shared AICore/AICPU JIT cache and artifact boundaries."""

from collections import ChainMap
from concurrent.futures import ThreadPoolExecutor
import importlib
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

jit = importlib.import_module("pypto_pro.runtime.jit")


def test_variants_freeze_one_scope_on_first_parse(monkeypatch):
    names = {}
    kernel = jit._TileJitKernel(lambda: None, arch=None, closure_vars=ChainMap({}, names))
    names["helper"] = object()  # Defined after decoration, before the first parse.
    lock = kernel._closure_lock
    ready = threading.Barrier(2, timeout=10)

    class ContendedLock:
        def __enter__(self):
            ready.wait()  # Both callers have seen the empty snapshot.
            lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    monkeypatch.setattr(kernel, "_closure_lock", ContendedLock())
    snapshot = Mock(wraps=jit._snapshot_closure_vars)
    monkeypatch.setattr(jit, "_snapshot_closure_vars", snapshot)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(lambda _: kernel._closure_scope(), range(2))

    assert first is second
    helper = names.pop("helper")
    assert first["helper"] is helper
    assert kernel._closure_scope() is first
    snapshot.assert_called_once()


@pytest.mark.parametrize("sanitizer", [False, True])
def test_bind_before_cache_publication_and_retry_on_failure(monkeypatch, tmp_path, sanitizer):
    kernel = jit._TileJitKernel(lambda: None, arch=jit.NpuArch.DAV_3510, compile_timeout=30)
    cg = jit.CodegenResult(
        build_dir=str(tmp_path), content="", kernel_name="probe", bisheng_cross_sync=False,
        needs_print_debug=False, has_vector=True, sanitizer=sanitizer,
    )
    monkeypatch.setattr(jit, "_setup_arch_env", lambda arch: arch)
    monkeypatch.setattr(jit, "_parse_ir", Mock(return_value=None))
    monkeypatch.setattr(jit, "_codegen", Mock(return_value=cg))
    monkeypatch.setattr(jit, "_build_jit_so", Mock(return_value="unused.so"))
    monkeypatch.setattr(jit, "_build_debug_compile_cmd", Mock(return_value=None))
    entry = Mock(return_value=None)
    bind = Mock(side_effect=[RuntimeError("bind failed"), entry])
    unused = Mock(side_effect=AssertionError("unexpected binding path"))
    monkeypatch.setattr(jit, "_build_launch_entry", unused if sanitizer else bind)
    monkeypatch.setattr(jit, "_build_sanitizer_entry", bind if sanitizer else unused)
    bound = kernel._bind_static_shapes(None)
    with pytest.raises(RuntimeError, match="bind failed"):
        kernel._compile_variant(jit._NO_SPEC, bound)
    assert not kernel._compiled_by_signature

    start = threading.Barrier(2, timeout=10)

    def compile_variant(_):
        start.wait()
        return kernel._compile_variant(jit._NO_SPEC, bound)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(compile_variant, range(2))
    assert first is second
    assert first.entry is entry
    assert kernel._ensure_compiled(()) is first
    for _ in range(2):
        jit._launch(first, (), 1, None)
    assert bind.call_count == 2
    assert entry.call_count == 2


def test_aicpu_same_signature_compiles_once_while_other_shapes_progress(monkeypatch):
    kernel = jit._TileJitKernel(lambda: None, arch=None, func_type=jit.ir.FunctionType.AicpuKernel)
    sizes = [4, 8] * 4
    start = threading.Barrier(len(sizes), timeout=10)
    builds = threading.Barrier(2, timeout=10)
    calls = []

    def build(owner, spec, bound_signature, static_signature):
        calls.append(static_signature)
        # Both shapes must reach the backend before either one can finish.
        builds.wait()
        compiled = object()
        owner._compiled_by_signature[(static_signature, None, None)] = compiled
        return compiled

    def compile_shape(size):
        bound = SimpleNamespace(static_signature=((0, 0, size),))
        start.wait()
        return kernel._compile_variant(jit._NO_SPEC, bound)

    monkeypatch.setattr(jit, "_compile_aicpu_variant_impl", build)
    with ThreadPoolExecutor(max_workers=len(sizes)) as pool:
        results = list(pool.map(compile_shape, sizes))

    assert len(calls) == 2
    assert results[0] is not results[1]
    assert all(result is results[i % 2] for i, result in enumerate(results))


def test_aicore_dtype_and_tiling_keys_compile_in_parallel(monkeypatch):
    kernel = jit._TileJitKernel(lambda: None, arch=None)
    specs = [
        jit._NO_SPEC,
        jit._LaunchSpec({"mode": 1}, 1, None, None, None),
        jit._LaunchSpec(None, None, None, None, "fp16"),
    ]
    builds = threading.Barrier(len(specs), timeout=10)
    bound = kernel._bind_static_shapes(None)

    def build(spec, bound_sig):
        builds.wait()
        compiled = object()
        kernel._compiled_by_signature[(bound_sig.static_signature, spec.dtype_hash, spec.tilingkey_packed)] = compiled
        return compiled

    monkeypatch.setattr(kernel, "_compile_variant_impl", build)
    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        variants = list(pool.map(lambda spec: kernel._compile_variant(spec, bound), specs))
    assert len(set(variants)) == len(specs)

    def unexpected_build(spec, bound_signature):
        pytest.fail(f"Replay triggered a second build for {spec!r}")

    monkeypatch.setattr(kernel, "_compile_variant_impl", unexpected_build)
    for spec, expected in zip(specs, variants):
        assert kernel._compile_variant(spec, bound) is expected


@pytest.mark.parametrize("fail_first", [False, True])
def test_aicore_launch_and_precompile_share_one_build(monkeypatch, fail_first):
    kernel = jit._TileJitKernel(lambda: None, arch=None)
    compiled = object()
    bound = kernel._bind_static_shapes(None)
    start = threading.Barrier(8, timeout=10)
    attempts = []

    def build(spec, bound_sig):
        attempts.append(spec)
        if fail_first and len(attempts) == 1:
            raise RuntimeError("build failed")
        kernel._compiled_by_signature[(bound_sig.static_signature, spec.dtype_hash, spec.tilingkey_packed)] = compiled
        return compiled

    def launch(index):
        start.wait()
        try:
            if index % 2:
                return kernel._ensure_compiled(())
            return kernel._compile_variant(jit._NO_SPEC, bound)
        except RuntimeError as exc:
            assert str(exc) == "build failed"
            return None

    monkeypatch.setattr(kernel, "_compile_variant_impl", build)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(launch, range(8)))
    assert len(attempts) == 1 + int(fail_first)
    assert results.count(None) == int(fail_first)
    assert all(result is compiled for result in results if result is not None)


def test_aicore_compile_failure_allows_retry_and_cache_reuse(monkeypatch):
    kernel = jit._TileJitKernel(lambda: None, arch=None)
    compiled = object()
    attempts = []

    def build(spec, bound_sig):
        attempts.append(spec)
        if len(attempts) == 1:
            raise RuntimeError("build failed")
        kernel._compiled_by_signature[(bound_sig.static_signature, spec.dtype_hash, spec.tilingkey_packed)] = compiled
        return compiled

    monkeypatch.setattr(kernel, "_compile_variant_impl", build)
    bound = kernel._bind_static_shapes(None)
    with pytest.raises(RuntimeError, match="build failed"):
        kernel._compile_variant(jit._NO_SPEC, bound)
    assert not kernel._compiled_by_signature
    assert not kernel._compile_locks
    assert kernel._ensure_compiled(()) is compiled
    assert kernel._compile_variant(jit._NO_SPEC, bound) is compiled
    assert len(attempts) == 2


def test_jit_build_directory_is_per_thread(tmp_path):
    root = str(tmp_path)
    first = jit._make_jit_thread_dir(root)
    assert Path(first) == tmp_path / f"compile_{os.getpid()}_{threading.get_native_id()}"
    assert jit._make_jit_thread_dir(root) == first

    with ThreadPoolExecutor(max_workers=1) as pool:
        other = pool.submit(jit._make_jit_thread_dir, root).result()
    assert other != first


def test_same_jit_name_groups_artifacts_by_source_location(tmp_path, monkeypatch):
    monkeypatch.setenv("ASCEND_WORK_PATH", str(tmp_path))
    monkeypatch.setattr(jit, "_process_identity_tag", lambda: "")

    def add():
        pass

    def sub():
        pass

    def root(func, path):
        kernel = SimpleNamespace(_name="shared", _func=func)
        return Path(jit._make_artifact_build_dir(kernel, "3510", test_prefix="", source_file=str(path)))

    source = tmp_path / "a" / "ops.py"
    first = root(add, source)
    assert first.name.startswith("shared__src_")
    assert first == root(add, source.parent / ".." / "a" / "ops.py")
    assert first != root(add, tmp_path / "b" / "ops.py")
    assert first != root(sub, source)
    assert first.parent == tmp_path / "PYPTO_PRO" / "build"
