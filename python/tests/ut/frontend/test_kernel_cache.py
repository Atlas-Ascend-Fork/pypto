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
"""Unit tests for ``pypto.frontend.litenpu_kernel_cache``.

The module is loaded by path so the cache logic runs without the compiled pypto
extension. The only pypto touchpoint, ``_option_snapshot``, is either monkeypatched
or fed with fake modules; everything else is stdlib.
"""

import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import threading
import time
import types
import uuid

import pytest

_MODULE_PATH = Path(__file__).resolve().parents[4] / "python" / "pypto" / "frontend" / "litenpu_kernel_cache.py"

_OPTIONS = {
    "pass": {"debug_options": {"enable": False}},
    "host": {"compile_stage": 3},
    "codegen": {"soc_version": "Kirin9030"},
    "verify": {},
    "debug": {},
    "runtime": {"run_mode": 0},
    "generic": {},
    "determinism": 0,
}


class _Tensor:
    def __init__(self, shape=(8,), dtype="torch.float16"):
        self.shape = shape
        self.dtype = dtype


class _Def:
    def __init__(self, name="a", fmt=None, dtype=None):
        self.name = name
        self.explicit_format = fmt
        self.explicit_dtype = dtype


def _load():
    spec = importlib.util.spec_from_file_location("kernel_cache_under_test", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def kc(monkeypatch, tmp_path):
    module = _load()
    monkeypatch.setattr(module, "_cache_root", lambda: tmp_path / "cache")
    monkeypatch.setattr(module, "_dist_identity", lambda: ("testver", "", ""))
    monkeypatch.setattr(module, "_pypto_build_segment", lambda: "testbuild")
    monkeypatch.setattr(module, "_ascend_segment", lambda: "ascend_test")
    module._reset_stats()
    return module


def _key(kc, fn, tensors=None, defs=None, values=None):
    wrapper = types.SimpleNamespace(_original_func=fn, _captured_locals=None)
    return kc.compute_key(wrapper, tensors or [_Tensor()], defs or [_Def()], values or {})


def _payload(tmp_path, name="K"):
    src = tmp_path / f"src_{name}_{uuid.uuid4().hex}"
    src.mkdir(parents=True)
    obj = src / f"{name}.o"
    obj.write_bytes(b"object-bytes")
    obj.with_suffix(".json").write_text("{}")
    return obj


def _module_kernel(tmp_path, tile=4, helper_body="return x"):
    digest = hashlib.sha1(helper_body.encode()).hexdigest()[:8]
    path = tmp_path / f"kmod_{tile}_{digest}.py"
    if path.stem in sys.modules:
        return sys.modules[path.stem].kernel
    path.write_text(
        "TILE = (1, %d, 1, 64)\n"
        "def tile_helper():\n"
        "    return TILE\n"
        "def _bias(x):\n"
        "    %s\n"
        "def kernel(a, b):\n"
        "    return _bias(a) + tile_helper()[1] + b\n" % (tile, helper_body)
    )
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module.kernel


def _simple_kernel(x, n):
    return x + n


# ---- serialization whitelist / source normalization ------------------------------------------------


def test_tag_separates_types_and_dict_order(kc):
    assert kc._canonical(kc._tag(1, "x")) != kc._canonical(kc._tag("1", "x"))
    assert kc._canonical(kc._tag([1, 2], "x")) != kc._canonical(kc._tag((1, 2), "x"))
    assert kc._canonical(kc._tag({"b": 1, "a": 2}, "x")) == kc._canonical(kc._tag({"a": 2, "b": 1}, "x"))


def test_tag_rejects_unknown_values(kc):
    with pytest.raises(kc._UncacheableError):
        kc._tag(object(), "x")


def test_tag_enum_identity_includes_module(kc):
    import enum

    class Color(enum.Enum):
        RED = 1

    tagged = kc._tag(Color.RED, "x")
    assert tagged[1] == f"{Color.__module__}.{Color.__qualname__}"


def test_normalize_source_ignores_comments_and_docstrings(kc):
    plain = "def f():\n    return 1\n"
    noisy = "def f():\n    # comment\n    '''doc'''\n    return 1\n"

    def normalized(source):
        return kc._parse_function_source(source, "f")[1]

    assert normalized(plain) == normalized(noisy)
    assert normalized(plain) != normalized("def f():\n    return 2\n")


# ---- cache key --------------------------------------------------------------------------------------


def test_compute_key_tracks_cross_file_constant_and_helper(kc, tmp_path, monkeypatch):
    monkeypatch.setattr(kc, "_option_snapshot", lambda: dict(_OPTIONS))
    base = _key(kc, _module_kernel(tmp_path, tile=4)).digest
    assert base == _key(kc, _module_kernel(tmp_path, tile=4)).digest
    assert base != _key(kc, _module_kernel(tmp_path, tile=8)).digest
    assert base != _key(kc, _module_kernel(tmp_path, tile=4, helper_body="return x + 1")).digest


def test_compute_key_tracks_tensor_metadata_and_non_tensor_types(kc, monkeypatch):
    monkeypatch.setattr(kc, "_option_snapshot", lambda: dict(_OPTIONS))
    base = _key(kc, _simple_kernel, values={"n": 1}).digest
    assert base == _key(kc, _simple_kernel, values={"n": 1}).digest
    assert base != _key(kc, _simple_kernel, values={"n": "1"}).digest
    assert base != _key(kc, _simple_kernel, tensors=[_Tensor((16,))], values={"n": 1}).digest
    assert base != _key(kc, _simple_kernel, tensors=[_Tensor(dtype="torch.float32")], values={"n": 1}).digest
    assert base != _key(kc, _simple_kernel, defs=[_Def(dtype="DT_FP32")], values={"n": 1}).digest


def test_compute_key_tracks_effective_options(kc, monkeypatch):
    options = dict(_OPTIONS)
    monkeypatch.setattr(kc, "_option_snapshot", lambda: options)
    base = _key(kc, _simple_kernel).digest
    options["codegen"] = {"soc_version": "Kirin9050"}
    assert base != _key(kc, _simple_kernel).digest


def test_compute_key_degrades_on_unserializable_value(kc, monkeypatch):
    monkeypatch.setattr(kc, "_option_snapshot", lambda: dict(_OPTIONS))
    assert _key(kc, _simple_kernel, values={"n": object()}) is None
    assert kc.kernel_cache_stats()["degrade_reasons"]["whitelist"] == 1


def test_option_snapshot_includes_generic_and_determinism(kc, monkeypatch):
    fake = types.ModuleType("pypto")
    fake.get_pass_options = lambda: {"p": 1}
    fake.get_host_options = lambda: {"h": 1}
    fake.get_codegen_options = lambda: {"soc_version": "Kirin9030"}
    fake.get_verify_options = lambda: {}
    fake.get_debug_options = lambda: {}
    fake.get_generic_options = lambda: {"experimental_pgo_path": "/tmp/pgo"}
    fake.get_global_config = lambda key: 2 if key == "compute_determinism_level" else None
    fake_config = types.ModuleType("pypto.config")
    fake_config.get_current_scope = lambda: types.SimpleNamespace(get_runtime_options=lambda: {"run_mode": 0})
    monkeypatch.setitem(sys.modules, "pypto", fake)
    monkeypatch.setitem(sys.modules, "pypto.config", fake_config)

    snapshot = kc._option_snapshot()
    assert snapshot["generic"] == {"experimental_pgo_path": "/tmp/pgo"}
    assert snapshot["determinism"] == 2
    kc._tag(snapshot, "options")  # must remain inside the whitelist


# ---- build / toolchain identity -------------------------------------------------------------------


def test_pypto_build_segment_prefers_installed_wheel(monkeypatch):
    module = _load()
    pkg_dir = Path(module.__file__).resolve().parents[1]
    monkeypatch.setattr(module, "_dist_identity", lambda: ("0.3.0", "9.2.0", "20261031_161403715"))
    monkeypatch.setattr(module, "_distribution_package_dir", lambda: pkg_dir)
    monkeypatch.setattr(module, "_is_editable_install", lambda: False)
    assert module._pypto_build_segment() == "build_9.2.0_20261031_161403715"


def test_pypto_build_segment_treats_editable_as_source(monkeypatch):
    module = _load()
    pkg_dir = Path(module.__file__).resolve().parents[1]
    monkeypatch.setattr(module, "_dist_identity", lambda: ("0.3.0", "9.2.0", "20261031_161403715"))
    monkeypatch.setattr(module, "_distribution_package_dir", lambda: pkg_dir)
    monkeypatch.setattr(module, "_is_editable_install", lambda: True)
    monkeypatch.setattr(module, "_extension_fingerprint", lambda directory: "ext00000")
    monkeypatch.setattr(module, "_python_fingerprint", lambda directory: "py000000")
    assert module._pypto_build_segment() == "src_ext00000_py000000"


def test_pypto_build_segment_uses_source_identity(monkeypatch):
    module = _load()
    monkeypatch.setattr(module, "_dist_identity", lambda: ("0.3.0", "", ""))
    monkeypatch.setattr(module, "_distribution_package_dir", lambda: None)
    monkeypatch.setattr(module, "_extension_fingerprint", lambda directory: "ext00000")
    monkeypatch.setattr(module, "_python_fingerprint", lambda directory: "py000000")
    assert module._pypto_build_segment() == "src_ext00000_py000000"


def test_pypto_build_segment_falls_back_to_unknown(monkeypatch):
    module = _load()

    def boom():
        raise RuntimeError("metadata unavailable")

    monkeypatch.setattr(module, "_dist_identity", boom)
    assert module._pypto_build_segment() == "unknown"


def test_ascend_segment_includes_toolchain_versions(monkeypatch):
    module = _load()
    monkeypatch.setattr(module.shutil, "which", lambda name: "/test/cann/bin/bisheng")
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *args, **kwargs: types.SimpleNamespace(stdout="bisheng 1.2.3", stderr=""),
    )
    path_digest = hashlib.md5(b"/test/cann/bin/bisheng").hexdigest()[:8]
    version_digest = hashlib.sha1(b"bisheng 1.2.3").hexdigest()[:8]
    assert module._ascend_segment() == f"ascend_{path_digest}_{version_digest}"


def test_ascend_segment_without_bisheng(monkeypatch):
    module = _load()
    monkeypatch.setattr(module.shutil, "which", lambda name: None)
    assert module._ascend_segment() == "ascend_none"


def test_entry_directory_has_build_and_toolchain_layers(kc):
    path = kc.entry_directory(kc.CacheKey("a" * 64, "k", "Kirin9030"))
    assert path.parts[-7:] == (
        "kernels",
        kc._LAYOUT_VERSION,
        "testver",
        "testbuild",
        "ascend_test",
        "Kirin9030",
        "a" * 64,
    )


# ---- payload / flock protocol ----------------------------------------------------------------------


def test_store_then_lookup_hit(kc):
    key = kc.CacheKey("a" * 64, "k", "Kirin9030")
    claim = kc.begin_compile(key)
    assert claim.holds_lock()
    kc.store(claim, _payload(Path(kc._cache_root() / "payload_src")))
    assert not claim.holds_lock()

    entry = kc.entry_directory(key)
    hit = kc.lookup(key)
    assert hit is not None and hit.parent == entry
    assert (entry / kc._LOCK_NAME).is_file()
    stats = kc.kernel_cache_stats()
    assert stats["hit"] == 1
    assert stats["miss"] == 1
    assert stats["degrade"] == 0


def test_store_without_sidecar_degrades_instead_of_polluting_entry(kc, tmp_path):
    key = kc.CacheKey("b" * 64, "k", "Kirin9030")
    obj = tmp_path / "cloud.o"
    obj.write_bytes(b"object-bytes")
    claim = kc.begin_compile(key)
    kc.store(claim, obj)
    assert kc._payload_object(kc.entry_directory(key)) is None
    assert kc.lookup(key) is None
    assert kc.kernel_cache_stats()["degrade_reasons"]["no_sidecar"] == 1


def test_install_payload_replaces_stale_pair(kc, tmp_path):
    entry = tmp_path / "entry"
    entry.mkdir()
    kc._install_payload(entry, _payload(tmp_path, "A"))
    assert kc._payload_object(entry).name == "A.o"
    kc._install_payload(entry, _payload(tmp_path, "B"))
    assert kc._payload_object(entry).name == "B.o"
    assert sorted(path.name for path in entry.iterdir()) == ["B.json", "B.o"]


def test_install_payload_requires_json(kc, tmp_path):
    entry = tmp_path / "entry"
    entry.mkdir()
    obj = tmp_path / "missing.o"
    obj.write_bytes(b"object-bytes")
    with pytest.raises(OSError):
        kc._install_payload(entry, obj)
    assert list(entry.iterdir()) == []


def test_lookup_and_begin_compile_degrade_on_layout_error(kc, monkeypatch):
    def boom(key):
        raise RuntimeError("bad layout")

    monkeypatch.setattr(kc, "entry_directory", boom)
    key = kc.CacheKey("f" * 64, "k", "Kirin9030")
    assert kc.lookup(key) is None
    claim = kc.begin_compile(key)
    assert not claim.holds_lock()
    assert kc.kernel_cache_stats()["degrade_reasons"]["layout"] == 2


def test_lookup_is_non_blocking_while_writer_holds_lock(kc):
    key = kc.CacheKey("c" * 64, "k", "Kirin9030")
    entry = kc.entry_directory(key)
    entry.mkdir(parents=True)
    lock_path = entry / kc._LOCK_NAME
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        assert kc.lookup(key) is None
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_begin_compile_waits_then_reuses_writer_payload(kc, tmp_path, monkeypatch):
    monkeypatch.setattr(kc, "_POLL_INTERVAL", 0.02)
    monkeypatch.setattr(kc, "_FLOCK_TIMEOUT", 5.0)
    key = kc.CacheKey("d" * 64, "k", "Kirin9030")
    entry = kc.entry_directory(key)
    entry.mkdir(parents=True)
    lock_path = entry / kc._LOCK_NAME
    ready = threading.Event()
    payload = _payload(tmp_path, "W")

    def writer():
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX)
        ready.set()
        time.sleep(0.2)
        kc._install_payload(entry, payload)
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        assert ready.wait(2.0)
        claim = kc.begin_compile(key)
    finally:
        thread.join()

    assert claim.reuse_path is not None
    assert claim.reuse_path.name == payload.name
    assert not claim.holds_lock()
    assert kc.kernel_cache_stats()["hit"] == 1


def test_clear_removes_entries_and_resets_stats(kc):
    key = kc.CacheKey("e" * 64, "k", "Kirin9030")
    claim = kc.begin_compile(key)
    kc.store(claim, _payload(Path(kc._cache_root() / "payload_src")))
    assert kc.lookup(key) is not None
    assert kc.kernel_cache_stats()["hit"] == 1

    kc.clear_kernel_cache()

    assert not (kc._cache_root() / "kernels").exists()
    assert kc.lookup(key) is None
    stats = kc.kernel_cache_stats()
    assert (stats["hit"], stats["miss"], stats["degrade"]) == (0, 0, 0)


def test_cache_hit_get_insert_roundtrip(kc, monkeypatch):
    monkeypatch.setattr(kc, "_cache_applicable", lambda: True)
    monkeypatch.setattr(kc, "_option_snapshot", lambda: dict(_OPTIONS))
    wrapper = types.SimpleNamespace(_original_func=_simple_kernel, _captured_locals=None)
    tensors = [_Tensor()]
    defs = [_Def()]

    session = kc.cache_hit(wrapper, tensors, defs, {})
    assert not session
    assert session.key is not None
    assert not (kc.entry_directory(session.key) / kc._LOCK_NAME).exists()

    kc.cache_insert(session, _payload(Path(kc._cache_root() / "payload_src")))

    hit = kc.cache_hit(wrapper, tensors, defs, {})
    assert hit
    assert kc.cache_get(hit).is_file()


def test_cache_insert_keeps_first_payload(kc, monkeypatch):
    monkeypatch.setattr(kc, "_cache_applicable", lambda: True)
    monkeypatch.setattr(kc, "_option_snapshot", lambda: dict(_OPTIONS))
    wrapper = types.SimpleNamespace(_original_func=_simple_kernel, _captured_locals=None)
    tensors = [_Tensor()]
    defs = [_Def()]

    first = kc.cache_hit(wrapper, tensors, defs, {})
    second = kc.cache_hit(wrapper, tensors, defs, {})
    assert not first and not second

    kc.cache_insert(first, _payload(Path(kc._cache_root() / "first_src"), "A"))
    kc.cache_insert(second, _payload(Path(kc._cache_root() / "second_src"), "B"))

    hit = kc.cache_hit(wrapper, tensors, defs, {})
    assert hit
    assert kc.cache_get(hit).name == "A.o"


def test_cache_hit_is_noop_when_not_litenpu(kc, monkeypatch):
    monkeypatch.setattr(kc, "_cache_applicable", lambda: False)
    wrapper = types.SimpleNamespace(_original_func=_simple_kernel, _captured_locals=None)
    session = kc.cache_hit(wrapper, [_Tensor()], [_Def()], {})
    assert not session
    assert session.key is None
