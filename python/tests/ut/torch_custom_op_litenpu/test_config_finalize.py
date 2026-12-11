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
"""Unit tests for config-driven op finalization: ExportedCustomOp(torch_op_qualname=,
onnx_spec=OnnxSymbolicSpec(...)) + finalize_pending_ops().

Construction registers the torch.library op stub (via an EXPLICIT schema built from the derived arity);
finalize_pending_ops() synthesizes + registers the ONNX symbolic. torch.onnx registration is
monkeypatched (spy), but the torch.library op is REALLY registered so the schema synthesis is exercised
for real. Each test uses a UNIQUE torch op name (torch.library ops are process-global and can't be
unregistered).
"""
import builtins
import json
import os
import subprocess
import sys
import textwrap
import types

import pytest
import torch
import torch.library
import torch.onnx

import pypto
from pypto.extensions.torch_custom_op_litenpu import (
    AttrSpec,
    ExportedCustomOp,
    OnnxSymbolicSpec,
    finalize_pending_ops,
    recorded_onnx_opset_floor,
)
from pypto.extensions.torch_custom_op_litenpu.common._format_adapter import (
    _HANDLERS,
    _FormatHandler,
    _register_format_handler,
)
from pypto.extensions.torch_custom_op_litenpu.common.exported_custom_op import exporting_scope
from pypto.extensions.torch_custom_op_litenpu.common.finalize import (
    _PENDING_OPS,
    _reset_export_state,
)
from pypto.extensions.torch_custom_op_litenpu.common.node_reader import (
    extract_op_type,
    iter_pypto_nodes,
)
from pypto.extensions.torch_custom_op_litenpu.onnx._adapter import _register_builtin_onnx_handler
from pypto.extensions.torch_custom_op_litenpu.onnx.export import (
    _ONNX_OPSET_FLOORS,
    _reset_onnx_opset_floors,
)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.SIM})
def _kernel(a: pypto.Tensor([...]), b: pypto.Tensor([...]), out: pypto.Tensor([...])):
    pypto.set_vec_tile_shapes(1, 4, 1, 64)
    out.move(a + b)


@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.SIM})
def _kernel2(a: pypto.Tensor([...]), b: pypto.Tensor([...]),
             out0: pypto.Tensor([...]), out1: pypto.Tensor([...])):
    pypto.set_vec_tile_shapes(1, 4, 1, 64)
    out0.move(a + b)
    out1.move(a + b)


def _infer_shape(a: torch.Size, b: torch.Size) -> torch.Size:
    return a


def _infer_dtype(a: torch.dtype, b: torch.dtype) -> torch.dtype:
    return a


def _infer_shape2(a: torch.Size, b: torch.Size) -> tuple[torch.Size, torch.Size]:
    return a, a


def _infer_dtype2(a: torch.dtype, b: torch.dtype) -> tuple[torch.dtype, torch.dtype]:
    return a, a


@pytest.fixture
def spy(monkeypatch):
    _reset_export_state()
    calls = []
    monkeypatch.setattr(torch.onnx, "register_custom_op_symbolic",
                        lambda name, fn, opset: calls.append((name, fn, opset)))
    yield calls
    _reset_export_state()


def _cfg_op(name, opset=12, infer_shape=_infer_shape, infer_dtype=_infer_dtype, kernel=_kernel):
    return ExportedCustomOp(torch_op_qualname=f"pypto::{name}",
                            onnx_spec=OnnxSymbolicSpec(op_type="XCustomOp", opset_version=opset),
                            kernel=kernel, infer_shape=infer_shape, infer_dtype=infer_dtype)


def _fake_handler(key, finalize, *, reset=lambda: None, node_type=(), model_type=()):
    return _FormatHandler(
        option_key=key,
        finalize=finalize,
        reset=reset,
        matches_node=lambda value: isinstance(value, node_type),
        extract_node_meta_string=lambda value, meta_key: value.values[meta_key],
        matches_model=lambda value: isinstance(value, model_type),
        iter_pypto_nodes=lambda value: iter(value.nodes),
    )


# These helpers inspect pending finalization and clear format-handler registrations.
# They operate on the registries imported above so tests observe and reset
# the same state used by production finalization.
def _completion_for_test(op) -> frozenset[str]:
    """Return the format-handler keys already completed for op."""
    return next(frozenset(item.completed) for item in _PENDING_OPS if item.op is op)


def _reset_format_handlers_for_test() -> None:
    """Clear the format-handler registry between tests."""
    _HANDLERS.clear()


def test_real_extension_root_bootstraps_builtin_onnx_handler():
    import pypto.extensions.torch_custom_op_litenpu as extension
    from pypto.extensions.torch_custom_op_litenpu.common._format_adapter import _handler_for_export_option

    assert extension.OnnxSymbolicSpec.__name__ == "OnnxSymbolicSpec"
    assert _handler_for_export_option("onnx_spec") is not None


@pytest.fixture
def isolated_format_state():
    _reset_export_state()
    _reset_format_handlers_for_test()
    try:
        yield
    finally:
        _reset_export_state()
        _reset_format_handlers_for_test()
        _register_builtin_onnx_handler()


def test_declared_op_synthesizes_torch_op_symbolic_and_floor(spy):
    op = _cfg_op("cfg_add1")
    assert any(item.op is op and not item.completed for item in _PENDING_OPS)
    finalize_pending_ops()
    assert any(item.op is op and item.completed == {"onnx_spec"} for item in _PENDING_OPS)
    # torch op really registered + produces the infer-driven shape/dtype. No torch_defn here, so
    # the impl uses the export-safe shaped-empty stub (exporting_scope); off the export path it would raise.
    assert hasattr(torch.ops.pypto, "cfg_add1")
    x = torch.empty((1, 8, 1, 64), dtype=torch.float16)
    with exporting_scope():
        out = torch.ops.pypto.cfg_add1(x, torch.empty_like(x))
    assert out.shape == x.shape and out.dtype == x.dtype
    # onnx symbolic registered (spy) + floor recorded
    assert "pypto::cfg_add1" in [c[0] for c in spy]
    assert recorded_onnx_opset_floor(["pypto::cfg_add1"]) == 12


def test_finalize_is_idempotent(spy):
    _cfg_op("cfg_add2")
    finalize_pending_ops()
    n = len(spy)
    finalize_pending_ops()
    assert len(spy) == n  # no re-registration on the second finalize


def test_multi_output_synth_returns_tuple(spy):
    # A 2-in/2-out op needs a 4-tensor DIRECT kernel: kernel(*inputs, *outputs).
    _cfg_op("cfg_dual1", infer_shape=_infer_shape2, infer_dtype=_infer_dtype2, kernel=_kernel2)
    finalize_pending_ops()
    x = torch.empty((1, 8, 1, 64), dtype=torch.float16)
    # No torch_defn -> export-safe stub path (exporting_scope); returns the multi-output tuple.
    with exporting_scope():
        out = torch.ops.pypto.cfg_dual1(x, torch.empty_like(x))
    assert isinstance(out, (list, tuple)) and len(out) == 2


def test_declared_spec_without_handler_raises(spy):
    """Raise when an operator's export option has no registered handler."""
    _reset_format_handlers_for_test()
    _cfg_op("cfg_nosynth1")
    with pytest.raises(RuntimeError, match="no format handler claims export option 'onnx_spec'"):
        finalize_pending_ops()
    _register_builtin_onnx_handler()


def test_two_fake_handlers_complete_independently_and_retry(isolated_format_state):
    class NodeA:
        values = {"op_type": "A"}

    class NodeB:
        values = {"op_type": "B"}

    class ModelA:
        nodes = [NodeA()]

    class ModelB:
        nodes = [NodeB()]

    calls = {"a": 0, "b": 0}
    fail_b_once = {"value": True}

    def finalize_a(op, spec):
        calls["a"] += 1

    def finalize_b(op, spec):
        calls["b"] += 1
        if fail_b_once["value"]:
            fail_b_once["value"] = False
            raise RuntimeError("injected fake-B failure")

    _register_format_handler(_fake_handler("fake_a", finalize_a, node_type=NodeA, model_type=ModelA))
    _register_format_handler(_fake_handler("fake_b", finalize_b, node_type=NodeB, model_type=ModelB))
    op = types.SimpleNamespace(_torch_op_qualname="pypto::two_fake_handlers")
    from pypto.extensions.torch_custom_op_litenpu.common.finalize import _register_pending_op
    _register_pending_op(op, export_options={"fake_a": object(), "fake_b": object()})
    with pytest.raises(RuntimeError, match="injected fake-B failure"):
        finalize_pending_ops()
    assert _completion_for_test(op) == frozenset({"fake_a"})
    finalize_pending_ops()
    finalize_pending_ops()
    assert _completion_for_test(op) == frozenset({"fake_a", "fake_b"})
    assert calls == {"a": 1, "b": 2}
    assert extract_op_type(NodeA()) == "A"
    assert [type(item).__name__ for item in iter_pypto_nodes(ModelB())] == ["NodeB"]


def test_missing_handler_retry_reset_and_explicit_reenqueue(isolated_format_state):
    from pypto.extensions.torch_custom_op_litenpu.common.finalize import _register_pending_op
    op = types.SimpleNamespace(_torch_op_qualname="pypto::missing_handler")
    _register_pending_op(op, export_options={"later": object()})
    with pytest.raises(RuntimeError, match="no format handler claims export option 'later'"):
        finalize_pending_ops()
    assert _completion_for_test(op) == frozenset()
    calls, resets = [], []
    _register_format_handler(_fake_handler("later", lambda value, spec: calls.append(value),
                                            reset=lambda: resets.append(True)))
    finalize_pending_ops()
    assert calls == [op]
    _reset_export_state()
    assert resets == [True]
    assert not _PENDING_OPS
    finalize_pending_ops()
    assert calls == [op]
    _register_pending_op(op, export_options={"later": object()})
    finalize_pending_ops()
    assert calls == [op, op]


def test_missing_onnx_wheel_falls_through_but_transitive_failure_propagates(
        isolated_format_state, monkeypatch):
    class FakeNode:
        values = {"op_type": "fake"}

    class FakeModel:
        nodes = [FakeNode()]

    _register_builtin_onnx_handler()
    _register_format_handler(_fake_handler("after_onnx", lambda op, spec: None,
                                            node_type=FakeNode, model_type=FakeModel))
    real_import = builtins.__import__
    monkeypatch.delitem(sys.modules, "onnx", raising=False)

    def missing_top_level(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and (name == "onnx" or name.startswith("onnx.")):
            raise ModuleNotFoundError("blocked onnx", name="onnx")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", missing_top_level)
    assert extract_op_type(FakeNode()) == "fake"
    assert [type(item).__name__ for item in iter_pypto_nodes(FakeModel())] == ["FakeNode"]

    def missing_transitive(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and (name == "onnx" or name.startswith("onnx.")):
            raise ModuleNotFoundError("blocked transitive", name="numpy")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", missing_transitive)
    with pytest.raises(ModuleNotFoundError) as caught:
        extract_op_type(FakeNode())
    assert caught.value.name == "numpy"


def test_failed_onnx_symbolic_registration_retries_after_success(monkeypatch):
    import torch.onnx

    _reset_export_state()
    op = _cfg_op("cfg_symbolic_retry_split")
    attempts = []

    def register(*args, **kwargs):
        attempts.append(args[0])
        if len(attempts) == 1:
            raise RuntimeError("injected symbolic registration failure")

    monkeypatch.setattr(torch.onnx, "register_custom_op_symbolic", register)
    with pytest.raises(RuntimeError, match="injected symbolic registration failure"):
        finalize_pending_ops()
    assert _completion_for_test(op) == frozenset()
    assert op._torch_op_qualname not in _ONNX_OPSET_FLOORS
    finalize_pending_ops()
    assert _completion_for_test(op) == frozenset({"onnx_spec"})
    assert _ONNX_OPSET_FLOORS[op._torch_op_qualname] == 12
    finalize_pending_ops()
    assert attempts == [op._torch_op_qualname, op._torch_op_qualname]


def test_onnx_spec_requires_torch_op_qualname():
    with pytest.raises(ValueError):
        ExportedCustomOp(onnx_spec=OnnxSymbolicSpec(op_type="X", opset_version=12),
                         kernel=_kernel, infer_shape=_infer_shape, infer_dtype=_infer_dtype)


def test_kernel_name_cannot_be_set_manually(spy):
    # The constructor takes no free-form node-meta overrides: an author-supplied name is rejected by the
    # keyword-only signature itself.
    with pytest.raises(TypeError):
        ExportedCustomOp(kernel_name="pinned", torch_op_qualname="pypto::cfg_kn2",
                onnx_spec=OnnxSymbolicSpec(op_type="X", opset_version=12),
                kernel=_kernel, infer_shape=_infer_shape, infer_dtype=_infer_dtype)


def test_manual_torch_op_qualname_is_not_overwritten(spy):
    # A hand-written @torch.library op (escape hatch) — construction must skip synthesizing the torch op.
    @torch.library.custom_op("pypto::cfg_manual1", mutates_args=())
    def _manual(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(a)

    @torch.library.register_fake("pypto::cfg_manual1")
    def _manual_fake(a, b):
        return torch.empty_like(a)

    # Construction must NOT raise "already registered": the existence probe skips the torch-op synth.
    _cfg_op("cfg_manual1")
    finalize_pending_ops()
    assert hasattr(torch.ops.pypto, "cfg_manual1")


def test_opset_floor_records_and_resets():
    _reset_onnx_opset_floors()
    assert recorded_onnx_opset_floor(["pypto::a"]) is None
    _ONNX_OPSET_FLOORS["pypto::a"] = 12
    _ONNX_OPSET_FLOORS["pypto::b"] = 17
    assert recorded_onnx_opset_floor(["pypto::a", "pypto::b"]) == 17
    _reset_onnx_opset_floors()
    assert recorded_onnx_opset_floor(["pypto::a"]) is None


def test_a_rejected_declaration_enqueues_nothing():
    """A rejected operator must leave the pending-operator list unchanged.

    Entries are _PendingOp wrappers; their op field holds the authoring object.
    Read the Torch name from that object, not from its wrapper.
    Check both the rejected name's absence and the total number of entries.
    This catches an invalid declaration being queued before validation finishes.
    """
    before = len(_PENDING_OPS)
    with pytest.raises(ValueError, match="duplicate"):
        ExportedCustomOp(torch_op_qualname="pypto::cfg_dupe1",
                         onnx_spec=OnnxSymbolicSpec(op_type="XCustomOp", opset_version=12),
                         kernel=_kernel, infer_shape=_infer_shape, infer_dtype=_infer_dtype,
                         attrs=[AttrSpec("bias", "Int", 0), AttrSpec("bias", "Int", 1)])
    assert not any(getattr(item.op, "_torch_op_qualname", None) == "pypto::cfg_dupe1"
                   for item in _PENDING_OPS)
    assert len(_PENDING_OPS) == before


_IMPORT_PROBE = textwrap.dedent('''
    import json, os, sys
    overlay = os.environ.get("PYPTO_TEST_EXTENSION_ROOT")
    if overlay:
        import pypto
        import pypto.extensions
        pypto.__path__.insert(0, overlay + "/pypto")
        pypto.extensions.__path__.insert(0, overlay + "/pypto/extensions")
    target = sys.argv[1]
    blocked = sys.argv[2:]

    class _Block:
        def find_module(self, name, path=None):
            return self.find_spec(name, path)
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in blocked:
                raise ImportError("blocked by the import probe: " + name)
            return None

    sys.meta_path.insert(0, _Block())
    for _m in target.split(","):
        __import__(_m)
    pkg = "pypto.extensions.torch_custom_op_litenpu"
    print("PROBE " + json.dumps({
        "target": target,
        "blocked": blocked,
        "root_initialized": pkg in sys.modules,
        "onnx_export_initialized": pkg + ".onnx.export" in sys.modules,
        "common_initialized": pkg + ".common" in sys.modules,
        "run_initialized": pkg + ".common.run" in sys.modules,
        "torch_onnx_initialized": "torch.onnx" in sys.modules,
        "torch_npu_initialized": "torch_npu" in sys.modules,
        "format_handler_keys": list(sys.modules[pkg + ".common._format_adapter"]._HANDLERS)
            if pkg + ".common._format_adapter" in sys.modules else None,
    }), flush=True)
''')


def _import_probe(target, *blocked):
    # Disable Torch's automatic device-backend loading for this import test.
    # Otherwise importing Torch on an NPU host can import torch_npu independently
    # of this package, obscuring which imports the package itself requires.
    proc = subprocess.run([sys.executable, "-c", _IMPORT_PROBE, target, *blocked],
                          capture_output=True, text=True, timeout=600,
                          env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"})
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("PROBE ")), None)
    assert line is not None, (
        f"import probe for {target!r} (blocked={list(blocked)}) printed no result; rc={proc.returncode}\n"
        f"{proc.stderr[-2000:]}"
    )
    return json.loads(line[len("PROBE "):])


@pytest.mark.parametrize("target", [
    "pypto.extensions.torch_custom_op_litenpu",
    "pypto.extensions.torch_custom_op_litenpu.common.attr_spec",
])
def test_the_package_has_no_importable_leaf(target):
    """Importing a submodule also initializes the package and registers the ONNX handler.

    Run each import in a fresh interpreter and inspect sys.modules.
    Check the handler registry as well as whether the submodule imported.
    Include common.attr_spec to verify that importing it still runs
    the package initializer.
    """
    obs = _import_probe(target)
    assert obs["root_initialized"] is True
    assert obs["common_initialized"] is True
    assert obs["onnx_export_initialized"] is True, (
        "a deep import did not install the ONNX handler; the no-importable-leaf finding changed"
    )
    assert obs["format_handler_keys"] == ["onnx_spec"]


def test_optional_run_and_onnx_dependencies_are_not_imported_by_the_package():
    """Package import does not load torch.onnx, torch_npu or common.run.

    Check sys.modules in a fresh interpreter after importing the package.
    Torch itself is required by common modules and is allowed in this test.
    Only the export-specific and execution-specific modules must remain unloaded.
    """
    obs = _import_probe("pypto.extensions.torch_custom_op_litenpu")
    assert obs["torch_onnx_initialized"] is False, (
        "importing the package pulled in torch.onnx; the ONNX symbolic registration is no longer "
        "deferred to synthesis time"
    )
    assert obs["torch_npu_initialized"] is False
    assert obs["run_initialized"] is False, (
        "importing the package pulled in common.run, so the run path is no longer deferred"
    )


def test_torch_npu_is_not_required_to_import_the_package():
    """Blocking ``torch_npu`` outright must leave the package importable: it is a run-route dependency."""
    obs = _import_probe("pypto.extensions.torch_custom_op_litenpu", "torch_npu")
    assert obs["root_initialized"] is True
    assert obs["torch_npu_initialized"] is False


@pytest.mark.parametrize("order", [
    ["pypto.extensions.torch_custom_op_litenpu.onnx.export",
     "pypto.extensions.torch_custom_op_litenpu.common.exported_custom_op"],
], ids=["onnx_export_then_authoring"])
def test_import_order_does_not_change_what_initializes(order):
    """Package initialization must work regardless of which submodule is imported first.

    Python initializes parent packages before their submodules.
    An initializer that needs a partly loaded submodule can therefore fail in one order.
    Use a fresh interpreter for each order so an earlier import cannot hide that failure.
    """
    obs = _import_probe(",".join(order))
    assert (obs["root_initialized"], obs["onnx_export_initialized"],
            obs["format_handler_keys"]) == (True, True, ["onnx_spec"]), obs


def test_an_absent_onnx_handler_is_detected_at_finalize():
    """Raise when no registered format handler can finalize an export option."""
    from pypto.extensions.torch_custom_op_litenpu import finalize_pending_ops
    from pypto.extensions.torch_custom_op_litenpu.onnx._adapter import _register_builtin_onnx_handler

    _reset_export_state()
    _cfg_op("cfg_absent_hook_split")
    _reset_format_handlers_for_test()
    try:
        with pytest.raises(RuntimeError, match="no format handler claims export option 'onnx_spec'"):
            finalize_pending_ops()
    finally:
        _register_builtin_onnx_handler()
    _reset_export_state()


def test_duplicate_format_handler_registration_refuses_but_repeating_the_same_handler_is_idempotent():
    """Reject a second handler for the same key; allow re-registering the same handler object."""
    from pypto.extensions.torch_custom_op_litenpu.common import _format_adapter as _adapter
    from pypto.extensions.torch_custom_op_litenpu.onnx._adapter import _ONNX_HANDLER

    _adapter._register_format_handler(_ONNX_HANDLER)
    try:
        replacement = _adapter._FormatHandler("onnx_spec", lambda op, spec: None, lambda: None,
                                               lambda value: False, lambda value, key: "",
                                               lambda value: False, lambda value: iter(()))
        with pytest.raises(RuntimeError, match="already registered"):
            _adapter._register_format_handler(replacement)
    finally:
        _reset_export_state()


def test_blocking_a_genuinely_required_module_is_detected():
    """The control for the probe itself: blocking ``pypto`` must make the probe fail, not pass silently."""
    proc = subprocess.run([sys.executable, "-c", _IMPORT_PROBE,
                           "pypto.extensions.torch_custom_op_litenpu", "pypto"],
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode != 0
    assert "PROBE " not in proc.stdout
    assert "blocked by the import probe" in proc.stderr
