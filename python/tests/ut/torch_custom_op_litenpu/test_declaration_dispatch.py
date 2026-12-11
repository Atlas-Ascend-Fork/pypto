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
"""Test declaration values, dispatch routes, registration and error timing.

Replace common.run.run_op to observe whether dispatch chooses PyPTO execution
or the eager Torch callback. Assertions compare concrete results and calls.
Torch registrations remain process-global, so tests use distinct decl_ names
unless they deliberately test registration of the same name again.
"""
import itertools
import logging

import pytest
import torch

import pypto
from pypto.extensions.torch_custom_op_litenpu import AttrSpec, ExportedCustomOp
from pypto.extensions.torch_custom_op_litenpu.common import run as _run
from pypto.extensions.torch_custom_op_litenpu.common import torch_op as _torch_op
from pypto.extensions.torch_custom_op_litenpu.common.exported_custom_op import exporting_scope
from pypto.extensions.torch_custom_op_litenpu.common.finalize import _reset_export_state

_counter = itertools.count()


def _uniq(stem):
    return f"pypto::decl_{stem}_{next(_counter)}"


# ── module-scope authoring fns (the tracer reads their source off disk) ───────────────────────────────
def _plain_factory(shapes, dtypes, soc_version, run_mode=pypto.RunMode.SIM):
    dtype = dtypes[0]

    @pypto.frontend.jit(codegen_options={"soc_version": soc_version},
                        runtime_options={"run_mode": run_mode})
    def plain_inner(a: pypto.Tensor([...], dtype), b: pypto.Tensor([...], dtype),
                    out: pypto.Tensor([...], dtype)):
        pypto.set_vec_tile_shapes(1, 4, 1, 64)
        out.move(a + b)
    return plain_inner


def _crop_factory(shapes, dtypes, attrs, soc_version, run_mode=pypto.RunMode.SIM):
    import json as _json
    dtype = dtypes[0]
    shape = shapes[0]
    h, w = _json.loads(attrs["crop_size"])

    @pypto.frontend.jit(codegen_options={"soc_version": soc_version},
                        runtime_options={"run_mode": run_mode})
    def crop_inner(x: pypto.Tensor([...], dtype), out: pypto.Tensor([...], dtype)):
        pypto.set_vec_tile_shapes(shape[0], shape[1], h, w)
        out[:] = x[:, :, :h, :w] * 2.0
    return crop_inner


def _unrecognized_factory(foo, bar, soc_version, run_mode=pypto.RunMode.SIM):
    """Return a JIT kernel from a factory with an unsupported parameter-name pattern.
    Kernel classification accepts it as a factory; calling-convention validation
    rejects its signature when export or execution requests that convention.
    """
    dtype = bar[0] if isinstance(bar, (list, tuple)) else bar

    @pypto.frontend.jit(codegen_options={"soc_version": soc_version},
                        runtime_options={"run_mode": run_mode})
    def unrecognized_inner(a: pypto.Tensor([...], dtype), b: pypto.Tensor([...], dtype),
                           out: pypto.Tensor([...], dtype)):
        pypto.set_vec_tile_shapes(1, 4, 1, 64)
        out.move(a + b)
    return unrecognized_inner


def _pair_infer_shape(a: torch.Size, b: torch.Size) -> torch.Size:
    return a


def _pair_infer_dtype(a: torch.dtype, b: torch.dtype) -> torch.dtype:
    return a


def _single_infer_dtype(x: torch.dtype) -> torch.dtype:
    return x


def _crop_infer_shape(x: torch.Size, crop_size: list) -> torch.Size:
    return torch.Size((x[0], x[1], crop_size[0], crop_size[1]))


def _plain_torch(a, b):
    return a + b


def _crop_torch(x, crop_size):
    return x[:, :, :crop_size[0], :crop_size[1]] * 2.0


def _declare_pair(qualname, **kw):
    return ExportedCustomOp(kernel=_plain_factory, infer_shape=_pair_infer_shape,
                            infer_dtype=_pair_infer_dtype, torch_defn=_plain_torch,
                            torch_op_qualname=qualname, **kw)


# ============================================================================
# 1. JIT option names and values retained when creating a wrapper
# ============================================================================

def _live_jit_option_params():
    import inspect
    return {
        n: p for n, p in inspect.signature(pypto.frontend.jit).parameters.items()
        if n != "func" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }


def test_jit_param_override_branch_carries_the_authors_value():
    """Check option attributes whose names differ from the usual _<parameter> convention.

    Read the installed frontend.jit signature to identify applicable overrides.
    An override for an absent parameter is reported and does not fail this test.
    That parameter is not visited when the wrapper's options are collected.

    For each present parameter, construct a real JIT wrapper with a chosen value.
    Check that the mapped wrapper attribute exists and retains that value.
    Then check that option collection returns it for the same parameter.
    This verifies values as well as the set of supported option names.
    """
    live = _live_jit_option_params()
    overrides = dict(_run._JIT_PARAM_ATTR_OVERRIDES)
    inert = sorted(set(overrides) - set(live))
    live_keys = sorted(set(overrides) & set(live))
    logging.info("OVERRIDE_TABLE live=%s inert=%s all_live_params=%s", live_keys, inert, sorted(live))

    def _body(a: pypto.Tensor([...], pypto.DT_FP16), out: pypto.Tensor([...], pypto.DT_FP16)):
        pypto.set_vec_tile_shapes(1, 4, 1, 64)
        out.move(a + a)

    for name in live_keys:
        attr = overrides[name]
        default = live[name].default
        assert isinstance(default, bool), (
            f"override parameter {name!r} default {default!r} is not a bool; this control flips a bool"
        )
        probe = pypto.frontend.jit(
            runtime_options={"run_mode": pypto.RunMode.SIM}, **{name: not default},
        )(_body)
        assert hasattr(probe, attr), (
            f"_JIT_PARAM_ATTR_OVERRIDES maps the LIVE jit parameter {name!r} to {attr!r}, which the "
            f"wrapper does not expose; the re-wrap would raise for every DIRECT kernel"
        )
        carried = _run._collect_decorator_options(probe)
        assert carried[name] is (not default), (
            f"the override branch for {name!r} carried {carried[name]!r}, not the author's {not default!r}"
        )




def test_collect_decorator_options_carries_a_scalar_option():
    """Check that a non-default scalar JIT option survives creation of a new wrapper.

    Use an option stored under the usual _<parameter> attribute.
    This covers a scalar value rather than a dictionary-valued option.
    """
    live = _live_jit_option_params()
    scalars = [n for n in live if not n.endswith("_options")]
    # Choose a boolean-defaulted option so its opposite is a valid non-default value.
    # The test reports an unavailable candidate rather than guessing values for
    # frontend options whose accepted values it does not know.
    flippable = [n for n in scalars if isinstance(live[n].default, bool)]
    logging.info("SCALAR_JIT_OPTIONS scalars=%s flippable=%s", sorted(scalars), sorted(flippable))
    if not flippable:
        pytest.skip(
            f"pypto.frontend.jit declares no boolean scalar option here (scalars={sorted(scalars)}), so "
            "no non-default scalar value can be carried through the re-wrap by this control"
        )

    def _body(a: pypto.Tensor([...], pypto.DT_FP16), out: pypto.Tensor([...], pypto.DT_FP16)):
        pypto.set_vec_tile_shapes(1, 4, 1, 64)
        out.move(a + a)

    for name in flippable:
        default = live[name].default
        probe = pypto.frontend.jit(
            runtime_options={"run_mode": pypto.RunMode.SIM}, **{name: not default},
        )(_body)
        carried = _run._collect_decorator_options(probe)
        assert name in carried, f"scalar jit option {name!r} was dropped by the re-wrap"
        assert carried[name] is (not default), (
            f"scalar jit option {name!r} came back as {carried[name]!r}, not the author's "
            f"{not default!r}: the re-wrap carried the key but not the value"
        )


# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# 2. the declared-attr representation an author reads back, and ListInt mutation
# ══════════════════════════════════════════════════════════════════════════════════════════════════════

def test_authoring_readback_is_the_authors_own_spec_objects():
    """``_attr_specs`` holds the author's OWN AttrSpec objects, with their own default representation.

    A normalized snapshot published here would change the representation an author reads back: a ListInt
    default written as a list would come back as a tuple. The identity check is what makes this a
    representation assertion rather than an equality one.
    """
    default_list = [4, 4]
    spec = AttrSpec("crop_size", "ListInt", default_list)
    op = ExportedCustomOp(kernel=_crop_factory, infer_shape=_crop_infer_shape,
                          infer_dtype=_single_infer_dtype, torch_defn=_crop_torch,
                          torch_op_qualname=_uniq("readback"), attrs=[spec])
    assert op._attr_specs[0] is spec
    assert type(op._attr_specs[0].default) is list
    assert op._attr_specs[0].default is default_list
    # The resolved declaration must reference the same objects, not a rewritten copy.
    assert op.declaration.attrs[0] is spec
    assert type(op.declaration.attrs[0].default) is list
    _reset_export_state()


def test_listint_default_mutation_readback_export_and_dispatch():
    """Check how changing a ListInt default affects stored and exported attributes.

    AttrSpec is frozen, but its default can contain a mutable list. Reading the declaration and exporting its
    record must reflect the changed list. Torch dispatch and shape inference instead use the attribute value
    supplied in the call. Check these results separately.
    """
    default_list = [4, 4]
    spec = AttrSpec("crop_size", "ListInt", default_list)
    qualname = _uniq("mutate")
    op = ExportedCustomOp(kernel=_crop_factory, infer_shape=_crop_infer_shape,
                          infer_dtype=_single_infer_dtype, torch_defn=_crop_torch,
                          torch_op_qualname=qualname, attrs=[spec])

    default_list.append(99)   # the mutation, after the op was declared

    # (1) authoring readback: the author's own object, so the mutation is visible.
    readback = list(op._attr_specs[0].default)
    assert readback == [4, 4, 99]

    # The declaration retains the same AttrSpec object as the public authoring object,
    # so both must expose the list mutation.
    declaration_reading = None
    declaration_reading = list(op.declaration.attrs[0].default)
    assert declaration_reading == readback, (
        "the resolved declaration disagrees with the authoring readback, so it snapshotted the "
        "declared default instead of referencing it"
    )

    # (3) the exported record: serialized from the live spec, so the mutation reaches the node.
    exported = op._attr_specs[0].to_json_dict()
    assert exported == {"name": "crop_size", "type": "ListInt", "default": [4, 4, 99]}

    # (4) the dispatched and inferred behaviour: driven by the CALL operand, never by the declared
    #     default, which is a GE-side emission default only. The mutated default must not change it.
    ns, name = qualname.split("::")
    x = torch.rand((1, 2, 8, 8), dtype=torch.float32)
    out = getattr(getattr(torch.ops, ns), name)(x, [2, 3])
    assert tuple(out.shape) == (1, 2, 2, 3), (
        "the dispatched shape followed something other than the call operand"
    )
    # The mutable default is visible through the stored AttrSpec and the export record.
    # Torch dispatch and shape inference use the explicit value passed in the call.
    # Changing the default list must not replace that call-time value.
    # Check stored values, serialized values and execution results separately.
    _reset_export_state()


# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# 3. execution-mode routing: which implementation actually ran
# ══════════════════════════════════════════════════════════════════════════════════════════════════════

class _RunRecorder:
    """Record calls that dispatch sends to common.run.run_op.

    The dispatcher imports run_op when called, so replacing it in common.run
    lets this test observe the route without running a kernel.
    """

    def __init__(self, raises=None):
        self.calls = []
        self._raises = raises

    def __call__(self, op, inputs, *, run_mode, soc_version=None, attrs=None):
        self.calls.append({"inputs": len(inputs), "run_mode": str(run_mode),
                           "soc_version": soc_version, "attrs": dict(attrs or {})})
        if self._raises is not None:
            raise self._raises
        return torch.zeros_like(inputs[0])


def test_run_context_routes_to_the_real_execution_implementation(monkeypatch):
    """Under a run context the call reaches ``run_op``, and the eager ``torch_defn`` does NOT run."""
    eager_calls = []

    def _counting_torch(a, b):
        eager_calls.append(1)
        return a + b

    qualname = _uniq("routes_run")
    ExportedCustomOp(kernel=_plain_factory, infer_shape=_pair_infer_shape,
                     infer_dtype=_pair_infer_dtype, torch_defn=_counting_torch,
                     torch_op_qualname=qualname)
    recorder = _RunRecorder()
    monkeypatch.setattr(_run, "run_op", recorder)
    ns, name = qualname.split("::")
    a = torch.rand((1, 4, 1, 64), dtype=torch.float16)
    b = torch.rand((1, 4, 1, 64), dtype=torch.float16)
    with _run.pypto_run_context(run_mode=pypto.RunMode.SIM, soc_version="Kirin9030"):
        out = getattr(getattr(torch.ops, ns), name)(a, b)
    assert len(recorder.calls) == 1, (
        "the run context did not reach the real execution implementation"
    )
    assert recorder.calls[0]["run_mode"] == str(pypto.RunMode.SIM)
    assert recorder.calls[0]["soc_version"] == "Kirin9030"
    assert not eager_calls, "the eager torch_defn ran although a run context was set"
    assert tuple(out.shape) == (1, 4, 1, 64)
    _reset_export_state()


def test_no_run_context_routes_to_the_eager_implementation(monkeypatch):
    """Check that a call without a run context uses the eager Torch implementation.

    The run_op recorder must remain unused while the eager callback records a call.
    Together these observations distinguish the two dispatch routes.
    """
    eager_calls = []

    def _counting_torch(a, b):
        eager_calls.append(1)
        return a + b

    qualname = _uniq("routes_eager")
    ExportedCustomOp(kernel=_plain_factory, infer_shape=_pair_infer_shape,
                     infer_dtype=_pair_infer_dtype, torch_defn=_counting_torch,
                     torch_op_qualname=qualname)
    recorder = _RunRecorder()
    monkeypatch.setattr(_run, "run_op", recorder)
    ns, name = qualname.split("::")
    a = torch.rand((1, 4, 1, 64), dtype=torch.float16)
    b = torch.rand((1, 4, 1, 64), dtype=torch.float16)
    out = getattr(getattr(torch.ops, ns), name)(a, b)
    assert not recorder.calls, "run_op was entered with no run context set"
    assert eager_calls == [1]
    torch.testing.assert_close(out.float(), (a + b).float())
    _reset_export_state()


def test_a_failed_real_launch_is_not_served_by_the_eager_implementation(monkeypatch):
    """A failure inside the run route propagates; it is never silently answered by ``torch_defn``."""
    eager_calls = []

    def _counting_torch(a, b):
        eager_calls.append(1)
        return a + b

    qualname = _uniq("no_fallback")
    ExportedCustomOp(kernel=_plain_factory, infer_shape=_pair_infer_shape,
                     infer_dtype=_pair_infer_dtype, torch_defn=_counting_torch,
                     torch_op_qualname=qualname)
    boom = _run.RunEnvError("simulated launch failure")
    monkeypatch.setattr(_run, "run_op", _RunRecorder(raises=boom))
    ns, name = qualname.split("::")
    a = torch.rand((1, 4, 1, 64), dtype=torch.float16)
    b = torch.rand((1, 4, 1, 64), dtype=torch.float16)
    with _run.pypto_run_context(run_mode=pypto.RunMode.SIM, soc_version="Kirin9030"):
        with pytest.raises(Exception, match="simulated launch failure"):
            getattr(getattr(torch.ops, ns), name)(a, b)
    assert not eager_calls, "a failed real launch fell back to the eager implementation"
    _reset_export_state()


def test_export_stub_route_only_without_a_torch_defn():
    """No context, no ``torch_defn``, exporting -> the infer-driven stub; outside export -> a clear raise."""
    qualname = _uniq("stub")
    ExportedCustomOp(kernel=_plain_factory, infer_shape=_pair_infer_shape,
                     infer_dtype=_pair_infer_dtype, torch_op_qualname=qualname)
    ns, name = qualname.split("::")
    a = torch.rand((1, 4, 1, 64), dtype=torch.float16)
    b = torch.rand((1, 4, 1, 64), dtype=torch.float16)
    with exporting_scope():
        out = getattr(getattr(torch.ops, ns), name)(a, b)
    assert tuple(out.shape) == (1, 4, 1, 64) and out.dtype == torch.float16
    with pytest.raises(RuntimeError, match="no torch_defn"):
        getattr(getattr(torch.ops, ns), name)(a, b)
    _reset_export_state()


def test_nested_run_contexts_and_exceptions_restore_the_outer_context():
    """A nested context restores the outer one, and an exception inside a context restores the prior one."""
    assert _run.get_run_context() is None
    with _run.pypto_run_context(run_mode=pypto.RunMode.SIM, soc_version="OuterSoc") as outer:
        assert _run.get_run_context() is outer
        with _run.pypto_run_context(run_mode=pypto.RunMode.SIM, soc_version="InnerSoc") as inner:
            assert _run.get_run_context() is inner
            assert inner.soc_version == "InnerSoc"
        assert _run.get_run_context() is outer
        assert outer.soc_version == "OuterSoc"
        with pytest.raises(ValueError, match="deliberate"):
            with _run.pypto_run_context(run_mode=pypto.RunMode.SIM, soc_version="Doomed"):
                raise ValueError("deliberate")
        assert _run.get_run_context() is outer
    assert _run.get_run_context() is None


# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# 4. registration: effective registrations, owners, and usability after a rejection
# ══════════════════════════════════════════════════════════════════════════════════════════════════════

def test_repeated_compatible_registration_keeps_one_schema_and_moves_the_owner():
    """Register the Torch name once; a compatible later declaration supplies subsequent calls."""
    qualname = _uniq("redeclare")
    first = _declare_pair(qualname)
    assert _torch_op._QUALNAME_TO_OP[qualname] is first
    ns, name = qualname.split("::")
    schema_after_first = str(getattr(getattr(torch.ops, ns), name)._schemas)

    second = _declare_pair(qualname)
    assert _torch_op._QUALNAME_TO_OP[qualname] is second, "the latest declaration must own run dispatch"
    assert len([q for q in _torch_op._QUALNAME_TO_OP if q == qualname]) == 1
    assert str(getattr(getattr(torch.ops, ns), name)._schemas) == schema_after_first, (
        "a second declaration changed the registered schema; torch cannot deregister one"
    )
    a = torch.rand((1, 4, 1, 64), dtype=torch.float16)
    b = torch.rand((1, 4, 1, 64), dtype=torch.float16)
    torch.testing.assert_close(
        getattr(getattr(torch.ops, ns), name)(a, b).float(), (a + b).float())
    _reset_export_state()


def test_manual_torch_library_registration_is_left_alone_and_not_tracked():
    """Keep an existing user-registered torch.library op and add no PyPTO dispatch binding."""
    qualname = _uniq("manual")
    ns, name = qualname.split("::")

    @torch.library.custom_op(qualname, mutates_args=(), schema="(Tensor x) -> Tensor")
    def _manual(x: torch.Tensor) -> torch.Tensor:
        return x * 3.0

    @torch.library.register_fake(qualname)
    def _manual_fake(x):
        return torch.empty_like(x)

    _declare_pair(qualname)
    assert qualname not in _torch_op._QUALNAME_TO_OP, (
        "pypto kept an owner entry for a qualname a hand-written op owns; nothing would ever read it"
    )
    x = torch.rand((1, 4, 1, 64), dtype=torch.float16)
    torch.testing.assert_close(
        getattr(getattr(torch.ops, ns), name)(x).float(), (x * 3.0).float())
    _reset_export_state()


def test_a_rejected_declaration_leaves_an_existing_usable_op_usable():
    """A later declaration that FAILS must not disturb an already-registered, working op."""
    good_qualname = _uniq("survivor")
    _declare_pair(good_qualname)
    ns, name = good_qualname.split("::")
    a = torch.rand((1, 4, 1, 64), dtype=torch.float16)
    b = torch.rand((1, 4, 1, 64), dtype=torch.float16)
    before = getattr(getattr(torch.ops, ns), name)(a, b)

    with pytest.raises(ValueError, match="crop_size"):
        ExportedCustomOp(kernel=_crop_factory, infer_shape=_crop_infer_shape,
                         infer_dtype=_single_infer_dtype, torch_defn=_crop_torch,
                         torch_op_qualname=_uniq("rejected"),
                         attrs=[AttrSpec("other", "Int", 0)])

    after = getattr(getattr(torch.ops, ns), name)(a, b)
    torch.testing.assert_close(before.float(), after.float())
    assert _torch_op._QUALNAME_TO_OP[good_qualname]._torch_op_qualname == good_qualname
    _reset_export_state()


# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# 5. error STAGE: an authoring diagnostic must not move earlier or later
# ══════════════════════════════════════════════════════════════════════════════════════════════════════

def test_unrecognized_factory_signature_is_not_rejected_at_authoring_time():
    """Reject an unsupported attr-free factory signature when the operator runs.

    Construction must succeed because it does not yet need the factory convention.
    The first run must raise the classifier's ValueError.
    Check its specific message so an unrelated earlier error cannot pass the test.
    """
    qualname = _uniq("late_signature")
    op = ExportedCustomOp(kernel=_unrecognized_factory, infer_shape=_pair_infer_shape,
                          infer_dtype=_pair_infer_dtype, torch_defn=_plain_torch,
                          torch_op_qualname=qualname)   # must NOT raise
    assert op is not None
    with pytest.raises(ValueError, match="unrecognized signature"):
        _run._build_compile_entry(op)
    _reset_export_state()


def test_attr_bearing_unrecognized_factory_is_rejected_at_authoring_time():
    """With attrs declared, the same factory IS rejected at construction: the stage differs by declaration."""
    with pytest.raises(ValueError, match="unrecognized signature"):
        ExportedCustomOp(kernel=_unrecognized_factory, infer_shape=_pair_infer_shape,
                         infer_dtype=_pair_infer_dtype, torch_defn=_plain_torch,
                         torch_op_qualname=_uniq("early_signature"),
                         attrs=[AttrSpec("bias", "Int", 0)])
    _reset_export_state()


def test_malformed_infer_shape_return_annotation_is_rejected_at_registration():
    """Reject a missing infer_shape return annotation with TypeError during registration."""
    def _unannotated_infer_shape(a: torch.Size, b: torch.Size):
        return a

    with pytest.raises(TypeError, match="return annotation"):
        ExportedCustomOp(kernel=_plain_factory, infer_shape=_unannotated_infer_shape,
                         infer_dtype=_pair_infer_dtype, torch_defn=_plain_torch,
                         torch_op_qualname=_uniq("no_return_ann"))
    _reset_export_state()
