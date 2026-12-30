# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
"""AutoCV synchronization constraints before candidate projection."""

from unittest.mock import patch

from pypto_pro._errors import InvalidArgument, InvalidOperation, InvalidType, NotSupported
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest

from pypto.pypto_impl import ir

CORES = (ir.SectionKind.Cube, ir.SectionKind.Vector)


@pytest.mark.parametrize("target", CORES)
@pytest.mark.parametrize("side", [None, "cube", "vector"])
@pytest.mark.parametrize("auto_cv", [False, True])
def test_common_sync_calls_keep_id_operands_and_only_encode_execute_on_in_auto_cv(target, side, auto_cv):
    @pl.jit(auto_cv=auto_cv, auto_mutex=False)
    def kernel(event: pl.DT_INT32):
        pl.system.bar_all(execute_on=side)
        pl.system.bar_mte2(execute_on=side)
        pl.system.bar_mte3(execute_on=side)
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=event, execute_on=side)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=event, execute_on=side)
        pl.system.set_cross_core(pipe=pl.PipeType.MTE2, event_id=3, execute_on=side)
        pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=3, execute_on=side)
        pl.system.set_cross_core(pipe=pl.PipeType.MTE2, event_id=event, execute_on=side)
        pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=event, execute_on=side)
        pl.system.mutex_lock(pipe=pl.PipeType.MTE2, mutex_id=event, execute_on=side)
        pl.system.mutex_unlock(pipe=pl.PipeType.MTE2, mutex_id=event, execute_on=side)

    with patch.object(ir, "project_auto_cv_program", wraps=ir.project_auto_cv_program) as project:
        parsed = parse_target_program(kernel, target)
    projected, matched = parsed.program, parsed.matched
    program = project.call_args.args[0] if auto_cv else projected
    function = program.get_function("kernel")
    calls = [stmt.value for stmt in function.body.stmts if isinstance(stmt, ir.AssignStmt)]
    assert [call.name for call in calls] == [
        "system.bar_all", "system.bar_mte2", "system.bar_mte3",
        "system.sync_src_dyn", "system.sync_dst_dyn",
        "system.set_cross_core", "system.wait_cross_core",
        "system.set_cross_core_dyn", "system.wait_cross_core_dyn",
        "system.mutex_lock_dyn", "system.mutex_unlock_dyn",
    ]
    for call in calls:
        if not auto_cv or side is None:
            assert "execute_on" not in call.kwargs
        else:
            assert call.kwargs["execute_on"] == side
        if call.name.endswith("_dyn"):
            assert len(call.args) == 1 and call.args[0] is function.params[0]
        else:
            assert not call.args
            if call.name.endswith("cross_core"):
                assert call.kwargs["event_id"] == 3

    # Only full validation checks the common calls against the candidate target.
    if not auto_cv or side is None or side == target.name.lower():
        assert projected is not None
        assert matched is auto_cv
        ir.Pass.validate_target_ops(target)(program)
    else:
        assert projected is None
        assert not matched
        with pytest.raises(ValueError, match=f"cannot execute on {target.name}"):
            ir.Pass.validate_target_ops(target)(program)


@pytest.mark.parametrize("target", CORES)
@pytest.mark.parametrize("side", [None, "cube", "vector"])
@pytest.mark.parametrize("auto_cv", [False, True])
def test_section_checks_execute_on_only_in_auto_cv(target, side, auto_cv):
    @pl.jit(auto_cv=auto_cv, auto_mutex=False)
    def kernel():
        with pl.section_cube():
            pl.system.bar_mte2(execute_on=side)
        with pl.section_vector():
            pl.system.bar_mte2(execute_on=side)

    if auto_cv and side is not None and side != target.name.lower():
        with pytest.raises(InvalidOperation, match=f"cannot execute on {target.name}.*execute_on"):
            parse_target_program(kernel, target)
        return

    parsed = parse_target_program(kernel, target)
    program = parsed.program
    assert parsed.matched
    assert str(program).count("system.bar_mte2(") == 1
    if not auto_cv:
        assert "execute_on" not in str(program)
    ir.Pass.validate_target_ops(target)(program)


@pytest.mark.parametrize("auto_cv", [True, False])
def test_explicit_none_and_omission_produce_the_same_ir(auto_cv):
    @pl.jit(auto_cv=auto_cv, auto_mutex=False)
    def kernel():
        pl.system.bar_all()
        pl.system.bar_all(execute_on=None)

    program = parse_target_program(kernel, ir.SectionKind.Cube).program
    assert str(program).count("system.bar_all();") == 2
    assert "execute_on" not in str(program)


@pytest.mark.parametrize(
    "side, error",
    [
        ("both", InvalidArgument), ("Cube", InvalidArgument), ("", InvalidArgument),
        (1, InvalidType), (True, InvalidType),
    ],
)
def test_invalid_execute_on(side, error):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.bar_all(execute_on=side)

    with pytest.raises(error, match="execute_on"):
        parse_target_program(kernel, ir.SectionKind.Cube)


@pytest.mark.parametrize("options", [{}, {"auto_cv": False}, {"auto_cv": True}], ids=["default", "off", "on"])
def test_execute_on_cannot_be_a_runtime_value(options):
    @pl.jit(auto_mutex=False, **options)
    def kernel(side: pl.DT_INT32):
        pl.system.bar_all(execute_on=side)

    with pytest.raises(InvalidType, match="execute_on"):
        parse_target_program(kernel, ir.SectionKind.Cube)


def test_legacy_sync_uses_the_section_pipe_rules_even_with_execute_on():
    @pl.jit(auto_cv=False, auto_mutex=False)
    def kernel():
        with pl.section_vector():
            pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=0, execute_on="cube")
        with pl.section_cube():
            pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=0, execute_on="vector")

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    assert "system.sync_src_dyn(" in str(program)
    assert "execute_on" not in str(program)
    with pytest.raises(NotSupported, match="unsupported synchronization path on AIC"):
        parse_target_program(kernel, ir.SectionKind.Cube)


def test_sync_path_must_be_legal_on_the_requested_core():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=0, execute_on="cube")

    with pytest.raises(InvalidOperation, match="neither core.*execute_on"):
        parse_target_program(kernel, ir.SectionKind.Vector)


@pytest.mark.parametrize("target", CORES)
@pytest.mark.parametrize("kind", ["mutex", "cross_core"])
def test_impossible_request_fails_even_in_common_code(target, kind):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        if kind == "mutex":
            pl.system.mutex_lock(pipe=pl.PipeType.V, mutex_id=0, execute_on="cube")
        else:
            pl.system.set_cross_core(
                pipe=pl.PipeType.MTE2, event_id=0, sync_mode=pl.CrossCoreSyncMode.INTER_SUBBLOCK, execute_on="cube",
            )

    with pytest.raises(InvalidOperation, match="neither core.*execute_on"):
        parse_target_program(kernel, target)


@pytest.mark.parametrize("options", [{}, {"auto_cv": False}], ids=["default", "disabled"])
def test_legacy_execute_on_does_not_restrict_either_target(options):
    @pl.jit(**options)
    def kernel():
        pl.system.bar_all(execute_on="cube")
        pl.system.bar_all(execute_on="vector")
        pl.system.bar_all(execute_on="both")

    for target in CORES:
        program = parse_target_program(kernel, target).program
        body = program.get_function("kernel").body
        calls = [s.value for s in body.stmts if isinstance(s, ir.AssignStmt)]
        assert len(calls) == 3
        assert all(c.name == "system.bar_all" and not c.args and not c.kwargs for c in calls)
        ir.Pass.validate_target_ops(target)(program)


@pytest.mark.parametrize("options", [{}, {"auto_cv": False}], ids=["default", "disabled"])
@pytest.mark.parametrize("side", [1, True])
def test_legacy_execute_on_keeps_declared_type_check(options, side):
    @pl.jit(**options)
    def kernel():
        pl.system.bar_all(execute_on=side)

    with pytest.raises(InvalidType, match="execute_on"):
        parse_target_program(kernel, ir.SectionKind.Cube)


@pytest.mark.parametrize("auto_cv", [False, True])
def test_cube_only_barrier_never_accepts_execute_on(auto_cv):
    @pl.jit(auto_cv=auto_cv)
    def kernel():
        pl.system.bar_m(execute_on="cube")

    with pytest.raises(InvalidArgument, match="unexpected keyword argument 'execute_on'"):
        parse_target_program(kernel, ir.SectionKind.Cube)


@pytest.mark.parametrize("event_id", [16, 31])
@pytest.mark.parametrize("side", [None, "cube"])
def test_unicast_high_event_ids_select_cube(event_id, side):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.set_cross_core(
            pipe=pl.PipeType.MTE3, event_id=event_id, sync_mode=pl.CrossCoreSyncMode.UNICAST_BLOCK, execute_on=side,
        )
        pl.system.wait_cross_core(
            pipe=pl.PipeType.MTE3, event_id=event_id, sync_mode=pl.CrossCoreSyncMode.UNICAST_BLOCK, execute_on=side,
        )

    cube = parse_target_program(kernel, ir.SectionKind.Cube).program
    assert "system.set_cross_core(" in str(cube) and "system.wait_cross_core(" in str(cube)
    assert parse_target_program(kernel, ir.SectionKind.Vector).program is None


def test_unicast_high_event_id_rejects_vector_request():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.set_cross_core(
            pipe=pl.PipeType.MTE3, event_id=16, sync_mode=pl.CrossCoreSyncMode.UNICAST_BLOCK, execute_on="vector",
        )

    with pytest.raises(InvalidOperation, match="neither core.*execute_on"):
        parse_target_program(kernel, ir.SectionKind.Vector)
