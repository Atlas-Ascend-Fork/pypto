# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
"""Check the selected target set, final IR and generated kernel together."""
import importlib

from pypto_pro import interop
from pypto_pro._errors import InvalidOperation, InvalidVal
import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
import pytest

from pypto.pypto_impl import ir

jit = importlib.import_module("pypto_pro.runtime.jit")
CUBE, VECTOR = ir.SectionKind.Cube, ir.SectionKind.Vector


def _parse_programs(kernel, **kwargs):
    return jit._parse_target_programs(kernel, jit.extract_func_source_info(kernel._func), **kwargs)


@pytest.mark.parametrize("side,expected", [(None, (CUBE, VECTOR)), ("cube", (CUBE,)), ("vector", (VECTOR,))])
@pytest.mark.parametrize("mutex", [False, True])
def test_projected_sync_reuses_the_event_and_preserves_call_order(tmp_path, side, expected, mutex):
    @pl.jit(auto_cv=True, auto_mutex=mutex)
    def kernel(event: pl.DT_INT32):
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=event, execute_on=side)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=event, execute_on=side)

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    assert tuple(prepared.programs) == expected
    for program in prepared.programs.values():
        function = program.get_function("kernel")
        calls = [s.value for s in function.body.stmts if isinstance(s, ir.AssignStmt)]
        assert [c.name for c in calls] == ["system.sync_src_dyn", "system.sync_dst_dyn"]
        assert all(len(c.args) == 1 and c.args[0] is function.params[0] for c in calls)
    generated = jit._codegen(prepared)
    assert (generated.has_cube, generated.has_vector) == (CUBE in expected, VECTOR in expected)


@pytest.mark.parametrize("enabled", [None, True, False])
def test_common_printf_is_filtered_at_codegen(tmp_path, enabled):
    @pl.jit(auto_cv=True, auto_mutex=False, enable_debug_print=enabled)
    def kernel():
        pl.system.bar_m()
        pl.printf("auto_cv_debug\n")

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    # enable_debug_print controls C++ emission after both targets have been projected.
    assert tuple(prepared.programs) == (CUBE, VECTOR)
    generated = jit._codegen(prepared)
    assert generated.has_cube and generated.has_vector
    assert generated.needs_print_debug == (enabled is not False)
    assert generated.content.count("auto_cv_debug") == (0 if enabled is False else 2)


@pytest.mark.parametrize("enabled", [True, False])
def test_sanitizer_only_instruments_active_target(tmp_path, enabled):
    @pl.jit(auto_cv=True, auto_mutex=False, sanitizer=enabled)
    def kernel(x: pl.Tensor[[1, 64], pl.DT_FP32]):
        tile = pl.make_tile(pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec), addr=0)
        pl.load(tile, x, [0, 0])

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    assert tuple(prepared.programs) == (VECTOR,)
    function = prepared.programs[VECTOR].get_function("kernel")
    assert len(function.params) == (3 if enabled else 1)
    calls = [s.value.name for s in function.body.stmts if isinstance(s, ir.AssignStmt) and isinstance(s.value, ir.Call)]
    assert calls.count("block.load") == 1
    assert ("block.sanitizer_log" in calls) == enabled
    generated = jit._codegen(prepared)
    assert generated.sanitizer == enabled
    assert generated.has_vector and not generated.has_cube


@pytest.mark.parametrize("stamp", [-1, 0, 4095, 4096])
def test_stamp_bounds_and_repeated_projection(stamp):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.mark_stamp(pl.PipeType.M, stamp)
        pl.mark_stamp(pl.PipeType.V, stamp)

    if stamp < 0 or stamp > 4095:
        with pytest.raises(InvalidVal, match="mark_stamp"):
            _parse_programs(kernel)
        return
    for _ in range(2):
        programs, _, _ = _parse_programs(kernel)
        assert tuple(programs) == (CUBE, VECTOR)
        for core, pipe in [(CUBE, pl.PipeType.M), (VECTOR, pl.PipeType.V)]:
            body = programs[core].get_function("kernel").body
            calls = [s.value for s in body.stmts if isinstance(s, ir.AssignStmt)]
            assert [c.name for c in calls] == ["system.mark_stamp"]
            assert calls[0].kwargs["stamp_id"] == stamp
            assert calls[0].kwargs["pipe"] == int(pipe)


@pytest.mark.parametrize("side,cores", [(None, ("aic", "aiv")), ("cube", ("aic",)), ("vector", ("aiv",))])
def test_export_device_and_jit_agree_on_topology(tmp_path, side, cores):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.bar_all(execute_on=side)

    exported = interop.export_device(kernel, shapes={})
    assert exported.cores == cores
    generated = jit._codegen(jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path)))
    assert (generated.has_cube, generated.has_vector) == ("aic" in cores, "aiv" in cores)


@pytest.mark.parametrize("mode,expected", [
    (pl.SyncCoreType.AIC_ONLY, (CUBE,)),
    (pl.SyncCoreType.AIV_ONLY, (VECTOR,)),
    (pl.SyncCoreType.MIX, (CUBE, VECTOR)),
])
def test_sync_all_activates_exact_participants(mode, expected):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.sync_all(core_type=mode)

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == expected
    for program in programs.values():
        body = program.get_function("kernel").body
        calls = [s.value for s in body.stmts if isinstance(s, ir.AssignStmt)]
        assert [c.name for c in calls] == ["system.sync_all"]


def test_projected_branches_preserve_polarity():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(flag: pl.DT_BOOL):
        if flag:
            pl.system.bar_m()
        else:
            pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (CUBE, VECTOR)
    for target, program in programs.items():
        function = program.get_function("kernel")
        branch, ret = function.body.stmts
        assert isinstance(ret, ir.ReturnStmt)
        assert isinstance(branch, ir.IfStmt) and branch.condition is function.params[0]
        arms = [[s.value.name for s in arm.stmts if isinstance(s, ir.AssignStmt)]
                for arm in (branch.then_body, branch.else_body)]
        assert arms == ([["system.bar_m"], []] if target == CUBE else [[], ["system.sync_all"]])


@pytest.mark.parametrize("consumer", ["cube", "vector"])
def test_vector_only_guard_is_checked_after_projection(consumer):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        tile = pl.make_tile(pl.TileType(shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=0)
        if pl.getval(tile, 0) > 0:
            pl.system.bar_all(execute_on=consumer)

    if consumer == "cube":
        with pytest.raises(InvalidOperation, match="cannot execute on Cube"):
            _parse_programs(kernel)
    else:
        programs, _, _ = _parse_programs(kernel)
        assert tuple(programs) == (VECTOR,)
