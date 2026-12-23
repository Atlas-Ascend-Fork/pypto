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
"""Tests for system operation DSL parsing and unified printing."""

import pypto_pro
from pypto_pro import ir
from pypto_pro._errors import InvalidArgument, InvalidOperation, InvalidType, InvalidVal, NotSupported, OutOfRange
from pypto_pro.ir.op import system_ops
import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
import pytest
from test_common import capture_codegen_targets


def _const_int(value: int):
    return pypto_pro.ir.ConstInt(value, pypto_pro.ir.DataType.INT64, pypto_pro.ir.Span.unknown())


@pytest.mark.parametrize("operation", ["set", "get", "reset"])
@pytest.mark.parametrize("bit", [302, -210])
def test_ctrl_spr_invalid_indices_rejected_during_dsl_parse(operation, bit):
    @pl.jit(auto_mutex=False)
    def kernel():
        if operation == "set":
            pl.set_ctrl_spr(bit, bit, 1)
        elif operation == "get":
            pl.get_ctrl_spr(bit, bit)
        else:
            pl.reset_ctrl_spr(bit, bit)

    with pytest.raises(InvalidVal, match="start_bit"):
        kernel.to_kernel_def().parse_target_program(ir.SectionKind.Cube)


@pytest.mark.parametrize(
    ("operation", "arguments", "expected"),
    [
        (system_ops.enable_hf32, (), [46, 46, 1]),
        (system_ops.disable_hf32, (), [46, 46, 0]),
        (system_ops.set_hf32_round_mode, (pl.HF32RoundMode.NEAREST_AWAY,), [47, 47, 1]),
        (system_ops.set_hf32_round_mode, (pl.HF32RoundMode.NEAREST_EVEN,), [47, 47, 0]),
    ],
)
def test_hf32_helpers_build_valueless_ctrl_writes(operation, arguments, expected):
    call = operation(*arguments)
    assert call.name == "set_ctrl_spr"
    assert [arg.value for arg in call.args] == expected
    assert isinstance(call.type, ir.NoneType)


def test_mm_layout_transform_dsl_routes_ctrl_on_both_targets(tmp_path):
    @pl.jit(auto_mutex=False)
    def kernel():
        with pl.section_cube():
            pl.system.set_mm_layout_transform(enabled=True)
            pl.system.set_mm_layout_transform(enabled=False)
        with pl.section_vector():
            pl.system.set_mm_layout_transform(enabled=True)
            pl.system.set_mm_layout_transform(enabled=False)

    cube, vector = capture_codegen_targets(kernel.to_kernel_def(), NpuArch.DAV_3510, str(tmp_path))
    for target in (cube, vector):
        assert target is not None
        instructions = [line.strip() for line in target.content.splitlines() if "set_ctrl(" in line]
        assert instructions == [
            "set_ctrl(sbitset1(get_ctrl(), 51));",
            "set_ctrl(sbitset0(get_ctrl(), 51));",
        ]


def test_hf32_dsl_preserves_configuration_order_through_codegen(tmp_path):
    @pl.jit(auto_mutex=False)
    def kernel():
        with pl.section_cube():
            pl.system.enable_hf32()
            pl.system.set_hf32_round_mode(pl.HF32RoundMode.NEAREST_AWAY)
            pl.system.bar_m()
            pl.system.disable_hf32()
            pl.system.enable_hf32()
            pl.system.set_hf32_round_mode(round_mode=pl.HF32RoundMode.NEAREST_EVEN)
            pl.system.bar_m()
            pl.system.disable_hf32()

    cube, vector = capture_codegen_targets(kernel.to_kernel_def(), NpuArch.DAV_3510, str(tmp_path))
    assert cube is not None and vector is None
    # Compare the complete control/barrier sequence, without coupling to kernel boilerplate.
    instructions = [line.strip() for line in cube.content.splitlines()
                    if "set_ctrl(" in line or "pipe_barrier(" in line]
    assert instructions == [
        "set_ctrl(sbitset1(get_ctrl(), 46));",
        "set_ctrl(sbitset1(get_ctrl(), 47));",
        "pipe_barrier(PIPE_M);",
        "set_ctrl(sbitset0(get_ctrl(), 46));",
        "set_ctrl(sbitset1(get_ctrl(), 46));",
        "set_ctrl(sbitset0(get_ctrl(), 47));",
        "pipe_barrier(PIPE_M);",
        "set_ctrl(sbitset0(get_ctrl(), 46));",
    ]


@pytest.mark.parametrize(
    "sync_mode",
    [
        pl.CrossCoreSyncMode.INTER_BLOCK,
        pl.CrossCoreSyncMode.INTER_SUBBLOCK,
    ],
)
def test_set_cross_core_s_rejects_ffts_modes(sync_mode):
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        pl.system.set_cross_core(pipe=pl.PipeType.S, event_id=0, sync_mode=sync_mode)

    with pytest.raises(NotSupported, match="set_cross_core supports PipeType.S only"):
        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_set_cross_core_s_accepts_default_mode_in_parser():
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        pl.system.set_cross_core(pipe=pl.PipeType.S, event_id=0)

    func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_set_cross_core_s_accepts_unicast_mode():
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        pl.system.set_cross_core(
            pipe=pl.PipeType.S,
            event_id=0,
            sync_mode=pl.CrossCoreSyncMode.UNICAST_BLOCK,
        )

    func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


@pytest.mark.parametrize(
    "sync_mode",
    [
        pl.CrossCoreSyncMode.INTER_BLOCK,
        pl.CrossCoreSyncMode.INTER_SUBBLOCK,
        pl.CrossCoreSyncMode.INTRA_BLOCK,
        pl.CrossCoreSyncMode.UNICAST_BLOCK,
    ],
)
def test_wait_cross_core_s_accepts_all_modes(sync_mode):
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=0, sync_mode=sync_mode)

    func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


@pytest.mark.parametrize("operation", ["set", "wait"])
@pytest.mark.parametrize("event_id", [16, 31])
def test_cross_core_cube_unicast_accepts_aic_event_ids(operation, event_id):
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        if operation == "set":
            pl.system.set_cross_core(
                pipe=pl.PipeType.MTE3,
                event_id=event_id,
                sync_mode=pl.CrossCoreSyncMode.UNICAST_BLOCK,
            )
        else:
            pl.system.wait_cross_core(
                pipe=pl.PipeType.MTE3,
                event_id=event_id,
                sync_mode=pl.CrossCoreSyncMode.UNICAST_BLOCK,
            )

    func.to_kernel_def().parse_target_program(ir.SectionKind.Cube)


@pytest.mark.parametrize("operation", ["set", "wait"])
@pytest.mark.parametrize(
    ("target", "sync_mode", "event_id", "limit"),
    [
        (ir.SectionKind.Cube, pl.CrossCoreSyncMode.UNICAST_BLOCK, 32, 31),
        (ir.SectionKind.Cube, pl.CrossCoreSyncMode.INTRA_BLOCK, 16, 15),
        (ir.SectionKind.Vector, pl.CrossCoreSyncMode.UNICAST_BLOCK, 16, 15),
    ],
)
def test_cross_core_event_id_limit_by_target(operation, target, sync_mode, event_id, limit):
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        if operation == "set":
            pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=event_id, sync_mode=sync_mode)
        else:
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=event_id, sync_mode=sync_mode)

    with pytest.raises(OutOfRange, match=rf"event_id must be in \[0, {limit}\]"):
        func.to_kernel_def().parse_target_program(target)


def test_sync_src_pipe_kwarg_rejects_plain_integer():
    with pytest.raises(InvalidType, match="set_pipe expects"):

        @pl.jit(auto_mutex=False)
        def func(_jit_entry: pl.DT_INT64):
            pl.system.sync_src(set_pipe=1, wait_pipe=pl.PipeType.V, event_id=0)


        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_sync_dst_pipe_kwarg_rejects_plain_integer():
    with pytest.raises(InvalidType, match="wait_pipe expects"):

        @pl.jit(auto_mutex=False)
        def func(_jit_entry: pl.DT_INT64):
            pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=5, event_id=0)


        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_sync_pipe_kwarg_rejects_other_enum_type():
    with pytest.raises(InvalidType, match="set_pipe expects PipeType, got SyncCoreType"):

        @pl.jit(auto_mutex=False)
        def func(_jit_entry: pl.DT_INT64):
            pl.system.sync_src(
                set_pipe=pl.SyncCoreType.AIV_ONLY,
                wait_pipe=pl.PipeType.V,
                event_id=0,
            )

        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_mutex_lock_pipe_kwarg_rejects_plain_integer():
    with pytest.raises(InvalidType, match="pipe expects"):

        @pl.jit(auto_mutex=False)
        def func(_jit_entry: pl.DT_INT64):
            pl.system.mutex_lock(pipe=5, mutex_id=0)


        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


@pytest.mark.parametrize("builder", [system_ops.mutex_lock, system_ops.mutex_unlock])
@pytest.mark.parametrize("pipe", [1, pl.SyncCoreType.AIV_ONLY])
def test_mutex_ir_builder_requires_pipe_type(builder, pipe):
    with pytest.raises(TypeError, match="pipe must be a PipeType"):
        builder(pipe=pipe, mutex_id=0)


def test_sync_all_core_type_rejects_plain_integer():
    with pytest.raises(InvalidType, match="core_type expects"):

        @pl.jit(auto_mutex=False)
        def func(_jit_entry: pl.DT_INT64):
            pl.system.sync_all(core_type=2)


        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


@pytest.mark.parametrize("event_id", [True, False])
def test_sync_event_id_rejects_bool(event_id):
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        pl.system.sync_src(
            set_pipe=pl.PipeType.MTE2,
            wait_pipe=pl.PipeType.V,
            event_id=event_id,
        )

    with pytest.raises(InvalidType, match="event_id must be an integer scalar"):
        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_sync_parser_normalizes_python_int_id():
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        pl.system.sync_src(
            set_pipe=pl.PipeType.MTE2,
            wait_pipe=pl.PipeType.V,
            event_id=3,
        )
        pl.system.sync_dst(
            set_pipe=pl.PipeType.MTE2,
            wait_pipe=pl.PipeType.V,
            event_id=3,
        )

    func_program, _ = func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    func = func_program.get_function(func.__name__)
    calls = [stmt.value for stmt in func.body.stmts if (isinstance(stmt, pypto_pro.ir.AssignStmt) and not stmt.targets)]

    assert [call.name for call in calls] == ["system.sync_src_dyn", "system.sync_dst_dyn"]
    for sync_call in calls:
        assert isinstance(sync_call.args[0], pypto_pro.ir.ConstInt)
        assert sync_call.args[0].value == 3


@pytest.mark.parametrize("builder", [system_ops.mutex_lock, system_ops.mutex_unlock])
@pytest.mark.parametrize("mutex_id", [True, False])
def test_mutex_id_rejects_bool(builder, mutex_id):
    with pytest.raises(TypeError, match="mutex_id must be an integer scalar"):
        builder(pipe=pl.PipeType.MTE2, mutex_id=mutex_id)


@pytest.mark.parametrize("builder", [system_ops.mutex_lock, system_ops.mutex_unlock])
def test_mutex_ir_builder_preserves_ir_constant_id(builder):
    call = builder(pipe=pl.PipeType.MTE2, mutex_id=_const_int(0))

    assert len(call.args) == 1
    assert isinstance(call.args[0], pypto_pro.ir.ConstInt)
    assert call.args[0].value == 0


@pytest.mark.parametrize("event_id", [-1, 8])
def test_sync_static_event_id_range_is_validated_by_parser(event_id):
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        pl.system.sync_src(
            set_pipe=pl.PipeType.MTE2,
            wait_pipe=pl.PipeType.V,
            event_id=event_id,
        )

    with pytest.raises(OutOfRange, match=r"event_id must be in \[0, 7\]"):
        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_sync_rejects_equal_pipes_in_parser():
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        pl.system.sync_src(
            set_pipe=pl.PipeType.MTE2,
            wait_pipe=pl.PipeType.MTE2,
            event_id=0,
        )

    with pytest.raises(InvalidOperation, match="set_pipe and wait_pipe must differ"):
        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_sync_rejects_all_set_pipe_in_parser():
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        pl.system.sync_src(
            set_pipe=pl.PipeType.ALL,
            wait_pipe=pl.PipeType.V,
            event_id=0,
        )

    with pytest.raises(InvalidArgument, match="set_pipe must identify one concrete pipe"):
        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_sync_rejects_all_wait_pipe_in_parser():
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        pl.system.sync_dst(
            set_pipe=pl.PipeType.MTE2,
            wait_pipe=pl.PipeType.ALL,
            event_id=0,
        )

    with pytest.raises(InvalidArgument, match="wait_pipe must identify one concrete pipe"):
        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


@pytest.mark.parametrize("arch", ["3510", "9201"])
def test_sync_rejects_aic_only_path_in_vector_section(monkeypatch, arch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)

    @pl.jit(arch=arch, auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        with pl.section_vector():
            pl.system.sync_src(
                set_pipe=pl.PipeType.MTE1,
                wait_pipe=pl.PipeType.M,
                event_id=0,
            )

    with pytest.raises(NotSupported, match="unsupported synchronization path on AIV"):
        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


@pytest.mark.parametrize("prefetch_len", [-1, 16])
def test_icache_preload_rejects_out_of_range_length(prefetch_len):
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        pl.system.icache_preload(prefetch_len)

    with pytest.raises(InvalidVal, match="prefetch_len must be"):
        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_icache_preload_rejects_non_integer_length():
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        pl.system.icache_preload(1.5)

    with pytest.raises(InvalidType, match="prefetch_len"):
        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


@pytest.mark.parametrize("arch", ["3510", "9201"])
def test_sync_rejects_aiv_only_path_in_cube_section(monkeypatch, arch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)

    @pl.jit(arch=arch, auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        with pl.section_cube():
            pl.system.sync_dst(
                set_pipe=pl.PipeType.MTE2,
                wait_pipe=pl.PipeType.V,
                event_id=0,
            )

    with pytest.raises(NotSupported, match="unsupported synchronization path on AIC"):
        func.to_kernel_def().parse_target_program(ir.SectionKind.Cube)


@pytest.mark.parametrize("arch", ["3510", "9201"])
def test_sync_rejects_unsupported_aic_pipe_path(monkeypatch, arch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)

    @pl.jit(arch=arch, auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        with pl.section_cube():
            pl.system.sync_src(
                set_pipe=pl.PipeType.MTE1,
                wait_pipe=pl.PipeType.S,
                event_id=0,
            )

    with pytest.raises(NotSupported, match="unsupported synchronization path on AIC"):
        func.to_kernel_def().parse_target_program(ir.SectionKind.Cube)


# ---------------------------------------------------------------------------
# 9201 sync pipe tables
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["9201"])
def test_sync_accepts_valid_9201_pipe_paths(monkeypatch, arch):
    """9201 accepts its valid AIC / AIV set->wait pipe pairs."""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)

    @pl.jit(arch=arch, auto_mutex=False)
    def aic_func(_jit_entry: pl.DT_INT64):
        with pl.section_cube():
            pl.system.sync_src(
                set_pipe=pl.PipeType.MTE1,
                wait_pipe=pl.PipeType.M,
                event_id=0,
            )
            pl.system.sync_dst(
                set_pipe=pl.PipeType.MTE3,
                wait_pipe=pl.PipeType.S,
                event_id=1,
            )

    aic_func.to_kernel_def().parse_target_program(ir.SectionKind.Cube)

    @pl.jit(arch=arch, auto_mutex=False)
    def aiv_func(_jit_entry: pl.DT_INT64):
        with pl.section_vector():
            pl.system.sync_src(
                set_pipe=pl.PipeType.MTE2,
                wait_pipe=pl.PipeType.V,
                event_id=0,
            )
            pl.system.sync_dst(
                set_pipe=pl.PipeType.V,
                wait_pipe=pl.PipeType.S,
                event_id=1,
            )

    aiv_func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


@pytest.mark.parametrize("builder", [system_ops.mutex_lock, system_ops.mutex_unlock])
@pytest.mark.parametrize("mutex_id", [-1, 32])
def test_mutex_static_id_range_is_validated_by_frontend(builder, mutex_id):
    with pytest.raises(OutOfRange, match=r"mutex_id must be in \[0, 31\]"):
        builder(pipe=pl.PipeType.MTE2, mutex_id=_const_int(mutex_id))


@pytest.mark.parametrize("builder", [system_ops.mutex_lock, system_ops.mutex_unlock])
def test_mutex_rejects_all_pipe_in_frontend(builder):
    with pytest.raises(ValueError, match="pipe must identify one concrete pipe"):
        builder(pipe=pl.PipeType.ALL, mutex_id=_const_int(0))


@pytest.mark.parametrize("builder", [system_ops.mutex_lock, system_ops.mutex_unlock])
def test_manual_mutex_has_no_auto_candidate_metadata(builder):
    call = builder(pipe=pl.PipeType.MTE2, mutex_id=_const_int(8))

    assert "auto_mutex" not in call.kwargs
    assert "max_mutex_id" not in str(call)
    assert "mutex_ids" not in str(call)


def test_sync_all_rejects_workspaces_in_frontend():
    with pytest.raises(TypeError, match="positional argument"):
        pl.system.sync_all([0])


def test_sync_all_rejects_mode_in_frontend():
    with pytest.raises(TypeError, match="unexpected keyword argument 'mode'"):
        pl.system.sync_all(mode=0)


def test_sync_all_rejects_workspaces_in_parser():
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        pl.system.sync_all([0])

    with pytest.raises(InvalidArgument) as caught:
        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    assert "too many positional arguments" in caught.value.message


def test_complex_integer_event_id_expression_is_accepted():
    @pl.jit(auto_mutex=False)
    def func(base: pl.DT_INT64):
        event_id = (base * 3 + 1) % 8
        pl.system.sync_src(
            set_pipe=pl.PipeType.MTE2,
            wait_pipe=pl.PipeType.V,
            event_id=event_id,
        )


    func_program, _ = func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)

    func = func_program.get_function(func.__name__)

    assert "system.sync_src_dyn" in str(func)


def test_constant_integer_event_id_expression_is_folded_to_operand():
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        pl.system.sync_src(
            set_pipe=pl.PipeType.MTE2,
            wait_pipe=pl.PipeType.V,
            event_id=(1 + 2) % 8,
        )
        pl.system.sync_dst(
            set_pipe=pl.PipeType.MTE2,
            wait_pipe=pl.PipeType.V,
            event_id=(1 + 2) % 8,
        )


    func_program, _ = func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)

    func = func_program.get_function(func.__name__)

    calls = [stmt.value for stmt in func.body.stmts if (isinstance(stmt, pypto_pro.ir.AssignStmt) and not stmt.targets)]
    assert [call.name for call in calls] == ["system.sync_src_dyn", "system.sync_dst_dyn"]
    for call in calls:
        assert isinstance(call.args[0], pypto_pro.ir.ConstInt)
        assert call.args[0].value == 3


def test_constant_integer_mutex_id_expression_is_folded_to_operand():
    @pl.jit(auto_mutex=False)
    def func(_jit_entry: pl.DT_INT64):
        pl.system.mutex_lock(
            pipe=pl.PipeType.MTE2,
            mutex_id=(5 * 2 + 1) % 32,
        )
        pl.system.mutex_unlock(
            pipe=pl.PipeType.MTE2,
            mutex_id=(5 * 2 + 1) % 32,
        )


    func_program, _ = func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)

    func = func_program.get_function(func.__name__)

    calls = [stmt.value for stmt in func.body.stmts if (isinstance(stmt, pypto_pro.ir.AssignStmt) and not stmt.targets)]
    assert [call.name for call in calls] == ["system.mutex_lock_dyn", "system.mutex_unlock_dyn"]
    for call in calls:
        assert len(call.args) == 1
        assert call.args[0].value == 11


def test_runtime_mutex_id_is_single_operand():
    @pl.jit(auto_mutex=False)
    def func(mutex_id: pl.DT_INT64):
        pl.system.mutex_lock(pipe=pl.PipeType.V, mutex_id=mutex_id)
        pl.system.mutex_unlock(pipe=pl.PipeType.V, mutex_id=mutex_id)

    func_program, _ = func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
    func = func_program.get_function(func.__name__)

    calls = [stmt.value for stmt in func.body.stmts if (isinstance(stmt, pypto_pro.ir.AssignStmt) and not stmt.targets)]
    assert [call.name for call in calls] == ["system.mutex_lock_dyn", "system.mutex_unlock_dyn"]
    for call in calls:
        assert len(call.args) == 1
        assert isinstance(call.args[0], pypto_pro.ir.Var)


def test_bool_event_id_expression_is_rejected_by_parser():
    with pytest.raises(InvalidType, match="event_id must be an integer scalar"):

        @pl.jit(auto_mutex=False)
        def func(event_id: pl.DT_BOOL):
            pl.system.sync_src(
                set_pipe=pl.PipeType.MTE2,
                wait_pipe=pl.PipeType.V,
                event_id=event_id,
            )


        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_bool_mutex_id_expression_is_rejected_by_parser():
    with pytest.raises(InvalidType, match="mutex_id must be an integer scalar"):

        @pl.jit(auto_mutex=False)
        def func(mutex_id: pl.DT_BOOL):
            pl.system.mutex_lock(
                pipe=pl.PipeType.MTE2,
                mutex_id=mutex_id,
            )


        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_complex_float_event_id_expression_is_rejected_by_parser():
    # the type gate reaches it first now, and marks the expression rather than the call
    with pytest.raises(InvalidType, match=r"event_id expects int, got a fp32 scalar"):

        @pl.jit(auto_mutex=False)
        def func(base: pl.DT_INT64):
            event_id = pl.astype(base * 3 + 1, pl.DT_FP32) / 2.0
            pl.system.sync_src(
                set_pipe=pl.PipeType.MTE2,
                wait_pipe=pl.PipeType.V,
                event_id=event_id,
            )


        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_complex_float_mutex_id_expression_is_rejected_by_parser():
    with pytest.raises(InvalidType, match=r"mutex_id expects int, got a fp32 scalar"):

        @pl.jit(auto_mutex=False)
        def func(base: pl.DT_INT64):
            mutex_id = pl.astype(base * 3 + 1, pl.DT_FP32) / 2.0
            pl.system.mutex_lock(
                pipe=pl.PipeType.MTE2,
                mutex_id=mutex_id,
            )


        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_control_flow_integer_event_id_expression_is_accepted():
    @pl.jit(auto_mutex=False)
    def func(base: pl.DT_INT64):
        event_id = base % 8
        if base > 4:
            event_id = (base * 3 + 1) % 8
        else:
            event_id = (base * 5 + 1) % 8
        pl.system.sync_src(
            set_pipe=pl.PipeType.MTE2,
            wait_pipe=pl.PipeType.V,
            event_id=event_id,
        )


    func_program, _ = func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)

    func = func_program.get_function(func.__name__)

    assert "system.sync_src_dyn" in str(func)


def test_control_flow_float_event_id_expression_is_rejected_by_parser():
    with pytest.raises(InvalidType, match=r"event_id expects int, got a fp32 scalar"):

        @pl.jit(auto_mutex=False)
        def func(base: pl.DT_INT64):
            event_id = pl.astype(base + 1, pl.DT_FP32) / 2.0
            if base > 4:
                event_id = pl.astype(base * 3 + 1, pl.DT_FP32) / 2.0
            else:
                event_id = pl.astype(base * 5 + 1, pl.DT_FP32) / 2.0
            pl.system.sync_src(
                set_pipe=pl.PipeType.MTE2,
                wait_pipe=pl.PipeType.V,
                event_id=event_id,
            )


        func.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


@pytest.mark.parametrize("builder", [system_ops.mutex_lock, system_ops.mutex_unlock])
@pytest.mark.parametrize(
    ("kwarg", "value"),
    [("mode", 0), ("max_mutex_id", 2), ("mutex_ids", [0, 1])],
)
def test_mutex_rejects_non_public_kwargs(builder, kwarg, value):
    with pytest.raises(TypeError, match=rf"unexpected keyword argument '{kwarg}'"):
        builder(pipe=pl.PipeType.MTE2, mutex_id=_const_int(0), **{kwarg: value})


@pytest.mark.parametrize("target", [ir.SectionKind.Cube, ir.SectionKind.Vector])
def test_dcci_rejects_mat_tile_during_parse(target):
    @pl.jit(auto_mutex=False)
    def kernel():
        tt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
        tile = pl.make_tile(tt, addr=0)
        pl.system.dcci(tile)

    with pytest.raises(InvalidOperation, match=r"target Tile must be in Vec memory \(UB\), got Mat"):
        kernel.to_kernel_def().parse_target_program(target)


def test_dcci_gm_tensor_rejects_float_scalar_offset():
    """Test pl.system.dcci rejects float scalar offset for GM tensor."""

    with pytest.raises(InvalidType, match=r"offset expects .*, got a fp32 scalar"):

        @pl.jit(auto_mutex=False)
        def main(x: pl.Tensor[[16, 16], pl.DT_FP32]):
            pl.system.dcci(x, 1.5)
            _test_result = x

        main.to_kernel_def().parse_target_program(ir.SectionKind.Vector)


def test_dcci_gm_tensor_rejects_float_tuple_offset():
    """Test pl.system.dcci rejects float tuple element offset for GM tensor."""

    with pytest.raises(InvalidType, match="per-dimension list/tuple"):

        @pl.jit(auto_mutex=False)
        def main(x: pl.Tensor[[16, 16], pl.DT_FP32]):
            pl.system.dcci(x, [1.5, 0])
            _test_result = x

        main.to_kernel_def().parse_target_program(ir.SectionKind.Vector)
