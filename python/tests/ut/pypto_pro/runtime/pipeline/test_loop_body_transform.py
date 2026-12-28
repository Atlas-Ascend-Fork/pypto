# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Placement of per-beat statements and invalid shapes in pipeline loops."""

from pipeline_test_common import transform
from pypto_pro._errors import PyptoProError
import pypto_pro.language as pl
import pytest
from st.pypto_pro.frontend.auto_pipeline.test_loop_body import FULL_M, NT, TM, TN, consume, loop_body_shapes, produce


@pl.pipeline.stage
def produce_cfg(k, cfg, src, out, sh, ubg):
    """Takes the whole struct, so its fields travel in the ctx slot."""
    tile = ubg.next()
    pl.load(tile, src, [k * TM, 0])
    pl.muls(tile, tile, cfg.f)
    pl.store(out, tile, [k * TM, 0])
    shared = sh.next()
    pl.move(shared, tile)


def take_a_slot(g):
    """Advances a group's cursor — legal only inside a stage, wherever it is written."""
    _tile = g.next()


def move_between(shared, left):
    """Touches the CROSS-CORE buffer through its parameters — nobody would synchronise it."""
    pl.move(left, shared)


def fill_in(box, v):
    """Fills in its own parameter — a value reaching the caller with no assignment.

    The shape the sparse kernel uses (``set_tile_info(run_info, ki)``): the struct the
    stages read is updated in place, so the call has to run before the snapshot even
    though the call site assigns nothing.
    """
    box.f = v


def hand_back_slot(g):
    """Returns a slot, so the caller holds it under a name of its own."""
    return g.next()


def test_allowed_shapes_are_placed_correctly():
    src = transform(loop_body_shapes).source
    body = src[src.index("for ki in pl.range"):].split("for _pl_drain")[0]
    lines = [line.strip() for line in body.splitlines()]

    def at(fragment):
        return next(i for i, line in enumerate(lines) if fragment in line)

    # A zone-1 statement stays where it was written; the snapshot after it reads what it
    # produced, so no value has to be moved to be seen.
    assert at("scale = tick + 2") < at("_pl_ctx_0.scale = scale") < at("produce(")

    # One fill per field, and the stage reads it from the slot rather than live.
    assert lines.count("_pl_ctx_0.ki = ki") == 1
    assert "produce(_pl_ctx_0.ki, _pl_ctx_0.scale, src, out, sh, ub)" in lines

    # Sync wraps the stage call alone.
    assert at("wait_cross_core") < at("produce(") < at("set_cross_core")

    # A zone-3 section is left where it was written, after the last stage.
    assert at("consume(") < at("pl.muls(spare, spare, 2.0)")

    # A purely local group may be rotated in the loop body: nothing indexes it by task.
    assert at("spare2 = ub2.next()") < at("produce(")

    # Written after the last stage, so it belongs to the next iteration: not snapshotted
    # into this beat's slot.
    assert at("consume(") < at("tick = tick + 1")


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=1))
def struct_filled_in_by_helper(
    src: pl.Tensor[[FULL_M, TN], pl.DT_FP16], out: pl.Tensor[[FULL_M, TN], pl.DT_FP16]
):
    sh = pl.make_tile_group(
        type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN),
        addrs=[0x0000, 0x8000], mutex_ids=[0, 1], fwd_ids=[0, 1], bwd_ids=[2, 3])
    with pl.section_cube():
        leftg = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=[0x0000, 0x2000], mutex_ids=[4, 5])
    with pl.section_vector():
        ub = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
            addrs=[0x0000, 0x2000], mutex_ids=[6, 7])
    box = pl.struct("Box", f=0.0)
    for ki in pl.range(0, NT):
        fill_in(box, 2.0)
        with pl.section_vector():
            produce_cfg(ki, box, src, out, sh, ub)
        with pl.section_cube():
            consume(ki, sh, leftg)


def test_zone1_call_runs_before_the_snapshot():
    """A zone-1 call that assigns nothing but fills in a struct still supplies the snapshot."""
    src = transform(struct_filled_in_by_helper).source
    body = src[src.index("for ki in pl.range"):].split("for _pl_drain")[0]
    lines = [line.strip() for line in body.splitlines()]
    call = next(i for i, line in enumerate(lines) if "fill_in(box, 2.0)" in line)
    fill = next(i for i, line in enumerate(lines) if line.startswith("_pl_ctx_0.f ="))
    assert call < fill, "the call must run before the snapshot reads the struct"


@pl.pipeline.stage
def take_slot(k, sh, leftg):
    shared = hand_back_slot(sh)
    left = leftg.next()
    pl.move(left, shared)


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=1))
def helper_returns_a_slot(
    src: pl.Tensor[[FULL_M, TN], pl.DT_FP16], out: pl.Tensor[[FULL_M, TN], pl.DT_FP16]
):
    sh = pl.make_tile_group(
        type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN),
        addrs=[0x0000, 0x8000], mutex_ids=[0, 1], fwd_ids=[0, 1], bwd_ids=[2, 3])
    with pl.section_cube():
        leftg = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=[0x0000, 0x2000], mutex_ids=[4, 5])
    with pl.section_vector():
        ub = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
            addrs=[0x0000, 0x2000], mutex_ids=[6, 7])
    for ki in pl.range(0, NT):
        with pl.section_vector():
            produce(ki, 2.0, src, out, sh, ub)
        with pl.section_cube():
            take_slot(ki, sh, leftg)


def test_slot_handed_back_by_a_helper_is_synchronised():
    """A slot reaching a stage through a helper's return value is still the group's slot."""
    src = transform(helper_returns_a_slot).source
    body = src[src.index("for ki in pl.range"):].split("for _pl_drain")[0]
    lines = [line.strip() for line in body.splitlines()]
    call = next(i for i, line in enumerate(lines) if line.startswith("take_slot("))

    # The read `pl.move` makes of the returned slot is a read of `sh`, so the consumer's
    # call is wrapped like any other: it waits for the producer and hands the slot back.
    assert "wait_cross_core(pipe=pl.PipeType.MTE1, event_id=_pl_fwd_ids_sh[" in lines[call - 1]
    assert "set_cross_core(pipe=pl.PipeType.MTE1, event_id=_pl_bwd_ids_sh[" in lines[call + 1]


# ---------------------------------------------------------------------------
# Shapes that are refused. Each is a whole kernel because the first error wins.
# ---------------------------------------------------------------------------


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=1))
def stmt_between_stages(
    src: pl.Tensor[[FULL_M, TN], pl.DT_FP16], out: pl.Tensor[[FULL_M, TN], pl.DT_FP16]
):
    sh = pl.make_tile_group(
        type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN),
        addrs=[0x0000, 0x8000], mutex_ids=[0, 1], fwd_ids=[0, 1], bwd_ids=[2, 3])
    with pl.section_cube():
        leftg = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=[0x0000, 0x2000], mutex_ids=[4, 5])
    with pl.section_vector():
        ub = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
            addrs=[0x0000, 0x2000], mutex_ids=[6, 7])
    tick = 0
    for ki in pl.range(0, NT):
        with pl.section_vector():
            produce(ki, 2.0, src, out, sh, ub)
        tick = tick + 1                       # between two stages: neither beat nor task
        with pl.section_cube():
            consume(ki, sh, leftg)


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=1))
def section_without_stage_between_stages(
    src: pl.Tensor[[FULL_M, TN], pl.DT_FP16], out: pl.Tensor[[FULL_M, TN], pl.DT_FP16]
):
    sh = pl.make_tile_group(
        type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN),
        addrs=[0x0000, 0x8000], mutex_ids=[0, 1], fwd_ids=[0, 1], bwd_ids=[2, 3])
    with pl.section_cube():
        leftg = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=[0x0000, 0x2000], mutex_ids=[4, 5])
    with pl.section_vector():
        ub = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
            addrs=[0x0000, 0x2000], mutex_ids=[6, 7])
        ub2 = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
            addrs=[0x4000, 0x6000], mutex_ids=[8, 9])
        spare = ub2.next()
    for ki in pl.range(0, NT):
        with pl.section_vector():
            produce(ki, 2.0, src, out, sh, ub)
        with pl.section_vector():
            pl.muls(spare, spare, 2.0)        # a section is still a statement
        with pl.section_cube():
            consume(ki, sh, leftg)


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=1))
def stmt_beside_stage_in_section(
    src: pl.Tensor[[FULL_M, TN], pl.DT_FP16], out: pl.Tensor[[FULL_M, TN], pl.DT_FP16]
):
    sh = pl.make_tile_group(
        type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN),
        addrs=[0x0000, 0x8000], mutex_ids=[0, 1], fwd_ids=[0, 1], bwd_ids=[2, 3])
    with pl.section_cube():
        leftg = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=[0x0000, 0x2000], mutex_ids=[4, 5])
    with pl.section_vector():
        ub = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
            addrs=[0x0000, 0x2000], mutex_ids=[6, 7])
    for ki in pl.range(0, NT):
        with pl.section_vector():
            scale = 2.0                       # the section holds its stage and nothing else
            produce(ki, scale, src, out, sh, ub)
        with pl.section_cube():
            consume(ki, sh, leftg)


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=1))
def slot_taken_in_loop_body(
    src: pl.Tensor[[FULL_M, TN], pl.DT_FP16], out: pl.Tensor[[FULL_M, TN], pl.DT_FP16]
):
    sh = pl.make_tile_group(
        type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN),
        addrs=[0x0000, 0x8000], mutex_ids=[0, 1], fwd_ids=[0, 1], bwd_ids=[2, 3])
    with pl.section_cube():
        leftg = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=[0x0000, 0x2000], mutex_ids=[4, 5])
    with pl.section_vector():
        ub = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
            addrs=[0x0000, 0x2000], mutex_ids=[6, 7])
    for ki in pl.range(0, NT):
        _spare = sh.next()        # a tracked buffer: its slot belongs to a task
        with pl.section_vector():
            produce(ki, 2.0, src, out, sh, ub)
        with pl.section_cube():
            consume(ki, sh, leftg)


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=1))
def slot_taken_inside_a_helper(
    src: pl.Tensor[[FULL_M, TN], pl.DT_FP16], out: pl.Tensor[[FULL_M, TN], pl.DT_FP16]
):
    sh = pl.make_tile_group(
        type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN),
        addrs=[0x0000, 0x8000], mutex_ids=[0, 1], fwd_ids=[0, 1], bwd_ids=[2, 3])
    with pl.section_cube():
        leftg = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=[0x0000, 0x2000], mutex_ids=[4, 5])
    with pl.section_vector():
        ub = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
            addrs=[0x0000, 0x2000], mutex_ids=[6, 7])
    for ki in pl.range(0, NT):
        with pl.section_cube():
            take_a_slot(sh)       # the call site shows no pick at all
        with pl.section_vector():
            produce(ki, 2.0, src, out, sh, ub)
        with pl.section_cube():
            consume(ki, sh, leftg)


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=1))
def cross_core_touched_outside_stage(
    src: pl.Tensor[[FULL_M, TN], pl.DT_FP16], out: pl.Tensor[[FULL_M, TN], pl.DT_FP16]
):
    sh = pl.make_tile_group(
        type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN),
        addrs=[0x0000, 0x8000], mutex_ids=[0, 1], fwd_ids=[0, 1], bwd_ids=[2, 3])
    with pl.section_cube():
        leftg = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=[0x0000, 0x2000], mutex_ids=[4, 5])
        cur_left = leftg.next()
        cur_sh = sh.next()
    with pl.section_vector():
        ub = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
            addrs=[0x0000, 0x2000], mutex_ids=[6, 7])
    for ki in pl.range(0, NT):
        with pl.section_vector():
            produce(ki, 2.0, src, out, sh, ub)
        with pl.section_cube():
            consume(ki, sh, leftg)
        with pl.section_cube():
            move_between(cur_sh, cur_left)    # zone 3, but on a buffer sync tracks


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=1))
def stage_call_without_a_section(
    src: pl.Tensor[[FULL_M, TN], pl.DT_FP16], out: pl.Tensor[[FULL_M, TN], pl.DT_FP16]
):
    sh = pl.make_tile_group(
        type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN),
        addrs=[0x0000, 0x8000], mutex_ids=[0, 1], fwd_ids=[0, 1], bwd_ids=[2, 3])
    # Declared outside any section, so the bare call below resolves in both targets and the
    # missing section is what fails.
    ub = pl.make_tile_group(
        type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
        addrs=[0x0000, 0x2000], mutex_ids=[6, 7])
    with pl.section_cube():
        leftg = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=[0x0000, 0x2000], mutex_ids=[4, 5])
    for ki in pl.range(0, NT):
        produce(ki, 2.0, src, out, sh, ub)    # no section says which core runs it
        with pl.section_cube():
            consume(ki, sh, leftg)


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=1))
def one_stage_called_twice(
    src: pl.Tensor[[FULL_M, TN], pl.DT_FP16], out: pl.Tensor[[FULL_M, TN], pl.DT_FP16]
):
    sh = pl.make_tile_group(
        type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN),
        addrs=[0x0000, 0x8000], mutex_ids=[0, 1], fwd_ids=[0, 1], bwd_ids=[2, 3])
    with pl.section_cube():
        leftg = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=[0x0000, 0x2000], mutex_ids=[4, 5])
    with pl.section_vector():
        ub = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
            addrs=[0x0000, 0x2000], mutex_ids=[6, 7])
    for ki in pl.range(0, NT):
        with pl.section_vector():
            produce(ki, 2.0, src, out, sh, ub)
        with pl.section_cube():
            consume(ki, sh, leftg)
        with pl.section_vector():
            produce(ki, 3.0, src, out, sh, ub)   # sync belongs to the NAME


@pl.jit(arch="3510", auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=1))
def return_in_pipeline_loop(
    src: pl.Tensor[[FULL_M, TN], pl.DT_FP16], out: pl.Tensor[[FULL_M, TN], pl.DT_FP16]
):
    sh = pl.make_tile_group(
        type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN),
        addrs=[0x0000, 0x8000], mutex_ids=[0, 1], fwd_ids=[0, 1], bwd_ids=[2, 3])
    with pl.section_cube():
        leftg = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=[0x0000, 0x2000], mutex_ids=[4, 5])
    with pl.section_vector():
        ub = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
            addrs=[0x0000, 0x2000], mutex_ids=[6, 7])
    for ki in pl.range(0, NT):
        with pl.section_vector():
            produce(ki, 2.0, src, out, sh, ub)
        with pl.section_cube():
            consume(ki, sh, leftg)
        if ki == 1:
            return                            # skips the drain after the loop


@pl.jit(arch="3510", auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=1))
def return_in_outer_loop(
    src: pl.Tensor[[FULL_M, TN], pl.DT_FP16], out: pl.Tensor[[FULL_M, TN], pl.DT_FP16]
):
    sh = pl.make_tile_group(
        type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN),
        addrs=[0x0000, 0x8000], mutex_ids=[0, 1], fwd_ids=[0, 1], bwd_ids=[2, 3])
    with pl.section_cube():
        leftg = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=[0x0000, 0x2000], mutex_ids=[4, 5])
    with pl.section_vector():
        ub = pl.make_tile_group(
            type=pl.TileType(shape=[TM, TN], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
            addrs=[0x0000, 0x2000], mutex_ids=[6, 7])
    for qi in pl.range(0, 2):
        for ki in pl.range(0, NT // 2):
            with pl.section_vector():
                produce(qi * (NT // 2) + ki, 2.0, src, out, sh, ub)
            with pl.section_cube():
                consume(qi * (NT // 2) + ki, sh, leftg)
        if qi == 0:
            return                            # the drain sits after the OUTER loop


@pytest.mark.parametrize(
    "kernel, message",
    [
        (stmt_between_stages, "sits between two stage calls"),
        (section_without_stage_between_stages, "sits between two stage calls"),
        (stmt_beside_stage_in_section, "may hold nothing else"),
        (slot_taken_in_loop_body, "takes a slot from tile group"),
        (slot_taken_inside_a_helper, "takes a slot from tile group"),
        (cross_core_touched_outside_stage, "cross-core sync tracks"),
        (stage_call_without_a_section, "not inside a `with pl.section_cube"),
        (one_stage_called_twice, "called more than once"),
        (return_in_pipeline_loop, "`return` inside the pipeline loop"),
        (return_in_outer_loop, "outermost loop enclosing the pipeline loop"),
    ],
)
def test_refused_shapes(kernel, message):
    # 8 of the parametrised shapes raise InvalidOperation and two raise
    # NotSupported, whose builtin bases differ, so the shared base is what fits.
    with pytest.raises(PyptoProError, match=message):
        transform(kernel)
