#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""What may be written inside a pipeline loop, and where the transform puts it.

A stage runs once per TASK; every other statement in the loop body runs once per BEAT,
fill and drain beats included. That splits the body in three:

    for ki in ...:
        <zone 1>                  statements, run per beat, read by the snapshot after them
        with pl.section_*():      the stage chain: stages and nothing else, and each
            stage(...)            section holds its one stage call and nothing else
        <zone 3>                  statements, run per beat, not in this beat's snapshot

The device output checks the scale supplied by zone 1 on each iteration.
"""

import os

import pypto_pro.language as pl
import pytest
import torch

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"

TM, TN = 64, 64
NT = 4
FULL_M = TM * (NT + 2)
ATOL = 1e-2


@pl.pipeline.stage
def produce(k, scale, src, out, sh, ubg):
    """Vector side: computes, stores, and hands a tile to the cube core."""
    tile = ubg.next()
    pl.load(tile, src, [k * TM, 0])
    pl.muls(tile, tile, scale)
    pl.store(out, tile, [k * TM, 0])
    shared = sh.next()
    pl.move(shared, tile)


@pl.pipeline.stage
def consume(k, sh, leftg):
    """Cube side: the other half of the handover."""
    shared = sh.next()
    left = leftg.next()
    pl.move(left, shared)


# ---------------------------------------------------------------------------
# Every shape that is ALLOWED, in one kernel that runs.
# ---------------------------------------------------------------------------


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=1))
def loop_body_shapes(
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
        spare = ub2.next()            # taken OUTSIDE the loop, so it is a stable tile
    tick = 0
    for ki in pl.range(0, NT):
        scale = tick + 2            # zone 1: supplies a stage argument
        with pl.section_vector():
            spare2 = ub2.next()       # a purely local group: its rotation is the user's own
            pl.muls(spare2, spare2, 1.0)
        with pl.section_vector():
            produce(ki, scale, src, out, sh, ub)
        with pl.section_cube():
            consume(ki, sh, leftg)
        with pl.section_vector():
            pl.muls(spare, spare, 2.0)    # zone 3: work on a purely local buffer
        tick = tick + 1                   # zone 3: prepares the NEXT iteration


@pytest.mark.soc("950", "960")
def test_loop_body_shapes_on_device():
    """Iteration ki must see the scale zone 1 computed for it, not another beat's."""
    torch.npu.set_device(ST_DEVICE)
    torch.manual_seed(7)
    src = torch.rand((FULL_M, TN), device=ST_DEVICE, dtype=torch.float16) * 2.0 - 1.0
    out = torch.zeros((FULL_M, TN), device=ST_DEVICE, dtype=torch.float16)
    loop_body_shapes(src, out)
    torch.npu.synchronize()

    golden = torch.zeros_like(src, dtype=torch.float32)
    for ki in range(NT):
        golden[ki * TM:(ki + 1) * TM] = src[ki * TM:(ki + 1) * TM].float() * (ki + 2.0)
    assert (out[:NT * TM].float().cpu() - golden[:NT * TM].cpu()).abs().max().item() <= ATOL
