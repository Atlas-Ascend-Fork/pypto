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
"""Ascend 950 end-to-end checks for automatic Cube and Vector placement."""
import os

import pypto_pro.language as pl
from pypto_pro.language import Vf
import pytest
import torch
import torch_npu  # noqa: F401

pytestmark = pytest.mark.soc("950")


@pytest.fixture
def device():
    index = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    torch.npu.set_device(index)
    return f"npu:{index}"


@pl.jit(auto_cv=True)
def auto_cv_matmul(
    a: pl.Tensor[[64, 128], pl.DT_FP16],
    b: pl.Tensor[[128, 96], pl.DT_FP16],
    out: pl.Tensor[[64, 96], pl.DT_FP32],
):
    """One non-square product with NZ inputs in L1."""
    a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x00000,
        mutex_ids=[0],
    )
    b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[128, 96], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x10000,
        mutex_ids=[1],
    )
    a_l0a = pl.make_tile_group(
        type=pl.TileType(shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
        addrs=0x0,
        mutex_ids=[2],
    )
    b_l0b = pl.make_tile_group(
        type=pl.TileType(shape=[128, 96], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
        addrs=0x0,
        mutex_ids=[3],
    )
    c_l0c = pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 96], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ, fractal=1024
        ),
        addrs=0x0,
        mutex_ids=[4],
    )

    cur_a = a_l1.current()
    cur_b = b_l1.current()
    al = a_l0a.current()
    br = b_l0b.current()
    ac = c_l0c.current()
    pl.load(cur_a, a, [0, 0])
    pl.load(cur_b, b, [0, 0])
    pl.move(al, cur_a)
    pl.move(br, cur_b)
    pl.matmul(ac, al, br)
    pl.store(out, ac, [0, 0])


def test_cube_only(device):
    rng = torch.Generator().manual_seed(17)
    a = torch.randint(-7, 8, (64, 128), generator=rng).half()
    b = torch.randint(-5, 6, (128, 96), generator=rng).half()
    out = torch.full((64, 96), torch.nan, device=device)
    auto_cv_matmul[None, 1](a.to(device), b.to(device), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.float() @ b.float(), rtol=0, atol=0)


TILE_M = 128
TILE_N = 128


@pl.jit(auto_cv=True, auto_mutex=True)
def auto_cv_add(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16],
    y: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16],
    z: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16],
):
    _add_tiles(x, y, z)


def _add_tiles(x, y, z):
    tile_type = pl.TileType(shape=[TILE_M, TILE_N], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)

    a_db = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0, 1])
    b_db = pl.make_tile_group(type=tile_type, addrs=0x10000, mutex_ids=[2, 3])
    c_db = pl.make_tile_group(type=tile_type, addrs=0x20000, mutex_ids=[30, 31])

    num_cores = pl.get_block_num()
    core_id = pl.get_block_idx()
    m_tile_num = x.shape[0] // TILE_M
    n_tile_num = x.shape[1] // TILE_N

    for i in pl.range(core_id, m_tile_num, num_cores):
        for j in pl.range(0, n_tile_num, 1):
            tile_a = a_db.next()
            tile_b = b_db.next()
            tile_c = c_db.next()
            pl.load_tile(tile_a, x, [i, j])
            pl.load_tile(tile_b, y, [i, j])
            pl.add(tile_c, tile_a, tile_b)
            pl.store_tile(z, tile_c, [i, j])


@pl.jit()
def explicit_add(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16],
    y: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16],
    z: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16],
):
    with pl.section_vector():
        _add_tiles(x, y, z)


@pytest.mark.parametrize("rows,cols,cores", [(1, 1, 1), (4, 3, 2), (7, 2, 3)])
def test_vector_double_buffer(device, rows, cols, cores):
    shape = (rows * TILE_M, cols * TILE_N)
    rng = torch.Generator().manual_seed(rows * 10 + cols)
    a = torch.randint(-100, 101, shape, generator=rng).half()
    b = torch.randint(-50, 51, shape, generator=rng).half()
    x, y = a.to(device), b.to(device)
    for kernel in (auto_cv_add, explicit_add):
        out = torch.full(shape, torch.nan, dtype=torch.float16, device=device)
        kernel[None, cores](x, y, out)
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), a + b, rtol=0, atol=0)


@pl.jit(auto_cv=True, auto_mutex=True)
def auto_cv_round_trip(
    q: pl.Tensor[[64, 64], pl.DT_FP32],
    k: pl.Tensor[[64, 64], pl.DT_FP32],
    v: pl.Tensor[[64, 64], pl.DT_FP32],
    x1: pl.Tensor[[64, 64], pl.DT_FP32],
    x2: pl.Tensor[[64, 64], pl.DT_FP32],
    out: pl.Tensor[[64, 64], pl.DT_FP32],
):
    # Each Vector worker consumes half of the rows produced by Cube.
    tile_p_vec = pl.TileType(shape=[32, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    mm1_res = pl.make_tile(tile_p_vec, addr=0x0000)

    mm2_res = pl.make_tile(tile_p_vec, addr=0x2000)

    mat_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    v1_mat = pl.make_tile(mat_type, addr=0x10000)
    q_mat = pl.make_tile(mat_type, addr=0x0000)
    k_mat = pl.make_tile(mat_type, addr=0x4000)
    v_mat = pl.make_tile(mat_type, addr=0x8000)

    tile_q_left = pl.TileType(
        shape=[64, 64],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Left,
        layout=pl.NZ,
    )
    q_left = pl.make_tile(tile_q_left, addr=0x0000)

    tile_k_right = pl.TileType(
        shape=[64, 64],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Right,
        layout=pl.ZN,
    )
    k_right = pl.make_tile(tile_k_right, addr=0x0000)
    v_right = pl.make_tile(tile_k_right, addr=0x4000)  # kv addr not conflict, no need sync

    tile_c1_type = pl.TileType(
        shape=[64, 64],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Acc,
        layout=pl.NZ,
        fractal=1024,
    )
    tile_c1 = pl.make_tile(tile_c1_type, addr=0x0000)
    tile_c2 = pl.make_tile(tile_c1_type, addr=0x8000)

    pl.load(q_mat, q, [0, 0])
    pl.load(k_mat, k, [0, 0])

    pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=0)

    pl.move(q_left, q_mat)
    pl.move(k_right, k_mat)

    pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=0)

    pl.matmul(tile_c1, q_left, k_right)

    pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.FIX, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.FIX, event_id=0)
    pl.move(mm1_res, tile_c1, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)  # ACC -> UB
    pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=0)

    pl.load(v_mat, v, [0, 0])
    pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=0)
    pl.move(v_right, v_mat)

    pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=2)
    pl.move(q_left, v1_mat)

    pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=0)
    pl.matmul(tile_c2, q_left, v_right)

    pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.FIX, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.FIX, event_id=0)
    pl.move(mm2_res, tile_c2, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)  # ACC -> UB
    pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=1)

    sub_index = pl.get_subblock_idx()
    tile_x1 = pl.make_tile(tile_p_vec, addr=0x4000)
    tile_x2 = pl.make_tile(tile_p_vec, addr=0x6000)

    tile_out = pl.make_tile(tile_p_vec, addr=0x8000)

    tile_type_nz = pl.TileType(
        shape=[32, 64],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        layout=pl.NZ,
    )
    tile_nz = pl.make_tile(tile_type_nz, addr=0xA000)  # NZ no bank conflict

    off = sub_index * 32
    pl.load(tile_x1, x1, [off, 0])

    pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=1)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=1)
    pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=0)

    pl.add(tile_out, mm1_res, tile_x1)
    pl.move(tile_nz, tile_out)  # ND2NZ

    pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=2)
    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=2)
    pl.insert(v1_mat, tile_nz, [off, 0])  # UB2L1 NZ2NZ

    pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=2, execute_on="vector")

    pl.load(tile_x2, x2, [off, 0])

    pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=1)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=1)
    pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=1)

    pl.add(tile_out, mm2_res, tile_x2)

    pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=2)
    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=2)

    pl.store(out, tile_out, [off, 0])


@pytest.mark.parametrize("seed", [13, 71])
def test_cube_vector_round_trip(device, seed):
    # Small integer operands keep both FP32 products exactly representable.
    rng = torch.Generator().manual_seed(seed)
    q, k, v, x1, x2 = [torch.randint(-3, 4, (64, 64), generator=rng).float() for _ in range(5)]
    out = torch.full((64, 64), torch.nan, device=device)
    auto_cv_round_trip(q.to(device), k.to(device), v.to(device), x1.to(device), x2.to(device), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), (q @ k + x1) @ v + x2, rtol=0, atol=0)


@pl.jit(auto_cv=True, auto_mutex=False)
def auto_cv_control(n: pl.DT_INT64, slot: pl.DT_INT64, out: pl.Tensor[[1, 4], pl.DT_INT64]):
    if n < 0:
        return
    values = pl.array(2, type=pl.DT_INT64)
    alias = values
    values[0] = 17
    values[1] = 31
    for i in pl.range(n):
        if i == 1:
            continue
        if i == 5:
            break
        alias[slot] = values[slot] + i + 1
    if n > 2:
        total = values[slot] + 7
    else:
        total = values[slot] - 3
    step = 0
    while step < n:
        step += 1
        if step == 2:
            continue
        if step == 4:
            break
        total += step
    with pl.section_vector():
        out[0, 1] = total
        out[0, 2] = values[1 - slot]


@pytest.mark.parametrize("n", [-1, 0, 1, 2, 3, 4, 5, 6, 9])
@pytest.mark.parametrize("slot", [0, 1])
def test_mutable_control_flow(device, n, slot):
    out = torch.full((1, 4), -997, dtype=torch.int64, device=device)
    auto_cv_control[None, 1](n, slot, out)
    torch.npu.synchronize()
    expected = [-997] * 4
    if n >= 0:
        # Independent prefix sums exclude the skipped step and saturate at each break.
        for_delta = (0, 1, 1, 4, 8, 13)[min(n, 5)]
        while_delta = (0, 1, 1, 4)[min(n, 3)]
        base = (17, 31)
        expected[1] = base[slot] + for_delta + (7 if n > 2 else -3) + while_delta
        expected[2] = base[1 - slot]
    assert out.cpu().tolist() == [expected]


@pl.jit(auto_cv=True)
def auto_cv_partial(src: pl.Tensor[[32, 32], pl.DT_FP32], out: pl.Tensor[[32, 32], pl.DT_FP32], rows: pl.DT_INT64):
    tt = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    group = pl.make_tile_group(type=tt, addrs=0, mutex_ids="auto", depth=1)
    tile = group.current()
    alias = tile
    pl.set_validshape(alias, [rows, 32])
    pl.load(tile, src, [0, 0])
    pl.store(out, tile, [0, 0])


@pytest.mark.parametrize("rows", [1, 15, 31, 32])
def test_tile_alias_valid_rows(device, rows):
    host = torch.arange(1024, dtype=torch.float32).reshape(32, 32)
    out = torch.full_like(host, -1, device=device)
    auto_cv_partial[None, 1](host.to(device), out, rows)
    torch.npu.synchronize()
    expected = torch.full_like(host, -1)
    expected[:rows] = host[:rows]
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pl.struct
class CursorState:
    old: pl.DT_INT64
    value: pl.DT_INT64


@pl.jit(auto_cv=True, auto_mutex=False)
def auto_cv_views(index: pl.DT_INT64, out: pl.Tensor[[2, 4], pl.DT_INT64]):
    views = pl.make_tensor_group(out, [4], depth=2)
    first = views.next()  # noqa: F841
    second = views.next()
    wrap = views.next()
    choices = (7, 19, 41)
    state = CursorState(old=5, value=choices[index])
    alias = state
    before = alias.value
    if index > 0:
        alias.value = before + state.old
    with pl.section_vector():
        second[1] = before
        wrap[2] = state.value


@pytest.mark.parametrize("index", [0, 1, 2])
def test_tensor_group_cursor_and_struct_snapshot(device, index):
    out = torch.full((2, 4), -1, dtype=torch.int64, device=device)
    auto_cv_views[None, 1](index, out)
    torch.npu.synchronize()
    before = (7, 19, 41)[index]
    after = (7, 24, 46)[index]
    assert out.cpu().tolist() == [[-1, -1, after, -1], [-1, before, -1, -1]]


@pl.vector_function
def _absolute(src, dst):
    mask = Vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    values = Vf.load_align(src, 0)
    Vf.store_align(dst, Vf.abs(values, mask), mask)


@pl.jit(auto_cv=True, auto_mutex=False)
def auto_cv_simd(src: pl.Tensor[[1, 64], pl.DT_FP32], out: pl.Tensor[[1, 64], pl.DT_FP32]):
    tt = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    a = pl.make_tile(tt, addr=0)
    b = pl.make_tile(tt, addr=256)
    pl.load(a, src, [0, 0])
    pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
    _absolute(a, b)
    pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=1)
    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=1)
    pl.store(out, b, [0, 0])


def test_simd_vector_function(device):
    host = torch.arange(-35, 29, dtype=torch.float32).reshape(1, 64)
    out = torch.full_like(host, torch.nan, device=device)
    auto_cv_simd[None, 1](host.to(device), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), host.abs(), rtol=0, atol=0)


@pl.vector_function(mode="simt", max_threads=64)
def _thread_coordinates(dst):
    lane = pl.simt.linear_thread_idx()
    dst[0, lane] = lane
    dst[1, lane] = pl.simt.block_idx().x


@pl.jit(auto_cv=True)
def auto_cv_simt(out: pl.Tensor[[4, 64], pl.DT_UINT32]):
    tt = pl.TileType(shape=[2, 64], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec)
    group = pl.make_tile_group(type=tt, addrs=0, mutex_ids="auto", depth=1)
    dst = group.current()
    _thread_coordinates[64](dst)
    pl.store(out, dst, [pl.get_block_idx() * 2, 0])


def test_simt_launch_multiblock(device):
    out = torch.full((4, 64), 999, dtype=torch.int32).to(torch.uint32).to(device)
    auto_cv_simt[None, 2](out)
    torch.npu.synchronize()
    lanes = torch.arange(64)
    expected = torch.stack((lanes, torch.zeros_like(lanes), lanes, torch.ones_like(lanes)))
    torch.testing.assert_close(out.cpu().long(), expected, rtol=0, atol=0)


@pytest.mark.post_smoke
def test_graph_replay_uses_current_inputs(device):
    shape = (TILE_M, TILE_N)
    host = torch.arange(TILE_M * TILE_N).reshape(shape).remainder(257).half()
    x = host.to(device)
    y = torch.full_like(x, 3)
    out = torch.empty_like(x)
    auto_cv_add[None, 1](x, y, out)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream()
    with torch.npu.graph(graph, stream=stream):
        auto_cv_add[None, 1](x, y, out)
    for delta in (7, -11):
        y.fill_(delta)
        out.fill_(torch.nan)
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), host + delta, rtol=0, atol=0)


@pl.jit(auto_cv=True, auto_mutex=False)
def auto_cv_split_values(n: pl.DT_INT64, out: pl.Tensor[[3, 16], pl.DT_INT64]):
    # Both targets parse the same branch and loop. Each needs a different result.
    if n > 2:
        left = 7
        right = 19
    else:
        left = 11
        right = 23
    for i in pl.range(n):
        if i == 1:
            continue
        if i == 4:
            break
        left += i + 1
        right += 2 * i + 3
    with pl.section_cube():
        out[0, 0] = left
    with pl.section_vector():
        lane = pl.get_subblock_idx()
        out[1 + lane, 0] = right + lane


@pytest.mark.parametrize("n,left,right", [
    (0, 11, 23), (1, 12, 26), (2, 12, 26), (3, 11, 29), (4, 15, 38), (6, 15, 38),
])
def test_split_branch_and_loop_results(device, n, left, right):
    out = torch.full((3, 16), -997, dtype=torch.int64, device=device)
    auto_cv_split_values[None, 1](n, out)
    torch.npu.synchronize()
    expected = torch.full((3, 16), -997, dtype=torch.int64)
    expected[:, 0] = torch.tensor([left, right, right + 1])
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pl.jit(auto_cv=True, auto_mutex=False)
def auto_cv_swap(n: pl.DT_INT64, out: pl.Tensor[[3, 16], pl.DT_INT64]):
    left = n
    right = n + 10
    count = 0
    for i in pl.range(n):
        previous = left
        left = right
        right = previous
        count += 1
    with pl.section_cube():
        out[0, 0] = left
    with pl.section_vector():
        lane = pl.get_subblock_idx()
        out[1 + lane, 0] = count + lane


@pytest.mark.parametrize("n", [0, 1, 2, 5])
def test_swapped_loop_inputs_and_zero_iterations(device, n):
    out = torch.full((3, 16), -997, dtype=torch.int64, device=device)
    auto_cv_swap[None, 1](n, out)
    torch.npu.synchronize()
    expected = torch.full((3, 16), -997, dtype=torch.int64)
    expected[:, 0] = torch.tensor([n + 10 * (n % 2), n, n + 1])
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
