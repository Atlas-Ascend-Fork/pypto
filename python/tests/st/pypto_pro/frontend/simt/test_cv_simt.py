# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Cube/Vector kernels that launch SIMT vector functions."""

from importlib import import_module
import os
from pathlib import Path

import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch, get_platform_info
import pytest
import torch
import torch_npu  # noqa: F401

pytestmark = pytest.mark.soc("950", "960")
DEVICE = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
MATMUL_SIZE = 64
UB_COLS = 256
MAX_THREADS = 2048


@pytest.fixture
def arch():
    torch.npu.set_device(DEVICE)
    return get_platform_info().arch


@pl.vector_function(mode="simt", max_threads=MAX_THREADS)
def _write_coordinates(out):
    index = pl.simt.thread_idx()
    lane = pl.simt.linear_thread_idx()
    out[0, lane] = pl.simt.cast(index.x, pl.DT_INT32)
    out[1, lane] = pl.simt.cast(index.y, pl.DT_INT32)
    out[2, lane] = pl.simt.cast(index.z, pl.DT_INT32)


def _cv_coordinates(shape):
    x, y, z = shape

    @pl.jit(auto_mutex=False)
    def kernel(
        out: pl.Tensor[[3, MAX_THREADS], pl.DT_INT32],
        cube: pl.Tensor[[32], pl.DT_INT64],
    ):
        with pl.section_cube():
            cube[0] = pl.get_block_num()
        with pl.section_vector():
            if pl.get_subblock_idx() == 0:
                _write_coordinates[x, y, z](out)

    return kernel


@pytest.mark.parametrize(
    "shape",
    [(2048, 1, 1), (1, 2048, 1), (1, 1, 2048), (32, 8, 8)],
    ids=["x", "y", "z", "xyz"],
)
def test_cv_simt_thread_geometry(arch, shape):
    kernel = _cv_coordinates(shape)
    out = torch.full((3, MAX_THREADS), -1, dtype=torch.int32, device=DEVICE)
    cube = torch.zeros(32, dtype=torch.int64, device=DEVICE)
    kernel[None, 1](out, cube)
    torch.npu.synchronize()

    x, y, _ = shape
    lane = torch.arange(MAX_THREADS, dtype=torch.int32)
    expected = torch.stack((lane % x, lane // x % y, lane // (x * y)))
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    assert cube[0].item() == 1
    target = kernel._ensure_compiled((out, cube)).target
    assert (target.aic_per_block, target.aiv_per_block) == (1, 1 if arch == NpuArch.DAV_9201 else 2)


@pl.vector_function(mode="simt", max_threads=UB_COLS)
def _affine(tile, rows):
    col = pl.simt.linear_thread_idx()
    for row in pl.range(rows):
        tile[row, col] = tile[row, col] * 2.0 + 1.0


def _cv_ub_access(rows):
    @pl.jit(auto_mutex=True)
    def kernel(
        src: pl.Tensor[[rows, UB_COLS], pl.DT_FP32],
        out: pl.Tensor[[rows, UB_COLS], pl.DT_FP32],
        cube: pl.Tensor[[32], pl.DT_INT64],
    ):
        group = pl.make_tile_group(
            type=pl.TileType(shape=[rows, UB_COLS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=0,
            mutex_ids="auto",
            depth=1,
        )
        with pl.section_cube():
            cube[0] = pl.get_block_num()
        with pl.section_vector():
            if pl.get_subblock_idx() == 0:
                tile = group.current()
                pl.load(tile, src, [0, 0])
                _affine[UB_COLS](tile, rows)
                pl.store(out, tile, [0, 0])

    return kernel


@pytest.mark.parametrize("at_limit", [False, True], ids=["64-kib", "max-user-ub"])
def test_cv_simt_ub_access(arch, at_limit):
    jit = import_module("pypto_pro.runtime.jit")
    payload_bytes = jit._SIMT_MAX_USER_UB_SIZE[arch] if at_limit else 64 * 1024
    rows, remainder = divmod(payload_bytes, UB_COLS * 4)
    assert remainder == 0, f"The {payload_bytes}-byte payload must fill whole FP32 tile rows"
    host = torch.arange(rows * UB_COLS, dtype=torch.float32).reshape(rows, UB_COLS) * 0.25
    src = host.to(DEVICE)
    out = torch.full_like(src, -1)
    cube = torch.zeros(32, dtype=torch.int64, device=DEVICE)
    kernel = _cv_ub_access(rows)
    kernel[None, 1](src, out, cube)
    torch.npu.synchronize()

    torch.testing.assert_close(out.cpu(), host * 2.0 + 1.0, rtol=0, atol=0)
    assert cube[0].item() == 1
    compiled = kernel._ensure_compiled((src, out, cube))
    caller = (Path(compiled.build_dir) / "call_kernel.cpp").read_text(encoding="utf-8")
    expected_dynamic_bytes = payload_bytes - 8 * 1024
    assert "ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE" in caller
    assert f"pyptoLaunchAttr.value.dynUBufSize = {expected_dynamic_bytes};" in caller
    assert "aclrtLaunchKernelWithHostArgs(" in caller
    assert "stream, &pyptoLaunchConfig, packedArgs" in caller


def _cv_handoff(arch):
    vector_rows, move_mode = {
        NpuArch.DAV_3510: (MATMUL_SIZE // 2, pl.AccToVecMode.DualModeSplitM),
        NpuArch.DAV_9201: (MATMUL_SIZE, pl.AccToVecMode.SingleModeVec0),
    }[arch]

    @pl.jit(auto_mutex=True)
    def kernel(
        lhs: pl.Tensor[[MATMUL_SIZE, MATMUL_SIZE], pl.DT_FP16],
        rhs: pl.Tensor[[MATMUL_SIZE, MATMUL_SIZE], pl.DT_FP16],
        out: pl.Tensor[[MATMUL_SIZE, MATMUL_SIZE], pl.DT_FP32],
    ):
        l1_type = pl.TileType(shape=[MATMUL_SIZE, MATMUL_SIZE], dtype=pl.DT_FP16,
                              target_memory=pl.MemorySpace.Mat)
        lhs_l1 = pl.make_tile_group(type=l1_type, addrs=0x0000, mutex_ids="auto", depth=1)
        rhs_l1 = pl.make_tile_group(type=l1_type, addrs=0x4000, mutex_ids="auto", depth=1)
        lhs_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[MATMUL_SIZE, MATMUL_SIZE], dtype=pl.DT_FP16,
                             target_memory=pl.MemorySpace.Left),
            addrs=0, mutex_ids="auto", depth=1,
        )
        rhs_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[MATMUL_SIZE, MATMUL_SIZE], dtype=pl.DT_FP16,
                             target_memory=pl.MemorySpace.Right),
            addrs=0, mutex_ids="auto", depth=1,
        )
        acc = pl.make_tile_group(
            type=pl.TileType(shape=[MATMUL_SIZE, MATMUL_SIZE], dtype=pl.DT_FP32,
                             target_memory=pl.MemorySpace.Acc),
            addrs=0, mutex_ids="auto", depth=1,
        )
        vec_group = pl.make_tile_group(
            type=pl.TileType(shape=[vector_rows, MATMUL_SIZE], dtype=pl.DT_FP32,
                             target_memory=pl.MemorySpace.Vec),
            addrs=0, mutex_ids="auto", depth=1,
        )
        vec = vec_group.current()
        with pl.section_cube():
            pl.load(lhs_l1[0], lhs, [0, 0])
            pl.load(rhs_l1[0], rhs, [0, 0])
            pl.move(lhs_l0[0], lhs_l1[0])
            pl.move(rhs_l0[0], rhs_l1[0])
            pl.matmul(acc[0], lhs_l0[0], rhs_l0[0])
            pl.move(vec, acc[0], acc_to_vec_mode=move_mode)
            pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=0)
        with pl.section_vector():
            pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=0)
            pl.muls(vec, vec, 2.0)
            _affine[MATMUL_SIZE](vec, vector_rows)
            pl.store(out, vec, [pl.get_subblock_idx() * vector_rows, 0])

    return kernel


@pytest.fixture
def handoff_operands(arch):
    values = torch.arange(MATMUL_SIZE**2, dtype=torch.int32).reshape(MATMUL_SIZE, MATMUL_SIZE)
    lhs = (values % 13 - 6).to(torch.float16)
    rhs = (values % 7 - 3).to(torch.float16)
    lhs[:, 0] = torch.arange(1, MATMUL_SIZE + 1)
    rhs[0, :] = 1
    out = torch.full((MATMUL_SIZE, MATMUL_SIZE), -9999.0, dtype=torch.float32, device=DEVICE)
    return _cv_handoff(arch), lhs, rhs, out


def test_cv_simt_consumes_cube_output(handoff_operands):
    kernel, lhs, rhs, out = handoff_operands
    kernel[None, 1](lhs.to(DEVICE), rhs.to(DEVICE), out)
    torch.npu.synchronize()

    torch.testing.assert_close(out.cpu(), (lhs.float() @ rhs.float()) * 4.0 + 1.0, rtol=0, atol=0)


@pytest.mark.skip_jit_discovery(reason="This test captures and replays a device graph")
@pytest.mark.parametrize("explicit_stream", [False, True], ids=["implicit-stream", "explicit-stream"])
def test_cv_simt_graph_replay(handoff_operands, explicit_stream):
    kernel, lhs, rhs, out = handoff_operands
    lhs_dev, rhs_dev = lhs.to(DEVICE), rhs.to(DEVICE)
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    launch = kernel[stream if explicit_stream else None, 1]
    with torch.npu.stream(stream):
        launch(lhs_dev, rhs_dev, out)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        launch(lhs_dev, rhs_dev, out)

    for delta in (1, -2):
        updated = lhs + delta
        lhs_dev.copy_(updated)
        out.fill_(-9999.0)
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), (updated.float() @ rhs.float()) * 4.0 + 1.0, rtol=0, atol=0)


@pytest.mark.skip_jit_discovery(reason="This test verifies the device launch rejects an over-budget request")
def test_cv_simt_respects_stream_budget(arch, handoff_operands):
    kernel, lhs, rhs, out = handoff_operands
    lhs_dev, rhs_dev = lhs.to(DEVICE), rhs.to(DEVICE)
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    torch.npu.set_stream_limit(stream, 1, 1 if arch == NpuArch.DAV_9201 else 2)
    try:
        with pytest.raises(RuntimeError, match=r"requested block_dim 2 exceeds the stream budget of 1 block"):
            kernel[stream, 2](lhs_dev, rhs_dev, out)
        stream.synchronize()
        assert torch.all(out.cpu() == -9999.0)

        kernel[stream, 1](lhs_dev, rhs_dev, out)
        stream.synchronize()
        torch.testing.assert_close(out.cpu(), (lhs.float() @ rhs.float()) * 4.0 + 1.0, rtol=0, atol=0)
    finally:
        torch.npu.reset_stream_limit(stream)
