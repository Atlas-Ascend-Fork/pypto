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

"""DAV_5101 的 `quant_pre` 通路：int64 打包数据按 ND 进 L1，再搬进 `FIX_QUANT_PRE`。

`FIX_QUANT_PRE` 是 2KB 线性缓冲、`TMovToFb` 又要求源 tile 只有一行，所以这块 L1 暂存只能是
线性单行（ND）。按 Mat 默认的 NZ 声明会排成 16 行一拍（`[16, N]` 已经 8KB），既塞不进缓冲，
也过不了「源只有一行」。
"""

import re

import pypto_pro.language as pl

N = 64


def _compile_to_cce(kernel, arch: str = "5101") -> str:
    import tempfile

    from pypto_pro.runtime.jit import _codegen as generate
    from pypto_pro.runtime.jit import _parse_ir
    from pypto_pro.runtime.platform import normalize_arch

    with tempfile.TemporaryDirectory() as build_dir:
        return generate(_parse_ir(kernel, normalize_arch(arch), build_dir=build_dir)).content


def _quant_kernel():
    @pl.jit(auto_mutex=False)
    def main(
        a: pl.Tensor([64, 64], pl.DT_FP16),
        b: pl.Tensor([64, 64], pl.DT_FP16),
        qp: pl.Tensor([1, N], pl.DT_INT64),
        out: pl.Tensor([64, 64], pl.DT_INT8, pl.Output),
    ):
        lhs = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat), addr=0x0000
        )
        bm = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat), addr=0x4000
        )
        rhs = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right), addr=0x0000
        )
        qmat = pl.make_tile(
            pl.TileType(shape=[1, N], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Mat), addr=0x8000
        )
        fbuf = pl.make_tile(
            pl.TileType(shape=[1, N], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Scaling), addr=0x0000
        )
        res = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_INT8, target_memory=pl.MemorySpace.Mat), addr=0x9000
        )

        pl.load(lhs, a, [0, 0])
        pl.load(bm, b, [0, 0])
        # quant_pre 的打包数据：单行 int64，按 ND 进 L1（pto 的 ND2ND，不限制 b64）。
        pl.load(qmat, qp, [0, 0])
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=0)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=0)
        pl.move(rhs, bm)
        pl.move(fbuf, qmat)
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.M, event_id=1)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.M, event_id=1)
        pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=2)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=2)
        pl.matmul(res, lhs, rhs, quant_pre=fbuf)
        pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE3, event_id=3)
        pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE3, event_id=3)
        pl.store(out, res, [0, 0])

    return main


def test_l5101_quant_pre_staging_tile_is_a_single_nd_row(monkeypatch):
    """int64 的 L1 暂存按 ND 声明：`RowMajor` + `NoneBox`，单行线性。"""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    cpp = _compile_to_cce(_quant_kernel())

    assert (
        "TileType::Mat, int64_t, 1, 64, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512" in cpp
    ), "quant_pre 的 L1 暂存必须是单行 ND，否则 `TMovToFb` 的「源只有一行」过不了"


def test_l5101_quant_pre_loads_nd_and_moves_into_the_fixpipe_buffer(monkeypatch):
    """搬运落在 `TLOAD`（ND2ND）与 `TMOV`（`TMovToFb`），并把地址交给宏指令。"""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    cpp = _compile_to_cce(_quant_kernel())

    # Follow the transfer descriptor back to qp instead of assuming a particular temporary ID.
    load = re.search(r"TLOAD\(qmat_0\.tile, (\w+)\);", cpp)
    assert load is not None
    transfer = load.group(1)
    assert f"{transfer}.SetStride<3, 4>(qp_0.GetStride(0), qp_0.GetStride(1));" in cpp[:load.start()]
    assert f"TASSIGN({transfer}, qp_0.data() +" in cpp[:load.start()]
    move = "TMOV<decltype(fbuf_0.tile), decltype(qmat_0.tile)>(fbuf_0.tile, qmat_0.tile);"
    configure = "matmul_cfg_0.preQuantTileAddr = (uint64_t)fbuf_0.tile.data();"
    assert load.end() < cpp.index(move) < cpp.index(configure)
