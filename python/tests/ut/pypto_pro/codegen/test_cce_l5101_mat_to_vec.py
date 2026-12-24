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

"""DAV_5101 (kirin9050) `Mat→Vec` / FIXP 通路。

kirin9050 没有 L0C：matmul + vector 融合时结果直接从 L1 搬到 UB 交给向量，这条通路是 FIXP
（`PipeType.FIX` = `PIPE_FIX`）。pto 侧对应 `TMovImplFromMat` 的 `TileType::Vec` 分支，即
`TMovCbufToUb`（NZ→ND、src/dst 同型）。
"""

from pypto_pro._errors import NotSupported
import pypto_pro.language as pl
import pytest


def _compile_to_cce(kernel, arch: str = "5101") -> str:
    import tempfile

    from pypto_pro.runtime.jit import _codegen as generate
    from pypto_pro.runtime.jit import _parse_ir
    from pypto_pro.runtime.platform import normalize_arch

    with tempfile.TemporaryDirectory() as build_dir:
        return generate(_parse_ir(kernel, normalize_arch(arch), build_dir=build_dir)).content


def _mat_to_vec_kernel():
    @pl.jit(auto_mutex=False)
    def mat_to_vec(a: pl.Tensor([64, 64], pl.DT_FP16), out: pl.Tensor([64, 64], pl.DT_FP16, pl.Output)):
        mat = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat), addr=0x0000
        )
        vec = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec), addr=0x0000
        )
        pl.load(mat, a, [0, 0])
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.FIX, event_id=0)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.FIX, event_id=0)
        pl.move(vec, mat)
        pl.system.sync_src(set_pipe=pl.PipeType.FIX, wait_pipe=pl.PipeType.MTE3, event_id=1)
        pl.system.sync_dst(set_pipe=pl.PipeType.FIX, wait_pipe=pl.PipeType.MTE3, event_id=1)
        pl.store(out, vec, [0, 0])

    return mat_to_vec


def test_l5101_mat_to_vec_lowers_to_tmov(monkeypatch, assert_golden):
    """Mat(NZ)→Vec(ND) 落到 `TMOV`，由 pto 派发到 `TMovCbufToUb`。"""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    cpp = _compile_to_cce(_mat_to_vec_kernel())
    assert_golden("\n".join(line.rstrip() for line in cpp.splitlines()), "cce")

    assert "TMOV<decltype(vec_0.tile), decltype(mat_0.tile)>(vec_0.tile, mat_0.tile);" in cpp
    # FIXP 在 5101 上就是 PIPE_FIX，对端分别是 MTE2 与 MTE3。
    assert "set_flag(PIPE_MTE2, PIPE_FIX, (event_t)0);" in cpp
    assert "wait_flag(PIPE_FIX, PIPE_MTE3, (event_t)1);" in cpp


@pytest.mark.parametrize("arch", ["3510", "9201"])
def test_other_archs_still_reject_mat_to_vec(monkeypatch, arch):
    """表是按平台登记的，5101 的放开不能漏到 3510 和 9201。"""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    with pytest.raises(NotSupported, match="unsupported data path src\\(Mat\\)->dst\\(Vec\\)"):
        _compile_to_cce(_mat_to_vec_kernel(), arch=arch)


def test_l5101_move_whitelist_keeps_the_unsupported_paths_out(monkeypatch):
    """白名单是按平台登记的：`Mat→Vec` 放开后，没有对应 pto 通路的组合仍必须被拒。

    `Scaling` 作源在 pto 侧直接 `static_assert` 失败（`TMov: Scaling tile as source is not
    supported on kirin9050`），所以这条通路必须停在白名单上。
    """
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor([64, 64], pl.DT_FP16)):
        src = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat), addr=0x0000
        )
        scaling = pl.make_tile(
            pl.TileType(shape=[1, 64], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Scaling), addr=0x0000
        )
        pl.load(src, a, [0, 0])
        pl.move(src, scaling)

    with pytest.raises(NotSupported, match=r"src\(Scaling\)->dst\(Mat\)"):
        _compile_to_cce(main)


def test_l5101_mat_to_right_still_lowers(monkeypatch):
    """已支持的 `Mat→Right` 不能被白名单改动影响。"""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    @pl.jit(auto_mutex=False)
    def main(a: pl.Tensor([64, 64], pl.DT_FP16)):
        src = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat), addr=0x0000
        )
        dst = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right), addr=0x0000
        )
        pl.load(src, a, [0, 0])
        pl.move(dst, src)

    cpp = _compile_to_cce(main)
    assert "TMOV<decltype(dst_0.tile), decltype(src_0.tile)>(dst_0.tile, src_0.tile);" in cpp
