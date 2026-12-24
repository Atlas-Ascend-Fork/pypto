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

"""Golden coverage for sanitizer instrumentation of ops that emit several records per call."""

from tempfile import TemporaryDirectory

import pypto_pro.language as pl
import pytest

_TILE = 64


@pl.jit(sanitizer=True, auto_mutex=True)
def _sanitized_move_store_kernel(
    x: pl.Tensor[[2 * _TILE, _TILE], pl.DT_FP16], y: pl.Tensor[[2 * _TILE, _TILE], pl.DT_FP16]
):
    tile_type = pl.TileType(shape=[_TILE, _TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    source = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0, 1])
    target = pl.make_tile_group(type=tile_type, addrs=0x4000, mutex_ids=[2, 3])
    with pl.section_vector():
        for index in pl.range(0, 2):
            src = source[index]
            dst = target[index]
            pl.load(src, x, [index * _TILE, 0])
            pl.move(dst, src)
            dst[1, 0] = src[0, 0]
            pl.store(y, dst, [index * _TILE, 0])


def _cube_tiles():
    mat_a = pl.make_tile_group(
        type=pl.TileType(shape=[_TILE, _TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat),
        addrs=0x0000,
        mutex_ids=[0],
    )
    left = pl.make_tile_group(
        type=pl.TileType(shape=[_TILE, _TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left),
        addrs=0x0000,
        mutex_ids=[2],
    )
    right = pl.make_tile_group(
        type=pl.TileType(shape=[_TILE, _TILE], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right),
        addrs=0x0000,
        mutex_ids=[3],
    )
    acc = pl.make_tile_group(
        type=pl.TileType(shape=[_TILE, _TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
        addrs=0x0000,
        mutex_ids=[4],
    )
    return mat_a, left, right, acc


@pl.jit(sanitizer=True, auto_mutex=True)
def _sanitized_matmul_insert_kernel(a: pl.Tensor[[_TILE, _TILE], pl.DT_FP16], b: pl.Tensor[[_TILE, _TILE], pl.DT_FP16]):
    """matmul(Final) followed by insert(Final): the phase chain that once lacked insert records."""
    mat_a, left, right, acc = _cube_tiles()
    out = pl.make_tile(
        pl.TileType(shape=[_TILE, _TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat), addr=0x8000
    )
    with pl.section_cube():
        pl.load(mat_a.current(), a, [0, 0])
        pl.move(left.current(), mat_a.current())
        pl.load(mat_a.current(), b, [0, 0])
        pl.move(right.current(), mat_a.current())
        pl.matmul(acc.current(), left.current(), right.current(), phase=pl.AccPhase.Final)
        pl.insert(out, acc.current(), [0, 0], phase=pl.STPhase.Final)


def _compile_to_cce(kernel) -> str:
    from pypto_pro.runtime.jit import _codegen, _parse_ir
    from pypto_pro.runtime.platform import normalize_arch

    with TemporaryDirectory() as build_dir:
        prepared = _parse_ir(kernel, arch=normalize_arch("3510"), build_dir=build_dir)
        return _codegen(prepared).content


@pytest.mark.parametrize("kernel", (_sanitized_move_store_kernel, _sanitized_matmul_insert_kernel))
def test_sanitizer_multi_record_ops_codegen(assert_golden, kernel):
    cpp = _compile_to_cce(kernel)
    # Tile-group structs are emitted with trailing blanks; the repository forbids them in stored files
    assert_golden("\n".join(line.rstrip() for line in cpp.splitlines()), "cce")
    # The write protocol lives in the header: the kernel makes one call per record and nothing else
    assert "#include <pypto_sanitizer.h>" in cpp
    assert cpp.count("PyptoSanitizerLogRegion<") == 1
    assert "__log_base" not in cpp and "__pypto_log_words" not in cpp and "PyptoSanitizerWriteRecord(" not in cpp
    assert cpp.count("PyptoSanitizerLog(") + cpp.count("PyptoSanitizerLogSimt(") >= 4
