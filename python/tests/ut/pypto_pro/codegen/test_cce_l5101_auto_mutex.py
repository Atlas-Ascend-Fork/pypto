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
"""DAV_5101 (kirin9050) auto_mutex CCE codegen.

kirin9050 keeps Cube and Vector in one SU and runs both section kinds from a single body, so
auto_mutex must survive the merged parse: a Vector-only kernel is parsed keyed on Cube, and a
Mat tile written in the Cube section is consumed by a Mat->Vec move that runs on PIPE_FIX, not
PIPE_V (Vector cannot address L1/cube memory directly).
"""

import re

import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
import pytest


def _compile_to_cce(kernel) -> str:
    import tempfile

    from pypto_pro.runtime.jit import _codegen as generate
    from pypto_pro.runtime.jit import _parse_ir

    with tempfile.TemporaryDirectory() as build_dir:
        return generate(_parse_ir(kernel, NpuArch.DAV_5101, build_dir=build_dir)).content


@pytest.fixture
def l5101(monkeypatch):
    """Front-end validation keys off PYPTOPRO_JIT_ARCH, so pin it for these cases."""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")


@pl.jit(auto_mutex=True)
def _l5101_vector_only_kernel(x: pl.Tensor[[64, 32], pl.DT_FP16]):
    tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    group = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids="auto", depth=2)
    with pl.section_vector():
        for index in pl.range(0, 2):
            tile = group[index]
            pl.load(tile, x, [index * 32, 0])
            pl.store(x, tile, [index * 32, 0])


def test_l5101_vector_only_kernel_keeps_mutex_sync(l5101):
    """The merged body is keyed on Cube, so a Vector-only kernel must not lose its mutex ops."""
    cpp = _compile_to_cce(_l5101_vector_only_kernel)

    # The single merged body is called unconditionally: no engine guard may drop it.
    # One occurrence is the definition and one is the call site; a guarded call would add
    # the (void) cast inside an #if, so check the call line itself.
    call_sites = [
        line.strip() for line in cpp.splitlines()
        if re.search(r"_impl_(cube|vector)\([A-Za-z_]", line) and "inline void" not in line
    ]
    assert len(call_sites) == 1, call_sites
    assert call_sites[0].startswith("::_l5101_vector_only_kernel_impl_cube(")
    assert "get_buf(PIPE_MTE2," in cpp
    assert "get_buf(PIPE_MTE3," in cpp
    assert cpp.count("get_buf(") == cpp.count("rls_buf(") == 2


@pl.jit(auto_mutex=True)
def _l5101_mixed_cube_vector_kernel(x: pl.Tensor[[64, 32], pl.DT_FP16]):
    tile_type = pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
    group = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0, 1])
    with pl.section_cube():
        for index in pl.range(0, 2):
            pl.load(group[index], x, [index * 32, 0])
    with pl.section_vector():
        for index in pl.range(0, 2):
            ub = pl.make_tile(
                pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
                addr=0x4000,
            )
            pl.move(ub, group[index])
            pl.store(x, ub, [index * 32, 0])


def test_l5101_mat_vec_move_syncs_on_fix_pipe(l5101, assert_golden):
    """Mat->Vec moves bytes out of L1 with TMovCbufToUb on PIPE_FIX, so the mutex must be taken
    on PIPE_FIX, not PIPE_V."""
    cpp = _compile_to_cce(_l5101_mixed_cube_vector_kernel)
    assert_golden("\n".join(line.rstrip() for line in cpp.splitlines()), "cce")

    assert "get_buf(PIPE_MTE2," in cpp  # GM -> Mat (cube section load)
    assert "get_buf(PIPE_FIX," in cpp  # Mat -> UB copy for the vector section
    assert "get_buf(PIPE_V," not in cpp  # Vector never reads L1 directly
    assert cpp.count("get_buf(") == cpp.count("rls_buf(") == 2


def _locks_by_pipe(cpp: str) -> dict[str, int]:
    """Count get_buf calls per pipe."""
    counts: dict[str, int] = {}
    for pipe in re.findall(r"get_buf\(PIPE_(\w+),", cpp):
        counts[pipe] = counts.get(pipe, 0) + 1
    return counts


@pl.jit(auto_mutex=True)
def _l5101_mat_to_bias_kernel(x: pl.Tensor[[1, 256], pl.DT_INT32]):
    # Bias carries s32: caller converts the fp16 bias to s32 in DDR first, then this moves it
    # DDR -> L1 -> BT unchanged (CVT_MODE=00). Both tiles are one row so the bias table shape
    # and the NZ inner-box exemption agree.
    mat_type = pl.TileType(shape=[1, 256], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Mat)
    bias_type = pl.TileType(shape=[1, 256], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Bias)
    mat = pl.make_tile_group(type=mat_type, addrs=[0], mutex_ids=[0], depth=1)
    bias = pl.make_tile_group(type=bias_type, addrs=[0], mutex_ids=[1], depth=1)
    pl.load(mat[0], x, [0, 0])
    pl.move(bias[0], mat[0])


def test_l5101_mat_to_bias_syncs_on_mte1(l5101):
    """Mat->Bias hands the tile to the bias table on MTE1.

    The move locks both of its endpoints, so MTE1 carries two pairs, one for the source Mat
    tile and one for the destination Bias tile.
    """
    cpp = _compile_to_cce(_l5101_mat_to_bias_kernel)

    assert _locks_by_pipe(cpp) == {"MTE2": 1, "MTE1": 2}
    assert cpp.count("get_buf(") == cpp.count("rls_buf(")


@pl.jit(auto_mutex=True)
def _l5101_vec_to_mat_kernel(x: pl.Tensor[[16, 16], pl.DT_FP32], out: pl.Tensor[[16, 16], pl.DT_FP32]):
    vec_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    mat_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat)
    vec = pl.make_tile_group(type=vec_type, addrs=[0], mutex_ids=[0], depth=1)
    mat = pl.make_tile_group(type=mat_type, addrs=[0], mutex_ids=[1], depth=1)
    pl.load(vec[0], x, [0, 0])
    pl.move(mat[0], vec[0])
    pl.store(out, mat[0], [0, 0])


def test_l5101_vec_to_mat_syncs_on_mte3(l5101):
    """Vec->Mat extracts back into L1 on MTE3.

    A move locks both of its endpoints, so the extract takes two MTE3 pairs (source Vec and
    destination Mat), and the following store to GM adds a third on the Mat tile.
    """
    cpp = _compile_to_cce(_l5101_vec_to_mat_kernel)

    assert _locks_by_pipe(cpp) == {"MTE2": 1, "MTE3": 3}
    assert cpp.count("get_buf(") == cpp.count("rls_buf(")


def test_l5101_shared_buffers_emit_one_lock_pair_per_pipe(l5101):
    """Two tile groups on the same mutex ID must not duplicate the lock for a single op."""
    cpp = _compile_to_cce(_l5101_same_id_kernel)

    locks = _locks_by_pipe(cpp)
    assert locks == {"MTE2": 1, "FIX": 1, "MTE3": 1}, locks
    assert cpp.count("get_buf(") == cpp.count("rls_buf(")


@pl.jit(auto_mutex=True)
def _l5101_same_id_kernel(x: pl.Tensor[[64, 64], pl.DT_FP16]):
    mat_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
    vec_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    mat = pl.make_tile_group(type=mat_type, addrs=[0], mutex_ids=[0], depth=1)
    vec = pl.make_tile_group(type=vec_type, addrs=[0x4000], mutex_ids=[0], depth=1)
    with pl.section_cube():
        pl.load(mat[0], x, [0, 0])
    with pl.section_vector():
        pl.move(vec[0], mat[0])
        pl.store(x, vec[0], [0, 0])


@pl.jit(auto_mutex=True)
def _l5101_reuse_windows(x: pl.Tensor[[160, 64], pl.DT_FP16], out: pl.Tensor[[160, 64], pl.DT_FP16]):
    mat_type = pl.TileType(shape=[32, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
    part_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    dst_type = pl.TileType(shape=[32, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    mat = pl.make_tile_group(type=mat_type, addrs=0, mutex_ids="auto", depth=2)
    part = pl.make_tile_group(type=part_type, addrs=0, mutex_ids="auto", depth=2)
    dst = pl.make_tile_group(type=dst_type, addrs=0x2000, mutex_ids="auto", depth=2)
    for i in pl.range(0, 5):
        with pl.section_cube():
            pl.load(mat.next(), x, [i * 32, 0])
        with pl.section_vector():
            tile = part.next()
            window = dst.next()
            pl.load(window, out, [i * 32, 0])
            pl.move(tile, mat.next(), [16, 48])
            pl.insert(window, tile, [7, 16])
            pl.store(out, window, [i * 32, 0])


def test_l5101_extract_insert_reuse_two_slots(l5101, assert_golden):
    """Five iterations visit slots 0, 1, 0, 1, 0 with independent producer and consumer cursors."""
    cpp = _compile_to_cce(_l5101_reuse_windows)
    assert_golden("\n".join(line.rstrip() for line in cpp.splitlines()), "cce")
    loop = cpp.split("for (", 1)[1].split("continue;", 1)[0]
    # Track each (pipe, mutex) across the transfer, including both endpoints of a copy.
    events = re.findall(r"(get_buf|rls_buf)\(PIPE_(\w+), (\w+), 0\)|\b(TLOAD|TEXTRACT|TINSERT|TSTORE)\b", loop)
    active = set()
    transfers = []
    for action, pipe, mutex, op in events:
        if action == "get_buf":
            assert (pipe, mutex) not in active
            active.add((pipe, mutex))
        elif action == "rls_buf":
            active.remove((pipe, mutex))
        else:
            transfers.append((op, sorted(p for p, _ in active)))
    assert not active
    assert transfers == [
        ("TLOAD", ["MTE2"]),
        ("TLOAD", ["MTE2"]),
        ("TEXTRACT", ["FIX", "FIX"]),
        ("TINSERT", ["V", "V"]),
        ("TSTORE", ["MTE3"]),
    ]
