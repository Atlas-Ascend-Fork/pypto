#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""``pl.load_tile`` block-index mapping for HF4 scale tensors (host-only, no device).

A ``DT_HF4_SCALE`` Tensor is declared ``[K // 64 groups, X]`` but its bytes are laid
out ``[X, groups]``; a UINT8 L1 scale Tile packs four uint8 per K group. ``load_tile`` takes
tile-block indices, so the frontend must translate them to the ``[group_word, X]`` offsets
the ``block.load`` codegen reads: group axis advances ``tile_extent // 4`` words, the X axis
advances its full extent. These tests assert the resulting ``block.load`` offsets.
"""

from pypto_pro import ir
from pypto_pro._errors import NotSupported
import pypto_pro.language as pl
from pypto_pro.runtime.jit import _parse_target_programs
from pypto_pro.runtime.kernel import extract_func_source_info, parse_target_program
import pytest


def _find_call(func: ir.Function, name: str):
    return next(
        stmt.value
        for stmt in func.body.stmts
        if (isinstance(stmt, ir.AssignStmt) and not stmt.targets) and stmt.value.name == name
    )


def _load_tile_offsets(main):
    program = parse_target_program(main, ir.SectionKind.Cube).program
    call = _find_call(program.get_function(main.__name__), "block.load")
    return [offset.value for offset in call.args[2].elements]


@pytest.mark.parametrize(
    "tile_offsets,expected",
    [
        ([0, 0], [0, 0]),
        ([1, 0], [2, 0]),
        ([0, 1], [0, 128]),
        ([1, 1], [2, 128]),
    ],
)
def test_load_tile_hf4_scale_nd_offsets(monkeypatch, tile_offsets, expected):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "9201")

    @pl.jit(auto_mutex=True)
    def main(scale: pl.Tensor[[4, 256], pl.DT_HF4_SCALE, pl.Layout.HIF4_SCALE_ND]):
        tile = pl.make_tile(
            pl.TileType(shape=[128, 8], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat,
                        layout=pl.ZZ, fractal=32),
            addr=0,
        )
        with pl.section_cube():
            pl.load_tile(tile, scale, tile_offsets)

    # ND: group axis = columns (8 -> 2 words), X axis = rows (128).
    assert _load_tile_offsets(main) == expected


@pytest.mark.parametrize(
    "tile_offsets,expected",
    [
        ([0, 0], [0, 0]),
        ([1, 0], [2, 0]),
        ([0, 1], [0, 128]),
        ([1, 1], [2, 128]),
    ],
)
def test_load_tile_hf4_scale_dn_offsets(monkeypatch, tile_offsets, expected):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "9201")

    @pl.jit(auto_mutex=True)
    def main(scale: pl.Tensor[[4, 256], pl.DT_HF4_SCALE, pl.Layout.HIF4_SCALE_DN]):
        tile = pl.make_tile(
            pl.TileType(shape=[8, 128], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat,
                        layout=pl.NN, fractal=32),
            addr=0,
        )
        with pl.section_cube():
            pl.load_tile(tile, scale, tile_offsets)

    # DN: group axis = rows (8 -> 2 words), X axis = columns (128).
    assert _load_tile_offsets(main) == expected


def test_load_tile_hf4_scale_rejects_transpose(monkeypatch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "9201")

    @pl.jit(auto_mutex=True)
    def main(scale: pl.Tensor[[4, 256], pl.DT_HF4_SCALE, pl.Layout.HIF4_SCALE_ND]):
        tile = pl.make_tile(
            pl.TileType(shape=[128, 8], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat,
                        layout=pl.ZZ, fractal=32),
            addr=0,
        )
        with pl.section_cube():
            pl.load_tile(tile, scale, [0, 0], order=[1, 0])

    with pytest.raises(NotSupported, match="order transposition"):
        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize(
    "tile_offsets,expected",
    [
        ([0, 0], [0, 0]),
        ([1, 0], [64, 0]),
        ([0, 1], [0, 16]),
        ([1, 1], [64, 16]),
    ],
)
def test_load_tile_hif4_a_zz_uses_element_block(monkeypatch, tile_offsets, expected):
    # HIF4_A_ZZ is already a uint8 fractal patch: load_tile uses the ordinary
    # element-block mapping (block index * tile extent), not the HF4_SCALE word map.
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "9201")

    @pl.jit(auto_mutex=True)
    def main(scale: pl.Tensor[[128, 32], pl.DT_UINT8, pl.Layout.HIF4_A_ZZ]):
        tile = pl.make_tile(
            pl.TileType(shape=[64, 16], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat,
                        layout=pl.ZZ, fractal=32),
            addr=0,
        )
        with pl.section_cube():
            pl.load_tile(tile, scale, tile_offsets)

    assert _load_tile_offsets(main) == expected


def test_load_tile_hf4_scale_rejects_group_extent_not_multiple_of_4(monkeypatch):
    # An HF4 scale tile packs four uint8 per K group, so its group-axis extent (the
    # column axis for ND) must be a multiple of 4; a 6-wide tile is rejected.
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "9201")

    @pl.jit(auto_mutex=True)
    def main(scale: pl.Tensor[[4, 256], pl.DT_HF4_SCALE, pl.Layout.HIF4_SCALE_ND]):
        tile = pl.make_tile(
            pl.TileType(shape=[128, 6], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat,
                        layout=pl.ZZ, fractal=32),
            addr=0,
        )
        with pl.section_cube():
            pl.load_tile(tile, scale, [0, 0])

    from pypto_pro._errors import InvalidShape
    with pytest.raises(InvalidShape, match="multiple of 4"):
        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize(
    "src_layout,src_shape,tile_shape,dst_layout",
    [
        (pl.Layout.HIF4_A_ZZ, [128, 32], [64, 16], pl.ZZ),
        (pl.Layout.HIF4_B_NN, [32, 128], [16, 64], pl.NN),
    ],
)
def test_load_tile_hif4_patch_layouts_reject_transpose(
    monkeypatch, src_layout, src_shape, tile_shape, dst_layout
):
    # HIF4_A_ZZ / HIF4_B_NN are uint8 patch layouts (no 4B-word expansion) but the ISA
    # still maps them 1:1 (A=>ZZ, B=>NN) with no transposed load, so `order=[1,0]` must be
    # rejected just like the HIF4_SCALE_ND/DN word layouts.
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "9201")

    @pl.jit(auto_mutex=True)
    def main(scale: pl.Tensor[src_shape, pl.DT_UINT8, src_layout]):
        tile = pl.make_tile(
            pl.TileType(shape=tile_shape, dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat,
                        layout=dst_layout, fractal=32),
            addr=0,
        )
        with pl.section_cube():
            pl.load_tile(tile, scale, [0, 0], order=[1, 0])

    with pytest.raises(NotSupported, match="order transposition"):
        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize(
    "src_layout,src_shape,tile_shape,dst_layout",
    [
        (pl.Layout.HIF4_SCALE_ND, [4, 256], [128, 8], pl.ZZ),
        (pl.Layout.HIF4_SCALE_DN, [4, 256], [8, 128], pl.NN),
    ],
)
def test_load_hif4_word_layouts_reject_transpose(
    monkeypatch, src_layout, src_shape, tile_shape, dst_layout
):
    # pl.load of the 4B-word HF4 scale layouts must reject a transposed order too
    # (previously pl.load had no such guard and silently ignored is_transpose).
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "9201")

    @pl.jit(auto_mutex=True)
    def main(scale: pl.Tensor[src_shape, pl.DT_HF4_SCALE, src_layout]):
        tile = pl.make_tile(
            pl.TileType(shape=tile_shape, dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat,
                        layout=dst_layout, fractal=32),
            addr=0,
        )
        with pl.section_cube():
            pl.load(tile, scale, [0, 0], order=[1, 0])

    with pytest.raises(NotSupported, match="order transposition"):
        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize(
    "src_layout,src_shape,tile_shape,dst_layout",
    [
        (pl.Layout.HIF4_A_ZZ, [128, 32], [64, 16], pl.ZZ),
        (pl.Layout.HIF4_B_NN, [32, 128], [16, 64], pl.NN),
    ],
)
def test_load_hif4_patch_layouts_reject_transpose(
    monkeypatch, src_layout, src_shape, tile_shape, dst_layout
):
    # Same guard for the uint8 patch layouts via pl.load.
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "9201")

    @pl.jit(auto_mutex=True)
    def main(scale: pl.Tensor[src_shape, pl.DT_UINT8, src_layout]):
        tile = pl.make_tile(
            pl.TileType(shape=tile_shape, dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Mat,
                        layout=dst_layout, fractal=32),
            addr=0,
        )
        with pl.section_cube():
            pl.load(tile, scale, [0, 0], order=[1, 0])

    with pytest.raises(NotSupported, match="order transposition"):
        parse_target_program(main, ir.SectionKind.Cube)


@pytest.mark.parametrize("arch,ok", [("9201", True), ("3510", False)])
def test_hf4_dtype_declaration_is_9201_only(monkeypatch, arch, ok):
    # HF4 / HF4_SCALE dtypes are DAV_9201-only; the JIT parse path rejects them for
    # another arch right after parsing (before target-op validation / codegen).
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)

    @pl.jit(auto_mutex=True)
    def main(a: pl.Tensor[[64, 64], pl.DT_HF4]):
        with pl.section_cube():
            pass

    source_info = extract_func_source_info(main._func)
    if ok:
        _parse_target_programs(main, source_info)
    else:
        with pytest.raises(NotSupported, match="DAV_9201"):
            _parse_target_programs(main, source_info)


@pytest.mark.parametrize("arch,ok", [("9201", True), ("3510", False)])
def test_hif4_layout_declaration_is_9201_only(monkeypatch, arch, ok):
    # Any of the four HIF4_* layouts is DAV_9201-only at declaration time too.
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)

    @pl.jit(auto_mutex=True)
    def main(a: pl.Tensor[[64, 8], pl.DT_UINT8, pl.Layout.HIF4_A_ZZ]):
        with pl.section_cube():
            pass

    source_info = extract_func_source_info(main._func)
    if ok:
        _parse_target_programs(main, source_info)
    else:
        with pytest.raises(NotSupported, match="DAV_9201"):
            _parse_target_programs(main, source_info)
