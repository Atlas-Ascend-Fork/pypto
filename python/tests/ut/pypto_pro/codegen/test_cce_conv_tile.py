#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A conv-layout TileType lowers to a multi-dim pto::ConvTile, not a 2-D pto::Tile.

The frontend selects the pto::ConvTile path from the layout alone; codegen must emit
``ConvTile<TileType::Mat, <ctype>, <BufferSize>, pto::Layout::<X>, ConvTileShape<...>,
ConvTileShape<...>>`` for it (the 6th ValidShape_ parameter is always present: the IR
constructor normalizes an omitted valid_shape to all -1 / DYNAMIC, so every conv tile is
runtime-settable unless a static dim is declared) and keep emitting ``Tile<...>`` for every
other tile. Tiles are declared at their allocation site as ``SyncedTile<PtoTile, N>``, so
the ConvTile is the synced tile's underlying type and its instance passes no 2-D
``(rows, cols)`` constructor arguments. These read the generated C++ directly, so they need
no device and no bisheng.
"""

import os
from pathlib import Path
import re

import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
from test_common import capture_codegen_targets

_GOLDEN_DIR = Path(__file__).parent / "test_cce_conv_tile_src"


def _compile_to_cce(kernel) -> str:
    from pypto_pro.runtime.jit import _assemble_cv_source

    cube, vector = capture_codegen_targets(kernel, NpuArch.DAV_3510, "")
    return _assemble_cv_source(cube, vector).content


def _source_golden(kernel, golden_name: str) -> str:
    """Whole generated CCE source, compared against the .pypto.cce golden.

    Set PYPTO_RENDER_IR=1 to (re)generate the golden files.
    """
    source = _compile_to_cce(kernel)
    golden_path = _GOLDEN_DIR / f"{golden_name}.pypto.cce"
    if os.environ.get("PYPTO_RENDER_IR"):
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(source.rstrip("\n") + "\n", encoding="utf-8")
        return source
    golden = golden_path.read_text(encoding="utf-8")
    assert source.rstrip("\n") == golden.rstrip("\n")
    return source


def _tile_alias(source: str, tile_group: str) -> str:
    """The underlying pto tile type of the group's first allocated slot."""
    match = re.search(rf"using _tg_{re.escape(tile_group)}_tiles_0_0_Type = SyncedTile<(.*), \d+>;", source)
    assert match is not None, f"no tile alias found for '{tile_group}'"
    return match.group(1)


def _conv_tile_alias(source: str, tile_group: str) -> str:
    alias = _tile_alias(source, tile_group)
    assert alias.startswith("ConvTile<"), f"'{tile_group}' did not lower to a ConvTile: {alias}"
    return alias


def _conv_tile_decl_args(source: str, tile_group: str) -> str:
    """The constructor arguments of the first ConvTile instance of a group."""
    tile = re.escape(f"_tg_{tile_group}_tiles_0_0")
    match = re.search(rf"{tile}_Type {tile}\{{[A-Za-z0-9_]+::PtoTile\(([^)]*)\), \{{", source)
    assert match is not None, f"no ConvTile instance found for '{tile_group}'"
    return match.group(1)


@pl.jit(auto_mutex=True)
def _fmap_kernel(x: pl.Tensor[[64], pl.DT_FP16]):
    tt = pl.TileType(
        shape=[1, 4, 8, 8, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0
    )
    g = pl.make_tile_group(type=tt, addrs=0, depth=1, mutex_ids=[0])
    _ = g.next()


@pl.jit(auto_mutex=True)
def _fmap3d_kernel(x: pl.Tensor[[64], pl.DT_FP16]):
    tt = pl.TileType(
        shape=[1, 2, 4, 8, 8, 16],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Mat,
        layout=pl.Layout.NDC1HWC0,
    )
    g = pl.make_tile_group(type=tt, addrs=0, depth=1, mutex_ids=[0])
    _ = g.next()


@pl.jit(auto_mutex=True)
def _weight_kernel(x: pl.Tensor[[64], pl.DT_FP16]):
    tt = pl.TileType(
        shape=[64, 4, 16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.Layout.FRACTAL_Z
    )
    g = pl.make_tile_group(type=tt, addrs=0, depth=1, mutex_ids=[0])
    _ = g.next()


@pl.jit(auto_mutex=True)
def _weight3d_kernel(x: pl.Tensor[[64], pl.DT_FP16]):
    tt = pl.TileType(
        shape=[64, 4, 16, 16],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Mat,
        layout=pl.Layout.FRACTAL_Z_3D,
    )
    g = pl.make_tile_group(type=tt, addrs=0, depth=1, mutex_ids=[0])
    _ = g.next()


@pl.jit(auto_mutex=True)
def _fmap_valid_kernel(x: pl.Tensor[[64], pl.DT_FP16]):
    tt = pl.TileType(
        shape=[1, 4, 8, 8, 16],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Mat,
        layout=pl.Layout.NC1HWC0,
        valid_shape=[-1, -1, -1, -1, -1],
    )
    g = pl.make_tile_group(type=tt, addrs=0, depth=1, mutex_ids=[0])
    _ = g.next()


@pl.jit(auto_mutex=True)
def _weight_valid_mixed_kernel(x: pl.Tensor[[64], pl.DT_FP16]):
    tt = pl.TileType(
        shape=[64, 4, 16, 16],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Mat,
        layout=pl.Layout.FRACTAL_Z,
        valid_shape=[-1, -1, 16, 16],
    )
    g = pl.make_tile_group(type=tt, addrs=0, depth=1, mutex_ids=[0])
    _ = g.next()


@pl.jit(auto_mutex=True)
def _fmap_set_validshape_kernel(x: pl.Tensor[[64], pl.DT_FP16]):
    tt = pl.TileType(
        shape=[1, 4, 8, 8, 16],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Mat,
        layout=pl.Layout.NC1HWC0,
        valid_shape=[-1, -1, -1, -1, -1],
    )
    g = pl.make_tile_group(type=tt, addrs=0, depth=1, mutex_ids=[0])
    pl.set_validshape(g.next(), [1, 4, 4, 4, 16])


@pl.jit(auto_mutex=True)
def _conv_valid_dims_kernel(out: pl.Tensor[[4], pl.DT_INT64], height: pl.DT_INT64):
    tt = pl.TileType(
        shape=[1, 1, 2, 8, 8, 16], dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NDC1HWC0,
    )
    g = pl.make_tile_group(type=tt, addrs=0, depth=1, mutex_ids=[0])
    with pl.section_cube():
        tile = g.next()
        pl.set_validshape(tile, [1, 1, 2, height, 8, 16])
        out[0] = tile.valid_shape[0]
        out[1] = tile.valid_shape[3]
        out[2] = tile.valid_shape[5]
        pl.set_validshape(tile, [1, 1, 2, 2, 8, 16])
        out[3] = tile.valid_shape[3]


def test_conv_valid_dims_after_set_validshape(assert_golden):
    assert_golden(_compile_to_cce(_conv_valid_dims_kernel), "cce")


def test_conv_nc1hwc0_lowers_to_conv_tile():
    # BufferSize = 1*4*8*8*16 = 4096 elements; C0 = 16 for FP16.
    src = _source_golden(_fmap_kernel, "fmap_nc1hwc0")
    alias = _conv_tile_alias(src, "g")
    assert alias == (
        "ConvTile<TileType::Mat, half, 4096, pto::Layout::NC1HWC0, ConvTileShape<1, 4, 8, 8, 16>, "
        "ConvTileShape<-1, -1, -1, -1, -1>>"
    )


def test_conv_fractal_z_lowers_to_conv_tile():
    # BufferSize = 64*4*16*16 = 65536 elements.
    src = _source_golden(_weight_kernel, "weight_fractal_z")
    alias = _conv_tile_alias(src, "g")
    assert alias == (
        "ConvTile<TileType::Mat, half, 65536, pto::Layout::FRACTAL_Z, ConvTileShape<64, 4, 16, 16>, "
        "ConvTileShape<-1, -1, -1, -1>>"
    )


def test_conv_ndc1hwc0_lowers_to_conv_tile():
    # BufferSize = 1*2*4*8*8*16 = 8192 elements.
    src = _source_golden(_fmap3d_kernel, "fmap3d_ndc1hwc0")
    alias = _conv_tile_alias(src, "g")
    assert alias == (
        "ConvTile<TileType::Mat, half, 8192, pto::Layout::NDC1HWC0, ConvTileShape<1, 2, 4, 8, 8, 16>, "
        "ConvTileShape<-1, -1, -1, -1, -1, -1>>"
    )


def test_conv_fractal_z_3d_lowers_to_conv_tile():
    # BufferSize = 64*4*16*16 = 65536 elements.
    src = _source_golden(_weight3d_kernel, "wgt3d_fractal_z_3d")
    alias = _conv_tile_alias(src, "g")
    assert alias == (
        "ConvTile<TileType::Mat, half, 65536, pto::Layout::FRACTAL_Z_3D, ConvTileShape<64, 4, 16, 16>, "
        "ConvTileShape<-1, -1, -1, -1>>"
    )


def test_plain_tile_still_lowers_to_tile():
    @pl.jit(auto_mutex=True)
    def k(x: pl.Tensor[[64, 64], pl.DT_FP16]):
        tt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        g = pl.make_tile_group(type=tt, addrs=0, depth=1, mutex_ids=[0])
        _ = g.next()

    src = _source_golden(k, "plain_tile")
    assert "ConvTile<" not in src
    assert _tile_alias(src, "g").startswith("Tile<")


def test_conv_tile_declared_without_2d_ctor_args():
    # A pto::ConvTile carries its whole shape in ConvTileShape<...> and has no ``(rows, cols)``
    # constructor; emitting the 2-D Tile ctor args makes the device build fail (pto's ConvTile
    # static_asserts that ctor values are int64_t and match the dynamic-dimension count).
    for kernel, golden in (
        (_fmap_kernel, "fmap_nc1hwc0"),
        (_fmap3d_kernel, "fmap3d_ndc1hwc0"),
        (_weight_kernel, "weight_fractal_z"),
        (_weight3d_kernel, "wgt3d_fractal_z_3d"),
    ):
        assert _conv_tile_decl_args(_source_golden(kernel, golden), "g") == ""


def test_conv_all_dynamic_valid_shape_emits_sixth_template_param():
    # An all-dynamic valid_shape lowers to the ValidShape_ template parameter with every dim
    # at -1 (DYNAMIC); the declaration is what makes each dim runtime-settable.
    src = _source_golden(_fmap_valid_kernel, "fmap_valid_all_dynamic")
    alias = _conv_tile_alias(src, "g")
    assert alias == (
        "ConvTile<TileType::Mat, half, 4096, pto::Layout::NC1HWC0, ConvTileShape<1, 4, 8, 8, 16>, "
        "ConvTileShape<-1, -1, -1, -1, -1>>"
    )


def test_conv_mixed_valid_shape_emits_static_constants():
    # A static valid dim keeps its compile-time value in the template; -1 dims stay dynamic.
    src = _source_golden(_weight_valid_mixed_kernel, "wgt_valid_mixed_fractal_z")
    alias = _conv_tile_alias(src, "g")
    assert alias == (
        "ConvTile<TileType::Mat, half, 65536, pto::Layout::FRACTAL_Z, ConvTileShape<64, 4, 16, 16>, "
        "ConvTileShape<-1, -1, 16, 16>>"
    )


def test_conv_set_validshape_emits_one_value_per_dim():
    # The 2-D form passes (row, col); a conv tile passes one value per shape dim, which is what
    # pto::ConvTile::SetValidShape expects (argument count == the dynamic dim count), with
    # every value cast to int64_t (bare literals deduce int and fail the template's
    # static_assert).
    src = _source_golden(_fmap_set_validshape_kernel, "fmap_set_validshape")
    assert re.search(r"\.SetValidShape\(\n?\s*static_cast<int64_t>\(1\), ", src) is not None
    assert re.search(r"static_cast<int64_t>\(16\)\n?\s*\);", src) is not None


def test_conv_load_clamps_window_c_when_cin_tails():
    # C_in=3 fmap loaded into a 16-channel NC1HWC0 window: the GM view's C extent is
    # first clamped to min(16, 3 - 0) as an all-constant ternary the compiler folds, so
    # the read never passes the tensor end, and then bounded by the window's runtime
    # valid C1 * C0 like every feature-map extent. Only the view is clamped --
    # setValidShape stays the caller's own decision.
    @pl.jit(auto_mutex=True)
    def k(x: pl.Tensor[[1, 3, 8, 8], pl.DT_FP16]):
        tt = pl.TileType(
            shape=[1, 1, 8, 8, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0
        )
        g = pl.make_tile_group(type=tt, addrs=0, depth=1, mutex_ids=[0])
        with pl.section_cube():
            window = g.next()
            pl.load(window, x, [0, 0, 0, 0])

    src = _source_golden(k, "conv_cin_tail")
    assert ".SetShape<1, 2, 3, 4>(1, ((16 < (3 - 0) ? 16 : (3 - 0)) < " in src
    assert re.search(
        r"GetValidShape\(1\)\) \* static_cast<int64_t>\([^)]*\.GetValidShape\(4\)\)\)"
        r" \? \(16 < \(3 - 0\) \? 16 : \(3 - 0\)\)",
        src,
    )
    assert re.search(
        r", \(8 < static_cast<int64_t>\([^)]*\.GetValidShape\(2\)\)"
        r" \? 8 : static_cast<int64_t>\([^)]*\.GetValidShape\(2\)\)\)",
        src,
    )
    assert "SetValidShape" not in src


def test_conv_fmap_load_and_img2col_follow_valid_shape():
    # A feature-map window is packed in L1 by its runtime valid shape: the load goes
    # through a descriptor declared with it and reads a GM window bounded by it, and
    # img2col takes FmapH / FmapW / ChannelSize from the same valid shape. The physical
    # tile keeps its capacity (BufferSize) and address.
    @pl.jit(auto_mutex=True)
    def k(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16]):
        fmap_type = pl.TileType(
            shape=[1, 1, 2, 8, 16],
            dtype=pl.DT_FP16,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.Layout.NC1HWC0,
            valid_shape=[-1, -1, -1, -1, -1],
        )
        a_type = pl.TileType(shape=[16, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
        fmap = pl.make_tile_group(type=fmap_type, addrs=0, depth=1, mutex_ids=[0])
        a = pl.make_tile_group(type=a_type, addrs=0, depth=1, mutex_ids=[1])
        cfg = pl.Img2ColConfig(kernel=[2, 1], stride=[1, 1], dilation=[1, 1], padding=[0, 1, 0, 0])
        with pl.section_cube():
            window = fmap.next()
            dst = a.next()
            pl.set_validshape(window, [1, 1, 1, 8, 16])
            pl.load(window, x, [0, 0, 2, 0])
            pl.img2col(dst, window, config=cfg, pos_m=0, pos_k=0)

    src = _source_golden(k, "conv_valid_window")
    assert re.search(
        r"\.SetShape<1, 2, 3, 4>\(1, .*, \(2 < static_cast<int64_t>\([^)]*\.GetValidShape\(2\)\) \? 2", src
    )
    assert (
        "ConvTile<pto::TileType::Mat, half, 256, pto::Layout::NC1HWC0, pto::ConvTileShape<-1, -1, -1, -1, -1>>" in src
    )
    assert re.search(r"TASSIGN\(__transfer0_packed0, \(uint64_t\)\([^)]*\.data\(\)\)\);", src)
    assert "TLOAD(__transfer0_packed0, __transfer0);" in src
    assert "__transfer0_packed0.SetStride" not in src
    assert re.search(r"\.SetFmapH\(static_cast<uint16_t>\([^)]*\.GetValidShape\(2\)\)\);", src)
    assert re.search(r"\.SetFmapW\(static_cast<uint16_t>\([^)]*\.GetValidShape\(3\)\)\);", src)
    assert re.search(
        r"\.SetChannelSize\(static_cast<uint16_t>\([^)]*\.GetValidShape\(1\) \* [^)]*\.GetValidShape\(4\)\)\);",
        src,
    )


def test_conv_load_with_strides_sets_them_on_the_load_descriptor():
    @pl.jit(auto_mutex=True)
    def k(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16]):
        fmap_type = pl.TileType(
            shape=[1, 1, 2, 8, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0,
            strides=[2, 3],
        )
        fmap = pl.make_tile_group(type=fmap_type, addrs=0, depth=1, mutex_ids=[0])
        with pl.section_cube():
            pl.load(fmap.next(), x, [0, 0, 0, 0])

    src = _compile_to_cce(k)
    load = src.index("TLOAD(__transfer0_packed0, __transfer0);")
    assert src.index("__transfer0_packed0.SetStrideH(2);") < load
    assert src.index("__transfer0_packed0.SetStrideW(3);") < load


def test_sanitizer_skips_conv_load_bounds_and_keeps_matrix_load_bounds(tmp_path):
    from pypto_pro.runtime.jit import _codegen, _parse_ir

    @pl.jit(arch="3510", auto_mutex=False, sanitizer=True)
    def kernel(x: pl.Tensor[[1, 3, 8, 8], pl.DT_FP16], y: pl.Tensor[[16, 16], pl.DT_FP16]):
        with pl.section_cube():
            fmap_type = pl.TileType(
                shape=[1, 1, 8, 8, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0
            )
            matrix_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
            fmap = pl.make_tile(fmap_type, addr=0)
            matrix = pl.make_tile(matrix_type, addr=2048)
            pl.load(fmap, x, [0, 0, 0, 0])
            pl.load(matrix, y, [0, 0])

    src = _codegen(_parse_ir(kernel, arch=NpuArch.DAV_3510, build_dir=str(tmp_path))).content
    # The conv load goes through a packed window, so name the tiles by their address assignment.
    fmap, matrix = re.findall(r"^\s*TASSIGN\((\w+\.tile), 0x[0-9A-Fa-f]+\);", src, re.MULTILINE)
    # Each record is one call of the sanitizer log entry
    log_writes = [line for line in src.splitlines() if "PyptoSanitizerLog(" in line or "PyptoSanitizerLogSimt(" in line]
    for getter in (".GetValidRow()", ".GetValidCol()"):
        assert not any(fmap + getter in line for line in log_writes)
        assert any(matrix + getter in line for line in log_writes)
