#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License"). Please refer to the License for details.
# You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Conv-form pl.load: framework-native NCHW/NCDHW sources into ConvTiles.

The destination ConvTile's layout decides the source interpretation:
NC1HWC0 / FRACTAL_Z load NCHW [N, C, H, W] (rank 4); NDC1HWC0 / FRACTAL_Z_3D load
NCDHW [N, C, D, H, W] (rank 5).
"""

from pypto_pro._errors import InvalidArgument, InvalidShape, InvalidType, InvalidVal, NotSupported
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from test_common import capture_codegen_targets

from pypto.pypto_impl import ir

C0 = 16


def _fmap2d_type(dtype=pl.DT_FP16, c0=C0):
    # NC1HWC0 [N, C1, H, W, C0]
    return pl.TileType(shape=[1, 1, 8, 8, c0], dtype=dtype, target_memory=pl.MemorySpace.Mat,
                       layout=pl.Layout.NC1HWC0)


def _fmap3d_type(dtype=pl.DT_FP16, c0=C0):
    # NDC1HWC0 [N, D, C1, H, W, C0]
    return pl.TileType(shape=[1, 2, 1, 8, 8, c0], dtype=dtype, target_memory=pl.MemorySpace.Mat,
                       layout=pl.Layout.NDC1HWC0)


def _wgt2d_type(dtype=pl.DT_FP16, c0=C0):
    # FRACTAL_Z [C1*KH*KW, Cout/16, 16, C0] for 3x3 kernel, cout=16
    return pl.TileType(shape=[9, 1, 16, c0], dtype=dtype, target_memory=pl.MemorySpace.Mat,
                       layout=pl.Layout.FRACTAL_Z)


def _wgt3d_type(dtype=pl.DT_FP16, c0=C0):
    # FRACTAL_Z_3D [C1*KD*KH*KW, Cout/16, 16, C0] for 2x3x3 kernel, cout=16
    return pl.TileType(shape=[18, 1, 16, c0], dtype=dtype, target_memory=pl.MemorySpace.Mat,
                       layout=pl.Layout.FRACTAL_Z_3D)


def _parse(kernel, section=ir.SectionKind.Cube):
    return parse_target_program(kernel, section).program


# ---------------------------------------------------------------------------
# conv2d: NCHW rank-4 sources
# ---------------------------------------------------------------------------


def test_load_conv2d_fmap_parses():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            tile = pl.make_tile(_fmap2d_type(), addr=0x0)
            pl.load(tile, x, [0, 0, 0, 0])

    text = str(_parse(kernel))
    assert "block.load" in text


def test_load_conv2d_weight_parses():
    @pl.jit()
    def kernel(w: pl.Tensor[[16, 16, 3, 3], pl.DT_FP16]):
        with pl.section_cube():
            tile = pl.make_tile(_wgt2d_type(), addr=0x0)
            pl.load(tile, w, [0, 0, 0, 0])

    text = str(_parse(kernel))
    assert "block.load" in text


# ---------------------------------------------------------------------------
# conv3d: NCDHW rank-5 sources
# ---------------------------------------------------------------------------


def test_load_conv3d_fmap_parses():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 2, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            tile = pl.make_tile(_fmap3d_type(), addr=0x0)
            pl.load(tile, x, [0, 0, 0, 0, 0])

    text = str(_parse(kernel))
    assert "block.load" in text


def test_load_conv3d_weight_parses():
    @pl.jit()
    def kernel(w: pl.Tensor[[16, 16, 2, 3, 3], pl.DT_FP16]):
        with pl.section_cube():
            tile = pl.make_tile(_wgt3d_type(), addr=0x0)
            pl.load(tile, w, [0, 0, 0, 0, 0])

    text = str(_parse(kernel))
    assert "block.load" in text


# ---------------------------------------------------------------------------
# rank contract: the destination layout decides the source rank
# ---------------------------------------------------------------------------


def test_load_conv2d_rejects_rank5_source():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 2, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            tile = pl.make_tile(_fmap2d_type(), addr=0x0)
            pl.load(tile, x, [0, 0, 0, 0, 0])

    with pytest.raises(NotSupported, match="NC1HWC0 destination loads from an NCHW"):
        _parse(kernel)


def test_load_conv3d_rejects_rank4_source():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            tile = pl.make_tile(_fmap3d_type(), addr=0x0)
            pl.load(tile, x, [0, 0, 0, 0])

    with pytest.raises(NotSupported, match="NDC1HWC0 destination loads from an NCDHW"):
        _parse(kernel)


def test_load_conv_rejects_dtype_mismatch():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP32]):
        with pl.section_cube():
            tile = pl.make_tile(_fmap2d_type(), addr=0x0)
            pl.load(tile, x, [0, 0, 0, 0])

    with pytest.raises(InvalidType, match="dtype mismatch"):
        _parse(kernel)


def test_load_conv_rejects_order():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            tile = pl.make_tile(_fmap2d_type(), addr=0x0)
            pl.load(tile, x, [0, 0, 0, 0], order=[0, 1])

    with pytest.raises(NotSupported, match="order is not supported"):
        _parse(kernel)


@pytest.mark.parametrize(
    "dtype,c0",
    [(pl.DT_FP16, 16), (pl.DT_BF16, 16), (pl.DT_FP32, 8)],
    ids=["fp16", "bf16", "fp32"],
)
def test_load_conv_accepts_supported_dtypes(dtype, c0):
    @pl.jit()
    def kernel(
        x2: pl.Tensor[[1, c0, 8, 8], dtype],
        w2: pl.Tensor[[16, c0, 3, 3], dtype],
        x3: pl.Tensor[[1, c0, 2, 8, 8], dtype],
        w3: pl.Tensor[[16, c0, 2, 3, 3], dtype],
    ):
        with pl.section_cube():
            t_x2 = pl.make_tile(_fmap2d_type(dtype, c0), addr=0x0)
            t_w2 = pl.make_tile(_wgt2d_type(dtype, c0), addr=0x1000)
            t_x3 = pl.make_tile(_fmap3d_type(dtype, c0), addr=0x2000)
            t_w3 = pl.make_tile(_wgt3d_type(dtype, c0), addr=0x4000)
            pl.load(t_x2, x2, [0, 0, 0, 0])
            pl.load(t_w2, w2, [0, 0, 0, 0])
            pl.load(t_x3, x3, [0, 0, 0, 0, 0])
            pl.load(t_w3, w3, [0, 0, 0, 0, 0])

    calls = [
        stmt.value for stmt in _parse(kernel).get_function("kernel").body.stmts
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
        and stmt.value.name == "block.load"
    ]
    assert len(calls) == 4
    assert all(call.args[0].type.dtype == call.args[1].type.dtype == dtype for call in calls)


@pytest.mark.parametrize(
    "dtype,c0",
    [(pl.DT_INT8, 32), (pl.DT_INT32, 8)],
    ids=["int8", "int32"],
)
def test_load_conv_rejects_unsupported_dtype(dtype, c0):
    @pl.jit()
    def kernel(x: pl.Tensor[[1, c0, 8, 8], dtype]):
        with pl.section_cube():
            tile = pl.make_tile(_fmap2d_type(dtype, c0), addr=0x0)
            pl.load(tile, x, [0, 0, 0, 0])

    with pytest.raises(InvalidType, match=r"src tensor.*unsupported dtype"):
        _parse(kernel)


# ---------------------------------------------------------------------------
# pl.load_extent: load with an explicit per-axis transfer size
# ---------------------------------------------------------------------------


def test_load_extent_requires_extent():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            tile = pl.make_tile(_fmap2d_type(), addr=0x0)
            pl.load_extent(tile, x, [0, 0, 0, 0])

    with pytest.raises(InvalidArgument, match="extent"):
        _parse(kernel)


@pytest.mark.parametrize("extent", [[1, 16, 4], [1, 16, 4, 9], [1, 16, -1, 4]])
def test_load_extent_conv_rejects_invalid_extent(extent):
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            tile = pl.make_tile(_fmap2d_type(), addr=0x0)
            pl.load_extent(tile, x, [0, 0, 0, 0], extent=extent)

    with pytest.raises((InvalidShape, InvalidVal), match="extent"):
        _parse(kernel)


def test_load_extent_conv_rejects_window_past_tensor_end():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            tile = pl.make_tile(_fmap2d_type(), addr=0x0)
            pl.load_extent(tile, x, [0, 0, 2, 0], extent=[1, 16, 7, 8])

    with pytest.raises(InvalidVal, match=r"offsets\[2\] \+ extent\[2\]"):
        _parse(kernel)


@pytest.mark.parametrize("height", [8, pl.DYNAMIC])
def test_load_extent_conv_accepts_valid_window(height):
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, height, 8], pl.DT_FP16]):
        with pl.section_cube():
            tile = pl.make_tile(_fmap2d_type(), addr=0x0)
            pl.load_extent(tile, x, [0, 0, 2, 0], extent=[1, 16, 6, 8])

    _parse(kernel)


def test_load_extent_rejects_plain_tile():
    @pl.jit()
    def kernel(x: pl.Tensor[[70, 128], pl.DT_FP16]):
        tile = pl.make_tile(
            pl.TileType(shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec), addr=0x0
        )
        pl.load_extent(tile, x, [64, 0], extent=[6, 128])

    with pytest.raises(NotSupported, match="only a conv-layout destination"):
        _parse(kernel)


def test_load_extent_conv_rejects_fp32():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 8, 8, 8], pl.DT_FP32]):
        with pl.section_cube():
            tile = pl.make_tile(_fmap2d_type(pl.DT_FP32, 8), addr=0x0)
            pl.load_extent(tile, x, [0, 0, 0, 0], extent=[1, 8, 8, 8])

    with pytest.raises(InvalidType, match=r"load_extent: src tensor.*unsupported dtype"):
        _parse(kernel)


# one-shot fractal loads (NC1HW1HW0C0 / NDC1HW1HW0C0): the window is clamped
# to the source rows and the tile is zeroed before the load by default
# ---------------------------------------------------------------------------

# 61 rows: the window that starts at row 48 has 13 rows left
CLAMPED_ROWS = "(16 < (61 - 48) ? 16 : (61 - 48))"


def _fractal3d_type():
    # NDC1HW1HW0C0 [N, D, C1, HW/16, 16, C0]: 16 rows of a 61-wide plane = 976 positions
    return pl.TileType(shape=[1, 1, 1, 61, 16, C0], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                       layout=pl.Layout.NDC1HW1HW0C0)


def _fractal2d_type():
    # NC1HW1HW0C0 [N, C1, HW/16, 16, C0]: the same window for an NCHW source
    return pl.TileType(shape=[1, 1, 61, 16, C0], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                       layout=pl.Layout.NC1HW1HW0C0)


def _cube_source(kernel):
    from pypto_pro.runtime.jit import _assemble_cv_source
    from pypto_pro.runtime.platform import NpuArch

    cube, vector = capture_codegen_targets(kernel, NpuArch.DAV_3510, "")
    return _assemble_cv_source(cube, vector).content


def _fractal3d_default_kernel():
    @pl.jit()
    def kernel(dedy: pl.Tensor[[2, 127, 7, 61, 61], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            tile = pl.make_tile(_fractal3d_type(), addr=0x0)
            pl.load(tile, dedy, [0, 0, 0, 48, 0])

    return kernel


def test_load_fractal3d_zeroes_tile_before_load():
    # The dw fractal layouts are zeroed before the load: it does not write the
    # positions past the source window, and they must read as 0.
    src = _cube_source(_fractal3d_default_kernel())
    assert src.index("TFILLPAD(") < src.index("TLOAD(")


def test_load_fractal3d_window_clamped_to_source_rows():
    # The ISA load reads ShapeH * ShapeW positions: only the rows left in the
    # source are named, so nothing past the image row is read.
    src = _cube_source(_fractal3d_default_kernel())
    assert CLAMPED_ROWS in src


def test_load_fractal2d_takes_whole_rows_only():
    # The load writes rows * W positions into the tile's position slots: the row count is the floor of
    # slots / W (976 / 17 = 57). Rounding up would write 58 * 17 = 986 positions into 976 slots.
    @pl.jit()
    def kernel(dedy: pl.Tensor[[1, 32, 20, 17], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            tile = pl.make_tile(_fractal2d_type(), addr=0x0)
            pl.load(tile, dedy, [0, 0, 0, 0])

    src = _cube_source(kernel)
    assert "(57 < (20 - 0) ? 57 : (20 - 0))" in src
    assert "(58 < (20 - 0) ? 58 : (20 - 0))" not in src


def test_load_fractal2d_zeroes_tile_before_load():
    @pl.jit()
    def kernel(dedy: pl.Tensor[[2, 127, 61, 61], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            tile = pl.make_tile(_fractal2d_type(), addr=0x0)
            pl.load(tile, dedy, [0, 0, 48, 0])

    src = _cube_source(kernel)
    assert src.index("TFILLPAD(") < src.index("TLOAD(")
    assert CLAMPED_ROWS in src


def test_load_conv_fmap_is_not_zeroed():
    # The zero-fill is decided by the layout: the other conv layouts are untouched.
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 2, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            tile = pl.make_tile(_fmap3d_type(), addr=0x0)
            pl.load(tile, x, [0, 0, 0, 0, 0])

    assert "TFILLPAD(" not in _cube_source(kernel)


def test_load_fractal_rejects_fp32():
    # The one-shot fractal layouts feed the dw GEMM, whose operands are FP16 or BF16.
    @pl.jit()
    def kernel(dedy: pl.Tensor[[1, 32, 20, 17], pl.DT_FP32, pl.NCHW]):
        with pl.section_cube():
            tile = pl.make_tile(
                pl.TileType(shape=[1, 1, 61, 16, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat,
                            layout=pl.Layout.NC1HW1HW0C0),
                addr=0x0)
            pl.load(tile, dedy, [0, 0, 0, 0])

    with pytest.raises(InvalidType, match=r"NC1HW1HW0C0 / NDC1HW1HW0C0 layout: unsupported dtype [f]p32"):
        _parse(kernel)


def test_load_fractal_accepts_bf16():
    @pl.jit()
    def kernel(dedy: pl.Tensor[[1, 32, 20, 17], pl.DT_BF16, pl.NCHW]):
        with pl.section_cube():
            tile = pl.make_tile(
                pl.TileType(shape=[1, 1, 61, 16, 16], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat,
                            layout=pl.Layout.NC1HW1HW0C0),
                addr=0x0)
            pl.load(tile, dedy, [0, 0, 0, 0])

    _parse(kernel)
