#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License"). Please refer to the License for details.
# You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License for the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Conv-form pl.move: a 4-D packed conv weight tile folded into an L0B Right matrix.

The source must be a FRACTAL_Z / FRACTAL_Z_3D ConvTile in L1 (the fmap layouts
NC1HWC0 / NDC1HWC0 are expanded with pl.img2col instead). The path requires an
explicit offset [offset_k, offset_n] naming the window start inside the folded
matrix, and rejects the Acc→Vec/fixpipe fusion parameters. The lowering is a
format-converting TEXTRACT rather than a plain TMOV.
"""

from pypto_pro._errors import InvalidArgument, InvalidShape, InvalidType, NotSupported
import pypto_pro.language as pl
import pytest
from test_common import capture_codegen_targets

from pypto.pypto_impl import ir

C0 = 16


def _parse(kernel_def, section=ir.SectionKind.Cube):
    return kernel_def.to_kernel_def().parse_target_program(section)[0]


def _wgt2d_type():
    # FRACTAL_Z [C1*KH*KW, Cout/16, 16, C0] for cin=16, 3x3 kernel, cout=16
    return pl.TileType(shape=[9, 1, 16, C0], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                       layout=pl.Layout.FRACTAL_Z)


def _wgt3d_type():
    # FRACTAL_Z_3D [C1*KD*KH*KW, Cout/16, 16, C0] for cin=16, 2x3x3 kernel, cout=16
    return pl.TileType(shape=[18, 1, 16, C0], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                       layout=pl.Layout.FRACTAL_Z_3D)


def _fmap2d_type():
    # NC1HWC0 [N, C1, H, W, C0] — an fmap window, not a foldable weight
    return pl.TileType(shape=[1, 1, 8, 8, C0], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                       layout=pl.Layout.NC1HWC0)


def _fmap3d_type():
    # NDC1HWC0 [N, D, C1, H, W, C0] — a depth-slice window, not a foldable weight
    return pl.TileType(shape=[1, 1, 1, 8, 8, C0], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                       layout=pl.Layout.NDC1HWC0)


def _right_type(rows=144, cols=16):
    # The folded L0B Right matrix: [Cin1HkWk * C0, Cout1 * Cout0]
    return pl.TileType(shape=[rows, cols], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right,
                       layout=pl.Layout.ZN)


# ---------------------------------------------------------------------------
# conv2d / conv3d weight extraction parses
# ---------------------------------------------------------------------------


def test_move_conv2d_weight_parses():
    @pl.jit()
    def kernel(w: pl.Tensor[[16, 16, 3, 3], pl.DT_FP16]):
        with pl.section_cube():
            src = pl.make_tile(_wgt2d_type(), addr=0x0)
            dst = pl.make_tile(_right_type(144, 16), addr=0x0)
            pl.load(src, w, [0, 0, 0, 0])
            pl.move(dst, src, [0, 0])

    text = str(_parse(kernel))
    assert "block.move" in text


def test_move_conv3d_weight_parses():
    @pl.jit()
    def kernel(w: pl.Tensor[[16, 16, 2, 3, 3], pl.DT_FP16]):
        with pl.section_cube():
            src = pl.make_tile(_wgt3d_type(), addr=0x0)
            dst = pl.make_tile(_right_type(288, 16), addr=0x0)
            pl.load(src, w, [0, 0, 0, 0, 0])
            pl.move(dst, src, [0, 0])

    text = str(_parse(kernel))
    assert "block.move" in text


# ---------------------------------------------------------------------------
# source layout contract: only the packed weight layouts fold
# ---------------------------------------------------------------------------


def test_move_rejects_nc1hwc0_source():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            src = pl.make_tile(_fmap2d_type(), addr=0x0)
            dst = pl.make_tile(_right_type(), addr=0x0)
            pl.load(src, x, [0, 0, 0, 0])
            pl.move(dst, src, [0, 0])

    with pytest.raises(NotSupported, match=r"folds into an [L]0A Left matrix only with transpose=True"):
        _parse(kernel)


def test_move_rejects_ndc1hwc0_source():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 1, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            src = pl.make_tile(_fmap3d_type(), addr=0x0)
            dst = pl.make_tile(_right_type(), addr=0x0)
            pl.load(src, x, [0, 0, 0, 0, 0])
            pl.move(dst, src, [0, 0])

    with pytest.raises(NotSupported, match=r"folds into an [L]0A Left matrix only with transpose=True"):
        _parse(kernel)


# ---------------------------------------------------------------------------
# offset contract: the window start is mandatory
# ---------------------------------------------------------------------------


def test_move_conv_weight_requires_offset():
    @pl.jit()
    def kernel(w: pl.Tensor[[16, 16, 3, 3], pl.DT_FP16]):
        with pl.section_cube():
            src = pl.make_tile(_wgt2d_type(), addr=0x0)
            dst = pl.make_tile(_right_type(144, 16), addr=0x0)
            pl.load(src, w, [0, 0, 0, 0])
            pl.move(dst, src)

    with pytest.raises(InvalidArgument, match="explicit offset"):
        _parse(kernel)


# ---------------------------------------------------------------------------
# fusion parameters are rejected on the conv path
# ---------------------------------------------------------------------------


def test_move_conv_weight_rejects_scale():
    @pl.jit()
    def kernel(w: pl.Tensor[[16, 16, 3, 3], pl.DT_FP16]):
        with pl.section_cube():
            src = pl.make_tile(_wgt2d_type(), addr=0x0)
            dst = pl.make_tile(_right_type(144, 16), addr=0x0)
            pl.load(src, w, [0, 0, 0, 0])
            pl.move(dst, src, [0, 0], scale=0.5)

    with pytest.raises(NotSupported, match="scale are not supported"):
        _parse(kernel)


def test_move_conv_weight_rejects_relu_pre_mode():
    relu = pl.ReluPreMode.NormalRelu

    @pl.jit()
    def kernel(w: pl.Tensor[[16, 16, 3, 3], pl.DT_FP16]):
        with pl.section_cube():
            src = pl.make_tile(_wgt2d_type(), addr=0x0)
            dst = pl.make_tile(_right_type(144, 16), addr=0x0)
            pl.load(src, w, [0, 0, 0, 0])
            pl.move(dst, src, [0, 0], relu_pre_mode=relu)

    with pytest.raises(NotSupported, match="relu_pre_mode"):
        _parse(kernel)


def test_move_conv_weight_rejects_phase():
    @pl.jit()
    def kernel(w: pl.Tensor[[16, 16, 3, 3], pl.DT_FP16]):
        with pl.section_cube():
            src = pl.make_tile(_wgt2d_type(), addr=0x0)
            dst = pl.make_tile(_right_type(144, 16), addr=0x0)
            pl.load(src, w, [0, 0, 0, 0])
            pl.move(dst, src, [0, 0], phase=pl.STPhase.Final)

    with pytest.raises(NotSupported, match="phase"):
        _parse(kernel)


# ---------------------------------------------------------------------------
# codegen: the conv path lowers to a format-converting TEXTRACT
# ---------------------------------------------------------------------------


def test_move_conv_weight_lowers_to_textract():
    from pypto_pro.runtime.jit import _assemble_cv_source
    from pypto_pro.runtime.platform import NpuArch

    @pl.jit()
    def kernel(w: pl.Tensor[[16, 16, 3, 3], pl.DT_FP16]):
        with pl.section_cube():
            src = pl.make_tile(_wgt2d_type(), addr=0x0)
            dst = pl.make_tile(_right_type(144, 16), addr=0x0)
            pl.load(src, w, [0, 0, 0, 0])
            pl.move(dst, src, [0, 0])

    cube, vector = capture_codegen_targets(kernel.to_kernel_def(), NpuArch.DAV_3510, "")
    src = _assemble_cv_source(cube, vector).content
    assert "TEXTRACT<" in src
    assert ".SetTranspose(false);" in src
    assert ".SetTranspose(true);" not in src


def test_move_conv3d_weight_lowers_to_textract():
    from pypto_pro.runtime.jit import _assemble_cv_source
    from pypto_pro.runtime.platform import NpuArch

    @pl.jit()
    def kernel(w: pl.Tensor[[16, 16, 2, 3, 3], pl.DT_FP16]):
        with pl.section_cube():
            src = pl.make_tile(_wgt3d_type(), addr=0x0)
            dst = pl.make_tile(_right_type(288, 16), addr=0x0)
            pl.load(src, w, [0, 0, 0, 0, 0])
            pl.move(dst, src, [0, 0])

    cube, vector = capture_codegen_targets(kernel.to_kernel_def(), NpuArch.DAV_3510, "")
    src = _assemble_cv_source(cube, vector).content
    assert "TEXTRACT<" in src


# ---------------------------------------------------------------------------
# transpose: small-fractal transpose on the L1 -> L0 conv move
# ---------------------------------------------------------------------------


def test_move_conv_weight_transposed_sets_transpose():
    from pypto_pro.runtime.jit import _assemble_cv_source
    from pypto_pro.runtime.platform import NpuArch

    @pl.jit()
    def kernel(w: pl.Tensor[[16, 16, 3, 3], pl.DT_FP16]):
        with pl.section_cube():
            src = pl.make_tile(_wgt2d_type(), addr=0x0)
            dst = pl.make_tile(_right_type(144, 16), addr=0x0)
            pl.load(src, w, [0, 0, 0, 0])
            pl.move(dst, src, [0, 0], transpose=True)

    cube, vector = capture_codegen_targets(kernel.to_kernel_def(), NpuArch.DAV_3510, "")
    src = _assemble_cv_source(cube, vector).content
    assert src.index(".SetTranspose(true);") < src.index("TEXTRACT<")


def test_move_rejects_transposed_on_non_conv_source():
    @pl.jit()
    def kernel(w: pl.Tensor[[128, 32], pl.DT_FP16]):
        with pl.section_cube():
            src = pl.make_tile(pl.TileType(shape=[128, 32], dtype=pl.DT_FP16,
                                           target_memory=pl.MemorySpace.Mat, layout=pl.NZ), addr=0x0)
            dst = pl.make_tile(pl.TileType(shape=[128, 32], dtype=pl.DT_FP16,
                                           target_memory=pl.MemorySpace.Right, layout=pl.ZN), addr=0x0)
            pl.load(src, w, [0, 0])
            pl.move(dst, src, transpose=True)

    with pytest.raises(NotSupported, match="transpose is only supported for a conv-layout"):
        _parse(kernel)


def test_move_rejects_non_bool_transpose():
    @pl.jit()
    def kernel(w: pl.Tensor[[16, 16, 3, 3], pl.DT_FP16]):
        with pl.section_cube():
            src = pl.make_tile(_wgt2d_type(), addr=0x0)
            dst = pl.make_tile(_right_type(144, 16), addr=0x0)
            pl.load(src, w, [0, 0, 0, 0])
            pl.move(dst, src, [0, 0], transpose=1)

    with pytest.raises(InvalidType, match="transpose"):
        _parse(kernel)


# ---------------------------------------------------------------------------
# de/dy windows: the dw A-matrix fold into L0A (transpose=True)
# ---------------------------------------------------------------------------


def _dy_2d_type():
    # NC1HWC0 [1, Cout1, Ho, Wo, C0]: one 2-D de/dy window, Ho*Wo = 64
    return pl.TileType(shape=[1, 1, 4, 16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                       layout=pl.NC1HWC0)


def _dy_3d_type():
    # NDC1HWC0 [1, 1, Cout1, Ho, Wo, C0]: one D plane of a 3-D de/dy window
    return pl.TileType(shape=[1, 1, 1, 4, 16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                       layout=pl.NDC1HWC0)


def _dy_fractal_type():
    # NDC1HW1HW0C0 [1, 1, Cout1, HoWo/16, 16, C0]: the same window loaded in one shot
    return pl.TileType(shape=[1, 1, 1, 4, 16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat,
                       layout=pl.NDC1HW1HW0C0)


def _dy_a_type():
    # The dw A-matrix [Cout, HoWo] in L0A
    return pl.TileType(shape=[16, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)


def _dy_move_2d():
    @pl.jit()
    def kernel(dedy: pl.Tensor[[1, 16, 4, 16], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            src = pl.make_tile(_dy_2d_type(), addr=0x0)
            dst = pl.make_tile(_dy_a_type(), addr=0x0)
            pl.load(src, dedy, [0, 0, 0, 0])
            pl.move(dst, src, [0, 0], transpose=True)

    return kernel


def _dy_move_3d():
    @pl.jit()
    def kernel(dedy: pl.Tensor[[1, 16, 1, 4, 16], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            src = pl.make_tile(_dy_3d_type(), addr=0x0)
            dst = pl.make_tile(_dy_a_type(), addr=0x0)
            pl.load(src, dedy, [0, 0, 0, 0, 0])
            pl.move(dst, src, [0, 0], transpose=True)

    return kernel


def _dy_move_fractal():
    @pl.jit()
    def kernel(dedy: pl.Tensor[[1, 16, 1, 4, 16], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            src = pl.make_tile(_dy_fractal_type(), addr=0x0)
            dst = pl.make_tile(_dy_a_type(), addr=0x0)
            pl.load(src, dedy, [0, 0, 0, 0, 0])
            pl.move(dst, src, [0, 0], transpose=True)

    return kernel


def _cube_source(kernel):
    from pypto_pro.runtime.jit import _assemble_cv_source
    from pypto_pro.runtime.platform import NpuArch

    cube, vector = capture_codegen_targets(kernel.to_kernel_def(), NpuArch.DAV_3510, "")
    return _assemble_cv_source(cube, vector).content


def test_move_dedy_2d_window_transpose_lowers_to_textract():
    # An NC1HWC0 de/dy window is the feature-map source TEXTRACT accepts for a Left destination.
    src = _cube_source(_dy_move_2d())
    assert src.index(".SetTranspose(true);") < src.index("TEXTRACT<")
    assert "TileType::Left, half, 16, 64" in src


def test_move_dedy_3d_window_transpose_uses_an_nc1hwc0_view():
    src = _cube_source(_dy_move_3d())
    assert "pto::Layout::NC1HWC0" in src
    assert "pto::ConvTileShape<1, 1, 4, 16, 16>" in src
    assert src.index(".SetTranspose(true);") < src.index("TEXTRACT<")


def test_move_dedy_fractal_window_transpose_uses_an_nc1hwc0_view():
    src = _cube_source(_dy_move_fractal())
    assert "pto::Layout::NC1HWC0" in src
    assert "pto::ConvTileShape<1, 1, 4, 16, 16>" in src
    assert src.index(".SetTranspose(true);") < src.index("TEXTRACT<")


def test_move_dedy_window_requires_transpose():
    @pl.jit()
    def kernel():
        with pl.section_cube():
            src = pl.make_tile(_dy_2d_type(), addr=0x0)
            dst = pl.make_tile(_dy_a_type(), addr=0x0)
            pl.move(dst, src, [0, 0])

    with pytest.raises(NotSupported, match="only with transpose=True"):
        _parse(kernel)


def test_move_dedy_window_rejects_several_batches_or_planes():
    @pl.jit()
    def kernel_batches():
        with pl.section_cube():
            src = pl.make_tile(pl.TileType(shape=[2, 1, 4, 16, 16], dtype=pl.DT_FP16,
                                           target_memory=pl.MemorySpace.Mat, layout=pl.NC1HWC0), addr=0x0)
            dst = pl.make_tile(_dy_a_type(), addr=0x0)
            pl.move(dst, src, [0, 0], transpose=True)

    @pl.jit()
    def kernel_planes():
        with pl.section_cube():
            src = pl.make_tile(pl.TileType(shape=[1, 2, 1, 4, 16, 16], dtype=pl.DT_FP16,
                                           target_memory=pl.MemorySpace.Mat, layout=pl.NDC1HWC0), addr=0x0)
            dst = pl.make_tile(_dy_a_type(), addr=0x0)
            pl.move(dst, src, [0, 0], transpose=True)

    for kernel in (kernel_batches, kernel_planes):
        with pytest.raises(InvalidShape, match="one batch and one D plane"):
            _parse(kernel)


def test_move_dedy_window_requires_left_destination():
    @pl.jit()
    def kernel(dedy: pl.Tensor[[1, 16, 4, 16], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            src = pl.make_tile(_dy_2d_type(), addr=0x0)
            dst = pl.make_tile(_right_type(64, 16), addr=0x0)
            pl.load(src, dedy, [0, 0, 0, 0])
            pl.move(dst, src, [0, 0], transpose=True)

    with pytest.raises(NotSupported, match=r"folds into a [L]eft \(L0A\) Tile, got destination memory Right"):
        _parse(kernel)


def test_move_dedy_window_rejects_dtype_mismatch():
    @pl.jit()
    def kernel(dedy: pl.Tensor[[1, 16, 4, 16], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            src = pl.make_tile(_dy_2d_type(), addr=0x0)
            dst = pl.make_tile(
                pl.TileType(shape=[16, 64], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
                addr=0x0)
            pl.load(src, dedy, [0, 0, 0, 0])
            pl.move(dst, src, [0, 0], transpose=True)

    with pytest.raises(
        InvalidType,
        match=r"de/dy window destination: dtype mismatch at index 0: expected fp16, got [b]float16",
    ):
        _parse(kernel)


def test_move_dedy_window_rejects_fp32():
    # The dw GEMM takes FP16 or BF16 operands only.
    @pl.jit()
    def kernel(dedy: pl.Tensor[[1, 16, 4, 16], pl.DT_FP32, pl.NCHW]):
        with pl.section_cube():
            src = pl.make_tile(
                pl.TileType(shape=[1, 1, 4, 16, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat,
                            layout=pl.NC1HWC0),
                addr=0x0)
            dst = pl.make_tile(
                pl.TileType(shape=[16, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
                addr=0x0)
            pl.load(src, dedy, [0, 0, 0, 0])
            pl.move(dst, src, [0, 0], transpose=True)

    with pytest.raises(InvalidType, match=r"de/dy window source: unsupported dtype [f]p32"):
        _parse(kernel)
