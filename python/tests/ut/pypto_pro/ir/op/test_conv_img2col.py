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

"""Conv-form pl.img2col: one L1 feature-map window expanded into the L0A matrix.

The source is a single conv-layout window (NC1HWC0 [1, C1, H, W, C0] for 2-D,
NDC1HWC0 [1, 1, C1, H, W, C0] for 3-D — the D loop is caller-side). The channel
depth is derived from the src tile (C1 * C0), not configured in Img2ColConfig.

The ``test_dw_img2col_*`` tests cover the dw variant: the same expansion written to
a Right (L0B) tile with the ZN fractal, the B matrix of dw.
"""

from pypto_pro._errors import InvalidArgument, InvalidFormat, InvalidShape, InvalidType, InvalidVal, NotSupported
from pypto_pro.ir.op.memory_ops import _ir_img2col
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from test_common import capture_codegen_targets

from pypto.pypto_impl import NpuArch, ir
from pypto.pypto_impl.codegen import CCECodegen

C0 = 16  # 32B / 2B for DT_FP16


def _parse(kernel, section=ir.SectionKind.Cube):
    return parse_target_program(kernel, section).program


def _l1_2d_type(dtype=pl.DT_FP16, c0=C0):
    return pl.TileType(shape=[1, 1, 8, 8, c0], dtype=dtype,
                       target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0)


def _l1_3d_type(dtype=pl.DT_FP16, c0=C0):
    # One 3-D depth slice: NDC1HWC0 [1, 1, C1, H, W, C0] (D=1, caller loops D)
    return pl.TileType(shape=[1, 1, 1, 8, 8, c0], dtype=dtype,
                       target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NDC1HWC0)


def _l0a_type(m=64, k=144, dtype=pl.DT_FP16):
    return pl.TileType(shape=[m, k], dtype=dtype,
                       target_memory=pl.MemorySpace.Left, layout=pl.NZ)


def _cfg_2d(kernel_size=3):
    return pl.Img2ColConfig(kernel=[kernel_size, kernel_size], stride=[1, 1], dilation=[1, 1],
                            padding=[1, 1, 1, 1])


def _cfg_3d(kernel_size=3):
    return pl.Img2ColConfig(kernel=[kernel_size, kernel_size], stride=[1, 1], dilation=[1, 1],
                            padding=[1, 1, 1, 1])

def _x_type():
    # The x valid window: NC1HWC0 [1, C1, Hin, Win, C0], cin=16 -> C1=1
    return pl.TileType(shape=[1, 1, 4, 15, C0], dtype=pl.DT_FP16,
                       target_memory=pl.MemorySpace.Mat, layout=pl.NC1HWC0)


def _b_l0_type():
    # The dw B-matrix: Right (L0B) [HoWo, CinHkWk] with the ZN fractal
    return pl.TileType(shape=[80, 64], dtype=pl.DT_FP16,
                       target_memory=pl.MemorySpace.Right, layout=pl.ZN)


def _a_l0_type():
    # The forward A-matrix: Left (L0A) [HoWo, CinHkWk] with the NZ fractal
    return pl.TileType(shape=[80, 64], dtype=pl.DT_FP16,
                       target_memory=pl.MemorySpace.Left, layout=pl.NZ)


def _cfg():
    # Demo geometry: Kh=Kw=2, stride=1, dilation=1, padding=1 -> Ho=5, Wo=16,
    # K = Cin1*Kh*Kw*C0 = 64
    return pl.Img2ColConfig(kernel=[2, 2], stride=[1, 1], dilation=[1, 1],
                            padding=[1, 1, 1, 1])


def _dw_img2col_kernel():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 4, 15], pl.DT_FP16]):
        with pl.section_cube():
            window = pl.make_tile(_x_type(), addr=0x0)
            dst = pl.make_tile(_b_l0_type(), addr=0x0)
            pl.load(window, x, [0, 0, 0, 0])
            pl.img2col(dst, window, config=_cfg(), pos_m=0, pos_k=0)

    return kernel


def _forward_img2col_kernel():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 4, 15], pl.DT_FP16]):
        with pl.section_cube():
            window = pl.make_tile(_x_type(), addr=0x0)
            dst = pl.make_tile(_a_l0_type(), addr=0x0)
            pl.load(window, x, [0, 0, 0, 0])
            pl.img2col(dst, window, config=_cfg(), pos_m=0, pos_k=0)

    return kernel



# ---------------------------------------------------------------------------
# conv2d: NC1HWC0 window
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype,c0", [(pl.DT_FP16, 16), (pl.DT_BF16, 16), (pl.DT_FP32, 8)],
                         ids=["fp16", "bf16", "fp32"])
def test_img2col_conv2d_parses(dtype, c0):
    @pl.jit()
    def kernel(x: pl.Tensor[[1, c0, 8, 8], dtype]):
        with pl.section_cube():
            window = pl.make_tile(_l1_2d_type(dtype, c0), addr=0x0)
            a = pl.make_tile(_l0a_type(64, 9 * c0, dtype), addr=0x0)
            pl.load(window, x, [0, 0, 0, 0])
            pl.img2col(a, window, config=_cfg_2d(), pos_m=0, pos_k=0)

    call = _find_img2col(_parse(kernel))
    assert call.args[0].type.dtype == call.args[1].type.dtype == dtype
    assert call.kwargs["kernel_h"] == call.kwargs["kernel_w"] == 3
    assert call.kwargs["channel_size"] == c0


def test_img2col_conv2d_kernel_geometry_parses():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            window = pl.make_tile(_l1_2d_type(), addr=0x0)
            # 5x5 kernel: Ho=Wo=6, K=1*5*5*16=400 -> dst [align16(36)=48, 400]
            a = pl.make_tile(_l0a_type(48, 400), addr=0x0)
            pl.load(window, x, [0, 0, 0, 0])
            pl.img2col(a, window, config=_cfg_2d(5), pos_m=0, pos_k=0)

    text = str(_parse(kernel))
    assert "block.img2col" in text
    assert "kernel_h=5" in text and "kernel_w=5" in text


# ---------------------------------------------------------------------------
# conv3d: NDC1HWC0 depth slice (D loop is caller-side)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype,c0", [(pl.DT_FP16, 16), (pl.DT_BF16, 16), (pl.DT_FP32, 8)],
                         ids=["fp16", "bf16", "fp32"])
def test_img2col_conv3d_parses(dtype, c0):
    @pl.jit()
    def kernel(x: pl.Tensor[[1, c0, 2, 8, 8], dtype]):
        with pl.section_cube():
            window = pl.make_tile(_l1_3d_type(dtype, c0), addr=0x0)
            a = pl.make_tile(_l0a_type(64, 9 * c0, dtype), addr=0x0)
            pl.load(window, x, [0, 0, 0, 0, 0])
            pl.img2col(a, window, config=_cfg_3d(), pos_m=0, pos_k=0)

    call = _find_img2col(_parse(kernel))
    assert call.args[0].type.dtype == call.args[1].type.dtype == dtype
    assert call.kwargs["kernel_h"] == call.kwargs["kernel_w"] == 3
    assert call.kwargs["channel_size"] == c0


def _find_img2col(program):
    return next(stmt.value for stmt in program.get_function("kernel").body.stmts
                if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
                and stmt.value.name == "block.img2col")


# ---------------------------------------------------------------------------
# window contract: exactly one feature-map window per call
# ---------------------------------------------------------------------------


def test_img2col_rejects_multi_batch_window():
    # NC1HWC0 with N=2 is not a single window.
    @pl.jit()
    def kernel(x: pl.Tensor[[2, 16, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            window = pl.make_tile(
                pl.TileType(shape=[2, 1, 8, 8, C0], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0),
                addr=0x0,
            )
            a = pl.make_tile(_l0a_type(128, 144), addr=0x0)
            pl.load(window, x, [0, 0, 0, 0])
            pl.img2col(a, window, config=_cfg_2d(), pos_m=0, pos_k=0)

    with pytest.raises(InvalidShape, match=r"N=1"):
        _parse(kernel)


def test_img2col_rejects_multi_depth_window():
    # NDC1HWC0 with D=2 is not a single depth slice.
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 2, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            window = pl.make_tile(
                pl.TileType(shape=[1, 2, 1, 8, 8, C0], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NDC1HWC0),
                addr=0x0,
            )
            a = pl.make_tile(_l0a_type(128, 144), addr=0x0)
            pl.load(window, x, [0, 0, 0, 0, 0])
            pl.img2col(a, window, config=_cfg_3d(), pos_m=0, pos_k=0)

    with pytest.raises(InvalidShape, match=r"D=1"):
        _parse(kernel)


# ---------------------------------------------------------------------------
# source tile validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype,c0", [(pl.DT_FP16, 8), (pl.DT_FP32, 16)], ids=["fp16", "fp32"])
def test_img2col_rejects_wrong_c0(dtype, c0):
    span = ir.Span.unknown()
    zero = ir.ConstInt(0, ir.DataType.INT64, span)
    src_hw = ir.HardwareInfo()
    src_hw.conv_layout = int(ir.Layout.NC1HWC0)
    src_type = ir.TileType([1, 1, 8, 8, c0], dtype,
                           memref=ir.MemRef(ir.MemorySpace.Mat, zero, 4096), hardware_info=src_hw)
    dst_type = ir.TileType([64, 9 * c0], dtype, memref=ir.MemRef(ir.MemorySpace.Left, zero, 4096))
    dst = ir.Var("dst", dst_type, span)
    src = ir.Var("src", src_type, span)

    with pytest.raises(InvalidShape, match="must equal 32B / element size"):
        _ir_img2col(dst, src, config=_cfg_2d(), pos_m=zero, pos_k=zero, span=span)


@pytest.mark.parametrize("dtype,c0", [(pl.DT_FP16, 8), (pl.DT_FP32, 16)], ids=["fp16", "fp32"])
def test_conv_tile_type_rejects_wrong_c0(dtype, c0):
    with pytest.raises(InvalidShape, match=r"requires its last dimension \(C0\)"):
        _l1_2d_type(dtype, c0)


def test_img2col_rejects_non_l1_source():
    # ConvTile 只能声明在 L1；Acc 上的 NC1HWC0 TileType 在构造时即被拒绝。
    with pytest.raises(InvalidVal, match="must live in L1"):
        pl.TileType(shape=[1, 1, 8, 8, C0], dtype=pl.DT_FP16,
                    target_memory=pl.MemorySpace.Acc, layout=pl.Layout.NC1HWC0)


def test_img2col_rejects_non_conv_source():
    # A plain 2-D L1 tile is not a feature-map window.
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            window = pl.make_tile(_l1_2d_type(), addr=0x0)
            plain = pl.make_tile(
                pl.TileType(shape=[64, 64], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Mat, layout=pl.Layout.ND),
                addr=0x10000,
            )
            a = pl.make_tile(_l0a_type(), addr=0x0)
            pl.load(window, x, [0, 0, 0, 0])
            pl.img2col(a, plain, config=_cfg_2d(), pos_m=0, pos_k=0)

    with pytest.raises(InvalidFormat, match="must be a conv-layout tile"):
        _parse(kernel)


@pytest.mark.parametrize(
    "src_dtype,dst_dtype,c0,message",
    [(pl.DT_INT8, pl.DT_INT8, 32, "unsupported dtype"),
     (pl.DT_FP32, pl.DT_FP16, 8, "dtype mismatch"),
     (pl.DT_FP16, pl.DT_FP32, 16, "dtype mismatch")],
    ids=["int8", "fp32-source-only", "fp32-destination-only"],
)
def test_img2col_rejects_bad_dtype(src_dtype, dst_dtype, c0, message):
    dst_cols = max(144, 9 * c0)

    @pl.jit()
    def kernel():
        with pl.section_cube():
            window = pl.make_tile(_l1_2d_type(src_dtype, c0), addr=0x0)
            a = pl.make_tile(_l0a_type(64, dst_cols, dst_dtype), addr=0x0)
            pl.img2col(a, window, config=_cfg_2d(), pos_m=0, pos_k=0)

    with pytest.raises(InvalidType, match=message):
        _parse(kernel)


def _native_img2col_operands(src_dtype, dst_dtype, c0):
    span = ir.Span.unknown()
    src_hw = ir.HardwareInfo()
    src_hw.conv_layout = int(ir.Layout.NC1HWC0)
    src_type = ir.TileType([1, 1, 8, 8, c0], src_dtype, hardware_info=src_hw)
    dst_type = ir.TileType([64, 9 * c0], dst_dtype)
    offsets_and_padding = [ir.ConstInt(value, ir.DataType.INT64, span) for value in (0, 0, 1, 1, 1, 1)]
    args = [ir.Var("dst", dst_type, span), ir.Var("src", src_type, span), *offsets_and_padding]
    geometry = {"kernel_h": 3, "kernel_w": 3, "stride_h": 1, "stride_w": 1,
                "dilation_h": 1, "dilation_w": 1, "pad_value": 0,
                "fmap_h": 8, "fmap_w": 8, "channel_size": c0}
    return args, geometry, span


def _generate_native_img2col(args, geometry, span, arch):
    call = ir.create_op_call("block.img2col", args, geometry, span)
    body = ir.SeqStmts([ir.AssignStmt([], call, span)], span)
    function = ir.Function("kernel", [], [], body, span)
    program = ir.Program([function], "img2col_probe", span, ir.IRDebugInfo())
    return CCECodegen(ir.SectionKind.Cube).generate_single(program, arch)


def test_img2col_native_l0b_rejects_fp32():
    # Behind the frontend check: an IR call built by hand names an FP32 destination in L0B.
    args, geometry, span = _native_img2col_operands(ir.DataType.FP32, ir.DataType.FP32, 8)
    zero = ir.ConstInt(0, ir.DataType.INT64, span)
    dst_type = ir.TileType([64, 72], ir.DataType.FP32, memref=ir.MemRef(ir.MemorySpace.Right, zero, 4096))
    args[0] = ir.Var("dst", dst_type, span)

    with pytest.raises(RuntimeError, match=r"Right \(L0B\) destination takes FP16 or BF16 only, got dtype [f]p32"):
        _generate_native_img2col(args, geometry, span, NpuArch.DAV_3510)


@pytest.mark.parametrize("src_dtype,dst_dtype,c0,message", [
    (ir.DataType.INT8, ir.DataType.INT8, 32, "unsupported dtype"),
    (ir.DataType.FP32, ir.DataType.FP16, 8, "source and destination dtypes must match"),
    (ir.DataType.FP32, ir.DataType.FP32, 16, "source C0 must be 8"),
], ids=["unsupported-dtype", "dtype-mismatch", "wrong-c0"])
def test_img2col_native_create_rejects_invalid_operands(src_dtype, dst_dtype, c0, message):
    args, geometry, span = _native_img2col_operands(src_dtype, dst_dtype, c0)
    with pytest.raises(RuntimeError, match=message):
        ir.create_op_call("block.img2col", args, geometry, span)


def test_img2col_native_create_rejects_non_const_c0():
    span = ir.Span.unknown()
    src_hw = ir.HardwareInfo()
    src_hw.conv_layout = int(ir.Layout.NC1HWC0)
    sym_c0 = ir.Var("c0", ir.ScalarType(ir.DataType.INT64), span)
    src_shape = [ir.ConstInt(v, ir.DataType.INT64, span) for v in (1, 1, 8, 8)] + [sym_c0]
    src_type = ir.TileType(src_shape, ir.DataType.FP32, hardware_info=src_hw)
    dst_type = ir.TileType([64, 72], ir.DataType.FP32)
    offsets_and_padding = [ir.ConstInt(value, ir.DataType.INT64, span) for value in (0, 0, 1, 1, 1, 1)]
    args = [ir.Var("dst", dst_type, span), ir.Var("src", src_type, span), *offsets_and_padding]
    geometry = {"kernel_h": 3, "kernel_w": 3, "stride_h": 1, "stride_w": 1,
                "dilation_h": 1, "dilation_w": 1, "pad_value": 0,
                "fmap_h": 8, "fmap_w": 8, "channel_size": 8}
    with pytest.raises(RuntimeError, match="source C0 must be a constant integer"):
        ir.create_op_call("block.img2col", args, geometry, span)


@pytest.mark.parametrize("dtype", [ir.DataType.FP16, ir.DataType.BF16], ids=["fp16", "bf16"])
def test_img2col_codegen_supports_9201(dtype):
    args, geometry, span = _native_img2col_operands(dtype, dtype, 16)
    zero = ir.ConstInt(0, ir.DataType.INT64, span)
    dst_type = ir.TileType([64, 9 * 16], dtype, memref=ir.MemRef(ir.MemorySpace.Right, zero, 4096))
    args[0] = ir.Var("dst", dst_type, span)

    code = _generate_native_img2col(args, geometry, span, NpuArch.DAV_9201)
    assert code == _generate_native_img2col(args, geometry, span, NpuArch.DAV_3510)


# ---------------------------------------------------------------------------
# config validation
# ---------------------------------------------------------------------------


def test_img2col_config_rejects_out_of_range_kernel():
    with pytest.raises(InvalidVal, match="kernel"):
        pl.Img2ColConfig(kernel=[256, 256], stride=[1, 1], dilation=[1, 1],
                         padding=[1, 1, 1, 1])


def test_img2col_config_rejects_out_of_range_stride():
    with pytest.raises(InvalidVal, match="stride"):
        pl.Img2ColConfig(kernel=[3, 3], stride=[64, 1], dilation=[1, 1],
                         padding=[1, 1, 1, 1])


def test_img2col_config_rejects_out_of_range_padding():
    with pytest.raises(InvalidVal, match="padding"):
        pl.Img2ColConfig(kernel=[3, 3], stride=[1, 1], dilation=[1, 1],
                         padding=[256, 1, 1, 1])


def test_img2col_config_rejects_wrong_padding_length():
    with pytest.raises(InvalidArgument, match="exactly 4 elements"):
        pl.Img2ColConfig(kernel=[3, 3], stride=[1, 1], dilation=[1, 1],
                         padding=[1, 1, 1])


def test_img2col_config_rejects_non_integer_padding():
    with pytest.raises(InvalidType):
        pl.Img2ColConfig(kernel=[3, 3], stride=[1, 1], dilation=[1, 1],
                         padding=[1.5, 1, 1, 1])


# ---------------------------------------------------------------------------
# runtime padding
# ---------------------------------------------------------------------------


def test_img2col_runtime_padding_parses():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            window = pl.make_tile(_l1_2d_type(), addr=0x0)
            a = pl.make_tile(_l0a_type(), addr=0x0)
            pl.load(window, x, [0, 0, 0, 0])
            for pad in pl.range(0, 2, 1):
                # Runtime scalars are legal padding entries alongside constants.
                cfg = pl.Img2ColConfig(
                    kernel=[3, 3], stride=[1, 1], dilation=[1, 1],
                    padding=[pad, pad, 1, 1],
                )
                pl.img2col(a, window, config=cfg, pos_m=0, pos_k=0)

    text = str(_parse(kernel))
    assert "block.img2col" in text
    # Geometry attrs stay; padding no longer rides as compile-time kwargs.
    assert "kernel_h=3" in text and "kernel_w=3" in text
    assert "pad_top=" not in text


def test_img2col_runtime_padding_must_be_integer_scalar():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16]):
        with pl.section_cube():
            window = pl.make_tile(_l1_2d_type(), addr=0x0)
            a = pl.make_tile(_l0a_type(), addr=0x0)
            pl.load(window, x, [0, 0, 0, 0])
            # A tile is not an integer scalar, runtime or otherwise.
            cfg = pl.Img2ColConfig(
                kernel=[3, 3], stride=[1, 1], dilation=[1, 1],
                padding=[window, window, 1, 1],
            )
            pl.img2col(a, window, config=cfg, pos_m=0, pos_k=0)

    with pytest.raises(InvalidType, match="padding"):
        _parse(kernel)


def test_img2col_config_rejects_wrong_length():
    with pytest.raises(InvalidArgument, match="exactly 2 elements"):
        pl.Img2ColConfig(kernel=[3], stride=[1, 1], dilation=[1, 1],
                         padding=[1, 1, 1, 1])



# ---------------------------------------------------------------------------
# dw img2col parses; the forward Left path is unchanged
# ---------------------------------------------------------------------------


def test_dw_img2col_right_dst_parses():
    text = str(_parse(_dw_img2col_kernel()))
    assert "block.img2col" in text
    assert "kernel_h=2" in text and "kernel_w=2" in text
    assert "channel_size=16" in text


def test_forward_img2col_left_dst_still_parses():
    # Forward contract regression: Left (L0A) + NZ keeps working
    text = str(_parse(_forward_img2col_kernel()))
    assert "block.img2col" in text


# ---------------------------------------------------------------------------
# destination contract
# ---------------------------------------------------------------------------


def test_dw_img2col_rejects_right_with_nz_layout():
    # Right tiles can only carry the ZN fractal; TileType construction rejects
    # the NZ spelling outright (parse-time rejection inside the kernel body).
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 4, 15], pl.DT_FP16]):
        with pl.section_cube():
            window = pl.make_tile(_x_type(), addr=0x0)
            dst = pl.make_tile(
                pl.TileType(shape=[80, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.NZ),
                addr=0x0)
            pl.load(window, x, [0, 0, 0, 0])
            pl.img2col(dst, window, config=_cfg(), pos_m=0, pos_k=0)

    with pytest.raises(Exception, match="Right tiles require layout"):
        _parse(kernel)


def test_dw_img2col_rejects_left_with_zn_layout():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 4, 15], pl.DT_FP16]):
        with pl.section_cube():
            window = pl.make_tile(_x_type(), addr=0x0)
            dst = pl.make_tile(
                pl.TileType(shape=[80, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.ZN),
                addr=0x0)
            pl.load(window, x, [0, 0, 0, 0])
            pl.img2col(dst, window, config=_cfg(), pos_m=0, pos_k=0)

    with pytest.raises(Exception, match="Left tiles require layout"):
        _parse(kernel)


def test_dw_img2col_rejects_vec_dst():
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 4, 15], pl.DT_FP16]):
        with pl.section_cube():
            window = pl.make_tile(_x_type(), addr=0x0)
            dst = pl.make_tile(
                pl.TileType(shape=[80, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
                addr=0x0)
            pl.load(window, x, [0, 0, 0, 0])
            pl.img2col(dst, window, config=_cfg(), pos_m=0, pos_k=0)

    with pytest.raises(NotSupported, match="Left \\(L0A\\) or Right \\(L0B\\)"):
        _parse(kernel)


# ---------------------------------------------------------------------------
# codegen: the dw path emits the B-side register trio + img2colv2_cbuf_to_cb
# ---------------------------------------------------------------------------


def _dw_source():
    from pypto_pro.runtime.jit import _assemble_cv_source
    from pypto_pro.runtime.platform import NpuArch

    kernel = _dw_img2col_kernel()
    cube, vector = capture_codegen_targets(kernel, NpuArch.DAV_3510, "")
    return _assemble_cv_source(cube, vector).content


def _forward_source():
    from pypto_pro.runtime.jit import _assemble_cv_source
    from pypto_pro.runtime.platform import NpuArch

    kernel = _forward_img2col_kernel()
    cube, vector = capture_codegen_targets(kernel, NpuArch.DAV_3510, "")
    return _assemble_cv_source(cube, vector).content


def test_dw_img2col_lowers_to_cbuf_to_cb():
    src = _dw_source()
    assert "img2colv2_cbuf_to_cb(" in src
    assert "FMATRIX_B_AUTO" in src
    assert "pto::TileRight" in src


def test_forward_img2col_still_lowered_to_timg2col():
    src = _forward_source()
    assert "TIMG2COL<" in src
    assert "FMATRIX_A_AUTO" in src
    assert "pto::TileLeft" in src


def _dw_img2col_kernel_dtype(dtype, c0):
    @pl.jit()
    def kernel(x: pl.Tensor[[1, 16, 4, 15], dtype]):
        with pl.section_cube():
            window = pl.make_tile(_l1_2d_type(dtype, c0), addr=0x0)
            dst = pl.make_tile(
                pl.TileType(shape=[80, 4 * c0], dtype=dtype, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
                addr=0x0)
            pl.load(window, x, [0, 0, 0, 0])
            pl.img2col(dst, window, config=_cfg(), pos_m=0, pos_k=0)

    return kernel


def test_dw_img2col_rejects_fp32():
    # The dw B-matrix path was verified with FP16 and BF16 only. FP32, also the operand form of
    # the HF32 rounding mode, is left to the Left (L0A) destination.
    with pytest.raises(InvalidType, match=r"Right \(L0B\) destination: unsupported dtype [f]p32"):
        _parse(_dw_img2col_kernel_dtype(pl.DT_FP32, 8))


@pytest.mark.parametrize("dtype,c0", [(pl.DT_FP16, 16), (pl.DT_BF16, 16)], ids=["fp16", "bf16"])
def test_dw_img2col_accepts_fp16_and_bf16(dtype, c0):
    text = str(_parse(_dw_img2col_kernel_dtype(dtype, c0)))
    assert "block.img2col" in text
