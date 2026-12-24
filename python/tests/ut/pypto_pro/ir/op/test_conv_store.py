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

"""Conv-form pl.store: an Acc tile written back to an NCHW / NCDHW annotated Tensor.

The layout marker on the output parameter selects the fixpipe TStoreAccNCHW /
TStoreAccNCDHW path: the source must be a rank-2 Acc (L0C) tile, and order /
scale / relu_pre_mode / phase / atomic / l2_cache_mode are all rejected.

The ``test_dw_store_*`` tests cover ``order=[0, -1]`` (the dw store): the L0C window written
straight into the NCDHW ``[Cout, Cin, Kd, Kh, Kw]`` dw Tensor.
"""

from pypto_pro._errors import InvalidShape, InvalidType, InvalidVal, NotSupported
import pypto_pro.language as pl
from pypto_pro.runtime.kernel import parse_target_program
import pytest
from test_common import capture_codegen_targets

from pypto.pypto_impl import ir

C0 = 16


def _parse(kernel, section=ir.SectionKind.Cube):
    return parse_target_program(kernel, section).program


def _acc_type(dtype=pl.DT_FP32):
    return pl.TileType(shape=[64, 16], dtype=dtype, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)

def _c_l0_type():
    # The per-tap FP32 accumulation window [Cout, Cin]: demo shape [16, 16]
    return pl.TileType(shape=[16, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)


def _demo_store_kernel():
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 1, 1, 1], order=[0, -1])

    return kernel



# ---------------------------------------------------------------------------
# conv2d output: NCHW annotation
# ---------------------------------------------------------------------------


def test_store_conv2d_nchw_parses():
    @pl.jit()
    def kernel(out: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            acc = pl.make_tile(_acc_type(), addr=0x0)
            pl.store(out, acc, [0, 0, 0, 0])

    text = str(_parse(kernel))
    assert "block.store" in text


def test_store_conv2d_nchw_lowers_to_conv_global_tensor():
    from pypto_pro.runtime.jit import _assemble_cv_source
    from pypto_pro.runtime.platform import NpuArch

    @pl.jit()
    def kernel(out: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            acc = pl.make_tile(_acc_type(), addr=0x0)
            pl.store(out, acc, [0, 0, 0, 0])

    cube, vector = capture_codegen_targets(kernel, NpuArch.DAV_3510, "")
    src = _assemble_cv_source(cube, vector).content
    # The conv store path spells the NCHW layout tag over the offset window.
    assert any("pto::GlobalTensor<" in line and "Layout::NCHW>" in line for line in src.splitlines())
    assert "TSTORE<" in src


# ---------------------------------------------------------------------------
# conv3d output: NCDHW annotation
# ---------------------------------------------------------------------------


def test_store_conv3d_ncdhw_parses():
    @pl.jit()
    def kernel(out: pl.Tensor[[1, 16, 4, 8, 8], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_acc_type(), addr=0x0)
            pl.store(out, acc, [0, 0, 0, 0, 0])

    text = str(_parse(kernel))
    assert "block.store" in text


def test_store_conv3d_ncdhw_lowers_to_conv_global_tensor():
    from pypto_pro.runtime.jit import _assemble_cv_source
    from pypto_pro.runtime.platform import NpuArch

    @pl.jit()
    def kernel(out: pl.Tensor[[1, 16, 4, 8, 8], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_acc_type(), addr=0x0)
            pl.store(out, acc, [0, 0, 0, 0, 0])

    cube, vector = capture_codegen_targets(kernel, NpuArch.DAV_3510, "")
    src = _assemble_cv_source(cube, vector).content
    assert any("pto::GlobalTensor<" in line and "Layout::NCDHW>" in line for line in src.splitlines())
    assert "TSTORE<" in src


# ---------------------------------------------------------------------------
# annotation rank contract
# ---------------------------------------------------------------------------


def test_nchw_annotation_requires_rank4():
    @pl.jit()
    def kernel(out: pl.Tensor[[1, 16, 4, 8, 8], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            acc = pl.make_tile(_acc_type(), addr=0x0)
            pl.store(out, acc, [0, 0, 0, 0, 0])

    with pytest.raises(InvalidShape, match="NCHW Tensor requires rank 4"):
        _parse(kernel)


def test_ncdhw_annotation_requires_rank5():
    @pl.jit()
    def kernel(out: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_acc_type(), addr=0x0)
            pl.store(out, acc, [0, 0, 0, 0])

    with pytest.raises(InvalidShape, match="NCDHW Tensor requires rank 5"):
        _parse(kernel)


# ---------------------------------------------------------------------------
# source tile contract: rank-2 Acc only
# ---------------------------------------------------------------------------


def test_store_conv_rejects_vec_tile():
    @pl.jit()
    def kernel(out: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            tile = pl.make_tile(
                pl.TileType(shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
                addr=0x0,
            )
            pl.store(out, tile, [0, 0, 0, 0])

    with pytest.raises(NotSupported, match="requires a rank-2 Acc tile"):
        _parse(kernel)


def test_store_conv_rejects_order():
    @pl.jit()
    def kernel(out: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            acc = pl.make_tile(_acc_type(), addr=0x0)
            pl.store(out, acc, [0, 0, 0, 0], order=[0, 1])

    with pytest.raises(NotSupported, match="order/scale/relu_pre_mode/phase are not supported"):
        _parse(kernel)


def test_store_conv_rejects_atomic():
    from pypto_pro.language import AtomicType

    @pl.jit()
    def kernel(out: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            acc = pl.make_tile(_acc_type(), addr=0x0)
            pl.store(out, acc, [0, 0, 0, 0], atomic=AtomicType.AtomicAdd)

    with pytest.raises(NotSupported, match="atomic is not supported"):
        _parse(kernel)


@pytest.mark.parametrize(
    "src_dtype,dst_dtype",
    [(pl.DT_FP32, pl.DT_FP16), (pl.DT_FP32, pl.DT_BF16), (pl.DT_FP32, pl.DT_FP32)],
    ids=["fp32-to-fp16", "fp32-to-bf16", "fp32-to-fp32"],
)
def test_store_conv2d_nchw_accepts_supported_dtypes(src_dtype, dst_dtype):
    @pl.jit()
    def kernel(out: pl.Tensor[[1, 16, 8, 8], dst_dtype, pl.NCHW]):
        with pl.section_cube():
            acc = pl.make_tile(_acc_type(src_dtype), addr=0x0)
            pl.store(out, acc, [0, 0, 0, 0])

    calls = [
        stmt.value for stmt in _parse(kernel).get_function("kernel").body.stmts
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
        and stmt.value.name == "block.store"
    ]
    assert len(calls) == 1
    assert calls[0].args[0].type.dtype == dst_dtype
    assert calls[0].args[1].type.dtype == src_dtype


def test_store_conv3d_ncdhw_accepts_fp32():
    @pl.jit()
    def kernel(out: pl.Tensor[[1, 16, 4, 8, 8], pl.DT_FP32, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_acc_type(pl.DT_FP32), addr=0x0)
            pl.store(out, acc, [0, 0, 0, 0, 0])

    calls = [
        stmt.value for stmt in _parse(kernel).get_function("kernel").body.stmts
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
        and stmt.value.name == "block.store"
    ]
    assert len(calls) == 1
    assert calls[0].args[0].type.dtype == pl.DT_FP32
    assert calls[0].args[1].type.dtype == pl.DT_FP32


@pytest.mark.parametrize(
    "src_dtype,dst_dtype,message",
    [
        (pl.DT_FP32, pl.DT_INT8, r"dst tensor.*unsupported dtype"),
        (pl.DT_FP32, pl.DT_INT32, r"dst tensor.*unsupported dtype"),
        (pl.DT_FP16, pl.DT_FP16, r"src Acc tile.*unsupported dtype"),
        (pl.DT_INT32, pl.DT_FP16, r"src Acc tile.*unsupported dtype"),
    ],
    ids=["bad-dst-int8", "bad-dst-int32", "bad-acc-fp16", "bad-acc-int32"],
)
def test_store_conv_rejects_bad_dtypes(src_dtype, dst_dtype, message):
    @pl.jit()
    def kernel(out: pl.Tensor[[1, 16, 8, 8], dst_dtype, pl.NCHW]):
        with pl.section_cube():
            acc = pl.make_tile(_acc_type(src_dtype), addr=0x0)
            pl.store(out, acc, [0, 0, 0, 0])

    with pytest.raises(InvalidType, match=message):
        _parse(kernel)


def test_store_conv_rejects_l2_cache_mode():
    @pl.jit()
    def kernel(out: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            acc = pl.make_tile(_acc_type(), addr=0x0)
            pl.store(out, acc, [0, 0, 0, 0], l2_cache_mode=pl.TStoreL2Hint.NormalFirstVictim)

    with pytest.raises(NotSupported, match="l2_cache_mode is not supported"):
        _parse(kernel)



# ---------------------------------------------------------------------------
# dw store parses
# ---------------------------------------------------------------------------


def test_dw_store_parses():
    text = str(_parse(_demo_store_kernel()))
    assert "block.store" in text


def test_dw_store_is_carried_by_tile_dims():
    # order=[0, -1] rides on the existing tile_dims attribute: no dw-specific attribute is added to block.store.
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0, 0], order=[0, -1])

    text = str(_parse(kernel))
    assert "tile_dims=[0, -1]" in text
    assert "dw_transpose" not in text


def test_dw_store_bf16_output_parses():
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_BF16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0, 0], order=[0, -1])

    text = str(_parse(kernel))
    assert "block.store" in text


def test_dw_store_second_m_window_parses():
    # Cout=32 output: acc [16, 16] covers the second Cout half via offset 16
    @pl.jit()
    def kernel(dw: pl.Tensor[[32, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(
                pl.TileType(shape=[16, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ),
                addr=0x0)
            pl.store(dw, acc, [16, 0, 0, 0, 0], order=[0, -1])

    text = str(_parse(kernel))
    assert "block.store" in text


# ---------------------------------------------------------------------------
# destination contract: rank-5 NCDHW / rank-4 NCHW Tensor, padded declaration
# ---------------------------------------------------------------------------


def test_dw_store_rejects_untagged_destination():
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_FP16]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0, 0], order=[0, -1])

    with pytest.raises(NotSupported, match="NCDHW-annotated rank-5"):
        _parse(kernel)


def test_dw_store_2d_parses():
    # A 2-D conv dw [Cout, Cin, Kh, Kw] (NCHW): the user writes the 2-D case
    # directly; the offsets are [Cout, Cin, Kh, Kw]
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 1, 1], order=[0, -1])

    text = str(_parse(kernel))
    assert "block.store" in text


def test_dw_store_2d_second_m_window_parses():
    @pl.jit()
    def kernel(dw: pl.Tensor[[32, 16, 2, 2], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [16, 0, 0, 0], order=[0, -1])

    text = str(_parse(kernel))
    assert "block.store" in text


def test_dw_store_2d_rejects_untagged_destination():
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2], pl.DT_FP16]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0], order=[0, -1])

    with pytest.raises(NotSupported, match="NCHW-annotated rank-4"):
        _parse(kernel)


def test_dw_store_rejects_rank4_destination():
    # The NCDHW annotation itself requires rank 5 (parser-level guard)
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0], order=[0, -1])

    with pytest.raises(InvalidShape, match="NCDHW Tensor requires rank 5"):
        _parse(kernel)


def test_dw_store_rejects_rank3_destination():
    # The NCDHW annotation itself requires rank 5 (parser-level guard)
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 4], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 0], order=[0, -1])

    with pytest.raises(InvalidShape, match="NCDHW Tensor requires rank 5"):
        _parse(kernel)


def test_dw_store_rejects_unpadded_partial_channels():
    # Cin=3/Cout=3: the row-major NCDHW bytes cannot absorb the fractal padding
    @pl.jit()
    def kernel(dw: pl.Tensor[[3, 3, 2, 1, 64], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(
                pl.TileType(shape=[16, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ),
                addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0, 0], order=[0, -1])

    with pytest.raises(InvalidShape, match="cannot absorb"):
        _parse(kernel)


def test_dw_store_rejects_int8_destination():
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_INT8, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0, 0], order=[0, -1])

    with pytest.raises(Exception, match="dw output"):
        _parse(kernel)


# ---------------------------------------------------------------------------
# source contract: rank-2 FP32 Acc only
# ---------------------------------------------------------------------------


def test_dw_store_rejects_vec_source():
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            tile = pl.make_tile(
                pl.TileType(shape=[16, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
                addr=0x0)
            pl.store(dw, tile, [0, 0, 0, 0, 0], order=[0, -1])

    with pytest.raises(NotSupported, match="Acc \\(L0C\\) tile"):
        _parse(kernel)


def test_dw_store_rejects_fp16_source():
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(
                pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Acc, layout=pl.NZ),
                addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0, 0], order=[0, -1])

    with pytest.raises(InvalidType, match="FP32"):
        _parse(kernel)


def test_dw_store_rejects_rank3_source():
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(
                pl.TileType(shape=[16, 2, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ),
                addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0, 0], order=[0, -1])

    # The NZ fractal validation fires at TileType construction (before the dw
    # store's own rank-2 check)
    with pytest.raises(InvalidVal, match="multiple of inner box cols"):
        _parse(kernel)


# ---------------------------------------------------------------------------
# window contract: pure-channel N window over the padded extents
# ---------------------------------------------------------------------------


def test_dw_store_rejects_window_overflow():
    # Cin=16: an N window of 32 channels overflows
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(
                pl.TileType(shape=[16, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ),
                addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0, 0], order=[0, -1])

    with pytest.raises(InvalidShape, match="exceeds the NCDHW output extents"):
        _parse(kernel)


def test_dw_store_rejects_unaligned_tile_cols():
    # n_l0 must be a whole-C0 channel block: the NZ TileType construction
    # rejects Cols=12 first (the same inner-box rule the C0 check mirrors)
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(
                pl.TileType(shape=[16, 12], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ),
                addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0, 0], order=[0, -1])

    with pytest.raises(InvalidVal, match="multiple of inner box cols"):
        _parse(kernel)


# ---------------------------------------------------------------------------
# offset contract: C0-aligned Cin window, in-range tap indices
# ---------------------------------------------------------------------------


def test_dw_store_rejects_out_of_range_kw_offset():
    # The generic offsets-vs-shape bounds check fires first: offset[4] > Kw-1
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0, 2], order=[0, -1])

    with pytest.raises(InvalidVal, match="at most 1"):
        _parse(kernel)


def test_dw_store_rejects_out_of_range_kd_offset():
    # The generic offsets-vs-shape bounds check fires first: offset[2] > Kd-1
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 2, 0, 0], order=[0, -1])

    with pytest.raises(InvalidVal, match="at most 1"):
        _parse(kernel)


@pytest.mark.parametrize("cout", [16, pl.DYNAMIC])
def test_dw_store_rejects_misaligned_cin_offset(cout):
    @pl.jit()
    def kernel(dw: pl.Tensor[[cout, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 4, 0, 0, 0], order=[0, -1])

    with pytest.raises(InvalidShape, match="multiple of C0"):
        _parse(kernel)


# ---------------------------------------------------------------------------
# fusion parameters stay rejected
# ---------------------------------------------------------------------------


def test_dw_store_rejects_other_negative_orders():
    # Only [0, -1] names the dw store; any other negative order is rejected.
    @pl.jit()
    def kernel_minus_first(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0, 0], order=[-1, 0])

    @pl.jit()
    def kernel_minus_two(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0, 0], order=[0, -2])

    for kernel in (kernel_minus_first, kernel_minus_two):
        with pytest.raises(InvalidVal, match="a dw store takes order"):
            _parse(kernel)


def test_dw_store_rejects_atomic():
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0, 0], order=[0, -1], atomic=pl.AtomicType.AtomicAdd)

    with pytest.raises(NotSupported, match="atomic is not supported"):
        _parse(kernel)


def test_dw_store_rejects_scale():
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0, 0], order=[0, -1], scale=0.5)

    with pytest.raises(NotSupported, match=r"store: [s]cale/relu_pre_mode/phase are not supported for a dw store"):
        _parse(kernel)


# ---------------------------------------------------------------------------
# codegen: one NZ2NCDHW TSTORE over the [N=1, C=Cin, D=taps, H=Cout, W=1] view
# ---------------------------------------------------------------------------


def _demo_source():
    from pypto_pro.runtime.jit import _assemble_cv_source
    from pypto_pro.runtime.platform import NpuArch

    kernel = _demo_store_kernel()
    cube, vector = capture_codegen_targets(kernel, NpuArch.DAV_3510, "")
    return _assemble_cv_source(cube, vector).content


def test_dw_store_lowers_to_ncdhw_view_store():
    # One TSTORE over the NCDHW-view GlobalTensor.
    src = _demo_source()
    assert "TSTORE(__dw_ncdhw_gt_" in src
    assert "pto::Layout::NCDHW" in src


def test_dw_store_ncdhw_view_geometry():
    # dw [16, 16, 2, 2, 2]: the view is [N=1, C=16, D=8, H=16, W=1] with the
    # dw's own strides — C-stride Kd*Kh*Kw=8, H-stride Cin*Kd*Kh*Kw=128
    src = _demo_source()
    assert "pto::Shape<1, -1, -1, -1, 1>" in src
    assert "pto::Stride<-1, -1, -1, -1, 1>" in src
    import re
    assert re.search(r"__dw_ncdhw_gt_\d+Shape\(1, 16, 8, 16, 1\)", src) is not None
    assert re.search(r"__dw_ncdhw_gt_\d+Stride\(0, 8, 1, 128, 1\)", src) is not None


def test_dw_store_ncdhw_carries_tap_offset():
    # The store offsets [0, 0, 1, 1, 1] pin the pointer at the flat tap
    # kd_i*Kh*Kw + kh_i*Kw + kw_i (element units, stride 1).
    src = _demo_source()
    import re
    assert re.search(r"__dw_ncdhw_gt_\d+\(dw_0\.data\(\) \+ 0 \* 128 \+ 0 \* 8 \+ ", src) is not None
    assert re.search(r" \* 4 \+ ", src) is not None
    assert re.search(r" \* 2 \+ ", src) is not None


def test_dw_store_no_ub_transit_remainder():
    src = _demo_source()
    assert "TMOV<" not in src
    assert "TTransB16ColWise" not in src
    assert "pipe_barrier" not in src
    assert "__dw_store_decode_" not in src
    assert "__dw_store_reorder_" not in src


def test_dw_store_rejects_whole_tap_window():
    # A [Cout, Cin1*Kh*Kw*C0] window is not a dw store window: order=[0, -1] stores one kernel
    # tap's [Cout, Cin] window, and a plain store into a rank-2 NZ Tensor takes the whole-tap one.
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 32, 2, 2, 2], pl.DT_FP16, pl.NCDHW]):
        with pl.section_cube():
            acc = pl.make_tile(
                pl.TileType(shape=[16, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ),
                addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0, 0], order=[0, -1])

    with pytest.raises(InvalidShape, match=r"[e]xceeds the NCDHW output extents \[Cout=16, Cin=32\]") as caught:
        _parse(kernel)
    assert "rank-2 NZ Tensor" in caught.value.hint


# ---------------------------------------------------------------------------
# codegen, 2-D conv: the rank-4 [Cout, Cin, Kh, Kw] output takes the same
# route with Kd = 1
# ---------------------------------------------------------------------------


def _demo_2d_source():
    from pypto_pro.runtime.jit import _assemble_cv_source
    from pypto_pro.runtime.platform import NpuArch

    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 16, 2, 2], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            acc = pl.make_tile(_c_l0_type(), addr=0x0)
            pl.store(dw, acc, [0, 0, 1, 1], order=[0, -1])

    cube, vector = capture_codegen_targets(kernel, NpuArch.DAV_3510, "")
    return _assemble_cv_source(cube, vector).content


def test_dw_store_2d_lowers_to_the_same_view_store():
    # dw [16, 16, 2, 2]: the view is [N=1, C=16, D=Kh*Kw=4, H=16, W=1] with
    # the dw's own strides — C-stride Kh*Kw=4, H-stride Cin*Kh*Kw=64.
    import re

    src = _demo_2d_source()
    assert "TSTORE(__dw_ncdhw_gt_" in src
    assert re.search(r"__dw_ncdhw_gt_\d+Shape\(1, 16, 4, 16, 1\)", src) is not None
    assert re.search(r"__dw_ncdhw_gt_\d+Stride\(0, 4, 1, 64, 1\)", src) is not None


def test_dw_store_2d_carries_no_kd_offset():
    # The 2-D offsets [Cout, Cin, Kh, Kw] leave the Kd term at 0; the flat tap
    # is kh_i*Kw + kw_i.
    import re

    src = _demo_2d_source()
    assert re.search(r"__dw_ncdhw_gt_\d+\(dw_0\.data\(\) \+ 0 \* 64 \+ 0 \* 4 \+ \(0\) \* 4 \+ ", src) is not None
    assert re.search(r" \* 2 \+ ", src) is not None


def test_dw_store_2d_rejects_whole_tap_window():
    # The rank-4 NCHW dw takes the single-tap [Cout, Cin] window only, as the 3-D form does.
    @pl.jit()
    def kernel(dw: pl.Tensor[[16, 32, 2, 2], pl.DT_FP16, pl.NCHW]):
        with pl.section_cube():
            acc = pl.make_tile(
                pl.TileType(shape=[16, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ),
                addr=0x0)
            pl.store(dw, acc, [0, 0, 0, 0], order=[0, -1])

    with pytest.raises(InvalidShape, match=r"[e]xceeds the NCDHW output extents \[Cout=16, Cin=32\]"):
        _parse(kernel)
