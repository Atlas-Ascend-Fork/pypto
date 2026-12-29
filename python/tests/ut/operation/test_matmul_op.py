#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
""" """

from contextlib import contextmanager

import pytest

import pypto
from pypto.error import PyptoError


@contextmanager
def npuarch(arch: str):
    try:
        old_arch = pypto.platform.npuarch
        pypto.platform.npuarch = arch
        yield
    finally:
        pypto.platform.npuarch = old_arch


def test_kirin9050_fp16_int8_matmul_requires_encoded_bias():
    a = pypto.tensor((32, 64), pypto.DT_FP16, "A")
    b = pypto.tensor((64, 32), pypto.DT_FP16, "B")
    scale = pypto.tensor((1, 32), pypto.DT_INT64, "Scale")
    bias = pypto.tensor((1, 32), pypto.DT_FP16, "Bias")

    with npuarch("DAV_5101"), pytest.raises(PyptoError, match="requires an encoded DT_INT32 bias tensor"):
        with pypto.function("KIRIN9050_MATMUL_BIAS", a, b, scale, bias):
            pypto.set_cube_tile_shapes([32, 32], [64, 64], [32, 32])
            pypto.matmul(a, b, pypto.DT_INT8, extend_params={"scale_tensor": scale, "bias_tensor": bias})


def test_matrix_matmul():
    dtype = pypto.DT_FP32
    a = pypto.tensor((32, 64), dtype, "A")
    b = pypto.tensor((64, 32), dtype, "B")
    c = None

    with pypto.function("MATMUL", a, b):
        pypto.set_cube_tile_shapes([64, 64], [64, 64], [64, 64])
        c = pypto.matmul(a, b, dtype)
        d = pypto.matmul(a, b, dtype, a_trans=True, b_trans=True)

    assert isinstance(c, pypto.tensor)
    assert c.shape == [32, 32]

    assert isinstance(d, pypto.tensor)
    assert d.shape == [64, 64]


def test_matrix_batch_matmul():
    dtype = pypto.DT_FP32
    a = pypto.tensor((2, 64, 32), dtype, "A")
    b = pypto.tensor((2, 32, 64), dtype, "B")
    c = None

    with pypto.function("BATCH_MATMUL", a, b):
        pypto.set_cube_tile_shapes([64, 64], [64, 64], [64, 64])
        c = pypto.matmul(a, b, dtype)
        d = pypto.matmul(a, b, dtype, a_trans=True, b_trans=True)

    assert isinstance(c, pypto.tensor)
    assert c.shape == [2, 64, 64]

    assert isinstance(d, pypto.tensor)
    assert d.shape == [2, 32, 32]


def test_matrix_matmul_with_syntactic_sugar():
    dtype = pypto.DT_FP16
    a = pypto.tensor((64, 32), dtype, "A")
    b = pypto.tensor((32, 64), dtype, "B")
    c = None

    with pypto.function("MATMUL", a, b):
        pypto.set_cube_tile_shapes([64, 64], [64, 64], [64, 64])
        c = a @ b

    assert isinstance(c, pypto.tensor)
    assert c.dtype == pypto.DT_FP16
    assert c.shape == [64, 64]


def test_matrix_matmul_with_tensor_interface():
    input_dtype = pypto.DT_INT8
    out_dtype = pypto.DT_INT32
    a = pypto.tensor((3, 64, 32), input_dtype, "A")
    b = pypto.tensor((3, 32, 64), input_dtype, "B")
    c = None

    with pypto.function("BATCH_MATMUL", a, b):
        pypto.set_cube_tile_shapes([64, 64], [64, 64], [64, 64])
        c = a.matmul(b, out_dtype, a_trans=True, b_trans=True)

    assert isinstance(c, pypto.tensor)
    assert c.dtype == pypto.DT_INT32
    assert c.shape == [3, 32, 32]


@npuarch("DAV_3510")
def test_matrix_matmul_with_trans_mode_cast_rint():
    input_dtype = pypto.DT_FP32
    out_dtype = pypto.DT_FP32
    a = pypto.tensor((64, 32), input_dtype, "A")
    b = pypto.tensor((32, 64), input_dtype, "B")
    c = None

    with pypto.function("MATMUL", a, b):
        pypto.set_cube_tile_shapes([64, 64], [64, 64], [64, 64])
        c = pypto.matmul(a, b, out_dtype, extend_params={"trans_mode": pypto.TransMode.CAST_RINT})

    assert isinstance(c, pypto.tensor)
    assert c.shape == [64, 64]


@npuarch("DAV_3510")
def test_matrix_matmul_with_trans_mode_cast_round():
    input_dtype = pypto.DT_FP32
    out_dtype = pypto.DT_FP32
    a = pypto.tensor((64, 32), input_dtype, "A")
    b = pypto.tensor((32, 64), input_dtype, "B")
    c = None

    with pypto.function("MATMUL", a, b):
        pypto.set_cube_tile_shapes([64, 64], [64, 64], [64, 64])
        c = pypto.matmul(a, b, out_dtype, extend_params={"trans_mode": pypto.TransMode.CAST_ROUND})

    assert isinstance(c, pypto.tensor)
    assert c.shape == [64, 64]


@pytest.mark.parametrize("arch", ["DAV_1001", "DAV_2201"])
def test_matmul_rejects_hf8_input_on_a2a3(arch):
    a = pypto.tensor((16, 32), pypto.DT_HF8, "a")
    b = pypto.tensor((32, 64), pypto.DT_HF8, "b")

    with npuarch(arch):
        with pytest.raises(PyptoError, match=r"DT_HF8.*not supported on A2/A3 platforms"):
            pypto.matmul(a, b, pypto.DT_FP16)


@npuarch("DAV_3510")
def test_matmul_rejects_hf8_nz_input():
    a = pypto.tensor((16, 32), pypto.DT_HF8, "a", pypto.TileOpFormat.TILEOP_NZ)
    b = pypto.tensor((32, 64), pypto.DT_HF8, "b")

    with pytest.raises(PyptoError, match=r"Input tensor with DT_HF8 must use ND format"):
        pypto.matmul(a, b, pypto.DT_FP16)


@pytest.mark.parametrize("arch", ["DAV_1001", "DAV_2201"])
def test_matmul_rejects_trans_mode_on_a2a3(arch):
    a = pypto.tensor((16, 32), pypto.DT_FP32, "a")
    b = pypto.tensor((32, 64), pypto.DT_FP32, "b")
    extend_params = {'trans_mode': pypto.TransMode.CAST_RINT}

    with npuarch(arch):
        with pytest.raises(PyptoError, match=r"trans_mode.*not supported on A2/A3 platforms"):
            pypto.matmul(a, b, pypto.DT_FP32, extend_params=extend_params)


@npuarch("DAV_3510")
def test_scaled_mm_rejects_nz_scale():
    mat_a = pypto.tensor((16, 128), pypto.DT_FP8E4M3, "mat_a")
    mat_b = pypto.tensor((128, 32), pypto.DT_FP8E4M3, "mat_b")
    scale_a = pypto.tensor((16, 32, 32), pypto.DT_FP8E8M0, "scale_a", pypto.TileOpFormat.TILEOP_NZ)
    scale_b = pypto.tensor((2, 32, 2), pypto.DT_FP8E8M0, "scale_b")

    with pytest.raises(PyptoError, match=r"Scale tensor must use ND format"):
        pypto.scaled_mm(mat_a, mat_b, pypto.DT_FP16, scale_a, scale_b)


@pytest.mark.parametrize(
    "in_dtype,out_dtype",
    [
        (pypto.DT_FP16, pypto.DT_BF16),
        (pypto.DT_FP16, pypto.DT_INT32),
        (pypto.DT_BF16, pypto.DT_FP16),
        (pypto.DT_INT8, pypto.DT_FP16),
    ],
)
def test_matmul_rejects_unsupported_out_dtype(in_dtype, out_dtype):
    a = pypto.tensor((16, 32), in_dtype, "a")
    b = pypto.tensor((32, 64), in_dtype, "b")

    with pytest.raises(PyptoError, match=r"Unsupported out_dtype"):
        pypto.matmul(a, b, out_dtype)


def test_matmul_rejects_unsupported_out_dtype_with_scale():
    a = pypto.tensor((16, 32), pypto.DT_FP16, "a")
    b = pypto.tensor((32, 64), pypto.DT_FP16, "b")
    extend_params = {'scale': 0.2}

    with pytest.raises(PyptoError, match=r"Unsupported out_dtype"):
        pypto.matmul(a, b, pypto.DT_FP32, extend_params=extend_params)


@pytest.mark.parametrize(
    "in_dtype,out_dtype",
    [
        (pypto.DT_INT8, pypto.DT_FP16),
        (pypto.DT_INT8, pypto.DT_INT8),
        (pypto.DT_FP16, pypto.DT_INT8),
        (pypto.DT_BF16, pypto.DT_INT8),
        (pypto.DT_FP32, pypto.DT_INT8),
    ],
)
def test_matmul_accepts_quant_out_dtype_with_scale(in_dtype, out_dtype):
    a = pypto.tensor((16, 32), in_dtype, "a")
    b = pypto.tensor((32, 64), in_dtype, "b")
    extend_params = {'scale': 0.2}

    with pypto.function("MATMUL_DEQUANT", a, b):
        pypto.set_cube_tile_shapes([32, 32], [32, 32], [32, 32])
        c = pypto.matmul(a, b, out_dtype, extend_params=extend_params)

    assert isinstance(c, pypto.tensor)
    assert c.dtype == out_dtype


def test_matmul_dequant_int8_to_fp16():
    a = pypto.tensor((16, 32), pypto.DT_INT8, "a")
    b = pypto.tensor((32, 64), pypto.DT_INT8, "b")

    with pypto.function("MATMUL_DEQUANT", a, b):
        pypto.set_cube_tile_shapes([64, 64], [64, 64], [64, 64])
        c = pypto.matmul(a, b, pypto.DT_FP16, extend_params={'scale': 0.2})

    assert isinstance(c, pypto.tensor)
    assert c.shape == [16, 64]


@npuarch("DAV_3510")
def test_scaled_mm_rejects_unsupported_fp4_out_dtype():
    mat_a = pypto.tensor((16, 128), pypto.DT_FP4_E2M1, "mat_a")
    mat_b = pypto.tensor((128, 32), pypto.DT_FP4_E2M1, "mat_b")
    scale_a = pypto.tensor((16, 2, 2), pypto.DT_FP8E8M0, "scale_a")
    scale_b = pypto.tensor((2, 32, 2), pypto.DT_FP8E8M0, "scale_b")

    with pytest.raises(PyptoError, match=r"Unsupported out_dtype"):
        pypto.scaled_mm(mat_a, mat_b, pypto.DT_INT32, scale_a, scale_b)


def test_matmul_rejects_input_outside_combos():
    a = pypto.tensor((16, 32), pypto.DT_FP4_E2M1, "a")
    b = pypto.tensor((32, 64), pypto.DT_FP4_E2M1, "b")

    with pytest.raises(PyptoError, match=r"Unsupported input dtype combination"):
        pypto.matmul(a, b, pypto.DT_FP16)


def test_scaled_mm_rejects_input_outside_mx_combos():
    mat_a = pypto.tensor((16, 128), pypto.DT_FP16, "mat_a")
    mat_b = pypto.tensor((128, 32), pypto.DT_FP16, "mat_b")
    scale_a = pypto.tensor((16, 2, 2), pypto.DT_FP8E8M0, "scale_a")
    scale_b = pypto.tensor((2, 32, 2), pypto.DT_FP8E8M0, "scale_b")

    with pytest.raises(PyptoError, match=r"Unsupported input dtype combination"):
        pypto.scaled_mm(mat_a, mat_b, pypto.DT_FP16, scale_a, scale_b)


def test_matmul_gm_accumulation():
    dtype = pypto.DT_FP16
    a = pypto.tensor((64, 128), dtype, "A")
    b = pypto.tensor((128, 64), dtype, "B")
    a3 = pypto.tensor((2, 64, 128), dtype, "A3")
    b3 = pypto.tensor((2, 128, 64), dtype, "B3")

    with pypto.function("MATMUL_GM_ACC", a, b, a3, b3):
        pypto.set_cube_tile_shapes([64, 64], [64, 64], [64, 64], enable_split_k=True)
        c = pypto.matmul(a, b, pypto.DT_FP32)
        d = pypto.matmul(a, b, pypto.DT_FP32, extend_params={})
        e = pypto.matmul(a3, b3, pypto.DT_FP32)
        f = pypto.matmul(a3, b3, pypto.DT_FP32, extend_params={})

    assert c.shape == [64, 64]
    assert d.shape == [64, 64]
    assert e.shape == [2, 64, 64]
    assert f.shape == [2, 64, 64]


@npuarch("DAV_3510")
def test_scaled_mm_gm_accumulation():
    mat_a = pypto.tensor((16, 128), pypto.DT_FP8E4M3, "mat_a")
    mat_b = pypto.tensor((128, 32), pypto.DT_FP8E4M3, "mat_b")
    scale_a = pypto.tensor((16, 2, 2), pypto.DT_FP8E8M0, "scale_a")
    scale_b = pypto.tensor((2, 32, 2), pypto.DT_FP8E8M0, "scale_b")

    with pypto.function("SCALED_MM_GM_ACC", mat_a, mat_b):
        pypto.set_cube_tile_shapes([32, 32], [64, 64], [32, 32], enable_split_k=True)
        c = pypto.scaled_mm(mat_a, mat_b, pypto.DT_FP32, scale_a, scale_b)
        d = pypto.scaled_mm(mat_a, mat_b, pypto.DT_FP32, scale_a, scale_b, extend_params={})

    assert c.shape == [16, 32]
    assert d.shape == [16, 32]


@npuarch("DAV_9201")
def test_matrix_matmul_a16w8_with_bias_and_trans():
    a = pypto.tensor((32, 16), pypto.DT_FP16, "a")
    b = pypto.tensor((64, 32), pypto.DT_INT8, "b")
    bias = pypto.tensor((1, 64), pypto.DT_FP16, "bias")

    with pypto.function("MATMUL", a, b):
        pypto.set_cube_tile_shapes([64, 64], [64, 64], [64, 64])
        c = pypto.matmul(a, b, pypto.DT_FP16, a_trans=True, b_trans=True, extend_params={'bias_tensor': bias})

    assert isinstance(c, pypto.tensor)
    assert c.shape == [16, 64]


def test_matmul_rejects_a16w8_input_on_non_9201():
    a = pypto.tensor((16, 32), pypto.DT_FP16, "a")
    b = pypto.tensor((32, 64), pypto.DT_INT8, "b")

    with npuarch("DAV_3510"):
        with pytest.raises(PyptoError, match=r"A16W8/A16S8 input combination is not supported on this platform"):
            pypto.matmul(a, b, pypto.DT_FP16)


def test_matmul_rejects_relu_for_a16w8():
    a = pypto.tensor((16, 32), pypto.DT_FP16, "a")
    b = pypto.tensor((32, 64), pypto.DT_INT8, "b")
    extend_params = {'relu_type': pypto.ReLuType.RELU}

    with npuarch("DAV_9201"):
        with pytest.raises(PyptoError, match=r"A16W8/A16S8 matmul does not support relu_type"):
            pypto.matmul(a, b, pypto.DT_FP16, extend_params=extend_params)


def test_matmul_rejects_scale_for_a16w8():
    a = pypto.tensor((16, 32), pypto.DT_FP16, "a")
    b = pypto.tensor((32, 64), pypto.DT_INT8, "b")
    extend_params = {'scale': 0.2}

    with npuarch("DAV_9201"):
        with pytest.raises(PyptoError, match=r"A16W8/A16S8 matmul does not support scale or scale_tensor"):
            pypto.matmul(a, b, pypto.DT_FP16, extend_params=extend_params)


# scaled_mm 9201 MX features: HIF4 / MXA8W4 / MXA16W4
MX_M, MX_K, MX_N = 64, 128, 64


def _mx_tile_shapes():
    return ([64, 128], [128, 256], [64, 256])


def _hif4_operands(a_trans=False, b_trans=True, a_nz=False, scale_a_dtype=pypto.DT_HF4_SCALE,
                   scale_a_inner=1):
    mat_a = pypto.tensor((MX_K, MX_M) if a_trans else (MX_M, MX_K), pypto.DT_HF4, "mat_a",
                         pypto.TileOpFormat.TILEOP_NZ if a_nz else pypto.TileOpFormat.TILEOP_ND)
    mat_b = pypto.tensor((MX_N, MX_K) if b_trans else (MX_K, MX_N), pypto.DT_HF4, "mat_b")
    scale_a = pypto.tensor((MX_M, 2, scale_a_inner), scale_a_dtype, "scale_a")
    scale_b = pypto.tensor((MX_N, 2, 1), pypto.DT_HF4_SCALE, "scale_b")
    return mat_a, mat_b, scale_a, scale_b


@npuarch("DAV_9201")
def test_scaled_mm_hif4():
    mat_a, mat_b, scale_a, scale_b = _hif4_operands()

    with pypto.function("SCALED_MM_HIF4", mat_a, mat_b):
        pypto.set_cube_tile_shapes(*_mx_tile_shapes())
        out = pypto.scaled_mm(mat_a, mat_b, pypto.DT_FP16, scale_a, scale_b, b_trans=True, scale_b_trans=True)

    assert out.shape == [MX_M, MX_N]


@npuarch("DAV_9201")
def test_scaled_mm_rejects_hif4():
    mat_a, mat_b, scale_a, scale_b = _hif4_operands()
    quant_scale = pypto.tensor((1, MX_M), pypto.DT_UINT64, "quant_scale")

    nz_a, nz_b, nz_sa, nz_sb = _hif4_operands(a_nz=True)
    with pytest.raises(PyptoError, match=r"HIF4 mat_a must use ND format"):
        pypto.scaled_mm(nz_a, nz_b, pypto.DT_FP16, nz_sa, nz_sb, b_trans=True, scale_b_trans=True)

    bad_dtype_a, bad_dtype_b, bad_dtype_sa, bad_dtype_sb = _hif4_operands(scale_a_dtype=pypto.DT_UINT32)
    with pytest.raises(PyptoError, match=r"HIF4 scale_a dataType must be DT_HF4_SCALE"):
        pypto.scaled_mm(bad_dtype_a, bad_dtype_b, pypto.DT_FP16, bad_dtype_sa, bad_dtype_sb, b_trans=True,
                        scale_b_trans=True)

    inner_a, inner_b, inner_sa, inner_sb = _hif4_operands(scale_a_inner=2)
    with pytest.raises(PyptoError, match=r"Expect the last dimension of scale_a to equal 1"):
        pypto.scaled_mm(inner_a, inner_b, pypto.DT_FP16, inner_sa, inner_sb, b_trans=True, scale_b_trans=True)

    trans_a, trans_b, trans_sa, trans_sb = _hif4_operands(a_trans=True)
    with pytest.raises(PyptoError, match=r"HIF4 scaled_mm only supports transpose combination"):
        pypto.scaled_mm(trans_a, trans_b, pypto.DT_FP16, trans_sa, trans_sb, a_trans=True, b_trans=True,
                        scale_b_trans=True)

    with pytest.raises(PyptoError, match=r"does not support fixpipe quantization"):
        pypto.scaled_mm(mat_a, mat_b, pypto.DT_FP16, scale_a, scale_b, b_trans=True, scale_b_trans=True,
                        extend_params={'scale_tensor': quant_scale})
    with pytest.raises(PyptoError, match=r"does not support fixpipe relu"):
        pypto.scaled_mm(mat_a, mat_b, pypto.DT_FP16, scale_a, scale_b, b_trans=True, scale_b_trans=True,
                        extend_params={'relu_type': pypto.ReLuType.RELU})

    with npuarch("DAV_3510"):
        # Off 9201 the original constraints apply, so the 9201-only combinations are rejected by the combo table.
        with pytest.raises(PyptoError, match=r"Unsupported input dtype combination"):
            pypto.scaled_mm(mat_a, mat_b, pypto.DT_FP16, scale_a, scale_b, b_trans=True, scale_b_trans=True)


def _a8w4_operands(b_dtype=pypto.DT_FP4_E2M1, a_dtype=pypto.DT_FP8E4M3, a_trans=False, a_nz=False,
                   scale_a_dtype=pypto.DT_FP8E8M0, scale_b_dtype=None, scale_b_trans=True):
    inner = 1 if b_dtype == pypto.DT_HF4 else 2
    scale_dtype = pypto.DT_HF4_SCALE if b_dtype == pypto.DT_HF4 else pypto.DT_FP8E8M0
    scale_b_dtype = scale_dtype if scale_b_dtype is None else scale_b_dtype
    mat_a = pypto.tensor((MX_K, MX_M) if a_trans else (MX_M, MX_K), a_dtype, "mat_a",
                         pypto.TileOpFormat.TILEOP_NZ if a_nz else pypto.TileOpFormat.TILEOP_ND)
    mat_b = pypto.tensor((MX_N, MX_K), b_dtype, "mat_b")
    scale_a = pypto.tensor((MX_M, 2, 2), scale_a_dtype, "scale_a")
    scale_b = pypto.tensor((MX_N, 2, inner) if scale_b_trans else (2, MX_N, inner), scale_b_dtype, "scale_b")
    return mat_a, mat_b, scale_a, scale_b


@npuarch("DAV_9201")
def test_scaled_mm_a8w4():
    for b_dtype in (pypto.DT_FP4_E2M1, pypto.DT_HF4):
        mat_a, mat_b, scale_a, scale_b = _a8w4_operands(b_dtype=b_dtype)
        with pypto.function("SCALED_MM_A8W4", mat_a, mat_b):
            pypto.set_cube_tile_shapes(*_mx_tile_shapes())
            out = pypto.scaled_mm(mat_a, mat_b, pypto.DT_FP16, scale_a, scale_b, b_trans=True, scale_b_trans=True)
        assert out.shape == [MX_M, MX_N]


@npuarch("DAV_9201")
def test_scaled_mm_rejects_a8w4():
    mat_a, mat_b, scale_a, scale_b = _a8w4_operands()

    e5m2_a, e5m2_b, e5m2_sa, e5m2_sb = _a8w4_operands(a_dtype=pypto.DT_FP8E5M2)
    with pytest.raises(PyptoError, match=r"Unsupported input dtype combination"):
        pypto.scaled_mm(e5m2_a, e5m2_b, pypto.DT_FP16, e5m2_sa, e5m2_sb, b_trans=True, scale_b_trans=True)

    nz_a, nz_b, nz_sa, nz_sb = _a8w4_operands(a_nz=True)
    with pytest.raises(PyptoError, match=r"MXA8W4 mat_a must use ND format"):
        pypto.scaled_mm(nz_a, nz_b, pypto.DT_FP16, nz_sa, nz_sb, b_trans=True, scale_b_trans=True)

    trans_a, trans_b, trans_sa, trans_sb = _a8w4_operands(a_trans=True)
    with pytest.raises(PyptoError, match=r"only supports a_trans=False and b_trans=True"):
        pypto.scaled_mm(trans_a, trans_b, pypto.DT_FP16, trans_sa, trans_sb, a_trans=True, b_trans=True,
                        scale_b_trans=True)

    mismatch_a, mismatch_b, mismatch_sa, mismatch_sb = _a8w4_operands(scale_b_trans=False)
    with pytest.raises(PyptoError, match=r"scale trans must match matrix trans"):
        pypto.scaled_mm(mismatch_a, mismatch_b, pypto.DT_FP16, mismatch_sa, mismatch_sb, b_trans=True,
                        scale_b_trans=False)

    hf4_sa_a, hf4_sa_b, hf4_sa, hf4_sb = _a8w4_operands(b_dtype=pypto.DT_HF4,
                                                         scale_a_dtype=pypto.DT_HF4_SCALE)
    with pytest.raises(PyptoError, match=r"requires scale_a dataType DT_FP8E8M0"):
        pypto.scaled_mm(hf4_sa_a, hf4_sa_b, pypto.DT_FP16, hf4_sa, hf4_sb, b_trans=True, scale_b_trans=True)

    hf4_sb_a, hf4_sb_b, hf4_sb_sa, hf4_sb = _a8w4_operands(b_dtype=pypto.DT_HF4,
                                                            scale_b_dtype=pypto.DT_FP8E8M0)
    with pytest.raises(PyptoError, match=r"requires scale_b dataType DT_HF4_SCALE"):
        pypto.scaled_mm(hf4_sb_a, hf4_sb_b, pypto.DT_FP16, hf4_sb_sa, hf4_sb, b_trans=True, scale_b_trans=True)

    with pytest.raises(PyptoError, match=r"Unsupported out_dtype"):
        pypto.scaled_mm(mat_a, mat_b, pypto.DT_INT8, scale_a, scale_b, b_trans=True, scale_b_trans=True)

    with pytest.raises(PyptoError, match=r"does not support fixpipe relu"):
        pypto.scaled_mm(mat_a, mat_b, pypto.DT_FP16, scale_a, scale_b, b_trans=True, scale_b_trans=True,
                        extend_params={'relu_type': pypto.ReLuType.RELU})

    with npuarch("DAV_3510"):
        with pytest.raises(PyptoError, match=r"Unsupported input dtype combination"):
            pypto.scaled_mm(mat_a, mat_b, pypto.DT_FP16, scale_a, scale_b, b_trans=True, scale_b_trans=True)


def _a16w4_operands(a_dtype=pypto.DT_FP16, b_dtype=pypto.DT_FP4_E2M1, a_trans=False, a_nz=False,
                    scale_b_dtype=None, scale_b_trans=True, odd_inner=False):
    inner = 1 if b_dtype == pypto.DT_HF4 else 2
    scale_dtype = pypto.DT_HF4_SCALE if b_dtype == pypto.DT_HF4 else pypto.DT_FP8E8M0
    scale_b_dtype = scale_dtype if scale_b_dtype is None else scale_b_dtype
    k = 127 if odd_inner else MX_K
    scale_k = (k + 63) // 64
    mat_a = pypto.tensor((k, MX_M) if a_trans else (MX_M, k), a_dtype, "mat_a",
                         pypto.TileOpFormat.TILEOP_NZ if a_nz else pypto.TileOpFormat.TILEOP_ND)
    mat_b = pypto.tensor((MX_N, k), b_dtype, "mat_b")
    scale_b = pypto.tensor((MX_N, scale_k, inner) if scale_b_trans else (scale_k, MX_N, inner), scale_b_dtype,
                           "scale_b")
    return mat_a, mat_b, scale_b


@npuarch("DAV_9201")
def test_scaled_mm_a16w4():
    for a_dtype, b_dtype in ((pypto.DT_FP16, pypto.DT_FP4_E2M1), (pypto.DT_BF16, pypto.DT_HF4)):
        mat_a, mat_b, scale_b = _a16w4_operands(a_dtype=a_dtype, b_dtype=b_dtype)
        with pypto.function("SCALED_MM_A16W4", mat_a, mat_b):
            pypto.set_cube_tile_shapes(*_mx_tile_shapes())
            out = pypto.scaled_mm(mat_a, mat_b, a_dtype, None, scale_b, b_trans=True, scale_b_trans=True)
        assert out.shape == [MX_M, MX_N]


@npuarch("DAV_9201")
def test_scaled_mm_rejects_a16w4():
    mat_a, mat_b, scale_b = _a16w4_operands()

    # MXA16W4 没有 A 侧 scale：显式传入 scale_a 必须被拒绝。
    extra_scale_a = pypto.tensor((MX_M, (MX_K + 63) // 64, 2), pypto.DT_FP8E8M0, "scale_a")
    with pytest.raises(PyptoError, match=r"MXA16W4 does not take scale_a"):
        pypto.scaled_mm(mat_a, mat_b, pypto.DT_FP16, extra_scale_a, scale_b, b_trans=True, scale_b_trans=True)

    trans_a, trans_b, trans_sb = _a16w4_operands(a_trans=True)
    with pytest.raises(PyptoError, match=r"MXA16W4 only supports a_trans=False and b_trans=True"):
        pypto.scaled_mm(trans_a, trans_b, pypto.DT_FP16, None, trans_sb, a_trans=True, b_trans=True,
                        scale_b_trans=True)

    mismatch_a, mismatch_b, mismatch_sb = _a16w4_operands(scale_b_trans=False)
    with pytest.raises(PyptoError, match=r"MXA16W4 scale_b trans must match matrix trans"):
        pypto.scaled_mm(mismatch_a, mismatch_b, pypto.DT_FP16, None, mismatch_sb, b_trans=True,
                        scale_b_trans=False)

    nz_a, nz_b, nz_sb = _a16w4_operands(a_nz=True)
    with pytest.raises(PyptoError, match=r"MXA16W4 mat_a must use ND format"):
        pypto.scaled_mm(nz_a, nz_b, pypto.DT_FP16, None, nz_sb, b_trans=True, scale_b_trans=True)

    fp4_hf4_b_dtype = pypto.DT_FP4_E2M1
    fp4_hf4_a, fp4_hf4_b, fp4_hf4_sb = _a16w4_operands(b_dtype=fp4_hf4_b_dtype,
                                                       scale_b_dtype=pypto.DT_HF4_SCALE)
    with pytest.raises(PyptoError, match=r"MXA16W4 scale_b dataType must be DT_FP8E8M0"):
        pypto.scaled_mm(fp4_hf4_a, fp4_hf4_b, pypto.DT_FP16, None, fp4_hf4_sb, b_trans=True,
                        scale_b_trans=True)

    hf4_e8_a, hf4_e8_b, hf4_e8_sb = _a16w4_operands(b_dtype=pypto.DT_HF4,
                                                    scale_b_dtype=pypto.DT_FP8E8M0)
    with pytest.raises(PyptoError, match=r"MXA16W4 scale_b dataType must be DT_HF4_SCALE"):
        pypto.scaled_mm(hf4_e8_a, hf4_e8_b, pypto.DT_FP16, None, hf4_e8_sb, b_trans=True, scale_b_trans=True)

    with pytest.raises(PyptoError, match=r"MXA16W4 does not support fixpipe relu"):
        pypto.scaled_mm(mat_a, mat_b, pypto.DT_FP16, None, scale_b, b_trans=True, scale_b_trans=True,
                        extend_params={'relu_type': pypto.ReLuType.RELU})

    with npuarch("DAV_3510"):
        with pytest.raises(PyptoError, match=r"Unsupported input dtype combination"):
            pypto.scaled_mm(mat_a, mat_b, pypto.DT_FP16, None, scale_b, b_trans=True, scale_b_trans=True)


def _a16w4_batch_operands(batch_dims, a_dtype=pypto.DT_FP16, b_dtype=pypto.DT_FP4_E2M1, scale_batch_dims=None):
    inner = 1 if b_dtype == pypto.DT_HF4 else 2
    scale_dtype = pypto.DT_HF4_SCALE if b_dtype == pypto.DT_HF4 else pypto.DT_FP8E8M0
    scale_k = (MX_K + 63) // 64
    scale_batch_dims = batch_dims if scale_batch_dims is None else scale_batch_dims
    mat_a = pypto.tensor((*batch_dims, MX_M, MX_K), a_dtype, "mat_a")
    mat_b = pypto.tensor((*batch_dims, MX_N, MX_K), b_dtype, "mat_b")
    scale_b = pypto.tensor((*scale_batch_dims, MX_N, scale_k, inner), scale_dtype, "scale_b")
    return mat_a, mat_b, scale_b


@npuarch("DAV_9201")
@pytest.mark.parametrize(
    "batch_dims,a_dtype,b_dtype",
    [
        ((2,), pypto.DT_FP16, pypto.DT_FP4_E2M1),
        ((2, 3), pypto.DT_BF16, pypto.DT_HF4),
    ],
)
def test_scaled_mm_a16w4_batch(batch_dims, a_dtype, b_dtype):
    mat_a, mat_b, scale_b = _a16w4_batch_operands(batch_dims, a_dtype=a_dtype, b_dtype=b_dtype)
    with pypto.function("SCALED_MM_A16W4_BATCH", mat_a, mat_b):
        pypto.set_cube_tile_shapes(*_mx_tile_shapes())
        out = pypto.scaled_mm(mat_a, mat_b, a_dtype, None, scale_b, b_trans=True, scale_b_trans=True)
    assert out.shape == [*batch_dims, MX_M, MX_N]


@npuarch("DAV_9201")
@pytest.mark.parametrize(
    "batch_dims,scale_batch_dims,bad_axis",
    [
        ((2,), (1,), 0),
        ((2, 3), (2, 2), 1),
    ],
)
def test_scaled_mm_rejects_a16w4_batch_mismatch(batch_dims, scale_batch_dims, bad_axis):
    mat_a, mat_b, scale_b = _a16w4_batch_operands(batch_dims, scale_batch_dims=scale_batch_dims)
    with pytest.raises(PyptoError, match=rf"Scale batch dimension mismatch at axis {bad_axis}"):
        pypto.scaled_mm(mat_a, mat_b, pypto.DT_FP16, None, scale_b, b_trans=True, scale_b_trans=True)
