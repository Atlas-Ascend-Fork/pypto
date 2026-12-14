#!/usr/bin/python3
# coding=utf-8
# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

import math

from ml_dtypes import bfloat16
import numpy as np

# ============================================================
#  Input generation
# ============================================================

def make_bf16_matrix(valid_m, valid_n, group_axis="row"):
    # A fresh generator per call keeps the data independent of earlier calls.
    rng = np.random.default_rng(19)
    total = valid_m * valid_n
    base = rng.uniform(-1.0, 1.0, size=total).astype(np.float32)
    scales = np.ones(total, dtype=np.float32)
    for g in range((total + 63) // 64):
        s, e = g * 64, min(g * 64 + 64, total)
        scales[s:e] = rng.uniform(0.5, 10.0)
    if group_axis == "col":
        values_t = base.reshape(valid_n, valid_m) * scales.reshape(valid_n, valid_m)
        return values_t.T.astype(bfloat16)
    return (base * scales).reshape(valid_m, valid_n).astype(bfloat16)


# ============================================================
#  HiF4 code conversion (E6M2 scale exponent, E1M2 value code)
# ============================================================

E1M2_VALUES = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75], dtype=np.float32)

GP4_SIZE = 4

GP8_SIZE = 8

GP64_SIZE = 64

def pack_fp4_codes(fp4_codes_1d):
    flat = np.asarray(fp4_codes_1d, dtype=np.uint8)
    out = bytearray()
    for i in range(0, len(flat), 2):
        out.append(int(flat[i]) | (int(flat[i + 1]) << 4))
    return bytes(out)


def _round_bf16(x):
    return x.astype(np.float32).astype(bfloat16).astype(np.float32)


def encode_e6m2(mag_flat):
    ma = np.abs(mag_flat).astype(np.float32).astype(bfloat16).astype(np.float32)
    recp_7 = np.float32(1.0 / 7.0).astype(bfloat16).astype(np.float32)
    e6m2_codes = np.zeros(len(ma), dtype=np.uint8)
    for i, v in enumerate(ma):
        if v == 0.0:
            continue
        sf = (v * recp_7).astype(bfloat16).astype(np.float32)
        if sf == 0.0:
            continue
        exp_raw = int(math.floor(math.log2(sf)))
        exp_raw = max(-48, min(exp_raw, 15))
        biased_exp = exp_raw + 48
        mantissa_frac = sf / (2.0**exp_raw)
        mant_real = (mantissa_frac - 1.0) * 4
        mant_bits = int(round(mant_real))
        if mant_bits >= 4:
            mant_bits = 0
            biased_exp += 1
        if biased_exp > 63 or (biased_exp == 63 and mant_bits == 3):
            biased_exp = 63
            mant_bits = 2
        e6m2_codes[i] = (biased_exp << 2) | mant_bits
    return e6m2_codes


def decode_e6m2(codes):
    values = np.zeros(len(codes), dtype=np.float64)
    for i, c in enumerate(codes):
        exp = int((c >> 2) & 0x3F)
        mant = int(c & 0x03)
        if exp == 0 and mant == 0:
            continue
        values[i] = (1.0 + mant * 0.25) * (2.0 ** (exp - 48))
    return values


def e6m2_reciprocal_bf16(codes):
    values = decode_e6m2(codes)
    with np.errstate(divide="ignore"):
        reciprocals = np.where(values > 0, 1.0 / values, 0.0)
    return reciprocals.astype(np.float32).astype(bfloat16)


def encode_e1m2(scaled_flat):
    values = np.asarray(scaled_flat, dtype=np.float32)
    sign = (values < 0).astype(np.uint8)
    mag = np.abs(values)
    codes = np.zeros(len(values), dtype=np.uint8)
    for i, m in enumerate(mag):
        diffs = np.abs(E1M2_VALUES - m)
        min_diff = diffs.min()
        candidates = np.where(diffs == min_diff)[0]
        if len(candidates) == 1:
            best = int(candidates[0])
        else:
            c0, c1 = int(candidates[0]), int(candidates[1])
            best = c0 if c0 % 2 == 0 else c1
        codes[i] = (sign[i] << 3) | best
    return codes


def decode_e1m2(codes, scale_per_elem):
    sign = (codes >> 3) & 1
    mag_code = codes & 0x07
    mag = E1M2_VALUES[mag_code]
    values = np.where(sign == 1, -mag, mag)
    return (values / scale_per_elem).astype(np.float32).astype(bfloat16)


# ============================================================
#  HiF4 quantization reference
# ============================================================

def quantize_hif4(input_bf16):
    src = input_bf16.astype(np.float32).ravel()
    abs_src = _round_bf16(np.abs(src))
    mc = _round_bf16(abs_src.reshape(-1, GP4_SIZE).max(axis=1))
    mb = _round_bf16(abs_src.reshape(-1, GP8_SIZE).max(axis=1))
    ma = _round_bf16(abs_src.reshape(-1, GP64_SIZE).max(axis=1))

    ea_codes = encode_e6m2(ma)
    ea_rec = e6m2_reciprocal_bf16(ea_codes)
    ea_rec_f32 = ea_rec.astype(np.float32)

    ea_rec_per8 = np.repeat(ea_rec_f32, GP64_SIZE // GP8_SIZE)
    eb_tmp = _round_bf16(mb * ea_rec_per8)
    eb_bits = (eb_tmp >= 4.0).astype(np.uint8)
    eb_rec = np.where(eb_bits == 1, 0.5, 1.0)

    ea_rec_per4 = np.repeat(ea_rec_f32, GP64_SIZE // GP4_SIZE)
    eb_rec_per4 = np.repeat(eb_rec, GP8_SIZE // GP4_SIZE)
    ec_tmp_0 = _round_bf16(mc * ea_rec_per4)
    ec_tmp_1 = _round_bf16(ec_tmp_0 * eb_rec_per4)
    ec_bits = (ec_tmp_1 >= 2.0).astype(np.uint8)
    ec_rec = np.where(ec_bits == 1, 0.5, 1.0)

    ebc_rec = _round_bf16(eb_rec_per4 * ec_rec)
    scale = _round_bf16(ea_rec_per4 * ebc_rec)

    scale_per_elem = np.repeat(scale, GP4_SIZE)
    scaled_src = _round_bf16(src * scale_per_elem)
    fp4_codes = encode_e1m2(scaled_src)
    dequant = decode_e1m2(fp4_codes, scale_per_elem).astype(bfloat16)
    return {"ea": ea_codes, "eb": eb_bits, "ec": ec_bits, "fp4_codes": fp4_codes, "dequant": dequant}


def dequantize_hif4(bf16_mat):
    quant = quantize_hif4(bf16_mat)
    fp4_codes = quant["fp4_codes"]
    n = bf16_mat.size
    ea_vals = decode_e6m2(quant["ea"]).astype(np.float32)
    ea_per_elem = np.repeat(ea_vals, GP64_SIZE)[:n]
    eb_per_elem = np.repeat(quant["eb"], GP8_SIZE)[:n]
    eb_factor = np.where(eb_per_elem == 1, 2.0, 1.0).astype(np.float32)
    ec_per_elem = np.repeat(quant["ec"], GP4_SIZE)[:n]
    ec_factor = np.where(ec_per_elem == 1, 2.0, 1.0).astype(np.float32)
    sign = (fp4_codes >> 3) & 1
    mag_code = fp4_codes & 0x07
    mag = E1M2_VALUES[mag_code].astype(np.float32)
    fp4_vals = np.where(sign == 1, -mag, mag)
    dequant = (fp4_vals * ea_per_elem).astype(bfloat16).astype(np.float32)
    dequant = (dequant * eb_factor).astype(bfloat16).astype(np.float32)
    dequant = (dequant * ec_factor).astype(bfloat16).astype(np.float32)
    return dequant.reshape(bf16_mat.shape).astype(bfloat16)


# ============================================================
#  HiF4 scale packing (ND / DN words, ZZ / NN patch layout)
# ============================================================

def pack_bits_lsb(bits):
    n_bytes = (len(bits) + 7) // 8
    packed = np.zeros(n_bytes, dtype=np.uint8)
    for i in range(len(bits)):
        if bits[i]:
            packed[i // 8] |= 1 << (i % 8)
    return packed


def _pack_scale_word(ea, eb, ec):
    """Pack one HiF4 scale group into a little-endian b32 word.

    Bit layout: [e1_16:e1_16:e6m2:e1_8], i.e. e6m2 occupies bits [7:0], e1_8
    occupies bits [15:8], and the two e1_16 bytes occupy bits [31:16].
    """
    return ((int(ec[1]) & 0xFF) << 24) | ((int(ec[0]) & 0xFF) << 16) | ((int(eb) & 0xFF) << 8) | (int(ea) & 0xFF)


def _pack_scale_nd(ea, eb, ec, rows, cols):
    """Build an [rows, cols] HIF4_SCALE_ND GM tensor of packed b32 scale words."""
    k_groups = cols // 64
    expected = rows * k_groups
    if len(ea) < expected:
        raise ValueError(f"expected {expected} HiF4 scale groups, got {len(ea)}")
    out = np.empty((rows, k_groups), dtype="<u4")
    for idx in range(expected):
        out.flat[idx] = _pack_scale_word(ea[idx], eb[idx], ec[idx * 2:idx * 2 + 2])
    return out


def _pack_scale_dn(ea, eb, ec, rows, cols):
    """Build a [cols, rows] row-major buffer, which is the DN view of [rows, cols]."""
    return _pack_scale_nd(ea, eb, ec, cols, rows)


def _pack_scale_patch(ea, eb, ec, rows, cols):
    row_fractals = rows // 16
    k_groups = cols // 64
    out = np.zeros(row_fractals * k_groups * 64, dtype=np.uint8)
    view = out.reshape(row_fractals, k_groups, 2, 16, 2)
    for rf in range(row_fractals):
        for kg in range(k_groups):
            for r in range(16):
                g_lin = (rf * 16 + r) * k_groups + kg
                view[rf, kg, 0, r, 0] = ea[g_lin]
                view[rf, kg, 0, r, 1] = eb[g_lin]
                view[rf, kg, 1, r, 0] = ec[g_lin * 2]
                view[rf, kg, 1, r, 1] = ec[g_lin * 2 + 1]
    return out.tobytes()


def build_scale_a_zz(a_bf16):
    valid_m, valid_k = a_bf16.shape
    quant = quantize_hif4(a_bf16)
    eb_packed = pack_bits_lsb(quant["eb"])
    ec_packed = pack_bits_lsb(quant["ec"])
    return _pack_scale_patch(quant["ea"], eb_packed, ec_packed, valid_m, valid_k)


def build_scale_b_nn(b_bf16):
    valid_k, valid_n = b_bf16.shape
    b_t = b_bf16.T.copy()
    quant = quantize_hif4(b_t)
    eb_packed = pack_bits_lsb(quant["eb"])
    ec_packed = pack_bits_lsb(quant["ec"])
    return _pack_scale_patch(quant["ea"], eb_packed, ec_packed, valid_n, valid_k)


def build_scale_a_nd(a_bf16):
    valid_m, valid_k = a_bf16.shape
    quant = quantize_hif4(a_bf16)
    eb_packed = pack_bits_lsb(quant["eb"])
    ec_packed = pack_bits_lsb(quant["ec"])
    return _pack_scale_nd(quant["ea"], eb_packed, ec_packed, valid_m, valid_k)


def build_scale_b_dn(b_bf16):
    valid_k, valid_n = b_bf16.shape
    b_t = b_bf16.T.copy()
    quant = quantize_hif4(b_t)
    eb_packed = pack_bits_lsb(quant["eb"])
    ec_packed = pack_bits_lsb(quant["ec"])
    return _pack_scale_dn(quant["ea"], eb_packed, ec_packed, valid_n, valid_k)


# ============================================================
#  Quantize entry points used by the ST
# ============================================================

def quantize_hif4_a(a_bf16):
    quant = quantize_hif4(a_bf16)
    fp4_data = pack_fp4_codes(quant["fp4_codes"])
    scale_bytes = build_scale_a_zz(a_bf16)
    return fp4_data, scale_bytes


def quantize_hif4_b(b_bf16):
    b_t = b_bf16.T.copy()
    quant = quantize_hif4(b_t)
    fp4_codes = quant["fp4_codes"].reshape(b_t.shape).T.copy()
    fp4_data = pack_fp4_codes(fp4_codes.ravel())
    scale_bytes = build_scale_b_nn(b_bf16)
    return fp4_data, scale_bytes


def quantize_hif4_a_nd(a_bf16):
    quant = quantize_hif4(a_bf16)
    fp4_data = pack_fp4_codes(quant["fp4_codes"])
    scale_data = build_scale_a_nd(a_bf16)
    return fp4_data, scale_data


def quantize_hif4_b_dn(b_bf16):
    b_t = b_bf16.T.copy()
    quant = quantize_hif4(b_t)
    fp4_codes = quant["fp4_codes"].reshape(b_t.shape).T.copy()
    fp4_data = pack_fp4_codes(fp4_codes.ravel())
    scale_data = build_scale_b_dn(b_bf16)
    return fp4_data, scale_data
