# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""9201 low-precision device ST with independent references on defined input domains.

E6M2 finite-code and RINT references use the 9201 report's bias-48 unsigned
format. ReciprocalCast additionally checks its reported BF16-RINT reference
using integer arithmetic. Original pages, special values and any approximation
allowance still need confirmation; a failed reference must not be weakened.
"""

from functools import lru_cache
import os

import numpy as np
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
import pytest
import torch

pytestmark = pytest.mark.soc("960")


@pytest.fixture(scope="module")
def device():
    import torch_npu  # noqa: F401
    index = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    torch.npu.set_device(index)
    return f"npu:{index}"


def _assert_bf16_bits(actual, expected):
    torch.testing.assert_close(actual.cpu().contiguous().view(torch.int16),
                               expected.contiguous().view(torch.int16), rtol=0, atol=0)


@lru_cache(maxsize=None)
def _e6m2_control_flow_kernel():
    @pl.vector_function
    def body(tx, ty, iterations):
        p = vf.create_mask(dtype=pl.DT_BF16)
        src = vf.load_align(tx, 0)
        x = vf.astype(src, p, dtype=pl.DT_FP8E6M2)
        for i in pl.range(iterations):
            b = vf.astype_reciprocal(x, p, dtype=pl.DT_BF16)
            x = vf.astype(b, p, dtype=pl.DT_FP8E6M2)
        if iterations > 0:
            raw = vf.bit_cast(x, dtype=pl.DT_UINT8)
            x = vf.bit_cast(raw, dtype=pl.DT_FP8E6M2)
        else:
            x = vf.astype(src, p, dtype=pl.DT_FP8E6M2)
        result = vf.astype(x, p, dtype=pl.DT_BF16)
        vf.store_align(ty, result, p)

    @pl.jit(auto_mutex=True)
    def kernel(x: pl.Tensor[[1, 128], pl.DT_BF16], y: pl.Tensor[[1, 128], pl.DT_BF16],
               iterations: pl.DT_INT32):
        tt = pl.TileType(shape=[1, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
        gx = pl.make_tile_group(type=tt, addrs=[0], mutex_ids=[0])
        gy = pl.make_tile_group(type=tt, addrs=[512], mutex_ids=[1])
        with pl.section_vector():
            src = gx.next()
            dst = gy.next()
            pl.load(src, x, [0, 0])
            body(src, dst, iterations)
            pl.store(y, dst, [0, 0])
    return kernel


@pytest.mark.parametrize("iterations", [0, 3], ids=["zero_trip", "loop_and_phi"])
def test_a6_e6m2_control_flow(iterations, device):
    # Powers of two and their reciprocals are exact in E6M2 and BF16. No tolerance
    # or special-value assumptions: an odd number of reciprocals inverts each lane.
    source = torch.tensor([0.25, 0.5, 2.0, 4.0], dtype=torch.bfloat16).repeat(32).reshape(1, 128)
    expected = source if iterations == 0 else torch.tensor(
        [4.0, 2.0, 0.5, 0.25], dtype=torch.bfloat16).repeat(32).reshape(1, 128)
    out = torch.full((1, 128), -7.0, dtype=torch.bfloat16, device=device)
    _e6m2_control_flow_kernel()[None, 1](source.to(device), out, iterations)
    torch.npu.synchronize()
    _assert_bf16_bits(out, expected)


@lru_cache(maxsize=None)
def _round_odd_kernel(layout, merging):
    @pl.vector_function
    def body(tx, ty, count):
        p = vf.update_mask(count, dtype=pl.DT_FP32)
        all_p = vf.create_mask(dtype=pl.DT_BF16)
        src = vf.load_align(tx, 0)
        if merging:
            old = vf.load_align(ty, 0)
            r = vf.astype(src, p, dtype=pl.DT_BF16, layout=layout,
                                round_mode=pl.VFRoundMode.CAST_ODD, dst=old, mode=pl.MergeMode.MERGING)
        else:
            r = vf.astype(src, p, dtype=pl.DT_BF16, layout=layout, round_mode=pl.VFRoundMode.CAST_ODD)
        vf.store_align(ty, r, all_p)

    @pl.jit(auto_mutex=True)
    def kernel(x: pl.Tensor[[1, 64], pl.DT_FP32], y: pl.Tensor[[1, 128], pl.DT_BF16], count: pl.DT_INT64):
        ft = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        bt = pl.TileType(shape=[1, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
        gx = pl.make_tile_group(type=ft, addrs=[0], mutex_ids=[0])
        gy = pl.make_tile_group(type=bt, addrs=[512], mutex_ids=[1])
        with pl.section_vector():
            src = gx.next()
            dst = gy.next()
            pl.load(src, x, [0, 0])
            pl.load(dst, y, [0, 0])
            body(src, dst, count)
            pl.store(y, dst, [0, 0])
    return kernel


@pytest.mark.parametrize("layout", [pl.CastLayout.ZERO, pl.CastLayout.ONE], ids=["even", "odd"])
@pytest.mark.parametrize("merging", [False, True], ids=["zero", "merge"])
def test_a6_bf16_round_odd_bits(layout, merging, device):
    bits = np.tile(np.array([0x3F800000, 0x3F800001, 0x3F807FFF, 0x3F808000,
                            0x3F810000, 0x3F810001, 0xBF800001, 0x40000000], dtype=np.uint32), 8)
    source = torch.from_numpy(bits.view(np.float32).copy()).reshape(1, 64).to(device)
    # Finite normal values only: keep high bits and jam any discarded nonzero bits.
    rounded = ((bits >> 16) | ((bits & 0xFFFF) != 0)).astype(np.uint16)
    part = 0 if layout == pl.CastLayout.ZERO else 1
    old = -torch.arange(1, 129).reshape(1, 128).to(torch.bfloat16)
    for count in (0, 1, 17, 64):
        expected = old.clone() if merging else torch.zeros_like(old)
        codes = expected.view(torch.int16).numpy().view(np.uint16)
        codes[0, 2*np.arange(count)+part] = rounded[:count]
        out = old.to(device)
        _round_odd_kernel(layout, merging)[None, 1](source, out, count)
        torch.npu.synchronize()
        _assert_bf16_bits(out, expected)


@lru_cache(maxsize=None)
def _fp8_narrow_kernel(src_name, dst_name, layout, merging, round_mode, saturate):
    src_dtype = pl.DT_FP16 if src_name == "fp16" else pl.DT_BF16
    dst_dtype = {"e4m3": pl.DT_FP8E4M3FN, "e5m2": pl.DT_FP8E5M2, "e8m0": pl.DT_FP8E8M0,
                 "e6m2": pl.DT_FP8E6M2}[dst_name]

    @pl.vector_function
    def body(tx, ty, count):
        p = vf.update_mask(count, dtype=src_dtype)
        all_p = vf.create_mask(dtype=pl.DT_UINT8)
        src = vf.load_align(tx, 0)
        if merging:
            old = vf.load_align(ty, 0, dtype=dst_dtype)
            r = vf.astype(src, p, dtype=dst_dtype, layout=layout,
                                round_mode=round_mode, saturate=saturate, dst=old, mode=pl.MergeMode.MERGING)
        else:
            r = vf.astype(src, p, dtype=dst_dtype, layout=layout, round_mode=round_mode, saturate=saturate)
        raw = vf.bit_cast(r, dtype=pl.DT_UINT8)
        vf.store_align(ty, raw, all_p)

    @pl.jit(auto_mutex=True)
    def kernel(x: pl.Tensor[[1, 128], src_dtype], y: pl.Tensor[[1, 256], pl.DT_UINT8], count: pl.DT_INT64):
        st = pl.TileType(shape=[1, 128], dtype=src_dtype, target_memory=pl.MemorySpace.Vec)
        ut = pl.TileType(shape=[1, 256], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec)
        gx = pl.make_tile_group(type=st, addrs=[0], mutex_ids=[0])
        gy = pl.make_tile_group(type=ut, addrs=[512], mutex_ids=[1])
        with pl.section_vector():
            src = gx.next()
            dst = gy.next()
            pl.load(src, x, [0, 0])
            pl.load(dst, y, [0, 0])
            body(src, dst, count)
            pl.store(y, dst, [0, 0])
    return kernel


@pytest.mark.parametrize("src_name", ["fp16", "bf16"])
@pytest.mark.parametrize("dst_name", ["e4m3", "e5m2"])
@pytest.mark.parametrize("layout", [pl.CastLayout.ZERO, pl.CastLayout.ONE], ids=["even", "odd"])
@pytest.mark.parametrize("merging", [False, True], ids=["zero", "merge"])
def test_a6_fp8_rint_codes(src_name, dst_name, layout, merging, device):
    # Finite normal values and RNE ties; independent IEEE codes, no torch FP8 dependency.
    ties = [1.0625, 1.1875, -1.0625, -1.1875] if dst_name == "e4m3" else [1.125, 1.375, -1.125, -1.375]
    values = torch.tensor([-2, -1, -0.0, 0, 0.5, 1, 1.5, 2, 3] + ties).repeat(10)[:128].reshape(1, 128)
    table = {"e4m3": [0xC0, 0xB8, 0x80, 0, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x38, 0x3A, 0xB8, 0xBA],
             "e5m2": [0xC0, 0xBC, 0x80, 0, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x3C, 0x3E, 0xBC, 0xBE]}[dst_name]
    encoded = torch.tensor(table, dtype=torch.uint8).repeat(10)[:128]
    torch_dtype = torch.float16 if src_name == "fp16" else torch.bfloat16
    source = values.to(torch_dtype).to(device)
    part = 0 if layout == pl.CastLayout.ZERO else 1
    old_code = 0x38 if dst_name == "e4m3" else 0x3C  # valid +1, not an arbitrary NaN code
    kernel = _fp8_narrow_kernel(src_name, dst_name, layout, merging, pl.VFRoundMode.CAST_RINT, pl.SaturateMode.OFF)
    for count in (0, 1, 17, 128):
        out = torch.full((1, 256), old_code, dtype=torch.uint8, device=device)
        expected = torch.full((1, 256), old_code if merging else 0, dtype=torch.uint8)
        expected[0, 2*torch.arange(count)+part] = encoded[:count]
        kernel[None, 1](source, out, count)
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("layout", [pl.CastLayout.ZERO, pl.CastLayout.ONE], ids=["even", "odd"])
@pytest.mark.parametrize("round_mode", [pl.VFRoundMode.CAST_CEIL, pl.VFRoundMode.CAST_TRUNC], ids=["ceil", "trunc"])
@pytest.mark.parametrize("saturate", [pl.SaturateMode.OFF, pl.SaturateMode.ON], ids=["off", "on"])
def test_a6_e8m0_positive_rounding(layout, round_mode, saturate, device):
    values = torch.tensor([0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16],
                          dtype=torch.bfloat16).repeat(11)[:128].reshape(1, 128)
    codes = ([125, 126, 127, 127, 128, 128, 129, 129, 130, 130, 131, 131]
             if round_mode == pl.VFRoundMode.CAST_CEIL else
             [125, 126, 126, 127, 127, 128, 128, 129, 129, 130, 130, 131])
    encoded = torch.tensor(codes, dtype=torch.uint8).repeat(11)[:128]
    part = 0 if layout == pl.CastLayout.ZERO else 1
    kernel = _fp8_narrow_kernel("bf16", "e8m0", layout, False, round_mode, saturate)
    for count in (0, 1, 17, 128):
        expected = torch.zeros((1, 256), dtype=torch.uint8)
        expected[0, 2*torch.arange(count)+part] = encoded[:count]
        out = torch.full((1, 256), 127, dtype=torch.uint8, device=device)
        kernel[None, 1](values.to(device), out, count)
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@lru_cache(maxsize=None)
def _fp8_widen_kernel(layout, src_name, reciprocal=False):
    src_dtype = pl.DT_FP8E8M0 if src_name == "e8m0" else pl.DT_FP8E6M2
    @pl.vector_function
    def body(tx, ty, count):
        p = vf.update_mask(count, dtype=pl.DT_UINT8)
        all_p = vf.create_mask(dtype=pl.DT_BF16)
        raw = vf.load_align(tx, 0)
        src = vf.bit_cast(raw, dtype=src_dtype)
        if reciprocal:
            r = vf.astype_reciprocal(src, p, dtype=pl.DT_BF16, layout=layout)
        else:
            r = vf.astype(src, p, dtype=pl.DT_BF16, layout=layout)
        vf.store_align(ty, r, all_p)

    @pl.jit(auto_mutex=True)
    def kernel(x: pl.Tensor[[1, 256], pl.DT_UINT8], y: pl.Tensor[[1, 128], pl.DT_BF16], count: pl.DT_INT64):
        ut = pl.TileType(shape=[1, 256], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec)
        bt = pl.TileType(shape=[1, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
        gx = pl.make_tile_group(type=ut, addrs=[0], mutex_ids=[0])
        gy = pl.make_tile_group(type=bt, addrs=[512], mutex_ids=[1])
        with pl.section_vector():
            src = gx.next()
            dst = gy.next()
            pl.load(src, x, [0, 0])
            body(src, dst, count)
            pl.store(y, dst, [0, 0])
    return kernel


@pytest.mark.parametrize("layout", [pl.CastLayout.ZERO, pl.CastLayout.ONE], ids=["even", "odd"])
def test_a6_e8m0_independent_widen(layout, device):
    raw = torch.tensor([125, 128, 126, 129, 127, 130], dtype=torch.uint8).repeat(43)[:256].reshape(1, 256)
    part = 0 if layout == pl.CastLayout.ZERO else 1
    selected = torch.arange(128)*2 + part
    values = torch.pow(2.0, raw.reshape(-1)[selected].float()-127).to(torch.bfloat16)
    for count in (0, 1, 17, 256):
        expected = torch.where(selected < count, values, torch.zeros_like(values)).reshape(1, 128)
        out = torch.full((1, 128), -123, dtype=torch.bfloat16, device=device)
        _fp8_widen_kernel(layout, "e8m0")[None, 1](raw.to(device), out, count)
        torch.npu.synchronize()
        _assert_bf16_bits(out, expected)


@lru_cache(maxsize=None)
def _half_exp_kernel(layout, inferred):
    @pl.vector_function
    def body(ta, tb, td, count):
        p = vf.update_mask(count, dtype=pl.DT_FP16)
        all_p = vf.create_mask(dtype=pl.DT_FP16)
        a = vf.load_align(ta, 0)
        b = vf.load_align(tb, 0)
        if inferred:
            r = vf.exp_sub(a, b, p, layout=layout)
        else:
            r = vf.exp_sub(a, b, p, dtype=pl.DT_FP16, layout=layout)
        vf.store_align(td, r, all_p)

    @pl.jit(auto_mutex=True)
    def kernel(x: pl.Tensor[[2, 128], pl.DT_FP16], y: pl.Tensor[[1, 128], pl.DT_FP16], count: pl.DT_INT64):
        tt = pl.TileType(shape=[1, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
        ag = pl.make_tile_group(type=tt, addrs=[0], mutex_ids=[0])
        bg = pl.make_tile_group(type=tt, addrs=[512], mutex_ids=[1])
        dg = pl.make_tile_group(type=tt, addrs=[1024], mutex_ids=[2])
        with pl.section_vector():
            a = ag.next()
            b = bg.next()
            dst = dg.next()
            pl.load(a, x, [0, 0])
            pl.load(b, x, [1, 0])
            body(a, b, dst, count)
            pl.store(y, dst, [0, 0])
    return kernel


@pytest.mark.parametrize("layout", [pl.CastLayout.ZERO, pl.CastLayout.ONE], ids=["zero", "one"])
@pytest.mark.parametrize("inferred", [False, True], ids=["explicit", "inferred"])
def test_a6_half_exp_sub_function(layout, inferred, device):
    a = torch.tensor([2, 1, 0], dtype=torch.float16).repeat(43)[:128]
    b = torch.tensor([1, 2, 0], dtype=torch.float16).repeat(43)[:128]
    source = torch.stack((a, b)).to(device)
    for count in (0, 1, 17, 128):
        out = torch.full((1, 128), -123, dtype=torch.float16, device=device)
        _half_exp_kernel(layout, inferred)[None, 1](source, out, count)
        torch.npu.synchronize()
        actual = out.cpu().reshape(-1)
        torch.testing.assert_close(actual[count:], torch.zeros(128-count, dtype=torch.float16), rtol=0, atol=0)
        delta = a[:count]-b[:count]
        exact = actual[:count][delta == 0]
        torch.testing.assert_close(exact, torch.ones_like(exact), rtol=0, atol=0)
        # Functional bounds distinguish exp(a-b), reversed subtraction and exp(a)-exp(b).
        # These bounds intentionally make no claim about the instruction's formal accuracy.
        positive = actual[:count][delta > 0]
        negative = actual[:count][delta < 0]
        assert torch.all((positive > 2) & (positive < 3))
        assert torch.all((negative > 1/3) & (negative < 1/2))


@pytest.mark.parametrize("layout", [pl.CastLayout.ZERO, pl.CastLayout.ONE], ids=["even", "odd"])
def test_a6_e6m2_exact_power_roundtrip(layout, device):
    source = torch.tensor([1, 2, 4, 0.5], dtype=torch.bfloat16).repeat(32).reshape(1, 128)
    raw = torch.full((1, 256), 0, dtype=torch.uint8, device=device)
    out = torch.full_like(source, -123, device=device)
    encode = _fp8_narrow_kernel("bf16", "e6m2", layout, False, pl.VFRoundMode.CAST_RINT, pl.SaturateMode.OFF)
    encode[None, 1](source.to(device), raw, 128)
    # A separate launch tests uint8 GM/UB load, E6M2 bit_cast and the widening path.
    _fp8_widen_kernel(layout, "e6m2")[None, 1](raw, out, 256)
    torch.npu.synchronize()
    _assert_bf16_bits(out, source)


@pytest.mark.parametrize("layout", [pl.CastLayout.ZERO, pl.CastLayout.ONE], ids=["even", "odd"])
def test_a6_astype_reciprocal_empty_mask(layout, device):
    source = torch.ones((1, 128), dtype=torch.bfloat16, device=device)
    raw = torch.empty((1, 256), dtype=torch.uint8, device=device)
    out = torch.full_like(source, -123)
    encode = _fp8_narrow_kernel("bf16", "e6m2", layout, False, pl.VFRoundMode.CAST_RINT, pl.SaturateMode.OFF)
    encode[None, 1](source, raw, 128)
    _fp8_widen_kernel(layout, "e6m2", reciprocal=True)[None, 1](raw, out, 0)
    torch.npu.synchronize()
    _assert_bf16_bits(out, torch.zeros((1, 128), dtype=torch.bfloat16))


def _e6m2_finite_bf16(codes):
    """Independent finite encoding: (1+M/4)*2**(E-48), code 255 excluded."""
    codes = codes.to(torch.int64)
    assert torch.all((codes >= 0) & (codes < 255))
    bits = ((codes // 4 + 79) << 7) | ((codes % 4) << 5)
    return bits.to(torch.int16).view(torch.bfloat16)


def _e6m2_reciprocal_bf16(codes):
    """Exact rational reciprocal rounded to nearest-even BF16, no tolerance."""
    bits = []
    for code in codes.reshape(-1).tolist():
        assert 0 <= code < 255
        exponent, mantissa = divmod(code, 4)
        # Normalize 1 / ((4+M)*2**(E-50)) to a BF16 significand.
        shift = 9 if mantissa == 0 else 10
        target_exponent = (48 if mantissa == 0 else 47) - exponent
        quotient, remainder = divmod(1 << shift, 4+mantissa)
        twice = 2*remainder
        rounded = quotient + int(twice > 4+mantissa or (twice == 4+mantissa and quotient % 2 == 1))
        bits.append(((target_exponent+127) << 7) | (rounded-128))
    return torch.tensor(bits, dtype=torch.int16).view(torch.bfloat16).reshape(codes.shape)


@pytest.mark.parametrize("layout", [pl.CastLayout.ZERO, pl.CastLayout.ONE], ids=["even", "odd"])
def test_a6_e6m2_independent_widen(layout, device):
    # All 255 finite codes, including code 0 = 2**-48 (not numeric zero).
    raw = torch.cat((torch.arange(255, dtype=torch.uint8), torch.zeros(1, dtype=torch.uint8)))
    part = 0 if layout == pl.CastLayout.ZERO else 1
    selected = 2*torch.arange(128)+part
    values = _e6m2_finite_bf16(raw[selected])
    for count in (0, 1, 17, 256):
        expected = torch.where(selected < count, values, torch.zeros_like(values)).reshape(1, 128)
        out = torch.full((1, 128), -123, dtype=torch.bfloat16, device=device)
        _fp8_widen_kernel(layout, "e6m2")[None, 1](raw.reshape(1, 256).to(device), out, count)
        torch.npu.synchronize()
        _assert_bf16_bits(out, expected)


@pytest.mark.parametrize("layout", [pl.CastLayout.ZERO, pl.CastLayout.ONE], ids=["even", "odd"])
def test_a6_e6m2_rint_codes(layout, device):
    codes = torch.arange(255, dtype=torch.int64)
    levels = _e6m2_finite_bf16(codes)
    midpoints = ((levels[:-1].double()+levels[1:].double())/2).to(torch.bfloat16)
    below = torch.nextafter(midpoints, torch.full_like(midpoints, -float("inf")))
    above = torch.nextafter(midpoints, torch.full_like(midpoints, float("inf")))
    source = torch.cat((levels, below, midpoints, above))
    lower = codes[:-1]
    ties = lower+(lower % 2)  # nearest-even target significand at every midpoint
    encoded = torch.cat((codes, lower, ties, lower+1)).to(torch.uint8)
    part = 0 if layout == pl.CastLayout.ZERO else 1
    kernel = _fp8_narrow_kernel("bf16", "e6m2", layout, False,
                                pl.VFRoundMode.CAST_RINT, pl.SaturateMode.OFF)
    for start in range(0, source.numel(), 128):
        indices = (start+torch.arange(128)) % source.numel()
        values = source[indices].reshape(1, 128).to(device)
        for count in (0, 1, 17, 128):
            expected = torch.zeros((1, 256), dtype=torch.uint8)
            expected[0, 2*torch.arange(count)+part] = encoded[indices[:count]]
            out = torch.full((1, 256), 0xFF, dtype=torch.uint8, device=device)
            kernel[None, 1](values, out, count)
            torch.npu.synchronize()
            # ZEROING checks raw zero bits; E6M2 itself has no numeric zero.
            torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("layout", [pl.CastLayout.ZERO, pl.CastLayout.ONE], ids=["even", "odd"])
def test_a6_astype_reciprocal_normal_reference(layout, device):
    raw = torch.cat((torch.arange(255, dtype=torch.uint8), torch.zeros(1, dtype=torch.uint8)))
    part = 0 if layout == pl.CastLayout.ZERO else 1
    selected = 2*torch.arange(128)+part
    values = _e6m2_reciprocal_bf16(raw[selected])
    for count in (0, 1, 17, 256):
        expected = torch.where(selected < count, values, torch.zeros_like(values)).reshape(1, 128)
        out = torch.full((1, 128), -123, dtype=torch.bfloat16, device=device)
        _fp8_widen_kernel(layout, "e6m2", reciprocal=True)[None, 1](raw.reshape(1, 256).to(device), out, count)
        torch.npu.synchronize()
        _assert_bf16_bits(out, expected)


@lru_cache(maxsize=None)
def _s16_to_s4_kernel(layout, operation, saturate):
    @pl.vector_function
    def body(tx, ty, count):
        p = vf.update_mask(count, dtype=pl.DT_INT16)
        all_p = vf.create_mask(dtype=pl.DT_UINT8)
        src = vf.load_align(tx, 0)
        if operation == "merge":
            old_raw = vf.load_align(ty, 0)
            old = vf.bit_cast(old_raw, dtype=pl.DT_INT4)
            result = vf.astype(src, p, dtype=pl.DT_INT4, layout=layout, saturate=saturate,
                               mode=pl.MergeMode.MERGING, dst=old)
        else:
            result = vf.astype(src, p, dtype=pl.DT_INT4, layout=layout, saturate=saturate)
        raw = vf.bit_cast(result, dtype=pl.DT_UINT8)
        vf.store_align(ty, raw, all_p)

    @pl.jit(auto_mutex=True)
    def kernel(x: pl.Tensor[[1, 128], pl.DT_INT16], y: pl.Tensor[[1, 256], pl.DT_UINT8], count: pl.DT_INT64):
        st = pl.TileType(shape=[1, 128], dtype=pl.DT_INT16, target_memory=pl.MemorySpace.Vec)
        ut = pl.TileType(shape=[1, 256], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec)
        gx = pl.make_tile_group(type=st, addrs=[0], mutex_ids=[0])
        gy = pl.make_tile_group(type=ut, addrs=[512], mutex_ids=[1])
        with pl.section_vector():
            src = gx.next()
            dst = gy.next()
            pl.load(src, x, [0, 0])
            pl.load(dst, y, [0, 0])
            body(src, dst, count)
            pl.store(y, dst, [0, 0])
    return kernel


@pytest.mark.parametrize("layout,operation,saturate", [
    (pl.CastLayout.ZERO, "zero", pl.SaturateMode.OFF),
    (pl.CastLayout.ONE, "merge", pl.SaturateMode.OFF),
    (pl.CastLayout.TWO, "zero", pl.SaturateMode.ON),
    (pl.CastLayout.THREE, "merge", pl.SaturateMode.ON),
], ids=["p0_zero_off", "p1_merge_off", "p2_zero_on", "p3_merge_on"])
def test_a6_s16_to_s4_native(layout, operation, saturate, device):
    saturated = saturate == pl.SaturateMode.ON
    values = ([-32768, -2051, -9, -8, -7, -1, 0, 1, 6, 7, 8, 2051, 32767] if saturated else
              [-8, -7, -3, -1, 0, 1, 3, 6, 7])
    values = (values * 128)[:128]
    source = torch.tensor(values, dtype=torch.int16).reshape(1, 128)
    old_bytes = [(73*i+0xA5) & 255 for i in range(256)]
    part = int(layout.value)
    kernel = _s16_to_s4_kernel(layout, operation, saturate)
    for count in (0, 17, 128):
        expected = old_bytes.copy() if operation == "merge" else [0]*256
        # ASC Cast uses the even mask bit for each pair. If only the even lane
        # is active, the odd source lane still supplies the high nibble.
        for pair in range((count + 1) // 2):
            low, high = values[2 * pair:2 * pair + 2]
            if saturated:
                low = max(-8, min(7, low))
                high = max(-8, min(7, high))
            expected[4 * pair + part] = (low & 0xF) | ((high & 0xF) << 4)
        out = torch.tensor(old_bytes, dtype=torch.uint8, device=device).reshape(1, 256)
        kernel[None, 1](source.to(device), out, count)
        torch.npu.synchronize()
        golden = torch.tensor(expected, dtype=torch.uint8).reshape(1, 256)
        torch.testing.assert_close(out.cpu(), golden, rtol=0, atol=0)
