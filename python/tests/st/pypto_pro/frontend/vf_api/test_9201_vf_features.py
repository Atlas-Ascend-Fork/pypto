# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""9201 functional device ST: arithmetic, masks, shifts, permutations and atomic stores."""

from functools import lru_cache
import os

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
import pytest
import torch

pytestmark = pytest.mark.soc("960")

_DTYPES = {"fp16": (pl.DT_FP16, torch.float16, 128),
           "bf16": (pl.DT_BF16, torch.bfloat16, 128),
           "fp32": (pl.DT_FP32, torch.float32, 64),
           "int8": (pl.DT_INT8, torch.int8, 256),
           "int16": (pl.DT_INT16, torch.int16, 128),
           "int32": (pl.DT_INT32, torch.int32, 64),
           "uint8": (pl.DT_UINT8, torch.uint8, 256),
           "uint16": (pl.DT_UINT16, torch.int16, 128),
           "uint32": (pl.DT_UINT32, torch.int32, 64)}
# Pro explicitly accepts signed torch storage for UINT16/UINT32 tensor buffers.
_PERM_TYPES = {"b8": (pl.DT_UINT8, torch.uint8, 256), "int8": (pl.DT_INT8, torch.int8, 256),
               "b16": (pl.DT_INT16, torch.int16, 128), "uint16": (pl.DT_UINT16, torch.int16, 128),
               "fp16": (pl.DT_FP16, torch.float16, 128), "bf16": (pl.DT_BF16, torch.bfloat16, 128),
               "b32": (pl.DT_FP32, torch.float32, 64), "int32": (pl.DT_INT32, torch.int32, 64),
               "uint32": (pl.DT_UINT32, torch.int32, 64), "int64": (pl.DT_INT64, torch.int64, 32),
               "uint64": (pl.DT_UINT64, torch.int64, 32)}
_ARITHMETIC = ("fused_mul_sub_dst", "fused_neg_mul_add_dst", "fused_neg_mul_sub_dst",
               "mul_dst_sub", "neg_mul_dst_add", "neg_mul_dst_sub", "mul_add_dst_acc",
               "add_merge", "max_merge", "min_merge")


@pytest.fixture(scope="module")
def device():
    import torch_npu  # noqa: F401
    index = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    torch.npu.set_device(index)
    return f"npu:{index}"


@lru_cache(maxsize=None)
def _arithmetic_kernel(case, dtype_name):
    dtype, _, lanes = _DTYPES[dtype_name]

    @pl.vector_function
    def body(ta, tb, to, td, count):
        all_p = vf.create_mask(dtype=dtype)
        p = vf.update_mask(count, dtype=dtype)
        a = vf.load_align(ta, 0)
        b = vf.load_align(tb, 0)
        old = vf.load_align(to, 0)
        if case == "fused_mul_sub_dst":
            r = vf.fused_mul_sub_dst(old, a, b, p)
        elif case == "fused_neg_mul_add_dst":
            r = vf.fused_neg_mul_add_dst(old, a, b, p)
        elif case == "fused_neg_mul_sub_dst":
            r = vf.fused_neg_mul_sub_dst(old, a, b, p)
        elif case == "mul_dst_sub":
            r = vf.mul_dst_sub(old, a, b, p)
        elif case == "neg_mul_dst_add":
            r = vf.neg_mul_dst_add(old, a, b, p)
        elif case == "neg_mul_dst_sub":
            r = vf.neg_mul_dst_sub(old, a, b, p)
        elif case == "mul_add_dst_acc":
            r = vf.mul_add_dst_acc(old, a, b, p)
        elif case == "add_merge":
            r = vf.add(a, b, p, dst=old, mode=pl.MergeMode.MERGING)
        elif case == "max_merge":
            r = vf.max(a, b, p, dst=old, mode=pl.MergeMode.MERGING)
        else:
            r = vf.min(a, b, p, dst=old, mode=pl.MergeMode.MERGING)
        # Observe inactive lanes: writing only p would hide zero/merge defects.
        vf.store_align(td, r, all_p)

    @pl.jit(auto_mutex=True)
    def kernel(x: pl.Tensor[[3, lanes], dtype], y: pl.Tensor[[1, lanes], dtype], count: pl.DT_INT64):
        tt = pl.TileType(shape=[1, lanes], dtype=dtype, target_memory=pl.MemorySpace.Vec)
        ag = pl.make_tile_group(type=tt, addrs=[0], mutex_ids=[0])
        bg = pl.make_tile_group(type=tt, addrs=[512], mutex_ids=[1])
        og = pl.make_tile_group(type=tt, addrs=[1024], mutex_ids=[2])
        dg = pl.make_tile_group(type=tt, addrs=[1536], mutex_ids=[3])
        with pl.section_vector():
            a = ag.next()
            b = bg.next()
            old = og.next()
            dst = dg.next()
            pl.load(a, x, [0, 0])
            pl.load(b, x, [1, 0])
            pl.load(old, x, [2, 0])
            body(a, b, old, dst, count)
            pl.store(y, dst, [0, 0])
    return kernel


def _check_arithmetic(dtype_name, case, device):
    _, torch_dtype, lanes = _DTYPES[dtype_name]
    i = torch.arange(lanes)
    # All intermediate/results are small exact integers, including in BF16.
    a, b, old = (2 + i % 3).float(), (3 + i % 5).float(), (7 + i % 7).float()
    source = torch.stack((a, b, old)).to(torch_dtype)
    formulas = {"fused_mul_sub_dst": old-a*b, "fused_neg_mul_add_dst": -(a*b+old),
                "fused_neg_mul_sub_dst": a*b-old, "mul_dst_sub": b-a*old,
                "neg_mul_dst_add": -(a*old+b), "neg_mul_dst_sub": a*old-b,
                "mul_add_dst_acc": a*b+old, "add_merge": a+b,
                "max_merge": torch.maximum(a, b), "min_merge": torch.minimum(a, b)}
    source_npu = source.to(device)
    for count in (0, 1, 17, lanes):
        expected = old.clone() if case.endswith("_merge") else torch.zeros(lanes)
        expected[:count] = formulas[case][:count]
        out = torch.full((1, lanes), 77, dtype=torch_dtype, device=device)
        _arithmetic_kernel(case, dtype_name)[None, 1](source_npu, out, count)
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu().reshape(-1), expected.to(torch_dtype), rtol=0, atol=0,
                                   msg=f"{case}, {dtype_name}, active={count}")


@pytest.mark.parametrize("dtype_name", ["fp16", "bf16", "fp32"])
@pytest.mark.parametrize("case", _ARITHMETIC)
def test_a6_arithmetic_formula_and_mask(dtype_name, case, device):
    _check_arithmetic(dtype_name, case, device)


@pytest.mark.parametrize("dtype_name", ["int8", "int16", "int32", "uint8", "uint16", "uint32"])
@pytest.mark.parametrize("case", ["add_merge", "max_merge", "min_merge"])
def test_a6_integer_merging(dtype_name, case, device):
    _check_arithmetic(dtype_name, case, device)


@pytest.mark.parametrize("dtype_name", ["fp16", "bf16", "fp32"])
@pytest.mark.parametrize(
    "case", ["fused_mul_sub_dst", "fused_neg_mul_add_dst", "fused_neg_mul_sub_dst", "mul_add_dst_acc"]
)
def test_a6_fused_cancellation(dtype_name, case, device):
    _, torch_dtype, lanes = _DTYPES[dtype_name]
    precision = {"fp16": 10, "bf16": 7, "fp32": 23}[dtype_name]
    eps = 2.0**(-precision)
    # Scaling by 128 keeps even the FP16 cancellation result normal (no FTZ ambiguity).
    old_value = -128.0 if case in ("fused_neg_mul_add_dst", "mul_add_dst_acc") else 128.0
    source = torch.tensor([128*(1+eps), 1-eps, old_value], dtype=torch_dtype).reshape(3, 1).repeat(1, lanes)
    a, b, old = source.to(torch.float64)
    expected = {"fused_mul_sub_dst": old-a*b, "fused_neg_mul_add_dst": -(a*b+old),
                "fused_neg_mul_sub_dst": a*b-old, "mul_add_dst_acc": a*b+old}[case].to(torch_dtype)
    assert torch.all(expected != 0)  # A separately rounded product would cancel to zero.
    out = torch.empty((1, lanes), dtype=torch_dtype, device=device)
    _arithmetic_kernel(case, dtype_name)[None, 1](source.to(device), out, lanes)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu().reshape(-1), expected, rtol=0, atol=0)


@pl.vector_function
def _exp_high(src, flags, dst):
    all_p = vf.create_mask(dtype=pl.DT_FP16)
    for row in pl.range(128):
        x = vf.load_align(src, [row, 0])
        active = vf.load_align(flags, [row, 0])
        preg = vf.gt(active, 0.0, all_p)
        result = vf.exp(x, preg, precision_mode=pl.ExpPrecision.HIGH)
        vf.store_align(dst, result, all_p, [row, 0])


@pl.jit(auto_mutex=True)
def _exp_high_kernel(x: pl.Tensor[[128, 128], pl.DT_FP16],
                     flags: pl.Tensor[[128, 128], pl.DT_FP16],
                     y: pl.Tensor[[128, 128], pl.DT_FP16],
                     use_api_saturation: pl.DT_BOOL):
    tt = pl.TileType(shape=[128, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    sg = pl.make_tile_group(type=tt, addrs=[0], mutex_ids=[0])
    mg = pl.make_tile_group(type=tt, addrs=[32768], mutex_ids=[1])
    dg = pl.make_tile_group(type=tt, addrs=[65536], mutex_ids=[2])
    with pl.section_vector():
        src = sg.next()
        active = mg.next()
        dst = dg.next()
        pl.load(src, x, [0, 0])
        pl.load(active, flags, [0, 0])
        saved_strategy = pl.get_ctrl_spr(60, 60)
        if use_api_saturation:
            # Let the FP32-to-FP16 conversion use its own saturation setting.
            pl.set_ctrl_spr(60, 60, 0)
        _exp_high(src, active, dst)
        pl.store(y, dst, [0, 0])
        if use_api_saturation:
            pl.set_ctrl_spr(60, 60, saved_strategy)


def test_9201_exp_high_precision(device):
    def check(source, active, *, use_api_saturation=False):
        out = torch.full_like(source, -1, device=device)
        _exp_high_kernel[None, 1](source.to(device), active.half().to(device), out, use_api_saturation)
        torch.npu.synchronize()
        result = source.float().exp()
        if use_api_saturation:
            result = result.clamp_max(torch.finfo(torch.float16).max)
        expected = torch.where(active, result.half(), 0.0)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

    # Near 1, every result in this interval should round up to the next FP16 value.
    near_zero = torch.linspace(0.0006, 0.00097, 128 * 128).reshape(128, 128).half()
    check(near_zero, torch.ones_like(near_zero, dtype=torch.bool))
    # Distinct lane values expose swaps across the 63/64 boundary.
    lanes = torch.arange(128)
    source = ((lanes - 64) / 16).half().repeat(128, 1)
    active = lanes < lanes[:, None]
    active[-3] = lanes % 2 == 0
    active[-2] = lanes % 2 == 1
    active[-1] = True
    check(source, active)
    # Three nonzero FP16 subnormals and an overflow in both register halves.
    edges = torch.tensor([-10, -14, -17, 12], dtype=torch.float16).repeat(128, 32)
    check(edges, torch.ones_like(edges, dtype=torch.bool), use_api_saturation=True)


@pl.vector_function
def _exp_high_fp32(src, dst):
    p = vf.create_mask(dtype=pl.DT_FP32)
    x = vf.load_align(src, 0)
    result = vf.exp(x, p, precision=True, precision_mode=pl.ExpPrecision.HIGH)
    vf.store_align(dst, result, p)


@pl.jit(auto_mutex=True)
def _exp_high_fp32_kernel(x: pl.Tensor[[1, 64], pl.DT_FP32], y: pl.Tensor[[1, 64], pl.DT_FP32]):
    tt = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    sg = pl.make_tile_group(type=tt, addrs=[0], mutex_ids=[0])
    dg = pl.make_tile_group(type=tt, addrs=[256], mutex_ids=[1])
    with pl.section_vector():
        src = sg.next()
        dst = dg.next()
        pl.load(src, x, [0, 0])
        _exp_high_fp32(src, dst)
        pl.store(y, dst, [0, 0])


def test_9201_exp_high_fp32_subnormal(device):
    source = torch.tensor([-88, -90, -95, -100], dtype=torch.float32).repeat(1, 16)
    out = torch.full_like(source, -1, device=device)
    _exp_high_fp32_kernel[None, 1](source.to(device), out)
    torch.npu.synchronize()
    # Positive FP32 subnormals are integer multiples of 2**-149. Compare within
    # one ULP in integer space so host flush-to-zero cannot hide a zero result.
    expected_bits = (source.double().exp() * 2.0**149).round().to(torch.int32)
    torch.testing.assert_close(out.cpu().view(torch.int32), expected_bits, rtol=0, atol=1)


@pl.vector_function
def _alternating_merge(src, raw_mask, dst):
    preg = vf.load_align(raw_mask, 0, is_reg=False)
    all_p = vf.create_mask(dtype=pl.DT_FP32)
    a = vf.load_align(src, [0, 0])
    b = vf.load_align(src, [1, 0])
    old = vf.load_align(src, [2, 0])
    merged = vf.add(a, b, preg, mode=pl.MergeMode.MERGING, dst=old)
    zeroed = vf.add(a, b, preg, mode=pl.MergeMode.ZEROING)
    vf.store_align(dst, merged, all_p, [0, 0])
    vf.store_align(dst, zeroed, all_p, [1, 0])
    # Read old again after the MERGING result has been consumed.
    vf.store_align(dst, old, all_p, [2, 0])


@pl.jit(auto_mutex=True)
def _alternating_merge_kernel(x: pl.Tensor[[3, 64], pl.DT_FP32],
                              mask: pl.Tensor[[1, 8], pl.DT_INT32],
                              y: pl.Tensor[[3, 64], pl.DT_FP32]):
    data_type = pl.TileType(shape=[3, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    mask_type = pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
    sg = pl.make_tile_group(type=data_type, addrs=[0], mutex_ids=[0])
    mg = pl.make_tile_group(type=mask_type, addrs=[1024], mutex_ids=[1])
    dg = pl.make_tile_group(type=data_type, addrs=[1536], mutex_ids=[2])
    with pl.section_vector():
        src = sg.next()
        raw_mask = mg.next()
        dst = dg.next()
        pl.load(src, x, [0, 0])
        pl.load(raw_mask, mask, [0, 0])
        _alternating_merge(src, raw_mask, dst)
        pl.store(y, dst, [0, 0])


def test_a6_merging_alternating_mask_preserves_dst(device):
    source = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [101, 102, 103, 104]],
                          dtype=torch.float32).repeat(1, 16)
    # b32 predicates take four bits per lane. 0x0F represents [active, inactive].
    raw_mask = torch.full((1, 8), 0x0F0F0F0F, dtype=torch.int32, device=device)
    out = torch.full((3, 64), -77, dtype=torch.float32, device=device)
    _alternating_merge_kernel[None, 1](source.to(device), raw_mask, out)
    torch.npu.synchronize()
    expected = torch.tensor([[6, 102, 10, 104], [6, 0, 10, 0], [101, 102, 103, 104]],
                            dtype=torch.float32).repeat(1, 16)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@lru_cache(maxsize=None)
def _shift_kernel(width):
    dtype, unsigned_dtype = (pl.DT_INT32, pl.DT_UINT32) if width == 32 else (pl.DT_INT64, pl.DT_UINT64)
    lanes = 2048 // width
    rows = 6

    @pl.vector_function
    def body(src, dst, count):
        all_p = vf.create_mask(dtype=dtype)
        output_p = vf.create_mask(dtype=pl.DT_INT32)
        value = vf.load_align(src, [0, 0])
        unsigned_value = vf.bit_cast(value, dtype=unsigned_dtype)
        signed_right = vf.shift_right(value, count, all_p)
        unsigned_right = vf.shift_right(unsigned_value, count, all_p)
        # Write both results as raw b32 words so each row has the same byte stride.
        vf.store_align(dst, vf.bit_cast(signed_right, dtype=pl.DT_INT32), output_p, [0, 0])
        vf.store_align(dst, vf.bit_cast(unsigned_right, dtype=pl.DT_INT32), output_p, [1, 0])
        scalar_left = vf.shift_left(value, count, all_p)
        vf.store_align(dst, vf.bit_cast(scalar_left, dtype=pl.DT_INT32), output_p, [2, 0])
        if width == 32:
            counts = vf.load_align(src, [1, 0], dtype=pl.DT_UINT32)
            vector_left = vf.shift_left(value, counts, all_p)
            vector_signed_right = vf.shift_right(value, counts, all_p)
            vector_unsigned_right = vf.shift_right(unsigned_value, counts, all_p)
            vf.store_align(dst, vector_left, all_p, [3, 0])
            vf.store_align(dst, vector_signed_right, all_p, [4, 0])
            vf.store_align(dst, vf.bit_cast(vector_unsigned_right, dtype=dtype), all_p, [5, 0])
        else:
            const_left = vf.shift_left(value, 33, all_p)
            const_right = vf.shift_right(value, 31, all_p)
            vf.store_align(dst, vf.bit_cast(const_left, dtype=pl.DT_INT32), output_p, [3, 0])
            vf.store_align(dst, vf.bit_cast(const_right, dtype=pl.DT_INT32), output_p, [4, 0])
            unsigned_left = vf.shift_left(unsigned_value, count, all_p)
            vf.store_align(dst, vf.bit_cast(unsigned_left, dtype=pl.DT_INT32), output_p, [5, 0])

    @pl.jit(auto_mutex=True, name=f"shift_b{width}")
    def kernel(x: pl.Tensor[[2, lanes], dtype], y: pl.Tensor[[rows, 64], pl.DT_INT32], count: pl.DT_INT32):
        src_type = pl.TileType(shape=[2, lanes], dtype=dtype, target_memory=pl.MemorySpace.Vec)
        dst_type = pl.TileType(shape=[rows, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
        sg = pl.make_tile_group(type=src_type, addrs=[0], mutex_ids=[0])
        dg = pl.make_tile_group(type=dst_type, addrs=[512], mutex_ids=[1])
        with pl.section_vector():
            src = sg.next()
            dst = dg.next()
            pl.load(src, x, [0, 0])
            body(src, dst, count)
            pl.store(y, dst, [0, 0])
    return kernel


def _signed_word(value, width):
    modulus = 1 << width
    return ((value + (modulus >> 1)) % modulus) - (modulus >> 1)


def test_a6_vf_shift_runtime_counts(device):
    for width, torch_dtype, scalar_counts in (
        (32, torch.int32, (0, 1, 31)), (64, torch.int64, (0, 31, 32, 33, 63, 64, 65))
    ):
        lanes = 2048 // width
        sign_bit = 1 << (width - 1)
        mask = (1 << width) - 1
        # Both the top and bottom halves carry distinct bits for the b64 split path.
        words = [sign_bit | (1 << (width // 2)) | 1, (1 << (width // 2)) | 3, mask, 5]
        unsigned = [words[i % len(words)] for i in range(lanes)]
        signed = [_signed_word(word, width) for word in unsigned]
        counts = [(0, 1, 31)[i % 3] for i in range(lanes)]
        source = torch.tensor([signed, counts], dtype=torch_dtype).to(device)
        for count in scalar_counts:
            expected = [[word >> count for word in signed],
                        [_signed_word(word >> count, width) for word in unsigned],
                        [_signed_word(word << count, width) for word in unsigned]]
            if width == 32:
                expected.extend([
                    [_signed_word(word << n, width) for word, n in zip(unsigned, counts)],
                    [word >> n for word, n in zip(signed, counts)],
                    [_signed_word(word >> n, width) for word, n in zip(unsigned, counts)],
                ])
            else:
                expected.extend([[_signed_word(word << 33, width) for word in unsigned],
                                 [word >> 31 for word in signed],
                                 [_signed_word(word << count, width) for word in unsigned]])
            golden = torch.tensor(expected, dtype=torch_dtype).view(torch.int32)
            out = torch.full(golden.shape, -77, dtype=torch.int32, device=device)
            _shift_kernel(width)[None, 1](source, out, count)
            torch.npu.synchronize()
            torch.testing.assert_close(out.cpu(), golden, rtol=0, atol=0,
                                       msg=f"b{width} shift with scalar count {count}")


@lru_cache(maxsize=None)
def _permutation_kernel(case, dtype_name):
    dtype, _, lanes = _PERM_TYPES[dtype_name]
    # UINT64 VF values use raw INT64 GM/UB storage, without changing the
    # runtime's accepted torch dtypes or requiring NPU unsigned arithmetic.
    storage_dtype = pl.DT_INT64 if dtype_name == "uint64" else dtype

    @pl.vector_function
    def body(ta, tb, td):
        all_p = vf.create_mask(dtype=dtype)
        if dtype_name == "uint64":
            a = vf.load_align(ta, 0, dtype=pl.DT_UINT64)
            b = vf.load_align(tb, 0, dtype=pl.DT_UINT64)
        else:
            a = vf.load_align(ta, 0)
            b = vf.load_align(tb, 0)
        if case == "il":
            r = vf.interleave(a, b, part=pl.PackPart.LOWER)
        elif case == "iu":
            r = vf.interleave(a, b, part=pl.PackPart.UPPER)
        elif case == "dl":
            r = vf.de_interleave(a, b, part=pl.PackPart.LOWER)
        elif case == "du":
            r = vf.de_interleave(a, b, part=pl.PackPart.UPPER)
        elif case == "il_pair":
            low, high = vf.interleave(a, b)
            r = low
        elif case == "iu_pair":
            low, high = vf.interleave(a, b, part=pl.PackPart.UPPER_AND_LOWER)
            r = high
        elif case == "dl_pair":
            low, high = vf.de_interleave(a, b)
            r = low
        else:
            low, high = vf.de_interleave(a, b, part=pl.PackPart.UPPER_AND_LOWER)
            r = high
        vf.store_align(td, r, all_p)

    @pl.jit(auto_mutex=True)
    def kernel(x: pl.Tensor[[2, lanes], storage_dtype], y: pl.Tensor[[1, lanes], storage_dtype]):
        tt = pl.TileType(shape=[1, lanes], dtype=storage_dtype, target_memory=pl.MemorySpace.Vec)
        ag = pl.make_tile_group(type=tt, addrs=[0], mutex_ids=[0])
        bg = pl.make_tile_group(type=tt, addrs=[512], mutex_ids=[1])
        dg = pl.make_tile_group(type=tt, addrs=[1024], mutex_ids=[2])
        with pl.section_vector():
            a = ag.next()
            b = bg.next()
            dst = dg.next()
            pl.load(a, x, [0, 0])
            pl.load(b, x, [1, 0])
            body(a, b, dst)
            pl.store(y, dst, [0, 0])
    return kernel


def _check_permutation(case, dtype_name, device):
    _, torch_dtype, lanes = _PERM_TYPES[dtype_name]
    a = torch.arange(lanes)
    if dtype_name in ("b8", "int8"):
        b = (a*13 + 7) % 256
    elif dtype_name == "uint16":
        b = (a*257 + 0x8001) % (2**16)
    elif dtype_name == "uint32":
        b = (a*12345 + 0x80000001) % (2**32)
    else:
        b = -a-1
    h = lanes // 2
    expected = {"il": torch.stack((a[:h], b[:h]), dim=1).reshape(-1),
                "iu": torch.stack((a[h:], b[h:]), dim=1).reshape(-1),
                "dl": torch.cat((a[::2], b[::2])), "du": torch.cat((a[1::2], b[1::2]))}[case[:2]]
    source = torch.stack((a, b)).to(torch_dtype).to(device)
    out = torch.empty((1, lanes), dtype=torch_dtype, device=device)
    _permutation_kernel(case, dtype_name)[None, 1](source, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu().reshape(-1), expected.to(torch_dtype), rtol=0, atol=0)


@pytest.mark.parametrize("dtype_name", [name for name in _PERM_TYPES if name not in ("int64", "uint64")])
@pytest.mark.parametrize("case", ["il", "iu", "dl", "du", "il_pair", "iu_pair", "dl_pair", "du_pair"])
def test_a6_permutation_indices(case, dtype_name, device):
    _check_permutation(case, dtype_name, device)


@pytest.mark.parametrize("case", ["il_pair", "iu_pair", "dl_pair", "du_pair"])
def test_a6_b64_dual_permutation_compatibility(case, device):
    _check_permutation(case, "int64", device)


@pytest.mark.parametrize("dtype_name", ["int64", "uint64"])
@pytest.mark.parametrize("case", ["il_pair", "iu_pair", "dl_pair", "du_pair"])
@pytest.mark.parametrize("pattern", ["halves", "edges"])
def test_a6_b64_dual_permutation_bits(dtype_name, case, pattern, device):
    if pattern == "halves":
        a_bits = [((0x01234567+i*0x10203) << 32) | (0x89ABCDEF ^ (i*0x1010101)) for i in range(32)]
        b_bits = [((0xFEDCBA98-i*0x30405) << 32) | (0x76543210 ^ (i*0x3030303)) for i in range(32)]
    else:
        edges = [0, 0xFFFFFFFFFFFFFFFF, 0x8000000000000000, 0x7FFFFFFFFFFFFFFF,
                 0x0000000100000000, 0x00000000FFFFFFFF, 0x0123456789ABCDEF, 0xFEDCBA9876543210]
        a_bits = edges*4
        b_bits = [edges[(i*3+1) % len(edges)] ^ i for i in range(32)]
    a = torch.tensor([x if x < 2**63 else x-2**64 for x in a_bits], dtype=torch.int64)
    b = torch.tensor([x if x < 2**63 else x-2**64 for x in b_bits], dtype=torch.int64)
    expected = {"il_pair": torch.stack((a[:16], b[:16]), dim=1).reshape(-1),
                "iu_pair": torch.stack((a[16:], b[16:]), dim=1).reshape(-1),
                "dl_pair": torch.cat((a[::2], b[::2])),
                "du_pair": torch.cat((a[1::2], b[1::2]))}[case]
    out = torch.empty((1, 32), dtype=torch.int64, device=device)
    _permutation_kernel(case, dtype_name)[None, 1](torch.stack((a, b)).to(device), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu().reshape(-1), expected, rtol=0, atol=0)


@lru_cache(maxsize=None)
def _atomic_store_kernel(atomic):
    @pl.jit(auto_mutex=True)
    def kernel(x: pl.Tensor[[1, 64], pl.DT_FP32], y: pl.Tensor[[1, 64], pl.DT_FP32]):
        tt = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        group = pl.make_tile_group(type=tt, addrs=[0], mutex_ids=[0])
        with pl.section_vector():
            tile = group.next()
            pl.load(tile, x, [0, 0])
            if atomic:
                pl.store(y, tile, [0, 0], atomic=pl.AtomicType.AtomicAdd)
            else:
                pl.store(y, tile, [0, 0])
    return kernel


@pytest.mark.parametrize("blocks", [1, 2, 4])
def test_a6_atomic_add_and_state_restore(blocks, device):
    ones = torch.ones((1, 64), device=device)
    out = torch.full_like(ones, 5)
    add = _atomic_store_kernel(True)
    for _ in range(7):
        # Each vector block deliberately targets the same GM elements.
        add[None, blocks](ones, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((1, 64), 5 + 7*blocks, dtype=torch.float32), rtol=0, atol=0)
    nine = torch.full_like(ones, 9)
    _atomic_store_kernel(False)[None, 1](nine, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.full((1, 64), 9.0), rtol=0, atol=0)


@lru_cache(maxsize=None)
def _mask_permutation_kernel(case, width):
    dtype, lanes = {1: (pl.DT_UINT8, 256), 2: (pl.DT_INT16, 128), 4: (pl.DT_INT32, 64)}[width]

    @pl.vector_function
    def body(ta, tb, td):
        a = vf.load_align(ta, 0, is_reg=False)
        b = vf.load_align(tb, 0, is_reg=False)
        if case == "il":
            p = vf.interleave(a, b, dtype=dtype, part=pl.PackPart.LOWER)
        elif case == "iu":
            p = vf.interleave(a, b, dtype=dtype, part=pl.PackPart.UPPER)
        elif case == "dl":
            p = vf.de_interleave(a, b, dtype=dtype, part=pl.PackPart.LOWER)
        elif case == "du":
            p = vf.de_interleave(a, b, dtype=dtype, part=pl.PackPart.UPPER)
        elif case == "il_pair":
            low, high = vf.interleave(a, b, dtype=dtype)
            p = low
        elif case == "iu_pair":
            low, high = vf.interleave(a, b, dtype=dtype, part=pl.PackPart.UPPER_AND_LOWER)
            p = high
        elif case == "dl_pair":
            low, high = vf.de_interleave(a, b, dtype=dtype)
            p = low
        else:
            low, high = vf.de_interleave(a, b, dtype=dtype, part=pl.PackPart.UPPER_AND_LOWER)
            p = high
        ones = vf.full(1, dtype=dtype)
        zeros = vf.full(0, dtype=dtype)
        visible = vf.select(ones, zeros, p)
        all_p = vf.create_mask(dtype=dtype)
        vf.store_align(td, visible, all_p)

    @pl.jit(auto_mutex=True)
    def kernel(x: pl.Tensor[[2, 8], pl.DT_INT32], y: pl.Tensor[[1, lanes], dtype]):
        mt = pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
        dt = pl.TileType(shape=[1, lanes], dtype=dtype, target_memory=pl.MemorySpace.Vec)
        ag = pl.make_tile_group(type=mt, addrs=[0], mutex_ids=[0])
        bg = pl.make_tile_group(type=mt, addrs=[512], mutex_ids=[1])
        dg = pl.make_tile_group(type=dt, addrs=[1024], mutex_ids=[2])
        with pl.section_vector():
            a = ag.next()
            b = bg.next()
            dst = dg.next()
            pl.load(a, x, [0, 0])
            pl.load(b, x, [1, 0])
            body(a, b, dst)
            pl.store(y, dst, [0, 0])
    return kernel


@pytest.mark.parametrize("width", [1, 2, 4], ids=["b8", "b16", "b32"])
@pytest.mark.parametrize("case", ["il", "iu", "dl", "du", "il_pair", "iu_pair", "dl_pair", "du_pair"])
def test_a6_mask_permutation_groups(case, width, device):
    torch_dtype, lanes = {1: (torch.uint8, 256), 2: (torch.int16, 128), 4: (torch.int32, 64)}[width]
    i = torch.arange(lanes)
    patterns = [((i*5+3) % 11 < 4, (i*7+1) % 13 < 6),
                (i == 0, i == lanes-1), (i < 0, i >= 0)]
    h = lanes // 2
    for a, b in patterns:
        # Canonical predicate groups: 1/2/4 identical physical bits per data lane.
        # Pack in little-bit order into 8 int32 words (one full MaskReg per row).
        words = []
        for mask in (a, b):
            bits = mask.repeat_interleave(width).tolist()
            words.append([sum(int(bits[32*k+j]) << j for j in range(32)) for k in range(8)])
        raw = torch.tensor(words, dtype=torch.int64).to(torch.int32).to(device)
        expected = {"il": torch.stack((a[:h], b[:h]), dim=1).reshape(-1),
                    "iu": torch.stack((a[h:], b[h:]), dim=1).reshape(-1),
                    "dl": torch.cat((a[::2], b[::2])), "du": torch.cat((a[1::2], b[1::2]))}[case[:2]]
        out = torch.empty((1, lanes), dtype=torch_dtype, device=device)
        _mask_permutation_kernel(case, width)[None, 1](raw, out)
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu().reshape(-1), expected.to(torch_dtype), rtol=0, atol=0)
