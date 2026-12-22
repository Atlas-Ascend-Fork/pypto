# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Ascend 950 device tests for SIMT API constant argument conversion."""

import os

import pypto_pro.language as pl
import pytest
import torch

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"
THREADS = 32


@pl.vector_function(mode="simt")
def _clamp_constants(value, lower, upper):
    return pl.simt.min(pl.simt.max(value, lower), upper)


@pl.vector_function(mode="simt")
def _mixed_constant_math(out_int, src_int, out_half, src_half):
    tid = pl.simt.linear_thread_idx()
    integer = src_int[tid]
    half = src_half[tid]
    limit = 1
    out_int[0, tid] = pl.simt.min(integer, 1)
    out_int[1, tid] = pl.simt.min(rhs=2, lhs=integer)
    out_int[2, tid] = pl.simt.max(-2, integer)
    out_int[3, tid] = _clamp_constants(integer, -2, 3)
    out_int[4, tid] = pl.simt.min(integer, limit + 2)
    out_int[5, tid] = pl.simt.min(integer, limit)
    out_int[6, tid] = pl.simt.min(-1, integer)
    out_int[7, tid] = pl.simt.max(integer, 2147483647)
    if pl.simt.ltu(half, 2048.5):
        out_int[8, tid] = 1
    else:
        out_int[8, tid] = 0
    out_int[9, tid] = pl.simt.hadd(-3, integer)
    out_int[10, tid] = pl.simt.cast(pl.simt.sad(1, integer, addend=7), pl.DT_INT32)
    out_half[0, tid] = pl.simt.max(half, 1)
    out_half[1, tid] = pl.simt.fma(half, 1.5, -0.5)
    out_half[2, tid] = _clamp_constants(half, -2, 3)
    out_half[3, tid] = pl.simt.fma(half, rhs=1.0, addend=2.0)
    out_half[4, tid] = pl.simt.min_nan(rhs=half, lhs=3.25)
    out_half[5, tid] = pl.simt.fma_relu(half, 2, addend=-1)


@pl.jit(mode="simt", max_threads=THREADS)
def _mixed_constant_kernel(
    out_int: pl.Tensor[[11, THREADS], pl.DT_INT32],
    src_int: pl.Tensor[[THREADS], pl.DT_INT32],
    out_half: pl.Tensor[[6, THREADS], pl.DT_FP16],
    src_half: pl.Tensor[[THREADS], pl.DT_FP16],
):
    _mixed_constant_math(out_int, src_int, out_half, src_half)


@pl.vector_function(mode="simt", max_threads=THREADS)
def _mixed_constant_vf(out_int, src_int, out_half, src_half):
    _mixed_constant_math(out_int, src_int, out_half, src_half)


@pl.jit()
def _mixed_constant_vf_kernel(
    out_int: pl.Tensor[[11, THREADS], pl.DT_INT32],
    src_int: pl.Tensor[[THREADS], pl.DT_INT32],
    out_half: pl.Tensor[[6, THREADS], pl.DT_FP16],
    src_half: pl.Tensor[[THREADS], pl.DT_FP16],
):
    with pl.section_vector():
        _mixed_constant_vf[THREADS](out_int, src_int, out_half, src_half)


@pytest.mark.soc("950")
@pytest.mark.parametrize("mode", ["kernel", "vector_function"])
def test_constants_follow_runtime_operands_through_helpers(mode):
    torch.npu.set_device(ST_DEVICE)
    integers = torch.arange(THREADS, dtype=torch.int32) - THREADS // 2
    halves = ((torch.arange(THREADS, dtype=torch.float32) - THREADS // 2) * 0.25).half()
    halves[-2] = float("nan")
    halves[-1] = 2048.0
    out_int = torch.empty((11, THREADS), dtype=torch.int32, device=ST_DEVICE)
    out_half = torch.empty((6, THREADS), dtype=torch.float16, device=ST_DEVICE)
    if mode == "kernel":
        _mixed_constant_kernel[1, THREADS](out_int, integers.to(ST_DEVICE), out_half, halves.to(ST_DEVICE))
    else:
        _mixed_constant_vf_kernel[None, 1](out_int, integers.to(ST_DEVICE), out_half, halves.to(ST_DEVICE))
    torch.npu.synchronize()

    expected_int = torch.stack([
        integers.clamp_max(1),
        integers.clamp_max(2),
        integers.clamp_min(-2),
        integers.clamp(-2, 3),
        integers.clamp_max(3),
        integers.clamp_max(1),
        integers.clamp_max(-1),
        torch.full_like(integers, 2147483647),
        ((halves < 2048.0) | halves.isnan()).int(),
        (integers - 3) // 2,
        (integers - 1).abs() + 7,
    ])
    values = halves.float()
    expected_half = torch.stack([
        torch.fmax(values, torch.full_like(values, 1)),
        values * 1.5 - 0.5,
        torch.fmax(values, torch.full_like(values, -2)).clamp_max(3),
        values + 2,
        values.clamp_max(3.25),
        (values * 2 - 1).clamp_min(0),
    ]).half()
    torch.testing.assert_close(out_int.cpu(), expected_int, rtol=0, atol=0)
    torch.testing.assert_close(out_half.cpu(), expected_half, rtol=0, atol=0, equal_nan=True)


@pl.vector_function(mode="simt")
def _shuffle_up_constants(value, delta, width):
    return pl.simt.warp_shfl_up(value, delta, width=width)


@pl.jit(mode="simt", max_threads=THREADS)
def _warp_constant_kernel(
    output: pl.Tensor[[6, THREADS], pl.DT_INT64],
    source: pl.Tensor[[THREADS], pl.DT_INT32],
):
    tid = pl.simt.linear_thread_idx()
    value = source[tid]
    output[0, tid] = pl.simt.warp_shfl(value=value, src_lane=3, width=8)
    output[1, tid] = _shuffle_up_constants(value, 1, 8)
    output[2, tid] = pl.simt.warp_shfl_down(value, delta=1, width=8)
    output[3, tid] = pl.simt.warp_shfl_xor(value, 1, width=8)
    output[4, tid] = pl.simt.warp_all(1)
    output[5, tid] = pl.simt.warp_ballot(1)


@pytest.mark.soc("950")
def test_warp_constant_controls():
    torch.npu.set_device(ST_DEVICE)
    source = torch.arange(THREADS, dtype=torch.int32) - THREADS // 2
    output = torch.empty((6, THREADS), dtype=torch.int64, device=ST_DEVICE)
    _warp_constant_kernel[1, THREADS](output, source.to(ST_DEVICE))
    torch.npu.synchronize()

    values = source.tolist()
    expected = torch.tensor([
        [values[index // 8 * 8 + 3] for index in range(THREADS)],
        [values[index - 1] if index % 8 else values[index] for index in range(THREADS)],
        [values[index + 1] if index % 8 < 7 else values[index] for index in range(THREADS)],
        [values[index ^ 1] for index in range(THREADS)],
        [1] * THREADS,
        [0xFFFFFFFF] * THREADS,
    ], dtype=torch.int64)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@pl.jit(mode="simt", max_threads=THREADS)
def _fixed_float_constant_kernel(
    source: pl.Tensor[[THREADS], pl.DT_FP32],
    shifts: pl.Tensor[[THREADS], pl.DT_INT32],
    output: pl.Tensor[[5, THREADS], pl.DT_FP32],
):
    tid = pl.simt.linear_thread_idx()
    value = source[tid]
    shift = shifts[tid]
    output[0, tid] = pl.simt.fdim(16777217, value)
    output[1, tid] = pl.simt.remainder(rhs=value, lhs=18446744073709551615)
    output[2, tid] = pl.simt.ldexp(value=-16777217, exponent=shift)
    output[3, tid] = pl.simt.scalbn(16777217, shift)
    output[4, tid] = pl.simt.norm3d(value, 16777217, 0)


@pytest.mark.soc("950")
def test_fixed_float_math_with_integer_constants():
    torch.npu.set_device(ST_DEVICE)
    source = torch.tensor([4, 8, 16, 32] * (THREADS // 4), dtype=torch.float32)
    shifts = torch.tensor([-2, -1, 1, 2] * (THREADS // 4), dtype=torch.int32)
    output = torch.empty((5, THREADS), dtype=torch.float32, device=ST_DEVICE)
    _fixed_float_constant_kernel[1, THREADS](source.to(ST_DEVICE), shifts.to(ST_DEVICE), output)
    torch.npu.synchronize()

    rounded = torch.full_like(source, 2.0 ** 24)
    expected = torch.stack([
        rounded - source,
        torch.zeros_like(source),
        torch.ldexp(-rounded, shifts),
        torch.ldexp(rounded, shifts),
    ])
    actual = output.cpu()
    torch.testing.assert_close(actual[:4], expected, rtol=0, atol=0)
    torch.testing.assert_close(actual[4], torch.hypot(source, rounded), rtol=1e-6, atol=0)


@pytest.mark.soc("950")
@pytest.mark.parametrize("op", ["fma", "atomic_add"])
@pytest.mark.parametrize(
    "dtype,torch_dtype,rounded",
    [
        (pl.DT_FP16, torch.float16, 2 ** 11),
        (pl.DT_BF16, torch.bfloat16, 2 ** 8),
        (pl.DT_FP32, torch.float32, 2 ** 24),
    ],
    ids=["fp16", "bf16", "fp32"],
)
def test_intrinsic_rounds_integer_literal_before_addition(op, dtype, torch_dtype, rounded):
    torch.npu.set_device(ST_DEVICE)
    literal = rounded + 1

    @pl.jit(mode="simt", max_threads=THREADS)
    def fma_kernel(state: pl.Tensor[[THREADS], dtype]):
        tid = pl.simt.linear_thread_idx()
        state[tid] = pl.simt.fma(state[tid], 1, literal)

    @pl.jit(mode="simt", max_threads=THREADS)
    def atomic_kernel(state: pl.Tensor[[THREADS], dtype]):
        tid = pl.simt.linear_thread_idx()
        pl.simt.atomic_add(state, [tid], literal)

    # Rounding the literal to the operand dtype before addition gives zero. Rounding only the result gives one.
    state = torch.full((THREADS,), -rounded, dtype=torch_dtype, device=ST_DEVICE)
    kernel = fma_kernel if op == "fma" else atomic_kernel
    kernel[1, THREADS](state)
    torch.npu.synchronize()
    torch.testing.assert_close(state.cpu(), torch.zeros(THREADS, dtype=torch_dtype), rtol=0, atol=0)


@pl.vector_function(mode="simt")
def _atomic_constant_updates(half_state, bfloat_state, float_state, unsigned_state):
    tid = pl.simt.linear_thread_idx()
    pl.simt.atomic_add(half_state, [0, tid], 1)
    pl.simt.atomic_add(half_state, [1, tid], value=2049)
    pl.simt.atomic_max(half_state, [2, tid], 1.1)
    pl.simt.atomic_add(bfloat_state, [0, tid], -257)
    pl.simt.atomic_min(bfloat_state, [1, tid], -1.1)
    pl.simt.atomic_add(float_state, [0, tid], 16777217)
    pl.simt.atomic_add(value=18446744073709551615, target=float_state, offset=[1, tid])
    pl.simt.atomic_cas(unsigned_state, [tid], compare=5, value=9)


@pl.jit(mode="simt", max_threads=THREADS)
def _atomic_constant_kernel(
    half_state: pl.Tensor[[3, THREADS], pl.DT_FP16],
    bfloat_state: pl.Tensor[[2, THREADS], pl.DT_BF16],
    float_state: pl.Tensor[[2, THREADS], pl.DT_FP32],
    unsigned_state: pl.Tensor[[THREADS], pl.DT_UINT32],
):
    _atomic_constant_updates(half_state, bfloat_state, float_state, unsigned_state)


@pl.vector_function(mode="simt", max_threads=THREADS)
def _atomic_constant_vf(half_state, bfloat_state, float_state, unsigned_state):
    _atomic_constant_updates(half_state, bfloat_state, float_state, unsigned_state)


@pl.jit()
def _atomic_constant_vf_kernel(
    half_state: pl.Tensor[[3, THREADS], pl.DT_FP16],
    bfloat_state: pl.Tensor[[2, THREADS], pl.DT_BF16],
    float_state: pl.Tensor[[2, THREADS], pl.DT_FP32],
    unsigned_state: pl.Tensor[[THREADS], pl.DT_UINT32],
):
    with pl.section_vector():
        _atomic_constant_vf[THREADS](half_state, bfloat_state, float_state, unsigned_state)


@pytest.mark.soc("950")
@pytest.mark.parametrize("mode", ["kernel", "vector_function"])
def test_atomic_constants_follow_target_dtype_and_preserve_unsigned_values(mode):
    torch.npu.set_device(ST_DEVICE)
    half_state = torch.zeros((3, THREADS), dtype=torch.float16, device=ST_DEVICE)
    bfloat_state = torch.zeros((2, THREADS), dtype=torch.bfloat16, device=ST_DEVICE)
    float_state = torch.zeros((2, THREADS), dtype=torch.float32, device=ST_DEVICE)
    unsigned_state = torch.tensor([5] * THREADS, dtype=torch.uint32).to(ST_DEVICE)
    if mode == "kernel":
        _atomic_constant_kernel[1, THREADS](half_state, bfloat_state, float_state, unsigned_state)
    else:
        _atomic_constant_vf_kernel[None, 1](half_state, bfloat_state, float_state, unsigned_state)
    torch.npu.synchronize()

    expected_half = torch.tensor([1.0, 2048.0, 1.1], dtype=torch.float16).unsqueeze(1).expand(-1, THREADS)
    expected_bfloat = torch.tensor([-256.0, -1.1], dtype=torch.bfloat16).unsqueeze(1).expand(-1, THREADS)
    expected_float = torch.tensor([2.0 ** 24, 2.0 ** 64], dtype=torch.float32).unsqueeze(1).expand(-1, THREADS)
    torch.testing.assert_close(half_state.cpu(), expected_half, rtol=0, atol=0)
    torch.testing.assert_close(bfloat_state.cpu(), expected_bfloat, rtol=0, atol=0)
    torch.testing.assert_close(float_state.cpu(), expected_float, rtol=0, atol=0)
    assert unsigned_state.cpu().tolist() == [9] * THREADS
