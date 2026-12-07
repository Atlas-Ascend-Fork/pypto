/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file trig_simt.h
 * \brief Shared SIMT range reduction and launch for sine and tangent.
 */

#ifndef TILEOP_TILE_OPERATOR_TRIG_SIMT_H
#define TILEOP_TILE_OPERATOR_TRIG_SIMT_H

#include "utils/layout.h"
#include "utils/tile_tensor.h"
#include <cstdint>
#include <type_traits>

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
namespace TrigSimt {

constexpr uint32_t THREAD_COUNT = 1024;

// FP32 range reduction shared by CANN 9.3 SIMT sinf and tanf.
__simt_callee__ AICORE inline float PayneHanek(float x, int32_t& quadrant)
{
    constexpr uint32_t TWO_OVER_PI[] = {0x517cc1b7u, 0x27220a94u, 0xfe13abe8u, 0xfa9a6ee0u, 0x6db14accu, 0x9e21c820u};
    constexpr uint32_t WORD_BITS = 32;
    // The 2/pi word after the three contributing words supplies the low-word shift-in bits.
    constexpr uint32_t NEXT_WORD_OFFSET = 2;
    const uint32_t bits = __builtin_bit_cast(uint32_t, x);
    const uint32_t exponent = ((bits & 0x7f800000u) >> 23) - 127u;
    const uint32_t word = exponent / WORD_BITS;
    const uint32_t shift = exponent % WORD_BITS;
    // Take the three fixed-point words of 2/pi that contribute to this exponent.
    uint32_t high = word == 0 ? 0 : TWO_OVER_PI[word - 1];
    uint32_t middle = TWO_OVER_PI[word];
    uint32_t low = TWO_OVER_PI[word + 1];
    if (shift != 0) {
        high = (high << shift) | (middle >> (WORD_BITS - shift));
        middle = (middle << shift) | (low >> (WORD_BITS - shift));
        low = (low << shift) | (TWO_OVER_PI[word + NEXT_WORD_OFFSET] >> (WORD_BITS - shift));
    }

    const uint32_t mantissaBits = (bits & 0x007fffffu) | 0x4f000000u;
    const uint32_t mantissa = static_cast<uint32_t>(__builtin_bit_cast(float, mantissaBits));
    uint64_t product = static_cast<uint64_t>(mantissa) * low;
    product = static_cast<uint64_t>(mantissa) * middle + (product >> WORD_BITS);
    product += static_cast<uint64_t>(mantissa * high) << WORD_BITS;

    // The leading two bits encode the quadrant. Round the remainder to [-1/2, 1/2).
    constexpr uint32_t QUADRANT_SHIFT = 62;
    constexpr uint64_t QUARTER_TURN = 1ULL << QUADRANT_SHIFT;
    quadrant = static_cast<int32_t>(product >> QUADRANT_SHIFT);
    product &= QUARTER_TURN - 1;
    if (product & (QUARTER_TURN >> 1)) {
        product -= QUARTER_TURN;
        ++quadrant;
    }
    const int64_t remainder = __builtin_bit_cast(int64_t, product);
    // Retain CANN's two-step rounding for remainders near an FP32 midpoint.
    const int64_t remainderHigh = static_cast<int64_t>(static_cast<float>(remainder));
    const int64_t remainderLow = static_cast<int64_t>(static_cast<float>(remainder - remainderHigh));
    constexpr float HALF_PI_OVER_2_POW_62 = 3.4061215800865545e-19f;
    const float reduced = (remainderHigh + remainderLow) * HALF_PI_OVER_2_POW_62;
    if (x < 0.0f) {
        quadrant = -quadrant;
        return -reduced;
    }
    return reduced;
}

__simt_callee__ AICORE inline float CodyWaite(float x, int32_t& quadrant)
{
    constexpr float ROUND_OFFSET = 12582912.0f;
    const float rounded = __fma(x, 0.636619747f, ROUND_OFFSET);
    quadrant = __builtin_bit_cast(int32_t, rounded);
    const float multiple = rounded - ROUND_OFFSET;
    x = __fma(multiple, -1.57079601f, x);
    x = __fma(multiple, -3.13916473e-7f, x);
    return __fma(multiple, -5.39030253e-15f, x);
}

__simt_callee__ AICORE inline float ReduceAngle(float x, float threshold, int32_t& quadrant)
{
    // Convert infinities to NaN before range reduction.
    x = __fma(x, 0.0f, x);
    return __fabsf(x) > threshold ? PayneHanek(x, quadrant) : CodyWaite(x, quadrant);
}

template <typename Op>
__simt_vf__ AICORE LAUNCH_BOUND(THREAD_COUNT) inline void UnaryKernel(__ubuf__ float* dst, __ubuf__ const float* src,
                                                                      uint32_t rows, uint32_t cols,
                                                                      uint32_t dstRowStride, uint32_t dstColStride,
                                                                      uint32_t srcRowStride, uint32_t srcColStride)
{
    const uint32_t count = rows * cols;
    for (uint32_t index = threadIdx.x; index < count; index += blockDim.x) {
        const uint32_t row = index / cols;
        const uint32_t col = index % cols;
        dst[row * dstRowStride + col * dstColStride] = Op::Compute(src[row * srcRowStride + col * srcColStride]);
    }
}

template <typename Op, typename T0, typename T1>
TILEOP void LaunchUnary(T0 dst, T1 src)
{
    static_assert(std::is_same_v<typename T0::Type, float> && std::is_same_v<typename T1::Type, float>);
    const auto dstLayout = dst.GetLayout();
    const auto srcLayout = src.GetLayout();
    const auto shape0 = dstLayout.template GetShapeDim<DIM_1ST, MAX_DIMS>();
    const auto shape1 = dstLayout.template GetShapeDim<DIM_2ND, MAX_DIMS>();
    const auto shape2 = dstLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>();
    const uint32_t rows = dstLayout.template GetShapeDim<DIM_4TH, MAX_DIMS>();
    const uint32_t cols = dstLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>();
    if (shape0 == 0 || shape1 == 0 || shape2 == 0 || rows == 0 || cols == 0) {
        return;
    }
    const uint32_t dstRowStride = dstLayout.template GetStrideDim<DIM_4TH, MAX_DIMS>();
    const uint32_t dstColStride = dstLayout.template GetStrideDim<DIM_5TH, MAX_DIMS>();
    const uint32_t srcRowStride = srcLayout.template GetStrideDim<DIM_4TH, MAX_DIMS>();
    const uint32_t srcColStride = srcLayout.template GetStrideDim<DIM_5TH, MAX_DIMS>();
    auto* dstPtr = reinterpret_cast<__ubuf__ float*>(dst.GetAddr());
    auto* srcPtr = reinterpret_cast<__ubuf__ const float*>(src.GetAddr());

    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    for (LoopVar i = 0; i < shape0; ++i) {
        for (LoopVar j = 0; j < shape1; ++j) {
            for (LoopVar k = 0; k < shape2; ++k) {
                const auto offsets = TileOffset(i, j, k);
                cce::async_invoke<UnaryKernel<Op>>(cce::dim3{THREAD_COUNT}, dstPtr + GenTileOffset(dst, offsets),
                                                   srcPtr + GenTileOffset(src, offsets), rows, cols, dstRowStride,
                                                   dstColStride, srcRowStride, srcColStride);
            }
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
}

} // namespace TrigSimt
#endif

#endif // TILEOP_TILE_OPERATOR_TRIG_SIMT_H
