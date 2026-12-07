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
 * \file sin.h
 * \brief Vector sine tile operation.
 */

#ifndef TILEOP_TILE_OPERATOR_VEC_UNARY_SIN_H
#define TILEOP_TILE_OPERATOR_VEC_UNARY_SIN_H

#include "sincos.h"
#include "trig_simt.h"

#define OP_TILE_OP_SIN TSin

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
struct SinSimtOp {
    __simt_callee__ AICORE static inline float Compute(float x)
    {
        int32_t quadrant;
        const float reduced = TrigSimt::ReduceAngle(x, 71476.0625f, quadrant);
        const float square = reduced * reduced;
        float sinPoly = __fma(square, 2.86567956e-6f, -1.98559923e-4f);
        sinPoly = __fma(square, sinPoly, 8.33338592e-3f);
        sinPoly = __fma(square, sinPoly, -1.66666672e-1f);
        const float sinValue = __fma(sinPoly, __fma(reduced, square, 0.0f), reduced);
        float cosPoly = __fma(square, 2.44677067e-5f, -1.38877297e-3f);
        cosPoly = __fma(square, cosPoly, 4.16666567e-2f);
        cosPoly = __fma(square, cosPoly, -0.5f);
        const float cosValue = __fma(square, cosPoly, 1.0f);
        // Quadrant bit 1 flips the sign of the result.
        constexpr int32_t QUADRANT_SIGN_MASK = 2;
        const float result = (quadrant & 1) ? cosValue : sinValue;
        return (quadrant & QUADRANT_SIGN_MASK) ? -result : result;
    }
};

template <typename T0, typename T1>
TILEOP void TSin(T0 dst, T1 src)
{
    TrigSimt::LaunchUnary<SinSimtOp>(dst, src);
}
#endif

template <typename T0, typename T1, typename T2>
TILEOP void TSin(T0 dst, T1 tmp, T2 src)
{
    TrigCompute<UnaryOp::SIN>(dst, tmp, src);
}

#endif // TILEOP_TILE_OPERATOR_VEC_UNARY_SIN_H
