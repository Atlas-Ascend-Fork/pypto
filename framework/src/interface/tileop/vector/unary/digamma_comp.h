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
 * \file digamma_comp.h
 * \brief Digamma constants, coefficient tables and compensated arithmetic primitives.
 */

#ifndef TILEOP_TILE_OPERATOR_VEC_UNARY_DIGAMMA_COMP_H
#define TILEOP_TILE_OPERATOR_VEC_UNARY_DIGAMMA_COMP_H

#include "basic.h"
#include "tileop_common.h"
#include "utils/sync.h"
#include <cmath>

constexpr float MIN_NEG_WITH_FLOAT = -8388608.0f;
constexpr float ZERO = 0.0f;
constexpr float ONE = 1.0f;
constexpr float NEG_ONE = -1.0f;
constexpr float TWO = 2.0f;
constexpr float HALF = 0.5f;
constexpr float RECURRENCE_SHIFT = 10.0f;
constexpr float PSI_10 = 2.251752589066721f;
constexpr float DIGAMMA_CORRECTION_MAX = 0x1.0p+57f;
constexpr float SPLIT_FACTOR = 4097.0f; // 2^12 + 1
constexpr float REDUCE_BOUND = 1.3984375f;
constexpr float ASYM_INIT = 1.0f / 12.0f;
// Two-float constants: value ~= main + residual; the last two fields support compensated multiplication.
constexpr float DIGAMMA_CONSTANTS[][TileOp::NUM_VALUE_4] = {
    {0x1.921fb60000000p+1f, -0x1.777a5c0000000p-24f, 0x1.9220000000000p+1f, -0x1.2800000000000p-17f},
    {0x1.0000000000000p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f},
    {0x1.0000000000000p-1f, 0x0.0p+0f, 0x1.0000000000000p-1f, 0x0.0p+0f},
    {-0x1.0000000000000p+0f, 0x0.0p+0f, -0x1.0000000000000p+0f, 0x0.0p+0f},
    {0x1.62e4300000000p-1f, -0x1.05c6100000000p-29f, 0x1.62e0000000000p-1f, 0x1.0c00000000000p-15f},
    {-0x1.00ea340000000p-2f, -0x1.1710660000000p-27f, -0x1.00e0000000000p-2f, -0x1.4680000000000p-15f},
    {0x1.5575b00000000p-2f, 0x1.7c016e0000000p-27f, 0x1.5580000000000p-2f, -0x1.4a00000000000p-15f},
    {-0x1.fffff00000000p-2f, 0x1.beb7dc0000000p-27f, -0x1.0000000000000p-1f, 0x1.0000000000000p-22f},
};

constexpr float DIGAMMA_SIN_COEFFICIENTS[][TileOp::NUM_VALUE_4] = {
    {0x1.0000000000000p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f},
    {-0x1.5555560000000p-3f, 0x1.5555560000000p-28f, -0x1.5560000000000p-3f, 0x1.5540000000000p-16f},
    {0x1.1111120000000p-7f, -0x1.ddddde0000000p-32f, 0x1.1120000000000p-7f, -0x1.ddc0000000000p-20f},
    {-0x1.a01a020000000p-13f, 0x1.7f97fa0000000p-39f, -0x1.a020000000000p-13f, 0x1.7f80000000000p-27f},
    {0x1.71de3a0000000p-19f, 0x1.55b1cc0000000p-45f, 0x1.71e0000000000p-19f, -0x1.c600000000000p-35f},
    {-0x1.ae64560000000p-26f, -0x1.fd51380000000p-52f, -0x1.ae60000000000p-26f, -0x1.1580000000000p-40f},
    {0x1.6124620000000p-33f, -0x1.8af25e0000000p-58f, 0x1.6120000000000p-33f, 0x1.1880000000000p-47f},
    {-0x1.ae7f3e0000000p-41f, -0x1.ccee080000000p-67f, -0x1.ae80000000000p-41f, 0x1.8400000000000p-58f},
    {0x1.952c780000000p-49f, -0x1.f9ea560000000p-74f, 0x1.9520000000000p-49f, 0x1.8f00000000000p-62f},
    {-0x1.2f49b40000000p-57f, -0x1.a050560000000p-83f, -0x1.2f40000000000p-57f, -0x1.3680000000000p-70f},
};

constexpr float DIGAMMA_COS_COEFFICIENTS[][TileOp::NUM_VALUE_4] = {
    {0x1.0000000000000p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f},
    {-0x1.0000000000000p-1f, 0x0.0p+0f, -0x1.0000000000000p-1f, 0x0.0p+0f},
    {0x1.5555560000000p-5f, -0x1.5555560000000p-30f, 0x1.5560000000000p-5f, -0x1.5540000000000p-18f},
    {-0x1.6c16c20000000p-10f, 0x1.27d27e0000000p-35f, -0x1.6c20000000000p-10f, 0x1.27c0000000000p-23f},
    {0x1.a01a020000000p-16f, -0x1.7f97fa0000000p-42f, 0x1.a020000000000p-16f, -0x1.7f80000000000p-30f},
    {-0x1.27e4fc0000000p-22f, 0x1.10ec140000000p-47f, -0x1.27e0000000000p-22f, -0x1.3f00000000000p-36f},
    {0x1.1eed8e0000000p-29f, 0x1.ff1b140000000p-54f, 0x1.1ee0000000000p-29f, 0x1.b1c0000000000p-42f},
    {-0x1.93974a0000000p-37f, -0x1.180f940000000p-62f, -0x1.93a0000000000p-37f, 0x1.16c0000000000p-50f},
    {0x1.ae7f3e0000000p-45f, 0x1.ccee080000000p-71f, 0x1.ae80000000000p-45f, -0x1.8400000000000p-62f},
    {-0x1.6827860000000p-53f, -0x1.dcbecc0000000p-80f, -0x1.6820000000000p-53f, -0x1.e180000000000p-67f},
    {0x1.e542ba0000000p-62f, 0x1.00808a0000000p-88f, 0x1.e540000000000p-62f, 0x1.5d00000000000p-77f},
};

constexpr float DIGAMMA_INVERSE_C_TABLE[][TileOp::NUM_VALUE_4] = {
    {0x1.661ec80000000p+0f, -0x1.81c3100000000p-26f, 0x1.6620000000000p+0f, -0x1.3800000000000p-16f},
    {0x1.571ed40000000p+0f, 0x1.55f1080000000p-25f, 0x1.5720000000000p+0f, -0x1.2c00000000000p-16f},
    {0x1.4953a00000000p+0f, -0x1.e1fdea0000000p-25f, 0x1.4960000000000p+0f, -0x1.8c00000000000p-13f},
    {0x1.3c995c0000000p+0f, -0x1.e8ff900000000p-25f, 0x1.3ca0000000000p+0f, -0x1.a900000000000p-14f},
    {0x1.30d1900000000p+0f, 0x1.910c940000000p-25f, 0x1.30e0000000000p+0f, -0x1.ce00000000000p-13f},
    {0x1.25e2280000000p+0f, -0x1.3d1c580000000p-26f, 0x1.25e0000000000p+0f, 0x1.1400000000000p-15f},
    {0x1.1bb4a40000000p+0f, 0x1.4346880000000p-25f, 0x1.1bc0000000000p+0f, -0x1.6b80000000000p-13f},
    {0x1.1235900000000p+0f, -0x1.eea3480000000p-25f, 0x1.1240000000000p+0f, -0x1.4e00000000000p-13f},
    {0x1.0953f40000000p+0f, 0x1.9900a80000000p-28f, 0x1.0960000000000p+0f, -0x1.8180000000000p-13f},
    {0x1.0000000000000p+0f, 0x0.0p+0f, 0x1.0000000000000p+0f, 0x0.0p+0f},
    {0x1.e608d00000000p-1f, -0x1.32dc2a0000000p-28f, 0x1.e600000000000p-1f, 0x1.1a00000000000p-14f},
    {0x1.ca4b320000000p-1f, -0x1.fb2ac00000000p-30f, 0x1.ca40000000000p-1f, 0x1.6640000000000p-14f},
    {0x1.b203660000000p-1f, -0x1.12a0640000000p-26f, 0x1.b200000000000p-1f, 0x1.b300000000000p-16f},
    {0x1.9c2d160000000p-1f, 0x1.d0d5160000000p-28f, 0x1.9c2000000000p-1f, 0x1.a2c0000000000p-14f},
    {0x1.886e600000000p-1f, 0x1.bc20f60000000p-28f, 0x1.8860000000000p-1f, 0x1.cc00000000000p-14f},
    {0x1.767dd00000000p-1f, -0x1.5596f40000000p-26f, 0x1.7680000000000p-1f, -0x1.1800000000000p-16f},
};

constexpr float DIGAMMA_LOG_C_TABLE[][TileOp::NUM_VALUE_4] = {
    {-0x1.57bf780000000p-2f, -0x1.1955bc0000000p-31f, -0x1.57c0000000000p-2f, 0x1.1000000000000p-19f},
    {-0x1.2bef0a0000000p-2f, -0x1.f01b760000000p-28f, -0x1.2be0000000000p-2f, -0x1.e140000000000p-15f},
    {-0x1.01eae80000000p-2f, 0x1.5d8b320000000p-31f, -0x1.01e0000000000p-2f, -0x1.5d00000000000p-15f},
    {-0x1.b31d8a0000000p-3f, -0x1.a0893a0000000p-29f, -0x1.b320000000000p-3f, 0x1.3b00000000000p-18f},
    {-0x1.6574f00000000p-3f, -0x1.580eec0000000p-28f, -0x1.6580000000000p-3f, 0x1.6200000000000p-16f},
    {-0x1.1aa2bc0000000p-3f, -0x1.e720400000000p-29f, -0x1.1aa0000000000p-3f, -0x1.5e00000000000p-18f},
    {-0x1.a4e76c0000000p-4f, -0x1.d181cc0000000p-29f, -0x1.a4e0000000000p-4f, -0x1.db00000000000p-18f},
    {-0x1.1973c60000000p-4f, 0x1.67b8cc0000000p-30f, -0x1.1980000000000p-4f, 0x1.8740000000000p-17f},
    {-0x1.252f440000000p-5f, 0x1.c7bcf80000000p-31f, -0x1.2520000000000p-5f, -0x1.e880000000000p-18f},
    {0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f, 0x0.0p+0f},
    {0x1.aa5aa60000000p-5f, -0x1.06d33e0000000p-32f, 0x1.aa6000000000p-5f, -0x1.5680000000000p-19f},
    {0x1.c5e53a0000000p-4f, 0x1.46c5d60000000p-29f, 0x1.c5e0000000000p-4f, 0x1.4e80000000000p-18f},
    {0x1.526e580000000p-3f, -0x1.1be4a00000000p-28f, 0x1.5260000000000p-3f, 0x1.cb00000000000p-16f},
    {0x1.bc28600000000p-3f, 0x1.a448ee0000000p-28f, 0x1.bc2000000000p-3f, 0x1.0c00000000000p-16f},
    {0x1.1058bc0000000p-2f, 0x1.140fdc0000000p-27f, 0x1.1060000000000p-2f, -0x1.d100000000000p-16f},
    {0x1.4043060000000p-2f, -0x1.09223e0000000p-27f, 0x1.4040000000000p-2f, 0x1.8300000000000p-17f},
};

constexpr float DIGAMMA_LOOKUP_BOUNDARIES[] = {
    0x1.6600000000000p-1f, 0x1.7600000000000p-1f, 0x1.8600000000000p-1f, 0x1.9600000000000p-1f,
    0x1.a600000000000p-1f, 0x1.b600000000000p-1f, 0x1.c600000000000p-1f, 0x1.d600000000000p-1f,
    0x1.e600000000000p-1f, 0x1.f600000000000p-1f, 0x1.0600000000000p+0f, 0x1.1600000000000p+0f,
    0x1.2600000000000p+0f, 0x1.3600000000000p+0f, 0x1.4600000000000p+0f, 0x1.5600000000000p+0f,
};
constexpr float DIGAMMA_REDUCE_BOUNDARIES[] = {
    0x1.0p+64f, 0x1.0p+32f, 0x1.0p+16f, 0x1.0p+8f, 0x1.0p+4f, 0x1.0p+2f, 0x1.0p+1f,
};
constexpr float DIGAMMA_REDUCE_SCALES[] = {
    0x1.0p-64f, 0x1.0p-32f, 0x1.0p-16f, 0x1.0p-8f, 0x1.0p-4f, 0x1.0p-2f, 0x1.0p-1f,
};
constexpr float DIGAMMA_REDUCE_EXPONENTS[] = {
    64.0f, 32.0f, 16.0f, 8.0f, 4.0f, 2.0f, 1.0f,
};
constexpr float DIGAMMA_ASYMPTOTIC_COEFFICIENTS[] = {
    -691.0f / 32760.0f, 1.0f / 132.0f, -1.0f / 240.0f, 1.0f / 252.0f, -1.0f / 120.0f, 1.0f / 12.0f,
};
template <typename TileType>
TILEOP void DigammaSet(TileType outHi, TileType outLo, const float* value)
{
    // Load a two-float constant.
    pto::TEXPANDS(outHi, value[0]);
    SyncV();
    pto::TEXPANDS(outLo, value[1]);
    SyncV();
}

template <typename TileType>
TILEOP void DigammaLift(TileType outHi, TileType outLo, TileType src)
{
    // Lift fp32 to (src, 0).
    pto::TMULS(outHi, src, ONE);
    SyncV();
    pto::TEXPANDS(outLo, ZERO);
    SyncV();
}

template <typename TileType>
TILEOP void DigammaNormalize(TileType outHi, TileType outLo, TileType value, TileType error, TileType tmp6,
                             TileType tmp7)
{
    // Normalize: outHi + outLo ~= value + error.
    pto::TADD(outHi, value, error);
    SyncV();
    pto::TSUB(tmp6, outHi, value);
    SyncV();
    pto::TSUB(tmp7, outHi, tmp6);
    SyncV();
    pto::TSUB(tmp7, value, tmp7);
    SyncV();
    pto::TSUB(tmp6, error, tmp6);
    SyncV();
    pto::TADD(outLo, tmp7, tmp6);
    SyncV();
}

template <typename TileType>
TILEOP void DigammaAdd(TileType outHi, TileType outLo, TileType lhsHi, TileType lhsLo, TileType rhsHi, TileType rhsLo,
                       TileType tmp0, TileType tmp1, TileType tmp2, TileType tmp6, TileType tmp7)
{
    // Compensated two-float addition.
    pto::TADD(tmp0, lhsHi, rhsHi);
    SyncV();
    pto::TSUB(tmp1, tmp0, lhsHi);
    SyncV();
    pto::TSUB(tmp2, tmp0, tmp1);
    SyncV();
    pto::TSUB(tmp2, lhsHi, tmp2);
    SyncV();
    pto::TSUB(tmp1, rhsHi, tmp1);
    SyncV();
    pto::TADD(tmp2, tmp2, tmp1);
    SyncV();
    pto::TADD(tmp2, tmp2, lhsLo);
    SyncV();
    pto::TADD(tmp2, tmp2, rhsLo);
    SyncV();
    DigammaNormalize(outHi, outLo, tmp0, tmp2, tmp6, tmp7);
}

template <typename TileType>
TILEOP void DigammaAdd(TileType outHi, TileType outLo, TileType lhsHi, TileType lhsLo, const float* rhs, TileType tmp0,
                       TileType tmp1, TileType tmp2, TileType tmp3, TileType tmp6, TileType tmp7)
{
    // Add a two-float constant.
    pto::TADDS(tmp0, lhsHi, rhs[0]);
    SyncV();
    pto::TSUB(tmp1, tmp0, lhsHi);
    SyncV();
    pto::TSUB(tmp2, tmp0, tmp1);
    SyncV();
    pto::TSUB(tmp2, lhsHi, tmp2);
    SyncV();
    pto::TEXPANDS(tmp3, rhs[0]);
    SyncV();
    pto::TSUB(tmp1, tmp3, tmp1);
    SyncV();
    pto::TADD(tmp2, tmp2, tmp1);
    SyncV();
    pto::TADD(tmp2, tmp2, lhsLo);
    SyncV();
    pto::TADDS(tmp2, tmp2, rhs[1]);
    SyncV();
    DigammaNormalize(outHi, outLo, tmp0, tmp2, tmp6, tmp7);
}

template <typename TileType>
TILEOP void DigammaSplit(TileType outHi, TileType outLo, TileType src, TileType tmp6, TileType tmp7)
{
    // Dekker split: src = outHi + outLo, using 4097 = 2^12 + 1.
    pto::TMULS(tmp7, src, SPLIT_FACTOR);
    SyncV();
    pto::TSUB(tmp6, tmp7, src);
    SyncV();
    pto::TSUB(outHi, tmp7, tmp6);
    SyncV();
    pto::TSUB(outLo, src, outHi);
    SyncV();
}

template <typename TileType>
TILEOP void DigammaMul(TileType outHi, TileType outLo, TileType lhsHi, TileType lhsLo, TileType rhsHi, TileType rhsLo,
                       TileType tmp0, TileType tmp1, TileType tmp2, TileType tmp3, TileType tmp4, TileType tmp5,
                       TileType tmp6, TileType tmp7)
{
    // Compensated two-float multiplication:
    // result ~= lhsHi*rhsHi + lhsHi*rhsLo + lhsLo*rhsHi.
    // Recover the lhsHi*rhsHi rounding error with Dekker splits.
    pto::TMUL(tmp0, lhsHi, rhsHi);
    SyncV();
    DigammaSplit(tmp1, tmp2, lhsHi, tmp6, tmp7);
    DigammaSplit(tmp3, tmp4, rhsHi, tmp6, tmp7);
    pto::TMUL(tmp5, tmp1, tmp3);
    SyncV();
    pto::TSUB(tmp5, tmp5, tmp0);
    SyncV();
    pto::TMUL(tmp6, tmp1, tmp4);
    SyncV();
    pto::TADD(tmp5, tmp5, tmp6);
    SyncV();
    pto::TMUL(tmp6, tmp2, tmp3);
    SyncV();
    pto::TADD(tmp5, tmp5, tmp6);
    SyncV();
    pto::TMUL(tmp6, tmp2, tmp4);
    SyncV();
    pto::TADD(tmp5, tmp5, tmp6);
    SyncV();
    pto::TMUL(tmp6, lhsHi, rhsLo);
    SyncV();
    pto::TADD(tmp5, tmp5, tmp6);
    SyncV();
    pto::TMUL(tmp6, lhsLo, rhsHi);
    SyncV();
    pto::TADD(tmp5, tmp5, tmp6);
    SyncV();
    DigammaNormalize(outHi, outLo, tmp0, tmp5, tmp6, tmp7);
}

template <typename TileType>
TILEOP void DigammaMul(TileType outHi, TileType outLo, TileType lhsHi, TileType lhsLo, const float* rhs, TileType tmp0,
                       TileType tmp1, TileType tmp2, TileType tmp5, TileType tmp6, TileType tmp7)
{
    // Multiply by a two-float constant.
    pto::TMULS(tmp0, lhsHi, rhs[0]);
    SyncV();
    DigammaSplit(tmp1, tmp2, lhsHi, tmp6, tmp7);
    pto::TMULS(tmp5, tmp1, rhs[TileOp::NUM_VALUE_2]);
    SyncV();
    pto::TSUB(tmp5, tmp5, tmp0);
    SyncV();
    pto::TMULS(tmp6, tmp1, rhs[TileOp::NUM_VALUE_3]);
    SyncV();
    pto::TADD(tmp5, tmp5, tmp6);
    SyncV();
    pto::TMULS(tmp6, tmp2, rhs[TileOp::NUM_VALUE_2]);
    SyncV();
    pto::TADD(tmp5, tmp5, tmp6);
    SyncV();
    pto::TMULS(tmp6, tmp2, rhs[TileOp::NUM_VALUE_3]);
    SyncV();
    pto::TADD(tmp5, tmp5, tmp6);
    SyncV();
    pto::TMULS(tmp6, lhsHi, rhs[1]);
    SyncV();
    pto::TADD(tmp5, tmp5, tmp6);
    SyncV();
    pto::TMULS(tmp6, lhsLo, rhs[0]);
    SyncV();
    pto::TADD(tmp5, tmp5, tmp6);
    SyncV();
    DigammaNormalize(outHi, outLo, tmp0, tmp5, tmp6, tmp7);
}

template <typename TileType>
TILEOP void DigammaDiv(TileType outHi, TileType outLo, TileType lhsHi, TileType lhsLo, TileType rhsHi, TileType rhsLo,
                       TileType tmp0, TileType tmp1, TileType tmp2, TileType tmp3, TileType tmp4, TileType tmp5,
                       TileType tmp6, TileType tmp7, TileType tmp8, TileType tmp9, TileType tmp10)
{
    // Two-float division with one residual correction:
    // q0 = lhsHi / rhsHi
    // r  = lhs - rhs*q0
    // q1 = r / rhsHi
    // result ~= q0 + q1
    pto::TDIV(tmp8, lhsHi, rhsHi);
    SyncV();
    DigammaLift(tmp9, tmp10, tmp8);
    DigammaMul(tmp9, tmp10, rhsHi, rhsLo, tmp9, tmp10, tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7);
    pto::TMULS(tmp9, tmp9, NEG_ONE);
    SyncV();
    pto::TMULS(tmp10, tmp10, NEG_ONE);
    SyncV();
    DigammaAdd(tmp9, tmp10, lhsHi, lhsLo, tmp9, tmp10, tmp0, tmp1, tmp2, tmp6, tmp7);
    pto::TADD(tmp0, tmp9, tmp10);
    SyncV();
    pto::TDIV(tmp10, tmp0, rhsHi);
    SyncV();
    DigammaNormalize(outHi, outLo, tmp8, tmp10, tmp6, tmp7);
}

template <typename TileType, typename MaskTile>
TILEOP void DigammaSelect(TileType out, TileType src0, TileType src1, TileType tmp7, TileType tmp10, MaskTile mask)
{
    // Select src0 when mask is true; tmp7 is the output and tmp10 is TSEL scratch.
    pto::TSEL(tmp7, mask, src0, src1, tmp10);
    SyncV();
    pto::TMULS(out, tmp7, ONE);
    SyncV();
}

#endif // TILEOP_TILE_OPERATOR_VEC_UNARY_DIGAMMA_COMP_H
