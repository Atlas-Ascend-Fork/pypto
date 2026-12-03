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
 * \file digamma.h
 * \brief Unary tile operation implementations.
 */

#ifndef TILEOP_TILE_OPERATOR_VEC_UNARY_DIGAMMA_H
#define TILEOP_TILE_OPERATOR_VEC_UNARY_DIGAMMA_H

#include "basic.h"
#include "tileop_common.h"
#include "utils/sync.h"
#include <cmath>
#include "digamma_comp.h"

template <typename TileType, typename MaskTile>
TILEOP void DigammaReduce(TileType outHi, TileType outLo, TileType src, TileType tmp1, TileType tmp2, TileType tmp7,
                          TileType tmp10, MaskTile mask)
{
    // Reduce src = 2^k * z and store k in outLo.
    // The 64/32/.../1 stages cover all finite positive fp32 values.
    DigammaLift(outHi, outLo, src);
    for (int i = 0; i < TileOp::NUM_VALUE_7; ++i) {
        pto::TCMPS(mask, outHi, DIGAMMA_REDUCE_BOUNDARIES[i], pto::CmpMode::GE);
        SyncV();
        pto::TADDS(tmp1, outLo, DIGAMMA_REDUCE_EXPONENTS[i]);
        SyncV();
        pto::TMULS(tmp2, outHi, DIGAMMA_REDUCE_SCALES[i]);
        SyncV();
        DigammaSelect(outLo, tmp1, outLo, tmp7, tmp10, mask);
        DigammaSelect(outHi, tmp2, outHi, tmp7, tmp10, mask);
    }
    // Apply the final reduction for the log lookup interval.
    pto::TCMPS(mask, outHi, REDUCE_BOUND, pto::CmpMode::GE);
    SyncV();
    pto::TADDS(tmp1, outLo, ONE);
    SyncV();
    pto::TMULS(tmp2, outHi, HALF);
    SyncV();
    DigammaSelect(outLo, tmp1, outLo, tmp7, tmp10, mask);
    DigammaSelect(outHi, tmp2, outHi, tmp7, tmp10, mask);
}

template <typename TileType, typename MaskTile>
TILEOP void DigammaLookup(TileType outHi, TileType outLo, TileType src, const float table[][TileOp::NUM_VALUE_4],
                          TileType tmp0, TileType tmp7, TileType tmp10, MaskTile mask)
{
    // Select a two-float table entry for src.
    DigammaSet(outHi, outLo, table[0]);
    for (int i = 1; i < TileOp::NUM_VALUE_16; ++i) {
        pto::TCMPS(mask, src, DIGAMMA_LOOKUP_BOUNDARIES[i], pto::CmpMode::GE);
        SyncV();
        pto::TEXPANDS(tmp0, table[i][0]);
        SyncV();
        DigammaSelect(outHi, tmp0, outHi, tmp7, tmp10, mask);
        pto::TEXPANDS(tmp0, table[i][1]);
        SyncV();
        DigammaSelect(outLo, tmp0, outLo, tmp7, tmp10, mask);
    }
}

template <typename TileType, typename SrcTile, typename MaskTile>
TILEOP void DigammaReflection(TileType cot, SrcTile src, TileType tmp0, TileType tmp1, TileType tmp2, TileType tmp3,
                              TileType tmp4, TileType tmp5, TileType tmp6, TileType tmp7, TileType tmp8, TileType tmp9,
                              TileType tmp10, TileType tmp11, TileType tmp12, TileType tmp13, TileType tmp14,
                              TileType tmp15, TileType tmp16, TileType tmp17, TileType tmp18, MaskTile tmp20)
{
    // Reflection: psi(x) = psi(1-x) - pi*cot(pi*x).
    // Reduce with k = round(2*x), r = (2*x-k)/2, and t = pi*r.
    // Then t is in [-pi/4, pi/4].
    pto::TMULS(tmp17, src, TWO);
    SyncV();
    pto::TCVT(tmp18, tmp17, pto::RoundMode::CAST_RINT);
    SyncV();
    pto::TSUB(tmp11, tmp17, tmp18);
    SyncV();
    pto::TMULS(tmp11, tmp11, HALF);
    SyncV();
    pto::TEXPANDS(tmp12, ZERO);
    SyncV();

    // parity = k - 2*floor(k/2), either 0 or 1.
    pto::TMULS(tmp0, tmp18, HALF);
    SyncV();
    pto::TCVT(tmp1, tmp0, pto::RoundMode::CAST_FLOOR);
    SyncV();
    pto::TMULS(tmp0, tmp1, TWO);
    SyncV();
    pto::TSUB(cot, tmp18, tmp0);
    SyncV();

    // t = pi*r, square = t*t.
    DigammaMul(tmp11, tmp12, tmp11, tmp12, DIGAMMA_CONSTANTS[0], tmp0, tmp1, tmp2, tmp5, tmp6, tmp7);
    DigammaMul(tmp13, tmp14, tmp11, tmp12, tmp11, tmp12, tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7);

    // Horner evaluation: sin(t) ~= t * P(t^2).
    DigammaSet(tmp15, tmp16, DIGAMMA_SIN_COEFFICIENTS[TileOp::NUM_VALUE_9]);
    for (int j = TileOp::NUM_VALUE_8; j >= 0; --j) {
        DigammaMul(tmp15, tmp16, tmp15, tmp16, tmp13, tmp14, tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7);
        DigammaAdd(tmp15, tmp16, tmp15, tmp16, DIGAMMA_SIN_COEFFICIENTS[j], tmp0, tmp1, tmp2, tmp3, tmp6, tmp7);
    }
    DigammaMul(tmp15, tmp16, tmp15, tmp16, tmp11, tmp12, tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7);

    // Horner evaluation: cos(t) ~= Q(t^2).
    DigammaSet(tmp11, tmp12, DIGAMMA_COS_COEFFICIENTS[TileOp::NUM_VALUE_10]);
    for (int j = TileOp::NUM_VALUE_9; j >= 0; --j) {
        DigammaMul(tmp11, tmp12, tmp11, tmp12, tmp13, tmp14, tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7);
        DigammaAdd(tmp11, tmp12, tmp11, tmp12, DIGAMMA_COS_COEFFICIENTS[j], tmp0, tmp1, tmp2, tmp3, tmp6, tmp7);
    }

    // Even k: -pi*cos(t)/sin(t); odd k: pi*sin(t)/cos(t).
    pto::TCMPS(tmp20, cot, HALF, pto::CmpMode::GE);
    SyncV();
    pto::TMULS(tmp8, tmp11, NEG_ONE);
    SyncV();
    pto::TMULS(tmp9, tmp12, NEG_ONE);
    SyncV();
    DigammaSelect(tmp13, tmp15, tmp8, tmp7, tmp10, tmp20);
    DigammaSelect(tmp14, tmp16, tmp9, tmp7, tmp10, tmp20);
    DigammaSelect(tmp8, tmp11, tmp15, tmp7, tmp10, tmp20);
    DigammaSelect(tmp9, tmp12, tmp16, tmp7, tmp10, tmp20);
    pto::TMULS(tmp11, tmp8, ONE);
    SyncV();
    pto::TMULS(tmp12, tmp9, ONE);
    SyncV();
    DigammaDiv(tmp15, tmp16, tmp13, tmp14, tmp11, tmp12, tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7, tmp8, tmp9,
               tmp10);
    DigammaMul(tmp15, tmp16, tmp15, tmp16, DIGAMMA_CONSTANTS[0], tmp0, tmp1, tmp2, tmp5, tmp6, tmp7);
    pto::TADD(cot, tmp15, tmp16);
    SyncV();
}

template <typename TileType, typename MaskTile>
TILEOP void DigammaPositive(TileType out, TileType tmp0, TileType tmp1, TileType tmp2, TileType tmp3, TileType tmp4,
                            TileType tmp5, TileType tmp6, TileType tmp7, TileType tmp8, TileType tmp9, TileType tmp10,
                            TileType tmp11, TileType tmp12, TileType tmp13, TileType tmp14, TileType tmp15,
                            TileType tmp16, TileType tmp17, TileType tmp18, MaskTile tmp20, MaskTile tmp21)
{
    // Shift positive x to w >= 10:
    // psi(w+1) = psi(w) + 1/w
    // psi(x) = psi(w) - sum(1/(x+i)).
    pto::TEXPANDS(tmp18, ZERO);
    SyncV();
    for (int j = 0; j < TileOp::NUM_VALUE_10; ++j) {
        // Use 1 as the inactive denominator to avoid invalid compensated division.
        pto::TCMPS(tmp21, tmp17, RECURRENCE_SHIFT, pto::CmpMode::LT);
        SyncV();
        pto::TEXPANDS(tmp2, ONE);
        SyncV();
        DigammaSelect(tmp2, tmp17, tmp2, tmp7, tmp10, tmp21);
        DigammaSet(tmp11, tmp12, DIGAMMA_CONSTANTS[1]);
        DigammaLift(tmp13, tmp14, tmp2);
        DigammaDiv(tmp11, tmp12, tmp11, tmp12, tmp13, tmp14, tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7, tmp8, tmp9,
                   tmp10);
        pto::TADD(tmp0, tmp11, tmp12);
        SyncV();
        pto::TSUB(tmp1, tmp18, tmp0);
        SyncV();
        pto::TADDS(tmp2, tmp17, ONE);
        SyncV();
        DigammaSelect(tmp18, tmp1, tmp18, tmp7, tmp10, tmp21);
        DigammaSelect(tmp17, tmp2, tmp17, tmp7, tmp10, tmp21);
    }
    // Save the exact w == 10 recurrence result.
    pto::TADDS(out, tmp18, PSI_10);
    SyncV();

    // Compute log(w):
    // w = 2^k*z
    // log(w) = k*ln(2) + log(c) + log(z/c).
    // Look up 1/c and log(c) from the interval containing z.
    DigammaReduce(tmp13, tmp14, tmp17, tmp1, tmp2, tmp7, tmp10, tmp20);
    DigammaLookup(tmp11, tmp12, tmp13, DIGAMMA_INVERSE_C_TABLE, tmp0, tmp7, tmp10, tmp20);
    pto::TEXPANDS(tmp14, ZERO);
    SyncV();
    // Approximate log(1+r), where r = z/c - 1.
    DigammaMul(tmp11, tmp12, tmp13, tmp14, tmp11, tmp12, tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7);
    DigammaAdd(tmp11, tmp12, tmp11, tmp12, DIGAMMA_CONSTANTS[TileOp::NUM_VALUE_3], tmp0, tmp1, tmp2, tmp3, tmp6, tmp7);
    DigammaMul(tmp13, tmp14, tmp11, tmp12, tmp11, tmp12, tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7);
    DigammaMul(tmp15, tmp16, tmp11, tmp12, DIGAMMA_CONSTANTS[TileOp::NUM_VALUE_6], tmp0, tmp1, tmp2, tmp5, tmp6, tmp7);
    DigammaAdd(tmp15, tmp16, tmp15, tmp16, DIGAMMA_CONSTANTS[TileOp::NUM_VALUE_7], tmp0, tmp1, tmp2, tmp3, tmp6, tmp7);
    DigammaMul(tmp8, tmp9, tmp13, tmp14, DIGAMMA_CONSTANTS[TileOp::NUM_VALUE_5], tmp0, tmp1, tmp2, tmp5, tmp6, tmp7);
    DigammaAdd(tmp15, tmp16, tmp8, tmp9, tmp15, tmp16, tmp0, tmp1, tmp2, tmp6, tmp7);
    DigammaMul(tmp15, tmp16, tmp15, tmp16, tmp13, tmp14, tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7);

    // Reduce w again and assemble log(w).
    DigammaReduce(tmp13, tmp14, tmp17, tmp1, tmp2, tmp7, tmp10, tmp20);
    DigammaLookup(tmp8, tmp9, tmp13, DIGAMMA_LOG_C_TABLE, tmp0, tmp7, tmp10, tmp20);
    pto::TMULS(tmp13, tmp14, ONE);
    SyncV();
    pto::TEXPANDS(tmp14, ZERO);
    SyncV();
    DigammaMul(tmp13, tmp14, tmp13, tmp14, DIGAMMA_CONSTANTS[TileOp::NUM_VALUE_4], tmp0, tmp1, tmp2, tmp5, tmp6, tmp7);
    DigammaAdd(tmp13, tmp14, tmp8, tmp9, tmp13, tmp14, tmp0, tmp1, tmp2, tmp6, tmp7);
    DigammaAdd(tmp13, tmp14, tmp13, tmp14, tmp11, tmp12, tmp0, tmp1, tmp2, tmp6, tmp7);
    DigammaAdd(tmp15, tmp16, tmp15, tmp16, tmp13, tmp14, tmp0, tmp1, tmp2, tmp6, tmp7);
    pto::TADD(tmp0, tmp15, tmp16);
    SyncV();
    pto::TADD(tmp18, tmp18, tmp0);
    SyncV();

    // Use the original w for log and min(w, 2^57) for safe asymptotic corrections.
    // Above 2^57, the omitted correction is below fp32 resolution.
    pto::TCMPS(tmp20, tmp17, DIGAMMA_CORRECTION_MAX, pto::CmpMode::GT);
    SyncV();
    pto::TEXPANDS(tmp2, DIGAMMA_CORRECTION_MAX);
    SyncV();
    DigammaSelect(tmp17, tmp2, tmp17, tmp7, tmp10, tmp20);

    // Add the asymptotic term -1/(2*w).
    DigammaSet(tmp11, tmp12, DIGAMMA_CONSTANTS[TileOp::NUM_VALUE_2]);
    DigammaLift(tmp13, tmp14, tmp17);
    DigammaDiv(tmp11, tmp12, tmp11, tmp12, tmp13, tmp14, tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7, tmp8, tmp9,
               tmp10);
    pto::TADD(tmp0, tmp11, tmp12);
    SyncV();
    pto::TSUB(tmp18, tmp18, tmp0);
    SyncV();

    // Bernoulli correction with z = 1/(w*w):
    // psi(w) ~= log(w) - 1/(2*w)
    //           - z*(1/12 - z*(1/120 - z*(1/252 - ...))).
    pto::TMUL(tmp0, tmp17, tmp17);
    SyncV();
    DigammaLift(tmp13, tmp14, tmp0);
    DigammaSet(tmp11, tmp12, DIGAMMA_CONSTANTS[1]);
    DigammaDiv(tmp11, tmp12, tmp11, tmp12, tmp13, tmp14, tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7, tmp8, tmp9,
               tmp10);
    pto::TADD(tmp11, tmp11, tmp12);
    SyncV();
    pto::TEXPANDS(tmp12, ASYM_INIT);
    SyncV();
    for (int j = 0; j < TileOp::NUM_VALUE_6; ++j) {
        pto::TMUL(tmp12, tmp12, tmp11);
        SyncV();
        pto::TADDS(tmp12, tmp12, DIGAMMA_ASYMPTOTIC_COEFFICIENTS[j]);
        SyncV();
    }
    pto::TMUL(tmp0, tmp12, tmp11);
    SyncV();
    pto::TSUB(tmp18, tmp18, tmp0);
    SyncV();

    // Use the saved recurrence result for w == 10; otherwise use the asymptotic result.
    pto::TCMPS(tmp20, tmp17, RECURRENCE_SHIFT, pto::CmpMode::EQ);
    SyncV();
    DigammaSelect(tmp1, out, tmp18, tmp7, tmp10, tmp20);
    pto::TMULS(out, tmp1, ONE);
    SyncV();
}

template <bool CanonicalNan, typename DstTile, typename SrcTile, typename TileType, typename MaskTile>
TILEOP void DigammaCompute(DstTile dst, SrcTile src, TileType tmp0, TileType tmp1, TileType tmp2, TileType tmp3,
                           TileType tmp4, TileType tmp5, TileType tmp6, TileType tmp7, TileType tmp8, TileType tmp9,
                           TileType tmp10, TileType tmp11, TileType tmp12, TileType tmp13, TileType tmp14,
                           TileType tmp15, TileType tmp16, TileType tmp17, TileType tmp18, TileType tmp19,
                           MaskTile tmp20, MaskTile tmp21)
{
    // Compute the negative candidate: psi(1-x) - pi*cot(pi*x).
    DigammaReflection(tmp19, src, tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7, tmp8, tmp9, tmp10, tmp11, tmp12,
                      tmp13, tmp14, tmp15, tmp16, tmp17, tmp18, tmp20);
    pto::TEXPANDS(tmp0, ONE);
    SyncV();
    pto::TSUB(tmp17, tmp0, src);
    SyncV();
    DigammaPositive(dst, tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7, tmp8, tmp9, tmp10, tmp11, tmp12, tmp13, tmp14,
                    tmp15, tmp16, tmp17, tmp18, tmp20, tmp21);
    pto::TADD(dst, dst, tmp19);
    SyncV();

    // Compute the positive candidate and select by x >= 0.
    pto::TADDS(tmp17, src, ZERO);
    SyncV();
    DigammaPositive(tmp19, tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7, tmp8, tmp9, tmp10, tmp11, tmp12, tmp13,
                    tmp14, tmp15, tmp16, tmp17, tmp18, tmp20, tmp21);
    pto::TCMPS(tmp20, src, ZERO, pto::CmpMode::GE);
    SyncV();
    DigammaSelect(dst, tmp19, dst, tmp7, tmp10, tmp20);

    // Return NaN for x <= -2^23, where fp32 cannot distinguish adjacent integers.
    pto::TEXPANDS(tmp0, NAN);
    SyncV();
    pto::TCMPS(tmp20, src, MIN_NEG_WITH_FLOAT, pto::CmpMode::LE);
    SyncV();
    pto::TSEL(dst, tmp20, tmp0, dst, tmp1);
    SyncV();

    // Return NaN at negative integer poles.
    pto::TCMPS(tmp20, src, ZERO, pto::CmpMode::LT);
    SyncV();
    pto::TCMPS(tmp21, src, MIN_NEG_WITH_FLOAT, pto::CmpMode::GT);
    SyncV();
    pto::TAND(tmp20, tmp20, tmp21);
    SyncV();
    pto::TCVT(tmp0, src, pto::RoundMode::CAST_RINT);
    SyncV();
    pto::TCMP(tmp21, src, tmp0, pto::CmpMode::EQ);
    SyncV();
    pto::TAND(tmp20, tmp20, tmp21);
    SyncV();
    pto::TEXPANDS(tmp0, NAN);
    SyncV();
    pto::TSEL(dst, tmp20, tmp0, dst, tmp1);
    SyncV();

    // Preserve signed zero:
    // -1/(+0) = -inf, -1/(-0) = +inf.
    pto::TEXPANDS(tmp0, NEG_ONE);
    SyncV();
    pto::TDIV(tmp1, tmp0, src);
    SyncV();
    pto::TCMPS(tmp20, src, ZERO, pto::CmpMode::EQ);
    SyncV();
    pto::TSEL(dst, tmp20, tmp1, dst, tmp2);
    SyncV();

    // psi(+inf) = +inf.
    pto::TCMPS(tmp20, src, INFINITY, pto::CmpMode::EQ);
    SyncV();
    pto::TPARTSEL(dst, tmp20, src, dst, tmp2);
    SyncV();

    pto::TCMP(tmp20, src, src, pto::CmpMode::NE);
    SyncV();
    if constexpr (CanonicalNan) {
        pto::TEXPANDS(tmp0, NAN);
        SyncV();
        pto::TSEL(dst, tmp20, tmp0, dst, tmp2);
    } else {
        pto::TSEL(dst, tmp20, tmp0, dst, tmp2);
    }
    SyncV();
}

#define OP_TILE_OP_DIGAMMA TDigamma
template <typename T0, typename T1, typename T2>
TILEOP void TDigamma(T0 dst, T1 tmp, T2 src)
{
    const auto dstLayout = dst.GetLayout();
    auto shape0 = dstLayout.template GetShapeDim<DIM_1ST, MAX_DIMS>();
    auto shape1 = dstLayout.template GetShapeDim<DIM_2ND, MAX_DIMS>();
    auto shape2 = dstLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>();
    auto shape3 = dstLayout.template GetShapeDim<DIM_4TH, MAX_DIMS>();
    auto shape4 = dstLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>();
    if (shape0 == 0 || shape1 == 0 || shape2 == 0 || shape3 == 0 || shape4 == 0) {
        return;
    }

    constexpr auto tileH = TileOp::GetTensorTileShapeDim<T0, DIM_4TH, MAX_DIMS>();
    constexpr auto tileW = TileOp::GetTensorTileShapeDim<T0, DIM_5TH, MAX_DIMS>();
    auto tileSize = shape3 * tileW * sizeof(float);
    using DataTile = pto::Tile<pto::TileType::Vec, float, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using TmpMaskTile = pto::Tile<pto::TileType::Vec, uint8_t, tileH, tileW * TileOp::NUM_VALUE_4,
                                  pto::BLayout::RowMajor, -1, -1>;

    DataTile dstTile(shape3, shape4);
    auto srcTile = MakeElementwiseOperandExecTile(dst, src);

    DataTile tmp0Tile(shape3, shape4);
    DataTile tmp1Tile(shape3, shape4);
    DataTile tmp2Tile(shape3, shape4);
    DataTile tmp3Tile(shape3, shape4);
    DataTile tmp4Tile(shape3, shape4);
    DataTile tmp5Tile(shape3, shape4);
    DataTile tmp6Tile(shape3, shape4);
    DataTile tmp7Tile(shape3, shape4);
    DataTile tmp8Tile(shape3, shape4);
    DataTile tmp9Tile(shape3, shape4);
    DataTile tmp10Tile(shape3, shape4);
    DataTile tmp11Tile(shape3, shape4);
    DataTile tmp12Tile(shape3, shape4);
    DataTile tmp13Tile(shape3, shape4);
    DataTile tmp14Tile(shape3, shape4);
    DataTile tmp15Tile(shape3, shape4);
    DataTile tmp16Tile(shape3, shape4);
    DataTile tmp17Tile(shape3, shape4);
    DataTile tmp18Tile(shape3, shape4);
    DataTile tmp19Tile(shape3, shape4);
    TmpMaskTile tmp20Tile(shape3, shape4);
    TmpMaskTile tmp21Tile(shape3, shape4);

    for (LoopVar n0Index = 0; n0Index < shape0; ++n0Index) {
        for (LoopVar n1Index = 0; n1Index < shape1; ++n1Index) {
            for (LoopVar n2Index = 0; n2Index < shape2; ++n2Index) {
                auto tileOffsets = TileOffset(n0Index, n1Index, n2Index);
                pto::TASSIGN(dstTile, (uint64_t)(dst.GetAddr() + GenTileOffset(dst, tileOffsets) * sizeof(float)));
                AssignElementwiseOperandExecTile(srcTile, src, tileOffsets);

                pto::TASSIGN(tmp0Tile, (uint64_t)(tmp.GetAddr()));
                pto::TASSIGN(tmp1Tile, (uint64_t)(tmp.GetAddr() + 1 * tileSize));
                pto::TASSIGN(tmp2Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_2 * tileSize));
                pto::TASSIGN(tmp3Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_3 * tileSize));
                pto::TASSIGN(tmp4Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_4 * tileSize));
                pto::TASSIGN(tmp5Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_5 * tileSize));
                pto::TASSIGN(tmp6Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_6 * tileSize));
                pto::TASSIGN(tmp7Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_7 * tileSize));
                pto::TASSIGN(tmp8Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_8 * tileSize));
                pto::TASSIGN(tmp9Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_9 * tileSize));
                pto::TASSIGN(tmp10Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_10 * tileSize));
                // Keep tmp19 off the last data slot required by A2/A3 TCMP/TCMPS src0.
                pto::TASSIGN(tmp19Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_11 * tileSize));
                pto::TASSIGN(tmp11Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_12 * tileSize));
                pto::TASSIGN(tmp12Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_13 * tileSize));
                pto::TASSIGN(tmp13Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_14 * tileSize));
                pto::TASSIGN(tmp14Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_15 * tileSize));
                pto::TASSIGN(tmp15Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_16 * tileSize));
                pto::TASSIGN(tmp16Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_17 * tileSize));
                pto::TASSIGN(tmp17Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_18 * tileSize));
                // tmp18 is not a TCMP/TCMPS src0, so it may use the last data slot.
                pto::TASSIGN(tmp18Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_19 * tileSize));
                // tmp20 and dead tmp4 share slot 4 between compare and select.
                pto::TASSIGN(tmp20Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_4 * tileSize));
                // tmp21 stays live across DigammaDiv and needs a dedicated slot.
                pto::TASSIGN(tmp21Tile, (uint64_t)(tmp.GetAddr() + TileOp::NUM_VALUE_20 * tileSize));

#ifdef __DAV_V220
                DigammaCompute<false>(dstTile, srcTile, tmp0Tile, tmp1Tile, tmp2Tile, tmp3Tile, tmp4Tile, tmp5Tile,
                                      tmp6Tile, tmp7Tile, tmp8Tile, tmp9Tile, tmp10Tile, tmp11Tile, tmp12Tile,
                                      tmp13Tile, tmp14Tile, tmp15Tile, tmp16Tile, tmp17Tile, tmp18Tile, tmp19Tile,
                                      tmp20Tile, tmp21Tile);
#else
                DigammaCompute<true>(dstTile, srcTile, tmp0Tile, tmp1Tile, tmp2Tile, tmp3Tile, tmp4Tile, tmp5Tile,
                                     tmp6Tile, tmp7Tile, tmp8Tile, tmp9Tile, tmp10Tile, tmp11Tile, tmp12Tile, tmp13Tile,
                                     tmp14Tile, tmp15Tile, tmp16Tile, tmp17Tile, tmp18Tile, tmp19Tile, tmp20Tile,
                                     tmp21Tile);
#endif
            }
        }
    }
}

#undef SyncV

#endif // TILEOP_TILE_OPERATOR_VEC_UNARY_DIGAMMA_H
