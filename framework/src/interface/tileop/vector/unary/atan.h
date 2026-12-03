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
 * \file atan.h
 * \brief
 */

#ifndef TILEOP_TILE_OPERATOR_ATAN__H
#define TILEOP_TILE_OPERATOR_ATAN__H
#include "../pto_tile.h"
#include "utils/sync.h"
#include "utils/layout.h"
#include "utils/tile_tensor.h"

#include <cmath>
#include <cstdint>

namespace AtanConstants {
constexpr int64_t NUM_VALUE_3 = 3;
constexpr int64_t NUM_VALUE_4 = 4;
constexpr int64_t NUM_VALUE_8 = 8;
constexpr int64_t NUM_VALUE_32 = 32;
constexpr float POLYNOMIAL[] = {-0.333329409f,  0.199887753f,  -0.141718030f,  0.105184801f,
                                -0.0725297481f, 0.0398497507f, -0.0143969795f, 0.00245002890f};
constexpr int POLY_LAST_INDEX = sizeof(POLYNOMIAL) / sizeof(POLYNOMIAL[0]) - 1;
} // namespace AtanConstants

template <typename T>
using AtanBitsTile = pto::Tile<pto::TileType::Vec, int32_t, T::Rows, T::Cols, pto::BLayout::RowMajor, -1, -1>;

template <typename T>
TILEOP AtanBitsTile<T> AtanBitView(T& tile)
{
    AtanBitsTile<T> bits(tile.GetValidRow(), tile.GetValidCol());
    pto::TASSIGN(bits, reinterpret_cast<uint64_t>(tile.data()));
    return bits;
}

template <typename CMP, typename SRC, typename TMP>
TILEOP void AtanSignMask(CMP& cmp, SRC& src, TMP& work)
{
    constexpr int32_t signBit = INT32_MIN;
    auto srcBits = AtanBitView(src);
    auto signBits = AtanBitView(work);
    pto::TANDS(signBits, srcBits, signBit);
    SyncV();
    pto::TCMPS(cmp, signBits, signBit, pto::CmpMode::EQ);
    SyncV();
}

template <typename DST, typename SRC, typename TMP1, typename TMP2, typename CMP>
TILEOP void AtanCalc(DST dst, SRC src, TMP1 tmp1, TMP2 tmp2, CMP cmp)
{
    constexpr auto& a = AtanConstants::POLYNOMIAL;
    constexpr int POLY_LAST_INDEX = AtanConstants::POLY_LAST_INDEX;
    constexpr int POLY_SECOND_LAST_INDEX = POLY_LAST_INDEX - 1;
    constexpr int HORNER_START_INDEX = POLY_SECOND_LAST_INDEX - 1;
    constexpr float pi2 = 1.570796326794896619;
    pto::TABS(tmp1, src);
    pto::TEXPANDS(dst, 1.0);
    SyncV();
    pto::TDIV(tmp2, dst, tmp1);
    pto::TCMPS(cmp, tmp1, 1.0, pto::CmpMode::GT);
    SyncV();
    pto::TSEL(tmp2, cmp, tmp2, tmp1, dst);
    SyncV();
    pto::TMUL(tmp1, tmp2, tmp2);
    SyncV();
    pto::TMULS(dst, tmp1, a[POLY_LAST_INDEX]);
    SyncV();
    pto::TADDS(dst, dst, a[POLY_SECOND_LAST_INDEX]);
    SyncV();
    for (int i = HORNER_START_INDEX; i >= 0; --i) {
        pto::TMUL(dst, dst, tmp1);
        SyncV();
        pto::TADDS(dst, dst, a[i]);
        SyncV();
    }
    pto::TMUL(dst, dst, tmp1);
    SyncV();
    pto::TMUL(dst, dst, tmp2);
    SyncV();
    pto::TADD(dst, dst, tmp2);
    SyncV();
    pto::TNEG(tmp1, dst);
    SyncV();
    pto::TADDS(tmp1, tmp1, pi2);
    SyncV();
    pto::TSEL(dst, cmp, tmp1, dst, tmp2);
    SyncV();
    AtanSignMask(cmp, src, tmp1);
    pto::TNEG(tmp1, dst);
    SyncV();
    pto::TSEL(dst, cmp, tmp1, dst, tmp2);
    SyncV();
}

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
template <typename T>
TILEOP void AtanAccumulate(T& dst, T& lhs, T& rhs)
{
#if defined(PTO_NPU_ARCH_A6)
    pto::TMULA<false, false>(dst, lhs, rhs);
#else
    pto::TMULA(dst, lhs, rhs);
#endif
}

template <typename DST, typename SRC, typename TMP, typename CMP>
TILEOP void AtanCalcCann(DST dst, SRC src, TMP square, TMP reduced, TMP work, CMP cmp)
{
    constexpr auto& coefficients = AtanConstants::POLYNOMIAL;
    constexpr int last = AtanConstants::POLY_LAST_INDEX;

    pto::TABS(square, src);
    pto::TEXPANDS(dst, 1.0f);
    SyncV();
    pto::TDIV(reduced, dst, square);
    pto::TCMPS(cmp, square, 1.0f, pto::CmpMode::GE);
    SyncV();
    pto::TSEL(reduced, cmp, reduced, square, dst);
    SyncV();

    // The comparison buffer is free while evaluating the Horner polynomial.
    pto::TMUL(square, reduced, reduced);
    pto::TEXPANDS(dst, coefficients[last - 1]);
    pto::TEXPANDS(work, coefficients[last]);
    SyncV();
    AtanAccumulate(dst, work, square);
    SyncV();
    for (int i = last - 2; i >= 0; --i) {
        pto::TEXPANDS(work, coefficients[i]);
        SyncV();
        pto::TMADD(dst, square, work);
        SyncV();
    }
    pto::TMUL(dst, dst, square);
    SyncV();
    pto::TMADD(dst, reduced, reduced);
    SyncV();

    // CANN reconstructs pi/2 - atan(1/|x|) with one fused multiply-add.
    pto::TEXPANDS(reduced, 1.68325555f);
    pto::TEXPANDS(work, 0.933189452f);
    pto::TNEG(square, dst);
    SyncV();
    AtanAccumulate(square, reduced, work);
    SyncV();
    pto::TABS(reduced, src);
    SyncV();
    pto::TCMPS(cmp, reduced, 1.0f, pto::CmpMode::GE);
    SyncV();
    pto::TSEL(dst, cmp, square, dst, reduced);
    SyncV();

    auto srcBits = AtanBitView(src);
    auto dstBits = AtanBitView(dst);
    auto sign = AtanBitView(square);
    pto::TANDS(sign, srcBits, INT32_MIN);
    SyncV();
    pto::TOR(dstBits, dstBits, sign);
    SyncV();
}
#endif

template <typename DST>
TILEOP void AtanGetShape(DST dst, size_t dstShape[])
{
    const auto dstLayout = dst.GetLayout();
    dstShape[DIM_1ST] = dstLayout.template GetShapeDim<DIM_1ST, MAX_DIMS>();
    dstShape[DIM_2ND] = dstLayout.template GetShapeDim<DIM_2ND, MAX_DIMS>();
    dstShape[DIM_3RD] = dstLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>();
    dstShape[DIM_4TH] = dstLayout.template GetShapeDim<DIM_4TH, MAX_DIMS>();
    dstShape[DIM_5TH] = dstLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>();
}

#define OP_TILE_OP_ATAN TAtan
template <typename DST, typename TMP, typename SRC>
TILEOP void TAtan(DST dst, TMP tmp, SRC src)
{
    size_t dstShape[MAX_DIMS];
    AtanGetShape(dst, dstShape);
    auto dstTile = PtoTile<DST>(dst);
    auto srcExecTile = MakeElementwiseOperandExecTile(dst, src);
    constexpr auto tileW = TileOp::GetTensorTileShapeDim<DST, DIM_5TH, MAX_DIMS>();
    constexpr auto cmpTileW = ((tileW + AtanConstants::NUM_VALUE_8 - 1) / AtanConstants::NUM_VALUE_8 +
                               AtanConstants::NUM_VALUE_32 - 1) /
                              AtanConstants::NUM_VALUE_32 * AtanConstants::NUM_VALUE_32;
    auto cmpSize = (dstShape[DIM_5TH] + AtanConstants::NUM_VALUE_8 - 1) / AtanConstants::NUM_VALUE_8;
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
    constexpr auto cmpTileH = TileOp::GetTensorTileShapeDim<DST, DIM_4TH, MAX_DIMS>();
    auto workTile = PtoTile<DST>(dst);
#else
    constexpr auto cmpTileH = 1;
#endif
    using CmpTileDefine = pto::Tile<pto::TileType::Vec, uint8_t, cmpTileH, cmpTileW, pto::BLayout::RowMajor, -1, -1>;
    auto tmp1Tile = PtoTile<DST>(dst);
    auto tmp2Tile = PtoTile<DST>(dst);
    CmpTileDefine cmpTile(dstShape[DIM_4TH], cmpSize);
    for (LoopVar n0Index = 0; n0Index < dstShape[DIM_1ST]; ++n0Index) {
        for (LoopVar n1Index = 0; n1Index < dstShape[DIM_2ND]; ++n1Index) {
            for (LoopVar n2Index = 0; n2Index < dstShape[DIM_3RD]; ++n2Index) {
                auto dstOffset = TileOffset(n0Index, n1Index, n2Index);
                dstTile.Assign(dst, dstOffset);
                AssignElementwiseOperandExecTile(srcExecTile, src, dstOffset);
                auto tmp1Offset = GenTileOffset(dst, dstOffset) * AtanConstants::NUM_VALUE_3;
                auto tmp2Offset = tmp1Offset + dstShape[DIM_4TH] * tileW;
                auto cmpOffset = tmp2Offset + dstShape[DIM_4TH] * tileW;
                tmp1Tile.Assign(tmp.GetAddr(), tmp1Offset);
                tmp2Tile.Assign(tmp.GetAddr(), tmp2Offset);
                pto::TASSIGN(cmpTile, tmp.GetAddr() + cmpOffset * sizeof(typename DST::Type));
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
                workTile.Assign(tmp.GetAddr(), cmpOffset);
                AtanCalcCann(dstTile.Data(), srcExecTile, tmp1Tile.Data(), tmp2Tile.Data(), workTile.Data(), cmpTile);
#else
                AtanCalc(dstTile.Data(), srcExecTile, tmp1Tile.Data(), tmp2Tile.Data(), cmpTile);
#endif
            }
        }
    }
}

template <typename DST, typename Y, typename X, typename TMP, typename CMP>
TILEOP void Atan2Ratio(DST dst, Y y, X x, TMP absY, TMP absX, TMP work, CMP cmp)
{
    pto::TABS(absY, y);
    pto::TABS(absX, x);
    SyncV();
    pto::TDIV<pto::DivAlgorithm::HIGH_PRECISION>(dst, absY, absX);
    pto::TCMP(cmp, absY, absX, pto::CmpMode::EQ);
    SyncV();
    // Equal magnitudes include the four infinity pairs.
    pto::TEXPANDS(absY, 1.0f);
    SyncV();
    pto::TSEL(dst, cmp, absY, dst, work);
    SyncV();
}

template <int Degree = 6, typename DST, typename SRC, typename TMP>
TILEOP void Atan2Taylor(DST dst, SRC x, TMP square)
{
    constexpr float coefficients[] = {1.0f,        -1.0f / 3.0f,  1.0f / 5.0f, -1.0f / 7.0f,
                                      1.0f / 9.0f, -1.0f / 11.0f, 1.0f / 13.0f};
    pto::TMUL(square, x, x);
    SyncV();
#if defined(PTO_NPU_ARCH_A2A3)
    // Match the CANN TBE Horner evaluation and its separate multiply and add rounding.
    pto::TMULS(dst, square, coefficients[Degree]);
    SyncV();
    pto::TADDS(dst, dst, coefficients[Degree - 1]);
    SyncV();
#else
    // For x > 2 the direct candidate is discarded. Bound its polynomial to avoid overflow.
    pto::TMINS(square, square, 4.0f);
    SyncV();
    pto::TEXPANDS(dst, coefficients[Degree - 1]);
    SyncV();
    pto::TAXPY(dst, square, coefficients[Degree]);
    SyncV();
#endif
    for (int i = Degree - 2; i >= 0; --i) {
        pto::TMUL(dst, dst, square);
        SyncV();
        pto::TADDS(dst, dst, coefficients[i]);
        SyncV();
    }
    pto::TMUL(dst, dst, x);
    SyncV();
}

template <typename DST, typename SRC, typename TMP>
TILEOP void Atan2AroundPiOverEight(DST dst, SRC x, TMP work, TMP reduced)
{
    constexpr float tanPiOverEight = 0.4142135623730950f;
    constexpr float piOverEight = 0.3926990816987242f;
    pto::TMULS(work, x, tanPiOverEight);
    pto::TADDS(reduced, x, -tanPiOverEight);
    SyncV();
    pto::TADDS(work, work, 1.0f);
    SyncV();
    pto::TDIV(dst, reduced, work);
    SyncV();
    pto::TABS(reduced, dst);
    SyncV();
    Atan2Taylor(dst, reduced, work);
    pto::TADDS(dst, dst, piOverEight);
    SyncV();
#if defined(PTO_NPU_ARCH_A2A3)
    Atan2Taylor<4>(reduced, x, work);
#else
    Atan2Taylor(reduced, x, work);
#endif
    pto::TMIN(dst, dst, reduced);
    SyncV();
}

template <typename DST, typename RATIO, typename TMP, typename CMP>
TILEOP void Atan2Magnitude(DST dst, RATIO ratio, TMP work0, TMP work1, TMP work2, [[maybe_unused]] CMP cmp)
{
    constexpr float maxRatio = 1e7f;
    constexpr float piOverFour = 0.7853981633974483f;
#if defined(PTO_NPU_ARCH_A2A3)
    constexpr float piOverTwo = 1.570796326794896619f;
    constexpr float infiniteRatioMarker = -1.0f;

    // Keep the raw ratio until the first candidate is ready. work2 shares storage with cmp.
    pto::TMINS(work2, ratio, maxRatio);
    SyncV();
    Atan2AroundPiOverEight(dst, work2, work0, work1);
    pto::TCMPS(cmp, ratio, INFINITY, pto::CmpMode::EQ);
    pto::TEXPANDS(work0, infiniteRatioMarker);
    SyncV();
    // Both candidates are nonnegative. The marker survives the final minimum.
    pto::TSEL(dst, cmp, work0, dst, work1);
    SyncV();

    pto::TMINS(ratio, ratio, maxRatio);
    SyncV();
#else
    pto::TMINS(ratio, ratio, maxRatio);
    SyncV();
    Atan2AroundPiOverEight(dst, ratio, work0, work1);
#endif
    // The second CANN candidate reduces around pi/4 before applying the same approximation.
    pto::TADDS(work0, ratio, -1.0f);
    pto::TADDS(work1, ratio, 1.0f);
    SyncV();
    pto::TDIV(ratio, work0, work1);
    SyncV();
    pto::TABS(ratio, ratio);
    SyncV();
    Atan2AroundPiOverEight(work0, ratio, work1, work2);
    pto::TADDS(work0, work0, piOverFour);
    SyncV();
    pto::TMIN(dst, dst, work0);
    SyncV();

#if defined(PTO_NPU_ARCH_A2A3)
    pto::TCMPS(cmp, dst, infiniteRatioMarker, pto::CmpMode::EQ);
    pto::TEXPANDS(work0, piOverTwo);
    SyncV();
    pto::TSEL(dst, cmp, work0, dst, work1);
    SyncV();
#endif
}

template <typename DST, typename Y, typename X, typename TMP, typename CMP>
TILEOP void Atan2Quadrant(DST dst, Y y, X x, TMP angle, TMP scratch, TMP work, CMP cmp)
{
    constexpr float pi = 3.14159265358979323f;
    constexpr float piOverTwo = 1.570796326794896619f;
    pto::TEXPANDS(scratch, piOverTwo);
    pto::TCMPS(cmp, x, 0.0f, pto::CmpMode::EQ);
    SyncV();
    pto::TSEL(angle, cmp, scratch, angle, work);
    SyncV();
    pto::TEXPANDS(scratch, 0.0f);
    pto::TCMPS(cmp, y, 0.0f, pto::CmpMode::EQ);
    SyncV();
    pto::TSEL(angle, cmp, scratch, angle, work);
    SyncV();

    AtanSignMask(cmp, x, work);
    pto::TSUBS(scratch, angle, pi);
    SyncV();
    pto::TNEG(scratch, scratch);
    SyncV();
    pto::TSEL(dst, cmp, scratch, angle, work);
    SyncV();

    AtanSignMask(cmp, y, work);
    pto::TNEG(scratch, dst);
    SyncV();
    pto::TSEL(dst, cmp, scratch, dst, work);
    SyncV();

    pto::TEXPANDS(scratch, NAN);
    pto::TCMP(cmp, y, y, pto::CmpMode::EQ);
    SyncV();
    pto::TSEL(dst, cmp, dst, scratch, work);
    SyncV();
    pto::TCMP(cmp, x, x, pto::CmpMode::EQ);
    SyncV();
    pto::TSEL(dst, cmp, dst, scratch, work);
    SyncV();
}

#define OP_TILE_OP_ATAN2 TAtan2
template <typename DST, typename SRC0, typename SRC1, typename TMP>
TILEOP void TAtan2(DST dst, SRC0 src0, SRC1 src1, TMP tmp)
{
    size_t dstShape[MAX_DIMS];
    AtanGetShape(dst, dstShape);
    constexpr size_t dstDtypeSize = sizeof(typename DST::Type);
    constexpr auto tileH = TileOp::GetTensorTileShapeDim<DST, DIM_4TH, MAX_DIMS>();
    constexpr auto tileW = TileOp::GetTensorTileShapeDim<DST, DIM_5TH, MAX_DIMS>();
    constexpr auto cmpTileW = ((tileW + AtanConstants::NUM_VALUE_8 - 1) / AtanConstants::NUM_VALUE_8 +
                               AtanConstants::NUM_VALUE_32 - 1) /
                              AtanConstants::NUM_VALUE_32 * AtanConstants::NUM_VALUE_32;
    using CmpTileDefine = pto::Tile<pto::TileType::Vec, uint8_t, tileH, cmpTileW, pto::BLayout::RowMajor, -1, -1>;
    auto dstTile = PtoTile<DST>(dst);
    auto src0ExecTile = MakeElementwiseOperandExecTile(dst, src0);
    auto src1ExecTile = MakeElementwiseOperandExecTile(dst, src1);
    auto tmp1Tile = PtoTile<DST>(dst);
    auto tmp2Tile = PtoTile<DST>(dst);
    auto tmp3Tile = PtoTile<DST>(dst);
    auto magnitudeWork = PtoTile<DST>(dst);
    CmpTileDefine cmpTile(dstShape[DIM_4TH],
                          (dstShape[DIM_5TH] + AtanConstants::NUM_VALUE_8 - 1) / AtanConstants::NUM_VALUE_8);
    for (LoopVar n0Index = 0; n0Index < dstShape[DIM_1ST]; ++n0Index) {
        for (LoopVar n1Index = 0; n1Index < dstShape[DIM_2ND]; ++n1Index) {
            for (LoopVar n2Index = 0; n2Index < dstShape[DIM_3RD]; ++n2Index) {
                auto dstOffset = TileOffset(n0Index, n1Index, n2Index);
                dstTile.Assign(dst, dstOffset);
                AssignElementwiseOperandExecTile(src0ExecTile, src0, dstOffset);
                AssignElementwiseOperandExecTile(src1ExecTile, src1, dstOffset);
                const auto planeSize = dstShape[DIM_4TH] * tileW;
                const auto workspaceOffset = GenTileOffset(dst, dstOffset) * AtanConstants::NUM_VALUE_4;
                const auto maskOffset = workspaceOffset + AtanConstants::NUM_VALUE_3 * planeSize;
                tmp1Tile.Assign(tmp.GetAddr(), workspaceOffset);
                tmp2Tile.Assign(tmp.GetAddr(), workspaceOffset + planeSize);
                tmp3Tile.Assign(tmp.GetAddr(), workspaceOffset + 2 * planeSize);
                pto::TASSIGN(cmpTile, tmp.GetAddr() + maskOffset * dstDtypeSize);
                Atan2Ratio(dstTile.Data(), src0ExecTile, src1ExecTile, tmp1Tile.Data(), tmp2Tile.Data(),
                           tmp3Tile.Data(), cmpTile);
                // Magnitude uses the mask plane for FP32 scratch and comparisons at separate points.
                magnitudeWork.Assign(tmp.GetAddr(), maskOffset);
                Atan2Magnitude(tmp1Tile.Data(), dstTile.Data(), tmp2Tile.Data(), tmp3Tile.Data(), magnitudeWork.Data(),
                               cmpTile);
                Atan2Quadrant(dstTile.Data(), src0ExecTile, src1ExecTile, tmp1Tile.Data(), tmp2Tile.Data(),
                              tmp3Tile.Data(), cmpTile);
            }
        }
    }
}

#endif
