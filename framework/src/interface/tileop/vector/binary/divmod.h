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
 * \file divmod.h
 * \brief Fused integer divmod tile operation (integer-only, no dtype promotion).
 */

#ifndef TILEOP_TILE_OPERATOR_VEC_BINARY_DIVMOD_H
#define TILEOP_TILE_OPERATOR_VEC_BINARY_DIVMOD_H

#include "divmod_common.h"
#include "divmod_int8_int16.h"

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModV220Int32Compute(DstTile qTile, DstTile rTile, Src0Tile src0Tile, Src1Tile src1Tile, T4 tmp,
                                   size_t offset, size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
    using Fp32TileDefine = pto::Tile<pto::TileType::Vec, float, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using Int32TileDefine = pto::Tile<pto::TileType::Vec, int32_t, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using MaskTileDefine = pto::Tile<pto::TileType::Vec, uint8_t, tileH, DIVMOD_MASK_WIDTH_SCALE_32BIT * tileW,
                                     pto::BLayout::RowMajor, -1, -1>;

    Fp32TileDefine tmp0Fp32Tile(dstShape3, dstShape4);
    Fp32TileDefine tmp1Fp32Tile(dstShape3, dstShape4);
    Fp32TileDefine tmp2Fp32Tile(dstShape3, dstShape4);
    Fp32TileDefine tmp3Fp32Tile(dstShape3, dstShape4);
    Fp32TileDefine tmp5Fp32Tile(dstShape3, dstShape4);
    Int32TileDefine tmp0I32Tile(dstShape3, dstShape4);
    Int32TileDefine tmp2I32Tile(dstShape3, dstShape4);
    Int32TileDefine tmp3I32Tile(dstShape3, dstShape4);
    Int32TileDefine tmp4I32Tile(dstShape3, dstShape4);
    Int32TileDefine tmp5I32Tile(dstShape3, dstShape4);
    MaskTileDefine tmp1MaskTile(dstShape3, dstShape4);
    MaskTileDefine tmp3MaskTile(dstShape3, dstShape4);
    Int32TileDefine src0I32(dstShape3, dstShape4);
    Int32TileDefine src1I32(dstShape3, dstShape4);

    pto::TASSIGN(tmp0Fp32Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 0, sizeof(int32_t)));
    pto::TASSIGN(tmp0I32Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 0, sizeof(int32_t)));
    pto::TASSIGN(tmp1Fp32Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 1, sizeof(int32_t)));
    pto::TASSIGN(tmp1MaskTile, DivModTmpAddr(tmp, offset, tileShapeSize, 1, sizeof(int32_t)));
    pto::TASSIGN(tmp2Fp32Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 2, sizeof(int32_t)));
    pto::TASSIGN(tmp2I32Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 2, sizeof(int32_t)));
    pto::TASSIGN(tmp3Fp32Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(int32_t)));
    pto::TASSIGN(tmp3I32Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(int32_t)));
    pto::TASSIGN(tmp3MaskTile, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(int32_t)));
    pto::TASSIGN(tmp4I32Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 4, sizeof(int32_t)));
    pto::TASSIGN(tmp5Fp32Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 5, sizeof(int32_t)));
    pto::TASSIGN(tmp5I32Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 5, sizeof(int32_t)));
    pto::TASSIGN(src0I32, (uint64_t)src0Tile.data());
    pto::TASSIGN(src1I32, (uint64_t)src1Tile.data());

    // b == 0: safeA = (a >= 0) ? INT32_MAX : INT32_MIN, safeB = 1.
    // Non-zero lanes keep the original a/b.
    pto::TCVT(tmp2Fp32Tile, src1Tile, pto::RoundMode::CAST_NONE, pto::SaturationMode::OFF);
    SyncV();
    pto::TCMPS(tmp1MaskTile, tmp2Fp32Tile, 0.0f, pto::CmpMode::EQ);
    SyncV();
    pto::TCVT(tmp2Fp32Tile, src0Tile, pto::RoundMode::CAST_NONE, pto::SaturationMode::OFF);
    SyncV();
    pto::TCMPS(tmp3MaskTile, tmp2Fp32Tile, 0.0f, pto::CmpMode::LT);
    SyncV();
    pto::TSUB(tmp4I32Tile, src0Tile, src0Tile);
    SyncV();
    pto::TADDS(tmp4I32Tile, tmp4I32Tile, INT32_MAX_DIVMOD_ZERO_DIVISOR_RESULT);
    SyncV();
    pto::TSUB(tmp0I32Tile, src0Tile, src0Tile);
    SyncV();
    pto::TADDS(tmp0I32Tile, tmp0I32Tile, INT32_MIN_DIVMOD_ZERO_DIVISOR_RESULT);
    SyncV();
    pto::TSEL(tmp0I32Tile, tmp3MaskTile, tmp0I32Tile, tmp4I32Tile, tmp5I32Tile);
    SyncV();
    pto::TSEL(qTile, tmp1MaskTile, tmp0I32Tile, src0I32, tmp5I32Tile);
    SyncV();
    pto::TSUB(tmp4I32Tile, src0Tile, src0Tile);
    SyncV();
    pto::TADDS(tmp4I32Tile, tmp4I32Tile, 1);
    SyncV();
    pto::TSEL(rTile, tmp1MaskTile, tmp4I32Tile, src1I32, tmp5I32Tile);
    SyncV();

    // Step 1: qTemp = floor(float32(safeA) / float32(safeB)).
    pto::TCVT(tmp2Fp32Tile, qTile, pto::RoundMode::CAST_NONE, pto::SaturationMode::OFF);
    SyncV();
    pto::TCVT(tmp1Fp32Tile, rTile, pto::RoundMode::CAST_NONE, pto::SaturationMode::OFF);
    SyncV();
    pto::TDIV<pto::DivAlgorithm::HIGH_PRECISION>(tmp2Fp32Tile, tmp2Fp32Tile, tmp1Fp32Tile);
    SyncV();
    pto::TCVT(tmp0I32Tile, tmp2Fp32Tile, pto::RoundMode::CAST_FLOOR);
    SyncV();

    // Step 2: r = safeA - qTemp * safeB.
    pto::TMUL(tmp2I32Tile, tmp0I32Tile, rTile);
    SyncV();
    pto::TSUB(tmp2I32Tile, qTile, tmp2I32Tile);
    SyncV();

    // Step 3: refine qTemp with floor(float32(r) / float32(safeB)).
    pto::TCVT(tmp3Fp32Tile, tmp2I32Tile, pto::RoundMode::CAST_NONE, pto::SaturationMode::OFF);
    SyncV();
    pto::TDIV<pto::DivAlgorithm::HIGH_PRECISION>(tmp3Fp32Tile, tmp3Fp32Tile, tmp1Fp32Tile);
    SyncV();
    pto::TCVT(tmp2I32Tile, tmp3Fp32Tile, pto::RoundMode::CAST_FLOOR);
    SyncV();
    pto::TADD(tmp0I32Tile, tmp0I32Tile, tmp2I32Tile);
    SyncV();

    // Step 5: r2 = safeA - qTemp * safeB.
    pto::TMUL(tmp2I32Tile, tmp0I32Tile, rTile);
    SyncV();
    pto::TSUB(tmp2I32Tile, qTile, tmp2I32Tile);
    SyncV();

    // Step 6: final +/-1 correction, using safeB as the divisor.
    pto::TCVT(tmp5Fp32Tile, rTile, pto::RoundMode::CAST_NONE, pto::SaturationMode::OFF);
    SyncV();
    pto::TCMPS(tmp1MaskTile, tmp5Fp32Tile, 0.0f, pto::CmpMode::LT);
    SyncV();

    pto::TMULS(tmp3I32Tile, tmp2I32Tile, -1);
    SyncV();
    pto::TSEL(tmp2I32Tile, tmp1MaskTile, tmp3I32Tile, tmp2I32Tile, tmp5I32Tile);
    SyncV();

    pto::TMULS(tmp3I32Tile, rTile, -1);
    SyncV();
    pto::TSEL(tmp3I32Tile, tmp1MaskTile, tmp3I32Tile, rTile, tmp5I32Tile);
    SyncV();
    pto::TSUB(tmp4I32Tile, tmp3I32Tile, tmp3I32Tile);
    SyncV();

    pto::TCVT(tmp5Fp32Tile, tmp2I32Tile, pto::RoundMode::CAST_NONE, pto::SaturationMode::OFF);
    SyncV();
    pto::TCMPS(tmp1MaskTile, tmp5Fp32Tile, 0.0f, pto::CmpMode::LT);
    SyncV();

    pto::TSEL(rTile, tmp1MaskTile, tmp4I32Tile, tmp2I32Tile, tmp5I32Tile);
    SyncV();
    pto::TSUB(tmp5I32Tile, rTile, tmp3I32Tile);
    SyncV();

    pto::TADDS(tmp3I32Tile, tmp4I32Tile, -1);
    SyncV();
    pto::TSEL(rTile, tmp1MaskTile, tmp3I32Tile, tmp4I32Tile, tmp2I32Tile);
    SyncV();

    pto::TCVT(tmp2Fp32Tile, tmp5I32Tile, pto::RoundMode::CAST_NONE, pto::SaturationMode::OFF);
    SyncV();
    pto::TCMPS(tmp1MaskTile, tmp2Fp32Tile, 0.0f, pto::CmpMode::GE);
    SyncV();
    pto::TADDS(tmp3I32Tile, tmp4I32Tile, 1);
    SyncV();
    pto::TSEL(rTile, tmp1MaskTile, tmp3I32Tile, rTile, tmp2I32Tile);
    SyncV();

    pto::TADD(tmp0I32Tile, tmp0I32Tile, rTile);
    SyncV();
    pto::TADD(qTile, tmp0I32Tile, tmp4I32Tile);
    SyncV();
}

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModNonV220Int32Compute(DstTile dstTile, Src0Tile src0Tile, Src1Tile src1Tile, T4 tmp, size_t offset,
                                      size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
    using Int32TileDefine = pto::Tile<pto::TileType::Vec, int32_t, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using Uint8TileDefine = pto::Tile<pto::TileType::Vec, uint8_t, tileH, DivModMaskCols<tileW>(),
                                      pto::BLayout::RowMajor, -1, -1>;
    Int32TileDefine tmp0DataTile(dstShape3, dstShape4);
    Int32TileDefine tmp1DataTile(dstShape3, dstShape4);
    Int32TileDefine tmp2DataTile(dstShape3, dstShape4);
    Uint8TileDefine tmp3MaskTile(dstShape3, dstShape4);
    Uint8TileDefine tmp4MaskTile(dstShape3, dstShape4);
    pto::TASSIGN(tmp0DataTile, DivModTmpAddr(tmp, offset, tileShapeSize, 0, sizeof(int32_t)));
    pto::TASSIGN(tmp1DataTile, DivModTmpAddr(tmp, offset, tileShapeSize, 1, sizeof(int32_t)));
    pto::TASSIGN(tmp2DataTile, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(int32_t)));
    pto::TASSIGN(tmp3MaskTile, DivModTmpAddr(tmp, offset, tileShapeSize, 2, sizeof(int32_t)));
    pto::TASSIGN(tmp4MaskTile, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(int32_t)));

    DivModNonV220Int<INT32_MAX_DIVMOD_ZERO_DIVISOR_RESULT, INT32_MIN_DIVMOD_ZERO_DIVISOR_RESULT>(
        dstTile, src0Tile, src1Tile, tmp0DataTile, tmp1DataTile, tmp2DataTile, tmp3MaskTile, tmp4MaskTile);
}

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModInt32Compute(DstTile qTile, DstTile rTile, Src0Tile src0Tile, Src1Tile src1Tile, T4 tmp,
                               size_t offset, size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
#ifdef __DAV_V220
    DivModV220Int32Compute<tileH, tileW>(qTile, rTile, src0Tile, src1Tile, tmp, offset, dstShape3, dstShape4,
                                         tileShapeSize);
#else
    DivModNonV220Int32Compute<tileH, tileW>(qTile, src0Tile, src1Tile, tmp, offset, dstShape3, dstShape4,
                                            tileShapeSize);
#endif
    SyncV();
    pto::TMUL(rTile, qTile, src1Tile);
    SyncV();
    pto::TSUB(rTile, src0Tile, rTile);
    SyncV();

#ifdef __DAV_V220
    constexpr auto kMaskCols = DIVMOD_MASK_WIDTH_SCALE_32BIT * tileW;
#else
    constexpr auto kMaskCols = DivModMaskCols<tileW>();
#endif
    using MaskTileDefine = pto::Tile<pto::TileType::Vec, uint8_t, tileH, kMaskCols, pto::BLayout::RowMajor, -1, -1>;
    using Int32TileDefine = pto::Tile<pto::TileType::Vec, int32_t, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    MaskTileDefine maskB(dstShape3, dstShape4);
    MaskTileDefine maskA(dstShape3, dstShape4);
    Int32TileDefine scratchTile(dstShape3, dstShape4);
    pto::TASSIGN(maskB, DivModTmpAddr(tmp, offset, tileShapeSize, 0, sizeof(int32_t)));
    pto::TASSIGN(maskA, DivModTmpAddr(tmp, offset, tileShapeSize, 1, sizeof(int32_t)));
    pto::TASSIGN(scratchTile, DivModTmpAddr(tmp, offset, tileShapeSize, 2, sizeof(int32_t)));
    pto::TCMPS(maskB, src1Tile, 0, pto::CmpMode::EQ);
    SyncV();
    pto::TCMPS(maskA, src0Tile, 0, pto::CmpMode::EQ);
    SyncV();
    pto::TAND(maskA, maskA, maskB);
    SyncV();
    pto::TNOT(maskB, maskA);
    SyncV();
    pto::TSELS(qTile, maskB, qTile, scratchTile, static_cast<int32_t>(0));
    SyncV();
    pto::TSELS(rTile, maskB, rTile, scratchTile, INT32_MAX_DIVMOD_ZERO_DIVISOR_RESULT);
    SyncV();
}

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModNonV220Int64MinDivisor(DstTile qTile, Src0Tile src0Tile, Src1Tile src1Tile, T4 tmp, size_t offset,
                                         size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
    using Int64TileDefine = pto::Tile<pto::TileType::Vec, int64_t, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using MaskTileDefine = pto::Tile<pto::TileType::Vec, uint8_t, tileH, DivModMaskCols<tileW>(),
                                     pto::BLayout::RowMajor, -1, -1>;
    Int64TileDefine qPatch(dstShape3, dstShape4);
    Int64TileDefine constTile(dstShape3, dstShape4);
    MaskTileDefine maskMinDivisor(dstShape3, dstShape4);
    MaskTileDefine maskDividend(dstShape3, dstShape4);

    pto::TASSIGN(qPatch, DivModTmpAddr(tmp, offset, tileShapeSize, 0, sizeof(int64_t)));
    pto::TASSIGN(constTile, DivModTmpAddr(tmp, offset, tileShapeSize, 1, sizeof(int64_t)));
    pto::TASSIGN(maskMinDivisor, DivModTmpAddr(tmp, offset, tileShapeSize, 2, sizeof(int64_t)));
    pto::TASSIGN(maskDividend, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(int64_t)));

    pto::TCMPS(maskMinDivisor, src1Tile, INT64_MIN_DIVMOD_ZERO_DIVISOR_RESULT, pto::CmpMode::EQ);
    pto::TSUB(qPatch, src0Tile, src0Tile);
    pto::TADDS(constTile, qPatch, static_cast<int64_t>(1));
    pto::TCMPS(maskDividend, src0Tile, INT64_MIN_DIVMOD_ZERO_DIVISOR_RESULT, pto::CmpMode::EQ);
    pto::TAND(maskDividend, maskDividend, maskMinDivisor);
    pto::TSEL(qPatch, maskDividend, constTile, qPatch, qPatch);

    pto::TADDS(constTile, constTile, static_cast<int64_t>(-2));
    pto::TCMPS(maskDividend, src0Tile, static_cast<int64_t>(0), pto::CmpMode::GT);
    pto::TAND(maskDividend, maskDividend, maskMinDivisor);
    pto::TSEL(qPatch, maskDividend, constTile, qPatch, qPatch);
    pto::TSEL(qTile, maskMinDivisor, qPatch, qTile, qPatch);
}

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModNonV220Int64Compute(DstTile qTile, DstTile rTile, Src0Tile src0Tile, Src1Tile src1Tile, T4 tmp,
                                      size_t offset, size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
    using Int64TileDefine = pto::Tile<pto::TileType::Vec, int64_t, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using MaskTileDefine = pto::Tile<pto::TileType::Vec, uint8_t, tileH, DivModMaskCols<tileW>(),
                                     pto::BLayout::RowMajor, -1, -1>;
    Int64TileDefine tmp0DataTile(dstShape3, dstShape4);
    Int64TileDefine tmp1DataTile(dstShape3, dstShape4);
    Int64TileDefine tmp2DataTile(dstShape3, dstShape4);
    MaskTileDefine tmp3MaskTile(dstShape3, dstShape4);
    MaskTileDefine tmp4MaskTile(dstShape3, dstShape4);
    pto::TASSIGN(tmp0DataTile, DivModTmpAddr(tmp, offset, tileShapeSize, 0, sizeof(int64_t)));
    pto::TASSIGN(tmp1DataTile, DivModTmpAddr(tmp, offset, tileShapeSize, 1, sizeof(int64_t)));
    pto::TASSIGN(tmp2DataTile, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(int64_t)));
    pto::TASSIGN(tmp3MaskTile, DivModTmpAddr(tmp, offset, tileShapeSize, 2, sizeof(int64_t)));
    pto::TASSIGN(tmp4MaskTile, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(int64_t)));

    DivModNonV220Int<INT64_MAX_DIVMOD_ZERO_DIVISOR_RESULT, INT64_MIN_DIVMOD_ZERO_DIVISOR_RESULT>(
        qTile, src0Tile, src1Tile, tmp0DataTile, tmp1DataTile, tmp2DataTile, tmp3MaskTile, tmp4MaskTile);
    DivModNonV220Int64MinDivisor<tileH, tileW>(qTile, src0Tile, src1Tile, tmp, offset, dstShape3, dstShape4,
                                               tileShapeSize);
    pto::TMUL(rTile, qTile, src1Tile);
    pto::TSUB(rTile, src0Tile, rTile);

    // a == 0 && b == 0: q = 0, r = dtype MAX; other lanes keep the computed q/r.
    pto::TCMPS(tmp3MaskTile, src1Tile, 0, pto::CmpMode::EQ);
    pto::TCMPS(tmp4MaskTile, src0Tile, 0, pto::CmpMode::EQ);
    pto::TAND(tmp3MaskTile, tmp3MaskTile, tmp4MaskTile);
    pto::TSUB(tmp0DataTile, src0Tile, src0Tile);
    pto::TADDS(tmp1DataTile, tmp0DataTile, INT64_MAX_DIVMOD_ZERO_DIVISOR_RESULT);
    pto::TSEL(qTile, tmp3MaskTile, tmp0DataTile, qTile, tmp4MaskTile);
    pto::TSEL(rTile, tmp3MaskTile, tmp1DataTile, rTile, tmp4MaskTile);
}

#define OP_TILE_OP_DIVMOD TDivMod
template <typename T0, typename T1, typename T2, typename T3, typename T4>
TILEOP void TDivMod(T0 dst0Tile, T1 dst1Tile, T2 src0Tile, T3 src1Tile, T4 tmp)
{
    constexpr size_t DIVMOD_TMP_PLANE_COUNT = DivModTmpPlaneCount<typename T0::Type>();
    const auto dstLayout = dst0Tile.GetLayout();
    auto dstShape0 = dstLayout.template GetShapeDim<DIM_1ST, MAX_DIMS>();
    auto dstShape1 = dstLayout.template GetShapeDim<DIM_2ND, MAX_DIMS>();
    auto dstShape2 = dstLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>();
    auto dstShape3 = dstLayout.template GetShapeDim<DIM_4TH, MAX_DIMS>();
    auto dstShape4 = dstLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>();

    constexpr auto tileH = TileOp::GetTensorTileShapeDim<T0, DIM_4TH, MAX_DIMS>();
    constexpr auto tileW = TileOp::GetTensorTileShapeDim<T0, DIM_5TH, MAX_DIMS>();
    constexpr auto dstTypeSize = sizeof(typename T0::Type);
    constexpr auto tmpPlaneSize = TileOp::GetAnyAxisMergeResult<DIM_1ST, Std::tuple_size<typename T4::TileShape>::value,
                                                                typename T4::TileShape>() /
                                  DIVMOD_TMP_PLANE_COUNT;

    using DataTileDefine = pto::Tile<pto::TileType::Vec, typename T0::Type, tileH, tileW, pto::BLayout::RowMajor, -1,
                                     -1>;
    auto src0ExecTile = MakeElementwiseOperandExecTile(dst0Tile, src0Tile);
    auto src1ExecTile = MakeElementwiseOperandExecTile(dst0Tile, src1Tile);
    DataTileDefine qutotientTile(dstShape3, dstShape4);
    DataTileDefine remainderTile(dstShape3, dstShape4);

    for (LoopVar n0Index = 0; n0Index < dstShape0; n0Index++) {
        for (LoopVar n1Index = 0; n1Index < dstShape1; n1Index++) {
            for (LoopVar n2Index = 0; n2Index < dstShape2; n2Index++) {
                auto tileOffsets = TileOffset(n0Index, n1Index, n2Index);
                auto dstByteoffset = TileOp::GetPackedByteOffset<typename T0::Type>(
                    GenTileOffset(dst0Tile, tileOffsets));
                auto tmpByteOffset = TileOp::GetPackedByteOffset<typename T4::Type>(GenTileOffset(tmp, tileOffsets));
                AssignElementwiseOperandExecTile(src0ExecTile, src0Tile, tileOffsets);
                AssignElementwiseOperandExecTile(src1ExecTile, src1Tile, tileOffsets);
                pto::TASSIGN(qutotientTile, (uint64_t)(dst0Tile.GetAddr() + dstByteoffset));
                pto::TASSIGN(remainderTile, (uint64_t)(dst1Tile.GetAddr() + dstByteoffset));

                if constexpr (std::is_same_v<typename T0::Type, int8_t>) {
                    DivModInt8Compute<tileH, tileW>(qutotientTile, remainderTile, src0ExecTile, src1ExecTile, tmp,
                                                    tmpByteOffset, dstShape3, dstShape4, tmpPlaneSize);
                } else if constexpr (std::is_same_v<typename T0::Type, uint8_t>) {
                    DivModUint8Compute<tileH, tileW>(qutotientTile, remainderTile, src0ExecTile, src1ExecTile, tmp,
                                                     tmpByteOffset, dstShape3, dstShape4, tmpPlaneSize);
                } else if constexpr (std::is_same_v<typename T0::Type, int16_t>) {
                    DivModInt16Compute<tileH, tileW>(qutotientTile, remainderTile, src0ExecTile, src1ExecTile, tmp,
                                                     tmpByteOffset, dstShape3, dstShape4, tmpPlaneSize);
                } else if constexpr (std::is_same_v<typename T0::Type, uint16_t>) {
                    DivModUint16Compute<tileH, tileW>(qutotientTile, remainderTile, src0ExecTile, src1ExecTile, tmp,
                                                      tmpByteOffset, dstShape3, dstShape4, tmpPlaneSize);
                } else if constexpr (std::is_same_v<typename T0::Type, int32_t>) {
                    DivModInt32Compute<tileH, tileW>(qutotientTile, remainderTile, src0ExecTile, src1ExecTile, tmp,
                                                     tmpByteOffset, dstShape3, dstShape4, tmpPlaneSize);
                } else if constexpr (std::is_same_v<typename T0::Type, uint32_t> ||
                                     std::is_same_v<typename T0::Type, uint64_t>) {
                    DivModNonV220UnsignedCompute<tileH, tileW>(qutotientTile, remainderTile, src0ExecTile, src1ExecTile,
                                                               tmp, tmpByteOffset, dstShape3, dstShape4, tmpPlaneSize);
                } else {
                    DivModNonV220Int64Compute<tileH, tileW>(qutotientTile, remainderTile, src0ExecTile, src1ExecTile,
                                                            tmp, tmpByteOffset, dstShape3, dstShape4, tmpPlaneSize);
                }
            }
        }
    }
}

#endif // TILEOP_TILE_OPERATOR_VEC_BINARY_DIVMOD_H
