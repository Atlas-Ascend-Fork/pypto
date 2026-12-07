/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TILEOP_TILE_OPERATOR_VEC_BINARY_DIVMOD_INT8_INT16_H
#define TILEOP_TILE_OPERATOR_VEC_BINARY_DIVMOD_INT8_INT16_H

#include "divmod_common.h"

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModV220Int8Compute(DstTile qTile, DstTile rTile, Src0Tile src0Tile, Src1Tile src1Tile, T4 tmp,
                                  size_t offset, size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
    using T = typename DstTile::DType;
    using HalfTileDefine = pto::Tile<pto::TileType::Vec, half, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using Fp32TileDefine = pto::Tile<pto::TileType::Vec, float, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using MaskTileDefine = pto::Tile<pto::TileType::Vec, uint8_t, tileH, DIVMOD_MASK_WIDTH_SCALE_32BIT * tileW,
                                     pto::BLayout::RowMajor, -1, -1>;
    HalfTileDefine tmp0Tile(dstShape3, dstShape4);
    HalfTileDefine tmp1Tile(dstShape3, dstShape4);
    HalfTileDefine qTileHalf(dstShape3, dstShape4);
    HalfTileDefine rTileHalf(dstShape3, dstShape4);
    HalfTileDefine qSentHalf(dstShape3, dstShape4);
    HalfTileDefine scratchTile(dstShape3, dstShape4);
    Fp32TileDefine tmp2Tile(dstShape3, dstShape4);
    Fp32TileDefine tmp3Tile(dstShape3, dstShape4);
    MaskTileDefine zeroMask(dstShape3, dstShape4);
    MaskTileDefine aZeroMask(dstShape3, dstShape4);
    pto::TASSIGN(tmp0Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 0, sizeof(float)));
    pto::TASSIGN(tmp1Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 1, sizeof(float)));
    pto::TASSIGN(tmp2Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 2, sizeof(float)));
    pto::TASSIGN(tmp3Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(float)));
    // fp32->half TCVT is not safe with overlapping src/dst; use plane0's unused second half.
    pto::TASSIGN(qTileHalf, DivModTmpAddr(tmp, offset + tileShapeSize * sizeof(half), tileShapeSize, 0, sizeof(float)));
    pto::TASSIGN(rTileHalf, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(float)));
    pto::TASSIGN(qSentHalf, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(float)));
    pto::TASSIGN(zeroMask, DivModTmpAddr(tmp, offset, tileShapeSize, 4, sizeof(float)));
    pto::TASSIGN(aZeroMask, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(float)));
    pto::TASSIGN(scratchTile,
                 DivModTmpAddr(tmp, offset + DIVMOD_MASK_WIDTH_SCALE_32BIT * tileW - DIVMOD_SCRATCH_TAIL_BYTES,
                               tileShapeSize, 4, sizeof(float)));

    pto::TCVT(tmp0Tile, src0Tile, pto::RoundMode::CAST_NONE);
    SyncV();
    pto::TCVT(tmp1Tile, src1Tile, pto::RoundMode::CAST_NONE);
    SyncV();
    pto::TCVT(tmp2Tile, tmp0Tile, pto::RoundMode::CAST_NONE);
    SyncV();
    pto::TCVT(tmp3Tile, tmp1Tile, pto::RoundMode::CAST_NONE);
    SyncV();
    pto::TDIV<pto::DivAlgorithm::HIGH_PRECISION>(tmp2Tile, tmp2Tile, tmp3Tile);
    SyncV();
    pto::TCVT(qTileHalf, tmp2Tile, pto::RoundMode::CAST_FLOOR);
    SyncV();

    // b == 0: q = (a < 0) ? dtype MIN : dtype MAX, r = a
    constexpr half kZeroMax = static_cast<half>(
        static_cast<float>(static_cast<int32_t>(std::numeric_limits<T>::max())));
    constexpr half kZeroMin = static_cast<half>(
        static_cast<float>(static_cast<int32_t>(std::numeric_limits<T>::min())));
    if constexpr (std::is_signed_v<T>) {
        pto::TCMPS(zeroMask, tmp0Tile, static_cast<half>(0.0f), pto::CmpMode::LT);
        SyncV();
    }
    pto::TSUB(qSentHalf, tmp0Tile, tmp0Tile);
    SyncV();
    pto::TADDS(qSentHalf, qSentHalf, kZeroMin);
    SyncV();
    if constexpr (std::is_signed_v<T>) {
        pto::TSELS(qSentHalf, zeroMask, qSentHalf, scratchTile, kZeroMax);
        SyncV();
    } else {
        pto::TADDS(qSentHalf, qSentHalf, kZeroMax);
        SyncV();
    }
    pto::TCMPS(zeroMask, tmp1Tile, static_cast<half>(0.0f), pto::CmpMode::EQ);
    SyncV();
    pto::TSEL(qTileHalf, zeroMask, qSentHalf, qTileHalf, scratchTile);
    SyncV();
    pto::TCMPS(aZeroMask, tmp0Tile, static_cast<half>(0.0f), pto::CmpMode::EQ);
    SyncV();
    pto::TAND(aZeroMask, aZeroMask, zeroMask);
    SyncV();
    pto::TNOT(zeroMask, aZeroMask);
    SyncV();
    pto::TSELS(qTileHalf, zeroMask, qTileHalf, scratchTile, static_cast<half>(0.0f));
    SyncV();

    pto::TCVT(qTile, qTileHalf, pto::RoundMode::CAST_FLOOR, pto::SaturationMode::OFF);
    SyncV();
    pto::TCVT(qTileHalf, qTile, pto::RoundMode::CAST_NONE);
    SyncV();
    pto::TMUL(rTileHalf, qTileHalf, tmp1Tile);
    SyncV();
    pto::TSUB(rTileHalf, tmp0Tile, rTileHalf);
    SyncV();
    pto::TSELS(rTileHalf, zeroMask, rTileHalf, scratchTile, kZeroMax);
    SyncV();
    pto::TCVT(rTile, rTileHalf, pto::RoundMode::CAST_RINT);
    SyncV();
}

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModNonV220Int8Compute(DstTile qTile, DstTile rTile, Src0Tile src0Tile, Src1Tile src1Tile, T4 tmp,
                                     size_t offset, size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
    using T = typename DstTile::DType;
    using HalfTileDefine = pto::Tile<pto::TileType::Vec, half, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using Fp32TileDefine = pto::Tile<pto::TileType::Vec, float, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using MaskTileDefine = pto::Tile<pto::TileType::Vec, uint8_t, tileH, DivModMaskCols<tileW>(),
                                     pto::BLayout::RowMajor, -1, -1>;
    HalfTileDefine tmp0Tile(dstShape3, dstShape4);
    HalfTileDefine tmp1Tile(dstShape3, dstShape4);
    HalfTileDefine qTileHalf(dstShape3, dstShape4);
    HalfTileDefine rTileHalf(dstShape3, dstShape4);
    HalfTileDefine qSentHalf(dstShape3, dstShape4);
    HalfTileDefine scratchTile(dstShape3, dstShape4);
    Fp32TileDefine tmp2Tile(dstShape3, dstShape4);
    Fp32TileDefine tmp3Tile(dstShape3, dstShape4);
    MaskTileDefine zeroMask(dstShape3, dstShape4);
    MaskTileDefine aZeroMask(dstShape3, dstShape4);
    pto::TASSIGN(tmp0Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 0, sizeof(float)));
    pto::TASSIGN(tmp1Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 1, sizeof(float)));
    pto::TASSIGN(tmp2Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 2, sizeof(float)));
    pto::TASSIGN(tmp3Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(float)));
    // Same fix on the non-V220 int8 path: keep qTileHalf off the fp32 plane.
    pto::TASSIGN(qTileHalf, DivModTmpAddr(tmp, offset + tileShapeSize * sizeof(half), tileShapeSize, 0, sizeof(float)));
    pto::TASSIGN(rTileHalf, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(float)));
    pto::TASSIGN(qSentHalf, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(float)));
    pto::TASSIGN(zeroMask, DivModTmpAddr(tmp, offset, tileShapeSize, 4, sizeof(float)));
    pto::TASSIGN(aZeroMask, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(float)));
    pto::TASSIGN(scratchTile, DivModTmpAddr(tmp, offset + DivModMaskCols<tileW>() - DIVMOD_SCRATCH_TAIL_BYTES,
                                            tileShapeSize, 4, sizeof(float)));

    pto::TCVT(tmp0Tile, src0Tile, pto::RoundMode::CAST_NONE);
    pto::TCVT(tmp1Tile, src1Tile, pto::RoundMode::CAST_NONE);
    pto::TCVT(tmp2Tile, tmp0Tile, pto::RoundMode::CAST_NONE);
    pto::TCVT(tmp3Tile, tmp1Tile, pto::RoundMode::CAST_NONE);
    pto::TDIV<pto::DivAlgorithm::HIGH_PRECISION>(tmp2Tile, tmp2Tile, tmp3Tile);
    pto::TCVT(qTileHalf, tmp2Tile, pto::RoundMode::CAST_FLOOR);

    // b == 0: q = (a < 0) ? dtype MIN : dtype MAX, r = a
    constexpr half kZeroMax = static_cast<half>(
        static_cast<float>(static_cast<int32_t>(std::numeric_limits<T>::max())));
    constexpr half kZeroMin = static_cast<half>(
        static_cast<float>(static_cast<int32_t>(std::numeric_limits<T>::min())));
    pto::TCMPS(zeroMask, tmp0Tile, static_cast<half>(0.0f), pto::CmpMode::LT);
    pto::TSUB(qSentHalf, tmp0Tile, tmp0Tile);
    pto::TADDS(qSentHalf, qSentHalf, kZeroMin);
    pto::TSELS(qSentHalf, zeroMask, qSentHalf, scratchTile, kZeroMax);
    pto::TCMPS(zeroMask, tmp1Tile, static_cast<half>(0.0f), pto::CmpMode::EQ);
    pto::TSEL(qTileHalf, zeroMask, qSentHalf, qTileHalf, scratchTile);
    pto::TCMPS(aZeroMask, tmp0Tile, static_cast<half>(0.0f), pto::CmpMode::EQ);
    pto::TAND(aZeroMask, aZeroMask, zeroMask);
    pto::TNOT(zeroMask, aZeroMask);
    pto::TSELS(qTileHalf, zeroMask, qTileHalf, scratchTile, static_cast<half>(0.0f));

    pto::TCVT(qTile, qTileHalf, pto::RoundMode::CAST_FLOOR, pto::SaturationMode::OFF);
    pto::TCVT(qTileHalf, qTile,
              pto::RoundMode::CAST_NONE); // This is need, because qTileHalf must be int/uint, for calculate  rTile
    pto::TMUL(rTileHalf, qTileHalf, tmp1Tile);
    pto::TSUB(rTileHalf, tmp0Tile, rTileHalf);
    pto::TSELS(rTileHalf, zeroMask, rTileHalf, scratchTile, kZeroMax);
    pto::TCVT(rTile, rTileHalf, pto::RoundMode::CAST_RINT);
}

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModInt8Compute(DstTile qTile, DstTile rTile, Src0Tile src0Tile, Src1Tile src1Tile, T4 tmp, size_t offset,
                              size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
#ifdef __DAV_V220
    DivModV220Int8Compute<tileH, tileW>(qTile, rTile, src0Tile, src1Tile, tmp, offset, dstShape3, dstShape4,
                                        tileShapeSize);
#else
    DivModNonV220Int8Compute<tileH, tileW>(qTile, rTile, src0Tile, src1Tile, tmp, offset, dstShape3, dstShape4,
                                           tileShapeSize);
#endif
}

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModNonV220Uint8Compute(DstTile qTile, DstTile rTile, Src0Tile src0Tile, Src1Tile src1Tile, T4 tmp,
                                      size_t offset, size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
    using HalfTileDefine = pto::Tile<pto::TileType::Vec, half, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using Int16TileDefine = pto::Tile<pto::TileType::Vec, int16_t, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using MaskTileDefine = pto::Tile<pto::TileType::Vec, uint8_t, tileH, DivModMaskCols<tileW>(),
                                     pto::BLayout::RowMajor, -1, -1>;

    HalfTileDefine tmp0Tile(dstShape3, dstShape4);
    HalfTileDefine tmp1Tile(dstShape3, dstShape4);
    HalfTileDefine qTileHalf(dstShape3, dstShape4);
    HalfTileDefine rTileHalf(dstShape3, dstShape4);
    HalfTileDefine scratchTile(dstShape3, dstShape4);
    Int16TileDefine tmp2Tile(dstShape3, dstShape4);
    Int16TileDefine tmp3Tile(dstShape3, dstShape4);
    MaskTileDefine zeroMask(dstShape3, dstShape4);
    MaskTileDefine aZeroMask(dstShape3, dstShape4);
    pto::TASSIGN(tmp0Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 0, sizeof(float)));
    pto::TASSIGN(tmp1Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 1, sizeof(float)));
    pto::TASSIGN(tmp2Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 2, sizeof(float)));
    pto::TASSIGN(tmp3Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(float)));
    // Keep qTileHalf off the tmp2 plane on the non-V220 uint8 path as well.
    pto::TASSIGN(qTileHalf, DivModTmpAddr(tmp, offset + tileShapeSize * sizeof(half), tileShapeSize, 0, sizeof(float)));
    pto::TASSIGN(rTileHalf, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(float)));
    pto::TASSIGN(zeroMask, DivModTmpAddr(tmp, offset, tileShapeSize, 4, sizeof(float)));
    pto::TASSIGN(aZeroMask, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(float)));
    pto::TASSIGN(scratchTile, DivModTmpAddr(tmp, offset + DivModMaskCols<tileW>() - DIVMOD_SCRATCH_TAIL_BYTES,
                                            tileShapeSize, 4, sizeof(float)));

    pto::TCVT(tmp0Tile, src0Tile, pto::RoundMode::CAST_NONE);
    pto::TCVT(tmp1Tile, src1Tile, pto::RoundMode::CAST_NONE);
    pto::TCVT(tmp2Tile, tmp0Tile, pto::RoundMode::CAST_NONE);
    pto::TCVT(tmp3Tile, tmp1Tile, pto::RoundMode::CAST_NONE);
    pto::TDIV<pto::DivAlgorithm::HIGH_PRECISION>(tmp2Tile, tmp2Tile, tmp3Tile);

    // b == 0: q = dtype MAX, r = a
    pto::TCMPS(zeroMask, tmp1Tile, static_cast<half>(0.0f), pto::CmpMode::NE);
    pto::TSELS(tmp2Tile, zeroMask, tmp2Tile, scratchTile, UINT8_DIVMOD_ZERO_DIVISOR_RESULT);
    pto::TCMPS(aZeroMask, tmp0Tile, static_cast<half>(0.0f), pto::CmpMode::EQ);
    pto::TNOT(zeroMask, zeroMask);
    pto::TAND(aZeroMask, aZeroMask, zeroMask);
    pto::TNOT(zeroMask, aZeroMask);
    pto::TSELS(tmp2Tile, zeroMask, tmp2Tile, scratchTile, static_cast<int16_t>(0));

    pto::TCVT(qTile, tmp2Tile, pto::RoundMode::CAST_NONE, pto::SaturationMode::OFF);
    pto::TCVT(qTileHalf, qTile, pto::RoundMode::CAST_NONE);
    pto::TMUL(rTileHalf, qTileHalf, tmp1Tile);
    pto::TSUB(rTileHalf, tmp0Tile, rTileHalf);
    pto::TSELS(rTileHalf, zeroMask, rTileHalf, scratchTile,
               static_cast<half>(static_cast<float>(UINT8_DIVMOD_ZERO_DIVISOR_RESULT)));
    pto::TCVT(rTile, rTileHalf, pto::RoundMode::CAST_RINT);
}

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModUint8Compute(DstTile qTile, DstTile rTile, Src0Tile src0Tile, Src1Tile src1Tile, T4 tmp,
                               size_t offset, size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
#ifdef __DAV_V220
    DivModV220Int8Compute<tileH, tileW>(qTile, rTile, src0Tile, src1Tile, tmp, offset, dstShape3, dstShape4,
                                        tileShapeSize);
#else
    DivModNonV220Uint8Compute<tileH, tileW>(qTile, rTile, src0Tile, src1Tile, tmp, offset, dstShape3, dstShape4,
                                            tileShapeSize);
#endif
}

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModV220Int16Compute(DstTile qTile, DstTile rTile, Src0Tile src0Tile, Src1Tile src1Tile, T4 tmp,
                                   size_t offset, size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
    using Fp32TileDefine = pto::Tile<pto::TileType::Vec, float, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using MaskTileDefine = pto::Tile<pto::TileType::Vec, uint8_t, tileH, DIVMOD_MASK_WIDTH_SCALE_32BIT * tileW,
                                     pto::BLayout::RowMajor, -1, -1>;
    using I16TileDefine = pto::Tile<pto::TileType::Vec, int16_t, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    Fp32TileDefine tmp0Tile(dstShape3, dstShape4);
    Fp32TileDefine tmp1Tile(dstShape3, dstShape4);
    MaskTileDefine maskTile(dstShape3, dstShape4);
    MaskTileDefine aZeroMask(dstShape3, dstShape4);
    I16TileDefine src0I16(dstShape3, dstShape4);
    I16TileDefine src1I16(dstShape3, dstShape4);
    pto::TASSIGN(tmp0Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 0, sizeof(float)));
    pto::TASSIGN(tmp1Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 1, sizeof(float)));
    pto::TASSIGN(maskTile, DivModTmpAddr(tmp, offset, tileShapeSize, 2, sizeof(float)));
    pto::TASSIGN(aZeroMask, DivModTmpAddr(tmp, offset, tileShapeSize, 1, sizeof(float)));
    pto::TASSIGN(src0I16, (uint64_t)src0Tile.data());
    pto::TASSIGN(src1I16, (uint64_t)src1Tile.data());
    // qSentinel = (a < 0) ? INT16_MIN : INT16_MAX
    pto::TCVT(tmp0Tile, src0Tile, pto::RoundMode::CAST_NONE);
    SyncV();
    pto::TCMPS(maskTile, tmp0Tile, 0.0f, pto::CmpMode::LT);
    SyncV();
    pto::TSUB(qTile, src0Tile, src0Tile);
    SyncV();
    pto::TADDS(qTile, qTile, INT16_MIN_DIVMOD_ZERO_DIVISOR_RESULT);
    SyncV();
    pto::TSELS(qTile, maskTile, qTile, tmp0Tile, INT16_MAX_DIVMOD_ZERO_DIVISOR_RESULT);
    SyncV();

    // zeroMask = (b == 0)
    pto::TCVT(tmp0Tile, src1Tile, pto::RoundMode::CAST_NONE);
    SyncV();
    pto::TCMPS(maskTile, tmp0Tile, 0.0f, pto::CmpMode::EQ);
    SyncV();

    // safeA = zero ? qSentinel : a; safeB = zero ? 1 : b
    pto::TSEL(qTile, maskTile, qTile, src0I16, tmp0Tile);
    SyncV();
    pto::TSUB(rTile, src1Tile, src1Tile);
    SyncV();
    pto::TADDS(rTile, rTile, 1);
    SyncV();
    pto::TSEL(rTile, maskTile, rTile, src1I16, tmp0Tile);
    SyncV();

    // q = floor(float32(safeA) / float32(safeB))
    pto::TCVT(tmp0Tile, qTile, pto::RoundMode::CAST_NONE);
    SyncV();
    pto::TCVT(tmp1Tile, rTile, pto::RoundMode::CAST_NONE);
    SyncV();
    pto::TDIV<pto::DivAlgorithm::HIGH_PRECISION>(tmp0Tile, tmp0Tile, tmp1Tile);
    SyncV();
    pto::TCVT(qTile, tmp0Tile, pto::RoundMode::CAST_FLOOR, pto::SaturationMode::OFF);
    SyncV();

    // r = a - q*b, using the original a/b (b == 0 -> r = a)
    pto::TMUL(rTile, qTile, src1Tile);
    SyncV();
    pto::TSUB(rTile, src0Tile, rTile);
    SyncV();
    pto::TCVT(tmp0Tile, src0Tile, pto::RoundMode::CAST_NONE);
    SyncV();
    pto::TCMPS(aZeroMask, tmp0Tile, 0.0f, pto::CmpMode::EQ);
    SyncV();
    pto::TAND(aZeroMask, aZeroMask, maskTile);
    SyncV();
    pto::TNOT(maskTile, aZeroMask);
    SyncV();
    pto::TSELS(qTile, maskTile, qTile, tmp0Tile, static_cast<int16_t>(0));
    SyncV();
    pto::TSELS(rTile, maskTile, rTile, tmp0Tile, INT16_MAX_DIVMOD_ZERO_DIVISOR_RESULT);
    SyncV();
}

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModNonV220Int16Compute(DstTile qTile, DstTile rTile, Src0Tile src0Tile, Src1Tile src1Tile, T4 tmp,
                                      size_t offset, size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
    using Fp32TileDefine = pto::Tile<pto::TileType::Vec, float, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using MaskTileDefine = pto::Tile<pto::TileType::Vec, uint8_t, tileH, DivModMaskCols<tileW>(),
                                     pto::BLayout::RowMajor, -1, -1>;
    using I16TileDefine = pto::Tile<pto::TileType::Vec, int16_t, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    Fp32TileDefine tmp0Tile(dstShape3, dstShape4);
    Fp32TileDefine tmp1Tile(dstShape3, dstShape4);
    MaskTileDefine maskTile(dstShape3, dstShape4);
    MaskTileDefine aZeroMask(dstShape3, dstShape4);
    I16TileDefine src0I16(dstShape3, dstShape4);
    I16TileDefine src1I16(dstShape3, dstShape4);
    pto::TASSIGN(tmp0Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 0, sizeof(float)));
    pto::TASSIGN(tmp1Tile, DivModTmpAddr(tmp, offset, tileShapeSize, 1, sizeof(float)));
    pto::TASSIGN(maskTile, DivModTmpAddr(tmp, offset, tileShapeSize, 2, sizeof(float)));
    pto::TASSIGN(aZeroMask, DivModTmpAddr(tmp, offset, tileShapeSize, 1, sizeof(float)));
    pto::TASSIGN(src0I16, (uint64_t)src0Tile.data());
    pto::TASSIGN(src1I16, (uint64_t)src1Tile.data());
    // qSentinel = (a < 0) ? INT16_MIN : INT16_MAX
    pto::TCVT(tmp0Tile, src0Tile, pto::RoundMode::CAST_NONE);
    pto::TCMPS(maskTile, tmp0Tile, 0.0f, pto::CmpMode::LT);
    pto::TSUB(qTile, src0Tile, src0Tile);
    pto::TADDS(qTile, qTile, INT16_MIN_DIVMOD_ZERO_DIVISOR_RESULT);
    pto::TSELS(qTile, maskTile, qTile, tmp0Tile, INT16_MAX_DIVMOD_ZERO_DIVISOR_RESULT);

    // zeroMask = (b == 0)
    pto::TCVT(tmp0Tile, src1Tile, pto::RoundMode::CAST_NONE);
    pto::TCMPS(maskTile, tmp0Tile, 0.0f, pto::CmpMode::EQ);

    // safeA = zero ? qSentinel : a; safeB = zero ? 1 : b
    pto::TSEL(qTile, maskTile, qTile, src0I16, tmp0Tile);
    pto::TSUB(rTile, src1Tile, src1Tile);
    pto::TADDS(rTile, rTile, 1);
    pto::TSEL(rTile, maskTile, rTile, src1I16, tmp0Tile);

    // q = floor(float32(safeA) / float32(safeB))
    pto::TCVT(tmp0Tile, qTile, pto::RoundMode::CAST_NONE);
    pto::TCVT(tmp1Tile, rTile, pto::RoundMode::CAST_NONE);
    pto::TDIV<pto::DivAlgorithm::HIGH_PRECISION>(tmp0Tile, tmp0Tile, tmp1Tile);
    pto::TCVT(qTile, tmp0Tile, pto::RoundMode::CAST_FLOOR, pto::SaturationMode::OFF);

    // r = a - q*b, using the original a/b (b == 0 -> r = a)
    pto::TMUL(rTile, qTile, src1Tile);
    pto::TSUB(rTile, src0Tile, rTile);
    pto::TCVT(tmp0Tile, src0Tile, pto::RoundMode::CAST_NONE);
    pto::TCMPS(aZeroMask, tmp0Tile, 0.0f, pto::CmpMode::EQ);
    pto::TAND(aZeroMask, aZeroMask, maskTile);
    pto::TNOT(maskTile, aZeroMask);
    pto::TSELS(qTile, maskTile, qTile, tmp0Tile, static_cast<int16_t>(0));
    pto::TSELS(rTile, maskTile, rTile, tmp0Tile, INT16_MAX_DIVMOD_ZERO_DIVISOR_RESULT);
}

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModInt16Compute(DstTile qTile, DstTile rTile, Src0Tile src0Tile, Src1Tile src1Tile, T4 tmp,
                               size_t offset, size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
#ifdef __DAV_V220
    DivModV220Int16Compute<tileH, tileW>(qTile, rTile, src0Tile, src1Tile, tmp, offset, dstShape3, dstShape4,
                                         tileShapeSize);
#else
    DivModNonV220Int16Compute<tileH, tileW>(qTile, rTile, src0Tile, src1Tile, tmp, offset, dstShape3, dstShape4,
                                            tileShapeSize);
#endif
}

template <typename DstTile, typename SrcTile, typename ScratchTile, typename MaskTile, typename TmpTile>
TILEOP void DivModUint16Normalize(DstTile dst, SrcTile src, ScratchTile scratch, MaskTile mask, TmpTile tmp)
{
    pto::TCVT(dst, src, pto::RoundMode::CAST_NONE);
    SyncV();
    pto::TCMPS(mask, dst, 0.0f, pto::CmpMode::LT);
    SyncV();
    pto::TADDS(scratch, dst, UINT16_DIVMOD_NORMALIZE_OFFSET);
    SyncV();
    pto::TSEL(dst, mask, scratch, dst, tmp);
    SyncV();
}

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModV220Uint16Compute(DstTile qTile, DstTile rTile, Src0Tile src0I16, Src1Tile src1I16, T4 tmp,
                                    size_t offset, size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
    using Fp32TileDefine = pto::Tile<pto::TileType::Vec, float, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using I16TileDefine = pto::Tile<pto::TileType::Vec, int16_t, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using MaskTileDefine = pto::Tile<pto::TileType::Vec, uint8_t, tileH, DIVMOD_MASK_WIDTH_SCALE_32BIT * tileW,
                                     pto::BLayout::RowMajor, -1, -1>;
    Fp32TileDefine src0Fp32(dstShape3, dstShape4);
    Fp32TileDefine src1Fp32(dstShape3, dstShape4);
    Fp32TileDefine qFp32(dstShape3, dstShape4);
    Fp32TileDefine rFp32(dstShape3, dstShape4);
    Fp32TileDefine scratchFp32(dstShape3, dstShape4);
    MaskTileDefine zeroMask(dstShape3, dstShape4);
    MaskTileDefine aZeroMask(dstShape3, dstShape4);
    I16TileDefine qI16(dstShape3, dstShape4);
    I16TileDefine rI16(dstShape3, dstShape4);
    pto::TASSIGN(src0Fp32, DivModTmpAddr(tmp, offset, tileShapeSize, 0, sizeof(float)));
    pto::TASSIGN(src1Fp32, DivModTmpAddr(tmp, offset, tileShapeSize, 1, sizeof(float)));
    pto::TASSIGN(qFp32, DivModTmpAddr(tmp, offset, tileShapeSize, 2, sizeof(float)));
    pto::TASSIGN(rFp32, DivModTmpAddr(tmp, offset, tileShapeSize, 3, sizeof(float)));
    pto::TASSIGN(scratchFp32, DivModTmpAddr(tmp, offset, tileShapeSize, 4, sizeof(float)));
    pto::TASSIGN(zeroMask, DivModTmpAddr(tmp, offset, tileShapeSize, 5, sizeof(float)));
    pto::TASSIGN(aZeroMask, DivModTmpAddr(tmp, offset, tileShapeSize, 4, sizeof(float)));
    pto::TASSIGN(qI16, (uint64_t)qTile.data());
    pto::TASSIGN(rI16, (uint64_t)rTile.data());

    DivModUint16Normalize(src0Fp32, src0I16, rFp32, zeroMask, qFp32);
    DivModUint16Normalize(src1Fp32, src1I16, rFp32, zeroMask, qFp32);

    // zeroMask = (b == 0)
    pto::TCMPS(zeroMask, src1Fp32, 0.0f, pto::CmpMode::EQ);
    SyncV();

    // Zero-divisor guard: safeA is 0xFFFF and safeB is 1 when the divisor is zero, so
    // the quotient lands on the 0xFFFF sentinel.
    pto::TSUB(qI16, src0I16, src0I16);
    SyncV();
    pto::TADDS(qI16, qI16, UINT16_DIVMOD_ZERO_DIVISOR_RESULT);
    SyncV();
    pto::TSEL(qI16, zeroMask, qI16, src0I16, scratchFp32);
    SyncV();
    pto::TSUB(rI16, src1I16, src1I16);
    SyncV();
    pto::TADDS(rI16, rI16, static_cast<int16_t>(1));
    SyncV();
    pto::TSEL(rI16, zeroMask, rI16, src1I16, scratchFp32);
    SyncV();

    DivModUint16Normalize(src0Fp32, qI16, rFp32, zeroMask, qFp32);
    DivModUint16Normalize(src1Fp32, rI16, rFp32, zeroMask, qFp32);

    // q = floor(a / b)
    pto::TDIV<pto::DivAlgorithm::HIGH_PRECISION>(qFp32, src0Fp32, src1Fp32);
    SyncV();
    pto::TCVT(qFp32, qFp32, pto::RoundMode::CAST_FLOOR);
    SyncV();

    // r_safe = a - q*b; corr = floor(r_safe / b); q += corr
    pto::TMUL(rFp32, qFp32, src1Fp32);
    SyncV();
    pto::TSUB(rFp32, src0Fp32, rFp32);
    SyncV();
    pto::TDIV<pto::DivAlgorithm::HIGH_PRECISION>(scratchFp32, rFp32, src1Fp32);
    SyncV();
    pto::TCVT(scratchFp32, scratchFp32, pto::RoundMode::CAST_FLOOR);
    SyncV();
    pto::TADD(qFp32, qFp32, scratchFp32);
    SyncV();

    // Final r uses the original a/b: r = a - q*b, so b == 0 gives r = a.
    DivModUint16Normalize(src0Fp32, src0I16, rFp32, zeroMask, scratchFp32);
    DivModUint16Normalize(src1Fp32, src1I16, rFp32, zeroMask, scratchFp32);
    pto::TMUL(rFp32, qFp32, src1Fp32);
    SyncV();
    pto::TSUB(rFp32, src0Fp32, rFp32);
    SyncV();
    pto::TCVT(qI16, qFp32, pto::RoundMode::CAST_RINT, pto::SaturationMode::OFF);
    SyncV();
    pto::TCVT(rI16, rFp32, pto::RoundMode::CAST_RINT, pto::SaturationMode::OFF);
    SyncV();
    pto::TCMPS(zeroMask, src1Fp32, 0.0f, pto::CmpMode::EQ);
    SyncV();
    pto::TCMPS(aZeroMask, src0Fp32, 0.0f, pto::CmpMode::EQ);
    SyncV();
    pto::TAND(aZeroMask, aZeroMask, zeroMask);
    SyncV();
    pto::TNOT(zeroMask, aZeroMask);
    SyncV();
    pto::TSELS(qI16, zeroMask, qI16, qFp32, static_cast<int16_t>(0));
    SyncV();
    pto::TSELS(rI16, zeroMask, rI16, qFp32, UINT16_DIVMOD_ZERO_DIVISOR_RESULT);
    SyncV();
}

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModNonV220UnsignedCompute(DstTile qTile, DstTile rTile, Src0Tile src0Tile, Src1Tile src1Tile, T4 tmp,
                                         size_t offset, size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
    using MaskTileDefine = pto::Tile<pto::TileType::Vec, uint8_t, tileH, DivModMaskCols<tileW>(),
                                     pto::BLayout::RowMajor, -1, -1>;
    MaskTileDefine zeroMask(dstShape3, dstShape4);
    MaskTileDefine aZeroMask(dstShape3, dstShape4);
    MaskTileDefine scratchMask(dstShape3, dstShape4);
    pto::TASSIGN(zeroMask, DivModTmpAddr(tmp, offset, tileShapeSize, 0, sizeof(float)));
    pto::TASSIGN(aZeroMask, DivModTmpAddr(tmp, offset, tileShapeSize, 1, sizeof(float)));
    pto::TASSIGN(scratchMask, DivModTmpAddr(tmp, offset + DivModMaskCols<tileW>() - DIVMOD_SCRATCH_TAIL_BYTES,
                                            tileShapeSize, 0, sizeof(float)));
    pto::TDIV<pto::DivAlgorithm::HIGH_PRECISION>(qTile, src0Tile, src1Tile);
    pto::TMUL(rTile, qTile, src1Tile);
    pto::TSUB(rTile, src0Tile, rTile);
    pto::TCMPS(zeroMask, src1Tile, 0, pto::CmpMode::EQ);
    pto::TCMPS(aZeroMask, src0Tile, 0, pto::CmpMode::EQ);
    pto::TAND(aZeroMask, aZeroMask, zeroMask);
    pto::TNOT(zeroMask, zeroMask);
    pto::TSELS(qTile, zeroMask, qTile, scratchMask, std::numeric_limits<typename DstTile::DType>::max());
    pto::TNOT(zeroMask, aZeroMask);
    pto::TSELS(qTile, zeroMask, qTile, scratchMask, static_cast<typename DstTile::DType>(0));
    pto::TSELS(rTile, zeroMask, rTile, scratchMask, std::numeric_limits<typename DstTile::DType>::max());
}

template <auto tileH, auto tileW, typename T4, typename Src0Tile, typename Src1Tile, typename DstTile>
TILEOP void DivModUint16Compute(DstTile qTile, DstTile rTile, Src0Tile src0Tile, Src1Tile src1Tile, T4 tmp,
                                size_t offset, size_t dstShape3, size_t dstShape4, size_t tileShapeSize)
{
#ifdef __DAV_V220
    using I16TileDefine = pto::Tile<pto::TileType::Vec, int16_t, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    I16TileDefine src0I16(dstShape3, dstShape4);
    I16TileDefine src1I16(dstShape3, dstShape4);
    pto::TASSIGN(src0I16, (uint64_t)src0Tile.data());
    pto::TASSIGN(src1I16, (uint64_t)src1Tile.data());
    DivModV220Uint16Compute<tileH, tileW>(qTile, rTile, src0I16, src1I16, tmp, offset, dstShape3, dstShape4,
                                          tileShapeSize);
#else
    DivModNonV220UnsignedCompute<tileH, tileW>(qTile, rTile, src0Tile, src1Tile, tmp, offset, dstShape3, dstShape4,
                                               tileShapeSize);
#endif
}

#endif // TILEOP_TILE_OPERATOR_VEC_BINARY_DIVMOD_INT8_INT16_H
