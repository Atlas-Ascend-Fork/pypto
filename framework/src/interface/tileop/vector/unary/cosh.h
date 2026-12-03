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
 * \file cosh.h
 * \brief Vector hyperbolic cosine tile operation.
 */

#ifndef TILEOP_TILE_OPERATOR_VEC_UNARY_COSH_H
#define TILEOP_TILE_OPERATOR_VEC_UNARY_COSH_H

#include "basic.h"

#if defined(PTO_NPU_ARCH_A2A3)
template <typename T0, typename T1, typename T2>
TILEOP void TCoshCompute(T0 dstTile, T1 srcTile, T2 tmpTile)
{
    constexpr float SCALAR_ZERO_POINT_FIVE = 0.5f;
    constexpr float SCALAR_NEGATIVE_ONE_POINT_FIVE = -1.5f;

    // cosh(x) = 0.5 * (exp(x / 2) + exp(-3 * x / 2)) * exp(x / 2)
    pto::TABS(tmpTile, srcTile);
    SyncV();
    pto::TMULS(dstTile, tmpTile, SCALAR_NEGATIVE_ONE_POINT_FIVE);
    SyncV();
    pto::TMULS(tmpTile, tmpTile, SCALAR_ZERO_POINT_FIVE);
    SyncV();
    pto::TEXP<pto::ExpAlgorithm::HIGH_PRECISION>(tmpTile, tmpTile);
    SyncV();
    pto::TEXP<pto::ExpAlgorithm::HIGH_PRECISION>(dstTile, dstTile);
    SyncV();
    pto::TADD(dstTile, dstTile, tmpTile);
    SyncV();
    pto::TMULS(dstTile, dstTile, SCALAR_ZERO_POINT_FIVE);
    SyncV();
    pto::TMUL(dstTile, dstTile, tmpTile);
    SyncV();
}
#else
template <typename T0, typename T1, typename T2, typename T3, typename T4, typename T5, typename T6>
TILEOP void TCoshCompute(T0 dstTile, T1 srcTile, T2 tmp0Tile, T3 tmp1Tile, T4 tmp2Tile, T5 tmp0IntTile, T6 tmp2MaskTile)
{
    constexpr float kLog2e = 1.442695041f;
    constexpr float kNegLn2Hi = -0.6931471825f;
    constexpr float kLn2Lo = 1.9046542e-9f;
    constexpr float kExpMagic = 12583037.0f;
    constexpr int32_t kFp32MantissaBits = 23;
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
    constexpr float kNClamp = 130.0f;
    constexpr float kExpC7 = 1.984126984e-4f;
    constexpr float kExpCoeffs[] = {
        1.388888889e-3f, 8.333333333e-3f, 4.166666667e-2f, 1.666666667e-1f, 0.5f, 1.0f, 1.0f};
#else
    constexpr float kNClamp = 126.0f;
#endif
    constexpr float kHalfInv8 = 0.125f;
    constexpr float kTwo = 2.0f;
    constexpr float kOvfThreshold = 90.0f;
    constexpr float kInf = std::numeric_limits<float>::infinity();

    // ax = abs(x), temporarily stored in dstTile.
    pto::TABS(dstTile, srcTile);
    pto::TMULS(tmp0Tile, dstTile, kLog2e);
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
    // Match ops-math's round-to-nearest range reduction for nonnegative ax.
    pto::TADDS(tmp0Tile, tmp0Tile, 0.5f);
#endif
    pto::TCVT(tmp0Tile, tmp0Tile, pto::RoundMode::CAST_TRUNC);
    pto::TMINS(tmp0Tile, tmp0Tile, kNClamp);
    // r = ax
    pto::TADDS(tmp1Tile, dstTile, 0.0f);
    // r += n * (-ln2_hi)
    pto::TMULS(tmp2Tile, tmp0Tile, 0.0f);
    pto::TADDS(tmp2Tile, tmp2Tile, kNegLn2Hi);
    pto::TMULA(tmp1Tile, tmp0Tile, tmp2Tile);
    // r += n * (+ln2_lo)
    pto::TMULS(tmp2Tile, tmp2Tile, 0.0f);
    pto::TADDS(tmp2Tile, tmp2Tile, kLn2Lo);
    pto::TMULA(tmp1Tile, tmp0Tile, tmp2Tile);
    // p2 = 2^(n - 2)
    pto::TADDS(tmp0Tile, tmp0Tile, kExpMagic);
    pto::TSHLS(tmp0IntTile, tmp0IntTile, kFp32MantissaBits);
    // er = exp(r) * p2 = exp(ax) / 4
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
    // Evaluate the ops-math degree-seven polynomial with one fused rounding per term.
    pto::TEXPANDS(tmp2Tile, kExpC7);
    for (const float coefficient : kExpCoeffs) {
        pto::TEXPANDS(dstTile, coefficient);
        pto::TMADD(tmp2Tile, tmp1Tile, dstTile);
    }
    pto::TMUL(tmp1Tile, tmp2Tile, tmp0Tile);
    // Restore ax from the original input. OP_COSH excludes source/destination buffer reuse.
    pto::TABS(dstTile, srcTile);
#else
    pto::TEXP(tmp1Tile, tmp1Tile);
    pto::TMUL(tmp1Tile, tmp1Tile, tmp0Tile);
#endif
    // Generate the overflow mask before overwriting ax in dstTile.
    // NaN >= 90 is false, so the naturally computed NaN is preserved.
    pto::TCMPS(tmp2MaskTile, dstTile, kOvfThreshold, pto::CmpMode::GE);
    // dst = 0.125 / er
    pto::TRECIP(dstTile, tmp1Tile);
    pto::TMULS(dstTile, dstTile, kHalfInv8);
    // tmp0 = 2 * er
    pto::TMULS(tmp0Tile, tmp1Tile, kTwo);
    // dst = 2 * er + 0.125 / er
    pto::TADD(dstTile, tmp0Tile, dstTile);
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
    pto::TEXPANDS(tmp0Tile, kInf);
#else
    pto::TADDS(tmp0Tile, tmp0Tile, kInf);
#endif
    // Select +inf on overflow; otherwise preserve the regular result.
    // er in tmp1Tile is dead and can be used as TSEL scratch.
    pto::TSEL(dstTile, tmp2MaskTile, tmp0Tile, dstTile, tmp1Tile);
}
#endif

#define OP_TILE_OP_COSH TCosh
template <typename T0, typename T1, typename T2>
TILEOP void TCosh(T0 dst, T1 src, T2 tmp)
{
    const auto dstLayout = dst.GetLayout();
    auto dstShape0 = dstLayout.template GetShapeDim<DIM_1ST, MAX_DIMS>();
    auto dstShape1 = dstLayout.template GetShapeDim<DIM_2ND, MAX_DIMS>();
    auto dstShape2 = dstLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>();
    auto dstShape3 = dstLayout.template GetShapeDim<DIM_4TH, MAX_DIMS>();
    auto dstShape4 = dstLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>();

    constexpr auto tileH = TileOp::GetTensorTileShapeDim<T0, DIM_4TH, MAX_DIMS>();
    constexpr auto tileW = TileOp::GetTensorTileShapeDim<T0, DIM_5TH, MAX_DIMS>();
    constexpr auto dstTypeSize = sizeof(typename T0::Type);
    auto tileShapeSize = dstShape0 * dstShape1 * dstShape2 * dstShape3 * tileW;

    using DataTileDefine = pto::Tile<pto::TileType::Vec, typename T0::Type, tileH, tileW, pto::BLayout::RowMajor, -1,
                                     -1>;
    DataTileDefine dstTile(dstShape3, dstShape4);
    auto srcExecTile = MakeElementwiseOperandExecTile(dst, src);

#if defined(PTO_NPU_ARCH_A2A3)
    DataTileDefine tmpTile(dstShape3, dstShape4);
#else
    using IntTileDefine = pto::Tile<pto::TileType::Vec, int32_t, tileH, tileW, pto::BLayout::RowMajor, -1, -1>;
    using MaskTileDefine = pto::Tile<pto::TileType::Vec, uint8_t, tileH, tileW * sizeof(float), pto::BLayout::RowMajor,
                                     -1, -1>;

    DataTileDefine tmp0Tile(dstShape3, dstShape4);
    DataTileDefine tmp1Tile(dstShape3, dstShape4);
    DataTileDefine tmp2Tile(dstShape3, dstShape4);
    IntTileDefine tmp0IntTile(dstShape3, dstShape4);
    MaskTileDefine tmp2MaskTile(dstShape3, dstShape4);
    constexpr size_t TMP2_SLOT = 2;
#endif

    for (LoopVar n0Index = 0; n0Index < dstShape0; n0Index++) {
        for (LoopVar n1Index = 0; n1Index < dstShape1; n1Index++) {
            for (LoopVar n2Index = 0; n2Index < dstShape2; n2Index++) {
                auto tileOffsets = TileOffset(n0Index, n1Index, n2Index);
                auto dstOffset = GenTileOffset(dst, tileOffsets);
                auto tmpByteOffset = TileOp::GetPackedByteOffset<typename T2::Type>(GenTileOffset(tmp, tileOffsets));
                pto::TASSIGN(dstTile, (uint64_t)(dst.GetAddr() + dstOffset * dstTypeSize));
                AssignElementwiseOperandExecTile(srcExecTile, src, tileOffsets);

#if defined(PTO_NPU_ARCH_A2A3)
                pto::TASSIGN(tmpTile, (uint64_t)(tmp.GetAddr() + tmpByteOffset));
                TCoshCompute(dstTile, srcExecTile, tmpTile);
#else
                auto tmp0Addr = static_cast<uint64_t>(tmp.GetAddr() + tmpByteOffset);
                auto tmp1Addr = static_cast<uint64_t>(tmp.GetAddr() + tmpByteOffset + tileShapeSize * dstTypeSize);
                auto tmp2Addr = static_cast<uint64_t>(tmp.GetAddr() + tmpByteOffset +
                                                      TMP2_SLOT * tileShapeSize * dstTypeSize);

                pto::TASSIGN(tmp0Tile, tmp0Addr);
                pto::TASSIGN(tmp1Tile, tmp1Addr);
                pto::TASSIGN(tmp2Tile, tmp2Addr);
                pto::TASSIGN(tmp0IntTile, tmp0Addr);
                pto::TASSIGN(tmp2MaskTile, tmp2Addr);

                TCoshCompute(dstTile, srcExecTile, tmp0Tile, tmp1Tile, tmp2Tile, tmp0IntTile, tmp2MaskTile);
#endif
            }
        }
    }
}

#endif // TILEOP_TILE_OPERATOR_VEC_UNARY_COSH_H
