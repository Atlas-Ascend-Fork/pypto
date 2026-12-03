/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TILEOP_TILE_OPERATOR_QUANTIZE_MX_H
#define TILEOP_TILE_OPERATOR_QUANTIZE_MX_H

#include "../pto_tile.h"
#include "utils/layout.h"
#include "utils/sync.h"
#include "utils/tile_tensor.h"
#include <type_traits>

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
// =============================================================================
// MX 量化
// =============================================================================
#define OP_TILE_OP_QUANT_MX TQuantMX
constexpr int kDequantScaleRoundingModeRoundUp = 0;
constexpr int kDequantScaleRoundingModeRoundDown = 1;
constexpr int kQuantMXPerformanceModeOn = 1;

template <int DEQUANT_SCALE_ROUNDING_MODE, typename DstTile, typename SrcTile, typename ExpTile, typename MaxTile,
          typename ScalingTile>
__aicore__ inline void QuantMXDispatch(DstTile& dstTile, SrcTile& srcTile, ExpTile& expTile, MaxTile& maxTile,
                                       ScalingTile& scalingTile)
{
    if constexpr (std::is_same_v<typename DstTile::DType, float4_e2m1x2_t>) {
        if constexpr (DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundUp) {
            pto::TQUANT<pto::QuantType::MXFP4_E2M1, DstTile, SrcTile, ExpTile, MaxTile, ScalingTile,
                        pto::QuantScaleAlg::NV>(dstTile, srcTile, &expTile, &maxTile, &scalingTile);
        } else {
            pto::TQUANT<pto::QuantType::MXFP4_E2M1, DstTile, SrcTile, ExpTile, MaxTile, ScalingTile,
                        pto::QuantScaleAlg::OCP>(dstTile, srcTile, &expTile, &maxTile, &scalingTile);
        }
    } else {
        if constexpr (DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundUp) {
            pto::TQUANT<pto::QuantType::MXFP8, DstTile, SrcTile, ExpTile, MaxTile, ScalingTile, pto::QuantScaleAlg::NV>(
                dstTile, srcTile, &expTile, &maxTile, &scalingTile);
        } else {
            pto::TQUANT<pto::QuantType::MXFP8, DstTile, SrcTile, ExpTile, MaxTile, ScalingTile,
                        pto::QuantScaleAlg::OCP>(dstTile, srcTile, &expTile, &maxTile, &scalingTile);
        }
    }
}

template <int DEQUANT_SCALE_ROUNDING_MODE, typename DstTile, typename SrcTile, typename ExpTile, typename MaxTile,
          typename ScalingTile>
__aicore__ inline void QuantMXDispatchDn(DstTile& dstTile, SrcTile& srcTile, ExpTile& expTile, MaxTile& maxTile,
                                         ScalingTile& scalingTile)
{
    if constexpr (std::is_same_v<typename DstTile::DType, float4_e2m1x2_t>) {
        if constexpr (DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundUp) {
            pto::TQUANT<0, pto::MxQuantAlg::NvMxFp4E2M1, true>(dstTile, srcTile, &expTile, &maxTile, &scalingTile);
        } else {
            pto::TQUANT<0, pto::MxQuantAlg::OcpMxFp4E2M1, true>(dstTile, srcTile, &expTile, &maxTile, &scalingTile);
        }
    } else {
        if constexpr (DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundUp) {
            pto::TQUANT<0, pto::MxQuantAlg::NvMxFp8E4M3, true>(dstTile, srcTile, &expTile, &maxTile, &scalingTile);
        } else {
            pto::TQUANT<0, pto::MxQuantAlg::OcpMxFp8E4M3, true>(dstTile, srcTile, &expTile, &maxTile, &scalingTile);
        }
    }
}

template <typename T, typename Layout>
__aicore__ inline size_t GetQuantMXPerformanceGroupedOffset(const Layout& layout, LoopVar n0Index, LoopVar n1Index,
                                                            LoopVar n2Index)
{
    (void)n0Index;
    constexpr auto srcRank = Std::tuple_size<typename T::Shape>::value;
    static_assert(srcRank >= 1 && srcRank <= 4, "TQuantMX only supports 1D to 4D input.");
    if constexpr (srcRank <= 2) {
        return 0;
    } else if constexpr (srcRank == 3) {
        return n2Index * layout.template GetStrideDim<DIM_4TH, MAX_DIMS>();
    } else {
        return n1Index * layout.template GetStrideDim<DIM_3RD, MAX_DIMS>() +
               n2Index * layout.template GetStrideDim<DIM_4TH, MAX_DIMS>();
    }
}

template <int DEQUANT_SCALE_ROUNDING_MODE = kDequantScaleRoundingModeRoundDown, int AXIS = -1, typename T0, typename T1,
          typename T2, typename T3, typename T4>
TILEOP void TQuantMXGeneral(T0 dst, T1 exp, T2 maxScratch, T3 scalingScratch, T4 src)
{
    (void)AXIS;
    const auto dstLayout = dst.GetLayout();
    const auto expLayout = exp.GetLayout();
    const auto maxLayout = maxScratch.GetLayout();
    const auto scalingLayout = scalingScratch.GetLayout();
    auto shape0 = dstLayout.template GetShapeDim<DIM_1ST, MAX_DIMS>();
    auto shape1 = dstLayout.template GetShapeDim<DIM_2ND, MAX_DIMS>();
    auto shape2 = dstLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>();
    auto expStride0 = expLayout.template GetStrideDim<DIM_1ST, MAX_DIMS>();
    auto expStride1 = expLayout.template GetStrideDim<DIM_2ND, MAX_DIMS>();
    auto expStride2 = expLayout.template GetStrideDim<DIM_3RD, MAX_DIMS>();

    constexpr auto expTileH = TileOp::GetTensorTileShapeDim<T1, DIM_4TH, MAX_DIMS>();
    constexpr auto expTileW = TileOp::GetTensorTileShapeDim<T1, DIM_5TH, MAX_DIMS>();
    using ExpByteTile = pto::Tile<pto::TileType::Vec, uint8_t, expTileH, expTileW, pto::BLayout::RowMajor, -1, -1>;

    auto dstTile = PtoTile<T0>(dst);
    auto maxTile = PtoTile<T2>(maxScratch);
    auto scalingTile = PtoTile<T3>(scalingScratch);
    auto srcTile = PtoTile<T4>(src);
    ExpByteTile expByteTile(expLayout.template GetShapeDim<DIM_4TH, MAX_DIMS>(),
                            expLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>());

    for (LoopVar n0Index = 0; n0Index < shape0; ++n0Index) {
        for (LoopVar n1Index = 0; n1Index < shape1; ++n1Index) {
            for (LoopVar n2Index = 0; n2Index < shape2; ++n2Index) {
                auto tileOffsets = TileOffset(n0Index, n1Index, n2Index);
                auto expTileOffset = n0Index * expStride0 + n1Index * expStride1 + n2Index * expStride2;
                auto maxTileOffset = GetQuantMXPerformanceGroupedOffset<T4>(maxLayout, n0Index, n1Index, n2Index);
                auto scalingTileOffset = GetQuantMXPerformanceGroupedOffset<T4>(scalingLayout, n0Index, n1Index,
                                                                                n2Index);
                auto srcTileAddr = (uint64_t)(src.GetAddr() +
                                              GenTileOffset(src, tileOffsets) * sizeof(typename T4::Type));
                dstTile.Assign(dst, tileOffsets);
                maxTile.Assign((uint64_t)(maxScratch.GetAddr() + maxTileOffset * sizeof(typename T2::Type)));
                scalingTile.Assign(
                    (uint64_t)(scalingScratch.GetAddr() + scalingTileOffset * sizeof(typename T3::Type)));
                srcTile.Assign(srcTileAddr);
                pto::TASSIGN(expByteTile, (uint64_t)(exp.GetAddr() + expTileOffset * sizeof(typename T1::Type)));
                if constexpr (DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundDown ||
                              DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundUp) {
                    QuantMXDispatch<DEQUANT_SCALE_ROUNDING_MODE>(dstTile.Data(), srcTile.Data(), expByteTile,
                                                                 maxTile.Data(), scalingTile.Data());
                } else {
                    static_assert(DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundDown ||
                                      DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundUp,
                                  "TQuantMX only supports ROUND_DOWN (OCP) and ROUND_UP (NV) modes currently.");
                }
            }
        }
    }
}

template <int DEQUANT_SCALE_ROUNDING_MODE = kDequantScaleRoundingModeRoundDown, int AXIS = -1, typename T0, typename T1,
          typename T2, typename T3, typename T4>
TILEOP void TQuantMXDn(T0 dst, T1 exp, T2 maxScratch, T3 scalingScratch, T4 src)
{
    (void)AXIS;
    const auto dstLayout = dst.GetLayout();
    const auto expLayout = exp.GetLayout();
    auto shape0 = dstLayout.template GetShapeDim<DIM_1ST, MAX_DIMS>();
    auto shape1 = dstLayout.template GetShapeDim<DIM_2ND, MAX_DIMS>();
    auto shape2 = dstLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>();
    auto expStride0 = expLayout.template GetStrideDim<DIM_1ST, MAX_DIMS>();
    auto expStride1 = expLayout.template GetStrideDim<DIM_2ND, MAX_DIMS>();
    auto expStride2 = expLayout.template GetStrideDim<DIM_3RD, MAX_DIMS>();

    constexpr auto expTileH = TileOp::GetTensorTileShapeDim<T1, DIM_4TH, MAX_DIMS>();
    constexpr auto expTileW = TileOp::GetTensorTileShapeDim<T1, DIM_5TH, MAX_DIMS>();
    using ExpByteTile = pto::Tile<pto::TileType::Vec, uint8_t, expTileH, expTileW, pto::BLayout::RowMajor, -1, -1>;

    auto dstTile = PtoTile<T0>(dst);
    auto maxTile = PtoTile<T2>(maxScratch);
    auto scalingTile = PtoTile<T3>(scalingScratch);
    // Other UB consumers may pad the plane height. Quantize only complete 64-row groups at the original row pitch.
    constexpr auto srcCols = TileOp::GetTensorTileShapeDim<T4, DIM_5TH, MAX_DIMS>();
    using SrcTile = pto::Tile<pto::TileType::Vec, typename T4::Type, expTileH * 64, srcCols, pto::BLayout::RowMajor, -1,
                              -1>;
    SrcTile srcTile(src.GetLayout().template GetShapeDim<DIM_4TH, MAX_DIMS>(),
                    src.GetLayout().template GetShapeDim<DIM_5TH, MAX_DIMS>());
    ExpByteTile expByteTile(expLayout.template GetShapeDim<DIM_4TH, MAX_DIMS>(),
                            expLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>());

    for (LoopVar n0Index = 0; n0Index < shape0; ++n0Index) {
        for (LoopVar n1Index = 0; n1Index < shape1; ++n1Index) {
            for (LoopVar n2Index = 0; n2Index < shape2; ++n2Index) {
                auto tileOffsets = TileOffset(n0Index, n1Index, n2Index);
                auto expTileOffset = n0Index * expStride0 + n1Index * expStride1 + n2Index * expStride2;
                auto srcTileAddr = (uint64_t)(src.GetAddr() +
                                              GenTileOffset(src, tileOffsets) * sizeof(typename T4::Type));
                dstTile.Assign(dst, tileOffsets);
                maxTile.Assign(maxScratch, tileOffsets);
                scalingTile.Assign(scalingScratch, tileOffsets);
                pto::TASSIGN(srcTile, srcTileAddr);
                pto::TASSIGN(expByteTile, (uint64_t)(exp.GetAddr() + expTileOffset * sizeof(typename T1::Type)));
                if constexpr (DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundDown ||
                              DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundUp) {
                    QuantMXDispatchDn<DEQUANT_SCALE_ROUNDING_MODE>(dstTile.Data(), srcTile, expByteTile, maxTile.Data(),
                                                                   scalingTile.Data());
                } else {
                    static_assert(DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundDown ||
                                      DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundUp,
                                  "TQuantMX only supports ROUND_DOWN (OCP) and ROUND_UP (NV) modes currently.");
                }
            }
        }
    }
}

template <int DEQUANT_SCALE_ROUNDING_MODE = kDequantScaleRoundingModeRoundDown, int AXIS = -1, typename T0, typename T1,
          typename T2, typename T3, typename T4>
TILEOP void TQuantMXPerformance(T0 dst, T1 exp, T2 maxScratch, T3 scalingScratch, T4 src)
{
    (void)AXIS;
    const auto dstLayout = dst.GetLayout();
    const auto maxLayout = maxScratch.GetLayout();
    const auto scalingLayout = scalingScratch.GetLayout();
    const auto srcLayout = src.GetLayout();
    auto shape0 = dstLayout.template GetShapeDim<DIM_1ST, MAX_DIMS>();
    auto shape1 = dstLayout.template GetShapeDim<DIM_2ND, MAX_DIMS>();
    auto shape2 = dstLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>();

    auto dstTile = PtoTile<T0>(dst);
    auto scalingTile = PtoTile<T3>(scalingScratch);
    auto srcTile = PtoTile<T4>(src);
    constexpr int kMxQuantGroupSize = 32;
    constexpr int kExpTileAlignElems = 32;
    constexpr auto srcTileH = TileOp::GetTensorTileShapeDim<T4, DIM_4TH, MAX_DIMS>();
    constexpr auto srcTileW = TileOp::GetTensorTileShapeDim<T4, DIM_5TH, MAX_DIMS>();
    constexpr auto expFlatTileW = srcTileH * ((srcTileW + kMxQuantGroupSize - 1) / kMxQuantGroupSize);
    constexpr auto expFlatTileWAligned = ((expFlatTileW + kExpTileAlignElems - 1) / kExpTileAlignElems) *
                                         kExpTileAlignElems;
    constexpr auto maxTileH = TileOp::GetTensorTileShapeDim<T2, DIM_4TH, MAX_DIMS>();
    constexpr auto maxTileW = TileOp::GetTensorTileShapeDim<T2, DIM_5TH, MAX_DIMS>();
    using ExpByteTile = pto::Tile<pto::TileType::Vec, uint8_t, 1, expFlatTileWAligned, pto::BLayout::RowMajor, -1, -1>;
    using MaxDtype = std::conditional_t<std::is_same_v<typename T2::Type, bool>, uint8_t, typename T2::Type>;
    using MaxTile = pto::Tile<pto::TileType::Vec, MaxDtype, maxTileH, maxTileW, pto::BLayout::RowMajor, -1, -1>;
    ExpByteTile expByteTile(
        1, srcLayout.template GetShapeDim<DIM_4TH, MAX_DIMS>() *
               ((srcLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>() + kMxQuantGroupSize - 1) / kMxQuantGroupSize));
    MaxTile maxTile(maxLayout.template GetShapeDim<DIM_4TH, MAX_DIMS>(),
                    maxLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>());

    for (LoopVar n0Index = 0; n0Index < shape0; ++n0Index) {
        for (LoopVar n1Index = 0; n1Index < shape1; ++n1Index) {
            for (LoopVar n2Index = 0; n2Index < shape2; ++n2Index) {
                auto tileOffsets = TileOffset(n0Index, n1Index, n2Index);
                auto expTileOffset = GenTileOffset(exp, tileOffsets);
                auto maxTileOffset = GetQuantMXPerformanceGroupedOffset<T4>(maxLayout, n0Index, n1Index, n2Index);
                auto scalingTileOffset = GetQuantMXPerformanceGroupedOffset<T4>(scalingLayout, n0Index, n1Index,
                                                                                n2Index);
                auto srcTileAddr = (uint64_t)(src.GetAddr() +
                                              GenTileOffset(src, tileOffsets) * sizeof(typename T4::Type));
                dstTile.Assign(dst, tileOffsets);
                scalingTile.Assign(
                    (uint64_t)(scalingScratch.GetAddr() + scalingTileOffset * sizeof(typename T3::Type)));
                srcTile.Assign(srcTileAddr);
                pto::TASSIGN(expByteTile, (uint64_t)(exp.GetAddr() + expTileOffset * sizeof(typename T1::Type)));
                pto::TASSIGN(maxTile, (uint64_t)(maxScratch.GetAddr() + maxTileOffset * sizeof(typename T2::Type)));
                if constexpr (DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundDown ||
                              DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundUp) {
                    QuantMXDispatch<DEQUANT_SCALE_ROUNDING_MODE>(dstTile.Data(), srcTile.Data(), expByteTile, maxTile,
                                                                 scalingTile.Data());
                } else {
                    static_assert(DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundDown ||
                                      DEQUANT_SCALE_ROUNDING_MODE == kDequantScaleRoundingModeRoundUp,
                                  "TQuantMX only supports ROUND_DOWN (OCP) and ROUND_UP (NV) modes currently.");
                }
            }
        }
    }
}

template <int DEQUANT_SCALE_ROUNDING_MODE = kDequantScaleRoundingModeRoundDown, int AXIS = -1, int PERFORMANCE_MODE = 0,
          typename T0, typename T1, typename T2, typename T3, typename T4>
TILEOP void TQuantMX(T0 dst, T1 exp, T2 maxScratch, T3 scalingScratch, T4 src)
{
    auto scale = MakeMxScaleTensor<T1>(exp);
    constexpr auto srcRank = Std::tuple_size<typename T4::Shape>::value;
    if constexpr (srcRank >= 2 && AXIS == static_cast<int>(srcRank) - 2) {
        TQuantMXDn<DEQUANT_SCALE_ROUNDING_MODE, AXIS>(dst, scale, maxScratch, scalingScratch, src);
    } else if constexpr (PERFORMANCE_MODE == kQuantMXPerformanceModeOn) {
        constexpr auto rowWidth = TileOp::GetTensorTileShapeDim<decltype(scale), DIM_5TH, MAX_DIMS>();
        const auto groups = (src.GetLayout().template GetShapeDim<DIM_5TH, MAX_DIMS>() + 31) / 32;
        // The flat performance tile requires contiguous scale rows.
        if (rowWidth != groups) {
            TQuantMXGeneral<DEQUANT_SCALE_ROUNDING_MODE, AXIS>(dst, scale, maxScratch, scalingScratch, src);
            return;
        }
        TQuantMXPerformance<DEQUANT_SCALE_ROUNDING_MODE, AXIS>(dst, scale, maxScratch, scalingScratch, src);
    } else {
        TQuantMXGeneral<DEQUANT_SCALE_ROUNDING_MODE, AXIS>(dst, scale, maxScratch, scalingScratch, src);
    }
}

template <int MODE, int AXIS, int PERFORMANCE_MODE, typename T0, typename T1, typename T2, typename T3, typename T4>
TILEOP void TQuantMXPadded(T0 dst, T1 exp, T2 maxScratch, T3 scalingScratch, T4 src)
{
    constexpr auto pairsPerBlock = 32 / sizeof(uint16_t);
    constexpr auto rank = Std::tuple_size<typename T4::Shape>::value;
    constexpr bool dn = rank >= 2 && AXIS == static_cast<int>(rank) - 2;
    constexpr auto srcCols = TileOp::GetTensorTileShapeDim<T4, DIM_5TH, MAX_DIMS>();
    // The ISA scale tile follows the quantization input, independently of the consumer's UB padding.
    constexpr auto rowPairs = dn ? srcCols : (srcCols + 63) / 64;
    constexpr auto tileRows = TileOp::GetTensorTileShapeDim<T1, DIM_3RD, MAX_DIMS>();
    using PackedLayout = LocalLayout5Dim<TileOp::GetTensorTileShapeDim<T1, DIM_1ST, MAX_DIMS>(),
                                         TileOp::GetTensorTileShapeDim<T1, DIM_2ND, MAX_DIMS>(), tileRows,
                                         (rowPairs + pairsPerBlock - 1) / pairsPerBlock * pairsPerBlock, 2>;
    const auto layout = exp.GetLayout();
    auto batches = layout.template GetShapeDim<DIM_1ST, MAX_DIMS>();
    auto planes = layout.template GetShapeDim<DIM_2ND, MAX_DIMS>();
    auto rows = layout.template GetShapeDim<DIM_3RD, MAX_DIMS>();
    auto pairs = layout.template GetShapeDim<DIM_4TH, MAX_DIMS>();
    constexpr auto packedPairs = (rowPairs + pairsPerBlock - 1) / pairsPerBlock * pairsPerBlock;
    constexpr auto dstRowBytes = TileOp::GetTensorTileShapeDim<T1, DIM_4TH, MAX_DIMS>() *
                                 TileOp::GetTensorTileShapeDim<T1, DIM_5TH, MAX_DIMS>();
    static_assert(packedPairs * sizeof(uint16_t) <= dstRowBytes);
    TileTensor<typename T1::Type, PackedLayout> packed(exp.GetAddr(), Shape5Dim(batches, planes, rows, pairs, 2));
    TQuantMX<MODE, AXIS, PERFORMANCE_MODE>(dst, packed, maxScratch, scalingScratch, src);

    constexpr unsigned lanes = CCE_VL / sizeof(uint16_t);
    constexpr unsigned dstStride = TileOp::GetTensorStrideDim<T1, DIM_4TH, MAX_DIMS>() / sizeof(uint16_t);
    using SrcRow = pto::Tile<pto::TileType::Vec, uint16_t, 1, lanes, pto::BLayout::RowMajor, -1, -1>;
    using DstCol = pto::Tile<pto::TileType::Vec, uint16_t, lanes, dstStride, pto::BLayout::RowMajor, -1, -1>;
    constexpr auto maxBytes = GetAllAxisTileProduct<T2>() * sizeof(typename T2::Type);
    constexpr auto scalingBytes = GetAllAxisTileProduct<T3>() * sizeof(typename T3::Type);
    // TMOV loads a full vector even for the last partial chunk of a packed row.
    constexpr auto readBytes = (packedPairs + lanes - 1) / lanes * CCE_VL;
    constexpr bool useTranspose = dstRowBytes >= readBytes && (maxBytes >= CCE_VL || scalingBytes >= CCE_VL);
    if constexpr (!useTranspose) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }
    // Expand backwards so a destination row or chunk cannot overwrite unread packed pairs.
    for (auto b = batches; b > 0; --b) {
        for (auto p = planes; p > 0; --p) {
            for (auto r = rows; r > 0; --r) {
                const auto row = TileOffset(b - 1, p - 1, r - 1);
                if constexpr (useTranspose) {
                    const auto scratchAddr = maxBytes >= CCE_VL ? maxScratch.GetAddr() : scalingScratch.GetAddr();
                    for (auto end = pairs; end > 0;) {
                        const auto start = (end - 1) / lanes * lanes;
                        const auto count = end - start;
                        SrcRow packedRow(1, count);
                        SrcRow srcRow(1, count);
                        DstCol dstCol(count, 1);
                        pto::TASSIGN(packedRow, packed.GetLinearAddr(row) + start * sizeof(uint16_t));
                        pto::TASSIGN(srcRow, scratchAddr);
                        pto::TASSIGN(dstCol, exp.GetLinearAddr(row) + start * dstStride * sizeof(uint16_t));
                        pto::TMOV(srcRow, packedRow);
                        pto::TTRANS(dstCol, srcRow, srcRow);
                        end = start;
                    }
                } else {
                    auto* srcPairs = reinterpret_cast<volatile __ubuf__ uint16_t*>(packed.GetLinearAddr(row));
                    auto* dstPairs = reinterpret_cast<volatile __ubuf__ uint16_t*>(exp.GetLinearAddr(row));
                    for (auto i = pairs; i > 0; --i) {
                        dstPairs[(i - 1) * dstStride] = srcPairs[i - 1];
                    }
                }
            }
        }
    }
    if constexpr (!useTranspose) {
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }
}
#endif // defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)

#endif // TILEOP_TILE_OPERATOR_QUANTIZE_MX_H
