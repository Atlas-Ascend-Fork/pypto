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
 * \file rounding.h
 * \brief Unary rounding tile operations: ceil, floor, trunc and round.
 */

#ifndef TILEOP_TILE_OPERATOR_VEC_UNARY_ROUNDING_H
#define TILEOP_TILE_OPERATOR_VEC_UNARY_ROUNDING_H

#include "utils/sync.h"
#include "../pto_tile.h"
#include "utils/layout.h"
#include "utils/tile_tensor.h"

#include <cmath>
#include <limits>

template <typename Ttemp, typename T0, typename T1>
TILEOP void CeilComputeImpl(T0 dst, T1 src)
{
    if constexpr (std::is_integral_v<typename T1::DType>) {
        pto::TMOV(dst, src);
    } else {
        pto::TCVT(dst, src, pto::RoundMode::CAST_CEIL);
    }
}

#define OP_TILE_OP_CEIL TCEIL
template <typename T0, typename T1>
TILEOP void TCeil(T0 dst, T1 src)
{
    if constexpr (std::is_integral_v<typename T1::Type>) {
        if ((uint64_t)dst.GetAddr() == (uint64_t)src.GetAddr()) {
            return;
        }
    }

    using SrcExecDtype = typename ElementwiseOperandExecConfig<T0, T1>::OperandDtype;
    if constexpr (TileOp::IsConstContinous<T0, T1>()) {
        auto dstTile = PtoTile<T0, pto::BLayout::RowMajor, true>().Data();
        auto srcTile = PtoTile<T0, pto::BLayout::RowMajor, true, SrcExecDtype>().Data();
        pto::TASSIGN(dstTile, (uint64_t)dst.GetAddr());
        pto::TASSIGN(srcTile, (uint64_t)src.GetAddr());
        CeilComputeImpl<float>(dstTile, srcTile);
        return;
    }

    const auto dstLayout = dst.GetLayout();
    auto shape0 = dstLayout.template GetShapeDim<DIM_1ST, MAX_DIMS>();
    auto shape1 = dstLayout.template GetShapeDim<DIM_2ND, MAX_DIMS>();
    auto shape2 = dstLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>();

    auto dstTile = PtoTile<T0>(dst);
    auto srcExecTile = MakeElementwiseOperandExecTile(dst, src);

    for (LoopVar n0Index = 0; n0Index < shape0; ++n0Index) {
        for (LoopVar n1Index = 0; n1Index < shape1; ++n1Index) {
            for (LoopVar n2Index = 0; n2Index < shape2; ++n2Index) {
                auto tileOffsets = TileOffset(n0Index, n1Index, n2Index);
                dstTile.Assign(dst, tileOffsets);
                AssignElementwiseOperandExecTile(srcExecTile, src, tileOffsets);
                CeilComputeImpl<float>(dstTile.Data(), srcExecTile);
            }
        }
    }
}

template <typename Ttemp, typename T0, typename T1>
TILEOP void FloorComputeImpl(T0 dst, T1 src)
{
    if constexpr (std::is_integral_v<typename T1::DType>) {
        pto::TMOV(dst, src);
    } else {
        pto::TCVT(dst, src, pto::RoundMode::CAST_FLOOR);
    }
}

#define OP_TILE_OP_FLOOR TFLOOR
template <typename T0, typename T1>
TILEOP void TFloor(T0 dst, T1 src)
{
    if constexpr (std::is_integral_v<typename T1::Type>) {
        if ((uint64_t)dst.GetAddr() == (uint64_t)src.GetAddr()) {
            return;
        }
    }

    using SrcExecDtype = typename ElementwiseOperandExecConfig<T0, T1>::OperandDtype;
    if constexpr (TileOp::IsConstContinous<T0, T1>()) {
        auto dstTile = PtoTile<T0, pto::BLayout::RowMajor, true>().Data();
        auto srcTile = PtoTile<T0, pto::BLayout::RowMajor, true, SrcExecDtype>().Data();
        pto::TASSIGN(dstTile, (uint64_t)dst.GetAddr());
        pto::TASSIGN(srcTile, (uint64_t)src.GetAddr());
        FloorComputeImpl<float>(dstTile, srcTile);
        return;
    }

    const auto dstLayout = dst.GetLayout();
    auto shape0 = dstLayout.template GetShapeDim<DIM_1ST, MAX_DIMS>();
    auto shape1 = dstLayout.template GetShapeDim<DIM_2ND, MAX_DIMS>();
    auto shape2 = dstLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>();

    auto dstTile = PtoTile<T0>(dst);
    auto srcExecTile = MakeElementwiseOperandExecTile(dst, src);

    for (LoopVar n0Index = 0; n0Index < shape0; ++n0Index) {
        for (LoopVar n1Index = 0; n1Index < shape1; ++n1Index) {
            for (LoopVar n2Index = 0; n2Index < shape2; ++n2Index) {
                auto tileOffsets = TileOffset(n0Index, n1Index, n2Index);
                dstTile.Assign(dst, tileOffsets);
                AssignElementwiseOperandExecTile(srcExecTile, src, tileOffsets);
                FloorComputeImpl<float>(dstTile.Data(), srcExecTile);
            }
        }
    }
}

template <typename Ttemp, typename T0, typename T1>
TILEOP void TruncComputeImpl(T0 dst, T1 src)
{
    if constexpr (std::is_integral_v<typename T1::DType>) {
        pto::TMOV(dst, src);
    } else {
        pto::TCVT(dst, src, pto::RoundMode::CAST_TRUNC);
    }
}

#define OP_TILE_OP_TRUNC TTRUNC
template <typename T0, typename T1>
TILEOP void TTrunc(T0 dst, T1 src)
{
    if constexpr (std::is_integral_v<typename T1::Type>) {
        if ((uint64_t)dst.GetAddr() == (uint64_t)src.GetAddr()) {
            return;
        }
    }

    using SrcExecDtype = typename ElementwiseOperandExecConfig<T0, T1>::OperandDtype;
    if constexpr (TileOp::IsConstContinous<T0, T1>()) {
        auto dstTile = PtoTile<T0, pto::BLayout::RowMajor, true>().Data();
        auto srcTile = PtoTile<T0, pto::BLayout::RowMajor, true, SrcExecDtype>().Data();
        pto::TASSIGN(dstTile, (uint64_t)dst.GetAddr());
        pto::TASSIGN(srcTile, (uint64_t)src.GetAddr());
        TruncComputeImpl<float>(dstTile, srcTile);
        return;
    }

    const auto dstLayout = dst.GetLayout();
    auto shape0 = dstLayout.template GetShapeDim<DIM_1ST, MAX_DIMS>();
    auto shape1 = dstLayout.template GetShapeDim<DIM_2ND, MAX_DIMS>();
    auto shape2 = dstLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>();

    auto dstTile = PtoTile<T0>(dst);
    auto srcExecTile = MakeElementwiseOperandExecTile(dst, src);

    for (LoopVar n0Index = 0; n0Index < shape0; ++n0Index) {
        for (LoopVar n1Index = 0; n1Index < shape1; ++n1Index) {
            for (LoopVar n2Index = 0; n2Index < shape2; ++n2Index) {
                auto tileOffsets = TileOffset(n0Index, n1Index, n2Index);
                dstTile.Assign(dst, tileOffsets);
                AssignElementwiseOperandExecTile(srcExecTile, src, tileOffsets);
                TruncComputeImpl<float>(dstTile.Data(), srcExecTile);
            }
        }
    }
}

#define OP_TILE_OP_ROUND TRound
template <typename Scalar, typename T0, typename T1, typename T2>
TILEOP void TRound(T0 dst, T1 tmp, T2 src, Scalar powDecimals)
{
    if constexpr (std::is_integral_v<typename T2::Type>) {
        if ((uint64_t)dst.GetAddr() == (uint64_t)src.GetAddr() && powDecimals >= 1.0f) {
            return;
        }
    }

    const auto dstLayout = dst.GetLayout();
    auto shape0 = dstLayout.template GetShapeDim<DIM_1ST, MAX_DIMS>();
    auto shape1 = dstLayout.template GetShapeDim<DIM_2ND, MAX_DIMS>();
    auto shape2 = dstLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>();

    auto dstTile = PtoTile<T0>(dst);
    auto tmpTile = PtoTile<T1>(tmp);
    auto srcExecTile = MakeElementwiseOperandExecTile(dst, src);
    for (LoopVar n0Index = 0; n0Index < shape0; ++n0Index) {
        for (LoopVar n1Index = 0; n1Index < shape1; ++n1Index) {
            for (LoopVar n2Index = 0; n2Index < shape2; ++n2Index) {
                auto tileOffsets = TileOffset(n0Index, n1Index, n2Index);
                dstTile.Assign(dst, tileOffsets);
                tmpTile.Assign(tmp, tileOffsets);
                AssignElementwiseOperandExecTile(srcExecTile, src, tileOffsets);

                if constexpr (std::is_integral_v<typename T2::Type>) {
                    if (powDecimals >= 1.0f) {
                        if constexpr (std::is_same_v<typename T2::Type, int64_t>) {
                            pto::TADDS(dstTile.Data(), srcExecTile, static_cast<typename T2::Type>(0));
                        } else {
                            pto::TMOV(dstTile.Data(), srcExecTile);
                        }
                        continue;
                    }
                }

                if constexpr (std::is_same_v<typename T2::Type, float>) {
                    pto::TMULS(srcExecTile, srcExecTile, powDecimals);
                    SyncV();
                    pto::TCVT(srcExecTile, srcExecTile, pto::RoundMode::CAST_RINT);
                    SyncV();
                    pto::TDIVS(dstTile.Data(), srcExecTile, powDecimals);
                } else {
                    pto::TCVT(tmpTile.Data(), srcExecTile, pto::RoundMode::CAST_NONE);
                    SyncV();
                    pto::TMULS(tmpTile.Data(), tmpTile.Data(), powDecimals);
                    SyncV();
                    pto::TCVT(tmpTile.Data(), tmpTile.Data(), pto::RoundMode::CAST_RINT);
                    SyncV();
                    pto::TMULS(tmpTile.Data(), tmpTile.Data(), 1.0f / powDecimals);
                    SyncV();
                    pto::TCVT(dstTile.Data(), tmpTile.Data(), pto::RoundMode::CAST_RINT);
                }
            }
        }
    }
}

#endif // TILEOP_TILE_OPERATOR_VEC_UNARY_ROUNDING_H
