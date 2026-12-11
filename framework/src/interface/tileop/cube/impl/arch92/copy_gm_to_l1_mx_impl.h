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
 * \file copy_gm_to_l1_mx_impl.h
 * \brief MX Matmul Scale Data DDR->L1 Load Internal Implementation (Ascend 9201 / arch92, HIF4)
 */

#ifndef TILEOP_TILE_OPERATOR_ARCH92_COPY_GM_TO_L1_MX_IMPL__H
#define TILEOP_TILE_OPERATOR_ARCH92_COPY_GM_TO_L1_MX_IMPL__H

#include "../cube_utils.h"

template <CopyInMode mode, typename Coord, typename TileData, typename GlobalData>
INLINE void Hif4LoadAMXImpl(TileData& dst, GlobalData& src, const Coord& coord)
{
    constexpr uint64_t shapeSize = Std::tuple_size<typename TileData::Shape>::value;
    int64_t offset0 = TileOp::GetTupleElement<Coord, DIM_1ST, SHAPE_DIM3, 0>(coord);
    int64_t offset1 = TileOp::GetTupleElement<Coord, DIM_2ND, SHAPE_DIM3, 0>(coord);
    int64_t dstShape0 = GetTailShape<SHAPE_DIM2>(dst);
    int64_t dstShape1 = GetTailShape<1>(dst);
    int64_t srcShape0 = GetTailShape<SHAPE_DIM2>(src);
    int64_t srcShape1 = GetTailShape<1>(src);
    int64_t batchOffset = GetBatchDimsOffsetMX(src, coord);
    constexpr auto staticL1H = Std::tuple_element<shapeSize - SHAPE_DIM3, typename TileData::TileShape>::type::value;
    constexpr auto staticL1W = Std::tuple_element<shapeSize - SHAPE_DIM2, typename TileData::TileShape>::type::value *
                               HIF4_SCALE_BYTES_PER_GROUP;
    static_assert(mode == CopyInMode::ND2NZ, "HIF4 ScaleA GM->L1 data movement only supports ND2NZ mode.");
    using shapeDim2 = pto::Shape<1, 1, 1, -1, -1>;
    using strideDim3 = pto::Stride<-1, -1, -1, -1, 1>;
    using tileData = pto::Tile<pto::TileType::Mat, uint8_t, staticL1H, staticL1W, pto::BLayout::RowMajor, -1, -1,
                               pto::SLayout::RowMajor, pto::TileConfig::alignedSize>;
    if constexpr (mode == CopyInMode::ND2NZ) {
        int64_t gmWordOffset = batchOffset + offset1 + offset0 * srcShape1;
        using globalData = pto::GlobalTensor<pto::hif4_scale, shapeDim2, strideDim3, pto::Layout::HIF4_SCALE_ND>;
        globalData src0Global(
            reinterpret_cast<__gm__ pto::hif4_scale*>(src.GetAddr()) + gmWordOffset, shapeDim2(dstShape0, dstShape1),
            strideDim3(srcShape0 * srcShape1, srcShape0 * srcShape1, srcShape0 * srcShape1, srcShape1));
        tileData dstL1(dstShape0, dstShape1 * HIF4_SCALE_BYTES_PER_GROUP);
        pto::TASSIGN(dstL1, static_cast<uint64_t>(dst.GetAddr()));
        pto::TLOAD(dstL1, src0Global);
    }
}

template <CopyInMode mode, typename Coord, typename TileData, typename GlobalData>
INLINE void Hif4LoadBMXImpl(TileData& dst, GlobalData& src, const Coord& coord)
{
    constexpr uint64_t shapeSize = Std::tuple_size<typename TileData::Shape>::value;
    int64_t offset0 = TileOp::GetTupleElement<Coord, DIM_1ST, SHAPE_DIM3, 0>(coord);
    int64_t offset1 = TileOp::GetTupleElement<Coord, DIM_2ND, SHAPE_DIM3, 0>(coord);
    int64_t dstShape0 = GetTailShape<SHAPE_DIM2>(dst);
    int64_t dstShape1 = GetTailShape<1>(dst);
    int64_t srcShape0 = GetTailShape<SHAPE_DIM2>(src);
    int64_t srcShape1 = GetTailShape<1>(src);
    int64_t batchOffset = GetBatchDimsOffsetMX(src, coord);
    constexpr auto staticL1H = Std::tuple_element<shapeSize - SHAPE_DIM3, typename TileData::TileShape>::type::value *
                               HIF4_SCALE_BYTES_PER_GROUP;
    constexpr auto staticL1W = Std::tuple_element<shapeSize - SHAPE_DIM2, typename TileData::TileShape>::type::value;
    static_assert(mode == CopyInMode::DN2NZ, "HIF4 ScaleB GM->L1 data movement only supports DN2NZ mode.");
    using shapeDim2 = pto::Shape<1, 1, 1, -1, -1>;
    using strideDim3 = pto::Stride<-1, -1, -1, 1, -1>;
    using tileData = pto::Tile<pto::TileType::Mat, uint8_t, staticL1H, staticL1W, pto::BLayout::ColMajor, -1, -1,
                               pto::SLayout::ColMajor, pto::TileConfig::alignedSize>;
    if constexpr (mode == CopyInMode::DN2NZ) {
        int64_t gmWordOffset = batchOffset + offset1 + offset0 * srcShape1;
        using globalData = pto::GlobalTensor<pto::hif4_scale, shapeDim2, strideDim3, pto::Layout::HIF4_SCALE_DN>;
        globalData src0Global(
            reinterpret_cast<__gm__ pto::hif4_scale*>(src.GetAddr()) + gmWordOffset, shapeDim2(dstShape0, dstShape1),
            strideDim3(srcShape0 * srcShape1, srcShape0 * srcShape1, srcShape0 * srcShape1, srcShape1));
        tileData dstL1(dstShape0 * HIF4_SCALE_BYTES_PER_GROUP, dstShape1);
        pto::TASSIGN(dstL1, static_cast<uint64_t>(dst.GetAddr()));
        pto::TLOAD(dstL1, src0Global);
    }
}

#endif // TILEOP_TILE_OPERATOR_ARCH92_COPY_GM_TO_L1_MX_IMPL__H
