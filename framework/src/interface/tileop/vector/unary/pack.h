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
 * \file pack.h
 * \brief Unary pack and unpack tile operations.
 */

#ifndef TILEOP_TILE_OPERATOR_VEC_UNARY_PACK_H
#define TILEOP_TILE_OPERATOR_VEC_UNARY_PACK_H

#include "utils/sync.h"
#include "../pto_tile.h"
#include "utils/layout.h"
#include "utils/tile_tensor.h"

#include <cmath>
#include <limits>

template <typename LastUse = LastUse2Dim<0, 0>, typename T0, typename T1>
TILEOP void PackCompute(T0 dst, T1 src)
{
    auto shape = dst.GetLayout().template GetShapeDim<DIM_5TH, MAX_DIMS>();
    constexpr auto tileW = TileOp::GetTensorTileShapeDim<T0, DIM_5TH, MAX_DIMS>();
    if constexpr (std::is_same_v<typename T0::Type, int64_t> || std::is_same_v<typename T0::Type, uint64_t>) {
        constexpr auto INT64_TO_INT32_RATIO = sizeof(int64_t) / sizeof(int32_t);
        using TileDef = pto::Tile<pto::TileType::Vec, int32_t, 1, tileW * INT64_TO_INT32_RATIO, pto::BLayout::RowMajor,
                                  -1, -1>;
        TileDef dstTile(1, shape * INT64_TO_INT32_RATIO);
        TileDef srcTile(1, shape * INT64_TO_INT32_RATIO);
        pto::TASSIGN(dstTile, dst.GetAddr());
        pto::TASSIGN(srcTile, src.GetAddr());
        pto::TMOV(dstTile, srcTile);
    } else {
        using TileDef = pto::Tile<pto::TileType::Vec, typename T0::Type, 1, tileW, pto::BLayout::RowMajor, -1, -1>;
        TileDef dstTile(1, shape);
        TileDef srcTile(1, shape);
        pto::TASSIGN(dstTile, dst.GetAddr());
        pto::TASSIGN(srcTile, src.GetAddr());
        pto::TMOV(dstTile, srcTile);
    }
}

#define OP_TILE_OP_PACK TPack
template <typename LastUse = LastUse2Dim<0, 0>, typename T0, typename T1>
TILEOP void TPack(T0 dst, T1 src)
{
    PackCompute(dst, src);
}

#define OP_TILE_OP_UNPACK TUnPack
template <typename LastUse = LastUse2Dim<0, 0>, typename T0, typename T1>
TILEOP void TUnPack(T0 dst, T1 src)
{
    PackCompute(dst, src);
}

#endif // TILEOP_TILE_OPERATOR_VEC_UNARY_PACK_H
