/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TILEOP_TILE_OPERATOR_INDEX_PUT_H
#define TILEOP_TILE_OPERATOR_INDEX_PUT_H

#include "../pto_tile.h"
#include "utils/layout.h"
#include "utils/tile_tensor.h"

template <size_t current, size_t target = DIM_4TH>
__aicore__ inline size_t IndexPutGetStride(size_t arr[])
{
    size_t result = 1;
    for (size_t i = current; i < target; ++i) {
        result *= arr[i];
    }
    return result;
}

template <size_t dstShapeSize, size_t indicesSize, typename IndicesPtr>
__aicore__ inline uint64_t GetIndexPutDstOffset(size_t dstShapes[], IndicesPtr indicesPtrs[], size_t i)
{
    constexpr size_t FIRST_INDEX_STRIDE_BASE = MAX_DIMS - 1;
    uint64_t dstOffset = 0;
    if constexpr (indicesSize >= 1) {
        dstOffset += indicesPtrs[0][i] * IndexPutGetStride<FIRST_INDEX_STRIDE_BASE - dstShapeSize>(dstShapes);
    }
    if constexpr (indicesSize >= 2) {
        dstOffset += indicesPtrs[1][i] * IndexPutGetStride<FIRST_INDEX_STRIDE_BASE + 1 - dstShapeSize>(dstShapes);
    }
    if constexpr (indicesSize >= 3) {
        dstOffset += indicesPtrs[DIM_3RD][i] *
                     IndexPutGetStride<FIRST_INDEX_STRIDE_BASE + DIM_3RD - dstShapeSize>(dstShapes);
    }
    if constexpr (indicesSize >= 4) {
        dstOffset += indicesPtrs[DIM_4TH][i] *
                     IndexPutGetStride<FIRST_INDEX_STRIDE_BASE + DIM_4TH - dstShapeSize>(dstShapes);
    }
    return dstOffset;
}

template <pto::AtomicType atomicType, size_t dstShapeSize, size_t valuesSize, typename VAL, typename DstType,
          typename IndicesPtr>
__aicore__ inline void DoIndexPut(size_t indicesLength, size_t dstShapes[], size_t valuesStride, size_t valuesShapes[],
                                  uint64_t valuesAddr, DstType* dstAddr, IndicesPtr indicesPtrs[])
{
    using ValuesDtype = std::conditional_t<std::is_same_v<typename VAL::Type, bool>, uint8_t, typename VAL::Type>;
    constexpr auto tileW = Std::tuple_element<valuesSize - 1, typename VAL::TileShape>::type::value;
    using ValuesTileDefine = pto::Tile<pto::TileType::Vec, ValuesDtype, 1, tileW, pto::BLayout::RowMajor, -1, -1>;
    using DstData = pto::GlobalTensor<DstType, pto::Shape<-1, -1, -1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>>;
    size_t copyShapes[] = {1, 1, valuesShapes[DIM_3RD]};
    size_t copyStrides[] = {0, dstShapes[DIM_3RD]};
    if constexpr (valuesSize == 1) {
        copyShapes[DIM_3RD] = 1;
    } else if constexpr (valuesSize == 3) {
        copyShapes[1] = valuesShapes[1];
    } else if constexpr (valuesSize == 4) {
        copyShapes[0] = valuesShapes[0];
        copyShapes[1] = valuesShapes[1];
        copyStrides[DIM_1ST] = dstShapes[DIM_2ND] * dstShapes[DIM_3RD];
    }
    auto dstDataShape = pto::Shape(1, 1, copyShapes[DIM_1ST], copyShapes[DIM_2ND], copyShapes[DIM_3RD]);
    auto dstDataStride = pto::Stride(0, 0, copyStrides[0], copyStrides[1], 0);
    auto valuesPtr = (__ubuf__ ValuesDtype*)valuesAddr;
    ValuesDtype valuesOrigin;
    if constexpr (valuesSize == 1) {
        valuesOrigin = *valuesPtr;
    }
    for (LoopVar i = 0; i < indicesLength; ++i) {
        uint64_t dstOffset = GetIndexPutDstOffset<dstShapeSize, dstShapeSize - valuesSize + 1>(dstShapes, indicesPtrs,
                                                                                               i);
        if constexpr (valuesSize == 1) {
            valuesPtr[0] = valuesPtr[i];
        }
        ValuesTileDefine valuesData(copyShapes[DIM_2ND], copyShapes[DIM_3RD]);
        DstData dstData(dstAddr + dstOffset, dstDataShape, dstDataStride);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        pto::TASSIGN(valuesData, (uint64_t)valuesPtr);
        pto::TSTORE<ValuesTileDefine, DstData, atomicType>(dstData, valuesData);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        valuesPtr += valuesStride;
    }
    if constexpr (valuesSize == 1) {
        valuesPtr[0] = valuesOrigin;
    }
}

#define OP_TILE_OP_INDEXPUT TIndexPut
template <bool accumulate, size_t indicesSize, typename DST, typename C, typename VAL, typename TMP, typename IDX>
__aicore__ inline void TIndexPut(DST dst, C coordinate, VAL values, TMP tmp, IDX indices0, IDX indices1, IDX indices2,
                                 IDX indices3)
{
    constexpr auto atomicType = accumulate ? pto::AtomicType::AtomicAdd : pto::AtomicType::AtomicNone;
    constexpr auto dstShapeSize = Std::tuple_size<typename DST::Shape>::value;
    constexpr auto valuesSize = Std::tuple_size<typename VAL::Shape>::value;
    constexpr size_t maxIndicesSize = 4;
    static_assert(dstShapeSize >= indicesSize && dstShapeSize <= maxIndicesSize &&
                  dstShapeSize == valuesSize + indicesSize - 1);
    using IndicesDtype = typename IDX::Type;
    using IndicesPtr = __ubuf__ IndicesDtype*;
    IndicesPtr indicesPtrs[] = {(IndicesPtr)indices0.GetAddr(), (IndicesPtr)indices1.GetAddr(),
                                (IndicesPtr)indices2.GetAddr(), (IndicesPtr)indices3.GetAddr()};
    const auto indicesLayout = indices0.GetLayout();
    const auto dstLayout = dst.GetLayout();
    const auto valuesLayout = values.GetLayout();
    auto indicesLength = indicesLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>();
    size_t dstShapes[] = {static_cast<size_t>(dstLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>()),
                          static_cast<size_t>(dstLayout.template GetShapeDim<DIM_4TH, MAX_DIMS>()),
                          static_cast<size_t>(dstLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>())};
    size_t valuesShapes[] = {static_cast<size_t>(valuesLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>()),
                             static_cast<size_t>(valuesLayout.template GetShapeDim<DIM_4TH, MAX_DIMS>()),
                             static_cast<size_t>(valuesLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>())};
    size_t valuesStride = static_cast<size_t>(valuesLayout.template GetStrideDim<MAX_DIMS - valuesSize, MAX_DIMS>());
    if constexpr (valuesSize == 1) {
        valuesStride = 0;
    }
    size_t gmOffset = static_cast<size_t>(dstLayout.template GetGmOffset<C, MAX_DIMS>(coordinate));
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
    if constexpr (dstShapeSize == indicesSize &&
                  (std::is_same_v<typename VAL::Type, float> || std::is_same_v<typename VAL::Type, half> ||
                   std::is_same_v<typename VAL::Type, bfloat16_t>) &&
                  (std::is_same_v<IndicesDtype, int32_t> || std::is_same_v<IndicesDtype, uint32_t>)) {
        using ValuesDtype = typename VAL::Type;
        constexpr auto tileW = Std::tuple_element<valuesSize - 1, typename VAL::TileShape>::type::value;
        using ValuesTile = pto::Tile<pto::TileType::Vec, ValuesDtype, 1, tileW, pto::BLayout::RowMajor, -1, -1>;
        using OffsetTile = pto::Tile<pto::TileType::Vec, IndicesDtype, 1, tileW, pto::BLayout::RowMajor, -1, -1>;
        using TableShape = pto::Shape<-1, -1, -1, -1, -1>;
        using TableStride = pto::Stride<-1, -1, -1, -1, -1>;
        using TableGlobal = pto::GlobalTensor<ValuesDtype, TableShape, TableStride>;
        constexpr auto atomicOp = accumulate ? pto::ScatterAtomicOp::Add : pto::ScatterAtomicOp::None;
        constexpr auto conflictOp = accumulate ? pto::ScatterConflict::Default : pto::ScatterConflict::Last;

        const auto dstShape0 = dstLayout.template GetShapeDim<DIM_1ST, MAX_DIMS>();
        const auto dstShape1 = dstLayout.template GetShapeDim<DIM_2ND, MAX_DIMS>();
        const auto dstShape2 = dstLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>();
        const auto dstShape3 = dstLayout.template GetShapeDim<DIM_4TH, MAX_DIMS>();
        const auto dstShape4 = dstLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>();
        TableShape tableShape(dstShape0, dstShape1, dstShape2, dstShape3, dstShape4);
        TableStride tableStride(
            dstLayout.template GetStrideDim<DIM_1ST, MAX_DIMS>(), dstLayout.template GetStrideDim<DIM_2ND, MAX_DIMS>(),
            dstLayout.template GetStrideDim<DIM_3RD, MAX_DIMS>(), dstLayout.template GetStrideDim<DIM_4TH, MAX_DIMS>(),
            dstLayout.template GetStrideDim<DIM_5TH, MAX_DIMS>());
        TableGlobal tableGM((__gm__ ValuesDtype*)dst.GetAddr() + gmOffset, tableShape, tableStride);
        ValuesTile valuesTile(1U, static_cast<unsigned>(indicesLength));
        OffsetTile offsetTile(1U, static_cast<unsigned>(indicesLength));
        OffsetTile indicesTile0(1U, static_cast<unsigned>(indicesLength));
        OffsetTile indicesTile1(1U, static_cast<unsigned>(indicesLength));
        OffsetTile indicesTile2(1U, static_cast<unsigned>(indicesLength));
        OffsetTile indicesTile3(1U, static_cast<unsigned>(indicesLength));
        pipe_barrier(PIPE_ALL);
        pto::TASSIGN(valuesTile, static_cast<uint64_t>(values.GetAddr()));
        pto::TASSIGN(offsetTile, static_cast<uint64_t>(tmp.GetAddr()));
        pto::TASSIGN(indicesTile0, (uint64_t)(indicesPtrs[0]));
        pto::TASSIGN(indicesTile1, (uint64_t)(indicesPtrs[1]));
        pto::TASSIGN(indicesTile2, (uint64_t)(indicesPtrs[DIM_3RD]));
        pto::TASSIGN(indicesTile3, (uint64_t)(indicesPtrs[DIM_4TH]));
        pto::TMULS(offsetTile, indicesTile0, static_cast<IndicesDtype>(1));
        constexpr size_t FIRST_INDEX_SHAPE_BASE = MAX_DIMS - 1;
        if constexpr (indicesSize >= 2) {
            pto::TMULS(offsetTile, offsetTile,
                       static_cast<IndicesDtype>(dstShapes[FIRST_INDEX_SHAPE_BASE - dstShapeSize]));
            pto::TADD(offsetTile, offsetTile, indicesTile1);
        }
        if constexpr (indicesSize >= 3) {
            pto::TMULS(offsetTile, offsetTile,
                       static_cast<IndicesDtype>(dstShapes[FIRST_INDEX_SHAPE_BASE + 1 - dstShapeSize]));
            pto::TADD(offsetTile, offsetTile, indicesTile2);
        }
        if constexpr (indicesSize >= 4) {
            pto::TMULS(offsetTile, offsetTile,
                       static_cast<IndicesDtype>(dstShapes[FIRST_INDEX_SHAPE_BASE + DIM_3RD - dstShapeSize]));
            pto::TADD(offsetTile, offsetTile, indicesTile3);
        }
        pto::MSCATTER<pto::Coalesce::Elem, atomicOp, pto::ScatterOOB::Skip, conflictOp>(tableGM, valuesTile,
                                                                                        offsetTile);
        pipe_barrier(PIPE_ALL);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        return;
    }
#endif
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    DoIndexPut<atomicType, dstShapeSize, valuesSize, VAL>(indicesLength, dstShapes, valuesStride, valuesShapes,
                                                          values.GetAddr(), dst.GetAddr() + gmOffset, indicesPtrs);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
}

template <bool accumulate, size_t indicesSize, typename DST, typename C, typename VAL, typename IDX>
__aicore__ inline void TIndexPut(DST dst, C coordinate, VAL values, IDX indices0, IDX indices1, IDX indices2,
                                 IDX indices3)
{
    constexpr auto atomicType = accumulate ? pto::AtomicType::AtomicAdd : pto::AtomicType::AtomicNone;
    constexpr auto dstShapeSize = Std::tuple_size<typename DST::Shape>::value;
    constexpr auto valuesSize = Std::tuple_size<typename VAL::Shape>::value;
    constexpr size_t maxIndicesSize = 4;
    static_assert(dstShapeSize >= indicesSize && dstShapeSize <= maxIndicesSize &&
                  dstShapeSize == valuesSize + indicesSize - 1);
    using IndicesDtype = typename IDX::Type;
    using IndicesPtr = __ubuf__ IndicesDtype*;
    IndicesPtr indicesPtrs[] = {(IndicesPtr)indices0.GetAddr(), (IndicesPtr)indices1.GetAddr(),
                                (IndicesPtr)indices2.GetAddr(), (IndicesPtr)indices3.GetAddr()};
    const auto indicesLayout = indices0.GetLayout();
    const auto dstLayout = dst.GetLayout();
    const auto valuesLayout = values.GetLayout();
    auto indicesLength = indicesLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>();
    size_t dstShapes[] = {static_cast<size_t>(dstLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>()),
                          static_cast<size_t>(dstLayout.template GetShapeDim<DIM_4TH, MAX_DIMS>()),
                          static_cast<size_t>(dstLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>())};
    size_t valuesShapes[] = {static_cast<size_t>(valuesLayout.template GetShapeDim<DIM_3RD, MAX_DIMS>()),
                             static_cast<size_t>(valuesLayout.template GetShapeDim<DIM_4TH, MAX_DIMS>()),
                             static_cast<size_t>(valuesLayout.template GetShapeDim<DIM_5TH, MAX_DIMS>())};
    size_t valuesStride = static_cast<size_t>(valuesLayout.template GetStrideDim<MAX_DIMS - valuesSize, MAX_DIMS>());
    if constexpr (valuesSize == 1) {
        valuesStride = 0;
    }
    size_t gmOffset = static_cast<size_t>(dstLayout.template GetGmOffset<C, MAX_DIMS>(coordinate));
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    DoIndexPut<atomicType, dstShapeSize, valuesSize, VAL>(indicesLength, dstShapes, valuesStride, valuesShapes,
                                                          values.GetAddr(), dst.GetAddr() + gmOffset, indicesPtrs);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
}

#endif // TILEOP_TILE_OPERATOR_INDEX_PUT_H
