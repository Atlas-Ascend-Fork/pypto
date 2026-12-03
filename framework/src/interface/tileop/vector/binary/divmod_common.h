/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TILEOP_TILE_OPERATOR_VEC_BINARY_DIVMOD_COMMON_H
#define TILEOP_TILE_OPERATOR_VEC_BINARY_DIVMOD_COMMON_H

#include "utils/sync.h"
#include "basic.h"
#include <limits>

constexpr int16_t INT16_MAX_DIVMOD_ZERO_DIVISOR_RESULT = 0x7FFF;
constexpr int16_t INT16_MIN_DIVMOD_ZERO_DIVISOR_RESULT = static_cast<int16_t>(0x8000U);
constexpr int32_t INT32_MAX_DIVMOD_ZERO_DIVISOR_RESULT = 0x7FFFFFFF;
constexpr int32_t INT32_MIN_DIVMOD_ZERO_DIVISOR_RESULT = static_cast<int32_t>(0x80000000U);
constexpr int64_t INT64_MAX_DIVMOD_ZERO_DIVISOR_RESULT = 0x7FFFFFFFFFFFFFFF;
constexpr int64_t INT64_MIN_DIVMOD_ZERO_DIVISOR_RESULT = static_cast<int64_t>(0x8000000000000000ULL);
constexpr int16_t UINT8_DIVMOD_ZERO_DIVISOR_RESULT = 0xFF;
constexpr int16_t UINT16_DIVMOD_ZERO_DIVISOR_RESULT = static_cast<int16_t>(0xFFFFU);
constexpr float UINT16_DIVMOD_NORMALIZE_OFFSET = 65536.0f;
constexpr size_t DIVMOD_MASK_WIDTH_SCALE_32BIT = 4;
constexpr size_t DIVMOD_SCRATCH_TAIL_BYTES = 32;

template <typename T>
TILEOP constexpr size_t DivModTmpPlaneCount()
{
#ifdef __DAV_V220
    if constexpr (std::is_same_v<T, int16_t>) {
        return TileOp::NUM_VALUE_3;
    } else if constexpr (std::is_same_v<T, int32_t>) {
        return TileOp::NUM_VALUE_6;
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        return TileOp::NUM_VALUE_6;
    } else {
        return TileOp::NUM_VALUE_5;
    }
#else
    if constexpr (std::is_same_v<T, uint16_t> || std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t>) {
        return TileOp::NUM_VALUE_2;
    } else if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
        return TileOp::NUM_VALUE_5;
    } else if constexpr (std::is_same_v<T, int16_t>) {
        return TileOp::NUM_VALUE_3;
    } else {
        return TileOp::NUM_VALUE_4;
    }
#endif
}

// Physical mask tile width (uint8 columns). PTO requires RowMajor mask tiles to be 32-byte
// aligned, and the ValidCol (= tileW, one byte per column) must not exceed Cols. Masks are
// bit-packed (1 bit/element), so AlignUp(tileW, 32) is both valid and enough bits, and it
// still fits the existing tmp planes (plane bytes >= 4 * AlignUp(tileW, 8)).
template <auto TileW>
TILEOP constexpr size_t DivModMaskCols()
{
    constexpr size_t kMaskAlign = 32;
    constexpr size_t raw = static_cast<size_t>(TileW);
    return ((raw + kMaskAlign - 1) / kMaskAlign) * kMaskAlign;
}

template <auto pos, auto neg, typename T0, typename T1, typename T2, typename T3, typename T4, typename T5, typename T6,
          typename T7>
TILEOP void DivModNonV220Int(T0 dst, T1 src0, T2 src1, T3 tmp0, T4 tmp1, T5 tmp2, T6 tmp3, T7 tmp4)
{
    pto::TCMPS(tmp3, src0, 0, pto::CmpMode::LT);
    pto::TSELS(tmp2, tmp3, src0, tmp2, pos);
    pto::TCMPS(tmp3, src0, 0, pto::CmpMode::GE);
    pto::TSELS(tmp2, tmp3, tmp2, tmp2, neg);
    pto::TCMPS(tmp3, src1, 0, pto::CmpMode::NE);
    pto::TPARTSEL(tmp0, tmp3, src0, tmp2, tmp2);
    pto::TSELS(tmp1, tmp3, src1, tmp2, 1);

    pto::TCMPS(tmp3, tmp0, 0, pto::CmpMode::LT);
    pto::TCMPS(tmp4, tmp1, 0, pto::CmpMode::LT);
    pto::TXOR(tmp3, tmp3, tmp4, tmp4);

    pto::TDIV<pto::DivAlgorithm::HIGH_PRECISION>(dst, tmp0, tmp1);

    // A5 TREM does not use the tmp argument.
    pto::TREM(tmp0, tmp0, tmp1, tmp0);

    pto::TCMPS(tmp4, tmp0, 0, pto::CmpMode::NE);
    pto::TAND(tmp3, tmp3, tmp4);
    pto::TADDS(tmp0, dst, -1);
    pto::TPARTSEL(dst, tmp3, tmp0, dst, tmp2);
}

template <typename TmpTensor>
TILEOP uint64_t DivModTmpAddr(TmpTensor tmp, size_t byteOffset, size_t tileShapeSize, size_t tileIndex,
                              size_t elementSize)
{
    return (uint64_t)((__ubuf__ uint8_t*)tmp.GetAddr() + tileIndex * tileShapeSize * elementSize + byteOffset);
}

#endif // TILEOP_TILE_OPERATOR_VEC_BINARY_DIVMOD_COMMON_H
