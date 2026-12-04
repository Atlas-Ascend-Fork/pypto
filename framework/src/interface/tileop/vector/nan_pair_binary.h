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
 * \file nan_pair_binary.h
 * \brief NaN-aware pair arg tile operations.
 */
#ifndef TILEOP_VECTOR_NAN_PAIR_BINARY_H
#define TILEOP_VECTOR_NAN_PAIR_BINARY_H

#include "utils/layout.h"
#include "utils/sync.h"
#include "pto_tile.h"
#include "nan_compare.h"
#include "utils/tile_tensor.h"

template <int W, typename D, typename S>
TILEOP void CopyPairArgCompareInput(D& dst, S& src, uint64_t addr)
{
    using E = typename D::DType;
    constexpr int repeat = 256 / sizeof(E);
    constexpr int tailStart = W / repeat * repeat;
    pto::TEXTRACT(dst, src, 0, 0);
    SyncV();
    const auto h = dst.GetValidRow();
    const auto w = dst.GetValidCol();
    if (w > tailStart) {
        using Tail = pto::Tile<pto::TileType::Vec, E, 1, repeat, pto::BLayout::RowMajor, 1, -1>;
        using Padded = pto::Tile<pto::TileType::Vec, E, 1, repeat, pto::BLayout::RowMajor, 1, repeat,
                                 pto::SLayout::NoneBox, 512, pto::PadValue::Zero>;
        const auto tailAddr = addr + ((h - 1) * W + tailStart) * sizeof(E);
        Tail tail(w - tailStart);
        Padded padded;
        pto::TASSIGN(tail, tailAddr);
        pto::TASSIGN(padded, tailAddr);
        pto::TFILLPAD_INPLACE(padded, tail);
        SyncV();
    }
}

template <bool Max, bool Finalize, int H, int W, bool PropagateNan, bool PreferSignedZero, typename V, typename I,
          typename A, typename AI, typename B, typename BI, typename T>
TILEOP void NanPairArgTile(V& value, I& index, A& a, AI& ai, B& b, BI& bi, T& tmp)
{
    constexpr size_t maskBytes = H * ((W + 255) / 256 * 32);
    constexpr size_t rowBytes = W * sizeof(int32_t);
    constexpr size_t indexBytes = H * rowBytes;
    static_assert(!PreferSignedZero || PropagateNan, "Signed-zero preference requires NaN propagation");
    // TCMP reads the merged output inside this operation.
    // Keep a full repeat accessible in scratch for the comparison.
    constexpr bool GuardMerged = PreferSignedZero && rowBytes < 256;
    constexpr size_t mergedGuard = GuardMerged ? 256 - rowBytes : 0;
    constexpr size_t selectorOffset = maskBytes + indexBytes + mergedGuard;
    constexpr size_t compareOffset = selectorOffset + 32;
    // rowPad covers short input rows. A wide partial repeat needs a guarded copy.
    constexpr bool GuardTail = rowBytes > 256 && rowBytes % 256 != 0;
    constexpr size_t compareBytes = GuardTail ? indexBytes + 256 - rowBytes % 256 : 0;
    static_assert(compareOffset + 2 * compareBytes <= TileOp::GetTileSizeBytes<T>(),
                  "NaN pair arg scratch exceeds its planned capacity");
    using Mask = pto::Tile<pto::TileType::Vec, uint8_t, H, ((W + 7) / 8 + 31) / 32 * 32, pto::BLayout::RowMajor, -1,
                           -1>;
    using Tie = pto::Tile<pto::TileType::Vec, int32_t, H, W, pto::BLayout::RowMajor, -1, -1>;
    using CompareValue = pto::Tile<pto::TileType::Vec, typename V::DType, H, W, pto::BLayout::RowMajor, -1, -1>;
    using Selector = pto::Tile<pto::TileType::Vec, uint8_t, 1, 32>;
    const auto h = value.GetValidRow();
    const auto w = value.GetValidCol();
    if (h == 0 || w == 0) {
        return;
    }
    Mask mask(h, (w + 7) / 8);
    Selector selector;
    const auto scratch = tmp.GetAddr();
    pto::TASSIGN(mask, scratch);
    pto::TASSIGN(selector, scratch + selectorOffset);
    CompareValue cmpA(h, w), cmpB(h, w);
    const auto compareAddr = scratch + compareOffset;
    if constexpr (GuardTail) {
        pto::TASSIGN(cmpA, compareAddr);
        pto::TASSIGN(cmpB, compareAddr + compareBytes);
        CopyPairArgCompareInput<W>(cmpA, a, compareAddr);
    }
    if constexpr (PreferSignedZero) {
        // Select the value with native extrema, then locate the same bit pattern.
        // This branch is used only by the FP32 trailing-axis split reduction.
        if constexpr (GuardMerged) {
            CompareValue merged(h, w);
            pto::TASSIGN(merged, scratch + maskBytes);
            if constexpr (Max)
                pto::TMAX(merged, a, b);
            else
                pto::TMIN(merged, a, b);
            SyncV();
            if constexpr (!Finalize) {
                if constexpr (Max) {
                    pto::TMAX(value, a, b);
                } else {
                    pto::TMIN(value, a, b);
                }
                SyncV();
            }
            CompareArgValueBits(mask, a, merged);
        } else {
            if constexpr (Max)
                pto::TMAX(value, a, b);
            else
                pto::TMIN(value, a, b);
            SyncV();
            if constexpr (GuardTail) {
                CopyPairArgCompareInput<W>(cmpB, value, compareAddr + compareBytes);
                CompareArgValueBits(mask, cmpA, cmpB);
            } else {
                CompareArgValueBits(mask, a, value);
            }
        }
    } else if constexpr (GuardTail) {
        CopyPairArgCompareInput<W>(cmpB, b, compareAddr + compareBytes);
        pto::TCMP(mask, cmpA, cmpB, Max ? pto::CmpMode::GE : pto::CmpMode::LE);
    } else {
        pto::TCMP(mask, a, b, Max ? pto::CmpMode::GE : pto::CmpMode::LE);
    }
    SyncV();
    if constexpr (PropagateNan) {
        // A right-hand NaN wins against a number. Select the left candidate
        // when it is NaN as well, including when both candidates are NaN.
        // Both numeric comparisons also pick the left candidate on a tie.
        // The left subtree precedes the right and an empty left implies an empty right.
        static_assert(maskBytes <= indexBytes, "NaN mask must fit in the index scratch");
        Mask leftNan(h, (w + 7) / 8);
        pto::TASSIGN(leftNan, scratch + maskBytes);
        if constexpr (GuardTail)
            pto::TCMP(leftNan, cmpA, cmpA, pto::CmpMode::NE);
        else
            pto::TCMP(leftNan, a, a, pto::CmpMode::NE);
        SyncV();
        pto::TOR(mask, mask, leftNan);
        SyncV();
    }
    pto::TPARTSEL(index, mask, ai, bi, selector);
    SyncV();
    if constexpr (!PreferSignedZero && !(PropagateNan && Finalize)) {
        if constexpr (PropagateNan)
            pto::TPARTSEL(value, mask, a, b, selector);
        else if constexpr (Max)
            pto::TMAX(value, a, b);
        else
            pto::TMIN(value, a, b);
        SyncV();
    }
    if constexpr (PropagateNan) {
        if constexpr (Finalize) {
            // A sentinel in the left input means the entire slice was empty.
            if constexpr (GuardTail) {
                Tie compareIndex(h, w);
                pto::TASSIGN(compareIndex, compareAddr);
                CopyPairArgCompareInput<W>(compareIndex, ai, compareAddr);
                pto::TCMPS(mask, compareIndex, INT32_MAX, pto::CmpMode::EQ);
            } else {
                pto::TCMPS(mask, ai, INT32_MAX, pto::CmpMode::EQ);
            }
            SyncV();
            pto::TNOT(mask, mask);
            SyncV();
            pto::TSELS(index, mask, index, selector, 0);
            SyncV();
        }
    } else {
        Tie tie(h, w);
        pto::TASSIGN(tie, scratch + maskBytes);
        pto::TMIN(tie, ai, bi);
        SyncV();
        if constexpr (GuardTail) {
            pto::TCMP(mask, cmpA, cmpB, pto::CmpMode::EQ);
        } else {
            pto::TCMP(mask, a, b, pto::CmpMode::EQ);
        }
        SyncV();
        pto::TPARTSEL(index, mask, tie, index, selector);
        SyncV();
        if constexpr (Finalize) {
            // Only the final pair converts an all-invalid result to index zero.
            Tie compareIndex(h, w);
            if constexpr (GuardTail) {
                pto::TASSIGN(compareIndex, compareAddr);
                CopyPairArgCompareInput<W>(compareIndex, ai, compareAddr);
                pto::TCMPS(mask, compareIndex, INT32_MAX, pto::CmpMode::EQ);
            } else {
                pto::TCMPS(mask, ai, INT32_MAX, pto::CmpMode::EQ);
            }
            SyncV();
            pto::TNOT(mask, mask);
            SyncV();
            pto::TSELS(tie, mask, ai, selector, 0);
            SyncV();
            if constexpr (GuardTail) {
                CopyPairArgCompareInput<W>(compareIndex, bi, compareAddr);
                pto::TCMPS(mask, compareIndex, INT32_MAX, pto::CmpMode::EQ);
            } else {
                pto::TCMPS(mask, bi, INT32_MAX, pto::CmpMode::EQ);
            }
            SyncV();
            pto::TNOT(mask, mask);
            SyncV();
            pto::TPARTSEL(index, mask, index, tie, selector);
            SyncV();
        }
    }
}

template <bool Max, bool Finalize, int H, int W, bool PropagateNan = false, bool PreferSignedZero = false, typename V,
          typename I, typename A, typename AI, typename B, typename BI, typename T>
TILEOP void TNanPairArg(V value, I index, A a, AI ai, B b, BI bi, T tmp)
{
    constexpr bool preferSignedZero = TileOp::PreferSignedZeroForArgReduce<PreferSignedZero>;
    const auto layout = value.GetLayout();
    PtoTile<V> dstValue(value);
    PtoTile<I> dstIndex(index);
    PtoTile<A> leftValue(a);
    PtoTile<AI> leftIndex(ai);
    PtoTile<B> rightValue(b);
    PtoTile<BI> rightIndex(bi);
    for (LoopVar n1 = 0; n1 < layout.template GetShapeDim<1, 5>(); ++n1) {
        for (LoopVar n2 = 0; n2 < layout.template GetShapeDim<2, 5>(); ++n2) {
            const auto offset = TileOffset(0, n1, n2);
            dstValue.Assign(value, offset);
            dstIndex.Assign(index, offset);
            leftValue.Assign(a, offset);
            leftIndex.Assign(ai, offset);
            rightValue.Assign(b, offset);
            rightIndex.Assign(bi, offset);
            NanPairArgTile<Max, Finalize, H, W, PropagateNan, preferSignedZero>(
                dstValue.Data(), dstIndex.Data(), leftValue.Data(), leftIndex.Data(), rightValue.Data(),
                rightIndex.Data(), tmp);
        }
    }
}
#endif // TILEOP_VECTOR_NAN_PAIR_BINARY_H
