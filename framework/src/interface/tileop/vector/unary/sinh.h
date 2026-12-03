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
 * \file sinh.h
 * \brief Vector hyperbolic sine tile operation.
 */

#ifndef TILEOP_TILE_OPERATOR_VEC_UNARY_SINH_H
#define TILEOP_TILE_OPERATOR_VEC_UNARY_SINH_H

#include "basic.h"

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)

template <typename T>
TILEOP auto SinhBitsView(T& tile)
{
    pto::Tile<pto::TileType::Vec, int32_t, T::Rows, T::Cols, pto::BLayout::RowMajor, -1, -1> bits(tile.GetValidRow(),
                                                                                                  tile.GetValidCol());
    pto::TASSIGN(bits, reinterpret_cast<uint64_t>(tile.data()));
    return bits;
}

template <typename Tile>
TILEOP void SinhComputeLarge(Tile& dst, Tile& remainder, Tile& remainderError, Tile& scale, Tile& square,
                             Tile& polynomial, Tile& coefficient)
{
    constexpr int32_t exponentBiasMinusTwo = 125;
    constexpr int32_t mantissaBits = 23;
    constexpr float expTail[] = {0x1.a01a02p-13f, 0x1.6c16c2p-10f, 0x1.111112p-7f, 0x1.555556p-5f, 0x1.555556p-3f};

    // Keep the ops-math rounding order for r = x - round(x * log2(e)) * ln(2).
    auto exponent = SinhBitsView(scale);
    pto::TMULS(square, remainder, 0x1.715476p+0f);
    pto::TCVT(exponent, square, pto::RoundMode::CAST_RINT, pto::SaturationMode::OFF);
    pto::TCVT(square, exponent, pto::RoundMode::CAST_RINT);
    pto::TEXPANDS(coefficient, -0x1.62e430p-1f);
    pto::TMULA(remainder, square, coefficient);
    pto::TMOV(remainderError, remainder);
    pto::TEXPANDS(coefficient, 0x1.05c610p-29f);
    pto::TMULA(remainder, square, coefficient);
    pto::TSUB(remainderError, remainderError, remainder);
    pto::TMULA(remainderError, square, coefficient);
    pto::TADDS(exponent, exponent, exponentBiasMinusTwo);
    pto::TSHLS(exponent, exponent, mantissaBits);

    // Keep the polynomial and its correction separate until the final fused additions.
    pto::TMUL(square, remainder, remainder);
    pto::TEXPANDS(polynomial, 0x1.a01a02p-16f);
    for (const float term : expTail) {
        pto::TEXPANDS(coefficient, term);
        pto::TMADD(polynomial, remainder, coefficient);
    }
    pto::TADDS(dst, remainder, 1.0f);
    pto::TADDS(coefficient, dst, -1.0f);
    pto::TSUB(coefficient, remainder, coefficient);
    pto::TMUL(polynomial, polynomial, remainder);
    pto::TMULA(coefficient, polynomial, square);
    pto::TMULS(square, square, 0.5f);
    pto::TADD(polynomial, square, coefficient);
    pto::TSUB(square, square, polynomial);
    pto::TADD(coefficient, square, coefficient);
    pto::TADD(square, dst, polynomial);
    pto::TSUB(dst, dst, square);
    pto::TADD(dst, dst, polynomial);
    // Reuse the dead polynomial tile for the rounding error of r^2.
    pto::TMUL(polynomial, remainder, remainder);
    pto::TNEG(polynomial, polynomial);
    pto::TMULA(polynomial, remainder, remainder);
    pto::TEXPANDS(remainder, 0.5f);
    pto::TMULA(coefficient, remainder, polynomial);
    pto::TMULA(coefficient, square, remainderError);
    pto::TADD(coefficient, dst, coefficient);

    // Scale by 2^(k-2), then compute sinh(x) from the two parts of exp(x)/4.
    pto::TMUL(dst, square, scale);
    pto::TMUL(coefficient, coefficient, scale);
    pto::TADD(square, dst, coefficient);
    pto::TEXPANDS(polynomial, 0.125f);
    pto::TDIV(polynomial, polynomial, square);
    pto::TNEG(polynomial, polynomial);
    pto::TEXPANDS(remainder, 2.0f);
    pto::TMULA(polynomial, remainder, coefficient);
    pto::TMULA(polynomial, remainder, dst);
    pto::TMOV(dst, polynomial);
}

template <typename Tile>
TILEOP void SinhComputeSmall(Tile& result, Tile& magnitude, Tile& square, Tile& polynomial, Tile& coefficient)
{
    constexpr float coeffs[] = {0x1.9ffe92p-13f, 0x1.111134p-7f, 0x1.555556p-3f};
    pto::TMUL(square, magnitude, magnitude);
    pto::TEXPANDS(polynomial, 0x1.7a15b4p-19f);
    for (const float term : coeffs) {
        pto::TEXPANDS(coefficient, term);
        pto::TMADD(polynomial, square, coefficient);
    }
    pto::TMUL(polynomial, polynomial, square);
    pto::TMOV(result, magnitude);
    pto::TMULA(result, polynomial, magnitude);
}

template <typename Tile, typename Src>
TILEOP void TSinhTileCompute(Tile& dst, Src& src, uint64_t workspace)
{
    constexpr int32_t tinyBits = 0x39800000; // 2^-12
    constexpr int32_t oneBits = 0x3f800000;
    constexpr int32_t overflowGuardBits = 0x42b30000; // 89.5
    constexpr int32_t specialBias = 0x00800000;
    constexpr float inf = std::numeric_limits<float>::infinity();

    const auto rows = dst.GetValidRow();
    const auto cols = dst.GetValidCol();
    const auto slotBytes = uint64_t(Tile::Rows) * Tile::RowStride * sizeof(float);
    Tile remainder(rows, cols), remainderError(rows, cols), scale(rows, cols);
    Tile square(rows, cols), polynomial(rows, cols), coefficient(rows, cols);
    pto::TASSIGN(remainder, workspace);
    pto::TASSIGN(remainderError, workspace + slotBytes);
    pto::TASSIGN(scale, workspace + 2 * slotBytes);
    pto::TASSIGN(square, workspace + 3 * slotBytes);
    pto::TASSIGN(polynomial, workspace + 4 * slotBytes);
    pto::TASSIGN(coefficient, workspace + 5 * slotBytes);

    using MaskTile = pto::Tile<pto::TileType::Vec, uint8_t, Tile::Rows, Tile::RowStride * sizeof(float),
                               pto::BLayout::RowMajor, -1, -1>;
    MaskTile mask(rows, cols);
    pto::TASSIGN(mask, workspace + 2 * slotBytes);
    auto inputBits = SinhBitsView(src);
    auto magnitudeBits = SinhBitsView(remainder);
    auto resultBits = SinhBitsView(dst);
    auto signBits = SinhBitsView(square);
    pto::TANDS(magnitudeBits, inputBits, INT32_MAX);
    // Constrain lanes that will be replaced before converting the exponent to an integer.
    pto::TMAXS(remainder, remainder, 1.0f);
    pto::TMINS(remainder, remainder, 89.5f);
    SinhComputeLarge(dst, remainder, remainderError, scale, square, polynomial, coefficient);

    pto::TANDS(magnitudeBits, inputBits, INT32_MAX);
    pto::TMINS(remainder, remainder, 1.0f);
    SinhComputeSmall(remainderError, remainder, square, polynomial, coefficient);

    pto::TANDS(magnitudeBits, inputBits, INT32_MAX);
    pto::TCMPS(mask, magnitudeBits, oneBits, pto::CmpMode::LT);
    pto::TSEL(dst, mask, remainderError, dst, coefficient);
    pto::TCMPS(mask, magnitudeBits, overflowGuardBits, pto::CmpMode::LT);
    pto::TSELS(dst, mask, dst, coefficient, inf);
    pto::TANDS(signBits, inputBits, INT32_MIN);
    pto::TOR(resultBits, resultBits, signBits);

    // The bias wraps infinity and NaN encodings to negative int32 values, so the
    // same signed comparison selects them along with tiny inputs and signed zeros.
    pto::TADDS(signBits, magnitudeBits, specialBias);
    pto::TCMPS(mask, signBits, tinyBits + specialBias, pto::CmpMode::LE);
    pto::TPARTSEL(dst, mask, src, dst, coefficient);
}

template <int Rows, int Cols>
using SinhFloatTile = pto::Tile<pto::TileType::Vec, float, Rows, Cols, pto::BLayout::RowMajor, -1, -1>;

template <typename Dst, typename Src>
TILEOP void TSinhTiled(Dst& dst, Src& src, uint64_t workspace)
{
    const auto dstAddr = reinterpret_cast<uint64_t>(dst.data());
    const auto srcAddr = reinterpret_cast<uint64_t>(src.data());
    const auto rows = dst.GetValidRow();
    const auto cols = dst.GetValidCol();
    if (rows == 0 || cols == 0) {
        return;
    }

    // Six half-tile slots fit in the existing four full-tile workspace blocks.
    if constexpr (Dst::Rows > 1) {
        constexpr unsigned chunkRows = (Dst::Rows + 1) / 2;
        for (unsigned row = 0; row < rows; row += chunkRows) {
            const auto remainingRows = rows - row;
            const auto validRows = remainingRows < chunkRows ? remainingRows : chunkRows;
            SinhFloatTile<chunkRows, Dst::Cols> dstChunk(validRows, cols);
            SinhFloatTile<chunkRows, Src::Cols> srcChunk(validRows, cols);
            pto::TASSIGN(dstChunk, dstAddr + row * Dst::RowStride * sizeof(float));
            pto::TASSIGN(srcChunk, srcAddr + row * Src::RowStride * sizeof(float));
            TSinhTileCompute(dstChunk, srcChunk, workspace);
        }
    } else {
        constexpr unsigned block = pto::BLOCK_BYTE_SIZE / sizeof(float);
        constexpr unsigned chunkCols = (Dst::Cols + 2 * block - 1) / (2 * block) * block;
        for (unsigned col = 0; col < cols; col += chunkCols) {
            const auto remainingCols = cols - col;
            const auto validCols = remainingCols < chunkCols ? remainingCols : chunkCols;
            SinhFloatTile<1, chunkCols> dstChunk(1, validCols), srcChunk(1, validCols);
            pto::TASSIGN(dstChunk, dstAddr + col * sizeof(float));
            pto::TASSIGN(srcChunk, srcAddr + col * sizeof(float));
            TSinhTileCompute(dstChunk, srcChunk, workspace);
        }
    }
}

#elif defined(PTO_NPU_ARCH_A2A3)
template <typename T0, typename T1, typename T2, typename T3, typename T4, typename T5, typename T6>
TILEOP void TSinhCompute(T0 dstTile, T1 srcTile, T2 tmp0Tile, T3 tmp1Tile, T4 tmp2Tile, T5 tmp3Tile, T6 tmp1MaskTile)
{
    constexpr float SCALAR_ZERO_0199 = 0.0001998459335617813754003f;
    constexpr float SCALAR_ZERO_0833 = 0.00833308538698833f;
    constexpr float SCALAR_ZERO_166 = 0.16666668254541f;
    constexpr float SCALAR_ZERO_48 = 0.48f;
    constexpr float SCALAR_ONE = 1.0f;
    constexpr float SCALAR_ZERO_POINT_FIVE = 0.5f;
    constexpr float SCALAR_NEGATIVE_15 = -1.5f;
    constexpr float SCALAR_NEGATIVE_ONE = -1.0f;
    constexpr float SCALAR_ZERO = 0.0f;

    // sinh(x) = x + x^3 / 3! + x^5 / 5! + x^7 / 7! for small x
    pto::TABS(tmp0Tile, srcTile);
    SyncV();
    pto::TMUL(tmp1Tile, tmp0Tile, tmp0Tile);
    SyncV();
    pto::TMULS(tmp2Tile, tmp1Tile, SCALAR_ZERO_0199);
    SyncV();
    pto::TADDS(tmp2Tile, tmp2Tile, SCALAR_ZERO_0833);
    SyncV();
    pto::TMUL(tmp2Tile, tmp2Tile, tmp1Tile);
    SyncV();
    pto::TADDS(tmp2Tile, tmp2Tile, SCALAR_ZERO_166);
    SyncV();
    pto::TMUL(tmp2Tile, tmp2Tile, tmp1Tile);
    SyncV();
    pto::TADDS(tmp2Tile, tmp2Tile, SCALAR_ONE);
    SyncV();
    pto::TMUL(tmp2Tile, tmp2Tile, tmp0Tile);
    SyncV();

    // sinh(x) = 1/2 * (e^{x/2} - e^{-3x/2}) * e^{x/2} for large x
    pto::TMULS(tmp1Tile, tmp0Tile, SCALAR_ZERO_POINT_FIVE);
    SyncV();
    pto::TEXP<pto::ExpAlgorithm::HIGH_PRECISION>(tmp1Tile, tmp1Tile);
    SyncV();
    pto::TMULS(tmp3Tile, tmp0Tile, SCALAR_NEGATIVE_15);
    SyncV();
    pto::TEXP<pto::ExpAlgorithm::HIGH_PRECISION>(tmp3Tile, tmp3Tile);
    SyncV();
    pto::TSUB(tmp3Tile, tmp1Tile, tmp3Tile);
    SyncV();
    pto::TMULS(tmp3Tile, tmp3Tile, SCALAR_ZERO_POINT_FIVE);
    SyncV();
    pto::TMUL(tmp3Tile, tmp3Tile, tmp1Tile);
    SyncV();

    pto::TCMPS(tmp1MaskTile, tmp0Tile, SCALAR_ZERO_48, pto::CmpMode::LT);
    SyncV();
    pto::TSEL(dstTile, tmp1MaskTile, tmp2Tile, tmp3Tile, tmp0Tile);
    SyncV();

    pto::TMULS(tmp2Tile, dstTile, SCALAR_NEGATIVE_ONE);
    SyncV();
    pto::TCMPS(tmp1MaskTile, srcTile, SCALAR_ZERO, pto::CmpMode::GE);
    SyncV();
    pto::TSEL(dstTile, tmp1MaskTile, dstTile, tmp2Tile, tmp0Tile);
    SyncV();
}
#else
template <typename T0, typename T1, typename T2, typename T3, typename T4, typename T5, typename T6>
TILEOP void TSinhCompute(T0 dstTile, T1 srcTile, T2 tmp0Tile, T3 tmp1Tile, T4 tmp2Tile, T5 tmp3Tile, T6 tmp3MaskTile)
{
    constexpr float kC2 = 0.16666667f;
    constexpr float kC3 = 0.008333347f;
    constexpr float kC4 = 0.00019841270f;
    constexpr float kC5 = 0.0000027557319f;
    constexpr float kNegLn2Hi = -0.6931471824645996f;
    constexpr float kLn2Lo = 1.9046542e-9f;
    constexpr float kOverflow = 89.4159927368164f;
    constexpr float kInf = std::numeric_limits<float>::infinity();

    // Recover the rounding residual of shifted = |x| - ln2_hi.
    pto::TABS(tmp0Tile, srcTile);
    pto::TADDS(tmp1Tile, tmp0Tile, kNegLn2Hi);
    pto::TSUB(tmp2Tile, tmp1Tile, tmp0Tile); // z = shifted - |x|
    pto::TSUB(tmp3Tile, tmp1Tile, tmp2Tile);
    pto::TSUB(tmp3Tile, tmp0Tile, tmp3Tile);
    pto::TMULS(tmp2Tile, tmp2Tile, -1.0f);
    pto::TADDS(tmp2Tile, tmp2Tile, kNegLn2Hi);
    pto::TADD(tmp3Tile, tmp3Tile, tmp2Tile);
    pto::TADDS(tmp3Tile, tmp3Tile, kLn2Lo);
    pto::TEXP(tmp1Tile, tmp1Tile);
    // t = exp(shifted) * (1 + residual), with separate multiply/add rounding.
    pto::TMUL(tmp2Tile, tmp1Tile, tmp3Tile);
    pto::TADD(tmp2Tile, tmp1Tile, tmp2Tile);
    // The residual is dead; its slot now stores the mask. Discard corrections
    // on overflowing / NaN lanes, as in the reference implementation.
    pto::TCMPS(tmp3MaskTile, tmp0Tile, kOverflow, pto::CmpMode::LT);
    pto::TSEL(tmp1Tile, tmp3MaskTile, tmp2Tile, tmp1Tile, dstTile);
    pto::TEXPANDS(tmp2Tile, 0.25f);
    pto::TDIV<pto::DivAlgorithm::HIGH_PRECISION>(tmp2Tile, tmp2Tile, tmp1Tile);
    pto::TSUB(tmp1Tile, tmp1Tile, tmp2Tile);

    // Guard overflow before restoring the sign of the large-argument result.
    pto::TCMPS(tmp3MaskTile, tmp0Tile, kOverflow, pto::CmpMode::GE);
    pto::TEXPANDS(tmp2Tile, kInf);
    pto::TSEL(tmp1Tile, tmp3MaskTile, tmp2Tile, tmp1Tile, dstTile);
    pto::TCMPS(tmp3MaskTile, srcTile, 0.0f, pto::CmpMode::LT);
    pto::TMULS(tmp2Tile, tmp1Tile, -1.0f);
    pto::TSEL(tmp1Tile, tmp3MaskTile, tmp2Tile, tmp1Tile, dstTile);

    // For |x| < 1, use x + x^3 * (((c5*x^2 + c4)*x^2 + c3)*x^2 + c2).
    // Keep the signed input and the reference operation order, including -0.
    pto::TMUL(tmp0Tile, srcTile, srcTile);
    pto::TEXPANDS(dstTile, kC5);
    pto::TMUL(dstTile, dstTile, tmp0Tile);
    pto::TADDS(dstTile, dstTile, kC4);
    pto::TMUL(dstTile, dstTile, tmp0Tile);
    pto::TADDS(dstTile, dstTile, kC3);
    pto::TMUL(dstTile, dstTile, tmp0Tile);
    pto::TADDS(dstTile, dstTile, kC2);
    pto::TMUL(tmp2Tile, tmp0Tile, srcTile);
    pto::TMUL(dstTile, dstTile, tmp2Tile);
    pto::TADD(dstTile, srcTile, dstTile);
    pto::TABS(tmp0Tile, srcTile);
    pto::TCMPS(tmp3MaskTile, tmp0Tile, 1.0f, pto::CmpMode::LT);
    pto::TSEL(dstTile, tmp3MaskTile, dstTile, tmp1Tile, tmp2Tile);
}
#endif

#define OP_TILE_OP_SINH TSinh
template <typename T0, typename T1, typename T2>
TILEOP void TSinh(T0 dst, T1 src, T2 tmp)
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

    using DstTileDefine = pto::Tile<pto::TileType::Vec, typename T0::Type, tileH, tileW, pto::BLayout::RowMajor, -1,
                                    -1>;
    DstTileDefine dstTile(dstShape3, dstShape4);
    auto srcExecTile = MakeElementwiseOperandExecTile(dst, src);
#if !defined(PTO_NPU_ARCH_A5) && !defined(PTO_NPU_ARCH_A6)
    auto tileShapeSize = dstShape0 * dstShape1 * dstShape2 * dstShape3 * tileW;
    using MaskTileDefine = pto::Tile<pto::TileType::Vec, uint8_t, tileH, tileW * 4, pto::BLayout::RowMajor, -1, -1>;
    DstTileDefine tmp0Tile(dstShape3, dstShape4);
    DstTileDefine tmp1Tile(dstShape3, dstShape4);
    DstTileDefine tmp2Tile(dstShape3, dstShape4);
    DstTileDefine tmp3Tile(dstShape3, dstShape4);
#if defined(PTO_NPU_ARCH_A2A3)
    MaskTileDefine tmp1MaskTile(dstShape3, dstShape4);
#else
    MaskTileDefine tmp3MaskTile(dstShape3, dstShape4);
#endif
    constexpr size_t TMP2_SLOT = 2;
    constexpr size_t TMP3_SLOT = 3;
#endif

    for (LoopVar n0Index = 0; n0Index < dstShape0; n0Index++) {
        for (LoopVar n1Index = 0; n1Index < dstShape1; n1Index++) {
            for (LoopVar n2Index = 0; n2Index < dstShape2; n2Index++) {
                auto tileOffsets = TileOffset(n0Index, n1Index, n2Index);
                auto dstOffset = GenTileOffset(dst, tileOffsets);
                pto::TASSIGN(dstTile, (uint64_t)(dst.GetAddr() + dstOffset * dstTypeSize));
                AssignElementwiseOperandExecTile(srcExecTile, src, tileOffsets);
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
                TSinhTiled(dstTile, srcExecTile, reinterpret_cast<uint64_t>(tmp.GetAddr()));
#else
                auto tmpByteOffset = TileOp::GetPackedByteOffset<typename T2::Type>(GenTileOffset(tmp, tileOffsets));

                pto::TASSIGN(tmp0Tile, (uint64_t)(tmp.GetAddr() + tmpByteOffset));
                pto::TASSIGN(tmp1Tile, (uint64_t)(tmp.GetAddr() + tmpByteOffset + tileShapeSize * dstTypeSize));
                pto::TASSIGN(tmp2Tile,
                             (uint64_t)(tmp.GetAddr() + tmpByteOffset + TMP2_SLOT * tileShapeSize * dstTypeSize));
                pto::TASSIGN(tmp3Tile,
                             (uint64_t)(tmp.GetAddr() + tmpByteOffset + TMP3_SLOT * tileShapeSize * dstTypeSize));
#if defined(PTO_NPU_ARCH_A2A3)
                pto::TASSIGN(tmp1MaskTile, (uint64_t)(tmp.GetAddr() + tmpByteOffset + tileShapeSize * dstTypeSize));

                TSinhCompute(dstTile, srcExecTile, tmp0Tile, tmp1Tile, tmp2Tile, tmp3Tile, tmp1MaskTile);
#else
                pto::TASSIGN(tmp3MaskTile,
                             (uint64_t)(tmp.GetAddr() + tmpByteOffset + TMP3_SLOT * tileShapeSize * dstTypeSize));
                TSinhCompute(dstTile, srcExecTile, tmp0Tile, tmp1Tile, tmp2Tile, tmp3Tile, tmp3MaskTile);
#endif
#endif
            }
        }
    }
}

#endif // TILEOP_TILE_OPERATOR_VEC_UNARY_SINH_H
