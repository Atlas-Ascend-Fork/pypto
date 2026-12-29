/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file cube_pto.h
 * \brief TileOp Interface Definition
 */

#ifndef TILEOP_TILE_OPERATOR_CUBE_PTO__H
#define TILEOP_TILE_OPERATOR_CUBE_PTO__H

// Common Operator Definitions (Shared by Atlas A3, Ascend 950PR/Ascend 950DT)
#include "impl/copy_gm_to_l1_impl.h"
#include "impl/copy_l0c_to_gm_impl.h"
#include "impl/copy_l0c_to_l1_impl.h"
#include "impl/copy_l1_to_bt_fb_impl.h"
#include "impl/copy_l1_to_l0_impl.h"
#include "impl/cube_utils.h"
#include "impl/gather_in_l1_impl.h"
#include "impl/mmad_impl.h"

#ifdef __LITE_NPU
#include "impl/litenpu/copy_l1_to_gm_impl.h"
#include "impl/litenpu/copy_l1_to_ub_impl.h"
#endif

// Operator Header File for Ascend 950PR/Ascend 950DT Architectures,
// Enabled When PTO_NPU_ARCH_3510, PTO_NPU_ARCH_9201 or __LITE_NPU is Defined.
#if defined(PTO_NPU_ARCH_3510) || defined(PTO_NPU_ARCH_9201) || defined(__LITE_NPU)
#include "impl/arch35/copy_gm_to_l1_mx_impl.h"
#include "impl/arch35/copy_l0c_to_ub_impl.h"
#include "impl/arch35/copy_l1_to_l0_mx_impl.h"
#include "impl/arch35/copy_ub_to_l1_impl.h"
#include "impl/arch35/copy_ub_to_ub_impl.h"
#include "impl/arch35/mmad_mx_impl.h"
#endif
#if defined(PTO_NPU_ARCH_9201)
#include "impl/arch92/copy_gm_to_l1_mx_impl.h"
#endif

#ifdef __LITE_NPU
template <bool initMatrixC, TransMode transMode, bool kAlignFlag, typename TileAcc, typename TileLeft,
          typename TileRight>
TILEOP void TGEMV(TileAcc& c, TileLeft& a, TileRight& b)
{
    constexpr uint64_t shapeSizeA = Std::tuple_size<typename TileLeft::Shape>::value;
    constexpr uint64_t shapeSizeB = Std::tuple_size<typename TileRight::Shape>::value;
    constexpr uint64_t shapeSizeC = Std::tuple_size<typename TileAcc::Shape>::value;
    static_assert((shapeSizeA == SHAPE_DIM2 || shapeSizeA == SHAPE_DIM3 || shapeSizeA == SHAPE_DIM4) &&
                      (shapeSizeB == SHAPE_DIM2 || shapeSizeB == SHAPE_DIM3 || shapeSizeB == SHAPE_DIM4) &&
                      (shapeSizeC == SHAPE_DIM2 || shapeSizeC == SHAPE_DIM3 || shapeSizeC == SHAPE_DIM4),
                  "[TGEMV ERROR]: Shape dim size should be 2, 3 or 4");
    TMatmulImpl<initMatrixC, transMode, kAlignFlag, true>(c, a, b);
}

template <TransMode transMode, bool kAlignFlag, typename TileAcc, typename TileLeft, typename TileRight,
          typename TileBias>
TILEOP void TGEMV(TileAcc& c, TileLeft& a, TileRight& b, TileBias& bias)
{
    constexpr uint64_t shapeSizeA = Std::tuple_size<typename TileLeft::Shape>::value;
    constexpr uint64_t shapeSizeB = Std::tuple_size<typename TileRight::Shape>::value;
    constexpr uint64_t shapeSizeC = Std::tuple_size<typename TileAcc::Shape>::value;
    static_assert((shapeSizeA == SHAPE_DIM2 || shapeSizeA == SHAPE_DIM3 || shapeSizeA == SHAPE_DIM4) &&
                      (shapeSizeB == SHAPE_DIM2 || shapeSizeB == SHAPE_DIM3 || shapeSizeB == SHAPE_DIM4) &&
                      (shapeSizeC == SHAPE_DIM2 || shapeSizeC == SHAPE_DIM3 || shapeSizeC == SHAPE_DIM4),
                  "[TGEMV ERROR]: Shape dim size should be 2, 3 or 4");
    TMatmulImpl<transMode, kAlignFlag, true>(c, a, b, bias);
}
#endif

// TileOp Definitions for Matrix Multiplication & Data Movement on Ascend 950PR/Ascend 950DT Architectures
#if defined(PTO_NPU_ARCH_3510) || defined(PTO_NPU_ARCH_9201) || defined(__LITE_NPU)
// Copy Scale A data from DDR to L1 for MX matmul
template <CopyInMode mode, typename Coord, typename TileData, typename GlobalData>
TILEOP void TLoadAMX(TileData& dst, GlobalData& src, const Coord& coord)
{
    if (!CheckShapeValid(dst, src)) {
        return;
    }
    constexpr uint64_t shapeSize = Std::tuple_size<typename TileData::Shape>::value;
    static_assert((shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4 || shapeSize == MX_SCALE_MAX_DIM) &&
                      Std::tuple_size<Coord>::value == shapeSize,
                  "[TLoadAMX Error]: MXMatmul A Scale shape size should be 3, 4 or 5 Dim and match Coord size");
    static_assert(TileData::FORMAT == Hardware::L1 && GlobalData::FORMAT == Hardware::GM,
                  "[TLoadAMX Error]: Dst format should be L1 and Src format should be GM");
#if defined(PTO_NPU_ARCH_9201)
    if constexpr (IsHif4ScaleTile<TileData>()) {
        Hif4LoadAMXImpl<mode, Coord, TileData, GlobalData>(dst, src, coord);
    } else {
        TLoadAMXImpl<mode, Coord, TileData, GlobalData>(dst, src, coord);
    }
#else
    TLoadAMXImpl<mode, Coord, TileData, GlobalData>(dst, src, coord);
#endif
}

// Copy Scale B data from DDR to L1 for MX matmul
template <CopyInMode mode, typename Coord, typename TileData, typename GlobalData>
TILEOP void TLoadBMX(TileData& dst, GlobalData& src, const Coord& coord)
{
    if (!CheckShapeValid(dst, src)) {
        return;
    }
    constexpr uint64_t shapeSize = Std::tuple_size<typename TileData::Shape>::value;
    static_assert((shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4 || shapeSize == MX_SCALE_MAX_DIM) &&
                      Std::tuple_size<Coord>::value == shapeSize,
                  "[TLoadBMX Error]: MXMatmul B Scale shape size should be 3, 4 or 5 Dim and match Coord size");
    static_assert(TileData::FORMAT == Hardware::L1 && GlobalData::FORMAT == Hardware::GM,
                  "[TLoadBMX Error]: Dst format should be L1 and Src format should be GM");
#if defined(PTO_NPU_ARCH_9201)
    if constexpr (IsHif4ScaleTile<TileData>()) {
        Hif4LoadBMXImpl<mode, Coord, TileData, GlobalData>(dst, src, coord);
    } else {
        TLoadBMXImpl<mode, Coord, TileData, GlobalData>(dst, src, coord);
    }
#else
    TLoadBMXImpl<mode, Coord, TileData, GlobalData>(dst, src, coord);
#endif
}

// Copy data from UB to UB with ND -> NZ format
template <typename DstTileData, typename SrcTileData>
TILEOP void TMoveND2NZ(DstTileData& dst, SrcTileData& src)
{
    constexpr uint64_t shapeSize = Std::tuple_size<typename DstTileData::Shape>::value;
    static_assert(shapeSize == SHAPE_DIM2 || shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4,
                  "shape size should be 2, 3 or 4 Dim");
    static_assert(DstTileData::FORMAT == Hardware::UB && SrcTileData::FORMAT == Hardware::UB);
    TMoveND2NZImpl<DstTileData, SrcTileData>(dst, src);
}

// Copy data from UB to L1 with NZ -> NZ format
template <CopyMode mode, typename Coord, typename DstTileData, typename SrcTileData>
TILEOP void TCopyUB2L1(DstTileData& dst, SrcTileData& src, const Coord& dstCoord, const Coord& srcCoord)
{
    if (!CheckShapeValid(dst, src)) {
        return;
    }
    constexpr uint64_t shapeSize = Std::tuple_size<typename DstTileData::Shape>::value;
    static_assert((shapeSize == SHAPE_DIM2 || shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4) &&
                      Std::tuple_size<Coord>::value == shapeSize,
                  "shape size should be 2, 3 or 4 Dim and match Coord size");
    static_assert(DstTileData::FORMAT == Hardware::L1 && SrcTileData::FORMAT == Hardware::UB);
    TCopyUB2L1Impl<mode, false, Coord, DstTileData, SrcTileData>(dst, src, dstCoord, srcCoord);
}

#ifdef __LITE_NPU
// GEMV A 来自 UB 时走 ND 数据路径（tile 声明为 RowMajor + NoneBox，命中 TExtractVecToMat ND 分支）
template <CopyMode mode, typename Coord, typename DstTileData, typename SrcTileData>
TILEOP void TCopyUB2L1ND2ND(DstTileData& dst, SrcTileData& src, const Coord& dstCoord, const Coord& srcCoord)
{
    if (!CheckShapeValid(dst, src)) {
        return;
    }
    constexpr uint64_t shapeSize = Std::tuple_size<typename DstTileData::Shape>::value;
    static_assert((shapeSize == SHAPE_DIM2 || shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4) &&
                      Std::tuple_size<Coord>::value == shapeSize,
                  "shape size should be 2, 3 or 4 Dim and match Coord size");
    static_assert(DstTileData::FORMAT == Hardware::L1 && SrcTileData::FORMAT == Hardware::UB);
    TCopyUB2L1Impl<mode, true, Coord, DstTileData, SrcTileData>(dst, src, dstCoord, srcCoord);
}
#endif

// Copy data from L1 to L0A_MX scale or L0B_MX scale
template <typename Coord, typename DstTileData, typename SrcTileData>
TILEOP void TExtractMX(DstTileData& dst, SrcTileData& src, const Coord& coord)
{
    if (!CheckShapeValid(dst, src)) {
        return;
    }
    constexpr uint64_t shapeSize = Std::tuple_size<typename DstTileData::Shape>::value;
    static_assert((shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4 || shapeSize == MX_SCALE_MAX_DIM) &&
                      Std::tuple_size<Coord>::value == shapeSize,
                  "[TExtractMX Error]: L0A_MX scale or L0B_MX scale Shape Size should be 3, 4 or 5 Dim and match Coord "
                  "size");
    static_assert((DstTileData::FORMAT == Hardware::L0A_MX || DstTileData::FORMAT == Hardware::L0B_MX) &&
                  SrcTileData::FORMAT == Hardware::L1);
    TExtractMXImpl<Coord, DstTileData, SrcTileData>(dst, src, coord);
}

// Copy data from L0C to UB
template <typename config, CopyMode mode, DualDstMode dualDstMode, typename Coord, typename DstTileTensor,
          typename SrcTileTensor, typename FbTileTensor>
TILEOP void TCopyL0C2UB(DstTileTensor& dst, SrcTileTensor& src, FbTileTensor& fixbuf, const Coord& dstCoord,
                        const Coord& srcCoord, int16_t subblockId, uint64_t scaleValue = 0)
{
    if (!CheckShapeValid(dst, src)) {
        return;
    }
    constexpr uint64_t shapeSize = Std::tuple_size<typename DstTileTensor::Shape>::value;
    static_assert((shapeSize == SHAPE_DIM2 || shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4) &&
                      Std::tuple_size<Coord>::value == shapeSize,
                  "shape size should be 2, 3 or 4 Dim and match Coord size");
    static_assert(DstTileTensor::FORMAT == Hardware::UB && SrcTileTensor::FORMAT == Hardware::L0C);
    TCopyL0C2UBImpl<config, mode, dualDstMode, Coord, DstTileTensor, SrcTileTensor, FbTileTensor>(
        dst, src, fixbuf, dstCoord, srcCoord, subblockId, scaleValue);
}

#ifdef __LITE_NPU
// Copy data from L1 to UB (kirin matmul 宏指令输出驻留 L1，无 L0C/quant/dualdst)
template <CopyMode mode, typename Coord, typename DstTileTensor, typename SrcTileTensor>
TILEOP void TCopyL12UB(DstTileTensor& dst, SrcTileTensor& src, const Coord& dstCoord, const Coord& srcCoord)
{
    if (!CheckShapeValid(dst, src)) {
        return;
    }
    constexpr uint64_t shapeSize = Std::tuple_size<typename DstTileTensor::Shape>::value;
    static_assert(shapeSize == SHAPE_DIM2 && Std::tuple_size<Coord>::value == SHAPE_DIM2, "Shape Size should be 2 Dim");
    static_assert(DstTileTensor::FORMAT == Hardware::UB && SrcTileTensor::FORMAT == Hardware::L1);
    TCopyL12UBImpl<mode, Coord, DstTileTensor, SrcTileTensor>(dst, src, dstCoord, srcCoord);
}
#endif

template <bool initMatrixC, typename TileRes, typename TileLeft, typename TileLeftScale, typename TileRight,
          typename TileRightScale>
TILEOP void MatmulMX(TileRes& c, TileLeft& a, TileLeftScale& aScale, TileRight& b, TileRightScale& bScale)
{
    constexpr uint64_t shapeSizeC = Std::tuple_size<typename TileRes::Shape>::value;
    constexpr uint64_t shapeSizeA = Std::tuple_size<typename TileLeft::Shape>::value;
    constexpr uint64_t shapeSizeAScale = Std::tuple_size<typename TileLeftScale::Shape>::value;
    constexpr uint64_t shapeSizeB = Std::tuple_size<typename TileRight::Shape>::value;
    constexpr uint64_t shapeSizeBScale = Std::tuple_size<typename TileRightScale::Shape>::value;
    static_assert(
        (shapeSizeC == SHAPE_DIM2 || shapeSizeC == SHAPE_DIM3 || shapeSizeC == SHAPE_DIM4) &&
            (shapeSizeA == SHAPE_DIM2 || shapeSizeA == SHAPE_DIM3 || shapeSizeA == SHAPE_DIM4) &&
            (shapeSizeAScale == SHAPE_DIM3 || shapeSizeAScale == SHAPE_DIM4 || shapeSizeAScale == MX_SCALE_MAX_DIM) &&
            (shapeSizeB == SHAPE_DIM2 || shapeSizeB == SHAPE_DIM3 || shapeSizeB == SHAPE_DIM4) &&
            (shapeSizeBScale == SHAPE_DIM3 || shapeSizeBScale == SHAPE_DIM4 || shapeSizeBScale == MX_SCALE_MAX_DIM),
        "[MatmulMX ERROR]: Tensor Shape dim size should be 2, 3 or 4 and Scale Shape dim size should be 3, 4 "
        "or 5");
    MatmulMXImpl<initMatrixC>(c, a, aScale, b, bScale);
}

template <typename TileRes, typename TileLeft, typename TileLeftScale, typename TileRight, typename TileRightScale,
          typename TileBias>
TILEOP void MatmulMX(TileRes& c, TileLeft& a, TileLeftScale& aScale, TileRight& b, TileRightScale& bScale,
                     TileBias& bias)
{
    constexpr uint64_t shapeSizeC = Std::tuple_size<typename TileRes::Shape>::value;
    constexpr uint64_t shapeSizeA = Std::tuple_size<typename TileLeft::Shape>::value;
    constexpr uint64_t shapeSizeAScale = Std::tuple_size<typename TileLeftScale::Shape>::value;
    constexpr uint64_t shapeSizeB = Std::tuple_size<typename TileRight::Shape>::value;
    constexpr uint64_t shapeSizeBScale = Std::tuple_size<typename TileRightScale::Shape>::value;
    static_assert(
        (shapeSizeC == SHAPE_DIM2 || shapeSizeC == SHAPE_DIM3 || shapeSizeC == SHAPE_DIM4) &&
            (shapeSizeA == SHAPE_DIM2 || shapeSizeA == SHAPE_DIM3 || shapeSizeA == SHAPE_DIM4) &&
            (shapeSizeAScale == SHAPE_DIM3 || shapeSizeAScale == SHAPE_DIM4 || shapeSizeAScale == MX_SCALE_MAX_DIM) &&
            (shapeSizeB == SHAPE_DIM2 || shapeSizeB == SHAPE_DIM3 || shapeSizeB == SHAPE_DIM4) &&
            (shapeSizeBScale == SHAPE_DIM3 || shapeSizeBScale == SHAPE_DIM4 || shapeSizeBScale == MX_SCALE_MAX_DIM),
        "[MatmulMX ERROR]: Shape dim size should be 2, 3 or 4 and Scale Shape dim size should be 3, 4 or 5");
    MatmulMXImpl(c, a, aScale, b, bScale, bias);
}

#if defined(PTO_NPU_ARCH_9201)
// MXA16W4: Build an empty A-side scale TileTensor bound to address 0.
template <typename TileLeft, typename TileRightScale>
INLINE auto ConstructEmptyScaleATileTensor(TileLeft& a, TileRightScale& bScale)
{
    constexpr uint64_t shapeSizeA = Std::tuple_size<typename TileLeft::Shape>::value;
    constexpr uint64_t shapeSizeBScale = Std::tuple_size<typename TileRightScale::Shape>::value;
    constexpr auto scaleM = Std::tuple_element<shapeSizeA - SHAPE_DIM2, typename TileLeft::TileShape>::type::value;
    constexpr auto
        scaleK = Std::tuple_element<shapeSizeBScale - SHAPE_DIM3, typename TileRightScale::TileShape>::type::value;
    constexpr bool isHif4A = Std::is_same_v<typename TileLeft::Type, hifloat4x2_t>;
    using ScaleElem = Std::conditional_t<isHif4A, hif4_scale, float8_e8m0_t>;
    constexpr size_t scaleInner = isHif4A ? 1 : 2;
    using ScaleLayout = LocalLayout3Dim<scaleM, scaleK, scaleInner>;
    TileTensor<ScaleElem, ScaleLayout, Hardware::L0A_MX> aScale(
        static_cast<uint64_t>(0), Shape3Dim(static_cast<size_t>(GetTailShape<1>(a)),
                                            static_cast<size_t>(GetTailShape<SHAPE_DIM2>(bScale)), scaleInner));
    return aScale;
}

template <bool initMatrixC, typename TileRes, typename TileLeft, typename TileRight, typename TileRightScale>
TILEOP void MatmulMX(TileRes& c, TileLeft& a, TileRight& b, TileRightScale& bScale)
{
    constexpr uint64_t shapeSizeC = Std::tuple_size<typename TileRes::Shape>::value;
    constexpr uint64_t shapeSizeA = Std::tuple_size<typename TileLeft::Shape>::value;
    constexpr uint64_t shapeSizeB = Std::tuple_size<typename TileRight::Shape>::value;
    constexpr uint64_t shapeSizeBScale = Std::tuple_size<typename TileRightScale::Shape>::value;
    static_assert(
        (shapeSizeC == SHAPE_DIM2 || shapeSizeC == SHAPE_DIM3 || shapeSizeC == SHAPE_DIM4) &&
            (shapeSizeA == SHAPE_DIM2 || shapeSizeA == SHAPE_DIM3 || shapeSizeA == SHAPE_DIM4) &&
            (shapeSizeB == SHAPE_DIM2 || shapeSizeB == SHAPE_DIM3 || shapeSizeB == SHAPE_DIM4) &&
            (shapeSizeBScale == SHAPE_DIM3 || shapeSizeBScale == SHAPE_DIM4 || shapeSizeBScale == MX_SCALE_MAX_DIM),
        "[MatmulMX ERROR]: Tensor Shape dim size should be 2, 3 or 4 and Scale Shape dim size should be 3, 4 "
        "or 5");
    auto aScale = ConstructEmptyScaleATileTensor(a, bScale);
    MatmulMXImpl<initMatrixC>(c, a, aScale, b, bScale);
}

template <typename TileRes, typename TileLeft, typename TileRight, typename TileRightScale, typename TileBias>
TILEOP void MatmulMX(TileRes& c, TileLeft& a, TileRight& b, TileRightScale& bScale, TileBias& bias)
{
    constexpr uint64_t shapeSizeC = Std::tuple_size<typename TileRes::Shape>::value;
    constexpr uint64_t shapeSizeA = Std::tuple_size<typename TileLeft::Shape>::value;
    constexpr uint64_t shapeSizeB = Std::tuple_size<typename TileRight::Shape>::value;
    constexpr uint64_t shapeSizeBScale = Std::tuple_size<typename TileRightScale::Shape>::value;
    static_assert(
        (shapeSizeC == SHAPE_DIM2 || shapeSizeC == SHAPE_DIM3 || shapeSizeC == SHAPE_DIM4) &&
            (shapeSizeA == SHAPE_DIM2 || shapeSizeA == SHAPE_DIM3 || shapeSizeA == SHAPE_DIM4) &&
            (shapeSizeB == SHAPE_DIM2 || shapeSizeB == SHAPE_DIM3 || shapeSizeB == SHAPE_DIM4) &&
            (shapeSizeBScale == SHAPE_DIM3 || shapeSizeBScale == SHAPE_DIM4 || shapeSizeBScale == MX_SCALE_MAX_DIM),
        "[MatmulMX ERROR]: Shape dim size should be 2, 3 or 4 and Scale Shape dim size should be 3, 4 or 5");
    auto aScale = ConstructEmptyScaleATileTensor(a, bScale);
    MatmulMXImpl(c, a, aScale, b, bScale, bias);
}
#endif
// End of TileOp Interface Definitions for Ascend 950PR/Ascend 950DT Architecture
#endif

// Common Operator TileOp Interface Definitions

// Copy data from DDR to L1
template <CopyInMode copyMode, PaddingMode padMode, int64_t kIndex, typename Coord, typename TileData,
          typename GlobalData>
TILEOP void TLoad(TileData& dst, GlobalData& src, const Coord& dstCoord, const Coord& srcCoord, const int64_t& curH,
                  const int64_t& curW)
{
    constexpr auto shapeSize = Std::tuple_size<typename TileData::Shape>::value;
    static_assert((shapeSize == SHAPE_DIM2 || shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4) &&
                      Std::tuple_size<Coord>::value == shapeSize,
                  "shape size should be 2, 3 or 4 Dim and match Coord size");
    // Handle K=0 scenario: fill L1 with zero and return early if needed
    if (HandleZeroKScenario<copyMode, kIndex>(dst)) {
        return;
    }
    if (!CheckShapeValid(dst, src)) {
        return;
    }
    int64_t dstOffset0 = TileOp::GetTupleElement<Coord, shapeSize - SHAPE_DIM2, shapeSize, 0>(dstCoord);
    int64_t dstOffset1 = TileOp::GetTupleElement<Coord, shapeSize - 1, shapeSize, 0>(dstCoord);
    int64_t srcOffset0 = TileOp::GetTupleElement<Coord, shapeSize - SHAPE_DIM2, shapeSize, 0>(srcCoord);
    int64_t srcOffset1 = TileOp::GetTupleElement<Coord, shapeSize - 1, shapeSize, 0>(srcCoord);
    int64_t srcBatchOffset = GetBatchDimsOffset(src, srcCoord);
    static_assert(TileData::FORMAT == Hardware::L1 && GlobalData::FORMAT == Hardware::GM,
                  "[TLoad Error]: Dst format shoulde be L1 and Src format shoulde be GM");
    if constexpr (copyMode == CopyInMode::ND2NZ) {
        TLoadND2NZ<padMode>(dst, src, srcOffset0, srcOffset1, srcBatchOffset);
    } else if constexpr (copyMode == CopyInMode::NZ2NZ) {
        TLoadNZ2NZ<padMode>(dst, src, dstOffset0, dstOffset1, srcOffset0, srcOffset1, srcBatchOffset, curH, curW);
    } else if constexpr (copyMode == CopyInMode::ND2ND) {
        TLoadND2ND(dst, src, srcOffset0, srcOffset1, srcBatchOffset);
    }
    return;
}

// Copy data from DDR to L1
// gShape0~gShape3 为 4D GM 布局 [d0, d1, d2, d3]，右对齐：矩阵维为最后两维（gShape2 * gShape3），
// 前导为 batch 维，低维场景前导补 0 占位；srcCoord 维度与 TileTensor Shape 一致（2D/3D/4D），
// 尾部两维为矩阵内偏移，前导分量按 gShape 折叠为 batch 偏移
template <CopyInMode copyMode, PaddingMode padMode, int64_t kIndex, typename Coord, typename TileTensor,
          typename GlobalTensor>
TILEOP void TReshapeLoad(TileTensor& dst, GlobalTensor& src, const Coord& srcCoord, const int64_t& gShape0,
                         const int64_t& gShape1, const int64_t& gShape2, const int64_t& gShape3)
{
    constexpr auto shapeSize = Std::tuple_size<typename TileTensor::Shape>::value;
    static_assert((shapeSize == SHAPE_DIM2 || shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4) &&
                      Std::tuple_size<Coord>::value == shapeSize,
                  "[TReshapeLoad Error]: shape size should be 2, 3 or 4 Dim and match Coord size");
    if (HandleZeroKScenario<copyMode, kIndex>(dst)) {
        return;
    }
    if (!CheckShapeValid(dst, src)) {
        return;
    }
    if (gShape2 == 0 || gShape3 == 0) {
        return;
    }
    int64_t srcOffset0 = TileOp::GetTupleElement<Coord, shapeSize - SHAPE_DIM2, shapeSize, 0>(srcCoord);
    int64_t srcOffset1 = TileOp::GetTupleElement<Coord, shapeSize - 1, shapeSize, 0>(srcCoord);
    // batch 维按 reshape 目标布局（gShape）折叠偏移，而非 GM 原 Stride
    int64_t batchOffset = 0;
    if constexpr (shapeSize == SHAPE_DIM3) {
        batchOffset = TileOp::GetTupleElement<Coord, 0, SHAPE_DIM3, 0>(srcCoord) * gShape2 * gShape3;
    } else if constexpr (shapeSize == SHAPE_DIM4) {
        batchOffset = TileOp::GetTupleElement<Coord, 0, SHAPE_DIM4, 0>(srcCoord) * gShape1 * gShape2 * gShape3 +
                      TileOp::GetTupleElement<Coord, 1, SHAPE_DIM4, 0>(srcCoord) * gShape2 * gShape3;
    }
    static_assert(TileTensor::FORMAT == Hardware::L1 && GlobalTensor::FORMAT == Hardware::GM,
                  "[TReshapeLoad Error]: Dst format shoulde be L1 and Src format shoulde be GM");
    static_assert(copyMode == CopyInMode::ND2NZ, "[TReshapeLoad Error]: Reshape CopyIn L1 just support ND2NZ");
    if constexpr (copyMode == CopyInMode::ND2NZ) {
        TReshapeLoadND2NZ<padMode>(dst, src, srcOffset0, srcOffset1, gShape2, gShape3, batchOffset);
    }
    return;
}

// Copy data from L0C to L1 with quantization ability
template <typename config, typename Coord, typename DstTileData, typename SrcTileData, typename FpTileData>
TILEOP void TExtract(DstTileData& dst, SrcTileData& src, FpTileData& fixbuf, const Coord& l1Coord,
                     const Coord& l0cCoord, uint64_t scaleValue = 0)
{
    if (!CheckShapeValid(dst, src) || !CheckShapeValid(dst, fixbuf)) {
        return;
    }
    constexpr uint64_t shapeSize = Std::tuple_size<typename DstTileData::Shape>::value;
    static_assert((shapeSize == SHAPE_DIM2 || shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4) &&
                      Std::tuple_size<Coord>::value == shapeSize,
                  "shape size should be 2, 3 or 4 Dim and match Coord size");
    static_assert(SrcTileData::FORMAT == Hardware::L0C && DstTileData::FORMAT == Hardware::L1);
    TExtractL0C2L1Impl<config>(dst, src, fixbuf, l1Coord, l0cCoord, scaleValue);
}

// Copy data from L1 to L0A/L0B
template <bool isTrans, bool isMX, typename Coord, typename DstTileData, typename SrcTileData>
TILEOP void TExtractL1ToL0(DstTileData& dst, SrcTileData& src, const Coord& coord)
{
    if (!CheckBASEMNValid(dst)) {
        return;
    }
    constexpr uint64_t shapeSize = Std::tuple_size<typename DstTileData::Shape>::value;
    static_assert((shapeSize == SHAPE_DIM2 || shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4) &&
                      Std::tuple_size<Coord>::value == shapeSize,
                  "[TExtractL1ToL0 Error]: shape size should be 2, 3 or 4 Dim and match Coord size");
    int64_t offset0 = TileOp::GetTupleElement<Coord, DIM_1ST, SHAPE_DIM2, 0>(coord);
    int64_t offset1 = TileOp::GetTupleElement<Coord, DIM_2ND, SHAPE_DIM2, 0>(coord);
    static_assert(SrcTileData::FORMAT == Hardware::L1 &&
                  (DstTileData::FORMAT == Hardware::L0A || DstTileData::FORMAT == Hardware::L0B));
    TExtractL1ToL0Impl<isTrans, isMX>(dst, src, offset0, offset1);
}

#ifdef __LITE_NPU
// GEMV A 的 L1→L0A 走 ND 数据路径（L1 tile 声明 RowMajor，命中 TExtractToAVector ND 分支）
template <bool isTrans, bool isMX, typename Coord, typename DstTileData, typename SrcTileData>
TILEOP void TExtractL1ToL0ND2ND(DstTileData& dst, SrcTileData& src, const Coord& coord)
{
    if (!CheckBASEMNValid(dst)) {
        return;
    }
    constexpr uint64_t shapeSize = Std::tuple_size<typename DstTileData::Shape>::value;
    static_assert((shapeSize == SHAPE_DIM2 || shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4) &&
                      Std::tuple_size<Coord>::value == shapeSize,
                  "[TExtractL1ToL0ND2ND Error]: shape size should be 2, 3 or 4 Dim and match Coord size");
    int64_t offset0 = TileOp::GetTupleElement<Coord, DIM_1ST, SHAPE_DIM2, 0>(coord);
    int64_t offset1 = TileOp::GetTupleElement<Coord, DIM_2ND, SHAPE_DIM2, 0>(coord);
    static_assert(SrcTileData::FORMAT == Hardware::L1 &&
                  (DstTileData::FORMAT == Hardware::L0A || DstTileData::FORMAT == Hardware::L0B));
    TExtractL1ToL0Impl<isTrans, isMX, true>(dst, src, offset0, offset1);
}
#endif

// Copy data from L1 to BT
template <bool isTrans, typename Coord, typename DstTileData, typename SrcTileData>
TILEOP void TExtractL1ToBT(DstTileData& dst, SrcTileData& src, const Coord& coord)
{
    if (!CheckShapeValid(dst, src)) {
        return;
    }
    constexpr uint64_t shapeSize = Std::tuple_size<typename DstTileData::Shape>::value;
    static_assert((shapeSize == SHAPE_DIM2 || shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4) &&
                      Std::tuple_size<Coord>::value == shapeSize,
                  "[TExtractL1ToBT Error]: shape size should be 2, 3 or 4 Dim and match Coord size");
    int64_t offset0 = TileOp::GetTupleElement<Coord, DIM_1ST, SHAPE_DIM2, 0>(coord);
    int64_t offset1 = TileOp::GetTupleElement<Coord, DIM_2ND, SHAPE_DIM2, 0>(coord);
    static_assert(SrcTileData::FORMAT == Hardware::L1 && DstTileData::FORMAT == Hardware::BIAS);
    TExtractL1ToBTOrFBImpl<isTrans>(dst, src);
}

// Copy data from L1 to FB
template <bool isTrans, typename Coord, typename DstTileData, typename SrcTileData>
TILEOP void TExtractL1ToFB(DstTileData& dst, SrcTileData& src, const Coord& coord)
{
    if (!CheckShapeValid(dst, src)) {
        return;
    }
    constexpr uint64_t shapeSize = Std::tuple_size<typename DstTileData::Shape>::value;
    static_assert((shapeSize == SHAPE_DIM2 || shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4) &&
                      Std::tuple_size<Coord>::value == shapeSize,
                  "[TExtractL1ToFB Error]: shape size should be 2, 3 or 4 Dim and match Coord size");
    int64_t offset0 = TileOp::GetTupleElement<Coord, DIM_1ST, SHAPE_DIM2, 0>(coord);
    int64_t offset1 = TileOp::GetTupleElement<Coord, DIM_2ND, SHAPE_DIM2, 0>(coord);
    static_assert(SrcTileData::FORMAT == Hardware::L1 && DstTileData::FORMAT == Hardware::FIXBUF);
    TExtractL1ToBTOrFBImpl<isTrans>(dst, src);
}

template <bool initMatrixC, TransMode transMode, bool kAlignFlag, typename TileAcc, typename TileLeft,
          typename TileRight>
TILEOP void TMatmul(TileAcc& c, TileLeft& a, TileRight& b)
{
    constexpr uint64_t shapeSizeA = Std::tuple_size<typename TileLeft::Shape>::value;
    constexpr uint64_t shapeSizeB = Std::tuple_size<typename TileRight::Shape>::value;
    constexpr uint64_t shapeSizeC = Std::tuple_size<typename TileAcc::Shape>::value;
    static_assert((shapeSizeA == SHAPE_DIM2 || shapeSizeA == SHAPE_DIM3 || shapeSizeA == SHAPE_DIM4) &&
                      (shapeSizeB == SHAPE_DIM2 || shapeSizeB == SHAPE_DIM3 || shapeSizeB == SHAPE_DIM4) &&
                      (shapeSizeC == SHAPE_DIM2 || shapeSizeC == SHAPE_DIM3 || shapeSizeC == SHAPE_DIM4),
                  "[Matmul ERROR]: Shape dim size should be 2, 3 or 4");
    TMatmulImpl<initMatrixC, transMode, kAlignFlag>(c, a, b);
}

template <TransMode transMode, bool kAlignFlag, typename TileAcc, typename TileLeft, typename TileRight,
          typename TileBias>
TILEOP void TMatmul(TileAcc& c, TileLeft& a, TileRight& b, TileBias& bias)
{
    constexpr uint64_t shapeSizeA = Std::tuple_size<typename TileLeft::Shape>::value;
    constexpr uint64_t shapeSizeB = Std::tuple_size<typename TileRight::Shape>::value;
    constexpr uint64_t shapeSizeC = Std::tuple_size<typename TileAcc::Shape>::value;
    static_assert((shapeSizeA == SHAPE_DIM2 || shapeSizeA == SHAPE_DIM3 || shapeSizeA == SHAPE_DIM4) &&
                      (shapeSizeB == SHAPE_DIM2 || shapeSizeB == SHAPE_DIM3 || shapeSizeB == SHAPE_DIM4) &&
                      (shapeSizeC == SHAPE_DIM2 || shapeSizeC == SHAPE_DIM3 || shapeSizeC == SHAPE_DIM4),
                  "[Matmul ERROR]: Shape dim size should be 2, 3 or 4");
    TMatmulImpl<transMode, kAlignFlag>(c, a, b, bias);
}

// Copy data from L0C to DDR with quantization ability
template <typename config, typename Coord, typename GlobalData, typename TileData, typename FpTileData>
TILEOP void TStore(GlobalData& dst, TileData& src, FpTileData& fixbuf, const Coord& coord, const int64_t& curH,
                   const int64_t& curW, uint64_t scaleValue = 0)
{
    if (!CheckShapeValid(dst, src)) {
        return;
    }
    constexpr uint64_t shapeSize = Std::tuple_size<typename GlobalData::Shape>::value;
    static_assert((shapeSize == SHAPE_DIM2 || shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4) &&
                      Std::tuple_size<Coord>::value == shapeSize,
                  "shape size should be 2, 3 or 4 Dim and match Coord size");
    int64_t offset0 = TileOp::GetTupleElement<Coord, shapeSize - SHAPE_DIM2, shapeSize, 0>(coord);
    int64_t offset1 = TileOp::GetTupleElement<Coord, shapeSize - 1, shapeSize, 0>(coord);
    int64_t dstBatchOffset = GetBatchDimsOffset(dst, coord);
    if constexpr (TileData::FORMAT == Hardware::L0C && GlobalData::FORMAT == Hardware::GM) {
        if constexpr (config::kMode == CopyOutMode::NZ2ND) {
            TStoreNZ2ND<config>(dst, src, fixbuf, offset0, offset1, dstBatchOffset, scaleValue);
        } else {
            TStoreNZ2NZ<config>(dst, src, fixbuf, offset0, offset1, dstBatchOffset, curH, curW, scaleValue);
        }
    }
}

// L1 -> GM: LiteNPU 侧 L1 驻留 cube 输出（kirin9050 无 L0C）直接 TSTORE(Mat) NZ2ND 落盘；
// A2/A3 等其余架构保持 L1 spill 兜底路径（deepseek model only）。
template <typename config, typename Coord, typename GlobalData, typename TileData>
TILEOP void TStore(GlobalData& dst, TileData& src, const Coord& coord)
{
#if defined(__LITE_NPU)
    if constexpr (TileData::FORMAT == Hardware::L1 && GlobalData::FORMAT == Hardware::GM) {
        constexpr uint64_t shapeSize = Std::tuple_size<typename TileData::Shape>::value;
        static_assert((shapeSize == SHAPE_DIM2 || shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4) &&
                          Std::tuple_size<Coord>::value == shapeSize,
                      "L1->GM store shape size should be 2, 3 or 4 Dim and match Coord size.");
        int64_t offset0 = TileOp::GetTupleElement<Coord, DIM_1ST, SHAPE_DIM2, 0>(coord);
        int64_t offset1 = TileOp::GetTupleElement<Coord, DIM_2ND, SHAPE_DIM2, 0>(coord);
        // 末两维之外是batch维： 4D [n, c, h, w]时 offset0/1 只覆盖h, w. 需要加 batch 偏移
        // 否则不同batch写入同一GM位置
        int64_t batchOffset = GetBatchDimsOffset(dst, coord);
        TStoreL1MatNz2Nd<config, GlobalData, TileData>(dst, src, offset0, offset1, batchOffset);
    } else {
        TStoreL1SpillImpl<config>(dst, src, coord);
    }
#else
    TStoreL1SpillImpl<config>(dst, src, coord);
#endif
}

template <int64_t blockSize, typename TileData, typename GlobalData, typename BlockT, typename OffsetT,
          typename SrcCoord, typename OffsetCoord, typename BlockCoord>
TILEOP void TGatherInL1(TileData dst, GlobalData src, BlockT block, OffsetT offset, SrcCoord srcCoord,
                        OffsetCoord offsetCoord, BlockCoord blockCoord)
{
    if (!CheckShapeValid(dst, src)) {
        return;
    }
    TGatherInL1Impl<blockSize>(dst, src, block, offset, srcCoord, offsetCoord, blockCoord);
}

// Copy data from L0C to DDR with quantization ability
// gShape0~gShape3 为 4D GM 布局 [d0, d1, d2, d3]，右对齐：矩阵维为最后两维（gShape2 * gShape3），
// 前导为 batch 维，低维场景前导补 0 占位；coord 维度与 GlobalTensor Shape 一致（2D/3D/4D），
// 尾部两维为矩阵内偏移，前导分量按 gShape 折叠为 batch 偏移
template <typename config, typename Coord, typename GlobalTensor, typename TileTensor, typename FpTileTensor>
TILEOP void TReshapeStore(GlobalTensor& dst, TileTensor& src, FpTileTensor& fixbuf, const Coord& coord,
                          const int64_t& gShape0, const int64_t& gShape1, const int64_t& gShape2,
                          const int64_t& gShape3, uint64_t scaleValue = 0)
{
    if (!CheckShapeValid(dst, src)) {
        return;
    }
    constexpr uint64_t shapeSize = Std::tuple_size<typename GlobalTensor::Shape>::value;
    static_assert((shapeSize == SHAPE_DIM2 || shapeSize == SHAPE_DIM3 || shapeSize == SHAPE_DIM4) &&
                      Std::tuple_size<Coord>::value == shapeSize,
                  "[TReshapeStore Error]: shape size should be 2, 3 or 4 Dim and match Coord size");
    static_assert(config::kMode == CopyOutMode::NZ2ND, "OutPut format only support NZ2ND when using ReshapeCopyout.");
    int64_t offset0 = TileOp::GetTupleElement<Coord, shapeSize - SHAPE_DIM2, shapeSize, 0>(coord);
    int64_t offset1 = TileOp::GetTupleElement<Coord, shapeSize - 1, shapeSize, 0>(coord);
    // batch 维按 reshape 目标布局（gShape）折叠偏移，而非 GM 原 Stride
    int64_t batchOffset = 0;
    if constexpr (shapeSize == SHAPE_DIM3) {
        batchOffset = TileOp::GetTupleElement<Coord, 0, SHAPE_DIM3, 0>(coord) * gShape2 * gShape3;
    } else if constexpr (shapeSize == SHAPE_DIM4) {
        batchOffset = TileOp::GetTupleElement<Coord, 0, SHAPE_DIM4, 0>(coord) * gShape1 * gShape2 * gShape3 +
                      TileOp::GetTupleElement<Coord, 1, SHAPE_DIM4, 0>(coord) * gShape2 * gShape3;
    }
    if constexpr (TileTensor::FORMAT == Hardware::L0C && GlobalTensor::FORMAT == Hardware::GM) {
        if constexpr (config::kMode == CopyOutMode::NZ2ND) {
            TReshapeStoreNZ2ND<config>(dst, src, fixbuf, offset0, offset1, gShape2, gShape3, scaleValue, batchOffset);
        }
    }
}

#endif // TILEOP_TILE_OPERATOR_CUBE_PTO__H
