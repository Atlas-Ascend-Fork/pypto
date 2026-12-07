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
 * \file binary_tiled.h
 * \brief
 */
#pragma once

#include "tilefwk/data_type.h"
#include "binary.h"
#include "tensor_transformation.h"
#include "interface/configs/config_manager.h"
#include "tilefwk/error_code.h"
#include "passes/tile_graph_pass/graph_constraint/axis_combine.h"

namespace npu::tile_fwk {

inline Shape GetAlignedBinaryTileScratchShape(const Shape& resultShape, DataType dtype)
{
    auto tmpShape = resultShape;
    auto alignSize = BLOCK_SIZE / BytesOf(dtype);
    tmpShape.back() = AlignUp(tmpShape.back(), alignSize);
    return tmpShape;
}

inline LogicalTensorPtr CreatePowTileScratch(Function& function, DataType dtype, const Shape& resultShape)
{
    auto tmpShape = GetAlignedBinaryTileScratchShape(resultShape, dtype);
    if (dtype == DT_FP32 && Platform::Instance().GetSoc().GetNPUArch() == NPUArch::DAV_2201) {
        auto alignedLast = tmpShape.back();
        auto maskColsFloat = AlignUp((alignedLast + NUM_VALUE_8 - 1) / NUM_VALUE_8, BLOCK_SIZE) / BytesOf(dtype);
        tmpShape.back() = NUM_VALUE_2 * alignedLast + NUM_VALUE_3 * maskColsFloat;
    }
    return std::make_shared<LogicalTensor>(function, dtype, tmpShape);
}

inline LogicalTensorPtr CreateFloorDivTileScratch(Function& function, DataType dtype, const Shape& resultShape)
{
    auto tmpShape = GetFloorDivTmpShape(resultShape, dtype);
    auto tmpType = dtype == DT_INT64 ? DT_INT64 : DT_FP32;
    return std::make_shared<LogicalTensor>(function, tmpType, tmpShape);
}

inline LogicalTensorPtr CreateAtan2TileScratch(Function& function, DataType dtype, const Shape& resultShape)
{
    auto tmpShape = resultShape;
    auto alignSize = BLOCK_SIZE / BytesOf(dtype);
    tmpShape.back() = AlignUp(tmpShape.back(), alignSize) * NUM_VALUE_4 * BytesOf(DT_FP32);
    std::vector<SymbolicScalar> tmpValidShape;
    for (auto dim : tmpShape) {
        tmpValidShape.emplace_back(dim);
    }
    return std::make_shared<LogicalTensor>(function, DT_UINT8, tmpShape, tmpValidShape);
}

inline LogicalTensorPtr CreateGcdTileScratch(Function& function, const TileShape& tileShape, size_t resultRank)
{
    auto vecTile = tileShape.GetVecTile().tile;
    int64_t tileW = vecTile.empty() ? 1 : vecTile.back();
    int64_t tileH = vecTile.size() > 1 ? vecTile[vecTile.size() - NUM_VALUE_2] : 1;
    int64_t tileFootprint = tileH * tileW;
    int64_t maskCols = ((tileW + NUM_VALUE_7) / NUM_VALUE_8 + NUM_VALUE_31) / BLOCK_SIZE * BLOCK_SIZE;
    int64_t intermediateBytes = (NUM_VALUE_6 * tileFootprint * BytesOf(DT_INT32)) +
                                (NUM_VALUE_2 * tileFootprint * BytesOf(DT_FP32)) + NUM_VALUE_4 * tileH * maskCols +
                                GCD_TSEL_TMP_BYTES;
    Shape tmpShape(resultRank, 1);
    tmpShape.back() = intermediateBytes;
    return std::make_shared<LogicalTensor>(function, DT_UINT8, tmpShape);
}

inline LogicalTensorPtr CreateBinaryTileScratch(Function& function, const TileShape& tileShape, Opcode opcode,
                                                const LogicalTensorPtr& resultTile, size_t shapeSize, bool useGcdSimt,
                                                int64_t precisionType)
{
    switch (opcode) {
        case Opcode::OP_BITWISEXOR:
        case Opcode::OP_COPYSIGN: {
            auto dtype = resultTile->Datatype();
            auto tmpShape = GetAlignedBinaryTileScratchShape(resultTile->shape, dtype);
            return std::make_shared<LogicalTensor>(function, dtype, tmpShape);
        }
        case Opcode::OP_POW:
            return CreatePowTileScratch(function, resultTile->Datatype(), resultTile->shape);
        case Opcode::OP_FLOORDIV:
            return CreateFloorDivTileScratch(function, resultTile->Datatype(), resultTile->shape);
        case Opcode::OP_REM: {
            int64_t tmpCols = GetRemainderTmpCols(resultTile->shape[shapeSize - 1], resultTile->Datatype(), opcode,
                                                  precisionType);
            Shape tmpShape{1, tmpCols};
            return std::make_shared<LogicalTensor>(function, resultTile->Datatype(), tmpShape);
        }
        case Opcode::OP_ATAN2:
            return CreateAtan2TileScratch(function, resultTile->Datatype(), resultTile->shape);
        case Opcode::OP_GCD:
            return useGcdSimt ? nullptr : CreateGcdTileScratch(function, tileShape, resultTile->shape.size());
        default:
            return nullptr;
    }
}

inline void SetBrcOperandAttribute(Operation& op, const LogicalTensorPtr& operand1, const LogicalTensorPtr& operand2,
                                   size_t shapeSize)
{
    std::vector<int64_t> brcOperand(shapeSize, 0);
    size_t brcAxesCount = 0;
    for (size_t i = 0; i < shapeSize; i++) {
        brcOperand[i] = BrcAxisBinaryOp(operand1, operand2, i);
        if (brcOperand[i] != 0) {
            brcAxesCount++;
        }
    }
    if (brcAxesCount > 0) {
        if (brcOperand[shapeSize - 1] != 0 && brcAxesCount >= NUM_VALUE_2) {
            op.SetAttribute(OpAttributeKey::excludeBufferReuse, true);
        }
        op.SetAttribute(OpAttributeKey::brcOperand, brcOperand);
    }
}

inline void SetPowRowPadAttribute(Operation& op, const LogicalTensorPtr& result)
{
    if (result->Datatype() == DT_FP32 && Platform::Instance().GetSoc().GetNPUArch() == NPUArch::DAV_2201) {
        std::vector<bool> dimMap(op.iOperand.size(), true);
        op.SetAttr(OpAttributeKey::rowPad, dimMap);
    }
}

inline Operation& AddBinaryTileOp(Function& function, Opcode opcode, LogicalTensors inputs, LogicalTensors outputs)
{
    switch (opcode) {
        case Opcode::OP_MAXIMUM:
        case Opcode::OP_MINIMUM:
            return AddNanSmallOperation(function, opcode, std::move(inputs), std::move(outputs));
        default:
            return function.AddOperation(opcode, std::move(inputs), outputs);
    }
}

inline void EmitBinaryTileOperation(Function& function, const TileShape& tileShape, Opcode opcode,
                                    const LogicalInput& input1, const LogicalInput& input2,
                                    const LogicalTensorPtr& result, const TileInfo& resultTileInfo, size_t shapeSize,
                                    int64_t precisionType)
{
    auto inputTile1 = input1.tensor->View(function, input1.tileInfo.shape, input1.tileInfo.offset);
    auto inputTile2 = input2.tensor->View(function, input2.tileInfo.shape, input2.tileInfo.offset);
    auto resultTile = result->View(function, resultTileInfo.shape, resultTileInfo.offset);
    const bool useGcdSimt = opcode == Opcode::OP_GCD && IsVectorOpSimtEnabled(Opcode::OP_GCD);
    auto scratch = CreateBinaryTileScratch(function, tileShape, opcode, resultTile, shapeSize, useGcdSimt,
                                           precisionType);
    auto outputs = scratch != nullptr ? LogicalTensors{resultTile, scratch} : LogicalTensors{resultTile};
    auto& op = AddBinaryTileOp(function, opcode, {inputTile1, inputTile2}, std::move(outputs));
    if (useGcdSimt) {
        op.SetAttribute(OP_ATTR_PREFIX + "requires_simt", true);
    }
    SetBrcOperandAttribute(op, input1.tensor, input2.tensor, shapeSize);
    switch (opcode) {
        case Opcode::OP_POW:
            SetPowRowPadAttribute(op, result);
            [[fallthrough]];
        case Opcode::OP_DIV:
        case Opcode::OP_MOD:
        case Opcode::OP_REM:
            op.SetAttribute(OpAttributeKey::precisionType, precisionType);
            break;
        default:
            break;
    }
}

template <BinaryOpType T>
void TiledBinaryOperation(Function& function, const TileShape& tileShape, size_t cur, LogicalInput& input1,
                          LogicalInput& input2, const LogicalTensorPtr& result, TileInfo& resultTileInfo,
                          int64_t precisionType)
{
    size_t shapeSize = input1.tensor->GetShape().size();
    if (cur == shapeSize) {
        EmitBinaryTileOperation(function, tileShape, GetBinaryOpNameCode<T>(), input1, input2, result, resultTileInfo,
                                shapeSize, precisionType);
        return;
    }
    auto& vecTile = tileShape.GetVecTile();
    for (int i = 0; i < result->shape[cur]; i += vecTile[cur]) {
        resultTileInfo.offset[cur] = i;
        resultTileInfo.shape[cur] = std::min(result->shape[cur] - resultTileInfo.offset[cur], vecTile[cur]);
        input1.tileInfo.offset[cur] = i % input1.tensor->GetShape()[cur];
        input1.tileInfo.shape[cur] = std::min(input1.tensor->GetShape()[cur] - input1.tileInfo.offset[cur],
                                              vecTile[cur]);
        input2.tileInfo.offset[cur] = i % input2.tensor->GetShape()[cur];
        input2.tileInfo.shape[cur] = std::min(input2.tensor->GetShape()[cur] - input2.tileInfo.offset[cur],
                                              vecTile[cur]);
        TiledBinaryOperation<T>(function, tileShape, cur + 1, input1, input2, result, resultTileInfo, precisionType);
    }
}

// Determine the target shape for expand before tileop
template <BinaryOpType T>
std::pair<std::vector<int64_t>, std::vector<int64_t>> GetBrcExpandShape(Function& function, LogicalTensorPtr operand1,
                                                                        LogicalTensorPtr operand2,
                                                                        LogicalTensorPtr result)
{
    auto operand1Shape = result->shape;
    auto operand2Shape = result->shape;
    size_t shapeSize = result->shape.size();

    bool isInWhiteList = SUPPORT_BRC_INLINE.count(GetBinaryOpNameCode<T>());
    bool isCombineAxisEnabled = function.paramConfigs_.combineAxis && isInWhiteList;
    if (isInWhiteList) {
        // Outer axis: handled by tileop loop with stride control, keep operand shape.
        if (shapeSize > NUM_VALUE_2) {
            for (size_t i = 0; i < shapeSize - NUM_VALUE_2; i++) {
                operand1Shape[i] = operand1->shape[i];
                operand2Shape[i] = operand2->shape[i];
            }
        }
        // The 2nd last axis: skip expand, brcinline
        if (shapeSize > 1) {
            operand1Shape[shapeSize - NUM_VALUE_2] = operand1->shape[shapeSize - NUM_VALUE_2];
            operand2Shape[shapeSize - NUM_VALUE_2] = operand2->shape[shapeSize - NUM_VALUE_2];
        }
        // The last axis: brcinline when combineAxis is enabled
        if (shapeSize > 0 && isCombineAxisEnabled) {
            operand1Shape[shapeSize - 1] = operand1->shape[shapeSize - 1];
            operand2Shape[shapeSize - 1] = operand2->shape[shapeSize - 1];
        }
    }
    return {operand1Shape, operand2Shape};
}

template <BinaryOpType T>
void TiledBinaryOperation(Function& function, const TileShape& tileShape, LogicalTensorPtr operand1,
                          LogicalTensorPtr operand2, const LogicalTensorPtr& result, int64_t precisionType)
{
    CheckBinOpOperandsValid(operand1, operand2);
    auto [dstShape1, dstShape2] = GetBrcExpandShape<T>(function, operand1, operand2, result);
    BroadcastOperandTensor(operand1, operand2, result, function, tileShape, dstShape1);
    BroadcastOperandTensor(operand2, operand1, result, function, tileShape, dstShape2);

    TileInfo tileInfo1(operand1->shape.size(), operand1->offset.size());
    TileInfo tileInfo2(operand2->shape.size(), operand2->offset.size());
    TileInfo resultTileInfo(result->shape.size(), result->offset.size());
    auto input1 = LogicalInput{operand1, tileInfo1};
    auto input2 = LogicalInput{operand2, tileInfo2};
    TiledBinaryOperation<T>(function, tileShape, 0, input1, input2, result, resultTileInfo, precisionType);
}

template <BinaryOpType T>
void BinaryOperationTileFunc(Function& function, const TileShape& tileShape,
                             const std::vector<LogicalTensorPtr>& iOperand,
                             const std::vector<LogicalTensorPtr>& oOperand, [[maybe_unused]] const Operation& op)
{
    BinaryOperationOperandCheck(iOperand, oOperand);
    int64_t precisionType = static_cast<int64_t>(PrecisionType::INTRINSIC);
    if constexpr (T == BinaryOpType::DIV || T == BinaryOpType::MOD || T == BinaryOpType::POW ||
                  T == BinaryOpType::REM) {
        precisionType = GetOperationPrecisionType(op);
    }
    TiledBinaryOperation<T>(function, tileShape, iOperand[0], iOperand[1], oOperand[0], precisionType);
}

} // namespace npu::tile_fwk
