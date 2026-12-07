/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file compare.cpp
 * \brief
 */

#include "binary.h"
#include "tensor_transformation.h"
#include "interface/utils/operator_tracer.h"
#include "passes/pass_utils/graph_utils.h"
#include "tilefwk/error_code.h"
#include "interface/configs/config_manager.h"

namespace npu::tile_fwk {

struct CompareTileSteps {
    int64_t outputStep;
    int64_t inputStep;
    int32_t inputScale;
};

static CompareTileSteps GetCompareTileSteps(int64_t tileSize, size_t dim, size_t rank, OutType mode)
{
    if (mode == OutType::BIT && dim == rank - 1) {
        const auto step = std::max<int64_t>(tileSize / NUM_VALUE_8, 1);
        return {step, step * NUM_VALUE_8, NUM_VALUE_8};
    }
    return {tileSize, tileSize, 1};
}

static LogicalTensorPtr CreateCompareTileScratch(Function& function, size_t elementSize, size_t inputCount)
{
    constexpr int64_t COUNT_MODE_CHUNK_BYTES = 4096;
    constexpr size_t ALIGN_SIZE = NUM_VALUE_32;
    const int64_t elementsPerChunk = COUNT_MODE_CHUNK_BYTES / elementSize;
    const int64_t maskBytes = (elementsPerChunk + NUM_VALUE_7) / NUM_VALUE_8;
    const size_t alignedMaskBytes = ((maskBytes + ALIGN_SIZE - 1) / ALIGN_SIZE) * ALIGN_SIZE;
    const size_t arrayBytes = elementsPerChunk * elementSize;
    const size_t alignedArrayBytes = ((arrayBytes + ALIGN_SIZE - 1) / ALIGN_SIZE) * ALIGN_SIZE;
    const size_t totalBytes = alignedMaskBytes + NUM_VALUE_3 * alignedArrayBytes + ALIGN_SIZE * inputCount;
    Shape tmpShape{static_cast<int64_t>(totalBytes)};
    return std::make_shared<LogicalTensor>(function, DT_UINT8, tmpShape);
}

static void SetCompareTileAttributes(Operation& op, size_t inputCount, OpType operation, OutType mode)
{
    std::vector<bool> dimMap(inputCount, true);
    op.SetAttr(OpAttributeKey::rowPad, dimMap);
    op.SetAttribute(OP_ATTR_PREFIX + "cmp_operation", static_cast<int64_t>(operation));
    op.SetAttribute(OP_ATTR_PREFIX + "cmp_mode", static_cast<int64_t>(mode));
}

static void EmitCompareTileOperation(Function& function, const Input& input1, const Input& input2,
                                     const LogicalTensorPtr& result, const TileInfo& resultTileInfo, OpType operation,
                                     OutType mode)
{
    auto inputTile1 = input1.tensor.GetStorage()->View(function, input1.tileInfo.shape, input1.tileInfo.offset);
    auto inputTile2 = input2.tensor.GetStorage()->View(function, input2.tileInfo.shape, input2.tileInfo.offset);
    auto resultTile = result->View(function, resultTileInfo.shape, resultTileInfo.offset);
    const size_t elementSize = BytesOf(input1.tensor.GetDataType());
    CHECK(VectorErrorCode::ERR_RUNTIME_LOGIC, elementSize != 0) << "Element size cannot be zero.";
    const auto scratch = CreateCompareTileScratch(function, elementSize, NUM_VALUE_2);
    auto& op = function.AddOperation(Opcode::OP_CMP, {inputTile1, inputTile2}, {resultTile, scratch});
    SetCompareTileAttributes(op, NUM_VALUE_2, operation, mode);
}

void TiledCompareOperationImpl(Function& function, const TileShape& tileShape, size_t cur, Input& input1, Input& input2,
                               const LogicalTensorPtr& result, TileInfo& resultTileInfo, OpType operation, OutType mode)
{
    if (cur == result->shape.size()) {
        EmitCompareTileOperation(function, input1, input2, result, resultTileInfo, operation, mode);
        return;
    }

    const auto steps = GetCompareTileSteps(tileShape.GetVecTile()[cur], cur, result->shape.size(), mode);
    for (int i = 0; i < result->shape[cur]; i += steps.outputStep) {
        resultTileInfo.offset[cur] = i;
        resultTileInfo.shape[cur] = std::min(result->shape[cur] - i, steps.outputStep);
        input1.tileInfo.offset[cur] = (i * steps.inputScale) % input1.tensor.GetShape()[cur];
        input1.tileInfo.shape[cur] = std::min(input1.tensor.GetShape()[cur] - input1.tileInfo.offset[cur],
                                              steps.inputStep);
        input2.tileInfo.offset[cur] = (i * steps.inputScale) % input2.tensor.GetShape()[cur];
        input2.tileInfo.shape[cur] = std::min(input2.tensor.GetShape()[cur] - input2.tileInfo.offset[cur],
                                              steps.inputStep);
        TiledCompareOperationImpl(function, tileShape, cur + 1, input1, input2, result, resultTileInfo, operation,
                                  mode);
    }
}

void TiledCompareOperation(Function& function, const TileShape& tileShape, LogicalTensorPtr operand1,
                           LogicalTensorPtr operand2, const LogicalTensorPtr& result, OpType operation, OutType mode)
{
    auto broadcastOperand = [&](LogicalTensorPtr& operand, LogicalTensorPtr& other) {
        auto dstShape = result->shape;
        if (mode == OutType::BIT) {
            dstShape[dstShape.size() - 1] *= NUM_VALUE_8;
        }
        if (operand->shape == dstShape) {
            return;
        }
        auto expanded = std::make_shared<LogicalTensor>(function, operand->Datatype(), dstShape);
        Expand(function, tileShape, operand, {other}, expanded);
        operand = expanded;
    };
    broadcastOperand(operand1, operand2);
    broadcastOperand(operand2, operand1);

    TileInfo tileInfo1(result->shape.size(), result->offset.size());
    TileInfo tileInfo2(result->shape.size(), result->offset.size());
    TileInfo resultTileInfo(result->shape.size(), result->offset.size());
    auto input1 = Input{operand1, tileInfo1};
    auto input2 = Input{operand2, tileInfo2};

    TiledCompareOperationImpl(function, tileShape, 0, input1, input2, result, resultTileInfo, operation, mode);
}

LogicalTensorPtr TensorCompareOperation(Function& function, const Tensor& self, const Tensor& other, OpType operation,
                                        OutType mode)
{
    auto operandT1 = self.GetStorage();
    auto operandT2 = other.GetStorage();
    if (operandT1->shape.size() != operandT2->shape.size()) {
        std::vector<int> broadCastShape = GetBroadCastShape(operandT1, operandT2);
        operandT1 = BinaryOperationBroadCast(operandT1, broadCastShape);
        operandT2 = BinaryOperationBroadCast(operandT2, broadCastShape);
    }
    std::vector<SymbolicScalar> resultValidShape;
    std::vector<int64_t> resultShape = BinaryOperationResultShape(operandT1, operandT2);
    if (!operandT1->GetDynValidShape().empty() && !operandT2->GetDynValidShape().empty()) {
        for (size_t i = 0; i < resultShape.size(); ++i) {
            if (resultShape[i] == operandT1->shape[i]) {
                resultValidShape.push_back(operandT1->GetDynValidShape()[i]);
            } else {
                resultValidShape.push_back(operandT2->GetDynValidShape()[i]);
            }
        }
    }
    auto resultType = DT_BOOL;
    if (mode == OutType::BIT) {
        resultType = DT_UINT8;
        CHECK(VectorErrorCode::ERR_CONFIG_ALIGNMENT, resultShape.empty() || resultShape.back() % NUM_VALUE_8 == 0)
            << "Tensor comparison: Last dimension must be divisible by 8 in BIT mode, but got " << resultShape.back();
        if (!resultShape.empty()) {
            resultShape.back() /= NUM_VALUE_8;
            if (!resultValidShape.empty()) {
                resultValidShape.back() = resultValidShape.back() / NUM_VALUE_8;
            }
        }
    }
    auto result = std::make_shared<LogicalTensor>(function, resultType, resultShape, resultValidShape);
    auto& op = function.AddOperation(Opcode::OP_CMP, {operandT1, operandT2}, {result});
    std::vector<bool> dimMap({true, true});
    op.SetAttr(OpAttributeKey::rowPad, dimMap);
    op.SetAttribute(OP_ATTR_PREFIX + "cmp_operation", static_cast<int64_t>(operation));
    op.SetAttribute(OP_ATTR_PREFIX + "cmp_mode", static_cast<int64_t>(mode));
    return result;
}

LogicalTensorPtr TensorCompareOperationScalar(Function& function, const Tensor& operand1, const Element& value,
                                              OpType operation, OutType mode)
{
    DECLARE_TRACER();
    auto operandT1 = operand1.GetStorage();
    std::vector<int64_t> resultShape = operandT1->shape;
    std::vector<SymbolicScalar> resultValidShape = operandT1->GetDynValidShape();
    DataType resultType = DT_BOOL;
    if (mode == OutType::BIT) {
        resultType = DT_UINT8;
        if (!resultShape.empty()) {
            int64_t lastDim = resultShape.back();
            CHECK(VectorErrorCode::ERR_CONFIG_ALIGNMENT, lastDim % NUM_VALUE_8 == 0)
                << "Scalar comparison: Last dimension must be divisible by 8 in BIT mode, but got " << lastDim;
            resultShape.back() = lastDim / NUM_VALUE_8;
            if (!resultValidShape.empty()) {
                auto& lastSymDim = resultValidShape.back();
                resultValidShape.back() = lastSymDim / NUM_VALUE_8;
            }
        }
    }
    auto result = std::make_shared<LogicalTensor>(function, resultType, resultShape, resultValidShape);
    auto& op = function.AddOperation(Opcode::OP_CMPS, {operandT1}, {result});
    std::vector<bool> dimMap({true});
    op.SetAttr(OpAttributeKey::rowPad, dimMap);
    op.SetAttribute(OpAttributeKey::scalar, value);
    op.SetAttribute(OP_ATTR_PREFIX + "cmp_operation", static_cast<int64_t>(operation));
    op.SetAttribute(OP_ATTR_PREFIX + "cmp_mode", static_cast<int64_t>(mode));

    return result;
}

LogicalTensorPtr TensorCompareOperationScalar(Function& function, const Element& value, const Tensor& operand1,
                                              OpType operation, OutType mode)
{
    switch (operation) {
        case OpType::LT:
            operation = OpType::GT;
            break;
        case OpType::GT:
            operation = OpType::LT;
            break;
        case OpType::LE:
            operation = OpType::GE;
            break;
        case OpType::GE:
            operation = OpType::LE;
            break;
        default:
            break;
    }
    Element converted_value = value;

    return TensorCompareOperationScalar(function, operand1, converted_value, operation, mode);
}

static void EmitScalarCompareTileOperation(Function& function, const Input& input, const Element& scalar,
                                           const LogicalTensorPtr& result, const TileInfo& resultTileInfo,
                                           OpType operation, OutType mode)
{
    auto inputTile = input.tensor.GetStorage()->View(function, input.tileInfo.shape, input.tileInfo.offset);
    auto resultTile = result->View(function, resultTileInfo.shape, resultTileInfo.offset);
    const size_t elementSize = BytesOf(input.tensor.GetDataType());
    CHECK(VectorErrorCode::ERR_RUNTIME_LOGIC, elementSize != 0)
        << "Scalar comparison tiling: Element size cannot be zero.";
    const auto scratch = CreateCompareTileScratch(function, elementSize, 1);
    auto& op = function.AddOperation(Opcode::OP_CMPS, {inputTile}, {resultTile, scratch});
    SetCompareTileAttributes(op, 1, operation, mode);
    op.SetAttribute(OpAttributeKey::scalar, scalar);
}

void TiledCmpsOperationImpl(Function& function, const TileShape& tileShape, size_t cur, Input& input,
                            const Element& scalar, const LogicalTensorPtr& result, TileInfo& resultTileInfo,
                            OpType operation, OutType mode)
{
    if (cur == result->shape.size()) {
        EmitScalarCompareTileOperation(function, input, scalar, result, resultTileInfo, operation, mode);
        return;
    }

    const auto steps = GetCompareTileSteps(tileShape.GetVecTile()[cur], cur, result->shape.size(), mode);
    for (int i = 0; i < result->shape[cur]; i += steps.outputStep) {
        resultTileInfo.offset[cur] = i;
        resultTileInfo.shape[cur] = std::min(result->shape[cur] - i, steps.outputStep);
        input.tileInfo.offset[cur] = (static_cast<int64_t>(i) * steps.inputScale) % input.tensor.GetShape()[cur];
        input.tileInfo.shape[cur] = std::min(input.tensor.GetShape()[cur] - input.tileInfo.offset[cur],
                                             steps.inputStep);
        TiledCmpsOperationImpl(function, tileShape, cur + 1, input, scalar, result, resultTileInfo, operation, mode);
    }
}

void TiledCmpsOperation(Function& function, const TileShape& tileShape, LogicalTensorPtr operand, const Element& scalar,
                        const LogicalTensorPtr& result, OpType operation, OutType mode)
{
    TileInfo tileInfo(result->shape.size(), result->offset.size());
    TileInfo resultTileInfo(result->shape.size(), result->offset.size());
    auto input = Input{operand, tileInfo};
    TiledCmpsOperationImpl(function, tileShape, 0, input, scalar, result, resultTileInfo, operation, mode);
}

Tensor Compare(const Tensor& self, const Tensor& other, OpType op, OutType mode)
{
    DECLARE_TRACER();
    CheckVectorOperand(self.GetStorage(), "Compare");
    CheckVectorOperand(other.GetStorage(), "Compare");

    const auto& combinations = ConfigManager::Instance().GetOpSupportedInputDtypes(Opcode::OP_CMP);
    CheckTensorDataTypeCombination({self.GetDataType(), other.GetDataType()}, combinations, "COMPARE");
    CheckBinaryInputTensors(self.GetStorage(), other.GetStorage(), "COMPARE");
    RETURN_CALL(CompareOperation, *Program::GetInstance().GetCurrentFunction(), self, other, op, mode);
}

Tensor Compare(const Tensor& self, const Element& other, OpType op, OutType mode)
{
    DECLARE_TRACER();
    CheckVectorOperand(self.GetStorage(), "Compare");

    const auto& combinations = ConfigManager::Instance().GetOpSupportedInputDtypes(Opcode::OP_CMPS);
    CheckTensorDataTypeCombination({self.GetDataType()}, combinations, "COMPARE");
    CheckTensorDimRange(self.GetStorage(), 1, NUM_VALUE_4, "COMPARE");
    RETURN_CALL(CompareOperationScalar, *Program::GetInstance().GetCurrentFunction(), self, other, op, mode);
}

Tensor Compare(const Element& self, const Tensor& other, OpType op, OutType mode)
{
    DECLARE_TRACER();
    CheckVectorOperand(other.GetStorage(), "Compare");

    const auto& combinations = ConfigManager::Instance().GetOpSupportedInputDtypes(Opcode::OP_CMPS);
    CheckTensorDataTypeCombination({other.GetDataType()}, combinations, "COMPARE");
    CheckTensorDimRange(other.GetStorage(), 1, NUM_VALUE_4, "COMPARE");
    RETURN_CALL(CompareOperationScalar, *Program::GetInstance().GetCurrentFunction(), self, other, op, mode);
}

void CompareOperationTileFunc(Function& function, const TileShape& tileShape,
                              const std::vector<LogicalTensorPtr>& iOperand,
                              const std::vector<LogicalTensorPtr>& oOperand, const Operation& op)
{
    BinaryOperationOperandCheck(iOperand, oOperand);
    auto operation = static_cast<OpType>(op.GetIntAttribute(OP_ATTR_PREFIX + "cmp_operation"));
    auto mode = static_cast<OutType>(op.GetIntAttribute(OP_ATTR_PREFIX + "cmp_mode"));
    TiledCompareOperation(function, tileShape, iOperand[0], iOperand[1], oOperand[0], operation, mode);
}

void CmpsOperationTileFunc(Function& function, const TileShape& tileShape,
                           const std::vector<LogicalTensorPtr>& iOperand, const std::vector<LogicalTensorPtr>& oOperand,
                           const Operation& op)
{
    auto operation = static_cast<OpType>(op.GetIntAttribute(OP_ATTR_PREFIX + "cmp_operation"));
    auto mode = static_cast<OutType>(op.GetIntAttribute(OP_ATTR_PREFIX + "cmp_mode"));
    TiledCmpsOperation(function, tileShape, iOperand[0], op.GetElementAttribute(OpAttributeKey::scalar), oOperand[0],
                       operation, mode);
}

REGISTER_OPERATION_TILED_FUNC(OP_CMP, Opcode::OP_CMP, CompareOperationTileFunc);
REGISTER_OPERATION_TILED_FUNC(OP_CMPS, Opcode::OP_CMPS, CmpsOperationTileFunc);

} // namespace npu::tile_fwk
