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
 * \file unary.h
 * \brief
 */

#pragma once
#include <array>
#include <cstddef>
#include <string>
#include "interface/utils/common.h"
#include "interface/operation/opcode.h"
#include "interface/operation/operation_common.h"
#include "interface/function/function.h"
#include "interface/program/tilefwk_program.h"
#include "interface/configs/config_manager.h"

namespace npu::tile_fwk {

constexpr int64_t GCD_TSEL_TMP_BYTES = NUM_VALUE_8 * BLOCK_SIZE + NUM_VALUE_64;

inline Shape GetFloorDivTmpShape(Shape shape, DataType dtype)
{
    constexpr int64_t planeCount = 6;
    shape.back() = AlignUp(shape.back(), BLOCK_SIZE / BytesOf(dtype));
    if (dtype == DT_INT32 && Platform::Instance().GetSoc().GetNPUArch() == NPUArch::DAV_2201) {
        // TCMPS reads a whole repeat from plane 2, even for the smallest tile.
        constexpr int64_t comparePlane = 2;
        const int64_t minCols = REPEAT_BYTE / ((planeCount - comparePlane) * BytesOf(dtype));
        shape.back() = std::max(shape.back(), minCols);
    }
    shape.front() *= planeCount;
    return shape;
}

enum class BinaryOpType {
    ADD,
    SUB,
    MUL,
    DIV,
    MAX,
    MIN,
    POW,
    ADD_BRC,
    SUB_BRC,
    MUL_BRC,
    DIV_BRC,
    MAX_BRC,
    MIN_BRC,
    MOD_BRC,
    S_ADD,
    S_SUB,
    S_MUL,
    S_DIV,
    S_MAX,
    S_MIN,
    MAXIMUM,
    MINIMUM,
    LRELU,
    ATAN2,
    CMP,
    MOD,
    REM,
    REMR,
    BITWISEAND,
    BITWISEOR,
    BITWISEXOR,
    EXPANDEXPDIF,
    COPYSIGN,
    GCD,
    FLOORDIV,
};

inline constexpr auto BINARY_OP_NAMES = [] {
    std::array<const char*, static_cast<std::size_t>(BinaryOpType::FLOORDIV) + 1> names{};
    names[static_cast<std::size_t>(BinaryOpType::ADD)] = "ADD";
    names[static_cast<std::size_t>(BinaryOpType::SUB)] = "SUB";
    names[static_cast<std::size_t>(BinaryOpType::MUL)] = "MUL";
    names[static_cast<std::size_t>(BinaryOpType::DIV)] = "DIV";
    names[static_cast<std::size_t>(BinaryOpType::MAX)] = "MAX";
    names[static_cast<std::size_t>(BinaryOpType::MIN)] = "MIN";
    names[static_cast<std::size_t>(BinaryOpType::POW)] = "POW";
    names[static_cast<std::size_t>(BinaryOpType::S_ADD)] = "S_ADD";
    names[static_cast<std::size_t>(BinaryOpType::S_SUB)] = "S_SUB";
    names[static_cast<std::size_t>(BinaryOpType::S_MUL)] = "S_MUL";
    names[static_cast<std::size_t>(BinaryOpType::S_DIV)] = "S_DIV";
    names[static_cast<std::size_t>(BinaryOpType::S_MAX)] = "S_MAX";
    names[static_cast<std::size_t>(BinaryOpType::S_MIN)] = "S_MIN";
    names[static_cast<std::size_t>(BinaryOpType::MAXIMUM)] = "MAXIMUM";
    names[static_cast<std::size_t>(BinaryOpType::MINIMUM)] = "MINIMUM";
    names[static_cast<std::size_t>(BinaryOpType::LRELU)] = "LRELU";
    names[static_cast<std::size_t>(BinaryOpType::ATAN2)] = "ATAN2";
    names[static_cast<std::size_t>(BinaryOpType::CMP)] = "CMP";
    names[static_cast<std::size_t>(BinaryOpType::MOD)] = "MOD";
    names[static_cast<std::size_t>(BinaryOpType::REM)] = "REM";
    names[static_cast<std::size_t>(BinaryOpType::REMR)] = "REMR";
    names[static_cast<std::size_t>(BinaryOpType::BITWISEAND)] = "BITWISEAND";
    names[static_cast<std::size_t>(BinaryOpType::BITWISEOR)] = "BITWISEOR";
    names[static_cast<std::size_t>(BinaryOpType::BITWISEXOR)] = "BITWISEXOR";
    names[static_cast<std::size_t>(BinaryOpType::EXPANDEXPDIF)] = "EXPANDEXPDIF";
    names[static_cast<std::size_t>(BinaryOpType::COPYSIGN)] = "COPYSIGN";
    names[static_cast<std::size_t>(BinaryOpType::GCD)] = "GCD";
    names[static_cast<std::size_t>(BinaryOpType::FLOORDIV)] = "FLOORDIV";
    return names;
}();

template <BinaryOpType T>
std::string GetBinaryOpName()
{
    constexpr auto index = static_cast<std::size_t>(T);
    if constexpr (index < BINARY_OP_NAMES.size() && BINARY_OP_NAMES[index] != nullptr) {
        return BINARY_OP_NAMES[index];
    }
    CHECK(VectorErrorCode::ERR_PARAM_INVALID, false)
        << "Binary operation name lookup does not support op type " << static_cast<int>(T);
    return "";
}

template <BinaryOpType T, bool WithElement = false, bool WithBrc = false>
Opcode GetBinaryOpNameCode()
{
    if constexpr (WithElement) {
#define CASE(X)           \
    case BinaryOpType::X: \
        return Opcode::OP_##X##S
        switch (T) {
            CASE(ADD);
            CASE(SUB);
            CASE(MUL);
            CASE(DIV);
            CASE(MAX);
            CASE(MIN);
            CASE(MOD);
            CASE(POW);
            CASE(REM);
            CASE(REMR);
            CASE(S_ADD);
            CASE(S_SUB);
            CASE(S_MUL);
            CASE(S_DIV);
            CASE(S_MAX);
            CASE(S_MIN);
            CASE(BITWISEAND);
            CASE(BITWISEOR);
            CASE(BITWISEXOR);
            CASE(GCD);
            CASE(FLOORDIV);
            case BinaryOpType::LRELU:
                return Opcode::OP_LRELU;
            default:
                CHECK(VectorErrorCode::ERR_PARAM_INVALID, false)
                    << "Binary scalar opcode lookup does not support op type " << static_cast<int>(T);
        }
#undef CASE
    }

    if constexpr (WithBrc) {
#define CASE(X)           \
    case BinaryOpType::X: \
        return Opcode::OP_##X##_BRC
        switch (T) {
            CASE(ADD);
            CASE(SUB);
            CASE(MUL);
            CASE(DIV);
            CASE(MAX);
            CASE(MIN);
            CASE(GCD);
            default:
                CHECK(VectorErrorCode::ERR_PARAM_INVALID, false)
                    << "Binary broadcast opcode lookup does not support op type " << static_cast<int>(T);
        }
#undef CASE
    }

#define CASE(X)           \
    case BinaryOpType::X: \
        return Opcode::OP_##X
    switch (T) {
        CASE(ADD);
        CASE(SUB);
        CASE(MUL);
        CASE(DIV);
        CASE(S_ADD);
        CASE(S_SUB);
        CASE(S_MUL);
        CASE(S_DIV);
        CASE(S_MAX);
        CASE(S_MIN);
        CASE(MAXIMUM);
        CASE(MINIMUM);
        CASE(LRELU);
        CASE(ATAN2);
        CASE(POW);
        CASE(MOD);
        CASE(REM);
        CASE(BITWISEAND);
        CASE(BITWISEOR);
        CASE(BITWISEXOR);
        CASE(EXPANDEXPDIF);
        CASE(COPYSIGN);
        CASE(GCD);
        CASE(FLOORDIV);
        default:
            CHECK(VectorErrorCode::ERR_PARAM_INVALID, false)
                << "Binary tensor opcode lookup does not support op type " << static_cast<int>(T);
    }
#undef CASE
}

struct LogicalInput {
    const LogicalTensorPtr tensor;
    TileInfo tileInfo;
};

std::vector<int64_t> BinaryOperationResultShape(LogicalTensorPtr operand1, LogicalTensorPtr operand2);
LogicalTensorPtr BinaryOperationBroadCast(const LogicalTensorPtr& operand, const std::vector<int>& broadCastShape);
int BrcAxisBinaryOp(LogicalTensorPtr operand1, LogicalTensorPtr operand2, int64_t axisNum);
void CheckBinOpOperandsValid(const LogicalTensorPtr& operand1, const LogicalTensorPtr& operand2);
void BinaryOperationOperandCheck(const std::vector<LogicalTensorPtr>& iOperand,
                                 const std::vector<LogicalTensorPtr>& oOperand);
int64_t GetOperationPrecisionType(const Operation& op);
int64_t GetRemainderTmpCols(int64_t tileCols, DataType dtype, Opcode opcode, int64_t precisionType);
void BroadcastOperandTensor(LogicalTensorPtr& operand, LogicalTensorPtr& other, LogicalTensorPtr result,
                            Function& function, const TileShape& tileShape, std::vector<int64_t> dstShape = {});

// OP_ADD OP_SUB OP_MUL OP_DIV OP_MAX OP_BITWISEAND OP_BITWISEOR OP_BITWISEXOR
template <BinaryOpType T, bool ExpandBroadcast = false>
std::pair<LogicalTensorPtr, Operation*> TensorBinaryOperationWithOp(Function& function, const Tensor& operand1,
                                                                    const Tensor& operand2)
{
    auto oprandT1 = operand1.GetStorage();
    auto oprandT2 = operand2.GetStorage();
    if (oprandT1->shape.size() != oprandT2->shape.size()) {
        std::vector<int> broadCastShape = GetBroadCastShape(oprandT1, oprandT2);
        oprandT1 = BinaryOperationBroadCast(oprandT1, broadCastShape);
        oprandT2 = BinaryOperationBroadCast(oprandT2, broadCastShape);
    }
    auto opName = GetBinaryOpName<T>();
    CheckBinaryInputTensors(oprandT1, oprandT2, opName);

    std::vector<SymbolicScalar> resultValidShape;
    std::vector<int64_t> resultShape = BinaryOperationResultShape(oprandT1, oprandT2);
    size_t shapeSize = resultShape.size();
    if ((!oprandT1->GetDynValidShape().empty()) && (!oprandT2->GetDynValidShape().empty())) {
        for (size_t i = 0; i < shapeSize; ++i) {
            if (resultShape[i] == oprandT1->shape[i]) {
                resultValidShape.push_back(oprandT1->GetDynValidShape()[i]);
            } else {
                resultValidShape.push_back(oprandT2->GetDynValidShape()[i]);
            }
        }
    }
    auto result = std::make_shared<LogicalTensor>(function, oprandT1->Datatype(), resultShape, resultValidShape,
                                                  oprandT1->Format());
    if constexpr (ExpandBroadcast) {
        if (oprandT1->shape != resultShape) {
            oprandT1 = Expand(oprandT1, resultShape, resultValidShape).GetStorage();
        }
        if (oprandT2->shape != resultShape) {
            oprandT2 = Expand(oprandT2, resultShape, resultValidShape).GetStorage();
        }
    }
    auto& op = function.AddOperation(GetBinaryOpNameCode<T>(), {oprandT1, oprandT2}, {result});
    return {result, &op};
}

template <BinaryOpType T>
LogicalTensorPtr TensorBinaryOperation(Function& function, const Tensor& operand1, const Tensor& operand2)
{
    return TensorBinaryOperationWithOp<T>(function, operand1, operand2).first;
}

// OP_ADDS OP_SUBS OP_MULS OP_DIVS OP_MAXS OP_MINS OP_BITWISEANDS OP_BITWISEORS OP_BITWISEXORS
template <BinaryOpType T>
std::pair<LogicalTensorPtr, Operation*> TensorBinaryOperationScalarWithOp(Function& function, LogicalTensorPtr operand1,
                                                                          const Element& value)
{
    auto opName = GetBinaryOpName<T>();
    CheckTensorDimRange(operand1, MIN_TENSOR_DIM, MAX_TENSOR_DIM, opName);
    CheckTensorShapeSize(operand1, opName);
    auto result = std::make_shared<LogicalTensor>(function, operand1->Datatype(), operand1->shape,
                                                  operand1->GetDynValidShape());
    auto& op = function.AddOperation(GetBinaryOpNameCode<T, true>(), {operand1}, {result});
    op.SetAttribute(OpAttributeKey::scalar, value);
    return {result, &op};
}

template <BinaryOpType T>
LogicalTensorPtr TensorBinaryOperationScalar(Function& function, LogicalTensorPtr operand1, const Element& value)
{
    return TensorBinaryOperationScalarWithOp<T>(function, operand1, value).first;
}

// OP_S_ADDS OP_S_SUBS OP_S_MULS OP_S_DIVS OP_S_MAXS
template <BinaryOpType T>
LogicalTensorPtr TensorBinaryOperationAllScalar(Function& function, const Tensor& operand1, const Element& value,
                                                bool reverseOperand)
{
    auto opName = GetBinaryOpName<T>();
    auto storage = operand1.GetStorage();
    CheckTensorDimRange(storage, MIN_TENSOR_DIM, MAX_TENSOR_DIM, opName);
    CheckTensorShapeSize(storage, opName);

    auto result = std::make_shared<LogicalTensor>(function, storage->Datatype(), operand1.GetShape(),
                                                  storage->GetDynValidShape());
    auto& op = function.AddOperation(GetBinaryOpNameCode<T, true>(), {storage}, {result});
    op.SetAttribute(OpAttributeKey::scalar, value);
    op.SetAttribute(OP_ATTR_PREFIX + "reverseOperand", reverseOperand);
    return result;
}

// OP_S_ADD OP_S_SUB OP_S_MUL OP_S_DIV OP_S_MAX
template <BinaryOpType T>
LogicalTensorPtr TensorBinaryOperationAllScalar(Function& function, const Tensor& operand1, const Tensor& operand2)
{
    auto opName = GetBinaryOpName<T>();
    CheckBinaryInputTensors(operand1.GetStorage(), operand2.GetStorage(), opName);
    auto result = std::make_shared<LogicalTensor>(function, operand1.GetStorage()->Datatype(), operand1.GetShape(),
                                                  operand1.GetStorage()->GetDynValidShape());
    function.AddOperation(GetBinaryOpNameCode<T, false>(), {operand1.GetStorage(), operand2.GetStorage()}, {result});
    return result;
}

DataType GetRemainderComputeType(DataType dtype);

LogicalTensorPtr GenAllOneTensor(const Shape& shape, std::vector<SymbolicScalar> validShape, const DataType& dataType);

} // namespace npu::tile_fwk
