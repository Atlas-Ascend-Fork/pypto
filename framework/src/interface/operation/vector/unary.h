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

namespace npu::tile_fwk {

enum class UnaryOpType {
    EXP,
    RSQRT,
    RELU,
    SQRT,
    CEIL,
    FLOOR,
    TRUNC,
    RECIPROCAL,
    DUPLICATE,
    ABS,
    LN,
    HUB,
    BITWISENOT,
    SIGN,
    SIGNBIT,
    TANH,
    ISFINITE,
    ISNAN,
    ATAN,
    SINH,
    COSH,
    ATANH,
    SIN,
    COS,
    ERFC,
    PACK,
    UNPACK,
    ASIN,
    ACOS,
    ERF,
    DIGAMMA,
    ASINH,
    ACOSH,
};

inline constexpr auto UNARY_OP_NAMES = [] {
    std::array<const char*, static_cast<std::size_t>(UnaryOpType::ACOSH) + 1> names{};
    names[static_cast<std::size_t>(UnaryOpType::EXP)] = "EXP";
    names[static_cast<std::size_t>(UnaryOpType::RSQRT)] = "RSQRT";
    names[static_cast<std::size_t>(UnaryOpType::RELU)] = "RELU";
    names[static_cast<std::size_t>(UnaryOpType::SQRT)] = "SQRT";
    names[static_cast<std::size_t>(UnaryOpType::CEIL)] = "CEIL";
    names[static_cast<std::size_t>(UnaryOpType::FLOOR)] = "FLOOR";
    names[static_cast<std::size_t>(UnaryOpType::TRUNC)] = "TRUNC";
    names[static_cast<std::size_t>(UnaryOpType::RECIPROCAL)] = "RECIPROCAL";
    names[static_cast<std::size_t>(UnaryOpType::DUPLICATE)] = "DUPLICATE";
    names[static_cast<std::size_t>(UnaryOpType::ABS)] = "ABS";
    names[static_cast<std::size_t>(UnaryOpType::LN)] = "LN";
    names[static_cast<std::size_t>(UnaryOpType::HUB)] = "HUB";
    names[static_cast<std::size_t>(UnaryOpType::BITWISENOT)] = "BITWISENOT";
    names[static_cast<std::size_t>(UnaryOpType::SIGN)] = "SIGN";
    names[static_cast<std::size_t>(UnaryOpType::SIGNBIT)] = "SIGNBIT";
    names[static_cast<std::size_t>(UnaryOpType::TANH)] = "TANH";
    names[static_cast<std::size_t>(UnaryOpType::ISFINITE)] = "ISFINITE";
    names[static_cast<std::size_t>(UnaryOpType::ISNAN)] = "ISNAN";
    names[static_cast<std::size_t>(UnaryOpType::ATAN)] = "ATAN";
    names[static_cast<std::size_t>(UnaryOpType::SINH)] = "SINH";
    names[static_cast<std::size_t>(UnaryOpType::COSH)] = "COSH";
    names[static_cast<std::size_t>(UnaryOpType::ATANH)] = "ATANH";
    names[static_cast<std::size_t>(UnaryOpType::SIN)] = "SIN";
    names[static_cast<std::size_t>(UnaryOpType::COS)] = "COS";
    names[static_cast<std::size_t>(UnaryOpType::ERFC)] = "ERFC";
    names[static_cast<std::size_t>(UnaryOpType::PACK)] = "PACK";
    names[static_cast<std::size_t>(UnaryOpType::UNPACK)] = "UNPACK";
    names[static_cast<std::size_t>(UnaryOpType::ASIN)] = "ASIN";
    names[static_cast<std::size_t>(UnaryOpType::ACOS)] = "ACOS";
    names[static_cast<std::size_t>(UnaryOpType::ERF)] = "ERF";
    names[static_cast<std::size_t>(UnaryOpType::DIGAMMA)] = "DIGAMMA";
    names[static_cast<std::size_t>(UnaryOpType::ASINH)] = "ASINH";
    names[static_cast<std::size_t>(UnaryOpType::ACOSH)] = "ACOSH";
    return names;
}();

template <UnaryOpType T>
std::string GetUnaryOpName()
{
    constexpr auto index = static_cast<std::size_t>(T);
    if constexpr (index < UNARY_OP_NAMES.size() && UNARY_OP_NAMES[index] != nullptr) {
        return UNARY_OP_NAMES[index];
    }
    CHECK(VectorErrorCode::ERR_PARAM_INVALID, false)
        << "Unary name resolution: unknown op type " << static_cast<int>(T);
    return "";
}

template <UnaryOpType T>
Opcode GetUnaryOpNameCode()
{
#define CASE(X)          \
    case UnaryOpType::X: \
        return Opcode::OP_##X
    switch (T) {
        CASE(EXP);
        CASE(RSQRT);
        CASE(RELU);
        CASE(SQRT);
        CASE(CEIL);
        CASE(FLOOR);
        CASE(TRUNC);
        CASE(RECIPROCAL);
        CASE(DUPLICATE);
        CASE(ABS);
        CASE(LN);
        CASE(ISFINITE);
        CASE(ISNAN);
        CASE(ATAN);
        CASE(HUB);
        CASE(BITWISENOT);
        CASE(SIGN);
        CASE(SIGNBIT);
        CASE(ERF);
        CASE(DIGAMMA);
        CASE(SINH);
        CASE(COSH);
        CASE(ATANH);
        CASE(SIN);
        CASE(COS);
        CASE(ERFC);
        CASE(PACK);
        CASE(UNPACK);
        CASE(ASINH);
        CASE(ACOSH);
        CASE(TANH);
        CASE(ASIN);
        CASE(ACOS);
        default:
            CHECK(VectorErrorCode::ERR_PARAM_INVALID, false)
                << "Unary opcode resolution: unknown op type " << static_cast<int>(T);
    }
#undef CASE
}

inline void UnaryOperationOperandCheck(const std::vector<LogicalTensorPtr>& iOperand,
                                       const std::vector<LogicalTensorPtr>& oOperand)
{
    CHECK(VectorErrorCode::ERR_PARAM_INVALID, iOperand.size() == 1)
        << "Unary operation expects one input operand, but got " << iOperand.size();
    CHECK(VectorErrorCode::ERR_PARAM_INVALID, oOperand.size() == 1)
        << "Unary operation expects one output operand, but got " << oOperand.size();
}

template <typename T>
int64_t MultiplyLastTwoDims(const std::vector<int64_t>& vec)
{
    constexpr size_t ALIGN_SIZE = NUM_VALUE_32;
    constexpr size_t ELEMENT_SIZE = sizeof(T);
    constexpr size_t ALIGN_ELEMENTS = ALIGN_SIZE / ELEMENT_SIZE;
    int64_t axis2 = (vec[vec.size() - 1] + ALIGN_ELEMENTS - 1) / ALIGN_ELEMENTS * ALIGN_ELEMENTS;
    return vec.size() <= 1 ? axis2 : axis2 * vec[vec.size() - NUM_VALUE_2];
}

template <UnaryOpType T>
std::pair<LogicalTensorPtr, Operation*> TensorUnaryOperationWithOp(Function& function, LogicalTensorPtr operand,
                                                                   std::optional<DataType> datatype = std::nullopt)
{
    auto opName = GetUnaryOpName<T>();
    CheckTensorDimRange(operand, MIN_TENSOR_DIM, MAX_TENSOR_DIM, opName);
    CheckTensorShapeSize(operand, opName);
    datatype = datatype.value_or(operand->tensor->datatype);
    auto result = std::make_shared<LogicalTensor>(function, *datatype, operand->shape, operand->GetDynValidShape(),
                                                  operand->Format());
    Operation* op = &function.AddOperation(GetUnaryOpNameCode<T>(), {operand}, {result});
    return {result, op};
}

template <UnaryOpType T>
LogicalTensorPtr TensorUnaryOperation(Function& function, LogicalTensorPtr operand,
                                      std::optional<DataType> datatype = std::nullopt)
{
    return TensorUnaryOperationWithOp<T>(function, operand, datatype).first;
}

} // namespace npu::tile_fwk
