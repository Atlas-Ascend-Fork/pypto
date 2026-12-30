/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "ir/transforms/passes.h"

#include <optional>
#include <string>

#include "ir/kind_traits.h"
#include "ir/transforms/base/visitor.h"
#include "ir/type.h"
#include "pypto_pro/error.h"

namespace pypto::ir {
namespace {
using npu::tile_fwk::ExternalError;

bool IsAicpuHalfPrecision(const DataType& dtype) { return dtype == DataType::BF16 || dtype == DataType::FP16; }

const char* HalfPrecisionName(const DataType& dtype) { return dtype == DataType::BF16 ? "DT_BF16" : "DT_FP16"; }

std::optional<DataType> ElementDtype(const TypePtr& type)
{
    if (auto tensor = As<TensorType>(type)) {
        return tensor->dtype_;
    }
    if (auto scalar = As<ScalarType>(type)) {
        return scalar->dtype_;
    }
    if (auto ptr = As<PtrType>(type)) {
        if (auto scalar = As<ScalarType>(ptr->type_)) {
            return scalar->dtype_;
        }
    }
    return std::nullopt;
}

std::string DescribeNode(const ExprPtr& expr)
{
    if (auto var = As<Var>(expr)) {
        return "parameter '" + var->name_ + "'";
    }
    if (auto call = As<Call>(expr)) {
        return "operation '" + call->name_ + "'";
    }
    if (As<Cast>(expr)) {
        return "a cast";
    }
    if (As<ConstInt>(expr) || As<ConstFloat>(expr) || As<ConstBool>(expr)) {
        return "a constant";
    }
    return "a '" + expr->TypeName() + "' expression";
}

void ValidateAicpuDtype(const ExprPtr& expr)
{
    auto dtype = ElementDtype(expr->GetType());
    if (!dtype || !IsAicpuHalfPrecision(*dtype)) {
        return;
    }
    pro::SpanScope spanScope(expr->span_);
    PRO_IR_THROW(ValueError, ExternalError::NOT_IMPLEMENTED_ERROR)
        << "AI CPU kernels do not support DT_BF16/DT_FP16 (DT_FP32 is the only supported float dtype): "
        << DescribeNode(expr) << " has dtype " << HalfPrecisionName(*dtype) << ".";
}

class AicpuDtypeValidator final : public IRVisitor {
public:
    void VisitFunction(const FunctionPtr& func) override
    {
        for (const auto& param : func->params_) {
            ValidateAicpuDtype(param);
        }
        IRVisitor::VisitFunction(func);
    }

    void VisitExpr(const ExprPtr& expr) override
    {
        IRVisitor::VisitExpr(expr);
        // Report the expression that produced the value, not its assignment target or later uses.
        if (!As<Var>(expr)) {
            ValidateAicpuDtype(expr);
        }
    }
};
} // namespace

Pass pass::ValidateAicpuDtypes()
{
    return CreateProgramPass(
        [](const ProgramPtr& program) {
            AicpuDtypeValidator validator;
            validator.VisitProgram(program);
            return program;
        },
        "ValidateAicpuDtypes");
}
} // namespace pypto::ir
