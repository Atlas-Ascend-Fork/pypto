/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "core/ir_error.h"
#include "ir/core.h"
#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/program.h"
#include "ir/scalar_expr.h"
#include "ir/span.h"
#include "ir/stmt.h"
#include "ir/transforms/base/visitor.h"
#include "ir/type.h"
#include "ir/verifier/verification_error.h"
#include "ir/verifier/verifier.h"

namespace pypto {
namespace ir {

// Implement type check error type to string conversion
namespace typecheck {
std::string ErrorTypeToString(ErrorType type)
{
    switch (type) {
        case ErrorType::TYPE_KIND_MISMATCH:
            return "TYPE_KIND_MISMATCH";
        case ErrorType::DTYPE_MISMATCH:
            return "DTYPE_MISMATCH";
        case ErrorType::SHAPE_DIMENSION_MISMATCH:
            return "SHAPE_DIMENSION_MISMATCH";
        case ErrorType::SHAPE_VALUE_MISMATCH:
            return "SHAPE_VALUE_MISMATCH";
        case ErrorType::SIZE_MISMATCH:
            return "SIZE_MISMATCH";
        case ErrorType::IF_CONDITION_MUST_BE_SCALAR:
            return "IF_CONDITION_MUST_BE_SCALAR";
        case ErrorType::FOR_RANGE_MUST_BE_SCALAR:
            return "FOR_RANGE_MUST_BE_SCALAR";
        default:
            return "UNKNOWN";
    }
}
} // namespace typecheck

namespace {

StmtPtr GetLastStmtFromSeq(const StmtPtr& stmt)
{
    auto current = stmt;
    while (auto seq = As<SeqStmts>(current)) {
        if (seq->stmts_.empty()) {
            break;
        }
        current = seq->stmts_.back();
    }
    return current;
}

/**
 * \brief Helper visitor class for type checking
 *
 * Traverses the IR tree and checks type consistency in control flow constructs
 */
class TypeChecker : public IRVisitor {
    using IRVisitor::VisitExpr_;
    using IRVisitor::VisitStmt_;

public:
    explicit TypeChecker(std::vector<Diagnostic>& diagnostics) : diagnostics_(diagnostics) {}

    void VisitStmt_(const ForStmtPtr& op) override;
    void VisitStmt_(const WhileStmtPtr& op) override;
    void VisitStmt_(const IfStmtPtr& op) override;

    [[nodiscard]] const std::vector<Diagnostic>& GetDiagnostics() const { return diagnostics_; }

private:
    std::vector<Diagnostic>& diagnostics_;

    /**
     * \brief Record an error
     */
    void RecordError(typecheck::ErrorType type, const std::string& message, const Span& span);

    /**
     * \brief Get the last statement in a statement block (recursive for SeqStmts)
     */
    StmtPtr GetLastStmt(const StmtPtr& stmt);

    /**
     * \brief Check type equality including shape for TensorType and TileType
     */
    void CheckTypeEquality(const TypePtr& type1, const TypePtr& type2, const std::string& context,
                           const std::string& desc1, const std::string& desc2, const Span& span);

    /**
     * \brief Check if two ExprPtr represent the same constant value
     */
    [[nodiscard]] bool IsSameConstant(const ExprPtr& expr1, const ExprPtr& expr2) const;

    /**
     * \brief Check if expression type is ScalarType
     */
    void CheckIsScalarType(const ExprPtr& expr, const std::string& context, const Span& span);

    void CheckLoopIterArgYieldTypes(const std::vector<IterArgPtr>& iterArgs, const std::vector<VarPtr>& returnVars,
                                    const YieldStmtPtr& yieldStmt, const std::string& context, const Span& span);
    void CheckLoopIterArgYieldTypeAt(const std::vector<IterArgPtr>& iterArgs, const std::vector<VarPtr>& returnVars,
                                     const YieldStmtPtr& yieldStmt, size_t index, const std::string& context,
                                     const Span& span);
    void CheckIfReturnYieldTypes(const IfStmtPtr& op, const YieldStmtPtr& thenYield, const YieldStmtPtr& elseYield);
    void CheckIfReturnYieldTypeAt(const IfStmtPtr& op, const YieldStmtPtr& thenYield, const YieldStmtPtr& elseYield,
                                  size_t index);
};

// TypeChecker implementation

void TypeChecker::RecordError(typecheck::ErrorType type, const std::string& message, const Span& span)
{
    diagnostics_.emplace_back(DiagnosticSeverity::ERROR, "TypeCheck", static_cast<int>(type), message, span);
}

StmtPtr TypeChecker::GetLastStmt(const StmtPtr& stmt) { return GetLastStmtFromSeq(stmt); }

void TypeChecker::CheckTypeEquality(const TypePtr& type1, const TypePtr& type2, const std::string& context,
                                    const std::string& desc1, const std::string& desc2, const Span& span)
{
    if (!type1 || !type2)
        return;

    // Check ObjectKind first
    if (type1->GetKind() != type2->GetKind()) {
        std::ostringstream msg;
        msg << "Type kind mismatch in " << context << ": " << desc1 << " type '" << type1->TypeName()
            << "' != " << desc2 << " type '" << type2->TypeName() << "'";
        RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH, msg.str(), span);
        return;
    }

    if (auto group1 = As<SimtGroupType>(type1)) {
        auto group2 = As<SimtGroupType>(type2);
        if (group1->kind_ != group2->kind_) {
            std::ostringstream msg;
            msg << "SIMT group kind mismatch in " << context << ": " << desc1 << " kind "
                << static_cast<int>(group1->kind_) << " != " << desc2 << " kind " << static_cast<int>(group2->kind_);
            RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH, msg.str(), span);
        }
        return;
    }

    if (auto array1 = As<ArrayType>(type1)) {
        auto array2 = As<ArrayType>(type2);
        CheckTypeEquality(array1->type_, array2->type_, context, desc1 + " element", desc2 + " element", span);
        if (array1->length_ != array2->length_) {
            std::ostringstream msg;
            msg << "Array length mismatch in " << context << ": " << desc1 << " has " << array1->length_
                << " elements, but " << desc2 << " has " << array2->length_ << " elements";
            RecordError(typecheck::ErrorType::SHAPE_DIMENSION_MISMATCH, msg.str(), span);
        }
        return;
    }

    if (auto struct1 = As<StructType>(type1)) {
        auto struct2 = As<StructType>(type2);
        if (struct1->name_ != struct2->name_) {
            std::ostringstream msg;
            msg << "Struct name mismatch in " << context << ": " << desc1 << " is '" << struct1->name_ << "', but "
                << desc2 << " is '" << struct2->name_ << "'";
            RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH, msg.str(), span);
            return;
        }
        if (struct1->is_external_ != struct2->is_external_) {
            std::ostringstream msg;
            msg << "Struct external mismatch in " << context << ": " << desc1
                << " has is_external=" << struct1->is_external_ << ", but " << desc2
                << " has is_external=" << struct2->is_external_;
            RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH, msg.str(), span);
            return;
        }
        if (struct1->fields_.size() != struct2->fields_.size()) {
            std::ostringstream msg;
            msg << "Struct field count mismatch in " << context << ": " << desc1 << " has " << struct1->fields_.size()
                << " fields, but " << desc2 << " has " << struct2->fields_.size() << " fields";
            RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH, msg.str(), span);
            return;
        }
        for (size_t i = 0; i < struct1->fields_.size(); ++i) {
            const auto& field1 = struct1->fields_[i];
            const auto& field2 = struct2->fields_[i];
            if (field1.name != field2.name) {
                std::ostringstream msg;
                msg << "Struct field name mismatch in " << context << " at index " << i << ": " << desc1 << " has '"
                    << field1.name << "', but " << desc2 << " has '" << field2.name << "'";
                RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH, msg.str(), span);
                return;
            }
            CheckTypeEquality(field1.type, field2.type, context, desc1 + " field '" + field1.name + "'",
                              desc2 + " field '" + field2.name + "'", span);
        }
        return;
    }

    // For dtype-only types (ScalarType, RegType), check dtype
    auto getDtype = [](const TypePtr& t) -> DataType {
        if (t->GetKind() == ObjectKind::ScalarType)
            return std::dynamic_pointer_cast<const ScalarType>(t)->dtype_;
        return std::dynamic_pointer_cast<const RegType>(t)->dtype_;
    };
    if (type1->GetKind() == ObjectKind::ScalarType || type1->GetKind() == ObjectKind::RegType) {
        if (type1->GetKind() == ObjectKind::RegType) {
            auto reg1 = std::dynamic_pointer_cast<const RegType>(type1);
            auto reg2 = std::dynamic_pointer_cast<const RegType>(type2);
            if (reg1->regtype_ != reg2->regtype_) {
                std::ostringstream msg;
                msg << "Type kind mismatch in " << context << ": " << desc1 << " regtype "
                    << static_cast<unsigned>(reg1->regtype_) << " != " << desc2 << " regtype "
                    << static_cast<unsigned>(reg2->regtype_);
                RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH, msg.str(), span);
                return;
            }
        }
        // A MaskReg dtype is a passive placeholder, not a semantic attribute:
        // structural_equal/hash deliberately ignore it (instruction variants are
        // selected from the call's kwargs), so the verifier must ignore it too.
        const bool maskReg = type1->GetKind() == ObjectKind::RegType &&
                             std::dynamic_pointer_cast<const RegType>(type1)->regtype_ == RegKind::PredReg;
        if (!maskReg && getDtype(type1) != getDtype(type2)) {
            std::ostringstream msg;
            msg << "Dtype mismatch in " << context << ": " << desc1 << " dtype != " << desc2 << " dtype";
            RecordError(typecheck::ErrorType::DTYPE_MISMATCH, msg.str(), span);
        }
        return;
    }

    // For TensorType and TileType, check dtype and shape
    if (auto mutex1 = As<MutexTileType>(type1)) {
        auto mutex2 = As<MutexTileType>(type2);
        if (mutex1->mutexCount_ != mutex2->mutexCount_) {
            std::ostringstream msg;
            msg << "Mutex ID count mismatch in " << context << ": " << desc1 << " has " << mutex1->mutexCount_
                << " mutex IDs, but " << desc2 << " has " << mutex2->mutexCount_ << " mutex IDs";
            RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH, msg.str(), span);
            return;
        }
    }
    if (type1->GetKind() == ObjectKind::TensorType || As<TileType>(type1)) {
        auto shaped1 = std::dynamic_pointer_cast<const ShapedType>(type1);
        auto shaped2 = std::dynamic_pointer_cast<const ShapedType>(type2);
        if (!shaped1 || !shaped2)
            return;

        // Check dtype
        if (shaped1->dtype_ != shaped2->dtype_) {
            std::ostringstream msg;
            msg << "Dtype mismatch in " << context << ": " << desc1 << " dtype != " << desc2 << " dtype";
            RecordError(typecheck::ErrorType::DTYPE_MISMATCH, msg.str(), span);
        }

        // Check shape dimensions count
        if (shaped1->shape_.size() != shaped2->shape_.size()) {
            std::ostringstream msg;
            msg << "Shape dimension count mismatch in " << context << ": " << desc1 << " has " << shaped1->shape_.size()
                << " dimensions, but " << desc2 << " has " << shaped2->shape_.size() << " dimensions";
            RecordError(typecheck::ErrorType::SHAPE_DIMENSION_MISMATCH, msg.str(), span);
            return;
        }

        // Check each shape dimension
        for (size_t i = 0; i < shaped1->shape_.size(); ++i) {
            const auto& dim1 = shaped1->shape_[i];
            const auto& dim2 = shaped2->shape_[i];

            if (!dim1 || !dim2)
                continue;

            // Try to compare as constants
            if (!IsSameConstant(dim1, dim2)) {
                // Check if both are ConstInt but different values
                auto constInt1 = As<ConstInt>(dim1);
                auto constInt2 = As<ConstInt>(dim2);
                if (constInt1 && constInt2) {
                    std::ostringstream msg;
                    msg << "Shape dimension mismatch in " << context << ": " << desc1 << " dimension[" << i
                        << "] = " << constInt1->value_ << ", but " << desc2 << " dimension[" << i
                        << "] = " << constInt2->value_;
                    RecordError(typecheck::ErrorType::SHAPE_VALUE_MISMATCH, msg.str(), span);
                }
                // For symbolic dimensions, we skip detailed checking
                // A more sophisticated analysis would be needed for symbolic shape verification
            }
        }
    }
}

bool TypeChecker::IsSameConstant(const ExprPtr& expr1, const ExprPtr& expr2) const
{
    if (!expr1 || !expr2)
        return false;

    // Check if both are ConstInt
    auto constInt1 = As<ConstInt>(expr1);
    auto constInt2 = As<ConstInt>(expr2);
    if (constInt1 && constInt2) {
        return constInt1->value_ == constInt2->value_;
    }

    // For symbolic expressions, we consider them potentially equal if they have the same structure
    // A more sophisticated check would require symbolic comparison, but for type checking
    // we primarily care about constant dimensions
    return false;
}

void TypeChecker::CheckIsScalarType(const ExprPtr& expr, const std::string& context, const Span& span)
{
    if (!expr || !expr->GetType())
        return;

    if (!As<ScalarType>(expr->GetType())) {
        std::ostringstream msg;
        msg << context << " must be ScalarType, but got " << expr->GetType()->TypeName();

        // Determine error type based on context
        auto errorType = (context.find("condition") != std::string::npos) ?
                             typecheck::ErrorType::IF_CONDITION_MUST_BE_SCALAR :
                             typecheck::ErrorType::FOR_RANGE_MUST_BE_SCALAR;

        RecordError(errorType, msg.str(), span);
    }
}

void TypeChecker::VisitStmt_(const ForStmtPtr& op)
{
    if (!op)
        return;

    // Check start, stop, step must be ScalarType
    if (op->start_ && op->start_->GetType()) {
        CheckIsScalarType(op->start_, "ForStmt start", op->span_);
    }
    if (op->stop_ && op->stop_->GetType()) {
        CheckIsScalarType(op->stop_, "ForStmt stop", op->span_);
    }
    if (op->step_ && op->step_->GetType()) {
        CheckIsScalarType(op->step_, "ForStmt step", op->span_);
    }

    // Check type consistency between iter_args initValue, yield values, and return_vars
    if (!op->iterArgs_.empty()) {
        StmtPtr lastStmt = GetLastStmt(op->body_);
        auto yieldStmt = As<YieldStmt>(lastStmt);
        if (yieldStmt) {
            CheckLoopIterArgYieldTypes(op->iterArgs_, op->returnVars_, yieldStmt, "ForStmt", op->span_);
        }
    }

    // Continue with default traversal
    IRVisitor::VisitStmt_(op);
}

void TypeChecker::CheckLoopIterArgYieldTypes(const std::vector<IterArgPtr>& iterArgs,
                                             const std::vector<VarPtr>& returnVars, const YieldStmtPtr& yieldStmt,
                                             const std::string& context, const Span& span)
{
    const size_t numIterArgs = iterArgs.size();
    const size_t numYieldValues = yieldStmt->value_.size();
    const size_t numReturnVars = returnVars.size();
    if (numIterArgs != numYieldValues || numIterArgs != numReturnVars) {
        std::ostringstream msg;
        msg << context << " size mismatch: iter_args=" << numIterArgs << ", yield values=" << numYieldValues
            << ", return_vars=" << numReturnVars;
        RecordError(typecheck::ErrorType::SIZE_MISMATCH, msg.str(), span);
        return;
    }

    for (size_t i = 0; i < numIterArgs; ++i) {
        CheckLoopIterArgYieldTypeAt(iterArgs, returnVars, yieldStmt, i, context, span);
    }
}

void TypeChecker::CheckLoopIterArgYieldTypeAt(const std::vector<IterArgPtr>& iterArgs,
                                              const std::vector<VarPtr>& returnVars, const YieldStmtPtr& yieldStmt,
                                              size_t index, const std::string& context, const Span& span)
{
    const auto& iterArg = iterArgs[index];
    const auto& yieldValue = yieldStmt->value_[index];
    const auto& returnVar = returnVars[index];

    if (!iterArg || !iterArg->initValue_ || !yieldValue || !returnVar)
        return;

    auto initType = iterArg->initValue_->GetType();
    auto iterType = iterArg->iterVar_->GetType();
    auto yieldType = yieldValue->GetType();
    auto returnType = returnVar->GetType();
    if (!initType || !iterType || !yieldType || !returnType)
        return;

    if (!As<UnknownType>(initType)) {
        CheckTypeEquality(initType, iterType, context, "iter_arg[" + std::to_string(index) + "] initValue",
                          "iter_arg[" + std::to_string(index) + "] variable", span);
    }
    CheckTypeEquality(iterType, yieldType, context, "iter_arg[" + std::to_string(index) + "] variable",
                      "yield value[" + std::to_string(index) + "]", span);
    CheckTypeEquality(iterType, returnType, context, "iter_arg[" + std::to_string(index) + "] variable",
                      "return_var[" + std::to_string(index) + "]", span);
}

void TypeChecker::VisitStmt_(const WhileStmtPtr& op)
{
    if (!op)
        return;

    // Check condition must be ScalarType (bool)
    if (op->condition_ && op->condition_->GetType()) {
        CheckIsScalarType(op->condition_, "WhileStmt condition", op->span_);
    }

    // Check type consistency between iter_args initValue, yield values, and return_vars
    if (!op->iterArgs_.empty()) {
        StmtPtr lastStmt = GetLastStmt(op->body_);
        auto yieldStmt = As<YieldStmt>(lastStmt);
        if (yieldStmt)
            CheckLoopIterArgYieldTypes(op->iterArgs_, op->returnVars_, yieldStmt, "WhileStmt", op->span_);
    }

    // Continue with default traversal
    IRVisitor::VisitStmt_(op);
}

void TypeChecker::VisitStmt_(const IfStmtPtr& op)
{
    if (!op)
        return;

    // Check condition must be ScalarType
    if (op->condition_ && op->condition_->GetType()) {
        CheckIsScalarType(op->condition_, "IfStmt condition", op->span_);
    }

    // Check type consistency only if return_vars is not empty
    if (!op->returnVars_.empty() && op->elseBody_.has_value()) {
        StmtPtr thenLast = GetLastStmt(op->thenBody_);
        StmtPtr elseLast = GetLastStmt(op->elseBody_.value());

        auto thenYield = As<YieldStmt>(thenLast);
        auto elseYield = As<YieldStmt>(elseLast);

        if (thenYield && elseYield) {
            CheckIfReturnYieldTypes(op, thenYield, elseYield);
        }
    }

    // Continue with default traversal
    IRVisitor::VisitStmt_(op);
}

void TypeChecker::CheckIfReturnYieldTypes(const IfStmtPtr& op, const YieldStmtPtr& thenYield,
                                          const YieldStmtPtr& elseYield)
{
    size_t numThenValues = thenYield->value_.size();
    size_t numElseValues = elseYield->value_.size();
    size_t numReturnVars = op->returnVars_.size();
    if (numThenValues != numElseValues || numThenValues != numReturnVars) {
        std::ostringstream msg;
        msg << "IfStmt size mismatch: then yield=" << numThenValues << ", else yield=" << numElseValues
            << ", return_vars=" << numReturnVars;
        RecordError(typecheck::ErrorType::SIZE_MISMATCH, msg.str(), op->span_);
        return;
    }

    for (size_t i = 0; i < numThenValues; ++i) {
        CheckIfReturnYieldTypeAt(op, thenYield, elseYield, i);
    }
}

void TypeChecker::CheckIfReturnYieldTypeAt(const IfStmtPtr& op, const YieldStmtPtr& thenYield,
                                           const YieldStmtPtr& elseYield, size_t index)
{
    const auto& thenValue = thenYield->value_[index];
    const auto& elseValue = elseYield->value_[index];

    if (!thenValue || !elseValue)
        return;

    auto thenType = thenValue->GetType();
    auto elseType = elseValue->GetType();
    if (!thenType || !elseType)
        return;

    if (IsA<NoneType>(thenType) || IsA<NoneType>(elseType))
        return;
    if (IsA<InvalidExpr>(thenValue) || IsA<InvalidExpr>(elseValue))
        return;

    CheckTypeEquality(thenType, elseType, "IfStmt", "then yield value[" + std::to_string(index) + "]",
                      "else yield value[" + std::to_string(index) + "]", op->span_);
}

} // namespace

/**
 * \brief Type check property verifier for use with IRVerifier
 */
class TypeCheckPropertyVerifierImpl : public PropertyVerifier {
public:
    [[nodiscard]] std::string GetName() const override { return "TypeCheck"; }

    void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override
    {
        verifier_detail::VerifyFunctionBodies<TypeChecker>(program, diagnostics);
    }
};

// Factory function for creating TypeCheck property verifier
PropertyVerifierPtr CreateTypeCheckPropertyVerifier() { return std::make_shared<TypeCheckPropertyVerifierImpl>(); }

} // namespace ir
} // namespace pypto
