/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "codegen/unified/checker.h"
#include "codegen/unified/unified_codegen.h"

#include <any>
#include <memory>
#include <optional>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

#include "core/dtype.h"
#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/scalar_expr.h"
#include "ir/scalar_expr_ops.h"
#include "pypto_pro/error.h"
#include "tilefwk/tilefwk_error.h"

namespace pypto {
namespace codegen {
namespace {

using npu::tile_fwk::ExternalError;

bool IsTileType(const ir::TypePtr& type)
{
    return ir::As<ir::TileType>(type) != nullptr || ir::As<ir::MutexTileType>(type) != nullptr;
}

bool IsValuelessType(const ir::TypePtr& type)
{
    return ir::As<ir::UnknownType>(type) != nullptr || ir::As<ir::NoneType>(type) != nullptr ||
           ir::As<ir::TokenType>(type) != nullptr;
}

bool IsScalarOpKind(ir::ObjectKind kind)
{
    switch (kind) {
        case ir::ObjectKind::Add:
        case ir::ObjectKind::Sub:
        case ir::ObjectKind::Mul:
        case ir::ObjectKind::FloatDiv:
        case ir::ObjectKind::FloorDiv:
        case ir::ObjectKind::FloorMod:
        case ir::ObjectKind::CeilDiv:
        case ir::ObjectKind::Min:
        case ir::ObjectKind::Max:
        case ir::ObjectKind::Pow:
        case ir::ObjectKind::Eq:
        case ir::ObjectKind::Ne:
        case ir::ObjectKind::Lt:
        case ir::ObjectKind::Le:
        case ir::ObjectKind::Gt:
        case ir::ObjectKind::Ge:
        case ir::ObjectKind::And:
        case ir::ObjectKind::Or:
        case ir::ObjectKind::Xor:
        case ir::ObjectKind::BitAnd:
        case ir::ObjectKind::BitOr:
        case ir::ObjectKind::BitXor:
        case ir::ObjectKind::BitShiftLeft:
        case ir::ObjectKind::BitShiftRight:
        case ir::ObjectKind::Abs:
        case ir::ObjectKind::Neg:
        case ir::ObjectKind::Not:
        case ir::ObjectKind::BitNot:
        case ir::ObjectKind::Cast:
        case ir::ObjectKind::Ceil:
        case ir::ObjectKind::Floor:
            return true;
        default:
            return false;
    }
}

} // namespace

void UnifiedCodeGenChecker::CheckProgram(const ir::ProgramPtr& program)
{
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, program != nullptr) << "UnifiedCodeGenCpp: null program";
    knownFunctions_ = &program->functions_;
    for (const auto& [name, function] : program->functions_) {
        (void)name;
        PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, function != nullptr)
            << "UnifiedCodeGenCpp: null function in program";
    }
    for (const auto& [name, function] : program->functions_) {
        (void)name;
        CheckFunctionImpl(function);
    }
}

void UnifiedCodeGenChecker::CheckFunction(const ir::FunctionPtr& function)
{
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, function != nullptr) << "UnifiedCodeGenCpp: null function";
    knownFunctions_ = nullptr;
    CheckFunctionImpl(function);
}

void UnifiedCodeGenChecker::CheckStmt(const ir::StmtPtr& stmt)
{
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, stmt != nullptr) << "UnifiedCodeGenCpp: null statement";
    knownFunctions_ = nullptr;
    currentFunctionType_ = ir::FunctionType::OPAQUE;
    loops_.clear();
    pendingYield_.reset();
    yieldAllowed_ = false;
    allowInvalid_ = false;
    seenVars_.clear();
    varNames_.clear();
    CheckStmtImpl(stmt);
}

void UnifiedCodeGenChecker::CheckFunctionImpl(const ir::FunctionPtr& function)
{
    currentFunctionType_ = function->funcType_;
    loops_.clear();
    pendingYield_.reset();
    yieldAllowed_ = false;
    allowInvalid_ = false;
    seenVars_.clear();
    varNames_.clear();
    CheckReturnTypes(function);
    CheckParams(function);
    CheckFunctionAttrs(function);
    CheckStmtImpl(function->body_);
}

void UnifiedCodeGenChecker::CheckReturnTypes(const ir::FunctionPtr& function) const
{
    if (ir::IsVectorFunction(currentFunctionType_)) {
        if (currentFunctionType_ == ir::FunctionType::SIMT_CALLEE) {
            PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, function->returnTypes_.size() <= 1)
                << "SIMT callee '" << function->name_ << "' must return a scalar or void";
            if (function->returnTypes_.size() == 1) {
                const auto& type = function->returnTypes_.front();
                PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, ir::As<ir::ScalarType>(type) != nullptr)
                    << "SIMT callee '" << function->name_ << "' must return a scalar or void";
                CheckType(type);
            }
            return;
        }
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, function->returnTypes_.empty())
            << "VF function '" << function->name_ << "' must return void";
        return;
    }
    for (const auto& type : function->returnTypes_) {
        CheckType(type);
    }
}

void UnifiedCodeGenChecker::CheckParams(const ir::FunctionPtr& function)
{
    for (const auto& param : function->params_) {
        CheckVar(param, "function parameter");
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, !IsValuelessType(param->GetType()))
            << "Valueless type cannot be a function parameter: " << param->name_;
        if (ir::IsSimtFuncType(currentFunctionType_)) {
            PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, ir::As<ir::RegType>(param->GetType()) == nullptr)
                << "SIMT function does not support register parameter: " << param->name_;
        }
    }
}

void UnifiedCodeGenChecker::CheckFunctionAttrs(const ir::FunctionPtr& function) const
{
    if (currentFunctionType_ != ir::FunctionType::SIMT_VF) {
        return;
    }
    for (const auto& [key, value] : function->attrs_) {
        if (key == ir::kMaxThreadsAttr) {
            PRO_CODEGEN_CHECK(ExternalError::INVALID_VAL, value.type() == typeid(int))
                << "SIMT VF function '" << function->name_ << "' has invalid max_threads type";
            return;
        }
    }
    PRO_CODEGEN_CHECK(ExternalError::INVALID_VAL, false)
        << "SIMT VF function '" << function->name_ << "' has no max_threads";
}

void UnifiedCodeGenChecker::CheckType(const ir::TypePtr& type) const
{
    PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, type != nullptr) << "UnifiedCodeGenCpp: null type";
    if (auto tile = ir::As<ir::TileType>(type)) {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_SHAPE, tile->shape_.size() == 2)
            << "UnifiedCodeGenCpp: TileType must be two-dimensional";
        for (const auto& dim : tile->shape_) {
            PRO_CODEGEN_CHECK(ExternalError::INVALID_SHAPE, ir::As<ir::ConstInt>(dim) != nullptr)
                << "UnifiedCodeGenCpp: TileType shape must be static";
        }
        return;
    }
    if (auto mutex = ir::As<ir::MutexTileType>(type)) {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_SHAPE, mutex->shape_.size() == 2)
            << "UnifiedCodeGenCpp: MutexTileType must be two-dimensional";
        for (const auto& dim : mutex->shape_) {
            PRO_CODEGEN_CHECK(ExternalError::INVALID_SHAPE, ir::As<ir::ConstInt>(dim) != nullptr)
                << "UnifiedCodeGenCpp: MutexTileType shape must be static";
        }
        return;
    }
    if (ir::As<ir::ScalarType>(type) != nullptr || ir::As<ir::TensorType>(type) != nullptr ||
        ir::As<ir::PtrType>(type) != nullptr || ir::As<ir::StructType>(type) != nullptr) {
        return;
    }
    if (auto reg = ir::As<ir::RegType>(type)) {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE,
                          reg->regtype_ == ir::RegKind::VecReg || reg->regtype_ == ir::RegKind::PredReg ||
                              reg->regtype_ == ir::RegKind::AddrReg || reg->regtype_ == ir::RegKind::UnalignReg)
            << "Unsupported register kind";
        return;
    }
    if (auto group = ir::As<ir::SimtGroupType>(type)) {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, group->kind_ == ir::SimtGroupKind::ThreadBlock ||
                                                           group->kind_ == ir::SimtGroupKind::ThreadBlockTile ||
                                                           group->kind_ == ir::SimtGroupKind::CoalescedGroup ||
                                                           group->kind_ == ir::SimtGroupKind::GridGroup)
            << "Unsupported SIMT group kind";
        return;
    }
    if (auto tuple = ir::As<ir::TupleType>(type)) {
        for (const auto& element : tuple->types_) {
            CheckType(element);
        }
        return;
    }
    if (auto array = ir::As<ir::ArrayType>(type)) {
        CheckType(array->type_);
        return;
    }
    if (IsValuelessType(type)) {
        return;
    }
    PRO_CODEGEN_THROW(::pypto::ir::RuntimeError, ExternalError::NOT_IMPLEMENTED_ERROR)
        << "UnifiedCodeGenCpp: unsupported type " << type->TypeName();
}

void UnifiedCodeGenChecker::CheckVar(const ir::VarPtr& var, const std::string& context)
{
    PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, var != nullptr) << "UnifiedCodeGenCpp: null variable in " << context;
    CheckType(var->GetType());
    if (!seenVars_.insert(var.get()).second) {
        return;
    }
    const std::string name = RenderIdentifier(var->name_);
    auto it = varNames_.find(name);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, it == varNames_.end())
        << "UnifiedCodeGenCpp: variable name conflict after sanitization: '" << var->name_ << "' and '"
        << it->second->name_ << "' both map to '" << name << "'";
    varNames_.emplace(name, var.get());
}

void UnifiedCodeGenChecker::CheckExpr(const ir::ExprPtr& expr)
{
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, expr != nullptr) << "UnifiedCodeGenCpp: null expression";
    using Handler = void (UnifiedCodeGenChecker::*)(const ir::ExprPtr&);
    static const std::unordered_map<ir::ObjectKind, Handler> handlers = {
        {ir::ObjectKind::Var, &UnifiedCodeGenChecker::CheckVarExpr},
        {ir::ObjectKind::ConstInt, &UnifiedCodeGenChecker::CheckConstIntExpr},
        {ir::ObjectKind::ConstFloat, &UnifiedCodeGenChecker::CheckConstFloatExpr},
        {ir::ObjectKind::ConstBool, &UnifiedCodeGenChecker::CheckConstBoolExpr},
        {ir::ObjectKind::ConstStringLiteral, &UnifiedCodeGenChecker::CheckConstStringExpr},
        {ir::ObjectKind::InvalidExpr, &UnifiedCodeGenChecker::CheckInvalidExpr},
        {ir::ObjectKind::Call, &UnifiedCodeGenChecker::CheckCallExpr},
        {ir::ObjectKind::MakeTuple, &UnifiedCodeGenChecker::CheckMakeTupleExpr},
        {ir::ObjectKind::GetItemExpr, &UnifiedCodeGenChecker::CheckGetItemExpr},
        {ir::ObjectKind::Add, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::Sub, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::Mul, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::FloatDiv, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::FloorDiv, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::FloorMod, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::CeilDiv, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::Min, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::Max, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::Pow, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::Eq, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::Ne, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::Lt, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::Le, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::Gt, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::Ge, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::And, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::Or, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::Xor, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::BitAnd, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::BitOr, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::BitXor, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::BitShiftLeft, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::BitShiftRight, &UnifiedCodeGenChecker::CheckBinaryExpr},
        {ir::ObjectKind::Abs, &UnifiedCodeGenChecker::CheckUnaryExpr},
        {ir::ObjectKind::Neg, &UnifiedCodeGenChecker::CheckUnaryExpr},
        {ir::ObjectKind::Not, &UnifiedCodeGenChecker::CheckUnaryExpr},
        {ir::ObjectKind::BitNot, &UnifiedCodeGenChecker::CheckUnaryExpr},
        {ir::ObjectKind::Cast, &UnifiedCodeGenChecker::CheckUnaryExpr},
        {ir::ObjectKind::Ceil, &UnifiedCodeGenChecker::CheckUnaryExpr},
        {ir::ObjectKind::Floor, &UnifiedCodeGenChecker::CheckUnaryExpr},
    };
    auto it = handlers.find(expr->GetKind());
    if (it != handlers.end()) {
        (this->*(it->second))(expr);
        return;
    }
    PRO_CODEGEN_THROW(::pypto::ir::RuntimeError, ExternalError::NOT_IMPLEMENTED_ERROR)
        << "UnifiedCodeGenCpp: unsupported expression " << expr->TypeName();
}

void UnifiedCodeGenChecker::CheckVarExpr(const ir::ExprPtr& expr) { CheckVar(ir::As<ir::Var>(expr), "expression"); }

void UnifiedCodeGenChecker::CheckConstIntExpr(const ir::ExprPtr& expr) { CheckType(expr->GetType()); }

void UnifiedCodeGenChecker::CheckConstFloatExpr(const ir::ExprPtr& expr) { CheckType(expr->GetType()); }

void UnifiedCodeGenChecker::CheckConstBoolExpr(const ir::ExprPtr& expr) { CheckType(expr->GetType()); }

void UnifiedCodeGenChecker::CheckConstStringExpr(const ir::ExprPtr& expr) { CheckType(expr->GetType()); }

void UnifiedCodeGenChecker::CheckInvalidExpr(const ir::ExprPtr& expr)
{
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, allowInvalid_)
        << "UnifiedCodeGenCpp: invalid expression is only allowed in if yield";
    CheckType(expr->GetType());
}

void UnifiedCodeGenChecker::CheckCallExpr(const ir::ExprPtr& expr)
{
    CheckCall(ir::As<ir::Call>(expr));
    PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, ir::As<ir::ScalarType>(expr->GetType()) != nullptr)
        << "UnifiedCodeGenCpp: Call in expression must return a scalar";
}

void UnifiedCodeGenChecker::CheckMakeTupleExpr(const ir::ExprPtr& expr)
{
    auto tuple = ir::As<ir::MakeTuple>(expr);
    for (const auto& element : tuple->elements_) {
        CheckOperand(element);
    }
    CheckType(expr->GetType());
}

void UnifiedCodeGenChecker::CheckGetItemExpr(const ir::ExprPtr& expr)
{
    auto item = ir::As<ir::GetItemExpr>(expr);
    CheckOperand(item->value_);
    CheckOperand(item->slice_);
    CheckType(expr->GetType());
}

void UnifiedCodeGenChecker::CheckBinaryExpr(const ir::ExprPtr& expr)
{
    auto binary = std::dynamic_pointer_cast<const ir::BinaryExpr>(expr);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, binary != nullptr)
        << "UnifiedCodeGenCpp: invalid binary expression";
    CheckOperand(binary->left_);
    CheckOperand(binary->right_);
    CheckType(expr->GetType());
}

void UnifiedCodeGenChecker::CheckUnaryExpr(const ir::ExprPtr& expr)
{
    auto unary = std::dynamic_pointer_cast<const ir::UnaryExpr>(expr);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, unary != nullptr)
        << "UnifiedCodeGenCpp: invalid unary expression";
    CheckOperand(unary->operand_);
    CheckType(expr->GetType());
}

void UnifiedCodeGenChecker::CheckOperand(const ir::ExprPtr& expr)
{
    CheckExpr(expr);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, !IsValuelessType(expr->GetType()))
        << "UnifiedCodeGenCpp: valueless expression used as operand";
}

ir::FunctionPtr UnifiedCodeGenChecker::ResolveCallCallee(const ir::CallPtr& call) const
{
    if (knownFunctions_ == nullptr) {
        return nullptr;
    }
    auto direct = knownFunctions_->find(call->name_);
    if (direct != knownFunctions_->end()) {
        return direct->second;
    }
    if (call->HasKwarg("callee")) {
        auto calleeName = call->GetKwarg<std::string>("callee");
        auto callee = knownFunctions_->find(calleeName);
        if (callee != knownFunctions_->end()) {
            return callee->second;
        }
    }
    return nullptr;
}

void UnifiedCodeGenChecker::CheckAttrs(const std::vector<std::pair<std::string, std::any>>& attrs) const
{
    for (const auto& [key, value] : attrs) {
        (void)key;
        if (value.type() == typeid(bool) || value.type() == typeid(int64_t) || value.type() == typeid(int) ||
            value.type() == typeid(std::string) || value.type() == typeid(ir::DataType) ||
            value.type() == typeid(ir::MemorySpace) || value.type() == typeid(std::vector<int64_t>) ||
            value.type() == typeid(std::vector<int>) || value.type() == typeid(std::vector<std::string>)) {
            continue;
        }
        if (value.type() == typeid(ir::TypePtr)) {
            CheckType(std::any_cast<ir::TypePtr>(value));
            continue;
        }
        PRO_CODEGEN_THROW(::pypto::ir::RuntimeError, ExternalError::INVALID_ARGUMENT)
            << "UnifiedCodeGenCpp: unsupported attribute type";
    }
}

void UnifiedCodeGenChecker::CheckKwargs(const ir::CallPtr& call) const
{
    for (const auto& [key, value] : call->kwargs_) {
        if (key == "post_update") {
            PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, value.type() == typeid(bool))
                << "post_update kwarg must be bool";
        }
        if (key == "callee") {
            PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, value.type() == typeid(std::string))
                << "callee kwarg must be string";
        }
    }
    CheckAttrs(call->kwargs_);
}

void UnifiedCodeGenChecker::CheckCall(const ir::CallPtr& call)
{
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, call != nullptr) << "UnifiedCodeGenCpp: null call";
    PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, call->GetType() != nullptr)
        << "UnifiedCodeGenCpp: call has no result type";
    CheckType(call->GetType());
    CheckKwargs(call);

    auto callee = ResolveCallCallee(call);
    const bool vfCallee = callee != nullptr && ir::IsVectorFunction(callee->funcType_);
    const bool vfCall = vfCallee || ir::IsVectorFunction(currentFunctionType_);
    for (const auto& arg : call->args_) {
        CheckExpr(arg);
        if (vfCall && IsTileType(arg->GetType())) {
            PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, ir::As<ir::Var>(arg) != nullptr)
                << "VF tile operand must be a named tile variable";
            if (vfCallee && !ir::IsVectorFunction(currentFunctionType_)) {
                PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, ir::As<ir::TileType>(arg->GetType()) != nullptr)
                    << "VF callee tile operand must be a TileType";
            }
        } else {
            PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, !IsValuelessType(arg->GetType()))
                << "UnifiedCodeGenCpp: valueless expression used as operand";
        }
    }
}

void UnifiedCodeGenChecker::CheckAssignStmt(const ir::StmtPtr& stmt)
{
    auto assign = ir::As<ir::AssignStmt>(stmt);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, assign->value_ != nullptr)
        << "UnifiedCodeGenCpp: AssignStmt has null value";
    auto call = ir::As<ir::Call>(assign->value_);
    if (call != nullptr) {
        CheckCall(call);
    } else {
        CheckExpr(assign->value_);
    }
    CheckAttrs(assign->StmtAttrsGet());

    for (const auto& target : assign->targets_) {
        CheckVar(target, "assignment target");
    }
    if (call == nullptr) {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, assign->targets_.size() == 1)
            << "UnifiedCodeGenCpp: non-Call AssignStmt must have exactly one target";
    }
    if (assign->targets_.empty()) {
        PRO_CODEGEN_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR, ir::As<ir::Call>(assign->value_) != nullptr)
            << "UnifiedCodeGenCpp: AssignStmt without target requires a Call";
        return;
    }
    if (assign->targets_.size() > 1) {
        PRO_CODEGEN_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR, call != nullptr)
            << "UnifiedCodeGenCpp: multiple targets require a Call";
        return;
    }

    const auto& target = assign->targets_.front();
    if (ir::As<ir::Call>(assign->value_) != nullptr) {
        return;
    }
    if (ir::As<ir::MakeTuple>(assign->value_) != nullptr || ir::As<ir::GetItemExpr>(assign->value_) != nullptr ||
        ir::As<ir::Var>(assign->value_) != nullptr || IsScalarOpKind(assign->value_->GetKind())) {
        return;
    }
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, !IsValuelessType(assign->value_->GetType()))
        << "UnifiedCodeGenCpp: valueless expression used as operand";
    CheckType(target->GetType());
}

void UnifiedCodeGenChecker::CheckYieldCount(const std::vector<ir::VarPtr>& returnVars) const
{
    if (!pendingYield_.has_value()) {
        return;
    }
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, *pendingYield_ == returnVars.size())
        << "UnifiedCodeGenCpp: yield count does not match return vars";
}

void UnifiedCodeGenChecker::CheckIfStmt(const ir::StmtPtr& stmt)
{
    auto ifStmt = ir::As<ir::IfStmt>(stmt);
    CheckOperand(ifStmt->condition_);
    for (const auto& var : ifStmt->returnVars_) {
        CheckVar(var, "if return variable");
        if (ir::IsSimdFuncType(currentFunctionType_)) {
            PRO_CODEGEN_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR, ir::As<ir::TileType>(var->GetType()) == nullptr)
                << "SIMD VF does not support Tile phi across if/else";
            auto scalar = ir::As<ir::ScalarType>(var->GetType());
            PRO_CODEGEN_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR,
                              scalar == nullptr || scalar->dtype_ == ir::DataType::BOOL)
                << "SIMD VF does not support runtime non-bool scalar phi";
        }
    }
    const auto savedYield = pendingYield_;
    const bool savedYieldAllowed = yieldAllowed_;
    pendingYield_.reset();
    yieldAllowed_ = true;
    CheckStmtImpl(ifStmt->thenBody_);
    const auto thenYield = pendingYield_;
    CheckYieldCount(ifStmt->returnVars_);

    std::optional<size_t> elseYield;
    if (ifStmt->elseBody_.has_value()) {
        pendingYield_.reset();
        yieldAllowed_ = true;
        CheckStmtImpl(*ifStmt->elseBody_);
        elseYield = pendingYield_;
        CheckYieldCount(ifStmt->returnVars_);
    }
    if (thenYield.has_value() || elseYield.has_value()) {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, ifStmt->elseBody_.has_value())
            << "UnifiedCodeGenCpp: yield requires both if branches";
        PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, thenYield.has_value() && elseYield.has_value())
            << "UnifiedCodeGenCpp: yield must appear at the end of both if branches";
    }
    pendingYield_ = savedYield;
    yieldAllowed_ = savedYieldAllowed;
}

void UnifiedCodeGenChecker::CheckForStmt(const ir::StmtPtr& stmt)
{
    auto forStmt = ir::As<ir::ForStmt>(stmt);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, forStmt->iterArgs_.size() == forStmt->returnVars_.size())
        << "UnifiedCodeGenCpp: ForStmt iter args and return vars size mismatch";
    CheckVar(forStmt->loopVar_, "for loop variable");
    CheckOperand(forStmt->start_);
    CheckOperand(forStmt->stop_);
    CheckOperand(forStmt->step_);
    for (const auto& iter : forStmt->iterArgs_) {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, iter != nullptr) << "UnifiedCodeGenCpp: null iter arg";
        CheckVar(iter->iterVar_, "for iter arg");
        CheckOperand(iter->initValue_);
    }
    for (const auto& var : forStmt->returnVars_) {
        CheckVar(var, "for return variable");
    }
    loops_.push_back(LoopInfo{forStmt->iterArgs_.size(), forStmt->returnVars_.size(), false});
    const bool savedYieldAllowed = yieldAllowed_;
    yieldAllowed_ = false;
    CheckStmtImpl(forStmt->body_);
    yieldAllowed_ = savedYieldAllowed;
    loops_.pop_back();
}

void UnifiedCodeGenChecker::CheckWhileStmt(const ir::StmtPtr& stmt)
{
    auto whileStmt = ir::As<ir::WhileStmt>(stmt);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, whileStmt->iterArgs_.size() == whileStmt->returnVars_.size())
        << "UnifiedCodeGenCpp: WhileStmt iter args and return vars size mismatch";
    CheckOperand(whileStmt->condition_);
    for (const auto& iter : whileStmt->iterArgs_) {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, iter != nullptr) << "UnifiedCodeGenCpp: null iter arg";
        CheckVar(iter->iterVar_, "while iter arg");
        CheckOperand(iter->initValue_);
    }
    for (const auto& var : whileStmt->returnVars_) {
        CheckVar(var, "while return variable");
    }
    loops_.push_back(LoopInfo{whileStmt->iterArgs_.size(), whileStmt->returnVars_.size(), true});
    const bool savedYieldAllowed = yieldAllowed_;
    yieldAllowed_ = false;
    CheckStmtImpl(whileStmt->body_);
    yieldAllowed_ = savedYieldAllowed;
    loops_.pop_back();
}

void UnifiedCodeGenChecker::CheckBreakStmt(const ir::StmtPtr& stmt)
{
    auto breakStmt = ir::As<ir::BreakStmt>(stmt);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, !loops_.empty()) << "UnifiedCodeGenCpp: break outside loop";
    const auto& loop = loops_.back();
    if (loop.separateResults) {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, breakStmt->value_.size() == loop.returnCount)
            << "UnifiedCodeGenCpp: break value count mismatch";
        for (const auto& value : breakStmt->value_) {
            CheckOperand(value);
        }
    }
}

void UnifiedCodeGenChecker::CheckContinueStmt(const ir::StmtPtr& stmt)
{
    auto continueStmt = ir::As<ir::ContinueStmt>(stmt);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, !loops_.empty()) << "UnifiedCodeGenCpp: continue outside loop";
    const auto& loop = loops_.back();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, continueStmt->value_.size() == loop.iterCount)
        << "UnifiedCodeGenCpp: continue value count mismatch";
    for (const auto& value : continueStmt->value_) {
        CheckOperand(value);
    }
}

void UnifiedCodeGenChecker::CheckReturnStmt(const ir::StmtPtr& stmt)
{
    auto ret = ir::As<ir::ReturnStmt>(stmt);
    if (ir::IsVectorFunction(currentFunctionType_) && currentFunctionType_ != ir::FunctionType::SIMT_CALLEE) {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, ret->value_.empty()) << "VF function must return void";
    }
    for (const auto& value : ret->value_) {
        CheckOperand(value);
    }
}

void UnifiedCodeGenChecker::CheckYieldStmt(const ir::StmtPtr& stmt)
{
    auto yield = ir::As<ir::YieldStmt>(stmt);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, yieldAllowed_)
        << "UnifiedCodeGenCpp: yield only allowed at the end of an if branch";
    for (const auto& value : yield->value_) {
        if (ir::As<ir::InvalidExpr>(value) != nullptr) {
            const bool savedAllowInvalid = allowInvalid_;
            allowInvalid_ = true;
            CheckExpr(value);
            allowInvalid_ = savedAllowInvalid;
            continue;
        }
        CheckOperand(value);
    }
    pendingYield_ = yield->value_.size();
}

void UnifiedCodeGenChecker::CheckSeqStmt(const ir::StmtPtr& stmt)
{
    auto seq = ir::As<ir::SeqStmts>(stmt);
    for (size_t i = 0; i < seq->stmts_.size(); ++i) {
        if (ir::As<ir::YieldStmt>(seq->stmts_[i]) != nullptr) {
            PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, i + 1 == seq->stmts_.size())
                << "UnifiedCodeGenCpp: yield must be the last statement of an if branch";
        }
        CheckStmtImpl(seq->stmts_[i]);
    }
}

[[noreturn]] void UnifiedCodeGenChecker::CheckUnsupportedStmt(const ir::StmtPtr& stmt)
{
    PRO_CODEGEN_THROW(::pypto::ir::RuntimeError, ExternalError::NOT_IMPLEMENTED_ERROR)
        << "UnifiedCodeGenCpp: unsupported statement " << stmt->TypeName();
}

void UnifiedCodeGenChecker::CheckStmtImpl(const ir::StmtPtr& stmt)
{
    if (stmt == nullptr) {
        return;
    }
    using Handler = void (UnifiedCodeGenChecker::*)(const ir::StmtPtr&);
    static const std::unordered_map<ir::ObjectKind, Handler> handlers = {
        {ir::ObjectKind::AssignStmt, &UnifiedCodeGenChecker::CheckAssignStmt},
        {ir::ObjectKind::SeqStmts, &UnifiedCodeGenChecker::CheckSeqStmt},
        {ir::ObjectKind::IfStmt, &UnifiedCodeGenChecker::CheckIfStmt},
        {ir::ObjectKind::ForStmt, &UnifiedCodeGenChecker::CheckForStmt},
        {ir::ObjectKind::WhileStmt, &UnifiedCodeGenChecker::CheckWhileStmt},
        {ir::ObjectKind::BreakStmt, &UnifiedCodeGenChecker::CheckBreakStmt},
        {ir::ObjectKind::ContinueStmt, &UnifiedCodeGenChecker::CheckContinueStmt},
        {ir::ObjectKind::ReturnStmt, &UnifiedCodeGenChecker::CheckReturnStmt},
        {ir::ObjectKind::YieldStmt, &UnifiedCodeGenChecker::CheckYieldStmt},
        {ir::ObjectKind::SectionStmt, &UnifiedCodeGenChecker::CheckUnsupportedStmt},
        {ir::ObjectKind::ScalarOpStmt, &UnifiedCodeGenChecker::CheckUnsupportedStmt},
        {ir::ObjectKind::TensorOpStmt, &UnifiedCodeGenChecker::CheckUnsupportedStmt},
    };
    auto it = handlers.find(stmt->GetKind());
    if (it != handlers.end()) {
        (this->*(it->second))(stmt);
        return;
    }
    CheckUnsupportedStmt(stmt);
}

} // namespace codegen
} // namespace pypto
