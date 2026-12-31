/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "codegen/unified/unified_codegen.h"
#include "codegen/unified/checker.h"

#include <algorithm>
#include <any>
#include <cctype>
#include <cstdint>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <typeindex>
#include <utility>
#include <vector>

#include "codegen/cce/type_converter.h"
#include "codegen/codegen_base.h"
#include "core/dtype.h"
#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/memref.h"
#include "ir/op_registry.h"
#include "ir/scalar_expr.h"
#include "ir/scalar_expr_ops.h"
#include "ir/stmt.h"
#include "ir/type.h"
#include "ir/type_inference.h"
#include "interface/utils/string_utils.h"

namespace pypto {
namespace codegen {
namespace {

bool IsTileType(const ir::TypePtr& type)
{
    return ir::As<ir::TileType>(type) != nullptr || ir::As<ir::MutexTileType>(type) != nullptr;
}

bool IsValuelessType(const ir::TypePtr& type)
{
    return ir::As<ir::UnknownType>(type) != nullptr || ir::As<ir::NoneType>(type) != nullptr;
}

struct FunctionPolicy {
    ir::FunctionType type;
    const char* qualifier;
    const char* nameSuffix;
    bool simt;
    bool simd;
    bool needsMaxThreads;
    bool scalarReturn;
    bool regParamsByRef;
};

const FunctionPolicy* FindFunctionPolicy(ir::FunctionType type)
{
    static const FunctionPolicy policies[] = {
        {ir::FunctionType::SIMT_VF, "__simt_vf__", "", true, false, true, false, false},
        {ir::FunctionType::SIMT_KERNEL, "__aicore__", "_impl", true, false, false, false, false},
        {ir::FunctionType::SIMT_CALLEE, "__simt_callee__", "", true, false, false, true, false},
        {ir::FunctionType::SIMD_VF, "__simd_vf__", "", false, true, false, false, true},
        {ir::FunctionType::SIMD_CALLEE, "__simd_callee__", "", false, true, false, false, true},
        {ir::FunctionType::SIMD_TILE_VF, "__aicore__", "", false, true, false, false, true},
        {ir::FunctionType::SIMD_TILE_CALLEE, "__aicore__", "", false, true, false, false, true},
    };
    for (const auto& policy : policies) {
        if (policy.type == type) {
            return &policy;
        }
    }
    return nullptr;
}

class UnifiedCodeGenCppEmitter {
public:
    UnifiedCodeGenCppEmitter(std::string& buffer, const std::map<std::string, ir::FunctionPtr>* knownFunctions)
        : buffer_(buffer), knownFunctions_(knownFunctions)
    {}

    void EmitProgram(const ir::ProgramPtr& program)
    {
        if (program == nullptr) {
            return;
        }
        programKernelType_ = ir::FunctionType::OPAQUE;
        bool hasVf = false;
        bool hasSimd = false;
        for (const auto& [name, function] : program->functions_) {
            (void)name;
            hasVf = hasVf || ir::IsVectorFunction(function->funcType_);
            const auto* policy = FindFunctionPolicy(function->funcType_);
            hasSimd = hasSimd || (policy != nullptr && policy->simd);
            if (function->funcType_ == ir::FunctionType::SIMT_KERNEL) {
                programKernelType_ = function->funcType_;
            }
        }
        if (hasSimd) {
            EmitLine("#include <pypto_vf_support.h>");
            EmitLine("");
        }
        if (hasVf) {
            for (const auto& [name, function] : program->functions_) {
                (void)name;
                if (!ir::IsVectorFunction(function->funcType_)) {
                    continue;
                }
                PrepareFunction(function);
                EmitLine(RenderFuncSign(function) + ";");
            }
            EmitLine("");
        }
        for (const auto& [name, function] : program->functions_) {
            (void)name;
            EmitFunction(function);
        }
    }

    void EmitStandaloneStmt(const ir::StmtPtr& stmt)
    {
        if (stmt == nullptr) {
            return;
        }
        ResetFunctionState();
        EmitStmt(stmt);
    }

    void EmitFunction(const ir::FunctionPtr& function)
    {
        if (function == nullptr) {
            return;
        }
        PrepareFunction(function);
        EmitLine(RenderFuncSign(function) + " {");
        ++indent_;
        EmitStmt(function->body_);
        --indent_;
        EmitLine("}");
        EmitLine("");
    }

private:
    struct LoopInfo {
        std::vector<ir::VarPtr> iterVars;
        std::vector<ir::VarPtr> returnVars;
        bool separateResults = false;
    };

    void ResetFunctionState()
    {
        loopStack_.clear();
        ifStack_.clear();
        currentPolicy_ = nullptr;
        currentFunction_ = nullptr;
        currentFunctionName_.clear();
        indent_ = 0;
    }

    void PrepareFunction(const ir::FunctionPtr& function)
    {
        ResetFunctionState();
        currentFunction_ = function;
        currentPolicy_ = FindFunctionPolicy(function->funcType_);
        currentFunctionName_ = RenderIdentifier(function->name_);
        if (currentPolicy_ != nullptr && currentPolicy_->nameSuffix[0] != '\0') {
            currentFunctionName_ += currentPolicy_->nameSuffix;
        }
    }

    void EmitLine(const std::string& text)
    {
        buffer_.append(static_cast<size_t>(indent_) * 4u, ' ');
        buffer_.append(text);
        buffer_.push_back('\n');
    }

    std::string GetVarName(const ir::VarPtr& var) { return RenderIdentifier(var->name_); }

    static bool CheckTileValidDim(const ir::TileTypePtr& tileType, int axis)
    {
        if (tileType->tileView_.has_value() && static_cast<size_t>(axis) < tileType->tileView_->validShape.size()) {
            auto value = ir::As<ir::ConstInt>(tileType->tileView_->validShape[axis]);
            return value != nullptr && value->value_ >= 0;
        }
        return false;
    }

    // Attr group: one Render<XXX>Attr per attribute type; RenderAttr dispatches by std::type_index.
    std::string RenderBoolAttr(const std::any& value) const { return std::any_cast<bool>(value) ? "true" : "false"; }

    std::string RenderInt64Attr(const std::any& value) const { return std::to_string(std::any_cast<int64_t>(value)); }

    std::string RenderIntAttr(const std::any& value) const { return std::to_string(std::any_cast<int>(value)); }

    std::string RenderStringAttr(const std::any& value) const
    {
        return RenderString(std::any_cast<const std::string&>(value));
    }

    std::string RenderDataTypeAttr(const std::any& value) const
    {
        return DTypeToString(std::any_cast<ir::DataType>(value));
    }

    std::string RenderMemorySpaceAttr(const std::any& value) const
    {
        return ir::MemorySpaceToString(std::any_cast<ir::MemorySpace>(value));
    }

    std::string RenderInt64VectorAttr(const std::any& value) const
    {
        const auto& values = std::any_cast<const std::vector<int64_t>&>(value);
        std::vector<std::string> items;
        items.reserve(values.size());
        for (int64_t item : values) {
            items.push_back(std::to_string(item));
        }
        return "{" + npu::tile_fwk::StringUtils::Join(items, ", ") + "}";
    }

    std::string RenderIntVectorAttr(const std::any& value) const
    {
        const auto& values = std::any_cast<const std::vector<int>&>(value);
        std::vector<std::string> items;
        items.reserve(values.size());
        for (int item : values) {
            items.push_back(std::to_string(item));
        }
        return "{" + npu::tile_fwk::StringUtils::Join(items, ", ") + "}";
    }

    std::string RenderStringVectorAttr(const std::any& value) const
    {
        const auto& values = std::any_cast<const std::vector<std::string>&>(value);
        std::vector<std::string> items;
        items.reserve(values.size());
        for (const auto& item : values) {
            items.push_back(RenderString(item));
        }
        return "{" + npu::tile_fwk::StringUtils::Join(items, ", ") + "}";
    }

    std::string RenderTypeAttr(const std::any& value) const { return RenderType(std::any_cast<ir::TypePtr>(value)); }

    std::string RenderAttr(const std::any& value) const
    {
        using Handler = std::string (UnifiedCodeGenCppEmitter::*)(const std::any&) const;
        static const std::unordered_map<std::type_index, Handler> handlers = {
            {std::type_index(typeid(bool)), &UnifiedCodeGenCppEmitter::RenderBoolAttr},
            {std::type_index(typeid(int64_t)), &UnifiedCodeGenCppEmitter::RenderInt64Attr},
            {std::type_index(typeid(int)), &UnifiedCodeGenCppEmitter::RenderIntAttr},
            {std::type_index(typeid(std::string)), &UnifiedCodeGenCppEmitter::RenderStringAttr},
            {std::type_index(typeid(ir::DataType)), &UnifiedCodeGenCppEmitter::RenderDataTypeAttr},
            {std::type_index(typeid(ir::MemorySpace)), &UnifiedCodeGenCppEmitter::RenderMemorySpaceAttr},
            {std::type_index(typeid(std::vector<int64_t>)), &UnifiedCodeGenCppEmitter::RenderInt64VectorAttr},
            {std::type_index(typeid(std::vector<int>)), &UnifiedCodeGenCppEmitter::RenderIntVectorAttr},
            {std::type_index(typeid(std::vector<std::string>)), &UnifiedCodeGenCppEmitter::RenderStringVectorAttr},
            {std::type_index(typeid(ir::TypePtr)), &UnifiedCodeGenCppEmitter::RenderTypeAttr},
        };
        auto it = handlers.find(std::type_index(value.type()));
        if (it != handlers.end()) {
            return (this->*(it->second))(value);
        }
        return {};
    }

    // Type group: one Render<XXX>Type per ObjectKind; RenderType dispatches by ObjectKind.
    std::string RenderScalarType(const ir::TypePtr& type) const
    {
        return ir::As<ir::ScalarType>(type)->dtype_.ToCTypeString();
    }

    std::string RenderTokenType(const ir::TypePtr& /*type*/) const { return "Token"; }

    std::string RenderRegType(const ir::TypePtr& type) const
    {
        auto reg = ir::As<ir::RegType>(type);
        switch (reg->regtype_) {
            case ir::RegKind::VecReg:
                if (reg->dtype_ == ir::DataType::INT4) {
                    return "vector_s4x2";
                }
                if (reg->dtype_ == ir::DataType::UINT4) {
                    return "vector_u4x2";
                }
                return "RtWrap<" + reg->dtype_.ToCTypeString() + ">";
            case ir::RegKind::PredReg:
                return "MaskReg";
            case ir::RegKind::AddrReg:
                return "AddrReg";
            case ir::RegKind::UnalignReg:
                return "UnalignReg";
            default:
                return "";
        }
    }

    std::string RenderSimtGroupType(const ir::TypePtr& type) const
    {
        auto group = ir::As<ir::SimtGroupType>(type);
        switch (group->kind_) {
            case ir::SimtGroupKind::ThreadBlockTile:
                return "pypto::simt::ThreadBlockTile";
            case ir::SimtGroupKind::CoalescedGroup:
                return "pypto::simt::CoalescedGroup";
            case ir::SimtGroupKind::ThreadBlock:
                return "pypto::simt::ThreadBlock";
            case ir::SimtGroupKind::GridGroup:
                return "pypto::simt::GridGroup";
            default:
                return "";
        }
    }

    std::string RenderTensorType(const ir::TypePtr& type) const
    {
        auto tensor = ir::As<ir::TensorType>(type);
        if (currentPolicy_ != nullptr && currentPolicy_->simt) {
            return tensor->dtype_.ToCTypeString() + "*";
        }
        if (programKernelType_ == ir::FunctionType::AICPU_KERNEL) {
            return tensor->dtype_.ToCTypeString() + "*";
        }
        return "__gm__ " + tensor->dtype_.ToCTypeString() + "*";
    }

    std::string RenderPtrType(const ir::TypePtr& type) const
    {
        auto ptr = ir::As<ir::PtrType>(type);
        if (auto structType = ir::As<ir::StructType>(ptr->type_)) {
            std::string elem = RenderStructType(structType);
            return programKernelType_ == ir::FunctionType::AICPU_KERNEL ? elem + "*" : "__gm__ " + elem + "*";
        }
        if (programKernelType_ == ir::FunctionType::AICPU_KERNEL) {
            return ir::ExtractPtrElemDataType(ptr).ToCTypeString() + "*";
        }
        return "__gm__ " + ir::ExtractPtrElemDataType(ptr).ToCTypeString() + "*";
    }

    std::string RenderMutexTileType(const ir::TypePtr& type) const
    {
        auto mutex = ir::As<ir::MutexTileType>(type);
        if (currentPolicy_ != nullptr) {
            return "__ubuf__ " + mutex->dtype_.ToCTypeString() + "*";
        }
        const int64_t rows = ir::As<ir::ConstInt>(mutex->shape_[0])->value_;
        const int64_t cols = ir::As<ir::ConstInt>(mutex->shape_[1])->value_;
        return TypeConverter().ConvertTileType(mutex, rows, cols);
    }

    std::string RenderTileType(const ir::TypePtr& type) const
    {
        auto tile = ir::As<ir::TileType>(type);
        if (currentPolicy_ != nullptr) {
            return "__ubuf__ " + tile->dtype_.ToCTypeString() + "*";
        }
        const int64_t rows = ir::As<ir::ConstInt>(tile->shape_[0])->value_;
        const int64_t cols = ir::As<ir::ConstInt>(tile->shape_[1])->value_;
        return TypeConverter().ConvertPtoTileType(tile, rows, cols);
    }

    std::string RenderTupleType(const ir::TypePtr& type) const
    {
        auto tuple = ir::As<ir::TupleType>(type);
        std::vector<std::string> types;
        types.reserve(tuple->types_.size());
        for (const auto& element : tuple->types_) {
            types.push_back(RenderType(element));
        }
        if (!types.empty() &&
            std::all_of(types.begin(), types.end(), [&](const std::string& item) { return item == types.front(); })) {
            return "TupleArray<" + types.front() + ", " + std::to_string(types.size()) + ">";
        }
        return "Tuple<" + npu::tile_fwk::StringUtils::Join(types, ", ") + ">";
    }

    std::string RenderArrayType(const ir::TypePtr& type) const
    {
        return RenderType(ir::As<ir::ArrayType>(type)->type_);
    }

    std::string RenderStructType(const ir::TypePtr& type) const
    {
        auto structType = ir::As<ir::StructType>(type);
        if (!structType->is_external_) {
            return structType->name_;
        }
        const auto* info = GetExternalStructInfo(structType->name_);
        PRO_CODEGEN_CHECK(npu::tile_fwk::ExternalError::INVALID_TYPE, info != nullptr)
            << "No C++ type mapping for external struct '" << structType->name_ << "'";
        return info->cpp_type;
    }

    std::string RenderValuelessType(const ir::TypePtr& /*type*/) const { return ""; }

    std::string RenderType(const ir::TypePtr& type) const
    {
        if (type == nullptr) {
            return "";
        }
        using Handler = std::string (UnifiedCodeGenCppEmitter::*)(const ir::TypePtr&) const;
        static const std::unordered_map<ir::ObjectKind, Handler> handlers = {
            {ir::ObjectKind::ScalarType, &UnifiedCodeGenCppEmitter::RenderScalarType},
            {ir::ObjectKind::RegType, &UnifiedCodeGenCppEmitter::RenderRegType},
            {ir::ObjectKind::SimtGroupType, &UnifiedCodeGenCppEmitter::RenderSimtGroupType},
            {ir::ObjectKind::TensorType, &UnifiedCodeGenCppEmitter::RenderTensorType},
            {ir::ObjectKind::PtrType, &UnifiedCodeGenCppEmitter::RenderPtrType},
            {ir::ObjectKind::MutexTileType, &UnifiedCodeGenCppEmitter::RenderMutexTileType},
            {ir::ObjectKind::TileType, &UnifiedCodeGenCppEmitter::RenderTileType},
            {ir::ObjectKind::TupleType, &UnifiedCodeGenCppEmitter::RenderTupleType},
            {ir::ObjectKind::ArrayType, &UnifiedCodeGenCppEmitter::RenderArrayType},
            {ir::ObjectKind::StructType, &UnifiedCodeGenCppEmitter::RenderStructType},
            {ir::ObjectKind::UnknownType, &UnifiedCodeGenCppEmitter::RenderValuelessType},
            {ir::ObjectKind::NoneType, &UnifiedCodeGenCppEmitter::RenderValuelessType},
            {ir::ObjectKind::TokenType, &UnifiedCodeGenCppEmitter::RenderTokenType},
        };
        auto it = handlers.find(type->GetKind());
        if (it != handlers.end()) {
            return (this->*(it->second))(type);
        }
        return "";
    }

    std::string EmitVarDecl(const ir::VarPtr& var)
    {
        std::string name = GetVarName(var);
        const auto& type = var->GetType();
        if (IsValuelessType(type)) {
            return name;
        }
        if (auto tile = ir::As<ir::TileType>(type); tile != nullptr && currentPolicy_ != nullptr) {
            EmitLine("__ubuf__ " + tile->dtype_.ToCTypeString() + "* " + name + ";");
            if (!CheckTileValidDim(tile, 0)) {
                EmitLine("uint32_t " + name + "__valid_row;");
            }
            if (!CheckTileValidDim(tile, 1)) {
                EmitLine("uint32_t " + name + "__valid_col;");
            }
        } else if (auto array = ir::As<ir::ArrayType>(type)) {
            EmitLine(RenderType(array->type_) + " " + name + "[" + std::to_string(array->length_) + "];");
        } else {
            EmitLine(RenderType(type) + " " + name + ";");
        }
        return name;
    }

    void EmitVarDeclInit(const ir::VarPtr& var, const ir::ExprPtr& init)
    {
        const std::string name = EmitVarDecl(var);
        if (ir::As<ir::ArrayType>(var->GetType()) != nullptr) {
            return;
        }
        EmitLine(name + " = " + RenderExpr(init) + ";");
    }

    // Expr group: one Render<XXX>Expr per ObjectKind; RenderExpr dispatches by ObjectKind.
    std::string RenderVarExpr(const ir::ExprPtr& expr) { return GetVarName(ir::As<ir::Var>(expr)); }

    std::string RenderConstIntExpr(const ir::ExprPtr& expr)
    {
        auto value = ir::As<ir::ConstInt>(expr);
        return FormatIntCLiteral(value->value_, value->dtype());
    }

    std::string RenderConstFloatExpr(const ir::ExprPtr& expr)
    {
        auto value = ir::As<ir::ConstFloat>(expr);
        std::string text = FormatFloatCLiteral(value->value_);
        if (value->dtype() != ir::DataType::FP64) {
            text += "f";
        }
        return text;
    }

    std::string RenderConstBoolExpr(const ir::ExprPtr& expr)
    {
        return ir::As<ir::ConstBool>(expr)->value_ ? "true" : "false";
    }

    std::string RenderConstStringExpr(const ir::ExprPtr& expr)
    {
        return RenderString(ir::As<ir::ConstStringLiteral>(expr)->value_);
    }

#define UCG_DEFINE_SCALAR_BINARY_HANDLER(opType, opName)                                                  \
    std::string Render##opType(const ir::ExprPtr& expr)                                                   \
    {                                                                                                     \
        auto op = ir::As<ir::opType>(expr);                                                               \
        return "PYPTO_SCALAR_" #opName "(" + RenderExpr(op->left_) + ", " + RenderExpr(op->right_) + ")"; \
    }

#define UCG_DEFINE_SCALAR_UNARY_HANDLER(opType, opName)                      \
    std::string Render##opType(const ir::ExprPtr& expr)                      \
    {                                                                        \
        auto op = ir::As<ir::opType>(expr);                                  \
        return "PYPTO_SCALAR_" #opName "(" + RenderExpr(op->operand_) + ")"; \
    }

    UCG_DEFINE_SCALAR_BINARY_HANDLER(Add, ADD)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(Sub, SUB)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(Mul, MUL)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(FloatDiv, FDIV)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(FloorDiv, DIV)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(FloorMod, MOD)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(CeilDiv, CEILDIV)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(Min, MIN)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(Max, MAX)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(Pow, POW)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(Eq, EQ)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(Ne, NE)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(Lt, LT)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(Le, LE)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(Gt, GT)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(Ge, GE)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(And, LAND)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(Or, LOR)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(Xor, LXOR)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(BitAnd, AND)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(BitOr, OR)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(BitXor, XOR)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(BitShiftLeft, SHL)
    UCG_DEFINE_SCALAR_BINARY_HANDLER(BitShiftRight, SHR)

    UCG_DEFINE_SCALAR_UNARY_HANDLER(Abs, ABS)
    UCG_DEFINE_SCALAR_UNARY_HANDLER(Neg, NEG)
    UCG_DEFINE_SCALAR_UNARY_HANDLER(Not, NOT)
    UCG_DEFINE_SCALAR_UNARY_HANDLER(BitNot, INV)
    UCG_DEFINE_SCALAR_UNARY_HANDLER(Ceil, CEIL)
    UCG_DEFINE_SCALAR_UNARY_HANDLER(Floor, FLOOR)

#undef UCG_DEFINE_SCALAR_BINARY_HANDLER
#undef UCG_DEFINE_SCALAR_UNARY_HANDLER

    std::string RenderCast(const ir::ExprPtr& expr)
    {
        auto op = ir::As<ir::Cast>(expr);
        auto scalar = ir::As<ir::ScalarType>(expr->GetType());
        const std::string suffix = scalar == nullptr ? "" : DTypeToString(scalar->dtype_);
        return "PYPTO_SCALAR_CAST_" + suffix + "(" + RenderExpr(op->operand_) + ")";
    }

    std::string RenderCallExpr(const ir::ExprPtr& expr)
    {
        auto info = RenderCallInfo(ir::As<ir::Call>(expr));
        return info.callee + "(" + npu::tile_fwk::StringUtils::Join(info.argList, ", ") + ")";
    }

    std::string RenderMakeTupleExpr(const ir::ExprPtr& expr)
    {
        auto tuple = ir::As<ir::MakeTuple>(expr);
        std::vector<std::string> elements;
        elements.reserve(tuple->elements_.size());
        for (const auto& element : tuple->elements_) {
            elements.push_back(RenderExpr(element));
        }
        return "PYPTO_MAKE_TUPLE(" + npu::tile_fwk::StringUtils::Join(elements, ", ") + ")";
    }

    std::string RenderGetItemExpr(const ir::ExprPtr& expr)
    {
        auto item = ir::As<ir::GetItemExpr>(expr);
        return "PYPTO_GET_ITEM(" + RenderExpr(item->value_) + ", " + RenderExpr(item->slice_) + ")";
    }

    std::string RenderExpr(const ir::ExprPtr& expr)
    {
        using Handler = std::string (UnifiedCodeGenCppEmitter::*)(const ir::ExprPtr&);
        static const std::unordered_map<ir::ObjectKind, Handler> handlers = {
            {ir::ObjectKind::Var, &UnifiedCodeGenCppEmitter::RenderVarExpr},
            {ir::ObjectKind::ConstInt, &UnifiedCodeGenCppEmitter::RenderConstIntExpr},
            {ir::ObjectKind::ConstFloat, &UnifiedCodeGenCppEmitter::RenderConstFloatExpr},
            {ir::ObjectKind::ConstBool, &UnifiedCodeGenCppEmitter::RenderConstBoolExpr},
            {ir::ObjectKind::ConstStringLiteral, &UnifiedCodeGenCppEmitter::RenderConstStringExpr},
            {ir::ObjectKind::Call, &UnifiedCodeGenCppEmitter::RenderCallExpr},
            {ir::ObjectKind::MakeTuple, &UnifiedCodeGenCppEmitter::RenderMakeTupleExpr},
            {ir::ObjectKind::GetItemExpr, &UnifiedCodeGenCppEmitter::RenderGetItemExpr},
            {ir::ObjectKind::Add, &UnifiedCodeGenCppEmitter::RenderAdd},
            {ir::ObjectKind::Sub, &UnifiedCodeGenCppEmitter::RenderSub},
            {ir::ObjectKind::Mul, &UnifiedCodeGenCppEmitter::RenderMul},
            {ir::ObjectKind::FloatDiv, &UnifiedCodeGenCppEmitter::RenderFloatDiv},
            {ir::ObjectKind::FloorDiv, &UnifiedCodeGenCppEmitter::RenderFloorDiv},
            {ir::ObjectKind::FloorMod, &UnifiedCodeGenCppEmitter::RenderFloorMod},
            {ir::ObjectKind::CeilDiv, &UnifiedCodeGenCppEmitter::RenderCeilDiv},
            {ir::ObjectKind::Min, &UnifiedCodeGenCppEmitter::RenderMin},
            {ir::ObjectKind::Max, &UnifiedCodeGenCppEmitter::RenderMax},
            {ir::ObjectKind::Pow, &UnifiedCodeGenCppEmitter::RenderPow},
            {ir::ObjectKind::Eq, &UnifiedCodeGenCppEmitter::RenderEq},
            {ir::ObjectKind::Ne, &UnifiedCodeGenCppEmitter::RenderNe},
            {ir::ObjectKind::Lt, &UnifiedCodeGenCppEmitter::RenderLt},
            {ir::ObjectKind::Le, &UnifiedCodeGenCppEmitter::RenderLe},
            {ir::ObjectKind::Gt, &UnifiedCodeGenCppEmitter::RenderGt},
            {ir::ObjectKind::Ge, &UnifiedCodeGenCppEmitter::RenderGe},
            {ir::ObjectKind::And, &UnifiedCodeGenCppEmitter::RenderAnd},
            {ir::ObjectKind::Or, &UnifiedCodeGenCppEmitter::RenderOr},
            {ir::ObjectKind::Xor, &UnifiedCodeGenCppEmitter::RenderXor},
            {ir::ObjectKind::BitAnd, &UnifiedCodeGenCppEmitter::RenderBitAnd},
            {ir::ObjectKind::BitOr, &UnifiedCodeGenCppEmitter::RenderBitOr},
            {ir::ObjectKind::BitXor, &UnifiedCodeGenCppEmitter::RenderBitXor},
            {ir::ObjectKind::BitShiftLeft, &UnifiedCodeGenCppEmitter::RenderBitShiftLeft},
            {ir::ObjectKind::BitShiftRight, &UnifiedCodeGenCppEmitter::RenderBitShiftRight},
            {ir::ObjectKind::Abs, &UnifiedCodeGenCppEmitter::RenderAbs},
            {ir::ObjectKind::Neg, &UnifiedCodeGenCppEmitter::RenderNeg},
            {ir::ObjectKind::Not, &UnifiedCodeGenCppEmitter::RenderNot},
            {ir::ObjectKind::BitNot, &UnifiedCodeGenCppEmitter::RenderBitNot},
            {ir::ObjectKind::Cast, &UnifiedCodeGenCppEmitter::RenderCast},
            {ir::ObjectKind::Ceil, &UnifiedCodeGenCppEmitter::RenderCeil},
            {ir::ObjectKind::Floor, &UnifiedCodeGenCppEmitter::RenderFloor},
        };
        auto it = handlers.find(expr->GetKind());
        if (it != handlers.end()) {
            return (this->*(it->second))(expr);
        }
        return "";
    }

    ir::FunctionPtr ResolveCallCallee(const ir::CallPtr& call) const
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

    void EmitCall(const std::string& macro, const std::vector<std::string>& parts)
    {
        EmitLine(macro + "(" + npu::tile_fwk::StringUtils::Join(parts, ", ") + ");");
    }

    struct CallInfo {
        std::string macro;
        std::string callee;
        std::vector<std::string> argList;
    };

    void RenderCallInfoAppendTileValidDim(const ir::ExprPtr& arg, std::vector<std::string>& parts)
    {
        auto tileType = ir::As<ir::TileType>(arg->GetType());
        if (tileType == nullptr) {
            return;
        }
        auto var = ir::As<ir::Var>(arg);
        const std::string name = var != nullptr ? GetVarName(var) : "";
        if (name.empty()) {
            return;
        }
        if (currentPolicy_ == nullptr) {
            std::string base = name;
            if (ir::As<ir::MutexTileType>(arg->GetType()) != nullptr) {
                base += ".tile";
            }
            if (!CheckTileValidDim(tileType, 0)) {
                parts.push_back(base + ".GetValidRow()");
            }
            if (!CheckTileValidDim(tileType, 1)) {
                parts.push_back(base + ".GetValidCol()");
            }
            return;
        }
        if (!CheckTileValidDim(tileType, 0)) {
            parts.push_back(name + "__valid_row");
        }
        if (!CheckTileValidDim(tileType, 1)) {
            parts.push_back(name + "__valid_col");
        }
    }

    CallInfo RenderCallInfo(const ir::CallPtr& call)
    {
        auto callee = ResolveCallCallee(call);
        CallInfo info;
        if (callee != nullptr) {
            info.macro = "PYPTO_CALL";
            info.callee = RenderIdentifier(callee->name_);
        } else {
            info.callee = RenderIdentifier(call->name_);
            info.macro = ir::OpRegistry::GetInstance().IsRegistered(call->name_) ?
                             "PYPTO_OP_" + RenderUpperCase(call->name_) :
                             "PYPTO_BUILTIN_" + RenderUpperCase(call->name_);
        }
        const bool vfCallee = callee != nullptr && ir::IsVectorFunction(callee->funcType_);
        const bool vfCall = vfCallee || currentPolicy_ != nullptr;
        for (const auto& input : call->args_) {
            if (vfCall && IsTileType(input->GetType())) {
                info.argList.push_back(VfCallInputOperand(input, vfCallee));
                RenderCallInfoAppendTileValidDim(input, info.argList);
            } else {
                info.argList.push_back(RenderExpr(input));
            }
        }
        auto kwargs = call->kwargs_;
        std::sort(kwargs.begin(), kwargs.end(), [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
        for (const auto& [key, value] : kwargs) {
            if (key == "callee") {
                info.argList.push_back(RenderIdentifier(std::any_cast<const std::string&>(value)));
                continue;
            }
            info.argList.push_back(RenderAttr(value));
        }
        return info;
    }

    // Stmt group: one Emit<XXX>Stmt per ObjectKind; EmitStmt dispatches by ObjectKind.
    void EmitAssignStmt(const ir::StmtPtr& stmt)
    {
        auto assign = ir::As<ir::AssignStmt>(stmt);
        std::vector<std::string> attrParts;
        for (const auto& [key, value] : assign->StmtAttrsGet()) {
            (void)key;
            attrParts.push_back(RenderAttr(value));
        }
        if (auto call = ir::As<ir::Call>(assign->value_)) {
            std::vector<std::string> returnVars;
            for (const auto& target : assign->targets_) {
                if (!IsValuelessType(target->GetType())) {
                    returnVars.push_back(EmitVarDecl(target));
                }
            }
            auto info = RenderCallInfo(call);
            std::vector<std::string> parts;
            if (info.macro == "PYPTO_CALL") {
                parts.push_back(info.callee);
            }
            parts.insert(parts.end(), returnVars.begin(), returnVars.end());
            parts.insert(parts.end(), info.argList.begin(), info.argList.end());
            parts.insert(parts.end(), attrParts.begin(), attrParts.end());
            EmitCall(info.macro, parts);
        } else {
            const std::string expr = RenderExpr(assign->value_);
            std::vector<std::string> parts;
            if (assign->targets_.empty()) {
                parts.push_back(expr);
                parts.insert(parts.end(), attrParts.begin(), attrParts.end());
                EmitCall("PYPTO_ASSIGN_VALUELESS", parts);
            } else {
                auto target = assign->targets_.front();
                if (IsValuelessType(target->GetType())) {
                    parts.push_back(expr);
                    parts.insert(parts.end(), attrParts.begin(), attrParts.end());
                    EmitCall("PYPTO_ALIAS_VALUELESS", parts);
                } else if (ir::As<ir::ScalarType>(target->GetType()) != nullptr) {
                    const std::string name = EmitVarDecl(target);
                    parts.push_back(name);
                    parts.push_back(expr);
                    parts.insert(parts.end(), attrParts.begin(), attrParts.end());
                    EmitCall("PYPTO_ASSIGN", parts);
                } else {
                    const std::string name = GetVarName(target);
                    parts.push_back(name);
                    parts.push_back(expr);
                    parts.insert(parts.end(), attrParts.begin(), attrParts.end());
                    EmitCall("PYPTO_ALIAS", parts);
                }
            }
        }
    }

    void EmitIfStmt(const ir::StmtPtr& stmt)
    {
        auto ifStmt = ir::As<ir::IfStmt>(stmt);
        for (const auto& var : ifStmt->returnVars_) {
            (void)EmitVarDecl(var);
        }
        const std::string condition = RenderExpr(ifStmt->condition_);
        ifStack_.push_back(ifStmt.get());
        EmitLine("if (" + condition + ") {");
        ++indent_;
        EmitStmt(ifStmt->thenBody_);
        --indent_;
        if (ifStmt->elseBody_.has_value()) {
            EmitLine("} else {");
            ++indent_;
            EmitStmt(*ifStmt->elseBody_);
            --indent_;
        }
        EmitLine("}");
        ifStack_.pop_back();
    }

    void EmitForStmt(const ir::StmtPtr& stmt)
    {
        auto forStmt = ir::As<ir::ForStmt>(stmt);
        if (forStmt->iterArgs_.size() != forStmt->returnVars_.size()) {
            return;
        }
        std::vector<ir::VarPtr> iterVars;
        iterVars.reserve(forStmt->iterArgs_.size());
        for (const auto& iter : forStmt->iterArgs_) {
            EmitVarDeclInit(iter->iterVar_, iter->initValue_);
            iterVars.push_back(iter->iterVar_);
        }
        const std::string loopVar = GetVarName(forStmt->loopVar_);
        const std::string loopType = RenderType(forStmt->loopVar_->GetType());
        const std::string start = RenderExpr(forStmt->start_);
        const std::string stop = RenderExpr(forStmt->stop_);
        const std::string step = RenderExpr(forStmt->step_);
        EmitLine("for (" + loopType + " " + loopVar + " = " + start + "; " + loopVar + " < " + stop + "; " + loopVar +
                 " += " + step + ") {");
        ++indent_;
        loopStack_.push_back(LoopInfo{iterVars, forStmt->returnVars_, false});
        EmitStmt(forStmt->body_);
        loopStack_.pop_back();
        --indent_;
        EmitLine("}");
        for (size_t i = 0; i < forStmt->returnVars_.size(); ++i) {
            if (IsValuelessType(forStmt->returnVars_[i]->GetType())) {
                continue;
            }
            const std::string returnName = EmitVarDecl(forStmt->returnVars_[i]);
            EmitLine(returnName + " = " + GetVarName(iterVars[i]) + ";");
        }
    }

    void EmitWhileStmt(const ir::StmtPtr& stmt)
    {
        auto whileStmt = ir::As<ir::WhileStmt>(stmt);
        if (whileStmt->iterArgs_.size() != whileStmt->returnVars_.size()) {
            return;
        }
        std::vector<ir::VarPtr> iterVars;
        iterVars.reserve(whileStmt->iterArgs_.size());
        for (const auto& iter : whileStmt->iterArgs_) {
            EmitVarDeclInit(iter->iterVar_, iter->initValue_);
            iterVars.push_back(iter->iterVar_);
        }
        for (const auto& var : whileStmt->returnVars_) {
            (void)EmitVarDecl(var);
        }
        const std::string condition = RenderExpr(whileStmt->condition_);
        EmitLine("while (" + condition + ") {");
        ++indent_;
        loopStack_.push_back(LoopInfo{iterVars, whileStmt->returnVars_, true});
        EmitStmt(whileStmt->body_);
        loopStack_.pop_back();
        --indent_;
        EmitLine("}");
    }

    void EmitBreakStmt(const ir::StmtPtr& stmt)
    {
        auto breakStmt = ir::As<ir::BreakStmt>(stmt);
        if (loopStack_.empty()) {
            return;
        }
        const auto& loop = loopStack_.back();
        if (loop.separateResults) {
            if (breakStmt->value_.size() != loop.returnVars.size()) {
                return;
            }
            for (size_t i = 0; i < breakStmt->value_.size(); ++i) {
                EmitLine(GetVarName(loop.returnVars[i]) + " = " + RenderExpr(breakStmt->value_[i]) + ";");
            }
        }
        EmitLine("break;");
    }

    void EmitContinueStmt(const ir::StmtPtr& stmt)
    {
        auto continueStmt = ir::As<ir::ContinueStmt>(stmt);
        if (loopStack_.empty()) {
            return;
        }
        const auto& loop = loopStack_.back();
        if (continueStmt->value_.size() != loop.iterVars.size()) {
            return;
        }
        for (size_t i = 0; i < continueStmt->value_.size(); ++i) {
            EmitLine(GetVarName(loop.iterVars[i]) + " = " + RenderExpr(continueStmt->value_[i]) + ";");
        }
        EmitLine("continue;");
    }

    void EmitSeqStmt(const ir::StmtPtr& stmt)
    {
        auto seq = ir::As<ir::SeqStmts>(stmt);
        for (const auto& inner : seq->stmts_) {
            EmitStmt(inner);
        }
    }

    void EmitYieldStmt(const ir::StmtPtr& stmt)
    {
        if (ifStack_.empty()) {
            return;
        }
        auto yield = ir::As<ir::YieldStmt>(stmt);
        const auto* ifStmt = ifStack_.back();
        const auto& returnVars = ifStmt->returnVars_;
        const size_t count = std::min(returnVars.size(), yield->value_.size());
        for (size_t i = 0; i < count; ++i) {
            if (IsValuelessType(returnVars[i]->GetType()) || ir::As<ir::InvalidExpr>(yield->value_[i]) != nullptr) {
                continue;
            }
            EmitLine(GetVarName(returnVars[i]) + " = " + RenderExpr(yield->value_[i]) + ";");
        }
    }

    void EmitReturnStmt(const ir::StmtPtr& stmt)
    {
        auto ret = ir::As<ir::ReturnStmt>(stmt);
        if (ret->value_.empty()) {
            EmitLine("PYPTO_RETURN();");
        } else {
            EmitLine("PYPTO_RETURN(" + RenderExpr(ret->value_.front()) + ");");
        }
    }

    void EmitUnsupportedStmt(const ir::StmtPtr& /*stmt*/) {}

    void EmitStmt(const ir::StmtPtr& stmt)
    {
        if (stmt == nullptr) {
            return;
        }
        using Handler = void (UnifiedCodeGenCppEmitter::*)(const ir::StmtPtr&);
        static const std::unordered_map<ir::ObjectKind, Handler> handlers = {
            {ir::ObjectKind::AssignStmt, &UnifiedCodeGenCppEmitter::EmitAssignStmt},
            {ir::ObjectKind::SeqStmts, &UnifiedCodeGenCppEmitter::EmitSeqStmt},
            {ir::ObjectKind::IfStmt, &UnifiedCodeGenCppEmitter::EmitIfStmt},
            {ir::ObjectKind::YieldStmt, &UnifiedCodeGenCppEmitter::EmitYieldStmt},
            {ir::ObjectKind::ReturnStmt, &UnifiedCodeGenCppEmitter::EmitReturnStmt},
            {ir::ObjectKind::ForStmt, &UnifiedCodeGenCppEmitter::EmitForStmt},
            {ir::ObjectKind::WhileStmt, &UnifiedCodeGenCppEmitter::EmitWhileStmt},
            {ir::ObjectKind::BreakStmt, &UnifiedCodeGenCppEmitter::EmitBreakStmt},
            {ir::ObjectKind::ContinueStmt, &UnifiedCodeGenCppEmitter::EmitContinueStmt},
            {ir::ObjectKind::SectionStmt, &UnifiedCodeGenCppEmitter::EmitUnsupportedStmt},
            {ir::ObjectKind::ScalarOpStmt, &UnifiedCodeGenCppEmitter::EmitUnsupportedStmt},
            {ir::ObjectKind::TensorOpStmt, &UnifiedCodeGenCppEmitter::EmitUnsupportedStmt},
        };
        auto it = handlers.find(stmt->GetKind());
        if (it != handlers.end()) {
            (this->*(it->second))(stmt);
            return;
        }
        EmitUnsupportedStmt(stmt);
    }

    std::vector<std::string> RenderFuncSignParamDecl(const ir::VarPtr& param)
    {
        std::string name = RenderIdentifier(param->name_);
        const auto& type = param->GetType();
        if (auto tensor = ir::As<ir::TensorType>(type)) {
            if (currentPolicy_ != nullptr && currentPolicy_->simt) {
                return {tensor->dtype_.ToCTypeString() + "* " + name};
            }
            return {"__gm__ " + tensor->dtype_.ToCTypeString() + "* " + name};
        }
        if (auto tile = ir::As<ir::TileType>(type)) {
            if (currentPolicy_ != nullptr) {
                std::vector<std::string> params{"__ubuf__ " + tile->dtype_.ToCTypeString() + "* " + name};
                if (!CheckTileValidDim(tile, 0)) {
                    params.push_back("uint32_t " + name + "__valid_row");
                }
                if (!CheckTileValidDim(tile, 1)) {
                    params.push_back("uint32_t " + name + "__valid_col");
                }
                return params;
            }
            return {RenderType(type) + " " + name};
        }
        if (auto reg = ir::As<ir::RegType>(type)) {
            if (currentPolicy_ != nullptr && currentPolicy_->regParamsByRef) {
                return {RenderType(type) + "& " + name};
            }
            return {RenderType(type) + " " + name};
        }
        if (auto array = ir::As<ir::ArrayType>(type)) {
            return {RenderType(array->type_) + " " + name + "[" + std::to_string(array->length_) + "]"};
        }
        if (auto group = ir::As<ir::SimtGroupType>(type)) {
            (void)group;
            return {RenderType(type) + " " + name};
        }
        return {RenderType(type) + " " + name};
    }

    std::string VfCallInputOperand(const ir::ExprPtr& input, bool vfCallee)
    {
        if (!vfCallee || currentPolicy_ != nullptr || !IsTileType(input->GetType())) {
            return RenderExpr(input);
        }
        auto var = ir::As<ir::Var>(input);
        auto tile = ir::As<ir::TileType>(input->GetType());
        if (var == nullptr || tile == nullptr) {
            return RenderExpr(input);
        }
        std::string base = GetVarName(var);
        if (ir::As<ir::MutexTileType>(input->GetType()) != nullptr) {
            base += ".tile";
        }
        return "(__ubuf__ " + tile->dtype_.ToCTypeString() + "*)" + base + ".data()";
    }

    std::string RenderFuncSignReturnType(const ir::FunctionPtr& function) const
    {
        if (currentPolicy_ != nullptr) {
            if (currentPolicy_->scalarReturn && function->returnTypes_.size() == 1) {
                auto scalar = ir::As<ir::ScalarType>(function->returnTypes_.front());
                if (scalar != nullptr) {
                    return scalar->dtype_.ToCTypeString();
                }
            }
            return "void";
        }
        if (function->returnTypes_.empty()) {
            return "void";
        }
        if (function->returnTypes_.size() == 1) {
            return RenderType(function->returnTypes_.front());
        }
        std::vector<std::string> types;
        types.reserve(function->returnTypes_.size());
        for (const auto& type : function->returnTypes_) {
            types.push_back(RenderType(type));
        }
        return "std::tuple<" + npu::tile_fwk::StringUtils::Join(types, ", ") + ">";
    }

    std::string RenderFuncSign(const ir::FunctionPtr& function)
    {
        std::vector<std::string> params;
        for (const auto& param : function->params_) {
            const auto declarations = RenderFuncSignParamDecl(param);
            params.insert(params.end(), declarations.begin(), declarations.end());
        }
        const std::string returnType = RenderFuncSignReturnType(function);
        if (currentPolicy_ == nullptr) {
            return returnType + " " + currentFunctionName_ + "(" + npu::tile_fwk::StringUtils::Join(params, ", ") + ")";
        }
        std::string qualifier = currentPolicy_->qualifier;
        if (currentPolicy_->type == ir::FunctionType::SIMT_VF) {
            qualifier = "__simt_vf__ __launch_bounds__(" + std::to_string(function->GetAttr<int>(ir::kMaxThreadsAttr)) +
                        ")";
        } else if (currentPolicy_->type == ir::FunctionType::SIMT_CALLEE &&
                   programKernelType_ == ir::FunctionType::SIMT_KERNEL) {
            qualifier = "__aicore__";
        }
        return qualifier + " inline " + returnType + " " + currentFunctionName_ + "(" +
               npu::tile_fwk::StringUtils::Join(params, ", ") + ")";
    }

    std::string& buffer_;
    const std::map<std::string, ir::FunctionPtr>* knownFunctions_;
    std::vector<LoopInfo> loopStack_;
    std::vector<const ir::IfStmt*> ifStack_;
    const FunctionPolicy* currentPolicy_ = nullptr;
    ir::FunctionPtr currentFunction_;
    std::string currentFunctionName_;
    ir::FunctionType programKernelType_ = ir::FunctionType::OPAQUE;
    int indent_ = 0;
};

} // namespace

void UnifiedCodeGenCpp(std::string& buffer, ir::ProgramPtr program)
{
    UnifiedCodeGenChecker checker;
    checker.CheckProgram(program);
    UnifiedCodeGenCppEmitter emitter(buffer, program == nullptr ? nullptr : &program->functions_);
    emitter.EmitProgram(program);
}

void UnifiedCodeGenCpp(std::string& buffer, ir::FunctionPtr function)
{
    UnifiedCodeGenChecker checker;
    checker.CheckFunction(function);
    UnifiedCodeGenCppEmitter emitter(buffer, nullptr);
    emitter.EmitFunction(function);
}

void UnifiedCodeGenCpp(std::string& buffer, ir::StmtPtr stmt)
{
    UnifiedCodeGenChecker checker;
    checker.CheckStmt(stmt);
    UnifiedCodeGenCppEmitter emitter(buffer, nullptr);
    emitter.EmitStandaloneStmt(stmt);
}

} // namespace codegen
} // namespace pypto
