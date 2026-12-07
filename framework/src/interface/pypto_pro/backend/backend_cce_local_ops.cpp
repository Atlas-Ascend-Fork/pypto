/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file backend_cce_local_ops.cpp
 * @brief CCE lowering for kernel-local logical storage operations.
 *
 * `local.alloc` materializes the root C++ object and a pointer to it;
 * `ptr.field`/`ptr.index` derive pointers to nested storage; `ptr.load`
 * materializes a scalar snapshot at its program point, and `ptr.store` writes
 * through the selected pointer. Every pointer-typed SSA value is a C++ pointer.
 */

#include <string>

#include "backend/backend_cce.h"
#include "backend/common/backend.h"
#include "codegen/cce/cce_codegen.h"
#include "codegen/codegen_base.h"
#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/transforms/structural_comparison.h"
#include "ir/type.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace backend {

using npu::tile_fwk::ExternalError;

namespace {

// If *text* is an address-of form "(&<lvalue>)" produced by ptr.field/ptr.index,
// return <lvalue>; otherwise return an empty string.
std::string UnwrapAddress(const std::string& text)
{
    if (text.size() > 3 && text.front() == '(' && text[1] == '&' && text.back() == ')') {
        return text.substr(2, text.size() - 3);
    }
    return {};
}

} // namespace

REGISTER_BACKEND_OP(BackendCCE, "local.alloc")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
        auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
        auto ptrType = ir::As<ir::PtrType>(op->GetType());
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, ptrType != nullptr) << "local.alloc result must be a PtrType";
        const auto& storageType = ptrType->type_;
        PRO_CODEGEN_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR, ir::As<ir::StructType>(storageType) != nullptr ||
                                                                    ir::As<ir::ArrayType>(storageType) != nullptr)
            << "CCE local.alloc supports struct and array storage only, got " << storageType->TypeName();

        const std::string targetName = codegen.GetCurrentResultTarget();
        PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, !targetName.empty())
            << "local.alloc must be the RHS of an AssignStmt bound to a Var";
        const std::string storageName = targetName + "_storage";
        codegen.Emit(::pypto::codegen::CppDeclarator(storageType, storageName) + ";");
        codegen.Emit(::pypto::codegen::CppDeclarator(ptrType, targetName) + " = &" + storageName + ";");
        return std::string("");
    });

REGISTER_BACKEND_OP(BackendCCE, "ptr.field").f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, op->args_.size() == 1)
        << "ptr.field expects exactly one argument";
    // The base is a pointer to the struct; the selection is the address of the field.
    const std::string base = codegen.GetExprAsCode(op->args_[0]);
    const std::string field = op->GetKwarg<std::string>("field");
    if (const std::string lvalue = UnwrapAddress(base); !lvalue.empty()) {
        return "(&" + lvalue + "." + field + ")";
    }
    return "(&" + base + "->" + field + ")";
});

REGISTER_BACKEND_OP(BackendCCE, "ptr.index").f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, op->args_.size() == 2)
        << "ptr.index expects exactly two arguments";
    // The base points at the array as a whole; dereference it before indexing so the
    // result is the address of one element (pointer-to-array arithmetic would step rows).
    const std::string base = codegen.GetExprAsCode(op->args_[0]);
    const std::string index = codegen.GetExprAsCode(op->args_[1]);
    if (const std::string lvalue = UnwrapAddress(base); !lvalue.empty()) {
        return "(&" + lvalue + "[" + index + "])";
    }
    return "(&(*" + base + ")[" + index + "])";
});

REGISTER_BACKEND_OP(BackendCCE, "ptr.load").f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, op->args_.size() == 1)
        << "ptr.load expects exactly one argument";
    const std::string pointee = codegen.RenderPointee(op->args_[0]);
    const std::string temp = codegen.AllocTempName("__pypto_load_");
    // Materialize the read at this program point: later writes to the same
    // storage must not change the loaded value.
    codegen.Emit("auto " + temp + " = " + pointee + ";");
    return temp;
});

namespace {

bool ContainsPointer(const ir::TypePtr& type)
{
    if (ir::As<ir::PtrType>(type) != nullptr) {
        return true;
    }
    if (auto structType = ir::As<ir::StructType>(type)) {
        for (const auto& field : structType->fields_) {
            if (ContainsPointer(field.type)) {
                return true;
            }
        }
    }
    if (auto arrayType = ir::As<ir::ArrayType>(type)) {
        return ContainsPointer(arrayType->type_);
    }
    return false;
}

std::string BuildArrayCopy(codegen::CCECodegen& codegen, const ir::ArrayTypePtr& arrayType, const std::string& dst,
                           const std::string& src)
{
    const std::string index = codegen.AllocTempName("__pypto_copy_i_");
    const std::string dstElement = dst + "[" + index + "]";
    const std::string srcElement = src + "[" + index + "]";
    std::string body;
    if (auto nested = ir::As<ir::ArrayType>(arrayType->type_)) {
        body = BuildArrayCopy(codegen, nested, dstElement, srcElement);
    } else if (auto structType = ir::As<ir::StructType>(arrayType->type_)) {
        PRO_CODEGEN_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR, !ContainsPointer(structType))
            << "ptr.copy cannot copy a struct containing a pointer field";
        body = dstElement + " = " + srcElement + ";";
    } else if (ir::As<ir::ScalarType>(arrayType->type_) != nullptr) {
        body = dstElement + " = " + srcElement + ";";
    } else {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, false)
            << "ptr.copy does not support array element type " << arrayType->type_->TypeName();
    }
    return "for (int64_t " + index + " = 0; " + index + " < " + std::to_string(arrayType->length_) + "; ++" + index +
           ") { " + body + " }";
}

} // namespace

REGISTER_BACKEND_OP(BackendCCE, "ptr.copy").f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, op->args_.size() == 2)
        << "ptr.copy expects exactly two arguments";
    auto dstType = ir::As<ir::PtrType>(op->args_[0]->GetType());
    auto srcType = ir::As<ir::PtrType>(op->args_[1]->GetType());
    PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, dstType != nullptr && srcType != nullptr)
        << "ptr.copy operands must be logical storage references";
    PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, ir::structural_equal(dstType->type_, srcType->type_))
        << "ptr.copy requires identical dst and src types";
    PRO_CODEGEN_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR, !ContainsPointer(dstType->type_))
        << "ptr.copy cannot copy a struct containing a pointer field";
    const std::string dst = codegen.RenderPointee(op->args_[0]);
    const std::string src = codegen.RenderPointee(op->args_[1]);
    if (auto arrayType = ir::As<ir::ArrayType>(dstType->type_)) {
        codegen.Emit(BuildArrayCopy(codegen, arrayType, dst, src) + ";");
    } else if (ir::As<ir::StructType>(dstType->type_) != nullptr) {
        codegen.Emit(dst + " = " + src + ";");
    } else {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, false)
            << "ptr.copy supports struct and array aggregates only, got " << dstType->type_->TypeName();
    }
    return std::string("");
});

REGISTER_BACKEND_OP(BackendCCE, "ptr.store").f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, op->args_.size() == 2)
        << "ptr.store expects exactly two arguments";
    const std::string dst = codegen.RenderPointee(op->args_[0]);
    const std::string value = codegen.GetExprAsCode(op->args_[1]);
    codegen.Emit(dst + " = " + value + ";");
    return std::string("");
});

} // namespace backend
} // namespace pypto
