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
 * @file local_ops.cpp
 * \brief Kernel-local logical storage operations.
 *
 *  - local.alloc(type=T): create storage for an aggregate T, result ptr<T>.
 *  - ptr.field(ptr<Struct>, field): typed field address, result ptr<FieldType>.
 *  - ptr.index(ptr<Array<T,N>>, index): typed element address, result ptr<T>.
 *  - ptr.load(ptr<Scalar>): read a scalar value.
 *  - ptr.store(ptr<Scalar>, value): write a scalar value (result-less statement).
 *  - ptr.copy(ptr<T>, ptr<T>): copy aggregate contents (result-less statement).
 *
 * These ops are source-level IR only; CCE lowering is a later iteration.
 */

#include <any>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/dtype.h"
#include "core/logging.h"
#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/op_registry.h"
#include "ir/scalar_expr.h"
#include "ir/transforms/structural_comparison.h"
#include "ir/type.h"
#include "ir/type_inference.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace ir {

namespace {
using npu::tile_fwk::ExternalError;

bool IsStorableType(const TypePtr& type)
{
    if (type == nullptr) {
        return false;
    }
    if (As<ScalarType>(type) != nullptr || As<StructType>(type) != nullptr) {
        return true;
    }
    if (auto arrayType = As<ArrayType>(type)) {
        return arrayType->length_ > 0 && IsStorableType(arrayType->type_);
    }
    if (auto ptrType = As<PtrType>(type)) {
        return IsStorableType(ptrType->type_);
    }
    return false;
}

bool IsAllocatableAggregate(const TypePtr& type)
{
    if (auto structType = As<StructType>(type)) {
        for (const auto& field : structType->fields_) {
            if (!IsStorableType(field.type)) {
                return false;
            }
        }
        return true;
    }
    if (auto arrayType = As<ArrayType>(type)) {
        return arrayType->length_ > 0 && IsStorableType(arrayType->type_);
    }
    return false;
}

TypePtr RequirePtr(const ExprPtr& expr, const std::string& opName, const char* what)
{
    PRO_IR_CHECK(npu::tile_fwk::InternalError::COMMON_INNER_ERROR, expr) << opName << ": null argument";
    auto ptrType = As<PtrType>(expr->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, ptrType != nullptr)
        << opName << " requires " << what << " to be a PtrType, got " << expr->GetType()->TypeName();
    return ptrType->type_;
}

} // namespace

TypePtr DeduceLocalAllocType(const std::vector<ExprPtr>& args,
                             const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.empty())
        << "local.alloc takes no positional arguments, but got " << args.size();
    const TypePtr type = GetOpKwarg<TypePtr>(kwargs, "type");
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, IsAllocatableAggregate(type))
        << "local.alloc type must be a storable struct or array type, got "
        << (type != nullptr ? type->TypeName() : "null");
    return std::make_shared<PtrType>(type, MemorySpace::Local);
}

REGISTER_OP("local.alloc")
    .set_op_category("LocalStorageOp")
    .set_description("Create kernel-local storage for an aggregate type. Kwarg `type` is the "
                     "allocated type; result type is ptr<type>.")
    .no_argument()
    .set_attr<TypePtr>("type")
    .f_deduce_type([](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceLocalAllocType(args, kwargs);
    });

TypePtr DeducePtrFieldType(const std::vector<ExprPtr>& args,
                           const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 1)
        << "ptr.field requires exactly 1 argument (base), but got " << args.size();
    const TypePtr baseType = RequirePtr(args[0], "ptr.field", "base");
    auto basePtr = As<PtrType>(args[0]->GetType());
    auto structType = As<StructType>(baseType);
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, structType != nullptr)
        << "ptr.field requires base to point at a StructType, got " << baseType->TypeName();
    const std::string field = GetOpKwarg<std::string>(kwargs, "field");
    auto fieldType = structType->GetFieldType(field);
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, fieldType.has_value())
        << "ptr.field: struct '" << structType->name_ << "' has no field '" << field << "'";
    return std::make_shared<PtrType>(*fieldType, basePtr->memorySpace_);
}

REGISTER_OP("ptr.field")
    .set_op_category("PtrOp")
    .set_description("Select a typed struct field location. Kwarg `field` is the field name; "
                     "result type is ptr<FieldType>.")
    .add_argument("base", "Pointer to a StructType (PtrType)")
    .set_attr<std::string>("field")
    .f_deduce_type([](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeducePtrFieldType(args, kwargs);
    });

TypePtr DeducePtrIndexType(const std::vector<ExprPtr>& args,
                           const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    (void)kwargs;
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 2)
        << "ptr.index requires exactly 2 arguments (base, index), but got " << args.size();
    const TypePtr baseType = RequirePtr(args[0], "ptr.index", "base");
    auto basePtr = As<PtrType>(args[0]->GetType());
    auto arrayType = As<ArrayType>(baseType);
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, arrayType != nullptr)
        << "ptr.index requires base to point at an ArrayType, got " << baseType->TypeName();
    PRO_IR_CHECK(npu::tile_fwk::InternalError::COMMON_INNER_ERROR, args[1]) << "ptr.index: null index";
    auto indexType = As<ScalarType>(args[1]->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, indexType != nullptr && indexType->dtype_.IsInt())
        << "ptr.index index must be an integer scalar, got " << args[1]->GetType()->TypeName();
    if (auto index = As<ConstInt>(args[1])) {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, index->value_ >= 0 && index->value_ < arrayType->length_)
            << "ptr.index constant index " << index->value_ << " is out of bounds for " << arrayType->length_
            << " elements";
    }
    return std::make_shared<PtrType>(arrayType->type_, basePtr->memorySpace_);
}

REGISTER_OP("ptr.index")
    .set_op_category("PtrOp")
    .set_description("Select a typed array element location. Result type is ptr<ElementType>.")
    .add_argument("base", "Pointer to an ArrayType (PtrType)")
    .add_argument("index", "Integer element index")
    .f_deduce_type([](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeducePtrIndexType(args, kwargs);
    });

TypePtr DeducePtrLoadType(const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    (void)kwargs;
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 1)
        << "ptr.load requires exactly 1 argument (src), but got " << args.size();
    const TypePtr pointee = RequirePtr(args[0], "ptr.load", "src");
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, As<ScalarType>(pointee) != nullptr)
        << "ptr.load requires a scalar pointee, got " << pointee->TypeName();
    return pointee;
}

REGISTER_OP("ptr.load")
    .set_op_category("PtrOp")
    .set_description("Read a scalar value from local storage. Result type is the pointee ScalarType.")
    .add_argument("src", "Pointer to a ScalarType (PtrType)")
    .f_deduce_type([](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeducePtrLoadType(args, kwargs);
    });

TypePtr DeducePtrStoreType(const std::vector<ExprPtr>& args,
                           const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    (void)kwargs;
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 2)
        << "ptr.store requires exactly 2 arguments (dst, value), but got " << args.size();
    const TypePtr pointee = RequirePtr(args[0], "ptr.store", "dst");
    auto pointeeType = As<ScalarType>(pointee);
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, pointeeType != nullptr)
        << "ptr.store requires a scalar pointee, got " << pointee->TypeName();
    PRO_IR_CHECK(npu::tile_fwk::InternalError::COMMON_INNER_ERROR, args[1]) << "ptr.store: null value";
    auto valueType = As<ScalarType>(args[1]->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, valueType != nullptr)
        << "ptr.store value must be a scalar, got " << args[1]->GetType()->TypeName();
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, valueType->dtype_ == pointeeType->dtype_)
        << "ptr.store value dtype " << valueType->dtype_.ToString() << " does not match pointee dtype "
        << pointeeType->dtype_.ToString();
    return GetNoneType();
}

REGISTER_OP("ptr.store")
    .set_op_category("PtrOp")
    .set_description("Write a scalar value to local storage. Result-less statement.")
    .add_argument("dst", "Pointer to a ScalarType (PtrType)")
    .add_argument("value", "Scalar value to write")
    .f_deduce_type([](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeducePtrStoreType(args, kwargs);
    });

TypePtr DeducePtrCopyType(const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    (void)kwargs;
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 2)
        << "ptr.copy requires exactly 2 arguments (dst, src), but got " << args.size();
    const TypePtr dstType = RequirePtr(args[0], "ptr.copy", "dst");
    const TypePtr srcType = RequirePtr(args[1], "ptr.copy", "src");
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, IsAllocatableAggregate(dstType))
        << "ptr.copy requires an aggregate dst, got " << dstType->TypeName();
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, IsAllocatableAggregate(srcType))
        << "ptr.copy requires an aggregate src, got " << srcType->TypeName();
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, structural_equal(dstType, srcType))
        << "ptr.copy requires identical dst and src types, got " << dstType->TypeName() << " and "
        << srcType->TypeName();
    return GetNoneType();
}

REGISTER_OP("ptr.copy")
    .set_op_category("PtrOp")
    .set_description("Copy aggregate contents between two local storage objects. Both pointers must "
                     "point at the same aggregate type. Result-less statement.")
    .add_argument("dst", "Destination pointer (PtrType)")
    .add_argument("src", "Source pointer (PtrType)")
    .f_deduce_type([](const std::vector<ExprPtr>& args, const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeducePtrCopyType(args, kwargs);
    });

} // namespace ir
} // namespace pypto
