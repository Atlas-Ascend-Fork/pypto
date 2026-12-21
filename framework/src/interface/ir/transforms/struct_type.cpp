/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "struct_type.h"

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "ir/kind_traits.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace ir {

using npu::tile_fwk::ExternalError;

namespace {

// Collect every struct name reachable from *type* through fields, array elements,
// pointers and tuple elements.
void CollectStructNames(const TypePtr& type, std::set<std::string>& names)
{
    if (auto structType = As<StructType>(type)) {
        names.insert(structType->name_);
        return;
    }
    if (auto arrayType = As<ArrayType>(type)) {
        CollectStructNames(arrayType->type_, names);
        return;
    }
    if (auto ptrType = As<PtrType>(type)) {
        CollectStructNames(ptrType->type_, names);
        return;
    }
    if (auto tupleType = As<TupleType>(type)) {
        for (const auto& element : tupleType->types_) {
            CollectStructNames(element, names);
        }
    }
}

} // namespace

StructLayout GetStructLayout(const StructTypePtr& type)
{
    StructLayout result;
    size_t offset = 0;
    size_t align = 1;

    PRO_IR_IRCHECK(ExternalError::NOT_IMPLEMENTED_ERROR, !type->is_external_)
        << "layout of external struct '" << type->name_ << "' is owned by the C++ compiler and is unknown to the IR";

    for (const auto& field : type->fields_) {
        auto layout = GetTypeLayout(field.type);
        offset = (offset + layout.align - 1) / layout.align * layout.align;
        result.fieldOffsets.push_back(offset);
        offset += layout.size;
        align = std::max(align, layout.align);
    }

    result.layout.size = (offset + align - 1) / align * align;
    result.layout.align = align;
    return result;
}

size_t OffsetOf(const StructTypePtr& type, std::string_view field)
{
    const StructLayout layout = GetStructLayout(type);
    for (size_t i = 0; i < type->fields_.size(); ++i) {
        if (type->fields_[i].name == field) {
            return layout.fieldOffsets[i];
        }
    }
    PRO_IR_IRCHECK(ExternalError::INVALID_ARGUMENT, false)
        << "offsetof: struct '" << type->name_ << "' has no field '" << field << "'";
}

std::vector<std::string> StructDeclarationOrder(const std::map<std::string, StructTypePtr>& types)
{
    // Dependencies first (a field may name an earlier-declared struct); independent
    // structs are ordered by name so the declaration order is deterministic.
    std::map<std::string, std::set<std::string>> dependencies;
    for (const auto& [name, structType] : types) {
        auto& deps = dependencies[name];
        for (const auto& field : structType->fields_) {
            std::set<std::string> references;
            CollectStructNames(field.type, references);
            for (const auto& reference : references) {
                if (reference != name && types.count(reference) != 0) {
                    deps.insert(reference);
                }
            }
        }
    }

    std::map<std::string, std::set<std::string>> dependents;
    std::set<std::string> ready;
    for (const auto& [name, deps] : dependencies) {
        for (const auto& dep : deps) {
            dependents[dep].insert(name);
        }
        if (deps.empty()) {
            ready.insert(name);
        }
    }

    std::vector<std::string> order;
    while (!ready.empty()) {
        auto it = ready.begin();
        std::string name = *it;
        ready.erase(it);
        order.push_back(name);
        for (const auto& dependent : dependents[name]) {
            auto& deps = dependencies[dependent];
            deps.erase(name);
            if (deps.empty()) {
                ready.insert(dependent);
            }
        }
    }
    if (order.size() != types.size()) {
        // A struct cycle cannot be produced by the front end, but keep the dump total.
        for (const auto& entry : types) {
            if (std::find(order.begin(), order.end(), entry.first) == order.end()) {
                order.push_back(entry.first);
            }
        }
    }
    return order;
}

} // namespace ir
} // namespace pypto
