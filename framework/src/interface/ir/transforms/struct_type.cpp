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

namespace pypto {
namespace ir {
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
