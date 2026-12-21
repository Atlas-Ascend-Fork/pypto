/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ir/program.h"

#include <any>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

#include "core/any_cast.h"
#include "core/logging.h"
#include "ir/core.h"
#include "ir/expr.h"
#include "ir/function.h"
#include "ir/kind_traits.h"
#include "ir/span.h"
#include "ir/transforms/base/visitor.h"
#include "ir/type.h"

namespace pypto {
namespace ir {

namespace {

// Insert *type* and every struct reachable through its fields into *types*.
void CollectStructTypes(const TypePtr& type, std::map<std::string, StructTypePtr>& types)
{
    if (auto structType = As<StructType>(type)) {
        // the frontend already canonicalizes struct schemas by name.
        if (!types.emplace(structType->name_, structType).second) {
            return;
        }
        for (const auto& field : structType->fields_) {
            CollectStructTypes(field.type, types);
        }
        return;
    }
    if (auto arrayType = As<ArrayType>(type)) {
        CollectStructTypes(arrayType->type_, types);
        return;
    }
    if (auto ptrType = As<PtrType>(type)) {
        CollectStructTypes(ptrType->type_, types);
        return;
    }
    if (auto tupleType = As<TupleType>(type)) {
        for (const auto& element : tupleType->types_) {
            CollectStructTypes(element, types);
        }
    }
}

// Collects struct schemas from the types a Program's functions reference.
class StructTypeCollector : public IRVisitor {
    using IRVisitor::VisitExpr_;
    using IRVisitor::VisitStmt_;

public:
    explicit StructTypeCollector(std::map<std::string, StructTypePtr>& types) : types_(types) {}

    void VisitFunction(const FunctionPtr& func) override
    {
        for (const auto& type : func->returnTypes_) {
            CollectStructTypes(type, types_);
        }
        IRVisitor::VisitFunction(func);
    }

    void VisitExpr_(const VarPtr& op) override
    {
        CollectStructTypes(op->GetType(), types_);
        IRVisitor::VisitExpr_(op);
    }

    void VisitExpr_(const CallPtr& op) override
    {
        for (const auto& [key, value] : op->kwargs_) {
            if (value.type() == typeid(TypePtr)) {
                CollectStructTypes(AnyCast<TypePtr>(value, key), types_);
            }
        }
        IRVisitor::VisitExpr_(op);
    }

private:
    std::map<std::string, StructTypePtr>& types_;
};

void InitializeStructTypes(const std::map<std::string, FunctionPtr>& functions,
                           std::map<std::string, StructTypePtr>& out)
{
    StructTypeCollector collector(out);
    for (const auto& entry : functions) {
        collector.VisitFunction(entry.second);
    }
}

} // namespace

Program::Program(std::map<std::string, FunctionPtr> functions, std::string name, Span span, IRDebugInfoPtr debugInfo)
    : IRNode(std::move(span)),
      name_(std::move(name)),
      functions_(std::move(functions)),
      debugInfo_(std::move(debugInfo))
{
    InitializeStructTypes(functions_, structTypes_);
}

// Vector-based constructor: creates string-keyed map from function names
Program::Program(const std::vector<FunctionPtr>& functions, std::string name, Span span, IRDebugInfoPtr debugInfo)
    : IRNode(std::move(span)), name_(std::move(name)), debugInfo_(std::move(debugInfo))
{
    std::set<std::string> functionNames;
    for (const auto& func : functions) {
        INTERNAL_CHECK(func) << "Program constructor encountered null function";
        auto funcName = func->name_;
        INTERNAL_CHECK(!funcName.empty()) << "Program constructor encountered empty function name";
        CHECK(functionNames.find(funcName) == functionNames.end()) << "Duplicate function name \"" << funcName << "\"";
        functionNames.insert(funcName);
        functions_.emplace(funcName, func);
    }
    InitializeStructTypes(functions_, structTypes_);
}

FunctionPtr Program::GetFunction(const std::string& name) const
{
    auto it = functions_.find(name);
    if (it != functions_.end()) {
        return it->second;
    }
    return nullptr;
}

} // namespace ir
} // namespace pypto
