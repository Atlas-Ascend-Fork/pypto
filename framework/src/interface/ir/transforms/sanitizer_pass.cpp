/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ir/kind_traits.h"
#include "ir/op_registry.h"
#include "ir/transforms/base/mutator.h"
#include "ir/transforms/passes.h"
#include "ir/type.h"
#include "pypto_pro/error.h"
#include "pypto_pro/sanitizer/collectors.h"

namespace pypto {
namespace ir {
namespace {

class SanitizerInstrumenter : public IRMutator {
public:
    using IRMutator::VisitExpr_;
    using IRMutator::VisitStmt_;

    ProgramPtr Instrument(ProgramPtr program);

private:
    ExprPtr VisitExpr_(const CallPtr& op) override;
    StmtPtr VisitStmt_(const AssignStmtPtr& op) override;

    ExprPtr logRegion_;
    ExprPtr capacityParam_;
    std::unordered_set<std::string> simtVfCalleeNames_;
    uint32_t tileDeclCounter_ = 0;
};

ExprPtr SanitizerInstrumenter::VisitExpr_(const CallPtr& op)
{
    auto call = As<Call>(IRMutator::VisitExpr_(op));
    const bool is_launch = call->name_ == "simt.launch";
    if (!is_launch && simtVfCalleeNames_.count(call->name_) == 0) {
        return call;
    }

    auto args = call->args_;
    args.push_back(logRegion_);
    args.push_back(capacityParam_);
    if (is_launch) {
        return OpRegistry::GetInstance().Create(call->name_, args, call->kwargs_, call->span_);
    }
    // User SIMT callees are functions, not registered operators
    return std::make_shared<Call>(call->name_, std::move(args), call->kwargs_, call->GetType(), call->span_);
}

StmtPtr SanitizerInstrumenter::VisitStmt_(const AssignStmtPtr& op)
{
    auto stmt = IRMutator::VisitStmt_(op);
    auto call = As<Call>(op->value_);
    if (call == nullptr) {
        return stmt;
    }
    const auto& collectors = CollectorsFor(call->name_);
    if (collectors.empty()) {
        return stmt;
    }

    auto target = op->targets_.size() == 1 ? op->targets_.front()->GetType() : nullptr;
    CollectorContext ctx(logRegion_, capacityParam_, std::move(target), tileDeclCounter_);
    std::vector<StmtPtr> records;
    for (const auto& row : collectors) {
        if (auto record = row.collect(ctx, call)) {
            records.push_back(std::move(record));
        }
    }
    if (records.empty()) {
        return stmt;
    }
    records.push_back(std::move(stmt));
    return SeqStmts::Flatten(std::move(records), op->span_);
}

ProgramPtr SanitizerInstrumenter::Instrument(ProgramPtr program)
{
    // Reuse the statement hooks inside SIMT to preserve branches and evaluation order
    for (const auto& [name, func] : program->functions_) {
        PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, func)
            << "sanitizer: null function \"" << name << "\"";
        if (func->funcType_ == FunctionType::SIMT_VF || func->funcType_ == FunctionType::SIMT_CALLEE) {
            simtVfCalleeNames_.insert(func->name_);
        }
    }
    // Instrument the structural Opaque entry and the SIMT callees; never match the entry by name
    std::map<std::string, FunctionPtr> newFunctions;
    uint32_t entryCount = 0;
    for (const auto& [name, func] : program->functions_) {
        if (func->funcType_ != FunctionType::OPAQUE && func->funcType_ != FunctionType::SIMT_VF &&
            func->funcType_ != FunctionType::SIMT_CALLEE) {
            newFunctions[name] = func;
            continue;
        }
        auto logVar = std::make_shared<Var>("sanitizer_log", std::make_shared<PtrType>(DataType(DataType::INT8)),
                                            Span::Unknown());
        auto capacityVar = std::make_shared<Var>("sanitizer_log_capacity",
                                                 std::make_shared<ScalarType>(DataType::INT64), Span::Unknown());
        const bool isEntry = func->funcType_ == FunctionType::OPAQUE;
        logRegion_ = logVar;
        capacityParam_ = capacityVar;
        StmtPtr selectRegion;
        if (isEntry) {
            // Entry receives the whole buffer; both writers use this core's region
            auto region = OpRegistry::GetInstance().Create("block.sanitizer_log_region", {logVar, capacityVar},
                                                           Span::Unknown());
            auto regionVar = std::make_shared<Var>("sanitizer_log_region", region->GetType(), Span::Unknown());
            selectRegion = std::make_shared<AssignStmt>(std::vector<VarPtr>{regionVar}, region, Span::Unknown());
            logRegion_ = regionVar;
        }

        auto body = VisitStmt(func->body_);
        if (isEntry) {
            body = SeqStmts::Flatten({selectRegion, body}, func->span_);
            ++entryCount;
        }

        auto params = func->params_;
        params.push_back(logVar);
        params.push_back(capacityVar);
        newFunctions[name] = std::make_shared<Function>(func->name_, std::move(params), func->returnTypes_, body,
                                                        func->span_, func->funcType_, func->entry_, func->attrs_);
    }
    PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, entryCount == 1)
        << "sanitizer: expected exactly one Opaque entry function, found " << entryCount;
    return std::make_shared<Program>(std::move(newFunctions), program->name_, program->span_, program->debugInfo_);
}

} // namespace

Pass pass::Sanitizer()
{
    return CreateProgramPass(
        [](const ProgramPtr& program) -> ProgramPtr {
            PRO_PASS_INTERNAL_CHECK(npu::tile_fwk::InternalError::PASS_INNER_ERROR, program)
                << "Sanitizer pass cannot run on a null program";
            SanitizerInstrumenter instrumenter;
            return instrumenter.Instrument(program);
        },
        "Sanitizer");
}

} // namespace ir
} // namespace pypto
