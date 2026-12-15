/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pgo_vf_mock_plugin.cpp
 * \brief Test double of the pypto_pass_pgo_vf plugin. PGOVFRun routes on the exported
 *        PgoVfMockMode global so the PGOVF host-pass UTs can drive every restore path
 *        (fused / unselected / split / untagged / free-symbol outputs) without the real chain.
 */

#include "passes/block_graph_pass/pgo_vf/pgo_vf_api.h"

#include <any>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "interface/utils/common.h"
#include "ir/expr.h"
#include "ir/reg_op.h"
#include "ir/scalar_expr.h"
#include "ir/stmt.h"

// Mode table (documented for the tests in test_pgo_vf_pass.cpp):
// 0 FAILED, 1 echo input, 2 throw, 3 fused, 4 split, 5 untagged barriers, 6 wrong tag,
// 7 fused with a free int64 symbol, 8 fused with a free tile variable, 9 success without output,
// 10 fused with reversed params, 11 first call fused then FAILED, 12 barriers only, 13 empty body,
// 14 body that is not a statement sequence, 15 unit wrapped in a for loop with the barriers inside,
// 16 barriers split over the branches of an if, 17 fused with two free int64 symbols,
// 18 unit referencing a view parameter.
extern "C" {
int PgoVfMockMode = 0;
// Number of PGOVFRun calls in this process; the tests reset it when a case depends on the
// call ordinal (mode 11 fuses only the first call).
int PgoVfMockCallCount = 0;
}

namespace {
using namespace pypto::ir;

std::vector<int64_t> CollectOpMagics(const FunctionPtr& view)
{
    std::vector<int64_t> magics;
    auto body = std::dynamic_pointer_cast<const SeqStmts>(view->body_);
    if (body == nullptr) {
        return magics;
    }
    for (const auto& child : body->stmts_) {
        auto op = std::dynamic_pointer_cast<const TensorOpStmt>(child);
        if (op == nullptr) {
            continue;
        }
        for (const auto& [key, value] : op->StmtAttrsGet()) {
            if (key == "op_magic") {
                if (auto* magic = std::any_cast<int64_t>(&value)) {
                    magics.push_back(*magic);
                }
            }
        }
    }
    return magics;
}

StmtPtr MakeBarrier(const Span& span, int64_t magic)
{
    auto call = std::make_shared<Call>(std::string(VF_MEM_BAR), std::vector<ExprPtr>{}, span);
    call->kwargs_.emplace_back("op_tag", magic);
    return std::make_shared<AssignStmt>(std::vector<VarPtr>{}, call, span);
}

StmtPtr MakeBareBarrier(const Span& span)
{
    auto call = std::make_shared<Call>(std::string(VF_MEM_BAR), std::vector<ExprPtr>{}, span);
    return std::make_shared<AssignStmt>(std::vector<VarPtr>{}, call, span);
}

StmtPtr MakeUnit(const Span& span, const ExprPtr& unitArg)
{
    std::vector<ExprPtr> args;
    if (unitArg != nullptr) {
        args.push_back(unitArg);
    }
    auto call = std::make_shared<Call>("vf.mul", std::move(args), span);
    return std::make_shared<AssignStmt>(std::vector<VarPtr>{}, call, span);
}

FunctionPtr MakeOutput(const FunctionPtr& view, int unitCount, bool tagBarriers, int64_t tagBias,
                       const ExprPtr& unitArg, const std::vector<VarPtr>& params)
{
    const auto& span = view->span_;
    std::vector<StmtPtr> stmts;
    for (int i = 0; i < unitCount; i++) {
        stmts.push_back(MakeUnit(span, unitArg));
    }
    for (int64_t magic : CollectOpMagics(view)) {
        stmts.push_back(tagBarriers ? MakeBarrier(span, magic + tagBias) : MakeBareBarrier(span));
    }
    stmts.push_back(std::make_shared<ReturnStmt>(span));
    auto body = std::make_shared<SeqStmts>(std::move(stmts), span);
    return std::make_shared<const Function>(view->name_, params.empty() ? view->params_ : params, view->returnTypes_,
                                            body, span, FunctionType::SIMD_VF, false, view->attrs_);
}

ExprPtr MakeFreeSymbol(const Span& span, const std::string& name = "sym_a")
{
    return std::make_shared<Var>(name, std::make_shared<ScalarType>(DataType::INT64), span);
}

// The unit wrapped in a loop: the group's barriers live inside the loop body and the unit
// references a view parameter (a defined variable, not a free one).
StmtPtr MakeLoopUnit(const FunctionPtr& view, const Span& span)
{
    auto loopVar = std::make_shared<Var>("i", std::make_shared<ScalarType>(DataType::INT32), span);
    auto magics = CollectOpMagics(view);
    auto body = std::make_shared<SeqStmts>(
        std::vector<StmtPtr>{MakeBarrier(span, magics.empty() ? 0 : magics.front()),
                             MakeUnit(span, view->params_.empty() ? nullptr : view->params_.front())},
        span);
    return std::make_shared<ForStmt>(loopVar, std::make_shared<ConstInt>(0, DataType::INT32, span),
                                     std::make_shared<ConstInt>(1, DataType::INT32, span),
                                     std::make_shared<ConstInt>(1, DataType::INT32, span), std::vector<IterArgPtr>{},
                                     body, std::vector<VarPtr>{}, span);
}

ExprPtr MakeFreeTile(const Span& span)
{
    auto tileType = std::make_shared<TileType>(std::vector<int64_t>{4}, DataType::FP32, std::nullopt, std::nullopt);
    return std::make_shared<Var>("tile_free", tileType, span);
}
} // namespace

extern "C" const char* GetVersion() { return npu::tile_fwk::kPGOVFVersion; }

extern "C" npu::tile_fwk::Status PGOVFRun(const pypto::ir::ProgramPtr&, const pypto::ir::FunctionPtr& function,
                                          pypto::ir::ProgramPtr&, pypto::ir::FunctionPtr& outFunction)
{
    using namespace pypto::ir;
    PgoVfMockCallCount++;
    switch (PgoVfMockMode) {
        case 1: // echo: the chain selected no fused form (same function type)
            outFunction = function;
            return npu::tile_fwk::SUCCESS;
        case 2: // the chain's own checks throw on unusable input
            throw std::runtime_error("mock chain failure");
        case 3:
            outFunction = MakeOutput(function, 1, true, 0, nullptr, {});
            return npu::tile_fwk::SUCCESS;
        case 4: // two top-level units: the chain left the group split
            outFunction = MakeOutput(function, 2, true, 0, nullptr, {});
            return npu::tile_fwk::SUCCESS;
        case 5: // barriers without op_tag: unattributable output
            outFunction = MakeOutput(function, 1, false, 0, nullptr, {});
            return npu::tile_fwk::SUCCESS;
        case 6: // tag union does not equal the group's op magics
            outFunction = MakeOutput(function, 1, true, 1, nullptr, {});
            return npu::tile_fwk::SUCCESS;
        case 7: // free int64 symbol in the body: promoted to a trailing param
            outFunction = MakeOutput(function, 1, true, 0, MakeFreeSymbol(function->span_), {});
            return npu::tile_fwk::SUCCESS;
        case 8: // free tile variable in the body: the callee is not self-contained
            outFunction = MakeOutput(function, 1, true, 0, MakeFreeTile(function->span_), {});
            return npu::tile_fwk::SUCCESS;
        case 9: // success without an output function
            return npu::tile_fwk::SUCCESS;
        case 10: { // different param order: the callee is rebuilt from the group units
            std::vector<VarPtr> reversed(function->params_.rbegin(), function->params_.rend());
            outFunction = MakeOutput(function, 1, true, 0, nullptr, reversed);
            return npu::tile_fwk::SUCCESS;
        }
        case 11: // first group fused, later groups report failure
            if (PgoVfMockCallCount == 1) {
                outFunction = MakeOutput(function, 1, true, 0, nullptr, {});
                return npu::tile_fwk::SUCCESS;
            }
            return npu::tile_fwk::FAILED;
        case 12: // barriers only: no attributable top-level unit
            outFunction = MakeOutput(function, 0, true, 0, nullptr, {});
            return npu::tile_fwk::SUCCESS;
        case 14: // body is a bare statement instead of a sequence
            outFunction = std::make_shared<const Function>(function->name_, function->params_, function->returnTypes_,
                                                           MakeBareBarrier(function->span_), function->span_,
                                                           FunctionType::SIMD_VF);
            return npu::tile_fwk::SUCCESS;
        case 15: { // loop-wrapped unit
            const auto& span = function->span_;
            auto magics = CollectOpMagics(function);
            std::vector<StmtPtr> stmts{MakeLoopUnit(function, span)};
            for (size_t i = 1; i < magics.size(); i++) {
                stmts.push_back(MakeBarrier(span, magics[i]));
            }
            stmts.push_back(std::make_shared<ReturnStmt>(span));
            outFunction = std::make_shared<const Function>(function->name_, function->params_, function->returnTypes_,
                                                           std::make_shared<SeqStmts>(std::move(stmts), span), span,
                                                           FunctionType::SIMD_VF);
            return npu::tile_fwk::SUCCESS;
        }
        case 16: { // one unit: an if whose branches carry the group's barriers
            const auto& span = function->span_;
            auto magics = CollectOpMagics(function);
            std::vector<StmtPtr> thenStmts{MakeUnit(span, nullptr)};
            std::vector<StmtPtr> elseStmts;
            for (size_t i = 0; i < magics.size(); i++) {
                (i % 2 == 0 ? thenStmts : elseStmts).push_back(MakeBarrier(span, magics[i]));
            }
            auto cond = std::make_shared<ConstInt>(1, DataType::BOOL, span);
            std::vector<StmtPtr> stmts{std::make_shared<IfStmt>(
                cond, std::make_shared<SeqStmts>(std::move(thenStmts), span),
                elseStmts.empty() ? std::optional<StmtPtr>{} : std::make_shared<SeqStmts>(std::move(elseStmts), span),
                std::vector<VarPtr>{}, span)};
            stmts.push_back(std::make_shared<ReturnStmt>(span));
            outFunction = std::make_shared<const Function>(function->name_, function->params_, function->returnTypes_,
                                                           std::make_shared<SeqStmts>(std::move(stmts), span), span,
                                                           FunctionType::SIMD_VF);
            return npu::tile_fwk::SUCCESS;
        }
        case 17: { // two free int64 symbols: promoted in name order
            const auto& span = function->span_;
            std::vector<ExprPtr> args{MakeFreeSymbol(span, "sym_b"), MakeFreeSymbol(span, "sym_a")};
            auto call = std::make_shared<Call>("vf.mul", std::move(args), span);
            std::vector<StmtPtr> stmts{std::make_shared<AssignStmt>(std::vector<VarPtr>{}, call, span)};
            for (int64_t magic : CollectOpMagics(function)) {
                stmts.push_back(MakeBarrier(span, magic));
            }
            stmts.push_back(std::make_shared<ReturnStmt>(span));
            outFunction = std::make_shared<const Function>(function->name_, function->params_, function->returnTypes_,
                                                           std::make_shared<SeqStmts>(std::move(stmts), span), span,
                                                           FunctionType::SIMD_VF);
            return npu::tile_fwk::SUCCESS;
        }
        case 18: // unit references a view parameter: defined, never promoted
            outFunction = MakeOutput(function, 1, true, 0, function->params_.front(), {});
            return npu::tile_fwk::SUCCESS;
        case 13: // empty body: no attributable top-level unit
            outFunction = std::make_shared<const Function>(
                function->name_, function->params_, function->returnTypes_,
                std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, function->span_), function->span_,
                FunctionType::SIMD_VF);
            return npu::tile_fwk::SUCCESS;
        case 19: { // multiple loops, an untagged barrier and an explicit scalar parameter
            const auto& span = function->span_;
            auto params = function->params_;
            params.push_back(std::static_pointer_cast<const Var>(MakeFreeSymbol(span)));
            std::vector<StmtPtr> stmts{MakeLoopUnit(function, span), MakeBareBarrier(span),
                                       MakeLoopUnit(function, span), std::make_shared<ReturnStmt>(span)};
            outFunction = std::make_shared<const Function>(function->name_, std::move(params), function->returnTypes_,
                                                           std::make_shared<SeqStmts>(std::move(stmts), span), span,
                                                           FunctionType::SIMD_VF);
            return npu::tile_fwk::SUCCESS;
        }
        case 20: { // The same intermediate survives in two statements.
            auto body = std::static_pointer_cast<const SeqStmts>(function->body_);
            auto op = std::static_pointer_cast<const TensorOpStmt>(body->stmts_.front());
            // Symbol unification rebuilds the tile Var while preserving its name.
            const auto& tile = op->result_.front();
            auto rebuilt = std::make_shared<Var>(tile->name_, tile->GetType(), tile->span_);
            outFunction = MakeOutput(function, 2, false, 0, rebuilt, {});
            return npu::tile_fwk::SUCCESS;
        }
        case 21: { // The optimizer eliminates both the intermediate and its dynamic extent.
            const auto& params = function->params_;
            if (params.size() != 4 || !std::dynamic_pointer_cast<const TileType>(params[2]->GetType()) ||
                !std::dynamic_pointer_cast<const ScalarType>(params[3]->GetType())) {
                return npu::tile_fwk::FAILED;
            }
            const auto tile = std::static_pointer_cast<const TileType>(params[2]->GetType());
            if (!tile->tileView_ || tile->tileView_->validShape.at(0) != params[3]) {
                return npu::tile_fwk::FAILED;
            }
            outFunction = MakeOutput(function, 1, true, 0, params.front(), {});
            return npu::tile_fwk::SUCCESS;
        }
        case 0:
        default:
            return npu::tile_fwk::FAILED;
    }
}
