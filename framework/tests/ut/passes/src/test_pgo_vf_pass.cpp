/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_pgo_vf_pass.cpp
 * \brief UT for the PGOVF host pass. The plugin chain is replaced by the
 *        libpypto_pass_pgo_vf_mock.so test double (registered through the public
 *        PluginManager API before the pass first resolves the plugin), so every
 *        restore path - backfill, revert, promotion, multi-group isolation - runs
 *        against a controlled chain output.
 */

#ifdef PGO_VF_SKIP

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "interface/configs/config_manager.h"
#include "interface/configs/config_manager_ng.h"
#include "interface/function/function.h"
#include "interface/operation/opcode.h"
#include "interface/operation/call_simd_vf_op_attribute.h"
#include "interface/plugin/plugin.h"
#include "interface/program/tilefwk_program.h"
#include "interface/tensor/irbuilder.h"
#include "interface/utils/common.h"
#include "passes/block_graph_pass/pgo_vf/pgo_vf.h"
#include "passes/block_graph_pass/pgo_vf/pgo_vf_api.h"

#include "ir/type.h"
#include "symbolic_scalar_test_utils.h"
#include "tilefwk/error_manager.h"

// Mode/call-count globals of libpypto_pass_pgo_vf_mock.so (pgo_vf_mock_plugin.cpp).
extern "C" int PgoVfMockMode;
extern "C" int PgoVfMockCallCount;

namespace {

// Mode table of the mock plugin (pgo_vf_mock_plugin.cpp).
constexpr int kMockFailed = 0;
constexpr int kMockEcho = 1;
constexpr int kMockThrow = 2;
constexpr int kMockFused = 3;
constexpr int kMockSplit = 4;
constexpr int kMockUntagged = 5;
constexpr int kMockWrongTag = 6;
constexpr int kMockFreeScalar = 7;
constexpr int kMockFreeTile = 8;
constexpr int kMockNoOutput = 9;
constexpr int kMockReversedParams = 10;
constexpr int kMockFirstOnly = 11;
constexpr int kMockBarriersOnly = 12;
constexpr int kMockEmptyBody = 13;
constexpr int kMockNotSequence = 14;
constexpr int kMockLoopUnit = 15;
constexpr int kMockIfBarriers = 16;
constexpr int kMockTwoFreeScalars = 17;
constexpr int kMockParamUnit = 18;
constexpr int kMockTwoLoops = 19;
constexpr int kMockInternalTile = 20;
constexpr int kMockEliminateIntermediate = 21;

constexpr int kClusterA = 200000001;
constexpr int kClusterB = 200000002;

std::shared_ptr<npu::tile_fwk::Function> CreateRootFunction(const std::string& name)
{
    auto rootFunc = std::make_shared<npu::tile_fwk::Function>(npu::tile_fwk::Program::GetInstance(), name, name,
                                                              nullptr);
    rootFunc->rootFunc_ = rootFunc.get();
    rootFunc->SetGraphType(npu::tile_fwk::GraphType::BLOCK_GRAPH);
    return rootFunc;
}

std::shared_ptr<npu::tile_fwk::Function> CreateLeafFunction(npu::tile_fwk::Function& rootFunc, const std::string& name)
{
    auto leafFunc = std::make_shared<npu::tile_fwk::Function>(npu::tile_fwk::Program::GetInstance(), name, name,
                                                              &rootFunc);
    leafFunc->rootFunc_ = &rootFunc;
    leafFunc->SetGraphType(npu::tile_fwk::GraphType::BLOCK_GRAPH);
    leafFunc->SetFunctionType(npu::tile_fwk::FunctionType::STATIC);
    rootFunc.rootFunc_->programs_.emplace(leafFunc->GetFuncMagic(), leafFunc.get());
    return leafFunc;
}

npu::tile_fwk::LogicalTensorPtr MakeTile(npu::tile_fwk::DataType dtype = npu::tile_fwk::DT_FP32)
{
    const std::vector<int64_t> shape = {16, 16};
    auto tensor = npu::tile_fwk::IRBuilder().CreateTensorVar(dtype, shape,
                                                             npu::tile_fwk::CreateTestConstIntVector(shape));
    tensor->SetMemoryTypeOriginal(npu::tile_fwk::MemoryType::MEM_UB);
    tensor->memoryrange.start = 0;
    tensor->memoryrange.end = 0;
    tensor->memoryrange.memId = 1;
    return tensor;
}

std::vector<npu::tile_fwk::Operation*> OpList(npu::tile_fwk::Function& leaf)
{
    return leaf.Operations(false).DuplicatedOpList();
}

size_t CountSimdVfOps(npu::tile_fwk::Function& leaf)
{
    size_t count = 0;
    for (auto* op : OpList(leaf)) {
        if (op->GetOpcode() == npu::tile_fwk::Opcode::OP_CALL_SIMD_VF) {
            count++;
        }
    }
    return count;
}

class PgoVfPassTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        npu::tile_fwk::Program::GetInstance().Reset();
        // The NG scope carries the enable_pgo_vf default from tile_fwk_config.json, so the test
        // overrides it in the scope the pass reads instead of the classic config manager.
        npu::tile_fwk::ConfigManagerNg::CurrentScope()->AddValue("global.pass.enable_pgo_vf", std::any(true));
        root_ = CreateRootFunction("pgo_vf_root");
        leaf_ = CreateLeafFunction(*root_, "pgo_vf_leaf");
        PgoVfMockMode = kMockFailed;
        PgoVfMockCallCount = 0;
        ASSERT_TRUE(EnsureMockPluginRegistered());
    }

    void TearDown() override
    {
        npu::tile_fwk::ConfigManagerNg::CurrentScope()->AddValue("global.pass.enable_pgo_vf", std::any(false));
        PgoVfMockMode = kMockFailed;
        // ERROR reports queue up process-wide and the next thrown Error carries the first one:
        // flush the queue so the cases that exercise a failing path cannot leak into later tests.
        npu::tile_fwk::ErrorManager::Instance().OutputErrorMessage(true);
    }

    // One leaf, one two-op group: movein -> [exp -> sqrt] -> moveout, with the group stamped
    // cluster A. tA is the INPUT boundary tile, tB is group-internal, tC is the OUTPUT tile.
    void BuildStandardGroup()
    {
        using namespace npu::tile_fwk;
        tIn_ = MakeTile();
        tA_ = MakeTile();
        tB_ = MakeTile();
        tC_ = MakeTile();
        tOut_ = MakeTile();
        moveIn_ = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_TRANSPOSE_MOVEIN, {tIn_}, {tA_});
        expOp_ = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_EXP, {tA_}, {tB_});
        expOp_->SetAtomicScopeId(kClusterA);
        sqrtOp_ = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_SQRT, {tB_}, {tC_});
        sqrtOp_->SetAtomicScopeId(kClusterA);
        moveOut_ = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_TRANSPOSE_MOVEOUT, {tC_}, {tOut_});
        leaf_->AppendOutcast(tOut_, moveOut_->GetOpMagic(), 0);
        expMagic_ = expOp_->GetOpMagic();
        sqrtMagic_ = sqrtOp_->GetOpMagic();
        latencySum_ = expOp_->GetLatency() + sqrtOp_->GetLatency();
    }

    npu::tile_fwk::Status Run()
    {
        npu::tile_fwk::PGOVF pass;
        return pass.RunOnFunction(*root_);
    }

    npu::tile_fwk::CallSimdVfOpAttribute* FindVfAttribute()
    {
        for (auto* op : OpList(*leaf_)) {
            if (op->GetOpcode() == npu::tile_fwk::Opcode::OP_CALL_SIMD_VF) {
                return dynamic_cast<npu::tile_fwk::CallSimdVfOpAttribute*>(op->GetOpAttribute().get());
            }
        }
        return nullptr;
    }

    std::shared_ptr<npu::tile_fwk::Function> root_;
    std::shared_ptr<npu::tile_fwk::Function> leaf_;
    npu::tile_fwk::LogicalTensorPtr tIn_;
    npu::tile_fwk::LogicalTensorPtr tA_;
    npu::tile_fwk::LogicalTensorPtr tB_;
    npu::tile_fwk::LogicalTensorPtr tC_;
    npu::tile_fwk::LogicalTensorPtr tOut_;
    npu::tile_fwk::Operation* moveIn_{nullptr};
    npu::tile_fwk::Operation* expOp_{nullptr};
    npu::tile_fwk::Operation* sqrtOp_{nullptr};
    npu::tile_fwk::Operation* moveOut_{nullptr};
    // Absorbed ops are erased by a successful backfill: capture their identity up front.
    int expMagic_{0};
    int sqrtMagic_{0};
    int latencySum_{0};

private:
    static bool EnsureMockPluginRegistered()
    {
        // Registered once per process: GetExpandPlugin resolves whichever PluginPassPGOVF plugin
        // is registered first, so the mock replaces the not-implemented stub for the whole binary.
        static const bool registered = [] {
            auto& manager = npu::tile_fwk::PluginManager::GetInstance();
            return manager.AddSharedLibraryPlugin<npu::tile_fwk::PluginPassPGOVF>(
                "pgo_vf", "pypto_pass_pgo_vf_mock", npu::tile_fwk::kPGOVFVersion, "PGOVFRun");
        }();
        return registered;
    }
};

TEST_F(PgoVfPassTest, FusedGroupBackfillsOneSimdVfOp)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockFused;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);

    // One group in, one VF op out: the group ops are absorbed, the boundary ops survive and the
    // VF op is anchored at the group's position.
    const auto ops = OpList(*leaf_);
    ASSERT_EQ(ops.size(), 3U);
    EXPECT_EQ(ops[0], moveIn_);
    EXPECT_EQ(ops[1]->GetOpcode(), npu::tile_fwk::Opcode::OP_CALL_SIMD_VF);
    EXPECT_EQ(ops[2], moveOut_);
    EXPECT_EQ(CountSimdVfOps(*leaf_), 1U);

    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    EXPECT_EQ(attr->GetCalleeName(), "pgo_vf_leaf_vf");
    EXPECT_EQ(attr->GetVfFunc()->funcType_, pypto::ir::FunctionType::SIMD_VF);
    EXPECT_EQ(attr->GetVfFunc()->params_.size(), 2U);
    EXPECT_NE(attr->GetIrContentHash(), 0U);
    EXPECT_EQ(attr->GetOriginalOpMagics(), (std::vector<int>{expMagic_, sqrtMagic_}));
    EXPECT_EQ(
        attr->GetOriginalOpCodes(),
        (std::vector<std::string>{npu::tile_fwk::OpcodeManager::Inst().GetOpcodeStr(npu::tile_fwk::Opcode::OP_EXP),
                                  npu::tile_fwk::OpcodeManager::Inst().GetOpcodeStr(npu::tile_fwk::Opcode::OP_SQRT)}));
    // Boundary classification: tA is an INPUT (external producer), tC an OUTPUT (external consumer).
    ASSERT_EQ(attr->GetParams().size(), 2U);
    EXPECT_EQ(attr->GetParams()[0].kind, npu::tile_fwk::CallSimdVfOpAttribute::ParamKind::INPUT);
    EXPECT_EQ(attr->GetParams()[0].operandIndex, 0);
    EXPECT_EQ(attr->GetParams()[1].kind, npu::tile_fwk::CallSimdVfOpAttribute::ParamKind::OUTPUT);
    EXPECT_EQ(attr->GetParams()[1].operandIndex, 0);
    EXPECT_TRUE(attr->GetParams()[0].dynamicValidAxes.empty());
    // The VF op reports the absorbed latency and the operand wiring.
    EXPECT_EQ(ops[1]->GetIOperands(), (npu::tile_fwk::LogicalTensors{tA_}));
    EXPECT_EQ(ops[1]->GetOOperands(), (npu::tile_fwk::LogicalTensors{tC_}));
    EXPECT_EQ(ops[1]->GetLatency(), latencySum_);
    EXPECT_NE(attr->Dump().find("SIMD_VF(callee="), std::string::npos);

    // The leaf SSA dump lists the backfilled callee under a VF_CALLEE header keyed by the op magic,
    // with the body indented under it.
    const auto leafSSA = leaf_->DumpSSA();
    EXPECT_NE(leafSSA.find(std::string("VF_CALLEE[  0] !") + std::to_string(ops[1]->GetOpMagic()) +
                           " pgo_vf_leaf_vf\n    function pgo_vf_leaf_vf incast("),
              std::string::npos);
    EXPECT_NE(leafSSA.find("        vf.mem_bar("), std::string::npos);
}

TEST_F(PgoVfPassTest, FailedStatusRevertsGroup)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockFailed;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    EXPECT_EQ(CountSimdVfOps(*leaf_), 0U);
    const auto ops = OpList(*leaf_);
    ASSERT_EQ(ops.size(), 4U);
    EXPECT_EQ(ops[1], expOp_);
    EXPECT_EQ(ops[2], sqrtOp_);
}

TEST_F(PgoVfPassTest, EchoedBodyBackfills)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockEcho;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    EXPECT_EQ(attr->GetVfFunc()->funcType_, pypto::ir::FunctionType::SIMD_VF);
    ASSERT_EQ(attr->GetParams().size(), 3U);
    EXPECT_EQ(attr->GetParams().back().operandIndex, 0);
    EXPECT_EQ(attr->GetParams().back().kind, npu::tile_fwk::CallSimdVfOpAttribute::ParamKind::INPUT);
}

TEST_F(PgoVfPassTest, NoOutputRevertsGroup)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockNoOutput;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    EXPECT_EQ(CountSimdVfOps(*leaf_), 0U);
    EXPECT_EQ(OpList(*leaf_).size(), 4U);
}

TEST_F(PgoVfPassTest, ChainExceptionRevertsGroup)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockThrow;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    EXPECT_EQ(CountSimdVfOps(*leaf_), 0U);
    EXPECT_EQ(OpList(*leaf_).size(), 4U);
}

TEST_F(PgoVfPassTest, SplitOutputBackfills)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockSplit;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    EXPECT_EQ(attr->GetVfFunc()->funcType_, pypto::ir::FunctionType::SIMD_VF);
    EXPECT_EQ(attr->GetParams().size(), 2U);
}

TEST_F(PgoVfPassTest, UntaggedBarrierBackfills)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockUntagged;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    EXPECT_EQ(attr->GetVfFunc()->funcType_, pypto::ir::FunctionType::SIMD_VF);
    EXPECT_EQ(attr->GetParams().size(), 2U);
}

TEST_F(PgoVfPassTest, WrongTagBackfills)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockWrongTag;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    EXPECT_EQ(attr->GetVfFunc()->funcType_, pypto::ir::FunctionType::SIMD_VF);
    EXPECT_EQ(attr->GetParams().size(), 2U);
}

TEST_F(PgoVfPassTest, BarriersOnlyBackfills)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockBarriersOnly;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    EXPECT_EQ(attr->GetVfFunc()->funcType_, pypto::ir::FunctionType::SIMD_VF);
    EXPECT_EQ(attr->GetParams().size(), 2U);
}

TEST_F(PgoVfPassTest, EmptyBodyBackfills)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockEmptyBody;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    EXPECT_EQ(attr->GetVfFunc()->funcType_, pypto::ir::FunctionType::SIMD_VF);
    EXPECT_EQ(attr->GetParams().size(), 2U);
}

TEST_F(PgoVfPassTest, FreeScalarIsPromotedToTrailingParam)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockFreeScalar;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    ASSERT_EQ(attr->GetVfFunc()->params_.size(), 3U);
    EXPECT_EQ(attr->GetVfFunc()->params_.back()->name_, "sym_a");
}

TEST_F(PgoVfPassTest, FreeTileVariableKeepsBoundaryBindings)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockFreeTile;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    EXPECT_EQ(attr->GetVfFunc()->funcType_, pypto::ir::FunctionType::SIMD_VF);
    EXPECT_EQ(attr->GetParams().size(), 2U);
}

TEST_F(PgoVfPassTest, ProfilingReceivesScratchAndExtentButUnusedParamsAreDroppedOnReturn)
{
    using namespace npu::tile_fwk;
    BuildStandardGroup();
    tB_->UpdateDynValidShape({SymbolicScalar("rows"), SymbolicScalar(16)});
    PgoVfMockMode = kMockEliminateIntermediate;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    EXPECT_EQ(attr->GetParams().size(), 2U);
    EXPECT_EQ(attr->GetVfFunc()->params_.size(), 2U);
}

TEST_F(PgoVfPassTest, RetainedIntermediateBindsOneScratchTileWithItsValidAxes)
{
    using namespace npu::tile_fwk;
    BuildStandardGroup();
    tB_->memoryrange.memId = 2;
    tB_->UpdateDynValidShape({SymbolicScalar("rows"), SymbolicScalar(16)});
    PgoVfMockMode = kMockInternalTile;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    ASSERT_EQ(attr->GetParams().size(), 3U);
    ASSERT_EQ(attr->GetVfFunc()->params_.size(), 3U);
    const auto& scratch = attr->GetParams().back();
    EXPECT_EQ(scratch.kind, CallSimdVfOpAttribute::ParamKind::OUTPUT);
    EXPECT_EQ(scratch.operandIndex, 1);
    EXPECT_EQ(scratch.dynamicValidAxes, (std::vector<int>{0}));
    EXPECT_EQ(OpList(*leaf_)[1]->GetOOperands(), (LogicalTensors{tC_, tB_}));
}

TEST_F(PgoVfPassTest, RetainedIntermediateReusesInputSlice)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockInternalTile;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    ASSERT_EQ(attr->GetParams().size(), 3U);
    const auto& scratch = attr->GetParams().back();
    EXPECT_EQ(scratch.kind, npu::tile_fwk::CallSimdVfOpAttribute::ParamKind::INPUT);
    EXPECT_EQ(scratch.operandIndex, 0);
    EXPECT_EQ(OpList(*leaf_)[1]->GetOOperands().size(), 1U);
}

TEST_F(PgoVfPassTest, ReversedParamsRebuildCallee)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockReversedParams;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    // The callee is rebuilt with the view's parameter order even when the output differs.
    ASSERT_EQ(attr->GetVfFunc()->params_.size(), 2U);
    EXPECT_EQ(attr->GetParams().size(), 2U);
}

TEST_F(PgoVfPassTest, UngroupedOpsStayAndSecondGroupBackfills)
{
    using namespace npu::tile_fwk;
    BuildStandardGroup();
    auto tD = MakeTile();
    auto tE = MakeTile();
    auto tOutB = MakeTile();
    auto ungrouped = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_RECIPROCAL, {tC_}, {tD});
    auto recip = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_RECIPROCAL, {tD}, {tE});
    recip->SetAtomicScopeId(kClusterB);
    auto moveOutB = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_TRANSPOSE_MOVEOUT, {tE}, {tOutB});
    leaf_->AppendOutcast(tOutB, moveOutB->GetOpMagic(), 0);

    PgoVfMockMode = kMockFused;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 2U);

    // Ungrouped ops stay with the pipeline; the VF ops are anchored at their group positions and
    // the second group of the same leaf gets a deduplicated callee name.
    const auto ops = OpList(*leaf_);
    ASSERT_EQ(ops.size(), 6U);
    EXPECT_EQ(ops[0], moveIn_);
    EXPECT_EQ(ops[1]->GetOpcode(), Opcode::OP_CALL_SIMD_VF);
    EXPECT_EQ(ops[2], moveOut_);
    EXPECT_EQ(ops[3], ungrouped);
    EXPECT_EQ(ops[4]->GetOpcode(), Opcode::OP_CALL_SIMD_VF);
    EXPECT_EQ(ops[5], moveOutB);
    std::string secondCallee;
    for (auto* op : ops) {
        if (op->GetOpcode() == Opcode::OP_CALL_SIMD_VF) {
            auto* attr = dynamic_cast<CallSimdVfOpAttribute*>(op->GetOpAttribute().get());
            if (attr->GetCalleeName() != "pgo_vf_leaf_vf") {
                secondCallee = attr->GetCalleeName();
            }
        }
    }
    EXPECT_EQ(secondCallee, "pgo_vf_leaf_vf_2");
}

TEST_F(PgoVfPassTest, FailingSecondGroupKeepsFirstBackfill)
{
    using namespace npu::tile_fwk;
    BuildStandardGroup();
    auto tD = MakeTile();
    auto tE = MakeTile();
    auto tOutB = MakeTile();
    auto recip = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_RECIPROCAL, {tD}, {tE});
    recip->SetAtomicScopeId(kClusterB);
    auto moveOutB = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_TRANSPOSE_MOVEOUT, {tE}, {tOutB});
    leaf_->AppendOutcast(tOutB, moveOutB->GetOpMagic(), 0);

    // First group backfills, the second reports failure: the first VF op survives untouched.
    PgoVfMockCallCount = 0;
    PgoVfMockMode = kMockFirstOnly;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    const auto ops = OpList(*leaf_);
    ASSERT_EQ(ops.size(), 5U);
    EXPECT_EQ(ops[1]->GetOpcode(), Opcode::OP_CALL_SIMD_VF);
    EXPECT_EQ(ops[3], recip);
}

TEST_F(PgoVfPassTest, SplitClusterStaysUntouched)
{
    using namespace npu::tile_fwk;
    // An unstamped op between the cluster-A ops breaks the contiguity guard: one VF op would
    // reorder the leaf, so the cluster stays untouched.
    tIn_ = MakeTile();
    tA_ = MakeTile();
    tB_ = MakeTile();
    tC_ = MakeTile();
    tOut_ = MakeTile();
    moveIn_ = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_TRANSPOSE_MOVEIN, {tIn_}, {tA_});
    expOp_ = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_EXP, {tA_}, {tB_});
    expOp_->SetAtomicScopeId(kClusterA);
    auto ungrouped = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_RECIPROCAL, {tB_}, {tC_});
    sqrtOp_ = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_SQRT, {tC_}, {tOut_});
    sqrtOp_->SetAtomicScopeId(kClusterA);

    PgoVfMockMode = kMockFused;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    EXPECT_EQ(CountSimdVfOps(*leaf_), 0U);
    EXPECT_EQ(OpList(*leaf_).size(), 4U);
    EXPECT_EQ(OpList(*leaf_)[2], ungrouped);
}

TEST_F(PgoVfPassTest, UnsupportedDtypeSkipsGroup)
{
    using namespace npu::tile_fwk;
    BuildStandardGroup();
    auto tOdd = MakeTile(DT_FP8);
    auto tRes = MakeTile();
    auto odd = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_EXP, {tOdd}, {tRes});
    odd->SetAtomicScopeId(kClusterB);

    PgoVfMockMode = kMockFused;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    // The standard group still backfills; the FP8 group is skipped with a WARN.
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    EXPECT_EQ(OpList(*leaf_).size(), 4U);
}

TEST_F(PgoVfPassTest, InternalOnlyGroupIsSkipped)
{
    using namespace npu::tile_fwk;
    // A cycle keeps every tile internal to the group: no boundary tile, no view parameters.
    auto tX = MakeTile();
    auto tY = MakeTile();
    auto first = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_EXP, {tX}, {tY});
    first->SetAtomicScopeId(kClusterA);
    auto second = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_SQRT, {tY}, {tX});
    second->SetAtomicScopeId(kClusterA);

    PgoVfMockMode = kMockFused;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    EXPECT_EQ(CountSimdVfOps(*leaf_), 0U);
    EXPECT_EQ(OpList(*leaf_).size(), 2U);
}

TEST_F(PgoVfPassTest, NoClusterLeavesFunctionUntouched)
{
    using namespace npu::tile_fwk;
    BuildStandardGroup();
    expOp_->SetAtomicScopeId(-1);
    sqrtOp_->SetAtomicScopeId(-1);
    PgoVfMockMode = kMockFused;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    EXPECT_EQ(CountSimdVfOps(*leaf_), 0U);
    EXPECT_EQ(OpList(*leaf_).size(), 4U);
}

TEST_F(PgoVfPassTest, EmptyRootSucceeds)
{
    PgoVfMockMode = kMockFused;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    EXPECT_EQ(CountSimdVfOps(*leaf_), 0U);
}

TEST_F(PgoVfPassTest, ConfigDisabledSkipsPass)
{
    using namespace npu::tile_fwk;
    ConfigManagerNg::CurrentScope()->AddValue("global.pass.enable_pgo_vf", std::any(false));
    BuildStandardGroup();
    PgoVfMockMode = kMockFused;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    EXPECT_EQ(CountSimdVfOps(*leaf_), 0U);
    EXPECT_EQ(OpList(*leaf_).size(), 4U);
}

TEST_F(PgoVfPassTest, RootlessFunctionFails)
{
    using namespace npu::tile_fwk;
    auto loose = std::make_shared<Function>(Program::GetInstance(), "pgo_vf_loose", "pgo_vf_loose", nullptr);
    PGOVF pass;
    ASSERT_EQ(pass.RunOnFunction(*loose), FAILED);
}

TEST_F(PgoVfPassTest, NonSequenceBodyBackfills)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockNotSequence;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    EXPECT_EQ(attr->GetVfFunc()->funcType_, pypto::ir::FunctionType::SIMD_VF);
    EXPECT_EQ(attr->GetParams().size(), 2U);
}

TEST_F(PgoVfPassTest, TwoLoopsAndUntaggedBarrierShareOneVfCall)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockTwoLoops;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    const auto& func = attr->GetVfFunc();
    auto body = std::dynamic_pointer_cast<const pypto::ir::SeqStmts>(func->body_);
    ASSERT_NE(body, nullptr);
    ASSERT_EQ(body->stmts_.size(), 4U);
    EXPECT_NE(std::dynamic_pointer_cast<const pypto::ir::ForStmt>(body->stmts_[0]), nullptr);
    EXPECT_NE(std::dynamic_pointer_cast<const pypto::ir::AssignStmt>(body->stmts_[1]), nullptr);
    EXPECT_NE(std::dynamic_pointer_cast<const pypto::ir::ForStmt>(body->stmts_[2]), nullptr);
    EXPECT_NE(std::dynamic_pointer_cast<const pypto::ir::ReturnStmt>(body->stmts_[3]), nullptr);
    EXPECT_EQ(func->params_.size(), 2U);
}

TEST_F(PgoVfPassTest, LoopWrappedUnitBackfills)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockLoopUnit;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    EXPECT_EQ(attr->GetOriginalOpMagics(), (std::vector<int>{expMagic_, sqrtMagic_}));
    EXPECT_EQ(attr->GetVfFunc()->params_.size(), 2U);
}

TEST_F(PgoVfPassTest, IfBranchBarriersBackfills)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockIfBarriers;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    EXPECT_EQ(attr->GetOriginalOpMagics(), (std::vector<int>{expMagic_, sqrtMagic_}));
}

TEST_F(PgoVfPassTest, TwoFreeScalarsArePromotedInNameOrder)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockTwoFreeScalars;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    ASSERT_EQ(attr->GetVfFunc()->params_.size(), 4U);
    EXPECT_EQ(attr->GetVfFunc()->params_[2]->name_, "sym_a");
    EXPECT_EQ(attr->GetVfFunc()->params_[3]->name_, "sym_b");
}

TEST_F(PgoVfPassTest, ParameterReferenceIsNotPromoted)
{
    BuildStandardGroup();
    PgoVfMockMode = kMockParamUnit;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    // A unit that references a view parameter references a defined variable: nothing is promoted.
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    EXPECT_EQ(attr->GetVfFunc()->params_.size(), 2U);
}

TEST_F(PgoVfPassTest, EqualExpressionsShareViewVarsAndUnknownExtentsStayDistinct)
{
    using namespace npu::tile_fwk;
    BuildStandardGroup();
    leaf_->GetMutableDynParam("unused").dim = SymbolicScalar("width");
    leaf_->GetMutableDynParam("cols").dim = SymbolicScalar("width");
    leaf_->GetMutableDynParam("outCols").dim = SymbolicScalar("width");
    tA_->UpdateDynValidShape({SymbolicScalar("rows"), SymbolicScalar("cols")});
    tC_->UpdateDynValidShape({SymbolicScalar("outRows"), SymbolicScalar("outCols")});
    PgoVfMockMode = kMockEcho;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    const auto& params = attr->GetVfFunc()->params_;
    ASSERT_GE(params.size(), 2U);
    auto input = std::dynamic_pointer_cast<const pypto::ir::TileType>(params[0]->GetType());
    auto output = std::dynamic_pointer_cast<const pypto::ir::TileType>(params[1]->GetType());
    ASSERT_TRUE(input && input->tileView_ && output && output->tileView_);
    const auto& lhs = input->tileView_->validShape;
    const auto& rhs = output->tileView_->validShape;
    ASSERT_EQ(lhs.size(), 2U);
    ASSERT_EQ(rhs.size(), 2U);
    EXPECT_NE(lhs[0], rhs[0]);
    EXPECT_EQ(lhs[1], rhs[1]);
}

TEST_F(PgoVfPassTest, ShareOnlySlotsThatAgreeAtEveryCall)
{
    using namespace npu::tile_fwk;
    BuildStandardGroup();
    int base = 0;
    for (const auto* name : {"rows", "cols", "outRows", "outCols"}) {
        DynParamInfo info{1, 0, base, DynParamInfoType::VALID_SHAPE, 0, SymbolicScalar(), false, ""};
        leaf_->InsertDynParam(name, info);
        ++base;
    }
    for (int rows : {4, 8}) {
        auto& call = root_->AddOperation(Opcode::OP_CALL, {}, {});
        auto callAttr = std::make_shared<CallOpAttribute>();
        callAttr->SetCalleeMagicName(leaf_->GetMagicName());
        callAttr->GetLinearArgList() = {0, 0, 0, 0, rows, rows, rows, 4};
        call.SetOpAttribute(callAttr);
    }
    tA_->UpdateDynValidShape({SymbolicScalar("rows"), SymbolicScalar("cols")});
    tC_->UpdateDynValidShape({SymbolicScalar("outRows"), SymbolicScalar("outCols")});
    PgoVfMockMode = kMockEcho;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    const auto& params = attr->GetVfFunc()->params_;
    ASSERT_GE(params.size(), 2U);
    auto input = std::dynamic_pointer_cast<const pypto::ir::TileType>(params[0]->GetType());
    auto output = std::dynamic_pointer_cast<const pypto::ir::TileType>(params[1]->GetType());
    ASSERT_TRUE(input && input->tileView_ && output && output->tileView_);
    const auto& lhs = input->tileView_->validShape;
    const auto& rhs = output->tileView_->validShape;
    ASSERT_EQ(lhs.size(), 2U);
    ASSERT_EQ(rhs.size(), 2U);
    EXPECT_EQ(lhs[0], rhs[0]);
    EXPECT_NE(lhs[1], rhs[1]);
    EXPECT_EQ(attr->GetParams()[1].dynamicValidAxes, (std::vector<int>{0}));
}

TEST_F(PgoVfPassTest, ZeroExtentPropagatesThroughAliasesAndPartialLiteralsStayDynamic)
{
    using namespace npu::tile_fwk;
    BuildStandardGroup();
    leaf_->GetMutableDynParam("a").replacedSymbol = "b";
    leaf_->GetMutableDynParam("b").replacedSymbol = "z";
    leaf_->GetMutableDynParam("z").dim = SymbolicScalar(0);
    tA_->UpdateDynValidShape({SymbolicScalar("a"), SymbolicScalar("cols(8+1)")});
    PgoVfMockMode = kMockEcho;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    ASSERT_FALSE(attr->GetParams().empty());
    EXPECT_EQ(attr->GetParams().front().dynamicValidAxes, (std::vector<int>{1}));
}

TEST_F(PgoVfPassTest, SymbolicExtentsBecomeDynamicAxes)
{
    using namespace npu::tile_fwk;
    BuildStandardGroup();
    // Valid extents in every symbolic form: unbound symbol, dict-bound "name(value)" symbol, an
    // unbound "name(value)" literal, min/max/add/sub/mul expressions and an unset extent.
    auto dimX = SymbolicScalar("dim_x");
    auto dimY = SymbolicScalarTracker::Value(16, "dim_y");
    std::vector<SymbolicScalar> extents{dimX + dimY,     dimX - dimY,    dimX * dimY,
                                        dimX.Min(dimY),  dimX.Max(dimY), SymbolicScalar("dim_z(7)"),
                                        SymbolicScalar()};
    const std::vector<int64_t> shape(7, 2);
    auto tS = IRBuilder().CreateTensorVar(DT_FP32, shape, extents);
    auto tSOut = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto* symbolic = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_EXP, {tS}, {tSOut});
    symbolic->SetAtomicScopeId(kClusterB);
    // The backfill erases the op: capture its identity before the pass runs.
    const int symbolicMagic = symbolic->GetOpMagic();
    // The output tile is only a view parameter when the leaf observes it.
    leaf_->AppendOutcast(tSOut, symbolicMagic, 0);

    PgoVfMockMode = kMockFused;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 2U);
    // The input tile is a view parameter: every axis except the "dim_z(7)" literal stays dynamic.
    for (auto* op : OpList(*leaf_)) {
        if (op->GetOpcode() != Opcode::OP_CALL_SIMD_VF) {
            continue;
        }
        auto* attr = dynamic_cast<CallSimdVfOpAttribute*>(op->GetOpAttribute().get());
        ASSERT_NE(attr, nullptr);
        if (attr->GetOriginalOpMagics() == std::vector<int>{symbolicMagic}) {
            // Tiles are collected output-first, so look the bindings up by kind.
            ASSERT_EQ(attr->GetParams().size(), 2U);
            const auto& input = attr->GetParams()[0].kind == CallSimdVfOpAttribute::ParamKind::INPUT ?
                                    attr->GetParams()[0] :
                                    attr->GetParams()[1];
            const auto& output = attr->GetParams()[0].kind == CallSimdVfOpAttribute::ParamKind::OUTPUT ?
                                     attr->GetParams()[0] :
                                     attr->GetParams()[1];
            EXPECT_EQ(input.dynamicValidAxes, (std::vector<int>{0, 1, 2, 3, 4, 6}));
            EXPECT_TRUE(output.dynamicValidAxes.empty());
        }
    }
}

TEST_F(PgoVfPassTest, ScalarAndAxisAttributesRideTheView)
{
    using namespace npu::tile_fwk;
    // Four single-op groups, each carrying a differently typed SCALAR attribute; one of them
    // also carries an AXIS attribute. The attributes only ride the view, so the standard
    // backfill contract must hold for every group.
    std::vector<Operation*> ops;
    const std::vector<Element> scalars{Element(DT_FP32, 1.5), Element(DT_INT32, int32_t(-2)),
                                       Element(DT_UINT32, uint32_t(4)), Element()};
    for (size_t i = 0; i < scalars.size(); i++) {
        auto in = MakeTile();
        auto out = MakeTile();
        auto* op = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_EXP, {in}, {out});
        op->SetAtomicScopeId(kClusterA + static_cast<int>(i));
        if (scalars[i].GetDataType() != DT_BOTTOM) {
            op->SetAttribute("SCALAR", scalars[i]);
        } else {
            op->SetAttribute("SCALAR", int64_t(3));
        }
        if (i == 0) {
            op->SetAttribute("op_attr_AXIS", int64_t(1));
        }
        ops.push_back(op);
    }
    (void)ops;

    PgoVfMockMode = kMockFused;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    EXPECT_EQ(CountSimdVfOps(*leaf_), 4U);
    EXPECT_EQ(OpList(*leaf_).size(), 4U);
}

TEST_F(PgoVfPassTest, CalleeNameIsSanitized)
{
    using namespace npu::tile_fwk;
    root_ = CreateRootFunction("pgo_vf_root");
    leaf_ = CreateLeafFunction(*root_, "9leaf-x");
    // A tile without the full-UB-tile layout gets no memref: the view must still be built.
    const std::vector<int64_t> shape = {16, 16};
    auto tA = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto tB = IRBuilder().CreateTensorVar(DT_FP32, shape, CreateTestConstIntVector(shape));
    auto* op = &IRBuilder().CreateTensorOpStmt(*leaf_, Opcode::OP_EXP, {tA}, {tB});
    op->SetAtomicScopeId(kClusterA);

    PgoVfMockMode = kMockFused;
    ASSERT_EQ(Run(), npu::tile_fwk::SUCCESS);
    ASSERT_EQ(CountSimdVfOps(*leaf_), 1U);
    auto* attr = FindVfAttribute();
    ASSERT_NE(attr, nullptr);
    // '-' becomes '_' and the leading digit gets a prefix before the "_vf" suffix is appended.
    EXPECT_EQ(attr->GetCalleeName(), "vf_9leaf_x_vf");
}

} // namespace
#endif // PGO_VF_SKIP
