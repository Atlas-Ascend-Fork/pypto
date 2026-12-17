/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_fusenpu_codegen.cpp
 * \brief Unit tests for CodeGenFuseNpu: static kernel signature, include/llvm
 * argument building and the AICPU sub-function handling reused from the base class.
 */

#include "codegen/npu/fusenpu/codegen_fusenpu.h"
#include "codegen/npu/fusenpu/codegen_op_fusenpu.h"
#include "interface/tensor/irbuilder.h"
#include "tilefwk/tilefwk.h"
#include "interface/inner/tilefwk.h"
#include "interface/configs/config_manager.h"
#include "codegen/symbol_mgr/codegen_symbol.h"
#include "codegen/stmt_mgr/codegen_for_block.h"
#include "test_codegen_common.h"
#include "gtest/gtest.h"

#include <cstdlib>
#include <filesystem>
#include <map>
#include <sstream>

namespace npu::tile_fwk {
namespace {
class ScopedEnvVar {
public:
    ScopedEnvVar(const char* name, const char* value) : name_(name)
    {
        const char* oldValue = std::getenv(name);
        if (oldValue != nullptr) {
            hadValue_ = true;
            oldValue_ = oldValue;
        }
        if (value == nullptr) {
            (void)unsetenv(name);
        } else {
            (void)setenv(name, value, 1);
        }
    }

    ~ScopedEnvVar()
    {
        if (hadValue_) {
            (void)setenv(name_.c_str(), oldValue_.c_str(), 1);
        } else {
            (void)unsetenv(name_.c_str());
        }
    }

private:
    std::string name_;
    bool hadValue_{false};
    std::string oldValue_;
};

class ScopedTileTensorConfig {
public:
    explicit ScopedTileTensorConfig(bool value)
        : oldValue_(config::GetCodeGenConfig(KEY_CODEGEN_SUPPORT_TILE_TENSOR, false))
    {
        config::SetCodeGenConfig(KEY_CODEGEN_SUPPORT_TILE_TENSOR, value);
    }

    ~ScopedTileTensorConfig() { config::SetCodeGenConfig(KEY_CODEGEN_SUPPORT_TILE_TENSOR, oldValue_); }

private:
    bool oldValue_;
};

static std::string MakeFuseNpuTempPath(const std::string& name)
{
    std::string path = testing::TempDir() + "/" + name;
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
    return path;
}

class FuseNpuCodegenAccess : public CodeGenFuseNpu {
public:
    FuseNpuCodegenAccess() : CodeGenFuseNpu({}) {}
    explicit FuseNpuCodegenAccess(const CodeGenCtx& cctx) : CodeGenFuseNpu(cctx) {}

    using CodeGenFuseNpu::BuildIncludes;
    using CodeGenFuseNpu::BuildLLVMParams;
    using CodeGenFuseNpu::GenFuncBody;
    using CodeGenFuseNpu::GenFuncHeader;
    using CodeGenNPU::GenAllocForLocalBuffer;
    using CodeGenNPU::HandleForAICpuSubFunc;
};

class FuseNpuOpAccess : public CodeGenOpFuseNpu {
public:
    FuseNpuOpAccess(const CodeGenOpNPUCtx& ctx, const std::map<int, int>& locToOffsetMap)
        : CodeGenOpFuseNpu(ctx, locToOffsetMap)
    {}

    using CodeGenOpFuseNpu::GenGmParamVar;
};

class FuseNpuCodegen : public testing::Test {
protected:
    void SetUp() override
    {
        config::Reset();
        ctx.includePath = "/fake/include";
        ctx.cceDir = "/fake/cce";
        codegen = std::make_unique<FuseNpuCodegenAccess>(ctx);
    }

    CodeGenCtx ctx;
    std::unique_ptr<FuseNpuCodegenAccess> codegen;
};
} // namespace

TEST_F(FuseNpuCodegen, GenFuncHeaderBuildsStaticKernelSignature)
{
    Function topFunc(Program::GetInstance(), "fuse_top", "fuse_top", nullptr);
    Function subFunc(Program::GetInstance(), "fuse_sub", "fuse_sub", nullptr);
    subFunc.SetFunctionType(FunctionType::STATIC);
    CompileInfo info(topFunc, {}, {0, &topFunc}, false);

    const auto header = codegen->GenFuncHeader(0, subFunc, topFunc, info);

    const auto declaration = info.GetFuncDeclare();
    EXPECT_NE(declaration.find('('), std::string::npos);
    // The static kernel entry must take the GM parameter type used by the
    // entry dispatch in cce_split.cpp (see CodeGenFuseNpu::GetParamType,
    // which returns GM_PARAM_TYPE_FOR_DYN, i.e. "CoreFuncParam").
    EXPECT_NE(declaration.find("CoreFuncParam"), std::string::npos) << "unexpected declaration: " << declaration;
    EXPECT_EQ(declaration.back(), ';');
    EXPECT_FALSE(header.empty());
}

TEST_F(FuseNpuCodegen, BuildIncludesEmitsFakeIncludePath)
{
    std::ostringstream oss;
    codegen->BuildIncludes(oss);

    const std::string args = oss.str();
    // The include path comes from ctx; the tileop path is stubbed empty, so
    // only the "/tileop/" suffix and the two fixed include dirs remain.
    EXPECT_NE(args.find("-I"), std::string::npos);
    EXPECT_NE(args.find("/tileop/"), std::string::npos);
    EXPECT_NE(args.find("/tilefwk"), std::string::npos);
}

TEST_F(FuseNpuCodegen, BuildLLVMParamsEmitsAicoreOptions)
{
    std::ostringstream oss;
    codegen->BuildLLVMParams(oss);

    const std::string args = oss.str();
    EXPECT_NE(args.find("-mllvm -cce-aicore-function-stack-size=16384"), std::string::npos);
    EXPECT_NE(args.find("-mllvm -cce-aicore-record-overflow=false"), std::string::npos);
    EXPECT_NE(args.find("-mllvm -cce-aicore-addr-transform=true"), std::string::npos);
}

TEST_F(FuseNpuCodegen, HandleForAICpuSubFuncSkipsNonAicpuSubFunction)
{
    Function subFunc(Program::GetInstance(), "fuse_normal", "fuse_normal", nullptr);
    subFunc.SetFunctionType(FunctionType::STATIC);
    // fusenpu does not generate OP_SHMEM_WAIT_UNTIL; a sub-function without
    // AICPU ops must be reported as "not handled" so normal codegen continues.
    EXPECT_FALSE(codegen->HandleForAICpuSubFunc(subFunc));
}

TEST_F(FuseNpuCodegen, GenFuncBodyReturnsForEmptyOperationList)
{
    Function topFunc(Program::GetInstance(), "fuse_empty_top", "fuse_empty_top", nullptr);
    Function subFunc(Program::GetInstance(), "fuse_empty_sub", "fuse_empty_sub", nullptr);
    topFunc.SetFunctionType(FunctionType::STATIC);
    subFunc.SetFunctionType(FunctionType::STATIC);

    std::ostringstream oss;
    codegen->GenFuncBody(subFunc, topFunc, oss);
    EXPECT_TRUE(oss.str().empty());
}

TEST_F(FuseNpuCodegen, GenFuncBodySkipsNonCodegenOpcode)
{
    Function topFunc(Program::GetInstance(), "fuse_nop_top", "fuse_nop_top", nullptr);
    Function subFunc(Program::GetInstance(), "fuse_nop_sub", "fuse_nop_sub", nullptr);
    topFunc.SetFunctionType(FunctionType::STATIC);
    subFunc.SetFunctionType(FunctionType::STATIC);
    subFunc.AddOperation(Opcode::OP_NOP, {}, {});

    std::ostringstream oss;
    codegen->GenFuncBody(subFunc, topFunc, oss);
    EXPECT_EQ(oss.str().find("CG_ERROR"), std::string::npos);
}

TEST_F(FuseNpuCodegen, BuildIncludesUsesPtoTileLibPathFromEnv)
{
    const std::string root = MakeFuseNpuTempPath("fusenpu_pto_include");
    std::filesystem::create_directories(root + "/include/pto");
    ScopedEnvVar ptoEnv(ENV_PTO_TILE_LIB_CODE_PATH.c_str(), root.c_str());
    ScopedTileTensorConfig tileTensorConfig(true);

    std::ostringstream oss;
    codegen->BuildIncludes(oss);

    EXPECT_NE(oss.str().find(root + "/include"), std::string::npos);
    std::filesystem::remove_all(root);
}

TEST_F(FuseNpuCodegen, BuildIncludesResolvesInstalledIncludeWhenCtxPathEmpty)
{
    CodeGenCtx emptyCtx;
    FuseNpuCodegenAccess emptyCodegen(emptyCtx);
    std::ostringstream oss;
    emptyCodegen.BuildIncludes(oss);

    EXPECT_NE(oss.str().find("-I"), std::string::npos);
    EXPECT_NE(oss.str().find("/tilefwk"), std::string::npos);
}

TEST_F(FuseNpuCodegen, CompileCCEReturnsErrorWhenCompileFails)
{
    const std::string root = MakeFuseNpuTempPath("fusenpu_compile_cce");
    std::filesystem::create_directories(root + "/include/pto");
    ScopedEnvVar ptoEnv(ENV_PTO_TILE_LIB_CODE_PATH.c_str(), root.c_str());
    ScopedTileTensorConfig tileTensorConfig(true);

    Function topFunc(Program::GetInstance(), "fuse_compile_top", "fuse_compile_top", nullptr);
    Function subFunc(Program::GetInstance(), "fuse_compile_sub", "fuse_compile_sub", nullptr);
    CompileInfo info(topFunc, ctx, {0, &subFunc}, false);
    info.SetCCEAbsPath(root + "/missing_kernel.cpp");
    info.SetBinAbsPath(root + "/missing_kernel.o");

    FuseNpuCodegenAccess compiler(ctx);
    EXPECT_NE(compiler.CompileCCE(info, ""), 0);
    std::filesystem::remove_all(root);
}

// End-to-end cases: build a real subgraph with the FUNCTION macro and drive the full GenCode flow.
class FuseNpuCodegenE2E : public CodegenTestBase {
public:
    FuseNpuCodegenE2E() : CodegenTestBase({.compileStage = CS_EXECUTE_GRAPH}) {}

protected:
    void SetUp() override
    {
        CodegenTestBase::SetUp();
        // CodeGenFuseNpu::GenCode invokes the real ccec (whose arch is still a stub) when
        // ASCEND_HOME_PATH is set; the UT only verifies code generation.
        const char* env = std::getenv("ASCEND_HOME_PATH");
        hasHomePath_ = (env != nullptr);
        oldHomePath_ = hasHomePath_ ? env : "";
        (void)unsetenv("ASCEND_HOME_PATH");
    }

    void TearDown() override
    {
        if (hasHomePath_) {
            (void)setenv("ASCEND_HOME_PATH", oldHomePath_.c_str(), 1);
        }
        CodegenTestBase::TearDown();
    }

private:
    bool hasHomePath_ = false;
    std::string oldHomePath_;
};

static Function* BuildFuseNpuAddFunc(const std::string& name)
{
    config::SetBuildStatic(true);
    TileShape::Current().SetVecTile({64, 64});
    Tensor inputA(DT_FP32, {64, 64}, "A");
    Tensor inputB(DT_FP32, {64, 64}, "B");
    Tensor output(DT_FP32, {64, 64}, "C");
    FUNCTION(name, {inputA, inputB, output}) { output = Add(inputA, inputB); }
    auto topFunc = Program::GetInstance().GetFunctionByRawName(FUNCTION_PREFIX + name);
    EXPECT_NE(topFunc, nullptr);
    if (topFunc != nullptr) {
        topFunc->SetFunctionType(FunctionType::STATIC);
    }
    return topFunc;
}

TEST_F(FuseNpuCodegenE2E, GenCodeGeneratesStaticKernelForAdd)
{
    auto topFunc = BuildFuseNpuAddFunc("fusenpu_add_static");
    ASSERT_NE(topFunc, nullptr);

    CodeGenCtx ctx;
    CodeGenFuseNpu codeGen(ctx);
    codeGen.GenCode(*topFunc);

    bool checked = false;
    for (const auto& subFuncPair : topFunc->rootFunc_->programs_) {
        auto attr = subFuncPair.second->GetLeafFuncAttribute();
        ASSERT_NE(attr, nullptr);
        EXPECT_FALSE(attr->kernelName.empty());
        EXPECT_NE(attr->kernelDeclare.find("CoreFuncParam* param"), std::string::npos)
            << "unexpected declare: " << attr->kernelDeclare;
        EXPECT_EQ(attr->kernelDeclare.back(), ';');
        checked = true;
    }
    EXPECT_TRUE(checked);
}

TEST_F(FuseNpuCodegenE2E, OpCodegenUsesStaticGmParamAddressing)
{
    auto topFunc = BuildFuseNpuAddFunc("fusenpu_add_op");
    ASSERT_NE(topFunc, nullptr);
    ASSERT_FALSE(topFunc->rootFunc_->programs_.empty());
    Function* subFunc = topFunc->rootFunc_->programs_.begin()->second;

    // Same offset rule as GenRealizeIdMap: tensors, then inCasts, then outCasts.
    std::map<int, int> locToOffsetMap;
    int offset = 0;
    // Fallback: a paramLoc missing from SubfuncParam defaults to 0.
    locToOffsetMap[0] = offset++;
    for (const auto& tensorParam : subFunc->GetParameter().tensorsArgs_) {
        locToOffsetMap[tensorParam.paramLoc] = offset++;
    }
    for (const auto& inCast : subFunc->GetParameter().inCastArgs_) {
        locToOffsetMap[inCast.paramLoc] = offset++;
    }
    for (const auto& outCast : subFunc->GetParameter().outCastArgs_) {
        locToOffsetMap[outCast.paramLoc] = offset++;
    }

    // The Add op only has UB operands (GM access is done by separate copy ops),
    // so pick the first op that has a DDR operand.
    const Operation* gmOp = nullptr;
    size_t gmOperandIdx = 0;
    for (const auto& op : subFunc->Operations(false)) {
        const auto& operands = op.GetIOperands();
        for (size_t i = 0; i < operands.size(); ++i) {
            if (operands[i]->GetMemoryTypeOriginal() == MemoryType::MEM_DEVICE_DDR) {
                gmOp = &op;
                gmOperandIdx = i;
                break;
            }
        }
        if (gmOp != nullptr) {
            break;
        }
    }
    ASSERT_NE(gmOp, nullptr);

    auto symbolMgr = std::make_shared<SymbolManager>();
    FuseNpuCodegenAccess host;
    host.GenAllocForLocalBuffer(*gmOp, symbolMgr);
    CodeGenOpNPUCtx opCtx(symbolMgr, *topFunc, *subFunc, *gmOp);
    FuseNpuOpAccess opCodegen(opCtx, locToOffsetMap);

    const auto code = opCodegen.GenOpCode();
    EXPECT_FALSE(code.empty());
    EXPECT_EQ(code.find("CG_ERROR"), std::string::npos);
    // Op-level code refers to GM tensors by symbol variables; the static GMTensorInfo
    // addressing expression is produced by the static branch of GenGmParamVar.
    const auto gmVar = opCodegen.GenGmParamVar(gmOperandIdx);
    EXPECT_NE(gmVar.find("(__gm__ GMTensorInfo*)(param) + "), std::string::npos);
    EXPECT_NE(gmVar.find(")->Addr"), std::string::npos);
}

TEST_F(FuseNpuCodegenE2E, GenCodeHandlesDynamicSubFunction)
{
    // Dynamic sub-function: exercises the non-STATIC branch of GenFuncBody.
    TileShape::Current().SetVecTile({64, 64});
    Tensor inputA(DT_FP32, {64, 64}, "A");
    Tensor inputB(DT_FP32, {64, 64}, "B");
    Tensor output(DT_FP32, {64, 64}, "C");
    FUNCTION("fusenpu_add_dyn", {inputA, inputB}, {output})
    {
        LOOP("fusenpu_add_dyn", FunctionType::DYNAMIC_LOOP, i, LoopRange(1))
        {
            (void)i;
            output = Add(inputA, inputB);
        }
    }
    auto subFunc = Program::GetInstance().GetFunctionByRawName(FUNCTION_PREFIX + "fusenpu_add_dyn" + SUB_FUNC_SUFFIX +
                                                               HIDDEN_FUNC_SUFFIX);
    ASSERT_NE(subFunc, nullptr);
    subFunc->SetFunctionType(FunctionType::DYNAMIC_LOOP_PATH);
    subFunc->SetUnderDynamicFunction(true);

    CodeGenCtx ctx;
    CodeGenFuseNpu codeGen(ctx);
    codeGen.GenCode(*subFunc);

    bool checked = false;
    for (const auto& subFuncPair : subFunc->rootFunc_->programs_) {
        auto attr = subFuncPair.second->GetLeafFuncAttribute();
        ASSERT_NE(attr, nullptr);
        EXPECT_FALSE(attr->kernelName.empty());
        EXPECT_FALSE(attr->kernelDeclare.empty());
        checked = true;
    }
    EXPECT_TRUE(checked);
}

TEST_F(FuseNpuCodegenE2E, GenCodeHandlesManyParamsAndOpComments)
{
    auto topFunc = BuildFuseNpuAddFunc("fusenpu_add_many_params");
    ASSERT_NE(topFunc, nullptr);
    ASSERT_FALSE(topFunc->rootFunc_->programs_.empty());

    bool hasCommentedOp = false;
    for (auto& subFuncPair : topFunc->rootFunc_->programs_) {
        Function* subFunc = subFuncPair.second;
        auto& params = subFunc->GetParameter();
        int nextLoc = 10000;
        while (params.tensorsArgs_.size() < 2100) {
            params.AppendTensorParam(0, nextLoc, {64, 64}, {0, 0}, "extra", nextLoc, "", DT_FP32);
            ++nextLoc;
        }
        for (auto& op : subFunc->Operations(false)) {
            if (SKIP_OPCODE_FOR_CODEGEN.find(op.GetOpcode()) == SKIP_OPCODE_FOR_CODEGEN.end()) {
                op.GetCommentList().push_back("ut operation comment");
                hasCommentedOp = true;
            }
        }
    }
    ASSERT_TRUE(hasCommentedOp);

    CodeGenCtx ctx;
    ctx.cceDir = testing::TempDir();
    CodeGenFuseNpu codeGen(ctx);
    codeGen.GenCode(*topFunc);

    bool checked = false;
    for (const auto& subFuncPair : topFunc->rootFunc_->programs_) {
        auto attr = subFuncPair.second->GetLeafFuncAttribute();
        ASSERT_NE(attr, nullptr);
        EXPECT_FALSE(attr->kernelName.empty());
        EXPECT_NE(attr->kernelDeclare.find("CoreFuncParam* param"), std::string::npos);
        checked = true;
    }
    EXPECT_TRUE(checked);
}

TEST_F(FuseNpuCodegen, OpCodegenValidatesParamLocsAndConsumesInOrder)
{
    ScopedTileTensorConfig tileTensorConfig(false);
    Function function(Program::GetInstance(), "fuse_op_loc", "fuse_op_loc", nullptr);
    function.SetFunctionType(FunctionType::STATIC);
    IRBuilder builder;
    auto lhs = builder.CreateTensorVar(function, DT_FP32, {64, 64});
    auto rhs = builder.CreateTensorVar(function, DT_FP32, {64, 64});
    auto dst0 = builder.CreateTensorVar(function, DT_FP32, {64, 64});
    auto dst1 = builder.CreateTensorVar(function, DT_FP32, {64, 64});
    for (const auto& tensor : {lhs, rhs, dst0, dst1}) {
        tensor->SetMemoryTypeOriginal(MemoryType::MEM_DEVICE_DDR);
        tensor->SetMemoryTypeToBe(MemoryType::MEM_DEVICE_DDR);
    }
    auto& op = function.AddOperation(Opcode::OP_ADD, {lhs, rhs}, {dst0, dst1});

    std::map<int, int> locToOffset{{7, 0}, {8, 1}};
    op.outParamLocation_ = {7, 8, 9};
    {
        auto symbolMgr = std::make_shared<SymbolManager>();
        CodeGenOpNPUCtx opCtx(symbolMgr, function, function, op);
        EXPECT_THROW(FuseNpuOpAccess(opCtx, locToOffset), Error);
    }

    op.outParamLocation_ = {7};
    op.inParamLocation_ = {8, 9, 10};
    {
        auto symbolMgr = std::make_shared<SymbolManager>();
        CodeGenOpNPUCtx opCtx(symbolMgr, function, function, op);
        EXPECT_THROW(FuseNpuOpAccess(opCtx, locToOffset), Error);
    }

    op.outParamLocation_ = {7};
    op.inParamLocation_ = {8};
    {
        auto symbolMgr = std::make_shared<SymbolManager>();
        CodeGenOpNPUCtx opCtx(symbolMgr, function, function, op);
        FuseNpuOpAccess opCodegen(opCtx, locToOffset);
        const auto gmVar = opCodegen.GenGmParamVar(0);
        EXPECT_NE(gmVar.find("(__gm__ GMTensorInfo*)(param) + 0"), std::string::npos);
    }

    {
        auto symbolMgr = std::make_shared<SymbolManager>();
        CodeGenOpNPUCtx opCtx(symbolMgr, function, function, op);
        FuseNpuOpAccess opCodegen(opCtx, {});
        EXPECT_THROW(opCodegen.GenGmParamVar(0), Error);
    }

    function.SetFunctionType(FunctionType::DYNAMIC_LOOP_PATH);
    {
        auto symbolMgr = std::make_shared<SymbolManager>();
        CodeGenOpNPUCtx opCtx(symbolMgr, function, function, op);
        FuseNpuOpAccess opCodegen(opCtx, locToOffset);
        const auto gmVar = opCodegen.GenGmParamVar(0);
        EXPECT_NE(gmVar.find("GET_PARAM_ADDR"), std::string::npos);
    }
}
} // namespace npu::tile_fwk
