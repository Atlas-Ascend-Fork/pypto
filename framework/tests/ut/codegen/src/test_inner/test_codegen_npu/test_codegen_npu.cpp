/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_codegen_npu.cpp
 * \brief Unit test for codegen npu.
 */

#include "gtest/gtest.h"

#include <cstdarg>
#include <cstdio>
#include <sstream>

#include "codegen/npu/cloudnpu/codegen_cloudnpu.h"
#include "codegen/npu/litenpu/codegen_litenpu.h"
#include "codegen/utils/codegen_utils.h"
#include "interface/configs/config_manager.h"
#include "test_codegen_utils.h"

namespace npu::tile_fwk {

namespace {
std::string codegenLog;

int32_t CheckCodegenLogLevel(int32_t, int32_t, LogModule module) { return module == LogModule::CODEGEN; }

void __attribute__((format(printf, 3, 4))) RecordCodegenLog(int32_t, int32_t, const char* format, ...)
{
    char message[2048];
    va_list args;
    va_start(args, format);
    vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    codegenLog.append(message).append("\n");
}

class ScopedCodegenLog {
public:
    ScopedCodegenLog() : checkLevel_(LogFuncInfo::Instance().checkLevel), record_(LogFuncInfo::Instance().record)
    {
        codegenLog.clear();
        LogFuncInfo::Instance().checkLevel = CheckCodegenLogLevel;
        LogFuncInfo::Instance().record = RecordCodegenLog;
    }

    ~ScopedCodegenLog()
    {
        LogFuncInfo::Instance().checkLevel = checkLevel_;
        LogFuncInfo::Instance().record = record_;
    }

private:
    decltype(LogFuncInfo::checkLevel) checkLevel_;
    decltype(LogFuncInfo::record) record_;
};

class CloudCodegenForTest : public CodeGenCloudNPU {
public:
    CloudCodegenForTest() : CodeGenCloudNPU({}) {}
    using CodeGenNPU::DoCompileCmd;
    using CodeGenNPU::ExecuteParallelCompile;
    using CodeGenNPU::GenFuncBodyForSplit;
};

class LiteCodegenForTest : public CodeGenLiteNPU {
public:
    LiteCodegenForTest() : CodeGenLiteNPU({}) {}
    using CodeGenNPU::GenFuncBodyForSplit;
};
} // namespace

class TestCodeGenNPU : public ::testing::Test {};

TEST_F(TestCodeGenNPU, TestAppendVFOptions)
{
    std::ostringstream oss;

    // Case 1: platform != DAV_3510, should output nothing
    oss.str("");
    CodeGenNPU::AppendVFOptions(oss, NPUArch::DAV_2201, false);
    EXPECT_EQ(oss.str(), "");

    // Case 2: platform == DAV_3510, KEY_ENABLE_VF=false, output --cce-simd-vf-fusion=false
    oss.str("");
    config::SetPassGlobalConfig(KEY_ENABLE_VF, false);
    CodeGenNPU::AppendVFOptions(oss, NPUArch::DAV_3510, false);
    CheckStringExist("--cce-simd-vf-fusion=false", oss.str());

    // Case 5: platform == DAV_3510, isCube=true, output --cce-simd-vf-fusion=false
    oss.str("");
    config::SetPassGlobalConfig(KEY_ENABLE_VF, true);
    CodeGenNPU::AppendVFOptions(oss, NPUArch::DAV_3510, true);
    CheckStringExist("--cce-simd-vf-fusion=false", oss.str());
}

TEST_F(TestCodeGenNPU, EscapesNewlinesInLogPayload)
{
    EXPECT_EQ(EscapeCodegenLogNewlines(""), "");
    EXPECT_EQ(EscapeCodegenLogNewlines(R"(literal\n stays literal)"), R"(literal\n stays literal)");
    EXPECT_EQ(EscapeCodegenLogNewlines("first\r\nsecond\nthird\r"), R"(first\r\nsecond\nthird\r)");
}

TEST_F(TestCodeGenNPU, LogsFailedCompileCommandOnOneLine)
{
    CloudCodegenForTest codegen;
    ScopedCodegenLog capture;

    EXPECT_NE(codegen.DoCompileCmd("false\n"), 0);
    EXPECT_NE(codegenLog.find("Kernel compilation failed, ret = "), std::string::npos);
    EXPECT_NE(codegenLog.find("command: false\\n\n"), std::string::npos);
}

TEST_F(TestCodeGenNPU, IdentifiesInstructionOnlyCompilePaths)
{
    struct ResetConfig {
        ~ResetConfig() { config::Reset(); }
    } resetConfig;
    config::SetHostOption(COMPILE_STAGE, CS_CODEGEN_INSTRUCTION);
    CloudCodegenForTest codegen;
    ScopedCodegenLog capture;
    Function function(Program::GetInstance(), "instruction_only", "instruction_only", nullptr);

    codegen.CompileCode("false");
    codegen.ExecuteParallelCompile(function);
    EXPECT_NE(codegenLog.find("CompileCode: Compile stage terminates after codegen instruction."), std::string::npos);
    EXPECT_NE(codegenLog.find("ExecuteParallelCompile: Compile stage terminates after codegen instruction."),
              std::string::npos);
}

TEST_F(TestCodeGenNPU, LogsSkippedOperatorWithItsIdOnBothBackends)
{
    CloudCodegenForTest cloud;
    LiteCodegenForTest lite;
    ScopedCodegenLog capture;
    Function function(Program::GetInstance(), "skipped_op", "skipped_op", nullptr);
    function.SetFunctionType(FunctionType::STATIC);
    const auto opId = std::to_string(function.AddOperation(Opcode::OP_NOP, {}, {}).GetOpMagic());

    CceOriginalFunctionBody body;
    std::ostringstream code;
    cloud.GenFuncBodyForSplit(function, function, code, body);
    EXPECT_NE(codegenLog.find("Start codegen for op " + opId + ": "), std::string::npos);
    EXPECT_NE(codegenLog.find("Skip instruction codegen for op " + opId + "\n"), std::string::npos);

    codegenLog.clear();
    lite.GenFuncBodyForSplit(function, function, code, body);
    EXPECT_NE(codegenLog.find("Start codegen for op " + opId + ": "), std::string::npos);
    EXPECT_NE(codegenLog.find("Skip instruction codegen for op " + opId + "\n"), std::string::npos);
}

} // namespace npu::tile_fwk
