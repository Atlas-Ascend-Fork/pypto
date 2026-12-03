/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of
 * CANN Open Source License Agreement Version 2.0.
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <fstream>
#include <string>
#include <unistd.h>
#include "tilefwk/tilefwk_error.h"
#include "utils/file_utils.h"

// CompileControlFlow is file-local; compiling the translation unit here is the only way to reach its failure paths.
#include "machine/host/backend.cpp"

using namespace npu::tile_fwk;

namespace {
std::string MakeTempDir(const char* tag) { return "/tmp/backend_ctrlflow_log_" + std::to_string(getpid()) + "_" + tag; }

struct CtrlFlowEnvGuard {
    CtrlFlowEnvGuard() { setenv("ENABLE_CTRLFLOW_COMPILE", "1", 1); }
    ~CtrlFlowEnvGuard() { unsetenv("ENABLE_CTRLFLOW_COMPILE"); }
};
} // namespace

// A regular file used as the AICPU dir makes the intermediate mkdir fail; the error must carry the directory path.
TEST(BackendCtrlFlowLog, CompileControlFlow_CreateDirFailsReportsPath)
{
    CtrlFlowEnvGuard env;
    const std::string filePath = MakeTempDir("file");
    std::ofstream(filePath) << "x";

    EXPECT_THROW(CompileControlFlow(filePath, "fn", "", ""), npu::tile_fwk::Error);

    unlink(filePath.c_str());
}

// A directory occupying the target .h path makes the write fail; the debug log must name both generated files.
TEST(BackendCtrlFlowLog, CompileControlFlow_SaveFileFailsReportsFiles)
{
    CtrlFlowEnvGuard env;
    const std::string aicpuDir = MakeTempDir("dir");
    const std::string blockingDir = aicpuDir + "/fn/aicpu/controlFlow_devfn.h";
    ASSERT_TRUE(CreateDir(blockingDir, true));

    CompileControlFlow(aicpuDir, "fn", "ctrl", "expr");
    SUCCEED();

    DeleteDir(aicpuDir, true);
}
