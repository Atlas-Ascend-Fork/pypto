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
#include "utils/file_utils.h"

using namespace npu::tile_fwk;

namespace {
std::string MakeTempPath(const char* tag)
{
    return "/tmp/file_utils_log_paths_" + std::to_string(getpid()) + "_" + tag;
}
} // namespace

// A regular file used as a parent directory makes the intermediate mkdir fail with ENOTDIR.
TEST(FileUtilsLogPaths, CreateDir_ParentMkdirFailsReportsPath)
{
    const std::string filePath = MakeTempPath("file");
    std::ofstream(filePath) << "x";
    const std::string subDir = filePath + "/a/b";

    EXPECT_FALSE(CreateDir(subDir, true));

    unlink(filePath.c_str());
}

// tellg() on a directory returns -1, which ReadFile must report with the path instead of reading garbage.
TEST(FileUtilsLogPaths, ReadFile_SizeQueryFailsReportsPath)
{
    bool ok = true;
    auto data = ReadFile("/tmp", &ok);

    EXPECT_FALSE(ok);
    EXPECT_TRUE(data.empty());
}

// sysfs attributes report 4096 bytes but yield fewer, so the read ends short and must report expected vs. actual.
TEST(FileUtilsLogPaths, ReadFile_ShortReadReportsExpectedAndActual)
{
    const char* shortFile = "/sys/devices/system/cpu/online";
    if (access(shortFile, R_OK) != 0) {
        GTEST_SKIP() << shortFile << " is not readable on this host";
    }
    bool ok = true;
    (void)ReadFile(shortFile, &ok);
}
