/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <string>

#include "gtest/gtest.h"
#include "ir/transforms/io_text.h"

namespace pypto::codegen {
inline std::string ReadGolden(const std::filesystem::path& path)
{
    std::ifstream input(path);
    EXPECT_TRUE(input.is_open()) << path;
    std::ostringstream content;
    content << input.rdbuf();
    return content.str();
}

inline std::string CheckIrAndReadCce(const std::filesystem::path& path, std::initializer_list<ir::IRNodePtr> inputs)
{
    std::string text;
    for (const auto& node : inputs) {
        text += ir::TextDump(node);
        if (text.back() != '\n') {
            text += '\n';
        }
    }
    const auto irPath = path.parent_path() / path.stem();
    EXPECT_EQ(text, ReadGolden(irPath)) << irPath;
    return ReadGolden(path);
}

inline std::string ReadCceGolden(const std::string& filename, const ir::ProgramPtr& program)
{
    const auto source_dir = std::filesystem::path(IO_TEXT_TEST_DATA_DIR).parent_path().parent_path();
    return CheckIrAndReadCce(source_dir / "pypto_pro/codegen/cce/test_cce_codegen" / filename, {program});
}
} // namespace pypto::codegen
