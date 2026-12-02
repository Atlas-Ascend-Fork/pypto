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

#include <exception>
#include <initializer_list>
#include <memory>
#include <string>
#include "gtest/gtest.h"
#include "tilefwk/tilefwk.h"
#include "tilefwk/platform.h"
#include "interface/inner/tilefwk.h"
#include "interface/function/function.h"
#include "interface/operation/operation.h"
#include "interface/operation/operation_impl.h"
#include "interface/program/tilefwk_program.h"
#include "passes/tensor_graph_pass/expand_function.h"

class VectorLogValidationTest : public testing::Test {
protected:
    void SetUp() override
    {
        originalArch_ = npu::tile_fwk::Platform::Instance().GetSoc().GetNPUArch();
        npu::tile_fwk::Program::GetInstance().Reset();
        npu::tile_fwk::config::Reset();
        npu::tile_fwk::config::SetHostOption(npu::tile_fwk::COMPILE_STAGE, npu::tile_fwk::CS_TENSOR_GRAPH);
        npu::tile_fwk::Platform::Instance().GetSoc().SetNPUArch(npu::tile_fwk::NPUArch::DAV_2201);
    }

    void TearDown() override
    {
        npu::tile_fwk::Program::GetInstance().Reset();
        npu::tile_fwk::config::Reset();
        npu::tile_fwk::Platform::Instance().GetSoc().SetNPUArch(originalArch_);
    }

    template <typename Action>
    void ExpectDiagnostic(Action action, std::initializer_list<std::string> fragments)
    {
        try {
            action();
            FAIL() << "Expected a vector parameter diagnostic";
        } catch (const std::exception& error) {
            const std::string message = error.what();
            EXPECT_NE(message.find("CHECK FAILED:"), std::string::npos) << message;
            for (const auto& fragment : fragments) {
                EXPECT_NE(message.find(fragment), std::string::npos) << message;
            }
        }
    }

private:
    npu::tile_fwk::NPUArch originalArch_ = npu::tile_fwk::NPUArch::DAV_UNKNOWN;
};
