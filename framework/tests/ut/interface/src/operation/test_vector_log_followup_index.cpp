/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <exception>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "tilefwk/tilefwk.h"
#include "tilefwk/platform.h"
#include "interface/inner/tilefwk.h"
#include "interface/function/function.h"
#include "interface/program/tilefwk_program.h"

using namespace npu::tile_fwk;

namespace npu::tile_fwk {
void TiledOneHot(Function&, const TileShape&, const LogicalTensorPtr&, const LogicalTensorPtr&, int);
} // namespace npu::tile_fwk

class VectorLogFollowupIndexTest : public testing::Test {
protected:
    void SetUp() override
    {
        originalArch_ = Platform::Instance().GetSoc().GetNPUArch();
        Program::GetInstance().Reset();
        config::Reset();
        config::SetHostOption(COMPILE_STAGE, CS_TENSOR_GRAPH);
        Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_2201);
    }

    void TearDown() override
    {
        Program::GetInstance().Reset();
        config::Reset();
        Platform::Instance().GetSoc().SetNPUArch(originalArch_);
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
    NPUArch originalArch_ = NPUArch::DAV_UNKNOWN;
};

TEST_F(VectorLogFollowupIndexTest, IndexPutReportsValuesAndIndicesDimensions)
{
    Tensor self(DT_FP32, {4, 8});
    Tensor values(DT_FP32, {3, 8});
    Tensor indices(DT_INT32, {2});
    FUNCTION("IndexPutMismatchedValuesDimension", {self, values, indices})
    {
        ExpectDiagnostic([&] { IndexPut_(self, {indices}, values, false); },
                         {"valuesFirstDim should be equal to indicesShape, valuesFirstDim: 3, indicesShape: 2"});
    }
}

TEST_F(VectorLogFollowupIndexTest, OneHotReportsClassesAndLastAxisTile)
{
    Function function(Program::GetInstance(), "OneHotMismatchedTile", "OneHotMismatchedTile", nullptr);
    auto input = std::make_shared<LogicalTensor>(function, DT_INT32, std::vector<int64_t>{2});
    auto output = std::make_shared<LogicalTensor>(function, DT_INT64, std::vector<int64_t>{2, 4});
    TileShape tile;
    tile.SetVecTile(2, 3);
    ExpectDiagnostic(
        [&] { TiledOneHot(function, tile, input, output, 4); },
        {"The numClasses and last axis of tileshape should be equal, numClasses: 4", "last axis of tileshape: 3"});
}

TEST_F(VectorLogFollowupIndexTest, OneHotReportsNonPositiveClassCount)
{
    Tensor input(DT_INT32, {2});
    FUNCTION("OneHotInvalidClassCount", {input})
    {
        for (int numClasses : {0, -3}) {
            SCOPED_TRACE(numClasses);
            ExpectDiagnostic([&] { (void)OneHot(input, numClasses); },
                             {"numClasses must be greater than 0, but got " + std::to_string(numClasses)});
        }
    }
}
