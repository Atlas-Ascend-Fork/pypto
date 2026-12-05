/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include <gtest/gtest.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

#include "pypto_pro/backend/common/cann_runtime.h"

extern "C" {
int32_t pro_register_exception_dump_callback();
int32_t pro_register_dump_schema(const char* kernelName, int32_t numParams, const int32_t* kinds,
                                 const int32_t* tensorTypes, const int32_t* dataTypes, const int32_t* elementBits,
                                 const char* const* names, const char* const* dtypeNames, const int32_t* shapeCounts,
                                 const int64_t* flatShapes, const int32_t* flatDynamicSlots, const char* debugCmd);
int32_t pro_unregister_dump_schema(const char* kernelName);
int32_t pro_set_dump_runtime_info(const char* kernelName, uint32_t deviceId, void* stream, uint32_t blockDim,
                                  int32_t numSizes, const size_t* argSizes);
int32_t pro_test_make_directories(const char* path);
int32_t pro_test_exception_dump_callback_nullptr();
int32_t pro_test_exception_dump_callback_without_runtime_info(uint32_t* outRealSize, uint32_t* outMode);
int32_t pro_test_exception_dump_callback_with_runtime_info(const char* kernelName, void* argAddr, uint32_t argsSize,
                                                           void* bin, uint32_t deviceId, uint32_t streamId,
                                                           void** outArgAddr, uint32_t* outArgSize, void** outBin,
                                                           char* outKernelName, uint32_t kernelNameBufSize,
                                                           uint32_t* outExtraTensorNum, uint32_t* outMode,
                                                           uint32_t dumpCapacity = 1U, uint32_t* outRealSize = nullptr);
}

namespace {
void RegisterDynamicSchema(const char* kernelName, const char* debugCmd = "")
{
    int32_t kinds[] = {static_cast<int32_t>(pypto::backend::KernelParamKind::TENSOR),
                       static_cast<int32_t>(pypto::backend::KernelParamKind::SCALAR),
                       static_cast<int32_t>(pypto::backend::KernelParamKind::PTR)};
    int32_t tensorTypes[] = {0, 0, 0};
    int32_t dataTypes[] = {1, 9, 4};
    int32_t elementBits[] = {16, 64, 8};
    const char* names[] = {"input", "scale", "workspace"};
    const char* dtypeNames[] = {"DT_FP16", "DT_INT64", "DT_UINT8"};
    int32_t shapeCounts[] = {2, 0, 0};
    int64_t flatShapes[24] = {4, 0};
    int32_t flatDynamicSlots[24] = {-1, 3};
    ASSERT_EQ(pro_register_dump_schema(kernelName, 3, kinds, tensorTypes, dataTypes, elementBits, names, dtypeNames,
                                       shapeCounts, flatShapes, flatDynamicSlots, debugCmd),
              0);
    ASSERT_EQ(pro_set_dump_runtime_info(kernelName, 0, nullptr, 8, 0, nullptr), 1);
    size_t sizes[] = {64};
    ASSERT_EQ(pro_set_dump_runtime_info(kernelName, 0, nullptr, 8, 1, sizes), 0);
}
} // namespace

TEST(ExceptionDumpCallbackTest, RegisterCallbackReturnsResultCode)
{
    const int32_t ret = pro_register_exception_dump_callback();
    EXPECT_TRUE(ret == 0 || ret == -1);
}

TEST(ExceptionDumpCallbackTest, CallbackNullptrDumpInfoReturnsError)
{
    EXPECT_EQ(pro_test_exception_dump_callback_nullptr(), 1);
}

TEST(ExceptionDumpCallbackTest, CallbackWithoutRuntimeInfoProducesNoDump)
{
    uint32_t realSize = 1U;
    uint32_t mode = 1U;
    ASSERT_EQ(pro_test_exception_dump_callback_without_runtime_info(&realSize, &mode), 0);
    EXPECT_EQ(realSize, 0U);
    EXPECT_EQ(mode, 0U);
}

TEST(ExceptionDumpCallbackTest, RejectsInvalidSchemaAndRuntimeUpdates)
{
    const char kernelName[] = "PyPTO_InvalidSchemaKernel";
    int32_t kinds[] = {static_cast<int32_t>(pypto::backend::KernelParamKind::TENSOR)};
    int32_t tensorTypes[] = {0};
    int32_t dataTypes[] = {1};
    int32_t elementBits[] = {16};
    const char* names[] = {"input"};
    const char* dtypeNames[] = {"DT_FP16"};
    int32_t shapeCounts[] = {1};
    int64_t flatShapes[8] = {16};
    int32_t flatDynamicSlots[8] = {-1};
    const auto registerSchema = [&]() {
        return pro_register_dump_schema(kernelName, 1, kinds, tensorTypes, dataTypes, elementBits, names, dtypeNames,
                                        shapeCounts, flatShapes, flatDynamicSlots, "");
    };

    EXPECT_EQ(pro_register_dump_schema(nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, nullptr),
              1);
    EXPECT_EQ(pro_register_dump_schema(kernelName, -1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, nullptr),
              1);
    EXPECT_EQ(pro_register_dump_schema(kernelName, 1, nullptr, tensorTypes, dataTypes, elementBits, names, dtypeNames,
                                       shapeCounts, flatShapes, flatDynamicSlots, ""),
              1);
    kinds[0] = -1;
    EXPECT_EQ(registerSchema(), 1);
    kinds[0] = static_cast<int32_t>(pypto::backend::KernelParamKind::TENSOR);
    shapeCounts[0] = 9;
    EXPECT_EQ(registerSchema(), 1);
    shapeCounts[0] = 1;
    ASSERT_EQ(registerSchema(), 0);

    EXPECT_EQ(pro_set_dump_runtime_info(nullptr, 0, nullptr, 8, 0, nullptr), 1);
    EXPECT_EQ(pro_set_dump_runtime_info("PyPTO_MissingSchemaKernel", 0, nullptr, 8, 0, nullptr), 1);
    size_t size[] = {64};
    EXPECT_EQ(pro_set_dump_runtime_info(kernelName, 0, nullptr, 8, 1, size), 1);
    EXPECT_EQ(pro_set_dump_runtime_info(kernelName, 0, nullptr, 8, 0, nullptr), 0);
    EXPECT_EQ(pro_unregister_dump_schema(nullptr), 1);
    EXPECT_EQ(pro_unregister_dump_schema(kernelName), 0);
}

TEST(ExceptionDumpCallbackTest, CallbackWithoutSchemaDoesNotReturnStaleDumpInfo)
{
    const char kernelName[] = "PyPTO_NoSchemaKernel";
    uint64_t launchArgs[] = {0x1000U};
    uint32_t extraTensorNum = 99U;
    uint32_t mode = 99U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 0,
                                                                 0, nullptr, nullptr, nullptr, nullptr, 0,
                                                                 &extraTensorNum, &mode),
              0);
    EXPECT_EQ(extraTensorNum, 0U);
    EXPECT_EQ(mode, 0U);
}

TEST(ExceptionDumpCallbackTest, UnregisterSchemaPreventsStaleDumpInfo)
{
    const char kernelName[] = "PyPTO_UnregisteredSchemaKernel";
    RegisterDynamicSchema(kernelName);
    EXPECT_EQ(pro_unregister_dump_schema(kernelName), 0);

    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    uint32_t extraTensorNum = 99U;
    uint32_t mode = 99U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 0,
                                                                 0, nullptr, nullptr, nullptr, nullptr, 0,
                                                                 &extraTensorNum, &mode),
              0);
    EXPECT_EQ(extraTensorNum, 0U);
    EXPECT_EQ(mode, 0U);
}

TEST(ExceptionDumpCallbackTest, CallbackReconstructsDynamicTensorFromRegisteredSchema)
{
    const char kernelName[] = "PyPTO_SchemaKernel";
    RegisterDynamicSchema(kernelName);

    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    uint8_t kernelBinary[64] = {};
    void* outArgAddr = nullptr;
    uint32_t outArgSize = 0;
    void* outBin = nullptr;
    char outKernelName[1024] = {};
    uint32_t extraTensorNum = 0;
    uint32_t mode = 0;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(
                  kernelName, launchArgs, sizeof(launchArgs), kernelBinary, 0, 0, &outArgAddr, &outArgSize, &outBin,
                  outKernelName, sizeof(outKernelName), &extraTensorNum, &mode),
              0);

    EXPECT_EQ(outArgAddr, nullptr);
    EXPECT_EQ(outArgSize, 0U);
    EXPECT_EQ(outBin, nullptr);
    EXPECT_STREQ(outKernelName, kernelName);
    EXPECT_EQ(extraTensorNum, 2U);
    EXPECT_EQ(mode, 2U); // ADDITIONAL retains CANN's native all-core diagnostics.
}

TEST(ExceptionDumpCallbackTest, MultiCoreCapacitySupplementsNativeDiagnosticsAndRebuildsOnlyOnce)
{
    const std::string workPath = testing::TempDir();
    const std::string markerPath = workPath + "/pypto_exception_rebuild_count";
    std::remove(markerPath.c_str());
    const char kernelName[] = "PyPTO_MultiCoreSnapshotKernel";
    const std::string debugCmd = "printf x >> '" + markerPath + "'";
    RegisterDynamicSchema(kernelName, debugCmd.c_str());
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    uint8_t kernelBinary[64] = {};

    for (uint32_t capacity : {0U, 56U, 1U}) {
        uint32_t realSize = 99U;
        uint32_t extraTensorNum = 99U;
        uint32_t mode = 99U;
        void* outArgAddr = launchArgs;
        uint32_t outArgSize = sizeof(launchArgs);
        void* outBin = kernelBinary;
        ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(
                      kernelName, launchArgs, sizeof(launchArgs), kernelBinary, 0, 0, &outArgAddr, &outArgSize, &outBin,
                      nullptr, 0, &extraTensorNum, &mode, capacity, &realSize),
                  0);
        EXPECT_EQ(realSize, capacity == 0U ? 0U : 1U);
        EXPECT_EQ(extraTensorNum, capacity == 0U ? 0U : 2U);
        EXPECT_EQ(mode, capacity == 0U ? 0U : 2U);
        EXPECT_EQ(outArgAddr, nullptr);
        EXPECT_EQ(outArgSize, 0U);
        EXPECT_EQ(outBin, nullptr);
        if (capacity == 0U) {
            FILE* marker = std::fopen(markerPath.c_str(), "rb");
            EXPECT_EQ(marker, nullptr);
            if (marker != nullptr) {
                std::fclose(marker);
            }
        }
    }
    FILE* marker = std::fopen(markerPath.c_str(), "rb");
    ASSERT_NE(marker, nullptr);
    EXPECT_EQ(std::fgetc(marker), 'x');
    EXPECT_EQ(std::fgetc(marker), EOF);
    std::fclose(marker);
    std::remove(markerPath.c_str());
    EXPECT_EQ(pro_unregister_dump_schema(kernelName), 0);
}

TEST(ExceptionDumpCallbackTest, CallbackRejectsInvalidRuntimeArgumentsAndTensorExtents)
{
    const char kernelName[] = "PyPTO_InvalidRuntimeArgsKernel";
    RegisterDynamicSchema(kernelName);
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    const auto check = [&](void* args, uint32_t size, uint32_t expectedTensors, uint32_t expectedMode) {
        uint32_t extraTensorNum = 99U;
        uint32_t mode = 99U;
        EXPECT_EQ(
            pro_test_exception_dump_callback_with_runtime_info(kernelName, args, size, nullptr, 0, 0, nullptr, nullptr,
                                                               nullptr, nullptr, 0, &extraTensorNum, &mode),
            0);
        EXPECT_EQ(extraTensorNum, expectedTensors);
        EXPECT_EQ(mode, expectedMode);
    };

    check(nullptr, sizeof(launchArgs), 0U, 0U);
    check(launchArgs, 0U, 0U, 0U);
    check(launchArgs, 7U, 0U, 0U);
    check(launchArgs, 1024U * 1024U + 8U, 0U, 0U);
    check(launchArgs, sizeof(launchArgs) - sizeof(uint64_t), 1U, 2U); // Missing dynamic extent.
    check(launchArgs, 2U * sizeof(uint64_t), 0U, 2U);                 // Both Tensor and Ptr slots are incomplete.
    launchArgs[3] = 0U;
    check(launchArgs, sizeof(launchArgs), 1U, 2U);
    launchArgs[3] = static_cast<uint64_t>(INT64_MAX);
    check(launchArgs, sizeof(launchArgs), 1U, 2U); // 4 * extent overflows uint64_t.
    launchArgs[3] = 8U;
    launchArgs[0] = 0U;
    check(launchArgs, sizeof(launchArgs), 1U, 2U);
    launchArgs[2] = 0U;
    check(launchArgs, sizeof(launchArgs), 0U, 2U);
    EXPECT_EQ(pro_unregister_dump_schema(kernelName), 0);
}

TEST(ExceptionDumpCallbackTest, CallbackMatchesMangledKernelName)
{
    const char kernelName[] = "oob_load_tile_kernel";
    const char runtimeName[] = "_Z20oob_load_tile_kernelPDhPfS_S0_llllllll_mix_aiv";
    RegisterDynamicSchema(kernelName);
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    char outKernelName[1024] = {};
    uint32_t extraTensorNum = 0U;
    uint32_t mode = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(runtimeName, launchArgs, sizeof(launchArgs), nullptr,
                                                                 0, 0, nullptr, nullptr, nullptr, outKernelName,
                                                                 sizeof(outKernelName), &extraTensorNum, &mode),
              0);
    EXPECT_STREQ(outKernelName, kernelName);
    EXPECT_EQ(extraTensorNum, 2U);
    EXPECT_EQ(mode, 2U);
}

TEST(ExceptionDumpCallbackTest, CallbackWritesLaunchMetadataFromRuntimeArguments)
{
    const std::string workPath = testing::TempDir();
    ASSERT_NE(::setenv("ASCEND_WORK_PATH", workPath.c_str(), 1), -1);
    // The callback must create the dump directory itself.
    const std::string dumpDir = workPath + "/extra-info/data-dump/0";

    const char kernelName[] = "PyPTO_MetadataKernel";
    RegisterDynamicSchema(kernelName);
    size_t workspaceSize[] = {128};
    ASSERT_EQ(pro_set_dump_runtime_info(kernelName, 0, nullptr, 16, 1, workspaceSize), 0);
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    void* outArgAddr = nullptr;
    uint32_t outArgSize = 0U;
    uint32_t extraTensorNum = 0U;
    uint32_t mode = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 0,
                                                                 0, &outArgAddr, &outArgSize, nullptr, nullptr, 0,
                                                                 &extraTensorNum, &mode),
              0);
    EXPECT_EQ(outArgAddr, nullptr);
    EXPECT_EQ(outArgSize, 0U);
    EXPECT_EQ(extraTensorNum, 2U);
    EXPECT_EQ(mode, 2U);

    const std::string metaPath = dumpDir + "/PyPTO_MetadataKernel_launch_args.json";
    FILE* file = std::fopen(metaPath.c_str(), "rb");
    ASSERT_NE(file, nullptr);
    char buffer[1024] = {};
    const size_t size = std::fread(buffer, 1, sizeof(buffer) - 1U, file);
    std::fclose(file);
    const std::string metadata(buffer, size);
    EXPECT_NE(metadata.find("\"block_dim\":16"), std::string::npos);
    EXPECT_NE(metadata.find(
                  "\"name\":\"input\",\"kind\":\"ptr\",\"dtype\":\"DT_FP16\",\"addr\":4096,\"size\":64,\"shape\":[4,8],"
                  "\"dynamic_slots\":[-1,3],\"direction\":\"input\"}"),
              std::string::npos);
    EXPECT_NE(
        metadata.find(
            "\"name\":\"workspace\",\"kind\":\"ptr\",\"dtype\":\"DT_UINT8\",\"addr\":8192,\"size\":128,\"shape\":[],"
            "\"dynamic_slots\":[],\"direction\":\"input\"}"),
        std::string::npos);
    EXPECT_NE(metadata.find("\"value\":17"), std::string::npos);

    launchArgs[2] = 0U;
    launchArgs[3] = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 0,
                                                                 0, &outArgAddr, &outArgSize, nullptr, nullptr, 0,
                                                                 &extraTensorNum, &mode),
              0);
    file = std::fopen(metaPath.c_str(), "rb");
    ASSERT_NE(file, nullptr);
    const size_t unresolvedSize = std::fread(buffer, 1, sizeof(buffer) - 1U, file);
    std::fclose(file);
    const std::string unresolvedMeta(buffer, unresolvedSize);
    EXPECT_NE(unresolvedMeta.find(
                  "\"name\":\"workspace\",\"kind\":\"ptr\",\"dtype\":\"DT_UINT8\",\"addr\":0,\"size\":0,\"shape\":[],"
                  "\"is_null\":true,\"direction\":\"input\"}"),
              std::string::npos);
    EXPECT_NE(unresolvedMeta.find(
                  "\"name\":\"input\",\"kind\":\"ptr\",\"dtype\":\"DT_FP16\",\"addr\":0,\"size\":0,\"shape\":[],"
                  "\"is_null\":false,\"direction\":\"input\"}"),
              std::string::npos);

    ::unsetenv("ASCEND_WORK_PATH");
}

TEST(ExceptionDumpCallbackTest, WindowDoesNotPreventTensorDumpAndNonfiniteScalarMetadata)
{
    const std::string workPath = testing::TempDir();
    ASSERT_NE(::setenv("ASCEND_WORK_PATH", workPath.c_str(), 1), -1);
    // The callback must create the dump directory itself.
    const std::string dumpDir = workPath + "/extra-info/data-dump/0";

    const char kernelName[] = "PyPTO_WindowSchemaKernel";
    int32_t kinds[] = {static_cast<int32_t>(pypto::backend::KernelParamKind::WINDOW),
                       static_cast<int32_t>(pypto::backend::KernelParamKind::TENSOR),
                       static_cast<int32_t>(pypto::backend::KernelParamKind::SCALAR),
                       static_cast<int32_t>(pypto::backend::KernelParamKind::SCALAR),
                       static_cast<int32_t>(pypto::backend::KernelParamKind::SCALAR)};
    int32_t tensorTypes[] = {0, 0, 0, 0, 0};
    int32_t dataTypes[] = {4, 1, 0, 0, 0}; // uint8, float16, float32, float32, float32
    int32_t elementBits[] = {8, 16, 32, 32, 32};
    const char* names[] = {"window", "input", "nonfinite", "precise", "negative_zero"};
    const char* dtypeNames[] = {"DT_UINT8", "DT_FP16", "DT_FP32", "DT_FP32", "DT_FP32"};
    int32_t shapeCounts[] = {0, 1, 0, 0, 0};
    int64_t flatShapes[40] = {};
    flatShapes[8] = 16;
    int32_t flatDynamicSlots[40] = {};
    ASSERT_EQ(pro_register_dump_schema(kernelName, 5, kinds, tensorTypes, dataTypes, elementBits, names, dtypeNames,
                                       shapeCounts, flatShapes, flatDynamicSlots, ""),
              0);
    // The sidecar is only written for a launch whose state was recorded; this
    // kernel has no pointer-like arguments, so the recorded state carries no sizes.
    ASSERT_EQ(pro_set_dump_runtime_info(kernelName, 0, nullptr, 1, 0, nullptr), 0);
    uint64_t launchArgs[] = {0x3000U, 0x1000U, 0x7fc00000U, 0x3f9e0652U, 0x80000000U}; // NaN, 1.23456788f, -0.0f
    uint32_t extraTensorNum = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 0,
                                                                 0, nullptr, nullptr, nullptr, nullptr, 0,
                                                                 &extraTensorNum, nullptr),
              0);
    EXPECT_EQ(extraTensorNum, 1U);

    const std::string metaPath = dumpDir + "/PyPTO_WindowSchemaKernel_launch_args.json";
    FILE* file = std::fopen(metaPath.c_str(), "rb");
    ASSERT_NE(file, nullptr);
    char buffer[1024] = {};
    const size_t size = std::fread(buffer, 1, sizeof(buffer) - 1U, file);
    std::fclose(file);
    const std::string metadata(buffer, size);
    EXPECT_NE(metadata.find("\"kind\":\"window\""), std::string::npos);
    EXPECT_NE(metadata.find("\"value\":NaN"), std::string::npos);
    EXPECT_NE(metadata.find("\"value\":1.23456788"), std::string::npos);
    EXPECT_NE(metadata.find("\"name\":\"negative_zero\",\"kind\":\"scalar\",\"value\":-0."), std::string::npos);

    ::unsetenv("ASCEND_WORK_PATH");
}

TEST(ExceptionDumpCallbackTest, LaunchStateIsIsolatedPerStream)
{
    // Two streams of one kernel register different block dims; a fault on stream 1
    // must read stream 1's value, not the most recently written one.
    const std::string workPath = testing::TempDir();
    ASSERT_NE(::setenv("ASCEND_WORK_PATH", workPath.c_str(), 1), -1);
    const char kernelName[] = "PyPTO_PerStreamKernel";
    RegisterDynamicSchema(kernelName);
    size_t workspaceSize[] = {128};
    // No real stream handles exist in UT; nullptr resolves to stream id 0, so the
    // device id alone distinguishes the two launches here.
    ASSERT_EQ(pro_set_dump_runtime_info(kernelName, 0, nullptr, 1, 1, workspaceSize), 0);
    ASSERT_EQ(pro_set_dump_runtime_info(kernelName, 1, nullptr, 4, 1, workspaceSize), 0);
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    uint32_t extraTensorNum = 0U;
    uint32_t mode = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 1,
                                                                 0, nullptr, nullptr, nullptr, nullptr, 0,
                                                                 &extraTensorNum, &mode),
              0);
    const std::string metaPath = workPath + "/extra-info/data-dump/1/PyPTO_PerStreamKernel_launch_args.json";
    FILE* file = std::fopen(metaPath.c_str(), "rb");
    ASSERT_NE(file, nullptr) << "sidecar must land in the faulting device's directory";
    char buffer[1024] = {};
    const size_t size = std::fread(buffer, 1, sizeof(buffer) - 1U, file);
    std::fclose(file);
    const std::string metadata(buffer, size);
    EXPECT_NE(metadata.find("\"block_dim\":4"), std::string::npos);
    EXPECT_EQ(metadata.find("\"block_dim\":1"), std::string::npos);
}

TEST(ExceptionDumpCallbackTest, FaultWithoutLaunchStateSkipsMetadataInsteadOfGuessing)
{
    const std::string workPath = testing::TempDir();
    ASSERT_NE(::setenv("ASCEND_WORK_PATH", workPath.c_str(), 1), -1);
    const char kernelName[] = "PyPTO_NoStateKernel";
    RegisterDynamicSchema(kernelName);
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    uint32_t extraTensorNum = 0U;
    uint32_t mode = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 7,
                                                                 3, nullptr, nullptr, nullptr, nullptr, 0,
                                                                 &extraTensorNum, &mode),
              0);
    EXPECT_EQ(extraTensorNum, 0U);
    EXPECT_EQ(mode, 0U);
    const std::string metaPath = workPath + "/extra-info/data-dump/7/PyPTO_NoStateKernel_launch_args.json";
    EXPECT_EQ(::access(metaPath.c_str(), F_OK), -1) << "no launch state must mean no sidecar, never a guessed one";
}

TEST(ExceptionDumpCallbackTest, FaultWithoutLaunchStateStillProducesDebugArtifacts)
{
    // The sidecar needs block_dim from the launch state and is skipped without it, but the
    // -g rebuild and source copy do not; Error-PC symbolisation depends on them.
    const std::string workPath = testing::TempDir();
    ASSERT_NE(::setenv("ASCEND_WORK_PATH", workPath.c_str(), 1), -1);
    const char kernelName[] = "PyPTO_DebugOnlyKernel";
    const std::string dumpDir = workPath + "/extra-info/data-dump/3";
    const std::string marker = dumpDir + "/debug_cmd_ran";
    const std::string debugCmd = "mkdir -p __PYPTO_DUMP_DIR__ && touch __PYPTO_DUMP_DIR__/debug_cmd_ran";
    RegisterDynamicSchema(kernelName, debugCmd.c_str());
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    uint32_t extraTensorNum = 0U;
    uint32_t mode = 0U;
    ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs), nullptr, 3,
                                                                 0, nullptr, nullptr, nullptr, nullptr, 0,
                                                                 &extraTensorNum, &mode),
              0);
    EXPECT_EQ(extraTensorNum, 0U);
    EXPECT_EQ(::access((workPath + "/extra-info/data-dump/3/PyPTO_DebugOnlyKernel_launch_args.json").c_str(), F_OK),
              -1);
    EXPECT_EQ(::access(marker.c_str(), F_OK), 0) << "debug command must still run without launch state";
}

TEST(ExceptionDumpCallbackTest, FaultWithoutLaunchStateDoesNotReadPastTheStateTable)
{
    // Regression: the no-state branch used to fall through to `state = stateIt->second`
    // with stateIt == end(). A non-empty debug command makes the skipped path use the
    // copied schema, so an invalid read here would surface as a crash or garbage run.
    const std::string workPath = testing::TempDir();
    ASSERT_NE(::setenv("ASCEND_WORK_PATH", workPath.c_str(), 1), -1);
    const char kernelName[] = "PyPTO_NoStateDebugKernel";
    const std::string marker = workPath + "/extra-info/data-dump/5/debug_cmd_ran";
    const std::string debugCmd = "mkdir -p __PYPTO_DUMP_DIR__ && touch __PYPTO_DUMP_DIR__/debug_cmd_ran";
    RegisterDynamicSchema(kernelName, debugCmd.c_str());
    uint64_t launchArgs[] = {0x1000U, 17U, 0x2000U, 8U};
    uint32_t extraTensorNum = 99U;
    uint32_t mode = 99U;
    for (int i = 0; i < 2; ++i) { // second fault on the same device must not rebuild
        ASSERT_EQ(pro_test_exception_dump_callback_with_runtime_info(kernelName, launchArgs, sizeof(launchArgs),
                                                                     nullptr, 5, 9, nullptr, nullptr, nullptr, nullptr,
                                                                     0, &extraTensorNum, &mode),
                  0);
        EXPECT_EQ(extraTensorNum, 0U);
        EXPECT_EQ(mode, 0U);
    }
    EXPECT_EQ(::access((workPath + "/extra-info/data-dump/5/PyPTO_NoStateDebugKernel_launch_args.json").c_str(), F_OK),
              -1);
    EXPECT_EQ(::access(marker.c_str(), F_OK), 0);
}

TEST(ExceptionDumpCallbackTest, MakeDirectoriesCreatesMissingParentsAndAcceptsExisting)
{
    const std::string base = testing::TempDir() + "/pypto_mkdir_test";
    ::remove(base.c_str());
    const std::string deep = base + "/a/b/c";
    ASSERT_EQ(pro_test_make_directories(deep.c_str()), 1); // creates every missing level
    struct stat st = {};
    ASSERT_EQ(::stat(deep.c_str(), &st), 0);
    EXPECT_TRUE(S_ISDIR(st.st_mode));
    ASSERT_EQ(pro_test_make_directories(deep.c_str()), 1);          // already exists: not an error
    ASSERT_EQ(pro_test_make_directories((base + "/a").c_str()), 1); // exists: not an error
}

TEST(ExceptionDumpCallbackTest, MakeDirectoriesRejectsFileInPathComponent)
{
    const std::string base = testing::TempDir() + "/pypto_mkdir_file_test";
    ::remove(base.c_str());
    FILE* f = std::fopen(base.c_str(), "w"); // a plain file where a directory is needed
    ASSERT_NE(f, nullptr);
    std::fclose(f);
    EXPECT_EQ(pro_test_make_directories((base + "/child").c_str()), 0); // cannot descend through a file
    EXPECT_EQ(pro_test_make_directories(base.c_str()), 0);              // a plain file is not a directory either
    EXPECT_EQ(pro_test_make_directories(""), 0);                        // empty path is not a directory
    ::remove(base.c_str());
}
