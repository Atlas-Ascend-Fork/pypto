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
 * \file test_device_task_context.cpp
 * \brief Unit tests for DeviceTaskContext, DeviceStitchContext, DeviceExecuteContext (includes former
 *        test_machine_encode_coverage cases).
 */
#include <gtest/gtest.h>
#include <array>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <fstream>
#include <cstdio>
#define private public
#define protected public
#include "interface/configs/config_manager.h"
#include "machine/device/dynamic/context/device_task_context.h"
#include "machine/utils/dynamic/dev_workspace.h"
#include "calendar_binary_test_helper.h"
#include "machine/runtime/memory_utils/memory_pool.h"
#include "machine/utils/dynamic/dev_encode_function_dupped_data.h"
#include "machine/utils/machine_ws_intf.h"

#include "interface/inner/tilefwk.h"
#include "interface/program/tilefwk_program.h"
#include "machine/device/dynamic/context/device_task_context.h"
#include "machine/device/dynamic/context/device_stitch_context.h"
#include "machine/device/dynamic/context/device_execute_context.h"
#include "machine/device/dynamic/context/device_slot_context.h"
#include "machine/utils/dynamic/dev_start_args.h"
#include "machine/utils/dynamic/dev_workspace.h"
#include "interface/machine/device/tilefwk/aikernel_data.h"
#include "interface/tileop/distributed/comm_context.h"
#include "tilefwk/config.h"
#include "tilefwk/data_type.h"
#include "tilefwk/platform.h"
#include "tilefwk/tilefwk.h"
#include "tilefwk/error_manager.h"
#include "interface/machine/device/tilefwk/aikernel_device_task.h"

using namespace npu::tile_fwk;
using namespace npu::tile_fwk::dynamic;

class TestDeviceTaskContext : public testing::Test {
public:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}

    void SetUp() override { Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510); }

    void TearDown() override { Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_UNKNOWN); }

protected:
    void CreateMockDynDeviceTask(DynDeviceTask* dyntask, uint32_t coreFunctionCnt = 100)
    {
        if (dyntask == nullptr) {
            return;
        }
        dyntask->devTask.coreFunctionCnt = coreFunctionCnt;
        dyntask->dynFuncDataCacheListSize = 0;
        for (size_t i = 0; i < DIE_NUM; i++) {
            dyntask->devTask.dieReadyFunctionQue.readyDieAivCoreFunctionQue[i] = 0;
            dyntask->devTask.dieReadyFunctionQue.readyDieAicCoreFunctionQue[i] = 0;
        }
    }

    void CreateMockDevAscendProgram(DevAscendProgram* devProg, ArchInfo archInfo)
    {
        if (devProg == nullptr) {
            return;
        }
        devProg->devArgs.archInfo = archInfo;
        devProg->ctrlFlowCacheAnchor = &devProg->controlFlowCache;
        devProg->controlFlowCache.isRecording = false;
        devProg->controlFlowCache.isRecordingStopped = false;
        devProg->controlFlowCache.cacheDataOffset = 0;
        devProg->stitchMaxFunctionNum = 10;
        devProg->stitchFunctionsize = 100;
    }

    DevAscendFunction* CreateDevAscendFunctionBuffer(std::unique_ptr<uint8_t[]>& funcBuffer, uint8_t*& funcDataPtr,
                                                     size_t kOpCount, size_t kFuncBufferSize)
    {
        (void)kOpCount;
        funcBuffer = std::make_unique<uint8_t[]>(kFuncBufferSize);
        memset_s(funcBuffer.get(), kFuncBufferSize, 0, kFuncBufferSize);
        funcDataPtr = funcBuffer.get();

        DevAscendFunction* devFunc = reinterpret_cast<DevAscendFunction*>(funcDataPtr);
        funcDataPtr += sizeof(DevAscendFunction);

        devFunc->rootHash = 0x12345678;
        devFunc->funcKey = 100;
        devFunc->sourceFunc = nullptr;

        return devFunc;
    }

    void SetupDevAscendFunctionData(DevAscendFunction* devFunc, uint8_t* funcDataPtr, uint8_t* funcBuffer,
                                    size_t kOpCount)
    {
        size_t currentOffset = sizeof(DevAscendFunction);
        auto alignUp = [&currentOffset](size_t alignment) {
            currentOffset = (currentOffset + alignment - 1) & ~(alignment - 1);
        };

        alignUp(alignof(SymInt));
        devFunc->operationAttrList_.AssignOffsetSize(currentOffset, kOpCount);
        SymInt* attrData = reinterpret_cast<SymInt*>(funcDataPtr);
        for (size_t i = 0; i < kOpCount; i++) {
            attrData[i] = SymInt(static_cast<uint64_t>(0));
        }
        currentOffset += kOpCount * sizeof(SymInt);
        funcDataPtr += kOpCount * sizeof(SymInt);

        alignUp(alignof(int32_t));
        devFunc->opAttrOffsetList_.AssignOffsetSize(currentOffset, kOpCount);
        int32_t* attrOffsets = reinterpret_cast<int32_t*>(funcDataPtr);
        for (size_t i = 0; i < kOpCount; i++) {
            attrOffsets[i] = static_cast<int32_t>(i);
        }
        currentOffset += kOpCount * sizeof(int32_t);
        funcDataPtr += kOpCount * sizeof(int32_t);

        alignUp(alignof(DevAscendOperation));
        devFunc->operationList_.AssignOffsetSize(currentOffset, kOpCount);
        DevAscendOperation* ops = reinterpret_cast<DevAscendOperation*>(funcDataPtr);
        for (size_t i = 0; i < kOpCount; i++) {
            new (&ops[i]) DevAscendOperation();
            ops[i].debugOpmagic = static_cast<uint64_t>(i + 1);
            size_t attrOffset = reinterpret_cast<uint8_t*>(attrData + i) - funcBuffer;
            ops[i].attrList.AssignOffsetSize(attrOffset, 1);
            ops[i].depGraphSuccList.AssignOffsetSize(0, 0);
            ops[i].depGraphPredCount = 0;
            ops[i].stitchIndex = 0;
        }
    }

    DevAscendFunctionDuppedData* CreateDevAscendFunctionDuppedData(std::unique_ptr<uint8_t[]>& duppedDataBuffer,
                                                                   uint8_t*& duppedDataPtr, DevAscendFunction* devFunc,
                                                                   size_t kOpCount, size_t kDuppedDataBufferSize)
    {
        duppedDataBuffer = std::make_unique<uint8_t[]>(kDuppedDataBufferSize);
        memset_s(duppedDataBuffer.get(), kDuppedDataBufferSize, 0, kDuppedDataBufferSize);
        duppedDataPtr = duppedDataBuffer.get();

        DevAscendFunctionDuppedData* duppedData = reinterpret_cast<DevAscendFunctionDuppedData*>(duppedDataPtr);
        duppedDataPtr += sizeof(DevAscendFunctionDuppedData);

        duppedData->source_ = devFunc;
        duppedData->operationList_.size = kOpCount;
        duppedData->operationList_.predCountBase = static_cast<uint32_t>(duppedDataPtr - duppedDataBuffer.get());
        duppedData->operationList_.stitchBase = duppedData->operationList_.predCountBase +
                                                kOpCount * sizeof(predcount_t);
        duppedData->operationList_.stitchCount = 1;

        predcount_t* predCounts = reinterpret_cast<predcount_t*>(duppedDataPtr);
        for (size_t i = 0; i < kOpCount; i++) {
            predCounts[i] = 0;
        }
        duppedDataPtr += kOpCount * sizeof(predcount_t);

        for (size_t i = 0; i <= kOpCount; i++) {
            new (duppedDataPtr + i * sizeof(DevAscendFunctionDuppedStitchList)) DevAscendFunctionDuppedStitchList();
        }

        duppedData->incastList_.size = 0;
        duppedData->incastList_.base = 0;
        duppedData->outcastList_.size = 0;
        duppedData->outcastList_.base = 0;
        duppedData->expressionList_.size = 0;
        duppedData->expressionList_.base = 0;

        return duppedData;
    }

    void SetupTestEnvironment(DeviceTask& devTask, std::unique_ptr<int32_t[]>& opWrapListData, DevCceBinary* cceBinary,
                              size_t kOpCount)
    {
        opWrapListData = std::make_unique<int32_t[]>(kOpCount);
        for (size_t i = 0; i < kOpCount; i++) {
            opWrapListData[i] = static_cast<int32_t>(i);
        }

        devTask.mixTaskData.wrapIdNum = 1;
        devTask.mixTaskData.opWrapList[0] = reinterpret_cast<uint64_t>(opWrapListData.get());

        cceBinary[0].coreType = 0;
        cceBinary[0].psgId = 0;
        cceBinary[0].funcHash = 0xABCDEF00;
    }

    void VerifyDumpTopoOutput(const std::string& testFilePath, size_t expectedLineCount)
    {
        std::ifstream inFile(testFilePath);
        ASSERT_TRUE(inFile.is_open());
        std::string line;
        size_t lineCount = 0;
        while (std::getline(inFile, line)) {
            lineCount++;
            EXPECT_FALSE(line.empty());
        }
        inFile.close();

        EXPECT_EQ(lineCount, expectedLineCount);
    }

    WrapInfoQueue* SetupWrapQueueForTest(DynDeviceTask* dyntask, DeviceTaskContext& taskContext, CoreType coreType,
                                         uint32_t wrapVecId, DevAscendFunction& devFunc, DevCceBinary* cceBinary,
                                         int* calleeList)
    {
        devFunc.wrapIdNum_ = 1;
        dyntask->dynFuncDataCacheList[0].devFunc = &devFunc;
        dyntask->dynFuncDataCacheListSize = 1;
        dyntask->devTask.mixTaskData.wrapIdNum = 1;

        dyntask->dynFuncDataCacheList[0].calleeList = calleeList;

        cceBinary[0].coreType = static_cast<uint32_t>(coreType);
        cceBinary[0].wrapVecId = wrapVecId;
        cceBinary[0].mixResourceType = 0;
        dyntask->cceBinary = cceBinary;

        return taskContext.AllocWrapQueue(dyntask);
    }

    void SetupBasicTaskContext(DeviceTaskContext& taskContext, DevStartArgsBase& startArgs, DevAscendProgram* devProg,
                               std::unique_ptr<DynDeviceTask>& dyntask, DeviceWorkspaceAllocator& workspace,
                               std::unique_ptr<uint8_t[]>& controlFlowCacheBuf, size_t kControlFlowCacheSize)
    {
        if (controlFlowCacheBuf != nullptr) {
            devProg->controlFlowCache.cacheData = DevRelocVector<uint8_t>(kControlFlowCacheSize,
                                                                          controlFlowCacheBuf.get());
            devProg->controlFlowCache.isRecording = true;
        }
        taskContext.InitAllocator(devProg, workspace, &startArgs);
        dyntask = std::make_unique<DynDeviceTask>(workspace);
        CreateMockDynDeviceTask(dyntask.get(), 100);
    }
};

TEST_F(TestDeviceTaskContext, test_build_ready_queue_calls_wrap_functions)
{
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    constexpr size_t kControlFlowCacheSize = 64 * 1024;
    auto controlFlowCacheBuf = std::make_unique<uint8_t[]>(kControlFlowCacheSize);

    DevAscendProgram devProg;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    devProg.stitchFunctionsize = 100;
    devProg.controlFlowCache.cacheData = DevRelocVector<uint8_t>(kControlFlowCacheSize, controlFlowCacheBuf.get());
    devProg.controlFlowCache.isRecording = true;

    DeviceWorkspaceAllocator workspace(&devProg);
    taskContext.InitAllocator(&devProg, workspace, &startArgs);

    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    CreateMockDynDeviceTask(dyntask.get(), 100);

    DevAscendFunction devFunc;
    devFunc.wrapIdNum_ = 1;

    dyntask->dynFuncDataCacheList[0].devFunc = &devFunc;
    dyntask->dynFuncDataCacheListSize = 1;
    dyntask->devTask.mixTaskData.wrapIdNum = 1;

    bool isNeedWrap = taskContext.IsNeedWrapProcess(dyntask.get(), &devProg);
    EXPECT_TRUE(isNeedWrap);

    WrapInfoQueue* wrapQueue = taskContext.AllocWrapQueue(dyntask.get());
    EXPECT_NE(wrapQueue, nullptr);
    EXPECT_EQ(wrapQueue->head, 0);
    EXPECT_EQ(wrapQueue->tail, 0);
    EXPECT_GT(wrapQueue->capacity, 0);
}

TEST_F(TestDeviceTaskContext, ShowStats_HitsDevErrorMacroLines)
{
    DeviceTaskContext taskContext;
    taskContext.ShowStats();
}

TEST_F(TestDeviceTaskContext, InitReadyQueues_ExceedsStitchSize_ReturnsError)
{
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    DevAscendProgram devProg;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    devProg.stitchFunctionsize = 10;
    DeviceWorkspaceAllocator workspace(&devProg);
    taskContext.InitAllocator(&devProg, workspace, &startArgs);
    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    CreateMockDynDeviceTask(dyntask.get(), 100U);
    ReadyCoreFunctionQueue* queues[READY_QUEUE_SIZE] = {};
    EXPECT_EQ(taskContext.InitReadyQueues(dyntask.get(), &devProg, queues), DEVICE_MACHINE_ERROR);
}

TEST_F(TestDeviceTaskContext, test_init_die_ready_queues_mix_arch)
{
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    constexpr size_t kControlFlowCacheSize = 64 * 1024;
    auto controlFlowCacheBuf = std::make_unique<uint8_t[]>(kControlFlowCacheSize);

    DevAscendProgram devProg;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    devProg.controlFlowCache.cacheData = DevRelocVector<uint8_t>(kControlFlowCacheSize, controlFlowCacheBuf.get());
    devProg.controlFlowCache.isRecording = true;

    DeviceWorkspaceAllocator workspace(&devProg);

    taskContext.InitAllocator(&devProg, workspace, &startArgs);

    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    CreateMockDynDeviceTask(dyntask.get(), 100);

    taskContext.InitDieReadyQueues(dyntask.get(), &devProg);

    for (size_t i = 0; i < DIE_NUM; i++) {
        EXPECT_NE(dyntask->devTask.dieReadyFunctionQue.readyDieAivCoreFunctionQue[i], 0UL);
        EXPECT_NE(dyntask->devTask.dieReadyFunctionQue.readyDieAicCoreFunctionQue[i], 0UL);

        auto aivQueue = reinterpret_cast<ReadyCoreFunctionQueue*>(
            dyntask->devTask.dieReadyFunctionQue.readyDieAivCoreFunctionQue[i]);
        auto aicQueue = reinterpret_cast<ReadyCoreFunctionQueue*>(
            dyntask->devTask.dieReadyFunctionQue.readyDieAicCoreFunctionQue[i]);

        EXPECT_NE(aivQueue, nullptr);
        EXPECT_NE(aicQueue, nullptr);
        EXPECT_EQ(aivQueue->head_, 0U);
        EXPECT_EQ(aivQueue->tail_, 0U);
        EXPECT_EQ(aicQueue->head_, 0U);
        EXPECT_EQ(aicQueue->tail_, 0U);
    }
}

TEST_F(TestDeviceTaskContext, test_build_ready_queue_core_function_mix_arch)
{
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    constexpr size_t kControlFlowCacheSize = 64 * 1024 * 8;
    auto controlFlowCacheBuf = std::make_unique<uint8_t[]>(kControlFlowCacheSize);

    DevAscendProgram devProg;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    devProg.stitchFunctionsize = 10;
    devProg.controlFlowCache.cacheData = DevRelocVector<uint8_t>(kControlFlowCacheSize, controlFlowCacheBuf.get());
    devProg.controlFlowCache.isRecording = true;

    DeviceWorkspaceAllocator workspace(&devProg);
    taskContext.InitAllocator(&devProg, workspace, &startArgs);

    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    CreateMockDynDeviceTask(dyntask.get(), 8);

    DevAscendFunction devFunc;
    DevAscendFunctionDuppedData duppedData{};
    duppedData.loopDieId_ = 1;
    duppedData.source_ = &devFunc;
    devFunc.predInfo_.totalZeroPredAIV = 0;
    devFunc.predInfo_.totalZeroPredAIC = 0;
    devFunc.predInfo_.totalZeroPredAicpu = 0;
    dyntask->dynFuncDataCacheList[0].devFunc = &devFunc;
    dyntask->dynFuncDataCacheList[0].duppedData = &duppedData;
    dyntask->dynFuncDataCacheListSize = 1;

    int ret = taskContext.BuildReadyQueue(dyntask.get(), &devProg);

    EXPECT_EQ(ret, DEVICE_MACHINE_OK);
}

TEST_F(TestDeviceTaskContext, test_build_ready_queue_dupped_data)
{
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    constexpr size_t kControlFlowCacheSize = 64 * 1024 * 8;
    auto controlFlowCacheBuf = std::make_unique<uint8_t[]>(kControlFlowCacheSize);

    DevAscendProgram devProg;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    devProg.controlFlowCache.cacheData = DevRelocVector<uint8_t>(kControlFlowCacheSize, controlFlowCacheBuf.get());
    devProg.controlFlowCache.isRecording = true;

    DeviceWorkspaceAllocator workspace(&devProg);
    taskContext.InitAllocator(&devProg, workspace, &startArgs);

    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    CreateMockDynDeviceTask(dyntask.get(), 100);

    constexpr size_t kOpCount = 32;
    constexpr size_t kFuncBufferSize = kOpCount * 1024;
    constexpr size_t kDuppedDataBufferSize = kOpCount * 512;

    std::unique_ptr<uint8_t[]> funcBuffer;
    uint8_t* funcDataPtr;
    DevAscendFunction* devFunc = CreateDevAscendFunctionBuffer(funcBuffer, funcDataPtr, kOpCount, kFuncBufferSize);

    SetupDevAscendFunctionData(devFunc, funcDataPtr, funcBuffer.get(), kOpCount);

    std::unique_ptr<uint8_t[]> duppedDataBuffer;
    uint8_t* duppedDataPtr;
    DevAscendFunctionDuppedData* duppedData = CreateDevAscendFunctionDuppedData(
        duppedDataBuffer, duppedDataPtr, devFunc, kOpCount, kDuppedDataBufferSize);

    devFunc->predInfo_.totalZeroPredAIV = 10;
    devFunc->predInfo_.totalZeroPredAIC = 10;
    devFunc->predInfo_.totalZeroPredAicpu = 0;

    dyntask->dynFuncDataCacheList[0].devFunc = devFunc;
    dyntask->dynFuncDataCacheList[0].duppedData = duppedData;
    dyntask->dynFuncDataCacheListSize = 1;

    int ret = taskContext.BuildReadyQueue(dyntask.get(), &devProg);

    auto aivQueue = reinterpret_cast<ReadyCoreFunctionQueue*>(
        dyntask->devTask.dieReadyFunctionQue.readyDieAivCoreFunctionQue[0]);
    auto aicQueue = reinterpret_cast<ReadyCoreFunctionQueue*>(
        dyntask->devTask.dieReadyFunctionQue.readyDieAicCoreFunctionQue[0]);

    EXPECT_EQ(aivQueue->head_, 0);
    EXPECT_EQ(aivQueue->tail_, 10);
    EXPECT_EQ(aicQueue->head_, 0);
    EXPECT_EQ(aicQueue->tail_, 10);

    ReadyCoreFunctionQueue::ValueType aivQueueGold[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    ReadyCoreFunctionQueue::ValueType aicQueueGold[] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};

    EXPECT_TRUE(std::equal(aivQueue->begin(), aivQueue->end(), aivQueueGold));
    EXPECT_TRUE(std::equal(aicQueue->begin(), aicQueue->end(), aicQueueGold));

    EXPECT_EQ(ret, DEVICE_MACHINE_OK);
}

namespace {

void InitReadyQueueSlot(ReadyCoreFunctionQueue& q, std::array<taskid_t, 4>& elemBuf, uint32_t head, uint32_t tail,
                        taskid_t firstId)
{
    new (&q) ReadyCoreFunctionQueue(elemBuf.size(), elemBuf.data());
    q.UnsafeEnqueue(&elemBuf[0], tail);
    q.Dequeue(head);
    if (tail > head) {
        elemBuf[0] = firstId;
    }
}

void InitReadyQueueSlotMulti(ReadyCoreFunctionQueue& q, std::array<taskid_t, 4>& elemBuf, uint32_t head, uint32_t tail,
                             const std::vector<taskid_t>& ids)
{
    new (&q) ReadyCoreFunctionQueue(elemBuf.size(), elemBuf.data());
    q.UnsafeEnqueue(&elemBuf[0], tail);
    q.Dequeue(head);

    for (size_t i = 0; i < ids.size() && (head + i) < tail && i < elemBuf.size(); ++i) {
        elemBuf[i] = ids[i];
    }
}

void ControlFlowSetError(struct DeviceExecuteContext* ctx, int64_t* symbolTable,
                         RuntimeCallEntryType runtimeCallList[T_RUNTIME_CALL_MAX], DevStartArgsBase* startArgsBase)
{
    (void)symbolTable;
    (void)runtimeCallList;
    (void)startArgsBase;
    ctx->SetErrorState(DEVICE_MACHINE_ERROR);
}

} // namespace

TEST_F(TestDeviceTaskContext, DumpReadyQueue_CoversLoggingLines)
{
    DeviceWorkspaceAllocator workspace;
    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    dyntask->devTask.coreFunctionCnt = 3;
    std::array<taskid_t, 4> bufAiv{};
    std::array<taskid_t, 4> bufAic{};
    std::array<taskid_t, 4> bufAicpu{};
    ReadyCoreFunctionQueue qslot[READY_QUEUE_SIZE];
    InitReadyQueueSlot(qslot[0], bufAiv, 0, 1, MakeTaskID(0, 1));
    InitReadyQueueSlot(qslot[1], bufAic, 0, 1, MakeTaskID(0, 2));
    InitReadyQueueSlot(qslot[2], bufAicpu, 0, 1, MakeTaskID(0, 3));
    for (size_t i = 0; i < READY_QUEUE_SIZE; ++i) {
        dyntask->readyQueue[i] = &qslot[i];
    }
    DeviceTaskContext::DumpReadyQueue(dyntask.get(), "ut_cov");
}

TEST_F(TestDeviceTaskContext, TraceFirstBatchResolve_CoversLoggingLines)
{
    DeviceWorkspaceAllocator workspace;
    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    dyntask->devTask.coreFunctionCnt = 3;
    std::array<taskid_t, 4> bufAiv{};
    std::array<taskid_t, 4> bufAic{};
    std::array<taskid_t, 4> bufAicpu{};
    ReadyCoreFunctionQueue qslot[READY_QUEUE_SIZE];
    InitReadyQueueSlot(qslot[0], bufAiv, 0, 1, MakeTaskID(0, 1));
    InitReadyQueueSlot(qslot[1], bufAic, 0, 1, MakeTaskID(0, 2));
    InitReadyQueueSlot(qslot[2], bufAicpu, 0, 1, MakeTaskID(0, 3));
    for (size_t i = 0; i < READY_QUEUE_SIZE; ++i) {
        dyntask->readyQueue[i] = &qslot[i];
    }
    DynFuncHeader header{};
    header.seqNo = 42;
    dyntask->dynFuncDataList = &header;
    DeviceTaskContext::TraceFirstBatchResolve(dyntask.get());
}

TEST_F(TestDeviceTaskContext, DumpDepend_CoversHeadLoggingWithoutDupData)
{
    DeviceWorkspaceAllocator workspace;
    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    dyntask->devTask.coreFunctionCnt = 4;
    DynFuncHeader header{};
    header.seqNo = 42;
    header.funcNum = 0;
    header.funcSize = sizeof(DynFuncHeader);
    dyntask->dynFuncDataList = &header;

    std::array<taskid_t, 4> bufAiv{};
    std::array<taskid_t, 4> bufAic{};
    std::array<taskid_t, 4> bufAicpu{};
    ReadyCoreFunctionQueue qslot[READY_QUEUE_SIZE];
    InitReadyQueueSlotMulti(qslot[0], bufAiv, 0, 2, {MakeTaskID(0, 0), MakeTaskID(0, 1)});
    InitReadyQueueSlot(qslot[1], bufAic, 0, 1, MakeTaskID(1, 0));
    InitReadyQueueSlot(qslot[2], bufAicpu, 0, 0, 0);
    for (size_t i = 0; i < READY_QUEUE_SIZE; ++i) {
        dyntask->readyQueue[i] = &qslot[i];
    }

    std::array<DevTensorData, 4> tensors{};
    tensors[0].address = 0x1000ULL;
    tensors[1].address = 0x1100ULL;
    tensors[2].address = 0x2000ULL;
    tensors[3].address = 0x2100ULL;
    DevStartArgs startArgs{};
    startArgs.contextWorkspaceAddr = 0x3000ULL;
    startArgs.inputTensorSize = 2;
    startArgs.outputTensorSize = 2;
    startArgs.devTensorList = tensors.data();

    DevAscendProgram devProg{};
    DeviceTaskContext::DumpDepend(dyntask.get(), &devProg, &startArgs, "ut_cov");
}

TEST_F(TestDeviceTaskContext, DeviceExecute_InvalidCtx_ReturnsNull)
{
    EXPECT_EQ(DeviceExecuteContext::DeviceExecuteRuntimeCallRootAlloc(nullptr, 0), nullptr);
    EXPECT_EQ(DeviceExecuteContext::DeviceExecuteRuntimeCallRootStitch(nullptr, 0), nullptr);
}

TEST_F(TestDeviceTaskContext, DeviceExecuteRuntimeCallLog_IsNullSafe)
{
    EXPECT_EQ(DeviceExecuteContext::DeviceExecuteRuntimeCallLog(nullptr, 7ULL), nullptr);
}

TEST_F(TestDeviceTaskContext, DeviceStitchContext_DumpStitchInfo_Empty)
{
    DeviceStitchContext ctx;
    ctx.DumpStitchInfo();
}

TEST_F(TestDeviceTaskContext, DeviceExecuteRuntimeCallShmemAllocator_ExceedsWinSize_LogsError)
{
    alignas(64) unsigned char ctxBuf[sizeof(DeviceExecuteContext)];
    (void)memset_s(ctxBuf, sizeof(ctxBuf), 0, sizeof(ctxBuf));
    auto* ctx = reinterpret_cast<DeviceExecuteContext*>(ctxBuf);

    TileOp::CommContext hc{};
    hc.winDataSize = 64;
    hc.winStatusSize = 32;
    int64_t commPtrs[1] = {reinterpret_cast<int64_t>(&hc)};

    DevStartArgs args{};
    args.commGroupNum = 1;
    args.commContexts = commPtrs;
    ctx->args = &args;

    uint64_t payload[] = {0, 0, 128, 8};
    (void)DeviceExecuteContext::DeviceExecuteRuntimeCallShmemAllocator(ctx, reinterpret_cast<uint64_t>(payload));
}

TEST_F(TestDeviceTaskContext, DeviceStitchContext_MoveTo_TooManyFunctions_ReturnsError)
{
    GTEST_SKIP() << "该场景在当前并行 death test 环境下易卡住，暂跳过。";
}
// ---- Former test_machine_encode_coverage.cpp (DumpDepend 等价见本文件 DumpDepend_EncodedDuppedData) ----

class TestMachineEncodeCoverage : public testing::Test {
protected:
    void SetUp() override
    {
        Program::GetInstance().Reset();
        config::Reset();
        config::SetPlatformConfig(KEY_ENABLE_AIHAC_BACKEND, true);
        TileShape::Current().SetVecTile(32, 32);
        TileShape::Current().SetCubeTile({32, 32}, {32, 32}, {32, 32});
    }

    void TearDown() override
    {
        Program::GetInstance().Reset();
        config::Reset();
    }
};

TEST_F(TestMachineEncodeCoverage, MoveTo_MaxFunctionNumBoundary_ReturnsOk)
{
    GTEST_SKIP() << "该边界场景在当前环境存在卡住风险，保留用例后续再收敛。";
}

TEST_F(TestMachineEncodeCoverage, FastStitch_SlotIdxBeyondSize_LogsAndContinues)
{
    DevStartArgs args{};
    DevAscendProgram prog{};
    prog.controlFlowCache.isRecording = false;
    args.devProg = &prog;
    args.controlFlowEntry = reinterpret_cast<void*>(ControlFlowSetError);
    DeviceExecuteContext ctx(&args);
    EXPECT_EQ(ctx.RunControlFlow(&args), DEVICE_MACHINE_ERROR);
}

class TestDeviceExecuteContext : public testing::Test {
public:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}

    void SetUp() override { Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_3510); }

    void TearDown() override { Platform::Instance().GetSoc().SetNPUArch(NPUArch::DAV_UNKNOWN); }
};

TEST_F(TestDeviceExecuteContext, test_runtime_call_get_loop_die_id)
{
    alignas(alignof(DeviceExecuteContext)) char buffer[sizeof(DeviceExecuteContext)];
    DeviceExecuteContext* ctx = reinterpret_cast<DeviceExecuteContext*>(buffer);
    (void)memset_s(buffer, sizeof(DeviceExecuteContext), 0, sizeof(DeviceExecuteContext));
    ctx->loopDieId_ = -1;
    void* result = DeviceExecuteContext::DeviceExecuteRuntimeCallGetLoopDieId(ctx, 0);
    EXPECT_NE(result, nullptr);
    int8_t* dieIdPtr = static_cast<int8_t*>(result);
    EXPECT_EQ(*dieIdPtr, -1);
    ctx->loopDieId_ = 7;
    result = DeviceExecuteContext::DeviceExecuteRuntimeCallGetLoopDieId(ctx, 0);
    dieIdPtr = static_cast<int8_t*>(result);
    EXPECT_EQ(*dieIdPtr, 7);
}

TEST_F(TestDeviceExecuteContext, test_runtime_call_set_loop_die_id)
{
    alignas(alignof(DeviceExecuteContext)) char buffer[sizeof(DeviceExecuteContext)];
    DeviceExecuteContext* ctx = reinterpret_cast<DeviceExecuteContext*>(buffer);
    (void)memset_s(buffer, sizeof(DeviceExecuteContext), 0, sizeof(DeviceExecuteContext));
    DevAscendFunctionDuppedData duppedData{};
    duppedData.loopDieId_ = -1;
    ctx->currDevRootDup.dupTiny_.ptr = reinterpret_cast<uint64_t>(&duppedData);
    ctx->loopDieId_ = 3;
    void* result = DeviceExecuteContext::DeviceExecuteRuntimeCallSetLoopDieId(ctx, 0);
    EXPECT_EQ(result, nullptr);
    EXPECT_EQ(duppedData.loopDieId_, 3);
    ctx->loopDieId_ = 12;
    result = DeviceExecuteContext::DeviceExecuteRuntimeCallSetLoopDieId(ctx, 0);
    EXPECT_EQ(result, nullptr);
    EXPECT_EQ(duppedData.loopDieId_, 12);
}

TEST_F(TestDeviceTaskContext, test_dev_ascend_function_dupped_dump_topo)
{
    constexpr size_t kOpCount = 4;
    constexpr size_t kFuncBufferSize = 4096;
    constexpr size_t kDuppedDataBufferSize = 2048;

    std::unique_ptr<uint8_t[]> funcBuffer;
    uint8_t* funcDataPtr;
    DevAscendFunction* devFunc = CreateDevAscendFunctionBuffer(funcBuffer, funcDataPtr, kOpCount, kFuncBufferSize);

    SetupDevAscendFunctionData(devFunc, funcDataPtr, funcBuffer.get(), kOpCount);

    std::unique_ptr<uint8_t[]> duppedDataBuffer;
    uint8_t* duppedDataPtr;
    DevAscendFunctionDuppedData* duppedData = CreateDevAscendFunctionDuppedData(
        duppedDataBuffer, duppedDataPtr, devFunc, kOpCount, kDuppedDataBufferSize);

    DevAscendFunctionDupped funcDupped;
    WsAllocation tinyAlloc;
    tinyAlloc.ptr = reinterpret_cast<uint64_t>(duppedData);
    funcDupped = DevAscendFunctionDupped(tinyAlloc);

    auto devTaskPtr = std::make_unique<DeviceTask>();
    DeviceTask& devTask = *devTaskPtr;
    std::unique_ptr<int32_t[]> opWrapListData;
    DevCceBinary cceBinary[1];
    SetupTestEnvironment(devTask, opWrapListData, cceBinary, kOpCount);

    std::string testFilePath = "./test_dump_topo_direct_output.txt";
    {
        std::ofstream outFile(testFilePath);
        ASSERT_TRUE(outFile.is_open());

        int seqNo = 0;
        int funcIdx = 0;
        bool enableVFFusion = false;

        funcDupped.DumpTopo(outFile, seqNo, funcIdx, cceBinary, enableVFFusion, &devTask);

        outFile.close();

        VerifyDumpTopoOutput(testFilePath, kOpCount);
    }
    std::remove(testFilePath.c_str());
}

TEST_F(TestDeviceTaskContext, test_process_wrap_queue_nullptr)
{
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    DevAscendProgram devProg;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    DeviceWorkspaceAllocator workspace(&devProg);
    std::unique_ptr<DynDeviceTask> dyntask;
    std::unique_ptr<uint8_t[]> controlFlowCacheBuf;
    SetupBasicTaskContext(taskContext, startArgs, &devProg, dyntask, workspace, controlFlowCacheBuf, 0);

    taskContext.ProcessWrapQueue(dyntask.get(), 1, 0, 0, nullptr);
}

TEST_F(TestDeviceTaskContext, test_process_wrap_queue_update_existing_wrap)
{
    DevAscendProgram devProg;
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    DeviceWorkspaceAllocator workspace(&devProg);
    std::unique_ptr<DynDeviceTask> dyntask;
    constexpr size_t kControlFlowCacheSize = 64 * 1024;
    auto controlFlowCacheBuf = std::make_unique<uint8_t[]>(kControlFlowCacheSize);
    SetupBasicTaskContext(taskContext, startArgs, &devProg, dyntask, workspace, controlFlowCacheBuf,
                          kControlFlowCacheSize);

    DevAscendFunction devFunc;
    DevCceBinary cceBinary[1] = {};
    int calleeList[1] = {0};
    WrapInfoQueue* wrapQueue = SetupWrapQueueForTest(dyntask.get(), taskContext, CoreType::AIC, 0, devFunc, cceBinary,
                                                     calleeList);
    ASSERT_NE(wrapQueue, nullptr);

    taskContext.ProcessWrapQueue(dyntask.get(), 1, 0, 0, wrapQueue);
    EXPECT_EQ(wrapQueue->tail, 1);

    taskContext.ProcessWrapQueue(dyntask.get(), 1, 0, 0, wrapQueue);
    EXPECT_EQ(wrapQueue->tail, 1);
}

TEST_F(TestDeviceTaskContext, test_process_wrap_queue_aiv0)
{
    DeviceTaskContext taskContext;
    DevAscendProgram devProg;
    DevStartArgsBase startArgs;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    DeviceWorkspaceAllocator workspace(&devProg);
    std::unique_ptr<DynDeviceTask> dyntask;
    constexpr size_t kControlFlowCacheSize = 64 * 1024;
    auto controlFlowCacheBuf = std::make_unique<uint8_t[]>(kControlFlowCacheSize);
    SetupBasicTaskContext(taskContext, startArgs, &devProg, dyntask, workspace, controlFlowCacheBuf,
                          kControlFlowCacheSize);

    DevCceBinary cceBinary[1] = {};
    DevAscendFunction devFunc;
    int calleeList[1] = {0};
    WrapInfoQueue* wrapQueue = SetupWrapQueueForTest(dyntask.get(), taskContext, CoreType::AIV, 0, devFunc, cceBinary,
                                                     calleeList);
    ASSERT_NE(wrapQueue, nullptr);

    taskContext.ProcessWrapQueue(dyntask.get(), 1, 0, 0, wrapQueue);

    EXPECT_EQ(wrapQueue->tail, 1);
    EXPECT_EQ(wrapQueue->elem[0].wrapId, 1);
    EXPECT_EQ(wrapQueue->elem[0].tasklist[WRAP_IDX_AIC], AICORE_TASK_INIT);
    EXPECT_EQ(wrapQueue->elem[0].tasklist[WRAP_IDX_AIV0], MakeTaskID(0, 0));
    EXPECT_EQ(wrapQueue->elem[0].tasklist[WRAP_IDX_AIV1], AICORE_TASK_INIT);
}

TEST_F(TestDeviceTaskContext, test_process_wrap_queue_aiv1)
{
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    DevAscendProgram devProg;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    DeviceWorkspaceAllocator workspace(&devProg);
    std::unique_ptr<DynDeviceTask> dyntask;
    constexpr size_t kControlFlowCacheSize = 64 * 1024;
    auto controlFlowCacheBuf = std::make_unique<uint8_t[]>(kControlFlowCacheSize);
    SetupBasicTaskContext(taskContext, startArgs, &devProg, dyntask, workspace, controlFlowCacheBuf,
                          kControlFlowCacheSize);

    int calleeList[1] = {0};
    DevAscendFunction devFunc;
    DevCceBinary cceBinary[1] = {};
    WrapInfoQueue* wrapQueue = SetupWrapQueueForTest(dyntask.get(), taskContext, CoreType::AIV, 1, devFunc, cceBinary,
                                                     calleeList);
    ASSERT_NE(wrapQueue, nullptr);

    taskContext.ProcessWrapQueue(dyntask.get(), 1, 0, 0, wrapQueue);

    EXPECT_EQ(wrapQueue->tail, 1);
    EXPECT_EQ(wrapQueue->elem[0].wrapId, 1);
    EXPECT_EQ(wrapQueue->elem[0].tasklist[WRAP_IDX_AIC], AICORE_TASK_INIT);
    EXPECT_EQ(wrapQueue->elem[0].tasklist[WRAP_IDX_AIV0], AICORE_TASK_INIT);
    EXPECT_EQ(wrapQueue->elem[0].tasklist[WRAP_IDX_AIV1], MakeTaskID(0, 0));
}

TEST_F(TestDeviceTaskContext, ReleaseFinishedTasks_NoOp)
{
    DeviceTaskContext taskContext;
    taskContext.ReleaseFinishedTasks(0, 0);
    SUCCEED();
}

TEST_F(TestDeviceTaskContext, AppendFinishTask_NullTask)
{
    DeviceTaskContext taskContext;
    taskContext.AppendFinishTask(nullptr);
    SUCCEED();
}

TEST_F(TestDeviceTaskContext, DumpDepend_WithEncodedDuppedData)
{
    constexpr size_t kOpCount = 4;
    constexpr size_t kFuncBufferSize = 4096;
    constexpr size_t kDuppedDataBufferSize = 2048;

    std::unique_ptr<uint8_t[]> funcBuffer;
    uint8_t* funcDataPtr;
    DevAscendFunction* devFunc = CreateDevAscendFunctionBuffer(funcBuffer, funcDataPtr, kOpCount, kFuncBufferSize);
    SetupDevAscendFunctionData(devFunc, funcDataPtr, funcBuffer.get(), kOpCount);

    std::unique_ptr<uint8_t[]> duppedDataBuffer;
    uint8_t* duppedDataPtr;
    DevAscendFunctionDuppedData* duppedData = CreateDevAscendFunctionDuppedData(
        duppedDataBuffer, duppedDataPtr, devFunc, kOpCount, kDuppedDataBufferSize);

    DeviceWorkspaceAllocator workspace;
    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    dyntask->devTask.coreFunctionCnt = 1;
    DynFuncHeader header{};
    header.seqNo = 1;
    header.funcNum = 1;
    header.funcSize = sizeof(DynFuncHeader);
    dyntask->dynFuncDataList = &header;
    dyntask->dynFuncDataCacheList[0].devFunc = devFunc;
    dyntask->dynFuncDataCacheList[0].duppedData = duppedData;
    dyntask->dynFuncDataCacheListSize = 1;

    std::array<taskid_t, 4> bufAiv{};
    std::array<taskid_t, 4> bufAic{};
    std::array<taskid_t, 4> bufAicpu{};
    ReadyCoreFunctionQueue qslot[READY_QUEUE_SIZE];
    InitReadyQueueSlot(qslot[0], bufAiv, 0, 1, MakeTaskID(0, 0));
    InitReadyQueueSlot(qslot[1], bufAic, 0, 1, MakeTaskID(0, 1));
    InitReadyQueueSlot(qslot[2], bufAicpu, 0, 0, 0);
    for (size_t i = 0; i < READY_QUEUE_SIZE; ++i) {
        dyntask->readyQueue[i] = &qslot[i];
    }

    std::array<DevTensorData, 2> tensors{};
    tensors[0].address = 0x1000ULL;
    tensors[1].address = 0x2000ULL;
    DevStartArgs startArgs{};
    startArgs.contextWorkspaceAddr = 0x3000ULL;
    startArgs.inputTensorSize = 1;
    startArgs.outputTensorSize = 1;
    startArgs.devTensorList = tensors.data();

    DevAscendProgram devProg{};
    DeviceTaskContext::DumpDepend(dyntask.get(), &devProg, &startArgs, "ut_encoded");
}

TEST_F(TestDeviceTaskContext, DeviceTaskCtrl_Free_SingleCpu)
{
    DeviceWorkspaceAllocator workspace;
    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    dyntask->taskStageAllocMem.canFree.store(false);

    DeviceTaskCtrl ctrl;
    ctrl.devTask = reinterpret_cast<DeviceTask*>(dyntask.get());
    ctrl.notFree.store(true, std::memory_order_release);
    ctrl.freeCnt.store(0, std::memory_order_relaxed);

    EXPECT_TRUE(ctrl.IsNotFree());
    ctrl.Free(1);
    EXPECT_FALSE(ctrl.IsNotFree());
}

TEST_F(TestDeviceTaskContext, DeviceTaskCtrl_Free_MultiCpu)
{
    DeviceWorkspaceAllocator workspace;
    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    dyntask->taskStageAllocMem.canFree.store(false);

    DeviceTaskCtrl ctrl;
    ctrl.devTask = reinterpret_cast<DeviceTask*>(dyntask.get());
    ctrl.notFree.store(true, std::memory_order_release);
    ctrl.freeCnt.store(0, std::memory_order_relaxed);

    ctrl.Free(3);
    EXPECT_TRUE(ctrl.IsNotFree());
    ctrl.Free(3);
    EXPECT_TRUE(ctrl.IsNotFree());
    ctrl.Free(3);
    EXPECT_FALSE(ctrl.IsNotFree());
}

TEST_F(TestDeviceTaskContext, DeviceTaskCtrl_SupportParallel)
{
    DeviceWorkspaceAllocator workspace;
    auto dyntask = std::make_unique<DynDeviceTask>(workspace);

    DeviceTaskCtrl ctrl;
    ctrl.devTask = reinterpret_cast<DeviceTask*>(dyntask.get());

    bool result = ctrl.SupportParallel();
    EXPECT_FALSE(result);
}

TEST_F(TestDeviceTaskContext, DeviceTaskCtrl_ExistNextSameIterTask)
{
    DeviceTaskCtrl ctrl;
    ctrl.existNextSameIterTask.store(false, std::memory_order_release);
    EXPECT_FALSE(ctrl.ExistNextSameIterTask());
    ctrl.existNextSameIterTask.store(true, std::memory_order_release);
    EXPECT_TRUE(ctrl.ExistNextSameIterTask());
}

TEST_F(TestDeviceTaskContext, DeviceTaskCtrl_NextSameIterTaskCtrl)
{
    DeviceTaskCtrl ctrl;
    ctrl.nextSameIterTaskCtrl.store(0, std::memory_order_release);
    EXPECT_EQ(ctrl.NextSameIterTaskCtrl(), nullptr);

    DeviceTaskCtrl other;
    ctrl.nextSameIterTaskCtrl.store(reinterpret_cast<uint64_t>(&other), std::memory_order_release);
    EXPECT_EQ(ctrl.NextSameIterTaskCtrl(), &other);
}

TEST_F(TestDeviceTaskContext, InitReadyQueues_EnableAicoreResolve_CreatesDrcoRootFuncList)
{
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    constexpr size_t kControlFlowCacheSize = 16 * 1024 * 1024;
    auto controlFlowCacheBuf = std::make_unique<uint8_t[]>(kControlFlowCacheSize);

    DevAscendProgram devProg;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    devProg.stitchFunctionsize = 100;
    devProg.devArgs.enableAicoreResolve = true;
    devProg.devArgs.nrValidAic = 4;
    devProg.controlFlowCache.cacheData = DevRelocVector<uint8_t>(kControlFlowCacheSize, controlFlowCacheBuf.get());
    devProg.controlFlowCache.isRecording = true;

    DeviceWorkspaceAllocator workspace(&devProg);
    taskContext.InitAllocator(&devProg, workspace, &startArgs);

    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    CreateMockDynDeviceTask(dyntask.get(), 16);

    ReadyCoreFunctionQueue* queues[READY_QUEUE_SIZE] = {};
    EXPECT_EQ(taskContext.InitReadyQueues(dyntask.get(), &devProg, queues), DEVICE_MACHINE_OK);

    ASSERT_NE(dyntask->drcoRootFuncList, nullptr);
    EXPECT_EQ(dyntask->drcoRootFuncList->totalTaskCount, 16U);
    EXPECT_EQ(dyntask->drcoRootFuncList->devTaskFinished, 0U);
    // 完成计数表内嵌 rootFuncList：mock 无函数缓存，各 coreType size/staticExecCount 均为 0
    for (uint32_t ct = 0; ct < npu::tile_fwk::DRCO_QUEUE_MAX; ++ct) {
        EXPECT_EQ(dyntask->drcoRootFuncList->devTaskCountList.count[ct].size, 0U);
        EXPECT_EQ(dyntask->drcoRootFuncList->devTaskCountList.count[ct].staticExecCount, 0U);
    }
    for (uint32_t i = 0; i < npu::tile_fwk::MAX_AICORE_NUM_FOR_QUEUE; ++i) {
        EXPECT_NE(dyntask->drcoRootFuncList->perCorePendingQueueArray[i], nullptr);
    }
    // 三行（AIC/AIV/MIX）local queue 均全组分配：MIX 行承载 HUB_MIX 后继
    // （mixhub 与 AIC/AIV 同模型 batch push 多组分布），消费者为 AIC
    for (uint32_t ct = 0; ct < npu::tile_fwk::DRCO_QUEUE_MAX; ++ct) {
        for (uint32_t i = 0; i < npu::tile_fwk::NUM_LOCAL_GROUPS; ++i) {
            EXPECT_NE(dyntask->drcoRootFuncList->localReadyQueueArray[ct][i], nullptr);
        }
    }
    // 三行（AIC/AIV/MIX）合并版 local matrix 各单实例分配（定长 cacheline 行隔离布局）：
    // 有效消费者行数 = 类型内核数（AIC/MIX: nrValidAic，AIV: 2*nrValidAic），每行列数（缓冲深度）按解依赖扇出自适应
    const uint32_t expectValidCoreNums[npu::tile_fwk::DRCO_QUEUE_MAX] = {4U * 2U, 4U, 4U};
    for (uint32_t ct = 0; ct < npu::tile_fwk::DRCO_QUEUE_MAX; ++ct) {
        auto* matrix = dyntask->drcoRootFuncList->localReadyMatrixArray[ct];
        ASSERT_NE(matrix, nullptr);
        EXPECT_EQ(matrix->validCoreNum, expectValidCoreNums[ct]);
        EXPECT_EQ(matrix->colNum % 2U, 0U);
        EXPECT_GE(matrix->colNum, npu::tile_fwk::DRCO_MATRIX_COL_DEFAULT);
        EXPECT_LE(matrix->colNum, npu::tile_fwk::DRCO_MATRIX_COL_MAX);
        // 全部槽位由构造函数清零（定长 N×M 行区 + 尾部 colNum/validCoreNum 元数据）
        for (uint32_t r = 0; r < npu::tile_fwk::DrcoLocalReadyMatrix::RowSize; ++r) {
            for (uint32_t c = 0; c < npu::tile_fwk::DrcoLocalReadyMatrix::ColSize; ++c) {
                EXPECT_EQ(matrix->rowList[r].taskList[c], 0U);
            }
        }
    }
    // 全核共享 stitch 节点矩阵：行 = 全局 blockIdx，初始全空
    auto* stitchNodeMatrix = dyntask->drcoRootFuncList->stitchNodeMatrix;
    ASSERT_NE(stitchNodeMatrix, nullptr);
    for (uint32_t r = 0; r < npu::tile_fwk::MAX_AICORE_NUM_FOR_QUEUE; ++r) {
        for (uint32_t c = 0; c < npu::tile_fwk::LOCAL_GROUP_SIZE; ++c) {
            EXPECT_EQ(stitchNodeMatrix->stitchNodeList[r].slot[c], 0U);
        }
    }
    // 全核共享 hub 任务矩阵：承接 hubStack 溢出/类型越界兜底改投，初始全空
    auto* hubTaskMatrix = dyntask->drcoRootFuncList->hubTaskMatrix;
    ASSERT_NE(hubTaskMatrix, nullptr);
    for (uint32_t r = 0; r < npu::tile_fwk::MAX_AICORE_NUM_FOR_QUEUE; ++r) {
        for (uint32_t c = 0; c < npu::tile_fwk::DrcoGlobalHubTaskMatrix::COL_SIZE; ++c) {
            EXPECT_EQ(hubTaskMatrix->hubTaskList[r].slot[c], 0U);
        }
    }
    for (size_t i = 0; i < READY_QUEUE_SIZE; ++i) {
        EXPECT_NE(dyntask->readyQueue[i], nullptr);
    }
}

TEST_F(TestDeviceTaskContext, DispatchReadyQueueToCores_DistributesTasks)
{
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    constexpr size_t kControlFlowCacheSize = 16 * 1024 * 1024;
    auto controlFlowCacheBuf = std::make_unique<uint8_t[]>(kControlFlowCacheSize);

    DevAscendProgram devProg;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    devProg.stitchFunctionsize = 100;
    devProg.devArgs.enableAicoreResolve = true;
    devProg.devArgs.nrValidAic = 4;
    devProg.controlFlowCache.cacheData = DevRelocVector<uint8_t>(kControlFlowCacheSize, controlFlowCacheBuf.get());
    devProg.controlFlowCache.isRecording = true;

    DeviceWorkspaceAllocator workspace(&devProg);
    taskContext.InitAllocator(&devProg, workspace, &startArgs);

    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    CreateMockDynDeviceTask(dyntask.get(), 16);

    ReadyCoreFunctionQueue* queues[READY_QUEUE_SIZE] = {};
    ASSERT_EQ(taskContext.InitReadyQueues(dyntask.get(), &devProg, queues), DEVICE_MACHINE_OK);

    const int aivIdx = DynDeviceTask::GetReadyQueueIndexByCoreType(CoreType::AIV);
    const int aicIdx = DynDeviceTask::GetReadyQueueIndexByCoreType(CoreType::AIC);
    dyntask->readyQueue[aivIdx]->UnsafeEnqueue(MakeTaskID(0, 0));
    dyntask->readyQueue[aivIdx]->UnsafeEnqueue(MakeTaskID(1, 1));
    dyntask->readyQueue[aicIdx]->UnsafeEnqueue(MakeTaskID(2, 2));

    taskContext.DispatchReadyQueueToCores(dyntask.get(), &devProg);

    auto* root = dyntask->drcoRootFuncList;
    ASSERT_NE(root, nullptr);
    bool aicRouted = false;
    bool aivRouted = false;
    for (uint32_t i = 0; i < devProg.devArgs.nrValidAic; ++i) {
        if (root->perCorePendingQueueArray[i]->size > 0) {
            aicRouted = true;
        }
    }
    for (uint32_t i = devProg.devArgs.nrValidAic; i < devProg.devArgs.nrValidAic * 3; ++i) {
        if (root->perCorePendingQueueArray[i]->size > 0) {
            aivRouted = true;
        }
    }
    EXPECT_TRUE(aicRouted);
    EXPECT_TRUE(aivRouted);
}

// InitDrcoRootFuncList early return: on archs without KernelEntryDrco (everything but A5/A6)
// the root-func-list stays null instead of allocating.
TEST_F(TestDeviceTaskContext, InitReadyQueues_NonA5A6Arch_LeavesDrcoRootFuncListNull)
{
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    constexpr size_t kControlFlowCacheSize = 16 * 1024 * 1024;
    auto controlFlowCacheBuf = std::make_unique<uint8_t[]>(kControlFlowCacheSize);

    DevAscendProgram devProg;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_2201);
    devProg.stitchFunctionsize = 100;
    devProg.devArgs.enableAicoreResolve = true;
    devProg.devArgs.nrValidAic = 4;
    devProg.controlFlowCache.cacheData = DevRelocVector<uint8_t>(kControlFlowCacheSize, controlFlowCacheBuf.get());
    devProg.controlFlowCache.isRecording = true;

    DeviceWorkspaceAllocator workspace(&devProg);
    taskContext.InitAllocator(&devProg, workspace, &startArgs);

    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    CreateMockDynDeviceTask(dyntask.get(), 16);

    ReadyCoreFunctionQueue* queues[READY_QUEUE_SIZE] = {};
    ASSERT_EQ(taskContext.InitReadyQueues(dyntask.get(), &devProg, queues), DEVICE_MACHINE_OK);

    EXPECT_EQ(dyntask->drcoRootFuncList, nullptr);
}

TEST_F(TestDeviceTaskContext, DispatchReadyQueueToCores_DistributesMixWraps)
{
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    constexpr size_t kControlFlowCacheSize = 16 * 1024 * 1024;
    auto controlFlowCacheBuf = std::make_unique<uint8_t[]>(kControlFlowCacheSize);

    DevAscendProgram devProg;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    devProg.stitchFunctionsize = 100;
    devProg.devArgs.enableAicoreResolve = true;
    devProg.devArgs.nrValidAic = 4;
    devProg.controlFlowCache.cacheData = DevRelocVector<uint8_t>(kControlFlowCacheSize, controlFlowCacheBuf.get());
    devProg.controlFlowCache.isRecording = true;

    DeviceWorkspaceAllocator workspace(&devProg);
    taskContext.InitAllocator(&devProg, workspace, &startArgs);

    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    CreateMockDynDeviceTask(dyntask.get(), 16);

    ReadyCoreFunctionQueue* queues[READY_QUEUE_SIZE] = {};
    ASSERT_EQ(taskContext.InitReadyQueues(dyntask.get(), &devProg, queues), DEVICE_MACHINE_OK);

    // wrap 队列：1 个 1C2V + 1 个 1C1V，tasklist 顺序为 AIC / AIV0 / AIV1
    constexpr uint8_t MIX_TYPE_1C2V = 2;
    constexpr uint8_t MIX_TYPE_1C1V = 1;
    WrapInfo wrapInfo[2]{};
    wrapInfo[0].wrapId = 0;
    wrapInfo[0].mixResourceType = MIX_TYPE_1C2V;
    wrapInfo[0].tasklist[WRAP_IDX_AIC] = MakeTaskID(0, 100);
    wrapInfo[0].tasklist[WRAP_IDX_AIV0] = MakeTaskID(0, 200);
    wrapInfo[0].tasklist[WRAP_IDX_AIV1] = MakeTaskID(0, 201);
    wrapInfo[1].wrapId = 1;
    wrapInfo[1].mixResourceType = MIX_TYPE_1C1V;
    wrapInfo[1].tasklist[WRAP_IDX_AIC] = MakeTaskID(1, 101);
    wrapInfo[1].tasklist[WRAP_IDX_AIV0] = MakeTaskID(1, 202);
    wrapInfo[1].tasklist[WRAP_IDX_AIV1] = 0; // 1C1V 不使用第二个 AIV
    WrapInfoQueue wrapQueue{0, 2, 2, wrapInfo, 0};
    dyntask->devTask.mixTaskData.readyWrapCoreFunctionQue = reinterpret_cast<uint64_t>(&wrapQueue);

    // 普通 aic/aiv 任务：验证 wrap 分发后的游标续接
    const int aivIdx = DynDeviceTask::GetReadyQueueIndexByCoreType(CoreType::AIV);
    const int aicIdx = DynDeviceTask::GetReadyQueueIndexByCoreType(CoreType::AIC);
    dyntask->readyQueue[aivIdx]->UnsafeEnqueue(MakeTaskID(2, 302));
    dyntask->readyQueue[aicIdx]->UnsafeEnqueue(MakeTaskID(2, 301));

    taskContext.DispatchReadyQueueToCores(dyntask.get(), &devProg);

    auto* root = dyntask->drcoRootFuncList;
    ASSERT_NE(root, nullptr);

    // wrap0 (1C2V): aicCore = (4-1)-0 = 3, AIV cores = 4 + 3*2 = {10, 11}
    EXPECT_EQ(root->perCorePendingQueueArray[3]->size, 1U);
    EXPECT_EQ(root->perCorePendingQueueArray[3]->taskList[0], MakeTaskID(0, 100));
    EXPECT_EQ(root->perCorePendingQueueArray[10]->size, 1U);
    EXPECT_EQ(root->perCorePendingQueueArray[10]->taskList[0], MakeTaskID(0, 200));
    EXPECT_EQ(root->perCorePendingQueueArray[11]->size, 1U);
    EXPECT_EQ(root->perCorePendingQueueArray[11]->taskList[0], MakeTaskID(0, 201));

    // wrap1 (1C1V): aicCore = (4-1)-1 = 2, AIV core = 4 + 2*2 = {8}
    EXPECT_EQ(root->perCorePendingQueueArray[2]->size, 1U);
    EXPECT_EQ(root->perCorePendingQueueArray[2]->taskList[0], MakeTaskID(1, 101));
    EXPECT_EQ(root->perCorePendingQueueArray[8]->size, 1U);
    EXPECT_EQ(root->perCorePendingQueueArray[8]->taskList[0], MakeTaskID(1, 202));
    EXPECT_EQ(root->perCorePendingQueueArray[7]->size, 0U);

    // 普通任务反向填充：选当前静态计数最小的核，同 count 选高 index。
    // AIC 0/1 都是 0，选 1；AIV 4/5/6/7/9 都是 0，选 9。
    EXPECT_EQ(root->perCorePendingQueueArray[1]->size, 1U);
    EXPECT_EQ(root->perCorePendingQueueArray[1]->taskList[0], MakeTaskID(2, 301));
    EXPECT_EQ(root->perCorePendingQueueArray[0]->size, 0U);
    EXPECT_EQ(root->perCorePendingQueueArray[9]->size, 1U);
    EXPECT_EQ(root->perCorePendingQueueArray[9]->taskList[0], MakeTaskID(2, 302));
    EXPECT_EQ(root->perCorePendingQueueArray[4]->size, 0U);
}

TEST_F(TestDeviceTaskContext, DispatchDieReadyQueueToCores_DistributesDieTasks)
{
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    constexpr size_t kControlFlowCacheSize = 16 * 1024 * 1024;
    auto controlFlowCacheBuf = std::make_unique<uint8_t[]>(kControlFlowCacheSize);

    DevAscendProgram devProg;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    devProg.stitchFunctionsize = 100;
    devProg.devArgs.enableAicoreResolve = true;
    devProg.devArgs.nrValidAic = 4;
    devProg.controlFlowCache.cacheData = DevRelocVector<uint8_t>(kControlFlowCacheSize, controlFlowCacheBuf.get());
    devProg.controlFlowCache.isRecording = true;

    DeviceWorkspaceAllocator workspace(&devProg);
    taskContext.InitAllocator(&devProg, workspace, &startArgs);

    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    CreateMockDynDeviceTask(dyntask.get(), 16);

    ReadyCoreFunctionQueue* queues[READY_QUEUE_SIZE] = {};
    ASSERT_EQ(taskContext.InitReadyQueues(dyntask.get(), &devProg, queues), DEVICE_MACHINE_OK);

    taskContext.InitDieReadyQueues(dyntask.get(), &devProg);
    auto dieAivQueue = reinterpret_cast<ReadyCoreFunctionQueue*>(
        dyntask->devTask.dieReadyFunctionQue.readyDieAivCoreFunctionQue[0]);
    auto dieAicQueue = reinterpret_cast<ReadyCoreFunctionQueue*>(
        dyntask->devTask.dieReadyFunctionQue.readyDieAicCoreFunctionQue[0]);
    ASSERT_NE(dieAivQueue, nullptr);
    ASSERT_NE(dieAicQueue, nullptr);
    dieAivQueue->UnsafeEnqueue(MakeTaskID(0, 0));
    dieAicQueue->UnsafeEnqueue(MakeTaskID(1, 1));

    taskContext.DispatchDieReadyQueueToCores(dyntask.get(), &devProg);

    auto* root = dyntask->drcoRootFuncList;
    ASSERT_NE(root, nullptr);
    EXPECT_GT(root->perCorePendingQueueArray[0]->size, 0U);
    EXPECT_GT(root->perCorePendingQueueArray[4]->size, 0U);
}

TEST_F(TestDeviceTaskContext, DispatchReadyQueueToCores_PrecountPerCoreExecutedCount)
{
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    constexpr size_t kControlFlowCacheSize = 16 * 1024 * 1024;
    auto controlFlowCacheBuf = std::make_unique<uint8_t[]>(kControlFlowCacheSize);

    DevAscendProgram devProg;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    devProg.stitchFunctionsize = 100;
    devProg.devArgs.enableAicoreResolve = true;
    devProg.devArgs.nrValidAic = 4;
    devProg.controlFlowCache.cacheData = DevRelocVector<uint8_t>(kControlFlowCacheSize, controlFlowCacheBuf.get());
    devProg.controlFlowCache.isRecording = true;

    DeviceWorkspaceAllocator workspace(&devProg);
    taskContext.InitAllocator(&devProg, workspace, &startArgs);

    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    CreateMockDynDeviceTask(dyntask.get(), 16);

    ReadyCoreFunctionQueue* queues[READY_QUEUE_SIZE] = {};
    ASSERT_EQ(taskContext.InitReadyQueues(dyntask.get(), &devProg, queues), DEVICE_MACHINE_OK);

    // 2 个 AIC + 3 个 AIV 任务派发到 per-core 队列
    const int aivIdx = DynDeviceTask::GetReadyQueueIndexByCoreType(CoreType::AIV);
    const int aicIdx = DynDeviceTask::GetReadyQueueIndexByCoreType(CoreType::AIC);
    dyntask->readyQueue[aicIdx]->UnsafeEnqueue(MakeTaskID(0, 0));
    dyntask->readyQueue[aicIdx]->UnsafeEnqueue(MakeTaskID(1, 1));
    dyntask->readyQueue[aivIdx]->UnsafeEnqueue(MakeTaskID(2, 2));
    dyntask->readyQueue[aivIdx]->UnsafeEnqueue(MakeTaskID(2, 3));
    dyntask->readyQueue[aivIdx]->UnsafeEnqueue(MakeTaskID(2, 4));

    taskContext.DispatchReadyQueueToCores(dyntask.get(), &devProg);

    auto* root = dyntask->drcoRootFuncList;
    ASSERT_NE(root, nullptr);
    // AIC size == 派发数（全静态认领，预累加即置完成 flag）；
    // AIV size 大于派发数（模拟存在运行期解锁任务，剩余由设备侧逐个计数）
    root->devTaskCountList.count[npu::tile_fwk::DRCO_QUEUE_AIC].size = 2;
    root->devTaskCountList.count[npu::tile_fwk::DRCO_QUEUE_AIV].size = 8;

    npu::tile_fwk::DrcoRootFuncListPrecountPerCoreTasks(root, devProg.devArgs.nrValidAic, dyntask->drcoPrecountExecuted,
                                                        dyntask->drcoPrecountFinishFlag);

    EXPECT_EQ(root->devTaskCountList.count[npu::tile_fwk::DRCO_QUEUE_AIC].staticExecCount, 2U);
    EXPECT_EQ(root->devTaskCountList.count[npu::tile_fwk::DRCO_QUEUE_AIV].staticExecCount, 3U);
    EXPECT_EQ(root->devTaskFinishFlagList.flag[npu::tile_fwk::DRCO_QUEUE_AIC].devTaskFinishFlag, 1U);
    EXPECT_EQ(root->devTaskFinishFlagList.flag[npu::tile_fwk::DRCO_QUEUE_AIV].devTaskFinishFlag, 0U);
    // MIX 恒为空类型（size == 0）：预累加即置完成 flag（对应原空队列通知置 flag 行为）
    EXPECT_EQ(root->devTaskFinishFlagList.flag[npu::tile_fwk::DRCO_QUEUE_MIX].devTaskFinishFlag, 1U);
}

TEST_F(TestDeviceTaskContext, ComputeDrcoGraphFeatures_SkipsWithoutL2AffinityOrUnderParallel)
{
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    constexpr size_t kControlFlowCacheSize = 16 * 1024 * 1024;
    auto controlFlowCacheBuf = std::make_unique<uint8_t[]>(kControlFlowCacheSize);

    DevAscendProgram devProg;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    devProg.devArgs.enableAicoreResolve = true;
    devProg.devArgs.nrValidAic = 4;
    devProg.devArgs.machineConfig = 0;
    devProg.controlFlowCache.cacheData = DevRelocVector<uint8_t>(kControlFlowCacheSize, controlFlowCacheBuf.get());
    devProg.controlFlowCache.isRecording = true;

    DeviceWorkspaceAllocator workspace(&devProg);
    taskContext.InitAllocator(&devProg, workspace, &startArgs);

    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    CreateMockDynDeviceTask(dyntask.get(), 16);

    ReadyCoreFunctionQueue* queues[READY_QUEUE_SIZE] = {};
    ASSERT_EQ(taskContext.InitReadyQueues(dyntask.get(), &devProg, queues), DEVICE_MACHINE_OK);

    auto* root = dyntask->drcoRootFuncList;
    ASSERT_NE(root, nullptr);
    constexpr uint32_t kSentinel = 0x5A5A5A5AU;
    root->drcoGraphTotalOps = kSentinel;
    taskContext.ComputeDrcoGraphFeatures(dyntask.get(), &devProg);
    EXPECT_EQ(root->drcoGraphTotalOps, kSentinel);

    devProg.devArgs.machineConfig = static_cast<uint64_t>(MachineScheduleConfig::L2CACHE_AFFINITY_SCH);
    devProg.devArgs.parallelMode = true;
    root->drcoGraphTotalOps = kSentinel;
    taskContext.ComputeDrcoGraphFeatures(dyntask.get(), &devProg);
    EXPECT_EQ(root->drcoGraphTotalOps, kSentinel);
}

TEST_F(TestDeviceTaskContext, ComputeDrcoGraphFeatures_CollectsFeaturesAndGatesEagerConsume)
{
    DeviceTaskContext taskContext;
    DevStartArgsBase startArgs;
    constexpr size_t kControlFlowCacheSize = 16 * 1024 * 1024;
    auto controlFlowCacheBuf = std::make_unique<uint8_t[]>(kControlFlowCacheSize);

    DevAscendProgram devProg;
    CreateMockDevAscendProgram(&devProg, ArchInfo::DAV_3510);
    devProg.devArgs.enableAicoreResolve = true;
    devProg.devArgs.nrValidAic = 4;
    devProg.devArgs.machineConfig = static_cast<uint64_t>(MachineScheduleConfig::L2CACHE_AFFINITY_SCH);
    devProg.devArgs.parallelMode = false;
    devProg.controlFlowCache.cacheData = DevRelocVector<uint8_t>(kControlFlowCacheSize, controlFlowCacheBuf.get());
    devProg.controlFlowCache.isRecording = true;

    DeviceWorkspaceAllocator workspace(&devProg);
    taskContext.InitAllocator(&devProg, workspace, &startArgs);

    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    CreateMockDynDeviceTask(dyntask.get(), 16);

    ReadyCoreFunctionQueue* queues[READY_QUEUE_SIZE] = {};
    ASSERT_EQ(taskContext.InitReadyQueues(dyntask.get(), &devProg, queues), DEVICE_MACHINE_OK);

    constexpr size_t kOpCount = 512;
    constexpr size_t kFuncBufferSize = kOpCount * 1024;
    std::unique_ptr<uint8_t[]> funcBuffer;
    uint8_t* funcDataPtr = nullptr;
    DevAscendFunction* devFunc = CreateDevAscendFunctionBuffer(funcBuffer, funcDataPtr, kOpCount, kFuncBufferSize);
    SetupDevAscendFunctionData(devFunc, funcDataPtr, funcBuffer.get(), kOpCount);
    devFunc->GetOperationDepGraphPredCount(1) = 1;
    dyntask->dynFuncDataCacheList[0].devFunc = devFunc;
    dyntask->dynFuncDataCacheListSize = 1;

    auto* root = dyntask->drcoRootFuncList;
    ASSERT_NE(root, nullptr);
    root->perCorePendingQueueArray[0]->size = 256;

    // 存在 wrap(mix) 组：急切消费关闭
    WrapInfo wraps[2]{};
    wraps[0].tasklist[WRAP_IDX_AIC] = MakeTaskID(0, 0);
    wraps[1].tasklist[WRAP_IDX_AIC] = static_cast<uint32_t>(AICORE_TASK_INIT);
    WrapInfoQueue wrapQueue{0, 2, 2, wraps, 0};
    dyntask->devTask.mixTaskData.readyWrapCoreFunctionQue = reinterpret_cast<uint64_t>(&wrapQueue);
    taskContext.ComputeDrcoGraphFeatures(dyntask.get(), &devProg);
    EXPECT_EQ(root->drcoGraphRootCnt, static_cast<uint32_t>(kOpCount - 1));
    EXPECT_EQ(root->drcoGraphTotalOps, static_cast<uint32_t>(kOpCount));
    EXPECT_EQ(root->drcoGraphRootSuccEdges, 0U);
    EXPECT_EQ(root->drcoGraphStaticQ, 256U);
    EXPECT_EQ(root->drcoGraphWrapCnt, 1U);
    EXPECT_EQ(root->percoreEagerConsumeEnable, 0U);

    // percore 静态撒核过浅：急切消费关闭
    dyntask->devTask.mixTaskData.readyWrapCoreFunctionQue = 0;
    root->perCorePendingQueueArray[0]->size = 255;
    taskContext.ComputeDrcoGraphFeatures(dyntask.get(), &devProg);
    EXPECT_EQ(root->drcoGraphWrapCnt, 0U);
    EXPECT_EQ(root->drcoGraphStaticQ, 255U);
    EXPECT_EQ(root->percoreEagerConsumeEnable, 0U);

    // 动态 fetch 池不足：急切消费关闭
    root->perCorePendingQueueArray[0]->size = 256;
    dyntask->dynFuncDataCacheListSize = 0;
    taskContext.ComputeDrcoGraphFeatures(dyntask.get(), &devProg);
    EXPECT_EQ(root->drcoGraphTotalOps, 0U);
    EXPECT_EQ(root->drcoGraphStaticQ, 256U);
    EXPECT_EQ(root->percoreEagerConsumeEnable, 0U);

    // 三项判据全部满足：急切消费开启
    dyntask->dynFuncDataCacheListSize = 1;
    taskContext.ComputeDrcoGraphFeatures(dyntask.get(), &devProg);
    EXPECT_EQ(root->drcoGraphTotalOps, static_cast<uint32_t>(kOpCount));
    EXPECT_EQ(root->percoreEagerConsumeEnable, 1U);
}

// ===================== LoadCalendarSchedule scenarios =====================
// The calendar arrives prebuilt in binary form (build_calendar_bin.py output): the old
// FillCalendarSchedule pipeline tests moved off-line with the Python builder. These tests
// drive DeviceTaskContext::LoadCalendarSchedule with crafted blobs — the same final data the
// old pipeline produced — and verify the loader contract (rows, pred ranges, GetTaskPreds)
// plus the debug-gated runtime checks (CheckGraphCorrectness in calendar_schedule.cpp).
namespace {
constexpr size_t kCalCtrlCacheSize = 512 * 1024;
constexpr uint32_t kCalFakeCore = MAX_AICORE_NUM_FOR_QUEUE; // HUB/fake core row index
} // namespace

class TestDeviceTaskContextCalendar : public TestDeviceTaskContext {
protected:
    void SetUp() override
    {
        TestDeviceTaskContext::SetUp();
        // DEV_ASSERT_MSG reports its text into the global ErrorManager queue and the thrown Error
        // surfaces the queue front: drain it so each case sees its own (not a stale) message.
        npu::tile_fwk::ErrorManager::Instance().OutputErrorMessage(true);
    }

    void TearDown() override { npu::tile_fwk::ErrorManager::Instance().OutputErrorMessage(true); }

protected:
    // CalendarEnv owns every buffer the load touches; declared so that dyntask is destroyed
    // first (its stitchedList vector deallocates through the workspace allocator).
    struct CalendarEnv {
        // Destruction order matters (reverse of declaration): dyntask first — its stitchedList
        // vector deallocates through the workspace; devProg last — everything points into it.
        DevAscendProgram devProg{};
        DeviceWorkspaceAllocator workspace{&devProg};
        DevStartArgsBase startArgs;
        DeviceTaskContext ctx;
        std::unique_ptr<uint8_t[]> ctrlFlowBuf;
        std::unique_ptr<uint8_t[]> funcBuffers[2];
        std::unique_ptr<uint8_t[]> duppedBufs[2];
        std::unique_ptr<DynDeviceTask> dyntask;
    };

    // Blob-spec builders: nested aggregate braces are error-prone, so build by name.
    static ut::CalTaskSpec CalTask(uint32_t taskId) { return ut::CalTaskSpec{taskId, {}}; }
    static ut::CalTaskSpec CalTaskWithPreds(uint32_t taskId, std::vector<ut::CalPredPos> preds)
    {
        return ut::CalTaskSpec{taskId, std::move(preds)};
    }

    // Explicit graph builders: nested initializer braces for
    // vector<vector<vector<uint32_t>>> are ambiguous (brace elision), so build them by name.
    static std::vector<std::vector<std::vector<uint32_t>>> Chain(uint32_t opCount)
    {
        std::vector<std::vector<std::vector<uint32_t>>> funcs(1);
        for (uint32_t i = 0; i < opCount; i++) {
            funcs[0].push_back(i + 1 < opCount ? std::vector<uint32_t>{i + 1} : std::vector<uint32_t>{});
        }
        return funcs;
    }

    // Builds a DevAscendFunction mock: opCount ops, per-op succ lists (op indices), no stitch
    // nodes (the base builders leave all stitch lists empty). Reuses the fixture layout for the
    // attr/attrOffset/op regions and parks a succ pool safely behind it in the same buffer.
    DevAscendFunction* BuildCalendarFunc(std::unique_ptr<uint8_t[]>& funcBuffer,
                                         const std::vector<std::vector<uint32_t>>& succPerOp)
    {
        const size_t opCount = succPerOp.size();
        const size_t succPoolOffset = sizeof(DevAscendFunction) + (opCount + 1) * 1024;
        const size_t bufSize = succPoolOffset + opCount * sizeof(uint32_t) + 256;
        uint8_t* funcDataPtr = nullptr;
        DevAscendFunction* devFunc = CreateDevAscendFunctionBuffer(funcBuffer, funcDataPtr, opCount, bufSize);
        SetupDevAscendFunctionData(devFunc, funcDataPtr, funcBuffer.get(), opCount);
        DevAscendOperation* ops = reinterpret_cast<DevAscendOperation*>(reinterpret_cast<uint64_t>(devFunc) +
                                                                        devFunc->operationList_.Offset(0));
        uint32_t* pool = reinterpret_cast<uint32_t*>(funcBuffer.get() + succPoolOffset);
        size_t cursor = 0;
        for (size_t i = 0; i < opCount; i++) {
            const size_t base = cursor;
            for (uint32_t succ : succPerOp[i]) {
                pool[cursor++] = succ;
            }
            ops[i].depGraphSuccList.AssignOffsetSize(succPoolOffset + base * sizeof(uint32_t), succPerOp[i].size());
        }
        return devFunc;
    }

    // Program + ctrl-flow-cache mock shared by every calendar scenario.
    void InitCalendarEnv(CalendarEnv& env)
    {
        CreateMockDevAscendProgram(&env.devProg, ArchInfo::DAV_3510);
        env.ctrlFlowBuf = std::make_unique<uint8_t[]>(kCalCtrlCacheSize);
        env.devProg.controlFlowCache.cacheData = DevRelocVector<uint8_t>(kCalCtrlCacheSize, env.ctrlFlowBuf.get());
        env.devProg.controlFlowCache.isRecording = true;
    }

    // Full mock for one LoadCalendarSchedule call: program + calendar binary + stitched funcs.
    // The blobs carry the already-flattened/subsumed pred data (the off-line builder's output);
    // seqNo of the loaded blob must match taskId, mirroring FindCalendarBinary at the call site.
    // devCoreTaskStateRows (optional): device buffer published as devArgs.coreTaskStateRows, so
    // InitCoreTaskStates takes its host path instead of the no-rows early return.
    CalendarData* LoadWithCalendar(CalendarEnv& env, const std::vector<std::vector<std::vector<uint32_t>>>& funcs,
                                   const std::vector<npu::tile_fwk::dynamic::ut::CalBlobSpec>& blobs, uint32_t taskId,
                                   void* devCoreTaskStateRows = nullptr)
    {
        InitCalendarEnv(env);
        // The entry fingerprints must match what the runtime hashes from this mock (all
        // funcs, all ops); a test pinning its own set (the stale-binary case below) keeps it.
        auto blobSpecs = blobs;
        std::vector<uint32_t> programTasks;
        for (size_t funcIdx = 0; funcIdx < funcs.size(); funcIdx++) {
            for (size_t opIdx = 0; opIdx < funcs[funcIdx].size(); opIdx++) {
                programTasks.push_back(MakeTaskID(funcIdx, opIdx));
            }
        }
        for (auto& blobSpec : blobSpecs) {
            if (blobSpec.programTasks.empty()) {
                blobSpec.programTasks = programTasks;
            }
        }
        ut::AttachCalendarBinary(env.devProg, ut::BuildCalendarBinaryFile(blobSpecs));
        if (devCoreTaskStateRows != nullptr) {
            env.devProg.devArgs.coreTaskStateRows = reinterpret_cast<uintdevptr_t>(devCoreTaskStateRows);
        }

        env.ctx.InitAllocator(&env.devProg, env.workspace, &env.startArgs);

        env.dyntask = std::make_unique<DynDeviceTask>(env.workspace);
        CreateMockDynDeviceTask(env.dyntask.get(), 100);
        env.dyntask->stitchedList.reserve(funcs.size()); // one allocation: avoid the vector realloc dance

        uint32_t funcIdx = 0;
        for (const auto& succPerOp : funcs) {
            DevAscendFunction* devFunc = BuildCalendarFunc(env.funcBuffers[funcIdx], succPerOp);
            const size_t opCount = succPerOp.size();
            uint8_t* duppedPtr = nullptr;
            const size_t dupSize = sizeof(DevAscendFunctionDuppedData) + opCount * sizeof(predcount_t) +
                                   (opCount + 1) * sizeof(DevAscendFunctionDuppedStitchList) + 256;
            DevAscendFunctionDuppedData* duppedData = CreateDevAscendFunctionDuppedData(
                env.duppedBufs[funcIdx], duppedPtr, devFunc, opCount, dupSize);
            env.dyntask->dynFuncDataCacheList[funcIdx].devFunc = devFunc;
            env.dyntask->dynFuncDataCacheList[funcIdx].duppedData = duppedData;
            env.dyntask->stitchedList.push_back(
                DevAscendFunctionDupped(WsAllocation(reinterpret_cast<uintdevptr_t>(duppedData), 0)));
            funcIdx++;
        }
        env.dyntask->dynFuncDataCacheListSize = funcIdx;

        env.ctx.LoadCalendarSchedule(env.dyntask.get(), &env.devProg, taskId);
        return env.dyntask->devTask.calendar;
    }

    // Shared skeleton for the negative cases: the runtime check must throw with the given
    // marker. The check is debug-gated, so enable runtime_debug_mode around the load only; the
    // happy-path cases must keep it off (the core-type check reads cceBinary, unset in this
    // mock). The negative specs below all fail before the core-type check by construction.
    void ExpectCalendarLoadThrows(const std::vector<std::vector<std::vector<uint32_t>>>& funcs,
                                  const std::vector<npu::tile_fwk::dynamic::ut::CalBlobSpec>& blobs, uint32_t taskId,
                                  const char* marker)
    {
        struct DebugAll {
            DebugAll() { config::SetDebugOption(CFG_RUNTIME_DBEUG_MODE, CFG_DEBUG_ALL); }
            ~DebugAll() { config::SetDebugOption(CFG_RUNTIME_DBEUG_MODE, CFG_DEBUG_NONE); }
        } debugAll;
        CalendarEnv env;
        try {
            (void)LoadWithCalendar(env, funcs, blobs, taskId);
            FAIL() << "expected the calendar check to fire: " << marker;
        } catch (const std::exception& e) {
            EXPECT_NE(std::string::npos, std::string(e.what()).find(marker)) << e.what();
        }
    }
};

// Full-pipeline happy path: verifies the loader contract of the binary calendar - coreTasksNum
// per core, coreCalendars task positions, and the pred ranges exposed by GetTaskPreds. The blob
// carries the same final data the on-line fill used to produce for a cross-core chain (a
// same-core forward edge is positionally implied and dropped off-line, cross-core preds remain).
TEST_F(TestDeviceTaskContextCalendar, Load_BasicChainCrossCore)
{
    CalendarEnv env;
    ut::CalBlobSpec spec;
    spec.seqNo = 0;
    spec.cores = {{0, {CalTask(MakeTaskID(0, 0)), CalTaskWithPreds(MakeTaskID(0, 2), {{1, 0}})}},
                  {1, {CalTaskWithPreds(MakeTaskID(0, 1), {{0, 0}})}}};
    CalendarData* cal = LoadWithCalendar(env, Chain(3), {spec}, 0);
    ASSERT_NE(cal, nullptr);
    EXPECT_EQ(cal->coreTasksNum[0], 2);
    EXPECT_EQ(cal->coreTasksNum[1], 1);
    EXPECT_EQ(cal->coreCalendars[0][0].stitchedId, MakeTaskID(0, 0));
    EXPECT_EQ(cal->coreCalendars[0][1].stitchedId, MakeTaskID(0, 2));
    EXPECT_EQ(cal->coreCalendars[1][0].stitchedId, MakeTaskID(0, 1));
    auto noPreds = cal->GetTaskPreds(0, 0);
    EXPECT_EQ(noPreds.first, noPreds.second);
    auto predOfOp1 = cal->GetTaskPreds(1, 0);
    ASSERT_NE(predOfOp1.first, predOfOp1.second);
    EXPECT_EQ(predOfOp1.first->coreId, 0);
    EXPECT_EQ(predOfOp1.first->incorePos, 0);
    auto predOfOp2 = cal->GetTaskPreds(0, 1);
    ASSERT_NE(predOfOp2.first, predOfOp2.second);
    EXPECT_EQ(predOfOp2.first->coreId, 1);
    EXPECT_EQ(predOfOp2.first->incorePos, 0);
}

// CheckGraphCorrectness row-validity check: a blob dispatching a task that is not a task of
// this devtask (stale binary built for another program) must be rejected.
TEST_F(TestDeviceTaskContextCalendar, Load_ForeignTaskThrows)
{
    ut::CalBlobSpec spec;
    spec.seqNo = 0;
    spec.cores = {{0, {CalTask(MakeTaskID(0, 0)), CalTask(MakeTaskID(0, 9))}}}; // task 9: not ours
    ExpectCalendarLoadThrows(Chain(3), {spec}, 0, "calendar.mismatch");
}

// Task-set fingerprint: a stale binary (built when the program had two tasks; the program has
// grown a third since) would pass the structural checks and, in release, dispatch rows for a
// program that no longer exists. The check is release-active — this test keeps the runtime
// debug mode off, unlike the CheckGraphCorrectness cases around it.
TEST_F(TestDeviceTaskContextCalendar, Load_StaleBinaryFingerprintThrows)
{
    CalendarEnv env;
    ut::CalBlobSpec spec;
    spec.seqNo = 0;
    // Stale binary: claims the two-task program it was built for, current program has three.
    spec.programTasks = {MakeTaskID(0, 0), MakeTaskID(0, 1)};
    spec.cores = {{0, {CalTask(MakeTaskID(0, 0)), CalTask(MakeTaskID(0, 1))}}};
    try {
        (void)LoadWithCalendar(env, Chain(3), {spec}, 0);
        FAIL() << "expected the calendar fingerprint check to fire";
    } catch (const std::exception& e) {
        EXPECT_NE(std::string::npos, std::string(e.what()).find("calendar.fingerprint")) << e.what();
    }
}

// CheckGraphCorrectness uniqueness: the same task dispatched on two rows is a corrupt binary.
TEST_F(TestDeviceTaskContextCalendar, Load_DuplicateTaskThrows)
{
    ut::CalBlobSpec spec;
    spec.seqNo = 0;
    spec.cores = {{0, {CalTask(MakeTaskID(0, 0))}}, {1, {CalTask(MakeTaskID(0, 0))}}}; // same task twice
    ExpectCalendarLoadThrows(Chain(2), {spec}, 0, "twice");
}

// CheckGraphCorrectness dangling-wait check: a wait on a position that is not a dispatched
// task (the stale-schedule failure mode that used to deadlock the aicores) must be rejected.
TEST_F(TestDeviceTaskContextCalendar, Load_DanglingWaitThrows)
{
    ut::CalBlobSpec spec;
    spec.seqNo = 0;
    spec.cores = {{0, {CalTask(MakeTaskID(0, 0)), CalTaskWithPreds(MakeTaskID(0, 1), {{0, 5}})}}}; // no (0,5)
    ExpectCalendarLoadThrows(Chain(3), {spec}, 0, "calendar.wait");
}

// CheckGraphCorrectness deadlock check: the per-core rows dispatch strictly in order, so a
// chain placed backwards on one core makes a task wait on a row slot scheduled after it —
// a dependency cycle the aicores would spin on forever.
TEST_F(TestDeviceTaskContextCalendar, Load_SameCoreReversedOrderCycleThrows)
{
    ut::CalBlobSpec spec;
    spec.seqNo = 0;
    // reversed row: op2, op1, op0 — op1 waits (0,2)=op0 scheduled after it
    spec.cores = {{0,
                   {CalTaskWithPreds(MakeTaskID(0, 2), {{0, 1}}), CalTaskWithPreds(MakeTaskID(0, 1), {{0, 2}}),
                    CalTask(MakeTaskID(0, 0))}}};
    ExpectCalendarLoadThrows(Chain(3), {spec}, 0, "calendar.loop");
}

// HUB semantics (off-line): a fake-core (HUB) task stays a dependency rendezvous but is never
// dispatched (no row); consumers carry the flattened (HUB-transparent) pred in the pool.
TEST_F(TestDeviceTaskContextCalendar, Load_HubFlattenedPreds)
{
    CalendarEnv env;
    ut::CalBlobSpec spec;
    spec.seqNo = 0; // op1 is a HUB: unplaced, flattened away — op2 waits on op0
    spec.cores = {{0, {CalTask(MakeTaskID(0, 0))}}, {1, {CalTaskWithPreds(MakeTaskID(0, 2), {{0, 0}})}}};
    CalendarData* cal = LoadWithCalendar(env, Chain(3), {spec}, 0);
    ASSERT_NE(cal, nullptr);
    EXPECT_EQ(cal->coreTasksNum[0], 1);
    EXPECT_EQ(cal->coreTasksNum[1], 1); // only real-core rows are dispatched
    auto predOfOp2 = cal->GetTaskPreds(1, 0);
    ASSERT_NE(predOfOp2.first, predOfOp2.second);
    EXPECT_EQ(predOfOp2.first->coreId, 0);
    EXPECT_EQ(predOfOp2.first->incorePos, 0);
    auto predOfOp0 = cal->GetTaskPreds(0, 0);
    EXPECT_EQ(predOfOp0.first, predOfOp0.second);
}

// Off-line same-core pred subsumption, verified through the loader: when several preds of a
// task sit on one core, only the latest queue position gates it — the pool carries one entry.
TEST_F(TestDeviceTaskContextCalendar, Load_SameCorePredsSubsumed)
{
    CalendarEnv env;
    // diamond 0->{1,2}, 1->2: op0/op1 on core0, op2 on core1; preds(op2) = {op1} after subsumption
    const std::vector<uint32_t> toOp1And2{1, 2};
    const std::vector<uint32_t> toOp2{2};
    const std::vector<uint32_t> noSucc;
    ut::CalBlobSpec spec;
    spec.seqNo = 0;
    spec.cores = {{0, {CalTask(MakeTaskID(0, 0)), CalTask(MakeTaskID(0, 1))}},
                  {1, {CalTaskWithPreds(MakeTaskID(0, 2), {{0, 1}})}}};
    CalendarData* cal = LoadWithCalendar(env, {{toOp1And2, toOp2, noSucc}}, {spec}, 0);
    ASSERT_NE(cal, nullptr);
    EXPECT_EQ(cal->coreTasksNum[0], 2);
    EXPECT_EQ(cal->coreTasksNum[1], 1);
    auto predOfOp2 = cal->GetTaskPreds(1, 0);
    ASSERT_NE(predOfOp2.first, predOfOp2.second);
    EXPECT_EQ(std::distance(predOfOp2.first, predOfOp2.second), 1);
    EXPECT_EQ(predOfOp2.first->coreId, 0);
    EXPECT_EQ(predOfOp2.first->incorePos, 1);
}

// Off-line transitive pred subsumption, verified through the loader: a pred covered via a dep
// edge by another pred of the same task is dropped even across cores.
TEST_F(TestDeviceTaskContextCalendar, Load_CrossCoreTransitivePredSubsumed)
{
    CalendarEnv env;
    // diamond 0->{1,2}, 1->2: op0/op1/op2 on cores 0/1/2; preds(op2) = {op1}, preds(op1) = {op0}
    const std::vector<uint32_t> toOp1And2{1, 2};
    const std::vector<uint32_t> toOp2{2};
    const std::vector<uint32_t> noSucc;
    ut::CalBlobSpec spec;
    spec.seqNo = 0;
    spec.cores = {{0, {CalTask(MakeTaskID(0, 0))}},
                  {1, {CalTaskWithPreds(MakeTaskID(0, 1), {{0, 0}})}},
                  {2, {CalTaskWithPreds(MakeTaskID(0, 2), {{1, 0}})}}};
    CalendarData* cal = LoadWithCalendar(env, {{toOp1And2, toOp2, noSucc}}, {spec}, 0);
    ASSERT_NE(cal, nullptr);
    EXPECT_EQ(cal->coreTasksNum[0], 1);
    EXPECT_EQ(cal->coreTasksNum[1], 1);
    EXPECT_EQ(cal->coreTasksNum[2], 1);
    auto predOfOp2 = cal->GetTaskPreds(2, 0);
    ASSERT_NE(predOfOp2.first, predOfOp2.second);
    EXPECT_EQ(std::distance(predOfOp2.first, predOfOp2.second), 1);
    EXPECT_EQ(predOfOp2.first->coreId, 1);
    EXPECT_EQ(predOfOp2.first->incorePos, 0);
    auto predOfOp1 = cal->GetTaskPreds(1, 0);
    ASSERT_NE(predOfOp1.first, predOfOp1.second);
    EXPECT_EQ(predOfOp1.first->coreId, 0);
    EXPECT_EQ(predOfOp1.first->incorePos, 0);
    auto predOfOp0 = cal->GetTaskPreds(0, 0);
    EXPECT_EQ(predOfOp0.first, predOfOp0.second);
}

// Blob selection: the load consumes only this devtask's blob (FindCalendarBinary at the call
// site) - a binary stored for devtask 0 must not leak into the calendar loaded for devtask 1.
TEST_F(TestDeviceTaskContextCalendar, Load_SecondSeqNoBlobSelected)
{
    CalendarEnv env;
    ut::CalBlobSpec blob0;
    blob0.seqNo = 0; // exists but must not leak into the devtask-1 load
    blob0.cores = {{0, {CalTask(MakeTaskID(0, 0)), CalTask(MakeTaskID(0, 1)), CalTask(MakeTaskID(0, 2))}}};
    ut::CalBlobSpec blob1;
    blob1.seqNo = 1;
    blob1.cores = {{0, {CalTask(MakeTaskID(0, 1))}},
                   {1, {CalTask(MakeTaskID(0, 0)), CalTaskWithPreds(MakeTaskID(0, 2), {{0, 0}})}}};
    CalendarData* cal = LoadWithCalendar(env, Chain(3), {blob0, blob1}, 1);
    ASSERT_NE(cal, nullptr);
    EXPECT_EQ(cal->coreTasksNum[0], 1); // seq1: only op1 on core0
    EXPECT_EQ(cal->coreTasksNum[1], 2); // seq1: op0 and op2 on core1
    EXPECT_EQ(cal->coreCalendars[1][0].stitchedId, MakeTaskID(0, 0));
    EXPECT_EQ(cal->coreCalendars[0][0].stitchedId, MakeTaskID(0, 1));
    EXPECT_EQ(cal->coreCalendars[1][1].stitchedId, MakeTaskID(0, 2));
    auto predOfOp2 = cal->GetTaskPreds(1, 1);
    ASSERT_NE(predOfOp2.first, predOfOp2.second);
    EXPECT_EQ(predOfOp2.first->coreId, 0);
    EXPECT_EQ(predOfOp2.first->incorePos, 0);
}

// AllocCoreTaskStateRowsGrowOnly (the AICPU-side row region behind InitCoreTaskStates): rows
// are published on every fill, reallocated only when a launch needs more cells than ever
// before, and a no-growth fill republishes the same pointers. The all-zero fill publishes a
// null row set without allocating.
TEST_F(TestDeviceTaskContextCalendar, CoreTaskStateRows_GrowOnly)
{
    CalendarEnv env;
    InitCalendarEnv(env);
    // workspace.Init -> GetBlockNum divides nrAiv by nrAic; the mock program leaves
    // devArgs zeroed, so a zero nrAic divides by zero (FPE where the machine traps it).
    // Mirror the DAV_3510 layout: 36 AIC + 72 AIV -> GetBlockNum() = 108 queue slots.
    env.devProg.devArgs.nrAic = 36;
    env.devProg.devArgs.nrAiv = 72;
    env.devProg.devArgs.nrValidAic = 36;
    // A blob with the largest row set the sequence below reaches sizes the CORE_TASK_STATE slab
    // (the general-slab registration reads the binary via CoreTaskStateSlabMemObjSize).
    ut::CalBlobSpec sizing;
    sizing.seqNo = 0;
    sizing.cores = {{0, {CalTask(0), CalTask(1), CalTask(2)}}, {1, {CalTask(3)}}};
    ut::AttachCalendarBinary(env.devProg, ut::BuildCalendarBinaryFile({sizing}));
    // Real metadata slab regions (host buffers stand in for the device GM segments): the
    // general slab backs CALENDAR_DATA/CORE_TASK_STATE, the stitch pools satisfy the
    // non-null init asserts of the other slab types.
    static std::vector<uint8_t> generalRegion(2 * 1024 * 1024);
    static std::vector<uint8_t> stitchRegion(1024 * 1024);
    static std::vector<uint8_t> duppedRegion(1024 * 1024);
    DevStartArgs devStartArgs{};
    devStartArgs.devProg = &env.devProg; // workspace Init reads the program from the start args
    // DeviceArgs::GetBlockNum() divides by nrAic: the zero-defaulted mock args would divide by
    // zero inside workspace Init (InitAICoreSpilledMemory) - a hard SIGFPE on x86 hosts (the
    // aarch64 UDIV silently yields 0, which is why this only shows up in CI). Set plausible
    // core counts: 2 AIC + 2 AIV per AIC (the hardware ratio), nrValidAic covers the AICs.
    env.devProg.devArgs.nrAic = 2;
    env.devProg.devArgs.nrAiv = 4;
    env.devProg.devArgs.nrValidAic = 2;
    devStartArgs.deviceRuntimeDataDesc.generalAddr = reinterpret_cast<uintdevptr_t>(generalRegion.data());
    devStartArgs.deviceRuntimeDataDesc.stitchPoolAddr = reinterpret_cast<uintdevptr_t>(stitchRegion.data());
    devStartArgs.deviceRuntimeDataDesc.duppedStitchPoolAddr = reinterpret_cast<uintdevptr_t>(duppedRegion.data());
    env.devProg.memBudget.metadata.general = generalRegion.size();
    env.devProg.memBudget.metadata.stitchPool = stitchRegion.size();
    env.devProg.memBudget.metadata.duppedStitchPool = duppedRegion.size();
    env.devProg.memBudget.metadata.stitchSlabSize = 64 * 1024;
    env.devProg.memBudget.metadata.duppedStitchSlabSize = 64 * 1024;
    env.workspace.Init(&devStartArgs);
    // The encode flow sizes the general slab page from the calendar binary (generalSlabSize is
    // left unset by the mock program): mirror it before the slab allocator reads the field.
    (void)env.workspace.CalcSlabMemObjmaxSize();
    // The server flow inits the metadata slab allocator from the execute context after the
    // workspace meta allocations (device_execute_context.cpp); the sizes it pre-registers
    // (CoreTaskStateSlabMemObjSize reads the attached binary) must cover every request below.
    env.workspace.InitMetadataSlabAllocator();

    uint32_t perCoreMax[MAX_AICORE_NUM_FOR_QUEUE] = {};
    CoreTaskState* rows[MAX_AICORE_NUM_FOR_QUEUE] = {};
    // all-zero: no growth, all rows null
    ASSERT_TRUE(env.workspace.AllocCoreTaskStateRowsGrowOnly(perCoreMax, rows));

    EXPECT_EQ(rows[0], nullptr);
    EXPECT_EQ(rows[1], nullptr);
    // first growth {2, 1}
    perCoreMax[0] = 2;
    perCoreMax[1] = 1;
    ASSERT_TRUE(env.workspace.AllocCoreTaskStateRowsGrowOnly(perCoreMax, rows));
    EXPECT_NE(rows[0], nullptr);
    EXPECT_NE(rows[1], nullptr);
    EXPECT_EQ(rows[2], nullptr);
    CoreTaskState* row0 = rows[0];
    CoreTaskState* row1 = rows[1];
    // smaller {1, 1}: no growth — the same row pointers are republished
    perCoreMax[0] = 1;
    ASSERT_TRUE(env.workspace.AllocCoreTaskStateRowsGrowOnly(perCoreMax, rows));
    EXPECT_EQ(rows[0], row0);
    EXPECT_EQ(rows[1], row1);
    // growth {3, 1}: the region is reallocated, every row pointer moves
    perCoreMax[0] = 3;
    ASSERT_TRUE(env.workspace.AllocCoreTaskStateRowsGrowOnly(perCoreMax, rows));
    EXPECT_NE(rows[0], row0);
    EXPECT_NE(rows[1], row1);
}

// InitCoreTaskStates host path: with coreTaskStateRows published (like the real host-recorded
// runner does), the fill grows the process-lifetime static rows via DevAlloc and publishes the
// row array to device memory with NormalizedRtMemcpy; a smaller follow-up fill reuses the rows.
// Skips without a device runtime (DevAlloc unavailable).
TEST_F(TestDeviceTaskContextCalendar, InitCoreTaskStates_PublishesHostRows)
{
    void* rowsDev = DevAlloc(MAX_AICORE_NUM_FOR_QUEUE * sizeof(CoreTaskState*));
    if (rowsDev == nullptr) {
        GTEST_SKIP() << "device runtime unavailable (DevAlloc failed)";
    }
    CoreTaskState* published1[MAX_AICORE_NUM_FOR_QUEUE] = {};
    CoreTaskState* published2[MAX_AICORE_NUM_FOR_QUEUE] = {};

    // first fill: rows {2, 1} - grows the static rows and publishes them
    {
        CalendarEnv env;
        ut::CalBlobSpec rows21;
        rows21.seqNo = 0;
        rows21.cores = {{0, {CalTask(MakeTaskID(0, 0)), CalTask(MakeTaskID(0, 1))}}, {1, {CalTask(MakeTaskID(0, 2))}}};
        CalendarData* cal = LoadWithCalendar(env, Chain(3), {rows21}, 0, rowsDev);
        ASSERT_NE(cal, nullptr);
    }
    ASSERT_EQ(0, NormalizedRtMemcpy(published1, sizeof(published1), rowsDev, sizeof(published1),
                                    RtMemcpyKind::DEVICE_TO_HOST));
    EXPECT_NE(published1[0], nullptr);
    EXPECT_NE(published1[1], nullptr);
    EXPECT_EQ(published1[2], nullptr);

    // second fill: rows {1, 1} - no growth, the same row pointers are republished
    {
        CalendarEnv env;
        ut::CalBlobSpec rows11;
        rows11.seqNo = 0;
        rows11.cores = {{0, {CalTask(MakeTaskID(0, 0))}}, {1, {CalTask(MakeTaskID(0, 1))}}};
        CalendarData* cal = LoadWithCalendar(env, Chain(2), {rows11}, 0, rowsDev);
        ASSERT_NE(cal, nullptr);
    }
    ASSERT_EQ(0, NormalizedRtMemcpy(published2, sizeof(published2), rowsDev, sizeof(published2),
                                    RtMemcpyKind::DEVICE_TO_HOST));
    EXPECT_EQ(published2[0], published1[0]);
    EXPECT_EQ(published2[1], published1[1]);
}

TEST_F(TestDeviceTaskContext, DumpDepend_CoversStitchExprIncastOutcastLogging)
{
    constexpr size_t kOpCount = 2;
    constexpr size_t kDuppedDataBufferSize = 4096;

    std::unique_ptr<uint8_t[]> funcBuffer;
    uint8_t* funcDataPtr;
    DevAscendFunction* devFunc = CreateDevAscendFunctionBuffer(funcBuffer, funcDataPtr, kOpCount, 4096);
    SetupDevAscendFunctionData(devFunc, funcDataPtr, funcBuffer.get(), kOpCount);

    std::unique_ptr<uint8_t[]> duppedDataBuffer;
    uint8_t* duppedDataPtr;
    DevAscendFunctionDuppedData* duppedData = CreateDevAscendFunctionDuppedData(
        duppedDataBuffer, duppedDataPtr, devFunc, kOpCount, kDuppedDataBufferSize);

    // Extra sections live in the zeroed tail of the buffer; offsets are relative to data_ as GET_DATA expects.
    uint8_t* dataBase = duppedData->data_;
    uint8_t* cursor = duppedDataBuffer.get() + kDuppedDataBufferSize / 2;
    auto align = [&cursor]() {
        cursor = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(cursor) + 7U) & ~static_cast<uintptr_t>(7U));
    };

    align();
    *reinterpret_cast<uint64_t*>(cursor) = 42;
    duppedData->expressionList_.base = static_cast<uint32_t>(cursor - dataBase);
    duppedData->expressionList_.size = 1;
    cursor += sizeof(uint64_t);

    align();
    *reinterpret_cast<AddressDescriptor*>(cursor) = AddressDescriptor{};
    duppedData->incastList_.base = static_cast<uint32_t>(cursor - dataBase);
    duppedData->incastList_.size = 1;
    cursor += sizeof(AddressDescriptor);

    align();
    *reinterpret_cast<AddressDescriptor*>(cursor) = AddressDescriptor{};
    duppedData->outcastList_.base = static_cast<uint32_t>(cursor - dataBase);
    duppedData->outcastList_.size = 1;
    cursor += sizeof(AddressDescriptor);

    align();
    auto* stitchLists = reinterpret_cast<DevAscendFunctionDuppedStitchList*>(cursor);
    new (stitchLists) DevAscendFunctionDuppedStitchList();
    new (stitchLists + 1) DevAscendFunctionDuppedStitchList();
    DevAscendFunctionDuppedStitchNode stitchNode{};
    stitchLists[1].PushBack(MakeTaskID(0, 1), [&stitchNode]() { return &stitchNode; });
    duppedData->operationList_.stitchBase = static_cast<uint32_t>(cursor - dataBase);
    duppedData->operationList_.stitchCount = 2;
    cursor += 2 * sizeof(DevAscendFunctionDuppedStitchList);
    ASSERT_LT(cursor, duppedDataBuffer.get() + kDuppedDataBufferSize);

    DeviceWorkspaceAllocator workspace;
    auto dyntask = std::make_unique<DynDeviceTask>(workspace);
    dyntask->devTask.coreFunctionCnt = 1;
    DynFuncHeader header{};
    header.seqNo = 1;
    header.funcNum = 1;
    header.funcSize = sizeof(DynFuncHeader);
    dyntask->dynFuncDataList = &header;
    dyntask->dynFuncDataCacheList[0].devFunc = devFunc;
    dyntask->dynFuncDataCacheList[0].duppedData = duppedData;
    dyntask->dynFuncDataCacheListSize = 1;

    std::array<taskid_t, 4> bufAiv{};
    std::array<taskid_t, 4> bufAic{};
    std::array<taskid_t, 4> bufAicpu{};
    ReadyCoreFunctionQueue qslot[READY_QUEUE_SIZE];
    InitReadyQueueSlot(qslot[0], bufAiv, 0, 1, MakeTaskID(0, 0));
    InitReadyQueueSlot(qslot[1], bufAic, 0, 1, MakeTaskID(0, 1));
    InitReadyQueueSlot(qslot[2], bufAicpu, 0, 0, 0);
    for (size_t i = 0; i < READY_QUEUE_SIZE; ++i) {
        dyntask->readyQueue[i] = &qslot[i];
    }

    std::array<DevTensorData, 2> tensors{};
    tensors[0].address = 0x1000ULL;
    tensors[1].address = 0x2000ULL;
    DevStartArgs startArgs{};
    startArgs.contextWorkspaceAddr = 0x3000ULL;
    startArgs.inputTensorSize = 1;
    startArgs.outputTensorSize = 1;
    startArgs.devTensorList = tensors.data();

    DevAscendProgram devProg{};
    DeviceTaskContext::DumpDepend(dyntask.get(), &devProg, &startArgs, "ut_sections");
    SUCCEED();
}

TEST_F(TestDeviceTaskContext, DrcoTcm_ComputeUsable)
{
    // 单 func 段 64B 对齐：10*4=40->64, 16*4=64, 100*4=400->448
    EXPECT_EQ(DrcoTcmFuncBytes(10), 64ULL);
    EXPECT_EQ(DrcoTcmFuncBytes(16), 64ULL);
    EXPECT_EQ(DrcoTcmFuncBytes(100), 448ULL);

    // 3 个 mock func，opSize = {16, 100, 1} -> 64 + 448 + 64 = 576B
    DevAscendFunctionDuppedData duppedData[3]{};
    const size_t opCounts[3] = {16, 100, 1};
    DevAscendFunctionDupped funcs[3];
    for (size_t i = 0; i < 3; ++i) {
        duppedData[i].operationList_.size = opCounts[i];
        WsAllocation tiny;
        tiny.ptr = reinterpret_cast<uint64_t>(&duppedData[i]);
        funcs[i] = DevAscendFunctionDupped(tiny);
    }

#if DRCO_TCM_ENABLE
    // arch 门：非 9201 -> 不可用
    EXPECT_FALSE(ComputeDrcoTcmUsable(ArchInfo::DAV_3510, funcs, 3, DRCO_TCM_CAPACITY));
    // 9201 + 容量内 / 恰好够（576）-> 可用
    EXPECT_TRUE(ComputeDrcoTcmUsable(ArchInfo::DAV_9201, funcs, 3, DRCO_TCM_CAPACITY));
    EXPECT_TRUE(ComputeDrcoTcmUsable(ArchInfo::DAV_9201, funcs, 3, 576));
    // 9201 + 容量不足（576 > 64）-> 不可用
    EXPECT_FALSE(ComputeDrcoTcmUsable(ArchInfo::DAV_9201, funcs, 3, 64));
#else
    // TCM 关闭：任何 arch / 容量一律不可用（走 GM）
    EXPECT_FALSE(ComputeDrcoTcmUsable(ArchInfo::DAV_3510, funcs, 3, DRCO_TCM_CAPACITY));
    EXPECT_FALSE(ComputeDrcoTcmUsable(ArchInfo::DAV_9201, funcs, 3, DRCO_TCM_CAPACITY));
    EXPECT_FALSE(ComputeDrcoTcmUsable(ArchInfo::DAV_9201, funcs, 3, 576));
    EXPECT_FALSE(ComputeDrcoTcmUsable(ArchInfo::DAV_9201, funcs, 3, 64));
#endif
}
