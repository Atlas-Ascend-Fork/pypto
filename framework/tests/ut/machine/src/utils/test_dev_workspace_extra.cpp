/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include <gtest/gtest.h>
#include <cstring>
#include <memory>
#include <vector>

#include "interface/machine/device/tilefwk/aikernel_device_task.h"

#define private public
#include "machine/utils/dynamic/dev_workspace.h"
#include "calendar_binary_test_helper.h"
#include "machine/utils/dynamic/dev_encode_workspace.h"
#undef private

using namespace npu::tile_fwk;
using namespace npu::tile_fwk::dynamic;

class DevWorkspaceTest : public testing::Test {};

TEST_F(DevWorkspaceTest, Constructor_Default)
{
    DeviceWorkspaceAllocator allocator;
    EXPECT_EQ(allocator.devProg_, nullptr);
}

TEST_F(DevWorkspaceTest, Constructor_WithDevProg)
{
    DevAscendProgram prog{};
    DeviceWorkspaceAllocator allocator(&prog);
    EXPECT_EQ(allocator.devProg_, &prog);
}

TEST_F(DevWorkspaceTest, SwitchWParallelWorkSpace_SetsId)
{
    DeviceWorkspaceAllocator allocator;
    allocator.SwitchWParallelWorkSpace(5);
    EXPECT_EQ(allocator.curParallelWsId, 5u);
}

TEST_F(DevWorkspaceTest, StackWorkspaceAddr_ReturnsBase)
{
    DeviceWorkspaceAllocator allocator;
    allocator.stackWorkspaceBase_ = 0x12345678;
    EXPECT_EQ(allocator.StackWorkspaceAddr(), 0x12345678u);
}

TEST_F(DevWorkspaceTest, StandardStackWorkspacePerCore_ReturnsValue)
{
    DeviceWorkspaceAllocator allocator;
    allocator.standardStackWorkspacePerCore_ = 4096;
    EXPECT_EQ(allocator.StandardStackWorkspacePerCore(), 4096u);
}

TEST_F(DevWorkspaceTest, StitchCacheAddr_ReturnsPointer)
{
    DeviceWorkspaceAllocator allocator;
    allocator.stitchCacheAddr_ = 0xABCD0000;
    EXPECT_EQ(allocator.StitchCacheAddr(), reinterpret_cast<uint64_t*>(0xABCD0000));
}

TEST_F(DevWorkspaceTest, StitchCacheStride_ReturnsValue)
{
    DeviceWorkspaceAllocator allocator;
    allocator.stitchCacheStride_ = 100;
    EXPECT_EQ(allocator.StitchCacheStride(), 100u);
}

TEST_F(DevWorkspaceTest, StitchCacheEpoch_ReturnsLow16Bits)
{
    DevAscendProgram prog{};
    prog.stitchCacheEpoch_ = 0x12345678;
    DeviceWorkspaceAllocator allocator(&prog);
    EXPECT_EQ(allocator.StitchCacheEpoch(), 0x5678u);
}

TEST_F(DevWorkspaceTest, AdvanceStitchCacheEpoch_IncrementsEpoch)
{
    DevAscendProgram prog{};
    prog.stitchCacheEpoch_ = 100;
    prog.memBudget.metadata.stitchCacheSize = 0;
    DeviceWorkspaceAllocator allocator(&prog);
    allocator.stitchCacheAddr_ = 0;
    allocator.AdvanceStitchCacheEpoch();
    EXPECT_EQ(prog.stitchCacheEpoch_, 101u);
}

TEST_F(DevWorkspaceTest, AdvanceStitchCacheEpoch_SkipsZeroLowBits)
{
    DevAscendProgram prog{};
    prog.stitchCacheEpoch_ = 0xFFFF;
    prog.memBudget.metadata.stitchCacheSize = 0;
    DeviceWorkspaceAllocator allocator(&prog);
    allocator.stitchCacheAddr_ = 0;
    allocator.AdvanceStitchCacheEpoch();
    EXPECT_EQ(prog.stitchCacheEpoch_, 0x10001u);
}

TEST_F(DevWorkspaceTest, TENSOR_ADDR_ALIGNMENT_CorrectValue) { EXPECT_EQ(TENSOR_ADDR_ALIGNMENT, 512); }

TEST_F(DevWorkspaceTest, SUBMMIT_TASK_QUE_SIZE_CorrectValue) { EXPECT_EQ(SUBMMIT_TASK_QUE_SIZE, 512u); }

TEST_F(DevWorkspaceTest, ALLOC_NUM_ONE_SLAB_CorrectValue) { EXPECT_EQ(ALLOC_NUM_ONE_SLAB, 4); }

TEST_F(DevWorkspaceTest, CalculateVectorCapacity_Zero)
{
    DeviceWorkspaceAllocator allocator;
    EXPECT_EQ(allocator.CalculateVectorCapacity(0), 0u);
}

TEST_F(DevWorkspaceTest, CalculateVectorCapacity_SmallValues)
{
    DeviceWorkspaceAllocator allocator;
    EXPECT_EQ(allocator.CalculateVectorCapacity(1), 8u);
    EXPECT_EQ(allocator.CalculateVectorCapacity(5), 8u);
    EXPECT_EQ(allocator.CalculateVectorCapacity(8), 8u);
}

TEST_F(DevWorkspaceTest, CalculateVectorCapacity_PowerOfTwo)
{
    DeviceWorkspaceAllocator allocator;
    EXPECT_EQ(allocator.CalculateVectorCapacity(9), 16u);
    EXPECT_EQ(allocator.CalculateVectorCapacity(16), 16u);
    EXPECT_EQ(allocator.CalculateVectorCapacity(17), 32u);
    EXPECT_EQ(allocator.CalculateVectorCapacity(64), 64u);
    EXPECT_EQ(allocator.CalculateVectorCapacity(65), 128u);
}

TEST_F(DevWorkspaceTest, CalculateVectorCapacity_LargeValues)
{
    DeviceWorkspaceAllocator allocator;
    EXPECT_EQ(allocator.CalculateVectorCapacity(1000), 1024u);
    EXPECT_EQ(allocator.CalculateVectorCapacity(1024), 1024u);
    EXPECT_EQ(allocator.CalculateVectorCapacity(1025), 2048u);
}

TEST_F(DevWorkspaceTest, DeviceTaskMemTryRecycle_EmptyQueue)
{
    DeviceWorkspaceAllocator allocator;
    bool result = allocator.DeviceTaskMemTryRecycle();
    EXPECT_FALSE(result);
}

namespace {
void SetupDrcoTaskForRecycle(DeviceWorkspaceAllocator& allocator, DynDeviceTask& dyntask,
                             npu::tile_fwk::DrcoRootFuncList& rootFuncList, uint32_t totalTaskCount,
                             uint32_t devTaskFinished)
{
    dyntask.taskStageAllocMem.generalMetadataStageMem = {};
    dyntask.taskStageAllocMem.stitchStageMem = {};
    dyntask.dynFuncDataList = reinterpret_cast<npu::tile_fwk::DynFuncHeader*>(0x1);
    rootFuncList.totalTaskCount = totalTaskCount;
    rootFuncList.devTaskFinished = devTaskFinished;
    dyntask.drcoRootFuncList = &rootFuncList;
    allocator.submmitTaskQueue_.Enqueue(&dyntask);
}
} // namespace

TEST_F(DevWorkspaceTest, DeviceTaskMemTryRecycle_DevTaskFinished_SetsCanFree)
{
    DeviceWorkspaceAllocator allocator;
    auto dyntask = std::make_unique<DynDeviceTask>(allocator);
    npu::tile_fwk::DrcoRootFuncList rootFuncList{};
    SetupDrcoTaskForRecycle(allocator, *dyntask, rootFuncList, 16, 1);

    EXPECT_TRUE(allocator.DeviceTaskMemTryRecycle());
    EXPECT_TRUE(dyntask->taskStageAllocMem.canFree.load());
}

TEST_F(DevWorkspaceTest, DeviceTaskMemTryRecycle_TotalTaskCountZero_SetsCanFree)
{
    DeviceWorkspaceAllocator allocator;
    auto dyntask = std::make_unique<DynDeviceTask>(allocator);
    npu::tile_fwk::DrcoRootFuncList rootFuncList{};
    SetupDrcoTaskForRecycle(allocator, *dyntask, rootFuncList, 0, 0);

    EXPECT_TRUE(allocator.DeviceTaskMemTryRecycle());
    EXPECT_TRUE(dyntask->taskStageAllocMem.canFree.load());
}

TEST_F(DevWorkspaceTest, DeviceTaskMemTryRecycle_NotFinished_KeepsCanFreeFalse)
{
    DeviceWorkspaceAllocator allocator;
    auto dyntask = std::make_unique<DynDeviceTask>(allocator);
    npu::tile_fwk::DrcoRootFuncList rootFuncList{};
    SetupDrcoTaskForRecycle(allocator, *dyntask, rootFuncList, 16, 0);

    EXPECT_FALSE(allocator.DeviceTaskMemTryRecycle());
    EXPECT_FALSE(dyntask->taskStageAllocMem.canFree.load());
}

TEST_F(DevWorkspaceTest, DynDevTaskSlabMemObjSize_ReturnsSizeof)
{
    DeviceWorkspaceAllocator allocator;
    EXPECT_EQ(allocator.DynDevTaskSlabMemObjSize(), sizeof(struct DynDeviceTask));
}

TEST_F(DevWorkspaceTest, DuppedStitchSlabMemObjSize_ReturnsSizeof)
{
    DeviceWorkspaceAllocator allocator;
    EXPECT_EQ(allocator.DuppedStitchSlabMemObjSize(), sizeof(DevAscendFunctionDuppedStitch));
}

TEST_F(DevWorkspaceTest, ShmemWaitUntilCacheSlabMemObjSize_NoAicpuTask)
{
    DevAscendProgram prog{};
    prog.devArgs.hasAicpuTask = false;
    DeviceWorkspaceAllocator allocator(&prog);
    EXPECT_EQ(allocator.ShmemWaitUntilCacheSlabMemObjSize(), 0u);
}

TEST_F(DevWorkspaceTest, ShmemWaitUntilCacheSlabMemObjSize_WithAicpuTask)
{
    DevAscendProgram prog{};
    prog.devArgs.hasAicpuTask = true;
    DeviceWorkspaceAllocator allocator(&prog);
    EXPECT_GT(allocator.ShmemWaitUntilCacheSlabMemObjSize(), 0u);
}

TEST_F(DevWorkspaceTest, WrapQueSlabMemObjSize_NonDAV3510)
{
    DevAscendProgram prog{};
    prog.devArgs.archInfo = ArchInfo::DAV_2201;
    prog.stitchFunctionsize = 10;
    DeviceWorkspaceAllocator allocator(&prog);
    EXPECT_EQ(allocator.WrapQueSlabMemObjSize(), 0u);
}

TEST_F(DevWorkspaceTest, DieReadyQueSlabMemObjSize_NonDAV3510)
{
    DevAscendProgram prog{};
    prog.devArgs.archInfo = ArchInfo::DAV_2201;
    prog.stitchFunctionsize = 10;
    DeviceWorkspaceAllocator allocator(&prog);
    EXPECT_EQ(allocator.DieReadyQueSlabMemObjSize(), 0u);
}

TEST_F(DevWorkspaceTest, ReadyQueSlabMemObjSize_ReturnsValue)
{
    DevAscendProgram prog{};
    prog.stitchFunctionsize = 10;
    DeviceWorkspaceAllocator allocator(&prog);
    uint32_t size = allocator.ReadyQueSlabMemObjSize();
    EXPECT_GT(size, 0u);
}

TEST_F(DevWorkspaceTest, DynFuncDataSlabMemObjSize_ReturnsValue)
{
    DeviceWorkspaceAllocator allocator;
    uint32_t size = allocator.DynFuncDataSlabMemObjSize();
    EXPECT_GT(size, 0u);
}

TEST_F(DevWorkspaceTest, VecStitchListSLabMemObjSize_ReturnsValue)
{
    DeviceWorkspaceAllocator allocator;
    uint32_t size = allocator.VecStitchListSLabMemObjSize();
    EXPECT_GT(size, 0u);
}

TEST_F(DevWorkspaceTest, RecycleDevFuncWorkspace_NoOpWithoutInit)
{
    DeviceWorkspaceAllocator allocator;
    allocator.curParallelWsId = 0;
    allocator.RecycleDevFuncWorkspace();
    SUCCEED();
}

TEST_F(DevWorkspaceTest, VerifyStitchedListMemory_EmptyList)
{
    DeviceWorkspaceAllocator allocator;
    DevStartArgs args{};
    allocator.VerifyStitchedListMemory(args, nullptr, 0);
    SUCCEED();
}

TEST_F(DevWorkspaceTest, DumpMemoryUsage_NoOpWithoutInit)
{
    DeviceWorkspaceAllocator allocator;
    allocator.DumpMemoryUsage("test_hint");
    SUCCEED();
}

TEST_F(DevWorkspaceTest, ResetAicpuMemCounter_NoOpWithoutInit)
{
    DeviceWorkspaceAllocator allocator;
    allocator.ResetAicpuMemCounter();
    SUCCEED();
}

TEST_F(DevWorkspaceTest, RewindMemoryDumper_NoOpWithoutInit)
{
    DeviceWorkspaceAllocator allocator;
    allocator.RewindMemoryDumper();
    SUCCEED();
}

TEST_F(DevWorkspaceTest, MarkAsNewStitchWindow_NoOpWithoutInit)
{
    DeviceWorkspaceAllocator allocator;
    allocator.MarkAsNewStitchWindow();
    SUCCEED();
}

TEST_F(DevWorkspaceTest, CalcSlabMemObjmaxSize_ReturnsValue)
{
    DevAscendProgram prog{};
    prog.stitchFunctionsize = 10;
    DeviceWorkspaceAllocator allocator(&prog);
    uint32_t size = allocator.CalcSlabMemObjmaxSize();
    EXPECT_GT(size, 0u);
}

TEST_F(DevWorkspaceTest, CalcStitchSlabMemObjmaxSize_ReturnsValue)
{
    DevAscendProgram prog{};
    prog.stitchFunctionsize = 10;
    DeviceWorkspaceAllocator allocator(&prog);
    uint32_t slabCapacity[16] = {0};
    uint32_t size = allocator.CalcStitchSlabMemObjmaxSize(slabCapacity);
    EXPECT_GT(size, 0u);
}

TEST_F(DevWorkspaceTest, CalcStitchWorkspace_AicpuResolve_OnlySharedTypes)
{
    DevAscendProgram prog{};
    prog.stitchFunctionsize = 100;
    uint64_t size = CalcStitchWorkspace(prog, false);
    EXPECT_GT(size, 0u);
}

TEST_F(DevWorkspaceTest, CalcStitchWorkspace_AicoreResolve_LargerThanAicpu)
{
    DevAscendProgram prog{};
    prog.stitchFunctionsize = 100;
    uint64_t sizeAicpu = CalcStitchWorkspace(prog, false);
    uint64_t sizeAicore = CalcStitchWorkspace(prog, true);
    // DRCO 场景额外预留 PER_CORE/LOCAL_READY_QUE/LOCAL_READY_MATRIX/PRED_COUNT 池内存
    EXPECT_GT(sizeAicore, sizeAicpu);
}

TEST_F(DevWorkspaceTest, CalculateSlabCapacityPerType_NullSlabCapacity)
{
    DevAscendProgram prog{};
    DeviceWorkspaceAllocator allocator(&prog);
    allocator.CalculateSlabCapacityPerType(4096, nullptr, 5);
    SUCCEED();
}

TEST_F(DevWorkspaceTest, CalculateSlabCapacityPerType_ExceedsMaxTypes)
{
    DevAscendProgram prog{};
    DeviceWorkspaceAllocator allocator(&prog);
    uint32_t slabCapacity[32] = {0};
    allocator.CalculateSlabCapacityPerType(4096, slabCapacity, 999);
    SUCCEED();
}

TEST_F(DevWorkspaceTest, DevFunctionDuppedSlabMemObjSize_ZeroMax)
{
    DevAscendProgram prog{};
    DeviceWorkspaceAllocator allocator(&prog);
    allocator.maxDevFuncDuppedSize_ = 0;
    uint32_t size = allocator.DevFunctionDuppedSlabMemObjSize();
    EXPECT_EQ(size, 0u);
}

TEST_F(DevWorkspaceTest, CalcMetadataItemPoolMemSize_ReturnsValue)
{
    DevAscendProgram prog{};
    prog.memBudget.tensor.runtimeOutcastPoolSize = 100;
    DeviceWorkspaceAllocator allocator(&prog);
    uint64_t size = allocator.CalcMetadataItemPoolMemSize(&prog);
    EXPECT_GT(size, 0u);
}

TEST_F(DevWorkspaceTest, CalcMetadataVectorMemSize_ReturnsValue)
{
    DevAscendProgram prog{};
    prog.symbolTable.size_ = 10;
    prog.slotSize = 20;
    prog.memBudget.tensor.devTaskBoundaryOutcastNum = 5;
    prog.memBudget.tensor.devTaskInnerTemporalOutcastNum = 5;
    DeviceWorkspaceAllocator allocator(&prog);
    uint64_t size = allocator.CalcMetadataVectorMemSize(&prog);
    EXPECT_GT(size, 0u);
}

TEST_F(DevWorkspaceTest, CalcMetadataSlotAllocatorMemSize_ReturnsValue)
{
    DevAscendProgram prog{};
    prog.memBudget.tensor.devTaskBoundaryOutcastNum = 10;
    prog.memBudget.tensor.devTaskInnerTemporalOutcastNum = 10;
    prog.memBudget.metadata.dynamicCellMatchSlotNum = 5;
    DeviceWorkspaceAllocator allocator(&prog);
    uint64_t size = allocator.CalcMetadataSlotAllocatorMemSize(&prog);
    EXPECT_GT(size, 0u);
}

TEST_F(DevWorkspaceTest, CalcAicpuMetaSlabAlloctorSlabPageSize_ReturnsValue)
{
    DevAscendProgram prog{};
    prog.stitchFunctionsize = 10;
    prog.memBudget.metadata.generalSlabSize = 4096;
    DeviceWorkspaceAllocator allocator(&prog);
    uint32_t pageSize = allocator.CalcAicpuMetaSlabAlloctorSlabPageSize(1024 * 1024);
    EXPECT_GT(pageSize, 0u);
}

TEST_F(DevWorkspaceTest, CalcDuppedStitchWorkspace_IsFourSlabs)
{
    DevAscendProgram prog{};
    uint64_t size = CalcDuppedStitchWorkspace(prog);
    uint32_t slabSize = prog.memBudget.metadata.duppedStitchSlabSize;
    EXPECT_GE(slabSize, 1024u * 1024u);
    EXPECT_EQ(size, (static_cast<uint64_t>(slabSize) * DUPPED_STITCH_BUDGET_PAGE_NUM) + SLAB_ALIGN_GRANULARITY);
    const SlabTypeBudget& budget = prog.memBudget.metadata
                                       .slabTypeBudget[ToUnderlying(WsAicpuSlabMemType::DUPPED_STITCH)];
    DeviceWorkspaceAllocator allocator(&prog);
    uint32_t objsPerPage = SlabWsAllocator::CalcObjsPerSlab(slabSize, allocator.DuppedStitchSlabMemObjSize());
    EXPECT_EQ(budget.estimatedPages, DUPPED_STITCH_BUDGET_PAGE_NUM);
    EXPECT_EQ(budget.estimatedObjs, objsPerPage * DUPPED_STITCH_BUDGET_PAGE_NUM);
    EXPECT_GT(budget.estimatedObjs, 0u);
}

TEST_F(DevWorkspaceTest, CalcStitchWorkspace_RecordsReadyQueBudget)
{
    DevAscendProgram prog{};
    prog.stitchFunctionsize = 8;
    CalcStitchWorkspace(prog, false);
    const SlabTypeBudget& budget = prog.memBudget.metadata.slabTypeBudget[ToUnderlying(WsAicpuSlabMemType::READY_QUE)];
    EXPECT_EQ(budget.estimatedObjs, static_cast<uint32_t>(READY_QUEUE_SIZE) << 2);
    EXPECT_GT(budget.estimatedPages, 0u);
}

TEST_F(DevWorkspaceTest, DuppedStitchPoolReachedSubmitLimit_UsesEightyPercent)
{
    DuppedStitchPoolUsage usage;
    usage.limitMaxAllocatedCount = 100;
    usage.allocatedObjCount = 79;
    EXPECT_FALSE(DeviceWorkspaceAllocator::DuppedStitchPoolReachedSubmitLimit(usage));
    usage.allocatedObjCount = 80;
    EXPECT_TRUE(DeviceWorkspaceAllocator::DuppedStitchPoolReachedSubmitLimit(usage));
    usage.limitMaxAllocatedCount = 0;
    EXPECT_FALSE(DeviceWorkspaceAllocator::DuppedStitchPoolReachedSubmitLimit(usage));
}

TEST_F(DevWorkspaceTest, CalendarSlabs_ZeroWithoutSchedule)
{
    DevAscendProgram prog{};
    DeviceWorkspaceAllocator allocator(&prog);
    EXPECT_EQ(allocator.CalendarDataSlabMemObjSize(), 0u);
    EXPECT_EQ(allocator.CoreTaskStateSlabMemObjSize(), 0u);
}

namespace {
// Blob dense area of a spec with per-core row lengths rowLens (no preds): calendar rows padded
// to 8 per core, then one PredRange row per core — mirrors BuildCalendarBinaryFile's layout.
size_t DenseBytesOfRows(const std::vector<uint32_t>& rowLens)
{
    size_t bytes = 0;
    for (uint32_t len : rowLens) {
        if (len != 0) {
            bytes = ut::Align8Test(bytes + len * sizeof(uint32_t));
        }
    }
    for (uint32_t len : rowLens) {
        if (len != 0) {
            bytes += len * sizeof(npu::tile_fwk::CalendarData::PredRange);
        }
    }
    return bytes;
}
} // namespace

TEST_F(DevWorkspaceTest, CalendarDataSlab_SizedByWidestSeqNoPerCoreMax)
{
    using ut::CalTaskSpec;
    DevAscendProgram prog{};
    std::vector<ut::CalBlobSpec> blobs;
    ut::CalBlobSpec widest;
    widest.seqNo = 0;
    widest.cores = {
        {0, {CalTaskSpec{10, {}}, CalTaskSpec{11, {}}}}, {1, {CalTaskSpec{12, {}}}}, {2, {CalTaskSpec{13, {}}}}};
    ut::CalBlobSpec narrow;
    narrow.seqNo = 1;
    narrow.cores = {{0, {CalTaskSpec{14, {}}}}};
    blobs = {widest, narrow};
    ut::AttachCalendarBinary(prog, ut::BuildCalendarBinaryFile(blobs));
    DeviceWorkspaceAllocator allocator(&prog);
    const size_t dense0 = DenseBytesOfRows({2, 1, 1}); // seqNo 0 is the widest
    const size_t expected = sizeof(npu::tile_fwk::CalendarData) + ut::Align8Test(dense0);
    EXPECT_GT(expected, 0u);
    EXPECT_EQ(allocator.CalendarDataSlabMemObjSize(), expected);
}

TEST_F(DevWorkspaceTest, CoreTaskStateSlab_SizesRealCoreCellsOnly)
{
    using ut::CalTaskSpec;
    DevAscendProgram prog{};
    ut::CalBlobSpec blob;
    blob.seqNo = 0; // per-core row lengths 2/1/1 (fake-core/HUB tasks carry no row at all)
    blob.cores = {
        {0, {CalTaskSpec{10, {}}, CalTaskSpec{11, {}}}}, {1, {CalTaskSpec{12, {}}}}, {2, {CalTaskSpec{13, {}}}}};
    ut::AttachCalendarBinary(prog, ut::BuildCalendarBinaryFile({blob}));
    DeviceWorkspaceAllocator allocator(&prog);
    const uint32_t expected = (2 + 1 + 1) * static_cast<uint32_t>(sizeof(npu::tile_fwk::CoreTaskState));
    EXPECT_EQ(allocator.CoreTaskStateSlabMemObjSize(), expected);
}

// CalculateSlabCapacityPerType wrote only the entries whose size function is non-null and
// non-zero; with Calendar off the CALENDAR_DATA / CORE_TASK_STATE size functions return 0, so
// their slots stayed uninitialized while every caller (e.g. CalcGeneralMetadataSlabWorkspace)
// reads the whole array for the workspace budget.
TEST_F(DevWorkspaceTest, CalculateSlabCapacityPerType_InitializesSkippedTypes)
{
    DevAscendProgram prog{};
    DeviceWorkspaceAllocator allocator(&prog);
    constexpr uint32_t garbage = 0xA5A5A5A5u; // stand-in for an uninitialized stack slot
    uint32_t slabCapacity[ToUnderlying(WsAicpuSlabMemType::SLAB_MEM_TYPE_BUTT)];
    for (auto& entry : slabCapacity) {
        entry = garbage;
    }
    allocator.CalculateSlabCapacityPerType(4096, slabCapacity,
                                           ToUnderlying(WsAicpuSlabMemType::COHERENT_SLAB_MEM_TYPE_BUTT));
    // Calendar off: the calendar-only slab types are skipped and must read back as 0
    EXPECT_EQ(slabCapacity[ToUnderlying(WsAicpuSlabMemType::CALENDAR_DATA)], 0u);
    EXPECT_EQ(slabCapacity[ToUnderlying(WsAicpuSlabMemType::CORE_TASK_STATE)], 0u);
    // nothing in the written range may survive uninitialized
    for (uint32_t i = 0; i < ToUnderlying(WsAicpuSlabMemType::COHERENT_SLAB_MEM_TYPE_BUTT); ++i) {
        EXPECT_NE(slabCapacity[i], garbage) << "slot " << i << " left uninitialized";
    }
}

// The function writes exactly [0, slabTypeNum): partial requests must not touch the rest.
TEST_F(DevWorkspaceTest, CalculateSlabCapacityPerType_PartialCountWritesOnlyRequested)
{
    DevAscendProgram prog{};
    DeviceWorkspaceAllocator allocator(&prog);
    constexpr uint32_t garbage = 0xA5A5A5A5u;
    uint32_t slabCapacity[ToUnderlying(WsAicpuSlabMemType::SLAB_MEM_TYPE_BUTT)];
    for (auto& entry : slabCapacity) {
        entry = garbage;
    }
    constexpr uint32_t requested = ToUnderlying(WsAicpuSlabMemType::DEV_DYN_TASK) + 1; // first 4 types
    allocator.CalculateSlabCapacityPerType(4096, slabCapacity, requested);
    for (uint32_t i = 0; i < requested; ++i) {
        EXPECT_NE(slabCapacity[i], garbage) << "slot " << i << " not written";
    }
    for (uint32_t i = requested; i < ToUnderlying(WsAicpuSlabMemType::SLAB_MEM_TYPE_BUTT); ++i) {
        EXPECT_EQ(slabCapacity[i], garbage) << "slot " << i << " written past slabTypeNum";
    }
}

// The CoreTaskState row table (140 pointers + 140 capacities) is calendar-mode state; it must be
// built lazily by the first grow-only fill and reused afterwards, so non-calendar programs never
// pay it in every DeviceWorkspaceAllocator.
TEST_F(DevWorkspaceTest, CoreTaskStateTable_LazyAllocatedOnFirstGrowOnlyFill)
{
    DevAscendProgram prog{};
    DeviceWorkspaceAllocator allocator(&prog);
    EXPECT_EQ(allocator.coreTaskStateTable_, nullptr); // fresh allocator: no table yet
    uint32_t perCoreMax[MAX_AICORE_NUM_FOR_QUEUE] = {};
    CoreTaskState* rows[MAX_AICORE_NUM_FOR_QUEUE] = {};
    // all-zero fill: no slab growth and null rows, but the table is created
    EXPECT_TRUE(allocator.AllocCoreTaskStateRowsGrowOnly(perCoreMax, rows));
    EXPECT_NE(allocator.coreTaskStateTable_, nullptr);
    for (CoreTaskState* row : rows) {
        EXPECT_EQ(row, nullptr);
    }
    // a second fill reuses the same table (no reallocation)
    auto* table = allocator.coreTaskStateTable_;
    EXPECT_TRUE(allocator.AllocCoreTaskStateRowsGrowOnly(perCoreMax, rows));
    EXPECT_EQ(allocator.coreTaskStateTable_, table);
}

// Non-calendar use (parallel-ws switching, slab sizing) must never build the table.
TEST_F(DevWorkspaceTest, CoreTaskStateTable_NotBuiltByNonCalendarUse)
{
    DevAscendProgram prog{};
    DeviceWorkspaceAllocator allocator(&prog);
    allocator.SwitchWParallelWorkSpace(1);
    uint32_t slabCapacity[ToUnderlying(WsAicpuSlabMemType::COHERENT_SLAB_MEM_TYPE_BUTT)] = {};
    allocator.CalculateSlabCapacityPerType(4096, slabCapacity,
                                           ToUnderlying(WsAicpuSlabMemType::COHERENT_SLAB_MEM_TYPE_BUTT));
    EXPECT_EQ(allocator.coreTaskStateTable_, nullptr);
}

// The grow-only fill aggregates per-core maxima ACROSS device tasks: two device tasks
// (seqNo 0/1) with schedules on disjoint cores request 16 cells ([8,0]+[0,8]) together,
// beyond the largest single device task's total (8 cells); the pre-registered slab objSize
// must cover it (RegistCache rejects a larger re-registration with a task-build assert).
TEST_F(DevWorkspaceTest, CoreTaskStateSlab_CoversCrossDevTaskPerCoreMaxima)
{
    using ut::CalTaskSpec;
    DevAscendProgram prog{};
    std::vector<CalTaskSpec> rowA; // 8 tasks on core 0
    for (uint32_t t = 0; t < 8; ++t) {
        rowA.push_back(CalTaskSpec{100u + t, {}});
    }
    std::vector<CalTaskSpec> rowB; // 8 tasks on core 1
    for (uint32_t t = 0; t < 8; ++t) {
        rowB.push_back(CalTaskSpec{200u + t, {}});
    }
    ut::CalBlobSpec blobA;
    blobA.seqNo = 0;
    blobA.cores = {{0, rowA}};
    ut::CalBlobSpec blobB;
    blobB.seqNo = 1;
    blobB.cores = {{1, rowB}};
    ut::AttachCalendarBinary(prog, ut::BuildCalendarBinaryFile({blobA, blobB}));
    DeviceWorkspaceAllocator allocator(&prog);
    // largest single device task total: 8 cells; sum of per-core maxima across device tasks: 16
    EXPECT_EQ(allocator.CoreTaskStateSlabMemObjSize(), 16u * sizeof(npu::tile_fwk::CoreTaskState));
}

// Per core the fill keeps the largest row any device task loaded, not the sum of them:
// two device tasks (seqNo 0/1) sharing core 0 size it to 6 cells (the larger row), never 10.
TEST_F(DevWorkspaceTest, CoreTaskStateSlab_PerCoreMaxNotSumAcrossDevTasks)
{
    using ut::CalTaskSpec;
    DevAscendProgram prog{};
    ut::CalBlobSpec blobA; // core 0: 4 tasks
    blobA.seqNo = 0;
    blobA.cores = {{0, {CalTaskSpec{10, {}}, CalTaskSpec{11, {}}, CalTaskSpec{12, {}}, CalTaskSpec{13, {}}}}};
    ut::CalBlobSpec blobB; // core 0: 6 tasks
    blobB.seqNo = 1;
    blobB.cores = {{0,
                    {CalTaskSpec{20, {}}, CalTaskSpec{21, {}}, CalTaskSpec{22, {}}, CalTaskSpec{23, {}},
                     CalTaskSpec{24, {}}, CalTaskSpec{25, {}}}}};
    ut::AttachCalendarBinary(prog, ut::BuildCalendarBinaryFile({blobA, blobB}));
    DeviceWorkspaceAllocator allocator(&prog);
    EXPECT_EQ(allocator.CoreTaskStateSlabMemObjSize(), 6u * sizeof(npu::tile_fwk::CoreTaskState));
}
