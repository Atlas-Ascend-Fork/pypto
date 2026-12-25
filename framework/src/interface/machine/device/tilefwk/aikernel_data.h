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
 * \file aikernel_data.h
 * \brief
 */

#ifndef AIKERNEL_DATA_H
#define AIKERNEL_DATA_H
#include <cstddef>
#include <atomic>
#include <utility>
#include "tilefwk/aikernel_define.h"
#include "tilefwk/aikernel_tensor.h"
#include "tilefwk/aikernel_device_task.h"
#include "tilefwk/aikernel_runtime_data_ring_buffer.h"

struct LogContext;

namespace npu::tile_fwk {

constexpr uint32_t HCCL_GROUP_NUM = 2;

// Cap on the op count covered by stitchCache: stride = min(rootFuncMaxCallOpsize, this value), so the
// dense u64 table stays at 3000 x 3000 x 8 = 72,000,000 B (68.66 MiB) and the 31-bit DRCO offsets can't exceed 2 GiB.
constexpr uint32_t STITCH_CACHE_MAX_OP_SIZE = 3000;

// AIV/AIC/HUB_MIX 取值与 DRCO_QUEUE_AIV/AIC/MIX 一一对应：DRCO 设备侧把 taskId 中解码出的 coreType
// 直接用作就绪队列下标；调整取值须与 DRCO_QUEUE_* 联动（下方 static_assert 强校验）
enum class CoreType { AIV = 0, AIC = 1, HUB_MIX = 2, AICPU = 3, HUB = 4, GMATOMIC = 5, MIX = 6, INVALID = 20 };
static_assert(static_cast<uint32_t>(CoreType::AIV) == DRCO_QUEUE_AIV, "CoreType::AIV must align with DRCO_QUEUE_AIV");
static_assert(static_cast<uint32_t>(CoreType::AIC) == DRCO_QUEUE_AIC, "CoreType::AIC must align with DRCO_QUEUE_AIC");
static_assert(static_cast<uint32_t>(CoreType::HUB_MIX) == DRCO_QUEUE_MIX,
              "CoreType::HUB_MIX must align with DRCO_QUEUE_MIX");

struct CoreFuncParam {
    __gm__ npu::tile_fwk::DynFuncData* funcData;
    __gm__ npu::tile_fwk::DynFuncHeader* funcHeader;
    __gm__ uint64_t* opAttrs;
    __gm__ uint64_t* exprTbl;
    uint32_t taskId;
    LogContext* ctx;
    /* Per-leaf table base: arena+elemIndex, or embedded rawTensorAddr when no arena. */
    __gm__ uint64_t* rawTensorAddr;
};

/*
    |--------16bit-------------|----16bit----|----1bit----|-----1bit------|------1bit-----|-----3bit--------|---10bit---|---16bit--|
    |-parallel ctx modifyflag--|--devtaskid--|----rspflag-|--pingpongflag-|---dcci flag---|--prallel index--|--func
   id--|--opindex-|
*/
#define TASKID_TASK_BITS 16
#define TASKID_TASK_MASK ((1 << TASKID_TASK_BITS) - 1)

#define TASKID_FUNC_BITS 10
#define TASKID_FUNC_MASK ((1 << TASKID_FUNC_BITS) - 1)

#define TASKID_PARALLEL_INDEX_BITS 3
#define TASKID_PARALLEL_INDEX_MASK ((1 << TASKID_PARALLEL_INDEX_BITS) - 1)

#define TASKID_DEVTASK_DCCI_BITS 1
#define TASKID_DEVTASK_DCCI_MASK ((1 << TASKID_DEVTASK_DCCI_BITS) - 1)

/* DRCO successor-list entry 的 encode 方式（32bit；entry = succOpIdx | (CoreType << 29)，非完整 taskId）：
    |-----3bit-----|-----11bit-----|-----1bit------------|-----1bit-----|------16bit--------|
    |---core type--|--unused/rsv---|--dummy ending bit---|--pair  bit---|--operation index---|
    bit31-29：core type（TASKID_DRCO_CT_SHIFT=29，TASKID_DRCO_CT_MASK=0x7）
    bit28-18：unused/reserved（drco succ 表中 bit16-28 原本空闲）
    bit17   ：DRCO_SUCC_DUMMY_ENDING_BIT（succ 为 dummyEnding 时置位）
    bit16   ：DRCO_SUCC_PAIR_BIT（偶数对齐 (2k,2k+1) 配对标记）
    bit15-0 ：operation index（succ opIdx） */
/* DRCO-only: CoreType enum encoded into taskId bit31-29 (rspflag/pingpong/dcci flags, all consumed
 * only by the AICPU-dispatch path, which never runs under DRCO). Host encodes at DRCO successor-table
 * / stitch; device decodes to skip cceBinaryIndexList + cceBinary GM dereference. Per-core dispatch
 * queues stay unencoded: the queue slot already fixes the core type and ExecDrcoPerCoreTasks reads
 * only FuncID/TaskID. Bit28 (parallel-index MSB) left intact. */
constexpr uint32_t TASKID_DRCO_CT_SHIFT = TASKID_TASK_BITS + TASKID_FUNC_BITS + TASKID_PARALLEL_INDEX_BITS;
constexpr uint32_t TASKID_DRCO_CT_MASK = 0x7;

INLINE bool IsValidDrcoCoreType(uint32_t coreType)
{
    return coreType == static_cast<uint32_t>(CoreType::AIV) || coreType == static_cast<uint32_t>(CoreType::AIC) ||
           coreType == static_cast<uint32_t>(CoreType::HUB) || coreType == static_cast<uint32_t>(CoreType::HUB_MIX);
}

INLINE uint32_t EncodeDrcoCoreType(uint32_t taskId, uint32_t coreType)
{
    return taskId | (coreType << TASKID_DRCO_CT_SHIFT);
}

const uint32_t TASKID_DRCO_SUCC_SPECIAL_SHIFT = TASKID_TASK_BITS + TASKID_FUNC_BITS;
const uint32_t TASKID_DRCO_SUCC_SPECIAL_MASK = 0x3f;

constexpr uint32_t DRCO_SUCC_SPECIAL_PERCORE_SKIP_RESOLVE = 0x3f;
constexpr uint32_t DRCO_SUCC_SPECIAL_MIDDLE_QUEUE_MEMBER = 0x3c;
constexpr uint32_t DRCO_SUCC_SPECIAL_MIDDLE_QUEUE_MEMBER_SKIP = 0x3b;
constexpr uint32_t DRCO_SUCC_SPECIAL_MIDDLE_QUEUE_MEMBER_HUB = 0x3a;

/* DRCO-only: successor-table pairing. Entry bits 16-28 are free in the drco-encoded succ table
 * (entries are per-func opIdx, not full taskIds). Bit16 on an entry marks "this entry and the next
 * one are an even-aligned (2k, 2k+1) opIdx pair" (set at encode after a per-segment sort), so the
 * device resolve can decrement both packed predCount halves with one u64 atomicAdd. The even
 * alignment keeps the u64 slot naturally aligned: an odd start would both fault the hardware
 * atomic and overlap neighbouring pair domains without atomicity. Runtime pairing degrades
 * gracefully: entries without the bit take the original 32-bit path. */
constexpr uint32_t DRCO_SUCC_PAIR_BIT = 1u << 16;

constexpr uint32_t DRCO_SUCC_DUMMY_ENDING_BIT = 1u << 17;
/* u64 addend = -(1 | 1<<32): subtracts 1 from each 32-bit half of a packed predCount pair slot.
 * Valid only while neither half underflows (each pred edge resolves exactly once). */
constexpr uint64_t DRCO_SUCC_PAIR_DEC = 0xFFFFFFFEFFFFFFFFull;
/* Packed slot value (low | high << 32) where both halves are 1: each op's last unresolved edge is
 * the pair's own half-edge, so the resolver can fire both without the atomic. */
constexpr uint64_t DRCO_SUCC_PAIR_BOTH_ONE = 0x0000000100000001ull;

/* DevAscendFunctionOperationSuccInfo::staticIndexSizeAndStitchIndex 的并行位（bit63）：
 * 所有 DRCO 静态后继统一以 succNode 节点存储，低 32bit 恒为 succNodeIndex/succNodeSize；
 * bit63 = 1 表示大扇出分块 op（节点散射到消费核并行解依赖），0 表示生产核就地串行解。
 * stitchIndex 相应缩为 31bit（掩码读取）。 */
constexpr uint64_t DRCO_SUCC_PARALLEL_BIT = 1ull << 63;
constexpr uint64_t DRCO_STITCH_INDEX_MASK = 0x7FFFFFFFull;

#define TASKID_SHIFT32 32
#define TASKID_FROM_CTRL_TOPO_MASK ((1 << (TASKID_TASK_BITS + TASKID_FUNC_BITS)) - 1)

const uint32_t SCH_DEVTASK_MAX_PARALLELISM = (1 << TASKID_PARALLEL_INDEX_BITS);
// BN 窗口槽环与 cachedDevTasks 数组同维（v4 槽归属改结构上下文后无位宽耦合，数值须联动）
static_assert(SCH_DEVTASK_MAX_PARALLELISM == DRCO_PARALLEL_WINDOW_SLOT_NUM,
              "BN window slot count must match cachedDevTasks dimension");

INLINE uint32_t FuncID(uint32_t taskId) { return (taskId >> TASKID_TASK_BITS) & TASKID_FUNC_MASK; }

INLINE uint32_t TaskID(uint32_t taskId) { return taskId & TASKID_TASK_MASK; }

INLINE uint32_t MakeTaskID(uint32_t rootId, uint32_t leafId) { return (rootId << TASKID_TASK_BITS) | leafId; }

INLINE uint32_t ParallelIndex(uint32_t taskId)
{
    return (taskId >> (TASKID_TASK_BITS + TASKID_FUNC_BITS)) & TASKID_PARALLEL_INDEX_MASK;
}

INLINE uint32_t DevTaskDcciFlag(uint32_t taskId)
{
    return (taskId >> (TASKID_TASK_BITS + TASKID_FUNC_BITS + TASKID_PARALLEL_INDEX_BITS)) & TASKID_DEVTASK_DCCI_MASK;
}

INLINE uint32_t MakeDrcoTaskId(uint32_t funcIdx, uint32_t opIdx, uint32_t coreType)
{
    return EncodeDrcoCoreType(MakeTaskID(funcIdx, opIdx), coreType);
}

INLINE uint32_t DrcoTaskCoreTypeOf(uint32_t taskId) { return (taskId >> TASKID_DRCO_CT_SHIFT) & TASKID_DRCO_CT_MASK; }

#define REG_VAL_DEVTASK_ID_BITS 24
#define REG_VAL_DEVTASK_ID_MASK ((1 << REG_VAL_DEVTASK_ID_BITS) - 1)

#define REG_VAL_PARALLEL_DEVTASK_CTX_MODIFYFLAG_BITS 8
#define REG_VAL_PARALLEL_DEVTASK_CTX_MODIFYFLAG_MASK ((1 << REG_VAL_PARALLEL_DEVTASK_CTX_MODIFYFLAG_BITS) - 1)

INLINE uint32_t DevTaskId(uint64_t highRegValue) { return highRegValue & REG_VAL_DEVTASK_ID_MASK; }

INLINE uint32_t ParallelDevTaskModifyFlag(uint64_t highRegValue)
{
    return (highRegValue >> REG_VAL_DEVTASK_ID_BITS) & REG_VAL_PARALLEL_DEVTASK_CTX_MODIFYFLAG_MASK;
}

union TaskIDUnion {
    struct {
        uint16_t leafIdx;
        uint16_t funcIdx;
    };
    uint32_t stitchedId;

    TaskIDUnion() {}
    TaskIDUnion(uint32_t _stitchedId) : stitchedId(_stitchedId) {}
};

template <typename T>
struct LockableQueueGeneric;
typedef LockableQueueGeneric<uint32_t> ReadyCoreFunctionQueue;

template <typename T>
struct QueueGeneric;
typedef QueueGeneric<uint32_t> ReadyCoreFunctionQueueUnsafe;

// Calendar state (read by KernelEntryCalendar): dense per-core rows laid out behind the header
// (host-side layout: CalendarDataAllocSize / InitCalendarRows, see dev_workspace.h and
// device_task_context.cpp).
struct CalendarData {
    struct QueuePosition {
        uint16_t coreId;
        uint16_t incorePos;
    };

    // Real-core rows only: HUB (fake-core) tasks are dependency rendezvous handled by the
    // HUB-transparent flattening — they are never dispatched, so they carry no calendar row.
    TaskIDUnion* coreCalendars[MAX_AICORE_NUM_FOR_QUEUE]{};
    uint16_t coreTasksNum[MAX_AICORE_NUM_FOR_QUEUE];
    // Flattened (HUB-transparent) predecessor index: per-core row indexed by incorePos gives
    // [begin, end) into predPool; non-HUB ancestors, deduplicated per task.
    struct PredRange {
        uint32_t begin;
        uint32_t end;
    };
    PredRange* taskPredRanges[MAX_AICORE_NUM_FOR_QUEUE]{};
    QueuePosition* predPool{};

    // Flattened (HUB-transparent) preds of a task by (coreId, incorePos).
    std::pair<const QueuePosition*, const QueuePosition*> GetTaskPreds(uint16_t coreId, uint16_t incorePos) const
    {
        const PredRange& range = taskPredRanges[coreId][incorePos];
        const auto* preds = predPool + range.begin;
        return {preds, preds + (range.end - range.begin)};
    }
};

// ---- Prebuilt CalendarData binary (produced by tools/scripts/build_calendar_bin.py) ----
// The graph checks, HUB flattening and transitive pred pruning run off-line in the Python
// builder; the devtask build only copies a blob into the workspace and fixes its row pointers.
// File: CalendarBinaryFileHeader + blobCount entries, then the concatenated blobs.
// Blob: CalendarBinaryBlobHeader + dense area; all offsets below are dense-area-relative,
// 0 means "no row" (fake core / empty pool). Layout must stay in sync with the Python builder.
// Each entry carries the program fingerprint of its devtask (taskSetHash): the loader
// recomputes it from the live stitchedList and rejects a binary built for another program
// version (DeviceTaskContext::LoadCalendarSchedule).
constexpr uint32_t CALENDAR_BINARY_FILE_MAGIC = 0x50434142u; // 'PCAB'
constexpr uint32_t CALENDAR_BINARY_BLOB_MAGIC = 0x50434242u; // 'PCBB'
constexpr uint32_t CALENDAR_BINARY_VERSION = 1u;
constexpr uint32_t CALENDAR_BINARY_NO_ROW = 0xFFFFFFFFu; // sentinel: dense offset "no row"

// Program fingerprint: FNV-1a over the devtask's task-id set — the task count, then every
// (funcIdx, opIdx) stitchedId in ascending order (the same enumeration DumpTopo writes into
// dyn_topo.txt; tools/scripts/build_calendar_bin.py mirrors it into each entry's taskSetHash).
constexpr uint64_t CALENDAR_TASK_HASH_OFFSET_BASIS = 14695981039346656037ull;
constexpr uint64_t CALENDAR_TASK_HASH_PRIME = 1099511628211ull;
INLINE uint64_t CalendarTaskSetHashMix(uint64_t hash, uint32_t value)
{
    for (uint32_t shift = 0; shift < 32; shift += 8) {
        hash = (hash ^ ((value >> shift) & 0xFFu)) * CALENDAR_TASK_HASH_PRIME;
    }
    return hash;
}

struct CalendarBinaryEntry {
    uint32_t seqNo;
    uint32_t blobBytes;   // header + dense area
    uint64_t blobOffset;  // from file start
    uint64_t taskSetHash; // CalendarTaskSetHashMix over the devtask's task-id set
};
// Keep the layout in sync with build_calendar_bin.py.
static_assert(sizeof(CalendarBinaryEntry) == offsetof(CalendarBinaryEntry, taskSetHash) + sizeof(uint64_t) &&
                  offsetof(CalendarBinaryEntry, taskSetHash) ==
                      offsetof(CalendarBinaryEntry, blobOffset) + sizeof(uint64_t) &&
                  offsetof(CalendarBinaryEntry, blobOffset) ==
                      offsetof(CalendarBinaryEntry, blobBytes) + sizeof(uint32_t) &&
                  alignof(CalendarBinaryEntry) == alignof(uint64_t),
              "CalendarBinaryEntry layout must stay in sync with the '<IIQQ' entry of build_calendar_bin.py");
struct CalendarBinaryFileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t blobCount;
    uint32_t reserved;
    CalendarBinaryEntry entries[1]; // blobCount entries follow
};
static_assert(offsetof(CalendarBinaryFileHeader, entries) ==
                      offsetof(CalendarBinaryFileHeader, reserved) + sizeof(uint32_t) &&
                  sizeof(CalendarBinaryFileHeader) ==
                      offsetof(CalendarBinaryFileHeader, entries) + sizeof(CalendarBinaryEntry) &&
                  alignof(CalendarBinaryFileHeader) == alignof(CalendarBinaryEntry),
              "CalendarBinaryFileHeader layout must stay in sync with the '<4I' header of build_calendar_bin.py");
struct CalendarBinaryBlobHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t seqNo;
    uint32_t totalCells;                                 // sum of the per-core row lengths
    uint32_t predCells;                                  // flattened pred pool entries
    uint32_t denseBytes;                                 // dense area size following this header
    uint32_t coreCalOffsets[MAX_AICORE_NUM_FOR_QUEUE];   // 0 = no row
    uint32_t predRangeOffsets[MAX_AICORE_NUM_FOR_QUEUE]; // 0 = no row
    uint32_t predPoolOffset;                             // 0 = no pool
    uint32_t coreTasksNum[MAX_AICORE_NUM_FOR_QUEUE];     // per-core row lengths (perCoreMax)
};
static_assert(sizeof(CalendarBinaryBlobHeader) ==
                      offsetof(CalendarBinaryBlobHeader, coreTasksNum) + MAX_AICORE_NUM_FOR_QUEUE * sizeof(uint32_t) &&
                  alignof(CalendarBinaryBlobHeader) == alignof(uint32_t),
              "CalendarBinaryBlobHeader layout must stay in sync with the blob-header format of build_calendar_bin.py");

// Per-core-task completion state, one cacheline cell per core task: single-dcci publish without
// disturbing other cores; roundIdxDone = round+1 (0 = never) for calendar dep-wait comparisons.
struct alignas(64) CoreTaskState {
    uint32_t roundIdxDone;
};

constexpr int32_t DRCO_MIDDLE_QUEUE_GATE_OPEN = 0x7fffffff;
} // namespace npu::tile_fwk

#endif
