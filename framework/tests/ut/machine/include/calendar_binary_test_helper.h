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
 * \file calendar_binary_test_helper.h
 * \brief Crafts binary calendar files (the tools/scripts/build_calendar_bin.py output format)
 *        for unit tests: blob specs in, file bytes out. Preds are given as final pool positions
 *        (already flattened/subsumed) — the tests verify the loader and the runtime checks, the
 *        pruning pipeline itself is covered off-line by the Python builder.
 */

#ifndef MACHINE_UT_CALENDAR_BINARY_TEST_HELPER_H
#define MACHINE_UT_CALENDAR_BINARY_TEST_HELPER_H

#include <algorithm>
#include <cstring>
#include <map>
#include <vector>
#include "interface/machine/device/tilefwk/aikernel_data.h"
#include "machine/utils/dynamic/dev_encode_program.h"

namespace npu::tile_fwk::dynamic::ut {

struct CalPredPos {
    uint32_t core;
    uint32_t incore;
};

struct CalTaskSpec {
    uint32_t taskId;
    std::vector<CalPredPos> preds; // positions the task waits on, in pool emission order
};

struct CalCoreSpec {
    uint32_t coreIdx;
    std::vector<CalTaskSpec> tasks; // row order
};

struct CalBlobSpec {
    uint32_t seqNo;
    std::vector<CalCoreSpec> cores;
    // Task-id set the entry fingerprint hashes (see CalendarBinaryEntry::taskSetHash); empty
    // -> derived from the row task ids, which suits every spec that schedules the whole
    // program. Tests that deliberately drop rows must pin the real program set here.
    std::vector<uint32_t> programTasks = {};
};

inline size_t Align8Test(size_t v) { return (v + 7) & ~size_t{7}; }

// Builds the whole calendar binary file (file header + blob index + blobs) for the specs.
// Layout must stay in sync with tools/scripts/build_calendar_bin.py.
inline std::vector<uint8_t> BuildCalendarBinaryFile(const std::vector<CalBlobSpec>& blobs)
{
    std::vector<std::vector<uint8_t>> blobBytes;
    for (const auto& blob : blobs) {
        CalendarBinaryBlobHeader hdr{};
        for (auto& off : hdr.coreCalOffsets) {
            off = CALENDAR_BINARY_NO_ROW; // 0 is a valid dense offset (the first row)
        }
        for (auto& off : hdr.predRangeOffsets) {
            off = CALENDAR_BINARY_NO_ROW;
        }
        hdr.predPoolOffset = CALENDAR_BINARY_NO_ROW;
        hdr.magic = CALENDAR_BINARY_BLOB_MAGIC;
        hdr.version = CALENDAR_BINARY_VERSION;
        hdr.seqNo = blob.seqNo;
        std::vector<uint8_t> dense;
        uint32_t predCells = 0;
        for (const auto& core : blob.cores) {
            const uint32_t rowLen = static_cast<uint32_t>(core.tasks.size());
            hdr.coreTasksNum[core.coreIdx] = rowLen;
            if (rowLen == 0) {
                continue;
            }
            hdr.coreCalOffsets[core.coreIdx] = static_cast<uint32_t>(dense.size());
            for (const auto& task : core.tasks) {
                dense.resize(dense.size() + sizeof(uint32_t));
                (void)memcpy(dense.data() + dense.size() - sizeof(uint32_t), &task.taskId, sizeof(uint32_t));
            }
            dense.resize(Align8Test(dense.size()));
        }
        for (const auto& core : blob.cores) {
            const uint32_t rowLen = static_cast<uint32_t>(core.tasks.size());
            if (rowLen == 0) {
                continue;
            }
            hdr.predRangeOffsets[core.coreIdx] = static_cast<uint32_t>(dense.size());
            for (const auto& task : core.tasks) {
                const uint32_t begin = predCells;
                predCells += static_cast<uint32_t>(task.preds.size());
                const CalendarData::PredRange range{begin, predCells};
                dense.resize(dense.size() + sizeof(range));
                (void)memcpy(dense.data() + dense.size() - sizeof(range), &range, sizeof(range));
            }
        }
        if (predCells != 0) {
            dense.resize(Align8Test(dense.size()));
            hdr.predPoolOffset = static_cast<uint32_t>(dense.size());
            for (const auto& core : blob.cores) {
                for (const auto& task : core.tasks) {
                    for (const auto& pred : task.preds) {
                        const CalendarData::QueuePosition pos{static_cast<uint16_t>(pred.core),
                                                              static_cast<uint16_t>(pred.incore)};
                        dense.resize(dense.size() + sizeof(pos));
                        (void)memcpy(dense.data() + dense.size() - sizeof(pos), &pos, sizeof(pos));
                    }
                }
            }
        }
        for (uint32_t core = 0; core < MAX_AICORE_NUM_FOR_QUEUE; core++) {
            hdr.totalCells += hdr.coreTasksNum[core];
        }
        hdr.predCells = predCells;
        hdr.denseBytes = static_cast<uint32_t>(dense.size());

        std::vector<uint8_t> bytes(sizeof(hdr) + dense.size());
        (void)memcpy(bytes.data(), &hdr, sizeof(hdr));
        (void)memcpy(bytes.data() + sizeof(hdr), dense.data(), dense.size());
        blobBytes.push_back(std::move(bytes));
    }

    std::vector<CalendarBinaryEntry> entries;
    uint64_t offset = sizeof(CalendarBinaryFileHeader) - sizeof(CalendarBinaryEntry) +
                      blobs.size() * sizeof(CalendarBinaryEntry);
    for (size_t i = 0; i < blobs.size(); i++) {
        // Entry fingerprint: the claimed task set, or (by default) every row task id — a
        // valid schedule covers the whole program, so the derived hash matches the runtime's.
        std::vector<uint32_t> taskIds = blobs[i].programTasks;
        if (taskIds.empty()) {
            for (const auto& core : blobs[i].cores) {
                for (const auto& task : core.tasks) {
                    taskIds.push_back(task.taskId);
                }
            }
        }
        std::sort(taskIds.begin(), taskIds.end());
        uint64_t taskSetHash = CalendarTaskSetHashMix(CALENDAR_TASK_HASH_OFFSET_BASIS,
                                                      static_cast<uint32_t>(taskIds.size()));
        for (uint32_t taskId : taskIds) {
            taskSetHash = CalendarTaskSetHashMix(taskSetHash, taskId);
        }
        entries.push_back(
            CalendarBinaryEntry{blobs[i].seqNo, static_cast<uint32_t>(blobBytes[i].size()), offset, taskSetHash});
        offset += blobBytes[i].size();
    }
    CalendarBinaryFileHeader fileHdr{
        CALENDAR_BINARY_FILE_MAGIC, CALENDAR_BINARY_VERSION, static_cast<uint32_t>(blobs.size()), 0, {}};
    std::vector<uint8_t> file;
    const size_t fileHeaderBytes = offsetof(CalendarBinaryFileHeader, entries);
    file.resize(fileHeaderBytes + entries.size() * sizeof(CalendarBinaryEntry));
    (void)memcpy(file.data(), &fileHdr, fileHeaderBytes);
    if (!entries.empty()) {
        (void)memcpy(file.data() + fileHeaderBytes, entries.data(), entries.size() * sizeof(CalendarBinaryEntry));
    }
    for (const auto& b : blobBytes) {
        file.insert(file.end(), b.begin(), b.end());
    }
    return file;
}

// Attaches an in-memory file to a mock DevAscendProgram (raw-pointer storage, DevRelocVector
// semantics of the old CalendarScheduleItem helper): calendarBinary + calendarBinaryIndex.
inline void AttachCalendarBinary(DevAscendProgram& prog, const std::vector<uint8_t>& fileBytes)
{
    // Raw-pointer storage: keep both buffers alive for the program's lifetime.
    static std::vector<std::vector<uint8_t>> keepAliveFiles;
    static std::vector<std::vector<CalendarBinaryEntry>> keepAliveEntries;
    keepAliveFiles.push_back(fileBytes);
    const auto& file = keepAliveFiles.back();
    const auto* fileHdr = reinterpret_cast<const CalendarBinaryFileHeader*>(file.data());
    keepAliveEntries.emplace_back();
    auto& entries = keepAliveEntries.back();
    for (uint32_t i = 0; i < fileHdr->blobCount; i++) {
        entries.push_back(fileHdr->entries[i]);
    }
    prog.calendarBinaryIndex.HostAssignDataSize(reinterpret_cast<uintdevptr_t>(entries.data()), entries.size());
    prog.calendarBinary.HostAssignDataSize(reinterpret_cast<uintdevptr_t>(file.data()), file.size());
}

} // namespace npu::tile_fwk::dynamic::ut

#endif // MACHINE_UT_CALENDAR_BINARY_TEST_HELPER_H
