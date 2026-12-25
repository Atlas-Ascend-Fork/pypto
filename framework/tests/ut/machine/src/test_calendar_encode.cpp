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
 * \file test_calendar_encode.cpp
 * \brief UT for the calendar submode host code: schedule JSON validation/fill (dev_encode),
 * ReEncodeDevProg (backend), calendar fill during the emulated devtask build (device_task_context).
 */

#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits.h>
#include <map>
#include <string>
#include <vector>
#include <fstream>

#include "interface/tensor/irbuilder.h"
#include "calendar_binary_test_helper.h"
#include "interface/tensor/runtime_slot.h"
#include "interface/configs/config_manager.h"
#include "interface/configs/config_manager_ng.h"
#include "interface/program/tilefwk_program.h"
#include "machine/utils/dynamic/dev_encode_program.h"
#include "tilefwk/core_func_data.h"
#include "machine/utils/dynamic/dev_encode_types.h"
#include "machine/host/host_codegen.h"
#include "machine/runtime/launcher/emulation_launcher.h"
#include "tilefwk/data_type.h"
#include "tilefwk/tilefwk_error.h"
#include "tilefwk/platform.h"
#include "test_machine_common.h"

using namespace npu::tile_fwk;
using namespace npu::tile_fwk::dynamic;

namespace {
constexpr const char* kChildEnv = "PYPTO_UT_CAL_CHILD";

bool IsCalendarChild() { return getenv(kChildEnv) != nullptr; }

// The calendar encode path asserts IsAicoreResolveEnabled(), whose result is cached by the first
// call in the process. To keep ENABLE_AICORE_RESOLVE=true scoped to the calendar cases only, all
// Calendar* tests run gated: the first test re-execs this binary with the env set and the
// Calendar* filter; in the parent process every other Calendar* test is skipped.
class CalendarGate : public testing::Test {};

class CalendarGated : public testing::Test {
protected:
    void SetUp() override
    {
        if (IsCalendarChild()) {
            Program::GetInstance().Reset();
            ProgramData::GetInstance().Reset();
            config::SetPlatformConfig(KEY_ENABLE_AIHAC_BACKEND, true);
        } else {
            GTEST_SKIP() << "runs inside the gated child process";
        }
    }
};
} // namespace

TEST_F(CalendarGate, ReexecResolveEnv)
{
    if (IsCalendarChild()) {
        SUCCEED(); // real Calendar* cases run in this child process
        return;
    }
    char exePath[PATH_MAX] = {0};
    ssize_t pathLen = readlink("/proc/self/exe", exePath, sizeof(exePath) - 1);
    ASSERT_GT(pathLen, 0);
    exePath[pathLen] = '\0';
    pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
        setenv("ENABLE_AICORE_RESOLVE", "true", 1);
        setenv(kChildEnv, "1", 1);
        execl(exePath, exePath, "--gtest_filter=Calendar*", nullptr);
        _exit(127);
    }
    int status = 0;
    ASSERT_EQ(pid, waitpid(pid, &status, 0));
    ASSERT_TRUE(WIFEXITED(status)) << "gated calendar run did not exit normally, status=" << status;
    ASSERT_EQ(0, WEXITSTATUS(status)) << "gated calendar run failed, exit=" << WEXITSTATUS(status);
}

namespace {
void SetCalendarOption(const std::string& json) { config::SetRuntimeOption<std::string>("calendar_schedule", json); }

// Records a one-iteration dynamic-loop function: out = Add(a, b). Encode happens at EndFunction.
template <typename TBuild>
Function* EncodeWithBuild(const char* name, TBuild build)
{
    int tiling = 32;
    TileShape::Current().SetVecTile(tiling, tiling);
    Tensor t0(DT_INT32, {tiling * 4, tiling * 4}, "t0");
    Tensor t1(DT_INT32, {tiling * 4, tiling * 4}, "t1");
    Tensor out(DT_INT32, {tiling * 4, tiling * 4}, "out");
    RecordFunc rec(name, {t0, t1}, {out});
    for ([[maybe_unused]] auto& step : rec) {
        LOOP(std::string(name) + "_L0", FunctionType::DYNAMIC_LOOP, i, LoopRange(1))
        {
            (void)i;
            build(t0, t1, out);
        }
    }
    rec.EndFunction();
    return Program::GetInstance().GetLastFunction();
}

// Writes a binary calendar file for the specs and returns its path (unique per call).
std::string WriteBinaryCalendarFile(const std::vector<ut::CalBlobSpec>& specs)
{
    static uint32_t counter = 0;
    const std::string path = "/tmp/ut_cal_bin_" + std::to_string(getpid()) + "_" + std::to_string(counter++) + ".bin";
    const auto bytes = ut::BuildCalendarBinaryFile(specs);
    std::ofstream of(path, std::ios::binary);
    of.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    of.close();
    return path;
}
} // namespace

// ---- Binary calendar input validation (InitCalendarSchedule) ----
// The JSON schedule validation moved off-line with the Python builder; what the encoder still
// validates is the binary file itself: existence, magic/version, blob bounds, the blob-declared
// internals (dense area, rows, pred ranges and pred pool inside their owning blob) and the
// ready-queue devtask limit.
TEST_F(CalendarGated, BinaryValidate_MissingFileThrows)
{
    SetCalendarOption("/tmp/ut_calendar_binary_that_does_not_exist.bin");
    EXPECT_ANY_THROW(
        EncodeWithBuild("cal_no_file", [](const Tensor& a, const Tensor& b, Tensor& o) { o = Add(a, b); }));
}

TEST_F(CalendarGated, BinaryValidate_BadMagicThrows)
{
    const std::string path = WriteBinaryCalendarFile({ut::CalBlobSpec{0, {{0, {ut::CalTaskSpec{0, {}}}}}}});
    std::vector<uint8_t> bytes;
    {
        std::ifstream f(path, std::ios::binary);
        bytes = std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    (void)remove(path.c_str());
    bytes[0] = 0x00; // corrupt the file magic
    const std::string badPath = path + ".bad";
    {
        std::ofstream f(badPath, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    SetCalendarOption(badPath);
    EXPECT_ANY_THROW(
        EncodeWithBuild("cal_bad_magic", [](const Tensor& a, const Tensor& b, Tensor& o) { o = Add(a, b); }));
    (void)remove(badPath.c_str());
}

// Ready-queue capacity: the aicores index slots by devTaskIdx without consuming, so the stream
// plus the end sentinel must fit at once - DEVICE_TASK_QUEUE_SIZE blobs must be rejected up
// front (DEVICE_TASK_QUEUE_SIZE - 1 is the max).
TEST_F(CalendarGated, BinaryValidate_TooManyDevtasksThrows)
{
    std::vector<ut::CalBlobSpec> blobs;
    for (uint32_t seqNo = 0; seqNo < static_cast<uint32_t>(npu::tile_fwk::DEVICE_TASK_QUEUE_SIZE); seqNo++) {
        ut::CalBlobSpec blob;
        blob.seqNo = seqNo;
        blob.cores = {{0, {ut::CalTaskSpec{0, {}}}}};
        blobs.push_back(blob);
    }
    SetCalendarOption(WriteBinaryCalendarFile(blobs));
    EXPECT_ANY_THROW(
        EncodeWithBuild("cal_too_many_devtasks", [](const Tensor& a, const Tensor& b, Tensor& o) { o = Add(a, b); }));
}

// The corrupt-blob cases: the outer file/blob bounds stay valid, only the blob-declared
// internals go bad — the dense size and the row / pred-range / pool offsets are what
// LoadCalendarSchedule trusts verbatim when it forms the row and pool pointers, so the loader
// must reject them up front instead of letting the dense copy read into the next blob or
// past the file end.
namespace {
// Builds a well-formed calendar file for the specs, lets `mutate` patch its bytes, and
// returns the path of the patched copy.
template <typename TMutate>
std::string WriteMutatedCalendarFile(const std::vector<ut::CalBlobSpec>& specs, TMutate mutate)
{
    const std::string goodPath = WriteBinaryCalendarFile(specs);
    std::vector<uint8_t> bytes;
    {
        std::ifstream f(goodPath, std::ios::binary);
        bytes = std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    (void)remove(goodPath.c_str());
    mutate(bytes);
    const std::string path = goodPath + ".bad";
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return path;
}

// The blob template for the corrupt cases: one core, two tasks, the second waiting on the
// first — dense = [8 B row][16 B pred ranges][4 B pool].
std::vector<ut::CalBlobSpec> CorruptBlobSpecs()
{
    ut::CalCoreSpec core;
    core.coreIdx = 0;
    core.tasks = {ut::CalTaskSpec{3, {}}, ut::CalTaskSpec{1, {{0, 0}}}};
    ut::CalBlobSpec blob;
    blob.seqNo = 0;
    blob.cores = {core};
    return {blob};
}

// Shared skeleton for the corrupt-blob cases: encode must throw, with the marker of the
// blob-internals validation in the message.
template <typename TMutate>
void ExpectBlobInternalsThrow(const char* encodeName, const std::vector<ut::CalBlobSpec>& specs, TMutate mutate,
                              const char* marker)
{
    const std::string path = WriteMutatedCalendarFile(specs, mutate);
    SetCalendarOption(path);
    try {
        (void)EncodeWithBuild(encodeName, [](const Tensor& a, const Tensor& b, Tensor& o) { o = Add(a, b); });
        ADD_FAILURE() << "expected the blob-internals validation to fire: " << marker;
    } catch (const std::exception& e) {
        // EndFunction runs the flow verifier, which rethrows encode errors as std::runtime_error(e.what());
        // (flow_verifier.cpp), and npu::tile_fwk::Error derives from std::exception too — assert on the
        // marker text, which survives the translation either way.
        EXPECT_NE(std::string::npos, std::string(e.what()).find(marker)) << e.what();
    }
    (void)remove(path.c_str());
}
} // namespace

// denseBytes declares more than the blob payload holds (the 64-bytes-remain / 128-declared
// shape): the dense copy in LoadCalendarSchedule would read into the next blob or past the
// file end.
TEST_F(CalendarGated, BinaryValidate_DenseBytesExceedBlobThrows)
{
    ExpectBlobInternalsThrow(
        "cal_dense_exceeds_blob", CorruptBlobSpecs(),
        [](std::vector<uint8_t>& bytes) {
            auto* fileHdr = reinterpret_cast<CalendarBinaryFileHeader*>(bytes.data());
            auto* blobHdr = reinterpret_cast<CalendarBinaryBlobHeader*>(bytes.data() + fileHdr->entries[0].blobOffset);
            blobHdr->denseBytes += 64;
        },
        "exceeds its blob");
}

// The row starts at the dense end minus one cell: its two cells run past the dense area.
TEST_F(CalendarGated, BinaryValidate_RowOverrunsDenseThrows)
{
    ExpectBlobInternalsThrow(
        "cal_row_overruns_dense", CorruptBlobSpecs(),
        [](std::vector<uint8_t>& bytes) {
            auto* fileHdr = reinterpret_cast<CalendarBinaryFileHeader*>(bytes.data());
            auto* blobHdr = reinterpret_cast<CalendarBinaryBlobHeader*>(bytes.data() + fileHdr->entries[0].blobOffset);
            blobHdr->coreCalOffsets[0] = blobHdr->denseBytes - sizeof(uint32_t);
        },
        "row for seqNo");
}

// The pred pool moves one QueuePosition past the dense end.
TEST_F(CalendarGated, BinaryValidate_PredPoolOverrunsDenseThrows)
{
    ExpectBlobInternalsThrow(
        "cal_pred_pool_overruns_dense", CorruptBlobSpecs(),
        [](std::vector<uint8_t>& bytes) {
            auto* fileHdr = reinterpret_cast<CalendarBinaryFileHeader*>(bytes.data());
            auto* blobHdr = reinterpret_cast<CalendarBinaryBlobHeader*>(bytes.data() + fileHdr->entries[0].blobOffset);
            blobHdr->predPoolOffset += sizeof(CalendarData::QueuePosition);
        },
        "pred pool for seqNo");
}

// The second task's pred window ends past the pool: GetTaskPreds would read predPool[begin,
// end) out of bounds.
TEST_F(CalendarGated, BinaryValidate_PredWindowExceedsPoolThrows)
{
    ExpectBlobInternalsThrow(
        "cal_pred_window_exceeds_pool", CorruptBlobSpecs(),
        [](std::vector<uint8_t>& bytes) {
            auto* fileHdr = reinterpret_cast<CalendarBinaryFileHeader*>(bytes.data());
            auto* blobHdr = reinterpret_cast<CalendarBinaryBlobHeader*>(bytes.data() + fileHdr->entries[0].blobOffset);
            auto* ranges = reinterpret_cast<CalendarData::PredRange*>(bytes.data() + fileHdr->entries[0].blobOffset +
                                                                      sizeof(CalendarBinaryBlobHeader) +
                                                                      blobHdr->predRangeOffsets[0]);
            ranges[1].end = blobHdr->predCells + 4;
        },
        "exceeds the pred pool");
}

// A per-core row length whose cell product wraps uint32 (2^30 cells x 4 B == 0 mod 2^32):
// 32-bit offset math would pass the containment check, 64-bit must not.
TEST_F(CalendarGated, BinaryValidate_RowLengthUint32WrapThrows)
{
    ExpectBlobInternalsThrow(
        "cal_row_length_wrap", CorruptBlobSpecs(),
        [](std::vector<uint8_t>& bytes) {
            auto* fileHdr = reinterpret_cast<CalendarBinaryFileHeader*>(bytes.data());
            auto* blobHdr = reinterpret_cast<CalendarBinaryBlobHeader*>(bytes.data() + fileHdr->entries[0].blobOffset);
            blobHdr->coreTasksNum[0] = 0x40000000u;
        },
        "row for seqNo");
}

// Verifies the encoded program carries the binary calendar: index entry, byte-exact blob copy
// and the data-segment order. Reloc vectors store offsets until launch: shift to real addresses
// before reading, shift back after.
TEST_F(CalendarGated, Binary_VerifiesProgramVectors)
{
    const std::string path = WriteBinaryCalendarFile({ut::CalBlobSpec{
        0, {{0, {{ut::CalTaskSpec{3, {}}, ut::CalTaskSpec{1, {}}}}}, {1, {{ut::CalTaskSpec{2, {{{0, 0}}}}}}}}}});
    std::vector<uint8_t> fileBytes;
    {
        std::ifstream f(path, std::ios::binary);
        fileBytes = std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    SetCalendarOption(path);
    Function* func = EncodeWithBuild("cal_binary_vectors",
                                     [](const Tensor& a, const Tensor& b, Tensor& o) { o = Add(a, b); });
    ASSERT_NE(func, nullptr);
    auto funcDynDev = func->GetDyndevAttribute();
    ASSERT_NE(funcDynDev, nullptr);
    auto* devProg = reinterpret_cast<DevAscendProgram*>(funcDynDev->devProgBinary.data());
    ASSERT_NE(devProg, nullptr);
    ASSERT_TRUE(devProg->HasCalendarSchedule());
    const std::vector<uint8_t> blobBase0 = funcDynDev->devProgBinary;
    const uint64_t progAddr = reinterpret_cast<uint64_t>(devProg);
    devProg->RelocProgram(0, progAddr);
    // Data segment order must mirror the reloc traversal (RelocProgram / CollectProgramRelocRanges
    // in dev_encode_program.*): symbolTable -> symbolTableNameList -> calendarBinaryIndex ->
    // calendarBinary -> expressionTableOffsetList -> preGuardPage -> expressionTableBinary. The
    // roundtrip memcmp below cannot catch an order drift: the calendar vectors are pointerless,
    // so reloc is byte-lossless even when walk and layout disagree - hence this pin.
    auto segBegin = [](const auto& seg) { return reinterpret_cast<uintdevptr_t>(seg.Data()); };
    EXPECT_EQ(segBegin(devProg->symbolTable), reinterpret_cast<uintdevptr_t>(devProg->data));
    EXPECT_EQ(devProg->symbolTable.End(), segBegin(devProg->symbolTableNameList));
    EXPECT_EQ(devProg->symbolTableNameList.End(), segBegin(devProg->calendarBinaryIndex));
    EXPECT_EQ(devProg->calendarBinaryIndex.End(), segBegin(devProg->calendarBinary));
    EXPECT_EQ(devProg->calendarBinary.End(), segBegin(devProg->expressionTableOffsetList));
    EXPECT_EQ(devProg->expressionTableOffsetList.End(), segBegin(devProg->preGuardPage));
    EXPECT_EQ(devProg->preGuardPage.End(), segBegin(devProg->expressionTableBinary));
    ASSERT_EQ(devProg->calendarBinaryIndex.size(), 1u);
    const auto& entry = devProg->calendarBinaryIndex[0];
    EXPECT_EQ(entry.seqNo, 0u);
    EXPECT_EQ(entry.blobOffset, 40u); // file header (16) + one index entry (24)
    EXPECT_EQ(entry.blobBytes,
              sizeof(CalendarBinaryBlobHeader) + 44u); // rows 16 (2x4+1x4, 8-padded) + ranges 24 + pool 4
    // The program holds the file byte-exactly (plus the 8-byte alignment padding).
    EXPECT_EQ(0, memcmp(devProg->calendarBinary.Data(), fileBytes.data(), fileBytes.size()));
    devProg->RelocProgram(progAddr, 0);
    // The 0 -> addr -> 0 roundtrip must be lossless: every reloc'd pointer returns to its offset.
    EXPECT_EQ(0, memcmp(funcDynDev->devProgBinary.data(), blobBase0.data(), blobBase0.size()));
    (void)remove(path.c_str());
}

TEST_F(CalendarGated, ReEncodeDevProg_ReencodesWithCalendar)
{
    SetCalendarOption(WriteBinaryCalendarFile({ut::CalBlobSpec{0, {{0, {ut::CalTaskSpec{0, {}}}}}}}));
    Function* func = EncodeWithBuild("cal_reencode",
                                     [](const Tensor& a, const Tensor& b, Tensor& o) { o = Add(a, b); });
    ASSERT_NE(func, nullptr);
    auto funcDynDev = func->GetDyndevAttribute();
    ASSERT_NE(funcDynDev, nullptr);
    auto* devProg = reinterpret_cast<DevAscendProgram*>(funcDynDev->devProgBinary.data());
    ASSERT_NE(devProg, nullptr);
    EXPECT_NO_THROW(ReEncodeDevProg(func));
    funcDynDev = func->GetDyndevAttribute();
    ASSERT_NE(funcDynDev, nullptr);
    auto* reencoded = reinterpret_cast<DevAscendProgram*>(funcDynDev->devProgBinary.data());
    ASSERT_NE(reencoded, nullptr);
    EXPECT_TRUE(reencoded->HasCalendarSchedule());
}

namespace {
// Emulation inspector: in verify mode checks the filled calendar of each devtask.
// Expected positions are keyed by (seqNo << 32) | taskId: task ids repeat across devtasks.
struct CalendarEmuCapture {
    bool verify{false};
    int taskCount{0};
    uint32_t seqIdx{0};
    std::map<uint64_t, uint32_t> expectedPos; // (seqNo << 32) | taskId -> (core << 16) | incore
    uint32_t matched{0};

    static void Entry(void* self_, DeviceExecuteContext*, DynDeviceTask* task)
    {
        auto* self = reinterpret_cast<CalendarEmuCapture*>(self_);
        self->taskCount++;
        if (!self->verify) {
            return;
        }
        const uint32_t seq = self->seqIdx++;
        CalendarData* cal = task->devTask.calendar;
        if (cal == nullptr) {
            return;
        }
        for (const auto& expected : self->expectedPos) {
            if (static_cast<uint32_t>(expected.first >> 32) != seq) {
                continue;
            }
            const uint32_t taskId = static_cast<uint32_t>(expected.first);
            const uint32_t core = expected.second >> 16;
            const uint32_t incore = expected.second & 0xFFFFu;
            const uint32_t count = cal->coreTasksNum[core];
            if (incore < count && cal->coreCalendars[core][incore].stitchedId == taskId) {
                self->matched++;
            }
        }
    }
};

using TaskPosMap = std::map<uint64_t, uint32_t>;

// Blob spec of an assignment (task -> (core << 16 | incore), seqNo 0); with chainPreds every
// task i waits on task i-1's position (the raw dep edges of a chain-built graph, no subsumption).
ut::CalBlobSpec ChainSpecOf(const TaskPosMap& assignment, bool chainPreds)
{
    ut::CalBlobSpec spec;
    spec.seqNo = 0;
    std::map<uint32_t, uint32_t> posOf; // taskId -> (core << 16 | incore)
    for (const auto& kv : assignment) {
        posOf[static_cast<uint32_t>(kv.first)] = kv.second;
    }
    std::map<uint32_t, std::vector<ut::CalTaskSpec>> byCore;
    for (const auto& [task, pos] : posOf) {
        ut::CalTaskSpec taskSpec{task, {}};
        if (chainPreds && task > 0) {
            const auto it = posOf.find(task - 1);
            if (it != posOf.end()) {
                taskSpec.preds.push_back(ut::CalPredPos{it->second >> 16, it->second & 0xFFFFu});
            }
        }
        byCore[pos >> 16].push_back(taskSpec);
    }
    for (const auto& [core, tasks] : byCore) {
        spec.cores.push_back(ut::CalCoreSpec{core, tasks});
    }
    return spec;
}

TaskPosMap AssignRoundRobin(uint32_t opNum)
{
    TaskPosMap expected;
    uint32_t perCore[2] = {0, 0};
    for (uint32_t opIdx = 0; opIdx < opNum; opIdx++) {
        const uint32_t core = opIdx % 2;
        expected[opIdx] = (core << 16) | perCore[core]++;
    }
    return expected;
}

TaskPosMap AssignOneCoreReversed(uint32_t opNum)
{
    TaskPosMap expected;
    for (uint32_t opIdx = 0; opIdx < opNum; opIdx++) {
        expected[opIdx] = opNum - 1 - opIdx;
    }
    return expected;
}

// Graph shape of a stitch-1 single-loop devtask: one function per devtask, task ids 0..opNum-1.
struct LoopGraphShape {
    uint32_t opNum{0};
    bool hasEdge{false};
};

template <typename TBuild>
LoopGraphShape CaptureLoopGraph(const char* name, TBuild build)
{
    config::SetRuntimeOption<int64_t>(STITCH_FUNCTION_MAX_NUM, 1); // one stitched function per devtask
    config::SetRuntimeOption<std::string>("calendar_schedule", "");
    Function* func = EncodeWithBuild(name, build);
    auto funcDynDev = func->GetDyndevAttribute();
    auto* devProg = reinterpret_cast<DevAscendProgram*>(funcDynDev->devProgBinary.data());
    const uint64_t progAddr = reinterpret_cast<uint64_t>(devProg);
    devProg->RelocProgram(0, progAddr);
    LoopGraphShape shape;
    for (size_t funcIdx = 0; funcIdx < devProg->GetFunctionSize(); ++funcIdx) {
        DevAscendFunction* devFunc = devProg->GetFunction(static_cast<int>(funcIdx));
        for (size_t opIdx = 0; opIdx < devFunc->GetOperationSize(); ++opIdx) {
            size_t succSize = 0;
            (void)devFunc->GetOperationDepGraphSuccAddr(static_cast<int>(opIdx), succSize);
            shape.hasEdge = shape.hasEdge || succSize > 0;
            shape.opNum++;
        }
    }
    devProg->RelocProgram(progAddr, 0);
    return shape;
}

int EmulateOnce(CalendarEmuCapture& cap)
{
    DeviceLauncherConfig config;
    config.blockdim = 8;
    PyptoKernelCtrlServerRegisterTaskInspector(CalendarEmuCapture::Entry, &cap);
    const int rc = EmulationLauncher::EmulationRunOnce(Program::GetInstance().GetLastFunction(), nullptr, config);
    PyptoKernelCtrlServerRegisterTaskInspector(nullptr, nullptr);
    return rc;
}

template <typename TBuild>
int EmulateWithCalendar(const char* name, const TaskPosMap& assignment, TBuild build, CalendarEmuCapture& cap,
                        bool chainPreds = false)
{
    SetCalendarOption(WriteBinaryCalendarFile({ChainSpecOf(assignment, chainPreds)}));
    Function* func = EncodeWithBuild(name, build);
    (void)func;
    return EmulateOnce(cap);
}

// Emulates and returns the exception message (empty when no exception). The emulated leaf
// execution lacks stub callees in the UT environment, so post-build failures are expected;
// the calendar correctness checks live in the devtask build and are asserted via the message.
template <typename TBuild>
std::string EmulateCalendarOrFail(const char* name, const std::vector<ut::CalBlobSpec>& specs, TBuild build,
                                  CalendarEmuCapture& cap)
{
    struct DebugAll {
        DebugAll() { config::SetDebugOption(CFG_RUNTIME_DBEUG_MODE, CFG_DEBUG_ALL); }
        ~DebugAll() { config::SetDebugOption(CFG_RUNTIME_DBEUG_MODE, CFG_DEBUG_NONE); }
    } debugAll; // the runtime check is debug-gated: enable it for the emulated launch
    try {
        SetCalendarOption(WriteBinaryCalendarFile(specs));
        (void)EncodeWithBuild(name, build);
        (void)EmulateOnce(cap);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}
} // namespace

// The emulated devtask build stops at the topo/callee dump with FeError::NOT_EXIST when the
// environment lacks the stub callees; that is an environment limitation, not a calendar defect.
inline bool IsStubCalleeLimitation(const std::string& msg)
{
    return msg.find("Cannot find function by calleeHash") != std::string::npos;
}

TEST_F(CalendarGated, Emulation_FillAndReplayValidSchedule)
{
    // NOTE: the emulated devtask build in the UT environment stops at the topo/callee dump with
    // FeError::NOT_EXIST before the per-task inspector fires (missing stub callees), so this case
    // cannot yet assert the filled CalendarData contents. It still guards the encode+launch entry
    // with a calendar attached: the calendar correctness asserts (task-set bijection, cycle check)
    // must NOT fire for a valid schedule. The error-path asserts are covered by the dedicated
    // FillCalendarSchedule unit tests once the emulated build reaches them.
    const auto shape = CaptureLoopGraph("cal_emu_capture",
                                        [](const Tensor& a, const Tensor& b, Tensor& o) { o = Add(a, b); });
    ASSERT_GE(shape.opNum, 1u);
    const auto assignment = AssignRoundRobin(shape.opNum);
    CalendarEmuCapture verify;
    verify.verify = true;
    verify.expectedPos = assignment;
    const std::string msg = EmulateCalendarOrFail(
        "cal_emu_capture", {ChainSpecOf(assignment, false)},
        [](const Tensor& a, const Tensor& b, Tensor& o) { o = Add(a, b); }, verify);
    if (IsStubCalleeLimitation(msg)) {
        GTEST_SKIP() << "emulated build stops before the devtask build in this environment (stub callees missing)";
    }
    EXPECT_EQ(msg.find("calendar.mismatch"), std::string::npos);
    EXPECT_EQ(msg.find("calendar.loop"), std::string::npos);
    EXPECT_EQ(msg.find("calendar.wait"), std::string::npos);
    EXPECT_EQ(msg.find("calendar.fingerprint"), std::string::npos);
    EXPECT_EQ(msg.find("without a calendar_schedule"), std::string::npos);
    if (verify.taskCount > 0) {
        EXPECT_EQ(assignment.size(), verify.matched);
    }
}

// Adaptive probe: in an environment where the emulated build reaches the devtask build, the
// dangling-wait check must reject a consumer still waiting on a dropped task's position (the
// stale-binary failure mode that would deadlock the aicores); in an environment without stub
// callees the case skips with the reason below.
TEST_F(CalendarGated, Emulation_DanglingWaitIsCaught)
{
    const auto shape = CaptureLoopGraph("cal_emu_mismatch",
                                        [](const Tensor& a, const Tensor& b, Tensor& o) { o = Add(a, b); });
    ASSERT_GE(shape.opNum, 2u);
    // task 1's row is dropped but task 2 still waits on its position (1, 0): dangling wait.
    ut::CalBlobSpec dangling;
    dangling.seqNo = 0;
    // The fingerprint must describe the real program (all its tasks), not the rows: only the
    // dangling wait is under test here, not the row-set change.
    for (uint32_t taskId = 0; taskId < shape.opNum; taskId++) {
        dangling.programTasks.push_back(taskId);
    }
    dangling.cores = {{0, {ut::CalTaskSpec{0, {}}, ut::CalTaskSpec{2, {{1, 0}}}}}, {1, {}}};
    const std::vector<ut::CalBlobSpec> specs = {dangling};
    CalendarEmuCapture cap;
    const std::string msg = EmulateCalendarOrFail(
        "cal_emu_mismatch", specs, [](const Tensor& a, const Tensor& b, Tensor& o) { o = Add(a, b); }, cap);
    if (IsStubCalleeLimitation(msg)) {
        GTEST_SKIP() << "emulated build stops before the devtask build in this environment (stub callees missing)";
    }
    EXPECT_NE(std::string::npos, msg.find("calendar.wait")) << "actual: " << msg;
}

// Same probe for the deadlock check: reversed same-core rows plus the chain waits close a
// dependency cycle (a task waiting on a row slot scheduled after it) - the check must fire.
TEST_F(CalendarGated, Emulation_SameCoreReverseOrderCycleIsCaught)
{
    const auto shape = CaptureLoopGraph("cal_emu_cycle", [](const Tensor& a, const Tensor& b, Tensor& o) {
        auto t = Add(a, b);
        o = Add(t, b);
    });
    ASSERT_GE(shape.opNum, 1u);
    if (!shape.hasEdge) {
        GTEST_SKIP() << "graph has no chained edge to close a cycle";
    }
    const auto assignment = AssignOneCoreReversed(shape.opNum);
    CalendarEmuCapture cap;
    const std::string msg = EmulateCalendarOrFail(
        "cal_emu_cycle", {ChainSpecOf(assignment, true)},
        [](const Tensor& a, const Tensor& b, Tensor& o) {
            auto t = Add(a, b);
            o = Add(t, b);
        },
        cap);
    if (IsStubCalleeLimitation(msg)) {
        GTEST_SKIP() << "emulated build stops before the devtask build in this environment (stub callees missing)";
    }
    EXPECT_NE(std::string::npos, msg.find("calendar.loop")) << "actual: " << msg;
}

TEST(ConfigRunFolderTest, RunLogFolderTracksDumpCalendarMode)
{
    config::Reset();
    config::SetRuntimeOption<bool>(CALENDAR_DUMP, false);
    EXPECT_EQ(config::RunLogFolder(), config::LogTopFolder());
    config::SetRuntimeOption<bool>(CALENDAR_DUMP, true);
    EXPECT_NE(config::RunLogFolder(), config::LogTopFolder());
    config::RotateRunLogFolder();
    EXPECT_NE(config::RunLogFolder(), config::LogTopFolder());
}
