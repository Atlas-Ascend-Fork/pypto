/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <tuple>
#include <unordered_map>
#include <unistd.h>
#include <vector>

#include "core/logging.h"
#include "pypto_pro/backend/common/cann_runtime.h"

using pypto::backend::KernelParamKind;
static constexpr int32_t MAX_KERNEL_BUF_LEN = 1024;
static constexpr int32_t MAX_TENSOR_NUM = 128;
static constexpr int32_t MAX_SCHEMA_DIMS = 8;
static constexpr uint32_t MAX_RUNTIME_ARGS_SIZE = 1024U * 1024U;

struct ExceptionLaunchInfo {
    std::string kernelName;
    void* argAddr = nullptr;
    uint32_t argsize = 0U;
};

// ACL exposes exception arguments through accessors, so this library does not
// need to depend on the adapter's private RtExceptionInfo layout.
struct AclExceptionApi {
    using GetArgs = int32_t (*)(const void*, void**, uint32_t*);
    using GetFuncHandle = int32_t (*)(const void*, void**);
    using GetFunctionName = int32_t (*)(void*, uint32_t, char*);
    using Memcpy = int32_t (*)(void*, size_t, const void*, size_t, int32_t);
    using GetDeviceIdFromException = uint32_t (*)(const void*);
    using GetStreamIdFromException = uint32_t (*)(const void*);
    using GetStreamId = int32_t (*)(void*, int32_t*);

    GetArgs getArgs = nullptr;
    GetFuncHandle getFuncHandle = nullptr;
    GetFunctionName getFunctionName = nullptr;
    Memcpy memcpy = nullptr;
    GetDeviceIdFromException getDeviceId = nullptr;
    GetStreamIdFromException getStreamIdFromException = nullptr;
    GetStreamId getStreamId = nullptr;
};

static const AclExceptionApi& GetAclExceptionApi()
{
    static const AclExceptionApi api = []() {
        AclExceptionApi result;
        void* handle = dlopen("libacl_rt.so", RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) {
            return result;
        }
        result.getArgs = reinterpret_cast<AclExceptionApi::GetArgs>(dlsym(handle, "aclrtGetArgsFromExceptionInfo"));
        result.getFuncHandle = reinterpret_cast<AclExceptionApi::GetFuncHandle>(
            dlsym(handle, "aclrtGetFuncHandleFromExceptionInfo"));
        result.getFunctionName = reinterpret_cast<AclExceptionApi::GetFunctionName>(
            dlsym(handle, "aclrtGetFunctionName"));
        result.memcpy = reinterpret_cast<AclExceptionApi::Memcpy>(dlsym(RTLD_DEFAULT, "aclrtMemcpy"));
        if (result.memcpy == nullptr) {
            result.memcpy = reinterpret_cast<AclExceptionApi::Memcpy>(dlsym(handle, "aclrtMemcpy"));
        }
        result.getDeviceId = reinterpret_cast<AclExceptionApi::GetDeviceIdFromException>(
            dlsym(handle, "aclrtGetDeviceIdFromExceptionInfo"));
        result.getStreamIdFromException = reinterpret_cast<AclExceptionApi::GetStreamIdFromException>(
            dlsym(handle, "aclrtGetStreamIdFromExceptionInfo"));
        result.getStreamId = reinterpret_cast<AclExceptionApi::GetStreamId>(dlsym(handle, "aclrtStreamGetId"));
        return result;
    }();
    return api;
}

static bool GetKernelExceptionArgs(const void* exceptionInfo, ExceptionLaunchInfo& info)
{
    const auto& api = GetAclExceptionApi();
    if (exceptionInfo == nullptr || api.getArgs == nullptr || api.getFuncHandle == nullptr ||
        api.getFunctionName == nullptr) {
        return false;
    }
    void* funcHandle = nullptr;
    char kernelName[MAX_KERNEL_BUF_LEN] = {};
    if (api.getArgs(exceptionInfo, &info.argAddr, &info.argsize) != 0 ||
        api.getFuncHandle(exceptionInfo, &funcHandle) != 0 || funcHandle == nullptr ||
        api.getFunctionName(funcHandle, MAX_KERNEL_BUF_LEN - 1U, kernelName) != 0 || kernelName[0] == '\0') {
        return false;
    }
    info.kernelName = kernelName;
    return true;
}

enum class AdxTensorType : int32_t { INPUT, OUTPUT, WORKSPACE };
enum class AdxAddressType : int32_t { TRADITIONAL, NOTILING, RAW };
enum class AdxExceptionDumpMode : uint32_t {
    ADX_DUMP_MODE_NONE = 0,
    ADX_DUMP_MODE_OVERWRITE = 1,
    ADX_DUMP_MODE_ADDITIONAL = 2,
};

struct AdxTensorInfo {
    AdxTensorType type;
    size_t tensorSize;
    int32_t format;
    int32_t dataType;
    int64_t* tensorAddr;
    AdxAddressType addrType;
    int32_t placement;
    uint32_t argsOffSet;
    std::vector<int64_t> shape;
    std::vector<int64_t> originShape;
};

struct AdxExceptionDumpInfo {
    uint32_t coreId;
    int32_t coreType;
    uint32_t argssize;
    void* argAddr;
    void* bin;
    char kernelName[MAX_KERNEL_BUF_LEN];
    char kernelDisplayName[MAX_KERNEL_BUF_LEN];
    uint32_t extraTensorNum;
    AdxTensorInfo tensorInfo[MAX_TENSOR_NUM];
};

struct DumpParamSchema {
    std::string name;
    std::string dtypeName;
    KernelParamKind kind;
    AdxTensorType tensorType;
    int32_t dataType;
    int32_t elementBits;
    uint32_t argSlot;
    std::vector<int64_t> shape;
    std::vector<int32_t> dynamicSlots;
};

// Per-launch values. They live outside DumpKernelSchema because a kernel name is
// shared by every stream and device that launches it; keeping them in the shared
// schema made a concurrent launch overwrite the block dim recorded for a fault.
struct DumpLaunchState {
    uint32_t blockDim = 0U;
    std::vector<size_t> ptrSizes;
};

struct DumpKernelSchema {
    std::vector<DumpParamSchema> params;
    std::string debugCmd;
    // Devices whose dump directory already received the one-time debug rebuild.
    // A vector is enough: it holds at most one entry per NPU on the host, and it is
    // only ever searched, never iterated or ordered.
    std::vector<uint32_t> debugCmdExecutedDevices;
};

using AdumpExceptionDumpCallback = int32_t (*)(void*, AdxExceptionDumpInfo*, uint32_t, uint32_t*,
                                               AdxExceptionDumpMode*);
using AdumpRegExceptionDumpCallBack = int32_t (*)(AdumpExceptionDumpCallback);

static bool g_registered = false;
static void* g_adumpHandle = nullptr;
static AdumpRegExceptionDumpCallBack g_regFunc = nullptr;
static std::unordered_map<std::string, DumpKernelSchema> g_dumpSchemas;
// Keyed by (kernel name, device id, stream id): stream ids are per-device.
static std::map<std::tuple<std::string, uint32_t, int32_t>, DumpLaunchState> g_launchStates;
static std::mutex g_dumpSchemasMutex;
// aclFormat::ACL_FORMAT_ND. Tensor arguments are contiguous ND storage and
// pointer/tiling payloads are raw byte buffers, so ND is the only honest label;
// the dump header previously printed NCHW because 0 was hard-coded.
constexpr int32_t ADX_FORMAT_ND = 2;
// Replaced with the faulting device's dump directory right before the debug
// command runs; the directory is only known once an exception reports it.
constexpr const char* DUMP_DIR_PLACEHOLDER = "__PYPTO_DUMP_DIR__";

static std::string GetSchemaKernelName(const std::string& runtimeName)
{
    // JIT registers the IR function name, while Runtime reports the Itanium-mangled
    // global kernel symbol (and may append a mixed-core suffix).
    if (runtimeName.compare(0, 2, "_Z") != 0) {
        return runtimeName;
    }
    size_t pos = 2;
    size_t nameLength = 0;
    while (pos < runtimeName.size() && runtimeName[pos] >= '0' && runtimeName[pos] <= '9') {
        const size_t digit = static_cast<size_t>(runtimeName[pos] - '0');
        if (nameLength > (std::numeric_limits<size_t>::max() - digit) / 10) {
            return runtimeName;
        }
        nameLength = nameLength * 10 + digit;
        ++pos;
    }
    return nameLength > 0 && nameLength <= runtimeName.size() - pos ? runtimeName.substr(pos, nameLength) : runtimeName;
}

static AdumpRegExceptionDumpCallBack LoadAdumpRegFunc()
{
    if (g_regFunc != nullptr) {
        return g_regFunc;
    }
    const char* cannPath = std::getenv("ASCEND_CANN_PACKAGE_PATH");
    if (cannPath == nullptr) {
        cannPath = std::getenv("ASCEND_HOME_PATH");
    }
    if (cannPath != nullptr) {
        std::string soPath = std::string(cannPath) + "/lib64/libascend_dump.so";
        g_adumpHandle = dlopen(soPath.c_str(), RTLD_NOW | RTLD_GLOBAL);
    }
    if (g_adumpHandle == nullptr) {
        g_adumpHandle = dlopen("libascend_dump.so", RTLD_NOW | RTLD_GLOBAL);
    }
    if (g_adumpHandle == nullptr) {
        return nullptr;
    }
    g_regFunc = reinterpret_cast<AdumpRegExceptionDumpCallBack>(
        dlsym(g_adumpHandle,
              "_ZN3Adx29AdumpRegExceptionDumpCallbackEPFjPvPNS_17ExceptionDumpInfoEjPjPNS_17ExceptionDumpModeEE"));
    return g_regFunc;
}

static std::string DumpDirForDevice(uint32_t deviceId)
{
    // ASCEND_WORK_PATH may be unset; fall back to the process cwd so the launch
    // meta lands next to CANN's own dump data files (which use the same default).
    char cwdBuf[4096] = {0};
    const char* workPath = std::getenv("ASCEND_WORK_PATH");
    if (workPath == nullptr || workPath[0] == '\0') {
        if (getcwd(cwdBuf, sizeof(cwdBuf)) == nullptr) {
            return "";
        }
        workPath = cwdBuf;
    }
    return std::string(workPath) + "/extra-info/data-dump/" + std::to_string(deviceId);
}

// Creates one directory, treating "already exists" as success only when it really is a directory.
static bool MakeOneDir(const std::string& dir)
{
    if (::mkdir(dir.c_str(), 0755) == 0) {
        return true;
    }
    if (errno != EEXIST) {
        return false;
    }
    struct stat st = {};
    return ::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

// Creates every missing directory of `path` (like mkdir -p). Returns false only when a
// component exists but is not a directory or cannot be created. POSIX is used instead of
// std::filesystem because the CI toolchain is GCC 7, whose libstdc++ lacks <filesystem>.
static bool MakeDirectories(const std::string& path)
{
    if (path.empty()) {
        return false;
    }
    // The loop below creates every parent; the final call creates `path` itself.
    for (size_t pos = 1U; pos < path.size(); ++pos) {
        if (path[pos] != '/') {
            continue;
        }
        if (!MakeOneDir(path.substr(0, pos))) {
            return false;
        }
    }
    return MakeOneDir(path);
}

static void WriteLaunchMetaFile(const char* kernelName, uint32_t deviceId, const char* launchMeta)
{
    if (kernelName == nullptr || kernelName[0] == '\0' || launchMeta == nullptr || launchMeta[0] == '\0') {
        return;
    }
    // The device id comes from the exception itself, so the sidecar lands in the
    // same data-dump/<id>/ directory CANN writes the tensor payload to. Reading
    // TILE_FWK_DEVICE_ID here split one fault across two directories whenever
    // that variable did not match the launching device.
    const std::string dumpDir = DumpDirForDevice(deviceId);
    if (dumpDir.empty()) {
        IR_LOGW() << "ProExceptionDumpCallback: getcwd failed, launch meta skipped";
        return;
    }
    // The directory may not exist yet: the debug compile command creates it, but
    // runs after this write. Create it here so the sidecar is never lost.
    if (!MakeDirectories(dumpDir)) {
        IR_LOGW() << "ProExceptionDumpCallback: cannot create dump directory " << dumpDir << ": "
                  << std::strerror(errno);
        return;
    }
    const std::string metaPath = dumpDir + "/" + kernelName + "_launch_args.json";
    FILE* file = std::fopen(metaPath.c_str(), "w");
    if (file == nullptr) {
        IR_LOGW() << "ProExceptionDumpCallback: write launch meta failed: " << metaPath;
        return;
    }
    std::fwrite(launchMeta, 1, std::strlen(launchMeta), file);
    std::fclose(file);
}

static std::string ReplaceAll(std::string text, const std::string& from, const std::string& to)
{
    size_t pos = 0U;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.length(), to);
        pos += to.length();
    }
    return text;
}

static bool ResolveSchemaTensor(const DumpParamSchema& param, const uint64_t* args, uint32_t argSlots,
                                const DumpLaunchState& state, size_t ptrOrdinal, AdxTensorInfo& info)
{
    if (param.kind == KernelParamKind::WINDOW) {
        return false; // The descriptor size and contents are owned by distributed runtime.
    }
    if (param.argSlot >= argSlots || param.shape.size() != param.dynamicSlots.size()) {
        return false;
    }
    const uint64_t address = args[param.argSlot];
    if (address == 0U) {
        return false;
    }

    std::vector<int64_t> shape;
    // Pointer-like payloads have no shape to recompute from, so their size is the
    // allocation recorded for this specific launch, not a value shared across streams.
    uint64_t tensorBytes = ptrOrdinal < state.ptrSizes.size() ? static_cast<uint64_t>(state.ptrSizes[ptrOrdinal]) : 0U;
    if (param.kind == KernelParamKind::TENSOR) {
        uint64_t numel = 1U;
        shape.reserve(param.shape.size());
        for (size_t i = 0; i < param.shape.size(); ++i) {
            int64_t extent = param.shape[i];
            const int32_t dynamicSlot = param.dynamicSlots[i];
            if (dynamicSlot >= 0) {
                if (static_cast<uint32_t>(dynamicSlot) >= argSlots) {
                    return false;
                }
                extent = static_cast<int64_t>(args[dynamicSlot]);
            }
            if (extent <= 0 || numel > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(extent)) {
                return false;
            }
            numel *= static_cast<uint64_t>(extent);
            shape.push_back(extent);
        }

        const uint64_t elementBits = static_cast<uint64_t>(param.elementBits);
        if (elementBits == 0U || numel > (std::numeric_limits<uint64_t>::max() - 7U) / elementBits) {
            return false;
        }
        tensorBytes = (numel * elementBits + 7U) / 8U;
    } else if (tensorBytes == 0U) {
        return false;
    }
    const size_t tensorSize = static_cast<size_t>(tensorBytes);
    if (static_cast<uint64_t>(tensorSize) != tensorBytes) {
        return false;
    }

    info.type = param.tensorType;
    info.tensorSize = tensorSize;
    info.format = ADX_FORMAT_ND;
    info.dataType = param.dataType;
    info.tensorAddr = reinterpret_cast<int64_t*>(static_cast<uintptr_t>(address));
    info.addrType = AdxAddressType::TRADITIONAL;
    info.placement = 0;
    info.argsOffSet = 0U;
    info.shape = shape;
    info.originShape = std::move(shape);
    return true;
}

static void AppendScalarJson(std::ostringstream& stream, int32_t dataType, uint64_t value)
{
    switch (dataType) {
        case 0: { // ACL_FLOAT
            uint32_t bits = static_cast<uint32_t>(value);
            float scalar = 0.0F;
            std::memcpy(&scalar, &bits, sizeof(scalar));
            if (std::isnan(scalar)) {
                stream << "NaN";
            } else if (std::isinf(scalar)) {
                stream << (scalar < 0.0F ? "-Infinity" : "Infinity");
            } else {
                // Keep -0.0 as a floating-point JSON value; Python parses -0 as integer zero.
                stream << std::showpoint << std::setprecision(std::numeric_limits<float>::max_digits10) << scalar
                       << std::noshowpoint;
            }
            break;
        }
        case 2: // ACL_INT8
        case 3: // ACL_INT32
        case 6: // ACL_INT16
        case 9: // ACL_INT64
            stream << static_cast<int64_t>(value);
            break;
        case 12: // ACL_BOOL
            stream << (value == 0U ? "false" : "true");
            break;
        default:
            stream << value;
            break;
    }
}

static const char* DirectionName(AdxTensorType type)
{
    switch (type) {
        case AdxTensorType::OUTPUT:
            return "output";
        case AdxTensorType::WORKSPACE:
            return "workspace";
        default:
            return "input";
    }
}

static std::string BuildSchemaLaunchMeta(const char* kernelName, const DumpKernelSchema& schema, const uint64_t* args,
                                         uint32_t argSlots, const DumpLaunchState& state)
{
    std::ostringstream stream;
    stream << "{\"kernel_name\":\"" << kernelName << "\",\"block_dim\":" << state.blockDim << ",\"abi\":[";
    bool first = true;
    size_t ptrOrdinal = 0U;
    for (const auto& param : schema.params) {
        if (param.argSlot >= argSlots) {
            return "";
        }
        if (!first) {
            stream << ',';
        }
        first = false;
        if (param.kind == KernelParamKind::WINDOW) {
            stream << "{\"name\":\"" << param.name << "\",\"kind\":\"window\",\"addr\":" << args[param.argSlot] << '}';
        } else if (param.kind != KernelParamKind::SCALAR) {
            if (param.kind == KernelParamKind::PTR || param.kind == KernelParamKind::TILING) {
                ptrOrdinal++;
            }
            AdxTensorInfo info;
            if (!ResolveSchemaTensor(param, args, argSlots, state, ptrOrdinal == 0U ? 0U : ptrOrdinal - 1U, info)) {
                stream << "{\"name\":\"" << param.name << "\",\"kind\":\"ptr\",\"dtype\":\"" << param.dtypeName
                       << "\",\"addr\":0,\"size\":0,\"shape\":[],\"is_null\":"
                       << (args[param.argSlot] == 0U ? "true" : "false") << ",\"direction\":\""
                       << DirectionName(param.tensorType) << "\"}";
                continue;
            }
            stream << "{\"name\":\"" << param.name << "\",\"kind\":\"ptr\",\"dtype\":\"" << param.dtypeName
                   << "\",\"addr\":" << reinterpret_cast<uintptr_t>(info.tensorAddr) << ",\"size\":" << info.tensorSize
                   << ",\"shape\":[";
            for (size_t i = 0; i < info.shape.size(); ++i) {
                if (i != 0U) {
                    stream << ',';
                }
                stream << info.shape[i];
            }
            // Launch-argument slot feeding each dynamic dimension (-1 = static), so an
            // offline replay can rebuild __pypto_dyn_* without parsing call_kernel.cpp.
            stream << "],\"dynamic_slots\":[";
            for (size_t i = 0; i < param.dynamicSlots.size(); ++i) {
                if (i != 0U) {
                    stream << ',';
                }
                stream << param.dynamicSlots[i];
            }
            stream << "],\"direction\":\"" << DirectionName(param.tensorType) << "\"}";
        } else {
            stream << "{\"name\":\"" << param.name << "\",\"kind\":\"scalar\",\"value\":";
            AppendScalarJson(stream, param.dataType, args[param.argSlot]);
            stream << '}';
        }
    }
    stream << "]}";
    return stream.str();
}

static bool ValidateRuntimeArgs(const ExceptionLaunchInfo& runtimeArgs)
{
    const char* runtimeKernelName = runtimeArgs.kernelName.c_str();
    if (runtimeKernelName[0] == '\0') {
        IR_LOGW() << "ProExceptionDumpCallback: runtime kernel name unavailable; dump skipped";
        return false;
    }
    const std::string kernelName = GetSchemaKernelName(runtimeKernelName);
    const char* invalidArgsReason = nullptr;
    if (runtimeArgs.argAddr == nullptr) {
        invalidArgsReason = "null launch argument address";
    } else if (runtimeArgs.argsize == 0U) {
        invalidArgsReason = "empty launch argument buffer";
    } else if (runtimeArgs.argsize > MAX_RUNTIME_ARGS_SIZE) {
        invalidArgsReason = "launch argument buffer exceeds size limit";
    } else if (runtimeArgs.argsize % sizeof(uint64_t) != 0U) {
        invalidArgsReason = "launch argument size is not 8-byte aligned";
    }
    if (invalidArgsReason != nullptr) {
        IR_LOGW() << "ProExceptionDumpCallback: dump skipped for runtime kernel '" << runtimeKernelName
                  << "' (schema name '" << kernelName << "'): " << invalidArgsReason
                  << " (argsize=" << runtimeArgs.argsize << ")";
        return false;
    }
    return true;
}

static void RunDebugCommand(const DumpKernelSchema& schema, uint32_t deviceId, bool run)
{
    if (!run || schema.debugCmd.empty()) {
        return;
    }
    // The command was built at registration, before the faulting device was known;
    // bind its output directory to this device's dump directory now. The Python
    // builder leaves the placeholder unquoted (underscores are shell-safe), and the
    // replacement is single-quoted so spaces and quotes in the path survive.
    const std::string dumpDir = DumpDirForDevice(deviceId);
    const std::string quotedDir = "'" + ReplaceAll(dumpDir, "'", "'\\''") + "'";
    const std::string cmd = ReplaceAll(schema.debugCmd, DUMP_DIR_PLACEHOLDER, quotedDir);
    int ret = std::system(cmd.c_str());
    if (ret != 0) {
        IR_LOGW() << "ProExceptionDumpCallback: debug compile command failed (ret=" << ret << ")";
    }
}

static int32_t ProExceptionDumpCallbackImpl(const ExceptionLaunchInfo& runtimeArgs, const uint64_t* runtimeArgSlots,
                                            uint32_t runtimeArgSlotCount, uint32_t deviceId, int32_t streamId,
                                            AdxExceptionDumpInfo* exceptionDumpInfo, uint32_t* exceptionDumpRealSize,
                                            AdxExceptionDumpMode* mode)
{
    *mode = AdxExceptionDumpMode::ADX_DUMP_MODE_NONE;
    *exceptionDumpRealSize = 0U;
    const char* runtimeKernelName = runtimeArgs.kernelName.c_str();
    const std::string kernelName = GetSchemaKernelName(runtimeKernelName);

    DumpKernelSchema schema;
    DumpLaunchState state;
    bool runDebugCmd = false;
    bool skipLaunchMeta = false;
    {
        std::lock_guard<std::mutex> lock(g_dumpSchemasMutex);
        auto it = g_dumpSchemas.find(kernelName);
        if (it == g_dumpSchemas.end()) {
            IR_LOGW() << "ProExceptionDumpCallback: no registered schema for runtime kernel '" << runtimeKernelName
                      << "' (normalized name '" << kernelName << "'); PyPTO dump skipped";
            return 0;
        }
        // Decide the one-time debug rebuild per device before the launch-state
        // lookup: the rebuild does not depend on that state and must also run when
        // the state is missing. Mark it on the stored schema, not on the copy taken
        // below, so later faults on this device do not rebuild again.
        auto& executed = it->second.debugCmdExecutedDevices;
        if (!it->second.debugCmd.empty() && std::find(executed.begin(), executed.end(), deviceId) == executed.end()) {
            executed.push_back(deviceId);
            runDebugCmd = true;
        }
        schema = it->second;
        // Launch values are keyed by the faulting (device, stream), so a launch
        // on another stream of the same kernel cannot overwrite what this fault
        // actually ran with.
        auto stateIt = g_launchStates.find(std::make_tuple(kernelName, deviceId, streamId));
        if (stateIt == g_launchStates.end()) {
            // Without the launch state the sidecar would have to guess block_dim and
            // pointer sizes, so skip it. The debug artifacts do not depend on the state
            // and are what Error-PC symbolisation needs, so still produce them.
            IR_LOGW() << "ProExceptionDumpCallback: no launch state for kernel '" << kernelName << "' on device "
                      << deviceId << " stream " << streamId << "; launch meta skipped, debug artifacts kept";
            *exceptionDumpRealSize = 0U;
            // Fall through past the lock: the debug rebuild shells out to the compiler
            // and must not hold the schema mutex while other threads launch kernels.
            skipLaunchMeta = true;
        } else {
            state = stateIt->second;
        }
    }

    if (skipLaunchMeta) {
        RunDebugCommand(schema, deviceId, runDebugCmd);
        return 0;
    }

    // Supplement the native exception dump rather than replacing it: CANN's
    // default path reads the original binary and locates ALL faulting cores.
    *mode = AdxExceptionDumpMode::ADX_DUMP_MODE_ADDITIONAL;

    // The capacity is based on the number of faulting cores, but these tensors
    // describe one launch and are identical across cores. Dump them only once.
    auto& dumpInfo = exceptionDumpInfo[0];
    dumpInfo = {};
    // Keep native ABI/binary fields empty in this supplemental record. CANN
    // handles them once through its default path, with the real core IDs/types;
    // repeating them here would run a second diagnostic on the fake core 0/0.
    snprintf(dumpInfo.kernelName, MAX_KERNEL_BUF_LEN, "%s", kernelName.c_str());
    snprintf(dumpInfo.kernelDisplayName, MAX_KERNEL_BUF_LEN, "%s", kernelName.c_str());
    uint32_t idx = 0U;
    size_t ptrOrdinal = 0U;
    for (const auto& param : schema.params) {
        if (idx >= MAX_TENSOR_NUM) {
            break;
        }
        if (param.kind == KernelParamKind::SCALAR || param.kind == KernelParamKind::WINDOW) {
            continue;
        }
        if (param.kind == KernelParamKind::PTR || param.kind == KernelParamKind::TILING) {
            ptrOrdinal++;
        }
        if (ResolveSchemaTensor(param, runtimeArgSlots, runtimeArgSlotCount, state,
                                ptrOrdinal == 0U ? 0U : ptrOrdinal - 1U, dumpInfo.tensorInfo[idx])) {
            idx++;
        }
    }
    dumpInfo.extraTensorNum = idx;

    *exceptionDumpRealSize = 1U;

    const std::string launchMeta = BuildSchemaLaunchMeta(kernelName.c_str(), schema, runtimeArgSlots,
                                                         runtimeArgSlotCount, state);
    WriteLaunchMetaFile(kernelName.c_str(), deviceId, launchMeta.c_str());

    RunDebugCommand(schema, deviceId, runDebugCmd);

    return 0;
}

static int32_t ProExceptionDumpCallback(void* exceptionInfo, AdxExceptionDumpInfo* exceptionDumpInfo,
                                        uint32_t exceptionDumpSize, uint32_t* exceptionDumpRealSize,
                                        AdxExceptionDumpMode* mode)
{
    if (exceptionDumpInfo == nullptr || exceptionDumpRealSize == nullptr || mode == nullptr) {
        return 1;
    }
    *mode = AdxExceptionDumpMode::ADX_DUMP_MODE_NONE;
    *exceptionDumpRealSize = 0U;
    if (exceptionDumpSize == 0U) {
        return 0;
    }
    ExceptionLaunchInfo runtimeArgs;
    if (!GetKernelExceptionArgs(exceptionInfo, runtimeArgs)) {
        IR_LOGW() << "ProExceptionDumpCallback: ACL could not resolve exception launch arguments; PyPTO dump skipped";
        return 0;
    }
    if (!ValidateRuntimeArgs(runtimeArgs)) {
        return 0;
    }
    std::vector<uint64_t> runtimeArgStorage(runtimeArgs.argsize / sizeof(uint64_t));
    const auto aclMemcpy = GetAclExceptionApi().memcpy;
    // ACL_MEMCPY_DEVICE_TO_HOST is 2; keep this C ABI boundary independent of ACL headers.
    const auto ret = aclMemcpy == nullptr ? -1 :
                                            aclMemcpy(runtimeArgStorage.data(), runtimeArgs.argsize,
                                                      runtimeArgs.argAddr, runtimeArgs.argsize, 2);
    if (ret != 0) {
        IR_LOGW() << "ProExceptionDumpCallback: copy runtime launch arguments failed (ret=" << ret << ")";
        return 0;
    }
    // Device and stream identify which launch faulted; both come from the exception
    // record so they agree with the directory CANN writes the payload into.
    const auto& api = GetAclExceptionApi();
    const uint32_t deviceId = api.getDeviceId != nullptr ? api.getDeviceId(exceptionInfo) : 0xFFFFFFFFU;
    const uint32_t streamRaw = api.getStreamIdFromException != nullptr ? api.getStreamIdFromException(exceptionInfo) :
                                                                         0xFFFFFFFFU;
    if (deviceId == 0xFFFFFFFFU || streamRaw == 0xFFFFFFFFU) {
        IR_LOGW() << "ProExceptionDumpCallback: device/stream id unavailable from exception info; PyPTO dump skipped";
        return 0;
    }
    return ProExceptionDumpCallbackImpl(
        runtimeArgs, runtimeArgStorage.data(), static_cast<uint32_t>(runtimeArgStorage.size()), deviceId,
        static_cast<int32_t>(streamRaw), exceptionDumpInfo, exceptionDumpRealSize, mode);
}

extern "C" {

int32_t pro_register_exception_dump_callback()
{
    if (g_registered) {
        return 0;
    }
    auto regFunc = LoadAdumpRegFunc();
    if (regFunc == nullptr) {
        return -1;
    }
    int32_t ret = regFunc(ProExceptionDumpCallback);
    if (ret == 0) {
        g_registered = true;
    }
    return ret;
}

int32_t pro_register_dump_schema(const char* kernelName, int32_t numParams, const int32_t* kinds,
                                 const int32_t* tensorTypes, const int32_t* dataTypes, const int32_t* elementBits,
                                 const char* const* names, const char* const* dtypeNames, const int32_t* shapeCounts,
                                 const int64_t* flatShapes, const int32_t* flatDynamicSlots, const char* debugCmd)
{
    if (kernelName == nullptr || kernelName[0] == '\0' || numParams < 0 || numParams > MAX_TENSOR_NUM) {
        return 1;
    }
    if (numParams > 0 && (kinds == nullptr || tensorTypes == nullptr || dataTypes == nullptr ||
                          elementBits == nullptr || names == nullptr || dtypeNames == nullptr ||
                          shapeCounts == nullptr || flatShapes == nullptr || flatDynamicSlots == nullptr)) {
        return 1;
    }

    DumpKernelSchema schema;
    schema.params.reserve(static_cast<size_t>(numParams));
    for (int32_t i = 0; i < numParams; ++i) {
        if (kinds[i] < static_cast<int32_t>(KernelParamKind::TENSOR) ||
            kinds[i] > static_cast<int32_t>(KernelParamKind::WINDOW) || shapeCounts[i] < 0 ||
            shapeCounts[i] > MAX_SCHEMA_DIMS) {
            return 1;
        }
        DumpParamSchema param;
        param.name = names[i] == nullptr ? "" : names[i];
        param.dtypeName = dtypeNames[i] == nullptr ? "" : dtypeNames[i];
        param.kind = static_cast<KernelParamKind>(kinds[i]);
        param.tensorType = static_cast<AdxTensorType>(tensorTypes[i]);
        param.dataType = dataTypes[i];
        param.elementBits = elementBits[i];
        param.argSlot = static_cast<uint32_t>(i);
        for (int32_t dim = 0; dim < shapeCounts[i]; ++dim) {
            const size_t offset = static_cast<size_t>(i) * MAX_SCHEMA_DIMS + static_cast<size_t>(dim);
            param.shape.push_back(flatShapes[offset]);
            param.dynamicSlots.push_back(flatDynamicSlots[offset]);
        }
        schema.params.push_back(std::move(param));
    }
    if (debugCmd != nullptr) {
        schema.debugCmd = debugCmd;
    }

    std::lock_guard<std::mutex> lock(g_dumpSchemasMutex);
    // A re-registered schema (e.g. another compile variant) invalidates the launch
    // state recorded against the previous one, whose pointer layout may differ.
    for (auto it = g_launchStates.begin(); it != g_launchStates.end();) {
        if (std::get<0>(it->first) == kernelName) {
            it = g_launchStates.erase(it);
        } else {
            ++it;
        }
    }
    g_dumpSchemas[std::string(kernelName)] = std::move(schema);
    return 0;
}

int32_t pro_unregister_dump_schema(const char* kernelName)
{
    if (kernelName == nullptr || kernelName[0] == '\0') {
        return 1;
    }
    std::lock_guard<std::mutex> lock(g_dumpSchemasMutex);
    g_dumpSchemas.erase(kernelName);
    // Launch states belong to the schema; drop every (device, stream) entry of it.
    for (auto it = g_launchStates.begin(); it != g_launchStates.end();) {
        if (std::get<0>(it->first) == kernelName) {
            it = g_launchStates.erase(it);
        } else {
            ++it;
        }
    }
    return 0;
}

int32_t pro_set_dump_runtime_info(const char* kernelName, uint32_t deviceId, void* stream, uint32_t blockDim,
                                  int32_t numSizes, const size_t* argSizes)
{
    if (kernelName == nullptr || kernelName[0] == '\0' || numSizes < 0 || (numSizes > 0 && argSizes == nullptr)) {
        return 1;
    }
    // Stream ids are assigned per device, so the handle alone is not a key.
    int32_t streamId = 0;
    const auto& api = GetAclExceptionApi();
    if (stream != nullptr && api.getStreamId == nullptr) {
        IR_LOGW() << "ProExceptionDumpCallback: aclrtStreamGetId unavailable; launch states of kernel '" << kernelName
                  << "' collapse onto stream 0";
    } else if (stream != nullptr && api.getStreamId(stream, &streamId) != 0) {
        return 1;
    }
    std::lock_guard<std::mutex> lock(g_dumpSchemasMutex);
    auto it = g_dumpSchemas.find(kernelName);
    if (it == g_dumpSchemas.end()) {
        return 1;
    }
    size_t expectedSizes = 0U;
    for (const auto& param : it->second.params) {
        if (param.kind == KernelParamKind::PTR || param.kind == KernelParamKind::TILING) {
            ++expectedSizes;
        }
    }
    if (static_cast<size_t>(numSizes) != expectedSizes) {
        return 1;
    }
    DumpLaunchState& state = g_launchStates[std::make_tuple(std::string(kernelName), deviceId, streamId)];
    state.blockDim = blockDim;
    state.ptrSizes.assign(argSizes, argSizes + static_cast<size_t>(numSizes));
    return 0;
}

#ifdef ENABLE_TESTS
extern "C" int32_t pro_test_make_directories(const char* path)
{
    return MakeDirectories(path == nullptr ? std::string() : std::string(path)) ? 1 : 0;
}

extern "C" int32_t pro_test_exception_dump_callback_nullptr()
{
    return ProExceptionDumpCallback(nullptr, nullptr, 1, nullptr, nullptr);
}

extern "C" int32_t pro_test_exception_dump_callback_without_runtime_info(uint32_t* outRealSize, uint32_t* outMode)
{
    AdxExceptionDumpInfo dumpInfo = {};
    AdxExceptionDumpMode mode = AdxExceptionDumpMode::ADX_DUMP_MODE_OVERWRITE;
    uint32_t realSize = 1U;
    const int32_t ret = ProExceptionDumpCallback(nullptr, &dumpInfo, 1U, &realSize, &mode);
    *outRealSize = realSize;
    *outMode = static_cast<uint32_t>(mode);
    return ret;
}

extern "C" int32_t pro_test_exception_dump_callback_with_runtime_info(
    const char* kernelName, void* argAddr, uint32_t argsSize, void* bin, uint32_t deviceId, uint32_t streamId,
    void** outArgAddr, uint32_t* outArgSize, void** outBin, char* outKernelName, uint32_t kernelNameBufSize,
    uint32_t* outExtraTensorNum, uint32_t* outMode, uint32_t dumpCapacity, uint32_t* outRealSize)
{
    std::vector<AdxExceptionDumpInfo> dumpInfos(dumpCapacity == 0U ? 1U : dumpCapacity);
    auto& dumpInfo = dumpInfos[0];
    AdxExceptionDumpMode dumpMode = AdxExceptionDumpMode::ADX_DUMP_MODE_NONE;
    uint32_t realDumpSize = 0;
    ExceptionLaunchInfo runtimeArgs{kernelName == nullptr ? "" : kernelName, argAddr, argsSize};
    int32_t ret = 0;
    if (dumpCapacity == 0U) {
        ret = ProExceptionDumpCallback(nullptr, dumpInfos.data(), dumpCapacity, &realDumpSize, &dumpMode);
    } else if (ValidateRuntimeArgs(runtimeArgs)) {
        dumpInfo.argAddr = argAddr;
        dumpInfo.argssize = argsSize;
        dumpInfo.bin = bin;
        std::vector<uint64_t> runtimeArgStorage(argsSize / sizeof(uint64_t));
        std::memcpy(runtimeArgStorage.data(), argAddr, argsSize);
        ret = ProExceptionDumpCallbackImpl(runtimeArgs, runtimeArgStorage.data(),
                                           static_cast<uint32_t>(runtimeArgStorage.size()), deviceId,
                                           static_cast<int32_t>(streamId), dumpInfos.data(), &realDumpSize, &dumpMode);
    }
    if (outArgAddr != nullptr) {
        *outArgAddr = dumpInfo.argAddr;
    }
    if (outArgSize != nullptr) {
        *outArgSize = dumpInfo.argssize;
    }
    if (outBin != nullptr) {
        *outBin = dumpInfo.bin;
    }
    if (outKernelName != nullptr && kernelNameBufSize > 0) {
        snprintf(outKernelName, kernelNameBufSize, "%s", dumpInfo.kernelName);
    }
    if (outExtraTensorNum != nullptr) {
        *outExtraTensorNum = dumpInfo.extraTensorNum;
    }
    if (outMode != nullptr) {
        *outMode = static_cast<uint32_t>(dumpMode);
    }
    if (outRealSize != nullptr) {
        *outRealSize = realDumpSize;
    }
    return ret;
}
#endif
}
