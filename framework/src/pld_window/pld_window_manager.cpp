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
 * \file pld_window_manager.cpp
 * \brief Process-wide window registry on top of the granular PyptoCommWindow* ABI.
 *
 * Default path (ABI version 1): one domain-level payload pool per
 * (group, device, protocol, layer, rank, rankSize), sized from PYPTO_COMM_BUFFSIZE
 * (bytes) with a 200 MiB default. payloadAddr == 0 aliases that pool; a non-zero
 * payloadAddr registers caller memory and never frees it. Each window still owns
 * a private signal (+ barrier). The first pool window registers the payload and
 * stores the peer bases plus HcclMemHandle on the pool. Later pool windows copy
 * that table instead of calling HcclCommMemReg again. One (group, opName) has
 * one live window, kept until process exit. Spec has no device;
 * ResolveDevice always binds the current ACL device. External Spec addresses skip
 * the pool and are never freed here. C++ Spec{} uses member defaults.
 */

// Standard headers must come before the project headers below: pld_log.h pulls in
// CANN's dlog_pub.h, which leaves <features.h> in a state that breaks later
// libstdc++/glibc includes (size_t / locale_t undeclared).
#include <algorithm>
#include <cctype>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "pld_backend.h"
#include "pld_window_internal.h"
#include "capture_relax_guard.h"
#include "pld_log.h"
#include "pld_window_host.h"

namespace pypto {
namespace pld {
namespace {

constexpr uint64_t kSignalWordsPerSlot = 4;
constexpr uint64_t kMinSlotBytes = 2048;
constexpr uint64_t kPayloadBytesPerSignalWord = kMinSlotBytes / kSignalWordsPerSlot;
constexpr uint64_t kFnvOffsetBasis = 1469598103934665603ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;
constexpr uint32_t kHashMixConstant = 0x9e3779b9U;
constexpr uint32_t kHashMixLeftShift = 6U;
constexpr uint32_t kHashMixRightShift = 2U;
constexpr size_t kLastErrorBytes = 512;
constexpr size_t kWindowNameBytes = 96;
constexpr size_t kProtocolTextBytes = 64;
constexpr int32_t kMinRankSize = 2;
constexpr int32_t kCurrentDevice = -1;
constexpr uint32_t kInfoHeaderWords = 2U;

thread_local char lastError[kLastErrorBytes] = {0};

void MixHash(size_t& seed, size_t value)
{
    seed ^= value + static_cast<size_t>(kHashMixConstant) + (seed << kHashMixLeftShift) + (seed >> kHashMixRightShift);
}

void ClearError() { lastError[0] = '\0'; }

void __attribute__((format(printf, 1, 2))) SetErrorQuiet(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(lastError, sizeof(lastError), fmt, args);
    va_end(args);
}

void __attribute__((format(printf, 1, 2))) SetError(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(lastError, sizeof(lastError), fmt, args);
    va_end(args);
    LogError("%s", lastError);
}

int64_t ToAddr(const void* ptr) { return static_cast<int64_t>(reinterpret_cast<uintptr_t>(ptr)); }

void* FromAddr(int64_t addr) { return reinterpret_cast<void*>(static_cast<uintptr_t>(addr)); }

// PYPTO_COMM_BUFFSIZE = bytes; unset / invalid => kDefaultPoolBytes (200 MiB).
uint64_t ResolveDefaultPoolBytes()
{
    const char* env = std::getenv("PYPTO_COMM_BUFFSIZE");
    const PoolBytes decision = ResolvePoolBytes(env);
    if (decision.invalid) {
        LogWarn("ignore invalid PYPTO_COMM_BUFFSIZE=%s; fall back to default %llu bytes", env,
                static_cast<unsigned long long>(kDefaultPoolBytes));
    }
    return decision.bytes;
}

struct Capacity {
    uint64_t payloadBytes = 0;
    uint64_t signalWords = 0;
};

struct Key {
    std::string group;
    std::string name;
    std::string opName;
    int32_t rank = -1;
    int32_t rankSize = 0;
    int32_t device = -1;
    int32_t protocol = 0;
    int32_t layer = 0;

    bool operator==(const Key& other) const
    {
        return group == other.group && name == other.name && opName == other.opName && rank == other.rank &&
               rankSize == other.rankSize && device == other.device && protocol == other.protocol &&
               layer == other.layer;
    }
};

struct KeyHash {
    size_t operator()(const Key& key) const
    {
        size_t seed = std::hash<std::string>{}(key.group);
        MixHash(seed, std::hash<std::string>{}(key.name));
        MixHash(seed, std::hash<std::string>{}(key.opName));
        MixHash(seed, std::hash<int32_t>{}(key.rank));
        MixHash(seed, std::hash<int32_t>{}(key.rankSize));
        MixHash(seed, std::hash<int32_t>{}(key.device));
        MixHash(seed, std::hash<int32_t>{}(key.protocol));
        MixHash(seed, std::hash<int32_t>{}(key.layer));
        return seed;
    }
};

struct PoolKey {
    std::string group;
    int32_t rank = -1;
    int32_t rankSize = 0;
    int32_t device = -1;
    int32_t protocol = 0;
    int32_t layer = 0;

    bool operator==(const PoolKey& other) const
    {
        return group == other.group && rank == other.rank && rankSize == other.rankSize && device == other.device &&
               protocol == other.protocol && layer == other.layer;
    }
};

struct PoolKeyHash {
    size_t operator()(const PoolKey& key) const
    {
        size_t seed = std::hash<std::string>{}(key.group);
        MixHash(seed, std::hash<int32_t>{}(key.rank));
        MixHash(seed, std::hash<int32_t>{}(key.rankSize));
        MixHash(seed, std::hash<int32_t>{}(key.device));
        MixHash(seed, std::hash<int32_t>{}(key.protocol));
        MixHash(seed, std::hash<int32_t>{}(key.layer));
        return seed;
    }
};

struct PayloadPool {
    void* payload = nullptr;
    uint64_t capacityBytes = 0;
    // Filled by the first window that registers this buffer. Later windows copy
    // peerBases and attach payloadHandle instead of registering again.
    bool peersReady = false;
    void* payloadHandle = nullptr;
    std::vector<int64_t> peerBases;
};

struct Entry {
    void* handle = nullptr;
    void* payload = nullptr;
    void* signal = nullptr;
    uint64_t payloadBytes = 0;
    uint64_t signalWords = 0;
    int64_t descAddr = 0;
    int32_t jettyMode = PYPTO_COMM_JETTY_MODE_PER_PEER;
    int32_t numJetties = 0;
    bool ownsSignal = true;
    bool useDomainPool = false;
    PoolKey poolKey{};
};

struct Options {
    std::string opName;
    uint64_t payloadBytes = 0;
    uint64_t signalWords = 0;
    int32_t jetties = 0;
    int64_t payloadAddr = 0;
    int64_t signalAddr = 0;
};

std::string DeriveName(const Key& key)
{
    uint64_t hash = kFnvOffsetBasis;
    for (const unsigned char ch : key.group) {
        hash = (hash ^ ch) * kFnvPrime;
    }
    // HCCL window names reject '-'; layer < 0 ("top") must not become "..._l-1_...".
    char name[kWindowNameBytes] = {0};
    if (key.layer < 0) {
        std::snprintf(name, sizeof(name), "pypto_pld_%016llx_ltop_p%d", static_cast<unsigned long long>(hash),
                      key.protocol);
    } else {
        std::snprintf(name, sizeof(name), "pypto_pld_%016llx_l%d_p%d", static_cast<unsigned long long>(hash), key.layer,
                      key.protocol);
    }
    return std::string(name);
}

bool ResolveDevice(int32_t requested, int32_t* device)
{
    if (requested >= 0) {
        *device = requested;
        return true;
    }
    int32_t current = -1;
    if (PldBackendGetDevice(&current) != PLD_BACKEND_OK || current < 0) {
        SetError("backendGetDevice failed");
        return false;
    }
    *device = current;
    return true;
}

std::string SanitizeName(const char* raw)
{
    std::string out;
    for (const char* p = raw; p != nullptr && *p != '\0'; ++p) {
        const unsigned char ch = static_cast<unsigned char>(*p);
        out.push_back(std::isalnum(ch) != 0 || ch == '_' ? static_cast<char>(ch) : '_');
    }
    return out;
}

bool CopySpecPrefix(const PyptoCommWindowSpec* request, PyptoCommWindowSpec* local)
{
    if (request == nullptr) {
        SetError("null request");
        return false;
    }
    // Accept older-layout Specs that omit trailing optional fields: zero-fill then
    // copy the prefix the caller actually wrote.
    const size_t kMinSpecBytes = offsetof(PyptoCommWindowSpec, payloadBytes) + sizeof(int64_t) * 2U;
    if (request->structSize < kMinSpecBytes) {
        SetError("spec.structSize=%u is smaller than required minimum %zu", request->structSize, kMinSpecBytes);
        return false;
    }
    *local = PyptoCommWindowSpec{};
    std::memcpy(local, request, std::min<size_t>(request->structSize, sizeof(*local)));
    return true;
}

int32_t ValidateSpecIdentity(const PyptoCommWindowSpec& local)
{
    // 0 is still accepted as "use linked library" for memset-zero callers.
    if (local.abiVersion != 0 && local.abiVersion != PYPTO_COMM_ABI_VERSION) {
        SetError("ABI mismatch: caller=%u library=%d", local.abiVersion, PYPTO_COMM_ABI_VERSION);
        return PYPTO_COMM_EABI;
    }
    if (local.group == nullptr || local.group[0] == '\0') {
        SetError("group is empty");
        return PYPTO_COMM_EINVAL;
    }
    if (local.opName == nullptr || local.opName[0] == '\0') {
        SetError("opName is required");
        return PYPTO_COMM_EINVAL;
    }
    if (local.rankSize < kMinRankSize) {
        SetError("rankSize must be >= %d, got %d", kMinRankSize, local.rankSize);
        return PYPTO_COMM_EINVAL;
    }
    if (local.rank < 0 || local.rankSize <= local.rank) {
        SetError("invalid rank %d/%d", local.rank, local.rankSize);
        return PYPTO_COMM_EINVAL;
    }
    if ((local.protocol & PYPTO_COMM_POLICY_UB_MEM) == 0) {
        SetError("protocol mask must include PYPTO_COMM_POLICY_UB_MEM (got %#x)",
                 static_cast<unsigned>(local.protocol));
        return PYPTO_COMM_EINVAL;
    }
    if ((local.protocol & PYPTO_COMM_POLICY_ROCE) != 0) {
        SetError("protocol mask %#x selects PYPTO_COMM_POLICY_ROCE, which the standalone pld window does not support",
                 static_cast<unsigned>(local.protocol));
        return PYPTO_COMM_EINVAL;
    }
    return PYPTO_COMM_OK;
}

bool ValidateSpecResources(const PyptoCommWindowSpec& local)
{
    if (local.payloadBytes < 0 || local.signalWords < 0 || local.jetties < 0) {
        SetError("payloadBytes=%lld signalWords=%lld jetties=%d must each be >= 0",
                 static_cast<long long>(local.payloadBytes), static_cast<long long>(local.signalWords), local.jetties);
        return false;
    }
    if (local.payloadAddr < 0 || local.signalAddr < 0) {
        SetError("payloadAddr=%lld signalAddr=%lld must each be >= 0", static_cast<long long>(local.payloadAddr),
                 static_cast<long long>(local.signalAddr));
        return false;
    }
    if (local.payloadAddr != 0 && (static_cast<uint64_t>(local.payloadAddr) % kRegionAlign) != 0) {
        SetError("payloadAddr %#llx is not %llu-byte aligned", static_cast<unsigned long long>(local.payloadAddr),
                 static_cast<unsigned long long>(kRegionAlign));
        return false;
    }
    if (local.signalAddr != 0 && (static_cast<uint64_t>(local.signalAddr) % kRegionAlign) != 0) {
        SetError("signalAddr %#llx is not %llu-byte aligned", static_cast<unsigned long long>(local.signalAddr),
                 static_cast<unsigned long long>(kRegionAlign));
        return false;
    }
    return true;
}

void FillKeyAndOptions(const PyptoCommWindowSpec& local, Key* key, Options* options)
{
    key->group = local.group;
    key->rank = local.rank;
    key->rankSize = local.rankSize;
    key->protocol = local.protocol;
    key->layer = local.layer;

    options->opName = SanitizeName(local.opName);
    key->opName = options->opName;
    options->payloadBytes = static_cast<uint64_t>(local.payloadBytes);
    options->signalWords = static_cast<uint64_t>(local.signalWords);
    options->jetties = local.jetties;
    options->payloadAddr = local.payloadAddr;
    options->signalAddr = local.signalAddr;

    key->name = DeriveName(*key);
    key->name += "_" + options->opName;
}

int32_t ParseRequest(const PyptoCommWindowSpec* request, Key* key, Options* options)
{
    PyptoCommWindowSpec local{};
    if (!CopySpecPrefix(request, &local)) {
        return PYPTO_COMM_EINVAL;
    }
    const int32_t identity = ValidateSpecIdentity(local);
    if (identity != PYPTO_COMM_OK) {
        return identity;
    }
    if (!ValidateSpecResources(local)) {
        return PYPTO_COMM_EINVAL;
    }
    FillKeyAndOptions(local, key, options);
    if (options->opName.empty()) {
        SetError("opName sanitizes to empty");
        return PYPTO_COMM_EINVAL;
    }
    // Spec no longer carries device; bind the current ACL device only.
    return ResolveDevice(kCurrentDevice, &key->device) ? PYPTO_COMM_OK : PYPTO_COMM_EINVAL;
}

PoolKey MakePoolKey(const Key& key)
{
    PoolKey pool;
    pool.group = key.group;
    pool.rank = key.rank;
    pool.rankSize = key.rankSize;
    pool.device = key.device;
    pool.protocol = key.protocol;
    pool.layer = key.layer;
    return pool;
}

void FillResources(const Entry& entry, PyptoCommWindowInfo* out)
{
    PyptoCommWindowInfo local{};
    local.structSize = sizeof(local);
    local.abiVersion = PYPTO_COMM_ABI_VERSION;
    local.descAddr = entry.descAddr;
    local.payloadAddr = ToAddr(entry.payload);
    local.payloadBytes = entry.payloadBytes;
    local.signalAddr = ToAddr(entry.signal);
    local.signalWords = entry.signalWords;
    local.jettyMode = entry.jettyMode;
    local.numJetties = entry.numJetties;
    PublishWindowInfo(local, out);
}

struct Registry {
    std::mutex mutex;
    std::unordered_map<Key, Entry, KeyHash> windows;
    std::unordered_map<PoolKey, PayloadPool, PoolKeyHash> pools;

    ~Registry()
    {
        // Process exit is the only teardown. Bind a device this registry used so the
        // destructor thread can free; if the runtime is already gone the calls fail
        // and the OS reclaims what is left.
        std::lock_guard<std::mutex> lock(mutex);
        if (windows.empty() && pools.empty()) {
            return;
        }
        int32_t device = kCurrentDevice;
        if (!windows.empty()) {
            device = windows.begin()->first.device;
        } else if (!pools.empty()) {
            device = pools.begin()->first.device;
        }
        LogDebug("registry teardown begin device=%d windows=%zu pools=%zu", device, windows.size(), pools.size());
        if (device >= 0 && PldBackendSetDevice(device) != PLD_BACKEND_OK) {
            windows.clear();
            pools.clear();
            return;
        }
        CaptureModeRelaxGuard captureGuard;
        for (auto& item : windows) {
            DestroyEntryLocked(item.second);
        }
        windows.clear();
        for (auto& item : pools) {
            if (item.second.payload != nullptr) {
                (void)PldBackendFree(item.second.payload);
                item.second.payload = nullptr;
            }
        }
        pools.clear();
        LogInfo("registry teardown complete device=%d", device);
    }

    void DestroyEntryLocked(Entry& entry);
};

Registry& GetRegistry()
{
    static Registry registry;
    return registry;
}

void Registry::DestroyEntryLocked(Entry& entry)
{
    if (entry.ownsSignal && entry.signal != nullptr) {
        (void)PldBackendFree(entry.signal);
    }
    entry.signal = nullptr;
    // Domain-pool payload is owned by the registry and freed once in ~Registry.
    entry.payload = nullptr;

    if (entry.handle != nullptr) {
        PyptoCommWindowDestroy(entry.handle);
        entry.handle = nullptr;
    }
    entry.descAddr = 0;
    entry.payloadBytes = 0;
    entry.signalWords = 0;
    entry.ownsSignal = true;
    entry.useDomainPool = false;
}

int32_t EnsureDomainPool(Registry& registry, const PoolKey& poolKey, uint64_t needBytes, PayloadPool** outPool)
{
    auto found = registry.pools.find(poolKey);
    if (found != registry.pools.end()) {
        if (needBytes > found->second.capacityBytes) {
            SetError("payload need %llu exceeds domain pool capacity %llu "
                     "(raise PYPTO_COMM_BUFFSIZE or use a smaller window)",
                     static_cast<unsigned long long>(needBytes),
                     static_cast<unsigned long long>(found->second.capacityBytes));
            return PYPTO_COMM_EINVAL;
        }
        LogDebug("domain pool reuse group=%s device=%d need=%llu capacity=%llu", poolKey.group.c_str(), poolKey.device,
                 static_cast<unsigned long long>(needBytes),
                 static_cast<unsigned long long>(found->second.capacityBytes));
        *outPool = &found->second;
        return PYPTO_COMM_OK;
    }

    const uint64_t capacity = ResolveDefaultPoolBytes();
    if (needBytes > capacity) {
        SetError("payload need %llu exceeds default domain pool %llu "
                 "(raise PYPTO_COMM_BUFFSIZE; default is %llu MiB)",
                 static_cast<unsigned long long>(needBytes), static_cast<unsigned long long>(capacity),
                 static_cast<unsigned long long>(kDefaultPoolBytes / kBytesPerMiB));
        return PYPTO_COMM_EINVAL;
    }

    PayloadPool pool;
    pool.capacityBytes = capacity;
    if (PldBackendMalloc(&pool.payload, capacity, 0) != PLD_BACKEND_OK) {
        SetError("backendMalloc(domain payload pool) failed bytes=%llu", static_cast<unsigned long long>(capacity));
        return PYPTO_COMM_EALLOC;
    }
    auto inserted = registry.pools.emplace(poolKey, pool);
    *outPool = &inserted.first->second;
    LogInfo("domain payload pool ready group=%s device=%d protocol=%d layer=%d capacity=%llu", poolKey.group.c_str(),
            poolKey.device, poolKey.protocol, poolKey.layer, static_cast<unsigned long long>(capacity));
    return PYPTO_COMM_OK;
}

int32_t AllocateEntryPayload(Registry& registry, const Key& key, const Options& options, uint64_t needPayload,
                             Entry* entry)
{
    if (options.payloadAddr != 0) {
        entry->payload = FromAddr(options.payloadAddr);
        entry->payloadBytes = needPayload;
        entry->useDomainPool = false;
        return PYPTO_COMM_OK;
    }
    PayloadPool* pool = nullptr;
    const PoolKey poolKey = MakePoolKey(key);
    const int32_t poolStatus = EnsureDomainPool(registry, poolKey, needPayload, &pool);
    if (poolStatus != PYPTO_COMM_OK) {
        return poolStatus;
    }
    entry->payload = pool->payload;
    entry->payloadBytes = pool->capacityBytes;
    entry->useDomainPool = true;
    entry->poolKey = poolKey;
    return PYPTO_COMM_OK;
}

int32_t AllocateEntrySignal(const Options& options, uint64_t signalBytes, Entry* entry)
{
    if (options.signalAddr != 0) {
        entry->signal = FromAddr(options.signalAddr);
        entry->signalWords = signalBytes / sizeof(int64_t);
        entry->ownsSignal = false;
        return PYPTO_COMM_OK;
    }
    if (PldBackendMalloc(&entry->signal, signalBytes, 0) != PLD_BACKEND_OK) {
        SetError("backendMalloc(signal) failed bytes=%llu", static_cast<unsigned long long>(signalBytes));
        return PYPTO_COMM_EALLOC;
    }
    if (PldBackendMemset(entry->signal, signalBytes, 0, signalBytes) != PLD_BACKEND_OK) {
        SetError("backendMemset(signal) failed");
        return PYPTO_COMM_EALLOC;
    }
    entry->signalWords = signalBytes / sizeof(int64_t);
    entry->ownsSignal = true;
    return PYPTO_COMM_OK;
}

int32_t RegisterAndConnectEntry(Registry& registry, const Key& key, uint64_t signalBytes, Entry* entry)
{
    const int32_t payloadRet = PyptoCommWindowRegister(entry->handle, ToAddr(entry->payload),
                                                       static_cast<int64_t>(entry->payloadBytes), key.protocol);
    const int32_t signalRet = PyptoCommWindowRegister(entry->handle, ToAddr(entry->signal),
                                                      static_cast<int64_t>(signalBytes), key.protocol);
    if (payloadRet != 0 || signalRet != 0) {
        SetError("register failed payload=%d signal=%d", payloadRet, signalRet);
        return PYPTO_COMM_EREGISTER;
    }

    PayloadPool* pool = nullptr;
    if (entry->useDomainPool) {
        auto found = registry.pools.find(entry->poolKey);
        if (found == registry.pools.end()) {
            SetError("domain pool missing during connect group=%s", key.group.c_str());
            return PYPTO_COMM_EALLOC;
        }
        pool = &found->second;
        if (pool->peersReady) {
            if (PyptoCommWindowAdoptPayload(entry->handle, ToAddr(entry->payload), pool->peerBases.data(),
                                            pool->payloadHandle) != 0) {
                SetError("adopt pool payload failed group=%s op=%s", key.group.c_str(), key.opName.c_str());
                return PYPTO_COMM_EREGISTER;
            }
            LogInfo("pool payload adopt group=%s op=%s ranks=%d", key.group.c_str(), key.opName.c_str(), key.rankSize);
        }
    }

    if (PyptoCommWindowConnect(entry->handle) != 0) {
        SetError("connect failed group=%s rank=%d/%d", key.group.c_str(), key.rank, key.rankSize);
        return PYPTO_COMM_ECONNECT;
    }
    entry->descAddr = PyptoCommWindowDataPtr(entry->handle);
    if (PyptoCommWindowGetJettyInfo(entry->handle, &entry->jettyMode, &entry->numJetties) != 0) {
        entry->jettyMode = PYPTO_COMM_JETTY_MODE_PER_PEER;
        entry->numJetties = 0;
    }
    if (pool != nullptr && !pool->peersReady) {
        pool->peerBases.assign(static_cast<size_t>(key.rankSize), 0);
        void* handle = nullptr;
        if (PyptoCommWindowExportPayload(entry->handle, ToAddr(entry->payload), pool->peerBases.data(), &handle) != 0) {
            SetError("export pool payload peers failed group=%s op=%s", key.group.c_str(), key.opName.c_str());
            return PYPTO_COMM_ECONNECT;
        }
        pool->payloadHandle = handle;
        pool->peersReady = true;
        LogInfo("pool payload publish group=%s op=%s ranks=%d", key.group.c_str(), key.opName.c_str(), key.rankSize);
    }
    return PYPTO_COMM_OK;
}

int32_t BuildEntry(Registry& registry, const Key& key, const Options& options, const Capacity& capacity, Entry* entry)
{
    entry->handle = PyptoCommWindowCreate(key.rank, key.rankSize, key.group.c_str(), key.name.c_str(), key.layer);
    if (entry->handle == nullptr) {
        SetError("create failed group=%s name=%s", key.group.c_str(), key.name.c_str());
        return PYPTO_COMM_ECREATE;
    }
    if (options.jetties > 0 && PyptoCommWindowSetJetties(entry->handle, options.jetties) != 0) {
        SetError("set_jetties(%d) failed name=%s", options.jetties, key.name.c_str());
        registry.DestroyEntryLocked(*entry);
        return PYPTO_COMM_ECREATE;
    }

    const uint64_t needPayload = AlignUp(capacity.payloadBytes, kRegionAlign);
    // signalWords == 0 means "derive from the payload". A payload under one slot still
    // needs a notify word; the product is checked before it can wrap uint64_t.
    uint64_t signalWords = capacity.signalWords;
    if (signalWords == 0) {
        signalWords = capacity.payloadBytes / kPayloadBytesPerSignalWord;
        if (signalWords == 0) {
            signalWords = 1;
        }
    }
    const uint64_t kMaxSignalWords = (std::numeric_limits<uint64_t>::max() - (kRegionAlign - 1)) / sizeof(int64_t);
    if (signalWords > kMaxSignalWords) {
        SetError("signalWords %llu is too large to allocate, max is %llu", static_cast<unsigned long long>(signalWords),
                 static_cast<unsigned long long>(kMaxSignalWords));
        registry.DestroyEntryLocked(*entry);
        return PYPTO_COMM_EINVAL;
    }
    const uint64_t signalBytes = AlignUp(signalWords * sizeof(int64_t), kRegionAlign);
    LogDebug("window build group=%s rank=%d/%d device=%d layer=%d op=%s payload=%llu signal_bytes=%llu "
             "external_payload=%d external_signal=%d requested_jetties=%d",
             key.group.c_str(), key.rank, key.rankSize, key.device, key.layer, key.opName.c_str(),
             static_cast<unsigned long long>(needPayload), static_cast<unsigned long long>(signalBytes),
             options.payloadAddr != 0 ? 1 : 0, options.signalAddr != 0 ? 1 : 0, options.jetties);

    int32_t status = AllocateEntryPayload(registry, key, options, needPayload, entry);
    if (status != PYPTO_COMM_OK) {
        registry.DestroyEntryLocked(*entry);
        return status;
    }
    status = AllocateEntrySignal(options, signalBytes, entry);
    if (status != PYPTO_COMM_OK) {
        registry.DestroyEntryLocked(*entry);
        return status;
    }
    status = RegisterAndConnectEntry(registry, key, signalBytes, entry);
    if (status != PYPTO_COMM_OK) {
        registry.DestroyEntryLocked(*entry);
        return status;
    }
    return PYPTO_COMM_OK;
}

int32_t ValidateCapacity(const Entry& entry, uint64_t needPayload, uint64_t needSignal)
{
    if (needPayload > entry.payloadBytes) {
        SetError("payload need %llu exceeds window capacity %llu", static_cast<unsigned long long>(needPayload),
                 static_cast<unsigned long long>(entry.payloadBytes));
        return PYPTO_COMM_EINVAL;
    }
    if (needSignal > 0 && needSignal > entry.signalWords) {
        SetError("signal need %llu exceeds window capacity %llu", static_cast<unsigned long long>(needSignal),
                 static_cast<unsigned long long>(entry.signalWords));
        return PYPTO_COMM_EINVAL;
    }
    return PYPTO_COMM_OK;
}

int32_t RejectConflictingIdentity(const Registry& registry, const Key& key)
{
    const Key* live = nullptr;
    for (const auto& item : registry.windows) {
        const Key& candidate = item.first;
        if (candidate.group != key.group || candidate.opName != key.opName) {
            continue;
        }
        if (live != nullptr) {
            SetError("internal: multiple windows for group=%s op=%s", key.group.c_str(), key.opName.c_str());
            return PYPTO_COMM_EINVAL;
        }
        live = &candidate;
    }
    if (live == nullptr) {
        return PYPTO_COMM_OK;
    }

    std::string diff;
    auto append = [&diff](const char* field, const std::string& text) {
        if (!diff.empty()) {
            diff += ", ";
        }
        diff += field;
        diff += " ";
        diff += text;
    };
    if (live->rank != key.rank || live->rankSize != key.rankSize) {
        append("rank", std::to_string(live->rank) + "/" + std::to_string(live->rankSize) + " live, " +
                           std::to_string(key.rank) + "/" + std::to_string(key.rankSize) + " requested");
    }
    if (live->device != key.device) {
        append("device", std::to_string(live->device) + " live, " + std::to_string(key.device) + " requested");
    }
    if (live->protocol != key.protocol) {
        char text[kProtocolTextBytes] = {0};
        std::snprintf(text, sizeof(text), "%#x live, %#x requested", static_cast<unsigned>(live->protocol),
                      static_cast<unsigned>(key.protocol));
        append("protocol", text);
    }
    if (live->layer != key.layer) {
        append("layer", std::to_string(live->layer) + " live, " + std::to_string(key.layer) + " requested");
    }
    if (diff.empty()) {
        diff = "stored identity differs";
    }
    SetError("window group=%s op=%s already exists (%s). Use another group; this one stays until process exit",
             key.group.c_str(), key.opName.c_str(), diff.c_str());
    return PYPTO_COMM_EINVAL;
}

bool ValidateInfoOut(PyptoCommWindowInfo* out)
{
    if (out == nullptr) {
        SetError("null resources");
        return false;
    }
    const size_t kMinInfoBytes = sizeof(uint32_t) * kInfoHeaderWords;
    if (out->structSize < kMinInfoBytes) {
        SetError("resources.structSize=%u is too small, minimum is %zu", out->structSize, kMinInfoBytes);
        return false;
    }
    return true;
}

} // namespace
} // namespace pld
} // namespace pypto

extern "C" {

PYPTO_COMM_API int32_t PyptoCommAbiVersion(void) { return PYPTO_COMM_ABI_VERSION; }

namespace {

int32_t ReuseExistingWindow(pypto::pld::Entry& entry, const pypto::pld::Key& key, const pypto::pld::Options& options,
                            PyptoCommWindowInfo* out)
{
    // Reject switching a live self-built window onto external addresses.
    if ((options.payloadAddr != 0 && options.payloadAddr != pypto::pld::ToAddr(entry.payload)) ||
        (options.signalAddr != 0 && options.signalAddr != pypto::pld::ToAddr(entry.signal))) {
        pypto::pld::SetError("cannot attach external addresses to an existing window key");
        return PYPTO_COMM_EINVAL;
    }
    const int32_t capacityStatus = pypto::pld::ValidateCapacity(entry, options.payloadBytes, options.signalWords);
    if (capacityStatus != PYPTO_COMM_OK) {
        return capacityStatus;
    }
    pypto::pld::LogDebug("window reuse group=%s rank=%d/%d op=%s payload=%llu signal=%llu", key.group.c_str(), key.rank,
                         key.rankSize, options.opName.c_str(), static_cast<unsigned long long>(entry.payloadBytes),
                         static_cast<unsigned long long>(entry.signalWords));
    pypto::pld::FillResources(entry, out);
    pypto::pld::ClearError();
    return PYPTO_COMM_OK;
}

int32_t CreateNewWindow(pypto::pld::Registry& registry, const pypto::pld::Key& key, const pypto::pld::Options& options,
                        PyptoCommWindowInfo* out)
{
    if (options.payloadBytes <= 0) {
        pypto::pld::SetError("payloadBytes must be > 0, got %lld", static_cast<long long>(options.payloadBytes));
        return PYPTO_COMM_EINVAL;
    }
    pypto::pld::Capacity capacity;
    capacity.payloadBytes = options.payloadBytes;
    capacity.signalWords = options.signalWords;

    pypto::pld::Entry entry;
    const int32_t status = pypto::pld::BuildEntry(registry, key, options, capacity, &entry);
    if (status != PYPTO_COMM_OK) {
        pypto::pld::LogError("window acquire failed group=%s rank=%d/%d op=%s rc=%d: %s", key.group.c_str(), key.rank,
                             key.rankSize, options.opName.c_str(), status, pypto::pld::lastError);
        return status;
    }
    auto inserted = registry.windows.emplace(key, entry);
    pypto::pld::LogInfo(
        "window ready group=%s rank=%d/%d device=%d layer=%d protocol=%d op=%s pool=%d "
        "external_payload=%d external_signal=%d jetty_mode=%d jetties=%d desc=%#llx payload=%llu "
        "signal=%llu",
        key.group.c_str(), key.rank, key.rankSize, key.device, key.layer, key.protocol, options.opName.c_str(),
        entry.useDomainPool ? 1 : 0, options.payloadAddr != 0 ? 1 : 0, options.signalAddr != 0 ? 1 : 0, entry.jettyMode,
        entry.numJetties, static_cast<unsigned long long>(entry.descAddr),
        static_cast<unsigned long long>(entry.payloadBytes), static_cast<unsigned long long>(entry.signalWords));
    pypto::pld::FillResources(inserted.first->second, out);
    pypto::pld::ClearError();
    return PYPTO_COMM_OK;
}

// Create or reuse. A hit returns the existing window; nothing is destroyed
// until the process-lifetime registry destructor runs.
int32_t OpenWindow(const PyptoCommWindowSpec* request, PyptoCommWindowInfo* out)
{
    pypto::pld::CaptureModeRelaxGuard captureGuard;
    if (!pypto::pld::ValidateInfoOut(out)) {
        return PYPTO_COMM_EINVAL;
    }

    pypto::pld::Key key;
    pypto::pld::Options options;
    const int32_t parsed = ParseRequest(request, &key, &options);
    if (parsed != PYPTO_COMM_OK) {
        return parsed;
    }

    auto& registry = pypto::pld::GetRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto found = registry.windows.find(key);
    if (found != registry.windows.end()) {
        return ReuseExistingWindow(found->second, key, options, out);
    }
    const int32_t conflict = pypto::pld::RejectConflictingIdentity(registry, key);
    if (conflict != PYPTO_COMM_OK) {
        return conflict;
    }
    return CreateNewWindow(registry, key, options, out);
}

} // namespace

PYPTO_COMM_API int32_t PyptoCommWindowEnsure(const PyptoCommWindowSpec* request, PyptoCommWindowInfo* out)
{
    return OpenWindow(request, out);
}

PYPTO_COMM_API int32_t PyptoCommWindowQueryByOp(const char* group, const char* opName, PyptoCommWindowInfo* out)
{
    if (!pypto::pld::ValidateInfoOut(out)) {
        return PYPTO_COMM_EINVAL;
    }
    if (group == nullptr || group[0] == '\0' || opName == nullptr || opName[0] == '\0') {
        pypto::pld::SetError("group and opName are required");
        return PYPTO_COMM_EINVAL;
    }

    const std::string sanitized = pypto::pld::SanitizeName(opName);
    auto& registry = pypto::pld::GetRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    const pypto::pld::Entry* matched = nullptr;
    int32_t matches = 0;
    for (const auto& item : registry.windows) {
        if (item.first.group == group && item.first.opName == sanitized) {
            matched = &item.second;
            ++matches;
        }
    }
    if (matches > 1) {
        pypto::pld::SetError("internal: multiple windows for group=%s op=%s matches=%d", group, sanitized.c_str(),
                             matches);
        return PYPTO_COMM_EINVAL;
    }
    if (matched == nullptr) {
        pypto::pld::SetErrorQuiet("no live window group=%s op=%s", group, sanitized.c_str());
        pypto::pld::LogDebug("query_by_op miss group=%s op=%s", group, sanitized.c_str());
        return PYPTO_COMM_ENOTREADY;
    }
    pypto::pld::LogDebug("query_by_op hit group=%s op=%s desc=%#llx", group, sanitized.c_str(),
                         static_cast<unsigned long long>(matched->descAddr));
    pypto::pld::FillResources(*matched, out);
    pypto::pld::ClearError();
    return PYPTO_COMM_OK;
}

PYPTO_COMM_API const char* PyptoCommLastError(void) { return pypto::pld::lastError; }

} // extern "C"
