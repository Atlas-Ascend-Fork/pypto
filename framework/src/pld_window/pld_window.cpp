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
 * \file pld_window.cpp
 * \brief Operator-owned host window builder (libpypto_comm mechanism layer).
 *
 * AOT/aclnn counterpart of pypto's WindowContext. Linked into libpypto_comm.so
 * and depends only on CANN platform libraries (acl / hccl / hcomm).
 *
 * Keep the region/jetty/channel planning logic in sync with
 * framework/src/machine/runtime/distributed/window_context.cpp: the device-side
 * pld helper expects identical region tables and channel tables from JIT and AOT.
 */

// Standard headers must come before the project headers below: pld_log.h pulls in
// CANN's dlog_pub.h, which leaves <features.h> in a state that breaks later
// libstdc++/glibc includes (size_t / locale_t undeclared).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pld_window_internal.h"
#include "capture_relax_guard.h"
#include "pld_log.h"
#include "pld_window_host.h"

#ifdef BUILD_WITH_CANN
#include "acl/acl.h"
#include "hccl/hccl_channel.h"
#include "hccl/hccl_comm.h"
#include "hccl/hccl_rank_graph.h"
#include "hccl/hccl_res.h"
#include "hccl/hccl_types.h"
#include "hcomm_channel.h"
#include "hcomm_res.h"
#endif // BUILD_WITH_CANN

// 纯 POD 定义，无 CANN 依赖，BUILD_WITH_CANN=OFF 时也能编译
#include "tilefwk/distribute_context.h"

// The AOT path writes the descriptor with pypto::dist types, so the layout the
// device helper expects is pinned here; a drift must bump the C ABI version.
constexpr int32_t kInternalError = -1;
constexpr size_t kRegionEntryBytes = 2056;
constexpr size_t kDistWindowBytes = 32;
constexpr size_t kDistWindowRegionTableOffset = 16;
constexpr size_t kDistWindowChannelPtrsOffset = 24;
static_assert(sizeof(pypto::dist::RegionEntry) == kRegionEntryBytes, "RegionEntry ABI drift");
static_assert(sizeof(pypto::dist::Window) == kDistWindowBytes, "Window ABI drift");
static_assert(offsetof(pypto::dist::Window, region_table) == kDistWindowRegionTableOffset,
              "Window::region_table offset drift");
static_assert(offsetof(pypto::dist::Window, channel_ptrs) == kDistWindowChannelPtrsOffset,
              "Window::channel_ptrs offset drift");
static_assert(pypto::dist::kNumMaxRanks == PYPTO_COMM_MAX_RANKS, "max rank count drift");
static_assert(pypto::dist::kPolicyUbMem == PYPTO_COMM_POLICY_UB_MEM, "UB_MEM policy bit drift");
static_assert(pypto::dist::kPolicyUrma == PYPTO_COMM_POLICY_URMA, "URMA policy bit drift");
static_assert(pypto::dist::kPolicyRoce == PYPTO_COMM_POLICY_ROCE, "ROCE policy bit drift");

namespace pypto::pld {
namespace {

constexpr uint32_t kNotifyNum = 3;       // notify slots per channel, same as DeepEP/HCCL
constexpr int32_t kCpuTimeoutSecs = 300; // channel-connect deadline
constexpr int32_t kChannelReady = 0;
constexpr int32_t kChannelConnecting = 1;
constexpr int32_t kChannelPollIntervalMs = 2;
constexpr int32_t kAcquirePollIntervalMs = 100;     // UB_MEM acquire retry interval
constexpr int32_t kDefaultConnectTimeoutSecs = 120; // HCCL_CONNECT_TIMEOUT default
constexpr int32_t kTriangleRankCount = 3;           // last three ranks form a triangle when nrank is odd
constexpr int32_t kSharedQueueEnabled = 1;
constexpr uint32_t kOneChannel = 1;
constexpr size_t kFailMessageBytes = 1024;
constexpr int64_t kMinRegionBytes = PYPTO_COMM_REGION_ALIGN; // engine write granularity

#ifdef BUILD_WITH_CANN
// ===========================================================================
// All real CANN-dependent implementations live under this guard. Without the
// CANN SDK the translation unit still compiles and uses the stub implementation
// at the file tail.
// ===========================================================================

[[noreturn]] void Fail(const char* file, int line, const char* fmt, ...)
{
    char message[kFailMessageBytes] = {0};
    va_list args;
    va_start(args, fmt);
    (void)vsnprintf(message, sizeof(message), fmt, args);
    va_end(args);
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + message);
}

#define PLD_CHECK(cond, ...)                       \
    do {                                           \
        if (!(cond)) {                             \
            Fail(__FILE__, __LINE__, __VA_ARGS__); \
        }                                          \
    } while (0)

// ---- PldWindow implementation (real CANN path) ----

bool IsSameEndpoint(const EndpointDesc& lhs, const EndpointDesc& rhs)
{
    return lhs.protocol == rhs.protocol && lhs.commAddr.type == rhs.commAddr.type &&
           std::memcmp(lhs.commAddr.raws, rhs.commAddr.raws, sizeof(lhs.commAddr.raws)) == 0 &&
           lhs.loc.locType == rhs.loc.locType && std::memcmp(lhs.loc.raws, rhs.loc.raws, sizeof(lhs.loc.raws)) == 0;
}

// HCCL_CONNECT_TIMEOUT = seconds; unset / invalid => kDefaultConnectTimeoutSecs.
int32_t ResolveConnectTimeoutSecs()
{
    const char* env = std::getenv("HCCL_CONNECT_TIMEOUT");
    if (env == nullptr || env[0] == '\0') {
        return kDefaultConnectTimeoutSecs;
    }
    char* end = nullptr;
    const long value = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || value <= 0 || value > std::numeric_limits<int32_t>::max()) {
        pypto::pld::LogWarn("ignore invalid HCCL_CONNECT_TIMEOUT=%s; fall back to %d s", env,
                            kDefaultConnectTimeoutSecs);
        return kDefaultConnectTimeoutSecs;
    }
    return static_cast<int32_t>(value);
}

// The vendor returns a library-managed list that repeated calls on the same comm may
// invalidate, so copy it out immediately and never free it.
std::vector<CommLink> GetPeerLinks(HcclComm comm, uint32_t netLayer, int32_t rank, int32_t peer)
{
    CommLink* links = nullptr;
    uint32_t numLinks = 0;
    auto ret = HcclRankGraphGetLinks(comm, netLayer, static_cast<uint32_t>(rank), static_cast<uint32_t>(peer), &links,
                                     &numLinks);
    PLD_CHECK(ret == HCCL_SUCCESS, "HcclRankGraphGetLinks(peer %d) failed, ret %d", peer, ret);
    return std::vector<CommLink>(links, links + numLinks);
}

std::vector<HcclChannelDesc> BuildPeerDescs(HcclComm comm, uint32_t netLayer, int32_t rank, int32_t nrank,
                                            CommProtocol protocol, const std::vector<HcclMemHandle>& memHandles)
{
    std::vector<HcclChannelDesc> descs;
    descs.reserve(static_cast<size_t>(nrank - 1));
    for (int32_t peer = 0; peer < nrank; ++peer) {
        if (peer == rank) {
            continue;
        }
        const auto links = GetPeerLinks(comm, netLayer, rank, peer);
        bool found = false;
        for (const auto& link : links) {
            if (link.linkAttr.linkProtocol != protocol) {
                continue;
            }
            HcclChannelDesc desc;
            HcclChannelDescInit(&desc, 1);
            desc.remoteRank = static_cast<uint32_t>(peer);
            desc.channelProtocol = protocol;
            desc.localEndpoint = link.srcEndpointDesc;
            desc.remoteEndpoint = link.dstEndpointDesc;
            desc.notifyNum = kNotifyNum;
            desc.memHandles = const_cast<HcclMemHandle*>(memHandles.data());
            desc.memHandleNum = static_cast<uint32_t>(memHandles.size());
            descs.push_back(desc);
            found = true;
            break;
        }
        PLD_CHECK(found, "no link to peer %d on net layer %u (protocol %d)", peer, netLayer,
                  static_cast<int32_t>(protocol));
    }
    return descs;
}

// True when all peers share one local UBC_CTP endpoint (DeepEP's topology). That is the
// only case where one jetty can reach every peer, so the write engine can give each AIV a
// private jetty. Otherwise every peer gets its own jetty on its own link endpoint and only
// that peer's issuer AIV may post.
bool AllPeersShareEndpoint(const std::vector<HcclChannelDesc>& peerDescs)
{
    if (peerDescs.empty()) {
        return false;
    }
    for (const auto& desc : peerDescs) {
        if (!IsSameEndpoint(desc.localEndpoint, peerDescs.front().localEndpoint)) {
            return false;
        }
    }
    return true;
}

struct ChannelPlan {
    int32_t remoteRank; // peer this channel connects to
    int32_t pairIdx;    // 0: peer channel; 1..E: extra channel on a pair/triangle edge
    int32_t jettyIdx;   // local jetty (owned by that AIV) carrying the channel
};

std::vector<int32_t> ExtraChannelPartners(int32_t rank, int32_t nrank)
{
    // Ordinary pairs: (0, 1), (2, 3), ...
    if ((nrank % 2 == 0) || rank < nrank - kTriangleRankCount) {
        return {rank ^ 1};
    }
    // the last three ranks connect to each other.
    if (rank == nrank - kTriangleRankCount) {
        return {nrank - 2, nrank - 1};
    } else if (rank == nrank - 2) {
        return {nrank - kTriangleRankCount, nrank - 1};
    } else {
        return {nrank - 2, nrank - kTriangleRankCount};
    }
}

// Per-peer mode: one channel per peer, and channel i owns jetty i. The vector order is
// also the device table order.
std::vector<ChannelPlan> PlanPerPeerChannels(int32_t rank, int32_t nrank)
{
    const int32_t numPeers = nrank - 1;
    std::vector<ChannelPlan> plans;
    plans.reserve(static_cast<size_t>(numPeers));
    int32_t peerIdx = 0;
    for (int32_t peer = 0; peer < nrank; ++peer) {
        if (peer != rank) {
            plans.push_back(ChannelPlan{peer, 0, peerIdx});
            ++peerIdx;
        }
    }
    return plans;
}

// Multi-issuer mode table layout, where E = max(0, numJetties - numPeers) jetties have no
// dedicated peer:
//   [0, numPeers)    one channel per peer (channel i instantiates jetty i % numJetties)
//   [numPeers, +E)   primary extra channel per extra jetty (device-indexed)
//   [numPeers+E, +E) secondary extras of a triangle rank (setup only, not indexed)
// Extra channel k rides jetty numPeers + k - 1. The vector order is also the device table
// order.
std::vector<ChannelPlan> PlanMultiIssuerChannels(int32_t rank, int32_t nrank, int32_t numJetties)
{
    const int32_t numPeers = nrank - 1;
    const int32_t numExtraJetties = std::max(int32_t{0}, numJetties - numPeers);

    std::vector<int32_t> extraPartners;
    if (numExtraJetties > 0) {
        extraPartners = ExtraChannelPartners(rank, nrank);
    }

    std::vector<ChannelPlan> plans;
    int32_t peerChannelIdx = 0;
    for (int32_t peer = 0; peer < nrank; ++peer) {
        if (peer != rank) {
            plans.push_back(ChannelPlan{peer, 0, peerChannelIdx % numJetties});
            ++peerChannelIdx;
        }
    }

    for (int32_t partner : extraPartners) {
        for (int32_t extraIdx = 0; extraIdx < numExtraJetties; ++extraIdx) {
            plans.push_back(ChannelPlan{partner, extraIdx + 1, numPeers + extraIdx});
        }
    }

    return plans;
}

std::vector<uint32_t> GetNetLayers(HcclComm comm)
{
    uint32_t* layers = nullptr;
    uint32_t numLayers = 0;
    auto ret = HcclRankGraphGetLayers(comm, &layers, &numLayers);
    PLD_CHECK(ret == HCCL_SUCCESS, "HcclRankGraphGetLayers failed, ret %d", ret);
    PLD_CHECK(numLayers > 0, "rank graph has no net layer");
    return std::vector<uint32_t>(layers, layers + numLayers);
}

// layer < 0 auto-selects (the top net layer); an explicit layer must exist in the rank graph.
uint32_t SelectNetLayer(HcclComm comm, int32_t layer)
{
    const auto layers = GetNetLayers(comm);
    if (layer < 0) {
        return layers.back();
    }
    PLD_CHECK(std::find(layers.begin(), layers.end(), static_cast<uint32_t>(layer)) != layers.end(),
              "net layer %d not in rank graph", layer);
    return static_cast<uint32_t>(layer);
}

void WaitChannelsReady(const std::vector<ChannelHandle>& channels)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kCpuTimeoutSecs);
    std::vector<int32_t> statuses(channels.size(), kChannelConnecting);
    while (true) {
        const auto ret = HcommChannelGetStatus(channels.data(), static_cast<uint32_t>(channels.size()),
                                               statuses.data());
        if (ret != static_cast<HcommResult>(HCCL_E_AGAIN)) {
            PLD_CHECK(ret == HCCL_SUCCESS, "HcommChannelGetStatus failed, ret %d", ret);
        }
        if (ret == HCCL_SUCCESS) {
            bool allReady = true;
            for (const auto status : statuses) {
                PLD_CHECK(status == kChannelReady || status == kChannelConnecting, "channel connect failed, status %d",
                          status);
                if (status != kChannelReady) {
                    allReady = false;
                }
            }
            if (allReady) {
                break;
            }
        }
        PLD_CHECK(std::chrono::steady_clock::now() < deadline, "channel connect timeout");
        std::this_thread::sleep_for(std::chrono::milliseconds(kChannelPollIntervalMs));
    }
}

} // namespace

class PldWindow {
public:
    struct MemoryRegion {
        std::string name;   // engine memTag (the caller-provided region name)
        int64_t ptr{};      // local base address
        int64_t size{};     // bytes; identical on every rank per name (validated at connect)
        int32_t protocol{}; // kPolicyUbMem | kPolicyUrma bitmask
        HcclMemHandle commHandle{nullptr};
        // Domain-pool payload already registered by an earlier window. Connect
        // copies adoptedPeers and reuses commHandle instead of HcclCommMemReg.
        bool payloadAdopted{false};
        std::vector<int64_t> adoptedPeers;
    };

    enum class State { Created, Connected, Closed };

    PldWindow(int32_t rank, int32_t nrank, std::string hcclGroupName, std::string name, int32_t layer);
    ~PldWindow();

    void RegisterMemory(int64_t tensorPtr, int64_t size, int32_t protocol);
    void AdoptPayload(int64_t tensorPtr, const int64_t* peerBases, void* memHandle);
    void ExportPayload(int64_t tensorPtr, int64_t* peerBases, void** memHandle) const;
    void SetJetties(int32_t jetties);
    void Connect();
    void Close();

    int64_t DataPtr() const { return reinterpret_cast<int64_t>(windowDevPtr_); }
    bool Connected() const { return state_ == State::Connected; }
    bool MultiIssuer() const { return multiIssuer_; }
    int32_t NumJetties() const { return numJetties_; }
    // Effective issuer count exposed on Info: multi-issuer uses resolved AIV cap;
    // per-peer uses one jetty/channel per remote rank.
    int32_t EffectiveNumJetties() const
    {
        return EffectiveJettyCount(multiIssuer_, numJetties_, channelHandles_.size());
    }

private:
    void AddRegion(int64_t tensorPtr, int64_t size, const std::string& regionName, int32_t protocol);
    void ResolveAndValidateComm();
    void InitLocalRegionBases();
    void ApplyAdoptedPeers();
    void RegisterAllRegionsOnComm();
    bool HasUrmaRegion() const;
    void LogConnected() const;
    void AcquireUlbmemChannels(); // resolve every peer's UB_MEM region bases (regionBases_)
    void ApplyPeerUbMemMappings(int32_t peer, ChannelHandle channel);
    void ResolveJettyCount();
    void AcquireJettyChannels(); // multi-issuer: per-AIV jetties; else one jetty per peer
    void AcquireSharedQueueChannels(const std::vector<HcclChannelDesc>& ubcDescs);
    void FillHostRegionEntries();
    void UploadRegionTable(pypto::dist::Window* window);
    void UploadChannelTable(pypto::dist::Window* window);
    void UploadWindowDescriptor(const pypto::dist::Window& window);
    void WriteDeviceWindow(); // fill region table + pypto::dist::Window and copy them to device
    void ReleaseConnection(); // free channels/endpoints/device tables; keeps state_ so Connect() can retry

    int32_t rank_;
    int32_t nrank_;
    std::string hcclGroupName_;
    std::string name_;
    State state_{State::Created};

    std::vector<MemoryRegion> regions_;             // regions_[0] = barrier; index == region id
    std::vector<std::vector<int64_t>> regionBases_; // [region][rank]; [r][rank_] = local base

    HcclComm comm_{nullptr};
    std::vector<ChannelHandle> ubmemChannels_; // UBMEM channel per peer, for teardown in Close()
    int32_t numJetties_{0};                    // one private jetty per AIV in multi-issuer mode
    int32_t requestedJetties_{0};              // 0: one per AIV; > 0: cap (1 = one channel per peer)
    bool multiIssuer_{false};                  // one local endpoint covers every peer
    std::vector<ChannelHandle> channelHandles_;
    std::vector<std::string> channelNames_;               // HCOMM shallow-copies the pointer; keep alive
    std::vector<pypto::dist::RegionEntry> regionEntries_; // host copy of the region table
    void* windowDevPtr_{nullptr};                         // device copy of the pypto::dist::Window descriptor
    void* regionTableDevPtr_{nullptr};                    // device copy of RegionEntry[num_regions]
    void* channelTableDevPtr_{nullptr};                   // device copy of the channel table (Window::channel_ptrs)
    void* barrierBuf_{nullptr};                           // barrier region
    int32_t netLayer_{-1};                                // requested layer at create; resolved at connect
};

PldWindow::PldWindow(int32_t rank, int32_t nrank, std::string hcclGroupName, std::string name, int32_t layer)
    : rank_(rank), nrank_(nrank), hcclGroupName_(std::move(hcclGroupName)), name_(std::move(name)), netLayer_(layer)
{
    // The barrier zeroing below is a synchronous device call; keep it legal under capture.
    CaptureModeRelaxGuard captureGuard;
    PLD_CHECK(nrank > 1 && rank >= 0 && rank < nrank, "invalid rank/nrank: rank=%d nrank=%d", rank, nrank);
    PLD_CHECK(nrank <= pypto::dist::kNumMaxRanks, "nrank %d exceeds supported max %d (region table size)", nrank,
              pypto::dist::kNumMaxRanks);

    constexpr int64_t kBarrierBytes = pypto::dist::kL2CacheLineSize;
    PLD_CHECK(aclrtMalloc(&barrierBuf_, kBarrierBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
              "barrier region allocation failed");
    // The constructor can throw below; do not leak the barrier buffer in that case.
    try {
        PLD_CHECK(aclrtMemset(barrierBuf_, kBarrierBytes, 0, kBarrierBytes) == ACL_SUCCESS,
                  "barrier region zeroing failed");
        AddRegion(reinterpret_cast<int64_t>(barrierBuf_), kBarrierBytes,
                  (name_.empty() ? hcclGroupName_ : name_) + "_barrier", pypto::dist::kPolicyUbMem);
    } catch (...) {
        (void)aclrtFree(barrierBuf_);
        barrierBuf_ = nullptr;
        throw;
    }
    pypto::pld::LogDebug("create name=%s rank=%d/%d layer=%d barrier=%p",
                         (name_.empty() ? hcclGroupName_ : name_).c_str(), rank_, nrank_, netLayer_, barrierBuf_);
}

PldWindow::~PldWindow()
{
    try {
        Close();
    } catch (...) {
    }
}

void PldWindow::RegisterMemory(int64_t tensorPtr, int64_t size, int32_t protocol)
{
    // Same tag scheme as the JIT path: region 0 is the barrier, user regions follow in
    // registration order. Deriving the tag removes the "names must match on every rank"
    // convention and keeps two windows on one comm from registering duplicate tags.
    const std::string regionName = (name_.empty() ? hcclGroupName_ : name_) + "_mem" +
                                   std::to_string(regions_.size() - 1);
    AddRegion(tensorPtr, size, regionName, protocol);
}

void PldWindow::AdoptPayload(int64_t tensorPtr, const int64_t* peerBases, void* memHandle)
{
    MemoryRegion* matched = nullptr;
    for (auto& reg : regions_) {
        if (reg.ptr != tensorPtr) {
            continue;
        }
        PLD_CHECK(matched == nullptr, "adopt_payload pointer matches more than one region");
        matched = &reg;
    }
    PLD_CHECK(matched != nullptr, "adopt_payload region not registered");
    PLD_CHECK(!matched->payloadAdopted, "payload region already adopted");
    PLD_CHECK(peerBases[rank_] == tensorPtr, "adopt_payload local base does not match this rank's pool");
    matched->payloadAdopted = true;
    matched->commHandle = static_cast<HcclMemHandle>(memHandle);
    matched->adoptedPeers.assign(peerBases, peerBases + nrank_);
}

void PldWindow::ExportPayload(int64_t tensorPtr, int64_t* peerBases, void** memHandle) const
{
    for (size_t id = 0; id < regions_.size(); ++id) {
        const auto& reg = regions_[id];
        if (reg.ptr != tensorPtr) {
            continue;
        }
        // Connect already required a registered handle and a complete peer table.
        PLD_CHECK(!reg.payloadAdopted, "refusing to publish an adopted payload as the pool source");
        PLD_CHECK(reg.commHandle != nullptr, "payload region '%s' has no mem handle", reg.name.c_str());
        for (int32_t rank = 0; rank < nrank_; ++rank) {
            peerBases[rank] = regionBases_[id][rank];
        }
        *memHandle = reg.commHandle;
        return;
    }
    PLD_CHECK(false, "export_payload region not found");
}

void PldWindow::SetJetties(int32_t jetties)
{
    PLD_CHECK(state_ == State::Created, "set_jetties is only allowed before connect()");
    requestedJetties_ = jetties;
}

void PldWindow::AddRegion(int64_t tensorPtr, int64_t size, const std::string& regionName, int32_t protocol)
{
    PLD_CHECK(state_ == State::Created, "register_memory is only allowed before connect()");
    PLD_CHECK((protocol & pypto::dist::kPolicyRoce) == 0,
              "region '%s' requests ROCE (%d), which the standalone pld window does not support", regionName.c_str(),
              pypto::dist::kPolicyRoce);
    PLD_CHECK(protocol != 0 && (protocol & ~(pypto::dist::kPolicyUbMem | pypto::dist::kPolicyUrma)) == 0,
              "region '%s' has invalid protocol mask %d (expected UB_MEM (%d), URMA (%d), or both (%d))",
              regionName.c_str(), protocol, pypto::dist::kPolicyUbMem, pypto::dist::kPolicyUrma,
              pypto::dist::kPolicyUbMem | pypto::dist::kPolicyUrma);
    PLD_CHECK(tensorPtr != 0, "region '%s' pointer is null", regionName.c_str());
    PLD_CHECK(size > 0 && size % kMinRegionBytes == 0, "region '%s' size %lld must be positive and a multiple of %lld",
              regionName.c_str(), static_cast<long long>(size), static_cast<long long>(kMinRegionBytes));
    for (const auto& reg : regions_) {
        PLD_CHECK(reg.name != regionName, "region '%s' already registered on this window", regionName.c_str());
    }

    MemoryRegion reg;
    reg.name = regionName;
    reg.ptr = tensorPtr;
    reg.size = size;
    reg.protocol = protocol;
    regions_.push_back(std::move(reg));
    pypto::pld::LogDebug("region add name=%s rank=%d id=%zu ptr=%#llx size=%lld protocol=%d", regionName.c_str(), rank_,
                         regions_.size() - 1, static_cast<unsigned long long>(tensorPtr), static_cast<long long>(size),
                         protocol);
}

void PldWindow::ResolveAndValidateComm()
{
    auto ret = HcclCommGetHandleWithName(hcclGroupName_.c_str(), &comm_);
    PLD_CHECK(ret == HCCL_SUCCESS, "HcclCommGetHandleWithName(%s) failed, ret %d", hcclGroupName_.c_str(), ret);
    PLD_CHECK(comm_ != nullptr, "HCCL comm of group %s unavailable (libhccl not loaded or no such comm)",
              hcclGroupName_.c_str());

    // The ABI takes rank/nrank from the caller and sizes every collective buffer with them;
    // an inconsistent value would make peers read/write outside the exchanged buffer.
    uint32_t commRank = 0;
    uint32_t commRankSize = 0;
    ret = HcclGetRankId(comm_, &commRank);
    PLD_CHECK(ret == HCCL_SUCCESS, "HcclGetRankId(%s) failed, ret %d", hcclGroupName_.c_str(), ret);
    ret = HcclGetRankSize(comm_, &commRankSize);
    PLD_CHECK(ret == HCCL_SUCCESS, "HcclGetRankSize(%s) failed, ret %d", hcclGroupName_.c_str(), ret);
    PLD_CHECK(commRank == static_cast<uint32_t>(rank_) && commRankSize == static_cast<uint32_t>(nrank_),
              "rank %d/%d does not match HCCL comm %s (%u/%u)", rank_, nrank_, hcclGroupName_.c_str(), commRank,
              commRankSize);
    netLayer_ = static_cast<int32_t>(SelectNetLayer(comm_, netLayer_));
    pypto::pld::LogDebug("comm resolved group=%s rank=%d/%d layer=%d", hcclGroupName_.c_str(), rank_, nrank_,
                         netLayer_);
}

void PldWindow::InitLocalRegionBases()
{
    regionBases_.assign(regions_.size(), std::vector<int64_t>(static_cast<size_t>(nrank_), 0));
    for (size_t id = 0; id < regions_.size(); ++id) {
        regionBases_[id][rank_] = regions_[id].ptr;
    }
}

void PldWindow::RegisterAllRegionsOnComm()
{
    // Register every region on the comm (match WindowContext): UB_MEM channels
    // exchange the UB_MEM subset; jetty channels exchange the URMA subset.
    for (auto& reg : regions_) {
        if (reg.payloadAdopted) {
            continue;
        }
        CommMem mem{};
        mem.type = COMM_MEM_TYPE_DEVICE;
        mem.addr = reinterpret_cast<void*>(reg.ptr);
        mem.size = static_cast<uint64_t>(reg.size);
        const auto ret = HcclCommMemReg(comm_, reg.name.c_str(), &mem, &reg.commHandle);
        PLD_CHECK(ret == HCCL_SUCCESS, "HcclCommMemReg(%s) failed, ret %d", reg.name.c_str(), ret);
    }
}

void PldWindow::ApplyAdoptedPeers()
{
    for (size_t id = 0; id < regions_.size(); ++id) {
        const auto& reg = regions_[id];
        if (!reg.payloadAdopted) {
            continue;
        }
        for (int32_t rank = 0; rank < nrank_; ++rank) {
            regionBases_[id][rank] = reg.adoptedPeers[rank];
        }
    }
}

bool PldWindow::HasUrmaRegion() const
{
    return std::any_of(regions_.begin(), regions_.end(),
                       [](const MemoryRegion& reg) { return (reg.protocol & pypto::dist::kPolicyUrma) != 0; });
}

void PldWindow::LogConnected() const
{
    pypto::pld::LogInfo("connected name=%s rank=%d/%d regions=%zu jetties=%zu channels=%zu mode=%s",
                        (name_.empty() ? hcclGroupName_ : name_).c_str(), rank_, nrank_, regions_.size(),
                        static_cast<size_t>(multiIssuer_ ? numJetties_ : static_cast<int32_t>(channelHandles_.size())),
                        channelHandles_.size(), multiIssuer_ ? "multi-issuer" : "per-endpoint");
}

void PldWindow::Connect()
{
    CaptureModeRelaxGuard captureGuard;
    PLD_CHECK(state_ == State::Created, "connect() called on an already-connected or closed window");
    pypto::pld::LogInfo("connect begin name=%s rank=%d/%d regions=%zu layer=%d",
                        (name_.empty() ? hcclGroupName_ : name_).c_str(), rank_, nrank_, regions_.size(), netLayer_);

    ResolveAndValidateComm();
    InitLocalRegionBases();
    RegisterAllRegionsOnComm();
    ApplyAdoptedPeers();

    // Mirror the JIT path: a window without a URMA-plane region never resolves a channel on
    // device, so its jetty setup is skipped rather than consuming channel/notify quota.
    const bool hasUrmaRegion = HasUrmaRegion();
    try {
        AcquireUlbmemChannels();
        if (hasUrmaRegion) {
            AcquireJettyChannels();
            WaitChannelsReady(channelHandles_);
        }
        WriteDeviceWindow();
    } catch (...) {
        // Every Acquire* step may have created channels/endpoints before failing; release
        // them so a retry of Connect() starts from a clean state instead of leaking.
        ReleaseConnection();
        throw;
    }
    state_ = State::Connected;
    LogConnected();
}

void PldWindow::ApplyPeerUbMemMappings(int32_t peer, ChannelHandle channel)
{
    uint32_t numMems = 0;
    CommMem* remoteMems = nullptr;
    char** memTags = nullptr;
    const auto memRet = HcclChannelGetRemoteMems(comm_, channel, &numMems, &remoteMems, &memTags);
    PLD_CHECK(memRet == HCCL_SUCCESS, "HcclChannelGetRemoteMems(peer %d) failed, ret %d", peer, memRet);

    // Region names are the engine memTags: match each local UB_MEM region by name.
    std::unordered_map<std::string, const CommMem*> peerRegions;
    for (uint32_t m = 0; m < numMems; ++m) {
        if (memTags == nullptr || memTags[m] == nullptr) {
            continue;
        }
        peerRegions.emplace(memTags[m], &remoteMems[m]);
    }

    // Every local region must exist on the peer with the same size.
    for (size_t id = 0; id < regions_.size(); ++id) {
        const auto& reg = regions_[id];
        if (reg.payloadAdopted || (reg.protocol & pypto::dist::kPolicyUbMem) == 0) {
            continue;
        }
        const auto it = peerRegions.find(reg.name);
        PLD_CHECK(it != peerRegions.end(), "peer %d did not register region '%s'", peer, reg.name.c_str());
        PLD_CHECK(it->second->size == static_cast<uint64_t>(reg.size),
                  "region '%s' size mismatch with peer %d: local %lld, remote %llu", reg.name.c_str(), peer,
                  static_cast<long long>(reg.size), static_cast<unsigned long long>(it->second->size));
        regionBases_[id][peer] = reinterpret_cast<int64_t>(it->second->addr);
    }
}

void PldWindow::AcquireUlbmemChannels()
{
    std::vector<HcclMemHandle> handles;
    for (const auto& reg : regions_) {
        // Adopted payload addresses are already in regionBases_. Exchanging them
        // again would look up this window's tag, which was never registered.
        if ((reg.protocol & pypto::dist::kPolicyUbMem) != 0 && !reg.payloadAdopted) {
            handles.push_back(reg.commHandle);
        }
    }
    auto descs = BuildPeerDescs(comm_, static_cast<uint32_t>(netLayer_), rank_, nrank_, COMM_PROTOCOL_UB_MEM, handles);
    std::vector<ChannelHandle> channels(descs.size(), 0);
    const auto acquireStart = std::chrono::steady_clock::now();
    const int32_t timeoutSecs = ResolveConnectTimeoutSecs();
    pypto::pld::LogDebug("acquire UB_MEM begin name=%s rank=%d peers=%zu mem_handles=%zu timeout=%d s",
                         (name_.empty() ? hcclGroupName_ : name_).c_str(), rank_, descs.size(), handles.size(),
                         timeoutSecs);
    // Ranks may enter Connect hundreds of milliseconds apart (pool setup, process start), and
    // the channel handshake reports E_PARA until every peer is in it. The rendezvous cannot be
    // done with a classic HCCL op here: HcclAllGather would collide with the AICPU-expansion
    // context torch already registered on this comm, and torch's NPUQueue turns that into a
    // CAN_EXIT that kills its task-queue thread. Retry the acquire instead of failing the window.
    HcclResult ret = HCCL_SUCCESS;
    auto discardFailedChannels = [this, &channels, &descs, &ret]() {
        // A failed acquire may still write partial handles. Compact only those handles for
        // teardown, then restore the zeroed output slots before the next attempt.
        const auto nonZeroEnd = std::remove(channels.begin(), channels.end(), ChannelHandle{0});
        const auto count = static_cast<uint32_t>(std::distance(channels.begin(), nonZeroEnd));
        if (count == 0) {
            return;
        }
        pypto::pld::LogDebug("acquire UB_MEM partial cleanup name=%s rank=%d channels=%u acquire_ret=%d",
                             (name_.empty() ? hcclGroupName_ : name_).c_str(), rank_, count, static_cast<int32_t>(ret));
        const auto destroyRet = HcommChannelDestroy(channels.data(), count);
        PLD_CHECK(destroyRet == HCCL_SUCCESS, "HcommChannelDestroy(UB_MEM partial) failed, ret %d", destroyRet);
        channels.assign(descs.size(), 0);
    };
    const auto deadline = acquireStart + std::chrono::seconds(timeoutSecs);
    int32_t attempt = 0;
    for (;;) {
        discardFailedChannels();
        ret = HcclChannelAcquire(comm_, COMM_ENGINE_AIV, descs.data(), static_cast<uint32_t>(descs.size()),
                                 channels.data());
        if (ret == HCCL_SUCCESS) {
            break;
        }
        if (ret != HCCL_E_PARA || std::chrono::steady_clock::now() >= deadline) {
            break;
        }
        if (attempt % 20 == 0) {
            pypto::pld::LogWarn("HcclChannelAcquire(UB_MEM) ret %d, retrying (attempt %d)", static_cast<int32_t>(ret),
                                attempt + 1);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(kAcquirePollIntervalMs));
        ++attempt;
    }
    if (ret != HCCL_SUCCESS) {
        discardFailedChannels();
    }
    PLD_CHECK(ret == HCCL_SUCCESS, "HcclChannelAcquire(UB_MEM) failed, ret %d", ret);
    const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                                                 acquireStart)
                               .count();
    pypto::pld::LogInfo("acquire UB_MEM ready name=%s rank=%d channels=%zu attempts=%d elapsed_ms=%lld",
                        (name_.empty() ? hcclGroupName_ : name_).c_str(), rank_, channels.size(), attempt + 1,
                        static_cast<long long>(elapsedMs));

    ubmemChannels_ = std::move(channels); // retained for teardown in Close()
    for (size_t i = 0; i < ubmemChannels_.size(); ++i) {
        ApplyPeerUbMemMappings(static_cast<int32_t>(descs[i].remoteRank), ubmemChannels_[i]);
    }
}

void PldWindow::ResolveJettyCount()
{
    int32_t deviceId = -1;
    int64_t aivNum = 0;
    PLD_CHECK(aclrtGetDevice(&deviceId) == ACL_SUCCESS && deviceId >= 0, "get current device failed");
    PLD_CHECK(
        aclrtGetDeviceInfo(static_cast<uint32_t>(deviceId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &aivNum) == ACL_SUCCESS &&
            aivNum > 0,
        "query vector core count of device %d failed", deviceId);
    // one jetty per AIV unless the caller capped it
    numJetties_ = requestedJetties_ > 0 ? std::min<int64_t>(requestedJetties_, aivNum) : aivNum;
}

void PldWindow::AcquireSharedQueueChannels(const std::vector<HcclChannelDesc>& ubcDescs)
{
    const auto plans = multiIssuer_ ? PlanMultiIssuerChannels(rank_, nrank_, numJetties_) :
                                      PlanPerPeerChannels(rank_, nrank_);
    const auto numChannels = static_cast<int32_t>(plans.size());

    HcclChannelConfig config = nullptr;
    auto ret = HcclChannelConfigCreate(&config);
    PLD_CHECK(ret == HCCL_SUCCESS, "HcclChannelConfigCreate failed, ret %d", ret);
    // PLD_CHECK throws; the guard destroys the config on every exit path.
    struct ChannelConfigGuard {
        HcclChannelConfig& config;
        ~ChannelConfigGuard()
        {
            if (config != nullptr) {
                (void)HcclChannelConfigDestroy(config);
            }
        }
    } configGuard{config};
    ret = HcclChannelConfigSetInt(config, HCCL_CHANNEL_CONFIG_TYPE_IS_SHARED_QUEUE, kSharedQueueEnabled);
    PLD_CHECK(ret == HCCL_SUCCESS, "HcclChannelConfigSetInt(IS_SHARED_QUEUE) failed, ret %d", ret);

    const auto windowName = name_.empty() ? hcclGroupName_ : name_;
    channelHandles_.assign(static_cast<size_t>(numChannels), 0);
    channelNames_.resize(static_cast<size_t>(numChannels));
    for (int32_t channelIdx = 0; channelIdx < numChannels; ++channelIdx) {
        const auto& plan = plans[channelIdx];
        const auto peerIdx = plan.remoteRank < rank_ ? plan.remoteRank : plan.remoteRank - 1;
        // The tag demultiplexes the shared-queue listener and must match on both ends.
        auto& name = channelNames_[channelIdx];
        name = windowName + "/" + std::to_string(plan.jettyIdx);
        PLD_CHECK(name.size() <= HCOMM_CHANNEL_NAME_MAX_LEN, "channel name exceeds HCOMM_CHANNEL_NAME_MAX_LEN");
        ret = HcclChannelConfigSetStr(config, HCCL_CHANNEL_CONFIG_TYPE_SHARED_QUEUE_TAG, name.c_str());
        PLD_CHECK(ret == HCCL_SUCCESS, "HcclChannelConfigSetStr(%s) failed, ret %d", name.c_str(), ret);
        HcclChannelDesc desc = ubcDescs[peerIdx];
        desc.notifyNum = kNotifyNum;
        ret = HcclChannelAcquireWithConfig(comm_, COMM_ENGINE_AIV, &desc, kOneChannel, config,
                                           &channelHandles_[channelIdx]);
        PLD_CHECK(ret == HCCL_SUCCESS, "HcclChannelAcquireWithConfig(%s) failed, ret %d", name.c_str(), ret);
    }
    ret = HcclChannelConfigDestroy(config);
    config = nullptr; // destroy consumes the config; do not let the guard destroy it again
    PLD_CHECK(ret == HCCL_SUCCESS, "HcclChannelConfigDestroy failed, ret %d", ret);
    pypto::pld::LogDebug("shared queue channels ready name=%s rank=%d mode=%s channels=%d jetties=%d",
                         windowName.c_str(), rank_, multiIssuer_ ? "multi-issuer" : "per-endpoint", numChannels,
                         numJetties_);
}

void PldWindow::AcquireJettyChannels()
{
    ResolveJettyCount();

    std::vector<HcclMemHandle> commHandles;
    for (const auto& reg : regions_) {
        if ((reg.protocol & pypto::dist::kPolicyUrma) != 0) {
            commHandles.push_back(reg.commHandle);
        }
    }

    auto ubcDescs = BuildPeerDescs(comm_, static_cast<uint32_t>(netLayer_), rank_, nrank_, COMM_PROTOCOL_UBC_CTP,
                                   commHandles);
    multiIssuer_ = AllPeersShareEndpoint(ubcDescs);
    // Channels are acquired from the comm topology (same as the pypto JIT path), so no private
    // endpoint is created and no listen port is exchanged.
    AcquireSharedQueueChannels(ubcDescs);
}

void PldWindow::FillHostRegionEntries()
{
    regionEntries_.assign(regions_.size(), pypto::dist::RegionEntry{});
    for (size_t id = 0; id < regions_.size(); ++id) {
        auto& entry = regionEntries_[id];
        const auto& reg = regions_[id];
        entry.size = reg.size;
        // [rank] is the local base for every region, so region_of_ptr resolves a local
        // pointer on any plane; the remaining entries are UB_MEM peer mappings only.
        entry.remote_ptrs[rank_] = regionBases_[id][rank_];
        if ((reg.protocol & pypto::dist::kPolicyUbMem) != 0) {
            for (int32_t r = 0; r < nrank_; ++r) {
                PLD_CHECK(regionBases_[id][r] != 0, "region '%s' base of rank %d unresolved", reg.name.c_str(), r);
                entry.remote_ptrs[r] = regionBases_[id][r];
            }
        }
    }
}

void PldWindow::UploadRegionTable(pypto::dist::Window* window)
{
    const auto regionBytes = regionEntries_.size() * sizeof(pypto::dist::RegionEntry);
    PLD_CHECK(aclrtMalloc(&regionTableDevPtr_, regionBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
              "alloc region table of %zu bytes failed", regionBytes);
    PLD_CHECK(aclrtMemcpy(regionTableDevPtr_, regionBytes, regionEntries_.data(), regionBytes,
                          ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
              "copy region table failed");
    window->region_table = reinterpret_cast<int64_t>(regionTableDevPtr_);
}

void PldWindow::UploadChannelTable(pypto::dist::Window* window)
{
    // Empty without a URMA region: device sees channel_ptrs == 0 and never touches the table.
    const auto tableBytes = channelHandles_.size() * sizeof(ChannelHandle);
    if (tableBytes == 0) {
        return;
    }
    PLD_CHECK(aclrtMalloc(&channelTableDevPtr_, tableBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
              "alloc channel table of %zu bytes failed", tableBytes);
    PLD_CHECK(aclrtMemcpy(channelTableDevPtr_, tableBytes, channelHandles_.data(), tableBytes,
                          ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
              "copy channel table failed");
    window->channel_ptrs = reinterpret_cast<int64_t>(channelTableDevPtr_);
}

void PldWindow::UploadWindowDescriptor(const pypto::dist::Window& window)
{
    PLD_CHECK(aclrtMalloc(&windowDevPtr_, sizeof(window), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
              "alloc window descriptor failed");
    PLD_CHECK(
        aclrtMemcpy(windowDevPtr_, sizeof(window), &window, sizeof(window), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
        "copy window descriptor failed");
}

void PldWindow::WriteDeviceWindow()
{
    pypto::dist::Window window{};
    window.rank = rank_;
    window.nrank = nrank_;
    // Multi-issuer secondary extras are setup-only; expose only the indexable prefix.
    window.num_channels = EffectiveNumJetties();
    window.num_regions = static_cast<int32_t>(regions_.size());

    FillHostRegionEntries();
    UploadRegionTable(&window);
    UploadChannelTable(&window);
    UploadWindowDescriptor(window);
    pypto::pld::LogDebug("device window ready name=%s rank=%d desc=%p region_table=%p channel_table=%p regions=%zu",
                         (name_.empty() ? hcclGroupName_ : name_).c_str(), rank_, windowDevPtr_, regionTableDevPtr_,
                         channelTableDevPtr_, regions_.size());
}

void PldWindow::ReleaseConnection()
{
    // aclrtFree / HcommChannelDestroy are synchronous. Connect already holds a guard;
    // Close() and a direct teardown still need one of their own.
    CaptureModeRelaxGuard captureGuard;
    const auto windowName = name_.empty() ? hcclGroupName_ : name_;
    pypto::pld::LogDebug("release name=%s rank=%d desc=%p region_table=%p channel_table=%p channels=%zu ubmem=%zu",
                         windowName.c_str(), rank_, windowDevPtr_, regionTableDevPtr_, channelTableDevPtr_,
                         channelHandles_.size(), ubmemChannels_.size());
    if (windowDevPtr_ != nullptr) {
        (void)aclrtFree(windowDevPtr_);
        windowDevPtr_ = nullptr;
    }
    if (regionTableDevPtr_ != nullptr) {
        (void)aclrtFree(regionTableDevPtr_);
        regionTableDevPtr_ = nullptr;
    }
    if (channelTableDevPtr_ != nullptr) {
        (void)aclrtFree(channelTableDevPtr_);
        channelTableDevPtr_ = nullptr;
    }
    if (!channelHandles_.empty()) {
        auto ret = HcommChannelDestroy(channelHandles_.data(), static_cast<uint32_t>(channelHandles_.size()));
        if (ret != HCCL_SUCCESS) {
            pypto::pld::LogWarn("%s: HcommChannelDestroy failed, ret %d", windowName.c_str(), ret);
        }
        channelHandles_.clear();
    }
    if (!ubmemChannels_.empty()) {
        auto ret = HcommChannelDestroy(ubmemChannels_.data(), static_cast<uint32_t>(ubmemChannels_.size()));
        if (ret != HCCL_SUCCESS) {
            pypto::pld::LogWarn("%s: HcommChannelDestroy(UB_MEM) failed, ret %d", windowName.c_str(), ret);
        }
        ubmemChannels_.clear();
    }
    // The comm-level HcclCommMemReg handles have no unreg wrapper in the vendor API; they
    // are released with the comm itself.
}

void PldWindow::Close()
{
    if (state_ == State::Closed) {
        return;
    }
    CaptureModeRelaxGuard captureGuard;
    state_ = State::Closed;
    ReleaseConnection();
    if (barrierBuf_ != nullptr) {
        (void)aclrtFree(barrierBuf_);
        barrierBuf_ = nullptr;
    }
}

} // namespace pypto::pld

namespace {
using pypto::pld::PldWindow;
} // namespace

extern "C" {

PYPTO_COMM_HIDDEN void* PyptoCommWindowCreate(int32_t rank, int32_t nrank, const char* hcclGroupName, const char* name,
                                              int32_t layer)
{
    if (hcclGroupName == nullptr || hcclGroupName[0] == '\0') {
        return nullptr;
    }
    try {
        return new PldWindow(rank, nrank, hcclGroupName, name == nullptr ? "" : name, layer);
    } catch (const std::exception& e) {
        pypto::pld::LogError("create failed: %s", e.what());
        return nullptr;
    } catch (...) {
        pypto::pld::LogError("create failed: unknown exception");
        return nullptr;
    }
}

PYPTO_COMM_HIDDEN int32_t PyptoCommWindowSetJetties(void* handle, int32_t jetties)
{
    if (handle == nullptr) {
        return kInternalError;
    }
    try {
        static_cast<PldWindow*>(handle)->SetJetties(jetties);
        return 0;
    } catch (const std::exception& e) {
        pypto::pld::LogError("set_jetties failed: %s", e.what());
        return kInternalError;
    } catch (...) {
        pypto::pld::LogError("set_jetties failed: unknown exception");
        return kInternalError;
    }
}

PYPTO_COMM_HIDDEN int32_t PyptoCommWindowRegister(void* handle, int64_t tensorPtr, int64_t size, int32_t protocol)
{
    if (handle == nullptr) {
        return kInternalError;
    }
    try {
        static_cast<PldWindow*>(handle)->RegisterMemory(tensorPtr, size, protocol);
        return 0;
    } catch (const std::exception& e) {
        pypto::pld::LogError("register failed: %s", e.what());
        return kInternalError;
    } catch (...) {
        pypto::pld::LogError("register failed: unknown exception");
        return kInternalError;
    }
}

PYPTO_COMM_HIDDEN int32_t PyptoCommWindowConnect(void* handle)
{
    if (handle == nullptr) {
        return kInternalError;
    }
    try {
        static_cast<PldWindow*>(handle)->Connect();
        return 0;
    } catch (const std::exception& e) {
        pypto::pld::LogError("connect failed: %s", e.what());
        return kInternalError;
    } catch (...) {
        pypto::pld::LogError("connect failed: unknown exception");
        return kInternalError;
    }
}

PYPTO_COMM_HIDDEN int64_t PyptoCommWindowDataPtr(void* handle)
{
    return handle == nullptr ? 0 : static_cast<PldWindow*>(handle)->DataPtr();
}

PYPTO_COMM_HIDDEN int32_t PyptoCommWindowGetJettyInfo(void* handle, int32_t* jettyMode, int32_t* numJetties)
{
    if (handle == nullptr || jettyMode == nullptr || numJetties == nullptr) {
        return kInternalError;
    }
    auto* win = static_cast<PldWindow*>(handle);
    *jettyMode = win->MultiIssuer() ? PYPTO_COMM_JETTY_MODE_MULTI_ISSUER : PYPTO_COMM_JETTY_MODE_PER_PEER;
    *numJetties = win->EffectiveNumJetties();
    return 0;
}

PYPTO_COMM_HIDDEN int32_t PyptoCommWindowAdoptPayload(void* handle, int64_t ptr, const int64_t* peerBases,
                                                      void* memHandle)
{
    if (handle == nullptr) {
        return kInternalError;
    }
    try {
        static_cast<PldWindow*>(handle)->AdoptPayload(ptr, peerBases, memHandle);
        return 0;
    } catch (const std::exception& e) {
        pypto::pld::LogError("adopt_payload failed: %s", e.what());
        return kInternalError;
    } catch (...) {
        pypto::pld::LogError("adopt_payload failed: unknown exception");
        return kInternalError;
    }
}

PYPTO_COMM_HIDDEN int32_t PyptoCommWindowExportPayload(void* handle, int64_t ptr, int64_t* peerBases, void** memHandle)
{
    if (handle == nullptr) {
        return kInternalError;
    }
    try {
        static_cast<PldWindow*>(handle)->ExportPayload(ptr, peerBases, memHandle);
        return 0;
    } catch (const std::exception& e) {
        pypto::pld::LogError("export_payload failed: %s", e.what());
        return kInternalError;
    } catch (...) {
        pypto::pld::LogError("export_payload failed: unknown exception");
        return kInternalError;
    }
}

PYPTO_COMM_HIDDEN void PyptoCommWindowDestroy(void* handle)
{
    if (handle == nullptr) {
        return;
    }
    auto* win = static_cast<PldWindow*>(handle);
    try {
        win->Close();
    } catch (...) {
    }
    delete win;
}

} // extern "C"

#else // !BUILD_WITH_CANN
// ===========================================================================
// Mock internal C ABI: BUILD_WITH_CANN=OFF. The manager layer must still link
// these symbols so unit tests can exercise Registry + window lifecycle end to
// end. Each function returns a plausible success value that keeps the manager
// code path alive; only real CANN device calls (inside PldWindow::Open) do
// anything useful and they are compiled out in this branch.
// ===========================================================================

} // anonymous namespace
} // namespace pypto::pld

// Counter for generating unique pseudo-handles in stub builds. Placed at
// global scope so the extern "C" block below sees it (anonymous namespace
// symbols are invisible across namespace boundaries).
static std::atomic<int64_t> gMockWindowCounter{0};

extern "C" {

PYPTO_COMM_HIDDEN void* PyptoCommWindowCreate(int32_t rank, int32_t nrank, const char* hcclGroupName, const char* name,
                                              int32_t layer)
{
    (void)rank;
    (void)nrank;
    (void)hcclGroupName;
    (void)name;
    (void)layer;
    // Return a non-null pseudo-handle so the manager can proceed with its
    // Register / Connect flow. The manager never dereferences this pointer.
    return reinterpret_cast<void*>(gMockWindowCounter.fetch_add(1) + 1);
}

PYPTO_COMM_HIDDEN int32_t PyptoCommWindowSetJetties(void* handle, int32_t jetties)
{
    (void)handle;
    (void)jetties;
    return 0; // success
}

PYPTO_COMM_HIDDEN int32_t PyptoCommWindowRegister(void* handle, int64_t tensorPtr, int64_t size, int32_t protocol)
{
    (void)handle;
    (void)tensorPtr;
    (void)size;
    (void)protocol;
    return 0; // success — manager validates sizes on its own
}

PYPTO_COMM_HIDDEN int32_t PyptoCommWindowConnect(void* handle)
{
    (void)handle;
    return 0; // success — manager never inspects channel results in stub mode
}

PYPTO_COMM_HIDDEN int64_t PyptoCommWindowDataPtr(void* handle)
{
    (void)handle;
    // The manager only stores this; consumers dereference it only on real builds.
    return 0;
}

PYPTO_COMM_HIDDEN int32_t PyptoCommWindowGetJettyInfo(void* handle, int32_t* jettyMode, int32_t* numJetties)
{
    (void)handle;
    if (jettyMode != nullptr) {
        *jettyMode = PYPTO_COMM_JETTY_MODE_PER_PEER;
    }
    if (numJetties != nullptr) {
        *numJetties = 1;
    }
    return 0; // success
}

PYPTO_COMM_HIDDEN int32_t PyptoCommWindowAdoptPayload(void* handle, int64_t ptr, const int64_t* peerBases,
                                                      void* memHandle)
{
    (void)handle;
    (void)ptr;
    (void)peerBases;
    (void)memHandle;
    return 0; // success
}

PYPTO_COMM_HIDDEN int32_t PyptoCommWindowExportPayload(void* handle, int64_t ptr, int64_t* peerBases, void** memHandle)
{
    (void)handle;
    (void)ptr;
    (void)peerBases;
    if (memHandle != nullptr) {
        *memHandle = nullptr;
    }
    return 0; // success
}

PYPTO_COMM_HIDDEN void PyptoCommWindowDestroy(void* handle) { (void)handle; }

} // extern "C"

#endif // BUILD_WITH_CANN
