/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details.
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "window_context.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cstring>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "adapter/api/acl_api.h"
#include "adapter/api/acl_mode_guard.h"
#include "adapter/api/hcomm_api.h"
#include "tilefwk/distribute_context.h"
#include "tilefwk/pypto_fwk_log.h"

#ifdef BUILD_WITH_CANN // needs vendor struct layouts, see hcomm_res_define.h

namespace npu::tile_fwk::Distributed {
namespace {
constexpr uint32_t kNotifyNum = 3;                // notify slots per channel, same as DeepEP/HCCL
constexpr int32_t kAclDevAttrVectorCoreNum = 201; // aclrtDevAttr::ACL_DEV_ATTR_VECTOR_CORE_NUM
constexpr int64_t kMinRegionBytes = 32;           // engine write granularity; region sizes must be a multiple

// The public topology enums are exported to Python with the HCOMM wire codes; fail the
// build if the vendor headers ever disagree.
static_assert(static_cast<int32_t>(CommProtocol::HCCS) == COMM_PROTOCOL_HCCS, "CommProtocol must mirror HCOMM");
static_assert(static_cast<int32_t>(CommProtocol::ROCE) == COMM_PROTOCOL_ROCE, "CommProtocol must mirror HCOMM");
static_assert(static_cast<int32_t>(CommProtocol::PCIE) == COMM_PROTOCOL_PCIE, "CommProtocol must mirror HCOMM");
static_assert(static_cast<int32_t>(CommProtocol::SIO) == COMM_PROTOCOL_SIO, "CommProtocol must mirror HCOMM");
static_assert(static_cast<int32_t>(CommProtocol::UB_CTP) == COMM_PROTOCOL_UB_CTP, "CommProtocol must mirror HCOMM");
static_assert(static_cast<int32_t>(CommProtocol::UBC_TP) == COMM_PROTOCOL_UBC_TP, "CommProtocol must mirror HCOMM");
static_assert(static_cast<int32_t>(CommProtocol::UB_MEM) == COMM_PROTOCOL_UB_MEM, "CommProtocol must mirror HCOMM");
static_assert(static_cast<int32_t>(CommProtocol::UBOE) == COMM_PROTOCOL_UBOE, "CommProtocol must mirror HCOMM");
static_assert(static_cast<int32_t>(CommProtocol::HCCS_ONLY) == COMM_PROTOCOL_HCCS_ONLY,
              "CommProtocol must mirror HCOMM");
static_assert(static_cast<int32_t>(CommProtocol::UB_RTP) == COMM_PROTOCOL_UB_RTP, "CommProtocol must mirror HCOMM");
static_assert(static_cast<int32_t>(EndpointLocation::DEVICE) == ENDPOINT_LOC_TYPE_DEVICE,
              "EndpointLocation must mirror HCOMM");
static_assert(static_cast<int32_t>(EndpointLocation::HOST) == ENDPOINT_LOC_TYPE_HOST,
              "EndpointLocation must mirror HCOMM");
static_assert(static_cast<int32_t>(AddressType::IPV4) == COMM_ADDR_TYPE_IP_V4, "AddressType must mirror HCOMM");
static_assert(static_cast<int32_t>(AddressType::IPV6) == COMM_ADDR_TYPE_IP_V6, "AddressType must mirror HCOMM");
static_assert(static_cast<int32_t>(AddressType::ID) == COMM_ADDR_TYPE_ID, "AddressType must mirror HCOMM");
static_assert(static_cast<int32_t>(AddressType::EID) == COMM_ADDR_TYPE_EID, "AddressType must mirror HCOMM");

bool IsSameEndpoint(const EndpointDesc& lhs, const EndpointDesc& rhs)
{
    return lhs.protocol == rhs.protocol && lhs.commAddr.type == rhs.commAddr.type &&
           std::memcmp(lhs.commAddr.raws, rhs.commAddr.raws, sizeof(lhs.commAddr.raws)) == 0 &&
           lhs.loc.locType == rhs.loc.locType && std::memcmp(lhs.loc.raws, rhs.loc.raws, sizeof(lhs.loc.raws)) == 0;
}

// The vendor returns a library-managed list that repeated calls on the same comm may
// invalidate, so copy it out immediately and never free it.
std::vector<CommLink> GetPeerLinks(void* comm, uint32_t netLayer, int32_t rank, int32_t peer)
{
    CommLink* links = nullptr;
    uint32_t numLinks = 0;
    auto ret = HcommRankGraphGetLinks(comm, netLayer, static_cast<uint32_t>(rank), static_cast<uint32_t>(peer), &links,
                                      &numLinks);
    DIST_CHECK(ret == HCOMM_SUCCESS) << "HcclRankGraphGetLinks(peer " << peer << ") failed, ret " << ret;
    if (links == nullptr || numLinks == 0) {
        return {};
    }
    return std::vector<CommLink>(links, links + numLinks);
}

std::vector<HcclChannelDesc> BuildPeerDescs(void* comm, uint32_t netLayer, int32_t rank, int32_t nrank,
                                            ::CommProtocol protocol, const std::vector<HcclMemHandle>& memHandles)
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
        DIST_CHECK(found) << " link to peer " << peer << " on net layer " << netLayer;
    }
    return descs;
}

// True when all peers share one local UBC_CTP endpoint (DeepEP's topology). That is the
// only case where one jetty can reach every peer, so the write engine can give each AIV a
// private jetty. Otherwise every peer gets its own jetty on its own link endpoint and only
// that peer's issuer AIV may post.
bool AllPeersShareEndpoint(const std::vector<HcclChannelDesc>& peerDescs)
{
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
    if ((nrank % 2 == 0) || rank < nrank - 3) {
        return {rank ^ 1};
    }
    // the last three ranks connect to each other.
    if (rank == nrank - 3) {
        return {nrank - 2, nrank - 1};
    } else if (rank == nrank - 2) {
        return {nrank - 3, nrank - 1};
    } else {
        return {nrank - 2, nrank - 3};
    }
}

// Per-endpoint mode: one channel per peer, and channel i owns jetty i. Every AIV of this
// rank issues through the same per-peer channel, sharing its queue. The vector order is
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

// Shared-window table layout, where E = max(0, numJetties - numPeers) jetties have no
// dedicated peer:
//   [0, numPeers)    one channel per peer (channel i instantiates jetty i % numJetties)
//   [numPeers, +E)   primary extra channel per extra jetty (device-indexed)
//   [numPeers+E, +E) secondary extras of a triangle rank (setup only, not indexed)
// Extra channel k rides jetty numPeers + k - 1. The vector order is also the device table
// order.
std::vector<ChannelPlan> PlanSharedWindowChannels(int32_t rank, int32_t nrank, int32_t numJetties)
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

std::vector<uint32_t> GetNetLayers(void* comm)
{
    uint32_t* layers = nullptr;
    uint32_t numLayers = 0;
    auto ret = HcommRankGraphGetLayers(comm, &layers, &numLayers);
    DIST_CHECK(ret == HCOMM_SUCCESS) << "HcclRankGraphGetLayers failed, ret " << ret;
    DIST_CHECK(numLayers > 0) << "rank graph has no net layer";
    return std::vector<uint32_t>(layers, layers + numLayers);
}

// layer < 0 auto-selects (the top net layer); an explicit layer must exist in the rank graph.
uint32_t SelectNetLayer(void* comm, int32_t layer)
{
    const auto layers = GetNetLayers(comm);
    if (layer < 0) {
        return layers.back();
    }
    DIST_CHECK(std::find(layers.begin(), layers.end(), static_cast<uint32_t>(layer)) != layers.end())
        << "net layer " << layer << " not in rank graph";
    return static_cast<uint32_t>(layer);
}

std::vector<uint8_t> GetCommAddrBytes(const CommAddr& addr)
{
    switch (addr.type) {
        case COMM_ADDR_TYPE_IP_V4: {
            const auto* bytes = reinterpret_cast<const uint8_t*>(&addr.addr);
            return std::vector<uint8_t>(bytes, bytes + sizeof(addr.addr));
        }
        case COMM_ADDR_TYPE_IP_V6: {
            const auto* bytes = reinterpret_cast<const uint8_t*>(&addr.addr6);
            return std::vector<uint8_t>(bytes, bytes + sizeof(addr.addr6));
        }
        case COMM_ADDR_TYPE_EID:
            return std::vector<uint8_t>(addr.eid, addr.eid + sizeof(addr.eid));
        case COMM_ADDR_TYPE_ID: {
            const auto* bytes = reinterpret_cast<const uint8_t*>(&addr.id);
            return std::vector<uint8_t>(bytes, bytes + sizeof(addr.id));
        }
        default:
            return {};
    }
}

Endpoint MakeTopologyEndpoint(const EndpointDesc& desc, int32_t rank)
{
    Endpoint endpoint;
    endpoint.rank = rank;
    endpoint.location = static_cast<EndpointLocation>(desc.loc.locType);

    if (desc.loc.locType == ENDPOINT_LOC_TYPE_DEVICE && desc.loc.device.devPhyId != 0xFFFFFFFFU) {
        endpoint.deviceId = static_cast<int64_t>(desc.loc.device.devPhyId);
    }
    endpoint.addressType = static_cast<AddressType>(desc.commAddr.type);
    endpoint.address = GetCommAddrBytes(desc.commAddr);
    return endpoint;
}

Link MakeTopologyLink(const CommLink& link, int32_t rank, int32_t peer)
{
    Link out;
    out.src = MakeTopologyEndpoint(link.srcEndpointDesc, rank);
    out.dst = MakeTopologyEndpoint(link.dstEndpointDesc, peer);
    out.protocol = static_cast<CommProtocol>(link.linkAttr.linkProtocol);
    out.hops = static_cast<int32_t>(link.linkAttr.hop);
    return out;
}

// Map an HCOMM CommTopo value to the public type string.
std::string TopologyTypeName(int32_t rawType)
{
    switch (rawType) {
        case HCOMM_TOPO_CLOS:
            return "CLOS";
        case HCOMM_TOPO_1DMESH:
            return "MESH";
        case HCOMM_TOPO_CUSTOM:
            return "CUSTOM";
        default:
            return "UNKNOWN";
    }
}

} // namespace

struct WindowContext::Impl {
    struct MemoryRegion {
        std::string name;   // engine memTag (the caller-provided region name)
        int64_t ptr{};      // local base address
        int64_t size{};     // bytes; identical on every rank per name (validated at connect)
        int32_t protocol{}; // kPolicyUbMem | kPolicyUrma bitmask
        HcclMemHandle commHandle{nullptr};
    };

    enum class State { Created, Connected, Closed };

    Impl(int32_t rank, int32_t nrank, void* stream, const std::string& hcclGroupName, const std::string& name,
         int32_t layer);
    ~Impl();

    void RegisterMemory(int64_t tensorPtr, int64_t size, const std::string& regionName, int32_t protocol);
    void Connect();
    void AcquireUlbmemChannels(); // resolve every peer's UB_MEM region bases (regionBases_)
    void AcquireJettyChannels();  // shared: private jetties; else one jetty per peer
    void WriteDeviceWindow();     // fill region table + pypto::dist::Window and copy them to device
    void Close();                 // all-rank collective teardown; best-effort, never throws

    size_t NumJetties() const; // as written to Window::num_jetties
    std::string ToString() const;

    int32_t rank_;
    int32_t nrank_;
    void* stream_{nullptr};
    std::string hcclGroupName_;
    std::string name_;
    State state_{State::Created};

    std::vector<MemoryRegion> regions_;             // regions_[0] = control; index == region id
    std::vector<std::vector<int64_t>> regionBases_; // [region][rank]; [r][rank_] = local base

    void* comm_{nullptr};
    int32_t numJetties_{0}; // one private jetty per AIV in shared mode
    bool isShared_{false};  // all peers share one local endpoint
    std::vector<ChannelHandle> channelHandles_;
    std::vector<pypto::dist::RegionEntry> regionEntries_; // host copy of the region table
    void* windowDevPtr_{nullptr};                         // device copy of the pypto::dist::Window descriptor
    void* regionTableDevPtr_{nullptr};                    // device copy of RegionEntry[num_regions]
    void* jettyTableDevPtr_{nullptr};                     // device copy of the channel table (Window::jetty_ptrs)
    void* barrierBuf_{nullptr};                           // barrier region
    int32_t netLayer_{-1};                                // requested layer at create; resolved at connect
};

WindowContext::Impl::Impl(int32_t rank, int32_t nrank, void* stream, const std::string& hcclGroupName,
                          const std::string& name, int32_t layer)
    : rank_(rank), nrank_(nrank), stream_(stream), hcclGroupName_(hcclGroupName), name_(name), netLayer_(layer)
{
    // The barrier zeroing below is a synchronous device call; keep it legal under capture.
    AclModeGuard captureGuard(AclMdlRICaptureMode::RELAXED);
    DIST_CHECK(nrank > 1 && rank >= 0 && rank < nrank)
        << "invalid rank/nrank: rank=" << rank << ", nrank=" << nrank << "; expected nrank > 1 and 0 <= rank < nrank";
    DIST_CHECK(nrank <= pypto::dist::kNumMaxRanks)
        << "nrank " << nrank << " exceeds supported max " << pypto::dist::kNumMaxRanks << " (region table size)";
    DIST_CHECK(!hcclGroupName_.empty()) << "hccl group name is empty";

    constexpr int64_t kBarrierBytes = pypto::dist::kL2CacheLineSize;
    DIST_CHECK(AclRtMalloc(&barrierBuf_, kBarrierBytes, AclRtMemMallocPolicy::HUGE_FIRST) == 0)
        << "barrier region allocation failed";
    DIST_CHECK(AclRtMemset(barrierBuf_, kBarrierBytes, 0, kBarrierBytes) == 0) << "barrier region zeroing failed";
    RegisterMemory(reinterpret_cast<int64_t>(barrierBuf_), kBarrierBytes,
                   (name_.empty() ? hcclGroupName_ : name_) + "_barrier", pypto::dist::kPolicyUbMem);
}

void WindowContext::Impl::RegisterMemory(int64_t tensorPtr, int64_t size, const std::string& regionName,
                                         int32_t protocol)
{
    DIST_CHECK(state_ == State::Created) << "register_memory is only allowed before connect()";
    DIST_CHECK(!regionName.empty()) << "region name is empty";
    DIST_CHECK(protocol != 0 && (protocol & ~(pypto::dist::kPolicyUbMem | pypto::dist::kPolicyUrma)) == 0)
        << "region '" << regionName << "' has invalid protocol mask " << protocol
        << " (expected UB_MEM (1), URMA (2), or both (3))";
    DIST_CHECK(tensorPtr != 0) << "region '" << regionName << "' pointer is null";
    DIST_CHECK(size > 0 && size % kMinRegionBytes == 0)
        << "region '" << regionName << "' size " << size << " must be positive and a multiple of " << kMinRegionBytes;
    for (const auto& reg : regions_) {
        DIST_CHECK(reg.name != regionName) << "region '" << regionName << "' already registered on this window";
    }

    MemoryRegion reg;
    reg.name = regionName;
    reg.ptr = tensorPtr;
    reg.size = size;
    reg.protocol = protocol;
    regions_.push_back(reg);
}

std::shared_ptr<WindowContext> CreateWindow(int32_t rank, int32_t nrank, int64_t streamAddr,
                                            const std::string& hcclGroupName, const std::string& name, int32_t layer)
{
    return std::make_shared<WindowContext>(rank, nrank, reinterpret_cast<void*>(streamAddr), hcclGroupName, name,
                                           layer);
}

Topology GetTopology(const std::string& hcclGroupName, int32_t layer)
{
    void* comm = nullptr;
    auto ret = HcommCommGetHandleWithName(hcclGroupName.c_str(), &comm);
    DIST_CHECK(ret == HCOMM_SUCCESS) << "HcclCommGetHandleWithName(" << hcclGroupName << ") failed, ret " << ret;
    DIST_CHECK(comm != nullptr) << "GetGroupTopology: HCCL comm of group " << hcclGroupName
                                << " unavailable (not a CANN build, libhccl not loaded, or no such comm)";

    uint32_t rank = 0;
    uint32_t rankSize = 0;
    ret = HcommGetRankId(comm, &rank);
    DIST_CHECK(ret == HCOMM_SUCCESS) << "HcclGetRankId failed, ret " << ret;
    ret = HcommGetRankSize(comm, &rankSize);
    DIST_CHECK(ret == HCOMM_SUCCESS) << "HcclGetRankSize failed, ret " << ret;
    DIST_CHECK(rankSize > 0 && rank < rankSize) << "invalid rank " << rank << " / rank size " << rankSize;

    const auto layers = GetNetLayers(comm);
    DIST_CHECK(layer >= -1) << "invalid net layer " << layer;
    DIST_CHECK(layer < 0 || std::find(layers.begin(), layers.end(), static_cast<uint32_t>(layer)) != layers.end())
        << "net layer " << layer << " not in rank graph of group " << hcclGroupName;

    Topology topology;
    topology.rank = static_cast<int32_t>(rank);
    topology.rankSize = static_cast<int32_t>(rankSize);

    for (const auto netLayer : layers) {
        if (layer >= 0 && static_cast<uint32_t>(layer) != netLayer) {
            continue;
        }

        NetworkLayer layerInfo;
        layerInfo.id = static_cast<int32_t>(netLayer);

        // Raw CommTopo values; mapped to the public strings once the links are known.
        int32_t layerType = HCOMM_TOPO_RESERVED;
        HCommTopo layerTopo = HCOMM_TOPO_RESERVED;
        ret = HcommRankGraphGetTopoTypeByLayer(comm, netLayer, &layerTopo);
        if (ret == HCOMM_SUCCESS) {
            layerType = static_cast<int32_t>(layerTopo);
        } else {
            // Net types that CommTopo cannot express (e.g. MESH_2D) are reported as
            // reserved by the vendor; anything else is a real failure.
            DIST_CHECK(ret == HCOMM_E_PARA)
                << "HcclRankGraphGetTopoTypeByLayer(layer " << netLayer << ") failed, ret " << ret;
        }

        // Ranks of this rank's group on the layer (copy out immediately: the vendor
        // returns library-managed memory). Rank ids are comm-local; drop anything
        // outside the comm in case a vendor reports world ranks for a subgroup.
        uint32_t* ranks = nullptr;
        uint32_t numRanks = 0;
        ret = HcommRankGraphGetRanksByLayer(comm, netLayer, &ranks, &numRanks);
        DIST_CHECK(ret == HCOMM_SUCCESS) << "HcclRankGraphGetRanksByLayer(layer " << netLayer << ") failed, ret "
                                         << ret;
        for (uint32_t index = 0; index < numRanks; ++index) {
            if (ranks[index] < rankSize) {
                layerInfo.ranks.push_back(static_cast<int32_t>(ranks[index]));
            } else {
                DISTRIBUTED_LOGW("layer %u reports rank %u outside comm rank size %u; skipped", netLayer, ranks[index],
                                 rankSize);
            }
        }

        // Links originating from this rank to every peer of the layer. GetLinks returns
        // success with an empty list when the pair has no path on the layer.
        for (const auto peer : layerInfo.ranks) {
            if (peer == topology.rank) {
                continue;
            }
            const auto links = GetPeerLinks(comm, netLayer, topology.rank, peer);
            for (const auto& link : links) {
                layerInfo.links.push_back(MakeTopologyLink(link, topology.rank, peer));
            }
        }

        layerInfo.type = TopologyTypeName(layerType);

        topology.layers.push_back(std::move(layerInfo));
    }
    return topology;
}

NetworkLayer Topology::GetLayer(int32_t layer) const
{
    for (const auto& item : layers) {
        if (item.id == layer) {
            return item;
        }
    }
    throw std::invalid_argument("network layer " + std::to_string(layer) + " not in topology");
}

std::vector<Link> Topology::GetLinks(int32_t peer, int32_t layer, std::optional<CommProtocol> protocol) const
{
    if (peer < 0 || peer >= rankSize) {
        throw std::invalid_argument("peer rank " + std::to_string(peer) + " out of range [0, " +
                                    std::to_string(rankSize) + ")");
    }
    bool layerFound = layer == -1;
    std::vector<Link> out;
    for (const auto& netLayer : layers) {
        if (layer != -1 && netLayer.id != layer) {
            continue;
        }
        layerFound = true;
        for (const auto& link : netLayer.links) {
            if (link.dst.rank == peer && (!protocol.has_value() || link.protocol == *protocol)) {
                out.push_back(link);
            }
        }
    }
    if (!layerFound) {
        throw std::invalid_argument("network layer " + std::to_string(layer) + " not in topology");
    }
    return out;
}

namespace {
const char* ProtocolName(CommProtocol protocol)
{
    switch (protocol) {
        case CommProtocol::HCCS:
            return "HCCS";
        case CommProtocol::ROCE:
            return "ROCE";
        case CommProtocol::PCIE:
            return "PCIE";
        case CommProtocol::SIO:
            return "SIO";
        case CommProtocol::UB_CTP:
            return "UB_CTP";
        case CommProtocol::UBC_TP:
            return "UBC_TP";
        case CommProtocol::UB_MEM:
            return "UB_MEM";
        case CommProtocol::UBOE:
            return "UBOE";
        case CommProtocol::HCCS_ONLY:
            return "HCCS_ONLY";
        case CommProtocol::UB_RTP:
            return "UB_RTP";
        default:
            return "UNKNOWN";
    }
}

std::string FormatDevice(const Endpoint& endpoint)
{
    if (endpoint.location == EndpointLocation::DEVICE) {
        return endpoint.deviceId < 0 ? "device ?" : std::to_string(endpoint.deviceId);
    }
    if (endpoint.location == EndpointLocation::HOST) {
        return "host";
    }
    return "?";
}

std::string FormatAddress(const Endpoint& endpoint)
{
    if (endpoint.addressType == AddressType::IPV4 && endpoint.address.size() == 4) {
        char text[INET_ADDRSTRLEN] = {};
        if (inet_ntop(AF_INET, endpoint.address.data(), text, sizeof(text)) != nullptr) {
            return text;
        }
    } else if (endpoint.addressType == AddressType::IPV6 && endpoint.address.size() == 16) {
        char text[INET6_ADDRSTRLEN] = {};
        if (inet_ntop(AF_INET6, endpoint.address.data(), text, sizeof(text)) != nullptr) {
            return text;
        }
    } else if (endpoint.addressType == AddressType::ID && endpoint.address.size() == 4) {
        uint32_t id = 0;
        std::memcpy(&id, endpoint.address.data(), sizeof(id));
        return "id " + std::to_string(id);
    } else if (endpoint.addressType == AddressType::EID) {
        std::ostringstream out;
        out << "eid " << std::hex << std::setfill('0');
        for (const auto byte : endpoint.address) {
            out << std::setw(2) << static_cast<uint32_t>(byte);
        }
        return out.str();
    }
    return "addr ?";
}
} // namespace

std::string Endpoint::ToString() const { return FormatAddress(*this); }

std::string Topology::ToString() const
{
    const std::string separator(88, '-');
    const auto add = [](std::vector<std::string>& lines, std::string line) { lines.push_back(std::move(line)); };

    std::vector<std::string> lines;
    add(lines, "HCCL Topology");
    add(lines, separator);
    add(lines, "Local Rank   : " + std::to_string(rank) + " / " + std::to_string(rankSize));
    for (const auto& layer : layers) {
        add(lines, "Network Layer: " + std::to_string(layer.id));
        add(lines, "Topology     : " + layer.type);
        add(lines,
            "Reachable    : " + std::to_string(layer.ranks.size()) + " / " + std::to_string(rankSize) + " ranks");
        add(lines, separator);
        add(lines, "Peer  Transport  Hops  LocalDevice  LocalAddress        RemoteDevice  RemoteAddress");
        std::set<int32_t> linkedPeers;
        for (const auto& link : layer.links) {
            std::ostringstream line;
            line << std::left << std::setw(4) << link.dst.rank << "  " << std::setw(9) << ProtocolName(link.protocol)
                 << "  " << std::setw(4) << link.hops << "  " << std::setw(11) << FormatDevice(link.src) << "  "
                 << std::setw(18) << FormatAddress(link.src) << "  " << std::setw(12) << FormatDevice(link.dst) << "  "
                 << FormatAddress(link.dst);
            add(lines, line.str());
            linkedPeers.insert(link.dst.rank);
        }
        for (const auto peer : layer.ranks) {
            if (peer != rank && linkedPeers.count(peer) == 0) {
                add(lines, "peer " + std::to_string(peer) + ": no link");
            }
        }
        add(lines, "");
    }

    std::ostringstream out;
    for (size_t index = 0; index < lines.size(); ++index) {
        if (index != 0) {
            out << "\n";
        }
        out << lines[index];
    }
    return out.str();
}

size_t WindowContext::Impl::NumJetties() const
{
    return isShared_ ? static_cast<size_t>(numJetties_) : channelHandles_.size();
}

void WindowContext::Impl::Connect()
{
    AclModeGuard captureGuard(AclMdlRICaptureMode::RELAXED);
    DIST_CHECK(state_ == State::Created) << "connect() called on an already-connected or closed window";
    DIST_CHECK(!regions_.empty()) << "no memory registered; register the control region before connect()";

    auto ret = HcommCommGetHandleWithName(hcclGroupName_.c_str(), &comm_);
    DIST_CHECK(ret == HCOMM_SUCCESS) << "HcclCommGetHandleWithName(" << hcclGroupName_ << ") failed, ret " << ret;
    DIST_CHECK(comm_ != nullptr) << "WindowContext::Connect: HCCL comm of group " << hcclGroupName_
                                 << " unavailable (not a CANN build, libhccl not loaded, or no such comm)";

    netLayer_ = static_cast<int32_t>(SelectNetLayer(comm_, netLayer_));

    regionBases_.assign(regions_.size(), std::vector<int64_t>(static_cast<size_t>(nrank_), 0));
    for (size_t id = 0; id < regions_.size(); ++id) {
        regionBases_[id][rank_] = regions_[id].ptr;
    }

    // Register every region on the comm: UB_MEM channels exchange the UB_MEM subset, and the
    // jetty channels exchange the URMA subset. The comm owns these registrations.
    for (auto& reg : regions_) {
        CommMem mem{};
        mem.type = COMM_MEM_TYPE_DEVICE;
        mem.addr = reinterpret_cast<void*>(reg.ptr);
        mem.size = static_cast<uint64_t>(reg.size);
        ret = HcommCommMemReg(comm_, reg.name.c_str(), &mem, &reg.commHandle);
        DIST_CHECK(ret == HCOMM_SUCCESS) << "HcommCommMemReg(" << reg.name << ") failed, ret " << ret;
    }

    AcquireUlbmemChannels();
    // No URMA-plane region: kernels never touch the jetty table, skip channel setup.
    const bool hasUrmaRegion = std::any_of(regions_.begin(), regions_.end(), [](const MemoryRegion& reg) {
        return (reg.protocol & pypto::dist::kPolicyUrma) != 0;
    });
    if (hasUrmaRegion) {
        AcquireJettyChannels();
    }
    WriteDeviceWindow();
    state_ = State::Connected;
    DISTRIBUTED_LOGI("Window %s connected on rank %d/%d, regions %zu, control %lldB, topology %s, jetties %zu, "
                     "channels %zu",
                     name_.empty() ? hcclGroupName_.c_str() : name_.c_str(), rank_, nrank_, regions_.size(),
                     static_cast<long long>(regions_.front().size), isShared_ ? "shared" : "per-endpoint", NumJetties(),
                     channelHandles_.size());
}

void WindowContext::Impl::AcquireUlbmemChannels()
{
    std::vector<HcclMemHandle> handles;
    for (const auto& reg : regions_) {
        if ((reg.protocol & pypto::dist::kPolicyUbMem) != 0) {
            handles.push_back(reg.commHandle);
        }
    }
    auto descs = BuildPeerDescs(comm_, netLayer_, rank_, nrank_, COMM_PROTOCOL_UB_MEM, handles);
    std::vector<ChannelHandle> channels(descs.size(), 0);
    auto ret = HcommChannelAcquire(comm_, COMM_ENGINE_AIV, descs.data(), static_cast<uint32_t>(descs.size()),
                                   channels.data());
    DIST_CHECK(ret == HCOMM_SUCCESS) << "HcclChannelAcquire(UB_MEM) failed, ret " << ret;

    // HCCL owns these channels; they are released with the comm.
    for (size_t i = 0; i < channels.size(); ++i) {
        const auto peer = static_cast<int32_t>(descs[i].remoteRank);
        uint32_t numMems = 0;
        CommMem* remoteMems = nullptr;
        char** memTags = nullptr;
        auto memRet = HcommChannelGetRemoteMems(comm_, channels[i], &numMems, &remoteMems, &memTags);
        DIST_CHECK(memRet == HCOMM_SUCCESS) << "HcclChannelGetRemoteMems(peer " << peer << ") failed, ret " << memRet;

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
            if ((reg.protocol & pypto::dist::kPolicyUbMem) == 0) {
                continue;
            }
            const auto it = peerRegions.find(reg.name);
            DIST_CHECK(it != peerRegions.end()) << "peer " << peer << " did not register region '" << reg.name << "'";
            DIST_CHECK(it->second->size == static_cast<uint64_t>(reg.size))
                << "region '" << reg.name << "' size mismatch with peer " << peer << ": local " << reg.size
                << " bytes, remote " << it->second->size << " bytes";
            regionBases_[id][peer] = reinterpret_cast<int64_t>(it->second->addr);
        }
    }
}

void WindowContext::Impl::AcquireJettyChannels()
{
    int32_t deviceId = -1;
    int64_t aivNum = 0;
    DIST_CHECK(AclRtGetDevice(&deviceId) == 0 && deviceId >= 0) << "get current device failed";
    DIST_CHECK(AclRtGetDeviceInfo(deviceId, kAclDevAttrVectorCoreNum, &aivNum) == 0 && aivNum > 0)
        << "query vector core count of device " << deviceId << " failed";
    numJetties_ = static_cast<int32_t>(aivNum); // one jetty per AIV (DeepEP: num_jetties = num_vec_cores)

    // URMA-plane subset in registration order; this defines the channel's buffer order.
    std::vector<HcclMemHandle> commHandles;
    for (const auto& reg : regions_) {
        if ((reg.protocol & pypto::dist::kPolicyUrma) != 0) {
            commHandles.push_back(reg.commHandle);
        }
    }

    auto ubcDescs = BuildPeerDescs(comm_, netLayer_, rank_, nrank_, COMM_PROTOCOL_UBC_CTP, commHandles);
    isShared_ = AllPeersShareEndpoint(ubcDescs);

    const auto plans = isShared_ ? PlanSharedWindowChannels(rank_, nrank_, numJetties_) :
                                   PlanPerPeerChannels(rank_, nrank_);
    const auto numChannels = static_cast<int32_t>(plans.size());

    const auto windowName = name_.empty() ? hcclGroupName_ : name_;
    HcclChannelConfig config = nullptr;
    auto ret = tile_fwk::HcclChannelConfigCreate(&config);
    DIST_CHECK(ret == HCOMM_SUCCESS) << "HcclChannelConfigCreate failed, ret " << ret;
    ret = tile_fwk::HcclChannelConfigSetInt(config, HCCL_CHANNEL_CONFIG_TYPE_IS_SHARED_QUEUE, 1);
    DIST_CHECK(ret == HCOMM_SUCCESS) << "HcclChannelConfigSetInt(IS_SHARED_QUEUE) failed, ret " << ret;

    channelHandles_.assign(static_cast<size_t>(numChannels), 0);
    for (int32_t channelIdx = 0; channelIdx < numChannels; ++channelIdx) {
        const auto& plan = plans[channelIdx];
        const auto peerIdx = plan.remoteRank < rank_ ? plan.remoteRank : plan.remoteRank - 1;
        // HcclChannelConfigSetStr copies the tag into the config; a loop-local string is enough.
        const auto tag = windowName + "/" + std::to_string(plan.jettyIdx);
        ret = tile_fwk::HcclChannelConfigSetStr(config, HCCL_CHANNEL_CONFIG_TYPE_SHARED_QUEUE_TAG, tag.c_str());
        DIST_CHECK(ret == HCOMM_SUCCESS) << "HcclChannelConfigSetStr(" << tag << ") failed, ret " << ret;

        HcclChannelDesc desc = ubcDescs[peerIdx];
        desc.notifyNum = kNotifyNum;
        ret = tile_fwk::HcclChannelAcquireWithConfig(comm_, COMM_ENGINE_AIV, &desc, 1, config,
                                                     &channelHandles_[channelIdx]);
        DIST_CHECK(ret == HCOMM_SUCCESS) << "HcclChannelAcquireWithConfig(" << tag << ") failed, ret " << ret;
    }
    ret = tile_fwk::HcclChannelConfigDestroy(config);
    DIST_CHECK(ret == HCOMM_SUCCESS) << "HcclChannelConfigDestroy failed, ret " << ret;
}

void WindowContext::Impl::WriteDeviceWindow()
{
    pypto::dist::Window window{};
    window.rank = rank_;
    window.nrank = nrank_;
    window.num_jetties = static_cast<int32_t>(NumJetties());
    window.is_shared = isShared_ ? 1 : 0;
    window.num_regions = static_cast<int32_t>(regions_.size());

    DIST_CHECK(regionBases_.size() == regions_.size())
        << "region bases incomplete: actual=" << regionBases_.size() << ", expected=" << regions_.size();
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
                DIST_CHECK(regionBases_[id][r] != 0)
                    << "region '" << reg.name << "' base of rank " << r << " unresolved";
                entry.remote_ptrs[r] = regionBases_[id][r];
            }
        }
    }
    const auto regionBytes = regionEntries_.size() * sizeof(pypto::dist::RegionEntry);
    DIST_CHECK(AclRtMalloc(&regionTableDevPtr_, regionBytes, AclRtMemMallocPolicy::HUGE_FIRST) == 0)
        << "alloc region table of " << regionBytes << " bytes failed";
    DIST_CHECK(AclRtMemcpy(regionTableDevPtr_, regionBytes, regionEntries_.data(), regionBytes,
                           AclRtMemcpyKind::HOST_TO_DEVICE) == 0)
        << "copy region table failed";
    window.region_table = reinterpret_cast<int64_t>(regionTableDevPtr_);

    const auto tableBytes = channelHandles_.size() * sizeof(ChannelHandle);
    if (tableBytes != 0) {
        DIST_CHECK(AclRtMalloc(&jettyTableDevPtr_, tableBytes, AclRtMemMallocPolicy::HUGE_FIRST) == 0)
            << "alloc jetty table of " << tableBytes << " bytes failed";
        DIST_CHECK(AclRtMemcpy(jettyTableDevPtr_, tableBytes, channelHandles_.data(), tableBytes,
                               AclRtMemcpyKind::HOST_TO_DEVICE) == 0)
            << "copy jetty table failed";
        window.jetty_ptrs = reinterpret_cast<int64_t>(jettyTableDevPtr_);
    }

    DIST_CHECK(AclRtMalloc(&windowDevPtr_, sizeof(window), AclRtMemMallocPolicy::HUGE_FIRST) == 0)
        << "alloc window descriptor failed";
    DIST_CHECK(AclRtMemcpy(windowDevPtr_, sizeof(window), &window, sizeof(window), AclRtMemcpyKind::HOST_TO_DEVICE) ==
               0)
        << "copy window descriptor failed";
}

void WindowContext::Impl::Close()
{
    if (state_ == State::Closed) {
        return;
    }
    // Same reason as the constructor: AclRtFree is synchronous and GLOBAL capture rejects it.
    AclModeGuard captureGuard(AclMdlRICaptureMode::RELAXED);
    const auto windowName = name_.empty() ? hcclGroupName_ : name_;
    state_ = State::Closed;
    if (windowDevPtr_ != nullptr) {
        (void)AclRtFree(windowDevPtr_);
        windowDevPtr_ = nullptr;
    }
    if (regionTableDevPtr_ != nullptr) {
        (void)AclRtFree(regionTableDevPtr_);
        regionTableDevPtr_ = nullptr;
    }
    if (jettyTableDevPtr_ != nullptr) {
        (void)AclRtFree(jettyTableDevPtr_);
        jettyTableDevPtr_ = nullptr;
    }
    channelHandles_.clear();
    if (barrierBuf_ != nullptr) {
        (void)AclRtFree(barrierBuf_);
        barrierBuf_ = nullptr;
    }
}

WindowContext::Impl::~Impl() { Close(); }

std::string WindowContext::Impl::ToString() const
{
    std::ostringstream info;
    info << "Window(name=" << (name_.empty() ? hcclGroupName_ : name_) << ")\n";
    info << "  rank " << rank_ << "/" << nrank_ << ", regions " << regions_.size() << ", state "
         << (state_ == State::Created ? "created" : (state_ == State::Connected ? "connected" : "closed"));
    info << "\n  connect: layer " << netLayer_ << ", topology " << (isShared_ ? "shared" : "per-endpoint")
         << ", jetties " << NumJetties() << ", channels " << channelHandles_.size() << ", window 0x" << std::hex
         << reinterpret_cast<uintptr_t>(windowDevPtr_);
    // Dump the region table exactly as it was shipped to the device.
    for (size_t id = 0; id < regions_.size(); ++id) {
        const auto& reg = regions_[id];
        const auto& entry = id < regionEntries_.size() ? regionEntries_[id] : pypto::dist::RegionEntry{};
        info << "\n  region[" << id << "] '" << reg.name << "' size " << reg.size;
        info << " local 0x" << std::hex << static_cast<uint64_t>(reg.ptr) << std::dec << ":";
        for (int32_t r = 0; r < nrank_; ++r) {
            info << " [r" << r << "] 0x" << std::hex << static_cast<uint64_t>(entry.remote_ptrs[r]);
        }
    }
    info << "\n  jetty_ptrs (table 0x" << std::hex << reinterpret_cast<uintptr_t>(jettyTableDevPtr_) << "):";
    for (size_t j = 0; j < channelHandles_.size(); ++j) {
        info << " [" << std::dec << j << "] 0x" << std::hex << channelHandles_[j];
    }
    return info.str();
}
// The public class is a thin shell over Impl; the definitions above carry the real logic.

WindowContext::WindowContext(int32_t rank, int32_t nrank, void* stream, const std::string& hcclGroupName,
                             const std::string& name, int32_t layer)
    : impl_(std::make_unique<Impl>(rank, nrank, stream, hcclGroupName, name, layer))
{}

WindowContext::~WindowContext() = default;

int32_t WindowContext::Rank() const { return impl_->rank_; }
int32_t WindowContext::NRank() const { return impl_->nrank_; }
int64_t WindowContext::DataPtr() const { return reinterpret_cast<int64_t>(impl_->windowDevPtr_); }
bool WindowContext::IsShared() const { return impl_->isShared_; }
bool WindowContext::Connected() const { return impl_->state_ == Impl::State::Connected; }

void WindowContext::RegisterMemory(int64_t tensorPtr, int64_t size, const std::string& name, int32_t protocol)
{
    impl_->RegisterMemory(tensorPtr, size, name, protocol);
}

void WindowContext::Connect() { impl_->Connect(); }

std::string WindowContext::ToString() const { return impl_->ToString(); }
void WindowContext::Close() { impl_->Close(); }
} // namespace npu::tile_fwk::Distributed

#endif // BUILD_WITH_CANN
