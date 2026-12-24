/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace npu::tile_fwk::Distributed {
struct Link;

class WindowContext {
public:
    WindowContext(int32_t rank, int32_t nrank, void* stream, const std::string& hcclGroupName, const std::string& name,
                  int32_t layer);
    ~WindowContext();
    WindowContext(const WindowContext&) = delete;
    WindowContext& operator=(const WindowContext&) = delete;

    int32_t Rank() const;
    int32_t NRank() const;
    int64_t DataPtr() const;
    // True once Connect() has completed. Kernels must not launch before that.
    bool Connected() const;

    // Register one memory region in place (local; before Connect()). protocol is a
    // kPolicyUbMem | kPolicyUrma bitmask; the caller keeps the memory alive.
    void RegisterMemory(int64_t tensorPtr, int64_t size, const std::string& name, int32_t protocol);
    // Install the URMA link plan before Connect(); inner vectors are local queues
    // (jetties), flattened outer/inner into device channel indices.
    void SetLinkGroups(std::vector<std::vector<Link>> linkGroups);
    // All-rank collective: register regions, exchange peer bases, build channels.
    void Connect();

    std::string ToString() const;
    void Close(); // all-rank collective teardown; best-effort, never throws

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::shared_ptr<WindowContext> CreateWindow(int32_t rank, int32_t nrank, int64_t streamAddr,
                                            const std::string& hcclGroupName, const std::string& name, int32_t layer);

enum class CommProtocol : int32_t {
    HCCS = 0,
    ROCE = 1,
    PCIE = 2,
    SIO = 3,
    UB_CTP = 4,
    UBC_TP = 5,
    UB_MEM = 6,
    UBOE = 7,
    HCCS_ONLY = 8,
    UB_RTP = 9,
};

enum class EndpointLocation : int32_t {
    DEVICE = 0,
    HOST = 1,
};

enum class AddressType : int32_t {
    IPV4 = 0,
    IPV6 = 1,
    ID = 2,
    EID = 3,
};

struct Endpoint {
    int32_t rank{-1};
    EndpointLocation location{EndpointLocation::DEVICE};
    int64_t deviceId{-1};
    AddressType addressType{AddressType::IPV4};
    std::vector<uint8_t> address; // 4 bytes for IPv4/ID, 16 for IPv6/EID

    // Human-readable form of the raw address: dotted IPv4, colon-separated IPv6,
    // "id <decimal>" for ID and "eid <hex>" for EID.
    std::string ToString() const;
};

struct RawEndpoints;

struct Link {
    Endpoint src;
    Endpoint dst;
    CommProtocol protocol{CommProtocol::HCCS};
    int32_t hops{0}; // > 1 means the link is forwarded through the fabric
    std::shared_ptr<const RawEndpoints> raw;
};

struct NetworkLayer {
    int32_t id{-1};
    std::string type; // "CLOS", "MESH", "CUSTOM" or "UNKNOWN"
    std::vector<int32_t> ranks;
    std::vector<Link> links;
};

struct Topology {
    int32_t rank{0};
    int32_t rankSize{0};
    std::vector<NetworkLayer> layers;

    // Snapshot of the layer with id `layer`; throws std::invalid_argument when absent.
    NetworkLayer GetLayer(int32_t layer) const;

    std::vector<Link> GetLinks(int32_t peer, int32_t layer = -1,
                               std::optional<CommProtocol> protocol = std::nullopt) const;

    std::string ToString() const;
};

Topology GetTopology(const std::string& hcclGroupName, int32_t layer = -1);
} // namespace npu::tile_fwk::Distributed
