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
 * \file distributed.cpp
 * \brief
 */

#include "pybind_common.h"

#include "machine/runtime/distributed/window_context.h"

using namespace npu::tile_fwk;
using namespace npu::tile_fwk::Distributed;

namespace pypto {
namespace {
template <typename T>
py::tuple ToTuple(const std::vector<T>& values)
{
    return py::tuple(py::cast(values));
}
} // namespace

void BindDistributed(py::module_& m)
{
    py::class_<ShmemTensor>(m, "ShmemTensor")
        .def(py::init<>())
        .def_readwrite("group", &ShmemTensor::group)
        .def_readwrite("worldSize", &ShmemTensor::worldSize)
        .def_readwrite("data", &ShmemTensor::data)
        .def_readwrite("signal", &ShmemTensor::signal);

    m.def(
        "CreateShmemTensor",
        [](const char* group, int64_t worldSize, DataType dataType, const Shape& shape, ShmemTensor& t) {
            return Distributed::CreateShmemTensor(group, worldSize, dataType, shape, t);
        },
        py::arg("group"), py::arg("worldSize"), py::arg("dataType"), py::arg("shape"), py::arg("t"),
        "Create shmem data.");

    m.def(
        "CreateShmemSignal",
        [](const char* group, int64_t worldSize, ShmemTensor& t) {
            return Distributed::CreateShmemSignal(group, worldSize, t);
        },
        py::arg("group"), py::arg("worldSize"), py::arg("t"), "Create shmem signal data.");

    m.def(
        "ShmemView",
        [](const ShmemTensor& operand, const std::vector<int64_t>& shapes, const py::sequence& offsets) {
            bool has_symbolic = false;
            for (const auto& item : offsets) {
                if (py::isinstance<SymbolicScalar>(item)) {
                    has_symbolic = true;
                    break;
                }
            }
            if (has_symbolic) {
                std::vector<SymbolicScalar> symbolic_offsets;
                symbolic_offsets.reserve(py::len(offsets));
                for (const auto& item : offsets) {
                    symbolic_offsets.push_back(item.cast<SymbolicScalar>());
                }
                return Distributed::ShmemView(operand, shapes, symbolic_offsets);
            } else {
                std::vector<int64_t> int_offsets;
                int_offsets.reserve(py::len(offsets));
                for (const auto& item : offsets) {
                    int_offsets.push_back(item.cast<int64_t>());
                }
                return Distributed::ShmemView(operand, shapes, int_offsets);
            }
        },
        py::arg("operand"), py::arg("shapes"), py::arg("offsets"), "Create shmem view.");

    m.def(
        "ShmemView",
        [](const ShmemTensor& operand, const std::vector<int64_t>& shapes, const py::sequence& newValidShapes,
           const py::sequence& newOffsets) {
            std::vector<SymbolicScalar> symbolic_newValidShapes;
            symbolic_newValidShapes.reserve(py::len(newValidShapes));
            for (const auto& item : newValidShapes) {
                symbolic_newValidShapes.push_back(item.cast<SymbolicScalar>());
            }
            std::vector<SymbolicScalar> symbolic_offsets;
            symbolic_offsets.reserve(py::len(newOffsets));
            for (const auto& item : newOffsets) {
                symbolic_offsets.push_back(item.cast<SymbolicScalar>());
            }
            return Distributed::ShmemView(operand, shapes, symbolic_newValidShapes, symbolic_offsets);
        },
        py::arg("operand"), py::arg("shapes"), py::arg("newValidShapes"), py::arg("newOffsets"),
        "Create shmem view with valid shapes and offsets.");

    m.def(
        "ShmemPut",
        [](const Tensor& src, const ShmemTensor& dst, const SymbolicScalar& dstRank, Distributed::AtomicType putOp,
           const Tensor& pred) { return Distributed::ShmemPut(src, dst, dstRank, putOp, pred); },
        py::arg("src"), py::arg("dst"), py::arg("dstRank"), py::arg("putOp"), py::arg("pred"),
        "Put tensor to shmem with rank.");

    m.def(
        "ShmemGet",
        [](const ShmemTensor& src, const SymbolicScalar& srcRank, const Tensor& pred,
           DataType targetDataType = DataType::DT_BOTTOM) {
            return Distributed::ShmemGet(src, srcRank, pred, targetDataType);
        },
        py::arg("src"), py::arg("srcRank"), py::arg("pred"), py::arg("targetDataType") = DataType::DT_BOTTOM,
        "Get shmem data with rank.");

    m.def(
        "ShmemSignal",
        [](const ShmemTensor& src, const SymbolicScalar& srcRank, const SymbolicScalar& targetRank, int32_t signal,
           Distributed::AtomicType sigOp,
           const Tensor& pred) { return Distributed::ShmemSignal(src, srcRank, targetRank, signal, sigOp, pred); },
        py::arg("src"), py::arg("srcRank"), py::arg("targetRank"), py::arg("signal"), py::arg("sigOp"), py::arg("pred"),
        "Signal shmem with consumer rank.");

    m.def(
        "ShmemSignalAll",
        [](const ShmemTensor& src, const SymbolicScalar& srcRank, int32_t signal, Distributed::AtomicType sigOp,
           const Tensor& pred) { return Distributed::ShmemSignalAll(src, srcRank, signal, sigOp, pred); },
        py::arg("src"), py::arg("srcRank"), py::arg("signal"), py::arg("sigOp"), py::arg("pred"),
        "Signal all ranks in shmem.");

    m.def(
        "ShmemWaitUntil",
        [](const ShmemTensor& src, const SymbolicScalar& srcRank, OpType cmp, int32_t cmpValue, bool clearSignal,
           const Tensor& pred) { return Distributed::ShmemWaitUntil(src, srcRank, cmp, cmpValue, clearSignal, pred); },
        py::arg("src"), py::arg("srcRank"), py::arg("cmp"), py::arg("cmpValue"), py::arg("clearSignal"),
        py::arg("pred"), "Wait shmem signal.");

    m.def(
        "ShmemClearData", [](const ShmemTensor& src, Tensor& pred) { return Distributed::ShmemClearData(src, pred); },
        py::arg("src"), py::arg("pred"), "Clear shmem data.");

    m.def(
        "ShmemClearSignal",
        [](const ShmemTensor& src, Tensor& pred) { return Distributed::ShmemClearSignal(src, pred); }, py::arg("src"),
        py::arg("pred"), "Clear shmem signal.");

    m.def(
        "ShmemBarrier", [](const ShmemTensor& src, const Tensor& pred) { return Distributed::ShmemBarrier(src, pred); },
        py::arg("src"), py::arg("pred"), "Barrier on shmem.");

    m.def(
        "ShmemLoad",
        [](const ShmemTensor& src, const SymbolicScalar& srcRank, const Tensor& pred,
           DataType nonShmemDataType = DataType::DT_BOTTOM) {
            return Distributed::ShmemLoad(src, srcRank, pred, nonShmemDataType);
        },
        py::arg("src"), py::arg("srcRank"), py::arg("pred"), py::arg("nonShmemDataType") = DataType::DT_BOTTOM,
        "Load shmem data to local.");

    m.def(
        "ShmemStore",
        [](const Tensor& src, const ShmemTensor& dst, const SymbolicScalar& dstRank, Distributed::AtomicType putOp,
           const Tensor& pred) { return Distributed::ShmemStore(src, dst, dstRank, putOp, pred); },
        py::arg("src"), py::arg("dst"), py::arg("dstRank"), py::arg("putOp"), py::arg("pred"),
        "Store local tensor to shmem.");

    m.def(
        "GetSymbolicScalarPeId", [](std::string group) { return GetHcclRankId(group); }, py::arg("group"),
        "Get local rank id by groupname.");

    py::module_ dist = m.def_submodule("dist");
#ifdef BUILD_WITH_CANN // mirrors the window_context.cpp guard; keeps no-CANN builds linking
    py::class_<WindowContext, std::shared_ptr<WindowContext>>(dist, "Window", py::dynamic_attr())
        .def("rank", &WindowContext::Rank, "This rank's index in the group.")
        .def("nrank", &WindowContext::NRank, "Group size.")
        .def("data_ptr", &WindowContext::DataPtr, "Device address of the device-side Window descriptor (host handle).")
        .def("__str__", &WindowContext::ToString)
        .def(
            "close",
            [](WindowContext& win) {
                // Collective teardown blocks on peers; don't stall other Python threads.
                py::gil_scoped_release gil;
                win.Close();
            },
            "Release resources; all-rank collective.");

    py::enum_<CommProtocol>(dist, "CommProtocol",
                            "Physical link protocol (HCOMM CommProtocol). Distinct from Protocol, which selects the "
                            "access plane of a registered memory region (UB_MEM / URMA).")
        .value("HCCS", CommProtocol::HCCS)
        .value("ROCE", CommProtocol::ROCE)
        .value("PCIE", CommProtocol::PCIE)
        .value("SIO", CommProtocol::SIO)
        .value("UB_CTP", CommProtocol::UB_CTP)
        .value("UBC_TP", CommProtocol::UBC_TP)
        .value("UB_MEM", CommProtocol::UB_MEM)
        .value("UBOE", CommProtocol::UBOE)
        .value("HCCS_ONLY", CommProtocol::HCCS_ONLY)
        .value("UB_RTP", CommProtocol::UB_RTP);

    py::enum_<EndpointLocation>(dist, "EndpointLocation", "Location of a link endpoint (HCOMM EndpointLocType).")
        .value("DEVICE", EndpointLocation::DEVICE)
        .value("HOST", EndpointLocation::HOST);

    py::enum_<AddressType>(dist, "AddressType", "Address family of a link endpoint (HCOMM CommAddrType).")
        .value("IPV4", AddressType::IPV4)
        .value("IPV6", AddressType::IPV6)
        .value("ID", AddressType::ID)
        .value("EID", AddressType::EID);

    py::class_<Endpoint>(dist, "Endpoint", "One endpoint of a directional link.")
        .def_readonly("rank", &Endpoint::rank, "Process-group-local rank the endpoint belongs to.")
        .def_readonly("location", &Endpoint::location, "Whether the endpoint lives on a device or the host.")
        .def_property_readonly(
            "device_id",
            [](const Endpoint& endpoint) -> py::object {
                return endpoint.deviceId < 0 ? py::none() : py::cast(endpoint.deviceId);
            },
            "Physical device id when location is DEVICE and the vendor reports it; None otherwise.")
        .def_readonly("address_type", &Endpoint::addressType, "Address family of address.")
        .def_property_readonly(
            "address", [](const Endpoint& endpoint) { return endpoint.ToString(); },
            "Textual address: dotted IPv4, colon-separated IPv6, \"id <decimal>\" for ID, "
            "\"eid <hex>\" for EID.");

    py::class_<Link>(dist, "Link", "A directional link originating from the queried rank (HCOMM CommLink).")
        .def_readonly("src", &Link::src, "Endpoint the link originates from.")
        .def_readonly("dst", &Link::dst, "Endpoint the link terminates at.")
        .def_readonly("protocol", &Link::protocol, "Physical link protocol.")
        .def_readonly("hops", &Link::hops, "Link hop count; greater than 1 means the fabric forwards it.");

    py::class_<NetworkLayer>(dist, "NetworkLayer", "One network layer of the rank graph.")
        .def_readonly("id", &NetworkLayer::id, "Network layer id.")
        .def_readonly("type", &NetworkLayer::type, "Topology type of the layer.")
        .def_property_readonly(
            "ranks", [](const NetworkLayer& layer) { return ToTuple(layer.ranks); },
            "Ranks reachable from this rank's group on the layer, in ascending rank id order.")
        .def_property_readonly(
            "links", [](const NetworkLayer& layer) { return ToTuple(layer.links); },
            "Links originating from the queried rank, grouped by ascending dst.rank; links to the same peer keep "
            "HCOMM order.");

    py::class_<Topology>(dist, "Topology",
                         "Owned snapshot of the local rank's HCCL rank-graph topology. Accessors do not query HCOMM "
                         "again, so the snapshot stays valid after the communicator is destroyed.")
        .def_readonly("rank", &Topology::rank, "This rank's index in the process group.")
        .def_readonly("rank_size", &Topology::rankSize, "Process-group size.")
        .def_property_readonly(
            "layers", [](const Topology& topology) { return ToTuple(topology.layers); },
            "Network layers, sorted by ascending layer id.")
        .def("get_layer", &Topology::GetLayer, py::arg("layer"),
             "Snapshot of the layer with id layer; raises ValueError when absent.")
        .def(
            "get_links",
            [](const Topology& topology, int32_t peer, int32_t layer, std::optional<CommProtocol> protocol) {
                return ToTuple(topology.GetLinks(peer, layer, protocol));
            },
            py::arg("peer"), py::kw_only(), py::arg("layer") = -1, py::arg("protocol") = py::none(),
            "Links from this rank to peer, optionally restricted to a layer and protocol; raises ValueError for an "
            "out-of-range peer or an absent layer. Results follow ascending layer id order, preserving HCOMM link "
            "order within each layer.")
        .def("__str__", &Topology::ToString, "Human-readable topology report, one section per network layer.");

    dist.def(
        "create_window",
        [](int32_t rank, int32_t nrank, int64_t streamAddr, const std::string& hcclGroupName, const std::string& name,
           const std::vector<std::tuple<int64_t, int64_t, int32_t>>& memories, int32_t layer, const py::object& links) {
            auto win = CreateWindow(rank, nrank, streamAddr, hcclGroupName, name, layer);
            const auto tagPrefix = name.empty() ? hcclGroupName : name;
            for (size_t index = 0; index < memories.size(); ++index) {
                const auto& [tensorAddr, size, protocol] = memories[index];
                win->RegisterMemory(tensorAddr, size, tagPrefix + "_mem" + std::to_string(index), protocol);
            }
            std::vector<std::vector<Link>> linkGroups;
            if (!links.is_none()) {
                const auto outer = links.cast<py::sequence>();
                linkGroups.reserve(py::len(outer));
                for (const auto groupItem : outer) {
                    const auto inner = py::reinterpret_borrow<py::sequence>(groupItem);
                    std::vector<Link> groupLinks;
                    groupLinks.reserve(py::len(inner));
                    for (const auto linkItem : inner) {
                        groupLinks.push_back(linkItem.cast<const Link&>());
                    }
                    linkGroups.push_back(std::move(groupLinks));
                }
            }
            win->SetLinkGroups(std::move(linkGroups));
            {
                // The connect collective blocks on all ranks; don't stall other Python threads.
                py::gil_scoped_release gil;
                win->Connect();
            }
            return win;
        },
        py::arg("rank"), py::arg("nrank"), py::arg("stream"), py::arg("hccl_name"), py::arg("name") = std::string(),
        py::arg("memories") = std::vector<std::tuple<int64_t, int64_t, int32_t>>{}, py::arg("layer") = -1,
        py::arg("links") = py::none(),
        "Create and connect a symmetric window for the requested layer; each (addr, size, protocol) entry is "
        "registered in list order before the connect collective. links is the URMA channel plan: an ordered list "
        "of link groups, each group sharing one local submission queue/jetty.");

    dist.def("get_topology", &GetTopology, py::arg("hccl_name"), py::arg("layer") = -1,
             "Owned, host-side snapshot of an HCCL comm's rank graph: rank/rank_size and per net layer its topology "
             "type, the ranks reachable from this rank's group, and links originating from this rank. layer = -1 "
             "queries every layer.");
#endif
}

} // namespace pypto
