#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU tests for window creation and collective link validation."""

from __future__ import annotations

from types import SimpleNamespace

import pypto_pro.language.distribute as pld
import pytest


class FakeTensor:
    def __init__(self, *, device_type="npu", contiguous=True, nbytes=512):
        self.device = SimpleNamespace(type=device_type)
        self.nbytes = nbytes
        self._contiguous = contiguous

    def is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return 0x1000


class FakeGroup:
    def __init__(self, rank=0, size=2):
        self._rank = rank
        self._size = size

    def rank(self):
        return self._rank

    def size(self):
        return self._size


def _patch_create_window(monkeypatch):
    import torch

    calls = []

    class FakeDist:
        @staticmethod
        def create_window(*args):
            calls.append(args)
            return SimpleNamespace(rank=args[0], nrank=args[1])

    monkeypatch.setattr(torch, "Tensor", FakeTensor)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: SimpleNamespace(npu_stream=7)),
                        raising=False)
    monkeypatch.setattr(pld, "pypto_impl", SimpleNamespace(dist=FakeDist))
    monkeypatch.setattr(pld, "_get_hccl_name", lambda group: "fake_comm")
    return calls


def test_create_window_forwards_links_to_binding(monkeypatch):
    calls = _patch_create_window(monkeypatch)
    links = [[SimpleNamespace(tag="a")], [SimpleNamespace(tag="b")]]
    win = pld.create_window(FakeGroup(1, 4), name="win", memories=[(FakeTensor(), pld.Protocol.URMA)],
                            layer=2, links=links)
    assert len(calls) == 1
    args = calls[0]
    assert args[:5] == (1, 4, 7, "fake_comm", "win")
    assert args[5] == [(0x1000, 512, int(pld.Protocol.URMA))]
    assert args[6] == 2
    assert args[7] is links
    assert isinstance(win, SimpleNamespace)


def test_create_window_delegates_missing_links_to_binding(monkeypatch):
    # Plan validation is owned by C++ (WindowContext::Connect); Python passes None through.
    calls = _patch_create_window(monkeypatch)
    pld.create_window(FakeGroup(0, 2), memories=[(FakeTensor(), pld.Protocol.URMA)])
    assert calls[0][-1] is None


def test_create_window_accepts_roce_memory_plane(monkeypatch):
    calls = _patch_create_window(monkeypatch)
    pld.create_window(FakeGroup(0, 2), memories=[(FakeTensor(), pld.Protocol.ROCE)])
    assert calls[0][5] == [(0x1000, 512, int(pld.Protocol.ROCE))]


@pytest.mark.parametrize("memories,exc_type,match", [
    (["not-a-pair"], TypeError, "must be a .tensor, protocol. pair"),
    ([(object(), pld.Protocol.URMA)], TypeError, "must be a torch.Tensor"),
    ([(FakeTensor(device_type="cpu"), pld.Protocol.URMA)], ValueError, "must live on an NPU device"),
    ([(FakeTensor(contiguous=False), pld.Protocol.URMA)], ValueError, "must be contiguous"),
    ([(FakeTensor(), 0)], ValueError, "must select UB_MEM"),
    ([(FakeTensor(), 8)], ValueError, "must select UB_MEM"),
])
def test_create_window_memory_validation(monkeypatch, memories, exc_type, match):
    calls = _patch_create_window(monkeypatch)
    with pytest.raises(exc_type, match=match):
        pld.create_window(FakeGroup(), memories=memories)
    assert calls == []


def _link(src, dst, rail=0, protocol=pld.CommProtocol.UB_CTP):
    def endpoint(rank):
        return SimpleNamespace(rank=rank, location=pld.EndpointLocation.DEVICE, device_id=rank,
                               address_type=pld.AddressType.EID, address=f"eid {rank}-{rail}")

    return SimpleNamespace(src=endpoint(src), dst=endpoint(dst), protocol=protocol)


def test_validate_links(monkeypatch):
    import torch.distributed as dist

    def topology(group):
        rank = group.rank()
        peer = 1 - rank
        high = [_link(rank, peer), _link(rank, peer, 1), _link(rank, peer, protocol=pld.CommProtocol.UB_MEM)]
        low = [high[-1]] if rank == 0 or symmetric else []
        return SimpleNamespace(layers=[SimpleNamespace(id=1, links=high), SimpleNamespace(id=0, links=low)])

    def gather(out, local, group):
        out[group.rank()] = local
        out[1] = remote

    monkeypatch.setattr(pld, "Link", SimpleNamespace)
    monkeypatch.setattr(pld, "get_topology", topology)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    symmetric = True
    a, b = _link(0, 1), _link(0, 1, 1)
    x, y = _link(1, 0), _link(1, 0, 1)
    group = FakeGroup()
    remote = pld._local_link_plan(FakeGroup(1), [[x], [x], [y]])
    assert pld.validate_links(group, [[a, a], [b]]) is None

    remote = pld._local_link_plan(FakeGroup(1), [[y], [x], [x]])
    with pytest.raises(ValueError, match="deadlock"):
        pld.validate_links(group, [[a, a], [b]])

    for links, message in [
        ([[a], [b]], "URMA"),
        ([[a, a, a]], "URMA"),
        ([[a, b]], "local endpoint"),
        ([[x]], "topology"),
        ([[_link(0, 1, 2)]], "topology"),
        ([[_link(0, 1, protocol=pld.CommProtocol.ROCE)]], "topology"),
        ([[]], "empty"),
        ([], "empty"),
    ]:
        with pytest.raises(ValueError, match=message):
            pld.validate_links(group, links)

    symmetric = False
    remote = pld._local_link_plan(FakeGroup(1), [[x]])
    with pytest.raises(ValueError, match="UB_MEM"):
        pld.validate_links(group, [[a]])

    remote = "links[0] must not be empty"
    with pytest.raises(ValueError, match="rank 1: .*empty"):
        pld.validate_links(group, [[a]])


@pytest.mark.parametrize("offsets, blocked_group", [
    pytest.param((1, 2, 3), 0, id="ring_order"),
    pytest.param((1, -1), 0, id="ring_subset"),
    pytest.param((2, 1, -1), 1, id="ring_after_first_group"),
])
def test_validate_links_rejects_ring_deadlock(monkeypatch, offsets, blocked_group):
    import torch.distributed as dist

    def topology(group):
        rank = group.rank()
        links = [_link(rank, peer) for peer in range(4) if peer != rank]
        return SimpleNamespace(layers=[SimpleNamespace(id=0, links=links)])

    def gather(out, local, group):
        out[0] = local
        for rank in range(1, 4):
            out[rank] = pld._local_link_plan(FakeGroup(rank, 4), plans[rank])

    monkeypatch.setattr(pld, "Link", SimpleNamespace)
    monkeypatch.setattr(pld, "get_topology", topology)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    links = [[_link(rank, (rank + offset) % 4) for offset in offsets] for rank in range(4)]
    plans = [[[link] for link in row] for row in links]
    with pytest.raises(ValueError, match=rf"deadlock.*rank \d+ links\[{blocked_group}\]"):
        pld.validate_links(FakeGroup(0, 4), plans[0])

    # Submitting all peers together or in ascending rank order breaks the cycle.
    for plan in plans:
        plan.sort(key=lambda queue: queue[0].dst.rank)
    assert pld.validate_links(FakeGroup(0, 4), plans[0]) is None
    plans = [[row] for row in links]
    assert pld.validate_links(FakeGroup(0, 4), plans[0]) is None


def test_validate_links_roce_and_scale_out(monkeypatch):
    import torch.distributed as dist

    def topology_roce_only(group):
        rank = group.rank()
        peer = 1 - rank
        link = _link(rank, peer, protocol=pld.CommProtocol.ROCE)
        return SimpleNamespace(layers=[SimpleNamespace(id=0, links=[link])])

    def gather(out, local, group):
        out[group.rank()] = local
        out[1] = remote

    monkeypatch.setattr(pld, "Link", SimpleNamespace)
    monkeypatch.setattr(pld, "get_topology", topology_roce_only)
    monkeypatch.setattr(dist, "all_gather_object", gather)

    a = _link(0, 1, protocol=pld.CommProtocol.ROCE)
    x = _link(1, 0, protocol=pld.CommProtocol.ROCE)
    group = FakeGroup()
    remote = pld._local_link_plan(FakeGroup(1), [[x]])
    assert pld.validate_links(group, [[a]]) is None

    b = _link(0, 1)
    with pytest.raises(ValueError, match="one link protocol"):
        pld.validate_links(group, [[a, b]])

    remote = pld._local_link_plan(FakeGroup(1), [[x], [x]])
    with pytest.raises(ValueError, match="ROCE link"):
        pld.validate_links(group, [[a]])


@pytest.mark.parametrize("protocol", [pld.CommProtocol.UBC_TP, pld.CommProtocol.UB_RTP])
def test_validate_links_accepts_shared_queue_ub_protocols(monkeypatch, protocol):
    import torch.distributed as dist

    def topology(group):
        rank = group.rank()
        peer = 1 - rank
        return SimpleNamespace(
            layers=[SimpleNamespace(id=0, links=[_link(rank, peer, protocol=protocol)])]
        )

    def gather(out, local, group):
        out[group.rank()] = local
        out[1] = remote

    monkeypatch.setattr(pld, "Link", SimpleNamespace)
    monkeypatch.setattr(pld, "get_topology", topology)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    a = _link(0, 1, protocol=protocol)
    x = _link(1, 0, protocol=protocol)
    group = FakeGroup()
    remote = pld._local_link_plan(FakeGroup(1), [[x]])
    assert pld.validate_links(group, [[a]]) is None
