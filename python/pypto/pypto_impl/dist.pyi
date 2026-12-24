# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import enum
from collections.abc import Sequence


class Window:
    """Symmetric window registered on an HCCL comm (host-side handle)."""

    def rank(self) -> int: ...
    def nrank(self) -> int: ...
    def data_ptr(self) -> int: ...
    def close(self) -> None: ...
    def __str__(self) -> str: ...


class CommProtocol(enum.IntEnum):
    """Physical link protocol (HCOMM CommProtocol)."""

    HCCS = 0
    ROCE = 1
    PCIE = 2
    SIO = 3
    UB_CTP = 4
    UBC_TP = 5
    UB_MEM = 6
    UBOE = 7
    HCCS_ONLY = 8
    UB_RTP = 9


class EndpointLocation(enum.IntEnum):
    """Location of a link endpoint (HCOMM EndpointLocType)."""

    DEVICE = 0
    HOST = 1


class AddressType(enum.IntEnum):
    """Address family of a link endpoint (HCOMM CommAddrType)."""

    IPV4 = 0
    IPV6 = 1
    ID = 2
    EID = 3


class Endpoint:
    """One endpoint of a directional link."""

    rank: int
    location: EndpointLocation
    device_id: int | None
    address_type: AddressType
    address: str


class Link:
    """A directional link originating from the queried rank (HCOMM CommLink)."""

    src: Endpoint
    dst: Endpoint
    protocol: CommProtocol
    hops: int


class NetworkLayer:
    """One network layer of the rank graph."""

    id: int
    type: str
    ranks: tuple[int, ...]
    links: tuple[Link, ...]


class Topology:
    """Owned snapshot of the local rank's HCCL rank-graph topology."""

    rank: int
    rank_size: int
    layers: tuple[NetworkLayer, ...]

    def get_layer(self, layer: int) -> NetworkLayer: ...
    def get_links(
        self, peer: int, *, layer: int = ..., protocol: CommProtocol | None = ...
    ) -> tuple[Link, ...]: ...
    def __str__(self) -> str: ...


def create_window(
    rank: int,
    nrank: int,
    stream: int,
    hccl_name: str,
    name: str = ...,
    memories: Sequence[tuple[int, int, int]] = ...,
    layer: int = ...,
    links: Sequence[Sequence[Link]] | None = ...,
) -> Window: ...


def get_topology(hccl_name: str, layer: int = ...) -> Topology: ...
