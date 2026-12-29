# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

from collections.abc import Sequence
import enum
from graphlib import CycleError, TopologicalSorter
from typing import TYPE_CHECKING

from pypto import pypto_impl
from pypto_pro.ir.op._op_registry import register_struct_impl
from pypto_pro.ir.op.dist_ops import BufferChannelBuilder, ChannelBuilder, WindowBuilder

from ._api import Struct, _api_decl
from .typing import Ptr
from .typing.struct import declare_struct, struct

if TYPE_CHECKING:
    import torch.distributed as dist

__all__ = [
    "create_window",
    "get_topology",
    "validate_links",
    "barrier",
    "channel",
    "buffer_channel",
    "remote_ptr",
    "remote_tensor",
    "Window",
    "Channel",
    "UrmaChannel",
    "RoceChannel",
    "BufferChannel",
    "UrmaBufferChannel",
    "RoceBufferChannel",
    "CHANNEL_UB_BYTES",
    "Protocol",
    "UrmaOption",
    "ReduceOp",
    "Topology",
    "NetworkLayer",
    "Link",
    "Endpoint",
    "CommProtocol",
    "EndpointLocation",
    "AddressType",
]

Window = pypto_impl.dist.Window
declare_struct(Window, external=True)
_ORIG_WINDOW_CLOSE = Window.close


def _close_window(win):
    """Close the window, then release the tensors :func:`create_window` pinned in place."""
    _ORIG_WINDOW_CLOSE(win)
    setattr(win, "_memory_refs", None)


setattr(Window, "close", _close_window)

Topology = pypto_impl.dist.Topology
NetworkLayer = pypto_impl.dist.NetworkLayer
Link = pypto_impl.dist.Link
Endpoint = pypto_impl.dist.Endpoint
CommProtocol = pypto_impl.dist.CommProtocol
EndpointLocation = pypto_impl.dist.EndpointLocation
AddressType = pypto_impl.dist.AddressType

_UB_LINK_PROTOCOLS = (CommProtocol.UB_CTP, CommProtocol.UBC_TP, CommProtocol.UB_RTP)


class ReduceOp(enum.IntEnum):
    """Element-wise reduction mode of :meth:`Channel.read_reduce` and :meth:`Channel.write_reduce`.

    The values are the engine's wire codes; the declaration order is locked to the
    vendor enum.
    """

    MAX = 0x8
    MIN = 0x9
    SUM = 0xA


class Protocol(enum.IntFlag):
    """Engine plane selection for a registered memory region: UB_MEM (direct peer-VA),
    URMA (jetty/WQE), ROCE (RoCE RMA). Combine with ``|`` to register on multiple planes.

    ``pld.channel(..., protocol=...)`` also uses URMA / ROCE as its compile-time
    channel-type selector.
    """

    UB_MEM = 1
    URMA = 2
    ROCE = 4


class UrmaOption(enum.IntFlag):
    """URMA WQE control flags (subset of ``WqeEntry`` in hcomm_common.h).

    The value is the packed WQE flag byte (``odr:3, fence:1, cqe:1``), keeping the hcomm
    bit layout; the ``se`` and ``inlineEn`` bits are not exposed. These flags matter only
    on the UB_CTP/URMA plane — on RoCE only ``FENCE`` and ``CQE`` take effect.

    Attributes:
        ODR_NONE: ``odr[1:0]=00``; no execution-order requirement between WQEs.
        ODR_RELAX: ``odr[1:0]=01``; relaxed execution order — a later WQE may start before
            an earlier one completes. Mutually exclusive with ``ODR_STRONG``.
        ODR_STRONG: ``odr[1:0]=10``; strong execution order — WQEs execute in issue order.
            Mutually exclusive with ``ODR_RELAX``.
        ODR_IN_ORDER_COMPLETION: ``odr[2]=1``; completion records (CQEs) are reported in
            issue order.
        FENCE: the WQE waits for all previously issued WQEs to complete before it runs.
        CQE: request one completion record. Required for standalone channel operations.
            Buffered appends ignore this bit and request one completion per batch at submit.
        DEFAULT: hcomm's ``URMA_DEFAULT_CFG`` (``0x2D``): relaxed execution order,
            in-order completion, fenced, one completion record.
    """

    ODR_NONE = 0  # odr[1:0]=00: WQEs may execute in any order
    ODR_RELAX = 1 << 0  # odr[1:0]=01: relaxed execution order
    ODR_STRONG = 1 << 1  # odr[1:0]=10: strong (issue) execution order
    ODR_IN_ORDER_COMPLETION = 1 << 2  # odr[2]=1: CQEs reported in issue order
    FENCE = 1 << 3  # wait for all previously issued WQEs to complete
    CQE = 1 << 5  # generate one completion record per WQE

    DEFAULT = ODR_RELAX | ODR_IN_ORDER_COMPLETION | FENCE | CQE  # 0x2D, URMA_DEFAULT_CFG


CHANNEL_UB_BYTES = 256  # one channel's UB scratch (peer descriptor + queue bookkeeping + WQE)


@struct(external=True)
class Channel:
    """Device-side handle of one write-engine channel.

    Built by :func:`channel` or ``pld.Channel()`` inside a kernel. The parser intercepts
    the methods below; like every ``@_api_decl`` API they raise outside a kernel.
    """

    # -- declarations only: calls dispatch to ChannelBuilder methods

    @_api_decl
    def init(self, handle: int, ub_buf: int, /) -> None:
        """Initialize an existing Channel object in place (device-only).

        Args:
            handle: channel resource handle returned by ``win.channel_at(...)``.
            ub_buf: UB scratch byte address, at least ``pld.CHANNEL_UB_BYTES`` (256) bytes,
                64-byte aligned and not overlapping any Tile or another channel's scratch.
                A scalar address expression such as ``UB_BASE + i * 256`` is accepted.
        """

    @_api_decl
    def remote_ptr(self, tensor) -> Ptr:
        """URMA-plane address of a region registered on this channel (device-only).

        ``tensor`` is a kernel tensor parameter registered with URMA in
        :func:`create_window`'s ``memories``, or a ``pl.Ptr`` inside such a
        tensor. The channel resolves the matching local buffer and returns the peer
        address of the same byte, typed like the source. Resolve once and reuse the
        result for :meth:`write`.

        The returned address is a peer VA for jetty WQEs; it is **not** dereferenceable
        by ``pl.load``/``pl.store``. Use ``pld.remote_ptr`` for the UB_MEM plane.
        """

    @_api_decl
    def write(self, dst, src, /, *, submit: bool = True,
              timeout: int | None = None,
              option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Async write into the channel's peer window (device-only).

        The destination peer is fixed when the channel is opened
        (``pld.channel(win, buf, index=...)`` selects the user's link plan entry).
        ``dst`` is a remote pointer from :meth:`remote_ptr` (or advanced
        from one with pointer arithmetic). ``src`` is a local GM tensor (<= 256 MiB,
        byte length a multiple of 32; larger transfers must be split by the caller —
        the limit is asserted in sanitizer builds) or one scalar word of the
        destination dtype. ``submit=False`` stages the WQE for a later
        :meth:`submit`; ``True`` (default) publishes it.

        ``option`` controls the WQE control flags of the issued WQEs. The scalar
        form always sets ``inlineEn`` (no SGE), so ``option`` only contributes its
        order/fence/completion bits there.
        """

    @_api_decl
    def read(self, dst, src, /, *, submit: bool = True,
             timeout: int | None = None,
             option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Async read from the channel's peer window into a local tensor (device-only).

        ``src`` is a remote pointer from :meth:`remote_ptr` (or advanced from one
        with pointer arithmetic); ``dst`` is a local GM tensor receiving the bytes
        (<= 256 MiB, byte length a multiple of 32; larger transfers must be split by
        the caller — the limit is asserted in sanitizer builds). The engine writes
        ``dst``, so its contents are readable only after :meth:`drain`.
        ``submit=False`` stages the WQE for a later :meth:`submit`; ``True``
        (default) publishes it.
        ``option`` controls the WQE control flags of the issued WQEs.
        """

    @_api_decl
    def write_reduce(self, dst, src, /, *, op: ReduceOp, submit: bool = True,
                     timeout: int | None = None,
                     option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Async engine-side reduction of a local tensor into the peer's window (device-only).

        Element-wise reduces ``src`` (a local GM tensor) into the remote ``dst``
        pointer per ``op`` — ``pld.ReduceOp.SUM/MAX/MIN``. Supported dtypes:
        int8/int16/int32/uint32/float16/float32/bfloat16. At most 256 MiB per call
        (one WQE; larger transfers must be split by the caller — the limit is
        asserted in sanitizer builds). Concurrent reduces from several ranks into
        one target are hardware-serialized; the result is not ordered against other
        engine ops — :meth:`drain` first.
        ``submit=False`` stages the WQE for a later :meth:`submit`. ``option``
        controls the WQE control flags; the engine's UDF flag for the reduce fields
        is always set on top of it.
        """

    @_api_decl
    def read_reduce(self, dst, src, /, *, op: ReduceOp, submit: bool = True,
                    timeout: int | None = None,
                    option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Async reduce-on-read from the peer's window into a local tensor (device-only).

        Reads remote ``src`` and accumulates it into local ``dst`` per ``op``
        (``pld.ReduceOp.SUM/MAX/MIN``). Source and destination dtypes must match.
        Supported dtypes: int8/int16/int32/uint32/float16/float32/bfloat16.
        At most 256 MiB per call; split larger transfers. Read ``dst`` only after
        :meth:`drain`.

        Accumulations into one target are serialized but unordered across peers:
        strong placement only orders one peer's work-queue chain, so drain one
        peer at a time for a fixed order.
        ``submit=False`` stages the WQE for :meth:`submit`. ``option`` sets the WQE
        flags; the reduce UDF flag is added automatically.
        """

    @_api_decl
    def atomic_fetch_add(self, dst, fetch, val, /, *, submit: bool = True,
                   timeout: int | None = None,
                   option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Remote fetch-and-add of one aligned integer word (device-only).

        ``dst`` is a remote pointer to the target word (int32/uint32/int64/uint64,
        naturally aligned — misaligned destinations trap). The engine adds ``val``
        and writes the **previous** remote value into ``fetch``, a local one-element
        GM tensor of the same dtype — readable only after :meth:`drain`.
        ``submit=False`` stages the WQE for a later :meth:`submit`. ``option``
        controls the WQE control flags of the issued WQEs.
        """

    @_api_decl
    def atomic_cas(self, dst, fetch, expected, desired, /, *, submit: bool = True,
                   timeout: int | None = None,
                   option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Remote compare-and-swap of one aligned integer word (device-only).

        Swaps ``desired`` into ``dst`` when the remote word equals ``expected``
        and writes the **previous** value into ``fetch`` (local one-element tensor,
        same dtype) either way — success iff ``fetch == expected``. The target must
        be naturally aligned; misaligned destinations trap. Readable only after
        :meth:`drain`. ``submit=False`` stages the WQE for a later :meth:`submit`.
        ``option`` controls the WQE control flags of the issued WQEs.
        """

    @_api_decl
    def write_notify(self, dst, src, signal, val, /, *,
                     submit: bool = True,
                     timeout: int | None = None,
                     option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Fused write whose completion writes the signal in hardware (device-only).

        ``dst`` is a remote pointer from :meth:`remote_ptr`. ``signal`` is the
        peer's URMA address of a 64-bit signal word — resolve it with
        ``ch.remote_ptr(signal_tensor)`` (use an int64/uint64 tensor) and offset it
        with ``ptr + offset`` for a slot. The hardware notify value is a ``uint64_t``
        written as an 8-byte word, so the target must provide an aligned 64-bit
        word; a 32-bit pointer is rejected. The framework cannot verify that
        ``signal`` came from :meth:`remote_ptr`. Hardware writes ``val`` to that
        address when the payload lands, so data is visible before the signal —
        never spell this as a write followed by a separate signal write. ``src`` must be a local GM
        tensor of at most 256 MiB (larger transfers must be split by the caller —
        the limit is asserted in sanitizer builds) and has no scalar form.
        ``submit=False`` stages the WQE for a later :meth:`submit`; ``True``
        (default) publishes it. ``option`` controls the WQE control flags of the
        fused write WQE.
        """

    @_api_decl
    def nop(self, /, *, submit: bool = True,
            timeout: int | None = None,
            option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Post a one-WQEBB NOP WQE (device-only).

        The NOP transfers no data. The wire opcode is the vendor NOP (0x11):
        ``option`` supports ``ODR``/``FENCE``/``CQE`` only and a standalone post
        must include ``CQE`` (every post accounts one completion for
        :meth:`drain`). ``submit=False`` stages the WQE for a later :meth:`submit`;
        ``True`` (default) publishes it.
        """

    @_api_decl
    def sq_pi(self) -> int:
        """SQ producer index in WQEBBs (includes ``submit=False`` posts)."""

    @_api_decl
    def sq_ci(self) -> int:
        """Reclaimed SQ index in WQEBBs; advances when :meth:`drain`, :meth:`try_drain`,
        or capacity-pressure reclaim consumes CQEs."""

    @_api_decl
    def sq_depth(self) -> int:
        """SQ capacity in WQEBBs."""

    @_api_decl
    def cq_pi(self) -> int:
        """Expected CQE count."""

    @_api_decl
    def cq_ci(self) -> int:
        """Consumed CQE count; advances when :meth:`drain`, :meth:`try_drain`, or
        capacity-pressure reclaim consumes CQEs."""

    @_api_decl
    def cq_depth(self) -> int:
        """CQ capacity in CQEs."""

    @_api_decl
    def submit(self, *, num_wqebb: int | None = None, num_cqe: int | None = None) -> int:
        """Publish WQEs (doorbell) and return the new CQ PI (device-only).

        The return value is the expected CQE count after publication, suitable as the
        ``target`` of :meth:`drain`. Without arguments, publish the current head and
        return the current :meth:`cq_pi`. With ``num_wqebb``/``num_cqe``, positioned
        publish: the caller produced ``num_wqebb`` WQEBBs at the current
        :meth:`sq_pi` without advancing the head, and the interval requests
        ``num_cqe`` completions. The interval must fit the free SQ space
        (``sq_depth - (sq_pi - sq_ci)``) before the caller writes it. Advances the
        head by ``num_wqebb``, adds ``num_cqe`` expected completions, rings, and
        returns the new :meth:`cq_pi`. ``num_cqe`` must not exceed ``num_wqebb``
        (checked at parse time for constants and on device otherwise); a zero-WQEBB
        call is a plain doorbell.

        ``submit=False`` posts defer publication only while the SQ and CQ have room:
        a post that would overflow either ring first publishes the WQEs staged so far.
        """

    @_api_decl
    def drain(self, *, timeout: int | None = None, target: int | None = None) -> None:
        """Wait for engine completion of this channel's writes (device-only).

        Same scope as :meth:`submit`. ``target`` is an absolute CQE index to wait for
        (default :meth:`cq_pi`). ``timeout`` is a compile-time device-cycle bound in
        [0, 2^63-1]; expiry traps the AIV. ``None`` waits forever, ``0`` traps unless
        the channel is already complete. :meth:`drain` never publishes WQEs staged
        with ``submit=False``: they need :meth:`submit`, or a later post that runs out
        of queue capacity.
        """

    @_api_decl
    def try_drain(self, *, max: int | None = None) -> int:
        """Reclaim ready CQEs without waiting (device-only).

        Consumes contiguous ready CQEs until the first not-ready entry. ``max`` is an
        integer in [0, 2^31-1] capping the count; ``0`` or ``None`` (default) reclaims
        all ready entries. Invalid values are rejected at parse time for constants and
        checked in sanitizer builds otherwise. Returns the uint32 CQ CI position
        (unchanged without progress), comparable with :meth:`submit` tickets using
        wrap-aware order. An error CQE traps like :meth:`drain`; does not publish
        ``submit=False`` WQEs.
        """

    @_api_decl
    def lock(self) -> None:
        """Take the channel's cross-AIV lock (device-only).

        Spins on the channel's lock word and then reloads the producer head and the
        cached consumer cursors (``sq_ci``/``cq_ci``) from the shared counters. On a
        shared channel, wrap the whole post/submit/drain/try_drain sequence, and the
        staged appends that publish with it, in one lock/unlock pair.
        """

    @_api_decl
    def unlock(self) -> None:
        """Release the channel's cross-AIV lock (device-only).

        Publishes the cached producer state before handing the channel over.
        """


# ``Channel`` is the URMA channel type; both names refer to the same static type.
UrmaChannel = Channel


@struct(external=True)
class RoceChannel(Channel):
    """Device-side handle of one RoCE channel (scale-out data plane).

    Built by ``pld.channel(..., protocol=pld.Protocol.ROCE)`` or
    ``pld.RoceChannel()`` inside a kernel. Methods match :class:`Channel` where
    RoCE supports them; URMA-only methods (reductions, notify, NOP) are rejected
    at parse time. RoCE channels are scale-out only and do not participate in
    ``pld.barrier``.
    """


@struct(external=True)
class BufferChannel:
    """Device-side handle of one buffer channel.

    Built by :func:`buffer_channel` or ``pld.BufferChannel()`` inside a kernel; composes
    on an opened :class:`Channel` with a caller-reserved UB staging ring. WQE semantics
    per method are documented on :class:`Channel`; the buffer-channel differences are
    noted per method and in :func:`buffer_channel`.
    """

    # -- declarations only: calls dispatch to BufferChannelBuilder methods

    @_api_decl
    def init(self, ch: Struct, ub_buf: int, buf_bytes: int, /) -> None:
        """Initialize an existing BufferChannel object in place (device-only).

        Args:
            ch: the opened base channel object (same jetty, peer and headers).
            ub_buf: UB staging-ring byte address, 64-byte aligned and not overlapping any Tile
                or another channel's scratch. A scalar address expression is accepted.
            buf_bytes: staging-ring size in bytes, a 64-byte multiple of at least 128
                (compile-time).
        """

    @_api_decl
    def write(self, dst, src, /, *, option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Append one WQE to the staging ring (device-only).

        Pure UB stores — nothing touches the SQ. The payload must be <= 256 MiB
        (larger transfers must be split by the caller — the limit is asserted in
        sanitizer builds). ``option`` is the staged WQEs' BODY flag byte (default
        ``pld.UrmaOption.DEFAULT``); a caller-set ``CQE`` bit is ignored —
        :meth:`submit` adds fence+cqe to the last WQEBB when it publishes, so one
        completion covers the batch. No ``submit``/``timeout``: everything stages,
        :meth:`submit` publishes. A full ring traps.
        """

    @_api_decl
    def write_notify(self, dst, src, signal, val, /, *, option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Append a write-with-notify to the staging ring (device-only, two WQEBBs).

        The payload must be <= 256 MiB (larger transfers must be split by the
        caller — the limit is asserted in sanitizer builds). The notify fires when
        the batch is published, in order behind the staged appends. ``signal`` must
        be a 64-bit integer pointer; ``option`` semantics match :meth:`write`.
        """

    @_api_decl
    def nop(self, *, option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Append a one-WQEBB NOP to the staging ring (device-only).

        The NOP transfers no data. As the batch's final WQE it carries the signaled
        completion (:meth:`submit` adds fence+cqe to the last staged header).
        ``option`` semantics match :meth:`write` for the body flag byte (a
        caller-set ``CQE`` bit is ignored).
        """

    @_api_decl
    def submit(self, *, timeout: int | None = None) -> int:
        """Publish the staged batch: one bulk DMA, one head advance, one doorbell.

        One CQE per published batch (the last staged WQEBB carries the final flags).
        The doorbell always rings, so an engine op posted earlier with ``submit=False``
        is published too. Returns the CQ PI ticket (expected CQE count) for :meth:`drain`
        or :meth:`try_drain` comparison. ``timeout`` bounds the SQ/CQ capacity wait in
        [0, 2^63-1] (``None`` waits forever, ``0`` does not wait); expiry traps the AIV.
        """

    @_api_decl
    def drain(self, *, timeout: int | None = None, target: int | None = None) -> None:
        """Wait for engine completion of every published batch (device-only).

        Traps if WQEs were staged and never submitted. ``target`` is an absolute CQE
        index to wait for (default :meth:`Channel.cq_pi`); ``timeout`` semantics are
        the same as :meth:`Channel.drain`.
        """

    @_api_decl
    def try_drain(self, *, max: int | None = None) -> int:
        """Reclaim ready CQEs on the base channel without waiting (device-only).

        Calls :meth:`Channel.try_drain` and returns its CQ CI position. Staged WQEs stay
        pending (no implicit flush/submit); call :meth:`submit` first. ``max`` and error
        semantics match :meth:`Channel.try_drain`.
        """

    @_api_decl
    def read(self, dst, src, /, *, option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Append an engine read to the staging ring (device-only).

        The transfer must be <= 256 MiB (larger transfers must be split by the
        caller — the limit is asserted in sanitizer builds). The fetched bytes are
        engine-written: readable only after :meth:`drain`. ``option`` semantics
        match :meth:`write`.
        """

    @_api_decl
    def write_reduce(self, dst, src, /, *, op: ReduceOp,
                     option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Append an engine-side reduction to the staging ring (device-only).

        Element-wise reduces ``src`` into the remote ``dst`` per ``op``; at most
        256 MiB per call (larger transfers must be split by the caller — the limit
        is asserted in sanitizer builds). Concurrent reduces from several ranks into
        one target are hardware-serialized and not ordered against other engine ops
        — :meth:`drain` first. ``option`` semantics match :meth:`write`.
        """

    @_api_decl
    def read_reduce(self, dst, src, /, *, op: ReduceOp,
                    option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Append a reduce-on-read to the staging ring (device-only).

        Accumulates remote ``src`` into local ``dst`` per ``op``. Source and
        destination dtypes must match. At most 256 MiB per call; split larger
        transfers. Read ``dst`` only after :meth:`drain`. Strong placement only
        orders one peer's work-queue chain; drain one peer at a time for a fixed
        order. ``option`` semantics match :meth:`write`.
        """

    @_api_decl
    def atomic_fetch_add(self, dst, fetch, val, /, *, option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Append a remote fetch-and-add to the staging ring (device-only, two WQEBBs).

        ``fetch`` (a local one-element GM tensor) holds the previous remote value
        after :meth:`drain`. ``option`` semantics match :meth:`write`.
        """

    @_api_decl
    def atomic_cas(self, dst, fetch, expected, desired, /, *, option: UrmaOption | int = UrmaOption.DEFAULT) -> None:
        """Append a remote compare-and-swap to the staging ring (device-only, two WQEBBs).

        ``fetch`` holds the previous remote value after :meth:`drain`; success iff
        ``fetch == expected``. ``option`` semantics match :meth:`write`."""

# ``BufferChannel`` is the URMA buffer-channel type; both names refer to the same static type.
UrmaBufferChannel = BufferChannel


@struct(external=True)
class RoceBufferChannel(BufferChannel):
    """Device-side handle of one RoCE buffer channel (staged WQEs).

    Built by ``pld.buffer_channel(roce_ch, ...)`` or ``pld.RoceBufferChannel()``;
    the base channel must be a :class:`RoceChannel`.
    """


@_api_decl
def barrier(
    win: Window,
    timeout: int | None = None,
    *,
    flush_store: bool = True,
) -> None:
    """All-rank, all-AIV software barrier over ``win``'s group (device-only).

    Every rank must launch a kernel that reaches the barrier and every AIV of the launch
    must execute it (SPMD): the AIVs share the cross-rank arrival signals (one sender
    per peer) and the leader AIV waits for all ranks. Returns after the barrier completes
    on all ranks. The barrier does **not** drain the write engine — ``ch.drain()`` first
    for engine writes that must be visible to peers.

    Args:
        win: the window (carries the group and the barrier region).
        timeout: compile-time device-cycle bound in [0, 2^63-1]; expiry traps the AIV.
            ``None`` waits forever; ``0`` does not wait (traps immediately unless the
            wait is already satisfied).
        flush_store: flush this AIV's outstanding MTE3 stores before the arrival
            exchange (default ``True``). The flush uses hardcoded event id 0 — do not
            keep MTE3->V event 0 in flight across the call. ``False`` skips the flush.
    """


@_api_decl
def remote_tensor(win: Window, tensor, peer: int):
    """Tensor view over a peer's copy of a region registered on the UB_MEM plane.

    Sugar for ``pl.make_tensor(pld.remote_ptr(win, tensor, peer), tensor.shape)``: the
    view keeps the source tensor's shape, so element offsets match the local tensor and
    ``pl.atomic_add(view, idx, v)`` / ``pl.atomic_load`` address the peer's element
    directly. Device-only; the region must be registered on the UB_MEM plane.

    Args:
        win: the owning window.
        tensor: a kernel tensor parameter registered on ``win``.
        peer: destination rank (compile-time or in-kernel integer).
    """


@_api_decl
def remote_ptr(win: Window, tensor, peer: int) -> Ptr:
    """UB_MEM pointer to a registered region in a peer's window (device-only).

    Returns a typed pointer to the same byte of ``peer``'s copy of the region. The
    region and offset are resolved from the argument at run time, so it may point
    anywhere inside it, not only at its base::

        ptr = pld.remote_ptr(win, buf, peer)   # peer base
        view = pl.make_tensor(ptr, [m, n], dtype=pl.DT_FP32)
        pl.load(tile, view, [0, 0])
        pl.store(view, tile, [0, 0])               # or atomic=... for an accumulate

        ptr = pl.make_ptr(buf) + 4096              # 4096 elements into buf
        off = pld.remote_ptr(win, ptr, peer)       # same element offset on the peer

    The region must be registered on the UB_MEM plane; a URMA-only region traps at
    runtime. Use :meth:`Channel.remote_ptr` for the URMA (jetty write) plane.
    Pointer arithmetic is element-scaled; use a UINT8 pointer for byte offsets.

    Args:
        win: the owning window.
        tensor: a tensor kernel parameter the host registered on ``win``, or a
            ``pl.Ptr`` inside such a region.
        peer: destination rank (compile-time or in-kernel integer).
    """


@_api_decl
def channel(win: Window, buffer: int, /, *, index: int,
            protocol: Protocol = Protocol.URMA) -> Channel | RoceChannel:
    """Open one write-engine channel of ``win``, backed by a UB scratch buffer (device-only).

    Must be the RHS of a simple assignment, outside control flow — the C++ object lives
    in the enclosing scope. The window must have at least one registered region and a
    non-empty ``links`` plan passed to :func:`create_window`. Channels are numbered
    from 0 in the flattened outer/inner order of that plan (each inner list is one
    local queue/jetty); ``index`` selects the entry, so the kernel decides which AIV
    uses which channel. A write is not ordered against a separate signal write — use
    ``drain`` first, or ``write_notify``.

    ``protocol`` is a compile-time selector: ``Protocol.URMA`` (default) returns a
    ``Channel``/``UrmaChannel``; ``Protocol.ROCE`` returns a ``RoceChannel``.

    Args:
        win: the owning window.
        buffer: UB scratch address, >= ``pld.CHANNEL_UB_BYTES`` (256) bytes, 64-byte
            aligned, not overlapping any Tile or another channel's scratch. The first
            128 bytes hold the peer/jetty headers. Compile-time.
        index: channel table index in ``[0, total plan entries)``, compile-time or an
            in-kernel integer scalar. Out-of-range indices trap at runtime.
    """


@_api_decl
def _window_channel_at(self, index: int) -> int:
    """Resolve one channel-table handle of ``win`` by index (device-only)."""


setattr(Window, "channel_at", _window_channel_at)


@_api_decl
def buffer_channel(ch: Struct, buf_addr: int, buf_bytes: int, /) -> BufferChannel | RoceBufferChannel:
    """Bind a caller-reserved UB staging buffer to an opened channel (device-only).

    The result has the same static family as ``ch``: a ``Channel`` gives a
    ``BufferChannel`` and a ``RoceChannel`` gives a ``RoceBufferChannel``.

    Must be the RHS of a simple assignment, outside control flow — the C++ object
    lives in the enclosing scope. The result composes on ``ch`` (same jetty, peer and
    headers — the C++ side holds a ``Channel*``, not a copy); the buffer is pure WQEBB
    staging (the vendor ``MakeBatchHandle`` workspace shape). Batch semantics:

    - ``bch.write`` / scalar writes **append** to the buffer — pure UB stores;
      ``option=`` selects the staged WQEs' body flag byte (a caller-set ``CQE`` bit
      is ignored); no ``submit``/``timeout`` arguments.
    - ``bch.submit()`` publishes the staged batch with one SQ reservation, one bulk
      DMA, one head advance and one doorbell, adding fence+cqe to the last WQEBB at
      submit — **one CQE per batch**. A full buffer is a trap, not a flush.
    - ``bch.read`` / ``read_reduce`` / ``write_reduce`` / ``write_notify`` / the atomics
      also **stage** into the ring (reads, reductions and atomics are engine-written and
      their results are readable only after :meth:`drain`; the published final WQEBB's
      fence retires the batch in order).
    - ``bch.nop()`` stages a one-WQEBB NOP (no data).
    - ``bch.drain()`` traps if WQEBBs were staged and never submitted.

    Do not call ``ch`` posting methods while a batch is staged — submit checks the
    channel head and traps on interleaved posts. Between batches (after ``submit``)
    plain ``ch`` posts are harmless.

    Args:
        ch: the opened channel (``pld.channel`` handle) to build on.
        buf_addr: compile-time UB address, 64-byte aligned. The staging buffer must
            not overlap any Tile or another channel's scratch.
        buf_bytes: compile-time buffer size, at least 128 bytes and a multiple of 64.
            A notify or atomic WQE occupies two 64-byte slots.
    """


def _get_hccl_name(group: dist.ProcessGroup) -> str:
    import torch
    import torch.distributed as dist

    # HCCL comm names are keyed by the GLOBAL rank, not the in-group rank (subgroup-safe).
    return group._get_backend(torch.device("npu")).get_hccl_comm_name(dist.get_rank())


def create_window(group: dist.ProcessGroup, name=None, memories=None, layer: int = -1, links=None):
    """Create and connect a communication window over ``group`` (all-rank collective).

    The window allocates only its framework-owned barrier region (one zeroed L2 line,
    registered as region 0). Payload memory is not allocated — existing NPU tensors are
    registered in place (zero-copy) through ``memories`` before the connect collective.

    Entries are registered in list order, so every rank must pass the same memories in
    the same order; region tags are derived from the window name and position. The window
    keeps a reference to each tensor until :meth:`Window.close`, so temporaries (e.g.
    ``torch.empty(...)``) stay alive.

    For URMA regions, ``links`` provides the channel plan: a list of link groups (one
    local jetty per group, links in a group sharing one local endpoint), flattened
    outer/inner for ``pld.channel(win, buf, index=...)``. Omit ``links`` for UB_MEM-only
    windows. Call :func:`validate_links` first to check a URMA plan across ranks.

    Args:
        group: ``torch.distributed`` process group with the ``hccl`` backend.
        name: optional window name, used as the region-tag prefix
            (``"<name>_barrier"`` / ``"<name>_mem<i>"``, or the same with
            ``<hccl_name>`` when unnamed) and as the shared-queue tag prefix.
        memories: optional iterable of ``(tensor, protocol)`` pairs; ``tensor`` must be a
            contiguous NPU tensor and ``protocol`` selects the engine plane(s).
        layer: HCCL net layer selection for the window's UB_MEM channels; ``-1`` lets
            the framework auto-select, explicit ids are listed by :func:`get_topology`.
        links: optional URMA link groups (required when any URMA region is registered).

    Returns:
        :class:`Window`: connected and ready for kernel launches.
    """
    import torch

    mems = []
    refs = []
    for index, entry in enumerate(memories or ()):
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise TypeError(f"memories[{index}] must be a (tensor, protocol) pair")
        tensor, protocol = entry
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"memories[{index}][0] must be a torch.Tensor, got {type(tensor).__name__}")
        if tensor.device.type != "npu":
            raise ValueError(f"memories[{index}][0] must live on an NPU device, got {tensor.device}")
        if not tensor.is_contiguous():
            raise ValueError(f"memories[{index}][0] must be contiguous")
        planes = int(protocol)
        if planes == 0 or planes & ~int(Protocol.UB_MEM | Protocol.URMA | Protocol.ROCE):
            raise ValueError(
                f"memories[{index}][1] must select UB_MEM (1), URMA (2), ROCE (4), "
                f"or a combination, got {planes}"
            )
        mems.append((tensor.data_ptr(), tensor.nbytes, planes))
        refs.append(tensor)

    win = pypto_impl.dist.create_window(
        group.rank(),
        group.size(),
        torch.npu.current_stream().npu_stream,
        _get_hccl_name(group),
        name or "",
        mems,
        layer,
        links,
    )
    setattr(win, "_memory_refs", refs)  # the window holds addresses only: own the storage until close()
    return win


def get_topology(group: dist.ProcessGroup, layer: int = -1) -> Topology:
    """Query the rank-graph topology of ``group`` (host-side; not a collective).

    Traversal order is deterministic: ``layers`` by ascending layer id, each layer's
    ``ranks`` by ascending rank id, and each layer's ``links`` grouped by ascending
    ``dst.rank`` while preserving HCOMM order for links to the same peer.

    Args:
        group: ``torch.distributed`` process group with the ``hccl`` backend.
        layer: query only this net layer; ``-1`` (default) queries every layer.

    Raises:
        RuntimeError: the HCOMM query failed or ``layer`` is not in the rank graph.
    """
    return pypto_impl.dist.get_topology(_get_hccl_name(group), layer)


def _local_link_plan(group, links):
    def endpoint(ep):
        return ep.rank, ep.location.name, ep.device_id, ep.address_type.name, ep.address

    # Match the runtime's lowest reachable UB_MEM layer for each peer. Peers
    # without a UB_MEM link are scale-out-only and do not participate in barrier.
    ub_layers = {}
    available = {}
    for layer in sorted(get_topology(group).layers, key=lambda x: x.id):
        for link in layer.links:
            if link.protocol == CommProtocol.UB_MEM:
                ub_layers.setdefault(link.dst.rank, layer.id)
            elif link.protocol in (*_UB_LINK_PROTOCOLS, CommProtocol.ROCE):
                available.setdefault(link.protocol, set()).add((endpoint(link.src), endpoint(link.dst)))

    if not isinstance(links, Sequence) or not links:
        raise ValueError("links must be a non-empty sequence of link groups")
    link_groups = {}
    for i, queue in enumerate(links):
        if not isinstance(queue, Sequence) or not queue:
            raise ValueError(f"links[{i}] must be a non-empty sequence of links")
        group_protocol = None
        for j, link in enumerate(queue):
            if not isinstance(link, Link) or link.protocol not in (*_UB_LINK_PROTOCOLS, CommProtocol.ROCE):
                raise ValueError(f"links[{i}][{j}] must be a UB or ROCE Link")
            if group_protocol is None:
                group_protocol = link.protocol
            elif link.protocol != group_protocol:
                raise ValueError(f"links[{i}] must use one link protocol")
            src, dst = endpoint(link.src), endpoint(link.dst)
            if (src, dst) not in available.get(link.protocol, ()):
                raise ValueError(f"links[{i}][{j}] is absent from the group topology")
            if j == 0:
                local = src
            elif src != local:
                raise ValueError(f"links[{i}] must share one local endpoint")
            link_groups.setdefault((link.protocol, src, dst), []).append(i)
    return ub_layers, link_groups


def validate_links(group: dist.ProcessGroup, links: Sequence[Sequence[Link]]) -> None:
    """Collectively check a URMA/ROCE link plan before calling :func:`create_window`.

    All ranks in ``group`` must pass their local ``links`` in the same format as
    :func:`create_window`. Each group must share one protocol and local endpoint.
    Reverse endpoints and counts must match. Grouping and order may differ as
    long as acquiring one group at a time creates no circular wait. The lowest
    reachable UB_MEM layer is inferred from the topology for each peer.

    Raises:
        ValueError: a rank has an invalid plan, peers disagree, or acquisition would deadlock.
    """
    import torch.distributed as dist

    # A rank with an invalid plan must still participate in the collective.
    try:
        local = _local_link_plan(group, links)
    except Exception as error:
        local = str(error)
    plans = [None] * group.size()
    dist.all_gather_object(plans, local, group=group)

    for rank, plan in enumerate(plans):
        if isinstance(plan, str):
            raise ValueError(f"rank {rank}: {plan}")
    ub_layers, link_groups = zip(*plans)
    order = TopologicalSorter()
    for rank, groups in enumerate(link_groups):
        for peer in range(rank):
            layer, reverse = ub_layers[rank].get(peer), ub_layers[peer].get(rank)
            if layer != reverse:
                raise ValueError(f"UB_MEM layer mismatch between ranks {rank} and {peer}: {layer} vs {reverse}")
        for (protocol, src, dst), indices in groups.items():
            peer = dst[0]
            reverse = link_groups[peer].get((protocol, dst, src), ())
            if len(indices) != len(reverse):
                label = "ROCE" if protocol == CommProtocol.ROCE else "URMA"
                raise ValueError(
                    f"{label} link {src} -> {dst} has {len(indices)} entries but {len(reverse)} in reverse"
                )

            # Match repeated links in order. To finish group i, both ranks must
            # have entered their matching groups, hence the dependencies on i-1 and j-1.
            for i, j in zip(indices, reverse):
                if i:
                    order.add((rank, i), (rank, i - 1))
                if j:
                    order.add((rank, i), (peer, j - 1))
    try:
        order.prepare()
    except CycleError as error:
        cycle = " -> ".join(f"rank {rank} links[{i}]" for rank, i in reversed(error.args[1]))
        raise ValueError(f"link group acquisition would deadlock: {cycle}") from None


register_struct_impl(Window, WindowBuilder)
register_struct_impl(Channel, ChannelBuilder)
register_struct_impl(RoceChannel, ChannelBuilder)
register_struct_impl(BufferChannel, BufferChannelBuilder)
register_struct_impl(RoceBufferChannel, BufferChannelBuilder)
