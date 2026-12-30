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

"""Python API declarations for the PyPTO Pro system namespace (``pl.system.*``).

These declarations exist so that:
- IDE "Go to Definition" works for every ``pl.system.xxx`` call
- Python catches typos at import time
- Type checkers can validate argument types
- Docstrings document the user-facing calling convention

None of these functions are meant to be called at runtime.  Inside a PyPTO
kernel the AST parser intercepts every ``pl.system.xxx`` call before Python
executes it.  Outside a kernel, calling a declaration raises ``InvalidOperation``.

The ``span`` parameter every implementation in ``ir/op/system_ops.py`` carries is
absent here: the parser captures the source location itself, so it is not part of
what a user writes.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

from pypto.pypto_impl.ir import CacheLine, CrossCoreSyncMode, DcciDst, MemDsb, PipeType, SyncCoreType

from ..ir.op.system_ops import HF32RoundMode
from ._api import Tensor, Tile, _api_decl


class System:
    """System namespace (``pl.system.*``).

    Provides pipeline barriers, intra- and cross-core synchronization, mutex
    tokens, cache maintenance, and matmul layout control.

    With ``auto_cv=False``, shared synchronization calls ignore ``execute_on``.
    The target and its hardware constraints still apply.

    With ``auto_cv=True``, ``execute_on="cube"`` or ``execute_on="vector"`` restricts
    this call's execution side and leaves the synchronization participants unchanged.
    In common code, omitting it or passing ``None`` selects both cores when
    both support the call, or the only supported core otherwise. Calls in
    explicit sections follow the section. An explicit choice must match both
    the section and the hardware constraints.
    """

    # -----------------------------------------------------------------
    # Pipeline barriers
    # -----------------------------------------------------------------

    @staticmethod
    @_api_decl
    def bar_all(*, execute_on: Optional[str] = None) -> None:
        """Global barrier synchronization."""

    @staticmethod
    @_api_decl
    def bar_m() -> None:
        """Matrix unit barrier."""

    @staticmethod
    @_api_decl
    def bar_fix() -> None:
        """FIX pipeline barrier."""

    @staticmethod
    @_api_decl
    def bar_mte1() -> None:
        """MTE1 pipeline barrier."""

    @staticmethod
    @_api_decl
    def bar_mte2(*, execute_on: Optional[str] = None) -> None:
        """MTE2 pipeline barrier."""

    @staticmethod
    @_api_decl
    def bar_mte3(*, execute_on: Optional[str] = None) -> None:
        """MTE3 pipeline barrier."""

    # -----------------------------------------------------------------
    # Intra-core synchronization (flag set / wait)
    # -----------------------------------------------------------------

    @staticmethod
    @_api_decl
    def sync_src(*, set_pipe: PipeType, wait_pipe: PipeType, event_id: int, execute_on: Optional[str] = None) -> None:
        """Send a synchronization signal (Set Flag).

        Args:
            set_pipe: Pipe that sets the flag
            wait_pipe: Pipe that will wait on the flag
            event_id: Event identifier
            execute_on: Optional AutoCV execution core (``"cube"`` or ``"vector"``).
        """

    @staticmethod
    @_api_decl
    def sync_dst(*, set_pipe: PipeType, wait_pipe: PipeType, event_id: int, execute_on: Optional[str] = None) -> None:
        """Wait for a synchronization signal (Wait Flag).

        Args:
            set_pipe: Pipe that sets the flag
            wait_pipe: Pipe that waits on the flag
            event_id: Event identifier
            execute_on: Optional AutoCV execution core (``"cube"`` or ``"vector"``).
        """

    # -----------------------------------------------------------------
    # Cross-core synchronization
    # -----------------------------------------------------------------

    @staticmethod
    @_api_decl
    def set_cross_core(
        *,
        pipe: PipeType,
        event_id: int,
        sync_mode: CrossCoreSyncMode = CrossCoreSyncMode.INTRA_BLOCK,
        execute_on: Optional[str] = None,
    ) -> None:
        """Set a synchronization signal (cross core).

        Args:
            pipe: Pipe that sets the flag. ``PipeType.S`` supports only
                ``CrossCoreSyncMode.INTRA_BLOCK`` and ``CrossCoreSyncMode.UNICAST_BLOCK``.
            event_id: Event identifier (int for static, Scalar expression for dynamic)
            sync_mode: Cross-core sync mode. ``pl.CrossCoreSyncMode.INTRA_BLOCK`` (default,
                mode 2) for AIC-AIV both subcores, ``UNICAST_BLOCK`` (mode 3) for AIC-AIV one
                subcore, ``INTER_BLOCK`` (mode 0) for inter-core, ``INTER_SUBBLOCK`` (mode 1)
                for AIV-to-AIV.
            execute_on: Optional AutoCV core issuing the signal (``"cube"`` or ``"vector"``).
        """

    @staticmethod
    @_api_decl
    def wait_cross_core(
        *,
        pipe: PipeType,
        event_id: int,
        sync_mode: CrossCoreSyncMode = CrossCoreSyncMode.INTRA_BLOCK,
        execute_on: Optional[str] = None,
    ) -> None:
        """Wait for a synchronization signal (cross core).

        Args:
            pipe: Pipe that waits on the flag. ``PipeType.S`` is supported for all sync modes.
            event_id: Event identifier (int for static, Scalar expression for dynamic)
            sync_mode: Cross-core sync mode. Prefer the same mode as the paired
                ``set_cross_core``; ensure the participating cores and event IDs match.
            execute_on: Optional AutoCV core waiting for the signal (``"cube"`` or ``"vector"``).
        """

    @staticmethod
    @_api_decl
    def sync_all(*, core_type: SyncCoreType = SyncCoreType.MIX) -> None:
        """Global core synchronization (delegates to pto-isa SYNCALL).

        Uses the FFTS hardware signal and needs no workspace.

        Args:
            core_type: Which cores participate. ``pl.SyncCoreType.AIV_ONLY`` syncs
                vector cores only, ``MIX`` (default) syncs both AIC and AIV cores.
        """

    @staticmethod
    @_api_decl
    def wait_pre_task_end(*, force: bool = True) -> None:
        """Early-start inter-task synchronization (SuperKernel cap bit 1).

        ``WaitPreTaskEnd`` lets the instructions before the call run in parallel with
        the previous sub-kernel. Pair with ``pl.jit(sk_cap=pl.SkCap.CAP_1_EARLY_START_WAIT)`` (early
        start wait flag). Call exactly once per core, in every TilingKey branch.

        Args:
            force: Force early-start behavior (``AscendC::WaitPreTaskEnd<true>()``).
                Defaults to ``True``, since ``WaitPreTaskEnd()`` (false) is compiled out
                in the SK sub-kernel context.
        """

    @staticmethod
    @_api_decl
    def set_next_task_start(*, force: bool = True) -> None:
        """Early-start inter-task synchronization (SuperKernel cap bit 2).

        ``SetNextTaskStart`` lets the instructions after the call run in parallel with
        the next sub-kernel. Pair with ``pl.jit(sk_cap=pl.SkCap.CAP_2_EARLY_START_SET)`` (early start
        set flag). Call exactly once per core, after the operator's last data-movement
        instruction, in every TilingKey branch.

        Args:
            force: Force early-start behavior (``AscendC::SetNextTaskStart<..., true>()``).
                Defaults to ``True``, since ``SetNextTaskStart()`` (false) is compiled out
                in the SK sub-kernel context.
        """

    @staticmethod
    @_api_decl
    def dsb(*, scope: MemDsb = MemDsb.ALL) -> None:
        """Data Synchronization Barrier.

        Args:
            scope: ``pl.MemDsb`` value selecting which accesses the barrier orders:
                ``ALL`` (default) all memory accesses, ``DDR`` DDR accesses, ``UB`` UB
                accesses. The scope restricts ordering; the barrier still only orders this core's
                own accesses and never synchronizes other cores.
        """

    @staticmethod
    @_api_decl
    def nop(n: int) -> None:
        """Delay execution for approximately ``n`` cycles.

        Args:
            n: Requested delay in cycles, as a compile-time constant in [0, INT32_MAX].
        """

    # -----------------------------------------------------------------
    # Mutex buffer-id tokens
    # -----------------------------------------------------------------

    @staticmethod
    @_api_decl
    def mutex_lock(*, pipe: PipeType, mutex_id: int, execute_on: Optional[str] = None) -> None:
        """Acquire a Mutex buffer-id token on ``pipe``.

        Blocks the ``pipe`` instruction queue until the previous holder of
        ``mutex_id`` releases it via ``mutex_unlock``.

        Args:
            pipe: PipeType for which to acquire the lock (e.g. ``pl.PipeType.MTE2``)
            mutex_id: MutexID 0-31, as an int or an integer scalar expression
            execute_on: Optional AutoCV execution core (``"cube"`` or ``"vector"``).
        """

    @staticmethod
    @_api_decl
    def mutex_unlock(*, pipe: PipeType, mutex_id: int, execute_on: Optional[str] = None) -> None:
        """Release a Mutex buffer-id token previously acquired on ``pipe``.

        Must be paired with ``mutex_lock`` on the same ``pipe`` and ``mutex_id``.

        Args:
            pipe: PipeType for which to release the lock
            mutex_id: MutexID passed to the paired ``mutex_lock``
            execute_on: Optional AutoCV execution core (``"cube"`` or ``"vector"``).
        """

    # -----------------------------------------------------------------
    # Cache maintenance and matmul layout
    # -----------------------------------------------------------------

    @staticmethod
    @_api_decl
    def dcci(
        target: Union[Tensor, Tile],
        offset: Optional[Union[Sequence[int], int]] = None,
        *,
        cache_line: CacheLine = CacheLine.ENTIRE_DATA_CACHE,
        dst: DcciDst = DcciDst.AUTO,
    ) -> None:
        """Data Cache Clean and Invalid for a GM Tensor or a UB Tile.

        Args:
            target: GM Tensor or UB Tile
            offset: A Tensor target takes per-dimension offsets or a scalar element
                offset; a Tile target takes a scalar element offset. Omitted, the
                target base address is used.
            cache_line: ``pl.CacheLine.SINGLE_CACHE_LINE`` or ``ENTIRE_DATA_CACHE``
            dst: DCCI destination. ``pl.DcciDst.AUTO`` maps a Tensor to CACHELINE_OUT
                and a Tile to CACHELINE_UB.
        """

    @staticmethod
    @_api_decl
    def icache_preload(prefetch_len: int) -> None:
        """Preload subsequent kernel instructions into ICache.

        Args:
            prefetch_len: Preload length in 2 KiB units. Ascend 950 supports
                values in [0, 15] on AIC and [0, 7] on AIV.
        """

    @staticmethod
    @_api_decl
    def set_mm_layout_transform(*, enabled: bool) -> None:
        """Set the matmul layout transform mode for the fixpipe drain direction.

        When enabled, fixpipe drains L0C in the N direction (column-first) instead of
        the M direction (row-first), so cube and fixpipe access L0C along orthogonal
        axes within one slot. The configuration takes effect only on the Cube side;
        configuring it on the Vector side does not change the Cube core state.

        Args:
            enabled: True to enable N-direction drain, False to restore M-direction
        """

    @staticmethod
    @_api_decl
    def enable_hf32() -> None:
        """Enable HF32 for FP32 matrix inputs on the Ascend 950 Cube core.

        Takes no arguments and returns no value. Unavailable inside
        ``@pl.vector_function``. Wait for preceding matrix instructions with
        ``bar_m`` before switching modes; no barrier is inserted automatically.

        The mode persists until ``disable_hf32`` is called. The previous rounding
        mode is retained; its initial value is ``HF32RoundMode.NEAREST_EVEN``.
        """

    @staticmethod
    @_api_decl
    def disable_hf32() -> None:
        """Disable HF32 on the Ascend 950 Cube core without changing rounding.

        Takes no arguments and returns no value. Unavailable inside
        ``@pl.vector_function``.

        Wait for preceding matrix instructions with ``bar_m`` before switching
        modes; no barrier is inserted automatically. Subsequent FP32 matrix
        instructions use full FP32 inputs.
        """

    @staticmethod
    @_api_decl
    def set_hf32_round_mode(round_mode: HF32RoundMode) -> None:
        """Select FP32-to-HF32 rounding on the Ascend 950 Cube core.

        Args:
            round_mode: ``HF32RoundMode.NEAREST_AWAY`` or ``HF32RoundMode.NEAREST_EVEN``.
                Must be a compile-time enum member; plain integers, bools,
                other enum types and runtime expressions are not accepted.

        Returns no value. Unavailable inside ``@pl.vector_function``.
        Enable HF32 before configuring rounding. The selection persists across
        disable/enable calls. Wait with ``bar_m`` before changing the mode while
        preceding matrix instructions are still running. Enable state and pending
        matrix instructions are not checked; no barrier is inserted automatically.
        """
