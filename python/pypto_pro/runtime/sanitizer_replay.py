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

"""Host replay for the PyPTO Pro sanitizer: device log -> typed records -> findings.

One unique ``sanitizer_report.<launch_id>.bin`` per launch (written by the launch glue in
``runtime/jit.py`` from the GM log buffer) is decoded into records and
scanned by the registered checks. Every check value -- offsets, windows,
shapes, tile ranges, source lines -- travels in the records themselves;
the pass never decides, this file does.

The record types come from the C++ wire contract
(framework/include/ir/transforms/sanitizer_layout.h -- the single source
the encoder's MakeLogStmt field-count check also runs against), exported
to Python via pypto.pypto_impl.ir.sanitizer_record_layouts: each row is
one detection's wire fields in the exact order the C++ pass writes them,
plus the 'u'/'s' decode signedness. _record_type builds each frozen
record class from one row. One self-contained block per detection
follows: the check function that turns those records into findings. The
registries and the report-file I/O sit at the bottom. Adding a detection
= one C++ layout row + the instrumentation + one check function + one
DETECTIONS row.

Detections:
    1  GmAccess    GM_OUT_OF_BOUNDS    access window vs tensor shape
    2  TileAccess  TILE_OUT_OF_BOUNDS / TILE_SLICE_UNALIGNED  tile bounds / slice start alignment
    3  MutexAccess MUTEX_*             lock/unlock pairing
    4  ViewShape   GM_OUT_OF_BOUNDS    make_tensor view vs source capacity
    5  TileScalar  TILE_OUT_OF_BOUNDS  getval/setval vs tile element count
    6  TileDecl    TILE_OVERLAP        tile address ranges must not intersect
    7  PhaseAccess PHASE_*             unit_flag state machine (K chains)
    8  SyncAccess  SYNC_*              sync_src/sync_dst alternation
    9  ScalarAxis  GM/TILE_OUT_OF_BOUNDS  scalar coordinate vs logical/valid bound
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field, replace
import struct
from typing import Callable
import warnings

from pypto.pypto_impl.ir import SANITIZER_RECORD_MAGIC as RECORD_MAGIC
from pypto.pypto_impl.ir import Layout, sanitizer_record_layouts
from pypto_pro._errors import RuntimeFailure

try:
    from pypto.pypto_impl.ir import (
        SANITIZER_COMMIT_MARKER_WORDS,
        SANITIZER_HEADER_ATTEMPTED_RECORDS,
        SANITIZER_HEADER_CAPACITY_WORDS,
        SANITIZER_HEADER_COMMITTED_RECORDS,
        SANITIZER_HEADER_COMMITTED_WORDS,
        SANITIZER_HEADER_DROPPED_RECORDS,
        SANITIZER_HEADER_MAGIC,
        SANITIZER_HEADER_RESERVED_WORDS,
        SANITIZER_HEADER_STATE,
        SANITIZER_REGION_HEADER_WORDS,
        SANITIZER_REGION_MAGIC,
        SANITIZER_REGION_OVERFLOW,
    )
except ImportError as exc:
    raise RuntimeFailure(
        "Sanitizer requires matching PyPTO Python and native builds with committed trace support. "
        "Rebuild or reinstall both from the same PyPTO package."
    ) from exc

# ---------------------------------------------------------------------------
# Shared vocabulary (mirrors the C++ enums for readable reports)
# ---------------------------------------------------------------------------

# ir::PipeType order: MTE1=0 ... ALL=7.
PIPES = ("MTE1", "MTE2", "MTE3", "M", "V", "S", "FIX", "ALL")


def pipe_name(pipe: int) -> str:
    return PIPES[pipe] if 0 <= pipe < len(PIPES) else f"PIPE({pipe})"


# ir::MemorySpace values that appear in TileDecl records.
MEMORY_SPACES = {0: "DDR", 1: "Vec", 2: "Mat", 3: "Left", 4: "Right", 5: "Scaling",
                 6: "Acc", 7: "Bias", 8: "ScaleLeft", 9: "ScaleRight"}


def memory_space_name(space: int) -> str:
    return MEMORY_SPACES.get(space, f"space{space}")


# ---------------------------------------------------------------------------
# Findings and the replay context
# ---------------------------------------------------------------------------


@dataclass
class Finding:
    kind: str
    message: str
    location: str = "<unknown>"
    hint: str = ""
    level: str = "ERROR"
    hits: int = 1  # how many records raised this exact diagnostic
    group_key: tuple[int, ...] = ()  # Detector-specific identity kept separate when counting repeated findings.

    def __str__(self) -> str:
        loc = f" at {self.location}" if self.location else ""
        msg = f"{self.kind}: {self.message}{loc}"
        if self.hint:
            msg += f"\nHint: {self.hint}"
        return msg


class SanitizerReportError(ValueError):
    """The sanitizer report is truncated or otherwise cannot be trusted."""


class SanitizerReplayError(RuntimeError):
    """Aggregated sanitizer findings from one replay pass."""

    def __init__(self, findings: list[Finding]):
        self.findings = findings
        self.sanitizer_findings = findings
        lines = [f"\nPyPTO Sanitizer Replay: {len(findings)} issue(s) detected\n"]
        for i, f in enumerate(findings, 1):
            lines.append(f"  [{i}/{len(findings)}] {f}")
            lines.append("")
        self.detail = "\n".join(lines)
        super().__init__(f"PyPTO Sanitizer Replay: {len(findings)} issue(s) detected")


class ReplayContext:
    """What the checks need beyond the records: the kernel's source file,
    so findings can name the offending line."""

    def __init__(self, source_file: str, *, complete_regions: frozenset[int] | None = None):
        self.source_file = source_file
        self.complete_regions = complete_regions

    def region_complete(self, region: int) -> bool:
        return self.complete_regions is None or region in self.complete_regions

    def location(self, line: int) -> str:
        return f"{self.source_file}:{line}" if line > 0 else "<unknown>"


# ---------------------------------------------------------------------------
# Wire records
#
# The wire contract (field names, order, signedness) lives in C++
# (framework/include/ir/transforms/sanitizer_layout.h) -- the single source
# the encoder's MakeLogStmt field-count check and this decoder both
# consume. It reaches Python through the pybind export
# pypto.pypto_impl.ir.sanitizer_record_layouts; _record_type builds each
# frozen namedtuple from one table row, appending the non-wire 'region'
# field (default 0, stamped by decode_regions, never written by the
# device).
# ---------------------------------------------------------------------------


# Sentinel fields default to -1; they and everything after them are optional, line/region default 0.
_SENTINEL_FIELDS = frozenset({"acc_src_addr", "acc_valid_rows", "acc_valid_cols",
                               "acc_src_valid_rows", "acc_src_valid_cols",
                               "layout_kind", "inner_rows", "inner_cols", "base_addr",
                               "shape_row", "shape_col", "dtype_bits"})


def _record_type(det_id: int, name: str, fields, wire: str):
    names = list(fields) + ["region"]
    sentinel = [wire_field in _SENTINEL_FIELDS for wire_field in names]
    first = next((index for index, flag in enumerate(sentinel) if flag), len(names) - 1)
    defaults = tuple(-1 if flag else 0 for flag in sentinel[first:])
    cls = collections.namedtuple(name, names, defaults=defaults)
    cls.det_id = det_id
    cls.WIRE = wire
    cls.STRUCT = struct.Struct("<I" + "".join("I" if c == "u" else "i" for c in cls.WIRE))
    return cls


_LAYOUTS = sanitizer_record_layouts()
RECORD_TYPES: dict[int, type] = {
    det_id: _record_type(det_id, f"{name}Record", [f for f, _ in fields], "".join(k for _, k in fields))
    for det_id, (name, fields) in _LAYOUTS.items()
}

GmAccessRecord = RECORD_TYPES[1]
TileAccessRecord = RECORD_TYPES[2]
MutexAccessRecord = RECORD_TYPES[3]
ViewShapeRecord = RECORD_TYPES[4]
TileScalarRecord = RECORD_TYPES[5]
TileDeclRecord = RECORD_TYPES[6]
PhaseAccessRecord = RECORD_TYPES[7]
SyncAccessRecord = RECORD_TYPES[8]
ScalarAxisRecord = RECORD_TYPES[9]

# Field semantics, mirroring the C++ builders in sanitizer_pass.cpp:
#   1 GmAccess   RecordGmAccess: ndim = 0 marks a linear scalar access
#     (off0 = element index, acc_row = whole-tensor element count); for
#     ndim > 0 offsets and dims are axis-aligned, the tile's 2-D valid
#     window (acc_row/acc_col) applies to the tensor axes named by
#     win_ax0/win_ax1 (-1 = that tile dim maps to no axis), all other
#     dims are offset-only. Rank-1 access carries the whole-tile window
#     product in acc_row with win_ax0 = 0.
#   2 TileAccess: UB/L1/L0C slice bounds use runtime valid_shape; alignment uses
#     layout, base address, physical shape and dtype bits.
#   3 MutexAccess RecordMutex: one record per mutex id of a deduped call;
#     region distinguishes independent sub-block mutex hardware slots.
#   4 ViewShape  CollectMakeTensor: the declared shape, its byte footprint
#     sum((dim-1)*stride)+1 scaled by the view dtype width, and the source
#     capacity (-1 = raw pointer: no known bound). All runtime values.
#   5 TileScalar RecordScalarAccess: linear element index vs dim_row*dim_col.
#   6 TileDecl   CollectMakeTile: the overlap scan dedups re-registrations by
#     (addr, size, space, decl_idx, line); numel rides the wire unused here.
#   7 PhaseAccess RecordPhase: op_kind 1-5 write side (matmul family,
#     dst Acc tile), 6-10 read side (store/move/insert, src Acc tile; 7/9
#     reserved and never emitted); phase 0/1/2 = Unspecified/Partial/Final
#     (AccPhase and STPhase share the values); acc_addr is the Acc tile's
#     memref addr (runtime value under TileGroup cursors) -- the pairing
#     group key together with the region; acc_src_addr is matmul_acc's
#     accumulator source tile addr (-1 for ops without one). The acc/acc_src
#     valid_rows/valid_cols describe both views at this operation
#     for the in-place contract (-1 for non-accumulating operations).
#   8 SyncAccess RecordSync: event_id is the runtime args[0] expression,
#     set_pipe/wait_pipe the enum kwargs, is_src marks the signal direction.
#   9 ScalarAxis RecordScalarAccess: one coordinate per record vs its per-axis bound.


def check_scalar_axis_bounds(records: list[ScalarAxisRecord], ctx: ReplayContext) -> list[Finding]:
    findings: list[Finding] = []
    for rec in records:
        index = rec.index_lo | (rec.index_hi << 32)
        if not rec.is_unsigned and index >= 1 << 63:
            index -= 1 << 64
        bound = rec.bound_lo | (rec.bound_hi << 32)
        if bound >= 1 << 63:
            bound -= 1 << 64
        if 0 <= index < bound:
            continue
        kind = "TILE_OUT_OF_BOUNDS" if rec.is_tile else "GM_OUT_OF_BOUNDS"
        region = "Tile runtime valid_shape" if rec.is_tile else "Tensor logical shape"
        # Values stay out of the key so per-lane noise folds within one region.
        findings.append(Finding(
            kind,
            f"scalar access dim{rec.axis}: index {index} is outside [0, {bound}) "
            f"of {region}; this is a logical bound, not the backing allocation size",
            ctx.location(rec.line),
            hint=f"Keep scalar index for dim{rec.axis} within the {region}",
            group_key=(rec.region,),
        ))
    return findings


# ===========================================================================
# det 1 -- GM access bounds (GM_OUT_OF_BOUNDS)
# ===========================================================================


def check_gm_bounds(records: list[GmAccessRecord], ctx: ReplayContext) -> list[Finding]:
    findings: list[Finding] = []
    for rec in records:
        ndim = rec.ndim
        acc_row, acc_col = rec.acc_row, rec.acc_col
        if ndim == 0:
            # Linear scalar access: acc_row carries the element count.
            if acc_row <= 0:
                continue  # unknown (dynamic) bound
            if rec.off0 < 0 or rec.off0 + 1 > acc_row:
                findings.append(Finding(
                    "GM_OUT_OF_BOUNDS",
                    f"scalar access at linear offset {rec.off0} exceeds "
                    f"{acc_row} elements",
                    ctx.location(rec.line),
                    hint="getval/setval offsets must stay inside the tensor element count",
                    group_key=(rec.region,),
                ))
            continue
        off = (rec.off0, rec.off1, rec.off2, rec.off3, rec.off4)
        shape = (rec.dim0, rec.dim1, rec.dim2, rec.dim3, rec.dim4)
        details = []
        for i in range(ndim):
            dim_size = shape[i]
            if dim_size <= 0:
                continue  # unknown (dynamic) dim
            dim_off = off[i]
            if i == rec.win_ax0:
                dim_win = acc_row
            elif i == rec.win_ax1:
                dim_win = acc_col
            else:
                dim_win = 1
            if dim_off < 0:
                details.append(f"dim{i}: negative offset {dim_off}")
            elif dim_off + dim_win > dim_size:
                over = dim_off + dim_win - dim_size
                if dim_win == 1:
                    # Leading dimension: offset-only access (no tile window).
                    details.append(f"dim{i}: offset {dim_off} ≥ {dim_size} (over by {over})")
                else:
                    details.append(
                        f"dim{i}: offset {dim_off} + valid_shape {dim_win} = {dim_off + dim_win} "
                        f"> {dim_size} (over by {over})"
                    )
        if not details:
            continue
        access = f"offsets {list(off[:ndim])} + valid_shape [{acc_row}, {acc_col}]"
        msg = (f"{access} exceed tensor shape "
               f"{tuple(shape[:ndim])} — {'; '.join(details)}")
        # GM storage is global: region stays out so one access on every core folds.
        findings.append(Finding(
            "GM_OUT_OF_BOUNDS",
            msg,
            ctx.location(rec.line),
            hint="The tile valid_shape plus the loop offsets must stay inside "
                 "the tensor logical shape on every dimension",
            group_key=(off[:ndim], acc_row, acc_col, shape[:ndim], rec.win_ax0, rec.win_ax1),
        ))
    return findings


# ===========================================================================
# det 2 -- tile transfer bounds (TILE_OUT_OF_BOUNDS)
# ===========================================================================


def _slice_unaligned_issue(rec: TileAccessRecord, ctx: ReplayContext) -> Finding | None:
    if rec.layout_kind in (int(Layout.ND), int(Layout.DN)):
        if rec.base_addr == -1:
            return None
        # Match ConvertPtoTileType: a single-column Tile uses column-major storage.
        row_stride, col_stride = ((rec.shape_col, 1)
                                  if rec.layout_kind == int(Layout.ND) and rec.shape_col != 1
                                  else (1, rec.shape_row))
        start_bits = rec.base_addr * 8 + (rec.off_row * row_stride + rec.off_col * col_stride) * rec.dtype_bits
        if start_bits % 256 == 0:
            return None
        detail = f"bit address {start_bits} is not 32-byte (256-bit) aligned"
        hint = "Align the slice start address to 32 bytes, including sub-byte element offsets"
        identity = (rec.off_row, rec.off_col, start_bits)
    elif rec.layout_kind in (int(Layout.NZ), int(Layout.ZN)):
        # Preserve the frontend's slice contract, with transposed axes for ZN.
        if rec.inner_rows <= 0 or rec.inner_cols <= 0:
            return None
        if rec.off_row % rec.inner_rows == 0 and rec.off_col % rec.inner_cols == 0:
            return None
        detail = f"is unaligned to the [{rec.inner_rows}, {rec.inner_cols}] fractal inner block"
        hint = "Start fractal slices at multiples of the inner block, as the static slice contract requires"
        identity = (rec.off_row, rec.off_col, rec.inner_rows, rec.inner_cols)
    else:
        return None
    return Finding(
        "TILE_SLICE_UNALIGNED",
        f"Tile {Layout(rec.layout_kind).name} slice start [{rec.off_row}, {rec.off_col}] {detail}",
        ctx.location(rec.line),
        hint=hint,
        group_key=(rec.region, rec.layout_kind) + identity,
    )


def check_tile_bounds(records: list[TileAccessRecord], ctx: ReplayContext) -> list[Finding]:
    findings: list[Finding] = []
    for rec in records:
        is_slice = rec.layout_kind != -1
        if is_slice:
            unaligned = _slice_unaligned_issue(rec, ctx)
            if unaligned is not None:
                findings.append(unaligned)
                continue
        violations = []
        # A bound of -1 is unknown; zero is a real empty dimension.
        axes = ((rec.off_row, rec.acc_row, rec.dim_row), (rec.off_col, rec.acc_col, rec.dim_col))
        for axis, (offset, window, bound) in enumerate(axes):
            if offset < 0:
                violations.append(f"dim{axis}: negative offset {offset}")
            if is_slice and bound != -1 and offset > bound:
                violations.append(f"dim{axis}: slice start {offset} exceeds parent valid_shape {bound}")
            elif window < 0:
                violations.append(f"dim{axis}: negative window size {window}")
            elif bound != -1 and offset + window > bound:
                end = offset + window
                violations.append(f"dim{axis}: offset {offset} + valid_shape {window} = "
                                  f"{end} > {bound} (over by {end - bound})")
        if not violations:
            continue
        if is_slice:
            message = (f"Tile slice window [{rec.acc_row}, {rec.acc_col}] at offsets [{rec.off_row}, {rec.off_col}] "
                       f"is invalid for the parent Tile's runtime valid_shape [{rec.dim_row}, {rec.dim_col}]")
            hint = "Keep the slice within the parent Tile's runtime valid_shape"
        else:
            relation = "are invalid for" if min(rec.acc_row, rec.acc_col) < 0 else "exceed"
            message = (f"offsets [{rec.off_row}, {rec.off_col}] + valid_shape [{rec.acc_row}, {rec.acc_col}] "
                       f"{relation} tile shape [{rec.dim_row}, {rec.dim_col}]")
            hint = "Keep the tile's valid shape within the declared TileType dims"
        findings.append(Finding(
            "TILE_OUT_OF_BOUNDS",
            message + " — " + "; ".join(violations),
            ctx.location(rec.line),
            hint=hint,
            group_key=(rec.region, rec.off_row, rec.off_col, rec.acc_row, rec.acc_col,
                       rec.dim_row, rec.dim_col),
        ))
    return findings


# ===========================================================================
# det 3 -- mutex pairing (MUTEX_*)
# ===========================================================================


def check_mutex_pairing(records: list[MutexAccessRecord], ctx: ReplayContext) -> list[Finding]:
    """Validate strict lock/unlock alternation per mutex execution key.

    A blocking mutex is not re-entrant: a second lock on the same pipe and
    mutex id stalls that pipe before the later unlock can execute.  Once that
    terminal error is found, later records for the same key are unreachable and
    are ignored to avoid cascading unlock findings.  Other keys continue to be
    checked normally.
    """
    findings: list[Finding] = []
    pending: dict[tuple, int] = {}
    blocked: set[tuple] = set()
    for rec in records:
        key = (rec.region, rec.mutex_id, rec.pipe)
        if key in blocked:
            continue
        if rec.is_lock:
            if key in pending:
                findings.append(Finding(
                    "MUTEX_DOUBLE_LOCK",
                    f"mutex_lock(mutex_id={rec.mutex_id}, pipe={pipe_name(rec.pipe)}, "
                    f"region={rec.region}) executes before the previous lock was "
                    "unlocked and will block this pipe permanently",
                    ctx.location(rec.line),
                    hint="A mutex key must alternate lock and unlock; do not lock "
                         "the same (region, mutex_id, pipe) twice",
                    group_key=key,
                ))
                blocked.add(key)
                pending.pop(key, None)
            else:
                pending[key] = rec.line
            continue
        lock_line = pending.pop(key, None)
        if lock_line is None:
            findings.append(Finding(
                "MUTEX_UNLOCK_BEFORE_LOCK",
                f"mutex_unlock(mutex_id={rec.mutex_id}, pipe={pipe_name(rec.pipe)}, "
                f"region={rec.region}) without a preceding mutex_lock",
                ctx.location(rec.line),
                hint="Every mutex_unlock must be paired with a mutex_lock on the "
                     "same (region, mutex_id, pipe)",
                group_key=key,
            ))
    for key, lock_line in pending.items():
        region, mutex_id, pipe = key
        if not ctx.region_complete(region):
            continue
        findings.append(Finding(
            "UNPAIRED_MUTEX_LOCK",
            f"mutex_lock(mutex_id={mutex_id}, pipe={pipe_name(pipe)}, region={region}) "
            "never unlocked",
            ctx.location(lock_line),
            hint="Every mutex_lock must be followed by a mutex_unlock on the same "
                 "(region, mutex_id, pipe)",
            group_key=key,
        ))
    return findings


# ===========================================================================
# det 4 -- view over source (GM_OUT_OF_BOUNDS, declaration-time)
# ===========================================================================


def check_view_over_source(records: list[ViewShapeRecord], ctx: ReplayContext) -> list[Finding]:
    """A view shares its source's storage, so an oversized declaration
    reads/writes past the source even for in-bounds accesses."""
    findings: list[Finding] = []
    for rec in records:
        if rec.src_bytes < 0 or rec.fp_bytes < 0:
            continue  # pointer source or unknown bound
        if rec.fp_bytes <= rec.src_bytes:
            continue
        dims = [rec.dim0, rec.dim1, rec.dim2, rec.dim3, rec.dim4]
        while dims and dims[-1] == 0:  # trailing pad zeros
            dims.pop()
        src_dims = [rec.src_dim0, rec.src_dim1, rec.src_dim2, rec.src_dim3, rec.src_dim4]
        while src_dims and src_dims[-1] == 0:
            src_dims.pop()
        view_desc = f"make_tensor view {dims}" if dims else "make_tensor view"
        src_desc = f"source tensor {src_dims}" if src_dims else "source tensor"
        # The covered bytes ride along: under wide strides the shape stays
        # innocent while the coverage explains the overflow.
        findings.append(Finding(
            "GM_OUT_OF_BOUNDS",
            f"{view_desc} covers {rec.fp_bytes} bytes, {src_desc} holds {rec.src_bytes} bytes",
            ctx.location(rec.line),
            hint="A view shares its source's storage; keep its shape/stride size within the source",
            group_key=(tuple(dims), rec.fp_bytes, tuple(src_dims), rec.src_bytes),
        ))
    return findings


# ===========================================================================
# det 5 -- tile scalar access (TILE_OUT_OF_BOUNDS)
# ===========================================================================


def check_tile_scalar_bounds(records: list[TileScalarRecord], ctx: ReplayContext) -> list[Finding]:
    findings: list[Finding] = []
    for rec in records:
        numel = rec.dim_row * rec.dim_col
        if rec.offset < 0 or rec.offset + 1 > numel:
            # Dims ride in the key; offsets stay out so element-loop noise folds within one region.
            findings.append(Finding(
                "TILE_OUT_OF_BOUNDS",
                f"scalar tile access at linear offset {rec.offset} "
                f"exceeds {numel} elements (dims [{rec.dim_row},{rec.dim_col}])",
                ctx.location(rec.line),
                hint="getval/setval offsets must stay inside the tile element count",
                group_key=(rec.region, rec.dim_row, rec.dim_col),
            ))
    return findings


# ===========================================================================
# det 6 -- tile overlap (TILE_OVERLAP, declaration scan)
# ===========================================================================


def check_tile_overlap(records: list[TileDeclRecord], ctx: ReplayContext) -> list[Finding]:
    """Two make_tile declarations with intersecting address ranges in the
    same memory space on some common region. Identical re-registrations share
    (addr, size, space, decl_idx, line) and collapse into one declaration
    carrying the region set, so forked kernels keep every region's existence;
    distinct statements keep both records and are exactly what the scan
    must report."""
    findings: list[Finding] = []
    decls: dict[tuple, tuple[TileDeclRecord, set]] = {}
    for rec in records:
        if rec.addr < 0 or rec.size <= 0:
            continue
        key = (rec.addr, rec.size, rec.space, rec.decl_idx, rec.line)
        entry = decls.get(key)
        if entry is None:
            decls[key] = (rec, {rec.region})
        else:
            entry[1].add(rec.region)
    items = list(decls.values())
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            ta, ta_regions = items[i]
            tb, tb_regions = items[j]
            if ta.space != tb.space or not ta_regions & tb_regions:
                continue
            a0, sz_a = ta.addr, ta.size
            b0, sz_b = tb.addr, tb.size
            if not (a0 + sz_a <= b0 or b0 + sz_b <= a0):  # ranges intersect
                sp = memory_space_name(ta.space)
                findings.append(Finding(
                    "TILE_OVERLAP",
                    f"tile range [{sp} 0x{a0:x}, 0x{a0 + sz_a:x}) overlaps "
                    f"another tile [{sp} 0x{b0:x}, 0x{b0 + sz_b:x})",
                    ctx.location(ta.line),
                    hint="Two tiles must not share on-chip address space",
                    group_key=(ta.space, a0, sz_a, b0, sz_b),
                ))
    return findings


# ===========================================================================
# det 7 -- unit_flag phase state machine (PHASE_*)
# ===========================================================================

# Phase record constants (mirror the C++ PhaseOpKind/AccPhase/STPhase).
PHASE_UNSPECIFIED, PHASE_PARTIAL, PHASE_FINAL = 0, 1, 2
PHASE_WRITE_KINDS = {1, 2, 3, 4, 5}   # matmul family (dst Acc tile)
PHASE_ACC_KINDS = {2, 5}              # matmul_acc / matmul_mx_acc: accumulate
PHASE_BIAS_KINDS = {3}                # matmul with bias: initializes L0C (chain head only)
PHASE_OVERWRITE_KINDS = {1, 4}        # matmul / matmul_mx: overwrite (chain head only)
PHASE_NO_ACC_SRC_ADDR = -1

_PHASE_EXPECT_WRITE = 0
_PHASE_EXPECT_READ = 1

@dataclass(frozen=True)
class _PhaseIssue:
    """A phase finding anchored to one exact record."""

    finding: Finding
    record_index: int


@dataclass(frozen=True)
class _PhaseCheckResult:
    """Result of a phase check that may make later records unreachable."""

    issue: _PhaseIssue | None = None
    fatal: bool = False


@dataclass
class _KChainState:
    round_has_write: bool = False
    chain_closed: bool = False


@dataclass(frozen=True)
class _PhaseToken:
    """One normalized record consumed by the unified phase scanner."""

    record_index: int
    record: PhaseAccessRecord
    is_write: bool
    is_phased: bool


@dataclass
class _PhaseAccState:
    """All state that belongs to one (region, acc_addr) timeline."""

    seen_phased_write: bool = False
    seen_unspec_write: bool = False
    seen_unspec_read: bool = False
    flag: int = _PHASE_EXPECT_WRITE
    flag_set_by: tuple[int, PhaseAccessRecord] | None = None
    kchain: _KChainState = field(default_factory=_KChainState)
    blocked: bool = False


@dataclass
class _PhaseRegionState:
    """All phase timelines owned by one execution region."""

    acc_states: dict[int, _PhaseAccState] = field(default_factory=dict)


def _phase_issue(record_index: int, finding: Finding, rec: PhaseAccessRecord,
                identity: tuple = ()) -> _PhaseIssue:
    # Every phase finding is identified by its (region, acc_addr) timeline.
    finding.group_key = (rec.region, rec.acc_addr) + identity
    return _PhaseIssue(finding, record_index)


def check_phase_state_machine(records: list[PhaseAccessRecord], ctx: ReplayContext) -> list[Finding]:
    """Validate every phase record once, in source order.

    The scanner owns one independent state per ``(region, acc_addr)``.  The
    in-place matmul_acc contract means a different Acc address never seeds
    this timeline.  A unit_flag deadlock stops only the affected address;
    recoverable K-chain findings still update the physical state so later
    records remain meaningful.
    """
    issues: list[_PhaseIssue] = []
    regions: dict[int, _PhaseRegionState] = {}
    for record_index, rec in enumerate(records):
        token = _phase_token(record_index, rec)
        region_state = regions.setdefault(rec.region, _PhaseRegionState())
        acc_state = region_state.acc_states.setdefault(rec.acc_addr, _PhaseAccState())
        # The dst/acc identity rule is a local operation contract.  Check it
        # before reachability pruning so a later malformed matmul_acc is not
        # hidden by an earlier flag deadlock on the same address.
        contract_issue = _check_in_place_acc_contract(token, ctx)
        if contract_issue is not None:
            issues.append(contract_issue)
        if acc_state.blocked:
            continue

        if token.is_write:
            _close_or_recover_phase_round(acc_state, token)
        mode_result = _check_round_write_mode_mix(acc_state, token, ctx)
        if mode_result.issue is not None:
            issues.append(mode_result.issue)
        if mode_result.fatal:
            acc_state.blocked = True
            continue

        # Mode findings do not suppress subsequent hardware flag checks.
        flag_result = _check_flag_permission(acc_state, token, ctx)
        if flag_result.issue is not None:
            issues.append(flag_result.issue)
        # A flag failure makes later records on this address unreachable, but
        # this record may violate the K-chain contract as well.  Evaluate the
        # remaining check before marking the timeline blocked so both findings
        # survive in the report, just as the device error record keeps all
        # diagnostics attached to one operation.
        k_issue = _check_k_shape(acc_state, token, ctx)
        if k_issue is not None:
            issues.append(k_issue)
        if not flag_result.fatal and not token.is_write:
            _close_or_recover_phase_round(acc_state, token)
        if flag_result.fatal:
            acc_state.blocked = True
            continue

    for region, region_state in regions.items():
        if not ctx.region_complete(region):
            continue
        for acc_state in region_state.acc_states.values():
            # A non-fatal mode boundary does not close the phased timeline.
            # Only an address-local fatal finding makes its EOF state
            # unreachable.
            if acc_state.blocked:
                continue
            terminal_issue = _terminal_flag_issue(acc_state, ctx)
            if terminal_issue is not None:
                issues.append(terminal_issue)
    return _merge_phase_issues(issues)


def _phase_token(record_index: int, rec: PhaseAccessRecord) -> _PhaseToken:
    return _PhaseToken(
        record_index=record_index,
        record=rec,
        is_write=rec.op_kind in PHASE_WRITE_KINDS,
        is_phased=rec.phase != PHASE_UNSPECIFIED,
    )


def _check_in_place_acc_contract(token: _PhaseToken, ctx: ReplayContext) -> _PhaseIssue | None:
    """Enforce the public matmul_acc/matmul_mx_acc in-place contract."""
    rec = token.record
    if rec.op_kind not in PHASE_ACC_KINDS:
        return None
    if rec.acc_src_addr == PHASE_NO_ACC_SRC_ADDR:
        return None
    addr_differs = rec.acc_addr != rec.acc_src_addr
    shape_differs = (rec.acc_valid_rows, rec.acc_valid_cols) != (rec.acc_src_valid_rows, rec.acc_src_valid_cols)
    if not addr_differs and not shape_differs:
        return None
    addr_detail = f"dst=0x{rec.acc_addr:x}, acc=0x{rec.acc_src_addr:x}"
    shape_detail = (f"dst=({rec.acc_valid_rows}, {rec.acc_valid_cols}), "
                    f"acc=({rec.acc_src_valid_rows}, {rec.acc_src_valid_cols})")
    tile_desc = f"region {rec.region}, Acc tile 0x{rec.acc_addr:x}"
    if addr_differs and shape_differs:
        message = (f"{tile_desc}: dst_tile and acc_tile differ in both address and valid_shape: "
                   f"address {addr_detail}; valid_shape {shape_detail}")
    elif addr_differs:
        message = f"{tile_desc}: dst_tile and acc_tile differ in address: {addr_detail}"
    else:
        message = f"{tile_desc}: dst_tile and acc_tile differ in valid_shape: {shape_detail}"
    # Per-record mismatch values ride in the key so distinct violations stay visible.
    return _phase_issue(token.record_index, rec=token.record, finding=Finding(
        "PHASE_MISMATCH", message, ctx.location(rec.line),
        hint="dst_tile and acc_tile must be the same Tile",
    ), identity=(rec.acc_src_addr, rec.acc_valid_rows, rec.acc_valid_cols,
                 rec.acc_src_valid_rows, rec.acc_src_valid_cols))


def _mode_mix_write_issue(token: _PhaseToken, tile_desc: str,
                           ctx: ReplayContext) -> _PhaseIssue:
    rec = token.record
    return _phase_issue(token.record_index, rec=token.record, finding=Finding(
        "PHASE_MISMATCH",
        f"{tile_desc}: matmul ops mix phase and phase-less writes on one block -- the "
        f"hardware unit_flag handshake and the software sync do not order against "
        f"each other (silent wrong result)",
        ctx.location(rec.line),
        hint="A K chain must run under one sync regime: either every matmul block "
             "uses AccPhase, or none does",
    ))


def _mode_mix_read_issue(token: _PhaseToken, tile_desc: str,
                          ctx: ReplayContext) -> _PhaseIssue:
    rec = token.record
    return _phase_issue(token.record_index, rec=token.record, finding=Finding(
        "PHASE_MISMATCH",
        f"{tile_desc}: matmul uses phase (hardware unit_flag sync) while a store/move "
        f"on the same block omits STPhase (software sync) -- the two mechanisms mix "
        f"and Fixpipe may read data before the matmul finishes",
        ctx.location(rec.line),
        hint="When any matmul of a chain uses phase, the consuming store/move must use "
             "STPhase as well",
    ))


def _check_round_write_mode_mix(state: _PhaseAccState, token: _PhaseToken,
                           ctx: ReplayContext) -> _PhaseCheckResult:
    """Check each operation against the writes in its current round."""
    rec = token.record
    issue: _PhaseIssue | None = None
    fatal = False
    tile_desc = f"region {rec.region}, Acc tile 0x{rec.acc_addr:x}"

    if token.is_write:
        opposite_write_seen = state.seen_unspec_write if token.is_phased else state.seen_phased_write
        if opposite_write_seen:
            issue = _mode_mix_write_issue(token, tile_desc, ctx)
        if token.is_phased:
            state.seen_phased_write = True
        else:
            state.seen_unspec_write = True
    elif not token.is_phased and state.seen_phased_write:
        issue = _mode_mix_read_issue(token, tile_desc, ctx)
    elif token.is_phased and state.seen_unspec_write and not state.seen_phased_write:
        issue = _phase_issue(token.record_index, rec=token.record, finding=Finding(
            "PHASE_DEADLOCK",
            f"{tile_desc}: a phase-less matmul uses software sync, but a phased "
            f"store/move waits for the hardware unit_flag that the matmul never sets",
            ctx.location(rec.line),
            hint="Use matching AccPhase/STPhase on both sides, or omit phase on both sides",
        ))
        fatal = True
    return _PhaseCheckResult(issue, fatal)


def _check_flag_permission(state: _PhaseAccState, token: _PhaseToken,
                           ctx: ReplayContext) -> _PhaseCheckResult:
    """Validate the flag prefix and mark every violation as fatal."""
    if not token.is_phased:
        return _PhaseCheckResult()
    rec = token.record
    tile_desc = f"region {rec.region}, Acc tile 0x{rec.acc_addr:x}"
    if token.is_write:
        if state.flag != _PHASE_EXPECT_WRITE:
            return _PhaseCheckResult(
                _phase_issue(token.record_index, rec=token.record, finding=Finding(
                    "PHASE_DEADLOCK",
                    f"matmul write on {tile_desc} waits for the unit_flag to clear, but it is "
                    f"still set by an unconsumed Final write",
                    ctx.location(rec.line),
                    hint="Every Final write must be followed by a Final read before the next write",
                )),
                fatal=True,
            )
        if rec.phase == PHASE_FINAL:
            state.flag = _PHASE_EXPECT_READ
            state.flag_set_by = (token.record_index, rec)
        return _PhaseCheckResult()

    if state.flag != _PHASE_EXPECT_READ:
        return _PhaseCheckResult(
            _phase_issue(token.record_index, rec=token.record, finding=Finding(
                "PHASE_DEADLOCK",
                f"store/move read on {tile_desc} waits for the unit_flag to be set, but no "
                f"Final write has set it",
                ctx.location(rec.line),
                hint="The last matmul of the chain must use AccPhase.Final before an STPhase read",
            )),
            fatal=True,
        )
    if rec.phase == PHASE_FINAL:
        state.flag = _PHASE_EXPECT_WRITE
        state.flag_set_by = None
    return _PhaseCheckResult()


def _check_k_shape(state: _PhaseAccState, token: _PhaseToken,
                   ctx: ReplayContext) -> _PhaseIssue | None:
    """Check K roles and enforce the in-place matmul_acc contract."""
    rec = token.record
    kchain = state.kchain
    if not token.is_write:
        if rec.phase == PHASE_FINAL:
            kchain.chain_closed = True
        return None

    if kchain.chain_closed:
        kchain.chain_closed = False
        kchain.round_has_write = False

    if rec.phase == PHASE_UNSPECIFIED:
        kchain.round_has_write = True
        return None

    tile_desc = f"region {rec.region}, Acc tile 0x{rec.acc_addr:x}"
    issue = None
    if rec.op_kind in PHASE_ACC_KINDS:
        if not kchain.round_has_write:
            issue = _phase_issue(token.record_index, rec=token.record, finding=Finding(
                "PHASE_MISMATCH",
                f"matmul_acc is the first write of a chain on {tile_desc}: it accumulates "
                f"onto leftover or uninitialized L0C data instead of overwriting it",
                ctx.location(rec.line),
                hint="Start an in-place chain with matmul (overwrite), not matmul_acc",
            ))
    elif kchain.round_has_write and rec.op_kind in PHASE_BIAS_KINDS:
        issue = _phase_issue(token.record_index, rec=token.record, finding=Finding(
            "PHASE_MISMATCH",
            f"matmul with bias appears mid-chain on {tile_desc}: its L0C initialization "
            f"wipes the partial sums accumulated so far",
            ctx.location(rec.line),
            hint="matmul with bias is only valid as the first block of a K chain",
        ))
    elif kchain.round_has_write and rec.op_kind in PHASE_OVERWRITE_KINDS:
        issue = _phase_issue(token.record_index, rec=token.record, finding=Finding(
            "PHASE_MISMATCH",
            f"matmul appears mid-chain on {tile_desc}: its overwrite discards the "
            f"partial sums accumulated so far",
            ctx.location(rec.line),
            hint="Only the first block of a K chain may overwrite; use matmul_acc later",
        ))

    kchain.round_has_write = True
    return issue


def _close_or_recover_phase_round(state: _PhaseAccState, token: _PhaseToken) -> None:
    """Close a complete round, or recover at a software initialization after a read."""
    rec = token.record
    if token.is_write:
        software_restart = (
            not token.is_phased and rec.op_kind not in PHASE_ACC_KINDS and state.seen_unspec_read
        )
        if token.is_phased:
            state.seen_unspec_read = False
        if not software_restart or state.flag != _PHASE_EXPECT_WRITE:
            return
    else:
        if not token.is_phased and state.kchain.round_has_write:
            state.seen_unspec_read = True
        if state.flag != _PHASE_EXPECT_WRITE:
            return
        hardware_round_closed = token.is_phased and rec.phase == PHASE_FINAL
        software_round_closed = (
            not token.is_phased and state.seen_unspec_write and not state.seen_phased_write
        )
        if not (hardware_round_closed or software_round_closed):
            return
    state.seen_phased_write = False
    state.seen_unspec_write = False
    state.seen_unspec_read = False
    state.kchain = _KChainState()


def _terminal_flag_issue(state: _PhaseAccState, ctx: ReplayContext) -> _PhaseIssue | None:
    """Report a Final write whose flag remains set at end of the stream."""
    if state.flag_set_by is None:
        return None
    record_index, rec = state.flag_set_by
    tile_desc = f"region {rec.region}, Acc tile 0x{rec.acc_addr:x}"
    return _phase_issue(record_index, rec=rec, finding=Finding(
        "PHASE_DEADLOCK",
        f"{tile_desc} ends with the unit_flag still set: the Final write has no Final read "
        f"to consume it",
        ctx.location(rec.line),
        hint="A Final write must be followed by a Final read (store/move) in the same chain",
    ))


def _merge_phase_issues(issues: list[_PhaseIssue]) -> list[Finding]:
    """Keep every diagnosis, in record and detector order."""
    ordered = sorted(enumerate(issues), key=lambda item: (item[1].record_index, item[0]))
    return [issue.finding for _, issue in ordered]

# ===========================================================================
# det 8 -- sync_src/sync_dst pairing (SYNC_*)
# ===========================================================================


def _sync_key_description(key: tuple[int, int, int, int]) -> str:
    region, set_pipe, wait_pipe, event_id = key
    return (f"region={region}, event_id={event_id}, set_pipe={pipe_name(set_pipe)}, "
            f"wait_pipe={pipe_name(wait_pipe)}")


def check_sync_pairing(records: list[SyncAccessRecord], ctx: ReplayContext) -> list[Finding]:
    """Strict alternation per (region, set_pipe, wait_pipe, event_id).

    sync is a one-way signal dependency -- src sets the flag, dst waits for
    it and clears it -- so within one key the records must strictly
    alternate src, dst, src, dst, ... (the same event id may be reused
    only after its dst has waited). The frontend already rejects invalid
    pipe combinations and out-of-range event ids at compile time; this
    check covers the runtime sequence errors:

    - SYNC_UNPAIRED_SRC: a src whose signal nobody waits for (data race:
      the consumer runs without ordering against the producer).
    - SYNC_UNPAIRED_DST: a dst with no preceding src (waits on a flag
      nobody sets -- deadlock on the device).
    - SYNC_EVENT_REUSE: a second src before the previous dst consumed it
      (overwrites the pending flag).
    - Parameter mismatches need no cross-comparison: a src and a dst with
      differing pipes/event fall into different keys and each surfaces as
      an unpaired endpoint.

    One pass over the records: the per-key state lives in a map instead of
    a group-then-iterate pair of phases. Within one key the state evolution
    depends only on that key's subsequence in order, so interleaved
    processing is equivalent to the grouped traversal. The terminal S-1
    sweep over the distinct keys is irreducible -- "nobody consumes the
    src" is only decidable at end of stream -- and points at the pending
    src's line, not at the stream head.
    """
    findings: list[Finding] = []
    # key -> [expecting_src, pending_src_line]
    state: dict[tuple, list] = {}
    for rec in records:
        key = (rec.region, rec.set_pipe, rec.wait_pipe, rec.event_id)
        st = state.get(key)
        if st is None:
            st = state[key] = [True, rec.line]
        if st[0]:  # expecting src
            if not rec.is_src:
                findings.append(Finding(
                    "SYNC_UNPAIRED_DST",
                    f"sync_dst on {_sync_key_description(key)} waits for a flag no sync_src has set "
                    f"(deadlock: the wait never completes)",
                    ctx.location(rec.line),
                    hint="Every sync_dst must be preceded by a matching sync_src with the same "
                         "set_pipe, wait_pipe and event_id",
                    group_key=key,
                ))
                # stay expecting src: this dst is still unmatched
            else:
                st[0] = False
                st[1] = rec.line
        else:  # expecting dst
            if rec.is_src:
                findings.append(Finding(
                    "SYNC_EVENT_REUSE",
                    f"sync_src on {_sync_key_description(key)} fires again before the previous sync_dst "
                    f"consumed the event (the pending flag is overwritten)",
                    ctx.location(rec.line),
                    hint="The same event_id may only be reused after its sync_dst has "
                         "completed the wait",
                    group_key=key,
                ))
                st[1] = rec.line  # the newest src is the pending one
            else:
                st[0] = True
    for key, (expecting_src, pending_src_line) in state.items():
        if not expecting_src and ctx.region_complete(key[0]):
            findings.append(Finding(
                "SYNC_UNPAIRED_SRC",
                f"sync_src on {_sync_key_description(key)} sets a flag no sync_dst waits for "
                f"(data race: the consumer runs unordered against the producer)",
                ctx.location(pending_src_line),
                hint="Every sync_src must be followed by a matching sync_dst with the same "
                     "set_pipe, wait_pipe and event_id",
                group_key=key,
            ))
    return findings


# ---------------------------------------------------------------------------
# Detection registry: the whole detection set in one glance, driving the
# scan (the record classes it names were built from _RECORD_SPECS above).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Detection:
    """One registered detection: the record class it consumes (which
    doubles as its det_id), the level every finding it raises is reported
    at, and the check itself."""
    record_cls: type
    level: str  # "ERROR" / "WARNING"
    check: Callable[[list, ReplayContext], list[Finding]]


DETECTIONS: list[Detection] = [
    Detection(GmAccessRecord, "ERROR", check_gm_bounds),
    Detection(TileAccessRecord, "ERROR", check_tile_bounds),
    Detection(TileScalarRecord, "ERROR", check_tile_scalar_bounds),
    Detection(ScalarAxisRecord, "ERROR", check_scalar_axis_bounds),
    Detection(ViewShapeRecord, "ERROR", check_view_over_source),
    Detection(MutexAccessRecord, "ERROR", check_mutex_pairing),
    Detection(TileDeclRecord, "WARNING", check_tile_overlap),
    Detection(PhaseAccessRecord, "ERROR", check_phase_state_machine),
    Detection(SyncAccessRecord, "ERROR", check_sync_pairing),
]


# ---------------------------------------------------------------------------
# Record decode
# ---------------------------------------------------------------------------


REGION_HEADER_WORDS = int(SANITIZER_REGION_HEADER_WORDS)
COMMIT_MARKER_WORDS = int(SANITIZER_COMMIT_MARKER_WORDS)
REGION_HEADER_BYTES = REGION_HEADER_WORDS * 4
_REGION_HEADER = struct.Struct(f"<{REGION_HEADER_WORDS}I")
_COMMIT_MARKER = struct.Struct(f"<{COMMIT_MARKER_WORDS}I")
_REGION_MAGIC = int(SANITIZER_REGION_MAGIC)


def initial_region_header(capacity: int) -> tuple[int, ...]:
    """Set the version and payload budget before writers reserve any slots."""
    header = [0] * REGION_HEADER_WORDS
    header[SANITIZER_HEADER_MAGIC] = _REGION_MAGIC
    header[SANITIZER_HEADER_CAPACITY_WORDS] = capacity
    return tuple(header)


@dataclass(frozen=True)
class RegionHeader:
    attempted: int
    committed: int
    committed_words: int
    dropped: int
    state: int
    reserved_words: int

    @classmethod
    def read(cls, chunk: bytes, expected_capacity: int | None = None) -> RegionHeader:
        if len(chunk) < REGION_HEADER_BYTES:
            raise SanitizerReportError("region header is unavailable or truncated")
        fields = _REGION_HEADER.unpack_from(chunk)
        if fields[SANITIZER_HEADER_MAGIC] != _REGION_MAGIC:
            raise SanitizerReportError("invalid sanitizer region version or magic")
        capacity = fields[SANITIZER_HEADER_CAPACITY_WORDS]
        committed_words = fields[SANITIZER_HEADER_COMMITTED_WORDS]
        if not capacity or (expected_capacity is not None and capacity != expected_capacity):
            raise SanitizerReportError(f"invalid region capacity {capacity}")
        if committed_words > capacity:
            raise SanitizerReportError(f"committed_words={committed_words} exceeds capacity {capacity}")
        reserved_words = fields[SANITIZER_HEADER_RESERVED_WORDS]
        if not committed_words <= reserved_words <= capacity:
            raise SanitizerReportError(f"invalid reserved_words={reserved_words} for committed prefix")
        return cls(fields[SANITIZER_HEADER_ATTEMPTED_RECORDS],
                   fields[SANITIZER_HEADER_COMMITTED_RECORDS], committed_words,
                   fields[SANITIZER_HEADER_DROPPED_RECORDS],
                   fields[SANITIZER_HEADER_STATE], reserved_words)


@dataclass(frozen=True)
class RegionEvidence:
    region: int
    status: str
    valid_records: int
    attempted_records: int = 0
    dropped_records: int = 0
    reason: str = ""
    valid_words: int = 0


def _decode_region_prefix(
    chunk: bytes, committed_words: int, region: int, max_records: int | None = None
) -> tuple[list, int, str]:
    payload = memoryview(chunk)[REGION_HEADER_BYTES:]
    end = committed_words * 4
    available = min(end, len(payload))
    pos = 0
    records = []
    while pos < available:
        if max_records is not None and len(records) >= max_records:
            return records, pos // 4, ""
        body_pos = pos + _COMMIT_MARKER.size
        if body_pos + 4 > available:
            return records, pos // 4, "truncated commit marker or record head"
        sequence, body_words, checksum = _COMMIT_MARKER.unpack_from(payload, pos)
        if sequence != pos // 4 + 1:
            return records, pos // 4, f"invalid commit sequence {sequence} at payload word {pos // 4}"
        (head,) = struct.unpack_from("<I", payload, body_pos)
        record_cls = RECORD_TYPES.get(head & 0xFFFF)
        if head >> 16 != RECORD_MAGIC or record_cls is None:
            return records, pos // 4, f"invalid sanitizer record head 0x{head:08x}"
        if body_words * 4 != record_cls.STRUCT.size:
            return records, pos // 4, f"invalid record length {body_words} at sequence {sequence}"
        record_end = body_pos + body_words * 4
        if record_end > available:
            return records, pos // 4, f"truncated record at sequence {sequence}"
        body = payload[body_pos:record_end]
        actual = sum(word for (word,) in struct.iter_unpack("<I", body)) & 0xFFFFFFFF
        if actual != checksum:
            return records, pos // 4, f"checksum mismatch at sequence {sequence}"
        record = record_cls(*record_cls.STRUCT.unpack(body)[1:])
        records.append(record._replace(region=region))
        pos = record_end
    capped = max_records is not None and len(records) >= max_records
    return records, pos // 4, "" if capped or pos == end else "committed payload is truncated"


def _decode_committed_region(
    chunk: bytes, region: int, max_records: int | None = None
) -> tuple[list, RegionEvidence]:
    try:
        header = RegionHeader.read(chunk)
    except SanitizerReportError as exc:
        return [], RegionEvidence(region, "UNAVAILABLE", 0, reason=str(exc))
    records, valid_words, reason = _decode_region_prefix(chunk, header.committed_words, region, max_records)
    # A region cut at ``max_records`` was inspected on purpose: its counters are not expected to balance.
    capped = max_records is not None and len(records) == max_records
    if not reason and not capped and header.committed != len(records):
        reason = f"committed_records={header.committed}, validated={len(records)}"
    accounted = (header.committed + header.dropped) & 0xFFFFFFFF
    if not reason and not capped and (header.reserved_words != header.committed_words or header.attempted != accounted):
        reason = "uncommitted reservation or incomplete counters"
    if header.state & ~SANITIZER_REGION_OVERFLOW:
        reason = f"unknown sanitizer region state 0x{header.state:x}"
    overflow = bool(header.state & SANITIZER_REGION_OVERFLOW or header.dropped)
    status = "INVALID_TAIL" if reason else "OVERFLOW" if overflow else "VALID"
    return records, RegionEvidence(region, status, len(records), header.attempted, header.dropped, reason, valid_words)


def replay_committed_regions(
    region_chunks: list[bytes], source_file: str, *, execution_complete: bool, max_records: int | None = None
):
    """Replay verified prefixes and suppress hypotheses that require end of execution.

    ``max_records`` bounds the analysis of every region while a kernel is still pending; the
    final replay after the kernel ended always decodes the whole log.
    """
    records, evidence = [], []
    for index, chunk in enumerate(region_chunks):
        region_records, region = _decode_committed_region(chunk, index, max_records)
        records.extend(region_records)
        evidence.append(region)
    complete = frozenset(region.region for region in evidence if execution_complete and region.status == "VALID")
    return run_replay(records, ReplayContext(source_file, complete_regions=complete)), evidence


def decode_regions(region_chunks: list[bytes]) -> list:
    """Decode trusted, counter-bounded region chunks.

    A report that claims bytes which were not received, contains an unknown
    record id, or has a malformed record head is rejected.  Returning a clean
    result after silently skipping such data would turn transport corruption
    into a false "no issues" report.
    """
    records: list = []
    for region_idx, chunk in enumerate(region_chunks):
        if len(chunk) < 4:
            raise SanitizerReportError(
                f"region {region_idx}: missing 4-byte counter")
        (ctr,) = struct.unpack_from("<I", chunk, 0)
        available_words = (len(chunk) - 4) // 4
        if ctr > available_words:
            raise SanitizerReportError(
                f"region {region_idx}: counter claims {ctr} words, "
                f"but only {available_words} words were received")
        pos, end = 4, 4 + ctr * 4
        while pos < end:
            (word,) = struct.unpack_from("<I", chunk, pos)
            if (word >> 16) != RECORD_MAGIC:
                raise SanitizerReportError(
                    f"region {region_idx}: invalid record magic at byte {pos}")
            cls = RECORD_TYPES.get(word & 0xFFFF)
            if cls is None:
                raise SanitizerReportError(
                    f"region {region_idx}: unknown sanitizer record id {word & 0xFFFF}")
            if pos + cls.STRUCT.size > end:
                raise SanitizerReportError(
                    f"region {region_idx}: truncated record id {word & 0xFFFF}")
            rec = cls(*cls.STRUCT.unpack_from(chunk, pos)[1:])
            records.append(rec._replace(region=region_idx))
            pos += cls.STRUCT.size
    return records


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------


def run_replay(records: list, ctx: ReplayContext) -> list[Finding]:
    """Run every registered check over the decoded records, then aggregate.

    Repeats of the same diagnostic (kind, location, hint, group_key) collapse
    with a count: message text never participates, so dynamic addresses in the
    message do not turn one source defect into many reports. Identity fields
    must ride in group_key, not the message, for the same reason.
    """
    buckets: dict[type, list] = {}
    for rec in records:
        buckets.setdefault(type(rec), []).append(rec)
    by_key: dict[tuple, Finding] = {}
    for det in DETECTIONS:
        for f in det.check(buckets.get(det.record_cls, []), ctx):
            f.level = det.level
            key = (f.kind, f.location, f.hint, f.group_key)
            if key in by_key:
                by_key[key].hits += 1
            else:
                f.hits = 1
                by_key[key] = f
    return [
        f if f.hits == 1
        else replace(f, message=f"{f.message}  (same defect hit {f.hits} times at this location)")
        for f in by_key.values()
    ]


# ---------------------------------------------------------------------------
# Report file (sanitizer_report.<launch_id>.bin)
#
# Committed report tag + execution status | region count | length-delimited regions
# ---------------------------------------------------------------------------


_COMMITTED_REPORT_MAGIC = 0x535A5231


def build_report_file(region_chunks: list[bytes], path: str, *, execution_complete: bool) -> None:
    """Persist committed regions and whether the launch completed."""
    with open(path, "wb") as f:
        f.write(struct.pack("<II", _COMMITTED_REPORT_MAGIC, int(execution_complete)))
        f.write(struct.pack("<I", len(region_chunks)))
        for chunk in region_chunks:
            f.write(struct.pack("<I", len(chunk)))
            f.write(chunk)


def scan_report_file(path: str, source_file: str) -> list[Finding]:
    """Read committed reports or archived counter-prefixed reports from older writers."""
    with open(path, "rb") as f:
        data = f.read()
    execution_complete = None
    pos = 0
    if len(data) >= 4 and struct.unpack_from("<I", data)[0] == _COMMITTED_REPORT_MAGIC:
        if len(data) < 8 or struct.unpack_from("<I", data, 4)[0] not in (0, 1):
            raise SanitizerReportError("invalid committed report execution status")
        execution_complete = bool(struct.unpack_from("<I", data, 4)[0])
        pos = 8
    if len(data) - pos < 4:
        raise SanitizerReportError("report is missing the region count")
    (region_count,) = struct.unpack_from("<I", data, pos)
    pos += 4
    region_chunks = []
    for region_idx in range(region_count):
        if pos + 4 > len(data):
            raise SanitizerReportError(
                f"report is truncated before region {region_idx} length")
        (chunk_len,) = struct.unpack_from("<I", data, pos)
        pos += 4
        if chunk_len > len(data) - pos:
            raise SanitizerReportError(
                f"report region {region_idx} claims {chunk_len} bytes, "
                f"but only {len(data) - pos} remain")
        region_chunks.append(data[pos:pos + chunk_len])
        pos += chunk_len
    if pos != len(data):
        raise SanitizerReportError(
            f"report has {len(data) - pos} trailing bytes after {region_count} regions")
    if execution_complete is None:
        return run_replay(decode_regions(region_chunks), ReplayContext(source_file))
    findings, evidence = replay_committed_regions(
        region_chunks, source_file, execution_complete=execution_complete)
    if not execution_complete or any(region.status in ("UNAVAILABLE", "INVALID_TAIL") for region in evidence):
        error = SanitizerReportError("committed report is incomplete; verified findings are available on the error")
        error.sanitizer_findings = findings
        raise error
    if any(region.status == "OVERFLOW" for region in evidence):
        warnings.warn(f"Sanitizer log overflow; findings cover only the recorded operations. See {path}",
                      RuntimeWarning, stacklevel=2)
    return findings
