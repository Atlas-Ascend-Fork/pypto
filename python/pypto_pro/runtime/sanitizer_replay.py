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

"""Sanitizer log replay: decode committed records and run every detection over them.

The decoder and the detections are native (framework/src/interface/pypto_pro/sanitizer); this module is the
entry the runtime uses and keeps the report vocabulary: findings, region evidence, the error types and the
report-file entry points.

Record types by detection id; RECORD_TYPES and the classes below derive from the native layout:

=====  ==========  ======================  =====================================================
id     record      finding kinds           checked fact
1      GmAccess    GM_OUT_OF_BOUNDS        GM access window against the tensor shape
2      TileAccess  TILE_OUT_OF_BOUNDS      tile transfer offsets against the tile dims
                  TILE_SLICE_UNALIGNED    slice start against the layout alignment
3      Mutex       MUTEX_*                 mutex lock and unlock pairing
4      ViewShape   GM_OUT_OF_BOUNDS        make_tensor view against the source capacity
5      TileScalar  TILE_OUT_OF_BOUNDS      getval/setval against the tile element count
6      TileDecl    TILE_OVERLAP            tile address ranges must not intersect
7      Phase       PHASE_*                 unit_flag state machine of the K chains
8      Sync        SYNC_*                  sync_src and sync_dst alternation
9      ScalarAxis  GM/TILE_OUT_OF_BOUNDS   scalar coordinate against the logical or valid bound
=====  ==========  ======================  =====================================================
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
import os
import struct
import warnings

from pypto.pypto_impl import ir
from pypto_pro._errors import CommonInner, RuntimeFailure

try:
    REGION_HEADER_WORDS = ir.SANITIZER_REGION_HEADER_WORDS
    REGION_HEADER_BYTES = REGION_HEADER_WORDS * 4
    SANITIZER_COMMIT_MARKER_WORDS = ir.SANITIZER_COMMIT_MARKER_WORDS
    COMMIT_MARKER_WORDS = SANITIZER_COMMIT_MARKER_WORDS  # the name the runtime and the tests use
    SANITIZER_REGION_OVERFLOW = ir.SANITIZER_REGION_OVERFLOW
    SANITIZER_HEADER_MAGIC = ir.SANITIZER_HEADER_MAGIC
    SANITIZER_HEADER_CAPACITY_WORDS = ir.SANITIZER_HEADER_CAPACITY_WORDS
    SANITIZER_HEADER_ATTEMPTED_RECORDS = ir.SANITIZER_HEADER_ATTEMPTED_RECORDS
    SANITIZER_HEADER_COMMITTED_RECORDS = ir.SANITIZER_HEADER_COMMITTED_RECORDS
    SANITIZER_HEADER_COMMITTED_WORDS = ir.SANITIZER_HEADER_COMMITTED_WORDS
    SANITIZER_HEADER_DROPPED_RECORDS = ir.SANITIZER_HEADER_DROPPED_RECORDS
    SANITIZER_HEADER_STATE = ir.SANITIZER_HEADER_STATE
    SANITIZER_HEADER_RESERVED_WORDS = ir.SANITIZER_HEADER_RESERVED_WORDS
    SANITIZER_REGION_MAGIC = ir.SANITIZER_REGION_MAGIC
    RECORD_MAGIC = ir.SANITIZER_RECORD_MAGIC
    sanitizer_record_layouts = ir.sanitizer_record_layouts
    ir.sanitizer_replay_regions  # noqa: B018 - the native replay must exist
    ir.SanitizerFinding.stop_kind  # noqa: B018 - interruption reporting needs native stop information
except (AttributeError, ImportError) as exc:
    raise RuntimeFailure(
        "Sanitizer requires matching PyPTO Python and native builds with the C++ replay. "
        "Rebuild or reinstall both from the same PyPTO package."
    ) from exc


# ---- Records: namedtuples derived from the C++ record structs ----

# Only TileAccess and PhaseAccess have legacy optional fields before line and region
_SENTINEL_FIELDS = {
    2: {"layout_kind", "inner_rows", "inner_cols", "base_addr", "shape_row", "shape_col", "dtype_bits"},
    7: {"acc_src_addr", "acc_valid_rows", "acc_valid_cols", "acc_src_valid_rows", "acc_src_valid_cols"},
}


def _record_type(det_id: int, name: str, fields, wire: str):
    names = list(fields) + ["region"]
    sentinels = _SENTINEL_FIELDS.get(det_id, ())
    sentinel = [field in sentinels for field in names]
    first = next((index for index, flag in enumerate(sentinel) if flag), len(names) - 1)
    defaults = tuple(-1 if flag else 0 for flag in sentinel[first:])
    for field in names:
        if field in ("det_id", "WIRE", "STRUCT"):
            raise CommonInner(f"Sanitizer record {name} (id {det_id}) uses reserved field {field!r}")
    try:
        cls = collections.namedtuple(name, names, defaults=defaults)
    except ValueError as exc:
        raise CommonInner(f"Invalid sanitizer record {name} (id {det_id}): {exc}") from exc
    cls.det_id = det_id
    cls.WIRE = wire
    cls.STRUCT = struct.Struct("<I" + "".join("I" if c == "u" else "i" for c in cls.WIRE))
    return cls


RECORD_TYPES: dict[int, type] = {
    det_id: _record_type(
        det_id, name + "Record", [field for field, _kind in fields], "".join(kind for _field, kind in fields)
    )
    for det_id, (name, fields) in sanitizer_record_layouts().items()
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


# ---- Findings and the replay context ----


@dataclass
class Finding:
    kind: str
    message: str
    location: str = "<unknown>"
    hint: str = ""
    level: str = "ERROR"
    hits: int = 1  # how many records raised this exact diagnostic
    group_key: tuple[str, ...] = ()  # Identity text of the detection's key tuple, kept apart when folding repeats
    stop_kind: str = ""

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


@dataclass(frozen=True)
class RegionEvidence:
    region: int
    status: str
    valid_records: int
    attempted_records: int = 0
    dropped_records: int = 0
    reason: str = ""
    valid_words: int = 0


def _bytes_chunks(region_chunks: list[bytes]) -> list[bytes]:
    # Device reads hand over bytearray or memoryview objects; the native entry takes bytes
    return [chunk if isinstance(chunk, bytes) else bytes(chunk) for chunk in region_chunks]


def _finding(native) -> Finding:
    # The native group key is the text form of the identity tuple; it only takes part in equality
    return Finding(
        native.kind,
        native.message,
        native.location,
        native.hint,
        native.level,
        native.hits,
        (native.group_key,),
        native.stop_kind,
    )


def _region(native) -> RegionEvidence:
    return RegionEvidence(
        native.region,
        native.status,
        native.valid_records,
        native.attempted_records,
        native.dropped_records,
        native.reason,
        native.valid_words,
    )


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
        header, reason = ir.sanitizer_region_header(_bytes_chunks([chunk])[0], expected_capacity)
        if reason:
            raise SanitizerReportError(reason)
        return cls(
            header.attempted,
            header.committed,
            header.committed_words,
            header.dropped,
            header.state,
            header.reserved_words,
        )


def initial_region_header(capacity: int) -> tuple[int, ...]:
    """Set the version and payload budget before writers reserve any slots."""
    header = [0] * REGION_HEADER_WORDS
    header[SANITIZER_HEADER_MAGIC] = SANITIZER_REGION_MAGIC
    header[SANITIZER_HEADER_CAPACITY_WORDS] = capacity
    return tuple(header)


# ---- Replay ----


def replay_committed_regions(
    region_chunks: list[bytes], source_file: str, *, execution_complete: bool, max_records: int | None = None
):
    """Replay verified prefixes and suppress hypotheses that require end of execution."""
    findings, evidence = ir.sanitizer_replay_regions(
        _bytes_chunks(region_chunks), source_file, execution_complete, max_records
    )
    return [_finding(f) for f in findings], [_region(r) for r in evidence]


def decode_records(region_chunks: list[bytes], *, first_region: int = 0, max_records: int | None = None) -> list:
    """Decode the validated prefix of every region into records, for tools that inspect the raw log.

    first_region is the index of the first chunk, so a caller holding a subset can keep region ids.
    """
    records = []
    try:
        decoded = ir.sanitizer_decode_records(_bytes_chunks(region_chunks), max_records)
    except ValueError as exc:
        raise SanitizerReportError(str(exc)) from exc
    for region, det, words in decoded:
        cls = RECORD_TYPES[det]
        record = cls(*cls.STRUCT.unpack(words)[1:])
        records.append(record._replace(region=region + first_region))
    return records


# ---- Report file: committed tag, execution status, region count, length-delimited regions ----


def build_report_file(region_chunks: list[bytes], path: str, *, execution_complete: bool) -> None:
    """Persist committed regions and whether the launch completed."""
    ir.sanitizer_build_report_file(_bytes_chunks(region_chunks), os.fspath(path), execution_complete)


def scan_report_file(path: str, source_file: str) -> list[Finding]:
    """Read committed reports or archived counter-prefixed reports from older writers."""
    outcome = ir.sanitizer_scan_report_file(os.fspath(path), source_file)
    findings = [_finding(f) for f in outcome.findings]
    if outcome.incomplete:
        error = SanitizerReportError(outcome.error)
        if outcome.verified:
            # An incomplete committed report carries the findings of its verified prefix; a corrupt one has none
            error.sanitizer_findings = findings
        raise error
    if outcome.overflow:
        warnings.warn(
            f"Sanitizer log overflow; findings cover only the recorded operations. See {path}",
            RuntimeWarning,
            stacklevel=2,
        )
    return findings
