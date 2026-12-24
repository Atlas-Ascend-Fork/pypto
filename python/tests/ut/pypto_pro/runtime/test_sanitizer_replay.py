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

"""Python entry of the sanitizer replay.

The decoder and the detections are native; their behaviour is pinned by the C++ parity test over
framework/tests/ut/interface/src/pypto_pro/sanitizer/testdata/sanitizer_replay_baseline.json. These tests cover
what stays in Python: the wrapper's objects and errors, and the report-file entry points.
"""

from importlib.util import module_from_spec, spec_from_file_location
import struct

from pypto_pro._errors import CommonInner, RuntimeFailure
import pypto_pro.runtime.sanitizer_replay as replay_module
from pypto_pro.runtime.sanitizer_replay import (
    RECORD_TYPES,
    REGION_HEADER_BYTES,
    MutexAccessRecord,
    RegionHeader,
    SanitizerReportError,
    TileAccessRecord,
    build_report_file,
    decode_records,
    replay_committed_regions,
    scan_report_file,
)
import pytest
from sanitizer_test_utils import WORD_BYTES
from sanitizer_test_utils import encode_record as _body
from sanitizer_test_utils import encode_region as _chunk

from pypto.pypto_impl import ir

_DOUBLE_LOCK = [
    MutexAccessRecord(mutex_id=7, pipe=4, is_lock=1, line=10),
    MutexAccessRecord(mutex_id=7, pipe=4, is_lock=1, line=12),
]


def test_replay_error_exposes_sanitizer_findings_alias():
    from pypto_pro.runtime.sanitizer_replay import SanitizerReplayError

    error = SanitizerReplayError([])
    assert error.findings == error.sanitizer_findings == []


@pytest.mark.parametrize(
    "name",
    ["SANITIZER_REGION_HEADER_WORDS", "sanitizer_replay_regions", "sanitizer_record_layouts", "SanitizerFinding"],
)
def test_missing_native_replay_symbol_explains_version_mismatch(monkeypatch, name):
    monkeypatch.delattr(ir, name)
    spec = spec_from_file_location("_sanitizer_replay_compat", replay_module.__file__)
    module = module_from_spec(spec)
    with pytest.raises(RuntimeFailure, match="matching PyPTO Python and native builds") as err:
        spec.loader.exec_module(module)
    assert name in str(err.value.__cause__)


def test_record_types_derive_from_the_native_layout():
    layouts = ir.sanitizer_record_layouts()
    assert sorted(RECORD_TYPES) == sorted(layouts)
    for det_id, (name, fields) in layouts.items():
        record = RECORD_TYPES[det_id]
        assert record.__name__ == name + "Record"
        assert record._fields == tuple(field for field, _kind in fields) + ("region",)
        # The wire body is the record head plus one word per field
        assert record.STRUCT.size == WORD_BYTES * (len(fields) + 1)


def test_record_types_keep_the_constructor_defaults():
    # Sentinel fields default to -1 (unknown); line and region default to 0
    assert TileAccessRecord._field_defaults == {
        "layout_kind": -1,
        "inner_rows": -1,
        "inner_cols": -1,
        "base_addr": -1,
        "shape_row": -1,
        "shape_col": -1,
        "dtype_bits": -1,
        "line": 0,
        "region": 0,
    }
    record = TileAccessRecord(dim_row=64, dim_col=64, off_row=0, off_col=0, acc_row=32, acc_col=32)
    assert record.layout_kind == record.inner_rows == record.inner_cols == -1
    assert record.base_addr == record.shape_row == record.shape_col == record.dtype_bits == -1
    assert record.line == record.region == 0


def test_new_record_does_not_inherit_legacy_sentinels():
    record = replay_module._record_type(10, "NewRecord", ["base_addr", "line"], "uu")
    assert record._field_defaults == {"region": 0}
    assert record(8, 20).base_addr == 8


@pytest.mark.parametrize("field", ["det_id", "WIRE", "STRUCT", "line", "region", "class", "_hidden"])
def test_record_rejects_invalid_python_fields(field):
    with pytest.raises(CommonInner, match="NewRecord") as err:
        replay_module._record_type(10, "NewRecord", [field, "line"], "uu")
    assert field in str(err.value)


def test_replayed_findings_keep_the_report_text_form():
    findings, evidence = replay_committed_regions([_chunk(64, *_DOUBLE_LOCK)], "kernel.py", execution_complete=True)
    assert [(region.status, region.valid_records) for region in evidence] == [("VALID", 2)]
    assert len(findings) == 1
    finding = findings[0]
    assert finding.kind == "MUTEX_DOUBLE_LOCK"
    assert finding.stop_kind == "LOCK"
    assert finding.level == "ERROR" and finding.hits == 1
    assert finding.location == "kernel.py:12"
    assert finding.message.startswith("mutex_lock(mutex_id=7, pipe=V, region=0) executes before")
    assert finding.hint.startswith("A mutex key must alternate lock and unlock")
    assert str(finding) == f"{finding.kind}: {finding.message} at kernel.py:12\nHint: {finding.hint}"


def test_pending_execution_suppresses_end_of_execution_conclusions():
    unlocked = [MutexAccessRecord(mutex_id=1, pipe=5, is_lock=1, line=30)]
    finished, _ = replay_committed_regions([_chunk(64, *unlocked)], "kernel.py", execution_complete=True)
    pending, _ = replay_committed_regions([_chunk(64, *unlocked)], "kernel.py", execution_complete=False)
    assert [finding.kind for finding in finished] == ["UNPAIRED_MUTEX_LOCK"]
    assert finished[0].stop_kind == ""
    assert pending == []


def test_decode_records_returns_the_committed_records_with_their_region():
    chunks = [_chunk(64, *_DOUBLE_LOCK), _chunk(64, MutexAccessRecord(mutex_id=9, pipe=1, is_lock=1, line=40))]
    records = decode_records(chunks)
    assert [(record.mutex_id, record.line, record.region) for record in records] == [(7, 10, 0), (7, 12, 0), (9, 40, 1)]
    # max_records bounds the validated prefix of every region
    assert decode_records(chunks, max_records=1) == records[:1] + records[2:]
    with pytest.raises(SanitizerReportError, match="truncated record"):
        decode_records([_chunk(64, *_DOUBLE_LOCK)[:-4]])


def _gm_access(offset, rows, inner=None, column=0):
    fields = dict(ndim=3, off0=offset, off1=0, off2=column, off3=0, off4=0,
                  dim0=4, dim1=8 if inner is None else inner, dim2=64, dim3=0, dim4=0,
                  acc_row=rows, acc_col=64, win_ax0=0, win_ax1=2, line=17)
    if inner is None:
        return RECORD_TYPES[1](**fields)
    return RECORD_TYPES[10](**fields, nd_inner=inner)


def test_mixed_gm_layouts_keep_event_order_and_region_identity(tmp_path):
    first = _gm_access(1, 4)
    merged = _gm_access(2, 17, 8)
    last = _gm_access(3, 2)
    records = [first, merged, last, merged]
    chunks = [_chunk(128, *records), _chunk(128, merged)]
    assert decode_records(chunks) == [*records, merged._replace(region=1)]
    findings, evidence = replay_committed_regions(chunks, "kernel.py", execution_complete=True)
    assert [e.valid_records for e in evidence] == [4, 1]
    assert [(f.kind, f.location, f.hits) for f in findings] == [
        ("GM_OUT_OF_BOUNDS", "kernel.py:17", count) for count in (1, 3, 1)
    ]
    for offset, finding in enumerate(findings, 1):
        assert finding.message.startswith(f"offsets [{offset}, 0, 0] + ")
    assert "17 merged rows across 3 matrices" in findings[1].message
    path = tmp_path / "mixed.bin"
    build_report_file(chunks, str(path), execution_complete=True)
    assert scan_report_file(str(path), "kernel.py") == findings

    payload = b"".join(_body(record) for record in [*records, merged])
    chunk = struct.pack("<I", len(payload) // WORD_BYTES) + payload
    path.write_bytes(struct.pack("<II", 1, len(chunk)) + chunk)
    assert scan_report_file(str(path), "kernel.py") == findings


def test_partial_extended_gm_record_preserves_the_verified_prefix():
    chunk = _chunk(128, _gm_access(1, 4), _gm_access(2, 17, 8))[:-4]
    findings, evidence = replay_committed_regions([chunk], "kernel.py", execution_complete=False)
    assert [(e.status, e.valid_records) for e in evidence] == [("INVALID_TAIL", 1)]
    assert len(findings) == 1
    assert findings[0].message.endswith("dim0: offset 1 + valid_shape 4 = 5 > 4 (over by 1)")


@pytest.mark.parametrize("inner", [1, 8])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_merged_gm_outer_window_counts_partial_matrices(inner, delta):
    record = _gm_access(2, 2 * inner + delta, inner)
    findings, _ = replay_committed_regions([_chunk(64, record)], "kernel.py", execution_complete=True)
    if delta <= 0:
        assert findings == []
    else:
        assert len(findings) == 1
        unit = "matrices" if inner > 1 else "valid_shape"
        assert findings[0].message.endswith(f"dim0: offset 2 + {unit} 3 = 5 > 4 (over by 1)")


def test_merged_gm_column_window_is_independent_of_the_row_count():
    record = _gm_access(2, 16, 8, column=1)
    findings, _ = replay_committed_regions([_chunk(64, record)], "kernel.py", execution_complete=True)
    assert len(findings) == 1
    assert findings[0].message.split(" — ")[1] == "dim2: offset 1 + valid_shape 64 = 65 > 64 (over by 1)"


def test_report_file_round_trip_matches_the_in_process_replay(tmp_path):
    chunks = [_chunk(64, *_DOUBLE_LOCK)]
    expected, _ = replay_committed_regions(chunks, "kernel.py", execution_complete=True)
    path = tmp_path / "sanitizer_report.bin"
    build_report_file(chunks, str(path), execution_complete=True)
    # 0x535A5231 is the committed report tag of the file format
    assert path.read_bytes()[:12] == struct.pack("<III", 0x535A5231, 1, 1)
    assert scan_report_file(str(path), "kernel.py") == expected


def test_incomplete_committed_report_raises_with_its_verified_findings(tmp_path):
    chunks = [_chunk(64, *_DOUBLE_LOCK)]
    path = tmp_path / "sanitizer_report.bin"
    build_report_file(chunks, str(path), execution_complete=False)
    with pytest.raises(SanitizerReportError, match="incomplete") as caught:
        scan_report_file(str(path), "kernel.py")
    expected, _ = replay_committed_regions(chunks, "kernel.py", execution_complete=False)
    assert caught.value.sanitizer_findings == expected


def test_report_file_overflow_warns_and_keeps_the_complete_records(tmp_path):
    chunks = [_chunk(64, *_DOUBLE_LOCK, dropped=3)]
    path = tmp_path / "sanitizer_report.bin"
    build_report_file(chunks, str(path), execution_complete=True)
    with pytest.warns(RuntimeWarning, match="log overflow"):
        findings = scan_report_file(str(path), "kernel.py")
    assert [finding.kind for finding in findings] == ["MUTEX_DOUBLE_LOCK"]


def test_archived_counter_prefixed_report_still_scans(tmp_path):
    # Older writers stored one counter-prefixed region per file without the committed report tag
    chunk = struct.pack("<I", len(_DOUBLE_LOCK) * 5) + b"".join(_body(record) for record in _DOUBLE_LOCK)
    path = tmp_path / "sanitizer_report.bin"
    path.write_bytes(struct.pack("<II", 1, len(chunk)) + chunk)
    assert [finding.kind for finding in scan_report_file(str(path), "kernel.py")] == ["MUTEX_DOUBLE_LOCK"]


@pytest.mark.parametrize(
    "mutate,reason",
    [
        (lambda chunk:chunk[:REGION_HEADER_BYTES - 4], "region header is unavailable or truncated"),
        (lambda chunk:struct.pack("<I", 0) + chunk[4:], "invalid sanitizer region version or magic"),
        (lambda chunk:chunk[:4] + struct.pack("<I", 0) + chunk[8:], "invalid region capacity 0"),
    ],
)
def test_region_header_rejects_untrusted_headers(mutate, reason):
    with pytest.raises(SanitizerReportError, match=reason):
        RegionHeader.read(mutate(_chunk(64, *_DOUBLE_LOCK)))


def test_region_header_reports_the_reservation_state():
    header = RegionHeader.read(_chunk(64, *_DOUBLE_LOCK, dropped=2), expected_capacity=64)
    assert (header.attempted, header.committed, header.dropped) == (4, 2, 2)
    assert header.state == ir.SANITIZER_REGION_OVERFLOW
    assert header.committed_words == header.reserved_words == 2 * (3 + 5)
    with pytest.raises(SanitizerReportError, match="invalid region capacity 64"):
        RegionHeader.read(_chunk(64, *_DOUBLE_LOCK), expected_capacity=128)
