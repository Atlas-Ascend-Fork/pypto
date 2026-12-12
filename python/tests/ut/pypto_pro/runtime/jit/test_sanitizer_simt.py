# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host tests for sanitizer launch allocation, committed traces and fault recovery."""

from contextlib import nullcontext
import ctypes
import importlib
import struct
from threading import Event, Thread
from types import SimpleNamespace

from pypto_pro._errors import RuntimeFailure
from pypto_pro.runtime import sanitizer_recovery, sanitizer_runtime
from pypto_pro.runtime.sanitizer_recovery import WaitResult
from pypto_pro.runtime.sanitizer_replay import (
    RECORD_MAGIC,
    REGION_HEADER_BYTES,
    REGION_HEADER_WORDS,
    SanitizerReplayError,
    SanitizerReportError,
    SyncAccessRecord,
    TileScalarRecord,
    initial_region_header,
    replay_committed_regions,
    scan_report_file,
)
import pytest
import torch

from pypto.pypto_impl import ir

jit = importlib.import_module("pypto_pro.runtime.jit")


class Recovery:
    available = True

    def __init__(self, kind="COMPLETED", status=0):
        self.wait = WaitResult(kind, status, 20)
        self.calls = []

    def op_execute_timeout_ms(self):
        return None

    def wait_for_stream(self, handle, *, deadline_ms):
        self.calls.append(("wait", handle, deadline_ms))
        return self.wait

    def run_bounded(self, operation, timeout_ms, *, keepalive):
        assert timeout_ms > 0
        assert keepalive[0].numel() > 0
        return operation()

    def copy_device_to_host(self, address, size):
        self.calls.append(("read", size))
        return ctypes.string_at(address, size)

def _record(offset):
    return TileScalarRecord.STRUCT.pack((RECORD_MAGIC << 16) | TileScalarRecord.det_id, 1, 32, offset, 42)


def _chunk(capacity, *bodies, dropped=0):
    payload = bytearray()
    for body in bodies:
        checksum = sum(word for (word,) in struct.iter_unpack("<I", body)) & 0xFFFFFFFF
        payload += struct.pack("<III", len(payload) // 4 + 1, len(body) // 4, checksum)
        payload += body
    header = list(initial_region_header(capacity))
    header[ir.SANITIZER_HEADER_ATTEMPTED_RECORDS] = len(bodies) + dropped
    header[ir.SANITIZER_HEADER_COMMITTED_RECORDS] = len(bodies)
    header[ir.SANITIZER_HEADER_DROPPED_RECORDS] = dropped
    header[ir.SANITIZER_HEADER_STATE] = ir.SANITIZER_REGION_OVERFLOW if dropped else 0
    header[ir.SANITIZER_HEADER_COMMITTED_WORDS] = len(payload) // 4
    header[ir.SANITIZER_HEADER_RESERVED_WORDS] = len(payload) // 4
    return struct.pack(f"<{REGION_HEADER_WORDS}I", *header) + payload


def _buffer(capacity, chunk):
    padded = bytearray(chunk.ljust((capacity + REGION_HEADER_WORDS) * 4, b"\x00"))
    return torch.frombuffer(padded, dtype=torch.uint8)


def _replay(tmp_path, capacity, chunk, transport=None):
    transport = transport or Recovery()
    sanitizer_runtime.replay_sanitizer(
        _buffer(capacity, chunk), capacity, 1, str(tmp_path), "simt", "test.py",
        99, SimpleNamespace(query=lambda: True), transport,
    )
    return transport


def _report(tmp_path):
    return (tmp_path / "pypto_sanitizer_report.txt").read_text()


@pytest.mark.parametrize("aiv_per_block,slots,blocks,regions", [
    (2, 3, 1, 3), (2, 3, 4, 12), (1, 2, 3, 6), (0, 3, 3, 3),
])
def test_sanitizer_allocates_one_region_per_core(monkeypatch, aiv_per_block, slots, blocks, regions):
    observed = {}
    event = SimpleNamespace(query=lambda: True)

    def record_event():
        observed["event"] = event
        return event

    stream = SimpleNamespace(device=torch.device("cpu"), _as_parameter_=99, record_event=record_event)
    transport = Recovery()
    monkeypatch.setattr(jit.torch, "npu", SimpleNamespace(
        current_stream=lambda: stream, stream=lambda selected: nullcontext()), raising=False)
    monkeypatch.setattr(sanitizer_recovery, "get_acl_recovery", lambda: transport)
    monkeypatch.setattr(sanitizer_runtime, "replay_sanitizer", lambda *args: observed.update(replay=args))

    def launch(args, block_dim, selected):
        assert observed["event"] is event
        log, capacity = args[-2:]
        observed.update(log=log, capacity=capacity)
        assert args[0] == "user argument" and selected is stream
        rows = log.view(torch.int32).reshape(regions, capacity + REGION_HEADER_WORDS)
        assert rows[:, :REGION_HEADER_WORDS].tolist() == [list(initial_region_header(capacity))] * regions
        assert not rows[:, REGION_HEADER_WORDS:].any()

    monkeypatch.setattr(jit, "_build_launch_entry", lambda compiled: launch)
    monkeypatch.setattr(jit, "_sanitizer_sub_blocks", lambda compiled: slots)
    monkeypatch.setattr(jit, "KSANITIZER_LOG_BUDGET_BYTES", 768)
    compiled = SimpleNamespace(kernel_name="simt", source_file="test.py", target=SimpleNamespace(
        aiv_per_block=aiv_per_block))
    jit._build_sanitizer_entry(compiled, ".")(("user argument",), blocks, None)
    assert observed["log"].numel() == 768
    assert observed["capacity"] == 768 // (4 * regions) - REGION_HEADER_WORDS
    assert observed["replay"][2] == regions
    assert observed["replay"][6:8] == (stream, event)


@pytest.mark.parametrize("state,expected", [(ir.SANITIZER_REGION_OVERFLOW, "OVERFLOW"), (1 << 31, "INVALID_TAIL")])
def test_region_state_without_dropped_records(state, expected):
    chunk = bytearray(_chunk(16, _record(32)))
    struct.pack_into("<I", chunk, ir.SANITIZER_HEADER_STATE * 4, state)
    findings, regions = replay_committed_regions([chunk], "test.py", execution_complete=True)
    assert regions[0].status == expected and regions[0].dropped_records == 0
    assert [finding.kind for finding in findings] == ["TILE_OUT_OF_BOUNDS"]


def test_attempted_count_wraps_while_overflow_stays_set():
    chunk = bytearray(_chunk(16, _record(32), dropped=1))
    struct.pack_into("<I", chunk, ir.SANITIZER_HEADER_ATTEMPTED_RECORDS * 4, 0)
    struct.pack_into("<I", chunk, ir.SANITIZER_HEADER_DROPPED_RECORDS * 4, 0xFFFFFFFF)
    _, regions = replay_committed_regions([chunk], "test.py", execution_complete=True)
    assert regions[0].status == "OVERFLOW" and regions[0].valid_records == 1


def test_exact_fit_is_complete_not_inferred_overflow(tmp_path):
    body = _record(0)
    capacity = len(body) // 4 + ir.SANITIZER_COMMIT_MARKER_WORDS
    transport = _replay(tmp_path, capacity, _chunk(capacity, body))
    assert transport.calls == [("wait", 99, sanitizer_runtime._WAIT_WINDOW_MS)]
    assert "Coverage  : NOT_ASSESSED" in _report(tmp_path)
    assert "Trace     : COMPLETE" in _report(tmp_path)
    assert "no issues detected" in _report(tmp_path)
    assert scan_report_file(str(next(tmp_path.glob("sanitizer_report.*.bin"))), "test.py") == []


def test_completed_trace_still_raises_detection_findings(tmp_path):
    with pytest.raises(SanitizerReplayError) as error:
        _replay(tmp_path, 16, _chunk(16, _record(32)))
    assert [finding.kind for finding in error.value.findings] == ["TILE_OUT_OF_BOUNDS"]


def test_overflow_never_reports_clean(tmp_path):
    with pytest.warns(RuntimeWarning, match="overflow"):
        _replay(tmp_path, 16, _chunk(16, _record(0), dropped=1))
    assert "Trace     : PARTIAL" in _report(tmp_path)
    assert "no issues detected" not in _report(tmp_path)
    with pytest.warns(RuntimeWarning, match="overflow"):
        assert scan_report_file(str(next(tmp_path.glob("sanitizer_report.*.bin"))), "test.py") == []


@pytest.mark.parametrize("damage", ["sequence", "length", "checksum", "truncate", "reservation", "count"])
def test_only_verified_committed_records_contribute_findings(damage):
    record = _record(32)
    size = len(record) + ir.SANITIZER_COMMIT_MARKER_WORDS * 4
    chunk = bytearray(_chunk(32, record, record))
    second = REGION_HEADER_BYTES + size
    if damage in ("sequence", "length", "checksum"):
        field = {"sequence": 0, "length": 1, "checksum": 2}[damage]
        index = second + field * 4
        chunk[index] ^= 1
    elif damage == "truncate":
        chunk.pop()
    elif damage == "reservation":
        struct.pack_into("<I", chunk, ir.SANITIZER_HEADER_COMMITTED_WORDS * 4, size // 4)
    else:
        struct.pack_into("<I", chunk, ir.SANITIZER_HEADER_COMMITTED_RECORDS * 4, 1)

    findings, regions = replay_committed_regions([chunk], "test.py", execution_complete=False)
    assert regions[0].status == "INVALID_TAIL"
    expected_records = 2 if damage == "count" else 1
    assert regions[0].valid_records == expected_records
    assert regions[0].valid_words == expected_records * (size // 4)
    assert [(finding.kind, finding.hits) for finding in findings] == [("TILE_OUT_OF_BOUNDS", expected_records)]


def test_corrupt_region_frontier_fails_closed(tmp_path):
    chunk = bytearray(_chunk(32))
    struct.pack_into("<I", chunk, ir.SANITIZER_HEADER_COMMITTED_WORDS * 4, 33)
    with pytest.raises(SanitizerReportError, match="UNAVAILABLE") as error:
        _replay(tmp_path, 32, chunk)
    assert error.value.sanitizer_findings == []
    assert "exceeds capacity" in _report(tmp_path)
    assert "no issues detected" not in _report(tmp_path)


def test_incomplete_execution_skips_terminal_only_checks():
    body = SyncAccessRecord.STRUCT.pack((RECORD_MAGIC << 16) | SyncAccessRecord.det_id, 1, 1, 4, 1, 20)
    chunk = _chunk(32, body)
    complete, _ = replay_committed_regions([chunk], "test.py", execution_complete=True)
    prefix, _ = replay_committed_regions([chunk], "test.py", execution_complete=False)
    assert [finding.kind for finding in complete] == ["SYNC_UNPAIRED_SRC"]
    assert prefix == []


@pytest.mark.parametrize("status", [507015, 507034, 507901, 207018])
def test_failed_wait_recovers_verified_findings(tmp_path, status):
    transport = Recovery("FAILED", status)
    with pytest.raises(RuntimeFailure, match=rf"FAILED \(ACL status {status}\).*RECOVERED_PREFIX") as error:
        _replay(tmp_path, 32, _chunk(32, _record(32)), transport)
    assert [call[0] for call in transport.calls] == ["wait", "read", "read"]
    assert [finding.kind for finding in error.value.sanitizer_findings] == ["TILE_OUT_OF_BOUNDS"]
    assert "Coverage  : NOT_ASSESSED" in _report(tmp_path)
    assert "TILE_OUT_OF_BOUNDS" in _report(tmp_path)


def test_empty_fault_trace_is_not_clean(tmp_path):
    transport = Recovery("FAILED", 507015)
    with pytest.raises(RuntimeFailure, match="507015.*UNAVAILABLE") as error:
        _replay(tmp_path, 32, _chunk(32), transport)
    assert [call[0] for call in transport.calls] == ["wait", "read"]
    assert error.value.sanitizer_findings == []
    assert "no issues detected" not in _report(tmp_path)


def test_failed_final_read_reports_no_evidence(tmp_path):
    transport = Recovery("FAILED", 507014)

    def failed_read(address, size):
        raise RuntimeError("device unavailable after fault")

    transport.copy_device_to_host = failed_read
    with pytest.raises(RuntimeFailure, match="507014.*UNAVAILABLE") as error:
        _replay(tmp_path, 32, _chunk(32, _record(32)), transport)
    assert error.value.sanitizer_findings == []
    assert "region 0: UNAVAILABLE" in _report(tmp_path)
    assert "device unavailable after fault" in _report(tmp_path)


def test_timed_out_final_read_reports_no_evidence(tmp_path):
    class TimedOutRecovery(Recovery):
        def run_bounded(self, operation, timeout_ms, *, keepalive):
            raise TimeoutError("ACL recovery exceeded 3000 ms")

    with pytest.raises(RuntimeFailure, match="507015.*UNAVAILABLE") as error:
        _replay(tmp_path, 32, _chunk(32, _record(32)), TimedOutRecovery("FAILED", 507015))
    assert error.value.sanitizer_findings == []
    assert "raw trace copy timed out" in _report(tmp_path)


def test_event_query_error_still_allows_clean_completion(tmp_path):
    capacity = 16
    transport = Recovery()
    waits = iter((WaitResult("TIMEOUT", 507046, 60000), WaitResult("COMPLETED", 0, 1)))
    transport.wait_for_stream = lambda *args, **kwargs: next(waits)

    def query():
        raise RuntimeError("event status unavailable")

    sanitizer_runtime.replay_sanitizer(_buffer(capacity, _chunk(capacity)), capacity, 1, str(tmp_path),
                                      "simt", "test.py", 99, SimpleNamespace(query=query), transport)
    assert not transport.calls
    assert "no issues detected" in _report(tmp_path)


def test_fault_before_log_initialization_skips_the_read(tmp_path):
    transport = Recovery("FAILED", 507015)
    event = SimpleNamespace(query=lambda: False)
    with pytest.raises(RuntimeFailure, match="507015.*UNAVAILABLE"):
        sanitizer_runtime.replay_sanitizer(_buffer(32, _chunk(32)), 32, 1, str(tmp_path), "simt", "test.py",
                                          99, event, transport)
    assert [call[0] for call in transport.calls] == ["wait"]
    assert "initialization could not be confirmed" in _report(tmp_path)


def test_report_io_failure_preserves_execution_error(tmp_path):
    transport = Recovery("FAILED", 507015)
    with pytest.raises(RuntimeFailure, match="507015.*recovery failed") as error:
        _replay(tmp_path / "missing", 32, _chunk(32, _record(32)), transport)
    assert isinstance(error.value.__cause__, OSError)



@pytest.mark.parametrize("regions", [24, 32])
def test_sanitizer_rejects_nonpositive_capacity_before_launch(monkeypatch, regions):
    monkeypatch.setattr(jit, "KSANITIZER_LOG_BUDGET_BYTES", 768)
    monkeypatch.setattr(jit, "_sanitizer_sub_blocks", lambda compiled: 1)
    monkeypatch.setattr(jit, "_build_launch_entry", lambda compiled: lambda *args: pytest.fail("unexpected launch"))
    monkeypatch.setattr(sanitizer_recovery, "get_acl_recovery", lambda: pytest.fail("unexpected recovery setup"))
    compiled = SimpleNamespace(target=SimpleNamespace(aiv_per_block=0))
    with pytest.raises(RuntimeFailure, match="log budget is too small"):
        jit._build_sanitizer_entry(compiled, ".")((), regions, None)


def test_corrupt_tail_report_preserves_verified_findings(tmp_path):
    capacity = 32
    body = _record(32)
    chunk = bytearray(_chunk(capacity, body, body))
    second_checksum = REGION_HEADER_BYTES + len(body) + 5 * 4
    chunk[second_checksum] ^= 1
    with pytest.raises(SanitizerReplayError) as live:
        _replay(tmp_path, capacity, chunk)

    report = _report(tmp_path)
    assert "Trace     : PARTIAL" in report
    assert "INVALID_TAIL" in report and "checksum mismatch" in report
    assert "TILE_OUT_OF_BOUNDS" in report and "no issues detected" not in report
    binary = next(tmp_path.glob("sanitizer_report.*.bin"))
    with pytest.raises(SanitizerReportError, match="incomplete") as offline:
        scan_report_file(str(binary), "test.py")
    assert offline.value.sanitizer_findings == live.value.findings


def test_raw_timeout_publishes_only_complete_regions():
    capacity = 32
    first, second = _chunk(capacity, _record(32)), _chunk(capacity, _record(0))
    log = torch.cat((_buffer(capacity, first), _buffer(capacity, second)))
    second_payload = log.data_ptr() + (capacity + 2 * REGION_HEADER_WORDS) * 4
    entered, release = Event(), Event()
    worker = None

    class PausedRecovery(Recovery):
        def copy_device_to_host(self, address, size):
            if address == second_payload:
                entered.set()
                assert release.wait(5)
            return super().copy_device_to_host(address, size)

        def run_bounded(self, operation, timeout_ms, *, keepalive):
            nonlocal worker
            worker = Thread(target=operation, daemon=True)
            worker.start()
            assert entered.wait(5)
            raise TimeoutError("blocked on the second payload")

    try:
        chunks, errors, details = sanitizer_runtime._read_device_log(log, capacity, 2, PausedRecovery(), object())
        assert chunks == [first, b""]
        assert not errors and len(details) == 1 and "timed out" in details[0]
    finally:
        release.set()
        if worker is not None:
            worker.join(5)
    assert not worker.is_alive()
    assert chunks == [first, b""]
