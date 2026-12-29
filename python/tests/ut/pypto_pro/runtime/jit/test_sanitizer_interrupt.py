# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text.
# -----------------------------------------------------------------------------------------------------------
"""Host tests for the report a user interrupt produces while a sanitizer launch has not returned."""

import ctypes
import re
import signal
import struct
from threading import Event, Thread, get_native_id
from types import SimpleNamespace

from pypto_pro.runtime import sanitizer_runtime
from pypto_pro.runtime.sanitizer_recovery import WaitResult
from pypto_pro.runtime.sanitizer_replay import (
    RECORD_MAGIC,
    REGION_HEADER_BYTES,
    REGION_HEADER_WORDS,
    Finding,
    MutexAccessRecord,
    PhaseAccessRecord,
    SanitizerReportError,
    SyncAccessRecord,
    TileScalarRecord,
    initial_region_header,
    scan_report_file,
)
import pytest
import torch

from pypto.pypto_impl import ir

CAPACITY = 128


class HungRecovery:
    """Answer a scripted wait sequence and serve the log buffer through ``copy_device_to_host``."""

    def __init__(self, polls=(), interrupt_at=None, read_timeout_at=None):
        self.polls = iter(polls)
        self.interrupt_at = interrupt_at
        self.read_timeout_at = read_timeout_at
        self.waits = self.reads = 0
        self.calls = []

    def op_execute_timeout_ms(self):
        return None

    def wait_for_stream(self, handle, *, deadline_ms):
        self.waits += 1
        self.calls.append(("wait", deadline_ms))
        if self.waits == self.interrupt_at:
            raise KeyboardInterrupt
        code = next(self.polls, 107019)
        kind = "TIMEOUT" if code in (107019, 507046) else "COMPLETED" if code == 0 else "FAILED"
        return WaitResult(kind, code, deadline_ms)

    def run_bounded(self, operation, timeout_ms, *, keepalive):
        if self.read_timeout_at == self.reads + 1:
            self.reads += 1
            raise TimeoutError("device copy did not return")
        return operation()

    def copy_device_to_host(self, address, size):
        self.reads += 1
        return ctypes.string_at(address, size)


def _lock(line):
    return MutexAccessRecord.STRUCT.pack((RECORD_MAGIC << 16) | MutexAccessRecord.det_id, 7, 1, 1, line)


def _wait(line, event_id=5):
    return SyncAccessRecord.STRUCT.pack((RECORD_MAGIC << 16) | SyncAccessRecord.det_id, event_id, 1, 2, 0, line)


def _set(line, event_id=5):
    return SyncAccessRecord.STRUCT.pack((RECORD_MAGIC << 16) | SyncAccessRecord.det_id, event_id, 1, 2, 1, line)


def _phased_read(line):
    # op_kind 6 is a store reading the accumulator; phase 2 makes it wait for a unit_flag no write has set.
    return PhaseAccessRecord.STRUCT.pack((RECORD_MAGIC << 16) | PhaseAccessRecord.det_id, 6, 2, 0, 0, 0, 0, 0, 0, line)


def _tile(offset):
    return TileScalarRecord.STRUCT.pack((RECORD_MAGIC << 16) | TileScalarRecord.det_id, 1, 32, offset, 42)


def _chunk(*bodies, dropped=0):
    payload = bytearray()
    for body in bodies:
        checksum = sum(word for (word,) in struct.iter_unpack("<I", body)) & 0xFFFFFFFF
        payload += struct.pack("<III", len(payload) // 4 + 1, len(body) // 4, checksum)
        payload += body
    header = list(initial_region_header(CAPACITY))
    header[ir.SANITIZER_HEADER_ATTEMPTED_RECORDS] = len(bodies) + dropped
    header[ir.SANITIZER_HEADER_COMMITTED_RECORDS] = len(bodies)
    header[ir.SANITIZER_HEADER_DROPPED_RECORDS] = dropped
    header[ir.SANITIZER_HEADER_STATE] = ir.SANITIZER_REGION_OVERFLOW if dropped else 0
    header[ir.SANITIZER_HEADER_COMMITTED_WORDS] = len(payload) // 4
    header[ir.SANITIZER_HEADER_RESERVED_WORDS] = len(payload) // 4
    return struct.pack(f"<{REGION_HEADER_WORDS}I", *header) + payload


def _buffer(chunks):
    stride = (CAPACITY + REGION_HEADER_WORDS) * 4
    padded = bytearray().join(chunk.ljust(stride, b"\x00") for chunk in chunks)
    return torch.frombuffer(padded, dtype=torch.uint8)


def _run(tmp_path, chunks, transport, query=lambda: True):
    sanitizer_runtime.replay_sanitizer(
        _buffer(chunks), CAPACITY, len(chunks), str(tmp_path), "simt", "test.py", 99,
        SimpleNamespace(query=query), transport)


def _interrupted(tmp_path, monkeypatch, chunks, transport, query=lambda: True):
    """Run a launch that ends with a user interrupt; ``exits`` counts how often the process would end."""
    exits, restores = [], []
    monkeypatch.setattr(sanitizer_runtime, "_exit_like_terminated", lambda: exits.append(1))
    monkeypatch.setattr(sanitizer_runtime.signal, "signal", lambda *args: restores.append(args))
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, chunks, transport, query)
    assert exits == [1]
    return (tmp_path / "pypto_sanitizer_report.txt").read_text(), restores


def _section(text, start="----- interrupted kernel 'simt' launch"):
    return text.split(start, 1)[1].split("----- end interrupted launch", 1)[0]


def test_interrupt_reports_confirmed_findings_where_it_stopped_and_ends_the_process(tmp_path, monkeypatch):
    text, restores = _interrupted(tmp_path, monkeypatch, [_chunk(_lock(66), _lock(67))], HungRecovery(interrupt_at=1))
    section = _section(text)
    assert f"Host TID  : {get_native_id()}" in section.splitlines()
    assert "Execution : INTERRUPTED by user" in section
    assert "Trace     : RECOVERED_PREFIX" in section
    assert "MUTEX_DOUBLE_LOCK" in section and "UNPAIRED_MUTEX_LOCK" not in section  # Only checks that need no end.
    assert "LOCK at test.py:67: mutex_lock(mutex_id=7" in section
    assert "------ SUMMARY: 1 wait(s) never completed ------" in section
    assert restores == [(signal.SIGINT, signal.SIG_DFL)]  # A second Ctrl+C ends the process at any time from here on.
    assert "===== kernel 'simt' launch" not in text  # No final section follows an interrupt.


def test_interrupt_restores_the_default_handler_before_reading_and_exits_after_writing(tmp_path, monkeypatch):
    # Like mssanitizer: the first Ctrl+C is the only one the handler keeps; the next one ends the process.
    restores, written = [], {}
    monkeypatch.setattr(sanitizer_runtime.signal, "signal", lambda *args: restores.append(args))

    class OrderedRecovery(HungRecovery):
        def copy_device_to_host(self, address, size):
            assert restores == [(signal.SIGINT, signal.SIG_DFL)]  # Restored before anything is read.
            return super().copy_device_to_host(address, size)

    def write_report(lines, report):
        assert restores == [(signal.SIGINT, signal.SIG_DFL)]
        original_write(lines, report)

    def exit_like_terminated():
        if (tmp_path / "pypto_sanitizer_report.txt").exists():  # Let an assertion failure above surface as is.
            written["report"] = (tmp_path / "pypto_sanitizer_report.txt").read_text()
            written["raw"] = list(tmp_path.glob("sanitizer_report.*.bin"))

    original_build = sanitizer_runtime.build_report_file

    def build_report_file(chunks, path, **kwargs):
        assert restores == [(signal.SIGINT, signal.SIG_DFL)]  # Nothing changes the disposition again.
        original_build(chunks, path, **kwargs)

    original_write = sanitizer_runtime._write_report
    monkeypatch.setattr(sanitizer_runtime, "_write_report", write_report)
    monkeypatch.setattr(sanitizer_runtime, "build_report_file", build_report_file)
    monkeypatch.setattr(sanitizer_runtime, "_exit_like_terminated", exit_like_terminated)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, [_chunk(_lock(66), _lock(67))], OrderedRecovery(interrupt_at=1))
    assert "----- end interrupted launch" in written["report"] and len(written["raw"]) == 1


def test_interrupt_confirms_the_log_on_the_spot_and_reads_it_once(tmp_path, monkeypatch):
    queries = []
    transport = HungRecovery(interrupt_at=1)
    text, _ = _interrupted(tmp_path, monkeypatch, [_chunk(_lock(66), _lock(67))], transport,
                           query=lambda: queries.append(1) or True)
    assert len(queries) == 1  # No window ended before the interrupt: the handler itself confirms the log.
    assert transport.reads == 2  # One region header and one payload; nothing is read while waiting.
    assert "MUTEX_DOUBLE_LOCK" in _section(text)


def test_interrupt_lists_each_stopped_wait_once(tmp_path, monkeypatch):
    # Controls that must stay out of the report: a paired event, and a set that is only judged once the kernel ends.
    records = [_set(58, event_id=9), _wait(59, event_id=9), _set(60, event_id=4), _wait(64), _lock(66), _lock(67)]
    records += [_phased_read(70)]
    text, _ = _interrupted(tmp_path, monkeypatch, [_chunk(*records)], HungRecovery(interrupt_at=1))
    section = _section(text)
    assert "WAIT at test.py:64: sync_dst" in section and "LOCK at test.py:67: mutex_lock" in section
    assert "WAIT at test.py:70: store/move read" in section
    assert section.count("WAIT at test.py:") == 2 and section.count("LOCK at test.py:") == 1
    assert "event_id=9" not in section and "event_id=4" not in section  # A paired event; a set judged only at the end.
    assert "------ SUMMARY: 3 wait(s) never completed ------" in section


def test_interrupt_uses_stop_information_from_the_detection():
    findings = [Finding("NEW_WAIT", "pending", "test.py:11", stop_kind="WAIT"), Finding("OTHER", "unrelated")]
    assert sanitizer_runtime._stopped_section(findings) == (
        "------ Execution stopped ------\n"
        "WAIT at test.py:11: pending\n"
        "------ SUMMARY: 1 wait(s) never completed ------\n"
    )


def test_interrupt_with_nothing_to_report_says_so(tmp_path, monkeypatch):
    text, _ = _interrupted(tmp_path, monkeypatch, [_chunk(_tile(0))], HungRecovery(interrupt_at=1))
    section = _section(text)
    assert "Trace     : RECOVERED_PREFIX" in section
    assert "no issues confirmed in the analyzed records" in section and "Execution stopped" not in section


@pytest.mark.parametrize("reason", ["not initialized", "event lost"])
def test_interrupt_without_a_confirmed_log_reports_no_evidence(tmp_path, monkeypatch, reason):
    def query():
        if reason == "event lost":
            raise RuntimeError(reason)
        return False

    transport = HungRecovery(interrupt_at=1)
    text, _ = _interrupted(tmp_path, monkeypatch, [_chunk(_lock(66), _lock(67))], transport, query)
    section = _section(text)
    assert "Trace     : UNAVAILABLE" in section and "MUTEX_DOUBLE_LOCK" not in section
    assert "Execution stopped" not in section
    assert transport.reads == 0
    expected = ("Log initialization event could not be queried: event lost" if reason == "event lost"
                else sanitizer_runtime._INIT_UNCONFIRMED)
    assert expected in section


def test_interrupt_with_an_initialized_but_empty_log_reports_no_evidence(tmp_path, monkeypatch):
    transport = HungRecovery(interrupt_at=1)
    text, _ = _interrupted(tmp_path, monkeypatch, [_chunk()], transport)
    section = _section(text)
    assert "Trace     : UNAVAILABLE" in section and "no issues" not in section
    assert transport.reads == 1  # Only the header is read; it shows that nothing was committed.


def test_interrupt_with_a_timed_out_read_reports_no_evidence(tmp_path, monkeypatch):
    transport = HungRecovery(interrupt_at=1, read_timeout_at=1)
    text, _ = _interrupted(tmp_path, monkeypatch, [_chunk(_lock(66), _lock(67))], transport)
    section = _section(text)
    assert "Trace     : UNAVAILABLE" in section and "raw trace copy timed out" in section
    assert "MUTEX_DOUBLE_LOCK" not in section


def test_interrupt_keeps_the_regions_read_before_the_timeout(tmp_path, monkeypatch):
    first, second = _chunk(_lock(66), _lock(67)), _chunk(_tile(99))
    log = _buffer([first, second])
    second_payload = log.data_ptr() + ((CAPACITY + REGION_HEADER_WORDS) * 4 + REGION_HEADER_BYTES)
    entered, release = Event(), Event()
    worker = None

    class PausedRecovery(HungRecovery):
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

    exits = []
    monkeypatch.setattr(sanitizer_runtime, "_exit_like_terminated", lambda: exits.append(1))
    monkeypatch.setattr(sanitizer_runtime.signal, "signal", lambda *args: None)
    try:
        with pytest.raises(KeyboardInterrupt):
            sanitizer_runtime.replay_sanitizer(log, CAPACITY, 2, str(tmp_path), "simt", "test.py", 99,
                                               SimpleNamespace(query=lambda: True), PausedRecovery(interrupt_at=1))
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive() and exits == [1]
    section = _section((tmp_path / "pypto_sanitizer_report.txt").read_text())
    assert "MUTEX_DOUBLE_LOCK" in section and "raw trace copy timed out" in section
    assert "TILE_OUT_OF_BOUNDS" not in section  # The region whose read timed out is not analyzed.


def test_interrupt_saves_the_raw_log_for_a_later_scan(tmp_path, monkeypatch):
    text, _ = _interrupted(tmp_path, monkeypatch, [_chunk(_lock(66), _lock(67))], HungRecovery(interrupt_at=1))
    launch_id = _section(text).split("-----", 1)[0].strip()
    binary = next(tmp_path.glob(f"sanitizer_report.{launch_id}.bin"))
    assert "MUTEX_DOUBLE_LOCK" in text
    with pytest.raises(SanitizerReportError, match="incomplete") as offline:
        scan_report_file(str(binary), "test.py")
    assert [finding.kind for finding in offline.value.sanitizer_findings] == ["MUTEX_DOUBLE_LOCK"]


def test_nothing_is_read_or_analyzed_while_the_launch_only_waits(tmp_path, monkeypatch):
    replays = []
    real_replay = sanitizer_runtime.replay_committed_regions
    monkeypatch.setattr(sanitizer_runtime, "replay_committed_regions",
                        lambda *args, **kwargs: replays.append(1) or real_replay(*args, **kwargs))
    transport = HungRecovery((107019, 507046, 107019, 0))
    _run(tmp_path, [_chunk(_tile(0))], transport)
    assert len(replays) == 1  # Only the analysis of the completed launch.
    assert sanitizer_runtime._WAIT_WINDOW_MS == 5_000
    assert transport.calls == [("wait", 5_000)] * 4
    assert transport.reads == 0  # The complete launch is read through the regular path instead.
    report = (tmp_path / "pypto_sanitizer_report.txt").read_text()
    assert f"Host TID  : {get_native_id()}" in report.splitlines()
    assert "Execution : COMPLETED" in report


def test_findings_after_several_pending_windows_are_reported_by_the_completed_launch(tmp_path):
    with pytest.raises(sanitizer_runtime.SanitizerReplayError) as error:
        _run(tmp_path, [_chunk(_tile(99))], HungRecovery((107019, 107019, 0)))
    assert [finding.kind for finding in error.value.findings] == ["TILE_OUT_OF_BOUNDS"]
    assert "Execution : COMPLETED" in (tmp_path / "pypto_sanitizer_report.txt").read_text()


def test_pending_timeout_is_logged_once_after_sixty_seconds(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(sanitizer_runtime.time, "monotonic", lambda: clock.__setitem__(0, clock[0] + 2.5) or clock[0])
    started, logged_at = clock[0], []
    monkeypatch.setattr(sanitizer_runtime, "_log_pending_timeout", lambda *args: logged_at.append(clock[0]))
    _run(tmp_path, [_chunk(_tile(0))], HungRecovery((107019,) * 30 + (0,)))
    assert sanitizer_runtime._PENDING_TIMEOUT_LOG_MS == 60_000
    assert len(logged_at) == 1
    # Logged in the first window that crosses the threshold, measured from the start of the wait.
    assert sanitizer_runtime._PENDING_TIMEOUT_LOG_MS / 1000 <= logged_at[0] - started < (
        sanitizer_runtime._PENDING_TIMEOUT_LOG_MS / 1000 + sanitizer_runtime._WAIT_WINDOW_MS / 1000)


def test_damaged_trace_message_names_the_report_file(tmp_path):
    chunk = bytearray(_chunk(_tile(0)))
    struct.pack_into("<I", chunk, ir.SANITIZER_HEADER_COMMITTED_WORDS * 4, CAPACITY + 1)
    report = str(tmp_path / "pypto_sanitizer_report.txt")
    with pytest.raises(sanitizer_runtime.SanitizerReportError, match=f"See {re.escape(report)}$"):
        _run(tmp_path, [bytes(chunk)], HungRecovery((0,)))


def test_overflow_warning_names_the_report_file(tmp_path):
    report = str(tmp_path / "pypto_sanitizer_report.txt")
    with pytest.warns(RuntimeWarning, match=f"See {re.escape(report)}$"):
        _run(tmp_path, [_chunk(dropped=1)], HungRecovery((0,)))


def test_failed_launch_message_names_the_report_file(tmp_path):
    report = str(tmp_path / "pypto_sanitizer_report.txt")
    with pytest.raises(sanitizer_runtime.RuntimeFailure, match=f"See {re.escape(report)}$"):
        _run(tmp_path, [_chunk(_tile(99))], HungRecovery((507034,)))


def test_nothing_follows_a_written_final_report(tmp_path, monkeypatch):
    exits = []
    monkeypatch.setattr(sanitizer_runtime, "_exit_like_terminated", lambda: exits.append(1))
    real_report_trace = sanitizer_runtime._report_trace

    def report_then_interrupt(*args, **kwargs):
        real_report_trace(*args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(sanitizer_runtime, "_report_trace", report_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, [_chunk(_tile(99))], HungRecovery((107019, 507034)))
    text = (tmp_path / "pypto_sanitizer_report.txt").read_text()
    assert exits == [] and "----- interrupted kernel" not in text
    assert "Execution : FAILED (ACL status 507034)" in text


def test_interrupt_during_recovery_reports_the_known_device_result(tmp_path, monkeypatch):
    real_inspect, calls = sanitizer_runtime._inspect_partial, []

    def interrupted_inspect(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:  # The user interrupts while the failed launch is being inspected.
            raise KeyboardInterrupt
        return real_inspect(*args, **kwargs)

    monkeypatch.setattr(sanitizer_runtime, "_inspect_partial", interrupted_inspect)
    text, _ = _interrupted(tmp_path, monkeypatch, [_chunk(_lock(66), _lock(67))], HungRecovery((507046, 507034)))
    assert "last ACL result FAILED (status 507034)" in _section(text)
    assert "MUTEX_DOUBLE_LOCK" in _section(text)


def test_unexpected_report_error_still_ends_the_process(tmp_path, monkeypatch):
    exits = []
    monkeypatch.setattr(sanitizer_runtime, "_exit_like_terminated", lambda: exits.append(1))
    monkeypatch.setattr(sanitizer_runtime.signal, "signal", lambda *args: None)

    def broken_write(lines, report):
        raise ValueError("report path cannot be encoded")

    monkeypatch.setattr(sanitizer_runtime, "_write_report", broken_write)
    with pytest.raises(ValueError, match="cannot be encoded"):  # The stubbed exit returns; the error goes on.
        _run(tmp_path, [_chunk(_lock(66))], HungRecovery(interrupt_at=1))
    assert exits == [1]


def test_terminal_notice_names_the_exit_code(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(sanitizer_runtime.signal, "signal", lambda *args: None)
    _interrupted(tmp_path, monkeypatch, [_chunk(_lock(66))], HungRecovery(interrupt_at=1))
    assert "the process now exits with code 130" in caplog.text


def test_unwritable_report_still_ends_the_process_and_names_the_findings(tmp_path, monkeypatch, caplog):
    exits = []
    monkeypatch.setattr(sanitizer_runtime, "_exit_like_terminated", lambda: exits.append(1))
    monkeypatch.setattr(sanitizer_runtime.signal, "signal", lambda *args: None)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path / "missing", [_chunk(_lock(66), _lock(67))], HungRecovery(interrupt_at=1))
    assert exits == [1]
    assert "could not write sanitizer report" in caplog.text
    assert "unreported findings: MUTEX_DOUBLE_LOCK at test.py:67" in caplog.text


def test_failure_before_any_wait_result_propagates_unchanged(tmp_path):
    class Broken(HungRecovery):
        def wait_for_stream(self, handle, *, deadline_ms):
            raise RuntimeError("stream handle closed")

    with pytest.raises(RuntimeError, match="stream handle closed") as error:
        _run(tmp_path, [_chunk(_tile(0))], Broken())
    assert type(error.value) is RuntimeError  # Neither wrapped nor replaced by another error.


def test_failed_wait_reports_why_the_log_could_not_be_confirmed(tmp_path):
    def query():
        raise RuntimeError("event lost")

    with pytest.raises(sanitizer_runtime.RuntimeFailure, match="507015.*UNAVAILABLE"):
        _run(tmp_path, [_chunk(_tile(99))], HungRecovery((507015,)), query)
    report = (tmp_path / "pypto_sanitizer_report.txt").read_text()
    assert "Log initialization event could not be queried: event lost" in report


def test_failed_wait_reports_the_region_that_could_not_be_read(tmp_path):
    log = _buffer([_chunk(_lock(66), _lock(67)), _chunk(_tile(99))])
    unreadable = log.data_ptr() + (CAPACITY + REGION_HEADER_WORDS) * 4

    class OneUnreadableRegion(HungRecovery):
        def copy_device_to_host(self, address, size):
            if address == unreadable:
                raise RuntimeError("device unavailable")
            return super().copy_device_to_host(address, size)

    with pytest.raises(sanitizer_runtime.RuntimeFailure, match="507015.*RECOVERED_PREFIX") as error:
        sanitizer_runtime.replay_sanitizer(log, CAPACITY, 2, str(tmp_path), "simt", "test.py", 99,
                                           SimpleNamespace(query=lambda: True), OneUnreadableRegion((507015,)))
    assert [finding.kind for finding in error.value.sanitizer_findings] == ["MUTEX_DOUBLE_LOCK"]
    report = (tmp_path / "pypto_sanitizer_report.txt").read_text()
    assert "region 1: UNAVAILABLE" in report and "device unavailable" in report
    assert "TILE_OUT_OF_BOUNDS" not in report


def test_process_exit_flushes_output_first(monkeypatch):
    order = []
    monkeypatch.setattr(sanitizer_runtime.logging, "shutdown", lambda: order.append("shutdown"))
    monkeypatch.setattr(sanitizer_runtime.sys, "stdout", SimpleNamespace(flush=lambda: order.append("stdout")))
    monkeypatch.setattr(sanitizer_runtime.sys, "stderr", SimpleNamespace(flush=lambda: order.append("stderr")))
    monkeypatch.setattr(sanitizer_runtime.os, "_exit", lambda code: order.append(("exit", code)))
    sanitizer_runtime._exit_like_terminated()
    assert order == ["stdout", "stderr", "shutdown", ("exit", sanitizer_runtime._INTERRUPT_EXIT_CODE)]
