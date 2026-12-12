# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Read the launch stream's sanitizer evidence and report complete or partial results."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import logging
import os
import signal
import sys
import threading
import time
import uuid
import warnings

from pypto_pro._errors import RuntimeFailure

from .sanitizer_recovery import AclRecovery, WaitResult
from .sanitizer_replay import (
    REGION_HEADER_WORDS,
    RegionHeader,
    SanitizerReplayError,
    SanitizerReportError,
    build_report_file,
    replay_committed_regions,
)

_WAIT_WINDOW_MS = 5_000
_PENDING_TIMEOUT_LOG_MS = 60_000
_RESCUE_COPY_TIMEOUT_MS = 3_000
_INTERRUPT_EXIT_CODE = 130
# A finding of one of these kinds marks by itself where a kernel that never returned has stopped.
_STOPPED_KINDS = {"MUTEX_DOUBLE_LOCK": "LOCK", "SYNC_UNPAIRED_DST": "WAIT", "PHASE_DEADLOCK": "WAIT"}
_INIT_UNCONFIRMED = "Log initialization could not be confirmed on the launch stream."
_REPORT_LOCK = threading.Lock()
_LOG = logging.getLogger(__name__)


@dataclass
class _Launch:
    launch_id: str
    wait: WaitResult | None = None
    final_written: bool = False


def _read_regions(chunks, errors, capacity, read_words, *, stop=None, publish_lock=None) -> None:
    """Fetch every region's committed prefix; a bounded read keeps only the regions finished before it stopped."""
    stride = capacity + REGION_HEADER_WORDS
    guard = publish_lock if publish_lock is not None else nullcontext()
    for index in range(len(chunks)):
        if stop is not None and stop.is_set():
            return
        chunk, error = b"", None
        try:
            base = index * stride
            chunk = read_words(base, REGION_HEADER_WORDS)
            words = RegionHeader.read(chunk, capacity).committed_words
            if words:
                if stop is not None and stop.is_set():
                    return
                chunk += read_words(base + REGION_HEADER_WORDS, words)
        except (OSError, RuntimeError, ValueError) as exc:
            chunk, error = b"", str(exc)
        with guard:
            if stop is not None and stop.is_set():
                return
            if error is None:
                chunks[index] = chunk
            else:
                errors[index] = error


def _read_device_log(log_buffer, capacity, region_count, recovery: AclRecovery, stream):
    """Copy the committed log through the raw transport within a bounded time."""
    chunks, errors = [b""] * region_count, {}
    base, stop, publish_lock = log_buffer.data_ptr(), threading.Event(), threading.Lock()
    details = []

    def transfer():
        _read_regions(chunks, errors, capacity,
                      lambda offset, words: recovery.copy_device_to_host(base + offset * 4, words * 4),
                      stop=stop, publish_lock=publish_lock)

    try:
        recovery.run_bounded(transfer, _RESCUE_COPY_TIMEOUT_MS, keepalive=(log_buffer, stream))
    except TimeoutError as exc:
        details.append(f"raw trace copy timed out: {exc}")
    except (OSError, RuntimeError, ValueError) as exc:
        details.append(f"raw trace copy unavailable: {exc}")
    finally:
        with publish_lock:
            stop.set()
    return chunks, errors, details


def _collect_completed(log_buffer, capacity, region_count):
    import torch

    flat = log_buffer.view(torch.int32)
    chunks, errors = [b""] * region_count, {}
    _read_regions(chunks, errors, capacity,
                  lambda offset, count: flat[offset:offset + count].cpu().numpy().tobytes())
    return chunks, errors


def _log_initialized(initialized) -> tuple[bool, str]:
    """Confirm on the spot that the device log is initialized before reading it."""
    try:
        return bool(initialized.query()), ""
    except (OSError, RuntimeError, ValueError) as exc:
        return False, f"Log initialization event could not be queried: {exc}"


def _format_findings(findings) -> str:
    lines = [f"PyPTO Sanitizer: {len(findings)} issue(s) detected\n"]
    for index, finding in enumerate(findings, 1):
        prefix = f"[{index}/{len(findings)}] "
        for line_index, line in enumerate(str(finding).splitlines()):
            indent = prefix if line_index == 0 else " " * len(prefix)
            lines.append(f"{indent}{line}\n")
    return "".join(lines)


def _trace_status(completed: bool, regions) -> str:
    if completed:
        if all(region.status == "VALID" for region in regions):
            return "COMPLETE"
        return "UNAVAILABLE" if all(region.status == "UNAVAILABLE" for region in regions) else "PARTIAL"
    return "RECOVERED_PREFIX" if any(region.valid_records for region in regions) else "UNAVAILABLE"


def _execution_summary(wait: WaitResult) -> str:
    status = f" (ACL status {wait.status})" if wait.status is not None else ""
    return f"{wait.kind}{status} after {wait.elapsed_ms} ms"


def _report_path(build_dir):
    return os.path.join(build_dir, "pypto_sanitizer_report.txt")


def _region_lines(regions, errors) -> list[str]:
    lines = []
    for region in regions:
        if region.status != "VALID" or region.region in errors:
            reason = errors.get(region.region, region.reason)
            suffix = f"; {reason}" if reason else ""
            lines.append(f"  region {region.region}: {region.status}, validated={region.valid_records}, "
                         f"attempted={region.attempted_records}, dropped={region.dropped_records}{suffix}\n")
    return lines


def _inspect_partial(log_buffer, capacity, region_count, stream, initialized, recovery, source_file):
    """Confirm, read once and analyze the committed log of a launch that has not completed."""
    confirmed, reason = _log_initialized(initialized)
    if confirmed:
        chunks, errors, details = _read_device_log(log_buffer, capacity, region_count, recovery, stream)
    else:
        chunks, errors, details = [b""] * region_count, {}, [reason or _INIT_UNCONFIRMED]
    findings, regions = replay_committed_regions(chunks, source_file, execution_complete=False)
    return chunks, errors, details, findings, regions


def _stopped_section(findings) -> str:
    """List where the interrupted kernel stopped, in the manner of a lock-up report."""
    stopped = [finding for finding in findings if finding.kind in _STOPPED_KINDS]
    if not stopped:
        return ""
    lines = ["------ Execution stopped ------\n"]
    for finding in stopped:
        lines.append(f"{_STOPPED_KINDS[finding.kind]} at {finding.location}: {finding.message.splitlines()[0]}\n")
    lines.append(f"------ SUMMARY: {len(stopped)} wait(s) never completed ------\n")
    return "".join(lines)


def _write_report(lines, report) -> None:
    with _REPORT_LOCK, open(report, "a", encoding="utf-8") as output:
        output.write("".join(lines))
        output.flush()


def _report_trace(chunks, errors, details, wait, findings, regions, build_dir, kernel_name, launch: _Launch):
    complete = wait.kind == "COMPLETED"
    trace = _trace_status(complete, regions)
    finding_state = {
        "COMPLETE": "COMPLETE", "RECOVERED_PREFIX": "LOWER_BOUND",
        "PARTIAL": "LOWER_BOUND", "UNAVAILABLE": "UNAVAILABLE",
    }[trace]
    execution = _execution_summary(wait)
    occurrences = "EXACT" if trace == "COMPLETE" else finding_state
    lines = [f"===== kernel '{kernel_name}' launch {launch.launch_id} ({build_dir}) =====\n",
             f"Execution : {execution}\nFindings  : {finding_state}\n"
             f"Occurrences: {occurrences}\nTrace     : {trace}\n"
             "Coverage  : NOT_ASSESSED (instrumentation coverage metadata unavailable)\n"]
    lines += _region_lines(regions, errors)
    for detail in details:
        lines.append(f"  {detail}\n")
    if findings:
        lines.append(_format_findings(findings))
    elif trace == "COMPLETE":
        lines.append("PyPTO Sanitizer: no issues detected in the recorded operations\n")
    else:
        lines.append("Sanitizer evidence is incomplete; no complete finding assessment is available.\n")
    lines.append("\n")
    build_report_file(chunks, os.path.join(build_dir, f"sanitizer_report.{launch.launch_id}.bin"),
                      execution_complete=complete)
    report = _report_path(build_dir)
    _write_report(lines, report)
    launch.final_written = True
    return report


def _log_pending_timeout(recovery, kernel_name, log_buffer, stream):
    try:
        timeout = recovery.run_bounded(recovery.op_execute_timeout_ms, _RESCUE_COPY_TIMEOUT_MS,
                                       keepalive=(log_buffer, stream))
    except (OSError, RuntimeError, ValueError):
        timeout = None
    if timeout is None:
        setting = "unavailable"
    elif timeout == 0xFFFFFFFF:
        setting = "disabled"
    else:
        setting = f"{timeout} ms"
    _LOG.warning("Sanitizer kernel '%s' is still pending. Device op execution timeout: %s.", kernel_name, setting)


def _wait_for_launch(log_buffer, stream, recovery, kernel_name, launch: _Launch) -> WaitResult:
    started = time.monotonic()
    timeout_logged = False
    while True:
        wait = recovery.wait_for_stream(stream, deadline_ms=_WAIT_WINDOW_MS)
        if wait.kind != "TIMEOUT":
            break
        if not timeout_logged and (time.monotonic() - started) * 1000 >= _PENDING_TIMEOUT_LOG_MS:
            _log_pending_timeout(recovery, kernel_name, log_buffer, stream)
            timeout_logged = True
    launch.wait = WaitResult(wait.kind, wait.status, int((time.monotonic() - started) * 1000))
    return launch.wait


def _exit_like_terminated() -> None:
    """End the process without interpreter cleanup, which would wait for the kernel still on the device."""
    for output in (sys.stdout, sys.stderr):
        try:
            output.flush()
        except (OSError, ValueError):
            pass
    logging.shutdown()
    os._exit(_INTERRUPT_EXIT_CODE)


def _report_interrupted(log_buffer, capacity, region_count, build_dir, kernel_name, source_file,
                        stream, initialized, recovery, launch: _Launch) -> None:
    """Report what the host confirmed from a launch the user interrupted, then end the process."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # From here on a second Ctrl+C ends the process at once.
    chunks, errors, details, findings, regions = _inspect_partial(
        log_buffer, capacity, region_count, stream, initialized, recovery, source_file)
    execution = "INTERRUPTED by user"
    if launch.wait is not None:
        execution += f"; last ACL result {launch.wait.kind} (status {launch.wait.status})"
    lines = [f"----- interrupted kernel '{kernel_name}' launch {launch.launch_id} -----\n",
             f"Execution : {execution}\n"]
    if _trace_status(False, regions) == "RECOVERED_PREFIX":
        lines.append("Trace     : RECOVERED_PREFIX\n")
        if findings:
            lines.append("Findings  : LOWER_BOUND\nOccurrences: LOWER_BOUND\n")
            lines.append(_format_findings(findings))
        else:
            lines.append("PyPTO Sanitizer: no issues confirmed in the analyzed records\n")
        lines.append(_stopped_section(findings))
    else:
        lines.append("Trace     : UNAVAILABLE\n")
        lines.append("Sanitizer evidence is incomplete; no complete finding assessment is available.\n")
    lines += _region_lines(regions, errors)
    for detail in details:
        lines.append(f"  {detail}\n")
    lines.append(f"----- end interrupted launch {launch.launch_id} -----\n\n")
    report = _report_path(build_dir)
    try:
        try:
            build_report_file(chunks, os.path.join(build_dir, f"sanitizer_report.{launch.launch_id}.bin"),
                              execution_complete=False)
            _write_report(lines, report)
            _LOG.warning("Sanitizer kernel '%s' was interrupted; the process now exits with code %d. See %s",
                         kernel_name, _INTERRUPT_EXIT_CODE, report)
        except OSError as exc:
            unreported = ", ".join(f"{finding.kind} at {finding.location}" for finding in findings) or "none"
            _LOG.warning("Sanitizer kernel '%s': could not write sanitizer report %s: %s; "
                         "the process now exits with code %d; unreported findings: %s",
                         kernel_name, report, exc, _INTERRUPT_EXIT_CODE, unreported)
    finally:
        # A second Ctrl+C may have ended the process; otherwise it ends here whatever happened to the report.
        _exit_like_terminated()


def replay_sanitizer(log_buffer, capacity, region_count, build_dir, kernel_name, source_file,
                     stream, initialized, recovery: AclRecovery) -> None:
    """Wait for one launch, then run the detectors over its trace; a user interrupt is reported first."""
    launch = _Launch(uuid.uuid4().hex)
    try:
        wait = _wait_for_launch(log_buffer, stream, recovery, kernel_name, launch)
        if wait.kind == "COMPLETED":
            chunks, errors = _collect_completed(log_buffer, capacity, region_count)
            details = []
            findings, regions = replay_committed_regions(chunks, source_file, execution_complete=True)
        else:
            chunks, errors, details, findings, regions = _inspect_partial(
                log_buffer, capacity, region_count, stream, initialized, recovery, source_file)
        report = _report_trace(chunks, errors, details, wait, findings, regions, build_dir, kernel_name, launch)
    except KeyboardInterrupt:
        if not launch.final_written:
            _report_interrupted(log_buffer, capacity, region_count, build_dir, kernel_name, source_file,
                                stream, initialized, recovery, launch)
        raise
    except Exception as exc:
        if launch.wait is None or launch.wait.kind == "COMPLETED":
            raise
        raise RuntimeFailure(
            f"Sanitizer kernel '{kernel_name}' execution {_execution_summary(launch.wait)}; recovery failed: {exc}"
        ) from exc
    trace = _trace_status(wait.kind == "COMPLETED", regions)
    if wait.kind != "COMPLETED":
        error = RuntimeFailure(
            f"Sanitizer kernel '{kernel_name}' execution {_execution_summary(wait)}; "
            f"trace={trace}, {len(findings)} verified finding(s). See {report}"
        )
        error.sanitizer_findings = findings
        raise error
    if findings:
        raise SanitizerReplayError(findings)
    if any(region.status in ("UNAVAILABLE", "INVALID_TAIL") for region in regions):
        error = SanitizerReportError(f"Sanitizer trace {trace}. See {report}")
        error.sanitizer_findings = findings
        raise error
    if trace != "COMPLETE":
        warnings.warn(f"Sanitizer log overflow; full coverage is not guaranteed. See {report}", RuntimeWarning,
                      stacklevel=2)
