#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0
# (the "License"). Please refer to the License for details. You may not use this
# file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON AN "AS
# IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A
# PARTICULAR PURPOSE. See LICENSE in the root of the software repository for the
# full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Collect and compare AICore failure evidence."""

from collections import defaultdict
from dataclasses import dataclass
import datetime
from functools import cache
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Optional

_DEVICE_RE = re.compile(r"^Reproduction device: (.+)$", re.MULTILINE)
_SOC = re.compile(r"get short_soc_version:\s*(\w+)")
_CODE_RE = re.compile(r"error code\s*=\s*([^\r\n]*?),\s*dump info:|errcode:\s*\(([^)\r\n]*)\)")
_RUNTIME_ERROR_RE = re.compile(
    r"\b(?:ErrCode\s*=\s*|error code is\s+|PeekLastErr:[^\r\n]*?\berr=)(50701[456]|50703[456])\b"
    r"|\b(RT_ERROR_TSFW_(?:AICORE|AIVECTOR)_(?:EXCEPTION|TIMEOUT|TRAP_EXCEPTION))\b", re.I)
_PROFILES = {"Ascend950": "a5.json"}
_RUNTIME_ERRORS = {
    "507014": ("RT_ERROR_TSFW_AICORE_TIMEOUT", "AI Core 执行超时"),
    "507015": ("RT_ERROR_TSFW_AICORE_EXCEPTION", "AI Core 执行异常"),
    "507016": ("RT_ERROR_TSFW_AICORE_TRAP_EXCEPTION", "AI Core trap 异常"),
    "507034": ("RT_ERROR_TSFW_AIVECTOR_TIMEOUT", "Vector Core 执行超时"),
    "507035": ("RT_ERROR_TSFW_AIVECTOR_EXCEPTION", "Vector Core 执行异常"),
    "507036": ("RT_ERROR_TSFW_AIVECTOR_TRAP_EXCEPTION", "Vector Core trap 异常"),
}
_RUNTIME_CODES = {name: code for code, (name, _) in _RUNTIME_ERRORS.items()}
_TIMEOUT_CODES = {code for code, (name, _) in _RUNTIME_ERRORS.items() if name.endswith("_TIMEOUT")}
_BIT_LIST = re.compile(r"[0-9]+(?:\s*,\s*[0-9]+)*")


def _load_msaicerr_errors(tool_path):
    """Import AIC_ERROR_INFO_DICT_DAVID from the CANN-installed msaicerr tool."""
    if not os.path.isdir(tool_path):
        logging.warning("msaicerr not found under ASCEND_HOME_PATH; error names/descriptions will be omitted")
        return None
    sys.path.insert(0, tool_path)
    try:
        from ms_interface.constant import Constant
        return {str(bit): {"name": entry["name"], "desc": entry["desc"]}
                for bit, entry in Constant.AIC_ERROR_INFO_DICT_DAVID.items()}
    except Exception as exc:
        logging.warning(f"msaicerr error dictionary unavailable ({exc}); error names/descriptions will be omitted")
        return None
    finally:
        sys.path.remove(tool_path)


def _profile(device):
    """Load CANN error descriptions and PyPTO's architecture-specific advice."""
    filename = next((name for prefix, name in _PROFILES.items() if device.startswith(prefix)), None)
    if filename is None:
        return None
    tool_path = os.path.abspath(os.path.join(os.environ.get("ASCEND_HOME_PATH", ""), "tools", "msaicerr"))
    return _load_profile(filename, tool_path)


@cache
def _load_profile(filename, tool_path):
    config = json.loads(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
    msaicerr_errors = _load_msaicerr_errors(tool_path) or {}
    errors = {}
    for bit, entry in msaicerr_errors.items():
        explanation = config.get("explanations", {}).get(bit)
        errors[bit] = {"name": entry["name"], "desc": entry["desc"],
                       **({"explanation": explanation} if explanation else {})}
    return {"errors": errors, "checks": config.get("checks", [])}


def _error_codes(output):
    """Keep malformed fields and the standalone zero marker separate from error bits."""
    raw = list(dict.fromkeys((m.group(1) if m.group(1) is not None else m.group(2)).strip()
                            for m in _CODE_RE.finditer(output)))
    codes = []
    for field in raw:
        if field != "0" and _BIT_LIST.fullmatch(field):
            codes.extend(int(part) for part in field.split(","))
    return raw, list(dict.fromkeys(codes))


@dataclass(frozen=True)
class ErrorEvidence:
    soc: Optional[str]
    mapping: Optional[dict]
    raw: list
    codes: list
    runtime_codes: list

    @property
    def malformed(self):
        return any(not _BIT_LIST.fullmatch(field) for field in self.raw)


def _runtime_error_codes(text):
    return list(dict.fromkeys(code or _RUNTIME_CODES[name.upper()]
                              for code, name in _RUNTIME_ERROR_RE.findall(text)))


def error_evidence(output, device_name=None):
    if device_name is None:
        socs = set(_SOC.findall(output))
        soc = next(iter(socs)) if len(socs) == 1 else None
    else:
        soc = device_name if device_name != "unknown" else None
    runtime_device = _DEVICE_RE.search(output)
    profile_device = device_name or soc or (runtime_device.group(1).strip() if runtime_device else "")
    raw, codes = _error_codes(output)
    return ErrorEvidence(soc, _profile(profile_device), raw, codes, _runtime_error_codes(output))


def is_device_execution_timeout(evidence):
    return len(evidence.runtime_codes) == 1 and evidence.runtime_codes[0] in _TIMEOUT_CODES


def _compare_code_sets(first, second):
    if not (first or second):
        return "absent"
    if not (first and second):
        return "missing"
    return "match" if set(first) == set(second) else "mismatch"


def compare_error_evidence(original, replay):
    """Compare device error bits and Runtime return codes independently."""
    if original is None:
        return "missing", "missing"
    bits = ("malformed" if original.malformed or replay.malformed
            else _compare_code_sets(original.codes, replay.codes))
    runtime = ("ambiguous" if len(original.runtime_codes) > 1 or len(replay.runtime_codes) > 1
               else _compare_code_sets(original.runtime_codes, replay.runtime_codes))
    return bits, runtime


def reproduction_outcome(replay, original, *, passed):
    """Confirm a reproduced device failure only from comparable, matching evidence."""
    if not (replay.raw or replay.runtime_codes):
        return "not_reproduced" if passed else "execution_failed"
    bits, runtime = compare_error_evidence(original, replay)
    if "mismatch" in (bits, runtime):
        return "code_mismatch"
    if runtime == "match" and (bits == "match" or (bits == "absent" and is_device_execution_timeout(replay))):
        return "reproduced"
    return "reproduced_unverified"


_HEADER = re.compile(r"\((\d+),[^)]*\):(\d{4}-\d\d-\d\d-\d\d:\d\d:\d\d\.\d{3}\.\d{3})")
_THREAD = re.compile(r"\[tid:(\d+)\]|\]\s*(\d+)\s+\w+:")
_DUMP = re.compile(r"dump exception to file.*?(\S*/extra-info/data-dump/\d+/[\w.\-]+)")
_ERROR = re.compile(r"device\(chipId:(\d+),.*?serial number is (\d+).*?error code\s*=")
_TASK = re.compile(r"AI Core kernel execution failed,\s*device_id=(\d+).*?fault kernel_name=(\S+?),")
_SYMBOL = re.compile(r"Error symbol information\..*?symbol=(\S+?)\+(\w+)")
_SYNC_ERROR = re.compile(r"\brt(?:Device|Stream)SynchronizeWithTimeout:ErrCode=507(?:01|03)[45]\b")
_PC = re.compile(r"core id is (\d+).*?pc start:\s*(0x[0-9a-fA-F]+),\s*current:\s*(0x[0-9a-fA-F]+)")


def _matches_kernel(symbol, kernel):
    return symbol == kernel or symbol.startswith(f"_Z{len(kernel)}{kernel}")


def _dump_task_index(events, anchor_time, device, kernel):
    for index in range(len(events) - 1, -1, -1):
        timestamp, event_device, symbol = events[index][:3]
        if timestamp <= anchor_time and event_device == device and _matches_kernel(symbol, kernel):
            return index
    return None


@dataclass(frozen=True)
class _OriginalLogs:
    anchors: list[dict]
    errors: list[dict]
    symbols: list[dict]
    runtime: list[dict]
    tasks: dict
    socs: dict


def _parse_timestamp(value):
    whole, micros = value.rsplit(".", 1)
    return datetime.datetime.strptime(whole + micros, "%Y-%m-%d-%H:%M:%S.%f")


def parse_original_logs(logs):
    """Collect raw original event records once for both device ordering and report evidence."""
    if isinstance(logs, _OriginalLogs):
        return logs
    anchors, errors, symbols, runtime = [], [], [], []
    tasks, socs = defaultdict(set), defaultdict(set)
    for path, text in logs:
        for number, line in enumerate(text.splitlines(), 1):
            header = _HEADER.search(line)
            if header is None:
                continue
            pid, timestamp = header.groups()
            soc = _SOC.search(line)
            if soc:
                socs[pid].add(soc.group(1))
            thread = _THREAD.search(line)
            tid = (thread.group(1) or thread.group(2)) if thread else None
            task = _TASK.search(line)
            if task:
                tasks[(pid, tid)].add((timestamp, *task.groups()))
            source = f"{path}:{number}"
            anchor = _DUMP.search(line)
            if anchor:
                anchors.append({"pid": pid, "tid": tid, "time": timestamp, "source": source, "dump": anchor[1]})
            if tid is None:
                continue
            if "dump info:" in line and (error := _ERROR.search(line)):
                errors.append({"pid": pid, "tid": tid, "time": timestamp, "source": source, "text": line,
                               "chip": error[1], "serial": error[2]})
            symbol = _SYMBOL.search(line)
            if symbol:
                try:
                    symbols.append({"pid": pid, "tid": tid, "time": timestamp,
                                    "symbol": symbol[1], "offset": int(symbol[2], 16)})
                except ValueError:
                    pass
            if _RUNTIME_ERROR_RE.search(line):
                try:
                    runtime.append({"pid": pid, "tid": tid, "time": _parse_timestamp(timestamp),
                                    "source": source, "text": line})
                except ValueError:
                    pass
    return _OriginalLogs(anchors, errors, symbols, runtime,
                         {key: sorted(events) for key, events in tasks.items()}, socs)


def collect_dump_records(logs, dump_root):
    """Collect dump paths and the first attributable AICore Error time per logical device."""
    parsed = parse_original_logs(logs)
    errors = defaultdict(list)
    for row in parsed.errors:
        errors[(row["pid"], row["tid"])].append(row)

    dump_events = defaultdict(set)
    anchors = []
    for anchor in parsed.anchors:
        key = (anchor["pid"], anchor["tid"])
        path = Path(anchor["dump"])
        if path.name in (".", ".."):
            continue
        anchors.append((key, path, anchor))
        if key[1] is not None and key not in parsed.tasks:
            kernel = path.name.split(".", 1)[0]
            dump_events[key].add((anchor["time"], path.parent.name, kernel))
    tasks = parsed.tasks | {key: sorted(events) for key, events in dump_events.items()}

    first_errors = {}
    task_errors = defaultdict(list)
    for key, events in tasks.items():
        previous = ""
        for timestamp, device, symbol in events:
            first_errors.setdefault(device, None)
            batch = [row for row in errors.get(key, ()) if previous < row["time"] <= timestamp]
            error_time = min(row["time"] for row in batch) if len({row["chip"] for row in batch}) == 1 else None
            if error_time and (first_errors[device] is None or error_time < first_errors[device]):
                first_errors[device] = error_time
            task_errors[key].append((timestamp, device, symbol, error_time))
            previous = timestamp

    records = []
    for key, path, anchor in anchors:
        device = path.parent.name
        kernel = path.name.split(".", 1)[0]
        events = task_errors.get(key, ())
        task_index = _dump_task_index(events, anchor["time"], device, kernel)
        error_time = events[task_index][3] if task_index is not None else None
        records.append({"device": device, "pid": anchor["pid"], "error_ts": error_time,
                        "path": str(Path(dump_root) / device / path.name), "record": anchor["source"]})
    return records, first_errors


def collect_original_failures(logs, dump_files):
    """Use an exact dump name, process, thread and task to isolate original evidence."""
    parsed = parse_original_logs(logs)
    anchors, errors, symbols, rt_lines = parsed.anchors, parsed.errors, parsed.symbols, parsed.runtime
    tasks, socs = parsed.tasks, parsed.socs
    results = {}
    for filename in dump_files:
        path = Path(filename)
        original = {"dump_file": filename, "dump_device": path.parent.name, "device_name": "unknown",
                    "errors": [], "reason": "缺少与该dump对应的原始plog记录。"}
        results[filename] = original
        suffix = f"/extra-info/data-dump/{path.parent.name}/{path.name}"
        matches = [item for item in anchors if item["tid"] is not None and item["dump"].endswith(suffix)]
        identities = {(item["pid"], item["tid"]) for item in matches}
        if not matches:
            continue
        if len(identities) != 1:
            original["reason"] = "原始dump关联的进程/线程不唯一，无法安全选取错误记录。"
            continue
        anchor = min(matches, key=lambda item: item["time"])
        pid, tid = anchor["pid"], anchor["tid"]
        original.update(pid=pid, tid=tid, dump_time=anchor["time"], dump_source=anchor["source"])
        events = tasks.get((pid, tid), ())
        kernel = path.name.split(".", 1)[0]
        task_index = _dump_task_index(events, anchor["time"], path.parent.name, kernel)
        if events and task_index is None:
            original["reason"] = "原始dump与同线程异常的设备或Kernel不一致，无法可靠关联。"
            continue
        task = events[task_index] if task_index is not None else None
        task_time = task[0] if task else anchor["time"]
        if events:
            previous_time = events[task_index - 1][0] if task_index else ""
        else:
            previous_time = max((item["time"] for item in anchors if (item["pid"], item["tid"]) == (pid, tid)
                                 and item["time"] < task_time), default="")

        thread_errors = [item for item in errors if (item["pid"], item["tid"]) == (pid, tid)]
        group = [item for item in thread_errors if previous_time < item["time"] <= task_time]
        if not group:
            original["reason"] = "缺少与该dump任务对应的设备异常记录。"
            continue
        chips = {item["chip"] for item in group}
        if len(chips) != 1:
            original["reason"] = "同一异常窗口包含多个chipId，缺少与dump设备的唯一关联。"
            continue
        chip, = chips
        first_error = min(item["time"] for item in group)
        original.update(errors=group, reason="", error_time=first_error,
                        log_device=task[1] if task else "unknown", chip=chip)
        next_failure = min(
            [item["time"] for item in thread_errors if item["time"] > task_time]
            + [time for time, _, _ in events if time > task_time],
            default=None,
        )

        first_error_dt = _parse_timestamp(first_error)
        dump_time = _parse_timestamp(anchor["time"])
        window_end = dump_time + datetime.timedelta(seconds=60)
        next_failure_dt = _parse_timestamp(next_failure) if next_failure is not None else None
        original["runtime_records"] = [
            item for item in rt_lines if (item["pid"], item["tid"]) == (pid, tid)
            and first_error_dt <= item["time"] <= window_end
            and (next_failure_dt is None or item["time"] < next_failure_dt)
        ]
        if task is not None and not original["runtime_records"]:
            # The synchronization API can report the worker's failure on the calling thread after the dump.
            other_failure = min(
                [item["time"] for item in errors if item["pid"] == pid and item["time"] >= first_error
                 and (item["tid"] != tid or item["time"] > task_time)]
                + [time for (event_pid, event_tid), summaries in tasks.items()
                   if event_pid == pid and event_tid is not None
                   for time, device, symbol in summaries if time >= first_error
                   and (event_tid != tid or device != path.parent.name or not _matches_kernel(symbol, kernel))],
                default=None,
            )
            other_failure_dt = _parse_timestamp(other_failure) if other_failure is not None else None
            original["runtime_records"] = [
                item for item in rt_lines if item["pid"] == pid and item["tid"] != tid
                and dump_time <= item["time"] <= window_end
                and (other_failure_dt is None or item["time"] < other_failure_dt)
                and _SYNC_ERROR.search(item["text"])
            ]
        pc_groups = defaultdict(set)
        for item in group:
            match = _PC.search(item["text"])
            if match:
                core, start, current = match.groups()
                pc_groups[(start, current)].add(int(core))
        original["pc_groups"] = pc_groups
        event_symbols = {
            (item["symbol"], item["offset"]) for item in symbols if (item["pid"], item["tid"]) == (pid, tid)
            and first_error <= item["time"] <= anchor["time"]
            and (next_failure is None or item["time"] < next_failure)
        }
        if len(pc_groups) == 1 and len(event_symbols) == 1:
            original["error_symbol"], original["error_symbol_offset"] = next(iter(event_symbols))
        if len(socs[pid]) == 1:
            original["device_name"] = next(iter(socs[pid]))
    return results


def original_error_evidence(original):
    """Extract comparable evidence only from the isolated original failure."""
    if not original.get("errors"):
        return None
    text = "\n".join(item["text"] for item in original["errors"] + original.get("runtime_records", []))
    return error_evidence(text, original["device_name"])


def replay_plog_errors(logs):
    """Select device failure records from the already scoped replay plog files."""
    return (line for _, text in logs for line in text.splitlines()
            if _TASK.search(line) or _CODE_RE.search(line) or _RUNTIME_ERROR_RE.search(line))


def plog_record_key(line):
    """Ignore timestamp differences and repeated per-core dumps of the same device fault."""
    header = _HEADER.search(line)
    if header is None:
        return line
    start, end = header.span(2)
    record = line[:start] + line[end:]
    pc = _PC.search(record) if _ERROR.search(record) else None
    if pc is None:
        return record
    raw_codes, _ = _error_codes(record)
    details = record.partition("The extend info:")[2]
    return record[:pc.start()], tuple(raw_codes), pc[2], pc[3], details
