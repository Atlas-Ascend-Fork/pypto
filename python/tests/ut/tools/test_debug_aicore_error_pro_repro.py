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
"""Host tests for dump ordering and architecture-specific error-code reports."""

import ctypes
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

_SCRIPTS = Path(__file__).resolve().parents[4] / "tools" / "scripts"


@pytest.fixture
def repro(monkeypatch):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    return importlib.import_module("debug_aicore_error_pro_repro")


def _dump(root, device, filename):
    directory = root / str(device)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_bytes(b"dump fixture")
    return path


def _advice(repro, errors, device="Ascend950PR"):
    replay = repro.error_evidence(errors, device_name=device)
    outcome = repro.reproduction_outcome(replay, None, passed=False)
    return repro.format_error_code_advice(replay, None, outcome)


def test_a5_reads_all_codes_and_deduplicates_runtime_forms(repro):
    errors = "error code = 263, 95, 161, dump info: pc start: 0x1\n" \
             "The extend info: errcode:(263,95,161)\nerrcode:(95)"
    report = _advice(repro, errors)
    assert re.findall(r"设备错误位（errcode）\s*:\s*(\d+)", report) == ["263", "95", "161"]
    assert "msaicerr meaning / guidance" not in report


def test_error_profile_is_reused_for_same_architecture_and_installation(repro, tmp_path, monkeypatch):
    module = importlib.import_module("aicore_error_advice.evidence")
    loads = []

    def load(tool_path):
        loads.append(tool_path)
        return {}

    monkeypatch.setattr(module, "_load_msaicerr_errors", load)
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path / "one"))
    first = repro.error_evidence("", "Ascend950").mapping
    assert repro.error_evidence("", "Ascend950DT").mapping is first
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path / "two"))
    assert repro.error_evidence("", "Ascend950").mapping is not first
    assert loads == [str(tmp_path / name / "tools" / "msaicerr") for name in ("one", "two")]


def test_a5_turns_error_evidence_into_actions_and_targets(repro):
    replay = repro.error_evidence("Reproduction device: Ascend950PR\nerrcode:(195,326,354) ErrCode=507015")
    outcome = repro.reproduction_outcome(replay, replay, passed=False)
    guidance = repro.format_troubleshooting_guidance(replay, outcome)
    assert "路径执行超时" not in guidance
    assert "SIMT/VF" in guidance
    assert "RAS" in guidance


def test_code_mismatch_guidance_uses_replay_codes_then_reruns_script(repro):
    original = repro.error_evidence("errcode:(161)", device_name="Ascend950PR")
    replay = repro.error_evidence("errcode:(95)", device_name="Ascend950PR")
    outcome = repro.reproduction_outcome(replay, original, passed=False)
    guidance = repro.format_troubleshooting_guidance(
        replay, outcome,
        launch_target="/work/launch_args.json；/work/replay/test_single_op.py",
        replay_command="export ASCEND_WORK_PATH=/work\n/usr/bin/python3 /work/replay/test_single_op.py",
    )

    assert outcome == "code_mismatch"
    report = repro.format_error_code_advice(replay, original, outcome)
    assert re.search(r"^复现结果\s*:\s*复现失败。$", report, re.MULTILINE)
    assert "错误码对比：Runtime 返回码：原始未采到，复现未采到；设备错误位：原始 161，复现 95" in report
    assert "Error PC" not in guidance and "ErrorPC" not in guidance
    assert "检查矩阵结果写回地址" not in guidance
    assert guidance.index("检查 GM 访问地址") < guidance.index("排查后重跑复现脚本")
    assert "查看位置：/work/replay/test_single_op.py" in guidance
    assert "@pypto_pro.language.jit(...) 装饰器中设置 sanitizer=True" in guidance
    assert "             执行命令：\n             export ASCEND_WORK_PATH=/work\n" \
           "             /usr/bin/python3 /work/replay/test_single_op.py" in guidance


@pytest.mark.parametrize(("code", "core", "other"), [
    ("507014", "Cube", "507034"),
    ("507034", "Vector", "507014"),
])
def test_code_mismatch_timeout_checks_the_replay_core_without_a_pc(repro, code, core, other):
    original = repro.error_evidence(f"errcode:(0) ErrCode={other}")
    replay = repro.error_evidence(f"get short_soc_version:Ascend950\nerrcode:(0) ErrCode={code}")
    outcome = repro.reproduction_outcome(replay, original, passed=False)
    advice = repro.format_troubleshooting_guidance(
        replay, outcome, source_target="/work/actual/kernel.cpp", device_timeout_seconds=5,
    )
    assert outcome == "code_mismatch"
    assert advice.startswith(f"1. 排查 {core} 路径执行超时（{code}）")
    assert "查看位置：/work/actual/kernel.cpp" in advice
    assert "wait_flag 或 sync_dst" in advice and "set_flag 或 sync_src" in advice
    assert "发送 pipe、等待 pipe 和事件编号" in advice and "执行时限为 5 秒" in advice
    assert other not in advice and "Error PC" not in advice and "ErrorPC" not in advice


def test_unverified_advice_names_the_side_with_missing_evidence(repro):
    original = repro.error_evidence("errcode:(95)")
    replay = repro.error_evidence("errcode:(95) ErrCode=507035")
    advice = repro.format_troubleshooting_guidance(replay, "reproduced_unverified", original=original)
    assert "原始未采到 Runtime 返回码" in advice
    assert "复现未采到 Runtime 返回码" not in advice
    assert "查看位置：原始运行的 plog" in advice
    assert advice.rstrip().endswith("定位可被 Sanitizer 检出的同步或访存异常。")


def test_failure_advice_uses_the_observed_exception_or_tool_timeout(repro):
    replay = repro.error_evidence("")
    failed = repro.format_troubleshooting_guidance(
        replay, "execution_failed", replay_output="RuntimeError: failure during host setup",
    )
    timed = repro.format_troubleshooting_guidance(
        replay, "execution_failed", timed_out=True, replay_output="Tool wait timed out (22s)",
    )
    assert "复现进程报 RuntimeError" in failed
    assert "ImportError" not in failed
    assert "工具配置的 22 秒" in timed
    assert "设备执行超时" not in timed


def test_not_reproduced_advice_with_no_launch_metadata_only_references_script(repro):
    replay = repro.error_evidence("")
    advice = repro.format_troubleshooting_guidance(replay, "not_reproduced", launch_target="/work/replay.py")
    assert "查看位置：/work/replay.py" in advice and "核对复现脚本实际构造的输入" in advice
    reproduction_step = advice.split("开启 Sanitizer 补充检测")[0]
    assert "启动参数 JSON" not in reproduction_step and "block_dim" not in reproduction_step
    assert advice.count("开启 Sanitizer 补充检测") == 1


@pytest.mark.parametrize(("soc_log", "expected"), [
    ("get short_soc_version:Ascend950", "Ascend950"),
    ("", "未确认"),
    ("get short_soc_version:Ascend950\nget short_soc_version:Ascend910B", "未确认"),
])
def test_replay_report_uses_only_a_confirmed_cann_soc(repro, soc_log, expected):
    output = f"Reproduction device: Ascend950DT_9582\n{soc_log}\nerrcode:(95)"
    replay = repro.error_evidence(output)
    report = repro.format_error_code_advice(replay, None, "reproduced_unverified")
    assert re.search(rf"^设备 SoC\s*:\s*{expected}$", report, re.MULTILINE)
    assert "Ascend950DT_9582" not in report
    assert replay.mapping is not None


def test_unverified_reproduction_reports_missing_original_codes(repro):
    replay = repro.error_evidence("Reproduction device: Ascend950PR\nerrcode:(161)")
    outcome = repro.reproduction_outcome(replay, None, passed=False)
    assert outcome == "reproduced_unverified"
    report = repro.format_error_code_advice(replay, None, outcome)
    assert "设备错误位：原始未采到具体错误位，复现 161" in report
    guidance = repro.format_troubleshooting_guidance(replay, outcome)
    assert "补齐错误证据" in guidance


@pytest.mark.parametrize(("original", "replay", "expected"), [
    ("errcode:(0) ErrCode=507014", "error code is 507035", "code_mismatch"),
    ("errcode:(0) ErrCode=507014", "error code is 507014", "reproduced"),
    ("errcode:(0)", "errcode:(0)", "reproduced_unverified"),
    ("errcode:(95)", "ErrCode=507015", "reproduced_unverified"),
    ("errcode:(95) errcode:(?)", "errcode:(95)", "reproduced_unverified"),
    ("errcode:(95)", "errcode:(95)", "reproduced_unverified"),
    ("errcode:(95)", "errcode:(95) ErrCode=507015", "reproduced_unverified"),
    ("errcode:(0) errcode:(95) ErrCode=507015", "errcode:(95) ErrCode=507015", "reproduced"),
    ("errcode:(95) ErrCode=507015", "errcode:(95) ErrCode=507014", "code_mismatch"),
    ("errcode:(95) ErrCode=507015", "errcode:(95) ErrCode=507015 ErrCode=507014", "reproduced_unverified"),
    ("errcode:(95) ErrCode=507015", "errcode:(161) ErrCode=507015", "code_mismatch"),
    ("ErrCode=507015", "ErrCode=507015", "reproduced_unverified"),
    ("errcode:(0) ErrCode=507034", "errcode:(95) ErrCode=507034", "reproduced_unverified"),
])
def test_replay_compares_only_concrete_error_evidence(repro, original, replay, expected):
    first = repro.error_evidence(original)
    second = repro.error_evidence(replay)
    assert repro.reproduction_outcome(second, first, passed=False) == expected



@pytest.mark.parametrize("device", ["Ascend310P", "Ascend910B", "unknown"])
def test_other_architectures_do_not_use_a5_mapping(repro, device):
    report = _advice(repro, "errcode:(95,161)", device=device)
    assert "当前型号暂无错误码原因说明" in report
    assert "MTE_BIU_RDWR_RESP" not in report


@pytest.mark.parametrize("raw", ["0x800000", "95,broken,161", "-1", ""])
def test_malformed_code_is_not_partially_decoded(repro, raw):
    report = _advice(repro, f"errcode:({raw})")
    assert "设备日志错误码字段无法识别" in report
    assert "设备错误位（errcode） : " not in report


def test_unknown_code_and_missing_code_have_no_invented_guidance(repro):
    unknown = _advice(repro, "errcode:(999)")
    assert re.search(r"^设备错误位（errcode）\s*:\s*999。未获取该编号的 CANN 说明。$", unknown, re.MULTILINE)
    missing = _advice(repro, "RuntimeError: failure before kernel launch")
    assert "复现执行失败" in missing


@pytest.fixture
def plog_roots(tmp_path, monkeypatch):
    work = tmp_path / "work"
    custom = tmp_path / "custom-logs"
    home = tmp_path / "home"
    for directory in (work / "log", custom, home / "ascend" / "log"):
        directory.mkdir(parents=True)
    monkeypatch.setenv("ASCEND_PROCESS_LOG_PATH", str(custom))
    original_expanduser = os.path.expanduser
    monkeypatch.setattr(os.path, "expanduser", lambda path: str(home) if path == "~" else original_expanduser(path))
    return work, custom, home / "ascend" / "log"


def _plog(directory, filename, content, timestamp=100):
    path = directory / filename
    path.write_text(content)
    os.utime(path, (timestamp, timestamp))
    return path


def test_read_plogs_filters_pid_and_start_time(repro, plog_roots):
    work, custom, fallback = plog_roots
    expected = _plog(work / "log", "plog-42_current.log", "errcode:(95,161)")
    _plog(work / "log", "plog-42_old.log", "errcode:(263)", timestamp=99)
    _plog(custom, "plog-420_other.log", "errcode:(195)", timestamp=101)
    _plog(fallback, "plog-43_other.log", "errcode:(354)", timestamp=101)
    _plog(custom, "application-42.log", "errcode:(326)", timestamp=101)
    assert list(repro._read_error_plogs(str(work), 100, pid=42)) == [(str(expected), "errcode:(95,161)")]


def test_read_plogs_supports_custom_and_fallback_roots(repro, plog_roots):
    work, custom, fallback = plog_roots
    custom_log = _plog(custom, "plog-42_custom.log", "errcode:(95)", timestamp=101)
    default_log = _plog(fallback, "plog-42_fallback.log", "errcode:(161)", timestamp=100)
    assert list(repro._read_error_plogs(str(work), 100, pid=42)) == [
        (str(custom_log), "errcode:(95)"), (str(default_log), "errcode:(161)")]


def test_overlapping_log_roots_do_not_repeat_files(repro, plog_roots, monkeypatch):
    work, _, _ = plog_roots
    path = _plog(work / "log", "plog-42_current.log", "errcode:(95)")
    monkeypatch.setenv("ASCEND_PROCESS_LOG_PATH", str(work))
    assert list(repro._read_error_plogs(str(work), 100, pid=42)) == [(str(path), "errcode:(95)")]


def test_pc_lookup_uses_same_pid_restriction(repro, plog_roots, monkeypatch):
    work, custom, _ = plog_roots
    text = ("Error PC information. coreId=0, coreType=1, fixedPCOffset=0x20\n"
            "Error symbol information. coreId=0, coreType=1, symbol=kernel+0x20.\n")
    _plog(custom, "plog-42_current.log", text)
    _plog(custom, "plog-43_other.log", text.replace("0x20", "0x90"), timestamp=101)
    monkeypatch.setattr(repro, "_resolve_pc_to_source_with_chain", lambda *args, **kwargs: None)
    records = repro._locate_error_pcs("kernel.so", str(work), 100, pid=42)
    assert [(record["pc"], record["symbol"], record["core_ids"]) for record in records] == [(0x20, "kernel", [0])]
    assert repro._locate_error_pcs("kernel.so", str(work), 100) == []


def test_pc_lookup_merges_all_plogs_of_the_same_pid(repro, plog_roots, monkeypatch):
    work, custom, _ = plog_roots
    first = ("Error PC information. coreId=0, coreType=1, fixedPCOffset=0x20\n"
             "Error symbol information. coreId=0, coreType=1, symbol=kernel+0x20.\n")
    rotated = ("Error PC information. coreId=1, coreType=1, fixedPCOffset=0x90\n"
               "Error symbol information. coreId=1, coreType=1, symbol=kernel+0x90.\n")
    duplicate = ("Error PC information. coreId=0, coreType=1, fixedPCOffset=0x20\n"
                 "Error symbol information. coreId=0, coreType=1, symbol=kernel+0x20.\n")
    _plog(custom, "plog-42_first.log", first + duplicate, timestamp=100)
    _plog(custom, "plog-42_rotated.log", rotated, timestamp=101)
    _plog(custom, "plog-43_other.log", rotated.replace("0x90", "0xc0"), timestamp=102)
    monkeypatch.setattr(repro, "_resolve_pc_to_source_with_chain", lambda *args, **kwargs: None)
    records = repro._locate_error_pcs("kernel.so", str(work), 100, pid=42)
    assert sorted((record["pc"], record["symbol"], record["core_ids"]) for record in records) == [(0x20, "kernel", [0]), (0x90, "kernel", [1])]  # noqa: E501


@pytest.mark.parametrize("captured_as_bytes", [False, True])
@pytest.mark.parametrize("config, should_replay", [
    ("AIC Single Commit Mode: Disabled", True),
    ("| Aic Singlecommit               | Disable                        |", True),
    ("| Aic Singlecommit               | Enable                         |", False),
    ("| Aic Singlecommit | Disable |\nsinglecommit: 1", False),
    ("singlecommit: 1", False),
    ("singlecommit: unavailable", False),
])
def test_singlecommit_timeout_preserves_pid_and_restores_mode(
    repro, tmp_path, monkeypatch, captured_as_bytes, config, should_replay,
):
    tool = tmp_path / "msnpureport"
    tool.touch()
    monkeypatch.setattr(repro, "_find_msnpureport", lambda: str(tool))
    monkeypatch.setattr(repro, "_is_docker_env", lambda: False)
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if command[0] == str(tool):
            output = config if command[2] == "--get" else "OK"
            return subprocess.CompletedProcess(command, 0, output, "")
        stdout = "Reproduction PID: 42\nReproduction device: Ascend950PR\n"
        stderr = "runtime diagnostic before timeout"
        if captured_as_bytes:
            stdout, stderr = stdout.encode(), stderr.encode()
        raise subprocess.TimeoutExpired(command, 30, output=stdout, stderr=stderr)

    monkeypatch.setattr(repro.subprocess, "run", run)
    result = repro.run_singlecommit_diagnosis("repro.py", 7, str(tmp_path), 30)
    query = [str(tool), "config", "--get", "-d", "7"]
    assert result["executed"] is should_replay
    assert result["passed"] is False
    if not should_replay:
        assert commands == [query]
        assert "Singlecommit diagnosis skipped" in result["log"]
        return

    assert repro._reproduction_pid(result["output"]) == 42
    assert "runtime diagnostic before timeout" in result["output"]
    assert "repro timed out (30s) under singlecommit=1" in result["output"]
    assert result["output"] in result["log"]
    assert commands == [
        query,
        [str(tool), "config", "--set", "--singlecommit", "1", "-d", "7"],
        [sys.executable, "repro.py"],
        [str(tool), "config", "--set", "--singlecommit", "0", "-d", "7"],
    ]


@pytest.mark.parametrize(("text", "codes", "timed_out"), [
    ("ErrorPC: 507014; file /work/507034/kernel.cpp; shape=(507015,)", [], False),
    ("errcode:(95) cross-device memory access timeout", [], False),
    ("errcode:(326) ErrCode=507015", ["507015"], False),
    ("errcode:(0) error code is 507034", ["507034"], True),
    ("errcode:(0)", [], False),
    ("ErrCode=507034 ErrCode=507035", ["507034", "507035"], False),
    ("PeekLastErr: level=THREAD_LEVEL(0) err=507035. RT_ERROR_TSFW_AIVECTOR_EXCEPTION", ["507035"], False),
])
def test_device_timeout_requires_a_unique_runtime_timeout(repro, text, codes, timed_out):
    evidence = repro.error_evidence(text, device_name="Ascend950PR")
    assert evidence.runtime_codes == codes
    assert repro.is_device_execution_timeout(evidence) is timed_out


def test_mixed_device_records_report_concrete_bits_without_a_timeout(repro):
    replay = repro.error_evidence("errcode:(0) errcode:(95) ErrCode=507015")
    original = repro.error_evidence("errcode:(95)")
    outcome = repro.reproduction_outcome(replay, original, passed=False)
    report = repro.format_error_code_advice(replay, original, outcome)
    assert "复现成功" not in report
    assert "错误码对比：Runtime 返回码：原始未采到，复现 507015；设备错误位：原始 95，复现 95" in report
    assert "设备日志 errcode:(0)" not in report
    assert "超时" not in report


def test_mismatch_shows_runtime_and_device_codes_on_one_line(repro):
    original = repro.error_evidence("errcode:(0) ErrCode=507034")
    replay = repro.error_evidence("errcode:(161) ErrCode=507015")
    outcome = repro.reproduction_outcome(replay, original, passed=False)
    report = repro.format_error_code_advice(replay, original, outcome)
    assert ("错误码对比：Runtime 返回码：原始 507034，复现 507015；"
            "设备错误位：原始未上报具体错误位，复现 161") in report.splitlines()
    original_summary = repro.format_original_failure({"reason": "", "error_time": "2026-11-18"}, original)
    assert re.search(r"^设备错误位（errcode）\s*:\s*未上报具体错误位。$", original_summary, re.MULTILINE)
    assert "设备日志 errcode:(0)" not in original_summary


@pytest.mark.parametrize(("code", "name"), [
    ("507016", "AI Core trap 异常"),
    ("507036", "Vector Core trap 异常"),
])
def test_trap_runtime_codes_are_extracted_and_shown(repro, tmp_path, code, name):
    own = f"[ERROR] RUNTIME(10,python):2026-11-18-10:00:00.102.000 [api.cc:1]11 Sync:ErrCode={code}\n"
    foreign = "[ERROR] RUNTIME(999,python):2026-11-18-10:00:00.102.000 [api.cc:1]12 Sync:ErrCode=507016\n"
    evidence = repro.error_evidence(own)
    assert evidence.runtime_codes == [code]
    original = repro.error_evidence(f"errcode:(0) ErrCode={code}")
    outcome = repro.reproduction_outcome(evidence, original, passed=False)
    report = repro.format_error_code_advice(evidence, original, outcome)
    assert re.search(rf"^Runtime 返回码\s*:\s*{code} — {name}$", report, re.MULTILINE)
    assert f"Runtime 返回码：原始 {code}，复现 {code}" in report
    plog = repro.format_plog_errors("复现", repro.replay_plog_errors([("plog-1.log", own + foreign)]))
    assert f"ErrCode={code}" in plog and "ErrCode=507016" in plog
    dump, logs = _original_logs(device=1, pid=10, tid=11, code=0)
    logs = logs.replace("errcode:(0)", f"errcode:(0) ErrCode={code}") + "\n" + foreign
    parsed = repro.parse_original_logs([("plog-10.log", logs)])
    original_failure = repro.collect_original_failures(parsed, [dump])[dump]
    isolated = repro.original_error_evidence(original_failure)
    assert isolated.runtime_codes == [code]


def _evaluate_arguments(expressions):
    tensor = SimpleNamespace(data_ptr=lambda: 456, shape=(2, 4))
    other = SimpleNamespace(data_ptr=lambda: 789)
    scope = {"ctypes": ctypes, "t_input_0": tensor, "t_input_1": other, "t_workspace_4": tensor}
    values = [eval(expr, scope) for expr in expressions]
    return [value.value if isinstance(value, ctypes.c_void_p) else value for value in values]


@pytest.mark.parametrize('name', ['a', 'a_0', 'input_7_0'])
def test_dynamic_shape_binding_handles_original_and_ssa_names(repro, name):
    base = name[:-2] if name.endswith('_0') else name
    names = [name, f'__pypto_dyn_{base}_0', f'__pypto_dyn_{base}_1']
    tensor = repro.TensorInfo(addr=123, size=32, dtype_str='float32', shape=(2, 4), io_type='input', index=0)
    meta = {'abi': [{'name': name, 'kind': 'ptr', 'addr': 123, 'shape': [2, 4]}]}
    args, dynamic = repro._bind_launch_arguments(
        names, ['ctypes.c_void_p', 'ctypes.c_int64', 'ctypes.c_int64'], [tensor], meta)
    assert _evaluate_arguments(args) == [456]
    assert _evaluate_arguments(dynamic) == [2, 4]


def test_wide_scalar_is_preserved_and_missing_metadata_is_rejected(repro):
    tensor = repro.TensorInfo(addr=123, size=32, dtype_str='float32', shape=(2, 4), io_type='input', index=0)
    meta = {'abi': [{'name': 'a', 'kind': 'ptr', 'addr': 123}, {'name': 'offset', 'kind': 'scalar', 'value': 1 << 40}]}
    names, types = ['a', 'offset'], ['ctypes.c_void_p', 'ctypes.c_int64']
    launch, dynamic = repro._bind_launch_arguments(names, types, [tensor], meta)
    assert _evaluate_arguments(launch) == [456, 1 << 40]
    assert dynamic == []
    incomplete = {'abi': [{'name': 'a', 'kind': 'ptr', 'addr': 123}]}
    with pytest.raises(ValueError, match='missing scalar'):
        repro._bind_launch_arguments(names, types, [tensor], incomplete)


def test_ambiguous_dynamic_binding_stops_before_launch(repro):
    tensors = [repro.TensorInfo(addr=i+1, size=8, dtype_str='float32', shape=(2,), io_type='input', index=i)
               for i in range(2)]
    meta = {'abi': [{'name': 'a', 'kind': 'ptr', 'addr': 1, 'shape': [2]},
                    {'name': 'a_0', 'kind': 'ptr', 'addr': 2, 'shape': [2]}]}
    with pytest.raises(ValueError, match='ambiguous dynamic dimension'):
        repro._bind_launch_arguments(
            ['a', 'a_0', '__pypto_dyn_a_0'], ['ctypes.c_void_p', 'ctypes.c_void_p', 'ctypes.c_int64'], tensors, meta)


def test_same_address_keeps_per_argument_shapes(repro):
    first = repro.TensorInfo(123, 64, 'float32', (4, 4), 'input', 0)
    second = repro.TensorInfo(123, 64, 'float32', (2, 8), 'input', 1)
    abi = {"abi": [{"name": "x", "kind": "ptr", "addr": 123, "shape": [4, 4]},
                   {"name": "y", "kind": "ptr", "addr": 123, "shape": [2, 8]}]}
    names = ["x", "y", "__pypto_dyn_x_1", "__pypto_dyn_y_1"]
    types = ["ctypes.c_void_p"] * 2 + ["ctypes.c_int64"] * 2
    pointers, dynamic = repro._bind_launch_arguments(names, types, [first, second], abi)
    assert _evaluate_arguments(pointers) == [456, 456]
    assert _evaluate_arguments(dynamic) == [4, 8]


def test_null_abi_slot_requires_producer_marker(repro):
    entry = {"name": "x", "kind": "ptr", "addr": 0, "size": 0, "shape": []}
    abi = {"abi": [entry]}
    names = ["x", "__pypto_dyn_x_0"]
    types = ["ctypes.c_void_p", "ctypes.c_int64"]
    with pytest.raises(ValueError, match="zero address for x without a valid is_null marker"):
        repro._bind_launch_arguments(names, types, [], abi)
    entry["is_null"] = False
    with pytest.raises(ValueError, match="runtime could not resolve non-null pointer x"):
        repro._bind_launch_arguments(names, types, [], abi)
    entry["is_null"] = True
    pointers, dynamic = repro._bind_launch_arguments(names, types, [], abi)
    assert _evaluate_arguments(pointers) == [None]
    assert _evaluate_arguments(dynamic) == [0]


@pytest.mark.parametrize(("return_type", "prefix"), [
    ("int32_t", "uint32_t blockDim, void* stream"),
    ("void", "uint64_t blockDim, void* stream"),
    ("void", "uint32_t blockDim, uint8_t* stream"),
])
def test_invalid_caller_signature_is_rejected(repro, tmp_path, return_type, prefix):
    caller = tmp_path / "call_kernel.cpp"
    caller.write_text(f'extern "C" {return_type} call_kernel({prefix}, float value) {{}}')
    with pytest.raises(ValueError, match="signature is missing or unsupported"):
        repro._parse_call_kernel_signature(str(caller))


def test_packed_caller_signature_is_detected(repro, tmp_path):
    caller = tmp_path / "call_kernel.cpp"
    caller.write_text('extern "C" int64_t call_kernel(uint32_t blockDim, void* stream, uint64_t* packedArgs) {}')
    assert repro._parse_call_kernel_signature(str(caller)) == (["packedArgs"], ["ctypes.c_void_p"], True, True)
    caller.write_text('extern "C" void call_kernel(uint32_t blockDim, void* stream, uint8_t* a_0) {}')
    assert repro._parse_call_kernel_signature(str(caller))[3] is False


def test_bind_packet_arguments_encodes_scalars_and_dynamic_tail(repro):
    tensor = repro.TensorInfo(addr=123, size=32, dtype_str="float32", shape=(2, 4), io_type="input", index=0)
    # The sidecar lists every kernel parameter; dynamic slots follow them (five parameters here).
    meta = {"abi": [
        {"name": "a", "kind": "ptr", "addr": 123, "shape": [2, 4], "dynamic_slots": [5, -1]},
        {"name": "n", "kind": "scalar", "value": -5},
        {"name": "scale", "kind": "scalar", "value": 1.5},
        {"name": "flag", "kind": "scalar", "value": True},
        {"name": "bias", "kind": "ptr", "addr": 0, "is_null": True, "shape": []},
    ]}
    assert repro._bind_packet_arguments([tensor], meta) == (
        ["t_input_0.data_ptr()", "-5", "_f32(1.5)", "1", "0"], ["2"],
    )


def test_bind_packet_arguments_rejects_dynamic_slots_outside_the_tail(repro):
    # One parameter means the dynamic tail starts at slot 1; slot 0 would overwrite the parameter.
    meta = {"abi": [{"name": "a", "kind": "ptr", "addr": 0, "is_null": True, "shape": [], "dynamic_slots": [0]}]}
    with pytest.raises(ValueError, match="do not form the packet tail"):
        repro._bind_packet_arguments([], meta)


def test_generated_reproducer_launches_packed_caller(repro, tmp_path):
    (tmp_path / "call_kernel.cpp").write_text(
        'extern "C" int64_t call_kernel(uint32_t blockDim, void* stream, uint64_t* packedArgs) {}', encoding="utf-8")
    dump = tmp_path / "dump"
    header = b"[Dump]\n32 bytes\n"
    dump.write_bytes(len(header).to_bytes(8, "little") + header + bytes(32))
    tensor = repro.TensorInfo(addr=123, size=32, dtype_str="float32", shape=(2, 4), io_type="input", index=0)
    script = tmp_path / "test_single_op.py"
    meta = {"abi": [{"name": "a_0", "kind": "ptr", "addr": 123, "shape": [2, 4], "dynamic_slots": [2, -1]},
                    {"name": "n", "kind": "scalar", "value": 3}]}
    repro.codegen_test_script(str(tmp_path / "call_kernel.so"), "kernel", str(dump), [tensor], 1,
                              str(script), meta, block_dim=0)
    text = script.read_text()
    assert "_launch_vals = [t_input_0.data_ptr(), 3]" in text
    assert "_dyn_args = [2]" in text
    assert ("_packet = (ctypes.c_uint64 * (len(_launch_vals) + len(_dyn_args)))(*_launch_vals, *_dyn_args)"
            in text)
    assert ("_launch_result = _SO.call_kernel(_block_dim, getattr(_stream, '_as_parameter_'), _packet)"
            in text)


def _mock_generated_runtime(monkeypatch, launch, set_timeout):
    import numpy as np

    loaded = []
    fake_tensor = SimpleNamespace(data_ptr=lambda: 456)
    fake_tensor.view = lambda dtype: fake_tensor

    def tensor(array, **kwargs):
        loaded.append(array)
        return fake_tensor

    monkeypatch.setattr(ctypes, 'CDLL', lambda path: SimpleNamespace(aclrtSetOpExecuteTimeOut=set_timeout)
                        if path == 'libascendcl.so' else SimpleNamespace(call_kernel=launch))
    npu = SimpleNamespace(set_device=lambda _: None, get_device_name=lambda _: 'Ascend950PR',
                          current_stream=lambda: SimpleNamespace(_as_parameter_=789), synchronize=lambda: None)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(device=lambda s: s, npu=npu, float32=np.float32,
                                                            uint8=np.uint8, tensor=tensor))
    monkeypatch.setitem(sys.modules, 'torch_npu', SimpleNamespace())
    return loaded


@pytest.mark.parametrize('return_type,launch_result', [('void', None), ('int64_t', 2), ('int64_t', -1)])
def test_generated_reproducer_calls_complete_typed_abi(repro, tmp_path, monkeypatch, return_type, launch_result):
    (tmp_path / 'call_kernel.cpp').write_text(
        f'extern "C" {return_type} call_kernel(uint32_t blockDim, void* stream, uint8_t* a_0, '
        'int64_t __pypto_dyn_a_0, int64_t __pypto_dyn_a_1) {}')
    dump = tmp_path / 'dump'
    header = b'[Dump]\n32 bytes\n'
    dump.write_bytes(len(header).to_bytes(8, 'little') + header + bytes(32))
    tensor = repro.TensorInfo(addr=123, size=32, dtype_str='float32', shape=(2, 4), io_type='input', index=0)
    script = tmp_path / 'test_single_op.py'
    meta = {'abi': [{'name': 'a_0', 'kind': 'ptr', 'addr': 123, 'shape': [2, 4]}]}
    repro.codegen_test_script(str(tmp_path / 'call_kernel.so'), 'kernel', str(dump), [tensor], 1,
                              str(script), meta, block_dim=0, op_timeout=5)
    calls = []
    timeouts = []

    def launch(*args):
        calls.append(args)
        return launch_result

    def set_timeout(seconds):
        timeouts.append(seconds)
        return 0

    _mock_generated_runtime(monkeypatch, launch, set_timeout)
    if launch_result == -1:
        with pytest.raises(RuntimeError, match='launch setup failed'):
            exec(compile(script.read_text(), str(script), 'exec'), {})
    else:
        with pytest.raises(SystemExit) as stopped:
            exec(compile(script.read_text(), str(script), 'exec'), {})
        assert stopped.value.code == 0
    assert len(calls) == 1
    assert timeouts == [5]
    assert calls[0][0:2] == (0, 789)
    assert calls[0][2].value == 456
    assert calls[0][3:] == (2, 4)
    assert launch.argtypes == [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]
    assert launch.restype == (ctypes.c_int64 if return_type == 'int64_t' else None)


def test_exception_repro_preserves_special_scalar_values(repro):
    scalar_expr = repro._scalar_replay_expr
    assert scalar_expr(-0.0) == "-0.0"
    assert scalar_expr(float("nan")) == "float('nan')"
    assert scalar_expr(float("inf")) == "float('inf')"
    assert scalar_expr(float("-inf")) == "float('-inf')"
    assert scalar_expr(1 << 40) == str(1 << 40)


@pytest.mark.parametrize(
    "dump_dtype, expected_dtype, payload_size, storage_shape",
    [
        ("FLOAT4_E2M1", "fp4e2m1", 4, (2, 2)),
        ("FLOAT4_E1M2", "fp4e1m2", 4, (2, 2)),
        ("HIFLOAT8", "hf8", 8, (2, 4)),
    ],
)
def test_exception_repro_reconstructs_fp4_and_hf8_storage(
    repro, tmp_path, monkeypatch, dump_dtype, expected_dtype, payload_size, storage_shape
):
    dump_file = tmp_path / "kernel.dump"
    header = (f"[Dump][Exception] type=INPUT; index=0; shape=[2,4]; format=ND; "
              f"dtype=DT_{dump_dtype}; address=0x1000; size={payload_size} bytes\n").encode()
    dump_file.write_bytes(len(header).to_bytes(8, "little") + header + bytes(range(payload_size)))
    kernel_name, tensors = repro._parse_dump_file(str(dump_file))
    assert kernel_name == "kernel"
    assert len(tensors) == 1
    assert tensors[0].dtype_str == expected_dtype
    (tmp_path / "call_kernel.cpp").write_text(
        'extern "C" void call_kernel(uint32_t blockDim, void* stream, void* input, int32_t __pypto_dyn_input_1) {}',
        encoding="utf-8",
    )
    script = tmp_path / "test_single_op.py"
    meta = {'abi': [{'name': 'input', 'kind': 'ptr', 'addr': 0x1000, 'shape': [2, 4]}]}
    repro.codegen_test_script(str(tmp_path / "call_kernel.so"), kernel_name, str(dump_file), tensors, 0,
                              str(script), meta)
    calls = []

    def launch(*args):
        calls.append(args)

    loaded = _mock_generated_runtime(monkeypatch, launch, lambda _: 0)
    with pytest.raises(SystemExit) as stopped:
        exec(compile(script.read_text(), str(script), "exec"), {})
    assert stopped.value.code == 0
    assert [array.shape for array in loaded] == [storage_shape]
    assert len(calls) == 1 and calls[0][-1] == 4
    assert (tmp_path / "tensor_INPUT_0.bin").read_bytes() == bytes(range(payload_size))



def test_dump_reads_only_first_record_metadata(repro, tmp_path):
    header = (b'[Dump][Exception] type=input; index=0; shape=[1]; format=NCHW; '
              b'dtype=DT_FLOAT; address=0x123; size=4 bytes\n')
    payload = b'\x00\x00\x28\x42'
    record = len(header).to_bytes(8, 'little') + header + payload
    path = tmp_path / 'kernel.20261118100000101'
    path.write_bytes(record + record)
    kernel, tensors = repro._parse_dump_file(str(path))
    assert kernel == 'kernel'
    (tmp_path / 'call_kernel.cpp').write_text(
        'extern "C" void call_kernel(uint32_t blockDim, void* stream, uint8_t* a) {}')
    meta = {'abi': [{'name': 'a', 'kind': 'ptr', 'addr': 0x123, 'shape': [1]}]}
    repro.codegen_test_script(str(tmp_path / 'call_kernel.so'), kernel, str(path), tensors, 1,
                              str(tmp_path / 'test.py'), meta)
    assert (tmp_path / 'tensor_input_0.bin').read_bytes() == payload
    assert tensors == [repro.TensorInfo(addr=0x123, size=4, dtype_str='float32', shape=(1,), io_type='input', index=0)]


def test_shapeless_workspace_preserves_pointer_binding(repro):
    tensor = repro.TensorInfo(addr=123, size=40, dtype_str='uint8', shape=(), io_type='workspace', index=4)
    meta = {'abi': [{'name': 'tiling_0', 'kind': 'ptr', 'addr': 123, 'shape': [40]}]}
    launch, dynamic = repro._bind_launch_arguments(['tiling_0'], ['ctypes.c_void_p'], [tensor], meta)
    assert _evaluate_arguments(launch) == [456]
    assert dynamic == []



def _original_logs(device=1, pid=10, tid=11, code=161, serial=1, kernel="kernel"):
    prefix = f"[ERROR] RUNTIME({pid},python):2026-11-18-10:00:00.100.000 [runtime.cc:1]{tid} "
    error = prefix + (f"PrintDavidCoreInfo:An error occurs on the device(chipId:{device}, dieId:0),"
                      f" the serial number is {serial}, the error is aicore error, core id is 0,"
                      f" error code = {code}, dump info: pc start: 0x1000, current: 0x1170."
                      f" The extend info: errcode:({code})")
    task = prefix + (f"PrintErrorInfoForDavinciTask:AI Core kernel execution failed,"
                     f" device_id={device}, fault kernel_name={kernel}, hash=42.")
    name = f"{kernel}.20261118100000101"
    anchor = f"[ERROR] IDEDD({pid},python):2026-11-18-10:00:00.101.001 [dump.cc:1][tid:{tid}] dump exception to file,file: /wk/extra-info/data-dump/{device}/{name}"  # noqa: E501
    soc = f"[INFO] TDT({pid},python):2026-11-18-09:59:59.000.000 [env.cc:1][tid:{pid}] get short_soc_version:Ascend950"
    return f"/wk/extra-info/data-dump/{device}/{name}", "\n".join([soc, error, task, anchor])



def test_ambiguous_original_dump_does_not_pick_arbitrary_process(repro):
    dump, first = _original_logs()
    _, second = _original_logs(pid=20, tid=21, code=95)
    original = repro.collect_original_failures([("a.log", first), ("b.log", second)], [dump])[dump]
    assert "不唯一" in original["reason"]
    assert original["errors"] == []




def test_original_latest_serial_excludes_historical_error(repro):
    dump, text = _original_logs(serial=2)
    _, old = _original_logs(code=95,serial=1)
    old = old.split('[ERROR] IDEDD')[0].replace('10:00:00.100.000','09:59:50.100.000')
    original = repro.collect_original_failures([('original.log', old+'\n'+text)], [dump])[dump]
    assert {item['serial'] for item in original['errors']} == {'2'}
    assert '95 —' not in repro.format_original_failure(original, repro.original_error_evidence(original))


@pytest.mark.parametrize("multiple_groups", [False, True])
def test_original_pc_mapping_only_uses_unambiguous_event_symbols(repro, monkeypatch, multiple_groups):
    dump, text = _original_logs()
    lines = text.splitlines()
    symbol = ("[ERROR] RUNTIME(10,python):2026-11-18-10:00:00.100.001 [runtime.cc:1]11 "
              "PrintSymbol:Error symbol information. symbol=kernel+0x20")
    lines.insert(2, symbol)
    if multiple_groups:
        lines.insert(2, lines[1].replace("core id is 0", "core id is 1").replace("current: 0x1170", "current: 0x1070"))
    original = repro.collect_original_failures([("original.log", "\n".join(lines))], [dump])[dump]
    calls = []
    monkeypatch.setattr(repro, "_find_bisheng_tools", lambda: True)

    def resolve(so, offset, tools, *, symbol, symbol_offset):
        calls.append((offset, symbol, symbol_offset))

    monkeypatch.setattr(repro, "_resolve_pc_to_source_via_tools", resolve)
    repro._map_original_pcs(original, "kernel.so")
    expected = [(0x170, "", 0), (0x70, "", 0)] if multiple_groups else [(0x170, "kernel", 0x20)]
    assert calls == expected


@pytest.mark.parametrize(("start", "current", "expected"), [
    ("0x4000", "0x4000", [0x0]),
    ("0x0", "0x0", []),
])
def test_original_pc_mapping_keeps_zero_offset_but_drops_all_zero_placeholder(
        repro, monkeypatch, start, current, expected):
    dump, text = _original_logs()
    text = text.replace("pc start: 0x1000, current: 0x1170", f"pc start: {start}, current: {current}")
    original = repro.collect_original_failures([("original.log", text)], [dump])[dump]
    calls = []
    monkeypatch.setattr(repro, "_find_bisheng_tools", lambda: True)

    def resolve(so, offset, tools, *, symbol, symbol_offset):
        calls.append(offset)
        return None

    monkeypatch.setattr(repro, "_resolve_pc_to_source_via_tools", resolve)
    repro._map_original_pcs(original, "kernel.so")
    assert calls == expected


def test_original_wrong_kernel_is_not_associated(repro):
    dump, text = _original_logs()
    text = text.replace('fault kernel_name=kernel,','fault kernel_name=unrelated,')
    original = repro.collect_original_failures([('original.log', text)], [dump])[dump]
    assert not original['errors']
    assert 'Kernel不一致' in original['reason']
    summary = repro.format_original_failure(original, None)
    assert isinstance(summary, str) and summary.startswith("故障证据不足")


def test_original_same_chip_serials_preserve_error_bits(repro):
    dump, text = _original_logs(code=95, serial=2)
    _, first = _original_logs(code=0, serial=1)
    first_error = first.splitlines()[1].replace("10:00:00.100.000", "10:00:00.099.000")
    logs = [("original.log", first_error + "\n" + text)]

    records, error_times = repro.collect_dump_records(logs, "/wk/extra-info/data-dump")
    original = repro.collect_original_failures(logs, [dump])[dump]
    evidence = repro.original_error_evidence(original)

    assert error_times == {"1": "2026-11-18-10:00:00.099.000"}
    assert records[0]["error_ts"] == original["error_time"] == error_times["1"]
    assert evidence is not None and evidence.codes == [95]
    assert evidence.raw == ["0", "95"]


@pytest.mark.parametrize(("bits", "runtime_code", "api", "other_failure", "expected"), [
    (0, 507034, "rtDeviceSynchronizeWithTimeout", False, ["507034"]),
    (95, 507015, "rtDeviceSynchronizeWithTimeout", False, ["507015"]),
    (95, 507015, "rtDeviceSynchronizeWithTimeout", True, []),
    (95, 507015, "ApiError", False, []),
])
def test_original_cross_thread_runtime_is_only_collected_for_attributable_sync(
    repro, bits, runtime_code, api, other_failure, expected,
):
    dump, text = _original_logs(code=bits)
    same_task = text.splitlines()[2].replace("10:00:00.100.000", "10:00:00.101.002")
    runtime = f"[ERROR] RUNTIME(10,python):2026-11-18-10:00:00.102.000 [api.cc:1]10 {api}:ErrCode={runtime_code}"
    logs = [("original.log", "\n".join([text, same_task, runtime]))]
    if other_failure:
        _, other = _original_logs(device=5, tid=22)
        logs.append(("other.log", other.replace("10:00:00.100.000", "10:00:00.101.003")))

    original = repro.collect_original_failures(logs, [dump])[dump]
    assert repro.original_error_evidence(original).runtime_codes == expected


def test_original_multi_chip_batch_is_not_assigned_arbitrarily(repro):
    dump, text = _original_logs()
    _, second = _original_logs(device=5)
    second = second.split('[ERROR] IDEDD')[0]
    original = repro.collect_original_failures([('original.log', text+'\n'+second)], [dump])[dump]
    assert not original['errors']
    assert '多个chipId' in original['reason']


def test_original_evidence_stays_with_selected_device_and_task(repro):
    dump, text = _original_logs(device=5, code=161, serial=14)
    _, other = _original_logs(device=7, code=95, serial=15)
    later_task = other.split("[ERROR] IDEDD")[0].replace("10:00:00.100.000", "10:00:00.100.500")
    runtime = (
        "[ERROR] RUNTIME(10,python):2026-11-18-10:00:00.100.100 [api.cc:1]11 ApiError:ErrCode=507015",
        "[ERROR] RUNTIME(10,python):2026-11-18-10:00:00.100.200 [api.cc:1]22 ApiError:ErrCode=507034",
        "[ERROR] RUNTIME(10,python):2026-11-18-10:00:00.100.600 [api.cc:1]11 ApiError:ErrCode=507035",
    )
    logs = [("original.log", "\n".join([text, later_task, *runtime]))]
    original = repro.collect_original_failures(logs, [dump])[dump]
    evidence = repro.original_error_evidence(original)
    assert original["log_device"] == "5"
    assert evidence.codes == [161]
    assert evidence.runtime_codes == ["507015"]


def test_original_reader_does_not_scan_unrelated_default_logs(repro,tmp_path,plog_roots):
    _, custom, fallback = plog_roots
    _plog(custom,'plog-42_custom.log','private other run')
    _plog(fallback,'plog-43_default.log','private other run')
    assert list(repro._read_error_plogs(str(tmp_path),0,None)) == []


@pytest.mark.parametrize(("issue", "message"), [
    ("dump", "Missing required replay files"),
    ("kernel_call_kernel.so", "Missing required replay files"),
    ("call_kernel.cpp", "Missing required replay files"),
    ("kernel_launch_args.json", "Missing required replay files"),
    ("truncated", "Truncated dump tensor payload"),
    ("malformed", "Invalid launch metadata"),
    ("abi", "Cannot restore launch ABI"),
])
def test_preflight_failure_does_not_write_report(repro, tmp_path, monkeypatch, caplog, issue, message):
    filename, text = _original_logs()
    dump = _dump(tmp_path / "extra-info/data-dump", 1, Path(filename).name)
    _replay_artifacts(dump)
    (tmp_path / "log").mkdir()
    _plog(tmp_path / "log", "plog-10_original.log", text)
    out = tmp_path / "report"
    monkeypatch.setattr(repro, "parse_args", lambda: SimpleNamespace(
        p=str(dump.parent), d=None, out=str(out), t=30, op_timeout=None))
    if issue == "dump":
        dump.unlink()
    elif issue == "truncated":
        dump.write_bytes(dump.read_bytes()[:-1])
    elif issue == "malformed":
        (dump.parent / "kernel_launch_args.json").write_text("{}")
    elif issue == "abi":
        caller = dump.parent / "call_kernel.cpp"
        caller.write_text(caller.read_text().replace("* src", "* different"))
    else:
        (dump.parent / issue).unlink()
        if issue == "kernel_call_kernel.so":
            (dump.parent / "unrelated_call_kernel.so").touch()
    monkeypatch.setattr(repro.subprocess, "run", lambda *a, **k: pytest.fail("Invalid inputs must not launch"))
    with pytest.raises(SystemExit) as exc:
        repro.main()
    assert exc.value.code == 1
    assert message in caplog.text and "device 1" in caplog.text
    assert not (out / "reproduction_report.txt").exists()


@pytest.mark.parametrize(("timed_out", "pc_state"), [(False, "mapped"), (False, "unmapped"),
                                                     (False, "missing"), (True, "mapped")])
def test_main_reports_replay_error_pc(repro, tmp_path, monkeypatch, capsys, caplog, timed_out, pc_state):
    caplog.set_level("INFO")
    filename, text = _original_logs(code=95)
    dump = _dump(tmp_path / 'extra-info/data-dump', 1, Path(filename).name)
    (tmp_path / 'log').mkdir()
    _plog(tmp_path / 'log', 'plog-10_original.log', text)
    out = tmp_path / 'report'
    monkeypatch.setattr(repro, 'parse_args', lambda: SimpleNamespace(
        p=str(dump.parent), d=None, out=str(out), t=30, op_timeout=None))
    _replay_artifacts(dump)
    _mock_replay_pipeline(repro, monkeypatch)
    monkeypatch.setattr(repro, '_map_original_pcs', lambda *args: {('0x1000', '0x1170'): (0x170, ('original.cpp', 8))})
    records = [] if pc_state == "missing" else [{
        'pc': 0x20, 'symbol': 'kernel', 'symbol_offset': 0x20, 'core_ids': [3],
        'core_type': 0, 'src': ('kernel.cpp', 12) if pc_state == "mapped" else None, 'inline_chain': [],
    }]
    monkeypatch.setattr(repro, '_locate_error_pcs', lambda *args: records)

    def run(command, **kwargs):
        stdout = "Reproduction PID: 42\nReproduction device: Ascend950PR\nerrcode:(161)\nchild trace"
        if timed_out:
            raise subprocess.TimeoutExpired(command, 30, output=stdout)
        return subprocess.CompletedProcess(command, 1, stdout, "")

    monkeypatch.setattr(repro.subprocess, 'run', run)
    assert repro.main() == (124 if timed_out else 0)
    report = (out / 'reproduction_report.txt').read_text(encoding='utf-8')
    assert 'child trace' in capsys.readouterr().out and 'child trace' not in report
    assert "复现结果" in report and "复现失败。" in report
    assert "检查矩阵结果写回地址（对应错误码 161）" in report
    assert "原始 ErrorPC" in report and "原始 plog 报错行" in report
    assert re.search(r"^原始 ErrorPC\s*:\s*original.cpp:8$", report, re.MULTILINE)
    assert "偏移 0x170" not in report
    assert ("从本报告的复现 ErrorPC 对应源码位置沿调用链定位" in report) == (pc_state == "mapped")
    if records:
        assert 'ErrorPC: 0x20  symbol=kernel+0x20' in caplog.text
        assert re.search(r"^复现 ErrorPC\s*:\s*Cube 核 3，偏移 0x20，符号 kernel\+0x20，", report, re.MULTILINE)
    else:
        assert "未采到可归属本次复现的 ErrorPC" in report and "0x20" not in report
    assert ('kernel.cpp:12' in caplog.text) == (pc_state == "mapped")
    assert ('kernel.cpp:12' in report) == (pc_state == "mapped")
    assert ("未解析到源码文件和行号" in report) == (pc_state == "unmapped")
    assert 'Reproduction PID' not in report and '退出码' not in report


def test_main_shows_replay_error_pc_status_when_not_reproduced(repro, tmp_path, monkeypatch):
    filename, text = _original_logs(code=95)
    dump = _dump(tmp_path / 'extra-info/data-dump', 1, Path(filename).name)
    (tmp_path / 'log').mkdir()
    _plog(tmp_path / 'log', 'plog-10_original.log', text)
    out = tmp_path / 'report'
    monkeypatch.setattr(repro, 'parse_args', lambda: SimpleNamespace(
        p=str(dump.parent), d=None, out=str(out), t=30, op_timeout=None))
    _replay_artifacts(dump)
    _mock_replay_pipeline(repro, monkeypatch)
    monkeypatch.setattr(repro, '_map_original_pcs', lambda *args: {('0x1000', '0x1170'): (0x170, ('original.cpp', 8))})
    assert repro.main() == 0
    report = (out / 'reproduction_report.txt').read_text(encoding='utf-8')
    original_section, replay_section = report.split('3、独立复现结果')
    assert re.search(r"^原始 ErrorPC\s*:\s*original.cpp:8$", original_section, re.MULTILINE)
    assert "未复现。" in replay_section
    assert re.search(r"^复现 ErrorPC\s*:\s*本次单算子复现正常结束，未采到复现 ErrorPC。$", replay_section, re.MULTILINE)


def test_matrix_case_always_runs_a_fresh_attempt(repro, tmp_path, monkeypatch):
    matrix_path = Path(__file__).resolve().parents[2] / "st/pypto_pro/frontend/aicore_error/test_reproduction_matrix.py"
    spec = importlib.util.spec_from_file_location("test_reproduction_matrix", matrix_path)
    matrix = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(matrix)
    selection, scenario = next(iter(matrix.cases()))
    monkeypatch.setattr(matrix, "stage_case", lambda *args: ([1], 1, 1, tmp_path / "entry"))
    monkeypatch.setattr(matrix, "tool_command", lambda *args: [sys.executable, "tool.py"])
    monkeypatch.setattr(matrix.tool, "_read_error_plogs", lambda *args: [])
    outcomes = iter([True, False])
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    def verify(work, scenario, first, target, completed, output):
        passed = next(outcomes)
        if not passed:
            raise AssertionError("controlled failure on the second attempt")
        return "复现成功", 4321, [161], ["507015"]

    monkeypatch.setattr(matrix.subprocess, "run", run)
    monkeypatch.setattr(matrix, "verify_execution", verify)
    first = matrix.run_case(tmp_path, {}, selection, scenario)
    second = matrix.run_case(tmp_path, {}, selection, scenario)
    assert first["passed"] is True and second["passed"] is False
    assert len(calls) == 2 and first["attempt"] != second["attempt"]
    state = json.loads((tmp_path / "cases" / first["name"] / "result.json").read_text())
    assert state["passed"] is False and state["attempt"] == second["attempt"]


def test_main_reports_actual_execution_error(repro, tmp_path, monkeypatch):
    filename, text = _original_logs()
    dump = _dump(tmp_path / "extra-info/data-dump", 1, Path(filename).name)
    _replay_artifacts(dump)
    logs = tmp_path / "log"
    logs.mkdir()
    _plog(logs, "plog-10_original.log", text)
    out = tmp_path / "report"
    monkeypatch.setattr(repro, "parse_args", lambda: SimpleNamespace(
        p=str(dump.parent), d=None, out=str(out), t=30, op_timeout=None))
    _mock_replay_pipeline(repro, monkeypatch)
    error = "RuntimeError: call_kernel launch setup failed: -1"
    monkeypatch.setattr(repro.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(
        command, 1, "Reproduction PID: 42\n", error))

    assert repro.main() == 1
    report = (out / "reproduction_report.txt").read_text(encoding="utf-8")
    result = report.split("独立复现结果", 1)[1].split("排查建议", 1)[0]
    assert "复现执行失败。" in result
    assert f"复现运行错误日志：\n[stderr]\n{error}" in result
    assert "复现 ErrorPC" not in result and "Reproduction PID" not in result
    assert "未采到可归属本次运行的 plog 报错行。" in result


def test_dump_selection_uses_aicore_error_time_before_dump_time(repro, tmp_path):
    _, later = _original_logs(device=1, kernel="filename_first")
    _, earlier = _original_logs(device=4, pid=20, tid=21, kernel="log_first")
    earlier = earlier.replace("10:00:00.100.000", "10:00:00.099.000")
    earlier = earlier.replace("10:00:00.101.001", "10:00:00.103.000").replace(
        "20261118100000101", "20261119100000101")
    root = tmp_path / "extra-info/data-dump"
    records, error_times = repro.collect_dump_records([("later.log", later), ("earlier.log", earlier)], root)
    path, first = repro._select_replay_dump(records, error_times, [], None)
    assert first == "4"
    assert path == root / "4/log_first.20261119100000101"


def test_dump_selection_rejects_reused_device_with_multiple_dump_processes(repro, tmp_path):
    _, older = _original_logs(device=4, pid=10, tid=11, kernel="older")
    _, newer = _original_logs(device=4, pid=20, tid=21, kernel="newer")
    _, independent = _original_logs(device=7, pid=30, tid=31, kernel="independent")
    logs = repro.parse_original_logs(iter((
        ("old.log", older),
        ("new.log", newer.replace("10:00:00.", "10:00:10.")),
        ("other.log", independent),
    )))
    root = tmp_path / "extra-info/data-dump"
    records, times = repro.collect_dump_records(logs, root)
    for device in (None, "4"):
        with pytest.raises(ValueError, match="multiple original dump processes for device 4"):
            repro._select_replay_dump(records, times, [], device)
    path, first = repro._select_replay_dump(records, times, [], "7")
    assert first.startswith("undetermined") and path.parent.name == "7"
    original = repro.collect_original_failures(logs, [str(path)])[str(path)]
    assert original["pid"] == "30"


def test_dump_selection_keeps_ge_log_paths(repro, tmp_path):
    _, text = _original_logs(device=7)
    text = text.replace("[tid:11]", "11 DumpNodeInfo:")
    records, _ = repro.collect_dump_records([("ge.log", text)], tmp_path)
    assert len(records) == 1
    assert records[0]["device"] == "7"
    assert records[0]["record"] == "ge.log:4"


@pytest.mark.parametrize('missing', ['logs', 'first-dump'])
def test_missing_selection_evidence_stops_before_replay(repro, tmp_path, monkeypatch, caplog, missing):
    root = tmp_path / 'extra-info/data-dump'
    _, first_log = _original_logs(device=4, kernel='missing')
    artifact = _dump(root, 7, 'later_call_kernel.so')
    if missing == 'first-dump':
        (tmp_path / 'log').mkdir()
        _plog(tmp_path / 'log', 'plog-10_original.log', first_log)
    out = tmp_path / 'report'
    monkeypatch.setattr(repro, 'parse_args', lambda: SimpleNamespace(
        p=str(artifact.parent), d=None, out=str(out), t=30, op_timeout=None))
    monkeypatch.setattr(repro, '_parse_dump_file', lambda *a: pytest.fail('Do not parse a different dump'))
    monkeypatch.setattr(repro.subprocess, 'run', lambda *a, **k: pytest.fail('No selected dump means no replay'))
    with pytest.raises(SystemExit) as exc:
        repro.main()
    assert exc.value.code == 1
    assert not (out / 'reproduction_report.txt').exists()
    expected = 'No dump files' if missing == 'logs' else 'Missing required replay files'
    assert expected in caplog.text

def _unanchored_logs(device=7, pid=20, tid=21, kernel="kernel"):
    name = f"{kernel}.20261118100000999"
    anchor = (f"[ERROR] IDEDD({pid},python):2026-11-18-10:00:00.102.000 [dump.cc:1][tid:{tid}] "
              f"dump exception to file,file: /wk/extra-info/data-dump/{device}/{name}")
    return f"/wk/extra-info/data-dump/{device}/{name}", anchor


def _replay_artifacts(dump):
    kernel = dump.name.split(".", 1)[0]
    header = b"type=input; index=0; shape=[1]; format=ND; dtype=DT_FLOAT; address=0x1000; size=4 bytes"
    dump.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
    (dump.parent / f"{kernel}_call_kernel.so").touch()
    (dump.parent / "call_kernel.cpp").write_text(
        'extern "C" int64_t call_kernel(uint32_t blockDim, void* stream, uint8_t* src);')
    (dump.parent / f"{kernel}_launch_args.json").write_text(json.dumps({
        "kernel_name": kernel, "block_dim": 4, "abi": [{"name": "src", "kind": "ptr", "addr": 0x1000}],
    }))


def _mock_replay_pipeline(repro, monkeypatch):
    monkeypatch.setattr(repro, "_map_original_pcs", lambda *a, **k: {})
    monkeypatch.setattr(repro, "_locate_error_pcs", lambda *a, **k: [])
    monkeypatch.setattr(repro.subprocess, "run", lambda command, **k:
                        subprocess.CompletedProcess(command, 0, repro._REPLAY_PASS, ""))


@pytest.mark.parametrize(("comparison", "status"), [
    ("passed", "单提交模式下以相同输入重新执行，算子正常执行完成"),
    ("failed", "单提交模式下以相同输入重新执行，算子故障依旧复现"),
    ("failed_no_pc", "单提交模式下以相同输入重新执行，算子故障依旧复现"),
    ("sc_other_error", "单提交模式下以相同输入重新执行，算子报其他设备异常（507015）"),
    ("sc_run_error", "单提交模式下对照进程运行出错，未采到设备异常证据"),
    ("mismatch_sc_passed", "单提交模式下以相同输入重新执行，算子正常执行完成"),
    ("not_reproduced", "单提交模式下以相同输入重新执行，算子正常执行完成"),
    ("not_executed", "未执行（驱动拒绝开启 singlecommit）"),
    ("ordinary_wait", "未执行（首次复现进程已达到工具等待时限，无法进行对照）"),
    ("unverified", ""),
])
def test_main_keeps_singlecommit_guidance_in_final_report(repro, tmp_path, monkeypatch, comparison, status):
    code = 161 if comparison == "passed" else 0
    replay_code = 507015 if comparison == "mismatch_sc_passed" else 507034
    filename, text = _original_logs(code=code)
    if comparison != "unverified":
        text += "\n[ERROR] RUNTIME(10,python):2026-11-18-10:00:00.102.000 [api.cc:1]11 Sync:ErrCode=507034"
    dump = _dump(tmp_path / "extra-info/data-dump", 1, Path(filename).name)
    _replay_artifacts(dump)
    logs = tmp_path / "log"
    logs.mkdir()
    _plog(logs, "plog-10_original.log", text)
    out = tmp_path / "report"
    monkeypatch.setattr(repro, "parse_args", lambda: SimpleNamespace(
        p=str(dump.parent), d=None, out=str(out), t=30, op_timeout=None))
    _mock_replay_pipeline(repro, monkeypatch)

    def run(command, **kwargs):
        output = f"Reproduction PID: 42\nget short_soc_version:Ascend950\nerrcode:({code}) ErrCode={replay_code}\n"
        if comparison == "not_reproduced":
            output = f"Reproduction PID: 42\nget short_soc_version:Ascend950\n{repro._REPLAY_PASS}\n"
            return subprocess.CompletedProcess(command, 0, output, "")
        if comparison == "ordinary_wait":
            raise subprocess.TimeoutExpired(command, 30, output=output)
        return subprocess.CompletedProcess(command, 1, output, "")

    failed = comparison in ("failed", "failed_no_pc")
    has_detail = comparison not in ("unverified", "ordinary_wait")
    diagnostic_log = "msnpureport diagnostic output"
    sc_log_dir = out / "log"
    sc_log_dir.mkdir(parents=True, exist_ok=True)

    def diagnose(*args):
        assert has_detail
        sc_output = "Reproduction PID: 43\nget short_soc_version:Ascend950\n"
        if comparison in ("failed", "failed_no_pc"):
            sc_output += "errcode:(0) ErrCode=507034\n"
            _plog(sc_log_dir, "plog-43_singlecommit.log",
                  "[ERROR] RUNTIME(43,python):2026-11-18-10:00:00.202.000 [api.cc:1]11 Sync:ErrCode=507034\n")
        elif comparison == "sc_other_error":
            sc_output += "errcode:(161) ErrCode=507015\n"
            _plog(sc_log_dir, "plog-43_singlecommit.log",
                  "[ERROR] RUNTIME(43,python):2026-11-18-10:00:00.202.000 [api.cc:1]11 Sync:ErrCode=507015\n")
        elif comparison == "sc_run_error":
            sc_output += "[stderr]\nRuntimeError: matrix controlled host failure after healthy NPU launch\n"
        return {"executed": comparison != "not_executed",
                "passed": comparison in ("passed", "mismatch_sc_passed", "not_reproduced"),
                "reason": "驱动拒绝开启 singlecommit" if comparison == "not_executed" else "",
                "sc_work": str(out), "sc_start": 0, "output": sc_output, "log": diagnostic_log}

    def locate(*args):
        pid = args[-1]
        if comparison == "failed" or (comparison == "passed" and pid == 42):
            return [{"pc": 0x170, "symbol": "kernel", "symbol_offset": 0x170,
                     "core_ids": [0], "core_type": 1, "src": ("kernel.cpp", 12)}]
        return []

    monkeypatch.setattr(repro.subprocess, "run", run)
    monkeypatch.setattr(repro, "run_singlecommit_diagnosis", diagnose)
    monkeypatch.setattr(repro, "_locate_error_pcs", locate)
    assert repro.main() == (124 if comparison == "ordinary_wait" else 0)
    final = (out / "reproduction_report.txt").read_text(encoding="utf-8")
    before, guidance = final.split("4、排查建议", 1)
    timeout_conclusion = "算子自身必然超时的缺陷"
    assert "根据 Singlecommit 对照结果确定排查方向" not in before and diagnostic_log not in final
    assert ("根据 Singlecommit 对照结果确定排查方向" in guidance) == bool(status)
    assert ("对照明细：reproduction_report--singlecommit.txt" in guidance) == has_detail
    assert ("故障与多核并发时的执行先后顺序有关" in guidance) == (comparison == "passed")
    assert ("auto_mutex=True" in guidance) == (comparison in ("passed", "not_reproduced"))
    assert ("可能与原始运行环境有关" in guidance) == (comparison == "not_reproduced")
    assert ("核对单独复现的输入与执行条件" in guidance) == (comparison == "not_reproduced")
    assert (timeout_conclusion in guidance) == failed
    assert ("死循环" in guidance) == failed
    assert ("报了其他设备异常" in guidance) == (comparison == "sc_other_error")
    assert ("对照进程运行出错" in guidance) == (comparison == "sc_run_error")
    assert ("请按下文单算子复现的建议排查" in guidance) == (comparison == "mismatch_sc_passed")
    assert ("根据 ErrorPC 找到算子卡住的位置" in guidance) == (comparison in ("passed", "failed"))
    assert ("上方对照明细中的对照 ErrorPC" in guidance) == (comparison == "failed")
    if comparison == "mismatch_sc_passed":
        assert "核对 AI Core 路径的访存参数（507015）" in guidance or "检查矩阵结果写回地址" in guidance
    if status:
        assert f"对照结果：{status}。" in guidance
        assert "设置 sanitizer=True" in guidance and "用 Sanitizer 检查实际访存范围" not in guidance
        if comparison in ("not_reproduced", "mismatch_sc_passed"):
            second = "核对单独复现的输入与执行条件" if comparison == "not_reproduced" else "核对 AI Core 路径的访存参数"
            assert guidance.index("根据 Singlecommit 对照结果确定排查方向") < guidance.index(second)
        else:
            assert guidance.index("根据 Singlecommit 对照结果确定排查方向") < guidance.index("排查 Vector 路径执行超时")
        assert guidance.rindex("开启 Sanitizer 补充检测") > guidance.index("根据 Singlecommit 对照结果确定排查方向")
        if comparison in ("passed", "failed"):
            assert guidance.index("对照结果：") < guidance.index("根据 ErrorPC 找到算子卡住的位置")
            assert guidance.index("根据 ErrorPC 找到算子卡住的位置") < guidance.index("开启 Sanitizer 补充检测")
    else:
        assert "开启 Sanitizer 补充检测" in guidance
    detail = out / "reproduction_report--singlecommit.txt"
    assert detail.is_file() == has_detail
    if has_detail:
        content = detail.read_text(encoding="utf-8")
        assert f"对照结果：{status}。" in content and diagnostic_log in content
        assert "排查建议" not in content and "基本信息" not in content


def _multi_device_site(repro, tmp_path, monkeypatch, device_arg):
    (tmp_path / 'log').mkdir()
    dump_anchored, anchored = _original_logs(device=1, kernel='anchored')
    dump_unanchored, unanchored = _unanchored_logs(device=7, pid=20, tid=21, kernel='unanchored')
    _plog(tmp_path / 'log', 'plog-10_original.log', anchored)
    _plog(tmp_path / 'log', 'plog-20_original.log', unanchored, timestamp=101)
    _dump(tmp_path / 'extra-info/data-dump', 1, Path(dump_anchored).name)
    _replay_artifacts(_dump(tmp_path / 'extra-info/data-dump', 7, Path(dump_unanchored).name))
    out = tmp_path / 'report'
    monkeypatch.setattr(repro, 'parse_args', lambda: SimpleNamespace(
        p=str(tmp_path / 'extra-info/data-dump'), d=device_arg, out=str(out), t=30, op_timeout=None))
    return out


def test_multi_device_missing_anchor_requires_explicit_device(repro, tmp_path, monkeypatch, caplog):
    out = _multi_device_site(repro, tmp_path, monkeypatch, None)
    monkeypatch.setattr(repro, '_parse_dump_file', lambda *a: pytest.fail('Undetermined card must not replay'))
    with pytest.raises(SystemExit) as exc:
        repro.main()
    assert exc.value.code == 1
    assert not (out / 'reproduction_report.txt').exists()
    assert 'Cannot determine the first erroring device' in caplog.text
    assert 'plog has no AICore Error time for device 7' in caplog.text and 'Use -d' in caplog.text

def test_multi_device_missing_anchor_explicit_device_discloses(repro, tmp_path, monkeypatch):
    out = _multi_device_site(repro, tmp_path, monkeypatch, '7')
    _mock_replay_pipeline(repro, monkeypatch)
    repro.main()
    report = (out / 'reproduction_report.txt').read_text()
    assert 'undetermined (plog has no AICore Error time for device 7)' in report
    assert re.search(r'^选卡方式\s*:\s*通过 -d 指定 7 号卡$', report, re.MULTILINE)
    assert re.search(r"^复现结果\s*:\s*未复现。$", report, re.MULTILINE)


def test_single_device_without_anchor_selects_directly(repro, tmp_path, monkeypatch):
    (tmp_path / 'log').mkdir()
    dump, unanchored = _unanchored_logs(device=4, pid=10, tid=11, kernel='kernel')
    _plog(tmp_path / 'log', 'plog-10_original.log', unanchored)
    _replay_artifacts(_dump(tmp_path / 'extra-info/data-dump', 4, Path(dump).name))
    out = tmp_path / 'report'
    monkeypatch.setattr(repro, 'parse_args', lambda: SimpleNamespace(
        p=str(tmp_path / 'extra-info/data-dump'), d=None, out=str(out), t=30, op_timeout=None))
    _mock_replay_pipeline(repro, monkeypatch)
    repro.main()
    report = (out / 'reproduction_report.txt').read_text()
    assert re.search(r'^首张报错卡\s*:\s*4$', report, re.MULTILINE)
    assert 'not proven' not in report and 'Insufficient evidence' not in report


@pytest.mark.parametrize('partial_plog', [False, True])
@pytest.mark.parametrize('device_arg', [None, '7'])
def test_scan_fallback_multi_device_policy(repro, tmp_path, monkeypatch, caplog, device_arg, partial_plog):
    root = tmp_path / 'extra-info/data-dump'
    _dump(root, 4, 'kernel.20261118100000101')
    _replay_artifacts(_dump(root, 7, 'other.20261118100000999'))
    if partial_plog:
        _, original = _original_logs(device=4)
        (tmp_path / 'log').mkdir()
        _plog(tmp_path / 'log', 'plog-10_original.log', original)
    out = tmp_path / 'report'
    monkeypatch.setattr(repro, 'parse_args', lambda: SimpleNamespace(
        p=str(root / '4'), d=device_arg, out=str(out), t=30, op_timeout=None))
    _mock_replay_pipeline(repro, monkeypatch)
    if device_arg is None:
        with pytest.raises(SystemExit) as exc:
            repro.main()
        assert exc.value.code == 1
        assert not (out / 'reproduction_report.txt').exists()
        missing = '7' if partial_plog else '4, 7'
        assert f'plog has no AICore Error time for device {missing}' in caplog.text
    else:
        assert repro.main() == 0
        report = (out / 'reproduction_report.txt').read_text()
        assert 'undetermined (plog has no AICore Error time' in report
        assert re.search(r'^选卡方式\s*:\s*通过 -d 指定 7 号卡$', report, re.MULTILINE)


def test_numeric_work_root_finds_current_dump(repro, tmp_path, monkeypatch):
    work = tmp_path / '20261124'
    root = work / 'extra-info/data-dump'
    _dump(root, 3, 'debug.txt')
    dump = _dump(root, 4, 'kernel.22.7.0.0.20261124173415045')
    monkeypatch.setattr(repro, 'parse_args', lambda: SimpleNamespace(
        p=str(work), d=None, out=str(tmp_path / 'report'), t=30, op_timeout=None))
    _replay_artifacts(dump)
    _mock_replay_pipeline(repro, monkeypatch)
    assert repro.main() == 0
    report = (tmp_path / 'report/reproduction_report.txt').read_text(encoding='utf-8')
    assert str(dump) in report
    assert re.search(r'^首张报错卡\s*:\s*4$', report, re.MULTILINE)


def test_scan_fallback_single_device_drops_order_unknown(repro, tmp_path, monkeypatch):
    root = tmp_path / 'extra-info/data-dump'
    dump = _dump(root, 4, 'kernel.20261118100000101')
    _replay_artifacts(dump)
    out = tmp_path / 'report'
    monkeypatch.setattr(repro, 'parse_args', lambda: SimpleNamespace(
        p=str(dump.parent), d=None, out=str(out), t=30, op_timeout=None))
    _mock_replay_pipeline(repro, monkeypatch)
    repro.main()
    report = (out / 'reproduction_report.txt').read_text()
    assert re.search(r'^选卡方式\s*:\s*自动选择 4 号卡$', report, re.MULTILINE)
    assert 'order unknown' not in report
    assert re.search(r'^首张报错卡\s*:\s*4$', report, re.MULTILINE)


def test_original_evidence_preserves_runtime_log_source(repro):
    dump, original_text = _original_logs()
    runtime = ('[ERROR] RUNTIME(10,python):2026-11-18-10:00:00.102.000 '
               '[api.cc:1]11 ApiError:ErrCode=507015')
    repeated = runtime.replace('00.102.000', '00.103.000')
    foreign = runtime.replace('(10,python)', '(20,python)').replace('507015', '507034')
    logs = ('original.log', '\n'.join((original_text, runtime, repeated, foreign)))
    original = repro.collect_original_failures([logs], [dump])[dump]
    report = repro.format_original_failure(original, repro.original_error_evidence(original))
    assert [item["source"] for item in original["runtime_records"]] == ["original.log:5", "original.log:6"]
    assert runtime in report and repeated not in report
    assert "507015" in report and "507034" not in report
    assert "original.log" not in report and "PID=" not in report
    assert "日志设备标识" not in report


def test_plog_report_groups_repeated_core_faults_only_for_same_event(repro):
    _, text = _original_logs()
    first = next(line for line in text.splitlines() if "dump info:" in line)
    repeated = re.sub(r"core id is \d+", "core id is 31", first)
    assert first != repeated
    different_pc = re.sub(r"current: 0x[\da-fA-F]+", "current: 0x2000", repeated)
    different_code = repeated.replace("161", "95")
    different_event = re.sub(r"serial number is \d+", "serial number is 99", repeated)
    distinct = [first, different_pc, different_code, different_event]
    formatted = repro.format_plog_errors("复现", [first, repeated, *distinct[1:]])
    assert formatted.splitlines()[2:] == distinct


@pytest.mark.parametrize('multicard', [False, True])
def test_main_shows_attributed_plog_evidence(repro, tmp_path, monkeypatch, plog_roots, multicard):
    filename, original_text = _original_logs()
    dump = _dump(tmp_path/'extra-info/data-dump', 1, Path(filename).name)
    _replay_artifacts(dump)
    logs = tmp_path/'log'
    logs.mkdir()
    _plog(logs, 'plog-10_original.log', original_text)
    if multicard:
        filename, other = _original_logs(device=5, pid=20, tid=21, code=95)
        _dump(tmp_path/'extra-info/data-dump', 5, Path(filename).name)
        _plog(logs, 'plog-20_original.log', other.replace('10:00:00.100.000', '10:00:00.100.500'))
    out = tmp_path/'report'
    monkeypatch.setattr(repro, 'parse_args', lambda: SimpleNamespace(
        p=str(dump.parent), d=None, out=str(out), t=30, op_timeout=None))
    _mock_replay_pipeline(repro, monkeypatch)
    monkeypatch.setattr(repro.time, 'time', lambda: 100)
    monkeypatch.setattr(repro, 'codegen_test_script', lambda *a, **k: None)
    parse_dump = repro._parse_dump_file

    def parse_with_output(path, launch_meta=None):
        kernel, tensors = parse_dump(path, launch_meta)
        if multicard:
            tensors.append(repro.TensorInfo(0x2000, 4, "float32", (1,), "output", 0))
        return kernel, tensors

    monkeypatch.setattr(repro, '_parse_dump_file', parse_with_output)
    monkeypatch.setattr(repro, '_map_original_pcs', lambda *a: {})
    monkeypatch.setattr(repro, '_locate_error_pcs', lambda *a: [])
    code_line = 'error code = 161, dump info: pc start: 0x1000, current: 0x1170'
    runtime = ('[ERROR] RUNTIME(42,python):2026-11-18-10:00:00.102.000 '
               '[api.cc:1]42 ApiError:ErrCode=507015')
    repeated = runtime.replace('00.102.000', '00.103.000')
    other_api = repeated.replace('ApiError', 'OtherApiError')

    def run(command, **kwargs):
        replay_plog = '\n'.join(('unrelated trace', code_line, 'errcode:(161)', runtime, repeated, other_api))
        _plog(logs, 'plog-42_current.log', replay_plog, timestamp=101)
        _plog(logs, 'plog-43_other.log', 'errcode:(263)', timestamp=101)
        _plog(logs, 'plog-42_old.log', 'errcode:(354)', timestamp=1)
        stdout = 'Reproduction PID: 42\nReproduction device: Ascend950PR\nchild trace'
        return subprocess.CompletedProcess(command, 1, stdout, 'error code is 507015')

    monkeypatch.setattr(repro.subprocess, 'run', run)
    assert repro.main() == 0
    report = (out/'reproduction_report.txt').read_text(encoding='utf-8')
    assert re.findall(r"^\*+\d+、([^*]+)\*+$", report, re.MULTILINE) == [
        "基本信息", "原始故障证据", "独立复现结果", "排查建议",
    ]
    basic_info = report.split("原始故障证据", 1)[0]
    fields = [line.split(":", 1)[0].strip() for line in basic_info.splitlines() if ":" in line]
    assert fields == [
        "选卡方式", "核函数名称", "首张报错卡", "复现设备编号", "复现卡 dump-data 根目录",
        "复现执行库", "异常数据文件", "复现张量数量",
    ]
    assert re.search(r"^复现张量数量 *: \d+\n  张量\[0\] 角色=输入 地址=0x1000", basic_info, re.MULTILINE)
    assert ("张量[0] 角色=输出 地址=0x2000 字节数=4 数据类型=float32 形状=(1,)" in basic_info) == multicard
    assert ("dump信息中没有输出张量信息" in basic_info) != multicard
    original = report.split("原始故障证据", 1)[1].split("独立复现结果", 1)[0]
    replay = report.split("独立复现结果", 1)[1].split("排查建议", 1)[0]
    assert re.search(r"^Runtime 返回码\s*:\s*未采到。$", original, re.MULTILINE)
    assert re.search(r"^Runtime 返回码\s*:\s*507015", replay, re.MULTILINE)
    assert "原始 plog 报错行：\n[ERROR]" in original
    assert f"复现 plog 报错行：\n{code_line}\nerrcode:(161)" in replay
    assert runtime in replay and repeated not in replay and other_api in replay
    assert "错误码对比：Runtime 返回码：原始未采到，复现 507015；设备错误位：原始 161，复现 161" in replay
    for detail in ("plog-42_current.log", "plog-10_original.log", "PID=", "Reproduction PID",
                   "文件路径:行号", "child trace", "unrelated trace", "errcode:(263)", "errcode:(354)"):
        assert detail not in report
    assert 'ORDERING LIMITS' not in report


def test_aicore_error_without_dump_path_still_identifies_logical_device(repro, tmp_path):
    _, text = _original_logs(device=7)
    text = text.split("[ERROR] IDEDD")[0].replace("chipId:7", "chipId:0")
    records, error_times = repro.collect_dump_records([("original.log", text)], tmp_path)
    assert records == []
    assert error_times == {"7": "2026-11-18-10:00:00.100.000"}


def test_tied_first_error_does_not_use_dump_time(repro, tmp_path):
    cards = {"1": "2026-11-18-10:00:00.100.000", "4": "2026-11-18-10:00:00.100.000"}
    with pytest.raises(ValueError, match="same AICore Error time.*1, 4"):
        repro._select_replay_dump([], cards, [], None)


def test_dump_log_attributes_error_when_task_line_is_absent(repro, tmp_path):
    filename, text = _original_logs(device=7)
    text = "\n".join(line for line in text.splitlines() if "AI Core kernel execution failed" not in line)
    records, error_times = repro.collect_dump_records([("original.log", text)], tmp_path)
    assert error_times == {"7": "2026-11-18-10:00:00.100.000"}
    assert records[0]["path"] == str(tmp_path / "7" / Path(filename).name)
    assert records[0]["error_ts"] == error_times["7"]


def test_unlinked_same_device_dumps_are_ambiguous(repro, tmp_path):
    first = _dump(tmp_path, 4, "kernel.20261124173415045")
    second = _dump(tmp_path, 4, "other.20261124173415046")
    _replay_artifacts(second)
    with pytest.raises(ValueError, match="Ambiguous dump for device 4") as exc:
        repro._select_replay_dump([], {}, repro._scan_dump_directory(tmp_path), None)
    assert str(first) in str(exc.value) and str(second) in str(exc.value)


@pytest.mark.parametrize("requested_device", [None, "4", "7"])
def test_missing_first_dump_does_not_change_replay_target(repro, tmp_path, monkeypatch, caplog, requested_device):
    root = tmp_path / "extra-info/data-dump"
    first_file, first_log = _original_logs(device=4, kernel="first")
    later_file, later_log = _original_logs(device=7, pid=20, tid=21, kernel="later")
    later_log = later_log.replace("10:00:00.100.000", "10:00:00.100.500")
    _replay_artifacts(_dump(root, 4, "alternate.20261124173415046"))
    later_dump = _dump(root, 7, Path(later_file).name)
    _replay_artifacts(later_dump)
    logs = tmp_path / "log"
    logs.mkdir()
    _plog(logs, "plog-10_first.log", first_log)
    _plog(logs, "plog-20_later.log", later_log)
    out = tmp_path / "report"
    monkeypatch.setattr(repro, "parse_args", lambda: SimpleNamespace(
        p=str(root), d=requested_device, out=str(out), t=30, op_timeout=None))
    _mock_replay_pipeline(repro, monkeypatch)

    if requested_device == "7":
        assert repro.main() == 0
        report = (out / "reproduction_report.txt").read_text()
        assert str(later_dump) in report
        assert re.search(r"^首张报错卡\s*:\s*4$", report, re.MULTILINE)
    else:
        with pytest.raises(SystemExit) as exc:
            repro.main()
        assert exc.value.code == 1
        assert str(root / "4" / Path(first_file).name) in caplog.text
        assert not (out / "reproduction_report.txt").exists()
