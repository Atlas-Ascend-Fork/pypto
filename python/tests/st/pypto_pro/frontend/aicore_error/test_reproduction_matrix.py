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

"""Run ten representative AICore reproduction cases with real captures from three cards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools/scripts"))
from aicore_error_advice.evidence import _ERROR, _runtime_error_codes  # noqa: E402
import debug_aicore_error_pro_repro as tool  # noqa: E402

_CODES = {
    "cube-error": ([161], ["507015"]),
    "cube-timeout": ([], ["507014"]),
    "vector-timeout": ([], ["507034"]),
}
_RESULTS = {
    "reproduced": "复现成功",
    "reproduced_unverified": "无法确认是否复现",
    "code_mismatch": "复现失败",
    "not_reproduced": "未复现",
    "execution_failed": "复现执行失败",
    "preflight_rejected": "启动前拒绝",
}


@dataclass(frozen=True)
class Selection:
    name: str
    entry: int
    explicit: Optional[int]
    single: bool = False
    missing_time: bool = False


@dataclass(frozen=True)
class Scenario:
    name: str
    original: str
    replay: str
    expected: str
    runtime_missing: bool = False
    missing_metadata: bool = False


def cases():
    single_auto = Selection("single-auto", 0, None, single=True)
    single_explicit = Selection("single-explicit", 1, 1, single=True)
    cube_match = Scenario("cube-error-match", "cube-error", "cube-error", "reproduced")

    yield single_auto, cube_match
    yield single_explicit, Scenario("vector-timeout-match", "vector-timeout", "vector-timeout", "reproduced")
    yield Selection("multi-auto-last", 2, None), cube_match
    yield Selection("multi-explicit-middle", 0, 1), Scenario(
        "cube-error-missing-runtime", "cube-error", "cube-error", "reproduced_unverified", runtime_missing=True)
    yield Selection("multi-explicit-last", 0, 2), Scenario(
        "vector-timeout-to-cube-timeout", "vector-timeout", "cube-timeout", "code_mismatch")
    yield single_auto, Scenario("cube-error-no-device-error", "cube-error", "healthy", "not_reproduced")
    yield single_explicit, Scenario("vector-timeout-host-failure", "vector-timeout", "host-failure", "execution_failed")
    yield Selection("multi-auto-missing-time", 2, None, missing_time=True), Scenario(
        "cube-error", "cube-error", "cube-error", "preflight_rejected")
    yield Selection("multi-explicit-first", 2, 0), Scenario(
        "cube-error-missing-launch-metadata", "cube-error", "cube-error", "preflight_rejected", missing_metadata=True)
    yield Selection("multi-explicit-missing-time", 0, 2, missing_time=True), cube_match


@dataclass(frozen=True)
class Seed:
    card: int
    root: Path
    dump: Path
    error_time: str


def read_seed(root, card, fault):
    source = root / str(card) / fault
    assert (source / "trigger.exit").read_text().strip() == "0", source
    directory = source / "extra-info/data-dump"
    dumps = tool._scan_dump_directory(directory)
    assert len(dumps) == 1 and dumps[0].parent.name == str(card), dumps
    logs = tool.parse_original_logs(tool._read_error_plogs(str(source), 0, None))
    _, times = tool.collect_dump_records(logs, directory)
    dump = str(dumps[0])
    original = tool.collect_original_failures(logs, [dump])[dump]
    evidence = tool.original_error_evidence(original)
    assert evidence is not None and (evidence.codes, evidence.runtime_codes) == _CODES[fault], (source, evidence)
    assert times[str(card)], (source, times)
    return Seed(card, source, dumps[0], times[str(card)])


def ordered_seeds(seeds, fault):
    ordered = sorted(seeds[fault], key=lambda seed: seed.error_time)
    assert len({seed.error_time for seed in ordered}) == 3, ordered
    return ordered


def stage_case(work, seeds, selection, scenario):
    ordered = ordered_seeds(seeds, scenario.original)
    chosen = ordered[selection.explicit if selection.explicit is not None else 0]
    present = [chosen] if selection.single else ordered
    entry = chosen if selection.single else ordered[selection.entry]
    dump_root = work / "extra-info/data-dump"
    target_dump = dump_root / str(chosen.card) / chosen.dump.name
    for seed in present:
        shutil.copytree(seed.dump.parent, dump_root / str(seed.card))
        for log in (seed.root / "log").rglob("plog-*"):
            target = work / log.relative_to(seed.root)
            target.parent.mkdir(parents=True, exist_ok=True)
            text = log.read_text(errors="replace")
            if selection.missing_time and seed == ordered[1]:
                text = "".join(line for line in text.splitlines(keepends=True)
                               if not ("dump info:" in line and _ERROR.search(line)))
            if scenario.runtime_missing and seed == chosen:
                text = "".join(line for line in text.splitlines(keepends=True) if not _runtime_error_codes(line))
            target.write_text(text)
    if scenario.missing_metadata:
        kernel = target_dump.name.split(".", 1)[0]
        target_dump.with_name(f"{kernel}_launch_args.json").unlink()
    first = None if selection.missing_time else (chosen.card if selection.single else ordered[0].card)
    return [seed.card for seed in present], first, chosen.card, dump_root / str(entry.card)


def controlled_replay(variant, alternate):
    codegen = tool.codegen_test_script
    if alternate != "-":
        replay_inputs = tool._prepare_replay(Path(alternate))
        tool._prepare_replay = lambda _: replay_inputs

    def prepare(library, kernel, dump, tensors, device, script, **kwargs):
        if alternate != "-":
            codegen(library, kernel, alternate, tensors, device, script, **kwargs)
            return
        actions = {
            "healthy": f"print({tool._REPLAY_PASS!r}, flush=True)",
            "host-failure": 'raise RuntimeError("matrix controlled host failure after healthy NPU launch")',
        }
        Path(script).write_text(f"""import os
import torch
import torch_npu
device = torch.device("npu:{device}")
torch.npu.set_device(device)
print(f"Reproduction PID: {{os.getpid()}}", flush=True)
print(f"Reproduction device: {{torch.npu.get_device_name(device)}}", flush=True)
x = torch.ones(16, dtype=torch.int32, device=device)
y = x + 2
torch.npu.synchronize()
assert y.cpu().tolist() == [3] * 16
print("MATRIX NPU OP OK npu:{device}", flush=True)
{actions[variant]}
""")

    tool.codegen_test_script = prepare


def tool_command(selection, scenario, work, entry, target, seeds):
    command = [sys.executable, str(tool.__file__)]
    if scenario.replay != scenario.original and scenario.expected != "preflight_rejected":
        alternate = "-"
        if scenario.replay in _CODES:
            seed = next(seed for seed in seeds[scenario.replay] if seed.card == target)
            directory = work / "alternate-replay"
            shutil.copytree(seed.dump.parent, directory)
            alternate = str(directory / seed.dump.name)
        command = [sys.executable, str(Path(__file__).resolve()), "_replay", scenario.replay, alternate]
    command.extend(("-p", str(entry), "-out", str(work / "tool"), "--op-timeout", "5", "-t", "85"))
    if selection.explicit is not None:
        command.extend(("-d", str(target)))
    return command


def verify_execution(work, scenario, first, target, completed, output):
    report = work / "tool/reproduction_report.txt"
    match = re.search(r"^Reproduction result: (\w+)$", output, re.M)
    pid = tool._reproduction_pid(output)
    if scenario.expected == "preflight_rejected":
        if scenario.missing_metadata:
            error, detail = "Missing required replay files", "_launch_args.json"
        else:
            error, detail = "Cannot determine the first erroring device", "plog has no AICore Error time"
        assert detail in output, detail
        assert completed.returncode == 1 and error in output, (completed.returncode, error)
        assert not report.exists() and match is None and pid is None
        return "启动前拒绝", None, [], []

    assert match and match[1] == scenario.expected and report.is_file(), (match, completed.returncode)
    expected_exit = int(scenario.expected == "execution_failed")
    assert completed.returncode == expected_exit and pid is not None, (completed.returncode, pid)
    text = report.read_text()
    assert re.search(rf"^复现设备编号\s*:\s*{target}$", text, re.M)
    if first is None:
        assert re.search(r"^首张报错卡\s*:\s*undetermined ", text, re.M)
    else:
        assert re.search(rf"^首张报错卡\s*:\s*{first}$", text, re.M)
    assert re.search(rf"^复现结果\s*:\s*{_RESULTS[scenario.expected]}。$", text, re.M)
    assert "日志设备标识" not in text and "文件路径:行号" not in text
    logs = "\n".join(body for _, body in tool._read_error_plogs(str(work), 0, pid))
    evidence = tool.error_evidence(output + "\n" + logs)
    if scenario.replay in _CODES:
        assert (evidence.codes, evidence.runtime_codes) == _CODES[scenario.replay], evidence
        assert re.search(rf"(?:device_id=|Device:){target}\b", logs + "\n" + output), target
        assert "Launching kernel with block_dim" in output
    else:
        assert not evidence.raw and not evidence.runtime_codes, evidence
        assert f"MATRIX NPU OP OK npu:{target}" in output, "healthy control did not finish on the selected NPU"
    diagnosed = work / "tool/reproduction_report--singlecommit.txt"
    diagnosis_expected = scenario.original.endswith("timeout") and scenario.expected != "execution_failed"
    assert diagnosed.is_file() == diagnosis_expected
    return match[1], pid, evidence.codes, evidence.runtime_codes


def run_case(root, seeds, selection, scenario):
    name = f"{selection.name}--{scenario.name}"
    directory = root / "cases" / name
    directory.mkdir(parents=True, exist_ok=True)
    state = directory / "result.json"
    work = Path(tempfile.mkdtemp(prefix="attempt-", dir=directory))
    cards, first, target, entry = stage_case(work, seeds, selection, scenario)
    command = tool_command(selection, scenario, work, entry, target, seeds)
    environment = dict(os.environ, ASCEND_WORK_PATH=str(work), TILE_FWK_DEVICE_ID=str(target))
    environment.pop("NPU_COLLECT_PATH", None)
    notes = []
    if scenario.runtime_missing:
        notes.append("在原始日志副本中删除 Runtime 返回码行，保留设备异常和 dump 关联。")
    if selection.missing_time:
        notes.append("从一张非目标卡的原始日志副本移除设备报错时间。")
    if scenario.missing_metadata:
        notes.append("从目标卡的测试副本移除启动参数 JSON。")
    if scenario.replay != scenario.original:
        notes.append(f"测试入口替换选中卡的复现载荷，实际在目标卡执行 {scenario.replay}。")
    notes = notes or ["直接使用真实 dump 和工具生成的复现载荷。"]
    observed, pid, bits, runtime = "验证未完成", None, [], []
    error = ""
    try:
        completed = subprocess.run(command, env=environment, cwd=work, timeout=220, capture_output=True, text=True)
        output = completed.stdout + "\n" + completed.stderr
        (work / "tool.log").write_text(output)
        observed, pid, bits, runtime = verify_execution(work, scenario, first, target, completed, output)
    except (AssertionError, OSError, subprocess.SubprocessError) as exc:
        error = str(exc) or type(exc).__name__
    diagnosis = work / "tool/reproduction_report--singlecommit.txt"
    diagnostic = ""
    if diagnosis.is_file():
        diagnostic = next((line for line in diagnosis.read_text().splitlines() if line.startswith("对照结果")), "")
    result = {
        "name": name, "passed": not error, "expected": scenario.expected, "observed": observed,
        "cards": cards, "first": first, "replay_device": target if pid else None, "runtime": runtime,
        "bits": bits, "singlecommit": diagnostic, "attempt": work.name,
    }
    lines = [
        f"# {name}", "",
        f"检测结论 **{'通过' if not error else '失败'}**", "",
        f"- 原始现场设备编号 {', '.join(map(str, cards))}",
        f"- 入口设备编号 {entry.name}",
        f"- 首张报错卡 {first if first is not None else '无法确定'}",
        f"- 实际复现设备编号 {target if pid else '未确认启动'}",
        f"- 原始设备故障 {scenario.original}",
        f"- 预期 {_RESULTS[scenario.expected]}",
        f"- 实际 {_RESULTS.get(observed, observed)}",
        f"- 复现设备错误位 {bits or '无'}",
        f"- 复现 Runtime 返回码 {runtime or '无'}",
    ]
    if diagnostic:
        lines.append(f"- {diagnostic}")
    lines += ["", "## 测试输入", "", *(f"- {note}" for note in notes)]
    if error:
        lines += ["", "## 未通过检查", "", error]
    lines += ["", f"[工具运行日志]({work.name}/tool.log)"]
    if (work / "tool/reproduction_report.txt").is_file():
        lines.append(f"[工具生成报告]({work.name}/tool/reproduction_report.txt)")
    (directory / "report.md").write_text("\n".join(lines) + "\n")
    state.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"{'PASS' if result['passed'] else 'FAIL'} {name} npu:{target} {observed} {error}", flush=True)
    return result


def run_matrix(root, devices, only=""):
    devices = tuple(devices)
    if len(devices) != 3 or len(set(devices)) != 3:
        raise ValueError("--devices requires exactly three distinct card IDs")
    root = Path(root).resolve()
    seeds = {fault: [read_seed(root / "seeds", card, fault) for card in devices] for fault in _CODES}
    groups = {card: [] for card in devices}
    for selection, scenario in cases():
        if only not in f"{selection.name}--{scenario.name}":
            continue
        ordered = ordered_seeds(seeds, scenario.original)
        target = ordered[selection.explicit if selection.explicit is not None else 0].card
        groups[target].append((selection, scenario))
    print(f"Running {sum(map(len, groups.values()))} cases across {devices}", flush=True)

    def run_queue(queue):
        return [run_case(root, seeds, selection, scenario) for selection, scenario in queue]

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = [item for group in pool.map(run_queue, groups.values()) for item in group]
    if not results:
        raise ValueError("no cases match --only")
    results.sort(key=lambda item: item["name"])
    passed = sum(row["passed"] for row in results)
    lines = [
        "# AICore 三卡复现矩阵检测报告", "",
        f"设备 {', '.join(map(str, devices))}。共 {len(results)} 种组合，{passed} 项通过。", "",
        "设备异常与正常对照均由真实 NPU 执行。日志缺失、启动参数缺失和复现载荷切换在隔离副本中构造。",
        "启动前拒绝的组合使用实卡原始现场，并检查工具没有启动复现。", "",
        "| 组合 | 原始设备 | 首张 | 实际复现 | 预期 | 结果 | 报告 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in results:
        name = row["name"]
        common = f"{row['cards']} | {row['first']} | {row['replay_device']} | {_RESULTS[row['expected']]}"
        lines.append(f"| {name} | {common} | {'通过' if row['passed'] else '失败'} | [详情](cases/{name}/report.md) |")
    index = "all_cases.md" if not only else "smoke_cases.md"
    (root / index).write_text("\n".join(lines) + "\n")
    return int(passed != len(results))


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Run directory containing seeds/<device>/<fault>.")
    parser.add_argument("--devices", required=True, help="Three comma-separated physical/logical NPU IDs.")
    parser.add_argument("--only", default="", help="Run names containing this substring.")
    args = parser.parse_args()
    try:
        return run_matrix(args.root, tuple(map(int, args.devices.split(","))), args.only)
    except ValueError as exc:
        parser.error(str(exc))


@pytest.mark.soc("950")
def test_reproduction_matrix():
    """Run the ten-case matrix over real three-card captures; skipped without explicit env."""
    devices = os.environ.get("PYPTO_AICORE_TEST_DEVICES", "")
    root = os.environ.get("PYPTO_AICORE_MATRIX_ROOT", "")
    if not devices or not root:
        pytest.skip("Set PYPTO_AICORE_MATRIX_ROOT and PYPTO_AICORE_TEST_DEVICES to run the matrix")
    assert run_matrix(root, tuple(map(int, devices.split(",")))) == 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["_replay"]:
        controlled_replay(*sys.argv[2:4])
        del sys.argv[1:4]
        sys.exit(tool.main())
    sys.exit(_main())
