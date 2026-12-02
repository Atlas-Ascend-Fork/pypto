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

"""Format AICore failure evidence and troubleshooting guidance."""

import re

from .evidence import (
    _BIT_LIST,
    _RUNTIME_ERRORS,
    compare_error_evidence,
    is_device_execution_timeout,
    plog_record_key,
)

FIELD_WIDTH = 26


def _display_width(text):
    """CJK characters render two columns wide; pad keys by rendered width, not char count."""
    return sum(2 if ord(ch) > 0x2E7F else 1 for ch in text)


def align_colon_lines(lines):
    """Pad colon-separated key lines (full or half width colon) so the colons line up within one block."""
    out = []
    for ln in lines:
        for sep in ("：", ":"):
            if sep in ln:
                key, value = ln.split(sep, 1)
                out.append(key + " " * max(FIELD_WIDTH - _display_width(key), 1) + ": " + value.lstrip())
                break
        else:
            out.append(ln)
    return out


def format_selection_info(device_id, explicit):
    selection = f"通过 -d 指定 {device_id} 号卡" if explicit else f"自动选择 {device_id} 号卡"
    return align_colon_lines([f"选卡方式：{selection}"])[0] + "\n"


def format_basic_info(dump_path, kernel_name, first_error_device, device_id, call_kernel_so, tensors):
    lines = align_colon_lines([
        f"核函数名称：{kernel_name}",
        f"首张报错卡：{first_error_device}",
        f"复现设备编号：{device_id}",
        f"复现卡 dump-data 根目录：{dump_path.parent}",
        f"复现执行库：{call_kernel_so}",
        f"异常数据文件：{dump_path}",
        f"复现张量数量：{len(tensors)}",
    ])
    tensor_kinds = {"input": "输入", "output": "输出", "workspace": "工作区"}
    lines.extend(f"  张量[{t.index}] 角色={tensor_kinds.get(t.io_type.lower(), t.io_type)} "
                 f"地址=0x{t.addr:x} 字节数={t.size} 数据类型={t.dtype_str} 形状={t.shape}" for t in tensors)
    if not any(t.io_type.lower() == "output" for t in tensors):
        lines.append("  dump信息中没有输出张量信息")
    return "\n".join(lines) + "\n"


def format_report(sections):
    blocks = []
    for index, (title, content) in enumerate(sections, 1):
        text = f"{index}、{title.upper()}"
        stars = "*" * max(10, (72 - len(text)) // 2)
        blocks.append(f"{stars}{text}{stars}\n\n{content}")
    return "\n".join(blocks)


def format_singlecommit_supplement(status, *, report_name=None, kind="skipped", sc_evidence=None,
                                   reproduced_timeout=True, outcome=""):
    lines = [f"对照结果：{status}。"]
    if kind == "passed":
        if reproduced_timeout:
            lines.append("排查重点：开启 singlecommit 后算子能正常执行完成，说明故障与多核并发时的执行先后顺序有关，"
                         "可能是算子内部各流水之间缺少同步或同步配对错误。推荐先在 kernel 的"
                         "@pypto_pro.language.jit(...) 装饰器中开启 auto_mutex=True，由框架自动插入核内同步"
                         "（set_flag/wait_flag）后重新运行验证；仍然超时时，再核对 set_cross_core/wait_cross_core、"
                         "sync_all 等核间同步接口的编号、方向和参与核。")
        elif outcome == "not_reproduced":
            lines.append("排查重点：单独复现未触发故障（默认模式与 singlecommit 下算子均正常执行完成），"
                         "说明故障可能与原始运行环境有关：多核并发时序、算子调用顺序、或前序算子对内存的影响。"
                         "建议回到原始程序按原调用顺序复跑确认；若怀疑时序，可在 kernel 的 "
                         "@pypto_pro.language.jit(...) 装饰器中开启 auto_mutex=True 验证。")
        else:
            lines.append("排查重点：对照在 singlecommit 下正常执行完成；单算子复现采到了与原始不同的故障，"
                         "请按下文单算子复现的建议排查，本段仅说明对照已完成。")
    elif kind == "device_timeout":
        if reproduced_timeout:
            lines.append("排查重点：开启 singlecommit 后算子仍然超时（对照自身采到设备执行超时），说明故障与"
                         "多核并发时序无关，是算子自身必然超时的缺陷。请先查看对照明细文件和本报告"
                         "「独立复现结果」中两次执行的 ErrorPC（算子卡住时的指令位置），定位到卡住的源码行，"
                         "然后检查：卡在 wait_flag / wait_cross_core / sync_all 这类等待接口（核间同步）上时，"
                         "核对配对的 set_flag / set_cross_core 在所有分支和循环迭代中是否都会执行、"
                         "编号与方向是否一致，sync_all(MIX) 两侧参与核是否都能到达；"
                         "卡在循环内时，核对退出条件是否永远无法满足（死循环）。修正后重新执行算子复现验证。")
        else:
            lines.append("排查重点：对照在 singlecommit 下报设备执行超时。单算子复现并未确认同类超时，"
                         "该超时可能是 singlecommit 模式执行变慢所致而非故障复现；"
                         "可适当增大 --op-timeout 后重试对照，并按单算子复现结果排查。")
    elif kind == "device_error":
        names = [f"{code} — {_RUNTIME_ERRORS[code][1]}" for code in (sc_evidence.runtime_codes if sc_evidence else [])]
        lines.append("排查重点：对照在 singlecommit 下报了其他设备异常"
                     + (f"（{'；'.join(names)}）" if names else "")
                     + "，而非原始的超时故障。请按该错误码在对照明细中的报错行和对照 ErrorPC 排查，"
                       "不要套用超时类结论。")
    elif kind == "run_error":
        lines.append("排查重点：对照进程运行出错且未采到设备异常证据，可能是脚本初始化或算子启动阶段失败。"
                     "请查看对照明细中的实际运行错误，修正后重试对照。")
    if report_name:
        lines.append(f"对照明细：{report_name}")
    return "\n".join(lines)


def _missing_error_bits(evidence):
    if evidence is not None:
        if evidence.malformed:
            return "未能解析具体错误位"
        if "0" in evidence.raw:
            return "未上报具体错误位"
    return "未采到具体错误位"


def format_error_summary(evidence):
    """Render runtime codes and device error-bit meanings as evidence; advice lives elsewhere."""
    if evidence is None:
        return ["Runtime 返回码：未采到。", "设备错误位（errcode）：未采到具体错误位。"]
    raw, codes, mapping = evidence.raw, evidence.codes, evidence.mapping
    lines = [f"Runtime 返回码：{code} — {_RUNTIME_ERRORS[code][1]}" for code in evidence.runtime_codes]
    if not lines:
        lines.append("Runtime 返回码：未采到。")
    if not codes:
        lines.append(f"设备错误位（errcode）：{_missing_error_bits(evidence)}。")
    if mapping:
        for code in codes:
            entry = mapping["errors"].get(str(code))
            if entry:
                lines += [f"设备错误位（errcode）：{code} — {entry['name']}",
                          f"错误位释义（CANN）：{entry['desc']}"]
                if entry.get("explanation"):
                    lines.append(f"排查提示：{entry['explanation']}")
            else:
                lines.append(f"设备错误位（errcode）：{code}。未获取该编号的 CANN 说明。")
    elif codes:
        lines.append(f"设备错误位（errcode）：{', '.join(map(str, codes))}。")
        lines.append("当前型号暂无错误码原因说明；不会套用其他型号的解释。")
    for field in raw:
        if not _BIT_LIST.fullmatch(field):
            lines.append(f"设备日志错误码字段无法识别：{field!r}；请检查原始日志中的 errcode。")  # noqa: E501
    return lines


def format_plog_errors(run, lines):
    """Keep one original plog line for each reported failure record."""
    records = {}
    for line in lines:
        records.setdefault(plog_record_key(line), line)
    text = "\n".join(records.values()) or "未采到可归属本次运行的 plog 报错行。"
    return f"\n{run} plog 报错行：\n{text}\n"


def format_original_failure(original, evidence, pc_locations=()):
    """Summarize the evidence attributed to the original dump."""
    if original["reason"]:
        lines = [
            "故障证据不足：" + original["reason"],
            "请检查原始运行的 plog 与 dump 是否来自同一次运行。",
        ]
    else:
        lines = [f"异常日志时间：{original['error_time']}", f"设备 SoC：{evidence.soc or '未确认'}"]
    lines += format_error_summary(evidence)
    locations = dict.fromkeys(location for _, location in pc_locations)
    for location in locations:
        source = f"{location[0]}:{location[1]}" if location else "未解析到源码文件和行号。"
        lines.append(f"原始 ErrorPC：{source}")
    if not locations:
        lines.append("原始 ErrorPC：未采到可归属原始故障的 ErrorPC。")
    plog_lines = (item["text"] for item in original.get("errors", []) + original.get("runtime_records", []))
    return "\n".join(align_colon_lines(lines)) + "\n" + format_plog_errors("原始", plog_lines)


def _error_pc_line(run, detail, location):
    source = f"源码 {location[0]}:{location[1]}" if location else "未解析到源码文件和行号。"
    return f"{run} ErrorPC：{detail}，{source}"


def format_replay_error_pcs(records, run="复现"):
    """Show replay PC offsets and resolved source locations."""
    lines = []
    for record in records:
        core_type = record["core_type"]
        core = {0: "Cube", 1: "Vector"}.get(core_type, f"类型 {core_type}")
        ids = ",".join(map(str, record["core_ids"]))
        detail = f"{core} 核 {ids}，偏移 0x{record['pc']:x}"
        if record["symbol"]:
            detail += f"，符号 {record['symbol']}+0x{record['symbol_offset']:x}"
        lines.append(_error_pc_line(run, detail, record["src"]))
    if not lines:
        lines.append(f"{run} ErrorPC：未采到可归属本次{run}的 ErrorPC。")
    return "\n".join(align_colon_lines(lines)) + "\n"


def format_error_code_advice(replay, original, outcome, *,
                             launch_target="launch_args.json 和 test_single_op.py"):
    """Report the outcome and the evidence used to compare the two runs."""
    outcome_text = {
        "reproduced": "复现成功",
        "reproduced_unverified": "无法确认是否复现",
        "code_mismatch": "复现失败",
        "not_reproduced": "未复现",
        "execution_failed": "复现执行失败",
    }
    lines = align_colon_lines([f"设备 SoC：{replay.soc or '未确认'}", f"复现结果：{outcome_text[outcome]}。"])
    if outcome in ("reproduced", "reproduced_unverified", "code_mismatch"):
        def display(codes, missing="未采到"):
            return " " + "、".join(map(str, sorted(codes))) if codes else missing

        original_runtime = display(original.runtime_codes if original is not None else ())
        replay_runtime = display(replay.runtime_codes)
        original_bits = display(original.codes if original is not None else (), _missing_error_bits(original))
        replay_bits = display(replay.codes, _missing_error_bits(replay))
        lines.append(f"错误码对比：Runtime 返回码：原始{original_runtime}，复现{replay_runtime}；"
                     f"设备错误位：原始{original_bits}，复现{replay_bits}")
    lines += align_colon_lines(format_error_summary(replay) + [f"算子调用参数：{launch_target}"])
    return "\n".join(lines) + "\n"


def format_troubleshooting_guidance(replay, outcome, *, original=None, replay_output="",
                                    timed_out=False, device_timeout_seconds=None,
                                    source_target="原始算子中对应的核函数源码",
                                    launch_target="test_single_op.py", replay_pcs=(), replay_command="",
                                    singlecommit_supplement="", singlecommit_pcs=()):
    """Base troubleshooting on the reported outcome and collected error evidence."""
    codes, mapping = replay.codes, replay.mapping
    parameters, separator, script = launch_target.partition("；")
    if not separator:
        parameters, script = "", parameters
    device_timeout = is_device_execution_timeout(replay)
    confirmed_timeout = outcome == "reproduced" and device_timeout
    if not confirmed_timeout and any(record["src"] is not None for record in replay_pcs):
        source_target += "（从本报告的复现 ErrorPC 对应源码位置沿调用链定位）"
    supplement = singlecommit_supplement.strip("\n").splitlines()
    lines = []
    step = 0
    sanitizer_advised = [False]
    replay_advised = [False]
    if supplement:
        step = 1
        lines.append("1. 根据 Singlecommit 对照结果确定排查方向")
        lines.extend(f"   {text}" for text in supplement)
        lines.append("")

    def add(title, action, target, goal):
        nonlocal step
        step += 1
        replay_advised[0] = True
        action_lines = action.splitlines()
        lines.append(f"{step}. {title}")
        lines.append(f"   查看位置：{target}")
        lines.append(f"   排查动作：{action_lines[0]}")
        lines.extend(f"             {line}" for line in action_lines[1:])
        lines.append(f"   检查目标：{goal}")

    def add_code_checks():
        targets = {"kernel": source_target,
                   "launch": launch_target,
                   "device": "同一设备同一时段的驱动或 RAS 告警记录（可获取时）",
                   "sanitizer": "复现核函数对应的 Python kernel 定义"}
        if mapping:
            for check in mapping["checks"]:
                if confirmed_timeout and check["target"] == "sanitizer":
                    continue
                matched = [code for code in codes if code in check["bits"]]
                if matched:
                    add(f"{check['title']}（对应错误码 {', '.join(map(str, matched))}）",
                        check["action"], targets[check["target"]], check["goal"])
                    sanitizer_advised[0] = sanitizer_advised[0] or check["target"] == "sanitizer"

    if outcome in ("reproduced", "code_mismatch"):
        if device_timeout:
            if confirmed_timeout and (singlecommit_pcs or replay_pcs):
                pc_locations = []
                if singlecommit_pcs:
                    pc_locations.append("上方对照明细中的对照 ErrorPC")
                if replay_pcs:
                    pc_locations.append("本报告「独立复现结果」中的复现 ErrorPC")
                action = ("按已记录的源码位置或 PC 偏移定位实际指令。ErrorPC 所在指令是等待指令时，"
                          "核对该等待对应的发送是否会执行；"
                          "是访存指令时，核对访问地址和缓冲区范围；位于循环中时，检查退出条件是否能够满足。")
                if singlecommit_pcs and replay_pcs:
                    action += "对照两次执行的 ErrorPC，确认是否卡在同一条指令。"
                add("根据 ErrorPC 找到算子卡住的位置", action, "，以及".join(pc_locations),
                    "确定算子卡住的位置和需要核对的依赖。")
            code = replay.runtime_codes[0]
            if code == "507034":
                core = "Vector"
            else:
                core = "Cube" if replay.soc == "Ascend950" else "AI Core"
            limit = (f"本次配置的设备执行时限为 {device_timeout_seconds} 秒。" if device_timeout_seconds else "")
            add(f"排查 {core} 路径执行超时（{code}）",
                f"1) {limit}用相同输入和 block_dim 对照正常耗时，判断是否超出设备执行时限。\n"
                f"2) 在 {core} 分支搜索 wait_flag 或 sync_dst。对每个等待，核对配对的 set_flag 或 sync_src"
                "是否在等待前执行，发送 pipe、等待 pipe 和事件编号是否一致，并检查条件分支及每次循环迭代。\n"
                "3) 如果源码有核间同步，检查 set_cross_core/wait_cross_core 的编号、模式、方向和参与核。"
                "使用 sync_all(MIX) 时检查两侧参与核是否都能到达。",
                source_target, "确认是正常执行超过时限，还是等待事件未送达。")
        add_code_checks()
        if not replay_advised[0] and replay.runtime_codes in (["507015"], ["507035"]):
            code = replay.runtime_codes[0]
            core = "Vector" if code == "507035" else "AI Core"
            buffer_info = ("核对启动参数 JSON 的 abi 已记录的 shape、dtype 和 size，缺项时对照实际缓冲区分配。"
                           if parameters else "按复现脚本中的实际缓冲区分配确认有效范围。")
            add(f"核对 {core} 路径的访存参数（{code}）",
                f"检查 {core} 分支的访存指令。若使用 TLOAD 或 TSTORE，跟踪目标的地址和偏移。"
                + buffer_info + "核对读写字节数与地址对齐，再结合设备日志中实际上报的错误位缩小范围。",
                source_target + "，以及 " + launch_target,
                "确认访存是否在实际分配范围内且满足对齐要求。")
        if not replay_advised[0]:
            if "AI Core kernel execution failed" in replay_output:
                add("定位该复现任务的设备异常记录",
                    "核对 plog 的 AI Core kernel execution failed 记录中的设备编号和核函数名，"
                    "查看同一次任务的设备错误位。",
                    "本次复现进程的 plog", "将错误字段与实际失败的任务对应起来。")
            else:
                add("补充该次复现的设备任务日志",
                    "保存这次复现的运行日志和同一时段的 plog，用设备编号和核函数查找对应的任务异常。",
                    "复现运行日志和同次设备日志", "取得可对应到实际失败任务的错误记录。")
    elif outcome == "reproduced_unverified":
        if original is None:
            add("补齐错误证据",
                "保存与 dump 同一次运行的原始 plog，核对设备编号、核函数和 dump 时间能否对应。",
                "原始运行的 plog 和异常 dump", "找到可归属到这次原始故障的错误记录。")
        else:
            bits, runtime = compare_error_evidence(original, replay)
            actions = []
            locations = []
            for run, item, location in (("原始", original, "原始运行的 plog"),
                                        ("复现", replay, "本次复现进程的 plog")):
                previous = len(actions)
                if runtime != "match" and not item.runtime_codes:
                    actions.append(f"{run}未采到 Runtime 返回码。检查该次失败任务对应的同步 API 返回记录。")
                elif len(item.runtime_codes) > 1:
                    actions.append(f"{run}采到多个 Runtime 返回码。用设备编号、核函数和时间窗口确认相应任务的返回码。")
                if item.malformed:
                    actions.append(f"{run}存在无法解析的错误位字段。保留该任务的完整设备异常记录。")
                elif bits != "match" and not item.codes and (original.codes or replay.codes or runtime == "match"):
                    actions.append(f"{run}未采到具体设备错误位。检查该任务的设备异常日志是否上报了错误位。")
                if len(actions) > previous:
                    locations.append(location)
            add("补齐错误证据", "\n".join(actions), "、".join(locations),
                "补足当前无法比对的字段后重新判定。")

    elif outcome == "not_reproduced":
        detail = ("对照启动参数 JSON 的 abi 和 block_dim，核对脚本里的输入、形状、标量实参和启动核数。"
                  if parameters else "核对复现脚本实际构造的输入和执行步骤，与原始运行条件作对照。")
        add("核对单独复现的输入与执行条件",
            detail + "条件一致时，在原始调用程序中按原来的调用顺序复跑，确认故障是否仍出现。",
            launch_target, "确认单独复现是否保留了触发故障时的运行条件。")

    elif timed_out:
        wait = re.search(r"Tool wait timed out \((\d+)s\)", replay_output)
        limit = f"在工具配置的 {wait[1]} 秒内" if wait else "在工具等待时限内"
        add("检查工具等待超时",
            f"进程未{limit}结束。用运行日志最后一条已完成的操作确定停在哪个阶段，再检查该阶段。",
            "复现工具运行日志", "确认进程停止推进的阶段。")

    else:
        errors = re.findall(
            r"^(ModuleNotFoundError|ImportError|FileNotFoundError|PermissionError|OSError|RuntimeError):",
            replay_output, re.MULTILINE,
        )
        headline = "复现进程未记录算子执行完成。"
        if errors and errors[-1] in ("ModuleNotFoundError", "ImportError"):
            action = f"复现进程报 {errors[-1]}。按 traceback 中的失败模块核对当前 Python 环境及模块加载路径。"
        elif errors and errors[-1] in ("FileNotFoundError", "PermissionError", "OSError"):
            action = f"复现进程报 {errors[-1]}。按日志中失败的操作定位对应路径或系统调用，检查存在性和权限。"
        elif errors:
            action = f"复现进程报 {errors[-1]}。查看异常前的最后一个执行步骤，修正该步骤后重跑。"
        elif "Execution failed:" in replay_output:
            action = "查看运行日志的 Execution failed 记录，确认报错来自哪一次调用。"
        else:
            action = "检查同一次复现的启动和退出日志，确认脚本在哪一步停止。"
        add("定位复现进程未完成的位置", headline + action, "复现工具运行日志",
            "修复明确的执行失败后再检查是否出现设备异常。")

    if outcome == "code_mismatch":
        action = "完成排查和修正后，重新执行生成的复现脚本，检查新的设备错误位和 Runtime 返回码。"
        if replay_command:
            action += f"\n执行命令：\n{replay_command}"
        add("排查后重跑复现脚本",
            action,
            script, "确认本次复现的错误是否仍然出现。")

    if timed_out and outcome != "execution_failed":
        lines.append("\n注意：工具等待已超时，请保留本次运行的设备日志（plog），确认任务的最终状态。")  # noqa: E501
    if outcome != "execution_failed" and not sanitizer_advised[0]:
        add("开启 Sanitizer 补充检测",
            "对支持 Sanitizer 的 Python kernel，在 @pypto_pro.language.jit(...) 装饰器中设置 sanitizer=True，"
            "用相同输入和 block_dim 复跑，检查 Sanitizer 报告中实际检出的异常。",
            "复现核函数对应的 Python kernel 定义", "定位可被 Sanitizer 检出的同步或访存异常。")
    return "\n".join(lines) + "\n"
