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

"""Validate analysis structure and test traceability, not the truth of conclusions.

Usage: check_analysis.py --file analysis.md [--tests tests.md] [--json] [--summary]
Exit codes: 0 = no findings; 1 = incomplete/inconsistent content; 2 = input error.
The v2 Markdown schema and fixed IDs live in references/checks.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

CHECKS_PATH = Path(__file__).resolve().parent.parent / "references" / "checks.json"
ID_RE = re.compile(r"[A-Z]{2,6}-\d{2,4}\Z")
CASE_ID_RE = re.compile(r"TC-\d{2,4}\Z")
PLACEHOLDER_RE = re.compile(r"\b(?:TODO|FIXME|TBD|XXX)\b|待填写|待补充|<[^>]*待填[^>]*>", re.I)
EMPTY_VALUES = {"", "-", "--", "...", "…", "待定", "无", "n/a", "na", "none"}


def meaningful(value):
    return value.strip().strip("`").lower() not in EMPTY_VALUES and not PLACEHOLDER_RE.search(value)


def split_values(value):
    return [part.strip().strip("`") for part in re.split(r"[,，、/\s]+", value.strip()) if part.strip()]


def columns(spec):
    return ["ID", spec["label"], "是否涉及", *spec["details"], "说明", "证据", "用例要求", "豁免说明"]


def add(findings, rule, message, sheet, line=1, snippet=""):
    findings.append(dict(rule_id=rule, severity="S1", message=message,
                         file=str(sheet.path), line=line, snippet=snippet[:200]))


class Sheet:
    """Read the documented Markdown subset, preserving source line numbers."""

    def __init__(self, path):
        self.path = Path(path)
        text = self.path.read_text(encoding="utf-8")
        text = re.sub(r"<!--.*?-->", lambda m: "\n" * m[0].count("\n"), text, flags=re.S)
        self.preamble = []
        self.sections = {}
        current = self.preamble
        fence = None
        for number, line in enumerate(text.splitlines(), 1):
            match = re.match(r"^\s*(`{3,}|~{3,})", line)
            if match:
                token = match[1]
                if fence is None:
                    fence = token
                elif token[0] == fence[0] and len(token) >= len(fence):
                    fence = None
                continue
            if fence:
                continue
            if line.startswith("## "):
                title = re.sub(r"\s+", "", line[3:].strip())
                if title in self.sections:
                    raise ValueError(f"{self.path}:{number}: duplicate section {title}")
                current = []
                self.sections[title] = current
            else:
                current.append((number, line))
        if fence:
            raise ValueError(f"{self.path}: unclosed code fence")

    def section(self, title):
        return self.sections.get(re.sub(r"\s+", "", title))

    def field(self, title, name):
        found = []
        for number, line in self.section(title) or []:
            plain = re.sub(r"^\s*[-*+]\s+", "", line).replace("**", "").strip()
            match = re.fullmatch(re.escape(name) + r"\s*[:：]\s*(.*)", plain)
            if match:
                found.append((number, match[1].strip()))
        if len(found) > 1:
            raise ValueError(f"{self.path}: duplicate field {name}")
        return found[0] if found else (1, "")

    def table(self, title, expected, findings):
        section = self.section(title)
        if section is None:
            add(findings, "PRA-001", f"缺少「{title}」章节", self)
            return []
        blocks, current = [], []
        for number, line in section:
            if line.strip().startswith("|"):
                current.append((number, line.strip()))
            elif current:
                blocks.append(current)
                current = []
        if current:
            blocks.append(current)
        if len(blocks) != 1:
            add(findings, "PRA-001", f"「{title}」需恰好一张表，实际 {len(blocks)} 张", self)
            return []
        block = blocks[0]

        def cells(line):
            # Markdown table pipes inside code also need escaping.
            inner = line[1:]
            if inner.endswith("|") and not inner.endswith("\\|"):
                inner = inner[:-1]
            return [part.strip().replace("\\|", "|") for part in re.split(r"(?<!\\)\|", inner)]

        headers = cells(block[0][1])
        missing = set(expected) - set(headers)
        if missing or len(headers) != len(set(headers)):
            add(findings, "PRA-003", f"「{title}」缺列或有重复列：{sorted(missing)}", self,
                block[0][0], block[0][1])
            return []
        if len(block) < 2 or not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells(block[1][1])):
            add(findings, "PRA-003", f"「{title}」缺少合法表头分隔行", self, block[0][0], block[0][1])
            return []
        if len(cells(block[1][1])) != len(headers):
            add(findings, "PRA-003", f"「{title}」表头分隔行列数不匹配", self, block[1][0], block[1][1])
        rows = []
        for number, line in block[2:]:
            values = cells(line)
            if len(values) != len(headers):
                add(findings, "PRA-003", f"「{title}」列数不匹配；单元格内 | 需写成 \\|", self, number, line)
                continue
            rows.append((number, dict(zip(headers, values)), line))
        return rows


def check_contract(sheet, findings):
    if sheet.section("需求契约") is None:
        add(findings, "PRA-007", "缺少需求契约章节", sheet)
    for name in ("一句话契约", "明确不做", "成功判据"):
        line, value = sheet.field("需求契约", name)
        if not meaningful(value):
            add(findings, "PRA-007", f"{name} 未填写实质内容", sheet, line, value)
    line, value = sheet.field("需求契约", "基线版本")
    if not re.fullmatch(r"[0-9a-f]{7,40}", value.strip("`")):
        add(findings, "PRA-008",
            "基线版本字段需填写纯 7-40 位小写 commit SHA（不要附带日期或分支）", sheet, line, value)
    line, value = sheet.field("需求契约", "受影响接口")
    exempt = re.match(r"不涉及公开接口[:：]\s*(.*)", value)
    if exempt and meaningful(exempt[1]):
        return
    names = split_values(value)
    if not names or any(not meaningful(name) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+", name)
                        for name in names):
        add(findings, "PRA-009",
            "受影响接口需填全名（不带括号）；无公开接口影响时写「不涉及公开接口：原因」", sheet, line, value)


def test_requirements(row, spec, checks, sheet, line, raw, findings):
    value = row["用例要求"]
    no_tests = value.startswith("不需要")
    kinds = set() if no_tests else set(split_values(value))
    if (not kinds and not no_tests) or not kinds.issubset(checks["test_kinds"]):
        add(findings, "PRA-012", "用例要求需列明确类型，或写「不需要」开头并解释", sheet, line, raw)
    if no_tests and not meaningful(row["豁免说明"]):
        add(findings, "PRA-012", "不需要用例时必须说明理由", sheet, line, raw)
    for kind in set(spec.get("minimum_tests", [])) - kinds:
        pattern = r"(?:^|[;；])\s*" + re.escape(kind) + r"[:：]\s*([^;；]+)"
        exemption = re.search(pattern, row["豁免说明"])
        if exemption is None or not meaningful(exemption[1]):
            add(findings, "PRA-012",
                f"{row['ID']} 缺少 {kind} 要求，或在豁免说明中写「{kind}：原因」（多个理由之间用分号分隔）",
                sheet, line, raw)
    return kinds


def check_analysis(sheet, checks, findings):
    items = {}
    for spec in checks["analysis_tables"]:
        rows = sheet.table(spec["title"], columns(spec), findings)
        found = {row["ID"] for _, row, _ in rows}
        if not rows:
            add(findings, "PRA-001", f"「{spec['title']}」为空；无适用项也需一行不涉及及原因", sheet)
        for required in checks.get(spec.get("items"), []):
            if required["id"] not in found:
                add(findings, "PRA-001", f"「{spec['title']}」缺少固定项 {required['id']}", sheet)
        for line, row, raw in rows:
            item_id = row["ID"]
            if not ID_RE.fullmatch(item_id) or not item_id.startswith(spec["prefix"] + "-"):
                add(findings, "PRA-003", f"分析项 ID 需为 {spec['prefix']}-数字", sheet, line, raw)
                continue
            if item_id in items:
                add(findings, "PRA-003", f"分析项编号重复：{item_id}", sheet, line, raw)
                continue
            item = dict(row=row, label=spec["label"], line=line, raw=raw, required_tests=set())
            items[item_id] = item
            verdict = row["是否涉及"]
            if verdict not in checks["verdicts"]:
                add(findings, "PRA-002", f"{item_id} 需明确填写涉及/不涉及/待确认", sheet, line, raw)
            for field in (spec["label"], "说明"):
                if not meaningful(row[field]):
                    add(findings, "PRA-003",
                        f"{item_id} 缺少 {field}；不涉及也需说明原因（不能只写「无」）", sheet, line, raw)
            if verdict == "涉及":
                for field in [*spec["details"], "证据"]:
                    if not meaningful(row[field]):
                        rule = "PRA-004" if field == "证据" else "PRA-003"
                        add(findings, rule, f"{item_id} 涉及但缺少 {field}", sheet, line, raw)
                item["required_tests"] = test_requirements(row, spec, checks, sheet, line, raw, findings)
    for item_id, item in items.items():
        row = item["row"]
        if item_id.startswith("CROSS-") and row["是否涉及"] == "涉及":
            refs = split_values(row["关联分析项"])
            if len(set(refs)) < 2 or any(ref not in items or ref.startswith("CROSS-") or
                                       items[ref]["row"]["是否涉及"] != "涉及" for ref in refs):
                add(findings, "PRA-006", f"{item_id} 需关联至少两个真实的涉及项（非 CROSS）",
                    sheet, item["line"], item["raw"])
    check_cross_table_consistency(sheet, checks, items, findings)
    return items


def _active_verdict(items, item_id):
    return item_id in items and items[item_id]["row"]["是否涉及"] in ("涉及", "待确认")


def check_cross_table_consistency(sheet, checks, items, findings):
    """PRA-013: catch contradictory verdicts between module/orth rows and their sub-tables."""
    one_to_one = [
        ("MOD-04", "IR-06", "MOD-04（Pass）标为涉及，但 IR-06（Pass 匹配/改写逻辑）未标涉及或待确认"),
        ("MOD-08", "ORTH-03", "MOD-08（auto-pipeline）标为涉及，但 ORTH-03 未标涉及或待确认"),
        ("MOD-09", "ORTH-24", "MOD-09（AICPU）标为涉及，但 ORTH-24 未标涉及或待确认"),
        ("MOD-10", "ORTH-13", "MOD-10（SIMT / SIMD VF）标为涉及，但 ORTH-13 未标涉及或待确认"),
        ("MOD-11", "ORTH-30", "MOD-11（文档与 golden）标为涉及，但 ORTH-30 未标涉及或待确认"),
    ]
    for src_id, dst_id, msg in one_to_one:
        if src_id in items and items[src_id]["row"]["是否涉及"] == "涉及" and not _active_verdict(items, dst_id):
            add(findings, "PRA-013", msg, sheet, items[src_id]["line"], items[src_id]["raw"])

    one_to_any = [
        ("MOD-03", "ir_impacts", "MOD-03（IRBuilder 与 IR）标为涉及，但「IR影响」子表所有固定 IR-* 行均为不涉及"),
        ("ORTH-04", "scopes", "ORTH-04（作用域）标为涉及，但「作用域」子表所有固定 SCOPE-* 行均为不涉及"),
        ("ORTH-05", "control_flow", "ORTH-05（控制流）标为涉及，但「控制流」子表所有固定 CF-* 行均为不涉及"),
        ("ORTH-29", "precision", "ORTH-29（数值精度）标为涉及，但「精度表态」子表所有固定 PREC-* 行均为不涉及"),
    ]
    for src_id, check_key, msg in one_to_any:
        if src_id in items and items[src_id]["row"]["是否涉及"] == "涉及":
            fixed_ids = [entry["id"] for entry in checks[check_key]]
            if not any(_active_verdict(items, item_id) for item_id in fixed_ids):
                add(findings, "PRA-013", msg, sheet, items[src_id]["line"], items[src_id]["raw"])


def check_pending(sheet, checks, items, findings):
    rows = sheet.table("未决清单", checks["pending_columns"], findings)
    registered = set()
    for line, row, raw in rows:
        for field in checks["pending_columns"]:
            if not meaningful(row[field]):
                add(findings, "PRA-010", f"未决项缺少 {field}", sheet, line, raw)
        refs = split_values(row["关联分析项"])
        if not refs:
            add(findings, "PRA-005", "未决项缺少有效的关联分析项 ID", sheet, line, raw)
        for ref in refs:
            if ref in registered or ref not in items or items[ref]["row"]["是否涉及"] != "待确认":
                add(findings, "PRA-005", f"未决引用重复、不存在或不是待确认项：{ref}", sheet, line, raw)
            registered.add(ref)
    for item_id, item in items.items():
        if item["row"]["是否涉及"] == "待确认" and item_id not in registered:
            add(findings, "PRA-005", f"{item_id} 未登记到未决清单", sheet, item["line"], item["raw"])


def check_placeholders(sheet, findings):
    for section in (sheet.preamble, *sheet.sections.values()):
        for line, text in section:
            if PLACEHOLDER_RE.search(text):
                add(findings, "PRA-011", "发现占位标记，请填写内容或登记未决项", sheet, line, text)


def check_tests(analysis, tests, checks, items, findings):
    rows = tests.table("用例", checks["test_columns"], findings)
    seen, covered = set(), {}
    stats = dict(total=0, passed=0, failed=0, unrun=0, ut=0, st=0, st_pre=0, st_post=0)
    for line, row, raw in rows:
        case_id = row["用例编号"]
        if not CASE_ID_RE.fullmatch(case_id) or case_id in seen:
            add(findings, "PRA-003", f"用例编号需为唯一的 TC-数字：{case_id}", tests, line, raw)
            continue
        seen.add(case_id)
        stats["total"] += 1
        for field in checks["test_columns"]:
            if field == "说明" and row["状态"] == "通过":
                continue
            if not meaningful(row[field]):
                add(findings, "PRA-003", f"{case_id} 缺少 {field}", tests, line, raw)
        tier = row["UT/ST"]
        if tier == "UT":
            stats["ut"] += 1
        elif tier == "ST":
            stats["st"] += 1
        elif tier == "ST-前冒烟":
            stats["st"] += 1
            stats["st_pre"] += 1
        elif tier == "ST-后冒烟":
            stats["st"] += 1
            stats["st_post"] += 1
        else:
            add(findings, "PRA-003", f"{case_id} UT/ST 需填 UT / ST / ST-前冒烟 / ST-后冒烟", tests, line, raw)
        if row["状态"] == "通过":
            stats["passed"] += 1
        elif row["状态"] == "失败":
            stats["failed"] += 1
        elif row["状态"] == "未执行":
            stats["unrun"] += 1
        else:
            add(findings, "PRA-003", f"{case_id} 状态需为通过/失败/未执行", tests, line, raw)
        kind = row["用例类型"]
        if kind not in checks["test_kinds"]:
            add(findings, "PRA-012", f"{case_id} 用例类型需明确选一项，不能从描述猜测", tests, line, raw)
        refs = split_values(row["关联分析项"])
        if not refs:
            add(findings, "PRA-006", f"{case_id} 缺少有效的关联分析项 ID", tests, line, raw)
        for ref in refs:
            if ref not in items or items[ref]["row"]["是否涉及"] == "不涉及":
                add(findings, "PRA-006", f"{case_id} 引用了不存在或不涉及的分析项 {ref}", tests, line, raw)
            covered.setdefault(ref, set()).add(kind)
    needs_tests = any(item["required_tests"] or item["row"]["是否涉及"] == "待确认" for item in items.values())
    if not seen and (needs_tests or rows or not meaningful(tests.field("用例", "无需用例")[1])):
        add(findings, "PRA-006", "无有效用例；仅在全部涉及项均豁免时可填写「无需用例：原因」", tests)
    for item_id, item in items.items():
        missing = item["required_tests"] - covered.get(item_id, set())
        if missing:
            add(findings, "PRA-012", f"{item_id} 缺少用例类型：{'、'.join(sorted(missing))}",
                analysis, item["line"], item["raw"])
    return stats


def print_summary(items, test_stats=None):
    involved = [(item_id, item) for item_id, item in items.items() if item["row"]["是否涉及"] == "涉及"]
    excluded = [item_id for item_id, item in items.items() if item["row"]["是否涉及"] == "不涉及"]
    pending = [(item_id, item) for item_id, item in items.items() if item["row"]["是否涉及"] == "待确认"]
    print("\n=== 覆盖摘要 ===")
    print(f"表态统计：涉及 {len(involved)} 项，不涉及 {len(excluded)} 项，待确认 {len(pending)} 项")
    if involved:
        print("涉及项与用例要求：")
        for item_id, item in involved:
            req = "、".join(sorted(item["required_tests"])) if item["required_tests"] else "不需要（已豁免）"
            name = item["row"].get(item["label"], "")
            print(f"  - {item_id} [{req}] {name}")
    if pending:
        print("待确认项：")
        for item_id, item in pending:
            name = item["row"].get(item["label"], "")
            print(f"  - {item_id} {name}")
    if test_stats is not None:
        st_detail = ""
        if test_stats["st_pre"] or test_stats["st_post"]:
            st_detail = f"（前冒烟 {test_stats['st_pre']} / 后冒烟 {test_stats['st_post']}）"
        print(
            f"用例统计：共 {test_stats['total']} 条"
            f"（通过 {test_stats['passed']} / 失败 {test_stats['failed']} / 未执行 {test_stats['unrun']}；"
            f"UT {test_stats['ut']} / ST {test_stats['st']}{st_detail}）"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True, help="v2 analysis sheet path")
    parser.add_argument("--tests", help="v2 test plan; enable per-item traceability")
    parser.add_argument("--json", action="store_true", help="emit findings as JSON")
    parser.add_argument("--summary", action="store_true", help="print compact coverage summary for handoff")
    args = parser.parse_args(argv)
    findings = []
    test_stats = None
    try:
        checks = json.loads(CHECKS_PATH.read_text(encoding="utf-8"))
        if checks["version"] != 2:
            raise ValueError("unsupported checks schema; expected version 2")
        sheet = Sheet(args.file)
        check_contract(sheet, findings)
        check_placeholders(sheet, findings)
        items = check_analysis(sheet, checks, findings)
        check_pending(sheet, checks, items, findings)
        if args.tests:
            tests = Sheet(args.tests)
            check_placeholders(tests, findings)
            test_stats = check_tests(sheet, tests, checks, items, findings)
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(findings, ensure_ascii=False, indent=2))
    elif findings:
        for item in findings:
            print(f"[{item['severity']}] {item['rule_id']} {item['file']}:{item['line']}: {item['message']}")
        if args.summary:
            print_summary(items, test_stats)
    else:
        print(f"OK：{args.file} 结构与追溯检查通过；结论与证据仍需人工核对")
        if args.summary:
            print_summary(items, test_stats)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
