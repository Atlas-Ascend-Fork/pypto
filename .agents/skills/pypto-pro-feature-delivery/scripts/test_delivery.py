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

"""Regression tests for observable gate behavior; no PyPTO backend or device needed."""

from __future__ import annotations

import ast
from functools import lru_cache
from html.parser import HTMLParser
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

SKILL = Path(__file__).resolve().parent.parent
REPO = SKILL.parents[2]
GATE = SKILL / "scripts/check_analysis.py"
LINKS = SKILL / "scripts/feature_links.py"
TEST_GIT = ["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false"]

# Explicit expectations independent of the gate's schema/coverage implementation.
ACTIVE = {
    "PC-01": ["正向", "边界", "异常"],
    "PD-01": ["正向", "边界", "异常"],
    "RET-01": ["功能"],
    "COMP-01": ["功能"],
    "IR-01": ["功能"],
    "ORTH-06": ["功能"],
    "ORTH-29": ["功能"],
    "PLAT-01": ["功能"],
    "PREC-01": ["精度"],
    "CROSS-01": ["交叉"],
}


def markdown_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(row) + " |" for row in rows])


def section_edit(document, title, change):
    parts = re.split(r"(?=^## )", document, flags=re.M)
    return "".join(change(part) if part.startswith("## " + title + "\n") else part for part in parts)


def edit_row(document, item_id, changes):
    headers = None
    lines = []
    for line in document.splitlines():
        if line.startswith("## "):
            headers = None
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if headers is None:
                headers = cells
            elif cells[0] == item_id and headers[0] != "关联分析项":
                # When changing the verdict, start from a consistent fixture for the new state.
                if "是否涉及" in changes:
                    for index, name in enumerate(headers[3:], 3):
                        if name not in ("说明", "用例要求", "豁免说明"):
                            cells[index] = "合成验证" if changes["是否涉及"] == "涉及" else ""
                for name, value in changes.items():
                    cells[headers.index(name)] = value
                line = "| " + " | ".join(cells) + " |"
        lines.append(line)
    return "\n".join(lines) + "\n"


def without_column(document, title, name):
    def remove(section):
        index = None
        lines = []
        for line in section.splitlines():
            if line.startswith("|"):
                cells = [cell.strip() for cell in line.strip("|").split("|")]
                if index is None:
                    index = cells.index(name)
                del cells[index]
                line = "| " + " | ".join(cells) + " |"
            lines.append(line)
        return "\n".join(lines) + "\n\n"
    return section_edit(document, title, remove)


def complete_fixture():
    # Fill the shipped template so template/parser drift is also observable.
    document = (SKILL / "templates/requirement-analysis.md").read_text(encoding="utf-8")
    document = document.replace("- 一句话契约：", "- 一句话契约：验证分析单门禁的数据完整性，不代表真实特性交付。")
    document = document.replace("- 明确不做：", "- 明确不做：不修改或执行生产 kernel。")
    document = document.replace("- 成功判据：", "- 成功判据：合法引用通过，删除字段与漏测被发现。")
    document = document.replace("**基线版本**：", "**基线版本**：`c01cbeb6543329abb6f9f3c9e4a2b3161e2cd8c3`")
    document = document.replace("**受影响接口**：", "**受影响接口**：`pl.load_tile`")
    document = document.replace("- 兼容性结论：", "- 兼容性结论：新增可选参数后，旧调用 f(x=1) 仍能编译，兼容。")
    document = document.replace(
        "- 运行时 Host 侧性能分析结论：", "- 运行时 Host 侧性能分析结论：仅改声明，未改变启动路径。"
    )
    document = document.replace("**PyPTO Pro 取舍**：", "**PyPTO Pro 取舍**：沿用本仓对齐约束，补齐边界用例。")
    for name, verdict in (("CuTe DSL", "已找到实现"), ("cuTile", "仅文档或样例"),
                          ("Triton", "未找到"), ("CANNBot-DSL", "无法核实")):
        document = edit_row(document, name, {
            "结论": verdict,
            "版本与证据位置（或检索范围）": f"合成夹具 v1 的 {name} 对齐样例",
            "对应行为、实现方式与限制": "合成场景限定在地址对齐的输入",
        })
    headers = None
    lines = []
    for line in document.splitlines():
        if line.startswith("## "):
            headers = None
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if headers is None:
                headers = cells
            elif re.fullmatch(r"[A-Z]+-\d+", cells[0]):
                row = dict(zip(headers, cells))
                item_id = cells[0]
                if not cells[1]:
                    row[headers[1]] = "合成校验点"
                if item_id in ACTIVE:
                    for key in headers[3:]:
                        row[key] = "合成验证"
                    row["证据"] = "scripts/test_delivery.py"
                row["是否涉及"] = "涉及" if item_id in ACTIVE else "不涉及"
                row["说明"] = "门禁测试夹具：该项只用于验证结构和引用机制。"
                row["用例要求"] = "、".join(ACTIVE.get(item_id, []))
                row["豁免说明"] = ""
                if item_id == "COMP-01":
                    row.update({
                        "基线行为": "f(x)，旧调用 f(x=1) 可编译", "拟改行为": "f(x, y=0)，旧调用仍可编译",
                        "兼容性结论": "兼容", "迁移与验证": "无需迁移，原样编译 f(x=1)",
                    })
                if item_id == "CROSS-01":
                    row["关联分析项"] = "ORTH-06、PREC-01"
                line = "| " + " | ".join(row[key] for key in headers) + " |"
        lines.append(line)
    headers = ["用例编号", "关联分析项", "校验类别", "用例类型", "用例设计", "UT/ST", "预期结果", "状态", "说明"]
    rows = []
    for item_id, kinds in ACTIVE.items():
        for kind in kinds:
            rows.append([f"TC-{len(rows) + 1:03d}", item_id, "契约", kind, "给出合成输入，验证分析项描述的行为",
                         "UT", "符合对应分析契约", "未执行", "仅为门禁回归夹具，不执行生产行为"])
    tests = "# 合成用例设计\n\n## 用例\n\n" + markdown_table(headers, rows) + "\n"
    return "\n".join(lines) + "\n", tests


class AnalysisGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="delivery-gate-test-")
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.analysis, self.tests = complete_fixture()

    def run_gate(self, analysis=None, tests=None, flags=()):
        path = self.folder / "analysis.md"
        path.write_text(self.analysis if analysis is None else analysis, encoding="utf-8")
        command = [sys.executable, "-B", str(GATE), "--file", str(path), "--json"]
        if tests is not None:
            test_path = self.folder / "tests.md"
            test_path.write_text(tests, encoding="utf-8")
            command += ["--tests", str(test_path)]
        result = subprocess.run([*command, *flags], text=True, capture_output=True, cwd=self.folder, check=False)
        findings = json.loads(result.stdout) if result.stdout else []
        return result, findings

    def assert_accepts(self, analysis=None, tests=None):
        result, findings = self.run_gate(analysis, tests)
        self.assertEqual(result.returncode, 0, result.stderr or findings)
        self.assertEqual(findings, [])

    def assert_rejects(self, analysis=None, tests=None, rule=None, contains=None):
        result, findings = self.run_gate(analysis, tests)
        self.assertEqual(result.returncode, 1, result.stderr or result.stdout)
        if rule:
            self.assertIn(rule, {item["rule_id"] for item in findings}, findings)
        if contains:
            self.assertTrue(any(contains in item["message"] for item in findings), findings)

    def test_complete_analysis_and_test_plan(self):
        self.assert_accepts()
        self.assert_accepts(tests=self.tests)

    def test_compatibility_comparison_and_legacy_sheet(self):
        legacy = self.analysis
        for field in ("基线行为", "拟改行为", "兼容性结论", "迁移与验证"):
            with self.subTest(field=field):
                self.assert_rejects(edit_row(self.analysis, "COMP-01", {field: ""}), rule="PRA-003", contains=field)
                self.assert_rejects(without_column(self.analysis, "接口兼容性", field), rule="PRA-003", contains=field)
                legacy = without_column(legacy, "接口兼容性", field)
        old_names = ("旧调用是否仍合法", "默认值语义是否变化", "多 overload 歧义", "参数间互斥/依赖", "打印/序列化表示")
        for index, name in enumerate(old_names, 1):
            item_id = f"COMP-{index:02d}"
            legacy = edit_row(legacy, item_id, {"项": name})
            self.assert_rejects(edit_row(self.analysis, item_id, {"项": name}), rule="PRA-003", contains=item_id)
        self.assert_accepts(legacy, self.tests)
        self.assert_accepts(section_edit(legacy, "最终分析结论", lambda _: ""), self.tests)
        self.assert_rejects(without_column(legacy, "接口兼容性", "证据"), rule="PRA-003")
        self.assert_rejects(edit_row(legacy, "COMP-01", {"证据": ""}), rule="PRA-004")
        for value in ("", "兼容。"):
            with self.subTest(legacy_conclusion=value):
                bad = re.sub(r"^- 兼容性结论：.*$", f"- 兼容性结论：{value}", legacy, flags=re.M)
                self.assert_rejects(bad, rule="PRA-007", contains="兼容性结论")

    def test_damaged_compatibility_section_cannot_waive_final_report(self):
        sheet = section_edit(self.analysis, "最终分析结论", lambda _: "")
        cases = {
            "missing": section_edit(sheet, "接口兼容性", lambda _: ""),
            "missing_column": without_column(sheet, "接口兼容性", "迁移与验证"),
            "broken_rows": section_edit(sheet, "接口兼容性", lambda s: s.replace("| COMP-", "| bad | COMP-")),
        }
        for case, bad in cases.items():
            with self.subTest(case=case):
                self.assert_rejects(bad, rule="PRA-001", contains="缺少「最终分析结论」章节")

    def test_compatibility_summary_uses_only_valid_decisions(self):
        legacy = self.analysis
        for field in ("基线行为", "拟改行为", "兼容性结论", "迁移与验证"):
            legacy = without_column(legacy, "接口兼容性", field)
        for raw, expected, status in (
            (None, "旧版表，复用前补充兼容性分析", 0),
            ("", "待修正", 1),
            ("待确认", "待修正", 1),
            ("`兼容`", "兼容", 0),
            ("不兼容", "不兼容", 0),
        ):
            with self.subTest(raw=raw):
                path = self.folder / "analysis.md"
                sheet = legacy if raw is None else edit_row(self.analysis, "COMP-01", {"兼容性结论": raw})
                path.write_text(sheet, encoding="utf-8")
                result = subprocess.run([sys.executable, "-B", str(GATE), "--file", str(path), "--summary"],
                                        text=True, capture_output=True, check=False)
                self.assertEqual(result.returncode, status, result.stderr or result.stdout)
                self.assertIn(f"COMP-01 [功能] 公开入口与参数名称（{expected}）", result.stdout)

    def test_final_report_requires_both_conclusions_with_reasons(self):
        self.assert_rejects(section_edit(self.analysis, "最终分析结论", lambda _: ""), rule="PRA-001")
        for field in ("兼容性结论", "运行时 Host 侧性能分析结论"):
            for value in ("", "不涉及", "待确认", "未实测", "无劣化", "兼容.", "不兼容！", "`无影响`!"):
                with self.subTest(field=field, value=value):
                    bad = re.sub(rf"^- {field}：.*$", f"- {field}：{value}", self.analysis, flags=re.M)
                    self.assert_rejects(bad, rule="PRA-007", contains=field)
        split = self.analysis.replace("- 兼容性结论：", "- 兼容性结论：\n  - ")
        self.assert_rejects(split, rule="PRA-007", contains="同一行")
        duplicate = self.analysis.replace("## 最终分析结论", "## 最终分析结论\n- 兼容性结论：第二份结论")
        result, _ = self.run_gate(duplicate)
        self.assertEqual(result.returncode, 2)

    def test_compatibility_decision_and_pending_migration(self):
        change = edit_row(self.analysis, "COMP-01", {
            "拟改行为": "f(value)，旧关键字 x 无法绑定，编译失败", "兼容性结论": "不兼容",
            "迁移与验证": "验证旧关键字报错和 f(value=1) 编译成功", "说明": "夹具模拟已确认参数调整",
        })
        self.assert_accepts(change, self.tests)
        self.assert_rejects(edit_row(change, "COMP-01", {"兼容性结论": "待确认"}),
                            rule="PRA-003", contains="将「是否涉及」标为待确认")
        pending = edit_row(change, "COMP-01", {"是否涉及": "待确认", "用例要求": "", "说明": "旧调用可能失效"})
        self.assert_rejects(pending, rule="PRA-005")
        pending += "| COMP-01 | 是否允许旧调用失效 | 开发者 | 暂停签名变更 |\n"
        self.assert_accepts(pending, self.tests)
        self.assert_rejects(edit_row(pending, "COMP-01", {"兼容性结论": "兼容"}), rule="PRA-003")

    def test_runtime_performance_requires_active_orth16(self):
        analysis = edit_row(self.analysis, "IR-01", {"用例要求": "功能、性能"})
        self.assert_rejects(analysis, rule="PRA-013", contains="ORTH-16")
        pending = edit_row(analysis, "ORTH-16", {"是否涉及": "待确认"})
        pending += "| ORTH-16 | 端到端预算 | 开发者 | 仅设计性能用例 |\n"
        self.assert_accepts(pending)
        self.assert_accepts(edit_row(analysis, "ORTH-16", {"是否涉及": "涉及", "用例要求": "性能"}))

    def test_runtime_performance_requires_st_link_and_notes(self):
        analysis = edit_row(self.analysis, "ORTH-16", {"是否涉及": "涉及", "用例要求": "性能"})
        tests = self.tests + (
            "| TC-200 | ORTH-16 | 端到端 | 性能 | 同输入预热后逐次调用并同步 | ST-后冒烟 | "
            "P95 满足约定预算 | 未执行 | 等待上板 |\n"
        )
        self.assert_accepts(analysis, tests)
        self.assert_rejects(analysis, self.tests, rule="PRA-012", contains="ORTH-16")
        for field, value, rule in (("UT/ST", "UT", "PRA-003"), ("关联分析项", "IR-01", "PRA-006")):
            with self.subTest(field=field):
                self.assert_rejects(analysis, edit_row(tests, "TC-200", {field: value}), rule=rule, contains="TC-200")
        passed = edit_row(tests, "TC-200", {"状态": "通过", "说明": ""})
        self.assert_rejects(analysis, passed, rule="PRA-003", contains="说明")
        self.assert_accepts(analysis, edit_row(passed, "TC-200", {"说明": "合成记录 P50/P95 均为 12/15 µs"}))

    def test_ut_only_distinguishes_host_checks_from_device_timings(self):
        flags = ("--design-only", "--ut-only")
        analysis = edit_row(self.analysis, "ORTH-16", {"是否涉及": "涉及", "用例要求": "性能"})
        tests = self.tests + (
            "| TC-200 | ORTH-16 | 启动 | 性能 | 预热后逐次同步 | ST | P95 满足预算 | 未执行 | 待上板 |\n"
        )
        for tier, message in (("UT", "请选择 ST 层级"), ("ST", "仅限 UT")):
            with self.subTest(tier=tier):
                result, issues = self.run_gate(analysis, edit_row(tests, "TC-200", {"UT/ST": tier}), flags)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertTrue(any(i["rule_id"] == "PRA-003" and message in i["message"] for i in issues), issues)
        host = edit_row(analysis, "ORTH-16", {"用例要求": "功能", "说明": "仅检查提交次数，未上板计时"})
        mock = edit_row(tests, "TC-200", {
            "用例类型": "功能", "UT/ST": "UT", "用例设计": "模拟提交入口", "预期结果": "只提交一次", "说明": "仅设计",
        })
        result, issues = self.run_gate(host, mock, flags)
        self.assertEqual(result.returncode, 0, issues)
        waived = edit_row(analysis, "ORTH-16", {"用例要求": "不需要", "豁免说明": "仅 UT，缺上板数据"})
        result, issues = self.run_gate(waived, self.tests, flags)
        self.assertEqual(result.returncode, 0, issues)

    def test_inconsistent_verdicts_and_waiver(self):
        for item, field, value in (("SCOPE-01", "允许/禁止", "允许"), ("CF-01", "是否需适配", "是")):
            with self.subTest(item=item):
                self.assert_rejects(edit_row(self.analysis, item, {field: value}), rule="PRA-003", contains=item)
        waived = edit_row(self.analysis, "IR-01", {"用例要求": "不需要", "豁免说明": "仅文档核验"})
        self.assert_accepts(waived)
        self.assert_rejects(edit_row(waived, "IR-01", {"用例要求": "不需要、异常"}), rule="PRA-012")

    def test_pending_child_requires_non_excluded_parent(self):
        analysis = edit_row(self.analysis, "CF-01", {"是否涉及": "待确认", "是否需适配": ""})
        analysis += "| CF-01 | 条件是否动态 | 接口负责人 | 暂停依赖条件的开发 |\n"
        self.assert_rejects(analysis, rule="PRA-013", contains="ORTH-05")
        analysis = edit_row(analysis, "ORTH-05", {"是否涉及": "待确认"})
        analysis += "| ORTH-05 | 缺少控制流约束 | 接口负责人 | 等待控制流契约 |\n"
        self.assert_accepts(analysis)

    def test_unresolved_case_is_design_only(self):
        analysis = edit_row(self.analysis, "PD-01", {"是否涉及": "待确认", "用例要求": ""})
        analysis += "| PD-01 | 缺少值域 | 接口负责人 | 暂停开发 |\n"
        self.assert_accepts(analysis, self.tests)
        for state in ("失败", "通过"):
            tests = edit_row(self.tests, "TC-004", {"状态": state})
            self.assert_rejects(analysis, tests, rule="PRA-006", contains="PD-01")

    def test_plan_scope_flags(self):
        flags = ("--design-only", "--ut-only")
        result, findings = self.run_gate(tests=self.tests, flags=flags)
        self.assertEqual(result.returncode, 0, result.stderr or findings)
        for field, value in (("状态", "通过"), ("状态", "失败"), ("UT/ST", "ST-前冒烟"), ("UT/ST", "ST")):
            with self.subTest(field=field, value=value):
                tests = edit_row(self.tests, "TC-001", {field: value})
                self.assert_accepts(tests=tests)
                result, findings = self.run_gate(tests=tests, flags=flags)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("PRA-003", {item["rule_id"] for item in findings})

    def test_plan_scope_flags_require_tests(self):
        for flags in (("--design-only",), ("--ut-only",), ("--design-only", "--ut-only")):
            with self.subTest(flags=flags):
                result, _ = self.run_gate(flags=flags)
                self.assertEqual(result.returncode, 2)
                self.assertIn("require --tests", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_scope_reports_each_invalid_cell_once(self):
        for field in ("UT/ST", "状态"):
            for value in ("", "FOO", "N/A"):
                with self.subTest(field=field, value=value):
                    tests = edit_row(self.tests, "TC-001", {field: value})
                    result, issues = self.run_gate(tests=tests, flags=("--design-only", "--ut-only"))
                    self.assertEqual(result.returncode, 1)
                    self.assertEqual([issue["rule_id"] for issue in issues], ["PRA-003"])
                    self.assertIn(field, issues[0]["message"])

    def test_inactive_rows_clear_all_details_and_evidence(self):
        for verdict in ("不涉及", "待确认"):
            document = self.analysis
            if verdict == "待确认":
                document = edit_row(document, "MOD-01", {"是否涉及": verdict})
                document += "| MOD-01 | 契约范围 | 负责人 | 暂停实现 |\n"
            self.assert_accepts(document)
            for field in ("修改点", "风险", "证据"):
                self.assert_rejects(edit_row(document, "MOD-01", {field: "残留内容"}),
                                    rule="PRA-003", contains=field)

    def test_waivers_and_summary(self):
        waived = edit_row(self.analysis, "RET-01", {"用例要求": "`不需要`", "豁免说明": "只核对已有契约"})
        self.assert_accepts(waived)
        self.assert_rejects(edit_row(waived, "RET-01", {"用例要求": "`不需要`、异常"}), rule="PRA-012")
        for requirement in ("", "不需要"):
            bad = edit_row(self.analysis, "RET-01", {"用例要求": requirement})
            path = self.folder / "analysis.md"
            path.write_text(bad, encoding="utf-8")
            result = subprocess.run([sys.executable, "-B", str(GATE), "--file", str(path), "--summary"],
                                    text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 1)
            self.assertNotIn("已豁免", result.stdout)
            self.assertIn("RET-01 [待修正]", result.stdout)

    def make_source_sheet(self):
        subprocess.run(["git", "init", "-q"], cwd=self.folder, check=True)
        src = self.folder / "src.py"
        src.write_text("first\nsecond\n", encoding="utf-8")
        (self.folder / "LICENSE").write_text("first\n\nthird\n", encoding="utf-8")
        (self.folder / "npu").write_text("device file\n", encoding="utf-8")
        for name in ("Makefile", "build", "test[__mix__(1, 1)]-entry.pypto.cce", "space name.cc"):
            (self.folder / name).write_text("first\nsecond\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=self.folder, check=True)
        subprocess.run([*TEST_GIT, "-c", "user.email=test@example.com", "-c", "user.name=test",
                        "commit", "-qm", "base"], cwd=self.folder, check=True)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.folder, text=True).strip()
        src.write_text("modified\n", encoding="utf-8")
        sheet = self.analysis.replace("c01cbeb6543329abb6f9f3c9e4a2b3161e2cd8c3", sha[:12])
        return sheet.replace("scripts/test_delivery.py", "src.py:1-2，npu:0"), sha[:12]

    def test_check_source_against_sheet_commit(self):
        flags = ("--verify-source",)
        sheet, sha = self.make_source_sheet()
        result, findings = self.run_gate(sheet, flags=flags)
        self.assertEqual(result.returncode, 0, result.stderr or findings)
        for ref in ("src.py:3", "missing.py:1", "src.py:2-1", "src.py:1、src.py:0", "无定位"):
            with self.subTest(ref=ref):
                result, findings = self.run_gate(edit_row(sheet, "PC-01", {"证据": ref}), flags=flags)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("PRA-004", {item["rule_id"] for item in findings})
        result, findings = self.run_gate(sheet.replace(sha, "0" * 40), flags=flags)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual({item["rule_id"] for item in findings}, {"PRA-008"})

    def test_source_reference_boundaries(self):
        sheet, _ = self.make_source_sheet()
        for evidence in (
            "test[__mix__(1, 1)]-entry.pypto.cce:1-2", "`space name.cc:2`", "Makefile:1、build:1",
            "src.py:1（1:2，18:45:24，rank:0，world_size:2，block_dim:16，davinci:0）",
            "`src.py:1` <https://ci.example.com:8443/job/1> [日志](https://ci:443/a.py:90)",
            "src.py:1 https://ci.example.com:8443/foo.py:99", "[src.py:1](./src.py)",
            "`src.py:1`、LICENSE:1、`src.py:2`", "`space name.cc`:1", "`示例`，src.py:1",
        ):
            with self.subTest(evidence=evidence):
                result, issues = self.run_gate(edit_row(sheet, "PC-01", {"证据": evidence}),
                                               flags=("--verify-source",))
                self.assertEqual(result.returncode, 0, issues)
        for bad in ("src.py:1-2-3", "src.py:1-", "src.py:1abc", "src.py:1.9", "src.py:1–99",
                    "src.py:1:99", "src.py:1～99", "build:3", "./missing:1", "`space name.cc:3`",
                    "wrong#LICENSE:1", "src.py:abc"):
            with self.subTest(bad=bad):
                row = edit_row(sheet, "PC-01", {"证据": "LICENSE:1、" + bad})
                result, issues = self.run_gate(row, flags=("--verify-source",))
                self.assertEqual(result.returncode, 1)
                self.assertEqual([x["rule_id"] for x in issues], ["PRA-004"])
        for note in ("rank:0", "1:2", "18:45:24", "https://ci.example.com:8443/job/1"):
            result, _ = self.run_gate(edit_row(sheet, "PC-01", {"证据": note}), flags=("--verify-source",))
            self.assertEqual(result.returncode, 1)

    def test_source_reference_code_notes(self):
        sheet, _ = self.make_source_sheet()
        flags = ("--verify-source",)
        notes = ("PipeType::MTE2", "DataType::FP16 / NpuArch::DAV_3510", "tests/foo.py::Test::test_op",
                 "`tests/foo.py::test_op`", "`PipeType::MTE2`", "`dst[64:96]`", "`dst[64:96:2]`")
        for note in notes:
            with self.subTest(note=note):
                evidence = f"`src.py:1-2`（{note}），`space name.cc`:1"
                result, issues = self.run_gate(edit_row(sheet, "PC-01", {"证据": evidence}), flags=flags)
                self.assertEqual(result.returncode, 0, issues)
                result, issues = self.run_gate(edit_row(sheet, "PC-01", {"证据": note}), flags=flags)
                self.assertEqual(result.returncode, 1)
                self.assertEqual([x["rule_id"] for x in issues], ["PRA-004"])
                self.assertIn("需引用基线仓根相对路径及行号", issues[0]["message"])
        for bad in ("`src.py:1:99`", "src.py:1-2-3", "`src.py:1-`", "`space name.cc`:3"):
            with self.subTest(bad=bad):
                evidence = f"LICENSE:1，`dst[64:96]`，{bad}"
                result, issues = self.run_gate(edit_row(sheet, "PC-01", {"证据": evidence}), flags=flags)
                self.assertEqual(result.returncode, 1)
                self.assertEqual([x["rule_id"] for x in issues], ["PRA-004"])
                self.assertIn(bad.replace("`", ""), issues[0]["message"])

    def test_implementation_location_does_not_replace_baseline_evidence(self):
        sheet, _ = self.make_source_sheet()
        row = edit_row(sheet, "PC-01", {"说明": "实现（工作区）src.py:99", "证据": "src.py:2"})
        result, issues = self.run_gate(row, flags=("--verify-source",))
        self.assertEqual(result.returncode, 0, issues)

    def test_source_paths_are_root_relative_and_distinct_from_devices(self):
        sheet, _ = self.make_source_sheet()
        self.folder = self.folder / "subdir"
        self.folder.mkdir()
        flags = ("--verify-source",)
        for ref in ("LICENSE:1", "build:1", "./LICENSE:3", "./src.py:2", "./npu:1",
                    "src.py:1、LICENSE:1-3，cuda:0、NPU:1"):
            with self.subTest(ref=ref):
                result, findings = self.run_gate(edit_row(sheet, "PC-01", {"证据": ref}), flags=flags)
                self.assertEqual(result.returncode, 0, result.stderr or findings)
        for ref in ("npu:1、cuda:1", "src.py:1、LICENSE:4", "src.py:1、LICENSE:2", "src.py:1、MISSING:1",
                    "src.py:1、../src.py:1", "src.py:1、subdir/../LICENSE:1", "src.py:1、/LICENSE:1"):
            with self.subTest(ref=ref):
                result, findings = self.run_gate(edit_row(sheet, "PC-01", {"证据": ref}), flags=flags)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertTrue(any(f["rule_id"] == "PRA-004" and "PC-01" in f["message"] for f in findings))

    def test_missing_sections_are_rejected(self):
        for title in ("竞品实现调研", "参数-常量", "参数-动态", "返回值与类型影响", "接口兼容性", "IR影响",
                      "平台与缓存", "精度表态", "特性交叉"):
            with self.subTest(title=title):
                self.assert_rejects(section_edit(self.analysis, title, lambda _: ""), rule="PRA-001")

    def test_missing_fixed_rows_are_rejected(self):
        for item in ("MOD-01", "ORTH-01", "SCOPE-01", "CF-01", "RET-02", "COMP-02", "IR-02", "PREC-02", "PLAT-02"):
            with self.subTest(item=item):
                self.assert_rejects(re.sub(r"^\| " + item + r" .+\n", "", self.analysis, flags=re.M), rule="PRA-001")

    def test_research_requires_distinct_competitors_and_complete_rows(self):
        row = next(line for line in self.analysis.splitlines() if line.startswith("| Triton |"))
        for replacement in ("", row + "\n" + row, row.replace("Triton", "cuTile"), "| Triton |  |  |  |"):
            with self.subTest(replacement=replacement):
                self.assert_rejects(self.analysis.replace(row, replacement), rule="PRA-014")
        for field, value in (("结论", "可能支持"), ("版本与证据位置（或检索范围）", "N/A"),
                             ("对应行为、实现方式与限制", "")):
            with self.subTest(field=field):
                self.assert_rejects(edit_row(self.analysis, "Triton", {field: value}), rule="PRA-014")
        self.assert_accepts(edit_row(self.analysis, "Triton", {"结论": "明确不支持"}))

    def test_research_requires_decision_including_for_original_template(self):
        label = "**PyPTO Pro 取舍**"
        self.assert_accepts(self.analysis.replace(label + "：", label + "\n\n"))
        self.assert_accepts(self.analysis.replace(label + "：", label + "：\n\n"))
        for blank in ("", label, label + "：无", label + "\n<!-- 取舍另议 -->"):
            with self.subTest(blank=blank):
                self.assert_rejects(re.sub(r"^\*\*PyPTO Pro 取舍\*\*：.*$", blank, self.analysis, flags=re.M),
                                    rule="PRA-014", contains="取舍")

    def test_research_waiver_requires_internal_contract_and_specific_reason(self):
        blank = re.sub(r"^\| (CuTe DSL|cuTile|Triton|CANNBot-DSL) \|.*$", r"| \1 |  |  |  |",
                       self.analysis, flags=re.M)
        internal = blank.replace("`pl.load_tile`", "不涉及公开接口：仅补测现有加载边界")
        self.assert_rejects(internal, rule="PRA-014")
        waiver = "**PyPTO Pro 取舍**：免调研：按现有加载对齐约束验证边界"

        def set_waiver(doc):
            return re.sub(r"^\*\*PyPTO Pro 取舍\*\*：.*$", waiver, doc, flags=re.M)

        self.assert_rejects(set_waiver(blank), rule="PRA-014", contains="不涉及公开接口")
        valid = set_waiver(internal)
        self.assert_accepts(valid, self.tests)
        self.assert_rejects(valid.replace("按现有加载对齐约束验证边界", "具体原因"), rule="PRA-014")
        self.assert_rejects(valid.replace("| Triton |  |  |  |", ""), rule="PRA-014", contains="Triton")
        self.assert_rejects(edit_row(valid, "cuTile", {"结论": "未找到"}), rule="PRA-014", contains="cuTile")

    def test_contract_fields_cannot_be_replaced_by_comments(self):
        for field in ("一句话契约", "明确不做", "成功判据"):
            with self.subTest(field=field):
                bad = re.sub(r"^- " + field + r"：.*$", "- " + field + "：", self.analysis, flags=re.M)
                bad = bad.replace("## 需求契约", "## 需求契约\n<!-- long comment with explanatory text -->")
                self.assert_rejects(bad, rule="PRA-007")

    def test_sha_must_be_in_baseline_field(self):
        bad = re.sub(r"^\*\*基线版本\*\*：.*$", "**基线版本**：", self.analysis, flags=re.M)
        bad = bad.replace("## 需求契约", "## 需求契约\nUnrelated hash: deadbeef")
        self.assert_rejects(bad, rule="PRA-008")

    def test_placeholder_interface_is_rejected_and_internal_work_is_allowed(self):
        self.assert_rejects(self.analysis.replace("`pl.load_tile`", "`pl.xxx`"), rule="PRA-009")
        self.assert_accepts(self.analysis.replace("`pl.load_tile`", "不涉及公开接口：只调整内部 IR 表示"))

    def test_evidence_column_and_value_are_required(self):
        self.assert_rejects(without_column(self.analysis, "IR影响", "证据"), rule="PRA-003")
        self.assert_rejects(edit_row(self.analysis, "IR-01", {"证据": ""}), rule="PRA-004")

    def test_pending_requires_complete_registration(self):
        pending = edit_row(self.analysis, "PD-01", {"是否涉及": "待确认", "用例要求": ""})
        self.assert_rejects(pending, rule="PRA-005")
        stale = edit_row(pending, "PD-01", {"用例要求": "正向、异常"})
        registration = "| PD-01 | 缺少运行期边界契约 | 接口负责人 | 暂停依赖边界的实现，继续其他分析 |\n"
        pending += registration
        self.assert_accepts(pending, self.tests)
        self.assert_rejects(stale + registration, self.tests, rule="PRA-003", contains="PD-01")
        self.assert_rejects(without_column(pending, "未决清单", "找谁确认"), rule="PRA-003")
        self.assert_rejects(pending.replace("接口负责人", ""), rule="PRA-010")

    def test_all_id_families_are_traceable_including_precision(self):
        self.assert_accepts(tests=self.tests)
        self.assert_rejects(tests=self.tests.replace("PREC-01", "PREC-99"), rule="PRA-006")

    def test_positive_no_error_text_does_not_count_as_negative(self):
        tests = edit_row(self.tests, "TC-003", {"用例类型": "正向", "用例设计": "合法输入，无异常，不报错"})
        self.assert_rejects(tests=tests, rule="PRA-012", contains="PC-01 缺少用例类型：异常")

    def test_each_constraint_needs_its_own_coverage(self):
        row = next(line for line in self.analysis.splitlines() if line.startswith("| PC-01 |"))
        analysis = self.analysis.replace(row, row + "\n" + row.replace("PC-01", "PC-02"))
        self.assert_rejects(analysis, self.tests, rule="PRA-012", contains="PC-02")

    def test_boundary_exemption_is_explicit(self):
        analysis = edit_row(self.analysis, "PC-01", {"用例要求": "正向、异常"})
        tests = re.sub(r"^\| TC-002 .+\n", "", self.tests, flags=re.M)
        self.assert_rejects(analysis, tests, rule="PRA-012")
        analysis = edit_row(analysis, "PC-01", {"豁免说明": "边界：布尔开关无数值相邻边界"})
        self.assert_accepts(analysis, tests)

    def test_empty_case_fields_and_missing_headers_fail(self):
        for field in ("关联分析项", "用例设计", "预期结果", "UT/ST", "状态", "说明"):
            with self.subTest(field=field):
                self.assert_rejects(tests=edit_row(self.tests, "TC-001", {field: ""}), rule="PRA-003")
        self.assert_rejects(tests=without_column(self.tests, "用例", "用例类型"), rule="PRA-003")

    def test_invalid_and_duplicate_case_ids_fail(self):
        self.assert_rejects(tests=re.sub(r"TC-\d+", "EXAMPLE", self.tests), rule="PRA-003")
        self.assert_rejects(tests=self.tests.replace("TC-002", "TC-001"), rule="PRA-003")

    def test_duplicate_analysis_id_does_not_overwrite_involved_row(self):
        row = next(line for line in self.analysis.splitlines() if line.startswith("| IR-01 |"))
        bad = self.analysis.replace(row, row + "\n" + row.replace("涉及", "不涉及"))
        self.assert_rejects(bad, self.tests, rule="PRA-003")

    def test_cross_references_must_be_real_and_involved(self):
        for refs in ("ORTH-06", "ORTH-06、PREC-99", "ORTH-06、PREC-02"):
            with self.subTest(refs=refs):
                self.assert_rejects(edit_row(self.analysis, "CROSS-01", {"关联分析项": refs}), rule="PRA-006")

    def test_escaped_pipes_and_reordered_columns_are_valid(self):
        analysis = edit_row(self.analysis, "IR-01", {"说明": "检查 `Tile\\|Scalar` 角色"})
        self.assert_accepts(analysis, self.tests)
        def reorder(section):
            lines = []
            for line in section.splitlines():
                if line.startswith("|"):
                    cells = line.strip("|").split("|")
                    cells[0], cells[1] = cells[1], cells[0]
                    line = "|" + "|".join(cells) + "|"
                lines.append(line)
            return "\n".join(lines) + "\n\n"
        self.assert_accepts(section_edit(self.analysis, "精度表态", reorder), self.tests)

    def test_bad_width_or_placeholders_in_tables_fail(self):
        bad = edit_row(self.analysis, "IR-01", {"说明": "Tile|Scalar"})
        self.assert_rejects(bad, rule="PRA-003")
        self.assert_rejects(edit_row(self.analysis, "IR-01", {"证据": "TODO"}), rule="PRA-011")

    def test_fenced_fake_section_cannot_fill_missing_real_section(self):
        analysis = section_edit(self.analysis, "IR影响", lambda part: "```markdown\n" + part + "```\n\n")
        self.assert_rejects(analysis, rule="PRA-001")

    def test_input_failures_return_two(self):
        result, _ = self.run_gate(self.analysis + "\n## 精度表态\n")
        self.assertEqual(result.returncode, 2)
        for name, content in (("missing.md", None), ("bad.md", b"\xff")):
            path = self.folder / name
            if content is not None:
                path.write_bytes(content)
            result = subprocess.run([sys.executable, "-B", str(GATE), "--file", str(path)],
                                    capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_unfilled_templates_are_rejected(self):
        self.assert_rejects((SKILL / "templates/requirement-analysis.md").read_text(encoding="utf-8"))
        self.assert_rejects(tests=(SKILL / "templates/test-plan.md").read_text(encoding="utf-8"))

    def test_no_tests_requires_explicit_exemption_and_no_pending_items(self):
        self.assert_rejects(self.analysis, self.tests + "\n无需用例：均已豁免\n", rule="PRA-006")
        analysis = self.analysis
        for item_id in ACTIVE:
            analysis = edit_row(analysis, item_id, {"是否涉及": "不涉及", "用例要求": ""})
        analysis = edit_row(analysis, "MOD-11", {"是否涉及": "涉及", "用例要求": "不需要",
                                                "豁免说明": "仅修改文档措辞，通过人工核对来源验证"})
        analysis = edit_row(analysis, "ORTH-30", {"是否涉及": "涉及", "用例要求": "不需要",
                                                 "豁免说明": "仅修改文档措辞，通过人工核对来源验证"})
        headers = self.tests.splitlines()[4:6]
        no_tests = "## 用例\n\n无需用例：纯文档措辞，人工核对来源。\n\n" + "\n".join(headers) + "\n"
        self.assert_accepts(analysis, no_tests)
        self.assert_rejects(analysis, no_tests.replace("纯文档措辞，人工核对来源。", "具体原因"), rule="PRA-006")
        self.assert_rejects(edit_row(analysis, "MOD-11", {"豁免说明": ""}), no_tests, rule="PRA-012")
        pending = edit_row(analysis, "PD-01", {"是否涉及": "待确认"})
        pending += "| PD-01 | 需确认是否改参数 | 接口负责人 | 暂停相关测试设计 |\n"
        self.assert_rejects(pending, no_tests, rule="PRA-006")

    def test_excluded_row_with_test_requirement_is_rejected(self):
        for req in ("正向、异常", "功能", "不需要"):
            with self.subTest(req=req):
                bad = edit_row(self.analysis, "SCOPE-01", {"用例要求": req})
                self.assert_rejects(bad, rule="PRA-003", contains="SCOPE-01")
                self.assert_rejects(bad, self.tests, rule="PRA-003", contains="SCOPE-01")

    def test_chinese_adjacent_todo_and_template_angle_placeholders_fail(self):
        # Chinese-adjacent TODO/FIXME must fail PRA-011, while ASCII identifiers like MY_TODO_HELPER pass.
        self.assert_rejects(edit_row(self.analysis, "PC-01", {"证据": "证据TODO补齐"}), rule="PRA-011")
        self.assert_rejects(edit_row(self.analysis, "PC-01", {"说明": "这里FIXME待改"}), rule="PRA-011")
        self.assert_accepts(edit_row(self.analysis, "PC-01", {"说明": "核对 MY_TODO_HELPER 与 ptr<StructType> 字段"}))
        # Template <原因>/<具体原因> and generic Chinese angle-bracket placeholders must be rejected.
        for bad_iface in ("不涉及公开接口：<原因>", "不涉及公开接口：<具体原因>", "不涉及公开接口：<待补充说明>",
                          "不涉及公开接口：具体原因", "不涉及公开接口：原因"):
            with self.subTest(bad_iface=bad_iface):
                doc = self.analysis.replace("**受影响接口**：`pl.load_tile`", f"**受影响接口**：{bad_iface}")
                self.assert_rejects(doc, self.tests, rule="PRA-009")
        self.assert_rejects(edit_row(self.analysis, "MOD-01", {"说明": "<原因>"}), rule="PRA-011")

    def test_autolink_evidence_and_unfilled_placeholders(self):
        url = "<https://gitcode.com/cann/pypto/blob/master/docs/TileType.md#约束说明>"
        for evidence in (url, "参见 " + url, url.replace("约束说明", "TODO列表"),
                         "<file:///tmp/约束说明.md>", "<mailto:docs@example.org>", "<MAILTO:docs@example.org>"):
            with self.subTest(evidence=evidence):
                self.assert_accepts(edit_row(self.analysis, "PC-01", {"证据": evidence}), self.tests)
        for evidence in ("对应实现见<函数名待填>", url + "，对照<函数名待填>"):
            with self.subTest(evidence=evidence):
                self.assert_rejects(edit_row(self.analysis, "PC-01", {"证据": evidence}), self.tests, rule="PRA-011")

    def test_colon_placeholders_and_empty_autolinks_are_reported(self):
        examples = ("<TODO:补齐>", "<FIXME:待填>", "<TBD:后续补齐>", "<TODO://补齐>",
                    "<ab:>", "<a:>", "<https://>", "<mailto:>", "<mailto://>")
        cases = [(value, edit_row(self.analysis, "PC-01", {"证据": value}), "PRA-004") for value in examples]
        reason = "不涉及公开接口：<TODO:原因>"
        cases.extend([
            ("MOD-01", edit_row(self.analysis, "MOD-01", {"说明": "<FIXME:待填>"}), "PRA-003"),
            (reason, self.analysis.replace("`pl.load_tile`", reason), "PRA-009"),
        ])
        for label, document, rule in cases:
            with self.subTest(label=label):
                result, findings = self.run_gate(document, self.tests)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertEqual({item["rule_id"] for item in findings}, {rule, "PRA-011"})

    def test_cross_table_consistency_pra013(self):
        # MOD-03 involved when all IR-* are not involved -> PRA-013
        no_ir = edit_row(self.analysis, "IR-01", {"是否涉及": "不涉及", "用例要求": ""})
        no_ir = edit_row(no_ir, "MOD-03", {"是否涉及": "涉及", "用例要求": "功能"})
        self.assert_rejects(no_ir, rule="PRA-013", contains="MOD-03")
        # MOD-04 involved without IR-06 -> PRA-013
        bad_pass = edit_row(self.analysis, "MOD-04", {"是否涉及": "涉及", "用例要求": "功能"})
        self.assert_rejects(bad_pass, rule="PRA-013", contains="IR-06")
        # MOD-09 involved without ORTH-24 -> PRA-013
        bad_aicpu = edit_row(self.analysis, "MOD-09", {"是否涉及": "涉及", "用例要求": "功能"})
        self.assert_rejects(bad_aicpu, rule="PRA-013", contains="ORTH-24")
        fixed_aicpu = edit_row(bad_aicpu, "ORTH-24", {"是否涉及": "涉及", "用例要求": "功能"})
        self.assert_accepts(fixed_aicpu)
        # ORTH-05 involved without any CF-* -> PRA-013
        bad_cf = edit_row(self.analysis, "ORTH-05", {"是否涉及": "涉及", "用例要求": "功能"})
        self.assert_rejects(bad_cf, rule="PRA-013", contains="CF-")
        # Reverse parent-child consistency: CF-01 / SCOPE-01 / PREC-01 involved require ORTH-05 / 04 / 29 active
        rev_cf = edit_row(self.analysis, "CF-01", {"是否涉及": "涉及", "是否需适配": "是", "用例要求": "功能"})
        self.assert_rejects(rev_cf, rule="PRA-013", contains="ORTH-05")
        rev_scope = edit_row(
            self.analysis, "SCOPE-01", {"是否涉及": "涉及", "允许/禁止": "允许", "用例要求": "正向、异常"}
        )
        self.assert_rejects(rev_scope, rule="PRA-013", contains="ORTH-04")
        rev_prec = edit_row(self.analysis, "ORTH-29", {"是否涉及": "不涉及", "用例要求": ""})
        self.assert_rejects(rev_prec, rule="PRA-013", contains="ORTH-29")
        # Extended child rows (e.g. CF-13) participate in both forward and reverse PRA-013 checks.
        ext_cf_parent_off = section_edit(
            self.analysis,
            "控制流",
            lambda part: part.rstrip()
            + ("\n| CF-13 | 扩展控制流场景 | 涉及 | 需适配 | 扩展场景说明 | "
               "python/pypto_pro/language/parser/_control_flow_parser.py:1 | 功能 |  |\n\n"),
        )
        self.assert_rejects(ext_cf_parent_off, rule="PRA-013", contains="ORTH-05")
        ext_cf_parent_on = edit_row(ext_cf_parent_off, "ORTH-05", {"是否涉及": "涉及", "用例要求": "功能"})
        self.assert_accepts(ext_cf_parent_on)
        # Struct dump ordering only: MOD-03 + IR-07 involved without MOD-04 / IR-06 -> accepted
        dump_only = edit_row(self.analysis, "MOD-03", {"是否涉及": "涉及", "用例要求": "功能"})
        dump_only = edit_row(dump_only, "IR-01", {"是否涉及": "不涉及", "用例要求": ""})
        dump_only = edit_row(dump_only, "IR-07", {"是否涉及": "涉及", "用例要求": "功能"})
        self.assert_accepts(dump_only)
        # Out-of-range IR-99 cannot satisfy MOD-03 -> IR-01..IR-09 fixed-set check
        extra_ir = section_edit(
            no_ir,
            "IR影响",
            lambda part: part.rstrip()
            + "\n| IR-99 | 额外自定义项 | 涉及 | 附加说明 | python/pypto_pro/ir/op/memory_ops.py:1 | 功能 |  |\n\n",
        )
        self.assert_rejects(extra_ir, rule="PRA-013", contains="MOD-03")

    def test_separator_only_references_fail(self):
        orphan_case = (
            self.tests.rstrip()
            + "\n| TC-099 | 、 | IR影响 | 功能 | 孤立用例 | UT | 预期通过 | 未执行 | 尚未执行 |\n"
        )
        self.assert_rejects(self.analysis, orphan_case, rule="PRA-006")
        orphan_pending = self.analysis.rstrip() + "\n| 、 | 缺少待确认引用 | 负责人 | 暂缓 |\n"
        self.assert_rejects(orphan_pending, self.tests, rule="PRA-005")

    def test_preamble_placeholder_fails_pra011_but_comments_and_fences_ignored(self):
        bad = "# 需求分析单：样例\n\nTODO 验收说明\n\n" + self.analysis.split("\n", 1)[1]
        self.assert_rejects(bad, self.tests, rule="PRA-011")
        ok = (
            "# 需求分析单：样例\n\n<!-- TODO 注释忽略 -->\n```text\nTODO 围栏忽略\n```\n\n"
            + self.analysis.split("\n", 1)[1]
        )
        self.assert_accepts(ok, self.tests)

    def test_st_smoke_tiers_are_accepted_and_summarized(self):
        tests = edit_row(self.tests, "TC-001", {"UT/ST": "ST-前冒烟"})
        tests = edit_row(tests, "TC-002", {"UT/ST": "ST-后冒烟"})
        path = self.folder / "analysis.md"
        test_path = self.folder / "tests.md"
        path.write_text(self.analysis, encoding="utf-8")
        test_path.write_text(tests, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-B", str(GATE), "--file", str(path), "--tests", str(test_path), "--summary"],
            capture_output=True, text=True, cwd=self.folder, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        self.assertIn("前冒烟 1 / 后冒烟 1", result.stdout)
        self.assertIn("COMP-01 [功能] 公开入口与参数名称（兼容）", result.stdout)
        self.assertIn("兼容性结论：新增可选参数后，旧调用 f(x=1) 仍能编译，兼容。", result.stdout)
        self.assertIn("运行时 Host 侧性能分析结论：仅改声明，未改变启动路径。", result.stdout)
        self.assert_rejects(tests=edit_row(self.tests, "TC-001", {"UT/ST": "ST-未知"}), rule="PRA-003")

    def test_scope_requires_positive_and_negative_or_reasoned_exemption(self):
        analysis = edit_row(self.analysis, "ORTH-04", {"是否涉及": "涉及", "用例要求": "功能"})
        analysis = edit_row(analysis, "SCOPE-01", {"是否涉及": "涉及", "允许/禁止": "允许", "用例要求": "正向"})
        self.assert_rejects(analysis, rule="PRA-012")
        analysis = edit_row(analysis, "SCOPE-01", {"豁免说明": "异常：当前接口在所有可达作用域都合法"})
        self.assert_accepts(analysis)

    def test_interface_field_accepts_env_vars_and_cli(self):
        for iface in (
            "`@pl.struct`、`pl.array`、`pl.copy`",
            "`@pl.jit`、`@pl.vector_function`",
            "`PYPTO_SMOKE_STAGE`",
            "`env:VAR`",
            "`env:PATH`",
            "`env:PYPTOPRO_JIT_ARCH`",
            "`cli:pypto-compile`",
            "`cli:tools/pypto-compile`",
            "pl.load_tile/pl.store_tile",
            "`pl.load_tile` / `pl.store_tile`",
            "pl.load_tile/cli:tools/pypto-compile",
            "`cli:tools/pypto-compile`/`pl.store_tile`",
            "cli:tools/pypto-compile / pl.store_tile",
            "`pl.load_tile`、`PYPTO_SMOKE_STAGE`、`cli:tools/pypto-compile`",
        ):
            with self.subTest(iface=iface):
                doc = self.analysis.replace("**受影响接口**：`pl.load_tile`", f"**受影响接口**：{iface}")
                self.assert_accepts(doc, self.tests)
        for bad in ("`@pl.struct()`", "`@@pl.jit`", "`@env:VAR`", "`smoke`", "`pl.load_tile()`",
                    "`cli:--`", "`cli:/bad`", "`env:lower`", "`cli:build_ci.py``pl.load_tile`"):
            with self.subTest(bad=bad):
                doc = self.analysis.replace("**受影响接口**：`pl.load_tile`", f"**受影响接口**：{bad}")
                self.assert_rejects(doc, self.tests, rule="PRA-009")

    def test_interface_field_rejects_empty_slash_operands(self):
        for value in ("/pl.load_tile", "pl.load_tile/", "pl.load_tile///pl.store_tile",
                      "pl.load_tile / / pl.store_tile", "pl.load_tile、/pl.store_tile",
                      "`pl.load_tile` /", "cli:tools//build.py", "cli:tools/build.py/"):
            with self.subTest(value=value):
                doc = self.analysis.replace("**受影响接口**：`pl.load_tile`", f"**受影响接口**：{value}")
                self.assert_rejects(doc, self.tests, rule="PRA-009")

    def test_expected_result_allows_backticked_none_but_rejects_bare_none_and_placeholders(self):
        ok_code = edit_row(self.tests, "TC-001", {"预期结果": "`None`"})
        self.assert_accepts(self.analysis, ok_code)
        ok_phrase = edit_row(self.tests, "TC-001", {"预期结果": "返回的选项值为 None"})
        self.assert_accepts(self.analysis, ok_phrase)
        bad_bare = edit_row(self.tests, "TC-001", {"预期结果": "None"})
        self.assert_rejects(self.analysis, bad_bare, rule="PRA-003", contains="代码标记")
        for placeholder in ("`N/A`", "`无`", "`-`", "`...`", "`none`", "`待定`", "` `", "` N/A `"):
            with self.subTest(placeholder=placeholder):
                bad_ph = edit_row(self.tests, "TC-001", {"预期结果": placeholder})
                self.assert_rejects(self.analysis, bad_ph, rule="PRA-003")
        # Rationale/explanation columns must still reject backticked None.
        self.assert_rejects(edit_row(self.analysis, "MOD-01", {"说明": "`None`"}), rule="PRA-003")
        for placeholder in ("` `", "` N/A `"):
            self.assert_rejects(edit_row(self.analysis, "PC-01", {"证据": placeholder}), rule="PRA-004")

    def test_execution_status_is_reported_without_claiming_runtime_success(self):
        tests = edit_row(self.tests, "TC-001", {"状态": "失败", "说明": "预期的运行期失败尚待修复"})
        self.assert_accepts(tests=tests)
        self.assert_rejects(tests=edit_row(tests, "TC-001", {"状态": "跳过"}), rule="PRA-003")

    def test_bare_empty_words_are_rejected(self):
        for word in ("无", "N/A", "none"):
            with self.subTest(word=word):
                self.assert_rejects(edit_row(self.analysis, "MOD-01", {"说明": word}), rule="PRA-003")

    def test_swapped_or_modified_fixed_row_names_fail(self):
        checks_data = json.loads((SKILL / "references/checks.json").read_text(encoding="utf-8"))
        mod_names = {item["id"]: item["name"] for item in checks_data["module_impacts"]}
        swapped = edit_row(self.analysis, "MOD-08", {"模块": mod_names["MOD-09"]})
        swapped = edit_row(swapped, "MOD-09", {"模块": mod_names["MOD-08"]})
        result, findings = self.run_gate(swapped, self.tests)
        self.assertEqual(result.returncode, 1, result.stderr or result.stdout)
        self.assertIn("PRA-003", {item["rule_id"] for item in findings})
        messages = "\n".join(item["message"] for item in findings)
        self.assertIn("MOD-08", messages)
        self.assertIn("MOD-09", messages)
        renamed = edit_row(self.analysis, "ORTH-03", {"特性": "自定义改名"})
        self.assert_rejects(renamed, self.tests, rule="PRA-003", contains="ORTH-03")
        # Backtick-wrapped fixed row name is normalized consistently with meaningful()/split_values().
        wrapped = edit_row(self.analysis, "SCOPE-01", {"作用域": "`Cube（section_cube）`"})
        self.assert_accepts(wrapped, self.tests)
        # Registered aliases (short/legacy labels) remain accepted, while cross-ID swaps still fail.
        for item_id, col, alias in (
            ("ORTH-17", "特性", "内存层级与容量（L1/L0A/L0B/L0C/UB/Bias/Scaling/ScaleLeft/ScaleRight/FB）"),
            ("ORTH-17", "特性", "内存层级与容量（L1/L0A/L0B/L0C/UB/Bias/Scaling/FB）"),
            ("CF-09", "控制流场景", "分支内赋值并在分支后使用"),
            ("CF-10", "控制流场景", "控制流中的返回值"),
            ("CF-10", "控制流场景", "控制流中的返回值（kernel 为 void ABI）"),
        ):
            with self.subTest(item_id=item_id, alias=alias):
                self.assert_accepts(edit_row(self.analysis, item_id, {col: alias}), self.tests)

    def test_legacy_target_and_codegen_rows_remain_usable(self):
        legacy = self.analysis
        for item, column, label in (
            ("MOD-05", "模块", "Codegen（CCE，Cube/Vector 双 target）"),
            ("ORTH-01", "特性", "目标架构（arch：3510 / 9201 / a5 别名）"),
            ("ORTH-08", "特性", "CV 自动分离（Cube/Vector 双 target 生成）"),
            ("IR-08", "项", "Printer / 字段描述符登记"),
        ):
            legacy = edit_row(legacy, item, {column: label})
        self.assert_accepts(legacy, self.tests)

    def test_orth17_lists_each_on_chip_space_once(self):
        checks = json.loads((SKILL / "references/checks.json").read_text(encoding="utf-8"))
        name = next(item["name"] for item in checks["orthogonality"] if item["id"] == "ORTH-17")
        labels = name.removeprefix("内存层级与容量（").removesuffix("）").split("/")
        header = (REPO / "framework/include/ir/memory_space.h").read_text(encoding="utf-8")
        enum = re.search(r"enum class MemorySpace\s*\{([^}]+)\}", header)
        self.assertIsNotNone(enum)
        spaces = re.findall(r"^\s*(\w+)", enum[1], re.M)
        display = {"Mat": "L1", "Left": "L0A", "Right": "L0B", "Acc": "L0C", "Vec": "UB", "Scaling": "Scaling（FB）"}
        self.assertCountEqual(labels, [display.get(s, s) for s in spaces if s not in ("DDR", "Local")])

    def test_checks_template_and_orthogonality_labels_match(self):
        checks_data = json.loads((SKILL / "references/checks.json").read_text(encoding="utf-8"))
        tmpl = (SKILL / "templates/requirement-analysis.md").read_text(encoding="utf-8")
        orth = (SKILL / "references/orthogonality.md").read_text(encoding="utf-8")
        tmpl_map = {}
        for line in tmpl.splitlines():
            m = re.match(r"^\|\s*([A-Z]+-\d+)\s*\|\s*([^|]+?)\s*\|", line)
            if m:
                tmpl_map[m.group(1)] = m.group(2).strip()
        for spec in checks_data["analysis_tables"]:
            key = spec.get("items")
            if not key:
                continue
            for item in checks_data[key]:
                self.assertEqual(tmpl_map.get(item["id"]), item["name"], f"template mismatch for {item['id']}")
        cf_map = {}
        for line in orth.splitlines():
            m = re.match(r"^\|\s*(CF-\d+)\s*\|\s*([^|]+?)\s*\|", line)
            if m:
                cf_map[m.group(1)] = m.group(2).strip()
        for item in checks_data["control_flow"]:
            self.assertEqual(cf_map.get(item["id"]), item["name"], f"orthogonality.md CF mismatch for {item['id']}")
        scope_names = []
        in_scope = False
        for line in orth.splitlines():
            if line.startswith("## 作用域子表"):
                in_scope = True
            elif line.startswith("## ") and in_scope:
                break
            elif in_scope and line.startswith("|") and not line.startswith(("| 作用域", "|---")):
                scope_names.append(line.strip("|").split("|")[0].strip().strip("`"))
        self.assertEqual(scope_names, [item["name"] for item in checks_data["scopes"]])

    def test_documented_joint_gates_forward_source_and_scope_flags(self):
        seen = set()
        for doc in SKILL.rglob("*.md"):
            for line in doc.read_text(encoding="utf-8").splitlines():
                match = re.match(r"\s*python3\s+\S+/(check_analysis|scan_test_coverage)\.py\s", line)
                if not match or (match[1] == "check_analysis" and "--tests" not in line):
                    continue
                with self.subTest(doc=doc.name, command=line):
                    self.assertIn("--tests ", line)
                    self.assertIn('"${source_flags[@]}"', line)
                    self.assertIn('"${scope_flags[@]}"', line)
                seen.add(match[1])
        self.assertEqual(seen, {"check_analysis", "scan_test_coverage"})

    def test_summary_flag_prints_handoff_overview(self):
        path = self.folder / "analysis.md"
        test_path = self.folder / "tests.md"
        path.write_text(self.analysis, encoding="utf-8")
        test_path.write_text(self.tests, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-B", str(GATE), "--file", str(path), "--tests", str(test_path), "--summary"],
            capture_output=True, text=True, cwd=self.folder, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        self.assertIn("=== 覆盖摘要 ===", result.stdout)
        self.assertIn("PC-01", result.stdout)
        self.assertIn("用例统计：", result.stdout)


class FeatureLinksTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("feature_links_mod", str(LINKS))
        cls.links = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.links)

    def test_documented_feature_inputs(self):
        for text in ("dtype", "tile layout", "pl.move", "TILE LAYOUT"):
            with self.subTest(text=text):
                result = subprocess.run([sys.executable, "-B", str(LINKS), "--feature", text],
                                        capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("layout", result.stdout)
                self.assertIn("ORTH-", result.stdout)

    def test_repeatable_features_and_new_pro_nodes(self):
        result = subprocess.run(
            [sys.executable, "-B", str(LINKS), "--feature", "aicpu", "--feature", "reinterpret"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("depth=1", result.stdout)
        self.assertIn("ORTH-24", result.stdout)
        self.assertIn("ORTH-17", result.stdout)
        self.assertIn("重点核对的 ORTH 编号：", result.stdout)
        self.assertNotIn("## 别名", result.stdout)

    def test_aliases_flag_and_runtime_aliases(self):
        result = subprocess.run(
            [sys.executable, "-B", str(LINKS), "--feature", "pl.Ptr", "--feature", "stream", "--aliases"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("## 别名", result.stdout)
        self.assertIn("sanitizer", result.stdout)

    def test_list_includes_orth_ids(self):
        result = subprocess.run([sys.executable, "-B", str(LINKS), "--list"],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("aicpu\t[ORTH-24]", result.stdout)
        self.assertIn("valid_shape\t[ORTH-21]", result.stdout)

    def test_unknown_api_and_invalid_depth_are_rejected(self):
        for args in (("--feature", "pl.unknown_move"), ("--feature", "pl.extract"),
                     ("--feature", "pl.Tiling"), ("--feature", "dtype", "--depth", "-1")):
            with self.subTest(args=args):
                result = subprocess.run([sys.executable, "-B", str(LINKS), *args],
                                        capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 2, result.stdout)

    def test_keep_matches_and_report_each_unknown_query(self):
        cmd = [sys.executable, "-B", str(LINKS), "--feature", "pl.unknown", "--feature", "pl.TileType",
               "--feature", "vf.unknown", "--feature", "vf.update_mask", "--detail"]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)
        for name in ("pl.unknown", "vf.unknown"):
            self.assertIn(name, result.stderr)
        for name in ("**layout**", "**simt_vf**"):
            self.assertIn(name, result.stdout)

    def test_partial_and_repeated_queries_keep_single_seed_depth(self):
        for extra, code in (("pl.unknown", 2), ("pl.TileType", 0)):
            result = subprocess.run([sys.executable, "-B", str(LINKS), "--feature", extra,
                                     "--feature", "pl.TileType"], capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, code)
            self.assertEqual(result.stdout.splitlines()[0], "# 特性联想：pl.TileType（depth=2）")
            if code:
                self.assertIn("未命中", result.stdout)
                self.assertIn(extra, result.stderr)

    def test_delivery_feature_contracts(self):
        features = self.links.load_links()
        for name in ("matmul", "elementwise", "pl.gather", "pl.matmul_mx"):
            self.assertIn("tile_compute", self.links.resolve(features, name))
        for name in ("pld.Channel.write", "pld.Channel.atomic_cas", "pld.BufferChannel.read"):
            self.assertIn("dist", self.links.resolve(features, name))
        self.assertLessEqual({"index", "alignment", "dtype_bitwidth", "tile_alias", "pipeline", "sanitizer"},
                             set(features["tile_compute"]["links"]))
        self.assertLessEqual({"jit", "memory", "sanitizer", "super_kernel", "tilingkey", "datatype",
                              "explicit_sync", "layout"}, set(features["device_export"]["links"]))

    def test_source_path_matching_uses_whole_suffixes(self):
        features = self.links.load_links()
        for query, expected in (
            ("runtime/pipeline/_cross_core_scanner.py", {"pipeline", "valid_shape", "tensor_group"}),
            ("codegen/unified/unified_codegen_cpp.cpp", {"unified_codegen"}),
            ("wrong_dir/pipeline/missing.py", set()),
            ("wrong_dir/pipeline/missing.py 和 pl.copy", {"aggregate_types"}),
            ("pl.copy/pl.numel", {"aggregate_types", "aicpu"}),
        ):
            with self.subTest(query=query):
                self.assertEqual(set(self.links.resolve(features, query)), expected)

    def test_host_launch_features_reach_performance_at_depth_one(self):
        features = self.links.load_links()
        for key in ("jit", "exception_dump", "graph_capture"):
            with self.subTest(key=key):
                reached = self.links.walk(features, [key], depth=1)
                self.assertEqual(reached["performance"][0], 1)
                self.assertIn("ORTH-16", features["performance"]["orth"])

    def test_api_aliases_match_public_exports_and_methods(self):
        language = REPO / "python/pypto_pro/language"
        if not language.is_dir():
            self.skipTest("PyPTO sources unavailable")
        features = self.links.load_links()
        aliases = {name.lstrip("@") for entry in features.values() for name in entry["aliases"]}
        for prefix, module, owner in (
            ("pl", "__init__", None),
            ("pld", "distribute", None),
            ("pld.Channel", "distribute", "Channel"),
            ("pld.BufferChannel", "distribute", "BufferChannel"),
            ("pl.simt", "_simt_api", "Simt"),
            ("pl.system", "_system_api", "System"),
            ("vf", "_vf_api", "Vf"),
        ):
            with self.subTest(prefix=prefix):
                tree = ast.parse((language / f"{module}.py").read_text(encoding="utf-8"))
                if owner:
                    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
                    public = {n.name for n in cls.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")}
                else:
                    exports = next(n for n in tree.body if isinstance(n, ast.Assign)
                                   and getattr(n.targets[0], "id", None) == "__all__")
                    public = set(ast.literal_eval(exports.value)) - {"parser", "system"}
                registered = {name for name in aliases if name.rpartition(".")[0] == prefix}
                self.assertEqual(registered, {f"{prefix}.{name}" for name in public})

    def test_feature_seeds_reach_actual_consumers(self):
        features = self.links.load_links()
        for query, seed, consumers in (
            ("5101", "arch", {"cv_split", "auto_mutex", "layout"}),
            ("CV分离", "cv_split", {"scope", "validate_target_ops", "codegen"}),
            ("pl.make_tensor_group", "tensor_group", {"pipeline", "stride", "explicit_sync"}),
            ("pl.inline", "scope", {"simt_vf", "validate_target_ops"}),
            ("pl.numel", "aicpu", {"scope", "launch"}),
            ("pl.copy", "aggregate_types", {"control_flow", "launch", "codegen"}),
            ("pld.Window.channel_at", "dist", {"simt_vf", "aggregate_types"}),
            ("pl.AlgoMode", "precision", {"tile_compute", "codegen"}),
            ("tiling_mode", "tiling_data", {"launch", "jit", "codegen"}),
            ("UnifiedCodeGenCpp", "unified_codegen", {"io_text", "codegen"}),
            ("replay_committed_regions", "sanitizer", {"launch"}),
        ):
            with self.subTest(query=query):
                self.assertIn(seed, self.links.resolve(features, query))
                reached = self.links.walk(features, [seed], depth=1)
                self.assertLessEqual(consumers, {key for key, (distance, _) in reached.items() if distance == 1})

    def test_feature_links_json_covers_all_orth_and_is_symmetric(self):
        links_data = json.loads((SKILL / "references/feature-links.json").read_text(encoding="utf-8"))["features"]
        checks_data = json.loads((SKILL / "references/checks.json").read_text(encoding="utf-8"))
        all_orth = {item["id"] for item in checks_data["orthogonality"]}
        covered = {orth for entry in links_data.values() for orth in entry.get("orth", [])}
        self.assertEqual(all_orth, covered)
        for src, entry in links_data.items():
            for dst in entry["links"]:
                self.assertIn(src, links_data[dst]["links"], f"Asymmetric edge: {src} -> {dst}")

        dump_links = set(links_data["data_dump"]["links"])
        self.assertTrue({"datatype", "dtype_bitwidth", "layout", "memory", "precision"} <= dump_links)
        self.assertTrue({"arch", "launch", "graph_capture"} <= set(links_data["profiling"]["links"]))

    def test_detail_flag_and_new_nodes_work(self):
        for query, expect in (("pl.mark_stamp", "profiling"), ("pl.struct", "aggregate_types"),
                              ("StructType", "aggregate_types"), ("local.alloc", "aggregate_types"),
                              ("ptr.load", "aggregate_types"), ("pl.array", "aggregate_types"),
                              ("为pl.array增加边界检查", "aggregate_types"),
                              ("pl.array增加边界检查", "aggregate_types"), ("pl.jit", "jit"),
                              ("pl.make_tile_group", "tile_alias"), ("pl.vector_function", "simt_vf"),
                              ("pl.TileType", "layout"),
                              ("pl.img2col", "layout"), ("pl.Img2ColConfig", "layout"),
                              ("pl.system.set_hf32_round_mode", "precision"),
                              ("pl.set_ctrl_spr", "validate_target_ops"),
                              ("pl.ssbuf_load", "aggregate_types"), ("pl.ssbuf_store", "aggregate_types"),
                              ("pl.ssbuf_load", "alignment"), ("debug_line_info", "diagnostics"),
                              ("npugraph", "graph_capture"), ("pl.atomic_add", "atomics"),
                              ("PGOVFRun", "simt_vf")):
            with self.subTest(query=query, expect=expect):
                result = subprocess.run(
                    [sys.executable, "-B", str(LINKS), "--feature", query, "--depth", "1", "--detail"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                seed_line = next(
                    (line for line in result.stdout.splitlines() if line.startswith("起点：")),
                    "",
                )
                self.assertIn(expect, seed_line, result.stdout)
                self.assertIn("源码入口：", result.stdout)
                self.assertIn("测试重点：", result.stdout)

    def test_ascii_alias_boundary_avoids_prefix_or_dotted_false_hits(self):
        for bad in ("为foo.pl.array增加检查", "为pl.array_extra增加检查", "为pl.array.unknown增加检查",
                    "pl.ARRAY", "pl.img2colconfig", "pl.ARRAY增加边界检查"):
            with self.subTest(bad=bad):
                result = subprocess.run(
                    [sys.executable, "-B", str(LINKS), "--feature", bad, "--depth", "1"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 2, result.stdout)

    def test_mixed_language_alias_keeps_api_spelling_in_prose(self):
        features = {"fixture": {"aliases": ["pl.TileType 校验", "pl.Tensor Shape检查"]}}
        for query in ("pl.TileType 校验", "为pl.TileType 校验设计用例", "为pl.Tensor SHAPE检查增加用例"):
            with self.subTest(query=query):
                self.assertEqual(self.links.resolve(features, query), ["fixture"])
        for query in ("为pl.tiletype 校验设计用例", "为foo.pl.TileType 校验设计用例", "pl.TileType.extra 校验"):
            with self.subTest(query=query):
                self.assertEqual(self.links.resolve(features, query), [])

    def test_sync_html_helper_updates_embedded_features_from_json(self):
        with tempfile.TemporaryDirectory(prefix="sync-html-") as tmp:
            html_copy = Path(tmp) / "guide.html"
            html_copy.write_text("<script>const FEATURES = {\"stale\": {}}; const X = 1;</script>\n", encoding="utf-8")
            features = self.links.load_links()
            self.links.sync_html(features, html_path=html_copy)
            updated = html_copy.read_text(encoding="utf-8")
            pos = updated.find("const FEATURES = ") + len("const FEATURES = ")
            parsed, _ = json.JSONDecoder().raw_decode(updated[pos:])
            self.assertEqual(parsed, features)
            self.assertIn("; const X = 1;</script>", updated)

    def test_sync_html_rejects_invalid_band_or_render_fields_without_modifying_html(self):
        sample_html = self.links.HTML_PATH.read_text(encoding="utf-8")
        base = self.links.load_links()
        cases = (
            ("missing_band", lambda d: d["arch"].pop("band"), "band"),
            ("bool_band", lambda d: d["arch"].__setitem__("band", True), "band"),
            ("oob_band", lambda d: d["arch"].__setitem__("band", 5), "band"),
            ("neg_band", lambda d: d["arch"].__setitem__("band", -1), "band"),
            ("empty_label", lambda d: d["arch"].__setitem__("label", "  "), "label"),
            ("missing_why", lambda d: d["arch"].pop("why"), "why"),
            ("path_string", lambda d: d["arch"].update(code_entries="runtime/jit.py"), "code_entries"),
            ("path_number", lambda d: d["arch"].update(code_entries=[42]), "code_entries"),
            ("pitfall_string", lambda d: d["arch"].update(pitfalls="check the target"), "pitfalls"),
            ("pitfall_number", lambda d: d["arch"].update(pitfalls=[42]), "pitfalls"),
        )
        with tempfile.TemporaryDirectory(prefix="sync-html-invalid-") as tmp:
            html_copy = Path(tmp) / "guide.html"
            for name, mutate, expected_field in cases:
                with self.subTest(case=name):
                    html_copy.write_text(sample_html, encoding="utf-8")
                    broken = json.loads(json.dumps(base))
                    mutate(broken)
                    with self.assertRaises(ValueError) as ctx:
                        self.links.sync_html(broken, html_path=html_copy)
                    self.assertIn(expected_field, str(ctx.exception))
                    self.assertEqual(html_copy.read_text(encoding="utf-8"), sample_html)

    def test_sync_html_rejects_missing_feature_row_before_write(self):
        source = self.links.HTML_PATH.read_text(encoding="utf-8")
        broken = source.replace('data-feature="tensor_group"', 'data-feature="pipeline"')
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "guide.html"
            target.write_text(broken, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "data-feature"):
                self.links.sync_html(self.links.load_links(), html_path=target)
            self.assertEqual(target.read_text(encoding="utf-8"), broken)

    def test_html_embedded_features_match_feature_links_json(self):
        json_features = json.loads((SKILL / "references/feature-links.json").read_text(encoding="utf-8"))["features"]
        html = (SKILL / "references/pypto_pro_development_guide.html").read_text(encoding="utf-8")
        marker = "const FEATURES = "
        pos = html.find(marker)
        self.assertNotEqual(pos, -1, "Embedded FEATURES JSON block not found in HTML guide")
        html_features, _ = json.JSONDecoder().raw_decode(html[pos + len(marker):])
        self.assertEqual(html_features, json_features)
        self.assertCountEqual(re.findall(r'<tr data-feature="([^"]+)">', html), json_features.keys())

    def run_html_graph(self, html, queries):
        driver = r"""
const fs = require("fs");
const html = fs.readFileSync(0, "utf8");
const scriptSrc = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function makeClassList(el) {
  const set = new Set();
  return {
    add(...xs) { xs.forEach((x) => set.add(x)); },
    remove(...xs) { xs.forEach((x) => set.delete(x)); },
    toggle(x, force) {
      if (force === undefined) {
        if (set.has(x)) { set.delete(x); return false; }
        set.add(x); return true;
      }
      if (force) set.add(x); else set.delete(x);
      return Boolean(force);
    },
    contains(x) { return set.has(x); },
  };
}

function makeEl(tag, id) {
  const styleProps = {};
  let textVal = "";
  const el = {
    tagName: tag.toUpperCase(),
    id: id || "",
    className: "",
    get textContent() { return textVal; },
    set textContent(v) { textVal = String(v); this.children = []; },
    innerHTML: "",
    value: "",
    style: {
      setProperty(k, v) { styleProps[k] = String(v); },
      getPropertyValue(k) { return styleProps[k] || ""; },
    },
    children: [],
    attrs: {},
    listeners: {},
    get firstChild() { return this.children[0] || null; },
    appendChild(child) { this.children.push(child); return child; },
    removeChild(child) {
      const idx = this.children.indexOf(child);
      if (idx >= 0) this.children.splice(idx, 1);
      return child;
    },
    setAttribute(k, v) {
      this.attrs[k] = String(v);
      if (k === "class") this.className = String(v);
      if (k === "id") this.id = String(v);
    },
    getAttribute(k) { return this.attrs[k] ?? null; },
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
    dispatch(type, ev) { (this.listeners[type] || []).forEach((fn) => fn(ev || {})); },
    querySelectorAll() { return []; },
    querySelector() { return null; },
  };
  el.classList = makeClassList(el);
  return el;
}

const byId = {};
for (const id of [
  "themeToggle", "tocSearch", "expandAllCases", "collapseAllCases",
  "fgSvg", "fgDetail", "fgPresets", "fgSearch", "fgTitle",
  "fgToggleHop2", "fgToggleMulti", "fgReset", "navToggle", "sidebar",
]) {
  byId[id] = makeEl("div", id);
}
byId.fgBands = makeEl("script", "fgBands");
byId.fgBands.textContent = html.match(/<script id="fgBands"[^>]*>([\s\S]*?)<\/script>/)[1];

const store = {};
global.localStorage = {
  getItem(k) { return Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null; },
  setItem(k, v) { store[k] = String(v); },
};
global.IntersectionObserver = class {
  observe() {}
  disconnect() {}
};
let lastCopied = "";
global.window = {
  scrollY: 0,
  addEventListener() {},
  matchMedia() { return { matches: false }; },
};
Object.defineProperty(global, "navigator", {
  configurable: true,
  value: {
    clipboard: {
      writeText(text) {
        lastCopied = text;
        return Promise.resolve();
      },
    },
  },
});
global.document = {
  documentElement: makeEl("html"),
  body: makeEl("body"),
  getElementById(id) { return byId[id] || null; },
  createElement(tag) { return makeEl(tag); },
  createElementNS(_ns, tag) { return makeEl(tag); },
  querySelectorAll() { return []; },
  querySelector() { return null; },
};

eval(scriptSrc);

function collectNodes(el, out, className, expected) {
  if (el.attrs && el.attrs["data-key"] && el.classList.contains(className) === expected) {
    out.push(el.attrs["data-key"]);
  }
  for (const child of el.children || []) collectNodes(child, out, className, expected);
}

function findCmdBar(el) {
  if (el.className === "fg-cmd-bar" && el.children.length >= 2) {
    return el;
  }
  for (const child of el.children || []) {
    const found = findCmdBar(child);
    if (found) return found;
  }
  return null;
}

const out = {};
for (const query of JSON.parse(process.argv[1])) {
  lastCopied = "";
  byId.fgSearch.value = query;
  byId.fgSearch.dispatch("input", {});
  const visible = [];
  collectNodes(byId.fgSvg, visible, "is-search-miss", false);
  byId.fgSearch.dispatch("keydown", { key: "Enter" });
  const selected = [];
  collectNodes(byId.fgSvg, selected, "is-selected", true);
  const bar = findCmdBar(byId.fgDetail);
  if (bar) bar.children[1].dispatch("click", {});
  out[query] = { visible, selected, cmd: bar ? bar.children[0].textContent : "", copied: lastCopied };
}
process.stdout.write(JSON.stringify({queries: out, viewBox: byId.fgSvg.getAttribute("viewBox")}));
"""
        result = subprocess.run(
            ["node", "-e", driver, json.dumps(queries)], input=html, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    @unittest.skipUnless(shutil.which("node"), "node is required to test HTML graph script")
    def test_sync_and_renderer_share_graph_bands(self):
        html = self.links.HTML_PATH.read_text(encoding="utf-8")
        layout = re.search(r'<script id="fgBands"[^>]*>(.*?)</script>', html, re.S)
        bands = json.loads(layout[1])
        bands[0] = {"color": bands[0]["color"], "title": bands[0]["title"]}
        features = self.links.load_links()
        with tempfile.TemporaryDirectory(prefix="sync-graph-bands-") as tmp:
            page = Path(tmp) / "guide.html"
            for add_band in (False, True):
                if add_band:
                    features["jit"]["band"] = len(bands)
                    bands.append({"title": "New column", "color": "#789abc"})
                page.write_text(html.replace(layout[1], json.dumps(bands)), encoding="utf-8")
                self.links.sync_html(features, html_path=page)
                result = self.run_html_graph(page.read_text(encoding="utf-8"), ["jit"])
                self.assertEqual(result["queries"]["jit"]["selected"], ["jit"])
                self.assertEqual(result["viewBox"], f"0 0 {len(bands) * 192} 612")

    @unittest.skipUnless(shutil.which("node"), "node is required to test HTML graph script")
    def test_html_search_previews_and_selects_features_and_source_files(self):
        html = self.links.HTML_PATH.read_text(encoding="utf-8")
        features = self.links.load_links()
        expected = {
            "matmul": {"tile_compute"},
            "pld.Channel.nop": {"dist"},
            "pld.Channel.is_shared": set(),
            "@pl.struct": {"aggregate_types"},
            "pl.Array": {"aggregate_types"},
            "pl.sizeof": {"aggregate_types"},
            "pl.div": {"tile_compute", "precision"},
            "pl.make_tensor_group": {"tensor_group"},
            "pl.numel": {"aicpu"},
            "@pl.inline": {"scope"},
            "pl.copy 和 pl.array": {"aggregate_types"},
            "InvalidExpr": {"io_text"},
            "unified_core": {"cv_split"},
            "CV分离": {"cv_split"},
            "UCG-C++": {"unified_codegen"},
            "5101": {"arch"},
            "tiling_mode": {"tiling_data"},
            "elementwise": {"tile_compute"},
            "运行时性能": {"performance"},
            "端到端耗时": {"performance"},
            "pld.BufferChannel.write": {"dist"},
            "vf.update_mask": {"simt_vf", "dtype_bitwidth"},
            "vf.astype": {"simt_vf", "precision"},
            "vf.store_unalign_post": {"simt_vf", "alignment"},
            "vf.store_unalign_flush": set(),
            "pl.simt.atomic_add": {"simt_vf", "atomics"},
            "pld.barrier": {"dist"},
            "MemorySpace.Local": {"aggregate_types"},
            "FB": {"memory"},
            "Scaling": {"memory"},
            "Fixpipe Buffer": {"memory"},
            "MemorySpace.Scaling": {"memory"},
            "pl.MemorySpace.Scaling": {"memory"},
            "MemorySpace.FB": set(),
            "PtrType": {"aggregate_types"},
            "pl.make_tile": {"memory"},
            "pypto_pro.interop.export_device": {"device_export"},
            "pl.dump_data": {"data_dump"},
            "pl.mark_stamp": {"profiling"},
            "pl.pto_assert": {"device_debug"},
            "debug_obs": {"data_dump", "profiling", "device_debug"},
            "pl.system.sync_src": {"explicit_sync"},
            "pl.system.bar_all": {"explicit_sync"},
            "pl.system.bar_fix": {"explicit_sync"},
            "pl.system.wait_pre_task_end": {"explicit_sync"},
            "pl.system.set_next_task_start": {"explicit_sync"},
            "pl.ssbuf_load": {"alignment", "aggregate_types"},
            "pl.ssbuf_store": {"alignment", "aggregate_types"},
            "aicpu": {"aicpu"},
            "jit": {"jit"},
            "pl.array增加边界检查": {"aggregate_types"},
            "pl.array 和 fp8": {"aggregate_types", "dtype_bitwidth"},
            "为pl.unknown和dtype增加检查": {"datatype"},
            "pl.ARRAY 和 FP8": {"dtype_bitwidth"},
            "pl.array.unknown 和 fp8": {"dtype_bitwidth"},
            "@pl.jit": {"jit"},
            "v1.0 和 FP8": {"dtype_bitwidth"},
            "v1.0": set(),
            "pl.ARRAY": set(),
            "pl.array.unknown": set(),
            "为foo.pl.array增加检查": set(),
        }
        jit_files = {key for key, info in features.items() if any("/jit.py" in path for path in info["code_entries"])}
        self.assertGreater(len(jit_files), 1)
        expected.update({
            "runtime/kirin/compile_config.py": {"arch"},
            "torch_launch_adapter.cpp": {"launch", "performance"},
            "exception_dump_callback.cpp": {"exception_dump", "performance"},
            "backend_cce_local_ops.cpp": {"aggregate_types"},
            "elementwise_ops.py": {"tile_compute", "precision"},
            "sanitizer_runtime.py": {"sanitizer"},
            "jit.py": jit_files,
            "runtime/jit.py": jit_files,
            "io_text_dumper.cpp": {"io_text"},
            "io_text_loader.cpp 和 fp8": {"io_text", "dtype_bitwidth"},
            "wrong_dir/jit.py": set(),
            "wrong_dir/pipeline/missing.py": set(),
            "codegen/unified/unified_codegen_cpp.cpp": {"unified_codegen"},
            "wrong_dir/pipeline/missing.py 和 pl.copy": {"aggregate_types"},
            "jit.py.unknown": set(),
        })
        for query, keys in expected.items():
            with self.subTest(cli_file_or_api=query):
                self.assertEqual(set(self.links.resolve(features, query)), keys)
        data = self.run_html_graph(html, list(expected))["queries"]
        paths = [f"python/pypto_pro/ir/op/{kind}_ops.py" for kind in ("elementwise", "reduction", "matmul", "vector")]
        for name, result in self.run_html_graph(html, paths)["queries"].items():
            self.assertIn("tile_compute", result["selected"], name)
        for query, keys in expected.items():
            with self.subTest(html_query=query):
                self.assertEqual(set(data[query]["selected"]), keys)
                visible = set(keys)
                if query == "elementwise":
                    # The precision node also references elementwise_ops.py. Enter still selects only Tile compute.
                    visible.add("precision")
                elif query in ("jit", "aicpu", "Scaling", "matmul", "5101"):
                    visible.update(key for key, info in features.items() if any(
                        query.lower() in field.lower() for field in
                        (key, info["label"], info["why"], *info["aliases"], *info["code_entries"])
                    ))
                self.assertEqual(set(data[query]["visible"]), visible)
        for query, seed in (("elementwise", "tile_compute"), ("CV分离", "cv_split")):
            self.assertEqual(data[query]["copied"], data[query]["cmd"])
            self.assertEqual(re.findall(r"--feature (\w+)", data[query]["copied"]), [seed])
        for query in ("pl.ssbuf_load", "pl.ssbuf_store"):
            self.assertEqual(data[query]["copied"], data[query]["cmd"])
            self.assertIn("--feature alignment", data[query]["copied"])
            self.assertIn("--feature aggregate_types", data[query]["copied"])
        self.assertEqual(data["aicpu"]["copied"], data["aicpu"]["cmd"])
        self.assertIn("--feature aicpu", data["aicpu"]["copied"])
        self.assertNotIn("--feature scope", data["aicpu"]["copied"])

    @staticmethod
    def _find_conflict_markers(text: str) -> list[tuple[int, str]]:
        hits = []
        in_conflict = False
        for line_no, line in enumerate(text.splitlines(), 1):
            if re.match(r"^<{7} ", line):
                in_conflict = True
                hits.append((line_no, line[:40]))
            elif re.match(r"^\|{7} ", line):
                hits.append((line_no, line[:40]))
            elif re.match(r"^={7}$", line) and in_conflict:
                hits.append((line_no, line))
            elif re.match(r"^>{7} ", line):
                in_conflict = False
                hits.append((line_no, line[:40]))
        return hits

    def test_no_git_conflict_markers(self):
        # Markdown 7-equals setext heading underline must not false-positive.
        self.assertEqual(self._find_conflict_markers("Title\n=======\nBody\n"), [])
        self.assertEqual(
            len(self._find_conflict_markers("<<<<<<< HEAD\na\n=======\nb\n>>>>>>> branch\n")),
            3,
        )
        hits = []
        for path in sorted(SKILL.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for line_no, snippet in self._find_conflict_markers(text):
                hits.append(f"{path.relative_to(SKILL)}:{line_no}: {snippet.strip()}")
        self.assertEqual(hits, [], "Git conflict markers found:\n" + "\n".join(hits))

    def test_referenced_repo_paths_and_html_hrefs_exist(self):
        if not (REPO / "python").is_dir() or not (REPO / "framework").is_dir():
            self.skipTest("Skill is not located inside the PyPTO repository")

        def expand_braces(raw_path: str) -> list[str]:
            bm = re.search(r"\{([^}]+)\}", raw_path)
            if not bm:
                return [raw_path]
            prefix, suffix = raw_path[:bm.start()], raw_path[bm.end():]
            return [prefix + part + suffix for part in bm.group(1).split(",")]

        def path_exists_in_bases(candidate: str, bases: tuple[Path, ...]) -> bool:
            for base in bases:
                if "*" in candidate:
                    if any(base.glob(candidate)):
                        return True
                elif (base / candidate).exists():
                    return True
            return False

        doc_files = [SKILL / "SKILL.md"]
        doc_files.extend(sorted((SKILL / "references").glob("*.md")))
        doc_files.extend(sorted((SKILL / "references").glob("*.json")))
        doc_files.extend(sorted((SKILL / "references").glob("*.html")))
        doc_files.extend(sorted((SKILL / "templates").glob("*.md")))

        search_bases = (
            REPO,
            REPO / "python",
            REPO / "python/pypto_pro",
            REPO / "python/pypto_pro/language",
            REPO / "python/pypto_pro/runtime",
            REPO / "python/src",
            REPO / "python/tests",
            REPO / "framework/include",
            REPO / "framework/include/ir",
            REPO / "framework/include/pypto_pro",
            REPO / "framework/src",
            REPO / "framework/src/interface",
            REPO / "framework/src/interface/ir",
            REPO / "framework/src/interface/pypto_pro",
            REPO / "docs",
            SKILL,
            SKILL / "references",
        )
        missing = []
        full_path_re = re.compile(r"(?<![A-Za-z0-9_/-])(?:python|framework|docs|tools)/[A-Za-z0-9_./{},*<>-]+")
        ext_path_re = re.compile(
            r"(?<![A-Za-z0-9_/.:-])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.{},*<>-]+)+\.(?:py|cpp|h|hpp|md|json|pyi|html))\b"
        )
        bare_backend_re = re.compile(r"(?<![A-Za-z0-9_/.-])(backend_cce[A-Za-z0-9_{}*.-]+\.cpp)\b")
        url_re = re.compile(r"https?://[^\s)\"'<>]+")
        href_re = re.compile(r'href="([^"]+)"')
        for doc in doc_files:
            text = doc.read_text(encoding="utf-8")
            rel_doc = str(doc.relative_to(SKILL))
            for match in full_path_re.finditer(text):
                raw = match.group(0).rstrip(".,;:)`\"'")
                if "<" in raw or ">" in raw or "$" in raw:
                    continue
                for candidate in expand_braces(raw):
                    if not path_exists_in_bases(candidate, (REPO,)):
                        missing.append(f"{rel_doc}: {candidate}")

            sanitized = url_re.sub(" ", text)
            if doc.suffix == ".html":
                missing.extend(self._check_html_hrefs(doc, text, rel_doc))
                sanitized = href_re.sub(" ", sanitized)

            doc_bases = (doc.parent, *search_bases)
            for match in ext_path_re.finditer(sanitized):
                raw = match.group(1).rstrip(".,;:)`\"'")
                if "<" in raw or ">" in raw or "$" in raw:
                    continue
                for candidate in expand_braces(raw):
                    if candidate.startswith(("./", "../")):
                        if not (doc.parent / candidate).resolve().exists():
                            missing.append(f"{rel_doc} (rel): {candidate}")
                    elif not path_exists_in_bases(candidate, doc_bases):
                        missing.append(f"{rel_doc} (rel): {candidate}")

            backend_dir = (REPO / "framework/src/interface/pypto_pro/backend",)
            for match in bare_backend_re.finditer(sanitized):
                raw = match.group(1)
                for candidate in expand_braces(raw):
                    if not path_exists_in_bases(candidate, backend_dir):
                        missing.append(f"{rel_doc} (backend): {candidate}")

        links_data = json.loads((SKILL / "references/feature-links.json").read_text(encoding="utf-8"))["features"]
        for key, feat in links_data.items():
            for entry in feat.get("code_entries", []):
                m = re.match(r"^([^\s(]+(?:\s*/\s*[^\s(]+)*)(?:\s*\((.+)\))?$", entry.strip())
                if not m:
                    continue
                raw_paths, syms_str = m.group(1), m.group(2)
                base_dir = ""
                resolved_files = []
                for part in [p.strip() for p in raw_paths.split(" / ")]:
                    full_part = part if "/" in part or not base_dir else f"{base_dir}/{part}"
                    if "/" in part:
                        base_dir = str(Path(part).parent)
                    for cand in expand_braces(full_part):
                        p = REPO / cand
                        if not p.exists():
                            missing.append(f"feature-links.json[{key}]: {cand}")
                        else:
                            resolved_files.append(p)
                if syms_str and resolved_files:
                    code_files = [
                        f
                        for rp in resolved_files
                        for f in ([rp] if rp.is_file() else [x for x in rp.rglob("*") if x.is_file()])
                    ]
                    for tok in re.split(r"[/,、]", syms_str):
                        tok = tok.strip()
                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_:.]*", tok):
                            if not self._symbol_exists_in_files(tok, code_files):
                                missing.append(f"feature-links.json[{key}] missing symbol: {tok}")

        self.assertEqual(sorted(set(missing)), [], "Missing paths/symbols:\n" + "\n".join(sorted(set(missing))))

    @staticmethod
    def _parse_html_links_and_anchors(text: str) -> tuple[set[str], list[str]]:
        class _LinkParser(HTMLParser):
            def __init__(self):
                super().__init__(convert_charrefs=True)
                self.anchors: set[str] = set()
                self.hrefs: list[str] = []

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                for key, val in attrs:
                    if not val:
                        continue
                    if key == "id" or (tag == "a" and key == "name"):
                        self.anchors.add(val)
                    elif key == "href":
                        self.hrefs.append(val)

            handle_startendtag = handle_starttag

        parser = _LinkParser()
        parser.feed(text)
        parser.close()
        return parser.anchors, parser.hrefs

    @classmethod
    def _check_html_hrefs(cls, doc: Path, text: str, rel_doc: str) -> list[str]:
        problems = []
        own_anchors, hrefs = cls._parse_html_links_and_anchors(text)
        target_anchor_cache: dict[Path, set[str]] = {}
        for href in hrefs:
            if href.startswith(("http://", "https://", "mailto:", "javascript:")):
                continue
            if href.startswith("#"):
                anchor = href[1:]
                if anchor and anchor not in own_anchors:
                    problems.append(f"{rel_doc} anchor: {href}")
                continue
            path_part, _, frag = href.partition("#")
            target = (doc.parent / path_part).resolve()
            if not target.exists():
                problems.append(f"{rel_doc} href: {href}")
                continue
            if frag and target.suffix == ".html":
                anchors = target_anchor_cache.get(target)
                if anchors is None:
                    anchors, _ = cls._parse_html_links_and_anchors(
                        target.read_text(encoding="utf-8", errors="ignore")
                    )
                    target_anchor_cache[target] = anchors
                if frag not in anchors:
                    problems.append(f"{rel_doc} href anchor: {href}")
        return problems

    @staticmethod
    def _symbol_exists_in_py_source(symbol: str, src: str) -> bool:
        try:
            tree = ast.parse(src)
        except SyntaxError:
            return False
        def declarations(node, scope=""):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                yield node.name
                scope += node.name
                yield scope
                scope += "."
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Call) and dec.args:
                        decorator = getattr(dec.func, "id", None) or getattr(dec.func, "attr", None)
                        if decorator in ("op_impl", "op_impl_ast") and isinstance(dec.args[0], ast.Constant):
                            yield dec.args[0].value
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                yield scope + node.id
            elif isinstance(node, ast.alias):
                yield scope + (node.asname or node.name.split(".")[0])
            for child in ast.iter_child_nodes(node):
                yield from declarations(child, scope)

        return symbol in declarations(tree)

    @staticmethod
    def _symbol_exists_in_cpp_source(symbol: str, src: str) -> bool:
        # A quoted op name is a declaration only in a registration macro.
        ignore = r'/\*[\s\S]*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\''
        registration = r'\b(?:REGISTER_OP\s*\(|REGISTER_BACKEND_OP\s*\(\s*\w+\s*,)\s*"([\w.]+)"'
        registered = set()

        def strip_token(match):
            if match[1]:
                registered.add(match[1])
            return " "

        stripped = re.sub(ignore + "|" + registration, strip_token, src)
        if "." in symbol:
            return symbol in registered
        name = r"\s*::\s*".join(re.escape(part) for part in symbol.split("::"))
        return symbol in registered or bool(re.search(rf"\b{name}\b", stripped))

    @classmethod
    def _symbol_exists_in_files(cls, symbol: str, files: list[Path]) -> bool:
        for path in files:
            src = path.read_text(encoding="utf-8", errors="ignore")
            if path.suffix in (".py", ".pyi"):
                if cls._symbol_exists_in_py_source(symbol, src):
                    return True
            elif path.suffix in (".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hh", ".inl"):
                if cls._symbol_exists_in_cpp_source(symbol, src):
                    return True
            else:
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(symbol)}(?![A-Za-z0-9_])", src):
                    return True
        return False

    def test_html_anchor_and_symbol_guards_catch_false_positives(self):
        with tempfile.TemporaryDirectory(prefix="anchor-sym-") as tmp:
            tmp_dir = Path(tmp)
            html_file = tmp_dir / "guide.html"
            html_text = (
                '<h2 id="intro">Intro</h2>'
                '<!-- <div id="commented-id"></div> -->'
                '<div data-id="fake-data-id"></div>'
                '<input name="field"><a name="legacy"></a><a href="#legacy"></a>'
                '<a href="#field">field</a>'
                '<a href="#intro">ok</a>'
                "<a href='#single-quote-missing'>bad1</a>"
                '<a href="#commented-id">bad2</a>'
                '<a href="#fake-data-id">bad3</a>'
            )
            html_file.write_text(html_text, encoding="utf-8")
            errs = self._check_html_hrefs(html_file, html_text, "guide.html")
            self.assertEqual(
                errs,
                [
                    "guide.html anchor: #field",
                    "guide.html anchor: #single-quote-missing",
                    "guide.html anchor: #commented-id",
                    "guide.html anchor: #fake-data-id",
                ],
            )
            # Python: docstrings, comments, and longer names must NOT match; real defs and @op_impl must match.
            py_doc = tmp_dir / "sample.py"
            py_doc.write_text(
                '"""removed_symbol_name in docstring"""\n'
                "# removed_symbol_name in comment\n"
                "def removed_symbol_name_old():\n"
                "    return 'removed_symbol_name'\n",
                encoding="utf-8",
            )
            self.assertFalse(self._symbol_exists_in_files("removed_symbol_name", [py_doc]))
            py_real = tmp_dir / "real.py"
            py_real.write_text('@op_impl("real_op")\ndef _build_real_op():\n    pass\n', encoding="utf-8")
            self.assertTrue(self._symbol_exists_in_files("real_op", [py_real]))
            self.assertTrue(self._symbol_exists_in_files("_build_real_op", [py_real]))
            py_real.write_text("class Real:\n    def visit(self): pass\ndef run():\n    dropped()\n")
            self.assertTrue(self._symbol_exists_in_files("Real.visit", [py_real]))
            self.assertFalse(self._symbol_exists_in_files("MissingClass.visit", [py_real]))
            self.assertFalse(self._symbol_exists_in_files("dropped", [py_real]))
            # C++: block comments & strings must NOT match; #define macros MUST match.
            cpp_file = tmp_dir / "sample.h"
            cpp_file.write_text(
                "/* ghost_sym in block comment */\n"
                'const char* s = "ghost_sym";\n'
                "#define RealMacroFlag 1\n",
                encoding="utf-8",
            )
            self.assertFalse(self._symbol_exists_in_files("ghost_sym", [cpp_file]))
            self.assertTrue(self._symbol_exists_in_files("RealMacroFlag", [cpp_file]))
            cpp_file.write_text('REGISTER_OP("local.alloc")\nREGISTER_BACKEND_OP(BackendCCE, "ptr.copy")\n'
                                '/* REGISTER_OP("ghost.alloc") */\nconst char* msg = "other.alloc";\n')
            for name in ("local.alloc", "ptr.copy"):
                self.assertTrue(self._symbol_exists_in_files(name, [cpp_file]))
            for name in ("ghost.alloc", "other.alloc", "missing.copy"):
                self.assertFalse(self._symbol_exists_in_files(name, [cpp_file]))

    @staticmethod
    def _validate_cited_commits_in_texts(repo: Path, texts: list[tuple[str, str]]) -> list[str]:
        def parse_git_records(stdout: str) -> list[tuple[str, str, str]]:
            recs = []
            for rec in stdout.split("\x1e"):
                if not rec.strip():
                    continue
                parts = rec.strip().split("\x00", 2)
                recs.append((parts[0], parts[1] if len(parts) > 1 else "", parts[2] if len(parts) > 2 else ""))
            return recs

        mr_log = subprocess.run(
            ["git", "-C", str(repo), "log", "HEAD", "--grep=See merge request:", "--format=%H%x00%s%x00%b%x1e"],
            capture_output=True, text=True, check=True,
        ).stdout
        mr_to_commits: dict[str, list[tuple[str, str, str]]] = {}
        for full_sha, subj, body in parse_git_records(mr_log):
            for mr_m in re.finditer(r"See merge request:\s*\S+!(\d+)", body):
                mr_to_commits.setdefault(mr_m.group(1), []).append((full_sha, subj, body))

        revert_log = subprocess.run(
            ["git", "-C", str(repo), "log", "HEAD", "--grep=Revert", "-i", "--format=%H%x00%s%x00%b%x1e"],
            capture_output=True, text=True, check=True,
        ).stdout
        revert_commits = parse_git_records(revert_log)
        anc_cache: dict[tuple[str, str], bool] = {}

        def is_ancestor(older: str, newer: str) -> bool:
            if older == newer:
                return False
            key = (older, newer)
            if key not in anc_cache:
                res = subprocess.run(
                    ["git", "-C", str(repo), "merge-base", "--is-ancestor", older, newer],
                    capture_output=True, text=True, check=False,
                )
                anc_cache[key] = res.returncode == 0
            return anc_cache[key]

        explicit_revert_sha_re = re.compile(r"^This reverts commit ([0-9a-f]{7,40})\b", re.I | re.M)
        explicit_revert_mr_re = re.compile(r"^!\d+ merge revert-mr-(\d+)\b\S* into \S+", re.I | re.M)

        @lru_cache(maxsize=None)
        def find_active_reverter(
            full_sha: str,
            subj: str,
            mr_num: str,
        ) -> tuple[str, str] | None:
            subj_norm = subj.strip().lower()
            exact_revert_title = f'revert "{subj_norm}"' if subj_norm else ""
            for r_sha, r_subj, r_body in revert_commits:
                explicit_shas = [s.lower() for s in explicit_revert_sha_re.findall(r_body)]
                explicit_mrs = explicit_revert_mr_re.findall(r_body)
                if explicit_shas:
                    matched = any(full_sha.startswith(s) for s in explicit_shas)
                elif explicit_mrs:
                    matched = bool(mr_num and mr_num in explicit_mrs)
                else:
                    r_subj_l = r_subj.strip().lower()
                    matched = bool(exact_revert_title) and r_subj_l == exact_revert_title
                if not matched or not is_ancestor(full_sha, r_sha):
                    continue
                # If the reverter itself was later reverted (re-applied), ignore this pair.
                r_mr_m = re.search(r"See merge request:\s*\S+!(\d+)", r_body)
                r_mr = r_mr_m.group(1) if r_mr_m else ""
                if find_active_reverter(r_sha, r_subj, r_mr) is not None:
                    continue
                return r_sha[:9], r_subj
            return None

        contextual_shas: dict[str, set[str]] = {}
        loose_shas: dict[str, set[str]] = {}
        cited_mrs: dict[str, set[str]] = {}
        paired_pr_shas: dict[tuple[str, str], set[str]] = {}
        # Match PR/SHA pairs even when Markdown or HTML wraps their components.
        inline_wrap_re = re.compile(r"</?(?:a\b[^>]*|code)>|`")
        markdown_link_re = re.compile(r"\[([^\]\n]+)\]\((?:[^()\n]|\([^()\n]*\))*\)")
        explicit_commit_re = re.compile(r"\bcommit\s+(?P<sha>[0-9a-f]{7,40})\b")
        pair_pr_first_re = re.compile(r"\bPR\s*!(?P<mr>\d+)\s*/\s*(?P<sha>[0-9a-f]{7,40})\b")
        pair_sha_first_re = re.compile(
            r"\b(?P<sha>[0-9a-f]{7,40})\s*[（(]\s*(?:PR\s*)?!(?P<mr>\d+)(?:\s*[,，][^）)]*)?[）)]"
        )
        code_sha_re = re.compile(r"(?:`|<code>)(?P<sha>[0-9a-f]{9}|[0-9a-f]{40})(?:`|</code>)")
        loose_sha_re = re.compile(r"(?:`|\b)([0-9a-f]{7,10})(?:`|\b)")
        mr_re = re.compile(r"!(\d{4,5})\b")

        for rel, text in texts:
            text = markdown_link_re.sub(r"\1", text)
            norm = inline_wrap_re.sub("", text)
            for m in explicit_commit_re.finditer(norm):
                sha = m.group("sha")
                contextual_shas.setdefault(sha, set()).add(rel)
            for pat in (pair_pr_first_re, pair_sha_first_re):
                for m in pat.finditer(norm):
                    mr_num, sha = m.group("mr"), m.group("sha")
                    contextual_shas.setdefault(sha, set()).add(rel)
                    paired_pr_shas.setdefault((mr_num, sha), set()).add(rel)
            for m in code_sha_re.finditer(text):
                sha = m.group("sha")
                if re.fullmatch(r"[0-9]+", sha) or re.fullmatch(r"[a-f]+", sha):
                    continue
                contextual_shas.setdefault(sha, set()).add(rel)
            for m in loose_sha_re.finditer(text):
                sha = m.group(1)
                if re.fullmatch(r"[0-9]+", sha) or re.fullmatch(r"[a-f]+", sha):
                    continue
                if sha not in contextual_shas:
                    loose_shas.setdefault(sha, set()).add(rel)
            for m in mr_re.finditer(norm):
                cited_mrs.setdefault(m.group(1), set()).add(rel)

        bad_commits = []
        resolved_meta: dict[str, tuple[str, str, str]] = {}

        def resolve_commit(sha: str) -> tuple[str, str, str] | None:
            if sha in resolved_meta:
                return resolved_meta[sha]
            obj_type = subprocess.run(
                ["git", "-C", str(repo), "cat-file", "-t", sha],
                capture_output=True, text=True, check=False,
            )
            if obj_type.returncode != 0 or obj_type.stdout.strip() != "commit":
                return None
            meta = subprocess.run(
                ["git", "-C", str(repo), "show", "-s", "--format=%H%x00%s%x00%b", sha],
                capture_output=True, text=True, check=True,
            ).stdout
            full_sha, subj, body = meta.split("\x00", 2)
            resolved_meta[sha] = (full_sha, subj, body)
            return resolved_meta[sha]

        head_sha = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()

        for sha, files in sorted(contextual_shas.items()):
            info = resolve_commit(sha)
            if info is None:
                bad_commits.append(f"{sha} (unknown/typo commit SHA) in {sorted(files)}")
                continue
            full_sha, subj, body = info
            if full_sha != head_sha and not is_ancestor(full_sha, "HEAD"):
                bad_commits.append(f"{sha} (not an ancestor of HEAD) in {sorted(files)}")
                continue
            mr_match = re.search(r"See merge request:\s*\S+!(\d+)", body)
            mr_num = mr_match.group(1) if mr_match else ""
            reverter = find_active_reverter(full_sha, subj, mr_num)
            if reverter:
                bad_commits.append(f"{sha} ({subj}) reverted by {reverter[0]} ({reverter[1]}) in {sorted(files)}")

        for sha, files in sorted(loose_shas.items()):
            info = resolve_commit(sha)
            if info is None:
                continue
            full_sha, subj, body = info
            if full_sha != head_sha and not is_ancestor(full_sha, "HEAD"):
                bad_commits.append(f"{sha} (not an ancestor of HEAD) in {sorted(files)}")
                continue
            mr_match = re.search(r"See merge request:\s*\S+!(\d+)", body)
            mr_num = mr_match.group(1) if mr_match else ""
            reverter = find_active_reverter(full_sha, subj, mr_num)
            if reverter:
                bad_commits.append(f"{sha} ({subj}) reverted by {reverter[0]} ({reverter[1]}) in {sorted(files)}")

        for mr_num, files in sorted(cited_mrs.items()):
            commits = mr_to_commits.get(mr_num)
            if not commits:
                bad_commits.append(f"PR !{mr_num} (not found in HEAD history) in {sorted(files)}")
                continue
            reverted_info = [
                find_active_reverter(full_sha, subj, mr_num)
                for full_sha, subj, _ in commits
            ]
            if all(info is not None for info in reverted_info):
                r_sha, r_subj = reverted_info[0]
                bad_commits.append(
                    f"PR !{mr_num} ({commits[0][1]}) reverted by {r_sha} ({r_subj}) in {sorted(files)}"
                )

        for (mr_num, sha), files in sorted(paired_pr_shas.items()):
            info = resolve_commit(sha)
            commits = mr_to_commits.get(mr_num)
            if info is None or not commits:
                continue
            full_sha, _, body = info
            mr_shas = {c[0] for c in commits}
            if full_sha not in mr_shas and not re.search(rf"See merge request:\s*\S+!{re.escape(mr_num)}\b", body):
                bad_commits.append(
                    f"PR !{mr_num} / {sha} mismatch (SHA does not belong to !{mr_num}) in {sorted(files)}"
                )

        return bad_commits

    def test_cited_commits_are_merged_and_not_reverted(self):
        git_check = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--is-inside-work-tree"],
            capture_output=True, text=True, check=False,
        )
        if git_check.returncode != 0:
            self.skipTest("Git repository metadata unavailable")
        shallow = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--is-shallow-repository"],
            capture_output=True, text=True, check=False,
        )
        if shallow.stdout.strip() == "true":
            self.skipTest("Shallow git clone cannot verify full revert history")
        texts = [
            (str(path.relative_to(SKILL)), path.read_text(encoding="utf-8"))
            for path in [
                SKILL / "SKILL.md",
                *sorted((SKILL / "references").glob("*.md")),
                *sorted((SKILL / "references").glob("*.json")),
                *sorted((SKILL / "references").glob("*.html")),
            ]
        ]
        bad_commits = self._validate_cited_commits_in_texts(REPO, texts)
        self.assertEqual(bad_commits, [], "Invalid/reverted commits or MRs cited:\n" + "\n".join(bad_commits))

    def test_commit_guard_catches_mismatch_fake_40_sha_and_allows_reapplied_revert(self):
        with tempfile.TemporaryDirectory(prefix="git-guard-") as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(repo), check=True)
            subprocess.run(["git", "config", "user.name", "Tester"], cwd=str(repo), check=True)

            def commit_file(name: str, content: str, msg: str) -> str:
                (repo / name).write_text(content, encoding="utf-8")
                subprocess.run(["git", "add", name], cwd=str(repo), check=True)
                subprocess.run([*TEST_GIT, "commit", "-q", "-m", msg], cwd=str(repo), check=True)
                return subprocess.run(
                    ["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True, check=True
                ).stdout.strip()

            sha1 = commit_file(
                "cube.txt",
                "v1\n",
                "feat(pypto_pro): Add runtime validation for Cube\n\nSee merge request: org/repo!1001",
            )
            sha2 = commit_file(
                "vec.txt",
                "v1\n",
                "feat(pypto_pro): Add runtime validation for Vector\n\nSee merge request: org/repo!1002",
            )
            # Mismatched PR/SHA pair must fail in plain AND backticked Markdown styles.
            for cite in (f"PR !1002 / `{sha1[:9]}`", f"`PR !1002` / `{sha1[:9]}`", f"`{sha1[:9]}`（`!1002`）",
                         f"[PR !1002](https://example.org/pr/1002) / [`{sha1[:9]}`](https://example.org/commit)"):
                with self.subTest(cite=cite):
                    errs = self._validate_cited_commits_in_texts(repo, [("doc.md", cite)])
                    self.assertTrue(any("mismatch" in e for e in errs), errs)
            # Reversed fake 8-char SHA and explicit all-letter hex SHA must fail; real 40-char SHA must pass.
            for bad_cite in (
                "`deadbeef`（`!1001`）",
                "commit `abcdefab`",
                "PR !1001 / `0000000000000000000000000000000000000000`",
                f"commit `{'deadbeef12' * 4}`",
            ):
                with self.subTest(bad_cite=bad_cite):
                    errs = self._validate_cited_commits_in_texts(repo, [("doc.md", bad_cite)])
                    self.assertTrue(any("unknown/typo" in e for e in errs), errs)
            self.assertEqual(self._validate_cited_commits_in_texts(repo, [("doc.md", f"commit `{sha2}`")]), [])
            commit_file("test.txt", "regression", f"test: cover an attempted revert\n\nKeep the behavior of {sha1}.")
            self.assertEqual(self._validate_cited_commits_in_texts(repo, [("doc.md", f"PR !1001 / {sha1}")]), [])
            # Revert Vector only: Cube shares the first 28-char title prefix and must NOT be flagged reverted!
            subprocess.run([*TEST_GIT, "revert", "--no-edit", sha2], cwd=str(repo), capture_output=True, check=True)
            rev_vec = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True, check=True
            ).stdout.strip()
            self.assertEqual(
                self._validate_cited_commits_in_texts(repo, [("doc.md", f"`PR !1001` / `{sha1[:9]}`")]), []
            )
            errs = self._validate_cited_commits_in_texts(repo, [("doc.md", f"`PR !1002` / `{sha2[:9]}`")])
            self.assertTrue(any("reverted" in e for e in errs), errs)
            # Revert the revert (re-apply Vector) -> must pass again!
            subprocess.run([*TEST_GIT, "revert", "--no-edit", rev_vec], cwd=str(repo), capture_output=True, check=True)
            self.assertEqual(
                self._validate_cited_commits_in_texts(repo, [("doc.md", f"`PR !1002` / `{sha2[:9]}`")]), []
            )


if __name__ == "__main__":
    unittest.main()
