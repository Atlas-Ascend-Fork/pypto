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

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

SKILL = Path(__file__).resolve().parent.parent
GATE = SKILL / "scripts/check_analysis.py"
LINKS = SKILL / "scripts/feature_links.py"

# Explicit expectations independent of the gate's schema/coverage implementation.
ACTIVE = {
    "PC-01": ["正向", "边界", "异常"],
    "PD-01": ["正向", "边界", "异常"],
    "RET-01": ["功能"],
    "COMP-01": ["功能"],
    "IR-01": ["功能"],
    "ORTH-06": ["功能"],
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
            elif cells[0] == item_id:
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
                for key in headers:
                    if not row[key]:
                        row[key] = "本合成场景不适用"
                item_id = cells[0]
                row["是否涉及"] = "涉及" if item_id in ACTIVE else "不涉及"
                row["说明"] = "门禁测试夹具：该项只用于验证结构和引用机制。"
                row["证据"] = "scripts/test_delivery.py"
                row["用例要求"] = "、".join(ACTIVE.get(item_id, []))
                row["豁免说明"] = ""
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

    def run_gate(self, analysis=None, tests=None):
        path = self.folder / "analysis.md"
        path.write_text(self.analysis if analysis is None else analysis, encoding="utf-8")
        command = [sys.executable, "-B", str(GATE), "--file", str(path), "--json"]
        if tests is not None:
            test_path = self.folder / "tests.md"
            test_path.write_text(tests, encoding="utf-8")
            command += ["--tests", str(test_path)]
        result = subprocess.run(command, text=True, capture_output=True, cwd=self.folder, check=False)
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

    def test_missing_sections_are_rejected(self):
        for title in ("参数-常量", "参数-动态", "返回值与类型影响", "接口兼容性", "IR影响",
                      "平台与缓存", "精度表态", "特性交叉"):
            with self.subTest(title=title):
                self.assert_rejects(section_edit(self.analysis, title, lambda _: ""), rule="PRA-001")

    def test_missing_fixed_rows_are_rejected(self):
        for item in ("MOD-01", "ORTH-01", "SCOPE-01", "CF-01", "RET-02", "COMP-02", "IR-02", "PREC-02", "PLAT-02"):
            with self.subTest(item=item):
                self.assert_rejects(re.sub(r"^\| " + item + r" .+\n", "", self.analysis, flags=re.M), rule="PRA-001")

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
        pending = edit_row(self.analysis, "PD-01", {"是否涉及": "待确认"})
        self.assert_rejects(pending, rule="PRA-005")
        pending += "| PD-01 | 缺少运行期边界契约 | 接口负责人 | 暂停依赖边界的实现，继续其他分析 |\n"
        self.assert_accepts(pending, self.tests)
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
        analysis = self.analysis
        for item_id in ACTIVE:
            analysis = edit_row(analysis, item_id, {"是否涉及": "不涉及"})
        analysis = edit_row(analysis, "MOD-11", {"是否涉及": "涉及", "用例要求": "不需要",
                                                "豁免说明": "仅修改文档措辞，通过人工核对来源验证"})
        analysis = edit_row(analysis, "ORTH-30", {"是否涉及": "涉及", "用例要求": "不需要",
                                                 "豁免说明": "仅修改文档措辞，通过人工核对来源验证"})
        headers = self.tests.splitlines()[4:6]
        no_tests = "## 用例\n\n无需用例：纯文档措辞，人工核对来源。\n\n" + "\n".join(headers) + "\n"
        self.assert_accepts(analysis, no_tests)
        self.assert_rejects(edit_row(analysis, "MOD-11", {"豁免说明": ""}), no_tests, rule="PRA-012")
        pending = edit_row(analysis, "PD-01", {"是否涉及": "待确认"})
        pending += "| PD-01 | 需确认是否改参数 | 接口负责人 | 暂停相关测试设计 |\n"
        self.assert_rejects(pending, no_tests, rule="PRA-006")

    def test_cross_table_consistency_pra013(self):
        # MOD-03 involved when all IR-* are not involved -> PRA-013
        no_ir = edit_row(self.analysis, "IR-01", {"是否涉及": "不涉及"})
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
        self.assert_rejects(tests=edit_row(self.tests, "TC-001", {"UT/ST": "ST-未知"}), rule="PRA-003")

    def test_scope_requires_positive_and_negative_or_reasoned_exemption(self):
        analysis = edit_row(self.analysis, "SCOPE-01", {"是否涉及": "涉及", "用例要求": "正向"})
        self.assert_rejects(analysis, rule="PRA-012")
        analysis = edit_row(analysis, "SCOPE-01", {"豁免说明": "异常：当前接口在所有可达作用域都合法"})
        self.assert_accepts(analysis)

    def test_execution_status_is_reported_without_claiming_runtime_success(self):
        tests = edit_row(self.tests, "TC-001", {"状态": "失败", "说明": "预期的运行期失败尚待修复"})
        self.assert_accepts(tests=tests)
        self.assert_rejects(tests=edit_row(tests, "TC-001", {"状态": "跳过"}), rule="PRA-003")

    def test_bare_empty_words_are_rejected(self):
        for word in ("无", "N/A", "none"):
            with self.subTest(word=word):
                self.assert_rejects(edit_row(self.analysis, "MOD-01", {"说明": word}), rule="PRA-003")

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

    def test_feature_links_json_covers_all_orth_and_is_symmetric(self):
        links_data = json.loads((SKILL / "references/feature-links.json").read_text(encoding="utf-8"))["features"]
        checks_data = json.loads((SKILL / "references/checks.json").read_text(encoding="utf-8"))
        all_orth = {item["id"] for item in checks_data["orthogonality"]}
        covered = {orth for entry in links_data.values() for orth in entry.get("orth", [])}
        self.assertEqual(all_orth, covered)
        for src, entry in links_data.items():
            for dst in entry["links"]:
                self.assertIn(src, links_data[dst]["links"], f"Asymmetric edge: {src} -> {dst}")

    def test_detail_flag_and_new_nodes_work(self):
        for query, expect in (("pl.mark_stamp", "debug_obs"), ("pl.struct", "aggregate_types"),
                              ("npugraph", "graph_capture"), ("pl.atomic_add", "atomics"),
                              ("PGOVFRun", "simt_vf")):
            with self.subTest(query=query):
                result = subprocess.run(
                    [sys.executable, "-B", str(LINKS), "--feature", query, "--depth", "1", "--detail"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(expect, result.stdout)
                self.assertIn("源码入口：", result.stdout)
                self.assertIn("测试重点：", result.stdout)


if __name__ == "__main__":
    unittest.main()
