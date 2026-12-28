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

Exit codes: 0 = no findings; 1 = incomplete/inconsistent content; 2 = input error.
The v2 Markdown schema and fixed IDs live in references/checks.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

CHECKS_PATH = Path(__file__).resolve().parent.parent / "references" / "checks.json"
ID_RE = re.compile(r"[A-Z]{2,6}-\d{2,4}\Z")
CASE_ID_RE = re.compile(r"TC-\d{2,4}\Z")
# Capture the whole range candidate before validating it. A bad second citation
# must not disappear or be accepted as a shorter, valid prefix.
# Only `path:line` needs a closing backtick after the range. Other code
# spans are consumed whole. C++ names and pytest node IDs use ::, not a line separator.
SOURCE_REF_RE = re.compile(
    r"(?:`(?P<quoted>[^`:\n]+)`|`(?P<inline>[^`:\n]+)|"
    r"(?<![\w/+.~#\\-])(?P<path>(?:[\w/+.~#\\-]|\[[^\[\]:\n]+\])+))"
    r":(?!:)(?P<lines>(?:[\w:~+–—～-]|\.(?=\w))+)(?(inline)`)|`[^`\n]*`", re.ASCII,
)
URL_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s<>`，、；。（）)]+")
DEVICE_NAMES = {"npu", "cuda", "cpu", "gpu"}
PLACEHOLDER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:TODO|FIXME|TBD|XXX)(?![A-Za-z0-9_])|待填写|待补充"
    r"|<(?:原因|具体原因|[^<>\n]*待填[^<>\n]*)>"
    r"|<[\w.+-]+:(?://)?[ \t]*>",
    re.I,
)
AUTOLINK_RE = re.compile(r"<([A-Za-z][A-Za-z0-9+.-]{1,31}://|(?i:mailto:)(?!//))[^\s<>\x00-\x20]+>")
ANGLE_PLACEHOLDER_RE = re.compile(r"<[^>\n]*[\u4e00-\u9fff][^>\n]*>\Z")
EMPTY_VALUES = {"", "-", "--", "...", "…", "待定", "无", "n/a", "na", "none"}
COMP_DECISIONS = {"兼容", "不兼容"}
EXPECTED_CODE_LITERALS = {"`None`"}
INTERFACE_NAME_RE = re.compile(
    r"(?:"
    r"@?[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+"
    r"|env:[A-Z][A-Z0-9_]*"
    r"|[A-Z][A-Z0-9]*_[A-Z0-9_]+"
    r"|cli:[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*"
    r")\Z"
)


def mask_autolinks(value):
    """Mask only the link target so placeholder checks still see its scheme and the surrounding text."""
    return AUTOLINK_RE.sub(r"<\1link>", value)


def meaningful(value):
    norm = normalize_label(mask_autolinks(value))
    return (
        norm.lower() not in EMPTY_VALUES
        and not ANGLE_PLACEHOLDER_RE.fullmatch(norm)
        and not PLACEHOLDER_RE.search(norm)
    )


def meaningful_reason(value):
    return meaningful(value) and normalize_label(value) not in {"原因", "具体原因"}


def meaningful_expected(value):
    """Allow explicit code literal `` `None` `` in expected-result cells without relaxing placeholders."""
    if value.strip() in EXPECTED_CODE_LITERALS:
        return True
    return meaningful(value)


def normalize_label(value):
    return value.strip().strip("`").strip()


def split_values(value):
    return [part.strip().strip("`") for part in re.split(r"[,，、/\s]+", value.strip()) if part.strip()]


def split_interfaces(value):
    """Split interface names without breaking slash-separated CLI paths like ``cli:tools/pypto-compile``."""
    names = []
    for group in re.split(r"[,，、;；]", value):
        # A slash inside a CLI path belongs to that name. Every other slash needs two operands.
        tokens = re.findall(r"`?cli:[^`\s]*`?(?=[/\s]|$)|/|[^/\s]+", group)
        for index, token in enumerate(tokens):
            if token != "/":
                names.append(token.strip("`"))
            elif index == 0 or index + 1 == len(tokens) or tokens[index + 1] == "/":
                return []
    return names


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

    def field(self, title, name, *, allow_paragraph=False):
        found = []
        section = self.section(title) or []
        for index, (number, line) in enumerate(section):
            plain = re.sub(r"^\s*[-*+]\s+", "", line).replace("**", "").strip()
            match = re.fullmatch(re.escape(name) + r"\s*[:：]\s*(.*)", plain)
            if not match and not (allow_paragraph and plain == name):
                continue
            value = match[1].strip() if match else ""
            if allow_paragraph and not value:
                # Older sheets put the decision in a paragraph below the bold label.
                paragraph = next((s.strip() for _, s in section[index + 1:] if s.strip()), "")
                if not paragraph.startswith(("|", "#", ">")):
                    value = re.sub(r"^[-*+]\s+", "", paragraph)
            found.append((number, value))
        if len(found) > 1:
            raise ValueError(f"{self.path}: duplicate field {name}")
        return found[0] if found else (1, "")

    def table(self, title, expected, findings, *, legacy_headers=()):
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
        names = set(headers)
        missing = set(expected) - names
        if (missing and names != set(legacy_headers)) or len(headers) != len(names):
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


def internal_change(value):
    match = re.fullmatch(r"不涉及公开接口[:：]\s*(.*)", value)
    return bool(match and meaningful_reason(match[1]))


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
    if internal_change(value):
        return
    names = split_interfaces(value)
    if not names or any(not meaningful(name) or not INTERFACE_NAME_RE.fullmatch(name)
                        for name in names):
        add(findings, "PRA-009",
            "受影响接口需填接口或装饰器全名（如 pl.load_tile、@pl.struct）、公开环境变量"
            "（如 PYPTO_SMOKE_STAGE 或 env:VAR）或 CLI（如 cli:build_ci.py），多个接口可用顿号分隔。"
            "纯内部改动需在「不涉及公开接口：」后说明原因",
            sheet, line, value)


class BaselineSources:
    """Resolve evidence against a single Git tree, also used by the benchmark."""

    def __init__(self, commit, cwd=None):
        self.commit = commit
        self.cwd = cwd
        self.sources = {}
        root = subprocess.run(["git", "ls-tree", "--full-tree", "-z", "--name-only", commit],
                              cwd=cwd, capture_output=True)
        if root.returncode:
            raise ValueError(f"cannot read Git tree {commit}")
        self.root_names = set(root.stdout.split(b"\0"))

    def citations(self, evidence):
        refs, errors = [], []
        text = URL_RE.sub(" ", AUTOLINK_RE.sub(" ", evidence))
        for ref in SOURCE_REF_RE.finditer(text):
            name = ref["path"] or ref["quoted"] or ref["inline"]
            if not name:  # Skip unrelated inline code, including its closing backtick.
                continue
            # Lowercase key:value notes are common. An explicit ./ always denotes a file.
            if name.lower() in DEVICE_NAMES or name.isdigit():
                continue
            if not any(c.isdigit() for c in ref["lines"]) and "." not in name and "/" not in name:
                continue
            if re.fullmatch(r"[a-z][a-z0-9_]*", name) and name.encode() not in self.root_names:
                continue
            path = PurePosixPath(name)
            label = f"{name}:{ref['lines']}"
            if path.is_absolute() or ".." in path.parts:
                errors.append(f"须使用仓根相对路径且不能含 ..：{label}")
                continue
            span = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", ref["lines"])
            if span is None:
                errors.append(f"行号格式无效：{label}")
                continue
            if path not in self.sources:
                blob = subprocess.run(["git", "cat-file", "blob", f"{self.commit}:{path}"],
                                      cwd=self.cwd, capture_output=True)
                self.sources[path] = blob.stdout.splitlines() if not blob.returncode else []
            lines = self.sources[path]
            lo, hi = int(span[1]), int(span[2] or span[1])
            if 1 <= lo <= hi <= len(lines) and any(s.strip() for s in lines[lo - 1:hi]):
                refs.append((str(path), lo, hi))
            else:
                errors.append(f"引用无效：{label}")
        if not refs and not errors:
            errors.append("需引用基线仓根相对路径及行号")
        return refs, errors


def check_sources(sheet, items, findings):
    """Validate path:line[-end] citations against the baseline, independent of worktree edits."""
    line, value = sheet.field("需求契约", "基线版本")
    sha = value.strip("`")
    if not re.fullmatch(r"[0-9a-f]{7,40}", sha):
        return  # check_contract already reported PRA-008.
    commit = subprocess.run(["git", "rev-parse", "--verify", f"{sha}^{{commit}}"], capture_output=True, text=True)
    if commit.returncode or not commit.stdout.startswith(sha):
        add(findings, "PRA-008", f"无法在当前仓库解析基线提交 {sha}", sheet, line, value)
        return
    baseline = BaselineSources(commit.stdout.strip())
    for item_id, item in items.items():
        row = item["row"]
        if row["是否涉及"] != "涉及":
            continue
        _, errors = baseline.citations(row["证据"])
        for error in errors:
            add(findings, "PRA-004", f"{item_id} 基线 {sha} {error}", sheet, item["line"], item["raw"])


def check_competitor_research(sheet, spec, findings):
    title = "竞品实现调研"
    rows = sheet.table(title, spec["columns"], findings)
    if sheet.section(title) is None:
        return
    line, decision = sheet.field(title, "PyPTO Pro 取舍", allow_paragraph=True)
    waiver = re.fullmatch(r"免调研[:：]\s*(.*)", decision)
    if waiver:
        if not internal_change(sheet.field("需求契约", "受影响接口")[1]) or not meaningful_reason(waiver[1]):
            add(findings, "PRA-014", "免调研须说明具体依据，且受影响接口须声明「不涉及公开接口：原因」",
                sheet, line, decision)
    elif not meaningful_reason(decision):
        add(findings, "PRA-014", "缺少 PyPTO Pro 取舍或取舍依据", sheet, line, decision)

    seen = set()
    for line, row, raw in rows:
        name = row["竞品"]
        if not meaningful(name):
            add(findings, "PRA-014", "调研行缺少竞品名", sheet, line, raw)
        elif name in seen:
            add(findings, "PRA-014", f"竞品行重复：{name}", sheet, line, raw)
        seen.add(name)
        if waiver and all(not row[field] for field in spec["columns"][1:]):
            continue
        if row["结论"] not in spec["verdicts"]:
            add(findings, "PRA-014", f"{name} 的结论须选自{'、'.join(spec['verdicts'])}", sheet, line, raw)
        for field in spec["columns"][2:]:
            if not meaningful(row[field]):
                add(findings, "PRA-014", f"{name} 缺少{field}", sheet, line, raw)
    missing = set(spec["competitors"]) - seen
    if missing:
        add(findings, "PRA-014", f"竞品调研缺少固定行：{'、'.join(sorted(missing))}", sheet)


def test_requirements(row, spec, checks, sheet, line, raw, findings):
    value = row["用例要求"]
    no_tests = normalize_label(value) == "不需要"
    kinds = set() if no_tests else set(split_values(value))
    if (not kinds and not no_tests) or not kinds.issubset(checks["test_kinds"]):
        add(findings, "PRA-012", "用例要求需列明确类型，或单独填写「不需要」并在豁免说明中解释", sheet, line, raw)
    if no_tests and not meaningful_reason(row["豁免说明"]):
        add(findings, "PRA-012", "不需要用例时必须说明理由", sheet, line, raw)
    for kind in set(spec.get("minimum_tests", [])) - kinds:
        pattern = r"(?:^|[;；])\s*" + re.escape(kind) + r"[:：]\s*([^;；]+)"
        exemption = re.search(pattern, row["豁免说明"])
        if exemption is None or not meaningful_reason(exemption[1]):
            add(findings, "PRA-012",
                f"{row['ID']} 缺少 {kind} 要求，请补上该类型或在豁免说明的「{kind}：」后写明依据（多类用分号分隔）",
                sheet, line, raw)
    return kinds


def check_analysis(sheet, checks, findings):
    items = {}
    for spec in checks["analysis_tables"]:
        # Only the original seven-column v2 compatibility table predates the final report.
        legacy = columns({**spec, "details": []}) if spec["prefix"] == "COMP" else ()
        rows = sheet.table(spec["title"], columns(spec), findings, legacy_headers=legacy)
        legacy_comp = bool(legacy and rows and rows[0][1].keys() == set(legacy))
        details = [] if legacy_comp else spec["details"]
        found = {row["ID"] for _, row, _ in rows}
        if not rows:
            add(findings, "PRA-001", f"「{spec['title']}」为空；无适用项也需一行不涉及及原因", sheet)
        fixed_entries = checks.get(spec.get("items"), [])
        expected_names = {item["id"]: item["name"] for item in fixed_entries}
        # The old COMP labels covered functional behavior and only apply to seven-column sheets.
        allow_aliases = spec["prefix"] != "COMP" or legacy_comp
        allowed_names = {
            item["id"]: {normalize_label(item["name"])} | {
                normalize_label(alias) for alias in item.get("aliases", []) if allow_aliases
            }
            for item in fixed_entries
        }
        for required_id in expected_names:
            if required_id not in found:
                add(findings, "PRA-001", f"「{spec['title']}」缺少固定项 {required_id}", sheet)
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
            expected_name = expected_names.get(item_id)
            if (expected_name is not None and meaningful(row[spec["label"]])
                    and normalize_label(row[spec["label"]]) not in allowed_names[item_id]):
                msg = (
                    f"固定项 {item_id} 的{spec['label']}须为「{expected_name}」，"
                    f"实际为「{row[spec['label']]}」（补充说明请写入说明列）"
                )
                add(findings, "PRA-003", msg, sheet, line, raw)
            if spec["prefix"] == "COMP":
                item["legacy_comp"] = legacy_comp
            if verdict == "涉及":
                for field in [*details, "证据"]:
                    if not meaningful(row[field]):
                        rule = "PRA-004" if field == "证据" else "PRA-003"
                        add(findings, rule, f"{item_id} 涉及但缺少 {field}", sheet, line, raw)
                if "兼容性结论" in details:
                    decision = normalize_label(row["兼容性结论"])
                    if meaningful(decision) and decision not in COMP_DECISIONS:
                        add(findings, "PRA-003",
                            f"{item_id}「兼容性结论」只能填兼容或不兼容。未决请将「是否涉及」标为待确认，"
                            "只保留 ID、项、是否涉及和说明，其余列留空并登记未决清单",
                            sheet, line, raw)
                before = len(findings)
                item["required_tests"] = test_requirements(row, spec, checks, sheet, line, raw, findings)
                item["requirements_valid"] = len(findings) == before
            elif verdict in ("不涉及", "待确认"):
                for field in (*details, "证据", "用例要求", "豁免说明"):
                    if row.get(field):
                        add(findings, "PRA-003", f"{item_id} 已标{verdict}，{field}须留空", sheet, line, raw)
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
    if not _active_verdict(items, "ORTH-16"):
        for item_id, item in items.items():
            if "性能" in item["required_tests"]:
                add(findings, "PRA-013", f"{item_id} 要求性能用例，但 ORTH-16 未标涉及或待确认",
                    sheet, item["line"], item["raw"])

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
        ("MOD-03", "ir_impacts", None,
         "MOD-03（IRBuilder 与 IR）标为涉及，但「IR影响」子表所有固定 IR-* 行均为不涉及", False),
        ("ORTH-04", "scopes", "SCOPE", "ORTH-04（作用域）标为涉及，但「作用域」子表所有 SCOPE-* 行均为不涉及", True),
        ("ORTH-05", "control_flow", "CF", "ORTH-05（控制流）标为涉及，但「控制流」子表所有 CF-* 行均为不涉及", True),
        ("ORTH-29", "precision", "PREC",
         "ORTH-29（数值精度）标为涉及，但「精度表态」子表所有 PREC-* 行均为不涉及", True),
    ]
    for src_id, check_key, family_prefix, msg, check_reverse in one_to_any:
        if family_prefix is not None:
            child_ids = [item_id for item_id in items if item_id.startswith(family_prefix + "-")]
        else:
            child_ids = [entry["id"] for entry in checks[check_key]]
        if src_id in items and items[src_id]["row"]["是否涉及"] == "涉及":
            if not any(_active_verdict(items, item_id) for item_id in child_ids):
                add(findings, "PRA-013", msg, sheet, items[src_id]["line"], items[src_id]["raw"])
        if check_reverse and src_id in items and not _active_verdict(items, src_id):
            active_children = [
                item_id for item_id in child_ids
                if _active_verdict(items, item_id)
            ]
            if active_children:
                child_id = active_children[0]
                add(
                    findings,
                    "PRA-013",
                    f"{child_id} 标为{items[child_id]['row']['是否涉及']}，但对应总表项 {src_id} 未标涉及或待确认",
                    sheet,
                    items[child_id]["line"],
                    items[child_id]["raw"],
                )


def check_conclusions(sheet, checks, items, findings, *, required=False):
    """Accept historical seven-column COMP sheets, but require both conclusions on new reports."""
    title = "最终分析结论"
    if sheet.section(title) is None:
        if required or not any(item.get("legacy_comp") for item in items.values()):
            add(findings, "PRA-001", f"缺少「{title}」章节", sheet)
        return {}
    conclusions = {}
    for name in checks["report_fields"]:
        line, value = sheet.field(title, name)
        reason = normalize_label(value).rstrip("`。.！!？? \t")
        if not meaningful_reason(reason) or reason in {
            "通过", *COMP_DECISIONS, "不涉及", "待确认", "未实测", "无影响", "无劣化",
        }:
            add(findings, "PRA-007", f"请在「{name}」字段名所在的同一行写明结论及依据", sheet, line, value)
        else:
            conclusions[name] = value
    return conclusions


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
            if PLACEHOLDER_RE.search(mask_autolinks(text)):
                add(findings, "PRA-011", "发现占位标记，请填写内容或登记未决项", sheet, line, text)


def check_tests(analysis, tests, checks, items, findings, *, design_only=False, ut_only=False):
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
            if field in ("UT/ST", "状态"):
                continue  # Validated once below, before applying the task constraints.
            if field == "说明" and row["状态"] == "通过" and row["用例类型"] != "性能":
                continue
            ok = meaningful_expected(row[field]) if field == "预期结果" else meaningful(row[field])
            if not ok:
                if field == "预期结果" and row[field].strip().lower() == "none":
                    add(
                        findings,
                        "PRA-003",
                        f"{case_id} 预期结果不能仅填裸词 None；若预期返回 Python None，"
                        "请写明观察对象（如「返回 None」）或使用代码标记 `None`",
                        tests,
                        line,
                        raw,
                    )
                else:
                    add(findings, "PRA-003", f"{case_id} 缺少 {field}", tests, line, raw)
        tier = row["UT/ST"]
        if ut_only and tier in ("ST", "ST-前冒烟", "ST-后冒烟"):
            add(findings, "PRA-003", f"{case_id} 仅限 UT，不能安排 {tier}", tests, line, raw)
        if design_only and row["状态"] in ("通过", "失败"):
            add(findings, "PRA-003", f"{case_id} 仅设计用例时状态须为未执行", tests, line, raw)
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
        if kind == "性能":
            if tier == "UT":
                add(findings, "PRA-003", f"{case_id} 运行时性能须在设备上验证，请选择 ST 层级", tests, line, raw)
            if "ORTH-16" not in refs:
                add(findings, "PRA-006", f"{case_id} 性能用例须关联 ORTH-16", tests, line, raw)
        if not refs:
            add(findings, "PRA-006", f"{case_id} 缺少有效的关联分析项 ID", tests, line, raw)
        for ref in refs:
            if ref not in items or items[ref]["row"]["是否涉及"] == "不涉及":
                add(findings, "PRA-006", f"{case_id} 引用了不存在或不涉及的分析项 {ref}", tests, line, raw)
            elif items[ref]["row"]["是否涉及"] == "待确认" and row["状态"] != "未执行":
                add(findings, "PRA-006", f"{case_id} 关联待确认项 {ref}，状态须为未执行", tests, line, raw)
            covered.setdefault(ref, set()).add(kind)
    needs_tests = any(item["required_tests"] or item["row"]["是否涉及"] == "待确认" for item in items.values())
    waiver = tests.field("用例", "无需用例")[1]
    if seen and waiver:
        add(findings, "PRA-006", "已有用例时不能同时声明「无需用例」", tests)
    if not seen and (needs_tests or rows or not meaningful_reason(waiver)):
        add(findings, "PRA-006", "无有效用例；全部涉及项均豁免且无待确认项时，在「无需用例：」后说明依据", tests)
    for item_id, item in items.items():
        missing = item["required_tests"] - covered.get(item_id, set())
        if missing:
            add(findings, "PRA-012", f"{item_id} 缺少用例类型：{'、'.join(sorted(missing))}",
                analysis, item["line"], item["raw"])
    return stats


def print_summary(items, test_stats, conclusions):
    involved = [(item_id, item) for item_id, item in items.items() if item["row"]["是否涉及"] == "涉及"]
    excluded = [item_id for item_id, item in items.items() if item["row"]["是否涉及"] == "不涉及"]
    pending = [(item_id, item) for item_id, item in items.items() if item["row"]["是否涉及"] == "待确认"]
    print("\n=== 覆盖摘要 ===")
    print(f"表态统计：涉及 {len(involved)} 项，不涉及 {len(excluded)} 项，待确认 {len(pending)} 项")
    if involved:
        print("涉及项与用例要求：")
        for item_id, item in involved:
            req = "、".join(sorted(item["required_tests"])) or "不需要（已豁免）"
            if not item["requirements_valid"]:
                req = "待修正"
            name = item["row"].get(item["label"], "")
            if item_id.startswith("COMP-"):
                if item["legacy_comp"]:
                    decision = "旧版表，复用前补充兼容性分析"
                else:
                    decision = normalize_label(item["row"]["兼容性结论"])
                    if decision not in COMP_DECISIONS:
                        decision = "待修正"
                name = f"{name}（{decision}）"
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

    if conclusions:
        print("\n=== 最终分析结论 ===")
        for name, value in conclusions.items():
            print(f"{name}：{value}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True, help="v2 analysis sheet path")
    parser.add_argument("--tests", help="v2 test plan; enable per-item traceability")
    parser.add_argument("--verify-source", action="store_true", help="validate baseline commit and path:line evidence")
    parser.add_argument("--design-only", action="store_true", help="require all cases to be unexecuted")
    parser.add_argument("--ut-only", action="store_true", help="require all cases to be UT")
    parser.add_argument("--json", action="store_true", help="emit findings as JSON")
    parser.add_argument("--summary", action="store_true", help="print compact coverage summary for handoff")
    args = parser.parse_args(argv)
    if (args.design_only or args.ut_only) and not args.tests:
        parser.error("--design-only and --ut-only require --tests")
    findings = []
    test_stats = None
    try:
        checks = json.loads(CHECKS_PATH.read_text(encoding="utf-8"))
        if checks["version"] != 2:
            raise ValueError("unsupported checks schema; expected version 2")
        sheet = Sheet(args.file)
        check_contract(sheet, findings)
        check_competitor_research(sheet, checks["competitor_research"], findings)
        check_placeholders(sheet, findings)
        items = check_analysis(sheet, checks, findings)
        conclusions = check_conclusions(sheet, checks, items, findings)
        if args.verify_source:
            check_sources(sheet, items, findings)
        check_pending(sheet, checks, items, findings)
        if args.tests:
            tests = Sheet(args.tests)
            check_placeholders(tests, findings)
            test_stats = check_tests(sheet, tests, checks, items, findings,
                                     design_only=args.design_only, ut_only=args.ut_only)
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(findings, ensure_ascii=False, indent=2))
    elif findings:
        for item in findings:
            print(f"[{item['severity']}] {item['rule_id']} {item['file']}:{item['line']}: {item['message']}")
        if args.summary:
            print_summary(items, test_stats, conclusions)
    else:
        print(f"OK：{args.file} 结构与追溯检查通过；结论与证据仍需人工核对")
        if args.summary:
            print_summary(items, test_stats, conclusions)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
