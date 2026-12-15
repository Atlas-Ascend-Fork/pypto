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

"""Deterministic test-completeness & anti-pattern scanner for PyPTO Pro changes.

Scans a git diff, commit, base-ref range, or explicit file list to check layer-to-test
coverage, validation/negative-test contracts, golden integrity, precision anti-patterns,
UT/ST boundaries, and high-risk cross-feature blind spots derived from feature-links.json.

Exit codes:
    0 = no S0/S1 findings (S2 reminders may still be reported)
    1 = one or more S0/S1 findings detected
    2 = invalid arguments, empty diff, or I/O error
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys

SKILL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_FEATURE_LINKS = SKILL_DIR.parent / "pypto-pro-feature-delivery/references/feature-links.json"
DELIVERY_GATE = SKILL_DIR.parent / "pypto-pro-feature-delivery/scripts/check_analysis.py"

GOLDEN_SUFFIXES = (".pypto", ".pypto.cce", ".pypto.cpp")
PRO_ERROR_NAMES = (
    "InvalidType",
    "InvalidArgument",
    "InvalidOperation",
    "InvalidShape",
    "InvalidVal",
    "InvalidFormat",
    "InvalidTile",
    "OutOfRange",
    "NotSupported",
    "DynamicShapeUnsupported",
    "NameNotFound",
    "KeyNotFound",
    "PyptoProError",
    "ValueError",
    "TypeError",
)
BROAD_EXCEPTIONS = {"Exception", "BaseException"}

# Map repo path patterns -> (MOD ID, feature keys)
PATH_SIGNALS = [
    ("python/pypto_pro/interop.py", "MOD-01", ["device_export"]),
    ("python/pypto_pro/runtime/device_compile.py", "MOD-06", ["device_export"]),
    ("python/pypto_pro/language/_api.py", "MOD-01", ["diagnostics", "scope"]),
    ("python/pypto_pro/language/_vf_api.py", "MOD-10", ["simt_vf", "scope", "precision"]),
    ("python/pypto_pro/language/_simt_api.py", "MOD-10", ["simt_vf", "scope", "arch"]),
    ("python/pypto_pro/language/_system_api.py", "MOD-01", ["explicit_sync", "auto_mutex", "scope"]),
    ("python/pypto_pro/language/distribute.py", "MOD-01", ["dist", "alignment"]),
    ("python/pypto_pro/language/parser/_control_flow_parser.py", "MOD-02", ["control_flow", "cv_split"]),
    ("python/pypto_pro/language/parser/_struct_parser.py", "MOD-02", ["aggregate_types", "control_flow"]),
    ("python/pypto_pro/language/parser/_tuple_type_registry.py", "MOD-02", ["aggregate_types", "io_text"]),
    ("python/pypto_pro/language/parser/_expr_evaluator.py", "MOD-02", ["const_fold", "precision"]),
    ("python/pypto_pro/language/parser/_argument_checker.py", "MOD-02", ["diagnostics"]),
    ("python/pypto_pro/language/parser/_call_parser.py", "MOD-02", ["scope", "simt_vf", "control_flow"]),
    ("python/pypto_pro/language/parser/", "MOD-02", ["diagnostics"]),
    ("python/pypto_pro/language/", "MOD-01", ["diagnostics"]),
    ("python/pypto_pro/ir/op/memory_ops.py", "MOD-02", ["memory", "layout", "alignment", "valid_shape"]),
    ("python/pypto_pro/ir/op/tile_ops.py", "MOD-02", ["memory", "layout", "alignment", "valid_shape"]),
    ("python/pypto_pro/ir/op/reg_ops.py", "MOD-10", ["simt_vf", "precision"]),
    ("python/pypto_pro/ir/op/simt_ops.py", "MOD-10", ["simt_vf", "arch", "atomics"]),
    ("python/pypto_pro/ir/op/atomic_ops.py", "MOD-02", ["atomics", "memory"]),
    ("python/pypto_pro/ir/op/system_ops.py", "MOD-02", ["explicit_sync", "diagnostics"]),
    ("python/pypto_pro/ir/op/debug_ops.py", "MOD-02", ["data_dump", "profiling", "device_debug", "scope"]),
    ("python/pypto_pro/ir/op/dist_ops.py", "MOD-02", ["dist", "alignment"]),
    ("python/pypto_pro/ir/op/elementwise_ops.py", "MOD-02", ["tile_compute", "diagnostics"]),
    ("python/pypto_pro/ir/op/reduction_ops.py", "MOD-02", ["tile_compute", "diagnostics"]),
    ("python/pypto_pro/ir/op/matmul_ops.py", "MOD-02", ["tile_compute", "diagnostics"]),
    ("python/pypto_pro/ir/op/vector_ops.py", "MOD-02", ["tile_compute", "diagnostics"]),
    ("python/pypto_pro/ir/op/", "MOD-02", ["diagnostics"]),
    ("python/pypto_pro/ir/_utils.py", "MOD-03", ["diagnostics", "datatype"]),
    ("python/pypto_pro/ir/_limits.py", "MOD-03", ["precision", "dtype_bitwidth"]),
    ("python/pypto_pro/ir/", "MOD-03", ["io_text"]),
    ("python/pypto_pro/runtime/pipeline/", "MOD-08", ["pipeline", "control_flow", "auto_mutex"]),
    ("python/pypto_pro/runtime/aicpu_compile.py", "MOD-09", ["aicpu", "launch"]),
    ("python/pypto_pro/runtime/opc/", "MOD-06", ["aot", "compile_budget"]),
    ("python/pypto_pro/runtime/tilingkey.py", "MOD-01", ["tilingkey", "const_fold", "jit"]),
    ("python/pypto_pro/runtime/entry_params.py", "MOD-07", ["launch", "stride"]),
    ("python/pypto_pro/runtime/exception_dump.py", "MOD-07", ["exception_dump", "launch"]),
    ("python/pypto_pro/runtime/sanitizer_replay.py", "MOD-07", ["sanitizer", "launch"]),
    ("python/pypto_pro/runtime/shape_policy.py", "MOD-01", ["stride", "launch"]),
    ("python/pypto_pro/runtime/list_tensor.py", "MOD-07", ["stride", "launch"]),
    ("python/pypto_pro/runtime/platform.py", "MOD-06", ["arch"]),
    ("python/pypto_pro/runtime/compile_config.py", "MOD-06", ["arch", "aot"]),
    ("python/pypto_pro/runtime/kernel.py", "MOD-01", ["jit", "auto_mutex"]),
    ("python/pypto_pro/runtime/jit.py", "MOD-07", ["jit", "launch", "cv_split"]),
    ("python/pypto_pro/include/pypto_dump.h", "MOD-06", ["data_dump", "codegen"]),
    ("python/pypto_pro/include/pypto_profiler.h", "MOD-06", ["profiling", "launch"]),
    ("python/pypto_pro/include/pypto_assert.h", "MOD-06", ["device_debug", "codegen", "launch"]),
    ("python/pypto_pro/include/", "MOD-06", ["codegen", "launch"]),
    ("python/pypto_pro/_errors.py", "MOD-01", ["diagnostics"]),
    ("python/src/bindings/", "MOD-03", ["io_text", "codegen"]),
    ("python/pypto/pypto_impl/", "MOD-03", ["io_text"]),
    ("framework/include/ir/", "MOD-03", ["io_text", "codegen"]),
    ("framework/src/interface/ir/transforms/auto_mutex_id_manager.cpp", "MOD-04", ["auto_mutex", "tile_alias"]),
    ("framework/src/interface/ir/transforms/insert_sync.cpp", "MOD-04", ["auto_mutex", "memory"]),
    ("framework/src/interface/ir/transforms/validate_target_ops.cpp", "MOD-04", ["validate_target_ops", "scope"]),
    ("framework/src/interface/ir/transforms/sanitizer_pass.cpp", "MOD-04", ["sanitizer", "memory"]),
    ("framework/src/interface/ir/transforms/io_text", "MOD-03", ["io_text"]),
    ("framework/src/interface/ir/transforms/struct_type", "MOD-03", ["io_text", "aggregate_types"]),
    ("framework/src/interface/ir/transforms/", "MOD-04", ["io_text"]),
    ("framework/src/interface/ir/", "MOD-03", ["io_text"]),
    ("framework/include/pypto_pro/", "MOD-05", ["codegen"]),
    ("framework/src/interface/pypto_pro/backend/backend_cce_vf_ops.cpp", "MOD-05", ["codegen", "simt_vf"]),
    ("framework/src/interface/pypto_pro/backend/backend_cce_simt_ops.cpp", "MOD-05", ["codegen", "simt_vf"]),
    ("framework/src/interface/pypto_pro/backend/backend_cce_atomic_ops.cpp", "MOD-05", ["codegen", "atomics"]),
    ("framework/src/interface/pypto_pro/backend/", "MOD-05", ["codegen", "arch"]),
    ("framework/src/interface/pypto_pro/codegen/", "MOD-05", ["codegen", "control_flow"]),
    ("docs/zh/api/pro_api/", "MOD-11", []),
    ("docs/en/api/pro_api/", "MOD-11", []),
]

DIFF_SYMBOL_FEATURES = [
    (r"\b(?:export_device|DeviceCallable|DeviceKernel|DeviceParameter|device_compile|interop\.inspect_kernel)\b",
     "device_export"),
    (r"(?<![\w.])(?:block\.)?(?:matmul(?:_mx)?(?:_acc)?|gemm(?:_mx)?|elementwise_ops|reduction_ops|"
     r"matmul_ops|vector_ops)\b",
     "tile_compute"),
    (r"\breinterpret\b|\bTileGroup\b|\bmake_tile_group\b|\bmutex_ids\b", "tile_alias"),
    (r"\baicpu_entry\b|\baicpu_kernel\b|\bis_contiguous\b", "aicpu"),
    (r"\bset_validshape\b|\bvalid_shape\b|\bGetValidRow\b", "valid_shape"),
    (r"\bStaticTail\b|\bshape_policy\b|\bmake_list_tensor_desc\b", "stride"),
    (r"\bDT_FP8|\bDT_FP4|\bDT_INT4|\bmatmul_mx\b|\b_check_mx_", "dtype_bitwidth"),
    (r"\bVFRoundMode\b|\bSaturateMode\b|\bsignbit\b", "precision"),
    (r"\bnpugraph\b|\bgraph_capture\b|\bcapture\b", "graph_capture"),
    (r"\bsk_cap\b|\bSK_BIND\b|\b__sk__\b", "super_kernel"),
    (r"\btiling_key\b|\bTilingKeyField\b", "tilingkey"),
    (r"\bGetFieldDescriptors\b|\bAnyCastFromIR\b|\bTextLoadProgram\b", "io_text"),
    (r"\bpl\.array\b|\bpl\.struct\b|\bmake_tuple\b|\bdebugInfo_\b", "aggregate_types"),
    (r"\b(?:mark_stamp|pmu_trace|profiler|msprof)\b", "profiling"),
    (r"\b(?:dump_data|dump_tensor|dump_tile|logical_order|enable_debug_print)\b", "data_dump"),
    (r"\b(?:pl\.(?:printf|trap)|pto_assert|debug\.(?:printf|assert|trap)|enable_debug_print)\b", "device_debug"),
    (r"\b(?:sync_src|sync_dst|sync_all|set_cross_core|wait_cross_core|mutex_lock|mutex_unlock|"
     r"bar_(?:all|fix|m|mte[123])|wait_pre_task_end|set_next_task_start|dsb|dcci)\b", "explicit_sync"),
    (r"\batomic_add\b|\batomic_cas\b|\bblock\.atomic_", "atomics"),
    (r"\bsanitizer\b|\bsanitizer_layout\b", "sanitizer"),
    (r"\bauto_pipeline\b|\bPipelineConfig\b|\btransform_pipeline\b", "pipeline"),
    (r"\bsection_cube\b|\bsection_vector\b|\b_assemble_cv_source\b", "cv_split"),
    (r"\bsimt\b|\bvector_function\b|\bsimd_tile\b", "simt_vf"),
    (r"\b3510\b|\b9201\b|\bIsRegisterBasedArch\b", "arch"),
]


def add_finding(findings, rule_id, severity, message, file_path="", line=0, snippet="", suggestion=""):
    findings.append({
        "rule_id": rule_id,
        "severity": severity,
        "message": message,
        "file": str(file_path),
        "line": int(line),
        "snippet": snippet[:200],
        "suggestion": suggestion,
    })


def run_git(repo_root, args):
    result = subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def find_repo_root(start_dir=None):
    cwd = Path(start_dir) if start_dir else Path.cwd()
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=str(cwd),
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode == 0 and result.stdout.strip():
        return Path(result.stdout.strip())
    return cwd


def load_feature_links(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    features = data.get("features")
    if not isinstance(features, dict) or not features:
        raise ValueError(f"Invalid feature-links.json at {path}")
    adj = {k: set(v.get("links", [])) for k, v in features.items()}
    for u, info in features.items():
        for v in info.get("links", []):
            if v in adj:
                adj[v].add(u)
    return features, adj


def classify_file(rel_path):
    p = rel_path.replace("\\", "/")
    if p.endswith(GOLDEN_SUFFIXES):
        return "golden"
    if p.startswith("python/tests/ut/pypto_pro/"):
        return "py_ut"
    if p.startswith("python/tests/st/pypto_pro/"):
        return "py_st"
    if p.startswith("framework/tests/ut/"):
        return "cpp_ut"
    if p.startswith("docs/"):
        return "docs"
    if (
        p.startswith("python/pypto_pro/")
        or p.startswith("python/src/bindings/")
        or p.startswith("python/pypto/pypto_impl/")
        or p.startswith("framework/include/ir/")
        or p.startswith("framework/src/interface/ir/")
        or p.startswith("framework/include/pypto_pro/")
        or p.startswith("framework/src/interface/pypto_pro/")
    ):
        return "prod"
    return "other"


def parse_unified_diff(diff_text):
    """Return {rel_path: {'added': [(line_no, text)], 'removed': [(line_no, text)]}}."""
    files = {}
    cur_file = None
    new_line = 0
    old_line = 0
    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            cur_file = raw[6:].strip()
            files.setdefault(cur_file, {"added": [], "removed": []})
        elif raw.startswith("+++ /dev/null"):
            cur_file = None
        elif raw.startswith("@@ "):
            m = re.match(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", raw)
            if m:
                old_line = int(m.group(1))
                new_line = int(m.group(2))
        elif cur_file is not None:
            if raw.startswith("+") and not raw.startswith("+++"):
                files[cur_file]["added"].append((new_line, raw[1:]))
                new_line += 1
            elif raw.startswith("-") and not raw.startswith("---"):
                files[cur_file]["removed"].append((old_line, raw[1:]))
                old_line += 1
            elif raw.startswith(" "):
                old_line += 1
                new_line += 1
    return files


def read_file_content(repo_root, rel_path, commit_ref=None):
    if commit_ref:
        result = subprocess.run(
            ["git", "show", f"{commit_ref}:{rel_path}"],
            cwd=str(repo_root),
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout
    full = repo_root / rel_path
    if full.is_file():
        return full.read_text(encoding="utf-8", errors="replace")
    return None


def collect_changes(repo_root, args):
    """Collect changed files, unified diff per file, and ref for reading content."""
    commit_ref = None
    if args.files:
        changed = {}
        for f in args.files:
            p = Path(f)
            if p.is_absolute():
                try:
                    rel = str(p.resolve().relative_to(repo_root.resolve()))
                except ValueError:
                    rel = str(p)
            else:
                rel = str(p)
            content = read_file_content(repo_root, rel)
            if content is None:
                raise FileNotFoundError(f"File not found: {f}")
            changed[rel] = {
                "added": [(idx, line) for idx, line in enumerate(content.splitlines(), 1)],
                "removed": [],
            }
        return changed, None

    if args.commit:
        diff_text = run_git(repo_root, ["show", "--format=", "--unified=0", args.commit])
        changed = parse_unified_diff(diff_text)
        commit_ref = args.commit
    elif args.base:
        diff_text = run_git(repo_root, ["diff", "--unified=0", f"{args.base}...HEAD"])
        changed = parse_unified_diff(diff_text)
    elif args.staged:
        diff_text = run_git(repo_root, ["diff", "--cached", "--unified=0"])
        changed = parse_unified_diff(diff_text)
    else:
        diff_text = run_git(repo_root, ["diff", "--unified=0", "HEAD"])
        changed = parse_unified_diff(diff_text)
        untracked = run_git(repo_root, ["ls-files", "--others", "--exclude-standard"]).splitlines()
        for rel in untracked:
            if classify_file(rel) in ("prod", "py_ut", "py_st", "cpp_ut", "golden"):
                content = read_file_content(repo_root, rel)
                if content is not None:
                    changed[rel] = {
                        "added": [(idx, line) for idx, line in enumerate(content.splitlines(), 1)],
                        "removed": [],
                    }

    if not changed:
        raise ValueError("未检测到可审计的代码或测试改动；请确认工作区存在变更，或改用 --commit / --base / --files")
    return changed, commit_ref


def map_modules_and_features(prod_files, diff_map, features_meta=None):
    modules = {}
    features = set()
    # Use the graph's exact API spellings, including APIs that seed more than one node.
    api_owners = {}
    for key, entry in (features_meta or {}).items():
        for alias in entry.get("aliases", []):
            name = alias.lstrip("@")
            if name.startswith(("pl.", "pld.", "vf.")):
                api_owners.setdefault(name, set()).add(key)
    for rel in prod_files:
        matched_mod = False
        for prefix, mod, feats in PATH_SIGNALS:
            if rel == prefix or (prefix.endswith("/") and rel.startswith(prefix)) or rel.startswith(prefix):
                modules.setdefault(mod, []).append(rel)
                features.update(feats)
                matched_mod = True
                break
        if not matched_mod:
            modules.setdefault("MOD-OTHER", []).append(rel)
        added_text = "\n".join(line for _, line in diff_map.get(rel, {}).get("added", []))
        for name in re.findall(r"(?<![\w.])(?:pl|pld|vf)(?:\.[A-Za-z_]\w*)+", added_text, re.ASCII):
            features.update(api_owners.get(name, ()))
        if rel == "python/pypto_pro/language/_api.py":
            for name in re.findall(r"^def ([A-Za-z_]\w*)\s*\(", added_text, re.M):
                features.update(api_owners.get("pl." + name, ()))
        for pattern, feat in DIFF_SYMBOL_FEATURES:
            if re.search(pattern, added_text):
                features.add(feat)
    return modules, features


def _call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def analyze_python_test(rel_path, content, is_st, findings, touched_lines=None):
    """AST-analyze a Python test file for negative/positive pairs and anti-patterns.

    When touched_lines (a set of added line numbers from git diff) is provided,
    per-function anti-pattern findings are scoped to functions overlapping the diff
    so pre-existing unrelated functions in large test files do not create noise.
    """
    info = {
        "file": rel_path,
        "test_funcs": 0,
        "raises_funcs": 0,
        "positive_funcs": 0,
        "has_golden_ref": bool(re.search(r"\.pypto(?:\.cce|\.cpp)?\b|golden|assert_matches_golden", content)),
        "has_substring_codegen": False,
        "has_sync": bool(re.search(r"\bsynchronize\s*\(", content)),
        "has_assert": False,
        "has_npu_exec": False,
        "text_lower": content.lower(),
    }
    try:
        tree = ast.parse(content)
    except SyntaxError as err:
        add_finding(
            findings,
            "PTA-001",
            "S1",
            f"测试文件存在 Python 语法错误，无法完成 AST 审计：{err.msg}",
            rel_path,
            err.lineno or 1,
            suggestion="修复测试文件语法错误后重跑审计",
        )
        return info

    lines = content.splitlines()
    has_file_seed = bool(re.search(r"manual_seed|np\.random\.seed|default_rng\s*\(\s*\d", content))

    def overlaps_diff(start_line, end_line):
        if touched_lines is None:
            return True
        return any(start_line <= ln <= end_line for ln in touched_lines)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            info["has_assert"] = True
            # Check substring-only codegen/IR check: assert "..." in cpp/code/ir_text
            if isinstance(node.test, ast.Compare) and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.In):
                left = node.test.left
                right = node.test.comparators[0]
                if isinstance(left, ast.Constant) and isinstance(left.value, str):
                    rname = _call_name(right).lower()
                    if any(tok in rname for tok in ("cpp", "cce", "code", "ir_text", "source", "content", "kernel")):
                        if overlaps_diff(node.lineno, getattr(node, "end_lineno", node.lineno)):
                            info["has_substring_codegen"] = True

        if isinstance(node, ast.Call):
            cname = _call_name(node.func)
            if "assert" in cname.lower() or cname.endswith("raises"):
                info["has_assert"] = True
            if cname in ("torch.npu.synchronize",) or cname.endswith(".npu"):
                if overlaps_diff(node.lineno, getattr(node, "end_lineno", node.lineno)):
                    info["has_npu_exec"] = True

    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.name.startswith("test_"):
            continue
        end_line = getattr(node, "end_lineno", node.lineno)
        fn_touched = overlaps_diff(node.lineno, end_line)
        info["test_funcs"] += 1
        fn_src_lines = lines[node.lineno - 1:end_line]
        fn_src = "\n".join(fn_src_lines)
        fn_has_raises = False
        fn_has_isnan = bool(re.search(r"\bisnan\b|\bisfinite\b", fn_src))
        fn_has_seed = has_file_seed or bool(re.search(r"manual_seed|np\.random\.seed|default_rng\s*\(\s*\d", fn_src))
        fn_has_rand = False
        rand_line = node.lineno

        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                cname = _call_name(sub.func)
                if cname in ("pytest.raises", "raises"):
                    fn_has_raises = True
                    if not fn_touched:
                        continue
                    exc_arg = sub.args[0] if sub.args else None
                    exc_name = _call_name(exc_arg) if exc_arg is not None else ""
                    if exc_name in BROAD_EXCEPTIONS:
                        add_finding(
                            findings,
                            "PTA-002",
                            "S1",
                            f"{node.name} 使用宽泛的 pytest.raises({exc_name})，无法锁定目标参数校验错误类",
                            rel_path,
                            sub.lineno,
                            lines[sub.lineno - 1].strip() if sub.lineno <= len(lines) else "",
                            "改为具体 _errors.py 错误子类（如 InvalidVal / InvalidType / NotSupported）并补充 match=",
                        )
                    has_match = any(kw.arg == "match" for kw in sub.keywords)
                    if not has_match and exc_name in PRO_ERROR_NAMES:
                        if not re.search(r"\.value\b|str\(\s*\w+\.value|message_of", fn_src):
                            add_finding(
                                findings,
                                "PTA-012",
                                "S2",
                                f"{node.name} 捕获 {exc_name} 但未断言报错消息（缺少 match= 或 exc_info.value 校验）",
                                rel_path,
                                sub.lineno,
                                lines[sub.lineno - 1].strip() if sub.lineno <= len(lines) else "",
                                "补充 match= 关键字校验错误消息中的期望值/实际值，防误匹配无关异常",
                            )

                if not fn_touched:
                    continue

                if cname.endswith("assert_close") or cname.endswith("allclose"):
                    for kw in sub.keywords:
                        if kw.arg == "equal_nan" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            if not fn_has_isnan:
                                add_finding(
                                    findings,
                                    "PTA-005",
                                    "S1",
                                    f"{node.name} 开启 equal_nan=True 但未独立校验 isnan/isfinite 掩码，"
                                    "可能遮蔽意外 NaN",
                                    rel_path,
                                    sub.lineno,
                                    lines[sub.lineno - 1].strip() if sub.lineno <= len(lines) else "",
                                    "先断言 torch.equal(torch.isnan(out), torch.isnan(ref))，"
                                    "再对有限位置做容差比对",
                                )
                        if (
                            kw.arg in ("atol", "rtol")
                            and isinstance(kw.value, ast.Constant)
                            and isinstance(kw.value.value, (int, float))
                        ):
                            if kw.value.value >= 0.1:
                                line_txt = lines[sub.lineno - 1] if sub.lineno <= len(lines) else ""
                                if "#" not in line_txt:
                                    add_finding(
                                        findings,
                                        "PTA-005",
                                        "S1",
                                        f"{node.name} 使用过松容差 {kw.arg}={kw.value.value} 且缺少依据注释",
                                        rel_path,
                                        sub.lineno,
                                        line_txt.strip(),
                                        "按算子契约与 dtype 精度收紧容差，或在同行注释写明数学误差依据",
                                    )

                if cname in (
                    "torch.rand",
                    "torch.randn",
                    "torch.randint",
                    "np.random.rand",
                    "np.random.randn",
                    "np.random.uniform",
                    "np.random.randint",
                ):
                    fn_has_rand = True
                    rand_line = sub.lineno

        if fn_touched and fn_has_rand and not fn_has_seed:
            add_finding(
                findings,
                "PTA-005",
                "S1",
                f"{node.name} 使用随机输入但未固定随机种子，精度失败不可复现",
                rel_path,
                rand_line,
                lines[rand_line - 1].strip() if rand_line <= len(lines) else "",
                "固定 seed（torch.manual_seed / np.random.default_rng），并补充定向边界输入",
            )

        if fn_has_raises:
            info["raises_funcs"] += 1
        else:
            info["positive_funcs"] += 1

    # PTA-003: negative tests without any positive counterpart in same file
    if info["raises_funcs"] > 0 and info["positive_funcs"] == 0:
        add_finding(
            findings,
            "PTA-003",
            "S2",
            f"{rel_path} 仅包含 {info['raises_funcs']} 个异常拒绝用例，缺少紧邻的合法对照组",
            rel_path,
            1,
            suggestion="在同文件补充至少一条紧邻合法对照用例，证明不是「一刀切全拒绝」",
        )

    # PTA-006: ST authenticity vs UT/ST confusion
    if is_st and info["test_funcs"] > 0:
        if not info["has_assert"]:
            add_finding(
                findings,
                "PTA-006",
                "S1",
                f"ST 文件 {rel_path} 未检测到结果比对断言，无法证明上板计算正确",
                rel_path,
                1,
                suggestion="补充与独立参考实现的数值比对断言（assert_close / torch.equal）",
            )
        if not info["has_sync"]:
            add_finding(
                findings,
                "PTA-006",
                "S2",
                f"ST 文件 {rel_path} 未显式调用 synchronize()，异步执行结果可能未落盘即校验",
                rel_path,
                1,
                suggestion="在结果回拷与比对前显式调用 torch.npu.synchronize()（或确认底层封装已同步）",
            )
    elif not is_st and info["has_npu_exec"]:
        add_finding(
            findings,
            "PTA-006",
            "S1",
            f"UT 文件 {rel_path} 包含真实 NPU 设备调用（.npu() / torch.npu.synchronize），混淆 UT 与 ST 边界",
            rel_path,
            1,
            suggestion="纯编译/mock 校验保留在 UT；需上板运行的用例移至 tests/st/pypto_pro/ 并区分前/后冒烟",
        )

    return info


def check_diff_suppression(test_files, diff_map, findings):
    """PTA-007: detect newly added unexplained skip/xfail or commented-out assertions in test diff."""
    for rel in test_files:
        for line_no, text in diff_map.get(rel, {}).get("added", []):
            stripped = text.strip()
            if re.search(r"@pytest\.mark\.(?:skip|xfail)\b", stripped):
                if not re.search(r"reason\s*=|skipif|\(\s*[fFrR]?['\"]", stripped):
                    add_finding(
                        findings,
                        "PTA-007",
                        "S1",
                        f"新增测试跳过/预期失败标记但未写明 reason：{stripped}",
                        rel,
                        line_no,
                        stripped,
                        "严禁无理由 skip/xfail 掩盖失败；若确属硬件/arch 限制，"
                        "请改用带明确 reason 的 skipif 或 soc marker",
                    )
            elif re.search(r"\bpytest\.skip\s*\(\s*\)", stripped):
                add_finding(
                    findings,
                    "PTA-007",
                    "S1",
                    f"新增无理由 pytest.skip()：{stripped}",
                    rel,
                    line_no,
                    stripped,
                    "严禁无理由 skip 掩盖失败；请补充明确跳过原因或修复用例",
                )
            if re.match(r"^#\s*(?:assert\b|torch\.testing\.assert_close|np\.testing\.assert_)", stripped):
                add_finding(
                    findings,
                    "PTA-007",
                    "S0",
                    "Diff 新增注释掉的断言语句，涉嫌关闭结果校验",
                    rel,
                    line_no,
                    stripped,
                    "恢复结果比对断言并定位根因，不得注释断言绕过失败",
                )


def run_delivery_gate(repo_root, args, flags, findings):
    """PTA-011: optional integration with pypto-pro-feature-delivery check_analysis.py."""
    analysis_path = Path(args.analysis).resolve()
    if not DELIVERY_GATE.exists():
        add_finding(
            findings,
            "PTA-011",
            "S1",
            f"未找到分析单门禁脚本：{DELIVERY_GATE}",
            str(analysis_path),
            1,
        )
        return
    cmd = [sys.executable, "-B", str(DELIVERY_GATE), "--file", str(analysis_path), "--json"]
    if args.tests:
        cmd += ["--tests", str(Path(args.tests).resolve())]
    cmd.extend(flags)
    result = subprocess.run(cmd, cwd=repo_root, text=True, capture_output=True, check=False)
    try:
        gate_findings = json.loads(result.stdout)
    except json.JSONDecodeError:
        gate_findings = None
    if (not isinstance(gate_findings, list) or result.returncode != int(bool(gate_findings))
            or not all(isinstance(item, dict) and "rule_id" in item and "message" in item for item in gate_findings)):
        add_finding(
            findings,
            "PTA-011",
            "S1",
            f"分析单门禁运行失败或结果无效（退出码 {result.returncode}）：{result.stderr.strip()}",
            str(analysis_path),
            1,
        )
        return
    for gf in gate_findings:
        add_finding(
            findings,
            "PTA-011",
            "S1",
            f"[联动门禁 {gf['rule_id']}] {gf['message']}",
            gf.get("file", str(analysis_path)),
            gf.get("line", 1),
            gf.get("snippet", ""),
            "按 pypto-pro-feature-delivery 门禁规则补齐分析单与用例表追溯",
        )


def mentions_feature(text, token):
    """Keep identifier boundaries so pl.add_extra and torch.matmul cannot cover pl.add or matmul."""
    if token not in text:
        return False
    if not re.fullmatch(r"[\w.]+", token, re.ASCII):
        return True
    return bool(re.search(r"(?<![\w.])" + re.escape(token) + r"(?!\w|\.[a-z_])", text, re.ASCII))


def run_audit(repo_root, args):
    features_meta, adj = load_feature_links(args.feature_links)
    diff_map, commit_ref = collect_changes(repo_root, args)

    buckets = {"prod": [], "py_ut": [], "py_st": [], "cpp_ut": [], "golden": [], "docs": [], "other": []}
    for rel in sorted(diff_map):
        buckets[classify_file(rel)].append(rel)

    modules, seed_features = map_modules_and_features(buckets["prod"], diff_map, features_meta)
    findings = []

    # Parse changed Python test files (scope per-function anti-pattern alerts to touched lines in diff modes)
    ut_infos = []
    st_infos = []
    scope_to_diff = not bool(args.files)
    for rel in buckets["py_ut"]:
        if rel.endswith(".py"):
            content = read_file_content(repo_root, rel, commit_ref)
            if content is not None:
                touched = {ln for ln, _ in diff_map.get(rel, {}).get("added", [])} if scope_to_diff else None
                ut_infos.append(analyze_python_test(rel, content, False, findings, touched))
    for rel in buckets["py_st"]:
        if rel.endswith(".py"):
            content = read_file_content(repo_root, rel, commit_ref)
            if content is not None:
                touched = {ln for ln, _ in diff_map.get(rel, {}).get("added", [])} if scope_to_diff else None
                st_infos.append(analyze_python_test(rel, content, True, findings, touched))

    all_py_tests = buckets["py_ut"] + buckets["py_st"]
    check_diff_suppression(all_py_tests, diff_map, findings)

    # PTA-001: layer-to-test mapping
    has_any_test = bool(buckets["py_ut"] or buckets["py_st"] or buckets["cpp_ut"])
    if buckets["prod"] and not has_any_test:
        add_finding(
            findings,
            "PTA-001",
            "S1",
            f"改动了 {len(buckets['prod'])} 个 PyPTO Pro 生产文件，但未包含任何 UT / ST / C++ UT 变更",
            buckets["prod"][0],
            1,
            suggestion="优先补充覆盖 IR/codegen 分支的 UT，并在关键路径补充 ST（前冒烟）",
        )
    else:
        if any(m in modules for m in ("MOD-01", "MOD-02", "MOD-08", "MOD-09", "MOD-10")) and not buckets["py_ut"]:
            add_finding(
                findings,
                "PTA-001",
                "S1",
                "改动了 Python 前端/解析/运行期逻辑，但未改动 python/tests/ut/pypto_pro/ 下任何 UT",
                buckets["prod"][0],
                1,
                suggestion="优先用 UT 校验参数门、builder、IR 与运行时分支覆盖",
            )
        if "MOD-05" in modules and not (buckets["py_ut"] or buckets["cpp_ut"]):
            add_finding(
                findings,
                "PTA-001",
                "S1",
                "改动了 Codegen / Backend（MOD-05），但缺少 Codegen UT 或 C++ UT 验证",
                modules["MOD-05"][0],
                1,
                suggestion="在 python/tests/ut/pypto_pro/codegen/ 或 framework/tests/ut/ 补充完整分支与 golden 校验",
            )

    # PTA-002: new validation or API without negative test
    prod_added_text = "\n".join(
        line for rel in buckets["prod"] for _, line in diff_map.get(rel, {}).get("added", [])
    )
    new_validation = bool(
        re.search(
            r"@_api_decl|@op_impl|raise\s+(?:"
            + "|".join(PRO_ERROR_NAMES)
            + r")\b|require_(?:int|const_int|enum|dtype|scalar|list)",
            prod_added_text,
        )
    )
    total_raises = sum(i["raises_funcs"] for i in ut_infos + st_infos)
    if new_validation and total_raises == 0 and not buckets["cpp_ut"]:
        add_finding(
            findings,
            "PTA-002",
            "S1",
            "生产代码新增接口声明或参数校验（@_api_decl / @op_impl / raise / require_*），"
            "但变更测试中无 pytest.raises 异常用例",
            buckets["prod"][0],
            1,
            suggestion="为每条新增校验补充正向、边界与异常（具体 _errors.py 错误类 + match）三态 UT",
        )

    # PTA-004: codegen/IR golden contract check
    touched_codegen_or_ir = any(m in modules for m in ("MOD-03", "MOD-04", "MOD-05"))
    if touched_codegen_or_ir:
        sub_only = [i["file"] for i in ut_infos if i["has_substring_codegen"] and not i["has_golden_ref"]]
        if sub_only and not buckets["golden"]:
            for fp in sub_only:
                add_finding(
                    findings,
                    "PTA-004",
                    "S1",
                    f"{fp} 在 IR/Codegen 改动中仅使用子串断言，未比对完整 .pypto / .pypto.cce / .pypto.cpp golden",
                    fp,
                    1,
                    suggestion="补充完整 golden 文件比对并人工核验 diff，避免子串匹配漏检周边指令/同步错误",
                )

    # PTA-009: C++ IR header struct/field change without C++ roundtrip/structural UT
    ir_header_edits = [
        rel
        for rel in buckets["prod"]
        if rel.startswith("framework/include/ir/")
        and rel.endswith(".h")
        and any(
            re.search(r"\b(?:struct|class|GetFieldDescriptors|_[;\s=])", line)
            for _, line in diff_map.get(rel, {}).get("added", [])
        )
    ]
    if ir_header_edits:
        ir_ut_tokens = ("io_text", "roundtrip", "structural_equal", "structural_hash", "test_type", "ir/")
        has_ir_cpp_ut = any(any(tok in rel for tok in ir_ut_tokens) for rel in buckets["cpp_ut"])
        if not has_ir_cpp_ut:
            add_finding(
                findings,
                "PTA-009",
                "S1",
                f"修改了 IR 核心头文件（{', '.join(ir_header_edits)}），但未同步补充 C++ IR 往返/结构比较 UT",
                ir_header_edits[0],
                1,
                suggestion="确认新字段已登记 GetFieldDescriptors，并补 test_io_text_dump_roundtrip / "
                "test_structural_equal / test_structural_hash",
            )

    # PTA-010: scope / arch dual-side coverage check
    touched_scope_arch = (
        any(f in seed_features for f in ("validate_target_ops", "arch"))
        or bool(re.search(r"validate_target_ops|CoreMask|section_cube|3510|9201", prod_added_text))
    )
    if touched_scope_arch and (ut_infos or st_infos):
        all_test_text = "\n".join(i["text_lower"] for i in ut_infos + st_infos)
        if re.search(r"\b9201\b", prod_added_text) and re.search(r"\b3510\b", prod_added_text):
            if not ("3510" in all_test_text and "9201" in all_test_text):
                add_finding(
                    findings,
                    "PTA-010",
                    "S2",
                    "生产改动同时涉及 3510 与 9201 架构分流，但变更测试未同时覆盖两个 arch",
                    buckets["prod"][0],
                    1,
                    suggestion="在 UT 中分别验证受支持 arch 正常生成与未支持 arch 明确报 NotSupported",
                )
        if re.search(r"section_cube|CoreMask::Cube", prod_added_text):
            if "section_cube" not in all_test_text or "section_vector" not in all_test_text:
                add_finding(
                    findings,
                    "PTA-010",
                    "S2",
                    "改动涉及 Cube/Vector 落核规则，建议测试同时覆盖 section_cube 与 section_vector 正反配对",
                    buckets["prod"][0],
                    1,
                    suggestion="为非法作用域拒绝紧邻配一条合法作用域对照用例",
                )

    # PTA-008: derive 1-hop cross-feature blind spots from feature-links.json
    all_test_corpus = "\n".join(
        [i["text_lower"] for i in ut_infos + st_infos]
        + [line.lower() for rel in buckets["cpp_ut"] for _, line in diff_map.get(rel, {}).get("added", [])]
    )
    hop1_blind_spots = []
    if buckets["prod"] and seed_features:
        # Count features, not spellings within one feature (e.g. profiling and Profiling).
        aliases = {
            key: {alias.lower() for alias in meta.get("aliases", []) if len(alias) >= 3}
            for key, meta in features_meta.items()
        }
        owners = Counter(alias for key, names in aliases.items() for alias in names | {key.lower()})
        hop1 = set()
        for seed in seed_features:
            for nb in adj.get(seed, set()):
                if nb not in seed_features:
                    hop1.add(nb)
        for nb in sorted(hop1):
            meta = features_meta[nb]
            tokens = {nb.lower()} | {alias for alias in aliases[nb] if owners[alias] == 1}
            mentioned = any(mentions_feature(all_test_corpus, tok) for tok in tokens)
            hop1_blind_spots.append({
                "feature": nb,
                "label": meta.get("label", nb),
                "orth": meta.get("orth", []),
                "why": meta.get("why", ""),
                "test_focus": meta.get("test_focus", ""),
                "covered_in_diff_tests": mentioned,
            })
        uncovered = [b for b in hop1_blind_spots if not b["covered_in_diff_tests"]]
        if uncovered:
            top_names = ", ".join(f"{b['feature']}({','.join(b['orth'])})" for b in uncovered[:6])
            add_finding(
                findings,
                "PTA-008",
                "S2",
                f"存在 {len(uncovered)} 项 1 阶高度关联特性未在变更测试中出现信号：{top_names}",
                buckets["prod"][0],
                1,
                suggestion="对照特性交叉盲区表逐项确认「已覆盖 / 需补测 / 不涉及（写源码依据）」",
            )

    # PTA-011: optional analysis/test-plan gate
    delivery_flags = []
    if args.analysis:
        scope = ["--" + name.replace("_", "-") for name in ("design_only", "ut_only", "verify_source")
                 if getattr(args, name)]
        delivery_flags = ["--analysis"] + (["--tests"] if args.tests else []) + scope
        run_delivery_gate(repo_root, args, scope, findings)

    # Summary & verdict
    counts = {"S0": 0, "S1": 0, "S2": 0}
    for f in findings:
        if f["severity"] in counts:
            counts[f["severity"]] += 1
    if counts["S0"] > 0:
        verdict = "BLOCKED"
    elif counts["S1"] > 0:
        verdict = "NEED_TESTS"
    else:
        verdict = "PASS"

    report = {
        "verdict": verdict,
        "counts": counts,
        "files": buckets,
        "modules": sorted(modules.keys()),
        "module_files": modules,
        "seed_features": sorted(seed_features),
        "delivery_flags": delivery_flags,
        "hop1_cross_features": hop1_blind_spots,
        "findings": findings,
    }
    return report


def format_markdown(report):
    lines = []
    lines.append("# PyPTO Pro 用例全面性自动扫描结果")
    lines.append("")
    c = report["counts"]
    lines.append(f"- **总体结论**：`{report['verdict']}`（S0: {c['S0']} / S1: {c['S1']} / S2: {c['S2']}）")
    f = report["files"]
    lines.append(
        f"- **文件统计**：生产 {len(f['prod'])} · Python UT {len(f['py_ut'])} · "
        f"Python ST {len(f['py_st'])} · C++ UT {len(f['cpp_ut'])} · Golden {len(f['golden'])} · Docs {len(f['docs'])}"
    )
    lines.append(f"- **涉及模块**：{', '.join(report['modules']) or '无'}")
    lines.append(f"- **命中的起点特性**：{', '.join(report['seed_features']) or '无'}")
    if report["delivery_flags"]:
        lines.append(f"- **联动门禁选项** {', '.join(report['delivery_flags'])}")
    lines.append("")
    lines.append("## 扫描发现（PTA-*）")
    lines.append("")
    if not report["findings"]:
        lines.append("未检出结构或反模式缺口；请继续完成第 2 阶段语义补审。")
    else:
        lines.append("| 级别 | 规则 | 位置 | 问题描述 | 建议 |")
        lines.append("|---|---|---|---|---|")
        for item in report["findings"]:
            loc = f"`{item['file']}:{item['line']}`" if item["file"] else "-"
            msg = item["message"].replace("|", "\\|")
            sug = item["suggestion"].replace("|", "\\|")
            lines.append(f"| {item['severity']} | {item['rule_id']} | {loc} | {msg} | {sug} |")
    lines.append("")
    if report["hop1_cross_features"]:
        lines.append("## 1 阶高度关联特性核查表（源自 feature-links.json）")
        lines.append("")
        lines.append("| 关联特性 | ORTH | 测试中出现信号 | 耦合原因 | 建议测试重点 |")
        lines.append("|---|---|---|---|---|")
        for b in report["hop1_cross_features"]:
            sig = "是" if b["covered_in_diff_tests"] else "未见信号"
            orth = ", ".join(b["orth"])
            why = b["why"].replace("|", "\\|")
            focus = b["test_focus"].replace("|", "\\|")
            lines.append(f"| `{b['feature']}`（{b['label']}） | {orth} | {sig} | {why} | {focus} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diff", action="store_true", help="scan working tree vs HEAD (default)")
    mode.add_argument("--staged", action="store_true", help="scan staged changes only")
    mode.add_argument("--commit", help="scan a specific git commit SHA")
    mode.add_argument("--base", help="scan git diff from <base>...HEAD")
    mode.add_argument("--files", nargs="+", help="scan explicit repo-relative or absolute file paths")
    parser.add_argument("--repo", help="repository root directory (defaults to git toplevel)")
    parser.add_argument("--feature-links", default=str(DEFAULT_FEATURE_LINKS), help="path to feature-links.json")
    parser.add_argument("--analysis", help="optional requirement analysis sheet to cross-check via check_analysis.py")
    parser.add_argument("--tests", help="optional test plan sheet (used with --analysis)")
    parser.add_argument("--design-only", action="store_true", help="require unexecuted cases in --tests")
    parser.add_argument("--ut-only", action="store_true", help="require UT cases in --tests")
    parser.add_argument("--verify-source", action="store_true", help="verify baseline citations in --analysis")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON report")
    parser.add_argument("--markdown", action="store_true", help="emit Markdown summary report (default)")
    args = parser.parse_args(argv)
    if (args.design_only or args.ut_only) and not args.tests:
        parser.error("--design-only and --ut-only require --tests")
    if (args.tests or args.verify_source) and not args.analysis:
        parser.error("--tests and --verify-source require --analysis")

    try:
        repo_root = find_repo_root(args.repo)
        report = run_audit(repo_root, args)
    except (OSError, ValueError, RuntimeError, KeyError, json.JSONDecodeError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_markdown(report))
    return 1 if (report["counts"]["S0"] > 0 or report["counts"]["S1"] > 0) else 0


if __name__ == "__main__":
    sys.exit(main())
