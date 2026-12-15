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

"""Unit tests for pypto-pro-test-audit scanner rules PTA-001 through PTA-012."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parent / "scan_test_coverage.py"
FEATURE_LINKS = Path(__file__).resolve().parents[2] / "pypto-pro-feature-delivery/references/feature-links.json"
TEST_GIT = ["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false"]


def init_git_repo(root):
    subprocess.run(["git", "init", "-q"], cwd=str(root), check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(root), check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=str(root), check=True)
    (root / "README.md").write_text("init\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=str(root), check=True)
    subprocess.run([*TEST_GIT, "commit", "-q", "-m", "init"], cwd=str(root), check=True)


def write_rel(root, rel_path, content):
    p = root / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


class ScanTestCoverageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pro-test-audit-")
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        init_git_repo(self.repo)

    def run_scan(self, extra_args=None):
        cmd = [
            sys.executable,
            "-B",
            str(SCRIPT),
            "--repo",
            str(self.repo),
            "--feature-links",
            str(FEATURE_LINKS),
            "--json",
        ]
        if extra_args:
            cmd.extend(extra_args)
        else:
            cmd.append("--diff")
        res = subprocess.run(cmd, text=True, capture_output=True, check=False)
        data = json.loads(res.stdout) if res.stdout.strip() else {}
        return res, data

    def test_empty_diff_returns_two(self):
        res, _ = self.run_scan(["--diff"])
        self.assertEqual(res.returncode, 2)
        self.assertIn("未检测到", res.stderr)

    def test_incremental_delivery_paths_seed_direct_features(self):
        cases = {"interop.py": ("MOD-01", "device_export", "sanitizer"),
                 "runtime/device_compile.py": ("MOD-06", "device_export", "jit")}
        for kind in ("elementwise", "reduction", "matmul", "vector"):
            cases[f"ir/op/{kind}_ops.py"] = ("MOD-02", "tile_compute", "dtype_bitwidth")
        for suffix, (module, seed, adjacent) in cases.items():
            with self.subTest(path=suffix):
                path = "python/pypto_pro/" + suffix
                write_rel(self.repo, path, "lanes = 1 if len(cores) == 2 else 0\n")
                _, report = self.run_scan()
                (self.repo / path).unlink()
                self.assertEqual(report["modules"], [module])
                self.assertIn(seed, report["seed_features"])
                self.assertIn(adjacent, {row["feature"] for row in report["hop1_cross_features"]})
                self.assertIn("PTA-008", {f["rule_id"] for f in report["findings"]})

    def test_feature_symbols_in_shared_code(self):
        path = "python/pypto_pro/language/_api.py"
        cases = (
            ("interop.export_device(kernel)", "device_export"),
            ("@_api_decl\ndef add(x, y): pass", "tile_compute"),
            ("pl.gather(x)", "tile_compute"),
            ("pl.add(x, y)", "tile_compute"),
        )
        for text, feature in cases:
            with self.subTest(text=text):
                write_rel(self.repo, path, text)
                _, report = self.run_scan()
                self.assertIn(feature, report["seed_features"])

    def test_analysis_scope_forwarding(self):
        delivery = SCRIPT.parents[2] / "pypto-pro-feature-delivery/scripts"
        sys.path.insert(0, str(delivery))
        self.addCleanup(sys.path.remove, str(delivery))
        from test_delivery import complete_fixture, edit_row
        analysis, tests = complete_fixture()
        write_rel(self.repo, "analysis.md", analysis)
        path = "python/tests/ut/pypto_pro/test_example.py"
        write_rel(self.repo, path, "def test_value():\n    assert value == 1\n")
        args = ["--files", path, "--analysis", str(self.repo / "analysis.md"),
                "--tests", str(self.repo / "tests.md"), "--design-only", "--ut-only"]
        for change in ({}, {"状态": "通过"}, {"UT/ST": "ST"}):
            write_rel(self.repo, "tests.md", edit_row(tests, "TC-001", change))
            result, report = self.run_scan(args)
            self.assertEqual(result.returncode, int(bool(change)), result.stderr)
            self.assertEqual(report["delivery_flags"], ["--analysis", "--tests", "--design-only", "--ut-only"])
            self.assertEqual(bool(change), any(f["rule_id"] == "PTA-011" for f in report["findings"]))
        for missing in (["--design-only"], ["--ut-only"], ["--tests", "tests.md"]):
            self.assertEqual(self.run_scan(missing)[0].returncode, 2)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.repo, text=True).strip()
        sheet = analysis.replace("c01cbeb6543329abb6f9f3c9e4a2b3161e2cd8c3", sha)
        write_rel(self.repo, "tests.md", tests)
        for line, expected in ((1, 0), (2, 1)):
            write_rel(self.repo, "analysis.md", sheet.replace("scripts/test_delivery.py", f"README.md:{line}"))
            result, report = self.run_scan([*args, "--verify-source"])
            self.assertEqual(result.returncode, expected, report)
            if expected:
                self.assertIn("PRA-004", report["findings"][0]["message"])

    def test_debug_and_sync_paths_seed_distinct_features(self):
        tracked = {"explicit_sync", "data_dump", "profiling", "device_debug"}
        paths = {
            "language/_system_api.py": {"explicit_sync"},
            "ir/op/system_ops.py": {"explicit_sync"},
            "ir/op/debug_ops.py": {"data_dump", "profiling", "device_debug"},
            "include/pypto_assert.h": {"device_debug"},
            "include/pypto_dump.h": {"data_dump"},
            "include/pypto_profiler.h": {"profiling"},
        }
        for path, expected in paths.items():
            with self.subTest(path=path):
                path = "python/pypto_pro/" + path
                write_rel(self.repo, path, "\n")
                _, report = self.run_scan(["--files", path])
                self.assertEqual(tracked.intersection(report["seed_features"]), expected)

    def test_debug_and_sync_symbols_seed_features_outside_specialized_paths(self):
        signals = {
            "explicit_sync": ("sync_src", "sync_dst", "set_cross_core", "wait_cross_core", "dsb", "dcci",
                              "sync_all", "mutex_lock", "mutex_unlock", "wait_pre_task_end", "set_next_task_start",
                              "bar_all", "bar_fix", "bar_m", "bar_mte1", "bar_mte2", "bar_mte3"),
            "device_debug": ("pl.printf", "debug.printf", "pto_assert", "debug.assert", "pl.trap", "debug.trap"),
            "profiling": ("pl.mark_stamp",),
            "data_dump": ("pl.dump_data",),
        }
        path = "python/pypto_pro/runtime/jit.py"
        cases = [(symbol, {feature}) for feature, symbols in signals.items() for symbol in symbols]
        cases.extend([("enable_debug_print", {"device_debug", "data_dump"}), ("bar_missing", set())])
        for symbol, expected in cases:
            with self.subTest(symbol=symbol):
                write_rel(self.repo, path, f'op = "{symbol}"\n')
                _, report = self.run_scan()
                self.assertEqual(signals.keys() & set(report["seed_features"]), expected)

    def test_shared_aliases_do_not_establish_cross_feature_coverage(self):
        prod = "framework/src/interface/pypto_pro/backend/backend_cce_ops.cpp"
        ut = "python/tests/ut/pypto_pro/ir/test_observe.py"
        write_rel(self.repo, prod, "// adjust lowering\n")
        tracked = {"data_dump", "profiling", "device_debug"}
        for operation, covered in (
            ("", set()),
            ("pl.printf('ok')", {"device_debug"}),
            ("emit('debug.trap')", {"device_debug"}),
            ("pl.dump_data(t)", {"data_dump"}),
            ("pl.mark_stamp(1)", {"profiling"}),
        ):
            with self.subTest(operation=operation):
                write_rel(self.repo, ut, "from pypto_pro.ir.op import debug_ops\n"
                          "def test_observe():\n    enable_debug_print = True\n"
                          f"    {operation}\n    assert enable_debug_print\n")
                _, report = self.run_scan()
                hop1 = {row["feature"]: row["covered_in_diff_tests"] for row in report["hop1_cross_features"]}
                self.assertEqual({key: hop1[key] for key in tracked}, {key: key in covered for key in tracked})
                self.assertIn("PTA-008", {f["rule_id"] for f in report["findings"]})

    def test_tile_signal_requires_a_distinct_identifier(self):
        write_rel(self.repo, "python/pypto_pro/ir/op/tile_ops.py", "x = 1\n")
        for name in ("pl.add_unknown", "mypl.add", "torch.matmul", "pl.matmul_mx", "pl.add", "pl.matmul"):
            with self.subTest(name=name):
                write_rel(self.repo, "python/tests/ut/pypto_pro/test_signal.py",
                          f"def test_check():\n    assert {name}(x)\n")
                _, report = self.run_scan()
                covered = {v["feature"]: v["covered_in_diff_tests"] for v in report["hop1_cross_features"]}
                self.assertEqual(covered["tile_compute"], name in ("pl.add", "pl.matmul"))

    def test_prod_change_without_tests_triggers_pta001_and_pta002(self):
        write_rel(
            self.repo,
            "python/pypto_pro/ir/op/memory_ops.py",
            "@op_impl('foo')\ndef _build_foo(x):\n    raise InvalidVal('bad')\n",
        )
        res, data = self.run_scan(["--diff"])
        self.assertEqual(res.returncode, 1)
        self.assertLessEqual({"memory", "layout", "alignment", "valid_shape"}, set(data["seed_features"]))
        rules = {f["rule_id"] for f in data["findings"]}
        self.assertIn("PTA-001", rules)
        self.assertIn("PTA-002", rules)
        self.assertIn("PTA-008", rules)

    def test_broad_exception_and_missing_match_and_no_positive_pair(self):
        write_rel(
            self.repo,
            "python/pypto_pro/ir/op/tile_ops.py",
            "@op_impl('foo')\ndef _build_foo(x):\n    raise InvalidVal('bad')\n",
        )
        write_rel(
            self.repo,
            "python/tests/ut/pypto_pro/ir/op/test_foo.py",
            "import pytest\n"
            "def test_bad_broad():\n"
            "    with pytest.raises(Exception):\n"
            "        pass\n"
            "def test_bad_no_match():\n"
            "    with pytest.raises(InvalidVal):\n"
            "        pass\n",
        )
        res, data = self.run_scan(["--diff"])
        self.assertEqual(res.returncode, 1)
        self.assertLessEqual({"memory", "layout", "alignment", "valid_shape"}, set(data["seed_features"]))
        rules = {f["rule_id"] for f in data["findings"]}
        self.assertIn("PTA-002", rules)
        self.assertIn("PTA-003", rules)
        self.assertIn("PTA-012", rules)

    def test_substring_only_codegen_without_golden_triggers_pta004(self):
        write_rel(
            self.repo,
            "framework/src/interface/pypto_pro/backend/backend_cce_ops.cpp",
            "// emit TADD\n",
        )
        write_rel(
            self.repo,
            "python/tests/ut/pypto_pro/codegen/test_add.py",
            "def test_add_codegen():\n"
            "    cpp = 'TADD(a, b, c);'\n"
            "    assert 'TADD(' in cpp\n",
        )
        res, data = self.run_scan(["--diff"])
        self.assertEqual(res.returncode, 1)
        rules = {f["rule_id"] for f in data["findings"]}
        self.assertIn("PTA-004", rules)

    def test_precision_antipatterns_trigger_pta005(self):
        write_rel(
            self.repo,
            "python/pypto_pro/ir/op/reg_ops.py",
            "def _build_vf_cast():\n    pass\n",
        )
        write_rel(
            self.repo,
            "python/tests/ut/pypto_pro/ir/op/test_vf_prec.py",
            "import torch\n"
            "def test_bad_prec():\n"
            "    x = torch.randn(16)\n"
            "    torch.testing.assert_close(x, x, rtol=0.2, atol=0.5, equal_nan=True)\n",
        )
        res, data = self.run_scan(["--diff"])
        self.assertEqual(res.returncode, 1)
        pta5 = [f for f in data["findings"] if f["rule_id"] == "PTA-005"]
        self.assertGreaterEqual(len(pta5), 3)

    def test_st_missing_assert_and_ut_npu_confusion_trigger_pta006(self):
        write_rel(
            self.repo,
            "python/pypto_pro/runtime/jit.py",
            "def launch():\n    pass\n",
        )
        write_rel(
            self.repo,
            "python/tests/st/pypto_pro/frontend/test_fake_st.py",
            "def test_run_only():\n    x = 1 + 1\n",
        )
        write_rel(
            self.repo,
            "python/tests/ut/pypto_pro/runtime/test_fake_ut.py",
            "import torch\ndef test_calls_npu():\n    torch.npu.synchronize()\n    assert True\n",
        )
        res, data = self.run_scan(["--diff"])
        self.assertEqual(res.returncode, 1)
        pta6 = [f for f in data["findings"] if f["rule_id"] == "PTA-006"]
        self.assertGreaterEqual(len(pta6), 2)

    def test_commented_assert_and_unexplained_skip_trigger_pta007(self):
        write_rel(
            self.repo,
            "python/pypto_pro/ir/op/memory_ops.py",
            "def helper():\n    pass\n",
        )
        write_rel(
            self.repo,
            "python/tests/ut/pypto_pro/ir/op/test_skip.py",
            "import pytest\n"
            "@pytest.mark.skip\n"
            "def test_skipped():\n"
            "    # assert out == ref\n"
            "    pass\n",
        )
        res, data = self.run_scan(["--diff"])
        self.assertEqual(res.returncode, 1)
        self.assertEqual(data["verdict"], "BLOCKED")
        rules = {f["rule_id"] for f in data["findings"]}
        self.assertIn("PTA-007", rules)

    def test_ir_header_change_without_cpp_ut_triggers_pta009(self):
        write_rel(
            self.repo,
            "framework/include/ir/type.h",
            "struct FooType { int x_; static constexpr auto GetFieldDescriptors() {} };\n",
        )
        write_rel(
            self.repo,
            "python/tests/ut/pypto_pro/codegen/test_foo.py",
            "def test_ok():\n    assert True\n",
        )
        write_rel(
            self.repo,
            "python/tests/ut/pypto_pro/codegen/test_foo.pypto.cce",
            "// golden\n",
        )
        res, data = self.run_scan(["--diff"])
        self.assertEqual(res.returncode, 1)
        rules = {f["rule_id"] for f in data["findings"]}
        self.assertIn("PTA-009", rules)

    def test_clean_well_tested_change_passes_exit_zero(self):
        write_rel(
            self.repo,
            "python/pypto_pro/ir/op/tile_ops.py",
            "@op_impl('foo')\ndef _build_foo(x):\n    raise InvalidVal('expected positive, got 0')\n",
        )
        write_rel(
            self.repo,
            "python/tests/ut/pypto_pro/ir/op/test_foo.py",
            "import pytest\n"
            "def test_foo_valid():\n"
            "    assert 1 == 1\n"
            "def test_foo_invalid():\n"
            "    with pytest.raises(InvalidVal, match='expected positive, got 0'):\n"
            "        raise InvalidVal('expected positive, got 0')\n",
        )
        res, data = self.run_scan(["--diff"])
        self.assertEqual(res.returncode, 0, data)
        self.assertEqual(data["verdict"], "PASS")

    def test_positional_skip_reason_and_untouched_legacy_test_no_false_positive(self):
        write_rel(
            self.repo,
            "python/tests/st/pypto_pro/frontend/test_existing.py",
            "import pytest, torch\n"
            "def test_legacy_unseeded():\n"
            "    x = torch.randn(4)\n"
            "    torch.npu.synchronize()\n"
            "    assert x.shape == (4,)\n",
        )
        subprocess.run(["git", "add", "."], cwd=str(self.repo), check=True)
        subprocess.run([*TEST_GIT, "commit", "-q", "-m", "add legacy"], cwd=str(self.repo), check=True)
        write_rel(
            self.repo,
            "python/pypto_pro/ir/op/debug_ops.py",
            "def _helper_mark():\n    return 1\n",
        )
        write_rel(
            self.repo,
            "python/tests/ut/pypto_pro/ir/op/test_mark.py",
            "def test_mark():\n    assert True\n",
        )
        write_rel(
            self.repo,
            "python/tests/st/pypto_pro/frontend/test_existing.py",
            "import pytest, torch\n"
            "def test_legacy_unseeded():\n"
            "    x = torch.randn(4)\n"
            "    torch.npu.synchronize()\n"
            "    assert x.shape == (4,)\n"
            "def test_new_clean():\n"
            "    if False:\n"
            "        pytest.skip('NPU unavailable')\n"
            "    torch.manual_seed(0)\n"
            "    torch.npu.synchronize()\n"
            "    assert 1 == 1\n",
        )
        res, data = self.run_scan(["--diff"])
        self.assertEqual(res.returncode, 0, data)
        self.assertEqual(data["verdict"], "PASS")

    def test_struct_type_and_io_text_map_to_mod03_not_mod04(self):
        write_rel(
            self.repo,
            "framework/src/interface/ir/transforms/struct_type.cpp",
            "// adjust StructDeclarationOrder\n",
        )
        write_rel(
            self.repo,
            "framework/tests/ut/interface/src/ir/test_io_text_dump_roundtrip.cpp",
            "TEST(IoText, StructOrder) { EXPECT_TRUE(true); }\n",
        )
        res, data = self.run_scan(["--diff"])
        self.assertEqual(res.returncode, 0, data)
        self.assertIn("MOD-03", data["modules"])
        self.assertNotIn("MOD-04", data["modules"])


if __name__ == "__main__":
    unittest.main()
