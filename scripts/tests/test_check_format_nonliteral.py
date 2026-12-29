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
"""Tests of the format-string hook: comment handling, diff parsing and the exemption of a function."""

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import check_format_nonliteral as hook


class TestStripComments(unittest.TestCase):
    def test_block_comment_is_removed(self):
        lines = ["/* printf(fmt, ap) is documented here", " * snprintf(buf, sizeof(buf), fmt, ap)", " */",
                 'printf("%d", 1);']
        code = hook.strip_comments(lines)
        self.assertEqual([hook.CALL_PATTERN.search(ln) is not None for ln in code],
                         [False, False, False, True])

    def test_line_comment_is_removed(self):
        code = hook.strip_comments(['printf("%d", 1); // printf(fmt, ap)'])
        self.assertEqual(code, ['printf("%d", 1);' + " " * 19])

    def test_comment_marker_inside_string_is_kept(self):
        code = hook.strip_comments(['const char* s = "/* not a comment */"; printf(fmt, ap);'])
        self.assertIn("/* not a comment */", code[0])
        self.assertIsNotNone(hook.CALL_PATTERN.search(hook.strip_strings(code[0])))

    def test_block_comment_ending_on_the_same_line(self):
        # "/* printf(fmt, ap) */" has 21 characters and is replaced by as many spaces, the space
        # before and the space after it are kept.
        code = hook.strip_comments(['int a = 1; /* printf(fmt, ap) */ int b = 2;'])
        self.assertEqual(code, ['int a = 1;' + " " * 22 + ' int b = 2;'])


class TestIsExempt(unittest.TestCase):
    def test_format_attribute_on_the_line_of_the_opening_brace(self):
        lines = ['__attribute__((format(printf, 2, 0))) void Log(const char* fmt, va_list ap) {',
                 '    vfprintf(stderr, fmt, ap);']
        self.assertTrue(hook.is_exempt(lines[:1]))

    def test_format_attribute_on_the_line_above_the_opening_brace(self):
        lines = ['void Log(const char* fmt, va_list ap) __attribute__((format(printf, 1, 0)))', '{',
                 '    char body[8];', '    vsnprintf(body, sizeof(body), fmt, ap);']
        # The lone "{" on the line above the call must not make the hook look at an unrelated line
        # of the file, which is what list.index() did.
        self.assertTrue(hook.is_exempt(lines[:3]))

    def test_no_format_attribute(self):
        lines = ['void Log(const char* fmt, va_list ap) {', '    vfprintf(stderr, fmt, ap);']
        self.assertFalse(hook.is_exempt(lines[:1]))

    def test_pragma_silencing_the_warning(self):
        lines = ['#pragma GCC diagnostic ignored "-Wformat-nonliteral"', '    vfprintf(stderr, fmt, ap);']
        self.assertTrue(hook.is_exempt(lines[:1]))


class TestStagedAddedLines(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.repo = Path(self.directory.name)
        subprocess.run(["git", "-C", str(self.repo), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t",
                        "commit", "-q", "--allow-empty", "-m", "init"], check=True)

    def stage(self, name, content):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        subprocess.run(["git", "-C", str(self.repo), "add", "-A"], check=True)

    def test_lines_starting_with_plus_or_minus(self):
        self.stage("a.cpp", "int old;\n")
        self.stage("a.cpp", "++cnt;\nprintf(fmt, ap);\n--i;\n")
        # "++cnt;" and "--i;" are added lines, the removed "int old;" is not counted.
        added = list(hook.staged_added_lines(self.repo, ["a.cpp"]))
        self.assertEqual([(number, content) for _, number, content in added],
                         [(1, "++cnt;"), (2, "printf(fmt, ap);"), (3, "--i;")])

    def test_only_the_files_passed_by_pre_commit_are_read(self):
        self.stage("src/a.cpp", "printf(fmt, ap);\n")
        self.stage("tests/third_party/b.cpp", "printf(fmt, ap);\n")
        added = list(hook.staged_added_lines(self.repo, ["src/a.cpp"]))
        self.assertEqual([file for file, _, _ in added], ["src/a.cpp"])

    def test_a_file_outside_the_diff_does_not_fail(self):
        self.stage("src/a.cpp", "printf(fmt, ap);\n")
        # An unchanged file and a file that does not exist are skipped instead of making git fail.
        added = list(hook.staged_added_lines(self.repo, ["src/a.cpp", "src/unchanged.cpp"]))
        self.assertEqual(len(added), 1)

    def test_git_failure_is_reported(self):
        with patch.object(hook.subprocess, "run", return_value=subprocess.CompletedProcess(
                args=[], returncode=128, stdout="", stderr="fatal: not a git repository")):
            with self.assertRaises(RuntimeError) as ctx:
                list(hook.staged_added_lines(self.repo, ["a.cpp"]))
        self.assertIn("not a git repository", str(ctx.exception))


class TestCheckFile(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.repo = Path(self.directory.name)
        subprocess.run(["git", "-C", str(self.repo), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t",
                        "commit", "-q", "--allow-empty", "-m", "init"], check=True)

    def violations(self, name, content):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        subprocess.run(["git", "-C", str(self.repo), "add", "-A"], check=True)
        added = [(number, line) for _, number, line in hook.staged_added_lines(self.repo, [name])]
        return [(number, func) for number, func, _ in hook.check_file(self.repo, name, added)]

    def test_call_in_a_comment_is_not_reported(self):
        found = self.violations("a.cpp", "/* snprintf(buf, sizeof(buf), fmt, ap)\n"
                                     " *   printf(fmt, ap)\n"
                                     " */\n")
        self.assertEqual(found, [])

    def test_call_with_a_variable_format_string_is_reported(self):
        found = self.violations("a.cpp", "void f(const char* fmt) { printf(fmt, 1); }\n")
        self.assertEqual(found, [(1, "printf")])

    def test_function_with_the_format_attribute_is_not_reported(self):
        found = self.violations("a.cpp", "void Log(const char* fmt, va_list ap)\n"
                                     "__attribute__((format(printf, 1, 0)))\n"
                                     "{\n"
                                     "    vfprintf(stderr, fmt, ap);\n"
                                     "}\n")
        self.assertEqual(found, [])

    def test_format_string_on_the_following_lines_is_not_reported(self):
        found = self.violations("a.cpp", 'void f(FILE* out) {\n'
                                     '    fprintf(out,\n'
                                     '            "%d\\n",\n'
                                     '            1);\n'
                                     '}\n')
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
