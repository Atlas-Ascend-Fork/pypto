#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Regression tests for scripts/check_slice_spacing.py."""

from pathlib import Path
import tempfile
import unittest

from scripts.check_slice_spacing import fix_file


class TestFixFile(unittest.TestCase):
    def test_preserve_separators_in_string_literals(self):
        # str.splitlines breaks on all of these, the tokenizer only on "\n".
        for separator in ("\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"):
            with self.subTest(separator=repr(separator)):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "sample.py"
                    path.write_text(f'value = "a{separator}b"\nresult = a[1 : 2,3]\n', encoding="utf-8")
                    self.assertTrue(fix_file(path))
                    content = path.read_text(encoding="utf-8")
                    self.assertIn(f'"a{separator}b"', content)
                    self.assertIn("result = a[1:2, 3]", content)
                    self.assertFalse(fix_file(path))

    def test_file_without_trailing_newline(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.py"
            path.write_text("value = a[1 : 2,3]", encoding="utf-8")
            self.assertTrue(fix_file(path))
            self.assertEqual(path.read_text(encoding="utf-8"), "value = a[1:2, 3]")


if __name__ == "__main__":
    unittest.main()
