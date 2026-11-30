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
"""CPU-only regression tests for GoogleTest case discovery."""

from datetime import timedelta
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from utils.executable import Exec


class TestGTestCaseDiscovery(unittest.TestCase):
    @staticmethod
    def _case_names(stdout):
        executable = Exec(Path("unused-test-binary"))
        result = subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout)
        with patch.object(executable, "run", return_value=(result, "", timedelta())):
            return executable._get_case_name_list_origin()

    def test_regular_suites(self):
        stdout = "Running main() from gtest_main.cc\n\nFirstSuite.\n  FirstCase\n  SecondCase\nOtherSuite.\n  Case\n"
        self.assertEqual(
            self._case_names(stdout), ["FirstSuite.FirstCase", "FirstSuite.SecondCase", "OtherSuite.Case"]
        )

    def test_value_parameter_comments(self):
        stdout = "Values/ParameterSuite.\n  Case/0 # GetParam() = 42\n  Case/1 # GetParam() = \"hello world\"\n"
        self.assertEqual(self._case_names(stdout), ["Values/ParameterSuite.Case/0", "Values/ParameterSuite.Case/1"])

    def test_typed_suites(self):
        stdout = (
            "TypedSuite/0. # TypeParam = int\n  Case\n"
            "TypedSuite/1. # TypeParam = std::tuple<int, float>\n  Case\n"
        )
        self.assertEqual(self._case_names(stdout), ["TypedSuite/0.Case", "TypedSuite/1.Case"])

    def test_mixed_suites(self):
        stdout = (
            "RegularSuite.\n  FirstCase\n"
            "TypedSuite/0. # TypeParam = int\n  TypedCase\n"
            "OtherSuite.\n  LastCase\n"
            "Values/ParameterSuite.\n  Case/0 # GetParam() = 7\n"
        )
        self.assertEqual(
            self._case_names(stdout),
            ["RegularSuite.FirstCase", "TypedSuite/0.TypedCase", "OtherSuite.LastCase", "Values/ParameterSuite.Case/0"],
        )


if __name__ == "__main__":
    unittest.main()
