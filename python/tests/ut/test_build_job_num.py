# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host tests for explicit build parallelism through both real build callers."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]


def load_source(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class TestBuildJobNum(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved_setup = sys.modules.get("setup")
        cls.setup = load_source("setup", "setup.py")
        cls.build = load_source("_host_build_job_num", "build_ci.py")
        cls.calls = 0

    @classmethod
    def tearDownClass(cls):
        if cls.saved_setup is None:
            sys.modules.pop("setup", None)
        else:
            sys.modules["setup"] = cls.saved_setup
        sys.modules.pop("_host_build_job_num", None)
        if os.environ.get("PYPTO_HOST_CALL_AUDIT"):
            Path(os.environ["PYPTO_HOST_CALL_AUDIT"]).write_text(json.dumps({"actualSharedCalls": cls.calls}))

    def check_case(self, generator, explicit, env_value, expected):
        env = dict(os.environ)
        env.pop("PYPTO_BUILD_JOB_NUM", None)
        if env_value is not None:
            env["PYPTO_BUILD_JOB_NUM"] = env_value
        code = self.setup.get_job_num.__code__
        previous = sys.getprofile()

        def audit(frame, event, _arg):
            if event == "call" and frame.f_code is code:
                type(self).calls += 1

        with patch.dict(os.environ, env, clear=True):
            sys.setprofile(audit)
            try:
                result = [
                    self.setup.get_job_num(explicit, generator),
                    self.setup.CMakeBuild._get_job_num(explicit, generator),
                    self.build.BuildParam._get_job_num(explicit, generator),
                ]
            finally:
                sys.setprofile(previous)
        if expected == "auto":
            self.assertTrue(all(isinstance(value, int) and value > 0 for value in result), result)
        else:
            self.assertEqual(result, [expected] * 3)


def make_test(generator, explicit, env_value, expected):
    def test(self):
        self.check_case(generator, explicit, env_value, expected)
    return test


CASES = [(1, None, 1), (3, "9", 3), (0, "7", 7), (-2, "2", 2), (None, "8", 8), (None, "bad", None)]
for gen_index, generator in enumerate(["Ninja", "NINJA", " Ninja ", "\"Ninja\"", "Unix Makefiles"]):
    for case_index, (explicit, env_value, expected) in enumerate(CASES):
        if generator == "Unix Makefiles" and expected is None:
            expected = "auto"
        setattr(
            TestBuildJobNum, f"test_override_{gen_index}_{case_index}",
            make_test(generator, explicit, env_value, expected),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
