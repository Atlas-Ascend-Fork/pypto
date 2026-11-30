#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "extract_pass_log.py"
FUNCTIONS = (
    "TENSOR_main_1",
    "TENSOR___main___Unroll1_3",
    "TENSOR_model.forward_1",
    "TENSOR_encoder.layer.attention_2",
    "TENSOR_v1.2_3",
    "TENSOR_.leading_4",
    "TENSOR_trailing._5",
    "TENSOR_double..dot_6",
)


class ExtractPassLogTest(unittest.TestCase):
    def test_names_with_spaces_remain_supported(self):
        name = "TENSOR_existing spaced name_1"
        content = f"[INFO ] Apply pass <FuseOp> on function: {name}.\nlast detail at EOF\n"
        with tempfile.TemporaryDirectory(prefix="pass-log-spaces-") as directory:
            root = Path(directory)
            source = root / "input.log"
            source.write_text(content, encoding="utf-8")
            output = root / "output"
            result = subprocess.run(
                [sys.executable, str(SCRIPT), str(source), "-o", str(output), "-f", name],
                capture_output=True, text=True, check=False, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            logs = list(output.rglob("*.log"))
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0].name, f"Pass_00_FuseOp_{name}.log")
            self.assertEqual(logs[0].read_text(encoding="utf-8"), content)

    def test_start_marker_with_suffix_after_period_is_extracted(self):
        name = "TENSOR_model.forward_1"
        content = (
            f"[INFO ] [PassManager] Apply pass <FuseOp> on function: {name}. detail follows on the same line\n"
            "[INFO ] pass detail retained\n"
        )
        with tempfile.TemporaryDirectory(prefix="pass-log-suffix-") as directory:
            root = Path(directory)
            source = root / "input.log"
            source.write_text(content, encoding="utf-8")
            output = root / "output"
            result = subprocess.run(
                [sys.executable, str(SCRIPT), str(source), "-o", str(output), "-f", name],
                capture_output=True, text=True, check=False, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            logs = list(output.rglob("*.log"))
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0].name, f"Pass_00_FuseOp_{name}.log")
            self.assertEqual(logs[0].read_text(encoding="utf-8"), content)

    def test_repeated_passes_and_functions_with_shared_prefix(self):
        names = ("TENSOR_encoder.first_1", "TENSOR_encoder.second_2", "TENSOR_encoder.first_1")
        blocks = [
            f"Apply pass <FuseOp> on function: {name}.\n"
            f"detail {index}\n"
            f"The Runtime of pass FuseOp for program demo function {name} is 17 us.\n"
            for index, name in enumerate(names)
        ]
        with tempfile.TemporaryDirectory(prefix="pass-log-repeat-") as directory:
            root = Path(directory)
            source = root / "input.log"
            source.write_text("unrelated line\n".join(blocks), encoding="utf-8")
            output = root / "output"
            result = subprocess.run(
                [sys.executable, str(SCRIPT), str(source), "-o", str(output)],
                capture_output=True, text=True, check=False, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            actual = {path.name: path.read_text(encoding="utf-8") for path in output.rglob("*.log")}
            expected = {
                f"Pass_{1 if index == 2 else 0:02d}_FuseOp_{name}.log": block
                for index, (name, block) in enumerate(zip(names, blocks))
            }
            self.assertEqual(actual, expected)

    def test_complete_function_name_and_runtime_boundary(self):
        for name in FUNCTIONS:
            for split in (False, True):
                for filtered in (False, True):
                    with self.subTest(name=name, split=split, filtered=filtered):
                        self.check_cli(name, split, filtered)

    def check_cli(self, name, split, filtered):
        # Match the real PassManager/LogPassRuntime producer formats; do not run a compiler.
        start = f"[INFO ] [PassManager] Apply pass <FuseOp> on function: {name}.\n"
        detail = "[INFO ] pass detail retained\n"
        end = f"[INFO ] The Runtime of pass FuseOp for program demo function {name} is 17 us.\n"
        ignored = "[INFO ] unrelated line after the runtime marker\n"
        expected = start + detail + end
        with tempfile.TemporaryDirectory(prefix="pass-log-dotted-") as directory:
            root = Path(directory)
            first = root / "pypto-log-100_001.log"
            first.write_text(start + detail if split else expected + ignored, encoding="utf-8")
            inputs = [first]
            if split:
                second = root / "pypto-log-100_002.log"
                second.write_text(end + ignored, encoding="utf-8")
                inputs.append(second)
            output = root / "output with spaces"
            arguments = [sys.executable, str(SCRIPT), *(str(path) for path in inputs), "-o", str(output)]
            if filtered:
                arguments.extend(["-f", name, "--silentmode"])
            result = subprocess.run(arguments, capture_output=True, text=True, check=False, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            logs = list(output.rglob("*.log"))
            self.assertEqual(len(logs), 1, result.stdout + result.stderr)
            safe_name = name.replace("___main___", "_")
            self.assertEqual(logs[0].name, f"Pass_00_FuseOp_{safe_name}.log")
            self.assertEqual(logs[0].read_text(encoding="utf-8"), expected)


if __name__ == "__main__":
    unittest.main()
