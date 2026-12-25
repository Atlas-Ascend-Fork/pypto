"""Exercise the diagnosis report command with file and chat submissions."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

COMMAND = [sys.executable, str(Path(__file__).resolve().with_name("save_report.py"))]
REPORT = "## 第一章 问题根因\n\n参数为 0。\n\n## 第二章 定位依据\n\n`sample(0)`\n".encode("utf-8")


class SaveReportTest(unittest.TestCase):
    def test_request_and_repeated_diagnosis(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "诊断 材料"
            directory.mkdir()
            request = directory / "请求.md"
            request.write_text("原始材料", encoding="utf-8")
            paths = set()
            for _ in range(2):
                output = subprocess.check_output(
                    [*COMMAND, str(request)], cwd=root, input=REPORT, env=dict(os.environ, PYTHONIOENCODING="ascii"))
                report = Path(output.decode("utf-8").strip())
                self.assertEqual(report.parent, Path(root).resolve() / "diagnosis_reports")
                self.assertEqual(report.suffix, ".md")
                self.assertEqual(report.read_bytes(), REPORT)
                paths.add(report)
            self.assertEqual(len(paths), 2)
            self.assertEqual(list(directory.iterdir()), [request])
            self.assertEqual(request.read_text(encoding="utf-8"), "原始材料")

    def test_report_directory_blocked_by_file(self):
        with tempfile.TemporaryDirectory() as root:
            existing = Path(root) / "diagnosis_reports"
            existing.write_bytes(b"existing")
            result = subprocess.run(COMMAND, cwd=root, input=REPORT, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
            self.assertEqual(existing.read_bytes(), b"existing")

    def test_chat_and_empty_input(self):
        with tempfile.TemporaryDirectory() as root:
            result = subprocess.run(COMMAND, cwd=root, input=b"  ", capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
            self.assertFalse(list(Path(root).iterdir()))
            output = subprocess.check_output(COMMAND, cwd=root, input=REPORT)
            report = Path(output.decode("utf-8").strip())
            self.assertEqual(report.parent, Path(root).resolve() / "diagnosis_reports")
            self.assertEqual(report.read_bytes(), REPORT)


if __name__ == "__main__":
    unittest.main()
