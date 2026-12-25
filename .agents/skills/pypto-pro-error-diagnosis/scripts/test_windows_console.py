"""Test Windows diagnosis input without requiring a live console."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import terminal_form as form
import windows_console as win


def text_events(text):
    raw = text.encode("utf-16-le")
    return [win.InputRecord(win.KEY_EVENT, 1, 1, win.VK_PACKET, 0, int.from_bytes(raw[i:i + 2], "little"))
            for i in range(0, len(raw), 2)]


class WindowsFormTest(unittest.TestCase):
    def test_navigation(self):
        records = [
            win.InputRecord(win.KEY_EVENT, 0, 1, win.KEY_UP),  # Key release
            win.InputRecord(win.KEY_EVENT, 1, 2, win.KEY_DOWN),
            win.InputRecord(win.KEY_EVENT, 1, 1, win.VK_TAB, 0, 9, win.SHIFT_PRESSED),
            win.InputRecord(win.KEY_EVENT, 1, 1, win.KEY_F2),
            win.InputRecord(win.WINDOW_BUFFER_SIZE_EVENT),
        ]
        self.assertEqual([key for key, _ in win.decode([records])],
                         [win.KEY_DOWN, win.KEY_DOWN, win.KEY_BTAB, win.KEY_F2, win.KEY_RESIZE])

    def test_mouse_down_only(self):
        record = win.InputRecord(win.MOUSE_EVENT)
        mouse = win.MouseEvent.from_buffer(record, win.InputRecord.down.offset)
        mouse.x, mouse.y, mouse.buttons = 23, 4, 1
        self.assertEqual(list(win.decode([[record]])), [((23, 4), None)])
        mouse.flags = 1  # Mouse motion
        self.assertEqual(list(win.decode([[record]])), [])

    def test_paste_across_reads(self):
        records = text_events("报错\r\n\t内容\U0001f4dd")
        actions = list(win.decode([[record] for record in records]))
        self.assertEqual("".join(text for _, text in actions), "报错\n\t内容\U0001f4dd")

    @patch.object(form, "WINDOWS", True)
    @patch.object(form, "curses", win)
    def test_windows_request(self):
        case = r"C:\项目 文件\case.py"
        records = [win.InputRecord(win.KEY_EVENT, 1, 3, win.KEY_DOWN),
                   win.InputRecord(win.KEY_EVENT, 1, 1, win.KEY_RIGHT),
                   *text_events(case), win.InputRecord(win.KEY_EVENT, 1, 1, win.VK_TAB, 0, 9),
                   *text_events("首错\r\n\tstack"), win.InputRecord(win.KEY_EVENT, 1, 1, win.KEY_F2),
                   win.InputRecord(win.KEY_EVENT, 1, 1, win.KEY_F4)]
        with tempfile.TemporaryDirectory(prefix="临时 目录 ") as temp, patch.object(tempfile, "tempdir", temp), \
                patch.object(win.Screen, "batches", return_value=[records]), \
                patch.object(win.Screen, "getmaxyx", return_value=(24, 90)), patch.object(win.Screen, "refresh"):
            ui = form.Form(win.Screen(None, None), False, False)
            self.assertEqual(ui.focus, "诊断入口")
            prompt = ui.run()
            path, = Path(temp).glob("pypto-request-*.md")
            self.assertIn(f'读取 "{path}" 填写完成', prompt)
            text = path.read_text(encoding="utf-8")
            self.assertIn(case, text)
            self.assertIn("首错\n\tstack", text)


if __name__ == "__main__":
    unittest.main()
