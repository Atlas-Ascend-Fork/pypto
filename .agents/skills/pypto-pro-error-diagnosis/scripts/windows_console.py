"""Win32 console input and VT output for the terminal diagnosis form."""

import codecs
from contextlib import contextmanager
import ctypes
import os
import sys

# Use the same key names as the curses form, with Windows virtual-key values.
KEY_BACKSPACE, KEY_ENTER, KEY_BTAB = 0x08, 0x0D, 0x09
KEY_PPAGE, KEY_NPAGE, KEY_END, KEY_HOME = 0x21, 0x22, 0x23, 0x24
KEY_LEFT, KEY_UP, KEY_RIGHT, KEY_DOWN = 0x25, 0x26, 0x27, 0x28
KEY_DC, KEY_F2, KEY_F4 = 0x2E, 0x71, 0x73
KEY_RESIZE = -1
SPECIAL = {KEY_BACKSPACE, KEY_ENTER, KEY_PPAGE, KEY_NPAGE, KEY_END, KEY_HOME,
           KEY_LEFT, KEY_UP, KEY_RIGHT, KEY_DOWN, KEY_DC, KEY_F2, KEY_F4}
A_BOLD, A_DIM = 1, 2
KEY_EVENT, MOUSE_EVENT, WINDOW_BUFFER_SIZE_EVENT = 1, 2, 4
VK_TAB, VK_PACKET, SHIFT_PRESSED = 0x09, 0xE7, 0x10


class InputRecord(ctypes.Structure):
    # INPUT_RECORD with the key event member of its 16-byte union.
    _fields_ = [("kind", ctypes.c_uint16), ("down", ctypes.c_uint32), ("repeat", ctypes.c_uint16),
                ("key", ctypes.c_uint16), ("scan", ctypes.c_uint16), ("char", ctypes.c_uint16),
                ("modifiers", ctypes.c_uint32)]


class MouseEvent(ctypes.Structure):
    _fields_ = [("x", ctypes.c_int16), ("y", ctypes.c_int16), ("buttons", ctypes.c_uint32),
                ("modifiers", ctypes.c_uint32), ("flags", ctypes.c_uint32)]


def decode(batches):
    """Separate key actions from text, even when CRLF or a surrogate pair spans reads."""
    decoder = codecs.getincrementaldecoder("utf-16-le")("replace")
    previous_cr = False
    for records in batches:
        text = []
        for event in records:
            repeat = 1
            if event.kind == WINDOW_BUFFER_SIZE_EVENT:
                key = KEY_RESIZE
            elif event.kind == MOUSE_EVENT:
                mouse = MouseEvent.from_buffer(event, InputRecord.down.offset)
                if mouse.flags or not mouse.buttons & 1:
                    continue
                key = (mouse.x, mouse.y)
            elif event.kind != KEY_EVENT or not event.down:
                continue
            elif event.key in SPECIAL:
                key = event.key
                repeat = event.repeat
            elif event.key == VK_TAB and event.modifiers & SHIFT_PRESSED:
                key = KEY_BTAB
            elif event.char:
                key = decoder.decode(event.char.to_bytes(2, "little"))
                if not key:
                    continue
                if key == "\x03":
                    raise KeyboardInterrupt
                if key.isprintable() or (event.key in (0, VK_PACKET) and key in "\r\n\t"):
                    if key != "\n" or not previous_cr:
                        text.append(("\n" if key == "\r" else key) * event.repeat)
                    previous_cr = key == "\r"
                    continue
            else:
                continue
            previous_cr = False
            if text:
                yield None, "".join(text)
                text.clear()
            for _ in range(repeat):
                yield key, None
        if text:
            yield None, "".join(text)


class Screen:
    def __init__(self, kernel, stdin):
        self.kernel = kernel
        self.stdin = stdin
        self.events = decode(self.batches())

    def batches(self):
        records = (InputRecord * 256)()
        count = ctypes.c_uint32()
        while True:
            if not self.kernel.ReadConsoleInputW(self.stdin, records, len(records), ctypes.byref(count)):
                raise ctypes.WinError()
            yield records[:count.value]

    def read_event(self):
        return next(self.events)

    def getmaxyx(self):
        size = os.get_terminal_size()
        return size.lines, size.columns

    def erase(self):
        self.frame = ["\x1b[?25l\x1b[2J"]

    def addstr(self, y, x, text, style):
        self.frame.append(f"\x1b[{y + 1};{x + 1}H\x1b[0;{style}m{text}")

    def move(self, y, x):
        self.frame.append(f"\x1b[{y + 1};{x + 1}H\x1b[?25h")

    def refresh(self):
        sys.stdout.write("".join(self.frame) + "\x1b[0m")
        sys.stdout.flush()


@contextmanager
def console():
    import msvcrt

    kernel = ctypes.windll.kernel32
    stdin = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
    stdout = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdout.fileno()))
    old_in, old_out = ctypes.c_uint32(), ctypes.c_uint32()
    if not (kernel.GetConsoleMode(stdin, ctypes.byref(old_in))
            and kernel.GetConsoleMode(stdout, ctypes.byref(old_out))):
        sys.exit("请在 Windows Terminal、PowerShell 或 CMD 交互终端中运行。")
    # ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING
    if not kernel.SetConsoleMode(stdout, old_out.value | 0x05):
        sys.exit("当前控制台不支持 VT 输出，请使用 Windows Terminal。")
    try:
        # Read key, mouse and resize records without line editing, echo or Quick Edit.
        processed, line, echo, quick_edit, vt_input = 0x01, 0x02, 0x04, 0x40, 0x200
        window_input, mouse_input, extended_flags = 0x08, 0x10, 0x80
        mode = old_in.value & ~(processed | line | echo | quick_edit | vt_input)
        if not kernel.SetConsoleMode(stdin, mode | window_input | mouse_input | extended_flags):
            raise ctypes.WinError()
        sys.stdout.write("\x1b[?1049h")
        yield Screen(kernel, stdin)
    finally:
        try:
            sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
        finally:
            kernel.SetConsoleMode(stdin, old_in)
            kernel.SetConsoleMode(stdout, old_out)
