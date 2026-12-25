"""在终端填写 PyPTO Pro 诊断材料，生成可发回当前 Codex 对话的请求。"""

import argparse
import sys
import tempfile
import unicodedata

WINDOWS = sys.platform == "win32"
if WINDOWS:
    import windows_console as curses
else:
    import curses


FULL = "完整诊断"
DEV = "开发者定位问题"
ERROR_FIELDS = ("JIT 用例", "报错信息", "kernel.cpp")
DOC_FIELDS = ("文档", "文档疑点", "处理范围")
SOURCES = ("远程", "本地目录", "无")
SOURCE_TIP = "仅使用所选来源。远程代码优先匹配填写版本，版本未知时仅作参考。"
CANN_TIP = "填写安装或解压根目录，仅使用包内资料，不拉取远程 Pro 或 pto-isa。"
ENVIRONMENT_TIP = "可选，填写 PyPTO Pro、CANN 的版本或 commit，以及复现命令或特殊编译参数。知道多少填多少。"
OPTIONS = {
    "诊断入口": (FULL, DEV),
    "问题类型": ("报错诊断", "文档核对"),
    "问题描述": ("粘贴文本",),
    "JIT 用例": ("粘贴代码", "文件路径"),
    "报错信息": ("粘贴日志", "文件路径"),
    "kernel.cpp": ("文件路径", "粘贴代码", "未生成", "未知"),
    "文档": ("文件路径", "链接", "粘贴文本"),
    "文档疑点": ("粘贴文本",),
    "材料来源": ("环境与版本及源码", "本地 CANN 包"),
    "CANN 包": ("本地目录",),
    "环境与版本": ("粘贴文本",),
    "Pro 源码": SOURCES,
    "pto-isa 源码": SOURCES,
    "处理范围": ("仅诊断", "修正已确认的文档错误"),
}
SINGLE_LINE = ("文件路径", "本地目录", "链接")
HINTS = {
    "问题描述": "简述现象或预期",
    "JIT 用例": "JIT 实现与调用",
    "报错信息": "首个错误和相关堆栈",
    "文档疑点": "需要核对的内容",
    "环境与版本": ENVIRONMENT_TIP,
    "CANN 包": CANN_TIP,
    "Pro 源码": SOURCE_TIP,
    "pto-isa 源码": SOURCE_TIP,
}
ENTER = ("\n", "\r", curses.KEY_ENTER)
ESC = "\x1b"


def takes_text(mode):
    return mode in SINGLE_LINE or mode.startswith("粘贴")


def visible_fields(choices):
    source_fields = (("CANN 包",) if choices["材料来源"] == "本地 CANN 包"
                     else ("环境与版本", "Pro 源码", "pto-isa 源码"))
    if choices["诊断入口"] == DEV:
        return ("诊断入口", "报错信息", "JIT 用例", "kernel.cpp", "材料来源", *source_fields)
    hidden = set(ERROR_FIELDS if choices["问题类型"] == "文档核对" else DOC_FIELDS)
    hidden.update(set(("CANN 包", "环境与版本", "Pro 源码", "pto-isa 源码")) - set(source_fields))
    return [label for label in OPTIONS if label not in hidden]


def required_fields(choices):
    if choices["诊断入口"] == FULL and choices["问题类型"] == "文档核对":
        required = {"文档": "必填", "文档疑点": "必填"}
    else:
        required = {"JIT 用例": "必填", "报错信息": "必填"}
    required["诊断入口"] = "必填"
    if choices["诊断入口"] == FULL:
        required["问题类型"] = "必填"
    return required


def request(choices, drafts):
    developer = choices["诊断入口"] == DEV
    lines = [f"PyPTO Pro · {choices['诊断入口']}"]
    fields = [label for label in visible_fields(choices) if label != "诊断入口"]
    if developer:
        lines.append("只读分析，仅给报错原因和定位依据，另存 Markdown 报告。")
    for label in fields:
        mode = choices.get(label)
        if not mode:
            continue
        value = drafts.get((label, mode), "")
        if not takes_text(mode):
            lines.append(f"{label}：{mode}")
        elif value.strip():
            if mode.startswith("粘贴"):
                fence = "```"
                while fence in value:
                    fence += "`"
                lines.extend([f"{label}（{mode}）", fence, value, fence])
            else:
                lines.append(f"{label}（{mode}）：{value.strip()}")
    if not developer and choices["问题类型"] == "报错诊断":
        lines.append("处理范围：仅诊断")
    lines.append("填写完成。未列出的材料均未提供，请按现有证据开始分析。")
    return "\n".join(lines) + "\n"


def cells(char):
    if unicodedata.combining(char):
        return 0
    return 2 if unicodedata.east_asian_width(char) in "WF" else 1


def fit(text, width, *, tail=False):
    """Clip by terminal columns without cutting a Chinese character."""
    chars = []
    for char in reversed(text) if tail else text:
        if not char.isprintable():
            char = " "
        width -= cells(char)
        if width < 0:
            break
        chars.append(char)
    return "".join(reversed(chars) if tail else chars)


def wrapped(text, width):
    for line in text.split("\n"):
        start = used = 0
        for index, char in enumerate(line):
            size = cells(char)
            if used + size > width:
                yield line[start:index]
                start, used = index, 0
            used += size
        yield line[start:]


def read_escape(screen):
    """Handle paste and alternate xterm sequences not decoded by curses."""
    keys = {
        "[1~": curses.KEY_HOME, "[H": curses.KEY_HOME, "OH": curses.KEY_HOME,
        "[4~": curses.KEY_END, "[F": curses.KEY_END, "OF": curses.KEY_END,
        "[A": curses.KEY_UP, "[B": curses.KEY_DOWN,
        "[C": curses.KEY_RIGHT, "[D": curses.KEY_LEFT,
    }
    sequence = ""
    screen.timeout(40)
    try:
        while True:
            try:
                key = screen.get_wch()
            except curses.error:
                return ESC, None
            if isinstance(key, int):
                curses.ungetch(key)
                return ESC, None
            if not sequence and key not in ("[", "O"):
                curses.unget_wch(key)
                return ESC, None
            sequence += key
            if len(sequence) > 1 and "@" <= key <= "~":
                break
    finally:
        screen.timeout(-1)
    if sequence != "[200~":
        return keys.get(sequence), None

    chars = []
    screen.keypad(False)
    try:
        while True:
            key = screen.get_wch()
            if isinstance(key, str):
                chars.append(key)
                if key == "~" and "".join(chars[-6:]) == ESC + "[201~":
                    return None, "".join(chars[:-6]).replace("\r\n", "\n").replace("\r", "\n")
    finally:
        screen.keypad(True)


class Form:
    def __init__(self, screen, developer, docs):
        self.screen = screen
        self.choices = {label: modes[0] for label, modes in OPTIONS.items()}
        if developer:
            self.choices["诊断入口"] = DEV
        if docs:
            self.choices["问题类型"] = "文档核对"
        self.drafts = {}
        self.focus = visible_fields(self.choices)[0]
        self.editing = False
        self.cursor = 0
        self.preview = None
        self.offset = 0
        self.page_size = 1
        self.quitting = False
        self.hits = []
        self.message = ""
        self.accent = curses.A_BOLD
        self.muted = curses.A_DIM
        self.rule = curses.A_DIM
        if not WINDOWS and curses.has_colors() and curses.COLORS >= 256:
            curses.use_default_colors()
            # Muted teal and gray on the terminal's own background.
            curses.init_pair(1, 66, -1)
            curses.init_pair(2, 244, -1)
            curses.init_pair(3, 102, -1)
            self.accent = curses.color_pair(1) | curses.A_BOLD
            self.muted = curses.color_pair(2)
            self.rule = curses.color_pair(3) | curses.A_DIM

    @property
    def mode(self):
        return self.choices[self.focus]

    @property
    def value(self):
        return self.drafts.get((self.focus, self.mode), "")

    def options(self, label):
        return OPTIONS[label]

    def select(self, label, mode=None):
        self.focus = label
        if mode:
            self.choices[label] = mode
        self.cursor = len(self.value)
        self.editing = False
        self.preview = None
        self.quitting = False

    def put(self, y, x, text, style=0, action=None):
        if x >= self.width - 1:
            return x
        text = fit(text, self.width - x - 1)
        self.screen.addstr(y, x, text, style)
        end = x + sum(map(cells, text)) if WINDOWS else self.screen.getyx()[1]
        if action:
            self.hits.append((y, x, end, action))
        return end

    def row(self, y, label, requirement):
        active = label == self.focus
        mode = self.choices[label]
        if active:
            self.put(y, 1, "›", self.accent)
        # Keep both diagnosis entries visible even in a narrow SSH pane.
        x = 22
        if label == "诊断入口" and self.width < 56:
            x = 18 if self.width >= 46 else 8
        if x >= 18:
            self.put(y, 3, label, self.accent if active else 0)
        if requirement:
            self.put(y, x - 2 - 2 * len(requirement), requirement, self.accent if active else 0)
        elif active and x == 22:
            self.put(y, 16, "可选", self.muted)
        self.hits.append((y, 0, x, (label, None)))
        modes = self.options(label)
        if len(modes) > 1:
            default = modes[0]
            names = {option: option + "(默认)" if option == default else option for option in modes}
            needed = sum(sum(map(cells, name)) + 3 for name in names.values())
            if x + needed > self.width:
                if label == "诊断入口":
                    names[default] = default
                else:
                    modes = (mode,)
            for option in modes:
                selected = option == mode
                caption = names[option]
                name = f"[{caption}]" if selected else f" {caption} "
                style = self.accent if active and selected else 0
                x = self.put(y, x, name, style, (label, option)) + 1
            x = max(x, min(60, self.width - 20))
        if takes_text(mode):
            value = self.drafts.get((label, mode), "")
            if value:
                summary = value.partition("\n")[0]
                if "\n" in value:
                    summary = f"{value.count(chr(10)) + 1} 行 · {summary}"
            else:
                summary = HINTS.get(label, "")
                if label == "报错信息" and self.width - x < 19:
                    summary = "首错与堆栈"
            self.put(y, x, summary, 0 if value else self.muted)
            self.hits.append((y, x, self.width, (label, "edit")))

    def detail(self, top):
        title = self.focus
        content_top = top + 1
        capacity = self.page_size
        if self.preview is None:
            hint = HINTS.get(self.focus, "")
            if self.focus == "材料来源":
                hint = CANN_TIP if self.mode == "本地 CANN 包" else ENVIRONMENT_TIP + SOURCE_TIP
            tip_lines = list(wrapped(hint, self.width - 6)) if hint else []
            for line_text in tip_lines[:max(0, capacity - 1)]:
                self.put(content_top, 3, line_text, self.muted)
                content_top += 1
                capacity -= 1
        if self.preview is not None:
            self.offset = max(0, min(self.offset, len(self.preview) - self.page_size))
            title = f"提交预览   {self.offset + 1} / {len(self.preview)}"
            lines = self.preview[self.offset:self.offset + self.page_size]
        elif takes_text(self.mode):
            title += f"  ·  {self.mode}"
            lines = self.value.split("\n")
            line = self.value.count("\n", 0, self.cursor)
            column = self.cursor - self.value.rfind("\n", 0, self.cursor) - 1
            start = max(0, line - capacity + 1)
            lines = lines[start:start + capacity]
            if self.editing:
                left = fit(lines[line - start][:column], self.width - 7, tail=True)
                lines[line - start] = left + lines[line - start][column:]
                self.caret = (content_top + line - start, 3 + sum(map(cells, left)))
        else:
            lines = ["← → 切换选项，Tab 前往下一项"]
        x = self.put(top, 3, title, self.accent)
        self.put(top, x + 2, "─" * self.width, self.rule)
        style = self.muted if self.preview is None and not takes_text(self.mode) else 0
        for i, line_text in enumerate(lines):
            self.put(content_top + i, 3, line_text, style)
        if self.preview is None and takes_text(self.mode) and not self.value and not self.editing:
            hint = "直接输入或粘贴，Tab 切换到下一项"
            if self.focus == "CANN 包":
                hint = "输入安装或解压根目录"
            elif self.focus in ("Pro 源码", "pto-isa 源码"):
                hint = "输入本地源码根目录"
            self.put(content_top, 3, hint, self.muted)

    def draw(self):
        height, self.width = self.screen.getmaxyx()
        self.screen.erase()
        self.hits.clear()
        self.caret = None
        if height < 8 or self.width < 36:
            self.put(0, 0, "请放大终端至 36 × 8 以上")
            self.screen.refresh()
            return
        self.put(0, 2, "PyPTO Pro", curses.A_BOLD)
        if self.width >= 56:
            self.put(0, 14, "诊断表单", self.muted)
        legend = "未标注项可选"
        self.put(0, self.width - 2 * len(legend) - 2, legend, self.muted)
        fields = visible_fields(self.choices)
        required = required_fields(self.choices)
        footer_rows = 2 if self.width < 76 and height >= 19 else 1
        roomy = height >= len(fields) + 10
        top = 2 if roomy else 1
        count = min(len(fields), height - top - footer_rows - 2)
        first = min(max(0, fields.index(self.focus) - count // 2), len(fields) - count)
        material = "文档" if self.choices["问题类型"] == "文档核对" else "JIT 用例"
        breaks = ("材料来源", material, "处理范围")
        gaps = breaks[:max(0, height - len(fields) - 9)] if len(fields) > 7 else ()
        tip_rows = list(wrapped(SOURCE_TIP, self.width - 5))
        space = height - top - count - len(gaps) - int(roomy) - footer_rows - 2
        for label in fields[first:first + count]:
            if label in gaps:
                top += 1
            self.row(top, label, required.get(label))
            top += 1
            if label == "pto-isa 源码" and space >= len(tip_rows):
                start = min(22, self.width - 2 - sum(map(cells, SOURCE_TIP)))
                for line in tip_rows:
                    self.put(top, max(3, start), line, self.muted)
                    top += 1
        if roomy:
            top += 1
        self.page_size = height - top - footer_rows - 1
        self.detail(top)
        if self.quitting:
            hint = "再按 Esc 丢弃草稿并退出，其他键返回"
        elif self.preview is not None:
            hint = "↑↓ 滚动  PgUp/PgDn 翻页  Enter 生成请求  Esc 返回"
        elif self.editing:
            hint = "Tab 下一项  Esc 完成  Ctrl+U 清空"
            if self.mode.startswith("粘贴"):
                hint += "   Enter 换行"
        else:
            hint = "↑↓ 字段  ←→ 选项  Enter 编辑  Tab 下一项  Esc 退出"
        if self.quitting or self.message:
            self.put(height - 1, 2, self.message or hint, self.accent)
        else:
            if footer_rows == 1 and self.width < 76:
                hint = "Esc 返回" if self.preview is not None or self.editing else "Esc 退出"
            self.put(height - footer_rows, 2, hint)
            preview = "F2 返回" if self.preview is not None else "F2 预览"
            self.put(height - 1, self.width - 24, preview, self.accent, "preview")
            self.put(height - 1, self.width - 14, "F4 生成请求", self.accent, "save")
        if not WINDOWS:
            curses.curs_set(1 if self.caret else 0)
        if self.caret:
            self.screen.move(*self.caret)
        self.screen.refresh()

    def insert(self, text):
        if not takes_text(self.mode):
            return
        if self.mode in SINGLE_LINE:
            text = " ".join(text.splitlines())
        self.editing = True
        pos = self.cursor
        self.drafts[self.focus, self.mode] = self.value[:pos] + text + self.value[pos:]
        self.cursor += len(text)

    def edit(self, key):
        text = self.value
        pos = self.cursor
        start = text.rfind("\n", 0, pos) + 1
        end = text.find("\n", pos)
        if end == -1:
            end = len(text)
        if key in ENTER:
            if self.mode in SINGLE_LINE:
                self.move(1)
            else:
                self.insert("\n")
        elif key in (curses.KEY_BACKSPACE, "\x7f", "\b") and pos:
            self.drafts[self.focus, self.mode] = text[:pos - 1] + text[pos:]
            self.cursor -= 1
        elif key == curses.KEY_DC:
            self.drafts[self.focus, self.mode] = text[:pos] + text[pos + 1:]
        elif key == "\x15":
            self.drafts[self.focus, self.mode] = ""
            self.cursor = 0
        elif key == curses.KEY_LEFT:
            self.cursor = max(0, pos - 1)
        elif key == curses.KEY_RIGHT:
            self.cursor = min(len(text), pos + 1)
        elif key in (curses.KEY_HOME, "\x01"):
            self.cursor = start
        elif key in (curses.KEY_END, "\x05"):
            self.cursor = end
        elif key == curses.KEY_UP and start:
            previous = text.rfind("\n", 0, start - 1) + 1
            self.cursor = min(start - 1, previous + pos - start)
        elif key == curses.KEY_DOWN and end < len(text):
            following = text.find("\n", end + 1)
            self.cursor = min(len(text) if following < 0 else following, end + 1 + pos - start)

    def move(self, step):
        fields = visible_fields(self.choices)
        self.select(fields[(fields.index(self.focus) + step) % len(fields)])

    def click(self, x, y):
        for row, left, right, action in self.hits:
            if y == row and left <= x < right:
                if action in ("save", "preview"):
                    return action
                label, mode = action
                if mode == "edit":
                    self.select(label)
                    self.editing = True
                else:
                    self.select(label, mode)
                break

    def handle(self, key):
        if self.quitting:
            self.quitting = False
            if key == ESC:
                return "quit"
        elif WINDOWS and isinstance(key, tuple):
            return self.click(*key)
        elif not WINDOWS and key == curses.KEY_MOUSE:
            _, x, y, _, _ = curses.getmouse()
            return self.click(x, y)
        elif key in (curses.KEY_F4, "\x07"):
            return "save"
        elif key in (curses.KEY_F2, "\x10"):
            return "preview"
        elif self.preview is not None:
            if key in ENTER:
                return "save"
            if key == ESC:
                self.preview = None
            elif key == curses.KEY_RESIZE:
                width = self.screen.getmaxyx()[1]
                self.preview = list(wrapped(request(self.choices, self.drafts), max(2, width - 4)))
            else:
                steps = {curses.KEY_UP: -1, curses.KEY_DOWN: 1,
                         curses.KEY_PPAGE: -self.page_size, curses.KEY_NPAGE: self.page_size}
                self.offset += steps.get(key, 0)
        elif key == ESC:
            if self.editing:
                self.editing = False
            else:
                self.quitting = True
        elif key in ("\t", curses.KEY_BTAB):
            self.move(1 if key == "\t" else -1)
        elif isinstance(key, str) and key.isprintable():
            self.insert(key)
        elif self.editing:
            self.edit(key)
        elif key in (curses.KEY_UP, curses.KEY_DOWN):
            self.move(1 if key == curses.KEY_DOWN else -1)
        elif key == curses.KEY_HOME:
            self.select(visible_fields(self.choices)[0])
        elif key == curses.KEY_END:
            return "preview"
        elif key in ENTER and takes_text(self.mode):
            self.editing = True
        elif key in (curses.KEY_LEFT, curses.KEY_RIGHT) or key in ENTER:
            modes = self.options(self.focus)
            step = -1 if key == curses.KEY_LEFT else 1
            self.select(self.focus, modes[(modes.index(self.mode) + step) % len(modes)])

    def run(self):
        while True:
            self.draw()
            self.message = ""
            if WINDOWS:
                key, pasted = self.screen.read_event()
            else:
                key, pasted = self.screen.get_wch(), None
                if key == ESC:
                    key, pasted = read_escape(self.screen)
            if pasted is not None:
                if self.preview is None and not self.quitting:
                    self.insert(pasted)
                continue
            action = self.handle(key)
            if action == "quit":
                return
            if action == "preview" and self.preview is not None:
                self.preview = None
                continue
            if action in ("preview", "save"):
                content = request(self.choices, self.drafts)
                if action == "save":
                    with tempfile.NamedTemporaryFile("w", encoding="utf-8", prefix="pypto-request-",
                                                     suffix=".md", delete=False) as output:
                        output.write(content)
                    path = output.name
                    if " " in path:
                        path = f'"{path}"'
                    return f"$pypto-pro-error-diagnosis {self.choices['诊断入口']} 读取 {path} 填写完成"
                self.preview = list(wrapped(content, max(2, self.width - 4)))
                self.offset = 0


def run(screen, developer, docs):
    curses.set_escdelay(40)
    curses.mousemask(curses.BUTTON1_PRESSED)
    curses.mouseinterval(0)
    sys.stdout.write(ESC + "[?2004h")
    sys.stdout.flush()
    try:
        return Form(screen, developer, docs).run()
    finally:
        sys.stdout.write(ESC + "[?2004l")
        sys.stdout.flush()


if __name__ == "__main__":
    if WINDOWS:
        for stream in (sys.stdout, sys.stderr):
            if not stream.isatty():
                stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--developer", action="store_true", help="直接进入开发者定位问题")
    mode.add_argument("--docs", action="store_true", help="直接进入文档核对")
    args = parser.parse_args()
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        sys.exit("请在交互式终端运行。")
    try:
        if WINDOWS:
            with curses.console() as screen:
                prompt = Form(screen, args.developer, args.docs).run()
        else:
            prompt = curses.wrapper(run, args.developer, args.docs)
        if prompt:
            print("请将下一行完整复制到当前 Codex 对话并发送。诊断完成前请保留请求文件。")
            print(prompt)
    except KeyboardInterrupt:
        sys.exit(130)
