# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Supplement failed C++ compilation diagnostics with DSL source locations."""

from __future__ import annotations

import json
import re

from .._errors import source_lines_of

# bisheng text locations: file.cpp:line:column, file.cpp(line,column), file.cpp +line:column.
_DIAGNOSTIC = re.compile(
    r"^(.+?)(?::|\(| \+)([1-9]\d*)(?:[:,]\d+)?\)?:"
    r"(?:(?:\{\d+:\d+-\d+:\d+\})+:)?[ \t]+((?:fatal )?error|warning|remark|note):",
    re.MULTILINE,
)
_ANSI_COLOR = re.compile(r"\x1b\[[\d;]*m")
_DSL_LINE = re.compile(r'// line ([1-9]\d*) (".*")')


def _find_dsl_location(cpp_file: str, cpp_line: int) -> tuple[str, int] | None:
    """Find the nearest source comment above the 1-based C++ error line."""
    cpp_lines = source_lines_of(cpp_file)
    if cpp_lines is None or cpp_line > len(cpp_lines):
        return None

    for line in reversed(cpp_lines[:cpp_line - 1]):
        comment = line.strip()
        if comment == "// line 0":
            return "<unknown>", 0
        match = _DSL_LINE.fullmatch(comment)
        if match:
            dsl_line, dsl_file = match.groups()
            return json.loads(dsl_file), int(dsl_line)
    return None


def append_dsl_source_notes(stderr: str) -> str:
    """Map C++ locations in error diagnostics, including their instantiation notes."""
    notes = []
    in_error = False
    for cpp_file, cpp_line, level in _DIAGNOSTIC.findall(_ANSI_COLOR.sub("", stderr)):
        # bisheng notes belong to the preceding primary diagnostic.
        if level != "note":
            in_error = level in ("error", "fatal error")
        if not in_error or not cpp_file.endswith(".cpp"):
            continue
        location = _find_dsl_location(cpp_file, int(cpp_line))
        if location is None:
            continue

        dsl_file, dsl_line = location
        note = f"note: DSL source: {dsl_file}:{dsl_line} (C++: {cpp_file}:{cpp_line})"
        if dsl_line > 0:
            dsl_lines = source_lines_of(dsl_file)
            if dsl_lines is not None and dsl_line <= len(dsl_lines):
                note += f"\n    {dsl_lines[dsl_line - 1].strip()}"
        notes.append(note)

    if not notes:
        return stderr
    return stderr + "\n" + "\n".join(notes)
