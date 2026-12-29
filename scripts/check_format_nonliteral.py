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
"""Reject printf-style calls whose format string is not a string literal.

CI compiles with -Werror, so -Wformat-nonliteral turns such a call into a build failure. This hook
finds the same calls on the staged lines of the files pre-commit passes to it, so they are reported
before the code reaches the CI and without a compiler.
"""

import argparse
from pathlib import Path
import re
import subprocess
import sys
from typing import List, Tuple

SOURCE_PATTERN = re.compile(r'\.(c|h|cpp|hpp|cc|hh|cxx|hxx)$')
# Functions of the printf family: the format string is the n-th argument (counting from 1).
FORMAT_FUNCTIONS = {
    "printf": 1, "fprintf": 2, "sprintf": 2, "snprintf": 3, "vprintf": 1, "vfprintf": 2,
    "vsprintf": 2, "vsnprintf": 3, "syslog": 2, "scanf": 1, "fscanf": 2, "sscanf": 2,
}
CALL_PATTERN = re.compile(r'\b(' + "|".join(FORMAT_FUNCTIONS) + r')\s*\(')
# A literal starts with a quote, optionally preceded by an encoding prefix such as u8, or with
# the raw string prefix R; everything else (a variable, a parameter, a function call) is not.
LITERAL_START = re.compile(r'^\s*(u8|u|U|L)?R?"')
# A string or char literal. A raw string is not recognised here, it is handled by LITERAL_START.
STRING_PATTERN = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')


def strip_strings(text: str) -> str:
    """Replace the string and char literals of a line by spaces, so that a call written inside a
    string, e.g. in code text that the line emits, is not taken for a call of this line."""
    return STRING_PATTERN.sub(lambda m: " " * len(m.group(0)), text)


def split_args(text: str):
    """Split the arguments of a call at the top level commas, ignoring commas in strings and brackets."""
    args = []
    depth = 0
    current = []
    pos = 0
    while pos < len(text):
        if text[pos] in "\"'":
            match = STRING_PATTERN.match(text, pos)
            if match:
                current.append(match.group(0))
                pos = match.end()
                continue
        char = text[pos]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            if depth == 0:
                break
            depth -= 1
        elif char == "," and depth == 0:
            args.append("".join(current))
            current = []
            pos += 1
            continue
        current.append(char)
        pos += 1
    args.append("".join(current))
    return args


def strip_comments(lines: List[str]) -> List[str]:
    """Replace the comments of the lines by spaces.

    Block comments may span several lines and a call written in a comment is never compiled, so
    the comment state is tracked from the first line on. String literals are kept as they are: a
    comment marker inside a string does not open a comment.
    """
    result = []
    in_block = False
    for line in lines:
        out = []
        pos = 0
        while pos < len(line):
            if in_block:
                end = line.find("*/", pos)
                if end == -1:
                    break
                out.append(" " * (end + 2 - pos))
                pos = end + 2
                in_block = False
                continue
            char = line[pos]
            if char in "\"'":
                match = STRING_PATTERN.match(line, pos)
                if match:
                    out.append(match.group(0))
                    pos = match.end()
                    continue
            if line.startswith("//", pos):
                break
            if line.startswith("/*", pos):
                in_block = True
                out.append("  ")
                pos += 2
                continue
            out.append(char)
            pos += 1
        if in_block or pos < len(line) or not out:
            out.append(" " * (len(line) - pos))
        result.append("".join(out))
    return result


def is_exempt(previous_lines: List[str]) -> bool:
    """A function that hands the format string on to printf is allowed to take it as a parameter:
    it declares that with the format attribute, and the compiler then checks the callers instead.
    The attribute stands on the declaration of the enclosing function, so the lines above the
    call up to the opening brace of the function are looked through.
    A pragma that silences -Wformat-nonliteral is looked for on the lines just above the call.

    previous_lines holds the lines above the call with their comments already removed.
    """
    above = []
    for idx in range(len(previous_lines) - 1, -1, -1):
        ln = previous_lines[idx]
        above.append(ln)
        # Stop at the opening brace of the enclosing function. It may stand alone on its line, in
        # which case the line above it, holding the declaration, is taken in as well.
        if ln.strip() == "{":
            if idx > 0:
                above.append(previous_lines[idx - 1])
            break
        if "{" in ln and "}" not in ln:
            break
    if any("format(" in ln for ln in above):
        return True
    return any("diagnostic" in ln and "Wformat-nonliteral" in ln for ln in previous_lines[-3:])


def run_git(repo: Path, *args: str) -> str:
    """Run a git command in the repository and return its output.

    A failed command must not look like an empty result: the hook would then report that nothing
    is wrong without having checked anything. It fails instead.
    """
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8",
        errors="replace", check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed with exit code {result.returncode}: "
                           f"{result.stderr.strip()}")
    return result.stdout


def staged_added_lines(repo: Path, files: List[str]):
    """Yield (file, line number, content) for every line added by the staged changes of `files`.

    Only files that differ from HEAD are passed to git diff, so that a file that is unchanged or
    not tracked does not make git fail.
    """
    changed = run_git(repo, "diff", "--cached", "--name-only", "--diff-filter=ACMR").splitlines()
    targets = [file for file in files if file in changed and SOURCE_PATTERN.search(file)]
    if not targets:
        return
    diff = run_git(repo, "diff", "--cached", "--unified=0", "--no-color", "--", *targets)
    current = None
    number = 0
    in_hunk = False
    for line in diff.splitlines():
        # The headers of a diff end with a tab or a space after the file name, so a line of a hunk
        # whose content starts with the same characters is not taken for a header: the headers are
        # only looked for before the first hunk and right after a hunk ends.
        if line.startswith("@@"):
            number = int(line.split("+")[1].split(" ")[0].split(",")[0])
            in_hunk = True
            continue
        if not in_hunk:
            if line.startswith("+++ "):
                current = line[4:]
                current = current[2:] if current.startswith("b/") else None
            continue
        if line.startswith("+"):
            yield current, number, line[1:]
            number += 1
        elif line.startswith("-") or line.startswith("\\"):
            continue
        else:
            number += 1


def check_file(repo: Path, file: str, added: List[Tuple[int, str]]):
    """Yield (line number, function, format argument) for every call of the added lines of the file
    whose format string is not a literal.

    The whole file is read with its comments removed, so the exemption of the enclosing function is
    judged on code only, and a call inside a comment is not seen as a call.
    """
    lines = run_git(repo, "show", f":{file}").splitlines()
    code_lines = strip_comments(lines)
    for number, content in added:
        if number - 1 >= len(code_lines):
            continue
        code = code_lines[number - 1]
        if not code.strip():
            continue
        if is_exempt(code_lines[:number - 1]):
            continue
        # Calls written inside a string of this line do not belong to this line.
        code = strip_strings(code)
        for match in CALL_PATTERN.finditer(code):
            func = match.group(1)
            args = split_args(code[match.end():])
            index = FORMAT_FUNCTIONS[func] - 1
            if len(args) <= index:
                continue
            # A format string that starts on a following line, e.g. a long literal split over
            # several lines, cannot be judged on this line and is left to the compiler.
            if not args[index].strip():
                continue
            if not LITERAL_START.match(args[index]):
                yield number, func, args[index].strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", help="Files passed by pre-commit")
    args = parser.parse_args()

    repo = Path.cwd()
    violations = []
    try:
        added = {}
        for file, number, content in staged_added_lines(repo, args.files):
            added.setdefault(file, []).append((number, content))
        for file, lines in added.items():
            for number, func, arg in check_file(repo, file, lines):
                violations.append((file, number, func, arg))
    except RuntimeError as e:
        print(f"[format-nonliteral] {e}")
        return 1

    for file, number, func, arg in violations:
        print(f"[format-nonliteral] {file}:{number}: format string of {func}() is not a literal: {arg}")
    if violations:
        print(f"[format-nonliteral] {len(violations)} call(s) with a non-literal format string in staged "
              f"changes, CI compiles them with -Werror")
        return 1
    print("[format-nonliteral] no call with a non-literal format string in the staged lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
