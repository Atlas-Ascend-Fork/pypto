#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the pypto-log-check skill on staged files through a local agent CLI.

The skill is agent-driven, so this hook is a no-op when no agent CLI is
installed (the CI runners).  Only findings on lines added by the current
commit are reported; fatal/major findings block the commit.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading

SKILL_FILE = ".agents/skills/pypto-log-check/SKILL.md"
RULES_FILE = ".agents/skills/pypto-log-check/references/log-rules.md"

# 只有这些目录下的源码参与日志规范检查，其余内容一律不扫。
SCAN_DIRS = (
    "framework/include",
    "framework/src",
    "python/pypto",
    "python/pypto_pro",
    "python/src",
)

BEGIN_MARKER = "LOG_CHECK_JSON_BEGIN"
END_MARKER = "LOG_CHECK_JSON_END"

# Probed in this order; cannbot is the CANN-specific agent.  The skip-permissions
# flags let the agent read files without an interactive prompt, but every write
# path is explicitly denied, and snapshot (undo) is disabled: both would run an
# internal git add / staging that could mutate the repository and pull unrelated
# changes into the in-progress commit.  run_agent() additionally runs the agent
# under a throwaway GIT_INDEX_FILE as a hard guarantee.
OPENCODE_AGENT_ENV = (
    'OPENCODE_CONFIG_CONTENT={"snapshot":false}',
    'OPENCODE_PERMISSION={"edit":"deny","bash":"deny","webfetch":"deny",'
    '"websearch":"deny","task":"deny"}',
)
AGENT_COMMANDS = {
    "cannbot": lambda prompt: [
        "env", *OPENCODE_AGENT_ENV, "cannbot", "run", "--dangerously-skip-permissions", prompt,
    ],
    "cursor-agent": lambda prompt: ["cursor-agent", "-p", prompt, "--output-format", "text"],
    "claude": lambda prompt: ["claude", "-p", prompt, "--permission-mode", "plan"],
    "codex": lambda prompt: ["codex", "exec", "--sandbox", "read-only", prompt],
    "opencode": lambda prompt: [
        "env", *OPENCODE_AGENT_ENV, "opencode", "run", "--dangerously-skip-permissions", prompt,
    ],
}
AGENT_ORDER = ["cannbot", "cursor-agent", "claude", "codex", "opencode"]

# Severity levels come from references/log-rules.md; 致命/严重 block the commit.
BLOCKING_SEVERITIES = ("致命", "严重")
SEVERITY_DISPLAY = {
    "致命": "fatal",
    "严重": "major",
    "中等": "minor",
    "一般": "minor",
    "提示": "info",
}
SEVERITY_ALIASES = {
    "fatal": "致命",
    "critical": "致命",
    "blocker": "致命",
    "major": "严重",
    "serious": "严重",
    "medium": "中等",
    "moderate": "中等",
    "minor": "中等",
    "info": "提示",
    "hint": "提示",
}

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")

DEFAULT_TIMEOUT = 300

# Marker the reviewed agent emits after loading the rules, so the hook can
# relay that phase in real time.
SKILL_LOADED_MARKER = "SKILL_LOADED"
BANNER_RE = re.compile(r"^>\s*\S+\s*·\s*(?P<model>\S+)")

# Broad gate: only pay for an agent call when an added line looks like it could
# be a runtime log/print statement.  Over-inclusive on purpose to avoid misses.
LOG_SIGNAL_RE = re.compile(
    r"(?i)("
    r"log\w*\s*\(|logger\s*\.|logging\s*\.|"
    r"print\w*\s*\(|printf\s*\(|fprintf\s*\(|fputs\s*\(|fwrite\s*\(|"
    r"std::cout|std::cerr|cout\s*<<|cerr\s*<<|console\.log\s*\(|"
    r"warn\w*\s*\(|error\w*\s*\(|fatal\w*\s*\(|trace\w*\s*\(|report\w*\s*\(|dump\w*\s*\("
    r")"
)


def log(message):
    print(f"[log-spec] {message}", file=sys.stderr)


def select_agent():
    """Return the agent name to use, or None (with a reason logged) when
    no agent CLI is available."""
    requested = os.environ.get("PYPTO_LOG_CHECK_AGENT", "").strip()
    if requested:
        if requested not in AGENT_COMMANDS:
            log(f"PYPTO_LOG_CHECK_AGENT={requested} is not a supported agent; "
                f"available: {', '.join(AGENT_ORDER)}; skipping log spec check.")
        elif shutil.which(requested) is None:
            log(f"PYPTO_LOG_CHECK_AGENT={requested} is not installed; skipping log spec check.")
        else:
            return requested
        return None
    for name in AGENT_ORDER:
        if shutil.which(name) is not None:
            return name
    log(f"No local agent CLI detected ({', '.join(AGENT_ORDER)}); skipping log spec check.")
    return None


def in_scan_scope(path):
    """Return True when *path* lives under one of the scanned directories."""
    normalized = path.replace(os.sep, "/")
    if os.path.isabs(normalized):
        normalized = os.path.relpath(normalized).replace(os.sep, "/")
    if normalized.startswith("./"):
        normalized = normalized[2:]
    return any(
        normalized == directory or normalized.startswith(directory + "/")
        for directory in SCAN_DIRS
    )


def git_stdout(args):
    """Return git stdout decoded as UTF-8.

    ``text=True`` alone uses the ANSI code page. On Chinese Windows that is
    GBK, which rejects UTF-8 bytes in a staged diff. The reader thread then
    dies and ``stdout`` stays None.
    """
    result = subprocess.run(
        args,
        capture_output=True,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.stdout or ""


def staged_added(path):
    """Return (added line numbers, added line texts) for *path*'s staged diff."""
    lines = set()
    texts = []
    for line in git_stdout(["git", "diff", "--cached", "-U0", "--", path]).splitlines():
        match = HUNK_RE.match(line)
        if match:
            start = int(match.group(1))
            count = 1 if match.group(2) is None else int(match.group(2))
            lines.update(range(start, start + count))
        elif line.startswith("+") and not line.startswith("+++"):
            texts.append(line[1:])
    return lines, texts


def staged_diff(files, context=4):
    """Return the staged diff (with context) for *files*."""
    return git_stdout(["git", "diff", "--cached", f"-U{context}", "--", *files])


FINDING_SCHEMA = (
    '{"findings": [{"file": "相对仓库根目录的路径", "line": 行号, '
    '"severity": "致命|严重|中等|提示", "rule": "规则表中的规则名", '
    '"message": "问题描述", "suggestion": "修复建议"}]}'
)


def build_prompt(files, allowed_lines, diff_text):
    index = "\n".join(
        f"- {path}: 新增行 {', '.join(str(n) for n in sorted(allowed_lines[path]))}"
        for path in files
    )
    with open(SKILL_FILE, encoding="utf-8") as handle:
        skill = handle.read()
    with open(RULES_FILE, encoding="utf-8") as handle:
        rules = handle.read()
    return f"""你是 CANN 日志规范评测器，正在 git pre-commit 钩子中运行，工作目录是仓库根目录。

【硬性约束】严禁使用任何工具、严禁读取任何文件、严禁执行任何命令；下面已提供全部所需信息，
请直接完成评测并只输出结果。读取文件会产生额外的多轮调用并拖慢提交，务必避免。

===== 规则（唯一来源 {RULES_FILE}，逐字提供，判定以此为准） =====
{rules}

===== 评测方法（{SKILL_FILE}） =====
{skill}

===== 本次提交：新增行与 staged diff =====
涉及文件及新增行号：
{index}

staged diff（仅新增行需评测）：
```diff
{diff_text}
```

===== 输出 =====
读完规则后先输出一行 {SKILL_LOADED_MARKER}，然后完成评测。
只评测上述新增行中的运行时日志/打印语句，行号使用新文件的绝对行号，遵守规则文件的"全局判定尺度"。
最后只输出一段 JSON，包裹在下面两行标记之间，标记之外不要有其它内容：
{BEGIN_MARKER}
{FINDING_SCHEMA}
{END_MARKER}

没有问题时输出 {{"findings": []}}。
"""


def report_progress(line, state):
    """Relay agent progress markers to the user as each phase completes."""
    text = ANSI_RE.sub("", line).strip()
    if not text:
        return
    if state["model"] is None:
        match = BANNER_RE.match(text)
        if match:
            state["model"] = match.group("model")
            log(f"Step 2/4: current model = {state['model']}")
            return
    if not state["skill"] and SKILL_LOADED_MARKER in text:
        state["skill"] = True
        log(f"Step 3/4: skill loaded ({SKILL_FILE} + {RULES_FILE})")
        log(f"Step 4/4: reviewing {state['files']} file(s) ...")


def run_agent(agent, prompt, timeout, state):
    """Stream the agent output, relaying progress; return it or None on failure.

    The agent runs with a throwaway GIT_INDEX_FILE.  cannbot/opencode stage the
    whole working tree for their snapshot (undo) feature; without this, those
    staged entries land in the repository's real index and leak unrelated
    changes into the in-progress commit.
    """
    argv = AGENT_COMMANDS[agent](prompt)
    fd, agent_index = tempfile.mkstemp(prefix="log-spec-agent-index-")
    os.close(fd)
    os.remove(agent_index)
    env = dict(os.environ, GIT_INDEX_FILE=agent_index)
    collected = []
    try:
        try:
            process = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
        except OSError as exc:
            log(f"{agent} invocation failed ({exc}); skipping log spec check.")
            return None

        def reader():
            try:
                for line in process.stdout:
                    collected.append(line)
                    report_progress(line, state)
            except (OSError, ValueError, UnicodeError):
                pass

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            log(f"{agent} did not return within {timeout}s; skipping log spec check.")
            return None
        finally:
            thread.join(timeout=5)

        if process.returncode != 0:
            detail = "".join(collected).strip().splitlines()
            tail = detail[-1] if detail else "no output"
            log(f"{agent} returned {process.returncode} ({tail}); skipping log spec check.")
            return None
        return "".join(collected)
    finally:
        try:
            os.remove(agent_index)
        except OSError:
            pass


def parse_findings(output):
    """Return the findings list from the agent output, or None if unparsable."""
    text = ANSI_RE.sub("", output or "")
    start = text.rfind(BEGIN_MARKER)
    end = text.rfind(END_MARKER)
    if start != -1 and end > start:
        payload = text[start + len(BEGIN_MARKER):end]
    else:
        brace = text.find('{"findings"')
        if brace == -1:
            brace = text.find('{ "findings"')
        if brace == -1:
            return None
        payload = text[brace:text.rfind("}") + 1]
    try:
        data = json.loads(payload.strip())
    except json.JSONDecodeError:
        return None
    findings = data.get("findings") if isinstance(data, dict) else None
    return findings if isinstance(findings, list) else None


def normalize(finding, allowed_lines):
    """Return a printable finding, or None when it is out of scope."""
    if not isinstance(finding, dict):
        return None
    path = str(finding.get("file", "")).strip()
    if path not in allowed_lines:
        return None
    try:
        line = int(finding.get("line"))
    except (TypeError, ValueError):
        return None
    if line not in allowed_lines[path]:
        return None
    severity = str(finding.get("severity", "")).strip()
    severity = SEVERITY_ALIASES.get(severity.lower(), severity)
    return {
        "file": path,
        "line": line,
        "severity": severity,
        "rule": str(finding.get("rule", "")).strip(),
        "message": str(finding.get("message", "")).strip(),
        "suggestion": str(finding.get("suggestion", "")).strip(),
    }


def report(findings):
    """Print the findings and return the number of blocking ones."""
    blocking = 0
    for item in sorted(findings, key=lambda f: (f["file"], f["line"])):
        severity = SEVERITY_DISPLAY.get(item["severity"], item["severity"])
        log(f"{severity} {item['file']}:{item['line']} "
            f"[{item['rule']}] {item['message']}")
        if item["suggestion"]:
            log(f"         Suggestion: {item['suggestion']}")
        if item["severity"] in BLOCKING_SEVERITIES:
            blocking += 1
    return blocking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    args = parser.parse_args()

    if os.environ.get("PYPTO_SKIP_LOG_CHECK"):
        return 0
    if not args.files:
        return 0
    files = [path for path in args.files if in_scan_scope(path)]
    if not files:
        return 0
    if not os.path.exists(RULES_FILE) or not os.path.exists(SKILL_FILE):
        log("Rules or skill file not found; skipping log spec check.")
        return 0

    log("Step 1/4: detecting local agent CLI ...")
    agent = select_agent()
    if agent is None:
        return 0

    staged = {path: staged_added(path) for path in files}
    staged = {path: value for path, value in staged.items()
              if value[0] and any(LOG_SIGNAL_RE.search(text) for text in value[1])}
    if not staged:
        log("No log/print statements found in added lines; skipping agent review.")
        return 0

    files = sorted(staged)
    allowed_lines = {path: lines for path, (lines, _) in staged.items()}
    timeout = int(os.environ.get("PYPTO_LOG_CHECK_TIMEOUT", DEFAULT_TIMEOUT))
    log(f"Step 1/4: agent = {agent} is available; reviewing {len(files)} file(s), timeout {timeout}s")

    diff_text = staged_diff(files)
    state = {"model": None, "skill": False, "files": len(files)}
    output = run_agent(agent, build_prompt(files, allowed_lines, diff_text), timeout, state)
    if output is None:
        return 0
    if not state["skill"]:
        log("Skill load marker not captured; the agent may not have loaded the skill as instructed.")

    findings = parse_findings(output)
    if findings is None:
        log(f"Unable to parse {agent} output as review results; skipping log spec check.")
        return 0

    in_scope = [f for f in (normalize(f, allowed_lines) for f in findings) if f]
    if not in_scope:
        log("No log spec issues found in the changed log statements.")
        return 0

    blocking = report(in_scope)
    if blocking == 0:
        log(f"Found {len(in_scope)} non-blocking issue(s) (minor/info); commit not blocked.")
        return 0
    blocking_names = "/".join(SEVERITY_DISPLAY.get(severity, severity) for severity in BLOCKING_SEVERITIES)
    log(f"Found {blocking} blocking issue(s) ({blocking_names}); commit blocked.")
    log("To skip this check for confirmed false positives, use SKIP=log-spec-check git commit ...")
    return 1


if __name__ == "__main__":
    sys.exit(main())
