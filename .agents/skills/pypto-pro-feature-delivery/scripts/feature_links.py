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

"""Feature-links plugin: given one or more feature names, list related features and ORTH IDs to evaluate.

Reads references/feature-links.json next to this script and walks the link graph bidirectionally.
First-order links are what the feature directly touches; second-order links are the
transitive neighbours usually forgotten. Prints a checklist the caller verifies against source.

Usage:
    python3 feature_links.py --feature dtype
    python3 feature_links.py --feature "tile layout" --feature fp8 --depth 2 --detail
    python3 feature_links.py --feature runtime/kirin/compile_config.py
    python3 feature_links.py --list
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

LINKS_PATH = Path(__file__).resolve().parent.parent / "references" / "feature-links.json"
HTML_PATH = Path(__file__).resolve().parent.parent / "references" / "pypto_pro_development_guide.html"
ORTH_RE = re.compile(r"ORTH-\d{2,4}\Z")
DOTTED_NAME_RE = re.compile(r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)", re.ASCII)
SOURCE_FILE_RE = re.compile(
    r"(?<![\w./-])(?:[\w.-]+/)*[\w.-]+\.(?:pyi?|cpp|h|md)(?![\w./-])", re.ASCII | re.IGNORECASE
)


def _validate_feature_lists(key, entry):
    for field in ("aliases", "links", "code_entries", "pitfalls"):
        default = [] if field in ("code_entries", "pitfalls") else None
        values = entry.get(field, default)
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            raise ValueError(f"{key}.{field} must be a list of strings")


def load_links():
    """Load the link table; fail loudly rather than silently returning nothing."""
    features = json.loads(LINKS_PATH.read_text(encoding="utf-8"))["features"]
    if not isinstance(features, dict) or not features:
        raise ValueError("features must be a nonempty object")
    for key, entry in features.items():
        if not isinstance(entry, dict):
            raise ValueError(f"invalid feature: {key}")
        _validate_feature_lists(key, entry)
        if any(link not in features for link in entry["links"]):
            raise ValueError(f"{key}: unknown linked feature")
        orth_ids = entry.get("orth", [])
        if not isinstance(orth_ids, list) or any(
            not isinstance(item, str) or not ORTH_RE.fullmatch(item) for item in orth_ids
        ):
            raise ValueError(f"{key}.orth must be a list of ORTH-NN strings")
    return features


def build_bidirectional_adj(features):
    """Build undirected adjacency so walking from either side never misses a coupling edge."""
    adj = {key: list(entry.get("links", [])) for key, entry in features.items()}
    for key, entry in features.items():
        for target in entry.get("links", []):
            if target in adj and key not in adj[target]:
                adj[target].append(key)
    return adj


def _search_name(name):
    """Fold ordinary search text while preserving the spelling of dotted identifiers."""
    parts = DOTTED_NAME_RE.split(name)
    if len(parts) == 1:
        return name.lower()
    return "".join(part if i % 2 else part.lower() for i, part in enumerate(parts)).lstrip("@")


def resolve(features, text):
    """Match API spellings, feature phrases and recorded source path suffixes as in the HTML guide."""
    text = text.strip()
    needle = _search_name(text)
    if not needle:
        return []
    if needle in features:
        return [needle]
    by_alias = [
        key
        for key, entry in features.items()
        if needle == _search_name(entry.get("label", ""))
        or any(needle == _search_name(alias) for alias in entry.get("aliases", []))
    ]
    if by_alias:
        return by_alias
    files = SOURCE_FILE_RE.findall(needle.lower())
    # A directory such as "pipeline" in an unknown file path is not an independent query.
    if files:
        needle = SOURCE_FILE_RE.sub(" ", needle)
    matched = []
    for key, entry in features.items():
        paths = (path for item in entry.get("code_entries", []) for path in item.lower().split(" (")[0].split(" / "))
        if files and any(path == file or path.endswith("/" + file) for path in paths for file in files):
            matched.append(key)
            continue
        candidates = [key, entry.get("label", ""), *entry.get("aliases", [])]
        for alias in candidates:
            alias = _search_name(alias.strip())
            if not alias:
                continue
            hit = alias in needle
            if hit and (alias.isascii() or DOTTED_NAME_RE.search(alias)):
                left = r"(?<![A-Za-z0-9_.])" if alias[0].isascii() else ""
                right = r"(?![A-Za-z0-9_]|\.[A-Za-z_])" if alias[-1].isascii() else ""
                hit = re.search(left + re.escape(alias) + right, needle)
            if hit:
                matched.append(key)
                break
    return matched


def walk(features, seeds, depth):
    """Bidirectional breadth-first walk; returns {key: (distance, reason)} for every reached feature."""
    adj = build_bidirectional_adj(features)
    reached = {}
    frontier = [(seed, 0) for seed in seeds]
    for seed in seeds:
        reached[seed] = (0, "起点特性")
    for _ in range(depth):
        next_frontier = []
        for key, distance in frontier:
            for linked in adj.get(key, []):
                if linked in reached or linked not in features:
                    continue
                reason = features[linked].get("why", "") or features[key].get("why", "")
                reached[linked] = (distance + 1, reason)
                next_frontier.append((linked, distance + 1))
        frontier = next_frontier
        if not frontier:
            break
    return reached


def _format_orth(entry):
    orth_ids = entry.get("orth", [])
    return f" ({', '.join(orth_ids)})" if orth_ids else ""


def _validate_html_render_fields(features, html):
    """Ensure every feature has valid fields required to render the interactive HTML graph."""
    # A standalone FEATURES fragment uses the same layout as the bundled guide.
    if "fgBands" not in html and "fgSvg" not in html:
        html = HTML_PATH.read_text(encoding="utf-8")
    layout = re.search(r"""<script\b[^>]*\sid\s*=\s*["']fgBands["'][^>]*>(.*?)</script>""", html, re.S)
    if not layout:
        raise ValueError("missing fgBands layout")
    bands = json.loads(layout[1])
    if not isinstance(bands, list) or not bands:
        raise ValueError("fgBands must be a non-empty list")
    for band in bands:
        if not isinstance(band, dict) or not all(
            isinstance(band.get(field), str) and band[field].strip() for field in ("title", "color")
        ):
            raise ValueError("each fgBands entry must have a title and color")
    band_count = len(bands)
    for key, entry in features.items():
        band = entry.get("band")
        if not isinstance(band, int) or isinstance(band, bool) or not (0 <= band < band_count):
            raise ValueError(f"{key}.band must be an integer in [0, {band_count - 1}], got {band!r}")
        for field in ("label", "why"):
            val = entry.get(field)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{key}.{field} must be a non-empty string")
        _validate_feature_lists(key, entry)


def sync_html(features, html_path=HTML_PATH):
    """Sync the embedded `const FEATURES = {...}` JSON block in the HTML guide from feature-links.json."""
    html = Path(html_path).read_text(encoding="utf-8")
    _validate_html_render_fields(features, html)
    if "fgSvg" in html:
        rows = re.findall(r'<tr data-feature="([^"]+)">', html)
        if sorted(rows) != sorted(features):
            raise ValueError("guide data-feature rows must match the graph exactly before sync")
    marker = "const FEATURES = "
    pos = html.find(marker)
    if pos == -1:
        raise ValueError(f"Embedded `{marker}` block not found in {html_path}")
    start = pos + len(marker)
    _, end_offset = json.JSONDecoder().raw_decode(html[start:])
    formatted = json.dumps(features, ensure_ascii=False, indent=6)
    indented = "\n".join(
        line if idx == 0 else ("    " + line)
        for idx, line in enumerate(formatted.splitlines())
    )
    updated = html[:start] + indented + html[start + end_offset:]
    Path(html_path).write_text(updated, encoding="utf-8")
    return Path(html_path)


def main():
    parser = argparse.ArgumentParser(description="Suggest related features and ORTH IDs for a requirement.")
    parser.add_argument(
        "--feature",
        action="append",
        help="feature phrase, registered interface or source file (repeatable, see --list)",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=None,
        help="link depth (default: 2 for one distinct resolved seed, 1 for multiple seeds)",
    )
    parser.add_argument("--aliases", action="store_true", help="also print alias list for grep")
    parser.add_argument("--detail", action="store_true", help="also print source entries, pitfalls and test focus")
    parser.add_argument("--list", action="store_true", help="list every known feature and exit")
    parser.add_argument(
        "--sync-html",
        action="store_true",
        help="sync embedded FEATURES JSON in references/pypto_pro_development_guide.html from feature-links.json",
    )
    args = parser.parse_args()

    if args.depth is not None and args.depth < 1:
        parser.error("--depth must be at least 1")
    try:
        features = load_links()
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as error:
        print(f"error: cannot load feature links: {error}", file=sys.stderr)
        return 2
    if args.sync_html:
        try:
            target = sync_html(features)
        except (OSError, UnicodeError, ValueError) as error:
            print(f"error: cannot sync HTML guide: {error}", file=sys.stderr)
            return 2
        print(f"Synced {len(features)} features to {target}")
        return 0
    if args.list:
        for key in sorted(features):
            orth = ", ".join(features[key].get("orth", []))
            aliases = ", ".join(features[key].get("aliases", []))
            print(f"{key}\t[{orth}]\t{aliases}")
        return 0

    if not args.feature:
        parser.error("--feature is required unless --list or --sync-html is given")

    seeds = []
    resolved = []
    unresolved = []
    for query in args.feature:
        matched = resolve(features, query)
        if not matched:
            unresolved.append(query)
        elif query not in resolved:
            resolved.append(query)
        for item in matched:
            if item not in seeds:
                seeds.append(item)
    if unresolved:
        for query in unresolved:
            print(f"未找到与 '{query}' 匹配的特性。", file=sys.stderr)
        print("用 --list 核对词表，并按源码补查未命中项。", file=sys.stderr)
        if not seeds:
            return 2

    depth = args.depth if args.depth is not None else (1 if len(seeds) > 1 else 2)
    reached = walk(features, seeds, depth)
    ordered = sorted(reached.items(), key=lambda item: (item[1][0], item[0]))

    seed_display = ", ".join(f"{seed}{_format_orth(features[seed])}" for seed in seeds)
    print(f"# 特性联想：{', '.join(resolved)}（depth={depth}）\n")
    if unresolved:
        print(f"未命中：{'、'.join(unresolved)}（未参与联想）\n")
    print(f"起点：{seed_display}\n")
    if args.detail:
        for seed in seeds:
            entry = features[seed]
            print(f"- 起点 **{seed}** 源码入口：{'; '.join(entry.get('code_entries', [])) or '无'}")
            if entry.get("test_focus"):
                print(f"  - 测试重点：{entry['test_focus']}")
            for pit in entry.get("pitfalls", []):
                print(f"  - 历史踩坑：{pit}")
        print()

    print("## 候选关联（核对源码后补充到分析单「特性正交」表；图中的边不能直接当作结论）\n")
    for key, (distance, reason) in ordered:
        if distance == 0:
            continue
        scope = "一阶" if distance == 1 else f"{distance} 阶"
        print(f"- [{scope}] **{key}**{_format_orth(features[key])} — {reason}")
        if args.detail:
            entry = features[key]
            if entry.get("code_entries"):
                print(f"  - 源码入口：{'; '.join(entry['code_entries'])}")
            if entry.get("test_focus"):
                print(f"  - 测试重点：{entry['test_focus']}")
    print()

    orth_focus = sorted({orth for key in reached for orth in features[key].get("orth", [])})
    if orth_focus:
        print(f"重点核对的 ORTH 编号：{', '.join(orth_focus)}\n")

    if args.aliases:
        print("## 别名（用于在分析单里检索本仓代码）\n")
        for key, (distance, _) in ordered:
            aliases = features[key].get("aliases", [])
            if aliases:
                print(f"- {key}: {', '.join(aliases)}")
        print()
    print("提示：输出是候选关联；仍需核对正交基线清单，并按当前源码补充未列出的特性。")
    return 2 if unresolved else 0


if __name__ == "__main__":
    sys.exit(main())
