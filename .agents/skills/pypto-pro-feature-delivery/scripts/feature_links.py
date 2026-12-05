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
    python3 feature_links.py --list
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

LINKS_PATH = Path(__file__).resolve().parent.parent / "references" / "feature-links.json"
ORTH_RE = re.compile(r"ORTH-\d{2,4}\Z")


def load_links():
    """Load the link table; fail loudly rather than silently returning nothing."""
    features = json.loads(LINKS_PATH.read_text(encoding="utf-8"))["features"]
    if not isinstance(features, dict) or not features:
        raise ValueError("features must be a nonempty object")
    for key, entry in features.items():
        if not isinstance(entry, dict):
            raise ValueError(f"invalid feature: {key}")
        for field in ("aliases", "links"):
            values = entry.get(field)
            if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
                raise ValueError(f"{key}.{field} must be a list of strings")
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


def resolve(features, text):
    """Resolve registered interfaces exactly; match feature phrases by word boundaries."""
    needle = text.strip().lower()
    if not needle:
        return []
    if needle in features:
        return [needle]
    by_alias = [
        key
        for key, entry in features.items()
        if needle in (alias.lower() for alias in entry.get("aliases", []))
    ]
    if by_alias:
        return by_alias
    if re.fullmatch(r"[a-z_]\w*(?:\.[a-z_]\w*)+", needle):
        return []  # Unknown APIs need an explicit mapping, not a guess from a suffix.
    matched = []
    for key, entry in features.items():
        candidates = [key, entry.get("label", ""), *entry.get("aliases", [])]
        for alias in candidates:
            alias = alias.lower().strip()
            if not alias:
                continue
            if alias.isascii():
                hit = re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", needle)
            else:
                hit = alias in needle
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


def main():
    parser = argparse.ArgumentParser(description="Suggest related features and ORTH IDs for a requirement.")
    parser.add_argument(
        "--feature",
        action="append",
        help="feature phrase or registered interface alias (repeatable); see --list",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=None,
        help="link depth (default: 2 for single feature, 1 for multiple features)",
    )
    parser.add_argument("--aliases", action="store_true", help="also print alias list for grep")
    parser.add_argument("--detail", action="store_true", help="also print source entries, pitfalls and test focus")
    parser.add_argument("--list", action="store_true", help="list every known feature and exit")
    args = parser.parse_args()

    if args.depth is not None and args.depth < 1:
        parser.error("--depth must be at least 1")
    try:
        features = load_links()
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as error:
        print(f"error: cannot load feature links: {error}", file=sys.stderr)
        return 2
    if args.list:
        for key in sorted(features):
            orth = ", ".join(features[key].get("orth", []))
            aliases = ", ".join(features[key].get("aliases", []))
            print(f"{key}\t[{orth}]\t{aliases}")
        return 0

    if not args.feature:
        parser.error("--feature is required unless --list is given")

    seeds = []
    for query in args.feature:
        matched = resolve(features, query)
        if not matched:
            print(f"未找到与 '{query}' 匹配的特性。", file=sys.stderr)
            print("用 --list 查看全部特性名；或在 references/feature-links.json 中新增该特性。", file=sys.stderr)
            return 2
        for item in matched:
            if item not in seeds:
                seeds.append(item)

    depth = args.depth if args.depth is not None else (1 if len(args.feature) > 1 else 2)
    reached = walk(features, seeds, depth)
    ordered = sorted(reached.items(), key=lambda item: (item[1][0], item[0]))

    seed_display = ", ".join(f"{seed}{_format_orth(features[seed])}" for seed in seeds)
    print(f"# 特性联想：{', '.join(args.feature)}（depth={depth}）\n")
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
