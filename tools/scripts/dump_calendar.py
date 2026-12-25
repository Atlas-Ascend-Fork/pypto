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

import argparse
from collections import defaultdict
import json

FAKE_CORE = 140 # For HUB tasks


def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_dyn_topo(file_path):
    """Parse dyn_topo.txt -> [(seqNo, taskId)] pairs in file order (skips alphabetic header)."""
    pairs = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line[0].isalpha():
                continue
            fields = [int(x) for x in line.split(",") if x.strip()]
            pairs.append((fields[0], fields[1]))
    return pairs


def build_calendar(swim_data, dyn_pairs, swim_lookup):
    """Build calendar: found tasks in swim order; unfound tasks to core 140 in topo order."""
    calendar = defaultdict(lambda: defaultdict(list))
    # Pass 1: iterate through swim JSON for found tasks (preserves swim order)
    for core in swim_data:
        if core.get('blockIdx') is not None:
            block_idx = core["blockIdx"]
            for task in core.get("tasks", []):
                seq_no = task.get("seqNo", 0)
                task_id = task["taskId"]
                calendar[str(seq_no)][str(block_idx)].append(task_id)

    # Pass 2: iterate through dyn_topo for unfound tasks (preserves dyn_topo order)
    for seq_no, task_id in dyn_pairs:
        if (seq_no, task_id) not in swim_lookup:
            calendar[str(seq_no)][str(FAKE_CORE)].append(task_id)

    # Convert to plain dict
    schedule = {seq_no: dict(cores) for seq_no, cores in calendar.items()}
    return {"schedule": schedule}


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Generate Calendar from dyn_topo.txt and swim JSON."
    )
    parser.add_argument("--topo_json_file", required=True, help="Path to dyn_topo.txt")
    parser.add_argument("--swim_json_file", required=True, help="Path to swim JSON file")
    parser.add_argument("--output", required=True, help="Path to output calendar file")
    return parser.parse_args()


def main():
    args = parse_arguments()

    swim_data = load_json(args.swim_json_file)
    swim_lookup = {(task.get("seqNo", 0), task["taskId"]) for core in swim_data
                   if core.get('blockIdx') is not None for task in core.get("tasks", [])}
    dyn_pairs = parse_dyn_topo(args.topo_json_file)

    print(f"Total tasks in dyn_topo: {len(dyn_pairs)}")
    print(f"Total tasks in swim JSON: {len(swim_lookup)}")

    fake_count = sum(1 for sn, tid in dyn_pairs if (sn, tid) not in swim_lookup)
    print(f"Fake tasks (core {FAKE_CORE}): {fake_count}")

    calendar = build_calendar(swim_data, dyn_pairs, swim_lookup)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(calendar, f, ensure_ascii=False)

    print(f"Calendar written to: {args.output}")


if __name__ == "__main__":
    main()
