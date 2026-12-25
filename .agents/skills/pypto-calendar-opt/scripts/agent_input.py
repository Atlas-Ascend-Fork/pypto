# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import argparse
from collections import defaultdict
import csv
import json
import logging
import os
from pathlib import Path
import sys

import torch
import torch_npu  # noqa: F401  # side-effect: registers torch.npu

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

def load_durations_by_seqno(json_path):
    durations_by_seqno = defaultdict(dict)
    with open(json_path, 'r') as f:
        data = json.load(f)

    tid_to_coretype = {}
    for event in data['traceEvents']:
        if event.get('name') == 'thread_name' and event.get('ph') == 'M':
            thread_name = event.get('args', {}).get('name', '')
            tid = event.get('tid')
            if tid:
                tid_to_coretype[tid] = thread_name

    for event in data['traceEvents']:
        if event.get('ph') == 'X' and 'dur' in event:
            args = event.get('args', {})
            task_id = args.get('taskId')
            seq_no = args.get('seqNo', 0)
            duration = event['dur']
            tid = event.get('tid')
            name = event.get('name', '')

            core_type = tid_to_coretype.get(tid, 'Unknown')

            if task_id is None or task_id == 0 or core_type=="Unknown":
                continue

            if '(fake)' in name:
                continue

            if task_id in durations_by_seqno[seq_no]:
                raise Exception(f"we have 2 tasks with same taskId: {task_id} in seqNo {seq_no}")
            if duration == 0:
                raise Exception(f"task have zero duration task: {task_id}")

            durations_by_seqno[seq_no][task_id] = {"duration": duration, "type": core_type}

    return dict(durations_by_seqno)


def average_durations(durations_list):
    all_seqnos = sorted(set().union(*[d.keys() for d in durations_list]))
    averaged = {}
    for seq_no in all_seqnos:
        task_duration_samples = defaultdict(list)
        task_types = {}
        for d in durations_list:
            if seq_no not in d:
                continue
            for task_id, info in d[seq_no].items():
                task_duration_samples[task_id].append(info['duration'])
                if task_id not in task_types:
                    task_types[task_id] = info['type']
        averaged[seq_no] = {}
        for task_id, durations in task_duration_samples.items():
            avg_duration = sum(durations) / len(durations)
            averaged[seq_no][task_id] = {"duration": round(avg_duration,2),
                                         "type": task_types[task_id][:3]}
    return averaged


def parse_dyn_topo(filepath):
    deps = defaultdict(list)
    with open(filepath, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        succ_start = header.index('successors')
        for row in reader:

            task_id = int(row[1])
            successors = [int(x) for x in row[succ_start:] if x.strip()]
            deps[task_id].extend(successors)
    for k in deps:
        deps[k] = sorted(set(deps[k]))

    return [[d, dep] for d in deps for dep in deps[d]]


def remove_node(edges, x):
    st = []
    en = []

    bad_edges = []

    for edge in edges:
        u, v = edge
        if u == x:
            st.append(edge)
        if v == x:
            en.append(edge)
        if x in (u, v):
            bad_edges.append(edge)

    new_edges = []
    for edge1 in en:
        for edge2 in st:
            new_edges.append([edge1[0], edge2[1]])

    for edge in bad_edges:
        edges.remove(edge)

    for edge in new_edges:
        edges.append(edge)


def clean_graph(edges_list, durations):
    # A task is fake if it is absent from at least one seqNo; real tasks are the intersection.
    known_tasks = set.intersection(*[set(d) for d in durations.values()])
    fake_tasks_list = {task for edge in edges_list for task in edge if task not in known_tasks}
    for task in fake_tasks_list:
        remove_node(edges_list, task)

    return edges_list


def edges_to_adjacency_list(edges):
    adjacency_list = defaultdict(list)
    for edge in edges:
        u, v = edge
        adjacency_list[u].append(v)
    return adjacency_list


def have_cycle(adj):
    color = defaultdict(int)

    def dfs(v):
        color[v] = 1

        for to in adj.get(v, []):
            if color[to] == 0:
                if dfs(to):
                    return True
            elif color[to] == 1:
                return True

        color[v] = 2
        return False

    for v in list(adj.keys()):
        if color[v] == 0 and dfs(v):
            return True

    return False


def load_calendar(calendar_path):
    if not os.path.isfile(calendar_path):
        log.error(f"Calendar file not found: {calendar_path}")
        sys.exit(1)
    try:
        with open(calendar_path, 'r') as f:
            schedule = json.load(f)["schedule"]
            return schedule
    except json.JSONDecodeError as e:
        log.error(f"Invalid calendar JSON in {calendar_path}: {e}")
        sys.exit(1)


def check_calendar_dependencies(edges, calendar_by_seqno):
    for seq_no, calendar in calendar_by_seqno.items():
        adj = edges_to_adjacency_list(edges)

        for device in calendar:
            tasks = calendar[device]

            for i in range(len(tasks) - 1):
                task, dep = (tasks[i], tasks[i + 1])
                adj[task].append(dep)

        if have_cycle(adj):
            log.error(f"Dependencies broken in seqNo {seq_no}, try another calendar schedule")
            sys.exit(1)

    log.info("Dependencies is correct\n")


def check_task_assignments_by_device_type(durations, calendar_by_seqno):
    device_id = os.environ.get("TILE_FWK_DEVICE_ID")

    if device_id is None:
        log.error("TILE_FWK_DEVICE_ID env var is not set")
        sys.exit(1)

    task2type = dict()

    for seq_no in durations.keys():
        for task in durations[seq_no].keys():
            task2type[task] = durations[seq_no][task]["type"]

    props = torch.npu.get_device_properties(int(device_id))
    cube_core_num = int(props.cube_core_num)

    for seq_no, calendar in calendar_by_seqno.items():
        for device in calendar:
            if int(device) < cube_core_num:
                device_type = "AIC"
            else:
                device_type = "AIV"

            tasks = calendar[device]
            for task in tasks:
                if task not in task2type:
                    log.error(f"Task with taskId {task} not found in profiling data")
                    sys.exit(1)
                if device_type != task2type[task]:
                    log.error(f"First {cube_core_num} cores is AIC cores, the rest are AIV cores")
                    log.error(f"You set {task2type[task]} task with taskId {task} on {device} device "
                              f"with {device_type} core")
                    sys.exit(1)

    log.info("Correct assignment")

def find_swimlane_files(folder):
    exact = folder / "merged_swimlane.json"
    if exact.is_file():
        return [exact]
    return sorted(folder.glob("merged_swimlane_*.json"))


def resolve_profile_folder(folder):
    folder = Path(folder)
    swimlane_files = find_swimlane_files(folder)
    if swimlane_files and (folder / "dyn_topo.txt").is_file():
        return folder, swimlane_files

    if folder.is_dir():
        subdirs = [d for d in folder.iterdir() if d.is_dir()]
        if subdirs:
            newest = max(subdirs, key=lambda d: d.stat().st_mtime)
            swimlane_files = find_swimlane_files(newest)
            if swimlane_files and (newest / "dyn_topo.txt").is_file():
                log.info(f"No profile files in {folder}, using newest subfolder {newest}")
                return newest, swimlane_files

    log.error(f"No merged_swimlane.json / merged_swimlane_*.json and dyn_topo.txt "
              f"found in {folder} or its newest subfolder")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_folders',
                    nargs="+",
                    help="Folders with merged_swimlane.json (or merged_swimlane_*.json) and dyn_topo.txt. "
                        "If folder has no profile files, the newest subfolder is used. "
                        "If get multiply folders, return mean duration of tasks "
                        "from data in folders")
    parser.add_argument("--check_calendar",
                    help='validates dependencies in the provided calendar',
                    action='store_true')
    parser.add_argument("--calendar_path",
                    help='path to the calendar JSON file to validate (required with --check_calendar)')

    args = parser.parse_args()

    durations_list = []
    dyn_topo_path = None
    for folder in args.input_folders:
        profile_folder, swimlane_files = resolve_profile_folder(folder)
        if dyn_topo_path is None:
            dyn_topo_path = profile_folder / "dyn_topo.txt"
        log.info(f"Using {len(swimlane_files)} swimlane file(s) from {profile_folder}")
        for swimlane_path in swimlane_files:
            durations_list.append(load_durations_by_seqno(swimlane_path))

    averaged_durations_by_seqno = average_durations(durations_list)

    edges = parse_dyn_topo(dyn_topo_path)
    edges = clean_graph(edges, averaged_durations_by_seqno)

    if args.check_calendar:
        if not args.calendar_path:
            log.error("--calendar_path is required when using --check_calendar")
            sys.exit(1)
        calendar_by_seqno = load_calendar(args.calendar_path)
        check_calendar_dependencies(edges, calendar_by_seqno)
        check_task_assignments_by_device_type(averaged_durations_by_seqno, calendar_by_seqno)
    else:
        print(json.dumps({"durations": averaged_durations_by_seqno, "edges": edges},
            ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
