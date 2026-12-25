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
"""Build binary CalendarData blobs off-line.

Inputs (both produced by a DUMP_CALENDAR=1 run, e.g. via set_calendar_opts.py):
  --topo      dyn_topo.txt     per-op rows: seqNo,taskId,rootIndex,rootHash,opmagic,leafIndex,
                                leafHash,coreType,psgId,wrapId,staticSuccCount,succ[,succ...]
                                (successors: staticSuccCount intra-function dep succs, then the
                                cross-function stitch succs — all full task ids)
  --calendar  dump_calendar.json the schedule JSON: {"schedule": {seqNo: {core: [taskId...]}}}

Output: a calendar binary file loaded via the `calendar_binary` runtime option. Layout matches
the C++ structs CalendarBinaryFileHeader / CalendarBinaryBlobHeader in
framework/src/interface/machine/device/tilefwk/aikernel_data.h. The devtask build then only
copies a blob into the workspace and fixes the row pointers (LoadCalendarSchedule) — no graph
building, no per-node vectors. Every index entry carries the devtask's task-set fingerprint
(task_set_hash below): the loader recomputes it from the live stitchedList and rejects a
binary built for another program version.

This is a faithful port of the on-line build in device_task_context.cpp (FillCalendarSchedule):
graph bijection + cycle checks, same-core forward edge pruning, HUB-transparent flattening,
transitive and same-core pred subsumption, exact predPool sizing.
"""
import argparse
import json
import struct
import sys

MAX_AICORE_NUM_FOR_QUEUE = 140
FAKE_CORE = MAX_AICORE_NUM_FOR_QUEUE  # HUB rendezvous row (never dispatched)
UINT32_MAX = 0xFFFFFFFF

FILE_MAGIC = 0x50434142  # 'PCAB'
BLOB_MAGIC = 0x50434242  # 'PCBB'
VERSION = 1
FILE_HEADER_FMT = "<4I"   # CalendarBinaryFileHeader scalars: magic, version, blobCount, reserved
ENTRY_FMT = "<IIQQ"       # CalendarBinaryEntry: seqNo, blobBytes, blobOffset, taskSetHash

# FNV-1a constants of CalendarTaskSetHashMix in aikernel_data.h (the loader recomputes the
# hash from the live stitchedList and rejects a mismatch at load).
FNV_OFFSET_BASIS = 14695981039346656037
FNV_PRIME = 1099511628211

TASKID_TASK_BITS = 16


def align8(v):
    return (v + 7) & ~7


def mix_u32(hash_, value):
    """FNV-1a step over the 4 little-endian bytes of a u32."""
    for _ in range(4):
        hash_ = ((hash_ ^ (value & 0xFF)) * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
        value >>= 8
    return hash_


def task_set_hash(task_ids):
    """Program fingerprint of a devtask: the task count, then every taskId in ascending
    (funcIdx, opIdx) order — the same enumeration the runtime hashes from stitchedList
    (DevTaskSetHash in device_task_context.cpp) and dyn_topo.txt carries."""
    hash_ = mix_u32(FNV_OFFSET_BASIS, len(task_ids))
    for task_id in sorted(task_ids):
        hash_ = mix_u32(hash_, task_id)
    return hash_


def func_of(task_id):
    return task_id >> TASKID_TASK_BITS


class TopoError(Exception):
    pass


def parse_topo(path):
    """Returns {seqNo: ({taskId: [succ taskIds]}, [taskId in file order])}."""
    seqs = {}
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("seqNo,"):
                continue
            fields = line.split(",")
            if len(fields) < 11:
                raise TopoError(f"{path}:{lineno}: malformed row ({len(fields)} fields)")
            try:
                seq_no = int(fields[0])
                task_id = int(fields[1])
                succ_cnt = int(fields[10])
            except ValueError as e:
                raise TopoError(f"{path}:{lineno}: non-integer field: {e}") from e
            succs = [int(x) for x in fields[11:]]
            if len(succs) < succ_cnt:
                raise TopoError(f"{path}:{lineno}: successor count {succ_cnt} exceeds row")
            entry = seqs.setdefault(seq_no, ({}, []))
            succ_map, order = entry
            row = succs[:succ_cnt] + succs[succ_cnt:]  # dep succs + stitch succs, order kept
            if task_id in succ_map:
                if succ_map[task_id] != row:
                    raise TopoError(f"{path}:{lineno}: inconsistent duplicate task {task_id} in seqNo {seq_no}")
                continue
            succ_map[task_id] = row
            order.append(task_id)
    return seqs


def build_blob(seq_no, succ_map, topo_order, schedule):
    """Ports FillCalendarSchedule for one devtask; returns the packed blob bytes."""
    # --- slice: (taskId, coreIdx, incoreIdx) from the schedule; perCoreMax; HUB marks ---
    slice_items = []
    per_core_max = [0] * MAX_AICORE_NUM_FOR_QUEUE
    is_hub = {}
    cal_matrix = {}
    for core_key, tasks in schedule.items():
        core_idx = int(core_key)
        if core_idx > FAKE_CORE:
            raise TopoError(f"seqNo {seq_no}: coreIdx {core_idx} > {FAKE_CORE}")
        for incore_idx, task_id in enumerate(tasks):
            slice_items.append((task_id, core_idx, incore_idx))
            if core_idx == FAKE_CORE:
                is_hub[task_id] = True
            else:
                per_core_max[core_idx] = max(per_core_max[core_idx], incore_idx + 1)

    # --- compact graph: node ids via per-function prefix-sum offsets ---
    funcs = sorted({func_of(t) for t in topo_order})
    node_offset = {}
    total = 0
    counts = {}
    for t in topo_order:
        counts[func_of(t)] = counts.get(func_of(t), 0) + 1
    for f in funcs:
        node_offset[f] = total
        total += counts[f]
    node_num = total
    node_of = {t: node_offset[func_of(t)] + (t & ((1 << TASKID_TASK_BITS) - 1)) for t in topo_order}
    task_of_node = {node_of[t]: t for t in topo_order}
    if len(task_of_node) != node_num:
        raise TopoError(f"seqNo {seq_no}: duplicate node id in topo")

    graph_succ = [[] for _ in range(node_num)]
    for t in topo_order:
        for s in succ_map[t]:
            if s not in node_of:
                raise TopoError(f"seqNo {seq_no}: successor {s} of task {t} not in this devtask's topo")
            graph_succ[node_of[t]].append(node_of[s])

    # --- 1st check: calendar bijects onto this devtask's graph ---
    seen = set()
    real_core_num = 0
    for task_id, core_idx, _ in slice_items:
        if task_id not in node_of or task_id in seen:
            raise TopoError(f"seqNo {seq_no}: task set != calendar slice (task {task_id})")
        seen.add(task_id)
        real_core_num += core_idx < FAKE_CORE
    if len(seen) != node_num or real_core_num == 0:
        raise TopoError(f"seqNo {seq_no}: calendar must cover every task and have real-core tasks")

    # --- 2nd check: no cycles (calendar-order edges + graph edges, iterative DFS) ---
    extra_succ = [set() for _ in range(node_num)]
    prev_core, prev_node = -1, -1
    for task_id, core_idx, _ in slice_items:
        node = node_of[task_id]
        if prev_core == core_idx and core_idx != FAKE_CORE:
            extra_succ[prev_node].add(node)
        prev_node, prev_core = node, core_idx
    color = [0] * node_num  # 0 new / 1 on stack / 2 done
    for start in range(node_num):
        if color[start] != 0:
            continue
        stack = [(start, iter(graph_succ[start]))]
        color[start] = 1
        while stack:
            node, it = stack[-1]
            advanced = False
            for child in it:
                if color[child] == 1:
                    raise TopoError(f"seqNo {seq_no}: the calendar contains loops")
                if color[child] == 0:
                    color[child] = 1
                    stack.append((child, iter(graph_succ[child])))
                    advanced = True
                    break
            if advanced:
                continue
            for child in extra_succ[node]:
                if color[child] == 1:
                    raise TopoError(f"seqNo {seq_no}: the calendar contains loops")
                if color[child] == 0:
                    color[child] = 1
                    stack.append((child, iter(graph_succ[child])))
                    advanced = True
                    break
            if advanced:
                continue
            color[node] = 2
            stack.pop()

    # --- same-core forward edges are implied by the positional per-core order: prune ---
    node_core = [FAKE_CORE] * node_num
    node_order = [0] * node_num
    core_cnt = [0] * MAX_AICORE_NUM_FOR_QUEUE
    for task_id, core_idx, _ in slice_items:
        if core_idx >= FAKE_CORE:
            continue
        node = node_of[task_id]
        node_core[node] = core_idx
        node_order[node] = core_cnt[core_idx]
        core_cnt[core_idx] += 1
    for node in range(node_num):
        if not graph_succ[node] or node_core[node] == FAKE_CORE:
            continue
        graph_succ[node] = [c for c in graph_succ[node]
                            if not (node_core[c] == node_core[node] and node_order[node] < node_order[c])]

    # --- inverted pruned edges ---
    preds_of = [[] for _ in range(node_num)]
    for node in range(node_num):
        for child in graph_succ[node]:
            preds_of[child].append(node)

    # --- positional chain: next task on the same real core (calendar order) ---
    next_on_core = [UINT32_MAX] * node_num
    last_on_core = [UINT32_MAX] * MAX_AICORE_NUM_FOR_QUEUE
    for task_id, core_idx, _ in slice_items:
        if core_idx >= FAKE_CORE:
            continue
        node = node_of[task_id]
        if last_on_core[core_idx] != UINT32_MAX:
            next_on_core[last_on_core[core_idx]] = node
        last_on_core[core_idx] = node

    # --- positions (node -> (core, incore)) ---
    for task_id, core_idx, incore_idx in slice_items:
        if core_idx < FAKE_CORE:
            cal_matrix[node_of[task_id]] = (core_idx, incore_idx)

    # --- HUB-transparent flattening (memoized) ---
    hub_flat = [None] * node_num

    def flattened_preds_of(node):
        if hub_flat[node] is not None:
            return hub_flat[node]
        lst = []
        for pred in preds_of[node]:
            if is_hub.get(task_of_node[pred], False):
                for deep in flattened_preds_of(pred):
                    if deep not in lst:
                        lst.append(deep)
            elif pred not in lst:
                lst.append(pred)
        hub_flat[node] = lst
        return lst

    # --- reachability: P ~> Q via dep edges or the same-core positional chain ---
    reach_cache = {}
    stamp = [0] * node_num
    stamp_clock = [0]

    def is_pred_covered_by(pred, other):
        key = (pred << 32) | other
        hit = reach_cache.get(key)
        if hit is not None:
            return hit
        stamp_clock[0] += 1
        cur = stamp_clock[0]
        found = False
        stack = [pred]
        stamp[pred] = cur
        while not found and stack:
            node = stack.pop()
            for nxt in graph_succ[node]:
                if stamp[nxt] != cur:
                    stamp[nxt] = cur
                    if nxt == other:
                        found = True
                        break
                    stack.append(nxt)
            if found:
                break
            nxt = next_on_core[node]
            if nxt != UINT32_MAX and stamp[nxt] != cur:
                stamp[nxt] = cur
                if nxt == other:
                    found = True
                else:
                    stack.append(nxt)
        reach_cache[key] = found
        return found

    # --- emit: flatten -> transitive subsume -> same-core subsume -> predPool ---
    pred_pool = []  # (coreId, incorePos)
    task_pred_ranges = {}  # (coreIdx, incoreIdx) -> (begin, end)
    for task_id, core_idx, incore_idx in slice_items:
        if core_idx == FAKE_CORE:
            continue  # HUB rendezvous nodes carry no consumer-facing pred list
        node = node_of[task_id]
        flat = []
        for pred in preds_of[node]:
            if is_hub.get(task_of_node[pred], False):
                for deep in flattened_preds_of(pred):
                    if deep not in flat:
                        flat.append(deep)
            elif pred not in flat:
                flat.append(pred)
        subsumed = [False] * len(flat)
        for i in range(len(flat)):
            for j in range(len(flat)):
                if i != j and is_pred_covered_by(flat[i], flat[j]):
                    subsumed[i] = True
                    break
        begin = len(pred_pool)
        for i, pred in enumerate(flat):
            if subsumed[i]:
                continue
            pos = cal_matrix[pred]
            dominated = False
            for j, other in enumerate(flat):
                if subsumed[j]:
                    continue
                opos = cal_matrix[other]
                if opos[0] == pos[0] and opos[1] > pos[1]:
                    dominated = True
                    break
            if not dominated:
                pred_pool.append(pos)
        task_pred_ranges[(core_idx, incore_idx)] = (begin, len(pred_pool))

    # --- core calendars ---
    core_calendars = {}  # core -> [taskId by incore]
    for task_id, core_idx, incore_idx in slice_items:
        if core_idx == FAKE_CORE:
            continue
        row = core_calendars.setdefault(core_idx, [0] * per_core_max[core_idx])
        row[incore_idx] = task_id

    # --- pack dense area (8-aligned rows) + blob header ---
    no_row = 0xFFFFFFFF  # sentinel: 0 is a valid dense offset (the first row)
    total_cells = sum(per_core_max)
    dense = bytearray()
    core_cal_off = [no_row] * MAX_AICORE_NUM_FOR_QUEUE
    for core in range(MAX_AICORE_NUM_FOR_QUEUE):
        if per_core_max[core] == 0:
            continue
        core_cal_off[core] = len(dense)
        row = core_calendars.get(core, [])
        dense += struct.pack(f"<{per_core_max[core]}I", *row)
        dense += b"\x00" * (align8(len(dense)) - len(dense))
    pred_range_off = [no_row] * MAX_AICORE_NUM_FOR_QUEUE
    for core in range(MAX_AICORE_NUM_FOR_QUEUE):
        if per_core_max[core] == 0:
            continue
        pred_range_off[core] = len(dense)
        for incore in range(per_core_max[core]):
            begin, end = task_pred_ranges.get((core, incore), (0, 0))
            dense += struct.pack("<II", begin, end)
    pred_pool_off = no_row
    if pred_pool:
        dense += b"\x00" * (align8(len(dense)) - len(dense))
        pred_pool_off = len(dense)
        dense += struct.pack(f"<{2 * len(pred_pool)}H", *[v for pos in pred_pool for v in pos])

    hdr = struct.pack("<6I 140I 140I I 140I", BLOB_MAGIC, VERSION, seq_no, total_cells,
                      len(pred_pool), len(dense), *core_cal_off, *pred_range_off, pred_pool_off,
                      *per_core_max)
    return hdr + bytes(dense), len(slice_items), node_num, len(pred_pool)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topo", default="dyn_topo.txt", help="dyn_topo.txt from a DUMP_CALENDAR run")
    ap.add_argument("--calendar", default="dump_calendar.json", help="dump_calendar.json from the same run")
    ap.add_argument("--output", default="calendar.bin", help="output binary path")
    args = ap.parse_args()

    topo = parse_topo(args.topo)
    with open(args.calendar) as f:
        schedule = json.load(f)["schedule"]

    blobs = []
    for seq_key, cores in schedule.items():
        seq_no = int(seq_key)
        if seq_no not in topo:
            raise TopoError(f"seqNo {seq_no} in the calendar but missing from {args.topo}")
        succ_map, order = topo[seq_no]
        blob, tasks, nodes, pred_cells = build_blob(seq_no, succ_map, order, cores)
        task_hash = task_set_hash(succ_map.keys())
        blobs.append((seq_no, blob, task_hash))
        print(f"seqNo {seq_no}: {tasks} tasks, {nodes} nodes, {pred_cells} pred cells, "
              f"{len(blob)} blob bytes, task-set hash 0x{task_hash:016x}")

    out = bytearray()
    out += struct.pack(FILE_HEADER_FMT, FILE_MAGIC, VERSION, len(blobs), 0)
    offset = struct.calcsize(FILE_HEADER_FMT) + len(blobs) * struct.calcsize(ENTRY_FMT)
    for seq_no, blob, task_hash in blobs:
        out += struct.pack(ENTRY_FMT, seq_no, len(blob), offset, task_hash)
        offset += len(blob)
    for _, blob, _ in blobs:
        out += blob
    with open(args.output, "wb") as f:
        f.write(out)
    print(f"wrote {args.output}: {len(blobs)} blobs, {len(out)} bytes")


if __name__ == "__main__":
    try:
        main()
    except TopoError as e:
        sys.exit(f"error: {e}")
