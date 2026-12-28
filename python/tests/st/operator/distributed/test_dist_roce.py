#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""RoCE data-plane ST for pld.Window / pld.Channel / pld.BufferChannel.

The window is built over the user's RoCE link plan (one channel group per peer, in
ascending peer order), and every payload tensor used as an engine operand is
registered on the ``Protocol.ROCE`` plane. Cross-rank ordering around kernel launches
uses the host HCCL barrier, so the cases do not depend on ``pld.barrier`` seeing every
peer except ``test_roce_barrier``, which skips itself when the group has no all-peer
UB_MEM mesh.

RoCE channels do not implement reductions, write_notify, NOP or 32-bit atomics;
those are rejected at parse time and covered by the codegen UT
(``test_dist_op_dispatch.py`` / ``test_cce_dist_ops.py``). They also require a real RoCE-capable
link plan in the HCCL rank graph (HNS1825 backend here): the file collects here
but only runs where ``pld.get_topology`` reports ROCE links to every peer.

Run on a RoCE-capable 4-rank allocation as a script (the pytest skip marks do not
affect script execution):

    task-submit --device 0,1,2,3 --run "cd <repo> && PYTHONPATH=<repo>/python \\
        python python/tests/st/operator/distributed/test_dist_roce.py"

``MASTER_ADDR`` / ``MASTER_PORT`` are honored the same way as ``test_window.py``.
"""

import time

import pypto_pro.language as pl
import pypto_pro.language.distribute as pld
import pytest
from test_window import (
    _BCH_BATCH,
    _BCH_BYTES,
    _BCH_UB_ADDR,
    _CH_UB_ADDR,
    _SHIFT_DTYPE,
    _SHIFT_N,
    _ST_MAX_RANKS,
    _WS_BYTES,
    _WV_FP32_BASE,
    _WV_INT64_BASE,
    _default_links,
    _link_index,
    barrier_kernel,
    init_dist,
    probe,
)
from test_window import (
    _BCH_SLOT_BYTES as _SLOT_BYTES,
)
import torch
import torch.distributed as dist

_PROTOCOL = pld.Protocol.ROCE  # every payload tensor is an engine operand on the RoCE plane
_READ_OFF = 2 * _SLOT_BYTES  # seed row pulled by ch.read
_BCH_READ_OFF = 8 * _SLOT_BYTES  # seed row pulled by the buffer-channel read
_CH2_UB_ADDR = _CH_UB_ADDR + pld.CHANNEL_UB_BYTES  # scratch of a second channel in one kernel
_CURSOR_SLOTS = 20  # per-rank cursor readback slots
_ROCE_DEFERRED_WRITES = 1100  # crosses the near-full margin of common 512/1024-deep SQs
_ROCE_FAA_ITERS = 512  # staged fetch-add loop iterations


def _roce_window(group, *tensors):
    return pld.create_window(group, memories=[(tensor, _PROTOCOL) for tensor in tensors],
                             links=_default_links(group, pld.CommProtocol.ROCE))


def _sync_host():
    """Flush this rank's stream work, then meet every rank outside the window."""
    torch.npu.synchronize()
    dist.barrier()


def _bf16_row(value):
    return torch.full((1, _SHIFT_N), float(value), dtype=torch.bfloat16)


def _ws_row(ws, byte_offset):
    return ws[byte_offset:byte_offset + _SLOT_BYTES].cpu().view(torch.bfloat16).view(1, _SHIFT_N)


def _seed_row(ws, byte_offset, value):
    row = torch.full((_SHIFT_N,), float(value), dtype=torch.bfloat16, device=ws.device)
    ws[byte_offset:byte_offset + _SLOT_BYTES].view(torch.bfloat16).copy_(row)


# --- window probe / barrier ----------------------------------------------------------


def probe_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(4096, dtype=torch.uint8, device='npu')
    win = _roce_window(group, ws)
    print(str(win), flush=True)
    out = torch.full((2,), -1, dtype=torch.int64).npu()
    probe(win, out)
    torch.npu.synchronize()
    expect = [win.rank(), win.nrank()]
    actual = out.cpu().tolist()
    assert actual == expect, f"[rank {rank}] probe got {actual}, expected {expect}"
    print(f"[rank {rank}] probe ok: {expect}", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_roce_probe(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(probe_worker, args=(nprocs,), nprocs=nprocs)


def _all_peers_have_ub_mem(group):
    topo = pld.get_topology(group)
    return all(topo.get_links(peer, protocol=pld.CommProtocol.UB_MEM)
               for peer in range(topo.rank_size) if peer != topo.rank)


def barrier_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    if not _all_peers_have_ub_mem(group):
        print(f"[rank {rank}] barrier skipped: group has no all-peer UB_MEM mesh", flush=True)
        dist.destroy_process_group()
        return
    ws = torch.zeros(4096, dtype=torch.uint8, device='npu')
    win = _roce_window(group, ws)
    out = torch.full((3,), -1, dtype=torch.int64).npu()
    time.sleep(rank * 0.5)  # stagger launches: the barrier must block until every rank arrives
    barrier_kernel(win, out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [1, 2, 3], f"[rank {rank}] markers got {out.cpu().tolist()}"
    print(f"[rank {rank}] barrier ok", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_roce_barrier(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(barrier_worker, args=(nprocs,), nprocs=nprocs)


# --- channel data path ----------------------------------------------------------------


@pl.jit
def roce_write_read_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                          src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                          out: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    """Engine write into the successor's slot 0, then engine read of its seed row."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me), protocol=pld.Protocol.ROCE)
        ch.write(ch.remote_ptr(ws), src)
        ch.drain()
        ch.read(out, pl.addptr(ch.remote_ptr(ws), _READ_OFF))
        ch.drain()


def write_read_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    src = torch.full((1, _SHIFT_N), float(rank), dtype=torch.bfloat16).npu()
    out = torch.full((1, _SHIFT_N), -1.0, dtype=torch.bfloat16).npu()
    win = _roce_window(group, ws, src, out)
    _seed_row(ws, _READ_OFF, rank)
    _sync_host()

    roce_write_read_kernel[None, 1](win, ws, src, out)
    _sync_host()

    prev = (rank - 1) % nrank
    nxt = (rank + 1) % nrank
    got_write = _ws_row(ws, 0)
    assert torch.equal(got_write, _bf16_row(prev)), (
        f"[rank {rank}] ch.write slot got {got_write[0, :3].tolist()}..., expected rank {prev}'s data"
    )
    got_read = out.cpu()
    assert torch.equal(got_read, _bf16_row(nxt)), (
        f"[rank {rank}] ch.read got {got_read[0, :3].tolist()}..., expected rank {nxt}'s seed row"
    )
    got_seed = _ws_row(ws, _READ_OFF)
    assert torch.equal(got_seed, _bf16_row(rank)), (
        f"[rank {rank}] seed row got {got_seed[0, :3].tolist()}..., expected own data"
    )
    print(f"[rank {rank}] write_read ok (wrote rank {nxt}, read rank {nxt})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_roce_write_read(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(write_read_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit
def roce_bidir_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                     src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    """Two channels to two peers: successor slot 0 and predecessor slot 1."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        nxt = (me + 1) % nr
        prv = (me + nr - 1) % nr
        ch_next = pld.channel(win, _CH_UB_ADDR, index=_link_index(nxt, me), protocol=pld.Protocol.ROCE)
        ch_next.write(ch_next.remote_ptr(ws), src)
        ch_next.drain()
        ch_prev = pld.channel(win, _CH2_UB_ADDR, index=_link_index(prv, me), protocol=pld.Protocol.ROCE)
        ch_prev.write(pl.addptr(ch_prev.remote_ptr(ws), _SLOT_BYTES), src)
        ch_prev.drain()


def bidir_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    src = torch.full((1, _SHIFT_N), float(rank), dtype=torch.bfloat16).npu()
    win = _roce_window(group, ws, src)
    _sync_host()

    roce_bidir_kernel[None, 1](win, ws, src)
    _sync_host()

    prev = (rank - 1) % nrank
    nxt = (rank + 1) % nrank
    got_prev = _ws_row(ws, 0)
    assert torch.equal(got_prev, _bf16_row(prev)), (
        f"[rank {rank}] successor channel slot got {got_prev[0, :3].tolist()}..., expected rank {prev}'s data"
    )
    got_next = _ws_row(ws, _SLOT_BYTES)
    assert torch.equal(got_next, _bf16_row(nxt)), (
        f"[rank {rank}] predecessor channel slot got {got_next[0, :3].tolist()}..., expected rank {nxt}'s data"
    )
    print(f"[rank {rank}] bidir ok (slots 0/1 from ranks {prev}/{nxt})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_roce_bidir(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(bidir_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit
def roce_write_value_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8]):
    """Inline scalar writes: one int64 word per rank and one fp32 word per rank."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me), protocol=pld.Protocol.ROCE)
        base = ch.remote_ptr(ws)
        word_i64 = pl.make_ptr(pl.addptr(base, _WV_INT64_BASE + me * 8), pl.DT_INT64)
        ch.write(word_i64, me + 100)
        word_f32 = pl.make_ptr(pl.addptr(base, _WV_FP32_BASE + me * 4), pl.DT_FP32)
        ch.write(word_f32, 1.5)
        ch.drain()


def write_value_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    win = _roce_window(group, ws)
    _sync_host()

    roce_write_value_kernel[None, 1](win, ws)
    _sync_host()

    prev = (rank - 1) % nrank
    cpu = ws.cpu()
    words_i64 = cpu.view(torch.int64)
    exp_i64 = [0] * nrank
    exp_i64[prev] = prev + 100
    got_i64 = words_i64[:nrank].tolist()
    assert got_i64 == exp_i64, f"[rank {rank}] int64 slots got {got_i64}, expected {exp_i64}"
    words_f32 = cpu.view(torch.float32)
    base = _WV_FP32_BASE // 4
    exp_f32 = [0.0] * nrank
    exp_f32[prev] = 1.5
    got_f32 = words_f32[base:base + nrank].tolist()
    assert got_f32 == exp_f32, f"[rank {rank}] fp32 slots got {got_f32}, expected {exp_f32}"
    print(f"[rank {rank}] write_value ok (int64 {got_i64}, fp32 {got_f32})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_roce_write_value(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(write_value_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit
def roce_atomic_kernel(win: pld.Window, tgt: pl.Tensor[[8], pl.DT_INT64],
                      fetch_add: pl.Tensor[[1], pl.DT_INT64],
                      fetch_cas: pl.Tensor[[1], pl.DT_INT64],
                      fetch_fail: pl.Tensor[[1], pl.DT_INT64]):
    """64-bit fetch-add, a successful CAS and a failing CAS into the successor."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me), protocol=pld.Protocol.ROCE)
        rptr = ch.remote_ptr(tgt)
        ch.atomic_fetch_add(rptr, fetch_add, 1)
        ch.drain()
        ch.atomic_cas(pl.addptr(rptr, 1), fetch_cas, 0, me + 100)
        ch.drain()
        ch.atomic_cas(pl.addptr(rptr, 2), fetch_fail, 0xDEAD, 123)
        ch.drain()


def atomic_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    tgt = torch.zeros(8, dtype=torch.int64, device='npu')
    fetch_add_buf = torch.full((4,), -1, dtype=torch.int64, device='npu')  # 32-byte region minimum
    fetch_cas_buf = torch.full((4,), -1, dtype=torch.int64, device='npu')
    fetch_fail_buf = torch.full((4,), -1, dtype=torch.int64, device='npu')
    fetch_add = fetch_add_buf[:1]
    fetch_cas = fetch_cas_buf[:1]
    fetch_fail = fetch_fail_buf[:1]
    win = _roce_window(group, tgt, fetch_add_buf, fetch_cas_buf, fetch_fail_buf)
    _sync_host()

    roce_atomic_kernel[None, 1](win, tgt, fetch_add, fetch_cas, fetch_fail)
    _sync_host()

    prev = (rank - 1) % nrank
    words = tgt.cpu().tolist()
    assert words[0] == 1, f"[rank {rank}] fetch-add word got {words[0]}, expected 1"
    assert words[1] == prev + 100, f"[rank {rank}] cas word got {words[1]}, expected {prev + 100}"
    assert words[2] == 0, f"[rank {rank}] failing cas wrote {words[2]}"
    assert words[3:] == [0] * 5, f"[rank {rank}] stray atomic words: {words[3:]}"
    assert fetch_add.cpu().item() == 0, f"[rank {rank}] fetch_add got {fetch_add.cpu().item()}, expected 0"
    assert fetch_cas.cpu().item() == 0, f"[rank {rank}] fetch_cas got {fetch_cas.cpu().item()}, expected 0"
    assert fetch_fail.cpu().item() == 0, f"[rank {rank}] fetch_fail got {fetch_fail.cpu().item()}, expected 0"
    print(f"[rank {rank}] atomic64 ok (add 1, cas {prev + 100}, fail unchanged)", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_roce_atomic64(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(atomic_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit
def roce_atomic_race_kernel(win: pld.Window, tgt: pl.Tensor[[8], pl.DT_INT64],
                           fetch: pl.Tensor[[1], pl.DT_INT64]):
    """Every rank after 0 races one target word; a probe CAS reveals the winner."""
    with pl.section_vector():
        me = win.rank()
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(0 if me != 0 else 1, me),
                         protocol=pld.Protocol.ROCE)
        rptr = ch.remote_ptr(tgt)
        ch.atomic_fetch_add(rptr, fetch, 1)
        ch.drain()
        ch.atomic_cas(pl.addptr(rptr, 1), fetch, 99, me + 100)
        ch.drain()
        ch.atomic_cas(pl.addptr(rptr, 1), fetch, me + 100, 0)
        ch.drain()


def atomic_race_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    tgt = torch.zeros(8, dtype=torch.int64, device='npu')
    tgt[1] = 99
    fetch_buf = torch.full((4,), -1, dtype=torch.int64, device='npu')
    fetch = fetch_buf[:1]
    win = _roce_window(group, tgt, fetch_buf)
    _sync_host()

    roce_atomic_race_kernel[None, 1](win, tgt, fetch)
    _sync_host()

    me = rank
    # The probe CAS succeeded iff this rank won the race: fetch == our desired value.
    probe = fetch.cpu()[0].item()
    won = probe == me + 100
    probe_t = torch.tensor([probe], dtype=torch.int64, device='npu')
    gathered = [torch.zeros(1, dtype=torch.int64, device='npu') for _ in range(nrank)]
    dist.all_gather(gathered, probe_t)
    probes = [g.cpu()[0].item() for g in gathered]
    if me == 0:
        winners = [r for r in range(1, nrank) if probes[r] == r + 100]
        assert len(winners) == 1, (
            f"[rank {me}] atomic_cas race winners {winners} (probes {probes}) — exactly one expected"
        )
        assert probes[0] == 100, f"[rank {me}] rank 0 must win its CAS, probe {probes[0]}"
    # Word 0: one add per other rank on rank 0, one on rank 1 (rank 0), zero elsewhere.
    # Word 1: reset to 0 by the winner's probe on ranks 0 and 1; ranks 2..n stay at 99.
    expected_faa = nrank - 1 if me == 0 else (1 if me == 1 else 0)
    assert tgt.cpu()[0].item() == expected_faa, (
        f"[rank {me}] word 0 got {tgt.cpu()[0].item()}, expected {expected_faa}"
    )
    expected_word1 = 0 if me in (0, 1) else 99
    assert tgt.cpu()[1].item() == expected_word1, (
        f"[rank {me}] word 1 got {tgt.cpu()[1].item()}, expected {expected_word1}"
    )
    print(f"[rank {me}] atomic_race ok (probe {probe}, won={won})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_roce_atomic_race(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(atomic_race_worker, args=(nprocs,), nprocs=nprocs)


# --- submit / drain / cursors ---------------------------------------------------------


@pl.jit
def roce_try_drain_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                         src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    """Stage a write, publish it, and wait for the ticket with non-blocking try_drain."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me), protocol=pld.Protocol.ROCE)
        ch.write(ch.remote_ptr(ws), src, submit=False)
        ticket = ch.submit()
        while True:
            if ch.try_drain() == ticket:
                break
            pl.system.nop(200)


def try_drain_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    src = torch.full((1, _SHIFT_N), float(rank), dtype=torch.bfloat16).npu()
    win = _roce_window(group, ws, src)
    _sync_host()

    roce_try_drain_kernel[None, 1](win, ws, src)
    _sync_host()

    prev = (rank - 1) % nrank
    got = _ws_row(ws, 0)
    assert torch.equal(got, _bf16_row(prev)), (
        f"[rank {rank}] try_drain got {got[0, :3].tolist()}..., expected rank {prev}'s data"
    )
    print(f"[rank {rank}] try_drain ok", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_roce_try_drain(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(try_drain_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit
def roce_channel_cursors_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                               src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                               out: pl.Tensor[[_ST_MAX_RANKS * _CURSOR_SLOTS], pl.DT_INT32]):
    """Check cursors, positioned submits, targeted drains and a BufferChannel ticket."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index((me + 1) % nr, me), protocol=pld.Protocol.ROCE)
        base = me * _CURSOR_SLOTS
        out[base + 0] = ch.sq_depth()
        out[base + 1] = ch.cq_depth()
        out[base + 2] = ch.submit()  # plain doorbell returns the current CQ PI
        pi0 = ch.sq_pi()
        cpi0 = ch.cq_pi()
        out[base + 3] = pi0
        out[base + 4] = cpi0
        ch.write(ch.remote_ptr(ws), src)
        pi1 = ch.sq_pi()
        cpi1 = ch.cq_pi()
        out[base + 5] = pi1
        out[base + 6] = cpi1
        out[base + 7] = ch.submit(num_wqebb=0, num_cqe=0)  # positioned no-op keeps the CQ PI
        ch.drain(target=cpi1)
        ch.drain(target=cpi0)  # earlier target reached by a later drain returns at once
        ch.drain()
        ch.drain(timeout=0)  # already complete: must return, not trap
        out[base + 8] = ch.sq_ci()
        out[base + 9] = ch.cq_ci()

        # A deferred write is published by the positioned no-op doorbell.
        ch.write(ch.remote_ptr(ws), src, submit=False)
        out[base + 10] = ch.submit(num_wqebb=0, num_cqe=0)
        ch.drain(target=ch.cq_pi())
        out[base + 11] = ch.sq_ci()
        out[base + 12] = ch.cq_ci()

        # BufferChannel submit() returns the ticket that names the published batch.
        bch = pld.buffer_channel(ch, _BCH_UB_ADDR, _BCH_BYTES)
        bch.write(ch.remote_ptr(ws), src)
        bch_ticket = bch.submit()
        out[base + 13] = bch_ticket
        bch.drain(target=bch_ticket)
        out[base + 14] = ch.sq_ci()
        out[base + 15] = ch.cq_ci()
        out[base + 16] = ch.try_drain()  # empty queue: no progress


def channel_cursors_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    src = torch.full((1, _SHIFT_N), float(rank), dtype=torch.bfloat16).npu()
    out = torch.full((_ST_MAX_RANKS * _CURSOR_SLOTS,), -1, dtype=torch.int32).npu()
    win = _roce_window(group, ws, src)
    _sync_host()

    roce_channel_cursors_kernel[None, 1](win, ws, src, out)
    _sync_host()

    got = out.cpu()
    base = rank * _CURSOR_SLOTS
    (sd, cd, submit_target, pi0, cpi0, pi1, cpi1, positioned_target, sq_ci_1, cq_ci_1,
     deferred_target, sq_ci_2, cq_ci_2, bch_ticket, sq_ci_3, cq_ci_3, empty_ci) = \
        got[base:base + 17].tolist()
    assert sd > 0 and cd > 0, f"[rank {rank}] depths: sq {sd}, cq {cd}"
    assert submit_target == cpi0, f"[rank {rank}] submit() returned {submit_target}, cq_pi {cpi0}"
    assert pi1 == pi0 + 1, f"[rank {rank}] sq_pi {pi0} -> {pi1} after one write"
    assert cpi1 == cpi0 + 1, f"[rank {rank}] cq_pi {cpi0} -> {cpi1} after one write"
    assert positioned_target == cpi1, (
        f"[rank {rank}] positioned submit returned {positioned_target}, cq_pi {cpi1}"
    )
    assert sq_ci_1 == pi1, f"[rank {rank}] sq_ci {sq_ci_1} != sq_pi {pi1} after drain"
    assert cq_ci_1 == cpi1, f"[rank {rank}] cq_ci {cq_ci_1} != cq_pi {cpi1} after drain"
    assert deferred_target == cpi1 + 1, (
        f"[rank {rank}] deferred submit returned {deferred_target}, expected {cpi1 + 1}"
    )
    assert (sq_ci_2, cq_ci_2) == (pi1 + 1, cpi1 + 1), (
        f"[rank {rank}] cursors after deferred write ({sq_ci_2}, {cq_ci_2}), expected ({pi1 + 1}, {cpi1 + 1})"
    )
    assert bch_ticket == cpi1 + 2, f"[rank {rank}] bch ticket {bch_ticket}, expected {cpi1 + 2}"
    assert (sq_ci_3, cq_ci_3) == (pi1 + 2, cpi1 + 2), (
        f"[rank {rank}] cursors after bch ({sq_ci_3}, {cq_ci_3}), expected ({pi1 + 2}, {cpi1 + 2})"
    )
    assert empty_ci == cpi1 + 2, f"[rank {rank}] empty try_drain returned {empty_ci}, expected {cpi1 + 2}"
    print(f"[rank {rank}] channel_cursors ok (sq {sd}, cq {cd}, pi {pi0}->{pi1})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_roce_channel_cursors(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(channel_cursors_worker, args=(nprocs,), nprocs=nprocs)


# --- buffer channel (staged batches) --------------------------------------------------


@pl.jit
def roce_buffer_channel_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                              src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                              out: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    """Two staged batches: six appends published once, then a staged read."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me), protocol=pld.Protocol.ROCE)
        base = ch.remote_ptr(ws)
        bch = pld.buffer_channel(ch, _BCH_UB_ADDR, _BCH_BYTES)
        for k in pl.range(_BCH_BATCH):
            bch.write(pl.addptr(base, k * _SLOT_BYTES), src)
        bch.submit()
        bch.drain()
        bch.read(out, pl.addptr(base, _BCH_READ_OFF))
        bch.submit()
        bch.drain()


def buffer_channel_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    src = torch.full((1, _SHIFT_N), float(rank), dtype=torch.bfloat16).npu()
    out = torch.full((1, _SHIFT_N), -1.0, dtype=torch.bfloat16).npu()
    win = _roce_window(group, ws, src, out)
    _seed_row(ws, _BCH_READ_OFF, rank)
    _sync_host()

    roce_buffer_channel_kernel[None, 1](win, ws, src, out)
    _sync_host()

    prev = (rank - 1) % nrank
    nxt = (rank + 1) % nrank
    expected_slot = _bf16_row(prev)
    for k in range(_BCH_BATCH):
        got = _ws_row(ws, k * _SLOT_BYTES)
        assert torch.equal(got, expected_slot), (
            f"[rank {rank}] bch write slot {k} got {got[0, :3].tolist()}..., expected rank {prev}'s data"
        )
    zero_row = torch.zeros((1, _SHIFT_N), dtype=torch.bfloat16)
    for s in (6, 7):
        got_gap = _ws_row(ws, s * _SLOT_BYTES)
        assert torch.equal(got_gap, zero_row), (
            f"[rank {rank}] bch gap slot {s} unexpectedly written: {got_gap[0, :3].tolist()}"
        )
    got_read = out.cpu()
    assert torch.equal(got_read, _bf16_row(nxt)), (
        f"[rank {rank}] bch read got {got_read[0, :3].tolist()}..., expected rank {nxt}'s seed row"
    )
    got_seed = _ws_row(ws, _BCH_READ_OFF)
    assert torch.equal(got_seed, _bf16_row(rank)), (
        f"[rank {rank}] bch seed row got {got_seed[0, :3].tolist()}..., expected own data"
    )
    print(f"[rank {rank}] buffer_channel write/read ok (prev {prev}, next {nxt})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_roce_buffer_channel(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(buffer_channel_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit
def roce_buffer_channel_values_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                                     fetch_add: pl.Tensor[[1], pl.DT_INT64],
                                     fetch_cas: pl.Tensor[[1], pl.DT_INT64]):
    """Stage three inline scalars plus 64-bit FAA/CAS into one batch (one CQE)."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me), protocol=pld.Protocol.ROCE)
        base = ch.remote_ptr(ws)
        bch = pld.buffer_channel(ch, _BCH_UB_ADDR, _BCH_BYTES)
        for k in pl.range(3):
            bch.write(pl.make_ptr(pl.addptr(base, k * 8), pl.DT_INT64), k + 1)
        bch.atomic_fetch_add(pl.make_ptr(pl.addptr(base, 32), pl.DT_INT64), fetch_add, 10)
        bch.atomic_cas(pl.make_ptr(pl.addptr(base, 40), pl.DT_INT64), fetch_cas, 0, 7)
        bch.submit()
        bch.drain()


def buffer_channel_values_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    fetch_add_buf = torch.full((4,), -1, dtype=torch.int64, device='npu')
    fetch_cas_buf = torch.full((4,), -1, dtype=torch.int64, device='npu')
    fetch_add = fetch_add_buf[:1]
    fetch_cas = fetch_cas_buf[:1]
    win = _roce_window(group, ws, fetch_add_buf, fetch_cas_buf)
    _sync_host()

    roce_buffer_channel_values_kernel[None, 1](win, ws, fetch_add, fetch_cas)
    _sync_host()

    words = ws.cpu().view(torch.int64)
    assert words[0:3].tolist() == [1, 2, 3], (
        f"[rank {rank}] bch scalar slots got {words[0:3].tolist()}, expected [1, 2, 3]"
    )
    assert words[3].item() == 0, f"[rank {rank}] bch scalar gap word got {words[3].item()}, expected 0"
    assert words[4].item() == 10, f"[rank {rank}] bch fetch-add word got {words[4].item()}, expected 10"
    assert words[5].item() == 7, f"[rank {rank}] bch cas word got {words[5].item()}, expected 7"
    assert words[6].item() == 0, f"[rank {rank}] bch stray word got {words[6].item()}, expected 0"
    assert fetch_add.cpu().item() == 0, f"[rank {rank}] bch fetch_add got {fetch_add.cpu().item()}, expected 0"
    assert fetch_cas.cpu().item() == 0, f"[rank {rank}] bch fetch_cas got {fetch_cas.cpu().item()}, expected 0"
    print(f"[rank {rank}] buffer_channel values ok (scalars 1/2/3, add 10, cas 7)", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_roce_buffer_channel_values(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(buffer_channel_values_worker, args=(nprocs,), nprocs=nprocs)


# --- shared-channel lock, deferred posts and staged atomics ---------------------------


@pl.jit
def roce_channel_lock_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                            src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    """Every AIV of the rank writes one slot of the successor's window under the lock."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        aiv = pl.get_block_idx()
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me), protocol=pld.Protocol.ROCE)
        ch.lock()
        ch.write(pl.addptr(ch.remote_ptr(ws), aiv * _SLOT_BYTES), src, submit=False)
        ch.submit()
        ch.drain()
        ch.unlock()


def channel_lock_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    src = torch.full((1, _SHIFT_N), float(rank), dtype=torch.bfloat16).npu()
    win = _roce_window(group, ws, src)
    _sync_host()

    roce_channel_lock_kernel[None, 4](win, ws, src)
    _sync_host()

    prev = (rank - 1) % nrank
    expected = _bf16_row(prev)
    for aiv in range(4):
        got = _ws_row(ws, aiv * _SLOT_BYTES)
        assert torch.equal(got, expected), (
            f"[rank {rank}] lock slot {aiv} got {got[0, :3].tolist()}..., expected rank {prev}'s data"
        )
    print(f"[rank {rank}] channel_lock ok (4 AIVs)", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_roce_channel_lock(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(channel_lock_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit
def roce_deferred_wrap_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8]):
    """Deferred inline writes: capacity pressure publishes, then submit drains the rest."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me), protocol=pld.Protocol.ROCE)
        dst = pl.make_ptr(pl.addptr(ch.remote_ptr(ws), me * 8), pl.DT_INT64)
        for _ in pl.range(_ROCE_DEFERRED_WRITES):
            ch.write(dst, me + 1, submit=False)
        ch.submit()
        ch.drain()


def deferred_wrap_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    win = _roce_window(group, ws)
    _sync_host()

    roce_deferred_wrap_kernel[None, 1](win, ws)
    _sync_host()

    prev = (rank - 1) % nrank
    exp = [0] * nrank
    exp[prev] = prev + 1
    got = ws.cpu().view(torch.int64)[:nrank].tolist()
    assert got == exp, f"[rank {rank}] deferred wrap words got {got}, expected {exp}"
    print(f"[rank {rank}] deferred_wrap ok ({_ROCE_DEFERRED_WRITES} deferred posts)", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_roce_deferred_wrap(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(deferred_wrap_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit
def roce_atomic_faa_loop_kernel(win: pld.Window, tgt: pl.Tensor[[8], pl.DT_INT64],
                               fetch: pl.Tensor[[1], pl.DT_INT64]):
    """Staged fetch-add loop on the successor's word 2: pressure publish and SQ wrap."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me), protocol=pld.Protocol.ROCE)
        word2 = pl.addptr(ch.remote_ptr(tgt), 2)
        for _ in pl.range(_ROCE_FAA_ITERS):
            ch.atomic_fetch_add(word2, fetch, 1, submit=False)
        ch.submit()
        ch.drain()


def atomic_faa_loop_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    tgt = torch.zeros(8, dtype=torch.int64, device='npu')
    fetch_buf = torch.full((4,), -1, dtype=torch.int64, device='npu')
    fetch = fetch_buf[:1]
    win = _roce_window(group, tgt, fetch_buf)
    _sync_host()

    roce_atomic_faa_loop_kernel[None, 1](win, tgt, fetch)
    _sync_host()

    words = tgt.cpu().tolist()
    assert words[2] == _ROCE_FAA_ITERS, (
        f"[rank {rank}] word 2 got {words[2]}, expected {_ROCE_FAA_ITERS}"
    )
    assert all(w == 0 for i, w in enumerate(words) if i != 2), (
        f"[rank {rank}] stray atomic words: {words}"
    )
    got_fetch = fetch.cpu().item()
    assert 0 <= got_fetch < _ROCE_FAA_ITERS, (
        f"[rank {rank}] final fetch {got_fetch}, expected a previous value in [0, {_ROCE_FAA_ITERS})"
    )
    print(f"[rank {rank}] atomic_faa_loop ok (word2 {words[2]}, fetch {got_fetch})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_roce_atomic_faa_loop(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(atomic_faa_loop_worker, args=(nprocs,), nprocs=nprocs)


# --- explicit link-plan index ---------------------------------------------------------


@pl.jit
def roce_explicit_index_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                              src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                              index: pl.DT_INT64):
    with pl.section_vector():
        ch = pld.channel(win, _CH_UB_ADDR, index=index, protocol=pld.Protocol.ROCE)
        ch.write(ch.remote_ptr(ws), src)
        ch.drain()


def explicit_plan_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    topo = pld.get_topology(group)
    # Reversed peer order: channel index differs from the ascending default plan.
    plan = []
    index_of = {}
    for index, peer in enumerate(reversed([p for p in range(nrank) if p != topo.rank])):
        links = topo.get_links(peer, protocol=pld.CommProtocol.ROCE)
        assert links, f"[rank {rank}] peer {peer} has no ROCE link:\n{topo}"
        plan.append([links[0]])
        index_of[peer] = index
    pld.validate_links(group, plan)

    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    src = torch.full((1, _SHIFT_N), float(rank), dtype=torch.bfloat16).npu()
    win = pld.create_window(group, memories=[(ws, _PROTOCOL), (src, _PROTOCOL)], links=plan)
    peer = (rank + 1) % nrank
    roce_explicit_index_kernel[None, 1](win, ws, src, index_of[peer])
    _sync_host()

    prev = (rank - 1) % nrank
    got = _ws_row(ws, 0)
    assert torch.equal(got, _bf16_row(prev)), (
        f"[rank {rank}] explicit index {index_of[peer]} wrote {got[0, :3].tolist()}..., "
        f"expected rank {prev}'s data"
    )
    print(f"[rank {rank}] explicit link plan index {index_of[peer]} ok", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_roce_explicit_link_plan(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(explicit_plan_worker, args=(nprocs,), nprocs=nprocs)


if __name__ == '__main__':
    test_roce_probe()
    test_roce_barrier()
    test_roce_write_read()
    test_roce_bidir()
    test_roce_write_value()
    test_roce_atomic64()
    test_roce_atomic_race()
    test_roce_try_drain()
    test_roce_channel_cursors()
    test_roce_buffer_channel()
    test_roce_buffer_channel_values()
    test_roce_channel_lock()
    test_roce_deferred_wrap()
    test_roce_atomic_faa_loop()
    test_roce_explicit_link_plan()
