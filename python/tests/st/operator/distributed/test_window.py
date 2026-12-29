#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.
# You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import os
import time

import pypto_pro.language as pl
import pypto_pro.language.distribute as pld
import pytest
import torch
import torch.distributed as dist

_WS_BYTES = 1 << 20  # payload region registered for the remote-transfer tests
_PROTOCOL = pld.Protocol.UB_MEM | pld.Protocol.URMA  # the workspace is used by both tiers
_ST_MAX_RANKS = 4  # world size of the distributed ST launches; sizes static readback buffers
_SUB_GROUP_RANKS = [1, 3]  # sub-group of the sub-group tests: global ranks 1/3 are window ranks 0/1


def init_dist(rank, nrank, group_ranks=None):
    ip = os.getenv('MASTER_ADDR', '127.0.0.1')
    port = int(os.getenv('MASTER_PORT', '8361'))
    dist.init_process_group(backend='hccl', init_method=f'tcp://{ip}:{port}', world_size=nrank, rank=rank)
    if group_ranks is None:
        return dist.distributed_c10d._get_default_group()
    # Every rank must call new_group in the same order; ranks outside get GroupMember.NON_GROUP_MEMBER.
    return dist.new_group(backend='hccl', ranks=group_ranks)


def _default_links(group, protocol=pld.CommProtocol.UB_CTP):
    """One link per peer in ascending rank order for ``protocol``."""
    topo = pld.get_topology(group)
    plan = []
    for peer in range(topo.rank_size):
        if peer == topo.rank:
            continue
        links = topo.get_links(peer, protocol=protocol)
        assert links, f"[rank {topo.rank}] peer {peer} has no {protocol.name} link:\n{topo}"
        plan.append([links[0]])
    return plan


def _link_index(peer, me):
    """Channel index of ``peer`` in the ascending per-peer link plan."""
    return peer if peer < me else peer - 1


def worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    win = pld.create_window(group)
    print(str(win), flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_create_window(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(worker, args=(nprocs,), nprocs=nprocs)


@pl.jit
def probe(win: pld.Window, out: pl.Tensor[[2], pl.DT_INT64]):
    with pl.section_vector():
        if pl.get_block_idx() == 0:  # one writer / one printf line per rank
            pl.printf("rank %d / %d\n", win.rank(), win.nrank())
            out[0] = win.rank()
            out[1] = win.nrank()


def probe_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(4096, dtype=torch.uint8, device='npu')
    win = pld.create_window(group, memories=[(ws, _PROTOCOL)], links=_default_links(group))
    # Fill on CPU + H2D copy: some CANN installs miss the NPU Fill operator package
    # (EZ1013 on aclnnInplaceFillScalar), which is unrelated to the code under test.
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
def test_window_probe(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(probe_worker, args=(nprocs,), nprocs=nprocs)


def layer_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)

    # Explicit layer: take the first id get_topology reports (0 = intra-server mesh).
    topo = pld.get_topology(group)
    layer = topo.layers[0].id
    # Layer selection happens inside create_window (at connect), not at creation.
    win = pld.create_window(group, name="layer_probe", layer=layer)
    assert f"layer {layer}" in str(win), f"[rank {rank}] window not built on layer {layer}:\n{win}"

    out = torch.full((2,), -1, dtype=torch.int64).npu()
    probe(win, out)
    torch.npu.synchronize()
    expect = [win.rank(), win.nrank()]
    assert out.cpu().tolist() == expect, f"[rank {rank}] probe got {out.cpu().tolist()}, expected {expect}"
    print(f"[rank {rank}] explicit layer ok: layer {layer}", flush=True)
    win.close()

    # A layer outside the rank graph must be rejected on every rank.
    try:
        win = pld.create_window(group, layer=9999)
        raise AssertionError(f"[rank {rank}] invalid layer 9999 accepted")
    except RuntimeError as e:
        assert "not in rank graph" in str(e), f"[rank {rank}] unexpected error: {e}"
    print(f"[rank {rank}] invalid layer rejected", flush=True)

    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_create_window_layer(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(layer_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit
def barrier_kernel(win: pld.Window, out: pl.Tensor[[3], pl.DT_INT64]):
    with pl.section_vector():
        # Unguarded: the SPMD contract requires every AIV of the launch to reach the barrier.
        pld.barrier(win)
        if pl.get_block_idx() == 0:
            out[0] = 1
        pld.barrier(win)
        if pl.get_block_idx() == 0:
            out[1] = 2
        pld.barrier(win, flush_store=False)  # no store flush before the arrivals
        if pl.get_block_idx() == 0:
            out[2] = 3


def barrier_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    win = pld.create_window(group)
    out = torch.full((3,), -1, dtype=torch.int64).npu()

    time.sleep(rank * 0.5)  # stagger launches: the barrier must block until the last rank arrives

    barrier_kernel(win, out)
    torch.npu.synchronize()

    assert out.cpu().tolist() == [1, 2, 3], f"[rank {rank}] markers got {out.cpu().tolist()}"
    # The three markers land only after every rank's arrival exchange completed; the
    # barrier region is framework-owned and has no host handle.
    print(f"[rank {rank}] barrier ok", flush=True)

    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_window_barrier(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(barrier_worker, args=(nprocs,), nprocs=nprocs)


_BARRIER_ROUNDS = 16


@pl.jit
def barrier_rounds_kernel(
    win: pld.Window,
    counter: pl.Tensor[[8], pl.DT_INT32],  # 32B minimum region; only element 0 is used
    out: pl.Tensor[[_BARRIER_ROUNDS], pl.DT_INT32],
):
    with pl.section_vector():
        nrank = win.nrank()
        num_aivs = pl.get_block_num()

        for r in pl.range(_BARRIER_ROUNDS):
            pld.barrier(win)
            for peer in pl.range(nrank):
                remote = pld.remote_tensor(win, counter, peer)
                pl.atomic_add(remote, 0, 1)

            pld.barrier(win)
            if pl.get_block_idx() == 0:
                actual = pl.atomic_load(counter, 0)
                expected = (r + 1) * nrank * num_aivs
                out[r] = actual - expected


def barrier_rounds_worker(rank, nrank, block_dim=None):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    counter = torch.zeros(8, dtype=torch.int32, device='npu')
    # UB_MEM only: the barrier atomics need a direct peer mapping, not a URMA jetty.
    win = pld.create_window(group, memories=[(counter, pld.Protocol.UB_MEM)])
    out = torch.full((_BARRIER_ROUNDS,), -1, dtype=torch.int32).npu()

    if block_dim is None:
        barrier_rounds_kernel(win, counter, out)
    else:
        barrier_rounds_kernel[None, block_dim](win, counter, out)
    torch.npu.synchronize()

    got = out.cpu()
    bad = torch.nonzero(got != 0, as_tuple=False).view(-1).tolist()
    assert not bad, f"[rank {rank}] barrier arrival deltas not zero at rounds {bad}: {got.tolist()}"
    print(f"[rank {rank}] barrier rounds ok ({_BARRIER_ROUNDS} rounds x {nrank} ranks)", flush=True)

    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_window_barrier_rounds(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(barrier_rounds_worker, args=(nprocs,), nprocs=nprocs)


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_window_barrier_rounds_single_aiv(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(barrier_rounds_worker, args=(nprocs, 1), nprocs=nprocs)


_SHIFT_N = 1024
_SHIFT_DTYPE = pl.DT_BF16


@pl.jit
def shift_load_right(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                     src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                     out: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _SHIFT_N], dtype=_SHIFT_DTYPE, target_memory=pl.MemorySpace.Vec)
        t = pl.make_tile(tile_type, addr=0)
        t2 = pl.make_tile(tile_type, addr=_SHIFT_N * 2)
        pl.load(t, src, [0, 0])
        me = win.rank()
        nr = win.nrank()
        put_view = pl.make_tensor(
            pld.remote_ptr(win, ws, (me + 1) % nr), [1, _SHIFT_N], dtype=_SHIFT_DTYPE)
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=2)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=2)
        pl.store(put_view, t, [0, 0])  # push my tile into the NEXT rank's window
        pld.barrier(win)  # flushes MTE3 (the store) before the arrivals; all pushes land before any pull
        local_view = pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _SHIFT_N], dtype=_SHIFT_DTYPE)
        pl.load(t2, local_view, [0, 0])  # my own window now holds the PREVIOUS rank's push
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=3)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=3)
        pl.store(out, t2, [0, 0])


# Left shift on the auto-mutex path: tile groups + get_buf/rls_buf hardware ordering, no
# manual sync_src/sync_dst — the cross-rank counterpart of local_roundtrip_mutex.
@pl.jit(auto_mutex=True)
def shift_load_left(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                    src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                    out: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _SHIFT_N], dtype=_SHIFT_DTYPE, target_memory=pl.MemorySpace.Vec)
        tg_a = pl.make_tile_group(type=tile_type, addrs=0, mutex_ids=[0])
        tg_b = pl.make_tile_group(type=tile_type, addrs=_SHIFT_N * 2, mutex_ids=[1])
        t = tg_a.current()
        t2 = tg_b.current()
        pl.load(t, src, [0, 0])
        me = win.rank()
        nr = win.nrank()
        put_view = pl.make_tensor(
            pld.remote_ptr(win, ws, (me + nr - 1) % nr), [1, _SHIFT_N], dtype=_SHIFT_DTYPE)
        pl.store(put_view, t, [0, 0])  # push my tile into the PREVIOUS rank's window
        pld.barrier(win)
        local_view = pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _SHIFT_N], dtype=_SHIFT_DTYPE)
        pl.load(t2, local_view, [0, 0])  # my own window now holds the NEXT rank's push
        pl.store(out, t2, [0, 0])


_SIG_SLOTS = 16  # 64-bit signal words per rank; slot index is free-form


def _wait_equal(tensor, offset, val, timeout):
    t0 = pl.get_cycle()
    while True:
        if pl.atomic_load(tensor, offset) == val:
            break
        pl.system.nop(200)
        if pl.get_cycle() - t0 >= timeout:
            pl.trap()


def _signal_tensor():
    """User-registered signal buffer: 64-bit words, one slot per sender/peer."""
    return torch.zeros(_SIG_SLOTS, dtype=torch.int64, device='npu')


def _shift_setup(rank, nrank, *, with_signal=False, group_ranks=None):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank, group_ranks)
    if group is dist.GroupMember.NON_GROUP_MEMBER:
        # Outside the sub-group: only took part in new_group. Rank 0 hosts the rendezvous store,
        # so stay alive on the world barrier until the members reach their closing barrier.
        dist.barrier()
        dist.destroy_process_group()
        return None
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    sig = _signal_tensor() if with_signal else None
    memories = [(ws, _PROTOCOL)] + ([(sig, _PROTOCOL)] if with_signal else [])
    win = pld.create_window(group, memories=memories, links=_default_links(group))
    if group_ranks is not None:
        # The window must run on group ranks: global 1/3 -> window rank 0/1.
        assert dist.get_global_rank(group, win.rank()) == rank, (
            f"[rank {rank}] window rank {win.rank()} does not map back to this global rank"
        )
        assert win.nrank() == len(group_ranks), (
            f"[rank {rank}] window nrank {win.nrank()} != {len(group_ranks)}"
        )
    src = torch.full((1, _SHIFT_N), float(rank), dtype=torch.bfloat16).npu()
    out = torch.zeros((1, _SHIFT_N), dtype=torch.bfloat16).npu()
    if with_signal:
        return win, ws, sig, src, out
    return win, ws, src, out


@pl.jit(auto_mutex=True)
def local_roundtrip_mutex(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                          src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                          out: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _SHIFT_N], dtype=_SHIFT_DTYPE, target_memory=pl.MemorySpace.Vec)
        tg_a = pl.make_tile_group(type=tile_type, addrs=0, mutex_ids=[0])
        tg_b = pl.make_tile_group(type=tile_type, addrs=_SHIFT_N * 2, mutex_ids=[1])
        t = tg_a.current()
        t2 = tg_b.current()
        pl.load(t, src, [0, 0])
        me = win.rank()
        local_view = pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _SHIFT_N], dtype=_SHIFT_DTYPE)
        pl.store(local_view, t, [0, 0])  # peer == own rank: local GM copy through the window
        pld.barrier(win)
        pl.load(t2, local_view, [0, 0])
        pl.store(out, t2, [0, 0])


def local_roundtrip_mutex_worker(rank, nrank):
    win, ws, src, out = _shift_setup(rank, nrank)
    local_roundtrip_mutex(win, ws, src, out)
    torch.npu.synchronize()
    expected = torch.full((1, _SHIFT_N), float(rank), dtype=torch.bfloat16)
    assert torch.equal(out.cpu(), expected), (
        f"[rank {rank}] local_roundtrip_mutex got {out.cpu()[0, :3].tolist()}..., expected own data"
    )
    print(f"[rank {rank}] local_roundtrip_mutex ok", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_local_roundtrip(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(local_roundtrip_mutex_worker, args=(nprocs,), nprocs=nprocs)


def shift_right_worker(rank, nrank):
    win, ws, src, out = _shift_setup(rank, nrank)
    shift_load_right(win, ws, src, out)
    torch.npu.synchronize()
    expected = torch.full((1, _SHIFT_N), float((rank - 1) % nrank), dtype=torch.bfloat16)
    assert torch.equal(out.cpu(), expected), (
        f"[rank {rank}] shift_load_right got {out.cpu()[0, :3].tolist()}..., "
        f"expected rank {(rank - 1) % nrank}'s data"
    )
    print(f"[rank {rank}] shift_load_right ok", flush=True)
    win.close()
    dist.destroy_process_group()


def shift_left_worker(rank, nrank):
    win, ws, src, out = _shift_setup(rank, nrank)
    shift_load_left(win, ws, src, out)
    torch.npu.synchronize()
    expected = torch.full((1, _SHIFT_N), float((rank + 1) % nrank), dtype=torch.bfloat16)
    assert torch.equal(out.cpu(), expected), (
        f"[rank {rank}] shift_load_left got {out.cpu()[0, :3].tolist()}..., "
        f"expected rank {(rank + 1) % nrank}'s data"
    )
    print(f"[rank {rank}] shift_load_left ok", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_shift_load_right(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(shift_right_worker, args=(nprocs,), nprocs=nprocs)


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_shift_load_left(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(shift_left_worker, args=(nprocs,), nprocs=nprocs)


_WAIT_TIMEOUT = (1 << 31) - 1
_CH_UB_ADDR = 0x2000  # channel UB scratch (>= 256 B); tiles live below 0x1000 in these kernels


@pl.jit(auto_mutex=True)
def shift_load_right_urma(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                          src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                          out: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _SHIFT_N], dtype=_SHIFT_DTYPE, target_memory=pl.MemorySpace.Vec)
        tg = pl.make_tile_group(type=tile_type, addrs=_SHIFT_N * 2, mutex_ids=[0])
        t2 = tg.current()
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me))  # rides the peer's jetty
        ch.write(ch.remote_ptr(ws), src, submit=False)  # stage the WQE on the peer jetty
        ch.submit()                      # doorbell: publish the staged WQE
        ch.drain()                       # engine completion (visible remotely)
        pld.barrier(win)                        # every rank pushed before any pull
        local_view = pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _SHIFT_N], dtype=_SHIFT_DTYPE)
        pl.load(t2, local_view, [0, 0])         # read back my own window
        pl.store(out, t2, [0, 0])


@pl.jit(auto_mutex=True)
def shift_load_left_urma(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                         src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                         out: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _SHIFT_N], dtype=_SHIFT_DTYPE, target_memory=pl.MemorySpace.Vec)
        tg = pl.make_tile_group(type=tile_type, addrs=_SHIFT_N * 2, mutex_ids=[0])
        t2 = tg.current()
        me, nr = win.rank(), win.nrank()
        peer = (me + nr - 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me))
        ch.write(ch.remote_ptr(ws), src, submit=False)
        ch.submit()
        ch.drain()
        pld.barrier(win)
        local_view = pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _SHIFT_N], dtype=_SHIFT_DTYPE)
        pl.load(t2, local_view, [0, 0])
        pl.store(out, t2, [0, 0])


@pl.jit(auto_mutex=True)
def write_submit_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                        sig: pl.Tensor[[_SIG_SLOTS], pl.DT_INT64],
                        src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                        out: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    """Canonical handshake: submit=True + drain, then notify the consumer and wait.

    Each rank marks its own slot in its successor's signal buffer and waits for its
    slot in its own buffer. The consumer reads its window back between the wait and
    the trailing barrier so the check depends on the wait alone.
    """
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _SHIFT_N], dtype=_SHIFT_DTYPE, target_memory=pl.MemorySpace.Vec)
        tg = pl.make_tile_group(type=tile_type, addrs=_SHIFT_N * 2, mutex_ids=[0])
        t2 = tg.current()
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        prev = (me + nr - 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me))
        ch.write(ch.remote_ptr(ws), src, submit=True)  # publish immediately
        ch.drain()                       # release: data visible before the signal
        pl.atomic_add(pld.remote_tensor(win, sig, peer), me, 1)
        _wait_equal(sig, prev, 1, _WAIT_TIMEOUT)
        local_view = pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _SHIFT_N], dtype=_SHIFT_DTYPE)
        pl.load(t2, local_view, [0, 0])  # the signal already guarantees the payload
        pl.store(out, t2, [0, 0])
        pld.barrier(win)


def shift_right_urma_worker(rank, nrank):
    win, ws, src, out = _shift_setup(rank, nrank)
    shift_load_right_urma[None, 1](win, ws, src, out)
    torch.npu.synchronize()
    expected = torch.full((1, _SHIFT_N), float((rank - 1) % nrank), dtype=torch.bfloat16)
    assert torch.equal(out.cpu(), expected), (
        f"[rank {rank}] shift_load_right_urma got {out.cpu()[0, :3].tolist()}..., "
        f"expected rank {(rank - 1) % nrank}'s data"
    )
    print(f"[rank {rank}] shift_load_right_urma ok", flush=True)
    win.close()
    dist.destroy_process_group()


def shift_left_urma_worker(rank, nrank):
    win, ws, src, out = _shift_setup(rank, nrank)
    shift_load_left_urma[None, 1](win, ws, src, out)
    torch.npu.synchronize()
    expected = torch.full((1, _SHIFT_N), float((rank + 1) % nrank), dtype=torch.bfloat16)
    assert torch.equal(out.cpu(), expected), (
        f"[rank {rank}] shift_load_left_urma got {out.cpu()[0, :3].tolist()}..., "
        f"expected rank {(rank + 1) % nrank}'s data"
    )
    print(f"[rank {rank}] shift_load_left_urma ok", flush=True)
    win.close()
    dist.destroy_process_group()


def write_submit_worker(rank, nrank):
    win, ws, sig, src, out = _shift_setup(rank, nrank, with_signal=True)
    write_submit_kernel[None, 1](win, ws, sig, src, out)
    torch.npu.synchronize()
    expected = torch.full((1, _SHIFT_N), float((rank - 1) % nrank), dtype=torch.bfloat16)
    assert torch.equal(out.cpu(), expected), (
        f"[rank {rank}] write_submit got {out.cpu()[0, :3].tolist()}..., "
        f"expected rank {(rank - 1) % nrank}'s data"
    )
    print(f"[rank {rank}] write_submit ok", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_shift_load_right_urma(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(shift_right_urma_worker, args=(nprocs,), nprocs=nprocs)


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_shift_load_left_urma(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(shift_left_urma_worker, args=(nprocs,), nprocs=nprocs)


def subgroup_ubmem_worker(rank, nrank):
    """Basic UB_MEM transfer on the [1, 3] sub-group of the world: global 1/3 -> window 0/1."""
    setup = _shift_setup(rank, nrank, group_ranks=_SUB_GROUP_RANKS)
    if setup is None:
        return
    win, ws, src, out = setup
    shift_load_right(win, ws, src, out)
    torch.npu.synchronize()
    me, nr = win.rank(), win.nrank()
    sender = _SUB_GROUP_RANKS[(me - 1) % nr]  # global rank of the peer that pushed into this window
    expected = torch.full((1, _SHIFT_N), float(sender), dtype=torch.bfloat16)
    assert torch.equal(out.cpu(), expected), (
        f"[rank {rank}] sub-group ubmem got {out.cpu()[0, :3].tolist()}..., "
        f"expected global rank {sender}'s data (window rank {me}/{nr})"
    )
    print(f"[rank {rank}] sub-group ubmem ok (window rank {me}/{nr}, read global rank {sender})", flush=True)
    win.close()
    dist.barrier()  # release the ranks outside the sub-group
    dist.destroy_process_group()


def subgroup_urma_worker(rank, nrank):
    """Basic URMA transfer on the [1, 3] sub-group of the world: global 1/3 -> window 0/1."""
    setup = _shift_setup(rank, nrank, group_ranks=_SUB_GROUP_RANKS)
    if setup is None:
        return
    win, ws, src, out = setup
    shift_load_right_urma[None, 1](win, ws, src, out)
    torch.npu.synchronize()
    me, nr = win.rank(), win.nrank()
    sender = _SUB_GROUP_RANKS[(me - 1) % nr]
    expected = torch.full((1, _SHIFT_N), float(sender), dtype=torch.bfloat16)
    assert torch.equal(out.cpu(), expected), (
        f"[rank {rank}] sub-group urma got {out.cpu()[0, :3].tolist()}..., "
        f"expected global rank {sender}'s data (window rank {me}/{nr})"
    )
    print(f"[rank {rank}] sub-group urma ok (window rank {me}/{nr}, read global rank {sender})", flush=True)
    win.close()
    dist.barrier()  # release the ranks outside the sub-group
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_subgroup_ubmem(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    if nprocs <= max(_SUB_GROUP_RANKS):
        print(f"[sub-group] ubmem skipped: needs {max(_SUB_GROUP_RANKS) + 1} ranks, {nprocs} visible", flush=True)
        return
    torch.multiprocessing.spawn(subgroup_ubmem_worker, args=(nprocs,), nprocs=nprocs)


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_subgroup_urma(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    if nprocs <= max(_SUB_GROUP_RANKS):
        print(f"[sub-group] urma skipped: needs {max(_SUB_GROUP_RANKS) + 1} ranks, {nprocs} visible", flush=True)
        return
    torch.multiprocessing.spawn(subgroup_urma_worker, args=(nprocs,), nprocs=nprocs)


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_write_submit(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(write_submit_worker, args=(nprocs,), nprocs=nprocs)


_WV_INT64_BASE = 0     # one int64 word per rank
_WV_FP32_BASE = 1024   # one fp32 word per rank, no overlap with the int64 region


@pl.jit(auto_mutex=True)
def write_value_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                       out: pl.Tensor[[_ST_MAX_RANKS, 1], pl.DT_INT64],
                       out_f32: pl.Tensor[[_ST_MAX_RANKS * 2, 1], pl.DT_FP32]):
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me))
        # One word per rank; the tile row needs 32 B, so the readback covers all ranks
        # (8 fp32 slots or 4 int64 slots).
        tg_i64 = pl.make_tile_group(
            type=pl.TileType(shape=[_ST_MAX_RANKS, 1], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Vec),
            addrs=0, mutex_ids=[0])
        tg_f32 = pl.make_tile_group(
            type=pl.TileType(shape=[_ST_MAX_RANKS * 2, 1], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=0x100, mutex_ids=[1])

        # int64 word at a runtime byte offset: stage the inline WQE, then publish it
        base = ch.remote_ptr(ws)
        word_i64 = pl.make_ptr(pl.addptr(base, _WV_INT64_BASE + me * 8), pl.DT_INT64)
        ch.write(word_i64, me + 100, submit=False)
        ch.submit()

        # fp32 word: literal value, published immediately
        word_f32 = pl.make_ptr(pl.addptr(base, _WV_FP32_BASE + me * 4), pl.DT_FP32)
        ch.write(word_f32, 1.5)

        ch.drain()
        pld.barrier(win)
        # Read the received words back right after the barrier: the check must not lean
        # on the kernel-exit synchronization.
        local = pld.remote_ptr(win, ws, me)
        rb_i64 = pl.make_tensor(pl.addptr(local, _WV_INT64_BASE), [_ST_MAX_RANKS, 1], dtype=pl.DT_INT64)
        rb_f32 = pl.make_tensor(pl.addptr(local, _WV_FP32_BASE), [_ST_MAX_RANKS * 2, 1], dtype=pl.DT_FP32)
        pl.load(tg_i64.current(), rb_i64, [0, 0])
        pl.load(tg_f32.current(), rb_f32, [0, 0])
        pl.store(out, tg_i64.current(), [0, 0])
        pl.store(out_f32, tg_f32.current(), [0, 0])


def write_value_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    win = pld.create_window(group, memories=[(ws, _PROTOCOL)], links=_default_links(group))
    out = torch.full((_ST_MAX_RANKS, 1), -1, dtype=torch.int64).npu()
    out_f32 = torch.full((_ST_MAX_RANKS * 2, 1), -1.0, dtype=torch.float32).npu()

    write_value_kernel[None, 1](win, ws, out, out_f32)
    torch.npu.synchronize()
    prev = (rank - 1) % nrank
    # The kernel read the words back directly after the barrier, so this is what the
    # consumer saw at the sync point — not what the window holds after the kernel exits.
    # Rank r writes r + 100 into slot r of its successor's window, so this window holds
    # the previous rank's word only; the other slots stay zero.
    exp_i64 = [0] * nrank
    exp_i64[prev] = prev + 100
    at_barrier = out.cpu().view(-1).tolist()[:nrank]
    assert at_barrier == exp_i64, (
        f"[rank {rank}] write_value at barrier got {at_barrier}, expected {exp_i64}"
    )
    exp_f32 = [0.0] * nrank
    exp_f32[prev] = 1.5
    at_barrier_f32 = out_f32.cpu().view(-1).tolist()[:nrank]
    assert at_barrier_f32 == exp_f32, (
        f"[rank {rank}] fp32 at barrier got {at_barrier_f32}, expected {exp_f32}"
    )

    # Each rank writes one word to its successor, so this window must hold the previous
    # rank's word in that rank's slot. The payload is uninitialized otherwise, so check
    # only the word we own an expectation for.
    got_i64 = ws[_WV_INT64_BASE:_WV_INT64_BASE + 8 * nrank].view(torch.int64).cpu()
    assert got_i64[prev].item() == prev + 100, (
        f"[rank {rank}] int64 word {prev} got {got_i64.tolist()}, expected {prev + 100}"
    )

    got_f32 = ws[_WV_FP32_BASE:_WV_FP32_BASE + 4 * nrank].view(torch.float32).cpu()
    assert got_f32[prev].item() == 1.5, (
        f"[rank {rank}] fp32 word {prev} got {got_f32.tolist()}, expected 1.5"
    )
    print(f"[rank {rank}] write_value ok: {got_i64.tolist()} / {got_f32.tolist()}", flush=True)

    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_write_value(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(write_value_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit(auto_mutex=True)
def two_region_kernel(win: pld.Window, ra: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                      rb: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                      out: pl.Tensor[[_ST_MAX_RANKS * 2, 1], pl.DT_INT64]):
    """One word into each of two independently registered regions."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me))
        # One word per rank; the tile row needs 32 B, so the readback covers all ranks.
        tg_a = pl.make_tile_group(
            type=pl.TileType(shape=[_ST_MAX_RANKS, 1], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Vec),
            addrs=0, mutex_ids=[0])
        tg_b = pl.make_tile_group(
            type=pl.TileType(shape=[_ST_MAX_RANKS, 1], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Vec),
            addrs=0x100, mutex_ids=[1])
        word_a = pl.make_ptr(pl.addptr(ch.remote_ptr(ra), me * 8), pl.DT_INT64)
        word_b = pl.make_ptr(pl.addptr(ch.remote_ptr(rb), me * 8), pl.DT_INT64)
        ch.write(word_a, me + 100)
        ch.write(word_b, me + 200)
        ch.drain()
        pld.barrier(win)
        # Read both regions back right after the barrier: the check must not lean on the
        # kernel-exit synchronization.
        rd_a = pl.make_tensor(pld.remote_ptr(win, ra, me), [_ST_MAX_RANKS, 1], dtype=pl.DT_INT64)
        rd_b = pl.make_tensor(pld.remote_ptr(win, rb, me), [_ST_MAX_RANKS, 1], dtype=pl.DT_INT64)
        pl.load(tg_a.current(), rd_a, [0, 0])
        pl.load(tg_b.current(), rd_b, [0, 0])
        pl.store(out, tg_a.current(), [0, 0])
        pl.store(out, tg_b.current(), [_ST_MAX_RANKS, 0])


def two_region_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ra = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    rb = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    win = pld.create_window(group, memories=[(ra, _PROTOCOL), (rb, _PROTOCOL)], links=_default_links(group))
    out = torch.full((_ST_MAX_RANKS * 2, 1), -1, dtype=torch.int64).npu()

    two_region_kernel[None, 1](win, ra, rb, out)
    torch.npu.synchronize()
    prev = (rank - 1) % nrank
    # The kernel read both regions back directly after the barrier, so this is what the
    # consumer saw at the sync point — not what they hold after the kernel exits.
    # Rank r writes r + 100 / r + 200 into slot r of its successor's window, so each
    # region here holds the previous rank's word only; the other slots stay zero.
    at_barrier = out.cpu().view(-1).tolist()
    exp_a = [0] * nrank
    exp_a[prev] = prev + 100
    exp_b = [0] * nrank
    exp_b[prev] = prev + 200
    assert at_barrier[0:nrank] == exp_a, (
        f"[rank {rank}] region 'ra' at barrier got {at_barrier[0:nrank]}, expected {exp_a}"
    )
    assert at_barrier[_ST_MAX_RANKS:_ST_MAX_RANKS + nrank] == exp_b, (
        f"[rank {rank}] region 'rb' at barrier got {at_barrier[_ST_MAX_RANKS:_ST_MAX_RANKS + nrank]}, "
        f"expected {exp_b}"
    )

    got_a = ra[prev * 8:(prev + 1) * 8].view(torch.int64).cpu().item()
    got_b = rb[prev * 8:(prev + 1) * 8].view(torch.int64).cpu().item()
    assert got_a == prev + 100, f"[rank {rank}] region 'ra' word {prev} got {got_a}, expected {prev + 100}"
    assert got_b == prev + 200, f"[rank {rank}] region 'rb' word {prev} got {got_b}, expected {prev + 200}"

    # Writes target their region only: the next rank's slot stays zero in both regions.
    other = (prev + 1) % nrank
    stray_a = ra[other * 8:(other + 1) * 8].view(torch.int64).cpu().item()
    stray_b = rb[other * 8:(other + 1) * 8].view(torch.int64).cpu().item()
    assert stray_a == 0 and stray_b == 0, f"[rank {rank}] stray writes: ra={stray_a}, rb={stray_b}"
    print(f"[rank {rank}] two_regions ok: ra {got_a}, rb {got_b}", flush=True)

    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_two_regions(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(two_region_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit(auto_mutex=True)
def write_signal_composed_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                                 sig: pl.Tensor[[_SIG_SLOTS], pl.DT_INT64],
                                 src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                                 out_a: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                                 out_b: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    """Composed signal: payload write, then a scalar write(signal, value) on the same channel.

    Phase a publishes both WQEs with one doorbell (payload staged with ``submit=False``);
    phase b publishes the payload with its own doorbell and drains it before the signal
    write, so the release does not depend on the default FENCE bit alone. The consumer
    loads the payload immediately after each ``wait`` — reading stale bytes here means
    the release did not hold.
    """
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _SHIFT_N], dtype=_SHIFT_DTYPE, target_memory=pl.MemorySpace.Vec)
        tg = pl.make_tile_group(type=tile_type, addrs=_SHIFT_N * 2, mutex_ids=[0])
        t2 = tg.current()
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        prev = (me + nr - 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me))
        dst = ch.remote_ptr(ws)
        sig_rptr = ch.remote_ptr(sig)
        # Phase a: one doorbell for payload + signal.
        ch.write(dst, src, submit=False)
        ch.write(pl.addptr(sig_rptr, me), me + 1)
        _wait_equal(sig, prev, prev + 1, _WAIT_TIMEOUT)
        local_view = pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _SHIFT_N], dtype=_SHIFT_DTYPE)
        pl.load(t2, local_view, [0, 0])                    # my window now holds the previous rank's data
        pl.store(out_a, t2, [0, 0])
        # Phase b: payload published by its own doorbell, drained before the signal write.
        ch.write(pl.addptr(dst, _SHIFT_N * 2), src)
        ch.drain()
        ch.write(pl.addptr(sig_rptr, nr + me), me + 1)
        _wait_equal(sig, nr + prev, prev + 1, _WAIT_TIMEOUT)
        offset_view = pl.make_tensor(pl.addptr(pld.remote_ptr(win, ws, me), _SHIFT_N * 2), [1, _SHIFT_N],
                                     dtype=_SHIFT_DTYPE)
        pl.load(t2, offset_view, [0, 0])
        pl.store(out_b, t2, [0, 0])
        pld.barrier(win)                                   # all writes completed before any rank exits


def write_signal_composed_worker(rank, nrank):
    win, ws, sig, src, out_a = _shift_setup(rank, nrank, with_signal=True)
    out_b = torch.zeros_like(out_a)
    write_signal_composed_kernel[None, 1](win, ws, sig, src, out_a, out_b)
    torch.npu.synchronize()
    expected = torch.full((1, _SHIFT_N), float((rank - 1) % nrank), dtype=torch.bfloat16)
    prev = (rank - 1) % nrank
    assert torch.equal(out_a.cpu(), expected), (
        f"[rank {rank}] composed signal (one doorbell) got {out_a.cpu()[0, :3].tolist()}..., "
        f"expected rank {prev}'s data visible when the signal word arrived"
    )
    assert torch.equal(out_b.cpu(), expected), (
        f"[rank {rank}] composed signal (two doorbells) got {out_b.cpu()[0, :3].tolist()}..., "
        f"expected rank {prev}'s data visible when the signal word arrived"
    )
    # The producer wrote its value into its slot of my signal buffer in both phases.
    assert sig.cpu()[prev].item() == prev + 1, (
        f"[rank {rank}] signal slot {prev} got {sig.cpu()[prev].item()}, expected {prev + 1}"
    )
    assert sig.cpu()[nrank + prev].item() == prev + 1, (
        f"[rank {rank}] signal slot {nrank + prev} got {sig.cpu()[nrank + prev].item()}, expected {prev + 1}"
    )
    print(f"[rank {rank}] write_signal_composed ok (signals {sig.cpu()[prev].item()}, "
          f"{sig.cpu()[nrank + prev].item()})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_write_signal_composed(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(write_signal_composed_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit(auto_mutex=True)
def write_notify_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                        sig: pl.Tensor[[_SIG_SLOTS], pl.DT_INT64],
                        src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                        out: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    """Fused write + hardware notify: the signal fires on payload completion, with no drain."""
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _SHIFT_N], dtype=_SHIFT_DTYPE, target_memory=pl.MemorySpace.Vec)
        tg = pl.make_tile_group(type=tile_type, addrs=_SHIFT_N * 2, mutex_ids=[0])
        t2 = tg.current()
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me))
        # Hardware notifies my slot in the successor's signal buffer on completion.
        ch.write_notify(ch.remote_ptr(ws), src, pl.addptr(ch.remote_ptr(sig), me), me + 1)
        prev = (me + nr - 1) % nr
        _wait_equal(sig, prev, prev + 1, _WAIT_TIMEOUT)
        local_view = pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _SHIFT_N], dtype=_SHIFT_DTYPE)
        pl.load(t2, local_view, [0, 0])                    # my window now holds the previous rank's data
        pl.store(out, t2, [0, 0])
        pld.barrier(win)                                   # all writes completed before any rank exits


def write_notify_worker(rank, nrank):
    win, ws, sig, src, out = _shift_setup(rank, nrank, with_signal=True)
    write_notify_kernel[None, 1](win, ws, sig, src, out)
    torch.npu.synchronize()
    expected = torch.full((1, _SHIFT_N), float((rank - 1) % nrank), dtype=torch.bfloat16)
    assert torch.equal(out.cpu(), expected), (
        f"[rank {rank}] write_notify got {out.cpu()[0, :3].tolist()}..., "
        f"expected rank {(rank - 1) % nrank}'s data"
    )
    # The hardware notify wrote the producer's value into the producer's slot.
    prev = (rank - 1) % nrank
    got_sig = sig.cpu()[prev].item()
    expect_sig = prev + 1
    assert got_sig == expect_sig, f"[rank {rank}] signal slot got {got_sig}, expected {expect_sig}"
    print(f"[rank {rank}] write_notify ok (signal {got_sig})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_write_notify(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(write_notify_worker, args=(nprocs,), nprocs=nprocs)


_NOTIFY_POST_ITERS = 16


@pl.jit(auto_mutex=True)
def write_notify_post_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                             sig: pl.Tensor[[_SIG_SLOTS], pl.DT_INT64],
                             src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    """Stage a batch of notify WQEs with submit=False, then publish and drain once.

    Every staged WQE holds two WQEBBs but accounts exactly one completion, so the CQ
    counters must not be derived from the SQ WQEBB tail.
    """
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index((me + 1) % nr, me))
        dst = ch.remote_ptr(ws)
        signal = pl.addptr(ch.remote_ptr(sig), me)
        for _ in pl.range(_NOTIFY_POST_ITERS):
            ch.write_notify(dst, src, signal, me + 1, submit=False)
        ch.submit()
        ch.drain()
        pld.barrier(win)


def write_notify_post_worker(rank, nrank):
    """Relaunch the deferred notify batch so the SQ/CQ counters carry over.

    A single launch starts from empty queues; only the second launch reuses the head
    and completion state the first one left, which is where the counters drift.
    """
    win, ws, sig, src, _ = _shift_setup(rank, nrank, with_signal=True)
    prev = (rank - 1) % nrank
    expected = torch.full((1, _SHIFT_N), float(prev), dtype=torch.bfloat16)
    for it in range(2):
        write_notify_post_kernel[None, 1](win, ws, sig, src)
        torch.npu.synchronize()
        payload = ws[:_SHIFT_N * 2].view(torch.bfloat16).cpu().view(1, _SHIFT_N)
        assert torch.equal(payload, expected), (
            f"[rank {rank}] notify post launch {it} got {payload[0, :3].tolist()}..., "
            f"expected rank {prev}'s data"
        )
        got_sig = sig.cpu()[prev].item()
        assert got_sig == prev + 1, f"[rank {rank}] launch {it} signal slot got {got_sig}, expected {prev + 1}"
    print(f"[rank {rank}] write_notify post ok (signal {prev + 1})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_write_notify_post(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(write_notify_post_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit(auto_mutex=True)
def channel_read_ring_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                             src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                             out_a: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                             out_b: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    """ch.read pulls the predecessor's window row into a local GM tensor.

    Every rank seeds its own window through the UB_MEM view first, so the engine
    read has known data to pull. Phase a publishes with ``submit=True``; phase b
    stages with ``submit=False`` and publishes via :meth:`submit`. The fetched
    bytes are engine-written, so each phase drains before the barrier.
    """
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _SHIFT_N], dtype=_SHIFT_DTYPE, target_memory=pl.MemorySpace.Vec)
        tg = pl.make_tile_group(type=tile_type, addrs=_SHIFT_N * 2, mutex_ids=[0])
        t2 = tg.current()
        me, nr = win.rank(), win.nrank()
        prev = (me + nr - 1) % nr
        pl.load(t2, src, [0, 0])
        pl.store(pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _SHIFT_N], dtype=_SHIFT_DTYPE), t2, [0, 0])
        pld.barrier(win)                                   # my seed row is visible to the peers' engines
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(prev, me))
        peer_ws = ch.remote_ptr(ws)
        ch.read(out_a, peer_ws)                            # submit=True: publish immediately
        ch.drain()
        ch.read(out_b, peer_ws, submit=False)              # same row, staged and published later
        ch.submit()
        ch.drain()
        pld.barrier(win)                                   # all engine writes complete before any rank exits


def channel_read_ring_worker(rank, nrank):
    win, ws, src, out = _shift_setup(rank, nrank)
    out_b = torch.zeros_like(out)
    channel_read_ring_kernel[None, 1](win, ws, src, out, out_b)
    torch.npu.synchronize()
    prev = (rank - 1) % nrank
    expected = torch.full((1, _SHIFT_N), float(prev), dtype=torch.bfloat16)
    for name, got in (("submit=True", out), ("submit=False", out_b)):
        assert torch.equal(got.cpu(), expected), (
            f"[rank {rank}] ch.read ({name}) got {got.cpu()[0, :3].tolist()}..., "
            f"expected rank {prev}'s seed row"
        )
    print(f"[rank {rank}] channel_read_ring ok (from rank {prev})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_channel_read_ring(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(channel_read_ring_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit(auto_mutex=True)
def try_drain_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                     src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                     out: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    """Publish a write, then wait for it with the non-blocking try_drain() test.

    Each loop iteration stores a tile while the engine write is outstanding; the
    final store overwrites it with this rank's window readback."""
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _SHIFT_N], dtype=_SHIFT_DTYPE, target_memory=pl.MemorySpace.Vec)
        tg = pl.make_tile_group(type=tile_type, addrs=_SHIFT_N * 2, mutex_ids=[0])
        t2 = tg.current()
        me, nr = win.rank(), win.nrank()
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index((me + 1) % nr, me))
        pl.load(t2, src, [0, 0])
        ch.write(ch.remote_ptr(ws), src, submit=False)
        ticket = ch.submit()
        while True:
            if ch.try_drain() == ticket:
                break
            pl.store(out, t2, [0, 0])
        pld.barrier(win)  # every rank's write is visible before the readback
        local_view = pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _SHIFT_N], dtype=_SHIFT_DTYPE)
        pl.load(t2, local_view, [0, 0])
        pl.store(out, t2, [0, 0])
        pld.barrier(win)


def try_drain_worker(rank, nrank):
    win, ws, src, out = _shift_setup(rank, nrank)
    try_drain_kernel[None, 1](win, ws, src, out)
    torch.npu.synchronize()
    expected = torch.full((1, _SHIFT_N), float((rank - 1) % nrank), dtype=torch.bfloat16)
    assert torch.equal(out.cpu(), expected), (
        f"[rank {rank}] try_drain got {out.cpu()[0, :3].tolist()}..., "
        f"expected rank {(rank - 1) % nrank}'s data")
    print(f"[rank {rank}] try_drain ok", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_try_drain(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(try_drain_worker, args=(nprocs,), nprocs=nprocs)


_CURSOR_SLOTS = 16


@pl.jit(auto_mutex=True)
def channel_cursors_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                           src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                           out: pl.Tensor[[_ST_MAX_RANKS * _CURSOR_SLOTS], pl.DT_INT32]):
    """Check targeted drains and bounded non-blocking reclaim across mixed batches."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index((me + 1) % nr, me))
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
        out[base + 7] = ch.submit(num_wqebb=0, num_cqe=0)  # positioned no-op returns the same CQ PI
        ch.drain(target=cpi1)
        # Drains need only be serialized, not ordered: an earlier target reached by a
        # later drain must return at once instead of spinning past the consumed tail.
        ch.drain(target=cpi0)
        ch.drain()
        out[base + 8] = ch.sq_ci()
        out[base + 9] = ch.cq_ci()

        # Statement-form positioned submit must publish the deferred write; a dropped
        # statement would leave it unpublished and hang the targeted drain.
        ch.write(ch.remote_ptr(ws), src, submit=False)
        ch.submit(num_wqebb=0, num_cqe=0)
        ch.drain(target=ch.cq_pi())

        # BufferChannel targeted drain must compile and consume the batch CQE, and
        # submit() returns the ticket that names the published batch.
        bch = pld.buffer_channel(ch, 0x4000, 256)
        bch.write(ch.remote_ptr(ws), src)
        bch_ticket = bch.submit()
        bch.drain(target=bch_ticket)

        # The SQ is empty. A deferred NOP must not be published by try_drain.
        ch.nop(submit=False)
        out[base + 10] = ch.try_drain()
        ch.nop(submit=False)
        ch.nop(submit=False)
        ch.submit()
        # A staged batch shares the CQ but must survive polling of the three NOPs.
        bch.nop()
        bch.nop()
        t0 = pl.get_cycle()
        while True:
            ci = bch.try_drain(max=1)
            if ci != bch_ticket:
                out[base + 11] = ci
                break
            if pl.get_cycle() - t0 >= _WAIT_TIMEOUT:
                pl.trap()
        out[base + 12] = ch.sq_ci()
        target = bch.submit()
        ch.drain(target=target)
        out[base + 13] = ch.sq_ci()
        out[base + 14] = ch.cq_ci()
        out[base + 15] = ch.try_drain()

        # Cross a CQ wrap with deferred posts. Capacity pressure must publish and
        # reclaim a prefix before the final submit, even when the SQ is larger.
        for _ in pl.range(ch.cq_depth()):
            ch.nop(submit=False, timeout=_WAIT_TIMEOUT)
        if ch.cq_ci() == target:
            pl.trap()
        ch.submit()
        ch.drain(timeout=_WAIT_TIMEOUT)
        if ch.sq_ci() != ch.sq_pi() or ch.cq_ci() != ch.cq_pi():
            pl.trap()


def channel_cursors_worker(rank, nrank):
    win, ws, src, _ = _shift_setup(rank, nrank)
    out = torch.full((_ST_MAX_RANKS * _CURSOR_SLOTS,), -1, dtype=torch.int32).npu()
    channel_cursors_kernel[None, 1](win, ws, src, out)
    torch.npu.synchronize()
    got = out.cpu()
    base = rank * _CURSOR_SLOTS
    (sd, cd, submit_target, pi0, cpi0, pi1, cpi1, positioned_target, sq_ci,
     cq_ci, deferred, first_ci, first_sq, final_sq, final_cq, empty_ci) = got[base:base + _CURSOR_SLOTS].tolist()
    assert sd > 0 and cd > 0, f"[rank {rank}] depths: sq {sd}, cq {cd}"
    assert submit_target == cpi0, f"[rank {rank}] submit() returned {submit_target}, cq_pi {cpi0}"
    assert pi1 == pi0 + 1, f"[rank {rank}] sq_pi {pi0} -> {pi1} after one write"
    assert cpi1 == cpi0 + 1, f"[rank {rank}] cq_pi {cpi0} -> {cpi1} after one write"
    assert positioned_target == cpi1, f"[rank {rank}] positioned submit returned {positioned_target}, cq_pi {cpi1}"
    assert sq_ci == pi1, f"[rank {rank}] sq_ci {sq_ci} != sq_pi {pi1} after drain"
    assert cq_ci == cpi1, f"[rank {rank}] cq_ci {cq_ci} != cq_pi {cpi1} after drain"
    # Two earlier submissions, three standalone NOPs, then two NOPs sharing one CQE.
    assert (deferred, first_ci, first_sq) == (cpi1 + 2, cpi1 + 3, pi1 + 3)
    assert (final_sq, final_cq, empty_ci) == (pi1 + 7, cpi1 + 6, cpi1 + 6)
    print(f"[rank {rank}] channel_cursors ok (sq {sd}, cq {cd}, pi {pi0}->{pi1})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_channel_cursors(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(channel_cursors_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit(auto_mutex=True)
def channel_nop_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                       src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                       out: pl.Tensor[[_ST_MAX_RANKS], pl.DT_INT32]):
    """A standalone NOP and a BufferChannel write+NOP batch."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index((me + 1) % nr, me))
        cqi = ch.cq_pi()
        ch.nop()
        out[me] = ch.cq_pi() - cqi
        ch.drain()
        bch = pld.buffer_channel(ch, 0x4000, 256)
        bch.write(ch.remote_ptr(ws), src)
        bch.nop()
        bch.submit()
        bch.drain()
        pld.barrier(win)


def channel_nop_worker(rank, nrank):
    win, ws, src, _ = _shift_setup(rank, nrank)
    out = torch.full((_ST_MAX_RANKS,), -1, dtype=torch.int32).npu()
    channel_nop_kernel[None, 1](win, ws, src, out)
    torch.npu.synchronize()
    words = ws.view(torch.bfloat16)
    expected = torch.full((_SHIFT_N,), float((rank - 1) % nrank), dtype=torch.bfloat16)
    got = words[:_SHIFT_N].cpu()
    assert torch.equal(got, expected), (
        f"[rank {rank}] channel_nop write got {got[:3].tolist()}..., "
        f"expected rank {(rank - 1) % nrank}'s data"
    )
    assert out.cpu()[rank].item() == 1, f"[rank {rank}] ch.nop advanced cq_pi by {out.cpu()[rank].item()}"
    print(f"[rank {rank}] channel_nop ok", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.soc("950", "960")
@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_channel_nop(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(channel_nop_worker, args=(nprocs,), nprocs=nprocs)


_RED_N = 64  # int32/fp32 words per rank slot (256 B, a 32-byte multiple)


@pl.jit(auto_mutex=True)
def write_reduce_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                        src_a: pl.Tensor[[1, _RED_N], pl.DT_INT32],
                        src_b: pl.Tensor[[1, _RED_N], pl.DT_INT32],
                        src_f: pl.Tensor[[1, _RED_N], pl.DT_FP32]):
    """Engine-side reductions into the successor's per-rank slots.

    Each rank owns slot ``me`` of its successor's int32 region and slot ``me`` of
    its fp32 region. Rounds: SUM(me+1) -> MAX(me+10) -> 3 x SUM(1) on the int32
    slot, then SUM(me+1) on the fp32 slot. Each round drains before the next so
    the host sees exactly the accumulated sequence.
    """
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me))
        ws_rptr = ch.remote_ptr(ws)
        dst32 = pl.make_ptr(pl.addptr(ws_rptr, me * _RED_N * 4), pl.DT_INT32)
        ch.write_reduce(dst32, src_a, op=pld.ReduceOp.SUM)
        ch.drain()
        ch.write_reduce(dst32, src_b, op=pld.ReduceOp.MAX)
        ch.drain()
        for _ in pl.range(3):
            ch.write_reduce(dst32, src_a, op=pld.ReduceOp.SUM)
            ch.drain()
        dstf = pl.make_ptr(pl.addptr(ws_rptr, nr * _RED_N * 4 + me * _RED_N * 4), pl.DT_FP32)
        ch.write_reduce(dstf, src_f, op=pld.ReduceOp.SUM)
        ch.drain()
        pld.barrier(win)


def write_reduce_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    win = pld.create_window(group, memories=[(ws, _PROTOCOL)], links=_default_links(group))
    src_a = torch.full((1, _RED_N), float(rank + 1), dtype=torch.int32).npu()
    src_b = torch.full((1, _RED_N), float(rank + 10), dtype=torch.int32).npu()
    src_f = torch.full((1, _RED_N), float(rank + 1), dtype=torch.float32).npu()
    write_reduce_kernel[None, 1](win, ws, src_a, src_b, src_f)
    torch.npu.synchronize()
    prev = (rank - 1) % nrank
    words = ws.view(torch.int32)
    slot = words[prev * _RED_N:(prev + 1) * _RED_N]
    # SUM(prev+1) -> MAX(prev+10) -> 3 x SUM(prev+1): the slot folds every round,
    # so the final value is (prev+10) + 3*(prev+1) = 4*prev + 13.
    expected_int = 4 * prev + 13
    assert torch.all(slot == expected_int).item(), (
        f"[rank {rank}] write_reduce int32 slot got {slot[0].item()}, expected {expected_int}"
    )
    floats = ws.view(torch.float32)[nrank * _RED_N + prev * _RED_N:(nrank + 1) * _RED_N + prev * _RED_N]
    assert torch.all(floats == float(prev + 1)).item(), (
        f"[rank {rank}] write_reduce fp32 slot got {floats[0].item()}, expected {prev + 1}"
    )
    # Other ranks' slots stay zero: each slot has exactly one producer.
    other = (prev + 1) % nrank
    stray = words[other * _RED_N:(other + 1) * _RED_N]
    assert torch.all(stray == 0).item(), f"[rank {rank}] stray reduce into slot {other}"
    print(f"[rank {rank}] write_reduce ok (int32 {expected_int}, fp32 {prev + 1})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_write_reduce_sum_max_min(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(write_reduce_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit(auto_mutex=True)
def atomic_race_kernel(win: pld.Window, tgt: pl.Tensor[[8], pl.DT_INT64],
                       fetch: pl.Tensor[[1], pl.DT_INT64]):
    """Every rank after 0 races one target word; a probe CAS reveals the winner.

    Ranks 1..nrank-1 open channels to peer 0, so their FAA and CAS genuinely meet
    on rank 0's words (rank 0 rides peer 1's channel and always wins its own
    single-racer CAS on rank 1's words). Word 1 starts at 99: exactly one racer
    swaps its ``me + 100`` in. The trailing probe CAS succeeds only on the word
    that still holds the racer's own value — i.e. only for the winner — and the
    winner's probe resets the word to 0.
    """
    with pl.section_vector():
        me = win.rank()
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(0 if me != 0 else 1, me))
        rptr = ch.remote_ptr(tgt)
        ch.atomic_fetch_add(rptr, fetch, 1)
        ch.drain()
        ch.atomic_cas(pl.addptr(rptr, 1), fetch, 99, me + 100)
        ch.drain()
        ch.atomic_cas(pl.addptr(rptr, 1), fetch, me + 100, 0)
        ch.drain()
        pld.barrier(win)


def _atomic_setup(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    tgt = torch.zeros(8, dtype=torch.int64, device='npu')
    tgt[1] = 99
    win = pld.create_window(group, memories=[(tgt, _PROTOCOL)], links=_default_links(group))
    return win, tgt


def atomic_race_worker(rank, nrank):
    win, tgt = _atomic_setup(rank, nrank)
    fetch = torch.zeros(1, dtype=torch.int64, device='npu')
    atomic_race_kernel[None, 1](win, tgt, fetch)
    torch.npu.synchronize()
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
def test_atomic_add_cas_race(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(atomic_race_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit(auto_mutex=True)
def atomic_faa_loop_kernel(win: pld.Window, tgt: pl.Tensor[[8], pl.DT_INT64],
                           fetch: pl.Tensor[[1], pl.DT_INT64]):
    """512 staged FAAs (+1) on the successor's word 2: pressure publish and SQ wrap."""
    with pl.section_vector():
        me = win.rank()
        nr = win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me))
        word2 = pl.addptr(ch.remote_ptr(tgt), 2)
        for _ in pl.range(512):
            ch.atomic_fetch_add(word2, fetch, 1, submit=False)
        ch.submit()
        ch.drain()
        pld.barrier(win)


def atomic_faa_loop_worker(rank, nrank):
    win, tgt = _atomic_setup(rank, nrank)
    fetch = torch.zeros(1, dtype=torch.int64, device='npu')
    atomic_faa_loop_kernel[None, 1](win, tgt, fetch)
    torch.npu.synchronize()
    me = rank
    # Rank r's successor is (r+1)%nr, so word 2 of rank r receives exactly one loop
    # (from rank r-1): each rank's word 2 total is 512, and rank 0 is the sole issuer
    # on rank 1's word 2, making its fetch sequence deterministic (0..511).
    got = tgt.cpu()[2].item()
    assert got == 512, f"[rank {me}] word 2 got {got}, expected 512"
    if me == 0:
        # Sole issuer on rank 1's word 2: the k-th FAA fetches k-1, so the last fetch is 511.
        last = fetch.cpu()[0].item()
        assert last == 511, f"[rank {me}] final fetch {last}, expected 511"
    print(f"[rank {me}] atomic_faa_loop ok (word2 {got})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_atomic_faa_loop(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(atomic_faa_loop_worker, args=(nprocs,), nprocs=nprocs)


_AG_SHARD = 1024    # per-rank shard (one shard per rank; offsets stay runtime)


@pl.jit(auto_mutex=True)
def all_gather_signals_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                              sig: pl.Tensor[[_SIG_SLOTS], pl.DT_INT64],
                              src: pl.Tensor[[1, _AG_SHARD], pl.DT_BF16],
                              out: pl.Tensor[[_ST_MAX_RANKS, _AG_SHARD], pl.DT_BF16]):
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        tile_type = pl.TileType(shape=[1, _AG_SHARD], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
        tg = pl.make_tile_group(type=tile_type, addrs=0, mutex_ids=[0])
        tg_rcv = pl.make_tile_group(type=tile_type, addrs=_AG_SHARD * 2, mutex_ids=[1])
        t = tg.current()
        t_rcv = tg_rcv.current()
        pl.load(t, src, [0, 0])
        for r in pl.range(nr):
            put_view = pl.make_tensor(pld.remote_ptr(win, ws, r), [nr, _AG_SHARD], dtype=pl.DT_BF16)
            pl.store(put_view, t, [me, 0])
        # The payloads are MTE3 stores: drain them into the scalar pipe before signaling.
        pl.system.sync_src(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.S, event_id=0)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.S, event_id=0)
        pl.system.dsb(scope=pl.MemDsb.DDR)  # the stores must reach DDR before the signal
        for r in pl.range(nr):
            pl.atomic_add(pld.remote_tensor(win, sig, r), 0, 1)
        _wait_equal(sig, 0, nr, _WAIT_TIMEOUT)
        # Read the shards back the moment every rank's arrival proves they landed:
        # the check must not lean on the kernel-exit synchronization.
        local_view = pl.make_tensor(pld.remote_ptr(win, ws, me), [nr, _AG_SHARD], dtype=pl.DT_BF16)
        for r in pl.range(nr):
            pl.load(t_rcv, local_view, [r, 0])
            pl.store(out, t_rcv, [r, 0])


def all_gather_signals_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    sig = _signal_tensor()
    win = pld.create_window(group, memories=[(ws, _PROTOCOL), (sig, _PROTOCOL)], links=_default_links(group))
    src = torch.full((1, _AG_SHARD), float(rank), dtype=torch.bfloat16).npu()
    out = torch.zeros((_ST_MAX_RANKS, _AG_SHARD), dtype=torch.bfloat16).npu()

    all_gather_signals_kernel[None, 1](win, ws, sig, src, out)
    torch.npu.synchronize()

    expect = torch.cat(
        [torch.full((1, _AG_SHARD), float(r), dtype=torch.bfloat16) for r in range(nrank)], dim=1
    )
    # The kernel readback happens directly after the arrival wait, so this is what the
    # consumer saw at wait time — not what the window holds after the kernel exits.
    at_wait = out.cpu()[:nrank].view(1, nrank * _AG_SHARD)
    assert torch.equal(at_wait, expect), (
        f"[rank {rank}] all_gather at wait got {at_wait[0, :4].tolist()}...{at_wait[0, -4:].tolist()}, "
        f"expected shards 0..{nrank - 1}"
    )

    gathered = ws[:nrank * _AG_SHARD * 2].view(torch.bfloat16).cpu().view(1, nrank * _AG_SHARD)
    assert torch.equal(gathered, expect), (
        f"[rank {rank}] all_gather window got {gathered[0, :4].tolist()}...{gathered[0, -4:].tolist()}, "
        f"expected shards 0..{nrank - 1}"
    )

    # cross-check the same collective through torch.distributed
    ref = [torch.empty((1, _AG_SHARD), dtype=torch.bfloat16).npu() for _ in range(nrank)]
    dist.all_gather(ref, src)
    ref_t = torch.cat([t.cpu() for t in ref], dim=1)
    assert torch.equal(gathered, ref_t), f"[rank {rank}] mismatch vs dist.all_gather"
    print(f"[rank {rank}] all_gather_signals ok (matches dist.all_gather)", flush=True)

    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_all_gather_signals(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(all_gather_signals_worker, args=(nprocs,), nprocs=nprocs)


_AR_SHARD = 512  # per-rank shard (bf16); one atomic-add put lands in every rank's window


# All-reduce sum through atomic puts: every rank accumulates its shard into every
# rank's window (atomic_mode=AtomicAdd), then reads the total back from its own.
@pl.jit(auto_mutex=True)
def all_reduce_put_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                          src: pl.Tensor[[1, _AR_SHARD], pl.DT_BF16],
                          out: pl.Tensor[[1, _AR_SHARD], pl.DT_BF16]):
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _AR_SHARD], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
        tg_a = pl.make_tile_group(type=tile_type, addrs=0, mutex_ids=[0])
        tg_b = pl.make_tile_group(type=tile_type, addrs=_AR_SHARD * 2, mutex_ids=[1])
        t = tg_a.current()
        t2 = tg_b.current()
        me, nr = win.rank(), win.nrank()
        pl.load(t, src, [0, 0])
        pld.barrier(win)  # every rank's host-side payload zeroing is complete
        for r in pl.range(nr):  # accumulate my shard into every rank's window
            put_view = pl.make_tensor(pld.remote_ptr(win, ws, r), [1, _AR_SHARD], dtype=pl.DT_BF16)
            pl.store(put_view, t, [0, 0], atomic=pl.AtomicType.AtomicAdd)
        pld.barrier(win)  # all adds have landed before any rank reads back
        local_view = pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _AR_SHARD], dtype=pl.DT_BF16)
        pl.load(t2, local_view, [0, 0])
        pl.store(out, t2, [0, 0])


def all_reduce_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    win = pld.create_window(group, memories=[(ws, _PROTOCOL)], links=_default_links(group))
    # AtomicAdd accumulates, so zero the payload before the launch.
    ws.zero_()
    src = torch.full((1, _AR_SHARD), float(rank), dtype=torch.bfloat16).npu()
    out = torch.zeros((1, _AR_SHARD), dtype=torch.bfloat16).npu()

    all_reduce_put_kernel[None, 1](win, ws, src, out)  # one AIV: redundant puts would multiply the sum
    torch.npu.synchronize()

    # cross-check the same collective through torch.distributed
    ref = src.clone()
    dist.all_reduce(ref)
    assert torch.equal(out.cpu(), ref.cpu()), (
        f"[rank {rank}] all_reduce got {out.cpu()[0, :4].tolist()}..., "
        f"expected {ref.cpu()[0, :4].tolist()}..."
    )
    print(f"[rank {rank}] all_reduce ok (sum {ref.cpu()[0, 0].item()})", flush=True)

    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_all_reduce(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(all_reduce_worker, args=(nprocs,), nprocs=nprocs)


_RP_ROWS = 8
_RP_COLS = 16
_RP_READ_OFF = 0     # this rank's prefilled slot; peers load it through the remote pointer
_RP_WRITE_OFF = 4096  # slot peers store into; independent of the read slot
_RP_BYTES = _RP_ROWS * _RP_COLS * 2  # fp16 payload


def _rp_pattern(rank):
    base = torch.arange(_RP_ROWS * _RP_COLS, dtype=torch.float32).reshape(_RP_ROWS, _RP_COLS)
    return (base + rank * 1000).to(torch.float16)


@pl.jit
def remote_ptr_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                      src: pl.Tensor[[_RP_ROWS, _RP_COLS], pl.DT_FP16],
                      out: pl.Tensor[[_RP_ROWS, _RP_COLS], pl.DT_FP16]):
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        pld.barrier(win)  # every rank's host-side prefill is complete

        tile_type = pl.TileType(shape=[_RP_ROWS, _RP_COLS], dtype=pl.DT_FP16,
                                target_memory=pl.MemorySpace.Vec)
        rd = pl.make_tile(tile_type, addr=0)
        wr = pl.make_tile(tile_type, addr=_RP_BYTES)

        # Ordinary pl.load through a raw remote pointer at the read slot.
        rptr = pld.remote_ptr(win, ws, peer) + _RP_READ_OFF
        rview = pl.make_tensor(rptr, [_RP_ROWS, _RP_COLS], dtype=pl.DT_FP16)
        pl.load(rd, rview, [0, 0])
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=2)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=2)
        pl.store(out, rd, [0, 0])

        # Ordinary pl.store through a raw remote pointer resolved from an interior local
        # pointer (region base + write slot): the in-region offset must be preserved.
        wptr = pld.remote_ptr(win, pl.addptr(pl.make_ptr(ws), _RP_WRITE_OFF), peer)
        wview = pl.make_tensor(wptr, [_RP_ROWS, _RP_COLS], dtype=pl.DT_FP16)
        pl.load(wr, src, [0, 0])
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=3)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=3)
        pl.store(wview, wr, [0, 0])

        pld.barrier(win)  # flush the remote store; every rank's write has landed


def remote_ptr_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    win = pld.create_window(group, memories=[(ws, _PROTOCOL)], links=_default_links(group))

    peer = (rank + 1) % nrank
    prev = (rank - 1) % nrank
    own = _rp_pattern(rank)
    ws[_RP_READ_OFF:_RP_READ_OFF + _RP_BYTES].view(torch.float16).copy_(own.view(-1).npu())
    out = torch.full((_RP_ROWS, _RP_COLS), -1.0, dtype=torch.float16).npu()

    remote_ptr_kernel[None, 1](win, ws, own.npu(), out)
    torch.npu.synchronize()

    got = out.cpu()
    exp = _rp_pattern(peer)
    assert torch.equal(got, exp), (
        f"[rank {rank}] remote load got {got[0, :4].tolist()}..., expected {exp[0, :4].tolist()}"
    )
    got = ws[_RP_WRITE_OFF:_RP_WRITE_OFF + _RP_BYTES].view(torch.float16).cpu()
    exp = _rp_pattern(prev).view(-1)
    assert torch.equal(got, exp), (
        f"[rank {rank}] remote store got {got[:4].tolist()}..., expected {exp[:4].tolist()}"
    )
    print(f"[rank {rank}] remote_ptr ok", flush=True)

    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_remote_ptr(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(remote_ptr_worker, args=(nprocs,), nprocs=nprocs)


_AT_INT64 = 0        # [add, exch, cas, failing cas, contended counter] @ 0,8,16,24,32
_AT_UINT64 = 40      # [add, exch, cas] @ 40,48,56
_AT_INT32 = 64       # [add, exch, cas] @ 64,68,72
_AT_UINT32 = 76      # [add, exch, cas] @ 76,80,84
_AT_FP32 = 88        # [add, exch, cas] @ 88,92,96
_AT_FLAT = 128       # 2-D view [4, 4]
_AT_FLAT_WORD = 168  # scalar offset 5 -> linear element 5 = byte 128 + 5*8
_AT_FLAT_2D_WORD = 176   # coordinate [1, 2] -> linear element 6 = byte 128 + 6*8
_AT_FLAT_2D_DECOY = 136  # element 1: must stay 0 if [1, 2] is flattened, not read as 1
_AT_NESTED = 200     # direct `out[i] = pl.atomic_add(...)` (setval-nested) path
_AT_SUB = 256        # int64 [7]: const 5, const -3, runtime offset/value
_AT_SUB_U64 = 320    # uint64 modular wrap
_AT_SUB_F32 = 328    # fp32
_AT_MINMAX = 336     # int64 [4]: min/max sequences
_AT_MINMAX_U64 = 368  # uint64 [2]
_AT_MINMAX_F32 = 384  # fp32 [2]
_AT_MINMAX_I32 = 392  # int32 [2]
_AT_MINMAX_U32 = 400  # uint32 [2]


@pl.jit
def atomic_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                  out: pl.Tensor[[6], pl.DT_INT64]):
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr

        pld.barrier(win)  # every rank's host-side payload zeroing is complete

        # All atomics are typed views over the peer's region; the linear element offset
        # selects the word.
        peer_base = pld.remote_ptr(win, ws, peer)

        i64 = pl.make_tensor(pl.addptr(peer_base, _AT_INT64), [5], dtype=pl.DT_INT64)
        old_add = pl.atomic_add(i64, 0, 1)
        old_exch = pl.atomic_exch(i64, 1, 100)
        old_cas = pl.atomic_cas(i64, 2, 0, 200)
        old_fail = pl.atomic_cas(i64, 3, 0xDEAD, 123)

        # pl.atomic_* requires the value dtype to match the element dtype; literals are
        # retyped, while a runtime INT64 expression would need an explicit cast.
        u64 = pl.make_tensor(pl.addptr(peer_base, _AT_UINT64), [3], dtype=pl.DT_UINT64)
        pl.atomic_add(u64, 0, 1)
        pl.atomic_exch(u64, 1, 300)
        pl.atomic_cas(u64, 2, 0, 400)

        i32 = pl.make_tensor(pl.addptr(peer_base, _AT_INT32), [3], dtype=pl.DT_INT32)
        pl.atomic_add(i32, 0, 1)
        pl.atomic_exch(i32, 1, 500)
        pl.atomic_cas(i32, 2, 0, 600)

        u32 = pl.make_tensor(pl.addptr(peer_base, _AT_UINT32), [3], dtype=pl.DT_UINT32)
        pl.atomic_add(u32, 0, 1)
        pl.atomic_exch(u32, 1, 700)
        pl.atomic_cas(u32, 2, 0, 800)

        f32 = pl.make_tensor(pl.addptr(peer_base, _AT_FP32), [3], dtype=pl.DT_FP32)
        pl.atomic_add(f32, 0, 1.5)
        pl.atomic_exch(f32, 1, 2.25)
        pl.atomic_cas(f32, 2, 0.0, 3.5)

        # Linear element 5 inside a [4, 4] view (never [5, 0]).
        flat = pl.make_tensor(pl.addptr(peer_base, _AT_FLAT), [4, 4], dtype=pl.DT_INT64)
        pl.atomic_add(flat, 5, 1)
        # Coordinate [1, 2] flattens to linear element 6; element 1 stays untouched.
        pl.atomic_add(flat, 1 * 4 + 2, 2)
        # Runtime offsets are legal.
        pl.atomic_add(flat, me * 4 + 3, 3)   # peer's element me*4 + 3
        pl.atomic_add(flat, me * 4, 4)       # peer's element me*4

        # atomic_sub subtracts its value.
        sub = pl.make_tensor(pl.addptr(peer_base, _AT_SUB), [7], dtype=pl.DT_INT64)
        pl.atomic_sub(sub, 0, 5)        # element 0 -> -5
        pl.atomic_sub(sub, 1, -3)       # element 1 -> +3 (double negation)
        pl.atomic_sub(sub, me + 2, 1)   # runtime offset -> element me+2
        pl.atomic_sub(sub, 6, 6)        # element 6 -> -6

        sub_u64 = pl.make_tensor(pl.addptr(peer_base, _AT_SUB_U64), [1], dtype=pl.DT_UINT64)
        pl.atomic_sub(sub_u64, 0, 1)    # 0 - 1 modulo 2^64

        sub_f32 = pl.make_tensor(pl.addptr(peer_base, _AT_SUB_F32), [1], dtype=pl.DT_FP32)
        pl.atomic_sub(sub_f32, 0, 0.5)  # -0.5

        # atomic_min/max keep the smaller/larger value; a plain add would move both.
        minmax = pl.make_tensor(pl.addptr(peer_base, _AT_MINMAX), [4], dtype=pl.DT_INT64)
        pl.atomic_min(minmax, 0, -5)    # 0 -> -5
        pl.atomic_max(minmax, 1, 9)     # 0 -> 9
        # Remote atomics may be reordered against each other; fence the dependent pair.
        pl.system.dsb(scope=pl.MemDsb.DDR)
        pl.atomic_min(minmax, 1, 4)     # 9 -> 4
        pl.atomic_max(minmax, 2, 3)     # 0 -> 3
        pl.atomic_min(minmax, 3, 8)     # 0 -> 0 (unchanged)

        minmax_u64 = pl.make_tensor(pl.addptr(peer_base, _AT_MINMAX_U64), [2], dtype=pl.DT_UINT64)
        pl.atomic_max(minmax_u64, 0, 7)  # 0 -> 7
        pl.atomic_min(minmax_u64, 1, 9)  # 0 -> 0

        minmax_i32 = pl.make_tensor(pl.addptr(peer_base, _AT_MINMAX_I32), [2], dtype=pl.DT_INT32)
        pl.atomic_min(minmax_i32, 0, -5)  # 0 -> -5
        pl.atomic_max(minmax_i32, 1, 9)   # 0 -> 9

        minmax_u32 = pl.make_tensor(pl.addptr(peer_base, _AT_MINMAX_U32), [2], dtype=pl.DT_UINT32)
        pl.atomic_min(minmax_u32, 0, 5)   # 0 -> 0
        pl.atomic_max(minmax_u32, 1, 7)   # 0 -> 7

        minmax_f32 = pl.make_tensor(pl.addptr(peer_base, _AT_MINMAX_F32), [2], dtype=pl.DT_FP32)
        pl.atomic_max(minmax_f32, 0, 2.5)  # 0 -> 2.5
        pl.system.dsb(scope=pl.MemDsb.DDR)  # order max before the dependent min
        pl.atomic_min(minmax_f32, 0, 1.5)  # 2.5 -> 1.5
        pl.atomic_min(minmax_f32, 1, 2.5)  # 0 -> 0

        # Contended counter: every rank adds 1 to rank 0's word.
        rank0_base = pld.remote_ptr(win, ws, 0)
        shared = pl.make_tensor(pl.addptr(rank0_base, 32), [1], dtype=pl.DT_INT64)
        old_shared = pl.atomic_add(shared, 0, 1)

        # Nested value position: the atomic is an argument of block.setval, not a bound var.
        nested = pl.make_tensor(pl.addptr(peer_base, _AT_NESTED), [1], dtype=pl.DT_INT64)
        out[5] = pl.atomic_add(nested, 0, 7)

        pld.barrier(win)  # all atomics have landed before any rank reads its window

        out[0] = old_add
        out[1] = old_exch
        out[2] = old_cas
        out[3] = old_fail
        out[4] = old_shared


def atomic_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    win = pld.create_window(group, memories=[(ws, _PROTOCOL)], links=_default_links(group))
    # Zero only the payload before launch; the signal/barrier regions are framework-managed.
    ws.zero_()
    out = torch.full((6,), -1, dtype=torch.int64).npu()

    atomic_kernel[None, 1](win, ws, out)
    torch.npu.synchronize()

    # Every rank's payload received the min/max sequence from its predecessor.
    i64 = ws.view(torch.int64)
    got = i64[_AT_MINMAX // 8:_AT_MINMAX // 8 + 4].cpu().tolist()
    assert got == [-5, 4, 3, 0], f"[rank {rank}] int64 min/max got {got}"
    u64 = ws.view(torch.uint64)
    got = u64[_AT_MINMAX_U64 // 8:_AT_MINMAX_U64 // 8 + 2].cpu().tolist()
    assert got == [7, 0], f"[rank {rank}] uint64 min/max got {got}"
    i32 = ws.view(torch.int32)
    got = i32[_AT_MINMAX_I32 // 4:_AT_MINMAX_I32 // 4 + 2].cpu().tolist()
    assert got == [-5, 9], f"[rank {rank}] int32 min/max got {got}"
    u32 = ws.view(torch.uint32)
    got = u32[_AT_MINMAX_U32 // 4:_AT_MINMAX_U32 // 4 + 2].cpu().tolist()
    assert got == [0, 7], f"[rank {rank}] uint32 min/max got {got}"
    f32 = ws.view(torch.float32)
    got = f32[_AT_MINMAX_F32 // 4:_AT_MINMAX_F32 // 4 + 2].cpu().tolist()
    assert got == [1.5, 0.0], f"[rank {rank}] fp32 min/max got {got}"

    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_atomics(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(atomic_worker, args=(nprocs,), nprocs=nprocs)


# --- buffer channel: staged appends, one bulk publish per batch ----------------------

_BCH_UB_ADDR = 0x4000       # buffer-channel staging (channel scratch at 0x2000..0x2100)
_BCH_BYTES = 512            # 8 WQEBB slots
_BCH_BATCH = 6              # tensor appends per batch (fits the 8 slots)
_BCH_SLOT_BYTES = _SHIFT_N * 2  # one bf16 payload = one ws slot


@pl.jit(auto_mutex=True)
def buffer_channel_write_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                                sig: pl.Tensor[[_SIG_SLOTS], pl.DT_INT64],
                                src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                                out: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    """Two staged batches of six appends, one submit each, one drain covering both.

    Slots 6/7 stay unwritten so a stale or misplaced WQEBB from either batch shows
    up against the zeroed workspace."""
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _SHIFT_N], dtype=_SHIFT_DTYPE, target_memory=pl.MemorySpace.Vec)
        tg = pl.make_tile_group(type=tile_type, addrs=_SHIFT_N * 2, mutex_ids=[0])
        t2 = tg.current()
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        prev = (me + nr - 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me))
        base = ch.remote_ptr(ws)
        bch = pld.buffer_channel(ch, _BCH_UB_ADDR, _BCH_BYTES)
        for k in pl.range(_BCH_BATCH):
            bch.write(pl.addptr(base, k * _BCH_SLOT_BYTES), src)
        bch.submit()
        for k in pl.range(_BCH_BATCH):
            bch.write(pl.addptr(base, (k + 8) * _BCH_SLOT_BYTES), src)
        bch.submit()
        bch.drain()
        pl.atomic_add(pld.remote_tensor(win, sig, peer), me, 1)
        _wait_equal(sig, prev, 1, _WAIT_TIMEOUT)
        local_view = pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _SHIFT_N], dtype=_SHIFT_DTYPE)
        pl.load(t2, local_view, [0, 0])
        pl.store(out, t2, [0, 0])
        pld.barrier(win)


def buffer_channel_write_worker(rank, nrank):
    win, ws, sig, src, out = _shift_setup(rank, nrank, with_signal=True)
    buffer_channel_write_kernel[None, 1](win, ws, sig, src, out)
    torch.npu.synchronize()
    prev_val = float((rank - 1) % nrank)
    expected_slot = torch.full((_SHIFT_N,), prev_val, dtype=torch.bfloat16).npu()
    expected_gap = torch.zeros(_SHIFT_N, dtype=torch.bfloat16).npu()
    words = ws.view(torch.bfloat16)
    for base_slot in (0, 8):
        for k in range(_BCH_BATCH):
            s = base_slot + k
            got = words[s * _SHIFT_N:(s + 1) * _SHIFT_N]
            assert torch.equal(got, expected_slot), (
                f"[rank {rank}] buffer_channel write slot {s} stale: {got[0].item()}")
    for s in (6, 7):
        gap = words[s * _SHIFT_N:(s + 1) * _SHIFT_N]
        assert torch.equal(gap, expected_gap), (
            f"[rank {rank}] buffer_channel gap slot {s} unexpectedly written: {gap[0].item()}")
    assert torch.equal(out.cpu(), torch.full((1, _SHIFT_N), prev_val, dtype=torch.bfloat16)), (
        f"[rank {rank}] buffer_channel readback got {out.cpu()[0, :3].tolist()}")
    print(f"[rank {rank}] buffer_channel_write ok", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_buffer_channel_write(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(buffer_channel_write_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit(auto_mutex=True)
def buffer_channel_value_flush_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                                      fetch: pl.Tensor[[1], pl.DT_INT64]):
    """Stage three inline scalars plus one atomic into a single batch.

    The atomic is a two-WQEBB append (header + immediate payload), so its publish
    flags must land on the header, not on the payload; one submit publishes the whole
    batch and drain accounts exactly one CQE."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me))
        base = ch.remote_ptr(ws)
        bch = pld.buffer_channel(ch, _BCH_UB_ADDR, _BCH_BYTES)
        for k in pl.range(3):
            bch.write(pl.make_ptr(pl.addptr(base, k * 8), pl.DT_INT64), k + 1)
        bch.atomic_fetch_add(pl.make_ptr(pl.addptr(base, 32), pl.DT_INT64), fetch, 10)
        bch.submit()  # publishes the scalars and the atomic's two WQEBBs together
        bch.drain()
        pld.barrier(win)


def buffer_channel_value_flush_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    win = pld.create_window(group, memories=[(ws, _PROTOCOL)], links=_default_links(group))
    fetch = torch.zeros(1, dtype=torch.int64).npu()
    buffer_channel_value_flush_kernel[None, 1](win, ws, fetch)
    torch.npu.synchronize()
    words = ws.view(torch.int64)
    for k in range(3):
        assert words[k].item() == k + 1, (
            f"[rank {rank}] buffer_channel scalar slot {k} got {words[k].item()}, expected {k + 1}")
    assert words[4].item() == 10, (
        f"[rank {rank}] buffer_channel flushed counter got {words[4].item()}, expected 10")
    assert fetch.item() == 0, (
        f"[rank {rank}] buffer_channel fetch got {fetch.item()}, expected 0")
    print(f"[rank {rank}] buffer_channel_value_flush ok", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_buffer_channel_value_flush(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(buffer_channel_value_flush_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit(auto_mutex=True)
def buffer_channel_write_notify_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                                       sig: pl.Tensor[[_SIG_SLOTS], pl.DT_INT64],
                                       src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                                       out: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    """Stage a write-with-notify (two WQEBBs) and publish it with one submit.

    The signal must fire when the published batch completes, with no drain."""
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _SHIFT_N], dtype=_SHIFT_DTYPE, target_memory=pl.MemorySpace.Vec)
        tg = pl.make_tile_group(type=tile_type, addrs=_SHIFT_N * 2, mutex_ids=[0])
        t2 = tg.current()
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me))
        bch = pld.buffer_channel(ch, _BCH_UB_ADDR, _BCH_BYTES)
        bch.write_notify(ch.remote_ptr(ws), src, pl.addptr(ch.remote_ptr(sig), me), me + 1)
        bch.submit()
        prev = (me + nr - 1) % nr
        _wait_equal(sig, prev, prev + 1, _WAIT_TIMEOUT)
        local_view = pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _SHIFT_N], dtype=_SHIFT_DTYPE)
        pl.load(t2, local_view, [0, 0])  # my window now holds the previous rank's data
        pl.store(out, t2, [0, 0])
        pld.barrier(win)  # all writes completed before any rank exits


def buffer_channel_write_notify_worker(rank, nrank):
    win, ws, sig, src, out = _shift_setup(rank, nrank, with_signal=True)
    buffer_channel_write_notify_kernel[None, 1](win, ws, sig, src, out)
    torch.npu.synchronize()
    expected = torch.full((1, _SHIFT_N), float((rank - 1) % nrank), dtype=torch.bfloat16)
    assert torch.equal(out.cpu(), expected), (
        f"[rank {rank}] buffer_channel write_notify got {out.cpu()[0, :3].tolist()}..., "
        f"expected rank {(rank - 1) % nrank}'s data"
    )
    prev = (rank - 1) % nrank
    got_sig = sig.cpu()[prev].item()
    assert got_sig == prev + 1, f"[rank {rank}] buffer_channel signal slot got {got_sig}, expected {prev + 1}"
    print(f"[rank {rank}] buffer_channel_write_notify ok (signal {got_sig})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_buffer_channel_write_notify(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(buffer_channel_write_notify_worker, args=(nprocs,), nprocs=nprocs)


_RR_FLOATS = 24  # three 8-float SQEs per peer
_RR_SQE_FLOATS = 8
_RR_LO_UB = 0x2000  # channel scratch; array elements are CHANNEL_UB_BYTES apart
_RR_HI_UB = 0x3000  # buffer-channel staging ring
_RR_BUF_BYTES = 512  # staging ring for the three buffer-channel reduce-on-read SQEs
# Mixed magnitudes make the fp32 accumulation order observable: 2^24 has an ulp of
# 2, so adding two 1.0 contributions before it differs bitwise from adding them after.
_RR_MAG = (16777216.0, 1.0, 1.0)
# Strong placement + in-order completion + one CQE (odr=6, cqe set).
_RR_STRONG = int(pld.UrmaOption.ODR_STRONG | pld.UrmaOption.ODR_IN_ORDER_COMPLETION | pld.UrmaOption.CQE)


def _read_reduce_contribution(rank):
    return torch.tensor([[_RR_MAG[(rank + i) % len(_RR_MAG)] for i in range(_RR_FLOATS)]],
                        dtype=torch.float32)


@pl.jit(auto_mutex=True)
def read_reduce_ring_strong(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                            src_contrib: pl.Tensor[[1, _RR_FLOATS], pl.DT_FP32],
                            acc: pl.Tensor[[1, _RR_FLOATS], pl.DT_FP32]):
    """Accumulate two peers' contributions into a locally seeded fp32 accumulator.

    Each peer chain is a separate work queue, so strong placement only orders a
    chain internally; the two chains run concurrently and the fp32 adds may land
    in either order (hardware spec). The host accepts both legal orders."""
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _RR_FLOATS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        t = pl.make_tile(tile_type, addr=0)
        me, nr = win.rank(), win.nrank()
        prev = (me + nr - 1) % nr
        prev2 = (me + nr - 2) % nr
        lo = prev if prev < prev2 else prev2
        hi = prev2 if prev < prev2 else prev
        # Publish this rank's contribution into its own window row.
        pl.load(t, src_contrib, [0, 0])
        pl.store(pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _RR_FLOATS], dtype=pl.DT_FP32), t, [0, 0])
        pld.barrier(win)  # the seeds are visible to the peers' engines

        channels = pl.array(2, type=pld.Channel)
        channels[0].init(win.channel_at(index=_link_index(lo, me)), _RR_LO_UB)
        channels[1].init(win.channel_at(index=_link_index(hi, me)), _RR_LO_UB + pld.CHANNEL_UB_BYTES)
        src_lo = pl.make_ptr(channels[0].remote_ptr(ws), pl.DT_FP32)
        src_hi = pl.make_ptr(channels[1].remote_ptr(ws), pl.DT_FP32)
        acc0 = pl.make_tensor(pl.addptr(pl.make_ptr(acc), 0), [1, _RR_SQE_FLOATS], dtype=pl.DT_FP32)
        acc1 = pl.make_tensor(pl.addptr(pl.make_ptr(acc), _RR_SQE_FLOATS), [1, _RR_SQE_FLOATS],
                              dtype=pl.DT_FP32)
        acc2 = pl.make_tensor(pl.addptr(pl.make_ptr(acc), 2 * _RR_SQE_FLOATS), [1, _RR_SQE_FLOATS],
                              dtype=pl.DT_FP32)

        # Lower peer: strong boundary, relaxed interior. Publish the chain but do
        # not drain it — the higher chain must be in flight at the same time.
        channels[0].read_reduce(acc0, pl.addptr(src_lo, 0), op=pld.ReduceOp.SUM,
                                option=_RR_STRONG, submit=False)
        channels[0].read_reduce(acc1, pl.addptr(src_lo, _RR_SQE_FLOATS), op=pld.ReduceOp.SUM,
                                submit=False)
        channels[0].read_reduce(acc2, pl.addptr(src_lo, 2 * _RR_SQE_FLOATS), op=pld.ReduceOp.SUM,
                                option=_RR_STRONG)

        # Higher peer: same boundary pattern, published while the lower chain is
        # still in flight. No drain between the chains.
        channels[1].read_reduce(acc0, pl.addptr(src_hi, 0), op=pld.ReduceOp.SUM,
                                option=_RR_STRONG, submit=False)
        channels[1].read_reduce(acc1, pl.addptr(src_hi, _RR_SQE_FLOATS), op=pld.ReduceOp.SUM,
                                submit=False)
        channels[1].read_reduce(acc2, pl.addptr(src_hi, 2 * _RR_SQE_FLOATS), op=pld.ReduceOp.SUM,
                                option=_RR_STRONG)
        # Separate per-peer queues: either fp32 add order is legal; anything else
        # is a data-path bug.
        channels[0].drain()
        channels[1].drain()
        pld.barrier(win)


def read_reduce_ring_strong_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    win = pld.create_window(group, memories=[(ws, _PROTOCOL)], links=_default_links(group))
    contrib = _read_reduce_contribution(rank).npu()
    acc = contrib.clone()
    read_reduce_ring_strong[None, 1](win, ws, contrib, acc)
    torch.npu.synchronize()

    peers = sorted([(rank - 1) % nrank, (rank - 2) % nrank])
    # Separate per-peer queues: either fp32 add order is legal; anything else
    # is a data-path bug.
    ref_lo_hi = _read_reduce_contribution(rank) + _read_reduce_contribution(peers[0]) \
        + _read_reduce_contribution(peers[1])
    ref_hi_lo = _read_reduce_contribution(rank) + _read_reduce_contribution(peers[1]) \
        + _read_reduce_contribution(peers[0])
    got = acc.cpu()
    legal = (got == ref_lo_hi) | (got == ref_hi_lo)
    assert legal.all(), (
        f"[rank {rank}] read_reduce mismatch at {legal.logical_not().nonzero()[:4].tolist()}; "
        f"got {got.flatten()[:6].tolist()}, legal {ref_lo_hi.flatten()[:6].tolist()} or "
        f"{ref_hi_lo.flatten()[:6].tolist()} (peers {peers})")
    print(f"[rank {rank}] read_reduce_ring_strong ok (peers {peers})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_read_reduce_ring_strong(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    # The kernel reduces from the two predecessor peers; with fewer than 3 ranks
    # prev2 == me and a plan has no link to the local rank.
    if nprocs < 3:
        print(f"[read_reduce_ring_strong] skipped: needs at least 3 ranks, {nprocs} visible", flush=True)
        return
    torch.multiprocessing.spawn(read_reduce_ring_strong_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit(auto_mutex=True)
def buffer_channel_read_reduce_ring(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                                    src_contrib: pl.Tensor[[1, _RR_FLOATS], pl.DT_FP32],
                                    acc: pl.Tensor[[1, _RR_FLOATS], pl.DT_FP32]):
    """Stage three reduce-on-read SQEs in one buffer batch and check the result.

    The base channel pulls the predecessor's seeded row; the buffer channel stages the
    three reductions, publishes them with a single submit (fence+cqe on the last WQEBB)
    and drains. The accumulator is verified bitwise against the host reference."""
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _RR_FLOATS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        t = pl.make_tile(tile_type, addr=0)
        me, nr = win.rank(), win.nrank()
        prev = (me + nr - 1) % nr
        pl.load(t, src_contrib, [0, 0])
        pl.store(pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _RR_FLOATS], dtype=pl.DT_FP32), t, [0, 0])
        pld.barrier(win)  # the seed is visible to the peer's engine

        ch = pld.channel(win, _RR_LO_UB, index=_link_index(prev, me))
        bch = pld.buffer_channel(ch, _RR_HI_UB, _RR_BUF_BYTES)
        src = pl.make_ptr(ch.remote_ptr(ws), pl.DT_FP32)
        acc0 = pl.make_tensor(pl.addptr(pl.make_ptr(acc), 0), [1, _RR_SQE_FLOATS], dtype=pl.DT_FP32)
        acc1 = pl.make_tensor(pl.addptr(pl.make_ptr(acc), _RR_SQE_FLOATS), [1, _RR_SQE_FLOATS],
                              dtype=pl.DT_FP32)
        acc2 = pl.make_tensor(pl.addptr(pl.make_ptr(acc), 2 * _RR_SQE_FLOATS), [1, _RR_SQE_FLOATS],
                              dtype=pl.DT_FP32)
        bch.read_reduce(acc0, pl.addptr(src, 0), op=pld.ReduceOp.SUM)
        bch.read_reduce(acc1, pl.addptr(src, _RR_SQE_FLOATS), op=pld.ReduceOp.SUM)
        bch.read_reduce(acc2, pl.addptr(src, 2 * _RR_SQE_FLOATS), op=pld.ReduceOp.SUM)
        bch.submit()
        bch.drain()
        pld.barrier(win)


def buffer_channel_read_reduce_ring_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device='npu')
    win = pld.create_window(group, memories=[(ws, _PROTOCOL)], links=_default_links(group))
    contrib = _read_reduce_contribution(rank).npu()
    acc = contrib.clone()
    buffer_channel_read_reduce_ring[None, 1](win, ws, contrib, acc)
    torch.npu.synchronize()
    prev = (rank - 1) % nrank
    ref = _read_reduce_contribution(rank) + _read_reduce_contribution(prev)
    got = acc.cpu()
    assert torch.equal(got, ref), (
        f"[rank {rank}] bch.read_reduce mismatch at {(got != ref).nonzero()[:4].tolist()}; "
        f"got {got.flatten()[:6].tolist()}, expected {ref.flatten()[:6].tolist()} (peer {prev})")
    print(f"[rank {rank}] buffer_channel_read_reduce_ring ok (peer {prev})", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_buffer_channel_read_reduce_ring(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(buffer_channel_read_reduce_ring_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit(auto_mutex=True)
def buffer_channel_read_reduce_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                                      src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                                      out: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE],
                                      fetch: pl.Tensor[[1], pl.DT_INT64]):
    """Stage an engine read and a reduction in one batch and publish them together.

    Every rank seeds its own window row through the UB_MEM view, then the batch pulls
    the predecessor's row into ``out`` and reduces this rank's value into the
    predecessor's second slot. Both results are verified after a barrier."""
    with pl.section_vector():
        tile_type = pl.TileType(shape=[1, _SHIFT_N], dtype=_SHIFT_DTYPE, target_memory=pl.MemorySpace.Vec)
        tg = pl.make_tile_group(type=tile_type, addrs=_SHIFT_N * 2, mutex_ids=[0])
        t2 = tg.current()
        me, nr = win.rank(), win.nrank()
        prev = (me + nr - 1) % nr
        pl.load(t2, src, [0, 0])
        pl.store(pl.make_tensor(pld.remote_ptr(win, ws, me), [1, _SHIFT_N], dtype=_SHIFT_DTYPE), t2, [0, 0])
        pld.barrier(win)  # my seed row is visible to the peers' engines
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(prev, me))
        bch = pld.buffer_channel(ch, _BCH_UB_ADDR, _BCH_BYTES)
        peer_ws = ch.remote_ptr(ws)
        bch.read(out, peer_ws)
        bch.write_reduce(pl.make_ptr(pl.addptr(peer_ws, _BCH_SLOT_BYTES), _SHIFT_DTYPE), src, op=pld.ReduceOp.SUM)
        bch.atomic_cas(pl.make_ptr(pl.addptr(peer_ws, 2 * _BCH_SLOT_BYTES), pl.DT_INT64), fetch, 0, me + 1)
        bch.submit()
        bch.drain()
        pld.barrier(win)  # all engine writes complete before any host readback


def buffer_channel_read_reduce_worker(rank, nrank):
    win, ws, src, out = _shift_setup(rank, nrank)
    fetch = torch.zeros(1, dtype=torch.int64).npu()
    buffer_channel_read_reduce_kernel[None, 1](win, ws, src, out, fetch)
    torch.npu.synchronize()
    got_read = out.cpu()
    expected_read = torch.full((1, _SHIFT_N), float((rank - 1) % nrank), dtype=torch.bfloat16)
    assert torch.equal(got_read, expected_read), (
        f"[rank {rank}] buffer_channel read got {got_read[0, :3].tolist()}..., expected rank "
        f"{(rank - 1) % nrank}'s row")
    got_reduce = ws.view(torch.bfloat16)[_SHIFT_N:2 * _SHIFT_N].cpu()
    expected_reduce = torch.full((_SHIFT_N,), float((rank + 1) % nrank), dtype=torch.bfloat16)
    assert torch.equal(got_reduce, expected_reduce), (
        f"[rank {rank}] buffer_channel reduce got {got_reduce[:3].tolist()}..., expected rank "
        f"{(rank + 1) % nrank}'s value")
    got_cas = ws.view(torch.int64)[2 * _BCH_SLOT_BYTES // 8].item()
    expected_cas = (rank + 1) % nrank + 1
    assert got_cas == expected_cas, (
        f"[rank {rank}] buffer_channel cas slot got {got_cas}, expected {expected_cas}")
    assert fetch.item() == 0, f"[rank {rank}] buffer_channel cas fetch got {fetch.item()}, expected 0"
    print(f"[rank {rank}] buffer_channel_read_reduce ok", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_buffer_channel_read_reduce(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(buffer_channel_read_reduce_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit(auto_mutex=True)
def buffer_channel_atomic32_kernel(win: pld.Window, words: pl.Tensor[[_SIG_SLOTS], pl.DT_INT32],
                                   fetch: pl.Tensor[[1], pl.DT_INT32]):
    """Staged 32-bit FAA and CAS: both immediates must survive the payload zero-fill."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me))
        bch = pld.buffer_channel(ch, _BCH_UB_ADDR, _BCH_BYTES)
        target = ch.remote_ptr(words)
        bch.atomic_fetch_add(target, fetch, 3)
        bch.atomic_cas(target, fetch, 4, 7)
        bch.submit()
        bch.drain()
        pld.barrier(win)


def buffer_channel_atomic32_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    words = torch.ones(_SIG_SLOTS, dtype=torch.int32, device='npu')
    win = pld.create_window(group, memories=[(words, _PROTOCOL)], links=_default_links(group))
    fetch = torch.zeros(1, dtype=torch.int32, device='npu')
    buffer_channel_atomic32_kernel[None, 1](win, words, fetch)
    torch.npu.synchronize()
    got = words.cpu()[0].item()
    assert got == 7, f"[rank {rank}] staged int32 word got {got}, expected 7"
    got_fetch = fetch.cpu()[0].item()
    assert got_fetch == 4, f"[rank {rank}] staged int32 cas fetch got {got_fetch}, expected 4"
    print(f"[rank {rank}] buffer_channel_atomic32 ok (word 7, fetch 4)", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_buffer_channel_atomic32(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(buffer_channel_atomic32_worker, args=(nprocs,), nprocs=nprocs)


@pl.jit(auto_mutex=True)
def channel_lock_kernel(win: pld.Window, ws: pl.Tensor[[_WS_BYTES], pl.DT_UINT8],
                        src: pl.Tensor[[1, _SHIFT_N], _SHIFT_DTYPE]):
    """Every AIV of the rank writes one slot of the successor's window under the lock.

    The channel is a per-peer jetty shared by all AIVs, so lock/unlock serialize the SQ
    producers; the reload at lock and the publish at unlock keep each AIV's cached head
    in step with the shared counter."""
    with pl.section_vector():
        me, nr = win.rank(), win.nrank()
        peer = (me + 1) % nr
        aiv = pl.get_block_idx()
        ch = pld.channel(win, _CH_UB_ADDR, index=_link_index(peer, me))
        ch.lock()
        ch.write(pl.addptr(ch.remote_ptr(ws), aiv * _BCH_SLOT_BYTES), src, submit=False)
        ch.submit()
        ch.drain()
        ch.unlock()
        pld.barrier(win)


def channel_lock_worker(rank, nrank):
    win, ws, src, out = _shift_setup(rank, nrank)
    channel_lock_kernel[None, 4](win, ws, src)
    torch.npu.synchronize()
    words = ws.view(torch.bfloat16)
    expected = torch.full((_SHIFT_N,), float((rank - 1) % nrank), dtype=torch.bfloat16)
    for aiv in range(4):
        got = words[aiv * _SHIFT_N:(aiv + 1) * _SHIFT_N].cpu()
        assert torch.equal(got, expected), (
            f"[rank {rank}] lock slot {aiv} got {got[:3].tolist()}..., expected rank "
            f"{(rank - 1) % nrank}'s value")
    print(f"[rank {rank}] channel_lock ok (4 AIVs)", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_channel_lock(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    torch.multiprocessing.spawn(channel_lock_worker, args=(nprocs,), nprocs=nprocs)


# --- Explicit link plan grouping ------------------------------------------------------


@pl.jit(auto_mutex=True)
def explicit_index2_kernel(win: pld.Window, inbox: pl.Tensor[[_ST_MAX_RANKS], pl.DT_INT64],
                           idx: pl.DT_INT64):
    with pl.section_vector():
        me = win.rank()
        ch = pld.channel(win, _CH_UB_ADDR, index=idx)
        dst = ch.remote_ptr(inbox)
        ch.write(dst, 100 + me)
        ch.drain()
        pld.barrier(win)


def explicit_grouping_worker(rank, nrank, grouping):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    links = [group_links[0] for group_links in _default_links(group)]
    # Symmetric 4-rank plan: duplicate pairs 0-1 and 2-3, single pairs 0-2 and 1-3.
    a, b = {0: (0, 1), 1: (0, 2), 2: (2, 0), 3: (2, 1)}[rank]
    links = [links[a], links[a], links[b]]
    plan = [[links[0], links[1]], [links[2]]] if grouping == "shared" else [[link] for link in links]
    pld.validate_links(group, plan)

    inbox = torch.full((_ST_MAX_RANKS,), -1, dtype=torch.int64).npu()
    win = pld.create_window(group, memories=[(inbox, _PROTOCOL)], links=plan)
    explicit_index2_kernel[None, 1](win, inbox, 2)
    torch.npu.synchronize()
    sender = (rank + 2) % nrank
    got = inbox.cpu().tolist()
    assert got[0] == 100 + sender and got[1:] == [-1] * (_ST_MAX_RANKS - 1), (
        f"[rank {rank}] {grouping} index 2 wrote {got}, expected sender {sender}"
    )
    print(f"[rank {rank}] explicit {grouping} grouping index 2 ok", flush=True)
    win.close()
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_explicit_link_plan_groupings(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    if nprocs < 4:
        print(f"[explicit grouping] skipped: needs 4 ranks, {nprocs} visible", flush=True)
        return
    for grouping in ("per_group", "shared"):
        torch.multiprocessing.spawn(explicit_grouping_worker, args=(nprocs, grouping), nprocs=nprocs)


def deadlock_plan_worker(rank, nrank):
    torch.npu.set_device(rank)
    group = init_dist(rank, nrank)
    plan = _default_links(group)
    link_of = {queue[0].dst.rank: queue[0] for queue in plan}

    # Ring order: every rank's first group pairs with the next rank's last group.
    ring = [[link_of[(rank + offset) % nrank]] for offset in range(1, nrank)]
    with pytest.raises(ValueError, match="deadlock"):
        pld.validate_links(group, ring)

    pld.validate_links(group, plan)
    print(f"[rank {rank}] ring plan rejected, ascending plan accepted", flush=True)
    dist.destroy_process_group()


@pytest.mark.skip(reason="distributed python case")
@pytest.mark.world_size(4)
def test_explicit_link_plan_deadlock(world_size: int = 4):
    nprocs = min(world_size, torch.npu.device_count())
    if nprocs < 3:
        print(f"[explicit deadlock] skipped: needs 3+ ranks, {nprocs} visible", flush=True)
        return
    torch.multiprocessing.spawn(deadlock_plan_worker, args=(nprocs,), nprocs=nprocs)


if __name__ == '__main__':
    test_create_window()
    test_window_probe()
    test_create_window_layer()
    test_window_barrier()
    test_window_barrier_rounds()
    test_window_barrier_rounds_single_aiv()
    test_local_roundtrip()
    test_shift_load_right()
    test_shift_load_left()
    test_shift_load_right_urma()
    test_shift_load_left_urma()
    test_subgroup_ubmem()
    test_subgroup_urma()
    test_write_submit()
    test_write_value()
    test_two_regions()
    test_write_signal_composed()
    test_write_notify()
    test_write_notify_post()
    test_channel_read_ring()
    test_try_drain()
    test_channel_cursors()
    test_channel_nop()
    test_write_reduce_sum_max_min()
    test_atomic_add_cas_race()
    test_atomic_faa_loop()
    test_all_gather_signals()
    test_all_reduce()
    test_remote_ptr()
    test_atomics()
    test_buffer_channel_write()
    test_buffer_channel_value_flush()
    test_buffer_channel_write_notify()
    test_buffer_channel_read_reduce()
    test_read_reduce_ring_strong()
    test_buffer_channel_read_reduce_ring()
    test_buffer_channel_atomic32()
    test_channel_lock()
    test_explicit_link_plan_groupings()
    test_explicit_link_plan_deadlock()
