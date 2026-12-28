#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CCE emission for the pointer-based distributed window API.

Remote transfers now spell ``pl.load``/``pl.store`` over a ``pl.make_tensor`` view of
``pld.remote_ptr``, and channel writes take pointers resolved by
``ch.remote_ptr``. These tests pin the generated device calls.
"""

import pypto_pro.language as pl
import pypto_pro.language.distribute as pld
from test_common import capture_codegen_targets


def _compile_to_cce(kernel, arch: str = "3510") -> str:
    from pypto_pro.runtime.jit import _add_kernel_header, _assemble_cv_source
    from pypto_pro.runtime.platform import normalize_arch

    cube, vector = capture_codegen_targets(kernel, normalize_arch(arch), "")
    return _add_kernel_header(_assemble_cv_source(cube, vector)).content


@pl.jit(arch="3510", auto_mutex=False, enable_debug_print=False)
def _dist_pointer_codegen_kernel(
    win: pld.Window,
    ws: pl.Tensor[[4096], pl.DT_UINT8],
    sig: pl.Tensor[[16], pl.DT_INT64],
    sig32: pl.Tensor[[16], pl.DT_INT32],
    src: pl.Tensor[[8, 16], pl.DT_BF16],
    out: pl.Tensor[[8, 16], pl.DT_BF16],
    out2: pl.Tensor[[1], pl.DT_INT64],
    out2f: pl.Tensor[[1, 8], pl.DT_FP32],
):
    with pl.section_vector():
        pl.printf("Window kernel debug checkpoint\n")
        me = win.rank()
        nr = win.nrank()
        peer = (me + 1) % nr
        rptr = pld.remote_ptr(win, ws, peer)
        view = pl.make_tensor(rptr, [8, 16], dtype=pl.DT_BF16)
        t = pl.make_tile(pl.TileType(shape=[8, 16], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec), addr=0)
        pl.load(t, view, [0, 0])
        pl.store(view, t, [0, 0], atomic=pl.AtomicType.AtomicAdd)
        a64 = pl.make_tensor(rptr + 0, [1], dtype=pl.DT_INT64)
        out2[0] = pl.atomic_add(a64, 0, 1)

        # Signals are plain user memory: a one-element view over the slot is what the
        # frontend atomics address, and the pointer decides local vs remote.
        local_slot = pl.make_tensor(pl.make_ptr(sig) + me, [1], dtype=pl.DT_INT64)
        pl.atomic_exch(local_slot, 0, 1)
        while True:
            if local_slot[0] >= 1:
                break
        # The signal word width follows the view's element type.
        sig32_slot = pl.make_tensor(pl.make_ptr(sig32), [1], dtype=pl.DT_INT32)
        pl.atomic_exch(sig32_slot, 0, 1)
        while True:
            if sig32_slot[0] >= 1:
                break

        ch = pld.channel(win, 0x2000, index=peer)
        wptr = ch.remote_ptr(ws)
        sig_rptr = ch.remote_ptr(sig)
        sig_peer = pl.make_tensor(sig_rptr + me, [1], dtype=pl.DT_INT64)
        pl.atomic_add(sig_peer, 0, 1)
        ch.lock()
        ch.write(wptr, src, submit=False)
        ch.submit()
        ch.write(pl.make_ptr(wptr + 64, pl.DT_INT64), 7)
        ch.write_notify(wptr, src, sig_rptr + me, me + 1)
        ch.nop()
        ch.unlock()
        ch.read(out, wptr + 512)
        ch.write_reduce(pl.make_ptr(wptr + 768, pl.DT_FP32), out2f, op=pld.ReduceOp.SUM)
        ch.read_reduce(out2f, pl.make_ptr(wptr + 896, pl.DT_FP32), op=pld.ReduceOp.SUM)
        ch.atomic_fetch_add(pl.make_ptr(wptr + 1024, pl.DT_INT64), out2, 1)
        ch.atomic_cas(pl.make_ptr(wptr + 1032, pl.DT_INT64), out2, 0, 1)
        ch.drain()
        ch_ticket = ch.submit()
        while True:
            if ch.try_drain(max=8) == ch_ticket:
                break
        bch = pld.buffer_channel(ch, 0x4000, 256)
        bch.write(wptr, src)
        bch.write(pl.make_ptr(wptr + 64, pl.DT_INT64), 7)
        bch.write_notify(wptr, src, sig_rptr + me, me + 1)
        bch.submit()
        bch.read(out, wptr + 512)
        bch.atomic_fetch_add(pl.make_ptr(wptr + 1024, pl.DT_INT64), out2, 1)
        bch.write_reduce(pl.make_ptr(wptr + 768, pl.DT_FP32), out2f, op=pld.ReduceOp.SUM)
        bch.read_reduce(out2f, pl.make_ptr(wptr + 896, pl.DT_FP32), op=pld.ReduceOp.SUM)
        bch.atomic_cas(pl.make_ptr(wptr + 1032, pl.DT_INT64), out2, 0, 1)
        bch.nop()
        bch.submit()
        bch.drain()
        bch_ticket = bch.submit()
        while True:
            if bch.try_drain() == bch_ticket:
                break
        ch2 = pld.channel(win, 0x3000, index=peer)
        ch2.write(ch2.remote_ptr(ws) + 256, src, option=pld.UrmaOption.CQE)
        ch2.drain()
        # Queue cursors, statement-form positioned submit and targeted drains.
        if ch.sq_pi() + ch.sq_depth() == 0:
            ch.submit(num_wqebb=0, num_cqe=0)
        ch.drain(target=ch.cq_pi())
        bch.drain(target=ch.cq_pi())
        pld.barrier(win, timeout=5000000000)
        pl.store(out, t, [0, 0])


@pl.vector_function(mode="simt")
def _remote_view_callee(win, buf):
    peer = (win.rank() + 1) % win.nrank()
    signal = pld.remote_tensor(win, buf, peer)
    tid = pl.simt.linear_thread_idx()
    pl.simt.atomic_add(signal, [tid], 1)


@pl.vector_function(mode="simt", max_threads=8)
def _remote_view_vf(win, buf):
    _remote_view_callee(win, buf)


@pl.jit(auto_mutex=False)
def _dist_simt_window_codegen_kernel(win: pld.Window, buf: pl.Tensor[[8], pl.DT_INT32]):
    with pl.section_vector():
        _remote_view_vf[8](win, buf)


@pl.jit(mode="simt", max_threads=8)
def _dist_simt_window_pure_kernel(win: pld.Window, buf: pl.Tensor[[8], pl.DT_INT32]):
    peer = (win.rank() + 1) % win.nrank()
    signal = pld.remote_tensor(win, buf, peer)
    tid = pl.simt.linear_thread_idx()
    pl.simt.atomic_add(signal, [tid], 1)


def test_generated_source_matches_golden(assert_golden):
    assert_golden(_compile_to_cce(_dist_pointer_codegen_kernel), "cce")


def test_simt_vf_window_remote_codegen(assert_golden):
    assert_golden(_compile_to_cce(_dist_simt_window_codegen_kernel), "cce")


def test_simt_kernel_window_remote_codegen(assert_golden):
    assert_golden(_compile_to_cce(_dist_simt_window_pure_kernel), "cce")


# --- RoCE channel plane -----------------------------------------------------------------


@pl.jit(arch="3510", auto_mutex=False)
def _roce_channel_codegen_kernel(
    win: pld.Window,
    buf: pl.Tensor[[1, 8], pl.DT_INT32],
    dst: pl.Tensor[[1], pl.DT_INT64],
    fetch: pl.Tensor[[1], pl.DT_INT64],
):
    with pl.section_vector():
        ch = pld.channel(win, 0x2000, index=1, protocol=pld.Protocol.ROCE)
        rptr = ch.remote_ptr(buf)
        ch.write(rptr, buf)
        ch.atomic_fetch_add(ch.remote_ptr(dst), fetch, 5)
        ch.drain()
        bch = pld.buffer_channel(ch, 0x3000, 512)
        bch.write(rptr, buf)
        bch.submit()
        ch2 = pld.RoceChannel()
        ch2.init(win.channel_at(0), 0x2400)
        bch2 = pld.RoceBufferChannel()
        bch2.init(ch2, 0x3400, 256)
        bch2.write(ch2.remote_ptr(buf), buf)


def test_roce_channel_codegen(assert_golden):
    assert_golden(_compile_to_cce(_roce_channel_codegen_kernel), "cce")
