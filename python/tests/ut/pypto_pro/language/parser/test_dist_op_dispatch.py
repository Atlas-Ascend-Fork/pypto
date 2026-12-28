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

import enum
import os
from pathlib import Path
import re

from pypto_pro import ir
from pypto_pro._errors import InvalidArgument, InvalidOperation, InvalidShape, InvalidType, InvalidVal
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld
from pypto_pro.runtime.kernel import parse_target_program
from pypto_pro.runtime.platform import NpuArch
import pytest
from test_common import assert_ir_matches_dump, capture_codegen_targets

_GOLDEN_DIR = Path(__file__).parent / "test_dist_op_dispatch_ir"


def _parse(kernel, target=ir.SectionKind.Vector):
    program = parse_target_program(kernel, target).program
    return program.get_function(kernel.__name__)


def _assert_ir(kernel, golden_name):
    """Whole parsed function text (memref ids normalized) vs the ``.pypto`` golden."""
    func = _parse(kernel)
    assert isinstance(func, ir.Function)
    printed = re.sub(r"memref_id=\d+", "memref_id=<id>", str(func))
    golden_path = _GOLDEN_DIR / f"{golden_name}.pypto"
    if os.environ.get("PYPTO_RENDER_IR"):
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(printed.rstrip("\n") + "\n", encoding="utf-8")
        return
    assert printed.rstrip("\n") == golden_path.read_text(encoding="utf-8").rstrip("\n")


# =============================================================================
# Protocol — the pld-level region access-tier selector
# =============================================================================


def test_protocol_enum_members():
    assert pld.Protocol.UB_MEM == 1
    assert pld.Protocol.URMA == 2
    assert pld.Protocol.ROCE == 4
    assert {m.name for m in pld.Protocol} == {"UB_MEM", "URMA", "ROCE"}
    assert issubclass(pld.Protocol, enum.IntFlag)
    assert int(pld.Protocol.UB_MEM | pld.Protocol.URMA) == 3
    assert int(pld.Protocol.URMA | pld.Protocol.ROCE) == 6


# =============================================================================
# UrmaOption — the WQE control flag set (mirrors hcomm WqeEntry)
# =============================================================================


def test_urma_option_enum_members():
    assert issubclass(pld.UrmaOption, enum.IntFlag)
    assert set(pld.UrmaOption.__members__) == {
        "ODR_NONE", "ODR_RELAX", "ODR_STRONG", "ODR_IN_ORDER_COMPLETION",
        "FENCE", "CQE", "DEFAULT",
    }
    assert int(pld.UrmaOption.ODR_NONE) == 0
    assert int(pld.UrmaOption.ODR_RELAX) == 1 << 0
    assert int(pld.UrmaOption.ODR_STRONG) == 1 << 1
    assert int(pld.UrmaOption.ODR_IN_ORDER_COMPLETION) == 1 << 2
    assert int(pld.UrmaOption.FENCE) == 1 << 3
    assert int(pld.UrmaOption.CQE) == 1 << 5
    assert int(pld.UrmaOption.DEFAULT) == 0x2D


# =============================================================================
# Lowering — one kernel covering the whole pld surface, one golden
# =============================================================================


def test_dist_ir():
    """Barrier, remote_ptr, channel and buffer-channel forms lower to one IR shape."""

    @pl.jit(arch="3510", auto_mutex=False)
    def kernel(win: pld.Window, buf: pl.Tensor[[1, 8], pl.DT_INT32],
               wide: pl.Tensor[[8, 16], pl.DT_BF16], acc: pl.Tensor[[1, 8], pl.DT_BF16],
               dst64: pl.Tensor[[1, 8], pl.DT_INT64], fetch: pl.Tensor[[1], pl.DT_INT64],
               sig: pl.Tensor[[16], pl.DT_INT64], workspace: pl.Ptr[pl.DT_INT32]):
        with pl.section_vector():
            # barrier: defaults, flush_store spelling, positional/keyword/None/zero timeouts.
            pld.barrier(win)
            pld.barrier(win, flush_store=False)
            pld.barrier(win, 1000)
            pld.barrier(win, timeout=5000000000, flush_store=True)
            pld.barrier(win, timeout=None)
            pld.barrier(win, timeout=0)

            # remote_ptr: tensor, pointer parameter, arithmetic, interior pointer.
            tile = pl.make_tile(
                pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=0)
            ptr = pld.remote_ptr(win, buf, 1)
            pl.load(tile, pl.make_tensor(ptr + 8, [1, 8], dtype=pl.DT_INT32), [0, 0])
            pl.printf("%p\n", pld.remote_ptr(win, workspace, 1))
            off = pld.remote_ptr(win, buf, 1) + 4
            pl.load(tile, pl.make_tensor(off, [1, 8], dtype=pl.DT_INT32), [0, 0])
            pl.printf("%p\n", pld.remote_ptr(win, pl.make_ptr(buf) + 8, 1))

            # channel: transfers, reduces, atomics, notify, options, lock, cursors,
            # positioned submit and targeted drains.
            ch = pld.channel(win, 64, index=1)
            rptr = ch.remote_ptr(buf)
            ch.write(rptr, buf, submit=False)
            ch_ticket = ch.submit()
            ch.drain()
            ch.write(rptr, 7)
            ch.write(ch.remote_ptr(dst64), 7)
            ch.read(buf, rptr, submit=False, timeout=5000000000)
            ch.write_reduce(ch.remote_ptr(acc), acc, op=pld.ReduceOp.MAX)
            ch.read_reduce(acc, ch.remote_ptr(acc), op=pld.ReduceOp.SUM, submit=False, timeout=101)
            ch.atomic_fetch_add(ch.remote_ptr(dst64), fetch, 5, submit=False, timeout=101)
            ch.atomic_cas(ch.remote_ptr(dst64), fetch, 3, 4)
            ch.write_notify(rptr, buf, ch.remote_ptr(sig) + 2, 5)
            ch.write_notify(rptr, buf, ch.remote_ptr(sig) + 2, 5, submit=False)
            ch.nop()
            ch.lock()
            ch.write(rptr, buf, submit=False)
            ch.submit()
            ch.drain()
            ch.unlock()
            while True:
                if ch.try_drain(max=8) == ch_ticket:
                    break
            pi = ch.sq_pi()
            ci = ch.sq_ci()
            sd = ch.sq_depth()
            cpi = ch.cq_pi()
            cci = ch.cq_ci()
            cd = ch.cq_depth()
            p0 = ch.submit()
            p1 = ch.submit(num_wqebb=1, num_cqe=0)
            p2 = ch.submit(num_wqebb=2, num_cqe=1)
            ch.submit(num_wqebb=None, num_cqe=None)
            ch.drain()
            ch.drain(timeout=None)
            ch.drain(timeout=5000000000)
            ch.drain(target=None, timeout=None)
            ch.drain(target=pi + ci + sd + cpi + cci + cd + p0 + p1 + p2)
            ch.write(ch.remote_ptr(wide), wide, option=pld.UrmaOption.CQE)
            ch.write_notify(ch.remote_ptr(wide), wide, ch.remote_ptr(sig), 1, option=pld.UrmaOption.CQE)

            # buffer channel: every append form, batch publish and both drain forms.
            bch = pld.buffer_channel(ch, 512, 512)
            bch.write(rptr, buf)
            bch.write(rptr, 7)
            bch.read(buf, rptr)
            bch.write_reduce(ch.remote_ptr(acc), acc, op=pld.ReduceOp.SUM)
            bch.read_reduce(acc, ch.remote_ptr(acc), op=pld.ReduceOp.SUM)
            bch.atomic_fetch_add(ch.remote_ptr(dst64), fetch, 3)
            bch.atomic_cas(ch.remote_ptr(dst64), fetch, 0, 3)
            bch.write_notify(rptr, buf, pl.make_ptr(sig) + 1, 5)
            bch.nop()
            bch.write(rptr, buf, option=pld.UrmaOption.DEFAULT)
            bch_ticket = bch.submit()
            bch.submit(timeout=5000000000)
            bch.submit(timeout=None)
            bch.drain()
            bch.drain(target=None, timeout=None)
            bch.drain(target=ch.cq_pi())
            while True:
                if bch.try_drain() == bch_ticket:
                    break

    _assert_ir(kernel, "test_dist_ir")


def test_dist_roce_ir():
    """RoCE channel and buffer-channel forms lower to the RoCE struct types."""

    @pl.jit(arch="3510", auto_mutex=False)
    def kernel(win: pld.Window, buf: pl.Tensor[[1, 8], pl.DT_INT32],
               dst: pl.Tensor[[1], pl.DT_INT64], fetch: pl.Tensor[[1], pl.DT_INT64]):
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
            bch2.write(rptr, buf)

    _assert_ir(kernel, "test_dist_roce_ir")


def test_dist_simt_remote_ir():
    """SIMT VF and standalone SIMT kernels accept Window and remote tensor views."""

    @pl.vector_function(mode="simt")
    def publish_callee(win, buf):
        peer = (win.rank() + 1) % win.nrank()
        signal = pld.remote_tensor(win, buf, peer)
        tid = pl.simt.linear_thread_idx()
        pl.simt.atomic_add(signal, [tid], 1)

    @pl.vector_function(mode="simt", max_threads=8)
    def publish(win, buf):
        publish_callee(win, buf)

    @pl.jit(auto_mutex=False)
    def mixed_kernel(win: pld.Window, buf: pl.Tensor[[8], pl.DT_INT32]):
        with pl.section_vector():
            publish[8](win, buf)

    @pl.jit(mode="simt", max_threads=8)
    def simt_kernel(win: pld.Window, buf: pl.Tensor[[8], pl.DT_INT32]):
        peer = (win.rank() + 1) % win.nrank()
        signal = pld.remote_tensor(win, buf, peer)
        tid = pl.simt.linear_thread_idx()
        pl.simt.atomic_add(signal, [tid], 1)

    mixed_program = parse_target_program(mixed_kernel, ir.SectionKind.Vector).program
    assert_ir_matches_dump(mixed_program, _GOLDEN_DIR / "test_dist_simt_remote_vf.pypto")

    simt_program = parse_target_program(simt_kernel, ir.SectionKind.Vector).program
    assert_ir_matches_dump(simt_program, _GOLDEN_DIR / "test_dist_simt_remote_kernel.pypto")


# =============================================================================
# Parse-time errors — table driven
# =============================================================================


@pl.jit(arch="3510", auto_mutex=False)
def barrier_timeout_not_const(win: pld.Window, i: pl.Tensor[[1], pl.DT_INT64]):
    with pl.section_vector():
        pld.barrier(win, i[0])


@pl.jit(arch="3510", auto_mutex=False)
def barrier_timeout_negative(win: pld.Window):
    with pl.section_vector():
        pld.barrier(win, timeout=-1)


@pl.jit(arch="3510", auto_mutex=False)
def barrier_sync_local_removed(win: pld.Window):
    with pl.section_vector():
        pld.barrier(win, sync_local=False)


@pl.jit(arch="3510", auto_mutex=False)
def remote_ptr_non_region(win: pld.Window, buf: pl.Tensor[[1, 8], pl.DT_INT32]):
    with pl.section_vector():
        pld.remote_ptr(win, 7, 1)


@pl.jit(arch="3510", auto_mutex=False)
def channel_read_remote_dst(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT32],
                                 src: pl.Tensor[[1, 8], pl.DT_INT32]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.read(ch.remote_ptr(dst), ch.remote_ptr(src))


@pl.jit(arch="3510", auto_mutex=False)
def channel_read_strided_dst(win: pld.Window, dst: pl.Tensor[[1, 16], pl.DT_INT32],
                                  src: pl.Tensor[[1, 8], pl.DT_INT32]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.read(pl.make_tensor(dst, [1, 8], [16, 1]), ch.remote_ptr(src))


@pl.jit(arch="3510", auto_mutex=False)
def channel_write_strided_src(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT32],
                                   src: pl.Tensor[[1, 16], pl.DT_INT32]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.write(ch.remote_ptr(dst), pl.make_tensor(src, [1, 8], [16, 1]))


@pl.jit(arch="3510", auto_mutex=False)
def channel_write_reduce_dtype(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT64],
                                    src: pl.Tensor[[1, 8], pl.DT_INT64]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.write_reduce(ch.remote_ptr(dst), src, op=pld.ReduceOp.SUM)


@pl.jit(arch="3510", auto_mutex=False)
def channel_write_reduce_no_op(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT32],
                                    src: pl.Tensor[[1, 8], pl.DT_INT32]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.write_reduce(ch.remote_ptr(dst), src)


@pl.jit(arch="3510", auto_mutex=False)
def channel_write_reduce_bad_op(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT32],
                                     src: pl.Tensor[[1, 8], pl.DT_INT32]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.write_reduce(ch.remote_ptr(dst), src, op=1)


@pl.jit(arch="3510", auto_mutex=False)
def channel_read_reduce_dtype(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_UINT8],
                                   src: pl.Tensor[[1, 8], pl.DT_UINT8]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.read_reduce(dst, ch.remote_ptr(src), op=pld.ReduceOp.SUM)


@pl.jit(arch="3510", auto_mutex=False)
def channel_read_reduce_remote_acc(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_FP32],
                                        src: pl.Tensor[[1, 8], pl.DT_FP32]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.read_reduce(ch.remote_ptr(dst), ch.remote_ptr(src), op=pld.ReduceOp.SUM)


@pl.jit(arch="3510", auto_mutex=False)
def channel_read_reduce_mismatch(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_BF16],
                                      src: pl.Tensor[[1, 8], pl.DT_INT32]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.read_reduce(dst, ch.remote_ptr(src), op=pld.ReduceOp.SUM)


@pl.jit(arch="3510", auto_mutex=False)
def channel_read_reduce_no_op(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT32],
                                   src: pl.Tensor[[1, 8], pl.DT_INT32]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.read_reduce(dst, ch.remote_ptr(src))


@pl.jit(arch="3510", auto_mutex=False)
def channel_atomic_float(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_FP32],
                              fetch: pl.Tensor[[1], pl.DT_FP32]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.atomic_fetch_add(ch.remote_ptr(dst), fetch, 1)


@pl.jit(arch="3510", auto_mutex=False)
def channel_atomic_mismatch(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT64],
                                 fetch: pl.Tensor[[1], pl.DT_INT32]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.atomic_fetch_add(ch.remote_ptr(dst), fetch, 1)


@pl.jit(arch="3510", auto_mutex=False)
def channel_atomic_multi_element(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT64],
                                      fetch: pl.Tensor[[2], pl.DT_INT64]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.atomic_fetch_add(ch.remote_ptr(dst), fetch, 1)


@pl.jit(arch="3510", auto_mutex=False)
def channel_write_per_call_peer(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT32],
                                     src: pl.Tensor[[1, 8], pl.DT_INT32]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.write(1, ch.remote_ptr(dst), src)


@pl.jit(arch="3510", auto_mutex=False)
def channel_write_notify_per_call_peer(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT32],
                                            src: pl.Tensor[[1, 8], pl.DT_INT32],
                                            sig: pl.Ptr[pl.DT_INT64]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.write_notify(1, ch.remote_ptr(dst), src, sig, 1)


@pl.jit(arch="3510", auto_mutex=False)
def channel_write_notify_32bit_signal(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT32],
                                           src: pl.Tensor[[1, 8], pl.DT_INT32],
                                           sig: pl.Tensor[[16], pl.DT_INT32]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.write_notify(ch.remote_ptr(dst), src, ch.remote_ptr(sig) + 2, 5)


@pl.jit(arch="3510", auto_mutex=False)
def channel_write_notify_local_signal(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT32],
                                           src: pl.Tensor[[1, 8], pl.DT_INT32],
                                           sig: pl.Tensor[[16], pl.DT_INT64]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.write_notify(ch.remote_ptr(dst), src, sig, 1)


@pl.jit(arch="3510", auto_mutex=False)
def channel_unassigned(win: pld.Window):
    with pl.section_vector():
        pld.channel(win, 64, index=1)


@pl.jit(arch="3510", auto_mutex=False)
def channel_misaligned_buffer(win: pld.Window):
    with pl.section_vector():
        _ = pld.channel(win, 65, index=0)


@pl.jit(arch="3510", auto_mutex=False)
def channel_option_no_cqe(win: pld.Window, src: pl.Tensor[[8, 16], pl.DT_BF16],
                               dst: pl.Tensor[[8, 16], pl.DT_BF16]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.write(ch.remote_ptr(dst), src, option=pld.UrmaOption.ODR_STRONG)


@pl.jit(arch="3510", auto_mutex=False)
def channel_option_conflict(win: pld.Window, src: pl.Tensor[[8, 16], pl.DT_BF16],
                                 dst: pl.Tensor[[8, 16], pl.DT_BF16]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.write(ch.remote_ptr(dst), src, option=0x2F)


@pl.jit(arch="3510", auto_mutex=False)
def channel_option_unsupported(win: pld.Window, src: pl.Tensor[[8, 16], pl.DT_BF16],
                                    dst: pl.Tensor[[8, 16], pl.DT_BF16]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.write(ch.remote_ptr(dst), src, option=0x10)


@pl.jit(arch="3510", auto_mutex=False)
def channel_remote_ptr_two_operands(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT32]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.remote_ptr(dst, dst)


@pl.jit(arch="3510", auto_mutex=False)
def channel_try_drain_args(win: pld.Window):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.try_drain(1)


@pl.jit(arch="3510", auto_mutex=False)
def channel_try_drain_negative(win: pld.Window):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.try_drain(max=-1)


@pl.jit(arch="3510", auto_mutex=False)
def channel_try_drain_huge(win: pld.Window):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.try_drain(max=1 << 32)


@pl.jit(arch="3510", auto_mutex=False)
def channel_drain_positional(win: pld.Window):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.drain(1)


@pl.jit(arch="3510", auto_mutex=False)
def channel_cursor_args(win: pld.Window):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.sq_pi(1)


@pl.jit(arch="3510", auto_mutex=False)
def channel_submit_positional(win: pld.Window):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.submit(1, 0)


@pl.jit(arch="3510", auto_mutex=False)
def channel_submit_negative(win: pld.Window):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.submit(num_wqebb=-1)


@pl.jit(arch="3510", auto_mutex=False)
def channel_submit_cqe_gt_wqebb(win: pld.Window):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.submit(num_wqebb=1, num_cqe=2)


@pl.jit(arch="3510", auto_mutex=False)
def channel_submit_defaulted_cqe(win: pld.Window):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.submit(num_cqe=1)


@pl.jit(arch="3510", auto_mutex=False)
def channel_submit_huge(win: pld.Window):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        ch.submit(num_wqebb=1 << 32)


@pl.jit(arch="3510", auto_mutex=False)
def buffer_channel_submit_positional(win: pld.Window):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        bch = pld.buffer_channel(ch, 512, 256)
        bch.submit(1000)


@pl.jit(arch="3510", auto_mutex=False)
def buffer_channel_write_submit(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT32],
                                     src: pl.Tensor[[1, 8], pl.DT_INT32]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        bch = pld.buffer_channel(ch, 512, 256)
        bch.write(ch.remote_ptr(dst), src, submit=True)


@pl.jit(arch="3510", auto_mutex=False)
def buffer_channel_remote_ptr(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT32]):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        bch = pld.buffer_channel(ch, 512, 256)
        bch.remote_ptr(dst)


@pl.jit(arch="3510", auto_mutex=False)
def buffer_channel_misaligned(win: pld.Window):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        pld.buffer_channel(ch, 544, 256)


@pl.jit(arch="3510", auto_mutex=False)
def buffer_channel_too_small(win: pld.Window):
    with pl.section_vector():
        ch = pld.channel(win, 64, index=1)
        pld.buffer_channel(ch, 512, 64)


@pl.jit(arch="3510", auto_mutex=False)
def buffer_channel_not_channel(win: pld.Window):
    with pl.section_vector():
        pld.buffer_channel(win, 512, 256)


def test_cube_and_vector_share_the_window_abi():
    @pl.jit(arch="3510", auto_mutex=False)
    def kernel(win: pld.Window, x: pl.Tensor[[1], pl.DT_INT32]):
        with pl.section_cube():
            pl.system.bar_all()
        with pl.section_vector():
            ptr = pld.remote_ptr(win, x, 1)
            pl.printf("%p\n", ptr)

    cube, vector = capture_codegen_targets(kernel, NpuArch.DAV_3510, "")
    assert cube.entry_params == vector.entry_params
    assert len(cube.entry_params) == 2


@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize("selection", ["direct", "pair", "loop", "rebuild", "index"])
def test_channel_rejects_non_contiguous_tensor_view(write, selection):
    @pl.jit(arch="3510", auto_mutex=False)
    def transfer(win: pld.Window, local: pl.Tensor[[8, 16], pl.DT_INT32],
                 remote: pl.Tensor[[8, 8], pl.DT_INT32], i: pl.DT_INT32):
        with pl.section_vector():
            ch = pld.channel(win, 64, index=1)
            base = local
            if selection == "rebuild":
                base = pl.make_tensor(local, local.shape)
            subview = pl.tensor_view(base, [0, 0], [8, 8])
            if selection == "pair":
                pair = (subview, local)
                if i > 0:
                    pair = (pl.tensor_view(local, [0, 8], [8, 8]), local)
                subview = pair[0]
            elif selection == "index":
                other = pl.tensor_view(local, [0, 8], [8, 8])
                subview = (subview, other)[i % 2]
            elif i > 0:
                subview = pl.tensor_view(base, [0, 8], [8, 8])
            if selection == "loop":
                view = subview
                for j in pl.range(i):
                    if write:
                        ch.write(ch.remote_ptr(remote), view)
                    else:
                        ch.read(view, ch.remote_ptr(remote))
                    view = subview
            elif write:
                ch.write(ch.remote_ptr(remote), subview)
            else:
                ch.read(subview, ch.remote_ptr(remote))

    with pytest.raises(InvalidShape, match="dense row-major"):
        _parse(transfer)


def test_dist_parse_errors():
    cases = [
        ("barrier-timeout-not-const", barrier_timeout_not_const, InvalidType, "compile-time"),
        ("barrier-timeout-negative", barrier_timeout_negative, InvalidVal, "no wait"),
        ("barrier-sync-local-removed", barrier_sync_local_removed, InvalidArgument,
         "unexpected keyword argument 'sync_local'"),
        ("remote-ptr-non-region", remote_ptr_non_region, InvalidType, "must be a kernel tensor parameter"),
        ("read-remote-dst", channel_read_remote_dst, InvalidType, "must be a kernel GM tensor"),
        ("read-strided-dst", channel_read_strided_dst, InvalidShape,
         "ch.read destination must be dense row-major"),
        ("write-strided-src", channel_write_strided_src, InvalidShape,
         "ch.write source must be dense row-major"),
        ("write-reduce-dtype", channel_write_reduce_dtype, InvalidType, "does not support dtype"),
        ("write-reduce-no-op", channel_write_reduce_no_op, InvalidArgument,
         "argument: 'op'"),
        ("write-reduce-bad-op", channel_write_reduce_bad_op, InvalidType, "expects ReduceOp"),
        ("read-reduce-dtype", channel_read_reduce_dtype, InvalidType, "does not support dtype"),
        ("read-reduce-remote-acc", channel_read_reduce_remote_acc, InvalidType, "must be a kernel GM tensor"),
        ("read-reduce-mismatch", channel_read_reduce_mismatch, InvalidType,
         "destination dtype must match the source pointer"),
        ("read-reduce-no-op", channel_read_reduce_no_op, InvalidArgument,
         "argument: 'op'"),
        ("atomic-float", channel_atomic_float, InvalidType, "32/64-bit integer word"),
        ("atomic-mismatch", channel_atomic_mismatch, InvalidType, "fetch tensor dtype must match"),
        ("atomic-multi-element", channel_atomic_multi_element, InvalidVal, "exactly one"),
        ("write-per-call-peer", channel_write_per_call_peer, InvalidArgument,
         "ch.write() too many positional arguments"),
        ("notify-per-call-peer", channel_write_notify_per_call_peer, InvalidArgument,
         "ch.write_notify() too many positional arguments"),
        ("notify-32bit-signal", channel_write_notify_32bit_signal, InvalidType,
         "64-bit integer signal words"),
        ("notify-local-signal", channel_write_notify_local_signal, InvalidType,
         "remote pointer resolved by ch.remote_ptr"),
        ("channel-unassigned", channel_unassigned, InvalidOperation, "must be assigned to a variable"),
        ("channel-misaligned-buffer", channel_misaligned_buffer, InvalidVal, "64-byte aligned"),
        ("option-no-cqe", channel_option_no_cqe, InvalidVal, "CQE"),
        ("option-conflict", channel_option_conflict, InvalidVal, "ODR_RELAX"),
        ("option-unsupported", channel_option_unsupported, InvalidVal, "unsupported WQE flag bits"),
        ("remote-ptr-two-operands", channel_remote_ptr_two_operands, InvalidArgument,
         "ch.remote_ptr() too many positional arguments"),
        ("try-drain-args", channel_try_drain_args, InvalidArgument, "too many positional arguments"),
        ("try-drain-negative", channel_try_drain_negative, InvalidVal, "at least 0"),
        ("try-drain-huge", channel_try_drain_huge, InvalidVal, "at most 2147483647"),
        ("drain-positional", channel_drain_positional, InvalidArgument, "too many positional arguments"),
        ("cursor-args", channel_cursor_args, InvalidArgument, "too many positional arguments"),
        ("submit-positional", channel_submit_positional, InvalidArgument, "too many positional arguments"),
        ("submit-negative", channel_submit_negative, InvalidVal, "non-negative"),
        ("submit-cqe-gt-wqebb", channel_submit_cqe_gt_wqebb, InvalidVal, "must not exceed"),
        ("submit-defaulted-cqe", channel_submit_defaulted_cqe, InvalidVal, "must not exceed"),
        ("submit-huge", channel_submit_huge, InvalidVal, "uint32"),
        ("bch-submit-positional", buffer_channel_submit_positional, InvalidArgument,
         "too many positional arguments"),
        ("bch-write-submit", buffer_channel_write_submit, InvalidArgument,
         "unexpected keyword argument 'submit'"),
        ("bch-remote-ptr", buffer_channel_remote_ptr, InvalidOperation, "no method 'remote_ptr'"),
        ("bch-misaligned", buffer_channel_misaligned, InvalidVal, "64-byte aligned"),
        ("bch-too-small", buffer_channel_too_small, InvalidVal, "at least 128"),
        ("bch-not-channel", buffer_channel_not_channel, InvalidType, "must be a Channel storage reference"),
    ]
    for case_id, kernel, exc_type, message in cases:
        with pytest.raises(exc_type) as caught:
            _parse(kernel)
        assert message in str(caught.value), f"{case_id}: expected {message!r} in {caught.value}"


def test_roce_alias_types():
    assert pld.UrmaChannel is pld.Channel
    assert pld.UrmaBufferChannel is pld.BufferChannel
    assert pld.RoceChannel is not pld.Channel
    assert pld.RoceBufferChannel is not pld.BufferChannel
    assert pld.RoceChannel.__pypto_struct_type__.name == "RoceChannel"
    assert pld.RoceBufferChannel.__pypto_struct_type__.name == "RoceBufferChannel"


_COMBINED_PROTOCOL = pld.Protocol.URMA | pld.Protocol.ROCE


def test_roce_channel_parse_errors():
    @pl.jit(arch="3510", auto_mutex=False)
    def ubmem_protocol(win: pld.Window):
        with pl.section_vector():
            _ = pld.channel(win, 64, index=0, protocol=pld.Protocol.UB_MEM)

    @pl.jit(arch="3510", auto_mutex=False)
    def combined_protocol(win: pld.Window):
        with pl.section_vector():
            _ = pld.channel(win, 64, index=0, protocol=_COMBINED_PROTOCOL)

    @pl.jit(arch="3510", auto_mutex=False)
    def channel_reduce(win: pld.Window, src: pl.Tensor[[1, 8], pl.DT_INT32]):
        with pl.section_vector():
            ch = pld.channel(win, 64, index=0, protocol=pld.Protocol.ROCE)
            ch.write_reduce(ch.remote_ptr(src), src, op=pld.ReduceOp.SUM)

    @pl.jit(arch="3510", auto_mutex=False)
    def channel_read_reduce(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT32]):
        with pl.section_vector():
            ch = pld.channel(win, 64, index=0, protocol=pld.Protocol.ROCE)
            ch.read_reduce(dst, ch.remote_ptr(dst), op=pld.ReduceOp.SUM)

    @pl.jit(arch="3510", auto_mutex=False)
    def channel_notify(win: pld.Window, src: pl.Tensor[[1, 8], pl.DT_INT32],
                       sig: pl.Tensor[[1], pl.DT_INT64]):
        with pl.section_vector():
            ch = pld.channel(win, 64, index=0, protocol=pld.Protocol.ROCE)
            ch.write_notify(ch.remote_ptr(src), src, ch.remote_ptr(sig), 1)

    @pl.jit(arch="3510", auto_mutex=False)
    def channel_nop(win: pld.Window):
        with pl.section_vector():
            ch = pld.channel(win, 64, index=0, protocol=pld.Protocol.ROCE)
            ch.nop()

    @pl.jit(arch="3510", auto_mutex=False)
    def buffer_reduce(win: pld.Window, src: pl.Tensor[[1, 8], pl.DT_INT32]):
        with pl.section_vector():
            ch = pld.channel(win, 64, index=0, protocol=pld.Protocol.ROCE)
            bch = pld.buffer_channel(ch, 512, 256)
            bch.write_reduce(ch.remote_ptr(src), src, op=pld.ReduceOp.SUM)

    @pl.jit(arch="3510", auto_mutex=False)
    def buffer_read_reduce(win: pld.Window, dst: pl.Tensor[[1, 8], pl.DT_INT32]):
        with pl.section_vector():
            ch = pld.channel(win, 64, index=0, protocol=pld.Protocol.ROCE)
            bch = pld.buffer_channel(ch, 512, 256)
            bch.read_reduce(dst, ch.remote_ptr(dst), op=pld.ReduceOp.SUM)

    @pl.jit(arch="3510", auto_mutex=False)
    def buffer_notify(win: pld.Window, src: pl.Tensor[[1, 8], pl.DT_INT32],
                      sig: pl.Tensor[[1], pl.DT_INT64]):
        with pl.section_vector():
            ch = pld.channel(win, 64, index=0, protocol=pld.Protocol.ROCE)
            bch = pld.buffer_channel(ch, 512, 256)
            bch.write_notify(ch.remote_ptr(src), src, ch.remote_ptr(sig), 1)

    @pl.jit(arch="3510", auto_mutex=False)
    def buffer_nop(win: pld.Window):
        with pl.section_vector():
            ch = pld.channel(win, 64, index=0, protocol=pld.Protocol.ROCE)
            bch = pld.buffer_channel(ch, 512, 256)
            bch.nop()

    @pl.jit(arch="3510", auto_mutex=False)
    def atomic32(win: pld.Window, dst: pl.Tensor[[1], pl.DT_INT32],
                 fetch: pl.Tensor[[1], pl.DT_INT32]):
        with pl.section_vector():
            ch = pld.channel(win, 64, index=0, protocol=pld.Protocol.ROCE)
            ch.atomic_fetch_add(ch.remote_ptr(dst), fetch, 1)

    @pl.jit(arch="3510", auto_mutex=False)
    def roce_buffer_urma_channel(win: pld.Window):
        with pl.section_vector():
            ch = pld.channel(win, 64, index=0)
            bch = pld.RoceBufferChannel()
            bch.init(ch, 512, 256)

    @pl.jit(arch="3510", auto_mutex=False)
    def urma_buffer_roce_channel(win: pld.Window):
        with pl.section_vector():
            ch = pld.channel(win, 64, index=0, protocol=pld.Protocol.ROCE)
            bch = pld.BufferChannel()
            bch.init(ch, 512, 256)

    cases = [
        (ubmem_protocol, InvalidVal, "Protocol.URMA"),
        (combined_protocol, InvalidVal, "Protocol.URMA"),
        (channel_reduce, InvalidType, "ch.write_reduce is not supported on RoCE channels"),
        (channel_read_reduce, InvalidType, "ch.read_reduce is not supported on RoCE channels"),
        (channel_notify, InvalidType, "ch.write_notify is not supported on RoCE channels"),
        (channel_nop, InvalidType, "ch.nop is not supported on RoCE channels"),
        (buffer_reduce, InvalidType, "bch.write_reduce is not supported on RoCE channels"),
        (buffer_read_reduce, InvalidType, "bch.read_reduce is not supported on RoCE channels"),
        (buffer_notify, InvalidType, "bch.write_notify is not supported on RoCE channels"),
        (buffer_nop, InvalidType, "bch.nop is not supported on RoCE channels"),
        (atomic32, InvalidType, "on RoCE supports 64-bit integer destinations only"),
        (roce_buffer_urma_channel, InvalidType, "ch must be a RoceChannel storage reference"),
        (urma_buffer_roce_channel, InvalidType, "ch must be a Channel storage reference"),
    ]
    for kernel, error_type, message in cases:
        with pytest.raises(error_type, match=message):
            _parse(kernel)
