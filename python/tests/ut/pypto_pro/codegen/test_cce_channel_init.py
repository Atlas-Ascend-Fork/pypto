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
"""Basic parser/codegen tests for ``win.channel_at`` and channel init methods."""

from __future__ import annotations

from pypto_pro import ir
from pypto_pro._errors import InvalidArgument, InvalidType, InvalidVal
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld
from pypto_pro.runtime.kernel import parse_target_program
from pypto_pro.runtime.platform import NpuArch
import pytest
from test_common import capture_codegen_targets


@pl.struct
class OtherRec:
    tag: pl.DT_INT64


@pl.jit(auto_mutex=False)
def channel_init_kernel(
    win: pld.Window,
    out: pl.Tensor[[1], pl.DT_INT64],
    idx: pl.DT_INT64,
    ub: pl.DT_INT64,
):
    with pl.section_vector():
        ch = pld.Channel()
        ch.init(win.channel_at(idx), ub)
        chs = pl.array(2, type=pld.Channel)
        for i in pl.range(0, 2):
            chs[i].init(win.channel_at(index=1), 0x1000 + i * 256)
            chs[i].lock()
        bch = pld.BufferChannel()
        bch.init(ch, 0x2000, 512)
        bchs = pl.array(2, type=pld.BufferChannel)
        for i in pl.range(0, 2):
            bchs[i].init(chs[i], 0x3000 + i * 256, 256)
            bchs[i].nop()
        ch_alias = ch
        ch_alias.lock()
        ch_copy = pl.copy(ch)
        ch_copy.unlock()
        bch_copy = pl.copy(bch)
        bch_copy.nop()
        out[0] = 1


def _parse(kernel):
    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    return program.get_function(kernel.__name__)


def test_channel_init_codegen():
    from pypto_pro.runtime.jit import _assemble_cv_source

    cube, vector = capture_codegen_targets(channel_init_kernel, NpuArch.DAV_3510, "")
    cpp = _assemble_cv_source(cube, vector).content
    assert "pypto::dist::Channel _struct_0_0_storage;" in cpp
    assert "pypto::dist::Channel _array_1_0_storage[2];" in cpp
    assert "pypto::dist::BufferChannel _struct_2_0_storage;" in cpp
    assert "pypto::dist::BufferChannel _array_3_0_storage[2];" in cpp
    assert "struct Channel {" not in cpp
    assert "struct BufferChannel {" not in cpp
    assert "pypto::dist::ChannelAt(" in cpp
    assert "pypto::dist::ChannelAtPeer(" not in cpp
    assert "pypto::dist::InitChannel(" in cpp
    assert "_array_1_0_storage[i__iterator_0].Lock();" in cpp
    assert "= pypto::dist::BufferChannel(&(_struct_0_0_storage)" in cpp
    assert "_array_3_0_storage[i__iterator_1].Nop<13>();" in cpp
    assert "_struct_0_0_storage.Lock();" in cpp
    assert "pypto::dist::Channel _copy_4_0_storage;" in cpp
    assert "_copy_4_0_storage = _struct_0_0_storage;" in cpp
    assert "pypto::dist::BufferChannel _copy_5_0_storage;" in cpp
    assert "_copy_5_0_storage = _struct_2_0_storage;" in cpp


def test_external_struct_layout_queries_rejected():
    for query in (
        lambda: pl.sizeof(pld.Channel),
        lambda: pl.alignof(pld.BufferChannel),
        lambda: pl.offsetof(pld.Channel, "x"),
        lambda: pl.sizeof(pld.Window),
    ):
        with pytest.raises(ValueError, match="layout of external struct"):
            query()


def test_channel_init_parse_errors():
    @pl.jit(auto_mutex=False)
    def no_selector(win: pld.Window):
        with pl.section_vector():
            ch = pld.Channel()
            ch.init(win.channel_at(), 0x1000)

    @pl.jit(auto_mutex=False)
    def peer_selector(win: pld.Window):
        with pl.section_vector():
            ch = pld.Channel()
            ch.init(win.channel_at(peer=1), 0x1000)

    @pl.jit(auto_mutex=False)
    def wrong_channel(win: pld.Window):
        with pl.section_vector():
            bch = pld.BufferChannel()
            other = OtherRec()
            bch.init(other, 0x1000, 512)

    @pl.jit(auto_mutex=False)
    def negative_ub(win: pld.Window):
        with pl.section_vector():
            ch = pld.Channel()
            ch.init(win.channel_at(0), -64)

    @pl.jit(auto_mutex=False)
    def small_buf_bytes(win: pld.Window):
        with pl.section_vector():
            ch = pld.Channel()
            bch = pld.BufferChannel()
            bch.init(ch, 0x1000, 64)

    @pl.jit(auto_mutex=False)
    def unknown_field(win: pld.Window):
        with pl.section_vector():
            ch = pld.Channel()
            _ = ch.missing

    cases = [
        (no_selector, InvalidArgument, "missing (?:a|1) required(?: keyword-only)? argument: 'index'"),
        (peer_selector, InvalidArgument, "unexpected keyword argument 'peer'"),
        (wrong_channel, InvalidType, "Channel storage reference"),
        (negative_ub, InvalidVal, "at least 0"),
        (small_buf_bytes, InvalidVal, "at least 128"),
        (unknown_field, InvalidVal, "has no field 'missing'"),
    ]
    for kernel, error_type, message in cases:
        with pytest.raises(error_type, match=message):
            _parse(kernel)
