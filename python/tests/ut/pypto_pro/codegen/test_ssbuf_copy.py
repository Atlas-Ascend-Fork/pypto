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
from __future__ import annotations

from dataclasses import dataclass
import logging
import re

import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
from test_common import capture_codegen_targets


def _codegen_result(kernel):
    from pypto_pro.runtime.jit import _assemble_cv_source
    from pypto_pro.runtime.kernel import KernelDef

    kernel_def = kernel if isinstance(kernel, KernelDef) else kernel.to_kernel_def()
    cube, vector = capture_codegen_targets(kernel_def, NpuArch.DAV_3510, "")
    return _assemble_cv_source(cube, vector)


def _compile_to_cce(kernel) -> str:
    return _codegen_result(kernel).content


@pl.jit()
def ssbuf_copy_kernel(x: pl.Tensor[[1], pl.DT_INT32]):
    message = pl.struct("Message", batch=0, block=0, offset=0)
    plain_message = pl.struct("PlainMessage", value=0)
    plain_message.value = 1
    with pl.section_vector():
        message.batch = 8
        message.block = 1
        message.offset = 32768
        sub_id = pl.get_subblock_idx()
        if sub_id == 0:
            pl.ssbuf_store(message, 0)
            pl.system.set_cross_core(pipe=pl.PipeType.S, event_id=15)

    with pl.section_cube():
        pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=15, sync_mode=pl.CrossCoreSyncMode.UNICAST_BLOCK)
        pl.ssbuf_load(message, 0)
        pl.printf("Get ssbuf mssage: batch=%d, block=%d, offset=%d", message.batch, message.block, message.offset)


@pl.jit()
def ssbuf_single_direction_kernel(x: pl.Tensor[[1], pl.DT_INT32]):
    store_only = pl.struct("StoreOnly", value=0)
    load_only = pl.struct("LoadOnly", value=0)
    with pl.section_vector():
        pl.ssbuf_store(store_only, 0)
        pl.ssbuf_load(load_only, 0)


@dataclass
class SsbufTiling:
    batch: int
    offsets: int[2]


@pl.jit()
def ssbuf_tiling_kernel(
    x: pl.Tensor[[1], pl.DT_INT32],
    tiling: SsbufTiling,
):
    with pl.section_vector():
        pl.ssbuf_store(tiling, 0)
    with pl.section_cube():
        pl.ssbuf_load(tiling, 0)


@pl.jit()
def struct_scalar_initializer_kernel(x: pl.Tensor[[1], pl.DT_INT32]):
    with pl.section_cube():
        for work_id in pl.range(0, 2):
            run_info = pl.struct("RunInfo", workId=work_id, offset=work_id // 2)
            pl.printf("workId=%d, offset=%d", run_info.workId, run_info.offset)


@pl.struct
class ShortRecord:
    n: pl.DT_UINT8


@pl.jit()
def ssbuf_short_record_kernel(x: pl.Tensor[[1], pl.DT_INT32]):
    record = ShortRecord()
    with pl.section_vector():
        record.n = 1
        pl.ssbuf_store(record, 0)
        loaded = ShortRecord()
        pl.ssbuf_load(loaded, 0)
        x[0] = loaded.n


def test_ssbuf_short_record_is_guarded():
    cpp = _compile_to_cce(ssbuf_short_record_kernel)
    assert "sizeof(ShortRecord) / sizeof(uint32_t)" in cpp
    assert "static_assert(sizeof(ShortRecord) % sizeof(uint32_t) == 0" in cpp
    assert "static_assert(alignof(ShortRecord) >= alignof(uint32_t)" in cpp


def test_ssbuf_store_and_load_codegen():
    cpp = _compile_to_cce(ssbuf_copy_kernel)
    logging.info("%s", cpp)
    assert "struct Message {" in cpp
    for field in ("batch", "block", "offset"):
        assert f"volatile int64_t {field};" in cpp
    assert "struct PlainMessage {\n    int64_t value;" in cpp
    assert "volatile int64_t value;" not in cpp
    assert "reinterpret_cast<__ssbuf__ uint32_t*>((uint64_t)(0))" in cpp
    assert "reinterpret_cast<const uint32_t*>(&_struct_0_0_storage)" in cpp
    assert "reinterpret_cast<uint32_t*>(&_struct_0_0_storage)" in cpp
    assert "sizeof(Message) / sizeof(uint32_t)" in cpp
    assert "static_assert(sizeof(Message) % sizeof(uint32_t) == 0" in cpp
    assert "static_assert(alignof(Message) >= alignof(uint32_t)" in cpp
    assert cpp.count("wait_intra_block(PIPE_S, 15);") == 1
    assert "wait_intra_block(PIPE_S, 31);" not in cpp


def test_ssbuf_load_and_store_each_mark_struct_volatile():
    cpp = _compile_to_cce(ssbuf_single_direction_kernel)
    assert "struct StoreOnly {\n    volatile int64_t value;" in cpp
    assert "struct LoadOnly {\n    volatile int64_t value;" in cpp


def test_ssbuf_tiling_header_uses_volatile_fields():
    result = _codegen_result(ssbuf_tiling_kernel)
    header = result.tiling_headers["SsbufTiling_tiling.h"]
    assert "volatile int64_t batch;" in header
    assert "volatile int64_t offsets[2];" in header
    assert '#include "SsbufTiling_tiling.h"' in result.content
    assert "class SsbufTiling" not in result.content


def test_struct_scalar_initializers_store_into_local_storage():
    cpp = _compile_to_cce(struct_scalar_initializer_kernel)
    assert "for (int64_t work_id__iterator_0 = 0;" in cpp
    assert "_struct_0_0_storage.workId = work_id__iterator_0;" in cpp
    assert "_struct_0_0_storage.offset = " in cpp


@pl.struct
class SsbufNestedChild:
    x: pl.DT_INT64


@pl.struct
class SsbufNestedOuter:
    child: SsbufNestedChild


@pl.struct
class SsbufNestedArrayOuter:
    kids: pl.Array[2, SsbufNestedChild]


@pl.jit(auto_mutex=False)
def ssbuf_nested_store_copy_kernel(out: pl.Tensor[[1], pl.DT_INT64]):
    with pl.section_vector():
        a = SsbufNestedOuter()
        a.child.x = 5
        pl.ssbuf_store(a, 0)
        b = pl.copy(a)
        out[0] = b.child.x


@pl.jit(auto_mutex=False)
def ssbuf_nested_load_copy_kernel(out: pl.Tensor[[1], pl.DT_INT64]):
    with pl.section_vector():
        a = SsbufNestedOuter()
        pl.ssbuf_load(a, 0)
        b = pl.copy(a)
        out[0] = b.child.x


@pl.jit(auto_mutex=False)
def ssbuf_nested_array_store_kernel(out: pl.Tensor[[1], pl.DT_INT64]):
    with pl.section_vector():
        a = SsbufNestedArrayOuter()
        a.kids[0].x = 5
        pl.ssbuf_store(a, 0)
        out[0] = a.kids[0].x


def _assert_nested_definitions(cpp):
    assert "struct SsbufNestedChild {\n    volatile int64_t x;\n};" in cpp
    assert "struct SsbufNestedOuter {\n    SsbufNestedChild child;\n};" in cpp
    assert "volatile SsbufNestedChild" not in cpp


def test_ssbuf_nested_store_keeps_class_member_non_volatile():
    cpp = _compile_to_cce(ssbuf_nested_store_copy_kernel)
    _assert_nested_definitions(cpp)
    assert re.search(r"_copy_\d+_0_storage = _struct_\d+_0_storage;", cpp)


def test_ssbuf_nested_load_keeps_class_member_non_volatile():
    cpp = _compile_to_cce(ssbuf_nested_load_copy_kernel)
    _assert_nested_definitions(cpp)
    assert re.search(r"_copy_\d+_0_storage = _struct_\d+_0_storage;", cpp)


def test_ssbuf_nested_array_keeps_class_member_non_volatile():
    cpp = _compile_to_cce(ssbuf_nested_array_store_kernel)
    assert "struct SsbufNestedArrayOuter {\n    SsbufNestedChild kids[2];\n};" in cpp
    assert "volatile SsbufNestedChild" not in cpp
    assert "volatile int64_t x;" in cpp
