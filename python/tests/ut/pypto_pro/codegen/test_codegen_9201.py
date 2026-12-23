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
"""Architecture-specific lowering retained when merging 9201 support into master."""

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess

import pypto_pro
from pypto_pro import ir
from pypto_pro._errors import NotSupported, PyptoProError
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
from pypto_pro.runtime.kernel import parse_target_program
import pytest

from pypto.pypto_impl import NpuArch
from pypto.pypto_impl.codegen import CCECodegen


@dataclass
class CopyTiling:
    total: int = 0


@pl.jit(auto_mutex=False)
def _tiling_copy(x: pl.Ptr[pl.DT_INT32], tiling: CopyTiling):
    with pl.section_vector():
        pl.printf("%d", tiling.total)


@pytest.mark.parametrize("arch,argc", [(NpuArch.DAV_3510, 11), (NpuArch.DAV_9201, 13)])
def test_tiling_copy_intrinsic_signature(arch, argc, monkeypatch, codegen_9201):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))
    _, vector = codegen_9201(_tiling_copy, arch)
    assert "#include <pypto_tiling_copy.h>" in vector.content
    assert "pypto::tiling::LoadVector(tiling_0, tiling_0_ptr);" in vector.content

    include_dir = Path(pypto_pro.__file__).parent / "include"
    for enable_tail in (False, True):
        flags = ["-D__DAV_VEC__", f"-D__NPU_ARCH__={arch}"]
        if enable_tail:
            flags.append("-D__ENABLE_VEC_TAIL_TILING_COPY__")
        body = subprocess.run(
            ["g++", "-E", "-P", "-x", "c++", *flags, f"-I{include_dir}", "-"],
            input="#include <pypto_tiling_copy.h>\n",
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout
        (call,) = re.findall(r"copy_gm_to_ubuf_align_v2\(([^;]+)\);", body)
        args = [arg.strip() for arg in call.split(",")]
        assert len(args) == argc
        if arch == NpuArch.DAV_9201:
            assert args[8] == args[12] == "false"
        uses_tail = enable_tail and arch == NpuArch.DAV_3510
        assert ("get_imm(248 * 1024)" if uses_tail else "get_imm(0)") in body
        copy_in = body.index("copy_gm_to_ubuf_align_v2(")
        set_in = body.index("set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);")
        wait_in = body.index("wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);")
        read = body.index("copy_data_align64(")
        barrier = body.index("pipe_barrier(PIPE_ALL);")
        assert copy_in < set_in < wait_in < read < barrier
        if uses_tail:
            set_out = body.index("set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);")
            wait_out = body.index("wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);")
            assert read < set_out < wait_out < barrier


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201])
@pytest.mark.parametrize("memory", [pl.MemorySpace.Left, pl.MemorySpace.Right])
@pytest.mark.parametrize("auto_mutex", [False, True])
@pytest.mark.parametrize("with_offset", [False, True], ids=["whole_tile", "explicit_zero_offset"])
def test_mat_to_operand_move_uses_offset_instruction(arch, memory, auto_mutex, with_offset, monkeypatch, codegen_9201):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))
    @pl.jit(auto_mutex=auto_mutex)
    def kernel(x: pl.Ptr[pl.DT_FP16]):
        src_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat)
        dst_type = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=memory)
        if auto_mutex:
            src_group = pl.make_tile_group(type=src_type, addrs=0, mutex_ids=[0])
            dst_group = pl.make_tile_group(type=dst_type, addrs=0, mutex_ids=[1])
        else:
            src_group = pl.make_tile_group(type=src_type, addrs=0, depth=1)
            dst_group = pl.make_tile_group(type=dst_type, addrs=0, depth=1)
        src = src_group.current()
        dst = dst_group.current()
        with pl.section_cube():
            if with_offset:
                pl.move(dst, src, [0, 0])
            else:
                pl.move(dst, src)

    cube, _ = codegen_9201(kernel, arch)
    assert ("get_buf(PIPE_MTE1," in cube.content) == auto_mutex
    instruction = "TEXTRACT" if with_offset else "TMOV"
    assert instruction + "(" in cube.content or instruction + "<" in cube.content
    if with_offset:
        assert re.search(r"TEXTRACT[^;]+, 0, 0\);", cube.content)
    else:
        assert "TEXTRACT" not in cube.content


def test_9201_simd_kernel_codegen_remains_supported(monkeypatch, codegen_9201):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "9201")

    @pl.jit(arch="9201", auto_mutex=False)
    def kernel(x: pl.Tensor[[1, 8], pl.DT_FP32], out: pl.Tensor[[1, 8], pl.DT_FP32]):
        tile_type = pl.TileType(shape=[1, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tile_type, addr=0)
        dst = pl.make_tile(tile_type, addr=32)
        with pl.section_vector():
            pl.load(src, x, [0, 0])
            pl.add(dst, src, src)
            pl.store(out, dst, [0, 0])

    cube, vector = codegen_9201(kernel, NpuArch.DAV_9201)

    assert cube is None
    assert "TADD(" in vector.content or "TADD<" in vector.content
    assert "cce::async_invoke" not in vector.content
    assert vector.required_dynamic_ub_size == 0
    assert not parse_target_program(kernel, ir.SectionKind.Vector).requires_simt


@pl.vector_function
def _register_shift(src, shift, dst):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    value = vf.load_align(src, 0, dtype=pl.DT_INT32)
    amount = vf.load_align(shift, 0, dtype=pl.DT_INT32)
    result = vf.shift_left(value, amount, mask)
    vf.store_align(dst, result, mask)


@pl.jit(auto_mutex=False)
def _shift_kernel(x: pl.Ptr[pl.DT_INT32]):
    tile_type = pl.TileType(shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
    src = pl.make_tile(tile_type, addr=0)
    shift = pl.make_tile(tile_type, addr=256)
    dst = pl.make_tile(tile_type, addr=512)
    with pl.section_vector():
        _register_shift(src, shift, dst)


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201])
def test_register_shift_unsigned_operand_is_9201_only(arch, monkeypatch, assert_golden):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))
    parsed = parse_target_program(_shift_kernel, ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched
    assert matched
    assert_golden(program, "vector-ir")
    source = CCECodegen(ir.SectionKind.Vector).generate_single(program, arch)
    assert_golden(source, "vector-cce")
    assert "vshl(" in source
    assert ("(RegTensor<uint32_t>&)" in source) == (arch == NpuArch.DAV_9201)
    params = []
    args = []
    for tile in ("src_0", "shift_0", "dst_0"):
        params.extend([f"__ubuf__ int32_t* {tile}", f"uint32_t {tile}__valid_row", f"uint32_t {tile}__valid_col"])
        args.extend([
            f"(__ubuf__ int32_t *){tile}.tile.data()",
            f"(uint32_t){tile}.tile.GetValidRow()",
            f"(uint32_t){tile}.tile.GetValidCol()",
        ])
    assert f"__simd_vf__ inline void _register_shift({', '.join(params)})" in source
    assert f"_register_shift({', '.join(args)});" in source


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201], ids=["3510", "9201"])
def test_vf_shift_runtime_scalar_count_abi(arch, monkeypatch, assert_golden):
    @pl.vector_function
    def shift(dst, count):
        preg = vf.create_mask(dtype=pl.DT_INT32)
        src = vf.full(-19, dtype=pl.DT_INT32)
        vf.store_align(dst, vf.shift_left(src, count, preg), preg, 0)
        vf.store_align(dst, vf.shift_right(src, count, preg), preg, 64)

    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Ptr[pl.DT_INT32], count: pl.DT_INT32):
        tile_type = pl.TileType(shape=[2, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(tile_type, addr=0)
        with pl.section_vector():
            shift(dst, count)

    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))
    parsed = parse_target_program(kernel, ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched
    assert matched
    assert_golden(program, "vector-ir")
    cpp = CCECodegen(ir.SectionKind.Vector).generate_single(program, arch)
    assert_golden(cpp, "vector-cce")


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201], ids=["3510", "9201"])
def test_vf_shift_right_b64_runtime_count(arch, monkeypatch):
    @pl.vector_function
    def shift(src, dst, count):
        preg = vf.create_mask(dtype=pl.DT_INT64)
        output_p = vf.create_mask(dtype=pl.DT_INT32)
        value = vf.load_align(src)
        unsigned = vf.bit_cast(value, dtype=pl.DT_UINT64)
        signed_result = vf.shift_right(value, count, preg)
        unsigned_result = vf.shift_right(unsigned, count, preg)
        vf.store_align(dst, vf.bit_cast(signed_result, dtype=pl.DT_INT32), output_p, 0)
        vf.store_align(dst, vf.bit_cast(unsigned_result, dtype=pl.DT_INT32), output_p, 64)

    @pl.jit(auto_mutex=False)
    def kernel(src: pl.Ptr[pl.DT_INT64], dst: pl.Ptr[pl.DT_INT32], count: pl.DT_INT32):
        src_type = pl.TileType(shape=[1, 32], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Vec)
        dst_type = pl.TileType(shape=[2, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
        src_tile = pl.make_tile(src_type, addr=0)
        dst_tile = pl.make_tile(dst_type, addr=256)
        with pl.section_vector():
            shift(src_tile, dst_tile, count)

    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))
    parsed = parse_target_program(kernel, ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched
    assert matched
    cpp = CCECodegen(ir.SectionKind.Vector).generate_single(program, arch)
    signed = "signed_result_0_shift_"
    unsigned = "unsigned_result_0_shift_"
    int32_view = "(RegTensor<int32_t>&)"
    uint32_view = "(RegTensor<uint32_t>&)"
    count_view = uint32_view if arch == NpuArch.DAV_9201 else int32_view
    for prefix, data_view in ((signed, int32_view), (unsigned, uint32_view)):
        assert f"vcmp_lt({prefix}_lt32_, {int32_view}{prefix}_norm_, {int32_view}{prefix}_bias_," in cpp
        assert f"vshr({data_view}{prefix}_lo1_, {data_view}{prefix}s_hi_, {count_view}{prefix}_c32_," in cpp
        assert f"vsel({int32_view}{prefix}_lod_, {int32_view}{prefix}_lo0_, {int32_view}{prefix}_lo1_," in cpp
    assert f"vshrs({int32_view}{signed}_hi1_, {int32_view}{signed}s_hi_, (int16_t)31," in cpp
    assert f"vbr({int32_view}{unsigned}_hi1_, (int32_t)0);" in cpp


@pytest.mark.parametrize("arch,count_dtype", [
    (NpuArch.DAV_3510, pl.DT_UINT32),
    (NpuArch.DAV_9201, pl.DT_UINT16),
    (NpuArch.DAV_9201, pl.DT_UINT32),
], ids=["3510-u32", "9201-u16", "9201-u32"])
def test_vf_shift_unsigned_register_count(arch, count_dtype, monkeypatch, assert_golden):
    @pl.vector_function
    def shift(dst):
        preg = vf.create_mask(dtype=pl.DT_INT32)
        src = vf.full(-19, dtype=pl.DT_INT32)
        count = vf.full(1, dtype=count_dtype)
        vf.store_align(dst, vf.shift_right(src, count, preg), preg)

    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Ptr[pl.DT_INT32]):
        tile_type = pl.TileType(shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
        dst = pl.make_tile(tile_type, addr=0)
        with pl.section_vector():
            shift(dst)

    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))
    parsed = parse_target_program(kernel, ir.SectionKind.Vector)
    program, matched = parsed.program, parsed.matched
    assert matched
    codegen = CCECodegen(ir.SectionKind.Vector)
    if arch == NpuArch.DAV_9201 and count_dtype == pl.DT_UINT32:
        assert_golden(program, "vector-ir")
        assert_golden(codegen.generate_single(program, arch), "vector-cce")
    else:
        with pytest.raises((RuntimeError, PyptoProError), match=r"vf\.shift_right .*shift register must be"):
            codegen.generate_single(program, arch)


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201])
@pytest.mark.parametrize(
    "mode,shape",
    [(pl.AccToVecMode.DualModeSplitM, [32, 64]), (pl.AccToVecMode.DualModeSplitN, [64, 32])],
)
def test_dual_destination_move_retains_3510_and_rejects_9201(arch, mode, shape, monkeypatch, codegen_9201):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))
    @pl.jit(auto_mutex=False)
    def kernel(x: pl.Ptr[pl.DT_FP32]):
        src = pl.make_tile(pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc), addr=0)
        dst = pl.make_tile(pl.TileType(shape=shape, dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec), addr=0)
        with pl.section_cube():
            pl.move(dst, src, acc_to_vec_mode=mode)

    if arch == NpuArch.DAV_9201:
        with pytest.raises(NotSupported, match="DualModeSplitM/DualModeSplitN"):
            codegen_9201(kernel, arch)
    else:
        cube, _ = codegen_9201(kernel, arch)
        assert "TMOV" in cube.content
