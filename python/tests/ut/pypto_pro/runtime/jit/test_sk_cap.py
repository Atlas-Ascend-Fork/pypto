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
"""``pl.jit(sk_cap=...)``: the merged superkernel entry/capability parameter.

``sk_cap`` replaces the former ``sk_bind``/``sk_cap`` pair — the capability mask only
means anything once the kernel is bound, so ``None`` means "no superkernel entry" and a
``pl.SkCap`` member (conventionally ``CAP_4_DISABLE_DCCI_ALL``) both enables and
configures it.
"""
from __future__ import annotations

import importlib
from unittest.mock import Mock

from pypto_pro._errors import InvalidArgument, NotSupported
import pypto_pro.language as pl
from pypto_pro.runtime.compile_config import get_jit_compile_config
from pypto_pro.runtime.jit import (
    CodegenResult,
    _build_jit_so,
    _codegen,
    _effective_sk_cap,
    _make_global_entry,
    _make_sk_bind_block,
    _make_sk_caller_parts,
    _parse_ir,
    _resolve_sk_cap,
    _uses_global_sync,
)
from pypto_pro.runtime.platform import NpuArch, normalize_arch
import pytest
from test_common import make_launch_param


def _target():
    return get_jit_compile_config().resolve_kernel_target(NpuArch.DAV_3510, has_cube=False, has_vector=True)


def _sk_bind_line(sk_cap: int) -> str:
    source = _make_sk_bind_block("k", [], _target(), sk_cap=sk_cap)
    return next(line for line in source.splitlines() if line.startswith("SK_BIND"))


def _target_variant(has_cube: bool, has_vector: bool):
    return get_jit_compile_config().resolve_kernel_target(
        NpuArch.DAV_3510, has_cube=has_cube, has_vector=has_vector
    )


FRACTAL = 2560


@pl.jit(auto_mutex=False)
def _tuple_move_kernel(_t: pl.Tensor[[64, 64], pl.DT_FP16]):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    d0 = pl.make_tile(lt, addr=0 * FRACTAL)
    d1 = pl.make_tile(lt, addr=1 * FRACTAL)
    d2 = pl.make_tile(lt, addr=2 * FRACTAL)
    d3 = pl.make_tile(lt, addr=3 * FRACTAL)
    s0 = pl.make_tile(mt, addr=0 * FRACTAL)
    s1 = pl.make_tile(mt, addr=1 * FRACTAL)
    s2 = pl.make_tile(mt, addr=2 * FRACTAL)
    s3 = pl.make_tile(mt, addr=3 * FRACTAL)
    with pl.section_cube():
        pl.move((d0, d1, d2, d3), (s0, s1, s2, s3))


@pl.jit(auto_mutex=False)
def _single_move_kernel(_t: pl.Tensor[[64, 64], pl.DT_FP16]):
    mt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
    lt = pl.TileType(shape=[16, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    d0 = pl.make_tile(lt, addr=0)
    s0 = pl.make_tile(mt, addr=0)
    with pl.section_cube():
        pl.move(d0, s0)


def _device_codegen(kernel, tmp_path):
    prepared = _parse_ir(kernel, arch=normalize_arch("3510"), build_dir=str(tmp_path))
    return _codegen(prepared)


def test_sk_entry_and_strided_move_helper_coexist(tmp_path):
    """An SK-bound kernel keeps the batch move's strided call and does not duplicate it."""
    cg = _device_codegen(_tuple_move_kernel, tmp_path)
    prelude, entries = _make_sk_caller_parts(
        cg, _target_variant(True, False), pl.SkCap.CAP_0_SK_ONLY
    )
    assert cg.content.count("__pypto_strided_l1l0a<decltype(") == 1
    assert cg.content.count("#include <pypto_datamove.h>") == 1
    assert "#include <pypto_datamove.h>" in cg.content
    assert "__sk__" in entries and "SK_BIND(" in entries
    # the helper lives in the device unit only
    assert "__pypto_strided" not in prelude + entries


def test_sk_entry_keeps_single_move_kernel_free_of_the_helper(tmp_path):
    cg = _device_codegen(_single_move_kernel, tmp_path)
    _, entries = _make_sk_caller_parts(cg, _target_variant(True, False), pl.SkCap.CAP_0_SK_ONLY)
    assert "__sk__" in entries and "SK_BIND(" in entries
    assert "__pypto_strided" not in cg.content


def test_sk_bind_seed_uses_compile_time_shape():
    """The count/sub-block seed follows target shape, not the runtime container type."""
    vec = _make_sk_bind_block("k", [], _target_variant(False, True), sk_cap=pl.SkCap.CAP_0_SK_ONLY)
    cube = _make_sk_bind_block("k", [], _target_variant(True, False), sk_cap=pl.SkCap.CAP_0_SK_ONLY)
    mix = _make_sk_bind_block("k", [], _target_variant(True, True), sk_cap=pl.SkCap.CAP_0_SK_ONLY)
    for single in (vec, cube):
        assert "sysArgs->skNumBlocks / " not in single
        assert "__pypto_seed_block_num((uint32_t)sysArgs->skNumBlocks);" in single
        assert "__pypto_seed_subblock_num(1);" in single
        assert "__pypto_seed_subblock_idx(0);" in single
    aiv_part, aic_part = mix.split("#else", 1)
    assert "sysArgs->skNumBlocks / 2" in aiv_part
    assert "__pypto_seed_subblock_num(2);" in aiv_part
    assert "__pypto_seed_subblock_idx((uint32_t)get_subblockid());" in aiv_part
    assert "sysArgs->skNumBlocks / " not in aic_part
    assert "__pypto_seed_block_num((uint32_t)sysArgs->skNumBlocks);" in aic_part
    assert "__pypto_seed_subblock_num(1);" in aic_part
    assert "__pypto_seed_subblock_idx(0);" in aic_part
    assert "#if defined(__DAV_VEC__)" in aiv_part
    for source in (vec, cube, mix):
        assert "GetTaskRatio" not in source


def test_sk_caller_prelude_seeds_subblock_from_shape():
    prelude, _ = _make_sk_caller_parts(_cg(has_cube=False, has_vector=True), _target_variant(False, True), 0)
    assert "__pypto_seed_subblock_num(1);" in prelude
    assert "__pypto_seed_subblock_idx(0);" in prelude
    mix_prelude, _ = _make_sk_caller_parts(_cg(has_cube=True, has_vector=True), _target_variant(True, True), 0)
    aiv_part, aic_part = mix_prelude.split("#else", 1)
    assert "__pypto_seed_subblock_num(2);" in aiv_part
    assert "__pypto_seed_subblock_idx((uint32_t)get_subblockid());" in aiv_part
    assert "__pypto_seed_subblock_num(1);" in aic_part
    assert "__pypto_seed_subblock_idx(0);" in aic_part


def _cg(**overrides) -> CodegenResult:
    return CodegenResult(
        build_dir="", content="", kernel_name="k",
        bisheng_cross_sync=False, needs_print_debug=False,
        launch_param=make_launch_param(),
        **overrides,
    )


def _entry_code(sk_cap: int | None, **cg_overrides) -> str:
    cg = _cg(**cg_overrides)
    prelude, sk_entry = (
        _make_sk_caller_parts(cg, _target(), sk_cap) if sk_cap is not None else ("", "")
    )
    return _make_global_entry("k", cg.entry_params, target=_target(), body_prelude=prelude) + sk_entry


# ---------------------------------------------------------------------------
# _resolve_sk_cap: None disables, a SkCap member (or combination) is the mask
# ---------------------------------------------------------------------------
def test_none_means_no_superkernel_entry():
    assert _resolve_sk_cap(None) is None


def test_members_match_the_official_sk_bind_bits():
    members = {member.name: int(member) for member in pl.SkCap}
    members["CAP_0_SK_ONLY"] = int(pl.SkCap.CAP_0_SK_ONLY)
    assert members == {
        "CAP_0_SK_ONLY": 0,
        "CAP_1_EARLY_START_WAIT": 1,
        "CAP_2_EARLY_START_SET": 2,
        "CAP_4_DISABLE_DCCI_ALL": 4,
        "CAP_8_DISABLE_BATCHMODE_CHECK": 8,
        "CAP_16_BLOCKDIM_SCALE_UP": 16,
    }


@pytest.mark.parametrize(
    "sk_cap",
    [
        pl.SkCap.CAP_0_SK_ONLY,
        pl.SkCap.CAP_1_EARLY_START_WAIT,
        pl.SkCap.CAP_2_EARLY_START_SET,
        pl.SkCap.CAP_1_EARLY_START_WAIT | pl.SkCap.CAP_2_EARLY_START_SET,
        pl.SkCap.CAP_4_DISABLE_DCCI_ALL,
        pl.SkCap.CAP_1_EARLY_START_WAIT | pl.SkCap.CAP_4_DISABLE_DCCI_ALL,
        pl.SkCap.CAP_8_DISABLE_BATCHMODE_CHECK,
        pl.SkCap.CAP_16_BLOCKDIM_SCALE_UP,
        pl.SkCap.CAP_4_DISABLE_DCCI_ALL | pl.SkCap.CAP_16_BLOCKDIM_SCALE_UP,
        pl.SkCap(31),
    ],
)
def test_valid_masks_pass_through(sk_cap):
    assert _resolve_sk_cap(sk_cap) == int(sk_cap)


def test_zero_enables_sk_without_capabilities():
    """0 requests the SK entry with cap=0; None still means no entry."""
    assert _resolve_sk_cap(pl.SkCap.CAP_0_SK_ONLY) == 0
    assert int(pl.SkCap.CAP_0_SK_ONLY) == 0


def test_unknown_bits_are_rejected():
    """IntFlag accepts unknown values, so the explicit mask check stays."""
    with pytest.raises(ValueError, match="unknown capability bits"):
        _resolve_sk_cap(pl.SkCap(32))


@pytest.mark.parametrize("sk_cap", [True, False, 0, 4, 4 | 16, 32, 4.0, "4"])
def test_raw_values_are_rejected(sk_cap):
    """The member name is the capability contract; raw ints (and bool/str) are refused."""
    with pytest.raises(TypeError, match="sk_cap must be a pl.SkCap member or None"):
        _resolve_sk_cap(sk_cap)


@pytest.mark.parametrize("value", [-1, -2, -31, -32, -64])
def test_negative_values_are_rejected(value):
    """IntFlag normalizes negative values on newer Python; reject them at construction."""
    with pytest.raises(ValueError, match="negative"):
        pl.SkCap(value)


@pytest.mark.parametrize("value", [32, 33, 64])
def test_out_of_range_bits_are_rejected(value):
    """IntFlag builds pseudo-members for unknown values; the mask check rejects them."""
    with pytest.raises(ValueError, match="unknown capability bits"):
        _resolve_sk_cap(pl.SkCap(value))


# ---------------------------------------------------------------------------
# Effective mask: unbacked early-start bits are dropped
# ---------------------------------------------------------------------------
def test_effective_sk_cap_keeps_none():
    assert _effective_sk_cap(None, "anything") is None


@pytest.mark.parametrize(
    "sk_cap, content, expected",
    [
        (pl.SkCap.CAP_1_EARLY_START_WAIT, "", 0),
        (pl.SkCap.CAP_2_EARLY_START_SET, "", 0),
        (pl.SkCap.CAP_1_EARLY_START_WAIT, "AscendC::WaitPreTaskEnd<true>();",
         pl.SkCap.CAP_1_EARLY_START_WAIT),
        (pl.SkCap.CAP_2_EARLY_START_SET, "AscendC::SetNextTaskStart();",
         pl.SkCap.CAP_2_EARLY_START_SET),
        (pl.SkCap.CAP_1_EARLY_START_WAIT | pl.SkCap.CAP_2_EARLY_START_SET,
         "AscendC::WaitPreTaskEnd();", pl.SkCap.CAP_1_EARLY_START_WAIT),
        (pl.SkCap.CAP_1_EARLY_START_WAIT | pl.SkCap.CAP_4_DISABLE_DCCI_ALL,
         "AscendC::WaitPreTaskEnd();",
         pl.SkCap.CAP_1_EARLY_START_WAIT | pl.SkCap.CAP_4_DISABLE_DCCI_ALL),
        (pl.SkCap.CAP_4_DISABLE_DCCI_ALL, "", pl.SkCap.CAP_4_DISABLE_DCCI_ALL),
    ],
)
def test_effective_sk_cap_drops_unbacked_bits(sk_cap, content, expected):
    assert _effective_sk_cap(sk_cap, content) == expected


def test_sk_cap_validation_is_local_to_each_variant(monkeypatch):
    jit = importlib.import_module("pypto_pro.runtime.jit")
    declared = pl.SkCap.CAP_2_EARLY_START_SET
    kernel = jit._TileJitKernel(lambda: None, arch=NpuArch.DAV_3510, compile_timeout=30, sk_cap=declared)
    monkeypatch.setattr(jit, "_setup_arch_env", lambda arch: arch)
    monkeypatch.setattr(jit, "_parse_ir", lambda *args, **kwargs: None)
    without_set = _cg(has_vector=True)
    with_set = _cg(has_vector=True)
    with_set.content = "AscendC::SetNextTaskStart();"
    monkeypatch.setattr(jit, "_codegen", Mock(side_effect=[without_set, with_set]))
    build = Mock(return_value="unused.so")
    monkeypatch.setattr(jit, "_build_jit_so", build)
    monkeypatch.setattr(jit, "_build_launch_entry", Mock())

    bound = kernel._bind_static_shapes(None)
    for key, expected in enumerate((pl.SkCap.CAP_0_SK_ONLY, declared)):
        spec = jit._LaunchSpec(None, key, None, None, None)
        compiled = kernel._compile_variant(spec, bound)
        assert build.call_args.kwargs["sk_cap"] == expected
        assert compiled.sk_cap == expected
        assert kernel._sk_cap == declared


@pytest.mark.parametrize(
    "content, expected",
    [
        ("AscendC::SyncAll();", True),
        ("AscendC::SyncAll<false>();", True),
        ("SYNCALL<SyncCoreType::AICOnly>();", True),
        ("AscendC::WaitPreTaskEnd();", False),
        ("", False),
    ],
)
def test_uses_global_sync_detects_emitted_spellings(content, expected):
    assert _uses_global_sync(content) is expected


# ---------------------------------------------------------------------------
# The mask reaches the SK_BIND record
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sk_cap", [0, 4, 4 | 16, 31])
def test_mask_is_written_into_sk_bind(sk_cap):
    assert _sk_bind_line(sk_cap) == f"SK_BIND(k, {sk_cap}, k_sk<0>, k_sk<1>, k_sk<2>, k_sk<3>);"


def test_bare_enable_is_the_callers_choice_of_mask():
    """There is no implicit default: ``None`` disables, the caller states the mask."""
    assert _sk_bind_line(4) == "SK_BIND(k, 4, k_sk<0>, k_sk<1>, k_sk<2>, k_sk<3>);"


# ---------------------------------------------------------------------------
# Sub-kernel block count normalization (MIX 1:2 AIV count vs logical block count)
# ---------------------------------------------------------------------------
def test_tile_block_records_are_always_seeded():
    """SK entries always seed count/index/sub-block; no usage detection is required."""
    source = _make_sk_bind_block("k", [], _target(), sk_cap=4)
    assert "__pypto_seed_block_idx((uint32_t)sysArgs->skBlockIdx);" in source
    assert "__pypto_seed_block_num((uint32_t)sysArgs->skNumBlocks);" in source
    assert "__pypto_seed_subblock_num(1);" in source


# ---------------------------------------------------------------------------
# global entry responsibility: signature + schedmode only, SK setup via prelude
# ---------------------------------------------------------------------------
def test_global_entry_takes_an_opaque_prelude_and_stays_sk_agnostic():
    source = _make_global_entry("k", [], target=_target(), schedmode=1, body_prelude="    seed();\n")
    assert "__schedmode__(1) __global__ __vector__ void k(" in source
    assert "    seed();\n    ::k_impl();" in source


def test_non_fused_entry_seeds_block_meta_records():
    """The shared impl reads the pypto_block_meta.h records, so the non-fused entry
    always seeds both records in an SK build."""
    source = _entry_code(4)
    assert "__pypto_seed_block_num((uint32_t)__pypto_raw_block_num());" in source
    assert "__pypto_seed_block_idx((uint32_t)__pypto_raw_block_idx());" in source


def test_non_sk_build_does_not_reference_the_seed_helpers():
    """The seed helpers exist in the __PYPTO_SK_BLOCK__ header branch only."""
    source = _entry_code(None)
    assert "__pypto_seed_block_num(" not in source
    assert "__pypto_seed_block_idx(" not in source
    # The entry itself is still rendered (the launcher always needs it).
    assert "__global__" in source


def test_non_fused_entry_clears_stale_early_start_config():
    """Early-start capable binaries always zero the block-local config on a plain launch.

    The V3 SetNextTaskStart / WaitPreTaskEnd implementations read
    ``g_super_kernel_early_start_config``; a stale non-zero value left by a previous
    superkernel task on the same core would emit an unpaired sync and stall the launch.
    The reset is unconditional for SK builds carrying cap bits 1/2: the header that
    declares the symbol is included for every SK build, so no content detection is
    needed.
    """
    reset = "g_super_kernel_early_start_config = 0;"
    # Cap bits 1/2: always reset, whether or not this kernel uses the sync ops.
    source = _entry_code(2)
    assert reset in source
    # No early-start cap bit: the V3 config is never read, no reset.
    source = _entry_code(4)
    assert reset not in source
    # Non-SK build: no SK entry and no reset.
    source = _entry_code(None)
    assert reset not in source


# ---------------------------------------------------------------------------
# pl.jit surface
# ---------------------------------------------------------------------------
def test_jit_accepts_cap_and_combination():
    @pl.jit(auto_mutex=False, sk_cap=pl.SkCap.CAP_4_DISABLE_DCCI_ALL)
    def one(x: pl.Tensor[[64], pl.DT_FP32]):
        pl.system.bar_all()

    @pl.jit(
        auto_mutex=False,
        sk_cap=pl.SkCap.CAP_4_DISABLE_DCCI_ALL | pl.SkCap.CAP_16_BLOCKDIM_SCALE_UP,
    )
    def combined(x: pl.Tensor[[64], pl.DT_FP32]):
        pl.system.bar_all()

    assert one._sk_cap == 4
    assert combined._sk_cap == 4 | 16


def test_jit_accepts_sk_only_cap():
    @pl.jit(auto_mutex=False, sk_cap=pl.SkCap.CAP_0_SK_ONLY)
    def kernel(x: pl.Tensor[[64], pl.DT_FP32]):
        pl.system.bar_all()

    assert kernel._sk_cap == 0


def test_jit_defaults_to_no_superkernel_entry():
    @pl.jit(auto_mutex=False)
    def kernel(x: pl.Tensor[[64], pl.DT_FP32]):
        pl.system.bar_all()

    assert kernel._sk_cap is None


def test_removed_sk_bind_parameter_is_rejected():
    with pytest.raises(InvalidArgument, match="unexpected keyword argument\\(s\\): sk_bind"):

        @pl.jit(auto_mutex=False, sk_bind=True)
        def kernel(x: pl.Tensor[[64], pl.DT_FP32]):
            pl.system.bar_all()


@pytest.mark.parametrize("sk_cap", [True, 0, 4, 4 | 16, 32, "4"])
def test_jit_rejects_raw_caps(sk_cap):
    """Raw ints (the previous API) are no longer accepted."""
    with pytest.raises(TypeError, match="pl.SkCap"):

        @pl.jit(auto_mutex=False, sk_cap=sk_cap)
        def kernel(x: pl.Tensor[[64], pl.DT_FP32]):
            pl.system.bar_all()


@pytest.mark.parametrize("sk_cap", [pl.SkCap.CAP_0_SK_ONLY, pl.SkCap.CAP_4_DISABLE_DCCI_ALL])
def test_jit_simt_rejects_sk_cap(sk_cap):
    """A standalone SIMT kernel cannot emit an SK entry, including SK-only cap 0."""
    with pytest.raises(NotSupported, match="does not support: sk_cap"):

        @pl.jit(mode="simt", max_threads=32, sk_cap=sk_cap)
        def kernel(x: pl.Tensor[[64], pl.DT_FP32]):
            pl.simt.linear_thread_idx()


def test_build_jit_so_rejects_simt_sk_cap():
    """The build choke point also rejects a programmatic SIMT sk_cap path."""
    with pytest.raises(NotSupported, match="standalone SIMT"):
        _build_jit_so(
            _cg(simt_kernel=True),
            NpuArch.DAV_3510,
            clean_up=False,
            compile_timeout=1,
            target=_target(),
            sk_cap=pl.SkCap.CAP_4_DISABLE_DCCI_ALL,
        )


def test_jit_rejects_invalid_cap_values():
    with pytest.raises(ValueError):

        @pl.jit(auto_mutex=False, sk_cap=pl.SkCap(32))
        def kernel(x: pl.Tensor[[64], pl.DT_FP32]):
            pl.system.bar_all()
