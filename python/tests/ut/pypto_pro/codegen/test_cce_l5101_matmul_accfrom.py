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

"""DAV_5101 (kirin9050) AccFrom matmul emission.

多 K 片末片：``matmul_acc`` 的 acc 为 INT32 partial 累加器、输出为 out dtype。pto 没有对应的
公开指令，Pro 侧按 tileop（``tileop/cube/impl/litenpu/mmad_macro_impl.h`` 的
``TMatmulMacroAccFromImpl``）的配方自行组配 ``MatmulConfig`` + ``TMatmulCore``，并依赖 kernel
序言里的 ``PtoMatmulConfigValue`` helper（``MatmulConfig::Build()`` 是 host 侧成员）。
"""

import pypto_pro.language as pl


def _compile_to_cce(kernel, arch: str = "5101") -> str:
    import tempfile

    from pypto_pro.runtime.jit import _codegen as generate
    from pypto_pro.runtime.jit import _parse_ir
    from pypto_pro.runtime.platform import normalize_arch

    with tempfile.TemporaryDirectory() as build_dir:
        return generate(_parse_ir(kernel, normalize_arch(arch), build_dir=build_dir)).content


def _accfrom_kernel(dst_dtype, lhs_dtype, *, quant=False):
    """多 K 片末片：dst 为 out dtype、acc 为 INT32，lhs/rhs 为输入 dtype。"""
    rhs_dtype = lhs_dtype

    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        dst = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=dst_dtype, target_memory=pl.MemorySpace.Mat), addr=0x0000
        )
        acc = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Mat), addr=0x4000
        )
        lhs = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=lhs_dtype, target_memory=pl.MemorySpace.Mat), addr=0x8000
        )
        rhs = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=rhs_dtype, target_memory=pl.MemorySpace.Right), addr=0x0000
        )
        if quant:
            quant_pre = pl.make_tile(
                pl.TileType(shape=[1, 64], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Scaling), addr=0x0000
            )
            pl.matmul_acc(dst, acc, lhs, rhs, phase=pl.AccPhase.Final, quant_pre=quant_pre)
        else:
            pl.matmul_acc(dst, acc, lhs, rhs, phase=pl.AccPhase.Final)

    return main


def test_l5101_accfrom_fp16_emits_scalar_pre_quant(monkeypatch):
    """f16→fp16 末片：标量档反量化（DeqF16Scalar），不能走 DeqF16Vector。"""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    cpp = _compile_to_cce(_accfrom_kernel(pl.DT_FP16, pl.DT_FP16))

    # 序言 helper：MatmulConfig::Build() 不能在 [aicore] 体内直接调用。
    assert "__aicore__ inline uint64_t PtoMatmulConfigValue(const MatmulConfig& cfg)" in cpp
    # 5101 的 Cube 与 Vector 共用一个 SU，整段 kernel 体只出一份（不再按 __DAV_CUBE__ /
    # __DAV_VEC__ 分两份），因此序言 helper 也只出一份。
    assert cpp.count("#ifndef PYPTO_MATMUL_CONFIG_VALUE_DEFINED") == 1
    assert "__DAV_VEC__" not in cpp

    # 指令形态：TMatmulCore + int32 acc 的 cbuf 指针 + 标量档配置。
    assert "TMatmulCore<decltype(" in cpp
    assert "(uint16_t)" in cpp and ".GetValidCol()" in cpp
    assert "(__cbuf__ int32_t*)GetCbufTilePtr(" in cpp
    assert "PtoMatmulConfigValue(" in cpp
    assert ".initCtrl = false;" in cpp
    assert ".preQuant = MatmulPreQuant::DeqF16Scalar;" in cpp
    assert "SetMFpcForFp16<half>();" in cpp
    assert "SetMQuantPre<half>(0.0f);" in cpp

    # 标量档不写 preQuantTileAddr（未下发 per-channel scale）。
    assert "preQuantTileAddr" not in cpp
    assert "SetMFpcFromConfig" not in cpp
    assert "TMATMUL_ACC" not in cpp


def test_l5101_accfrom_quantized_emits_vector_pre_quant(monkeypatch):
    """s8→fp16 末片带 quant_pre：走向量档，scale 地址进 m_fpc。"""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    cpp = _compile_to_cce(_accfrom_kernel(pl.DT_FP16, pl.DT_INT8, quant=True))

    assert "TMatmulCore<decltype(" in cpp
    assert ".preQuant = MatmulPreQuant::DeqF16Vector;" in cpp
    assert ".preQuantTileAddr = (uint64_t)" in cpp
    assert ".quantMode = MatmulQuantMode::VectorQuant;" in cpp
    assert "SetMFpcFromConfig<int8_t, MatmulPreQuant::DeqF16Vector>(MatmulPreRelu::NoRelu," in cpp
    assert "SetMFpcForFp16" not in cpp


def test_l5101_single_k_slice_does_not_emit_the_prologue_helper(monkeypatch):
    """单 K 片（无 int32 acc）仍走通用档，不引入序言 helper。"""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        dst = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat), addr=0x0000
        )
        lhs = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat), addr=0x4000
        )
        rhs = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right), addr=0x0000
        )
        pl.matmul(dst, lhs, rhs)

    cpp = _compile_to_cce(main)

    assert "TMATMUL" in cpp
    assert "PtoMatmulConfigValue" not in cpp
    assert "PYPTO_MATMUL_CONFIG_VALUE_DEFINED" not in cpp


def _bias_kernel():
    """带 bias 的 matmul：bias 驻留 L1，经 BT 广播下发。"""

    @pl.jit(auto_mutex=False)
    def main(bias: pl.Tensor([1, 64], pl.DT_INT32)):
        acc = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Mat), addr=0x0000
        )
        lhs = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat), addr=0x4000
        )
        rhs = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right), addr=0x0000
        )
        bias_mat = pl.make_tile(
            pl.TileType(shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Mat), addr=0x8000
        )
        bias_bt = pl.make_tile(
            pl.TileType(shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Bias), addr=0x0000
        )
        pl.load(bias_mat, bias, [0, 0])
        pl.move(bias_bt, bias_mat)
        pl.matmul(acc, lhs, rhs, bias_bt, phase=pl.AccPhase.Final)

    return main


def _accumulator_kernel(dst_dtype, lhs_dtype=pl.DT_FP16):
    """首片写 int32 累加器：dst 为 INT32，lhs/rhs 为输入 dtype。"""

    @pl.jit(auto_mutex=False)
    def main(_jit_entry: pl.DT_INT64):
        acc = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Mat), addr=0x0000
        )
        lhs = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=lhs_dtype, target_memory=pl.MemorySpace.Mat), addr=0x4000
        )
        rhs = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=lhs_dtype, target_memory=pl.MemorySpace.Right), addr=0x0000
        )
        pl.matmul(acc, lhs, rhs, phase=pl.AccPhase.Final)

    return main


def test_l5101_accumulator_uses_the_acc_fractal(monkeypatch):
    """累加器必须按 fractalCSize(1024) 声明。

    云侧累加器在 ``MemorySpace.Acc``，该空间天然拿 1024；kirin 没有 Acc 空间，累加器落在
    L1 Mat，默认会拿到 NZ 的 512。写累加器的宏指令与读它的 AccFrom 只有双方都用 1024 才对齐
    fractal 步进，否则第二个 16 列 fractal 起结果就错（实测 N=16 对、N≥32 错）。
    """
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    cpp = _compile_to_cce(_accumulator_kernel(pl.DT_INT32))

    assert "TileType::Mat, int32_t, 64, 64, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024," in cpp
    assert "TileType::Mat, int32_t, 64, 64, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512," not in cpp


def test_l5101_accumulator_cannot_be_loaded_into(monkeypatch):
    """已判定为累加器的 L1 tile 不能被 DMA 填充：L1 的 NZ 搬运只接受 512 fractal。

    判定发生在 matmul 的 INT32 dst / acc 上，所以这里先让 tile 当累加器，再试着写它。
    """
    from pypto_pro._errors import NotSupported
    import pytest

    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    @pl.jit(auto_mutex=False)
    def main(src: pl.Tensor([64, 64], pl.DT_INT32)):
        acc = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Mat), addr=0x0000
        )
        lhs = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat), addr=0x4000
        )
        rhs = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right), addr=0x0000
        )
        pl.matmul(acc, lhs, rhs, phase=pl.AccPhase.Final)
        pl.load(acc, src, [0, 0])

    with pytest.raises(NotSupported) as exc_info:
        _compile_to_cce(main)
    # The source excerpt can include the assertion itself. Check only the diagnostic.
    diagnostic = str(exc_info.value).splitlines()[0]
    assert "load: cannot load into an INT32 Mat accumulator with fractal=1024 on DAV_5101" in diagnostic


def test_l5101_int32_bias_tile_may_still_be_loaded(monkeypatch):
    """bias 也是 L1 里的 int32 tile，但它不是累加器，不能被上面的守卫误伤。"""
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    cpp = _compile_to_cce(_bias_kernel())

    assert "TileType::Mat, int32_t, 1, 64, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512," in cpp
