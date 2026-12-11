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
"""
A16W4 ScaledMM ST 测试脚本（仅 9201）。

A16W4 = 16bit 激活 x 4bit 权重，A 侧没有 scale：
    * mat_a：DT_FP16 / DT_BF16，仅 ND、a_trans=False；
    * mat_b：DT_FP4_E2M1 / DT_HF4，支持 ND/NZ、b_trans=True（2 元素/字节打包）；
    * scale_b：FP4 -> DT_FP8E8M0 [N, Ks, 2]；HF4 -> DT_HF4_SCALE [N, Ks, 1]（4 字节 b32 词，
      Ea | Eb<<8 | Ec<<16），Ks = ceil(K/64)，仅 ND、scale_b_trans=True；
    * out_dtype：由 mat_a 决定（FP16 -> FP16/FP32；BF16 -> BF16/FP32）。

golden 侧：A 直接按 fp16/bf16 取值（不做块缩放）；B 按类型解码——FP4 走半字节解包后乘 e8m0 块缩放，
HF4 走 b32 词解码（每 64 元素一组）。设备侧按 mat_b 类型分两个 kernel（FP4 用 e8m0 scale、
HF4 用 b32 词 scale），A/out 的 dtype 由实际入参推断；本文件为 A16W4 独立 ST，不与 A8W4/HIF4 用例混用。
"""

from dataclasses import dataclass
import os

import numpy as np
import pytest
from testcase.scaled_mm_4bit_utils import (
    K_BLOCK_SIZE_32,
    K_BLOCK_SIZE_64,
    e6m2_encode,
    hif4_decode,
    hif4_quantize,
    unpack_fp4_to_float32,
)
from testcase.scaled_mm_a16w4_test_case import A16W4_TESTS, A16W4Config
import torch
import torch.nn.functional as functional
import torch_npu

import pypto

SHAPE_DIM_2 = 2


@dataclass
class A16W4Inputs:
    a_npu: torch.Tensor
    b_npu: torch.Tensor
    scale_a_npu: torch.Tensor
    scale_b_npu: torch.Tensor
    bias_npu: torch.Tensor
    golden: torch.Tensor


# -----------------------------------------------------------------------------------------------------------
# 设备侧 kernel（A16W4 固定 a_trans=False / b_trans=True / scale_b_trans=True，A 侧无实际 scale）
# 按 mat_b 类型分两个 kernel：FP4 用 e8m0 scale（内轴 2），HF4 用 b32 词 scale（内轴 1）；
# A / out 的 dtype 由实际入参推断（FP16 或 BF16）。
# -----------------------------------------------------------------------------------------------------------
@pypto.frontend.jit(debug_options={"runtime_debug_mode": 0, "compile_debug_mode": 0})
def scaled_mm_a16w4_kernel(
    a_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC]),
    b_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC], dtype=pypto.DT_FP4_E2M1),
    out_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC]),
    scale_a_tensor: pypto.Tensor([pypto.STATIC, pypto.STATIC, pypto.STATIC], dtype=pypto.DT_FP8E8M0),
    scale_b_tensor: pypto.Tensor([pypto.STATIC, pypto.STATIC, pypto.STATIC], dtype=pypto.DT_FP8E8M0),
    bias_tensor: pypto.Tensor([pypto.STATIC, pypto.DYNAMIC]),
    config: A16W4Config,
):
    m, n = out_tensor.shape
    k = config.ori_shape[1]
    vm, vn = config.view_shape
    m_loop = (m + vm - 1) // vm
    n_loop = (n + vn - 1) // vn
    scale_k = (k + K_BLOCK_SIZE_64 - 1) // K_BLOCK_SIZE_64

    pypto.set_vec_tile_shapes(config.m_tile_shape[0], config.n_tile_shape[0])
    for m_idx in pypto.loop(0, m_loop, 1, name="LOOP_LO_mIdx", idx_name="m_idx"):
        for n_idx in pypto.loop(0, n_loop, 1, name="LOOP_L1_nIdx", idx_name="n_idx"):
            m_offset = m_idx * vm
            n_offset = n_idx * vn

            a_view = pypto.view(a_tensor, [vm, k], [m_offset, 0], valid_shape=[min(vm, m - m_offset), k])
            b_view = pypto.view(b_tensor, [vn, k], [n_offset, 0], valid_shape=[min(vn, n - n_offset), k])

            pypto.set_vec_tile_shapes(config.m_tile_shape[0], config.n_tile_shape[0], K_BLOCK_SIZE_32)
            # A16W4 的 A 侧 scale 数值被硬件忽略，仍需按 [M, Ks, 2] 与 mat_b 的 e8m0 分档一致传入。
            scale_a_view = pypto.view(
                scale_a_tensor,
                [vm, scale_k, SHAPE_DIM_2],
                [m_offset, 0, 0],
                valid_shape=[min(vm, m - m_offset), scale_k, SHAPE_DIM_2],
            )
            scale_b_view = pypto.view(
                scale_b_tensor,
                [vn, scale_k, SHAPE_DIM_2],
                [n_offset, 0, 0],
                valid_shape=[min(vn, n - n_offset), scale_k, SHAPE_DIM_2],
            )

            extend_params = None
            if config.has_bias:
                extend_params = {'bias_tensor': bias_tensor[:, n_offset:n_offset + vn]}

            tile_shape = (config.m_tile_shape, config.k_tile_shape, config.n_tile_shape)
            pypto.set_cube_tile_shapes(*tile_shape, config.enable_ksplit)

            out_view = pypto.scaled_mm(
                a_view,
                b_view,
                config.out_dtype,
                scale_a_view,
                scale_b_view,
                a_trans=False,
                b_trans=True,
                scale_b_trans=True,
                c_matrix_nz=config.c_format == "NZ",
                extend_params=extend_params,
            )
            pypto.assemble(out_view, [m_offset, n_offset], out_tensor)


@pypto.frontend.jit(debug_options={"runtime_debug_mode": 0, "compile_debug_mode": 0})
def scaled_mm_a16w4_hf4_kernel(
    a_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC]),
    b_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC], dtype=pypto.DT_HF4),
    out_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC]),
    scale_a_tensor: pypto.Tensor([pypto.STATIC, pypto.STATIC, pypto.STATIC], dtype=pypto.DT_HF4_SCALE),
    scale_b_tensor: pypto.Tensor([pypto.STATIC, pypto.STATIC, pypto.STATIC], dtype=pypto.DT_HF4_SCALE),
    bias_tensor: pypto.Tensor([pypto.STATIC, pypto.DYNAMIC]),
    config: A16W4Config,
):
    m, n = out_tensor.shape
    k = config.ori_shape[1]
    vm, vn = config.view_shape
    m_loop = (m + vm - 1) // vm
    n_loop = (n + vn - 1) // vn
    scale_k = (k + K_BLOCK_SIZE_64 - 1) // K_BLOCK_SIZE_64

    pypto.set_vec_tile_shapes(config.m_tile_shape[0], config.n_tile_shape[0])
    for m_idx in pypto.loop(0, m_loop, 1, name="LOOP_LO_mIdx", idx_name="m_idx"):
        for n_idx in pypto.loop(0, n_loop, 1, name="LOOP_L1_nIdx", idx_name="n_idx"):
            m_offset = m_idx * vm
            n_offset = n_idx * vn

            a_view = pypto.view(a_tensor, [vm, k], [m_offset, 0], valid_shape=[min(vm, m - m_offset), k])
            b_view = pypto.view(b_tensor, [vn, k], [n_offset, 0], valid_shape=[min(vn, n - n_offset), k])

            pypto.set_vec_tile_shapes(config.m_tile_shape[0], config.n_tile_shape[0], K_BLOCK_SIZE_32)
            # A16W4 的 A 侧 scale 数值被硬件忽略，仍需按 [M, Ks, 1] 与 mat_b 的 HIF4 词一致传入。
            scale_a_view = pypto.view(
                scale_a_tensor,
                [vm, scale_k, 1],
                [m_offset, 0, 0],
                valid_shape=[min(vm, m - m_offset), scale_k, 1],
            )
            scale_b_view = pypto.view(
                scale_b_tensor,
                [vn, scale_k, 1],
                [n_offset, 0, 0],
                valid_shape=[min(vn, n - n_offset), scale_k, 1],
            )

            extend_params = None
            if config.has_bias:
                extend_params = {'bias_tensor': bias_tensor[:, n_offset:n_offset + vn]}

            tile_shape = (config.m_tile_shape, config.k_tile_shape, config.n_tile_shape)
            pypto.set_cube_tile_shapes(*tile_shape, config.enable_ksplit)

            out_view = pypto.scaled_mm(
                a_view,
                b_view,
                config.out_dtype,
                scale_a_view,
                scale_b_view,
                a_trans=False,
                b_trans=True,
                scale_b_trans=True,
                c_matrix_nz=config.c_format == "NZ",
                extend_params=extend_params,
            )
            pypto.assemble(out_view, [m_offset, n_offset], out_tensor)


# -----------------------------------------------------------------------------------------------------------
# 输入与 golden 构造
# -----------------------------------------------------------------------------------------------------------
def _build_golden(config: A16W4Config, mat_a_cpu, b_value_cpu, scale_b_cpu, bias_cpu):
    """A 侧无块缩放：A 直接取值；B 侧按 FP4(e8m0) / HF4(b32 词) 两种口径分别解码后累加。"""
    m, k, n = config.ori_shape
    output_m, output_n = config.output_shape
    scale_k = (k + K_BLOCK_SIZE_64 - 1) // K_BLOCK_SIZE_64
    padded_k = scale_k * K_BLOCK_SIZE_64

    mat_a_f32 = mat_a_cpu.to(torch.float32)
    a_padded = functional.pad(mat_a_f32, (0, padded_k - k), "constant")
    if scale_b_cpu is not None:
        # FP4：每个 e8m0 字节覆盖 32 个元素，按 [N, Ks*2] 展开后逐元素对齐
        scale_b_f32 = scale_b_cpu.to(torch.float32).view(n, scale_k * SHAPE_DIM_2)
        scale_b_f32 = scale_b_f32.repeat_interleave(K_BLOCK_SIZE_32, dim=1)
        b_padded = functional.pad(b_value_cpu, (0, padded_k - k), "constant")
        b_padded = b_padded * scale_b_f32
    else:
        # HF4：hif4_decode 已按 b32 词做过块反量化
        b_padded = functional.pad(b_value_cpu, (0, padded_k - k), "constant")

    golden = torch.matmul(a_padded, b_padded.T)
    golden = functional.pad(golden, (0, output_n - n, 0, output_m - m), "constant")
    if bias_cpu is not None:
        golden = golden + bias_cpu.to(torch.float32).repeat_interleave(output_m, dim=0)
    return golden.to(A16W4Config.pto_to_torch(config.out_dtype))


def prepare_inputs(config: A16W4Config, device_id: int):
    m, k, n = config.ori_shape
    output_m, output_n = config.output_shape
    scale_k = (k + K_BLOCK_SIZE_64 - 1) // K_BLOCK_SIZE_64
    b_packed_shape = [n, (k + 1) // SHAPE_DIM_2]
    scale_a_shape = [m, scale_k, config.scale_inner]
    scale_b_shape = [n, scale_k, config.scale_inner]

    torch_a_dtype = A16W4Config.pto_to_torch(config.in_a_dtype)
    mat_a_cpu = torch.rand([m, k], dtype=torch.float32).uniform_(-3, 3).to(torch_a_dtype)

    def _to_npu(cpu_tensor):
        # bf16 / float8_e8m0fnu / uint32 没有可用的 numpy 等价类型，必须由 torch 张量直接搬运
        if isinstance(cpu_tensor, np.ndarray):
            cpu_tensor = torch.from_numpy(cpu_tensor)
        return cpu_tensor.to(f"npu:{device_id}")

    if config.in_b_dtype == pypto.DataType.DT_FP4_E2M1:
        b_packed_cpu = torch.randint(0, 255, b_packed_shape, dtype=torch.int32).to(torch.uint8)
        scale_b_cpu = torch.rand(scale_b_shape, dtype=torch.float32).uniform_(0.5, 1.5).to(torch.float8_e8m0fnu)
        b_value_cpu = unpack_fp4_to_float32(b_packed_cpu, [n, k])
        scale_b_for_golden = scale_b_cpu
    else:
        b_values = np.random.uniform(-3, 3, (n, k)).astype(np.float32)
        b_packed_np, b_words_np = hif4_quantize(b_values)
        b_packed_cpu = torch.from_numpy(b_packed_np)
        scale_b_cpu = torch.from_numpy(b_words_np)
        b_value_cpu = torch.from_numpy(hif4_decode(b_packed_np, b_words_np, k))
        scale_b_for_golden = None

    bias_cpu = None
    if config.has_bias:
        bias_cpu = torch.rand([1, output_n], dtype=torch.float32).uniform_(-3, 3)

    # A16W4 的 A 侧 scale 数值被硬件忽略：填 1.0 对应的编码值即可（FP4 用 e8m0=1.0，HF4 用 1.0 的 b32 词）
    if config.in_b_dtype == pypto.DataType.DT_FP4_E2M1:
        scale_a_cpu = torch.ones(scale_a_shape, dtype=torch.float32).to(torch.float8_e8m0fnu)
    else:
        scale_a_np = np.full(scale_a_shape, np.uint32(e6m2_encode(1.0)), dtype=np.uint32)
        scale_a_cpu = torch.from_numpy(scale_a_np)

    golden = _build_golden(config, mat_a_cpu, b_value_cpu, scale_b_for_golden, bias_cpu)

    a_npu = _to_npu(mat_a_cpu)
    b_npu = _to_npu(b_packed_cpu)
    if config.b_format == "NZ":
        b_npu = torch_npu.npu_format_cast(b_npu, 29)
    scale_a_npu = _to_npu(scale_a_cpu)
    scale_b_npu = _to_npu(scale_b_cpu)
    bias_npu = _to_npu(bias_cpu) if bias_cpu is not None else None

    return A16W4Inputs(a_npu, b_npu, scale_a_npu, scale_b_npu, bias_npu, golden)


def run_scaled_mm_a16w4_test(case: dict):
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    torch.npu.set_device(device_id)

    config = A16W4Config.from_test_case(case)
    inputs = prepare_inputs(config, device_id)

    output_m, output_n = config.output_shape
    out_torch_dtype = A16W4Config.pto_to_torch(config.out_dtype)
    out_npu = torch.zeros([output_m, output_n], dtype=out_torch_dtype, device=f"npu:{device_id}")
    # 无 bias 用例的 bias 形参用全 0 占位，kernel 内按 has_bias 决定是否参与计算
    bias_npu = inputs.bias_npu
    if bias_npu is None:
        bias_npu = torch.zeros([1, output_n], dtype=torch.float32, device=f"npu:{device_id}")

    kernel = (
        scaled_mm_a16w4_kernel
        if config.in_b_dtype == pypto.DataType.DT_FP4_E2M1
        else scaled_mm_a16w4_hf4_kernel
    )
    kernel(inputs.a_npu, inputs.b_npu, out_npu, inputs.scale_a_npu, inputs.scale_b_npu, bias_npu, config)

    atol, rtol = A16W4Config.get_tolerance(case["out_dtype"])
    assert torch.allclose(out_npu.cpu(), inputs.golden, atol=atol, rtol=rtol), (
        f"Test case {case['id']} ({case['name']}) failed"
    )


@pytest.mark.parametrize("case", [pytest.param(case, marks=pytest.mark.soc(*case["products"])) for case in A16W4_TESTS])
def test_scaled_mm_a16w4(case: dict):
    run_scaled_mm_a16w4_test(case)


def run_scaled_mm_a16w4_demo(run_mode):
    m_size, k_size, n_size = 256, 128, 64
    vm_view_size, vn_view_size = 128, 32

    if run_mode == "npu":
        mode = pypto.RunMode.NPU
    elif run_mode == "sim":
        mode = pypto.RunMode.SIM
    else:
        raise ValueError(f"Invalid run_mode: {run_mode}. Must be 'npu' or 'sim'")

    @pypto.frontend.jit(
        debug_options={"runtime_debug_mode": 0, "compile_debug_mode": 0}, runtime_options={"run_mode": mode}
    )
    def scaled_mm_a16w4_demo_kernel(
        a_tensor: pypto.Tensor([], pypto.DT_FP16),
        b_tensor: pypto.Tensor([], pypto.DT_FP4_E2M1),
        out_tensor: pypto.Tensor([], pypto.DT_FP16),
        scale_a_tensor: pypto.Tensor([], pypto.DT_FP8E8M0),
        scale_b_tensor: pypto.Tensor([], pypto.DT_FP8E8M0),
    ):
        pypto.set_cube_tile_shapes([64, 64], [64, 64], [64, 64])
        pypto.set_vec_tile_shapes(64, 64)

        m_loop = (m_size + vm_view_size - 1) // vm_view_size
        n_loop = (n_size + vn_view_size - 1) // vn_view_size

        for m_idx in pypto.loop(0, m_loop, 1, name="LOOP_LO_mIdx", idx_name="m_idx"):
            for n_idx in pypto.loop(0, n_loop, 1, name="LOOP_L1_nIdx", idx_name="n_idx"):
                m_offset = m_idx * vm_view_size
                n_offset = n_idx * vn_view_size

                a_view = a_tensor[m_offset:m_offset + vm_view_size, :]
                b_view = b_tensor[n_offset:n_offset + vn_view_size, :]

                # A16W4 的 A 侧 scale 数值被硬件忽略，仍需按 [M, Ks, 2] 与 mat_b 的 e8m0 分档一致传入。
                scale_a_view = scale_a_tensor[m_offset:m_offset + vm_view_size, :, :]
                scale_b_view = scale_b_tensor[n_offset:n_offset + vn_view_size, :, :]

                out_view = pypto.scaled_mm(
                    a_view,
                    b_view,
                    pypto.DT_FP16,
                    scale_a_view,
                    scale_b_view,
                    a_trans=False,
                    b_trans=True,
                    scale_b_trans=True,
                    c_matrix_nz=False,
                )
                out_tensor[m_offset:m_offset + vm_view_size, n_offset:n_offset + vn_view_size] = out_view

    scale_k = k_size // K_BLOCK_SIZE_64
    device = "npu:0" if run_mode == "npu" else "cpu"
    a = torch.randn([m_size, k_size], dtype=torch.float32).uniform_(-3, 3).to(torch.float16).to(device)
    b = torch.randint(0, 255, [n_size, k_size // SHAPE_DIM_2], dtype=torch.int32).to(torch.uint8).to(device)
    scale_a = torch.ones([m_size, scale_k, SHAPE_DIM_2], dtype=torch.float32).to(torch.float8_e8m0fnu).to(device)
    scale_b = torch.rand([n_size, scale_k, SHAPE_DIM_2], dtype=torch.float32).uniform_(0.5, 1.5)
    scale_b = scale_b.to(torch.float8_e8m0fnu).to(device)
    out = torch.zeros([m_size, n_size], dtype=torch.float16).to(device)

    scaled_mm_a16w4_demo_kernel(a, b, out, scale_a, scale_b)


if __name__ == "__main__":
    run_scaled_mm_a16w4_demo("npu")
