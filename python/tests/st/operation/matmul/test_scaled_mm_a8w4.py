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
ScaledMM A8W4 ST test script.
mat_a 为 DT_FP8E4M3、mat_b 为 DT_FP4_E2M1（非对称 MX 组合）
Supports both pytest and direct execution modes.
"""

from dataclasses import dataclass
import os

import numpy as np
import pytest
from testcase.scaled_mm_4bit_utils import (
    K_BLOCK_SIZE_32,
    K_BLOCK_SIZE_64,
    hif4_decode,
    hif4_quantize,
    unpack_fp4_to_float32,
)
from testcase.scaled_mm_a8w4_test_case import A8W4_TESTS, A8W4Config
import torch
import torch.nn.functional as functional
import torch_npu

import pypto

SHAPE_DIM_2 = 2


@dataclass
class A8W4Inputs:
    a_npu: torch.Tensor
    b_npu: torch.Tensor
    scale_a_npu: torch.Tensor
    scale_b_npu: torch.Tensor
    bias_npu: torch.Tensor
    golden: torch.Tensor


@pypto.frontend.jit(debug_options={"runtime_debug_mode": 0, "compile_debug_mode": 0})
def scaled_mm_a8w4_kernel(
    a_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC], dtype=pypto.DT_FP8E4M3),
    b_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC], dtype=pypto.DT_FP4_E2M1),
    out_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC]),
    scale_a_tensor: pypto.Tensor([pypto.STATIC, pypto.STATIC, pypto.STATIC], dtype=pypto.DT_FP8E8M0),
    scale_b_tensor: pypto.Tensor([pypto.STATIC, pypto.STATIC, pypto.STATIC], dtype=pypto.DT_FP8E8M0),
    bias_tensor: pypto.Tensor([pypto.STATIC, pypto.DYNAMIC]),
    config: A8W4Config,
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

            if config.a_trans:
                a_view = pypto.view(a_tensor, [k, vm], [0, m_offset], valid_shape=[k, min(vm, m - m_offset)])
            else:
                a_view = pypto.view(a_tensor, [vm, k], [m_offset, 0], valid_shape=[min(vm, m - m_offset), k])

            if config.b_trans:
                b_view = pypto.view(b_tensor, [vn, k], [n_offset, 0], valid_shape=[min(vn, n - n_offset), k])
            else:
                b_view = pypto.view(b_tensor, [k, vn], [0, n_offset], valid_shape=[k, min(vn, n - n_offset)])

            pypto.set_vec_tile_shapes(config.m_tile_shape[0], config.n_tile_shape[0], K_BLOCK_SIZE_32)

            if config.scale_a_trans:
                scale_a_view = pypto.view(
                    scale_a_tensor,
                    [scale_k, vm, SHAPE_DIM_2],
                    [0, m_offset, 0],
                    valid_shape=[scale_k, min(vm, m - m_offset), SHAPE_DIM_2],
                )
            else:
                scale_a_view = pypto.view(
                    scale_a_tensor,
                    [vm, scale_k, SHAPE_DIM_2],
                    [m_offset, 0, 0],
                    valid_shape=[min(vm, m - m_offset), scale_k, SHAPE_DIM_2],
                )

            if config.scale_b_trans:
                scale_b_view = pypto.view(
                    scale_b_tensor,
                    [vn, scale_k, SHAPE_DIM_2],
                    [n_offset, 0, 0],
                    valid_shape=[min(vn, n - n_offset), scale_k, SHAPE_DIM_2],
                )
            else:
                scale_b_view = pypto.view(
                    scale_b_tensor,
                    [scale_k, vn, SHAPE_DIM_2],
                    [0, n_offset, 0],
                    valid_shape=[scale_k, min(vn, n - n_offset), SHAPE_DIM_2],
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
                a_trans=config.a_trans,
                b_trans=config.b_trans,
                scale_a_trans=config.scale_a_trans,
                scale_b_trans=config.scale_b_trans,
                c_matrix_nz=config.c_format == "NZ",
                extend_params=extend_params,
            )
            pypto.assemble(out_view, [m_offset, n_offset], out_tensor)


@pypto.frontend.jit(debug_options={"runtime_debug_mode": 0, "compile_debug_mode": 0})
def scaled_mm_a8w4_hf4_kernel(
    a_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC], dtype=pypto.DT_FP8E4M3),
    b_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC], dtype=pypto.DT_HF4),
    out_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC]),
    scale_a_tensor: pypto.Tensor([pypto.STATIC, pypto.STATIC, pypto.STATIC], dtype=pypto.DT_FP8E8M0),
    scale_b_tensor: pypto.Tensor([pypto.STATIC, pypto.STATIC, pypto.STATIC], dtype=pypto.DT_HF4_SCALE),
    bias_tensor: pypto.Tensor([pypto.STATIC, pypto.DYNAMIC]),
    config: A8W4Config,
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

            if config.a_trans:
                a_view = pypto.view(a_tensor, [k, vm], [0, m_offset], valid_shape=[k, min(vm, m - m_offset)])
            else:
                a_view = pypto.view(a_tensor, [vm, k], [m_offset, 0], valid_shape=[min(vm, m - m_offset), k])

            if config.b_trans:
                b_view = pypto.view(b_tensor, [vn, k], [n_offset, 0], valid_shape=[min(vn, n - n_offset), k])
            else:
                b_view = pypto.view(b_tensor, [k, vn], [0, n_offset], valid_shape=[k, min(vn, n - n_offset)])

            pypto.set_vec_tile_shapes(config.m_tile_shape[0], config.n_tile_shape[0], K_BLOCK_SIZE_32)

            if config.scale_a_trans:
                scale_a_view = pypto.view(
                    scale_a_tensor,
                    [scale_k, vm, SHAPE_DIM_2],
                    [0, m_offset, 0],
                    valid_shape=[scale_k, min(vm, m - m_offset), SHAPE_DIM_2],
                )
            else:
                scale_a_view = pypto.view(
                    scale_a_tensor,
                    [vm, scale_k, SHAPE_DIM_2],
                    [m_offset, 0, 0],
                    valid_shape=[min(vm, m - m_offset), scale_k, SHAPE_DIM_2],
                )

            if config.scale_b_trans:
                scale_b_view = pypto.view(
                    scale_b_tensor,
                    [vn, scale_k, 1],
                    [n_offset, 0, 0],
                    valid_shape=[min(vn, n - n_offset), scale_k, 1],
                )
            else:
                scale_b_view = pypto.view(
                    scale_b_tensor,
                    [scale_k, vn, 1],
                    [0, n_offset, 0],
                    valid_shape=[scale_k, min(vn, n - n_offset), 1],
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
                a_trans=config.a_trans,
                b_trans=config.b_trans,
                scale_a_trans=config.scale_a_trans,
                scale_b_trans=config.scale_b_trans,
                c_matrix_nz=config.c_format == "NZ",
                extend_params=extend_params,
            )
            pypto.assemble(out_view, [m_offset, n_offset], out_tensor)


def _expand_scale_a(scale_a_cpu, config, m, scale_k):
    """把 A 侧 e8m0 scale 展开成 [m, Kpadded] 的 FP32。"""
    scale_k_32 = scale_k * SHAPE_DIM_2
    if config.scale_a_trans:
        scale_a_tmp = torch.transpose(scale_a_cpu, -2, -1).reshape(scale_k_32, m).T
    else:
        scale_a_tmp = scale_a_cpu.view(m, scale_k_32)
    return scale_a_tmp.to(torch.float32).repeat_interleave(K_BLOCK_SIZE_32, dim=1)


def _expand_scale_b(scale_b_cpu, config, n, scale_k):
    """把 B 侧 e8m0 scale 展开成 [Kpadded, n] 的 FP32（仅 FP4 权重使用）。"""
    scale_k_32 = scale_k * SHAPE_DIM_2
    if config.scale_b_trans:
        scale_b_tmp = scale_b_cpu.view(n, scale_k_32).T
    else:
        scale_b_tmp = torch.transpose(scale_b_cpu, -2, -1).reshape(scale_k_32, n)
    return scale_b_tmp.to(torch.float32).repeat_interleave(K_BLOCK_SIZE_32, dim=0)


def prepare_inputs(config: A8W4Config, device_id: int):
    m, k, n = config.ori_shape
    output_m, output_n = config.output_shape
    a_shape = [k, m] if config.a_trans else [m, k]
    b_shape = [n, k] if config.b_trans else [k, n]
    # 4bit 每元素 0.5 字节，mat_b 逻辑内轴按 2 元素/字节打包
    b_packed_shape = [n, k // SHAPE_DIM_2] if config.b_trans else [k, n // SHAPE_DIM_2]

    scale_k = (k + K_BLOCK_SIZE_64 - 1) // K_BLOCK_SIZE_64
    padding_k = scale_k * K_BLOCK_SIZE_64 - k
    scale_a_shape = [scale_k, m, SHAPE_DIM_2] if config.scale_a_trans else [m, scale_k, SHAPE_DIM_2]
    scale_b_shape = (
        [n, scale_k, config.scale_inner] if config.scale_b_trans else [scale_k, n, config.scale_inner]
    )

    torch_in_dtype = A8W4Config.pto_to_torch(config.in_dtype)
    mat_a_cpu = torch.rand(a_shape, dtype=torch.float32).uniform_(-3, 3).to(torch_in_dtype)
    scale_a_cpu = torch.rand(scale_a_shape, dtype=torch.float32).uniform_(0, 1).to(torch.float8_e8m0fnu)

    # bias 类型需与输出类型一致
    out_torch_dtype = A8W4Config.pto_to_torch(config.out_dtype)
    bias_cpu = (
        torch.rand([1, output_n], dtype=torch.float32).uniform_(-3, 3).to(out_torch_dtype)
        if config.has_bias
        else None
    )

    scale_a_tmp = _expand_scale_a(scale_a_cpu, config, m, scale_k)

    if config.in_b_dtype == pypto.DataType.DT_HF4:
        # HF4 权重：量化成打包字节 + 每 64 元素一个 b32 scale 词，golden 直接按词解码
        rng = np.random.default_rng(0)
        b_values = rng.uniform(-3, 3, (n, k)).astype(np.float32)
        b_packed_np, b_words_np = hif4_quantize(b_values)
        mat_b_cpu = torch.from_numpy(np.ascontiguousarray(b_packed_np))
        scale_b_cpu = torch.from_numpy(np.ascontiguousarray(b_words_np))
        mat_b_tmp = torch.from_numpy(hif4_decode(b_packed_np, b_words_np, k))
        mat_b_tmp = mat_b_tmp.T if config.b_trans else mat_b_tmp
        mat_b_tmp = functional.pad(mat_b_tmp, ((0, 0, 0, padding_k)), "constant")
    else:
        mat_b_cpu = torch.randint(0, 255, b_packed_shape, dtype=torch.int32).to(torch.uint8)
        scale_b_cpu = torch.rand(scale_b_shape, dtype=torch.float32).uniform_(0, 1).to(torch.float8_e8m0fnu)
        scale_b_tmp = _expand_scale_b(scale_b_cpu, config, n, scale_k)
        mat_b_tmp = unpack_fp4_to_float32(mat_b_cpu, b_shape)
        mat_b_tmp = mat_b_tmp.T if config.b_trans else mat_b_tmp
        mat_b_tmp = functional.pad(mat_b_tmp, ((0, 0, 0, padding_k)), "constant")
        mat_b_tmp = scale_b_tmp * mat_b_tmp

    mat_a_tmp = mat_a_cpu.to(torch.float32).T if config.a_trans else mat_a_cpu.to(torch.float32)
    mat_a_tmp = functional.pad(mat_a_tmp, ((0, padding_k, 0, 0)), "constant")
    mat_a_tmp = mat_a_tmp * scale_a_tmp

    golden = torch.matmul(mat_a_tmp, mat_b_tmp)
    padding_m = abs(output_m - m)
    padding_n = abs(output_n - n)
    golden = functional.pad(golden, ((0, padding_n, 0, padding_m)), "constant")
    if config.has_bias:
        golden = golden + bias_cpu.to(golden.dtype).repeat_interleave(output_m, dim=0)

    golden = golden.to(out_torch_dtype)

    device = f"npu:{device_id}"
    a_npu = mat_a_cpu.to(device)
    b_npu = mat_b_cpu.to(device)

    if config.a_format == "NZ":
        a_npu = torch_npu.npu_format_cast(a_npu, 29)
    if config.b_format == "NZ":
        b_npu = torch_npu.npu_format_cast(b_npu, 29)

    scale_a_npu = scale_a_cpu.to(device)
    scale_b_npu = scale_b_cpu.to(device)
    bias_npu = bias_cpu.to(device) if bias_cpu is not None else None

    return A8W4Inputs(a_npu, b_npu, scale_a_npu, scale_b_npu, bias_npu, golden)


def run_scaled_mm_a8w4_test(case: dict):
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    torch.npu.set_device(device_id)

    config = A8W4Config.from_test_case(case)
    inputs = prepare_inputs(config, device_id)

    output_m, output_n = config.output_shape
    out_torch_dtype = A8W4Config.pto_to_torch(config.out_dtype)
    out_npu = torch.zeros([output_m, output_n], dtype=out_torch_dtype, device=f"npu:{device_id}")
    # 无 bias 用例的 bias 形参用全 0 占位，kernel 内按 has_bias 决定是否参与计算
    bias_npu = inputs.bias_npu
    if bias_npu is None:
        bias_npu = torch.zeros([1, output_n], dtype=torch.float32, device=f"npu:{device_id}")

    kernel = (
        scaled_mm_a8w4_hf4_kernel if config.in_b_dtype == pypto.DataType.DT_HF4 else scaled_mm_a8w4_kernel
    )
    kernel(inputs.a_npu, inputs.b_npu, out_npu, inputs.scale_a_npu, inputs.scale_b_npu, bias_npu, config)

    atol, rtol = A8W4Config.get_tolerance(case["out_dtype"])
    assert torch.allclose(out_npu.cpu(), inputs.golden, atol=atol, rtol=rtol), (
        f"Test case {case['id']} ({case['name']}) failed"
    )


@pytest.mark.parametrize("case", [pytest.param(case, marks=pytest.mark.soc(*case["products"])) for case in A8W4_TESTS])
def test_scaled_mm_a8w4(case: dict):
    run_scaled_mm_a8w4_test(case)


def run_scaled_mm_a8w4_demo(run_mode):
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
    def scaled_mm_a8w4_demo_kernel(
        a_tensor: pypto.Tensor([], pypto.DT_FP8E4M3),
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

                scale_a_view = scale_a_tensor[m_offset:m_offset + vm_view_size, :, :]
                scale_b_view = scale_b_tensor[:, n_offset:n_offset + vn_view_size, :]

                out_view = pypto.scaled_mm(
                    a_view,
                    b_view,
                    pypto.DT_FP16,
                    scale_a_view,
                    scale_b_view,
                    a_trans=False,
                    b_trans=True,
                    scale_a_trans=False,
                    scale_b_trans=False,
                    c_matrix_nz=False,
                )
                out_tensor[m_offset:m_offset + vm_view_size, n_offset:n_offset + vn_view_size] = out_view

    scale_k = k_size // K_BLOCK_SIZE_64
    device = "npu:0" if run_mode == "npu" else "cpu"
    a = torch.randn([m_size, k_size], dtype=torch.float32).uniform_(-3, 3).to(torch.float8_e4m3fn).to(device)
    b = torch.randint(0, 255, [n_size, k_size // SHAPE_DIM_2], dtype=torch.int32).to(torch.uint8).to(device)
    scale_a = torch.randn([m_size, scale_k, SHAPE_DIM_2], dtype=torch.float32).uniform_(0, 1)
    scale_a = scale_a.to(torch.float8_e8m0fnu).to(device)
    scale_b = torch.randn([scale_k, n_size, SHAPE_DIM_2], dtype=torch.float32).uniform_(0, 1)
    scale_b = scale_b.to(torch.float8_e8m0fnu).to(device)
    out = torch.zeros([m_size, n_size], dtype=torch.float16).to(device)

    scaled_mm_a8w4_demo_kernel(a, b, out, scale_a, scale_b)


if __name__ == "__main__":
    run_scaled_mm_a8w4_demo("npu")
