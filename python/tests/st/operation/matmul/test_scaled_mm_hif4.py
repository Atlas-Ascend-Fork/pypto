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
HIF4 ScaledMM ST test script (9201 only).

约束（与 scaled_mm HIF4 接口契约一致）：
- A/B 为 DT_HF4（torch uint8 打包 [M, K/2] / [N, K/2]），A 仅 ND，B 支持 ND/NZ，转置仅 [a_trans=False, b_trans=True]
- scale 为 DT_HF4_SCALE（4 字节 b32 词类型，torch uint32 word 张量 [M/N, Ks, 1]，Ks = ceil(K/64)，
  每 word 为 pto-isa hif4_scale b32 词：Ea | Eb<<8 | Ec<<16），固定 ND，转置与 A/B 一致；
  A 侧走 HIF4_SCALE_ND、B 侧走 HIF4_SCALE_DN（ND/DN 变换装载），M/N 需 16 对齐
- 支持 2D/3D/4D（Batch 维）：batch 用例的 A/B 为 [batch..., M/N, K/2]，scale 为
  [batch..., M/N, Ks, 1]，整张量直传 scaled_mm（无 view 循环）；golden 逐 batch 计算
- 支持 bias、enableSplitK（GM 累加限 FP32 输出，仅 2D）；不支持 fixpipe（量化与 relu），
  输出仅 DT_FP16/DT_BF16/DT_FP32
- SIM 不可用（pto-isa CPU 侧 HIF4 检查非 9201 编译期为 false），仅 9201 NPU 实测

golden 的 HIF4 量化/解码实现移植自独立验证器 verify_scaledmm_hif4_standalone.py（仅依赖 NumPy）。
"""

from dataclasses import dataclass
import os
from typing import Optional

import numpy as np
import pytest
from testcase.scaled_mm_4bit_utils import K_BLOCK_SIZE_32, K_BLOCK_SIZE_64, hif4_decode, hif4_quantize
from testcase.scaled_mm_hif4_test_case import HIF4_TESTS, Hif4Config
import torch
import torch_npu

import pypto


# -----------------------------------------------------------------------------------------------------------
# CPU golden
# -----------------------------------------------------------------------------------------------------------
def scaledmm_cpu_golden(a_bytes, b_bytes, a_scale, b_scale, k, bias=None):
    """Compute FP64 accumulation from independently decoded physical inputs."""
    a = hif4_decode(a_bytes, a_scale, k).astype(np.float64)
    b = hif4_decode(b_bytes, b_scale, k).astype(np.float64)
    result = a @ b.T
    if bias is not None:
        bias = np.asarray(bias, dtype=np.float32)
        if bias.shape != (1, b.shape[0]):
            raise ValueError("HiF4 bias must have shape [1, N]")
        result += bias.astype(np.float64)
    return result


# -----------------------------------------------------------------------------------------------------------
# Kernel（与 A8W4 一致：view 分块 + 转置/格式/bias/ksplit 全部由 config 驱动；HIF4 契约下转置固定）
# -----------------------------------------------------------------------------------------------------------
@pypto.frontend.jit(debug_options={"runtime_debug_mode": 0, "compile_debug_mode": 0})
def scaledmm_hif4_kernel(
    input_a_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC], dtype=pypto.DT_HF4),
    input_b_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC], dtype=pypto.DT_HF4),
    output_c_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC]),
    scale_a_tensor: pypto.Tensor([pypto.STATIC, pypto.STATIC, pypto.STATIC], dtype=pypto.DT_HF4_SCALE),
    scale_b_tensor: pypto.Tensor([pypto.STATIC, pypto.STATIC, pypto.STATIC], dtype=pypto.DT_HF4_SCALE),
    bias_tensor: pypto.Tensor([pypto.STATIC, pypto.DYNAMIC]),
    config: Hif4Config,
):
    m, n = output_c_tensor.shape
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
                input_a_view = pypto.view(
                    input_a_tensor, [k, vm], [0, m_offset], valid_shape=[k, min(vm, m - m_offset)]
                )
            else:
                input_a_view = pypto.view(
                    input_a_tensor, [vm, k], [m_offset, 0], valid_shape=[min(vm, m - m_offset), k]
                )
            if config.b_trans:
                input_b_view = pypto.view(
                    input_b_tensor, [vn, k], [n_offset, 0], valid_shape=[min(vn, n - n_offset), k]
                )
            else:
                input_b_view = pypto.view(
                    input_b_tensor, [k, vn], [0, n_offset], valid_shape=[k, min(vn, n - n_offset)]
                )

            pypto.set_vec_tile_shapes(config.m_tile_shape[0], config.n_tile_shape[0], K_BLOCK_SIZE_32)
            if config.scale_a_trans:
                scale_a_view = pypto.view(
                    scale_a_tensor, [scale_k, vm, 1], [0, m_offset, 0],
                    valid_shape=[scale_k, min(vm, m - m_offset), 1]
                )
            else:
                scale_a_view = pypto.view(
                    scale_a_tensor, [vm, scale_k, 1], [m_offset, 0, 0],
                    valid_shape=[min(vm, m - m_offset), scale_k, 1]
                )
            if config.scale_b_trans:
                scale_b_view = pypto.view(
                    scale_b_tensor, [vn, scale_k, 1], [n_offset, 0, 0],
                    valid_shape=[min(vn, n - n_offset), scale_k, 1]
                )
            else:
                scale_b_view = pypto.view(
                    scale_b_tensor, [scale_k, vn, 1], [0, n_offset, 0],
                    valid_shape=[scale_k, min(vn, n - n_offset), 1]
                )

            extend_params = None
            if config.has_bias:
                bias_view = pypto.view(
                    bias_tensor, [1, vn], [0, n_offset], valid_shape=[1, min(vn, n - n_offset)]
                )
                extend_params = {'bias_tensor': bias_view}

            tile_shape = (config.m_tile_shape, config.k_tile_shape, config.n_tile_shape)
            pypto.set_cube_tile_shapes(*tile_shape, config.enable_ksplit)
            output_view = pypto.scaled_mm(
                input_a_view,
                input_b_view,
                config.out_pto_dtype,
                scale_a_view,
                scale_b_view,
                a_trans=config.a_trans,
                b_trans=config.b_trans,
                scale_a_trans=config.scale_a_trans,
                scale_b_trans=config.scale_b_trans,
                c_matrix_nz=config.c_format == "NZ",
                extend_params=extend_params,
            )
            pypto.assemble(output_view, [m_offset, n_offset], output_c_tensor)


@pypto.frontend.jit(debug_options={"runtime_debug_mode": 0, "compile_debug_mode": 0})
def scaledmm_hif4_batch3d_kernel(
    input_a_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC, pypto.DYNAMIC], dtype=pypto.DT_HF4),
    input_b_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC, pypto.DYNAMIC], dtype=pypto.DT_HF4),
    output_c_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC, pypto.DYNAMIC]),
    scale_a_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC, pypto.DYNAMIC, pypto.STATIC], dtype=pypto.DT_HF4_SCALE),
    scale_b_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC, pypto.DYNAMIC, pypto.STATIC], dtype=pypto.DT_HF4_SCALE),
    bias_tensor: pypto.Tensor([pypto.STATIC, pypto.DYNAMIC]),
    config: Hif4Config,
):
    tile_shape = (config.m_tile_shape, config.k_tile_shape, config.n_tile_shape)
    pypto.set_cube_tile_shapes(*tile_shape, config.enable_ksplit)
    extend_params = {'bias_tensor': bias_tensor} if config.has_bias else None
    output_view = pypto.scaled_mm(
        input_a_tensor,
        input_b_tensor,
        config.out_pto_dtype,
        scale_a_tensor,
        scale_b_tensor,
        a_trans=config.a_trans,
        b_trans=config.b_trans,
        scale_a_trans=config.scale_a_trans,
        scale_b_trans=config.scale_b_trans,
        c_matrix_nz=config.c_format == "NZ",
        extend_params=extend_params,
    )
    pypto.assemble(output_view, [0, 0, 0], output_c_tensor)


@pypto.frontend.jit(debug_options={"runtime_debug_mode": 0, "compile_debug_mode": 0})
def scaledmm_hif4_batch4d_kernel(
    input_a_tensor: pypto.Tensor(
        [pypto.DYNAMIC, pypto.DYNAMIC, pypto.DYNAMIC, pypto.DYNAMIC], dtype=pypto.DT_HF4),
    input_b_tensor: pypto.Tensor(
        [pypto.DYNAMIC, pypto.DYNAMIC, pypto.DYNAMIC, pypto.DYNAMIC], dtype=pypto.DT_HF4),
    output_c_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC, pypto.DYNAMIC, pypto.DYNAMIC]),
    scale_a_tensor: pypto.Tensor(
        [pypto.DYNAMIC, pypto.DYNAMIC, pypto.DYNAMIC, pypto.DYNAMIC, pypto.STATIC], dtype=pypto.DT_HF4_SCALE),
    scale_b_tensor: pypto.Tensor(
        [pypto.DYNAMIC, pypto.DYNAMIC, pypto.DYNAMIC, pypto.DYNAMIC, pypto.STATIC], dtype=pypto.DT_HF4_SCALE),
    bias_tensor: pypto.Tensor([pypto.STATIC, pypto.DYNAMIC]),
    config: Hif4Config,
):
    tile_shape = (config.m_tile_shape, config.k_tile_shape, config.n_tile_shape)
    pypto.set_cube_tile_shapes(*tile_shape, config.enable_ksplit)
    extend_params = {'bias_tensor': bias_tensor} if config.has_bias else None
    output_view = pypto.scaled_mm(
        input_a_tensor,
        input_b_tensor,
        config.out_pto_dtype,
        scale_a_tensor,
        scale_b_tensor,
        a_trans=config.a_trans,
        b_trans=config.b_trans,
        scale_a_trans=config.scale_a_trans,
        scale_b_trans=config.scale_b_trans,
        c_matrix_nz=config.c_format == "NZ",
        extend_params=extend_params,
    )
    pypto.assemble(output_view, [0, 0, 0, 0], output_c_tensor)


# -----------------------------------------------------------------------------------------------------------
# 输入准备与 golden
# -----------------------------------------------------------------------------------------------------------
@dataclass
class Hif4Inputs:
    mat_a: torch.Tensor
    mat_b: torch.Tensor
    scale_a: torch.Tensor
    scale_b: torch.Tensor
    bias: Optional[torch.Tensor]
    golden: np.ndarray


def prepare_hif4_inputs(config: Hif4Config, device_id: int) -> Hif4Inputs:
    m, k, n = config.ori_shape
    batch_shape = tuple(config.batch_shape)
    if k % 2:
        raise ValueError(f"packed HiF4 K must be even, got {k}")
    rng = np.random.default_rng(config.seed)
    b_total = 1
    for batch_dim in batch_shape:
        b_total *= batch_dim
    # HIF4 量化按行局部：batch 维展平进行数与逐 batch 量化等价
    a = rng.uniform(-1, 1, (b_total * m, k)).astype(np.float32)
    b = rng.uniform(-1, 1, (b_total * n, k)).astype(np.float32)
    a_bytes, a_scale = hif4_quantize(a)
    b_bytes, b_scale = hif4_quantize(b)
    bias = rng.uniform(-0.1, 0.1, (1, n)).astype(np.float32) if config.has_bias else None

    if batch_shape:
        # golden 逐 batch 计算（每个 batch 的 B 矩阵不同，不能展平）
        a_bytes = a_bytes.reshape(batch_shape + (m, k // 2))
        b_bytes = b_bytes.reshape(batch_shape + (n, k // 2))
        a_scale = a_scale.reshape(batch_shape + (m, -1, 1))
        b_scale = b_scale.reshape(batch_shape + (n, -1, 1))
        golden = np.zeros(batch_shape + (m, n), dtype=np.float64)
        for batch_idx in np.ndindex(batch_shape):
            golden[batch_idx] = scaledmm_cpu_golden(
                a_bytes[batch_idx], b_bytes[batch_idx], a_scale[batch_idx], b_scale[batch_idx], k, bias
            )
    else:
        golden = scaledmm_cpu_golden(a_bytes, b_bytes, a_scale, b_scale, k, bias)
    out_torch_dtype = Hif4Config.pto_to_torch(config.out_dtype)
    golden = golden.astype(np.float32).astype(
        {torch.float16: np.float16, torch.bfloat16: np.float32, torch.float32: np.float32}[out_torch_dtype]
    )
    if out_torch_dtype == torch.bfloat16:
        golden = torch.from_numpy(golden).to(torch.bfloat16).float().numpy()

    device = f"npu:{device_id}"
    mat_a = torch.from_numpy(a_bytes).to(device)
    mat_b = torch.from_numpy(b_bytes).to(device)
    if config.b_format == "NZ":
        mat_b = torch_npu.npu_format_cast(mat_b, 29)
    # scale 为 DT_HF4_SCALE [M/N, Ks, 1]：量化输出的 uint32 word 张量直接作为输入
    # （每 word 为 pto-isa hif4_scale b32 词：Ea | Eb<<8 | Ec<<16）
    scale_a = torch.from_numpy(a_scale).to(device)
    scale_b = torch.from_numpy(b_scale).to(device)
    bias_npu = torch.from_numpy(bias).to(device) if bias is not None else None
    return Hif4Inputs(mat_a, mat_b, scale_a, scale_b, bias_npu, golden)


def run_hif4_test(case: dict):
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    torch.npu.set_device(device_id)

    config = Hif4Config.from_test_case(case)
    inputs = prepare_hif4_inputs(config, device_id)
    m, _, n = config.ori_shape
    out_torch_dtype = Hif4Config.pto_to_torch(config.out_dtype)

    # 无 bias 用例的 bias 形参用全 0 占位，kernel 内按 config.has_bias 决定是否参与计算
    bias_npu = inputs.bias
    if bias_npu is None:
        bias_npu = torch.zeros([1, n], dtype=torch.float32, device=f"npu:{device_id}")

    if config.batch_shape:
        out_shape = list(config.batch_shape) + [m, n]
        out = torch.zeros(out_shape, dtype=out_torch_dtype, device=f"npu:{device_id}")
        if len(config.batch_shape) == 2:
            scaledmm_hif4_batch4d_kernel(
                inputs.mat_a, inputs.mat_b, out, inputs.scale_a, inputs.scale_b, bias_npu, config
            )
        else:
            scaledmm_hif4_batch3d_kernel(
                inputs.mat_a, inputs.mat_b, out, inputs.scale_a, inputs.scale_b, bias_npu, config
            )
    else:
        out = torch.zeros([m, n], dtype=out_torch_dtype, device=f"npu:{device_id}")
        scaledmm_hif4_kernel(
            inputs.mat_a, inputs.mat_b, out, inputs.scale_a, inputs.scale_b, bias_npu, config
        )

    # numpy 不支持 bfloat16：先转 float32 再取 numpy（golden 侧同样经 torch bf16 舍入后回 float32）
    actual = out.cpu().to(torch.float32).numpy() if out.dtype == torch.bfloat16 else out.cpu().numpy()
    actual_f = actual.astype(np.float32)
    golden_f = inputs.golden.astype(np.float32)
    atol, rtol = Hif4Config.get_tolerance(config.out_dtype)
    np.testing.assert_allclose(actual_f, golden_f, rtol=rtol, atol=atol)


@pytest.mark.parametrize("case", [pytest.param(case, marks=pytest.mark.soc(*case["products"])) for case in HIF4_TESTS])
def test_hif4(case: dict):
    run_hif4_test(case)


def run_hif4_demo(run_mode):
    m_size, k_size, n_size = 256, 128, 64
    vm_view_size, vn_view_size = 128, 32

    if run_mode != "npu":
        raise ValueError(f"SIM mode is not available for HIF4 (pto-isa CPU side HIF4 checks are "
                         f"compile-time false on non-9201), got run_mode={run_mode}")
    mode = pypto.RunMode.NPU

    @pypto.frontend.jit(
        debug_options={"runtime_debug_mode": 0, "compile_debug_mode": 0}, runtime_options={"run_mode": mode}
    )
    def scaledmm_hif4_demo_kernel(
        input_a_tensor: pypto.Tensor([], pypto.DT_HF4),
        input_b_tensor: pypto.Tensor([], pypto.DT_HF4),
        out_tensor: pypto.Tensor([], pypto.DT_FP16),
        scale_a_tensor: pypto.Tensor([], pypto.DT_HF4_SCALE),
        scale_b_tensor: pypto.Tensor([], pypto.DT_HF4_SCALE),
    ):
        pypto.set_cube_tile_shapes([64, 64], [64, 64], [64, 64])
        pypto.set_vec_tile_shapes(64, 64)

        m_loop = (m_size + vm_view_size - 1) // vm_view_size
        n_loop = (n_size + vn_view_size - 1) // vn_view_size

        for m_idx in pypto.loop(0, m_loop, 1, name="LOOP_LO_mIdx", idx_name="m_idx"):
            for n_idx in pypto.loop(0, n_loop, 1, name="LOOP_L1_nIdx", idx_name="n_idx"):
                m_offset = m_idx * vm_view_size
                n_offset = n_idx * vn_view_size

                a_view = input_a_tensor[m_offset:m_offset + vm_view_size, :]
                b_view = input_b_tensor[n_offset:n_offset + vn_view_size, :]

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

    device = "npu:0"
    a_packed, a_words = hif4_quantize(np.random.uniform(-3, 3, (m_size, k_size)).astype(np.float32))
    b_packed, b_words = hif4_quantize(np.random.uniform(-3, 3, (n_size, k_size)).astype(np.float32))
    a = torch.from_numpy(a_packed).to(device)
    b = torch.from_numpy(b_packed).to(device)
    scale_a = torch.from_numpy(a_words).to(device)
    scale_b = torch.from_numpy(b_words).to(device)
    out = torch.zeros([m_size, n_size], dtype=torch.float16).to(device)

    scaledmm_hif4_demo_kernel(a, b, out, scale_a, scale_b)


if __name__ == "__main__":
    run_hif4_demo("npu")
