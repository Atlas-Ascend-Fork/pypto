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
Matmul A16W8/A16S8 test script.
"""

import os

from testcase.matmul_a16w8_test_case import MatmulA16W8Config
import torch

import pypto


@pypto.frontend.jit(debug_options={"runtime_debug_mode": 0, "compile_debug_mode": 0})
def matmul_a16w8_kernel(
    a_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC]),
    b_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC]),
    out_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC]),
    config: MatmulA16W8Config,
):
    m, k, n = config.shape
    m_view, n_view = config.view_shape
    pypto.set_cube_tile_shapes(*config.tile_shape, config.enable_split_k)

    m_loop = (m + m_view - 1) // m_view
    n_loop = (n + n_view - 1) // n_view

    for m_idx in pypto.loop(0, m_loop, 1, name="A16W8_LOOP_L0_mIdx", idx_name="a16w8_m_idx"):
        for n_idx in pypto.loop(0, n_loop, 1, name="A16W8_LOOP_L0_nIdx", idx_name="a16w8_n_idx"):
            if config.a_trans:
                a_view = a_tensor[0:k, m_idx * m_view:m_idx * m_view + m_view]
            else:
                a_view = a_tensor[m_idx * m_view:m_idx * m_view + m_view, 0:k]

            if config.b_trans:
                b_view = b_tensor[n_idx * n_view:n_idx * n_view + n_view, 0:k]
            else:
                b_view = b_tensor[0:k, n_idx * n_view:n_idx * n_view + n_view]

            out_view = pypto.matmul(
                a_view,
                b_view,
                out_dtype=config.out_dtype,
                a_trans=config.a_trans,
                b_trans=config.b_trans,
            )

            out_tensor[
                m_idx * m_view:m_idx * m_view + m_view,
                n_idx * n_view:n_idx * n_view + n_view,
            ] = out_view


@pypto.frontend.jit(debug_options={"runtime_debug_mode": 0, "compile_debug_mode": 0})
def matmul_a16w8_bias_kernel(
    a_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC]),
    b_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC]),
    bias_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC]),
    out_tensor: pypto.Tensor([pypto.DYNAMIC, pypto.DYNAMIC]),
    config: MatmulA16W8Config,
):
    m, k, n = config.shape
    m_view, n_view = config.view_shape
    pypto.set_cube_tile_shapes(*config.tile_shape, config.enable_split_k)

    m_loop = (m + m_view - 1) // m_view
    n_loop = (n + n_view - 1) // n_view

    for m_idx in pypto.loop(0, m_loop, 1, name="A16W8_BIAS_LOOP_L0_mIdx", idx_name="a16w8_bias_m_idx"):
        for n_idx in pypto.loop(0, n_loop, 1, name="A16W8_BIAS_LOOP_L0_nIdx", idx_name="a16w8_bias_n_idx"):
            if config.a_trans:
                a_view = a_tensor[0:k, m_idx * m_view:m_idx * m_view + m_view]
            else:
                a_view = a_tensor[m_idx * m_view:m_idx * m_view + m_view, 0:k]

            if config.b_trans:
                b_view = b_tensor[n_idx * n_view:n_idx * n_view + n_view, 0:k]
            else:
                b_view = b_tensor[0:k, n_idx * n_view:n_idx * n_view + n_view]

            bias_view = bias_tensor[0:1, n_idx * n_view:n_idx * n_view + n_view]
            out_view = pypto.matmul(
                a_view,
                b_view,
                out_dtype=config.out_dtype,
                a_trans=config.a_trans,
                b_trans=config.b_trans,
                extend_params={"bias_tensor": bias_view},
            )

            out_tensor[
                m_idx * m_view:m_idx * m_view + m_view,
                n_idx * n_view:n_idx * n_view + n_view,
            ] = out_view


def run_matmul_a16w8_test(case: dict):
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    torch.npu.set_device(device_id)

    config = MatmulA16W8Config.from_test_case(case)

    m, k, n = config.shape
    a_shape = [k, m] if config.a_trans else [m, k]
    b_shape = [n, k] if config.b_trans else [k, n]
    c_shape = [m, n]
    bias_shape = [1, n]

    a_dtype = MatmulA16W8Config.get_torch_dtype(case["a_dtype"])
    b_dtype = MatmulA16W8Config.get_torch_dtype(case["b_dtype"])
    c_dtype = MatmulA16W8Config.get_torch_dtype(case["c_dtype"])

    # Step 1: 按指定 dtype 随机生成输入
    a_tensor_cpu = torch.rand(a_shape, dtype=a_dtype)
    if b_dtype == torch.int8:
        b_tensor_cpu = torch.randint(-5, 6, b_shape, dtype=b_dtype)
    else:
        b_tensor_cpu = torch.rand(b_shape, dtype=torch.float32).uniform_(-3, 3).to(b_dtype)

    # Step 2: 计算 golden（统一 fp32 累积）
    a_cpu = a_tensor_cpu.T if config.a_trans else a_tensor_cpu
    b_cpu = b_tensor_cpu.T if config.b_trans else b_tensor_cpu
    golden = torch.matmul(a_cpu.to(torch.float32), b_cpu.to(torch.float32))

    if config.bias_dtype is not None:
        bias_dtype = MatmulA16W8Config.get_torch_dtype(case["bias_dtype"])
        bias_tensor_cpu = torch.rand(bias_shape, dtype=bias_dtype)
        golden = golden + bias_tensor_cpu.to(torch.float32)
    golden = golden.to(c_dtype)

    # Step 3: 将 CPU tensor 转为 NPU tensor
    a_tensor_npu = a_tensor_cpu.to(f"npu:{device_id}")
    b_tensor_npu = b_tensor_cpu.to(f"npu:{device_id}")
    c_tensor = torch.zeros(c_shape, dtype=c_dtype, device=f"npu:{device_id}")

    # Step 4: 调用 PTO kernel
    if config.bias_dtype is not None:
        bias_tensor_npu = bias_tensor_cpu.to(f"npu:{device_id}")
        matmul_a16w8_bias_kernel(a_tensor_npu, b_tensor_npu, bias_tensor_npu, c_tensor, config)
    else:
        matmul_a16w8_kernel(a_tensor_npu, b_tensor_npu, c_tensor, config)

    # Step 5: 比对
    atol, rtol = MatmulA16W8Config.get_tolerance(case["c_dtype"])
    assert torch.allclose(c_tensor.cpu(), golden, atol=atol, rtol=rtol), (
        f"Test case {case['id']} ({case['name']}) failed"
    )


def run_matmul_a16w8_demo():
    m_size, k_size, n_size = 256, 256, 256
    m_view_size, n_view_size = 128, 128

    @pypto.frontend.jit(debug_options={"runtime_debug_mode": 1, "compile_debug_mode": 1})
    def matmul_a16w8_demo_kernel(
        a: pypto.Tensor([], pypto.DT_FP16),
        b: pypto.Tensor([], pypto.DT_INT8),
        out: pypto.Tensor([], pypto.DT_FP16),
    ):
        pypto.set_cube_tile_shapes([128, 128], [128, 128], [128, 128])

        m_loop = (m_size + m_view_size - 1) // m_view_size
        n_loop = (n_size + n_view_size - 1) // n_view_size

        for m_idx in pypto.loop(0, m_loop, 1, name="A16W8_DEMO_LOOP_L0_mIdx", idx_name="a16w8_demo_m_idx"):
            for n_idx in pypto.loop(0, n_loop, 1, name="A16W8_DEMO_LOOP_L0_nIdx", idx_name="a16w8_demo_n_idx"):
                a_view = a[m_idx * m_view_size:m_idx * m_view_size + m_view_size, 0:k_size]
                b_view = b[0:k_size, n_idx * n_view_size:n_idx * n_view_size + n_view_size]
                out_view = pypto.matmul(a_view, b_view, pypto.DT_FP16)
                out[
                    m_idx * m_view_size:m_idx * m_view_size + m_view_size,
                    n_idx * n_view_size:n_idx * n_view_size + n_view_size,
                ] = out_view

    a = torch.randn([m_size, k_size], dtype=torch.float16, device="npu:0")
    b = torch.randint(-5, 6, [k_size, n_size], dtype=torch.int8, device="npu:0")
    out = torch.empty(m_size, n_size, dtype=torch.float16, device="npu:0")
    matmul_a16w8_demo_kernel(a, b, out)


if __name__ == "__main__":
    run_matmul_a16w8_demo()
