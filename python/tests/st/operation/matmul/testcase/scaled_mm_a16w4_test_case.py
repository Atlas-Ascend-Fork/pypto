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
pypto.scaled_mm A16W4 输入 ST 测试用例配置（仅 9201）

A16W4 = 16bit 激活 x 4bit 权重：
    * mat_a 为 DT_FP16 或 DT_BF16（仅 ND、不转置）；
    * mat_b 为 DT_FP4_E2M1 或 DT_HF4（ND/NZ、必须转置）；
    * A 侧没有 scale（scale_a 必须为 None）；
    * scale_b 按 mat_b 分档：FP4 -> DT_FP8E8M0 [N, Ks, 2]；HF4 -> DT_HF4_SCALE [N, Ks, 1]；
    * out_dtype 只由 mat_a 决定：FP16 -> {FP16, FP32}；BF16 -> {BF16, FP32}。

本文件仅供 A16W4 独立 ST 使用，不与 A8W4/HIF4 等其他场景的用例混用。
"""

from dataclasses import dataclass
from typing import Tuple

import torch

import pypto


@dataclass
class A16W4Config:
    ori_shape: Tuple[int, int, int]
    output_shape: Tuple[int, int]
    m_tile_shape: Tuple[int, int]
    k_tile_shape: Tuple[int, int]
    n_tile_shape: Tuple[int, int]
    view_shape: Tuple[int, int]
    in_a_dtype: pypto.DataType
    in_b_dtype: pypto.DataType
    out_dtype: pypto.DataType
    # A16W4 固定 a_trans=False / b_trans=True / scale_b_trans=True、mat_a 仅 ND，故不再单独配置
    b_format: str = "ND"
    c_format: str = "ND"
    has_bias: bool = False
    enable_ksplit: bool = False
    # scale_b 的内轴：FP4 的 e8m0 每组 2 字节，HF4 每组 1 个 b32 词
    scale_inner: int = 2

    DTYPE_CONFIG = {
        "DT_FP16": {"pto": pypto.DataType.DT_FP16, "torch": torch.float16},
        "DT_BF16": {"pto": pypto.DataType.DT_BF16, "torch": torch.bfloat16},
        "DT_FP32": {"pto": pypto.DataType.DT_FP32, "torch": torch.float32},
        # 4bit 权重：设备侧按 2 元素/字节打包，torch 侧用 uint8 承载
        "DT_FP4_E2M1": {"pto": pypto.DataType.DT_FP4_E2M1, "torch": torch.uint8},
        "DT_HF4": {"pto": pypto.DataType.DT_HF4, "torch": torch.uint8},
        # scale_b：FP4 用 e8m0；HF4 用 4 字节 b32 词（torch uint32）
        "DT_FP8E8M0": {"pto": pypto.DataType.DT_FP8E8M0, "torch": torch.float8_e8m0fnu},
        "DT_HF4_SCALE": {"pto": pypto.DataType.DT_HF4_SCALE, "torch": torch.uint32},
    }

    TOLERANCE_CONFIG = {
        "DT_FP16": {"atol": 1e-3, "rtol": 1e-3},
        "DT_FP32": {"atol": 1e-3, "rtol": 1e-3},
        "DT_BF16": {"atol": 1e-2, "rtol": 1e-2},
    }

    @classmethod
    def from_test_case(cls, case: dict) -> "A16W4Config":
        scale_inner = 2 if case["in_b_dtype"] == "DT_FP4_E2M1" else 1
        return cls(
            ori_shape=tuple(case["ori_shape"]),
            output_shape=tuple(case["output_shape"]),
            m_tile_shape=tuple(case["m_tile_shape"]),
            k_tile_shape=tuple(case["k_tile_shape"]),
            n_tile_shape=tuple(case["n_tile_shape"]),
            view_shape=tuple(case["view_shape"]),
            in_a_dtype=cls.DTYPE_CONFIG[case["in_a_dtype"]]["pto"],
            in_b_dtype=cls.DTYPE_CONFIG[case["in_b_dtype"]]["pto"],
            out_dtype=cls.DTYPE_CONFIG[case["out_dtype"]]["pto"],
            b_format=case.get("b_format", "ND"),
            c_format=case.get("c_format", "ND"),
            has_bias=case.get("has_bias", False),
            enable_ksplit=case.get("enable_ksplit", False),
            scale_inner=scale_inner,
        )

    @classmethod
    def get_tolerance(cls, dtype_str: str) -> Tuple[float, float]:
        info = cls.TOLERANCE_CONFIG[dtype_str]
        return info["atol"], info["rtol"]

    @classmethod
    def pto_to_torch(cls, pto_dtype: pypto.DataType) -> torch.dtype:
        for info in cls.DTYPE_CONFIG.values():
            if info["pto"] == pto_dtype:
                return info["torch"]
        raise ValueError(f"Unsupported pypto.DataType: {pto_dtype}")


A16W4_TESTS = [
    {
        "id": "A16W4_FP16_FP4_KTAIL",
        "name": "scaled_mm_a16w4_fp16_fp4_ktail",
        "desc": "2D A16W4-FP4 场景：A 为 FP16（ND）、B 为 FP4_E2M1（ND、转置），K 非 64 对齐（Ks 向上取整），"
                "scale_b 为 e8m0 [N, Ks, 2]，无 bias",
        "ori_shape": [128, 130, 128],
        "output_shape": [128, 128],
        "m_tile_shape": [64, 64],
        "k_tile_shape": [64, 128],
        "n_tile_shape": [64, 64],
        "view_shape": [64, 64],
        "in_a_dtype": "DT_FP16",
        "in_b_dtype": "DT_FP4_E2M1",
        "out_dtype": "DT_FP16",
        "b_format": "ND",
        "c_format": "ND",
        "has_bias": False,
        "enable_ksplit": False,
        "products": ["960"],
    },
    {
        "id": "A16W4_BF16_HIF4_NZ_BIAS",
        "name": "scaled_mm_a16w4_bf16_hif4_nz_bias",
        "desc": "2D A16W4-HIF4 场景：A 为 BF16（ND）、B 为 DT_HF4（NZ、转置），K 对齐 64，"
                "scale_b 为 DT_HF4_SCALE [N, Ks, 1]，带 FP32 bias",
        "ori_shape": [128, 128, 128],
        "output_shape": [128, 128],
        "m_tile_shape": [64, 64],
        "k_tile_shape": [128, 128],
        "n_tile_shape": [64, 64],
        "view_shape": [64, 64],
        "in_a_dtype": "DT_BF16",
        "in_b_dtype": "DT_HF4",
        "out_dtype": "DT_BF16",
        "b_format": "NZ",
        "c_format": "ND",
        "has_bias": True,
        "enable_ksplit": False,
        "products": ["960"],
    },
    {
        "id": "A16W4_FP16_FP4_NZ",
        "name": "scaled_mm_a16w4_fp16_fp4_nz",
        "desc": "2D A16W4-FP4 场景：A 为 FP16（ND）、B 为 FP4_E2M1（NZ、转置），K 对齐 64，"
                "scale_b 为 e8m0 [N, Ks, 2]，无 bias，M/N 尾部非对齐",
        "ori_shape": [96, 128, 160],
        "output_shape": [96, 160],
        "m_tile_shape": [48, 48],
        "k_tile_shape": [64, 128],
        "n_tile_shape": [32, 32],
        "view_shape": [48, 48],
        "in_a_dtype": "DT_FP16",
        "in_b_dtype": "DT_FP4_E2M1",
        "out_dtype": "DT_FP16",
        "b_format": "NZ",
        "c_format": "ND",
        "has_bias": False,
        "enable_ksplit": False,
        "products": ["960"],
    },
    {
        "id": "A16W4_BF16_HIF4_ND",
        "name": "scaled_mm_a16w4_bf16_hif4_nd_bias",
        "desc": "2D A16W4-HIF4 场景：A 为 BF16（ND）、B 为 DT_HF4（ND、转置），K 对齐 64，"
                "scale_b 为 DT_HF4_SCALE [N, Ks, 1]，带 FP32 bias，M 尾部非对齐",
        "ori_shape": [80, 192, 128],
        "output_shape": [80, 128],
        "m_tile_shape": [32, 32],
        "k_tile_shape": [128, 128],
        "n_tile_shape": [64, 64],
        "view_shape": [32, 64],
        "in_a_dtype": "DT_BF16",
        "in_b_dtype": "DT_HF4",
        "out_dtype": "DT_BF16",
        "b_format": "ND",
        "c_format": "ND",
        "has_bias": True,
        "enable_ksplit": False,
        "products": ["960"],
    },
]
