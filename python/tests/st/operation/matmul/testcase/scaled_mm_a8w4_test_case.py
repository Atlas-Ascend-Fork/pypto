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
pypto.scaled_mm A8W4输入 ST测试用例配置
mat_a 为 DT_FP8E4M3、mat_b 为 DT_FP4_E2M1（非对称 MX 组合）
用于System Test自动化测试框架
"""

from dataclasses import dataclass
from typing import Tuple

import torch

import pypto


@dataclass
class A8W4Config:
    ori_shape: Tuple[int, int, int]
    output_shape: Tuple[int, int]
    m_tile_shape: Tuple[int, int]
    k_tile_shape: Tuple[int, int]
    n_tile_shape: Tuple[int, int]
    view_shape: Tuple[int, int]
    in_dtype: pypto.DataType
    in_b_dtype: pypto.DataType
    out_dtype: pypto.DataType
    scale_a_trans: bool = False
    scale_b_trans: bool = False
    a_trans: bool = False
    b_trans: bool = False
    a_format: str = "ND"
    b_format: str = "ND"
    c_format: str = "ND"
    has_bias: bool = False
    enable_ksplit: bool = False
    # scale_b 内轴：FP4 的 e8m0 每组 2 字节，HF4 权重每组 1 个 b32 词（scale_a 始终为 e8m0）
    scale_inner: int = 2

    DTYPE_CONFIG = {
        "DT_FP8E4M3": {"pto": pypto.DataType.DT_FP8E4M3, "torch": torch.float8_e4m3fn},
        "DT_FP4_E2M1": {"pto": pypto.DataType.DT_FP4_E2M1, "torch": torch.uint8},
        "DT_FP16": {"pto": pypto.DataType.DT_FP16, "torch": torch.float16},
        "DT_FP32": {"pto": pypto.DataType.DT_FP32, "torch": torch.float32},
        "DT_BF16": {"pto": pypto.DataType.DT_BF16, "torch": torch.bfloat16},
        "DT_HF4": {"pto": pypto.DataType.DT_HF4, "torch": torch.uint8},
        "DT_HF4_SCALE": {"pto": pypto.DataType.DT_HF4_SCALE, "torch": torch.uint32},
    }

    TOLERANCE_CONFIG = {
        "DT_FP16": {"atol": 1e-3, "rtol": 1e-3},
        "DT_FP32": {"atol": 1e-3, "rtol": 1e-3},
        "DT_BF16": {"atol": 1e-2, "rtol": 1e-2},
    }

    @classmethod
    def from_test_case(cls, case: dict) -> "A8W4Config":
        scale_inner = 1 if case["in_b_dtype"] == "DT_HF4" else 2
        return cls(
            ori_shape=tuple(case["ori_shape"]),
            output_shape=tuple(case["output_shape"]),
            m_tile_shape=tuple(case["m_tile_shape"]),
            k_tile_shape=tuple(case["k_tile_shape"]),
            n_tile_shape=tuple(case["n_tile_shape"]),
            view_shape=tuple(case["view_shape"]),
            in_dtype=cls.DTYPE_CONFIG[case["in_dtype"]]["pto"],
            in_b_dtype=cls.DTYPE_CONFIG[case["in_b_dtype"]]["pto"],
            out_dtype=cls.DTYPE_CONFIG[case["out_dtype"]]["pto"],
            scale_a_trans=case.get("scale_a_trans", False),
            scale_b_trans=case.get("scale_b_trans", False),
            a_trans=case.get("a_trans", False),
            b_trans=case.get("b_trans", False),
            a_format=case.get("a_format", "ND"),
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
    def get_torch_dtype(cls, dtype_str: str) -> torch.dtype:
        return cls.DTYPE_CONFIG[dtype_str]["torch"]

    @classmethod
    def pto_to_torch(cls, pto_dtype: pypto.DataType) -> torch.dtype:
        for info in cls.DTYPE_CONFIG.values():
            if info["pto"] == pto_dtype:
                return info["torch"]
        raise ValueError(f"Unsupported pypto.DataType: {pto_dtype}")


A8W4_TESTS = [
    {
        "id": "A8W4_B_NZ",
        "name": "scaled_mm_a8w4_b_nz_no_bias",
        "desc": "2D A8W4 NZ输入场景：A 为 ND、B 为 NZ 格式，B 转置，K 全对齐，无 bias",
        "ori_shape": [128, 256, 256],
        "output_shape": [128, 256],
        "m_tile_shape": [64, 64],
        "k_tile_shape": [128, 128],
        "n_tile_shape": [64, 64],
        "view_shape": [64, 64],
        "in_dtype": "DT_FP8E4M3",
        "in_b_dtype": "DT_FP4_E2M1",
        "out_dtype": "DT_FP16",
        "scale_a_trans": False,
        "scale_b_trans": True,
        "a_trans": False,
        "b_trans": True,
        "a_format": "ND",
        "b_format": "NZ",
        "c_format": "ND",
        "has_bias": False,
        "enable_ksplit": False,
        "products": ["960"],
    },
    {
        "id": "A8W4_HF4_BIAS_KTAIL",
        "name": "scaled_mm_a8w4_hf4_bias_ktail",
        "desc": "2D A8W4-HF4 权重场景：mat_b 为 DT_HF4（ND、转置），scale_a=e8m0、scale_b=DT_HF4_SCALE，"
                "FP32 输出带 bias，K 非 64 对齐（Ks 向上取整）",
        "ori_shape": [128, 130, 128],
        "output_shape": [128, 128],
        "m_tile_shape": [64, 64],
        "k_tile_shape": [64, 128],
        "n_tile_shape": [64, 64],
        "view_shape": [64, 64],
        "in_dtype": "DT_FP8E4M3",
        "in_b_dtype": "DT_HF4",
        "out_dtype": "DT_FP32",
        "scale_a_trans": False,
        "scale_b_trans": True,
        "a_trans": False,
        "b_trans": True,
        "a_format": "ND",
        "b_format": "ND",
        "c_format": "ND",
        "has_bias": True,
        "enable_ksplit": False,
        "products": ["960"],
    },
    {
        "id": "A8W4_B_ND",
        "name": "scaled_mm_a8w4_b_nd_no_bias",
        "desc": "2D A8W4 ND输入场景：A、B 均为 ND 格式，B 转置，M/N 尾部非对齐（尾部 tile），无 bias",
        "ori_shape": [96, 256, 160],
        "output_shape": [96, 160],
        "m_tile_shape": [32, 32],
        "k_tile_shape": [64, 128],
        "n_tile_shape": [32, 32],
        "view_shape": [32, 32],
        "in_dtype": "DT_FP8E4M3",
        "in_b_dtype": "DT_FP4_E2M1",
        "out_dtype": "DT_FP16",
        "scale_a_trans": False,
        "scale_b_trans": True,
        "a_trans": False,
        "b_trans": True,
        "a_format": "ND",
        "b_format": "ND",
        "c_format": "ND",
        "has_bias": False,
        "enable_ksplit": False,
        "products": ["960"],
    },
    {
        "id": "A8W4_HF4_NZ",
        "name": "scaled_mm_a8w4_hf4_nz_bias",
        "desc": "2D A8W4-HF4 权重场景：mat_b 为 DT_HF4（NZ、转置），scale_a=e8m0、scale_b=DT_HF4_SCALE，"
                "FP32 输出带 bias，K 对齐 64",
        "ori_shape": [128, 128, 192],
        "output_shape": [128, 192],
        "m_tile_shape": [64, 64],
        "k_tile_shape": [128, 128],
        "n_tile_shape": [64, 64],
        "view_shape": [64, 64],
        "in_dtype": "DT_FP8E4M3",
        "in_b_dtype": "DT_HF4",
        "out_dtype": "DT_FP32",
        "scale_a_trans": False,
        "scale_b_trans": True,
        "a_trans": False,
        "b_trans": True,
        "a_format": "ND",
        "b_format": "NZ",
        "c_format": "ND",
        "has_bias": True,
        "enable_ksplit": False,
        "products": ["960"],
    },
]
