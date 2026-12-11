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
pypto.scaled_mm HIF4 输入 ST 测试用例配置（仅 9201）

HIF4 = DT_HF4 x DT_HF4：
    * mat_a / mat_b 为 DT_HF4（torch uint8 打包），A 仅 ND，B 支持 ND/NZ，转置固定
      a_trans=False / b_trans=True；
    * scale_a / scale_b 为 DT_HF4_SCALE（每 64 元素一组 4 字节 b32 词），内轴 1，转置与矩阵一致；
    * M/N 需 16 对齐，4bit ND 内轴需为偶数；out_dtype 仅 DT_FP16 / DT_BF16 / DT_FP32；
    * 不支持 fixpipe（量化与 relu），支持 FP32 bias 与多核切 K（FP32 输出、仅 2D）。

ST 只保留 3 条 2D 正向用例，均带非对齐（尾块）维度，且各自使用不同的 view/tile 组合。
"""

from dataclasses import dataclass
from typing import Tuple

import torch

import pypto


@dataclass
class Hif4Config:
    ori_shape: Tuple[int, int, int]
    output_shape: Tuple[int, ...]
    m_tile_shape: Tuple[int, int]
    k_tile_shape: Tuple[int, int]
    n_tile_shape: Tuple[int, int]
    view_shape: Tuple[int, int]
    out_dtype: str
    b_format: str
    c_format: str
    has_bias: bool
    enable_ksplit: bool
    batch_shape: Tuple[int, ...]
    a_trans: bool
    b_trans: bool
    scale_a_trans: bool
    scale_b_trans: bool
    seed: int

    DTYPE_CONFIG = {
        "DT_FP16": {"pto": pypto.DataType.DT_FP16, "torch": torch.float16},
        "DT_BF16": {"pto": pypto.DataType.DT_BF16, "torch": torch.bfloat16},
        "DT_FP32": {"pto": pypto.DataType.DT_FP32, "torch": torch.float32},
    }

    TOLERANCE_CONFIG = {
        "DT_FP16": {"atol": 2e-3, "rtol": 2e-3},
        "DT_BF16": {"atol": 8e-3, "rtol": 8e-3},
        "DT_FP32": {"atol": 1e-5, "rtol": 1e-5},
    }

    @classmethod
    def from_test_case(cls, case: dict) -> "Hif4Config":
        return cls(
            ori_shape=tuple(case["ori_shape"]),
            output_shape=tuple(case["output_shape"]),
            m_tile_shape=tuple(case["m_tile_shape"]),
            k_tile_shape=tuple(case["k_tile_shape"]),
            n_tile_shape=tuple(case["n_tile_shape"]),
            view_shape=tuple(case["view_shape"]),
            out_dtype=case["out_dtype"],
            b_format=case["b_format"],
            c_format=case["c_format"],
            has_bias=case["has_bias"],
            enable_ksplit=case["enable_ksplit"],
            batch_shape=tuple(case["batch_shape"]),
            a_trans=case["a_trans"],
            b_trans=case["b_trans"],
            scale_a_trans=case["scale_a_trans"],
            scale_b_trans=case["scale_b_trans"],
            seed=case["seed"],
        )

    @classmethod
    def get_tolerance(cls, dtype_str: str) -> Tuple[float, float]:
        info = cls.TOLERANCE_CONFIG[dtype_str]
        return info["atol"], info["rtol"]

    @classmethod
    def pto_to_torch(cls, dtype_name):
        return cls.DTYPE_CONFIG[dtype_name]["torch"]

    @property
    def out_pto_dtype(self):
        return self.DTYPE_CONFIG[self.out_dtype]["pto"]


HIF4_TESTS = [
    {
        "id": "HIF4_FP16_MN_TAIL",
        "name": "scaled_mm_hif4_fp16_mn_tail",
        "desc": "2D HIF4：M=N=80，view=48；ND 输入、FP16 输出、无 bias",
        "ori_shape": [80, 128, 80],
        "output_shape": [80, 80],
        "m_tile_shape": [48, 48],
        "k_tile_shape": [64, 64],
        "n_tile_shape": [96, 96],
        "view_shape": [48, 64],
        "out_dtype": "DT_FP16",
        "b_format": "ND",
        "c_format": "ND",
        "has_bias": False,
        "enable_ksplit": False,
        "batch_shape": [],
        "a_trans": False,
        "b_trans": True,
        "scale_a_trans": False,
        "scale_b_trans": True,
        "seed": 21,
        "products": ["960"],
    },
    {
        "id": "HIF4_FP32_K_TAIL_BIAS",
        "name": "scaled_mm_hif4_fp32_k_tail_bias",
        "desc": "2D HIF4：K=130 非 64 对齐（Ks 向上取整），ND 输入、FP32 输出 + FP32 bias",
        "ori_shape": [64, 130, 64],
        "output_shape": [64, 64],
        "m_tile_shape": [32, 32],
        "k_tile_shape": [64, 64],
        "n_tile_shape": [32, 32],
        "view_shape": [32, 32],
        "out_dtype": "DT_FP32",
        "b_format": "ND",
        "c_format": "ND",
        "has_bias": True,
        "enable_ksplit": False,
        "batch_shape": [],
        "a_trans": False,
        "b_trans": True,
        "scale_a_trans": False,
        "scale_b_trans": True,
        "seed": 22,
        "products": ["960"],
    },
    {
        "id": "HIF4_BF16_N_TAIL",
        "name": "scaled_mm_hif4_bf16_n_tail",
        "desc": "2D HIF4：N=80、view=48 分块后 N 带尾块，mat_b 为 ND 输入，BF16 输出、无 bias",
        "ori_shape": [96, 192, 80],
        "output_shape": [96, 80],
        "m_tile_shape": [32, 32],
        "k_tile_shape": [64, 128],
        "n_tile_shape": [32, 32],
        "view_shape": [48, 48],
        "out_dtype": "DT_BF16",
        "b_format": "ND",
        "c_format": "ND",
        "has_bias": False,
        "enable_ksplit": False,
        "batch_shape": [],
        "a_trans": False,
        "b_trans": True,
        "scale_a_trans": False,
        "scale_b_trans": True,
        "seed": 23,
        "products": ["960"],
    },
]
