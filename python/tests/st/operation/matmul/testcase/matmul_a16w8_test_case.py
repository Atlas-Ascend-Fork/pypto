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
pypto.matmul A16W8/A16S8 ST测试用例配置
用于System Test自动化测试框架
"""

from dataclasses import dataclass

import torch

import pypto


@dataclass
class MatmulA16W8Config:
    shape: tuple[int, int, int]
    tile_shape: tuple[list, list, list]
    view_shape: tuple[int, int]
    out_dtype: pypto.DataType
    bias_dtype: pypto.DataType = None
    a_trans: bool = False
    b_trans: bool = False
    enable_split_k: bool = False

    DTYPE_CONFIG = {
        "DT_FP16": {"pto": pypto.DT_FP16, "torch": torch.float16, "atol": 1e-3, "rtol": 1e-3},
        "DT_BF16": {"pto": pypto.DT_BF16, "torch": torch.bfloat16, "atol": 1e-2, "rtol": 1e-2},
        "DT_FP32": {"pto": pypto.DT_FP32, "torch": torch.float32, "atol": 1e-3, "rtol": 1e-3},
        "DT_INT8": {"pto": pypto.DT_INT8, "torch": torch.int8, "atol": 1e-3, "rtol": 0},
        "DT_FP8E4M3": {"pto": pypto.DT_FP8E4M3, "torch": torch.float8_e4m3fn, "atol": 1e-3, "rtol": 0},
    }

    @classmethod
    def from_test_case(cls, case: dict) -> "MatmulA16W8Config":
        return cls(
            shape=(case["m"], case["k"], case["n"]),
            tile_shape=tuple(case["tileshape"]),
            view_shape=tuple(case["viewshape"]),
            out_dtype=cls.DTYPE_CONFIG[case["c_dtype"]]["pto"],
            bias_dtype=cls.DTYPE_CONFIG[case["bias_dtype"]]["pto"] if "bias_dtype" in case else None,
            a_trans=case["a_trans"],
            b_trans=case["b_trans"],
            enable_split_k=case.get("enable_split_k", False),
        )

    @classmethod
    def get_torch_dtype(cls, dtype_str: str) -> torch.dtype:
        return cls.DTYPE_CONFIG[dtype_str]["torch"]

    @classmethod
    def get_tolerance(cls, dtype_str: str) -> tuple[float, float]:
        info = cls.DTYPE_CONFIG[dtype_str]
        return info["atol"], info["rtol"]


A16W8_TESTS = [
    {
        "id": "A01",
        "name": "fp16_x_fp8e4m3_out_fp16",
        "desc": "FP16xFP8E4M3输出FP16",
        "m": 129,
        "k": 255,
        "n": 513,
        "a_dtype": "DT_FP16",
        "b_dtype": "DT_FP8E4M3",
        "c_dtype": "DT_FP16",
        "a_trans": False,
        "b_trans": False,
        "viewshape": [64, 256],
        "tileshape": [[64, 64], [64, 128], [128, 128]],
    },
    {
        "id": "A02",
        "name": "fp16_x_int8_bias_fp16_out_fp16",
        "desc": "FP16xINT8带FP16 Bias输出FP16",
        "m": 127,
        "k": 255,
        "n": 511,
        "a_dtype": "DT_FP16",
        "b_dtype": "DT_INT8",
        "c_dtype": "DT_FP16",
        "bias_dtype": "DT_FP16",
        "a_trans": False,
        "b_trans": False,
        "viewshape": [64, 256],
        "tileshape": [[64, 64], [64, 128], [128, 128]],
    },
    {
        "id": "A03",
        "name": "bf16_x_fp8e4m3_out_bf16",
        "desc": "BF16xFP8E4M3输出BF16",
        "m": 129,
        "k": 257,
        "n": 511,
        "a_dtype": "DT_BF16",
        "b_dtype": "DT_FP8E4M3",
        "c_dtype": "DT_BF16",
        "a_trans": False,
        "b_trans": False,
        "viewshape": [64, 256],
        "tileshape": [[64, 64], [64, 128], [128, 128]],
    },
    {
        "id": "A04",
        "name": "bf16_x_int8_split_k_out_fp32",
        "desc": "BF16xINT8切K输出FP32",
        "m": 127,
        "k": 255,
        "n": 513,
        "a_dtype": "DT_BF16",
        "b_dtype": "DT_INT8",
        "c_dtype": "DT_FP32",
        "a_trans": False,
        "b_trans": False,
        "viewshape": [64, 256],
        "tileshape": [[64, 64], [64, 128], [128, 128]],
        "enable_split_k": True,
    },
    {
        "id": "A05",
        "name": "fp16_x_fp8e4m3_bias_fp32_out_fp16_trans_a",
        "desc": "FP16xFP8E4M3带FP32 Bias输出FP16+A转置",
        "m": 129,
        "k": 255,
        "n": 511,
        "a_dtype": "DT_FP16",
        "b_dtype": "DT_FP8E4M3",
        "c_dtype": "DT_FP16",
        "bias_dtype": "DT_FP32",
        "a_trans": True,
        "b_trans": False,
        "viewshape": [128, 256],
        "tileshape": [[128, 128], [128, 128], [256, 256]],
    },
    {
        "id": "A06",
        "name": "fp16_x_int8_split_k_out_fp32_trans_b",
        "desc": "FP16xINT8切K输出FP32+B转置",
        "m": 127,
        "k": 257,
        "n": 513,
        "a_dtype": "DT_FP16",
        "b_dtype": "DT_INT8",
        "c_dtype": "DT_FP32",
        "a_trans": False,
        "b_trans": True,
        "viewshape": [64, 256],
        "tileshape": [[64, 64], [64, 128], [128, 128]],
        "enable_split_k": True,
    },
    {
        "id": "A07",
        "name": "bf16_x_int8_bias_bf16_out_bf16_trans_both",
        "desc": "BF16xINT8带BF16 Bias输出BF16+双转置",
        "m": 127,
        "k": 255,
        "n": 511,
        "a_dtype": "DT_BF16",
        "b_dtype": "DT_INT8",
        "c_dtype": "DT_BF16",
        "bias_dtype": "DT_BF16",
        "a_trans": True,
        "b_trans": True,
        "viewshape": [128, 128],
        "tileshape": [[128, 128], [128, 256], [256, 256]],
    },
]
