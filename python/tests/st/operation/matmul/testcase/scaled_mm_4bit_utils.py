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
scaled_mm ST 共用的 4bit 生成与解码工具（HIF4 / MXA16W4 / MXA8W4）。

* FP4：`unpack_fp4_to_float32` 把打包字节按内轴两两拆回逻辑 shape；
* HIF4：`hif4_quantize` / `hif4_decode` 按每 64 元素一组的 b32 词（Ea | Eb<<8 | Ec<<16）
  做量化与反量化，依赖 `e6m2_encode` / `e6m2_decode` / `encode_mantissa`。

HIF4 量化/解码实现移植自 verify_scaledmm_hif4_standalone.py（仅依赖 NumPy）。
"""

import numpy as np
import torch

K_BLOCK_SIZE_64 = 64
K_BLOCK_SIZE_32 = 32

_MANTISSAS = np.arange(8, dtype=np.float32) / 4


def e6m2_encode(maximum):
    if maximum == 0:
        return 0
    target = maximum / 7.0
    exponent = int(np.clip(np.floor(np.log2(target)), -48, 15))
    mantissa = int(np.rint((target / 2.0 ** exponent - 1.0) * 4))
    if mantissa == 4:
        exponent, mantissa = exponent + 1, 0
    biased = exponent + 48
    if biased > 63 or (biased == 63 and mantissa == 3):
        biased, mantissa = 63, 2
    return (biased << 2) | mantissa


def e6m2_decode(code):
    if code == 0:
        return 0.0
    return (1.0 + (code & 3) / 4.0) * 2.0 ** ((code >> 2) - 48)


def encode_mantissa(value):
    distance = np.abs(_MANTISSAS - abs(value))
    choices = np.flatnonzero(distance == distance.min())
    magnitude = int(choices[0] if len(choices) == 1 or choices[0] % 2 == 0 else choices[1])
    return (int(value < 0) << 3) | magnitude


def unpack_fp4_to_float32(packed_uint8_tensor, tensor_shape):
    """把打包的 FP4 字节按内轴两两拆回逻辑 shape。"""
    low_nibble = packed_uint8_tensor & 0x0F
    high_nibble = (packed_uint8_tensor >> 4) & 0x0F
    unpacked_indices = torch.empty(tensor_shape, dtype=torch.uint8)
    unpacked_indices[:, 0::2] = low_nibble
    unpacked_indices[:, 1::2] = high_nibble
    fp4_values = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    return fp4_values[unpacked_indices.view(-1).to(torch.int)].view(tensor_shape)


def hif4_quantize(values):
    """把有限 FP32 [rows, K] 量化成 HiFloat4 打包字节与 b32 词（每行最后一组补齐）。"""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError("HiF4 input must be a finite, nonempty FP32 matrix")
    rows, k = values.shape
    groups = (k + K_BLOCK_SIZE_64 - 1) // K_BLOCK_SIZE_64
    padded = np.zeros((rows, groups * K_BLOCK_SIZE_64), dtype=np.float32)
    padded[:, :k] = values
    codes = np.zeros_like(padded, dtype=np.uint8)
    words = np.zeros((rows, groups, 1), dtype=np.uint32)
    for row in range(rows):
        for group in range(groups):
            block = padded[row, group * K_BLOCK_SIZE_64:(group + 1) * K_BLOCK_SIZE_64]
            maxima4 = np.abs(block).reshape(16, 4).max(axis=1)
            maxima8 = maxima4.reshape(8, 2).max(axis=1)
            ea = e6m2_encode(float(maxima8.max()))
            global_scale = e6m2_decode(ea)
            eb = ec = 0
            for j in range(8):
                eb |= int(global_scale != 0 and maxima8[j] / global_scale >= 4.0) << j
            for j in range(16):
                local_b = (eb >> (j // 2)) & 1
                ec |= int(global_scale != 0 and maxima4[j] / (global_scale * 2 ** local_b) >= 2.0) << j
            for i, value in enumerate(block):
                local = 2 ** (((eb >> (i // 8)) & 1) + ((ec >> (i // 4)) & 1))
                normalized = float(value) / (global_scale * local) if global_scale else 0.0
                codes[row, group * K_BLOCK_SIZE_64 + i] = encode_mantissa(normalized)
            words[row, group, 0] = np.uint32(ea | (eb << 8) | (ec << 16))
    packed = np.ascontiguousarray(
        (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)[:, :(k + 1) // 2])
    return packed, words


def hif4_decode(packed, words, k):
    """按 b32 词解码 ND 打包字节，返回 [rows, K] 的 FP32 结果。"""
    packed = np.asarray(packed, dtype=np.uint8)
    words = np.asarray(words, dtype=np.uint32)[..., 0]
    rows, packed_k = packed.shape
    groups = (k + K_BLOCK_SIZE_64 - 1) // K_BLOCK_SIZE_64
    if packed_k not in ((k + 1) // 2, groups * K_BLOCK_SIZE_32) or words.shape != (rows, groups):
        raise ValueError("HiF4 data/scale shape mismatch")
    codes = np.empty((rows, packed_k * 2), dtype=np.uint8)
    codes[:, 0::2], codes[:, 1::2] = packed & 15, packed >> 4
    result = np.empty((rows, k), dtype=np.float32)
    for row in range(rows):
        for group in range(groups):
            word = int(words[row, group])
            ea, eb, ec = word & 255, (word >> 8) & 255, (word >> 16) & 65535
            global_scale = e6m2_decode(ea)
            for i in range(K_BLOCK_SIZE_64):
                col = group * K_BLOCK_SIZE_64 + i
                if col >= k:
                    break
                code = int(codes[row, col])
                local = 2 ** (((eb >> (i // 8)) & 1) + ((ec >> (i // 4)) & 1))
                result[row, col] = (-1 if code & 8 else 1) * (code & 7) / 4 * global_scale * local
    return result
