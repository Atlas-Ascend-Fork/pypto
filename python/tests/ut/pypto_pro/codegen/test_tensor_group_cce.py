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
"""CCE regression for TensorGroup pointer table initialization."""

import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
from test_common import capture_codegen_targets


@pl.jit(auto_mutex=False)
def _tensor_group_view_addresses(src: pl.Tensor[[3, 4], pl.DT_INT32], index: pl.DT_INT64):
    with pl.section_vector():
        first = pl.tensor_view(src, [1, 0], [1, 4])
        second = pl.tensor_view(src, [2, 0], [1, 4])
        group = pl.make_tensor_group([first, second], [4])
        group[index][0] = 1
        contiguous = pl.make_tensor_group(first, [4], depth=2)
        contiguous[index][0] = 2
        # Both packed types use byte pointers with a two-byte distance between starts.
        _fp4 = pl.make_tensor_group(first, [4], dtype=pl.DT_FP4E1M2, depth=2)
        _int4 = pl.make_tensor_group(first, [4], dtype=pl.DT_INT4, depth=2)


def test_tensor_group_view_addresses(assert_golden):
    _, vector = capture_codegen_targets(_tensor_group_view_addresses.to_kernel_def(), NpuArch.DAV_3510, "")
    assert_golden(vector.content, "cce")
