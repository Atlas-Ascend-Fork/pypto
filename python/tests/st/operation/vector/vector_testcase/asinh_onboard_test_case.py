#!/usr/bin/env python3
# -------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -------------------------------------------------------------------------------------------
"""Testcase configuration for ASinh vector ST."""

from dataclasses import dataclass

from vector_testcase.vector_test_case import VectorConfig


@dataclass(frozen=True)
class AsinhOnboardConfig(VectorConfig):
    OPERATION = 'ASinh'


ASINH_ONBOARD_TESTS = [
    {
        'case_index': 2,
        'case_name': 'ASinh_test_3',
        'operation': 'ASinh',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (3585, 21),
                'dtype': 'fp16',
                'format': 'ND',
                'need_trans': False,
                'data_range': {'min': -6, 'max': 6},
            }
        ],
        'output_tensors': [
            {'name': 'output0', 'shape': (3585, 21), 'dtype': 'fp16', 'format': 'ND', 'need_trans': False}
        ],
        'view_shape': (449, 7),
        'tile_shape': (120, 8),
        'params': {},
        'source_case_index': 2,
    }
]
