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
"""Testcase configuration for Subs vector ST."""

from dataclasses import dataclass

from vector_testcase.vector_test_case import VectorConfig


@dataclass(frozen=True)
class SubsOnboardConfig(VectorConfig):
    OPERATION = 'Subs'


SUBS_ONBOARD_TESTS = [
    {
        'case_index': 0,
        'case_name': 'Subs_test_1',
        'operation': 'Subs',
        'input_tensors': [
            {'name': 'input0', 'shape': (3072, 1), 'dtype': 'fp32', 'data_range': {'min': -1, 'max': 1}, 'format': 'ND'}
        ],
        'output_tensors': [{'name': 'output0', 'shape': (3072, 1), 'dtype': 'fp32', 'format': 'ND'}],
        'view_shape': (128, 1),
        'tile_shape': (32, 32),
        'params': {'scalar': 1e-05, 'scalar_type': 'fp32'},
        'source_case_index': 0,
    },
    {
        'case_index': 1,
        'case_name': 'Subs_test_2',
        'operation': 'Subs',
        'input_tensors': [
            {
                'name': 'input0',
                'shape': (3072, 384),
                'dtype': 'fp32',
                'data_range': {'min': -1, 'max': 1},
                'format': 'ND',
            }
        ],
        'output_tensors': [{'name': 'output0', 'shape': (3072, 384), 'dtype': 'fp32', 'format': 'ND'}],
        'view_shape': (128, 128),
        'tile_shape': (32, 32),
        'params': {'scalar': 1.0, 'scalar_type': 'fp32'},
        'source_case_index': 1,
    },
]
