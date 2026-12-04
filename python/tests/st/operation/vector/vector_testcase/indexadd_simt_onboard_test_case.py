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
"""Testcase configuration for A5 SIMT IndexAdd_ vector ST."""

from dataclasses import dataclass

from vector_testcase.vector_test_case import VectorConfig


@dataclass(frozen=True)
class IndexaddSimtOnboardConfig(VectorConfig):
    OPERATION = 'IndexAdd_'


INDEXADD_SIMT_ONBOARD_TESTS = [
    {
        'case_index': 0,
        'case_name': 'IndexAddSimt_fp32_axis1',
        'operation': 'IndexAdd_',
        'input_tensors': [
            {'name': 'target', 'shape': (3, 11), 'dtype': 'fp32'},
            {'name': 'source', 'shape': (3, 17), 'dtype': 'fp32'},
            {'name': 'indices', 'shape': (17,), 'dtype': 'int32'},
        ],
        'output_tensors': [
            {'name': 'target', 'shape': (3, 11), 'dtype': 'fp32'},
        ],
        'view_shape': (3, 17),
        'tile_shape': (2, 8),
        'params': {'axis': 1, 'alpha': 1},
    },
    {
        'case_index': 1,
        'case_name': 'IndexAddSimt_fp16_axis0',
        'operation': 'IndexAdd_',
        'input_tensors': [
            {'name': 'target', 'shape': (11, 3), 'dtype': 'fp16'},
            {'name': 'source', 'shape': (17, 3), 'dtype': 'fp16'},
            {'name': 'indices', 'shape': (17,), 'dtype': 'int32'},
        ],
        'output_tensors': [
            {'name': 'target', 'shape': (11, 3), 'dtype': 'fp16'},
        ],
        'view_shape': (17, 3),
        'tile_shape': (8, 2),
        'params': {'axis': 0, 'alpha': 1},
    },
    {
        'case_index': 2,
        'case_name': 'IndexAddSimt_bf16_axis1_alpha',
        'operation': 'IndexAdd_',
        'input_tensors': [
            {'name': 'target', 'shape': (3, 11), 'dtype': 'bf16'},
            {'name': 'source', 'shape': (3, 17), 'dtype': 'bf16'},
            {'name': 'indices', 'shape': (17,), 'dtype': 'int32'},
        ],
        'output_tensors': [
            {'name': 'target', 'shape': (3, 11), 'dtype': 'bf16'},
        ],
        'view_shape': (3, 17),
        'tile_shape': (2, 8),
        'params': {'axis': 1, 'alpha': -2},
    },
]
