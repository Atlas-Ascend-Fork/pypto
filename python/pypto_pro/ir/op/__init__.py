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
PyPTO IR operations module.

This module organizes IR operations by category.
"""

__all__ = [
    "atomic",
    "block",
    "debug",
    "dist",
    "local",
    "system",
    "ptr",
    "scalar",
    "simt",
    "vf",
]


from . import atomic_ops as atomic
from . import block_ops as block
from . import debug_ops as debug
from . import dist_ops as dist
from . import local_ops as local
from . import ptr_ops as ptr
from . import scalar_ops as scalar
from . import simt_ops as simt
from . import system_ops as system
from . import vf_ops as vf
