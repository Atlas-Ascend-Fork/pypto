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
"""Deprecated import path for operator filename conversion.

Internal callers should use common.build_support instead.
This module exposes the same function object.
"""

import warnings

from ..common.build_support import _camel_case_to_snake_case as camel_case_to_snake_case

__all__ = ("camel_case_to_snake_case",)

warnings.warn(
    "exported_custom_op_litenpu.deploy.cpp_naming is deprecated; use build_so_from_model"
    " from exported_custom_op_litenpu.deploy.build instead.",
    DeprecationWarning,
    stacklevel=2,
)
