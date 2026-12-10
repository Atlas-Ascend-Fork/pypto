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
"""Deprecated import path for the node's PyPTO version check.

Internal callers should use onnx.pypto_version_check instead.
This module exposes the same function object.
"""

import warnings

from ..onnx.pypto_version_check import (
    _validate_pypto_node_version_compatibility as check_pypto_node_package_version,
)

__all__ = ("check_pypto_node_package_version",)

warnings.warn(
    "exported_custom_op_litenpu.deploy.node_gate is deprecated; use build_so_from_model"
    " from exported_custom_op_litenpu.deploy.build instead.",
    DeprecationWarning,
    stacklevel=2,
)
