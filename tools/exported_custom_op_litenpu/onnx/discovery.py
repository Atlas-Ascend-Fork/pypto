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
"""ONNX file loader for tools.common.discovery; no module-scope ONNX or PyPTO import."""

from ..common.discovery import _FileLoader, _register_file_loader


def _load_onnx(path):
    import onnx
    return onnx.load(str(path))


_ONNX_LOADER = _FileLoader(
    suffix="onnx",
    load_model=_load_onnx,
)


def _register_builtin_onnx_loader() -> None:
    _register_file_loader(_ONNX_LOADER)
