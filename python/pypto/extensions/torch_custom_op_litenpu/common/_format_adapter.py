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
"""Define and register callbacks for each supported export format.

Each handler identifies an option key, such as onnx_spec, and provides callbacks
for export registration and node reading. Common code calls those callbacks
without importing a format module. Package initialization registers built-in handlers.
"""
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class _FormatHandler:
    option_key: str
    finalize: Callable
    reset: Callable
    matches_node: Callable[[object], bool]
    extract_node_meta_string: Callable[[object, str], str]
    matches_model: Callable[[object], bool]
    iter_pypto_nodes: Callable[[object], object]
    # Optional: handlers that do not support all-node traversal can omit this callback.
    iter_all_nodes: Optional[Callable[[object], object]] = None
    validate_torch_qualname_for_export: Optional[Callable[[str], None]] = None


_HANDLERS: dict[str, _FormatHandler] = {}


def _register_format_handler(handler: _FormatHandler) -> None:
    """Register a format handler under its export-option key."""
    prior = _HANDLERS.get(handler.option_key)
    if prior is not None and prior is not handler:
        raise RuntimeError(
            f"export option {handler.option_key!r} is already registered"
        )
    _HANDLERS[handler.option_key] = handler


def _handler_for_export_option(key: str) -> Optional[_FormatHandler]:
    return _HANDLERS.get(key)


def _registered_format_handlers() -> tuple[_FormatHandler, ...]:
    return tuple(_HANDLERS.values())
