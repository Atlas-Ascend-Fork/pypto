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
"""Track operators waiting for their export callbacks to be registered.

Pass each non-None option, such as onnx_spec, unchanged to its registered handler.
Record completion only after the handler returns successfully, allowing failed calls to retry.
"""
from dataclasses import dataclass, field

from ._format_adapter import _handler_for_export_option, _registered_format_handlers

__all__ = ("finalize_pending_ops",)


@dataclass
class _PendingOp:
    op: object
    export_options: dict
    completed: set[str] = field(default_factory=set)


_PENDING_OPS: list[_PendingOp] = []


def _validate_torch_qualname_for_export(qualname: str, export_options: dict) -> None:
    for key, spec in export_options.items():
        if spec is None:
            continue
        handler = _handler_for_export_option(key)
        if handler is not None and handler.validate_torch_qualname_for_export is not None:
            handler.validate_torch_qualname_for_export(qualname)


def _register_pending_op(op, *, export_options=None) -> None:
    """Queue op and its non-None export options for the registered format handlers."""
    options = {key: value for key, value in (export_options or {}).items() if value is not None}
    _PENDING_OPS.append(_PendingOp(op=op, export_options=options))


def _reset_pending_ops() -> None:
    _PENDING_OPS.clear()


def _reset_export_state() -> None:
    """Reset pending state and each currently registered handler. Test-only isolation hook."""
    _reset_pending_ops()
    for handler in _registered_format_handlers():
        handler.reset()


def finalize_pending_ops() -> None:
    """Run the registered format handlers for each queued operator's export options.

    Track successful completion separately for each operator and option key.
    A failed handler is retried on the next call; completed handlers are skipped.
    """
    for pending in _PENDING_OPS:
        for key, value in pending.export_options.items():
            if key in pending.completed:
                continue
            handler = _handler_for_export_option(key)
            if handler is None:
                raise RuntimeError(
                    f"{getattr(pending.op, '_torch_op_qualname', None)!r} declares {key}=... but no "
                    f"format handler claims export option {key!r}; import the package root to "
                    "install built-in format handlers before finalizing."
                )
            handler.finalize(pending.op, value)
            pending.completed.add(key)
