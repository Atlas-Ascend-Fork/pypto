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
"""Format-neutral public model loading and pypto-node discovery wrappers."""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Union
import warnings

__all__ = ("find_pypto_nodes", "load_model")


@dataclass(frozen=True)
class _FileLoader:
    suffix: str
    load_model: Callable


_LOADERS: dict[str, _FileLoader] = {}


def _register_file_loader(loader: _FileLoader) -> None:
    prior = _LOADERS.get(loader.suffix)
    if prior is not None and prior is not loader:
        raise RuntimeError(f"model suffix {loader.suffix!r} already has a file loader")
    _LOADERS[loader.suffix] = loader


def load_model(path: Union[str, Path]):
    path = Path(path)
    suffix = path.suffix.lstrip(".").lower()
    loader = _LOADERS.get(suffix)
    if loader is None:
        raise ValueError(f"Unsupported model format: {path.suffix!r}")
    return loader.load_model(path)


def find_pypto_nodes(model, op_types: Optional[Sequence[str]] = None) -> list:
    """Return the first PyPTO node in traversal order for each selected operator type.

    Check supported layouts before filtering by op_types; missing requested types raise.
    Deprecated: use iter_pypto_nodes for traversal and check_pypto_node_layout for validation.
    Those readers do not apply op_types filtering or reject missing requested types.
    """
    warnings.warn(
        "find_pypto_nodes is deprecated: use iter_pypto_nodes for traversal and "
        "check_pypto_node_layout for validation. Neither applies op_types filtering nor "
        "rejects a requested type the model does not carry.",
        DeprecationWarning,
        stacklevel=2,
    )
    # Import readers only when discovery is called, keeping package imports lightweight.
    # The extension selects the model reader and rejects unsupported objects.
    from pypto.extensions.torch_custom_op_litenpu import (
        check_pypto_node_layout,
        extract_op_type,
        iter_pypto_nodes,
    )

    wanted = set(op_types) if op_types else None
    found, out = set(), []
    for node in iter_pypto_nodes(model):
        check_pypto_node_layout(node)
        op_type = extract_op_type(node)
        if op_type in found or (wanted is not None and op_type not in wanted):
            continue
        found.add(op_type)
        out.append(node)
    if wanted is not None and (wanted - found):
        raise ValueError(f"op_types not found in model: {sorted(wanted - found)}")
    return out
