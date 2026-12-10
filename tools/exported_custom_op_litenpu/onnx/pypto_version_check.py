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
"""Check the PyPTO version recorded on an ONNX node before building it.

Read the version string and pass it to common.build_support._validate_pypto_version_compatibility.
That helper rejects newer producer releases and warns for unparseable releases.
A missing version attribute is an error.
"""

from typing import Any

from ..common.build_support import _validate_pypto_version_compatibility

__all__ = ()


def _validate_pypto_node_version_compatibility(node: Any) -> None:
    """Check the PyPTO release recorded on this node against the installed release.

    Reject a newer recorded release.
    If either release cannot be parsed, warn and skip the comparison.
    Attribute that warning to this function's caller.
    """
    # Imported here so importing this module needs neither the PyPTO package nor the ONNX wheel.
    from pypto.extensions.torch_custom_op_litenpu import extract_pypto_package_version  # noqa: PLC0415

    try:
        recorded_raw = extract_pypto_package_version(node)
    except KeyError as exc:
        # The marker and this key are written together, so a discoverable node lacking it is malformed,
        # not old. Re-raised as RuntimeError, the type every other node-side rejection here uses.
        raise RuntimeError(
            "pypto node has no pypto_package_version; it was not produced by a pypto that records one."
        ) from exc
    _validate_pypto_version_compatibility(recorded_raw)
