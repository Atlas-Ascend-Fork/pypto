# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Tests for the ONNX-owned node decoder ``exported_custom_op_litenpu.onnx.pypto_version_check``.

The decoder extracts the recorded version off a node and hands the string to the shared policy in
``common.build_support``. ``deploy.node_gate`` re-exports this same callable, so every case here covers
both import paths.
"""

from __future__ import annotations

import sys

from exported_custom_op_litenpu.common import build_support
from exported_custom_op_litenpu.deploy import node_gate as old_gate
from exported_custom_op_litenpu.onnx import pypto_version_check as node_gate
from onnx import helper
import pytest

from pypto.extensions.torch_custom_op_litenpu.common.node_meta import _META_KEY__PYPTO_PACKAGE_VERSION


def _node_with_package_version(version):
    node = helper.make_node(op_type="OpA", inputs=["x"], outputs=["y"], name="a1")
    if version is not None:
        node.attribute.append(helper.make_attribute(_META_KEY__PYPTO_PACKAGE_VERSION, version))
    return node


@pytest.fixture
def local_version(monkeypatch):
    def _set(value):
        monkeypatch.setattr(build_support, "installed_pypto_version", lambda: value)
    return _set


def test_missing_key_is_refused_as_runtime_error_chained_from_the_key_error():
    with pytest.raises(RuntimeError, match="no pypto_package_version") as excinfo:
        node_gate._validate_pypto_node_version_compatibility(_node_with_package_version(None))
    assert isinstance(excinfo.value.__cause__, KeyError)


def test_newer_recorded_version_is_refused_naming_both_versions(local_version):
    local_version("0.2.1")
    with pytest.raises(RuntimeError) as excinfo:
        node_gate._validate_pypto_node_version_compatibility(_node_with_package_version("0.3.0"))
    assert "pypto_package_version=0.3.0" in str(excinfo.value) and "0.2.1" in str(excinfo.value)


@pytest.mark.parametrize(("recorded", "local"), [("0.2.1", "0.2.1"), ("0.2.1", "0.3.0")])
def test_equal_or_older_recorded_version_passes_silently(local_version, recwarn, recorded, local):
    local_version(local)
    node_gate._validate_pypto_node_version_compatibility(_node_with_package_version(recorded))
    assert not recwarn


@pytest.mark.parametrize(("recorded", "local", "pattern"), [
    ("unknown", "0.2.1", "records pypto_package_version"),
    ("0.3.0", "unknown", "this pypto reports version"),
])
def test_the_warning_attributes_to_the_direct_caller_of_the_node_check(
        local_version, recorded, local, pattern):
    # Not to a frame inside onnx/pypto_version_check.py or common/build_support.py: the location is also the key
    # ``warnings`` deduplicates a repeated warning on. The line is asserted too, so a stacklevel drift in
    # either the decoder or the shared leaf is caught, not just the filename.
    local_version(local)
    caller_line = sys._getframe().f_lineno + 2
    with pytest.warns(UserWarning, match=pattern) as record:
        node_gate._validate_pypto_node_version_compatibility(_node_with_package_version(recorded))
    assert record[0].filename == __file__
    assert record[0].lineno == caller_line


def test_the_deploy_import_path_is_the_same_callable():
    assert old_gate.check_pypto_node_package_version is node_gate._validate_pypto_node_version_compatibility
