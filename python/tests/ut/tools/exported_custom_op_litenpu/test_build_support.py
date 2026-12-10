# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Test shared build helpers using records, strings and paths.

Check that deploy re-exports the same helper functions.
Test version comparison with plain version strings rather than ONNX nodes.
Check record validation, file hashes and Ascend installation-path selection.
"""

from __future__ import annotations

import hashlib

from exported_custom_op_litenpu.common import build_support
from exported_custom_op_litenpu.deploy import build, cpp_naming, embed
import pytest


def test_the_leaf_lists_exactly_the_specified_public_helpers():
    assert set(build_support.__all__) == {
        "DEFAULT_SO_NAME",
        "default_ascend_home", "installed_pypto_version", "is_newer", "parse_version_tuple"}
    # _validate_op_export_record must remain available to its build-time callers.
    assert callable(build_support._validate_op_export_record)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("Add", "add"), ("HTTPServer", "http_server"),
     ("PyptoCustomOpAdd", "pypto_custom_op_add"), ("A", "a"),
     ("ABc", "a_bc"), ("aB", "a_b"), ("X2Y", "x2_y"),
     ("Add2Sub", "add2_sub"), ("RMSNorm", "rms_norm"),
     ("MLA", "mla"), ("myOp", "my_op"), ("Conv2D", "conv2_d"),
     ("Conv2d", "conv2d"), ("aBCd", "a_b_cd"),
     ("A_B", "a_b"), ("Foo_A", "foo_a"), ("X_YZ", "x_yz"),
     ("A__B", "a__b"), ("AB_C", "ab_c"), ("Op_2D", "op_2_d"),
     ("inferShape", "infer_shape"), ("XMLParser", "xml_parser"), ("a", "a")],
)
def test_camel_case_stem_rule_is_stable(name, expected):
    assert build_support._camel_case_to_snake_case(name) == expected


def test_cpp_stem_wrapper_shares_the_leaf_implementation():
    """Check that path naming and validation use the same case-conversion function."""
    canonical = build_support._camel_case_to_snake_case
    assert cpp_naming.camel_case_to_snake_case is canonical


@pytest.mark.parametrize("raw", ["0.2.1", "1.0-beta", "1.0.post2", "2!1.0", "unknown", " 3.4 ", ""])
def test_version_parsing_matches_the_embed_helpers(raw):
    assert build_support.parse_version_tuple(raw) == embed.parse_version_tuple(raw)


@pytest.mark.parametrize(("recorded", "local"), [((0, 3), (0, 2, 1)), ((0, 2, 1), (0, 2, 1)),
                                                 ((0, 2), (0, 2, 0)), ((1,), (0, 9, 9))])
def test_is_newer_matches_the_embed_helper(recorded, local):
    assert (build_support.is_newer(recorded=recorded, local=local)
            == embed.is_newer(recorded=recorded, local=local))


def test_default_so_name_matches_the_build_module():
    assert build_support.DEFAULT_SO_NAME == build.DEFAULT_SO_NAME == "libcust_opapi.so"


@pytest.mark.parametrize(("arches", "expected"), [
    ((), "root"),
    (("aarch64-linux",), "root/aarch64-linux"),
    (("x86_64-linux",), "root/x86_64-linux"),
    (("aarch64-linux", "x86_64-linux"), "root/aarch64-linux"),
])
def test_ascend_home_resolution_matrix(monkeypatch, tmp_path, arches, expected):
    """The one canonical matrix: probe order is aarch64 then x86_64, and an unprobed root is returned as is."""
    root = tmp_path / "root"
    root.mkdir()
    for arch in arches:
        (root / arch / "include").mkdir(parents=True)
    monkeypatch.setenv("ASCEND_HOME_PATH", str(root))
    resolved = tmp_path / expected
    assert build_support.default_ascend_home() == resolved
    assert build.default_ascend_home() == resolved


def test_an_already_arch_specific_home_is_returned_unchanged(monkeypatch, tmp_path):
    (tmp_path / "aarch64-linux" / "include").mkdir(parents=True)
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path / "aarch64-linux"))
    assert build_support.default_ascend_home() == tmp_path / "aarch64-linux"


def test_an_unset_home_falls_back_to_the_documented_default(monkeypatch):
    monkeypatch.delenv("ASCEND_HOME_PATH", raising=False)
    assert str(build_support.default_ascend_home()).startswith("/usr/local/Ascend/cann")


@pytest.mark.parametrize(("case", "payload"), [
    ("empty", b""),
    ("binary", bytes(range(256)) * 3),
    ("over_one_chunk", b"\xa5" * ((1 << 20) + 7)),
])
def test_file_hash_covers_empty_binary_and_multi_chunk_payloads(tmp_path, case, payload):
    target = tmp_path / case
    target.write_bytes(payload)
    assert build_support._sha256_file(target) == hashlib.sha256(payload).hexdigest()


def test_file_hash_reports_an_absent_file_as_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_support._sha256_file(tmp_path / "absent")


def test_record_validator_is_not_a_public_build_dependency():
    for record in ({}, [], {"dtypes": []}):
        with pytest.raises(ValueError):
            build_support._validate_op_export_record("OpA", record)


def test_newer_recorded_release_is_refused_naming_both_versions():
    with pytest.raises(RuntimeError) as excinfo:
        build_support._validate_pypto_version_compatibility("0.3.0", local_raw="0.2.1")
    message = str(excinfo.value)
    assert "pypto_package_version=0.3.0" in message and "0.2.1" in message
    assert "Older pypto cannot build a newer artifact" in message


@pytest.mark.parametrize(("recorded", "local"), [("0.2.1", "0.2.1"), ("0.2.1", "0.3.0")])
def test_equal_or_older_recorded_release_passes_without_warning(recorded, local, recwarn):
    build_support._validate_pypto_version_compatibility(recorded, local_raw=local)
    assert not recwarn


def test_unparseable_releases_warn_with_the_established_text_and_pass():
    with pytest.warns(UserWarning, match="records pypto_package_version='unknown'"):
        build_support._validate_pypto_version_compatibility("unknown", local_raw="0.2.1")
    with pytest.warns(UserWarning, match="this pypto reports version 'unknown'"):
        build_support._validate_pypto_version_compatibility("0.3.0", local_raw="unknown")


def test_local_version_defaults_to_the_installed_one(monkeypatch):
    monkeypatch.setattr(build_support, "installed_pypto_version", lambda: "0.2.1")
    with pytest.raises(RuntimeError, match=r"but this pypto is 0\.2\.1"):
        build_support._validate_pypto_version_compatibility("0.3.0")
