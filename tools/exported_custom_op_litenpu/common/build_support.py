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
"""Shared helpers for operator records, versions, hashes and build paths.

Inputs and results use dictionaries, strings, tuples and paths.
These helpers do not import ONNX or depend on a model format.
Format-specific callers read node metadata before calling them.
_validate_pypto_version_compatibility compares an exporter's version with the local version.
"""
import hashlib
import importlib.metadata
import os
from pathlib import Path
import re
import typing
import warnings

__all__ = (
    "DEFAULT_SO_NAME",
    "default_ascend_home",
    "installed_pypto_version",
    "is_newer",
    "parse_version_tuple",
)

# GE loads a custom-op library by this fixed filename from each ASCEND_CUSTOM_OPP_PATH entry.
DEFAULT_SO_NAME = "libcust_opapi.so"

# The leading release segment only; everything after it (``rc1``, ``.dev0``, ``+g1234``, ``.post2``) is
# ignored, so a dev or local build compares equal to the release it was cut from.
_RELEASE_SEGMENT_RE = re.compile(r"^(\d+(?:\.\d+)*)")

# Every key ``op_export_record`` carries. The exporter writes all of them unconditionally (both
# kernel-name keys, one of which is None for the mode that does not use it); only ``attrs`` is optional,
# and is added just for an op that declares attrs.
_REQUIRED_OP_EXPORT_RECORD_KEYS = (
    "infer_shape_name",
    "infer_dtype_name",
    "dtypes",
    "domain",
    "domain_opset_version",
    "framework_kind",
    "mode",
    "factory_signature",
    "declared_annotations",
    "create_kernel_name",
    "kernel_name",
)


def _validate_op_export_record(op_type: str, record) -> None:
    """Check required op_export_record fields and name the operator in errors.

    Require each key to be present. An absent inference callback is recorded
    with an empty name, so an empty value is allowed for that field.
    """
    if not isinstance(record, dict):
        raise ValueError(
            f"op {op_type}: op_export_record must decode to a dict, "
            f"got {type(record).__name__}"
        )
    missing = [key for key in _REQUIRED_OP_EXPORT_RECORD_KEYS if key not in record]
    if missing:
        raise ValueError(
            f"op {op_type}: op_export_record is missing {missing}; re-export with a matching pypto"
        )


def _sha256_file(path) -> str:
    """The file's SHA-256, read in 1 MiB chunks so a large artifact never lands in memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_ascend_home() -> Path:
    """Return the arch-specific Ascend install subtree containing ``include/`` + ``lib64/``.

    Honors ``$ASCEND_HOME_PATH``; falls back to ``/usr/local/Ascend/cann``. If the
    value is already arch-specific it is returned unchanged.
    """
    home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann")
    home_path = Path(home)
    for arch in ("aarch64-linux", "x86_64-linux"):
        sub = home_path / arch
        if (sub / "include").is_dir():
            return sub
    return home_path


def _camel_case_to_snake_case(name: str) -> str:
    """Convert PascalCase or camelCase (e.g. ``Add``, ``PyptoCustomOpAdd``) to snake_case for paths."""
    step1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    step2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", step1)
    return step2.lower()


def installed_pypto_version() -> str:
    """Return the installed pypto distribution's version, or ``"unknown"``."""
    try:
        return importlib.metadata.version("pypto")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def parse_version_tuple(raw: str) -> typing.Optional[typing.Tuple[int, ...]]:
    """Return *raw*'s leading release numbers, or ``None`` when it carries none.

    ``"1.0-beta"``/``"1.0.post2"`` -> ``(1, 0)``; ``"2!1.0"`` -> ``(2,)``; ``"unknown"`` -> ``None``. Never raises.
    """
    match = _RELEASE_SEGMENT_RE.match(raw.strip())
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def is_newer(*, recorded: typing.Tuple[int, ...], local: typing.Tuple[int, ...]) -> bool:
    """Whether *recorded* is a strictly newer release than *local*, zero-padded to a common length."""
    width = max(len(recorded), len(local))
    return recorded + (0,) * (width - len(recorded)) > local + (0,) * (width - len(local))


def _validate_pypto_version_compatibility(recorded_raw: str, *, local_raw: typing.Optional[str] = None) -> None:
    """Reject a recorded PyPTO release newer than the local release.

    recorded_raw comes from exported node metadata. local_raw defaults to the
    installed PyPTO distribution's version. Warn if either release is unparseable.
    Warnings use stacklevel=3 to point to the caller of the node-version check.
    The comparison uses the numeric release prefix of each version string.
    """
    if local_raw is None:
        local_raw = installed_pypto_version()
    recorded = parse_version_tuple(recorded_raw)
    local = parse_version_tuple(local_raw)
    if recorded is None:
        warnings.warn(
            f"pypto node records pypto_package_version={recorded_raw!r}, which cannot be compared with "
            f"this pypto ({local_raw}); skipping the package-version check.",
            stacklevel=3,
        )
        return
    if local is None:
        warnings.warn(
            f"this pypto reports version {local_raw!r}, which cannot be compared with the "
            f"pypto_package_version recorded on the node ({recorded_raw}); skipping the package-version "
            "check.",
            stacklevel=3,
        )
        return
    if is_newer(recorded=recorded, local=local):
        raise RuntimeError(
            f"pypto node was produced with pypto_package_version={recorded_raw}, but this pypto is "
            f"{local_raw}. Older pypto cannot build a newer artifact. Either upgrade pypto here to "
            f">= {recorded_raw}, or re-export the model with pypto {local_raw}."
        )
