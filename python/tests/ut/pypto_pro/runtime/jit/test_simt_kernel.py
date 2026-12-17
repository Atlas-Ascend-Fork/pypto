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

"""SIMT kernel decorator validation and grid/thread block launch configuration."""

import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock

from pypto_pro._errors import InvalidArgument, InvalidOperation, InvalidShape, InvalidType, NotSupported, OutOfRange
import pypto_pro.language as pl
from pypto_pro.runtime.platform import NpuArch
import pytest

jit_impl = importlib.import_module("pypto_pro.runtime.jit")


@pytest.mark.parametrize(
    "max_threads, error_type, error",
    [
        (0, OutOfRange, r"\[1, 2048\]"),
        (2049, OutOfRange, r"\[1, 2048\]"),
        (True, InvalidType, "integer"),
        (1.5, InvalidType, "integer"),
        ("32", InvalidType, "integer"),
    ],
)
def test_simt_kernel_jit_validates_launch_bound_at_decoration(max_threads, error_type, error):
    with pytest.raises(error_type, match=error):
        pl.jit(mode="simt", max_threads=max_threads)


def test_simt_kernel_jit_requires_and_owns_max_threads():
    with pytest.raises(InvalidArgument, match="required"):
        pl.jit(mode="simt")(lambda: None)
    with pytest.raises(NotSupported, match="only supported"):
        pl.jit(max_threads=32)(lambda: None)


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201])
def test_simt_kernel_jit_accepts_arch(arch):
    for target in (str(arch), arch):
        kernel = pl.jit(mode="simt", max_threads=32, arch=target)(lambda: None)
        assert kernel.arch == arch


def test_simt_kernel_jit_rejects_2201():
    with pytest.raises(NotSupported, match="only support arch '3510' or '9201'"):
        pl.jit(mode="simt", max_threads=32, arch="2201")


def test_jit_rejects_invalid_mode():
    with pytest.raises(InvalidArgument, match="mode must be 'simd', 'simt' or 'aicpu_kernel'"):
        pl.jit(mode="invalid")


def test_simt_kernel_rejects_direct_host_call():
    @pl.jit(mode="simt", max_threads=32)
    def kernel():
        pass

    with pytest.raises(InvalidOperation, match="requires launch configuration"):
        kernel()


@pytest.mark.parametrize(
    "grid, thread_block, expected_grid, expected_thread_block",
    [
        (4, 256, (4, 1, 1), (256, 1, 1)),
        ((2, 3), (8, 4), (2, 3, 1), (8, 4, 1)),
        ((2, 3, 4), (4, 4, 4), (2, 3, 4), (4, 4, 4)),
    ],
)
def test_simt_kernel_launch_config_normalizes_dim3(grid, thread_block, expected_grid, expected_thread_block):
    actual = jit_impl._validate_simt_launch_config(grid, thread_block, max_threads=256)
    assert actual == (expected_grid, expected_thread_block)


@pytest.mark.parametrize(
    "grid, thread_block, error_type, error",
    [
        (0, 1, InvalidShape, "grid dimensions"),
        ((256, 256), 1, OutOfRange, "grid dimensions product"),
        (1, 257, OutOfRange, "max_threads"),
        (1, (16, 17), OutOfRange, "max_threads"),
    ],
)
def test_simt_kernel_launch_config_rejects_invalid_values(grid, thread_block, error_type, error):
    with pytest.raises(error_type, match=error):
        jit_impl._validate_simt_launch_config(grid, thread_block, max_threads=256)


def test_simt_kernel_launch_key_supports_default_and_explicit_stream():
    parse = jit_impl._parse_simt_launch_key

    assert parse((4, 256)) == (None, 4, 256)
    assert parse(("stream", (2, 3), (8, 4))) == ("stream", (2, 3), (8, 4))
    with pytest.raises(InvalidArgument, match="Expected kernel"):
        parse(("stream", 4, 256, 1024))


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201])
def test_simt_kernel_without_parameters_uses_jit_launch(monkeypatch, arch):
    @pl.jit(mode="simt", max_threads=32)
    def kernel():
        pass

    compiled = object()
    launch = MagicMock()
    monkeypatch.setattr("pypto_pro.runtime.platform.get_platform_info", lambda: SimpleNamespace(arch=arch))
    monkeypatch.setattr(kernel, "_ensure_compiled", lambda *_args, **_kwargs: compiled)
    monkeypatch.setattr(jit_impl, "_launch", launch)
    assert kernel.arch is None
    kernel[1, 32]()
    assert kernel.arch == arch
    launch.assert_called_once_with(compiled, (), ((1, 1, 1), (32, 1, 1)), None)


def test_simt_kernel_launch_rejects_explicit_arch_mismatch(monkeypatch):
    @pl.jit(mode="simt", max_threads=32, arch="9201")
    def kernel():
        pass

    monkeypatch.setattr(
        "pypto_pro.runtime.platform.get_platform_info", lambda: SimpleNamespace(arch=NpuArch.DAV_3510)
    )
    with pytest.raises(NotSupported, match="JIT arch '9201' does not match current platform arch '3510'"):
        kernel[1, 32]()


@pytest.mark.parametrize(
    "arch_env,explicit_arch,expected",
    [(None, None, NpuArch.DAV_3510), ("9201", None, NpuArch.DAV_9201), ("3510", "9201", NpuArch.DAV_9201)],
)
def test_simt_kernel_precompile_resolves_arch_without_device(monkeypatch, arch_env, explicit_arch, expected):
    @pl.jit(mode="simt", max_threads=32, arch=explicit_arch)
    def kernel():
        pass

    if arch_env is None:
        monkeypatch.delenv("PYPTOPRO_JIT_ARCH", raising=False)
    else:
        monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch_env)
    probe = MagicMock(side_effect=AssertionError("Offline compilation must not probe the device"))
    monkeypatch.setattr("pypto_pro.runtime.platform.get_platform_info", probe)
    monkeypatch.setattr(kernel, "_compile_variant", lambda *_args: kernel.arch)
    assert kernel._compile_for_key() == expected
    probe.assert_not_called()
