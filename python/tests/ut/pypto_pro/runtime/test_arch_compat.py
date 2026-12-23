#!/usr/bin/env python3
# -------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -------------------------------------------------------------------------------------------
"""Arch identity and legacy-alias compatibility tests."""

import os

from pypto_pro._errors import InvalidVal, NotSupported
from pypto_pro.runtime.platform import NpuArch, normalize_arch
import pytest


def test_parse_arch_canonical_forms():
    assert normalize_arch("3510") == NpuArch.DAV_3510
    assert normalize_arch(" 3510 ") == NpuArch.DAV_3510


def test_parse_arch_accepts_enum_values():
    assert normalize_arch(NpuArch.DAV_3510) == NpuArch.DAV_3510
    assert normalize_arch(NpuArch.DAV_3003) == NpuArch.DAV_3003


def test_parse_arch_collapses_unregistered_enum_values_to_unknown():
    assert normalize_arch(NpuArch(9999)) == NpuArch.DAV_UNKNOWN
    assert normalize_arch(NpuArch.DAV_UNKNOWN) == NpuArch.DAV_UNKNOWN
    assert normalize_arch(NpuArch(3510)) == NpuArch.DAV_3510


def test_npuarch_str_is_canonical_form():
    assert str(NpuArch.DAV_3510) == "3510"
    assert f"{NpuArch.DAV_3510}" == "3510"


def test_parse_arch_legacy_a5_maps_to_3510_with_deprecation():
    with pytest.warns(DeprecationWarning, match="'a5' is deprecated"):
        assert normalize_arch("a5") == NpuArch.DAV_3510


def test_parse_arch_rejects_a2_a3():
    for bad in ("a2", "a3"):
        with pytest.raises(InvalidVal):
            normalize_arch(bad)


def test_parse_arch_unknown_raises():
    for bad in ("future", "a7", "kirin9050", ""):
        with pytest.raises(InvalidVal):
            normalize_arch(bad)


def test_setup_arch_env_accepts_deprecated_a5(monkeypatch):
    from pypto_pro.runtime.jit import _setup_arch_env

    monkeypatch.delenv("PYPTOPRO_JIT_ARCH", raising=False)
    with pytest.warns(DeprecationWarning):
        parsed = normalize_arch("a5")
    assert _setup_arch_env(parsed) == NpuArch.DAV_3510
    assert os.environ["PYPTOPRO_JIT_ARCH"] == "3510"


def test_setup_arch_env_canonicalises_env_value(monkeypatch):
    from pypto_pro.runtime.jit import _setup_arch_env, get_current_arch

    monkeypatch.delenv("PYPTOPRO_JIT_ARCH", raising=False)
    assert _setup_arch_env(NpuArch.DAV_3510) == NpuArch.DAV_3510
    assert get_current_arch() == NpuArch.DAV_3510


def test_setup_arch_env_rejects_unconfigured_arch():
    from pypto_pro.runtime.jit import _setup_arch_env

    with pytest.raises(NotSupported, match="Unsupported PyPTO Pro architecture"):
        _setup_arch_env(NpuArch.DAV_3003)


def test_get_current_arch_env_a5_warns_and_canonicalises(monkeypatch):
    from pypto_pro.runtime.jit import get_current_arch

    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "a5")
    with pytest.warns(DeprecationWarning):
        assert get_current_arch() == NpuArch.DAV_3510


def test_jit_decorator_warns_on_deprecated_a5():
    import pypto_pro.language as pl

    with pytest.warns(DeprecationWarning):

        @pl.jit(arch="a5")
        def kernel(x):
            return x


def test_resolve_kernel_target_treats_a5_as_3510():
    from pypto_pro.runtime.compile_config import get_jit_compile_config

    cfg = get_jit_compile_config()
    with pytest.warns(DeprecationWarning):
        legacy = normalize_arch("a5")
    canonical_target = cfg.resolve_kernel_target(NpuArch.DAV_3510, has_cube=True, has_vector=True)
    assert cfg.resolve_kernel_target(legacy, has_cube=True, has_vector=True) == canonical_target


def test_platform_arch_is_enum():
    from pypto_pro.runtime.platform import get_platform_info

    arch = get_platform_info().arch
    assert arch is None or isinstance(arch, NpuArch)


def test_9201_canonical_and_enum_forms():
    assert normalize_arch("9201") == NpuArch.DAV_9201
    assert normalize_arch(" 9201 ") == NpuArch.DAV_9201
    assert normalize_arch(NpuArch.DAV_9201) == NpuArch.DAV_9201
    assert str(NpuArch.DAV_9201) == "9201"


def test_9201_configures_canonical_env(monkeypatch):
    from pypto_pro.runtime.jit import _setup_arch_env, get_current_arch

    monkeypatch.delenv("PYPTOPRO_JIT_ARCH", raising=False)
    parsed = normalize_arch("9201")
    assert _setup_arch_env(parsed) == NpuArch.DAV_9201
    assert os.environ["PYPTOPRO_JIT_ARCH"] == "9201"
    assert get_current_arch() == NpuArch.DAV_9201


@pytest.mark.parametrize("value", ["5101", " 5101 ", NpuArch.DAV_5101])
def test_parse_arch_accepts_5101(value):
    assert normalize_arch(value) == NpuArch.DAV_5101
    assert str(NpuArch.DAV_5101) == "5101"


def test_jit_accepts_5101(monkeypatch):
    import pypto_pro.language as pl
    from pypto_pro.runtime.jit import get_current_arch

    @pl.jit(arch="5101")
    def kernel(out: pl.Tensor[[32], pl.DT_FP32]):
        out[0] = 0.0

    assert kernel.arch == NpuArch.DAV_5101
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    assert get_current_arch() == kernel.arch


def test_platform_info_arch_maps_kirin9050():
    from pypto_pro.runtime.platform import PlatformInfo

    assert PlatformInfo(soc_version="DAV_5101").arch == NpuArch.DAV_5101


@pytest.mark.parametrize("arch", [NpuArch.DAV_9201, NpuArch.DAV_UNKNOWN])
def test_arch_without_overrides_uses_runtime_defaults(arch):
    from pypto_pro.runtime.platform import get_memory_limit

    from pypto.pypto_impl import GetNpuArchSpec

    assert GetNpuArchSpec(arch) == {}
    assert get_memory_limit(arch, "Mat") == 0


def test_ascend_memory_profile_does_not_require_other_overrides():
    from pypto.pypto_impl import GetNpuArchSpec

    spec = GetNpuArchSpec(NpuArch.DAV_3510)
    assert spec["platform_ini"] == "Ascend950PR_9579"
    assert "max_blocks" not in spec
    assert "simulator" not in spec


def test_kirin_arch_overrides():
    from pypto.pypto_impl import GetNpuArchSpec

    spec = GetNpuArchSpec(NpuArch.DAV_5101)
    for key in ("unified_core", "mat_accumulator", "mat_to_vec_fix"):
        assert spec[key] is True
    assert spec["device_arch"] == "dav-l510"
    assert spec["platform_ini"] == "Kirin9050"
    assert spec["simulator"] == "Kirin9050"
    assert type(spec["max_blocks"]) is int
    assert spec["max_blocks"] == 4


def test_npu_arch_spec_does_not_expose_mutable_native_state():
    from pypto.pypto_impl import GetNpuArchSpec

    spec = GetNpuArchSpec(NpuArch.DAV_5101)
    spec["max_blocks"] = 1
    assert GetNpuArchSpec(NpuArch.DAV_5101)["max_blocks"] == 4


def test_kirin_accumulator_uses_l1_capacity():
    from pypto_pro.runtime.platform import get_memory_limit

    arch = NpuArch.DAV_5101
    l1_size = get_memory_limit(arch, "Mat")
    assert l1_size > 0
    assert get_memory_limit(arch, "Acc") == l1_size
