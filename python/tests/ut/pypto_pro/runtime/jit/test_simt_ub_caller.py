# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check dynamic UB launch sizes for the CV and mixed SIMT workloads."""

from importlib import import_module

from pypto_pro.runtime.platform import NpuArch
import pytest
from st.pypto_pro.frontend.simt import test_cv_simt, test_ub_tile_access

jit = import_module("pypto_pro.runtime.jit")


@pytest.mark.parametrize("arch,large_rows,limit_kib", [(NpuArch.DAV_3510, 240, 208), (NpuArch.DAV_9201, 345, 336)])
def test_simt_ub_launch_sizes(arch, large_rows, limit_kib, tmp_path, monkeypatch, assert_golden):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))
    monkeypatch.setattr(jit, "_compile_shared_library", lambda *_args: "unused.so")

    def check_launch(kernel, expected_bytes, case):
        prepared = jit._parse_ir(kernel, arch, build_dir=str(tmp_path))
        cg = jit._codegen(prepared)
        target = jit.get_jit_compile_config().resolve_kernel_target(
            arch, has_cube=cg.has_cube, has_vector=cg.has_vector,
        )
        jit._build_jit_so(cg, arch, clean_up=False, compile_timeout=30, target=target)
        caller = (tmp_path / "call_kernel.cpp").read_text(encoding="utf-8")
        assert_golden(caller, "caller", case=case)
        assert "ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE" in caller
        assert f"pyptoLaunchAttr.value.dynUBufSize = {expected_bytes};" in caller
        assert "aclrtLaunchKernelWithHostArgs(" in caller
        assert "stream, &pyptoLaunchConfig, packedArgs" in caller

    for payload_bytes in (64 * 1024, jit._SIMT_MAX_USER_UB_SIZE[arch]):
        rows = payload_bytes // (test_cv_simt.UB_COLS * 4)
        check_launch(test_cv_simt._cv_ub_access(rows), payload_bytes - 8 * 1024, f"cv_{arch.value}_{rows}")
    check_launch(test_ub_tile_access.make_mixed_large_tile(large_rows), limit_kib * 1024, f"mixed_{arch.value}")
