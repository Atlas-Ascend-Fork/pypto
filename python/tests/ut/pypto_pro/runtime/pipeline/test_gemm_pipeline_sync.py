# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare native and pipeline-generated GEMM synchronization."""

import ast
import re

from pypto_pro.runtime.platform import NpuArch
import pytest
from st.pypto_pro.frontend.auto_pipeline.test_gemm_pipeline import _pipeline_kernel


@pytest.mark.parametrize("preload,splitk", [(0, 0), (1, 0), (2, 0), (2, 32)])
def test_gemm_pipeline_sync_matches_native_expansion(preload, splitk, tmp_path, assert_ir_and_cce):
    from pypto_pro.runtime.jit import _codegen, _parse_target_programs, _prepare_parse_input, _PreparedTargetPrograms

    def source(manual):
        kernel = _pipeline_kernel(preload, splitk=splitk, manual=manual)
        arch = NpuArch.DAV_3510
        output_dir = tmp_path / str(manual)
        definition, build_dir = _prepare_parse_input(kernel, arch, build_dir=str(output_dir))
        programs, declared_directions, required_dynamic_ub_size = _parse_target_programs(kernel, definition, arch=arch)
        prepared = _PreparedTargetPrograms(
            programs=programs,
            build_dir=build_dir,
            declared_directions=declared_directions,
            required_dynamic_ub_size=required_dynamic_ub_size,
            arch=arch,
            source_file=definition._source_file,
            sanitizer=False,
        )
        generated_file = output_dir / "pipeline_generated.py"
        assert prepared.source_file == str(generated_file)
        assert generated_file.is_file()
        cpp = _codegen(prepared).content
        variant = "native" if manual else "sugar"
        assert_ir_and_cce(programs.values(), "\n".join(line.rstrip() for line in cpp.splitlines()),
                          case=f"preload_{preload}_splitk_{splitk}_{variant}")
        sites = [ast.dump(node) for node in ast.walk(definition._func_def)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                 and node.func.attr in ("wait_cross_core", "set_cross_core")]
        return cpp, sites

    (sugar, sugar_sites), (native, native_sites) = source(False), source(True)
    assert sugar_sites == native_sites and sugar_sites  # Includes event-ID selectors and drain.
    calls = r"(wait_intra_block|set_intra_block)\((PIPE_\w+),"
    assert re.findall(calls, sugar) == re.findall(calls, native)
    assert {pipe for _, pipe in re.findall(calls, sugar)} == {"PIPE_MTE1", "PIPE_MTE3"}
