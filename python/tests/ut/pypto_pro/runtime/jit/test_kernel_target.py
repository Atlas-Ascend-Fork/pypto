# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Keep compiler target selection, emitted launch geometry and debug compilation consistent."""

from dataclasses import dataclass, replace
import importlib
from pathlib import Path
from unittest.mock import MagicMock

from pypto_pro._errors import InvalidArgument, InvalidType, InvalidVal, RuntimeFailure
import pypto_pro.language as pl
from pypto_pro.runtime import compile_config
from pypto_pro.runtime.compile_config import PTO_DEBUG_ROOT, JitCompileConfig, KernelTarget, get_jit_compile_config
from pypto_pro.runtime.platform import NpuArch, normalize_arch
import pytest

jit = importlib.import_module("pypto_pro.runtime.jit")


@pytest.fixture(autouse=True)
def _ascend_home(monkeypatch):
    monkeypatch.setenv("ASCEND_HOME_PATH", "/toolkit")


@pytest.fixture
def future_config():
    """A hypothetical 1:1 architecture (the unconfigured DAV_3003 slot) must coexist with 3510."""
    config = get_jit_compile_config()
    return replace(
        config,
        kernel_targets={
            **config.kernel_targets,
            NpuArch.DAV_3003: {"cube_vec": KernelTarget("test-mixed-1-1", 1, 1, True)},
        },
        memory_arch_flags={**config.memory_arch_flags, NpuArch.DAV_3003: "-DTEST_MEMORY_ARCH"},
    )


@pytest.mark.parametrize("arch,npu_arch,memory", [
    (NpuArch.DAV_3510, "dav-3510", "-DREGISTER_BASE"),
])
@pytest.mark.parametrize("cube,vector,qualifier,cores,kernel_type", [
    (True, False, "__cube__", (1, 0), 0),
    (False, True, "__vector__", (0, 1), 2),
    (True, True, "__mix__(1, 2)", (1, 2), 4),
])
def test_asc_targets_keep_entry_profiling_and_launch_geometry_consistent(
    arch, npu_arch, memory, cube, vector, qualifier, cores, kernel_type,
):
    """ASC needs explicit core qualifiers; inferring from instructions fails for scalar-only probes."""
    config = get_jit_compile_config()
    target = config.resolve_kernel_target(arch, has_cube=cube, has_vector=vector)
    flags = config.build_bisheng_flags(toolkit_home="/toolkit", arch=arch, target=target, enable_print_debug=False)
    caller = jit._generate_caller_cpp(
        [], "kernel.cpp", "probe", target=target,
        global_entry=jit._make_global_entry("probe", [], target=target),
        prof_param_specs=[jit.ParamSpec("out", jit.ParamKind.TENSOR, "int32", [32], pl.Output)],
    )
    assert target.npu_arch == npu_arch
    assert (target.aic_per_block, target.aiv_per_block) == cores
    assert "-xasc" in flags
    assert f"--npu-arch={npu_arch}" in flags
    assert ("-D__ENABLE_VEC_TAIL_TILING_COPY__" in flags) == (cube and vector)
    assert "-xcce" not in flags
    assert "--cce-fatobj-link" not in flags
    assert f"__global__ {qualifier} void probe(" in caller
    assert f"pyptoProfInfo.kernelType = {kernel_type};" in caller
    if cube and vector:
        assert "pyptoProfInfo.blockNums = (blockDim & 0xffffU) | (2U << 16);" in caller
    else:
        assert "pyptoProfInfo.blockNums = blockDim;" in caller
    assert memory in flags
    assert f"ResolveLaunchBlockDim<{cores[0]}, {cores[1]}>" in caller


def test_global_entry_uses_c_linkage_for_a_stable_kernel_symbol():
    """Device entries use C linkage to avoid C++ name mangling."""
    target = get_jit_compile_config().resolve_kernel_target(NpuArch.DAV_3510, has_cube=False, has_vector=True)
    entry = jit._make_global_entry("silu_pypto_kernel", [], target=target)
    assert entry.startswith('extern "C" __global__ __vector__ void silu_pypto_kernel(')


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201])
def test_simt_launcher_bakes_inferred_dynamic_ub_into_generated_caller(arch):
    target = get_jit_compile_config().resolve_kernel_target(arch, has_cube=False, has_vector=True)
    caller = jit._generate_caller_cpp(
        [], "kernel.cpp", "probe", target=target, required_dynamic_ub_size=16 * 1024,
    )
    flags = jit._build_bisheng_flags(
        "/toolkit", arch, target, has_cross_sync=False, enable_print_debug=False,
    )
    assert "uint32_t dynamicUbSize" not in caller
    assert 'call_kernel(uint32_t blockDim, void* stream)' in caller
    assert "probe<<<blockDim, 16384, stream>>>" in caller
    assert "get_required_dynamic_ub_size" not in caller
    assert "-cce-dyn-kernel-stack-size=false" not in flags


@pytest.mark.parametrize("max_threads", [32, 256])
@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201])
def test_simt_kernel_caller_emits_entry_and_launch(monkeypatch, tmp_path, max_threads, arch):
    @pl.jit(mode="simt", max_threads=max_threads)
    def simt_kernel(out: pl.Tensor[[32], pl.DT_FP32], scale: pl.DT_FP32, count: pl.DT_UINT32):
        index = pl.simt.thread_idx().x
        if index < count:
            out[index] = scale

    target = get_jit_compile_config().resolve_kernel_target(arch, has_cube=False, has_vector=True)
    prepared = jit._parse_ir(simt_kernel, arch=arch, build_dir=str(tmp_path))
    cg = jit._codegen(prepared)
    monkeypatch.setattr(jit, "_compile_shared_library", lambda *_args: "unused.so")
    jit._build_jit_so(cg, arch, clean_up=False, compile_timeout=30, target=target)
    caller = (tmp_path / "call_kernel.cpp").read_text()

    assert caller.count("__global__") == 1
    signature = next(line for line in caller.splitlines() if line.startswith('extern "C" __global__'))
    assert f'extern "C" __global__ __launch_bounds__({max_threads}) void simt_kernel(' in signature
    assert "float* out" in signature
    assert "float scale" in signature
    assert "uint32_t count" in signature
    assert "__gm__" not in signature
    assert "simt_kernel_impl(" in caller
    call_kernel_linkage = caller.index('extern "C" int64_t call_kernel(')
    assert caller.index('#include "kernel.cpp"') < caller.index(signature) < call_kernel_linkage
    assert "uint32_t gridX" in caller
    assert "uint32_t threadBlockZ" in caller
    assert "dynUbufSize" not in caller
    assert "dim3(gridX, gridY, gridZ)" in caller
    assert "dim3(threadBlockX, threadBlockY, threadBlockZ)" in caller
    assert "0, stream" in caller
    assert "simt_kernel<<<" in caller
    launch = next(line for line in caller.splitlines() if "simt_kernel<<<" in line)
    assert "static_cast" not in launch
    assert "__builtin_bit_cast" not in launch


def test_architecture_specific_mixed_geometry_is_independent(future_config):
    """A future 1:1 target must not overwrite the 1:2 rule of an existing architecture."""
    target_3510 = future_config.resolve_kernel_target(NpuArch.DAV_3510, has_cube=True, has_vector=True)
    future = future_config.resolve_kernel_target(NpuArch.DAV_3003, has_cube=True, has_vector=True)
    assert (target_3510.aic_per_block, target_3510.aiv_per_block) == (1, 2)
    assert (future.aic_per_block, future.aiv_per_block) == (1, 1)
    assert "__mix__(1, 1)" in jit._make_global_entry("probe", [], target=future)


@pytest.mark.parametrize("cube,vector,qualifier,cores", [
    (True, True, "__mix__(1, 1)", (1, 1)),
    (True, False, "__cube__", (1, 0)),
    (False, True, "__vector__", (0, 1)),
])
def test_9201_target_uses_dav_9201_and_one_to_one_geometry(cube, vector, qualifier, cores, assert_golden):
    config = get_jit_compile_config()
    target = config.resolve_kernel_target(NpuArch.DAV_9201, has_cube=cube, has_vector=vector)
    flags = config.build_bisheng_flags(
        toolkit_home="/toolkit", arch=NpuArch.DAV_9201, target=target, enable_print_debug=False
    )
    caller = jit._generate_caller_cpp([], "kernel.cpp", "probe", target=target)
    entry = jit._make_global_entry("probe", [], target=target)
    assert_golden(caller, "caller")
    assert_golden(entry, "entry")

    assert target.npu_arch == "dav-9201"
    assert (target.aic_per_block, target.aiv_per_block) == cores
    assert f"__global__ {qualifier} void probe(" in entry
    assert f"ResolveLaunchBlockDim<{cores[0]}, {cores[1]}>" in caller
    assert "--npu-arch=dav-9201" in flags
    assert "-DREGISTER_BASE" in flags
    assert config.build_llvm_args(NpuArch.DAV_9201) == config.build_llvm_args(NpuArch.DAV_3510)


def test_missing_architecture_is_not_assumed_to_use_3510_geometry():
    """Unknown arch names are rejected at the parse boundary; unconfigured members fail loudly."""
    with pytest.raises(InvalidVal, match="unknown arch.*a7"):
        normalize_arch("a7")
    with pytest.raises(InvalidVal, match="does not define kernel_targets"):
        get_jit_compile_config().resolve_kernel_target(NpuArch.DAV_3113, has_cube=True, has_vector=True)


def test_missing_kernel_mode_is_not_replaced_with_mixed_target(future_config):
    """A missing single-engine compiler target cannot safely use a mixed binary's launch ABI."""
    with pytest.raises(InvalidVal, match=r"kernel_targets.3003.cube"):
        future_config.resolve_kernel_target(NpuArch.DAV_3003, has_cube=True, has_vector=False)


def test_empty_kernel_is_rejected_before_selecting_flags():
    """The old default arch variant could hide a kernel with neither execution engine."""
    with pytest.raises(RuntimeFailure, match="add a target section"):
        get_jit_compile_config().resolve_kernel_target(NpuArch.DAV_3510, has_cube=False, has_vector=False)


@pytest.mark.parametrize("cube,vector,missing", [(True, False, "vector"), (False, True, "cube")])
def test_cross_sync_still_requires_both_engines(cube, vector, missing):
    """Switching flag generation to a descriptor must retain the incomplete-sync diagnostic."""
    target = get_jit_compile_config().resolve_kernel_target(NpuArch.DAV_3510, has_cube=cube, has_vector=vector)
    with pytest.raises(ValueError, match=f"{missing} code is missing"):
        jit._build_bisheng_flags("/toolkit", NpuArch.DAV_3510, target, has_cross_sync=True, enable_print_debug=False)


@pytest.mark.parametrize("arch,cores", [(NpuArch.DAV_3510, (1, 2)), (NpuArch.DAV_3003, (1, 1))])
def test_shared_library_and_caller_use_the_same_resolved_target(monkeypatch, tmp_path, future_config, arch, cores):
    """Capture a real build command and caller; independently resolving either half would permit ABI drift."""
    target = future_config.resolve_kernel_target(arch, has_cube=True, has_vector=True)
    monkeypatch.setattr(jit, "get_jit_compile_config", lambda: future_config)
    monkeypatch.setattr(
        JitCompileConfig, "resolve_kernel_target", MagicMock(side_effect=AssertionError("Already resolved")),
    )
    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", "/toolkit")
    monkeypatch.setenv("ASCEND_HOME_PATH", "/toolkit")
    monkeypatch.setattr(jit.shutil, "which", lambda _: "/toolkit/bin/bisheng")
    captured = []

    def compile_stub(_bisheng, flags, build_arch, paths, _links, _timeout, output_path):
        captured.append((flags, build_arch, Path(paths.final_kernel).read_text()))
        Path(output_path).write_bytes(b"compiled test library")
        return True

    monkeypatch.setattr(jit, "_run_bisheng", compile_stub)
    cg = jit.CodegenResult(
        build_dir=str(tmp_path), content="", kernel_name="probe",
        bisheng_cross_sync=True, needs_print_debug=True,
        has_cube=True, has_vector=True, required_dynamic_ub_size=16 * 1024,
    )
    library = jit._build_jit_so(cg, arch, clean_up=False, compile_timeout=30, target=target)
    assert Path(library).read_bytes() == b"compiled test library"
    assert len(captured) == 1
    flags, build_arch, caller = captured[0]
    assert build_arch == arch
    assert f"--npu-arch={target.npu_arch}" in flags
    assert "-xasc" in flags
    assert "--cce-enable-print" not in flags
    assert f"-I{PTO_DEBUG_ROOT}" in flags
    assert f"-I{PTO_DEBUG_ROOT}/include" in flags
    assert "/toolkit/asc" not in flags
    assert f"ResolveLaunchBlockDim<{cores[0]}, {cores[1]}>" in caller
    assert "-cce-dyn-kernel-stack-size=false" not in flags
    assert "probe<<<blockDim, 16384, stream>>>" in caller


def test_sk_switches_live_in_the_shared_flag_builders():
    """SK defines and asc-devkit include roots come from the centralized helpers."""
    target = get_jit_compile_config().resolve_kernel_target(NpuArch.DAV_3510, has_cube=False, has_vector=True)

    def flags(sk_cap=None):
        return jit._build_bisheng_flags(
            "/toolkit", NpuArch.DAV_3510, target,
            has_cross_sync=False, enable_print_debug=False,
            sk_cap=sk_cap,
        )

    assert "-D__PYPTO_SK_BLOCK__" not in flags()
    assert "-D__PYPTO_SK_BLOCK__" in flags(0)
    assert "-D__PYPTO_SK_BLOCK__" in flags(4)
    assert "-D__ASCENDC_SUPERKERNEL_EARLY_START_V3" not in flags(0)
    assert "-D__ASCENDC_SUPERKERNEL_EARLY_START_V3" not in flags(4)
    assert "-D__ASCENDC_SUPERKERNEL_EARLY_START_V3" in flags(3)
    assert "-cce-aicore-merge-function=false" not in flags()
    assert "-cce-aicore-merge-function=false" in flags(0)
    assert "-cce-aicore-merge-function=false" in flags(4)

    for sk_cap in (None, 0, 4):
        combined = flags(sk_cap)
        assert "-I/toolkit/compiler/asc" in combined
        assert "-I/toolkit/compiler/asc/include" in combined


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201])
def test_simt_frontend_flag_is_only_added_for_simt_kernels(arch):
    """SIMT code (threadIdx/blockDim/__launch_bounds__) needs bisheng's SIMT frontend."""
    target = get_jit_compile_config().resolve_kernel_target(arch, has_cube=False, has_vector=True)

    def flags(enable_simt):
        return jit._build_bisheng_flags(
            "/toolkit", arch, target,
            has_cross_sync=False, enable_print_debug=False, enable_simt=enable_simt,
        )

    assert "--enable-simt" in flags(True)
    assert "--enable-simt" not in flags(False)


@pytest.mark.parametrize("sk_cap", [None, 3])
def test_shared_library_forwards_ascendc_dependencies(monkeypatch, tmp_path, sk_cap):
    """Ordinary and SK build commands must resolve the emitted AscendC interfaces."""
    target = get_jit_compile_config().resolve_kernel_target(NpuArch.DAV_3510, has_cube=True, has_vector=True)
    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", "/toolkit")
    monkeypatch.setenv("ASCEND_HOME_PATH", "/toolkit")
    monkeypatch.setattr(jit.shutil, "which", lambda _: "/toolkit/bin/bisheng")
    captured = []

    def compile_stub(_bisheng, flags, _arch, paths, _links, _timeout, output_path):
        captured.append(flags)
        Path(output_path).write_bytes(b"compiled test library")
        return True

    monkeypatch.setattr(jit, "_run_bisheng", compile_stub)
    cg = jit.CodegenResult(
        build_dir=str(tmp_path), content="", kernel_name="probe",
        bisheng_cross_sync=False, needs_print_debug=False,
        has_cube=True, has_vector=True,
    )
    jit._build_jit_so(cg, NpuArch.DAV_3510, clean_up=False, compile_timeout=30,
                      target=target, sk_cap=sk_cap)
    flags = captured[0]
    assert ("-D__PYPTO_SK_BLOCK__" in flags) == (sk_cap is not None)
    assert ("-D__ASCENDC_SUPERKERNEL_EARLY_START_V3" in flags) == (sk_cap is not None)
    assert "-I/toolkit/compiler/asc" in flags
    assert "-I/toolkit/compiler/asc/include" in flags


def test_debug_codegen_uses_vendored_pto_debug_entrypoints(tmp_path):
    content = 'pypto::aicore::printf("value=%d\\n", value);'
    assert jit._detect_print_debug_from_cpp(content)
    assert jit._detect_print_debug_from_cpp("PYPTO_DUMP_TENSOR(pypto::aicore::DumpLayout::NZ, data, 1, view);")
    assert jit._detect_print_debug_from_cpp(
        "PYPTO_DUMP_TILE_WINDOW(pypto::aicore::DumpLayout::NZ, tile, 1, 0, 0, 16, 16);"
    )

    result = jit.CodegenResult(
        build_dir=str(tmp_path),
        content=content,
        kernel_name="probe",
        bisheng_cross_sync=False,
        needs_print_debug=True,
        has_cube=False,
        has_vector=True,
    )
    result = jit._add_kernel_header(result)
    assert "#define __ENABLE_PTO_PRINTF__ 1" in result.content
    assert "#include <pypto_dump.h>" not in result.content
    assert "__ENABLE_ASC_PRINTF__" not in result.content


def test_icache_preload_codegen_includes_ascendc_cache_interface(tmp_path):
    result = jit.CodegenResult(
        build_dir=str(tmp_path), content="AscendC::ICachePreLoad(2);", kernel_name="probe",
        bisheng_cross_sync=False, needs_print_debug=False,
        has_cube=False, has_vector=True,
    )
    result = jit._add_kernel_header(result)
    golden = Path(__file__).with_suffix(".pypto.cce").read_text(encoding="utf-8")
    assert result.content.rstrip("\n") == golden.rstrip("\n")


@pytest.mark.parametrize("call,needs_ascendc", [
    ("AscendC::SyncAll();", True),
    ("AscendC::SyncAll<false>();", True),
    ("SYNCALL<SyncCoreType::AICOnly>();", False),
])
def test_sync_all_codegen_includes_its_interface_without_sk_prelude(tmp_path, call, needs_ascendc):
    result = jit.CodegenResult(
        build_dir=str(tmp_path), content=call, kernel_name="probe",
        bisheng_cross_sync=True, needs_print_debug=False,
        has_cube=False, has_vector=True,
    )
    source = jit._add_kernel_header(result).content
    include = "#include <basic_api/kernel_operator_block_sync_intf.h>"
    assert (include in source) == needs_ascendc
    if needs_ascendc:
        assert source.index(include) < source.index(call)


@pytest.mark.parametrize("tiling_mode, error", [(True, InvalidType), ("unknown", InvalidArgument)])
def test_invalid_tiling_mode_rejected_at_decoration(tiling_mode, error):
    with pytest.raises(error, match="tiling_mode"):
        pl.jit(tiling_mode=tiling_mode)


@pytest.mark.parametrize("tiling_mode", ["local_copy", "direct_read"])
def test_tiling_mode_without_tiling_parameter(monkeypatch, tmp_path, tiling_mode):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")

    @pl.jit(tiling_mode=tiling_mode, auto_mutex=False)
    def kernel(out: pl.Tensor[[1], pl.DT_INT64], tiling: pl.DT_INT64):
        with pl.section_vector():
            out[0] = tiling

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    result = jit._codegen(prepared)
    assert not result.tiling_headers
    assert "GET_TILING_DATA_WITH_STRUCT" not in result.content
    assert "pypto_tiling_copy.h" not in result.content


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201])
def test_default_tiling_mode_preserves_copy_codegen(monkeypatch, tmp_path, arch):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", str(arch))

    @dataclass
    class Tiling:
        total: int

    def read_total(layout):
        return layout.total

    def kernel(out: pl.Tensor[[2], pl.DT_INT64], tiling: Tiling):
        with pl.section_cube():
            out[0] = tiling.total
        with pl.section_vector():
            out[1] = read_total(tiling)

    def generate(decorated):
        return jit._codegen(jit._parse_ir(decorated, arch, build_dir=str(tmp_path)))

    default = generate(pl.jit(auto_mutex=False)(kernel))
    assert "Tiling tiling_0 = tiling_0_constant;" in default.content
    assert "pypto::tiling::LoadCube(" in default.content
    assert "pypto::tiling::LoadVector(" in default.content
    assert "tiling_0.total" in default.content
    for mode in (None, "local_copy"):
        result = generate(pl.jit(auto_mutex=False, tiling_mode=mode)(kernel))
        assert result.content == default.content
        assert result.entry_params == default.entry_params
        assert result.tiling_headers == default.tiling_headers


@pytest.mark.parametrize("tiling_mode", ["local_copy", "direct_read"])
def test_mixed_kernel_initializes_tiling_on_both_targets(monkeypatch, tmp_path, tiling_mode):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")

    @dataclass
    class Tiling:
        total: int

    @pl.jit(tiling_mode=tiling_mode, auto_mutex=False)
    def kernel(out: pl.Tensor[[2], pl.DT_INT64], layout: Tiling):
        with pl.section_cube():
            out[0] = 1
        with pl.section_vector():
            out[1] = layout.total

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    for program in prepared.programs.values():
        assert "tiling_mode" not in jit.ir.get_attributes(jit._get_kernel_ir_function(program))
    source = jit._codegen(prepared).content
    if tiling_mode == "local_copy":
        assert "pypto::tiling::LoadCube(" in source
        assert "pypto::tiling::LoadVector(" in source
    else:
        assert source.count("reinterpret_cast<const __gm__ Tiling*>") == 2


def test_compilation_preserves_target_for_cached_launch_and_debug(monkeypatch, tmp_path):
    """The compiled object must retain the exact descriptor selected when its binary was built."""
    config = get_jit_compile_config()
    resolve = MagicMock(wraps=config.resolve_kernel_target)
    config_proxy = MagicMock()
    config_proxy.resolve_kernel_target = resolve
    monkeypatch.setattr(jit, "get_jit_compile_config", lambda: config_proxy)
    monkeypatch.setattr(jit, "_setup_arch_env", lambda arch: arch)
    cg = jit.CodegenResult(
        build_dir=str(tmp_path), content="", kernel_name="probe",
        bisheng_cross_sync=False, needs_print_debug=False,
        has_cube=True, has_vector=True,
    )
    monkeypatch.setattr(jit, "_codegen", lambda *_args, **_kwargs: cg)
    build = MagicMock(return_value="/tmp/test-kernel.so")
    monkeypatch.setattr(jit, "_build_jit_so", build)
    kernel = jit._TileJitKernel(lambda: None, arch=NpuArch.DAV_3510, compile_timeout=30)
    monkeypatch.setattr(jit, "_parse_ir", lambda *_args, **_kwargs: None)
    compiled = kernel._compile_variant(None, jit._NO_SPEC, kernel._bind_static_shapes(None))
    resolve.assert_called_once_with(NpuArch.DAV_3510, has_cube=True, has_vector=True)
    assert compiled.target is build.call_args.kwargs["target"]
    assert compiled.target is config.kernel_targets[NpuArch.DAV_3510]["cube_vec"]


def test_debug_command_reuses_compiled_target_without_resolving(monkeypatch, tmp_path):
    """Exception-dump setup runs before launches; it must reuse metadata rather than infer core geometry again."""
    dump = importlib.import_module("pypto_pro.runtime.exception_dump")
    (tmp_path / "call_kernel.cpp").write_text("")
    monkeypatch.setenv("ASCEND_WORK_PATH", str(tmp_path))
    monkeypatch.setenv("ASCEND_HOME_PATH", "/toolkit")
    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", "/toolkit")
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")
    monkeypatch.setattr(dump.shutil, "which", lambda _: "/toolkit/bin/bisheng")
    monkeypatch.setattr(
        JitCompileConfig, "resolve_kernel_target", MagicMock(side_effect=AssertionError("Already resolved")),
    )
    target = KernelTarget("test-compiled-target", 1, 1, True)
    compiled = jit.CompiledKernel(
        lib_path="/tmp/test-kernel.so", param_specs=[],
        kernel_name="probe", build_dir=str(tmp_path), target=target, sk_cap=3,
    )
    command = dump._build_debug_compile_cmd(compiled)
    assert "--npu-arch=test-compiled-target" in command
    assert "--npu-arch=dav-3510" not in command
    # The dump rebuild must replay the SK switches from the same centralized builders.
    assert "-D__PYPTO_SK_BLOCK__" in command
    assert "-D__ASCENDC_SUPERKERNEL_EARLY_START_V3" in command
    assert "-I/toolkit/compiler/asc" in command


# Tensor payloads carry the dump library's DT_* code (not aclDataType); HF8 and the FP4
# pair are exactly the entries whose DT code differs from the aclDataType one.
@pytest.mark.parametrize(
    "dtype, dump_dtype, element_bits",
    [(pl.DT_FP16, 2, 16), (pl.DT_HF8, 33, 8), (pl.DT_FP4E2M1, 39, 4), (pl.DT_FP4E1M2, 40, 4)],
)
def test_dump_schema_records_dynamic_slots_and_pointer_sizes(monkeypatch, tmp_path, dtype, dump_dtype, element_bits):
    dump = importlib.import_module("pypto_pro.runtime.exception_dump")
    lib = MagicMock()
    lib.pro_register_dump_schema.return_value = 0
    monkeypatch.setattr(dump, "register_callback", lambda: True)
    monkeypatch.setattr(dump, "_ensure_lib", lambda: lib)
    monkeypatch.setattr(dump, "_build_debug_compile_cmd", lambda _compiled: "debug-cmd")
    specs = [
        jit.ParamSpec("input", jit.ParamKind.TENSOR, dtype, ["M", 16], pl.Input),
        jit.ParamSpec("scale", jit.ParamKind.SCALAR, pl.DT_INT64, None),
        jit.ParamSpec("workspace", jit.ParamKind.PTR, pl.DT_UINT8, None),
        jit.ParamSpec("tiling", jit.ParamKind.TILING, None, None),
    ]
    compiled = jit.CompiledKernel(
        lib_path="/tmp/kernel.so", param_specs=specs, kernel_name="schema_kernel", build_dir=str(tmp_path)
    )

    assert dump.prepare_dump_schema(compiled) == (2, 3)
    call = lib.pro_register_dump_schema.call_args.args
    assert call[0] == b"schema_kernel"
    assert call[1] == 4
    assert list(call[2]) == [
        jit.ParamKind.TENSOR.value, jit.ParamKind.SCALAR.value, jit.ParamKind.PTR.value, jit.ParamKind.TILING.value
    ]
    assert list(call[4]) == [dump_dtype, 9, 4, 4]   # tensor: DT code; scalar: acl code
    assert list(call[5]) == [element_bits, 64, 8, 8]
    assert list(call[8]) == [2, 0, 0, 0]
    assert list(call[10])[:2] == [len(specs), -1]
    assert call[11] == b"debug-cmd"

    lib.pro_set_dump_runtime_info.return_value = 0
    dump.set_dump_runtime_info(compiled, 2, 0, 8, (64, 128))
    runtime_call = lib.pro_set_dump_runtime_info.call_args.args
    assert runtime_call[:5] == (b"schema_kernel", 2, 0, 8, 2)
    assert list(runtime_call[5]) == [64, 128]


@pytest.mark.parametrize("shape", [[0], [-1], [1] * 9])
def test_dump_schema_rejects_invalid_tensor_shape(monkeypatch, tmp_path, shape):
    dump = importlib.import_module("pypto_pro.runtime.exception_dump")
    lib = MagicMock()
    monkeypatch.setattr(dump, "register_callback", lambda: True)
    monkeypatch.setattr(dump, "_ensure_lib", lambda: lib)
    compiled = jit.CompiledKernel(
        lib_path="/tmp/kernel.so",
        param_specs=[jit.ParamSpec("input", jit.ParamKind.TENSOR, pl.DT_FP16, shape)],
        kernel_name="invalid_shape_kernel",
        build_dir=str(tmp_path),
    )

    assert dump.prepare_dump_schema(compiled) is None
    lib.pro_register_dump_schema.assert_not_called()


def test_dump_schema_rejects_unmappable_dtype(monkeypatch, tmp_path):
    dump = importlib.import_module("pypto_pro.runtime.exception_dump")
    lib = MagicMock()
    monkeypatch.setattr(dump, "register_callback", lambda: True)
    monkeypatch.setattr(dump, "_ensure_lib", lambda: lib)
    monkeypatch.setattr(dump, "_unsupported_dump_dtype_reported", set())
    compiled = jit.CompiledKernel(
        lib_path="/tmp/kernel.so",
        # UINT4 has no DT_* code, so a tensor of this dtype cannot be dumped.
        param_specs=[jit.ParamSpec("input", jit.ParamKind.TENSOR, pl.DT_UINT4, [16])],
        kernel_name="unmappable_dtype_kernel",
        build_dir=str(tmp_path),
    )

    assert dump.prepare_dump_schema(compiled) is None
    lib.pro_register_dump_schema.assert_not_called()


def test_dump_schema_unavailable_or_native_registration_fails(monkeypatch, tmp_path):
    dump = importlib.import_module("pypto_pro.runtime.exception_dump")
    lib = MagicMock()
    monkeypatch.setattr(dump, "_active_dump_schemas", {})
    monkeypatch.setattr(dump, "_ensure_lib", lambda: lib)
    monkeypatch.setattr(dump, "_build_debug_compile_cmd", lambda _compiled: "")
    compiled = jit.CompiledKernel(
        lib_path="/tmp/kernel.so", param_specs=[], kernel_name="unavailable_kernel", build_dir=str(tmp_path)
    )

    compiled.build_dir = str(tmp_path / "missing")
    assert dump.prepare_dump_schema(compiled) is None
    compiled.build_dir = str(tmp_path)
    monkeypatch.setattr(dump, "register_callback", lambda: False)
    assert dump.prepare_dump_schema(compiled) is None
    monkeypatch.setattr(dump, "register_callback", lambda: True)
    lib.pro_register_dump_schema.return_value = 1
    assert dump.prepare_dump_schema(compiled) is None
    assert "unavailable_kernel" not in dump._active_dump_schemas


def test_dump_schema_switches_between_same_named_compiled_kernels(monkeypatch, tmp_path):
    dump = importlib.import_module("pypto_pro.runtime.exception_dump")
    lib = MagicMock()
    lib.pro_register_dump_schema.return_value = 0
    lib.pro_set_dump_runtime_info.return_value = 0
    monkeypatch.setattr(dump, "_active_dump_schemas", {})
    monkeypatch.setattr(dump, "register_callback", lambda: True)
    monkeypatch.setattr(dump, "_ensure_lib", lambda: lib)
    monkeypatch.setattr(dump, "_build_debug_compile_cmd", lambda _compiled: "debug-cmd")
    first = jit.CompiledKernel(
        lib_path="/tmp/first.so", param_specs=[jit.ParamSpec("input", jit.ParamKind.TENSOR, pl.DT_FP16, [16])],
        kernel_name="shared_kernel", build_dir=str(tmp_path),
    )
    second = jit.CompiledKernel(
        lib_path="/tmp/second.so", param_specs=[jit.ParamSpec("input", jit.ParamKind.TENSOR, pl.DT_FP16, [32])],
        kernel_name="shared_kernel", build_dir=str(tmp_path),
    )

    assert dump.prepare_dump_schema(first) == ()
    dump.sync_dump_runtime_info(first, 0, 0, 8, ())
    assert dump.prepare_dump_schema(second) == ()
    dump.sync_dump_runtime_info(second, 0, 0, 16, ())
    dump.sync_dump_runtime_info(first, 0, 0, 8, ())
    dump.sync_dump_runtime_info(first, 0, 0, 8, ())

    assert lib.pro_register_dump_schema.call_count == 3
    assert [list(call.args[9])[0] for call in lib.pro_register_dump_schema.call_args_list] == [16, 32, 16]
    assert [call.args[3] for call in lib.pro_set_dump_runtime_info.call_args_list] == [8, 16, 8]


@pytest.mark.parametrize("failure", ["registration", "runtime_update"])
def test_dump_schema_failure_discards_stale_variant(monkeypatch, tmp_path, failure):
    dump = importlib.import_module("pypto_pro.runtime.exception_dump")
    lib = MagicMock()
    lib.pro_register_dump_schema.return_value = 0
    lib.pro_set_dump_runtime_info.return_value = 0
    lib.pro_unregister_dump_schema.return_value = 0
    monkeypatch.setattr(dump, "_active_dump_schemas", {})
    monkeypatch.setattr(dump, "register_callback", lambda: True)
    monkeypatch.setattr(dump, "_ensure_lib", lambda: lib)
    monkeypatch.setattr(dump, "_build_debug_compile_cmd", lambda _compiled: "debug-cmd")
    first = jit.CompiledKernel(
        lib_path="/tmp/first.so", param_specs=[], kernel_name="shared_kernel", build_dir=str(tmp_path)
    )
    second = jit.CompiledKernel(
        lib_path="/tmp/second.so", param_specs=[], kernel_name="shared_kernel", build_dir=str(tmp_path)
    )
    assert dump.prepare_dump_schema(first) == ()

    if failure == "registration":
        lib.pro_register_dump_schema.return_value = 1
    else:
        lib.pro_set_dump_runtime_info.return_value = 1
    assert dump.sync_dump_runtime_info(second, 0, 0, 8, ()) is False

    lib.pro_unregister_dump_schema.assert_called_once_with(b"shared_kernel")
    assert "shared_kernel" not in dump._active_dump_schemas


def test_l5101_llvm_args_drop_unsupported_stack_options():
    """dav-l510 rejects -cce-aicore-stack-size, and the function-level size cannot exceed it."""
    config = get_jit_compile_config()
    l5101_args = config.build_llvm_args(NpuArch.DAV_5101)
    assert "-cce-aicore-stack-size=0x8000" not in l5101_args
    assert "-cce-aicore-function-stack-size=0x8000" not in l5101_args
    # Dropping the stack pair must not drop the rest of the shared option set.
    assert "-cce-aicore-addr-transform" in l5101_args
    assert "--cce-auto-sync=off" in l5101_args
    for arch in (NpuArch.DAV_9201, NpuArch.DAV_3510):
        assert "-cce-aicore-stack-size=0x8000" in config.build_llvm_args(arch)


def test_l5101_profile_does_not_force_include_kernel_operator_header():
    """The lite profile has no AscendC include path, so force-including the header cannot work."""
    config = get_jit_compile_config()
    target = config.resolve_kernel_target(NpuArch.DAV_5101, has_cube=True, has_vector=True)
    flags = config.build_bisheng_flags(
        toolkit_home="/toolkit", arch=NpuArch.DAV_5101, target=target, enable_print_debug=False,
    )
    assert "kernel_operator.h" not in config.build_llvm_args(NpuArch.DAV_5101)
    assert "-I/toolkit/include" not in flags
    assert "-isystem" in flags


def test_kirin9050_uses_cce_driver_flags_instead_of_asc():
    """DAV_5101 drives the legacy CCE driver, dropping ASC's -xasc and --npu-arch switches."""
    config = get_jit_compile_config()
    assert config.kernel_targets[NpuArch.DAV_5101] == {
        "cube_vec": KernelTarget("dav-l510", 1, 1, True),
        "cube": KernelTarget("dav-l510", 1, 0, False),
        "vec": KernelTarget("dav-l510", 0, 1, False),
    }
    assert config.memory_arch_flags[NpuArch.DAV_5101] == "-DREGISTER_BASE"
    target = config.resolve_kernel_target(NpuArch.DAV_5101, has_cube=True, has_vector=True)
    flags = config.build_bisheng_flags(
        toolkit_home="/toolkit", arch=NpuArch.DAV_5101, target=target, enable_print_debug=False,
    )
    assert "-x" in flags
    assert "cce" in flags
    assert "--cce-aicore-arch=dav-l510" in flags
    assert "-D__LITE_NPU" in flags
    assert "-DREGISTER_BASE" in flags
    assert "--cce-aicore-only" in flags
    assert "--cce-long-call=true" in flags
    assert "-fno-jump-tables" in flags
    assert "-fPIC" in flags
    assert "-shared" in flags
    assert "-O3" in flags
    assert "-std=c++17" in flags
    # pto-isa headers warn under -Werror on the lite toolchain; -isystem keeps those
    # diagnostics out of our -Werror verdict without disabling it for generated code.
    assert flags[flags.index("-isystem") + 1] == "/toolkit/include"
    assert "-I/toolkit/include" not in flags
    assert "-xasc" not in flags
    assert not any(flag.startswith("--npu-arch=") for flag in flags)
    a5_target = config.resolve_kernel_target(NpuArch.DAV_3510, has_cube=True, has_vector=True)
    a5_flags = config.build_bisheng_flags(
        toolkit_home="/toolkit", arch=NpuArch.DAV_3510, target=a5_target, enable_print_debug=False,
    )
    assert "-xasc" in a5_flags
    assert "--npu-arch=dav-3510" in a5_flags


@pytest.mark.parametrize("arch, expected", [
    (NpuArch.DAV_3510, "dav-3510"),
    (NpuArch.DAV_9201, "dav-9201"),
    (NpuArch.DAV_5101, "dav-l510"),
])
def test_kernel_variants_use_default_or_overridden_arch(arch, expected):
    variants = get_jit_compile_config().kernel_targets[arch]
    assert {target.npu_arch for target in variants.values()} == {expected}


def test_unrelated_arch_property_keeps_default_compiler_name(monkeypatch):
    monkeypatch.setattr(compile_config.pypto_impl, "GetNpuArchSpec", lambda arch: {"max_blocks": 8})
    variants = compile_config._kernel_targets(NpuArch.DAV_9201, mixed_aiv=1)
    assert variants["cube_vec"].npu_arch == "dav-9201"


def test_kernel_targets_with_older_ascend_bindings(monkeypatch):
    monkeypatch.delattr(compile_config.pypto_impl, "GetNpuArchSpec")
    for arch, mixed_aiv in ((NpuArch.DAV_3510, 2), (NpuArch.DAV_9201, 1)):
        variants = compile_config._kernel_targets(arch, mixed_aiv=mixed_aiv)
        assert variants["cube_vec"] == KernelTarget(f"dav-{arch}", 1, mixed_aiv, True)


def test_custom_compile_profile_preserves_runtime_includes(future_config):
    arch = NpuArch.DAV_3003
    config = replace(future_config, arch_compile_profile={arch: ("-O2",)})
    flags = config.build_bisheng_flags(
        toolkit_home="/toolkit", arch=arch, target=config.kernel_targets[arch]["cube_vec"], enable_print_debug=False,
    )
    assert "-I/toolkit/include" in flags
    assert "-isystem" not in flags


def test_system_include_preserves_distinct_runtime_path(monkeypatch):
    monkeypatch.setenv("ASCEND_HOME_PATH", "/runtime")
    config = get_jit_compile_config()
    arch = NpuArch.DAV_5101
    flags = config.build_bisheng_flags(
        toolkit_home="/toolkit", arch=arch, target=config.kernel_targets[arch]["cube_vec"], enable_print_debug=False,
    )
    assert flags[flags.index("-isystem") + 1] == "/toolkit/include"
    assert "-I/runtime/include" in flags


def test_unified_core_preserves_section_order(monkeypatch, tmp_path):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Tensor[[3], pl.DT_INT64]):
        with pl.section_vector():
            out[0] = 101
        with pl.section_cube():
            out[1] = 202
        with pl.section_vector():
            out[2] = 303

    prepared = jit._parse_ir(kernel, NpuArch.DAV_5101, build_dir=str(tmp_path))
    assert list(prepared.programs) == [jit.ir.SectionKind.Cube]
    source = jit._codegen(prepared).content
    assert source.index("101") < source.index("202") < source.index("303")
    assert "#if defined(__DAV_CUBE__)" not in source
    assert "#if defined(__DAV_VEC__)" not in source
    assert source.count("::kernel_impl_cube(") == 1


def test_unified_core_vector_only_entry(monkeypatch, tmp_path):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")

    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Tensor[[1], pl.DT_INT64]):
        with pl.section_vector():
            out[0] = 123

    prepared = jit._parse_ir(kernel, NpuArch.DAV_5101, build_dir=str(tmp_path))
    source = jit._codegen(prepared).content
    assert "123" in source
    assert "_impl_vector(" not in source
    assert "::kernel_impl_cube(" in source


def test_unified_sync_follows_parse_target(monkeypatch, tmp_path):
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "3510")

    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Tensor[[1], pl.DT_INT64]):
        with pl.section_cube():
            pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE3, event_id=0)
            pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE3, event_id=0)
            out[0] = 1

    prepared = jit._parse_ir(kernel, NpuArch.DAV_5101, build_dir=str(tmp_path))
    source = jit._codegen(prepared).content
    assert "set_flag(PIPE_M, PIPE_MTE3, (event_t)0);" in source
    assert "wait_flag(PIPE_M, PIPE_MTE3, (event_t)0);" in source
    with pytest.raises(jit.NotSupported, match="unsupported synchronization path on AIC"):
        jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))


@pytest.mark.parametrize("src, dst", [
    (pl.PipeType.MTE1, pl.PipeType.MTE2),
    (pl.PipeType.MTE1, pl.PipeType.MTE3),
    (pl.PipeType.FIX, pl.PipeType.MTE1),
])
def test_unified_core_keeps_cube_sync_paths(src, dst, tmp_path):
    @pl.jit(auto_mutex=False)
    def kernel(out: pl.Tensor[[1], pl.DT_INT64]):
        with pl.section_cube():
            pl.system.sync_src(set_pipe=src, wait_pipe=dst, event_id=0)
            pl.system.sync_dst(set_pipe=src, wait_pipe=dst, event_id=0)
            out[0] = 1

    prepared = jit._parse_ir(kernel, NpuArch.DAV_5101, build_dir=str(tmp_path))
    source = jit._codegen(prepared).content
    for op in ("set_flag", "wait_flag"):
        assert f"{op}(PIPE_{src.name}, PIPE_{dst.name}, (event_t)0);" in source
