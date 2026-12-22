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

"""Backend-specific compile configuration for PyPTO Pro JIT."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import os
from typing import TYPE_CHECKING

from pypto import _loader, pypto_impl

from .._errors import InvalidArgument, InvalidVal, NotSupported, RuntimeFailure
from .kirin import compile_config as kirin
from .platform import NpuArch

if TYPE_CHECKING:
    # jit imports this module, so the enum is only referenced for type checking here.
    from .jit import SkCap

CCE_BACKEND = "cce"
PTO_DEBUG_ROOT = os.path.join(os.path.dirname(_loader.__file__), "lib", "include", "tilefwk", "pto_debug")


def _ascend_home_path() -> str:
    path = os.environ.get("ASCEND_HOME_PATH")
    if not path:
        raise RuntimeFailure("ASCEND_HOME_PATH is not set")
    return path


@dataclass(frozen=True)
class KernelTarget:
    """Compiler target and its AIC/AIV participants per logical launch block.

    Core counts describe the emitted binary's ABI. Keeping them with the compiler
    target allows different architectures to use different mixed-core ratios,
    independently of the device or stream's currently available resources.
    """

    npu_arch: str
    aic_per_block: int
    aiv_per_block: int
    fat_object: bool

    @property
    def entry_qualifier(self) -> str:
        """Declare the binary's engines explicitly, including scalar-only kernels."""
        if self.aic_per_block and self.aiv_per_block:
            return f"__mix__({self.aic_per_block}, {self.aiv_per_block})"
        return "__cube__" if self.aic_per_block else "__vector__"

    @property
    def profiler_kernel_type(self) -> int:
        """CANN task types: AI_CORE=0, AI_VECTOR_CORE=2, MIX_AIC=4."""
        if self.aic_per_block and self.aiv_per_block:
            return 4
        return 0 if self.aic_per_block else 2


@dataclass(frozen=True)
class JitCompileConfig:
    """Compile settings owned by one PyPTO Pro JIT backend."""

    backend: str
    kernel_targets: Mapping[NpuArch, Mapping[str, KernelTarget]]
    memory_arch_flags: Mapping[NpuArch, str]
    arch_flags: tuple[str, ...]
    fatobj_flags: tuple[str, ...]
    common_flags: tuple[str, ...]
    print_debug_flags: tuple[str, ...]
    llvm_common_args: tuple[str, ...]
    llvm_arch_args: Mapping[NpuArch, tuple[str, ...]]
    runtime_include_dirs: tuple[str, ...]
    link_dirs: tuple[str, ...]
    link_libraries: tuple[str, ...]
    # Optional replacements keep existing backend configurations compatible.
    arch_compile_profile: Mapping[NpuArch, tuple[str, ...]] = field(default_factory=dict)
    llvm_common_args_by_arch: Mapping[NpuArch, tuple[str, ...]] = field(default_factory=dict)
    system_include_dirs_by_arch: Mapping[NpuArch, tuple[str, ...]] = field(default_factory=dict)

    @staticmethod
    def _format_values(values: tuple[str, ...], variables: Mapping[str, str]) -> list[str]:
        try:
            return [value.format(**variables) for value in values]
        except KeyError as exc:
            raise InvalidArgument(f"JIT compile config references unknown variable '{exc.args[0]}'") from exc

    def build_bisheng_flags(
        self,
        *,
        toolkit_home: str,
        arch: NpuArch,
        target: KernelTarget,
        enable_print_debug: bool,
        enable_simt: bool = False,
        sk_cap: SkCap | None = None,
    ) -> list[str]:
        """Build the complete bisheng flag list."""
        ascend_home_path = _ascend_home_path()
        variables = {
            "toolkit_home": toolkit_home,
            "mem_arch": self._memory_arch_flag(arch),
            "npu_arch": target.npu_arch,
        }
        profile = self.arch_compile_profile.get(arch)
        common = self._format_values(self.common_flags if profile is None else profile, variables)
        if arch == NpuArch.DAV_3510 and (target.aic_per_block, target.aiv_per_block) == (1, 2):
            common.append("-D__ENABLE_VEC_TAIL_TILING_COPY__")
        if enable_print_debug:
            common.extend(self._format_values(self.print_debug_flags, variables))
        if enable_simt:
            # SIMT kernels (threadIdx/blockDim/__launch_bounds__ and the SIMT atomics)
            # are only accepted by bisheng with the SIMT frontend enabled.
            common.append("--enable-simt")
        if sk_cap is not None:
            # Local import: jit imports this module, so importing the enum at module
            # scope would be circular. SkCap is defined before any flag build runs.
            from .jit import EARLY_START_MASK, SkCap

            # SuperKernel compile switches: select the record-based pypto_block_meta.h
            # accessor implementation, and (for early-start bits 1/2) the config-matched
            # V3 inter-task sync implementations. The ENABLE macros also gate the emitted
            # early-start calls so non-SK kernels keep them out of the binary.
            common.append("-D__PYPTO_SK_BLOCK__")
            if sk_cap & SkCap.CAP_1_EARLY_START_WAIT:
                common.append("-D__ASCENDC_ENABLE_WAIT_PRE_TASK_END")
            if sk_cap & SkCap.CAP_2_EARLY_START_SET:
                common.append("-D__ASCENDC_ENABLE_SET_NEXT_TASK_START")
            if sk_cap & EARLY_START_MASK:
                common.append("-D__ASCENDC_SUPERKERNEL_EARLY_START_V3")
            common.extend(["-mllvm", "-cce-aicore-merge-function=false"])
        if profile is not None:
            result = common
        else:
            flags = self._format_values(self.arch_flags, variables)
            if target.fat_object:
                flags.extend(self._format_values(self.fatobj_flags, variables))
            result = [*flags, *common]
        include_vars = {"ascend_home": ascend_home_path, "toolkit_home": toolkit_home}
        system_dirs = self._format_values(self.system_include_dirs_by_arch.get(arch, ()), include_vars)
        for path in system_dirs:
            result.extend(("-isystem", path))
        system_paths = {os.path.normpath(path) for path in system_dirs}
        for path in self._format_values(self.runtime_include_dirs, include_vars):
            if os.path.normpath(path) not in system_paths:
                result.append(f"-I{path}")
        import pypto_pro

        pypto_include = os.path.join(os.path.dirname(pypto_pro.__file__), "include")
        result.append(f"-I{pypto_include}")
        result.append(f"-I{os.path.join(ascend_home_path, 'compiler', 'asc')}")
        result.append(f"-I{os.path.join(ascend_home_path, 'compiler', 'asc', 'include')}")

        fwk_include = device_framework_include_dir()
        if fwk_include is not None:
            result.append(f"-I{fwk_include}")
        return result

    def build_llvm_args(self, arch: NpuArch) -> list[str]:
        arch_args = self.llvm_arch_args.get(arch)
        if arch_args is None:
            raise InvalidVal(f"JIT compile config does not define llvm_arch_args for arch '{arch}'")
        common_args = self.llvm_common_args_by_arch.get(arch, self.llvm_common_args)
        return [*common_args, *arch_args]

    def runtime_link_args(self) -> list[str]:
        variables = {"ascend_home": _ascend_home_path()}
        link_args: list[str] = []
        for link_dir in self._format_values(self.link_dirs, variables):
            link_args.extend(["-L", link_dir])
        for library in self.link_libraries:
            link_args.append(library if library.startswith("-l") else f"-l{library}")
        return link_args

    def resolve_kernel_target(self, arch: NpuArch, *, has_cube: bool, has_vector: bool) -> KernelTarget:
        """Resolve once so compiler flags and launch geometry consume the same ABI."""
        if not (has_cube or has_vector):
            raise RuntimeFailure("Cannot compile a kernel without cube or vector code; add a target section")
        arch_config = self.kernel_targets.get(arch)
        if arch_config is None:
            raise InvalidVal(f"JIT compile config does not define kernel_targets for arch '{arch}'")
        variant = "cube_vec" if has_cube and has_vector else "cube" if has_cube else "vec"
        target = arch_config.get(variant)
        if target is None:
            raise InvalidVal(f"JIT compile config does not define kernel_targets.{arch}.{variant}")
        return target

    def _memory_arch_flag(self, arch: NpuArch) -> str:
        mem_arch = self.memory_arch_flags.get(arch)
        if mem_arch is None:
            raise InvalidVal(f"JIT compile config does not define memory_arch_flags for arch '{arch}'")
        return mem_arch


def device_framework_include_dir() -> str | None:
    """Staged framework include root that device kernel compiles can reach.
    """
    fwk_include = os.path.join(os.path.dirname(_loader.__file__), "lib", "framework", "include")
    return fwk_include if os.path.isdir(fwk_include) else None


_COMMON_LLVM_ARCH_ARGS = (
    "-mllvm",
    "-tile-fusion-skip-reduceop-fusion=true",
    "-mllvm",
    "-tile-fusion-skip-legality-check=false",
    "-O3",
    "--cce-disable-kernel-global-attr-check",
    "--enable-pto-tile-fusion",
    "-Wno-parentheses-equality",
    "-Wno-unused-command-line-argument",
    "-Werror",
    "-Wno-c++20-extensions",
    "-Wno-cce-compat",
)


_SHARED_LLVM_ARGS = (
    "-mllvm",
    "-cce-aicore-record-overflow=false",
    "-mllvm",
    "-cce-aicore-addr-transform",
    "-mllvm",
    "-cce-aicore-dcci-insert-for-scalar=false",
    "--cce-auto-sync=off",
)


def _kernel_targets(arch: NpuArch, *, mixed_aiv: int) -> dict[str, KernelTarget]:
    """Use the platform ISA name and the launch geometry of each kernel variant."""
    spec = pypto_impl.GetNpuArchSpec(arch) if hasattr(pypto_impl, "GetNpuArchSpec") else {}
    device_arch = spec.get("device_arch", f"dav-{arch}")
    return {
        "cube_vec": KernelTarget(device_arch, aic_per_block=1, aiv_per_block=mixed_aiv, fat_object=True),
        "cube": KernelTarget(device_arch, aic_per_block=1, aiv_per_block=0, fat_object=False),
        "vec": KernelTarget(device_arch, aic_per_block=0, aiv_per_block=1, fat_object=False),
    }


_DEFAULT_CCE_JIT_COMPILE_CONFIG = JitCompileConfig(
    backend=CCE_BACKEND,
    kernel_targets={
        NpuArch.DAV_3510: _kernel_targets(NpuArch.DAV_3510, mixed_aiv=2),
        NpuArch.DAV_9201: _kernel_targets(NpuArch.DAV_9201, mixed_aiv=1),
        **{arch: _kernel_targets(arch, mixed_aiv=kirin.MIXED_AIV) for arch in kirin.TARGETS},
    },
    memory_arch_flags={
        NpuArch.DAV_3510: "-DREGISTER_BASE",
        **{arch: kirin.MEMORY_ARCH_FLAG for arch in kirin.TARGETS},
        NpuArch.DAV_9201: "-DREGISTER_BASE",
    },
    arch_flags=("--npu-arch={npu_arch}",),
    # ASC derives fat objects from the explicit __mix__ entry qualifier.
    fatobj_flags=(),
    common_flags=(
        "-fPIC",
        "-shared",
        # The ASC host stub reports the binary's actual kernel type. The legacy
        # CCE stub reports pure vector kernels as AI_CORE, overriding aclprof ranges.
        "-xasc",
        "{mem_arch}",
        "-O3",
        "-std=c++17",
        "-I{toolkit_home}/include",
        "-I{toolkit_home}/asc/include/adv_api",
    ),
    system_include_dirs_by_arch=kirin.SYSTEM_INCLUDE_DIRS,
    arch_compile_profile={arch: kirin.COMPILE_FLAGS for arch in kirin.TARGETS},
    print_debug_flags=(
        f"-I{PTO_DEBUG_ROOT}",
        f"-I{PTO_DEBUG_ROOT}/include",
    ),
    llvm_common_args=(
        "-mllvm",
        "-cce-aicore-stack-size=0x8000",
        "-mllvm",
        "-cce-aicore-function-stack-size=0x8000",
        *_SHARED_LLVM_ARGS,
    ),
    llvm_common_args_by_arch={arch: _SHARED_LLVM_ARGS for arch in kirin.TARGETS},
    llvm_arch_args={
        NpuArch.DAV_3510: _COMMON_LLVM_ARCH_ARGS,
        NpuArch.DAV_9201: _COMMON_LLVM_ARCH_ARGS,
        **{arch: kirin.LLVM_ARCH_ARGS for arch in kirin.TARGETS},
    },
    runtime_include_dirs=(
        "{ascend_home}/include",
        "{ascend_home}/pkg_inc",
        "{ascend_home}/pkg_inc/runtime",
        "{ascend_home}/pkg_inc/",
        "{ascend_home}/pkg_inc/profiling",
        "{ascend_home}/include/experiment/runtime",
        "{ascend_home}/include/experiment/msprof",
        "{ascend_home}/pkg_inc/runtime/runtime",
    ),
    link_dirs=("{ascend_home}/lib64/",),
    link_libraries=("runtime", "profapi", "ascendcl"),
)


def get_jit_compile_config(backend: str = CCE_BACKEND) -> JitCompileConfig:
    backend = backend.strip().lower()
    if backend != CCE_BACKEND:
        raise NotSupported(f"PyPTO Pro JIT currently only supports the CCE backend, got {backend!r}")
    return _DEFAULT_CCE_JIT_COMPILE_CONFIG
