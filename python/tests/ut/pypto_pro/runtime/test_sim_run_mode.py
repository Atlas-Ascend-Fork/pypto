# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Device object compilation and CAModel execution without an NPU or model installation."""

import ctypes
import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from pypto_pro import DataType
from pypto_pro._errors import InvalidArgument, InvalidType, NotSupported, RuntimeFailure
import pypto_pro.language as pl
from pypto_pro.language.typing.direction import TensorDirection
from pypto_pro.runtime import platform
from pypto_pro.runtime import sim_launcher as sim
from pypto_pro.runtime.jit import CompiledKernel, ParamKind, ParamSpec
from pypto_pro.runtime.platform import NpuArch
import pytest
import torch

jit = importlib.import_module("pypto_pro.runtime.jit")


@pytest.mark.parametrize("raw, expected", [(None, "npu"), ("NPU", "npu"), (" Sim ", "sim")])
def test_run_mode(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(sim.RUN_MODE_ENV, raising=False)
    else:
        monkeypatch.setenv(sim.RUN_MODE_ENV, raw)
    assert sim.get_run_mode() == expected


def test_run_mode_rejects_unknown_values(monkeypatch):
    monkeypatch.setenv(sim.RUN_MODE_ENV, "board")
    with pytest.raises(ValueError, match="must be 'npu' or 'sim'"):
        sim.get_run_mode()


def test_sim_arch_selection_does_not_probe_board(monkeypatch):
    monkeypatch.setenv(sim.RUN_MODE_ENV, "sim")
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", "5101")
    probe = Mock(return_value=SimpleNamespace(arch=NpuArch.DAV_3510))
    monkeypatch.setattr(platform, "get_platform_info", probe)
    kernel = SimpleNamespace(_arch=None, _func_type=jit.ir.FunctionType.Opaque, _sanitizer=False)
    validate = jit._TileJitKernel._validate_launch_arch
    validate(kernel)
    assert kernel._arch == NpuArch.DAV_5101
    probe.assert_not_called()
    monkeypatch.setenv(sim.RUN_MODE_ENV, "npu")
    with pytest.raises(NotSupported, match="PYPTOPRO_RUN_MODE=sim"):
        validate(kernel)
    probe.assert_not_called()
    kernel._arch = None
    validate(kernel)
    assert kernel._arch == NpuArch.DAV_3510


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201])
def test_sim_cannot_bypass_native_arch_validation(monkeypatch, arch):
    monkeypatch.setenv(sim.RUN_MODE_ENV, "sim")
    with pytest.raises(NotSupported, match="CAModel execution is not supported"):
        jit._TileJitKernel._validate_launch_arch(SimpleNamespace(_arch=arch))


@pytest.mark.parametrize("mode, sanitizer", [("SimtKernel", False), ("AicpuKernel", False), ("Opaque", True)])
def test_sim_rejects_unsupported_launch_modes(monkeypatch, mode, sanitizer):
    monkeypatch.setenv(sim.RUN_MODE_ENV, "sim")
    kernel = SimpleNamespace(
        _arch=NpuArch.DAV_5101, _func_type=getattr(jit.ir.FunctionType, mode), _sanitizer=sanitizer
    )
    with pytest.raises(NotSupported, match="SIMD kernel without sanitizer"):
        jit._TileJitKernel._validate_launch_arch(kernel)


@pytest.mark.parametrize("arch, suffix", [("5101", ".o"), ("3510", ".so"), ("9201", ".so")])
def test_variant_compilation_and_entry_dispatch(monkeypatch, tmp_path, arch, suffix):
    @pl.jit(arch=arch)
    def kernel(x: pl.Tensor[[4], pl.DT_FP32]):
        return

    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", "/toolkit")
    monkeypatch.setenv("ASCEND_HOME_PATH", "/toolkit")
    monkeypatch.setenv("PYPTOPRO_JIT_ARCH", arch)
    monkeypatch.setattr(jit.shutil, "which", lambda cmd: cmd)
    cg = jit.CodegenResult(
        build_dir=str(tmp_path), content="", kernel_name="kernel",
        bisheng_cross_sync=False, needs_print_debug=False, has_cube=True,
    )
    monkeypatch.setattr(jit, "_parse_ir", Mock())
    monkeypatch.setattr(jit, "_codegen", Mock(return_value=cg))
    monkeypatch.setattr(jit, "_runtime_link_args", lambda: ["-lruntime"])
    simulator, native = Mock(), Mock()
    monkeypatch.setattr(sim, "build_sim_entry", simulator)
    monkeypatch.setattr(jit, "_build_launch_entry", native)
    monkeypatch.setattr(jit, "_build_debug_compile_cmd", Mock())

    def compile_kernel(compiler, flags, actual_arch, files, link_args, timeout, output):
        assert actual_arch == kernel.arch
        assert ("-c" in flags) == (suffix == ".o")
        assert link_args == ([] if suffix == ".o" else ["-lruntime", "-lmsprofiler"])
        Path(output).write_bytes(b"compiled")
        return True

    monkeypatch.setattr(jit, "_run_bisheng", compile_kernel)
    compiled = kernel._ensure_compiled((torch.ones(4),))
    assert Path(compiled.lib_path).suffix == suffix
    if suffix == ".o":
        simulator.assert_called_once()
        bound, arch_arg, plan = simulator.call_args.args
        assert bound is compiled and arch_arg == kernel.arch
        assert isinstance(plan, jit._LaunchPlan)
        native.assert_not_called()
        assert compiled.entry is simulator.return_value
    else:
        native.assert_called_once_with(compiled)
        simulator.assert_not_called()
        assert compiled.entry is native.return_value


@pytest.mark.parametrize("success", [True, False])
def test_device_object_is_only_published_after_success(monkeypatch, tmp_path, success):
    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", "/toolkit")
    monkeypatch.setenv("ASCEND_HOME_PATH", "/toolkit")
    monkeypatch.setattr(jit.shutil, "which", lambda cmd: cmd)
    arch = NpuArch.DAV_5101
    target = jit.get_jit_compile_config().resolve_kernel_target(arch, has_cube=True, has_vector=False)
    generated = jit.GeneratedKernel(content="", has_cross_sync=False, needs_print_debug=False, target=target)
    paths = jit._make_jit_paths(str(tmp_path))

    def compile_object(compiler, flags, actual_arch, files, link_args, timeout, output):
        assert actual_arch == arch and files == paths and timeout == 60
        assert "-c" in flags and "--cce-aicore-only" in flags
        assert link_args == []
        Path(output).write_bytes(b"device object")
        return success

    monkeypatch.setattr(jit, "_run_bisheng", compile_object)
    result = jit._compile_binary(paths, arch, generated, False, 60)
    if success:
        assert Path(result).suffix == ".o"
        assert Path(result).read_bytes() == b"device object"
        assert list(tmp_path.iterdir()) == [Path(result)]
    else:
        assert result is None
        assert not list(tmp_path.iterdir())


@pytest.fixture
def model(monkeypatch):
    kernel = Mock()
    kernel.allocate.side_effect = [ctypes.c_void_p(0x1000), ctypes.c_void_p(0x2000)]
    bind = Mock(return_value=kernel)
    monkeypatch.setattr(sim, "SimKernel", bind)
    return kernel, bind


def _entry(*specs):
    compiled = CompiledKernel(lib_path="test.o", kernel_name="example", param_specs=list(specs))
    return sim.build_sim_entry(compiled, NpuArch.DAV_5101, jit._LaunchPlan(compiled.param_specs))


@pytest.mark.parametrize("count", [0, 4, 9])
def test_launch_arguments_align_without_padding_the_abi(count):
    words = list(range(count))
    arguments = sim._launch_arguments(words)
    assert ctypes.addressof(arguments) % 64 == 0
    assert ctypes.sizeof(arguments) == count * ctypes.sizeof(ctypes.c_uint64)
    assert list(arguments) == words


@pytest.mark.parametrize("requested, expected", [(0, 1), (1, 1), (4, 4)])
def test_sim_launch_abi_and_output_copy(model, requested, expected):
    kernel, bind = model
    entry = _entry(
        ParamSpec("src", ParamKind.TENSOR, DataType.FP32, ["m", 4], TensorDirection.INPUT),
        ParamSpec("alpha", ParamKind.SCALAR, DataType.FP32, None),
        ParamSpec("offset", ParamKind.SCALAR, DataType.INT32, None),
        ParamSpec("dst", ParamKind.TENSOR, DataType.FP32, [2, "n"], TensorDirection.OUTPUT),
    )
    bind.assert_not_called()
    src = torch.ones((2, 4))
    dst = torch.zeros_like(src)
    entry((src, -1.5, -2, dst), requested, None)
    bind.assert_called_once_with("test.o", "example", "Kirin9050")
    words, blocks = kernel.run.call_args.args
    assert blocks == expected
    assert ctypes.addressof(words) % 64 == 0
    assert list(words) == [0x1000, 0xBFC00000, 2**64 - 2, 0x2000, 2, 4]
    assert kernel.copy_in.call_count == 2
    assert kernel.copy_out.call_count == 1
    host, ptr, size = kernel.copy_out.call_args.args
    assert (host, ptr.value, size) == (dst.data_ptr(), 0x2000, dst.nbytes)
    assert kernel.free.call_count == 2


def test_sim_reuses_registration_and_preserves_tensor_aliases(model):
    kernel, bind = model
    entry = _entry(
        ParamSpec("src", ParamKind.TENSOR, DataType.FP32, [4], TensorDirection.INPUT),
        ParamSpec("dst", ParamKind.TENSOR, DataType.FP32, [4], TensorDirection.OUTPUT),
    )
    tensor = torch.ones(4)
    for _ in range(2):
        entry((tensor, tensor), 1, None)
    assert [list(call.args[0]) for call in kernel.run.call_args_list] == [[0x1000, 0x1000], [0x2000, 0x2000]]
    bind.assert_called_once()
    assert kernel.free.call_count == kernel.allocate.call_count == 2


def test_sim_rejects_window_parameters(model):
    _, bind = model
    with pytest.raises(NotSupported, match="CAModel.*Window"):
        _entry(ParamSpec("window", ParamKind.WINDOW, None, None))
    bind.assert_not_called()


def test_sim_checks_arguments_before_launch(model):
    kernel, bind = model
    entry = _entry(ParamSpec("src", ParamKind.TENSOR, DataType.FP32, [2, 4]))
    arg = torch.ones(2, 4)
    with pytest.raises(NotSupported, match="up to 4 blocks"):
        entry((arg,), 5, None)
    with pytest.raises(NotSupported, match="own stream"):
        entry((arg,), 1, object())
    with pytest.raises(InvalidType, match="dtype mismatch"):
        entry((arg.half(),), 1, None)
    with pytest.raises(InvalidType, match="dim.*mismatch"):
        entry((torch.ones(2, 5),), 1, None)
    with pytest.raises(InvalidArgument, match="stream device"):
        entry((torch.empty((2, 4), device="meta"),), 1, None)
    with pytest.raises(InvalidArgument, match="contiguous"):
        entry((torch.ones(4, 2).t(),), 1, None)
    bind.assert_not_called()
    kernel.allocate.assert_not_called()
    kernel.run.assert_not_called()


def test_sim_validates_later_arguments_before_binding_or_copying(model):
    kernel, bind = model
    entry = _entry(
        ParamSpec("src", ParamKind.TENSOR, DataType.FP32, [2, 4]),
        ParamSpec("dst", ParamKind.TENSOR, DataType.FP32, [2, 4], TensorDirection.OUTPUT),
    )
    with pytest.raises(InvalidArgument, match="dst.*contiguous"):
        entry((torch.ones(2, 4), torch.zeros(4, 2).t()), 1, None)
    kernel.allocate.assert_not_called()
    kernel.copy_in.assert_not_called()
    bind.assert_not_called()


def test_sim_null_tensor_keeps_dynamic_tail_and_skips_transfers(model):
    kernel, _ = model
    entry = _entry(
        ParamSpec("unused", ParamKind.TENSOR, DataType.FP32, ["m", 4], TensorDirection.OUTPUT),
        ParamSpec("src", ParamKind.TENSOR, DataType.FP32, [2, "n"]),
    )
    src = torch.ones(2, 4)
    entry((None, src), 1, None)
    assert list(kernel.run.call_args.args[0]) == [0, 0x1000, 0, 4]
    kernel.allocate.assert_called_once_with(src.nbytes)
    kernel.copy_out.assert_not_called()


def test_sim_copies_back_aliased_outputs_once(model):
    kernel, _ = model
    entry = _entry(
        ParamSpec("x", ParamKind.TENSOR, DataType.FP32, [4]),
        ParamSpec("y", ParamKind.TENSOR, DataType.FP32, [4], TensorDirection.OUTPUT),
        ParamSpec("z", ParamKind.TENSOR, DataType.FP32, [4], TensorDirection.OUTPUT),
    )
    x = torch.ones(4)
    entry((x, x, x.view_as(x)), 1, None)
    assert list(kernel.run.call_args.args[0]) == [0x1000] * 3
    kernel.allocate.assert_called_once_with(x.nbytes)
    kernel.copy_in.assert_called_once()
    kernel.copy_out.assert_called_once()
    kernel.free.assert_called_once()


@pytest.mark.parametrize("operation", ["copy_in", "run", "copy_out"])
def test_sim_frees_allocations_on_failure(model, operation):
    kernel, _ = model
    entry = _entry(ParamSpec("dst", ParamKind.TENSOR, DataType.FP32, [4], TensorDirection.OUTPUT))
    getattr(kernel, operation).side_effect = RuntimeFailure("model failure")
    with pytest.raises(RuntimeFailure, match="model failure"):
        entry((torch.zeros(4),), 1, None)
    kernel.free.assert_called_once()
    assert kernel.free.call_args.args[0].value == 0x1000


def test_sim_registration_failure_releases_binary(monkeypatch, tmp_path):
    rt = Mock()
    rt.rtDevBinaryRegister.return_value = 0
    rt.rtFunctionRegister.return_value = 7
    monkeypatch.setattr(sim._Model, "get", lambda name: SimpleNamespace(rt=rt))
    obj = tmp_path / "kernel.o"
    obj.write_bytes(b"kernel")
    with pytest.raises(RuntimeFailure, match="rtFunctionRegister failed with error code 7"):
        sim.SimKernel(str(obj), "example", "Kirin9050")
    rt.rtDevBinaryUnRegister.assert_called_once()


@pytest.fixture
def model_acl(monkeypatch):
    acl = Mock()
    acl.aclInit.return_value = 0
    acl.aclrtSetDevice.return_value = 0
    acl.aclrtCreateStream.return_value = 0
    monkeypatch.setenv("ASCEND_HOME_PATH", "/toolkit")
    monkeypatch.setattr(sim.ctypes, "CDLL", lambda path: acl)
    monkeypatch.setattr(sim._Model, "_instance", None)
    return acl


def test_model_reuses_only_the_bound_simulator(model_acl):
    model = sim._Model.get("Kirin9050")
    assert sim._Model.get("Kirin9050") is model
    with pytest.raises(RuntimeFailure, match="Kirin9050.*other"):
        sim._Model.get("other")
    model_acl.aclInit.assert_called_once()


@pytest.mark.parametrize(
    "failure, cleanup",
    [
        ("aclInit", []),
        ("aclrtSetDevice", ["aclFinalize"]),
        ("aclrtCreateStream", ["aclrtResetDevice", "aclFinalize"]),
    ],
)
def test_model_rolls_back_partial_initialization(model_acl, failure, cleanup):
    getattr(model_acl, failure).return_value = 7
    with pytest.raises(RuntimeFailure, match=failure):
        sim._Model.get("Kirin9050")
    assert sim._Model._instance is None
    calls = [call[0] for call in model_acl.method_calls]
    assert calls[calls.index(failure) + 1:] == cleanup
