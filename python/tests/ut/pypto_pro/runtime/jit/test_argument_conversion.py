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
"""Host-only tests of the native SIMD packet and the SIMT/AICPU ctypes ABIs."""

import ctypes
from dataclasses import dataclass
import importlib
import logging
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

from pypto_pro._errors import InvalidArgument, InvalidShape, InvalidType
import pypto_pro.language as pl
from pypto_pro.language import STATIC, Tensor
from pypto_pro.runtime.entry_params import collect_dyn_vars
from pypto_pro.runtime.platform import NpuArch
from pypto_pro.runtime.tilingkey import TilingKeyField, TilingKeySchema
import pytest
from test_common import make_launch_param

# ---------------------------------------------------------------------------
# Mock torch before any pypto_pro imports so jit.py's top-level 'import torch'
# resolves to our MagicMock.  torch.Tensor is replaced with a concrete class
# so that isinstance() checks inside the launch closure work correctly.
# ---------------------------------------------------------------------------
_torch_mock = MagicMock()


def _mock_device(kind, index=None):
    if ":" in kind:
        kind, index = kind.split(":")
        index = int(index)
    return SimpleNamespace(type=kind, index=index)


class _MockTensor:
    """Minimal stand-in for torch.Tensor used in validation tests."""

    def __init__(self, shape: list[int], dtype):
        self.shape = shape
        self.dtype = dtype
        self.device = _mock_device("npu:0")

    @staticmethod
    def data_ptr() -> int:
        return 0


# Assign the concrete class so isinstance(x, torch.Tensor) works in jit code.
_torch_mock.Tensor = _MockTensor

DataType = importlib.import_module("pypto_pro").DataType
_jit = importlib.import_module("pypto_pro.runtime.jit")
ParamSpec = _jit.ParamSpec
ParamKind = _jit.ParamKind
CompiledKernel = _jit.CompiledKernel
_build_launch_entry = getattr(_jit, "_build_launch_entry")
_pack_factor = getattr(_jit, "_pack_factor")
torch = importlib.import_module("torch")
_torch_mock.device = _mock_device


def _set_launch_torch(monkeypatch, module):
    monkeypatch.setitem(sys.modules, "torch", module)
    monkeypatch.setattr(_jit, "torch", module)


@pytest.fixture
def npu_tensors(monkeypatch):
    """Make real CPU tensors pass the device check of the native SIMD entry.

    The entry reads tensors through torch's DLPack interface, which reports their real (CPU)
    device. UT has no NPU, so the entry is switched to the attribute-reading path and every
    tensor then reports NPU 0.
    """
    monkeypatch.setattr(torch.Tensor, "__dlpack_c_exchange_api__", None, raising=False)
    monkeypatch.setattr(torch.Tensor, "device", property(lambda _tensor: _mock_device("npu:0")))


@pytest.fixture(autouse=True)
def _mock_torch(monkeypatch):
    """Inject mock torch into sys.modules for the duration of each test only."""
    # A fresh npu namespace per test: a child mock left specced or with a deleted
    # attribute by an earlier test would reject the monkeypatch.setattr calls below.
    _torch_mock.npu = MagicMock()
    _torch_mock.frombuffer = MagicMock()
    _torch_mock.npu.get_stream_limit.side_effect = AssertionError("The native launcher owns resource queries")
    torch_npu = SimpleNamespace(_C=SimpleNamespace(_npu_getCurrentRawStream=MagicMock()))
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)

    monkeypatch.setattr(_jit, "_LaunchPlan", MagicMock(wraps=_jit._LaunchPlan))
    _set_launch_torch(monkeypatch, _torch_mock)
    monkeypatch.setitem(sys.modules, "torch.npu", MagicMock())


# ---------------------------------------------------------------------------
# Harness: build the real launch closure against a fake .so
# ---------------------------------------------------------------------------


class _FakeCallKernel:
    """Stands in for the CDLL's call_kernel: records calls, accepts argtypes/restype."""

    def __init__(self):
        self.calls = []
        self.argtypes = None
        self.restype = "unset"
        self.result = None

    def __call__(self, *args):
        self.calls.append(args)
        return args[0] if self.result is None else self.result


class _FakeLib:
    """Record either a ctypes SIMT launch or a real native SIMD call."""

    def __init__(self, *, simd=False, packed=False, result=None):
        recorder = _FakeCallKernel()
        recorder.result = result
        self.call_kernel = recorder
        if simd:
            params = [ctypes.c_uint32, ctypes.c_void_p]
            if packed:
                params.append(ctypes.POINTER(ctypes.c_uint64))
            self.call_kernel = ctypes.CFUNCTYPE(ctypes.c_int64, *params)(recorder)
            self.call_kernel.calls = recorder.calls


class _CtypesProxy:
    """Real ctypes except that CDLL() hands back the fake library."""

    def __init__(self, lib):
        self._lib = lib

    def CDLL(self, _path):  # noqa: N802 - mirrors the ctypes API name
        return self._lib

    def __getattr__(self, name):
        return getattr(ctypes, name)


_FAKE_STREAM = MagicMock()
_FAKE_STREAM._as_parameter_ = 0
_FAKE_STREAM.device = _mock_device("npu:0")
_BLOCK_DIM = 8


@pytest.fixture
def launch(monkeypatch):
    """Exercise the flat ctypes ABI, now used by SIMT, omitting its launch prefix."""

    def _launch(specs, args):
        lib = _FakeLib()
        monkeypatch.setattr(_jit, "ctypes", _CtypesProxy(lib))
        compiled = CompiledKernel(lib_path="<fake>", param_specs=specs, simt_kernel=True)
        entry = _build_launch_entry(compiled)
        entry(tuple(args), ((1, 1, 1), (32, 1, 1)), _FAKE_STREAM)
        fn = lib.call_kernel
        values = fn.calls[-1][7:]
        assert fn.restype is ctypes.c_int64
        assert fn.argtypes[:7] == [ctypes.c_uint32] * 6 + [ctypes.c_void_p]
        declared = fn.argtypes[7:]
        assert len(declared) == len(values), (
            f"argtypes declares {len(declared)} parameters but {len(values)} were passed"
        )
        return list(zip(declared, values))

    return _launch


def _tensor_spec(name, dtype, shape) -> ParamSpec:
    return ParamSpec(name, ParamKind.TENSOR, dtype, shape)


def _ptr_spec(name, dtype) -> ParamSpec:
    return ParamSpec(name, ParamKind.PTR, dtype, None)


def _scalar_spec(name, dtype) -> ParamSpec:
    return ParamSpec(name, ParamKind.SCALAR, dtype, None)


def _packed_recorder(n_words):
    calls = []

    @ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64))
    def record(blocks, handle, words):
        calls.append((blocks, handle, tuple(words[:n_words])))
        return blocks

    return record, calls


def _compiled_simd(lib_path, launch_param, **kwargs):
    return CompiledKernel(lib_path, launch_param, **kwargs)


@pytest.fixture
def packed_entry(monkeypatch, simd_library, npu_tensors):
    """Run the native SIMD entry with CPU tensors, recording the packet instead of launching on NPU."""
    _set_launch_torch(monkeypatch, torch)
    monkeypatch.setattr(_jit, "_pack_launch_args", MagicMock(side_effect=AssertionError("Unexpected Python packing")))

    def build(launch_param, n_words, *, handle=42, kernel_name="test_packed_entry", **kwargs):
        record, calls = _packed_recorder(n_words)
        path = simd_library(record)
        compiled = _compiled_simd(path, launch_param, kernel_name=kernel_name, **kwargs)
        entry = _build_launch_entry(compiled)
        stream = SimpleNamespace(_as_parameter_=ctypes.c_void_p(handle) if handle is not None else None,
                                 device=_mock_device("npu:0"))
        return entry, stream, calls

    return build


@pytest.mark.parametrize(
    "dynamic,tensor_dtype,storage_dtype,with_scalar",
    [
        (False, DataType.FP32, torch.float32, False),
        (False, DataType.FP32, torch.float32, True),
        (True, DataType.FP32, torch.float32, False),
        (True, DataType.FP32, torch.float32, True),
        (True, DataType.INT8, torch.int8, False),
        (True, DataType.UINT8, torch.uint8, False),
    ],
    ids=["fixed", "fixed-scalar", "dynamic", "dynamic-scalar", "dynamic-int8", "dynamic-uint8"],
)
def test_packed_tensor_entry_uses_live_pointers_and_dimensions(packed_entry, dynamic, tensor_dtype, storage_dtype,
                                                              with_scalar):
    shapes = (["M", "N"], ["P", "Q"]) if dynamic else ([64, 128], [64, 128])
    specs = [_tensor_spec(name, tensor_dtype, shape) for name, shape in zip(("x", "out"), shapes)]
    if with_scalar:
        specs.insert(1, _scalar_spec("scale", DataType.FP32))
    entry, stream, calls = packed_entry(make_launch_param(specs), len(specs) + (4 if dynamic else 0))
    out = torch.empty(64, 128, dtype=storage_dtype, device="cpu")

    def args_for(x):
        return (x, 2.0, out) if with_scalar else (x, out)

    def words_for(address, *dims):
        scale = (0x40000000,) if with_scalar else ()
        return (address, *scale, out.data_ptr()) + (dims if dynamic else ())

    for rows in (64, 8):
        x = torch.empty(65, 128, dtype=storage_dtype, device="cpu")[1:1 + (rows if dynamic else 64)]
        entry(args_for(x), 0, stream)
        assert calls[-1] == (0, 42, words_for(x.data_ptr(), rows, 128, 64, 128))

    entry(args_for(None), _BLOCK_DIM, stream)
    assert calls[-1] == (_BLOCK_DIM, 42, words_for(0, 0, 0, 64, 128))
    with pytest.raises(InvalidType, match=r"arg\[0\] 'x': rank mismatch — expected 2D, got 1D"):
        entry(args_for(x.flatten()), _BLOCK_DIM, stream)
    with pytest.raises(InvalidType, match=rf"arg\[0\] 'x': dtype mismatch — expected {storage_dtype}, got torch.int32"):
        entry(args_for(x.to(torch.int32)), _BLOCK_DIM, stream)
    with pytest.raises(InvalidShape, match=r"must be positive, got \(0, 128\)"):
        entry(args_for(x[:0]), _BLOCK_DIM, stream)
    # The tensors report NPU 0, so a stream on another index is a device mismatch.
    stream.device = _mock_device("npu:1")
    with pytest.raises(InvalidArgument, match="requires tensors on stream device"):
        entry(args_for(x), _BLOCK_DIM, stream)
    assert len(calls) == 3


def test_simd_checks_rank_zero_tensor_but_not_ptr_shape(packed_entry):
    specs = [_ptr_spec("x", DataType.FP32), _tensor_spec("out", DataType.FP32, [])]
    entry, stream, calls = packed_entry(make_launch_param(specs), 2)
    x = torch.empty(4, dtype=torch.float32, device="cpu")
    out = torch.empty((), dtype=torch.float32, device="cpu")
    entry((x, out), _BLOCK_DIM, stream)
    assert calls == [(_BLOCK_DIM, 42, (x.data_ptr(), out.data_ptr()))]
    with pytest.raises(InvalidType, match="rank mismatch"):
        entry((x, x), _BLOCK_DIM, stream)
    assert len(calls) == 1


def test_packed_tensor_entry_uses_indexed_dynamic_tail(packed_entry):
    specs = [
        _tensor_spec("x", DataType.FP32, ["M", 8, "N"]),
        _scalar_spec("scale", DataType.INT32),
        _tensor_spec("out", DataType.FP32, ["N", 8, "M", "M"]),
    ]
    entry, stream, calls = packed_entry(make_launch_param(specs), 8)
    for rows in (2, 4):
        x = torch.empty((rows, 8, 5), dtype=torch.float32, device="cpu")
        out = torch.empty((5, 8, rows, rows), dtype=torch.float32, device="cpu")
        entry((x, -3, out), _BLOCK_DIM, stream)
        tail = (rows, 5, 5, rows, rows)
        assert calls[-1] == (_BLOCK_DIM, 42, (x.data_ptr(), (1 << 64) - 3, out.data_ptr(), *tail))

    class UnreadableOutput(torch.Tensor):
        device = property(lambda self: pytest.fail("Read output after invalid input"))

    unreadable = out.as_subclass(UnreadableOutput)
    with pytest.raises(InvalidType, match=r"arg\[0\] 'x': dim\[1\] mismatch — expected 8, got 7"):
        entry((x[:, :7, :], -3, unreadable), _BLOCK_DIM, stream)
    assert len(calls) == 2

    # A null source contributes zero to each of its own dynamic slots.
    entry((None, -3, out), _BLOCK_DIM, stream)
    assert calls[-1] == (_BLOCK_DIM, 42, (0, (1 << 64) - 3, out.data_ptr(), 0, 0, 5, rows, rows))
    assert len(calls) == 3


def test_null_source_keeps_its_dynamic_dims_at_zero(packed_entry):
    specs = [
        _tensor_spec("x", DataType.FP32, ["M"]),
        _tensor_spec("y", DataType.FP32, ["M", "N"]),
        _tensor_spec("out", DataType.FP32, ["M", "N"]),
    ]
    entry, stream, calls = packed_entry(make_launch_param(specs), 8)
    y = torch.empty((4, 8), dtype=torch.float32, device="cpu")
    out = torch.empty_like(y)
    entry((None, y, out), _BLOCK_DIM, stream)
    assert calls[-1][2] == (0, y.data_ptr(), out.data_ptr(), 0, 4, 8, 4, 8)
    entry((y[:, 0], None, out), _BLOCK_DIM, stream)
    assert calls[-1][2] == (y.data_ptr(), 0, out.data_ptr(), 4, 0, 0, 4, 8)


@pytest.mark.parametrize(
    "ptr_count", [2, 128, 129, None], ids=["ptr-only", "dump-limit", "over-limit", "tensor-ptr-tiling"]
)
def test_simd_packed_entry_accepts_all_pointer_slots(monkeypatch, packed_entry, ptr_count, tmp_path):
    ptr = torch.empty(3, dtype=torch.int32)
    tiling_buffer = torch.empty(16, dtype=torch.uint8)

    if ptr_count is not None:
        specs = [_ptr_spec(f"ptr{i}", DataType.FP32) for i in range(ptr_count)]
        args = (None, ptr) + (None,) * (ptr_count - 2)
        expected = (0, ptr.data_ptr()) + (0,) * (ptr_count - 2)
        sized_args = [ptr]
    else:
        class PointerBuffer(torch.Tensor):
            shape = property(lambda self: pytest.fail("Pointer arguments do not need shape"))
            dtype = property(lambda self: pytest.fail("Pointer arguments do not need dtype"))

        ptr = ptr.as_subclass(PointerBuffer)
        tiling_buffer = tiling_buffer.as_subclass(PointerBuffer)
        src = torch.empty(5, 4, dtype=torch.uint8)
        specs = [
            _tensor_spec("src", DataType.INT4, ["M", 8]),
            _ptr_spec("workspace", DataType.FP32),
            ParamSpec("tiling", ParamKind.TILING, None, None),
        ]
        args = (src, ptr, tiling_buffer)
        expected = (src.data_ptr(), ptr.data_ptr(), tiling_buffer.data_ptr(), 5)
        sized_args = [ptr, tiling_buffer]

    # A null stream keeps the dump backend from passing a fake handle to ACL.
    entry, stream, calls = packed_entry(
        make_launch_param(specs, name="test_pointer_sizes_dump"), len(expected), handle=None,
        kernel_name="test_pointer_sizes_dump", build_dir=str(tmp_path),
    )
    size_reads = []
    expected_reads = [(id(arg), arg.nbytes) for arg in sized_args]

    def record_nbytes(arg):
        # Calling the original descriptor here can redispatch through the subclass and count twice.
        size = arg.numel() * arg.element_size()
        size_reads.append((id(arg), size))
        return size

    monkeypatch.setattr(torch.Tensor, "nbytes", property(record_nbytes))
    entry(args, _BLOCK_DIM, stream)
    assert calls == [(_BLOCK_DIM, None, expected)]
    # A missing Adump library or oversized schema disables size reads, not submission.
    # Dump registration is exercised by the C++ callback UT. This launch test
    # accepts both environments with and without the optional Adump library.
    assert not size_reads or size_reads == expected_reads
    # Skip arg[0] so the device check (stream on NPU 1, tensors on NPU 0) reaches arg[1].
    stream.device = _mock_device("npu:1")
    with pytest.raises(InvalidArgument, match=r"arg\[1\].*requires tensors on stream device"):
        entry((None, *args[1:]), _BLOCK_DIM, stream)
    assert len(calls) == 1
    assert not size_reads or size_reads == expected_reads


def test_simd_window_requires_native_context(monkeypatch, simd_library):
    impl = importlib.import_module("pypto.pypto_impl")
    window_type = getattr(getattr(impl, "dist", None), "Window", None)
    fake = SimpleNamespace(data_ptr=MagicMock(return_value=0x1234))
    monkeypatch.setattr(impl, "dist", SimpleNamespace(Window=type(fake)), raising=False)
    params = make_launch_param([ParamSpec("window", ParamKind.WINDOW, None, None)])
    record, calls = _packed_recorder(1)
    compiled = _compiled_simd(simd_library(record), params)
    if window_type is None:
        with pytest.raises(InvalidType, match="pld.Window is unavailable"):
            _build_launch_entry(compiled)
    else:
        entry = _build_launch_entry(compiled)
        for invalid in (fake, MagicMock(spec=window_type)):
            with pytest.raises(InvalidType, match=rf"'window': expected a pld.Window, got {type(invalid).__name__}"):
                entry((invalid,), _BLOCK_DIM, _FAKE_STREAM)
            invalid.data_ptr.assert_not_called()
    assert not calls


@pytest.mark.parametrize("sanitizer", [False, True], ids=["plain", "sanitizer-tail"])
def test_simd_prepares_tiling_before_native_launch(monkeypatch, simd_library, tmp_path, sanitizer, npu_tensors):
    @dataclass
    class Tiling:
        flag: bool
        counts: "int[2]"
        scale: float
        flags: "bool[3]"

    tiling = Tiling(True, (-3, 64), -0.0, [True, False, True])
    tiling_api = importlib.import_module("pypto_pro.language.typing._tiling")
    size = len(tiling_api.tiling_instance_to_bytes(tiling))
    pack_tiling_arg = _jit._tiling_pack_args

    def pack_on_cpu(args, **kwargs):
        # UT has no NPU: keep the packed Tiling bytes on the CPU instead of torch.device("npu", ...).
        return pack_tiling_arg(args, **{**kwargs, "device": torch.device("cpu:0")})

    prepare = MagicMock(side_effect=pack_on_cpu)
    monkeypatch.setattr(_jit, "_tiling_pack_args", prepare)
    record_stream = MagicMock()
    monkeypatch.setattr(torch.Tensor, "record_stream", record_stream)
    _set_launch_torch(monkeypatch, torch)
    workspace = torch.empty(8, dtype=torch.uint8)
    log_buffer = torch.empty(16, dtype=torch.int8)
    tail = (log_buffer, 32) if sanitizer else ()
    calls = []

    @ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64))
    def record(blocks, stream, words):
        hidden = tuple(words[2:4]) if sanitizer else ()
        calls.append((blocks, stream, words[0], ctypes.string_at(words[1], size), hidden))
        return blocks

    specs = [_ptr_spec("workspace", DataType.UINT8), ParamSpec("tiling", ParamKind.TILING, None, None)]
    if sanitizer:
        specs.extend([_ptr_spec("sanitizer_log", DataType.INT8), _scalar_spec("capacity", DataType.INT32)])
    params = make_launch_param(specs, name="test_raw_tiling_dump")
    assert params.params[1].kind == ParamKind.TILING
    compiled = CompiledKernel(
        lib_path=simd_library(record), launch_param=params,
        build_dir=str(tmp_path), kernel_name="test_raw_tiling_dump",
    )
    entry = _build_launch_entry(compiled)
    stream = SimpleNamespace(_as_parameter_=None, device=_mock_device("npu:0"))
    for counts in ((-3, 64), (5, 128)):
        tiling.counts = counts
        expected = tiling_api.tiling_instance_to_bytes(tiling)
        args = (workspace, tiling, *tail)
        entry(args, _BLOCK_DIM, stream)
        prepare.assert_called_once_with(args, device=None, device_id=0, index=1, stream=stream)
        prepare.reset_mock()
        record_stream.assert_called_once_with(stream)
        record_stream.reset_mock()
        expected_tail = (log_buffer.data_ptr(), 32) if sanitizer else ()
        assert calls[-1] == (_BLOCK_DIM, None, workspace.data_ptr(), expected, expected_tail)
    tiling.counts = [-3]
    with pytest.raises(InvalidType, match="Tiling field 'counts' expected 2 elements, got 1"):
        entry((workspace, tiling, *tail), _BLOCK_DIM, stream)
    prepare.side_effect = lambda *_args, **_kwargs: (workspace,)
    with pytest.raises(InvalidType, match=f"Expected {len(specs)} args, got 1"):
        entry((workspace, tiling, *tail), _BLOCK_DIM, stream)
    assert len(calls) == 2
    record_stream.assert_not_called()


def test_simd_library_requires_launch_entry(tmp_path):
    from pypto import pypto_impl

    missing = _compiled_simd(str(tmp_path / "missing.so"), make_launch_param())
    with pytest.raises(_jit.RuntimeFailure, match=r"kernel_launch\.cpp:.*F00003!.*Failed to load SIMD kernel library"):
        _build_launch_entry(missing)
    compiled = _compiled_simd(pypto_impl.__file__, make_launch_param())
    with pytest.raises(_jit.RuntimeFailure, match=r"kernel_launch\.cpp:.*F00003!.*no call_kernel entry"):
        _build_launch_entry(compiled)


def test_simd_validates_before_submission(monkeypatch, simd_library):
    def kernel(x: Tensor[[STATIC], DataType.FP32], scale: DataType.FP32):
        pass

    jit_kernel = _jit._TileJitKernel(kernel, arch=NpuArch.DAV_3510)
    wrong_dtype = _MockTensor([8], torch.int32)
    wrong_dtype.data_ptr = MagicMock(return_value=0)
    compile_variant = MagicMock()
    monkeypatch.setattr(jit_kernel, "_compile_variant", compile_variant)
    with pytest.raises(InvalidType, match="'x' dtype mismatch: expected torch.float32, got torch.int32"):
        jit_kernel._ensure_compiled((wrong_dtype, 2.0))
    compile_variant.assert_not_called()
    assert not jit_kernel._compiled_by_signature
    jit_kernel._ensure_compiled((_MockTensor([8], torch.float32), 2.0))
    assert compile_variant.call_args.args[1].static_signature == ((0, 0, 8),)

    monkeypatch.setattr(_jit, "_pl_dtype_to_torch", MagicMock(side_effect=AssertionError("Python dtype lookup")))
    record, calls = _packed_recorder(2)
    params = make_launch_param([_tensor_spec("x", DataType.FP32, [8]), _scalar_spec("scale", DataType.FP32)])
    compiled = _compiled_simd(simd_library(record), params)
    with monkeypatch.context() as patch:
        dtype = MagicMock(return_value=torch.int32)
        patch.setattr(_MockTensor, "dtype", property(dtype), raising=False)
        for _ in range(2):
            with pytest.raises(InvalidType, match="dtype mismatch.*got torch.int32") as exc:
                _jit._launch(compiled, (wrong_dtype, 2.0), _BLOCK_DIM, _FAKE_STREAM)
            assert _jit.error_class_of_spec_message(str(exc.value)) is InvalidType
        wrong_dtype.device = _mock_device("cpu")
        with pytest.raises(InvalidArgument, match="stream device 'npu:0', got 'cpu'"):
            _jit._launch(compiled, (wrong_dtype, 2.0), _BLOCK_DIM, _FAKE_STREAM)
        assert dtype.call_count == 3
        wrong_dtype.data_ptr.assert_not_called()
    entry = compiled.entry
    for tensor, error, message in (
        (_MockTensor([8, 1], torch.float32), InvalidType, "rank mismatch"),
        (_MockTensor([0], torch.float32), InvalidShape, "must be positive"),
        (_MockTensor([9], torch.float32), InvalidType, r"dim\[0\] mismatch"),
    ):
        tensor.data_ptr = MagicMock(return_value=0)
        with pytest.raises(error, match=message):
            entry((tensor, 2.0), _BLOCK_DIM, _FAKE_STREAM)
        tensor.device = _mock_device("cpu")
        with pytest.raises(InvalidArgument, match="stream device 'npu:0', got 'cpu'"):
            entry((tensor, 2.0), _BLOCK_DIM, _FAKE_STREAM)
        tensor.data_ptr.assert_not_called()
    x = _MockTensor([8], torch.float32)
    with pytest.raises(InvalidType, match=r"arg\[1\] 'scale': int value passed for non-integer dtype fp32"):
        entry((x, 2), _BLOCK_DIM, _FAKE_STREAM)
    with pytest.raises(InvalidType, match=r"'scale': expected Python scalar \(int/float/bool\), got str"):
        entry((x, "2"), _BLOCK_DIM, _FAKE_STREAM)
    failure = RuntimeError("Tensor storage unavailable")
    broken = _MockTensor([8], torch.float32)
    broken.data_ptr = MagicMock(side_effect=failure)
    with pytest.raises(RuntimeError) as exc:
        entry((broken, 2.0), _BLOCK_DIM, _FAKE_STREAM)
    assert exc.value is failure
    assert not calls
    monkeypatch.setattr(_jit, "error_class_of_spec_message", MagicMock(side_effect=AssertionError("Unexpected error")))
    _jit._launch(compiled, (x, 2.0), _BLOCK_DIM, _FAKE_STREAM)
    assert len(calls) == 1


def test_simd_preserves_validation_order_on_multiple_errors(packed_entry):
    specs = [
        _tensor_spec("x", DataType.FP32, ["M", "N"]),
        _tensor_spec("y", DataType.FP32, ["N", 4, 8]),
        _tensor_spec("out", DataType.FP32, ["M"]),
    ]
    entry, stream, calls = packed_entry(make_launch_param(specs), 7)
    x = torch.empty(2, 3)
    y = torch.empty(5, 4, 8)
    out = torch.empty(6)
    with pytest.raises(InvalidShape, match="runtime dimensions must be positive"):
        entry((x, y[:3, :, :0], out), _BLOCK_DIM, stream)
    with pytest.raises(InvalidType, match=r"'y': dim\[1\] mismatch"):
        entry((x, y[:3, :3, :0], out), _BLOCK_DIM, stream)
    assert not calls


def test_simd_reuses_codegen_launch_param_and_native_entry(monkeypatch, simd_library, npu_tensors):
    from test_common import capture_codegen_targets

    @pl.jit(auto_mutex=False)
    def copy(x: pl.Tensor[[pl.DYNAMIC, 128], pl.DT_FP32], scale: pl.DT_FP32,
             out: pl.Tensor[[pl.DYNAMIC, 128], pl.DT_FP32, pl.Output]):
        with pl.section_vector():
            tt = pl.TileType(shape=[1, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tt, addr=0)
            pl.load(tile, x, [0, 0])
            pl.store(out, tile, [0, 0])

    _set_launch_torch(monkeypatch, torch)
    cg = _jit._assemble_cv_source(*capture_codegen_targets(copy, NpuArch.DAV_3510, ""))
    specs, entries = cg.param_specs, cg.entry_params
    assert all(isinstance(spec, ParamSpec) for spec in specs)
    assert entries[3:] == [("int64_t", specs[i].shape[0], False) for i in (0, 2)]
    assert cg.param_specs is specs and cg.entry_params is entries
    assert cg.param_specs[-1].direction is pl.Output
    record, calls = _packed_recorder(5)
    impl = importlib.import_module("pypto.pypto_impl")

    bind_kernel = _jit._bind_kernel_launch

    def bind_native(*args):
        launch = bind_kernel(*args)
        assert isinstance(launch, impl._KernelLaunchEntry)
        assert not hasattr(launch, "tiling_index")
        assert callable(launch)
        return launch

    bind = MagicMock(side_effect=bind_native)
    monkeypatch.setattr(_jit, "_bind_kernel_launch", bind)
    compiled = _compiled_simd(simd_library(record), cg.launch_param, kernel_name="copy")
    assert compiled.launch_param is cg.launch_param
    bind.assert_not_called()
    monkeypatch.setattr(_jit, "ctypes", None)
    stream = SimpleNamespace(device=_mock_device("npu:0"), _as_parameter_=42)
    for rows in (3, 7):
        x, out = torch.empty(rows, 128), torch.empty(8, 128)
        _jit._launch(compiled, (x, 2.0, out), _BLOCK_DIM, stream)
        assert calls[-1] == (_BLOCK_DIM, 42, (x.data_ptr(), 0x40000000, out.data_ptr(), rows, 8))

    _jit._LaunchPlan.assert_not_called()
    bind.assert_called_once_with(compiled.lib_path, cg.launch_param)


def test_ctypes_plan_preserves_dynamic_slots_and_packing():
    specs = [
        _tensor_spec("x", DataType.INT4, ["M", "K"]),
        _tensor_spec("out", DataType.FP32, ["K", "L", 128]),
        ParamSpec("window", ParamKind.WINDOW, None, None),
        ParamSpec("tiling", ParamKind.TILING, None, None),
    ]
    plan = _jit._LaunchPlan(specs)
    assert plan.tiling_index == 3 and plan.window_indices == {2}
    assert plan.slots[:2] == (
        _jit._ParamSlot(0, "x", expected_dtypes=(torch.uint8,), rank=2, dyn_dims=(0, 1), pack=2),
        _jit._ParamSlot(1, "out", expected_dtypes=(torch.float32,), rank=3, const_dims=((2, 128),), dyn_dims=(0, 1)),
    )
    assert plan.dyn_count == 4


def test_simd_preserves_scalar_words_and_null_ptr(simd_library):
    dtypes = (
        DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
        DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64,
        DataType.FP32, DataType.BOOL,
    )
    specs = [_ptr_spec("workspace", DataType.INT8)]
    specs.extend(_scalar_spec(f"value{i}", dtype) for i, dtype in enumerate(dtypes))
    record, calls = _packed_recorder(len(specs))
    params = make_launch_param(specs)
    compiled = _compiled_simd(simd_library(record), params, kernel_name="test_scalars")
    entry = _build_launch_entry(compiled)
    args = (None,) + (-1,) * 8 + (-0.0, True)
    assert entry(args, _BLOCK_DIM, _FAKE_STREAM) == _BLOCK_DIM
    signed = ((1 << 64) - 1,) * 4
    unsigned = tuple((1 << bits) - 1 for bits in (8, 16, 32, 64))
    assert calls[-1][2] == (0, *signed, *unsigned, 0x80000000, 1)

    # Truncate to the declared width, then sign-extend signed integers.
    wrapped = (None, 255, -1, -1, -1, -1, -1, -1, (1 << 64) + 7, -0.0, True)
    entry(wrapped, _BLOCK_DIM, _FAKE_STREAM)
    assert calls[-1][2] == (0, *signed, *unsigned[:-1], 7, 0x80000000, 1)
    for dtype, invalid in ((DataType.INT8, 1.5), (DataType.UINT16, 1.5), (DataType.UINT64, 1.5),
                           (DataType.FP32, 1), (DataType.BOOL, 1)):
        index = 1 + dtypes.index(dtype)
        with pytest.raises(InvalidType, match=rf"arg\[{index}\] 'value{index - 1}': .* dtype {dtype}"):
            entry((*args[:index], invalid, *args[index + 1:]), _BLOCK_DIM, _FAKE_STREAM)
    assert len(calls) == 2


@pytest.mark.parametrize("mode", ["simd", "simt"])
@pytest.mark.parametrize("explicit_stream", [False, True])
def test_jit_modes_share_launch_argument_binding(monkeypatch, mode, explicit_stream):
    class Stream:
        pass

    monkeypatch.setattr(_jit.torch.npu, "Stream", Stream)

    @pl.jit(mode=mode, max_threads=32 if mode == "simt" else None)
    def kernel(out: pl.Tensor[[32], pl.DT_FP32], count: pl.DT_UINT32 = 7):
        pass

    compiled = object()
    compile_kernel = MagicMock(return_value=compiled)
    launch = MagicMock()
    monkeypatch.setattr(kernel, "_validate_launch_arch", lambda: None)
    monkeypatch.setattr(kernel, "_ensure_compiled", compile_kernel)
    monkeypatch.setattr(_jit, "_launch", launch)
    stream = Stream() if explicit_stream else None
    if mode == "simt":
        launcher = kernel[stream, (2, 3), (8, 4)] if explicit_stream else kernel[(2, 3), (8, 4)]
        launch_config = ((2, 3, 1), (8, 4, 1))
    else:
        launcher = kernel[stream, 6] if explicit_stream else kernel[6]
        launch_config = 6

    out = object()
    calls = [((out, 9), {}, 9), ((), {"count": 9, "out": out}, 9), ((out,), {}, 7)]
    for args, kwargs, expected_count in calls:
        compile_kernel.reset_mock()
        launch.reset_mock()
        launcher(*args, **kwargs)
        compile_kernel.assert_called_once_with((out, expected_count), spec=_jit._NO_SPEC)
        launch.assert_called_once_with(compiled, (out, expected_count), launch_config, stream)


def test_simt_kernel_uses_shared_launch_entry(monkeypatch):
    """The SIMT kernel uses the shared validator/packer with its extended launch prefix."""
    lib = _FakeLib()
    monkeypatch.setattr(_jit, "ctypes", _CtypesProxy(lib))
    compiled = CompiledKernel(
        lib_path="<fake>",
        param_specs=[
            _tensor_spec("src", DataType.FP32, [1000]),
            _scalar_spec("count", DataType.UINT32),
        ],
        simt_kernel=True,
    )
    grid = (4, 1, 1)
    thread_block = (256, 1, 1)

    _jit._launch(
        compiled,
        (
            _MockTensor([1000], torch.float32),
            1000,
        ),
        (grid, thread_block),
        _FAKE_STREAM,
    )

    fn = lib.call_kernel
    assert compiled.entry is not None
    assert fn.restype is ctypes.c_int64
    assert fn.argtypes[:7] == [ctypes.c_uint32] * 6 + [ctypes.c_void_p]
    assert fn.argtypes[7:] == [ctypes.c_void_p, ctypes.c_uint32]
    assert fn.calls[-1] == (*grid, *thread_block, 0, 0, 1000)


@pytest.mark.parametrize("explicit_stream", [False, True])
@pytest.mark.parametrize(
    ("shape", "same_device", "contiguous"),
    [([4], True, False), ([4], False, True), ([4], True, True), ([], True, False)],
)
def test_aicpu_launch_validates_tensor_arguments(monkeypatch, explicit_stream, shape, same_device, contiguous):
    device0, device1 = _mock_device("npu:0"), _mock_device("npu:1")
    default_stream = SimpleNamespace(device=device0, npu_stream=101)
    monkeypatch.setattr(_torch_mock.npu, "current_stream", MagicMock(return_value=default_stream))
    stream_device, other_device = (device1, device0) if explicit_stream else (device0, device1)
    stream = SimpleNamespace(device=stream_device, npu_stream=102) if explicit_stream else None
    tensor = _MockTensor(shape, torch.int32)
    held_index = stream_device.index if same_device else other_device.index
    tensor.device = _mock_device(f"npu:{held_index}")
    tensor.is_contiguous = lambda: contiguous
    ptr = _MockTensor([4], torch.int32)
    ptr.device = stream_device
    ptr.is_contiguous = MagicMock(side_effect=AssertionError("Ptr must not require contiguous storage"))
    args = (tensor, ptr)

    run = MagicMock(return_value=0)
    monkeypatch.setattr(_jit, "ctypes", _CtypesProxy(SimpleNamespace(copyRun=run)))
    compiled = CompiledKernel(
        lib_path="<fake>",
        param_specs=[_tensor_spec("src", DataType.INT32, shape), _ptr_spec("ptr", DataType.INT32)],
        kernel_name="copy",
        aicpu=True,
    )

    if same_device and contiguous:
        _jit._launch(compiled, args, 1, stream)
        run.assert_called_once()
        expected_stream = stream.npu_stream if stream is not None else default_stream.npu_stream
        assert run.call_args.args[-1] == expected_stream
    else:
        message = "requires contiguous tensors" if not contiguous else "requires tensors on stream device"
        with pytest.raises(InvalidArgument, match=message):
            _jit._launch(compiled, args, 1, stream)
        run.assert_not_called()


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------


def test_validate_args_count_mismatch(launch):
    """Wrong number of args raises TypeError."""
    specs = [_tensor_spec("x", DataType.FP32, [64])]
    with pytest.raises(TypeError, match="Expected 1 args, got 2"):
        launch(specs, (_MockTensor([64], torch.float32), _MockTensor([64], torch.float32)))


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("with_scalar", [False, True])
def test_flat_pack_abi_and_errors(dynamic, with_scalar):
    x = _MockTensor((64, 128), torch.float32)
    out = _MockTensor((8, 9) if dynamic else x.shape, torch.float32)
    specs = [_tensor_spec("x", DataType.FP32, ["M", "N"] if dynamic else x.shape),
             _tensor_spec("out", DataType.FP32, ["P", "Q"] if dynamic else out.shape)]
    if with_scalar:
        specs.insert(1, _scalar_spec("scale", DataType.INT32))
    plan = _jit._LaunchPlan(specs)
    scale = (3,) if with_scalar else ()
    args = (x, *scale, out)
    expected = [x.data_ptr(), *scale, out.data_ptr()]
    assert _jit._pack_launch_args(plan, args, stream_device=x.device) == (
        expected + ([64, 128, 8, 9] if dynamic else [])
    )
    if with_scalar:
        with pytest.raises(TypeError, match="float value"):
            _jit._pack_launch_args(plan, (x, 3.5, out), stream_device=x.device)
    assert _jit._pack_launch_args(plan, (None, *scale, out), stream_device=x.device) == (
        [None, *scale, out.data_ptr()] + ([0, 0, 8, 9] if dynamic else [])
    )
    with pytest.raises(InvalidArgument, match="requires tensors on stream device"):
        _jit._pack_launch_args(plan, args, stream_device=_mock_device("npu:1"))
    with pytest.raises(InvalidShape, match="must be positive"):
        _jit._pack_launch_args(plan, (x, *scale, _MockTensor((0, 128), torch.float32)), stream_device=x.device)


@pytest.mark.parametrize(
    "specs, args",
    [
        ([_tensor_spec("x", DataType.FP32, [64])], (_MockTensor([64], torch.float32),)),
        ([_tensor_spec("x", DataType.FP32, ["M", 128])], (_MockTensor([999, 128], torch.float32),)),
        ([_ptr_spec("p", DataType.FP32)], (_MockTensor([1], torch.float32),)),
        ([_scalar_spec("n", DataType.INT32)], (42,)),
        ([_scalar_spec("scale", DataType.FP32)], (1.5,)),
        ([_scalar_spec("flag", DataType.INT32)], (True,)),
        ([_scalar_spec("flag", DataType.BOOL)], (False,)),
    ],
)
def test_validate_args_accepts_supported_args(launch, specs, args):
    """Supported tensor, ptr, scalar, bool and dynamic-dim args pass validation."""
    launch(specs, args)


@pytest.mark.parametrize(
    "specs, args, error",
    [
        ([_tensor_spec("x", DataType.FP32, [64])], (3.14,), "expected torch.Tensor"),
        ([_tensor_spec("x", DataType.INT32, [64])], (_MockTensor([64], torch.float32),), "dtype mismatch"),
        ([_tensor_spec("x", DataType.FP32, [64, 128])], (_MockTensor([64], torch.float32),), "rank mismatch"),
        (
            [_tensor_spec("x", DataType.FP32, [64, 128])],
            (_MockTensor([64, 256], torch.float32),),
            "dim\\[1\\] mismatch",
        ),
        ([_scalar_spec("n", DataType.INT32)], (_MockTensor([1], torch.float32),), "expected Python scalar"),
        ([_scalar_spec("n", DataType.INT32)], (1.5,), "float value passed for non-float dtype"),
        ([_scalar_spec("scale", DataType.FP32)], (42,), "int value passed for non-integer dtype"),
        (
            [_scalar_spec("scale", DataType.FP32)],
            (True,),
            "bool value passed for non-boolean/non-integer dtype",
        ),
    ],
)
def test_validate_args_rejects_invalid_args(launch, specs, args, error):
    """Invalid tensor and scalar args fail with the expected validation family."""
    with pytest.raises(TypeError, match=error):
        launch(specs, args)


def test_validate_args_mixed_params(launch):
    """Mixed tensor + scalar params all validated correctly."""
    specs = [
        _tensor_spec("input", DataType.FP32, [64]),
        _tensor_spec("output", DataType.FP32, [64]),
        _scalar_spec("n", DataType.INT32),
    ]
    args = (
        _MockTensor([64], torch.float32),
        _MockTensor([64], torch.float32),
        128,
    )
    launch(specs, args)  # must not raise


@pytest.mark.parametrize("dtype, cpp_type", [(DataType.FP16, "half"), (DataType.BF16, "bfloat16_t")])
def test_unsupported_scalar_dtype_rejected_by_each_launch_abi(dtype, cpp_type):
    specs = [_scalar_spec("h", dtype)]
    params = _jit._entry_params_from_param_specs(specs)
    assert params == [(cpp_type, "h", False)]
    with pytest.raises(InvalidType, match="No ctypes mapping for scalar dtype"):
        _jit._LaunchPlan(specs)
    target = _jit.KernelTarget("dav-3510", 0, 1, False)
    with pytest.raises(InvalidType, match=f"Unsupported scalar launch type '{cpp_type}' for parameter 'h'"):
        _jit._make_global_entry("probe", params, target=target)


@pytest.mark.parametrize(
    "specs, args",
    [
        # Zero in a dynamic dimension.
        ([_tensor_spec("a", DataType.FP32, ["M", 64])], (_MockTensor([0, 64], torch.float32),)),
        # Only the second tensor has a zero dimension.
        (
            [
                _tensor_spec("a", DataType.FP32, ["M", 128]),
                _tensor_spec("b", DataType.FP32, ["N", 64]),
            ],
            (_MockTensor([8, 128], torch.float32), _MockTensor([0, 64], torch.float32)),
        ),
    ],
)
def test_non_positive_dimension_rejected(launch, specs, args):
    """A zero-sized dimension is rejected on every launch, not only the one that compiled.

    The shape-policy bind enforces this on the compile path; a cache hit skips the bind, so
    the launch closure has to carry the same rule or the two disagree after the first call.
    """
    with pytest.raises(ValueError, match="runtime dimensions must be positive"):
        launch(specs, args)


def test_simd_struct_reference_checks_storage_before_submission(packed_entry):
    ir = _jit.ir
    span = ir.Span.unknown()
    state = ir.StructType("State", [ir.StructField("value", ir.ScalarType(DataType.UINT64))])
    param = ir.Var("state", ir.PtrType(state), span)
    func = ir.Function("kernel", [param], [], ir.ReturnStmt([], span), span, ir.FunctionType.Opaque, True)
    launch_param = _jit._KernelSignature(func)
    assert launch_param.params[0].struct_type.name == "State"
    assert _jit._entry_params_from_param_specs(launch_param.params) == [("uint8_t", "state", True)]
    entry, stream, calls = packed_entry(launch_param, 1)
    buf = torch.empty(32, dtype=torch.uint8)
    with pytest.raises(InvalidType, match=r"arg\[0\] 'state': expected torch.Tensor, got NoneType"):
        entry((None,), _BLOCK_DIM, stream)
    for invalid in (buf[:7], buf[1:], buf[::2]):
        with pytest.raises(InvalidArgument, match=r"arg\[0\] 'state':"):
            entry((invalid,), _BLOCK_DIM, stream)

    class WrongDevice(torch.Tensor):
        def data_ptr(self):
            pytest.fail("Read struct address before validating its device")

    other_stream = SimpleNamespace(device=_mock_device("npu:1"), _as_parameter_=42)
    with pytest.raises(InvalidArgument, match="requires tensors on stream device"):
        entry((buf.as_subclass(WrongDevice),), _BLOCK_DIM, other_stream)
    entry((buf,), _BLOCK_DIM, stream)
    assert calls == [(_BLOCK_DIM, 42, (buf.data_ptr(),))]


@pytest.mark.parametrize("mode", ["Opaque", "SimtKernel", "AicpuKernel"])
def test_ir_entry_params_preserve_dynamic_tail(mode, monkeypatch):
    ir = _jit.ir
    span = ir.Span.unknown()
    dynamic = ir.ConstInt(-1, DataType.INT64, span)
    params = [
        ir.Var("x", ir.TensorType([dynamic, dynamic], DataType.FP32), span),
        ir.Var("scale", ir.ScalarType(DataType.FP32), span),
        ir.Var("out", ir.TensorType([dynamic, dynamic], DataType.FP32), span),
    ]
    func = ir.Function("kernel", params, [], ir.ReturnStmt([], span), span, getattr(ir.FunctionType, mode), True)
    codegen = MagicMock()
    codegen.generate_single.return_value = ""
    monkeypatch.setattr(_jit, "CCECodegen", lambda *args, **kwargs: codegen)
    if mode != "Opaque":
        monkeypatch.setattr(_jit, "_KernelSignature", MagicMock(side_effect=AssertionError("SIMD only")))
    prog = SimpleNamespace(functions={"kernel": func})
    cg = _jit._codegen_target_cce(prog, NpuArch.DAV_3510, "", ir.SectionKind.Vector, {2: pl.Output})
    specs, entries = cg.param_specs, cg.entry_params
    assert (cg.launch_param is not None) == (mode == "Opaque")
    assert specs[0].direction is pl.Input and specs[2].direction is pl.Output
    if mode == "Opaque":
        assert [p.shape for p in cg.launch_param.params] == [[-1, -2], [], [-3, -4]]
    else:
        assert _jit._LaunchPlan(specs).dyn_count == 4
    assert [p.shape for p in specs] == [
        ["__pypto_dyn_x_d0", "__pypto_dyn_x_d1"], None, ["__pypto_dyn_out_d0", "__pypto_dyn_out_d1"],
    ]
    assert entries == [
        ("float", "x", True), ("float", "scale", False), ("float", "out", True),
        ("int64_t", "__pypto_dyn_x_d0", False), ("int64_t", "__pypto_dyn_x_d1", False),
        ("int64_t", "__pypto_dyn_out_d0", False), ("int64_t", "__pypto_dyn_out_d1", False),
    ]


# ---------------------------------------------------------------------------
# ABI conversion
# ---------------------------------------------------------------------------


def test_argtypes_match_the_generated_c_signature(launch):
    """What ctypes is told must match what the .so was compiled with.

    ``_entry_params_from_param_specs`` builds the extern "C" parameter list the caller
    wrapper is generated from, so it is the authority on the callee's signature. Passing
    plain Python values only works while the declaration agrees with it -- and the tail is
    declared ``int64_t`` there, matching the launch path and the IR dimension type.
    """
    specs = [
        _tensor_spec("a", DataType.FP32, ["M", 64]),
        _scalar_spec("n", DataType.INT32),
        _ptr_spec("p", DataType.FP32),
        _tensor_spec("b", DataType.FP32, ["N", "K"]),
    ]
    args = (
        _MockTensor([8, 64], torch.float32),
        3,
        _MockTensor([1], torch.float32),
        _MockTensor([8, 16], torch.float32),
    )
    result = launch(specs, args)
    c_params = _jit._entry_params_from_param_specs(specs)

    assert len(result) == len(c_params)
    for (declared, _value), (_c_type, _name, is_ptr) in zip(result, c_params):
        assert (declared is ctypes.c_void_p) == is_ptr
    assert c_params[-3:] == [("int64_t", name, False) for name in ("M", "N", "K")]
    assert result[-3:] == [(ctypes.c_int64, value) for value in (8, 8, 16)]


def test_args_to_ctypes_tensor(launch):
    """torch.Tensor → data_ptr() passed under a declared c_void_p."""
    specs = [_tensor_spec("x", DataType.FP32, [64])]
    tensor = _MockTensor([64], torch.float32)
    result = launch(specs, (tensor,))
    assert result == [(ctypes.c_void_p, tensor.data_ptr())]


@pytest.mark.parametrize(
    "spec, arg, ctype, expected",
    [
        (_ptr_spec("p", DataType.FP32), _MockTensor([1], torch.float32), ctypes.c_void_p, None),
        (_scalar_spec("scale", DataType.FP32), 1.5, ctypes.c_float, 1.5),
        (_scalar_spec("n", DataType.INT32), 42, ctypes.c_int32, 42),
    ],
)
def test_args_to_ctypes_single_arg(launch, spec, arg, ctype, expected):
    """ptr and scalar params are declared with the expected C type."""
    result = launch([spec], (arg,))
    assert len(result) == 1
    declared, value = result[0]
    assert declared is ctype
    if expected is not None:
        assert value == pytest.approx(expected)


def test_args_to_ctypes_mixed(launch):
    """Mixed tensor + scalar → correct ctypes sequence."""
    specs = [
        _tensor_spec("input", DataType.FP32, [64]),
        _scalar_spec("n", DataType.INT32),
    ]
    tensor = _MockTensor([64], torch.float32)
    result = launch(specs, (tensor, 7))
    assert result[0][0] is ctypes.c_void_p
    assert result[1] == (ctypes.c_int32, 7)


def test_none_tensor_arg_is_null_pointer(launch):
    """An omitted optional tensor becomes a null pointer and contributes zeros to the tail.

    Also pins that the positivity rule does not fire here: those zeros are legitimate.
    """
    specs = [_tensor_spec("a", DataType.FP32, ["M", "N"])]
    result = launch(specs, (None,))
    assert len(result) == 3
    assert result[0] == (ctypes.c_void_p, None)
    assert result[1:] == [(ctypes.c_int64, 0), (ctypes.c_int64, 0)]


# ---------------------------------------------------------------------------
# collect_dyn_vars
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "specs, expected",
    [
        (
            [
                _tensor_spec("a", DataType.FP32, ["M", 64]),
                _tensor_spec("b", DataType.FP32, ["N", "K"]),
            ],
            ["M", "N", "K"],
        ),
        (
            [
                _tensor_spec("a", DataType.FP32, [64, 128]),
                _tensor_spec("b", DataType.FP32, [128]),
            ],
            [],
        ),
    ],
)
def test_collect_dyn_vars(specs, expected):
    assert collect_dyn_vars(specs) == expected


# ---------------------------------------------------------------------------
# Dynamic shape variables
# ---------------------------------------------------------------------------


def test_args_to_ctypes_dyn_appended(launch):
    """Tensor with shape ["M", 64]: result should have c_void_p then c_int64(M_value)."""
    m_var = 32
    specs = [_tensor_spec("a", DataType.FP32, ["M", 64])]
    tensor = _MockTensor([m_var, 64], torch.float32)
    result = launch(specs, (tensor,))
    assert len(result) == 2
    assert result[0][0] is ctypes.c_void_p
    assert result[1] == (ctypes.c_int64, m_var)


def test_args_to_ctypes_dyn_dimension_exceeds_int32(launch):
    """Dynamic dimensions must not narrow when crossing the JIT ABI."""
    dimension = 2**31 + 1
    specs = [_tensor_spec("a", DataType.FP32, ["M"])]
    result = launch(specs, (_MockTensor([dimension], torch.float32),))
    assert result[-1] == (ctypes.c_int64, dimension)


def test_args_to_ctypes_dyn_product_exceeds_int32(launch):
    """Each dimension remains 64-bit when their product exceeds INT32_MAX."""
    dimension = 65536
    specs = [_tensor_spec("a", DataType.FP32, ["M", "N"])]
    result = launch(specs, (_MockTensor([dimension, dimension], torch.float32),))
    assert result[-2:] == [(ctypes.c_int64, dimension), (ctypes.c_int64, dimension)]


def test_args_to_ctypes_dyn_order(launch):
    """Equal extents on separate axes still occupy separate ABI slots."""
    specs = [
        _tensor_spec("a", DataType.FP32, ["M", "N"]),
        _tensor_spec("b", DataType.FP32, ["P", "K"]),
    ]
    args = (
        _MockTensor([10, 20], torch.float32),
        _MockTensor([20, 30], torch.float32),
    )
    result = launch(specs, args)
    assert result[2:] == [(ctypes.c_int64, value) for value in (10, 20, 20, 30)]


def test_args_to_ctypes_no_dyn(launch):
    """No dynamic dims: result length equals number of args."""
    specs = [
        _tensor_spec("a", DataType.FP32, [64, 128]),
        _tensor_spec("b", DataType.FP32, [128]),
    ]
    args = (
        _MockTensor([64, 128], torch.float32),
        _MockTensor([128], torch.float32),
    )
    result = launch(specs, args)
    assert len(result) == len(args)


# ---------------------------------------------------------------------------
# Sub-byte dtypes (packed storage)
# ---------------------------------------------------------------------------
#
# A sub-byte argument uses uint8 or a compatible packed Torch dtype, holding two
# fp4 per byte, and torch reports the innermost axis in those
# storage units. ParamSpec and the kernel ABI count elements, so the launch plan
# resolves a packing factor per parameter and the launch path scales that one axis.


def test_storage_dtypes_filter_unavailable_torch_types(monkeypatch):
    monkeypatch.setattr(_jit, "torch", SimpleNamespace(uint8=torch.uint8))
    monkeypatch.setattr(_jit, "_PL_DTYPE_TO_TORCH", {})
    _jit._register_pl_dtype(DataType.FP8E4M3FN, "uint8")
    _jit._register_pl_dtype(DataType.FP8E4M3FN, "float8_e4m3fn")
    _jit._register_pl_dtype(DataType.FP32, "float32")
    assert _jit._pl_dtype_to_torch(DataType.FP8E4M3FN) == (torch.uint8,)
    assert _jit._pl_dtype_to_torch(DataType.FP32) is None


@pytest.mark.parametrize("dtype", [DataType.FP32, DataType.INT4, DataType.INT16, DataType.UINT32, DataType.FP8E4M3FN])
def test_simd_accepts_the_same_storage_dtypes_as_python(simd_library, dtype):
    params = make_launch_param([_tensor_spec("x", dtype, [1, "K"])])
    record, calls = _packed_recorder(2)
    entry = _build_launch_entry(_compiled_simd(simd_library(record), params))
    allowed = _jit._pl_dtype_to_torch(dtype)
    for carrier in allowed:
        entry((_MockTensor([1, 32], carrier),), _BLOCK_DIM, _FAKE_STREAM)
        assert calls[-1][2][1] == 32 * _pack_factor(dtype)
    with pytest.raises(InvalidType, match="dtype mismatch"):
        entry((_MockTensor([1, 32], torch.bool),), _BLOCK_DIM, _FAKE_STREAM)
    assert len(calls) == len(allowed)


@pytest.fixture
def validate_carrier(launch):
    def _validate(stage, dtype, carrier):
        if carrier is None:
            pytest.skip("This Torch build does not provide the carrier dtype")
        arg = _MockTensor([1, 32], carrier)
        if stage != "launch":
            def kernel(x: Tensor[[1, STATIC], dtype]):
                pass
            func_type = getattr(_jit.ir.FunctionType, stage)
            _jit._TileJitKernel(kernel, arch=NpuArch.DAV_3510, func_type=func_type)._bind_runtime_args((arg,))
        else:
            launch([_tensor_spec("x", dtype, [1, "K"])], (arg,))
    return _validate


@pytest.mark.parametrize("stage", ["SimtKernel", "AicpuKernel"])
def test_generic_fp4_carrier_binding(validate_carrier, stage):
    validate_carrier(stage, DataType.FP4, torch.uint8)
    with pytest.raises(InvalidType, match="dtype mismatch"):
        validate_carrier(stage, DataType.FP4, getattr(torch, "uint32", torch.int32))


def test_generic_fp4_has_no_cce_entry_type():
    # Unlike FP4E2M1 and FP4E1M2, generic FP4 has storage rules but no CCE type name.
    specs = [_tensor_spec("x", DataType.FP4, [1, "K"])]
    with pytest.raises(InvalidType, match="Unsupported CCE ABI dtype fp4"):
        _jit._entry_params_from_param_specs(specs)
    ir = _jit.ir
    span = ir.Span.unknown()
    x = ir.Var("x", ir.TensorType([], DataType.FP4), span)
    func = ir.Function("kernel", [x], [], ir.ReturnStmt([], span), span, ir.FunctionType.Opaque, True)
    prog = SimpleNamespace(functions={"kernel": func})
    with pytest.raises(InvalidType, match=r"kernel_launch\.cpp:.*F00001!.*Unsupported CCE ABI dtype fp4"):
        _jit._codegen_target_cce(prog, NpuArch.DAV_3510, "", ir.SectionKind.Vector)


@pytest.mark.parametrize("stage", ["SimtKernel", "AicpuKernel", "launch"])
@pytest.mark.parametrize("dtype,carrier", [
    (DataType.INT4, torch.uint8),
    (DataType.UINT4, torch.uint8),
    (DataType.FP4E2M1, torch.uint8),
    (DataType.FP4E1M2, torch.uint8),
    (DataType.HF4, torch.uint8),
    (DataType.FP4E2M1, getattr(torch, "float4_e2m1fn_x2", None)),
    (DataType.FP8E4M3FN, torch.uint8),
    (DataType.FP8E4M3FN, getattr(torch, "float8_e4m3fn", None)),
    (DataType.FP8E5M2, torch.uint8),
    (DataType.FP8E5M2, getattr(torch, "float8_e5m2", None)),
    (DataType.FP8E8M0, torch.uint8),
    (DataType.FP8E8M0, getattr(torch, "float8_e8m0fnu", None)),
    (DataType.UINT16, getattr(torch, "uint16", None)),
    (DataType.UINT16, torch.int16),
    (DataType.INT16, getattr(torch, "uint16", None)),
    (DataType.UINT32, getattr(torch, "uint32", None)),
    (DataType.UINT32, torch.int32),
    (DataType.FP64, torch.float64),
    (DataType.INT64, torch.int64),
])
def test_tensor_carriers_are_accepted(validate_carrier, stage, dtype, carrier):
    validate_carrier(stage, dtype, carrier)


@pytest.mark.parametrize("stage", ["SimtKernel", "AicpuKernel", "launch"])
@pytest.mark.parametrize("dtype,carrier", [
    (DataType.INT4, torch.float32),
    (DataType.UINT4, torch.int8),
    (DataType.FP4E2M1, getattr(torch, "uint32", None)),
    (DataType.FP4E1M2, getattr(torch, "uint32", None)),
    (DataType.FP4E1M2, getattr(torch, "float4_e2m1fn_x2", None)),
    (DataType.HF4, torch.int8),
    (DataType.FP8E4M3FN, getattr(torch, "float8_e5m2", None)),
    (DataType.FP8E5M2, getattr(torch, "float8_e4m3fn", None)),
    (DataType.UINT16, torch.float32),
    (DataType.UINT16, torch.int32),
    (DataType.INT16, torch.int32),
    (DataType.UINT32, torch.float32),
    (DataType.UINT32, torch.int16),
    (DataType.UINT32, torch.uint8),
    (DataType.FP64, torch.float32),
    (DataType.INT64, torch.int32),
])
def test_wrong_tensor_carriers_raise(validate_carrier, stage, dtype, carrier):
    with pytest.raises(TypeError, match="dtype mismatch"):
        validate_carrier(stage, dtype, carrier)


@pytest.mark.parametrize(
    "dtype, expected",
    [
        (DataType.FP4E2M1, 2),
        (DataType.FP4, 2),
        (DataType.UINT8, 1),
        (DataType.HF8, 1),
        # 8 // 32 is 0, not 1: without the clamp a wide dtype would scale its innermost
        # dimension to zero on every launch.
        (DataType.FP32, 1),
        (DataType.INT64, 1),
        (None, 1),
    ],
)
def test_pack_factor(dtype, expected):
    """Only sub-byte dtypes pack; everything else, including a missing dtype, is 1:1."""
    assert _pack_factor(dtype) == expected


def test_packed_const_dim_compared_in_elements(launch):
    """A [64, 64] fp4 param is satisfied by a [64, 32] uint8 buffer."""
    specs = [_tensor_spec("x", DataType.FP4E2M1, [64, 64])]
    launch(specs, (_MockTensor([64, 32], torch.uint8),))  # must not raise


def test_packed_const_dim_mismatch_reports_elements(launch):
    """Passing the logical extent as the storage extent is a mismatch, reported in elements."""
    specs = [_tensor_spec("x", DataType.FP4E2M1, [64, 64])]
    with pytest.raises(TypeError, match=r"dim\[1\] mismatch — expected 64, got 128"):
        launch(specs, (_MockTensor([64, 64], torch.uint8),))


def test_packed_dyn_dim_scaled_in_abi_tail(launch):
    """The dynamic tail carries the element count, not the packed storage count."""
    specs = [_tensor_spec("x", DataType.FP4E2M1, [64, "K"])]
    result = launch(specs, (_MockTensor([64, 32], torch.uint8),))
    assert result[-1] == (ctypes.c_int64, 64)


def test_packed_outer_dims_are_not_scaled(launch):
    """Only the innermost axis is packed; an outer dynamic dim passes through unchanged."""
    specs = [_tensor_spec("x", DataType.FP4E2M1, ["M", 64])]
    result = launch(specs, (_MockTensor([7, 32], torch.uint8),))
    assert result[-1] == (ctypes.c_int64, 7)


@pytest.mark.parametrize("rows", [64, 32])
def test_packed_and_unpacked_dynamic_axes_are_independent(launch, rows):
    specs = [
        _tensor_spec("a", DataType.FP4E2M1, ["M", "K"]),
        _tensor_spec("b", DataType.FP32, ["N", 8]),
    ]
    args = (
        _MockTensor([4, 32], torch.uint8),   # logical [4, 64]
        _MockTensor([rows, 8], torch.float32),
    )
    result = launch(specs, args)
    assert result[2:] == [(ctypes.c_int64, value) for value in (4, 64, rows)]


@pytest.mark.parametrize("simt", [False, True])
@pytest.mark.parametrize("explicit_stream", [False, True])
@pytest.mark.parametrize("pointer", [False, True])
@pytest.mark.parametrize("argument_index", [1, 2])
@pytest.mark.parametrize("device_name", ["npu:0", "npu:1", "cpu"])
def test_aicore_launch_validates_tensor_devices(
    monkeypatch, simd_library, simt, explicit_stream, pointer, argument_index, device_name
):
    default_stream = SimpleNamespace(device=_mock_device("npu:0"), _as_parameter_=101)
    explicit = SimpleNamespace(device=_mock_device("npu:1"), _as_parameter_=102)
    current_stream = MagicMock(return_value=default_stream)
    current_device = MagicMock(return_value=0)
    raw_stream = MagicMock(return_value=default_stream._as_parameter_)
    monkeypatch.setattr(sys.modules["torch_npu"]._C, "_npu_getCurrentRawStream", raw_stream)
    monkeypatch.setattr(_torch_mock.npu, "current_stream", current_stream)
    monkeypatch.setattr(_torch_mock.npu, "current_device", current_device)
    stream_arg = explicit if explicit_stream else None
    stream = explicit if explicit_stream else default_stream
    lib = _FakeLib(simd=not simt, packed=True)
    if simt:
        monkeypatch.setattr(_jit, "ctypes", _CtypesProxy(lib))
    specs = [
        _ptr_spec(name, DataType.INT32) if pointer else _tensor_spec(name, DataType.INT32, [4])
        for name in ("src", "out")
    ]
    specs.insert(0, _scalar_spec("count", DataType.INT32))
    if simt:
        compiled = CompiledKernel("<fake>", param_specs=specs, simt_kernel=True)
    else:
        compiled = _compiled_simd(simd_library(lib.call_kernel), make_launch_param(specs))
    entry = _build_launch_entry(compiled)
    launch_config = ((1, 1, 1), (32, 1, 1)) if simt else 1
    tensors = [_MockTensor([4], torch.int32), _MockTensor([4], torch.int32)]
    for tensor in tensors:
        tensor.device = stream.device

    # A valid call followed by changed arguments must still validate a cached entry.
    entry((4, *tensors), launch_config, stream_arg)
    assert len(lib.call_kernel.calls) == 1
    assert lib.call_kernel.calls[0][6 if simt else 1] == stream._as_parameter_
    changed_tensor = _MockTensor([4], torch.int32)
    changed_tensor.device = _mock_device(device_name)
    changed_tensor.data_ptr = MagicMock(return_value=987)
    tensors[argument_index - 1] = changed_tensor
    args = (4, *tensors)
    if changed_tensor.device != stream.device:
        name = "src" if argument_index == 1 else "out"
        with pytest.raises(InvalidArgument, match=rf"arg\[{argument_index}\] '{name}': AICore launch requires") as exc:
            entry(args, launch_config, stream_arg)
        if not simt:
            assert f"stream device 'npu:{stream.device.index}', got '{device_name}'" in str(exc.value)
        assert len(lib.call_kernel.calls) == 1
        changed_tensor.data_ptr.assert_not_called()
    else:
        entry(args, launch_config, stream_arg)
        assert len(lib.call_kernel.calls) == 2
        changed_tensor.data_ptr.assert_called_once_with()

    if explicit_stream:
        raw_stream.assert_not_called()
        current_device.assert_not_called()
    else:
        assert [call.args for call in raw_stream.call_args_list] == [(0,), (0,)]
        assert current_device.call_count == 2
    current_stream.assert_not_called()


def test_aicore_launch_skips_null_tensor_and_scalar(launch):
    specs = [_tensor_spec("optional", DataType.INT32, [4]), _scalar_spec("count", DataType.INT32)]
    assert launch(specs, (None, 4)) == [(ctypes.c_void_p, None), (ctypes.c_int32, 4)]


def test_aicore_cached_entry_tracks_current_stream_device(monkeypatch, simd_library):
    def copy(src: Tensor[[4], DataType.INT32]):
        pass

    current_device = MagicMock(side_effect=[0, 1, 1, 1, 0])
    raw_stream = MagicMock(side_effect=[101, 102, 103, 104, 105])
    make_device = MagicMock(side_effect=_mock_device)
    c_api = SimpleNamespace(_npu_getCurrentRawStream=raw_stream)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(_C=c_api))
    monkeypatch.setattr(_torch_mock.npu, "current_device", current_device)
    monkeypatch.setattr(_torch_mock, "device", make_device)
    lib = _FakeLib(simd=True, packed=True)
    params = make_launch_param([_tensor_spec("src", DataType.INT32, [4])])
    compiled = _compiled_simd(simd_library(lib.call_kernel), params)
    kernel = _jit._TileJitKernel(copy, arch=NpuArch.DAV_3510)
    validate_arch = MagicMock()
    monkeypatch.setattr(kernel, "_validate_launch_arch", validate_arch)
    kernel._compiled_by_signature[((), None, None)] = compiled
    tensor = _MockTensor([4], torch.int32)

    kernel(tensor)
    with pytest.raises(InvalidArgument, match="requires tensors on stream device"):
        kernel(tensor)
    assert len(lib.call_kernel.calls) == 1
    tensor_on_device1 = _MockTensor([4], torch.int32)
    tensor_on_device1.device = _mock_device("npu:1")
    kernel(tensor_on_device1)
    kernel(tensor_on_device1)
    kernel(tensor)
    assert validate_arch.call_count == 5
    assert [call[1] for call in lib.call_kernel.calls] == [101, 103, 104, 105]
    assert [call.args for call in raw_stream.call_args_list] == [(0,), (1,), (1,), (1,), (0,)]
    make_device.assert_not_called()


def test_aicore_window_keeps_descriptor_abi(monkeypatch, launch):
    class Window:
        @staticmethod
        def data_ptr():
            return 0x1234

    impl = importlib.import_module("pypto.pypto_impl")
    monkeypatch.setattr(impl, "dist", SimpleNamespace(Window=Window), raising=False)
    specs = [ParamSpec("window", ParamKind.WINDOW, None, None)]
    assert launch(specs, (Window(),)) == [(ctypes.c_void_p, 0x1234)]


def test_simd_records_only_temporary_tiling_on_explicit_stream(monkeypatch, simd_library):
    @dataclass
    class Tiling:
        blocks: int

    buffer = _MockTensor([8], torch.uint8)
    buffer.device = _mock_device("npu:1")
    buffer.data_ptr = lambda: 0x2000
    buffer.record_stream = MagicMock()
    host = MagicMock()
    host.to.return_value = buffer
    make_device = MagicMock(return_value=buffer.device)
    monkeypatch.setattr(_torch_mock, "device", make_device)
    monkeypatch.setattr(_torch_mock, "frombuffer", MagicMock(return_value=host))
    _torch_mock.npu.current_device.return_value = 1
    sys.modules["torch_npu"]._C._npu_getCurrentRawStream.side_effect = [101, 102]
    params = make_launch_param([ParamSpec("tiling", ParamKind.TILING, None, None)])
    record, calls = _packed_recorder(1)
    entry = _build_launch_entry(_compiled_simd(simd_library(record), params))

    entry((buffer,), _BLOCK_DIM, None)
    make_device.assert_not_called()
    entry((Tiling(1),), _BLOCK_DIM, None)
    make_device.assert_called_once_with("npu", 1)
    host.to.assert_called_once_with(buffer.device)
    assert calls == [(_BLOCK_DIM, 101, (0x2000,)), (_BLOCK_DIM, 102, (0x2000,))]

    stream = SimpleNamespace(device=buffer.device, _as_parameter_=103)
    entry((buffer,), _BLOCK_DIM, stream)
    buffer.record_stream.assert_not_called()
    entry((Tiling(2),), _BLOCK_DIM, stream)
    buffer.record_stream.assert_called_once_with(stream)
    assert calls[-1] == (_BLOCK_DIM, 103, (0x2000,))


def test_simt_tiling_uses_explicit_stream_device(monkeypatch):
    @dataclass
    class Tiling:
        blocks: int

    stream = SimpleNamespace(device=_mock_device("npu:1"), _as_parameter_=102)
    tiling_api = importlib.import_module("pypto_pro.language.typing._tiling")
    check_tiling = MagicMock(wraps=tiling_api.is_tiling_class)
    monkeypatch.setattr(tiling_api, "is_tiling_class", check_tiling)
    host_buffer = MagicMock()
    device_buffer = _MockTensor([8], torch.uint8)
    device_buffer.device = stream.device
    device_buffer.record_stream = MagicMock()
    host_buffer.to.return_value = device_buffer
    _torch_mock.frombuffer.return_value = host_buffer
    lib = _FakeLib()
    monkeypatch.setattr(_jit, "ctypes", _CtypesProxy(lib))
    compiled = CompiledKernel(
        lib_path="<fake>",
        param_specs=[ParamSpec("tiling", ParamKind.TILING, None, None)],
        simt_kernel=True,
    )

    grid, thread_block = (1, 1, 1), (32, 1, 1)
    _build_launch_entry(compiled)((Tiling(1),), (grid, thread_block), stream)

    check_tiling.assert_called_once_with(Tiling)
    host_buffer.to.assert_called_once_with(stream.device)
    device_buffer.record_stream.assert_called_once_with(stream)
    assert lib.call_kernel.calls == [(*grid, *thread_block, stream._as_parameter_, device_buffer.data_ptr())]


def test_tiling_preserves_sanitizer_arguments(monkeypatch):
    @dataclass
    class Tiling:
        blocks: int

    specs = [
        ParamSpec("x", ParamKind.PTR, DataType.INT8, None),
        ParamSpec("tiling", ParamKind.TILING, None, None),
        ParamSpec("sanitizer_log", ParamKind.PTR, DataType.INT8, None),
        ParamSpec("sanitizer_log_capacity", ParamKind.SCALAR, DataType.INT64, None),
    ]
    compiled = CompiledKernel(lib_path="<fake>", param_specs=specs, simt_kernel=True)
    lib = _FakeLib()
    monkeypatch.setattr(_jit, "ctypes", _CtypesProxy(lib))
    x = _MockTensor([32], torch.int8)
    x.data_ptr = lambda: 0x1000
    device_buffer = _MockTensor([8], torch.uint8)
    device_buffer.data_ptr = lambda: 0x2000
    device_buffer.record_stream = MagicMock()
    log = _MockTensor([128], torch.uint8)
    log.data_ptr = lambda: 0x3000
    host_buffer = MagicMock()
    host_buffer.to.return_value = device_buffer
    _torch_mock.frombuffer.return_value = host_buffer

    grid, block = (1, 1, 1), (32, 1, 1)
    _build_launch_entry(compiled)((x, Tiling(1), log, 32), (grid, block), _FAKE_STREAM)

    device_buffer.record_stream.assert_called_once_with(_FAKE_STREAM)
    assert lib.call_kernel.calls == [(*grid, *block, 0, x.data_ptr(), device_buffer.data_ptr(), log.data_ptr(), 32)]


def test_missing_tiling_reports_argument_count(launch):
    specs = [ParamSpec("tiling", ParamKind.TILING, None, None)]
    with pytest.raises(TypeError, match="Expected 1 args, got 0"):
        launch(specs, ())


@pytest.mark.parametrize("simt_kernel", [False, True], ids=["simd", "simt"])
def test_cached_launch_passes_actual_stream_without_python_query(monkeypatch, simd_library, simt_kernel):
    """Binding and cached launches must use the native topology without consulting Python compile configuration."""
    lib = _FakeLib(simd=not simt_kernel)
    if simt_kernel:
        monkeypatch.setattr(_jit, "ctypes", _CtypesProxy(lib))
    config_lookup = MagicMock(side_effect=AssertionError("Core usage belongs only in generated C++"))
    monkeypatch.setattr(_jit, "get_jit_compile_config", config_lookup)
    streams = [
        SimpleNamespace(_as_parameter_=handle, device=_mock_device("npu:0"))
        for handle in (0x1234, 0x5678, 0x9ABC)
    ]
    current_stream = MagicMock(side_effect=streams[:2])
    current_device = MagicMock(side_effect=[0, 1])
    raw_stream = MagicMock(side_effect=[s._as_parameter_ for s in streams[:2]])
    monkeypatch.setattr(sys.modules["torch_npu"]._C, "_npu_getCurrentRawStream", raw_stream)
    monkeypatch.setattr(_torch_mock.npu, "current_stream", current_stream)
    monkeypatch.setattr(_torch_mock.npu, "current_device", current_device)
    target = _jit.KernelTarget("test-compiled-target", 1, 1, True)
    if simt_kernel:
        compiled = CompiledKernel("<fake>", param_specs=[], simt_kernel=True, target=target)
    else:
        compiled = _compiled_simd(simd_library(lib.call_kernel), make_launch_param(), target=target)
    launch_config = ((12, 2, 1), (32, 1, 1)) if simt_kernel else 12
    geometry = (12, 2, 1, 32, 1, 1) if simt_kernel else (12,)
    _jit._launch(compiled, (), launch_config, None)
    entry = compiled.entry
    _jit._launch(compiled, (), launch_config, None)
    _jit._launch(compiled, (), launch_config, streams[2])
    assert compiled.entry is entry
    assert lib.call_kernel.calls == [(*geometry, s._as_parameter_) for s in streams]
    assert [call.args for call in raw_stream.call_args_list] == [(0,), (1,)]
    current_stream.assert_not_called()
    _torch_mock.npu.get_stream_limit.assert_not_called()
    config_lookup.assert_not_called()


@pytest.mark.parametrize("stream", [42, None], ids=["explicit-stream", "implicit-stream"])
def test_no_args_simd_entry_calls_two_parameter_launcher(monkeypatch, simd_library, stream):
    monkeypatch.setitem(sys.modules, "torch", torch)
    calls = []

    @ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_uint32, ctypes.c_void_p)
    def launch(blocks, stream):
        calls.append((blocks, stream))
        return blocks

    compiled = CompiledKernel(simd_library(launch), make_launch_param(name="test_no_args"), kernel_name="test_no_args")
    entry = _build_launch_entry(compiled)
    for blocks in (8, 12):
        assert entry((), blocks, SimpleNamespace(device=_mock_device("npu:0"), _as_parameter_=stream)) == blocks
    assert calls == [(8, stream), (12, stream)]


def test_simd_entry_keeps_exception_dump_in_sync(monkeypatch, simd_library, npu_tensors):
    """The Python exception dump follows the native launch: registered once, synced per launch."""
    dump = importlib.import_module("pypto_pro.runtime.exception_dump")
    prepare = MagicMock(return_value=(1,))
    sync = MagicMock(return_value=True)
    update = MagicMock()
    discard = MagicMock()
    monkeypatch.setattr(dump, "prepare_dump_schema", prepare)
    monkeypatch.setattr(dump, "sync_dump_runtime_info", sync)
    monkeypatch.setattr(dump, "set_dump_runtime_info", update)
    monkeypatch.setattr(dump, "discard_dump_schema", discard)
    _set_launch_torch(monkeypatch, torch)

    x = torch.empty(16, dtype=torch.float32)
    workspace = torch.empty(24, dtype=torch.uint8)
    specs = [_tensor_spec("x", DataType.FP32, [16]), _ptr_spec("workspace", DataType.UINT8)]

    @ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64))
    def resolve(blocks, stream, words):
        # A request of 0 is the auto sentinel; the entry resolves it to the real core count.
        return 28 if blocks == 0 else blocks

    compiled = _compiled_simd(simd_library(resolve), make_launch_param(specs, name="test_dump_sync"),
                              param_specs=specs)
    entry = _build_launch_entry(compiled)
    stream = SimpleNamespace(_as_parameter_=ctypes.c_void_p(7), device=_mock_device("npu:0"))

    assert entry((x, workspace), _BLOCK_DIM, stream) == _BLOCK_DIM
    prepare.assert_called_once_with(compiled)
    sync.assert_called_once_with(compiled, 0, stream._as_parameter_, _BLOCK_DIM, (24,))
    update.assert_not_called()

    assert entry((x, workspace), 0, stream) == 28
    assert sync.call_count == 2
    update.assert_called_once_with(compiled, 0, stream._as_parameter_, 28, (24,))
    discard.assert_not_called()


@pytest.mark.parametrize("requested", [1 << 32, (1 << 32) + 1, 1 << 100])
def test_large_request_saturates_before_native_abi_conversion(simd_library, requested):
    """A valid Python upper bound must not wrap to zero or one before the native resource clamp."""
    lib = _FakeLib(simd=True)
    compiled = _compiled_simd(simd_library(lib.call_kernel), make_launch_param())
    _jit._launch(compiled, (), requested, _FAKE_STREAM)
    assert lib.call_kernel.calls[-1][0] == 0xFFFFFFFF


@pytest.mark.parametrize(
    "kind,detail,reason",
    [
        (1, 0, "cube budget of 0 core(s) cannot host one block of 1 cube core(s)"),
        (2, 0, "vector budget of 0 core(s) cannot host one block of 2 vector core(s)"),
        (2, 1, "vector budget of 1 core(s) cannot host one block of 2 vector core(s)"),
        (3, 507000, f"querying the stream's cube budget failed with ACL error {507000:#x}"),
        (4, 0xFFFFFFFF, "querying the stream's vector budget failed with ACL error 0xffffffff"),
        (5, 4, "requested block_dim 8 exceeds the stream budget of 4 block(s)"),
        (6, 507001, f"looking up the kernel function failed with ACL error {507001:#x}"),
        (7, 507002, f"launching the kernel failed with ACL error {507002:#x}"),
        (9, 1, "(kind=9, detail=0x1)"),
    ],
)
def test_launch_propagates_native_errors(monkeypatch, simd_library, kind, detail, reason):
    """The entry returns the native error; Python formats it using the cached target."""
    result = -((kind << 32) | detail)
    lib = _FakeLib(simd=True, result=result)
    config_lookup = MagicMock(side_effect=AssertionError("Reporting a native error must not need core usage"))
    monkeypatch.setattr(_jit, "get_jit_compile_config", config_lookup)
    compiled = _compiled_simd(
        simd_library(lib.call_kernel), make_launch_param(), target=_jit.KernelTarget("dav-3510", 1, 2, True),
    )
    compiled.entry = _build_launch_entry(compiled)
    assert compiled.entry((), 8, _FAKE_STREAM) == result
    with pytest.raises(_jit.RuntimeFailure, match=f"Kernel launch failed with error code {result}") as exc:
        _jit._launch(compiled, (), 8, _FAKE_STREAM)
    assert reason in str(exc.value)
    _torch_mock.npu.get_stream_limit.assert_not_called()
    config_lookup.assert_not_called()


def test_direct_call_launches_with_auto_sentinel(monkeypatch):
    """A direct call must hand the native launcher 0, which resolves to the stream's full budget."""
    compiled = CompiledKernel(lib_path="<fake>", launch_param=make_launch_param())
    monkeypatch.setattr(_jit, "_launch", MagicMock())
    kernel = _jit._TileJitKernel(lambda: None, arch=NpuArch.DAV_3510)
    monkeypatch.setattr(kernel, "_validate_launch_arch", lambda: None)
    monkeypatch.setattr(kernel, "_ensure_compiled", lambda *_args, **_kwargs: compiled)
    kernel()
    _jit._launch.assert_called_once()
    assert _jit._launch.call_args.args[2] == 0


@pytest.mark.parametrize(
    "shape, needs_signature",
    [([4, 8], False), ([pl.DYNAMIC, pl.DYNAMIC], False), ([pl.DYNAMIC, 8], False),
     ([STATIC, 8], True), ([Ellipsis], True)],
    ids=["fixed", "dynamic", "mixed", "static", "ellipsis"],
)
@pytest.mark.parametrize("bracket", [False, True], ids=["direct", "bracket"])
def test_launch_reuses_compiled_variant(monkeypatch, shape, needs_signature, bracket):
    def copy(src: Tensor[shape, DataType.INT32]):
        pass

    kernel = _jit._TileJitKernel(copy, arch=NpuArch.DAV_3510)
    tensor = _MockTensor([4, 8], torch.int32)
    launch = MagicMock()
    runtime_signature = MagicMock(wraps=kernel._runtime_static_signature)
    monkeypatch.setattr(_jit, "_launch", launch)
    monkeypatch.setattr(kernel, "_validate_launch_arch", lambda: None)
    monkeypatch.setattr(kernel, "_runtime_static_signature", runtime_signature)

    def install_variant(spec, bound_signature):
        compiled = object()
        key = (bound_signature.static_signature, spec.dtype_hash, spec.tilingkey_packed)
        kernel._compiled_by_signature[key] = compiled
        return compiled

    compile_variant = MagicMock(side_effect=install_variant)
    monkeypatch.setattr(kernel, "_compile_variant", compile_variant)

    launcher = kernel[6] if bracket else kernel
    launcher(tensor)
    first_variant = launch.call_args.args[0]
    launcher(src=tensor)
    launch.assert_called_with(first_variant, (tensor,), 6 if bracket else _jit._AUTO_BLOCK_DIM, None)
    assert runtime_signature.call_count == (2 if needs_signature else 1)
    compile_variant.assert_called_once()

    kernel._compiled_by_signature.clear()
    launcher(tensor)
    assert launch.call_args.args[0] is not first_variant
    assert compile_variant.call_count == 2


def test_bracket_cache_preserves_specialization(monkeypatch):
    class ModeKey:
        Mode = TilingKeyField(bits=1, values=[0, 1])

    def copy(src: Tensor[[pl.DYNAMIC, 8], DataType.INT32]):
        pass

    kernel = _jit._TileJitKernel(
        copy, arch=NpuArch.DAV_3510, tilingkey_schema=TilingKeySchema(ModeKey),
        datatype_schema={"src": "src_dtype"},
    )
    launch = MagicMock()
    runtime_signature = MagicMock(wraps=kernel._runtime_static_signature)
    monkeypatch.setattr(_jit, "_launch", launch)
    monkeypatch.setattr(kernel, "_validate_launch_arch", lambda: None)
    monkeypatch.setattr(kernel, "_runtime_static_signature", runtime_signature)
    tensor = _MockTensor([4, 8], torch.int32)
    tilingkey, datatype = {"Mode": 0}, {"src": DataType.INT32}
    launchers = []
    for mode, dtype in [(0, DataType.INT32), (1, DataType.INT32), (1, DataType.FP32)]:
        tilingkey["Mode"] = mode
        datatype["src"] = dtype
        spec = kernel._resolve_spec_identity(tilingkey, datatype)
        compiled = object()
        kernel._compiled_by_signature[((), spec.dtype_hash, spec.tilingkey_packed)] = compiled
        launchers.append((kernel[None, 6, tilingkey, datatype], compiled))

    # Changing the input dicts must not change the specialization of an existing launcher.
    for launcher, compiled in launchers:
        launcher(tensor)
        launch.assert_called_with(compiled, (tensor,), 6, None)
    with pytest.raises(InvalidArgument, match="datatype keys"):
        kernel[None, 6, tilingkey, {"wrong": DataType.FP32}]
    with pytest.raises(InvalidArgument, match="not a candidate"):
        kernel[None, 6, {"Mode": 2}, datatype]
    runtime_signature.assert_called_once()


def test_capture_log_uses_native_block_count(monkeypatch, simd_library, caplog):
    """Logging the host request would misreport captured nodes after the native launcher clamps them."""
    lib = _FakeLib(simd=True, result=3)
    npu_module = MagicMock()
    npu_module.npu.is_current_stream_capturing.return_value = True
    monkeypatch.setitem(sys.modules, "torch_npu", npu_module)
    compiled = _compiled_simd(simd_library(lib.call_kernel), make_launch_param())
    with caplog.at_level(logging.WARNING):
        _jit._launch(compiled, (), 12, _FAKE_STREAM)
    npu_module.npu.is_current_stream_capturing.assert_not_called()
    with caplog.at_level(logging.INFO):
        _jit._launch(compiled, (), 12, _FAKE_STREAM)
    npu_module.npu.is_current_stream_capturing.return_value = False
    with caplog.at_level(logging.DEBUG):
        _jit._launch(compiled, (), 12, _FAKE_STREAM)
    assert "graph capture mode (block_dim=3)" in caplog.text
    assert "eager mode (block_dim=3)" in caplog.text
    assert "block_dim=12" not in caplog.text


@pytest.mark.parametrize("simt", [False, True])
def test_explicit_stream_validated_once_at_launcher_creation(monkeypatch, simt):
    """A foreign stream can expose a pointer too; reject it before ACL dereferences that handle."""
    class NPUStream:
        _as_parameter_ = 0x1234

    class ForeignStream:
        _as_parameter_ = 0xDEAD

    monkeypatch.setattr(_torch_mock.npu, "Stream", NPUStream)
    kernel = _jit._TileJitKernel(
        lambda: None,
        arch=NpuArch.DAV_3510,
        func_type=_jit.ir.FunctionType.SimtKernel if simt else _jit.ir.FunctionType.Opaque,
        max_threads=32 if simt else None,
    )
    with pytest.raises(TypeError, match="stream must be torch.npu.Stream or None"):
        kernel[ForeignStream(), 8, 32] if simt else kernel[ForeignStream(), 8]

    stream = NPUStream()
    launcher = kernel[stream, 8, 32] if simt else kernel[stream, 8]
    monkeypatch.setattr(kernel, "_validate_launch_arch", lambda: None)
    monkeypatch.setattr(kernel, "_ensure_compiled", lambda *_args, **_kwargs: None)
    launches = []
    monkeypatch.setattr(_jit, "_launch", lambda _compiled, _args, blocks, target: launches.append((blocks, target)))
    # Invalidating the type only after construction detects an accidental hot-path
    # isinstance check without requiring an NPU to create the test's stream.
    monkeypatch.setattr(_torch_mock.npu, "Stream", None)
    launcher()
    launcher()
    launch_config = ((8, 1, 1), (32, 1, 1)) if simt else 8
    assert launches == [(launch_config, stream), (launch_config, stream)]
