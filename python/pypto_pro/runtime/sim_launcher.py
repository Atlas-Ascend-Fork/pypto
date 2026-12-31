# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Launch a Kirin device object on CAModel with CPU tensors and a private ACL stream."""

from __future__ import annotations

from contextlib import ExitStack
import ctypes
import os
from pathlib import Path
import platform
import threading
import weakref

from pypto import pypto_impl
from pypto_pro.language.typing._tiling import _pack_tiling_arg
from pypto_pro.language.typing.direction import TensorDirection

from .._errors import InvalidArgument, NotSupported, RuntimeFailure
from .entry_params import pack_launch_args

RUN_MODE_ENV = "PYPTOPRO_RUN_MODE"
RUN_MODE_SIM = "sim"
RUN_MODE_NPU = "npu"

# The model shares a single stream. Registration and copies must not race with a launch.
_model_lock = threading.RLock()
_RT_DEV_BINARY_MAGIC_ELF = 0x43554245
_ACL_MEM_MALLOC_HUGE_FIRST = 0
_ACL_MEMCPY_HOST_TO_DEVICE = 1
_ACL_MEMCPY_DEVICE_TO_HOST = 2


def get_run_mode() -> str:
    """Read the execution mode at launch, including on a JIT cache hit."""
    mode = os.environ.get(RUN_MODE_ENV, RUN_MODE_NPU).strip().lower()
    if mode not in (RUN_MODE_NPU, RUN_MODE_SIM):
        raise ValueError(f"{RUN_MODE_ENV} must be 'npu' or 'sim', got '{mode}'")
    return mode


class _DeviceBinary(ctypes.Structure):
    """rtDevBinary_t in CANN's rt_external_kernel.h. The ELF must outlive registration."""

    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("data", ctypes.c_void_p),
        ("length", ctypes.c_uint64),
    ]


def _check(code: int, operation: str) -> None:
    if code != 0:
        raise RuntimeFailure(f"{operation} failed with error code {code}")


class _Model:
    """Bind the toolkit's simulator libraries by absolute path, never the board runtime."""

    _instance = None

    @classmethod
    def get(cls, simulator: str):
        with _model_lock:
            if cls._instance is None:
                cls._instance = cls(simulator)
            elif cls._instance.simulator != simulator:
                raise RuntimeFailure(
                    f"CAModel is already bound to '{cls._instance.simulator}', cannot switch to '{simulator}'"
                )
            return cls._instance

    def __init__(self, simulator: str):
        self.simulator = simulator
        home = os.environ.get("ASCEND_HOME_PATH")
        if not home:
            raise RuntimeFailure("ASCEND_HOME_PATH is required to locate CAModel")
        lib = Path(home) / f"{platform.machine()}-linux" / "simulator" / simulator / "lib"
        try:
            self.rt = ctypes.CDLL(str(lib / "libruntime.so"))
            self.acl = ctypes.CDLL(str(lib / "libascendcl.so"))
        except OSError as exc:
            raise RuntimeFailure(f"Cannot load CAModel from {lib}. Check the toolkit environment: {exc}") from exc

        ptr = ctypes.c_void_p
        uint = ctypes.c_uint32
        size = ctypes.c_size_t
        self.rt.rtDevBinaryRegister.argtypes = [ctypes.POINTER(_DeviceBinary), ctypes.POINTER(ptr)]
        self.rt.rtDevBinaryUnRegister.argtypes = [ptr]
        self.rt.rtFunctionRegister.argtypes = [ptr, ptr, ctypes.c_char_p, ptr, uint]
        self.rt.rtKernelLaunch.argtypes = [ptr, uint, ptr, uint, ptr, ptr]
        self.acl.aclInit.argtypes = [ctypes.c_char_p]
        self.acl.aclFinalize.argtypes = []
        self.acl.aclrtSetDevice.argtypes = [ctypes.c_int32]
        self.acl.aclrtResetDevice.argtypes = [ctypes.c_int32]
        self.acl.aclrtCreateStream.argtypes = [ctypes.POINTER(ptr)]
        self.acl.aclrtDestroyStream.argtypes = [ptr]
        self.acl.aclrtSynchronizeStream.argtypes = [ptr]
        self.acl.aclrtMalloc.argtypes = [ctypes.POINTER(ptr), size, ctypes.c_int]
        self.acl.aclrtFree.argtypes = [ptr]
        self.acl.aclrtMemcpy.argtypes = [ptr, size, ptr, size, ctypes.c_int]
        with ExitStack() as cleanup:
            _check(self.acl.aclInit(None), "aclInit")
            cleanup.callback(self.acl.aclFinalize)
            _check(self.acl.aclrtSetDevice(0), "aclrtSetDevice")
            cleanup.callback(self.acl.aclrtResetDevice, 0)
            self.stream = ptr()
            _check(self.acl.aclrtCreateStream(ctypes.byref(self.stream)), "aclrtCreateStream")
            cleanup.callback(self.acl.aclrtDestroyStream, self.stream)
            # Live finalizers run in reverse registration order at normal process exit.
            # Release the singleton's ACL resources after all SimKernel registrations.
            weakref.finalize(self, cleanup.pop_all().close)


class SimKernel:
    """Register one binary per compiled kernel and use a distinct stub address per entry."""

    def __init__(self, device_object: str, kernel_name: str, simulator: str):
        self._model = _Model.get(simulator)
        image = Path(device_object).read_bytes()
        if not image:
            raise RuntimeFailure(f"Empty device object: {device_object}")
        binary = _DeviceBinary(_RT_DEV_BINARY_MAGIC_ELF, 0, ctypes.cast(image, ctypes.c_void_p), len(image))
        handle = ctypes.c_void_p()
        stub = ctypes.c_uint32()
        name = kernel_name.encode()
        self._stub = ctypes.byref(stub)
        rt = self._model.rt
        with _model_lock:
            _check(rt.rtDevBinaryRegister(ctypes.byref(binary), ctypes.byref(handle)), "rtDevBinaryRegister")
            # Keep the image, stub and name alive until the runtime releases the handle.
            release = weakref.finalize(self, self._release, rt, handle, image, stub, name)
            try:
                _check(rt.rtFunctionRegister(handle, self._stub, name, name, 0), "rtFunctionRegister")
            except Exception:
                release()
                raise

    @staticmethod
    def _release(rt, handle, *keep_alive):
        with _model_lock:
            rt.rtDevBinaryUnRegister(handle)

    def run(self, arguments: ctypes.Array, block_dim: int) -> None:
        stream = self._model.stream
        _check(
            self._model.rt.rtKernelLaunch(self._stub, block_dim, arguments, ctypes.sizeof(arguments), None, stream),
            "rtKernelLaunch",
        )
        _check(self._model.acl.aclrtSynchronizeStream(stream), "aclrtSynchronizeStream")

    def allocate(self, size: int) -> ctypes.c_void_p:
        pointer = ctypes.c_void_p()
        _check(
            self._model.acl.aclrtMalloc(ctypes.byref(pointer), max(size, 32), _ACL_MEM_MALLOC_HUGE_FIRST),
            "aclrtMalloc",
        )
        return pointer

    def free(self, pointer: ctypes.c_void_p) -> None:
        _check(self._model.acl.aclrtFree(pointer), "aclrtFree")

    def copy_in(self, device: ctypes.c_void_p, host: int, size: int) -> None:
        _check(self._model.acl.aclrtMemcpy(device, size, host, size, _ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy(H2D)")

    def copy_out(self, host: int, device: ctypes.c_void_p, size: int) -> None:
        _check(self._model.acl.aclrtMemcpy(host, size, device, size, _ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy(D2H)")


def _scalar_word(ctype, value) -> int:
    """Mirror jit._scalar_launch_abi: sign-extend integers and pass FP32 by bit pattern."""
    scalar = ctype(value)
    if ctype is ctypes.c_float:
        return ctypes.c_uint32.from_buffer_copy(scalar).value
    return int(scalar.value)


def _launch_arguments(words: list) -> ctypes.Array:
    """Align the argument block so its placement cannot add a CAModel cache line read."""
    line_size = 64
    array_type = ctypes.c_uint64 * len(words)
    storage = ctypes.create_string_buffer(ctypes.sizeof(array_type) + line_size - 1)
    # from_buffer keeps storage alive and exposes only the ABI payload to rtKernelLaunch.
    arguments = array_type.from_buffer(storage, -ctypes.addressof(storage) % line_size)
    arguments[:] = words
    return arguments


def _prepare_arguments(plan, args, cpu):
    """Validate all arguments before binding the model or copying any buffers."""
    words = pack_launch_args(plan, args, stream_device=cpu)
    transfers = []
    # Only rewrite parameter slots. The dynamic dimensions already follow in ABI order.
    for slot in plan.slots:
        i = slot.index
        arg = args[i]
        if slot.scalar_spec is not None:
            words[i] = _scalar_word(slot.ctype, words[i])
        elif arg is None:
            words[i] = 0
        elif not arg.is_contiguous():
            raise InvalidArgument(f"CAModel argument '{slot.name}' must be contiguous")
        else:
            transfers.append((i, words[i], arg.nbytes))
    return words, transfers


def build_sim_entry(compiled, arch, plan):
    """Bind the static launch metadata once, without retaining the compiled kernel."""
    import torch

    if plan.window_indices:
        raise NotSupported("CAModel does not support pld.Window parameters")
    spec = pypto_impl.GetNpuArchSpec(arch)
    limit, simulator = spec["max_blocks"], spec["simulator"]
    path, name = compiled.lib_path, compiled.kernel_name
    output_indices = {i for i, param in enumerate(compiled.param_specs) if param.direction == TensorDirection.OUTPUT}
    cpu = torch.device("cpu")
    kernel = None

    def entry(args: tuple, block_dim: int, stream) -> None:
        nonlocal kernel
        if stream is not None:
            raise NotSupported("CAModel uses its own stream")
        # A direct JIT call uses zero as the automatic block count. CAModel has no board to query.
        blocks = block_dim or 1
        if not 1 <= blocks <= limit:
            raise NotSupported(f"Arch {arch} supports up to {limit} blocks, got block_dim={block_dim}")
        if plan.has_tiling:
            args = _pack_tiling_arg(args, index=plan.tiling_index, device=cpu)
        words, transfers = _prepare_arguments(plan, args, cpu)
        buffers = {}
        outputs = {}
        with _model_lock, ExitStack() as cleanup:
            # Precompilation needs no simulator. Bind once on the first actual launch.
            if kernel is None:
                kernel = SimKernel(path, name, simulator)
            for i, host, size in transfers:
                # Identical host ranges share a device allocation and at most one copy back.
                key = (host, size)
                ptr = buffers.get(key)
                if ptr is None:
                    ptr = kernel.allocate(size)
                    cleanup.callback(kernel.free, ptr)
                    kernel.copy_in(ptr, host, size)
                    buffers[key] = ptr
                words[i] = ptr.value
                if i in output_indices:
                    outputs[key] = ptr
            kernel.run(_launch_arguments(words), blocks)
            for (host, size), ptr in outputs.items():
                kernel.copy_out(host, ptr, size)

    return entry
