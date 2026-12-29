# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public ACL transport for sanitizer stream waits and recovery."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
import ctypes
from dataclasses import dataclass
from math import ceil
import os
import threading
import time
from typing import TypeVar

ACL_SUCCESS = 0
ACL_WAIT_TIMEOUT = 107019
ACL_STREAM_SYNC_TIMEOUT = 507046
_ACL_WAIT_RETRY_DELAY_S = 0.005
_ACL_DEVICE_TO_HOST = 2
_ACL_MAX_TIMEOUT_MS = (1 << 31) - 1

_T = TypeVar("_T")


@dataclass(frozen=True)
class WaitResult:
    kind: str
    status: int | None
    elapsed_ms: int


def _bind(lib: ctypes.CDLL, name: str, *argtypes):
    function = getattr(lib, name, None)
    if function is not None:
        function.argtypes = argtypes
        function.restype = ctypes.c_int32
    return function


def stream_handle(stream) -> ctypes.c_void_p:
    handle = getattr(stream, "_as_parameter_", stream)
    if isinstance(handle, ctypes.c_void_p):
        return handle
    return ctypes.c_void_p(handle)


class AclRecovery:
    """Resolve recovery capabilities without initializing an ACL context."""

    def __init__(self) -> None:
        self._worker_condition = threading.Condition()
        self._active_contexts: set[int] = set()
        self.reason = "libascendcl.so is not loaded"
        self._lib = None
        self._sync = self._memcpy = self._get_op_timeout = None
        self._get_context = self._set_context = None

        candidates = ["libascendcl.so"]
        if ascend_home := os.environ.get("ASCEND_HOME_PATH"):
            candidates.insert(0, os.path.join(ascend_home, "lib64", "libascendcl.so"))
        for candidate in candidates:
            try:
                lib = ctypes.CDLL(candidate)
            except OSError as exc:
                self.reason = str(exc)
                continue

            required = (
                ("aclrtSynchronizeStreamWithTimeout", (ctypes.c_void_p, ctypes.c_int32)),
                ("aclrtMemcpy", (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)),
                ("aclrtGetCurrentContext", (ctypes.POINTER(ctypes.c_void_p),)),
                ("aclrtSetCurrentContext", (ctypes.c_void_p,)),
            )
            functions = [_bind(lib, name, *argtypes) for name, argtypes in required]
            missing = [name for (name, _), function in zip(required, functions) if function is None]
            if missing:
                self.reason = f"missing ACL symbols: {', '.join(missing)}"
                continue
            self._lib = lib
            self._sync, self._memcpy, self._get_context, self._set_context = functions
            self._get_op_timeout = _bind(lib, "aclrtGetOpExecuteTimeout", ctypes.POINTER(ctypes.c_uint32))
            self.reason = ""
            break

    @property
    def available(self) -> bool:
        return self._sync is not None

    def op_execute_timeout_ms(self) -> int | None:
        if self._get_op_timeout is None:
            return None
        value = ctypes.c_uint32()
        return value.value if self._get_op_timeout(ctypes.byref(value)) == ACL_SUCCESS else None

    def wait_for_stream(self, stream, *, deadline_ms: int) -> WaitResult:
        if not self.available:
            return WaitResult("UNAVAILABLE", None, 0)
        if not 0 < deadline_ms <= _ACL_MAX_TIMEOUT_MS:
            raise ValueError(f"ACL deadline must be in [1, {_ACL_MAX_TIMEOUT_MS}] milliseconds")

        started = time.monotonic()
        deadline = started + deadline_ms / 1000
        handle = stream_handle(stream)
        timeout_ms = deadline_ms
        while True:
            status = int(self._sync(handle, timeout_ms))
            now = time.monotonic()
            if status not in (ACL_WAIT_TIMEOUT, ACL_STREAM_SYNC_TIMEOUT) or now >= deadline:
                break
            time.sleep(min(_ACL_WAIT_RETRY_DELAY_S, deadline - now))
            now = time.monotonic()
            if now >= deadline:
                break
            timeout_ms = min(ceil((deadline - now) * 1000), deadline_ms)

        elapsed_ms = int((now - started) * 1000)
        if status == ACL_SUCCESS:
            kind = "COMPLETED"
        elif status in (ACL_WAIT_TIMEOUT, ACL_STREAM_SYNC_TIMEOUT):
            kind = "TIMEOUT"
        else:
            kind = "FAILED"
        return WaitResult(kind, status, elapsed_ms)

    def run_bounded(self, operation: Callable[[], _T], timeout_ms: int, *, keepalive=None) -> _T:
        """Run one recovery transaction in the calling thread's ACL context."""
        if timeout_ms <= 0:
            raise ValueError("ACL recovery timeout must be positive")
        if self._get_context is None or self._set_context is None:
            raise RuntimeError("ACL recovery requires aclrtGetCurrentContext and aclrtSetCurrentContext")

        deadline = time.monotonic() + timeout_ms / 1000
        context = ctypes.c_void_p()
        status = int(self._get_context(ctypes.byref(context)))
        if status != ACL_SUCCESS or not context:
            raise RuntimeError(f"aclrtGetCurrentContext failed to obtain a context: {status}")
        context_id = context.value
        outcome: Future[_T] = Future()

        def release_context() -> None:
            with self._worker_condition:
                self._active_contexts.remove(context_id)
                self._worker_condition.notify_all()

        def invoke(_owner) -> None:
            try:
                status = int(self._set_context(context))
                if status != ACL_SUCCESS:
                    raise RuntimeError(f"aclrtSetCurrentContext failed: {status}")
                if time.monotonic() >= deadline:
                    raise TimeoutError("ACL recovery deadline elapsed before starting the operation")
                outcome.set_result(operation())
            except BaseException as exc:
                outcome.set_exception(exc)
            finally:
                release_context()

        worker = threading.Thread(target=invoke, args=(keepalive,), daemon=True, name="pypto-sanitizer-recovery")
        with self._worker_condition:
            available = self._worker_condition.wait_for(
                lambda: context_id not in self._active_contexts, timeout=max(0, deadline - time.monotonic()))
            if not available or time.monotonic() >= deadline:
                raise TimeoutError("ACL recovery deadline elapsed waiting for a free worker in this context")
            self._active_contexts.add(context_id)
        try:
            worker.start()
        except BaseException:
            release_context()
            raise
        try:
            return outcome.result(timeout=max(0, deadline - time.monotonic()))
        except FutureTimeoutError as exc:
            raise TimeoutError(f"ACL recovery exceeded {timeout_ms} ms") from exc

    def copy_device_to_host(self, device_ptr: int, size: int) -> bytes:
        """Copy an exact byte range under the recovery worker's ACL context."""
        if self._memcpy is None:
            raise RuntimeError("aclrtMemcpy is unavailable for sanitizer recovery")
        if size < 0:
            raise ValueError("copy size must be non-negative")
        if size == 0:
            return b""
        host = ctypes.create_string_buffer(size)
        status = int(self._memcpy(host, size, ctypes.c_void_p(device_ptr), size, _ACL_DEVICE_TO_HOST))
        if status != ACL_SUCCESS:
            raise RuntimeError(f"aclrtMemcpy DEVICE_TO_HOST failed: {status}")
        return host.raw


_ACL_RECOVERY_LOCK = threading.Lock()
_acl_recovery: AclRecovery | None = None


def get_acl_recovery() -> AclRecovery:
    """Return the process-local recovery transport."""
    global _acl_recovery
    # All callers must share the same active-context set, even on first use.
    with _ACL_RECOVERY_LOCK:
        if _acl_recovery is None:
            _acl_recovery = AclRecovery()
        return _acl_recovery
