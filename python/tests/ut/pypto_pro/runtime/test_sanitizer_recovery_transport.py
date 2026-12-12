# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import ctypes
from threading import Event, get_ident
import unittest
from unittest.mock import Mock, patch
from weakref import ref

from pypto_pro.runtime import sanitizer_recovery as recovery


class TestAclRecovery(unittest.TestCase):
    def setUp(self):
        self.lib = Mock(spec=[
            "aclrtSynchronizeStreamWithTimeout", "aclrtMemcpy",
            "aclrtGetCurrentContext", "aclrtSetCurrentContext",
        ])
        self.lib.aclrtSynchronizeStreamWithTimeout.return_value = 0
        self.lib.aclrtMemcpy.return_value = 0
        self.lib.aclrtGetCurrentContext.side_effect = self._get_context
        self.lib.aclrtSetCurrentContext.return_value = 0
        with patch.object(recovery.ctypes, "CDLL", return_value=self.lib):
            self.transport = recovery.AclRecovery()
        self.owner_thread = get_ident()

    def _get_context(self, out):
        self.assertEqual(get_ident(), self.owner_thread)
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = 0x9876
        return 0

    def test_wait_uses_full_deadline_and_classifies_native_status(self):
        for status, kind in [
            (0, "COMPLETED"),
            (507015, "FAILED"),
            (507034, "FAILED"),
            (207018, "FAILED"),
            (999999, "FAILED"),
        ]:
            with self.subTest(status=status):
                sync = self.lib.aclrtSynchronizeStreamWithTimeout
                sync.reset_mock()
                sync.return_value = status
                report = self.transport.wait_for_stream(0x1234, deadline_ms=5000)
                self.assertEqual((report.kind, report.status), (kind, status))
                sync.assert_called_once()
                raw_stream, timeout = sync.call_args.args
                self.assertEqual((raw_stream.value, timeout), (0x1234, 5000))

    def test_early_timeouts_are_retried_until_the_deadline(self):
        now = 0.0

        def sleep(seconds):
            nonlocal now
            now += seconds

        clock = Mock(monotonic=lambda: now, sleep=Mock(side_effect=sleep))
        for status in (recovery.ACL_WAIT_TIMEOUT, recovery.ACL_STREAM_SYNC_TIMEOUT):
            with self.subTest(status=status):
                now = 0.0
                sync = self.lib.aclrtSynchronizeStreamWithTimeout
                sync.reset_mock()
                sync.return_value = status
                with patch.object(recovery, "time", clock):
                    report = self.transport.wait_for_stream(0x1234, deadline_ms=20)
                self.assertEqual((report.kind, report.status, report.elapsed_ms), ("TIMEOUT", status, 20))
                self.assertGreater(sync.call_count, 1)

    def test_wait_retries_early_timeout_with_backoff_in_remaining_budget(self):
        now = 0.0

        def sleep(seconds):
            nonlocal now
            now += seconds

        sync = self.lib.aclrtSynchronizeStreamWithTimeout
        sync.side_effect = (recovery.ACL_WAIT_TIMEOUT,)
        clock = Mock(monotonic=lambda: now, sleep=Mock(side_effect=sleep))
        with patch.object(recovery, "time", clock):
            report = self.transport.wait_for_stream(0, deadline_ms=2)

        self.assertEqual(report, recovery.WaitResult("TIMEOUT", recovery.ACL_WAIT_TIMEOUT, 2))
        self.assertEqual(clock.sleep.call_args.args, (0.002,))
        sync.assert_called_once()

    def test_wait_retries_after_backoff_with_remaining_deadline(self):
        now = 0.0

        def sleep(seconds):
            nonlocal now
            now += seconds

        def sync_call(stream, timeout):
            nonlocal now
            if now == 0.0:
                now = 1.25
                return recovery.ACL_STREAM_SYNC_TIMEOUT
            return recovery.ACL_SUCCESS

        sync = self.lib.aclrtSynchronizeStreamWithTimeout
        sync.side_effect = sync_call
        clock = Mock(monotonic=lambda: now, sleep=Mock(side_effect=sleep))
        with patch.object(recovery, "time", clock):
            report = self.transport.wait_for_stream(0, deadline_ms=5000)

        self.assertEqual((report.kind, report.status), ("COMPLETED", recovery.ACL_SUCCESS))
        first, second = [call.args[1] for call in sync.call_args_list]
        self.assertEqual(first, 5000)
        self.assertLess(second, 3750)
        clock.sleep.assert_called_once()

    def test_device_execution_timeout_is_optional_and_preserves_native_units(self):
        self.assertIsNone(self.transport.op_execute_timeout_ms())
        self.lib = Mock()

        def timeout(out):
            ctypes.cast(out, ctypes.POINTER(ctypes.c_uint32))[0] = 12345
            return recovery.ACL_SUCCESS

        self.lib.aclrtGetOpExecuteTimeout.side_effect = timeout
        with patch.object(recovery.ctypes, "CDLL", return_value=self.lib):
            transport = recovery.AclRecovery()
        self.assertEqual(transport.op_execute_timeout_ms(), 12345)
        self.lib.aclrtGetOpExecuteTimeout.side_effect = None
        self.lib.aclrtGetOpExecuteTimeout.return_value = 1
        self.assertIsNone(transport.op_execute_timeout_ms())

    def test_missing_required_symbol_prevents_launch(self):
        required = (
            "aclrtSynchronizeStreamWithTimeout", "aclrtMemcpy", "aclrtGetCurrentContext", "aclrtSetCurrentContext",
        )
        for name in required:
            with self.subTest(name=name):
                partial_lib = Mock(spec=[symbol for symbol in required if symbol != name])
                with patch.object(recovery.ctypes, "CDLL", return_value=partial_lib):
                    transport = recovery.AclRecovery()
                self.assertFalse(transport.available)
                self.assertIn(name, transport.reason)
                self.assertEqual(transport.wait_for_stream(0, deadline_ms=5000),
                                 recovery.WaitResult("UNAVAILABLE", None, 0))

    def test_copy_runs_in_worker_with_originating_acl_context(self):
        calls = []

        def set_context(context):
            self.assertEqual(context.value, 0x9876)
            self.assertNotEqual(get_ident(), self.owner_thread)
            calls.append("context")
            return 0

        def copy(target, target_size, source, size, kind):
            self.assertEqual((target_size, source.value, size, kind), (3, 0x1357, 3, 2))
            calls.append("copy")
            ctypes.memmove(target, b"abc", size)
            return 0

        self.lib.aclrtSetCurrentContext.side_effect = set_context
        self.lib.aclrtMemcpy.side_effect = copy
        payload = self.transport.run_bounded(lambda: self.transport.copy_device_to_host(0x1357, 3), 1000)
        self.assertEqual(payload, b"abc")
        self.assertEqual(calls, ["context", "copy"])

    def test_worker_binding_error_prevents_copy(self):
        self.lib.aclrtSetCurrentContext.return_value = 107003
        with self.assertRaisesRegex(RuntimeError, "aclrtSetCurrentContext.*107003"):
            self.transport.run_bounded(lambda: self.transport.copy_device_to_host(1, 4), 1000)
        self.lib.aclrtMemcpy.assert_not_called()

    def test_copy_failure_reaches_caller(self):
        self.lib.aclrtMemcpy.return_value = 507015
        with self.assertRaisesRegex(RuntimeError, "aclrtMemcpy.*507015"):
            self.transport.run_bounded(lambda: self.transport.copy_device_to_host(1, 4), 1000)

    def test_bounded_worker_retains_copy_source_after_timeout(self):
        class Owner:
            pass

        source = Owner()
        source_ref = ref(source)
        release = Event()
        try:
            with self.assertRaises(TimeoutError):
                self.transport.run_bounded(lambda: release.wait(2), 100, keepalive=source)
            del source
            self.assertIsNotNone(source_ref())
            second = Mock()
            with self.assertRaisesRegex(TimeoutError, "free worker"):
                self.transport.run_bounded(second, 20)
            second.assert_not_called()
        finally:
            release.set()
        self.assertEqual(self.transport.run_bounded(lambda: 7, 1000), 7)
