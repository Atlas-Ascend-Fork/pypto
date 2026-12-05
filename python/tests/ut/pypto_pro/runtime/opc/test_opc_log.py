#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""OPC info compatibility tests without an installed CANN runtime."""

import ctypes
import importlib.util
import inspect
import logging
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


@pytest.fixture
def load_log(monkeypatch):
    logger = logging.getLogger("TBE_AUTOSCHEDULE")
    original_level, original_propagate = logger.level, logger.propagate
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)

    def load(loader):
        monkeypatch.setattr(ctypes.cdll, "LoadLibrary", loader)
        path = Path(__file__).resolve().parents[5] / "pypto_pro/runtime/opc/_log.py"
        spec = importlib.util.spec_from_file_location("_pypto_opc_log_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    yield load
    for handler in logger.handlers:
        handler.close()
    logger.setLevel(original_level)
    logger.propagate = original_propagate


def test_info_uses_safe_native_format_and_caller_prefix(load_log):
    record = Mock()
    module = load_log(Mock(return_value=SimpleNamespace(DlogRecord=record)))
    line = inspect.currentframe().f_lineno + 1
    module.info("%s: %d keys, 100%% 完成", "/tmp/%s/%n/kernel", 2)
    record.assert_called_once()
    module_id, level, fmt, payload = record.call_args.args
    assert (module_id.value, level) == (57, 1)
    assert fmt.value == b"%s"
    assert payload.value.decode("utf-8") == (
        f"[test_opc_log.py:{line}][test_info_uses_safe_native_format_and_caller_prefix] "
        "/tmp/%s/%n/kernel: 2 keys, 100% 完成"
    )


def test_missing_library_warns_and_skips_info(load_log, capsys):
    module = load_log(Mock(side_effect=OSError("missing library")))
    assert module.IS_USE_SLOG
    assert module.S_LOGGER is None
    assert capsys.readouterr().out == "[Warning]Can not find libunified_dlog.so\n"
    module.info("skipped")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("level", [None, "1", "3"])
def test_initialization_exception_uses_original_info_fallback(load_log, monkeypatch, capsys, level):
    if level is None:
        monkeypatch.delenv("ASCEND_GLOBAL_LOG_LEVEL", raising=False)
    else:
        monkeypatch.setenv("ASCEND_GLOBAL_LOG_LEVEL", level)
    module = load_log(Mock(side_effect=RuntimeError("initialization failed")))
    assert not module.IS_USE_SLOG
    module.info("fallback %s", "probe")
    assert capsys.readouterr().out.count("fallback probe") == 1


def test_fallback_reuses_existing_asc_handler(load_log, capsys):
    logger = logging.getLogger("TBE_AUTOSCHEDULE")
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    logger.addHandler(handler)

    module = load_log(Mock(side_effect=RuntimeError("initialization failed")))
    module.info("local fallback probe")
    logger.info("ASC fallback probe")
    output = capsys.readouterr().out
    assert output.count("local fallback probe") == 1
    assert output.count("ASC fallback probe") == 1


def test_native_library_search_uses_original_linux_path_rules(load_log, monkeypatch, capsys):
    library = SimpleNamespace()
    loader = Mock(side_effect=[OSError(), library])
    monkeypatch.setenv("LD_LIBRARY_PATH", "/cann/missing:/cann/installed")
    target = os.path.join("/cann/installed", "libunified_dlog.so")
    monkeypatch.setattr(os.path, "isfile", lambda path: path == target)
    module = load_log(loader)
    assert module.S_LOGGER is library
    assert loader.call_args_list == [call("libunified_dlog.so"), call(target)]
    assert capsys.readouterr().out == "Successfully loaded libunified_dlog.so\n"
