#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""OPC info logging ported from ASC, including its native loading and fallback behavior."""

import ctypes
import inspect
import logging
import os
import sys


def _load_slog():
    try:
        return ctypes.cdll.LoadLibrary("libunified_dlog.so")
    except OSError:
        ld_path = os.getenv("LD_LIBRARY_PATH")
        if ld_path is not None:
            for path in ld_path.split(":"):
                target_path = os.path.join(path, "libunified_dlog.so")
                if os.path.isfile(target_path):
                    library = ctypes.cdll.LoadLibrary(target_path)
                    print("Successfully loaded libunified_dlog.so")
                    return library
        print("[Warning]Can not find libunified_dlog.so")
        return None


IS_USE_SLOG = True
try:
    S_LOGGER = _load_slog()
except BaseException:
    IS_USE_SLOG = False

    LOGGER = logging.getLogger("TBE_AUTOSCHEDULE")
    LOGGER.propagate = 0
    LOGGER.setLevel(logging.INFO)

    # ASC backend imports may have already configured this named logger.
    if not LOGGER.handlers:
        STREAM_HANDLER = logging.StreamHandler(stream=sys.stdout)
        STREAM_HANDLER.setLevel(logging.INFO)
        STREAM_HANDLER.setFormatter(logging.Formatter("[%(levelname)s][%(asctime)s]%(message)s"))
        LOGGER.addHandler(STREAM_HANDLER)


def info(log_msg, *log_paras):
    """Record an INFO message with the ASC caller prefix."""
    line_no = inspect.currentframe().f_back.f_lineno
    funcname = inspect.currentframe().f_back.f_code.co_name
    co_filename = inspect.currentframe().f_back.f_code.co_filename
    filename = os.path.basename(co_filename)
    log_str = "[%s:%d][%s] " % (filename, line_no, funcname)
    if log_paras:
        log_msg = log_msg % log_paras
    log_all_msg = log_str + log_msg

    if IS_USE_SLOG:
        if S_LOGGER is not None:
            # ASC uses TBE module 57 and INFO level 1.
            S_LOGGER.DlogRecord(
                ctypes.c_int(57), 1, ctypes.c_char_p(b"%s"), ctypes.c_char_p(log_all_msg.encode("utf-8"))
            )
    else:
        LOGGER.info(log_all_msg)
