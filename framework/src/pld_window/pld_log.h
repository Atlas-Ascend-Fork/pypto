/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pld_log.h
 * \brief Host dlog helpers for libpypto_comm (module id PYPTO).
 *
 * Same CANN dlog API as device_log.h (`dlog_pub.h` / CheckLogLevel / DlogRecord).
 * Linked via cmake package `slog` -> libascendalog (Findslog pulls slog_headers =
 * pkg_inc/base where dlog_pub.h lives).
 */

#ifndef PYPTO_COMM_PLD_LOG_H
#define PYPTO_COMM_PLD_LOG_H

#include <cstdarg>
#include <cstdio>

// Match libascendalog C++ exports (Findslog sets this via INTERFACE_COMPILE_DEFINITIONS).
#ifndef LOG_CPP
#define LOG_CPP
#endif
#ifndef PROCESS_LOG
#define PROCESS_LOG
#endif
#include "dlog_pub.h"

namespace pypto {
namespace pld {

inline constexpr int32_t kPldLogModule = PYPTO;

inline void LogAt(int32_t level, const char* fmt, va_list args)
{
    // DlogRecord is weak in dlog_pub.h; skip if libascendalog did not resolve it.
    if (DlogRecord == nullptr) {
        return;
    }
    if (level != DLOG_ERROR && CheckLogLevel(kPldLogModule, level) != 1) {
        return;
    }
    // Prefix only; pass caller args straight through (no intermediate body).
    char fullFmt[MSG_LENGTH];
    const int written = std::snprintf(fullFmt, sizeof(fullFmt), "[pld_window] %s", fmt);
    // A truncated format can split a conversion specifier; log the original then.
    const char* useFmt = (written > 0 && static_cast<size_t>(written) < sizeof(fullFmt)) ? fullFmt : fmt;
    DlogVaList(kPldLogModule, level, useFmt, args);
}

inline void LogDebug(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    LogAt(DLOG_DEBUG, fmt, args);
    va_end(args);
}

inline void LogInfo(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    LogAt(DLOG_INFO, fmt, args);
    va_end(args);
}

inline void LogWarn(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    LogAt(DLOG_WARN, fmt, args);
    va_end(args);
}

inline void LogError(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    LogAt(DLOG_ERROR, fmt, args);
    va_end(args);
}

} // namespace pld
} // namespace pypto

#endif // PYPTO_COMM_PLD_LOG_H
