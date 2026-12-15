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
 * pkg_inc/base where dlog_pub.h lives). When BUILD_WITH_CANN is off we fall back
 * to fprintf to stderr so the translation unit still compiles standalone.
 */

#ifndef PYPTO_COMM_PLD_LOG_H
#define PYPTO_COMM_PLD_LOG_H

#include <cstdarg>
#include <cstdio>

namespace pypto {
namespace pld {

#ifdef BUILD_WITH_CANN

// Match libascendalog C++ exports (Findslog sets this via INTERFACE_COMPILE_DEFINITIONS).
#ifndef LOG_CPP
#define LOG_CPP
#endif
#ifndef PROCESS_LOG
#define PROCESS_LOG
#endif
#include "dlog_pub.h"

inline constexpr int32_t kPldLogModule = PYPTO;

inline void __attribute__((format(printf, 2, 0))) LogAt(int32_t level, const char* fmt, va_list args)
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

inline void __attribute__((format(printf, 1, 2))) LogDebug(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    LogAt(DLOG_DEBUG, fmt, args);
    va_end(args);
}

inline void __attribute__((format(printf, 1, 2))) LogInfo(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    LogAt(DLOG_INFO, fmt, args);
    va_end(args);
}

inline void __attribute__((format(printf, 1, 2))) LogWarn(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    LogAt(DLOG_WARN, fmt, args);
    va_end(args);
}

inline void __attribute__((format(printf, 1, 2))) LogError(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    LogAt(DLOG_ERROR, fmt, args);
    va_end(args);
}

#else // !BUILD_WITH_CANN
// Minimal fprintf stub: dlog macros (DLOG_DEBUG etc.) are not available without
// CANN SDK, so we use our own level constants and a single fprintf backend.
inline constexpr int32_t kLogLevelError = 3;
inline constexpr int32_t kLogLevelWarn = 2;
inline constexpr int32_t kLogLevelInfo = 1;
inline constexpr int32_t kLogLevelDebug = 0;

inline void __attribute__((format(printf, 2, 0))) LogAt(int32_t /*level*/, const char* fmt, va_list args)
{
    // Render the message first: passing a non-literal format string on to a printf-family
    // call trips -Wformat-nonliteral (clang -Werror), and the prefix stays a literal here.
    char body[512];
    std::vsnprintf(body, sizeof(body), fmt, args);
    std::fprintf(stderr, "[pld_window] %s\n", body);
}

inline void __attribute__((format(printf, 1, 2))) LogDebug(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    LogAt(kLogLevelDebug, fmt, args);
    va_end(args);
}

inline void __attribute__((format(printf, 1, 2))) LogInfo(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    LogAt(kLogLevelInfo, fmt, args);
    va_end(args);
}

inline void __attribute__((format(printf, 1, 2))) LogWarn(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    LogAt(kLogLevelWarn, fmt, args);
    va_end(args);
}

inline void __attribute__((format(printf, 1, 2))) LogError(const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    LogAt(kLogLevelError, fmt, args);
    va_end(args);
}

#endif // BUILD_WITH_CANN

} // namespace pld
} // namespace pypto

#endif // PYPTO_COMM_PLD_LOG_H
