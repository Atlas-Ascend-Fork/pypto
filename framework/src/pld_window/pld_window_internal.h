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
 * \file pld_window_internal.h
 * \brief Private mechanism declarations of libpypto_comm (not part of the C ABI).
 *
 * These entry points build one window explicitly and are only used by the manager
 * inside this library. They are marked hidden and must not be consumed by operators.
 * Public exports are solely the PYPTO_COMM_API symbols in pld_window.h (visibility-based).
 */

#ifndef PYPTO_COMM_WINDOW_INTERNAL_H
#define PYPTO_COMM_WINDOW_INTERNAL_H

#include "pypto/comm/pld_window.h"

#if defined(_WIN32)
#define PYPTO_COMM_HIDDEN
#else
#define PYPTO_COMM_HIDDEN __attribute__((visibility("hidden")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef void* PyptoCommWindowHandle;

// Creates a window handle. `layer` < 0 selects the top net layer. NULL on failure.
PYPTO_COMM_HIDDEN PyptoCommWindowHandle PyptoCommWindowCreate(int32_t rank, int32_t rankSize, const char* group,
                                                              const char* name, int32_t layer);

// Registers a local device region before Connect(). Tags are derived from the
// window name and the registration order ("<name>_mem<i>"), so every rank must
// call this the same number of times, in the same order.
PYPTO_COMM_HIDDEN int32_t PyptoCommWindowRegister(PyptoCommWindowHandle handle, int64_t ptr, int64_t size,
                                                  int32_t protocol);

// Optional: issuer jetty count (0 / absent: one per AIV core). Must be called
// between Create() and Connect().
PYPTO_COMM_HIDDEN int32_t PyptoCommWindowSetJetties(PyptoCommWindowHandle handle, int32_t jetties);

// All-rank collective: resolves peer regions and builds the device descriptor.
PYPTO_COMM_HIDDEN int32_t PyptoCommWindowConnect(PyptoCommWindowHandle handle);

// GM address of the device Window descriptor.
PYPTO_COMM_HIDDEN int64_t PyptoCommWindowDataPtr(PyptoCommWindowHandle handle);

// After Connect: jettyMode = PYPTO_COMM_JETTY_MODE_*; numJetties is the resolved count.
PYPTO_COMM_HIDDEN int32_t PyptoCommWindowGetJettyInfo(PyptoCommWindowHandle handle, int32_t* jettyMode,
                                                      int32_t* numJetties);

// Before Connect, on a payload region already added by Register: skip
// HcclCommMemReg for that pointer and reuse a peer table published by the
// domain pool. peerBases is indexed by rank and has one entry per rank of
// this window. memHandle is the HcclMemHandle from the window that first
// registered this buffer.
PYPTO_COMM_HIDDEN int32_t PyptoCommWindowAdoptPayload(PyptoCommWindowHandle handle, int64_t ptr,
                                                      const int64_t* peerBases, void* memHandle);

// After Connect, copy the payload region's peer bases and its HcclMemHandle
// onto the domain pool. Refuses an adopted region so the pool keeps the
// registration that actually called HcclCommMemReg. peerBases has one entry
// per rank of this window.
PYPTO_COMM_HIDDEN int32_t PyptoCommWindowExportPayload(PyptoCommWindowHandle handle, int64_t ptr, int64_t* peerBases,
                                                       void** memHandle);

// Best-effort teardown; the HCCL comm itself is owned by the process group.
PYPTO_COMM_HIDDEN void PyptoCommWindowDestroy(PyptoCommWindowHandle handle);

#ifdef __cplusplus
}
#endif

#endif // PYPTO_COMM_WINDOW_INTERNAL_H
