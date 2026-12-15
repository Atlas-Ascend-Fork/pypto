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
 * \file pld_backend.h
 * \brief Device backend interface for pypto_comm manager layer.
 *
 * Pures the manager (Registry + WindowSpec/Key/Options parsing + window
 * lifecycle) away from CANN device calls so the same sources compile under
 * both device builds and CPU-only / coverage builds.
 *
 * Two implementations of the six AclRt wrappers exist:
 *   - pld_window.cpp  (BUILD_WITH_CANN=ON): real calls into the CANN SDK
 *   - pld_backend_stub.cpp (BUILD_WITH_CANN=OFF): std::malloc + a fixed device id,
 *     enough to exercise the full manager code path in unit tests.
 *
 * Every manager source unconditionally #includes this header; the linker
 * picks the matching translation unit via CMakeLists generator expressions.
 */

#ifndef PYPTO_COMM_PLD_BACKEND_H
#define PYPTO_COMM_PLD_BACKEND_H

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Positive return means success. Codes mirror ACL_* / PYPTO_COMM_* conventions
// so manager.cpp can treat them uniformly without a second mapping layer.
#define PLD_BACKEND_OK 0
#define PLD_BACKEND_FAIL -1

// aclrtGetDevice: place current device id in *deviceId (0 for CPU/stub builds).
int32_t PldBackendGetDevice(int32_t* deviceId);

// aclrtSetDevice: bind to device id. No-op on CPU/stub builds.
int32_t PldBackendSetDevice(int32_t deviceId);

// aclrtMalloc: allocate device memory (host heap on CPU/stub builds).
int32_t PldBackendMalloc(void** devPtr, uint64_t size, int32_t policy);

// aclrtFree: release device memory (std::free on CPU/stub builds).
int32_t PldBackendFree(void* devPtr);

// aclrtMemset: fill device memory (std::memset on CPU/stub builds).
int32_t PldBackendMemset(void* devPtr, uint64_t maxCount, int32_t value, uint64_t count);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // PYPTO_COMM_PLD_BACKEND_H
