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
 * \file pld_backend.cpp
 * \brief Device backend for pypto_comm — real (CANN) or stub (CPU-only).
 *
 * Six thin wrappers that isolate the manager layer (Registry + Key/Options
 * parsing + window lifecycle) from the concrete device runtime. Two variants
 * selectable at compile time via BUILD_WITH_CANN:
 *
 *   ON  → Real CANN SDK calls (aclrtGetDevice, aclrtMalloc, ...)
 *   OFF → stdlib fallbacks   (always returns OK; malloc/free on the host heap)
 *
 * Keeping both under one #ifdef makes the contract obvious: any function the
 * manager calls has exactly two implementations, linked by CMakeLists via the
 * same single source object. No extra .cpp files, no generator-expr tricks.
 */

#include "pld_backend.h"

#ifdef BUILD_WITH_CANN
#include "acl/acl.h"
#endif // BUILD_WITH_CANN

#include <cstdint>
#include <cstdlib>
#include <cstring>

extern "C" {

// ---------------------------------------------------------------------------
// PldBackendGetDevice
// ---------------------------------------------------------------------------
int32_t PldBackendGetDevice(int32_t* deviceId)
{
#ifdef BUILD_WITH_CANN
    if (deviceId == nullptr) {
        return PLD_BACKEND_FAIL;
    }
    return (aclrtGetDevice(deviceId) == ACL_SUCCESS) ? PLD_BACKEND_OK : PLD_BACKEND_FAIL;
#else
    if (deviceId == nullptr) {
        return PLD_BACKEND_FAIL;
    }
    *deviceId = 0;
    return PLD_BACKEND_OK;
#endif
}

// ---------------------------------------------------------------------------
// PldBackendSetDevice
// ---------------------------------------------------------------------------
int32_t PldBackendSetDevice(int32_t deviceId)
{
#ifdef BUILD_WITH_CANN
    return (aclrtSetDevice(deviceId) == ACL_SUCCESS) ? PLD_BACKEND_OK : PLD_BACKEND_FAIL;
#else
    (void)deviceId;
    return PLD_BACKEND_OK;
#endif
}

// ---------------------------------------------------------------------------
// PldBackendMalloc
// ---------------------------------------------------------------------------
int32_t PldBackendMalloc(void** devPtr, uint64_t size, int32_t policy)
{
    if (devPtr == nullptr || size == 0) {
        return PLD_BACKEND_FAIL;
    }
#ifdef BUILD_WITH_CANN
    return (aclrtMalloc(devPtr, static_cast<size_t>(size), static_cast<aclrtMemMallocPolicy>(policy)) == ACL_SUCCESS) ?
               PLD_BACKEND_OK :
               PLD_BACKEND_FAIL;
#else
    (void)policy;
    *devPtr = std::malloc(static_cast<size_t>(size));
    return (*devPtr != nullptr) ? PLD_BACKEND_OK : PLD_BACKEND_FAIL;
#endif
}

// ---------------------------------------------------------------------------
// PldBackendFree
// ---------------------------------------------------------------------------
int32_t PldBackendFree(void* devPtr)
{
    if (devPtr == nullptr) {
        return PLD_BACKEND_FAIL;
    }
#ifdef BUILD_WITH_CANN
    return (aclrtFree(devPtr) == ACL_SUCCESS) ? PLD_BACKEND_OK : PLD_BACKEND_FAIL;
#else
    std::free(devPtr);
    return PLD_BACKEND_OK;
#endif
}

// ---------------------------------------------------------------------------
// PldBackendMemset
// ---------------------------------------------------------------------------
int32_t PldBackendMemset(void* devPtr, uint64_t maxCount, int32_t value, uint64_t count)
{
    if (devPtr == nullptr) {
        return PLD_BACKEND_FAIL;
    }
    if (count > maxCount) {
        return PLD_BACKEND_FAIL;
    }
#ifdef BUILD_WITH_CANN
    return (aclrtMemset(devPtr, static_cast<size_t>(maxCount), value, static_cast<size_t>(count)) == ACL_SUCCESS) ?
               PLD_BACKEND_OK :
               PLD_BACKEND_FAIL;
#else
    std::memset(devPtr, value, static_cast<size_t>(count));
    return PLD_BACKEND_OK;
#endif
}

} // extern "C"
