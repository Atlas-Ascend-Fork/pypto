/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>

#if defined(__CCE_AICORE__)
#define PYPTO_TENSOR_WRAPPER_GM_QUALIFIER __gm__
#define PYPTO_TENSOR_WRAPPER_FUNCTION_QUALIFIER __aicore__
#else
#define PYPTO_TENSOR_WRAPPER_GM_QUALIFIER
#define PYPTO_TENSOR_WRAPPER_FUNCTION_QUALIFIER
#endif

namespace pypto {

// A logical GM value can have more axes than a single PTO transfer.
template <typename T, int Rank, bool HasStride = true>
struct TensorWrapper {
    PYPTO_TENSOR_WRAPPER_GM_QUALIFIER T* ptr;
    int64_t shape[Rank];
    int64_t stride[Rank];

    PYPTO_TENSOR_WRAPPER_FUNCTION_QUALIFIER inline PYPTO_TENSOR_WRAPPER_GM_QUALIFIER T* data() const { return ptr; }
    PYPTO_TENSOR_WRAPPER_FUNCTION_QUALIFIER inline int64_t GetShape(int axis) const { return shape[axis]; }
    PYPTO_TENSOR_WRAPPER_FUNCTION_QUALIFIER inline int64_t GetStride(int axis) const { return stride[axis]; }
};

// NZ and HiF4 transfers derive physical strides from the full shape.
template <typename T, int Rank>
struct TensorWrapper<T, Rank, false> {
    PYPTO_TENSOR_WRAPPER_GM_QUALIFIER T* ptr;
    int64_t shape[Rank];

    PYPTO_TENSOR_WRAPPER_FUNCTION_QUALIFIER inline PYPTO_TENSOR_WRAPPER_GM_QUALIFIER T* data() const { return ptr; }
    PYPTO_TENSOR_WRAPPER_FUNCTION_QUALIFIER inline int64_t GetShape(int axis) const { return shape[axis]; }
};

} // namespace pypto

#undef PYPTO_TENSOR_WRAPPER_FUNCTION_QUALIFIER
#undef PYPTO_TENSOR_WRAPPER_GM_QUALIFIER
