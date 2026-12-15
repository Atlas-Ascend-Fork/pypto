/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FRAMEWORK_SRC_INTERFACE_OPERATION_CONV_CONV_UTILS_H
#define FRAMEWORK_SRC_INTERFACE_OPERATION_CONV_CONV_UTILS_H

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "tilefwk/tensor.h"
#include "interface/operation/operation_impl.h"
#include "tilefwk/tilefwk_error.h"

namespace npu {
namespace tile_fwk {
namespace Conv {

int64_t ConvComputeHo(const Tensor& inputTensor, const Tensor& weightTensor, const ConvAttrParam& attrParam);
int64_t ConvComputeWo(const Tensor& inputTensor, const Tensor& weightTensor, const ConvAttrParam& attrParam);
int64_t ConvComputeDo(const Tensor& inputTensor, const Tensor& weightTensor, const ConvAttrParam& attrParam);

SymbolicScalar ConvComputeValidHo(const Tensor& inputTensor, const Tensor& weightTensor,
                                  const ConvAttrParam& attrParam);
SymbolicScalar ConvComputeValidWo(const Tensor& inputTensor, const Tensor& weightTensor,
                                  const ConvAttrParam& attrParam);
SymbolicScalar ConvComputeValidDo(const Tensor& inputTensor, const Tensor& weightTensor,
                                  const ConvAttrParam& attrParam);

void CheckConvOperands(DataType outType, const Tensor& inputTensor, const Tensor& weightTensor,
                       const Tensor& biasTensor, ConvAttrParam& attrParam);

void CheckTileTiling(DataType outType, const Tensor& inputTensor, const Tensor& weightTensor,
                     const ConvAttrParam& attrParam);

void CheckL1SizeTiling(DataType outType, const Tensor& inputTensor, const Tensor& weightTensor,
                       const Tensor& biasTensor, const ConvAttrParam& attrParam);

// ==== conv 校验公共工具 (conv/convbp 共用) ====
inline int64_t ConvAlignB(int64_t a, int64_t b)
{
    if (b == 0) {
        return 0;
    }
    return ((a + b - 1) / b) * b;
}

inline void CheckValueRange(int64_t value, const std::string& name, int64_t min, int64_t max,
                            const std::string& formula = "")
{
    std::ostringstream oss;
    oss << "Invalid " << name << ":" << value << ", expected range [" << min << "," << max << "].";
    if (!formula.empty()) {
        oss << "Formula: " << formula;
    }
    CHECK(ExternalError::OUT_OF_RANGE, value >= min && value <= max) << oss.str();
}

inline void CheckAlignment(int64_t value, int64_t alignment, const std::string& valueName)
{
    CHECK(ExternalError::INVALID_VAL, alignment != 0)
        << "Invalid alignment for " << valueName << ": alignment=" << alignment << ", expected non-zero.";
    CHECK(ExternalError::INVALID_VAL, value % alignment == 0)
        << "Invalid " << valueName << ":" << value << ", requires " << alignment << "-element alignment.";
}

inline void CheckDimensionRange(const std::vector<int64_t>& vec, const std::string& name, int minVal, int maxVal)
{
    for (size_t i = 0; i < vec.size(); ++i) {
        CHECK(ExternalError::OUT_OF_RANGE, vec[i] >= minVal && vec[i] <= maxVal)
            << "The value of the " << i << "-th dimension of " << name << " must be in the range [" << minVal << ","
            << maxVal << "]. Current value:" << vec[i] << ".";
    }
}

} // namespace Conv
} // namespace tile_fwk
} // namespace npu

#endif // FRAMEWORK_SRC_INTERFACE_OPERATION_CONV_CONV_UTILS_H
