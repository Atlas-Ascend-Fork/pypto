/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0.
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pypto_pro/runtime/torch_dlpack.h"

namespace pypto::runtime {

namespace {
constexpr TensorStorageType TENSOR_STORAGE_TYPES[] = {
    {ir::DataType::FP16, "torch.float16", EncodeDLPackDType(2, 16)},
    {ir::DataType::BF16, "torch.bfloat16", EncodeDLPackDType(4, 16)},
    {ir::DataType::FP32, "torch.float32", EncodeDLPackDType(2, 32)},
    {ir::DataType::FP64, "torch.float64", EncodeDLPackDType(2, 64)},
    {ir::DataType::INT4, "torch.uint8", EncodeDLPackDType(1, 8)},
    {ir::DataType::INT8, "torch.int8", EncodeDLPackDType(0, 8)},
    {ir::DataType::INT16, "torch.int16", EncodeDLPackDType(0, 16)},
    {ir::DataType::INT16, "torch.uint16", EncodeDLPackDType(1, 16)},
    {ir::DataType::INT32, "torch.int32", EncodeDLPackDType(0, 32)},
    {ir::DataType::INT64, "torch.int64", EncodeDLPackDType(0, 64)},
    {ir::DataType::UINT4, "torch.uint8", EncodeDLPackDType(1, 8)},
    {ir::DataType::UINT8, "torch.uint8", EncodeDLPackDType(1, 8)},
    {ir::DataType::UINT16, "torch.uint16", EncodeDLPackDType(1, 16)},
    {ir::DataType::UINT16, "torch.int16", EncodeDLPackDType(0, 16)},
    {ir::DataType::UINT32, "torch.uint32", EncodeDLPackDType(1, 32)},
    {ir::DataType::UINT32, "torch.int32", EncodeDLPackDType(0, 32)},
    {ir::DataType::UINT64, "torch.uint64", EncodeDLPackDType(1, 64)},
    {ir::DataType::BOOL, "torch.bool", EncodeDLPackDType(6, 8)},
    {ir::DataType::FP4, "torch.uint8", EncodeDLPackDType(1, 8)},
    {ir::DataType::FP4E2M1, "torch.uint8", EncodeDLPackDType(1, 8)},
    {ir::DataType::FP4E2M1, "torch.float4_e2m1fn_x2", EncodeDLPackDType(17, 4, 2)},
    {ir::DataType::FP4E1M2, "torch.uint8", EncodeDLPackDType(1, 8)},
    {ir::DataType::FP8E4M3FN, "torch.uint8", EncodeDLPackDType(1, 8)},
    {ir::DataType::FP8E4M3FN, "torch.float8_e4m3fn", EncodeDLPackDType(10, 8)},
    {ir::DataType::FP8E5M2, "torch.uint8", EncodeDLPackDType(1, 8)},
    {ir::DataType::FP8E5M2, "torch.float8_e5m2", EncodeDLPackDType(12, 8)},
    {ir::DataType::FP8E8M0, "torch.uint8", EncodeDLPackDType(1, 8)},
    {ir::DataType::FP8E8M0, "torch.float8_e8m0fnu", EncodeDLPackDType(14, 8)},
    {ir::DataType::HF4, "torch.uint8", EncodeDLPackDType(1, 8)},
    {ir::DataType::HF8, "torch.uint8", EncodeDLPackDType(1, 8)},
    {ir::DataType::HF4_SCALE, "torch.int32", EncodeDLPackDType(0, 32)},
};
} // namespace

bool IsTensorStorageTypeAllowed(ir::DataType dtype, uint32_t dlpackType, const std::string& torchDtype)
{
    bool hasStorageTypes = false;
    for (const auto& row : TENSOR_STORAGE_TYPES) {
        if (row.dtype != dtype) {
            continue;
        }
        hasStorageTypes = true;
        if (!torchDtype.empty() ? torchDtype == row.torchDtype : dlpackType == row.dlpackType) {
            return true;
        }
    }
    return !hasStorageTypes;
}

std::string FormatAllowedTorchDtypes(ir::DataType dtype)
{
    std::string torchDtypes;
    for (const auto& row : TENSOR_STORAGE_TYPES) {
        if (row.dtype != dtype) {
            continue;
        }
        if (!torchDtypes.empty()) {
            torchDtypes += " or ";
        }
        torchDtypes += row.torchDtype;
    }
    return torchDtypes;
}

} // namespace pypto::runtime
