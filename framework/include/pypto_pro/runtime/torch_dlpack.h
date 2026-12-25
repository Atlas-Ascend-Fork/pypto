/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0.
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>
#include <string>

#include "core/dtype.h"

namespace pypto::runtime {

// Fields follow the DLPack tensor layout; keep their order and sizes.
struct TensorView {
    void* data;
    int32_t deviceType; // DLPack device type, e.g. 12 for NPU.
    int32_t deviceIndex;
    int32_t ndim;
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
    int64_t* shape;
    int64_t* strides;
    uint64_t byteOffset;
};

// Reads one tensor's metadata into a TensorView; returns 0 on success.
using TensorMetadataReader = int (*)(void*, TensorView*);

// DLPack 1.3 borrowed Tensor interface prefix. Keep fields in ABI order.
struct DLPackExchangeApiPrefix {
    uint32_t major;
    uint32_t minor;
    const void* previous;
    void (*allocate)();
    void (*exportManaged)();
    void (*importManaged)();
    TensorMetadataReader readTensorMetadata;
};

constexpr int32_t DLPACK_CPU = 1;
constexpr int32_t DLPACK_EXT_DEVICE = 12; // TorchNPU reports kDLExtDev.

constexpr uint64_t DeviceKey(int32_t type, int32_t index)
{
    return (static_cast<uint64_t>(static_cast<uint32_t>(type)) << 32) | static_cast<uint32_t>(index);
}

inline std::string FormatDeviceKey(uint64_t key)
{
    const auto type = key >> 32;
    if (type == DLPACK_CPU) {
        return "cpu";
    }
    return (type == DLPACK_EXT_DEVICE ? "npu:" : "device:") + std::to_string(static_cast<uint32_t>(key));
}

constexpr uint32_t EncodeDLPackDType(uint8_t code, uint8_t bits, uint16_t lanes = 1)
{
    return (static_cast<uint32_t>(code) << 24) | (static_cast<uint32_t>(bits) << 16) | lanes;
}

struct TensorStorageType {
    ir::DataType dtype;     // Kernel parameter dtype that accepts this storage.
    const char* torchDtype; // Torch dtype name, e.g. "torch.float16".
    uint32_t dlpackType;    // DLPack dtype code, bits and lanes.
};

// A logical dtype accepts several physical Torch/DLPack storage formats: one row per pair.
// A tensor argument matches a row by its Torch dtype name when known, otherwise by DLPack key.
// Dtypes without a row accept any storage.
bool IsTensorStorageTypeAllowed(ir::DataType dtype, uint32_t dlpackType, const std::string& torchDtype);

// The accepted Torch dtype names joined with " or ", for diagnostics.
std::string FormatAllowedTorchDtypes(ir::DataType dtype);

} // namespace pypto::runtime
