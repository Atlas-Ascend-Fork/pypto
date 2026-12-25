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
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "ir/type.h"
#include "pypto_pro/backend/common/cann_runtime.h"

namespace pypto::ir {
class Function;
class Var;
} // namespace pypto::ir

namespace pypto::runtime {

using backend::KernelParamKind;

struct KernelParamSpec {
    std::string name;
    KernelParamKind kind;
    ir::DataType dtype;           // UINT8 for parameters passed as raw bytes.
    std::vector<int64_t> shape{}; // Tensor dims: fixed extent or -(dynamic slot + 1).
    ir::StructTypePtr structType = nullptr;

    size_t pack = 1; // Logical elements per storage unit on the last axis.

    size_t structBytes = 0; // Minimum contiguous buffer size in bytes.
    size_t alignment = 1;   // Required address alignment in bytes.
};

inline std::string ArgLabel(const KernelParamSpec& param, size_t index)
{
    return "arg[" + std::to_string(index) + "] '" + param.name + "': ";
}

// Native values read from one invocation. No Python objects or kernel-specific checks here.
struct RuntimeArg {
    enum Kind { None, Tensor, Window, Boolean, Integer, Float };
    Kind kind;
    uint64_t value;
    uint64_t device;
    uint32_t dlpackType;    // DLPack dtype key of the tensor.
    std::string torchDtype; // Torch dtype name, e.g. "torch.float16"; set when the key is ambiguous.
    size_t rank;
    const int64_t* shape; // Borrowed for this argument's validation only.
    size_t bytes;
};

// Shared ABI description. Only SIMD signatures prepare native validation and packing.
struct KernelSignature {
    explicit KernelSignature(const ir::Function& function);
    // Only dtype mismatches return false so the adapter can report the actual Torch type.
    [[nodiscard]] bool ValidateLaunchArg(const RuntimeArg& arg, size_t index) const;
    // Writes one argument word and packs the tensor's dynamic dimensions into the packet tail.
    void PackLaunchArg(const RuntimeArg& arg, size_t index, uint64_t* args) const;

    std::string name;
    std::vector<KernelParamSpec> params;
    size_t dynamicDimCount = 0; // Dynamic extents in the packet tail, in tensor and axis order.

private:
    void ValidateScalar(const RuntimeArg& arg, size_t index) const;
    void ValidateShape(const RuntimeArg& arg, size_t index) const;
    void PackDynamicDims(const RuntimeArg& arg, size_t index, uint64_t* dynamicDimValues) const;
    KernelParamSpec ExtractKernelParamSpec(const ir::Var& var);
};

class LaunchArgBuffer {
public:
    LaunchArgBuffer(const KernelSignature& signature, size_t count);
    LaunchArgBuffer(const LaunchArgBuffer&) = delete;
    LaunchArgBuffer& operator=(const LaunchArgBuffer&) = delete;

    uint64_t* packedArgs;

private:
    std::vector<uint64_t> args;
};

struct KernelLaunchEntry {
    std::shared_ptr<const KernelSignature> signature;
    void* call = nullptr;

    int64_t LaunchKernel(uint32_t blocks, void* stream, uint64_t* packedArgs) const;
};

KernelLaunchEntry BindKernelLaunchEntry(const std::string& libPath,
                                        const std::shared_ptr<const KernelSignature>& signature);
} // namespace pypto::runtime
