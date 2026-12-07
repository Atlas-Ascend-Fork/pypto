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
#include <algorithm>
#include <any>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/any_cast.h"
#include "ir/core.h"
#include "ir/expr.h"
#include "ir/reflection/field_traits.h"
#include "ir/stmt.h"
#include "ir/type.h"

namespace pypto {
namespace ir {

inline constexpr char kLocalAttr[] = "local";

inline constexpr char kMaxThreadsAttr[] = "max_threads";

/**
 * \brief Function type classification
 *
 * Categorizes functions by their execution context and purpose:
 * - Opaque: Unspecified (default)
 * - Orchestration: Runs on host/AICPU for control flow and dependency analysis
 * - InCore: Sub-graph on specific AICore
 * - Helper: Scalar helper callable from a kernel
 * - SimtVF: 3510 SIMT vector
 * function launched from an AIV kernel
 * - SimtCallee: 3510 SIMT helper callable from a SimtVF or another SimtCallee
 * - SimtKernel: 3510 SIMT kernel launched directly from host
 * - SimdVF: 3510 SIMD vector function (__simd_vf__) launched from an AIV kernel
 * - SimdCallee: 3510 SIMD helper callable from a SimdVF or another SimdCallee
 * - AicpuKernel: 3510 Aicpu kernel launched directly from host
 */
enum class FunctionType : uint8_t {
    OPAQUE = 0,            ///< Default: unspecified function type
    ORCHESTRATION = 1,     ///< Host/AICPU control and coordination
    IN_CORE = 2,           ///< AICore sub-graph execution
    HELPER = 3,            ///< Scalar helper function callable from kernels
    SIMT_VF = 4,           ///< 3510 SIMT vector function launched from an AIV kernel
    SIMT_CALLEE = 5,       ///< 3510 SIMT helper callable from SIMT functions
    SIMT_KERNEL = 6,       ///< 3510 SIMT kernel launched directly from host
    SIMD_VF = 7,           ///< 3510 SIMD vector function (__simd_vf__) launched from an AIV kernel
    SIMD_CALLEE = 8,       ///< 3510 SIMD helper callable from SIMD functions
    SIMD_TILE_VF = 9,      ///< Tile instructions expanded into a SIMD vector function
    SIMD_TILE_CALLEE = 10, ///< Tile instructions expanded into a SIMD helper
    AICPU_KERNEL = 11      ///< 3510 Aicpu kernel launched directly from host
};

/// True for a SIMT function type (`__simt_vf__` / `__simt_callee__` / `__simt_kernel__`).
[[nodiscard]] inline bool IsSimtFuncType(FunctionType type)
{
    return type == FunctionType::SIMT_VF || type == FunctionType::SIMT_CALLEE || type == FunctionType::SIMT_KERNEL;
}

/// True for a SIMD vector function or callee, including its tile-level form.
[[nodiscard]] inline bool IsSimdFuncType(FunctionType type)
{
    return type == FunctionType::SIMD_VF || type == FunctionType::SIMD_CALLEE || type == FunctionType::SIMD_TILE_VF ||
           type == FunctionType::SIMD_TILE_CALLEE;
}

[[nodiscard]] inline bool IsVectorFunction(FunctionType type) { return IsSimtFuncType(type) || IsSimdFuncType(type); }

/**
 * \brief Convert FunctionType to string
 * \param type The function type
 * \return String representation
 */
inline std::string FunctionTypeToString(FunctionType type)
{
    switch (type) {
        case FunctionType::OPAQUE:
            return "Opaque";
        case FunctionType::ORCHESTRATION:
            return "Orchestration";
        case FunctionType::IN_CORE:
            return "InCore";
        case FunctionType::HELPER:
            return "Helper";
        case FunctionType::SIMT_VF:
            return "SimtVF";
        case FunctionType::SIMT_CALLEE:
            return "SimtCallee";
        case FunctionType::SIMT_KERNEL:
            return "SimtKernel";
        case FunctionType::SIMD_VF:
            return "SimdVF";
        case FunctionType::SIMD_CALLEE:
            return "SimdCallee";
        case FunctionType::SIMD_TILE_VF:
            return "SimdTileVF";
        case FunctionType::SIMD_TILE_CALLEE:
            return "SimdTileCallee";
        case FunctionType::AICPU_KERNEL:
            return "AicpuKernel";
        default:
            return "Unknown";
    }
}

/**
 * \brief Convert string to FunctionType
 * \param str String representation
 * \return FunctionType value, std::nullopt when the string is not recognized
 */
inline std::optional<FunctionType> StringToFunctionType(const std::string& str)
{
    if (str == "Opaque") {
        return FunctionType::OPAQUE;
    } else if (str == "Orchestration") {
        return FunctionType::ORCHESTRATION;
    } else if (str == "InCore") {
        return FunctionType::IN_CORE;
    } else if (str == "Helper") {
        return FunctionType::HELPER;
    } else if (str == "SimtVF") {
        return FunctionType::SIMT_VF;
    } else if (str == "SimtCallee") {
        return FunctionType::SIMT_CALLEE;
    } else if (str == "SimtKernel") {
        return FunctionType::SIMT_KERNEL;
    } else if (str == "SimdVF") {
        return FunctionType::SIMD_VF;
    } else if (str == "SimdCallee") {
        return FunctionType::SIMD_CALLEE;
    } else if (str == "SimdTileVF") {
        return FunctionType::SIMD_TILE_VF;
    } else if (str == "SimdTileCallee") {
        return FunctionType::SIMD_TILE_CALLEE;
    } else if (str == "AicpuKernel") {
        return FunctionType::AICPU_KERNEL;
    }
    return std::nullopt;
}

/**
 * \brief Function definition
 *
 * Represents a complete function definition with name, parameters, return types, and body.
 * Functions are immutable IR nodes.
 */
class Function : public IRNode {
public:
    /**
     * \brief Create a function definition
     *
     * \param name Function name
     * \param params Parameter variables
     * \param returnTypes Return types
     * \param body Function body statement (use SeqStmts for multiple statements)
     * \param span Source location
     * \param type Function type (default: Opaque)
     * \param entry Whether this is the program entry function
     * \param attrs Function attributes
     */
    Function(std::string name, std::vector<VarPtr> params, std::vector<TypePtr> returnTypes, StmtPtr body, Span span,
             FunctionType type = FunctionType::OPAQUE, bool entry = false,
             std::vector<std::pair<std::string, std::any>> attrs = {})
        : IRNode(std::move(span)),
          name_(std::move(name)),
          funcType_(type),
          entry_(entry),
          attrs_(std::move(attrs)),
          params_(std::move(params)),
          returnTypes_(std::move(returnTypes)),
          body_(SeqStmts::Wrap(body, span))
    {}

    Function(Span span) : IRNode(std::move(span)) {}

    [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::Function; }
    [[nodiscard]] std::string TypeName() const override { return "Function"; }

    /**
     * \brief Get field descriptors for reflection-based visitation
     *
     * \return Tuple of field descriptors (params as DEF field, func_type, entry, attrs, return_types and body
     * as USUAL fields, name as an IGNORE field)
     */
    static constexpr auto GetFieldDescriptors()
    {
        return std::tuple_cat(IRNode::GetFieldDescriptors(),
                              std::make_tuple(reflection::DefField(&Function::params_, "params"),
                                              reflection::UsualField(&Function::funcType_, "func_type"),
                                              reflection::UsualField(&Function::entry_, "entry"),
                                              reflection::UsualField(&Function::attrs_, "attrs"),
                                              reflection::UsualField(&Function::returnTypes_, "return_types"),
                                              reflection::UsualField(&Function::body_, "body"),
                                              reflection::IgnoreField(&Function::name_, "name")));
    }

    /// Get a typed attribute value (returns default_value if key not found)
    template <typename T>
    [[nodiscard]] T GetAttr(const std::string& key, const T& defaultValue = T{}) const
    {
        for (const auto& [k, v] : attrs_) {
            if (k == key)
                return AnyCast<T>(v, "function attr key: " + key);
        }
        return defaultValue;
    }

    /// Check if an attribute exists
    [[nodiscard]] bool HasAttr(const std::string& key) const
    {
        return std::any_of(attrs_.begin(), attrs_.end(), [&key](const auto& pair) { return pair.first == key; });
    }

public:
    std::string name_;                                    // Function name
    FunctionType funcType_;                               // Function type (incore, or opaque)
    bool entry_{false};                                   // Whether this is the program entry function
    std::vector<std::pair<std::string, std::any>> attrs_; // Function attributes
    std::vector<VarPtr> params_;                          // Parameter variables
    std::vector<TypePtr> returnTypes_;                    // Return types
    SeqStmtsPtr body_;                                    // Function body statement
};

using FunctionPtr = std::shared_ptr<const Function>;

} // namespace ir
} // namespace pypto
