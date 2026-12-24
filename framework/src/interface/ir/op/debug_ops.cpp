/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <any>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/any_cast.h"
#include "core/common.h"
#include "core/dtype.h"
#include "core/logging.h"
#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/memref.h"
#include "ir/memory_space.h"
#include "ir/op_registry.h"
#include "ir/scalar_expr.h"
#include "ir/transforms/sanitizer_layout.h"
#include "ir/type.h"
#include "ir/type_inference.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace ir {
using npu::tile_fwk::ExternalError;

namespace {

bool IsSupportedPrintfConversion(char conversion)
{
    return conversion == 'd' || conversion == 'i' || conversion == 'u' || conversion == 'x' || conversion == 'f' ||
           conversion == 'p';
}

std::vector<char> ParsePrintfConversions(const std::string& format)
{
    std::vector<char> conversions;
    size_t i = 0;
    while (i < format.size()) {
        if (format[i] != '%') {
            ++i;
            continue;
        }
        if (i + 1 < format.size() && format[i + 1] == '%') {
            PRO_IR_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR, false) << "debug.printf does not support literal '%%'";
        }

        size_t j = i + 1;
        while (j < format.size()) {
            char c = format[j];
            if (c == '-' || c == '+' || c == ' ' || c == '#' || c == '0') {
                ++j;
            } else {
                break;
            }
        }
        while (j < format.size() && std::isdigit(static_cast<unsigned char>(format[j]))) {
            ++j;
        }
        if (j < format.size() && format[j] == '.') {
            ++j;
            PRO_IR_CHECK(ExternalError::INVALID_VAL,
                         j < format.size() && std::isdigit(static_cast<unsigned char>(format[j])))
                << "debug.printf precision must be followed by digits";
            while (j < format.size() && std::isdigit(static_cast<unsigned char>(format[j]))) {
                ++j;
            }
        }

        PRO_IR_CHECK(ExternalError::INVALID_VAL, j < format.size())
            << "debug.printf format ends with an incomplete conversion";
        char conversion = format[j];
        PRO_IR_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR, IsSupportedPrintfConversion(conversion))
            << "debug.printf does not support conversion '%" << conversion << "'";
        conversions.push_back(conversion);
        i = j + 1;
    }

    return conversions;
}

[[maybe_unused]] bool IsPrintfIntegerType(const DataType& dtype)
{
    return dtype == DataType::INT8 || dtype == DataType::INT16 || dtype == DataType::INT32 ||
           dtype == DataType::INT64 || dtype == DataType::UINT8 || dtype == DataType::UINT16 ||
           dtype == DataType::UINT32 || dtype == DataType::UINT64;
}

bool IsPrintfSignedIntegerType(const DataType& dtype)
{
    return dtype == DataType::INT8 || dtype == DataType::INT16 || dtype == DataType::INT32 || dtype == DataType::INT64;
}

bool IsPrintfUnsignedIntegerType(const DataType& dtype)
{
    return dtype == DataType::UINT8 || dtype == DataType::UINT16 || dtype == DataType::UINT32 ||
           dtype == DataType::UINT64;
}

bool IsPrintfBoolType(const DataType& dtype) { return dtype == DataType::BOOL; }

template <typename InputType>
TypePtr DeduceDebugDumpType(const std::vector<ExprPtr>& args, const std::string& opName,
                            const std::string& inputTypeName)
{
    const size_t n = args.size();
    const bool hasFlag = (n == 2 || n == 4) && As<ConstStringLiteral>(args[n - 1]) != nullptr;
    const size_t base = hasFlag ? n - 1 : n;
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, base == 1 || base == NUM_VALUE_3)
        << opName << " requires (input[, offsets, shapes][, dump_flag literal]), but got " << n << " arguments";

    auto inputType = As<InputType>(args[0]->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, inputType)
        << opName << " requires first argument to be a " << inputTypeName << ", but got "
        << args[0]->GetType()->TypeName();

    if (base == 1) {
        return GetUnknownType();
    }

    auto offsets = As<MakeTuple>(args[1]);
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, offsets) << opName << " requires offsets to be a MakeTuple";

    auto shapes = As<MakeTuple>(args[2]);
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, shapes) << opName << " requires shapes to be a MakeTuple";

    const size_t rank = inputType->shape_.size();
    PRO_IR_CHECK(ExternalError::INVALID_SHAPE, offsets->elements_.size() == rank && shapes->elements_.size() == rank)
        << opName << " offsets/shapes must match input rank " << rank << ", got " << offsets->elements_.size()
        << " offsets and " << shapes->elements_.size() << " shapes";

    return GetUnknownType();
}

std::string StrConstValue(const ExprPtr& expr, const char* what)
{
    auto literal = As<ConstStringLiteral>(expr);
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, literal) << what << " must be a string literal (ConstStringLiteral)";
    return literal->value_;
}

TypePtr DeduceDebugPrintfType([[maybe_unused]] const std::vector<ExprPtr>& args,
                              [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, !args.empty())
        << "debug.printf requires a format string literal as the first argument";

    auto formatLiteral = As<ConstStringLiteral>(args[0]);
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, formatLiteral)
        << "debug.printf format must be a string literal (ConstStringLiteral)";
    std::string format = formatLiteral->value_;

    auto conversions = ParsePrintfConversions(format);
    const size_t scalarCount = args.size() - 1;
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, conversions.size() == scalarCount)
        << "debug.printf format expects " << conversions.size() << " scalar arguments, but got " << scalarCount;

    for (size_t i = 0; i < scalarCount; ++i) {
        const ExprPtr& arg = args[i + 1];
        char conversion = conversions[i];
        if (conversion == 'p') {
            auto ptrType = As<PtrType>(arg->GetType());
            PRO_IR_CHECK(ExternalError::INVALID_TYPE, ptrType)
                << "debug.printf argument " << i << " with '%p' must be PtrType, but got "
                << arg->GetType()->TypeName();
            continue;
        }
        auto scalarType = As<ScalarType>(arg->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, scalarType)
            << "debug.printf argument " << i << " must be ScalarType, but got " << arg->GetType()->TypeName();

        const DataType& dtype = scalarType->dtype_;
        if (conversion == 'f') {
            PRO_IR_CHECK(ExternalError::INVALID_TYPE, dtype == DataType::FP32)
                << "debug.printf conversion '%f' requires FP32 scalar, but got " << dtype.ToString();
        } else if (conversion == 'x') {
            PRO_IR_CHECK(ExternalError::INVALID_TYPE, IsPrintfUnsignedIntegerType(dtype) || dtype == DataType::INT64)
                << "debug.printf conversion '%" << conversion << "' requires unsigned integer scalar, but got "
                << dtype.ToString();
        } else if (conversion == 'u') {
            PRO_IR_CHECK(ExternalError::INVALID_TYPE,
                         IsPrintfUnsignedIntegerType(dtype) || IsPrintfBoolType(dtype) || dtype == DataType::INT64)
                << "debug.printf conversion '%" << conversion << "' requires unsigned integer or bool scalar, but got "
                << dtype.ToString();
        } else {
            PRO_IR_CHECK(ExternalError::INVALID_TYPE, IsPrintfSignedIntegerType(dtype) || IsPrintfBoolType(dtype))
                << "debug.printf conversion '%" << conversion << "' requires signed integer or bool scalar, but got "
                << dtype.ToString();
        }
    }

    return GetUnknownType();
}

TypePtr DeduceDebugAssertType([[maybe_unused]] const std::vector<ExprPtr>& args,
                              [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() >= 3)
        << "debug.assert requires (condition, condition_text address, format address, scalars...), but got "
        << args.size();

    auto scalarType = As<ScalarType>(args[0]->GetType());
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, scalarType)
        << "debug.assert requires condition to be ScalarType, but got " << args[0]->GetType()->TypeName();
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, scalarType->dtype_ == DataType::BOOL)
        << "debug.assert requires bool scalar condition, but got " << scalarType->dtype_.ToString();

    std::string conditionText = StrConstValue(args[1], "debug.assert condition_text");
    std::string format = StrConstValue(args[2], "debug.assert format");
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, !conditionText.empty())
        << "debug.assert requires non-empty condition_text";

    auto conversions = ParsePrintfConversions(format);
    const size_t scalarCount = args.size() - 3;
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, conversions.size() == scalarCount)
        << "debug.assert format expects " << conversions.size() << " scalar arguments, but got " << scalarCount;

    for (size_t i = 0; i < scalarCount; ++i) {
        const ExprPtr& arg = args[i + 3];
        auto printfArg = As<ScalarType>(arg->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, printfArg)
            << "debug.assert argument " << i << " must be ScalarType, but got " << arg->GetType()->TypeName();

        const DataType& dtype = printfArg->dtype_;
        char conversion = conversions[i];
        if (conversion == 'f') {
            PRO_IR_CHECK(ExternalError::INVALID_TYPE, dtype == DataType::FP32)
                << "debug.assert conversion '%f' requires FP32 scalar, but got " << dtype.ToString();
        } else if (conversion == 'x') {
            PRO_IR_CHECK(ExternalError::INVALID_TYPE, IsPrintfUnsignedIntegerType(dtype) || dtype == DataType::INT64)
                << "debug.assert conversion '%" << conversion << "' requires unsigned integer scalar, but got "
                << dtype.ToString();
        } else if (conversion == 'u') {
            PRO_IR_CHECK(ExternalError::INVALID_TYPE,
                         IsPrintfUnsignedIntegerType(dtype) || IsPrintfBoolType(dtype) || dtype == DataType::INT64)
                << "debug.assert conversion '%" << conversion << "' requires unsigned integer or bool scalar, but got "
                << dtype.ToString();
        } else {
            PRO_IR_CHECK(ExternalError::INVALID_TYPE, IsPrintfSignedIntegerType(dtype) || IsPrintfBoolType(dtype))
                << "debug.assert conversion '%" << conversion << "' requires signed integer or bool scalar, but got "
                << dtype.ToString();
        }
    }

    return GetUnknownType();
}

} // namespace

REGISTER_OP("debug.dump_tensor")
    .set_op_category("DebugOp")
    .set_description("Print a full tensor or a tensor window for debugging. Window dumps support dynamic "
                     "offsets/shapes and explicit Tensor strides.")
    .add_argument("tensor", "Input tensor (TensorType)")
    .add_argument("offsets", "Optional offsets per dimension (MakeTuple of integer scalars)")
    .add_argument("shapes", "Optional shape per dimension (MakeTuple of integer scalars)")
    .set_attr<bool>("show_location")
    .set_attr<bool>("logical_order")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceDebugDumpType<TensorType>(args, "debug.dump_tensor", "TensorType");
    });

REGISTER_OP("debug.dump_tile")
    .set_op_category("DebugOp")
    .set_description("Print a tile or tile window for debugging. Full dumps support tiles with dynamic valid-shape; "
                     "window dumps support dynamic offsets/shapes. Tile windows are currently 2D-only.")
    .add_argument("tile", "Input tile (TileType)")
    .add_argument("offsets", "Optional offsets per dimension (MakeTuple of integer scalars)")
    .add_argument("shapes", "Optional shape per dimension (MakeTuple of integer scalars)")
    .set_attr<bool>("show_location")
    .set_attr<bool>("logical_order")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceDebugDumpType<TileType>(args, "debug.dump_tile", "TileType");
    });

REGISTER_OP("debug.printf")
    .set_op_category("DebugOp")
    .set_description("Print scalar values using a string literal format")
    .add_argument("format", "Format string literal (ConstStringLiteral)")
    .add_argument("scalars", "Scalar arguments consumed by format conversions (variadic)")
    .set_attr<bool>("show_location")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceDebugPrintfType(args, kwargs);
    });

REGISTER_OP("debug.assert")
    .set_op_category("DebugOp")
    .set_description("Print an assertion failure message and abort execution when condition is false")
    .add_argument("condition", "Scalar boolean condition")
    .add_argument("condition_text", "Condition text string literal (ConstStringLiteral)")
    .add_argument("format", "Assertion format string literal (ConstStringLiteral)")
    .add_argument("scalars", "Optional scalar arguments consumed by assertion format conversions (variadic)")
    .set_attr<bool>("show_location")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceDebugAssertType(args, kwargs);
    });

REGISTER_OP("debug.trap")
    .set_op_category("DebugOp")
    .set_description("Abort execution by inserting a trap")
    .no_argument()
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        (void)args;
        (void)kwargs;
        return GetUnknownType();
    });

REGISTER_OP("system.mark_stamp")
    .set_description("Instruction profiling stamp (3510)")
    .set_op_category("SyncOp")
    .no_argument()
    .set_attr<int>("pipe")
    .set_attr<int>("stamp_id")
    .f_deduce_type([](const std::vector<ExprPtr>&, const std::vector<std::pair<std::string, std::any>>&) {
        return GetNoneType();
    });

REGISTER_OP("block.sanitizer_log_region")
    .set_op_category("BlockOp")
    .set_description("Select the current core's region in a sanitizer log buffer")
    .add_argument("log", "Byte pointer to the whole log buffer")
    .add_argument("capacity", "Per-region payload capacity in uint32 words")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) -> TypePtr {
        PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 2)
            << "block.sanitizer_log_region requires (log, capacity)";
        auto ptr = As<PtrType>(args[0]->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, ptr && ExtractPtrElemDataType(ptr) == DataType(DataType::INT8))
            << "block.sanitizer_log_region requires an int8 log pointer";
        auto capacity = As<ScalarType>(args[1]->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, capacity && capacity->dtype_.IsInt())
            << "block.sanitizer_log_region capacity must be an integer scalar";
        return std::make_shared<PtrType>(ptr->type_, ptr->memorySpace_);
    });

// The variadic record payload is checked against the shared wire contract
TypePtr DeduceSanitizerLogType(const std::vector<ExprPtr>& args,
                               [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() >= NUM_VALUE_4)
        << "block.sanitizer_log requires (record head, fields..., log region, capacity, source line)";
    auto head = As<ConstInt>(args[0]);
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT,
                 head && head->value_ >= 0 && (static_cast<uint64_t>(head->value_) >> 16U) == kSanitizerRecordMagic)
        << "block.sanitizer_log requires a constant record head with sanitizer magic";
    const uint32_t detection = static_cast<uint32_t>(head->value_) & 0xffffU;
    const uint32_t words = SanitizerRecordWordCount(detection);
    const size_t log_index = args.size() - 3;
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, words != 0 && log_index == words)
        << "block.sanitizer_log record fields do not match the wire layout: detection " << detection << " expects "
        << words << " fields, got " << log_index;
    PRO_IR_CHECK(ExternalError::INVALID_TYPE, As<PtrType>(args[log_index]->GetType()))
        << "block.sanitizer_log log region must be a pointer";
    for (size_t i = 1; i < args.size(); ++i) {
        if (i == log_index) {
            continue;
        }
        auto scalar = As<ScalarType>(args[i]->GetType());
        PRO_IR_CHECK(ExternalError::INVALID_TYPE, scalar && scalar->dtype_.IsInt())
            << "block.sanitizer_log fields, region capacity and source line must be integer scalars";
    }
    return GetNoneType();
}

REGISTER_OP("block.sanitizer_log")
    .set_op_category("BlockOp")
    .set_description("Append a sanitizer record to the selected log region")
    .add_argument("record", "Record head, variadic integer fields, log region, region capacity and source line")
    .f_deduce_type(DeduceSanitizerLogType);

} // namespace ir
} // namespace pypto
