/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "codegen/codegen_base.h"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <string>

#include "core/dtype.h"
#include "core/ir_error.h"
#include "core/logging.h"
#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/scalar_expr.h"
#include "ir/scalar_expr_ops.h"
#include "ir/type.h"

namespace pypto {
namespace codegen {

using namespace pypto::ir; // NOLINT(build/namespaces)

namespace {

std::string RenderCppDeclarator(const ir::TypePtr& type, const std::string& name)
{
    using npu::tile_fwk::ExternalError;
    if (auto scalarType = ir::As<ir::ScalarType>(type)) {
        std::string ctype = scalarType->dtype_.ToCTypeString();
        PRO_IR_IRCHECK(ExternalError::INVALID_TYPE, ctype != IR_KW_TYPE_UNKNOWN)
            << "Cannot emit a C++ type for struct field with dtype: " << scalarType->dtype_.ToString();
        return ctype + " " + name;
    }
    if (auto structType = ir::As<ir::StructType>(type)) {
        if (structType->is_external_) {
            const auto* info = GetExternalStructInfo(structType->name_);
            PRO_IR_IRCHECK(ExternalError::INVALID_TYPE, info != nullptr)
                << "No C++ type mapping for external struct '" << structType->name_ << "'";
            return std::string(info->cpp_type) + " " + name;
        }
        return structType->name_ + " " + name;
    }
    if (auto arrayType = ir::As<ir::ArrayType>(type)) {
        PRO_IR_IRCHECK(ExternalError::INVALID_TYPE, arrayType->length_ > 0)
            << "Struct array field length must be positive, got " << arrayType->length_;
        return RenderCppDeclarator(arrayType->type_, name + "[" + std::to_string(arrayType->length_) + "]");
    }
    if (auto ptrType = ir::As<ir::PtrType>(type)) {
        if (ir::As<ir::ArrayType>(ptrType->type_) != nullptr) {
            return RenderCppDeclarator(ptrType->type_, "(*" + name + ")");
        }
        return RenderCppDeclarator(ptrType->type_, "*" + name);
    }
    PRO_IR_IRCHECK(ExternalError::INVALID_TYPE, false)
        << "Cannot emit a C++ declaration for struct field of type: " << type->TypeName();
    return {};
}

} // namespace

std::string CppDeclarator(const ir::TypePtr& type, const std::string& name) { return RenderCppDeclarator(type, name); }

const ExternalStructInfo* GetExternalStructInfo(const std::string& name)
{
    static const std::map<std::string, ExternalStructInfo> infos = {
        {"Channel", {"pypto::dist::Channel", "pypto_distribute.h", nullptr}},
        {"RoceChannel", {"pypto::dist::RoceChannel", "dist/roce_hns1825.h", nullptr}},
        {"BufferChannel", {"pypto::dist::BufferChannel", "pypto_distribute.h", nullptr}},
        {"RoceBufferChannel", {"pypto::dist::RoceBufferChannel", "dist/roce_hns1825.h", nullptr}},
        {"Window", {"pypto::dist::Window", "pypto_distribute.h", "pypto_distribute_simt_kernel.h"}},
    };
    auto it = infos.find(name);
    return it == infos.end() ? nullptr : &it->second;
}

std::string FormatIntCLiteral(int64_t value, const ir::DataType& dtype)
{
    if (dtype.IsUnsignedInt() && value < 0) {
        // Folded uint64 payload: the plain signed spelling would be out of range for long long.
        return std::to_string(static_cast<uint64_t>(value)) + "uLL";
    }
    if (value == std::numeric_limits<int64_t>::min()) {
        // The positive magnitude of INT64_MIN is not a signed C++ integer literal.
        return "(-9223372036854775807LL - 1LL)";
    }
    return std::to_string(value);
}

namespace {
// Above this magnitude every double is integral anyway, and the fixed form would spell out hundreds of
// digits; the scientific form round-trips just as exactly and stays readable.
constexpr double kMaxFixedMagnitude = 1e16;

// Exact comparison of two finite doubles. -Wfloat-equal forbids the == operator; islessgreater is the
// same test without the warning.
bool ExactlyEqual(double lhs, double rhs) { return !std::islessgreater(lhs, rhs); }
} // namespace

std::string FormatFloatCLiteral(double value)
{
    std::ostringstream oss;
    if (!std::isfinite(value)) {
        oss << value;
        return oss.str();
    }
    if (ExactlyEqual(value, std::floor(value)) && std::fabs(value) < kMaxFixedMagnitude) {
        // An integral value keeps a ".0" so the literal still reads as a float.
        oss << std::fixed << std::setprecision(1) << value;
        return oss.str();
    }
    // Shortest form that still parses back to the same double, so the literal round-trips without
    // spelling out 17 digits for a value that needs far fewer.
    for (int precision = std::numeric_limits<double>::digits10; precision < std::numeric_limits<double>::max_digits10;
         ++precision) {
        std::ostringstream candidate;
        candidate << std::setprecision(precision) << value;
        double parsed = 0.0;
        std::istringstream(candidate.str()) >> parsed;
        if (ExactlyEqual(parsed, value)) {
            return candidate.str();
        }
    }
    oss << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
    return oss.str();
}

} // namespace codegen
} // namespace pypto
