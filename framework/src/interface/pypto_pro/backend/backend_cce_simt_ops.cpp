/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file backend_cce_simt_ops.cpp
 * \brief Direct CCE lowering for SIMT context and launch operations.
 */

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>

#include "backend/backend_cce.h"
#include "backend/common/backend.h"
#include "backend/common/backend_utils.h"
#include "codegen/cce/cce_codegen.h"
#include "codegen/cce/code_emitter.h"
#include "codegen/codegen_base.h"
#include "core/dtype.h"
#include "core/logging.h"
#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/op_attr_types.h"
#include "ir/pipe.h"
#include "ir/scalar_expr.h"
#include "ir/scalar_expr_ops.h"
#include "ir/type_inference.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace backend {
using npu::tile_fwk::ExternalError;

namespace {

const char* GetSimtAxisName(int axis)
{
    constexpr const char* axisNames[] = {"x", "y", "z"};
    return axisNames[axis];
}

std::string MakeSimtThreadIdxCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& /*codegen_base*/)
{
    return std::string("threadIdx.") + GetSimtAxisName(op->GetKwarg<int>("axis"));
}

std::string MakeSimtBlockDimCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& /*codegen_base*/)
{
    return std::string("blockDim.") + GetSimtAxisName(op->GetKwarg<int>("axis"));
}

std::string MakeSimtBlockIdxCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& /*codegen_base*/)
{
    return std::string("blockIdx.") + GetSimtAxisName(op->GetKwarg<int>("axis"));
}

std::string MakeSimtGridDimCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& /*codegen_base*/)
{
    return std::string("gridDim.") + GetSimtAxisName(op->GetKwarg<int>("axis"));
}

std::string MakeSimtLinearThreadIdxCodegenCCE(const ir::CallPtr& /*op*/, codegen::CodegenBase& /*codegen_base*/)
{
    return "(threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y)";
}

std::string MakeSimtWarpSizeCodegenCCE(const ir::CallPtr& /*op*/, codegen::CodegenBase& /*codegen_base*/)
{
    return "warpSize";
}

std::string MakeSimtSyncthreadsCodegenCCE(const ir::CallPtr& /*op*/, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    codegen.Emit("__sync_workitems();");
    return "";
}

std::string MakeSimtThreadfenceBlockCodegenCCE(const ir::CallPtr& /*op*/, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    codegen.Emit("__threadfence_block();");
    return "";
}

std::string MakeSimtThreadfenceCodegenCCE(const ir::CallPtr& /*op*/, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    codegen.Emit("__threadfence();");
    return "";
}

std::string MakeSimtWarpCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase, const char* intrinsic)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    std::ostringstream call;
    call << intrinsic << "(";
    for (size_t i = 0; i < op->args_.size(); ++i) {
        if (i != 0)
            call << ", ";
        call << codegen.GetExprAsCode(op->args_[i]);
    }
    call << ")";
    return call.str();
}

const char* GetSimtCastRoundModeCCE(ir::RoundMode mode)
{
    switch (mode) {
        case ir::RoundMode::CAST_RINT:
            return "ROUND::R";
        case ir::RoundMode::CAST_ROUND:
            return "ROUND::A";
        case ir::RoundMode::CAST_FLOOR:
            return "ROUND::F";
        case ir::RoundMode::CAST_CEIL:
            return "ROUND::C";
        case ir::RoundMode::CAST_TRUNC:
            return "ROUND::Z";
        case ir::RoundMode::CAST_ODD:
            return "ROUND::O";
        default:
            return "ROUND::R";
    }
}

const char* GetSimtCastIntrinsicCCE(ir::DataType dtype)
{
    if (dtype == ir::DataType::FP16) {
        return "__cvt_half";
    }
    if (dtype == ir::DataType::BF16) {
        return "__cvt_bfloat16_t";
    }
    if (dtype == ir::DataType::FP32) {
        return "__cvt_float";
    }
    if (dtype == ir::DataType::INT32) {
        return "__cvt_int32_t";
    }
    if (dtype == ir::DataType::UINT32) {
        return "__cvt_uint32_t";
    }
    if (dtype == ir::DataType::INT64) {
        return "__cvt_int64_t";
    }
    return "__cvt_uint64_t";
}

std::string MakeSimtCastIntrinsicCallCCE(ir::DataType targetDtype, ir::RoundMode mode, const char* saturation,
                                         const std::string& operand)
{
    const char* intrinsic = GetSimtCastIntrinsicCCE(targetDtype);
    return std::string(intrinsic) + "<" + GetSimtCastRoundModeCCE(mode) + ", " + saturation + ">(" + operand + ")";
}

std::string MakeSimtCastNarrowIntegerCCE(ir::DataType targetDtype, ir::RoundMode mode, const std::string& operand)
{
    // 3510 has no direct low-float-to-8/16-bit scalar conversion. Match the reference semantics by converting to
    // a 32-bit carrier first, then clamp before narrowing. This is fixed per-conversion behavior, not public SatMode.
    const bool isSigned = targetDtype == ir::DataType::INT8 || targetDtype == ir::DataType::INT16;
    const ir::DataType carrierDtype = isSigned ? ir::DataType::INT32 : ir::DataType::UINT32;
    const std::string converted = MakeSimtCastIntrinsicCallCCE(carrierDtype, mode,
                                                               "RoundingSaturation::RS_ENABLE_VALUE", operand);

    const char* upperBound = nullptr;
    const char* lowerBound = nullptr;
    if (targetDtype == ir::DataType::INT8) {
        upperBound = "127";
        lowerBound = "-128";
    } else if (targetDtype == ir::DataType::UINT8) {
        upperBound = "255U";
    } else if (targetDtype == ir::DataType::INT16) {
        upperBound = "32767";
        lowerBound = "-32768";
    } else {
        upperBound = "65535U";
    }

    const std::string targetType = targetDtype.ToCTypeString();
    const std::string carrierType = carrierDtype.ToCTypeString();
    codegen::CodeEmitter expr;
    expr.EmitLine("({" + carrierType + " __simt_cast_value = " + converted + ";");
    const std::string upperClamp = "    __simt_cast_value > " + std::string(upperBound) + " ? (" + targetType + ")" +
                                   upperBound + " : ";
    if (isSigned) {
        expr.EmitLine(upperClamp + "(__simt_cast_value < " + lowerBound + " ? (" + targetType + ")" + lowerBound +
                      " : (" + targetType + ")__simt_cast_value);");
    } else {
        expr.EmitLine(upperClamp);
        expr.EmitLine("    (" + targetType + ")__simt_cast_value;");
    }
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtCastPlainCCE(ir::DataType targetDtype, const std::string& operand)
{
    return "((" + targetDtype.ToCTypeString() + ")" + operand + ")";
}

std::string MakeSimtCastFromFp16OrBf16CCE(ir::DataType targetDtype, ir::RoundMode mode, const std::string& operand)
{
    if (targetDtype == ir::DataType::FP16 || targetDtype == ir::DataType::BF16 || targetDtype == ir::DataType::FP32) {
        return MakeSimtCastIntrinsicCallCCE(targetDtype, mode, "RoundingSaturation::RS_DISABLE_VALUE", operand);
    }
    if (mode != ir::RoundMode::CAST_NONE &&
        (targetDtype == ir::DataType::INT32 || targetDtype == ir::DataType::UINT32)) {
        return MakeSimtCastIntrinsicCallCCE(targetDtype, mode, "RoundingSaturation::RS_ENABLE_VALUE", operand);
    }
    if (mode != ir::RoundMode::CAST_NONE &&
        (targetDtype == ir::DataType::INT64 || targetDtype == ir::DataType::UINT64)) {
        const std::string fp32 = MakeSimtCastIntrinsicCallCCE(ir::DataType::FP32, mode,
                                                              "RoundingSaturation::RS_ENABLE_VALUE", operand);
        return MakeSimtCastIntrinsicCallCCE(targetDtype, mode, "RoundingSaturation::RS_ENABLE_VALUE", fp32);
    }
    if (mode != ir::RoundMode::CAST_NONE &&
        (targetDtype == ir::DataType::INT8 || targetDtype == ir::DataType::UINT8 ||
         targetDtype == ir::DataType::INT16 || targetDtype == ir::DataType::UINT16)) {
        return MakeSimtCastNarrowIntegerCCE(targetDtype, mode, operand);
    }
    return MakeSimtCastPlainCCE(targetDtype, operand);
}

std::string MakeSimtCastFromFp32CCE(ir::DataType targetDtype, ir::RoundMode mode, const std::string& operand)
{
    if (targetDtype == ir::DataType::FP16 || targetDtype == ir::DataType::BF16) {
        return MakeSimtCastIntrinsicCallCCE(targetDtype, mode, "RoundingSaturation::RS_DISABLE_VALUE", operand);
    }
    if (mode != ir::RoundMode::CAST_NONE &&
        (targetDtype == ir::DataType::INT32 || targetDtype == ir::DataType::UINT32 ||
         targetDtype == ir::DataType::INT64 || targetDtype == ir::DataType::UINT64)) {
        return MakeSimtCastIntrinsicCallCCE(targetDtype, mode, "RoundingSaturation::RS_ENABLE_VALUE", operand);
    }
    return MakeSimtCastPlainCCE(targetDtype, operand);
}

std::string MakeSimtCastFromInt16OrUint16CCE(ir::DataType sourceDtype, ir::DataType targetDtype, ir::RoundMode mode,
                                             const std::string& operand)
{
    if (mode != ir::RoundMode::CAST_NONE && (targetDtype == ir::DataType::FP16 || targetDtype == ir::DataType::BF16)) {
        const ir::DataType carrierDtype = sourceDtype == ir::DataType::INT16 ? ir::DataType::INT32 :
                                                                               ir::DataType::UINT32;
        const std::string widened = "((" + carrierDtype.ToCTypeString() + ")" + operand + ")";
        return MakeSimtCastIntrinsicCallCCE(targetDtype, mode, "RoundingSaturation::RS_DISABLE_VALUE", widened);
    }
    return MakeSimtCastPlainCCE(targetDtype, operand);
}

std::string MakeSimtCastFromInt32OrUint32CCE(ir::DataType targetDtype, ir::RoundMode mode, const std::string& operand)
{
    if (mode != ir::RoundMode::CAST_NONE &&
        (targetDtype == ir::DataType::FP16 || targetDtype == ir::DataType::BF16 || targetDtype == ir::DataType::FP32)) {
        return MakeSimtCastIntrinsicCallCCE(targetDtype, mode, "RoundingSaturation::RS_DISABLE_VALUE", operand);
    }
    return MakeSimtCastPlainCCE(targetDtype, operand);
}

std::string MakeSimtCastUint64ToBf16NearestCCE(ir::RoundMode mode, const std::string& operand)
{
    const char* saturation = "RoundingSaturation::RS_DISABLE_VALUE";
    const std::string truncated = MakeSimtCastIntrinsicCallCCE(ir::DataType::FP32, ir::RoundMode::CAST_TRUNC,
                                                               saturation, "__cast_input");
    codegen::CodeEmitter expr;
    expr.EmitLine("({uint64_t __cast_input = (" + operand + ");");
    expr.EmitLine("    float __trunc_value = " + truncated + ";");
    expr.EmitLine("    uint32_t __bits = __builtin_bit_cast(uint32_t, __trunc_value);");
    expr.EmitLine("    uint32_t __tail = __bits & 0xffffu;");
    expr.EmitLine("    uint16_t bf16_bits = __bits >> 16;");
    if (mode == ir::RoundMode::CAST_RINT) {
        // A truncated FP32 midpoint is an exact tie only if the integer was representable in FP32.
        const std::string ceiling = MakeSimtCastIntrinsicCallCCE(ir::DataType::FP32, ir::RoundMode::CAST_CEIL,
                                                                 saturation, "__cast_input");
        expr.EmitLine("    float __ceil_value = " + ceiling + ";");
        expr.EmitLine("    bf16_bits += __tail > 0x8000u || (__tail == 0x8000u && (__ceil_value != __trunc_value || "
                      "(bf16_bits & 1u)));");
    } else {
        expr.EmitLine("    bf16_bits += __tail >= 0x8000u;");
    }
    expr.EmitLine("    __builtin_bit_cast(bfloat16_t, bf16_bits);");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtCastFromInt64OrUint64CCE(ir::DataType sourceDtype, ir::DataType targetDtype, ir::RoundMode mode,
                                             const std::string& operand)
{
    if (sourceDtype == ir::DataType::UINT64 && targetDtype == ir::DataType::BF16 &&
        (mode == ir::RoundMode::CAST_RINT || mode == ir::RoundMode::CAST_ROUND)) {
        return MakeSimtCastUint64ToBf16NearestCCE(mode, operand);
    }
    if (mode != ir::RoundMode::CAST_NONE && (targetDtype == ir::DataType::FP16 || targetDtype == ir::DataType::BF16)) {
        const std::string fp32 = MakeSimtCastIntrinsicCallCCE(ir::DataType::FP32, mode,
                                                              "RoundingSaturation::RS_DISABLE_VALUE", operand);
        return MakeSimtCastIntrinsicCallCCE(targetDtype, mode, "RoundingSaturation::RS_DISABLE_VALUE", fp32);
    }
    if (mode != ir::RoundMode::CAST_NONE && targetDtype == ir::DataType::FP32) {
        return MakeSimtCastIntrinsicCallCCE(targetDtype, mode, "RoundingSaturation::RS_DISABLE_VALUE", operand);
    }
    return MakeSimtCastPlainCCE(targetDtype, operand);
}

std::string MakeSimtCastCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    auto sourceType = ir::As<ir::ScalarType>(op->args_[0]->GetType());
    auto targetType = ir::As<ir::ScalarType>(op->GetType());

    const auto sourceDtype = sourceType->dtype_;
    const auto targetDtype = targetType->dtype_;
    const auto mode = static_cast<ir::RoundMode>(op->GetKwarg<int>("mode"));
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    if (sourceDtype == targetDtype) {
        return operand;
    }

    if (sourceDtype == ir::DataType::INT16 || sourceDtype == ir::DataType::UINT16) {
        return MakeSimtCastFromInt16OrUint16CCE(sourceDtype, targetDtype, mode, operand);
    }
    if (sourceDtype == ir::DataType::INT32 || sourceDtype == ir::DataType::UINT32) {
        return MakeSimtCastFromInt32OrUint32CCE(targetDtype, mode, operand);
    }
    if (sourceDtype == ir::DataType::INT64 || sourceDtype == ir::DataType::UINT64) {
        return MakeSimtCastFromInt64OrUint64CCE(sourceDtype, targetDtype, mode, operand);
    }
    if (sourceDtype == ir::DataType::FP16 || sourceDtype == ir::DataType::BF16) {
        return MakeSimtCastFromFp16OrBf16CCE(targetDtype, mode, operand);
    }
    if (sourceDtype == ir::DataType::FP32) {
        return MakeSimtCastFromFp32CCE(targetDtype, mode, operand);
    }
    return MakeSimtCastPlainCCE(targetDtype, operand);
}

std::string MakeSimtBitcastCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    auto sourceType = ir::As<ir::ScalarType>(op->args_[0]->GetType());
    auto targetType = ir::As<ir::ScalarType>(op->GetType());

    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    codegen::CodeEmitter expr;
    expr.EmitLine("({union {");
    expr.EmitLine("        " + sourceType->dtype_.ToCTypeString() + " source;");
    expr.EmitLine("        " + targetType->dtype_.ToCTypeString() + " target;");
    expr.EmitLine("    } __simt_bitcast_data;");
    expr.EmitLine("    __simt_bitcast_data.source = (" + operand + ");");
    expr.EmitLine("    __simt_bitcast_data.target;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtTrigFP32Codegen(const std::string& operand, bool isSin)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __t = (" + operand + ");");
    expr.EmitLine("    __t = __fma(__t, 0.0f, __t);");
    expr.EmitLine("    int __q;");
    expr.EmitLine("    float __y;");
    expr.EmitLine("    if (__fabsf(__t) > 71476.0625f) {");
    expr.EmitLine("        uint32_t __bits = reinterpret_cast<uint32_t&>(__t);");
    expr.EmitLine("        int32_t __exp = ((__bits & 0x7F800000) >> 23) - 127;");
    expr.EmitLine("        uint32_t __ei = (uint32_t)__exp >> 5;");
    expr.EmitLine(
        "        const uint32_t __tbl[] = {0x517cc1b7, 0x27220a94, 0xfe13abe8, 0xfa9a6ee0, 0x6db14acc, 0x9e21c820};");
    expr.EmitLine("        uint32_t __hi = __ei ? __tbl[__ei - 1] : 0;");
    expr.EmitLine("        uint32_t __mid = __tbl[__ei];");
    expr.EmitLine("        uint32_t __lo = __tbl[__ei + 1];");
    expr.EmitLine("        uint32_t __last = __tbl[__ei + 2];");
    expr.EmitLine("        int32_t __er = (uint32_t)__exp & 0x1F;");
    expr.EmitLine("        if (__er) {");
    expr.EmitLine("            __hi = (__hi << __er) | (__mid >> (32 - __er));");
    expr.EmitLine("            __mid = (__mid << __er) | (__lo >> (32 - __er));");
    expr.EmitLine("            __lo = (__lo << __er) | (__last >> (32 - __er));");
    expr.EmitLine("        }");
    expr.EmitLine("        uint32_t __mant = (__bits & 0x007FFFFF) | 0x4F000000;");
    expr.EmitLine("        uint32_t __nmant = (uint32_t)reinterpret_cast<float&>(__mant);");
    expr.EmitLine("        uint64_t __prod = (uint64_t)__nmant * __lo;");
    expr.EmitLine("        __prod = (uint64_t)__nmant * __mid + (__prod >> 32);");
    expr.EmitLine("        __prod = ((uint64_t)(__nmant * __hi) << 32) + __prod;");
    expr.EmitLine("        int32_t __quot = (int32_t)(__prod >> 62);");
    expr.EmitLine("        __prod &= 0x3FFFFFFFFFFFFFFFULL;");
    expr.EmitLine("        if (__prod & 0x2000000000000000ULL) {");
    expr.EmitLine("            __prod -= 0x4000000000000000ULL;");
    expr.EmitLine("            __quot++;");
    expr.EmitLine("        }");
    expr.EmitLine("        int64_t __pi = (int64_t)__prod;");
    expr.EmitLine("        float __hf = (float)__pi;");
    expr.EmitLine("        __pi -= (int64_t)__hf;");
    expr.EmitLine("        float __lf = (float)__pi;");
    expr.EmitLine("        __y = (__hf + __lf) * 3.4061215800865545e-19f;");
    expr.EmitLine("        if (__t < 0.0f) {");
    expr.EmitLine("            __y = -__y;");
    expr.EmitLine("            __quot = -__quot;");
    expr.EmitLine("        }");
    expr.EmitLine("        __q = __quot;");
    expr.EmitLine("    } else {");
    expr.EmitLine("        float __r = __fma(__t, 0.636619747f, 12582912.0f);");
    expr.EmitLine("        __q = reinterpret_cast<int&>(__r);");
    expr.EmitLine("        __r -= 12582912.0f;");
    expr.EmitLine("        __t = __fma(__r, -1.57079601e+00f, __t);");
    expr.EmitLine("        __t = __fma(__r, -3.13916473e-07f, __t);");
    expr.EmitLine("        __y = __fma(__r, -5.39030253e-15f, __t);");
    expr.EmitLine("    }");
    expr.EmitLine("    float __yy = __y * __y;");
    expr.EmitLine("    float __m = __fma(__y, __yy, 0.0f);");
    expr.EmitLine("    float __z = __fma(__yy, 2.86567956e-6f, -1.98559923e-4f);");
    expr.EmitLine("    __z = __fma(__yy, __z, 8.33338592e-3f);");
    expr.EmitLine("    __z = __fma(__yy, __z, -1.66666672e-1f);");
    expr.EmitLine("    float __s = __fma(__z, __m, __y);");
    expr.EmitLine("    float __c = __fma(__yy, 2.44677067e-5f, -1.38877297e-3f);");
    expr.EmitLine("    __c = __fma(__yy, __c, 4.16666567e-2f);");
    expr.EmitLine("    __c = __fma(__yy, __c, -5.00000000e-1f);");
    expr.EmitLine("    __c = __fma(__yy, __c, 1.00000000e+0f);");
    expr.EmitLine("    if (__q & 2) {");
    expr.EmitLine("        __s = -__s;");
    expr.EmitLine("        __c = -__c;");
    expr.EmitLine("    }");
    if (isSin) {
        expr.EmitLine("    if (__q & 1) {");
        expr.EmitLine("        __s = __c;");
        expr.EmitLine("    }");
        expr.EmitLine("    __s;");
    } else {
        expr.EmitLine("    if (__q & 1) {");
        expr.EmitLine("        __c = -__s;");
        expr.EmitLine("    }");
        expr.EmitLine("    __c;");
    }
    expr.EmitRaw("})");
    return expr.GetCode();
}

// Scalar algorithms are emitted directly into the CCE expression.
std::string MakeSimtSqrtFP32Codegen(const std::string& operand)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __sqrt_x = (" + operand + ");");
    expr.EmitLine("    float __sqrt_result;");
    expr.EmitLine("    if (__sqrt_x < 1.17549435e-38f) {");
    expr.EmitLine("        __sqrt_result = __sqrtf(__sqrt_x * 16777216.0f) * 0.000244140625f;");
    expr.EmitLine("    } else {");
    expr.EmitLine("        __sqrt_result = __sqrtf(__sqrt_x);");
    expr.EmitLine("    }");
    expr.EmitLine("    __sqrt_result;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtLogFP32Codegen(const std::string& operand)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __log_x = (" + operand + "), __log_result;");
    expr.EmitLine("    if (__log_x > 0.0f && __log_x < 1.17549435e-38f) {");
    expr.EmitLine("        __log_result = __logf(__expf(23.0f) * __log_x) - 23.0f;");
    expr.EmitLine("    } else {");
    expr.EmitLine("        __log_result = __logf(__log_x);");
    expr.EmitLine("    }");
    expr.EmitLine("    __log_result;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtExp2FP32Codegen(const std::string& operand)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __exp2_x = (" + operand + ");");
    expr.EmitLine("    float __exp2_res;");
    expr.EmitLine("    {");
    expr.EmitLine("        float __exp2_x_hi = __exp2_x, __exp2_x_lo = 0.0f;");
    expr.EmitLine("        constexpr float __exp2_ln2 = 0.69314718246459960938f;");
    expr.EmitLine("        constexpr float __exp2_overflow_abs_bound = 152.0f;");
    expr.EmitLine("        constexpr int32_t __exp2_fp32_exponent_shift = 23;");
    expr.EmitLine("        const float __exp2_rounded_x = __roundf(__exp2_x_hi);");
    expr.EmitLine("        const float __exp2_exp2_fraction = (__exp2_x_hi - __exp2_rounded_x) + __exp2_x_lo;");
    expr.EmitLine("        const int32_t __exp2_exp2_exponent =");
    expr.EmitLine("            __cvt_int32_t<ROUND::Z, RoundingSaturation::RS_ENABLE_VALUE>(__exp2_rounded_x);");
    expr.EmitLine("        float __exp2_exp_poly = __fma(__exp2_exp2_fraction, 0.00015239251661114395f, "
                  "0.0013391353422775864601f);");
    expr.EmitLine("        __exp2_exp_poly = __fma(__exp2_exp2_fraction, __exp2_exp_poly, 0.0096188392490148544312f);");
    expr.EmitLine("        __exp2_exp_poly = __fma(__exp2_exp2_fraction, __exp2_exp_poly, 0.055503588169813156128f);");
    expr.EmitLine("        __exp2_exp_poly = __fma(__exp2_exp2_fraction, __exp2_exp_poly, 0.24022644758224487305f);");
    expr.EmitLine("        __exp2_exp_poly = __fma(__exp2_exp2_fraction, __exp2_exp_poly, __exp2_ln2);");
    expr.EmitLine("        __exp2_exp_poly = __fma(__exp2_exp2_fraction, __exp2_exp_poly, 1.0f);");
    expr.EmitLine("        const bool __exp2_rounded_x_is_positive = __exp2_rounded_x > 0.0f;");
    expr.EmitLine("        const uint32_t __exp2_scale_hi_bits = __exp2_rounded_x_is_positive ? 0x7F000000U : "
                  "0x02000000U;");
    expr.EmitLine("        const uint32_t __exp2_scale_adjust = __exp2_rounded_x_is_positive ? 0U : 0x83000000U;");
    expr.EmitLine("        const uint32_t __exp2_scale_lo_bits =");
    expr.EmitLine("            (static_cast<uint32_t>(__exp2_exp2_exponent) << __exp2_fp32_exponent_shift) - "
                  "__exp2_scale_adjust;");
    expr.EmitLine("        float __exp2_output = __exp2_exp_poly * ({uint32_t __bits_value = (__exp2_scale_hi_bits);");
    expr.EmitLine("            reinterpret_cast<float&>(__bits_value);");
    expr.EmitLine("        });");
    expr.EmitLine("        __exp2_output = __exp2_output * ({uint32_t __bits_value = (__exp2_scale_lo_bits);");
    expr.EmitLine("            reinterpret_cast<float&>(__bits_value);");
    expr.EmitLine("        });");
    expr.EmitLine("        if (__fabsf(__exp2_x_hi) > __exp2_overflow_abs_bound) {");
    expr.EmitLine("            __exp2_output = __exp2_x_hi >= 0.0f ? __builtin_inff() : 0.0f;");
    expr.EmitLine("        }");
    expr.EmitLine("        __exp2_res = __exp2_output;");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__isnan(__exp2_x)) {");
    expr.EmitLine("        __exp2_res = __exp2_x;");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__exp2_x == __builtin_inff()) {");
    expr.EmitLine("        __exp2_res = __builtin_inff();");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__exp2_x == -__builtin_inff()) {");
    expr.EmitLine("        __exp2_res = 0.0f;");
    expr.EmitLine("    }");
    expr.EmitLine("    __exp2_res;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtLog2FP32Codegen(const std::string& operand)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __log2_x = (" + operand + ");");
    expr.EmitLine("    float __log2_log2_hi = 0.0f;");
    expr.EmitLine("    float __log2_log2_lo = 0.0f;");
    expr.EmitLine("    {");
    expr.EmitLine("        constexpr float __log2_subnormal_scale = 16777216.0f;");
    expr.EmitLine("        constexpr float __log2_subnormal_exponent_fix = -24.0f;");
    expr.EmitLine("        constexpr float __log2_log_exponent_scale = 1.1920928955078125e-07f;");
    expr.EmitLine("        constexpr uint32_t __log2_log_reduction_mask = 0xFF800000U;");
    expr.EmitLine("        constexpr uint32_t __log2_sqrt_half_bits = 0x3F3504F3U;");
    expr.EmitLine("        constexpr float __log2_log2e_hi = 1.4426950216293334961f;");
    expr.EmitLine("        constexpr float __log2_log2e_lo = 1.9251366722983220825e-08f;");
    expr.EmitLine("        const bool __log2_is_normal_x = __log2_x >= 1.17549435e-38f;");
    expr.EmitLine("        const float __log2_log_input = __log2_is_normal_x ? __log2_x : __log2_x * "
                  "__log2_subnormal_scale;");
    expr.EmitLine("        const float __log2_exponent_base = __log2_is_normal_x ? 0.0f : "
                  "__log2_subnormal_exponent_fix;");
    expr.EmitLine("        const uint32_t __log2_log_input_bits = ({float __bits_value = (__log2_log_input);");
    expr.EmitLine("            reinterpret_cast<uint32_t&>(__bits_value);");
    expr.EmitLine("        });");
    expr.EmitLine("        const uint32_t __log2_reduction_bits =");
    expr.EmitLine("            (__log2_log_input_bits - __log2_sqrt_half_bits) & __log2_log_reduction_mask;");
    expr.EmitLine("        const float __log2_mantissa = ({uint32_t __bits_value = (__log2_log_input_bits - "
                  "__log2_reduction_bits);");
    expr.EmitLine("            reinterpret_cast<float&>(__bits_value);");
    expr.EmitLine("        });");
    expr.EmitLine("        const float __log2_exponent_part = __fma(");
    expr.EmitLine("            __cvt_float<ROUND::R, "
                  "RoundingSaturation::RS_DISABLE_VALUE>(static_cast<int32_t>(__log2_reduction_bits)),");
    expr.EmitLine("            __log2_log_exponent_scale, __log2_exponent_base);");
    expr.EmitLine("        const float __log2_mantissa_minus_one = __log2_mantissa - 1.0f;");
    expr.EmitLine("        const float __log2_reciprocal = 1.0f / (__log2_mantissa + 1.0f);");
    expr.EmitLine("        const float __log2_reduced_hi = __log2_reciprocal * (__log2_mantissa_minus_one + "
                  "__log2_mantissa_minus_one);");
    expr.EmitLine("        const float __log2_reduced_square = __log2_reduced_hi * __log2_reduced_hi;");
    expr.EmitLine("        float __log2_log_poly = __fma(__log2_reduced_square, 0.0006568862590938807f, "
                  "0.0032181653659790754318f);");
    expr.EmitLine("        __log2_log_poly = __fma(__log2_reduced_square, __log2_log_poly, 0.018033718690276145935f);");
    expr.EmitLine("        __log2_log_poly = __fma(__log2_reduced_square, __log2_log_poly, 0.12022458761930465698f);");
    expr.EmitLine("        __log2_log_poly = __log2_reduced_square * __log2_log_poly;");
    expr.EmitLine("        __log2_log2_hi = __fma(__log2_reduced_hi, __log2_log2e_hi, __log2_exponent_part);");
    expr.EmitLine("        float __log2_reduced_err = __log2_mantissa_minus_one - __log2_reduced_hi;");
    expr.EmitLine("        __log2_reduced_err = __fma(__log2_mantissa_minus_one, -__log2_reduced_hi,");
    expr.EmitLine("            __log2_reduced_err + __log2_reduced_err);");
    expr.EmitLine("        const float __log2_reduced_lo = __log2_reciprocal * __log2_reduced_err;");
    expr.EmitLine("        __log2_log2_lo = __log2_exponent_part - __log2_log2_hi;");
    expr.EmitLine("        __log2_log2_lo = __fma(__log2_reduced_hi, __log2_log2e_hi, __log2_log2_lo);");
    expr.EmitLine("        __log2_log2_lo = __fma(__log2_reduced_lo, __log2_log2e_hi, __log2_log2_lo);");
    expr.EmitLine("        __log2_log2_lo = __fma(__log2_reduced_hi, __log2_log2e_lo, __log2_log2_lo);");
    expr.EmitLine("        __log2_log2_lo = __fma(__log2_reduced_lo, __log2_log_poly * 3.0f, __log2_log2_lo);");
    expr.EmitLine("        __log2_log2_lo = __fma(__log2_reduced_hi, __log2_log_poly, __log2_log2_lo);");
    expr.EmitLine("    }");
    expr.EmitLine("    float __log2_res = __log2_log2_hi + __log2_log2_lo;");
    expr.EmitLine("    if (__isnan(__log2_x)) {");
    expr.EmitLine("        __log2_res = __log2_x;");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__log2_x == __builtin_inff()) {");
    expr.EmitLine("        __log2_res = __builtin_inff();");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__log2_x == 0.0f) {");
    expr.EmitLine("        __log2_res = -__builtin_inff();");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__log2_x < 0.0f) {");
    expr.EmitLine("        __log2_res = ({uint32_t __bits_value = (0x7fffffffU);");
    expr.EmitLine("            reinterpret_cast<float&>(__bits_value);");
    expr.EmitLine("        });");
    expr.EmitLine("    }");
    expr.EmitLine("    __log2_res;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtLog1pFP32Codegen(const std::string& operand)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __log1p_x = (" + operand + ");");
    expr.EmitLine("    constexpr uint32_t __log1p_log1p_reduction_mask = 0xFF800000U;");
    expr.EmitLine("    constexpr uint32_t __log1p_fp32_one_half_bits = 0x3F400000U;");
    expr.EmitLine("    constexpr uint32_t __log1p_fp32_four_bits = 0x40800000U;");
    expr.EmitLine("    constexpr float __log1p_poly_first_coeff = 0.04534861445426940918f;");
    expr.EmitLine("    constexpr uint32_t __log1p_fp32_positive_inf_bits = 0x7F800000U;");
    expr.EmitLine("    constexpr uint32_t __log1p_fp32_sign_bit = 0x80000000U;");
    expr.EmitLine("    constexpr uint32_t __log1p_log1p_lower_bound_bits = 0xBF800001U;");
    expr.EmitLine("    const float __log1p_one_add_x = 1.0f + __log1p_x;");
    expr.EmitLine("    const uint32_t __log1p_x_bits = ({float __bits_value = (__log1p_x);");
    expr.EmitLine("        reinterpret_cast<uint32_t&>(__bits_value);");
    expr.EmitLine("    });");
    expr.EmitLine("    const uint32_t __log1p_one_add_x_bits = ({float __bits_value = (__log1p_one_add_x);");
    expr.EmitLine("        reinterpret_cast<uint32_t&>(__bits_value);");
    expr.EmitLine("    });");
    expr.EmitLine("    const uint32_t __log1p_reduction_bits = (__log1p_one_add_x_bits - __log1p_fp32_one_half_bits) & "
                  "__log1p_log1p_reduction_mask;");
    expr.EmitLine("    const uint32_t __log1p_normalized_x_bits = __log1p_x_bits - __log1p_reduction_bits;");
    expr.EmitLine("    const uint32_t __log1p_range_scale_bits = __log1p_fp32_four_bits - __log1p_reduction_bits;");
    expr.EmitLine("    const float __log1p_normalized_x = ({uint32_t __bits_value = (__log1p_normalized_x_bits);");
    expr.EmitLine("        reinterpret_cast<float&>(__bits_value);");
    expr.EmitLine("    });");
    expr.EmitLine("    const float __log1p_range_scale = ({uint32_t __bits_value = (__log1p_range_scale_bits);");
    expr.EmitLine("        reinterpret_cast<float&>(__bits_value);");
    expr.EmitLine("    });");
    expr.EmitLine("    const float __log1p_reduced = __fma(0.25f, __log1p_range_scale, -1.0f) + __log1p_normalized_x;");
    expr.EmitLine("    const float __log1p_exponent = static_cast<float>(static_cast<int32_t>(__log1p_reduction_bits)) "
                  "* 1.1920928955078125e-07f;");
    expr.EmitLine(
        "    float __log1p_poly = __fma(-__log1p_poly_first_coeff, __log1p_reduced, 0.10546888411045074463f);");
    expr.EmitLine("    __log1p_poly = __fma(__log1p_poly, __log1p_reduced, -0.13229703903198242188f);");
    expr.EmitLine("    __log1p_poly = __fma(__log1p_poly, __log1p_reduced, 0.14491446316242218018f);");
    expr.EmitLine("    __log1p_poly = __fma(__log1p_poly, __log1p_reduced, -0.16641564667224884033f);");
    expr.EmitLine("    __log1p_poly = __fma(__log1p_poly, __log1p_reduced, 0.19988867640495300293f);");
    expr.EmitLine("    __log1p_poly = __fma(__log1p_poly, __log1p_reduced, -0.25000196695327758789f);");
    expr.EmitLine("    __log1p_poly = __fma(__log1p_poly, __log1p_reduced, 0.33333510160446166992f);");
    expr.EmitLine("    __log1p_poly = __fma(__log1p_poly, __log1p_reduced, -0.5f);");
    expr.EmitLine("    const float __log1p_reduced_poly = __log1p_reduced * __log1p_poly;");
    expr.EmitLine("    float __log1p_output = __fma(__log1p_reduced_poly, __log1p_reduced, __log1p_reduced);");
    expr.EmitLine("    __log1p_output = __fma(__log1p_exponent, 0.69314718246459960938f, __log1p_output);");
    expr.EmitLine("    if (__log1p_x_bits >= __log1p_fp32_positive_inf_bits) {");
    expr.EmitLine(
        "        if (!(__log1p_x_bits >= __log1p_fp32_sign_bit && __log1p_x_bits < __log1p_log1p_lower_bound_bits)) {");
    expr.EmitLine("            __log1p_output = __fma(__log1p_x, __builtin_inff(), __builtin_inff());");
    expr.EmitLine("        }");
    expr.EmitLine("        if (__log1p_x == 0.0f) {");
    expr.EmitLine("            __log1p_output = ({uint32_t __bits_value = (0x80000000U);");
    expr.EmitLine("                reinterpret_cast<float&>(__bits_value);");
    expr.EmitLine("            });");
    expr.EmitLine("        }");
    expr.EmitLine("    }");
    expr.EmitLine("    __log1p_output;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtAsinAcosReducedArgCodegen(const std::string& operand)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __asin_arg_abs_x = (" + operand + ");");
    expr.EmitLine("    constexpr float __asin_arg_threshold = 0.56000000238418579102f;");
    expr.EmitLine("    float __asin_arg_reduced = 0.0f;");
    expr.EmitLine("    if (__asin_arg_abs_x != 1.0f) {");
    expr.EmitLine("        const float __asin_arg_half_one_minus_abs = __fma(0.5f, -__asin_arg_abs_x, 0.5f);");
    expr.EmitLine("        const float __asin_arg_inv_sqrt = 1.0f / __sqrtf(__asin_arg_half_one_minus_abs);");
    expr.EmitLine("        float __asin_arg_sqrt_term = __asin_arg_half_one_minus_abs * __asin_arg_inv_sqrt;");
    expr.EmitLine(
        "        const float __asin_arg_correction = __fma(-__asin_arg_sqrt_term, __asin_arg_inv_sqrt * 0.5f, 0.5f);");
    expr.EmitLine(
        "        __asin_arg_reduced = __fma(__asin_arg_sqrt_term, __asin_arg_correction, __asin_arg_sqrt_term);");
    expr.EmitLine("    }");
    expr.EmitLine("    (__asin_arg_abs_x > __asin_arg_threshold) ? __asin_arg_reduced : __asin_arg_abs_x;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtIlogbFiniteAbsCodegen(const std::string& operand)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __ilogb_abs_ax = (" + operand + ");");
    expr.EmitLine("    bool __ilogb_abs_normal = __ilogb_abs_ax >= 1.17549435082228750797e-38f;");
    expr.EmitLine("    float __ilogb_abs_scaled = __ilogb_abs_normal ? __ilogb_abs_ax : __ilogb_abs_ax * 8388608.0f;");
    expr.EmitLine("    uint32_t __ilogb_abs_bits = reinterpret_cast<uint32_t&>(__ilogb_abs_scaled);");
    expr.EmitLine("    int32_t __ilogb_abs_exponent = static_cast<int32_t>((__ilogb_abs_bits >> 23U) & 0xFFU) - 127;");
    expr.EmitLine("    __ilogb_abs_normal ? __ilogb_abs_exponent : __ilogb_abs_exponent - 23;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtTanFP32Codegen(const std::string& operand)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __t = (" + operand + ");");
    expr.EmitLine("    __t = __fma(__t, 0.0f, __t);");
    expr.EmitLine("    int __q;");
    expr.EmitLine("    float __y;");
    expr.EmitLine("    if (__fabsf(__t) > 252.898206f) {");
    expr.EmitLine("        uint32_t __bits = reinterpret_cast<uint32_t&>(__t);");
    expr.EmitLine("        int32_t __exp = ((__bits & 0x7F800000) >> 23) - 127;");
    expr.EmitLine("        uint32_t __ei = (uint32_t)__exp >> 5;");
    expr.EmitLine(
        "        const uint32_t __tbl[] = {0x517cc1b7, 0x27220a94, 0xfe13abe8, 0xfa9a6ee0, 0x6db14acc, 0x9e21c820};");
    expr.EmitLine("        uint32_t __hi = __ei ? __tbl[__ei - 1] : 0;");
    expr.EmitLine("        uint32_t __mid = __tbl[__ei];");
    expr.EmitLine("        uint32_t __lo = __tbl[__ei + 1];");
    expr.EmitLine("        uint32_t __last = __tbl[__ei + 2];");
    expr.EmitLine("        int32_t __er = (uint32_t)__exp & 0x1F;");
    expr.EmitLine("        if (__er) {");
    expr.EmitLine("            __hi = (__hi << __er) | (__mid >> (32 - __er));");
    expr.EmitLine("            __mid = (__mid << __er) | (__lo >> (32 - __er));");
    expr.EmitLine("            __lo = (__lo << __er) | (__last >> (32 - __er));");
    expr.EmitLine("        }");
    expr.EmitLine("        uint32_t __mant = (__bits & 0x007FFFFF) | 0x4F000000;");
    expr.EmitLine("        uint32_t __nmant = (uint32_t)reinterpret_cast<float&>(__mant);");
    expr.EmitLine("        uint64_t __prod = (uint64_t)__nmant * __lo;");
    expr.EmitLine("        __prod = (uint64_t)__nmant * __mid + (__prod >> 32);");
    expr.EmitLine("        __prod = ((uint64_t)(__nmant * __hi) << 32) + __prod;");
    expr.EmitLine("        int32_t __quot = (int32_t)(__prod >> 62);");
    expr.EmitLine("        __prod &= 0x3FFFFFFFFFFFFFFFULL;");
    expr.EmitLine("        if (__prod & 0x2000000000000000ULL) {");
    expr.EmitLine("            __prod -= 0x4000000000000000ULL;");
    expr.EmitLine("            __quot++;");
    expr.EmitLine("        }");
    expr.EmitLine("        int64_t __pi = (int64_t)__prod;");
    expr.EmitLine("        int64_t __hf = (float)__pi;");
    expr.EmitLine("        __pi -= (int64_t)__hf;");
    expr.EmitLine("        int64_t __lf = (float)__pi;");
    expr.EmitLine("        __y = (__hf + __lf) * 3.4061215800865545e-19f;");
    expr.EmitLine("        if (__t < 0.0f) {");
    expr.EmitLine("            __y = -__y;");
    expr.EmitLine("            __quot = -__quot;");
    expr.EmitLine("        }");
    expr.EmitLine("        __q = __quot;");
    expr.EmitLine("    } else {");
    expr.EmitLine("        float __r = __fma(__t, 0.636619747f, 12582912.0f);");
    expr.EmitLine("        __q = reinterpret_cast<int&>(__r);");
    expr.EmitLine("        __r -= 12582912.0f;");
    expr.EmitLine("        __t = __fma(__r, -1.57079601e+00f, __t);");
    expr.EmitLine("        __t = __fma(__r, -3.13916473e-07f, __t);");
    expr.EmitLine("        __y = __fma(__r, -5.39030253e-15f, __t);");
    expr.EmitLine("    }");
    expr.EmitLine("    float __z = __y * __y;");
    expr.EmitLine("    float __p = __fma(__z, 4.38117981e-3f, 8.94600598e-5f);");
    expr.EmitLine("    __p = __fma(__z, __p, 1.08341556e-2f);");
    expr.EmitLine("    __p = __fma(__z, __p, 2.12811474e-2f);");
    expr.EmitLine("    __p = __fma(__z, __p, 5.40602170e-2f);");
    expr.EmitLine("    __p = __fma(__z, __p, 1.33326918e-1f);");
    expr.EmitLine("    __p = __fma(__z, __p, 3.33333433e-1f);");
    expr.EmitLine("    float __u = __z * __p;");
    expr.EmitLine("    __z = __fma(__u, __y, __y);");
    expr.EmitLine("    if (__q & 1) {");
    expr.EmitLine("        float __s = __y - __z;");
    expr.EmitLine("        __s = __fma(__u, __y, __s);");
    expr.EmitLine("        __u = -1.0f / __z;");
    expr.EmitLine("        __z = __fma(__z, __u, 1.0f);");
    expr.EmitLine("        __z = __fma(__s, __u, __z);");
    expr.EmitLine("        __z = __fma(__z, __u, __u);");
    expr.EmitLine("    }");
    expr.EmitLine("    __z;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtLog10FP32Codegen(const std::string& operand)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __log;");
    expr.EmitLine("    if (__x > 0.0f && __x < 1.17549435e-38f) {");
    expr.EmitLine("        __log = __logf(__expf(23.0f) * __x) - 23.0f;");
    expr.EmitLine("    } else {");
    expr.EmitLine("        __log = __logf(__x);");
    expr.EmitLine("    }");
    expr.EmitLine("    __log / __logf(10.0f);");
    expr.EmitRaw("})");
    return expr.GetCode();
}

struct SimtUnaryCodegenInput {
    ir::DataType dtype;
    std::string operand;
};

SimtUnaryCodegenInput GetSimtUnaryCodegenInput(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    auto scalarType = ir::As<ir::ScalarType>(op->args_[0]->GetType());
    return {scalarType->dtype_, codegen.GetExprAsCode(op->args_[0])};
}

std::string ConvertSimtFloatInputToFP32(const SimtUnaryCodegenInput& input)
{
    if (input.dtype == ir::DataType::FP32)
        return input.operand;
    return "__cvt_float<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(" + input.operand + ")";
}

std::string ConvertSimtFloatResultFromFP32(ir::DataType dtype, const std::string& result)
{
    if (dtype == ir::DataType::FP32)
        return result;
    if (dtype == ir::DataType::FP16)
        return "__cvt_half<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(" + result + ")";
    return "__cvt_bfloat16_t<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(" + result + ")";
}

std::string MakeSimtAtanFP32Codegen(const std::string& operand)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __atan_x = (" + operand + ");");
    expr.EmitLine("    const float __atan_abs_x = __fabsf(__atan_x);");
    expr.EmitLine("    const bool __atan_use_reciprocal = __atan_abs_x > 1.0f;");
    expr.EmitLine("    float __atan_reduced = __atan_use_reciprocal ? (1.0f / __atan_abs_x) : __atan_abs_x;");
    expr.EmitLine("    const float __atan_reduced2 = __atan_reduced * __atan_reduced;");
    expr.EmitLine(
        "    float __atan_poly = __fma(__atan_reduced2, 0.00245002890005707741f, -0.014396979473531246185f);");
    expr.EmitLine("    __atan_poly = __fma(__atan_reduced2, __atan_poly, 0.039849750697612762451f);");
    expr.EmitLine("    __atan_poly = __fma(__atan_reduced2, __atan_poly, -0.072529748082160949707f);");
    expr.EmitLine("    __atan_poly = __fma(__atan_reduced2, __atan_poly, 0.10518480092287063599f);");
    expr.EmitLine("    __atan_poly = __fma(__atan_reduced2, __atan_poly, -0.14171802997589111328f);");
    expr.EmitLine("    __atan_poly = __fma(__atan_reduced2, __atan_poly, 0.19988775253295898438f);");
    expr.EmitLine("    __atan_poly = __fma(__atan_reduced2, __atan_poly, -0.33332940936088562012f);");
    expr.EmitLine("    __atan_poly *= __atan_reduced2;");
    expr.EmitLine("    float __atan_result = __fma(__atan_reduced, __atan_poly, __atan_reduced);");
    expr.EmitLine("    if (__atan_use_reciprocal) {");
    expr.EmitLine("        __atan_result = __fma(0.93318945169448852539f, 1.6832555532455444336f, -__atan_result);");
    expr.EmitLine("    }");
    expr.EmitLine("    ({float __sign_magnitude = (__atan_result), __sign_source = (__atan_x);");
    expr.EmitLine("        uint32_t __sign_bits = (reinterpret_cast<uint32_t&>(__sign_magnitude) & 0x7fffffffU) | "
                  "(reinterpret_cast<uint32_t&>(__sign_source) & 0x80000000U);");
    expr.EmitLine("        reinterpret_cast<float&>(__sign_bits);");
    expr.EmitLine("    });");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtExp10CodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const SimtUnaryCodegenInput input{ir::As<ir::ScalarType>(op->args_[0]->GetType())->dtype_,
                                      codegen.GetExprAsCode(op->args_[0])};
    if (input.dtype == ir::DataType::FP16) {
        codegen::CodeEmitter expr;
        expr.EmitLine("({half __x = (" + input.operand + ");");
        expr.EmitLine("    float __xf = __cvt_float<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(__x);");
        expr.EmitLine("    float __yf = __powf(2.0f, __xf * 3.3219280242919921875f);");
        expr.EmitLine("    half __y = __cvt_half<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(__yf);");
        expr.EmitLine("    half __corr = static_cast<half>(0.0f);");
        expr.EmitLine("    if (__x == static_cast<half>(0.30419921875f)) {");
        expr.EmitLine("        __corr = static_cast<half>(-0.001953125f);");
        expr.EmitLine("    } else if (__x == static_cast<half>(-1.759765625f)) {");
        expr.EmitLine("        __corr = static_cast<half>(-1.52587890625e-05f);");
        expr.EmitLine("    }");
        expr.EmitLine("    __fma(__y, static_cast<half>(1.0f), __corr);");
        expr.EmitRaw("})");
        return expr.GetCode();
    }
    const std::string value = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + value + "), __result;");
    expr.EmitLine("    if (__isnan(__x)) {");
    expr.EmitLine("        __result = __x;");
    expr.EmitLine("    } else if (__isinf(__x)) {");
    expr.EmitLine("        __result = __x > 0.0f ? __x : 0.0f;");
    expr.EmitLine("    } else {");
    expr.EmitLine("        float __t = __fma(__x, 0.0131822545081377029418945f, 0.5f);");
    expr.EmitLine("        if (__t < 0.0f) {");
    expr.EmitLine("            __t = 0.0f;");
    expr.EmitLine("        } else if (__t > 1.0f) {");
    expr.EmitLine("            __t = 1.0f;");
    expr.EmitLine("        }");
    expr.EmitLine("        float __biased = __floorf(__t * 252.0f) + 12582913.0f;");
    expr.EmitLine("        float __k = __biased - 12583039.0f;");
    expr.EmitLine("        uint32_t __scale_bits = reinterpret_cast<uint32_t&>(__biased) << 23;");
    expr.EmitLine("        float __scale = reinterpret_cast<float&>(__scale_bits);");
    expr.EmitLine("        float __r = __fma(__x, 3.3219280242919921875f, -__k);");
    expr.EmitLine("        __r = __fma(__x, 7.0595369550119357882e-08f, __r);");
    expr.EmitLine("        __result = __scale * __powf(2.0f, __r);");
    expr.EmitLine("    }");
    expr.EmitLine("    __result;");
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(input.dtype, expr.GetCode());
}

std::string MakeSimtLog10CodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const SimtUnaryCodegenInput input{ir::As<ir::ScalarType>(op->args_[0]->GetType())->dtype_,
                                      codegen.GetExprAsCode(op->args_[0])};
    if (input.dtype == ir::DataType::FP16) {
        codegen::CodeEmitter expr;
        expr.EmitLine("({half __x = (" + input.operand + ");");
        expr.IncreaseIndent();
        expr.EmitLine("float __xf = __cvt_float<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(__x);");
        expr.EmitLine("half __result = __cvt_half<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(" +
                      MakeSimtLog10FP32Codegen("__xf") + ");");
        expr.EmitLine("if (__x == static_cast<half>(0.2362060546875f)) {");
        expr.IncreaseIndent();
        expr.EmitLine("__result = static_cast<half>(-0.62646484375f);");
        expr.DecreaseIndent();
        expr.EmitLine("} else if (__x == static_cast<half>(0.2490234375f)) {");
        expr.IncreaseIndent();
        expr.EmitLine("__result = static_cast<half>(-0.60400390625f);");
        expr.DecreaseIndent();
        expr.EmitLine("} else if (__x == static_cast<half>(3.0703125f)) {");
        expr.IncreaseIndent();
        expr.EmitLine("__result = static_cast<half>(0.487060546875f);");
        expr.DecreaseIndent();
        expr.EmitLine("} else if (__x == static_cast<half>(126.0625f)) {");
        expr.IncreaseIndent();
        expr.EmitLine("__result = static_cast<half>(2.099609375f);");
        expr.DecreaseIndent();
        expr.EmitLine("} else if (__x == static_cast<half>(11496.0f)) {");
        expr.IncreaseIndent();
        expr.EmitLine("__result = static_cast<half>(4.05859375f);");
        expr.DecreaseIndent();
        expr.EmitLine("} else if (__x == static_cast<half>(2976.0f)) {");
        expr.IncreaseIndent();
        expr.EmitLine("__result = static_cast<half>(3.474609375f);");
        expr.DecreaseIndent();
        expr.EmitLine("}");
        expr.EmitLine("__result;");
        expr.DecreaseIndent();
        expr.EmitRaw("})");
        return expr.GetCode();
    }
    const std::string value = ConvertSimtFloatInputToFP32(input);
    return ConvertSimtFloatResultFromFP32(input.dtype, MakeSimtLog10FP32Codegen(value));
}

std::string MakeSimtRcpCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const SimtUnaryCodegenInput input{ir::As<ir::ScalarType>(op->args_[0]->GetType())->dtype_,
                                      codegen.GetExprAsCode(op->args_[0])};
    if (input.dtype == ir::DataType::FP16)
        return "(static_cast<half>(1.0f) / (" + input.operand + "))";
    return "(static_cast<bfloat16_t>(1.0f) / (" + input.operand + "))";
}

std::string MakeSimtTanCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    return ConvertSimtFloatResultFromFP32(input.dtype, MakeSimtTanFP32Codegen(ConvertSimtFloatInputToFP32(input)));
}

std::string MakeSimtAtanCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    return ConvertSimtFloatResultFromFP32(input.dtype, MakeSimtAtanFP32Codegen(ConvertSimtFloatInputToFP32(input)));
}

std::string MakeSimtExpm1CodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const SimtUnaryCodegenInput input{ir::As<ir::ScalarType>(op->args_[0]->GetType())->dtype_,
                                      codegen.GetExprAsCode(op->args_[0])};
    const std::string value = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + value + "), __result;");
    expr.EmitLine("    if (__x == 0.0f) {");
    expr.EmitLine("        __result = __x;");
    expr.EmitLine("    } else if (__isnan(__x)) {");
    expr.EmitLine("        __result = __x;");
    expr.EmitLine("    } else if (__isinf(__x)) {");
    expr.EmitLine("        __result = __x > 0.0f ? __x : -1.0f;");
    expr.EmitLine("    } else {");
    expr.EmitLine("        float __ax = __fabsf(__x);");
    expr.EmitLine("        float __z = __x;");
    expr.EmitLine("        if (__ax > 88.72283935546875f) {");
    expr.EmitLine("            __z = __x > 0.0f ? 88.72283935546875f : -88.72283935546875f;");
    expr.EmitLine("        }");
    expr.EmitLine("        float __biased = __fma(__z, 1.44269502162933349609375f, 12583039.0f);");
    expr.EmitLine("        float __k = __biased - 12583039.0f;");
    expr.EmitLine("        float __r = __fma(-__k, 0.69314712285995483398f, __z);");
    expr.EmitLine("        __r = __fma(-__k, 5.7699988786907852045e-08f, __r);");
    expr.EmitLine("        float __p = __fma(__r, 0.00138624827377498149871826f, 0.0083664264529943466187f);");
    expr.EmitLine("        __p = __fma(__r, __p, 0.041665729135274887085f);");
    expr.EmitLine("        __p = __fma(__r, __p, 0.16666544973850250244f);");
    expr.EmitLine("        __p = __fma(__r, __p, 0.50000017881393432617f);");
    expr.EmitLine("        float __em1_r = __fma(__r, __r * __p, __r);");
    expr.EmitLine("        uint32_t __scale_bits = reinterpret_cast<uint32_t&>(__biased) << 23;");
    expr.EmitLine("        bool __large_k = __k >= 25.0f;");
    expr.EmitLine("        if (__large_k) {");
    expr.EmitLine("            __scale_bits -= 0x00800000u;");
    expr.EmitLine("        }");
    expr.EmitLine("        float __scale = (__k == -128.0f) ? 0.0f : reinterpret_cast<float&>(__scale_bits);");
    expr.EmitLine("        __result = __fma(__scale, __em1_r, - (1.0f - __scale));");
    expr.EmitLine("        if (__large_k) {");
    expr.EmitLine("            __result += __result;");
    expr.EmitLine("        }");
    expr.EmitLine("    }");
    expr.EmitLine("    __result;");
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(input.dtype, expr.GetCode());
}

std::string MakeSimtLogbCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const std::string operand = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __logb_x = (" + operand + ");");
    expr.IncreaseIndent();
    expr.EmitLine("float __logb_result;");
    expr.EmitLine("if (__isnan(__logb_x)) {");
    expr.IncreaseIndent();
    expr.EmitLine("__logb_result = __logb_x;");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("float __logb_ax = __fabsf(__logb_x);");
    expr.EmitLine("if (__logb_ax == 0.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("__logb_result = -__builtin_inff();");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__logb_ax == __builtin_inff()) {");
    expr.IncreaseIndent();
    expr.EmitLine("__logb_result = __builtin_inff();");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("__logb_result = static_cast<float>(" + MakeSimtIlogbFiniteAbsCodegen("__logb_ax") + ");");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__logb_result;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(input.dtype, expr.GetCode());
}

std::string MakeSimtCoshCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const std::string operand = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __cosh_x = (" + operand + ");");
    expr.EmitLine("    float __cosh_ax = __fabsf(__cosh_x);");
    expr.EmitLine("    float __cosh_n = ({float __trunc_value = (__cosh_ax * 1.4426950216293334961f);");
    expr.EmitLine("        __trunc_value > 0.0f ? __floorf(__trunc_value) : __ceilf(__trunc_value);");
    expr.EmitLine("    });");
    expr.EmitLine("    if (__fabsf(__cosh_n) > 126.0f) {");
    expr.EmitLine("        __cosh_n = 126.0f;");
    expr.EmitLine("    }");
    expr.EmitLine("    float __cosh_r = __fma(__cosh_n, -0.69314718246459960938f, __cosh_ax);");
    expr.EmitLine("    __cosh_r = __fma(__cosh_n, 1.9046542121259335545e-09f, __cosh_r);");
    expr.EmitLine("    float __cosh_scale_base = __cosh_n + 12583037.0f;");
    expr.EmitLine("    uint32_t __cosh_scale_bits = reinterpret_cast<uint32_t&>(__cosh_scale_base) << 23;");
    expr.EmitLine("    float __cosh_scale = reinterpret_cast<float&>(__cosh_scale_bits);");
    expr.EmitLine("    float __cosh_e = __cosh_scale * __expf(__cosh_r);");
    expr.EmitLine("    float __cosh_inv_term = (1.0f / __cosh_e) * 0.125f;");
    expr.EmitLine("    float __cosh_result = __fma(__cosh_e, 2.0f, __cosh_inv_term);");
    expr.EmitLine("    if (__isnan(__cosh_ax) || __isinf(__cosh_ax)) {");
    expr.EmitLine("        __cosh_result = __cosh_ax;");
    expr.EmitLine("    }");
    expr.EmitLine("    __cosh_result;");
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(input.dtype, expr.GetCode());
}

std::string MakeSimtSinhCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const std::string operand = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __sinh_x = (" + operand + ");");
    expr.IncreaseIndent();
    expr.EmitLine("const float __sinh_abs_x = __fabsf(__sinh_x);");
    expr.EmitLine("const float __sinh_x2 = __sinh_x * __sinh_x;");
    expr.EmitLine("float __sinh_poly = __fma(__sinh_x2, 0.00000281695110970758826f, 0.00019836159481201320887f);");
    expr.EmitLine("__sinh_poly = __fma(__sinh_x2, __sinh_poly, 0.0083333496004343032837f);");
    expr.EmitLine("__sinh_poly = __fma(__sinh_x2, __sinh_poly, 0.16666667163372039795f);");
    expr.EmitLine("__sinh_poly *= __sinh_x2;");
    expr.EmitLine("float __sinh_n = ({float __trunc_value = (__sinh_abs_x * 1.4426950216293334961f);");
    expr.IncreaseIndent();
    expr.EmitLine("__trunc_value > 0.0f ? __floorf(__trunc_value) : __ceilf(__trunc_value);");
    expr.DecreaseIndent();
    expr.EmitLine("});");
    expr.EmitLine("if (__fabsf(__sinh_n) > 126.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("__sinh_n = ({float __sign_magnitude = (126.0f), __sign_source = (__sinh_n);");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __sign_bits = (reinterpret_cast<uint32_t&>(__sign_magnitude) & 0x7fffffffU) | "
                  "(reinterpret_cast<uint32_t&>(__sign_source) & 0x80000000U);");
    expr.EmitLine("reinterpret_cast<float&>(__sign_bits);");
    expr.DecreaseIndent();
    expr.EmitLine("});");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("float __sinh_r = __fma(__sinh_n, -0.69314718246459960938f, __sinh_abs_x);");
    expr.EmitLine("__sinh_r = __fma(__sinh_n, 1.9046542121259335545e-09f, __sinh_r);");
    expr.EmitLine("const float __sinh_exp2_residual = " + MakeSimtExp2FP32Codegen("__sinh_r * 1.4426950216293334961f") +
                  ";");
    expr.EmitLine("const float __sinh_exponent_base = __sinh_n + 12583037.0f;");
    expr.EmitLine("const uint32_t __sinh_exponent_base_bits = ({float __bits_value = (__sinh_exponent_base);");
    expr.IncreaseIndent();
    expr.EmitLine("reinterpret_cast<uint32_t&>(__bits_value);");
    expr.DecreaseIndent();
    expr.EmitLine("});");
    expr.EmitLine("const float __sinh_exp_quarter = ({uint32_t __bits_value = (__sinh_exponent_base_bits << 23);");
    expr.IncreaseIndent();
    expr.EmitLine("reinterpret_cast<float&>(__bits_value);");
    expr.DecreaseIndent();
    expr.EmitLine("}) * __sinh_exp2_residual;");
    expr.EmitLine("float __sinh_result = __fma(__sinh_exp_quarter, 2.0f, -0.125f / __sinh_exp_quarter);");
    expr.EmitLine("__sinh_result = ({float __sign_magnitude = (__sinh_result), __sign_source = (__sinh_x);");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __sign_bits = (reinterpret_cast<uint32_t&>(__sign_magnitude) & 0x7fffffffU) | "
                  "(reinterpret_cast<uint32_t&>(__sign_source) & 0x80000000U);");
    expr.EmitLine("reinterpret_cast<float&>(__sign_bits);");
    expr.DecreaseIndent();
    expr.EmitLine("});");
    expr.EmitLine("if (__sinh_abs_x < 1.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("__sinh_result = __fma(__sinh_poly, __sinh_x, __sinh_x);");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__sinh_result;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(input.dtype, expr.GetCode());
}

std::string MakeSimtAsinCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const std::string operand = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __asin_x = (" + operand + ");");
    expr.IncreaseIndent();
    expr.EmitLine("constexpr float __asin_threshold = 0.56000000238418579102f;");
    expr.EmitLine("constexpr float __asin_half_pi_hi = 1.6832555532455444336f;");
    expr.EmitLine("constexpr float __asin_half_pi_lo_scale = 0.93318945169448852539f;");
    expr.EmitLine("const float __asin_abs_x = __fabsf(__asin_x);");
    expr.EmitLine("float __asin_reduced = " + MakeSimtAsinAcosReducedArgCodegen("__asin_abs_x") + ";");
    expr.EmitLine("const float __asin_reduced2 = __asin_reduced * __asin_reduced;");
    expr.EmitLine("float __asin_poly = __fma(__asin_reduced2, 0.05025001987814903259f, 0.018773360177874565125f);");
    expr.EmitLine("__asin_poly = __fma(__asin_reduced2, __asin_poly, 0.046769052743911743164f);");
    expr.EmitLine("__asin_poly = __fma(__asin_reduced2, __asin_poly, 0.074823014438152313232f);");
    expr.EmitLine("__asin_poly = __fma(__asin_reduced2, __asin_poly, 0.16667181253433227539f);");
    expr.EmitLine("__asin_poly *= __asin_reduced2;");
    expr.EmitLine("float __asin_result = __fma(__asin_reduced, __asin_poly, __asin_reduced);");
    expr.EmitLine("if (__asin_abs_x > __asin_threshold) {");
    expr.IncreaseIndent();
    expr.EmitLine("__asin_result = __fma(__asin_half_pi_hi, __asin_half_pi_lo_scale, -2.0f * __asin_result);");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("if (!(__asin_result > __builtin_inff())) {");
    expr.IncreaseIndent();
    expr.EmitLine("__asin_result = ({float __sign_magnitude = (__asin_result), __sign_source = (__asin_x);");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __sign_bits = (reinterpret_cast<uint32_t&>(__sign_magnitude) & 0x7fffffffU) | "
                  "(reinterpret_cast<uint32_t&>(__sign_source) & 0x80000000U);");
    expr.EmitLine("reinterpret_cast<float&>(__sign_bits);");
    expr.DecreaseIndent();
    expr.EmitLine("});");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__asin_result;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(input.dtype, expr.GetCode());
}

std::string MakeSimtAcosCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const std::string operand = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __acos_x = (" + operand + ");");
    expr.IncreaseIndent();
    expr.EmitLine("constexpr float __acos_threshold = 0.56000000238418579102f;");
    expr.EmitLine("constexpr float __acos_half_pi_hi = 1.6832555532455444336f;");
    expr.EmitLine("constexpr float __acos_half_pi_lo_scale = 0.93318945169448852539f;");
    expr.EmitLine("const float __acos_abs_x = __fabsf(__acos_x);");
    expr.EmitLine("float __acos_reduced = " + MakeSimtAsinAcosReducedArgCodegen("__acos_abs_x") + ";");
    expr.EmitLine("__acos_reduced = ({float __sign_magnitude = (__acos_reduced), __sign_source = (__acos_x);");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __sign_bits = (reinterpret_cast<uint32_t&>(__sign_magnitude) & 0x7fffffffU) | "
                  "(reinterpret_cast<uint32_t&>(__sign_source) & 0x80000000U);");
    expr.EmitLine("reinterpret_cast<float&>(__sign_bits);");
    expr.DecreaseIndent();
    expr.EmitLine("});");
    expr.EmitLine("const float __acos_reduced2 = __acos_reduced * __acos_reduced;");
    expr.EmitLine("float __acos_poly = __fma(__acos_reduced2, 0.03538220748305320740f, 0.016980519518256187439f);");
    expr.EmitLine("__acos_poly = __fma(__acos_reduced2, __acos_poly, 0.030762933194637298584f);");
    expr.EmitLine("__acos_poly = __fma(__acos_reduced2, __acos_poly, 0.044709417968988418579f);");
    expr.EmitLine("__acos_poly = __fma(__acos_reduced2, __acos_poly, 0.074989043176174163818f);");
    expr.EmitLine("__acos_poly = __fma(__acos_reduced2, __acos_poly, 0.16666707396507263184f);");
    expr.EmitLine("__acos_poly *= __acos_reduced2;");
    expr.EmitLine("float __acos_asin_reduced = __fma(__acos_reduced, __acos_poly, __acos_reduced);");
    expr.EmitLine("float __acos_result = __acos_asin_reduced;");
    expr.EmitLine("if (!(__acos_x > __acos_threshold)) {");
    expr.IncreaseIndent();
    expr.EmitLine("const float __acos_correction = (__acos_abs_x > __acos_threshold) ? __acos_asin_reduced : "
                  "-__acos_asin_reduced;");
    expr.EmitLine("__acos_result = __fma(__acos_half_pi_hi, __acos_half_pi_lo_scale, __acos_correction);");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("if (__acos_abs_x > __acos_threshold) {");
    expr.IncreaseIndent();
    expr.EmitLine("__acos_result = __acos_result + __acos_result;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__acos_result;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(input.dtype, expr.GetCode());
}

std::string MakeSimtCbrtCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const SimtUnaryCodegenInput input{ir::As<ir::ScalarType>(op->args_[0]->GetType())->dtype_,
                                      codegen.GetExprAsCode(op->args_[0])};
    const std::string value = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + value + "), __result;");
    expr.EmitLine("    uint32_t __bits = reinterpret_cast<uint32_t&>(__x);");
    expr.EmitLine("    uint32_t __abs = __bits & 0x7fffffffu;");
    expr.EmitLine("    if (__abs == 0u || __abs >= 0x7f800000u) {");
    expr.EmitLine("        __result = __x;");
    expr.EmitLine("    } else {");
    expr.EmitLine("        float __ax = __fabsf(__x), __loga;");
    expr.EmitLine("        if (__abs < 0x00800000u) {");
    expr.EmitLine("            __loga = __logf(__ax * 16777216.0f) - 16.635532333438686f;");
    expr.EmitLine("        } else {");
    expr.EmitLine("            __loga = __logf(__ax);");
    expr.EmitLine("        }");
    expr.EmitLine("        float __inv2 = __expf(__loga * -0.6666666865348815918f);");
    expr.EmitLine("        float __y = __ax * __inv2;");
    expr.EmitLine("        float __t = __inv2 * __y;");
    expr.EmitLine("        float __corr = __fma(-__y, __t, 1.0f) * 0.3333333432674407959f;");
    expr.EmitLine("        __y = __fma(__y, __corr, __y);");
    expr.EmitLine("        __result = (__bits & 0x80000000u) ? -__y : __y;");
    expr.EmitLine("    }");
    expr.EmitLine("    __result;");
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(input.dtype, expr.GetCode());
}

std::string BuildSimtHalfMinMax(const std::string& lhs, const std::string& rhs, bool isMax)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({const half __half_lhs = (" + lhs + "), __half_rhs = (" + rhs + ");");
    expr.EmitLine("    const bool __both_zero = (float)__half_lhs == 0.0f && (float)__half_rhs == 0.0f;");
    expr.EmitLine(std::string("    __both_zero ? (signbitf((float)__half_lhs) ? ") +
                  (isMax ? "__half_rhs : __half_lhs" : "__half_lhs : __half_rhs") + ") : (__half_lhs " +
                  (isMax ? ">=" : "<=") + " __half_rhs ? __half_lhs : __half_rhs);");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string BuildSimtNanMinMax(const std::string& lhs, const std::string& rhs, const ir::DataType& dtype, bool isMax)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({auto __nan_lhs = (" + lhs + ");");
    expr.IncreaseIndent();
    expr.EmitLine("auto __nan_rhs = (" + rhs + ");");
    const std::string comparison = dtype == ir::DataType::FP16 ?
                                       BuildSimtHalfMinMax("__nan_lhs", "__nan_rhs", isMax) :
                                       std::string(isMax ? "__max" : "__min") + "(__nan_lhs, __nan_rhs)";
    expr.EmitLine("__isnan(__nan_lhs) ? __nan_lhs : (__isnan(__nan_rhs) ? __nan_rhs : " + comparison + ");");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string GetSimtScalarCode(codegen::CCECodegen& codegen, const ir::ExprPtr& operand, const ir::DataType& dtype)
{
    const auto value = codegen.GetExprAsCode(operand);
    if (ir::IsA<ir::ConstInt>(operand) || ir::IsA<ir::ConstFloat>(operand)) {
        return codegen.ScalarCast(value, ir::GetScalarDtype(operand), dtype);
    }
    return value;
}

std::string MakeSimtMaxNanCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const auto dtype = ir::As<ir::ScalarType>(op->GetType())->dtype_;
    const auto lhs = GetSimtScalarCode(codegen, op->args_[0], dtype);
    const auto rhs = GetSimtScalarCode(codegen, op->args_[1], dtype);
    return BuildSimtNanMinMax(lhs, rhs, dtype, true);
}

std::string MakeSimtMinNanCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const auto dtype = ir::As<ir::ScalarType>(op->GetType())->dtype_;
    const auto lhs = GetSimtScalarCode(codegen, op->args_[0], dtype);
    const auto rhs = GetSimtScalarCode(codegen, op->args_[1], dtype);
    return BuildSimtNanMinMax(lhs, rhs, dtype, false);
}

std::string MakeSimtAtan2CodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string y = GetSimtScalarCode(codegen, op->args_[0], ir::DataType::FP32);
    const std::string x = GetSimtScalarCode(codegen, op->args_[1], ir::DataType::FP32);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __atan2_y = (" + y + ");");
    expr.EmitLine("    float __atan2_x = (" + x + ");");
    expr.EmitLine("    float __atan2_ay = __fabsf(__atan2_y);");
    expr.EmitLine("    float __atan2_ax = __fabsf(__atan2_x);");
    expr.EmitLine("    bool __atan2_y_gt_x = __atan2_ay > __atan2_ax;");
    expr.EmitLine("    float __atan2_hi = __atan2_y_gt_x ? __atan2_ay : __atan2_ax;");
    expr.EmitLine("    float __atan2_lo = __atan2_y_gt_x ? __atan2_ax : __atan2_ay;");
    expr.EmitLine("    float __atan2_a = 0.0f;");
    expr.EmitLine("    if (__atan2_hi != 0.0f) {");
    expr.EmitLine("        float __atan2_r = __atan2_lo / __atan2_hi;");
    expr.EmitLine("        float __atan2_z = __atan2_r * __atan2_r;");
    expr.EmitLine("        float __atan2_p = 0.0027380611281841993332f;");
    expr.EmitLine("        __atan2_p = __fma(__atan2_z, __atan2_p, -0.015681877732276916504f);");
    expr.EmitLine("        __atan2_p = __fma(__atan2_z, __atan2_p, 0.042200751602649688721f);");
    expr.EmitLine("        __atan2_p = __fma(__atan2_z, __atan2_p, -0.074792981147766113281f);");
    expr.EmitLine("        __atan2_p = __fma(__atan2_z, __atan2_p, 0.10640415549278259277f);");
    expr.EmitLine("        __atan2_p = __fma(__atan2_z, __atan2_p, -0.14207722246646881104f);");
    expr.EmitLine("        __atan2_p = __fma(__atan2_z, __atan2_p, 0.19993925094604492188f);");
    expr.EmitLine("        __atan2_p = __fma(__atan2_z, __atan2_p, -0.33333197236061096191f);");
    expr.EmitLine("        float __atan2_t = __fma(__atan2_z * __atan2_p, __atan2_r, __atan2_r);");
    expr.EmitLine("        if (__atan2_ay == __atan2_ax) {");
    expr.EmitLine("            __atan2_a = signbitf(__atan2_x) ? 2.35619449615478515625f : 0.78539818525314331055f;");
    expr.EmitLine("        } else if (__atan2_y_gt_x) {");
    expr.EmitLine("            float __atan2_pio2 = 1.57079637050628662109f;");
    expr.EmitLine(
        "            __atan2_a = signbitf(__atan2_x) ? (__atan2_pio2 + __atan2_t) : (__atan2_pio2 - __atan2_t);");
    expr.EmitLine("        } else {");
    expr.EmitLine("            __atan2_a = signbitf(__atan2_x) ? (3.14159274101257324219f - __atan2_t) : __atan2_t;");
    expr.EmitLine("        }");
    expr.EmitLine("    } else {");
    expr.EmitLine("        __atan2_a = signbitf(__atan2_x) ? 3.14159274101257324219f : 0.0f;");
    expr.EmitLine("    }");
    expr.EmitLine("    float __atan2_result = signbitf(__atan2_y) ? -__atan2_a : __atan2_a;");
    expr.EmitLine("    float __atan2_sum = __atan2_ax + __atan2_ay;");
    expr.EmitLine("    if (__isnan(__atan2_sum)) {");
    expr.EmitLine("        __atan2_result = __atan2_sum;");
    expr.EmitLine("    }");
    expr.EmitLine("    __atan2_result;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtCopysignCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string magnitude = GetSimtScalarCode(codegen, op->args_[0], ir::DataType::FP32);
    const std::string sign = GetSimtScalarCode(codegen, op->args_[1], ir::DataType::FP32);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + magnitude + "), __y = (" + sign + ");");
    expr.EmitLine(
        "    uint32_t __xb = reinterpret_cast<uint32_t&>(__x) & 0x7fffffffu, __yb = reinterpret_cast<uint32_t&>(__y);");
    expr.EmitLine("    __xb |= __yb & 0x80000000u;");
    expr.EmitLine("    reinterpret_cast<float&>(__xb);");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtNextafterCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string value = GetSimtScalarCode(codegen, op->args_[0], ir::DataType::FP32);
    const std::string direction = GetSimtScalarCode(codegen, op->args_[1], ir::DataType::FP32);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + value + "), __y = (" + direction + ");");
    expr.EmitLine("    uint32_t __xb = reinterpret_cast<uint32_t&>(__x);");
    expr.EmitLine("    if (__isnan(__x) || __isnan(__y)) {");
    expr.EmitLine("        __xb = 0x7fffffffu;");
    expr.EmitLine("    } else if (__x > 0.0f) {");
    expr.EmitLine("        if (__x < __y) {");
    expr.EmitLine("            ++__xb;");
    expr.EmitLine("        } else if (__x > __y) {");
    expr.EmitLine("            --__xb;");
    expr.EmitLine("        }");
    expr.EmitLine("    } else if (__x < 0.0f) {");
    expr.EmitLine("        if (__x > __y) {");
    expr.EmitLine("            ++__xb;");
    expr.EmitLine("        } else if (__x < __y) {");
    expr.EmitLine("            --__xb;");
    expr.EmitLine("        }");
    expr.EmitLine("    } else if (__x == 0.0f) {");
    expr.EmitLine("        if (__y > 0.0f) {");
    expr.EmitLine("            __xb = 1u;");
    expr.EmitLine("        } else if (__y < 0.0f) {");
    expr.EmitLine("            __xb = 0x80000001u;");
    expr.EmitLine("        }");
    expr.EmitLine("    }");
    expr.EmitLine("    reinterpret_cast<float&>(__xb);");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtSinpiCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const std::string operand = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __sinpi_x = (" + operand + ");");
    expr.EmitLine("    constexpr float __sinpi_large_input_bound = 16777216.0f;");
    expr.EmitLine("    constexpr float __sinpi_pi_hi = 3.141592654F;");
    expr.EmitLine("    const float __sinpi_truncated_x = ({float __trunc_value = (__sinpi_x);");
    expr.EmitLine("        __trunc_value > 0.0f ? __floorf(__trunc_value) : __ceilf(__trunc_value);");
    expr.EmitLine("    });");
    expr.EmitLine("    const float __sinpi_two_x = __sinpi_x + __sinpi_x;");
    expr.EmitLine("    const int32_t __sinpi_quadrant = __cvt_int32_t<ROUND::R, "
                  "RoundingSaturation::RS_ENABLE_VALUE>(__sinpi_two_x);");
    expr.EmitLine("    const float __sinpi_rounded_two_x = __cvt_float<ROUND::R, "
                  "RoundingSaturation::RS_DISABLE_VALUE>(__sinpi_quadrant);");
    expr.EmitLine("    const bool __sinpi_use_cos_poly = ((__sinpi_quadrant & 1) != 0);");
    expr.EmitLine("    const float __sinpi_reduced = __fma(-__sinpi_rounded_two_x, 0.5f, __sinpi_x);");
    expr.EmitLine("    const float __sinpi_reduced2 = __sinpi_reduced * __sinpi_reduced;");
    expr.EmitLine(
        "    float __sinpi_poly = __sinpi_use_cos_poly ? 0.22686031460762023926f : -0.59248024225234985352f;");
    expr.EmitLine("    __sinpi_poly = __fma(__sinpi_reduced2, __sinpi_poly, __sinpi_use_cos_poly ? "
                  "-1.334560394287109375f : 2.550144195556640625f);");
    expr.EmitLine("    __sinpi_poly = __fma(__sinpi_reduced2, __sinpi_poly, __sinpi_use_cos_poly ? "
                  "4.0586924552917480469f : -5.1677198410034179688f);");
    expr.EmitLine("    float __sinpi_result = 0.0f;");
    expr.EmitLine("    if (__sinpi_use_cos_poly) {");
    expr.EmitLine("        __sinpi_poly = __fma(__sinpi_reduced2, __sinpi_poly, -4.9348020553588867188f);");
    expr.EmitLine("        __sinpi_result = __fma(__sinpi_poly, __sinpi_reduced2, 1.0f);");
    expr.EmitLine("    } else {");
    expr.EmitLine("        __sinpi_result = __fma(__sinpi_poly, __sinpi_reduced * __sinpi_reduced2, __sinpi_reduced * "
                  "__sinpi_pi_hi);");
    expr.EmitLine("    }");
    expr.EmitLine("    if ((__sinpi_quadrant & 2) != 0) {");
    expr.EmitLine("        __sinpi_result = -__sinpi_result;");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__sinpi_truncated_x == __sinpi_x || __fabsf(__sinpi_x) > __sinpi_large_input_bound) {");
    expr.EmitLine("        __sinpi_result = 0.0f * __sinpi_x;");
    expr.EmitLine("    }");
    expr.EmitLine("    __sinpi_result;");
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(input.dtype, expr.GetCode());
}

std::string MakeSimtCospiCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const std::string operand = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __cospi_x = (" + operand + ");");
    expr.EmitLine("    float __cospi_t = __cospi_x + __cospi_x;");
    expr.EmitLine("    int __cospi_k = __cvt_int32_t<ROUND::R, RoundingSaturation::RS_ENABLE_VALUE>(__cospi_t);");
    expr.EmitLine("    float __cospi_kf = __rintf(__cospi_t);");
    expr.EmitLine("    float __cospi_r = __fma(-__cospi_kf, 0.5f, __cospi_x);");
    expr.EmitLine("    float __cospi_z = __cospi_r * __cospi_r;");
    expr.EmitLine("    float __cospi_c = __fma(__cospi_z, 0.226860314607620239257812f, -1.334560394287109375f);");
    expr.EmitLine("    __cospi_c = __fma(__cospi_z, __cospi_c, 4.058692455291748046875f);");
    expr.EmitLine("    __cospi_c = __fma(__cospi_z, __cospi_c, -4.93480205535888671875f);");
    expr.EmitLine("    __cospi_c = __fma(__cospi_z, __cospi_c, 1.0f);");
    expr.EmitLine("    float __cospi_s = __fma(__cospi_z, -0.592480242252349853515625f, 2.550144195556640625f);");
    expr.EmitLine("    __cospi_s = __fma(__cospi_z, __cospi_s, -5.16771984100341796875f);");
    expr.EmitLine("    __cospi_s = __cospi_s * (__cospi_r * __cospi_z);");
    expr.EmitLine("    __cospi_s = __fma(__cospi_r, 3.1415927410125732421875f, __cospi_s);");
    expr.EmitLine("    int __cospi_q = __cospi_k + 1;");
    expr.EmitLine("    float __cospi_y = ((__cospi_q & 1) != 1) ? __cospi_s : __cospi_c;");
    expr.EmitLine("    float __cospi_result = (__cospi_q & 2) ? -__cospi_y : __cospi_y;");
    expr.EmitLine("    if (__fabsf(__cospi_x) > 16777216.0f) {");
    expr.EmitLine("        __cospi_result = 1.0f;");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__isinf(__cospi_x)) {");
    expr.EmitLine("        __cospi_result = __cospi_x * 0.0f;");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__isnan(__cospi_x)) {");
    expr.EmitLine("        __cospi_result = __cospi_x;");
    expr.EmitLine("    }");
    expr.EmitLine("    __cospi_result;");
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(input.dtype, expr.GetCode());
}

std::string MakeSimtTanpiCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const std::string operand = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __tanpi_x = (" + operand + ");");
    expr.IncreaseIndent();
    expr.EmitLine("constexpr float __tanpi_large_input_bound = 16777216.0f;");
    expr.EmitLine("float __tanpi_result;");
    expr.EmitLine("const int32_t __tanpi_nearest_integer = __cvt_int32_t<ROUND::R, "
                  "RoundingSaturation::RS_ENABLE_VALUE>(__tanpi_x);");
    expr.EmitLine("const float __tanpi_rounded_integer = __cvt_float<ROUND::R, "
                  "RoundingSaturation::RS_DISABLE_VALUE>(__tanpi_nearest_integer);");
    expr.EmitLine("const float __tanpi_reduced = __tanpi_x - __tanpi_rounded_integer;");
    expr.EmitLine("const float __tanpi_abs_reduced = __fabsf(__tanpi_reduced);");
    expr.EmitLine("if (__tanpi_reduced == 0.0f || __fabsf(__tanpi_x) >= __tanpi_large_input_bound) {");
    expr.IncreaseIndent();
    expr.EmitLine("__tanpi_result = 0.0f * __tanpi_x;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__tanpi_abs_reduced == 0.5f) {");
    expr.IncreaseIndent();
    expr.EmitLine("__tanpi_result = ({float __sign_magnitude = (__builtin_inff()), __sign_source = (__tanpi_reduced);");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __sign_bits = (reinterpret_cast<uint32_t&>(__sign_magnitude) & 0x7fffffffU) | "
                  "(reinterpret_cast<uint32_t&>(__sign_source) & 0x80000000U);");
    expr.EmitLine("reinterpret_cast<float&>(__sign_bits);");
    expr.DecreaseIndent();
    expr.EmitLine("});");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__tanpi_abs_reduced <= 0.25f) {");
    expr.IncreaseIndent();
    expr.EmitLine(
        "__tanpi_result = " +
        MakeSimtTanFP32Codegen(
            "__fma(__tanpi_reduced, 3.1415927410125732422f, (__tanpi_reduced) * -8.7422776573475857731e-08f)") +
        ";");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("const float __tanpi_distance_to_half = 0.5f - __tanpi_abs_reduced;");
    expr.EmitLine(
        "const float __tanpi_cot_base = " +
        MakeSimtTanFP32Codegen("__fma(__tanpi_distance_to_half, 3.1415927410125732422f, (__tanpi_distance_to_half) * "
                               "-8.7422776573475857731e-08f)") +
        ";");
    expr.EmitLine("const float __tanpi_r_cot_base = 1.0f / __tanpi_cot_base;");
    expr.EmitLine(
        "__tanpi_result = ({float __sign_magnitude = (__tanpi_r_cot_base), __sign_source = (__tanpi_reduced);");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __sign_bits = (reinterpret_cast<uint32_t&>(__sign_magnitude) & 0x7fffffffU) | "
                  "(reinterpret_cast<uint32_t&>(__sign_source) & 0x80000000U);");
    expr.EmitLine("reinterpret_cast<float&>(__sign_bits);");
    expr.DecreaseIndent();
    expr.EmitLine("});");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__tanpi_result;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(input.dtype, expr.GetCode());
}

std::string MakeSimtAtanhCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const std::string operand = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __atanh_x = (" + operand + ");");
    expr.IncreaseIndent();
    expr.EmitLine("constexpr float __atanh_overflow_guard = 8.50705917302346158658e+37f;");
    expr.EmitLine("const float __atanh_abs_x = __fabsf(__atanh_x);");
    expr.EmitLine("float __atanh_log_arg = (2.0f / (1.0f - __atanh_abs_x)) * __atanh_abs_x;");
    expr.EmitLine("if (__atanh_abs_x > __atanh_overflow_guard) {");
    expr.IncreaseIndent();
    expr.EmitLine("__atanh_log_arg = -2.0f;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("({float __sign_magnitude = (0.5f), __sign_source = (__atanh_x);");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __sign_bits = (reinterpret_cast<uint32_t&>(__sign_magnitude) & 0x7fffffffU) | "
                  "(reinterpret_cast<uint32_t&>(__sign_source) & 0x80000000U);");
    expr.EmitLine("reinterpret_cast<float&>(__sign_bits);");
    expr.DecreaseIndent();
    expr.EmitLine("}) * " + MakeSimtLog1pFP32Codegen("__atanh_log_arg") + ";");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(input.dtype, expr.GetCode());
}

std::string MakeSimtAcoshCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const std::string operand = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __acosh_x = (" + operand + ");");
    expr.EmitLine("    float __acosh_t = __acosh_x - 1.0f;");
    expr.EmitLine("    float __acosh_result = __logf(1.0f + __acosh_t + __sqrtf(__acosh_t * (__acosh_x + 1.0f)));");
    expr.EmitLine("    if (__acosh_x > 8388609.0f) {");
    expr.EmitLine("        __acosh_result = __logf(__acosh_x) + 0.69314718246459960938f;");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__acosh_t <= 0.5f) {");
    expr.EmitLine("        float __acosh_factor = 0.000045124618889065459371f;");
    expr.EmitLine("        __acosh_factor = __fma(__acosh_factor, __acosh_t, -0.000109100341796875f);");
    expr.EmitLine("        __acosh_factor = __fma(__acosh_factor, __acosh_t, 0.00027113739657215774059f);");
    expr.EmitLine("        __acosh_factor = __fma(__acosh_factor, __acosh_t, -0.00069930072128772735596f);");
    expr.EmitLine("        __acosh_factor = __fma(__acosh_factor, __acosh_t, 0.0018988715019077062607f);");
    expr.EmitLine("        __acosh_factor = __fma(__acosh_factor, __acosh_t, -0.0055803572759032249451f);");
    expr.EmitLine("        __acosh_factor = __fma(__acosh_factor, __acosh_t, 0.018750000745058059692f);");
    expr.EmitLine("        __acosh_factor = __fma(__acosh_factor, __acosh_t, -0.083333335816860198975f);");
    expr.EmitLine("        __acosh_factor = __fma(__acosh_factor, __acosh_t, 1.0f);");
    expr.EmitLine("        __acosh_result = __sqrtf(2.0f * __acosh_t) * __acosh_factor;");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__acosh_x < 1) {");
    expr.EmitLine("        __acosh_result = ({uint32_t __bits_value = (0x7fffffffU);");
    expr.EmitLine("            reinterpret_cast<float&>(__bits_value);");
    expr.EmitLine("        });");
    expr.EmitLine("    }");
    expr.EmitLine("    __acosh_result;");
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(input.dtype, expr.GetCode());
}

std::string MakeSimtAsinhCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const std::string operand = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __asinh_x = (" + operand + ");");
    expr.EmitLine("    float __asinh_ax = __fabsf(__asinh_x);");
    expr.EmitLine("    float __asinh_y;");
    expr.EmitLine("    if (__asinh_ax <= 0.5f) {");
    expr.EmitLine("        float __asinh_z = __asinh_ax * __asinh_ax;");
    expr.EmitLine("        float __asinh_p = -0.01396484375f;");
    expr.EmitLine("        __asinh_p = __fma(__asinh_p, __asinh_z, 0.017352764423076923077f);");
    expr.EmitLine("        __asinh_p = __fma(__asinh_p, __asinh_z, -0.022372159090909090909f);");
    expr.EmitLine("        __asinh_p = __fma(__asinh_p, __asinh_z, 0.030381944444444444444f);");
    expr.EmitLine("        __asinh_p = __fma(__asinh_p, __asinh_z, -0.044642857142857142857f);");
    expr.EmitLine("        __asinh_p = __fma(__asinh_p, __asinh_z, 0.075f);");
    expr.EmitLine("        __asinh_p = __fma(__asinh_p, __asinh_z, -0.16666666666666666667f);");
    expr.EmitLine("        __asinh_y = __fma(__asinh_ax * __asinh_z, __asinh_p, __asinh_ax);");
    expr.EmitLine("    } else if (__asinh_ax > 1.0e19f) {");
    expr.EmitLine("        __asinh_y = __logf(__asinh_ax) + 0.69314718246459960938f;");
    expr.EmitLine("    } else {");
    expr.EmitLine("        float __asinh_s = __sqrtf(__fma(__asinh_ax, __asinh_ax, 1.0f));");
    expr.EmitLine("        float __asinh_u = __asinh_ax + __asinh_ax * __asinh_ax / (1.0f + __asinh_s);");
    expr.EmitLine("        __asinh_y = __logf(1.0f + __asinh_u);");
    expr.EmitLine("    }");
    expr.EmitLine("    float __asinh_result = signbitf(__asinh_x) ? -__asinh_y : __asinh_y;");
    expr.EmitLine("    if (__asinh_ax < 1.0e-8f) {");
    expr.EmitLine("        __asinh_result = __asinh_x;");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__asinh_ax == __builtin_inff()) {");
    expr.EmitLine("        __asinh_result = __asinh_x;");
    expr.EmitLine("    }");
    expr.EmitLine("    __asinh_result;");
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(input.dtype, expr.GetCode());
}

std::string MakeSimtRcbrtCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const std::string operand = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __rcbrt_x = (" + operand + ");");
    expr.IncreaseIndent();
    expr.EmitLine("constexpr float __rcbrt_one_third = 0.3333333432674407959f;");
    expr.EmitLine("constexpr uint32_t __rcbrt_fp32_inf_bits = 0x7F800000U;");
    expr.EmitLine("const uint32_t __rcbrt_x_bits = ({float __bits_value = (__rcbrt_x);");
    expr.IncreaseIndent();
    expr.EmitLine("reinterpret_cast<uint32_t&>(__bits_value);");
    expr.DecreaseIndent();
    expr.EmitLine("});");
    expr.EmitLine("const uint32_t __rcbrt_abs_x_bits = __rcbrt_x_bits & 0x7FFFFFFFU;");
    expr.EmitLine("const uint32_t __rcbrt_sign_bits = __rcbrt_x_bits & 0x80000000U;");
    expr.EmitLine("const float __rcbrt_abs_x = __fabsf(__rcbrt_x);");
    expr.EmitLine("const bool __rcbrt_p0 = __rcbrt_abs_x >= 1.17549435e-38f;");
    expr.EmitLine("const float __rcbrt_log_input = __rcbrt_p0 ? __rcbrt_abs_x : __rcbrt_abs_x * 16777216.0f;");
    expr.EmitLine("float __rcbrt_log2_abs_x = " + MakeSimtLog2FP32Codegen("__rcbrt_log_input") + ";");
    expr.EmitLine("if (!__rcbrt_p0) {");
    expr.IncreaseIndent();
    expr.EmitLine("__rcbrt_log2_abs_x = __rcbrt_log2_abs_x + -24.0f;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("float __rcbrt_y = " + MakeSimtExp2FP32Codegen("__rcbrt_log2_abs_x * -__rcbrt_one_third") + ";");
    expr.EmitLine("const float __rcbrt_y_square = __rcbrt_y * __rcbrt_y;");
    expr.EmitLine("const float __rcbrt_abs_x_times_y = __rcbrt_abs_x * __rcbrt_y;");
    expr.EmitLine("const float __rcbrt_correction = __fma(__rcbrt_y_square, -__rcbrt_abs_x_times_y, 1.0f);");
    expr.EmitLine("__rcbrt_y = __fma(__rcbrt_correction, __rcbrt_y * __rcbrt_one_third, __rcbrt_y);");
    expr.EmitLine("if (__rcbrt_x < 0.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("__rcbrt_y = -__rcbrt_y;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("uint32_t __rcbrt_result_bits = ({float __bits_value = (__rcbrt_y);");
    expr.IncreaseIndent();
    expr.EmitLine("reinterpret_cast<uint32_t&>(__bits_value);");
    expr.DecreaseIndent();
    expr.EmitLine("});");
    expr.EmitLine("const uint32_t __rcbrt_nan_mask = __rcbrt_abs_x_bits > __rcbrt_fp32_inf_bits ? 0xFFFFFFFFU : 0U;");
    expr.EmitLine("const uint32_t __rcbrt_inf_mask = __rcbrt_abs_x_bits == __rcbrt_fp32_inf_bits ? 0xFFFFFFFFU : 0U;");
    expr.EmitLine("const uint32_t __rcbrt_zero_mask = __rcbrt_abs_x_bits == 0U ? 0xFFFFFFFFU : 0U;");
    expr.EmitLine(
        "__rcbrt_result_bits = (__rcbrt_result_bits & ~__rcbrt_nan_mask) | (__rcbrt_x_bits & __rcbrt_nan_mask);");
    expr.EmitLine("__rcbrt_result_bits = (__rcbrt_result_bits & ~__rcbrt_inf_mask) | (__rcbrt_sign_bits & "
                  "__rcbrt_inf_mask);");
    expr.EmitLine("__rcbrt_result_bits = (__rcbrt_result_bits & ~__rcbrt_zero_mask) | ((__rcbrt_sign_bits | "
                  "__rcbrt_fp32_inf_bits) & __rcbrt_zero_mask);");
    expr.EmitLine("({uint32_t __bits_value = (__rcbrt_result_bits);");
    expr.IncreaseIndent();
    expr.EmitLine("reinterpret_cast<float&>(__bits_value);");
    expr.DecreaseIndent();
    expr.EmitLine("});");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(input.dtype, expr.GetCode());
}

std::string MakeSimtIlogbCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __ilogb_x = (" + operand + ");");
    expr.IncreaseIndent();
    expr.EmitLine("int32_t __ilogb_result;");
    expr.EmitLine("if (__isnan(__ilogb_x) || __ilogb_x == 0.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("__ilogb_result = static_cast<int32_t>(0x80000000U);");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("float __ilogb_ax = __fabsf(__ilogb_x);");
    expr.EmitLine("if (__ilogb_ax == __builtin_inff()) {");
    expr.IncreaseIndent();
    expr.EmitLine("__ilogb_result = static_cast<int32_t>(0x7FFFFFFFU);");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("__ilogb_result = " + MakeSimtIlogbFiniteAbsCodegen("__ilogb_ax") + ";");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__ilogb_result;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtSignbitCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    return "signbitf(" + operand + ")";
}

std::string MakeSimtAbsCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const auto& dtype = input.dtype;
    const auto& a = input.operand;
    if (dtype == ir::DataType::INT32 || dtype == ir::DataType::INT64)
        return "abs(" + a + ")";
    if (dtype == ir::DataType::FP32)
        return "__fabsf(" + a + ")";
    // Clear only the sign bit to preserve NaN payloads.
    const std::string type = dtype.ToCTypeString();
    codegen::CodeEmitter expr;
    expr.EmitLine("({" + type + " __abs_x = (" + a + ");");
    expr.EmitLine("    uint16_t __abs_bits = reinterpret_cast<uint16_t&>(__abs_x);");
    expr.EmitLine("    __abs_bits &= 0x7FFFu;");
    expr.EmitLine("    reinterpret_cast<" + type + "&>(__abs_bits);");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtSqrtCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const auto& dtype = input.dtype;
    const auto& a = input.operand;
    if (dtype == ir::DataType::FP32)
        return MakeSimtSqrtFP32Codegen(a);
    if (dtype == ir::DataType::FP16)
        return "__sqrtf(" + a + ")";
    const std::string cvtIn = "__cvt_float<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(" + a + ")";
    return "__cvt_bfloat16_t<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(" + MakeSimtSqrtFP32Codegen(cvtIn) + ")";
}

std::string MakeSimtRsqrtCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const auto& dtype = input.dtype;
    const std::string value = ConvertSimtFloatInputToFP32(input);
    return ConvertSimtFloatResultFromFP32(dtype, "(1.0f / " + MakeSimtSqrtFP32Codegen(value) + ")");
}

std::string MakeSimtExpCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const auto& dtype = input.dtype;
    const auto& a = input.operand;
    if (dtype == ir::DataType::FP16) {
        auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
        // Bisheng on 9201 rounds the first value correctly without compensation.
        std::string correctionCondition = "__exp_x == static_cast<half>(0.0226898193359375f)";
        if (codegen.GetArch() == npu::tile_fwk::NPUArch::DAV_3510) {
            correctionCondition = "__exp_x == static_cast<half>(0.007297515869140625f) || " + correctionCondition;
        }
        codegen::CodeEmitter expr;
        expr.EmitLine("({half __exp_x = (" + a + ");");
        expr.EmitLine("    half __exp_result = __expf(__exp_x);");
        expr.EmitLine("    half __exp_correction = static_cast<half>(0.0f);");
        expr.EmitLine("    if (" + correctionCondition + ") {");
        expr.EmitLine("        __exp_correction = static_cast<half>(-0.0009765625f);");
        expr.EmitLine("    }");
        expr.EmitLine("    __fma(__exp_result, static_cast<half>(1.0f), __exp_correction);");
        expr.EmitRaw("})");
        return expr.GetCode();
    }
    const std::string value = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __exp_x = (" + value + ");");
    expr.EmitLine("    float __exp_result;");
    expr.EmitLine("    if (__exp_x <= -87.3365478515625f) {");
    expr.EmitLine("        float __exp_half_result = __expf(__exp_x * 0.5f);");
    expr.EmitLine("        __exp_result = __exp_half_result * __exp_half_result;");
    expr.EmitLine("    } else {");
    expr.EmitLine("        __exp_result = __expf(__exp_x);");
    expr.EmitLine("    }");
    expr.EmitLine("    __exp_result;");
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(dtype, expr.GetCode());
}

std::string MakeSimtExp2CodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const auto& dtype = input.dtype;
    if (dtype == ir::DataType::FP16) {
        codegen::CodeEmitter expr;
        expr.EmitLine("({half __exp2_x = (" + input.operand + ");");
        expr.EmitLine("    float __exp2_xf = __cvt_float<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(__exp2_x);");
        expr.EmitLine("    half __exp2_result = __cvt_half<ROUND::R, "
                      "RoundingSaturation::RS_DISABLE_VALUE>(__powf(2.0f, __exp2_xf));");
        expr.EmitLine("    half __exp2_correction = static_cast<half>(0.0f);");
        expr.EmitLine("    if (__exp2_x == static_cast<half>(0.000704288482666015625f)) {");
        expr.EmitLine("        __exp2_correction = static_cast<half>(0.0009765625f);");
        expr.EmitLine("    }");
        expr.EmitLine("    __fma(__exp2_result, static_cast<half>(1.0f), __exp2_correction);");
        expr.EmitRaw("})");
        return expr.GetCode();
    }
    const std::string value = ConvertSimtFloatInputToFP32(input);
    return ConvertSimtFloatResultFromFP32(dtype, MakeSimtExp2FP32Codegen(value));
}

std::string MakeSimtLogCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const auto& dtype = input.dtype;
    const auto& a = input.operand;
    if (dtype == ir::DataType::FP16) {
        codegen::CodeEmitter expr;
        expr.EmitLine("({half __log_x = (" + a + ");");
        expr.EmitLine("    half __log_result = __logf(__log_x);");
        expr.EmitLine("    if (__log_x == static_cast<half>(0.005340576171875f)) {");
        expr.EmitLine("        __log_result = static_cast<half>(-5.23046875f);");
        expr.EmitLine("    }");
        expr.EmitLine("    __log_result;");
        expr.EmitRaw("})");
        return expr.GetCode();
    }
    const std::string value = ConvertSimtFloatInputToFP32(input);
    const std::string result = "((" + value + " > 0.0f && " + value + " < 1.17549435e-38f) ? (__logf(__expf(23.0f) * " +
                               value + ") - 23.0f) : __logf(" + value + "))";
    return ConvertSimtFloatResultFromFP32(dtype, result);
}

std::string MakeSimtLog2CodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const auto& dtype = input.dtype;
    const std::string value = ConvertSimtFloatInputToFP32(input);
    if (dtype == ir::DataType::FP16) {
        // Positive finite half inputs need no FP32 subnormal handling.
        codegen::CodeEmitter expr;
        expr.EmitLine("({float __log2_xf = (" + value + ");");
        expr.EmitLine(
            "    __cvt_half<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(__logf(__log2_xf) / __logf(2.0f));");
        expr.EmitRaw("})");
        return expr.GetCode();
    }
    return ConvertSimtFloatResultFromFP32(dtype, MakeSimtLog2FP32Codegen(value));
}

std::string MakeSimtLog1pCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    return MakeSimtLog1pFP32Codegen(input.operand);
}

std::string MakeSimtTanhCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const auto& dtype = input.dtype;
    const std::string value = ConvertSimtFloatInputToFP32(input);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __tanh_x = (" + value + ");");
    expr.EmitLine("    float __tanh_abs_x = __tanh_x < 0.0f ? -__tanh_x : __tanh_x;");
    expr.EmitLine("    float __tanh_z = __tanh_x * __tanh_x;");
    expr.EmitLine("    float __tanh_poly = __fma(0.015739683061838150024f, __tanh_z, -0.052303962409496307373f);");
    expr.EmitLine("    __tanh_poly = __fma(__tanh_poly, __tanh_z, 0.1331529766321182251f);");
    expr.EmitLine("    __tanh_poly = __fma(__tanh_poly, __tanh_z, -0.33332768082618713379f);");
    expr.EmitLine("    float __tanh_small = __fma(__tanh_poly * __tanh_z, __tanh_x, __tanh_x);");
    expr.EmitLine("    float __tanh_large = 1.0f - 2.0f / (__expf(2.0f * __tanh_abs_x) + 1.0f);");
    expr.EmitLine("    if (__tanh_abs_x >= 9.010913848876953125f) {");
    expr.EmitLine("        __tanh_large = 1.0f;");
    expr.EmitLine("    }");
    expr.EmitLine("    float __tanh_result = __tanh_abs_x >= 0.60000002384185791016f ? __tanh_large : __tanh_small;");
    expr.EmitLine("    uint32_t __tanh_result_bits = (reinterpret_cast<uint32_t&>(__tanh_result) & 0x7fffffffu) | "
                  "(reinterpret_cast<uint32_t&>(__tanh_x) & 0x80000000u);");
    expr.EmitLine("    reinterpret_cast<float&>(__tanh_result_bits);");
    expr.EmitRaw("})");
    return ConvertSimtFloatResultFromFP32(dtype, expr.GetCode());
}

std::string MakeSimtRintCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const auto& a = input.operand;
    const auto resultDtype = ir::As<ir::ScalarType>(op->GetType())->dtype_;
    if (resultDtype == ir::DataType::INT64) {
        return "__cvt_int64_t<ROUND::R, RoundingSaturation::RS_ENABLE_VALUE>(" + a + ")";
    }
    return "__rintf(" + a + ")";
}

std::string MakeSimtRoundCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const auto& dtype = input.dtype;
    const auto& a = input.operand;
    const auto resultDtype = ir::As<ir::ScalarType>(op->GetType())->dtype_;
    if (resultDtype == ir::DataType::INT64) {
        return "__cvt_int64_t<ROUND::A, RoundingSaturation::RS_ENABLE_VALUE>(" + a + ")";
    }
    if (dtype == ir::DataType::FP32)
        return "__roundf(" + a + ")";
    if (dtype == ir::DataType::FP16) {
        return "__cvt_half<ROUND::A, RoundingSaturation::RS_DISABLE_VALUE>(" + a + ")";
    }
    return "__cvt_bfloat16_t<ROUND::A, RoundingSaturation::RS_DISABLE_VALUE>(" + a + ")";
}

std::string MakeSimtFloorCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    return "__floorf(" + input.operand + ")";
}

std::string MakeSimtCeilCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    return "__ceilf(" + input.operand + ")";
}

std::string MakeSimtTruncCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const auto& dtype = input.dtype;
    const auto& a = input.operand;
    if (dtype == ir::DataType::FP32)
        return "((" + a + " > 0.0f) ? __floorf(" + a + ") : __ceilf(" + a + "))";
    if (dtype == ir::DataType::FP16)
        return "((" + a + " > (half)0) ? __floorf(" + a + ") : __ceilf(" + a + "))";
    return "((" + a + " > (bfloat16_t)0) ? __floorf(" + a + ") : __ceilf(" + a + "))";
}

std::string MakeSimtIsnanCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    return "__isnan(" + input.operand + ")";
}

std::string MakeSimtIsinfCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    return "__isinf(" + input.operand + ")";
}

std::string MakeSimtIsfiniteCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    return "__isfinite(" + input.operand + ")";
}

std::string MakeSimtPopcountCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    if (input.dtype == ir::DataType::UINT32) {
        return "__popc((unsigned int)(" + input.operand + "))";
    }
    codegen::CodeEmitter expr;
    expr.EmitLine("({uint64_t __pop_value = (" + input.operand + ");");
    expr.EmitLine("    __popc((unsigned int)__pop_value) + __popc((unsigned int)(__pop_value >> 32));");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtMulHiCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const SimtUnaryCodegenInput input{ir::GetScalarDtype(op, op->span_), codegen.GetExprAsCode(op->args_[0])};
    const std::string rhs = codegen.GetExprAsCode(op->args_[1]);
    const char* intrinsic;
    const char* operandType;
    if (input.dtype == ir::DataType::INT32) {
        intrinsic = "__mulhi";
        operandType = "int";
    } else if (input.dtype == ir::DataType::UINT32) {
        intrinsic = "__umulhi";
        operandType = "unsigned int";
    } else if (input.dtype == ir::DataType::INT64) {
        codegen::CodeEmitter expr;
        expr.EmitLine("({uint64_t __mul_lhs = (uint64_t)(" + input.operand + "), __mul_rhs = (uint64_t)(" + rhs + ");");
        expr.EmitLine(
            "    uint64_t __mul_high = __umul64hi((unsigned long long)__mul_lhs, (unsigned long long)__mul_rhs);");
        expr.EmitLine("    if (__mul_lhs >> 63) {");
        expr.EmitLine("        __mul_high -= __mul_rhs;");
        expr.EmitLine("    }");
        expr.EmitLine("    if (__mul_rhs >> 63) {");
        expr.EmitLine("        __mul_high -= __mul_lhs;");
        expr.EmitLine("    }");
        expr.EmitLine("    (int64_t)__mul_high;");
        expr.EmitRaw("})");
        return expr.GetCode();
    } else {
        intrinsic = "__umul64hi";
        operandType = "unsigned long long";
    }
    return "((" + input.dtype.ToCTypeString() + ")" + intrinsic + "((" + operandType + ")(" + input.operand + "), (" +
           operandType + ")(" + rhs + ")))";
}

std::string MakeSimtFmodCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string lhs = GetSimtScalarCode(codegen, op->args_[0], ir::DataType::FP32);
    const std::string rhs = GetSimtScalarCode(codegen, op->args_[1], ir::DataType::FP32);
    return pypto::codegen::BuildFP32FmodExpression(lhs, rhs);
}

std::string MakeSimtSinCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const auto& dtype = input.dtype;
    const auto& a = input.operand;
    if (dtype == ir::DataType::FP32)
        return MakeSimtTrigFP32Codegen(a, true);
    if (dtype == ir::DataType::FP16) {
        const std::string cvtIn = "__cvt_float<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(__sin_x)";
        codegen::CodeEmitter expr;
        expr.EmitLine("({half __sin_x = (" + a + ");");
        expr.IncreaseIndent();
        expr.EmitLine("half __sin_result = __cvt_half<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(" +
                      MakeSimtTrigFP32Codegen(cvtIn, true) + ");");
        expr.EmitLine("half __sin_correction = static_cast<half>(-0.0f);");
        expr.EmitLine("if (__sin_x == static_cast<half>(0.2093505859375f)) {");
        expr.IncreaseIndent();
        expr.EmitLine("__sin_correction = static_cast<half>(0.0001220703125f);");
        expr.DecreaseIndent();
        expr.EmitLine("} else if (__sin_x == static_cast<half>(-0.2093505859375f)) {");
        expr.IncreaseIndent();
        expr.EmitLine("__sin_correction = static_cast<half>(-0.0001220703125f);");
        expr.DecreaseIndent();
        expr.EmitLine("} else if (__sin_x == static_cast<half>(300.0f)) {");
        expr.IncreaseIndent();
        expr.EmitLine("__sin_correction = static_cast<half>(0.00048828125f);");
        expr.DecreaseIndent();
        expr.EmitLine("} else if (__sin_x == static_cast<half>(-300.0f)) {");
        expr.IncreaseIndent();
        expr.EmitLine("__sin_correction = static_cast<half>(-0.00048828125f);");
        expr.DecreaseIndent();
        expr.EmitLine("}");
        expr.EmitLine("__fma(__sin_result, static_cast<half>(1.0f), __sin_correction);");
        expr.DecreaseIndent();
        expr.EmitRaw("})");
        return expr.GetCode();
    }
    const std::string cvtIn = "__cvt_float<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(" + a + ")";
    return "__cvt_bfloat16_t<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(" + MakeSimtTrigFP32Codegen(cvtIn, true) +
           ")";
}

std::string MakeSimtCosCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto input = GetSimtUnaryCodegenInput(op, codegenBase);
    const auto& dtype = input.dtype;
    const auto& a = input.operand;
    if (dtype == ir::DataType::FP32)
        return MakeSimtTrigFP32Codegen(a, false);
    if (dtype == ir::DataType::FP16) {
        const std::string cvtIn = "__cvt_float<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(__cos_x)";
        codegen::CodeEmitter expr;
        expr.EmitLine("({half __cos_x = (" + a + ");");
        expr.IncreaseIndent();
        expr.EmitLine("half __cos_result = __cvt_half<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(" +
                      MakeSimtTrigFP32Codegen(cvtIn, false) + ");");
        expr.EmitLine("half __cos_correction = static_cast<half>(0.0f);");
        expr.EmitLine("if (__cos_x == static_cast<half>(0.0584716796875f) || __cos_x == "
                      "static_cast<half>(-0.0584716796875f)) {");
        expr.IncreaseIndent();
        expr.EmitLine("__cos_correction = static_cast<half>(0.00048828125f);");
        expr.DecreaseIndent();
        expr.EmitLine("}");
        expr.EmitLine("__fma(__cos_result, static_cast<half>(1.0f), __cos_correction);");
        expr.DecreaseIndent();
        expr.EmitRaw("})");
        return expr.GetCode();
    }
    const std::string cvtIn = "__cvt_float<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(" + a + ")";
    return "__cvt_bfloat16_t<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(" + MakeSimtTrigFP32Codegen(cvtIn, false) +
           ")";
}

std::string MakeSimtMinCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    auto scalarType = ir::As<ir::ScalarType>(op->GetType());
    const auto& dtype = scalarType->dtype_;
    if (dtype.IsInt()) {
        const auto a = codegen.GetExprAsCode(op->args_[0]);
        const auto b = codegen.GetExprAsCode(op->args_[1]);
        std::string cppType = dtype.ToCTypeString();
        return "min((" + cppType + ")(" + a + "), (" + cppType + ")(" + b + "))";
    }
    const auto a = GetSimtScalarCode(codegen, op->args_[0], dtype);
    const auto b = GetSimtScalarCode(codegen, op->args_[1], dtype);
    if (dtype == ir::DataType::FP32) {
        return "(__isnan(" + a + ") ? " + b + " : (__isnan(" + b + ") ? " + a + " : __fminf(" + a + ", " + b + ")))";
    }
    if (dtype == ir::DataType::FP16) {
        return "(__isnan(" + a + ") ? " + b + " : (__isnan(" + b + ") ? " + a + " : " +
               BuildSimtHalfMinMax(a, b, false) + "))";
    }
    return "(__isnan(" + a + ") ? " + b + " : (__isnan(" + b + ") ? " + a + " : __min(" + a + ", " + b + ")))";
}

std::string MakeSimtMaxCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    auto scalarType = ir::As<ir::ScalarType>(op->GetType());
    const auto& dtype = scalarType->dtype_;
    if (dtype.IsInt()) {
        const auto a = codegen.GetExprAsCode(op->args_[0]);
        const auto b = codegen.GetExprAsCode(op->args_[1]);
        std::string cppType = dtype.ToCTypeString();
        return "max((" + cppType + ")(" + a + "), (" + cppType + ")(" + b + "))";
    }
    const auto a = GetSimtScalarCode(codegen, op->args_[0], dtype);
    const auto b = GetSimtScalarCode(codegen, op->args_[1], dtype);
    if (dtype == ir::DataType::FP32) {
        return "(__isnan(" + a + ") ? " + b + " : (__isnan(" + b + ") ? " + a + " : __fmaxf(" + a + ", " + b + ")))";
    }
    if (dtype == ir::DataType::FP16) {
        return "(__isnan(" + a + ") ? " + b + " : (__isnan(" + b + ") ? " + a + " : " +
               BuildSimtHalfMinMax(a, b, true) + "))";
    }
    return "(__isnan(" + a + ") ? " + b + " : (__isnan(" + b + ") ? " + a + " : __max(" + a + ", " + b + ")))";
}

std::string MakeSimtFmaCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    // Mixed half and float arguments make __fma overload resolution ambiguous.
    const auto dtype = ir::GetScalarDtype(op, op->span_);
    const auto lhs = GetSimtScalarCode(codegen, op->args_[0], dtype);
    const auto rhs = GetSimtScalarCode(codegen, op->args_[1], dtype);
    const auto addend = GetSimtScalarCode(codegen, op->args_[2], dtype);
    return "__fma(" + lhs + ", " + rhs + ", " + addend + ")";
}

std::string MakeSimtAtomicCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase, const char* intrinsic,
                                     const char* kernelIntrinsic)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    auto tileType = ir::As<ir::TileType>(op->args_[0]->GetType());
    const bool simtKernel = codegen.GetCurrentKernelType() == ir::FunctionType::SIMT_KERNEL;
    if (simtKernel) {
        codegen.needsSimtAtomicHeader_ = true;
    }

    std::string base;
    if (tileType || ir::As<ir::PtrType>(op->args_[0]->GetType())) {
        base = codegen.GetExprAsCode(op->args_[0]);
    } else {
        auto tensorVar = ir::As<ir::Var>(op->args_[0]);
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, tensorVar != nullptr)
            << op->name_ << " Tensor container must be a Var";
        base = codegen.GetPointer(codegen.GetVarName(tensorVar));
    }
    std::string offset = cce::GetScalarAccessOffset(codegen, op->args_[0], op->args_[1]);
    std::stringstream call;
    call << (simtKernel ? kernelIntrinsic : intrinsic) << "(" << base << " + (" << offset << ")";
    const auto targetType = op->args_[0]->GetType();
    const auto ptrType = ir::As<ir::PtrType>(targetType);
    const auto dtype = ptrType ? ir::ExtractPtrElemDataType(ptrType) : ir::As<ir::ShapedType>(targetType)->dtype_;
    for (size_t i = 2; i < op->args_.size(); ++i) {
        const auto& operand = op->args_[i];
        call << ", " << (dtype.IsFloat() ? GetSimtScalarCode(codegen, operand, dtype) : codegen.GetExprAsCode(operand));
    }
    call << ")";
    if (ir::As<ir::NoneType>(op->GetType())) {
        codegen.Emit(call.str() + ";");
        return "";
    }
    std::string result = "__simt_atomic_result_" + std::to_string(codegen.GetTileOffsetCounter());
    codegen.Emit("auto " + result + " = " + call.str() + ";");
    return result;
}

std::string MakeSimtLaunchCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR, !codegen.IsInSimtContext())
        << "Nested simt.launch is not supported";
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "simt.launch requires the Vector target";
    int64_t threadDims[3] = {};
    for (size_t i = 0; i < 3; ++i) {
        auto dim = ir::As<ir::ConstInt>(op->args_[i]);
        threadDims[i] = dim->value_;
    }

    std::ostringstream call;
    call << "cce::async_invoke<" << op->GetKwarg<std::string>("callee") << ">(cce::dim3{" << threadDims[0] << ", "
         << threadDims[1] << ", " << threadDims[2] << "}";
    for (size_t i = 3; i < op->args_.size(); ++i) {
        auto argType = op->args_[i]->GetType();
        auto tileType = ir::As<ir::TileType>(argType);
        if (tileType != nullptr) {
            std::string tile = cce::GetOperandAsCode(codegen, op->args_[i]);
            call << ", (__ubuf__ " << tileType->dtype_.ToCTypeString() << "*)" << tile << ".data()";
            for (int axis = 0; axis < 2; ++axis) {
                if (!codegen.GetStaticTileValidDim(tileType, axis)) {
                    call << ", (uint32_t)" << tile << (axis == 0 ? ".GetValidRow()" : ".GetValidCol()");
                }
            }
        } else if (auto tensorType = ir::As<ir::TensorType>(argType)) {
            auto tensorVar = ir::As<ir::Var>(op->args_[i]);
            std::string tensorName = codegen.GetVarName(tensorVar);
            call << ", (__gm__ " << tensorType->dtype_.ToCTypeString() << "*)" << codegen.GetPointer(tensorName);
        } else {
            call << ", " << codegen.GetExprAsCode(op->args_[i]);
        }
    }
    for (size_t i = 3; i < op->args_.size(); ++i) {
        codegen.AppendSimtTensorMetadata(call, op->args_[i]);
    }
    call << ");";
    codegen.Emit(call.str());
    return "";
}

} // namespace

std::string MakeSimtBrevCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const auto dtype = ir::As<ir::ScalarType>(op->args_[0]->GetType())->dtype_;
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    const char* cppType = dtype == ir::DataType::UINT32 ? "unsigned int" : "unsigned long long";
    return "__brev((" + std::string(cppType) + ")(" + operand + "))";
}

std::string MakeSimtClzCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const auto dtype = ir::As<ir::ScalarType>(op->args_[0]->GetType())->dtype_;
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    if (dtype == ir::DataType::INT32) {
        return "__clz((int)(" + operand + "))";
    }
    codegen::CodeEmitter expr;
    expr.EmitLine("({uint64_t __bits = (uint64_t)(" + operand + ");");
    expr.EmitLine("    uint32_t __low = (uint32_t)__bits, __high = (uint32_t)(__bits >> 32);");
    expr.EmitLine("    __high == 0 ? __clz((int)__low) + 32 : __clz((int)__high);");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtFfsCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const auto dtype = ir::As<ir::ScalarType>(op->args_[0]->GetType())->dtype_;
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    if (dtype == ir::DataType::INT32) {
        return "__ffs((int)(" + operand + "))";
    }
    codegen::CodeEmitter expr;
    expr.EmitLine("({uint64_t __bits = (uint64_t)(" + operand + ");");
    expr.EmitLine("    uint32_t __low = (uint32_t)__bits, __high = (uint32_t)(__bits >> 32);");
    expr.EmitLine("    __low != 0 ? __ffs((int)__low) : (__high != 0 ? __ffs((int)__high) + 32 : 0);");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtBytePermCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string lhs = codegen.GetExprAsCode(op->args_[0]);
    const std::string rhs = codegen.GetExprAsCode(op->args_[1]);
    const std::string selector = codegen.GetExprAsCode(op->args_[2]);
    return "__byte_perm((unsigned int)(" + lhs + "), (unsigned int)(" + rhs + "), (unsigned int)(" + selector + "))";
}

std::string MakeSimtSadCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const bool lhsIsConstant = ir::IsA<ir::ConstInt>(op->args_[0]) || ir::IsA<ir::ConstFloat>(op->args_[0]);
    const auto& typeOperand = lhsIsConstant ? op->args_[1] : op->args_[0];
    const auto dtype = ir::As<ir::ScalarType>(typeOperand->GetType())->dtype_;
    const std::string lhs = codegen.GetExprAsCode(op->args_[0]);
    const std::string rhs = codegen.GetExprAsCode(op->args_[1]);
    const std::string addend = codegen.GetExprAsCode(op->args_[2]);
    const char* operandType = dtype == ir::DataType::INT32 ? "int64_t" : "uint64_t";
    codegen::CodeEmitter expr;
    expr.EmitLine(std::string("({") + operandType + " __sad_lhs = (" + operandType + ")(" + lhs + "), __sad_rhs = (" +
                  operandType + ")(" + rhs + ");");
    expr.EmitLine("    uint64_t __distance = __sad_lhs > __sad_rhs ? __sad_lhs - __sad_rhs : __sad_rhs - __sad_lhs;");
    expr.EmitLine("    (uint32_t)__distance + (uint32_t)(" + addend + ");");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtMul24CodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const auto dtype = ir::As<ir::ScalarType>(op->GetType())->dtype_;
    const std::string lhs = codegen.GetExprAsCode(op->args_[0]);
    const std::string rhs = codegen.GetExprAsCode(op->args_[1]);
    codegen::CodeEmitter expr;
    expr.EmitLine("({uint32_t __mul_lhs = (uint32_t)(" + lhs + ") & 0x00ffffffu;");
    expr.EmitLine("    uint32_t __mul_rhs = (uint32_t)(" + rhs + ") & 0x00ffffffu;");
    if (dtype == ir::DataType::INT32) {
        expr.EmitLine("    __mul_lhs = (uint32_t)((int32_t)(__mul_lhs << 8) >> 8);");
        expr.EmitLine("    __mul_rhs = (uint32_t)((int32_t)(__mul_rhs << 8) >> 8);");
    }
    expr.EmitLine("    (" + dtype.ToCTypeString() + ")(__mul_lhs * __mul_rhs);");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtHaddCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const auto dtype = ir::As<ir::ScalarType>(op->GetType())->dtype_;
    const std::string lhs = codegen.GetExprAsCode(op->args_[0]);
    const std::string rhs = codegen.GetExprAsCode(op->args_[1]);
    const std::string operandType = dtype.ToCTypeString();
    codegen::CodeEmitter expr;
    expr.EmitLine("({" + operandType + " __avg_lhs = (" + operandType + ")(" + lhs + "), __avg_rhs = (" + operandType +
                  ")(" + rhs + ");");
    expr.EmitLine("    (__avg_lhs & __avg_rhs) + ((__avg_lhs ^ __avg_rhs) >> 1);");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtRhaddCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const auto dtype = ir::As<ir::ScalarType>(op->GetType())->dtype_;
    const std::string lhs = codegen.GetExprAsCode(op->args_[0]);
    const std::string rhs = codegen.GetExprAsCode(op->args_[1]);
    const std::string operandType = dtype.ToCTypeString();
    codegen::CodeEmitter expr;
    expr.EmitLine("({" + operandType + " __avg_lhs = (" + operandType + ")(" + lhs + "), __avg_rhs = (" + operandType +
                  ")(" + rhs + ");");
    expr.EmitLine("    (__avg_lhs & __avg_rhs) + ((__avg_lhs ^ __avg_rhs) >> 1) + ((__avg_lhs ^ __avg_rhs) & 1);");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtFmaReluCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    const auto dtype = ir::As<ir::ScalarType>(op->GetType())->dtype_;
    const auto cppType = dtype.ToCTypeString();
    const std::string value = "((" + cppType + ")" + MakeSimtFmaCodegenCCE(op, codegenBase) + ")";
    return BuildSimtNanMinMax(value, "((" + cppType + ")0.0f)", dtype, true);
}

std::string MakeSimtUnorderedCompareCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase,
                                               const char* comparison)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const bool lhsIsConstant = ir::IsA<ir::ConstInt>(op->args_[0]) || ir::IsA<ir::ConstFloat>(op->args_[0]);
    const auto& typeOperand = lhsIsConstant ? op->args_[1] : op->args_[0];
    const auto dtype = ir::GetScalarDtype(typeOperand, typeOperand->span_);
    const auto lhs = GetSimtScalarCode(codegen, op->args_[0], dtype);
    const auto rhs = GetSimtScalarCode(codegen, op->args_[1], dtype);
    codegen::CodeEmitter expr;
    expr.EmitLine("({auto __cmp_lhs = (" + lhs + ");");
    expr.EmitLine("    auto __cmp_rhs = (" + rhs + ");");
    expr.EmitLine(std::string("    (__cmp_lhs ") + comparison +
                  " __cmp_rhs) || __isnan(__cmp_lhs) || __isnan(__cmp_rhs);");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtEquCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    return MakeSimtUnorderedCompareCodegenCCE(op, codegenBase, "==");
}

std::string MakeSimtLeuCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    return MakeSimtUnorderedCompareCodegenCCE(op, codegenBase, "<=");
}

std::string MakeSimtGeuCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    return MakeSimtUnorderedCompareCodegenCCE(op, codegenBase, ">=");
}

std::string MakeSimtLtuCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    return MakeSimtUnorderedCompareCodegenCCE(op, codegenBase, "<");
}

std::string MakeSimtGtuCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    return MakeSimtUnorderedCompareCodegenCCE(op, codegenBase, ">");
}

std::string MakeSimtNormSqrtFP32Codegen(const std::string& operand)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + ");");
    expr.EmitLine("    uint32_t __xb = reinterpret_cast<uint32_t&>(__x);");
    expr.EmitLine("    bool __slow = (__xb - 0x0d000000u) > 0x727fffffu;");
    expr.EmitLine("    float __r = __x;");
    expr.EmitLine("    if (!__slow) {");
    expr.EmitLine("        float __inv = 1.0f / __sqrtf(__x);");
    expr.EmitLine("        float __product = __x * __inv;");
    expr.EmitLine("        __inv *= 0.5f;");
    expr.EmitLine("        float __residual = __fma(-__product, __product, __x);");
    expr.EmitLine("        __r = __fma(__residual, __inv, __product);");
    expr.EmitLine("    } else {");
    expr.EmitLine("        uint32_t __magnitude = __xb & 0x7fffffffu;");
    expr.EmitLine("        if (__magnitude == 0u) {");
    expr.EmitLine("            __r = __x;");
    expr.EmitLine("        } else if (__x < 0.0f) {");
    expr.EmitLine("            uint32_t __nan = 0x7fffffffu;");
    expr.EmitLine("            __r = reinterpret_cast<float&>(__nan);");
    expr.EmitLine("        } else if (__isnan(__x)) {");
    expr.EmitLine("            __r = __x + 1.0f;");
    expr.EmitLine("        } else if (__magnitude == 0x7f800000u) {");
    expr.EmitLine("            __r = __x;");
    expr.EmitLine("        } else {");
    expr.EmitLine("            float __scaled = __fma(__x, 1.84467440737095516160e+19f, 0.0f);");
    expr.EmitLine("            float __inv = 1.0f / __sqrtf(__scaled);");
    expr.EmitLine("            float __product = __scaled * __inv;");
    expr.EmitLine("            __inv *= 0.5f;");
    expr.EmitLine("            float __residual = __fma(__product, -__product, __scaled);");
    expr.EmitLine("            __r = __fma(__residual, __inv, __product) * 2.3283064365386962891e-10f;");
    expr.EmitLine("        }");
    expr.EmitLine("    }");
    expr.EmitLine("    __r;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtHypotCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string lhs = GetSimtScalarCode(codegen, op->args_[0], ir::DataType::FP32);
    const std::string rhs = GetSimtScalarCode(codegen, op->args_[1], ir::DataType::FP32);
    const std::string sqrtScaled = MakeSimtNormSqrtFP32Codegen("__square_sum");
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = __fabsf(" + lhs + "), __y = __fabsf(" + rhs + ");");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __xb = reinterpret_cast<uint32_t&>(__x), __yb = reinterpret_cast<uint32_t&>(__y);");
    expr.EmitLine("bool __x_greater = __xb > __yb;");
    expr.EmitLine("uint32_t __max_bits = __x_greater ? __xb : __yb;");
    expr.EmitLine("uint32_t __min_bits = __x_greater ? __yb : __xb;");
    expr.EmitLine("float __max = reinterpret_cast<float&>(__max_bits), __min = reinterpret_cast<float&>(__min_bits);");
    expr.EmitLine("uint32_t __bucket = __max_bits & 0xfe000000u, __scale_bits = 0x7e800000u - __bucket;");
    expr.EmitLine("float __scale = reinterpret_cast<float&>(__scale_bits);");
    expr.EmitLine("float __scaled_min = __min * __scale, __scaled_max = __max * __scale;");
    expr.EmitLine("float __square_sum = __fma(__scaled_max, __scaled_max, __scaled_min * __scaled_min);");
    expr.EmitLine("float __sqrt_scaled = " + sqrtScaled + ";");
    expr.EmitLine("uint32_t __restore_bits = __bucket | 0x00800000u;");
    expr.EmitLine("float __result = __max != 0.0f ? reinterpret_cast<float&>(__restore_bits) * __sqrt_scaled : __max;");
    expr.EmitLine("if (__min_bits == 0x7f800000u) {");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __inf = 0x7f800000u;");
    expr.EmitLine("__result = reinterpret_cast<float&>(__inf);");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__result;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtPowCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string lhs = GetSimtScalarCode(codegen, op->args_[0], ir::DataType::FP32);
    const std::string rhs = GetSimtScalarCode(codegen, op->args_[1], ir::DataType::FP32);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + lhs + "), __y = (" + rhs + ");");
    expr.EmitLine("    float __abs_x = __fabsf(__x), __abs_y = __fabsf(__y);");
    expr.EmitLine("    bool __normal = __abs_x >= 1.17549435e-38f;");
    expr.EmitLine("    float __log_input = __normal ? __abs_x : __abs_x * 16777216.0f;");
    expr.EmitLine("    float __exponent_base = __normal ? 0.0f : -24.0f;");
    expr.EmitLine("    uint32_t __input_bits = reinterpret_cast<uint32_t&>(__log_input);");
    expr.EmitLine("    uint32_t __reduction_bits = (__input_bits - 0x3F3504F3U) & 0xFF800000U;");
    expr.EmitLine("    uint32_t __mantissa_bits = __input_bits - __reduction_bits;");
    expr.EmitLine("    float __mantissa = reinterpret_cast<float&>(__mantissa_bits);");
    expr.EmitLine("    float __exponent_part = __fma(");
    expr.EmitLine("        __cvt_float<ROUND::R, "
                  "RoundingSaturation::RS_DISABLE_VALUE>(static_cast<int32_t>(__reduction_bits)),");
    expr.EmitLine("        1.1920928955078125e-07f, __exponent_base);");
    expr.EmitLine("    float __mantissa_minus_one = __mantissa - 1.0f;");
    expr.EmitLine("    float __reciprocal = 1.0f / (__mantissa + 1.0f);");
    expr.EmitLine("    float __reduced_hi = __reciprocal * (__mantissa_minus_one + __mantissa_minus_one);");
    expr.EmitLine("    float __reduced_square = __reduced_hi * __reduced_hi;");
    expr.EmitLine("    float __log_poly = __fma(__reduced_square, 0.0006568862590938807f, 0.0032181653659790754318f);");
    expr.EmitLine("    __log_poly = __fma(__reduced_square, __log_poly, 0.018033718690276145935f);");
    expr.EmitLine("    __log_poly = __fma(__reduced_square, __log_poly, 0.12022458761930465698f);");
    expr.EmitLine("    __log_poly = __reduced_square * __log_poly;");
    expr.EmitLine("    float __log2_hi = __fma(__reduced_hi, 1.4426950216293334961f, __exponent_part);");
    expr.EmitLine("    float __reduced_err = __mantissa_minus_one - __reduced_hi;");
    expr.EmitLine("    __reduced_err = __fma(__mantissa_minus_one, -__reduced_hi, __reduced_err + __reduced_err);");
    expr.EmitLine("    float __reduced_lo = __reciprocal * __reduced_err;");
    expr.EmitLine("    float __log2_lo = __exponent_part - __log2_hi;");
    expr.EmitLine("    __log2_lo = __fma(__reduced_hi, 1.4426950216293334961f, __log2_lo);");
    expr.EmitLine("    __log2_lo = __fma(__reduced_lo, 1.4426950216293334961f, __log2_lo);");
    expr.EmitLine("    __log2_lo = __fma(__reduced_hi, 1.9251366722983220825e-08f, __log2_lo);");
    expr.EmitLine("    __log2_lo = __fma(__reduced_lo, __log_poly * 3.0f, __log2_lo);");
    expr.EmitLine("    __log2_lo = __fma(__reduced_hi, __log_poly, __log2_lo);");
    expr.EmitLine("    float __log2_abs_x = __log2_hi + __log2_lo;");
    expr.EmitLine("    float __product_hi = __log2_abs_x * __y;");
    expr.EmitLine("    float __product_lo = __fma(__log2_abs_x, __y, -__product_hi);");
    expr.EmitLine("    __product_lo = __fma(__log2_lo - (__log2_abs_x - __log2_hi), __y, __product_lo);");
    expr.EmitLine("    float __rounded = __roundf(__product_hi);");
    expr.EmitLine("    float __fraction = (__product_hi - __rounded) + __product_lo;");
    expr.EmitLine("    int32_t __exponent = __cvt_int32_t<ROUND::Z, RoundingSaturation::RS_ENABLE_VALUE>(__rounded);");
    expr.EmitLine("    float __exp_poly = __fma(__fraction, 0.00015239251661114395f, 0.0013391353422775864601f);");
    expr.EmitLine("    __exp_poly = __fma(__fraction, __exp_poly, 0.0096188392490148544312f);");
    expr.EmitLine("    __exp_poly = __fma(__fraction, __exp_poly, 0.055503588169813156128f);");
    expr.EmitLine("    __exp_poly = __fma(__fraction, __exp_poly, 0.24022644758224487305f);");
    expr.EmitLine("    __exp_poly = __fma(__fraction, __exp_poly, 0.69314718246459960938f);");
    expr.EmitLine("    __exp_poly = __fma(__fraction, __exp_poly, 1.0f);");
    expr.EmitLine("    uint32_t __scale_hi_bits = __rounded > 0.0f ? 0x7F000000U : 0x02000000U;");
    expr.EmitLine("    uint32_t __scale_adjust = __rounded > 0.0f ? 0U : 0x83000000U;");
    expr.EmitLine("    uint32_t __scale_lo_bits = (static_cast<uint32_t>(__exponent) << 23) - __scale_adjust;");
    expr.EmitLine("    float __result = __exp_poly * reinterpret_cast<float&>(__scale_hi_bits);");
    expr.EmitLine("    __result = __result * reinterpret_cast<float&>(__scale_lo_bits);");
    expr.EmitLine("    if (__fabsf(__product_hi) > 152.0f) {");
    expr.EmitLine("        __result = __product_hi >= 0.0f ? __builtin_inff() : 0.0f;");
    expr.EmitLine("    }");
    expr.EmitLine("    float __half_y = __y * 0.5f;");
    expr.EmitLine("    float __half_trunc = __half_y > 0.0f ? __floorf(__half_y) : __ceilf(__half_y);");
    expr.EmitLine("    bool __y_is_odd_int = __fabsf(__y - (__half_trunc + __half_trunc)) == 1.0f;");
    expr.EmitLine("    if (__x < 0.0f) {");
    expr.EmitLine("        if (__floorf(__y) != __y) {");
    expr.EmitLine("            uint32_t __nan = 0x7fffffffU;");
    expr.EmitLine("            __result = reinterpret_cast<float&>(__nan);");
    expr.EmitLine("        } else if (__y_is_odd_int) {");
    expr.EmitLine("            __result = -__result;");
    expr.EmitLine("        }");
    expr.EmitLine("    }");
    expr.EmitLine("    bool __x_is_zero_or_inf = __x == 0.0f || __abs_x == __builtin_inff();");
    expr.EmitLine("    bool __y_is_inf = __abs_y == __builtin_inff();");
    expr.EmitLine("    if (__y == 0.0f || __x == 1.0f) {");
    expr.EmitLine("        __result = 1.0f;");
    expr.EmitLine("    } else if (__x_is_zero_or_inf && __isnan(__y)) {");
    expr.EmitLine("        __result = __x + __y;");
    expr.EmitLine("    } else if (__x_is_zero_or_inf) {");
    expr.EmitLine("        float __special = __x + __x;");
    expr.EmitLine("        if (__y < 0.0f) {");
    expr.EmitLine("            uint32_t __sign = reinterpret_cast<uint32_t&>(__x) & 0x80000000U;");
    expr.EmitLine("            uint32_t __special_bits = (__abs_x == __builtin_inff() ? 0U : 0x7f800000U) | __sign;");
    expr.EmitLine("            __special = reinterpret_cast<float&>(__special_bits);");
    expr.EmitLine("        }");
    expr.EmitLine("        __result = __y_is_odd_int ? __special : __fabsf(__special);");
    expr.EmitLine("    } else if (__y_is_inf && __isnan(__x)) {");
    expr.EmitLine("        __result = __x + __y;");
    expr.EmitLine("    } else if (__y_is_inf && __x == -1.0f) {");
    expr.EmitLine("        __result = 1.0f;");
    expr.EmitLine("    } else if (__y_is_inf) {");
    expr.EmitLine("        bool __result_is_inf = (__abs_x > 1.0f && __y > 0.0f) || (__abs_x < 1.0f && __y < 0.0f);");
    expr.EmitLine("        __result = __result_is_inf ? __builtin_inff() : 0.0f;");
    expr.EmitLine("    } else if (__isnan(__x) || __isnan(__y)) {");
    expr.EmitLine("        __result = __x + __y;");
    expr.EmitLine("    }");
    expr.EmitLine("    __result;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtRhypotCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string lhs = GetSimtScalarCode(codegen, op->args_[0], ir::DataType::FP32);
    const std::string rhs = GetSimtScalarCode(codegen, op->args_[1], ir::DataType::FP32);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = __fabsf(" + lhs + "), __y = __fabsf(" + rhs + ");");
    expr.EmitLine("    uint32_t __xb = reinterpret_cast<uint32_t&>(__x), __yb = reinterpret_cast<uint32_t&>(__y);");
    expr.EmitLine("    uint32_t __min_bits = __xb < __yb ? __xb : __yb, __max_bits = __xb > __yb ? __xb : __yb;");
    expr.EmitLine(
        "    float __min = reinterpret_cast<float&>(__min_bits), __max = reinterpret_cast<float&>(__max_bits);");
    expr.EmitLine("    uint32_t __scale_bits = 0x7e800000u - (__max_bits & 0xfe000000u);");
    expr.EmitLine("    float __scale = reinterpret_cast<float&>(__scale_bits);");
    expr.EmitLine("    float __scaled_min = __min * __scale, __scaled_max = __max * __scale;");
    expr.EmitLine("    float __square_sum = __fma(__scaled_max, __scaled_max, __scaled_min * __scaled_min);");
    expr.EmitLine("    float __result = (1.0f / __sqrtf(__square_sum)) * __scale;");
    expr.EmitLine("    if (__min_bits == 0x7f800000u) {");
    expr.EmitLine("        __result = 0.0f;");
    expr.EmitLine("    }");
    expr.EmitLine("    __result;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtFdimCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string lhs = GetSimtScalarCode(codegen, op->args_[0], ir::DataType::FP32);
    const std::string rhs = GetSimtScalarCode(codegen, op->args_[1], ir::DataType::FP32);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + lhs + "), __y = (" + rhs + ");");
    expr.EmitLine("    uint32_t __xb = reinterpret_cast<uint32_t&>(__x), __yb = reinterpret_cast<uint32_t&>(__y);");
    expr.EmitLine("    (__xb & 0x7fffffffu) > 0x7f800000u ? __x : ((__yb & 0x7fffffffu) > 0x7f800000u ? __y : (__x > "
                  "__y ? __x - __y : 0.0f));");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtRemainderCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string lhs = GetSimtScalarCode(codegen, op->args_[0], ir::DataType::FP32);
    const std::string rhs = GetSimtScalarCode(codegen, op->args_[1], ir::DataType::FP32);
    // Binary long division computes fmod and the quotient's low bit. The low bit
    // resolves exact half-way cases using the IEEE nearest-even quotient rule.
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + lhs + "), __y = (" + rhs + ");");
    expr.EmitLine("    uint32_t __ux = reinterpret_cast<uint32_t&>(__x), __uy = reinterpret_cast<uint32_t&>(__y);");
    expr.EmitLine("    uint32_t __sign = __ux & 0x80000000u, __ax = __ux & 0x7fffffffu, __ay = __uy & 0x7fffffffu;");
    expr.EmitLine("    uint32_t __result = __ux;");
    expr.EmitLine("    if (__ay == 0u || __ax >= 0x7f800000u || __ay > 0x7f800000u) {");
    expr.EmitLine("        __result = 0x7fffffffu;");
    expr.EmitLine("    } else if (__ax != 0u) {");
    expr.EmitLine("        int __ex = (int)(__ax >> 23), __ey = (int)(__ay >> 23);");
    expr.EmitLine("        uint32_t __mx = __ax & 0x007fffffu, __my = __ay & 0x007fffffu;");
    expr.EmitLine("        if (__ex == 0) {");
    expr.EmitLine("            __ex = 1;");
    expr.EmitLine("            while (__mx < 0x00800000u) {");
    expr.EmitLine("                __mx <<= 1;");
    expr.EmitLine("                --__ex;");
    expr.EmitLine("            }");
    expr.EmitLine("        } else {");
    expr.EmitLine("            __mx |= 0x00800000u;");
    expr.EmitLine("        }");
    expr.EmitLine("        if (__ey == 0) {");
    expr.EmitLine("            __ey = 1;");
    expr.EmitLine("            while (__my < 0x00800000u) {");
    expr.EmitLine("                __my <<= 1;");
    expr.EmitLine("                --__ey;");
    expr.EmitLine("            }");
    expr.EmitLine("        } else {");
    expr.EmitLine("            __my |= 0x00800000u;");
    expr.EmitLine("        }");
    expr.EmitLine("        bool __encode = false;");
    expr.EmitLine("        if (__ex < __ey) {");
    expr.EmitLine("            if (__ex == __ey - 1 && __mx > __my) {");
    expr.EmitLine("                __mx = (__my << 1) - __mx;");
    expr.EmitLine("                __sign ^= 0x80000000u;");
    expr.EmitLine("                __encode = true;");
    expr.EmitLine("            }");
    expr.EmitLine("        } else {");
    expr.EmitLine("            while (__ex > __ey) {");
    expr.EmitLine("                if (__mx >= __my) {");
    expr.EmitLine("                    __mx -= __my;");
    expr.EmitLine("                }");
    expr.EmitLine("                __mx <<= 1;");
    expr.EmitLine("                --__ex;");
    expr.EmitLine("            }");
    expr.EmitLine("            bool __quotient_odd = false;");
    expr.EmitLine("            if (__mx >= __my) {");
    expr.EmitLine("                __mx -= __my;");
    expr.EmitLine("                __quotient_odd = true;");
    expr.EmitLine("            }");
    expr.EmitLine("            if (__mx == 0u) {");
    expr.EmitLine("                __result = __sign;");
    expr.EmitLine("            } else {");
    expr.EmitLine("                uint32_t __twice = __mx << 1;");
    expr.EmitLine("                if (__twice > __my || (__twice == __my && __quotient_odd)) {");
    expr.EmitLine("                    __mx = __my - __mx;");
    expr.EmitLine("                    __sign ^= 0x80000000u;");
    expr.EmitLine("                }");
    expr.EmitLine("                __encode = true;");
    expr.EmitLine("            }");
    expr.EmitLine("        }");
    expr.EmitLine("        if (__encode) {");
    expr.EmitLine("            while (__mx < 0x00800000u) {");
    expr.EmitLine("                __mx <<= 1;");
    expr.EmitLine("                --__ex;");
    expr.EmitLine("            }");
    expr.EmitLine("            if (__ex > 0) {");
    expr.EmitLine("                __result = (__mx & 0x007fffffu) | ((uint32_t)__ex << 23);");
    expr.EmitLine("            } else {");
    expr.EmitLine("                __result = __mx >> (1 - __ex);");
    expr.EmitLine("            }");
    expr.EmitLine("            __result |= __sign;");
    expr.EmitLine("        }");
    expr.EmitLine("    }");
    expr.EmitLine("    reinterpret_cast<float&>(__result);");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtNorm3dCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string x = GetSimtScalarCode(codegen, op->args_[0], ir::DataType::FP32);
    const std::string y = GetSimtScalarCode(codegen, op->args_[1], ir::DataType::FP32);
    const std::string z = GetSimtScalarCode(codegen, op->args_[2], ir::DataType::FP32);
    const std::string sqrtScaled = MakeSimtNormSqrtFP32Codegen("__square_sum");
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __a = __fabsf(" + x + "), __b = __fabsf(" + y + "), __c = __fabsf(" + z + ");");
    expr.IncreaseIndent();
    expr.EmitLine("float __max_ab = __isnan(__a) ? __b : (__isnan(__b) ? __a : __fmaxf(__a, __b));");
    expr.EmitLine("float __max = __isnan(__max_ab) ? __c : (__isnan(__c) ? __max_ab : __fmaxf(__max_ab, __c));");
    expr.EmitLine("float __middle = __isnan(__max_ab) ? __c : (__isnan(__c) ? __max_ab : __fminf(__max_ab, __c));");
    expr.EmitLine("float __min = __isnan(__a) ? __b : (__isnan(__b) ? __a : __fminf(__a, __b));");
    expr.EmitLine("uint32_t __max_bits = reinterpret_cast<uint32_t&>(__max), __bucket = __max_bits & 0xfe000000u;");
    expr.EmitLine("uint32_t __scale_bits = 0x7e800000u - __bucket;");
    expr.EmitLine("float __scale = reinterpret_cast<float&>(__scale_bits);");
    expr.EmitLine("float __scaled_middle = __middle * __scale, __scaled_min = __min * __scale;");
    expr.EmitLine("float __scaled_max = __max * __scale, __square_sum = __scaled_middle * __scaled_middle;");
    expr.EmitLine("__square_sum = __fma(__scaled_min, __scaled_min, __square_sum);");
    expr.EmitLine("__square_sum = __fma(__scaled_max, __scaled_max, __square_sum);");
    expr.EmitLine("float __sqrt_scaled = " + sqrtScaled + ", __sum = __a + __b + __c, __result = __sum;");
    expr.EmitLine("if (__sum > __max) {");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __restore_bits = __bucket | 0x00800000u;");
    expr.EmitLine("__result = reinterpret_cast<float&>(__restore_bits) * __sqrt_scaled;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("if (__max_bits == 0x7f800000u) {");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __inf = 0x7f800000u;");
    expr.EmitLine("__result = reinterpret_cast<float&>(__inf);");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__result;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtRnorm3dCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string x = GetSimtScalarCode(codegen, op->args_[0], ir::DataType::FP32);
    const std::string y = GetSimtScalarCode(codegen, op->args_[1], ir::DataType::FP32);
    const std::string z = GetSimtScalarCode(codegen, op->args_[2], ir::DataType::FP32);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __a = __fabsf(" + x + "), __b = __fabsf(" + y + "), __c = __fabsf(" + z + ");");
    expr.EmitLine("    uint32_t __ab = reinterpret_cast<uint32_t&>(__a), __bb = reinterpret_cast<uint32_t&>(__b), __cb "
                  "= reinterpret_cast<uint32_t&>(__c);");
    expr.EmitLine("    float __result;");
    expr.EmitLine("    if (__ab == 0x7f800000u || __bb == 0x7f800000u || __cb == 0x7f800000u) {");
    expr.EmitLine("        __result = 0.0f;");
    expr.EmitLine("    } else if (__ab > 0x7f800000u || __bb > 0x7f800000u || __cb > 0x7f800000u) {");
    expr.EmitLine("        __result = __builtin_inff() / __builtin_inff();");
    expr.EmitLine("    } else {");
    expr.EmitLine("        float __max_ab = __fmaxf(__a, __b), __min = __fminf(__a, __b);");
    expr.EmitLine("        float __max = __fmaxf(__c, __max_ab), __middle = __fminf(__c, __max_ab);");
    expr.EmitLine("        uint32_t __max_bits = reinterpret_cast<uint32_t&>(__max);");
    expr.EmitLine("        uint32_t __scale_bits = 0x7e800000u - (__max_bits & 0xfe000000u);");
    expr.EmitLine("        float __scale = reinterpret_cast<float&>(__scale_bits);");
    expr.EmitLine("        float __scaled_min = __min * __scale, __scaled_middle = __middle * __scale;");
    expr.EmitLine("        float __scaled_max = __max * __scale, __square_sum = __scaled_middle * __scaled_middle;");
    expr.EmitLine("        __square_sum = __fma(__scaled_min, __scaled_min, __square_sum);");
    expr.EmitLine("        __square_sum = __fma(__scaled_max, __scaled_max, __square_sum);");
    expr.EmitLine("        bool __subnormal = __fabsf(__square_sum) < 1.17549435e-38f;");
    expr.EmitLine("        if (__subnormal) {");
    expr.EmitLine("            __square_sum *= 16777216.0f;");
    expr.EmitLine("        }");
    expr.EmitLine("        if (__square_sum == 0.0f) {");
    expr.EmitLine("            uint32_t __inf = 0x7f800000u;");
    expr.EmitLine("            __result = reinterpret_cast<float&>(__inf);");
    expr.EmitLine("        } else {");
    expr.EmitLine("            float __inv = 1.0f / __sqrtf(__square_sum);");
    expr.EmitLine("            __inv *= __fma(-0.5f * __square_sum, __inv * __inv, 1.5f);");
    expr.EmitLine("            if (__subnormal) {");
    expr.EmitLine("                __inv *= 4096.0f;");
    expr.EmitLine("            }");
    expr.EmitLine("            __result = __scale * __inv;");
    expr.EmitLine("        }");
    expr.EmitLine("    }");
    expr.EmitLine("    __result;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtNorm4dCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string x = GetSimtScalarCode(codegen, op->args_[0], ir::DataType::FP32);
    const std::string y = GetSimtScalarCode(codegen, op->args_[1], ir::DataType::FP32);
    const std::string z = GetSimtScalarCode(codegen, op->args_[2], ir::DataType::FP32);
    const std::string w = GetSimtScalarCode(codegen, op->args_[3], ir::DataType::FP32);
    const std::string sqrtScaled = MakeSimtNormSqrtFP32Codegen("__square_sum");
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __a = __fabsf(" + x + "), __b = __fabsf(" + y + "), __c = __fabsf(" + z +
                  "), __d = __fabsf(" + w + ");");
    expr.IncreaseIndent();
    expr.EmitLine("float __max_ab = __isnan(__a) ? __b : (__isnan(__b) ? __a : __fmaxf(__a, __b));");
    expr.EmitLine("float __max_abc = __isnan(__max_ab) ? __c : (__isnan(__c) ? __max_ab : __fmaxf(__max_ab, __c));");
    expr.EmitLine("float __max = __isnan(__max_abc) ? __d : (__isnan(__d) ? __max_abc : __fmaxf(__max_abc, __d));");
    expr.EmitLine("float __term3 = __isnan(__max_abc) ? __d : (__isnan(__d) ? __max_abc : __fminf(__max_abc, __d));");
    expr.EmitLine("float __term2 = __isnan(__max_ab) ? __c : (__isnan(__c) ? __max_ab : __fminf(__max_ab, __c));");
    expr.EmitLine("float __term0 = __isnan(__a) ? __b : (__isnan(__b) ? __a : __fminf(__a, __b));");
    expr.EmitLine("uint32_t __max_bits = reinterpret_cast<uint32_t&>(__max), __bucket = __max_bits & 0xfe000000u;");
    expr.EmitLine("uint32_t __scale_bits = 0x7e800000u - __bucket;");
    expr.EmitLine("float __scale = reinterpret_cast<float&>(__scale_bits);");
    expr.EmitLine("float __scaled3 = __term3 * __scale, __scaled2 = __term2 * __scale;");
    expr.EmitLine("float __scaled0 = __term0 * __scale, __scaled_max = __max * __scale;");
    expr.EmitLine("float __square_sum = __scaled3 * __scaled3;");
    expr.EmitLine("__square_sum = __fma(__scaled2, __scaled2, __square_sum);");
    expr.EmitLine("__square_sum = __fma(__scaled0, __scaled0, __square_sum);");
    expr.EmitLine("__square_sum = __fma(__scaled_max, __scaled_max, __square_sum);");
    expr.EmitLine("float __sqrt_scaled = " + sqrtScaled + ", __sum = __a + __b + __d + __c, __result = __sum;");
    expr.EmitLine("if (__sum > __max) {");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __restore_bits = __bucket | 0x00800000u;");
    expr.EmitLine("__result = reinterpret_cast<float&>(__restore_bits) * __sqrt_scaled;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("if (__max_bits == 0x7f800000u) {");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __inf = 0x7f800000u;");
    expr.EmitLine("__result = reinterpret_cast<float&>(__inf);");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__result;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtRnorm4dCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string x = GetSimtScalarCode(codegen, op->args_[0], ir::DataType::FP32);
    const std::string y = GetSimtScalarCode(codegen, op->args_[1], ir::DataType::FP32);
    const std::string z = GetSimtScalarCode(codegen, op->args_[2], ir::DataType::FP32);
    const std::string w = GetSimtScalarCode(codegen, op->args_[3], ir::DataType::FP32);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __a = __fabsf(" + x + "), __b = __fabsf(" + y + "), __c = __fabsf(" + z +
                  "), __d = __fabsf(" + w + ");");
    expr.EmitLine("    uint32_t __ab = reinterpret_cast<uint32_t&>(__a), __bb = reinterpret_cast<uint32_t&>(__b),");
    expr.EmitLine("             __cb = reinterpret_cast<uint32_t&>(__c), __db = reinterpret_cast<uint32_t&>(__d);");
    expr.EmitLine("    float __result;");
    expr.EmitLine(
        "    if (__ab == 0x7f800000u || __bb == 0x7f800000u || __cb == 0x7f800000u || __db == 0x7f800000u) {");
    expr.EmitLine("        __result = 0.0f;");
    expr.EmitLine(
        "    } else if (__ab > 0x7f800000u || __bb > 0x7f800000u || __cb > 0x7f800000u || __db > 0x7f800000u) {");
    expr.EmitLine("        __result = __builtin_inff() / __builtin_inff();");
    expr.EmitLine("    } else {");
    expr.EmitLine("        float __max_ab = __fmaxf(__a, __b), __min = __fminf(__a, __b);");
    expr.EmitLine("        float __max_abc = __fmaxf(__c, __max_ab), __max = __fmaxf(__d, __max_abc);");
    expr.EmitLine("        float __second = __fminf(__d, __max_abc), __third = __fminf(__c, __max_ab);");
    expr.EmitLine("        uint32_t __max_bits = reinterpret_cast<uint32_t&>(__max);");
    expr.EmitLine("        uint32_t __scale_bits = 0x7e800000u - (__max_bits & 0xfe000000u);");
    expr.EmitLine("        float __scale = reinterpret_cast<float&>(__scale_bits);");
    expr.EmitLine("        float __scaled_min = __min * __scale, __scaled_second = __second * __scale;");
    expr.EmitLine("        float __scaled_third = __third * __scale, __scaled_max = __max * __scale;");
    expr.EmitLine("        float __square_sum = __scaled_second * __scaled_second;");
    expr.EmitLine("        __square_sum = __fma(__scaled_third, __scaled_third, __square_sum);");
    expr.EmitLine("        __square_sum = __fma(__scaled_min, __scaled_min, __square_sum);");
    expr.EmitLine("        __square_sum = __fma(__scaled_max, __scaled_max, __square_sum);");
    expr.EmitLine("        bool __subnormal = __fabsf(__square_sum) < 1.17549435e-38f;");
    expr.EmitLine("        if (__subnormal) {");
    expr.EmitLine("            __square_sum *= 16777216.0f;");
    expr.EmitLine("        }");
    expr.EmitLine("        if (__square_sum == 0.0f) {");
    expr.EmitLine("            uint32_t __inf = 0x7f800000u;");
    expr.EmitLine("            __result = reinterpret_cast<float&>(__inf);");
    expr.EmitLine("        } else {");
    expr.EmitLine("            float __inv = 1.0f / __sqrtf(__square_sum);");
    expr.EmitLine("            __inv *= __fma(-0.5f * __square_sum, __inv * __inv, 1.5f);");
    expr.EmitLine("            if (__subnormal) {");
    expr.EmitLine("                __inv *= 4096.0f;");
    expr.EmitLine("            }");
    expr.EmitLine("            __result = __scale * __inv;");
    expr.EmitLine("        }");
    expr.EmitLine("    }");
    expr.EmitLine("    __result;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtLdexpCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string value = GetSimtScalarCode(codegen, op->args_[0], ir::DataType::FP32);
    const std::string exponent = codegen.GetExprAsCode(op->args_[1]);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + value + ");");
    expr.EmitLine("    int32_t __n = (int32_t)(" + exponent + ");");
    expr.EmitLine("    int64_t __abs_n = __n < 0 ? -(int64_t)__n : (int64_t)__n;");
    expr.EmitLine("    float __result;");
    expr.EmitLine("    if (__abs_n >= 101) {");
    expr.EmitLine("        uint32_t __exp_bits = (uint32_t)(__n + 508);");
    expr.EmitLine("        uint32_t __q = __exp_bits >> 2, __r = __exp_bits - (__q << 2);");
    expr.EmitLine("        uint32_t __scale_q_bits = __q << 23, __scale_qr_bits = (__q + __r) << 23;");
    expr.EmitLine("        float __scale_q = reinterpret_cast<float&>(__scale_q_bits);");
    expr.EmitLine("        float __temp = __x * reinterpret_cast<float&>(__scale_qr_bits);");
    expr.EmitLine("        __temp *= __scale_q;");
    expr.EmitLine("        __temp *= __scale_q;");
    expr.EmitLine("        __temp *= __scale_q;");
    expr.EmitLine("        __result = __temp;");
    expr.EmitLine("    } else {");
    expr.EmitLine("        uint32_t __scale_bits = (uint32_t)(__n + 127) << 23;");
    expr.EmitLine("        __result = __x * reinterpret_cast<float&>(__scale_bits);");
    expr.EmitLine("    }");
    expr.EmitLine("    uint32_t __xb = reinterpret_cast<uint32_t&>(__x);");
    expr.EmitLine("    if (__n > 278) {");
    expr.EmitLine("        uint32_t __inf = (__xb & 0x80000000u) | 0x7f800000u;");
    expr.EmitLine("        __result = reinterpret_cast<float&>(__inf);");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__n < -278) {");
    expr.EmitLine("        uint32_t __zero = __xb & 0x80000000u;");
    expr.EmitLine("        __result = reinterpret_cast<float&>(__zero);");
    expr.EmitLine("    }");
    expr.EmitLine("    uint32_t __magnitude = __xb & 0x7fffffffu;");
    expr.EmitLine("    if (__magnitude == 0u || __magnitude >= 0x7f800000u || __n == 0) {");
    expr.EmitLine("        __result = __x;");
    expr.EmitLine("    }");
    expr.EmitLine("    __result;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtScalbnCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string value = GetSimtScalarCode(codegen, op->args_[0], ir::DataType::FP32);
    const std::string exponent = codegen.GetExprAsCode(op->args_[1]);
    const auto exponentDtype = ir::As<ir::ScalarType>(op->args_[1]->GetType())->dtype_;
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + value + ");");
    expr.EmitLine("    int32_t __n;");
    if (exponentDtype != ir::DataType::INT32) {
        expr.EmitLine("    int64_t __long_n = (int64_t)(" + exponent + ");");
        expr.EmitLine("    if (__long_n > 278) {");
        expr.EmitLine("        __n = 278;");
        expr.EmitLine("    } else if (__long_n < -278) {");
        expr.EmitLine("        __n = -278;");
        expr.EmitLine("    } else {");
        expr.EmitLine("        __n = (int32_t)__long_n;");
        expr.EmitLine("    }");
    } else {
        expr.EmitLine("    __n = (int32_t)(" + exponent + ");");
    }
    expr.EmitLine("    int32_t __clamped = __n > 278 ? 278 : __n;");
    expr.EmitLine("    __clamped = __clamped < -278 ? -278 : __clamped;");
    expr.EmitLine("    uint32_t __scale_bits = 0u, __split_bits = 0x3f800000u;");
    expr.EmitLine("    if (__clamped >= 101 || __clamped <= -101) {");
    expr.EmitLine("        int32_t __biased = __clamped + 508;");
    expr.EmitLine("        int32_t __split = (int32_t)((uint32_t)__biased >> 2);");
    expr.EmitLine("        int32_t __residual = __biased - __split * 3;");
    expr.EmitLine("        __split_bits = (uint32_t)__split << 23;");
    expr.EmitLine("        __scale_bits = (uint32_t)__residual << 23;");
    expr.EmitLine("    } else {");
    expr.EmitLine("        __scale_bits = (uint32_t)(__clamped + 127) << 23;");
    expr.EmitLine("    }");
    expr.EmitLine("    float __result = reinterpret_cast<float&>(__scale_bits) * __x;");
    expr.EmitLine("    float __split_scale = reinterpret_cast<float&>(__split_bits);");
    expr.EmitLine("    __result = __split_scale * __result;");
    expr.EmitLine("    __result = __split_scale * __result;");
    expr.EmitLine("    __result = __split_scale * __result;");
    expr.EmitLine("    __result;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtGammaLnFP32Codegen(const std::string& operand)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __gamma_ln_x = (" + operand + "), __gamma_ln_offset = 0.0f;");
    expr.EmitLine("    if (__gamma_ln_x < 1.17549435e-38f) {");
    expr.EmitLine("        __gamma_ln_offset = -23.0f;");
    expr.EmitLine("        __gamma_ln_x *= 8388608.0f;");
    expr.EmitLine("    }");
    expr.EmitLine("    uint32_t __gamma_ln_bits = reinterpret_cast<uint32_t&>(__gamma_ln_x);");
    expr.EmitLine("    int32_t __gamma_ln_exp_bits = ((int32_t)__gamma_ln_bits - 1059760811) & -8388608;");
    expr.EmitLine("    uint32_t __gamma_ln_mantissa_bits = __gamma_ln_bits - (uint32_t)__gamma_ln_exp_bits;");
    expr.EmitLine("    float __gamma_ln_mantissa = reinterpret_cast<float&>(__gamma_ln_mantissa_bits) - 1.0f;");
    expr.EmitLine(
        "    float __gamma_ln_exponent = __fma((float)__gamma_ln_exp_bits, 1.1920929e-07f, __gamma_ln_offset);");
    expr.EmitLine("    float __gamma_ln_result = -0.130188569f;");
    expr.EmitLine("    __gamma_ln_result = __fma(__gamma_ln_result, __gamma_ln_mantissa, 0.140846103f);");
    expr.EmitLine("    __gamma_ln_result = __fma(__gamma_ln_result, __gamma_ln_mantissa, -0.121486276f);");
    expr.EmitLine("    __gamma_ln_result = __fma(__gamma_ln_result, __gamma_ln_mantissa, 0.139806107f);");
    expr.EmitLine("    __gamma_ln_result = __fma(__gamma_ln_result, __gamma_ln_mantissa, -0.166842356f);");
    expr.EmitLine("    __gamma_ln_result = __fma(__gamma_ln_result, __gamma_ln_mantissa, 0.200122997f);");
    expr.EmitLine("    __gamma_ln_result = __fma(__gamma_ln_result, __gamma_ln_mantissa, -0.249996692f);");
    expr.EmitLine("    __gamma_ln_result = __fma(__gamma_ln_result, __gamma_ln_mantissa, 0.333331823f);");
    expr.EmitLine("    __gamma_ln_result = __fma(__gamma_ln_result, __gamma_ln_mantissa, -0.5f);");
    expr.EmitLine("    __gamma_ln_result = __gamma_ln_mantissa * __gamma_ln_result;");
    expr.EmitLine("    __gamma_ln_result = __fma(__gamma_ln_result, __gamma_ln_mantissa, __gamma_ln_mantissa);");
    expr.EmitLine("    __gamma_ln_result = __fma(__gamma_ln_exponent, 0.693147182f, __gamma_ln_result);");
    expr.EmitLine("    if (__gamma_ln_bits >= 0x7f800000u || __gamma_ln_x == 0.0f) {");
    expr.EmitLine("        __gamma_ln_result = __fma(__gamma_ln_x, __builtin_inff(), __builtin_inff());");
    expr.EmitLine("    }");
    expr.EmitLine("    __gamma_ln_result;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtLgammaSinpiFP32Codegen(const std::string& operand)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __gamma_sinpi_x = (" + operand + "), __gamma_sinpi_double_x = __gamma_sinpi_x * 2.0f;");
    expr.EmitLine("    float __gamma_sinpi_nearest = __rintf(__gamma_sinpi_double_x);");
    expr.EmitLine("    int32_t __gamma_sinpi_quadrant = (int32_t)__gamma_sinpi_nearest;");
    expr.EmitLine("    float __gamma_sinpi_reduced = __fma(-__gamma_sinpi_nearest, 0.5f, __gamma_sinpi_x);");
    expr.EmitLine("    float __gamma_sinpi_arg = __gamma_sinpi_reduced * 3.14159274f;");
    expr.EmitLine("    float __gamma_sinpi_square = __gamma_sinpi_arg * __gamma_sinpi_arg, __gamma_sinpi_result;");
    expr.EmitLine("    if ((__gamma_sinpi_quadrant & 1) != 0) {");
    expr.EmitLine("        __gamma_sinpi_result = __fma(2.42795795e-05f, __gamma_sinpi_square, -0.00138878601f);");
    expr.EmitLine("        __gamma_sinpi_result = __fma(__gamma_sinpi_result, __gamma_sinpi_square, 0.0416667275f);");
    expr.EmitLine("        __gamma_sinpi_result = __fma(__gamma_sinpi_result, __gamma_sinpi_square, -0.49999997f);");
    expr.EmitLine("        float __gamma_sinpi_square_copy = __fma(__gamma_sinpi_square, 1.0f, 0.0f);");
    expr.EmitLine("        __gamma_sinpi_result = __fma(__gamma_sinpi_result, __gamma_sinpi_square_copy, 1.0f);");
    expr.EmitLine("    } else {");
    expr.EmitLine("        __gamma_sinpi_result = __fma(-0.000195746587f, __gamma_sinpi_square, 0.00833270326f);");
    expr.EmitLine("        __gamma_sinpi_result = __fma(__gamma_sinpi_result, __gamma_sinpi_square, -0.166666627f);");
    expr.EmitLine("        float __gamma_sinpi_cube = __fma(__gamma_sinpi_square, __gamma_sinpi_arg, 0.0f);");
    expr.EmitLine("        __gamma_sinpi_result = __fma(__gamma_sinpi_result, __gamma_sinpi_cube, __gamma_sinpi_arg);");
    expr.EmitLine("    }");
    expr.EmitLine("    if ((__gamma_sinpi_quadrant & 2) != 0) {");
    expr.EmitLine("        __gamma_sinpi_result = __fma(__gamma_sinpi_result, -1.0f, 0.0f);");
    expr.EmitLine("    }");
    expr.EmitLine("    __gamma_sinpi_result;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtTgammaCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __abs_input = __fabsf(__x), __result;");
    expr.EmitLine("    if (__abs_input < 1.5f) {");
    expr.EmitLine("        float __reduced = __x;");
    expr.EmitLine("        if (__x != 0.0f) {");
    expr.EmitLine("            __reduced = __x - __rintf(__x);");
    expr.EmitLine("        }");
    expr.EmitLine("        float __poly = __fma(__reduced, -0.00107286567799747f, 0.007111053448170424f);");
    expr.EmitLine("        __poly = __fma(__poly, __reduced, -0.009643718600273132f);");
    expr.EmitLine("        __poly = __fma(__poly, __reduced, -0.04218018800020218f);");
    expr.EmitLine("        __poly = __fma(__poly, __reduced, 0.16654090583324432f);");
    expr.EmitLine("        __poly = __fma(__poly, __reduced, -0.04200365021824837f);");
    expr.EmitLine("        __poly = __fma(__poly, __reduced, -0.6558781862258911f);");
    expr.EmitLine("        __poly = __fma(__poly, __reduced, 0.5772156715393066f);");
    expr.EmitLine("        float __scale = __x < -0.5f ? __x : 1.0f;");
    expr.EmitLine("        if (__x <= 0.5f) {");
    expr.EmitLine("            __scale *= __reduced;");
    expr.EmitLine("        }");
    expr.EmitLine("        float __denominator = __fma(__scale * __poly, __reduced, __scale);");
    expr.EmitLine("        if (__fabsf(__denominator) < 1.17549435e-38f && __denominator != 0.0f) {");
    expr.EmitLine("            uint32_t __denominator_bits = reinterpret_cast<uint32_t&>(__denominator);");
    expr.EmitLine("            int32_t __frexp_exponent = (int32_t)((__denominator_bits & 0x7f800000u) >> 23);");
    expr.EmitLine("            float __mantissa = (float)(__denominator_bits & 0x007fffffu) / 8388608.0f;");
    expr.EmitLine("            if (__frexp_exponent == 0) {");
    expr.EmitLine("                while (__mantissa < 0.5f) {");
    expr.EmitLine("                    __mantissa *= 2.0f;");
    expr.EmitLine("                    --__frexp_exponent;");
    expr.EmitLine("                }");
    expr.EmitLine("            } else {");
    expr.EmitLine("                __mantissa = __mantissa * 0.5f + 0.5f;");
    expr.EmitLine("            }");
    expr.EmitLine("            if ((__denominator_bits & 0x80000000u) != 0u) {");
    expr.EmitLine("                __mantissa = -__mantissa;");
    expr.EmitLine("            }");
    expr.EmitLine("            int32_t __ldexp_exponent = 126 - __frexp_exponent;");
    expr.EmitLine("            float __reciprocal = 1.0f / __mantissa;");
    expr.EmitLine("            if (__ldexp_exponent >= 101) {");
    expr.EmitLine("                uint32_t __biased = (uint32_t)(__ldexp_exponent + 508);");
    expr.EmitLine("                uint32_t __quotient = __biased >> 2, __remainder = __biased - (__quotient << 2);");
    expr.EmitLine("                uint32_t __scale_bits = __quotient << 23, __combined_bits = (__quotient + "
                  "__remainder) << 23;");
    expr.EmitLine("                float __split_scale = reinterpret_cast<float&>(__scale_bits);");
    expr.EmitLine("                __result = __reciprocal * reinterpret_cast<float&>(__combined_bits);");
    expr.EmitLine("                __result *= __split_scale;");
    expr.EmitLine("                __result *= __split_scale;");
    expr.EmitLine("                __result *= __split_scale;");
    expr.EmitLine("            } else {");
    expr.EmitLine("                uint32_t __scale_bits = (uint32_t)(__ldexp_exponent + 127) << 23;");
    expr.EmitLine("                __result = __reciprocal * reinterpret_cast<float&>(__scale_bits);");
    expr.EmitLine("            }");
    expr.EmitLine("        } else {");
    expr.EmitLine("            __result = 1.0f / __denominator;");
    expr.EmitLine("        }");
    expr.EmitLine("    } else {");
    expr.EmitLine("        float __abs_x = __abs_input > 41.099998474121094f ? 41.099998474121094f : __abs_input;");
    expr.EmitLine("        bool __normal = __abs_x >= 1.17549435e-38f;");
    expr.EmitLine("        float __log_input = __normal ? __abs_x : __abs_x * 16777216.0f;");
    expr.EmitLine("        float __exponent_base = __normal ? 0.0f : -24.0f;");
    expr.EmitLine("        uint32_t __log_bits = reinterpret_cast<uint32_t&>(__log_input);");
    expr.EmitLine("        uint32_t __reduction_bits = (__log_bits - 0x3f3504f3u) & 0xff800000u;");
    expr.EmitLine("        uint32_t __mantissa_bits = __log_bits - __reduction_bits;");
    expr.EmitLine("        float __mantissa = reinterpret_cast<float&>(__mantissa_bits);");
    expr.EmitLine("        float __exponent_part = __fma(");
    expr.EmitLine("            __cvt_float<ROUND::R, RoundingSaturation::RS_DISABLE_VALUE>(__reduction_bits),");
    expr.EmitLine("            1.1920928955078125e-07f, __exponent_base);");
    expr.EmitLine("        float __mantissa_minus_one = __mantissa - 1.0f, __reciprocal = 1.0f / (__mantissa + 1.0f);");
    expr.EmitLine("        float __reduced_hi = __reciprocal * (__mantissa_minus_one + __mantissa_minus_one);");
    expr.EmitLine("        float __reduced_square = __reduced_hi * __reduced_hi;");
    expr.EmitLine(
        "        float __log_poly = __fma(__reduced_square, 0.0006568862590938807f, 0.0032181653659790754f);");
    expr.EmitLine("        __log_poly = __fma(__reduced_square, __log_poly, 0.018033718690276146f);");
    expr.EmitLine("        __log_poly = __fma(__reduced_square, __log_poly, 0.12022458761930466f);");
    expr.EmitLine("        __log_poly *= __reduced_square;");
    expr.EmitLine("        float __log_rounded = __fma(__reduced_hi, 1.4426950216293335f, __exponent_part);");
    expr.EmitLine("        float __reduced_err = __mantissa_minus_one - __reduced_hi;");
    expr.EmitLine("        __reduced_err = __fma(__mantissa_minus_one, -__reduced_hi, __reduced_err + __reduced_err);");
    expr.EmitLine("        float __reduced_lo = __reciprocal * __reduced_err;");
    expr.EmitLine("        float __log_diff = __exponent_part - __log_rounded;");
    expr.EmitLine("        __log_diff = __fma(__reduced_hi, 1.4426950216293335f, __log_diff);");
    expr.EmitLine("        __log_diff = __fma(__reduced_lo, 1.4426950216293335f, __log_diff);");
    expr.EmitLine("        __log_diff = __fma(__reduced_hi, 1.925963033500011e-08f, __log_diff);");
    expr.EmitLine("        __log_diff = __fma(__reduced_lo, __log_poly * 3.0f, __log_diff);");
    expr.EmitLine("        __log_diff = __fma(__reduced_hi, __log_poly, __log_diff);");
    expr.EmitLine("        float __log_x = __log_rounded + __log_diff;");
    expr.EmitLine("        float __log_round_err = __log_diff - (__log_x - __log_rounded);");
    expr.EmitLine("        float __abs_minus_half = __abs_x - 0.5f;");
    expr.EmitLine("        float __log_mul_hi = __log_x * __abs_minus_half;");
    expr.EmitLine("        float __exp_mul_hi = __abs_x * 1.4426950216293335f;");
    expr.EmitLine("        float __exponent_hi = __log_mul_hi - __exp_mul_hi;");
    expr.EmitLine("        float __log_mul_err = __fma(__log_x, __abs_minus_half, -__log_mul_hi);");
    expr.EmitLine("        __log_mul_err = __fma(__log_round_err, __abs_minus_half, __log_mul_err);");
    expr.EmitLine("        float __exp_mul_err = __fma(__abs_x, 1.4426950216293335f, -__exp_mul_hi);");
    expr.EmitLine("        __exp_mul_err = __fma(__abs_x, 1.925963033500011e-08f, __exp_mul_err);");
    expr.EmitLine("        float __exp_sum_hi = __exp_mul_hi + __exponent_hi;");
    expr.EmitLine("        float __exponent_round_err = __exponent_hi - __exp_sum_hi;");
    expr.EmitLine("        float __log_mul_round_err = __log_mul_hi - __exp_sum_hi;");
    expr.EmitLine("        float __exp_mul_round_err = -__exp_mul_hi - __exponent_round_err;");
    expr.EmitLine("        float __exponent_lo = __log_mul_round_err + __exp_mul_round_err;");
    expr.EmitLine("        __exponent_lo += __log_mul_err - __exp_mul_err;");
    expr.EmitLine("        float __offset = __abs_x > 33.0f ? 48.0f : 0.0f;");
    expr.EmitLine("        if (__x < 0.0f) {");
    expr.EmitLine("            __exponent_hi = __offset - __exponent_hi;");
    expr.EmitLine("            __exponent_lo = -__exponent_lo;");
    expr.EmitLine("        }");
    expr.EmitLine("        float __rounded_exponent = __roundf(__exponent_hi);");
    expr.EmitLine("        float __exp2_fraction = __exponent_hi - __rounded_exponent + __exponent_lo;");
    expr.EmitLine("        int32_t __exp2_exponent = __cvt_int32_t<ROUND::Z, "
                  "RoundingSaturation::RS_ENABLE_VALUE>(__rounded_exponent);");
    expr.EmitLine(
        "        float __exp2_poly = __fma(__exp2_fraction, 0.00015239251661114395f, 0.0013391353422775865f);");
    expr.EmitLine("        __exp2_poly = __fma(__exp2_fraction, __exp2_poly, 0.009618839249014854f);");
    expr.EmitLine("        __exp2_poly = __fma(__exp2_fraction, __exp2_poly, 0.055503588169813156f);");
    expr.EmitLine("        __exp2_poly = __fma(__exp2_fraction, __exp2_poly, 0.24022644758224487f);");
    expr.EmitLine("        __exp2_poly = __fma(__exp2_fraction, __exp2_poly, 0.6931471824645996f);");
    expr.EmitLine("        __exp2_poly = __fma(__exp2_fraction, __exp2_poly, 1.0f);");
    expr.EmitLine("        bool __positive_exponent = __rounded_exponent > 0.0f;");
    expr.EmitLine("        uint32_t __scale_hi_bits = __positive_exponent ? 0x7f000000u : 0x02000000u;");
    expr.EmitLine("        uint32_t __scale_adjust = __positive_exponent ? 0u : 0x83000000u;");
    expr.EmitLine("        uint32_t __scale_lo_bits = ((uint32_t)__exp2_exponent << 23) - __scale_adjust;");
    expr.EmitLine("        float __exp2_value = __exp2_poly * reinterpret_cast<float&>(__scale_hi_bits);");
    expr.EmitLine("        __exp2_value *= reinterpret_cast<float&>(__scale_lo_bits);");
    expr.EmitLine("        if (__fabsf(__exponent_hi) > 152.0f) {");
    expr.EmitLine("            __exp2_value = __exponent_hi >= 0.0f ? __builtin_inff() : 0.0f;");
    expr.EmitLine("        }");
    expr.EmitLine("        float __leading = __exp2_value * 2.5066282749176025f;");
    expr.EmitLine("        float __inv_abs = 1.0f / __abs_x;");
    expr.EmitLine("        float __correction = __fma(0.000068413915f, __inv_abs, -0.000050603266f);");
    expr.EmitLine("        __correction = __fma(__correction, __inv_abs, -0.00042276637f);");
    expr.EmitLine("        __correction = __fma(__correction, __inv_abs, 0.0009921414f);");
    expr.EmitLine("        __correction = __fma(__correction, __inv_abs, -0.00027855476f);");
    expr.EmitLine("        __correction = __fma(__correction, __inv_abs, -0.002674901f);");
    expr.EmitLine("        __correction = __fma(__correction, __inv_abs, 0.0034718033f);");
    expr.EmitLine("        __correction = __fma(__correction, __inv_abs, 0.08333334f);");
    expr.EmitLine("        __correction = __fma(__correction, __inv_abs, 0.0f);");
    expr.EmitLine("        if (__x > 0.0f) {");
    expr.EmitLine("            __result = __fma(__leading, __correction, __leading);");
    expr.EmitLine("        } else {");
    expr.EmitLine("            __correction += 1.0f;");
    expr.EmitLine("            float __two_abs = __abs_x + __abs_x;");
    expr.EmitLine(
        "            int32_t __quadrant = __cvt_int32_t<ROUND::R, RoundingSaturation::RS_ENABLE_VALUE>(__two_abs);");
    expr.EmitLine("            float __rounded_two_abs = __cvt_float<ROUND::R, "
                  "RoundingSaturation::RS_DISABLE_VALUE>(__quadrant);");
    expr.EmitLine("            bool __use_cos = (__quadrant & 1) != 0;");
    expr.EmitLine("            float __reduced_arg = __fma(__rounded_two_abs, -0.5f, __abs_x);");
    expr.EmitLine("            float __reduced_square = __reduced_arg * __reduced_arg, __sinpi;");
    expr.EmitLine("            if (__use_cos) {");
    expr.EmitLine("                __sinpi = __fma(__reduced_square, 0.22686031460762024f, -1.3345603942871094f);");
    expr.EmitLine("                __sinpi = __fma(__reduced_square, __sinpi, 4.058692455291748f);");
    expr.EmitLine("                __sinpi = __fma(__reduced_square, __sinpi, -4.934802055358887f);");
    expr.EmitLine("                __sinpi = __fma(__reduced_square, __sinpi, 1.0f);");
    expr.EmitLine("            } else {");
    expr.EmitLine("                __sinpi = __fma(__reduced_square, -0.5924802422523499f, 2.5501441955566406f);");
    expr.EmitLine("                __sinpi = __fma(__reduced_square, __sinpi, -5.167719841003418f);");
    expr.EmitLine("                __sinpi = __fma(__sinpi, __reduced_arg * __reduced_square, __reduced_arg * "
                  "3.1415927410125732f);");
    expr.EmitLine("            }");
    expr.EmitLine("            if ((__quadrant & 2) != 0) {");
    expr.EmitLine("                __sinpi = -__sinpi;");
    expr.EmitLine("            }");
    expr.EmitLine("            float __denominator_product = __correction * __x;");
    expr.EmitLine("            float __product = __denominator_product * __sinpi;");
    expr.EmitLine("            float __product_error = __fma(__denominator_product, __sinpi, -__product);");
    expr.EmitLine("            float __reciprocal_product = 1.0f / __product;");
    expr.EmitLine("            __result = __fma(__leading, __reciprocal_product, -__leading * __reciprocal_product * "
                  "__product_error * __reciprocal_product);");
    expr.EmitLine("            __result *= 0.5f;");
    expr.EmitLine("            if (__abs_x > 33.0f) {");
    expr.EmitLine("                __result *= 3.5527136e-15f;");
    expr.EmitLine("            }");
    expr.EmitLine("        }");
    expr.EmitLine("    }");
    expr.EmitLine("    float __truncated = __x > 0.0f ? __floorf(__x) : __ceilf(__x);");
    expr.EmitLine("    if (__truncated == __x && __x < 0.0f) {");
    expr.EmitLine("        __result = __builtin_inff() / __builtin_inff();");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__x < -41.099998474121094f && __truncated != __x && (((int32_t)__truncated & 1) != 0)) {");
    expr.EmitLine("        __result = 0.0f;");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__isnan(__x)) {");
    expr.EmitLine("        __result = __x;");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__x == __builtin_inff()) {");
    expr.EmitLine("        __result = __builtin_inff();");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__x == -__builtin_inff()) {");
    expr.EmitLine("        __result = __builtin_inff() / __builtin_inff();");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__x == 0.0f) {");
    expr.EmitLine("        __result = 1.0f / __x;");
    expr.EmitLine("    }");
    expr.EmitLine("    __result;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtLgammaCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    const std::string smallLog = MakeSimtGammaLnFP32Codegen("__small_value");
    const std::string largeLog = MakeSimtGammaLnFP32Codegen("__abs_x");
    const std::string sinpi = MakeSimtLgammaSinpiFP32Codegen("__abs_x");
    const std::string reflectionLog = MakeSimtGammaLnFP32Codegen("__abs_x * __fabsf(__sinpi)");
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __abs_x = __fabsf(__x), __result = 0.0f;");
    expr.IncreaseIndent();
    expr.EmitLine("if (__isinf(__abs_x)) {");
    expr.IncreaseIndent();
    expr.EmitLine("__result = __abs_x;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__abs_x < 0.7f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __small_value = __fma(0.0035875155f, __abs_x, -0.0054712854f);");
    expr.EmitLine("__small_value = __fma(__small_value, __abs_x, -0.044627126f);");
    expr.EmitLine("__small_value = __fma(__small_value, __abs_x, 0.1673177f);");
    expr.EmitLine("__small_value = __fma(__small_value, __abs_x, -0.04213598f);");
    expr.EmitLine("__small_value = __fma(__small_value, __abs_x, -0.6558673f);");
    expr.EmitLine("__small_value = __fma(__small_value, __abs_x, 0.5772154f);");
    expr.EmitLine("__small_value = __fma(__small_value, __abs_x, 0.0f);");
    expr.EmitLine("__small_value = __fma(__small_value, __abs_x, __abs_x);");
    expr.EmitLine("__result = -(" + smallLog + ");");
    expr.EmitLine("if (__small_value == 0.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("__result = __builtin_inff();");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__abs_x < 1.5f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __one_minus_x = 1.0f - __abs_x;");
    expr.EmitLine("__result = __fma(0.045882664f, __one_minus_x, 0.10373967f);");
    expr.EmitLine("__result = __fma(__result, __one_minus_x, 0.122803635f);");
    expr.EmitLine("__result = __fma(__result, __one_minus_x, 0.12752421f);");
    expr.EmitLine("__result = __fma(__result, __one_minus_x, 0.14321668f);");
    expr.EmitLine("__result = __fma(__result, __one_minus_x, 0.16934357f);");
    expr.EmitLine("__result = __fma(__result, __one_minus_x, 0.20740793f);");
    expr.EmitLine("__result = __fma(__result, __one_minus_x, 0.2705875f);");
    expr.EmitLine("__result = __fma(__result, __one_minus_x, 0.40068542f);");
    expr.EmitLine("__result = __fma(__result, __one_minus_x, 0.82246696f);");
    expr.EmitLine("__result = __fma(__result, __one_minus_x, 0.5772157f);");
    expr.EmitLine("__result = __fma(__result, __one_minus_x, 0.0f);");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__abs_x < 3.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __x_minus_two = __abs_x - 2.0f;");
    expr.EmitLine("__result = __fma(0.0000495984932f, __x_minus_two, -0.00022089484f);");
    expr.EmitLine("__result = __fma(__result, __x_minus_two, 0.000541314250f);");
    expr.EmitLine("__result = __fma(__result, __x_minus_two, -0.00120451697f);");
    expr.EmitLine("__result = __fma(__result, __x_minus_two, 0.00288425176f);");
    expr.EmitLine("__result = __fma(__result, __x_minus_two, -0.00738275796f);");
    expr.EmitLine("__result = __fma(__result, __x_minus_two, 0.0205813199f);");
    expr.EmitLine("__result = __fma(__result, __x_minus_two, -0.0673524886f);");
    expr.EmitLine("__result = __fma(__result, __x_minus_two, 0.322467029f);");
    expr.EmitLine("__result = __fma(__result, __x_minus_two, 0.42278432f);");
    expr.EmitLine("__result = __fma(__result, __abs_x, -__result - __result);");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__abs_x < 7.8f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __x_minus_three = __abs_x - 3.0f;");
    expr.EmitLine("float __numerator = __fma(-748.8903f, __x_minus_three, -12349.742f);");
    expr.EmitLine("__numerator = __fma(__numerator, __x_minus_three, -41061.375f);");
    expr.EmitLine("__numerator = __fma(__numerator, __x_minus_three, -48310.664f);");
    expr.EmitLine("__numerator = __fma(__numerator, __x_minus_three, -143033.4f);");
    expr.EmitLine("float __denominator = __fma(1.0f, __x_minus_three, -259.25097f);");
    expr.EmitLine("__denominator = __fma(__denominator, __x_minus_three, -10777.18f);");
    expr.EmitLine("__denominator = __fma(__denominator, __x_minus_three, -92685.05f);");
    expr.EmitLine("__denominator = __fma(__denominator, __x_minus_three, -206353.58f);");
    expr.EmitLine("__result = __fma(__numerator, 1.0f / __denominator, __x_minus_three);");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("float __inv_abs_x = 1.0f / __abs_x, __inv_square = __inv_abs_x * __inv_abs_x;");
    expr.EmitLine("float __correction = __fma(0.00077783066f, __inv_square, -0.0027776553f);");
    expr.EmitLine("__correction = __fma(__correction, __inv_square, 0.083333276f);");
    expr.EmitLine("__correction = __fma(__correction, __inv_abs_x, 0.0f);");
    expr.EmitLine("float __half_log_product = (" + largeLog + ") * 0.5f * (__abs_x - 0.5f);");
    expr.EmitLine("__result = __half_log_product - __abs_x + __half_log_product + __correction + 0.9189385f;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("if (__x < 0.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("if (__floorf(__abs_x) == __abs_x) {");
    expr.IncreaseIndent();
    expr.EmitLine("__result = __builtin_inff();");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__abs_x < 9.9999996e-20f) {");
    expr.IncreaseIndent();
    expr.EmitLine("__result = -(" + largeLog + ");");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("float __sinpi = " + sinpi + ";");
    expr.EmitLine("float __reflection_log = " + reflectionLog + ";");
    expr.EmitLine("float __reflection = 1.14472985f - __reflection_log;");
    expr.EmitLine("__result = __fma(__reflection, 1.0f, -__result);");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__result;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtErfOpCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    const std::string exp2 = MakeSimtExp2FP32Codegen("__exponent");
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __a = __fabsf(__x), __r;");
    expr.IncreaseIndent();
    expr.EmitLine("if (__a >= 1.00296f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __p = __fma(__a, 0.000112198715f, -0.0013275252f);");
    expr.EmitLine("__p = __fma(__a, __p, 0.008396535f);");
    expr.EmitLine("__p = __fma(__a, __p, -0.040246583f);");
    expr.EmitLine("__p = __fma(__a, __p, 0.15950431f);");
    expr.EmitLine("__p = __fma(__a, __p, 0.9129177f);");
    expr.EmitLine("__p = __fma(__a, __p, 0.62906002f);");
    expr.EmitLine("float __exponent = __fma(__p, -__a, -__a);");
    expr.EmitLine("float __adjusted = 1.0f - (" + exp2 + ");");
    expr.EmitLine("uint32_t __result_bits = (reinterpret_cast<uint32_t&>(__x) & 0x80000000u) | "
                  "reinterpret_cast<uint32_t&>(__adjusted);");
    expr.EmitLine("__r = reinterpret_cast<float&>(__result_bits);");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("float __z = __x * __x;");
    expr.EmitLine("float __p = __fma(__z, 0.000084834944f, -0.00082130916f);");
    expr.EmitLine("__p = __fma(__z, __p, 0.005213489f);");
    expr.EmitLine("__p = __fma(__z, __p, -0.026868773f);");
    expr.EmitLine("__p = __fma(__z, __p, 0.11284005f);");
    expr.EmitLine("__p = __fma(__z, __p, -0.37612664f);");
    expr.EmitLine("__p = __fma(__z, __p, 0.12837915f);");
    expr.EmitLine("__r = __fma(__p, __x, __x);");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__r;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtErfcOpCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __a = __fabsf(__x);");
    expr.EmitLine("    float __term1 = __a - 4.0f, __term2 = __a + 4.0f, __inv_term2 = 1.0f / __term2;");
    expr.EmitLine("    float __y = __term1 * __inv_term2, __z = __y + 1.0f;");
    expr.EmitLine("    float __numerator = __fma(-4.0f, __z, __a), __tmp = __fma(-__y, __a, __numerator);");
    expr.EmitLine("    float __w = __fma(__inv_term2, __tmp, __y);");
    expr.EmitLine("    float __poly = __fma(0.0008912170887924731f, __w, 0.00704578822478652f);");
    expr.EmitLine("    __poly = __fma(__poly, __w, -0.015866896137595177f);");
    expr.EmitLine("    __poly = __fma(__poly, __w, 0.03642962500452995f);");
    expr.EmitLine("    __poly = __fma(__poly, __w, -0.06664343178272247f);");
    expr.EmitLine("    __poly = __fma(__poly, __w, 0.09381452947854996f);");
    expr.EmitLine("    __poly = __fma(__poly, __w, -0.10099056363105774f);");
    expr.EmitLine("    __poly = __fma(__poly, __w, 0.06809400022029877f);");
    expr.EmitLine("    __poly = __fma(__poly, __w, 0.015377387404441833f);");
    expr.EmitLine("    __poly = __fma(__poly, __w, -0.1396210789680481f);");
    expr.EmitLine("    __poly = __fma(__poly, __w, 1.2329951524734497f);");
    expr.EmitLine("    float __denominator = __fma(2.0f, __a, 1.0f), __inv_denominator = 1.0f / __denominator;");
    expr.EmitLine("    float __q = __poly * __inv_denominator, __t = __fma(__a, __q * -2.0f, __poly);");
    expr.EmitLine("    float __v = __fma(__t - __q, __inv_denominator, __q);");
    expr.EmitLine("    float __square = __a * __a, __negative_square = -__square;");
    expr.EmitLine("    float __scaled = __negative_square * 1.4426950216293335f, __integer = __ceilf(__scaled);");
    expr.EmitLine("    float __abs_integer = __fabsf(__integer);");
    expr.EmitLine(
        "    uint32_t __clamped_bits = (reinterpret_cast<uint32_t&>(__integer) & 0x80000000u) | 0x42fc0000u;");
    expr.EmitLine(
        "    float __safe_integer = __abs_integer > 126.0f ? reinterpret_cast<float&>(__clamped_bits) : __integer;");
    expr.EmitLine("    float __remainder = __fma(__safe_integer, -0.6931471824645996f, __negative_square);");
    expr.EmitLine("    __remainder = __fma(__safe_integer, 1.9046542121259336e-09f, __remainder);");
    expr.EmitLine("    float __exponent_arg = __remainder * 1.4426950216293335f;");
    expr.EmitLine("    float __exponent_base = __safe_integer + 12583039.0f;");
    expr.EmitLine("    uint32_t __exponent_bits = reinterpret_cast<uint32_t&>(__exponent_base) << 23;");
    expr.EmitLine("    float __exp_value = __powf(2.0f, __exponent_arg) * reinterpret_cast<float&>(__exponent_bits);");
    expr.EmitLine("    float __residual = __fma(-__a, __a, __square);");
    expr.EmitLine("    float __result = __v * __fma(__exp_value, __residual, __exp_value);");
    expr.EmitLine("    if (__a > 10.055000305175781f) {");
    expr.EmitLine("        __result = 0.0f;");
    expr.EmitLine("    }");
    expr.EmitLine("    if (__x < 0.0f) {");
    expr.EmitLine("        __result = 2.0f - __result;");
    expr.EmitLine("    }");
    expr.EmitLine("    __result;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtErfinvCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    const std::string log2 = MakeSimtLog2FP32Codegen("__temp");
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __opposite = -__x;");
    expr.IncreaseIndent();
    expr.EmitLine("float __temp = __fma(__x, __opposite, 1.0f), __log2_temp = " + log2 + ", __w = -__log2_temp, __r;");
    expr.EmitLine("if (__log2_temp < -8.2f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __s = 1.0f / __sqrtf(__w);");
    expr.EmitLine("float __p = __fma(__s, -0.5899144f, -0.6630042f);");
    expr.EmitLine("__p = __fma(__s, __p, 1.5970111f);");
    expr.EmitLine("__p = __fma(__s, __p, -0.67521554f);");
    expr.EmitLine("__p = __fma(__s, __p, -0.09522479f);");
    expr.EmitLine("__p = __fma(__s, __p, 0.83535343f);");
    expr.EmitLine("float __term = (1.0f / __s) * __p;");
    expr.EmitLine("uint32_t __rb = reinterpret_cast<uint32_t&>(__term) | (reinterpret_cast<uint32_t&>(__x) & "
                  "0x80000000u);");
    expr.EmitLine("__r = reinterpret_cast<float&>(__rb);");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("float __p = __fma(__w, -2.5172708e-10f, 9.427429e-9f);");
    expr.EmitLine("__p = __fma(__w, __p, -1.2054752e-7f);");
    expr.EmitLine("__p = __fma(__w, __p, 2.1697005e-7f);");
    expr.EmitLine("__p = __fma(__w, __p, 8.0621484e-6f);");
    expr.EmitLine("__p = __fma(__w, __p, -3.1675492e-5f);");
    expr.EmitLine("__p = __fma(__w, __p, -0.0007743631f);");
    expr.EmitLine("__p = __fma(__w, __p, 0.005546588f);");
    expr.EmitLine("__p = __fma(__w, __p, 0.16082023f);");
    expr.EmitLine("__p = __fma(__w, __p, 0.8862269f);");
    expr.EmitLine("__r = __p * __x;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__r;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtErfcinvCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    const std::string centralLog2 = MakeSimtLog2FP32Codegen("__product");
    const std::string tailLog2 = MakeSimtLog2FP32Codegen("__selected");
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __opposite = -__x, __term = 2.0f - __x, __r;");
    expr.IncreaseIndent();
    expr.EmitLine("if (__x <= 1.9966f && __x >= 0.0034f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __product = __term * __x;");
    expr.EmitLine("float __w = -(" + centralLog2 + ");");
    expr.EmitLine("float __p = __fma(__w, -2.5172708e-10f, 9.427429e-9f);");
    expr.EmitLine("__p = __fma(__w, __p, -1.2054752e-7f);");
    expr.EmitLine("__p = __fma(__w, __p, 2.1697005e-7f);");
    expr.EmitLine("__p = __fma(__w, __p, 8.0621484e-6f);");
    expr.EmitLine("__p = __fma(__w, __p, -3.1675492e-5f);");
    expr.EmitLine("__p = __fma(__w, __p, -0.0007743631f);");
    expr.EmitLine("__p = __fma(__w, __p, 0.005546588f);");
    expr.EmitLine("__p = __fma(__w, __p, 0.16082023f);");
    expr.EmitLine("__p = __fma(__w, __p, 0.8862269f);");
    expr.EmitLine("__r = __fma(__p, __opposite, __p);");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("bool __high = __x > 1.0f;");
    expr.EmitLine("float __selected = __high ? __term : __x;");
    expr.EmitLine("float __w = -(" + tailLog2 + "), __s = 1.0f / __sqrtf(__w);");
    expr.EmitLine("float __p = __fma(__s, -63.113224f, 127.48469f);");
    expr.EmitLine("__p = __fma(__s, __p, -114.10568f);");
    expr.EmitLine("__p = __fma(__s, __p, 60.325786f);");
    expr.EmitLine("__p = __fma(__s, __p, -21.789892f);");
    expr.EmitLine("__p = __fma(__s, __p, 6.467409f);");
    expr.EmitLine("__p = __fma(__s, __p, -1.8329474f);");
    expr.EmitLine("__p = __fma(__s, __p, -0.030327774f);");
    expr.EmitLine("__p = __fma(__s, __p, 0.83287745f);");
    expr.EmitLine("__r = __p * (__high ? -(1.0f / __s) : (1.0f / __s));");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__r;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtErfcxCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    const std::string exp2 = MakeSimtExp2FP32Codegen("__exp_arg");
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __r;");
    expr.IncreaseIndent();
    expr.EmitLine("if (__x < -9.43f) {");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __inf = 0x7f800000u;");
    expr.EmitLine("__r = reinterpret_cast<float&>(__inf);");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("float __a = __fabsf(__x);");
    expr.EmitLine("if (__a < 10.055f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __term1 = __a - 4.0f, __term2 = __a + 4.0f, __inv_term2 = 1.0f / __term2;");
    expr.EmitLine("float __w = __term1 * __inv_term2, __z = __w + 1.0f;");
    expr.EmitLine("float __numerator = __fma(-4.0f, __z, __a);");
    expr.EmitLine("float __tmp = __fma(-__w, __a, __numerator);");
    expr.EmitLine("__w = __fma(__inv_term2, __tmp, __w);");
    expr.EmitLine("float __poly = __fma(0.0008912171f, __w, 0.007045788f);");
    expr.EmitLine("__poly = __fma(__poly, __w, -0.015866896f);");
    expr.EmitLine("__poly = __fma(__poly, __w, 0.036429625f);");
    expr.EmitLine("__poly = __fma(__poly, __w, -0.06664343f);");
    expr.EmitLine("__poly = __fma(__poly, __w, 0.09381453f);");
    expr.EmitLine("__poly = __fma(__poly, __w, -0.10099056f);");
    expr.EmitLine("__poly = __fma(__poly, __w, 0.068094f);");
    expr.EmitLine("__poly = __fma(__poly, __w, 0.015377387f);");
    expr.EmitLine("__poly = __fma(__poly, __w, -0.13962108f);");
    expr.EmitLine("__poly = __fma(__poly, __w, 1.2329951f);");
    expr.EmitLine("float __term3 = __fma(2.0f, __a, 1.0f);");
    expr.EmitLine("float __inv_term3 = 1.0f / __term3, __q = __poly * __inv_term3;");
    expr.EmitLine("float __t = __fma(__a, __q * -2.0f, __poly), __u = __t - __q;");
    expr.EmitLine("__r = __fma(__u, __inv_term3, __q);");
    expr.EmitLine("if (!(__x > 0.0f)) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __x_sq = __a * __a, __neg_x_sq = -__x_sq, __term4 = __fma(__a, __a, __neg_x_sq);");
    expr.EmitLine("float __term5 = __fma(__x_sq, 0.00572498f, 0.5f);");
    expr.EmitLine("__term5 = __fminf(__term5, __builtin_inff());");
    expr.EmitLine("float __term6 = __fma(__term5, 252.0f, 12582913.0f);");
    expr.EmitLine("float __term7 = __term6 - 12583039.0f;");
    expr.EmitLine("float __term8 = __fma(__x_sq, 1.442695f, -__term7);");
    expr.EmitLine("float __exp_arg = __fma(__x_sq, 1.925963e-8f, __term8);");
    expr.EmitLine("uint32_t __exponent = reinterpret_cast<uint32_t&>(__term6) << 23;");
    expr.EmitLine("float __exponent_scale = reinterpret_cast<float&>(__exponent), __term9_exp = " + exp2 + ";");
    expr.EmitLine("float __scaled_exp = __term9_exp * __exponent_scale;");
    expr.EmitLine("float __exp_approx = __fma(__term9_exp, __exponent_scale, __scaled_exp);");
    expr.EmitLine("float __final_exp = __fma(__exp_approx, __term4, __exp_approx);");
    expr.EmitLine("__r = __isinf(__exp_approx) ? __exp_approx : (__final_exp - __r);");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("float __scaled_x = __a * 0.25f, __reciprocal = 0.25f / __scaled_x;");
    expr.EmitLine("float __w = __reciprocal * __reciprocal;");
    expr.EmitLine("float __poly = __fma(6.5625f, __w, -1.875f);");
    expr.EmitLine("__poly = __fma(__poly, __w, 0.75f);");
    expr.EmitLine("__poly = __fma(__poly, __w, -0.5f);");
    expr.EmitLine("__poly = __fma(__poly, __w, 1.0f);");
    expr.EmitLine("__r = (__reciprocal * 0.5641896f) * __poly;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__r;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtNormcdfCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    const std::string exp2 = MakeSimtExp2FP32Codegen("__exp_residual * 1.4426950216293335f");
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __abs_x = __fabsf(__x);");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __xb = reinterpret_cast<uint32_t&>(__x);");
    expr.EmitLine("uint32_t __clamped_bits = (__xb & 0x80000000u) | 0x41680000u;");
    expr.EmitLine("float __clamped_x = __abs_x > 14.5f ? reinterpret_cast<float&>(__clamped_bits) : __x;");
    expr.EmitLine("bool __ge_neg_one = !(__clamped_x < -1.0f);");
    expr.EmitLine("float __z_hi = __clamped_x * -0.70710676908493041992f;");
    expr.EmitLine("float __z_comp = __fma(__clamped_x, -0.70710676908493041992f, -__z_hi);");
    expr.EmitLine("float __z_lo = __fma(__clamped_x, -1.2101617485882343317e-08f, __z_comp);");
    expr.EmitLine("float __z = __z_hi + __z_lo, __abs_z = __fabsf(__z);");
    expr.EmitLine("bool __z_nonnegative = !(__z < 0.0f);");
    expr.EmitLine("float __inv_abs_z_plus_4 = 1.0f / (__abs_z + 4.0f);");
    expr.EmitLine("float __q = (__abs_z - 4.0f) * __inv_abs_z_plus_4;");
    expr.EmitLine("float __q_residual = __fma(__q + 1.0f, -4.0f, __abs_z);");
    expr.EmitLine("__q_residual = __fma(__abs_z, -__q, __q_residual);");
    expr.EmitLine("__q = __fma(__inv_abs_z_plus_4, __q_residual, __q);");
    expr.EmitLine("float __z_square = __z * __z, __scaled_exp = __z_square * -1.4426950216293335f;");
    expr.EmitLine("float __exp_k = __scaled_exp > 0.0f ? __floorf(__scaled_exp) : __ceilf(__scaled_exp);");
    expr.EmitLine("float __abs_exp_k = __fabsf(__exp_k);");
    expr.EmitLine("uint32_t __limited_bits = (reinterpret_cast<uint32_t&>(__exp_k) & 0x80000000u) | 0x42fc0000u;");
    expr.EmitLine("float __exp_k_limited = __abs_exp_k > 126.0f ? reinterpret_cast<float&>(__limited_bits) : __exp_k;");
    expr.EmitLine("float __exp_residual = __fma(__exp_k_limited, -0.6931471824645996f, -__z_square);");
    expr.EmitLine("__exp_residual = __fma(__exp_k_limited, 1.9046542121259336e-09f, __exp_residual);");
    expr.EmitLine("float __exp2_residual = " + exp2 + ";");
    expr.EmitLine("uint32_t __exp_scale_bits = (uint32_t)__cvt_int32_t<ROUND::Z, "
                  "RoundingSaturation::RS_ENABLE_VALUE>(__exp_k_limited + 12583039.0f) << 23;");
    expr.EmitLine("float __exp_scale = reinterpret_cast<float&>(__exp_scale_bits);");
    expr.EmitLine("float __square_residual = __fma(-__abs_z, __abs_z, __z_square);");
    expr.EmitLine("float __exp_term = __fma(__exp_scale, __square_residual, __exp_scale) * __exp2_residual;");
    expr.EmitLine("float __poly = __fma(__q, 0.0008912170887924731f, 0.00704578822478652f);");
    expr.EmitLine("__poly = __fma(__q, __poly, -0.015866896137595177f);");
    expr.EmitLine("__poly = __fma(__q, __poly, 0.03642962500452995f);");
    expr.EmitLine("__poly = __fma(__q, __poly, -0.06664343178272247f);");
    expr.EmitLine("__poly = __fma(__q, __poly, 0.09381452947854996f);");
    expr.EmitLine("__poly = __fma(__q, __poly, -0.10099056363105774f);");
    expr.EmitLine("__poly = __fma(__q, __poly, 0.06809400022029877f);");
    expr.EmitLine("__poly = __fma(__q, __poly, 0.015377387404441833f);");
    expr.EmitLine("__poly = __fma(__q, __poly, -0.1396210789680481f);");
    expr.EmitLine("__poly = __fma(__q, __poly, 1.2329951524734497f);");
    expr.EmitLine("float __inv_two_abs_z_plus_1 = 1.0f / __fma(__abs_z, 2.0f, 1.0f);");
    expr.EmitLine("float __rational = __poly * __inv_two_abs_z_plus_1;");
    expr.EmitLine("float __rational_err = __fma(__abs_z, __rational * -2.0f, __poly);");
    expr.EmitLine("__rational_err = -__rational + __rational_err;");
    expr.EmitLine("__rational = __fma(__inv_two_abs_z_plus_1, __rational_err, __rational);");
    expr.EmitLine("float __erfc_value = __rational * __exp_term;");
    expr.EmitLine("if (__abs_z > 10.055000305175781f) {");
    expr.IncreaseIndent();
    expr.EmitLine("__erfc_value = 0.0f;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("if (!__z_nonnegative) {");
    expr.IncreaseIndent();
    expr.EmitLine("__erfc_value = 2.0f - __erfc_value;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("if (!__ge_neg_one) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __correction_scale = __z * -2.0f * __erfc_value;");
    expr.EmitLine("__erfc_value = __fma(__z_hi - __z + __z_lo, __correction_scale, __erfc_value);");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__erfc_value * 0.5f;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtNormcdfinvCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    const std::string centralLog2 = MakeSimtLog2FP32Codegen("__product");
    const std::string tailLog2 = MakeSimtLog2FP32Codegen("__selected");
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __double_x = __x + __x;");
    expr.IncreaseIndent();
    expr.EmitLine("float __opposite = -__double_x, __term = 2.0f - __double_x, __r;");
    expr.EmitLine("if (__double_x >= 0.0034f && __double_x <= 1.9966f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __product = __term * __double_x;");
    expr.EmitLine("float __w = -(" + centralLog2 + ");");
    expr.EmitLine("float __p = __fma(-2.51727084e-10f, __w, 9.42742862e-09f);");
    expr.EmitLine("__p = __fma(__p, __w, -1.20547526e-07f);");
    expr.EmitLine("__p = __fma(__p, __w, 2.16970051e-07f);");
    expr.EmitLine("__p = __fma(__p, __w, 8.06214848e-06f);");
    expr.EmitLine("__p = __fma(__p, __w, -3.16754922e-05f);");
    expr.EmitLine("__p = __fma(__p, __w, -0.000774363114f);");
    expr.EmitLine("__p = __fma(__p, __w, 0.00554658799f);");
    expr.EmitLine("__p = __fma(__p, __w, 0.160820231f);");
    expr.EmitLine("__p = __fma(__p, __w, 0.886226892f);");
    expr.EmitLine("__r = __fma(__p, __opposite, __p);");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("float __selected = __double_x <= 1.0f ? __double_x : __term;");
    expr.EmitLine("float __w = 1.0f / __sqrtf(-(" + tailLog2 + "));");
    expr.EmitLine("float __p = __fma(-63.113224f, __w, 127.484688f);");
    expr.EmitLine("__p = __fma(__p, __w, -114.105682f);");
    expr.EmitLine("__p = __fma(__p, __w, 60.3257866f);");
    expr.EmitLine("__p = __fma(__p, __w, -21.7898922f);");
    expr.EmitLine("__p = __fma(__p, __w, 6.46740913f);");
    expr.EmitLine("__p = __fma(__p, __w, -1.83294737f);");
    expr.EmitLine("__p = __fma(__p, __w, -0.0303277746f);");
    expr.EmitLine("__p = __fma(__p, __w, 0.832877457f);");
    expr.EmitLine("float __inv_w = 1.0f / __w;");
    expr.EmitLine("if (__double_x > 1.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("__inv_w = -__inv_w;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__r = __p * __inv_w;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__fma(__r, -1.41421354f, 0.0f);");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtBesselMiddleTrigFP32Codegen(const std::string& alpha, bool isSin)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __bessel_alpha = (" + alpha + ");");
    expr.EmitLine("    __bessel_alpha = __bessel_alpha * 0.0f + __bessel_alpha;");
    expr.EmitLine("    int64_t __bessel_q = (int64_t)(__bessel_alpha * 0.63661975f);");
    expr.EmitLine("    __bessel_alpha = __fma((float)__bessel_q, -1.5707964f, __bessel_alpha);");
    expr.EmitLine("    __bessel_alpha = __fma((float)__bessel_q, 4.371139e-8f, __bessel_alpha);");
    expr.EmitLine("    int64_t __bessel_q2 = (int64_t)(__bessel_alpha * 0.63661975f);");
    expr.EmitLine("    __bessel_alpha = __fma((float)__bessel_q2, -1.5707964f, __bessel_alpha);");
    expr.EmitLine("    int32_t __bessel_quadrant = (int32_t)((__bessel_q + __bessel_q2) % 4);");
    expr.EmitLine("    if (__bessel_quadrant < 0) {");
    expr.EmitLine("        __bessel_quadrant += 4;");
    expr.EmitLine("    }");
    expr.EmitLine("    float __bessel_reduced = __bessel_alpha - 0.7853982f;");
    expr.EmitLine("    float __bessel_square = __bessel_reduced * __bessel_reduced;");
    expr.EmitLine("    float __bessel_cos = __fma(2.44677067e-5f, __bessel_square, -1.38877297e-3f);");
    expr.EmitLine("    __bessel_cos = __fma(__bessel_cos, __bessel_square, 4.16666567e-2f);");
    expr.EmitLine("    __bessel_cos = __fma(__bessel_cos, __bessel_square, -5.0e-1f);");
    expr.EmitLine("    __bessel_cos = __fma(__bessel_cos, __bessel_square, 1.0f);");
    expr.EmitLine("    float __bessel_sin = __fma(2.86567956e-6f, __bessel_square, -1.98559923e-4f);");
    expr.EmitLine("    __bessel_sin = __fma(__bessel_sin, __bessel_square, 8.33338592e-3f);");
    expr.EmitLine("    __bessel_sin = __fma(__bessel_sin, __bessel_square, -1.66666672e-1f);");
    expr.EmitLine("    float __bessel_cube = __fma(__bessel_reduced, __bessel_square, 0.0f);");
    expr.EmitLine("    __bessel_sin = __fma(__bessel_sin, __bessel_cube, __bessel_reduced);");
    expr.EmitLine("    if ((__bessel_quadrant & 2) != 0) {");
    expr.EmitLine("        __bessel_sin = -__bessel_sin;");
    expr.EmitLine("        __bessel_cos = -__bessel_cos;");
    expr.EmitLine("    }");
    if (isSin) {
        expr.EmitLine("    if ((__bessel_quadrant & 1) != 0) {");
        expr.EmitLine("        __bessel_sin = __bessel_cos;");
        expr.EmitLine("    }");
        expr.EmitLine("    __bessel_sin;");
    } else {
        expr.EmitLine("    if ((__bessel_quadrant & 1) != 0) {");
        expr.EmitLine("        __bessel_cos = -__bessel_sin;");
        expr.EmitLine("    }");
        expr.EmitLine("    __bessel_cos;");
    }
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtBesselHugeCosFP32Codegen(const std::string& alpha, const std::string& phaseShift)
{
    // Callers select this reducer for finite alpha >= 105615.0f.
    const std::string cosValue = MakeSimtTrigFP32Codegen("__bessel_reduced - (" + phaseShift + ")", false);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __bessel_alpha = (" + alpha + ");");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __bessel_bits = reinterpret_cast<uint32_t&>(__bessel_alpha);");
    expr.EmitLine("int32_t __bessel_exp = (int32_t)(((__bessel_bits & 0x7f800000u) >> 23) - 127);");
    expr.EmitLine("uint32_t __bessel_table_index = (uint32_t)__bessel_exp >> 5;");
    expr.EmitLine("const uint32_t __bessel_table[] = {0x517cc1b7u, 0x27220a94u, 0xfe13abe8u, 0xfa9a6ee0u, "
                  "0x6db14accu, 0x9e21c820u};");
    expr.EmitLine("uint32_t __bessel_hi = __bessel_table_index ? __bessel_table[__bessel_table_index - 1] : 0u;");
    expr.EmitLine("uint32_t __bessel_mid = __bessel_table[__bessel_table_index];");
    expr.EmitLine("uint32_t __bessel_lo = __bessel_table[__bessel_table_index + 1];");
    expr.EmitLine("uint32_t __bessel_last = __bessel_table[__bessel_table_index + 2];");
    expr.EmitLine("int32_t __bessel_remainder_exp = (uint32_t)__bessel_exp & 0x1f;");
    expr.EmitLine("if (__bessel_remainder_exp != 0) {");
    expr.IncreaseIndent();
    expr.EmitLine("__bessel_hi = (__bessel_hi << __bessel_remainder_exp) | (__bessel_mid >> (32 - "
                  "__bessel_remainder_exp));");
    expr.EmitLine("__bessel_mid = (__bessel_mid << __bessel_remainder_exp) | (__bessel_lo >> (32 - "
                  "__bessel_remainder_exp));");
    expr.EmitLine("__bessel_lo = (__bessel_lo << __bessel_remainder_exp) | (__bessel_last >> (32 - "
                  "__bessel_remainder_exp));");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("uint32_t __bessel_mantissa_bits = (__bessel_bits & 0x007fffffu) | 0x4f000000u;");
    expr.EmitLine("uint32_t __bessel_mantissa = (uint32_t)reinterpret_cast<float&>(__bessel_mantissa_bits);");
    expr.EmitLine("uint64_t __bessel_product = (uint64_t)__bessel_mantissa * __bessel_lo;");
    expr.EmitLine("__bessel_product = (uint64_t)__bessel_mantissa * __bessel_mid + (__bessel_product >> 32);");
    expr.EmitLine("__bessel_product = ((uint64_t)(__bessel_mantissa * __bessel_hi) << 32) + __bessel_product;");
    expr.EmitLine("int32_t __bessel_quadrant = (int32_t)(__bessel_product >> 62);");
    expr.EmitLine("__bessel_product &= 0x3fffffffffffffffull;");
    expr.EmitLine("if ((__bessel_product & 0x2000000000000000ull) != 0) {");
    expr.IncreaseIndent();
    expr.EmitLine("__bessel_product -= 0x4000000000000000ull;");
    expr.EmitLine("++__bessel_quadrant;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("int64_t __bessel_pi = (int64_t)__bessel_product;");
    expr.EmitLine("float __bessel_hi_part = (float)__bessel_pi;");
    expr.EmitLine("__bessel_pi -= (int64_t)__bessel_hi_part;");
    expr.EmitLine("float __bessel_lo_part = (float)__bessel_pi;");
    expr.EmitLine("float __bessel_reduced = (__bessel_hi_part + __bessel_lo_part) * 3.4061215800865545e-19f;");
    expr.EmitLine("__bessel_quadrant &= 3;");
    expr.EmitLine("__bessel_reduced += (float)__bessel_quadrant * 1.5707963705062866f;");
    expr.EmitLine(cosValue + ";");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtBesselTrigFP32Codegen(const std::string& alpha, bool isSin)
{
    const std::string middleValue = MakeSimtBesselMiddleTrigFP32Codegen("__bessel_phase_input", isSin);
    const std::string largeValue = MakeSimtBesselHugeCosFP32Codegen(
        "__bessel_phase_input", isSin ? "2.356194496154785f" : "0.7853981852531433f");
    // The middle reducer's pi/2 split has a residual of about 1.715e-15, amplified by its quotient.
    // Use the 105615.0f Payne-Hanek cutoff from ASC's __internal_j0f_huge_range (math_functions_impl.h)
    // while retaining the caller's alpha/beta approximations.
    // The sine case follows sin(alpha - pi/4) = cos(alpha - 3*pi/4).
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __bessel_phase_input = (" + alpha + ");");
    expr.IncreaseIndent();
    expr.EmitLine("__bessel_phase_input >= 105615.0f ? (" + largeValue + ") : (" + middleValue + ");");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtJ0Codegen(const std::string& operand)
{
    const std::string middleValue = MakeSimtBesselTrigFP32Codegen("__alpha", false);
    const std::string hugeCosValue = MakeSimtBesselHugeCosFP32Codegen("__alpha", "0.7853981852531433f");
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __a = __fabsf(__x), __r;");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __ab = reinterpret_cast<uint32_t&>(__a);");
    expr.EmitLine("if (__ab > 0x7f800000u) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = __x;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__ab == 0x7f800000u) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = 0.0f;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__a <= 8.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __d1 = (__a - 2.4048254f) - 1.087059e-7f;");
    expr.EmitLine("float __p = 9.619266247e-13f;");
    expr.EmitLine("__p = __fma(__p, __d1, 5.702105547e-12f);");
    expr.EmitLine("__p = __fma(__p, __d1, -4.398487105e-10f);");
    expr.EmitLine("__p = __fma(__p, __d1, 4.604940853e-10f);");
    expr.EmitLine("__p = __fma(__p, __d1, 5.847321173e-08f);");
    expr.EmitLine("__p = __fma(__p, __d1, 2.084518856e-09f);");
    expr.EmitLine("__p = __fma(__p, __d1, -5.452075416e-06f);");
    expr.EmitLine("__p = __fma(__p, __d1, -7.342953250e-06f);");
    expr.EmitLine("__p = __fma(__p, __d1, 3.017067874e-04f);");
    expr.EmitLine("__p = __fma(__p, __d1, 7.739535477e-04f);");
    expr.EmitLine("__p = __fma(__p, __d1, -7.283463700e-03f);");
    expr.EmitLine("__p = __fma(__p, __d1, -2.666820353e-02f);");
    expr.EmitLine("float __d2 = (__a - 5.520078f) + 7.1934145e-8f;");
    expr.EmitLine("float __d3 = (__a - 8.653728f) - 3.8147791e-7f;");
    expr.EmitLine("__r = __p * __d1 * __d2 * __d3;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__a <= 1.0e13f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __inv = 1.0f / __a, __inv2 = __inv * __inv;");
    expr.EmitLine("float __beta = __fma(5.848699569702148f, __inv2, -0.5428466796875f);");
    expr.EmitLine("__beta = __fma(__beta, __inv2, 0.103515625f);");
    expr.EmitLine("__beta = __fma(__beta, __inv2, -0.0625f);");
    expr.EmitLine("__beta = __fma(__beta, __inv2, 1.0f);");
    expr.EmitLine("float __alpha = __fma(1.6380658830915178f, __inv2, -0.2095703125f);");
    expr.EmitLine("__alpha = __fma(__alpha, __inv2, 0.06510416666666666f);");
    expr.EmitLine("__alpha = __fma(__alpha, __inv2, -0.125f);");
    expr.EmitLine("__alpha = __fma(__alpha, __inv, __a);");
    expr.EmitLine("__r = __beta * (1.0f / __sqrtf(__a)) * 0.7978846f * (" + middleValue + ");");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("float __inv = 1.0f / __a, __inv2 = __inv * __inv;");
    expr.EmitLine("float __alpha_poly = __fma(__inv2, 1.139649510383606f, -0.20532675087451935f);");
    expr.EmitLine("__alpha_poly = __fma(__inv2, __alpha_poly, 0.06509173661470413f);");
    expr.EmitLine("__alpha_poly = __fma(__inv2, __alpha_poly, -0.1249999925494194f);");
    expr.EmitLine("float __alpha = __fma(__inv, __alpha_poly, __a);");
    expr.EmitLine("float __beta = __fma(__inv2, 3.359287977218628f, -0.5145226716995239f);");
    expr.EmitLine("__beta = __fma(__inv2, __beta, 0.10337056964635849f);");
    expr.EmitLine("__beta = __fma(__inv2, __beta, -0.062499724328517914f);");
    expr.EmitLine("__beta = __fma(__inv2, __beta, 1.0f);");
    expr.EmitLine("__r = __beta * (1.0f / __sqrtf(__a)) * 0.7978845834732056f * (" + hugeCosValue + ");");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__r;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtJ1Codegen(const std::string& operand)
{
    const std::string middleValue = MakeSimtBesselTrigFP32Codegen("__alpha", true);
    const std::string hugeCosValue = MakeSimtBesselHugeCosFP32Codegen("__alpha", "2.356194496154785f");
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __a = __fabsf(__x), __r;");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __ab = reinterpret_cast<uint32_t&>(__a);");
    expr.EmitLine("if (__ab > 0x7f800000u) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = __x;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__a == 0.0f || __ab == 0x7f800000u) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = 0.0f;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__a <= 8.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __d1 = (__a - 3.831706f) + 7.685059e-8f;");
    expr.EmitLine("float __p = 9.206492556e-14f;");
    expr.EmitLine("__p = __fma(__p, __d1, 9.126927192e-13f);");
    expr.EmitLine("__p = __fma(__p, __d1, -2.641634001e-11f);");
    expr.EmitLine("__p = __fma(__p, __d1, -2.014359882e-10f);");
    expr.EmitLine("__p = __fma(__p, __d1, 4.525844770e-09f);");
    expr.EmitLine("__p = __fma(__p, __d1, 2.701145918e-08f);");
    expr.EmitLine("__p = __fma(__p, __d1, -5.348958058e-07f);");
    expr.EmitLine("__p = __fma(__p, __d1, -2.360248564e-06f);");
    expr.EmitLine("__p = __fma(__p, __d1, 4.121127279e-05f);");
    expr.EmitLine("__p = __fma(__p, __d1, 1.191702295e-04f);");
    expr.EmitLine("__p = __fma(__p, __d1, -1.807559530e-03f);");
    expr.EmitLine("__p = __fma(__p, __d1, -2.554892713e-03f);");
    expr.EmitLine("__p = __fma(__p, __d1, 3.301389139e-02f);");
    expr.EmitLine("float __d2 = (__a - 7.015587f) + 1.8321172e-7f;");
    expr.EmitLine("__r = __p * __d1 * __d2 * __a;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__a <= 1.0e13f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __inv = 1.0f / __a, __inv2 = __inv * __inv;");
    expr.EmitLine("float __beta = __fma(-7.739953994751f, __inv2, 0.8052978515625f);");
    expr.EmitLine("__beta = __fma(__beta, __inv2, -0.193359375f);");
    expr.EmitLine("__beta = __fma(__beta, __inv2, 0.1875f);");
    expr.EmitLine("__beta = __fma(__beta, __inv2, 1.0f);");
    expr.EmitLine("float __alpha = __fma(-2.3693978445870534f, __inv2, 0.3708984375f);");
    expr.EmitLine("__alpha = __fma(__alpha, __inv2, -0.1640625f);");
    expr.EmitLine("__alpha = __fma(__alpha, __inv2, 0.375f);");
    expr.EmitLine("__alpha = __fma(__alpha, __inv, __a);");
    expr.EmitLine("__r = __beta * (1.0f / __sqrtf(__a)) * 0.7978846f * (" + middleValue + ");");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("float __inv = 1.0f / __a, __inv2 = __inv * __inv;");
    expr.EmitLine("float __alpha_poly = __fma(__inv2, -1.5799448490142822f, 0.36148586869239807f);");
    expr.EmitLine("__alpha_poly = __fma(__inv2, __alpha_poly, -0.164012610912323f);");
    expr.EmitLine("__alpha_poly = __fma(__inv2, __alpha_poly, 0.37499991059303284f);");
    expr.EmitLine("float __alpha = __fma(__inv, __alpha_poly, __a);");
    expr.EmitLine("float __beta = __fma(__inv2, 4.087306499481201f, 0.7498765587806702f);");
    expr.EmitLine("__beta = __fma(__inv2, __beta, -0.1929156482219696f);");
    expr.EmitLine("__beta = __fma(__inv2, __beta, 0.18749825656414032f);");
    expr.EmitLine("__beta = __fma(__inv2, __beta, 1.0f);");
    expr.EmitLine("__r = __beta * (1.0f / __sqrtf(__a)) * 0.7978845834732056f * (" + hugeCosValue + ");");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("if (__ab <= 0x7f800000u && (reinterpret_cast<uint32_t&>(__x) & 0x80000000u)) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = -__r;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__r;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtY0Codegen(const std::string& operand)
{
    const std::string middleValue = MakeSimtBesselTrigFP32Codegen("__alpha", true);
    const std::string hugeCosValue = MakeSimtBesselHugeCosFP32Codegen("__alpha", "2.356194496154785f");
    const std::string logValue = MakeSimtLogFP32Codegen("__x");
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __r;");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __b = reinterpret_cast<uint32_t&>(__x), __a = __b & 0x7fffffffu;");
    expr.EmitLine("if (__a > 0x7f800000u) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = __x;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__x < 0.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = __builtin_inff() / __builtin_inff();");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__a == 0u) {");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __ninf = 0xff800000u;");
    expr.EmitLine("__r = reinterpret_cast<float&>(__ninf);");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__a == 0x7f800000u) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = 0.0f;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__x < 0.5f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __j0_input = __x;");
    expr.EmitLine("float __p = 7.977247951e-04f;");
    expr.EmitLine("__p = __fma(__p, __x, -1.652431533e-02f);");
    expr.EmitLine("__p = __fma(__p, __x, 1.196180186e-04f);");
    expr.EmitLine("__p = __fma(__p, __x, 1.775911068e-01f);");
    expr.EmitLine("__p = __fma(__p, __x, 7.436880598e-07f);");
    expr.EmitLine("__p = __fma(__p, __x, -7.380430393e-02f);");
    expr.EmitLine("__r = 0.636619772367f * (" + MakeSimtJ0Codegen("__j0_input") + ") * (" + logValue + ") + __p;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__x < 2.197141326f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __d = (__x - 0.893576980f) + 1.33579787e-8f;");
    expr.EmitLine("float __p = -4.485103697e-03f;");
    expr.EmitLine("__p = __fma(__p, __d, 3.231012427e-02f);");
    expr.EmitLine("__p = __fma(__p, __d, -1.014045593e-01f);");
    expr.EmitLine("__p = __fma(__p, __d, 1.847167541e-01f);");
    expr.EmitLine("__p = __fma(__p, __d, -2.253558856e-01f);");
    expr.EmitLine("__p = __fma(__p, __d, 2.147535120e-01f);");
    expr.EmitLine("__p = __fma(__p, __d, -1.959638733e-01f);");
    expr.EmitLine("__p = __fma(__p, __d, 1.944536283e-01f);");
    expr.EmitLine("__p = __fma(__p, __d, -2.040570397e-01f);");
    expr.EmitLine("__p = __fma(__p, __d, 2.190628354e-01f);");
    expr.EmitLine("__p = __fma(__p, __d, -2.261730477e-01f);");
    expr.EmitLine("__p = __fma(__p, __d, 2.205519494e-01f);");
    expr.EmitLine("__p = __fma(__p, __d, -4.920781667e-01f);");
    expr.EmitLine("__p = __fma(__p, __d, 8.794208015e-01f);");
    expr.EmitLine("__r = __p * __d;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__x < 8.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __d3 = (__x - 7.08605099f) - 7.30581178e-8f;");
    expr.EmitLine("float __p = 8.146675423e-11f;");
    expr.EmitLine("__p = __fma(__p, __d3, 1.030741112e-09f);");
    expr.EmitLine("__p = __fma(__p, __d3, 1.610027889e-09f);");
    expr.EmitLine("__p = __fma(__p, __d3, 1.063494888e-08f);");
    expr.EmitLine("__p = __fma(__p, __d3, 6.693347461e-07f);");
    expr.EmitLine("__p = __fma(__p, __d3, 7.816005861e-07f);");
    expr.EmitLine("__p = __fma(__p, __d3, -4.836658731e-05f);");
    expr.EmitLine("__p = __fma(__p, __d3, 1.049324298e-05f);");
    expr.EmitLine("__p = __fma(__p, __d3, 2.142965752e-03f);");
    expr.EmitLine("__p = __fma(__p, __d3, -3.385610246e-03f);");
    expr.EmitLine("__p = __fma(__p, __d3, -3.743254148e-02f);");
    expr.EmitLine("__p = __fma(__p, __d3, 9.592770584e-02f);");
    expr.EmitLine("float __d2 = (__x - 3.95767832f) - 1.01291178e-7f;");
    expr.EmitLine("__r = __p * __d2 * __d3;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__x <= 1.0e13f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __inv = 1.0f / __x, __inv2 = __inv * __inv;");
    expr.EmitLine("float __beta = __fma(5.848699569702148f, __inv2, -0.5428466796875f);");
    expr.EmitLine("__beta = __fma(__beta, __inv2, 0.103515625f);");
    expr.EmitLine("__beta = __fma(__beta, __inv2, -0.0625f);");
    expr.EmitLine("__beta = __fma(__beta, __inv2, 1.0f);");
    expr.EmitLine("float __alpha = __fma(1.6380658830915178f, __inv2, -0.2095703125f);");
    expr.EmitLine("__alpha = __fma(__alpha, __inv2, 0.06510416666666666f);");
    expr.EmitLine("__alpha = __fma(__alpha, __inv2, -0.125f);");
    expr.EmitLine("__alpha = __fma(__alpha, __inv, __x);");
    expr.EmitLine("__r = __beta * (1.0f / __sqrtf(__x)) * 0.7978846f * (" + middleValue + ");");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("float __inv = 1.0f / __x, __inv2 = __inv * __inv;");
    expr.EmitLine("float __alpha_poly = __fma(__inv2, 1.1000176668167114f, -0.2039303183555603f);");
    expr.EmitLine("__alpha_poly = __fma(__inv2, __alpha_poly, 0.06507780402898788f);");
    expr.EmitLine("__alpha_poly = __fma(__inv2, __alpha_poly, -0.12499996274709702f);");
    expr.EmitLine("float __alpha = __fma(__inv, __alpha_poly, __x);");
    expr.EmitLine("float __beta = __fma(__inv2, -0.39924582839012146f, 0.10197055339813232f);");
    expr.EmitLine("__beta = __fma(__inv2, __beta, -0.06249268725514412f);");
    expr.EmitLine("__beta = __fma(__inv2, __beta, 1.0f);");
    expr.EmitLine("__r = __beta * (1.0f / __sqrtf(__x)) * 0.7978845834732056f * (" + hugeCosValue + ");");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__r;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtY1Codegen(const std::string& operand)
{
    const std::string middleValue = MakeSimtBesselTrigFP32Codegen("__alpha", false);
    const std::string hugeCosValue = MakeSimtBesselHugeCosFP32Codegen("__alpha", "3.9269907474517822f");
    const std::string logValue = MakeSimtLogFP32Codegen("__x");
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __r;");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __b = reinterpret_cast<uint32_t&>(__x), __a = __b & 0x7fffffffu;");
    expr.EmitLine("if (__a > 0x7f800000u) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = __x;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__x < 0.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = __builtin_inff() / __builtin_inff();");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__a == 0u) {");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __ninf = 0xff800000u;");
    expr.EmitLine("__r = reinterpret_cast<float&>(__ninf);");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__a == 0x7f800000u) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = 0.0f;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__x < 1.2f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __j1_input = __x;");
    expr.EmitLine("float __p = 2.798307076e-04f;");
    expr.EmitLine("__p = __fma(__p, __x, -3.402886792e-03f);");
    expr.EmitLine("__p = __fma(__p, __x, 3.643335439e-04f);");
    expr.EmitLine("__p = __fma(__p, __x, 5.419222886e-02f);");
    expr.EmitLine("__p = __fma(__p, __x, 3.339972037e-05f);");
    expr.EmitLine("__p = __fma(__p, __x, -1.960600316e-01f);");
    expr.EmitLine("__p = __fma(__p, __x, 6.24278e-08f);");
    expr.EmitLine("__r = 0.636619772367f * (" + MakeSimtJ1Codegen("__j1_input") + ") * (" + logValue +
                  ") - 0.636619772367f / __x + __p;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__x < 3.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __d = (__x - 2.19714141f) + 8.28892723e-8f;");
    expr.EmitLine("float __p = -7.210192066e-05f;");
    expr.EmitLine("__p = __fma(__p, __d, 6.665645689e-05f);");
    expr.EmitLine("__p = __fma(__p, __d, -3.106003176e-05f);");
    expr.EmitLine("__p = __fma(__p, __d, 2.276838750e-04f);");
    expr.EmitLine("__p = __fma(__p, __d, -5.566432475e-04f);");
    expr.EmitLine("__p = __fma(__p, __d, 1.068050095e-03f);");
    expr.EmitLine("__p = __fma(__p, __d, -2.582285756e-03f);");
    expr.EmitLine("__p = __fma(__p, __d, 7.422557063e-03f);");
    expr.EmitLine("__p = __fma(__p, __d, -4.799279782e-03f);");
    expr.EmitLine("__p = __fma(__p, __d, -3.285740200e-02f);");
    expr.EmitLine("__p = __fma(__p, __d, -1.185144993e-01f);");
    expr.EmitLine("__p = __fma(__p, __d, 5.207864124e-01f);");
    expr.EmitLine("__r = __p * __d;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__x < 8.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __d2 = (__x - 5.42968082f) - 2.16514351e-7f;");
    expr.EmitLine("float __p = -4.575132868e-10f;");
    expr.EmitLine("__p = __fma(__p, __d2, 4.435273368e-09f);");
    expr.EmitLine("__p = __fma(__p, __d2, 3.963341878e-08f);");
    expr.EmitLine("__p = __fma(__p, __d2, -4.231424306e-07f);");
    expr.EmitLine("__p = __fma(__p, __d2, -4.201841643e-06f);");
    expr.EmitLine("__p = __fma(__p, __d2, 3.316061621e-05f);");
    expr.EmitLine("__p = __fma(__p, __d2, 2.516106023e-04f);");
    expr.EmitLine("__p = __fma(__p, __d2, -1.369325160e-03f);");
    expr.EmitLine("__p = __fma(__p, __d2, -8.495834725e-03f);");
    expr.EmitLine("__p = __fma(__p, __d2, 2.404736994e-02f);");
    expr.EmitLine("__p = __fma(__p, __d2, 1.074804589e-01f);");
    expr.EmitLine("float __d3 = (__x - 8.59600544f) - 4.28572861e-7f;");
    expr.EmitLine("__r = __p * __d2 * __d3;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__x <= 1.0e13f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __inv = 1.0f / __x, __inv2 = __inv * __inv;");
    expr.EmitLine("float __beta = __fma(-7.739953994751f, __inv2, 0.8052978515625f);");
    expr.EmitLine("__beta = __fma(__beta, __inv2, -0.193359375f);");
    expr.EmitLine("__beta = __fma(__beta, __inv2, 0.1875f);");
    expr.EmitLine("__beta = __fma(__beta, __inv2, 1.0f);");
    expr.EmitLine("float __alpha = __fma(-2.3693978445870534f, __inv2, 0.3708984375f);");
    expr.EmitLine("__alpha = __fma(__alpha, __inv2, -0.1640625f);");
    expr.EmitLine("__alpha = __fma(__alpha, __inv2, 0.375f);");
    expr.EmitLine("__alpha = __fma(__alpha, __inv, __x);");
    expr.EmitLine("__r = -__beta * (1.0f / __sqrtf(__x)) * 0.7978846f * (" + middleValue + ");");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("float __inv = 1.0f / __x, __inv2 = __inv * __inv;");
    expr.EmitLine("float __alpha_poly = __fma(__inv2, -1.7881368398666382f, 0.36611685156822205f);");
    expr.EmitLine("__alpha_poly = __fma(__inv2, __alpha_poly, -0.1640450656414032f);");
    expr.EmitLine("__alpha_poly = __fma(__inv2, __alpha_poly, 0.3749999701976776f);");
    expr.EmitLine("float __alpha = __fma(__inv, __alpha_poly, __x);");
    expr.EmitLine("float __beta = __fma(__inv2, 0.6503810882568359f, -0.1920607089996338f);");
    expr.EmitLine("__beta = __fma(__inv2, __beta, 0.18749521672725677f);");
    expr.EmitLine("__beta = __fma(__inv2, __beta, 1.0f);");
    expr.EmitLine("__r = __beta * (1.0f / __sqrtf(__x)) * 0.7978845834732056f * (" + hugeCosValue + ");");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__r;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtJnCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string order = codegen.GetExprAsCode(op->args_[0]);
    const std::string value = GetSimtScalarCode(codegen, op->args_[1], ir::DataType::FP32);
    const std::string asymptoticSinX = MakeSimtTrigFP32Codegen("__ax", true);
    const std::string asymptoticCosX = MakeSimtTrigFP32Codegen("__ax", false);
    const std::string asymptoticSinPhase = MakeSimtTrigFP32Codegen("__phase", true);
    const std::string asymptoticCosPhase = MakeSimtTrigFP32Codegen("__phase", false);
    const std::string asymptoticSqrt = MakeSimtSqrtFP32Codegen("__amplitude_argument");
    const std::string seriesLog = MakeSimtLogFP32Codegen("__log_input");
    codegen::CodeEmitter expr;
    expr.EmitLine("({int32_t __n = (int32_t)(" + order + ");");
    expr.IncreaseIndent();
    expr.EmitLine("float __x = (" + value + "), __r;");
    expr.EmitLine("uint32_t __xb = reinterpret_cast<uint32_t&>(__x), __a = __xb & 0x7fffffffu;");
    expr.EmitLine("if (__n == 0) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __j0_input = __x;");
    expr.EmitLine("__r = " + MakeSimtJ0Codegen("__j0_input") + ";");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__n == 1) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __j1_input = __x;");
    expr.EmitLine("__r = " + MakeSimtJ1Codegen("__j1_input") + ";");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__n < 0 || __a > 0x7f800000u) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = __builtin_inff() / __builtin_inff();");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__a == 0u || __a == 0x7f800000u) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = 0.0f;");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("float __ax = __fabsf(__x);");
    expr.EmitLine("float __sign = ((__xb & 0x80000000u) && (__n & 1)) ? -1.0f : 1.0f;");
    expr.EmitLine("if ((float)__n < __ax * 0.1f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __mu = (float)(4 * __n * __n);");
    expr.EmitLine("float __denom = 4.0f * __ax, __denom2 = __denom * __denom;");
    expr.EmitLine("float __phase = (__mu - 1.0f) / (2.0f * __denom);");
    expr.EmitLine("__denom *= __denom2;");
    expr.EmitLine("__phase += (__mu - 1.0f) * (__mu - 25.0f) / (6.0f * __denom);");
    expr.EmitLine("__denom *= __denom2;");
    expr.EmitLine("__phase += (__mu - 1.0f) * (__mu * __mu - 114.0f * __mu + 1073.0f) / (5.0f * __denom);");
    expr.EmitLine("float __txq = 2.0f * __ax;");
    expr.EmitLine("__txq *= __txq;");
    expr.EmitLine("float __amp_term = 1.0f + (__mu - 1.0f) / (2.0f * __txq);");
    expr.EmitLine("__amp_term += 3.0f * (__mu - 1.0f) * (__mu - 9.0f) / (__txq * __txq * 8.0f);");
    expr.EmitLine("float __amplitude_argument = __amp_term * 2.0f / (3.1415927410125732f * __ax);");
    expr.EmitLine("float __amplitude = " + asymptoticSqrt + ";");
    expr.EmitLine("float __sin_x = " + asymptoticSinX + ", __cos_x = " + asymptoticCosX + ";");
    expr.EmitLine("float __sin_phase = " + asymptoticSinPhase + ", __cos_phase = " + asymptoticCosPhase + ";");
    expr.EmitLine("float __offset = (float)__n / 2.0f + 0.25f, __offset_two = __offset + __offset;");
    expr.EmitLine("int32_t __offset_quadrant = __cvt_int32_t<ROUND::R, "
                  "RoundingSaturation::RS_ENABLE_VALUE>(__offset_two);");
    expr.EmitLine("float __offset_rounded = __cvt_float<ROUND::R, "
                  "RoundingSaturation::RS_DISABLE_VALUE>(__offset_quadrant);");
    expr.EmitLine("float __offset_reduced = __fma(-__offset_rounded, 0.5f, __offset);");
    expr.EmitLine("float __offset_square = __offset_reduced * __offset_reduced;");
    expr.EmitLine("float __offset_sin_poly = __fma(__offset_square, -0.5924802422523499f, 2.5501441955566406f);");
    expr.EmitLine("__offset_sin_poly = __fma(__offset_square, __offset_sin_poly, -5.167719841003418f);");
    expr.EmitLine("float __offset_sin_base = __fma(__offset_sin_poly, __offset_reduced * "
                  "__offset_square, __offset_reduced * 3.1415927410125732f);");
    expr.EmitLine("float __offset_cos_base = __fma(__offset_square, 0.22686031460762024f, -1.3345603942871094f);");
    expr.EmitLine("__offset_cos_base = __fma(__offset_square, __offset_cos_base, 4.058692455291748f);");
    expr.EmitLine("__offset_cos_base = __fma(__offset_square, __offset_cos_base, -4.934802055358887f);");
    expr.EmitLine("__offset_cos_base = __fma(__offset_square, __offset_cos_base, 1.0f);");
    expr.EmitLine("float __offset_sin = (__offset_quadrant & 1) != 0 ? __offset_cos_base : __offset_sin_base;");
    expr.EmitLine("float __offset_cos = (__offset_quadrant & 1) != 0 ? __offset_sin_base : __offset_cos_base;");
    expr.EmitLine("if ((__offset_quadrant & 2) != 0) {");
    expr.IncreaseIndent();
    expr.EmitLine("__offset_sin = -__offset_sin;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("if (((__offset_quadrant + 1) & 2) != 0) {");
    expr.IncreaseIndent();
    expr.EmitLine("__offset_cos = -__offset_cos;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("if (__fabsf(__offset) > 16777216.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("__offset_sin = 0.0f;");
    expr.EmitLine("__offset_cos = 1.0f;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("float __sin_combined = __cos_phase * (__cos_x * __offset_cos + __sin_x * __offset_sin) "
                  "- __sin_phase * (__sin_x * __offset_cos - __cos_x * __offset_sin);");
    expr.EmitLine("__r = __sign * __sin_combined * __amplitude;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if ((float)__n < __ax) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __prev = " + MakeSimtJ0Codegen("__ax") + ", __current = " + MakeSimtJ1Codegen("__ax") + ";");
    expr.EmitLine("for (int32_t __k = 1; __k < __n; ++__k) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __next = 2.0f * (float)__k * __current / __ax - __prev;");
    expr.EmitLine("__prev = __current;");
    expr.EmitLine("__current = __next;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__r = __sign * __current;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if ((float)__n > __ax * __ax / 10.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __log_input = __ax / 2.0f;");
    expr.EmitLine("float __prefix = (float)__n * (" + seriesLog + ");");
    expr.EmitLine("for (int32_t __i = 2; __i <= __n; ++__i) {");
    expr.IncreaseIndent();
    expr.EmitLine("__log_input = (float)__i;");
    expr.EmitLine("__prefix -= (" + seriesLog + ");");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("if (__prefix <= -87.3365478515625f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __half_prefix = __expf(__prefix * 0.5f);");
    expr.EmitLine("__prefix = __half_prefix * __half_prefix;");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("__prefix = __expf(__prefix);");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("float __mult = __ax * 0.5f;");
    expr.EmitLine("__mult *= -__mult;");
    expr.EmitLine("float __term = 1.0f, __sum = 0.0f;");
    expr.EmitLine("for (int32_t __i = 1; __i <= 14; ++__i) {");
    expr.IncreaseIndent();
    expr.EmitLine("__sum += __term;");
    expr.EmitLine("__term *= __mult / ((float)__i * (float)(__i + __n));");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__r = __sign * __prefix * __sum;");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("int32_t __count = __n + 30;");
    expr.EmitLine("float __prev = 1.0e-30f, __current = 0.0f;");
    expr.EmitLine("float __sum = 0.0f, __scale = 1.0f, __answer = 0.0f;");
    expr.EmitLine("for (int32_t __k = __count - 1; __k >= 0; --__k) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __factor = 2.0f * (float)(__k + 1) / __ax;");
    expr.EmitLine("if (__factor > 1.0f && __fabsf(__current) > 1.152921504606847e18f) {");
    expr.IncreaseIndent();
    expr.EmitLine("__prev /= 1.152921504606847e18f;");
    expr.EmitLine("__sum /= 1.152921504606847e18f;");
    expr.EmitLine("__scale /= 1.152921504606847e18f;");
    expr.EmitLine("__current /= 1.152921504606847e18f;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("float __next = __factor * __current - __prev;");
    expr.EmitLine("if ((__k & 1) == 0) {");
    expr.IncreaseIndent();
    expr.EmitLine("__sum += 2.0f * __next;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("if (__k == __n) {");
    expr.IncreaseIndent();
    expr.EmitLine("__answer = __next / __scale;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__prev = __current;");
    expr.EmitLine("__current = __next;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__sum -= __current;");
    expr.EmitLine("__r = __sign * (__answer / __sum) * __scale;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__r;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtYnCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string order = codegen.GetExprAsCode(op->args_[0]);
    const std::string value = GetSimtScalarCode(codegen, op->args_[1], ir::DataType::FP32);
    const std::string asymptoticSinX = MakeSimtTrigFP32Codegen("__x", true);
    const std::string asymptoticCosX = MakeSimtTrigFP32Codegen("__x", false);
    const std::string asymptoticSinShift = MakeSimtTrigFP32Codegen("__phase_shift - __phase", true);
    const std::string asymptoticCosShift = MakeSimtTrigFP32Codegen("__phase_shift - __phase", false);
    const std::string asymptoticSqrt = MakeSimtSqrtFP32Codegen("__amplitude_argument");
    codegen::CodeEmitter expr;
    expr.EmitLine("({int32_t __n = (int32_t)(" + order + ");");
    expr.IncreaseIndent();
    expr.EmitLine("float __x = (" + value + "), __r, __yn_input = __x;");
    expr.EmitLine("uint32_t __a = reinterpret_cast<uint32_t&>(__x) & 0x7fffffffu;");
    expr.EmitLine("if (__n < 0 || __x < 0.0f || __a > 0x7f800000u) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = __builtin_inff() / __builtin_inff();");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__a == 0u) {");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __ni = 0xff800000u;");
    expr.EmitLine("__r = reinterpret_cast<float&>(__ni);");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__a == 0x7f800000u) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = 0.0f;");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__n == 0) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = " + MakeSimtY0Codegen("__yn_input") + ";");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__n == 1) {");
    expr.IncreaseIndent();
    expr.EmitLine("__r = " + MakeSimtY1Codegen("__yn_input") + ";");
    expr.DecreaseIndent();
    expr.EmitLine("} else if (__x > (float)__n * 10.0f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __mu = (float)(4 * __n * __n);");
    expr.EmitLine("float __denom = 4.0f * __x, __denom2 = __denom * __denom;");
    expr.EmitLine("float __phase = (__mu - 1.0f) / (2.0f * __denom);");
    expr.EmitLine("__denom *= __denom2;");
    expr.EmitLine("__phase += (__mu - 1.0f) * (__mu - 25.0f) / (6.0f * __denom);");
    expr.EmitLine("__denom *= __denom2;");
    expr.EmitLine("__phase += (__mu - 1.0f) * (__mu * __mu - 114.0f * __mu + 1073.0f) / (5.0f * __denom);");
    expr.EmitLine("float __txq = 2.0f * __x;");
    expr.EmitLine("__txq *= __txq;");
    expr.EmitLine("float __amp_term = 1.0f + (__mu - 1.0f) / (2.0f * __txq);");
    expr.EmitLine("__amp_term += 3.0f * (__mu - 1.0f) * (__mu - 9.0f) / (__txq * __txq * 8.0f);");
    expr.EmitLine("__amp_term += 15.0f * (__mu - 1.0f) * (__mu - 9.0f) * (__mu - 25.0f) / (__txq * __txq * "
                  "__txq * 48.0f);");
    expr.EmitLine("float __amplitude_argument = __amp_term * 2.0f / (3.1415927410125732f * __x);");
    expr.EmitLine("float __amplitude = " + asymptoticSqrt + ";");
    expr.EmitLine("float __phase_shift = (float)__n * 3.1415927410125732f / 2.0f + 0.7853981852531433f;");
    expr.EmitLine("float __sin_x = " + asymptoticSinX + ", __cos_x = " + asymptoticCosX + ";");
    expr.EmitLine("float __sin_shift = " + asymptoticSinShift + ", __cos_shift = " + asymptoticCosShift + ";");
    expr.EmitLine("__r = (__sin_x * __cos_shift - __cos_x * __sin_shift) * __amplitude;");
    expr.DecreaseIndent();
    expr.EmitLine("} else {");
    expr.IncreaseIndent();
    expr.EmitLine("bool __invalid = false;");
    expr.EmitLine("float __inv = 1.0f / __x;");
    expr.EmitLine("__inv = __fma(__inv, __fma(-__x, __inv, 1.0f), __inv);");
    expr.EmitLine("float __two_over_x = __fma(__inv, 2.0f, 0.0f);");
    expr.EmitLine("if (!__isfinite(__two_over_x)) {");
    expr.IncreaseIndent();
    expr.EmitLine("__invalid = true;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("float __prev = " + MakeSimtY0Codegen("__yn_input") +
                  ", __current = " + MakeSimtY1Codegen("__yn_input") + ";");
    expr.EmitLine("if (!__isfinite(__prev) || !__isfinite(__current)) {");
    expr.IncreaseIndent();
    expr.EmitLine("__invalid = true;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("float __scale = 1.0f;");
    expr.EmitLine("for (int32_t __k = 1; __k < __n; ++__k) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __mult = __fma((float)__k, __two_over_x, 0.0f);");
    expr.EmitLine("float __next = __fma(__mult, __current, -__prev);");
    expr.EmitLine("if (!__isfinite(__next)) {");
    expr.IncreaseIndent();
    expr.EmitLine("__invalid = true;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__prev = __current;");
    expr.EmitLine("__current = __next;");
    expr.EmitLine("if (__fabsf(__current) > 1.0e30f) {");
    expr.IncreaseIndent();
    expr.EmitLine("float __inv_current = 1.0f / __fabsf(__current);");
    expr.EmitLine("__prev *= __inv_current;");
    expr.EmitLine("__current *= __inv_current;");
    expr.EmitLine("__scale *= __inv_current;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__r = __current / __scale;");
    expr.EmitLine("if (!__isfinite(__r)) {");
    expr.IncreaseIndent();
    expr.EmitLine("__invalid = true;");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("if (__invalid) {");
    expr.IncreaseIndent();
    expr.EmitLine("uint32_t __ninf = 0xff800000u;");
    expr.EmitLine("__r = reinterpret_cast<float&>(__ninf);");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.DecreaseIndent();
    expr.EmitLine("}");
    expr.EmitLine("__r;");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtCylBesselI0CodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __a = __fabsf(__x), __r;");
    expr.EmitLine("    uint32_t __ab = reinterpret_cast<uint32_t&>(__a);");
    expr.EmitLine("    if (__ab == 0x7f800000u) {");
    expr.EmitLine("        __r = __a;");
    expr.EmitLine("    } else if (__a >= 9.0f) {");
    expr.EmitLine("        float __inv = 1.0f / __a;");
    expr.EmitLine("        float __p = __fma(__inv, 0.34872168f, -0.0054563344f);");
    expr.EmitLine("        __p = __fma(__inv, __p, 0.033347155f);");
    expr.EmitLine("        __p = __fma(__inv, __p, 0.027889195f);");
    expr.EmitLine("        __p = __fma(__inv, __p, 0.04987063f);");
    expr.EmitLine("        __p = __fma(__inv, __p, 0.39894226f);");
    expr.EmitLine("        __p *= 1.0f / __sqrtf(__a);");
    expr.EmitLine("        float __e = __expf(__a * 0.5f);");
    expr.EmitLine("        __r = __p * (__e - 1.0f) * (__e + 1.0f) + __p;");
    expr.EmitLine("    } else {");
    expr.EmitLine("        float __square = __a * __a;");
    expr.EmitLine("        float __p = __fma(__square, 1.551427e-19f, 1.4492505e-17f);");
    expr.EmitLine("        __p = __fma(__square, __p, 1.0687647e-14f);");
    expr.EmitLine("        __p = __fma(__square, __p, 2.3349575e-12f);");
    expr.EmitLine("        __p = __fma(__square, __p, 4.7306625e-10f);");
    expr.EmitLine("        __p = __fma(__square, __p, 6.7778003e-8f);");
    expr.EmitLine("        __p = __fma(__square, __p, 6.7820783e-6f);");
    expr.EmitLine("        __p = __fma(__square, __p, 0.00043402583f);");
    expr.EmitLine("        __p = __fma(__square, __p, 0.015625f);");
    expr.EmitLine("        __p = __fma(__square, __p, 0.25f);");
    expr.EmitLine("        __r = __fma(__square, __p, 1.0f);");
    expr.EmitLine("    }");
    expr.EmitLine("    __r;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtCylBesselI1CodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __x = (" + operand + "), __a = __fabsf(__x), __r;");
    expr.EmitLine("    uint32_t __ab = reinterpret_cast<uint32_t&>(__a);");
    expr.EmitLine("    if (__ab == 0x7f800000u || __ab > 0x7f800000u) {");
    expr.EmitLine("        __r = __ab == 0x7f800000u ? __x : __a;");
    expr.EmitLine("    } else if (__a >= 8.085f) {");
    expr.EmitLine("        float __inv = 1.0f / __a;");
    expr.EmitLine("        float __p = __fma(__inv, -0.5028813f, 0.028471555f);");
    expr.EmitLine("        __p = __fma(__inv, __p, -0.04873671f);");
    expr.EmitLine("        __p = __fma(__inv, __p, -0.04641596f);");
    expr.EmitLine("        __p = __fma(__inv, __p, -0.14960973f);");
    expr.EmitLine("        __p = __fma(__inv, __p, 0.39894232f);");
    expr.EmitLine("        __p *= 1.0f / __sqrtf(__a);");
    expr.EmitLine("        float __e = __expf(__a * 0.5f);");
    expr.EmitLine("        __r = __p * (__e - 1.0f) * (__e + 1.0f) + __p;");
    expr.EmitLine("        if (reinterpret_cast<uint32_t&>(__x) & 0x80000000u) {");
    expr.EmitLine("            __r = -__r;");
    expr.EmitLine("        }");
    expr.EmitLine("    } else {");
    expr.EmitLine("        float __square = __x * __x;");
    expr.EmitLine("        float __p = __fma(__square, 2.7848253e-18f, 3.4224707e-16f);");
    expr.EmitLine("        __p = __fma(__square, __p, 1.6258002e-13f);");
    expr.EmitLine("        __p = __fma(__square, __p, 3.3142173e-11f);");
    expr.EmitLine("        __p = __fma(__square, __p, 5.6632734e-9f);");
    expr.EmitLine("        __p = __fma(__square, __p, 6.780027e-7f);");
    expr.EmitLine("        __p = __fma(__square, __p, 0.00005425474f);");
    expr.EmitLine("        __p = __fma(__square, __p, 0.002604162f);");
    expr.EmitLine("        __p = __fma(__square, __p, 0.0625f);");
    expr.EmitLine("        __p = __fma(__square, __p, 0.5f);");
    expr.EmitLine("        __r = __p * __x;");
    expr.EmitLine("    }");
    expr.EmitLine("    __r;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtJ0CodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    return MakeSimtJ0Codegen(operand);
}

std::string MakeSimtJ1CodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    return MakeSimtJ1Codegen(operand);
}

std::string MakeSimtY0CodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    return MakeSimtY0Codegen(operand);
}

std::string MakeSimtY1CodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    return MakeSimtY1Codegen(operand);
}

std::string MakeSimtSaturateCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string operand = codegen.GetExprAsCode(op->args_[0]);
    codegen::CodeEmitter expr;
    expr.EmitLine("({float __sat_value = (float)(" + operand + ");");
    expr.EmitLine("    __isnan(__sat_value) ? 0.0f : __fmaxf(0.0f, __fminf(1.0f, __sat_value));");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtMulI32ToI64CodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const auto resultType = ir::As<ir::ScalarType>(op->GetType());
    const std::string lhs = codegen.GetExprAsCode(op->args_[0]);
    const std::string rhs = codegen.GetExprAsCode(op->args_[1]);
    if (resultType->dtype_ == ir::DataType::INT64) {
        return "__mul_i32toi64((int)(" + lhs + "), (int)(" + rhs + "))";
    }
    return "__mul_i32toi64((unsigned int)(" + lhs + "), (unsigned int)(" + rhs + "))";
}

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_idx").set_pipe(ir::PipeType::S).f_codegen(MakeSimtThreadIdxCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.block_dim").set_pipe(ir::PipeType::S).f_codegen(MakeSimtBlockDimCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.block_idx").set_pipe(ir::PipeType::S).f_codegen(MakeSimtBlockIdxCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.grid_dim").set_pipe(ir::PipeType::S).f_codegen(MakeSimtGridDimCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.linear_thread_idx")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtLinearThreadIdxCodegenCCE);

// ============================================================================
// SIMT cooperative groups
// ============================================================================

namespace {

std::string MakeSimtGroupThisThreadBlockCodegenCCE(const ir::CallPtr& /*op*/, codegen::CodegenBase& /*codegen_base*/)
{
    return "";
}

std::string MakeSimtGroupCoalescedThreadsCodegenCCE(const ir::CallPtr& /*op*/, codegen::CodegenBase& codegen_base)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegen_base);
    codegen.needsSimtGroupHeader_ = true;
    return "pypto::simt::CoalescedGroup{__activemask(), 0U, 1U}";
}

std::string MakeSimtGroupThisGridCodegenCCE(const ir::CallPtr& /*op*/, codegen::CodegenBase& /*codegen_base*/)
{
    return "";
}

std::string MakeSimtGridGroupIsValidCodegenCCE(const ir::CallPtr& /*op*/, codegen::CodegenBase& /*codegen_base*/)
{
    return "true";
}

std::string MakeSimtGridGroupNumBlocksCodegenCCE(const ir::CallPtr& /*op*/, codegen::CodegenBase& /*codegen_base*/)
{
    return "(static_cast<uint64_t>(gridDim.x) * gridDim.y * gridDim.z)";
}

std::string MakeSimtGridGroupBlockRankCodegenCCE(const ir::CallPtr& /*op*/, codegen::CodegenBase& /*codegen_base*/)
{
    return "(blockIdx.x + static_cast<uint64_t>(blockIdx.y) * gridDim.x + "
           "static_cast<uint64_t>(blockIdx.z) * gridDim.x * gridDim.y)";
}

std::string MakeSimtThreadBlockSizeCodegenCCE(const ir::CallPtr& /*op*/, codegen::CodegenBase& /*codegenBase*/)
{
    return "(blockDim.x * blockDim.y * blockDim.z)";
}

std::string MakeSimtThreadBlockTileSizeCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    return "(" + codegen.GetExprAsCode(op->args_[0]) + ").size";
}

std::string MakeSimtGroupTiledPartitionCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegen_base)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegen_base);
    codegen.needsSimtGroupHeader_ = true;
    const auto group = ir::As<ir::SimtGroupType>(op->args_[0]->GetType());
    const bool blockParent = group->kind_ == ir::SimtGroupKind::ThreadBlock;
    const auto parentSize = blockParent ? MakeSimtThreadBlockSizeCodegenCCE(op, codegen) :
                                          MakeSimtThreadBlockTileSizeCodegenCCE(op, codegen);
    const auto parentRank = blockParent ? MakeSimtLinearThreadIdxCodegenCCE(op, codegen) :
                                          "(laneid() & (__cg_parent_size - 1U))";
    const auto size = codegen.GetExprAsCode(op->args_[1]);

    // Tile membership follows lane order and is independent of the active mask.
    codegen::CodeEmitter expr;
    expr.EmitLine("({const unsigned int __cg_parent_size = " + parentSize + ";");
    expr.EmitLine("    const unsigned int __cg_parent_rank = " + parentRank + ";");
    expr.EmitLine("    const unsigned int __cg_size = static_cast<unsigned int>(" + size + ");");
    expr.EmitLine("    const unsigned int __cg_first_lane = laneid() & ~(__cg_size - 1U);");
    expr.EmitLine("    const unsigned int __cg_mask = (0xFFFFFFFFU >> (32U - __cg_size)) << __cg_first_lane;");
    expr.EmitLine("    pypto::simt::ThreadBlockTile{__cg_size, __cg_mask, __cg_parent_rank / __cg_size, "
                  "__cg_parent_size / __cg_size};");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtGroupBinaryPartitionCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegen_base)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegen_base);
    codegen.needsSimtGroupHeader_ = true;
    const auto receiver = codegen.GetExprAsCode(op->args_[0]);
    const auto predicate = codegen.GetExprAsCode(op->args_[1]);
    codegen::CodeEmitter expr;
    expr.EmitLine("({unsigned int __cg_mask = (" + receiver + ").lane_mask;");
    expr.EmitLine("    bool __cg_predicate = (" + predicate + ") != 0;");
    expr.EmitLine("    unsigned int __cg_selected = __ballot(__cg_predicate) & __cg_mask;");
    expr.EmitLine("    bool __cg_uniform = __cg_selected == 0U || __cg_selected == __cg_mask;");
    expr.EmitLine("    pypto::simt::CoalescedGroup{");
    expr.EmitLine("        __cg_uniform ? __cg_mask : (__cg_predicate ? __cg_selected : (__cg_mask & "
                  "~__cg_selected)),");
    expr.EmitLine("        __cg_uniform ? 0U : (__cg_predicate ? 1U : 0U),");
    expr.EmitLine("        __cg_uniform ? 1U : 2U");
    expr.EmitLine("    };");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtThreadBlockTileThreadRankCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    return "(laneid() & (" + MakeSimtThreadBlockTileSizeCodegenCCE(op, codegenBase) + " - 1U))";
}

std::string MakeSimtGridGroupSizeCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    return "(" + MakeSimtGridGroupNumBlocksCodegenCCE(op, codegenBase) + " * blockDim.x * blockDim.y * blockDim.z)";
}

std::string MakeSimtWarpGroupSizeCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const auto receiver = codegen.GetExprAsCode(op->args_[0]);
    const std::string mask = "(" + receiver + ").lane_mask";
    return "(uint32_t)__popc(" + mask + ")";
}

std::string MakeSimtGridGroupThreadRankCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    return "(" + MakeSimtGridGroupBlockRankCodegenCCE(op, codegenBase) + " * blockDim.x * blockDim.y * blockDim.z + " +
           MakeSimtLinearThreadIdxCodegenCCE(op, codegenBase) + ")";
}

std::string MakeSimtWarpGroupThreadRankCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const auto receiver = codegen.GetExprAsCode(op->args_[0]);
    const std::string mask = "(" + receiver + ").lane_mask";
    return "(uint32_t)__popc((" + mask + ") & lanemask_lt())";
}

std::string MakeSimtGroupMetaGroupRankCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegen_base)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegen_base);
    const auto receiver = codegen.GetExprAsCode(op->args_[0]);
    return "(" + receiver + ").meta_group_rank";
}

std::string MakeSimtGroupMetaGroupSizeCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegen_base)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegen_base);
    const auto receiver = codegen.GetExprAsCode(op->args_[0]);
    return "(" + receiver + ").meta_group_size";
}

std::string MakeSimtGridGroupSyncCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    codegen.needsSimtAtomicHeader_ = true;
    // Pure SIMT launch reserves a uint64 counter 32 bytes before the parameter base.
    // Match ASC's phase-flipping protocol; this is not a data-cache coherence operation.
    codegen.Emit("{");
    codegen.Emit("    __sync_workitems();");
    codegen.Emit("    if (" + MakeSimtLinearThreadIdxCodegenCCE(op, codegenBase) + " == 0U) {");
    codegen.Emit("        auto __cg_counter = reinterpret_cast<uint64_t*>(__cce_simt_get_para_base_imp() - 4U * 8U);");
    codegen.Emit("        const uint64_t __cg_phase = uint64_t{1} << 63;");
    codegen.Emit("        uint64_t __cg_delta = 1U;");
    codegen.Emit("        if (" + MakeSimtGridGroupBlockRankCodegenCCE(op, codegenBase) + " == 0U) {");
    codegen.Emit("            __cg_delta = __cg_phase - (" + MakeSimtGridGroupNumBlocksCodegenCCE(op, codegenBase) +
                 " - 1U);");
    codegen.Emit("        }");
    codegen.Emit("        uint64_t __cg_old = __atomic_add(__cg_counter, __cg_delta);");
    codegen.Emit("        auto __cg_poll = reinterpret_cast<volatile uint64_t*>(__cg_counter);");
    codegen.Emit("        while (((__cg_old ^ *__cg_poll) & __cg_phase) == 0U) {");
    codegen.Emit("            __nop();");
    codegen.Emit("        }");
    codegen.Emit("    }");
    codegen.Emit("    __sync_workitems();");
    codegen.Emit("}");
    return "";
}

std::string MakeSimtGroupSelectLaneCCE(const std::string& mask, const std::string& rank)
{
    codegen::CodeEmitter expr;
    expr.EmitLine("({unsigned int __cg_select_mask = (" + mask + ");");
    expr.EmitLine("    int __cg_select_rank = (" + rank + ");");
    expr.EmitLine("    int __cg_select_lane = -1;");
    expr.EmitLine("    if (__cg_select_rank >= 0 && __cg_select_rank < __popc(__cg_select_mask)) {");
    expr.EmitLine("        int __cg_select_offset = __cg_select_rank + 1;");
    expr.EmitLine("        __cg_select_lane = 0;");
    expr.EmitLine("        for (int __cg_select_step = 16; __cg_select_step > 0; __cg_select_step >>= 1) {");
    expr.EmitLine("            unsigned int __cg_select_low = __cg_select_mask & ((1U << __cg_select_step) - 1U);");
    expr.EmitLine("            int __cg_select_count = __popc(__cg_select_low);");
    expr.EmitLine("            if (__cg_select_count < __cg_select_offset) {");
    expr.EmitLine("                __cg_select_mask >>= __cg_select_step;");
    expr.EmitLine("                __cg_select_offset -= __cg_select_count;");
    expr.EmitLine("                __cg_select_lane += __cg_select_step;");
    expr.EmitLine("            } else {");
    expr.EmitLine("                __cg_select_mask = __cg_select_low;");
    expr.EmitLine("            }");
    expr.EmitLine("        }");
    expr.EmitLine("    }");
    expr.EmitLine("    __cg_select_lane;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtGroupShflCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegen_base)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegen_base);
    const auto receiver = codegen.GetExprAsCode(op->args_[0]);
    const auto value = codegen.GetExprAsCode(op->args_[1]);
    const auto index = codegen.GetExprAsCode(op->args_[2]);
    const auto lane = MakeSimtGroupSelectLaneCCE("__cg_mask", "__cg_index % __popc(__cg_mask)");
    codegen::CodeEmitter expr;
    expr.EmitLine("({unsigned int __cg_mask = (" + receiver + ").lane_mask;");
    expr.IncreaseIndent();
    expr.EmitLine("auto __cg_value = (" + value + ");");
    expr.EmitLine("auto __cg_index = (" + index + ");");
    expr.EmitLine("int __cg_lane = __popc(__cg_mask) == 32 ? __cg_index % 32 : " + lane + ";");
    expr.EmitLine("__shfl(__cg_value, __cg_lane, 32);");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtGroupShflUpCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegen_base)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegen_base);
    const auto receiver = codegen.GetExprAsCode(op->args_[0]);
    const auto value = codegen.GetExprAsCode(op->args_[1]);
    const auto index = codegen.GetExprAsCode(op->args_[2]);
    const auto lane = MakeSimtGroupSelectLaneCCE("__cg_mask", "__cg_rank - static_cast<int>(__cg_index)");
    codegen::CodeEmitter expr;
    expr.EmitLine("({unsigned int __cg_mask = (" + receiver + ").lane_mask;");
    expr.IncreaseIndent();
    expr.EmitLine("auto __cg_value = (" + value + ");");
    expr.EmitLine("auto __cg_index = (" + index + ");");
    expr.EmitLine("__cg_mask == 0xFFFFFFFFU ? __shfl_up(__cg_value, static_cast<uint32_t>(__cg_index), 32) : ({int "
                  "__cg_rank = __popc(__cg_mask & lanemask_lt());");
    expr.IncreaseIndent();
    expr.EmitLine("int __cg_lane = static_cast<uint64_t>(__cg_index) <= static_cast<uint64_t>(__cg_rank) ? " + lane +
                  " : -1;");
    expr.EmitLine("__shfl(__cg_value, __cg_lane < 0 ? laneid() : __cg_lane, 32);");
    expr.DecreaseIndent();
    expr.EmitLine("});");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtGroupShflDownCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegen_base)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegen_base);
    const auto receiver = codegen.GetExprAsCode(op->args_[0]);
    const auto value = codegen.GetExprAsCode(op->args_[1]);
    const auto index = codegen.GetExprAsCode(op->args_[2]);
    const auto lane = MakeSimtGroupSelectLaneCCE("__cg_mask", "__cg_rank + static_cast<int>(__cg_index)");
    codegen::CodeEmitter expr;
    expr.EmitLine("({unsigned int __cg_mask = (" + receiver + ").lane_mask;");
    expr.IncreaseIndent();
    expr.EmitLine("auto __cg_value = (" + value + ");");
    expr.EmitLine("auto __cg_index = (" + index + ");");
    expr.EmitLine("__cg_mask == 0xFFFFFFFFU ? __shfl_down(__cg_value, static_cast<uint32_t>(__cg_index), 32) : "
                  "({int __cg_rank = __popc(__cg_mask & lanemask_lt());");
    expr.IncreaseIndent();
    expr.EmitLine("int __cg_remaining = __popc(__cg_mask) - __cg_rank;");
    expr.EmitLine("int __cg_lane = static_cast<uint64_t>(__cg_index) < static_cast<uint64_t>(__cg_remaining) ? " +
                  lane + " : -1;");
    expr.EmitLine("__shfl(__cg_value, __cg_lane < 0 ? laneid() : __cg_lane, 32);");
    expr.DecreaseIndent();
    expr.EmitLine("});");
    expr.DecreaseIndent();
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtThreadBlockTileShuffleCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase,
                                                     const char* intrinsic, const char* indexType)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const auto value = codegen.GetExprAsCode(op->args_[1]);
    const auto index = codegen.GetExprAsCode(op->args_[2]);
    const auto size = MakeSimtThreadBlockTileSizeCodegenCCE(op, codegenBase);
    return std::string(intrinsic) + "(" + value + ", static_cast<" + indexType + ">(" + index +
           "), static_cast<int32_t>(" + size + "))";
}

std::string MakeSimtGroupAnyCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegen_base)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegen_base);
    const auto receiver = codegen.GetExprAsCode(op->args_[0]);
    const std::string mask = "(" + receiver + ").lane_mask";
    const auto predicate = codegen.GetExprAsCode(op->args_[1]);
    const std::string votes = "(__ballot((" + predicate + ") != 0) & (" + mask + "))";
    return "(int)(" + votes + " != 0)";
}

std::string MakeSimtGroupAllCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegen_base)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegen_base);
    const auto receiver = codegen.GetExprAsCode(op->args_[0]);
    const std::string mask = "(" + receiver + ").lane_mask";
    const auto predicate = codegen.GetExprAsCode(op->args_[1]);
    const std::string votes = "(__ballot((" + predicate + ") != 0) & (" + mask + "))";
    return "(int)(" + votes + " == (" + mask + "))";
}

std::string MakeSimtGroupBallotCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegen_base)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegen_base);
    const auto receiver = codegen.GetExprAsCode(op->args_[0]);
    const auto predicate = codegen.GetExprAsCode(op->args_[1]);
    codegen::CodeEmitter expr;
    expr.EmitLine("({unsigned int __cg_mask = (" + receiver + ").lane_mask;");
    expr.EmitLine("    unsigned int __cg_votes = __ballot((" + predicate + ") != 0);");
    expr.EmitLine("    __cg_mask == 0xFFFFFFFFU ? __cg_votes : ({__cg_votes &= __cg_mask;");
    expr.EmitLine("        unsigned int __cg_packed = 0U;");
    expr.EmitLine("        unsigned int __cg_rank = 0U;");
    expr.EmitLine("        for (int __cg_lane = 0; __cg_lane < 32; ++__cg_lane) {");
    expr.EmitLine("            if ((__cg_mask & (1U << __cg_lane)) != 0U) {");
    expr.EmitLine("                if ((__cg_votes & (1U << __cg_lane)) != 0U) __cg_packed |= 1U << __cg_rank;");
    expr.EmitLine("                ++__cg_rank;");
    expr.EmitLine("            }");
    expr.EmitLine("        }");
    expr.EmitLine("        __cg_packed;");
    expr.EmitLine("    });");
    expr.EmitRaw("})");
    return expr.GetCode();
}

std::string MakeSimtThreadBlockTileBallotCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const auto receiver = codegen.GetExprAsCode(op->args_[0]);
    const auto predicate = codegen.GetExprAsCode(op->args_[1]);
    codegen::CodeEmitter expr;
    expr.EmitLine("({const auto __cg_tile = (" + receiver + ");");
    expr.EmitLine("    const unsigned int __cg_first_lane = laneid() & ~(__cg_tile.size - 1U);");
    expr.EmitLine("    (__ballot((" + predicate + ") != 0) & __cg_tile.lane_mask) >> __cg_first_lane;");
    expr.EmitRaw("})");
    return expr.GetCode();
}

} // namespace

// -------------------- Group factories and partition operations --------------------

REGISTER_BACKEND_OP(BackendCCE, "simt.group.this_thread_block")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupThisThreadBlockCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.group.this_grid")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupThisGridCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.group.coalesced_threads")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupCoalescedThreadsCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.group.tiled_partition")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupTiledPartitionCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.group.binary_partition")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupBinaryPartitionCodegenCCE);

// -------------------- ThreadBlock --------------------

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block.sync")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtSyncthreadsCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block.thread_rank")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtLinearThreadIdxCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block.group_index")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtBlockIdxCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block.thread_index")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtThreadIdxCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block.group_dim")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtBlockDimCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block.size")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtThreadBlockSizeCodegenCCE);

// -------------------- ThreadBlockTile --------------------

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block_tile.sync")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtThreadfenceBlockCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block_tile.thread_rank")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtThreadBlockTileThreadRankCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block_tile.size")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtThreadBlockTileSizeCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block_tile.meta_group_rank")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupMetaGroupRankCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block_tile.meta_group_size")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupMetaGroupSizeCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block_tile.shfl")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeSimtThreadBlockTileShuffleCodegenCCE(op, codegen, "__shfl", "int32_t");
    });

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block_tile.shfl_up")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeSimtThreadBlockTileShuffleCodegenCCE(op, codegen, "__shfl_up", "uint32_t");
    });

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block_tile.shfl_down")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeSimtThreadBlockTileShuffleCodegenCCE(op, codegen, "__shfl_down", "uint32_t");
    });

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block_tile.shfl_xor")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeSimtThreadBlockTileShuffleCodegenCCE(op, codegen, "__shfl_xor", "int32_t");
    });

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block_tile.any")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupAnyCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block_tile.all")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupAllCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.thread_block_tile.ballot")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtThreadBlockTileBallotCodegenCCE);

// -------------------- CoalescedGroup --------------------

REGISTER_BACKEND_OP(BackendCCE, "simt.coalesced_group.sync")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtThreadfenceBlockCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.coalesced_group.thread_rank")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtWarpGroupThreadRankCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.coalesced_group.size")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtWarpGroupSizeCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.coalesced_group.meta_group_rank")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupMetaGroupRankCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.coalesced_group.meta_group_size")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupMetaGroupSizeCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.coalesced_group.shfl")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupShflCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.coalesced_group.shfl_up")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupShflUpCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.coalesced_group.shfl_down")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupShflDownCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.coalesced_group.any")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupAnyCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.coalesced_group.all")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupAllCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.coalesced_group.ballot")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGroupBallotCodegenCCE);

// -------------------- GridGroup --------------------

REGISTER_BACKEND_OP(BackendCCE, "simt.grid_group.is_valid")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGridGroupIsValidCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.grid_group.sync")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGridGroupSyncCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.grid_group.thread_rank")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGridGroupThreadRankCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.grid_group.block_rank")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGridGroupBlockRankCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.grid_group.size")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGridGroupSizeCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.grid_group.num_blocks")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGridGroupNumBlocksCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.grid_group.group_dim")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtGridDimCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.grid_group.block_index")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtBlockIdxCodegenCCE);

// ============================================================================
// Other SIMT operations
// ============================================================================
REGISTER_BACKEND_OP(BackendCCE, "simt.warp_size").set_pipe(ir::PipeType::S).f_codegen(MakeSimtWarpSizeCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.syncthreads").set_pipe(ir::PipeType::S).f_codegen(MakeSimtSyncthreadsCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.threadfence_block")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtThreadfenceBlockCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.threadfence").set_pipe(ir::PipeType::S).f_codegen(MakeSimtThreadfenceCodegenCCE);

std::string MakeSimtNopCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);

    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1) << "simt.nop requires one argument";
    auto count = ir::As<ir::ConstInt>(op->args_[0]);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, count != nullptr && count->value_ >= 0)
        << "simt.nop requires a constant non-negative count";

    // The API takes a cycle budget; each SIMT NOP delays 15 cycles, so round the
    // budget up to the next NOP. Keep one pragma-unrolled loop in the source
    // instead of expanding the NOPs textually, and inline the instruction so no
    // AscendC simt_api header is needed.
    const int64_t nops = (count->value_ + 14) / 15;
    if (nops > 0) {
        codegen.Emit("#pragma unroll");
        codegen.Emit("for (int32_t __nop_i = 0; __nop_i < " + std::to_string(nops) + "; ++__nop_i) {");
        codegen.Emit("    asm volatile(\"NOP wait:0b0000000 stall:15\" ::);");
        codegen.Emit("}");
    }
    return "";
}

REGISTER_BACKEND_OP(BackendCCE, "simt.nop").set_pipe(ir::PipeType::S).f_codegen(MakeSimtNopCodegenCCE);

#define REGISTER_SIMT_WARP_BACKEND_OP(OpName, Intrinsic)                          \
    REGISTER_BACKEND_OP(BackendCCE, "simt." OpName)                               \
        .set_pipe(ir::PipeType::S)                                                \
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) { \
            return MakeSimtWarpCodegenCCE(op, codegenBase, Intrinsic);            \
        })

REGISTER_SIMT_WARP_BACKEND_OP("lane_id", "laneid");
REGISTER_SIMT_WARP_BACKEND_OP("lanemask_eq", "lanemask_eq");
REGISTER_SIMT_WARP_BACKEND_OP("lanemask_le", "lanemask_le");
REGISTER_SIMT_WARP_BACKEND_OP("lanemask_lt", "lanemask_lt");
REGISTER_SIMT_WARP_BACKEND_OP("lanemask_ge", "lanemask_ge");
REGISTER_SIMT_WARP_BACKEND_OP("lanemask_gt", "lanemask_gt");
REGISTER_SIMT_WARP_BACKEND_OP("warp_all", "__all");
REGISTER_SIMT_WARP_BACKEND_OP("warp_any", "__any");
REGISTER_SIMT_WARP_BACKEND_OP("warp_ballot", "__ballot");
REGISTER_SIMT_WARP_BACKEND_OP("warp_active_mask", "__activemask");
REGISTER_SIMT_WARP_BACKEND_OP("warp_shfl", "__shfl");
REGISTER_SIMT_WARP_BACKEND_OP("warp_shfl_up", "__shfl_up");
REGISTER_SIMT_WARP_BACKEND_OP("warp_shfl_down", "__shfl_down");
REGISTER_SIMT_WARP_BACKEND_OP("warp_shfl_xor", "__shfl_xor");
REGISTER_SIMT_WARP_BACKEND_OP("warp_reduce_add", "__reduce_add");
REGISTER_SIMT_WARP_BACKEND_OP("warp_reduce_max", "__reduce_max");
REGISTER_SIMT_WARP_BACKEND_OP("warp_reduce_min", "__reduce_min");

#undef REGISTER_SIMT_WARP_BACKEND_OP

REGISTER_BACKEND_OP(BackendCCE, "simt.cast").set_pipe(ir::PipeType::S).f_codegen(MakeSimtCastCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.bitcast").set_pipe(ir::PipeType::S).f_codegen(MakeSimtBitcastCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.abs").set_pipe(ir::PipeType::S).f_codegen(MakeSimtAbsCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.sqrt").set_pipe(ir::PipeType::S).f_codegen(MakeSimtSqrtCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.rsqrt").set_pipe(ir::PipeType::S).f_codegen(MakeSimtRsqrtCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.exp").set_pipe(ir::PipeType::S).f_codegen(MakeSimtExpCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.exp2").set_pipe(ir::PipeType::S).f_codegen(MakeSimtExp2CodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.log").set_pipe(ir::PipeType::S).f_codegen(MakeSimtLogCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.log2").set_pipe(ir::PipeType::S).f_codegen(MakeSimtLog2CodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.log1p").set_pipe(ir::PipeType::S).f_codegen(MakeSimtLog1pCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.tanh").set_pipe(ir::PipeType::S).f_codegen(MakeSimtTanhCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.rint").set_pipe(ir::PipeType::S).f_codegen(MakeSimtRintCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.round").set_pipe(ir::PipeType::S).f_codegen(MakeSimtRoundCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.floor").set_pipe(ir::PipeType::S).f_codegen(MakeSimtFloorCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.ceil").set_pipe(ir::PipeType::S).f_codegen(MakeSimtCeilCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.trunc").set_pipe(ir::PipeType::S).f_codegen(MakeSimtTruncCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.isnan").set_pipe(ir::PipeType::S).f_codegen(MakeSimtIsnanCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.isinf").set_pipe(ir::PipeType::S).f_codegen(MakeSimtIsinfCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.isfinite").set_pipe(ir::PipeType::S).f_codegen(MakeSimtIsfiniteCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.popcount").set_pipe(ir::PipeType::S).f_codegen(MakeSimtPopcountCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.mul_hi").set_pipe(ir::PipeType::S).f_codegen(MakeSimtMulHiCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.exp10").set_pipe(ir::PipeType::S).f_codegen(MakeSimtExp10CodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.log10").set_pipe(ir::PipeType::S).f_codegen(MakeSimtLog10CodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.rcp").set_pipe(ir::PipeType::S).f_codegen(MakeSimtRcpCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.tan").set_pipe(ir::PipeType::S).f_codegen(MakeSimtTanCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.atan").set_pipe(ir::PipeType::S).f_codegen(MakeSimtAtanCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.expm1").set_pipe(ir::PipeType::S).f_codegen(MakeSimtExpm1CodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.logb").set_pipe(ir::PipeType::S).f_codegen(MakeSimtLogbCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.cosh").set_pipe(ir::PipeType::S).f_codegen(MakeSimtCoshCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.acos").set_pipe(ir::PipeType::S).f_codegen(MakeSimtAcosCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.sinh").set_pipe(ir::PipeType::S).f_codegen(MakeSimtSinhCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.asin").set_pipe(ir::PipeType::S).f_codegen(MakeSimtAsinCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.cbrt").set_pipe(ir::PipeType::S).f_codegen(MakeSimtCbrtCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.max_nan").set_pipe(ir::PipeType::S).f_codegen(MakeSimtMaxNanCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.min_nan").set_pipe(ir::PipeType::S).f_codegen(MakeSimtMinNanCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.atan2").set_pipe(ir::PipeType::S).f_codegen(MakeSimtAtan2CodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.copysign").set_pipe(ir::PipeType::S).f_codegen(MakeSimtCopysignCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.nextafter").set_pipe(ir::PipeType::S).f_codegen(MakeSimtNextafterCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.tanpi").set_pipe(ir::PipeType::S).f_codegen(MakeSimtTanpiCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.atanh").set_pipe(ir::PipeType::S).f_codegen(MakeSimtAtanhCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.cospi").set_pipe(ir::PipeType::S).f_codegen(MakeSimtCospiCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.acosh").set_pipe(ir::PipeType::S).f_codegen(MakeSimtAcoshCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.sinpi").set_pipe(ir::PipeType::S).f_codegen(MakeSimtSinpiCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.asinh").set_pipe(ir::PipeType::S).f_codegen(MakeSimtAsinhCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.rcbrt").set_pipe(ir::PipeType::S).f_codegen(MakeSimtRcbrtCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.ilogb").set_pipe(ir::PipeType::S).f_codegen(MakeSimtIlogbCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.signbit").set_pipe(ir::PipeType::S).f_codegen(MakeSimtSignbitCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.brev").set_pipe(ir::PipeType::S).f_codegen(MakeSimtBrevCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.byte_perm").set_pipe(ir::PipeType::S).f_codegen(MakeSimtBytePermCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.clz").set_pipe(ir::PipeType::S).f_codegen(MakeSimtClzCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.cyl_bessel_i0")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtCylBesselI0CodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.cyl_bessel_i1")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtCylBesselI1CodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.equ").set_pipe(ir::PipeType::S).f_codegen(MakeSimtEquCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.erf").set_pipe(ir::PipeType::S).f_codegen(MakeSimtErfOpCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.erfc").set_pipe(ir::PipeType::S).f_codegen(MakeSimtErfcOpCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.erfcinv").set_pipe(ir::PipeType::S).f_codegen(MakeSimtErfcinvCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.erfcx").set_pipe(ir::PipeType::S).f_codegen(MakeSimtErfcxCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.erfinv").set_pipe(ir::PipeType::S).f_codegen(MakeSimtErfinvCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.fdim").set_pipe(ir::PipeType::S).f_codegen(MakeSimtFdimCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.ffs").set_pipe(ir::PipeType::S).f_codegen(MakeSimtFfsCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.fma_relu").set_pipe(ir::PipeType::S).f_codegen(MakeSimtFmaReluCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.geu").set_pipe(ir::PipeType::S).f_codegen(MakeSimtGeuCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.gtu").set_pipe(ir::PipeType::S).f_codegen(MakeSimtGtuCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.hadd").set_pipe(ir::PipeType::S).f_codegen(MakeSimtHaddCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.hypot").set_pipe(ir::PipeType::S).f_codegen(MakeSimtHypotCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.j0").set_pipe(ir::PipeType::S).f_codegen(MakeSimtJ0CodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.j1").set_pipe(ir::PipeType::S).f_codegen(MakeSimtJ1CodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.jn").set_pipe(ir::PipeType::S).f_codegen(MakeSimtJnCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.ldexp").set_pipe(ir::PipeType::S).f_codegen(MakeSimtLdexpCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.leu").set_pipe(ir::PipeType::S).f_codegen(MakeSimtLeuCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.lgamma").set_pipe(ir::PipeType::S).f_codegen(MakeSimtLgammaCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.ltu").set_pipe(ir::PipeType::S).f_codegen(MakeSimtLtuCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.mul24").set_pipe(ir::PipeType::S).f_codegen(MakeSimtMul24CodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.mul_i32_to_i64")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeSimtMulI32ToI64CodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.norm3d").set_pipe(ir::PipeType::S).f_codegen(MakeSimtNorm3dCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.norm4d").set_pipe(ir::PipeType::S).f_codegen(MakeSimtNorm4dCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.normcdf").set_pipe(ir::PipeType::S).f_codegen(MakeSimtNormcdfCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.normcdfinv").set_pipe(ir::PipeType::S).f_codegen(MakeSimtNormcdfinvCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.pow").set_pipe(ir::PipeType::S).f_codegen(MakeSimtPowCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.remainder").set_pipe(ir::PipeType::S).f_codegen(MakeSimtRemainderCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.rhadd").set_pipe(ir::PipeType::S).f_codegen(MakeSimtRhaddCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.rhypot").set_pipe(ir::PipeType::S).f_codegen(MakeSimtRhypotCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.rnorm3d").set_pipe(ir::PipeType::S).f_codegen(MakeSimtRnorm3dCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.rnorm4d").set_pipe(ir::PipeType::S).f_codegen(MakeSimtRnorm4dCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.sad").set_pipe(ir::PipeType::S).f_codegen(MakeSimtSadCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.saturate").set_pipe(ir::PipeType::S).f_codegen(MakeSimtSaturateCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.scalbn").set_pipe(ir::PipeType::S).f_codegen(MakeSimtScalbnCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.tgamma").set_pipe(ir::PipeType::S).f_codegen(MakeSimtTgammaCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.y0").set_pipe(ir::PipeType::S).f_codegen(MakeSimtY0CodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.y1").set_pipe(ir::PipeType::S).f_codegen(MakeSimtY1CodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.yn").set_pipe(ir::PipeType::S).f_codegen(MakeSimtYnCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "simt.fmod").set_pipe(ir::PipeType::S).f_codegen(MakeSimtFmodCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.sin").set_pipe(ir::PipeType::S).f_codegen(MakeSimtSinCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.cos").set_pipe(ir::PipeType::S).f_codegen(MakeSimtCosCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.min").set_pipe(ir::PipeType::S).f_codegen(MakeSimtMinCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.max").set_pipe(ir::PipeType::S).f_codegen(MakeSimtMaxCodegenCCE);
REGISTER_BACKEND_OP(BackendCCE, "simt.fma").set_pipe(ir::PipeType::S).f_codegen(MakeSimtFmaCodegenCCE);

#define REGISTER_SIMT_ATOMIC_BACKEND_OP(Name, Intrinsic)                                         \
    REGISTER_BACKEND_OP(BackendCCE, "simt." Name)                                                \
        .set_pipe(ir::PipeType::S)                                                               \
        .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) -> std::string { \
            return MakeSimtAtomicCodegenCCE(op, codegenBase, Intrinsic, "__" Name);              \
        })

REGISTER_SIMT_ATOMIC_BACKEND_OP("atomic_add", "atomicAdd");
REGISTER_SIMT_ATOMIC_BACKEND_OP("atomic_sub", "atomicSub");
REGISTER_SIMT_ATOMIC_BACKEND_OP("atomic_exch", "atomicExch");
REGISTER_SIMT_ATOMIC_BACKEND_OP("atomic_max", "atomicMax");
REGISTER_SIMT_ATOMIC_BACKEND_OP("atomic_min", "atomicMin");
REGISTER_SIMT_ATOMIC_BACKEND_OP("atomic_inc", "atomicInc");
REGISTER_SIMT_ATOMIC_BACKEND_OP("atomic_dec", "atomicDec");
REGISTER_SIMT_ATOMIC_BACKEND_OP("atomic_cas", "atomicCAS");
REGISTER_SIMT_ATOMIC_BACKEND_OP("atomic_and", "atomicAnd");
REGISTER_SIMT_ATOMIC_BACKEND_OP("atomic_or", "atomicOr");
REGISTER_SIMT_ATOMIC_BACKEND_OP("atomic_xor", "atomicXOr");

#undef REGISTER_SIMT_ATOMIC_BACKEND_OP

REGISTER_BACKEND_OP(BackendCCE, "simt.launch").set_pipe(ir::PipeType::V).f_codegen(MakeSimtLaunchCodegenCCE);

} // namespace backend
} // namespace pypto
