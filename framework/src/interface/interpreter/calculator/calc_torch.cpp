/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file calc_torch.cpp
 * \brief
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <torch/torch.h>
#include "calc_api.h"
#include "fp_convert.h"
#include "tilefwk/tilefwk_error.h"
#include "securec.h"
#include "calc_error.h"

namespace npu::tile_fwk {

// Logical shape is exposed to calculator. Convert back to packed view shape when touching raw storage.
static std::vector<int64_t> ShapePackedView(const std::vector<int64_t>& logicalShape, DataType dtype)
{
    if (logicalShape.empty() || !IsFp4PackedDtype(dtype)) {
        return logicalShape;
    }
    std::vector<int64_t> s = logicalShape;
    if (s.back() >= 0) {
        s.back() = (s.back() + 1) / 0x2;
    }
    return s;
}

static int64_t LastDimPackedCount(int64_t logicalLast, DataType dtype)
{
    if (logicalLast < 0) {
        return logicalLast;
    }
    return IsFp4PackedDtype(dtype) ? ((logicalLast + 1) / 0x2) : logicalLast;
}

static int64_t StorageOffsetFloatToPacked(int64_t logicalOffset, DataType dtype)
{
    if (!IsFp4PackedDtype(dtype)) {
        return logicalOffset;
    }
    return logicalOffset / 0x2;
}

static std::vector<int64_t> StrideFloatToPacked(const std::vector<int64_t>& logicalStride, DataType dtype)
{
    if (!IsFp4PackedDtype(dtype)) {
        return logicalStride;
    }
    if (logicalStride.empty()) {
        return logicalStride;
    }
    std::vector<int64_t> packedStride = logicalStride;
    const size_t last = packedStride.size() - 1U;
    // RawStride + ExpandLastDimForFp4 on last only (e.g. [32, 2]): only halve the last dim.
    // Logical contiguous stride (e.g. [64, 1]): halve outer dims and last dim for packed uint8 view.
    if (packedStride[last] > 1) {
        packedStride[last] = std::max<int64_t>(1LL, packedStride[last] / 2LL);
        return packedStride;
    }
    for (size_t i = 0; i + 1 < packedStride.size(); ++i) {
        if (packedStride[i] > 0) {
            packedStride[i] /= 2LL;
        }
    }
    if (packedStride[last] >= 0) {
        packedStride[last] = std::max<int64_t>(1LL, packedStride[last] / 2LL);
    }
    return packedStride;
}

static int64_t LastDimFloatCount(int64_t packedLast, DataType dtype)
{
    if (packedLast < 0) {
        return packedLast;
    }
    return IsFp4PackedDtype(dtype) ? (packedLast * 0x2) : packedLast;
}

#define AXIS_TO_LAST -2
#define NUM_VALUE_8 8
#define BLOCK_SIZE 32
#define MX_QUANT_TILE_BLOCK 32

static torch::ScalarType FromDataType(DataType t)
{
    switch (t) {
        case DT_INT8:
            return torch::kInt8;
        case DT_INT16:
            return torch::kInt16;
        case DT_INT32:
            return torch::kInt32;
        case DT_INT64:
            return torch::kInt64;
        case DT_FP16:
            return torch::kFloat16;
        case DT_FP32:
            return torch::kFloat32;
        case DT_BF16:
            return torch::kBFloat16;
        case DT_UINT8:
            return torch::kInt8;
        case DT_UINT16:
            return torch::kInt16;
        case DT_UINT32:
            return torch::kInt32;
        case DT_UINT64:
            return torch::kInt64;
        case DT_BOOL:
            return torch::kBool;
        case DT_DOUBLE:
            return torch::kDouble;
        case DT_INT4:
        case DT_FP8:
        case DT_HF8:
        case DT_FP8E5M2:
            return torch::kUInt8;
        case DT_FP8E4M3:
            return torch::kUInt8;
        case DT_FP8E8M0:
        case DT_FP8E6M2:
            return torch::kUInt8;
        case DT_FP4_E2M1:
        case DT_FP4_E1M2:
        case DT_HF4:
            return torch::kUInt8;
        default:
            assert(0);
    }
    return torch::ScalarType::Undefined;
}

static at::Scalar From(const Element& elem)
{
    switch (elem.GetDataType()) {
        case DT_BOOL:
        case DT_INT4:
        case DT_INT8:
        case DT_INT16:
        case DT_INT32:
            return at::Scalar(elem.GetSignedData());
        case DT_INT64:
            return at::Scalar(elem.GetSignedData());
        case DT_FP16:
        case DT_BF16:
        case DT_DOUBLE:
            return at::Scalar(elem.GetFloatData());
        case DT_FP32: {
            // Clamp FP32 scalar into finite FP32 range to avoid INF
            double data = elem.GetFloatData();
            constexpr double kMaxF32 = static_cast<double>(std::numeric_limits<float>::max());
            if (data > kMaxF32) {
                data = kMaxF32;
            } else if (data < -kMaxF32) {
                data = -kMaxF32;
            }
            return at::Scalar(static_cast<float>(data));
        }
        case DT_UINT8:
        case DT_UINT16:
        case DT_UINT32:
        case DT_UINT64:
            // lower version of pytorch not support uint64 type, use int64 for temp
            return at::Scalar(static_cast<int64_t>(elem.GetUnsignedData()));
        case DT_FP8:
        case DT_FP8E5M2:
        case DT_FP8E4M3:
        case DT_FP8E8M0:
        case DT_HF4:
        case DT_HF8:
        default:
            assert(0);
    }
    return at::Scalar();
}

static void ToOperand(const torch::Tensor& src, const torch::Tensor& dst, DataType actualType)
{
    if (IsFp8Dtype(actualType)) {
        dst.copy_(Float32ToFp8(src, actualType));
    } else if (IsFp4PackedDtype(actualType)) {
        dst.copy_(Float32ToFp4Packed(src, actualType));
    } else {
        dst.copy_(src);
    }
}

static std::pair<torch::Tensor, torch::Tensor> From(const TensorData& data)
{
    auto ScalarDataType = FromDataType(data.dtype);
    const bool isFp4Packed = IsFp4PackedDtype(data.dtype);
    torch::Tensor view;
    torch::Tensor actualView;
    if (isFp4Packed) {
        auto packedRawShape = ShapePackedView(data.rawShape, data.dtype);
        auto tensor = torch::from_blob(data.dataPtr, packedRawShape, ScalarDataType);
        auto packedShape = ShapePackedView(data.shape, data.dtype);
        auto packedStride = StrideFloatToPacked(data.stride, data.dtype);
        auto packedOffset = StorageOffsetFloatToPacked(data.storageOffset, data.dtype);
        view = tensor.as_strided(packedShape, packedStride, packedOffset);
        if (data.isAxisCombine) {
            view = view.transpose_(-1, AXIS_TO_LAST);
        }
        actualView = Fp4PackedToFloat32(view, data.dtype);
    } else {
        auto tensor = torch::from_blob(data.dataPtr, data.rawShape, ScalarDataType);
        view = tensor.as_strided(data.shape, data.stride, data.storageOffset);
        if (data.isAxisCombine) {
            view = view.transpose_(-1, AXIS_TO_LAST);
        }
        actualView = view;
    }
    if (IsFp8Dtype(data.dtype)) {
        actualView = Fp8ToFloat32(view, data.dtype);
    } else if (ScalarDataType == torch::kUInt8 && !isFp4Packed) {
        actualView = view.to(torch::kFloat32);
    }
    // view == actualView if ScalarDataType != torch::kUInt8
    return {view, actualView};
}

static uint32_t FloatToBits(float value)
{
    union {
        float floatValue;
        uint32_t bits;
    } converter = {value};
    return converter.bits;
}

static float BitsToFloat(uint32_t bits)
{
    union {
        uint32_t bits;
        float floatValue;
    } converter = {bits};
    return converter.floatValue;
}

static float RoundToBf16(float value) { return static_cast<float>(c10::BFloat16(value)); }

static float RoundToFp16(float value)
{
    const uint16_t rounded = c10::detail::fp16_ieee_from_fp32_value(value);
    return c10::detail::fp16_ieee_to_fp32_value(rounded);
}

static float TruncateToBf16(float value) { return BitsToFloat(FloatToBits(value) & 0xFFFF0000u); }

// MX quantization constants (OCP Microscaling Formats MX v1.0)
// These are parameterized per target dtype for future fp4 extensibility.
struct MXQuantDtypeParams {
    int targetMaxPow2; // max representable power-of-2 exponent in the target format
    float maxPos;      // max representable positive value
    float minNormal;   // smallest normal value
    int expBias;       // exponent bias of the target format
    int mbits;         // number of mantissa bits
};

static constexpr MXQuantDtypeParams kFP8E4M3Params = {
    .targetMaxPow2 = 8,
    .maxPos = 448.0f,
    .minNormal = 0.015625f, // 2^(1-7) = 2^-6
    .expBias = 7,
    .mbits = 3,
};

static constexpr MXQuantDtypeParams kFP4E2M1Params = {
    .targetMaxPow2 = 2,
    .maxPos = 6.0f,
    .minNormal = 1.0f,
    .expBias = 1,
    .mbits = 1,
};

static constexpr int kE8M0ExponentBias = 127;
static constexpr int kF32ExpBias = 127;
static constexpr int kF32Mbits = 23;
static constexpr int64_t kMxQuantModeRoundUp = 0;

// Compute OCP FLOOR-mode shared exponent (E8M0 biased byte) for a group.
// Reference: OCP MX Spec 1.0 — scale = 2^floor(log2(max_abs)) / 2^target_max_pow2
static uint8_t ComputeSharedExponent(float maxAbsValue, int targetMaxPow2)
{
    if (std::isnan(maxAbsValue)) {
        return 0xFFu; // NaN -> E8M0 NaN. Inf follows the FLOOR exponent path.
    }
    const uint32_t bits = FloatToBits(maxAbsValue);
    const uint32_t fpExponent = (bits & 0x7F800000u) >> kF32Mbits;
    // scale_unbiased = (fpExponent - F32_EXP_BIAS) - targetMaxPow2
    // scale_biased   = scale_unbiased + E8M0_EXPONENT_BIAS = fpExponent - targetMaxPow2
    // Clamp to valid E8M0 range [0, 254] (255 reserved for NaN)
    if (fpExponent <= static_cast<uint32_t>(targetMaxPow2)) {
        return 0u;
    }
    const uint32_t biased = fpExponent - static_cast<uint32_t>(targetMaxPow2);
    return static_cast<uint8_t>(std::min(biased, 254u));
}

static uint8_t ComputeSharedExponentNV(float maxAbsValue, float maxPos)
{
    if (std::isnan(maxAbsValue)) {
        return 0xFFu;
    }
    const long double descale = static_cast<long double>(maxAbsValue) / static_cast<long double>(maxPos);
    if (descale <= 0.0L) {
        return 0u;
    }
    if (std::isinf(static_cast<double>(descale))) {
        return 0xFEu;
    }
    if (descale <= std::ldexp(1.0L, -kE8M0ExponentBias)) {
        return 0u;
    }
    const int e8m0 = static_cast<int>(std::ceil(std::log2(descale))) + kE8M0ExponentBias;
    return static_cast<uint8_t>(std::clamp(e8m0, 0, 0xfe));
}

// Compute the reciprocal scaling factor from an E8M0 biased exponent.
// reciprocal_scale = 2^(E8M0_BIAS - e8m0) so that data * reciprocal_scale = data / scale.
static float ComputeScalingFromExponent(uint8_t e8m0)
{
    if (e8m0 == 0xFFu) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const uint32_t scaleExp = 254u - static_cast<uint32_t>(e8m0);
    if (scaleExp == 0u) {
        return std::ldexp(1.0f, -kE8M0ExponentBias);
    }
    return BitsToFloat(scaleExp << kF32Mbits);
}

static float ComputeScalingFromExponentMath(uint8_t e8m0)
{
    if (e8m0 == 0xFFu) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return std::ldexp(1.0f, kE8M0ExponentBias - static_cast<int>(e8m0));
}

static std::pair<uint8_t, float> ComputeB16OcpExponentAndScaling(float maxAbsValue, bool isFp4E2M1)
{
    if (std::isnan(maxAbsValue)) {
        return {0xFFu, std::numeric_limits<float>::quiet_NaN()};
    }
    const int targetMaxPow2 = isFp4E2M1 ? kFP4E2M1Params.targetMaxPow2 : kFP8E4M3Params.targetMaxPow2;
    if (std::isinf(maxAbsValue)) {
        const auto e8m0 = static_cast<uint8_t>(std::clamp(0xFF - targetMaxPow2, 0, 0xFE));
        return {e8m0, std::ldexp(1.0f, kE8M0ExponentBias - static_cast<int>(e8m0))};
    }
    if (maxAbsValue <= std::ldexp(1.0f, targetMaxPow2 - kE8M0ExponentBias)) {
        return {0u, std::ldexp(1.0f, kE8M0ExponentBias)};
    }
    const int e8m0 = static_cast<int>(std::floor(std::log2(static_cast<long double>(maxAbsValue)))) - targetMaxPow2 +
                     kE8M0ExponentBias;
    const auto clamped = static_cast<uint8_t>(std::clamp(e8m0, 0, 0xFE));
    return {clamped, std::ldexp(1.0f, kE8M0ExponentBias - static_cast<int>(clamped))};
}

// Encode a float32 value to FP8 E4M3 (round-to-nearest-even) via bit manipulation.
// Reference: torchao _f32_to_floatx_unpacked (OCP MX Formats)
static uint8_t EncodeE4M3Fn(float value)
{
    if (std::isnan(value)) {
        return 0x7Fu;
    }

    constexpr auto& p = kFP8E4M3Params;
    constexpr uint8_t kMaxCode = 0x7Eu; // max magnitude (not NaN)
    constexpr uint8_t kSignMask = 0x80u;
    constexpr int kShift = kF32Mbits - p.mbits; // 23 - 3 = 20
    // magic_adder for RNE: (1 << (shift - 1)) - 1
    constexpr uint32_t kMagicAdder = (1u << (kShift - 1)) - 1u;
    // denorm_exp = (F32_EXP_BIAS - fp8_exp_bias) + (F32_MBITS - fp8_mbits) + 1
    constexpr uint32_t kDenormExp = (kF32ExpBias - p.expBias) + kShift + 1u;
    constexpr uint32_t kDenormMaskInt = kDenormExp << kF32Mbits;
    static const float kDenormMaskFloat = BitsToFloat(kDenormMaskInt);

    const uint32_t bits = FloatToBits(value);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & kSignMask);
    const uint32_t absBits = bits & 0x7FFFFFFFu;
    const float absVal = BitsToFloat(absBits);
    // Branch 1: saturation
    if (absVal >= p.maxPos) {
        return sign | kMaxCode;
    }
    // Branch 2: denormal in fp8 (abs < min_normal)
    if (absVal < p.minNormal) {
        // Denormal trick: add a magic float then subtract the integer representation
        const float temp = absVal + kDenormMaskFloat;
        const uint32_t tempBits = FloatToBits(temp) - kDenormMaskInt;
        return sign | static_cast<uint8_t>(tempBits);
    }
    // Branch 3: normal — adjust exponent and round-to-nearest-even
    const uint32_t mantOdd = (absBits >> kShift) & 1u;
    // Reinterpret as int32 for the exponent/rounding adjustment
    const int32_t expBiasDelta = static_cast<int32_t>(p.expBias - kF32ExpBias);
    const int32_t valToAdd = expBiasDelta * static_cast<int32_t>(uint32_t{1} << kF32Mbits) +
                             static_cast<int32_t>(kMagicAdder);
    const uint32_t adjusted = absBits + static_cast<uint32_t>(valToAdd) + mantOdd;
    return sign | static_cast<uint8_t>((adjusted >> kShift) & 0x7Fu);
}

static uint8_t EncodeE2M1Magic(float value)
{
    if (std::isnan(value)) {
        return 0x7u;
    }
    const uint32_t valueBits = FloatToBits(value);
    const uint8_t sign = static_cast<uint8_t>((valueBits >> 28) & 0x8u);
    const float absValue = std::fabs(value);
    if (std::isinf(absValue)) {
        return static_cast<uint8_t>(sign | 0x7u);
    }

    const uint32_t absBits = FloatToBits(absValue);
    uint32_t biasedExp = (absBits & 0x7F800000u) >> kF32Mbits;
    biasedExp = std::clamp<uint32_t>(biasedExp, 127u, 129u);

    const uint32_t magicBits = (biasedExp + 22u) << kF32Mbits;
    const uint32_t q = FloatToBits(absValue + BitsToFloat(magicBits)) - magicBits;
    const uint32_t baseCode = (biasedExp - 127u) << 1u;
    const uint32_t magCode = std::min<uint32_t>(q + baseCode, 7u);
    return static_cast<uint8_t>(sign | magCode);
}

static torch::Tensor View(const torch::Tensor& self, const std::vector<int64_t>& shape,
                          const std::vector<int64_t>& offset)
{
    int64_t storageOffset = self.storage_offset();
    for (size_t dim = 0; dim < offset.size(); dim++) {
        storageOffset += self.stride(dim) * offset[dim];
    }
    return self.as_strided(shape, self.strides(), storageOffset);
}

static bool AllClose(const TensorData& self, const TensorData& other, double atol, double rtol)
{
    return From(self).second.allclose(From(other).second, atol, rtol);
}

static void Random(const TensorData& out)
{
    auto tout = From(out);
    torch::rand_out(tout.second, tout.second.sizes());
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Exp(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::exp_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Exp2(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::exp2_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Expm1(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::expm1_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Sin(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::sin_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Cos(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::cos_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Erf(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::erf_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Digamma(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::digamma_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Sinh(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::sinh_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Cosh(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::cosh_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Erfc(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    tout.second = torch::erfc(tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Asin(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::asin_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Acos(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::acos_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void ASinh(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::asinh_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void ACosh(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::acosh_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Atanh(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::atanh_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Neg(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::neg_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void PackOrUnPack(const TensorData& out, const TensorData& self)
{
    auto tself = From(self);
    auto totalBytes = tself.first.nbytes();
    auto srcPtr = self.dataPtr;
    auto dstPtr = out.dataPtr;
    errno_t ret = memcpy_s(dstPtr, totalBytes, srcPtr, totalBytes);
    ASSERT(CalculatorErrorScene::PACKORUNPACK_MEMCPY_FAILED, ret == 0) << "memcpy_s failed, ret=" << ret;
    auto tout = From(out);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Pack(const TensorData& out, const TensorData& self) { PackOrUnPack(out, self); }

static void UnPack(const TensorData& out, const TensorData& self) { PackOrUnPack(out, self); }

static void Sign(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::sign_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Signbit(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::signbit_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Tanh(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::tanh_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Tan(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::tan_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Ceil(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::ceil_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Log1p(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::log1p_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Floor(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::floor_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Trunc(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::trunc_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Round(const TensorData& out, const TensorData& self, int decimals)
{
    auto tout = From(out);
    auto tself = From(self);
    tout.second.copy_(torch::round(tself.second, decimals));
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Rsqrt(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::rsqrt_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Sqrt(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::sqrt_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Reciprocal(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::reciprocal_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Relu(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::relu_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Pad(const TensorData& out, const TensorData& input, const Element& padValue)
{
    auto tinput = From(input);
    auto tout = From(out);

    std::vector<int64_t> in_shape = tinput.second.sizes().vec();
    std::vector<int64_t> out_shape = tout.second.sizes().vec();
    size_t ndim = out_shape.size();
    int64_t pad_right = 0;
    int64_t pad_bottom = 0;

    if (ndim >= 0x2) {
        pad_right = std::max(static_cast<int64_t>(0), out_shape[ndim - 1] - in_shape[ndim - 1]);
        pad_bottom = std::max(static_cast<int64_t>(0), out_shape[ndim - 2] - in_shape[ndim - 2]);
    } else if (ndim == 1) {
        pad_right = std::max(static_cast<int64_t>(0), out_shape[0] - in_shape[0]);
    }
    std::vector<int64_t> pad_vec = {0, pad_right, 0, pad_bottom};
    double pad_val_double = padValue.Cast<double>();
    namespace F = torch::nn::functional;
    F::PadFuncOptions options(pad_vec);
    options.mode(torch::kConstant).value(pad_val_double);
    auto result = F::pad(tinput.second, options);
    tout.second.copy_(result);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void FillPad(const TensorData& out, const TensorData& input, const Element& padValue)
{
    auto tinput = From(input);
    auto tout = From(out);

    std::vector<int64_t> in_shape = tinput.second.sizes().vec();
    std::vector<int64_t> out_shape = tout.second.sizes().vec();
    size_t ndim = out_shape.size();

    std::vector<int64_t> rawFloatShape = input.rawShape;
    std::vector<int64_t> valid_shape = in_shape;
    if (ndim >= 0x2) {
        valid_shape[ndim - 1] = std::min(in_shape[ndim - 1], rawFloatShape[ndim - 1]);
        valid_shape[ndim - 2] = std::min(in_shape[ndim - 2], rawFloatShape[ndim - 2]);
    } else if (ndim == 1) {
        valid_shape[0] = std::min(in_shape[0], rawFloatShape[0]);
    }

    double pad_val_double = padValue.Cast<double>();
    tout.second.fill_(pad_val_double);

    if (ndim == 1) {
        int64_t valid_w = valid_shape[0];
        if (valid_w > 0) {
            auto in_view = tinput.second.slice(0, 0, valid_w);
            auto out_view = tout.second.slice(0, 0, valid_w);
            out_view.copy_(in_view);
        }
    } else if (ndim == 0x2) {
        int64_t valid_h = valid_shape[0];
        int64_t valid_w = valid_shape[1];
        if (valid_h > 0 && valid_w > 0) {
            auto in_view = tinput.second.slice(1, 0, valid_w).slice(0, 0, valid_h);
            auto out_view = tout.second.slice(1, 0, valid_w).slice(0, 0, valid_h);
            out_view.copy_(in_view);
        }
    }

    ToOperand(tout.second, tout.first, out.dtype);
}

static void BitwiseNot(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::bitwise_not_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void LogicalNot(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::logical_not_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void LogicalAnd(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tout = From(out);
    auto tself = From(self);
    auto tother = From(other);
    torch::logical_and_out(tout.second, tself.second, tother.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Abs(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::abs_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void WhereTT(const TensorData& out, const TensorData& condition, const TensorData& input,
                    const TensorData& other)
{
    auto tout = From(out);
    auto tcondition = From(condition);
    auto tinput = From(input);
    auto tother = From(other);
    torch::where_out(tout.second, tcondition.second, tinput.second, tother.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void WhereTS(const TensorData& out, const TensorData& condition, const TensorData& input, const Element& other)
{
    auto tout = From(out);
    auto tcondition = From(condition);
    auto tinput = From(input);
    torch::Tensor tother = torch::tensor(static_cast<float>(other.GetFloatData()), torch::kFloat32);
    torch::where_out(tout.second, tcondition.second, tinput.second, tother);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void WhereST(const TensorData& out, const TensorData& condition, const Element& input, const TensorData& other)
{
    auto tout = From(out);
    auto tcondition = From(condition);
    torch::Tensor tinput = torch::tensor(static_cast<float>(input.GetFloatData()), torch::kFloat32);
    auto tother = From(other);
    torch::where_out(tout.second, tcondition.second, tinput, tother.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void WhereSS(const TensorData& out, const TensorData& condition, const Element& input, const Element& other)
{
    auto tout = From(out);
    auto tcondition = From(condition);
    torch::Tensor tinput = torch::tensor(static_cast<float>(input.GetFloatData()), torch::kFloat32);
    torch::Tensor tother = torch::tensor(static_cast<float>(other.GetFloatData()), torch::kFloat32);
    torch::where_out(tout.second, tcondition.second, tinput, tother);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Ln(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::log_out(tout.second, tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void IsFinite(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    tout.second = torch::isfinite(tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void IsNan(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    tout.second = torch::isnan(tself.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

#define DEFINE_BINARY_S_OPS(Name, op_out)                                                                \
    static void Name(const TensorData& out, const TensorData& self, const Element& scalar, bool reverse) \
    {                                                                                                    \
        auto tout = From(out);                                                                           \
        auto tself = From(self);                                                                         \
        if (reverse) {                                                                                   \
            torch::full_out(tout.second, out.shape, From(scalar));                                       \
            torch::op_out(tout.second, tout.second, tself.second);                                       \
        } else {                                                                                         \
            torch::op_out(tout.second, tself.second, From(scalar));                                      \
        }                                                                                                \
        ToOperand(tout.second, tout.first, out.dtype);                                                   \
    }

DEFINE_BINARY_S_OPS(AddS, add_out)
DEFINE_BINARY_S_OPS(SubS, sub_out)
DEFINE_BINARY_S_OPS(MulS, mul_out)
DEFINE_BINARY_S_OPS(DivS, div_out)
DEFINE_BINARY_S_OPS(FmodS, fmod_out)
DEFINE_BINARY_S_OPS(RemainderS, remainder_out)
DEFINE_BINARY_S_OPS(RemainderRS, remainder_out)
DEFINE_BINARY_S_OPS(PowS, pow_out)
DEFINE_BINARY_S_OPS(BitwiseAndS, bitwise_and_out)
DEFINE_BINARY_S_OPS(BitwiseOrS, bitwise_or_out)
DEFINE_BINARY_S_OPS(BitwiseXorS, bitwise_xor_out)

static torch::Tensor SafeFloorDivisor(const torch::Tensor& dividend, const torch::Tensor& divisor)
{
    int64_t minimum;
    switch (dividend.scalar_type()) {
        case torch::kInt32:
            minimum = std::numeric_limits<int32_t>::min();
            break;
        case torch::kInt64:
            minimum = std::numeric_limits<int64_t>::min();
            break;
        default:
            return divisor;
    }
    // Dividing INT_MIN by 1 produces the wrapped quotient without CPU overflow.
    auto overflow = (dividend == minimum) & (divisor == -1);
    return torch::where(overflow, torch::ones_like(divisor), divisor);
}

static void FloorDivS(const TensorData& out, const TensorData& self, const Element& scalar, bool reverse)
{
    auto tout = From(out);
    auto tself = From(self);
    auto result = out.dtype == DT_UINT8 ? tout.second.view(torch::kUInt8) : tout.second;
    auto input = self.dtype == DT_UINT8 ? tself.second.view(torch::kUInt8) : tself.second;
    auto tscalar = torch::full({}, From(scalar), input.options());
    if (reverse) {
        torch::full_out(result, out.shape, From(scalar));
        torch::floor_divide_out(result, result, SafeFloorDivisor(result, input));
    } else {
        torch::floor_divide_out(result, input, SafeFloorDivisor(input, tscalar));
    }
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Add(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tself = From(self);
    auto tother = From(other);
    auto tout = From(out);

    std::vector<int64_t> shape_self = tself.second.sizes().vec();
    std::vector<int64_t> shape_other = tother.second.sizes().vec();

    if (shape_self.size() == 0x2 && shape_other.size() == 0x2 && shape_self[0] == shape_other[0] &&
        shape_self[1] != shape_other[1]) {
        if (shape_other[1] == 0x8) {
            int64_t cols_self = shape_self[1];
            int64_t cols_other = shape_other[1];
            int64_t repeat_times = (cols_self + cols_other - 1) / cols_other;
            auto tother_expanded = tother.second.repeat({1, repeat_times});
            auto tother_final = tother_expanded.index({torch::indexing::Slice(), torch::indexing::Slice(0, cols_self)});
            torch::add_out(tout.second, tself.second, tother_final);
        } else {
            torch::add_out(tout.second, tself.second, tother.second);
        }
    } else {
        torch::add_out(tout.second, tself.second, tother.second);
    }
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Sub(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tself = From(self);
    auto tother = From(other);
    auto tout = From(out);

    std::vector<int64_t> shape_self = tself.second.sizes().vec();
    std::vector<int64_t> shape_other = tother.second.sizes().vec();

    if (shape_self.size() == 0x2 && shape_other.size() == 0x2 && shape_self[0] == shape_other[0] &&
        shape_self[1] != shape_other[1]) {
        if (shape_other[1] == 0x8) {
            int64_t cols_self = shape_self[1];
            int64_t cols_other = shape_other[1];
            int64_t repeat_times = (cols_self + cols_other - 1) / cols_other;
            auto tother_expanded = tother.second.repeat({1, repeat_times});
            auto tother_final = tother_expanded.index({torch::indexing::Slice(), torch::indexing::Slice(0, cols_self)});
            torch::sub_out(tout.second, tself.second, tother_final);
        } else {
            torch::sub_out(tout.second, tself.second, tother.second);
        }
    } else {
        torch::sub_out(tout.second, tself.second, tother.second);
    }
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Mul(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tself = From(self);
    auto tother = From(other);
    auto tout = From(out);

    std::vector<int64_t> shape_self = tself.second.sizes().vec();
    std::vector<int64_t> shape_other = tother.second.sizes().vec();

    if (shape_self.size() == 0x2 && shape_other.size() == 0x2 && shape_self[0] == shape_other[0] &&
        shape_self[1] != shape_other[1]) {
        if (shape_other[1] == 0x8) {
            int64_t cols_self = shape_self[1];
            int64_t cols_other = shape_other[1];
            int64_t repeat_times = (cols_self + cols_other - 1) / cols_other;
            auto tother_expanded = tother.second.repeat({1, repeat_times});
            auto tother_final = tother_expanded.index({torch::indexing::Slice(), torch::indexing::Slice(0, cols_self)});
            torch::mul_out(tout.second, tself.second, tother_final);
        } else {
            torch::mul_out(tout.second, tself.second, tother.second);
        }
    } else {
        torch::mul_out(tout.second, tself.second, tother.second);
    }
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Div(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tself = From(self);
    auto tother = From(other);
    auto tout = From(out);

    std::vector<int64_t> shape_self = tself.second.sizes().vec();
    std::vector<int64_t> shape_other = tother.second.sizes().vec();

    if (shape_self.size() == 0x2 && shape_other.size() == 0x2 && shape_self[0] == shape_other[0] &&
        shape_self[1] != shape_other[1]) {
        if (shape_other[1] == 0x8) {
            int64_t cols_self = shape_self[1];
            int64_t cols_other = shape_other[1];
            int64_t repeat_times = (cols_self + cols_other - 1) / cols_other;
            auto tother_expanded = tother.second.repeat({1, repeat_times});
            auto tother_final = tother_expanded.index({torch::indexing::Slice(), torch::indexing::Slice(0, cols_self)});
            torch::div_out(tout.second, tself.second, tother_final);
        } else {
            torch::div_out(tout.second, tself.second, tother.second);
        }
    } else {
        torch::div_out(tout.second, tself.second, tother.second);
    }
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Hypot(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tself = From(self);
    auto tother = From(other);
    auto tout = From(out);
    std::vector<int64_t> shape_self = tself.second.sizes().vec();
    std::vector<int64_t> shape_other = tother.second.sizes().vec();

    if (shape_self.size() == 0x2 && shape_other.size() == 0x2 && shape_self[0] == shape_other[0] &&
        shape_self[1] != shape_other[1]) {
        if (shape_other[1] == 0x8) {
            int64_t cols_self = shape_self[1];
            int64_t cols_other = shape_other[1];
            int64_t repeat_times = (cols_self + cols_other - 1) / cols_other;
            auto tother_expanded = tother.second.repeat({1, repeat_times});
            auto tother_final = tother_expanded.index({torch::indexing::Slice(), torch::indexing::Slice(0, cols_self)});
            torch::hypot_out(tout.second, tself.second, tother_final);
        } else {
            torch::hypot_out(tout.second, tself.second, tother.second);
        }
    } else {
        torch::hypot_out(tout.second, tself.second, tother.second);
    }
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Fmod(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tself = From(self);
    auto tother = From(other);
    auto tout = From(out);

    std::vector<int64_t> shape_self = tself.second.sizes().vec();
    std::vector<int64_t> shape_other = tother.second.sizes().vec();

    if (shape_self.size() == 0x2 && shape_other.size() == 0x2 && shape_self[0] == shape_other[0] &&
        shape_self[1] != shape_other[1]) {
        if (shape_other[1] == 0x8) {
            int64_t cols_self = shape_self[1];
            int64_t cols_other = shape_other[1];
            int64_t repeat_times = (cols_self + cols_other - 1) / cols_other;
            auto tother_expanded = tother.second.repeat({1, repeat_times});
            auto tother_final = tother_expanded.index({torch::indexing::Slice(), torch::indexing::Slice(0, cols_self)});
            torch::fmod_out(tout.second, tself.second, tother_final);
        } else {
            torch::fmod_out(tout.second, tself.second, tother.second);
        }
    } else {
        torch::fmod_out(tout.second, tself.second, tother.second);
    }
    ToOperand(tout.second, tout.first, out.dtype);
}

static void PReLU(const TensorData& out, const TensorData& self, const TensorData& weight)
{
    auto tout = From(out);
    auto tself = From(self);
    auto tweight = From(weight);

    auto result = torch::where(tself.second >= 0, tself.second, tweight.second * tself.second);
    tout.second.copy_(result);
    ToOperand(tout.second, tout.first, out.dtype);
}

#define DEFINE_BINARY_OPS(Name, op_out)                                                      \
    static void Name(const TensorData& out, const TensorData& self, const TensorData& other) \
    {                                                                                        \
        auto tout = From(out);                                                               \
        auto tself = From(self);                                                             \
        auto tother = From(other);                                                           \
        torch::op_out(tout.second, tself.second, tother.second);                             \
        ToOperand(tout.second, tout.first, out.dtype);                                       \
    }

DEFINE_BINARY_OPS(Remainder, remainder_out)
DEFINE_BINARY_OPS(Gcd, gcd_out)
DEFINE_BINARY_OPS(Pow, pow_out)

static void FloorDiv(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tout = From(out);
    auto tself = From(self);
    auto tother = From(other);
    auto result = out.dtype == DT_UINT8 ? tout.second.view(torch::kUInt8) : tout.second;
    auto dividend = self.dtype == DT_UINT8 ? tself.second.view(torch::kUInt8) : tself.second;
    auto divisor = other.dtype == DT_UINT8 ? tother.second.view(torch::kUInt8) : tother.second;
    torch::floor_divide_out(result, dividend, SafeFloorDivisor(dividend, divisor));
    ToOperand(tout.second, tout.first, out.dtype);
}

namespace {

// The torch adaptor reinterprets unsigned integers as same-width signed types
// (see FromDataType), so zero-extend before doing any arithmetic.
torch::Tensor ZeroExtendIntegerToInt64(const torch::Tensor& value, DataType dtype)
{
    auto widened = value.to(torch::kInt64);
    switch (dtype) {
        case DT_UINT8:
            return widened.bitwise_and(0xFF);
        case DT_UINT16:
            return widened.bitwise_and(0xFFFF);
        case DT_UINT32:
            return widened.bitwise_and(0xFFFFFFFFLL);
        default:
            return widened;
    }
}

// uint64 has no wider signed torch dtype, so emulate the unsigned 64-bit divide
// element by element while keeping the full value range exact.
void DivModUint64(const torch::Tensor& quotient, const torch::Tensor& remainder, const torch::Tensor& self,
                  const torch::Tensor& other)
{
    auto dividend = self.expand(quotient.sizes()).contiguous().view(-1);
    auto divisor = other.expand(quotient.sizes()).contiguous().view(-1);
    auto quotientFlat = torch::empty_like(dividend);
    auto remainderFlat = torch::empty_like(dividend);
    const uint64_t* dividendPtr = reinterpret_cast<const uint64_t*>(dividend.data_ptr<int64_t>());
    const uint64_t* divisorPtr = reinterpret_cast<const uint64_t*>(divisor.data_ptr<int64_t>());
    uint64_t* quotientPtr = reinterpret_cast<uint64_t*>(quotientFlat.data_ptr<int64_t>());
    uint64_t* remainderPtr = reinterpret_cast<uint64_t*>(remainderFlat.data_ptr<int64_t>());
    const int64_t numel = dividend.numel();
    for (int64_t i = 0; i < numel; ++i) {
        const uint64_t dividendValue = dividendPtr[i];
        const uint64_t divisorValue = divisorPtr[i];
        if (divisorValue == 0) {
            quotientPtr[i] = 0;
            remainderPtr[i] = dividendValue;
        } else {
            const uint64_t quotientValue = dividendValue / divisorValue;
            quotientPtr[i] = quotientValue;
            remainderPtr[i] = dividendValue - quotientValue * divisorValue;
        }
    }
    quotient.copy_(quotientFlat.view(quotient.sizes()));
    remainder.copy_(remainderFlat.view(remainder.sizes()));
}

} // namespace

static void DivMod(const TensorData& quotient, const TensorData& remainder, const TensorData& self,
                   const TensorData& other)
{
    const bool isInteger = self.dtype == DT_INT8 || self.dtype == DT_INT16 || self.dtype == DT_INT32 ||
                           self.dtype == DT_INT64 || self.dtype == DT_UINT8 || self.dtype == DT_UINT16 ||
                           self.dtype == DT_UINT32 || self.dtype == DT_UINT64;
    ASSERT(CalculatorErrorScene::DIVMOD_DTYPE_UNSUPPORTED, isInteger && self.dtype == other.dtype)
        << "DivMod interpreter only supports matching integer dtypes, got " << DataType2String(self.dtype) << " and "
        << DataType2String(other.dtype);

    auto tquotient = From(quotient);
    auto tremamainder = From(remainder);
    auto tself = From(self);
    auto tother = From(other);
    auto quotientView = tquotient.second;
    auto remainderView = tremamainder.second;

    // DivMod zero-divisor behavior is implementation-defined on hardware. Use a
    // deterministic reference (q = 0, r = dividend) so verification never throws.
    if (self.dtype == DT_UINT64) {
        DivModUint64(quotientView, remainderView, tself.second, tother.second);
        return;
    }

    auto dividend = ZeroExtendIntegerToInt64(tself.second, self.dtype);
    auto divisor = ZeroExtendIntegerToInt64(tother.second, self.dtype);
    auto zeroDivisor = (divisor == 0);
    auto safeDivisor = torch::where(zeroDivisor, torch::ones_like(divisor), divisor);
    if (self.dtype == DT_INT64) {
        safeDivisor = SafeFloorDivisor(dividend, safeDivisor);
    }
    auto quotientValue = torch::floor_divide(dividend, safeDivisor);
    auto remainderValue = dividend - quotientValue * safeDivisor;
    quotientValue = torch::where(zeroDivisor, torch::zeros_like(quotientValue), quotientValue);
    remainderValue = torch::where(zeroDivisor, dividend, remainderValue);
    quotientView.copy_(quotientValue.to(quotientView.scalar_type()));
    remainderView.copy_(remainderValue.to(remainderView.scalar_type()));
}

static void BitwiseAnd(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tout = From(out);
    auto tself = From(self);
    auto tother = From(other);
    torch::bitwise_and_out(tout.second, tself.second, tother.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void BitwiseOr(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tout = From(out);
    auto tself = From(self);
    auto tother = From(other);
    torch::bitwise_or_out(tout.second, tself.second, tother.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void BitwiseXor(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tout = From(out);
    auto tself = From(self);
    auto tother = From(other);
    torch::bitwise_xor_out(tout.second, tself.second, tother.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void ExpandExpDif(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tself = From(self);
    auto tother = From(other);
    auto tout = From(out);

    auto shape = tself.second.sizes().vec();
    auto expand = tother.second.expand(torch::IntArrayRef(shape));

    torch::sub_out(tout.second, tself.second, expand);
    torch::exp_out(tout.second, tout.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void CopySign(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tout = From(out);
    auto tself = From(self);
    auto tother = From(other);
    torch::copysign_out(tout.second, tself.second, tother.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void BitwiseRightShift(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tout = From(out);
    auto tself = From(self);
    auto tother = From(other);
    torch::bitwise_right_shift_out(tout.second, tself.second, tother.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void BitwiseLeftShift(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tout = From(out);
    auto tself = From(self);
    auto tother = From(other);
    torch::bitwise_left_shift_out(tout.second, tself.second, tother.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void BitwiseRightShiftS(const TensorData& out, const TensorData& self, const Element& scalar)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::bitwise_right_shift_out(tout.second, tself.second, From(scalar));
    ToOperand(tout.second, tout.first, out.dtype);
}

static void BitwiseLeftShiftS(const TensorData& out, const TensorData& self, const Element& scalar)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::bitwise_left_shift_out(tout.second, tself.second, From(scalar));
    ToOperand(tout.second, tout.first, out.dtype);
}

static void SBitwiseRightShift(const TensorData& out, const Element& scalar, const TensorData& other)
{
    auto tout = From(out);
    auto tother = From(other);
    torch::bitwise_right_shift_out(tout.second, From(scalar), tother.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void SBitwiseLeftShift(const TensorData& out, const Element& scalar, const TensorData& other)
{
    auto tout = From(out);
    auto tother = From(other);
    torch::bitwise_left_shift_out(tout.second, From(scalar), tother.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void GcdS(const TensorData& out, const TensorData& self, const Element& scalar)
{
    auto tout = From(out);
    auto tself = From(self);
    auto tdata = torch::tensor(0);
    if (out.dtype == DataType::DT_UINT8) {
        tdata = torch::tensor(static_cast<uint8_t>(scalar.GetUnsignedData()), torch::dtype(torch::kUInt8));
    } else {
        tdata = torch::tensor(scalar.GetSignedData());
    }
    torch::gcd_out(tout.second, tself.second, tdata);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Cast(const TensorData& out, const TensorData& self, CastMode mode)
{
    auto tout = From(out);
    auto tself = From(self);
    if (mode == CastMode::CAST_ROUND) {
        ToOperand(tself.second.round(), tout.first, out.dtype);
    } else if (mode == CastMode::CAST_FLOOR) {
        ToOperand(tself.second.floor(), tout.first, out.dtype);
    } else if (mode == CastMode::CAST_CEIL) {
        ToOperand(tself.second.ceil(), tout.first, out.dtype);
    } else if (mode == CastMode::CAST_TRUNC) {
        ToOperand(tself.second.trunc(), tout.first, out.dtype);
    } else {
        if (IsFloat(out.dtype)) {
            ToOperand(tself.second, tout.first, out.dtype);
        } else {
            ToOperand(tself.second.round(), tout.first, out.dtype);
        }
    }
}

static void ViewType(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);
    // 字节级重解释拷贝：两侧统一转 uint8 视图（valid 字节数一致），torch 按各自 stride 完成跨行拷贝
    tout.first.view(torch::kUInt8).copy_(tself.first.view(torch::kUInt8));
}

static void Min(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tself = From(self);
    auto tother = From(other);
    auto tout = From(out);

    std::vector<int64_t> shape_self = tself.second.sizes().vec();
    std::vector<int64_t> shape_other = tother.second.sizes().vec();

    if (shape_self.size() == 0x2 && shape_other.size() == 0x2 && shape_self[0] == shape_other[0] &&
        shape_self[1] != shape_other[1]) {
        if (shape_other[1] == 0x8) {
            int64_t cols_self = shape_self[1];
            int64_t cols_other = shape_other[1];
            int64_t repeat_times = (cols_self + cols_other - 1) / cols_other;
            auto tother_expanded = tother.second.repeat({1, repeat_times});
            auto tother_final = tother_expanded.index({torch::indexing::Slice(), torch::indexing::Slice(0, cols_self)});
            torch::min_out(tout.second, tself.second, tother_final);
        } else {
            torch::min_out(tout.second, tself.second, tother.second);
        }
    } else {
        torch::min_out(tout.second, tself.second, tother.second);
    }
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Max(const TensorData& out, const TensorData& self, const TensorData& other)
{
    auto tself = From(self);
    auto tother = From(other);
    auto tout = From(out);

    std::vector<int64_t> shape_self = tself.second.sizes().vec();
    std::vector<int64_t> shape_other = tother.second.sizes().vec();

    if (shape_self.size() == 0x2 && shape_other.size() == 0x2 && shape_self[0] == shape_other[0] &&
        shape_self[1] != shape_other[1]) {
        if (shape_other[1] == 0x8) {
            int64_t cols_self = shape_self[1];
            int64_t cols_other = shape_other[1];
            int64_t repeat_times = (cols_self + cols_other - 1) / cols_other;
            auto tother_expanded = tother.second.repeat({1, repeat_times});
            auto tother_final = tother_expanded.index({torch::indexing::Slice(), torch::indexing::Slice(0, cols_self)});
            torch::max_out(tout.second, tself.second, tother_final);
        } else {
            torch::max_out(tout.second, tself.second, tother.second);
        }
    } else {
        torch::max_out(tout.second, tself.second, tother.second);
    }
    ToOperand(tout.second, tout.first, out.dtype);
}

static void MinS(const TensorData& out, const TensorData& self, const Element& elem)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::clamp_max_out(tout.second, tself.second, From(elem));
    ToOperand(tout.second, tout.first, out.dtype);
}

static void MaxS(const TensorData& out, const TensorData& self, const Element& elem)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::clamp_min_out(tout.second, tself.second, From(elem));
    ToOperand(tout.second, tout.first, out.dtype);
}

static void LReLU(const TensorData& out, const TensorData& self,
                  const Element& negative_slope = Element(DataType::DT_FP32, 0.01))
{
    auto tout = From(out);
    auto tself = From(self);
    torch::leaky_relu_out(tout.second, tself.second, From(negative_slope));
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Range(const TensorData& out, const Element& start, const Element& end, const Element& step)
{
    auto tmp = torch::arange(From(start), From(end), From(step));
    int64_t expected_numel = 1;
    for (int64_t dim : out.shape) {
        expected_numel *= dim;
    }
    ASSERT(CalculatorErrorScene::RANGE_NUMEL_MISMATCH, tmp.numel() == expected_numel)
        << "Range numel mismatch: generated " << tmp.numel() << ", expected " << expected_numel;
    auto tout = From(out);
    tout.second.copy_(tmp);
    ToOperand(tout.second, tout.first, out.dtype);
}

static uint32_t MultiplyHighLow(uint32_t a, uint32_t b, uint32_t& hi)
{
    uint64_t product = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    hi = static_cast<uint32_t>(product >> 0x20);
    return static_cast<uint32_t>(product & 0xFFFFFFFF);
}

static void PhiloxRandomGolden(std::vector<uint32_t>& counter, std::vector<uint32_t>& key, int rounds)
{
    for (int i = 0; i < rounds; ++i) {
        uint32_t hi0, hi1;
        uint32_t lo0 = MultiplyHighLow(0xD2511F53, counter[0], hi0);
        uint32_t lo1 = MultiplyHighLow(0xCD9E8D57, counter[2], hi1);

        counter = {hi1 ^ counter[1] ^ key[0], lo1, hi0 ^ counter[3] ^ key[1], lo0};

        key[0] += 0x9E3779B9;
        key[1] += 0xBB67AE85;
    }
}

static void Uniform(const TensorData& out, const Element& key, const Element& counter0, const Element& counter1,
                    const Element& rounds, DataType dtype)
{
    std::vector<uint32_t> keyVec(0x2);
    keyVec[0] = static_cast<uint32_t>(key.Cast<uint64_t>() & 0xFFFFFFFF);
    keyVec[1] = static_cast<uint32_t>(key.Cast<uint64_t>() >> 0x20);

    std::vector<uint32_t> counterVec(0x4);
    counterVec[0] = static_cast<uint32_t>(counter0.Cast<uint64_t>() & 0xFFFFFFFF);
    counterVec[1] = static_cast<uint32_t>(counter0.Cast<uint64_t>() >> 0x20);
    counterVec[2] = static_cast<uint32_t>(counter1.Cast<uint64_t>() & 0xFFFFFFFF);
    counterVec[3] = static_cast<uint32_t>(counter1.Cast<uint64_t>() >> 0x20);

    int64_t totalElements = 1;
    for (int64_t dim : out.shape) {
        totalElements *= dim;
    }

    std::vector<uint32_t> result(totalElements);
    std::vector<uint32_t> currentKey = keyVec;
    std::vector<uint32_t> currentCounter = counterVec;

    uint16_t roundsVal = rounds.Cast<uint16_t>();

    for (int64_t i = 0; i < totalElements; i += 0x4) {
        PhiloxRandomGolden(currentCounter, currentKey, roundsVal);

        for (int j = 0; j < 0x4 && (i + j) < totalElements; ++j) {
            result[i + j] = currentCounter[j];
        }

        currentCounter[0]++;
        if (currentCounter[0] == 0) {
            currentCounter[1]++;
            if (currentCounter[1] == 0) {
                currentCounter[2]++;
                if (currentCounter[2] == 0) {
                    currentCounter[3]++;
                }
            }
        }
    }

    auto tout = From(out);

    if (dtype == DT_FP32) {
        std::vector<float> resultFloat(totalElements);
        for (int64_t i = 0; i < totalElements; ++i) {
            uint32_t x = result[i];
            uint32_t man = x & 0x7fffff;
            uint32_t exp = 127;
            uint32_t val = (exp << 23) | man;
            float f;
            memcpy_s(&f, sizeof(f), &val, sizeof(val));
            resultFloat[i] = f - 1.0f;
        }
        auto options = torch::TensorOptions().dtype(torch::kFloat32);
        auto tmp = torch::from_blob(resultFloat.data(), {totalElements}, options).clone();
        tout.second.copy_(tmp.reshape(tout.second.sizes()));
    } else if (dtype == DT_FP16) {
        std::vector<uint16_t> resultHalf(totalElements);
        for (int64_t i = 0; i < totalElements; ++i) {
            uint32_t x = result[i];
            uint16_t x16 = static_cast<uint16_t>(x & 0xFFFF);
            uint16_t man = x16 & 0x3ff;
            uint16_t exp = 15;
            uint16_t val = (exp << 10) | man;
            resultHalf[i] = val;
        }
        auto options = torch::TensorOptions().dtype(torch::kInt16);
        auto tmp = torch::from_blob(resultHalf.data(), {totalElements}, options).clone();
        auto tmpHalf = tmp.to(torch::kFloat16);
        auto tmpFloat = (tmpHalf - torch::scalar_tensor(1.0, torch::kFloat16)).to(torch::kFloat32);
        tout.second.copy_(tmpFloat.reshape(tout.second.sizes()).to(torch::kFloat16));
    } else if (dtype == DT_BF16) {
        std::vector<uint16_t> resultBfloat16(totalElements);
        for (int64_t i = 0; i < totalElements; ++i) {
            uint32_t x = result[i];
            uint16_t x16 = static_cast<uint16_t>(x & 0xFFFF);
            uint16_t man = x16 & 0x7f;
            uint16_t exp = 127;
            uint16_t val = (exp << 7) | man;
            resultBfloat16[i] = val;
        }
        auto options = torch::TensorOptions().dtype(torch::kInt16);
        auto tmp = torch::from_blob(resultBfloat16.data(), {totalElements}, options).clone();
        auto tmpBfloat16 = tmp.to(torch::kBFloat16);
        auto tmpFloat = (tmpBfloat16 - torch::scalar_tensor(1.0, torch::kBFloat16)).to(torch::kFloat32);
        tout.second.copy_(tmpFloat.reshape(tout.second.sizes()).to(torch::kBFloat16));
    } else {
        std::vector<float> resultFloat(totalElements);
        for (int64_t i = 0; i < totalElements; ++i) {
            uint32_t x = result[i];
            uint32_t man = x & 0x7fffff;
            uint32_t exp = 127;
            uint32_t val = (exp << 23) | man;
            float f;
            memcpy_s(&f, sizeof(f), &val, sizeof(val));
            resultFloat[i] = f - 1.0f;
        }
        auto options = torch::TensorOptions().dtype(torch::kFloat32);
        auto tmp = torch::from_blob(resultFloat.data(), {totalElements}, options).clone();
        tout.second.copy_(tmp.reshape(tout.second.sizes()));
    }
    ToOperand(tout.second, tout.first, out.dtype);
}

template <typename T>
static void CompareImpl(const TensorData& out, const torch::Tensor& tself, const T& other_op,
                        CmpOperationType operation, CmpModeType mode)
{
    auto tout = From(out);
    torch::Tensor tmp_result;
    switch (operation) {
        case CmpOperationType::EQ:
            tmp_result = torch::eq(tself, other_op);
            break;
        case CmpOperationType::NE:
            tmp_result = torch::ne(tself, other_op);
            break;
        case CmpOperationType::LT:
            tmp_result = torch::lt(tself, other_op);
            break;
        case CmpOperationType::LE:
            tmp_result = torch::le(tself, other_op);
            break;
        case CmpOperationType::GT:
            tmp_result = torch::gt(tself, other_op);
            break;
        case CmpOperationType::GE:
            tmp_result = torch::ge(tself, other_op);
            break;
        default:
            ASSERT(CalculatorErrorScene::COMPARE_UNSUPPORTED_TYPE, false) << "Unsupported compare type";
            break;
    }

    if (mode == CmpModeType::BIT) {
        if (tmp_result.dim() > 0) {
            int64_t last_dim = tmp_result.size(-1);
            ASSERT(CalculatorErrorScene::BITMODE_LAST_DIM_INVALID, last_dim % NUM_VALUE_8 == 0)
                << "Last dimension must be divisible by 8 in BIT mode";

            auto shape = tmp_result.sizes().vec();
            shape.back() = last_dim / NUM_VALUE_8;

            torch::Tensor packed = torch::empty(shape, torch::kUInt8);
            auto tmp_result_contig = tmp_result.contiguous();
            auto tmp_data = tmp_result_contig.data_ptr<bool>();
            auto packed_data = packed.data_ptr<uint8_t>();

            const int64_t num_elements = tmp_result.numel();
            for (int64_t i = 0; i < num_elements / NUM_VALUE_8; ++i) {
                uint8_t byte = 0;
                for (int j = 0; j < NUM_VALUE_8; ++j) {
                    if (tmp_data[i * NUM_VALUE_8 + j]) {
                        byte |= (1 << j);
                    }
                }
                packed_data[i] = byte;
            }
            tout.second.copy_(packed);
            ToOperand(tout.second, tout.first, out.dtype);
        }
    } else {
        tout.second.copy_(tmp_result);
        ToOperand(tout.second, tout.first, out.dtype);
    }
}

static void Compare(const TensorData& out, const TensorData& self, const TensorData& other, CmpOperationType operation,
                    CmpModeType mode)
{
    CompareImpl(out, From(self).second, From(other).second, operation, mode);
}

static void Cmps(const TensorData& out, const TensorData& self, const Element& elem, CmpOperationType operation,
                 CmpModeType mode)
{
    CompareImpl(out, From(self).second, From(elem), operation, mode);
}

#define DEFINE_BINARY_PAIR_OPS(Name, bop)                                                          \
    static void Pair##Name(const TensorData& out, const TensorData& self, const TensorData& other) \
    {                                                                                              \
        auto big = self, small = other;                                                            \
        if (self.shape < other.shape) {                                                            \
            big = other, small = self;                                                             \
        }                                                                                          \
        auto tout = From(out);                                                                     \
        std::vector<int64_t> offset(self.shape.size(), 0);                                         \
        auto tbig = View(tout.second, big.shape, offset);                                          \
        tbig.copy_(From(big).second);                                                              \
        auto tsmall = View(tout.second, small.shape, offset);                                      \
        torch::bop(tsmall, tsmall, From(small).second);                                            \
        ToOperand(tout.second, tout.first, out.dtype);                                             \
    }

DEFINE_BINARY_PAIR_OPS(Sum, add_out)
DEFINE_BINARY_PAIR_OPS(Max, max_out)
DEFINE_BINARY_PAIR_OPS(Min, min_out)
DEFINE_BINARY_PAIR_OPS(Prod, mul_out)

static void NanBinary(const TensorData& out, const TensorData& lhs, const TensorData& rhs, bool maximum, bool pair)
{
    auto dst = From(out);
    if (!pair) {
        auto a = From(lhs).second;
        auto b = From(rhs).second;
        ToOperand(maximum ? torch::fmax(a, b) : torch::fmin(a, b), dst.first, out.dtype);
        return;
    }
    const auto& big = lhs.shape < rhs.shape ? rhs : lhs;
    const auto& small = lhs.shape < rhs.shape ? lhs : rhs;
    std::vector<int64_t> offsets(out.shape.size(), 0);
    View(dst.second, big.shape, offsets).copy_(From(big).second);
    auto common = View(dst.second, small.shape, offsets);
    auto other = From(small).second;
    common.copy_(maximum ? torch::fmax(common, other) : torch::fmin(common, other));
    ToOperand(dst.second, dst.first, out.dtype);
}

static void NanScalar(const TensorData& out, const TensorData& self, const Element& scalar, bool maximum)
{
    auto src = From(self).second;
    auto dst = From(out);
    const auto value = scalar.GetDataType() == DT_FP32 ? at::Scalar(static_cast<float>(scalar.GetFloatData())) :
                                                         From(scalar);
    auto other = torch::scalar_tensor(value, src.options());
    ToOperand(maximum ? torch::fmax(src, other) : torch::fmin(src, other), dst.first, out.dtype);
}

static void NanReduce(const TensorData& out, const TensorData& index, const TensorData& self, int axis, bool maximum,
                      int64_t indexOffset, bool finalize, bool propagateNan, bool preferSignedZero)
{
    auto src = From(self).second;
    const auto identity = maximum ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const auto invalid = finalize ? 0 : std::numeric_limits<int32_t>::max();
    const bool arg = index.dataPtr != nullptr;
    torch::Tensor value;
    torch::Tensor indices;
    if (src.size(axis) == 0) {
        const auto& shape = arg ? index.shape : out.shape;
        value = torch::full(shape, !arg ? nan : identity, src.options());
        if (arg) {
            indices = torch::full(shape, invalid, src.options().dtype(torch::kInt32));
        }
    } else if (propagateNan) {
        auto [reduced, idx] = maximum ? torch::max(src, axis, true) : torch::min(src, axis, true);
        value = reduced;
        if (preferSignedZero) {
            const auto negative = torch::signbit(src);
            const auto preferred = src.eq(0) & (maximum ? ~negative : negative);
            const auto usePreferred = value.eq(0) & preferred.any(axis, true);
            idx = torch::where(usePreferred, torch::argmax(preferred.to(torch::kInt32), axis, true), idx);
            const auto zero = torch::zeros_like(value);
            value = torch::where(usePreferred, maximum ? zero : -zero, value);
        }
        indices = idx + indexOffset;
    } else {
        const auto valid = ~torch::isnan(src);
        const auto clean = torch::where(valid, src, identity);
        value = maximum ? torch::amax(clean, {axis}, true) : torch::amin(clean, {axis}, true);
        const auto any = valid.any(axis, true);
        if (arg) {
            // Compare with the original input so a real infinity beats replaced NaNs.
            auto candidate = (valid & src.eq(value)).to(torch::kInt32);
            indices = torch::where(any, torch::argmax(candidate, axis, true) + indexOffset, invalid);
        } else {
            // Torch reductions keep an input zero's sign on ties. Match extrema's
            // mixed-zero rule without letting NaNs or nonzero values choose the sign.
            const auto negative = torch::signbit(src);
            const auto preferredZero = src.eq(0) & (maximum ? ~negative : negative);
            const auto hasPreferredZero = preferredZero.any(axis, true);
            const auto negativeZero = maximum ? ~hasPreferredZero : hasPreferredZero;
            const auto zero = torch::zeros_like(value);
            value = torch::where(value.eq(0), torch::where(negativeZero, -zero, zero), value);
            value = torch::where(any, value, nan);
        }
    }
    if (out.dataPtr != nullptr) {
        ToOperand(value, From(out).first, out.dtype);
    }
    if (arg) {
        ToOperand(indices.to(torch::kInt32), From(index).first, index.dtype);
    }
}

static void NanPairArg(const TensorData& out, const TensorData& index, const TensorData& lhs,
                       const TensorData& lhsIndex, const TensorData& rhs, const TensorData& rhsIndex, bool maximum,
                       bool finalize, bool propagateNan, bool preferSignedZero)
{
    auto a = From(lhs).second;
    auto b = From(rhs).second;
    auto ai = From(lhsIndex).second;
    auto bi = From(rhsIndex).second;
    auto earlier = ai.le(bi);
    auto takeA = (maximum ? a.gt(b) : a.lt(b)) | (a.eq(b) & earlier);
    if (preferSignedZero) {
        const auto aNegative = torch::signbit(a);
        const auto oppositeZeros = a.eq(0) & b.eq(0) & aNegative.ne(torch::signbit(b));
        takeA = torch::where(oppositeZeros, maximum ? ~aNegative : aNegative, takeA);
    }
    if (propagateNan) {
        const auto aNan = torch::isnan(a);
        const auto bNan = torch::isnan(b);
        takeA = takeA | (aNan & (~bNan | earlier));
    }
    const auto invalid = std::numeric_limits<int32_t>::max();
    takeA = bi.eq(invalid) | (ai.ne(invalid) & takeA);
    ToOperand(torch::where(takeA, a, b), From(out).first, out.dtype);
    auto selected = torch::where(takeA, ai, bi);
    if (finalize) {
        selected = torch::where(selected.eq(invalid), 0, selected);
    }
    ToOperand(selected, From(index).first, index.dtype);
}

std::vector<int64_t> GenAxesForTranspose(const int64_t offset, const std::vector<int64_t>& base)
{
    std::vector<int64_t> axes;
    for (int64_t i = 0; i < offset; i++) {
        axes.push_back(i);
    }
    for (auto x : base) {
        axes.push_back(x + offset);
    }
    return axes;
}

static inline int64_t alignup(int64_t x, int64_t align) { return (x + (align - 1)) & ~(align - 1); }

static void FormatND2NZ(const TensorData& out, const TensorData& self)
{
    auto& shape = self.shape;
    ASSERT(CalculatorErrorScene::FORMAT_ND2NZ_RANK_LT_2, shape.size() >= 0x2)
        << "Input tensor must have at least 2 dimensions";

    int64_t ndim = shape.size();
    int64_t m = shape[ndim - 0x2];
    int64_t m0 = 16; // m0 16
    int64_t padm = alignup(m, m0);
    auto tself_pair = From(self);
    // Under mixed call paths, FP4 shape metadata may still be packed in some places.
    // Use actual float-view tensor width as source of truth for ND<->NZ transform.
    int64_t nFloat = tself_pair.second.size(tself_pair.second.dim() - 1);
    int64_t nPacked = LastDimPackedCount(nFloat, self.dtype);
    int64_t n0Packed = BLOCK_SIZE / BytesOf(self.dtype);
    int64_t padnPacked = alignup(nPacked, n0Packed);
    int64_t padnFloat = LastDimFloatCount(padnPacked, self.dtype);
    int64_t n1 = padnPacked / n0Packed;
    int64_t n0Float = LastDimFloatCount(n0Packed, self.dtype);

    auto tself = tself_pair.second.reshape({-1, m, nFloat}); // [b, m1*m0, n1*n0] in float elems
    if (padm != m || padnPacked != nPacked) {
        tself = torch::constant_pad_nd(tself, {0, padnFloat - nFloat, 0, padm - m}, 0); // [b, padm, padn]
    }

    tself = tself.reshape({-1, padm, n1, n0Float}); // [b, padm, n1, n0]
    tself = tself.permute({0, 0x2, 1, 0x3});        // [b, n1, padm, n0]

    std::vector<int64_t> nzShape(shape.begin(), shape.end() - 2); // remove last 2 dim, keep only batch dims
    nzShape.push_back(padm);
    nzShape.push_back(IsFp4PackedDtype(self.dtype) ? padnFloat : padnPacked);
    tself = tself.reshape(nzShape); // [b, padm, padn]
    auto tout = From(out);
    ToOperand(tself, tout.first, out.dtype);
}

static void FormatNZ2ND(const TensorData& out, const TensorData& self)
{
    auto& shape = self.shape;
    ASSERT(CalculatorErrorScene::FORMAT_NZ2ND_RANK_LT_2, shape.size() >= 0x2)
        << "Input tensor must have at least 2 dimensions";

    auto tself_pair = From(self);
    auto tself = tself_pair.second; // [b, m1*m0, n1*n0]
    int64_t ndim = shape.size();
    int64_t m = shape[ndim - 0x2];
    int64_t n0Packed = BLOCK_SIZE / BytesOf(self.dtype);
    int64_t n0Float = LastDimFloatCount(n0Packed, self.dtype);
    // Trans() may expand FP4 last dim to logical width while NZ storage last dim is
    // alignup(packed, n0Packed) (see FormatND2NZ). Using unpacked nPacked alone yields n1==0.
    int64_t selfLastFloat = tself.size(tself.dim() - 1);
    int64_t nPackedUnc = LastDimPackedCount(selfLastFloat, self.dtype);
    int64_t nPacked = IsFp4PackedDtype(self.dtype) ? alignup(nPackedUnc, n0Packed) : nPackedUnc;
    int64_t n1 = nPacked / n0Packed;

    tself = tself.reshape({-1, n1, m, n0Float}); // [b, n1, m1*m0, n0]
    tself = tself.permute({0, 0x2, 1, 0x3});     // [b, m1*m0, n1, n0]
    tself = tself.reshape(shape);                // [b, m1*m0, n1*n0] float elems

    std::vector<int64_t> offset(ndim, 0);
    auto tout = From(out);
    auto view = View(tself, out.shape, offset);
    tout.second.copy_(view);
    ToOperand(tout.second, tout.first, out.dtype);
}

// Conv tail tiles: the bias (BT) covers only the valid N columns of the aligned cube tile. After
// InferParamIndex normalizes operand valid shapes to full, bias N can be smaller than the matmul
// result N; emulate the fixpipe by applying bias to the first biasN columns only.
static void AddBiasClampedToN(torch::Tensor& result, const torch::Tensor& bias)
{
    auto biasN = bias.size(-1);
    if (biasN >= result.size(-1)) {
        result.add_(bias);
    } else {
        result.slice(-1, 0, biasN).add_(bias);
    }
}

static void MatmulMultiDataLoad(torch::Tensor& out, const torch::Tensor& lhs, const torch::Tensor& rhs,
                                const torch::Tensor& bias, int64_t kstep)
{
    auto shapeL = lhs.sizes().vec();
    auto shapeR = rhs.sizes().vec();
    auto offsetL = std::vector<int64_t>(shapeL.size(), 0);
    auto offsetR = std::vector<int64_t>(shapeR.size(), 0);
    int64_t kdimL = shapeL.size() - 1;
    int64_t kdimR = shapeR.size() - 0x2;
    int64_t k = shapeL[kdimL];
    auto biasShape = bias.defined() ? bias.sizes().vec() : std::vector<int64_t>{};
    for (int64_t offset = 0; offset < k; offset += kstep) {
        shapeL[kdimL] = std::min(kstep, k - offset);
        shapeR[kdimR] = std::min(kstep, k - offset);
        offsetL[kdimL] = offset;
        offsetR[kdimR] = offset;
        auto viewL = View(lhs, shapeL, offsetL);
        auto viewR = View(rhs, shapeR, offsetR);
        out.add_(torch::matmul(viewL, viewR));
    }
    if (biasShape.size() == 0x2) {
        AddBiasClampedToN(out, bias);
    }
}

static void QuantExecute(torch::Tensor& tout, const TensorData* scalePtr, uint64_t scale, int relu)
{
    if (relu == 1) {
        tout.relu_();
    }
    if (scale != 0) {
        uint32_t low32 = static_cast<uint32_t>(scale & 0xFFFFE000);
        float scaleValue = 0.0;
        memcpy_s(&scaleValue, sizeof(float), &low32, sizeof(float));
        tout.mul_(scaleValue);
    } else if (scalePtr != nullptr) {
        auto scaleTensor = From(*scalePtr);
        auto scaleU32 = scaleTensor.second.to(torch::kInt32);
        auto* u32Data = scaleU32.data_ptr<int32_t>();
        auto scaleF32 = torch::from_blob(reinterpret_cast<float*>(u32Data), scaleU32.sizes(),
                                         torch::TensorOptions().dtype(torch::kFloat32))
                            .clone();
        tout.mul_(scaleF32);
    }
}

static void QuantPreCompute(const TensorData& out, const TensorData& self, const TensorData* scalePtr, uint64_t scale,
                            int relu)
{
    ASSERT(CalculatorErrorScene::QUANTPRECOMPUTE_NULL_DATAPTR, out.dataPtr != nullptr && self.dataPtr != nullptr);
    ASSERT(CalculatorErrorScene::QUANTPRECOMPUTE_DTYPE_MISMATCH,
           out.dtype == DataType::DT_FP16 && self.dtype == DataType::DT_INT32);
    auto tself = From(self);
    auto tout = From(out);
    auto dtype = tout.second.scalar_type();
    auto calcType = dtype;
    if (dtype == torch::kFloat16 || dtype == torch::kBFloat16) {
        calcType = torch::kFloat;
        tout.second = tout.second.to(calcType);
    }
    tout.second.copy_(tself.second);
    QuantExecute(tout.second, scalePtr, scale, relu);
    if (calcType != dtype) {
        tout.second = tout.second.to(dtype);
    }
    ToOperand(tout.second, tout.first, out.dtype);
}

static void CheckMXScaleBatchDims(const torch::Tensor& matrix, const torch::Tensor& scale, const std::string& scaleName)
{
    ASSERT(CalculatorErrorScene::MATMUL_INPUT_SHAPE_MISMATCH, scale.dim() == matrix.dim() + 1)
        << "MX " << scaleName << " dim must equal its paired matrix dim plus 1, matrix dim: " << matrix.dim()
        << ", scale dim: " << scale.dim();
    const int64_t batchDim = matrix.dim() - 0x2;
    for (int64_t dim = 0; dim < batchDim; ++dim) {
        ASSERT(CalculatorErrorScene::MATMUL_INPUT_SHAPE_MISMATCH, scale.size(dim) == matrix.size(dim))
            << "MX " << scaleName << " batch dim " << dim
            << " must equal its paired matrix batch dim, matrix: " << matrix.size(dim)
            << ", scale: " << scale.size(dim);
    }
}

static torch::Tensor BuildMXScaleForA(const torch::Tensor& scaleA, const torch::Tensor& matrixA, bool scaleATrans)
{
    CheckMXScaleBatchDims(matrixA, scaleA, "scale_a");
    const int64_t mSize = matrixA.size(-0x2);
    const int64_t kSize = matrixA.size(-1);
    torch::Tensor merged;
    if (!scaleATrans) {
        // test reference: scale_a.flatten(-2, -1)
        ASSERT(CalculatorErrorScene::MATMUL_INPUT_SHAPE_MISMATCH, scaleA.size(-0x3) == mSize && scaleA.size(-1) == 0x2)
            << "MX scale_a shape mismatch, expected [..., M, K/64, 2], got M: " << scaleA.size(-0x3)
            << ", inner dim: " << scaleA.size(-1);
        merged = scaleA.flatten(-0x2, -1);
    } else {
        // test reference: scale_a.transpose(-3, -2).flatten(-2, -1)
        ASSERT(CalculatorErrorScene::MATMUL_INPUT_SHAPE_MISMATCH, scaleA.size(-0x2) == mSize && scaleA.size(-1) == 0x2)
            << "MX trans scale_a shape mismatch, expected [..., K/64, M, 2], got M: " << scaleA.size(-0x2)
            << ", inner dim: " << scaleA.size(-1);
        merged = scaleA.transpose(-0x3, -0x2).flatten(-0x2, -1);
    }
    auto expanded = merged.repeat_interleave(0x20, -1);
    ASSERT(CalculatorErrorScene::MATMUL_INPUT_SHAPE_MISMATCH, expanded.size(-1) >= kSize)
        << "MX scale_a expanded K is smaller than matrix K, got " << expanded.size(-1) << ", expect at least " << kSize;
    return expanded.narrow(-1, 0, kSize);
}

static torch::Tensor BuildMXScaleForB(const torch::Tensor& scaleB, const torch::Tensor& matrixB, bool scaleBTrans)
{
    CheckMXScaleBatchDims(matrixB, scaleB, "scale_b");
    const int64_t kSize = matrixB.size(-0x2);
    const int64_t nSize = matrixB.size(-1);
    torch::Tensor merged;
    if (!scaleBTrans) {
        // test reference: scale_b.transpose(-3, -2).flatten(-2, -1).transpose(-2, -1)
        ASSERT(CalculatorErrorScene::MATMUL_INPUT_SHAPE_MISMATCH, scaleB.size(-0x2) == nSize && scaleB.size(-1) == 0x2)
            << "MX scale_b shape mismatch, expected [..., K/64, N, 2], got N: " << scaleB.size(-0x2)
            << ", inner dim: " << scaleB.size(-1);
        merged = scaleB.transpose(-0x3, -0x2).flatten(-0x2, -1).transpose(-0x2, -1);
    } else {
        // test reference: scale_b.flatten(-2, -1).transpose(-2, -1)
        ASSERT(CalculatorErrorScene::MATMUL_INPUT_SHAPE_MISMATCH, scaleB.size(-0x3) == nSize && scaleB.size(-1) == 0x2)
            << "MX trans scale_b shape mismatch, expected [..., N, K/64, 2], got N: " << scaleB.size(-0x3)
            << ", inner dim: " << scaleB.size(-1);
        merged = scaleB.flatten(-0x2, -1).transpose(-0x2, -1);
    }
    auto expanded = merged.repeat_interleave(0x20, -0x2);
    ASSERT(CalculatorErrorScene::MATMUL_INPUT_SHAPE_MISMATCH, expanded.size(-0x2) >= kSize)
        << "MX scale_b expanded K is smaller than matrix K, got " << expanded.size(-0x2) << ", expect at least "
        << kSize;
    return expanded.narrow(-0x2, 0, kSize);
}

static void MatMul(const TensorData& out, const TensorData& self, const TensorData& other, const TensorData* acc,
                   MatMulParam& param)
{
    auto tout = From(out);
    auto dtype = tout.second.scalar_type();
    auto calcType = dtype;
    if (dtype == torch::kFloat16 || dtype == torch::kBFloat16) {
        calcType = torch::kFloat;
        tout.second = tout.second.to(calcType);
    }
    // MX量化matmul必须用浮点计算域: 整数输出(如INT8量化)时MX scale小于1会被整型截断为0(如e8m0的2^-3), B侧乘0导致输出全0
    if (!at::isFloatingType(calcType) && (param.aScalePtr != nullptr || param.bScalePtr != nullptr)) {
        calcType = torch::kFloat;
        tout.second = tout.second.to(calcType);
    }

    auto tself = From(self);
    auto tother = From(other);
    std::pair<torch::Tensor, torch::Tensor> bias_tensor;
    if (param.biasPtr != nullptr) {
        bias_tensor = From(*param.biasPtr);
    }
    if (acc) {
        tout.second.copy_(From(*acc).second);
    } else {
        tout.second.zero_();
    }
    if (param.aTrans) {
        tself.second.transpose_(-1, AXIS_TO_LAST);
    }
    if (param.bTrans) {
        tother.second.transpose_(-1, AXIS_TO_LAST);
    }
    if (tself.second.scalar_type() != calcType) {
        tself.second = tself.second.to(calcType);
    }
    if (tother.second.scalar_type() != calcType) {
        tother.second = tother.second.to(calcType);
    }
    if (param.aScalePtr != nullptr && param.bScalePtr != nullptr) {
        auto taScale = From(*param.aScalePtr).second.to(calcType);
        auto tbScale = From(*param.bScalePtr).second.to(calcType);

        const int64_t aDim = tself.second.dim();
        const int64_t bDim = tother.second.dim();
        ASSERT(CalculatorErrorScene::MATMUL_INPUT_SHAPE_MISMATCH, aDim >= 0x2 && aDim <= 0x4 && bDim == aDim)
            << "MX MatMul matrix dim must be 2, 3 or 4, and A/B dim must be equal. A dim: " << aDim
            << ", B dim: " << bDim;
        auto aScaleExpanded = BuildMXScaleForA(taScale, tself.second, param.aScaleTrans);
        auto bScaleExpanded = BuildMXScaleForB(tbScale, tother.second, param.bScaleTrans);
        tself.second = tself.second.mul(aScaleExpanded);
        tother.second = tother.second.mul(bScaleExpanded);
    }
    if (!param.kStep || param.kStep == tself.second.size(-1)) {
        auto result = torch::matmul(tself.second, tother.second);
        if (param.biasPtr != nullptr) {
            AddBiasClampedToN(result, bias_tensor.second);
        }
        tout.second.add_(result);
    } else {
        MatmulMultiDataLoad(tout.second, tself.second, tother.second, bias_tensor.second, param.kStep);
    }
    if (self.dtype == DataType::DT_INT8 && out.dtype == DataType::DT_FP16 &&
        (param.scale != 0 || param.scalePtr != nullptr)) {
        QuantExecute(tout.second, param.scalePtr, param.scale, param.relu);
    }
    if (calcType != dtype) {
        if (!c10::isFloatingType(dtype)) {
            // 量化输出按最近邻取整, 与fixpipe量化语义对齐(直接截断会在量化边界产生±1偏差)
            tout.second = torch::round(tout.second).to(dtype);
        } else {
            tout.second = tout.second.to(dtype);
        }
    }
    ToOperand(tout.second, tout.first, out.dtype);
}

constexpr int64_t CONV_FMT_ND = 0;
constexpr int64_t CONV_FMT_NC1HWC0 = 2;
constexpr int64_t CONV_FMT_NDC1HWC0 = 3;
constexpr int64_t CONV_FMT_FRACTAL_Z = 4;
constexpr int64_t CONV_FMT_FRACTAL_Z_3D = 5;
constexpr int64_t CONV_N0 = 16;

static torch::Tensor ConvNchwToNc1hwc0(const torch::Tensor& in, int64_t c1, int64_t c0, int64_t hT, int64_t wT,
                                       int64_t groups = 1)
{
    auto s = in.sizes().vec();
    auto t = torch::zeros({s[0], c1 * c0, hT, wT}, in.options());
    if (groups > 1) {
        // arch32 group layout: c1 = groups * c1PerGroup blocks, block (g, j) holds group g's channels
        // [j * c0, j * c0 + c0); a plain contiguous copy would put both groups' channels into block 0
        int64_t c1pg = c1 / groups;
        int64_t cinPG = s[1] / groups;
        auto tG = t.view({s[0], groups, c1pg * c0, hT, wT});
        for (int64_t g = 0; g < groups; g++) {
            tG.select(1, g)
                .slice(1, 0, cinPG)
                .slice(0x2, 0, s[0x2])
                .slice(0x3, 0, s[0x3])
                .copy_(in.slice(1, g * cinPG, (g + 1) * cinPG));
        }
    } else {
        t.slice(1, 0, s[1]).slice(0x2, 0, s[0x2]).slice(0x3, 0, s[0x3]).copy_(in);
    }
    t = t.view({s[0], c1, c0, hT, wT});
    return t.permute({0, 1, 3, 4, 2});
}

static torch::Tensor ConvNc1hwc0ToNchw(const torch::Tensor& in, int64_t groups = 1, int64_t chPG = 0)
{
    auto t = in.permute({0, 1, 4, 2, 3});
    auto s = t.sizes().vec();
    if (groups > 1 && chPG > 0) {
        // gather group-blocked NZ back to compact ND: out channel g * chPG + j * c0 + l <- block (g, j)[l];
        // the plain reshape keeps per-group padding slots which a slice(1, 0, total) would truncate
        int64_t c1pg = s[1] / groups;
        int64_t c0 = s[2];
        auto out = torch::zeros({s[0], groups * chPG, s[3], s[4]}, t.options());
        auto tG = t.reshape({s[0], groups, c1pg * c0, s[3], s[4]});
        for (int64_t g = 0; g < groups; g++) {
            for (int64_t j = 0; j < c1pg; j++) {
                int64_t validL = std::min<int64_t>(c0, chPG - j * c0);
                if (validL <= 0) {
                    break;
                }
                out.slice(1, g * chPG + j * c0, g * chPG + j * c0 + validL)
                    .copy_(tG.select(1, g).slice(1, j * c0, j * c0 + validL));
            }
        }
        return out;
    }
    return t.reshape({s[0], s[1] * s[2], s[3], s[4]});
}

static torch::Tensor ConvNcdhwToNdc1hwc0(const torch::Tensor& in, int64_t c1, int64_t c0, int64_t groups = 1)
{
    auto s = in.sizes().vec();
    auto t = torch::constant_pad_nd(in, {0, 0, 0, 0, 0, 0, 0, c1 * c0 - s[1], 0, 0}, 0);
    if (groups > 1) {
        int64_t c1pg = c1 / groups;
        int64_t cinPG = s[1] / groups;
        auto tG = t.view({s[0], s[2], groups, c1pg * c0, s[3], s[4]});
        for (int64_t g = 0; g < groups; g++) {
            tG.select(0x2, g).slice(1, 0, cinPG).copy_(in.slice(1, g * cinPG, (g + 1) * cinPG));
        }
    }
    t = t.view({s[0], s[2], c1, c0, s[3], s[4]});
    return t.permute({0, 1, 2, 4, 5, 3});
}

static torch::Tensor ConvNdc1hwc0ToNcdhw(const torch::Tensor& in, int64_t groups = 1, int64_t chPG = 0)
{
    auto t = in.permute({0, 2, 5, 1, 3, 4});
    auto s = t.sizes().vec();
    if (groups > 1 && chPG > 0) {
        int64_t c1pg = s[1] / groups;
        int64_t c0 = s[2];
        auto out = torch::zeros({s[0], groups * chPG, s[3], s[4], s[5]}, t.options());
        auto tG = t.reshape({s[0], s[3], groups, c1pg * c0, s[4], s[5]});
        for (int64_t g = 0; g < groups; g++) {
            for (int64_t j = 0; j < c1pg; j++) {
                int64_t validL = std::min<int64_t>(c0, chPG - j * c0);
                if (validL <= 0) {
                    break;
                }
                out.slice(1, g * chPG + j * c0, g * chPG + j * c0 + validL)
                    .copy_(tG.select(0x2, g).slice(0x2, j * c0, j * c0 + validL));
            }
        }
        return out;
    }
    return t.reshape({s[0], s[1] * s[2], s[3], s[4], s[5]});
}

static torch::Tensor ConvNchwToFz(const torch::Tensor& in, int64_t groups, int64_t n1pg, int64_t c1pg, int64_t c0)
{
    auto s = in.sizes().vec();
    // The spatial dims may arrive as separate H/W dims (NCHW) or already flattened into a single
    // H*W dim; only their product takes part in the FZ layout.
    int64_t hw = 1;
    for (size_t i = 2; i < s.size(); ++i) {
        hw *= s[i];
    }
    // pad cout per group (n1pg * N0 each), not at the end of the whole N dim: the FZ n dim is
    // [group, n1, n0] and group g's weights must land in group g's own n-block slice
    int64_t coutPG = s[0] / groups;
    auto t = in.reshape({groups, coutPG, s[1], hw});
    t = torch::constant_pad_nd(t, {0, 0, 0, c1pg * c0 - s[1], 0, n1pg * CONV_N0 - coutPG}, 0);
    t = t.view({groups, n1pg, CONV_N0, c1pg, c0, hw});
    t = t.permute({0, 3, 5, 1, 2, 4});
    return t.reshape({groups * c1pg * hw, n1pg, CONV_N0, c0});
}

static torch::Tensor ConvFzToNchw(const torch::Tensor& fz, int64_t groups, int64_t h, int64_t w)
{
    auto s = fz.sizes().vec();
    int64_t c1pg = s[0] / (groups * h * w);
    auto t = fz.view({groups, c1pg, h, w, s[1], s[2], s[3]});
    t = t.permute({0, 4, 5, 1, 6, 2, 3});
    return t.reshape({groups * s[1] * s[2], c1pg * s[3], h, w});
}

static torch::Tensor ConvNcdhwToFz3d(const torch::Tensor& in, int64_t groups, int64_t n1pg, int64_t c1pg, int64_t c0)
{
    auto s = in.sizes().vec();
    // pad cout per group, mirroring ConvNchwToFz
    int64_t coutPG = s[0] / groups;
    auto t = in.view({groups, coutPG, s[1], s[2], s[3], s[4]});
    t = torch::constant_pad_nd(t, {0, 0, 0, 0, 0, 0, 0, c1pg * c0 - s[1], 0, n1pg * CONV_N0 - coutPG, 0, 0}, 0);
    t = t.view({groups, n1pg, CONV_N0, c1pg, c0, s[2], s[3], s[4]});
    t = t.permute({0, 5, 3, 6, 7, 1, 2, 4});
    return t.reshape({groups * c1pg * s[2] * s[3] * s[4], n1pg, CONV_N0, c0});
}

static torch::Tensor ConvFz3dToNcdhw(const torch::Tensor& fz, int64_t groups, int64_t d, int64_t h, int64_t w)
{
    auto s = fz.sizes().vec();
    int64_t c1pg = s[0] / (groups * d * h * w);
    auto t = fz.view({groups, d, c1pg, h, w, s[1], s[2], s[3]});
    t = t.permute({0, 5, 6, 3, 7, 1, 2, 4});
    return t.reshape({groups * s[1] * s[2], c1pg * s[3], d, h, w});
}

static void Conv(const TensorData& out, const TensorData& fmap, const TensorData& weight, const TensorData* bias,
                 ConvParam& param)
{
    auto tout = From(out);
    auto dtype = tout.second.scalar_type();
    auto calcType = (dtype == torch::kFloat16 || dtype == torch::kBFloat16) ? torch::kFloat : dtype;
    bool is3d = param.isConv3D != 0;

    auto x = From(fmap).second;
    if (param.fmapFormat == CONV_FMT_NC1HWC0) {
        x = ConvNc1hwc0ToNchw(x);
    } else if (param.fmapFormat == CONV_FMT_NDC1HWC0) {
        x = ConvNdc1hwc0ToNcdhw(x);
    }
    auto w = From(weight).second;
    if (param.weightFormat == CONV_FMT_FRACTAL_Z) {
        w = ConvFzToNchw(w, param.groups, param.kernelSize[0], param.kernelSize[1]);
    } else if (param.weightFormat == CONV_FMT_FRACTAL_Z_3D) {
        w = ConvFz3dToNcdhw(w, param.groups, param.kernelSize[0], param.kernelSize[1], param.kernelSize[2]);
    }
    x = x.to(calcType);
    w = w.to(calcType);
    torch::Tensor b;
    if (bias != nullptr) {
        b = From(*bias).second.to(calcType).reshape({-1});
        if (param.groups > 1) {
            // w is group-blocked and per-group padded along cout ([g, n1, n0] flattened); slicing the
            // first b.numel() rows would keep group 0's block only. Keep w padded and pad the bias
            // per group to match w's padded cout rows instead.
            int64_t rowsPG = w.size(0) / param.groups;
            int64_t coutPG = b.numel() / param.groups;
            auto bPad = torch::zeros({w.size(0)}, b.options());
            for (int64_t g = 0; g < param.groups; g++) {
                bPad.slice(0, g * rowsPG, g * rowsPG + coutPG).copy_(b.slice(0, g * coutPG, (g + 1) * coutPG));
            }
            b = bPad;
        } else if (w.size(0) > b.numel()) {
            w = w.slice(0, 0, b.numel());
        }
    }
    namespace F = torch::nn::functional;
    torch::Tensor r;
    if (is3d) {
        x = torch::constant_pad_nd(x,
                                   {param.paddings[2], param.paddings[3], param.paddings[0], param.paddings[1],
                                    param.paddings[4], param.paddings[5]},
                                   0);
        r = F::conv3d(x, w,
                      F::Conv3dFuncOptions()
                          .bias(b)
                          .stride({param.strides[2], param.strides[0], param.strides[1]})
                          .padding({0, 0, 0})
                          .dilation({param.dilations[2], param.dilations[0], param.dilations[1]})
                          .groups(param.groups));
    } else {
        x = torch::constant_pad_nd(x, {param.paddings[2], param.paddings[3], param.paddings[0], param.paddings[1]}, 0);
        r = F::conv2d(x, w,
                      F::Conv2dFuncOptions()
                          .bias(b)
                          .stride({param.strides[0], param.strides[1]})
                          .padding({0, 0})
                          .dilation({param.dilations[0], param.dilations[1]})
                          .groups(param.groups));
    }
    if (param.reluType == 1) {
        r = torch::relu(r);
    }
    if (param.outFormat == CONV_FMT_NC1HWC0) {
        auto os = tout.second.sizes().vec();
        r = r.slice(1, 0, os[1] * os[0x4]).slice(0x2, 0, os[0x2]).slice(0x3, 0, os[0x3]);
        tout.second.copy_(ConvNchwToNc1hwc0(r, os[1], os[4], os[2], os[3], param.groups));
    } else if (param.outFormat == CONV_FMT_NDC1HWC0) {
        auto os = tout.second.sizes().vec();
        r = r.slice(1, 0, os[0x2] * os[0x5]).slice(0x3, 0, os[0x3]).slice(0x4, 0, os[0x4]);
        tout.second.copy_(ConvNcdhwToNdc1hwc0(r, os[2], os[5], param.groups));
    } else {
        tout.second.copy_(r);
    }
    ToOperand(tout.second, tout.first, out.dtype);
}

// Fit a conversion result to a dst view whose shape may differ in both directions: per-group tile
// outputs carry aligned padding the sliced dst view does not span (clamp down), while a dst whose
// valid shape was cleared by InferParamIndex may span padding beyond the result (pad up with zeros).
static torch::Tensor FitToDstView(const torch::Tensor& r, const torch::Tensor& dst)
{
    auto rs = r.sizes().vec();
    auto ds = dst.sizes().vec();
    bool needPad = false;
    for (size_t i = 0; i < rs.size() && i < ds.size(); i++) {
        if (rs[i] < ds[i]) {
            needPad = true;
            break;
        }
    }
    auto t = r;
    if (needPad) {
        std::vector<int64_t> padList;
        for (int64_t i = static_cast<int64_t>(rs.size()) - 1; i >= 0; i--) {
            int64_t dstDim = i < static_cast<int64_t>(ds.size()) ? ds[i] : rs[i];
            padList.push_back(0);
            padList.push_back(dstDim > rs[i] ? dstDim - rs[i] : 0);
        }
        t = torch::constant_pad_nd(t, padList, 0);
    }
    for (size_t i = 0; i < rs.size() && i < ds.size(); i++) {
        if (rs[i] > ds[i]) {
            t = t.slice(i, 0, ds[i]);
        }
    }
    return t;
}

static void FormatTransConv(const TensorData& out, const TensorData& self, int64_t srcFmt, int64_t dstFmt,
                            int64_t group)
{
    auto tout = From(out);
    auto tself = From(self).second;
    auto os = tout.second.sizes().vec();
    auto ss = tself.sizes().vec();
    if (srcFmt == CONV_FMT_ND && dstFmt == CONV_FMT_NC1HWC0) {
        tout.second.copy_(ConvNchwToNc1hwc0(tself, os[1], os[4], os[2], os[3], group));
    } else if (srcFmt == CONV_FMT_NC1HWC0 && dstFmt == CONV_FMT_ND) {
        auto src = tself;
        // Merged leaf layout is [N, C1, H, W*C0]; split the last axis back to [N, C1, H, W, C0]
        // so the 5D NC1HWC0 -> NCHW reference can consume it.
        int64_t c0 = BLOCK_SIZE / BytesOf(self.dtype);
        if (c0 > 0 && src.dim() == 4 && src.size(3) > 0 && src.size(3) % c0 == 0) {
            src = src.reshape({src.size(0), src.size(1), src.size(2), src.size(3) / c0, c0});
        }
        tout.second.copy_(FitToDstView(ConvNc1hwc0ToNchw(src, group, group > 1 ? os[1] / group : 0), tout.second));
    } else if (srcFmt == CONV_FMT_ND && dstFmt == CONV_FMT_NDC1HWC0) {
        tout.second.copy_(ConvNcdhwToNdc1hwc0(tself, os[2], os[5], group));
    } else if (srcFmt == CONV_FMT_NDC1HWC0 && dstFmt == CONV_FMT_ND) {
        tout.second.copy_(FitToDstView(ConvNdc1hwc0ToNcdhw(tself, group, group > 1 ? os[1] / group : 0), tout.second));
    } else if (srcFmt == CONV_FMT_ND && dstFmt == CONV_FMT_FRACTAL_Z) {
        int64_t c1pg = (ss[1] + os[3] - 1) / os[3];
        auto r = ConvNchwToFz(tself, group, os[1], c1pg, os[3]);
        if (r.size(0) == tout.second.size(0)) {
            tout.second.copy_(r);
        } else {
            torch::Tensor padded = torch::zeros(tout.second.sizes(), tout.second.options());
            padded.slice(0, 0, r.size(0)).copy_(r);
            tout.second.copy_(padded);
        }
    } else if (srcFmt == CONV_FMT_FRACTAL_Z && dstFmt == CONV_FMT_ND) {
        auto r = ConvFzToNchw(tself, group, os[2], os[3]);
        tout.second.copy_(r.slice(0, 0, os[0]).slice(1, 0, os[1]));
    } else if (srcFmt == CONV_FMT_ND && dstFmt == CONV_FMT_FRACTAL_Z_3D) {
        int64_t c1pg = os[0] / (group * ss[2] * ss[3] * ss[4]);
        tout.second.copy_(ConvNcdhwToFz3d(tself, group, os[1], c1pg, os[3]));
    } else if (srcFmt == CONV_FMT_FRACTAL_Z_3D && dstFmt == CONV_FMT_ND) {
        auto r = ConvFz3dToNcdhw(tself, group, os[2], os[3], os[4]);
        tout.second.copy_(r.slice(0, 0, os[0]).slice(1, 0, os[1]));
    } else {
        ASSERT(CalculatorErrorScene::FORMAT_TRANS_CONV_UNSUPPORTED, false)
            << "FormatTransConv unsupported: src=" << srcFmt << ", dst=" << dstFmt;
    }
    ToOperand(tout.second, tout.first, out.dtype);
}

static void ConvFmapND2NZ(const TensorData& out, const TensorData& self, int64_t isConv3D)
{
    auto tout = From(out);
    auto tself = From(self).second;
    auto os = tout.second.sizes().vec();
    int64_t c0 = os[os.size() - 1];
    torch::Tensor r;
    if (isConv3D != 0) {
        int64_t c1 = os[2];
        // src 的 n/d/h/w 可能被 L1_COPY_IN_CONV 按 GM 剩余范围裁剪 (batch/W 尾块), pad 0 到 dst
        // 尺寸, 与硬件 GM 越界读 pad 语义一致; 非尾块时 pad 量为 0, 行为不变
        auto padded = torch::constant_pad_nd(
            tself,
            {0, os[4] - tself.size(4), 0, os[3] - tself.size(3), 0, os[1] - tself.size(2), 0, c1 * c0 - tself.size(1),
             0, os[0] - tself.size(0)},
            0);
        padded = padded.view({os[0], os[1], c1, c0, os[3], os[4]});
        r = padded.permute({0, 1, 2, 4, 5, 3});
    } else {
        int64_t c1 = os[1];
        auto padded = torch::constant_pad_nd(
            tself,
            {0, os[3] - tself.size(3), 0, os[2] - tself.size(2), 0, c1 * c0 - tself.size(1), 0, os[0] - tself.size(0)},
            0);
        padded = padded.view({os[0], c1, c0, os[2], os[3]});
        r = padded.permute({0, 1, 3, 4, 2});
    }
    tout.second.copy_(r);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void ConvWeightND2FZ(const TensorData& out, const TensorData& self, int64_t isConv3D)
{
    auto tout = From(out);
    auto tself = From(self).second;
    auto os = tout.second.sizes().vec();
    int64_t rows = os[0];
    int64_t n1 = os[1];
    int64_t c0 = os[3];
    int64_t c1 = 0;
    int64_t kh = 0;
    int64_t kw = 0;
    int64_t kd = 1;
    if (isConv3D != 0) {
        auto s = tself.sizes().vec();
        kh = s[3];
        kw = s[4];
        kd = s[2];
        c1 = rows / (kd * kh * kw);
    } else {
        auto s = tself.sizes().vec();
        kh = s[2];
        kw = s[3];
        c1 = rows / (kh * kw);
    }
    torch::Tensor padded;
    torch::Tensor r;
    if (isConv3D != 0) {
        padded = torch::constant_pad_nd(
            tself, {0, 0, 0, 0, 0, 0, 0, c1 * c0 - tself.size(1), 0, n1 * CONV_N0 - tself.size(0)}, 0);
        padded = padded.view({n1, CONV_N0, c1, c0, kd, kh, kw});
        r = padded.permute({4, 2, 5, 6, 0, 1, 3}).reshape({rows, n1, CONV_N0, c0});
    } else {
        padded = torch::constant_pad_nd(tself,
                                        {0, 0, 0, 0, 0, c1 * c0 - tself.size(1), 0, n1 * CONV_N0 - tself.size(0)}, 0);
        padded = padded.view({n1, CONV_N0, c1, c0, kh, kw});
        r = padded.permute({2, 4, 5, 0, 1, 3}).reshape({rows, n1, CONV_N0, c0});
    }
    tout.second.copy_(r);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void ConvLoad3D(const TensorData& out, const TensorData& l1, ConvTileParam& param)
{
    auto tout = From(out);
    auto tl1 = From(l1).second.contiguous();
    auto os = tout.second.sizes().vec();
    auto ls = tl1.sizes().vec();
    int64_t c0 = ls[ls.size() - 1];
    int64_t k = os.size() > 1 ? os[1] : 0;
    int64_t curW = param.l0CutW;
    int64_t c1 = param.isConv3D != 0 ? ls[2] : ls[1];
    int64_t perD = c1 * param.filterH * param.filterW;
    int64_t hin = ls[ls.size() - 3];
    int64_t win = ls[ls.size() - 2];
    auto vals = torch::zeros({os[0], k}, tl1.options());
    for (int64_t mIdx = 0; mIdx < vals.size(0); mIdx++) {
        int64_t hLocal = mIdx / curW;
        int64_t wLocal = mIdx % curW;
        for (int64_t kIdx = 0; kIdx < k; kIdx++) {
            int64_t hw = (param.kStartPt + kIdx) / c0;
            int64_t c0i = kIdx % c0;
            int64_t dIdx = 0;
            if (param.isConv3D != 0) {
                dIdx = hw / perD;
                hw = hw % perD;
            }
            int64_t kwI = hw % param.filterW;
            int64_t rem = hw / param.filterW;
            int64_t khI = rem % param.filterH;
            int64_t c1I = rem / param.filterH;
            int64_t row = (param.l0HOffset + hLocal) * param.strideH + khI * param.dilationH - param.padTop;
            int64_t col = (param.l0WOffset + wLocal) * param.strideW + kwI * param.dilationW - param.padLeft;
            float value = 0.0f;
            if (row >= 0 && row < hin && col >= 0 && col < win) {
                if (param.isConv3D != 0) {
                    value = tl1[0][dIdx][c1I][row][col][c0i].item<float>();
                } else {
                    value = tl1[0][c1I][row][col][c0i].item<float>();
                }
            } else if (param.padValue != 0) {
                value = static_cast<float>(param.padValue);
            }
            vals[mIdx][kIdx] = value;
        }
    }
    tout.second.copy_(vals);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void ConvLoad2D(const TensorData& out, const TensorData& l1, int64_t postK, int64_t postN, int64_t isConv3D)
{
    (void)isConv3D;
    auto tout = From(out);
    auto tl1 = From(l1).second;
    auto b = tl1.permute({0, 3, 1, 2}).reshape({tl1.size(0) * tl1.size(3), tl1.size(1) * tl1.size(2)});
    tout.second.copy_(b.slice(0, postK, postK + tout.second.size(0)).slice(1, postN, postN + tout.second.size(1)));
    ToOperand(tout.second, tout.first, out.dtype);
}

static void ConvTransL0C(const TensorData& out, const TensorData& l0c, ConvL0CParam& param)
{
    auto tout = From(out);
    auto tc = From(l0c).second;
    auto os = tout.second.sizes().vec();
    int64_t dynH = param.validH;
    int64_t dynW = param.validW;
    int64_t dynN = param.validN;
    int64_t dynD = param.validD;
    if (param.copyOutMode == 0x3) {
        // dst valid shape may be unclamped for views that overflow storage; derive from the L0C tile
        dynW = param.cutW > 0 ? param.cutW : dynW;
        dynN = tc.size(1);
        dynH = tc.size(0) / dynW;
        dynD = 1; // per-tile d extent: L0 d tile is 0/1 by construction (CalL0DynValidShape / l0CTileResShape)
        // after InferParamIndex clears the L0C valid shape, tc.size(1) is the aligned N; the dst
        // region is already clamped to the valid extent, keep dynN within it
        if (tout.second.dim() >= 0x2 && dynN > tout.second.size(1)) {
            dynN = tout.second.size(1);
        }
        // W tail tile: the dst view W is the valid extent (REAL_CUT_W < the aligned cutW); shrink
        // the copy width to the dst extent, matching the device GM-side TStoreConv2DNZ2DN that
        // copies realCutW per row; otherwise copy_ fails with "The size of tensor a ... must
        // match ..." (FB200F)
        if (tout.second.dim() >= 0x2 && dynW > tout.second.size(tout.second.dim() - 1)) {
            dynW = tout.second.size(tout.second.dim() - 1);
        }
    }
    auto opts = torch::TensorOptions().dtype(torch::kLong);
    if (param.copyOutMode != 0x3) {
        // NZ2NZ dst tile spans the full c1 * c0 columns; GetValidDataView may have sliced the L0C
        // input to its valid N (group-tail tiles), restore the aligned pad columns as zeros
        int64_t fullN = os[os.size() - 1] * os[os.size() - 4];
        if (tc.size(1) < fullN) {
            auto paddedTc = torch::zeros({tc.size(0), fullN}, tc.options());
            paddedTc.slice(1, 0, tc.size(1)).copy_(tc);
            tc = paddedTc;
        }
    }
    // The L0C input carries the raw aligned layout; columns at or beyond validN are aligned
    // padding holding stale storage data, zero them so they match the hardware
    if (param.validN > 0 && param.validN < tc.size(1)) {
        tc = tc.clone();
        tc.slice(1, param.validN, tc.size(1)).zero_();
    }
    auto rows = (torch::arange(dynH, opts) * param.cutW).unsqueeze(1) + torch::arange(dynW, opts);
    rows = rows.reshape({-1});
    auto vals = tc.index_select(0, rows).slice(1, 0, dynN).view({dynH, dynW, dynN}).permute({2, 0, 1});
    if (param.reluType == 1) {
        vals = torch::relu(vals);
    }
    if (param.copyOutMode == 0x3) {
        // write only the valid region of the (possibly offset) dst view
        if (param.isConv3D != 0) {
            tout.second.slice(1, 0, dynN)
                .slice(0x2, 0, dynD)
                .slice(0x3, 0, dynH)
                .slice(0x4, 0, dynW)
                .copy_(vals.unsqueeze(1).expand({dynN, dynD, dynH, dynW}));
        } else {
            tout.second.slice(1, 0, dynN).slice(0x2, 0, dynH).slice(0x3, 0, dynW).copy_(vals);
        }
        ToOperand(tout.second, tout.first, out.dtype);
        return;
    }
    torch::Tensor r = torch::zeros(tout.second.sizes(), tout.second.options());
    int64_t c0 = os[os.size() - 1];
    int64_t c1 = os[os.size() - 4];
    auto padded = tc.index_select(0, rows).slice(1, 0, c1 * c0).reshape({dynH, dynW, c1, c0}).permute({2, 0, 1, 3});
    if (param.isConv3D != 0) {
        r.slice(0x2, 0, c1).slice(0x3, 0, dynH).slice(0x4, 0, dynW).copy_(padded.unsqueeze(0).unsqueeze(0));
    } else {
        r.slice(1, 0, c1).slice(0x2, 0, dynH).slice(0x3, 0, dynW).copy_(padded);
    }
    tout.second.copy_(r);
    ToOperand(tout.second, tout.first, out.dtype);
}

void OneHot(const TensorData& out, const TensorData& self, int numClasses)
{
    auto ret = From(out);
    auto src = From(self);
    ret.second.copy_(torch::nn::functional::one_hot(src.second.to(torch::kInt64), numClasses));
    ToOperand(ret.second, ret.first, out.dtype);
}

static void ExpandS(const TensorData& out, const Element& elem)
{
    auto tout = From(out);
    torch::full_out(tout.second, out.shape, From(elem));
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Expand(const TensorData& out, const TensorData& self)
{
    auto tself = From(self);
    if (self.shape[self.shape.size() - 1] != out.shape[out.shape.size() - 1] &&
        self.shape[self.shape.size() - 1] != 1) {
        // possible block align
        tself.second = tself.second.slice(tself.second.dim() - 1, 0, 1);
    }
    auto tout = From(out);
    ToOperand(tself.second, tout.first, out.dtype);
}
void Gather(const TensorData& out, const TensorData& params, const TensorData& indices, int64_t axis)
{
    auto tout = From(out);
    auto tparams = From(params);
    auto tindices = From(indices);
    auto paramsRank = params.shape.size();
    if (axis < 0) {
        axis += paramsRank;
    }
    ASSERT(CalculatorErrorScene::GATHER_AXIS_OUT_OF_RANGE, axis >= 0 && axis < static_cast<int64_t>(paramsRank))
        << "axis " << axis << " out of range [0, " << paramsRank << ")";
    auto idxFlat = tindices.second.to(torch::kLong).reshape({-1});
    auto gathered = tparams.second.index_select(/*dim=*/axis, /*index=*/idxFlat);
    std::vector<int64_t> outSize{};
    outSize.insert(outSize.end(), tparams.second.sizes().begin(), tparams.second.sizes().begin() + axis);
    outSize.insert(outSize.end(), tindices.second.sizes().begin(), tindices.second.sizes().end());
    outSize.insert(outSize.end(), tparams.second.sizes().begin() + axis + 1, tparams.second.sizes().end());
    tout.second = tout.second.view(outSize);
    tout.second.copy_(gathered.reshape(outSize));
    ToOperand(tout.second, tout.first, out.dtype);
}
void GatherINUBGolden(torch::Tensor& out, const torch::Tensor& params, const torch::Tensor& indices,
                      const torch::Tensor& pageTable, int64_t blockSize, int64_t axis)
{
    // ---- 基本约束：只做 CPU，不考虑 CUDA ----
    ASSERT(CalculatorErrorScene::GATHER_INUB_DEVICE_INVALID,
           params.is_cpu() && indices.is_cpu() && pageTable.is_cpu() && out.is_cpu())
        << "CPU-only: params/indices/pageTable/out must all be on CPU.";

    // ---- axis：严格等价你 golden（token 维），只允许 axis==0 ----
    if (axis < 0)
        axis += params.dim();
    ASSERT(CalculatorErrorScene::GATHER_INUB_AXIS_INVALID, axis == 0)
        << "Only axis==0 is supported to match the original golden logic.";
    ASSERT(CalculatorErrorScene::GATHER_INUB_BLOCKSIZE_INVALID, blockSize > 0) << "blockSize must be > 0.";

    // ---- 形状严格限制：indices/pageTable 只能是 [1, a] ----
    ASSERT(CalculatorErrorScene::GATHER_INUB_SHAPE_INVALID, params.dim() == 0x2)
        << "params must be [num_buffer_tokens, hidden_dim]";
    ASSERT(CalculatorErrorScene::GATHER_INUB_SHAPE_INVALID, indices.dim() == 0x2 && indices.size(0) == 1)
        << "indices must be [1, topk_count]";
    ASSERT(CalculatorErrorScene::GATHER_INUB_SHAPE_INVALID, pageTable.dim() == 0x2 && pageTable.size(0) == 1)
        << "pageTable must be [1, num_logical_blocks]";
    ASSERT(CalculatorErrorScene::GATHER_INUB_SHAPE_INVALID, out.dim() == 0x2) << "out must be [topk_count, hidden_dim]";

    const int64_t hidden_dim = params.size(1);
    const int64_t topk_count = indices.size(1);
    const int64_t num_logical_blocks = pageTable.size(1);

    ASSERT(CalculatorErrorScene::GATHER_INUB_SHAPE_INVALID, out.size(0) == topk_count && out.size(1) == hidden_dim)
        << "out must have shape [topk_count, hidden_dim]";

    // ---- dtype：indices/pageTable 必须是整数；统一转 int64（不转 params）----
    ASSERT(CalculatorErrorScene::GATHER_INUB_DTYPE_INVALID,
           indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong)
        << "indices must be int32 or int64";
    ASSERT(CalculatorErrorScene::GATHER_INUB_DTYPE_INVALID,
           pageTable.scalar_type() == at::kInt || pageTable.scalar_type() == at::kLong)
        << "pageTable must be int32 or int64";

    // out/params dtype 必须一致（index_select 不会帮你做 dtype cast）
    ASSERT(CalculatorErrorScene::GATHER_INUB_DTYPE_INVALID, out.scalar_type() == params.scalar_type())
        << "out and params must have the same dtype";

    // ---- 1) logical indices: [topk] int64 ----
    at::Tensor logical = indices.reshape({-1}).to(at::kLong);

    // ---- logical 越界检查： [0, num_logical_blocks * blockSize) ----
    const int64_t total_logical_tokens = num_logical_blocks * blockSize;
    ASSERT(CalculatorErrorScene::GATHER_INUB_LOGICAL_INDEX_INVALID, total_logical_tokens >= 0)
        << "total_logical_tokens overflow?";
    ASSERT(CalculatorErrorScene::GATHER_INUB_LOGICAL_INDEX_INVALID, logical.ge(0).all().item<bool>())
        << "logical_index < 0 exists in indices";
    ASSERT(CalculatorErrorScene::GATHER_INUB_LOGICAL_INDEX_INVALID, logical.lt(total_logical_tokens).all().item<bool>())
        << "logical_index out of range: must be < num_logical_blocks * blockSize";

    // ---- 2) pageTable: [num_logical_blocks] int64 ----
    at::Tensor pt = pageTable.reshape({-1}).to(at::kLong);
    ASSERT(CalculatorErrorScene::GATHER_INUB_PAGETABLE_NUMEL_MISMATCH, pt.numel() == num_logical_blocks)
        << "pageTable numel mismatch";

    // ---- 3) compute physical indices (完全等价 golden) ----
    // logical_block = logical / blockSize
    // offset        = logical % blockSize
    // physical_blk  = pt[logical_block]
    // physical      = physical_blk * blockSize + offset
    at::Tensor logical_block = logical.floor_divide(blockSize); // trunc div for int64
    at::Tensor offset = logical.remainder(blockSize);           // same as % for non-negative

    // 逻辑块 id 范围检查（其实 logical 已经检查过，这里更保险）
    ASSERT(CalculatorErrorScene::GATHER_INUB_LOGICAL_BLOCK_INVALID, logical_block.ge(0).all().item<bool>())
        << "logical_block_id < 0 exists";
    ASSERT(CalculatorErrorScene::GATHER_INUB_LOGICAL_BLOCK_INVALID,
           logical_block.lt(num_logical_blocks).all().item<bool>())
        << "logical_block_id out of range for pageTable";

    at::Tensor physical_block = pt.index_select(0, logical_block);
    at::Tensor physical = physical_block.mul(blockSize).add(offset); // int64

    // ---- physical 越界检查：[0, num_buffer_tokens) ----
    ASSERT(CalculatorErrorScene::GATHER_INUB_PHYSICAL_INDEX_INVALID, physical.ge(0).all().item<bool>())
        << "physical_index < 0 exists";

    // ---- 4) index_select gather: params[physical, :] -> [topk, hidden_dim] ----
    at::Tensor selected = params.index_select(0, physical); // dtype 跟 params 一样

    // 写到 out（不要求 out contiguous；copy_ 会处理）
    out.copy_(selected);
}

void GatherINUB(const TensorData& out, const TensorData& params, const TensorData& indices, const TensorData& pageTable,
                int64_t blockSize, int64_t axis)
{
    auto tout = From(out);
    auto tparams = From(params);
    auto tindices = From(indices);
    auto tpageTable = From(pageTable);
    GatherINUBGolden(tout.second, tparams.second, tindices.second, tpageTable.second, blockSize, axis);
    ToOperand(tout.second, tout.first, out.dtype);
}

void GatherInL1Golden(torch::Tensor& out, const torch::Tensor& params, const torch::Tensor& indices,
                      const torch::Tensor& pageTable, int64_t blockSize)
{
    torch::Tensor logical = indices.reshape({-1}).to(torch::kLong);
    torch::Tensor pt = pageTable.reshape({-1}).to(torch::kLong);
    torch::Tensor logical_block = logical.floor_divide(blockSize);
    torch::Tensor offset = logical.remainder(blockSize);
    torch::Tensor physical_block = torch::index_select(pt, 0, logical_block);
    torch::Tensor physical = physical_block.mul(blockSize).add(offset);
    torch::Tensor selected = torch::index_select(params, 0, physical);
    out.copy_(selected);
}

static torch::Tensor FromGatherInL1(const TensorData& data)
{
    auto tensor = torch::from_blob(data.dataPtr, data.rawShape, FromDataType(data.dtype));
    auto view = tensor.as_strided({data.shape[0], data.shape[1]}, data.stride, data.storageOffset);
    if (data.isAxisCombine) {
        view = view.transpose_(-1, AXIS_TO_LAST);
    }
    return view;
}

void GatherInL1(const TensorData& out, const TensorData& params, const TensorData& indices, const TensorData& pageTable,
                int64_t blockSize)
{
    auto tout = From(out);
    auto tparams = FromGatherInL1(params);
    auto tindices = From(indices);
    auto tpageTable = From(pageTable);
    GatherInL1Golden(tout.second, tparams, tindices.second, tpageTable.second, blockSize);
    ToOperand(tout.second, tout.first, out.dtype);
}

void GatherElements(const TensorData& out, const TensorData& params, const TensorData& indices, int axis)
{
    auto ret = From(out);
    auto src = From(params);
    auto index = From(indices).second.to(torch::kInt64);
    torch::gather_out(ret.second, src.second, axis, index);
    ToOperand(ret.second, ret.first, out.dtype);
}

void GatherMask(const TensorData& out, const TensorData& self, int patternMode)
{
    auto ret = From(out);
    auto src = From(self);
    auto last_dim = src.second.size(src.second.dim() - 1);
    if (patternMode == 0x7) {
        ret.second = src.second;
    } else {
        torch::Tensor selected_indices;
        switch (patternMode) {
            case 0x1:
                selected_indices = torch::arange(0, last_dim, 0x2);
                break;
            case 0x2:
                selected_indices = torch::arange(0x1, last_dim, 0x2);
                break;
            case 0x3:
                selected_indices = torch::arange(0, last_dim, 0x4);
                break;
            case 0x4:
                selected_indices = torch::arange(0x1, last_dim, 0x4);
                break;
            case 0x5:
                selected_indices = torch::arange(0x2, last_dim, 0x4);
                break;
            case 0x6:
                selected_indices = torch::arange(0x3, last_dim, 0x4);
                break;
            default:
                ASSERT(CalculatorErrorScene::GATHERMASK_PATTERNMODE_INVALID, patternMode >= 0x1 && patternMode <= 0x7)
                    << "Invalid patternMode";
        }
        ret.second = src.second.index_select(-1, selected_indices);
    }
    ToOperand(ret.second, ret.first, out.dtype);
}

void IndexAdd(const TensorData& out, const TensorData& self, const TensorData& src, const TensorData& indices, int axis,
              const Element& alpha)
{
    auto tout = From(out);
    auto inputSelf = From(self);
    auto inputSrc = From(src);
    auto inputIndices = From(indices);
    torch::index_add_out(tout.second, inputSelf.second, axis, inputIndices.second, inputSrc.second, From(alpha));
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Quantize(const TensorData& out, const TensorData& input, const TensorData& scale,
                     const TensorData& zeroPoints, int64_t axis)
{
    auto tout = From(out);
    auto tinput = From(input);
    auto tscale = From(scale);

    int inputRank = tinput.second.dim();
    // axis=-1: scale 形状为输入去掉末维, 在末维前补 1; axis=-2: 去掉次尾维, 在次尾维前补 1
    int64_t normalizedAxis = axis >= 0 ? axis - inputRank : axis;

    // Broadcast scale to match input shape based on axis
    auto scaleTensor = tscale.second;
    while (scaleTensor.dim() < inputRank) {
        scaleTensor = scaleTensor.unsqueeze(normalizedAxis);
    }
    scaleTensor = scaleTensor.expand_as(tinput.second);

    auto scaled = tinput.second * scaleTensor;

    // Apply zero_points for asymmetric quantization
    if (zeroPoints.dataPtr != nullptr) {
        auto tzeroPoints = From(zeroPoints);
        auto zeroPointsTensor = tzeroPoints.second;

        // Broadcast zero_points based on axis (same as scale)
        while (zeroPointsTensor.dim() < inputRank) {
            zeroPointsTensor = zeroPointsTensor.unsqueeze(normalizedAxis);
        }
        zeroPointsTensor = zeroPointsTensor.expand_as(tinput.second);

        scaled = scaled + zeroPointsTensor;
    }

    auto rounded = torch::round(scaled);

    if (out.dtype == DT_UINT8) {
        rounded = torch::clamp(rounded, 0, 0xff);
    } else if (out.dtype == DT_INT8) {
        rounded = torch::clamp(rounded, -0x80, 0x7f);
    }

    ToOperand(rounded, tout.first, out.dtype);
}

static void Dequantize(const TensorData& out, const TensorData& input, const TensorData& scale,
                       const TensorData& zeroPoints)
{
    auto tout = From(out);
    auto tinput = From(input);
    auto tscale = From(scale);

    int inputRank = tinput.second.dim();
    int normalizedAxis = inputRank - 1;

    // Broadcast scale to match input shape based on axis
    auto scaleTensor = tscale.second;
    while (scaleTensor.dim() < inputRank) {
        scaleTensor = scaleTensor.unsqueeze(normalizedAxis);
    }
    scaleTensor = scaleTensor.expand_as(tinput.second);

    auto result = tinput.second * scaleTensor;

    // Apply zero_points for asymmetric dequantization
    if (zeroPoints.dataPtr != nullptr) {
        auto tzeroPoints = From(zeroPoints);
        auto zeroPointsTensor = tzeroPoints.second;

        // Broadcast zero_points based on axis (same as scale)
        while (zeroPointsTensor.dim() < inputRank) {
            zeroPointsTensor = zeroPointsTensor.unsqueeze(normalizedAxis);
        }
        zeroPointsTensor = zeroPointsTensor.expand_as(tinput.second);

        result = result - zeroPointsTensor;
    }

    ToOperand(result, tout.first, out.dtype);
}

void TriU(const TensorData& out, const TensorData& in, int diagonal)
{
    auto output = From(out);
    auto input = From(in);

    torch::triu_out(output.second, input.second, diagonal);
    ToOperand(output.second, output.first, out.dtype);
}

void TriL(const TensorData& out, const TensorData& in, int diagonal)
{
    auto output = From(out);
    auto input = From(in);

    torch::tril_out(output.second, input.second, diagonal);
    ToOperand(output.second, output.first, out.dtype);
}

void CumSum(const TensorData& out, const TensorData& in, int axis)
{
    auto tout = From(out);
    auto input = From(in);
    torch::cumsum_out(tout.second, input.second, axis);
    ToOperand(tout.second, tout.first, out.dtype);
}

void CumProd(const TensorData& out, const TensorData& in, int axis)
{
    auto tout = From(out);
    auto input = From(in);
    torch::cumprod_out(tout.second, input.second, axis);
    ToOperand(tout.second, tout.first, out.dtype);
}

void IndexPut(const TensorData& out, const TensorData& self, const std::vector<TensorData>& indices,
              const TensorData& values, bool accumulate)
{
    c10::List<c10::optional<at::Tensor>> indicesList;
    for (auto idx : indices) {
        indicesList.push_back(From(idx).second);
    }
    auto tout = From(out);
    auto result = torch::index_put(From(self).second, indicesList, From(values).second, accumulate);
    ToOperand(result, tout.first, out.dtype);
}

static void Atan(const TensorData& out, const TensorData& in)
{
    auto tout = From(out);
    auto input = From(in);
    torch::atan_out(tout.second, input.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Atan2(const TensorData& out, const TensorData& y, const TensorData& x)
{
    auto tout = From(out);
    auto input0 = From(y);
    auto input1 = From(x);
    torch::atan2_out(tout.second, input0.second, input1.second);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Copy(const TensorData& out, const TensorData& self, bool trans, bool isMx)
{
    // A zero-extent dst means nothing valid to write (transdata pad regions clamp region-view
    // valids to 0); emulate the valid-bounded copy as a no-op instead of a shape-mismatch failure.
    for (int64_t dim : out.shape) {
        if (dim == 0) {
            return;
        }
    }
    auto tout = From(out);
    auto tself = From(self);
    if (trans) {
        auto res = tself.second.transpose(-1, AXIS_TO_LAST);
        if (isMx) {
            // scaleMM输入量化参数为三维(m0,k0,2),转置需要对高两维进行转置操作
            res = tself.second.transpose(0, 1);
        }
        ToOperand(res, tout.first, out.dtype);
    } else {
        ToOperand(tself.second, tout.first, out.dtype);
    }
}

static torch::Tensor InterleaveTensor(const torch::Tensor& src0, const torch::Tensor& src1)
{
    std::vector<torch::Tensor> inputs = {src0, src1};
    auto interleavedShape = src0.sizes().vec();
    interleavedShape.back() *= 0x2;
    return torch::stack(inputs, -1).reshape(interleavedShape);
}

static void Interleave(const TensorData& out0, const TensorData& out1, const TensorData& self, const TensorData& other)
{
    auto tout0 = From(out0);
    auto tout1 = From(out1);
    auto tself = From(self);
    auto tother = From(other);

    auto interleaved = InterleaveTensor(tself.second, tother.second);
    auto lastDim = tself.second.size(-1);
    ToOperand(interleaved.slice(-1, 0, lastDim), tout0.first, out0.dtype);
    ToOperand(interleaved.slice(-1, lastDim, interleaved.size(-1)), tout1.first, out1.dtype);
}

static void DeInterleaveTensor(const torch::Tensor& interleaved, const std::pair<torch::Tensor, torch::Tensor>& out0,
                               const std::pair<torch::Tensor, torch::Tensor>& out1, DataType out0Dtype,
                               DataType out1Dtype)
{
    auto lastDim = interleaved.size(-1);
    ToOperand(interleaved.slice(-1, 0, lastDim, 0x2), out0.first, out0Dtype);
    ToOperand(interleaved.slice(-1, 1, lastDim, 0x2), out1.first, out1Dtype);
}

static void DeInterleave(const TensorData& out0, const TensorData& out1, const TensorData& self,
                         const TensorData& other)
{
    auto tout0 = From(out0);
    auto tout1 = From(out1);
    auto tself = From(self);
    auto tother = From(other);

    std::vector<torch::Tensor> inputs = {tself.second, tother.second};
    DeInterleaveTensor(torch::cat(inputs, -1), tout0, tout1, out0.dtype, out1.dtype);
}

static void DeInterleaveSingle(const TensorData& out0, const TensorData& out1, const TensorData& self)
{
    auto tout0 = From(out0);
    auto tout1 = From(out1);
    auto tself = From(self);

    DeInterleaveTensor(tself.second, tout0, tout1, out0.dtype, out1.dtype);
}

static void RowSumExpand(const TensorData& out, const TensorData& self, int dim)
{
    auto tout = From(out);
    auto tself = From(self);
    auto res = torch::sum(tself.second, {dim}, true);
    ToOperand(res, tout.first, out.dtype);
}

static void RowSumSingle(const TensorData& out, const TensorData& self, int dim)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::sum_out(tout.second, tself.second, {dim}, true);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void RowMinExpand(const TensorData& out, const TensorData& self, int dim)
{
    auto tself = From(self);
    auto ret = torch::min(tself.second, dim, true);
    auto tout = From(out);
    ToOperand(std::get<0>(ret), tout.first, out.dtype);
}

static void RowMaxExpand(const TensorData& out, const TensorData& self, int dim)
{
    auto tself = From(self);
    auto ret = torch::max(tself.second, dim, true);
    auto tout = From(out);
    ToOperand(std::get<0>(ret), tout.first, out.dtype);
}

static void RowMinSingle(const TensorData& out, const TensorData& self, int dim)
{
    auto tself = From(self);
    auto ret = torch::min(tself.second, dim, true);
    auto tout = From(out);
    ToOperand(std::get<0>(ret), tout.first, out.dtype);
}

static void RowMinLine(const TensorData& out, const TensorData& self, int dim)
{
    auto tself = From(self);
    auto tout = From(out);
    auto ret = torch::min(tself.second, dim, true);
    ToOperand(std::get<0>(ret), tout.first, out.dtype);
}

static void RowMaxSingle(const TensorData& out, const TensorData& self, int dim)
{
    auto tself = From(self);
    auto ret = torch::max(tself.second, dim, true);
    auto tout = From(out);
    ToOperand(std::get<0>(ret), tout.first, out.dtype);
}

static void RowMaxLine(const TensorData& out, const TensorData& self, int dim)
{
    auto tself = From(self);
    auto tout = From(out);
    auto ret = torch::max(tself.second, dim, true);
    ToOperand(std::get<0>(ret), tout.first, out.dtype);
}

static void RowProdSingle(const TensorData& out, const TensorData& self, int dim)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::prod_out(tout.second, tself.second, {dim}, true);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void RowProdLine(const TensorData& out, const TensorData& self, int dim)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::prod_out(tout.second, tself.second, {dim}, true);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void RowArgMaxSingle(const TensorData& out, const TensorData& self, int dim)
{
    auto tout = From(out);
    auto tself = From(self);
    auto ret = torch::max(tself.second, dim, true);
    auto idxResult = std::get<1>(ret).to(torch::kInt32);
    ToOperand(idxResult, tout.first, out.dtype);
}

static void RowArgMinSingle(const TensorData& out, const TensorData& self, int dim)
{
    auto tout = From(out);
    auto tself = From(self);
    auto ret = torch::min(tself.second, dim, true);
    auto idxResult = std::get<1>(ret).to(torch::kInt32);
    ToOperand(idxResult, tout.first, out.dtype);
}

static void RowArgMaxWithValueSingle(const TensorData& outValue, const TensorData& outIndex, const TensorData& outTemp,
                                     const TensorData& self, int dim)
{
    auto toutValue = From(outValue);
    auto toutIndex = From(outIndex);
    auto tself = From(self);
    (void)outTemp;
    auto ret = torch::max(tself.second, dim, true);
    ToOperand(std::get<0>(ret), toutValue.first, outValue.dtype);
    auto idxResult = std::get<1>(ret).to(torch::kInt32);
    ToOperand(idxResult, toutIndex.first, outIndex.dtype);
}

static void RowArgMinWithValueSingle(const TensorData& outValue, const TensorData& outIndex, const TensorData& outTemp,
                                     const TensorData& self, int dim)
{
    auto toutValue = From(outValue);
    auto toutIndex = From(outIndex);
    auto tself = From(self);
    (void)outTemp;
    auto ret = torch::min(tself.second, dim, true);
    ToOperand(std::get<0>(ret), toutValue.first, outValue.dtype);
    auto idxResult = std::get<1>(ret).to(torch::kInt32);
    ToOperand(idxResult, toutIndex.first, outIndex.dtype);
}

static void RowArgMaxWithValueLine(const TensorData& outValue, const TensorData& outIndex, const TensorData& outTemp,
                                   const TensorData& self, int dim)
{
    RowArgMaxWithValueSingle(outValue, outIndex, outTemp, self, dim);
}

static void RowArgMinWithValueLine(const TensorData& outValue, const TensorData& outIndex, const TensorData& outTemp,
                                   const TensorData& self, int dim)
{
    RowArgMinWithValueSingle(outValue, outIndex, outTemp, self, dim);
}

static void PairArgMax(const TensorData& outValue, const TensorData& outIndex, const TensorData& value1,
                       const TensorData& index1, const TensorData& value2, const TensorData& index2)
{
    auto toutValue = From(outValue);
    auto toutIndex = From(outIndex);
    auto tvalue1 = From(value1);
    auto tindex1 = From(index1);
    auto tvalue2 = From(value2);
    auto tindex2 = From(index2);
    auto cmpResult = tvalue1.second >= tvalue2.second;
    auto selectdValue = torch::where(cmpResult, tvalue1.second, tvalue2.second);
    auto selectdIndex = torch::where(cmpResult, tindex1.second.to(torch::kInt32), tindex2.second.to(torch::kInt32));
    ToOperand(selectdValue, toutValue.first, outValue.dtype);
    ToOperand(selectdIndex, toutIndex.first, outIndex.dtype);
}

static void PairArgMin(const TensorData& outValue, const TensorData& outIndex, const TensorData& value1,
                       const TensorData& index1, const TensorData& value2, const TensorData& index2)
{
    auto toutValue = From(outValue);
    auto toutIndex = From(outIndex);
    auto tvalue1 = From(value1);
    auto tindex1 = From(index1);
    auto tvalue2 = From(value2);
    auto tindex2 = From(index2);
    auto cmpResult = tvalue1.second <= tvalue2.second;
    auto selectdValue = torch::where(cmpResult, tvalue1.second, tvalue2.second);
    auto selectdIndex = torch::where(cmpResult, tindex1.second.to(torch::kInt32), tindex2.second.to(torch::kInt32));
    ToOperand(selectdValue, toutValue.first, outValue.dtype);
    ToOperand(selectdIndex, toutIndex.first, outIndex.dtype);
}

static void Reshape(const TensorData& out, const TensorData& self)
{
    auto tout = From(out);
    auto tself = From(self);

    torch::Tensor res;
    if (out.dataPtr == self.dataPtr) {
        res = torch::reshape(tself.second.clone(), out.shape);
    } else {
        res = torch::reshape(tself.second, out.shape);
    }

    ToOperand(res, tout.first, out.dtype);
}

static void Transpose(const TensorData& out, const TensorData& self, int64_t dim0, int64_t dim1)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::transpose_copy_out(tout.second, tself.second, dim0, dim1);
    ToOperand(tout.second, tout.first, out.dtype);
}

void Permute(const TensorData& out, const TensorData& self, const std::vector<int64_t>& dim)
{
    auto tout = From(out);
    auto tself = From(self);
    torch::permute_copy_out(tout.second, tself.second, dim);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void ReduceAcc(const TensorData& out, const std::vector<TensorData>& tdatas)
{
    auto tout = From(out);
    std::vector<torch::Tensor> tensors;
    for (auto& tdata : tdatas) {
        tensors.push_back(From(tdata).second);
    }
    torch::sum_out(tout.second, torch::stack(tensors, 0), 0);
    ToOperand(tout.second, tout.first, out.dtype);
}

// Reorder topk outputs so that equal values keep ascending index order
// (smaller index first). Uses secondary-then-primary stable multi-key sort.
static void StabilizeTopKTieIndices(torch::Tensor& values, torch::Tensor& indices, int64_t axis, bool descending)
{
    torch::Tensor orderByIdx;
    std::tie(std::ignore, orderByIdx) = indices.sort(/*stable=*/true, axis, /*descending=*/false);
    values = values.gather(axis, orderByIdx);
    indices = indices.gather(axis, orderByIdx);

    torch::Tensor orderByVal;
    std::tie(std::ignore, orderByVal) = values.sort(/*stable=*/true, axis, descending);
    values = values.gather(axis, orderByVal);
    indices = indices.gather(axis, orderByVal);
}

// grouped last dim is [value, index]; sort by value with ascending-index tie-break
static torch::Tensor StableSortValueIndexPairs(torch::Tensor grouped, int64_t sortAxis, bool valueDescending)
{
    constexpr int kPairSize = 2;
    torch::Tensor orderByIdx;
    std::tie(std::ignore, orderByIdx) = grouped.select(-1, 1).sort(/*stable=*/true, sortAxis, /*descending=*/false);
    auto indexShape = orderByIdx.sizes().vec();
    indexShape.push_back(kPairSize);
    auto expandIdx = orderByIdx.unsqueeze(-1).expand(torch::IntArrayRef(indexShape));
    grouped = grouped.gather(sortAxis, expandIdx);

    torch::Tensor orderByVal;
    std::tie(std::ignore, orderByVal) = grouped.select(-1, 0).sort(/*stable=*/true, sortAxis, valueDescending);
    expandIdx = orderByVal.unsqueeze(-1).expand(torch::IntArrayRef(indexShape));
    return grouped.gather(sortAxis, expandIdx);
}

/**
 * @brief Perform a bitwise sort of 32 elements on the input tensor according to the specified dimension
 *        and return the output tensor
 *        e.g.,1.If the shape of the input tensor is {2,33}, a temporary tensor will be created based on the
 *             input pad to {2,64}, and an index tensor with a shape of {2,64} and values from 0 to 63 will
 *             be created along the sorting axis;
 *             2. Then stack the temporary tensor and index tensor into a new tensor with a shape of {2,64,2}
 *             3. Then, along the original sorting axis, the new tensor is transformed into a temporary tensor
 *             with 32 elements per group to {2, 32, 2, 2}. Next, the temporary tensor is sorted within the group
 *             along the axis with a size of 32 to make it ordered within the group. Finally, the sorted tensor
 *             is expanded into a tensor with a size of {2128} using reshape. Finally, the data distribution on
 *             the one-dimensional sorting axis is arranged alternately in order of value index
 *
 * @param out output tensor
 * @param self input tensor
 * @param axis Indicate on which axis of self for grouping and sorting
 * @param descending Indicate whether the sorting direction is ascending or descending
 */
static void BitSort(const TensorData& out, const TensorData& self, int64_t axis, bool descending, int64_t offset)
{
    auto tself = From(self);
    auto tout = From(out);
    constexpr int DIM_SIZE_TWO = 2;
    axis = axis < 0 ? (axis + tself.second.dim()) : axis;

    std::vector<int64_t> viewOffset(tself.second.dim(), 0);
    const int64_t groupSize = 32;
    auto tselfAlignShape = tself.second.sizes().vec();
    tselfAlignShape[axis] = (tself.second.size(axis) + groupSize - 1) / groupSize * groupSize;
    float padValue = descending ? (-1.0f / 0.0f) : (1.0f / 0.0f);
    auto tselfAlign = torch::full(tselfAlignShape, padValue);
    torch::Tensor tselfAlignSubview = View(tselfAlign, tself.second.sizes().vec(), viewOffset);
    tselfAlignSubview.copy_(tself.second);
    if (!descending) {
        tselfAlign.neg_();
    }

    auto indices = torch::arange(0, tselfAlign.size(axis), 1, torch::dtype(torch::kLong)) + offset;
    std::vector<int64_t> indexShape(tselfAlign.dim(), 1);
    indexShape[axis] = tselfAlign.size(axis);
    indices = indices.reshape(indexShape).broadcast_to(tselfAlign.sizes());

    auto combined = torch::stack({tselfAlign, indices.to(tselfAlign.dtype())}, tselfAlign.dim());
    std::vector<int64_t> groupedShape;
    for (int64_t i = 0; i < tselfAlign.dim(); ++i) {
        if (i == axis) {
            groupedShape.push_back(tselfAlign.size(axis) / groupSize);
            groupedShape.push_back(groupSize);
        } else {
            groupedShape.push_back(tselfAlign.size(i));
        }
    }
    groupedShape.push_back(DIM_SIZE_TWO);
    auto grouped = combined.reshape(torch::IntArrayRef(groupedShape));
    auto sortedGroups = StableSortValueIndexPairs(grouped, axis + 1, /*valueDescending=*/true);

    std::vector<int64_t> dstShape;
    for (int64_t i = 0; i < sortedGroups.dim(); ++i) {
        if (i == axis) {
            dstShape.push_back(DIM_SIZE_TWO * tselfAlign.size(axis));
        } else if (i != axis + 1 && i != sortedGroups.dim() - 1) {
            dstShape.push_back(sortedGroups.size(i));
        }
    }

    auto tres = sortedGroups.reshape(torch::IntArrayRef(dstShape));
    torch::Tensor dstSubview = View(tout.second, tres.sizes().vec(), viewOffset);
    dstSubview.copy_(tres);
    ToOperand(tout.second, tout.first, out.dtype);
}

/**
 * @brief extract elements from the target dimension of tensors and ajust the output according to the param
 *        require the data distribution if the input tensor sorting axis to be value indexed alternately
 *        arranged in order
 *
 * @param out output tensor
 * @param self input tensor
 * @param mod used to extract elements from the target dimension of tensors, mod=0 means to obtain
 *            elements with even indices, and mod=1 means to obtain elements with odd indices
 * @param descending Indicate whether the obtained k values are the maximum or minimum k values,
 *                   and true returns the maximum k values
 */
static void Extract(const TensorData& out, const TensorData& self, int mod, bool descending)
{
    auto tself = From(self);
    auto tout = From(out);
    constexpr int INDICE_STEP = 2;

    std::vector<int64_t> viewOffset(tself.second.dim(), 0);
    int dim = tself.second.dim() - 1;
    if (tself.second.size(dim) == 0) {
        return;
    }
    auto indices = torch::arange((mod == 1 ? 1 : 0), tself.second.size(dim), INDICE_STEP, torch::dtype(torch::kLong));
    torch::Tensor selfSubview = View(tself.second.index_select(dim, indices), tout.second.sizes().vec(), viewOffset);
    tout.second.copy_(selfSubview);

    if (!descending && mod == 0) {
        tout.second.neg_();
    }
    ToOperand(tout.second, tout.first, out.dtype);
}

/**
 * @brief Sort the input tensor according to the specified dimension and return the output tensor, requiring the
 *        data distribution of the sorting axis of the input tensor to be alternately arranged by value index
 *        e.g.,1.If the shape of the input tensor is {2,256}, then half of the sorting axis in the input tensor
 *             will be truncated as a valid tensor with a shape of {2,128}
 *             2. Then group the values and indexes along the sorting axis, dividing them into 64 value index
 *             pairs, and reshape the effective tensor to a new tensor with a shape of {2,64,2}
 *             3. Sort the new tensor along the original sorting axis in the numerical dimension, and finally
 *             use reshape expansion to sort the new tensor into output tensors of shape and size {2,128}.
 *             Finally, the data distribution of the entire tensor on the one-dimensional sorting axis is still
 *             sorted alternately by value index, and the values are ordered
 *
 * @param out output tensor
 * @param self input tensor
 * @param axis Indicate on which axis of self to obtain topk
 * @param k  Indicate the  maximum or minimum k values are obtained
 * @param descending Indicate whether the obtained k values are the maximum or minimum k values,
 *                   and true returns the maximum k values
 */
static torch::Tensor SortGroupedValueIndexPairs(const torch::Tensor& packed, int64_t axis)
{
    constexpr int kPairSize = 2;
    std::vector<int64_t> newShape;
    newShape.reserve(packed.dim() + 1);
    for (int64_t i = 0; i < packed.dim(); ++i) {
        if (i == axis) {
            newShape.push_back(packed.size(axis) / kPairSize);
            newShape.push_back(kPairSize);
        } else {
            newShape.push_back(packed.size(i));
        }
    }
    auto grouped = packed.reshape(torch::IntArrayRef(newShape));
    return StableSortValueIndexPairs(grouped, axis, /*valueDescending=*/true);
}

static torch::Tensor PadSelectTopKGroups(torch::Tensor sortedGroups, int64_t axis, int64_t k)
{
    int64_t sortedSize = sortedGroups.size(axis);
    if (sortedSize < k) {
        auto padShape = sortedGroups.sizes().vec();
        padShape[axis] = k - sortedSize;
        auto padTensor = torch::full(padShape, -std::numeric_limits<float>::infinity(), sortedGroups.dtype());
        sortedGroups = torch::cat({sortedGroups, padTensor}, axis);
    }
    return sortedGroups.index_select(axis, torch::arange(k, torch::dtype(torch::kLong)));
}

static std::vector<int64_t> FlattenPairAxisShape(const torch::Tensor& topkGroups, int64_t axis, int64_t k)
{
    constexpr int kPairSize = 2;
    std::vector<int64_t> dstShape;
    dstShape.reserve(topkGroups.dim() - 1);
    for (int64_t i = 0; i < topkGroups.dim(); ++i) {
        if (i == axis) {
            dstShape.push_back(kPairSize * k);
        } else if (i != axis + 1) {
            dstShape.push_back(topkGroups.size(i));
        }
    }
    return dstShape;
}

static void MrgSort(const TensorData& out, const TensorData& self, int64_t axis, int64_t k)
{
    auto tself = From(self);
    auto tout = From(out);
    axis = axis < 0 ? (axis + tself.second.dim()) : axis;
    int actShape = tself.second.size(axis);
    if (actShape == 0) {
        tout.second.fill_(-std::numeric_limits<float>::infinity());
        ToOperand(tout.second, tout.first, out.dtype);
        return;
    }
    auto tselfHalf = tself.second.index_select(axis, torch::arange(actShape, torch::dtype(torch::kLong)));
    ASSERT(CalculatorErrorScene::MRGSORT_AXIS_OUT_OF_RANGE, axis >= 0 && axis < tselfHalf.dim())
        << "axis" << axis << " is out of bounds for tensor of dimension " << tselfHalf.dim();

    auto topkGroups = PadSelectTopKGroups(SortGroupedValueIndexPairs(tselfHalf, axis), axis, k);
    auto dstShape = FlattenPairAxisShape(topkGroups, axis, k);
    View(tout.second, dstShape, std::vector<int64_t>(tself.second.dim(), 0))
        .copy_(topkGroups.reshape(torch::IntArrayRef(dstShape)));
    ToOperand(tout.second, tout.first, out.dtype);
}

static void TiledMrgSort(const TensorData& out, const TensorData& src1, const TensorData& src2, const TensorData& src3,
                         const TensorData& src4, int validBit, int kvalue)
{
    auto self1 = From(src1);
    auto self2 = From(src2);
    auto self3 = From(src3);
    auto self4 = From(src4);
    auto tout = From(out);
    constexpr int SORT_NUM_TWO = 2;
    constexpr int SORT_NUM_THREE = 3;
    constexpr int SORT_NUM_FOUR = 4;
    torch::Tensor tself;
    if (validBit == SORT_NUM_TWO) {
        tself = torch::cat({self1.second, self2.second}, -1);
    } else if (validBit == SORT_NUM_THREE) {
        tself = torch::cat({self1.second, self2.second, self3.second}, -1);
    } else if (validBit == SORT_NUM_FOUR) {
        tself = torch::cat({self1.second, self2.second, self3.second, self4.second}, -1);
    }
    auto axis = tself.dim() - 1;
    if (tself.size(axis) == 0) {
        tout.second.fill_(-std::numeric_limits<float>::infinity());
        ToOperand(tout.second, tout.first, out.dtype);
        return;
    }

    auto topkGroups = PadSelectTopKGroups(SortGroupedValueIndexPairs(tself, axis), axis, kvalue);
    auto dstShape = FlattenPairAxisShape(topkGroups, axis, kvalue);
    View(tout.second, dstShape, {0, 0}).copy_(topkGroups.reshape(torch::IntArrayRef(dstShape)));
    ToOperand(tout.second, tout.first, out.dtype);
}

static void TopK(const TensorData& outValue, const TensorData& outIndex, const TensorData& self, int k, int axis,
                 bool descending)
{
    auto tself = From(self);
    auto toutValue = From(outValue);
    auto toutIndex = From(outIndex);
    axis = axis < 0 ? (axis + tself.second.dim()) : axis;
    torch::Tensor tempIdxInt64 = torch::zeros(toutValue.second.sizes().vec(), torch::kInt64);
    torch::topk_out(toutValue.second, tempIdxInt64, tself.second, k, axis, descending);
    torch::Tensor values = toutValue.second;
    StabilizeTopKTieIndices(values, tempIdxInt64, axis, descending);
    toutValue.second.copy_(values);
    toutIndex.second.copy_(tempIdxInt64.to(torch::kInt32));
    ToOperand(toutValue.second, toutValue.first, outValue.dtype);
    ToOperand(toutIndex.second, toutIndex.first, outIndex.dtype);
}

static void TopkSort(const TensorData& outValue, const TensorData& outTemp, const TensorData& self, int startIndex)
{
    auto tself = From(self);
    auto toutValue = From(outValue);
    auto toutTemp = From(outTemp);

    constexpr int GROUP_SIZE = 32;
    int axis = tself.second.dim() - 1;

    // 1. Generate indices starting from startIndex*len
    int64_t len = tself.second.size(axis);
    int64_t baseIdx = startIndex * len;
    auto indices = torch::arange(baseIdx, baseIdx + len, 1, torch::dtype(torch::kFloat));
    std::vector<int64_t> indexShape(tself.second.dim(), 1);
    indexShape[axis] = len;
    indices = indices.reshape(indexShape).broadcast_to(tself.second.sizes());

    // 2. Align to GROUP_SIZE (32)
    auto tselfAlignShape = tself.second.sizes().vec();
    int64_t alignedLen = (len + GROUP_SIZE - 1) / GROUP_SIZE * GROUP_SIZE;
    tselfAlignShape[axis] = alignedLen;

    float padValue = -1.0f / 0.0f; // Negative infinity for descending sort
    auto valuesAlign = torch::full(tselfAlignShape, padValue, tself.second.dtype());
    torch::Tensor valueView = View(valuesAlign, tself.second.sizes().vec(), {0, 0});
    valueView.copy_(tself.second);

    auto indicesAlign = torch::full(tselfAlignShape, padValue, torch::kFloat);
    torch::Tensor indexView = View(indicesAlign, indices.sizes().vec(), {0, 0});
    indexView.copy_(indices);

    // 3. Group and sort (every 32 elements)
    std::vector<int64_t> groupShape;
    for (int64_t i = 0; i < valuesAlign.dim(); ++i) {
        if (i == axis) {
            groupShape.push_back(alignedLen / GROUP_SIZE);
            groupShape.push_back(GROUP_SIZE);
        } else {
            groupShape.push_back(valuesAlign.size(i));
        }
    }

    auto valsGrouped = valuesAlign.reshape(torch::IntArrayRef(groupShape));
    auto idxsGrouped = indicesAlign.reshape(torch::IntArrayRef(groupShape));

    StabilizeTopKTieIndices(valsGrouped, idxsGrouped, axis + 1, /*descending=*/true);

    // 4. Flatten
    valsGrouped = valsGrouped.flatten(axis, axis + 1);
    idxsGrouped = idxsGrouped.flatten(axis, axis + 1);

    // 5. Create pack: [v0, i0, v1, i1, ...]
    auto stacked = torch::stack({valsGrouped, idxsGrouped}, -1); // [..., len, 2]
    auto packed = stacked.flatten(axis, -1);                     // [..., len*2]

    // 6. Output
    torch::Tensor tempView = View(toutTemp.second, packed.sizes().vec(), {0, 0});
    tempView.copy_(packed);
    torch::Tensor valView = View(toutValue.second, packed.sizes().vec(), {0, 0});
    valView.copy_(packed);
    ToOperand(toutTemp.second, toutTemp.first, outTemp.dtype);
    ToOperand(toutValue.second, toutValue.first, outValue.dtype);
}

static void TopkMerge(const TensorData& out, const TensorData& self, int mergeSize)
{
    (void)mergeSize;
    auto tself = From(self);
    auto tout = From(out);

    int axis = tself.second.dim() - 1;

    // Input is pack format: [v0, i0, v1, i1, ...]
    // mergeSize: number of already-sorted packs
    // Note: Current implementation uses global sort for simplicity (sufficient for precision verification)
    (void)mergeSize; // Suppress unused parameter warning

    // Extract all values (even positions) and indices (odd positions)
    auto evenIndices = torch::arange(0, tself.second.size(axis), 2, torch::dtype(torch::kLong));
    auto oddIndices = torch::arange(1, tself.second.size(axis), 2, torch::dtype(torch::kLong));
    auto values = tself.second.index_select(axis, evenIndices);
    auto indices = tself.second.index_select(axis, oddIndices);

    // Equal values: smaller index first, then value descending
    StabilizeTopKTieIndices(values, indices, axis, /*descending=*/true);

    // Rebuild pack: [v0, i0, v1, i1, ...]
    auto stacked = torch::stack({values, indices}, -1);
    auto sorted = stacked.flatten(axis, -1);

    torch::Tensor outView = View(tout.second, sorted.sizes().vec(), {0, 0});
    outView.copy_(sorted);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void TopkExtract(const TensorData& out, const TensorData& self, int k, bool isIndex)
{
    auto tself = From(self);
    auto tout = From(out);

    int axis = tself.second.dim() - 1;

    // Input is pack format: [v0, i0, v1, i1, ...]
    // isIndex=false: extract first k values (even positions: 0, 2, 4, ...)
    // isIndex=true:  extract first k indices (odd positions: 1, 3, 5, ...)

    int startOffset = isIndex ? 1 : 0; // index starts from 1, value from 0
    int stride = 2;                    // Values and indices are interleaved in pack

    // Generate extraction indices: startOffset, startOffset+2, startOffset+4, ..., startOffset+2*(k-1)
    auto indices = torch::arange(startOffset, startOffset + k * stride, stride, torch::dtype(torch::kLong));

    // Extract
    auto extracted = tself.second.index_select(axis, indices);

    // If extracting indices, convert to INT32
    if (isIndex) {
        extracted = extracted.to(torch::kInt);
    }

    // Reshape to [1, k] (according to output shape in operation_impl.cpp)
    extracted = extracted.reshape({1, k});

    torch::Tensor outView = View(tout.second, extracted.sizes().vec(), {0, 0});
    outView.copy_(extracted);
    ToOperand(tout.second, tout.first, out.dtype);
}

void TwoTileMrgSort(const TensorData& out, const TensorData& self)
{
    auto tself = From(self);
    auto tout = From(out);
    constexpr int SIZE_TWO = 2;
    int axis = tself.second.dim() - 1;

    std::vector<int64_t> viewOffset(tself.second.dim(), 0);
    std::vector<int64_t> newShape;
    newShape.reserve(tself.second.dim() + 1);
    for (int64_t i = 0; i < tself.second.dim(); i++) {
        if (i == axis) {
            newShape.push_back(tself.second.size(axis) / SIZE_TWO);
            newShape.push_back(SIZE_TWO);
        } else {
            newShape.push_back(tself.second.size(i));
        }
    }

    auto tselfGrouped = tself.second.reshape(torch::IntArrayRef(newShape));
    torch::Tensor sortedIndices;
    std::tie(std::ignore, sortedIndices) = tselfGrouped.select(-1, 0).sort(axis, true);

    std::vector<int64_t> indexShape;
    for (int64_t i = 0; i < sortedIndices.dim(); i++) {
        indexShape.push_back(sortedIndices.size(i));
    }
    indexShape.push_back(SIZE_TWO);

    auto expanded_indices = sortedIndices.unsqueeze(-1).expand(torch::IntArrayRef(indexShape));
    auto sortedGroups = tselfGrouped.gather(axis, expanded_indices);

    std::vector<int64_t> dstShape;
    for (int64_t i = 0; i < tself.second.dim(); i++) {
        dstShape.push_back(tself.second.size(i));
    }
    torch::Tensor dstSubview = View(tout.second, dstShape, viewOffset);
    dstSubview.copy_(sortedGroups.reshape(torch::IntArrayRef(dstShape)));
    ToOperand(tout.second, tout.first, out.dtype);
}

void Sort(const TensorData& value, const TensorData& index, const TensorData& self, int64_t axis, bool descending)
{
    auto tself = From(self);
    auto tvalue = From(value);
    auto tindex = From(index);
    auto [sortValue, sortIndex] = tself.second.sort(axis, descending);
    std::vector<int64_t> viewOffset(tself.second.dim(), 0);
    std::vector<int64_t> dstShape;
    for (int64_t i = 0; i < tvalue.second.dim(); i++) {
        dstShape.push_back(tvalue.second.size(i));
    }
    torch::Tensor outValue = View(tvalue.second, dstShape, viewOffset);
    torch::Tensor outIndex = View(tindex.second, dstShape, viewOffset);
    outValue.copy_(sortValue);
    outIndex.copy_(sortIndex);
    ToOperand(tvalue.second, tvalue.first, value.dtype);
    ToOperand(tindex.second, tindex.first, index.dtype);
}

bool ScatterDateCopy(const std::vector<int64_t>& loopIdx, torch::Tensor& src, torch::Tensor& indices,
                     torch::Tensor& ret, int blockSize)
{
    bool flag = false;
    int64_t s = indices.size(1);
    int64_t i = loopIdx[0];
    int64_t j = loopIdx[1];
    int64_t dataIdx = indices.index({i, j}).item<int64_t>();

    ASSERT(CalculatorErrorScene::SCATTER_BLOCKSIZE_ZERO, blockSize != 0);
    if (ret.dim() == 2) { // 2 dim
        int64_t srcIdx = i * s + j;
        if ((dataIdx < 0 || dataIdx >= ret.size(0)) || (srcIdx < 0 || srcIdx >= src.size(0))) {
            return flag;
        }
        ret[dataIdx] = src[srcIdx];
        flag = true;
    } else if (ret.dim() == 4) { // 4 dim
        int64_t bIdx = dataIdx / blockSize;
        int64_t sIdx = dataIdx % blockSize;
        if ((bIdx < 0 || bIdx >= ret.size(0)) || (sIdx < 0 || sIdx >= ret.size(1))) {
            return flag;
        }
        ret[bIdx][sIdx] = src[i][j];
        flag = true;
    }

    return flag;
}

static void ScatterUpdate(const TensorData& out, const TensorData& self, const TensorData& index, const TensorData& dst,
                          int axis, std::string cacheMode, int blockSize)
{
    (void)axis;
    (void)cacheMode;

    auto inplace = From(dst);
    auto ret = From(out);
    ret.second.copy_(inplace.second);
    auto src = From(self);
    auto indices = From(index);

    ASSERT(CalculatorErrorScene::SCATTER_INDICES_DIM_INVALID,
           indices.second.dim() == 2); // indices should be 2 dim
    ASSERT(CalculatorErrorScene::SCATTER_SRC_RET_DIM_UNSUPPORTED,
           (src.second.dim() == 2) || (src.second.dim() == 4)); // only 2, 4 dim support
    ASSERT(CalculatorErrorScene::SCATTER_SRC_RET_DIM_UNSUPPORTED,
           (ret.second.dim() == 2) || (ret.second.dim() == 4)); // only 2, 4 dim support
    ASSERT(CalculatorErrorScene::SCATTER_SRC_RET_DIM_MISMATCH, src.second.dim() == ret.second.dim());

    int64_t b = indices.second.size(0);
    int64_t s = indices.second.size(1);
    for (int64_t i = 0; i < b; i++) {
        for (int64_t j = 0; j < s; j++) {
            if (ScatterDateCopy({i, j}, src.second, indices.second, ret.second, blockSize) == false) {
                return;
            }
        }
    }
    ToOperand(ret.second, ret.first, out.dtype);
}

static const std::vector<std::string> scatterModeString = {"add", "multiply"};

static void ScatterElement(const TensorData& out, const TensorData& self, const TensorData& index, const Element& src,
                           int axis, int reduce)
{
    auto output = From(out);
    auto inputSelf = From(self);
    auto inputIndices = From(index);

    if (index.dtype == DT_INT32) {
        inputIndices.second = inputIndices.second.to(torch::kInt64);
    }
    if (reduce == 0) {
        auto res = torch::scatter(inputSelf.second, axis, inputIndices.second, From(src));
        ToOperand(res, output.first, out.dtype);
    } else {
        auto res = torch::scatter(inputSelf.second, axis, inputIndices.second, From(src),
                                  scatterModeString.at(reduce - 1));
        ToOperand(res, output.first, out.dtype);
    }
}

static void Brcb(const TensorData& out, const TensorData& self)
{
    auto tself = From(self);
    auto tout = From(out);

    // BRCB broadcasts the first element of the last dim across the output last dim.
    // Leading dims are preserved, so 2D ([M,1]->[M,N]) and 3D ([B,M,1]->[B,M,N]) share the same path.
    auto firstAlongLast = tself.second.select(/*dim=*/-1, /*index=*/0);
    auto expanded = firstAlongLast.unsqueeze(-1).expand(tout.second.sizes());
    tout.second.copy_(expanded);
    ToOperand(tout.second, tout.first, out.dtype);
}

static void Scatter(const TensorData& out, const TensorData& self, const TensorData& index, const TensorData& src,
                    int axis, int reduce)
{
    auto output = From(out);
    auto inputSelf = From(self);
    auto inputIndices = From(index);
    auto inputSrc = From(src);

    if (index.dtype == DT_INT32) {
        inputIndices.second = inputIndices.second.to(torch::kInt64);
    }
    if (reduce == 0) {
        output.second = torch::scatter(inputSelf.second, axis, inputIndices.second, inputSrc.second);
        ToOperand(output.second, output.first, out.dtype);
    } else {
        output.second = torch::scatter(inputSelf.second, axis, inputIndices.second, inputSrc.second,
                                       scatterModeString.at(reduce - 1));
        ToOperand(output.second, output.first, out.dtype);
    }
}

struct QuantMXContext {
    DataType srcDtype;
    DataType quantDtype;
    bool performanceMode;
    bool isFp4E2M1;
    bool isNv;
    bool usePlainFp8MaxAbs;
    int64_t scalingFactor;
    const MXQuantDtypeParams* dtypeParams;
};

static QuantMXContext MakeQuantMXContext(DataType srcDtype, DataType quantDtype, bool performanceMode, int64_t mode)
{
    const bool isFp4E2M1 = quantDtype == DT_FP4_E2M1;
    const bool isNv = mode == kMxQuantModeRoundUp;
    return {
        .srcDtype = srcDtype,
        .quantDtype = quantDtype,
        .performanceMode = performanceMode,
        .isFp4E2M1 = isFp4E2M1,
        .isNv = isNv,
        .usePlainFp8MaxAbs = !isFp4E2M1 && !isNv,
        .scalingFactor = srcDtype == DT_FP32 ? 2 : 1,
        .dtypeParams = isFp4E2M1 ? &kFP4E2M1Params : &kFP8E4M3Params,
    };
}

static float NormalizeQuantMXMaxValue(float srcValue, const QuantMXContext& ctx)
{
    const float absValue = std::fabs(srcValue);
    if (ctx.usePlainFp8MaxAbs) {
        return absValue;
    }
    if (ctx.isNv && ctx.srcDtype == DT_FP16) {
        return RoundToFp16(absValue);
    }
    if (ctx.isNv && ctx.srcDtype == DT_BF16) {
        return RoundToBf16(absValue);
    }
    if (ctx.isFp4E2M1 && ctx.srcDtype == DT_FP16) {
        return std::fabs(TruncateToBf16(srcValue));
    }
    return ctx.isFp4E2M1 ? RoundToBf16(absValue) : absValue;
}

static float ComputeQuantMXGroupMax(const float* inputPtr, int64_t row, int64_t cols, int64_t group,
                                    const QuantMXContext& ctx)
{
    float maxAbsValue = 0.0f;
    bool hasNaN = false;
    for (int64_t inner = 0; inner < MX_QUANT_TILE_BLOCK; ++inner) {
        const int64_t col = group * MX_QUANT_TILE_BLOCK + inner;
        if (col >= cols) {
            continue;
        }
        const float val = NormalizeQuantMXMaxValue(inputPtr[row * cols + col], ctx);
        hasNaN = hasNaN || std::isnan(val);
        maxAbsValue = std::isnan(val) ? maxAbsValue : std::max(maxAbsValue, val);
    }
    return hasNaN ? std::numeric_limits<float>::quiet_NaN() : maxAbsValue;
}

static std::pair<uint8_t, float> ComputeQuantMXExponentAndScaling(float maxAbsValue, const QuantMXContext& ctx)
{
    if (ctx.isNv) {
        const uint8_t e8m0 = ComputeSharedExponentNV(maxAbsValue, ctx.dtypeParams->maxPos);
        return {e8m0, ComputeScalingFromExponentMath(e8m0)};
    }
    if (ctx.isFp4E2M1) {
        return ComputeB16OcpExponentAndScaling(maxAbsValue, true);
    }
    const uint8_t e8m0 = ComputeSharedExponent(maxAbsValue, ctx.dtypeParams->targetMaxPow2);
    return {e8m0, ComputeScalingFromExponent(e8m0)};
}

static void StoreQuantMXScaling(float* scalingPtr, int64_t row, int64_t groupCols, int64_t group, float scaling,
                                const QuantMXContext& ctx)
{
    const int64_t offset = row * groupCols * ctx.scalingFactor + group * ctx.scalingFactor;
    scalingPtr[offset] = scaling;
    if (ctx.scalingFactor == 0x2) {
        scalingPtr[offset + 1] = scaling;
    }
}

static float ScaleQuantMXValue(float srcValue, float groupScaling, const QuantMXContext& ctx)
{
    if (ctx.isFp4E2M1 && ctx.srcDtype == DT_BF16) {
        return RoundToBf16(srcValue * groupScaling);
    }
    if (ctx.isNv && ctx.srcDtype == DT_FP16) {
        return srcValue * RoundToBf16(groupScaling);
    }
    if (ctx.isNv && ctx.srcDtype == DT_BF16) {
        return RoundToBf16(srcValue * RoundToBf16(groupScaling));
    }
    return srcValue * groupScaling;
}

static void StoreQuantMXValue(uint8_t* quantPtr, int64_t row, int64_t cols, int64_t quantCols, int64_t col,
                              float srcValue, float groupScaling, const QuantMXContext& ctx)
{
    const float scaled = ScaleQuantMXValue(srcValue, groupScaling, ctx);
    if (ctx.isFp4E2M1) {
        const uint8_t encoded = EncodeE2M1Magic(scaled);
        uint8_t& packed = quantPtr[row * quantCols + col / 2];
        packed = (col & 1) == 0 ? static_cast<uint8_t>((packed & 0xF0u) | encoded) :
                                  static_cast<uint8_t>((packed & 0x0Fu) | (encoded << 0x4));
        return;
    }
    quantPtr[row * cols + col] = EncodeE4M3Fn(scaled);
}

static void FillQuantMXGroup(const float* inputPtr, uint8_t* quantPtr, uint8_t* expPtr, float* scalingPtr,
                             float* maxPtr, int64_t row, int64_t group, int64_t cols, int64_t groupCols,
                             int64_t quantCols, const QuantMXContext& ctx)
{
    const float maxAbsValue = ComputeQuantMXGroupMax(inputPtr, row, cols, group, ctx);
    const auto exponentAndScaling = ComputeQuantMXExponentAndScaling(maxAbsValue, ctx);
    expPtr[row * groupCols + group] = exponentAndScaling.first;
    maxPtr[row * groupCols + group] = maxAbsValue;
    StoreQuantMXScaling(scalingPtr, row, groupCols, group, exponentAndScaling.second, ctx);
    for (int64_t inner = 0; inner < MX_QUANT_TILE_BLOCK; ++inner) {
        const int64_t col = group * MX_QUANT_TILE_BLOCK + inner;
        if (col < cols) {
            StoreQuantMXValue(quantPtr, row, cols, quantCols, col, inputPtr[row * cols + col],
                              exponentAndScaling.second, ctx);
        }
    }
}

static void FillQuantMXRows(const float* inputPtr, uint8_t* quantPtr, uint8_t* expPtr, float* scalingPtr, float* maxPtr,
                            int64_t rows, int64_t cols, int64_t groupCols, int64_t quantCols, DataType srcDtype,
                            DataType quantDtype, bool performanceMode, int64_t mode)
{
    const QuantMXContext ctx = MakeQuantMXContext(srcDtype, quantDtype, performanceMode, mode);
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t group = 0; group < groupCols; ++group) {
            FillQuantMXGroup(inputPtr, quantPtr, expPtr, scalingPtr, maxPtr, row, group, cols, groupCols, quantCols,
                             ctx);
        }
    }
}

struct QuantMXShapes {
    std::vector<int64_t> quantShape;
    std::vector<int64_t> groupedShape;
    std::vector<int64_t> expShape;
    std::vector<int64_t> performanceGroupedShape;
    std::vector<int64_t> performanceScalingShape;
    std::vector<int64_t> scalingShape;
    bool isDnAxis;
    int64_t rows;
    int64_t cols;
    int64_t groupCols;
    int64_t quantCols;
    int64_t prefixRows;
    int64_t mDim;
    int64_t nDim;
};

static void StoreQuantMXDnValue(uint8_t* quantPtr, int64_t row, int64_t nDim, int64_t quantCols, int64_t col,
                                float srcValue, float groupScaling, const QuantMXContext& ctx)
{
    const float scaled = ScaleQuantMXValue(srcValue, groupScaling, ctx);
    if (ctx.isFp4E2M1) {
        const uint8_t encoded = EncodeE2M1Magic(scaled);
        uint8_t& packed = quantPtr[row * quantCols + col / 2];
        packed = (col & 1) == 0 ? static_cast<uint8_t>((packed & 0xF0u) | encoded) :
                                  static_cast<uint8_t>((packed & 0x0Fu) | (encoded << 0x4));
        return;
    }
    quantPtr[row * nDim + col] = EncodeE4M3Fn(scaled);
}

static void FillQuantMXDn(const float* inputPtr, uint8_t* quantPtr, uint8_t* expPtr, float* scalingPtr, float* maxPtr,
                          const QuantMXShapes& shapes, DataType srcDtype, DataType quantDtype, int64_t mode)
{
    const QuantMXContext ctx = MakeQuantMXContext(srcDtype, quantDtype, false, mode);
    for (int64_t prefix = 0; prefix < shapes.prefixRows; ++prefix) {
        for (int64_t group = 0; group < shapes.groupCols; ++group) {
            for (int64_t col = 0; col < shapes.nDim; ++col) {
                float maxAbsValue = 0.0f;
                bool hasNaN = false;
                for (int64_t inner = 0; inner < MX_QUANT_TILE_BLOCK; ++inner) {
                    const int64_t row = group * MX_QUANT_TILE_BLOCK + inner;
                    const int64_t inputOffset = (prefix * shapes.mDim + row) * shapes.nDim + col;
                    const float val = NormalizeQuantMXMaxValue(inputPtr[inputOffset], ctx);
                    hasNaN = hasNaN || std::isnan(val);
                    maxAbsValue = std::isnan(val) ? maxAbsValue : std::max(maxAbsValue, val);
                }
                maxAbsValue = hasNaN ? std::numeric_limits<float>::quiet_NaN() : maxAbsValue;
                const auto exponentAndScaling = ComputeQuantMXExponentAndScaling(maxAbsValue, ctx);
                const int64_t scratchOffset = (prefix * shapes.groupCols + group) * shapes.nDim + col;
                const int64_t expOffset = (prefix * (shapes.groupCols / 2) + group / 2) * (shapes.nDim * 2) + col * 2 +
                                          group % 2;
                expPtr[expOffset] = exponentAndScaling.first;
                maxPtr[scratchOffset] = maxAbsValue;
                scalingPtr[scratchOffset] = exponentAndScaling.second;
                for (int64_t inner = 0; inner < MX_QUANT_TILE_BLOCK; ++inner) {
                    const int64_t row = group * MX_QUANT_TILE_BLOCK + inner;
                    const int64_t flatRow = prefix * shapes.mDim + row;
                    StoreQuantMXDnValue(quantPtr, flatRow, shapes.nDim, shapes.quantCols, col,
                                        inputPtr[flatRow * shapes.nDim + col], exponentAndScaling.second, ctx);
                }
            }
        }
    }
}

static std::vector<int64_t> BuildQuantMXPerformanceGroupedShape(const std::vector<int64_t>& inputShape,
                                                                int64_t groupCols)
{
    auto shape = inputShape;
    if (shape.size() == 1) {
        shape.back() = groupCols;
    } else {
        shape.pop_back();
        shape.back() *= groupCols;
    }
    return shape;
}

static QuantMXShapes BuildQuantMXShapes(const torch::Tensor& input, DataType srcDtype, DataType quantDtype,
                                        bool performanceMode, int64_t axis)
{
    QuantMXShapes shapes;
    shapes.quantShape = input.sizes().vec();
    const int64_t rank = static_cast<int64_t>(shapes.quantShape.size());
    const int64_t normalizedAxis = axis < 0 ? axis + rank : axis;
    shapes.isDnAxis = rank >= 0x2 && normalizedAxis == rank - 0x2;
    if (shapes.isDnAxis) {
        shapes.mDim = shapes.quantShape[rank - 2];
        shapes.nDim = shapes.quantShape.back();
        ASSERT(CalculatorErrorScene::QUANTMX_RANK_INVALID, shapes.mDim % 0x40 == 0)
            << "QuantMX axis=-2 interpreter requires the second-last dimension to be 64-aligned.";
        ASSERT(CalculatorErrorScene::QUANTMX_RANK_INVALID, shapes.nDim != 0)
            << "QuantMX input last dimension must not be zero.";
        if (quantDtype == DT_FP4_E2M1) {
            shapes.quantShape.back() = LastDimPackedCount(shapes.nDim, quantDtype);
        }
        shapes.groupedShape = input.sizes().vec();
        shapes.groupedShape[rank - 2] = shapes.mDim / MX_QUANT_TILE_BLOCK;
        shapes.expShape = input.sizes().vec();
        shapes.expShape[rank - 2] = shapes.mDim / 0x40;
        shapes.expShape.back() = shapes.nDim * 0x2;
        shapes.performanceGroupedShape = shapes.expShape;
        shapes.performanceScalingShape = shapes.groupedShape;
        shapes.scalingShape = shapes.groupedShape;
        shapes.rows = input.numel() / shapes.nDim;
        shapes.cols = shapes.nDim;
        shapes.groupCols = shapes.mDim / MX_QUANT_TILE_BLOCK;
        shapes.quantCols = shapes.quantShape.back();
        shapes.prefixRows = input.numel() / (shapes.mDim * shapes.nDim);
        return shapes;
    }
    shapes.groupedShape = shapes.quantShape;
    shapes.cols = shapes.groupedShape.back();
    ASSERT(CalculatorErrorScene::QUANTMX_RANK_INVALID, shapes.cols != 0)
        << "QuantMX input last dimension must not be zero.";
    if (quantDtype == DT_FP4_E2M1) {
        shapes.quantShape.back() = LastDimPackedCount(shapes.cols, quantDtype);
    }
    shapes.groupedShape.back() = (shapes.cols + MX_QUANT_TILE_BLOCK - 1) / MX_QUANT_TILE_BLOCK;
    shapes.performanceGroupedShape = BuildQuantMXPerformanceGroupedShape(shapes.quantShape, shapes.groupedShape.back());
    shapes.performanceScalingShape = shapes.performanceGroupedShape;
    if (srcDtype == DT_FP32) {
        shapes.performanceScalingShape.back() *= 0x2;
    }
    shapes.expShape = performanceMode ? shapes.performanceGroupedShape : input.sizes().vec();
    if (!performanceMode) {
        shapes.expShape.back() = shapes.groupedShape.back();
    }
    shapes.scalingShape = shapes.performanceScalingShape;
    shapes.rows = input.numel() / shapes.cols;
    shapes.groupCols = shapes.groupedShape.back();
    shapes.quantCols = shapes.quantShape.back();
    shapes.prefixRows = 0;
    shapes.mDim = 0;
    shapes.nDim = 0;
    return shapes;
}

static torch::Tensor CreateQuantMXQuantRaw(const std::vector<int64_t>& quantShape, DataType quantDtype)
{
    auto options = torch::TensorOptions().dtype(torch::kUInt8);
    return quantDtype == DT_FP4_E2M1 ? torch::zeros(quantShape, options) : torch::empty(quantShape, options);
}

static torch::Tensor CreateQuantMXScalingTemp(const std::vector<int64_t>& scalingShape, DataType quantDtype)
{
    auto options = torch::TensorOptions().dtype(torch::kFloat32);
    return quantDtype == DT_FP4_E2M1 ? torch::zeros(scalingShape, options) : torch::empty(scalingShape, options);
}

static void CopyQuantMXOutputs(const std::pair<torch::Tensor, torch::Tensor>& tout,
                               const std::pair<torch::Tensor, torch::Tensor>& texp,
                               const std::pair<torch::Tensor, torch::Tensor>& tmax,
                               const std::pair<torch::Tensor, torch::Tensor>& tscaling, const torch::Tensor& quantRaw,
                               const torch::Tensor& expRaw, const torch::Tensor& maxTemp,
                               const torch::Tensor& scalingTemp, const QuantMXShapes& shapes)
{
    tout.first.copy_(quantRaw);
    texp.first.copy_(expRaw.reshape(texp.first.sizes()));
    tmax.second.copy_(shapes.isDnAxis ? maxTemp : maxTemp.reshape(shapes.performanceGroupedShape));
    tscaling.second.copy_(scalingTemp);
}

static void QuantMX(const TensorData& out, const TensorData& exp, const TensorData& max, const TensorData& scaling,
                    const TensorData& self, bool performanceMode, int64_t mode, int64_t axis)
{
    auto tout = From(out);
    auto texp = From(exp);
    auto tmax = From(max);
    auto tscaling = From(scaling);
    auto tself = From(self);

    auto input = tself.second.to(torch::kFloat32).contiguous();
    ASSERT(CalculatorErrorScene::QUANTMX_RANK_INVALID, input.dim() >= 1 && input.dim() <= 0x4)
        << "QuantMX interpreter only supports 1D to 4D input.";
    const int64_t normalizedAxis = axis < 0 ? axis + input.dim() : axis;
    if (!performanceMode && normalizedAxis == input.dim() - 1 && input.size(-1) == 0) {
        return;
    }

    const QuantMXShapes shapes = BuildQuantMXShapes(input, self.dtype, out.dtype, performanceMode, axis);
    auto quantRaw = CreateQuantMXQuantRaw(shapes.quantShape, out.dtype);
    auto expRaw = torch::zeros(shapes.expShape, torch::TensorOptions().dtype(torch::kUInt8));
    auto scalingTemp = CreateQuantMXScalingTemp(shapes.scalingShape, out.dtype);
    auto maxTemp = torch::zeros(shapes.groupedShape, torch::TensorOptions().dtype(torch::kFloat32));
    if (shapes.isDnAxis) {
        auto inputFlat = input.view({shapes.prefixRows, shapes.mDim, shapes.nDim});
        auto inputContiguous = inputFlat.contiguous();
        FillQuantMXDn(inputContiguous.data_ptr<float>(), quantRaw.data_ptr<uint8_t>(), expRaw.data_ptr<uint8_t>(),
                      scalingTemp.data_ptr<float>(), maxTemp.data_ptr<float>(), shapes, self.dtype, out.dtype, mode);
        CopyQuantMXOutputs(tout, texp, tmax, tscaling, quantRaw, expRaw, maxTemp, scalingTemp, shapes);
        return;
    }
    auto inputFlat = input.view({shapes.rows, shapes.cols});
    auto quantFlat = quantRaw.view({shapes.rows, shapes.quantCols});
    auto expFlat = expRaw.view({shapes.rows, shapes.groupCols});
    auto scalingFlat = scalingTemp.view({shapes.rows, shapes.groupCols * (self.dtype == DT_FP32 ? 2 : 1)});
    auto maxFlat = maxTemp.view({shapes.rows, shapes.groupCols});

    const auto* inputPtr = inputFlat.data_ptr<float>();
    auto* quantPtr = quantFlat.data_ptr<uint8_t>();
    auto* expPtr = expFlat.data_ptr<uint8_t>();
    auto* scalingPtr = scalingFlat.data_ptr<float>();
    auto* maxPtr = maxFlat.data_ptr<float>();

    FillQuantMXRows(inputPtr, quantPtr, expPtr, scalingPtr, maxPtr, shapes.rows, shapes.cols, shapes.groupCols,
                    shapes.quantCols, self.dtype, out.dtype, performanceMode, mode);
    CopyQuantMXOutputs(tout, texp, tmax, tscaling, quantRaw, expRaw, maxTemp, scalingTemp, shapes);
}

#define HIF4_QUANT_BLOCK 64
#define HIF4_QUANT_SUB_BLOCK 8
#define HIF4_QUANT_MICRO_BLOCK 4

static constexpr int64_t kHiF4MicroPerBlock = 16;
static constexpr int64_t kHiF4SubPerBlock = 8;
static constexpr int kHiF4E6M2ExpBias = 48;
static constexpr int kHiF4E6M2ExpMin = -48;
static constexpr int kHiF4E6M2ExpMax = 15;
// bf16(1/7) == 0x3E12 == 0.142578125, pre-multiplied into Ma before the e6m2 cast.
static constexpr float kHiF4Recp7 = 0.142578125f;
// e1m2 (S1P2) magnitudes: value = (-1)^S * (P + M * 0.25)
static constexpr float kHiF4E1M2Values[8] = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 1.75f};

static uint8_t EncodeE1M2(float value)
{
    if (std::isnan(value)) {
        return 0x7u; // e1m2 has no NaN code; saturate to max magnitude
    }
    const uint8_t sign = value < 0.0f ? 0x8u : 0x0u;
    const float mag = std::fabs(value);
    if (std::isinf(mag)) {
        return static_cast<uint8_t>(sign | 0x7u);
    }
    int best = 0;
    float minDiff = std::fabs(kHiF4E1M2Values[0] - mag);
    for (int code = 1; code < 0x8; ++code) {
        const float diff = std::fabs(kHiF4E1M2Values[code] - mag);
        if (diff < minDiff) {
            minDiff = diff;
            best = code;
        } else if (FloatToBits(diff) == FloatToBits(minDiff)) {
            best = (best % 0x2 == 0) ? best : code; // tie: round to even code
        }
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(best));
}

static uint8_t EncodeE6M2(float maxAbs)
{
    if (std::isnan(maxAbs)) {
        return 0xFFu; // e6m2 NaN
    }
    const float value = RoundToBf16(std::fabs(maxAbs));
    if (std::isinf(value)) {
        return 0xFEu; // saturate to max finite e6m2 (0xFF is reserved for NaN)
    }
    if ((FloatToBits(value) & 0x7FFFFFFFu) == 0u) {
        return 0u;
    }
    const float scaled = RoundToBf16(value * kHiF4Recp7);
    if ((FloatToBits(scaled) & 0x7FFFFFFFu) == 0u) {
        return 0u;
    }
    const int expRaw = std::clamp(static_cast<int>(std::floor(std::log2(scaled))), kHiF4E6M2ExpMin, kHiF4E6M2ExpMax);
    int biasedExp = expRaw + kHiF4E6M2ExpBias;
    const float mantissaFrac = scaled / std::ldexp(1.0f, expRaw);
    int mantBits = static_cast<int>(std::nearbyint((mantissaFrac - 1.0f) * 4.0f));
    if (mantBits >= 0x4) {
        mantBits = 0;
        biasedExp += 1;
    }
    if (biasedExp > 0x3F || (biasedExp == 0x3F && mantBits == 0x3)) {
        biasedExp = 0x3F;
        mantBits = 0x2; // 0xFF is NaN in e6m2; saturate to max finite
    }
    return static_cast<uint8_t>((biasedExp << 0x2) | mantBits);
}

static float DecodeE6M2(uint8_t code)
{
    const int exp = static_cast<int>((code >> 2) & 0x3Fu);
    const int mant = static_cast<int>(code & 0x03u);
    if (exp == 0 && mant == 0) {
        return 0.0f;
    }
    return (1.0f + mant * 0.25f) * std::ldexp(1.0f, exp - kHiF4E6M2ExpBias);
}

static float ReciprocalE6M2(uint8_t code)
{
    const double value = static_cast<double>(DecodeE6M2(code));
    if (!(value > 0.0)) {
        return 0.0f;
    }
    return RoundToBf16(static_cast<float>(1.0 / value));
}

static int32_t PackHiF4ScaleWord(uint8_t ea, const uint8_t* eb, const uint8_t* ec)
{
    uint32_t ebByte = 0;
    for (int64_t i = 0; i < kHiF4SubPerBlock; ++i) {
        ebByte |= (eb[i] & 0x1u) != 0 ? (1u << i) : 0u;
    }
    uint32_t ecLow = 0;
    uint32_t ecHigh = 0;
    for (int64_t j = 0; j < kHiF4MicroPerBlock; ++j) {
        const uint32_t bit = (ec[j] & 0x1u) != 0 ? 1u : 0u;
        if (j < 0x8) {
            ecLow |= bit << j;
        } else {
            ecHigh |= bit << (j - 0x8);
        }
    }
    const uint32_t word = static_cast<uint32_t>(ea) | (ebByte << 8) | (ecLow << 16) | (ecHigh << 24);
    return static_cast<int32_t>(word);
}

struct QuantHiF4Shapes {
    std::vector<int64_t> quantShape; // rank n, last dim packed
    std::vector<int64_t> scaleShape; // rank n, last dim / 64: one uint32 word per Block
    int64_t rows;
    int64_t cols;
    int64_t totalElem;
    int64_t totalGroups;
    int64_t groupCols;
    int64_t quantCols;
};

static QuantHiF4Shapes BuildQuantHiF4Shapes(const torch::Tensor& input, DataType quantDtype, int64_t axis)
{
    QuantHiF4Shapes shapes;
    shapes.quantShape = input.sizes().vec();
    const int64_t rank = static_cast<int64_t>(shapes.quantShape.size());
    const int64_t normalizedAxis = axis < 0 ? axis + rank : axis;
    ASSERT(CalculatorErrorScene::QUANTHIF4_RANK_INVALID, normalizedAxis >= 0 && normalizedAxis < rank)
        << "QuantHiF4 axis is out of range. Current axis: " << axis << ", input rank: " << rank;
    ASSERT(CalculatorErrorScene::QUANTHIF4_RANK_INVALID, normalizedAxis == rank - 1)
        << "QuantHiF4 interpreter only supports the last axis. Current axis: " << axis << ", input rank: " << rank;
    shapes.cols = shapes.quantShape.back();
    ASSERT(CalculatorErrorScene::QUANTHIF4_RANK_INVALID, shapes.cols % 0x2 == 0)
        << "QuantHiF4 requires an even valid last dimension. Current last dim: " << shapes.cols;
    shapes.totalElem = input.numel();

    shapes.rows = 1;
    for (size_t i = 0; i + 1 < shapes.quantShape.size(); ++i) {
        shapes.rows *= shapes.quantShape[i];
    }
    shapes.groupCols = (shapes.cols + HIF4_QUANT_BLOCK - 1) / HIF4_QUANT_BLOCK;
    shapes.totalGroups = shapes.rows * shapes.groupCols;
    shapes.scaleShape = shapes.quantShape;
    shapes.scaleShape.back() = shapes.groupCols;
    shapes.quantShape.back() = LastDimPackedCount(shapes.cols, quantDtype);
    shapes.quantCols = shapes.quantShape.back();

    return shapes;
}

static void FillQuantHiF4Block(const float* src, uint8_t* quantPtr, const QuantHiF4Shapes& shapes, int64_t group,
                               int32_t* expPtr, int64_t scaleAlg)
{
    const int64_t row = group / shapes.groupCols;
    const int64_t colInRow = group % shapes.groupCols * HIF4_QUANT_BLOCK;
    // A partial final group is zero-padded independently for every row.
    float blockSrc[HIF4_QUANT_BLOCK] = {};
    const int64_t count = std::min<int64_t>(HIF4_QUANT_BLOCK, shapes.cols - colInRow);
    std::copy_n(src + row * shapes.cols + colInRow, count, blockSrc);

    // ---- Stage 1: per-4 / per-8 / per-64 abs-max, all in BF16 precision ----
    // NaN propagates through every reduce level, matching the NumPy golden's
    // ndarray.max() semantics.
    float microMax[kHiF4MicroPerBlock];
    float subMax[kHiF4SubPerBlock];
    float blockMax = 0.0f;
    for (int64_t j = 0; j < kHiF4MicroPerBlock; ++j) {
        float mc = 0.0f;
        bool hasNaN = false;
        for (int64_t k = 0; k < HIF4_QUANT_MICRO_BLOCK; ++k) {
            const float val = RoundToBf16(std::fabs(blockSrc[j * HIF4_QUANT_MICRO_BLOCK + k]));
            hasNaN = hasNaN || std::isnan(val);
            mc = std::isnan(val) ? mc : std::max(mc, val);
        }
        microMax[j] = hasNaN ? std::numeric_limits<float>::quiet_NaN() : mc;
        blockMax = std::isnan(microMax[j]) ? microMax[j] : std::max(blockMax, microMax[j]);
    }
    for (int64_t i = 0; i < kHiF4SubPerBlock; ++i) {
        float mb = 0.0f;
        for (int64_t j = 0; j < HIF4_QUANT_SUB_BLOCK / HIF4_QUANT_MICRO_BLOCK; ++j) {
            const float val = microMax[i * (HIF4_QUANT_SUB_BLOCK / HIF4_QUANT_MICRO_BLOCK) + j];
            mb = std::isnan(val) ? val : std::max(mb, val);
        }
        subMax[i] = mb;
    }

    // ---- Stage 2: Ea / Eb / Ec and the per-4 scaling factor ----
    const uint8_t ea = EncodeE6M2(blockMax);
    const float eaRec = ReciprocalE6M2(ea);

    uint8_t ebBits[kHiF4SubPerBlock];
    float ebRec[kHiF4SubPerBlock];
    for (int64_t i = 0; i < kHiF4SubPerBlock; ++i) {
        ebBits[i] = RoundToBf16(subMax[i] * eaRec) >= (scaleAlg == 1 ? 3.75f : 4.0f) ? 1u : 0u;
        ebRec[i] = ebBits[i] != 0 ? 0.5f : 1.0f;
    }

    uint8_t ecBits[kHiF4MicroPerBlock];
    float scale[kHiF4MicroPerBlock];
    for (int64_t j = 0; j < kHiF4MicroPerBlock; ++j) {
        const float ebRecForMicro = ebRec[j * HIF4_QUANT_MICRO_BLOCK / HIF4_QUANT_SUB_BLOCK];
        const float ecTmp = RoundToBf16(RoundToBf16(microMax[j] * eaRec) * ebRecForMicro);
        ecBits[j] = ecTmp >= (scaleAlg == 1 ? 1.875f : 2.0f) ? 1u : 0u;
        const float ecRec = ecBits[j] != 0 ? 0.5f : 1.0f;
        scale[j] = RoundToBf16(eaRec * RoundToBf16(ebRecForMicro * ecRec));
    }

    expPtr[group] = PackHiF4ScaleWord(ea, ebBits, ecBits);

    // ---- Stage 3: scale and cast each element to its e1m2 code ----
    for (int64_t j = 0; j < kHiF4MicroPerBlock; ++j) {
        for (int64_t k = 0; k < HIF4_QUANT_MICRO_BLOCK; ++k) {
            const int64_t col = colInRow + j * HIF4_QUANT_MICRO_BLOCK + k;
            if (col >= shapes.cols) {
                continue;
            }
            const float scaled = RoundToBf16(blockSrc[j * HIF4_QUANT_MICRO_BLOCK + k] * scale[j]);
            const uint8_t encoded = EncodeE1M2(scaled);
            uint8_t& packed = quantPtr[row * shapes.quantCols + col / 0x2];
            packed = (col & 1) == 0 ? static_cast<uint8_t>((packed & 0xF0u) | encoded) :
                                      static_cast<uint8_t>((packed & 0x0Fu) | (encoded << 0x4));
        }
    }
}

static void QuantHiF4(const TensorData& out, const TensorData& exp, const TensorData& scratch, const TensorData& self,
                      int64_t scaleAlg, int64_t axis)
{
    auto tout = From(out);
    auto texp = From(exp);
    auto input = From(self).second.to(torch::kFloat32).contiguous();
    ASSERT(CalculatorErrorScene::QUANTHIF4_RANK_INVALID, input.dim() >= 1 && input.dim() <= 0x4)
        << "QuantHiF4 supports 1D to 4D input.";
    ASSERT(CalculatorErrorScene::QUANTHIF4_RANK_INVALID, self.dtype == DT_BF16) << "QuantHiF4 requires BF16 input.";
    ASSERT(CalculatorErrorScene::QUANTHIF4_RANK_INVALID, scaleAlg == 0 || scaleAlg == 1)
        << "QuantHiF4 scaleAlg must be 0 or 1.";
    const auto shapes = BuildQuantHiF4Shapes(input, out.dtype, axis);
    auto quant = torch::zeros(shapes.quantShape, torch::TensorOptions().dtype(torch::kUInt8));
    auto exponent = torch::zeros(shapes.scaleShape, torch::TensorOptions().dtype(torch::kInt32));
    for (int64_t group = 0; group < shapes.totalGroups; ++group) {
        FillQuantHiF4Block(input.data_ptr<float>(), quant.data_ptr<uint8_t>(), shapes, group,
                           exponent.data_ptr<int32_t>(), scaleAlg);
    }
    tout.first.copy_(quant);
    texp.first.copy_(exponent);
    // Scratch contents are internal and do not participate in numerical results.
    From(scratch).first.zero_();
}

static struct CalcOps calcOps = {
    .Random = Random,
    .AllClose = AllClose,
    .Cast = Cast,
    .Exp = Exp,
    .Exp2 = Exp2,
    .Expm1 = Expm1,
    .Sin = Sin,
    .Cos = Cos,
    .Erf = Erf,
    .Digamma = Digamma,
    .Sinh = Sinh,
    .Cosh = Cosh,
    .Erfc = Erfc,
    .Asin = Asin,
    .Acos = Acos,
    .ASinh = ASinh,
    .ACosh = ACosh,
    .Atanh = Atanh,
    .Neg = Neg,
    .Pack = Pack,
    .UnPack = UnPack,
    .Rsqrt = Rsqrt,
    .Sign = Sign,
    .Signbit = Signbit,
    .Tanh = Tanh,
    .Tan = Tan,
    .Sqrt = Sqrt,
    .Ceil = Ceil,
    .Floor = Floor,
    .Trunc = Trunc,
    .Round = Round,
    .Reciprocal = Reciprocal,
    .Relu = Relu,
    .Log1p = Log1p,
    .Pad = Pad,
    .FillPad = FillPad,
    .BitwiseNot = BitwiseNot,
    .Abs = Abs,
    .Brcb = Brcb,
    .WhereTT = WhereTT,
    .WhereTS = WhereTS,
    .WhereST = WhereST,
    .WhereSS = WhereSS,
    .LReLU = LReLU,
    .Ln = Ln,
    .IsFinite = IsFinite,
    .IsNan = IsNan,
    .LogicalNot = LogicalNot,
    .Range = Range,
    .Compare = Compare,
    .Cmps = Cmps,
    .Hypot = Hypot,
    .PReLU = PReLU,
    .LogicalAnd = LogicalAnd,
    .Uniform = Uniform,
    .AddS = AddS,
    .SubS = SubS,
    .MulS = MulS,
    .DivS = DivS,
    .FloorDivS = FloorDivS,
    .FmodS = FmodS,
    .RemainderS = RemainderS,
    .RemainderRS = RemainderRS,
    .PowS = PowS,
    .BitwiseAndS = BitwiseAndS,
    .BitwiseOrS = BitwiseOrS,
    .BitwiseXorS = BitwiseXorS,
    .GcdS = GcdS,
    .Add = Add,
    .Sub = Sub,
    .Mul = Mul,
    .Div = Div,
    .FloorDiv = FloorDiv,
    .DivMod = DivMod,
    .Fmod = Fmod,
    .Remainder = Remainder,
    .Pow = Pow,
    .BitwiseAnd = BitwiseAnd,
    .BitwiseOr = BitwiseOr,
    .BitwiseXor = BitwiseXor,
    .ExpandExpDif = ExpandExpDif,
    .CopySign = CopySign,
    .Gcd = Gcd,
    .PairSum = PairSum,
    .PairMax = PairMax,
    .PairMin = PairMin,
    .PairProd = PairProd,
    .Min = Min,
    .Max = Max,
    .MinS = MinS,
    .MaxS = MaxS,
    .RowSumExpand = RowSumExpand,
    .RowMinExpand = RowMinExpand,
    .RowMaxExpand = RowMaxExpand,
    .RowSumSingle = RowSumSingle,
    .RowMinSingle = RowMinSingle,
    .RowMaxSingle = RowMaxSingle,
    .RowProdSingle = RowProdSingle,
    .RowMinLine = RowMinLine,
    .RowMaxLine = RowMaxLine,
    .RowProdLine = RowProdLine,
    .RowArgMaxSingle = RowArgMaxSingle,
    .RowArgMinSingle = RowArgMinSingle,
    .RowArgMaxWithValueSingle = RowArgMaxWithValueSingle,
    .RowArgMinWithValueSingle = RowArgMinWithValueSingle,
    .RowArgMaxWithValueLine = RowArgMaxWithValueLine,
    .RowArgMinWithValueLine = RowArgMinWithValueLine,
    .PairArgMax = PairArgMax,
    .PairArgMin = PairArgMin,
    .OneHot = OneHot,
    .ExpandS = ExpandS,
    .Expand = Expand,
    .GatherElements = GatherElements,
    .GatherMask = GatherMask,
    .IndexAdd = IndexAdd,
    .TriU = TriU,
    .TriL = TriL,
    .CumSum = CumSum,
    .CumProd = CumProd,
    .IndexPut = IndexPut,
    .Atan = Atan,
    .Atan2 = Atan2,
    .Reshape = Reshape,
    .Permute = Permute,
    .Transpose = Transpose,
    .ReduceAcc = ReduceAcc,
    .Copy = Copy,
    .ScatterUpdate = ScatterUpdate,
    .ScatterElement = ScatterElement,
    .Scatter = Scatter,
    .FormatND2NZ = FormatND2NZ,
    .FormatNZ2ND = FormatNZ2ND,
    .QuantPreCompute = QuantPreCompute,
    .MatMul = MatMul,
    .Quantize = Quantize,
    .Dequantize = Dequantize,
    .Conv = Conv,
    .FormatTransConv = FormatTransConv,
    .ConvFmapND2NZ = ConvFmapND2NZ,
    .ConvWeightND2FZ = ConvWeightND2FZ,
    .ConvLoad3D = ConvLoad3D,
    .ConvLoad2D = ConvLoad2D,
    .ConvTransL0C = ConvTransL0C,
    .BitSort = BitSort,
    .TiledMrgSort = TiledMrgSort,
    .Extract = Extract,
    .MrgSort = MrgSort,
    .TopK = TopK,
    .QuantMX = QuantMX,
    .QuantHiF4 = QuantHiF4,
    .Interleave = Interleave,
    .DeInterleave = DeInterleave,
    .DeInterleaveSingle = DeInterleaveSingle,
    .TopkSort = TopkSort,
    .TopkMerge = TopkMerge,
    .TopkExtract = TopkExtract,
    .TwoTileMrgSort = TwoTileMrgSort,
    .Sort = Sort,
    .Gather = Gather,
    .GatherINUB = GatherINUB,
    .GatherInL1 = GatherInL1,
    .BitwiseRightShift = BitwiseRightShift,
    .BitwiseLeftShift = BitwiseLeftShift,
    .BitwiseRightShiftS = BitwiseRightShiftS,
    .BitwiseLeftShiftS = BitwiseLeftShiftS,
    .SBitwiseRightShift = SBitwiseRightShift,
    .SBitwiseLeftShift = SBitwiseLeftShift,
    .NanBinary = NanBinary,
    .NanScalar = NanScalar,
    .NanReduce = NanReduce,
    .NanPairArg = NanPairArg,
    .ViewType = ViewType,
};

extern "C" struct CalcOps* GetCalcOps() { return &calcOps; }
} // namespace npu::tile_fwk
