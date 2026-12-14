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
 * @file backend_cce_ops.cpp
 * \brief Backend op registration for BackendCCE
 *
 * This file registers all block operations for the CCE backend.
 * Each registration specifies the pipe type and CCE codegen function.
 */

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend_cce.h"
#include "backend/common/backend.h"
#include "backend/common/backend_utils.h"
#include "ir/op_attr_types.h"
#include "codegen/cce/cce_codegen.h"
#include "codegen/codegen_base.h"
#include "core/ir_error.h"
#include "core/logging.h"
#include "interface/inner/dist_utils.h"
#include "ir/expr.h"
#include "ir/kind_traits.h"
#include "ir/memref.h"
#include "ir/pipe.h"
#include "ir/transforms/sanitizer_layout.h"
#include "ir/type.h"
#include "ir/type_inference.h"
#include "pypto_pro/error.h"
#include "tilefwk/tilefwk_error.h"

namespace pypto {
namespace backend {
using ir::DataType;
using npu::tile_fwk::ExternalError;

// ============================================================================
// Helper Functions for CCE Code Generation
// ============================================================================

static int NextDebugDumpId()
{
    static int nextDebugDumpId = 0;
    return nextDebugDumpId++;
}

static std::string JoinExpressions(const std::vector<std::string>& expressions, const std::string& delimiter)
{
    std::ostringstream oss;
    for (size_t i = 0; i < expressions.size(); ++i) {
        if (i > 0)
            oss << delimiter;
        oss << expressions[i];
    }
    return oss.str();
}

static void EmitDebugLocationHeaderCCE(codegen::CCECodegen& codegen, const ir::Span& span, const std::string& opName)
{
    std::string header = debug_printf::FormatDebugLocationHeader(span, opName);
    if (!header.empty()) {
        codegen.Emit("pypto::aicore::printf(\"" + debug_printf::EscapeStringLiteral(header + "\n") + "\");");
    }
}

static bool NeedsPtoPrintfSignedLongLong(const DataType& dtype, char conversion)
{
    return (conversion == 'd' || conversion == 'i') && dtype == DataType::INT64;
}

static bool NeedsPtoPrintfUnsignedLongLong(const DataType& dtype, char conversion)
{
    return (conversion == 'u' || conversion == 'x') && dtype == DataType::UINT64;
}

static std::string RewritePtoPrintfFormatForScalarType(const std::string& formatSegment, char conversion,
                                                       const DataType& dtype)
{
    const bool signedLongLong = NeedsPtoPrintfSignedLongLong(dtype, conversion);
    const bool unsignedLongLong = NeedsPtoPrintfUnsignedLongLong(dtype, conversion);
    if (!signedLongLong && !unsignedLongLong) {
        return formatSegment;
    }

    size_t convIdx = debug_printf::FindPrintfConversionIndex(formatSegment);
    std::string rewritten = formatSegment;
    if (conversion == 'd') {
        rewritten.replace(convIdx, 1, "lld");
    } else if (conversion == 'i') {
        rewritten.replace(convIdx, 1, "lli");
    } else if (conversion == 'u') {
        rewritten.replace(convIdx, 1, "llu");
    } else {
        rewritten.replace(convIdx, 1, "llx");
    }
    return rewritten;
}

static std::string CastPtoPrintfArgIfNeeded(const std::string& arg, const DataType& dtype, char conversion)
{
    if (conversion == 'f') {
        return arg;
    }
    if (NeedsPtoPrintfSignedLongLong(dtype, conversion)) {
        return "static_cast<long long>(" + arg + ")";
    }
    if (NeedsPtoPrintfUnsignedLongLong(dtype, conversion)) {
        return "static_cast<unsigned long long>(" + arg + ")";
    }
    if (dtype == DataType::BOOL) {
        return conversion == 'u' ? "static_cast<unsigned int>(" + arg + ")" : "static_cast<int>(" + arg + ")";
    }
    if (dtype == DataType::INT8 || dtype == DataType::INT16) {
        return "static_cast<int>(" + arg + ")";
    }
    if (dtype == DataType::UINT8 || dtype == DataType::UINT16) {
        return "static_cast<unsigned int>(" + arg + ")";
    }
    return arg;
}

static std::string BuildPtoPrintfCall(const std::string& format, const std::vector<std::string>& args,
                                      const std::vector<DataType>& argDtypes)
{
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == argDtypes.size())
        << "debug.printf argument/type count mismatch";

    auto segments = debug_printf::ParsePrintfSegments(format);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, segments.size() == args.size())
        << "debug.printf format expects " << segments.size() << " scalar arguments, but got " << args.size();

    if (format.empty()) {
        return "";
    }

    std::string rewrittenFormat = segments.empty() ? format : "";
    std::vector<std::string> rewrittenArgs;
    for (size_t i = 0; i < segments.size(); ++i) {
        rewrittenFormat += RewritePtoPrintfFormatForScalarType(segments[i].formatSegment, segments[i].conversion,
                                                               argDtypes[i]);
        rewrittenArgs.push_back(CastPtoPrintfArgIfNeeded(args[i], argDtypes[i], segments[i].conversion));
    }

    std::string call = "pypto::aicore::printf(\"" + debug_printf::EscapeStringLiteral(rewrittenFormat) + "\"";
    for (const auto& arg : rewrittenArgs) {
        call += ", " + arg;
    }
    return call + ");";
}

static std::vector<std::string> BuildTensorDumpStride(codegen::CCECodegen& codegen, const ir::TensorTypePtr& tensorType)
{
    const size_t rank = tensorType->shape_.size();
    std::vector<std::string> stride(rank, "1");
    if (cce::IsNZTensorType(tensorType)) {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_SHAPE, rank >= 2)
            << "debug.dump_tensor NZ lowering requires a tensor rank of at least 2";
        const size_t rowAxis = rank - 2;
        const int64_t c0 = cce::GetNZInnerCols(tensorType->dtype_);
        const std::string paddedRows = codegen.ComputeAlignedShapeDimension(tensorType->shape_[rowAxis], 16);
        const std::string paddedCols = codegen.ComputeAlignedShapeDimension(tensorType->shape_[rank - 1], c0);
        for (size_t axis = 0; axis < rowAxis; ++axis) {
            std::vector<std::string> factors;
            for (size_t inner = axis + 1; inner < rowAxis; ++inner) {
                factors.push_back(codegen.GetExprAsCode(tensorType->shape_[inner]));
            }
            factors.push_back(paddedRows);
            factors.push_back(paddedCols);
            stride[axis] = "(" + JoinExpressions(factors, " * ") + ")";
        }
        stride[rowAxis] = paddedRows;
        stride[rank - 1] = std::to_string(c0);
        return stride;
    }

    return codegen.BuildTensorStrideExpressions(tensorType);
}

static std::string StrConstValue(const ir::ExprPtr& expr)
{
    auto literal = ir::As<ir::ConstStringLiteral>(expr);
    return literal ? literal->value_ : "";
}

static void EmitDumpMetadataCCE(codegen::CCECodegen& codegen, const ir::CallPtr& op, const std::string& opName)
{
    if (op->GetKwarg<bool>("show_location", false)) {
        EmitDebugLocationHeaderCCE(codegen, op->span_, opName);
    }
    std::string dumpFlag;
    const size_t argCount = op->args_.size();
    if (argCount == 2 || argCount == 4) {
        dumpFlag = StrConstValue(op->args_[argCount - 1]);
    }
    if (dumpFlag.empty()) {
        return;
    }
    codegen.Emit("pypto::aicore::printf(\"[flag] %s\\n\", \"" + debug_printf::EscapeStringLiteral(dumpFlag) + "\");");
}

static std::string MakeDebugDumpTensorCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() >= 1 && op->args_.size() <= 4)
        << "debug.dump_tensor requires (tensor[, offsets, shapes][, dump_flag address]), but got " << op->args_.size();
    auto tensorVar = ir::As<ir::Var>(op->args_[0]);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, tensorVar) << "debug.dump_tensor first argument must be a Var";
    auto tensorType = ir::As<ir::TensorType>(tensorVar->GetType());
    PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, tensorType) << "debug.dump_tensor first argument must be TensorType";
    const std::string basePtr = codegen.GetPointer(codegen.GetVarName(tensorVar));
    const size_t rank = tensorType->shape_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_SHAPE, rank >= 1 && rank <= 5)
        << "debug.dump_tensor currently supports tensor rank 1..5, but got " << rank;
    const auto getExprCodes = [&codegen](const std::vector<ir::ExprPtr>& expressions) {
        std::vector<std::string> result;
        result.reserve(expressions.size());
        for (const auto& expression : expressions) {
            result.push_back(codegen.GetExprAsCode(expression));
        }
        return result;
    };
    std::vector<std::string> offsets(rank, "0");
    std::vector<ir::ExprPtr> shapeExprs = tensorType->shape_;
    const bool isNz = cce::IsNZTensorType(tensorType);
    if (op->args_.size() >= 3) {
        auto offsetsTuple = ir::As<ir::MakeTuple>(op->args_[1]);
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, offsetsTuple)
            << "debug.dump_tensor second argument must be a tuple (offsets)";
        auto shapesTuple = ir::As<ir::MakeTuple>(op->args_[2]);
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, shapesTuple)
            << "debug.dump_tensor third argument must be a tuple (shapes)";
        offsets = getExprCodes(offsetsTuple->elements_);
        shapeExprs = shapesTuple->elements_;
        if (isNz) {
            const size_t colAxis = tensorType->shape_.size() - 1;
            const int64_t c0 = cce::GetNZInnerCols(tensorType->dtype_);
            const auto knownColOffset = ir::GetConstantDimension(offsetsTuple->elements_[colAxis]);
            PRO_CODEGEN_CHECK(ExternalError::INVALID_FORMAT,
                              !knownColOffset.has_value() || knownColOffset.value() % c0 == 0)
                << "debug.dump_tensor: NZ column offset must be divisible by C0";
        }
    }
    // Validate the stride layout even when dump output is disabled.
    const auto stride = BuildTensorDumpStride(codegen, tensorType);
    if (!codegen.IsDebugPrintEnabled()) {
        return "";
    }
    const auto sourceShape = getExprCodes(tensorType->shape_);
    const auto shape = getExprCodes(shapeExprs);
    const std::string layout = isNz ? "pypto::aicore::DumpLayout::NZ" : "pypto::aicore::DumpLayout::ND";
    const int debugId = NextDebugDumpId();
    const std::string metadataPrefix = "__debug_dump_tensor_" + std::to_string(debugId);
    const std::string sourceShapeName = metadataPrefix + "_source_shape";
    const std::string offsetsName = metadataPrefix + "_offsets";
    const std::string shapeName = metadataPrefix + "_shape";
    const std::string strideName = metadataPrefix + "_stride";
    EmitDumpMetadataCCE(codegen, op, "dump_tensor");
    const std::string rankStr = std::to_string(rank);
    codegen.Emit("int64_t " + sourceShapeName + "[" + rankStr + "] = {" + JoinExpressions(sourceShape, ", ") + "};");
    codegen.Emit("int64_t " + offsetsName + "[" + rankStr + "] = {" + JoinExpressions(offsets, ", ") + "};");
    codegen.Emit("int64_t " + shapeName + "[" + rankStr + "] = {" + JoinExpressions(shape, ", ") + "};");
    codegen.Emit("int64_t " + strideName + "[" + rankStr + "] = {" + JoinExpressions(stride, ", ") + "};");
    const std::string viewName = metadataPrefix + "_view";
    const std::string innerRows = isNz ? "16" : "1";
    const std::string innerCols = isNz ? strideName + "[" + std::to_string(rank - 1) + "]" : "1";
    const bool logicalOrder = op->GetKwarg<bool>("logical_order", false);
    codegen.Emit("const pypto::aicore::DumpTensorView " + viewName + " = {" + sourceShapeName + ", " + offsetsName +
                 ", " + shapeName + ", " + strideName + ", " + rankStr + "U, " + innerRows + ", " + innerCols +
                 (logicalOrder ? ", false" : ", true") + "};");
    codegen.Emit("PYPTO_DUMP_TENSOR(" + layout + ", " + rankStr + ", " + basePtr + ", " + std::to_string(debugId) +
                 ", " + viewName + ");");
    return "";
}

static std::string MakeDebugPrintfCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);

    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, !op->args_.empty())
        << "debug.printf requires a format address as the first argument";
    std::string format = StrConstValue(op->args_[0]);
    if (op->GetKwarg<bool>("show_location", false)) {
        std::string location = debug_printf::FormatDebugLocation(op->span_);
        if (!location.empty()) {
            format = location + " " + format;
        }
    }

    std::vector<std::string> args;
    std::vector<DataType> argDtypes;
    args.reserve(op->args_.size() - 1);
    argDtypes.reserve(op->args_.size() - 1);

    for (size_t i = 1; i < op->args_.size(); ++i) {
        args.emplace_back(codegen.GetExprAsCode(op->args_[i]));
        if (ir::As<ir::PtrType>(op->args_[i]->GetType())) {
            // Pointer arguments are passed directly to PTO printf.
            argDtypes.emplace_back(DataType::INT64);
        } else {
            auto scalarType = ir::As<ir::ScalarType>(op->args_[i]->GetType());
            PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, scalarType)
                << "debug.printf argument must be ScalarType in CCE lowering";
            argDtypes.emplace_back(scalarType->dtype_);
        }
    }

    std::string call = BuildPtoPrintfCall(format, args, argDtypes);
    if (codegen.IsDebugPrintEnabled() && !call.empty()) {
        codegen.Emit(call);
    }
    return "";
}

static std::string MakeDebugDumpTileCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const size_t dumpArgCount = op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, dumpArgCount >= 1 && dumpArgCount <= 4)
        << "debug.dump_tile requires (tile[, offsets, shapes][, dump_flag address]), but got " << dumpArgCount;
    const std::string src = cce::GetOperandAsCode(codegen, op->args_[0]);
    auto tileType = ir::As<ir::TileType>(op->args_[0]->GetType());
    PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, tileType) << "debug.dump_tile first argument must be TileType";
    PRO_CODEGEN_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR, tileType->shape_.size() == 2)
        << "debug.dump_tile CCE lowering currently only supports 2D tiles";
    PRO_CODEGEN_CHECK(ExternalError::INVALID_SHAPE,
                      ir::As<ir::ConstInt>(tileType->shape_[0]) && ir::As<ir::ConstInt>(tileType->shape_[1]))
        << "debug.dump_tile CCE lowering requires static physical tile shape";
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, tileType->memref_.has_value())
        << "debug.dump_tile requires tile to have a memref";

    std::string rowOffset = "0";
    std::string colOffset = "0";
    std::string rows = codegen.GetExprAsCode(tileType->shape_[0]);
    std::string cols = codegen.GetExprAsCode(tileType->shape_[1]);
    if (op->args_.size() >= 3) {
        auto offsets = ir::As<ir::MakeTuple>(op->args_[1]);
        auto shapes = ir::As<ir::MakeTuple>(op->args_[2]);
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, offsets && shapes)
            << "debug.dump_tile offsets and shapes must be tuples";
        rowOffset = codegen.GetExprAsCode(offsets->elements_[0]);
        colOffset = codegen.GetExprAsCode(offsets->elements_[1]);
        rows = codegen.GetExprAsCode(shapes->elements_[0]);
        cols = codegen.GetExprAsCode(shapes->elements_[1]);
    }

    const auto tileLayout = cce::GetTileTensorLayout(tileType->hardwareInfo_.value_or(ir::HardwareInfo{}));
    PRO_CODEGEN_CHECK(ExternalError::INVALID_FORMAT, tileLayout.has_value())
        << "debug.dump_tile has an unsupported Tile layout";
    const bool logicalOrder = op->GetKwarg<bool>("logical_order", false);

    if (!codegen.IsDebugPrintEnabled()) {
        return "";
    }
    const std::string layoutName = ir::EnumToString(tileLayout.value());
    const std::string layout = "pypto::aicore::DumpLayout::" + layoutName.substr(layoutName.find("::") + 2);
    const int debugId = NextDebugDumpId();
    EmitDumpMetadataCCE(codegen, op, "dump_tile");
    std::vector<std::string> dumpArgs = {src, std::to_string(debugId), rowOffset, colOffset, rows, cols};
    dumpArgs.emplace_back(logicalOrder ? "false" : "true");
    codegen.Emit("PYPTO_DUMP_TILE_WINDOW(" + layout + ", " + JoinExpressions(dumpArgs, ", ") + ");");
    return "";
}

// Helper function for get_block_idx (returns value expression).
// Emits the pypto_block_meta.h accessor, which keeps the AscendC GetBlockIdx() contract
// (AIV: global AIV index; AIC: AIC index) and resolves to the SuperKernel per-core
// record or the raw builtin at compile time (__PYPTO_SK_BLOCK__), so the generated
// source is identical for both builds.
static std::string MakeBlockGetBlockIdxCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 0) << "get_block_idx requires no arguments";
    (void)codegenBase;
    return "(int64_t)(__pypto_block_idx_value())";
}

// Helper for dynamic_input_ptr: address of the i-th tensor in a runtime-variadic (DYNAMIC) input
// descriptor. The descriptor layout is read directly -- word[0] is the byte offset from the
// descriptor head to the address array, and the array holds one uint64 address per listed tensor,
// i.e. exactly what AscendC::ListTensorDesc::GetDataPtr does internally:
//     addr(i) = *( (__gm__ uint64_t*)((__gm__ uint8_t*)x + word[0]) + i )
// Reading it directly keeps the op independent of the AscendC list-tensor header (no include is
// injected) and identical on the pto-isa (direct-launch) and OPC paths, matching dynamic_input_dim.
// Returns a pointer expression (not a value); a following ptr.make_tensor turns it into a typed view.
static std::string MakeBlockDynamicInputPtrCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 2)
        << "dynamic_input_ptr requires 2 arguments";
    auto& cg = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    std::string x = cg.GetExprAsCode(op->args_[0]);
    std::string i = cg.GetExprAsCode(op->args_[1]);
    auto ptrType = ir::As<ir::PtrType>(op->GetType());
    PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, ptrType != nullptr) << "dynamic_input_ptr result must be a PtrType";
    const auto dtype = ir::ExtractPtrElemDataType(ptrType);
    const auto ctype = dtype.ToCTypeString();
    // INT4 and UINT4 have IR spellings but no addressable C element type.
    PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE,
                      ctype != IR_KW_TYPE_UNKNOWN && dtype != ir::DataType::INT4 && dtype != ir::DataType::UINT4)
        << "dynamic_input_ptr: descriptor dtype " << dtype.ToString()
        << " requires an addressable C element type (DT_INT4/DT_UINT4/DT_FP4 are not supported)";
    std::string word0 = "*reinterpret_cast<__gm__ uint64_t*>(" + x + ")";
    return "(reinterpret_cast<__gm__ " + ctype + "*>(*(reinterpret_cast<__gm__ uint64_t*>(" +
           "reinterpret_cast<__gm__ uint8_t*>(" + x + ") + " + word0 + ") + (" + i + "))))";
}

// Helper for dynamic_input_dim: read shape(axis) of the i-th tensor in a runtime-variadic
// (DYNAMIC) input descriptor (dim != 0 form). Reads the descriptor layout directly instead of
// AscendC::ListTensorDesc::GetDesc / TensorDesc::GetShape, because those are __NPU_ARCH__-guarded
// and unavailable in the pto-isa (direct-launch) path.
//   word[0] = dataPtrOffset; word[1] = dim(low32) | count(high32);
//   shape structs: <count> entries of (1+dim) words at word[1..];
//   tensor i's shape[axis] is word[1 + i*(1 + dim) + 1 + axis].
static std::string MakeBlockDynamicInputDimCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 3)
        << "dynamic_input_dim requires 3 arguments";
    auto& cg = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    std::string x = cg.GetExprAsCode(op->args_[0]);
    std::string i = cg.GetExprAsCode(op->args_[1]);
    std::string axis = cg.GetExprAsCode(op->args_[2]);
    std::string base = "reinterpret_cast<__gm__ int64_t*>(" + x + ")";
    std::string dim = "(*( " + base + " + 1) & 0xffffffff)";
    std::string a = "(int64_t)(" + axis + ")";
    // Guard: 0 <= axis < dim (out-of-range traps instead of reading a wrong word -- past the
    // shape block for axis >= dim, and before it for a negative axis).
    return "((0 <= " + a + " && " + a + " < (int64_t)(" + dim + ")) ? *( " + base + " + (1 + (int64_t)(" + i +
           ")*(1 + (int64_t)(" + dim + ")) + 1 + " + a + ")) : (trap(), (int64_t)(-1)))";
}

static std::string TileConstructorArgs(codegen::CCECodegen& codegen, const ir::TileTypePtr& type)
{
    // A conv-layout tile is a pto::ConvTile whose whole shape is carried by ConvTileShape<...>;
    // pto's ConvTile has no (dims...) constructor form for static shapes, so emit no ctor args.
    if (type->hardwareInfo_.has_value() && type->hardwareInfo_->convLayout >= 0) {
        return "";
    }
    std::vector<std::string> dims;
    for (size_t i = 0; i < type->shape_.size(); ++i) {
        ir::ExprPtr valid = type->tileView_ && i < type->tileView_->validShape.size() ? type->tileView_->validShape[i] :
                                                                                        nullptr;
        if (!valid || ir::As<ir::ConstInt>(valid)->value_ == -1) {
            dims.push_back(codegen.GetExprAsCode(type->shape_[i]));
        }
    }
    return JoinExpressions(dims, ", ");
}

static std::vector<std::string> InheritedMutexIds(codegen::CCECodegen& codegen, const ir::ExprPtr& source)
{
    std::vector<std::string> ids;
    auto type = ir::As<ir::MutexTileType>(source->GetType());
    const auto value = codegen.GetExprAsCode(source);
    for (uint32_t i = 0; i < type->mutexCount_; ++i)
        ids.push_back(value + ".mutex_ids[" + std::to_string(i) + "]");
    return ids;
}

static void DeclareTile(codegen::CCECodegen& codegen, const ir::TileTypePtr& type, const std::string& target,
                        const std::string& ctor, const std::vector<std::string>& ids)
{
    const auto alias = target + "_Type";
    codegen.Emit("using " + alias + " = " + codegen.GetGeneratedType(type) + ";");
    codegen.Emit(alias + " " + target + "{" + alias + "::PtoTile(" + ctor + "), {" + JoinExpressions(ids, ", ") +
                 "}};");
}

// Construct the complete descriptor at the allocation op, where all operands are in scope.
static std::string MakeBlockCreateMutexTileCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const auto target = codegen.GetCurrentResultTarget();
    auto type = ir::As<ir::TileType>(op->GetType());
    std::vector<std::string> ids;
    for (const auto& id : ir::As<ir::MakeTuple>(op->args_[2])->elements_)
        ids.push_back(codegen.GetExprAsCode(id));
    DeclareTile(codegen, type, target, TileConstructorArgs(codegen, type), ids);
    if (type->memref_) {
        const auto addr = codegen.GetConstIntValue((*type->memref_)->addr_);
        std::ostringstream address;
        address << "0x" << std::hex << addr;
        codegen.Emit("TASSIGN(" + target + ".tile, " + address.str() + ");");
    }
    return target;
}

// Helper for ptr.make_tensor (tensor view). Emits the GlobalTensor declaration in place
// at the make_tensor op: the source pointer (op->args_[0]) is already in C++ scope here
// (a function parameter or an earlier ptr.addptr local), so we resolve it directly via
// GetExprAsCode instead of relying on PtrType base/offset annotations (those are ptoas-only).
// The view's access_shape/is_transpose/tile_dims come from the prescanned TensorDefs, looked up
// by the assignment target name -- one per layout its accesses need. Returns "" (no inline value).
static std::string MakeBlockMakeTensorCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& cg = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    const std::string name = cg.GetCurrentResultTarget();
    // The source of the view is either a raw pointer (PtrType) or an existing tensor (TensorType,
    // re-viewed with a new shape/stride). Resolve the base pointer accordingly and record the
    // source element dtype.
    std::string ptrCode;
    ir::DataType sourceDtype;
    if (auto ptrType = ir::As<ir::PtrType>(op->args_[0]->GetType())) {
        ptrCode = cce::GetOperandAsCode(cg, op->args_[0]);
        sourceDtype = ir::ExtractPtrElemDataType(ptrType);
    } else if (auto srcTensorType = ir::As<ir::TensorType>(op->args_[0]->GetType())) {
        // Re-view of an existing tensor: reuse its already-registered base pointer (a function
        // parameter's "<name>_ptr" or an earlier make_tensor view's pointer).
        auto srcVar = std::dynamic_pointer_cast<const ir::Var>(op->args_[0]);
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, srcVar != nullptr)
            << "ptr.make_tensor from a tensor requires the source to be a tensor variable";
        const std::string srcName = cg.GetVarName(srcVar);
        ptrCode = cg.HasPointer(srcName) ? cg.GetPointer(srcName) : (srcName + ".data()");
        sourceDtype = srcTensorType->dtype_;
    } else {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, false)
            << "ptr.make_tensor source must be a PtrType or TensorType";
    }
    // The view's element dtype may differ from the source's element dtype (e.g. a raw uint8
    // pointer reinterpreted as an fp16 view via ptr.make_tensor(..., dtype=FP16)). The
    // GlobalTensor<element_type> instance is constructed from this pointer, so reinterpret-cast
    // the base pointer to the view element type when the dtypes differ (a no-op when they match).
    auto tensorType = ir::As<ir::TensorType>(op->GetType());
    if (tensorType && !(sourceDtype == tensorType->dtype_)) {
        ptrCode = "(" + cg.GlobalMemoryQualifier() + tensorType->dtype_.ToCTypeString() + "*)(" + ptrCode + ")";
    }
    cg.RegisterPointer(name, ptrCode);
    for (const codegen::TensorDef* def : cg.GetTensorDefs(name)) {
        cg.GenerateGlobalTensorTypeDeclaration(*def);
    }
    return "";
}

// Helper for ptr.addptr / advancing a raw pointer by an element offset. Emits no
// statement; returns the pointer-arithmetic expression so the result var maps to
// it (used as a base address by a subsequent ptr.make_tensor).
static std::string MakePtrAddPtrCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 2)
        << "ptr.addptr requires 2 arguments: ptr, offset";
    std::string ptr = cce::GetOperandAsCode(codegen, op->args_[0]);
    std::string offset = cce::GetOperandAsCode(codegen, op->args_[1]);
    return "(" + ptr + " + " + offset + ")";
}

// Helper for ptr.make_ptr / reinterpreting a raw pointer (or extracting a pointer from a
// tensor) as a different element type. Emits no statement; returns the expression so the
// result var maps to it (used as a base address by a subsequent ptr.addptr / ptr.make_tensor).
static std::string MakePtrMakePtrCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1)
        << "ptr.make_ptr requires 1 argument: ptr";
    std::string ptr;
    if (auto ptrType = ir::As<ir::PtrType>(op->args_[0]->GetType())) {
        ptr = cce::GetOperandAsCode(codegen, op->args_[0]);
    } else if (ir::As<ir::TensorType>(op->args_[0]->GetType())) {
        auto srcVar = std::dynamic_pointer_cast<const ir::Var>(op->args_[0]);
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, srcVar != nullptr)
            << "ptr.make_ptr from a tensor requires the source to be a tensor variable";
        const std::string srcName = codegen.GetVarName(srcVar);
        ptr = codegen.HasPointer(srcName) ? codegen.GetPointer(srcName) : (srcName + ".data()");
    } else {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, false) << "ptr.make_ptr source must be a PtrType or TensorType";
    }
    auto resultPtrType = ir::As<ir::PtrType>(op->GetType());
    PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, resultPtrType != nullptr) << "ptr.make_ptr result must be a PtrType";
    return "((" + codegen.GlobalMemoryQualifier() + ir::ExtractPtrElemDataType(resultPtrType).ToCTypeString() + "*)(" +
           ptr + "))";
}

static std::string MakeBlockReinterpretCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& base)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(base);
    auto tileType = ir::As<ir::TileType>(op->GetType());
    const std::string target = codegen.GetCurrentResultTarget();
    PRO_CODEGEN_IRCHECK(ExternalError::INVALID_OPERATION, !target.empty())
        << "reinterpret must be assigned to an IR value";
    std::string sourceTile = cce::GetOperandAsCode(codegen, op->args_[0]);
    DeclareTile(codegen, tileType, target, TileConstructorArgs(codegen, tileType),
                InheritedMutexIds(codegen, op->args_[0]));
    codegen.Emit("TASSIGN(" + target + ".tile, (uint64_t)" + sourceTile + ".data());");
    return target;
}

// ============================================================================
// Matmul Operations
// ============================================================================

// ============================================================================
// Elementwise Operations
// ============================================================================

// ============================================================================
// Unary Operations
// ============================================================================

// ============================================================================
// Memory Operations
// ============================================================================

REGISTER_BACKEND_OP(BackendCCE, "block.make_mutex_tile")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeBlockCreateMutexTileCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "block.tile_mutex_id")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& base) {
        auto& codegen = dynamic_cast<codegen::CCECodegen&>(base);
        return codegen.GetExprAsCode(op->args_[0]) + ".mutex_ids[" + cce::GetOperandAsCode(codegen, op->args_[1]) + "]";
    });

REGISTER_BACKEND_OP(BackendCCE, "block.reinterpret")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeBlockReinterpretCodegenCCE);

REGISTER_BACKEND_OP(BackendCCE, "ptr.make_tensor")
    .set_pipe(ir::PipeType::MTE2)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeBlockMakeTensorCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "ptr.addptr")
    .set_pipe(ir::PipeType::MTE2)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakePtrAddPtrCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "ptr.make_ptr")
    .set_pipe(ir::PipeType::MTE2)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakePtrMakePtrCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "get_block_idx")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeBlockGetBlockIdxCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "dynamic_input_ptr")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeBlockDynamicInputPtrCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "dynamic_input_dim")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeBlockDynamicInputDimCodegenCCE(op, codegen);
    });

// Helper function for get_spr (reads AR special purpose register via get_ar())
static std::string MakeGetSprCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    (void)codegenBase;
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 0) << "get_spr requires no arguments";
    return "get_ar()";
}

REGISTER_BACKEND_OP(BackendCCE, "get_spr")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) { return MakeGetSprCodegenCCE(op, codegen); });

// Helper function for get_cycle (reads the system cycle counter via get_sys_cnt())
static std::string MakeGetCycleCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    (void)codegenBase;
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 0) << "get_cycle requires no arguments";
    return "(int64_t)(get_sys_cnt())";
}

REGISTER_BACKEND_OP(BackendCCE, "get_cycle")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeGetCycleCodegenCCE(op, codegen);
    });

// ============================================================================
// Saturation flag (CTRL register bit manipulation)
// ============================================================================

static int8_t GetSaturationModeBit(ir::SaturationFlagMode mode, const std::string& opName)
{
    switch (mode) {
        case ir::SaturationFlagMode::FLOAT:
            return 48;
        case ir::SaturationFlagMode::FLOAT8:
            return 50;
        case ir::SaturationFlagMode::INT:
            return 53;
        case ir::SaturationFlagMode::CAST:
            return 59;
        default:
            PRO_CODEGEN_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR, false) << opName << ": unsupported mode";
            return -1;
    }
}

// FLOAT/FLOAT8/CAST: polarity inverted (bit=0 means saturation ON, bit=1 means OFF)
// INT: polarity normal (bit=1 means saturation ON, bit=0 means OFF)
static bool IsInvertedPolarity(ir::SaturationFlagMode mode)
{
    return mode == ir::SaturationFlagMode::FLOAT || mode == ir::SaturationFlagMode::FLOAT8 ||
           mode == ir::SaturationFlagMode::CAST;
}

static void EmitSetCtrlSpr(codegen::CCECodegen& codegen, int8_t bit, int64_t value)
{
    const char* setFn = (value & 1) ? "sbitset1" : "sbitset0";
    codegen.Emit(std::string("set_ctrl(") + setFn + "(get_ctrl(), " + std::to_string(bit) + "));");
}

static void EmitSetCtrlSpr(codegen::CCECodegen& codegen, int8_t startBit, int8_t endBit, const std::string& value)
{
    if (endBit - startBit == 63) {
        codegen.Emit("set_ctrl(" + value + ");");
    } else {
        codegen.Emit("set_ctrl((get_ctrl() & ~(((uint64_t(1) << " + std::to_string(endBit - startBit + 1) +
                     ") - 1) << " + std::to_string(startBit) + ")) | ((" + value + " & ((uint64_t(1) << " +
                     std::to_string(endBit - startBit + 1) + ") - 1)) << " + std::to_string(startBit) + "));");
    }
}

static std::string MakeSetSaturationFlagCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->HasKwarg("mode"))
        << "set_saturation_flag requires 'mode' kwarg";
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->HasKwarg("enable"))
        << "set_saturation_flag requires 'enable' kwarg";
    auto mode = static_cast<ir::SaturationFlagMode>(op->GetKwarg<int>("mode"));
    int8_t bit = GetSaturationModeBit(mode, "set_saturation_flag");
    bool inverted = IsInvertedPolarity(mode);

    bool enable = op->GetKwarg<bool>("enable");

    // For inverted polarity: enable=true → set bit to 0 (sbitset0), enable=false → set bit to 1 (sbitset1)
    // For normal polarity (INT): enable=true → set bit to 1 (sbitset1), enable=false → set bit to 0 (sbitset0)
    EmitSetCtrlSpr(codegen, bit, inverted ? !enable : enable);
    return "";
}

REGISTER_BACKEND_OP(BackendCCE, "set_saturation_flag")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeSetSaturationFlagCodegenCCE(op, codegen);
    });

static std::string MakeGetSaturationFlagCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    (void)codegenBase;
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->HasKwarg("mode"))
        << "get_saturation_flag requires 'mode' kwarg";
    auto mode = static_cast<ir::SaturationFlagMode>(op->GetKwarg<int>("mode"));
    int8_t bit = GetSaturationModeBit(mode, "get_saturation_flag");
    bool inverted = IsInvertedPolarity(mode);

    // Read CTRL bit, invert for FLOAT/FLOAT8/CAST modes
    if (inverted) {
        return "((get_ctrl() >> " + std::to_string(bit) + ") & 1) == 0";
    } else {
        return "((get_ctrl() >> " + std::to_string(bit) + ") & 1) != 0";
    }
}

REGISTER_BACKEND_OP(BackendCCE, "get_saturation_flag")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeGetSaturationFlagCodegenCCE(op, codegen);
    });

// ============================================================================
// CTRL SPR direct access (SetCtrlSpr / GetCtrlSpr / ResetCtrlSpr)
// ============================================================================

// Frontend builders validate arity and constant indices with 0 <= start <= end < 64.
// Register configuration helpers construct fixed valid indices. Codegen checks device write support and value
// encodings. 3510 writable CTRL bits: 6-10 (range), 45-48, 50, 51, 53, 59, 60 (single bits).
static void CheckCtrlWritableRange(int64_t startBit, int64_t endBit, const std::string& opName)
{
    bool valid = (6 <= startBit && startBit <= 10 && 6 <= endBit && endBit <= 10) ||
                 (startBit == endBit &&
                  (startBit == 45 || startBit == 46 || startBit == 47 || startBit == 48 || startBit == 50 ||
                   startBit == 51 || startBit == 53 || startBit == 59 || startBit == 60));
    PRO_CODEGEN_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR, valid)
        << opName << ": bits [" << startBit << ", " << endBit
        << "] are not writable on current device. Writable: bits 6-10, 45, 46, 47, 48, 50, 51, 53, 59, 60";
}

static std::string MakeSetCtrlSprCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    auto startVal = ir::As<ir::ConstInt>(op->args_[0]);
    auto endVal = ir::As<ir::ConstInt>(op->args_[1]);
    int8_t startBit = static_cast<int8_t>(startVal->value_);
    int8_t endBit = static_cast<int8_t>(endVal->value_);
    CheckCtrlWritableRange(startBit, endBit, "set_ctrl_spr");
    auto valueConst = ir::As<ir::ConstInt>(op->args_[2]);
    if (valueConst != nullptr && startBit >= 6 && endBit <= 10) {
        // CTRL[8:6]=3'b111 (atomic operand dtype) and CTRL[10:9]=2'b11 (atomic op
        // type) are undefined encodings that fault the device — reject up front.
        int64_t v = valueConst->value_ & ((int64_t(1) << (endBit - startBit + 1)) - 1);
        if (startBit <= 6 && endBit >= 8 && ((v >> (6 - startBit)) & 0x7) == 0x7) {
            PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, false)
                << "set_ctrl_spr: value " << valueConst->value_
                << " sets CTRL[8:6]=3'b111, an undefined atomic operand dtype "
                << "(supported: 0-6 = none/float/half/int16/int32/int8/bfloat16)";
        }
        if (startBit <= 9 && endBit >= 10 && ((v >> (9 - startBit)) & 0x3) == 0x3) {
            PRO_CODEGEN_CHECK(ExternalError::NAME_ERROR, false)
                << "set_ctrl_spr: value " << valueConst->value_
                << " sets CTRL[10:9]=2'b11, an undefined atomic op type "
                << "(supported: 0-2 = ADD/MAX/MIN)";
        }
    }
    if (valueConst != nullptr && startBit == endBit) {
        EmitSetCtrlSpr(codegen, startBit, valueConst->value_);
    } else {
        EmitSetCtrlSpr(codegen, startBit, endBit, cce::GetOperandAsCode(codegen, op->args_[2]));
    }
    return "";
}

REGISTER_BACKEND_OP(BackendCCE, "set_ctrl_spr")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeSetCtrlSprCodegenCCE(op, codegen);
    });

static std::string MakeGetCtrlSprCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    (void)codegenBase;
    auto startVal = ir::As<ir::ConstInt>(op->args_[0]);
    auto endVal = ir::As<ir::ConstInt>(op->args_[1]);
    int8_t startBit = static_cast<int8_t>(startVal->value_);
    int8_t endBit = static_cast<int8_t>(endVal->value_);
    if (endBit - startBit == 63) {
        return "get_ctrl()";
    }
    return "(get_ctrl() >> " + std::to_string(startBit) + ") & ((uint64_t(1) << " +
           std::to_string(endBit - startBit + 1) + ") - 1)";
}

REGISTER_BACKEND_OP(BackendCCE, "get_ctrl_spr")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeGetCtrlSprCodegenCCE(op, codegen);
    });

static std::string MakeResetCtrlSprCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    auto startVal = ir::As<ir::ConstInt>(op->args_[0]);
    auto endVal = ir::As<ir::ConstInt>(op->args_[1]);
    int8_t startBit = static_cast<int8_t>(startVal->value_);
    int8_t endBit = static_cast<int8_t>(endVal->value_);
    CheckCtrlWritableRange(startBit, endBit, "reset_ctrl_spr");
    constexpr int64_t defaultCtrl = 0x1000000000000008LL;
    if (startBit == endBit) {
        EmitSetCtrlSpr(codegen, startBit, (defaultCtrl >> startBit) & 1);
    } else if (endBit - startBit == 63) {
        EmitSetCtrlSpr(codegen, startBit, endBit, std::to_string(defaultCtrl) + "LL");
    } else {
        uint64_t mask = ((uint64_t(1) << (endBit - startBit + 1)) - 1) << startBit;
        int64_t defaultBits = (defaultCtrl & static_cast<int64_t>(mask)) >> startBit;
        EmitSetCtrlSpr(codegen, startBit, endBit, std::to_string(defaultBits));
    }
    return "";
}

REGISTER_BACKEND_OP(BackendCCE, "reset_ctrl_spr")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeResetCtrlSprCodegenCCE(op, codegen);
    });

// ============================================================================
// Reduction Operations
// ============================================================================

// ============================================================================
// Broadcast Operations
// ============================================================================

// ============================================================================
// Transform Operations (view/reshape/transpose: same buffer, reinterpret)
// ============================================================================

[[maybe_unused]] static std::string MakeTileTransposeCodegenCCE(const ir::CallPtr& op,
                                                                codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    std::string targetVar = codegen.GetCurrentResultTarget();
    std::string inputVar = cce::GetOperandAsCode(codegen, op->args_[0]);
    auto axis1 = codegen.GetConstIntValue(op->args_[1]);
    auto axis2 = codegen.GetConstIntValue(op->args_[2]);
    int64_t ndim = static_cast<int64_t>(ir::As<ir::TileType>(op->args_[0]->GetType())->shape_.size());

    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, ndim == 2)
        << "Codegen only supports 2D tiles, but got " << ndim << "D tile";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, axis1 != axis2)
        << "tile.transpose: axis1 and axis2 must be different, but got axis1=axis2=" << axis1;
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               axis1 >= 0 && axis1 < ndim && axis2 >= 0 && axis2 < ndim)
        << "tile.transpose: axis1 and axis2 must be in range [0, " << ndim << "), but got axis1=" << axis1
        << ", axis2=" << axis2;

    codegen.Emit("TTRANS(" + targetVar + ", " + inputVar + ");");
    return "";
}

// ============================================================================
// Sync / Barrier Operations (inserted by insert_sync_pass)
// ============================================================================

static std::string PipeTypeToCCEString(ir::PipeType pipe)
{
    switch (pipe) {
        case ir::PipeType::MTE1:
            return "PIPE_MTE1";
        case ir::PipeType::MTE2:
            return "PIPE_MTE2";
        case ir::PipeType::MTE3:
            return "PIPE_MTE3";
        case ir::PipeType::M:
            return "PIPE_M";
        case ir::PipeType::V:
            return "PIPE_V";
        case ir::PipeType::S:
            return "PIPE_S";
        case ir::PipeType::FIX:
            return "PIPE_FIX";
        case ir::PipeType::ALL:
            return "PIPE_ALL";
        default:
            return "PIPE_V";
    }
}

static std::string EnumValueName(const char* fullName)
{
    const char* sep = std::strrchr(fullName, ':');
    return sep ? std::string(sep + 1) : std::string(fullName);
}

static std::string NormalizeDcciCacheLine(int cacheLine)
{
    auto cl = static_cast<ir::CacheLine>(cacheLine);
    return EnumValueName(ir::EnumToString(cl));
}

static std::string NormalizeDcciDst(int dst, bool isTile)
{
    auto d = static_cast<ir::DcciDst>(dst);
    if (d == ir::DcciDst::AUTO) {
        return isTile ? "CACHELINE_UB" : "CACHELINE_OUT";
    }
    return EnumValueName(ir::EnumToString(d));
}

static std::string MakeDcciCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1 || op->args_.size() == 2)
        << "system.dcci requires 1 or 2 arguments, got " << op->args_.size();

    int cacheLineInt = op->HasKwarg("cache_line") ? op->GetKwarg<int>("cache_line") : 1; // ENTIRE_DATA_CACHE
    int dstInt = op->HasKwarg("dst") ? op->GetKwarg<int>("dst") : 0;                     // AUTO

    const std::string cacheLine = NormalizeDcciCacheLine(cacheLineInt);

    auto tensorType = ir::As<ir::TensorType>(op->args_[0]->GetType());
    if (tensorType != nullptr) {
        auto tensorVarPtr = std::dynamic_pointer_cast<const ir::Var>(op->args_[0]);
        PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, tensorVarPtr != nullptr)
            << "system.dcci: tensor target must be a Var";
        std::string tensorVar = codegen.GetVarName(tensorVarPtr);
        std::string offset = "0";
        if (op->args_.size() == 2) {
            auto offsetsTuple = std::dynamic_pointer_cast<const ir::MakeTuple>(op->args_[1]);
            if (offsetsTuple != nullptr) {
                offset = codegen.ComputeTensorOffset(tensorType, offsetsTuple);
            } else {
                PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE,
                                  ir::As<ir::ScalarType>(op->args_[1]->GetType()) != nullptr)
                    << "system.dcci: tensor target offset must be a tuple or scalar expression";
                offset = cce::GetOperandAsCode(codegen, op->args_[1]);
            }
        }
        std::string tensorPtr = codegen.GetPointer(tensorVar);
        if (tensorPtr.empty()) {
            tensorPtr = tensorVar + ".data()";
        }
        const std::string dstAttr = NormalizeDcciDst(dstInt, false);
        codegen.Emit("dcci(reinterpret_cast<__gm__ void*>(" + tensorPtr + " + " + offset + "), " + cacheLine + ", " +
                     dstAttr + ");");
        return "";
    }

    auto tileType = ir::As<ir::TileType>(op->args_[0]->GetType());
    PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, tileType != nullptr)
        << "system.dcci: target must be TensorType or TileType";
    PRO_CODEGEN_CHECK(ExternalError::INVALID_VAL, tileType->memref_.has_value())
        << "system.dcci: tile target must have an allocated memory space";
    if (tileType->memref_.value()->GetMemorySpace() != ir::MemorySpace::Vec) {
        PRO_CODEGEN_THROW(::pypto::ir::ValueError, ExternalError::INVALID_OPERATION)
            << "system.dcci: tile target must be allocated in Vec memory";
    }

    std::string tile = cce::GetOperandAsCode(codegen, op->args_[0]);
    std::string offset = "0";
    if (op->args_.size() == 2) {
        offset = cce::GetOperandAsCode(codegen, op->args_[1]);
    }
    const std::string dstAttr = NormalizeDcciDst(dstInt, true);
    codegen.Emit("dcci(reinterpret_cast<__ubuf__ void*>(" + tile + ".data() + " + offset + "), " + cacheLine + ", " +
                 dstAttr + ");");
    return "";
}

REGISTER_BACKEND_OP(BackendCCE, "system.bar_m")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
        (void)op;
        dynamic_cast<codegen::CCECodegen&>(codegenBase).Emit("pipe_barrier(PIPE_M);");
        return "";
    });

REGISTER_BACKEND_OP(BackendCCE, "system.bar_mte1")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
        (void)op;
        dynamic_cast<codegen::CCECodegen&>(codegenBase).Emit("pipe_barrier(PIPE_MTE1);");
        return "";
    });

REGISTER_BACKEND_OP(BackendCCE, "system.bar_mte2")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
        (void)op;
        dynamic_cast<codegen::CCECodegen&>(codegenBase).Emit("pipe_barrier(PIPE_MTE2);");
        return "";
    });

REGISTER_BACKEND_OP(BackendCCE, "system.bar_mte3")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
        (void)op;
        dynamic_cast<codegen::CCECodegen&>(codegenBase).Emit("pipe_barrier(PIPE_MTE3);");
        return "";
    });

REGISTER_BACKEND_OP(BackendCCE, "system.bar_fix")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
        (void)op;
        dynamic_cast<codegen::CCECodegen&>(codegenBase).Emit("pipe_barrier(PIPE_FIX);");
        return "";
    });

REGISTER_BACKEND_OP(BackendCCE, "system.mark_stamp")
    // Classify the control operation separately from its checkpoint target pipe.
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen_base) {
        auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegen_base);
        PRO_CODEGEN_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR, codegen.GetArch() == npu::tile_fwk::NPUArch::DAV_3510)
            << "PMU stamps require arch 3510; remove manual stamps on other architectures";
        PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, !codegen.IsInSimdContext() && !codegen.IsInSimtContext())
            << "PMU stamps are not supported inside vector functions or SIMT kernels";
        const auto pipe = static_cast<ir::PipeType>(op->GetKwarg<int>("pipe"));
        const int id = op->GetKwarg<int>("stamp_id");
        const bool common = pipe == ir::PipeType::S || pipe == ir::PipeType::MTE2 || pipe == ir::PipeType::MTE3;
        const bool vector = codegen.GetTarget() == ir::SectionKind::Vector;
        PRO_CODEGEN_CHECK(
            ExternalError::INVALID_ARGUMENT,
            common || (vector ? pipe == ir::PipeType::V :
                                (pipe == ir::PipeType::M || pipe == ir::PipeType::MTE1 || pipe == ir::PipeType::FIX)))
            << "PMU stamp pipe is not supported by this target";
        PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, id >= 0 && id < 4096) << "PMU stamp id must be in [0, 4095]";
        // Preserve the compiler's required MTE ordering inside mark_stamp, without an extra barrier.
        // V checkpoints do not drain local pipes or borrow synchronization events.
        codegen.Emit("bisheng::cce::mark_stamp<" + codegen.GetTypeConverter().ConvertPipeType(pipe) + ", " +
                     std::to_string(id) + ">();");
        return "";
    });

REGISTER_BACKEND_OP(BackendCCE, "system.bar_all")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
        (void)op;
        dynamic_cast<codegen::CCECodegen&>(codegenBase).Emit("pipe_barrier(PIPE_ALL);");
        return "";
    });

REGISTER_BACKEND_OP(BackendCCE, "system.set_mask_count")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
        (void)op;
        dynamic_cast<codegen::CCECodegen&>(codegenBase).Emit("set_mask_count();");
        return "";
    });

REGISTER_BACKEND_OP(BackendCCE, "system.set_mask_norm")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
        (void)op;
        dynamic_cast<codegen::CCECodegen&>(codegenBase).Emit("set_mask_norm();");
        return "";
    });

REGISTER_BACKEND_OP(BackendCCE, "system.set_vec_mask")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
        auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
        PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 2)
            << "system.set_vec_mask requires 2 arguments, but got " << op->args_.size();
        std::string maskHigh = cce::GetOperandAsCode(codegen, op->args_[0]);
        std::string maskLow = cce::GetOperandAsCode(codegen, op->args_[1]);
        codegen.Emit("set_vector_mask(" + maskHigh + ", " + maskLow + ");");
        return "";
    });

REGISTER_BACKEND_OP(BackendCCE, "system.reset_mask")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
        (void)op;
        dynamic_cast<codegen::CCECodegen&>(codegenBase)
            .Emit("set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));");
        return "";
    });

REGISTER_BACKEND_OP(BackendCCE, "system.dcci")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
        return MakeDcciCodegenCCE(op, codegenBase);
    });

REGISTER_BACKEND_OP(BackendCCE, "system.icache_preload")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
        auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
        PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1)
            << "system.icache_preload requires one argument";
        PRO_CODEGEN_CHECK(ExternalError::NOT_IMPLEMENTED_ERROR, codegen.GetArch() == npu::tile_fwk::NPUArch::DAV_3510)
            << "system.icache_preload is only supported on DAV_3510 (Ascend 950)";
        codegen.Emit("AscendC::ICachePreLoad(" + cce::GetOperandAsCode(codegen, op->args_[0]) + ");");
        return "";
    });

// ============================================================================
// Cross-core Sync Operations
// ============================================================================

// Cross-core SET: ffts_cross_core_sync(PIPE_xxx, getFFTSMsg(mode, event_id))
//   - INTER_BLOCK(0): inter-core sync
//   - INTER_SUBBLOCK(1): intra-core AIV-to-AIV sync
//   - INTRA_BLOCK(2): intra-core AIC↔AIV both subcores (3510 uses set_intra_block)
//   - UNICAST_BLOCK(3): intra-core AIC↔AIV one subcore (3510 uses set_intra_block)
// Cross-core WAIT: wait_flag_dev / wait_intra_block
// SET signals completion from a pipe; WAIT blocks until the other core signals.

static std::string MakeCrossCoreSetCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase, bool isDynamic)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    auto pipe = op->GetKwarg<int>("pipe");
    std::string pipeStr = PipeTypeToCCEString(static_cast<ir::PipeType>(pipe));
    auto syncMode = static_cast<ir::CrossCoreSyncMode>(op->GetKwarg<int>("sync_mode"));
    bool isIntraUnicast = syncMode == ir::CrossCoreSyncMode::INTRA_BLOCK ||
                          syncMode == ir::CrossCoreSyncMode::UNICAST_BLOCK;
    if (isIntraUnicast) {
        // CUBE→VEC: INTRA_BLOCK signals both vectors only on a 1:2 target; UNICAST_BLOCK signals one.
        //     VEC→CUBE: single set
        if (codegen.GetTarget() == ir::SectionKind::Cube && syncMode == ir::CrossCoreSyncMode::INTRA_BLOCK) {
            if (isDynamic) {
                std::string eventId = cce::GetOperandAsCode(codegen, op->args_[0]);
                codegen.Emit("set_intra_block(" + pipeStr + ", " + eventId + ");");
                if (codegen.GetVectorCoresPerCube() == 2) {
                    codegen.Emit("set_intra_block(" + pipeStr + ", " + eventId + " + 16);");
                }
            } else {
                int eventId = op->GetKwarg<int>("event_id");
                codegen.Emit("set_intra_block(" + pipeStr + ", " + std::to_string(eventId) + ");");
                if (codegen.GetVectorCoresPerCube() == 2) {
                    codegen.Emit("set_intra_block(" + pipeStr + ", " + std::to_string(eventId + 16) + ");");
                }
            }
        } else {
            if (isDynamic) {
                std::string eventId = cce::GetOperandAsCode(codegen, op->args_[0]);
                codegen.Emit("set_intra_block(" + pipeStr + ", " + eventId + ");");
            } else {
                int eventId = op->GetKwarg<int>("event_id");
                codegen.Emit("set_intra_block(" + pipeStr + ", " + std::to_string(eventId) + ");");
            }
        }
    } else {
        // 3510/9201 INTER_BLOCK / INTER_SUBBLOCK: ffts_cross_core_sync
        std::string modeStr = std::to_string(static_cast<int>(syncMode));
        if (isDynamic) {
            std::string eventId = cce::GetOperandAsCode(codegen, op->args_[0]);
            codegen.Emit("ffts_cross_core_sync(" + pipeStr + ", getFFTSMsg(" + modeStr + ", " + eventId + "));");
        } else {
            int eventId = op->GetKwarg<int>("event_id");
            codegen.Emit("ffts_cross_core_sync(" + pipeStr + ", getFFTSMsg(" + modeStr + ", " +
                         std::to_string(eventId) + "));");
        }
    }
    return "";
}

static void EmitWaitIntraBlockCCE(codegen::CCECodegen& codegen, const ir::CallPtr& op, const std::string& pipeStr,
                                  bool isDynamic, int eventIdOffset = 0)
{
    if (isDynamic) {
        std::string eventId = cce::GetOperandAsCode(codegen, op->args_[0]);
        if (eventIdOffset != 0) {
            eventId += " + " + std::to_string(eventIdOffset);
        }
        codegen.Emit("wait_intra_block(" + pipeStr + ", " + eventId + ");");
        return;
    }

    int eventId = op->GetKwarg<int>("event_id") + eventIdOffset;
    codegen.Emit("wait_intra_block(" + pipeStr + ", " + std::to_string(eventId) + ");");
}

static std::string MakeCrossCoreWaitCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase, bool isDynamic)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    auto pipe = op->GetKwarg<int>("pipe");
    std::string pipeStr = PipeTypeToCCEString(static_cast<ir::PipeType>(pipe));
    auto syncMode = static_cast<ir::CrossCoreSyncMode>(op->GetKwarg<int>("sync_mode"));
    bool isIntraUnicast = (syncMode == ir::CrossCoreSyncMode::INTRA_BLOCK ||
                           syncMode == ir::CrossCoreSyncMode::UNICAST_BLOCK);
    bool waitTwoVecSubcores = (syncMode == ir::CrossCoreSyncMode::INTRA_BLOCK);
    if (isIntraUnicast) {
        // CUBE waiting for VEC: INTRA_BLOCK waits for both vectors only on a 1:2 target.
        //     VEC waiting for CUBE: single wait
        if (codegen.GetTarget() == ir::SectionKind::Cube && waitTwoVecSubcores) {
            EmitWaitIntraBlockCCE(codegen, op, pipeStr, isDynamic);
            if (codegen.GetVectorCoresPerCube() == 2) {
                EmitWaitIntraBlockCCE(codegen, op, pipeStr, isDynamic, 16);
            }
        } else {
            EmitWaitIntraBlockCCE(codegen, op, pipeStr, isDynamic);
        }
    } else {
        // 3510 + INTER_BLOCK(0) / INTER_SUBBLOCK(1): wait_flag_dev
        std::string eventId = isDynamic ? cce::GetOperandAsCode(codegen, op->args_[0]) :
                                          std::to_string(op->GetKwarg<int>("event_id"));
        codegen.Emit("wait_flag_dev(" + pipeStr + ", " + eventId + ");");
    }
    return "";
}

REGISTER_BACKEND_OP(BackendCCE, "system.set_cross_core")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeCrossCoreSetCodegenCCE(op, codegen, false);
    });

REGISTER_BACKEND_OP(BackendCCE, "system.wait_cross_core")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeCrossCoreWaitCodegenCCE(op, codegen, false);
    });

REGISTER_BACKEND_OP(BackendCCE, "system.set_cross_core_dyn")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeCrossCoreSetCodegenCCE(op, codegen, true);
    });

REGISTER_BACKEND_OP(BackendCCE, "system.wait_cross_core_dyn")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeCrossCoreWaitCodegenCCE(op, codegen, true);
    });

// ============================================================================
// Flag synchronization operations
// ============================================================================

static std::string MakeSyncCodegenCCE(const std::string& intrinsic, const ir::CallPtr& op,
                                      codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    auto setPipe = static_cast<ir::PipeType>(op->GetKwarg<int>("set_pipe"));
    auto waitPipe = static_cast<ir::PipeType>(op->GetKwarg<int>("wait_pipe"));
    std::string setPipeStr = PipeTypeToCCEString(setPipe);
    std::string waitPipeStr = PipeTypeToCCEString(waitPipe);
    std::string eventId = cce::GetOperandAsCode(codegen, op->args_[0]);
    codegen.Emit(intrinsic + "(" + setPipeStr + ", " + waitPipeStr + ", (event_t)" + eventId + ");");
    return "";
}

REGISTER_BACKEND_OP(BackendCCE, "system.sync_src_dyn")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeSyncCodegenCCE("set_flag", op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "system.sync_dst_dyn")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeSyncCodegenCCE("wait_flag", op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "debug.dump_tensor")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDebugDumpTensorCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "debug.dump_tile")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDebugDumpTileCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "debug.printf")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDebugPrintfCodegenCCE(op, codegen);
    });

// ============================================================================
// Debug operations: assert and trap
// ============================================================================

static std::string MakeDebugAssertCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);

    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() >= 3)
        << "debug.assert requires (condition, condition_text address, format address, scalars...)";

    std::string condition = cce::GetOperandAsCode(codegen, op->args_[0]);
    std::string conditionText = StrConstValue(op->args_[1]);
    std::string format = StrConstValue(op->args_[2]);

    codegen.Emit("if (!(" + condition + ")) {");

    if (op->GetKwarg<bool>("show_location", false)) {
        std::string location = debug_printf::FormatDebugLocation(op->span_);
        if (!location.empty()) {
            codegen.Emit("  pypto::aicore::printf(\"" +
                         debug_printf::EscapeStringLiteral(location + " Assertion failed: " + conditionText + "\n") +
                         "\");");
        } else {
            codegen.Emit("  pypto::aicore::printf(\"" +
                         debug_printf::EscapeStringLiteral("Assertion failed: " + conditionText + "\n") + "\");");
        }
    } else {
        codegen.Emit("  pypto::aicore::printf(\"" +
                     debug_printf::EscapeStringLiteral("Assertion failed: " + conditionText + "\n") + "\");");
    }

    if (!format.empty()) {
        std::vector<std::string> args;
        std::vector<DataType> argDtypes;
        for (size_t i = 3; i < op->args_.size(); ++i) {
            args.emplace_back(cce::GetOperandAsCode(codegen, op->args_[i]));
            auto scalarType = ir::As<ir::ScalarType>(op->args_[i]->GetType());
            PRO_CODEGEN_CHECK(ExternalError::INVALID_TYPE, scalarType) << "debug.assert argument must be ScalarType";
            argDtypes.emplace_back(scalarType->dtype_);
        }
        codegen.Emit("  " + BuildPtoPrintfCall(format, args, argDtypes));
    }

    codegen.Emit("}");
    return "";
}

static std::string MakeDebugTrapCodegenCCE(const ir::CallPtr& /*op*/, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    codegen.Emit("trap();");
    return "";
}

REGISTER_BACKEND_OP(BackendCCE, "debug.assert")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDebugAssertCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "debug.trap")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDebugTrapCodegenCCE(op, codegen);
    });

// The scalar and SIMT writers use the same committed-prefix protocol per core.
REGISTER_BACKEND_OP(BackendCCE, "block.sanitizer_log_region")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
        auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
        const auto log = cce::GetOperandAsCode(codegen, op->args_[0]);
        const auto capacity = cce::GetOperandAsCode(codegen, op->args_[1]);
        // AIV regions follow the AIC range. Scalar and SIMT share the AIV region.
        std::string region = "__pypto_block_idx_value()";
        if (codegen.GetTarget() == ir::SectionKind::Vector) {
            region = "__pypto_block_num_value() + " + region;
        }
        return "(" + log + " != 0 ? " + log + " + static_cast<uint64_t>(" + region + ") * (static_cast<uint64_t>(" +
               capacity + ") + " + std::to_string(ir::kSanitizerRegionHeaderWords) + "u) * sizeof(uint32_t) : " + log +
               ")";
    });

static std::string MakeSanitizerLogCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    // args = [det_id, field..., log_ptr, capacity, span_id] -> at least the
    // det_id, the two hidden buffer parameters and the span id.
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, op->args_.size() >= 4)
        << "block.sanitizer_log requires (det_id, field..., log_ptr, capacity, span_id)";

    using Header = ir::SanitizerRegionHeaderField;
    const size_t n = op->args_.size();
    const auto log = cce::GetOperandAsCode(codegen, op->args_[n - 3]);
    const auto capacity = cce::GetOperandAsCode(codegen, op->args_[n - 2]);
    const auto bodyWords = static_cast<uint32_t>(n) - 2U;
    const auto markerWords = std::to_string(ir::kSanitizerCommitMarkerWords) + "u";
    const auto recordWords = std::to_string(bodyWords + ir::kSanitizerCommitMarkerWords) + "u";
    const std::string fence = codegen.IsInSimtContext() ? "__threadfence();" : "dsb(DSB_DDR);";
    const auto headerPointer = [](Header field) {
        return "__log_base + " + std::to_string(static_cast<uint32_t>(field));
    };

    codegen.Emit("if (" + log + " != 0) {");
    codegen.Emit("  __gm__ uint32_t* __log_base = reinterpret_cast<__gm__ uint32_t*>(" + log + ");");
    codegen.Emit("  __gm__ uint32_t* __log_payload = __log_base + " + std::to_string(ir::kSanitizerRegionHeaderWords) +
                 "u;");
    codegen.Emit("  const uint32_t __log_cap = static_cast<uint32_t>(" + capacity + ");");
    codegen.Emit("  atomicAdd(" + headerPointer(Header::AttemptedRecords) + ", 1u);");
    const auto reserved = headerPointer(Header::ReservedWords);
    codegen.Emit("  uint32_t __log_off = atomicCAS(" + reserved + ", 0u, 0u);");
    const auto fits = "__log_off <= __log_cap && " + recordWords + " <= __log_cap - __log_off";
    codegen.Emit("  while (" + fits + ") {");
    codegen.Emit("    const uint32_t __log_seen = atomicCAS(" + reserved + ", __log_off, __log_off + " + recordWords +
                 ");");
    codegen.Emit("    if (__log_seen == __log_off) break;");
    codegen.Emit("    __log_off = __log_seen;");
    codegen.Emit("  }");
    codegen.Emit("  if (" + fits + ") {");
    codegen.Emit("    __gm__ uint32_t* __log_marker = __log_payload + __log_off;");
    codegen.Emit("    __gm__ uint32_t* __log_rec = __log_marker + " + markerWords + ";");
    codegen.Emit("    uint32_t __log_sum = 0u;");
    codegen.Emit("    uint32_t __log_word;");
    const auto emitWord = [&](size_t index, const ir::ExprPtr& arg) {
        codegen.Emit("    __log_word = static_cast<uint32_t>(" + cce::GetOperandAsCode(codegen, arg) + ");");
        codegen.Emit("    atomicExch(__log_rec + " + std::to_string(index) + ", __log_word);");
        codegen.Emit("    __log_sum += __log_word;");
    };
    for (size_t i = 0; i + 3 < n; ++i) {
        emitWord(i, op->args_[i]);
    }
    emitWord(bodyWords - 1U, op->args_[n - 1]);
    codegen.Emit("    atomicExch(__log_marker + 1, " + std::to_string(bodyWords) + "u);");
    codegen.Emit("    atomicExch(__log_marker + 2, __log_sum);");
    // Cache-bypassing atomics and a fence make the body visible before the ready word.
    codegen.Emit("    " + fence);
    codegen.Emit("    atomicExch(__log_marker, __log_off + 1u);");
    codegen.Emit("    " + fence);

    // Each writer helps advance the frontier and stops at the first unpublished reservation.
    const auto committed = headerPointer(Header::CommittedWords);
    codegen.Emit("    uint32_t __log_front = atomicCAS(" + committed + ", 0u, 0u);");
    codegen.Emit("    while (__log_front <= __log_cap && " + markerWords + " <= __log_cap - __log_front) {");
    codegen.Emit("      __gm__ uint32_t* __log_next = __log_payload + __log_front;");
    codegen.Emit("      if (atomicCAS(__log_next, 0u, 0u) != __log_front + 1u) break;");
    codegen.Emit("      const uint32_t __log_len = atomicCAS(__log_next + 1, 0u, 0u);");
    codegen.Emit("      if (__log_len < 2u || __log_len > __log_cap - __log_front - " + markerWords + ") break;");
    codegen.Emit("      const uint32_t __log_end = __log_front + " + markerWords + " + __log_len;");
    codegen.Emit("      const uint32_t __log_prev = atomicCAS(" + committed + ", __log_front, __log_end);");
    codegen.Emit("      if (__log_prev == __log_front) {");
    codegen.Emit("        atomicAdd(" + headerPointer(Header::CommittedRecords) + ", 1u);");
    codegen.Emit("        __log_front = __log_end;");
    codegen.Emit("      } else {");
    codegen.Emit("        __log_front = __log_prev;");
    codegen.Emit("      }");
    codegen.Emit("    }");
    codegen.Emit("  } else {");
    codegen.Emit("    atomicAdd(" + headerPointer(Header::DroppedRecords) + ", 1u);");
    codegen.Emit("    atomicExch(" + headerPointer(Header::State) + ", " +
                 std::to_string(ir::kSanitizerRegionOverflow) + "u);");
    codegen.Emit("  }");
    codegen.Emit("  " + fence);
    codegen.Emit("}");
    return "";
}

REGISTER_BACKEND_OP(BackendCCE, "block.sanitizer_log").set_pipe(ir::PipeType::S).f_codegen(MakeSanitizerLogCodegenCCE);

// Shared block.tile_addr helper. Keep the original Tile expression in the IR so
// CCE codegen can use the same MakeTuple/TileGroup materialization as the
// instrumented operation, then read the selected runtime Tile's data address.
static std::string MakeTileAddrCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1)
        << "block.tile_addr requires one Tile argument";
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, ir::As<ir::TileType>(op->args_[0]->GetType()) != nullptr)
        << "block.tile_addr requires a Tile argument";
    const std::string tile = cce::GetOperandAsCode(codegen, op->args_[0]);
    return "(int64_t)((uint64_t)" + tile + ".data())";
}

REGISTER_BACKEND_OP(BackendCCE, "block.tile_addr").set_pipe(ir::PipeType::S).f_codegen(MakeTileAddrCodegenCCE);

// ============================================================================
// Language operations: get_block_num, get_subblock_idx
// ============================================================================

REGISTER_BACKEND_OP(BackendCCE, "get_block_num")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& /*codegen_base*/) {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 0)
            << "get_block_num requires no arguments";
        // pypto_block_meta.h accessor: the raw count is the container's grid under
        // SuperKernel; the accessor resolves SK vs raw builtin at compile time
        // (__PYPTO_SK_BLOCK__), so the generated source is identical for both builds.
        return std::string("(int64_t)(__pypto_block_num_value())");
    });

REGISTER_BACKEND_OP(BackendCCE, "get_subblock_idx")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& /*codegen_base*/) {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 0)
            << "get_subblock_idx requires no arguments";
        // pypto_block_meta.h resolves the SK block-local seed vs the raw builtin.
        return std::string("(int64_t)(__pypto_subblock_idx_value())");
    });

REGISTER_BACKEND_OP(BackendCCE, "get_subblock_num")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& /*codegenBase*/) {
        PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 0)
            << "get_subblock_num requires no arguments";
        // pypto_block_meta.h picks the per-core block-local seed (SK) or the raw
        // builtin (non-SK), both already shaped by the sub-kernel's compile-time type.
        return std::string("(int64_t)(__pypto_subblock_num_value())");
    });

// ============================================================================
// GetVal/SetVal Operations (unified: tile and tensor)
// ============================================================================

static std::string MakeGetValCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 2)
        << "getval requires 2 arguments, but got " << op->args_.size();

    auto resultType = ir::As<ir::ScalarType>(op->GetType());
    INTERNAL_CHECK(resultType) << "getval result must be ScalarType";
    auto castResultIfDtypeChanged = [&codegen](std::string result, const ir::DataType& resultDtype,
                                               const ir::DataType& inputDtype) {
        return codegen.ScalarCast(result, inputDtype, resultDtype);
    };

    auto firstType = op->args_[0]->GetType();
    if (auto tileType = ir::As<ir::TileType>(firstType)) {
        std::string offset = cce::GetScalarAccessOffset(codegen, op->args_[0], op->args_[1]);
        if (codegen.IsInSimtContext()) {
            std::string tile = codegen.GetExprAsCode(op->args_[0]);
            return castResultIfDtypeChanged(tile + "[" + offset + "]", resultType->dtype_, tileType->dtype_);
        }
        std::string tile = cce::GetOperandAsCode(codegen, op->args_[0]);
        return castResultIfDtypeChanged(tile + ".GetValue(" + offset + ")", resultType->dtype_, tileType->dtype_);
    }

    auto tensorVar = ir::As<ir::Var>(op->args_[0]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, tensorVar)
        << "getval requires tensor to be a Var";
    auto tensorType = ir::As<ir::TensorType>(tensorVar->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, tensorType)
        << "getval requires TensorType";
    std::string tensorName = codegen.GetVarName(tensorVar);
    std::string offset = cce::GetScalarAccessOffset(codegen, op->args_[0], op->args_[1]);
    std::string dtypeStr = codegen.GetTypeString(tensorType->dtype_);

    std::string tensorPtr = codegen.GetPointer(tensorName);

    if (codegen.GetCurrentKernelType() == ir::FunctionType::SIMT_KERNEL) {
        return castResultIfDtypeChanged("(" + tensorPtr + ")[" + offset + "]", resultType->dtype_, tensorType->dtype_);
    }
    return castResultIfDtypeChanged(
        "*((" + codegen.GlobalMemoryQualifier() + dtypeStr + "*)" + tensorPtr + " + " + offset + ")",
        resultType->dtype_, tensorType->dtype_);
}

static std::string MakeWindowGetCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 2)
        << "dist.window_get requires 2 arguments, but got " << op->args_.size();

    // The window param has no local C++ variable (only its registered pointer), so the
    // pointer name must be resolved through the registry — never GetExprAsCode on the var.
    auto windowVar = ir::As<ir::Var>(op->args_[0]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, windowVar)
        << "dist.window_get requires window to be a Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::WindowType>(windowVar->GetType()))
        << "dist.window_get requires window to have WindowType";
    auto field = ir::As<ir::ConstInt>(op->args_[1]);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, field != nullptr)
        << "dist.window_get field index must be a compile-time constant";

    const auto* member = dist::WindowScalarFieldName(field->value_);
    PRO_CODEGEN_CHECK(ExternalError::OUT_OF_RANGE, member != nullptr)
        << "dist.window_get field index " << field->value_
        << " is not a scalar field (remote_ptrs array reads are not supported yet)";
    const std::string windowPtr = codegen.GetPointer(codegen.GetVarName(windowVar));
    return "((__gm__ pypto::dist::Window*)" + windowPtr + ")->" + member;
}

static std::string MakeSetValCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 3)
        << "setval requires 3 arguments, but got " << op->args_.size();

    auto firstType = op->args_[0]->GetType();
    auto scalarValue = [&](const ir::DataType& destination) {
        auto type = ir::As<ir::ScalarType>(op->args_[2]->GetType());
        INTERNAL_CHECK(type) << "setval value must be ScalarType";
        std::string value = codegen.GetExprAsCode(op->args_[2]);
        return codegen.ScalarCast(value, type->dtype_, destination);
    };
    if (auto tileType = ir::As<ir::TileType>(firstType)) {
        std::string offset = cce::GetScalarAccessOffset(codegen, op->args_[0], op->args_[1]);
        std::string value = scalarValue(tileType->dtype_);
        if (codegen.IsInSimtContext()) {
            std::string tile = codegen.GetExprAsCode(op->args_[0]);
            codegen.Emit(tile + "[" + offset + "] = " + value + ";");
            return "";
        }
        std::string tile = cce::GetOperandAsCode(codegen, op->args_[0]);
        codegen.Emit(tile + ".SetValue(" + offset + ", " + value + ");");
        return "";
    }

    auto tensorVar = ir::As<ir::Var>(op->args_[0]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, tensorVar)
        << "setval requires tensor to be a Var";
    auto tensorType = ir::As<ir::TensorType>(tensorVar->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, tensorType)
        << "setval requires TensorType";
    std::string tensorName = codegen.GetVarName(tensorVar);
    std::string offset = cce::GetScalarAccessOffset(codegen, op->args_[0], op->args_[1]);
    std::string value = scalarValue(tensorType->dtype_);
    std::string dtypeStr = codegen.GetTypeString(tensorType->dtype_);

    std::string tensorPtr = codegen.GetPointer(tensorName);

    if (codegen.GetCurrentKernelType() == ir::FunctionType::SIMT_KERNEL) {
        codegen.Emit("(" + tensorPtr + ")[" + offset + "] = " + value + ";");
        return "";
    }
    codegen.Emit("*((" + codegen.GlobalMemoryQualifier() + dtypeStr + "*)" + tensorPtr + " + " + offset +
                 ") = " + value + ";");
    return "";
}

static std::string MakeArrayCreateCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    auto arrayType = ir::As<ir::ArrayType>(op->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, arrayType)
        << "array.create requires an ArrayType result";
    auto elementType = ir::As<ir::ScalarType>(arrayType->type_);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, elementType)
        << "array.create requires an array of scalars";
    std::string target = codegen.GetCurrentResultTarget();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, !target.empty())
        << "array.create must be the RHS of an AssignStmt bound to a Var; got no target";
    codegen.Emit(elementType->dtype_.ToCTypeString() + " " + target + "[" + std::to_string(arrayType->length_) + "];");
    return "";
}

static std::string MakeArrayLoadCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 2)
        << "array.load requires (array, index), but got " << op->args_.size() << " arguments";
    std::string base = codegen.GetExprAsCode(op->args_[0]);
    std::string index = codegen.GetExprAsCode(op->args_[1]);
    return base + "[" + index + "]";
}

static std::string MakeArrayStoreCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 3)
        << "array.store requires (array, index, value), but got " << op->args_.size() << " arguments";
    auto arrayType = ir::As<ir::ArrayType>(op->args_[0]->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, arrayType)
        << "array.store requires an ArrayType base";
    auto valueType = ir::As<ir::ScalarType>(op->args_[2]->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, valueType)
        << "array.store value must be a ScalarType";
    auto elementType = ir::As<ir::ScalarType>(arrayType->type_);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, elementType)
        << "array.store requires an array of scalars";
    std::string base = codegen.GetExprAsCode(op->args_[0]);
    std::string index = codegen.GetExprAsCode(op->args_[1]);
    std::string value = codegen.ScalarCast(codegen.GetExprAsCode(op->args_[2]), valueType->dtype_, elementType->dtype_);
    codegen.Emit(base + "[" + index + "] = " + value + ";");
    return "";
}

static std::string MakeTileValidShapeCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT,
                      op->args_.size() == 1 && ir::As<ir::TileType>(op->args_[0]->GetType()))
        << "block.tile_valid_shape requires one Tile argument";
    int axis = op->GetKwarg<int>("axis");
    PRO_CODEGEN_CHECK(ExternalError::INVALID_SHAPE, axis >= 0 && axis <= 1)
        << "block.tile_valid_shape axis must be in [0, 1]";

    if (auto dim = codegen.GetStaticTileValidDim(ir::As<ir::TileType>(op->args_[0]->GetType()), axis)) {
        return "(int64_t)(" + std::to_string(*dim) + ")";
    }
    if (codegen.IsInSimtContext() || codegen.IsInSimdContext()) {
        return "(int64_t)(" + codegen.GetVFTileValidShape(op->args_[0], axis) + ")";
    }
    return "(int64_t)(" + cce::GetOperandAsCode(codegen, op->args_[0]) +
           (axis == 0 ? ".GetValidRow())" : ".GetValidCol())");
}

// getval/setval use the "block." IR namespace like every other explicit-output
// block op (block.add, block.matmul, ...). This keeps codegen dispatch (keyed on
// op->name_) and the parser's auto_mutex pipe lookup (get_op_pipe -> "block.<name>")
// consistent, so getval/setval resolve to PIPE_S and participate in auto_mutex.
REGISTER_BACKEND_OP(BackendCCE, "block.getval")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) { return MakeGetValCodegenCCE(op, codegen); });

REGISTER_BACKEND_OP(BackendCCE, "block.setval")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) { return MakeSetValCodegenCCE(op, codegen); });

// Kernel-local scalar arrays: a declaration, a scalar read, and a scalar write.
REGISTER_BACKEND_OP(BackendCCE, "array.create")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeArrayCreateCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "array.load")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeArrayLoadCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "array.store")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeArrayStoreCodegenCCE(op, codegen);
    });

// Window metadata reads are scalar GM loads: PIPE_S, like getval.
REGISTER_BACKEND_OP(BackendCCE, "dist.window_get")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeWindowGetCodegenCCE(op, codegen);
    });

static std::string DistTimeoutLiteral(int64_t timeoutCycles)
{
    // -1 = wait forever (frontend None) -> INT64_MAX; 0 = no wait -> the engine template
    // expires as soon as elapsed cycles reach the literal, so 0 traps on the first
    // unsatisfied check.
    return timeoutCycles == -1 ? "INT64_MAX" : std::to_string(timeoutCycles) + "LL";
}

static std::string MakeDistBarrierCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1)
        << "dist.barrier requires 1 argument, but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "dist.barrier requires the Vector target (the barrier helper runs on the AIVs)";

    auto windowVar = ir::As<ir::Var>(op->args_[0]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, windowVar)
        << "dist.barrier requires window to be a Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::WindowType>(windowVar->GetType()))
        << "dist.barrier requires window to have WindowType";

    const int64_t timeoutCycles = op->HasKwarg("timeout_cycles") ? op->GetKwarg<int>("timeout_cycles") : -1;
    const bool flushStore = !op->HasKwarg("flush_store") || op->GetKwarg<bool>("flush_store");

    const std::string windowPtr = codegen.GetPointer(codegen.GetVarName(windowVar));
    codegen.Emit("pypto::dist::BarrierSync<" + DistTimeoutLiteral(timeoutCycles) + ", " +
                 (flushStore ? "true" : "false") + ">(reinterpret_cast<__gm__ pypto::dist::Window*>(" + windowPtr +
                 "));");
    return "";
}

REGISTER_BACKEND_OP(BackendCCE, "dist.barrier")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistBarrierCodegenCCE(op, codegen);
    });

static std::string DistUbAddrLiteral(int64_t ubAddr)
{
    return "static_cast<uint64_t>(" + std::to_string(ubAddr) + "ULL)";
}

static std::string MakeDistCreateChannelCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 2)
        << "dist.channel requires 2 arguments, but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "dist.channel requires the Vector target (the write engine runs on the AIV)";

    auto windowVar = ir::As<ir::Var>(op->args_[0]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, windowVar)
        << "dist.channel requires window to be a Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::WindowType>(windowVar->GetType()))
        << "dist.channel requires window to have WindowType";

    const int64_t ubAddr = op->HasKwarg("ub_addr") ? op->GetKwarg<int>("ub_addr") : 0;
    const std::string target = codegen.GetCurrentResultTarget();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, !target.empty())
        << "dist.channel must be the RHS of an assignment";

    const std::string windowPtr = codegen.GetPointer(codegen.GetVarName(windowVar));
    codegen.Emit("auto " + target + " = pypto::dist::Channel(reinterpret_cast<__gm__ pypto::dist::Window*>(" +
                 windowPtr + "), reinterpret_cast<__ubuf__ uint8_t*>(" + DistUbAddrLiteral(ubAddr) +
                 "), static_cast<int32_t>(" + codegen.GetExprAsCode(op->args_[1]) + "));");
    return "";
}

static std::string MakeDistCreateBufferChannelCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1)
        << "dist.buffer_channel requires 1 argument [channel], but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "dist.buffer_channel requires the Vector target (the write engine runs on the AIV)";

    const int64_t bufAddr = op->HasKwarg("buf_addr") ? op->GetKwarg<int>("buf_addr") : 0;
    const int64_t bufBytes = op->HasKwarg("buf_bytes") ? op->GetKwarg<int>("buf_bytes") : 0;
    const std::string target = codegen.GetCurrentResultTarget();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, !target.empty())
        << "dist.buffer_channel must be the RHS of an assignment";

    // Composition: the buffer channel holds a pointer to the base channel object.
    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    codegen.Emit("auto " + target + " = pypto::dist::BufferChannel(&(" + channel +
                 "), reinterpret_cast<__ubuf__ uint8_t*>(" + DistUbAddrLiteral(bufAddr) + "), static_cast<uint32_t>(" +
                 std::to_string(bufBytes) + "U));");
    return "";
}

static std::string MakeDistBufferChannelWriteCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 4)
        << "buffer_channel.write requires 4 arguments [channel, dst_ptr, num_bytes, tensor], but got "
        << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "buffer_channel.write requires the Vector target (the write engine runs on the AIV)";

    auto sourceVar = ir::As<ir::Var>(op->args_[3]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, sourceVar)
        << "buffer_channel.write source must be a tensor Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::TensorType>(sourceVar->GetType()))
        << "buffer_channel.write source must have TensorType";

    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x0D;
    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string dstPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    const std::string sourcePtr = codegen.GetPointer(codegen.GetVarName(sourceVar));
    codegen.Emit(channel + ".Write<" + std::to_string(option) + ">(reinterpret_cast<GM_ADDR>(" + dstPtr +
                 "), reinterpret_cast<__gm__ uint8_t*>(" + sourcePtr + "), static_cast<int64_t>(" +
                 codegen.GetExprAsCode(op->args_[2]) + "));");
    return "";
}

static std::string MakeDistBufferChannelWriteValueCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 3)
        << "buffer_channel.write_value requires 3 arguments [channel, dst_ptr, value], but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "buffer_channel.write_value requires the Vector target (the write engine runs on the AIV)";

    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x0D;
    auto dstPtrType = ir::As<ir::PtrType>(op->args_[1]->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, dstPtrType != nullptr)
        << "buffer_channel.write_value destination must be a pointer";
    const std::string dtypeStr = codegen.GetTypeString(ir::ExtractPtrElemDataType(dstPtrType));

    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string dstPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    codegen.Emit(channel + ".WriteValue<" + std::to_string(option) + ", " + dtypeStr + ">(reinterpret_cast<GM_ADDR>(" +
                 dstPtr + "), static_cast<" + dtypeStr + ">(" + codegen.GetExprAsCode(op->args_[2]) + "));");
    return "";
}

static std::string MakeDistBufferChannelSubmitCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1)
        << "buffer_channel.submit requires 1 argument, but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "buffer_channel.submit requires the Vector target";

    const int timeoutCycles = op->HasKwarg("timeout_cycles") ? op->GetKwarg<int>("timeout_cycles") : -1;
    codegen.Emit(codegen.GetExprAsCode(op->args_[0]) + ".Submit<" + DistTimeoutLiteral(timeoutCycles) + ">();");
    return "";
}

static std::string MakeDistBufferChannelReadCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 4)
        << "buffer_channel.read requires 4 arguments [channel, src_ptr, num_bytes, tensor], but got "
        << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "buffer_channel.read requires the Vector target (the write engine runs on the AIV)";

    auto dstVar = ir::As<ir::Var>(op->args_[3]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, dstVar)
        << "buffer_channel.read destination must be a tensor Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::TensorType>(dstVar->GetType()))
        << "buffer_channel.read destination must have TensorType";

    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x0D;
    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string srcPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    const std::string dstPtr = codegen.GetPointer(codegen.GetVarName(dstVar));
    codegen.Emit(channel + ".Read<" + std::to_string(option) + ">(reinterpret_cast<GM_ADDR>(" + srcPtr +
                 "), reinterpret_cast<__gm__ uint8_t*>(" + dstPtr + "), static_cast<int64_t>(" +
                 codegen.GetExprAsCode(op->args_[2]) + "));");
    return "";
}

static std::string MakeDistBufferChannelReadReduceCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 4)
        << "buffer_channel.read_reduce requires 4 arguments [channel, src_ptr, num_bytes, tensor], but got "
        << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "buffer_channel.read_reduce requires the Vector target (the write engine runs on the AIV)";

    auto dstVar = ir::As<ir::Var>(op->args_[3]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, dstVar)
        << "buffer_channel.read_reduce destination must be a tensor Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::TensorType>(dstVar->GetType()))
        << "buffer_channel.read_reduce destination must have TensorType";

    const int reduceOp = op->HasKwarg("reduce_op") ? op->GetKwarg<int>("reduce_op") : 0;
    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x0D;

    auto srcPtrType = ir::As<ir::PtrType>(op->args_[1]->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, srcPtrType != nullptr)
        << "buffer_channel.read_reduce source must be a pointer";
    const std::string dtypeStr = codegen.GetTypeString(ir::ExtractPtrElemDataType(srcPtrType));

    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string srcPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    const std::string dstPtr = codegen.GetPointer(codegen.GetVarName(dstVar));
    codegen.Emit(channel + ".ReadReduce<" + std::to_string(option) + ", " + dtypeStr + ", " + std::to_string(reduceOp) +
                 "U>(reinterpret_cast<GM_ADDR>(" + srcPtr + "), reinterpret_cast<__gm__ uint8_t*>(" + dstPtr +
                 "), static_cast<int64_t>(" + codegen.GetExprAsCode(op->args_[2]) + "));");
    return "";
}

static std::string MakeDistBufferChannelWriteReduceCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 4)
        << "buffer_channel.write_reduce requires 4 arguments [channel, dst_ptr, num_bytes, tensor], but got "
        << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "buffer_channel.write_reduce requires the Vector target (the write engine runs on the AIV)";

    auto sourceVar = ir::As<ir::Var>(op->args_[3]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, sourceVar)
        << "buffer_channel.write_reduce source must be a tensor Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::TensorType>(sourceVar->GetType()))
        << "buffer_channel.write_reduce source must have TensorType";

    const int reduceOp = op->HasKwarg("reduce_op") ? op->GetKwarg<int>("reduce_op") : 0;
    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x0D;

    auto dstPtrType = ir::As<ir::PtrType>(op->args_[1]->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, dstPtrType != nullptr)
        << "buffer_channel.write_reduce destination must be a pointer";
    const std::string dtypeStr = codegen.GetTypeString(ir::ExtractPtrElemDataType(dstPtrType));

    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string dstPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    const std::string sourcePtr = codegen.GetPointer(codegen.GetVarName(sourceVar));
    codegen.Emit(channel + ".WriteReduce<" + std::to_string(option) + ", " + dtypeStr + ", " +
                 std::to_string(reduceOp) + "U>(reinterpret_cast<GM_ADDR>(" + dstPtr +
                 "), reinterpret_cast<__gm__ uint8_t*>(" + sourcePtr + "), static_cast<int64_t>(" +
                 codegen.GetExprAsCode(op->args_[2]) + "));");
    return "";
}

static std::string MakeDistBufferChannelWriteNotifyCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 6)
        << "buffer_channel.write_notify requires 6 arguments [channel, dst_ptr, num_bytes, tensor, signal_ptr, val], "
           "but got "
        << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "buffer_channel.write_notify requires the Vector target (the write engine runs on the AIV)";

    auto sourceVar = ir::As<ir::Var>(op->args_[3]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, sourceVar)
        << "buffer_channel.write_notify source must be a tensor Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::TensorType>(sourceVar->GetType()))
        << "buffer_channel.write_notify source must have TensorType";

    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x0D;
    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string dstPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    const std::string sourcePtr = codegen.GetPointer(codegen.GetVarName(sourceVar));
    const std::string signalPtr = cce::GetOperandAsCode(codegen, op->args_[4]);
    codegen.Emit(channel + ".WriteNotify<" + std::to_string(option) + ">(reinterpret_cast<GM_ADDR>(" + dstPtr +
                 "), reinterpret_cast<__gm__ uint8_t*>(" + sourcePtr + "), static_cast<int64_t>(" +
                 codegen.GetExprAsCode(op->args_[2]) + "), reinterpret_cast<__gm__ uint8_t*>(" + signalPtr +
                 "), static_cast<uint64_t>(" + codegen.GetExprAsCode(op->args_[5]) + "));");
    return "";
}

static std::string MakeDistBufferChannelAtomicFetchAddCodegenCCE(const ir::CallPtr& op,
                                                                 codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 4)
        << "buffer_channel.atomic_fetch_add requires 4 arguments [channel, dst_ptr, fetch, val], but got "
        << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "buffer_channel.atomic_fetch_add requires the Vector target (the write engine runs on the AIV)";

    auto fetchVar = ir::As<ir::Var>(op->args_[2]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, fetchVar)
        << "buffer_channel.atomic_fetch_add fetch destination must be a tensor Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::TensorType>(fetchVar->GetType()))
        << "buffer_channel.atomic_fetch_add fetch destination must have TensorType";

    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x0D;
    auto dstPtrType = ir::As<ir::PtrType>(op->args_[1]->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, dstPtrType != nullptr)
        << "buffer_channel.atomic_fetch_add destination must be a pointer";
    const std::string dtypeStr = codegen.GetTypeString(ir::ExtractPtrElemDataType(dstPtrType));

    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string dstPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    const std::string fetchPtr = codegen.GetPointer(codegen.GetVarName(fetchVar));
    codegen.Emit(channel + ".AtomicFetchAdd<" + std::to_string(option) + ", " + dtypeStr +
                 ">(reinterpret_cast<GM_ADDR>(" + dstPtr + "), reinterpret_cast<__gm__ uint8_t*>(" + fetchPtr +
                 "), static_cast<" + dtypeStr + ">(" + codegen.GetExprAsCode(op->args_[3]) + "));");
    return "";
}

static std::string MakeDistBufferChannelAtomicCasCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 5)
        << "buffer_channel.atomic_cas requires 5 arguments [channel, dst_ptr, fetch, expected, desired], "
           "but got "
        << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "buffer_channel.atomic_cas requires the Vector target (the write engine runs on the AIV)";

    auto fetchVar = ir::As<ir::Var>(op->args_[2]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, fetchVar)
        << "buffer_channel.atomic_cas fetch destination must be a tensor Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::TensorType>(fetchVar->GetType()))
        << "buffer_channel.atomic_cas fetch destination must have TensorType";

    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x0D;
    auto dstPtrType = ir::As<ir::PtrType>(op->args_[1]->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, dstPtrType != nullptr)
        << "buffer_channel.atomic_cas destination must be a pointer";
    const std::string dtypeStr = codegen.GetTypeString(ir::ExtractPtrElemDataType(dstPtrType));

    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string dstPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    const std::string fetchPtr = codegen.GetPointer(codegen.GetVarName(fetchVar));
    codegen.Emit(channel + ".AtomicCas<" + std::to_string(option) + ", " + dtypeStr + ">(reinterpret_cast<GM_ADDR>(" +
                 dstPtr + "), reinterpret_cast<__gm__ uint8_t*>(" + fetchPtr + "), static_cast<" + dtypeStr + ">(" +
                 codegen.GetExprAsCode(op->args_[3]) + "), static_cast<" + dtypeStr + ">(" +
                 codegen.GetExprAsCode(op->args_[4]) + "));");
    return "";
}

static std::string MakeDistChannelWriteCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 4)
        << "channel.write requires 4 arguments [channel, dst_ptr, num_bytes, tensor], but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.write requires the Vector target (the write engine runs on the AIV)";

    auto sourceVar = ir::As<ir::Var>(op->args_[3]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, sourceVar)
        << "channel.write source must be a tensor Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::TensorType>(sourceVar->GetType()))
        << "channel.write source must have TensorType";

    const bool submit = op->HasKwarg("submit") ? op->GetKwarg<bool>("submit") : true;
    const int timeoutCycles = op->HasKwarg("timeout_cycles") ? op->GetKwarg<int>("timeout_cycles") : -1;
    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x2D;

    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string dstPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    const std::string sourcePtr = codegen.GetPointer(codegen.GetVarName(sourceVar));
    codegen.Emit(channel + ".Write<" + DistTimeoutLiteral(timeoutCycles) + ", " + (submit ? "true" : "false") + ", " +
                 std::to_string(option) + ">(reinterpret_cast<GM_ADDR>(" + dstPtr +
                 "), reinterpret_cast<__gm__ uint8_t*>(" + sourcePtr + "), static_cast<int64_t>(" +
                 codegen.GetExprAsCode(op->args_[2]) + "));");
    return "";
}

static std::string MakeDistChannelWriteValueCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 3)
        << "channel.write_value requires 3 arguments [channel, dst_ptr, value], but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.write_value requires the Vector target (the write engine runs on the AIV)";

    const bool submit = op->HasKwarg("submit") ? op->GetKwarg<bool>("submit") : true;
    const int timeoutCycles = op->HasKwarg("timeout_cycles") ? op->GetKwarg<int>("timeout_cycles") : -1;
    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x2D;
    auto dstPtrType = ir::As<ir::PtrType>(op->args_[1]->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, dstPtrType != nullptr)
        << "channel.write_value destination must be a pointer";
    const std::string dtypeStr = codegen.GetTypeString(ir::ExtractPtrElemDataType(dstPtrType));

    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string dstPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    codegen.Emit(channel + ".WriteValue<" + DistTimeoutLiteral(timeoutCycles) + ", " + dtypeStr + ", " +
                 (submit ? "true" : "false") + ", " + std::to_string(option) + ">(reinterpret_cast<GM_ADDR>(" + dstPtr +
                 "), static_cast<" + dtypeStr + ">(" + codegen.GetExprAsCode(op->args_[2]) + "));");
    return "";
}

static std::string MakeDistChannelReadCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 4)
        << "channel.read requires 4 arguments [channel, src_ptr, num_bytes, tensor], but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.read requires the Vector target (the write engine runs on the AIV)";

    auto dstVar = ir::As<ir::Var>(op->args_[3]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, dstVar)
        << "channel.read destination must be a tensor Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::TensorType>(dstVar->GetType()))
        << "channel.read destination must have TensorType";

    const bool submit = op->HasKwarg("submit") ? op->GetKwarg<bool>("submit") : true;
    const int timeoutCycles = op->HasKwarg("timeout_cycles") ? op->GetKwarg<int>("timeout_cycles") : -1;
    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x2D;

    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string srcPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    const std::string dstPtr = codegen.GetPointer(codegen.GetVarName(dstVar));
    codegen.Emit(channel + ".Read<" + DistTimeoutLiteral(timeoutCycles) + ", " + (submit ? "true" : "false") + ", " +
                 std::to_string(option) + ">(reinterpret_cast<GM_ADDR>(" + srcPtr +
                 "), reinterpret_cast<__gm__ uint8_t*>(" + dstPtr + "), static_cast<int64_t>(" +
                 codegen.GetExprAsCode(op->args_[2]) + "));");
    return "";
}

static std::string MakeDistChannelWriteReduceCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 4)
        << "channel.write_reduce requires 4 arguments [channel, dst_ptr, num_bytes, tensor], but got "
        << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.write_reduce requires the Vector target (the write engine runs on the AIV)";

    auto sourceVar = ir::As<ir::Var>(op->args_[3]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, sourceVar)
        << "channel.write_reduce source must be a tensor Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::TensorType>(sourceVar->GetType()))
        << "channel.write_reduce source must have TensorType";

    const bool submit = op->HasKwarg("submit") ? op->GetKwarg<bool>("submit") : true;
    const int timeoutCycles = op->HasKwarg("timeout_cycles") ? op->GetKwarg<int>("timeout_cycles") : -1;
    const int reduceOp = op->HasKwarg("reduce_op") ? op->GetKwarg<int>("reduce_op") : 0;
    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x2D;

    auto dstPtrType = ir::As<ir::PtrType>(op->args_[1]->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, dstPtrType != nullptr)
        << "channel.write_reduce destination must be a pointer";
    const std::string dtypeStr = codegen.GetTypeString(ir::ExtractPtrElemDataType(dstPtrType));

    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string dstPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    const std::string sourcePtr = codegen.GetPointer(codegen.GetVarName(sourceVar));
    codegen.Emit(channel + ".WriteReduce<" + DistTimeoutLiteral(timeoutCycles) + ", " + dtypeStr + ", " +
                 std::to_string(reduceOp) + "U, " + (submit ? "true" : "false") + ", " + std::to_string(option) +
                 ">(reinterpret_cast<GM_ADDR>(" + dstPtr + "), reinterpret_cast<__gm__ uint8_t*>(" + sourcePtr +
                 "), static_cast<int64_t>(" + codegen.GetExprAsCode(op->args_[2]) + "));");
    return "";
}

static std::string MakeDistChannelReadReduceCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 4)
        << "channel.read_reduce requires 4 arguments [channel, src_ptr, num_bytes, tensor], but got "
        << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.read_reduce requires the Vector target (the write engine runs on the AIV)";

    auto dstVar = ir::As<ir::Var>(op->args_[3]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, dstVar)
        << "channel.read_reduce destination must be a tensor Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::TensorType>(dstVar->GetType()))
        << "channel.read_reduce destination must have TensorType";

    const bool submit = op->HasKwarg("submit") ? op->GetKwarg<bool>("submit") : true;
    const int timeoutCycles = op->HasKwarg("timeout_cycles") ? op->GetKwarg<int>("timeout_cycles") : -1;
    const int reduceOp = op->HasKwarg("reduce_op") ? op->GetKwarg<int>("reduce_op") : 0;
    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x2D;

    auto srcPtrType = ir::As<ir::PtrType>(op->args_[1]->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, srcPtrType != nullptr)
        << "channel.read_reduce source must be a pointer";
    const std::string dtypeStr = codegen.GetTypeString(ir::ExtractPtrElemDataType(srcPtrType));

    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string srcPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    const std::string dstPtr = codegen.GetPointer(codegen.GetVarName(dstVar));
    codegen.Emit(channel + ".ReadReduce<" + DistTimeoutLiteral(timeoutCycles) + ", " + dtypeStr + ", " +
                 std::to_string(reduceOp) + "U, " + (submit ? "true" : "false") + ", " + std::to_string(option) +
                 ">(reinterpret_cast<GM_ADDR>(" + srcPtr + "), reinterpret_cast<__gm__ uint8_t*>(" + dstPtr +
                 "), static_cast<int64_t>(" + codegen.GetExprAsCode(op->args_[2]) + "));");
    return "";
}

static std::string MakeDistChannelWriteNotifyCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 6)
        << "channel.write_notify requires 6 arguments [channel, dst_ptr, num_bytes, tensor, signal_ptr, val], but "
           "got "
        << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.write_notify requires the Vector target (the write engine runs on the AIV)";

    auto sourceVar = ir::As<ir::Var>(op->args_[3]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, sourceVar)
        << "channel.write_notify source must be a tensor Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::TensorType>(sourceVar->GetType()))
        << "channel.write_notify source must have TensorType";

    const bool submit = op->HasKwarg("submit") ? op->GetKwarg<bool>("submit") : true;
    const int timeoutCycles = op->HasKwarg("timeout_cycles") ? op->GetKwarg<int>("timeout_cycles") : -1;
    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x2D;

    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string dstPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    const std::string sourcePtr = codegen.GetPointer(codegen.GetVarName(sourceVar));
    const std::string signalPtr = cce::GetOperandAsCode(codegen, op->args_[4]);
    codegen.Emit(channel + ".WriteNotify<" + DistTimeoutLiteral(timeoutCycles) + ", " + std::to_string(option) + ", " +
                 (submit ? "true" : "false") + ">(reinterpret_cast<GM_ADDR>(" + dstPtr +
                 "), reinterpret_cast<__gm__ uint8_t*>(" + sourcePtr + "), static_cast<int64_t>(" +
                 codegen.GetExprAsCode(op->args_[2]) + "), reinterpret_cast<__gm__ uint8_t*>(" + signalPtr +
                 "), static_cast<uint64_t>(" + codegen.GetExprAsCode(op->args_[5]) + "));");
    return "";
}

static std::string MakeDistChannelAtomicFetchAddCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 4)
        << "channel.atomic_fetch_add requires 4 arguments [channel, dst_ptr, fetch_tensor, value], but got "
        << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.atomic_fetch_add requires the Vector target (the write engine runs on the AIV)";

    auto fetchVar = ir::As<ir::Var>(op->args_[2]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, fetchVar)
        << "channel.atomic_fetch_add fetch destination must be a tensor Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::TensorType>(fetchVar->GetType()))
        << "channel.atomic_fetch_add fetch destination must have TensorType";

    const bool submit = op->HasKwarg("submit") ? op->GetKwarg<bool>("submit") : true;
    const int timeoutCycles = op->HasKwarg("timeout_cycles") ? op->GetKwarg<int>("timeout_cycles") : -1;
    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x2D;

    auto dstPtrType = ir::As<ir::PtrType>(op->args_[1]->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, dstPtrType != nullptr)
        << "channel.atomic_fetch_add destination must be a pointer";
    const std::string dtypeStr = codegen.GetTypeString(ir::ExtractPtrElemDataType(dstPtrType));

    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string dstPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    const std::string fetchPtr = codegen.GetPointer(codegen.GetVarName(fetchVar));
    codegen.Emit(channel + ".AtomicFetchAdd<" + DistTimeoutLiteral(timeoutCycles) + ", " + dtypeStr + ", " +
                 (submit ? "true" : "false") + ", " + std::to_string(option) + ">(reinterpret_cast<GM_ADDR>(" + dstPtr +
                 "), reinterpret_cast<__gm__ uint8_t*>(" + fetchPtr + "), static_cast<" + dtypeStr + ">(" +
                 codegen.GetExprAsCode(op->args_[3]) + "));");
    return "";
}

static std::string MakeDistChannelAtomicCasCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 5)
        << "channel.atomic_cas requires 5 arguments [channel, dst_ptr, fetch_tensor, expected, desired], but "
           "got "
        << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.atomic_cas requires the Vector target (the write engine runs on the AIV)";

    auto fetchVar = ir::As<ir::Var>(op->args_[2]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, fetchVar)
        << "channel.atomic_cas fetch destination must be a tensor Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::TensorType>(fetchVar->GetType()))
        << "channel.atomic_cas fetch destination must have TensorType";

    const bool submit = op->HasKwarg("submit") ? op->GetKwarg<bool>("submit") : true;
    const int timeoutCycles = op->HasKwarg("timeout_cycles") ? op->GetKwarg<int>("timeout_cycles") : -1;
    const int option = op->HasKwarg("option") ? op->GetKwarg<int>("option") : 0x2D;

    auto dstPtrType = ir::As<ir::PtrType>(op->args_[1]->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, dstPtrType != nullptr)
        << "channel.atomic_cas destination must be a pointer";
    const std::string dtypeStr = codegen.GetTypeString(ir::ExtractPtrElemDataType(dstPtrType));

    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    const std::string dstPtr = cce::GetOperandAsCode(codegen, op->args_[1]);
    const std::string fetchPtr = codegen.GetPointer(codegen.GetVarName(fetchVar));
    codegen.Emit(channel + ".AtomicCas<" + DistTimeoutLiteral(timeoutCycles) + ", " + dtypeStr + ", " +
                 (submit ? "true" : "false") + ", " + std::to_string(option) + ">(reinterpret_cast<GM_ADDR>(" + dstPtr +
                 "), reinterpret_cast<__gm__ uint8_t*>(" + fetchPtr + "), static_cast<" + dtypeStr + ">(" +
                 codegen.GetExprAsCode(op->args_[3]) + "), static_cast<" + dtypeStr + ">(" +
                 codegen.GetExprAsCode(op->args_[4]) + "));");
    return "";
}

static std::string MakeDistChannelSubmitCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1)
        << "channel.submit requires 1 argument, but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.submit requires the Vector target";

    const std::string channel = codegen.GetExprAsCode(op->args_[0]);
    // A bare ch.submit() is a statement; an assigned one returns the CQ PI.
    if (codegen.GetCurrentResultTarget().empty()) {
        codegen.Emit(channel + ".Submit();");
        return "";
    }
    return channel + ".Submit()";
}

static std::string MakeDistChannelSubmitPositionedCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 3)
        << "channel.submit_positioned requires 3 arguments, but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.submit_positioned requires the Vector target";

    const std::string call = codegen.GetExprAsCode(op->args_[0]) + ".SubmitPositioned(" +
                             codegen.GetExprAsCode(op->args_[1]) + ", " + codegen.GetExprAsCode(op->args_[2]) + ")";
    // A bare ch.submit(...) is a statement; an assigned one returns the CQ PI.
    if (codegen.GetCurrentResultTarget().empty()) {
        codegen.Emit(call + ";");
        return "";
    }
    return call;
}

static std::string MakeDistChannelDrainCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1 || op->args_.size() == 2)
        << "channel.drain requires 1 or 2 arguments, but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.drain requires the Vector target";

    const int timeoutCycles = op->HasKwarg("timeout_cycles") ? op->GetKwarg<int>("timeout_cycles") : -1;
    std::string call = codegen.GetExprAsCode(op->args_[0]) + ".Drain<" + DistTimeoutLiteral(timeoutCycles) + ">";
    if (op->args_.size() == 2) {
        call += "(" + codegen.GetExprAsCode(op->args_[1]) + ")";
    } else {
        call += "()";
    }
    codegen.Emit(call + ";");
    return "";
}

static std::string MakeDistChannelCursorCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase,
                                                   const char* method)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1)
        << "channel cursor requires 1 argument, but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel cursor requires the Vector target";
    return codegen.GetExprAsCode(op->args_[0]) + method;
}

static std::string MakeDistChannelLockCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1)
        << "channel.lock requires 1 argument, but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.lock requires the Vector target";
    codegen.Emit(codegen.GetExprAsCode(op->args_[0]) + ".Lock();");
    return "";
}

static std::string MakeDistChannelUnlockCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1)
        << "channel.unlock requires 1 argument, but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.unlock requires the Vector target";
    codegen.Emit(codegen.GetExprAsCode(op->args_[0]) + ".Unlock();");
    return "";
}

static std::string MakeDistChannelTryDrainCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1)
        << "channel.try_drain requires 1 argument, but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.try_drain requires the Vector target";
    return codegen.GetExprAsCode(op->args_[0]) + ".TryDrain()";
}

static std::string MakeDistChannelIsSharedCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1)
        << "channel.is_shared requires 1 argument, but got " << op->args_.size();
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.is_shared requires the Vector target";
    return codegen.GetExprAsCode(op->args_[0]) + ".IsShared()";
}

REGISTER_BACKEND_OP(BackendCCE, "dist.channel")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistCreateChannelCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "dist.buffer_channel")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistCreateBufferChannelCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "buffer_channel.write")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistBufferChannelWriteCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "buffer_channel.write_value")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistBufferChannelWriteValueCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "buffer_channel.submit")
    .set_pipe(ir::PipeType::MTE3)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistBufferChannelSubmitCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "buffer_channel.read")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistBufferChannelReadCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "buffer_channel.read_reduce")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistBufferChannelReadReduceCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "buffer_channel.write_reduce")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistBufferChannelWriteReduceCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "buffer_channel.write_notify")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistBufferChannelWriteNotifyCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "buffer_channel.atomic_fetch_add")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistBufferChannelAtomicFetchAddCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "buffer_channel.atomic_cas")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistBufferChannelAtomicCasCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.write")
    .set_pipe(ir::PipeType::MTE3)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelWriteCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.write_value")
    .set_pipe(ir::PipeType::MTE3)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelWriteValueCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.write_notify")
    .set_pipe(ir::PipeType::MTE3)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelWriteNotifyCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.atomic_fetch_add")
    .set_pipe(ir::PipeType::MTE3)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelAtomicFetchAddCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.atomic_cas")
    .set_pipe(ir::PipeType::MTE3)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelAtomicCasCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.read")
    .set_pipe(ir::PipeType::MTE3)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelReadCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.write_reduce")
    .set_pipe(ir::PipeType::MTE3)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelWriteReduceCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.read_reduce")
    .set_pipe(ir::PipeType::MTE3)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelReadReduceCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.submit")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelSubmitCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.submit_positioned")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelSubmitPositionedCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.drain")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelDrainCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.lock")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelLockCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.unlock")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelUnlockCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.try_drain")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelTryDrainCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.sq_pi")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelCursorCodegenCCE(op, codegen, ".SqPi()");
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.sq_ci")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelCursorCodegenCCE(op, codegen, ".SqCi()");
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.sq_depth")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelCursorCodegenCCE(op, codegen, ".SqDepth()");
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.cq_pi")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelCursorCodegenCCE(op, codegen, ".CqPi()");
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.cq_ci")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelCursorCodegenCCE(op, codegen, ".CqCi()");
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.cq_depth")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelCursorCodegenCCE(op, codegen, ".CqDepth()");
    });

REGISTER_BACKEND_OP(BackendCCE, "channel.is_shared")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelIsSharedCodegenCCE(op, codegen);
    });

// Typed pointer to a registered region of a peer's window. Returns the pointer
// expression so the result var maps to it (a following ptr.addptr / ptr.make_tensor
// consumes it), like the ptr.* ops. Only the UB_MEM plane is directly addressable.
static std::string MakeDistRemotePtrCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 3)
        << "dist.remote_ptr requires 3 arguments: window, ptr, peer";
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "dist.remote_ptr requires the Vector target (the pointer is an AIV address)";

    auto windowVar = ir::As<ir::Var>(op->args_[0]);
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, windowVar)
        << "dist.remote_ptr requires window to be a Var";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::WindowType>(windowVar->GetType()))
        << "dist.remote_ptr requires window to have WindowType";
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::PtrType>(op->args_[1]->GetType()) != nullptr)
        << "dist.remote_ptr requires a pointer operand";
    auto ptrType = ir::As<ir::PtrType>(op->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, ptrType != nullptr)
        << "dist.remote_ptr must produce a PtrType";
    const std::string dtypeStr = ir::ExtractPtrElemDataType(ptrType).ToCTypeString();

    const std::string windowPtr = codegen.GetPointer(codegen.GetVarName(windowVar));
    const std::string window = "reinterpret_cast<__gm__ pypto::dist::Window*>(" + windowPtr + ")";
    return "reinterpret_cast<__gm__ " + dtypeStr + "*>(pypto::dist::RemotePtr(" + window +
           ", reinterpret_cast<int64_t>(" + cce::GetOperandAsCode(codegen, op->args_[1]) + "), static_cast<int32_t>(" +
           codegen.GetExprAsCode(op->args_[2]) + ")))";
}

REGISTER_BACKEND_OP(BackendCCE, "dist.remote_ptr")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistRemotePtrCodegenCCE(op, codegen);
    });

static std::string MakeDistChannelRemotePtrCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 2)
        << "channel.remote_ptr requires 2 arguments: channel, ptr";
    PRO_CODEGEN_CHECK(ExternalError::INVALID_OPERATION, codegen.GetTarget() == ir::SectionKind::Vector)
        << "channel.remote_ptr requires the Vector target (the pointer is an AIV address)";

    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR,
                               ir::As<ir::PtrType>(op->args_[1]->GetType()) != nullptr)
        << "channel.remote_ptr requires a pointer operand";
    auto ptrType = ir::As<ir::PtrType>(op->GetType());
    PRO_CODEGEN_INTERNAL_CHECK(npu::tile_fwk::InternalError::CODEGEN_INNER_ERROR, ptrType != nullptr)
        << "channel.remote_ptr must produce a PtrType";
    const std::string dtypeStr = ir::ExtractPtrElemDataType(ptrType).ToCTypeString();

    return codegen.GetExprAsCode(op->args_[0]) + ".RemoteAddr<" + dtypeStr + ">(reinterpret_cast<int64_t>(" +
           cce::GetOperandAsCode(codegen, op->args_[1]) + "))";
}

REGISTER_BACKEND_OP(BackendCCE, "channel.remote_ptr")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeDistChannelRemotePtrCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "block.tile_valid_shape")
    .set_pipe(ir::PipeType::S)
    .f_codegen(MakeTileValidShapeCodegenCCE);

// ============================================================================
// block.subview - Tile sub-view with offset and new shape.
//
// Tile in VF section: returns pointer arithmetic expression.
// Tile in non-VF section: emits TASSIGN with new shape, returns the new tile
// variable name.
// ============================================================================
static std::string MakeBlockSubviewCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);

    auto tileType = ir::As<ir::TileType>(op->args_[0]->GetType());
    auto offsetTuple = ir::As<ir::MakeTuple>(op->args_[1]);
    const bool isVf = codegen.IsInSimdContext();

    // VF also uses block.subview for tile + linear_offset.
    if (offsetTuple == nullptr) {
        CHECK(isVf) << "block.subview offset must be a 2D tuple outside VF linear-offset access";
        const std::string basePtr = codegen.GetOrCreateVFTilePtr(op->args_[0], /*is_post_update=*/false);
        return "(" + basePtr + " + (" + codegen.GetExprAsCode(op->args_[1]) + "))";
    }

    const std::string rowExpr = cce::GetOperandAsCode(codegen, offsetTuple->elements_[0]);
    const std::string colExpr = cce::GetOperandAsCode(codegen, offsetTuple->elements_[1]);
    const std::string baseTile = cce::GetOperandAsCode(codegen, op->args_[0]);
    const std::string elemOff = "pto::GetTileOffset<std::remove_reference_t<decltype(" + baseTile + ")>>(" + rowExpr +
                                ", " + colExpr + ")";

    // VF only needs pointer arithmetic and does not create a Tile descriptor.
    if (isVf) {
        const std::string basePtr = codegen.GetOrCreateVFTilePtr(op->args_[0], /*is_post_update=*/false);
        return "(" + basePtr + " + " + elemOff + ")";
    }

    const int dtypeBits = static_cast<int>(tileType->dtype_.GetBit());
    const std::string byteOffsetExpr = "((" + elemOff + ")*" + std::to_string(dtypeBits) + "/8)";

    const std::string baseAddr = "(uint64_t)" + baseTile + ".data()";

    // Sub-window valid_shape from args[2], as computed by the parser.
    auto shapeTuple = ir::As<ir::MakeTuple>(op->args_[2]);
    std::string vsRow = cce::GetOperandAsCode(codegen, shapeTuple->elements_[0]);
    std::string vsCol = cce::GetOperandAsCode(codegen, shapeTuple->elements_[1]);

    // Build type with original shape (preserves row_stride) but WITHOUT tileView_,
    // so valid_shape template params are -1 (dynamic). This is required because
    // subview calls SetValidShape at runtime, which only works when the template
    // valid_shape params are DYNAMIC (-1).
    auto subviewType = ir::As<ir::TileType>(op->GetType());

    // Sanitize base_tile into a valid C++ identifier prefix
    std::string baseTileId = baseTile;
    for (char& c : baseTileId)
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_')
            c = '_';
    std::string tempName = codegen.GetCurrentResultTarget().empty() ?
                               (baseTileId + "_view_" + std::to_string(codegen.GetTileOffsetCounter())) :
                               codegen.GetCurrentResultTarget();

    // The descriptor and its binding are created at the source value's execution point.
    std::string tempAddr = baseAddr + " + " + byteOffsetExpr;
    const std::string descriptor = tempName + ".tile";
    DeclareTile(codegen, subviewType, tempName, vsRow + ", " + vsCol, InheritedMutexIds(codegen, op->args_[0]));
    codegen.Emit("TASSIGN(" + descriptor + ", " + tempAddr + ");");
    codegen.Emit(descriptor + ".SetValidShape(" + vsRow + ", " + vsCol + ");");

    return tempName;
}

REGISTER_BACKEND_OP(BackendCCE, "block.subview")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegenBase) {
        return MakeBlockSubviewCodegenCCE(op, codegenBase);
    });

// ============================================================================
// Mutex (Buffer-ID Token) - 3510 CCE Codegen
// ----------------------------------------------------------------------------
// Lowers system.mutex_lock/unlock to CCE intrinsics get_buf/rls_buf.
// API: get_buf(PIPE_MTE2, mutexId, 0);  rls_buf(PIPE_MTE2, mutexId, 0);
// ============================================================================

static std::string MakeMutexBufCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase,
                                          const std::string& intrinsic)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);
    auto pipe = static_cast<ir::PipeType>(op->GetKwarg<int>("pipe"));
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1)
        << "dynamic mutex requires one scalar mutex ID";
    codegen.Emit(intrinsic + "(" + PipeTypeToCCEString(pipe) + ", " + cce::GetOperandAsCode(codegen, op->args_[0]) +
                 ", 0);");
    return "";
}

static std::string MakeMutexLockDynCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    return MakeMutexBufCodegenCCE(op, codegenBase, "get_buf");
}

static std::string MakeMutexUnlockDynCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    return MakeMutexBufCodegenCCE(op, codegenBase, "rls_buf");
}

REGISTER_BACKEND_OP(BackendCCE, "system.mutex_lock_dyn")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeMutexLockDynCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "system.mutex_unlock_dyn")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeMutexUnlockDynCodegenCCE(op, codegen);
    });

REGISTER_BACKEND_OP(BackendCCE, "system.vf_scope_args").f_codegen([](const ir::CallPtr&, codegen::CodegenBase&) {
    return std::string{};
});

// ============================================================================
// Global Core Synchronization (sync_all)
// ============================================================================
// Use AscendC for AIV/MIX so ordinary and SK entries share its synchronization protocol.
// AIC-only retains PTO's dedicated barrier; AscendC::SyncAll<false>() is a MIX barrier.

static std::string MakeSystemSyncAllCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);

    auto coreType = static_cast<ir::SyncCoreType>(op->HasKwarg("core_type") ? op->GetKwarg<int>("core_type") : 2);

    if (coreType == ir::SyncCoreType::AIC_ONLY) {
        codegen.Emit("SYNCALL<SyncCoreType::AICOnly>();");
    } else {
        codegen.Emit(coreType == ir::SyncCoreType::AIV_ONLY ? "AscendC::SyncAll();" : "AscendC::SyncAll<false>();");
    }
    return "";
}

REGISTER_BACKEND_OP(BackendCCE, "system.sync_all")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        return MakeSystemSyncAllCodegenCCE(op, codegen);
    });

static std::string MakeSystemDsbCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);

    int scopeInt = op->HasKwarg("scope") ? op->GetKwarg<int>("scope") : 0; // MemDsb::ALL
    const auto scope = static_cast<ir::MemDsb>(scopeInt);

    // MemDsb members drop the toolchain's DSB_ prefix; prepend it to recover the
    // intrinsic token: MemDsb::DDR -> dsb(DSB_DDR).
    codegen.Emit("dsb(DSB_" + EnumValueName(ir::EnumToString(scope)) + ");");
    return "";
}

REGISTER_BACKEND_OP(BackendCCE, "system.dsb").set_pipe(ir::PipeType::S).f_codegen(MakeSystemDsbCodegenCCE);

static std::string MakeSystemNopCodegenCCE(const ir::CallPtr& op, codegen::CodegenBase& codegenBase)
{
    auto& codegen = dynamic_cast<codegen::CCECodegen&>(codegenBase);

    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, op->args_.size() == 1) << "system.nop requires one argument";
    auto count = ir::As<ir::ConstInt>(op->args_[0]);
    PRO_CODEGEN_CHECK(ExternalError::INVALID_ARGUMENT, count != nullptr && count->value_ >= 0)
        << "system.nop requires a constant non-negative count";

    // The count is a compile-time constant in the IR; keep one pragma-unrolled
    // loop in the source instead of expanding the NOPs textually.
    if (count->value_ > 0) {
        codegen.Emit("#pragma unroll");
        codegen.Emit("for (int32_t __nop_i = 0; __nop_i < " + std::to_string(count->value_) + "; ++__nop_i) {");
        codegen.Emit("    asm volatile(\"nop\");");
        codegen.Emit("}");
    }
    return "";
}

REGISTER_BACKEND_OP(BackendCCE, "system.nop").set_pipe(ir::PipeType::S).f_codegen(MakeSystemNopCodegenCCE);

// ============================================================================
// Early-start inter-task sync (wait_pre_task_end)
// ============================================================================
// Delegates to AscendC::WaitPreTaskEnd(); effective only when the kernel is compiled
// with -D__ASCENDC_SUPERKERNEL_EARLY_START_V3. The __sk__ entry must propagate
// sysArgs->skTaskSyncCfg into g_super_kernel_early_start_config (see jit.py).

REGISTER_BACKEND_OP(BackendCCE, "system.wait_pre_task_end")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        auto& cceCodegen = dynamic_cast<codegen::CCECodegen&>(codegen);
        bool force = op->HasKwarg("force") ? op->GetKwarg<bool>("force") : false;
        cceCodegen.Emit("#if defined(__PYPTO_ACLNN__)");
        cceCodegen.Emit("AscendC::WaitPreTaskEnd();");
        cceCodegen.Emit("#else");
        cceCodegen.Emit("#if defined(__ASCENDC_ENABLE_WAIT_PRE_TASK_END)");
        cceCodegen.Emit(force ? "AscendC::WaitPreTaskEnd<true>();" : "AscendC::WaitPreTaskEnd();");
        cceCodegen.Emit("#endif");
        cceCodegen.Emit("#endif");
        return "";
    });

// Early-start inter-task sync (set_next_task_start, dual of wait_pre_task_end):
// instructions after the call overlap the *next* sub-kernel. FORCE is SetNextTaskStart's
// third template parameter (after the AIV/AIC pipe selectors); the 3510 (__NPU_ARCH__ not
// 1001/2002) defaults are PIPE_MTE3 / PIPE_FIX, so the forced form spells them out.
REGISTER_BACKEND_OP(BackendCCE, "system.set_next_task_start")
    .set_pipe(ir::PipeType::S)
    .f_codegen([](const ir::CallPtr& op, codegen::CodegenBase& codegen) {
        auto& cceCodegen = dynamic_cast<codegen::CCECodegen&>(codegen);
        bool force = op->HasKwarg("force") ? op->GetKwarg<bool>("force") : false;
        cceCodegen.Emit("#if defined(__PYPTO_ACLNN__)");
        cceCodegen.Emit("AscendC::SetNextTaskStart();");
        cceCodegen.Emit("#else");
        cceCodegen.Emit("#if defined(__ASCENDC_ENABLE_SET_NEXT_TASK_START)");
        cceCodegen.Emit(force ? "AscendC::SetNextTaskStart<PIPE_MTE3, PIPE_FIX, true>();" :
                                "AscendC::SetNextTaskStart();");
        cceCodegen.Emit("#endif");
        cceCodegen.Emit("#endif");
        return "";
    });

} // namespace backend
} // namespace pypto
