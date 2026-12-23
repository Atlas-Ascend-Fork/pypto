/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 * \file dumper_text.cpp
 * \brief IR text dumper implementation following the declared IR Syntax grammar.
 */

#include "ir/transforms/io_text.h"
#include "tilefwk/tile_shape.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <typeindex>

#include "core/dtype.h"
#include "core/logging.h"
#include "ir/core.h"
#include "ir/function.h"
#include "ir/kind_traits.h"
#include "ir/memref.h"
#include "ir/memory_space.h"
#include "ir/op_attr_types.h"
#include "ir/pipe.h"
#include "ir/program.h"
#include "ir/scalar_expr.h"
#include "ir/span.h"
#include "ir/stmt.h"
#include "struct_type.h"

#include "interface/tensor/ir.h"
#include "interface/operation/operation.h"
#include "interface/configs/config_manager_ng.h"

#include "../../tensor/raw_symbolic_scalar.h"
#include "../../tensor/logical_tensor.h"
#include "tilefwk/element.h"

using npu::tile_fwk::LogicalTensor;
using npu::tile_fwk::Operation;
using npu::tile_fwk::RawSymbolicExpression;
using RawSymbolicScalarPtr = std::shared_ptr<const npu::tile_fwk::RawSymbolicScalar>;

namespace pypto {
namespace ir {

// ---------------------------------------------------------------------------
// Operator name lookup
// ---------------------------------------------------------------------------
const char* IRTextDumper::BinaryOpName(const BinaryExprPtr& op)
{
    return GetBinaryOpDict().Find(op->GetKind(), "UnknownBinOp").c_str();
}

const char* IRTextDumper::UnaryOpName(const UnaryExprPtr& op)
{
    return GetUnaryOpDict().Find(op->GetKind(), "UnknownUnOp").c_str();
}

void IRTextDumper::PrintScalarExpr(const RawSymbolicScalarPtr& ptr)
{
    if (ptr->IsImmediate()) {
        stream_ << ptr->GetImmediateValue();
    } else if (ptr->IsSymbol()) {
        stream_ << ptr->GetSymbolName();
    } else {
        auto opcode = ptr->GetExpressionOpcode();
        stream_ << GetSymbolicOpcodeDict().Find(opcode) << IR_PUN_LPAREN;
        const auto& operandList = ptr->GetExpressionOperandList();
        for (size_t k = 0; k < operandList.size(); k++) {
            if (k != 0) {
                stream_ << IR_PUN_COMMA << " ";
            }
            PrintScalarExpr(operandList[k]);
        }
        stream_ << IR_PUN_RPAREN;
    }
}

// ---------------------------------------------------------------------------
// Type printing via VisitType_
// ---------------------------------------------------------------------------
void IRTextDumper::PrintType(const TypePtr& type)
{
    if (!type) {
        stream_ << IR_KW_UNKNOWN;
        return;
    }
    VisitType(type);
}

void IRTextDumper::VisitType_(const UnknownTypePtr&) { stream_ << IR_KW_UNKNOWN; }

void IRTextDumper::VisitType_(const ScalarTypePtr& op) { stream_ << op->dtype_.ToCTypeString(); }

void IRTextDumper::VisitType_(const RegTypePtr& op)
{
    stream_ << IR_KW_REG << IR_PUN_LT;
    switch (op->regtype_) {
        case RegKind::VecReg:
            stream_ << IR_KW_VECREG;
            break;
        case RegKind::PredReg:
            stream_ << IR_KW_PREDREG;
            break;
        case RegKind::AddrReg:
            stream_ << IR_KW_ADDRREG;
            break;
        case RegKind::UnalignReg:
            stream_ << IR_KW_UNALIGNREG;
            break;
        default:
            break;
    }
    stream_ << IR_PUN_COMMA << op->dtype_.ToCTypeString() << IR_PUN_GT;
}

void IRTextDumper::VisitType_(const TensorTypePtr& op)
{
    stream_ << IR_KW_TENSOR << IR_PUN_LT;
    PrintShape(op->shape_);
    stream_ << IR_PUN_COMMA << " " << op->dtype_.ToCTypeString();
    stream_ << IR_PUN_COMMA << " " << IR_KW_TENSOR_VIEW << IR_PUN_LT;
    if (op->tensor_view_.has_value()) {
        const auto& tv = op->tensor_view_.value();
        if (tv.stride.empty()) {
            stream_ << "-2";
        } else {
            PrintShape(tv.stride);
        }
        stream_ << IR_PUN_COMMA << " " << GetLayoutDict().Find(tv.layout);
        if (tv.ptr.has_value()) {
            stream_ << IR_PUN_COMMA << " ";
            VisitExpr(tv.ptr.value());
        }
    }
    stream_ << IR_PUN_GT;
    stream_ << IR_PUN_GT;
}

void IRTextDumper::VisitType_(const TileTypePtr& op)
{
    stream_ << IR_KW_TILE << IR_PUN_LT;
    PrintShape(op->shape_);
    stream_ << IR_PUN_COMMA << " " << op->dtype_.ToCTypeString();
    stream_ << IR_PUN_COMMA << " " << IR_KW_TILE_VIEW << IR_PUN_LT;
    if (op->tileView_.has_value()) {
        PrintShape(op->tileView_->validShape);
    }
    stream_ << IR_PUN_GT;
    stream_ << IR_PUN_COMMA << " " << IR_KW_HW_INFO << IR_PUN_LT;
    if (op->hardwareInfo_.has_value()) {
        const auto& hw = op->hardwareInfo_.value();
        stream_ << GetTileLayoutDict().Find(hw.blayout);
        stream_ << IR_PUN_COMMA << " " << GetTileLayoutDict().Find(hw.slayout);
        stream_ << IR_PUN_COMMA << " " << hw.fractal;
        stream_ << IR_PUN_COMMA << " " << GetTilePadDict().Find(hw.pad);
        stream_ << IR_PUN_COMMA << " " << GetCompactModeDict().Find(hw.compact);
        if (hw.convLayout >= 0) {
            // Optional 6th field, dumped only for conv tiles so existing text stays unchanged.
            stream_ << IR_PUN_COMMA << " " << GetLayoutDict().Find(static_cast<Layout>(hw.convLayout));
        }
        if (hw.strideH != 1 || hw.strideW != 1) {
            stream_ << IR_PUN_COMMA << " " << static_cast<int>(hw.strideH) << IR_PUN_COMMA << " "
                    << static_cast<int>(hw.strideW);
        }
    }
    stream_ << IR_PUN_GT;
    stream_ << IR_PUN_GT;
}

void IRTextDumper::VisitType_(const MutexTileTypePtr& op)
{
    stream_ << IR_KW_MUTEX_TILE << IR_PUN_LT;
    VisitType_(std::static_pointer_cast<const TileType>(op));
    stream_ << IR_PUN_COMMA << " " << op->mutexCount_ << IR_PUN_GT;
}

void IRTextDumper::VisitType_(const TupleTypePtr& op)
{
    stream_ << IR_KW_TUPLE << IR_PUN_LT;
    for (size_t i = 0; i < op->types_.size(); ++i) {
        if (i > 0) {
            stream_ << IR_PUN_COMMA << " ";
        }
        VisitType(op->types_[i]);
    }
    stream_ << IR_PUN_GT;
}

void IRTextDumper::VisitType_(const ArrayTypePtr& op)
{
    stream_ << IR_KW_ARRAY << IR_PUN_LT;
    VisitType(op->type_);
    stream_ << IR_PUN_COMMA << " " << op->length_ << IR_PUN_GT;
}

void IRTextDumper::VisitType_(const StructTypePtr& op)
{
    stream_ << IR_KW_STRUCT << IR_PUN_LT << op->name_ << IR_PUN_GT;
}

void IRTextDumper::VisitType_(const PtrTypePtr& op)
{
    stream_ << IR_KW_PTR << IR_PUN_LT;
    VisitType(op->type_);
    if (op->memorySpace_ != MemorySpace::DDR) {
        stream_ << IR_PUN_COMMA << " " << MemorySpaceToString(op->memorySpace_);
    }
    stream_ << IR_PUN_GT;
}

void IRTextDumper::VisitType_(const TokenTypePtr& op)
{
    stream_ << IR_KW_TOKEN << IR_PUN_LT << GetTokenKindDict().Find(op->kind_, "") << IR_PUN_GT;
}

void IRTextDumper::VisitType_(const NoneTypePtr&) { stream_ << IR_KW_NONE; }

void IRTextDumper::VisitType_(const SimtGroupTypePtr& op)
{
    stream_ << IR_KW_SIMT_GROUP << "<" << static_cast<int>(op->kind_) << ">";
}

void IRTextDumper::VisitType_(const LogicalTensorTypePtr&) { stream_ << IR_KWV0_LOGICAL_TENSOR; }

void IRTextDumper::PrintShape(const std::vector<ExprPtr>& shape)
{
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            stream_ << " " << IR_KW_DIM << " ";
        }
        VisitExpr(shape[i]);
    }
}

void IRTextDumper::PrintExprList(const std::vector<ExprPtr>& exprs)
{
    bool first = true;
    for (size_t i = 0; i < exprs.size(); ++i) {
        if (!first) {
            stream_ << IR_PUN_COMMA << " ";
        }
        VisitExpr(exprs[i]);
        first = false;
    }
}

void IRTextDumper::PrintTokenList(const std::vector<VarPtr>& tokenList)
{
    bool first = true;
    for (const auto& t : tokenList) {
        if (!first) {
            stream_ << IR_PUN_COMMA << " ";
        }
        PrintVarRef(t);
        first = false;
    }
}

// The loader rebuilds this key as a symbol vector, so it is dumped by key rather than by type.
bool IsSymbolicScalarListOpAttr(const std::string& key) { return key == npu::tile_fwk::OP_ATTR_PREFIX + "validShape"; }

// The unroll band is a transient scheduling hint, not part of the serialized IR semantics: it
// stays observable via the first-class "unrollBand" field in the op JSON dump instead, so the
// text IR (and golden snapshots) remain independent of band assignment.
bool IsTextDumpExcludedOpAttr(const std::string& key) { return key == npu::tile_fwk::OpAttributeKey::unrollBranchId; }

// ---------------------------------------------------------------------------
// Attr dict printing (attr is the leaf layer of the traversal)
// ---------------------------------------------------------------------------
namespace {

template <typename TileShapeT>
std::vector<int64_t> TileVecVector(const TileShapeT& tileShape)
{
    return tileShape.GetVecTile().tile;
}

template <typename TileShapeT>
std::vector<int64_t> TileCubeVector(const TileShapeT& tileShape)
{
    const auto& cubeTile = tileShape.GetCubeTile();
    if (!cubeTile.valid()) {
        return {};
    }
    return {cubeTile.m[0], cubeTile.m[1], cubeTile.k[0], cubeTile.k[1],
            cubeTile.k[2], cubeTile.n[0], cubeTile.n[1], cubeTile.enableSplitK ? 1 : 0};
}

template <typename TileShapeT>
std::vector<int64_t> TileDistVector(const TileShapeT& tileShape)
{
    const auto& distTile = tileShape.GetDistTile();
    if (!distTile.valid()) {
        return {};
    }
    std::vector<int64_t> dist;
    dist.insert(dist.end(), distTile.row.begin(), distTile.row.end());
    dist.insert(dist.end(), distTile.col.begin(), distTile.col.end());
    dist.insert(dist.end(), distTile.rank.begin(), distTile.rank.end());
    dist.push_back(distTile.rankId);
    return dist;
}

using TileExtractor = std::vector<int64_t> (*)(const TileShape&);

// The body config key is the header key with a "_shapes" suffix.
const std::pair<const char*, TileExtractor> kTileAttrs[] = {
    {"vec_tile", &TileVecVector<TileShape>},
    {"cube_tile", &TileCubeVector<TileShape>},
    {"dist_tile", &TileDistVector<TileShape>},
};

} // namespace

// Only values that PrintAttrValue can rebuild verbatim are dumped as generic op attributes.
bool IsRoundTrippableGenericAttr(const std::any& value)
{
    const auto& type = value.type();
    return type == typeid(int64_t) || type == typeid(bool) || type == typeid(std::string) || type == typeid(double) ||
           type == typeid(std::vector<int64_t>) || type == typeid(npu::tile_fwk::Element) ||
           type == typeid(npu::tile_fwk::SymbolicScalar) || type == typeid(npu::tile_fwk::OpAttrInplaceDict);
}

void IRTextDumper::PrintAttrDict(const std::map<std::string, std::any>& attrDict)
{
    for (const auto& [key, value] : attrDict) {
        PrintAttr(key, value);
    }
}

void IRTextDumper::PrintAttrsSorted(const std::vector<std::pair<std::string, std::any>>& attrs)
{
    std::vector<std::pair<std::string, std::any>> sorted(attrs.begin(), attrs.end());
    std::sort(sorted.begin(), sorted.end(), [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
    for (const auto& [key, value] : sorted) {
        if (value.type() == typeid(npu::tile_fwk::ConfigScopePtr)) {
            PrintScopeTileAttrs(key, value);
            continue;
        }
        PrintAttr(key, value);
    }
}

// ---------------------------------------------------------------------------
// Var printing
// ---------------------------------------------------------------------------
void IRTextDumper::PrintVarDef(const VarPtr& var)
{
    PrintType(var->GetType());
    stream_ << " ";
    PrintVarRef(var);
    PrintAttrDict(GetTensorAttrDict(var));
}

void IRTextDumper::PrintVarRef(const VarPtr& var)
{
    stream_ << IR_PUN_VARNAME << var->name_;
    if (As<LogicalTensorType>(var->GetType())) {
        auto logicalTensor = std::dynamic_pointer_cast<const LogicalTensor>(var);
        stream_ << IR_PUN_MEMREF << std::to_string(logicalTensor->tensor->rawmagic);
    }
}

void IRTextDumper::PrintVarDefList(const std::vector<VarPtr>& varList, const std::vector<VarPtr>& tokenList)
{
    bool first = true;
    for (const auto& variable : varList) {
        if (!first) {
            stream_ << IR_PUN_COMMA << " ";
        }
        PrintVarDef(variable);
        first = false;
    }
    for (const auto& token : tokenList) {
        if (token) {
            if (!first) {
                stream_ << IR_PUN_COMMA << " ";
            }
            PrintVarDef(token);
            first = false;
        }
    }
    if (!first) {
        stream_ << " " << IR_PUN_EQ << " ";
    }
}

void IRTextDumper::PrintIterArgs(const std::vector<IterArgPtr>& iterArgs)
{
    stream_ << " " << IR_KW_ITER << " " << IR_PUN_LBRACE;
    for (const auto& iterArg : iterArgs) {
        stream_ << " ";
        PrintVarDefList({iterArg->iterVar_});
        VisitExpr(iterArg->initValue_);
        PrintAttrsSorted(iterArg->attrs_);
        stream_ << IR_PUN_SEMI;
    }
    stream_ << " " << IR_PUN_RBRACE;
}

// ---------------------------------------------------------------------------
// Expression visitors
// ---------------------------------------------------------------------------
void IRTextDumper::VisitExpr_(const VarPtr& op) { PrintVarRef(op); }

void IRTextDumper::VisitExpr_(const MemRefPtr& op)
{
    stream_ << IR_KW_MEMREF << IR_PUN_LPAREN << MemorySpaceToString(op->GetMemorySpace()) << ", ";
    VisitExpr(op->addr_);
    stream_ << IR_PUN_COMMA << " " << op->size_ << IR_PUN_RPAREN;
}

void IRTextDumper::VisitExpr_(const ConstIntPtr& op) { stream_ << op->value_; }

void IRTextDumper::VisitExpr_(const ConstFloatPtr& op)
{
    double value = op->value_;
    stream_ << FormatFloatLiteral(value);
}

void IRTextDumper::VisitExpr_(const ConstBoolPtr& op) { stream_ << (op->value_ ? IR_KW_TRUE : IR_KW_FALSE); }

void IRTextDumper::VisitExpr_(const ConstStringLiteralPtr& op) { stream_ << EncodeString(op->value_, true); }

void IRTextDumper::VisitExpr_(const InvalidExprPtr& op)
{
    (void)op;
    stream_ << IR_KW_INVALID;
}

void IRTextDumper::PrintValue(const std::string& key, const std::any& value)
{
    if (value.type() == typeid(std::string) || value.type() == typeid(std::vector<std::string>)) {
        PrintKwargValue(key, value);
    } else {
        PrintAttrValue(key, value);
    }
}

void IRTextDumper::PrintKwargValue(const std::string& key, const std::any& value)
{
    const bool quoted = !IsIdentifierKwarg(key);
    if (value.type() == typeid(std::string)) {
        stream_ << EncodeString(AnyCast<std::string>(value, key), quoted);
        return;
    }
    const auto& vals = AnyCast<std::vector<std::string>>(value, key);
    stream_ << IR_PUN_LBRACKET;
    for (size_t i = 0; i < vals.size(); ++i) {
        if (i > 0) {
            stream_ << IR_PUN_COMMA << " ";
        }
        stream_ << EncodeString(vals[i], quoted);
    }
    stream_ << IR_PUN_RBRACKET;
}

void IRTextDumper::VisitExpr_(const CallPtr& op)
{
    stream_ << op->name_ << IR_PUN_LPAREN;
    for (size_t i = 0; i < op->args_.size(); ++i) {
        if (i > 0) {
            stream_ << IR_PUN_COMMA << " ";
        }
        VisitExpr(op->args_[i]);
    }
    for (const auto& [key, value] : op->kwargs_) {
        if (!op->args_.empty() || key != op->kwargs_.front().first) {
            stream_ << IR_PUN_COMMA << " ";
        }
        stream_ << key << IR_PUN_EQ;
        PrintValue(key, value);
    }
    stream_ << IR_PUN_RPAREN;
}

void IRTextDumper::VisitExpr_(const MakeTuplePtr& op)
{
    stream_ << IR_KW_TUPLE << IR_PUN_LPAREN;
    PrintExprList(op->elements_);
    stream_ << IR_PUN_RPAREN;
}

void IRTextDumper::VisitExpr_(const GetItemExprPtr& op)
{
    stream_ << IR_KW_GETITEM << IR_PUN_LPAREN;
    VisitExpr(op->value_);
    stream_ << IR_PUN_COMMA << " ";
    VisitExpr(op->slice_);
    stream_ << IR_PUN_RPAREN;
}

void IRTextDumper::VisitExpr_(const ScalarExprPtr& op)
{
    auto rawExpr = std::dynamic_pointer_cast<const RawSymbolicExpression>(op);
    PrintScalarExpr(std::static_pointer_cast<const npu::tile_fwk::RawSymbolicScalar>(rawExpr));
}

void IRTextDumper::VisitBinaryExpr_(const BinaryExprPtr& op)
{
    stream_ << IR_PUN_LPAREN;
    VisitExpr(op->left_);
    stream_ << " " << BinaryOpName(op) << " ";
    VisitExpr(op->right_);
    stream_ << IR_PUN_RPAREN;
}

void IRTextDumper::VisitUnaryExpr_(const UnaryExprPtr& op)
{
    stream_ << IR_PUN_LPAREN << UnaryOpName(op);
    if (op->GetKind() == ObjectKind::Cast) {
        auto scalarType = As<ScalarType>(op->GetType());
        if (scalarType) {
            stream_ << " " << scalarType->dtype_.ToCTypeString();
        }
    }
    stream_ << " ";
    VisitExpr(op->operand_);
    stream_ << IR_PUN_RPAREN;
}

// ---------------------------------------------------------------------------
// Statement visitors
// ---------------------------------------------------------------------------
void IRTextDumper::PrintBody(const StmtPtr& body)
{
    stream_ << " ";
    if (std::dynamic_pointer_cast<const SeqStmts>(body)) {
        VisitStmt(body);
    } else {
        indent_++;
        VisitStmt(body);
        indent_--;
    }
}

void IRTextDumper::VisitStmt_(const AssignStmtPtr& op)
{
    PrintVarDefList(op->targets_);
    VisitExpr(op->value_);
    PrintAttrsSorted(op->StmtAttrsGet());
    stream_ << IR_PUN_SEMI;
}

void IRTextDumper::VisitStmt_(const SeqStmtsPtr& op)
{
    stream_ << IR_PUN_LBRACE;
    indent_++;
    for (size_t i = 0; i < op->stmts_.size(); ++i) {
        stream_ << "\n" << GetIndent();
        VisitStmt(op->stmts_[i]);
    }
    indent_--;
    if (!op->stmts_.empty()) {
        stream_ << "\n" << GetIndent();
    }
    stream_ << IR_PUN_RBRACE;
}

void IRTextDumper::VisitStmt_(const IfStmtPtr& op)
{
    PrintVarDefList(op->returnVars_);
    stream_ << IR_KW_IF;
    PrintAttrsSorted(op->StmtAttrsGet());
    stream_ << " ";
    VisitExpr(op->condition_);
    stream_ << " " << IR_KW_THEN;
    PrintBody(op->thenBody_);
    stream_ << " " << IR_KW_ELSE;
    if (op->elseBody_.has_value()) {
        PrintBody(op->elseBody_.value());
    } else {
        stream_ << " " << IR_PUN_LBRACE << IR_PUN_RBRACE;
    }
}

void IRTextDumper::VisitStmt_(const YieldStmtPtr& op)
{
    stream_ << IR_KW_YIELD;
    PrintAttrsSorted(op->StmtAttrsGet());
    if (!op->value_.empty()) {
        stream_ << " ";
        PrintExprList(op->value_);
    }
    stream_ << IR_PUN_SEMI;
}

void IRTextDumper::VisitStmt_(const ReturnStmtPtr& op)
{
    stream_ << IR_KW_RETURN;
    PrintAttrsSorted(op->StmtAttrsGet());
    if (!op->value_.empty()) {
        stream_ << " ";
        PrintExprList(op->value_);
    }
    stream_ << IR_PUN_SEMI;
}

void IRTextDumper::VisitStmt_(const ForStmtPtr& op)
{
    PrintVarDefList(op->returnVars_);
    stream_ << IR_KW_FOR << " ";
    PrintVarRef(op->loopVar_);
    stream_ << " " << IR_KW_INRANGE << " ";
    VisitExpr(op->start_);
    stream_ << IR_PUN_COMMA << " ";
    VisitExpr(op->stop_);
    stream_ << IR_PUN_COMMA << " ";
    VisitExpr(op->step_);
    PrintIterArgs(op->iterArgs_);
    if (!op->StmtAttrsGet().empty()) {
        PrintAttrsSorted(op->StmtAttrsGet());
    }
    PrintBody(op->body_);
}

void IRTextDumper::VisitStmt_(const WhileStmtPtr& op)
{
    PrintVarDefList(op->returnVars_);
    stream_ << IR_KW_WHILE;
    PrintAttrsSorted(op->StmtAttrsGet());
    stream_ << " ";
    VisitExpr(op->condition_);
    PrintIterArgs(op->iterArgs_);
    PrintBody(op->body_);
}

void IRTextDumper::VisitStmt_(const SectionStmtPtr& op)
{
    stream_ << IR_KW_SECTION;
    PrintAttrsSorted(op->StmtAttrsGet());
    stream_ << " " << SectionKindToString(op->sectionKind_);
    PrintBody(op->body_);
}

void IRTextDumper::VisitStmt_(const BreakStmtPtr& op)
{
    stream_ << IR_KW_BREAK;
    PrintAttrsSorted(op->StmtAttrsGet());
    if (!op->value_.empty()) {
        stream_ << " ";
        PrintExprList(op->value_);
    }
    stream_ << IR_PUN_SEMI;
}

void IRTextDumper::VisitStmt_(const ContinueStmtPtr& op)
{
    stream_ << IR_KW_CONTINUE;
    PrintAttrsSorted(op->StmtAttrsGet());
    if (!op->value_.empty()) {
        stream_ << " ";
        PrintExprList(op->value_);
    }
    stream_ << IR_PUN_SEMI;
}

void IRTextDumper::VisitStmt_(const ScalarOpStmtPtr& op)
{
    PrintVarDefList({op->result_}, std::vector<VarPtr>{op->result_token_});
    stream_ << op->opcode_ << IR_PUN_LPAREN;
    PrintExprList(op->args_);
    stream_ << IR_PUN_RPAREN << IR_PUN_SEMI;
}

void IRTextDumper::VisitStmt_(const TensorOpStmtPtr& op)
{
    PrintVarDefList(op->result_, std::vector<VarPtr>{op->result_token_});
    auto operation = std::dynamic_pointer_cast<const Operation>(op);
    if (operation) {
        stream_ << IR_PUN_OPMAGIC << operation->GetOpMagic() << " ";
    }
    stream_ << op->opcode_ << IR_PUN_LPAREN;
    PrintExprList(op->args_);
    stream_ << IR_PUN_RPAREN;

    stream_ << " " << IR_KW_TOKEN << IR_PUN_LPAREN;
    PrintTokenList(op->tokens_);
    stream_ << IR_PUN_RPAREN;

    PrintAttrDict(GetOperationAttrDict(op));
    if (operation) {
        const auto& opTileShape = operation->GetTileShape();
        const auto& ambientTileShape = TileShape::Current();
        for (const auto& [headerKey, extract] : kTileAttrs) {
            auto tile = extract(opTileShape);
            if (tile.empty() || tile == extract(ambientTileShape)) {
                continue;
            }
            PrintAttr(headerKey, std::any(tile));
        }
        // Generic op attrs (SCALAR/AXIS/mode/...) that downstream passes read back via GetAttr.
        for (const auto& [key, value] : operation->GetAllAttr()) {
            if (IsTextDumpExcludedOpAttr(key)) {
                continue;
            }
            if (IsRoundTrippableGenericAttr(value) || IsSymbolicScalarListOpAttr(key)) {
                PrintAttr(key, value);
            }
        }
    }
    stream_ << IR_PUN_SEMI;
}

void IRTextDumper::VisitStmt_(const StmtPtr& op)
{
    stream_ << IR_PUN_LT << "unknown stmt: " << op->TypeName() << IR_PUN_GT;
}

// ---------------------------------------------------------------------------
// Function / Program
// ---------------------------------------------------------------------------
namespace {

/// Detect Pro calls while preserving tensor's bare statement calls.
class ProDialectDetector : public IRVisitor {
public:
    bool found = false;

    void VisitStmt_(const AssignStmtPtr& op) override
    {
        if (auto call = As<Call>(op->value_)) {
            found = found || !op->targets_.empty() || call->name_.find('.') != std::string::npos ||
                    !call->kwargs_.empty();
        }
        if (!found) {
            IRVisitor::VisitStmt_(op);
        }
    }

private:
    using IRVisitor::VisitStmt_;
};

bool IsProFunction(const FunctionPtr& func)
{
    ProDialectDetector detector;
    detector.VisitStmt(func->body_);
    return detector.found;
}

} // namespace

void IRTextDumper::VisitFunction(const FunctionPtr& func)
{
    stream_ << GetIndent() << IR_KW_FUNCTION << " " << func->name_;
    stream_ << " " << IR_KW_INCAST << IR_PUN_LPAREN;
    for (size_t i = 0; i < func->params_.size(); ++i) {
        if (i > 0) {
            stream_ << IR_PUN_COMMA << " ";
        }
        PrintVarDef(func->params_[i]);
    }
    stream_ << IR_PUN_RPAREN;
    stream_ << " " << IR_KW_OUTCAST << IR_PUN_LPAREN;
    for (size_t i = 0; i < func->returnTypes_.size(); ++i) {
        if (i > 0) {
            stream_ << IR_PUN_COMMA << " ";
        }
        PrintType(func->returnTypes_[i]);
    }
    stream_ << IR_PUN_RPAREN;
    auto attrs = GetFunctionAttrDict(func);
    if (func->funcType_ == FunctionType::OPAQUE && IsProFunction(func)) {
        // Opaque is the only role tensor and pypto_pro share; record the dialect there.
        attrs[IR_KW_TYPE] = std::string("pro");
    }
    PrintAttrDict(attrs);
    PrintBody(func->body_);
}

void IRTextDumper::VisitProgram(const ProgramPtr& program)
{
    std::string entryName;
    for (const auto& [name, func] : program->functions_) {
        if (func->entry_) {
            entryName = name;
            break;
        }
    }
    stream_ << IR_KW_PROGRAM;
    PrintAttr(IR_KW_ENTRY, entryName);
    if (!dumpTileAttrs_.empty()) {
        auto ambientTileShape = npu::tile_fwk::ConfigManagerNg::CurrentScope()->GenerateTileShape();
        for (const auto& [headerKey, extract] : kTileAttrs) {
            if (dumpTileAttrs_.count(headerKey) == 0) {
                continue;
            }
            auto tile = extract(ambientTileShape);
            if (tile.empty()) {
                continue;
            }
            PrintAttr(headerKey, std::any(std::move(tile)));
        }
    }
    stream_ << " " << IR_PUN_LBRACE << "\n";
    indent_++;
    // Program dumps declare the structs all functions reference; other dumps do not.
    for (const auto& name : StructDeclarationOrder(program->structTypes_)) {
        const auto& structType = program->structTypes_.at(name);
        stream_ << GetIndent() << IR_KW_STRUCT << IR_PUN_LT << structType->name_ << IR_PUN_GT;
        if (structType->is_external_) {
            stream_ << IR_PUN_SEMI << "\n\n";
            continue;
        }
        stream_ << " " << IR_PUN_LBRACE << "\n";
        for (const auto& field : structType->fields_) {
            stream_ << GetIndent() << "    " << TextDumpType(field.type) << " " << field.name << IR_PUN_SEMI << "\n";
        }
        stream_ << GetIndent() << IR_PUN_RBRACE << "\n\n";
    }
    bool first = true;
    for (const auto& [name, func] : program->functions_) {
        (void)name;
        if (!first) {
            stream_ << "\n";
        }
        first = false;
        VisitFunction(func);
    }
    indent_--;
    stream_ << "\n" << IR_PUN_RBRACE;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
std::string IRTextDumper::Dump(const IRNodePtr& node)
{
    IRTextDumper dumper;
    if (auto program = As<Program>(node)) {
        dumper.VisitProgram(program);
        const std::string& text = dumper.stream_.str();
        std::set<std::string> tileAttrs;
        for (const auto& entry : kTileAttrs) {
            if (text.find(std::string(entry.first) + "_shapes") != std::string::npos) {
                tileAttrs.insert(entry.first);
            }
        }
        if (!tileAttrs.empty()) {
            IRTextDumper withAmbientTile;
            withAmbientTile.dumpTileAttrs_ = tileAttrs;
            withAmbientTile.VisitProgram(program);
            return withAmbientTile.stream_.str();
        }
    } else if (auto func = As<Function>(node)) {
        dumper.VisitFunction(func);
    } else if (auto stmt = As<Stmt>(node)) {
        dumper.VisitStmt(stmt);
    } else if (auto expr = As<Expr>(node)) {
        dumper.VisitExpr(expr);
    } else {
        return "<unsupported>";
    }
    return dumper.stream_.str();
}

std::string IRTextDumper::DumpType(const TypePtr& type)
{
    IRTextDumper dumper;
    dumper.PrintType(type);
    return dumper.stream_.str();
}

std::string TextDump(const IRNodePtr& node) { return IRTextDumper::Dump(node); }
std::string TextDumpType(const TypePtr& type) { return IRTextDumper::DumpType(type); }

} // namespace ir
} // namespace pypto
