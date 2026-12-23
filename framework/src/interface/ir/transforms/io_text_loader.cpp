/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 * \file loader_text.cpp
 * \brief IR text loader (parser) implementation.
 *
 * Recursive-descent parser that reads the text grammar produced by
 * IRTextDumper and reconstructs IR nodes.
 */

#include "ir/transforms/io_text.h"

#include <algorithm>
#include <any>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/any_cast.h"
#include "core/common.h"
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
#include "ir/scalar_expr_ops.h"
#include "ir/span.h"
#include "ir/stmt.h"

#include "interface/tensor/irbuilder.h"
#include "interface/operation/operation.h"
#include "interface/program/tilefwk_program.h"
#include "interface/function/function.h"

#include "io_text_loader.h"
#include "io_text_loader_sema_checker.h"

namespace pypto {
namespace ir {

// ===========================================================================
// Tokenizer (regex-based)
// ===========================================================================
namespace {

/// Regex-based lexer.  Patterns are tried in priority order at the current
/// position using match_continuous, so the longest correct token always wins.
class IRTextLexer {
public:
    explicit IRTextLexer(const std::string& src) : src_(src)
    {
        using R = std::pair<IRTextLexerTokenKind, std::regex>;
        rules_ = {
            R{IRTextLexerTokenKind::TokString, std::regex(R"str("([^"\\\r\n]|\\["\\nrt0])*")str")},
            R{IRTextLexerTokenKind::TokVarName,
              std::regex(R"(%([A-Za-z0-9_][A-Za-z0-9_.]*)(@([A-Za-z0-9_][A-Za-z0-9_.]*))?)")},
            R{IRTextLexerTokenKind::TokAttrName, std::regex(R"(#[A-Za-z_][A-Za-z0-9_.]*)")},
            R{IRTextLexerTokenKind::TokV0OpMagic, std::regex(R"(!\d+)")},
            R{IRTextLexerTokenKind::TokFloat,
              std::regex(R"([-+]?(?:inf|nan)(?![A-Za-z0-9_.])|-?\d+\.\d+(?:[eE][+-]?\d+)?|-?\d+[eE][-+]?\d+)")},
            R{IRTextLexerTokenKind::TokInt, std::regex(R"(-?\d+)")},
            R{IRTextLexerTokenKind::TokIdent, std::regex(R"([A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*)")},
        };
        wsRe_ = std::regex(R"(\s+)");
    }

    std::optional<std::vector<IRTextLexerToken>> Tokenize()
    {
        std::vector<IRTextLexerToken> toks;
        auto it = src_.cbegin();
        const auto end = src_.cend();
        while (it != end) {
            // 1. Skip whitespace.
            std::smatch ws;
            if (std::regex_search(it, end, ws, wsRe_, std::regex_constants::match_continuous)) {
                it = ws[0].second;
                continue;
            }
            // 2. Try each token pattern in priority order.
            size_t startPos = static_cast<size_t>(it - src_.cbegin());
            bool matched = false;
            for (const auto& [kind, re] : rules_) {
                std::smatch m;
                if (std::regex_search(it, end, m, re, std::regex_constants::match_continuous)) {
                    size_t endPos = static_cast<size_t>(m[0].second - src_.cbegin());
                    toks.push_back(MakeToken(kind, m.str(), startPos, endPos));
                    it = m[0].second;
                    matched = true;
                    break;
                }
            }
            // 3. Try punctuation (single-char tokens).
            if (!matched) {
                IRTextLexerTokenKind punKind = ClassifyPunct(*it);
                if (punKind != IRTextLexerTokenKind::Invalid) {
                    std::string lexeme(1, *it);
                    size_t endPos = startPos + 1;
                    toks.push_back(IRTextLexerToken{punKind, lexeme, 0, 0.0, startPos, endPos});
                    ++it;
                    matched = true;
                }
            }
            if (!matched) {
                errorPos_ = startPos;
                return std::nullopt;
            }
        }
        toks.push_back(IRTextLexerToken{IRTextLexerTokenKind::Invalid, "", 0, 0.0, static_cast<size_t>(src_.size()),
                                        static_cast<size_t>(src_.size())});
        return toks;
    }

    size_t GetErrorPos() const { return errorPos_; }

private:
    const std::string& src_;
    std::vector<std::pair<IRTextLexerTokenKind, std::regex>> rules_;
    std::regex wsRe_;
    size_t errorPos_ = 0;

    static IRTextLexerTokenKind ClassifyKeyword(const std::string& s)
    {
        const auto& dict = IRTextGetLexerTokenDict();
        return dict.Count(s) ? dict.Find(s, IRTextLexerTokenKind::TokIdent) : IRTextLexerTokenKind::TokIdent;
    }

    static IRTextLexerTokenKind ClassifyPunct(char c)
    {
        std::string s(1, c);
        const auto& dict = IRTextGetLexerTokenDict();
        return dict.Count(s) ? dict.Find(s, IRTextLexerTokenKind::Invalid) : IRTextLexerTokenKind::Invalid;
    }

    static IRTextLexerToken MakeToken(IRTextLexerTokenKind kind, const std::string& lexeme, size_t begin, size_t end)
    {
        // Reclassify TokIdent as specific keyword if it matches.
        if (kind == IRTextLexerTokenKind::TokIdent) {
            kind = ClassifyKeyword(lexeme);
        }
        switch (kind) {
            case IRTextLexerTokenKind::TokV0OpMagic: {
                int64_t val = std::stoll(lexeme.substr(1));
                return IRTextLexerToken{kind, lexeme, val, 0.0, begin, end};
            }
            case IRTextLexerTokenKind::TokInt: {
                int64_t val = std::stoll(lexeme);
                return IRTextLexerToken{kind, lexeme, val, 0.0, begin, end};
            }
            case IRTextLexerTokenKind::TokFloat:
                return IRTextLexerToken{kind, lexeme, 0, std::strtod(lexeme.c_str(), nullptr), begin, end};
            case IRTextLexerTokenKind::TokVarName:
            case IRTextLexerTokenKind::TokAttrName:
                return IRTextLexerToken{kind, lexeme.substr(1), 0, 0.0, begin, end};
            default:
                return IRTextLexerToken{kind, lexeme, 0, 0.0, begin, end};
        }
    }
};

std::vector<std::pair<std::string, std::any>> AttrDictToList(const std::map<std::string, std::any>& attrDict)
{
    return {attrDict.begin(), attrDict.end()};
}

} // namespace

// ===========================================================================
// Parser
// ===========================================================================
bool IRTextParser::CheckToken(IRTextLexerTokenKind kind, bool consumeIfPass)
{
    bool result = Peek().kind == kind;
    if (result) {
        if (consumeIfPass) {
            ++cur_;
        }
    }
    return result;
}

std::nullptr_t IRTextParser::Error(const std::string& msg)
{
    errorMsg_ = msg;
    errorPos_ = Peek().begin;
    return nullptr;
}

IRNodePtr IRTextParser::ParseToken(IRTextLexerTokenKind kind)
{
    if (!CheckToken(kind, true)) {
        return Error("expected token '" + IRTextGetLexerTokenDict().Find(kind, std::string()) + "', got '" +
                     Peek().text + "'");
    }
    return success_;
}

void IRTextParser::SetValue(npu::tile_fwk::DataType& dst, const std::any& src)
{
    const auto& dtypeStr = AnyCast<std::string>(src);
    dst = GetTileFwkDataTypeDict().Find(dtypeStr, npu::tile_fwk::DT_INT64);
}

void IRTextParser::SetValue(std::vector<int64_t>& dst, const std::any& src)
{
    const auto& list = std::any_cast<const std::vector<std::any>&>(src);
    for (const auto& elem : list) {
        dst.push_back(AnyCast<int64_t>(elem));
    }
}

void IRTextParser::SetValue(std::vector<npu::tile_fwk::SymbolicScalar>& dst, const std::any& src)
{
    const auto& list = std::any_cast<const std::vector<std::any>&>(src);
    for (const auto& elem : list) {
        if (elem.type() == typeid(int64_t)) {
            dst.emplace_back(static_cast<int64_t>(AnyCast<int64_t>(elem)));
        } else if (elem.type() == typeid(std::string)) {
            dst.emplace_back(AnyCast<std::string>(elem));
        } else if (elem.type() == typeid(ExprPtr)) {
            auto expr = AnyCast<ExprPtr>(elem);
            dst.emplace_back(
                std::dynamic_pointer_cast<npu::tile_fwk::RawSymbolicScalar>(std::const_pointer_cast<ir::Expr>(expr)));
        } else {
            Error("unsupported symbolic scalar attr element type");
            return;
        }
    }
}

IRTextParser::IRTextParser(const std::string& text)
{
    success_ = std::make_shared<IRTextParserSuccess>();
    IRTextLexer lexer(text);
    auto result = lexer.Tokenize();
    if (result) {
        tokens_ = std::move(*result);
    } else {
        tokens_.push_back(IRTextLexerToken{IRTextLexerTokenKind::Invalid, "", 0, 0.0, 0, 0});
        errorMsg_ = "lex error at byte offset " + std::to_string(lexer.GetErrorPos());
        errorPos_ = lexer.GetErrorPos();
    }
}

IRTextParserStringPtr IRTextParser::ParseIdent()
{
    if (!IsIdentOrKw(Peek().kind)) {
        return Error("expected identifier, got '" + Peek().text + "'");
    }
    auto result = std::make_shared<IRTextParserData<std::string>>();
    result->data = tokens_[cur_++].text;
    return result;
}

IRTextParserStringPtr IRTextParser::ParseVarName()
{
    if (!CheckVarName()) {
        return Error("expected variable name, got '" + Peek().text + "'");
    }
    auto result = std::make_shared<IRTextParserData<std::string>>();
    result->data = tokens_[cur_++].text;
    return result;
}

IRTextParserDataPtr<int64_t> IRTextParser::ParseOpMagic()
{
    if (Peek().kind != IRTextLexerTokenKind::TokV0OpMagic) {
        return Error("expected opmagic, got '" + Peek().text + "'");
    }
    auto result = std::make_shared<IRTextParserData<int64_t>>();
    result->data = Peek().intVal;
    ++cur_;
    return result;
}

IRTextParserDataPtr<DataType> IRTextParser::ParseDType()
{
    if (!IsIdentOrKw(Peek().kind)) {
        return Error("expected dtype, got '" + Peek().text + "'");
    }
    const std::string& s = Peek().text;
    auto result = std::make_shared<IRTextParserData<DataType>>();
    if (!DataType::TryFromCTypeString(s, result->data)) {
        return Error("unknown C-type string: " + s);
    }
    ++cur_;
    return result;
}

IRTextParserExprListPtr IRTextParser::ParseExprList(IRTextLexerTokenKind split, IRTextLexerTokenKind stop)
{
    auto result = std::make_shared<IRTextParserData<std::vector<ExprPtr>>>();
    if (!CheckToken(stop)) {
        do {
            MUST_VALID(expr, ParseExpr());
            result->data.push_back(expr);
        } while (CheckToken(split, true));
    }
    return result;
}

VarPtr IRTextParser::ParseIterArgVar(const TypePtr& type, const std::string& name)
{
    if (As<LogicalTensorType>(type)) {
        // Tensor iter-arg: its var_def carries dtype/shape/offset, so the tensor is already in use.
        return ParseLogicalTensorVar(name);
    }
    auto var = std::make_shared<Var>(name, type, Span::Unknown());
    symtab_[name] = var;
    return var;
}

IRTextParserIterArgListPtr IRTextParser::ParseIterArgs()
{
    auto result = std::make_shared<IRTextParserData<std::vector<IterArgPtr>>>();
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwIter));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLBrace));
    while (!CheckToken(IRTextLexerTokenKind::PunRBrace)) {
        MUST_VALID(type, ParseType());
        MUST_VALID(name, ParseVarName());
        MUST_VALID(iterVar, ParseIterArgVar(type, name->data));
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunEq));
        MUST_VALID(initVal, ParseExpr());
        MUST_VALID(attrDict, ParseAttrDict());
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunSemi));
        auto ia = std::make_shared<IterArg>(iterVar, initVal, AttrDictToList(attrDict->data));
        result->data.push_back(ia);
    }
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRBrace));
    return result;
}

// ---- Var definition:  type %name->data ----
VarPtr IRTextParser::ParseVarDef()
{
    MUST_VALID(type, ParseType());
    MUST_VALID(name, ParseVarName());
    std::string varName = name->data;
    if (As<LogicalTensorType>(type)) {
        // LogicalTensor var_def carries dtype/shape/offset/dynvalidshape/dynvalidoffset attrs
        return ParseLogicalTensorVar(varName);
    }
    // Non-tensor vars keep no attrs; consume the attr dict (if any) for format tolerance
    MUST_VALID(attrDict, ParseAttrDict());
    auto newVar = std::make_shared<Var>(name->data, type, Span::Unknown());
    symtab_[name->data] = newVar;
    return newVar;
}

// v0_logical_tensor %name #shape(..) #offset(..) #dynvalidshape(..) #dynvalidoffset(..)
// Attrs are parsed generically via ParseAttrDict and applied by
// SetTensorAttrDict (io_text_loader_attr.cpp).
VarPtr IRTextParser::ParseLogicalTensorVar(const std::string& varName)
{
    auto atPos = varName.find('@');
    int rawmagic = std::stoi(varName.substr(atPos + 1));
    std::string name = varName.substr(0, atPos);

    MUST_VALID(attrDict, ParseAttrDict());

    // `%name@rawmagic`: reuse the shared RawTensor so multiple logical views of one buffer stay consistent.
    const auto bindRawTensor = [this](int magic, const npu::tile_fwk::LogicalTensorPtr& tensor) {
        if (magic < 0) {
            return false;
        }
        auto rawIt = rawByMagic_.find(magic);
        if (rawIt != rawByMagic_.end()) {
            tensor->tensor = rawIt->second;
            return true;
        }
        rawByMagic_.emplace(magic, tensor->tensor);
        if (tensor->tensor->memoryId == tensor->tensor->rawmagic) {
            tensor->tensor->memoryId = magic;
        }
        tensor->tensor->rawmagic = magic;
        return false;
    };

    // Same name + rawmagic (e.g. ASSEMBLE into an input): reuse it instead of cloning a suffix.
    auto existing = symtab_.find(name);
    if (existing != symtab_.end()) {
        auto oldTensor = std::dynamic_pointer_cast<const npu::tile_fwk::LogicalTensor>(existing->second);
        if (rawmagic >= 0 && oldTensor && oldTensor->tensor && oldTensor->tensor->rawmagic == rawmagic) {
            return oldTensor;
        }
    }

    npu::tile_fwk::IRBuilder builder;
    npu::tile_fwk::LogicalTensorPtr tensor = builder.CreateTensorVar(npu::tile_fwk::DT_INT64, {},
                                                                     npu::tile_fwk::TileOpFormat::TILEOP_ND, name);
    const bool reusedRaw = bindRawTensor(rawmagic, tensor);
    const bool autoName = !name.empty() && std::all_of(name.begin(), name.end(), [](char c) {
        return std::isdigit(static_cast<unsigned char>(c)) != 0 || c == '_';
    });
    if (autoName && !reusedRaw) {
        tensor->tensor->SetSymbol("");
    }
    VarPtr var = tensor;
    if (!SetTensorAttrDict(var, attrDict->data)) {
        return nullptr;
    }
    symtab_[name] = var;
    return var;
}

// ---- Shape parsing:  dim0 x dim1 x ... ----
IRTextParserExprListPtr IRTextParser::ParseShape()
{
    auto result = std::make_shared<IRTextParserData<std::vector<ExprPtr>>>();
    MUST_VALID(dim, ParseExpr());
    result->data.push_back(dim);
    while (CheckToken(IRTextLexerTokenKind::KwDim)) {
        ++cur_; // consume 'x'
        MUST_VALID(dim2, ParseExpr());
        result->data.push_back(dim2);
    }
    return result;
}

ExprPtr IRTextParser::MakeUnary(const std::string& opName, const ExprPtr& operand, const TypePtr& type)
{
    DataType dt = DataType::INT64;
    if (auto scalarType = std::dynamic_pointer_cast<const ScalarType>(type)) {
        dt = scalarType->dtype_;
    }
    auto result = MakeUnaryOp(opName, operand, dt);
    if (!result) {
        return Error("Unknown unary op: " + opName);
    }
    return result;
}

ExprPtr IRTextParser::MakeBinary(const std::string& opName, const ExprPtr& left, const ExprPtr& right)
{
    auto result = MakeBinaryOp(opName, left, right);
    if (!result) {
        return Error("Unknown binary op: " + opName);
    }
    return result;
}

// ---- Type parsing ----
// ---- Type parsing (per-branch, dispatched by token) ----
TypePtr IRTextParser::ParseTypeUnknown()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwUnknown));
    return GetUnknownType();
}

TypePtr IRTextParser::ParseTypeToken()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwToken));
    TokenKind kind = TokenKind::NORMAL;
    if (CheckToken(IRTextLexerTokenKind::PunLt, false)) {
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLt));
        kind = GetTokenKindDict().Find(tokens_[cur_++].text, TokenKind::NORMAL);
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunGt));
    }
    return GetTokenType(kind);
}

TypePtr IRTextParser::ParseTypeNone()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwNone));
    return GetNoneType();
}

TypePtr IRTextParser::ParseTypeLogicalTensor()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwV0LogicalTensor));
    return GetLogicalTensorType();
}

TypePtr IRTextParser::ParseTypePtr()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwPtr));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLt));
    MUST_VALID(elemType, ParseType());
    MemorySpace space = MemorySpace::DDR;
    if (Peek().kind == IRTextLexerTokenKind::PunComma) {
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
        MUST_VALID(spaceStr, ParseIdent());
        space = StringToMemorySpace(spaceStr->data);
    }
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunGt));
    return std::make_shared<PtrType>(elemType, space);
}

TypePtr IRTextParser::ParseTypeSimtGroup()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwSimtGroup));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLt));
    const auto kind = Peek().intVal;
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::TokInt));
    if (kind < static_cast<int64_t>(SimtGroupKind::ThreadBlock) ||
        kind > static_cast<int64_t>(SimtGroupKind::GridGroup)) {
        return Error("Invalid SIMT group kind: " + std::to_string(kind));
    }
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunGt));
    return std::make_shared<SimtGroupType>(static_cast<SimtGroupKind>(kind));
}

TypePtr IRTextParser::ParseTypeTuple()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwTuple));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLt));
    std::vector<TypePtr> types;
    if (!CheckToken(IRTextLexerTokenKind::PunGt)) {
        do {
            MUST_VALID(t, ParseType());
            types.push_back(t);
        } while (CheckToken(IRTextLexerTokenKind::PunComma, true));
    }
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunGt));
    return std::make_shared<TupleType>(types);
}

TypePtr IRTextParser::ParseTypeArray()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwArray));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLt));
    MUST_VALID(elementType, ParseType());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
    const auto length = Peek().intVal;
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::TokInt));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunGt));
    if (length <= 0) {
        return Error("ArrayType length must be positive");
    }
    return std::make_shared<ArrayType>(elementType, length);
}

TypePtr IRTextParser::ParseTypeStruct()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwStruct));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLt));
    MUST_VALID(name, ParseIdent());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunGt));
    // `struct<Name>`: reference to a declaration emitted before the functions.
    auto it = structTypes_.find(name->data);
    if (it == structTypes_.end()) {
        return Error("Unknown struct type: " + name->data);
    }
    return it->second;
}

TypePtr IRTextParser::ParseTypeTensor()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwTensor));
    return ParseTensorType();
}

TypePtr IRTextParser::ParseTypeTile()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwTile));
    return ParseTileType();
}

TypePtr IRTextParser::ParseTypeScalar()
{
    MUST_VALID(dt, ParseDType());
    return std::make_shared<ScalarType>(dt->data);
}

TypePtr IRTextParser::ParseTypeMutexTile()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwMutexTile));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLt));
    MUST_VALID(tile, ParseTypeTile());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
    MUST_VALID(count, ParseExprInt());
    auto value = As<ConstInt>(count)->value_;
    if (value < 0 || static_cast<uint64_t>(value) > UINT32_MAX)
        return nullptr;
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunGt));
    return std::make_shared<MutexTileType>(*As<TileType>(tile), static_cast<uint32_t>(value));
}

TypePtr IRTextParser::ParseTypeReg()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwReg));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLt));
    RegKind kind;
    if (CheckToken(IRTextLexerTokenKind::KwVecReg, true)) {
        kind = RegKind::VecReg;
    } else if (CheckToken(IRTextLexerTokenKind::KwPredReg, true)) {
        kind = RegKind::PredReg;
    } else if (CheckToken(IRTextLexerTokenKind::KwAddrReg, true)) {
        kind = RegKind::AddrReg;
    } else if (CheckToken(IRTextLexerTokenKind::KwUnalignReg, true)) {
        kind = RegKind::UnalignReg;
    } else {
        return nullptr;
    }
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
    MUST_VALID(dt, ParseDType());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunGt));
    return std::make_shared<RegType>(kind, dt->data);
}

namespace {
bool IsDefaultStride(const std::vector<ExprPtr>& stride)
{
    constexpr int64_t kDefaultStrideSentinel = -2;
    if (stride.empty()) {
        return false;
    }
    for (const auto& dim : stride) {
        auto constant = As<ConstInt>(dim);
        if (constant == nullptr || constant->value_ != kDefaultStrideSentinel) {
            return false;
        }
    }
    return true;
}

} // namespace

IRTextParserExprListPtr IRTextParser::ParseStride()
{
    MUST_VALID(stride, ParseShape());
    if (IsDefaultStride(stride->data)) {
        stride->data.clear();
    }
    return stride;
}

IRTextParserOptionalTensorViewPtr IRTextParser::ParserTensorTypeTensorView()
{
    // tensor_view<stride, layout[, ptr]> or tensor_view<>
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwTensorView));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLt));

    std::optional<TensorView> tensorView;
    if (!CheckToken(IRTextLexerTokenKind::PunGt)) {
        MUST_VALID(stride, ParseStride());
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
        MUST_VALID(layoutStr, ParseIdent());
        Layout layout = GetLayoutDict().Find(layoutStr->data, Layout::ND);
        if (CheckToken(IRTextLexerTokenKind::PunComma, true)) {
            MUST_VALID(ptrExpr, ParseExprOrTensorViewPtrVar());
            tensorView = TensorView(stride->data, layout, ptrExpr);
        } else {
            tensorView = TensorView(stride->data, layout);
        }
    }

    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunGt));
    return std::make_shared<IRTextParserOptionalTensorViewPtr::element_type>(tensorView);
}

// ---- Type-specific parsers ----
TypePtr IRTextParser::ParseTensorType()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLt));
    MUST_VALID(shape, ParseShape());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
    MUST_VALID(dtype, ParseDType());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
    MUST_VALID(tensorView, ParserTensorTypeTensorView());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunGt));
    return std::make_shared<TensorType>(shape->data, dtype->data, std::nullopt, tensorView->data);
}

IRTextParserOptionalTileViewPtr IRTextParser::ParseTileTypeTileView()
{
    // tile_view<...> or tile_view<>
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwTileView));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLt));

    std::optional<TileView> tileView;
    if (!CheckToken(IRTextLexerTokenKind::PunGt)) {
        MUST_VALID(validShape, ParseShape());
        tileView = TileView(validShape->data);
    }

    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunGt));
    return std::make_shared<IRTextParserOptionalTileViewPtr::element_type>(tileView);
}

IRTextParserOptionalHardwareInfoPtr IRTextParser::ParseTileTypeHardwareInfo()
{
    // hw_info<...> or hw_info<>
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwHwInfo));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLt));

    std::optional<HardwareInfo> hwInfo;
    if (!CheckToken(IRTextLexerTokenKind::PunGt)) {
        MUST_VALID(blayoutStr, ParseIdent());
        TileLayout blayout = GetTileLayoutDict().Find(blayoutStr->data, TileLayout::row_major);
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
        MUST_VALID(slayoutStr, ParseIdent());
        TileLayout slayout = GetTileLayoutDict().Find(slayoutStr->data, TileLayout::none_box);
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
        uint64_t fractal = HardwareInfo::kDefaultFractal;
        if (Peek().kind == IRTextLexerTokenKind::TokInt) {
            fractal = static_cast<uint64_t>(tokens_[cur_].intVal);
            ++cur_;
        }
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
        MUST_VALID(padStr, ParseIdent());
        TilePad pad = GetTilePadDict().Find(padStr->data, TilePad::null);
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
        MUST_VALID(compactStr, ParseIdent());
        CompactMode compact = GetCompactModeDict().Find(compactStr->data, CompactMode::null);
        // Optional 6th field: conv data layout (dumped only for conv tiles; absent in older text).
        int convLayout = -1;
        int64_t strideH = 1;
        int64_t strideW = 1;
        if (CheckToken(IRTextLexerTokenKind::PunComma) && PeekAt(1).kind != IRTextLexerTokenKind::TokInt) {
            MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
            MUST_VALID(convLayoutStr, ParseIdent());
            // The field's domain is exactly the conv layouts: an unknown name must not fall
            // back to a default (every dict value is a valid Layout ordinal >= 0), and
            // a known-but-non-conv name must not become a conv tile either -- either would
            // make the tile carry a layout the dumper never writes.
            if (!GetLayoutDict().Count(convLayoutStr->data)) {
                return Error("unknown conv layout: " + convLayoutStr->data);
            }
            convLayout = static_cast<int>(GetLayoutDict().Find(convLayoutStr->data, Layout::ND));
            switch (static_cast<Layout>(convLayout)) {
                case Layout::NC1HWC0:
                case Layout::NDC1HWC0:
                case Layout::NC1HW1HW0C0:
                case Layout::NDC1HW1HW0C0:
                case Layout::FRACTAL_Z:
                case Layout::FRACTAL_Z_3D:
                    break;
                default:
                    return Error("not a conv layout: " + convLayoutStr->data);
            }
        }
        if (CheckToken(IRTextLexerTokenKind::PunComma)) {
            MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
            strideH = Peek().intVal;
            MUST_MATCH(ParseToken(IRTextLexerTokenKind::TokInt));
            MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
            strideW = Peek().intVal;
            MUST_MATCH(ParseToken(IRTextLexerTokenKind::TokInt));
            if (strideH < 1 || strideH > 255 || strideW < 1 || strideW > 255) {
                return Error("HardwareInfo stride_h and stride_w must be in [1, 255]");
            }
        }
        hwInfo = HardwareInfo(blayout, slayout, fractal, pad, compact, convLayout, static_cast<uint32_t>(strideH),
                              static_cast<uint32_t>(strideW));
    }
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunGt));
    return std::make_shared<IRTextParserOptionalHardwareInfoPtr::element_type>(hwInfo);
}

TypePtr IRTextParser::ParseTileType()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLt));
    MUST_VALID(shape, ParseShape());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
    MUST_VALID(dtype, ParseDType());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
    MUST_VALID(tileView, ParseTileTypeTileView());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
    MUST_VALID(hwInfo, ParseTileTypeHardwareInfo());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunGt));
    return std::make_shared<TileType>(shape->data, dtype->data, std::nullopt, tileView->data, hwInfo->data);
}

TypePtr IRTextParser::ParseType()
{
    using ParseTypeFn = TypePtr (IRTextParser::*)();
    if (IsDTypeKw(Peek().kind)) {
        return ParseTypeScalar();
    }
    static const std::unordered_map<IRTextLexerTokenKind, ParseTypeFn> dispatch = {
        {IRTextLexerTokenKind::KwUnknown, &IRTextParser::ParseTypeUnknown},
        {IRTextLexerTokenKind::KwToken, &IRTextParser::ParseTypeToken},
        {IRTextLexerTokenKind::KwNone, &IRTextParser::ParseTypeNone},
        {IRTextLexerTokenKind::KwV0LogicalTensor, &IRTextParser::ParseTypeLogicalTensor},
        {IRTextLexerTokenKind::KwPtr, &IRTextParser::ParseTypePtr},
        {IRTextLexerTokenKind::KwSimtGroup, &IRTextParser::ParseTypeSimtGroup},
        {IRTextLexerTokenKind::KwTuple, &IRTextParser::ParseTypeTuple},
        {IRTextLexerTokenKind::KwArray, &IRTextParser::ParseTypeArray},
        {IRTextLexerTokenKind::KwStruct, &IRTextParser::ParseTypeStruct},
        {IRTextLexerTokenKind::KwTensor, &IRTextParser::ParseTypeTensor},
        {IRTextLexerTokenKind::KwTile, &IRTextParser::ParseTypeTile},
        {IRTextLexerTokenKind::KwMutexTile, &IRTextParser::ParseTypeMutexTile},
        {IRTextLexerTokenKind::KwReg, &IRTextParser::ParseTypeReg},
        {IRTextLexerTokenKind::TokIdent, &IRTextParser::ParseTypeScalar},
    };
    auto it = dispatch.find(Peek().kind);
    if (it != dispatch.end()) {
        return (this->*(it->second))();
    }
    return Error("expected type");
}

// ---- Expression parsing (per-branch, dispatched by token) ----
ExprPtr IRTextParser::ParseExprVarName()
{
    std::string name = Peek().text;
    if (Peek().kind != IRTextLexerTokenKind::TokVarName) {
        return Error("expected variable name, got '" + name + "'");
    }
    ++cur_;
    // strip '@rawmagic' suffix for symbol table lookup
    auto atPos = name.find('@');
    if (atPos != std::string::npos) {
        name = name.substr(0, atPos);
    }
    auto it = symtab_.find(name);
    if (it != symtab_.end()) {
        return it->second;
    }
    // `%none` has no var_def; materialize the None sentinel on demand.
    if (name == "none") {
        return std::make_shared<Var>("none", GetNoneType(), Span::Unknown());
    }
    // A dynamic shape dimension is declared by the pypto_pro signature; the def-use check runs once it is parsed.
    if (IsPro()) {
        auto var = std::make_shared<Var>(name, std::make_shared<ScalarType>(DataType::INT64), Span::Unknown());
        symtab_[name] = var;
        return var;
    }
    return Error("Unknown var name: " + name);
}

ExprPtr IRTextParser::ParseExprOrTensorViewPtrVar()
{
    if (Peek().kind == IRTextLexerTokenKind::TokVarName) {
        const std::string& name = Peek().text;
        if (name != IR_KW_NONE && symtab_.find(name) == symtab_.end()) {
            ++cur_;
            return npu::tile_fwk::SymbolicScalar(name).AsExpr();
        }
    }
    return ParseExpr();
}

ExprPtr IRTextParser::ParseExprInt()
{
    auto val = Peek().intVal;
    ++cur_;
    // Codegen re-reads this as SymbolicScalar; keep the RawSymbolic node type.
    return npu::tile_fwk::SymbolicScalar(val).AsExpr();
}

ExprPtr IRTextParser::ParseExprFloat()
{
    auto val = Peek().floatVal;
    ++cur_;
    auto dtype = IsPro() ? DataType::FP32 : DataType::FP64;
    return std::make_shared<ConstFloat>(val, dtype, Span::Unknown());
}

ExprPtr IRTextParser::ParseExprTrue()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwTrue));
    return std::make_shared<ConstBool>(true, Span::Unknown());
}

ExprPtr IRTextParser::ParseExprFalse()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwFalse));
    return std::make_shared<ConstBool>(false, Span::Unknown());
}

ExprPtr IRTextParser::ParseExprInvalid()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwInvalid));
    return std::make_shared<InvalidExpr>(Span::Unknown());
}

ExprPtr IRTextParser::ParseExprTuple()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwTuple));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLParen));
    MUST_VALID(elts, ParseExprList(IRTextLexerTokenKind::PunComma, IRTextLexerTokenKind::PunRParen));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRParen));
    return std::make_shared<MakeTuple>(elts->data, Span::Unknown());
}

ExprPtr IRTextParser::ParseExprGetItem()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwGetItem));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLParen));
    MUST_VALID(value, ParseExpr());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
    MUST_VALID(slice, ParseExpr());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRParen));
    return std::make_shared<GetItemExpr>(value, slice, Span::Unknown());
}

ExprPtr IRTextParser::ParseExprMemref()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwMemref));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLParen));
    MUST_VALID(spaceStr, ParseIdent());
    MemorySpace space = StringToMemorySpace(spaceStr->data);
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
    MUST_VALID(addr, ParseExpr());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
    uint64_t size = 0;
    if (Peek().kind == IRTextLexerTokenKind::TokInt) {
        size = static_cast<uint64_t>(tokens_[cur_++].intVal);
    }
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRParen));
    return std::make_shared<MemRef>(space, addr, size, Span::Unknown());
}

ExprPtr IRTextParser::ParseExprScalarExpr()
{
    using npu::tile_fwk::RawSymbolicExpression;
    using npu::tile_fwk::RawSymbolicImmediate;
    using npu::tile_fwk::RawSymbolicScalar;
    using npu::tile_fwk::SymbolicOpcode;

    // Entry token is a scalarv0_op keyword: v0add, v0call, ...
    if (Peek().kind < IRTextLexerTokenKind::KwV0ScalarBegin || Peek().kind > IRTextLexerTokenKind::KwV0ScalarEnd) {
        return Error("expected scalarv0_op, got '" + Peek().text + "'");
    }
    auto opcode = GetSymbolicOpcodeDict().Find(Peek().text, SymbolicOpcode::T_MOP_CALL);
    ++cur_; // consume scalarv0_op keyword token
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLParen));
    std::vector<std::shared_ptr<RawSymbolicScalar>> operands;
    if (!CheckToken(IRTextLexerTokenKind::PunRParen)) {
        do {
            if (Peek().kind == IRTextLexerTokenKind::TokInt) {
                operands.push_back(std::make_shared<RawSymbolicImmediate>(tokens_[cur_++].intVal));
            } else if (Peek().kind == IRTextLexerTokenKind::TokIdent) {
                MUST_VALID(ident, ParseIdent());
                operands.push_back(std::make_shared<npu::tile_fwk::RawSymbolicSymbol>(ident->data));
            } else if (Peek().kind >= IRTextLexerTokenKind::KwV0ScalarBegin &&
                       Peek().kind <= IRTextLexerTokenKind::KwV0ScalarEnd) {
                MUST_VALID(sub, ParseExprScalarExpr());
                operands.push_back(std::const_pointer_cast<RawSymbolicScalar>(
                    std::dynamic_pointer_cast<const RawSymbolicScalar>(sub)));
            } else {
                return Error("unexpected token in scalar_expr arg: '" + Peek().text + "'");
            }
        } while (CheckToken(IRTextLexerTokenKind::PunComma, true));
    }
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRParen));
    auto expr = std::make_shared<RawSymbolicExpression>(opcode, operands);
    return std::dynamic_pointer_cast<const Expr>(expr);
}

namespace {

std::any ConvertListToTypedVector(const std::any& value)
{
    if (value.type() != typeid(std::vector<std::any>)) {
        return value;
    }
    const auto& list = std::any_cast<const std::vector<std::any>&>(value);
    std::vector<int64_t> ints;
    std::vector<std::string> strings;
    for (const auto& element : list) {
        if (element.type() == typeid(int64_t)) {
            ints.push_back(std::any_cast<int64_t>(element));
        }
        if (element.type() == typeid(std::string)) {
            strings.push_back(std::any_cast<std::string>(element));
        }
    }
    if (list.empty() || ints.size() == list.size()) {
        return std::any(std::move(ints));
    }
    if (strings.size() == list.size()) {
        return std::any(std::move(strings));
    }
    return value;
}

std::any ConvertKwargValue(const std::string& key, IRTextLexerTokenKind kind, const std::any& value)
{
    if (value.type() == typeid(std::vector<std::any>)) {
        return ConvertListToTypedVector(value);
    }
    if (kind == IRTextLexerTokenKind::TokString || IsIdentifierKwarg(key)) {
        return value;
    }
    if (value.type() == typeid(std::string)) {
        const auto& text = std::any_cast<const std::string&>(value);
        DataType dtype;
        if (DataType::TryFromCTypeString(text, dtype)) {
            return std::any(dtype);
        }
        static const std::set<std::string> kMemorySpaces = {
            "DDR", "Vec", "Mat", "Left", "Right", "Scaling", "Acc", "Bias", "ScaleLeft", "ScaleRight", "Local"};
        if (kMemorySpaces.count(text) != 0) {
            return std::any(StringToMemorySpace(text));
        }
    }
    return value;
}

} // namespace

ExprPtr IRTextParser::ParseExprCall()
{
    std::string name = Peek().text;
    MUST_VALID(ident, ParseIdent());
    if (!CheckToken(IRTextLexerTokenKind::PunLParen)) {
        return Error("unexpected identifier: " + name);
    }
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLParen));
    std::vector<ExprPtr> args;
    std::vector<std::pair<std::string, std::any>> kwargs;
    if (!CheckToken(IRTextLexerTokenKind::PunRParen)) {
        do {
            if (IsIdentOrKw(Peek().kind) && PeekAt(1).kind == IRTextLexerTokenKind::PunEq) {
                MUST_VALID(key, ParseIdent());
                MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunEq));
                auto valKind = Peek().kind;
                MUST_VALID(val, ParseAttrValueRaw());
                kwargs.emplace_back(key->data, ConvertKwargValue(key->data, valKind, val->data));
            } else {
                MUST_VALID(arg, ParseExpr());
                args.push_back(arg);
            }
        } while (CheckToken(IRTextLexerTokenKind::PunComma, true));
    }
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRParen));
    return std::make_shared<Call>(name, args, kwargs, Span::Unknown());
}

ExprPtr IRTextParser::ParseExprParen()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLParen));
    const IRTextLexerToken& first = Peek();

    // Determine if this is unary: first token is an TokIdent that is a known unary op
    if (IsIdentOrKw(first.kind) && IsUnaryOpName(first.text)) {
        std::string opName = first.text;
        ++cur_;
        DataType castDtype = DataType::INT64;
        if (opName == IR_KW_SCALAR_UOP_CAST) {
            MUST_VALID(castDt, ParseDType());
            castDtype = castDt->data;
        }
        MUST_VALID(operand, ParseExpr());
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRParen));
        auto scalarType = std::make_shared<ScalarType>(castDtype);
        return MakeUnary(opName, operand, scalarType);
    } else {
        // Binary: expr op expr
        MUST_VALID(left, ParseExpr());
        MUST_VALID(op, ParseIdent());
        MUST_VALID(right, ParseExpr());
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRParen));
        return MakeBinary(op->data, left, right);
    }
}

ExprPtr IRTextParser::ParseExpr()
{
    using ParseExprFn = ExprPtr (IRTextParser::*)();
    static const std::unordered_map<IRTextLexerTokenKind, ParseExprFn> dispatch = {
        {IRTextLexerTokenKind::TokVarName, &IRTextParser::ParseExprVarName},
        {IRTextLexerTokenKind::TokInt, &IRTextParser::ParseExprInt},
        {IRTextLexerTokenKind::TokFloat, &IRTextParser::ParseExprFloat},
        {IRTextLexerTokenKind::TokString, &IRTextParser::ParseExprString},
        {IRTextLexerTokenKind::PunLParen, &IRTextParser::ParseExprParen},
        {IRTextLexerTokenKind::KwTrue, &IRTextParser::ParseExprTrue},
        {IRTextLexerTokenKind::KwFalse, &IRTextParser::ParseExprFalse},
        {IRTextLexerTokenKind::KwInvalid, &IRTextParser::ParseExprInvalid},
        {IRTextLexerTokenKind::KwTuple, &IRTextParser::ParseExprTuple},
        {IRTextLexerTokenKind::KwGetItem, &IRTextParser::ParseExprGetItem},
        {IRTextLexerTokenKind::KwMemref, &IRTextParser::ParseExprMemref},
        {IRTextLexerTokenKind::KwV0ScalarUOpPos, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarUOpNeg, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarUOpNot, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarBOpAdd, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarBOpSub, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarBOpMul, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarBOpDiv, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarBOpMod, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarBOpEq, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarBOpNe, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarBOpLt, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarBOpLe, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarBOpGt, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarBOpGe, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarMOpCall, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarMOpMin, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarMOpMax, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarMOpAnd, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::KwV0ScalarMOpOr, &IRTextParser::ParseExprScalarExpr},
        {IRTextLexerTokenKind::TokIdent, &IRTextParser::ParseExprCall},
    };
    auto it = dispatch.find(Peek().kind);
    if (it != dispatch.end()) {
        return (this->*(it->second))();
    }
    return Error("unexpected token in expression: '" + Peek().text + "'");
}

// ---- Statement parsing ----
IRTextParserVarDefListPtr IRTextParser::ParseVarDefList(IRTextLexerTokenKind split, IRTextLexerTokenKind stop)
{
    VarDefList varDefList;
    if (!CheckToken(stop)) {
        do {
            MUST_VALID(varDef, ParseVarDef());
            if (std::dynamic_pointer_cast<const TokenType>(varDef->GetType())) {
                varDefList.tokenList.push_back(varDef);
            } else {
                varDefList.valueList.push_back(varDef);
            }
        } while (CheckToken(split, true));
    }
    return std::make_shared<IRTextParserVarDefListPtr::element_type>(varDefList);
}

StmtPtr IRTextParser::ParseStmtSeq(const VarDefList&)
{
    // Reads statements until '}' or end
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLBrace));
    std::vector<StmtPtr> stmts;
    while (!CheckToken(IRTextLexerTokenKind::PunRBrace) && Peek().kind != IRTextLexerTokenKind::Invalid) {
        MUST_VALID(stmt, ParseStmt());
        stmts.push_back(stmt);
    }
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRBrace));
    return std::make_shared<SeqStmts>(stmts, Span::Unknown());
}

// ---- Individual statement parsers ----
StmtPtr IRTextParser::ParseStmtYield(const VarDefList&)
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwYield));
    MUST_VALID(attrDict, ParseAttrDict());
    MUST_VALID(values, ParseExprList(IRTextLexerTokenKind::PunComma, IRTextLexerTokenKind::PunSemi));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunSemi));
    return std::make_shared<YieldStmt>(values->data, Span::Unknown(), AttrDictToList(attrDict->data));
}

StmtPtr IRTextParser::ParseStmtReturn(const VarDefList&)
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwReturn));
    MUST_VALID(attrDict, ParseAttrDict());
    MUST_VALID(values, ParseExprList(IRTextLexerTokenKind::PunComma, IRTextLexerTokenKind::PunSemi));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunSemi));
    return std::make_shared<ReturnStmt>(values->data, Span::Unknown(), AttrDictToList(attrDict->data));
}

StmtPtr IRTextParser::ParseStmtIf(const VarDefList& defVarList)
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwIf));
    MUST_VALID(attrDict, ParseAttrDict());
    MUST_VALID(cond, ParseExpr());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwThen));
    MUST_VALID(thenBody, ParseStmtSeq());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwElse));
    MUST_VALID(elseBody, ParseStmtSeq());
    return std::make_shared<IfStmt>(cond, thenBody, elseBody, defVarList.GetVarDefList(), Span::Unknown(),
                                    AttrDictToList(attrDict->data));
}

StmtPtr IRTextParser::ParseStmtFor(const VarDefList& defVarList)
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwFor));
    // for %loopVar inrange start, stop, step [iter (...)] {body}
    MUST_VALID(loopVarName, ParseVarName());
    // A direct run uses RawSymbolicSymbol here; a plain Var would be reinterpreted as one.
    auto loopVar = std::make_shared<npu::tile_fwk::RawSymbolicSymbol>(loopVarName->data);
    symtab_[loopVarName->data] = loopVar;
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwInrange));
    MUST_VALID(start, ParseExpr());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
    MUST_VALID(stop, ParseExpr());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunComma));
    MUST_VALID(step, ParseExpr());
    MUST_VALID(iterArgs, ParseIterArgs());
    MUST_VALID(attrDict, ParseAttrDict());
    MUST_VALID(body, ParseStmtSeq());
    std::vector<std::pair<std::string, std::any>> attrs;
    if (!FillForStmtAttrs(attrDict->data, attrs)) {
        return nullptr;
    }
    auto asScalar = [](const ExprPtr& e) -> ExprPtr {
        if (e == nullptr || std::dynamic_pointer_cast<const npu::tile_fwk::RawSymbolicScalar>(e) != nullptr) {
            return e;
        }
        if (auto intLit = std::dynamic_pointer_cast<const ConstInt>(e)) {
            return npu::tile_fwk::SymbolicScalar(intLit->value_).AsExpr();
        }
        return e;
    };
    return std::make_shared<ForStmt>(loopVar, asScalar(start), asScalar(stop), asScalar(step), iterArgs->data, body,
                                     defVarList.GetVarDefList(), Span::Unknown(), std::move(attrs));
}

StmtPtr IRTextParser::ParseStmtWhile(const VarDefList& defVarList)
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwWhile));
    MUST_VALID(attrDict, ParseAttrDict());
    MUST_VALID(cond, ParseExpr());
    MUST_VALID(iterArgs, ParseIterArgs());
    MUST_VALID(body, ParseStmtSeq());
    return std::make_shared<WhileStmt>(cond, iterArgs->data, body, defVarList.GetVarDefList(), Span::Unknown(),
                                       AttrDictToList(attrDict->data));
}

StmtPtr IRTextParser::ParseStmtSection(const VarDefList&)
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwSection));
    MUST_VALID(attrDict, ParseAttrDict());
    MUST_VALID(sectionName, ParseIdent());
    SectionKind kind = StringToSectionKind(sectionName->data);
    MUST_VALID(body, ParseStmtSeq());
    return std::make_shared<SectionStmt>(kind, body, Span::Unknown(), AttrDictToList(attrDict->data));
}

StmtPtr IRTextParser::ParseStmtBreak(const VarDefList&)
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwBreak));
    MUST_VALID(attrDict, ParseAttrDict());
    MUST_VALID(values, ParseExprList(IRTextLexerTokenKind::PunComma, IRTextLexerTokenKind::PunSemi));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunSemi));
    return std::make_shared<BreakStmt>(values->data, Span::Unknown(), AttrDictToList(attrDict->data));
}

StmtPtr IRTextParser::ParseStmtContinue(const VarDefList&)
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwContinue));
    MUST_VALID(attrDict, ParseAttrDict());
    MUST_VALID(values, ParseExprList(IRTextLexerTokenKind::PunComma, IRTextLexerTokenKind::PunSemi));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunSemi));
    return std::make_shared<ContinueStmt>(values->data, Span::Unknown(), AttrDictToList(attrDict->data));
}

StmtPtr IRTextParser::ParseStmtTensorOrScalarOp(const VarDefList& defVarList)
{
    MUST_VALID(opcode, ParseIdent());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLParen));
    MUST_VALID(args, ParseExprList(IRTextLexerTokenKind::PunComma, IRTextLexerTokenKind::PunRParen));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRParen));

    std::vector<VarPtr> tokenList;
    bool hasToken = false;
    if (CheckToken(IRTextLexerTokenKind::KwToken, true)) {
        hasToken = true;
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLParen));
        MUST_VALID(tokens, ParseExprList(IRTextLexerTokenKind::PunComma, IRTextLexerTokenKind::PunRParen));
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRParen));
        for (const auto& token : tokens->data) {
            tokenList.push_back(std::dynamic_pointer_cast<const Var>(token));
        }
    }
    MUST_VALID(attrDict, ParseAttrDict());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunSemi));

    VarPtr resultToken = defVarList.GetTokenList().empty() ? nullptr : defVarList.GetTokenList()[0];
    if (!hasToken) {
        return std::make_shared<ScalarOpStmt>(defVarList.GetValueList().front(), resultToken, opcode->data, args->data,
                                              Span::Unknown());
    }
    auto stmt = std::make_shared<TensorOpStmt>(defVarList.GetValueList(), resultToken, opcode->data, args->data,
                                               tokenList, std::vector<std::pair<std::string, std::any>>{},
                                               Span::Unknown());
    if (!SetOperationAttrDict(stmt, attrDict->data)) {
        return nullptr;
    }
    return stmt;
}

StmtPtr IRTextParser::ParseStmtCallOrTensorOp(const VarDefList& defVarList)
{
    if (!IsPro()) {
        return ParseStmtTensorOrScalarOp(defVarList);
    }
    MUST_VALID(call, ParseExprCall());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunSemi));

    return std::make_shared<AssignStmt>(defVarList.valueList, call, Span::Unknown());
}

// Assignment or op statement:
//   type %result [= expr] ;
//   type %result, type %token = opcode(args) [tokens(...)] [#attr(val)...] ;
//   type %result, type %token = opcode(args) ;
StmtPtr IRTextParser::ParseStmtV0TensorOp(const VarDefList& defVarList)
{
    MUST_VALID(opmagic, ParseOpMagic());
    MUST_VALID(opcode, ParseIdent());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLParen));
    MUST_VALID(args, ParseExprList(IRTextLexerTokenKind::PunComma, IRTextLexerTokenKind::PunRParen));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRParen));

    std::vector<VarPtr> tokenList;
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwToken));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLParen));
    MUST_VALID(tokens, ParseExprList(IRTextLexerTokenKind::PunComma, IRTextLexerTokenKind::PunRParen));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRParen));
    for (const auto& token : tokens->data) {
        tokenList.push_back(std::dynamic_pointer_cast<const Var>(token));
    }

    MUST_VALID(attrDict, ParseAttrDict());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunSemi));

    npu::tile_fwk::LogicalTensors iOperands;
    for (const auto& arg : args->data) {
        iOperands.push_back(
            std::dynamic_pointer_cast<npu::tile_fwk::LogicalTensor>(std::const_pointer_cast<ir::Expr>(arg)));
    }
    npu::tile_fwk::LogicalTensors oOperands;
    for (const auto& res : defVarList.valueList) {
        oOperands.push_back(
            std::dynamic_pointer_cast<npu::tile_fwk::LogicalTensor>(std::const_pointer_cast<ir::Var>(res)));
    }

    auto& opRef = hostFunc_->AddRawOperation(npu::tile_fwk::FindOpcode(opcode->data), iOperands, oOperands,
                                             Span::Unknown());
    opRef.SetOpMagic(static_cast<int>(opmagic->data));
    auto operation = std::static_pointer_cast<npu::tile_fwk::Operation>(opRef.shared_from_this());
    operation->result_token_ = defVarList.tokenList;
    operation->tokens_ = tokenList;
    if (!SetOperationAttrDict(operation, attrDict->data)) {
        return nullptr;
    }
    return operation;
}

// Assignment: type %result = expr;
StmtPtr IRTextParser::ParseStmtAssign(const VarDefList& defVarList)
{
    const auto start = cur_;
    MUST_VALID(value, ParseExpr());
    // A result-less tensor op is distinguished from an expression call by token(...).
    if (tokens_[start].kind == IRTextLexerTokenKind::TokIdent && CheckToken(IRTextLexerTokenKind::KwToken)) {
        cur_ = start;
        return ParseStmtTensorOrScalarOp(defVarList);
    }
    MUST_VALID(attrDict, ParseAttrDict());
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunSemi));
    return std::make_shared<AssignStmt>(defVarList.valueList, value, Span::Unknown(), AttrDictToList(attrDict->data));
}

StmtPtr IRTextParser::ParseStmtVarDef()
{
    MUST_VALID(varDefList, ParseVarDefList(IRTextLexerTokenKind::PunComma, IRTextLexerTokenKind::PunEq));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunEq));

    static const std::unordered_map<IRTextLexerTokenKind, ParseStmtFn> dispatch = {
        {IRTextLexerTokenKind::KwIf, &IRTextParser::ParseStmtIf},
        {IRTextLexerTokenKind::KwFor, &IRTextParser::ParseStmtFor},
        {IRTextLexerTokenKind::KwWhile, &IRTextParser::ParseStmtWhile},
        {IRTextLexerTokenKind::TokV0OpMagic, &IRTextParser::ParseStmtV0TensorOp},
        {IRTextLexerTokenKind::TokIdent, &IRTextParser::ParseStmtCallOrTensorOp},
        {IRTextLexerTokenKind::PunLParen, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::TokInt, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::TokFloat, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::TokVarName, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwTrue, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwFalse, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwInvalid, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwTuple, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwGetItem, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwMemref, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarUOpPos, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarUOpNeg, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarUOpNot, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarBOpAdd, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarBOpSub, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarBOpMul, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarBOpDiv, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarBOpMod, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarBOpEq, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarBOpNe, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarBOpLt, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarBOpLe, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarBOpGt, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarBOpGe, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarMOpCall, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarMOpMin, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarMOpMax, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarMOpAnd, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwV0ScalarMOpOr, &IRTextParser::ParseStmtAssign},
    };
    const IRTextLexerToken& tok = Peek();
    auto it = dispatch.find(tok.kind);
    if (it != dispatch.end()) {
        return (this->*(it->second))(varDefList->data);
    } else {
        return Error("Unknown var def: " + tok.text);
    }
}

// ---- Statement dispatch ----
StmtPtr IRTextParser::ParseStmt()
{
    static const std::unordered_map<IRTextLexerTokenKind, ParseStmtFn> dispatch = {
        {IRTextLexerTokenKind::PunLBrace, &IRTextParser::ParseStmtSeq},
        {IRTextLexerTokenKind::KwYield, &IRTextParser::ParseStmtYield},
        {IRTextLexerTokenKind::KwReturn, &IRTextParser::ParseStmtReturn},
        {IRTextLexerTokenKind::KwSection, &IRTextParser::ParseStmtSection},
        {IRTextLexerTokenKind::KwBreak, &IRTextParser::ParseStmtBreak},
        {IRTextLexerTokenKind::KwContinue, &IRTextParser::ParseStmtContinue},
        {IRTextLexerTokenKind::KwIf, &IRTextParser::ParseStmtIf},
        {IRTextLexerTokenKind::KwFor, &IRTextParser::ParseStmtFor},
        {IRTextLexerTokenKind::KwWhile, &IRTextParser::ParseStmtWhile},

        {IRTextLexerTokenKind::TokV0OpMagic, &IRTextParser::ParseStmtV0TensorOp},
        {IRTextLexerTokenKind::PunLParen, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwTrue, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwFalse, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::KwInvalid, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::TokInt, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::TokFloat, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::TokIdent, &IRTextParser::ParseStmtAssign},
        {IRTextLexerTokenKind::TokVarName, &IRTextParser::ParseStmtAssign},
    };
    const IRTextLexerToken& tok = Peek();
    auto it = dispatch.find(tok.kind);
    if (it != dispatch.end()) {
        return (this->*(it->second))({});
    }

    static const std::unordered_set<IRTextLexerTokenKind> typeKeywords = {
        IRTextLexerTokenKind::KwTensor,          IRTextLexerTokenKind::KwTile,
        IRTextLexerTokenKind::KwTuple,           IRTextLexerTokenKind::KwArray,
        IRTextLexerTokenKind::KwStruct,          IRTextLexerTokenKind::KwPtr,
        IRTextLexerTokenKind::KwToken,           IRTextLexerTokenKind::KwNone,
        IRTextLexerTokenKind::KwV0LogicalTensor, IRTextLexerTokenKind::KwTypeBool,
        IRTextLexerTokenKind::KwTypeInt8,        IRTextLexerTokenKind::KwTypeInt16,
        IRTextLexerTokenKind::KwTypeInt32,       IRTextLexerTokenKind::KwTypeInt64,
        IRTextLexerTokenKind::KwTypeUint8,       IRTextLexerTokenKind::KwTypeUint16,
        IRTextLexerTokenKind::KwTypeUint32,      IRTextLexerTokenKind::KwTypeUint64,
        IRTextLexerTokenKind::KwTypeFp16,        IRTextLexerTokenKind::KwTypeFp32,
        IRTextLexerTokenKind::KwTypeFp64,        IRTextLexerTokenKind::KwTypeBf16,
        IRTextLexerTokenKind::KwTypeFp8e4m3fn,   IRTextLexerTokenKind::KwTypeFp8e5m2,
        IRTextLexerTokenKind::KwTypeHf4,         IRTextLexerTokenKind::KwTypeHf8,
        IRTextLexerTokenKind::KwTypeUnknown,     IRTextLexerTokenKind::KwSimtGroup,
        IRTextLexerTokenKind::KwMutexTile,
    };
    if (typeKeywords.count(tok.kind)) {
        return ParseStmtVarDef();
    } else {
        return Error("unknown statement");
    }
}

namespace {

bool IsProOnlyFunctionTypeName(const std::string& name)
{
    return name == "SimtKernel" || name == "SimtVF" || name == "SimtCallee" || name == "SimdVF" || name == "SimdCallee";
}

} // namespace

bool IRTextParser::IsPro() const
{
    for (size_t i = functionStart_; i < tokens_.size(); ++i) {
        const auto& token = tokens_[i];
        if (token.kind == IRTextLexerTokenKind::PunLBrace) {
            break;
        }
        if (token.kind == IRTextLexerTokenKind::TokAttrName && token.text == IR_KW_TYPE &&
            i + NUM_VALUE_2 < tokens_.size() && tokens_[i + 1].kind == IRTextLexerTokenKind::PunLParen) {
            const std::string& value = tokens_[i + NUM_VALUE_2].text;
            if (value == "pro" || IsProOnlyFunctionTypeName(value)) {
                return true;
            }
        }
    }
    return false;
}

IRTextParserSuccessPtr IRTextParser::ParseStructDefinitions()
{
    // Dumped once at the top of a program dump in dependency order; bodyless `struct<Name>;` is external.
    while (CheckToken(IRTextLexerTokenKind::KwStruct)) {
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwStruct));
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLt));
        MUST_VALID(name, ParseIdent());
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunGt));
        std::vector<StructField> fields;
        const bool hasBody = CheckToken(IRTextLexerTokenKind::PunLBrace);
        if (hasBody) {
            MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLBrace));
            while (!CheckToken(IRTextLexerTokenKind::PunRBrace)) {
                MUST_VALID(fieldType, ParseType());
                MUST_VALID(fieldName, ParseIdent());
                MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunSemi));
                fields.push_back(StructField{fieldName->data, fieldType});
            }
            MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRBrace));
        } else {
            MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunSemi));
        }
        auto candidate = std::make_shared<StructType>(name->data, std::move(fields), Span::Unknown(), !hasBody);
        auto it = structTypes_.find(name->data);
        if (it == structTypes_.end()) {
            structTypes_.emplace(name->data, candidate);
        } else {
            return Error("Conflicting schema for struct '" + name->data + "'");
        }
    }
    return success_;
}

// ---- Function parsing ----
FunctionPtr IRTextParser::ParseFunctionImpl()
{
    npu::tile_fwk::IRContext::Get().Reset();
    // One name scope per function: a later function must not reuse an earlier name + rawmagic.
    symtab_.clear();
    rawByMagic_.clear();
    functionStart_ = cur_;
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwFunction));
    MUST_VALID(name, ParseIdent());

    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwIncast));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLParen));
    MUST_VALID(params, ParseVarDefList(IRTextLexerTokenKind::PunComma, IRTextLexerTokenKind::PunRParen));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRParen));

    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwOutcast));
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLParen));
    std::vector<TypePtr> retTypes;
    if (!CheckToken(IRTextLexerTokenKind::PunRParen)) {
        do {
            MUST_VALID(t, ParseType());
            retTypes.push_back(t);
        } while (CheckToken(IRTextLexerTokenKind::PunComma, true));
    }
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRParen));
    MUST_VALID(attrDict, ParseAttrDict());

    // Ops hold a raw BelongTo(); register the host in the Program singleton so it outlives the IR, as in BeginFunction.
    auto& programInst = npu::tile_fwk::Program::GetInstance();
    auto hostMagicSuffix = npu::tile_fwk::Function::NextMagicNameSuffix(npu::tile_fwk::FunctionType::STATIC);
    auto hostMagicName = name->data + "_" + std::to_string(hostMagicSuffix);
    hostFunc_ = std::make_shared<npu::tile_fwk::Function>(programInst, hostMagicName, name->data, nullptr);
    hostFunc_->SetGraphType(npu::tile_fwk::GraphType::TENSOR_GRAPH);
    programInst.InsertFuncToFunctionMap(hostFunc_->GetMagicName(), hostFunc_);

    MUST_VALID(body, ParseStmtSeq());

    auto func = std::make_shared<Function>(name->data, params->data.GetVarDefList(), retTypes, body, Span::Unknown(),
                                           FunctionType::OPAQUE, false);

    if (IsPro()) {
        const auto& error = SemaChecker(func).GetErrorMessage();
        if (!error.empty()) {
            return Error(error);
        }
    }

    if (!SetFunctionAttrDict(func, attrDict->data)) {
        return nullptr;
    }
    return func;
}

FunctionPtr IRTextParser::ParseFunction() { return ParseFunctionImpl(); }

// ---- Program parsing ----
ProgramPtr IRTextParser::ParseProgram()
{
    MUST_MATCH(ParseToken(IRTextLexerTokenKind::KwProgram));
    MUST_VALID(progAttrs, ParseAttrDict());
    std::map<std::string, std::any> savedTiles;
    const bool tileRestored = RestoreProgramTileShape(progAttrs->data, savedTiles);
    auto parseBody = [this]() -> ProgramPtr {
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunLBrace));
        MUST_MATCH(ParseStructDefinitions());
        std::vector<FunctionPtr> funcs;
        while (!CheckToken(IRTextLexerTokenKind::PunRBrace)) {
            MUST_VALID(func, ParseFunctionImpl());
            funcs.push_back(func);
        }
        MUST_MATCH(ParseToken(IRTextLexerTokenKind::PunRBrace));
        return std::make_shared<Program>(funcs, IR_KW_PROGRAM, Span::Unknown());
    };
    auto prog = parseBody();
    if (prog == nullptr || !tileRestored) {
        RollbackProgramTileShape(savedTiles);
        return nullptr;
    }
    return prog;
}

// ===========================================================================
// Public API
// ===========================================================================
ProgramPtr IRTextLoader::LoadProgram(const std::string& text, std::string& error)
{
    IRTextParser parser(text);
    auto prog = parser.ParseProgram();
    error = parser.errorMsg_;
    return prog;
}

FunctionPtr IRTextLoader::LoadFunction(const std::string& text, std::string& error)
{
    IRTextParser parser(text);
    auto func = parser.ParseFunction();
    error = parser.errorMsg_;
    return func;
}

StmtPtr IRTextLoader::LoadStmt(const std::string& text, std::string& error)
{
    IRTextParser parser(text);
    StmtPtr stmt;
    if (parser.Peek().kind == IRTextLexerTokenKind::PunLBrace) {
        stmt = parser.ParseStmtSeq();
    } else {
        stmt = parser.ParseStmt();
    }
    error = parser.errorMsg_;
    return stmt;
}

ExprPtr IRTextLoader::LoadExpr(const std::string& text, std::string& error)
{
    IRTextParser parser(text);
    auto expr = parser.ParseExpr();
    error = parser.errorMsg_;
    return expr;
}

TypePtr IRTextLoader::LoadType(const std::string& text, std::string& error)
{
    IRTextParser parser(text);
    auto type = parser.ParseType();
    error = parser.errorMsg_;
    return type;
}

ProgramPtr TextLoadProgram(const std::string& text, std::string& error)
{
    return IRTextLoader().LoadProgram(text, error);
}
FunctionPtr TextLoadFunction(const std::string& text, std::string& error)
{
    return IRTextLoader().LoadFunction(text, error);
}
StmtPtr TextLoadStmt(const std::string& text, std::string& error) { return IRTextLoader().LoadStmt(text, error); }
ExprPtr TextLoadExpr(const std::string& text, std::string& error) { return IRTextLoader().LoadExpr(text, error); }
TypePtr TextLoadType(const std::string& text, std::string& error) { return IRTextLoader().LoadType(text, error); }

} // namespace ir
} // namespace pypto
