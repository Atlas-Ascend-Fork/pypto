/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 * \file test_text_roundtrip.cpp
 * \brief Round-trip tests for IRTextDumper / IRTextLoader.
 */

#include "gtest/gtest.h"

#include "create_ir/create_ir.h"

#include <any>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <memory>
#include <string>
#include <typeinfo>
#include <vector>

#include <map>

#include "core/dtype.h"
#include "core/ir_error.h"
#include "tilefwk/tile_shape.h"
#include "tilefwk/element.h"
#include "tilefwk/tilefwk_error.h"
#include "ir/expr.h"
#include "ir/function.h"
#include "ir/memref.h"
#include "ir/program.h"
#include "ir/scalar_expr.h"
#include "ir/scalar_expr_ops.h"
#include "ir/span.h"
#include "ir/stmt.h"
#include "ir/transforms/io_text.h"
#include "ir/transforms/structural_comparison.h"
#include "interface/configs/config_manager_ng.h"
#include "interface/ir/transforms/struct_type.h"
#include "interface/operation/operation.h"
#include "interface/tensor/logical_tensor.h"
#include "ir/type.h"
#include "tilefwk/symbolic_scalar.h"
#include "test_ir.h"

namespace pypto {
namespace ir {

static TypePtr Scalar(DataType dt) { return std::make_shared<ScalarType>(dt); }
static Span Sp() { return Span("test", 1, 1); }

static VarPtr Var_(const std::string& name, DataType dt = DataType::INT32)
{
    return std::make_shared<Var>(name, Scalar(dt), Sp());
}

class IoTextDumpRoundTripTest : public testing::Test {};

TEST_F(IoTextDumpRoundTripTest, DtypeKwargTextRejectsUnknownAndPreservesMappedTypes)
{
    DataType dtype = DataType::FP32;
    EXPECT_TRUE(DataType::TryFromCTypeString("int16_t", dtype));
    EXPECT_EQ(dtype, DataType::INT16);

    EXPECT_EQ(DataType::FP4.ToCTypeString(), "unknown");
    EXPECT_FALSE(DataType::TryFromCTypeString("unknown", dtype));
    EXPECT_EQ(dtype, DataType::INT16);
    EXPECT_THROW(AnyCastFromIR<DataType>(std::any(std::string("unknown")), "kwarg"), TypeError);
    EXPECT_EQ(AnyCastFromIR<DataType>(std::any(std::string("int16_t")), "kwarg"), DataType::INT16);
    EXPECT_EQ(AnyCastFromIR<DataType>(std::any(std::string("int4")), "kwarg"), DataType::INT4);
    EXPECT_EQ(AnyCastFromIR<DataType>(std::any(std::string("uint4")), "kwarg"), DataType::UINT4);
    EXPECT_EQ(AnyCastFromIR<DataType>(std::any(std::string("hifloat4x2_t")), "kwarg"), DataType::HF4);
    EXPECT_EQ(AnyCastFromIR<DataType>(std::any(std::string("hif4_scale")), "kwarg"), DataType::HF4_SCALE);
}

TEST_F(IoTextDumpRoundTripTest, SimdTileLocalIndicesRoundTrip)
{
    auto tileType = std::make_shared<TileType>(std::vector<int64_t>{1, 64}, DataType::FP32, std::nullopt, std::nullopt);
    std::vector<VarPtr> params{
        std::make_shared<Var>("tmp", tileType, Sp()),
        std::make_shared<Var>("src", tileType, Sp()),
        std::make_shared<Var>("other", tileType, Sp()),
    };
    auto body = std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, Sp());
    for (auto kind : {FunctionType::SIMD_TILE_VF, FunctionType::SIMD_TILE_CALLEE}) {
        auto function = std::make_shared<Function>(
            "locals", params, std::vector<TypePtr>{}, body, Sp(), kind, false,
            std::vector<std::pair<std::string, std::any>>{{kLocalAttr, std::vector<int64_t>{0, 2}}});
        std::string error;
        auto restored = TextLoadFunction(TextDump(function), error);
        ASSERT_NE(restored, nullptr) << error;
        ASSERT_TRUE(error.empty()) << error;
        EXPECT_EQ(restored->GetAttr<std::vector<int64_t>>(kLocalAttr), (std::vector<int64_t>{0, 2}));
        EXPECT_TRUE(structural_equal(function, restored));
        EXPECT_EQ(structural_hash(function), structural_hash(restored));

        auto unmarked = std::make_shared<Function>("locals", params, std::vector<TypePtr>{}, body, Sp(), kind);
        EXPECT_FALSE(structural_equal(function, unmarked));
        auto loadedUnmarked = TextLoadFunction(TextDump(unmarked), error);
        ASSERT_NE(loadedUnmarked, nullptr) << error;
        EXPECT_FALSE(loadedUnmarked->HasAttr(kLocalAttr));
    }
}

TEST_F(IoTextDumpRoundTripTest, SimdTileLocalRejectsNonIntegerList)
{
    for (const std::string value : {"0", "[0, 1.5]", "[\"tmp\"]", "true"}) {
        std::string error;
        auto function = TextLoadFunction("function invalid_local incast() outcast() #entry(false) #local(" + value +
                                             ") #type(SimdTileVF) { return; }",
                                         error);
        EXPECT_EQ(function, nullptr) << value;
        EXPECT_NE(error.find("local must be an integer list"), std::string::npos) << error;
    }
}

TEST_F(IoTextDumpRoundTripTest, TestStringLiteralRoundTrip)
{
    std::string error;
    auto lit = std::make_shared<ConstStringLiteral>("a=%d\n", Span::Unknown());
    EXPECT_EQ(TextDump(lit), "\"a=%d\\n\"");
    auto loaded = TextLoadExpr(TextDump(lit), error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_TRUE(loaded != nullptr);
    EXPECT_EQ(TextDump(loaded), "\"a=%d\\n\"");
    ASSERT_TRUE(
        structural_equal(std::static_pointer_cast<const IRNode>(lit), std::static_pointer_cast<const IRNode>(loaded)));
}

TEST_F(IoTextDumpRoundTripTest, TileTypeDynamicValidShapeRoundTrip)
{
    auto type = std::make_shared<TileType>(std::vector<int64_t>{4, 8}, DataType::FP32, std::nullopt, std::nullopt);
    const std::string expected = "tile<4 x 8, float, tile_view<-1 x -1>, hw_info<>>";
    EXPECT_EQ(TextDumpType(type), expected);
    for (const auto& text : {expected, std::string("tile<4 x 8, float, tile_view<>, hw_info<>>")}) {
        std::string error;
        auto loaded = As<TileType>(TextLoadType(text, error));
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_NE(loaded, nullptr);
        ASSERT_TRUE(loaded->tileView_.has_value());
        ASSERT_EQ(loaded->tileView_->validShape.size(), 2);
        EXPECT_EQ(TextDumpType(loaded), expected);
    }
}

TEST_F(IoTextDumpRoundTripTest, ArrayTypeRoundTrip)
{
    auto type = std::make_shared<ArrayType>(std::make_shared<ScalarType>(DataType::INT32), 8);
    EXPECT_EQ(TextDumpType(type), "array<int32_t, 8>");

    std::string error;
    auto loaded = TextLoadType("array<int32_t, 8>", error);
    ASSERT_TRUE(error.empty()) << error;
    auto loadedArray = As<ArrayType>(loaded);
    ASSERT_NE(loadedArray, nullptr);
    ASSERT_NE(As<ScalarType>(loadedArray->type_), nullptr);
    EXPECT_EQ(As<ScalarType>(loadedArray->type_)->dtype_, DataType::INT32);
    EXPECT_EQ(loadedArray->length_, 8);
    EXPECT_TRUE(structural_equal(type, loaded));
    EXPECT_EQ(structural_hash(type), structural_hash(loaded));

    auto nested = std::make_shared<ArrayType>(
        std::make_shared<TupleType>(std::vector<TypePtr>{std::make_shared<ScalarType>(DataType::INT32),
                                                         std::make_shared<ScalarType>(DataType::FP32)}),
        4);
    EXPECT_EQ(TextDumpType(nested), "array<tuple<int32_t, float>, 4>");
    std::string nestedError;
    auto loadedNested = TextLoadType(TextDumpType(nested), nestedError);
    ASSERT_TRUE(nestedError.empty()) << nestedError;
    EXPECT_TRUE(structural_equal(nested, loadedNested));
}

TEST_F(IoTextDumpRoundTripTest, ArrayTypeRejectsNonPositiveLength)
{
    std::string error;
    auto loaded = TextLoadType("array<int32_t, 0>", error);
    EXPECT_EQ(loaded, nullptr);
    EXPECT_FALSE(error.empty());
}

TEST_F(IoTextDumpRoundTripTest, RejectsRemovedTileViewFields)
{
    std::string error;
    auto loaded = TextLoadType("tile<4 x 8, float, tile_view<4 x 8, 8 x 1, 0>, hw_info<>>", error);
    EXPECT_EQ(loaded, nullptr);
    EXPECT_FALSE(error.empty());
}

TEST_F(IoTextDumpRoundTripTest, MutexTileTypePreservesCount)
{
    for (uint32_t count : {0U, 2U}) {
        auto type = std::make_shared<MutexTileType>(
            TileType(std::vector<ExprPtr>{std::make_shared<ConstInt>(4, DataType::INT64, Sp()),
                                          std::make_shared<ConstInt>(8, DataType::INT64, Sp())},
                     DataType::FP32),
            count);
        std::string error;
        const auto text = TextDumpType(type);
        auto loaded = TextLoadType(text, error);
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_NE(loaded, nullptr);
        auto mutex_type = std::dynamic_pointer_cast<const MutexTileType>(loaded);
        ASSERT_NE(mutex_type, nullptr);
        EXPECT_EQ(mutex_type->mutexCount_, count);
        EXPECT_EQ(TextDumpType(loaded), text);
    }
}

TEST_F(IoTextDumpRoundTripTest, ConvTileTypePreservesConvLayout)
{
    const auto shape = std::vector<ExprPtr>{
        std::make_shared<ConstInt>(64, DataType::INT64, Sp()), std::make_shared<ConstInt>(4, DataType::INT64, Sp()),
        std::make_shared<ConstInt>(16, DataType::INT64, Sp()), std::make_shared<ConstInt>(16, DataType::INT64, Sp())};
    HardwareInfo hw;
    hw.convLayout = static_cast<int>(Layout::FRACTAL_Z_3D);
    auto type = std::make_shared<TileType>(shape, DataType::FP16, std::nullopt, std::nullopt, hw);
    std::string error;
    const auto text = TextDumpType(type);
    EXPECT_NE(text.find("FRACTAL_Z_3D"), std::string::npos) << text;
    auto loaded = TextLoadType(text, error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_NE(loaded, nullptr);
    EXPECT_EQ(TextDumpType(loaded), text);
    auto loaded_tile = std::dynamic_pointer_cast<const TileType>(loaded);
    ASSERT_NE(loaded_tile, nullptr);
    ASSERT_TRUE(loaded_tile->hardwareInfo_.has_value());
    EXPECT_EQ(loaded_tile->hardwareInfo_->convLayout, static_cast<int>(Layout::FRACTAL_Z_3D));

    // A plain tile keeps the 5-field hw_info form and loads back with convLayout = -1.
    auto plain = std::make_shared<TileType>(std::vector<ExprPtr>{std::make_shared<ConstInt>(4, DataType::INT64, Sp()),
                                                                 std::make_shared<ConstInt>(8, DataType::INT64, Sp())},
                                            DataType::FP32, std::nullopt, std::nullopt, HardwareInfo());
    const auto plain_text = TextDumpType(plain);
    EXPECT_NE(plain_text.find("hw_info<row_major, none_box, 512, null, normal>"), std::string::npos) << plain_text;
    auto plain_loaded = TextLoadType(plain_text, error);
    ASSERT_TRUE(error.empty()) << error;
    auto plain_tile = std::dynamic_pointer_cast<const TileType>(plain_loaded);
    ASSERT_NE(plain_tile, nullptr);
    ASSERT_TRUE(plain_tile->hardwareInfo_.has_value());
    EXPECT_EQ(plain_tile->hardwareInfo_->convLayout, -1);
    EXPECT_EQ(TextDumpType(plain_loaded), plain_text);
}

TEST_F(IoTextDumpRoundTripTest, TileTypePreservesStrides)
{
    auto dim = [](int64_t v) { return std::make_shared<ConstInt>(v, DataType::INT64, Sp()); };
    HardwareInfo hw;
    hw.convLayout = static_cast<int>(Layout::NC1HWC0);
    hw.strideH = 2;
    hw.strideW = 3;
    auto conv = std::make_shared<TileType>(std::vector<ExprPtr>{dim(1), dim(1), dim(8), dim(8), dim(16)},
                                           DataType::FP16, std::nullopt, std::nullopt, hw);
    std::string error;
    const auto text = TextDumpType(conv);
    EXPECT_NE(text.find("hw_info<row_major, none_box, 512, null, normal, NC1HWC0, 2, 3>"), std::string::npos) << text;
    auto loaded = TextLoadType(text, error);
    ASSERT_TRUE(error.empty()) << error;
    EXPECT_EQ(TextDumpType(loaded), text);
    auto tile = std::dynamic_pointer_cast<const TileType>(loaded);
    ASSERT_NE(tile, nullptr);
    EXPECT_EQ(tile->hardwareInfo_->strideH, 2);
    EXPECT_EQ(tile->hardwareInfo_->strideW, 3);

    // A non-conv tile omits the layout field, so its strides directly follow compact.
    hw.convLayout = -1;
    auto plain = std::make_shared<TileType>(std::vector<ExprPtr>{dim(4), dim(8)}, DataType::FP32, std::nullopt,
                                            std::nullopt, hw);
    const auto plain_text = TextDumpType(plain);
    EXPECT_NE(plain_text.find("hw_info<row_major, none_box, 512, null, normal, 2, 3>"), std::string::npos)
        << plain_text;
    auto plain_loaded = TextLoadType(plain_text, error);
    ASSERT_TRUE(error.empty()) << error;
    EXPECT_EQ(TextDumpType(plain_loaded), plain_text);
    auto plain_tile = std::dynamic_pointer_cast<const TileType>(plain_loaded);
    ASSERT_NE(plain_tile, nullptr);
    EXPECT_EQ(plain_tile->hardwareInfo_->strideH, 2);
    EXPECT_EQ(plain_tile->hardwareInfo_->strideW, 3);
    EXPECT_EQ(plain_tile->hardwareInfo_->convLayout, -1);
}

TEST_F(IoTextDumpRoundTripTest, RejectsStridesOutOfRange)
{
    for (const auto* strides : {", 0, 1", ", 256, 1", ", 1, 257"}) {
        std::string error;
        auto loaded = TextLoadType("tile<4 x 8, float, tile_view<>, "
                                   "hw_info<row_major, none_box, 512, null, normal" +
                                       std::string(strides) + ">>",
                                   error);
        EXPECT_EQ(loaded, nullptr) << strides;
        EXPECT_FALSE(error.empty()) << strides << ": " << error;
    }
}

TEST_F(IoTextDumpRoundTripTest, ConvTileTypePreservesValidShape)
{
    // A conv tile with a declared valid_shape round-trips the N-dim tile_view (each dim a
    // constant or -1/DYNAMIC); codegen lowers it to the optional ValidShape_ template param.
    const auto shape = std::vector<ExprPtr>{
        std::make_shared<ConstInt>(1, DataType::INT64, Sp()), std::make_shared<ConstInt>(4, DataType::INT64, Sp()),
        std::make_shared<ConstInt>(8, DataType::INT64, Sp()), std::make_shared<ConstInt>(8, DataType::INT64, Sp()),
        std::make_shared<ConstInt>(16, DataType::INT64, Sp())};
    const auto valid = std::vector<ExprPtr>{
        std::make_shared<ConstInt>(-1, DataType::INT64, Sp()), std::make_shared<ConstInt>(-1, DataType::INT64, Sp()),
        std::make_shared<ConstInt>(-1, DataType::INT64, Sp()), std::make_shared<ConstInt>(-1, DataType::INT64, Sp()),
        std::make_shared<ConstInt>(-1, DataType::INT64, Sp())};
    HardwareInfo hw;
    hw.convLayout = static_cast<int>(Layout::NC1HWC0);
    auto type = std::make_shared<TileType>(shape, DataType::FP16, std::nullopt, TileView(valid), hw);
    std::string error;
    const auto text = TextDumpType(type);
    EXPECT_NE(text.find("tile_view<-1 x -1 x -1 x -1 x -1>"), std::string::npos) << text;
    auto loaded = TextLoadType(text, error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_NE(loaded, nullptr);
    EXPECT_EQ(TextDumpType(loaded), text);
    auto loaded_tile = std::dynamic_pointer_cast<const TileType>(loaded);
    ASSERT_NE(loaded_tile, nullptr);
    ASSERT_TRUE(loaded_tile->tileView_.has_value());
    ASSERT_EQ(loaded_tile->tileView_->validShape.size(), 5U);
    for (const auto& dim : loaded_tile->tileView_->validShape) {
        auto value = std::dynamic_pointer_cast<const ConstInt>(dim);
        ASSERT_NE(value, nullptr);
        EXPECT_EQ(value->value_, -1);
    }
}

TEST_F(IoTextDumpRoundTripTest, RejectsInvalidConvLayoutName)
{
    // The 6th hw_info field's domain is exactly the conv layouts: an unknown name must be
    // rejected (every dict fallback is a valid Layout ordinal >= 0), and so must a
    // known-but-non-conv name -- either would silently turn the tile into a conv tile
    // carrying a layout the dumper never writes.
    for (const auto* name : {"GARBAGE", "ND", "ZZ"}) {
        std::string error;
        auto loaded = TextLoadType("tile<1 x 4 x 8 x 8 x 16, half, tile_view<-1 x -1 x -1 x -1 x -1>, "
                                   "hw_info<row_major, none_box, 512, null, normal, " +
                                       std::string(name) + ">>",
                                   error);
        EXPECT_EQ(loaded, nullptr) << name;
        EXPECT_FALSE(error.empty()) << name << ": " << error;
    }
}

// ---- Expression round-trip ----
TEST_F(IoTextDumpRoundTripTest, TestExprRoundTrip)
{
    std::string error;
    auto a = std::make_shared<ConstInt>(42, DataType::INT32, Sp());
    EXPECT_EQ(TextDump(a), "42");
    EXPECT_EQ(TextDump(TextLoadExpr("42", error)), "42");
    EXPECT_TRUE(error.empty());

    auto b = std::make_shared<ConstFloat>(3.5, DataType::FP32, Sp());
    EXPECT_EQ(TextDump(b), "3.5");

    EXPECT_EQ(TextDump(std::make_shared<ConstBool>(true, Sp())), "true");
    EXPECT_EQ(TextDump(std::make_shared<ConstBool>(false, Sp())), "false");

    // Binary: (1 add 2)
    auto one = std::make_shared<ConstInt>(1, DataType::INT32, Sp());
    auto two = std::make_shared<ConstInt>(2, DataType::INT32, Sp());
    auto add = std::make_shared<Add>(one, two, DataType::INT32, Sp());
    EXPECT_EQ(TextDump(add), "(1 add 2)");
    auto loaded = TextLoadExpr("(1 add 2)", error);
    EXPECT_TRUE(error.empty());
    EXPECT_EQ(TextDump(loaded), "(1 add 2)");

    // Unary: (neg 5)
    auto five = std::make_shared<ConstInt>(5, DataType::INT32, Sp());
    auto neg = std::make_shared<Neg>(five, DataType::INT32, Sp());
    EXPECT_EQ(TextDump(neg), "(neg 5)");
    EXPECT_EQ(TextDump(TextLoadExpr("(neg 5)", error)), "(neg 5)");
    EXPECT_TRUE(error.empty());

    // Cast: (cast float 1)
    auto cast = std::make_shared<Cast>(one, DataType::FP32, Sp());
    EXPECT_EQ(TextDump(cast), "(cast float 1)");
    EXPECT_EQ(TextDump(TextLoadExpr("(cast float 1)", error)), "(cast float 1)");
    EXPECT_TRUE(error.empty());

    // CeilDiv: (1 ceildiv 2)
    auto ceildiv = std::make_shared<CeilDiv>(one, two, DataType::INT32, Sp());
    EXPECT_EQ(TextDump(ceildiv), "(1 ceildiv 2)");
    EXPECT_EQ(TextDump(TextLoadExpr("(1 ceildiv 2)", error)), "(1 ceildiv 2)");
    EXPECT_TRUE(error.empty());

    // Ceil: (ceil 3.5)
    auto ceil = std::make_shared<Ceil>(b, DataType::FP32, Sp());
    EXPECT_EQ(TextDump(ceil), "(ceil 3.5)");
    EXPECT_EQ(TextDump(TextLoadExpr("(ceil 3.5)", error)), "(ceil 3.5)");
    EXPECT_TRUE(error.empty());

    // Floor: (floor 3.5)
    auto floor = std::make_shared<Floor>(b, DataType::FP32, Sp());
    EXPECT_EQ(TextDump(floor), "(floor 3.5)");
    EXPECT_EQ(TextDump(TextLoadExpr("(floor 3.5)", error)), "(floor 3.5)");
    EXPECT_TRUE(error.empty());

    // MakeTuple: tuple(1, 2)
    auto tup = std::make_shared<MakeTuple>(std::vector<ExprPtr>{one, two}, Sp());
    EXPECT_EQ(TextDump(tup), "tuple(1, 2)");
    EXPECT_EQ(TextDump(TextLoadExpr("tuple(1, 2)", error)), "tuple(1, 2)");
    EXPECT_TRUE(error.empty());

    // GetItemExpr: getitem(tuple(1, 2), 0)
    auto idx = std::make_shared<ConstInt>(0, DataType::INT64, Sp());
    auto gi = std::make_shared<GetItemExpr>(tup, idx, Sp());
    EXPECT_EQ(TextDump(gi), "getitem(tuple(1, 2), 0)");
}

// ---- Type round-trip ----
TEST_F(IoTextDumpRoundTripTest, TestTypeRoundTrip)
{
    std::string error;
    EXPECT_EQ(TextDumpType(Scalar(DataType::FP32)), "float");
    EXPECT_EQ(TextDumpType(TextLoadType("float", error)), "float");
    EXPECT_TRUE(error.empty());

    EXPECT_EQ(TextDumpType(GetUnknownType()), "unknown");
    EXPECT_EQ(TextDumpType(GetTokenType()), "token<normal>");
    EXPECT_EQ(TextDumpType(GetReadTokenType()), "token<read>");
    EXPECT_EQ(TextDumpType(GetWriteTokenType()), "token<write>");
    auto loadedReadToken = As<TokenType>(TextLoadType("token<read>", error));
    ASSERT_NE(loadedReadToken, nullptr) << error;
    EXPECT_EQ(loadedReadToken->kind_, TokenKind::READ);
    auto loadedNormalToken = As<TokenType>(TextLoadType("token", error));
    ASSERT_NE(loadedNormalToken, nullptr) << error;
    EXPECT_EQ(loadedNormalToken->kind_, TokenKind::NORMAL);
    EXPECT_EQ(TextDumpType(GetNoneType()), "none");

    EXPECT_EQ(TextDumpType(std::make_shared<PtrType>(DataType::FP16)), "ptr<half>");
    EXPECT_EQ(TextDumpType(TextLoadType("ptr<half>", error)), "ptr<half>");
    EXPECT_TRUE(error.empty());

    auto tensor = std::make_shared<TensorType>(
        std::vector<ExprPtr>{std::make_shared<ConstInt>(4, DataType::INT64, Sp()),
                             std::make_shared<ConstInt>(8, DataType::INT64, Sp())},
        DataType::FP32);
    EXPECT_EQ(TextDumpType(tensor), "tensor<4 x 8, float, tensor_view<8 x 1, ND>>");
    EXPECT_EQ(TextDumpType(TextLoadType("tensor<4 x 8, float, tensor_view<>>", error)), TextDumpType(tensor));
    EXPECT_TRUE(error.empty());

    // VF register kinds keep their category through dump/load.
    EXPECT_EQ(TextDumpType(std::make_shared<RegType>(RegKind::VecReg, DataType::FP32)), "reg<vec_reg,float>");
    EXPECT_EQ(TextDumpType(TextLoadType("reg<vec_reg,float>", error)), "reg<vec_reg,float>");
    EXPECT_TRUE(error.empty());

    EXPECT_EQ(TextDumpType(std::make_shared<RegType>(RegKind::PredReg, DataType::UINT8)), "reg<pred_reg,uint8_t>");
    EXPECT_EQ(TextDumpType(TextLoadType("reg<pred_reg,uint8_t>", error)), "reg<pred_reg,uint8_t>");
    EXPECT_TRUE(error.empty());

    EXPECT_EQ(TextDumpType(std::make_shared<RegType>(RegKind::AddrReg, DataType::INT64)), "reg<addr_reg,int64_t>");
    EXPECT_EQ(TextDumpType(TextLoadType("reg<addr_reg,int64_t>", error)), "reg<addr_reg,int64_t>");
    EXPECT_TRUE(error.empty());

    EXPECT_EQ(TextDumpType(std::make_shared<RegType>(RegKind::UnalignReg, DataType::UINT32)),
              "reg<unalign_reg,uint32_t>");
    EXPECT_EQ(TextDumpType(TextLoadType("reg<unalign_reg,uint32_t>", error)), "reg<unalign_reg,uint32_t>");
    EXPECT_TRUE(error.empty());
}
// ---- Statement round-trip ----

TEST_F(IoTextDumpRoundTripTest, TestSectionStmtAicpuRoundTrip)
{
    std::string error;
    auto body = std::make_shared<SeqStmts>(std::vector<StmtPtr>{std::make_shared<ReturnStmt>(Sp())}, Sp());
    auto section = std::make_shared<SectionStmt>(SectionKind::Aicpu, body, Sp());
    std::string dumped = TextDump(section);
    EXPECT_NE(dumped.find("section Aicpu"), std::string::npos);

    auto loaded = TextLoadStmt(dumped, error);
    EXPECT_TRUE(error.empty());
    ASSERT_NE(loaded, nullptr);
    auto loadedSection = std::dynamic_pointer_cast<const SectionStmt>(loaded);
    ASSERT_NE(loadedSection, nullptr);
    EXPECT_EQ(loadedSection->sectionKind_, SectionKind::Aicpu);
    EXPECT_EQ(TextDump(loaded), dumped);
}

TEST_F(IoTextDumpRoundTripTest, TestYieldInvalidRoundTrip)
{
    auto invalid = std::make_shared<InvalidExpr>(Sp());
    auto yield = std::make_shared<YieldStmt>(std::vector<ExprPtr>{invalid}, Sp());
    EXPECT_EQ(TextDump(yield), "yield invalid;");

    std::string error;
    auto loaded = TextLoadStmt("yield invalid;", error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_NE(loaded, nullptr);
    auto loadedYield = As<YieldStmt>(loaded);
    ASSERT_NE(loadedYield, nullptr);
    ASSERT_EQ(loadedYield->value_.size(), 1);
    EXPECT_NE(As<InvalidExpr>(loadedYield->value_[0]), nullptr);
    EXPECT_EQ(TextDump(loaded), "yield invalid;");
    EXPECT_TRUE(structural_equal(std::static_pointer_cast<const IRNode>(yield),
                                 std::static_pointer_cast<const IRNode>(loaded)));
    EXPECT_EQ(structural_hash(yield), structural_hash(loaded));
}

TEST_F(IoTextDumpRoundTripTest, TestStmtRoundTrip)
{
    std::string error;
    // AssignStmt: int32_t %x = 42;
    auto x = Var_("x");
    auto assign = std::make_shared<AssignStmt>(std::vector<VarPtr>{x},
                                               std::make_shared<ConstInt>(42, DataType::INT32, Sp()), Sp());
    std::string dumped = TextDump(assign);
    EXPECT_NE(dumped.find("int32_t %x = 42;"), std::string::npos);

    // Round-trip
    auto loaded = TextLoadStmt(dumped, error);
    EXPECT_TRUE(error.empty());
    EXPECT_EQ(TextDump(loaded), dumped);

    // ReturnStmt
    auto ret = std::make_shared<ReturnStmt>(std::vector<ExprPtr>{std::make_shared<ConstInt>(1, DataType::INT32, Sp())},
                                            Sp());
    std::string retDumped = TextDump(ret);
    EXPECT_NE(retDumped.find("return"), std::string::npos);
    auto retLoaded = TextLoadStmt(retDumped, error);
    EXPECT_TRUE(error.empty());
    EXPECT_EQ(TextDump(retLoaded), retDumped);

    // YieldStmt
    auto yld = std::make_shared<YieldStmt>(std::vector<ExprPtr>{std::make_shared<ConstInt>(1, DataType::INT32, Sp())},
                                           Sp());
    std::string yldDumped = TextDump(yld);
    EXPECT_NE(yldDumped.find("yield"), std::string::npos);

    // BreakStmt / ContinueStmt
    EXPECT_EQ(TextDump(std::make_shared<BreakStmt>(Sp())), "break;");
    EXPECT_EQ(TextDump(std::make_shared<ContinueStmt>(Sp())), "continue;");
    EXPECT_EQ(TextDump(TextLoadStmt("break;", error)), "break;");
    EXPECT_TRUE(error.empty());
    EXPECT_EQ(TextDump(TextLoadStmt("continue;", error)), "continue;");
    EXPECT_TRUE(error.empty());
}

// ---- Statement attrs round-trip ----
TEST_F(IoTextDumpRoundTripTest, TestStatementAttrsRoundTrip)
{
    std::string error;
    const std::vector<std::pair<std::string, std::any>> attrs = {
        {"flag", true}, {"label", std::string("x")}, {"level", int64_t{3}}};
    const std::string attrText = R"( #flag(true) #label("x") #level(3))";
    // Integer literals are re-loaded as RawSymbolicImmediate, so build them the same way to compare structurally.
    auto one = npu::tile_fwk::SymbolicScalar(1).AsExpr();
    auto emptyBody = std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, Sp());

    auto roundTrip = [&](const StmtPtr& stmt) {
        std::string dumped = TextDump(stmt);
        SCOPED_TRACE(dumped);
        auto loaded = TextLoadStmt(dumped, error);
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_NE(loaded, nullptr);
        EXPECT_EQ(TextDump(loaded), dumped);
        EXPECT_TRUE(structural_equal(stmt, loaded));
    };

    auto assign = std::make_shared<AssignStmt>(std::vector<VarPtr>{Var_("x")}, one, Sp(), attrs);
    EXPECT_EQ(TextDump(assign), "int32_t %x = 1" + attrText + ";");
    roundTrip(assign);

    auto ifStmt = std::make_shared<IfStmt>(one, emptyBody, emptyBody, std::vector<VarPtr>{}, Sp(), attrs);
    EXPECT_EQ(TextDump(ifStmt), "if" + attrText + " 1 then {} else {}");
    roundTrip(ifStmt);

    auto yield = std::make_shared<YieldStmt>(std::vector<ExprPtr>{one}, Sp(), attrs);
    EXPECT_EQ(TextDump(yield), "yield" + attrText + " 1;");
    roundTrip(yield);

    auto ret = std::make_shared<ReturnStmt>(std::vector<ExprPtr>{one}, Sp(), attrs);
    EXPECT_EQ(TextDump(ret), "return" + attrText + " 1;");
    roundTrip(ret);

    auto brk = std::make_shared<BreakStmt>(std::vector<ExprPtr>{}, Sp(), attrs);
    EXPECT_EQ(TextDump(brk), "break" + attrText + ";");
    roundTrip(brk);

    auto cont = std::make_shared<ContinueStmt>(std::vector<ExprPtr>{}, Sp(), attrs);
    EXPECT_EQ(TextDump(cont), "continue" + attrText + ";");
    roundTrip(cont);

    auto section = std::make_shared<SectionStmt>(SectionKind::Aicpu, emptyBody, Sp(), attrs);
    EXPECT_EQ(TextDump(section), "section" + attrText + " Aicpu {}");
    roundTrip(section);

    auto whileStmt = std::make_shared<WhileStmt>(one, std::vector<IterArgPtr>{}, emptyBody, std::vector<VarPtr>{}, Sp(),
                                                 attrs);
    EXPECT_EQ(TextDump(whileStmt), "while" + attrText + " 1 iter { } {}");
    roundTrip(whileStmt);

    auto iter = std::make_shared<IterArgStmt>(Var_("acc"), npu::tile_fwk::SymbolicScalar(0).AsExpr(), attrs);
    auto forStmt = std::make_shared<ForStmt>(
        std::make_shared<npu::tile_fwk::RawSymbolicSymbol>("i"), npu::tile_fwk::SymbolicScalar(0).AsExpr(),
        npu::tile_fwk::SymbolicScalar(4).AsExpr(), one, std::vector<IterArgPtr>{iter}, emptyBody,
        std::vector<VarPtr>{Var_("acc_out")}, Sp());
    EXPECT_EQ(TextDump(forStmt),
              "int32_t %acc_out = for %i inrange 0, 4, 1 iter { int32_t %acc = 0" + attrText + "; } {}");
    roundTrip(forStmt);
}

// ---- For loop round-trip ----
TEST_F(IoTextDumpRoundTripTest, TestForLoopRoundTrip)
{
    std::string error;
    auto i = Var_("i");
    auto zero = std::make_shared<ConstInt>(0, DataType::INT32, Sp());
    auto ten = std::make_shared<ConstInt>(10, DataType::INT32, Sp());
    auto one = std::make_shared<ConstInt>(1, DataType::INT32, Sp());
    auto body = std::make_shared<AssignStmt>(std::vector<VarPtr>{Var_("x")}, one, Sp());
    auto forStmt = std::make_shared<ForStmt>(i, zero, ten, one, std::vector<IterArgPtr>{}, body, std::vector<VarPtr>{},
                                             Sp());
    std::string dumped = TextDump(forStmt);
    EXPECT_NE(dumped.find("for"), std::string::npos);
    EXPECT_NE(dumped.find("inrange"), std::string::npos);

    auto loaded = TextLoadStmt(dumped, error);
    EXPECT_TRUE(error.empty());
    EXPECT_EQ(TextDump(loaded), dumped);
}

// ---- Struct declarations are dumped once per function in program dumps ----
TEST_F(IoTextDumpRoundTripTest, TestProgramDumpsStructDeclarationsOnce)
{
    auto alpha = std::make_shared<StructType>("Alpha",
                                              std::vector<StructField>{StructField{"x", Scalar(DataType::INT32)}});
    auto zeta = std::make_shared<StructType>("Zeta",
                                             std::vector<StructField>{StructField{"y", Scalar(DataType::INT64)}});
    auto middle = std::make_shared<StructType>(
        "Middle", std::vector<StructField>{StructField{"a", alpha}, StructField{"z", zeta}});
    auto alphaVar = std::make_shared<Var>("alpha", std::make_shared<PtrType>(alpha), Sp());
    auto zetaVar = std::make_shared<Var>("zeta", std::make_shared<PtrType>(zeta), Sp());
    auto middleVar = std::make_shared<Var>("middle", std::make_shared<PtrType>(middle), Sp());
    auto middleAgain = std::make_shared<Var>("middle2", std::make_shared<PtrType>(middle), Sp());
    auto zero = std::make_shared<ConstInt>(0, DataType::INT64, Sp());
    auto body = std::make_shared<AssignStmt>(std::vector<VarPtr>{alphaVar, zetaVar, middleVar, middleAgain}, zero,
                                             Sp());
    auto func = std::make_shared<Function>("dump", std::vector<VarPtr>{}, std::vector<TypePtr>{}, body, Sp(),
                                           FunctionType::OPAQUE, true);
    auto program = std::make_shared<Program>(std::vector<FunctionPtr>{func}, "program", Sp());
    // The constructor derives the struct table from the function types.
    EXPECT_EQ(program->structTypes_.size(), 3u);
    EXPECT_EQ(StructDeclarationOrder(program->structTypes_), (std::vector<std::string>{"Alpha", "Zeta", "Middle"}));

    // Dependencies first, independent structs by name, each schema exactly once,
    // one blank line before the function.
    const std::string text = TextDump(program);
    EXPECT_EQ(text, "program #entry(dump) {\n"
                    "    struct<Alpha> {\n"
                    "        int32_t x;\n"
                    "    }\n"
                    "\n"
                    "    struct<Zeta> {\n"
                    "        int64_t y;\n"
                    "    }\n"
                    "\n"
                    "    struct<Middle> {\n"
                    "        struct<Alpha> a;\n"
                    "        struct<Zeta> z;\n"
                    "    }\n"
                    "\n"
                    "    function dump incast() outcast() #entry(true) #type(Opaque) {\n"
                    "        ptr<struct<Alpha>> %alpha, ptr<struct<Zeta>> %zeta, ptr<struct<Middle>> %middle, "
                    "ptr<struct<Middle>> %middle2 = 0;\n"
                    "    }\n"
                    "}");

    std::string error;
    auto loaded = TextLoadProgram(text, error);
    ASSERT_NE(loaded, nullptr) << error;
    EXPECT_TRUE(error.empty()) << error;
    EXPECT_EQ(TextDump(loaded), text);
    // The loaded Program derives the same table from its function types.
    EXPECT_EQ(loaded->structTypes_.size(), 3u);
    EXPECT_EQ(StructDeclarationOrder(loaded->structTypes_), (std::vector<std::string>{"Alpha", "Zeta", "Middle"}));
}

// ---- Function dumps keep references only ----
TEST_F(IoTextDumpRoundTripTest, TestFunctionDumpUsesStructReferences)
{
    auto alpha = std::make_shared<StructType>("Alpha",
                                              std::vector<StructField>{StructField{"x", Scalar(DataType::INT32)}});
    auto alphaVar = std::make_shared<Var>("alpha", std::make_shared<PtrType>(alpha), Sp());
    auto zero = std::make_shared<ConstInt>(0, DataType::INT64, Sp());
    auto body = std::make_shared<AssignStmt>(std::vector<VarPtr>{alphaVar}, zero, Sp());
    auto func = std::make_shared<Function>("dump", std::vector<VarPtr>{}, std::vector<TypePtr>{}, body, Sp());

    EXPECT_EQ(TextDump(func), "function dump incast() outcast() #entry(false) #type(Opaque) {\n"
                              "    ptr<struct<Alpha>> %alpha = 0;\n"
                              "}");
}

// ---- Standalone type dumps reference the struct by name ----
TEST_F(IoTextDumpRoundTripTest, TestTypeDumpUsesStructReference)
{
    auto segment = std::make_shared<StructType>(
        "Segment",
        std::vector<StructField>{StructField{"src", Scalar(DataType::INT64)},
                                 StructField{"flags", std::make_shared<ArrayType>(Scalar(DataType::UINT32), 8)}});
    EXPECT_EQ(TextDumpType(segment), "struct<Segment>");
    EXPECT_EQ(TextDumpType(std::make_shared<PtrType>(segment)), "ptr<struct<Segment>>");
}

// ---- A string attribute equal to a struct name stays a string ----
TEST_F(IoTextDumpRoundTripTest, TestStringAttrMatchingStructNameStaysString)
{
    auto alpha = std::make_shared<StructType>("Alpha",
                                              std::vector<StructField>{StructField{"x", Scalar(DataType::INT32)}});
    auto param = std::make_shared<Var>("p", std::make_shared<PtrType>(alpha), Sp());
    auto op = std::make_shared<TensorOpStmt>(
        std::vector<VarPtr>{}, std::vector<VarPtr>{}, "OP", std::vector<ExprPtr>{}, std::vector<VarPtr>{},
        std::vector<std::pair<std::string, std::any>>{{"label", std::string("Alpha")}}, Sp());
    auto func = std::make_shared<Function>("f", std::vector<VarPtr>{param}, std::vector<TypePtr>{}, op, Sp(),
                                           FunctionType::OPAQUE, true);
    auto program = std::make_shared<Program>(std::vector<FunctionPtr>{func}, "program", Sp());

    const std::string text = TextDump(program);
    EXPECT_EQ(text, "program #entry(f) {\n"
                    "    struct<Alpha> {\n"
                    "        int32_t x;\n"
                    "    }\n"
                    "\n"
                    "    function f incast(ptr<struct<Alpha>> %p) outcast() #entry(true) #type(Opaque) {\n"
                    "        OP() token() #label(Alpha);\n"
                    "    }\n"
                    "}");

    std::string error;
    auto loaded = TextLoadProgram(text, error);
    ASSERT_NE(loaded, nullptr) << error;
    EXPECT_TRUE(error.empty()) << error;
    EXPECT_EQ(TextDump(loaded), text);
}

namespace {

const std::any* FindAttr(const TensorOpStmt& op, const std::string& key)
{
    for (const auto& item : op.StmtAttrsGet()) {
        if (item.first == key) {
            return &item.second;
        }
    }
    return nullptr;
}

std::string ConfigText(const std::string& key, const std::string& value)
{
    return "OP_CONFIG() token() #" + key + "(" + value + ");";
}
} // namespace

TEST_F(IoTextDumpRoundTripTest, TestStringAttrRoundTrip)
{
    const std::vector<std::pair<std::string, std::string>> cases = {
        {R"("")", ""},         {R"("hello world")", "hello world"},
        {R"("true")", "true"}, {R"("false")", "false"},
        {R"("3.14")", "3.14"}, {R"("#x([1]);")", "#x([1]);"},
        {R"("\\n")", "\\n"},   {R"("x\0y")", std::string("x\0y", 3)},
        {R"("123")", "123"},   {R"("if")", "if"},
        {R"("中文")", "中文"}, {R"("a\"b\\c\n\r\t\0")", std::string("a\"b\\c\n\r\t\0", 9)},
        {"DEFAULT", "DEFAULT"}};
    for (const auto& [literal, expected] : cases) {
        SCOPED_TRACE(literal);
        std::string error;
        const auto text = ConfigText("label", literal);
        auto original = std::make_shared<TensorOpStmt>(
            std::vector<VarPtr>{}, std::vector<VarPtr>{}, "OP_CONFIG", std::vector<ExprPtr>{}, std::vector<VarPtr>{},
            std::vector<std::pair<std::string, std::any>>{{"label", expected}}, Sp());
        EXPECT_EQ(TextDump(original), text);
        auto loaded = TextLoadStmt(text, error);
        ASSERT_TRUE(error.empty()) << error;
        auto op = std::dynamic_pointer_cast<const TensorOpStmt>(loaded);
        ASSERT_NE(op, nullptr);
        const auto* value = FindAttr(*op, "label");
        ASSERT_NE(value, nullptr);
        ASSERT_EQ(value->type(), typeid(std::string));
        EXPECT_EQ(std::any_cast<std::string>(*value), expected);
        EXPECT_EQ(TextDump(loaded), text);
    }
    auto config = std::make_shared<TensorOpStmt>(
        std::vector<VarPtr>{}, std::vector<VarPtr>{}, "OP_CONFIG", std::vector<ExprPtr>{}, std::vector<VarPtr>{},
        std::vector<std::pair<std::string, std::any>>{{"labels", std::vector<std::string>{"", "a b", "true"}}}, Sp());
    const auto text = ConfigText("labels", R"(["", "a b", "true"])");
    EXPECT_EQ(TextDump(config), text);
    std::string error;
    auto loaded = TextLoadStmt(text, error);
    ASSERT_NE(loaded, nullptr) << error;
    EXPECT_EQ(TextDump(loaded), text);
}

TEST_F(IoTextDumpRoundTripTest, TestStringMapEscapedKeys)
{
    const std::map<std::string, int64_t> values{{"", 1}, {"true", 2}, {"a\"b\\c", 3}, {std::string("x\0y", 3), 4}};
    auto config = std::make_shared<TensorOpStmt>(
        std::vector<VarPtr>{}, std::vector<VarPtr>{}, "OP_CONFIG", std::vector<ExprPtr>{}, std::vector<VarPtr>{},
        std::vector<std::pair<std::string, std::any>>{{"values", values}}, Sp());
    const auto text = TextDump(config);
    EXPECT_EQ(text, ConfigText("values", R"([["", 1], ["a\"b\\c", 3], ["true", 2], ["x\0y", 4]])"));
    std::string error;
    auto loaded = std::dynamic_pointer_cast<const TensorOpStmt>(TextLoadStmt(text, error));
    ASSERT_NE(loaded, nullptr) << error;
    const auto* attr = FindAttr(*loaded, "values");
    ASSERT_NE(attr, nullptr);
    const auto* decoded = std::any_cast<std::map<std::string, int64_t>>(attr);
    ASSERT_NE(decoded, nullptr);
    EXPECT_EQ(*decoded, values);
}

TEST_F(IoTextDumpRoundTripTest, TestInvalidStringAttr)
{
    for (const auto& literal :
         {R"("unterminated)", R"("bad\q")", R"("bad\x41")", R"("trailing\)", "\"raw\nnewline\"", "\"raw\rreturn\""}) {
        std::string error;
        EXPECT_EQ(TextLoadStmt(ConfigText("label", literal), error), nullptr);
        EXPECT_FALSE(error.empty());
    }
}

TEST_F(IoTextDumpRoundTripTest, TestConfigOpRoundTrip)
{
    std::vector<std::pair<std::string, std::any>> attrs{
        {"vec_tile_shapes", std::vector<int64_t>{16, 32}},
        {"host.compile_timeout", int64_t{1000}},
        {"pass.cube_nbuffer_setting", std::map<int64_t, int64_t>{{-1, 2}, {3, 4}}},
        {"pass.cube_nbuffer_setting_by_func", std::map<std::string, int64_t>{{"DEFAULT", 4}, {"func8_0", 1}}}};
    auto config = std::make_shared<TensorOpStmt>(std::vector<VarPtr>{}, std::vector<VarPtr>{}, "OP_CONFIG",
                                                 std::vector<ExprPtr>{}, std::vector<VarPtr>{}, attrs, Sp());
    std::string dumped = TextDump(config);
    EXPECT_EQ(dumped.find("OP_CONFIG() token()"), 0);
    EXPECT_NE(dumped.find("#pass.cube_nbuffer_setting([[-1, 2], [3, 4]])"), std::string::npos);
    EXPECT_NE(dumped.find("#pass.cube_nbuffer_setting_by_func([[\"DEFAULT\", 4], [\"func8_0\", 1]])"),
              std::string::npos);
    std::string error;
    auto loaded = TextLoadStmt(dumped, error);
    ASSERT_TRUE(error.empty()) << error;
    auto op = std::dynamic_pointer_cast<const TensorOpStmt>(loaded);
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->opcode_, "OP_CONFIG");
    EXPECT_TRUE(op->args_.empty());
    EXPECT_TRUE(op->result_.empty());
    EXPECT_TRUE(op->tokens_.empty());
    EXPECT_TRUE(op->result_token_.empty());
    const std::any* intSetting = FindAttr(*op, "pass.cube_nbuffer_setting");
    const std::any* stringSetting = FindAttr(*op, "pass.cube_nbuffer_setting_by_func");
    ASSERT_NE(intSetting, nullptr);
    ASSERT_NE(stringSetting, nullptr);
    EXPECT_EQ(intSetting->type(), typeid(std::map<int64_t, int64_t>));
    EXPECT_EQ(stringSetting->type(), typeid(std::map<std::string, int64_t>));
    EXPECT_EQ(TextDump(loaded), dumped);
}

TEST_F(IoTextDumpRoundTripTest, TestConfigMapDuplicateKeys)
{
    std::string error;
    const std::string text = "OP_CONFIG() token() #ints([[3, 4], [-1, 2], [3, 8]]) "
                             "#strings([[\"func8_0\", 1], [\"DEFAULT\", 4], [\"func8_0\", 2]]);";
    auto loaded = TextLoadStmt(text, error);
    ASSERT_TRUE(error.empty()) << error;
    auto op = std::dynamic_pointer_cast<const TensorOpStmt>(loaded);
    ASSERT_NE(op, nullptr);
    const auto* ints = FindAttr(*op, "ints");
    const auto* strings = FindAttr(*op, "strings");
    ASSERT_NE(ints, nullptr);
    ASSERT_NE(strings, nullptr);
    using IntMap = std::map<int64_t, int64_t>;
    using StringMap = std::map<std::string, int64_t>;
    const auto* intMap = std::any_cast<IntMap>(ints);
    const auto* stringMap = std::any_cast<StringMap>(strings);
    ASSERT_NE(intMap, nullptr);
    ASSERT_NE(stringMap, nullptr);
    EXPECT_EQ(*intMap, (IntMap{{-1, 2}, {3, 8}}));
    EXPECT_EQ(*stringMap, (StringMap{{"DEFAULT", 4}, {"func8_0", 2}}));
    EXPECT_EQ(TextDump(loaded), "OP_CONFIG() token() #ints([[-1, 2], [3, 8]]) "
                                "#strings([[\"DEFAULT\", 4], [\"func8_0\", 2]]);");
}

TEST_F(IoTextDumpRoundTripTest, TestConfigListsRemainVectors)
{
    // Empty, flat, malformed-pair and non-integer-pair lists must remain vectors.
    for (const auto& value :
         {"[]", "[16, 32]", "[[1, 2], [3]]", "[[1, true]]", "[[\"a b\", true]]", "[[\"a b\", 1], [2, 3]]"}) {
        SCOPED_TRACE(value);
        std::string error;
        const auto text = ConfigText("values", value);
        auto loaded = TextLoadStmt(text, error);
        ASSERT_TRUE(error.empty()) << error;
        auto op = std::dynamic_pointer_cast<const TensorOpStmt>(loaded);
        ASSERT_NE(op, nullptr);
        const auto* attr = FindAttr(*op, "values");
        ASSERT_NE(attr, nullptr);
        ASSERT_EQ(attr->type(), typeid(std::vector<std::any>));
        EXPECT_EQ(TextDump(loaded), text);
    }
}

TEST_F(IoTextDumpRoundTripTest, TestRejectsNestedAttrValues)
{
    for (const auto& value : {"4", "true", "[1, 2]"}) {
        SCOPED_TRACE(value);
        std::string error;
        auto loaded = TextLoadStmt(ConfigText("settings", "#DEFAULT(" + std::string(value) + ")"), error);
        EXPECT_EQ(loaded, nullptr);
        EXPECT_FALSE(error.empty());
    }
}

TEST_F(IoTextDumpRoundTripTest, TestTileConfigOpRoundTrip)
{
    CubeTile cube;
    cube.m = {128, 128};
    cube.k = {64, 64, 32};
    cube.n = {128, 128};
    cube.enableSplitK = true;

    ConvTile conv;
    conv.tileL1Info = {1, 1, 64, 64, 8, 8, 32, 1};
    conv.setL0Tile = false;

    ConvBpTile convBp;
    convBp.tileL1Info = {16, 32, 64};
    convBp.tileL0Info = {8, 16, 32};

    DistTile dist;
    dist.row = {1, 2, 3};
    dist.col = {4, 5, 6};
    dist.rank = {7, 8, 9};
    dist.rankId = 0;

    std::vector<std::pair<std::string, std::any>> attrs{
        {"cube_tile_shapes", cube},
        {"conv_tile_shapes", conv},
        {"convbp_tile_shapes", convBp},
        {"dist_tile_shapes", dist},
    };
    auto config = std::make_shared<TensorOpStmt>(std::vector<VarPtr>{}, std::vector<VarPtr>{}, "OP_CONFIG",
                                                 std::vector<ExprPtr>{}, std::vector<VarPtr>{}, attrs, Sp());
    const std::string dumped = TextDump(config);
    EXPECT_NE(dumped.find("#cube_tile_shapes([128, 128, 64, 64, 32, 128, 128, 1])"), std::string::npos);
    EXPECT_NE(dumped.find("#conv_tile_shapes([1, 1, 64, 64, 8, 8, 32, 1, 0, 0, 0, 0, 0])"), std::string::npos);
    EXPECT_NE(dumped.find("#convbp_tile_shapes([16, 32, 64, 8, 16, 32])"), std::string::npos);
    EXPECT_NE(dumped.find("#dist_tile_shapes([1, 2, 3, 4, 5, 6, 7, 8, 9, 0])"), std::string::npos);
    EXPECT_EQ(dumped.find("CubeTile:"), std::string::npos);
    EXPECT_EQ(dumped.find("ConvTile:"), std::string::npos);
    EXPECT_EQ(dumped.find("ConvBpTile:"), std::string::npos);
    EXPECT_EQ(dumped.find("DistTile:"), std::string::npos);

    std::string error;
    auto loaded = TextLoadStmt(dumped, error);
    ASSERT_TRUE(error.empty()) << error;
    EXPECT_EQ(TextDump(loaded), dumped);
    auto op = std::dynamic_pointer_cast<const TensorOpStmt>(loaded);
    ASSERT_NE(op, nullptr);

    // Field layout is tested by IoTextTileTest; here verify typed IR restoration.
    const auto* cubeValue = FindAttr(*op, "cube_tile_shapes");
    const auto* convValue = FindAttr(*op, "conv_tile_shapes");
    const auto* convBpValue = FindAttr(*op, "convbp_tile_shapes");
    const auto* distValue = FindAttr(*op, "dist_tile_shapes");
    ASSERT_NE(cubeValue, nullptr);
    ASSERT_NE(convValue, nullptr);
    ASSERT_NE(convBpValue, nullptr);
    ASSERT_NE(distValue, nullptr);
    EXPECT_EQ(cubeValue->type(), typeid(CubeTile));
    EXPECT_EQ(convValue->type(), typeid(ConvTile));
    EXPECT_EQ(convBpValue->type(), typeid(ConvBpTile));
    EXPECT_EQ(distValue->type(), typeid(DistTile));
}

TEST_F(IoTextDumpRoundTripTest, TestTileDecodeErrors)
{
    std::string error;
    auto missing = TextLoadStmt(ConfigText("cube_tile_shapes", "[1, 2, 3, 4, 5, 6, 7]"), error);
    EXPECT_EQ(missing, nullptr);
    EXPECT_NE(error.find("cube_tile_shapes: CubeTile: expected 8 int64 values, got 7"), std::string::npos);
    EXPECT_EQ(error.find("cube_tile_shapes: cube_tile_shapes:"), std::string::npos);

    error.clear();
    auto badBool = TextLoadStmt(ConfigText("cube_tile_shapes", "[1, 2, 3, 4, 5, 6, 7, 2]"), error);
    EXPECT_EQ(badBool, nullptr);
    EXPECT_NE(error.find("cube_tile_shapes: CubeTile: enableSplitK must be 0 or 1, got 2"), std::string::npos);

    error.clear();
    auto badL0Flag = TextLoadStmt(ConfigText("conv_tile_shapes", "[1, 1, 64, 64, 8, 8, 32, 1, 0, 0, 0, 0, 2]"), error);
    EXPECT_EQ(badL0Flag, nullptr);
    EXPECT_NE(error.find("conv_tile_shapes: ConvTile: setL0Tile must be 0 or 1, got 2"), std::string::npos);

    error.clear();
    auto nonInteger = TextLoadStmt(ConfigText("cube_tile_shapes", "[1, 1, 1, 1, 1, 1, 1, true]"), error);
    EXPECT_EQ(nonInteger, nullptr);
    EXPECT_NE(error.find("cube_tile_shapes: expected int64 at index 7"), std::string::npos);
    error.clear();
    EXPECT_EQ(TextLoadStmt(ConfigText("conv_tile_shapes", "true"), error), nullptr);
    EXPECT_NE(error.find("conv_tile_shapes: expected an integer list"), std::string::npos);

    error.clear();
    EXPECT_EQ(TextLoadProgram("program #entry() #vec_tile(16) {\n}\n", error), nullptr);
    EXPECT_NE(error.find("vec_tile: expected a list of int64 values"), std::string::npos) << error;

    error.clear();
    EXPECT_EQ(TextLoadProgram("program #entry() #cube_tile([1, 2, 3]) {\n}\n", error), nullptr);
    EXPECT_NE(error.find("CubeTile: expected 8 int64 values, got 3"), std::string::npos) << error;
}

// ---- Function round-trip ----
TEST_F(IoTextDumpRoundTripTest, TestFunctionRoundTrip)
{
    std::string error;
    auto x = Var_("x");
    auto body = std::make_shared<ReturnStmt>(
        std::vector<ExprPtr>{std::make_shared<ConstInt>(42, DataType::INT32, Sp())}, Sp());
    auto func = std::make_shared<Function>("f", std::vector<VarPtr>{x}, std::vector<TypePtr>{Scalar(DataType::INT32)},
                                           body, Sp());
    std::string dumped = TextDump(func);
    EXPECT_NE(dumped.find("function f"), std::string::npos);
    EXPECT_NE(dumped.find("incast("), std::string::npos);
    EXPECT_NE(dumped.find("outcast("), std::string::npos);

    auto loaded = TextLoadFunction(dumped, error);
    EXPECT_TRUE(error.empty());
    EXPECT_EQ(TextDump(loaded), dumped);
}

// ---- Integer literal in a scalar position keeps its RawSymbolic* identity ----
TEST_F(IoTextDumpRoundTripTest, TestIntLiteralInScalarPositionKeepsRawSymbolicIdentity)
{
    std::string error;
    auto expr = TextLoadExpr("42", error);
    EXPECT_TRUE(error.empty());
    ASSERT_NE(expr, nullptr);
    EXPECT_NE(std::dynamic_pointer_cast<const npu::tile_fwk::RawSymbolicImmediate>(expr), nullptr);
}

// ---- For-stmt attrs keep the element types that consumers read with GetAttr ----
TEST_F(IoTextDumpRoundTripTest, TestForLoopAttrsKeepDeclaredTypes)
{
    std::string error;
    auto stmt = TextLoadStmt("for %i inrange 0, 4, 1 iter { } #_config_scope(Unsupported) "
                             "#_loop_conds([v0ge(i, 0), v0lt(i, 4)]) #unroll_times(2) { }",
                             error);
    EXPECT_TRUE(error.empty()) << error;
    auto forStmt = std::dynamic_pointer_cast<const ForStmt>(stmt);
    ASSERT_NE(forStmt, nullptr);
    EXPECT_NE(std::dynamic_pointer_cast<const npu::tile_fwk::RawSymbolicSymbol>(forStmt->loopVar_), nullptr);
    EXPECT_EQ(forStmt->StmtAttrGet<std::vector<npu::tile_fwk::SymbolicScalar>>("_loop_conds").size(), 2u);
    EXPECT_EQ(forStmt->StmtAttrGet<int>("unroll_times"), 2);
    EXPECT_NE(forStmt->StmtAttrGet<std::shared_ptr<npu::tile_fwk::ConfigScope>>("_config_scope"), nullptr);
}

// ---- The same name in two functions must not be bound to the same tensor ----
TEST_F(IoTextDumpRoundTripTest, TestSameNamedTensorInTwoFunctionsIsNotShared)
{
    std::string error;
    // The symbol table is per function: %x@0 of g must not be the %x@0 of f (same name and same rawmagic).
    const std::string
        text = "program #entry(f) {\n"
               "    function f incast(v0_logical_tensor %x@0 #dtype(float) #dynvalidshape([4, 8]) #offset([0, 0]) "
               "#shape([4, 8])) outcast() #entry(true) #type(Opaque) {\n"
               "        return %x@0;\n"
               "    }\n"
               "    function g incast(v0_logical_tensor %x@0 #dtype(int32_t) #dynvalidshape([2, 2]) #offset([0, 0]) "
               "#shape([2, 2])) outcast() #entry(false) #type(Opaque) {\n"
               "        return %x@0;\n"
               "    }\n"
               "}";
    auto program = TextLoadProgram(text, error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_NE(program, nullptr);
    EXPECT_EQ(TextDump(program), text);

    auto paramF = std::dynamic_pointer_cast<const npu::tile_fwk::LogicalTensor>(
        program->functions_.at("f")->params_.front());
    auto paramG = std::dynamic_pointer_cast<const npu::tile_fwk::LogicalTensor>(
        program->functions_.at("g")->params_.front());
    ASSERT_NE(paramF, nullptr);
    ASSERT_NE(paramG, nullptr);
    EXPECT_NE(paramF.get(), paramG.get());
    EXPECT_EQ(paramF->tensor->rawmagic, 0);
    EXPECT_EQ(paramG->tensor->rawmagic, 0);
    EXPECT_NE(paramF->tensor.get(), paramG->tensor.get());
}

// ---- Loop iter-args: a tensor iter-arg keeps its tensor, and `%none` resolves on reference ----
TEST_F(IoTextDumpRoundTripTest, TestLoopIterArgKeepsTensorIdentity)
{
    std::string error;
    const std::string
        text = "program #entry() {\n"
               "    function foo incast(v0_logical_tensor %x@0 #dtype(float) #dynvalidshape([32, 16]) #offset([0, 0]) "
               "#shape([32, 16]), v0_logical_tensor %out@1 #dtype(float) #dynvalidshape([32, 16]) #offset([0, 0]) "
               "#shape([32, 16])) outcast() #entry(false) #type(Opaque) {\n"
               "        int64_t %i_0, v0_logical_tensor %xv_0@2 #dtype(float) #dynvalidshape([v0min(v0max(v0sub(32, "
               "v0mul(loop_idx_10, 16)), 0), 16), 16]) #offset([0, 0]) #shape([16, 16]) = for %loop_idx_10 inrange 0, "
               "2, 1 iter { none %i = %none; v0_logical_tensor %xv@2 #dtype(float) #dynvalidshape([16, 16]) "
               "#offset([0, 0]) #shape([16, 16]) = %x@0; } #_config_scope(Unsupported) #_loop_conds([v0ge(loop_idx_10, "
               "0), v0lt(loop_idx_10, 2)]) #parallel(false) #submit_before_loop(false) #unroll_times(1) {\n"
               "            v0_logical_tensor %View_x@2 #dtype(float) #dynvalidshape([v0min(v0max(v0sub(32, "
               "v0mul(loop_idx_10, 16)), 0), 16), 16]) #offset([0, 0]) #shape([16, 16]) = !10000 VIEW(%x@0) token() "
               "#fromDynOffset([v0mul(loop_idx_10, 16), 0]) #fromOffset([0, 0]) #toValidShape([v0min(v0max(v0sub(32, "
               "v0mul(loop_idx_10, 16)), 0), 16), 16]);\n"
               "            v0_logical_tensor %out@1 #dtype(float) #dynvalidshape([32, 16]) #offset([0, 0]) "
               "#shape([32, 16]) = !10001 ASSEMBLE(%View_x@2) token() #toDynOffset([v0mul(loop_idx_10, 16), 0]) "
               "#toOffset([0, 0]) #dassemble(true) #parallel(false);\n"
               "            continue %loop_idx_10, %View_x@2;\n"
               "        }\n"
               "        return %x@0, %out@1;\n"
               "    }\n"
               "}";
    auto program = TextLoadProgram(text, error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_NE(program, nullptr);
    EXPECT_EQ(TextDump(program), text);

    auto func = program->functions_.at("foo");
    auto forStmt = std::dynamic_pointer_cast<const ForStmt>(func->body_->stmts_.front());
    ASSERT_NE(forStmt, nullptr);
    ASSERT_EQ(forStmt->iterArgs_.size(), 2U);
    EXPECT_EQ(forStmt->returnVars_.size(), 2U);

    // `none %i = %none`: the None sentinel has no var_def and is materialized when referenced.
    auto noneIterAsTensor = std::dynamic_pointer_cast<const npu::tile_fwk::LogicalTensor>(
        forStmt->iterArgs_[0]->iterVar_);
    EXPECT_EQ(noneIterAsTensor, nullptr);
    EXPECT_EQ(forStmt->iterArgs_[0]->iterVar_->name_, "i");
    auto noneInit = std::dynamic_pointer_cast<const Var>(forStmt->iterArgs_[0]->initValue_);
    ASSERT_NE(noneInit, nullptr);
    EXPECT_EQ(noneInit->name_, "none");

    // `v0_logical_tensor %xv@2 = %x@0`: the iter-arg keeps the @2 tensor, its init is the @0 param.
    auto tensorIterVar = std::dynamic_pointer_cast<const npu::tile_fwk::LogicalTensor>(forStmt->iterArgs_[1]->iterVar_);
    ASSERT_NE(tensorIterVar, nullptr);
    ASSERT_NE(tensorIterVar->tensor, nullptr);
    EXPECT_EQ(tensorIterVar->tensor->rawmagic, 2);
    auto tensorInit = std::dynamic_pointer_cast<const npu::tile_fwk::LogicalTensor>(forStmt->iterArgs_[1]->initValue_);
    ASSERT_NE(tensorInit, nullptr);
    ASSERT_NE(tensorInit->tensor, nullptr);
    EXPECT_EQ(tensorInit->tensor->rawmagic, 0);
}

TEST_F(IoTextDumpRoundTripTest, FailedLoadRestoresAmbientTile)
{
    auto scope = npu::tile_fwk::ConfigManagerNg::CurrentScope();
    auto currentVec = [&scope]() { return scope->GenerateTileShape().GetVecTile().tile; };
    const auto saved = currentVec();
    scope->AddValue("vec_tile_shapes", std::vector<int64_t>{32, 32});

    std::string error;
    EXPECT_EQ(TextLoadProgram("program #entry() #vec_tile([16, 16]) not_a_body {\n", error), nullptr);
    EXPECT_EQ(currentVec(), (std::vector<int64_t>{32, 32}));

    scope->AddValue("vec_tile_shapes", saved);
}

TEST_F(IoTextDumpRoundTripTest, ProgramHeaderRestoresCubeAndDistTile)
{
    auto scope = npu::tile_fwk::ConfigManagerNg::CurrentScope();
    const auto saved = scope->GenerateTileShape();

    std::string error;
    auto program = TextLoadProgram(
        "program #entry() #cube_tile([1, 2, 3, 4, 5, 6, 7, 1]) #dist_tile([1, 2, 3, 4, 5, 6, 7, 8, 9, 2]) {\n}\n",
        error);
    EXPECT_NE(program, nullptr) << error;

    const auto tileShape = scope->GenerateTileShape();
    const auto& cubeTile = tileShape.GetCubeTile();
    EXPECT_EQ(cubeTile.m[0], 1);
    EXPECT_EQ(cubeTile.m[1], 2);
    EXPECT_EQ(cubeTile.k[0], 3);
    EXPECT_EQ(cubeTile.k[2], 5);
    EXPECT_EQ(cubeTile.n[0], 6);
    EXPECT_EQ(cubeTile.n[1], 7);
    EXPECT_TRUE(cubeTile.enableSplitK);

    const auto& distTile = tileShape.GetDistTile();
    EXPECT_EQ(distTile.row[0], 1);
    EXPECT_EQ(distTile.col[0], 4);
    EXPECT_EQ(distTile.rank[0], 7);
    EXPECT_EQ(distTile.rankId, 2);

    scope->AddValue("vec_tile_shapes", saved.GetVecTile().tile);
    scope->AddValue("cube_tile_shapes", saved.GetCubeTile());
    scope->AddValue("dist_tile_shapes", saved.GetDistTile());
}

TEST_F(IoTextDumpRoundTripTest, ValidShapeAttrKeepsSymbolicList)
{
    const std::string text = "program #entry(f) {\n"
                             "    function f incast() outcast() #entry(true) #type(Opaque) {\n"
                             "        v0_logical_tensor %c@0 #dtype(float) #dynvalidshape([32, 32]) #offset([0, 0]) "
                             "#shape([32, 32]) = "
                             "!10000 VEC_DUP() token() #SCALAR(v0elem(float, 0.0)) #op_attr_shape([32, 32]) "
                             "#op_attr_validShape([32, 32]);\n"
                             "        return %c@0;\n"
                             "    }\n"
                             "}";
    std::string error;
    auto program = TextLoadProgram(text, error);
    ASSERT_NE(program, nullptr) << error;
    EXPECT_EQ(TextDump(program), text);
}

// A pypto_pro statement that is only a variable name has no target and must survive the text round-trip.
TEST_F(IoTextDumpRoundTripTest, ProBareVariableStatementRoundTrip)
{
    const std::string text = TextDump(pypto::test::create_ir::CreateProBareVariableFunction());
    EXPECT_NE(text.find("%m_0;"), std::string::npos) << text;
    EXPECT_NE(text.find("#type(pro)"), std::string::npos) << text;
    std::string error;
    const auto loaded = TextLoadFunction(text, error);
    ASSERT_NE(loaded, nullptr) << error;
    const auto bare = loaded->body_->stmts_[2];
    ASSERT_NE(bare, nullptr);
    const auto assign = As<AssignStmt>(bare);
    ASSERT_NE(assign, nullptr);
    EXPECT_TRUE(assign->targets_.empty());
    EXPECT_EQ(text, TextDump(loaded));
}

// A dynamic shape symbol is declared by the signature only, and loads as an int64_t variable.
TEST_F(IoTextDumpRoundTripTest, ProDynamicShapeSymbolRoundTrip)
{
    const std::string text = TextDump(pypto::test::create_ir::CreateProDynamicSymbolFunction());
    std::string error;
    const auto loaded = TextLoadFunction(text, error);
    ASSERT_NE(loaded, nullptr) << error;
    const auto value = As<Var>(As<AssignStmt>(loaded->body_->stmts_[0])->value_);
    ASSERT_NE(value, nullptr);
    EXPECT_EQ(value->name_, "__pypto_dyn_a_0");
    EXPECT_EQ(As<ScalarType>(value->GetType())->dtype_, ir::DataType::INT64);
    EXPECT_EQ(text, TextDump(loaded));
}

// A pypto_pro name that the signature does not declare keeps raising.
TEST_F(IoTextDumpRoundTripTest, ProUndefinedNameIsRejected)
{
    const std::string text = TextDump(pypto::test::create_ir::CreateProUndefinedNameFunction());
    std::string error;
    const auto loaded = TextLoadFunction(text, error);
    EXPECT_EQ(loaded, nullptr);
    EXPECT_NE(error.find("Unknown var name: undefined_0"), std::string::npos) << error;
}

// Non-finite float literals (inf/nan) must survive text round-trip.
TEST_F(IoTextDumpRoundTripTest, NonFiniteScalarAttrRoundTrip)
{
    std::vector<std::pair<std::string, std::any>> attrs{{"probe", -std::numeric_limits<double>::infinity()},
                                                        {"probe2", std::numeric_limits<double>::quiet_NaN()}};
    auto stmt = std::make_shared<TensorOpStmt>(std::vector<VarPtr>{}, std::vector<VarPtr>{}, "OP_CONFIG",
                                               std::vector<ExprPtr>{}, std::vector<VarPtr>{}, attrs, Sp());
    const auto dump = TextDump(stmt);
    EXPECT_NE(dump.find("#probe(-inf)"), std::string::npos) << dump;
    EXPECT_NE(dump.find("#probe2(nan)"), std::string::npos) << dump;
    EXPECT_EQ(dump.find("-inf.0"), std::string::npos) << dump;

    const auto path = std::filesystem::temp_directory_path() / "pypto_nonfinite_scalar.pypto";
    {
        std::ofstream out(path);
        ASSERT_TRUE(out.good()) << path;
        out << dump;
    }
    std::string fromFile;
    {
        std::ifstream in(path);
        ASSERT_TRUE(in.good()) << path;
        std::stringstream buffer;
        buffer << in.rdbuf();
        fromFile = buffer.str();
    }
    std::filesystem::remove(path);

    std::string error;
    auto reloaded = TextLoadStmt(fromFile, error);
    ASSERT_NE(reloaded, nullptr) << error;
    EXPECT_EQ(TextDump(reloaded), fromFile);
}

TEST_F(IoTextDumpRoundTripTest, RawTensorRoundTrip)
{
    const auto path = std::filesystem::path(IO_TEXT_TEST_DATA_DIR) / "rawtensor_format.pypto";
    std::ifstream in(path);
    ASSERT_TRUE(in.good()) << path;
    std::stringstream buffer;
    buffer << in.rdbuf();
    std::string error;
    auto program = TextLoadProgram(buffer.str(), error);
    ASSERT_NE(program, nullptr) << error;
    auto func = program->functions_.at("rawtensor");
    ASSERT_EQ(func->params_.size(), 2u);
    auto weight = std::dynamic_pointer_cast<const npu::tile_fwk::LogicalTensor>(func->params_[0]);
    auto alias = std::dynamic_pointer_cast<const npu::tile_fwk::LogicalTensor>(func->params_[1]);
    ASSERT_NE(weight, nullptr);
    ASSERT_NE(alias, nullptr);
    ASSERT_NE(weight->tensor, nullptr);
    ASSERT_NE(alias->tensor, nullptr);
    EXPECT_EQ(weight->tensor.get(), alias->tensor.get());
    EXPECT_EQ(weight->tensor->format, npu::tile_fwk::TileOpFormat::TILEOP_NZ);

    auto seq = std::dynamic_pointer_cast<const SeqStmts>(func->body_);
    ASSERT_NE(seq, nullptr);
    std::shared_ptr<const npu::tile_fwk::LogicalTensor> viewOut;
    for (const auto& stmt : seq->stmts_) {
        auto tensorStmt = std::dynamic_pointer_cast<const TensorOpStmt>(stmt);
        if (tensorStmt != nullptr && !tensorStmt->result_.empty() && tensorStmt->result_[0]->name_ == "0_3") {
            viewOut = std::dynamic_pointer_cast<const npu::tile_fwk::LogicalTensor>(tensorStmt->result_[0]);
        }
    }
    ASSERT_NE(viewOut, nullptr);
    ASSERT_NE(viewOut->tensor, nullptr);
    EXPECT_TRUE(viewOut->tensor->symbol.empty());
}

TEST_F(IoTextDumpRoundTripTest, InplaceConfigRoundTrip)
{
    const auto path = std::filesystem::path(IO_TEXT_TEST_DATA_DIR) / "inplace_config.pypto";
    std::ifstream in(path);
    ASSERT_TRUE(in.good()) << path;
    std::stringstream buffer;
    buffer << in.rdbuf();
    std::string error;
    auto program = TextLoadProgram(buffer.str(), error);
    ASSERT_NE(program, nullptr) << error;
    auto func = program->functions_.at("inplace");
    auto seq = std::dynamic_pointer_cast<const SeqStmts>(func->body_);
    ASSERT_NE(seq, nullptr);

    const TensorOpStmt* config = nullptr;
    std::shared_ptr<const npu::tile_fwk::Operation> axpyOperation;
    for (const auto& stmt : seq->stmts_) {
        auto tensorStmt = std::dynamic_pointer_cast<const TensorOpStmt>(stmt);
        if (tensorStmt == nullptr) {
            continue;
        }
        if (tensorStmt->opcode_ == "OP_CONFIG") {
            config = tensorStmt.get();
        } else if (tensorStmt->opcode_ == "AXPY") {
            axpyOperation = std::dynamic_pointer_cast<const npu::tile_fwk::Operation>(stmt);
        }
    }
    ASSERT_NE(config, nullptr);
    ASSERT_NE(axpyOperation, nullptr);

    using Int64Map = std::map<int64_t, int64_t>;
    const std::any* reuse = nullptr;
    for (const auto& [name, value] : config->attrs_) {
        if (name == "pass.cube_l1_reuse_setting") {
            reuse = &value;
        }
    }
    ASSERT_NE(reuse, nullptr);
    ASSERT_EQ(reuse->type(), typeid(Int64Map));
    EXPECT_TRUE(std::any_cast<Int64Map>(*reuse).empty());

    const auto attrs = axpyOperation->GetAllAttribute();
    const auto inplaceIt = attrs.find("inplace_info");
    ASSERT_NE(inplaceIt, attrs.end());
    ASSERT_EQ(inplaceIt->second.type(), typeid(npu::tile_fwk::OpAttrInplaceDict));
    ASSERT_EQ(std::any_cast<npu::tile_fwk::OpAttrInplaceDict>(inplaceIt->second).size(), 1u);
    EXPECT_EQ(std::any_cast<npu::tile_fwk::OpAttrInplaceDict>(inplaceIt->second).at(0), 0);
}

namespace {

void ExpectExprTextRoundTrip(const ExprPtr& original)
{
    const std::string text = TextDump(original);
    SCOPED_TRACE(text);
    std::string error;
    auto loaded = TextLoadExpr(text, error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_NE(loaded, nullptr);
    EXPECT_EQ(TextDump(loaded), text);
}

void ExpectTypeTextRoundTrip(const TypePtr& original)
{
    const std::string text = TextDumpType(original);
    SCOPED_TRACE(text);
    std::string error;
    auto loaded = TextLoadType(text, error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_NE(loaded, nullptr);
    EXPECT_EQ(TextDumpType(loaded), text);
}

void ExpectStmtTextRoundTrip(const StmtPtr& original)
{
    const std::string text = TextDump(original);
    SCOPED_TRACE(text);
    std::string error;
    auto loaded = TextLoadStmt(text, error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_NE(loaded, nullptr);
    EXPECT_EQ(TextDump(loaded), text);
}

void ExpectProgramTextRoundTrip(const ProgramPtr& original)
{
    const std::string text = TextDump(original);
    SCOPED_TRACE(text);
    std::string error;
    auto loaded = TextLoadProgram(text, error);
    ASSERT_TRUE(error.empty()) << error;
    ASSERT_NE(loaded, nullptr);
    EXPECT_EQ(TextDump(loaded), text);
}

} // namespace

TEST_F(IoTextDumpRoundTripTest, TypeGrammarCoverageRoundTrip)
{
    const std::vector<DataType> dtypes{
        DataType::BOOL,      DataType::INT4,    DataType::INT8,    DataType::INT16,     DataType::INT32,
        DataType::INT64,     DataType::UINT4,   DataType::UINT8,   DataType::UINT16,    DataType::UINT32,
        DataType::UINT64,    DataType::FP16,    DataType::FP32,    DataType::FP64,      DataType::BF16,
        DataType::FP8E4M3FN, DataType::FP8E5M2, DataType::FP8E8M0, DataType::FP8E6M2,   DataType::FP4E2M1,
        DataType::FP4E1M2,   DataType::HF4,     DataType::HF8,     DataType::HF4_SCALE,
    };
    for (auto dtype : dtypes) {
        SCOPED_TRACE(dtype.ToString());
        std::string error;
        auto loaded = As<ScalarType>(TextLoadType(TextDumpType(std::make_shared<ScalarType>(dtype)), error));
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_NE(loaded, nullptr);
        EXPECT_EQ(loaded->dtype_, dtype);
    }

    const std::vector<MemorySpace> spaces{
        MemorySpace::DDR,       MemorySpace::Vec,        MemorySpace::Mat,   MemorySpace::Left,
        MemorySpace::Right,     MemorySpace::Scaling,    MemorySpace::Acc,   MemorySpace::Bias,
        MemorySpace::ScaleLeft, MemorySpace::ScaleRight, MemorySpace::Local,
    };
    for (auto space : spaces) {
        SCOPED_TRACE(MemorySpaceToString(space));
        std::string error;
        auto loaded = As<PtrType>(TextLoadType(TextDumpType(std::make_shared<PtrType>(DataType::FP16, space)), error));
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_NE(loaded, nullptr);
        EXPECT_EQ(loaded->memorySpace_, space);
    }
    ExpectTypeTextRoundTrip(std::make_shared<PtrType>(
        std::make_shared<PtrType>(Scalar(DataType::INT32), MemorySpace::Local), MemorySpace::Vec));

    const std::vector<SimtGroupKind> groupKinds{
        SimtGroupKind::ThreadBlock,
        SimtGroupKind::ThreadBlockTile,
        SimtGroupKind::CoalescedGroup,
        SimtGroupKind::GridGroup,
    };
    for (auto kind : groupKinds) {
        std::string error;
        auto loaded = As<SimtGroupType>(TextLoadType(TextDumpType(std::make_shared<SimtGroupType>(kind)), error));
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_NE(loaded, nullptr);
        EXPECT_EQ(loaded->kind_, kind);
    }

    ExpectTypeTextRoundTrip(std::make_shared<TupleType>(std::vector<TypePtr>{}));
    ExpectTypeTextRoundTrip(
        std::make_shared<ArrayType>(std::make_shared<ArrayType>(std::make_shared<ScalarType>(DataType::UINT16), 2), 4));
    for (auto kind : {TokenKind::NORMAL, TokenKind::READ, TokenKind::WRITE}) {
        std::string error;
        auto loaded = As<TokenType>(TextLoadType(TextDumpType(GetTokenType(kind)), error));
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_NE(loaded, nullptr);
        EXPECT_EQ(loaded->kind_, kind);
    }

    const std::vector<ExprPtr> shape{std::make_shared<ConstInt>(4, DataType::INT64, Sp()),
                                     std::make_shared<ConstInt>(8, DataType::INT64, Sp())};
    const std::vector<Layout> layouts{
        Layout::ND,
        Layout::DN,
        Layout::NZ,
        Layout::ZN,
        Layout::NN,
        Layout::ZZ,
        Layout::NC1HWC0,
        Layout::NDC1HWC0,
        Layout::FRACTAL_Z,
        Layout::FRACTAL_Z_3D,
        Layout::NCHW,
        Layout::NCDHW,
        Layout::HIF4_A_ZZ,
        Layout::HIF4_B_NN,
        Layout::HIF4_SCALE_ND,
        Layout::HIF4_SCALE_DN,
    };
    for (auto layout : layouts) {
        auto type = std::make_shared<TensorType>(shape, DataType::FP32, std::nullopt,
                                                 TensorView(std::vector<ExprPtr>{}, layout));
        std::string error;
        auto loaded = As<TensorType>(TextLoadType(TextDumpType(type), error));
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_NE(loaded, nullptr);
        EXPECT_EQ(loaded->tensor_view_.layout, layout);
        if (layout == Layout::ND || layout == Layout::NCHW || layout == Layout::NCDHW) {
            ASSERT_EQ(loaded->tensor_view_.stride.size(), 2U);
            EXPECT_EQ(As<ConstInt>(loaded->tensor_view_.stride[0])->value_, 8);
            EXPECT_EQ(As<ConstInt>(loaded->tensor_view_.stride[1])->value_, 1);
        } else {
            EXPECT_TRUE(loaded->tensor_view_.stride.empty());
        }
    }
    auto base = std::make_shared<Var>("base", std::make_shared<PtrType>(DataType::FP32), Sp());
    auto explicitTensor = std::make_shared<TensorType>(
        shape, DataType::FP32, std::nullopt,
        TensorView(std::vector<ExprPtr>{std::make_shared<ConstInt>(8, DataType::INT64, Sp()),
                                        std::make_shared<ConstInt>(1, DataType::INT64, Sp())},
                   Layout::NZ, base));
    {
        const std::string text = TextDumpType(explicitTensor);
        SCOPED_TRACE(text);
        std::string error;
        auto loaded = As<TensorType>(TextLoadType(text, error));
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_NE(loaded, nullptr);
        EXPECT_EQ(TextDumpType(loaded), text);
        EXPECT_EQ(loaded->tensor_view_.layout, Layout::NZ);
        EXPECT_EQ(loaded->tensor_view_.stride.size(), 2U);
        ASSERT_TRUE(loaded->tensor_view_.ptr.has_value());
        auto loadedBase = std::dynamic_pointer_cast<const Var>(loaded->tensor_view_.ptr.value());
        ASSERT_NE(loadedBase, nullptr);
        EXPECT_EQ(loadedBase->name_, "base");
    }

    TileView tileView(std::vector<ExprPtr>{std::make_shared<ConstInt>(4, DataType::INT64, Sp()),
                                           std::make_shared<ConstInt>(8, DataType::INT64, Sp())});
    ExpectTypeTextRoundTrip(
        std::make_shared<TileType>(shape, DataType::FP16, std::nullopt, std::optional<TileView>(tileView)));
    const std::vector<HardwareInfo> hardwareInfos{
        HardwareInfo(),
        HardwareInfo(TileLayout::none_box, TileLayout::none_box, 16, TilePad::zero, CompactMode::null),
        HardwareInfo(TileLayout::row_major, TileLayout::col_major, 64, TilePad::max, CompactMode::row_plus_one),
        HardwareInfo(TileLayout::col_major, TileLayout::row_major, 128, TilePad::min, CompactMode::normal),
    };
    for (const auto& hardware : hardwareInfos) {
        ExpectTypeTextRoundTrip(
            std::make_shared<TileType>(shape, DataType::FP16, std::nullopt, std::nullopt, hardware));
    }
    for (auto convLayout : {Layout::NDC1HWC0, Layout::FRACTAL_Z}) {
        HardwareInfo hardware;
        hardware.convLayout = static_cast<int>(convLayout);
        auto type = std::make_shared<TileType>(shape, DataType::FP16, std::nullopt, std::nullopt, hardware);
        std::string error;
        auto loaded = As<TileType>(TextLoadType(TextDumpType(type), error));
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_NE(loaded, nullptr);
        ASSERT_TRUE(loaded->hardwareInfo_.has_value());
        EXPECT_EQ(loaded->hardwareInfo_->convLayout, static_cast<int>(convLayout));
    }
    auto fullTile = TileType(shape, DataType::FP16, std::nullopt, std::optional<TileView>(tileView),
                             std::optional<HardwareInfo>(hardwareInfos[2]));
    ExpectTypeTextRoundTrip(std::make_shared<MutexTileType>(fullTile, 2));
}

TEST_F(IoTextDumpRoundTripTest, ExpressionValueGrammarRoundTrip)
{
    for (double value : {0.0, -0.0, 0.1, 1.0, -1.25, 1.25e-7, 1.2345678901234567, 1.2345678901234567e120,
                         -2.2250738585072014e-308, std::numeric_limits<double>::denorm_min(),
                         std::numeric_limits<double>::max(), std::numeric_limits<double>::lowest()}) {
        SCOPED_TRACE(value);
        auto original = std::make_shared<ConstFloat>(value, DataType::FP64, Sp());
        ExpectExprTextRoundTrip(original);
        std::string error;
        auto loaded = std::dynamic_pointer_cast<const ConstFloat>(TextLoadExpr(TextDump(original), error));
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_NE(loaded, nullptr);
        EXPECT_EQ(loaded->value_, value);
        EXPECT_EQ(std::signbit(loaded->value_), std::signbit(value));
    }

    auto originalCall = std::make_shared<Call>(
        "coverage.op",
        std::vector<ExprPtr>{
            npu::tile_fwk::SymbolicScalar(1).AsExpr(),
            std::make_shared<MakeTuple>(std::vector<ExprPtr>{std::make_shared<ConstBool>(true, Sp())}, Sp())},
        std::vector<std::pair<std::string, std::any>>{
            {"flag", true},
            {"text", std::string("line\nquote\"slash\\")},
            {"callee", std::string("helper")},
            {"field", std::string("field_name")},
            {"name", std::string("not a name")},
            {"dtype", DataType::FP8E6M2},
            {"memory", MemorySpace::ScaleLeft},
            {"type", TypePtr(std::make_shared<ArrayType>(std::make_shared<ScalarType>(DataType::INT32), 2))},
            {"ints", std::vector<int>{1, -2}},
            {"fields", std::vector<std::string>{"first", "needs quotes"}},
        },
        GetUnknownType(), Sp());
    ExpectExprTextRoundTrip(originalCall);

    auto kwargsOnlyCall = std::make_shared<Call>("coverage.kwargs", std::vector<ExprPtr>{},
                                                 std::vector<std::pair<std::string, std::any>>{
                                                     {"field", std::string("field_name")},
                                                     {"flag", true},
                                                     {"name", std::string("not a name")},
                                                     {"strings", std::vector<std::string>{"", "needs quotes"}},
                                                 },
                                                 GetUnknownType(), Sp());
    ExpectExprTextRoundTrip(kwargsOnlyCall);

    auto symbolic = npu::tile_fwk::SymbolicScalar("shape")
                        .Add(npu::tile_fwk::SymbolicScalar(1))
                        .Mul(npu::tile_fwk::SymbolicScalar(2));
    ExpectExprTextRoundTrip(symbolic.AsExpr());
    auto logical = npu::tile_fwk::SymbolicScalar("shape").And(npu::tile_fwk::SymbolicScalar("other"));
    EXPECT_NE(TextDump(logical.AsExpr()).find("v0and(shape, other)"), std::string::npos);
    ExpectExprTextRoundTrip(logical.AsExpr());
}

TEST_F(IoTextDumpRoundTripTest, AttributeValueGrammarRoundTrip)
{
    const std::vector<std::pair<std::string, std::any>> attrs{
        {"i", 1},
        {"u64", uint64_t{2}},
        {"d", 1.25},
        {"f", 2.5F},
        {"ints", std::vector<int>{1, -2}},
        {"doubles", std::vector<double>{0.0, -2.5, 65536.0}},
        {"pairs", std::vector<std::pair<std::string, std::string>>{{"a", "b c"}, {"d e", "f"}}},
    };
    auto op = std::make_shared<TensorOpStmt>(std::vector<VarPtr>{}, std::vector<VarPtr>{}, "TENSOR_OP",
                                             std::vector<ExprPtr>{}, std::vector<VarPtr>{}, attrs, Sp());
    ExpectStmtTextRoundTrip(op);
}

TEST_F(IoTextDumpRoundTripTest, ProgramAndFunctionGrammarRoundTrip)
{
    const std::vector<FunctionType> types{
        FunctionType::OPAQUE,       FunctionType::ORCHESTRATION,    FunctionType::IN_CORE,
        FunctionType::HELPER,       FunctionType::SIMT_VF,          FunctionType::SIMT_CALLEE,
        FunctionType::SIMT_KERNEL,  FunctionType::SIMD_VF,          FunctionType::SIMD_CALLEE,
        FunctionType::SIMD_TILE_VF, FunctionType::SIMD_TILE_CALLEE, FunctionType::AICPU_KERNEL,
    };
    const auto emptyBody = std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, Sp());
    for (auto type : types) {
        auto function = std::make_shared<Function>("kernel", std::vector<VarPtr>{}, std::vector<TypePtr>{}, emptyBody,
                                                   Sp(), type);
        std::string error;
        auto loaded = TextLoadFunction(TextDump(function), error);
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_NE(loaded, nullptr);
        EXPECT_EQ(loaded->funcType_, type);
    }

    npu::tile_fwk::ConfigScopePtr scope;
    {
        npu::tile_fwk::ConfigManagerNg::JitScopeGuard guard(
            "io_text_function_scope",
            std::map<std::string, std::any>{{"vec_tile_shapes", std::vector<int64_t>{16, 32}}});
        scope = npu::tile_fwk::ConfigManagerNg::CurrentScope();
    }
    auto scoped = std::make_shared<Function>("scoped", std::vector<VarPtr>{}, std::vector<TypePtr>{}, emptyBody, Sp(),
                                             FunctionType::OPAQUE, false,
                                             std::vector<std::pair<std::string, std::any>>{{"_config_scope", scope}});
    EXPECT_NE(TextDump(scoped).find("#_scope_vec_tile([16, 32])"), std::string::npos);
    {
        const auto program = std::make_shared<Program>(std::vector<FunctionPtr>{scoped}, "coverage", Sp());
        const std::string text = TextDump(program);
        SCOPED_TRACE(text);
        std::string error;
        auto loaded = TextLoadProgram(text, error);
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_NE(loaded, nullptr);
        EXPECT_EQ(TextDump(loaded), text);
        ASSERT_NE(loaded->GetFunction("scoped"), nullptr);
        EXPECT_NE(loaded->GetFunction("scoped")->GetAttr<npu::tile_fwk::ConfigScopePtr>(
                      "_config_scope", npu::tile_fwk::ConfigScopePtr{}),
                  nullptr);
    }

    ExpectProgramTextRoundTrip(std::make_shared<Program>(std::vector<FunctionPtr>{}, "empty", Sp()));

    auto box = std::make_shared<StructType>("Box",
                                            std::vector<StructField>{StructField{"count", Scalar(DataType::INT64)}});
    auto call = std::make_shared<Call>("make_box", std::vector<ExprPtr>{},
                                       std::vector<std::pair<std::string, std::any>>{{"result_type", TypePtr(box)}},
                                       GetUnknownType(), Sp());
    auto factory = std::make_shared<Function>("factory", std::vector<VarPtr>{}, std::vector<TypePtr>{},
                                              std::make_shared<AssignStmt>(std::vector<VarPtr>{}, call, Sp()), Sp(),
                                              FunctionType::OPAQUE, false);
    auto entry = std::make_shared<Function>(
        "main", std::vector<VarPtr>{}, std::vector<TypePtr>{Scalar(DataType::INT64)},
        std::make_shared<ReturnStmt>(std::vector<ExprPtr>{npu::tile_fwk::SymbolicScalar(1).AsExpr()}, Sp()), Sp(),
        FunctionType::IN_CORE, true);
    auto program = std::make_shared<Program>(std::vector<FunctionPtr>{factory, entry}, "coverage", Sp());
    ExpectProgramTextRoundTrip(program);
    {
        std::string error;
        auto loaded = TextLoadProgram(TextDump(program), error);
        ASSERT_TRUE(error.empty()) << error;
        ASSERT_NE(loaded, nullptr);
        EXPECT_EQ(loaded->structTypes_.size(), 1U);
        EXPECT_NE(loaded->structTypes_.find("Box"), loaded->structTypes_.end());
        ASSERT_NE(loaded->GetFunction("main"), nullptr);
        EXPECT_TRUE(loaded->GetFunction("main")->entry_);
        ASSERT_NE(loaded->GetFunction("factory"), nullptr);
        EXPECT_FALSE(loaded->GetFunction("factory")->entry_);
    }

    ExpectProgramTextRoundTrip(std::make_shared<Program>(
        std::vector<FunctionPtr>{pypto::test::create_ir::CreateIoTextSyntaxCoverageFunction()}, "coverage", Sp()));
}

// ---- Basic coverage for external StructType declarations ----
TEST_F(IoTextDumpRoundTripTest, TestProgramDumpsExternalStructDeclarations)
{
    auto channel = std::make_shared<StructType>("Channel", std::vector<StructField>{}, Sp(), /*is_external=*/true);
    auto empty = std::make_shared<StructType>("PlanEmpty", std::vector<StructField>{});
    auto plan = std::make_shared<StructType>(
        "Plan", std::vector<StructField>{StructField{"ch", channel}, StructField{"empty", empty}});
    auto planVar = std::make_shared<Var>("plan", std::make_shared<PtrType>(plan), Sp());
    auto zero = std::make_shared<ConstInt>(0, DataType::INT64, Sp());
    auto body = std::make_shared<AssignStmt>(std::vector<VarPtr>{planVar}, zero, Sp());
    auto func = std::make_shared<Function>("dump", std::vector<VarPtr>{}, std::vector<TypePtr>{}, body, Sp(),
                                           FunctionType::OPAQUE, true);
    auto program = std::make_shared<Program>(std::vector<FunctionPtr>{func}, "program", Sp());

    const std::string text = TextDump(program);
    // Bodyless = opaque external struct; a present empty body means an internal empty struct.
    EXPECT_NE(text.find("    struct<Channel>;\n"), std::string::npos) << text;
    EXPECT_EQ(text.find("struct<Channel> {"), std::string::npos) << text;
    EXPECT_NE(text.find("    struct<PlanEmpty> {\n"), std::string::npos) << text;

    std::string error;
    auto loaded = TextLoadProgram(text, error);
    ASSERT_NE(loaded, nullptr) << error;
    EXPECT_TRUE(error.empty()) << error;
    EXPECT_EQ(TextDump(loaded), text);
    EXPECT_TRUE(loaded->structTypes_.at("Channel")->is_external_);
    EXPECT_FALSE(loaded->structTypes_.at("PlanEmpty")->is_external_);

    // External status is part of equality/hash, and layout queries reject external structs.
    auto internalSame = std::make_shared<StructType>("Channel", std::vector<StructField>{});
    EXPECT_FALSE(structural_equal(channel, internalSame));
    EXPECT_NE(structural_hash(channel), structural_hash(internalSame));
    EXPECT_THROW((void)SizeOf(channel), ValueError);
}

} // namespace ir
} // namespace pypto
