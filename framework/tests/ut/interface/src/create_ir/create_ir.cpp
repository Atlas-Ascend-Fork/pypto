/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "create_ir/create_ir.h"

#include <any>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ir/expr.h"
#include "ir/memory_space.h"
#include "ir/memref.h"
#include "ir/scalar_expr.h"
#include "ir/scalar_expr_ops.h"
#include "ir/type.h"

namespace pypto {
namespace test {
namespace create_ir {
namespace {

using Kwargs = std::vector<std::pair<std::string, std::any>>;

ir::TypePtr Scalar(ir::DataType dtype) { return std::make_shared<const ir::ScalarType>(dtype); }

ir::VarPtr Var(const std::string& name, const ir::TypePtr& type)
{
    return std::make_shared<const ir::Var>(name, type, ir::Span::Unknown());
}

ir::TypePtr WindowRef()
{
    static const auto windowType = std::make_shared<const ir::StructType>("Window", std::vector<ir::StructField>{},
                                                                          ir::Span::Unknown(), true);
    return std::make_shared<const ir::PtrType>(windowType, ir::MemorySpace::DDR);
}

ir::ExprPtr Int(int64_t value, ir::DataType dtype = ir::DataType::INT32)
{
    return std::make_shared<const ir::ConstInt>(value, dtype, ir::Span::Unknown());
}

ir::TypePtr Tile(ir::DataType dtype = ir::DataType::FP32)
{
    std::vector<ir::ExprPtr> shape{Int(64, ir::DataType::INT64), Int(64, ir::DataType::INT64)};
    return std::make_shared<const ir::TileType>(shape, dtype);
}

ir::TypePtr TileWithValidShape(const ir::ExprPtr& validRow, const ir::ExprPtr& validCol)
{
    std::vector<ir::ExprPtr> shape{Int(64, ir::DataType::INT64), Int(64, ir::DataType::INT64)};
    ir::TileView view({validRow, validCol});
    return std::make_shared<const ir::TileType>(shape, ir::DataType::FP32, std::nullopt,
                                                std::optional<ir::TileView>(view));
}

ir::TypePtr TileWithValidShape(int64_t validRow, int64_t validCol)
{
    return TileWithValidShape(Int(validRow, ir::DataType::INT64), Int(validCol, ir::DataType::INT64));
}

ir::TypePtr Tensor(ir::DataType dtype = ir::DataType::FP32, int64_t rows = 64, int64_t cols = 64)
{
    auto ptr = Var("base", std::make_shared<const ir::PtrType>(dtype));
    ir::TensorView view({}, ir::Layout::ND, ptr);
    return std::make_shared<const ir::TensorType>(std::vector<int64_t>{rows, cols}, dtype,
                                                  std::optional<ir::MemRefPtr>(std::nullopt),
                                                  std::optional<ir::TensorView>(view));
}

ir::CallPtr Call(const std::string& name, std::vector<ir::ExprPtr> args, const ir::TypePtr& result = ir::GetNoneType(),
                 Kwargs kwargs = {})
{
    return std::make_shared<const ir::Call>(name, std::move(args), std::move(kwargs), result, ir::Span::Unknown());
}

ir::StmtPtr Seq(std::vector<ir::StmtPtr> stmts)
{
    return std::make_shared<const ir::SeqStmts>(std::move(stmts), ir::Span::Unknown());
}

ir::StmtPtr Assign(std::vector<ir::VarPtr> targets, ir::ExprPtr value)
{
    return std::make_shared<const ir::AssignStmt>(std::move(targets), std::move(value), ir::Span::Unknown());
}

ir::FunctionPtr Function(const std::string& name, std::vector<ir::VarPtr> params, std::vector<ir::TypePtr> returns,
                         ir::StmtPtr body, ir::FunctionType type = ir::FunctionType::IN_CORE,
                         std::vector<std::pair<std::string, std::any>> attrs = {})
{
    return std::make_shared<const ir::Function>(name, std::move(params), std::move(returns), std::move(body),
                                                ir::Span::Unknown(), type, true, std::move(attrs));
}

ir::ProgramPtr Program(std::vector<ir::FunctionPtr> functions)
{
    return std::make_shared<const ir::Program>(std::move(functions), "test_program", ir::Span::Unknown());
}

} // namespace

ir::FunctionPtr CreateScalarFunction()
{
    auto x = Var("x", Scalar(ir::DataType::INT32));
    auto y = Var("y", Scalar(ir::DataType::INT32));
    auto z = Var("z", Scalar(ir::DataType::INT32));
    auto body = Seq({Assign({z}, ir::MakeAdd(x, y)),
                     std::make_shared<const ir::ReturnStmt>(std::vector<ir::ExprPtr>{z}, ir::Span::Unknown())});
    return Function("kernel", {x, y}, {Scalar(ir::DataType::INT32)}, body);
}

ir::ProgramPtr CreateTwoFunctionProgram()
{
    auto empty = Seq({});
    return Program({Function("foo", {}, {}, empty), Function("bar", {}, {}, empty)});
}

ir::FunctionPtr CreateTileAddFunction()
{
    auto dst = Var("dst", Tile());
    auto lhs = Var("lhs", Tile());
    auto rhs = Var("rhs", Tile());
    auto body = Seq({Assign({}, Call("block.add", {dst, lhs, rhs}))});
    return Function("kernel", {dst, lhs, rhs}, {}, body);
}

ir::FunctionPtr CreateGetBlockIdxFunction()
{
    auto idx = Var("idx", Scalar(ir::DataType::INT64));
    auto body = Seq({Assign({idx}, Call("get_block_idx", {}, Scalar(ir::DataType::INT64)))});
    return Function("kernel", {}, {}, body);
}

ir::FunctionPtr CreateCastFunction()
{
    auto dst = Var("dst", Tile());
    auto src = Var("src", Tile());
    Kwargs kwargs{{"satmode", 0}, {"mode", 1}, {"target_type", ir::DataType::FP32}};
    auto body = Seq({Assign({}, Call("block.cast", {dst, src}, ir::GetNoneType(), kwargs))});
    return Function("kernel", {dst, src}, {}, body);
}

ir::FunctionPtr CreateTupleGetItemFunction()
{
    auto tupleType = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{Scalar(ir::DataType::INT64), Scalar(ir::DataType::INT64)});
    auto tuple = Var("tt", tupleType);
    auto value = Var("v", Scalar(ir::DataType::INT64));
    auto makeTuple = std::make_shared<const ir::MakeTuple>(
        std::vector<ir::ExprPtr>{Int(1, ir::DataType::INT64), Int(2, ir::DataType::INT64)}, ir::Span::Unknown());
    auto item = std::make_shared<const ir::GetItemExpr>(tuple, Int(0, ir::DataType::INT64), ir::Span::Unknown());
    auto body = Seq({Assign({tuple}, makeTuple), Assign({value}, item)});
    return Function("kernel", {}, {}, body);
}

ir::FunctionPtr CreateIfFunction()
{
    auto cond = Var("c", Scalar(ir::DataType::BOOL));
    auto y = Var("y", Scalar(ir::DataType::INT32));
    auto thenBody = Seq({std::make_shared<const ir::YieldStmt>(std::vector<ir::ExprPtr>{Int(1)}, ir::Span::Unknown())});
    auto elseBody = Seq({std::make_shared<const ir::YieldStmt>(std::vector<ir::ExprPtr>{Int(2)}, ir::Span::Unknown())});
    auto ifStmt = std::make_shared<const ir::IfStmt>(cond, thenBody, elseBody, std::vector<ir::VarPtr>{y},
                                                     ir::Span::Unknown());
    auto body = Seq({ifStmt, std::make_shared<const ir::ReturnStmt>(std::vector<ir::ExprPtr>{y}, ir::Span::Unknown())});
    return Function("kernel", {cond}, {}, body);
}

ir::FunctionPtr CreateNonLeafIfFunction()
{
    auto cond = Var("c", Scalar(ir::DataType::INT32));
    auto ifStmt = std::make_shared<const ir::IfStmt>(ir::MakeEq(cond, Int(0)), Seq({}), std::nullopt,
                                                     std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    return Function("kernel", {cond}, {}, Seq({ifStmt}));
}

ir::FunctionPtr CreateForFunction()
{
    auto i = Var("i", Scalar(ir::DataType::INT64));
    auto acc = Var("acc", Scalar(ir::DataType::INT64));
    auto next = Var("next", Scalar(ir::DataType::INT64));
    auto out = Var("out", Scalar(ir::DataType::INT64));
    auto iter = std::make_shared<const ir::IterArg>(acc, Int(0, ir::DataType::INT64));
    auto body = Seq({Assign({next}, ir::MakeAdd(acc, i)),
                     std::make_shared<const ir::ContinueStmt>(std::vector<ir::ExprPtr>{next}, ir::Span::Unknown())});
    auto forStmt = std::make_shared<const ir::ForStmt>(i, Int(0, ir::DataType::INT64), Int(10, ir::DataType::INT64),
                                                       Int(1, ir::DataType::INT64), std::vector<ir::IterArgPtr>{iter},
                                                       body, std::vector<ir::VarPtr>{out}, ir::Span::Unknown());
    auto functionBody = Seq(
        {forStmt, std::make_shared<const ir::ReturnStmt>(std::vector<ir::ExprPtr>{out}, ir::Span::Unknown())});
    return Function("kernel", {}, {}, functionBody);
}

ir::FunctionPtr CreateWhileFunction()
{
    auto cond = Var("c", Scalar(ir::DataType::BOOL));
    auto acc = Var("acc", Scalar(ir::DataType::INT64));
    auto out = Var("out", Scalar(ir::DataType::INT64));
    auto iter = std::make_shared<const ir::IterArg>(acc, Int(0, ir::DataType::INT64));
    auto body = Seq({std::make_shared<const ir::BreakStmt>(std::vector<ir::ExprPtr>{Int(7, ir::DataType::INT64)},
                                                           ir::Span::Unknown())});
    auto whileStmt = std::make_shared<const ir::WhileStmt>(cond, std::vector<ir::IterArgPtr>{iter}, body,
                                                           std::vector<ir::VarPtr>{out}, ir::Span::Unknown());
    return Function("kernel", {cond}, {}, Seq({whileStmt}));
}

ir::FunctionPtr CreateNonLeafWhileFunction()
{
    auto cond = Var("c", Scalar(ir::DataType::INT32));
    auto whileStmt = std::make_shared<const ir::WhileStmt>(ir::MakeEq(cond, Int(0)), std::vector<ir::IterArgPtr>{},
                                                           Seq({}), std::vector<ir::VarPtr>{}, ir::Span::Unknown());
    return Function("kernel", {cond}, {}, Seq({whileStmt}));
}

ir::ProgramPtr CreateUserCallProgram()
{
    auto x = Var("x", Scalar(ir::DataType::INT32));
    auto v = Var("v", Scalar(ir::DataType::INT32));
    auto callee = Function(
        "foo", {x}, {Scalar(ir::DataType::INT32)},
        Seq({std::make_shared<const ir::ReturnStmt>(std::vector<ir::ExprPtr>{x}, ir::Span::Unknown())}));
    auto call = std::make_shared<const ir::Call>("foo", std::vector<ir::ExprPtr>{x}, Kwargs{},
                                                 Scalar(ir::DataType::INT32), ir::Span::Unknown());
    auto kernel = Function("kernel", {x}, {}, Seq({Assign({v}, call)}));
    return Program({callee, kernel});
}

ir::FunctionPtr CreateParameterTypesFunction()
{
    auto tensor = Var("t", Tensor());
    auto ptr = Var("p", std::make_shared<const ir::PtrType>(ir::DataType::FP32));
    auto tile = Var("tl", Tile());
    auto vec = Var("r", std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32));
    auto mask = Var("m", std::make_shared<const ir::RegType>(ir::RegKind::PredReg, ir::DataType::UINT16));
    auto window = Var("w", WindowRef());
    auto array = Var("a", std::make_shared<const ir::ArrayType>(Scalar(ir::DataType::FP32), 4));
    return Function("kernel", {tensor, ptr, tile, vec, mask, window, array}, {}, Seq({}));
}

ir::FunctionPtr CreateScalarAssignFunction()
{
    auto x = Var("x", Scalar(ir::DataType::INT32));
    auto y = Var("y", Scalar(ir::DataType::INT32));
    return Function("kernel", {x}, {}, Seq({Assign({y}, x)}));
}

ir::FunctionPtr CreateProBareVariableFunction()
{
    auto m = Var("m_0", Scalar(ir::DataType::INT64));
    auto d = Var("d_0", Scalar(ir::DataType::INT64));
    // A pypto_pro call marks the function as pypto_pro text; the last statement has no target.
    return Function("kernel", {}, {},
                    Seq({Assign({m}, Int(3, ir::DataType::INT64)),
                         Assign({d}, Call("foo.bar", {m}, Scalar(ir::DataType::INT64))), Assign({}, m)}),
                    ir::FunctionType::OPAQUE);
}

ir::FunctionPtr CreateProDynamicSymbolFunction()
{
    // The first dimension is a dynamic shape symbol, which only the signature declares.
    auto dim = Var("__pypto_dyn_a_0", Scalar(ir::DataType::INT64));
    auto ptr = Var("a_ptr", std::make_shared<const ir::PtrType>(ir::DataType::FP32));
    auto type = std::make_shared<const ir::TensorType>(
        std::vector<ir::ExprPtr>{dim, Int(8, ir::DataType::INT64)}, ir::DataType::FP32, std::nullopt,
        std::optional<ir::TensorView>(ir::TensorView({}, ir::Layout::ND, ptr)));
    auto a = Var("a_0", type);
    auto m = Var("m_0", Scalar(ir::DataType::INT64));
    auto d = Var("d_0", Scalar(ir::DataType::INT64));
    return Function("kernel", {a}, {},
                    Seq({Assign({m}, dim), Assign({d}, Call("foo.bar", {m}, Scalar(ir::DataType::INT64)))}),
                    ir::FunctionType::OPAQUE);
}

ir::FunctionPtr CreateProUndefinedNameFunction()
{
    // The body refers to a name that neither the signature nor a statement declares.
    auto m = Var("m_0", Scalar(ir::DataType::INT64));
    auto undefined = Var("undefined_0", Scalar(ir::DataType::INT64));
    auto d = Var("d_0", Scalar(ir::DataType::INT64));
    return Function("kernel", {}, {},
                    Seq({Assign({m}, Int(3, ir::DataType::INT64)),
                         Assign({d}, Call("foo.bar", {m}, Scalar(ir::DataType::INT64))), Assign({}, undefined)}),
                    ir::FunctionType::OPAQUE);
}

ir::FunctionPtr CreateTileAliasFunction()
{
    auto src = Var("src", Tile());
    auto alias = Var("alias", Tile());
    return Function("kernel", {src}, {}, Seq({Assign({alias}, src)}));
}

ir::FunctionPtr CreateVoidCallFunction()
{
    return Function("kernel", {}, {}, Seq({Assign({}, Call("system.bar_all", {}))}));
}

ir::FunctionPtr CreateNestedExpressionFunction()
{
    auto a = Var("a", Scalar(ir::DataType::INT32));
    auto b = Var("b", Scalar(ir::DataType::INT32));
    auto c = Var("c", Scalar(ir::DataType::INT32));
    auto z = Var("z", Scalar(ir::DataType::INT32));
    return Function("kernel", {a, b, c}, {}, Seq({Assign({z}, ir::MakeAdd(ir::MakeMul(a, b), c))}));
}

ir::FunctionPtr CreateIllegalSectionFunction()
{
    auto body = std::make_shared<const ir::SectionStmt>(ir::SectionKind::Vector, Seq({}), ir::Span::Unknown());
    return Function("kernel", {}, {}, body);
}

ir::FunctionPtr CreateIllegalScalarOpFunction()
{
    auto result = Var("r", Scalar(ir::DataType::INT32));
    auto token = Var("t", ir::GetReadTokenType());
    auto scalarOp = std::make_shared<const ir::ScalarOpStmt>(result, token, "EXP", std::vector<ir::ExprPtr>{},
                                                             ir::Span::Unknown());
    return Function("kernel", {}, {}, Seq({scalarOp}));
}

ir::FunctionPtr CreateIllegalTensorOpFunction()
{
    auto tensorOp = std::make_shared<const ir::TensorOpStmt>(ir::Span::Unknown());
    return Function("kernel", {}, {}, Seq({tensorOp}));
}

ir::FunctionPtr CreateScalarOpsFunction()
{
    auto i = Var("i", Scalar(ir::DataType::INT32));
    auto j = Var("j", Scalar(ir::DataType::INT32));
    auto f = Var("f", Scalar(ir::DataType::FP32));
    auto g = Var("g", Scalar(ir::DataType::FP32));
    auto b = Var("b", Scalar(ir::DataType::BOOL));

    std::vector<ir::StmtPtr> stmts;
    auto add = [&](const ir::ExprPtr& expr, const ir::VarPtr& target) { stmts.push_back(Assign({target}, expr)); };
    add(ir::MakeAdd(i, j), Var("r_add", Scalar(ir::DataType::INT32)));
    add(ir::MakeSub(i, j), Var("r_sub", Scalar(ir::DataType::INT32)));
    add(ir::MakeMul(i, j), Var("r_mul", Scalar(ir::DataType::INT32)));
    add(ir::MakeFloatDiv(f, g), Var("r_fdiv", Scalar(ir::DataType::FP32)));
    add(ir::MakeFloorDiv(i, j), Var("r_div", Scalar(ir::DataType::INT32)));
    add(ir::MakeFloorMod(i, j), Var("r_mod", Scalar(ir::DataType::INT32)));
    add(ir::MakeCeilDiv(i, j), Var("r_ceildiv", Scalar(ir::DataType::INT32)));
    add(ir::MakeMin(i, j), Var("r_min", Scalar(ir::DataType::INT32)));
    add(ir::MakeMax(i, j), Var("r_max", Scalar(ir::DataType::INT32)));
    add(ir::MakePow(f, g), Var("r_pow", Scalar(ir::DataType::FP32)));
    add(ir::MakeEq(i, j), Var("r_eq", Scalar(ir::DataType::BOOL)));
    add(ir::MakeNe(i, j), Var("r_ne", Scalar(ir::DataType::BOOL)));
    add(ir::MakeLt(i, j), Var("r_lt", Scalar(ir::DataType::BOOL)));
    add(ir::MakeLe(i, j), Var("r_le", Scalar(ir::DataType::BOOL)));
    add(ir::MakeGt(i, j), Var("r_gt", Scalar(ir::DataType::BOOL)));
    add(ir::MakeGe(i, j), Var("r_ge", Scalar(ir::DataType::BOOL)));
    add(ir::MakeAnd(b, b), Var("r_land", Scalar(ir::DataType::BOOL)));
    add(ir::MakeOr(b, b), Var("r_lor", Scalar(ir::DataType::BOOL)));
    add(ir::MakeXor(b, b), Var("r_lxor", Scalar(ir::DataType::BOOL)));
    add(ir::MakeBitAnd(i, j), Var("r_and", Scalar(ir::DataType::INT32)));
    add(ir::MakeBitOr(i, j), Var("r_or", Scalar(ir::DataType::INT32)));
    add(ir::MakeBitXor(i, j), Var("r_xor", Scalar(ir::DataType::INT32)));
    add(ir::MakeBitShiftLeft(i, j), Var("r_shl", Scalar(ir::DataType::INT32)));
    add(ir::MakeBitShiftRight(i, j), Var("r_shr", Scalar(ir::DataType::INT32)));
    add(ir::MakeAbs(i), Var("r_abs", Scalar(ir::DataType::INT32)));
    add(ir::MakeNeg(i), Var("r_neg", Scalar(ir::DataType::INT32)));
    add(ir::MakeNot(b), Var("r_not", Scalar(ir::DataType::BOOL)));
    add(ir::MakeBitNot(i), Var("r_inv", Scalar(ir::DataType::INT32)));
    add(ir::MakeCast(i, ir::DataType::FP32), Var("r_cast", Scalar(ir::DataType::FP32)));
    add(ir::MakeCeil(f), Var("r_ceil", Scalar(ir::DataType::FP32)));
    add(ir::MakeFloor(f), Var("r_floor", Scalar(ir::DataType::FP32)));
    return Function("kernel", {i, j, f, g, b}, {}, Seq(std::move(stmts)));
}

ir::FunctionPtr CreateAttributeRenderingFunction()
{
    Kwargs kwargs{{"shape", std::vector<int64_t>{2, 3}}, {"name", std::string("x")}, {"flag", true}};
    return Function("kernel", {}, {}, Seq({Assign({}, Call("block.foo", {}, ir::GetNoneType(), kwargs))}));
}

ir::FunctionPtr CreateGetTileValidShapeFunction()
{
    auto t = Var("t", Tile());
    auto rows = Var("rows", Scalar(ir::DataType::UINT32));
    auto cols = Var("cols", Scalar(ir::DataType::UINT32));
    auto body = Seq({
        Assign({rows}, Call("block.tile_valid_shape", {t}, Scalar(ir::DataType::UINT32), Kwargs{{"axis", 0}})),
        Assign({cols}, Call("block.tile_valid_shape", {t}, Scalar(ir::DataType::UINT32), Kwargs{{"axis", 1}})),
    });
    return Function("kernel", {t}, {}, body);
}

ir::FunctionPtr CreateCoverageTypesFunction()
{
    std::vector<ir::ExprPtr> shape{Int(64, ir::DataType::INT64), Int(64, ir::DataType::INT64)};
    auto tile = std::make_shared<const ir::TileType>(shape, ir::DataType::FP32);
    auto mutex = std::make_shared<const ir::MutexTileType>(ir::TileType(shape, ir::DataType::FP32), 0);
    auto tuple = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{Scalar(ir::DataType::INT32), Scalar(ir::DataType::FP32)});
    auto array = std::make_shared<const ir::ArrayType>(Scalar(ir::DataType::INT32), 4);
    auto structType = std::make_shared<const ir::StructType>("S", std::vector<ir::StructField>{});
    std::vector<ir::VarPtr> params{
        Var("tensor", Tensor()),
        Var("ptr", std::make_shared<const ir::PtrType>(ir::DataType::FP32)),
        Var("window", WindowRef()),
        Var("tile", tile),
        Var("mutex", mutex),
        Var("tuple", tuple),
        Var("array", array),
        Var("struct", structType),
        Var("vec", std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32)),
        Var("vec4", std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::INT4)),
        Var("vecu4", std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::UINT4)),
        Var("pred", std::make_shared<const ir::RegType>(ir::RegKind::PredReg, ir::DataType::UINT32)),
        Var("addr", std::make_shared<const ir::RegType>(ir::RegKind::AddrReg, ir::DataType::INT64)),
        Var("unalign", std::make_shared<const ir::RegType>(ir::RegKind::UnalignReg, ir::DataType::UINT32)),
        Var("tb", std::make_shared<const ir::SimtGroupType>(ir::SimtGroupKind::ThreadBlock)),
        Var("tbt", std::make_shared<const ir::SimtGroupType>(ir::SimtGroupKind::ThreadBlockTile)),
        Var("cg", std::make_shared<const ir::SimtGroupType>(ir::SimtGroupKind::CoalescedGroup)),
        Var("gg", std::make_shared<const ir::SimtGroupType>(ir::SimtGroupKind::GridGroup)),
    };
    return Function("kernel", params, {}, Seq({}));
}

ir::FunctionPtr CreateCoverageReturnTypesFunction()
{
    std::vector<ir::ExprPtr> shape{Int(64, ir::DataType::INT64), Int(64, ir::DataType::INT64)};
    auto tile = std::make_shared<const ir::TileType>(shape, ir::DataType::FP32);
    auto mutex = std::make_shared<const ir::MutexTileType>(ir::TileType(shape, ir::DataType::FP32), 0);
    auto tuple = std::make_shared<const ir::TupleType>(
        std::vector<ir::TypePtr>{Scalar(ir::DataType::INT32), Scalar(ir::DataType::FP32)});
    auto array = std::make_shared<const ir::ArrayType>(Scalar(ir::DataType::INT32), 4);
    auto structType = std::make_shared<const ir::StructType>("S", std::vector<ir::StructField>{});
    std::vector<ir::TypePtr> returns{
        Scalar(ir::DataType::INT32),
        Tensor(),
        std::make_shared<const ir::PtrType>(ir::DataType::FP32),
        WindowRef(),
        tile,
        mutex,
        tuple,
        array,
        structType,
        std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32),
        std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::INT4),
        std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::UINT4),
        std::make_shared<const ir::RegType>(ir::RegKind::PredReg, ir::DataType::UINT32),
        std::make_shared<const ir::RegType>(ir::RegKind::AddrReg, ir::DataType::INT64),
        std::make_shared<const ir::RegType>(ir::RegKind::UnalignReg, ir::DataType::UINT32),
        std::make_shared<const ir::SimtGroupType>(ir::SimtGroupKind::ThreadBlock),
        std::make_shared<const ir::SimtGroupType>(ir::SimtGroupKind::ThreadBlockTile),
        std::make_shared<const ir::SimtGroupType>(ir::SimtGroupKind::CoalescedGroup),
        std::make_shared<const ir::SimtGroupType>(ir::SimtGroupKind::GridGroup),
        std::make_shared<const ir::NoneType>(),
    };
    return Function("kernel", {}, returns, Seq({}));
}

ir::FunctionPtr CreateCoverageSimtVfLocalsFunction()
{
    auto cond = Var("cond", Scalar(ir::DataType::BOOL));
    auto t = Var("t", Tile());
    auto tensor = Var("tensor", Tensor());
    std::vector<ir::ExprPtr> shape{Int(64, ir::DataType::INT64), Int(64, ir::DataType::INT64)};
    auto mutexType = std::make_shared<const ir::MutexTileType>(ir::TileType(shape, ir::DataType::FP32), 0);
    auto mutex = Var("mutex", mutexType);
    auto arrayType = std::make_shared<const ir::ArrayType>(Scalar(ir::DataType::INT32), 4);
    auto array = Var("array", arrayType);
    auto rt = Var("rt", Tile());
    auto rtensor = Var("rtensor", Tensor());
    auto rmutex = Var("rmutex", mutexType);
    auto rarray = Var("rarray", arrayType);
    auto yieldValues = std::vector<ir::ExprPtr>{t, tensor, mutex, array};
    auto thenBody = Seq({Assign({}, Call("coverage.op", {t}, ir::GetNoneType())),
                         std::make_shared<const ir::YieldStmt>(yieldValues, ir::Span::Unknown())});
    auto elseBody = Seq({std::make_shared<const ir::YieldStmt>(yieldValues, ir::Span::Unknown())});
    auto ifStmt = std::make_shared<const ir::IfStmt>(
        cond, thenBody, elseBody, std::vector<ir::VarPtr>{rt, rtensor, rmutex, rarray}, ir::Span::Unknown());
    return Function("simt_vf", {cond, t, tensor, mutex, array}, {}, Seq({ifStmt}), ir::FunctionType::SIMT_VF,
                    {{ir::kMaxThreadsAttr, 256}});
}

ir::FunctionPtr CreateCoverageAttrsFunction()
{
    Kwargs kwargs{{"i64", int64_t(1)},
                  {"i", int(2)},
                  {"ints", std::vector<int>{1, 2}},
                  {"strs", std::vector<std::string>{"a", "b"}},
                  {"dtype", ir::DataType::FP32},
                  {"mem", ir::MemorySpace::Vec},
                  {"type", Scalar(ir::DataType::INT32)}};
    auto call = Call("coverage.attrs", {}, ir::GetNoneType(), kwargs);
    return Function("kernel", {}, {}, Seq({Assign({}, call)}));
}

ir::FunctionPtr CreateCoverageExprsFunction()
{
    auto f = Var("f", Scalar(ir::DataType::FP32));
    auto b = Var("b", Scalar(ir::DataType::BOOL));
    auto s = Var("s", std::make_shared<const ir::ArrayType>(Scalar(ir::DataType::UINT8), 2));
    auto x = Var("x", Scalar(ir::DataType::INT32));
    auto z = Var("z", Scalar(ir::DataType::INT32));
    auto body = Seq({
        Assign({f}, std::make_shared<const ir::ConstFloat>(1.5, ir::DataType::FP32, ir::Span::Unknown())),
        Assign({b}, std::make_shared<const ir::ConstBool>(true, ir::Span::Unknown())),
        Assign({s}, std::make_shared<const ir::ConstStringLiteral>("x", ir::Span::Unknown())),
        Assign({z}, ir::MakeAdd(Call("foo", {x}, Scalar(ir::DataType::INT32)), Int(1))),
    });
    return Function("kernel", {x}, {}, body);
}

ir::FunctionPtr CreateIoTextSyntaxCoverageFunction()
{
    auto localPtr = Var("local_ptr", std::make_shared<const ir::PtrType>(ir::DataType::FP32, ir::MemorySpace::Local));
    std::vector<ir::VarPtr> params{
        Var("thread_block", std::make_shared<const ir::SimtGroupType>(ir::SimtGroupKind::ThreadBlock)),
        Var("thread_block_tile", std::make_shared<const ir::SimtGroupType>(ir::SimtGroupKind::ThreadBlockTile)),
        Var("coalesced_group", std::make_shared<const ir::SimtGroupType>(ir::SimtGroupKind::CoalescedGroup)),
        Var("grid_group", std::make_shared<const ir::SimtGroupType>(ir::SimtGroupKind::GridGroup)),
        localPtr,
    };

    auto memrefTarget = Var("memref_target",
                            std::make_shared<const ir::PtrType>(ir::DataType::INT8, ir::MemorySpace::Vec));
    std::vector<ir::StmtPtr> stmts{
        Assign({memrefTarget},
               std::make_shared<const ir::MemRef>(ir::MemorySpace::Vec, Int(0, ir::DataType::INT64), 128)),
    };
    const std::vector<std::pair<ir::SectionKind, std::string>> sections{
        {ir::SectionKind::Vector, "vector_value"},
        {ir::SectionKind::Cube, "cube_value"},
        {ir::SectionKind::VF, "vf_value"},
        {ir::SectionKind::Aicpu, "aicpu_value"},
    };
    for (const auto& [kind, name] : sections) {
        auto value = Var(name, Scalar(ir::DataType::INT64));
        stmts.push_back(std::make_shared<const ir::SectionStmt>(
            kind, Seq({Assign({value}, Int(1, ir::DataType::INT64))}), ir::Span::Unknown()));
    }
    return Function("io_text_syntax_coverage", params, {}, Seq(std::move(stmts)));
}

ir::FunctionPtr CreateVoidReturnFunction()
{
    auto ret = std::make_shared<const ir::ReturnStmt>(std::vector<ir::ExprPtr>{}, ir::Span::Unknown());
    return Function("kernel", {}, {}, Seq({ret}));
}

ir::StmtPtr CreateStandaloneAssignStmt()
{
    auto x = Var("x", Scalar(ir::DataType::INT32));
    auto y = Var("y", Scalar(ir::DataType::INT32));
    auto z = Var("z", Scalar(ir::DataType::INT32));
    return Assign({z}, ir::MakeAdd(x, y));
}

ir::FunctionPtr CreateSimtVfFunction()
{
    auto x = Var("x", Tensor());
    auto t = Var("t", Tile());
    auto s = Var("s", Scalar(ir::DataType::FP32));
    auto idx = Var("idx", Scalar(ir::DataType::UINT32));
    auto a = Var("a", Scalar(ir::DataType::FP32));
    auto b = Var("b", Scalar(ir::DataType::FP32));
    auto body = Seq({
        Assign({idx}, Call("simt.thread_idx", {}, Scalar(ir::DataType::UINT32), Kwargs{{"axis", 0}})),
        Assign({a}, Call("simt.exp", {s}, Scalar(ir::DataType::FP32))),
        Assign({b}, Call("simt.fma", {a, s, a}, Scalar(ir::DataType::FP32))),
    });
    return Function("simt_vf", {x, t, s}, {}, body, ir::FunctionType::SIMT_VF, {{ir::kMaxThreadsAttr, 256}});
}

ir::ProgramPtr CreateSimtCalleeProgram()
{
    auto x = Var("x", Scalar(ir::DataType::INT32));
    auto callee = Function(
        "foo", {x}, {Scalar(ir::DataType::INT32)},
        Seq({std::make_shared<const ir::ReturnStmt>(std::vector<ir::ExprPtr>{x}, ir::Span::Unknown())}),
        ir::FunctionType::SIMT_CALLEE);
    auto v = Var("v", Scalar(ir::DataType::INT32));
    auto call = std::make_shared<const ir::Call>("foo", std::vector<ir::ExprPtr>{x}, Kwargs{},
                                                 Scalar(ir::DataType::INT32), ir::Span::Unknown());
    auto kernel = Function("kernel", {x}, {}, Seq({Assign({v}, call)}), ir::FunctionType::SIMT_KERNEL);
    return Program({callee, kernel});
}

ir::FunctionPtr CreateSimdVfFunction()
{
    auto t = Var("t", Tile());
    auto r = Var("r", std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32));
    auto mask = Var("mask", std::make_shared<const ir::RegType>(ir::RegKind::PredReg, ir::DataType::UINT32));
    auto a = Var("a", std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32));
    auto b = Var("b", std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32));
    auto body = Seq({
        Assign({a}, Call("vf.exp", {r, mask}, a->GetType())),
        Assign({b}, Call("vf.add", {a, a, mask}, b->GetType())),
    });
    return Function("simd_vf", {t, r, mask}, {}, body, ir::FunctionType::SIMD_VF);
}

ir::FunctionPtr CreateSimdTileVfFunction()
{
    auto t = Var("t", Tile());
    return Function("simd_tile_vf", {t}, {}, Seq({}), ir::FunctionType::SIMD_TILE_VF);
}

ir::ProgramPtr CreateSimdVfProgram()
{
    auto t = Var("t", Tile());
    auto r = Var("r", std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32));
    auto vf = Function("vf", {t, r}, {}, Seq({}), ir::FunctionType::SIMD_VF);
    auto call = std::make_shared<const ir::Call>("simd.call", std::vector<ir::ExprPtr>{t, r},
                                                 Kwargs{{"callee", std::string("vf")}}, ir::GetNoneType(),
                                                 ir::Span::Unknown());
    auto kernel = Function("kernel", {t, r}, {}, Seq({Assign({}, call)}), ir::FunctionType::IN_CORE);
    return Program({vf, kernel});
}

ir::ProgramPtr CreateSimdVfOneValidProgram()
{
    const auto tileType = TileWithValidShape(32, -1);
    auto t = Var("t", tileType);
    auto r = Var("r", std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32));
    auto vf = Function("vf", {t, r}, {}, Seq({}), ir::FunctionType::SIMD_VF);
    auto call = std::make_shared<const ir::Call>("simd.call", std::vector<ir::ExprPtr>{t, r},
                                                 Kwargs{{"callee", std::string("vf")}}, ir::GetNoneType(),
                                                 ir::Span::Unknown());
    auto kernel = Function("kernel", {t, r}, {}, Seq({Assign({}, call)}), ir::FunctionType::IN_CORE);
    return Program({vf, kernel});
}

ir::ProgramPtr CreateSimdVfBothValidProgram()
{
    const auto tileType = TileWithValidShape(32, 16);
    auto t = Var("t", tileType);
    auto r = Var("r", std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32));
    auto vf = Function("vf", {t, r}, {}, Seq({}), ir::FunctionType::SIMD_VF);
    auto call = std::make_shared<const ir::Call>("simd.call", std::vector<ir::ExprPtr>{t, r},
                                                 Kwargs{{"callee", std::string("vf")}}, ir::GetNoneType(),
                                                 ir::Span::Unknown());
    auto kernel = Function("kernel", {t, r}, {}, Seq({Assign({}, call)}), ir::FunctionType::IN_CORE);
    return Program({vf, kernel});
}

ir::ProgramPtr CreateSimdVfRowValidProgram()
{
    const auto tileType = TileWithValidShape(-1, 16);
    auto t = Var("t", tileType);
    auto r = Var("r", std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32));
    auto vf = Function("vf", {t, r}, {}, Seq({}), ir::FunctionType::SIMD_VF);
    auto call = std::make_shared<const ir::Call>("simd.call", std::vector<ir::ExprPtr>{t, r},
                                                 Kwargs{{"callee", std::string("vf")}}, ir::GetNoneType(),
                                                 ir::Span::Unknown());
    auto kernel = Function("kernel", {t, r}, {}, Seq({Assign({}, call)}), ir::FunctionType::IN_CORE);
    return Program({vf, kernel});
}

ir::ProgramPtr CreateSimdVfExprValidProgram()
{
    const auto tileType = TileWithValidShape(Int(32, ir::DataType::INT64),
                                             ir::MakeAdd(Int(16, ir::DataType::INT64), Int(1, ir::DataType::INT64)));
    auto t = Var("t", tileType);
    auto r = Var("r", std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32));
    auto vf = Function("vf", {t, r}, {}, Seq({}), ir::FunctionType::SIMD_VF);
    auto call = std::make_shared<const ir::Call>("simd.call", std::vector<ir::ExprPtr>{t, r},
                                                 Kwargs{{"callee", std::string("vf")}}, ir::GetNoneType(),
                                                 ir::Span::Unknown());
    auto kernel = Function("kernel", {t, r}, {}, Seq({Assign({}, call)}), ir::FunctionType::IN_CORE);
    return Program({vf, kernel});
}

ir::ProgramPtr CreateSimdVfBothExprValidProgram()
{
    const auto tileType = TileWithValidShape(ir::MakeAdd(Int(32, ir::DataType::INT64), Int(1, ir::DataType::INT64)),
                                             ir::MakeAdd(Int(16, ir::DataType::INT64), Int(1, ir::DataType::INT64)));
    auto t = Var("t", tileType);
    auto r = Var("r", std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32));
    auto vf = Function("vf", {t, r}, {}, Seq({}), ir::FunctionType::SIMD_VF);
    auto call = std::make_shared<const ir::Call>("simd.call", std::vector<ir::ExprPtr>{t, r},
                                                 Kwargs{{"callee", std::string("vf")}}, ir::GetNoneType(),
                                                 ir::Span::Unknown());
    auto kernel = Function("kernel", {t, r}, {}, Seq({Assign({}, call)}), ir::FunctionType::IN_CORE);
    return Program({vf, kernel});
}

ir::FunctionPtr CreateIllegalSimtVfMissingThreadsFunction()
{
    auto t = Var("t", Tile());
    return Function("simt_vf", {t}, {}, Seq({}), ir::FunctionType::SIMT_VF);
}

ir::FunctionPtr CreateIllegalSimtRegParamFunction()
{
    auto t = Var("t", Tile());
    auto r = Var("r", std::make_shared<const ir::RegType>(ir::RegKind::VecReg, ir::DataType::FP32));
    return Function("simt_vf", {t, r}, {}, Seq({}), ir::FunctionType::SIMT_VF, {{ir::kMaxThreadsAttr, 256}});
}

ir::FunctionPtr CreateIllegalSimdVfTilePhiFunction()
{
    auto cond = Var("c", Scalar(ir::DataType::BOOL));
    auto tile = Var("t", Tile());
    auto ifStmt = std::make_shared<const ir::IfStmt>(cond, Seq({}), std::nullopt, std::vector<ir::VarPtr>{tile},
                                                     ir::Span::Unknown());
    return Function("simd_vf", {cond}, {}, Seq({ifStmt}), ir::FunctionType::SIMD_VF);
}

ir::FunctionPtr CreateIllegalYieldOutsideIfFunction()
{
    auto body = Seq({std::make_shared<const ir::YieldStmt>(std::vector<ir::ExprPtr>{Int(1)}, ir::Span::Unknown())});
    return Function("kernel", {}, {}, body);
}

ir::FunctionPtr CreateIllegalYieldNotLastFunction()
{
    auto cond = Var("c", Scalar(ir::DataType::BOOL));
    auto y = Var("y", Scalar(ir::DataType::INT32));
    auto thenBody = Seq({std::make_shared<const ir::YieldStmt>(std::vector<ir::ExprPtr>{Int(1)}, ir::Span::Unknown()),
                         std::make_shared<const ir::YieldStmt>(std::vector<ir::ExprPtr>{Int(2)}, ir::Span::Unknown())});
    auto elseBody = Seq({std::make_shared<const ir::YieldStmt>(std::vector<ir::ExprPtr>{Int(3)}, ir::Span::Unknown())});
    auto ifStmt = std::make_shared<const ir::IfStmt>(cond, thenBody, elseBody, std::vector<ir::VarPtr>{y},
                                                     ir::Span::Unknown());
    return Function("kernel", {cond}, {}, Seq({ifStmt}));
}

ir::FunctionPtr CreateIllegalYieldOneBranchFunction()
{
    auto cond = Var("c", Scalar(ir::DataType::BOOL));
    auto y = Var("y", Scalar(ir::DataType::INT32));
    auto thenBody = Seq({std::make_shared<const ir::YieldStmt>(std::vector<ir::ExprPtr>{Int(1)}, ir::Span::Unknown())});
    auto ifStmt = std::make_shared<const ir::IfStmt>(cond, thenBody, std::nullopt, std::vector<ir::VarPtr>{y},
                                                     ir::Span::Unknown());
    return Function("kernel", {cond}, {}, Seq({ifStmt}));
}

ir::FunctionPtr CreateIllegalConflictingVarNamesFunction()
{
    auto x = Var("x", Scalar(ir::DataType::INT32));
    auto y = Var("x", Scalar(ir::DataType::INT32));
    return Function("kernel", {x, y}, {}, Seq({}));
}

ir::FunctionPtr CreateIllegalNonScalarNestedCallFunction()
{
    auto t = Var("t", Tile());
    auto r = Var("r", Scalar(ir::DataType::INT32));
    auto tileCall = Call("block.add", {t, t, t}, Tile());
    auto outerCall = Call("consume", {tileCall}, Scalar(ir::DataType::INT32));
    return Function("kernel", {t}, {}, Seq({Assign({r}, outerCall)}));
}

ir::FunctionPtr CreateIllegalMultipleTargetsNonCallFunction()
{
    auto x = Var("x", Scalar(ir::DataType::INT32));
    auto y = Var("y", Scalar(ir::DataType::INT32));
    auto a = Var("a", Scalar(ir::DataType::INT32));
    auto b = Var("b", Scalar(ir::DataType::INT32));
    return Function("kernel", {x, y}, {}, Seq({Assign({a, b}, ir::MakeAdd(x, y))}));
}

ir::FunctionPtr CreateIllegalEmptyTargetNonCallFunction()
{
    auto x = Var("x", Scalar(ir::DataType::INT32));
    auto y = Var("y", Scalar(ir::DataType::INT32));
    return Function("kernel", {x, y}, {}, Seq({Assign({}, ir::MakeAdd(x, y))}));
}

ir::FunctionPtr CreateIllegalDynamicTileShapeFunction()
{
    auto n = Var("n", Scalar(ir::DataType::INT64));
    std::vector<ir::ExprPtr> shape{n, Int(64, ir::DataType::INT64)};
    auto tile = std::make_shared<const ir::TileType>(shape, ir::DataType::FP32);
    auto t = Var("t", tile);
    return Function("kernel", {t}, {}, Seq({}));
}

ir::FunctionPtr CreateIllegalDynamicMutexTileShapeFunction()
{
    auto n = Var("n", Scalar(ir::DataType::INT64));
    std::vector<ir::ExprPtr> shape{n, Int(64, ir::DataType::INT64)};
    auto tile = std::make_shared<const ir::MutexTileType>(ir::TileType(shape, ir::DataType::FP32), 0);
    auto t = Var("t", tile);
    return Function("kernel", {t}, {}, Seq({}));
}

ir::FunctionPtr CreateIllegalNon2DTileShapeFunction()
{
    std::vector<ir::ExprPtr> shape{Int(64, ir::DataType::INT64)};
    auto tile = std::make_shared<const ir::TileType>(shape, ir::DataType::FP32);
    auto t = Var("t", tile);
    return Function("kernel", {t}, {}, Seq({}));
}

ir::FunctionPtr CreateIllegalNon2DMutexTileShapeFunction()
{
    std::vector<ir::ExprPtr> shape{Int(64, ir::DataType::INT64)};
    auto tile = std::make_shared<const ir::MutexTileType>(ir::TileType(shape, ir::DataType::FP32), 0);
    auto t = Var("t", tile);
    return Function("kernel", {t}, {}, Seq({}));
}

ir::FunctionPtr CreateIllegalSimtCalleeReturnTupleFunction()
{
    return Function("foo", {}, {Scalar(ir::DataType::INT32), Scalar(ir::DataType::FP32)}, Seq({}),
                    ir::FunctionType::SIMT_CALLEE);
}

ir::FunctionPtr CreateIllegalSimtVfReturnValueFunction()
{
    return Function("simt_vf", {}, {Scalar(ir::DataType::INT32)}, Seq({}), ir::FunctionType::SIMT_VF,
                    {{ir::kMaxThreadsAttr, 256}});
}

ir::FunctionPtr CreateIllegalValuelessParamFunction()
{
    auto x = Var("x", ir::GetUnknownType());
    return Function("kernel", {x}, {}, Seq({}));
}

} // namespace create_ir
} // namespace test
} // namespace pypto
