#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Program-level UCG token case."""

from pypto import ir


def _launch(sp, callee, n, deps=()):
    return ir.Call(
        "mpmd.launch",
        [ir.MakeTuple([n], sp), ir.MakeTuple(list(deps), sp)],
        {"callee": callee},
        ir.TokenType(),
        sp,
    )


def _token_launch(sp):
    b = ir.IRBuilder()
    n = ir.Var("n", ir.ScalarType(ir.DataType.INT32), sp)
    token = ir.Var("token", ir.TokenType(), sp)
    body = b.create_seq_stmts(
        [
            ir.AssignStmt([token], _launch(sp, "load", n), sp),
            ir.AssignStmt([], _launch(sp, "store", n, [token]), sp),
            ir.ReturnStmt([], sp),
        ],
        sp,
    )
    return b.create_function("token_launch", [n], [], body, sp)


def _token_tuple(sp):
    b = ir.IRBuilder()
    n = ir.Var("n", ir.ScalarType(ir.DataType.INT32), sp)
    token_type = ir.TokenType()
    tuple_type = ir.TupleType([token_type, token_type])
    tokens = ir.Var("tokens", tuple_type, sp)
    first = ir.Var("first", token_type, sp)
    second = ir.Var("second", token_type, sp)
    dep0 = ir.Var("dep0", token_type, sp)
    dep1 = ir.Var("dep1", token_type, sp)
    body = b.create_seq_stmts(
        [
            ir.AssignStmt(
                [tokens],
                ir.Call("tuple.make", [ir.ConstInt(2, ir.DataType.INT64, sp)], {}, tuple_type, sp),
                sp,
            ),
            ir.AssignStmt([first], _launch(sp, "prepare", n), sp),
            ir.AssignStmt([second], _launch(sp, "scale", n, [first]), sp),
            ir.AssignStmt(
                [],
                ir.Call(
                    "tuple.set",
                    [tokens, ir.ConstInt(0, ir.DataType.INT64, sp), first],
                    {},
                    ir.NoneType(),
                    sp,
                ),
                sp,
            ),
            ir.AssignStmt(
                [],
                ir.Call(
                    "tuple.set",
                    [tokens, ir.ConstInt(1, ir.DataType.INT64, sp), second],
                    {},
                    ir.NoneType(),
                    sp,
                ),
                sp,
            ),
            ir.AssignStmt(
                [dep0],
                ir.GetItemExpr(tokens, ir.ConstInt(0, ir.DataType.INT64, sp), sp),
                sp,
            ),
            ir.AssignStmt(
                [dep1],
                ir.GetItemExpr(tokens, ir.ConstInt(1, ir.DataType.INT64, sp), sp),
                sp,
            ),
            ir.AssignStmt([], _launch(sp, "merge", n, [dep0, dep1]), sp),
            ir.ReturnStmt([], sp),
        ],
        sp,
    )
    return b.create_function("token_tuple", [n], [], body, sp)


def build():
    sp = ir.Span.unknown()
    return ir.IRBuilder().create_program(
        [_token_launch(sp), _token_tuple(sp)], "token_program", sp)
