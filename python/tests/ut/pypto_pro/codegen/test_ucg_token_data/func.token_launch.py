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
"""Token launch IR builder case."""

from pypto import ir


def _launch(sp, callee, n, deps=()):
    return ir.Call(
        "mpmd.launch",
        [ir.MakeTuple([n], sp), ir.MakeTuple(list(deps), sp)],
        {"callee": callee},
        ir.TokenType(),
        sp,
    )


def build():
    b = ir.IRBuilder()
    sp = ir.Span.unknown()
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
