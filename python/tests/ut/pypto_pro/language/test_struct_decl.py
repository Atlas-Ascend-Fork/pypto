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
"""UT for ``@pl.struct``: text dump and declaration validation."""

from pypto_pro import ir
from pypto_pro._errors import InvalidArgument, InvalidOperation, InvalidType
import pypto_pro.language as pl
import pytest


@pl.struct
class Segment:
    src: pl.DT_UINT64
    size: pl.DT_UINT32
    flags: pl.Array[8, pl.DT_UINT32]


@pl.struct
class UtScalars:
    count: pl.DT_INT64
    scale: pl.DT_FP32


def test_struct_type_text_dump():
    struct_type = Segment.__pypto_struct_type__
    assert struct_type.span.filename.endswith("test_struct_decl.py")
    # Type text is a reference; the schema is declared by a program dump.
    assert ir.text_dump_type(struct_type) == "struct<Segment>"
    assert ir.text_dump_type(UtScalars.__pypto_struct_type__) == "struct<UtScalars>"


def test_struct_declaration_validation():
    with pytest.raises(InvalidType):

        @pl.struct
        class UtPythonField:
            value: str

    with pytest.raises(InvalidType, match="must be an IR type"):

        @pl.struct
        class UtIntField:
            value: int

    with pytest.raises(InvalidType, match="must be an IR type"):

        @pl.struct
        class UtFloatField:
            value: float

    with pytest.raises(InvalidOperation):

        @pl.struct
        class UtKeywordField:
            int: pl.DT_UINT32

    with pytest.raises(InvalidArgument):

        @pl.struct
        class UtBadArray:
            value: pl.Array[0, pl.DT_UINT32]

    manual = ir.StructType("UtManual", [ir.StructField("value", ir.ScalarType(ir.INT32))])
    with pytest.raises(InvalidType, match="must be declared with @pl.struct"):

        @pl.struct
        class UtUsesManual:
            value: manual

    with pytest.raises(ValueError, match="previously declared at"):

        @pl.struct
        class Segment:  # noqa: F811 - conflicting redeclaration on purpose
            src: pl.DT_UINT32
