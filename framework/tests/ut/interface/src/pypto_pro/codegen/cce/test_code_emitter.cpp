/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include <initializer_list>
#include <stdexcept>

#include "codegen/cce/code_emitter.h"
#include "pypto_pro/error.h"

namespace pypto::codegen {

TEST(CodeEmitterTest, DebugLineInfoDefaultsOff)
{
    CodeEmitter emitter;
    const ir::Span span("kernel.py", 42, 3);
    const pypto::pro::SpanScope source(span);
    emitter.IncreaseIndent();
    emitter.EmitLine("first();");
    emitter.EmitLine("");
    EXPECT_EQ(emitter.GetCode(), "    first();\n\n");
}

TEST(CodeEmitterTest, EveryEmissionRecordsTheSameDslLineAndEscapesFilename)
{
    CodeEmitter emitter(true);
    const ir::Span span("dir\\quoted\" name\t.py", 42, 3);
    {
        const pypto::pro::SpanScope source(span);
        emitter.EmitLine("first();");
        emitter.EmitLine("second();");
    }
    emitter.EmitLine("generated();");
    EXPECT_EQ(emitter.GetCode(), "// line 42 \"dir\\\\quoted\\\" name\\t.py\"\nfirst();\n"
                                 "// line 42 \"dir\\\\quoted\\\" name\\t.py\"\nsecond();\n"
                                 "// line 0\ngenerated();\n");
}

TEST(CodeEmitterTest, UnknownAndExceptionalScopesRestoreTheEnclosingSource)
{
    CodeEmitter emitter(true);
    const ir::Span outer("kernel.py", 42, 3);
    const ir::Span inner("helper.py", 17, 1);
    {
        const pypto::pro::SpanScope source(outer);
        {
            const pypto::pro::SpanScope unknown(ir::Span::Unknown());
            emitter.EmitLine("generated();");
        }
        try {
            const pypto::pro::SpanScope nested(inner);
            emitter.EmitLine("helper();");
            throw std::runtime_error("probe");
        } catch (const std::runtime_error&) {
            emitter.EmitLine("caller();");
        }
    }
    emitter.EmitLine("tail();");
    EXPECT_EQ(emitter.GetCode(), "// line 42 \"kernel.py\"\ngenerated();\n"
                                 "// line 17 \"helper.py\"\nhelper();\n"
                                 "// line 42 \"kernel.py\"\ncaller();\n"
                                 "// line 0\ntail();\n");
}

TEST(CodeEmitterTest, UnknownAndInvalidSpansEmitLineZero)
{
    for (const auto& span : {ir::Span::Unknown(), ir::Span("invalid.py", 0, 1), ir::Span("invalid.py", -1, 1),
                             ir::Span("invalid.py", 8, 0), ir::Span("invalid.py", 8, 1, 7, 1)}) {
        CodeEmitter emitter(true);
        const pypto::pro::SpanScope invalid(span);
        emitter.EmitLine("first();");
        emitter.EmitLine("");
        emitter.EmitLine("second();");
        EXPECT_EQ(emitter.GetCode(), "// line 0\nfirst();\n\n// line 0\nsecond();\n");
    }
}

TEST(CodeEmitterTest, BufferedCodeKeepsCommentsAfterClear)
{
    CodeEmitter emitter(true);
    const ir::Span span("kernel.py", 42, 3);
    {
        const pypto::pro::SpanScope source(span);
        emitter.EmitLine("body();");
    }
    const auto body = emitter.GetCode();
    emitter.Clear();
    emitter.EmitLine("prefix();");
    emitter.EmitRaw(body);
    emitter.EmitLine("suffix();");
    EXPECT_EQ(emitter.GetCode(), "// line 0\nprefix();\n// line 42 \"kernel.py\"\nbody();\n// line 0\nsuffix();\n");
}

} // namespace pypto::codegen
