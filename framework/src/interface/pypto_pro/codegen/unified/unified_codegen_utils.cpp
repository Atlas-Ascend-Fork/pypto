/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "codegen/unified/unified_codegen.h"

#include <cctype>
#include <string>

namespace pypto {
namespace codegen {

std::string RenderIdentifier(const std::string& name)
{
    if (name.empty()) {
        return "var";
    }
    std::string result;
    result.reserve(name.size());
    const unsigned char first = static_cast<unsigned char>(name[0]);
    result.push_back((std::isalpha(first) != 0 || name[0] == '_') ? name[0] : '_');
    for (size_t i = 1; i < name.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(name[i]);
        result.push_back((std::isalnum(ch) != 0 || ch == '_') ? static_cast<char>(ch) : '_');
    }
    return result;
}

std::string RenderString(const std::string& value)
{
    std::string out = "\"";
    for (char ch : value) {
        switch (ch) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                out.push_back(ch);
                break;
        }
    }
    out += '"';
    return out;
}

std::string RenderUpperCase(const std::string& name)
{
    std::string result;
    result.reserve(name.size());
    for (char ch : name) {
        if (std::isalnum(static_cast<unsigned char>(ch)) != 0) {
            result.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
        } else {
            result.push_back('_');
        }
    }
    if (result.empty() || std::isdigit(static_cast<unsigned char>(result.front())) != 0) {
        result.insert(result.begin(), '_');
    }
    return result;
}

} // namespace codegen
} // namespace pypto
