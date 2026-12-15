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
    static constexpr char kHex[] = "0123456789abcdef";
    std::string result;
    result.reserve(name.size());
    for (unsigned char ch : name) {
        if (std::isalnum(ch) != 0) {
            result.push_back(static_cast<char>(ch));
        } else if (ch == '_') {
            // Underline is allowed, but we append "_U" to avoid conflicts with reserved keywords.
            result.append("_U");
        } else {
            result.push_back('_');
            result.push_back(kHex[ch >> 4]);
            result.push_back(kHex[ch & 0x0f]);
        }
    }
    if (result.empty() || std::isdigit(static_cast<unsigned char>(result.front())) != 0) {
        result.insert(result.begin(), '_');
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
