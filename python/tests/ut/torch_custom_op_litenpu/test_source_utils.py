#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host source extraction tests; import leaf modules without loading the native extension."""

import ast
import importlib
import importlib.util
import inspect
from pathlib import Path
import sys
import textwrap
import types
import unittest
from unittest import mock

COMMON = Path(__file__).resolve().parents[4] / "python/pypto/extensions/torch_custom_op_litenpu/common"
SPEC = importlib.util.spec_from_file_location("source_utils_host", COMMON / "source_utils.py")
SOURCE_UTILS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SOURCE_UTILS)


def tag(note):
    return lambda function: function


@tag("def misleading")
def literal(value=3):
    # Preserve this comment and the original function body.
    return value + 1


@tag(
    "def misleading"
)
def multiline(value=3):
    return value + 1


@tag("label")  # def misleading
@tag("second")
def comment(value=3):
    return value + 1


@tag("""
def misleading():
    pass
""")
def string_block(value=3):
    return value + 1


def enclosing():
    @tag("def misleading")
    def nested(value=3):
        return value + 1
    return nested


@tag("ordinary label")
def ordinary(value=3):
    return value + 1


def bare(value=3):
    return value + 1


class SourceExtractionTests(unittest.TestCase):
    def test_real_inspect_sources_keep_the_function(self):
        functions = (literal, multiline, comment, string_block, enclosing(), ordinary, bare)
        for function in functions:
            with self.subTest(function=function.__name__):
                source = inspect.getsource(function)
                result = SOURCE_UTILS._unwrap_decorated_func_source(source)
                tree = ast.parse(result)
                self.assertEqual(tree.body[0].name, function.__name__)
                self.assertEqual(tree.body[0].decorator_list, [])
                namespace = {}
                exec(compile(result, "<extracted>", "exec"), namespace)
                self.assertEqual(namespace[function.__name__](), 4)
                self.assertEqual(namespace[function.__name__](8), 9)
                start = ast.parse(textwrap.dedent(source)).body[0].lineno - 1
                expected = "".join(source.splitlines(keepends=True)[start:]).lstrip(" \t")
                self.assertEqual(result, expected)

    def test_compile_snippet_uses_the_extracted_hook(self):
        import torch

        package_name = "source_utils_host_common"
        package = types.ModuleType(package_name)
        package.__path__ = [str(COMMON)]
        with mock.patch.dict(sys.modules, {package_name: package}):
            snippet = importlib.import_module(package_name + ".kernel_snippet")
            infer_shape = literal
            infer_shape.__annotations__["return"] = torch.Size
            try:
                emitted = snippet.build_kernel_compile_snippet(
                    create_kernel_func=bare,
                    infer_shape_func=infer_shape,
                    infer_dtype_func=ordinary,
                    n_inputs=1,
                )
            finally:
                infer_shape.__annotations__.pop("return")
        tree = ast.parse(emitted)
        names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertTrue({"literal", "ordinary", "bare", "__pypto_compile"}.issubset(names))
        self.assertIn("# Preserve this comment", emitted)
        compile(emitted, "<compile-snippet>", "exec")


if __name__ == "__main__":
    unittest.main()
