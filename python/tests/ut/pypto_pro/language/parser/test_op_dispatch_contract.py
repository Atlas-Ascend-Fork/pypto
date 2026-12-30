# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Dispatcher contract UTs, runnable without the native IR extension.

The IR objects below are test doubles. The registry, dispatcher, argument gate
and span tracker are loaded from their production files. These tests cover the
Python boundary, not native IR construction, lowering or device execution.
"""

from __future__ import annotations

import ast
import contextlib
import enum
import functools
import importlib.util
import inspect
from pathlib import Path
import struct
import sys
import types
from typing import Union

import pytest

_SOURCE = Path(__file__).resolve().parents[5] / "pypto_pro"


class _DType(enum.Enum):
    INT32 = "int32"
    INT64 = "int64"
    UINT32 = "uint32"
    UINT64 = "uint64"
    FP16 = "fp16"
    FP32 = "fp32"
    FP64 = "fp64"
    BOOL = "bool"

    def is_int(self):
        return self.value.startswith(("int", "uint"))

    def is_float(self):
        return self in (self.FP16, self.FP32, self.FP64)

    def is_storage_only(self):
        return False


class _Span:
    def __init__(self, filename="test.py", begin_line=1, begin_column=1, end_line=1, end_column=1):
        self.filename, self.begin_line, self.begin_column = filename, begin_line, begin_column
        self.end_line, self.end_column = end_line, end_column

    @staticmethod
    def unknown():
        return _Span()


class _ScalarType:
    def __init__(self, dtype):
        self.dtype = dtype


class _Expr:
    def __init__(self, value_type=None, span=None):
        self.type, self.span = value_type, span


class _Var(_Expr):
    pass


class _Const(_Expr):
    def __init__(self, value, dtype, span):
        super().__init__(_ScalarType(dtype), span)
        self.value = value


class _ConstInt(_Const):
    def __init__(self, value, dtype=_DType.INT64, span=None):
        super().__init__(value, dtype, span or _Span.unknown())


class _ConstFloat(_Const):
    def __init__(self, value, dtype=_DType.FP32, span=None):
        super().__init__(value, dtype, span or _Span.unknown())


class _ConstBool(_Const):
    def __init__(self, value, span=None):
        super().__init__(value, _DType.BOOL, span or _Span.unknown())


def _make_constant(value, dtype, span):
    if dtype == _DType.BOOL:
        return _ConstBool(bool(value), span)
    if dtype.is_float():
        return _ConstFloat(float(value), dtype, span)
    return _ConstInt(int(value), dtype, span)


class _TupleType:
    pass


class _PtrType:
    def __init__(self, type=None, memory_space=None):
        self.type = type
        self.memory_space = memory_space


class _StructType:
    def __init__(self, name="", fields=(), span=None, is_external=False):
        self.name = name
        self.fields = fields
        self.span = span
        self.is_external = is_external


def _window_type(ir):
    return ir.PtrType(ir.StructType("Window", [], None, True))


class _NoneType:
    pass


class _MakeTuple(_Expr):
    def __init__(self, elements, span):
        super().__init__(_TupleType(), span)
        self.elements = elements


class _TileType:
    def __init__(self, dtype):
        self.dtype = dtype
        self.shape = [_ConstInt(1)]


class _DispatchError(Exception):
    def __init__(self, message, *, span=None, hint=None, parser_retry=False):
        super().__init__(message)
        self.span, self.hint, self.parser_retry = span, hint, parser_retry


def _constant_value(value):
    if isinstance(getattr(value, "type", None), _NoneType):
        return True, None
    if isinstance(value, _Const):
        return True, value.value
    if isinstance(value, _MakeTuple):
        converted = [_constant_value(element) for element in value.elements]
        return (True, tuple(v for _, v in converted)) if all(known for known, _ in converted) else (False, None)
    return (False, None) if isinstance(value, (_Expr, ast.AST)) else (True, value)


@pytest.fixture
def runtime(monkeypatch):
    def module(name, **attributes):
        result = types.ModuleType(name)
        result.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, result)
        return result

    def load(name, relative):
        spec = importlib.util.spec_from_file_location(name, _SOURCE / relative)
        result = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, result)
        spec.loader.exec_module(result)
        return result

    ir = types.SimpleNamespace(
        Expr=_Expr, Var=_Var, BinaryExpr=type("BinaryExpr", (_Expr,), {}), ScalarType=_ScalarType,
        ConstInt=_ConstInt, ConstFloat=_ConstFloat, ConstBool=_ConstBool, MakeTuple=_MakeTuple,
        TileType=_TileType, TensorType=type("TensorType", (_TileType,), {}),
        ArrayType=type("ArrayType", (), {}),
        TupleType=_TupleType, PtrType=_PtrType, StructType=_StructType, NoneType=_NoneType,
        Cast=type("Cast", (_Expr,), {}),
        SimtGroupType=type("SimtGroupType", (), {}),
        SimtGroupKind=types.SimpleNamespace(**{
            name: name for name in ("ThreadBlock", "ThreadBlockTile", "CoalescedGroup", "GridGroup")
        }),
        Span=_Span, DataType=_DType, MemorySpace=types.SimpleNamespace(Vec="vec", Local="local"),
        FunctionType=types.SimpleNamespace(
            SimtVF="simt", SimtCallee="simt_callee", SimtKernel="simt_kernel",
            SimdVF="simd_vf", SimdCallee="simd_callee",
            SimdTileVF="simd_tile_vf", SimdTileCallee="simd_tile_callee",
            AicpuKernel="aicpu_kernel",
        ),
        SectionKind=types.SimpleNamespace(Cube="cube", Vector="vector"),
    )
    for name in (
        "pypto", "pypto_pro", "pypto_pro.ir", "pypto_pro.ir.op",
        "pypto_pro.language", "pypto_pro.language.parser",
    ):
        module(name, __path__=[])
    load("pypto_pro.language._cpp_keywords", "language/_cpp_keywords.py")
    module("pypto_pro.language.typing", __path__=[])
    module("pypto_pro.language.typing.struct", _struct_type_of=lambda value: None, _struct_types={})
    module("pypto.pypto_impl", ir=ir)
    module("pypto.pypto_impl.ir", **ir.__dict__, Call=_Expr, Function=_Expr)
    ir.RoundMode = enum.Enum("RoundMode", ["CAST_NONE"])
    module(
        "pypto_pro.ir._limits",
        INT32_MAX=2 ** 31 - 1, from_storage_int=lambda value, dtype: value,
        fits=lambda value, dtype: (True, "", None),
    )
    error_names = (
        "CommonExternal", "CommonInner", "InvalidArgument", "InvalidOperation", "InvalidShape",
        "InvalidType", "InvalidVal", "NameNotFound", "NotSupported", "OutOfRange",
    )
    errors = module("pypto_pro._errors")
    # Use the production ambient-location helpers rather than a second implementation.
    import contextvars
    error_tree = ast.parse((_SOURCE / "_errors.py").read_text(encoding="utf-8"))
    context_names = {"_CURRENT_SPAN", "_SPAN_ATTR"}
    context_functions = {"current_span", "get_current_span"}
    context_nodes = [
        node for node in error_tree.body
        if isinstance(node, ast.FunctionDef) and node.name in context_functions
        or isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        and node.target.id in context_names
        or isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in context_names for target in node.targets
        )
    ]
    context_tree = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *context_nodes,
    ], type_ignores=[])
    errors.__dict__.update(contextlib=contextlib, contextvars=contextvars, ir=ir)
    exec(compile(ast.fix_missing_locations(context_tree), "_error_context_helpers", "exec"), errors.__dict__)

    class AmbientDispatchError(_DispatchError):
        def __init__(self, message, *, span=None, **kwargs):
            super().__init__(message, span=span if span is not None else errors._CURRENT_SPAN.get(), **kwargs)

    errors.__dict__.update({name: type(name, (AmbientDispatchError,), {}) for name in error_names})
    errors.PyptoProError = _DispatchError
    errors.error_class_of_spec_message = lambda message: None
    ambient = []
    production_current_span = errors.current_span

    @contextlib.contextmanager
    def current_span(span):
        ambient.append((span, None))
        try:
            with production_current_span(span):
                yield
        finally:
            ambient.pop()

    errors.current_span = current_span
    utils = load("pypto_pro.ir._utils", "ir/_utils.py")
    load("pypto_pro.language._cpp_keywords", "language/_cpp_keywords.py")
    load("pypto_pro.language.typing.ptr", "language/typing/ptr.py")
    load("pypto_pro.language.typing.struct", "language/typing/struct.py")
    api = module("pypto_pro.language._api")
    simt = types.SimpleNamespace()
    module("pypto_pro.language._simt_api", Simt=simt)
    module("pypto_pro.language._system_api", System=types.SimpleNamespace())
    distribute = module("pypto_pro.language.distribute")
    vf = types.SimpleNamespace()
    module("pypto_pro.language._vf_api", Vf=vf)
    module(
        "pypto_pro.language.parser._expr_evaluator",
        ExprEvaluator=types.SimpleNamespace(ir_to_python_value=_constant_value),
    )
    module(
        "pypto_pro.language.parser.diagnostics",
        check_const_expr_fits_dtype=lambda *args, **kwargs: None,
        check_fits_dtype=lambda *args, **kwargs: None,
        make_const_int=lambda value, dtype=None, *, span, **kwargs: _make_constant(value, dtype or _DType.INT64, span),
    )
    registry = load("pypto_pro.ir.op._op_registry", "ir/op/_op_registry.py")
    checker = load("pypto_pro.language.parser._argument_checker", "language/parser/_argument_checker.py")
    tracker = load("pypto_pro.language.parser._span_tracker", "language/parser/_span_tracker.py")

    def declare(name, function):
        @functools.wraps(function)
        def declaration(*args, **kwargs):
            raise AssertionError("DSL declaration must not be executed")
        declaration.bind_declared = inspect.signature(function).bind
        owner, _, short = name.rpartition(".")
        setattr({"dist": distribute, "simt": simt, "vf": vf}.get(owner, api), short, declaration)

    # Reuse the real frontend helpers without importing the native runtime.
    helper_names = {
        "_dispatch_ast_op",
        "_dispatch_op", "_check_declared_params", "_check_declared_types", "_validate_op_scope",
        "parse_op_call", "_extract_op_name",
        "_parse_simt_template_call", "_parse_simd_template_call",
        "_instantiate_vf_call", "_instantiate_simd_function",
    }
    call_tree = ast.parse((_SOURCE / "language/parser/_call_parser.py").read_text(encoding="utf-8"))
    mixin = next(node for node in call_tree.body if isinstance(node, ast.ClassDef) and node.name == "CallParserMixin")
    helper_class = ast.ClassDef(
        name="ParserHelpers", bases=[], keywords=[], decorator_list=[],
        body=[node for node in mixin.body if isinstance(node, ast.FunctionDef) and node.name in helper_names],
    )
    parser_tree = ast.parse((_SOURCE / "language/parser/_ast_parser.py").read_text(encoding="utf-8"))
    parser_class = next(
        node for node in parser_tree.body if isinstance(node, ast.ClassDef) and node.name == "ASTParser"
    )
    helper_class.body.extend(
        node for node in parser_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "_in_simd_tile_body"
    )
    expression_tree = ast.parse((_SOURCE / "language/parser/_expression_parser.py").read_text(encoding="utf-8"))
    expression_mixin = next(node for node in expression_tree.body if isinstance(node, ast.ClassDef)
                            and node.name == "ExpressionParserMixin")
    helper_class.body.extend(
        node for node in expression_mixin.body
        if isinstance(node, ast.FunctionDef)
        and node.name in (
            "parse_list", "parse_tuple_literal", "_validate_subscript_value",
            "_get_object_method_op_name", "_route_ir_node_method", "_dispatch_struct_method",
        )
    )
    helper_class.body.append(next(
        node for node in expression_mixin.body
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_OBJECT_OP_PREFIXES" for target in node.targets
        )
    ))
    helper_module = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        *(node for node in call_tree.body if isinstance(node, ast.FunctionDef)
          and node.name == "_is_const_arg"),
        *(node for node in call_tree.body if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in ("_MAX_SIMT_THREADS", "_SIMT_ALLOWED_OPS")
            for target in node.targets
        )),
        helper_class,
    ], type_ignores=[])
    namespace = {
        "ast": ast, "ir": ir, "inspect": inspect, "_argument_checker": checker,
        "Vf": vf, "_language_api": api, "_distribute_api": distribute,
        "_const_int_value": utils._const_int_value,
        "_is_simt_func_type": lambda func_type: func_type in (
            ir.FunctionType.SimtVF, ir.FunctionType.SimtCallee, ir.FunctionType.SimtKernel
        ),
        "_is_simd_func_type": lambda func_type: func_type in (
            ir.FunctionType.SimdVF, ir.FunctionType.SimdCallee,
            ir.FunctionType.SimdTileVF, ir.FunctionType.SimdTileCallee,
        ),
        "_OP_REGISTRY": registry._OP_REGISTRY, "_AST_OP_REGISTRY": registry._AST_OP_REGISTRY,
        "_STRUCT_IMPLS": registry._STRUCT_IMPLS,
        "ExprEvaluator": types.SimpleNamespace(ir_to_python_value=_constant_value),
        **errors.__dict__,
    }
    exec(compile(ast.fix_missing_locations(helper_module), "_call_parser_helpers", "exec"), namespace)

    class Parser(namespace["ParserHelpers"]):
        _auto_mutex = False
        _TILE_GROUP_ACCESSORS = frozenset({"next", "current", "previous"})

        def __init__(self, source, values=None):
            self.span_tracker = tracker.SpanTracker("test.py", [source])
            self.call = ast.parse(source, mode="eval").body
            self.values = values or {}
            self.evaluated = []
            self.recorded = []
            self._current_func_type = "simt"
            self.folded = None
            self.target = ir.SectionKind.Cube
            self.expr_evaluator = types.SimpleNamespace(
                ir_to_python_value=_constant_value, try_eval_expr=lambda node: (False, None),
                closure_vars={"pl": api, "pld": distribute, "vf": vf},
            )

        def parse_expression(self, node, *, nested=True):
            if isinstance(node, ast.Attribute):
                raise errors.InvalidType("Attribute has no IR value", parser_retry=True)
            if isinstance(node, ast.Name) and node.id not in self.values:
                raise errors.NameNotFound(f"Undefined variable '{node.id}'", parser_retry=True)
            self.evaluated.append(ast.unparse(node))
            if isinstance(node, ast.Name):
                return self.values[node.id]
            if isinstance(node, ast.Constant):
                dtype = {int: _DType.INT64, float: _DType.FP32, bool: _DType.BOOL}.get(type(node.value))
                if dtype is not None:
                    return _make_constant(node.value, dtype, self.span_tracker.get_span(node))
                return _Expr(_NoneType()) if node.value is None else node.value
            if isinstance(node, ast.List):
                return self.parse_list(node)
            if isinstance(node, ast.Tuple):
                return self.parse_tuple_literal(node)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                value = self.parse_expression(node.operand)
                return _make_constant(-value.value if isinstance(node.op, ast.USub) else value.value,
                              value.type.dtype, self.span_tracker.get_span(node))
            if isinstance(node, ast.Subscript):
                raise AssertionError("atomic reference must not emit a scalar load")
            raise AssertionError(ast.dump(node))

        def _transfer_group_metadata(self, target, *sources):
            pass

        def _known_operation_operand(self, value):
            """Keep the dispatcher test double compatible with operand resolution."""
            return value

        def _known_parser_value(self, value):
            """The test double stores parsed values directly instead of in parser environments."""
            return value

        def _make_scalar_constant(self, value, dtype, span):
            return _make_constant(value, dtype, span)

        def _fold_const_binop(self, op_name, result, span):
            return self.folded

        def run(self, name):
            if not name.startswith("simt.") and name in registry._AST_OP_REGISTRY:
                self._current_func_type = "block"
            if name.startswith("simt.") or name in registry._AST_OP_REGISTRY:
                return self.parse_op_call(self.call)
            return self._dispatch_op(name, self.call, registry._OP_REGISTRY[name])

        def _record_op_access(self, op_name, operands, keyword_names, span):
            self.recorded.append((op_name, operands, keyword_names))

        def local_binding(self, name):
            return ("var", self.values[name]) if name in self.values else None

        def _group_op_prefix(self, value_type):
            return "TileGroup" if getattr(value_type, "name", None) == "tile_group" else None

    def simt_module():
        name = "pypto_pro.ir.op.simt_ops"
        # A cached module may still refer to the native IR classes from earlier tests.
        return load(name, "ir/op/simt_ops.py")

    def load_functions(relative, names, *, keep_decorators=False, **extra):
        """Run production helpers whose containing module requires the native IR."""
        tree = ast.parse((_SOURCE / relative).read_text(encoding="utf-8"))
        functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
        assert {node.name for node in functions} == set(names)
        if not keep_decorators:
            for node in functions:
                node.decorator_list = []
        future_imports = [
            node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == "__future__"
        ]
        module_tree = ast.Module(body=[*future_imports, *functions], type_ignores=[])
        function_globals = {
            "ast": ast, "ir": ir, "_ir_core": ir,
            **{name: value for name, value in vars(utils).items() if not name.startswith("__")},
            **errors.__dict__, **extra,
        }
        exec(compile(ast.fix_missing_locations(module_tree), relative, "exec", dont_inherit=True), function_globals)
        return types.SimpleNamespace(**{name: function_globals[name] for name in names})

    tuple_helpers = load_functions(
        "ir/_utils.py", ("_normalize_expr", "_to_make_tuple", "require_scalar_dtype"), _ir=ir, DataType=_DType,
    )
    namespace["_to_make_tuple"] = tuple_helpers._to_make_tuple
    utils.require_scalar_dtype = tuple_helpers.require_scalar_dtype

    return types.SimpleNamespace(
        registry=registry, Parser=Parser, errors=errors, ir=ir, utils=utils,
        declare=declare, ambient=ambient, load=load, simt_module=simt_module, load_functions=load_functions,
    )


class _Protocol(enum.IntEnum):
    URMA = 2
    ROCE = 4


@pytest.fixture
def channel_parser(runtime, monkeypatch):
    api = runtime.load_functions(
        "language/distribute.py", ("channel",),
        Window=type("Window", (), {}), Channel=object, Protocol=_Protocol,
    )
    runtime.declare("dist.channel", api.channel)
    distribute = sys.modules["pypto_pro.language.distribute"]
    monkeypatch.setattr(distribute, "CHANNEL_UB_BYTES", 256, raising=False)
    monkeypatch.setattr(distribute, "Protocol", _Protocol, raising=False)
    monkeypatch.setattr(runtime.ir, "Var", type("Var", (_Expr,), {}), raising=False)
    monkeypatch.setattr(
        runtime.ir, "create_op_call", lambda name, operands, attrs, span: (name, operands, attrs), raising=False,
    )
    runtime.load_functions(
        "ir/op/dist_ops.py", ("_build_channel", "_window_param"),
        keep_decorators=True, op_impl=runtime.registry.op_impl,
        __package__="pypto_pro.ir.op",
        _ChannelCreate=lambda window, index, ub_addr, protocol: (window, index, ub_addr, protocol),
        _normalize_expr=lambda value, span: _ConstInt(value, span=span),
    )

    def make_parser(arguments):
        window = runtime.ir.Var(_window_type(runtime.ir))
        scalar = runtime.ir.Var(_ScalarType(_DType.INT64))
        parser = runtime.Parser(f"pld.channel({arguments})", {"win": window, "rank": scalar})
        parser._current_func_type = "block"
        parser.max_vec_tile_end = 0
        return parser

    return make_parser


@pytest.mark.parametrize("arguments,expected_index", [
    ("win, 64, index=0", 0),
    ("win, 64, index=1", 1),
    ("win, 64, index=rank", "rank"),
])
def test_channel_builder_uses_parsed_operands(channel_parser, arguments, expected_index):
    parser = channel_parser(arguments)
    window, index, addr, protocol = parser.parse_op_call(parser.call)
    assert window is parser.values["win"]
    assert addr == 64
    assert protocol == _Protocol.URMA
    assert parser.max_vec_tile_end == 320
    if expected_index == "rank":
        assert index is parser.values["rank"]
    else:
        assert index.value == expected_index


@pytest.mark.parametrize("arguments,error,diagnostic", [
    ("win, rank, index=0", "InvalidType", "buffer must be a compile-time integer"),
    ("win, -64, index=0", "InvalidVal", "buffer must be at least 0"),
    ("win, 65, index=0", "InvalidVal", "64-byte aligned"),
    ("win, 64", "InvalidArgument", "missing (?:a|1) required(?: keyword-only)? argument: 'index'"),
    ("win, 64, peer=0", "InvalidArgument", "unexpected keyword argument 'peer'"),
    ("win, 64, index=-1", "InvalidVal", "index must be at least 0, got -1"),
    ("win, 64, index=None", "InvalidType", "index expects int"),
    ("win, 64, index=win", "InvalidType", "index expects int"),
    ("win, 64, 1", "InvalidArgument", "too many positional arguments"),
])
def test_channel_builder_rejects_invalid_operands(runtime, channel_parser, arguments, error, diagnostic):
    parser = channel_parser(arguments)
    with pytest.raises(getattr(runtime.errors, error), match=diagnostic):
        parser.parse_op_call(parser.call)
    assert parser.max_vec_tile_end == 0


@pytest.fixture
def buffer_channel_parser(runtime, monkeypatch):
    api = runtime.load_functions("language/distribute.py", ("buffer_channel",), Channel=object, BufferChannel=object)
    runtime.declare("dist.buffer_channel", api.buffer_channel)
    monkeypatch.setattr(
        runtime.ir, "create_op_call", lambda name, operands, attrs, span: (name, operands, attrs), raising=False,
    )
    runtime.load_functions(
        "ir/op/dist_ops.py", ("_build_buffer_channel",), keep_decorators=True,
        op_impl=runtime.registry.op_impl, _BufferChannelCreate=lambda *parts: parts,
    )

    def make_parser(arguments):
        channel_type = runtime.ir.StructType("Channel", [], None, True)
        channel = _Expr(runtime.ir.PtrType(channel_type, runtime.ir.MemorySpace.Local))
        parser = runtime.Parser(f"pld.buffer_channel({arguments})", {
            "ch": channel, "win": _Expr(_window_type(runtime.ir)),
            "n": _Expr(_ScalarType(_DType.INT64)),
        })
        parser._current_func_type = "block"
        parser.max_vec_tile_end = 256
        return parser

    return make_parser


def test_buffer_channel_builder_uses_channel_storage_ref(buffer_channel_parser):
    parser = buffer_channel_parser("ch, 512, 128")
    ch, addr, size = parser.parse_op_call(parser.call)
    assert ch is parser.values["ch"]
    assert (addr, size) == (512, 128)
    assert parser.max_vec_tile_end == 640


@pytest.mark.parametrize("arguments,error,diagnostic", [
    ("win, 512, 128", "InvalidType", "must be a Channel storage reference"),
    ("ch, n, 128", "InvalidType", "buf_addr must be a compile-time integer"),
    ("ch, 512, n", "InvalidType", "buf_bytes must be a compile-time integer"),
    ("ch, -64, 128", "InvalidVal", "buf_addr must be at least 0"),
    ("ch, 544, 128", "InvalidVal", "buf_addr must be a 64-byte aligned address"),
    ("ch, 512, 64", "InvalidVal", "buf_bytes must be at least 128"),
    ("ch, 512, 129", "InvalidVal", "buf_bytes must be a 64-byte multiple"),
])
def test_buffer_channel_dispatch_rejects_invalid_inputs(runtime, buffer_channel_parser, arguments, error, diagnostic):
    parser = buffer_channel_parser(arguments)
    with pytest.raises(getattr(runtime.errors, error), match=diagnostic):
        parser.parse_op_call(parser.call)
    assert parser.max_vec_tile_end == 256


@pytest.mark.parametrize("namespace,method", [
    ("simt.ThreadBlock", "size"), ("simt.ThreadBlockTile", "size"),
    ("simt.CoalescedGroup", "size"), ("simt.GridGroup", "size"),
    ("TileGroup", "next"),
])
def test_object_method_resolves_type_and_parses_receiver_once(runtime, monkeypatch, namespace, method):
    group_type = runtime.ir.SimtGroupType()
    group_type.kind = namespace.removeprefix("simt.")
    tile_group_type = _TupleType()
    tile_group_type.name = "tile_group"
    value_type = group_type if namespace.startswith("simt.") else tile_group_type
    obj = _Expr(value_type)
    op_name = f"{namespace}.{method}"
    result = _ConstInt(1)

    @runtime.registry.op_impl(op_name)
    def build(self, receiver, /, *, span):
        assert receiver is obj
        return result

    parser = runtime.Parser(f"obj.{method}()", {"obj": obj})
    parser._current_func_type = "simt" if namespace.startswith("simt.") else "ordinary_kernel"

    assert parser.parse_op_call(parser.call) is result
    assert parser.evaluated == ["obj"]
    assert parser.recorded == [(op_name, [], ())]


def test_external_struct_method_dispatches_through_builder(runtime):
    plain_struct = runtime.ir.StructType("Plain", [], None, True)
    parser = runtime.Parser("obj.rank()", {"obj": _Expr(runtime.ir.PtrType(plain_struct))})
    assert parser._route_ir_node_method(parser.call) is None

    custom_type = runtime.ir.StructType("Custom", [], None, True)
    receiver = _Expr(runtime.ir.PtrType(custom_type))
    result = _ConstInt(1)

    class CustomBuilder:
        def run(self, obj, /, *, span):
            assert obj is receiver
            return result

    custom_cls = type("Custom", (), {"__pypto_struct_type__": custom_type})
    runtime.registry.register_struct_impl(custom_cls, CustomBuilder)
    parser = runtime.Parser("obj.run()", {"obj": receiver})
    assert parser._route_ir_node_method(parser.call) is result
    assert parser.evaluated == ["obj"]


@pytest.mark.parametrize("parser_retry", [False, True])
def test_object_parse_error_declines_method_route(runtime, monkeypatch, parser_retry):
    parser = runtime.Parser("obj.size()")
    error = runtime.errors.InvalidType("Cannot parse object", parser_retry=parser_retry)

    def reject_object(node):
        raise error

    monkeypatch.setattr(parser, "parse_expression", reject_object)
    assert parser._route_ir_node_method(parser.call) is None


def test_object_method_builder_error_is_preserved(runtime):
    group_type = runtime.ir.SimtGroupType()
    group_type.kind = "ThreadBlock"
    parser = runtime.Parser("obj.size()", {"obj": _Expr(group_type)})
    error = runtime.errors.InvalidArgument("Invalid method argument", parser_retry=True)

    @runtime.registry.op_impl("simt.ThreadBlock.size")
    def build(self, obj, /, *, span):
        raise error

    with pytest.raises(runtime.errors.InvalidArgument) as caught:
        parser.parse_op_call(parser.call)
    assert caught.value is error


@pytest.mark.parametrize("source", ["tiles[0].current()", "pl.make_tile_group().next()"])
def test_tile_group_expression_receivers_remain_supported(runtime, monkeypatch, source):
    group_type = _TupleType()
    group_type.name = "tile_group"
    group = _Expr(group_type)
    parser = runtime.Parser(source, {"tiles": group})
    parser._current_func_type = "ordinary_kernel"
    monkeypatch.setattr(parser, "parse_expression", lambda node: group)

    @runtime.registry.op_impl(f"TileGroup.{parser.call.func.attr}")
    def build(self, receiver, /, *, span):
        assert receiver is group
        return receiver

    assert parser.parse_op_call(parser.call) is group


@pytest.mark.parametrize("module,function,op_name,source", [
    ("language/parser/_buffer_parser.py", "_build_group_next", "TileGroup.next", "obj.next(value=1)"),
])
def test_accessor_builder_rejects_explicit_arguments(runtime, module, function, op_name, source):
    helpers = runtime.load_functions(module, (function,))
    runtime.registry.op_impl(op_name)(getattr(helpers, function))

    group_type = _TupleType()
    group_type.name = "tile_group"
    obj_type = group_type
    parser = runtime.Parser(source, {"obj": _Expr(obj_type)})
    parser._current_func_type = "ordinary_kernel"
    with pytest.raises(TypeError):
        parser.parse_op_call(parser.call)
    assert parser.evaluated == ["obj", "1"]


@pytest.mark.parametrize("op_name,arguments", [
    ("simt.this_thread_block", ""), ("simt.this_grid", ""), ("simt.coalesced_threads", ""),
    ("simt.tiled_partition", "group, 8"),
])
def test_namespace_calls_fall_back_to_regular_dispatch(runtime, op_name, arguments):
    group = _Expr(runtime.ir.SimtGroupType())

    @runtime.registry.op_impl(op_name)
    def build(self, *args, span):
        if arguments:
            assert len(args) == 2 and args[0] is group and args[1].value == 8
        else:
            assert args == ()
        return op_name

    parser = runtime.Parser(f"pl.{op_name}({arguments})", {"group": group})
    assert parser.parse_op_call(parser.call) == op_name
    assert parser.evaluated == (["group", "8"] if arguments else [])


def test_builder_receives_ir_for_operands_and_static_keyword_attributes(runtime):
    def declaration(lhs: "int", rhs: "int", /, *, axis: "int" = 0):
        pass
    runtime.declare("example", declaration)

    @runtime.registry.op_impl("example")
    def build(self, lhs, rhs, *, axis=0, span):
        assert isinstance(lhs, _Expr) and isinstance(rhs, _Expr)
        assert isinstance(axis, _Expr) and axis.value == 2
        assert runtime.ambient[-1][0] is span
        return lhs, rhs, axis

    assert runtime.registry._OP_REGISTRY["example"] is build
    x = _Expr(_ScalarType(_DType.INT64))
    parser = runtime.Parser("pl.example(x, 3, axis=2)", {"x": x})
    lhs, rhs, axis = parser.run("example")
    assert lhs is x and rhs.value == 3 and axis.value == 2
    assert parser.evaluated == ["x", "3", "2"]
    assert parser.recorded == [("example", [(0, None, lhs), (1, None, rhs), (None, "axis", axis)], ("axis",))]
    assert runtime.ambient == []


@pytest.mark.parametrize("source,positional,keywords,evaluated", [
    ("pl.example(rhs=3, lhs=2)", (), ("rhs", "lhs"), ["3", "2"]),
    ("pl.example(2, rhs=3)", (2,), ("rhs",), ["2", "3"]),
    ("pl.example(2, 3)", (2, 3), (), ["2", "3"]),
])
def test_operands_keep_their_call_form_and_source_order(runtime, source, positional, keywords, evaluated):
    def declaration(lhs: "int", rhs: "int"):
        pass
    runtime.declare("example", declaration)

    @runtime.registry.op_impl("example")
    def build(self, *args, span, **kwargs):
        assert all(isinstance(value, _Expr) for value in (*args, *kwargs.values()))
        return args, kwargs

    parser = runtime.Parser(source)
    args, kwargs = parser.run("example")
    assert tuple(value.value for value in args) == positional
    assert tuple(kwargs) == keywords
    expected_kwargs = {name: {"lhs": 2, "rhs": 3}[name] for name in keywords}
    assert {name: value.value for name, value in kwargs.items()} == expected_kwargs
    assert parser.evaluated == evaluated


@pytest.mark.parametrize("source", ["pl.example(flag=False)", "pl.example(flag=True)"])
def test_boolean_keyword_is_ir_until_its_builder_requires_a_constant(runtime, source):
    @runtime.registry.op_impl("example")
    def build(self, *, flag, span):
        assert isinstance(flag, _Expr) and flag.type.dtype is _DType.BOOL
        return runtime.utils.require_const_bool(flag, subject="flag")

    assert runtime.Parser(source).run("example") is ("True" in source)


def test_parameter_name_does_not_make_an_integer_an_enum(runtime):
    def declaration(*, mode: "int"):
        pass
    runtime.declare("example", declaration)

    @runtime.registry.op_impl("example")
    def build(self, *, mode, span):
        return mode

    assert runtime.Parser("pl.example(mode=1)").run("example").value == 1


def test_declared_enum_rejects_an_integer_without_a_parameter_name_table(runtime):
    def declaration(*, selection):
        pass
    declaration.__annotations__["selection"] = "RoundMode"
    runtime.declare("example", declaration)

    @runtime.registry.op_impl("example")
    def build(self, *, selection, span):
        return selection

    source = "pl.example(selection=1)"
    with pytest.raises(runtime.errors.InvalidType, match="selection expects") as error:
        runtime.Parser(source).run("example")
    assert error.value.span.begin_column == 1
    enum_value = runtime.ir.RoundMode.CAST_NONE
    assert runtime.Parser("pl.example(selection=choice)", {"choice": enum_value}).run("example") is enum_value


def test_order_builder_extracts_integer_list_and_rejects_runtime_axes(runtime):
    helpers = runtime.load_functions(
        "ir/op/memory_ops.py", ("_prepare_order",),
    )

    @runtime.registry.op_impl("example")
    def build(self, *, order=None, span):
        return helpers._prepare_order(order)

    assert runtime.Parser("pl.example()").run("example") is None
    assert runtime.Parser("pl.example(order=[1, 0])").run("example") == [1, 0]
    source = "pl.example(order=[1, axis])"
    with pytest.raises(runtime.errors.InvalidType, match="compile-time integer") as error:
        runtime.Parser(source, {"axis": _Expr(_ScalarType(_DType.INT64))}).run("example")
    assert error.value.span.begin_column == 1


@pytest.mark.parametrize("sequence", ['["auto", 3]', '("auto", 3)'])
def test_sequence_rejects_strings_before_native_tuple_construction(runtime, sequence):
    @runtime.registry.op_impl("example")
    def build(self, value, *, span):
        raise AssertionError("must not reach builder")

    with pytest.raises(runtime.errors.InvalidType, match="Cannot convert .*str.* to IR expression"):
        runtime.Parser(f"pl.example({sequence})").run("example")


@pytest.mark.parametrize("dim, op", [(0, "block.row_sum"), (1, "block.col_sum")])
def test_dim_builder_selects_instruction_from_an_ir_constant(runtime, dim, op):
    runtime.ir.create_op_call = lambda name, args, attrs, span: name
    integer_helpers = runtime.load_functions(
        "ir/_utils.py", ("_const_int_value", "require_const_int"), _ir=runtime.ir,
    )
    helpers = runtime.load_functions(
        "ir/op/reduction_ops.py", ("_create_dim_op",), _DIM_REDUCE_DTYPES={},
        require_const_int=integer_helpers.require_const_int,
    )
    source = _Expr(_ScalarType(_DType.INT32))

    @runtime.registry.op_impl("example")
    def build(self, *, dim=0, span):
        return helpers._create_dim_op([source, source], row_op="row_sum", col_op="col_sum", dim=dim, span=span)

    assert runtime.Parser(f"pl.example(dim={dim})").run("example") == op
    assert runtime.Parser("pl.example()").run("example") == "block.row_sum"
    with pytest.raises(runtime.errors.InvalidType, match="compile-time integer"):
        runtime.Parser("pl.example(dim=n)", {"n": source}).run("example")
    for value in ("True", "1.5"):
        with pytest.raises(runtime.errors.InvalidType, match="compile-time integer"):
            runtime.Parser(f"pl.example(dim={value})").run("example")
    for value, bound in ((-1, "at least 0"), (2, "at most 1")):
        with pytest.raises(runtime.errors.InvalidVal, match=bound):
            runtime.Parser(f"pl.example(dim={value})").run("example")


@pytest.fixture
def layout_transform_helpers(runtime):
    runtime.ir.create_op_call = lambda name, args, attrs, span: (name, args, attrs, span)
    helpers = runtime.load_functions(
        "ir/op/matmul_ops.py", ("set_mm_layout_transform", "_build_system_set_mm_layout_transform"),
        _get_span_or_capture=lambda span: span or _Span.unknown(),
    )
    runtime.registry.op_impl("example")(helpers._build_system_set_mm_layout_transform)
    return runtime


@pytest.mark.parametrize("enabled", [False, True])
def test_layout_transform_routes_boolean_to_ctrl_bit(layout_transform_helpers, enabled):
    runtime = layout_transform_helpers
    op, args, attrs, span = runtime.Parser(f"pl.example(enabled={enabled})").run("example")
    assert (op, [arg.value for arg in args], attrs) == ("set_ctrl_spr", [51, 51, int(enabled)], {})
    assert all(arg.span is span for arg in args)


@pytest.mark.parametrize("value", [0, 1, 0.5, _Expr(_ScalarType(_DType.BOOL))])
def test_layout_transform_rejects_nonconstant_bool(layout_transform_helpers, value):
    runtime = layout_transform_helpers
    with pytest.raises(runtime.errors.InvalidType, match="enabled"):
        runtime.Parser("pl.example(enabled=value)", {"value": value}).run("example")


@pytest.fixture
def ctrl_spr_helpers(runtime):
    names = ("set_ctrl_spr", "get_ctrl_spr", "reset_ctrl_spr")
    declarations = runtime.load_functions("language/_api.py", names)
    builders = runtime.load_functions(
        "ir/op/system_ops.py", ("_validate_ctrl_bit_range", *(f"_ir_{name}" for name in names)),
    )
    runtime.ir.create_op_call = lambda name, args, attrs, span: (name, args, attrs, span)
    for name in names:
        runtime.declare(name, getattr(declarations, name))
        runtime.registry.op_impl(name)(getattr(builders, f"_ir_{name}"))
    return runtime


@pytest.mark.parametrize("operation", ["set_ctrl_spr", "get_ctrl_spr", "reset_ctrl_spr"])
@pytest.mark.parametrize("bits", ["-1, 46", "46, 64", "302, 302", "303, 303",
                                 "-210, -210", "-209, -209", "302, 46", "47, 303", "47, 46"])
def test_ctrl_spr_rejects_invalid_bit_ranges_before_ir(ctrl_spr_helpers, operation, bits):
    runtime = ctrl_spr_helpers
    tail = ", 1" if operation == "set_ctrl_spr" else ""
    with pytest.raises(runtime.errors.InvalidVal, match="start_bit|end_bit"):
        runtime.Parser(f"pl.{operation}({bits}{tail})").run(operation)


@pytest.mark.parametrize("operation", ["set_ctrl_spr", "get_ctrl_spr", "reset_ctrl_spr"])
@pytest.mark.parametrize("bits,subject", [("bad, 46", "start_bit"), ("46, bad", "end_bit")])
@pytest.mark.parametrize("bad", [_ConstBool(False), _Expr(_ScalarType(_DType.INT32))], ids=["bool", "runtime"])
def test_ctrl_spr_requires_constant_integer_indices(ctrl_spr_helpers, operation, bits, subject, bad):
    runtime = ctrl_spr_helpers
    tail = ", 1" if operation == "set_ctrl_spr" else ""
    with pytest.raises(runtime.errors.InvalidType, match=f"{subject} must be a compile-time integer constant"):
        runtime.Parser(f"pl.{operation}({bits}{tail})", {"bad": bad}).run(operation)


@pytest.mark.parametrize("operation,bits", [
    ("get_ctrl_spr", (0, 63)), ("get_ctrl_spr", (46, 47)),
    ("set_ctrl_spr", (46, 46)), ("reset_ctrl_spr", (47, 47)),
])
def test_ctrl_spr_preserves_valid_operands(ctrl_spr_helpers, operation, bits):
    runtime = ctrl_spr_helpers
    value = _Expr(_ScalarType(_DType.INT64))
    tail = ", value" if operation == "set_ctrl_spr" else ""
    name, args, _, _ = runtime.Parser(
        f"pl.{operation}({bits[0]}, {bits[1]}{tail})", {"value": value},
    ).run(operation)
    assert name == operation and [arg.value for arg in args[:2]] == list(bits)
    if operation == "set_ctrl_spr":
        assert args[2] is value  # Only indices must be constant; the written value may be dynamic.


@pytest.fixture
def hf32_helpers(runtime):
    tree = ast.parse((_SOURCE / "ir/op/system_ops.py").read_text(encoding="utf-8"))
    mode_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "HF32RoundMode")
    namespace = {"__name__": "pypto_pro.ir.op.system_ops", "IntEnum": enum.IntEnum}
    exec(compile(ast.Module(body=[mode_class], type_ignores=[]), "ir/op/system_ops.py", "exec"), namespace)
    mode_type = namespace["HF32RoundMode"]
    runtime.ir.create_op_call = lambda name, args, attrs, span: (name, args, attrs, span)
    declarations = runtime.load_functions(
        "language/_system_api.py", ("enable_hf32", "disable_hf32", "set_hf32_round_mode"), HF32RoundMode=mode_type,
    )
    for name, declaration in vars(declarations).items():
        declared = functools.wraps(declaration)(lambda *args, **kwargs: None)
        declared.bind_declared = inspect.signature(declaration).bind
        setattr(sys.modules["pypto_pro.language._system_api"].System, name, declared)
    return runtime.load_functions(
        "ir/op/system_ops.py",
        ("enable_hf32", "disable_hf32", "set_hf32_round_mode",
         "_build_system_enable_hf32", "_build_system_disable_hf32", "_build_system_set_hf32_round_mode"),
        HF32RoundMode=mode_type,
        _get_span_or_capture=lambda span: span or _Span.unknown(),
    ), mode_type


@pytest.mark.parametrize("operation", ["enable_hf32", "disable_hf32"])
def test_hf32_switch_dispatch_keeps_call_and_span(runtime, hf32_helpers, operation):
    helpers, _ = hf32_helpers
    name = f"system.{operation}"
    runtime.registry.op_impl(name)(getattr(helpers, f"_build_system_{operation}"))
    op, args, attrs, span = runtime.Parser(f"pl.system.{operation}()").run(name)
    assert (op, [arg.value for arg in args], attrs) == ("set_ctrl_spr", [46, 46, int(operation == "enable_hf32")], {})
    assert span.begin_line == 1 and span.begin_column == 1
    assert all(arg.span is span for arg in args)


@pytest.mark.parametrize(
    ("mode_name", "enum_value", "bit", "arguments"),
    [("NEAREST_AWAY", 0, 1, "mode"), ("NEAREST_EVEN", 1, 0, "round_mode=mode")],
)
def test_hf32_rounding_dispatches_enum_to_ctrl_bit(runtime, hf32_helpers, mode_name, enum_value, bit, arguments):
    helpers, mode_type = hf32_helpers
    name = "system.set_hf32_round_mode"
    runtime.registry.op_impl(name)(helpers._build_system_set_hf32_round_mode)
    mode = getattr(mode_type, mode_name)
    assert isinstance(mode, enum.IntEnum) and int(mode) == enum_value
    op, args, attrs, span = runtime.Parser(f"pl.system.set_hf32_round_mode({arguments})", {"mode": mode}).run(name)
    assert (op, [arg.value for arg in args], attrs) == ("set_ctrl_spr", [47, 47, bit], {})
    assert span.begin_line == 1 and span.begin_column == 1
    assert all(arg.span is span for arg in args)


@pytest.mark.parametrize(
    ("operation", "arguments"), [("enable_hf32", "1"), ("disable_hf32", "enabled=True")],
)
def test_hf32_switches_reject_arguments(runtime, hf32_helpers, operation, arguments):
    helpers, _ = hf32_helpers
    name = f"system.{operation}"
    runtime.registry.op_impl(name)(getattr(helpers, f"_build_system_{operation}"))
    with pytest.raises(runtime.errors.InvalidArgument):
        runtime.Parser(f"pl.system.{operation}({arguments})").run(name)


@pytest.mark.parametrize("mode", [0, True, 0.5, _ConstInt(0), _Expr(_ScalarType(_DType.INT32)),
                                  enum.IntEnum("OtherIntMode", {"VALUE": 0}).VALUE])
def test_hf32_rounding_rejects_nonenum_operand(runtime, hf32_helpers, mode):
    helpers, _ = hf32_helpers
    with pytest.raises(runtime.errors.InvalidType, match="round_mode must be a HF32RoundMode"):
        helpers.set_hf32_round_mode(mode)


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ("", "missing a required argument: 'round_mode'"),
        ("mode=mode", "unexpected keyword argument 'mode'"),
    ],
)
def test_hf32_rounding_rejects_invalid_arguments_in_frontend(runtime, hf32_helpers, arguments, reason):
    helpers, mode_type = hf32_helpers
    name = "system.set_hf32_round_mode"
    runtime.registry.op_impl(name)(helpers._build_system_set_hf32_round_mode)
    with pytest.raises(runtime.errors.InvalidArgument, match=reason) as error:
        runtime.Parser(f"pl.system.set_hf32_round_mode({arguments})", {"mode": mode_type.NEAREST_EVEN}).run(name)
    if not arguments:
        assert error.value.hint == "pl.system.set_hf32_round_mode(round_mode)"


def test_hf32_rounding_type_error_names_round_mode(runtime, hf32_helpers):
    helpers, _ = hf32_helpers
    name = "system.set_hf32_round_mode"
    runtime.registry.op_impl(name)(helpers._build_system_set_hf32_round_mode)
    with pytest.raises(runtime.errors.InvalidType, match="round_mode expects HF32RoundMode"):
        runtime.Parser("pl.system.set_hf32_round_mode(round_mode=0)").run(name)


@pytest.mark.parametrize("scale", [0, 1, 0.5])
def test_literal_scale_keeps_float_bit_encoding_and_runtime_bits_stay_ir(runtime, scale):
    helpers = runtime.load_functions(
        "ir/op/memory_ops.py", ("_prepare_scale", "_resolve_scale_param", "_encode_deq_scalar"),
        struct=struct, Expr=_Expr, ConstInt=_ConstInt, DataType=_DType, _validate_scaling_tile=lambda value: None,
    )

    @runtime.registry.op_impl("example")
    def build(self, *, scale, span):
        scale = helpers._prepare_scale(scale)
        return helpers._resolve_scale_param(scale)

    expected = struct.unpack("!I", struct.pack("!f", scale))[0]
    encoded, tile = runtime.Parser(f"pl.example(scale={scale})").run("example")
    assert tile is None and isinstance(encoded, _ConstInt)
    assert encoded.type.dtype == _DType.UINT64 and encoded.value == expected
    operand_span = _Span(begin_column=24, end_column=28)
    operand = _ConstFloat(float(scale), _DType.FP32, operand_span)
    encoded_operand, _ = runtime.Parser("pl.example(scale=operand)", {"operand": operand}).run("example")
    assert encoded_operand.span is operand_span
    bits = _Expr(_ScalarType(_DType.INT32))
    assert runtime.Parser("pl.example(scale=bits)", {"bits": bits}).run("example") == (bits, None)
    assert runtime.Parser("pl.example(scale=None)").run("example") == (None, None)
    with pytest.raises(runtime.errors.InvalidType, match="compile-time number"):
        runtime.Parser("pl.example(scale=False)").run("example")


@pytest.mark.parametrize("operation", ["set_cross_core", "wait_cross_core"])
@pytest.mark.parametrize("pipe", ["V", "S"])
@pytest.mark.parametrize("side", [None, "cube", "vector"])
@pytest.mark.parametrize("auto_cv", [False, True])
def test_cross_core_constant_and_runtime_ids_keep_their_instruction_forms(runtime, operation, pipe, side, auto_cv):
    runtime.ir.create_op_call = lambda name, args, attrs, span: (name, args, attrs)
    integer_helpers = runtime.load_functions(
        "ir/_utils.py", ("_const_int_value", "_is_int_type", "require_const_int", "require_int"), _ir=runtime.ir,
    )
    helpers = runtime.load_functions(
        "ir/op/system_ops.py",
        (operation, f"_build_{operation}", "_validate_integer_id", "_cross_core_event_limit",
         "_resolve_execute_on", "_execute_on_attrs"),
        Expr=_Expr, MAX_EVENT_ID=15, require_int=integer_helpers.require_int,
        PipeType=types.SimpleNamespace(S="S"),
        CrossCoreSyncMode=types.SimpleNamespace(INTRA_BLOCK=0, UNICAST_BLOCK=1),
        _get_span_or_capture=lambda span: span, _validate_concrete_pipe=lambda *args: None,
        _check_id_range=lambda *args, **kwargs: None,
    )
    runtime.registry.op_impl("example")(getattr(helpers, f"_build_{operation}"))
    event_id = _Expr(_ScalarType(_DType.INT32))

    def emit(operand):
        option = "" if side is None else f", execute_on={side!r}"
        parser = runtime.Parser(
            f"pl.example(pipe=pipe, event_id={operand}{option})", {"pipe": pipe, "event": event_id},
        )
        parser.auto_cv = auto_cv
        parser.placement_check_target = None if auto_cv else parser.target
        return parser.run("example")

    attrs = {"pipe": pipe, "sync_mode": 0}
    if auto_cv and side is not None:
        attrs["execute_on"] = side
    assert emit("7") == (f"system.{operation}", [], {**attrs, "event_id": 7})
    assert emit("event") == (f"system.{operation}_dyn", [event_id], attrs)


def test_invalid_signature_rejects_before_evaluating_any_argument(runtime):
    def declaration(value: "int", /):
        pass
    runtime.declare("example", declaration)

    @runtime.registry.op_impl("example")
    def build(self, value, *, span):
        raise AssertionError("must not reach builder")

    parser = runtime.Parser("pl.example(undefined, extra=side_effect())")
    with pytest.raises(runtime.errors.InvalidArgument, match="unexpected keyword"):
        parser.run("example")
    assert parser.evaluated == []


def test_value_type_gate_runs_before_the_builder(runtime):
    def declaration(value: "int", /):
        pass
    runtime.declare("example", declaration)

    @runtime.registry.op_impl("example")
    def build(self, value, *, span):
        raise AssertionError("must not reach builder")

    parser = runtime.Parser("pl.example(tile)", {"tile": _Expr(_TileType(_DType.FP32))})
    with pytest.raises(runtime.errors.InvalidType, match="expects.*int") as error:
        parser.run("example")
    assert error.value.span.begin_column == 1


def test_specific_builder_type_checks_can_supply_their_own_diagnostics(runtime):
    def declaration(value: "int", /):
        pass
    runtime.declare("example", declaration)

    @runtime.registry.op_impl("example")
    def build(self, value, *, span):
        return runtime.utils.require_const_int(value, subject="value")

    parser = runtime.Parser("pl.example(value)", {"value": _Expr(_ScalarType(_DType.INT64))})
    with pytest.raises(runtime.errors.InvalidType, match="must be a compile-time integer"):
        parser.run("example")


@pytest.mark.parametrize("source,key", [("pl.example(value)", 0), ("pl.example(value=value)", "value")])
def test_const_diagnostic_prefers_the_call_site_over_the_variable_definition(runtime, source, key):
    @runtime.registry.op_impl("example")
    def build(self, value, *, span):
        return runtime.utils.require_const_int(value, subject="value")

    definition_span = _Span(filename="definition.py", begin_line=7, end_line=7)
    value = _Expr(_ScalarType(_DType.INT64), definition_span)
    parser = runtime.Parser(source, {"value": value})
    with pytest.raises(runtime.errors.InvalidType, match="compile-time integer") as error:
        parser.run("example")
    assert error.value.span.filename == "test.py"
    assert error.value.span.begin_line == 1
    assert error.value.span.begin_column == 1
    assert value.span is definition_span


def test_shape_element_diagnostic_uses_call_context(runtime):
    @runtime.registry.op_impl("example")
    def build(self, *, shape, span):
        return runtime.utils.require_const_int(shape.elements[1], subject="shape[1]")

    value = _Expr(_ScalarType(_DType.INT64), _Span(begin_column=22, end_column=22))
    parser = runtime.Parser("pl.example(shape=[1, x])", {"x": value})
    with pytest.raises(runtime.errors.InvalidType, match=r"shape\[1\] must be a compile-time integer") as error:
        parser.run("example")
    assert error.value.span.begin_column == 1


def test_builder_uses_ir_source_and_span_without_inspecting_its_signature(runtime, monkeypatch):
    @runtime.registry.op_impl("example")
    def build(self, value, *, span):
        assert self is parser
        assert self.span_tracker.get_source_text(value.span) == "x"
        assert value.span.begin_column == 12
        assert not isinstance(value, ast.AST)
        return value

    value = _Expr(_ScalarType(_DType.INT64), _Span(begin_column=12, end_column=12))
    parser = runtime.Parser("pl.example(x)", {"x": value})
    monkeypatch.setattr(inspect, "signature", lambda *args, **kwargs: pytest.fail("Dispatcher must always pass self"))
    assert parser.run("example") is parser.values["x"]


def test_assert_condition_text_uses_the_call_site_for_a_preexisting_ir_value(runtime):
    source = "pl.pto_assert(flag)"
    def declaration(condition: "bool", /):
        pass
    runtime.declare("pto_assert", declaration)
    helpers = runtime.load_functions(
        "ir/op/debug_ops.py", ("_build_pto_assert",), pto_assert=lambda *args, **kwargs: kwargs["condition_text"],
    )
    runtime.registry.op_impl("pto_assert")(helpers._build_pto_assert)
    definition_span = _Span(filename="definition.py", begin_line=7, end_line=7)
    value = _Expr(_ScalarType(_DType.BOOL), definition_span)
    parser = runtime.Parser(source, {"flag": value})
    assert parser.run("pto_assert") == "flag"
    assert value.span is definition_span


def test_duplicate_registration_is_rejected(runtime):
    def build(self, span, /):
        pass
    runtime.registry.op_impl("example")(build)
    with pytest.raises(runtime.errors.InvalidOperation, match="Duplicate"):
        runtime.registry.op_impl("example")(build)


@pytest.mark.parametrize("written", ["False", "runtime_flag", "[1, 2]", "None"])
def test_ssa_vf_builder_lowers_constants_and_preserves_runtime_attributes(runtime, written):
    def declaration(*, flag):
        pass
    runtime.declare("vf.example", declaration)
    reg_ops = runtime.load("pypto_pro.ir.op.reg_ops", "ir/op/reg_ops.py")
    runtime.registry.op_impl("vf.example")(reg_ops._make_vf_builder("vf.example"))
    runtime.ir.create_op_call = lambda name, args, attrs, span: attrs
    flag = _Expr(_ScalarType(_DType.BOOL))
    parser = runtime.Parser(f"vf.example(flag={written})", {"runtime_flag": flag})
    parser._current_func_type = runtime.ir.FunctionType.SimdVF
    result = parser.parse_op_call(parser.call)
    expected = {"False": False, "runtime_flag": flag, "[1, 2]": (1, 2), "None": None}[written]
    assert result["flag"] == expected


def test_ssa_vf_scalar_range_check_uses_diagnostic_without_span_argument(runtime, monkeypatch):
    checked = []

    def check(value, dtype, *, api):
        checked.append((value, dtype, api))

    diagnostics = sys.modules["pypto_pro.language.parser.diagnostics"]
    monkeypatch.setattr(diagnostics, "check_const_expr_fits_dtype", check, raising=False)
    helpers = runtime.load("pypto_pro.ir.op.reg_ops", "ir/op/reg_ops.py")
    value = _ConstInt(1)
    helpers._check_vf_scalar_operands("adds", [value], _DType.INT32)
    assert checked == [(value, _DType.INT32, "vf.adds")]


@pytest.mark.parametrize("mode", ["simt", "simd"])
def test_vf_template_calls_use_shared_validation_without_error_span_arguments(runtime, mode):
    value = _Expr(_ScalarType(_DType.INT32))
    parser = runtime.Parser("helper(1, value)", {"value": value})
    callee = types.SimpleNamespace(name="helper", return_types=[])
    checked = []
    parser._validate_vf_function_arguments = lambda fn, args, *, kind: checked.append((fn, args, kind))

    def helper(a, b):
        pass

    if mode == "simt":
        runtime.ir.Op = lambda name: name
        parser._instantiate_simt_function = lambda name, fn, args: callee
        parser._make_call_with_return_type = lambda op, args, returns, span: (op, args)
        _, args = parser._parse_simt_template_call("helper", helper, parser.call)
        assert args == [value]
        expected_kind = "SIMT function"
    else:
        parser._instantiate_simd_function = lambda name, fn, args, func_type: callee

        result, args, span = parser._parse_simd_template_call(
            "helper", helper, parser.call, runtime.ir.FunctionType.SimdVF,
        )
        assert result is callee and args == [value]
        assert span.begin_column == 1
        expected_kind = "VF function"
    assert checked == [(callee, args, expected_kind)]


@pytest.mark.parametrize("source", ["pl.example(*xs)", "pl.example(**xs)"])
def test_unpacking_does_not_evaluate(runtime, source):
    @runtime.registry.op_impl("example")
    def build(self, *args, span, **kwargs):
        raise AssertionError("must not reach builder")
    parser = runtime.Parser(source)
    with pytest.raises(runtime.errors.InvalidArgument):
        parser.run("example")
    assert parser.evaluated == []


@pytest.mark.parametrize("source", [
    "pl.const(value, dtype)", "pl.const(1 + 2, dtype)", "pl.const(+2, dtype)",
])
def test_legacy_const_rejects_nonliteral_values_before_evaluation(runtime, source):
    def declaration(value, dtype, /):
        pass
    runtime.declare("const", declaration)
    helpers = runtime.load_functions("ir/op/scalar_ops.py", ("_parse_typed_constant",))
    runtime.registry.op_impl_ast("const")(helpers._parse_typed_constant)
    parser = runtime.Parser(source, {"dtype": _DType.INT32})
    with pytest.raises(runtime.errors.InvalidType, match="numeric literal"):
        parser.run("const")
    assert parser.evaluated == []


@pytest.mark.parametrize(("source", "expected", "dtype"), [
    ("pl.const(-2, dtype)", -2, _DType.INT32),
    ("pl.const(True, dtype)", 1, _DType.INT32),
    ("pl.const(-True, dtype)", -1, _DType.INT32),
    ("pl.const(True, dtype)", True, _DType.BOOL),
    ("pl.const(0.5, dtype)", 0.5, _DType.FP32),
])
def test_legacy_const_preserves_source_literal_forms(runtime, source, expected, dtype):
    def declaration(value, dtype, /):
        pass
    runtime.declare("const", declaration)
    helpers = runtime.load_functions("ir/op/scalar_ops.py", ("_parse_typed_constant",))
    runtime.registry.op_impl_ast("const")(helpers._parse_typed_constant)
    parser = runtime.Parser(source, {"dtype": dtype})
    result = parser.run("const")
    assert result.value == expected and result.type.dtype == dtype
    expected_type = _ConstBool if dtype == _DType.BOOL else _ConstFloat if dtype.is_float() else _ConstInt
    assert type(result) is expected_type
    assert parser.evaluated == ["dtype"]


@pytest.mark.parametrize(("source", "op_name", "error_name", "message"), [
    ("pl.struct(name, value=undefined)", "struct", "InvalidVal", "string struct name"),
    ("pl.struct('A' + 'B', value=undefined)", "struct", "InvalidVal", "string struct name"),
    ("pl.struct_array(size, 'S', value=undefined)", "struct_array", "InvalidType", "integer size"),
    ("pl.struct_array(1 + 2, 'S', value=undefined)", "struct_array", "InvalidType", "integer size"),
    ("pl.struct_array(-1, 'S', value=undefined)", "struct_array", "InvalidType", "integer size"),
])
def test_legacy_struct_literals_reject_before_field_evaluation(runtime, source, op_name, error_name, message):
    runtime.load("pypto_pro.language.parser._struct_parser", "language/parser/_struct_parser.py")
    parser = runtime.Parser(source)
    with pytest.raises(getattr(runtime.errors, error_name), match=message):
        parser.run(op_name)
    assert parser.evaluated == []


def test_legacy_struct_fields_can_use_framework_parameter_names(runtime):
    structure = runtime.load("pypto_pro.language.parser._struct_parser", "language/parser/_struct_parser.py")

    class Parser(runtime.Parser, structure.StructParserMixin):
        pass

    parser = Parser("pl.struct('S', span=1, self=2)")
    parser.named_fields = lambda value: None
    span = parser.span_tracker.get_span(parser.call)
    names, values = parser._parse_struct_fields(parser.call.keywords, "pl.struct()", span)
    assert names == ["span", "self"]
    assert [value.value for value in values] == [1, 2]


@pytest.mark.parametrize("source", [
    "pl.simt.atomic_example(tile, [0], 1)", "pl.simt.atomic_example(value=1, target=tile, offset=[0])",
])
def test_atomic_impl_preserves_parsed_coordinates_and_constants(runtime, source):
    def declaration(target, offset, value: "int"):
        pass
    runtime.declare("simt.atomic_example", declaration)
    simt = runtime.simt_module()

    @runtime.registry.op_impl("simt.atomic_example")
    def build(self, target, offset, value, *, span):
        return simt._build_atomic_call(
            self, lambda *args, **kwargs: args, target, offset, (value,), span,
        )

    tile = _Expr(_TileType(_DType.INT32))
    parser = runtime.Parser(source, {"tile": tile})
    container, offset, value = parser.run("simt.atomic_example")
    assert container is tile and offset.elements[0].value == 0
    assert value.value == 1 and value.type.dtype == _DType.INT64
    assert len(parser.evaluated) == 4 and set(parser.evaluated) == {"tile", "[0]", "0", "1"}


def test_atomic_operand_variable_retains_its_declared_dtype(runtime):
    def declaration(target, offset, value):
        pass
    runtime.declare("simt.example", declaration)
    simt = runtime.simt_module()

    @runtime.registry.op_impl("simt.example")
    def build(self, target, offset, value, *, span):
        return simt._build_atomic_call(self, lambda *args, **kwargs: args[2], target, offset, (value,), span)

    value = _Expr(_ScalarType(_DType.INT64))
    parser = runtime.Parser(
        "pl.simt.example(tile, [0], value)", {"tile": _Expr(_TileType(_DType.INT32)), "value": value},
    )
    assert parser.run("simt.example") is value


@pytest.mark.parametrize("operation, arguments", [
    ("atomic_add", "1.5"),
    ("atomic_cas", "1.5, 1"),
    ("atomic_cas", "1, 1.5"),
])
def test_atomic_integer_target_rejects_float_literal(runtime, operation, arguments):
    runtime.simt_module()
    parser = runtime.Parser(
        f"pl.simt.{operation}(tile, [0], {arguments})", {"tile": _Expr(_TileType(_DType.INT32))},
    )
    with pytest.raises(runtime.errors.InvalidType, match="must be an integer scalar"):
        parser.run(f"simt.{operation}")


def test_warp_impl_preserves_control_dtypes(runtime):
    runtime.ir.create_op_call = lambda name, args, attrs, span: (name, args)
    runtime.simt_module()
    value = _Expr(_ScalarType(_DType.INT32))
    parser = runtime.Parser("pl.simt.warp_shfl_up(value, delta=1)", {"value": value})
    name, operands = parser.run("simt.warp_shfl_up")
    assert name == "simt.warp_shfl_up" and operands[0] is value
    assert operands[1].value == 1 and operands[1].type.dtype == _DType.INT64
    assert operands[2].value == 32 and operands[2].type.dtype == _DType.INT32
    assert parser.evaluated == ["value", "1"]


@pytest.mark.parametrize("operation", ["warp_all", "warp_any", "warp_ballot"])
def test_warp_vote_preserves_literal_dtype(runtime, operation):
    runtime.ir.create_op_call = lambda name, args, attrs, span: (name, args)
    runtime.simt_module()
    parser = runtime.Parser(f"pl.simt.{operation}(predicate=1)")
    name, operands = parser.run(f"simt.{operation}")
    assert name == f"simt.{operation}"
    assert operands[0].value == 1 and operands[0].type.dtype == _DType.INT64
    assert parser.evaluated == ["1"]


def test_simt_operations_use_value_registration(runtime):
    runtime.simt_module()
    expected = {
        "atomic_add", "atomic_sub", "atomic_exch", "atomic_max", "atomic_min",
        "atomic_inc", "atomic_dec", "atomic_cas", "atomic_and", "atomic_or", "atomic_xor",
        "warp_all", "warp_any", "warp_ballot", "warp_shfl", "warp_shfl_up", "warp_shfl_down", "warp_shfl_xor",
    }
    assert all(f"simt.{name}" in runtime.registry._OP_REGISTRY for name in expected)
    assert not any(name.startswith("simt.") for name in runtime.registry._AST_OP_REGISTRY)


@pytest.mark.parametrize("operation", ["min", "max"])
def test_production_scalar_min_max_retains_frontend_folding(runtime, operation):
    def declaration(lhs: "int", rhs: "int", /):
        pass
    runtime.declare(operation, declaration)
    result = runtime.ir.BinaryExpr()
    setattr(runtime.ir, f"{operation}_", lambda lhs, rhs, span: result)
    runtime.load("pypto_pro.ir.op.scalar_ops", "ir/op/scalar_ops.py")
    parser = runtime.Parser(f"pl.{operation}(2, 3)")
    parser.folded = _ConstInt(2 if operation == "min" else 3, _DType.INT64, _Span())
    assert parser.run(operation) is parser.folded
    parser.folded = None
    assert parser.run(operation) is result


def test_legacy_handler_receives_unparsed_call(runtime):
    @runtime.registry.op_impl_ast("example")
    def parse(self, call):
        assert call is self.call
        assert runtime.ambient[-1][0].begin_column == 1
        return "legacy"

    parser = runtime.Parser("pl.example(undefined, side_effect())")
    assert parser.run("example") == "legacy"
    assert parser.evaluated == []


@pytest.mark.parametrize("first", ["op_impl", "op_impl_ast"])
def test_duplicate_registration_is_rejected_across_both_registries(runtime, first):
    def build(*args):
        pass
    getattr(runtime.registry, first)("example")(build)
    for decorator in (runtime.registry.op_impl, runtime.registry.op_impl_ast):
        with pytest.raises(runtime.errors.InvalidOperation, match="Duplicate"):
            decorator("example")(build)


def test_production_scalar_min_receives_ir_values(runtime):
    def declaration(lhs: "int", rhs: "int", /):
        pass
    runtime.declare("min", declaration)
    runtime.ir.min_ = lambda lhs, rhs, span: (lhs, rhs, span)
    runtime.load("pypto_pro.ir.op.scalar_ops", "ir/op/scalar_ops.py")
    value = _Expr(_ScalarType(_DType.INT64))
    parser = runtime.Parser("pl.min(x, 3)", {"x": value})
    lhs, rhs, span = parser.run("min")
    assert lhs is value and isinstance(rhs, _Expr) and rhs.value == 3
    assert parser.evaluated == ["x", "3"]


def test_production_named_tuple_accepts_fields_named_like_framework_parameters(runtime):
    runtime.load("pypto_pro.language.parser._struct_parser", "language/parser/_struct_parser.py")
    parser = runtime.Parser("pl.make_tuple(span=1, context=2, self=3, _fields=4)")
    parser.make_named_tuple = lambda values, names, span: dict(zip(names, values))
    fields = parser.run("make_tuple")
    assert {name: value.value for name, value in fields.items()} == {"span": 1, "context": 2, "self": 3, "_fields": 4}


@pytest.mark.parametrize("operation", [
    "atomic_add", "atomic_sub", "atomic_exch", "atomic_max", "atomic_min", "atomic_and", "atomic_or", "atomic_xor",
])
@pytest.mark.parametrize("arguments", ["tile, [0], 1", "value=1, target=tile, offset=[0]"])
def test_production_atomic_builder_preserves_reference_and_literal_dtype(runtime, operation, arguments):
    def declaration(target, offset, value: "int"):
        pass
    runtime.declare(f"simt.{operation}", declaration)
    runtime.ir.create_op_call = lambda name, args, attrs, span: (name, args, attrs)
    runtime.load("pypto_pro.ir.op.simt_ops", "ir/op/simt_ops.py")
    tile = _Expr(_TileType(_DType.INT32))
    parser = runtime.Parser(f"pl.simt.{operation}({arguments})", {"tile": tile})
    name, args, attrs = parser.run(f"simt.{operation}")
    assert name == f"simt.{operation}" and args[0] is tile
    assert args[1].elements[0].value == 0
    assert args[2].value == 1 and args[2].type.dtype == _DType.INT64
    assert len(parser.evaluated) == 4 and set(parser.evaluated) == {"tile", "[0]", "0", "1"}


def test_atomic_type_gate_rejects_scalar_target(runtime):
    def declaration(target, offset, value):
        pass
    declaration.__annotations__["target"] = "Union[Tile, Tensor]"
    runtime.declare("simt.atomic_add", declaration)
    runtime.simt_module()
    source = "pl.simt.atomic_add(scalar, [0], 1)"
    parser = runtime.Parser(source, {"scalar": _Expr(_ScalarType(_DType.INT32))})
    with pytest.raises(runtime.errors.InvalidType, match=r"target expects Union\[Tile, Tensor\]") as error:
        parser.run("simt.atomic_add")
    assert error.value.span.begin_column == 1


@pytest.mark.parametrize("op_name", ["thread_idx", "syncthreads", "cast", "sqrt", "atomic_add", "warp_all", "launch"])
@pytest.mark.parametrize("function_type", ["ordinary_kernel", "inline_helper"])
def test_simt_scope_rejects_before_evaluating_operands(runtime, op_name, function_type):
    runtime.simt_module()
    parser = runtime.Parser(f"pl.simt.{op_name}(undefined)")
    parser._current_func_type = function_type

    with pytest.raises(runtime.errors.InvalidOperation, match="can only be used inside a SIMT function"):
        parser.run(f"simt.{op_name}")
    assert parser.evaluated == []


@pytest.mark.parametrize("function_type", ["simt", "simt_callee", "simt_kernel"])
def test_simt_function_rejects_non_simt_ops_before_evaluating_operands(runtime, function_type):
    parser = runtime.Parser("pl.add(undefined)")
    parser._current_func_type = function_type
    with pytest.raises(runtime.errors.NotSupported, match="is not supported inside a SIMT function"):
        parser.parse_op_call(parser.call)
    assert parser.evaluated == []


@pytest.mark.parametrize("function_type", ["simt", "simt_callee", "simt_kernel"])
def test_simt_scope_accepts_simt_function_kinds(runtime, function_type):
    runtime.simt_module()
    runtime.ir.create_op_call = lambda name, args, attrs, span: name
    parser = runtime.Parser("pl.simt.syncthreads()")
    parser._current_func_type = function_type
    assert parser.run("simt.syncthreads") == "simt.syncthreads"


def test_indexed_simt_launch_passes_scope_validation_in_an_ordinary_kernel(runtime):
    parser = runtime.Parser("entry[1](undefined)")
    parser._current_func_type = "ordinary_kernel"
    parser._validate_op_scope("simt.launch")
    assert parser.evaluated == []


@pytest.mark.parametrize("op_name", ["simt.launch", "simt.syncthreads"])
def test_simt_operations_remain_forbidden_inside_inline_vf(runtime, op_name):
    parser = runtime.Parser("entry[1](undefined)")
    parser._current_func_type = runtime.ir.FunctionType.SimdVF
    parser._TILE_GROUP_ACCESSORS = frozenset()
    parser._VF_SCALAR_PL_OPS = frozenset()
    with pytest.raises(runtime.errors.NotSupported, match="is not supported inside @pl.vector_function"):
        parser._validate_op_scope(op_name)
    assert parser.evaluated == []


@pytest.mark.parametrize("source,op_name,parameters", [
    ("pl.simt.abs(value=tile)", "abs", ("value",)),
    ("pl.simt.min(1, rhs=tile)", "min", ("lhs", "rhs")),
    ("pl.simt.min(rhs=tile, lhs=1)", "min", ("lhs", "rhs")),
])
def test_production_simt_scalar_diagnostic_uses_the_declaration(runtime, source, op_name, parameters):
    namespace = {}
    exec(f"def declaration({', '.join(parameters)}): pass", namespace)
    declaration = namespace["declaration"]
    declaration.__annotations__ = {name: "Union[int, float]" for name in parameters}
    runtime.declare(f"simt.{op_name}", declaration)
    runtime.simt_module()
    parser = runtime.Parser(source, {"tile": _Expr(_TileType(_DType.INT32))})

    with pytest.raises(runtime.errors.InvalidType) as error:
        parser.run(f"simt.{op_name}")
    name = "value" if op_name == "abs" else "rhs"
    assert f"{name} expects Union[int, float]" in str(error.value)
    assert error.value.span.begin_column == 1


@pytest.mark.parametrize("source", [
    "pl.simt.min(value, 1)",
    "pl.simt.min(value, rhs=1)",
    "pl.simt.min(lhs=value, rhs=1)",
    "pl.simt.min(rhs=1, lhs=value)",
    "pl.simt.min(value, constant)",
])
@pytest.mark.parametrize("dtype", [_DType.INT32, _DType.FP16])
def test_simt_min_preserves_parsed_constant_dtype(runtime, source, dtype):
    def declaration(lhs: "Union[int, float]", rhs: "Union[int, float]"):
        pass

    runtime.declare("simt.min", declaration)
    runtime.ir.create_op_call = lambda name, args, attrs, span: (name, args)
    runtime.simt_module()
    value = _Expr(_ScalarType(dtype))
    constant = _ConstInt(1)
    parser = runtime.Parser(source, {"value": value, "constant": constant})

    name, operands = parser.run("simt.min")

    assert name == "simt.min" and operands[0] is value
    assert operands[1].type.dtype == _DType.INT64 and operands[1].value == 1
    assert constant.type.dtype == _DType.INT64


@pytest.mark.parametrize("operation, dtype", [("min", _DType.INT32), ("ldexp", _DType.FP32)])
@pytest.mark.parametrize("via_parser", [False, True])
def test_simt_rejects_invalid_constant_before_creating_ir(runtime, operation, dtype, via_parser):
    def unexpected_call(*args, **kwargs):
        pytest.fail("an invalid constant reached IR call creation")

    runtime.ir.create_op_call = unexpected_call
    simt = runtime.simt_module()
    value = _Expr(_ScalarType(dtype))
    literal = _ConstFloat(1.0)
    with pytest.raises(runtime.errors.InvalidType, match="must be an integer scalar") as error:
        if via_parser:
            parser = runtime.Parser(f"pl.simt.{operation}(x, c)", {"x": value, "c": literal})
            parser.run(f"simt.{operation}")
        else:
            getattr(simt, operation)(value, literal, span=_Span())
    assert error.value.span is literal.span


def test_simt_min_keeps_runtime_operand_types(runtime):
    def declaration(lhs: "Union[int, float]", rhs: "Union[int, float]"):
        pass

    runtime.declare("simt.min", declaration)
    runtime.ir.create_op_call = lambda name, args, attrs, span: (name, args)
    runtime.simt_module()
    value = _Expr(_ScalarType(_DType.INT32))
    other = _Expr(_ScalarType(_DType.INT64))
    parser = runtime.Parser("pl.simt.min(value, other)", {"value": value, "other": other})

    _, operands = parser.run("simt.min")

    assert operands[0] is value and operands[1] is other


def test_simt_sqrt_checks_declared_float(runtime):
    def declaration(value: float):
        pass

    runtime.declare("simt.sqrt", declaration)
    runtime.ir.create_op_call = lambda name, args, attrs, span: (name, args)
    runtime.simt_module()

    parser = runtime.Parser("pl.simt.sqrt(value=1.0)")
    _, operands = parser.run("simt.sqrt")
    assert operands[0].type.dtype == _DType.FP32 and operands[0].value == 1.0
    assert parser.evaluated == ["1.0"]

    for source in ("pl.simt.sqrt(1)", "pl.simt.sqrt(value=-1)"):
        parser = runtime.Parser(source)
        with pytest.raises(runtime.errors.InvalidType, match="value expects float"):
            parser.run("simt.sqrt")

    for nonliteral in (_ConstInt(1), _Expr(_ScalarType(_DType.INT64))):
        parser = runtime.Parser("pl.simt.sqrt(value=a)", {"a": nonliteral})
        with pytest.raises(runtime.errors.InvalidType, match="value expects float"):
            parser.run("simt.sqrt")


@pytest.fixture
def descriptor_registrations(runtime):
    api = runtime.load_functions(
        "language/_api.py", ("TileType", "Img2ColConfig"), MemorySpace=runtime.ir.MemorySpace,
    )
    runtime.declare("TileType", api.TileType)
    runtime.declare("Img2ColConfig", api.Img2ColConfig)
    runtime.load_functions(
        "ir/op/tile_ops.py", ("_build_tile_type",),
        keep_decorators=True, op_impl=runtime.registry.op_impl, MemorySpace=runtime.ir.MemorySpace,
        TileType=dict, TilePad=enum.Enum("TilePad", ["Null"]),
    )
    runtime.load_functions(
        "ir/op/memory_ops.py", ("_build_img2col_config",),
        keep_decorators=True, op_impl=runtime.registry.op_impl, Img2ColConfig=dict,
    )


@pytest.mark.parametrize("shape", ["[1, 32]", "(1, 32)", "dims"])
def test_tile_type_reads_constant_dimensions(runtime, descriptor_registrations, shape):
    source = f"pl.TileType(shape={shape}, valid_shape=[1, 16], dtype=dtype)"
    dims = _MakeTuple([_ConstInt(1), _ConstInt(32)], _Span())
    parser = runtime.Parser(source, {"dtype": _DType.INT32, "dims": dims})
    result = parser.run("TileType")
    assert result["shape"] == [1, 32] and result["valid_shape"] == [1, 16]
    assert result["dtype"] == _DType.INT32
    assert [entry[0] for entry in parser.recorded] == ["TileType"]


@pytest.mark.parametrize(("arguments", "expected"), [
    ("", {}),
    (", pad=None, compact=None", {"compact": None}),
    (", pad=0", {"pad": 0}),
    (", compact=0", {"compact": 0}),
])
def test_tile_type_forwards_pad_and_compact(runtime, descriptor_registrations, arguments, expected):
    parser = runtime.Parser(f"pl.TileType(shape=[1, 32], dtype=dtype{arguments})", {"dtype": _DType.INT32})
    result = parser.run("TileType")
    assert {key: result[key] for key in ("pad", "compact") if key in result} == expected


@pytest.mark.parametrize("parameter", ["shape", "valid_shape"])
def test_tile_type_runtime_shape_dimension_keeps_its_diagnostic(runtime, descriptor_registrations, parameter):
    shape = "[1, n]" if parameter == "shape" else "[1, 32]"
    valid_shape = "[1, n]" if parameter == "valid_shape" else "None"
    source = f"pl.TileType(shape={shape}, valid_shape={valid_shape}, dtype=dtype)"
    parser = runtime.Parser(source, {"n": _Expr(_ScalarType(_DType.INT64)), "dtype": _DType.INT32})
    with pytest.raises(runtime.errors.InvalidType, match=rf"{parameter}\[1\].*compile-time integer") as error:
        parser.run("TileType")
    assert error.value.span.begin_column == 1
    assert "pl.set_validshape()" in error.value.hint


@pytest.mark.parametrize(("argument", "expected_pad_value"), [("", None), (", pad_value=2", 2)])
def test_img2col_config_preserves_runtime_padding(runtime, descriptor_registrations, argument, expected_pad_value):
    source = f"pl.Img2ColConfig(kernel=[3, 2], stride=(1, 2), dilation=[1, 1], padding=[0, n, 0, 1]{argument})"
    n = _Expr(_ScalarType(_DType.INT64))
    parser = runtime.Parser(source, {"n": n})
    result = parser.run("Img2ColConfig")
    assert result["kernel"] == [3, 2] and result["stride"] == [1, 2] and result["dilation"] == [1, 1]
    assert result["padding"][1] is n
    if expected_pad_value is None:
        assert "pad_value" not in result
    else:
        assert result["pad_value"] == expected_pad_value
    assert [entry[0] for entry in parser.recorded] == ["Img2ColConfig"]


def test_img2col_config_rejects_runtime_geometry(runtime, descriptor_registrations):
    source = "pl.Img2ColConfig(kernel=[n, 3], stride=[1, 1], dilation=[1, 1], padding=[0, 0, 0, 0])"
    parser = runtime.Parser(source, {"n": _Expr(_ScalarType(_DType.INT64))})
    with pytest.raises(runtime.errors.InvalidType, match=r"kernel\[0\].*compile-time integer") as error:
        parser.run("Img2ColConfig")
    assert "padding accepts compile-time constants or runtime integer scalars" in error.value.hint


def test_img2col_config_runs_declaration_checks(runtime, descriptor_registrations):
    parser = runtime.Parser("pl.Img2ColConfig(kernel=[undefined, 2], stride=[1, 1], dilation=[1, 1])")
    with pytest.raises(runtime.errors.InvalidArgument, match="padding"):
        parser.run("Img2ColConfig")
    assert parser.evaluated == []

    parser = runtime.Parser("pl.Img2ColConfig(kernel=3, stride=[1, 1], dilation=[1, 1], padding=[0, 0, 0, 0])")
    with pytest.raises(runtime.errors.InvalidType, match="kernel expects Shape"):
        parser.run("Img2ColConfig")

    parser = runtime.Parser(
        "pl.Img2ColConfig(kernel=[3, 2], stride=[1, 1], dilation=[1, 1], padding=[0, 0, 0, 0], pad_value=None)"
    )
    with pytest.raises(runtime.errors.InvalidType, match="pad_value expects int"):
        parser.run("Img2ColConfig")


def test_legacy_adds_still_reaches_native_ir_validation(runtime):
    runtime.ir.create_op_call = lambda name, args, attrs, span: (name, args, attrs, span)
    # Execute the production decorator without loading unrelated native builders.
    path = _SOURCE / "ir/op/elementwise_ops.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    builder = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_build_adds")
    tree.body = [builder]
    scope = {"Expr": _Expr, "Span": _Span, "_ir_core": runtime.ir, "op_impl": runtime.registry.op_impl}
    exec(compile(tree, str(path), "exec"), scope)
    tile = _Expr(_TileType(_DType.INT32))
    tensor = _Expr(runtime.ir.TensorType(_DType.INT32))
    parser = runtime.Parser("pl.adds(out, src, 1)", {"out": tile, "src": tensor})
    name, args, attrs, span = parser.run("adds")
    assert name == "block.adds" and args[:2] == [tile, tensor] and args[2].value == 1
    assert attrs == {} and span.begin_column == 1


def test_registered_implementations_have_no_ast_parsing_or_tables():
    for path in (_SOURCE / "ir/op").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in ("register_table", "OpSpec"), path
            if isinstance(node, ast.FunctionDef) and any(
                isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name)
                and decorator.func.id == "op_impl" for decorator in node.decorator_list
            ):
                parameters = [*node.args.posonlyargs, *node.args.args]
                assert parameters[0].arg == "self", (path, node.name)
                assert "span" in [argument.arg for argument in node.args.kwonlyargs], (path, node.name)
                for child in ast.walk(node):
                    if isinstance(child, ast.Attribute):
                        assert child.attr not in ("parse_expression", "parse_op_kwargs"), path


@pytest.mark.parametrize("value", [0, 31])
def test_integer_primitives_accept_inclusive_bounds_and_runtime_values(runtime, value):
    constant = _ConstInt(value)
    assert runtime.utils.require_const_int(constant, subject="value", lower_bound=0, upper_bound=31) == value
    assert runtime.utils.require_int(constant, subject="value", lower_bound=0, upper_bound=31) == value
    dynamic = _Expr(_ScalarType(_DType.INT64))
    assert runtime.utils.require_int(dynamic, subject="value", lower_bound=0, upper_bound=31) is None
    with pytest.raises(runtime.errors.InvalidType, match="compile-time integer"):
        runtime.utils.require_const_int(dynamic, subject="value")


@pytest.mark.parametrize("value, bound", [(-1, "at least 0"), (32, "at most 31")])
def test_constant_integer_list_primitive_checks_each_element(runtime, value, bound):
    values = _MakeTuple([_ConstInt(0), _ConstInt(value)], _Span())
    with pytest.raises(runtime.errors.InvalidVal, match=r"ids\[1\] must be " + bound):
        runtime.utils.require_const_int_list(values, subject="ids", lower_bound=0, upper_bound=31)


@pytest.mark.parametrize("kind", ["python", "const_bool", "bool_const_int"])
def test_integer_primitives_do_not_accept_boolean_constants(runtime, kind):
    value = {"python": True, "const_bool": _ConstBool(True), "bool_const_int": _ConstInt(1, _DType.BOOL)}[kind]
    for require in (runtime.utils.require_int, runtime.utils.require_const_int):
        with pytest.raises(runtime.errors.InvalidType, match="integer"):
            require(value, subject="value")
    if kind == "python":
        with pytest.raises(runtime.errors.InvalidType, match="compile-time bool"):
            runtime.utils.require_const_bool(value, subject="value")
    else:
        assert runtime.utils.require_const_bool(value, subject="value") is True


@pytest.mark.parametrize("container", [list, tuple])
def test_sequence_primitives_reject_python_containers(runtime, container):
    values = container([_ConstInt(3)])
    for require in (runtime.utils.require_list, runtime.utils.require_const_int_list):
        with pytest.raises(runtime.errors.InvalidType, match="must be an IR tuple"):
            require(values, subject="axes")


def test_sequence_primitives_report_short_ir_tuples_as_invalid_values(runtime):
    values = _MakeTuple([], _Span())
    for require in (runtime.utils.require_list, runtime.utils.require_const_int_list):
        with pytest.raises(runtime.errors.InvalidVal, match="must contain at least 1 elements"):
            require(values, subject="axes", min_length=1)


def test_constant_integer_lists_reject_runtime_elements(runtime):
    dynamic = _Expr(_ScalarType(_DType.INT64))
    constant = _ConstInt(3)
    values = _MakeTuple([constant, dynamic], _Span())
    with pytest.raises(runtime.errors.InvalidType, match=r"axes\[1\] must be a compile-time integer"):
        runtime.utils.require_const_int_list(values, subject="axes")
    assert runtime.utils.require_const_int_list(_MakeTuple([constant], _Span()), subject="axes") == [3]


@pytest.mark.parametrize("entry", ["tensor_view", "printf", "wait_pre_task_end", "_mutex_op"])
def test_ir_validation_preserves_local_or_ambient_error_span(runtime, entry):
    source_span = _Span(begin_column=7)
    outer_span = _Span(begin_column=2)
    if entry == "tensor_view":
        helpers = runtime.load_functions(
            "ir/op/ptr_ops.py", (entry,), Expr=_Expr, _get_span_or_capture=lambda span: span,
        )
        args, kwargs = (_Expr(_ScalarType(_DType.INT32)), 0, [1]), {}
    elif entry == "printf":
        helpers = runtime.load_functions(
            "ir/op/debug_ops.py", (entry, "_normalize_location_flag"), _get_span_or_capture=lambda span: span,
        )
        args, kwargs = (None,), {}
    elif entry == "wait_pre_task_end":
        helpers = runtime.load_functions(
            "ir/op/system_ops.py", (entry, "_require_bool"), _get_span_or_capture=lambda span: span,
        )
        args, kwargs = (), {"force": "invalid"}
    else:
        helpers = runtime.load_functions(
            "ir/op/system_ops.py", (entry, "_create_mutex_op", "_validate_concrete_pipe"),
            _get_span_or_capture=lambda span, **kwargs: span, PipeType=enum.Enum("PipeType", ["V", "ALL"]),
        )
        args, kwargs = ("system.mutex_lock",), {"pipe": 0, "mutex_id": _ConstInt(0)}

    with runtime.errors.current_span(outer_span):
        with pytest.raises(runtime.errors.InvalidType) as caught:
            getattr(helpers, entry)(*args, **kwargs, span=source_span)
        assert runtime.errors.get_current_span() is outer_span
    # Local constructor errors can use the existing IR span; shared validators use the caller's context.
    expected_span = source_span if entry in ("tensor_view", "printf") else outer_span
    assert caught.value.span is expected_span


def test_enum_primitive_rejects_integers_and_members_of_another_enum(runtime):
    expected = enum.IntEnum("Expected", {"VALUE": 1})
    other = enum.IntEnum("Other", {"VALUE": 1})
    assert runtime.utils.require_enum(expected.VALUE, expected, subject="mode") is expected.VALUE
    for value in (1, other.VALUE, _ConstInt(1)):
        with pytest.raises(runtime.errors.InvalidType, match="must be a Expected"):
            runtime.utils.require_enum(value, expected, subject="mode")


def test_const_int_sequence_probe_only_extracts_ir_constants(runtime):
    constant = _ConstInt(3)
    dynamic = _Expr(_ScalarType(_DType.INT64))
    assert runtime.utils._const_int_values([constant, _ConstInt(4)]) == [3, 4]
    assert runtime.utils._const_int_values([]) == []
    for values in ([3, 4], [constant, 4], [constant, dynamic]):
        assert runtime.utils._const_int_values(values) is None


def test_legacy_tile_type_shape_probe_keeps_python_dimensions(runtime):
    helpers = runtime.load_functions("ir/op/tile_ops.py", ("_const_shape_ints", "_static_last_axis"))
    assert helpers._const_shape_ints([3, 4]) == [3, 4]
    assert helpers._const_shape_ints([3, _ConstInt(4)]) == [3, 4]
    assert helpers._const_shape_ints([3, True]) is None
    assert helpers._static_last_axis([_Expr(_ScalarType(_DType.INT64)), 4]) == 4


def test_const_int_probe_only_accepts_ir_integer_constants(runtime):
    bool_carrier = _ConstInt(1, _DType.BOOL)
    cast = runtime.ir.Cast(_ScalarType(_DType.INT64), _Span())
    cast.operand = _ConstInt(3)

    for value in (0, 3, True, False):
        assert runtime.utils._const_int_value(value) is None
    assert runtime.utils._const_int_value(_ConstInt(3)) == 3
    assert runtime.utils._const_int_value(bool_carrier) == 1
    assert runtime.utils._const_int_value(cast) is None
    assert runtime.utils.require_const_int(cast, subject="value") == 3
    with pytest.raises(runtime.errors.InvalidType, match="compile-time integer"):
        runtime.utils.require_const_int(bool_carrier, subject="value")


@pytest.mark.parametrize("source", [
    "pl.example(tile, [rows, 16])",
    "pl.example(tile, shape=[rows, 16])",
])
def test_dispatch_reports_parameter_errors_at_the_call(runtime, source):
    def declaration(tile, /, shape):
        pass
    runtime.declare("example", declaration)

    @runtime.registry.op_impl("example")
    def build(self, tile, shape, *, span):
        # The diagnostic label deliberately does not name a public parameter.
        runtime.utils.require_const_int(shape.elements[0], subject="valid row", upper_bound=16)

    rows = _ConstInt(17, span=_Span(filename="definition.py", begin_line=7, end_line=7))
    parser = runtime.Parser(source, {"tile": _Expr(_TileType(_DType.INT32)), "rows": rows})
    with pytest.raises(runtime.errors.InvalidVal, match="valid row must be at most 16") as caught:
        parser.run("example")
    assert parser.span_tracker.get_source_text(caught.value.span) == source
    assert caught.value.span.filename == "test.py"
    assert rows.span.filename == "definition.py"
    assert runtime.ambient == []




@pytest.mark.parametrize("name,value", [
    ("require_int", 3), ("require_const_int", 3),
    ("require_const_bool", True), ("require_const_number", 1.5),
])
def test_scalar_validators_reject_host_values(runtime, name, value):
    with pytest.raises(runtime.errors.InvalidType):
        getattr(runtime.utils, name)(value, subject="operand")


@pytest.mark.parametrize("source,marked", [
    ("pl.example([[0], [1, bad]])", "bad"),
    ("pl.example(ids=[[0], [1, bad]])", "bad"),
    ("pl.example(ids=values)", "values"),
])
def test_nested_list_validation_reports_indices_at_the_call(runtime, source, marked):
    def declaration(ids):
        pass
    runtime.declare("example", declaration)

    @runtime.registry.op_impl("example")
    def build(self, ids, *, span):
        for index, row in enumerate(runtime.utils.require_list(ids, subject="groups")):
            runtime.utils.require_const_int_list(row, subject=f"groups[{index}]", lower_bound=0)

    bad = _ConstInt(-1, span=_Span(filename="definition.py"))
    values = _MakeTuple([_MakeTuple([_ConstInt(0)], _Span()), _MakeTuple([_ConstInt(1), bad], _Span())], _Span())
    parser = runtime.Parser(source, {"bad": bad, "values": values})
    with pytest.raises(runtime.errors.InvalidVal, match=r"groups\[1\]\[1\]") as caught:
        parser.run("example")
    assert parser.span_tracker.get_source_text(caught.value.span) == source
    assert runtime.errors.get_current_span() is None
    assert runtime.ambient == []


def test_dispatch_binds_written_arguments_once(runtime):
    def declaration(value):
        pass
    runtime.declare("example", declaration)
    declared = sys.modules["pypto_pro.language._api"].example
    original = declared.bind_declared
    calls = []

    def bind(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    declared.bind_declared = bind

    @runtime.registry.op_impl("example")
    def build(self, value, *, span):
        return value

    runtime.Parser("pl.example(3)").run("example")
    assert sum(isinstance(args[0], ast.AST) for args, _ in calls) == 1


def test_automatic_span_restores_context_after_an_exception(runtime):
    outer = _Span(filename="outer.py", begin_line=3, end_line=3)
    inner = _Span(filename="inner.py", begin_line=8, end_line=8)
    with runtime.errors.current_span(outer):
        with pytest.raises(runtime.errors.InvalidVal) as caught:
            with runtime.errors.current_span(inner):
                raise runtime.errors.InvalidVal("bad operand")
        assert caught.value.span is inner
        assert runtime.errors.InvalidVal("outer").span is outer
    assert runtime.errors.get_current_span() is None


@pytest.mark.parametrize("bias_form", ["omitted", "positional", "keyword"])
def test_matmul_mx_builder_preserves_optional_bias(runtime, bias_form):
    def declaration(dst_tile, lhs_tile, rhs_tile, /, scale_a, scale_b, bias_tile=None, *, phase=None):
        pass
    runtime.declare("matmul_mx", declaration)
    calls = []
    slot_checks = []

    def construct(dst, lhs, rhs, scale_a, scale_b, bias=None, *, phase, span):
        calls.append((dst, lhs, rhs, scale_a, scale_b, bias, phase, span))
        return bias

    helpers = runtime.load_functions(
        "ir/op/matmul_ops.py", ("_build_matmul_mx", "_reject_sliced_l0_operands"),
        _ir_matmul_mx=construct,
    )
    runtime.registry.op_impl("matmul_mx")(helpers._build_matmul_mx)
    operands = {name: _Expr(_TileType(_DType.FP32)) for name in ("dst", "lhs", "rhs", "sa", "sb", "bias")}
    suffix = {"omitted": "", "positional": ", bias", "keyword": ", bias_tile=bias"}[bias_form]
    parser = runtime.Parser(f"pl.matmul_mx(dst, lhs, rhs, sa, sb{suffix})", operands)
    parser._check_mx_plane_slots = lambda op_name, args: slot_checks.append((op_name, args))
    expected_bias = None if bias_form == "omitted" else operands["bias"]
    assert parser.run("matmul_mx") is expected_bias
    assert calls[0][:6] == tuple(operands[name] for name in ("dst", "lhs", "rhs", "sa", "sb")) + (expected_bias,)
    assert parser.span_tracker.get_source_text(calls[0][-1]) == ast.unparse(parser.call)
    assert slot_checks == [("matmul_mx", tuple(operands[name] for name in ("dst", "lhs", "rhs", "sa", "sb")))]


@pytest.mark.parametrize("operation", ["load", "load_tile", "store", "store_tile"])
@pytest.mark.parametrize("explicit_hint", [False, True])
def test_transfer_builders_forward_l2_cache_mode(runtime, operation, explicit_hint):
    def construct(*args, **kwargs):
        return args, kwargs

    helpers = runtime.load_functions(
        "ir/op/memory_ops.py", (f"_build_{operation}",),
        **{f"_ir_{operation}": construct},
        _prepare_order=lambda value: value, _prepare_scale=lambda value: value,
        AtomicType=types.SimpleNamespace(AtomicNone="none"),
    )
    values = [_Expr(), _Expr(), _MakeTuple([_ConstInt(0)], _Span())]
    hint = object()
    kwargs = {"l2_cache_mode": hint} if explicit_hint else {}
    span = _Span()
    args, attributes = getattr(helpers, f"_build_{operation}")(None, *values, span=span, **kwargs)
    assert args == tuple(values)
    assert attributes["l2_cache_mode"] is (hint if explicit_hint else None)
    assert attributes["span"] is span


def test_storage_only_scalar_validation_uses_automatic_span(runtime):
    dtype = types.SimpleNamespace(is_storage_only=lambda: True)
    span = _Span(filename="scalar.py")
    with runtime.errors.current_span(span):
        with pytest.raises(runtime.errors.NotSupported, match="storage-only") as caught:
            runtime.utils.require_scalar_dtype(dtype, subject="scalar")
    assert caught.value.span is span


@pytest.mark.parametrize("target,limit", [("cube", 15), ("vector", 7), (None, 15)])
@pytest.mark.parametrize("delta", [0, 1])
def test_icache_preload_uses_target_bound_and_automatic_span(runtime, target, limit, delta):
    helpers = runtime.load_functions(
        "ir/op/system_ops.py", ("_build_icache_preload",),
        MAX_AIC_ICACHE_PRELOAD_LEN=15, MAX_AIV_ICACHE_PRELOAD_LEN=7,
        icache_preload=lambda value, span: value,
    )
    parser = types.SimpleNamespace(placement_check_target=target)
    value = _ConstInt(limit + delta)
    span = _Span()
    with runtime.errors.current_span(span):
        if delta:
            with pytest.raises(runtime.errors.InvalidVal, match=f"at most {limit}") as caught:
                helpers._build_icache_preload(parser, value, span=span)
            assert caught.value.span is span
        else:
            assert helpers._build_icache_preload(parser, value, span=span) is value


@pytest.mark.parametrize("auto_pipeline", [False, True])
def test_cached_vf_reparses_accesses_only_for_pipeline_analysis(runtime, auto_pipeline):
    parser = runtime.Parser("pl.foo()")
    def fn():
        pass

    cached = object()
    kind = runtime.ir.FunctionType.SimdVF
    cache_key = object()
    parser.vf_func_cache = {cache_key: cached}
    parser._vf_specialization_key = lambda *args: cache_key
    parser.auto_pipeline_enabled = auto_pipeline
    reparsed, registered = [], []
    parser._instantiate_vf_body = lambda *args, **kwargs: (reparsed.append(args) or object(), [])
    parser._register_vf_external = registered.append
    assert parser._instantiate_simd_function("foo", fn, [], kind) is cached
    assert len(reparsed) == int(auto_pipeline)
    assert registered == [cached]


@pytest.mark.parametrize("container", [list, tuple])
def test_dtype_constraints_follow_the_checked_objects(runtime, container):
    dtype = _DType.INT32
    allowed = (_DType.INT32, _DType.FP32)
    runtime.utils.require_dtype_in(dtype, allowed, subject="test")
    runtime.utils.require_dtypes_match(container([dtype, None, dtype]), dtype, subject="test")
    runtime.utils.require_dtypes_match(container([]), dtype, subject="test")
    with pytest.raises(runtime.errors.InvalidType, match="unsupported dtype"):
        runtime.utils.require_dtype_in(_DType.BOOL, allowed, subject="test")
    with pytest.raises(runtime.errors.InvalidType, match="dtype mismatch at index 2"):
        runtime.utils.require_dtypes_match(container([dtype, None, _DType.FP32]), dtype, subject="test")
