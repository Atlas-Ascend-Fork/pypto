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

"""Source capture and target-specific AST parsing for PyPTO Pro kernels."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import inspect
import re
import textwrap
from typing import Callable, TypeVar

from pypto.pypto_impl import ir
from pypto_pro.language.parser._ast_parser import ASTParser
from pypto_pro.language.parser._struct_parser import _CPP_KEYWORDS
from pypto_pro.language.typing.direction import TensorDirection

from .._errors import (
    CommonInner,
    InvalidArgument,
    InvalidType,
    NameNotFound,
    NotSupported,
    PyptoProError,
    RuntimeFailure,
    error_class_of_spec_message,
    message_of,
    remembered_span,
    span_of_spec_message,
    spec_head_of,
)


def _validate_kernel_name(name: str) -> None:
    """Validate a name that will become a global C++ kernel symbol."""
    if not isinstance(name, str):
        raise InvalidType("name must be a string")
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None or name in _CPP_KEYWORDS:
        raise InvalidArgument("name must be a valid ASCII C++ identifier")
    if name == "call_kernel":
        raise InvalidArgument("name 'call_kernel' is reserved for the JIT host launcher")
    if name.startswith("__") or re.match(r"_[A-Z]", name) or name in {"AICORE", "SK_BIND"}:
        raise InvalidArgument(f"name '{name}' is reserved for C++ or the kernel toolchain")


def _calculate_col_offset(source_lines: list[str]) -> int:
    """Calculate the column offset (indentation) of the first non-empty line.

    This is needed because ast.parse() requires code starting at column 0,
    but we need to report errors at the correct column in the original file.

    Args:
        source_lines: List of source code lines

    Returns:
        Column offset (number of leading spaces/tabs in first non-empty line)
    """
    for line in source_lines:
        if line.strip():  # Skip empty lines
            return len(line) - len(line.lstrip())
    return 0


def _parse_ast_tree(source_code: str, entity_type: str) -> ast.AST:
    """Parse source code into an AST tree with proper error handling.

    Args:
        source_code: Python source code to parse
        entity_type: Type of entity being parsed ("function" or "class") for error messages

    Returns:
        Parsed AST tree

    Raises:
        NotSupported: If the source code cannot be parsed
    """
    try:
        return ast.parse(source_code)
    except SyntaxError as e:
        raise RuntimeFailure(
            f"Failed to parse {entity_type} source: {e.msg}",
            hint=f"Check for Python syntax errors in your {entity_type}",
        ) from e


TypeASTNode = TypeVar("TypeASTNode", ast.FunctionDef, ast.ClassDef)


def _find_ast_node(tree: ast.AST, node_type: type[TypeASTNode], name: str, entity_type: str) -> TypeASTNode:
    """Find a specific AST node by type and name.

    Args:
        tree: AST tree to search
        node_type: Type of AST node to find (ast.FunctionDef or ast.ClassDef)
        name: Name of the node to find
        entity_type: Type of entity for error messages ("function" or "class")

    Returns:
        Found AST node

    Raises:
        NotSupported: If the node cannot be found
    """
    for node in ast.walk(tree):
        if isinstance(node, node_type) and node.name == name:
            return node

    raise NameNotFound(
        f"Could not find {entity_type} definition for {name}",
        hint=f"Ensure the {entity_type} is properly defined",
    )


def _attach_source_lines_to_error(error: PyptoProError, source_file: str, source_lines_raw: list[str]) -> None:
    """Attach source lines to a pypto_pro error if not already present.

    Args:
        error: Error to attach source lines to
        source_file: Path to the source file
        source_lines_raw: Raw source lines as fallback
    """
    if error.source_lines is None:
        # Use the span's filename if it differs (e.g., error in an inline function)
        target_file = source_file
        if error.span and isinstance(error.span, dict):
            span_file = error.span.get("filename")
            if span_file and span_file != source_file:
                target_file = span_file
        try:
            with open(target_file, encoding="utf-8") as f:
                error.source_lines = f.read().split("\n")
        except Exception:
            # Fallback to the raw source lines if we can't read the file
            error.source_lines = source_lines_raw


@dataclass
class KernelSourceInfo:
    """Working AST and source locations for one compilation.

    The JIT kernel owns the function, closure and decorator options. Each
    compilation gets its own AST so pipeline rewrites stay local.
    """

    _source_file: str
    _source_lines: list[str]
    _source_lines_raw: list[str]
    _line_offset: int
    _col_offset: int
    _func_def: ast.FunctionDef

    @property
    def program_span(self) -> ir.Span:
        return ir.Span(self._source_file, self._line_offset + 1, self._col_offset)


def extract_func_source_info(f: Callable) -> KernelSourceInfo:
    """Read the source and parse a fresh working AST for this compilation."""
    source_file = inspect.getfile(f)
    source_lines_raw, starting_line = inspect.getsourcelines(f)
    source_code = "".join(source_lines_raw)
    col_offset = _calculate_col_offset(source_lines_raw)
    source_code = textwrap.dedent(source_code)
    source_lines = source_code.split("\n")
    line_offset = starting_line - 1

    try:
        tree = _parse_ast_tree(source_code, "function")
        func_def = _find_ast_node(tree, ast.FunctionDef, f.__name__, "function")
    except PyptoProError as e:
        _attach_source_lines_to_error(e, source_file, source_lines_raw)
        raise

    return KernelSourceInfo(source_file, source_lines, source_lines_raw, line_offset, col_offset, func_def)


def targets_for_func_type(func_type: "ir.FunctionType") -> tuple["ir.SectionKind", ...]:
    """Single source of the entry-function-type to parse-target routing.

    The ASTParser interlock (``parse_function``) and the CCE codegen cross-check
    enforce the same pairing; this table is what the compile chains consult to
    pick a valid combination in the first place.
    """
    if func_type == ir.FunctionType.SimtKernel:
        return (ir.SectionKind.Vector,)
    if func_type == ir.FunctionType.AicpuKernel:
        return (ir.SectionKind.Aicpu,)
    return (ir.SectionKind.Cube, ir.SectionKind.Vector)


def validate_target_ops_or_raise(
    target: "ir.SectionKind", program: "ir.Program", *, explicit_sections_only: bool = False,
) -> None:
    """Check target placement and map C++ errors to DSL exceptions.

    Both compile chains validate target programs through this gate. AutoCV
    candidates restrict validation to explicit sections until placement is resolved.
    """
    try:
        ir.Pass.validate_target_ops(target, explicit_sections_only=explicit_sections_only)(program)
    except ValueError as exc:
        message = str(exc)
        wrapper = error_class_of_spec_message(message)
        if wrapper is None:
            raise
        raise wrapper(message) from None


def _project_auto_cv_program(program: ir.Program, target: ir.SectionKind) -> ir.Program | None:
    try:
        return ir.project_auto_cv_program(program, target)
    except ValueError as exc:
        wrapper = error_class_of_spec_message(str(exc))
        if wrapper is None:
            raise
        raise wrapper(str(exc)) from None


def _apply_parse_passes(program: "ir.Program", auto_mutex: bool, program_span: "ir.Span") -> "ir.Program":
    """Apply every parse-time IR pass to a freshly parsed target program.

    AUTO mutex IDs are allocated after parsing so a rejected program never
    reaches the planner. Failures keep their own DSL class and span when the
    C++ pass supplies one, falling back to the program span like the other
    parse-time diagnostics.
    """
    if auto_mutex:
        try:
            program = ir.Pass.allocate_mutex_ids()(program)
        except Exception as exc:
            wrapper = error_class_of_spec_message(str(exc)) or CommonInner
            raise wrapper(str(exc), span=span_of_spec_message(str(exc)) or program_span) from None
    return program


@dataclass(frozen=True)
class ParsedTarget:
    """IR and metadata produced by a single target parse."""

    program: ir.Program | None
    matched: bool
    param_directions: dict[int, TensorDirection]
    max_vec_tile_end: int
    requires_simt: bool
    has_tile_function: bool


def parse_target_program(
    kernel,
    target: ir.SectionKind,
    source_info: KernelSourceInfo | None = None,
    concrete_key=None,
    datatype_consts=None,
    bound_signature=None,
    observer=None,
    include_all_sections: bool = False,
) -> ParsedTarget:
    """Parse a target and return its IR, section match and parser metadata.

    Use the prepared AST when supplied, otherwise parse the original DSL.
    The invocation-local ``observer(program, parser)`` runs after AUTO mutex ID
    resolution. Parser tables retain their parse-time metadata. The observer
    must not mutate either object; its exceptions propagate to the caller.

    On unified cores, ``include_all_sections`` keeps Cube and Vector sections
    in source order in a single Program. AutoCV is unsupported on unified cores.
    An inactive AutoCV target returns no program and does not match.
    """
    if kernel._auto_cv and include_all_sections:
        raise NotSupported("auto_cv is not supported on unified cores")
    if source_info is None:
        source_info = extract_func_source_info(kernel._func)
    kernel_name = kernel._name if kernel._name is not None else kernel._func.__name__
    _validate_kernel_name(kernel_name)

    try:
        # The Program owns one IRDebugInfo; share it with the parser so all
        # semantic tuple metadata lands in the table the Program carries.
        debug_info = ir.IRDebugInfo()
        parser = ASTParser(
            source_info._source_file,
            source_info._source_lines,
            target,
            source_info._line_offset,
            source_info._col_offset,
            strict_ssa=False,
            closure_vars=kernel._closure_scope(),
            auto_mutex=kernel._auto_mutex,
            debug_info=debug_info,
            tilingkey_consts=concrete_key,
            datatype_consts=datatype_consts,
            bound_signature=bound_signature,
            # Kernels use a void ABI: they may early-return, but cannot return values.
            void_return_only=True,
            void_return_context="@pl.jit",
            allow_early_return=True,
            include_all_sections=include_all_sections,
            auto_cv=kernel._auto_cv,
            kernel_entry=True,
        )

        source_info._func_def.name = kernel_name
        try:
            ir_func = parser.parse_function(
                source_info._func_def,
                func_type=kernel._func_type,
                func_attrs=kernel._func_attrs,
            )
        except PyptoProError:
            raise
        except Exception as e:
            # An exception that passed through the op dispatcher carries the
            # span of the call it was parsing -- including one the interpreter
            # raised, such as a keyword the builder's signature does not
            # accept. ``_current_node`` only tracks the last expression
            # parsed, which lags behind inside a larger statement and would
            # point somewhere else entirely.
            # A C++ error states in its first line exactly which call failed --
            # it was handed that span at the dispatch gate. Prefer it: the two
            # fallbacks below only reach statement granularity.
            span = span_of_spec_message(str(e)) or remembered_span(e)
            if span is None:
                node = getattr(parser, '_current_node', None)
                if node is not None:
                    span = parser.span_tracker.get_span(node)
            if isinstance(e, (AttributeError, TypeError)):
                hint = (
                    "an internal type check failed while parsing; an argument may "
                    "have an unsupported type — check that kernel arguments match "
                    "the expected Tile/Tensor/scalar types"
                )
            else:
                hint = "Check your function definition for errors"
            # An error that already carries the mandatory first line states the code
            # its own check assigned; quoting only its reason would replace that code
            # with this wrapper's generic one. Keep the inner line whole -- it already
            # ends with the reason -- and append just the context this frame adds.
            context = f"while parsing kernel function '{kernel._func.__name__}'"
            inner_head = spec_head_of(str(e))
            if inner_head:
                message = f"{inner_head} ({context})"
            else:
                message = (f"Failed to parse kernel function '{kernel._func.__name__}': "
                           f"{type(e).__name__}: {message_of(e)}")
            # The class name is what Python prints in the traceback, so it has to agree
            # with the code in the message. An inner error that carries a spec first
            # line already decided its code -- both sides key off the same enum, so
            # that code names exactly one class. Anything without a first line (an
            # interpreter-raised AttributeError, say) has no code of its own and keeps
            # the RuntimeFailure fallback this handler was written around.
            wrapper = error_class_of_spec_message(str(e)) or RuntimeFailure
            raise wrapper(message, span=span, hint=hint) from e

        if ir_func.name in parser.external_funcs:
            raise InvalidArgument(
                f"kernel name '{ir_func.name}' conflicts with a referenced VF function",
                span=ir_func.span,
                hint="Choose a different @pl.jit(name=...) or rename the VF function.",
            )
        external_funcs = list(parser.external_funcs.values())
        program_span = source_info.program_span
        program = ir.Program(
            external_funcs + [ir_func], kernel_name, program_span, parser.debug_info
        )
        if parser.auto_cv:
            validate_target_ops_or_raise(target, program, explicit_sections_only=True)
            program = _project_auto_cv_program(program, target)
        if program is not None:
            program = _apply_parse_passes(program, kernel._auto_mutex, program_span)
        if observer is not None:
            observer(program, parser)
        return ParsedTarget(
            program=program,
            matched=program is not None if parser.auto_cv else parser.matched_target,
            param_directions=dict(parser.type_resolver.param_directions),
            max_vec_tile_end=parser.max_vec_tile_end,
            requires_simt=parser.requires_simt,
            has_tile_function=parser.has_tile_function and not (parser.auto_cv and target == ir.SectionKind.Cube),
        )

    except PyptoProError as e:
        _attach_source_lines_to_error(e, source_info._source_file, source_info._source_lines_raw)
        raise
