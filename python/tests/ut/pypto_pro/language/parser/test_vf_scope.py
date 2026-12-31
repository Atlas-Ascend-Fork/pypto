# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reject operations in the wrong execution domain before building invalid VF IR."""

import ast
import inspect
import os
from pathlib import Path
import re
import textwrap

from pypto_pro import ir
from pypto_pro._errors import InvalidOperation, NotSupported, PyptoProError
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
from pypto_pro.language.parser._ast_parser import ASTParser
from pypto_pro.runtime.kernel import parse_target_program
import pytest


def _parse_body(body, *, vector_function=False, target=ir.SectionKind.Vector, closure=None):
    source = "def kernel(n: pl.DT_INT64):\n" + textwrap.indent(body, "    ")
    parser = ASTParser(
        source_file=__file__,
        source_lines=source.splitlines(),
        target=target,
        debug_info=ir.IRDebugInfo(),
        closure_vars={"pl": pl, "vf": vf, **(closure or {})},
    )
    func_type = ir.FunctionType.SimdVF if vector_function else ir.FunctionType.Opaque
    return parser.parse_function(ast.parse(source).body[0], func_type=func_type)


def _check_ir_snapshot(printed: str, name: str) -> None:
    """Pin one VF TextDump under test_vf_scope_ir/; PYPTO_RENDER_IR=1 rewrites it."""
    text = re.sub(r"memref_id=\d+", "memref_id=<id>", printed).strip() + "\n"
    golden = Path(__file__).with_name("test_vf_scope_ir") / f"{name}.pypto"
    if os.environ.get("PYPTO_RENDER_IR"):
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(text, encoding="utf-8")
        return
    if not golden.exists():
        pytest.skip(f"missing IR golden {golden.name}; run with PYPTO_RENDER_IR=1 to generate")
    assert text == golden.read_text(encoding="utf-8")


@pytest.mark.parametrize("statement", [
    "mask = vf.create_mask()",
    "reg = vf.arange(0, dtype=pl.DT_INT32)",
    "low, high = vf.de_interleave(missing_a, missing_b)",
    "vf.store_align(missing_tile, missing_reg, missing_mask)",
    "value = 1 + vf.get_spr(missing_reg)",
])
@pytest.mark.parametrize("section", [None, "section_vector", "section_cube"])
def test_vf_operations_require_vector_function(statement, section):
    body = statement
    target = ir.SectionKind.Cube if section == "section_cube" else ir.SectionKind.Vector
    if section:
        body = f"with pl.{section}():\n" + textwrap.indent(body, "    ")
    with pytest.raises(InvalidOperation, match="can only be used inside @pl.vector_function") as error:
        _parse_body(body, target=target)
    assert error.value.span["filename"] == __file__
    assert error.value.span["line"] == (3 if section else 2)
    assert "Move VF register operations" in error.value.hint


def test_plain_helper_does_not_create_a_vf_scope():
    def helper():
        mask = vf.create_mask()  # noqa: F841

    @pl.jit(auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        helper()

    with pytest.raises(InvalidOperation, match="vf.create_mask") as error:
        parse_target_program(kernel, ir.SectionKind.Vector)
    assert error.value.span["line"] == inspect.getsourcelines(helper)[1] + 1


@pytest.mark.parametrize("statement", [
    "pl.load(missing_tile, missing_tensor, [0, 0])",
    "pl.add(missing_dst, missing_lhs, missing_rhs)",
    "pl.system.bar_all()",
    "pl.mutex.mutex_lock(missing_tile)",
    "tile = pl.make_tile(missing_type)",
    "tile_type = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)",
    "value = pl.get_block_idx()",
    "value: pl.DT_INT64 = pl.get_block_num()",
    "value = vf.arange(pl.get_block_idx(), dtype=pl.DT_INT32)",
    "value = pl.struct(field=1)",
    "for i in pl.range(pl.get_block_num()):\n    value = i",
])
def test_pl_operations_are_rejected_in_vf_scope(statement):
    with pytest.raises(NotSupported, match="is not supported inside @pl.vector_function") as error:
        _parse_body(statement, vector_function=True)
    assert error.value.span["line"] == 2
    assert "Move other pl.* operations outside" in error.value.hint


def test_simt_launch_is_rejected_in_vf_scope():
    @pl.vector_function(mode="simt", max_threads=32)
    def entry():
        return

    with pytest.raises(NotSupported, match="is not supported inside @pl.vector_function"):
        _parse_body("entry[32]()", vector_function=True, closure={"entry": entry})


def test_unknown_indexed_call_does_not_enter_simt_scope_check():
    with pytest.raises(NotSupported, match="Unsupported indexed function call"):
        _parse_body("missing_helper[32]()", vector_function=True)


@pytest.mark.parametrize("section", ["section_vector", "section_cube"])
@pytest.mark.parametrize("target", [ir.SectionKind.Vector, ir.SectionKind.Cube])
def test_sections_cannot_be_nested_in_vector_function(section, target):
    body = f"with pl.{section}():\n    value = 1"
    with pytest.raises(InvalidOperation, match="cannot be nested inside @pl.vector_function") as error:
        _parse_body(body, vector_function=True, target=target)
    assert f"pl.{section}" in error.value.message
    assert error.value.span["line"] == 2
    assert "calling kernel" in error.value.hint


@pytest.mark.parametrize("context", ["pl.section_vector", "scope", "pl.unsupported()"])
@pytest.mark.parametrize("vector_function", [False, True])
def test_unsupported_context_retains_context_diagnostic(context, vector_function):
    with pytest.raises(NotSupported, match="Unsupported context manager") as error:
        _parse_body(f"with {context}:\n    value = 1", vector_function=vector_function)
    assert context in error.value.message


def test_pl_error_reports_the_decorated_helper_source():
    @pl.vector_function
    def inner():
        pl.system.bar_all()

    @pl.vector_function
    def outer():
        inner()

    @pl.jit(auto_mutex=True)
    def kernel(n: pl.DT_INT64):
        outer()

    with pytest.raises(NotSupported, match="pl.system.bar_all") as error:
        parse_target_program(kernel, ir.SectionKind.Vector)
    assert error.value.span["line"] == inspect.getsourcelines(inner)[1] + 2


@pytest.mark.parametrize("body, closure, vector_function", [
    ("mask = make_mask()", {"make_mask": vf.create_mask}, False),
    ("reg = sequence(0, dtype=pl.DT_INT32)", {"sequence": vf.arange}, False),
    ("block = get_block()", {"get_block": pl.get_block_idx}, True),
])
def test_operation_aliases_are_not_resolved_as_ops(body, closure, vector_function):
    # Aliased spellings are unsupported by design: an operation is only its own
    # name, so an alias inlines as a plain (void) callable and can neither run
    # as an op nor bypass the execution-domain gate.
    with pytest.raises(PyptoProError):
        _parse_body(body, vector_function=vector_function, closure=closure)


def test_scalar_operations_remain_valid_in_vector_function():
    func = _parse_body(
        "value = pl.min(n, 64)\nvalue = pl.max(value, 0)\nvalue = value + pl.const(1, pl.DT_INT64)",
        vector_function=True,
    )
    body = func.body.stmts
    assert isinstance(body[0].value, ir.Min)
    assert isinstance(body[1].value, ir.Max)
    assert isinstance(body[2].value, ir.Add)
    _check_ir_snapshot(str(func), "test_scalar_operations_remain_valid_in_vector_function")


def test_scalar_astype_remains_valid_in_vector_function():
    func = _parse_body(
        "wide = pl.astype(n, pl.DT_INT32)\nnarrow = pl.astype(wide + 1, pl.DT_UINT16)",
        vector_function=True,
    )
    # The runtime expression `wide + 1` gets its own materialized Add statement,
    # so collect every Cast instead of assuming one statement per source line.
    casts = [
        stmt.value
        for stmt in func.body.stmts
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Cast)
    ]
    assert [cast.type.dtype for cast in casts] == [ir.DataType.INT32, ir.DataType.UINT16]


def test_scalar_astype_rejects_storage_only_dtype_in_vector_function():
    with pytest.raises(NotSupported, match="storage-only"):
        _parse_body("value = pl.astype(n, pl.DT_FP8E4M3FN)", vector_function=True)


def test_vf_range_and_constants_remain_valid():
    func = _parse_body(
        textwrap.dedent("""\
        for i in pl.range(n):
            mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            reg = vf.full(1.0, mask, dtype=pl.DT_FP32)
        """),
        vector_function=True,
    )
    loop = func.body.stmts[0]
    assert isinstance(loop, ir.ForStmt)
    _check_ir_snapshot(str(func), "test_vf_range_and_constants_remain_valid")


@pytest.mark.parametrize("after", [False, True])
def test_nested_vector_helpers_restore_caller_scope(after):
    @pl.vector_function
    def inner():
        mask = vf.create_mask()  # noqa: F841

    @pl.vector_function
    def outer():
        inner()
        inner()

    @pl.jit(auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        outer()
        outer()
        if after:
            mask = vf.create_mask()  # noqa: F841
        else:
            block = pl.get_block_idx()  # noqa: F841

    if after:
        with pytest.raises(InvalidOperation, match="vf.create_mask"):
            parse_target_program(kernel, ir.SectionKind.Vector)
    else:
        program = parse_target_program(kernel, ir.SectionKind.Vector).program
        func = program.get_function(kernel.__name__)
        calls = [
            stmt.value
            for stmt in func.body.stmts
            if (isinstance(stmt, ir.AssignStmt) and not stmt.targets)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.name == "simd.call"
        ]
        assert len(calls) == 2
        _check_ir_snapshot(str(program), "test_nested_vector_helpers_restore_caller_scope")


def test_vf_helper_accepts_register_parameter():
    @pl.vector_function
    def _store_reg(dst, reg):
        mask = vf.update_mask(64, dtype=pl.DT_FP32)
        vf.store_align(dst, reg, mask, 0)

    @pl.vector_function
    def _load_store(src, dst):
        reg = vf.load_align(src, 0)
        _store_reg(dst, reg)

    @pl.jit(auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        tile_type = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tile_type, addr=0x0000)
        dst = pl.make_tile(tile_type, addr=0x1000)
        with pl.section_vector():
            _load_store(src, dst)

    program = parse_target_program(kernel, ir.SectionKind.Vector).program
    func = program.get_function(kernel.__name__)
    calls = [
        stmt.value
        for stmt in func.body.stmts
        if isinstance(stmt, ir.AssignStmt)
        and not stmt.targets
        and isinstance(stmt.value, ir.Call)
        and stmt.value.name == "simd.call"
    ]
    assert [call.kwargs["callee"] for call in calls] == ["_load_store"]


# One helper per accessor: the parser reads these from source, so the cursor call has to be
# spelled literally -- a getattr(group, name)() indirection never reaches the tile-group route.
@pl.vector_function
def _advance_next(group):
    tile = group.next()
    reg = vf.load_align(tile, 0)
    vf.store_align(tile, reg, vf.create_mask(dtype=pl.DT_FP32), 0)


@pl.vector_function
def _advance_current(group):
    tile = group.current()
    reg = vf.load_align(tile, 0)
    vf.store_align(tile, reg, vf.create_mask(dtype=pl.DT_FP32), 0)


@pl.vector_function
def _advance_previous(group):
    tile = group.previous()
    reg = vf.load_align(tile, 0)
    vf.store_align(tile, reg, vf.create_mask(dtype=pl.DT_FP32), 0)


def _tile_group_kernel(advance):
    @pl.jit(auto_mutex=True)
    def kernel(x: pl.Tensor[[1, 128], pl.DT_FP32]):
        tile_type = pl.TileType(shape=[1, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        group = pl.make_tile_group(type=tile_type, addrs=[0, 512], mutex_ids=[0, 1])
        with pl.section_vector():
            advance(group)

    return kernel


@pytest.mark.parametrize(
    "advance, accessor",
    [(_advance_next, "next"), (_advance_current, "current"), (_advance_previous, "previous")],
    ids=["next", "current", "previous"],
)
def test_tile_group_accessor_is_rejected_inside_vector_function(advance, accessor):
    """A group accessor is lowered by _route_ir_node_method, ahead of the op-registry dispatch.

    A domain check placed after that route would let the cursor bump -- a struct.set plus the
    scalar arithmetic that picks the buffer, all plain CCE work -- land inside the VEC_SCOPE
    before the call was rejected, which is exactly what bisheng refuses to expand there. Such a
    kernel parses without a diagnostic, so nothing but this test separates the two orderings.
    """
    kernel = _tile_group_kernel(advance)
    with pytest.raises(InvalidOperation, match=rf"Tile-group accessor '\.{accessor}\(\)'") as error:
        parse_target_program(kernel, ir.SectionKind.Vector)
    assert error.value.span["line"] == inspect.getsourcelines(advance)[1] + 2
    assert "pass it to the vector function" in error.value.hint


@pytest.mark.parametrize("type_ctor", [ir.TensorType, ir.TileType])
def test_shaped_parameter_types_require_matching_rank_and_fixed_dimensions(type_ctor):
    from pypto_pro.language.parser._call_parser import _types_compatible

    expected = type_ctor([16, 32], ir.DataType.FP32)
    assert _types_compatible(expected, type_ctor([16, 32], ir.DataType.FP32))
    assert not _types_compatible(expected, type_ctor([16], ir.DataType.FP32))
    assert not _types_compatible(expected, type_ctor([16, 64], ir.DataType.FP32))
    assert not _types_compatible(expected, type_ctor([16, 32], ir.DataType.FP16))


def test_shaped_parameter_matching_checks_tensor_layout_and_ignores_tile_valid_shape():
    from pypto_pro.language.parser._call_parser import _types_compatible

    tensor = ir.TensorType([16, 32], ir.DataType.FP32)
    memref = ir.MemRef(ir.MemorySpace.Vec, ir.ConstInt(0, ir.DataType.INT64, ir.Span.unknown()), 2048)
    tile = ir.TileType([16, 32], ir.DataType.FP32, memref)
    nz = ir.TensorType([16, 32], ir.DataType.FP32, None, ir.TensorView([], ir.Layout.NZ))
    valid = ir.IRBuilder().tile_view([8, 16])
    assert not _types_compatible(tensor, nz)
    assert not _types_compatible(nz, tensor)
    assert _types_compatible(tile, ir.TileType([16, 32], ir.DataType.FP32, memref, valid))
    assert not _types_compatible(tile, tensor)


def test_register_parameter_types_match_codegen_type():
    from pypto_pro.language.parser._call_parser import _types_compatible

    fp16 = ir.RegType(ir.RegKind.VecReg, ir.DataType.FP16)
    fp32 = ir.RegType(ir.RegKind.VecReg, ir.DataType.FP32)
    mask_u16 = ir.RegType(ir.RegKind.PredReg, ir.DataType.UINT16)
    mask_fp32 = ir.RegType(ir.RegKind.PredReg, ir.DataType.FP32)
    assert _types_compatible(fp16, fp16)
    assert not _types_compatible(fp16, fp32)
    assert not _types_compatible(fp16, mask_u16)
    # MaskReg is a fixed C++ type; its dtype is only a placeholder.
    assert _types_compatible(mask_u16, mask_fp32)
