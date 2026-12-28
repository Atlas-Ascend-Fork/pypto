# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""GM handovers in automatic CV pipelines. No device launch is required."""

import ast
from collections import Counter
from contextlib import nullcontext
import importlib.util
import linecache
import textwrap
from types import SimpleNamespace

from pipeline_test_common import assert_targets_match_dumps, target_dump_path, transform
from pypto_pro._errors import (
    InvalidArgument,
    InvalidOperation,
    InvalidShape,
    InvalidType,
    InvalidVal,
    NotSupported,
    OutOfRange,
)
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
from pypto_pro.language.parser._ast_parser import ASTParser
from pypto_pro.language.parser._buffer_parser import TensorGroupFacts
from pypto_pro.runtime.kernel import extract_func_source_info, parse_target_program
from pypto_pro.runtime.pipeline._analyzer import analyze_pipeline, probe_kernel_facts
from pypto_pro.runtime.pipeline._dump import build_generated_file_source
from pypto_pro.runtime.pipeline._sync_graph import build_graph, plan_sync
from pypto_pro.runtime.pipeline._transformer import _compute_delays, _prune_const_branches
from pypto_pro.runtime.platform import NpuArch
import pytest
from test_common import assert_ir_matches_dump, capture_codegen

from pypto.pypto_impl import ir


# Declaration checks run through the real parser, including the non-pipeline path.
def _parse(statement, *, probe=True):
    source = (
        "def kernel(p: pl.Ptr[pl.DT_FP16], q: pl.Ptr[pl.DT_UINT8], i: pl.DT_INT64, x: pl.DT_FP32, "
        "t: pl.Tensor[[128, 64], pl.DT_FP16], nz: pl.Tensor[[64, 64], pl.DT_FP16, pl.NZ]):\n"
        + textwrap.indent(statement, "    ")
    )
    parser = ASTParser(
        __file__, source.splitlines(), ir.SectionKind.Vector, closure_vars={"pl": pl},
        auto_pipeline=probe, debug_info=ir.IRDebugInfo(),
    )
    func = parser.parse_function(ast.parse(source).body[0])
    return parser, func


@pytest.mark.parametrize("direction", ["fwd_ids", "bwd_ids"])
@pytest.mark.parametrize("ids,error", [
    ("1", InvalidType), ("[True]", InvalidType), ("[1.0]", InvalidType),
    ("[i]", InvalidType), ("[]", InvalidVal), ("()", InvalidVal),
])
@pytest.mark.parametrize("probe", [False, True])
def test_event_ids_require_nonempty_constant_integers(direction, ids, error, probe):
    with pytest.raises(error, match=direction) as caught:
        _parse(f"g = pl.make_tensor_group(p, [64, 64], depth=2, {direction}={ids})", probe=probe)
    assert f"{__file__}:2:" in str(caught.value)
    assert f"ErrCode: {int(error.error_code):06X}!" in str(caught.value)


@pytest.mark.parametrize("statement,error,reason", [
    ("pl.make_tensor(p, [64, 64], fwd_ids=[0])", InvalidArgument, "fwd_ids"),
    ("pl.make_tensor_group(p, [64, 64], None, None, 2, [1])", InvalidArgument, "keyword"),
    ("pl.make_tensor_group(p, [4], depth=1, fwd_id=[0])", InvalidArgument, "fwd_id"),
    ("pl.make_tensor_group(p, [4], depth=1, mutex_ids=[0])", InvalidArgument, "mutex_ids"),
    ("pl.make_tensor_group(p, [4], fwd_ids=[0])", InvalidArgument, "requires depth"),
    ("pl.make_tensor_group(p, [4], depth=0, bwd_ids=[0])", InvalidVal, "at least 1"),
    ("pl.make_tensor_group(p, [4], depth=-1, fwd_ids=[0])", InvalidVal, "at least 1"),
    ("pl.make_tensor_group(p, [4], depth=i, bwd_ids=[0])", InvalidType, "compile-time integer"),
    ("pl.make_tensor_group(p, [4], depth=True, fwd_ids=[0])", InvalidType, "compile-time integer"),
    ("pl.make_tensor_group(p, [4], depth=1.5, fwd_ids=[0])", InvalidType, "depth"),
    ("pl.make_tensor_group([p, p+4], [4], depth=3, fwd_ids=[0])", InvalidShape, "length 2"),
    ("pl.make_tensor_group([], [4], fwd_ids=[0])", InvalidVal, "at least 1"),
    ("pl.make_tensor_group(i, [4], depth=2, fwd_ids=[0])", InvalidType, "ptr"),
    ("pl.make_tensor_group([p, t], [4], fwd_ids=[0])", InvalidType, "cannot mix"),
    ("pl.make_tensor_group([p, q], [4], dtype=pl.DT_FP32, fwd_ids=[0])", InvalidType, "dtype"),
    ("pl.make_tensor_group(nz, [4], depth=1, fwd_ids=[0])", InvalidType, "ND layout"),
    ("pl.make_tensor_group(p, 4, depth=1, fwd_ids=[0])", InvalidType, "shape"),
    ("pl.make_tensor_group(p, [4], stride=1, depth=1, fwd_ids=[0])", InvalidType, "stride"),
    ("pl.make_tensor_group(p, [4, 4], [1], depth=1, fwd_ids=[0])", RuntimeError, "stride rank"),
    ("pl.make_tensor_group(p, [4], depth=2, fwd_ids=[0])[x]", InvalidType, "integer scalar"),
    ("pl.make_tensor_group(p, [4], depth=2, fwd_ids=[0])[0.5]", InvalidType, "integer scalar"),
])
def test_invalid_channel_declaration(statement, error, reason):
    with pytest.raises(error, match=reason) as caught:
        _parse("g = " + statement)
    code = InvalidShape.error_code if error is RuntimeError else error.error_code
    assert f"ErrCode: {int(code):06X}!" in str(caught.value)
    assert f"{__file__}:2:" in str(caught.value)


@pytest.mark.parametrize("source,depth", [
    ("p", "2"), ("t", "2"), ("[p, p + 4096]", "None"), ("[p, p + 4096]", "2"),
    ("[t, pl.tensor_view(t, [64, 0], [64, 64])]", "None"),
    ("[t, pl.tensor_view(t, [64, 0], [64, 64])]", "2"),
    ("q", "1"), ("[p]", "None"), ("[p]", "1"),
])
def test_tensor_slot_origins(source, depth):
    parser, func = _parse(
        f"g = pl.make_tensor_group({source}, [64, 64], None, pl.DT_FP16, depth={depth}, fwd_ids=[0])\n"
        "alias = g\na = alias[0]\nb = g[i]\nc = g.next()\nd = g.current()\ne = g.previous()"
    )
    (handle, decl), = parser.parse_facts.buffer_decls.items()
    size = 1 if source in ("q", "[p]") else 2
    assert isinstance(decl, TensorGroupFacts)
    assert (decl.memory, decl.depth, decl.fwd_ids, decl.bwd_ids) == (ir.MemorySpace.DDR, size, (0,), None)
    assert parser.is_buffer_group(handle) and not parser.is_tile_group(handle)
    assert parser.tensor_group_meta[handle] == size
    slots = {}
    for value, refs in parser.parse_facts.buffer_refs.items():
        if isinstance(value, ir.Var) and isinstance(value.type, ir.TensorType):
            ref, = refs
            assert ref.buffer is handle
            assert value.type.dtype == ir.DataType.FP16
            slots[value.name.rsplit("_", 1)[0]] = ref.slot
    assert sum(call.name == "struct.set" for call in _calls(func)) == int(size > 1)
    cursor = 0 if size == 1 else None
    assert [slots[key] for key in "abcde"] == [0, None, cursor, cursor, cursor]


def _calls(func):
    return [stmt.value for stmt in func.body.stmts
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)]


def test_ordinary_tensor_group_does_not_insert_sync():
    statement = "g = pl.make_tensor_group(p, [64, 64], depth=2{})\ntile_view = g.next()"
    plain, original = _parse(statement.format(""), probe=False)
    marked, actual = _parse(statement.format(", fwd_ids=[1, 2], bwd_ids=(3,)"), probe=False)
    for parser in (plain, marked):
        assert parser.tensor_group_meta
        assert not parser.parse_facts.buffer_decls
        assert not parser.parse_facts.buffer_refs
    # Explicit list arguments also create tuple constants. Neither path emits
    # system calls, and both perform the same view creation and cursor update.
    for func in (original, actual):
        assert [call.name for call in _calls(func)] == [
            "ptr.addptr", "ptr.make_tensor", "struct.create", "struct.set", "ptr.make_tensor",
        ]


@pytest.mark.parametrize("base,depth,offset", [("q", "2", 8128), ("[q, q+16384]", "None", 16384)])
def test_slot_pitch_in_pointer_elements(base, depth, offset):
    parser, func = _parse(
        f"g = pl.make_tensor_group({base}, [64,64], [128,1], pl.DT_FP16, depth={depth}, fwd_ids=[1])\n"
        "first = g[0]\nlast = g[1]"
    )
    addptr, = [call for call in _calls(func) if call.name == "ptr.addptr"]
    assert addptr.args[1].value == offset
    assert addptr.type.type.dtype == (ir.DataType.FP16 if depth == "2" else ir.DataType.UINT8)
    assert {ref.slot for refs in parser.parse_facts.buffer_refs.values() for ref in refs
            if ref.slot is not None} == {0, 1}


def _ub():
    return pl.make_tile_group(
        type=pl.TileType(shape=[32, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec),
        addrs=0, mutex_ids=[0, 1])


def _mat():
    return pl.make_tile_group(
        type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat),
        addrs=0, mutex_ids=[2, 3])


def _write(slot, tile):
    pl.store(slot, tile, [pl.get_subblock_idx() * 32, 0])


@pl.pipeline.stage
def produce(i, src, gm, ub):
    tile = ub.next()
    pl.load(tile, src, [i * 64 + pl.get_subblock_idx() * 32, 0])
    alias = gm
    _write(alias.next(), tile)


@pl.pipeline.stage
def consume(i, gm, mat):
    pl.load(mat.next(), gm.next(), [0, 0])


def _channel(ws):
    return pl.make_tensor_group([ws, ws + 8192], [64, 64], fwd_ids=(0, 15), bwd_ids=[2])


def _pair(ws):
    return _channel(ws), _channel(ws + 16384)


@pl.jit(arch="3510", auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=2))
def handover(src: pl.Tensor[[256, 64], pl.DT_FP16], ws: pl.Ptr[pl.DT_FP16]):
    shared = _channel(ws)
    _plain = pl.make_tensor_group(ws + 16384, [64, 64], depth=2)
    with pl.section_vector():
        ub = _ub()
    with pl.section_cube():
        mat = _mat()
    for i in pl.range(4):
        local = pl.make_tensor_group(ws + 24576, [64, 64], depth=1, fwd_ids=None, bwd_ids=None)
        _unused = local.next()
        with pl.section_vector():
            produce(i, src, shared, ub)
        with pl.section_cube():
            consume(i, shared, mat)


def test_only_marked_groups_are_tracked():
    result = transform(handover)
    assert list(result.facts.buffer_facts) == ["shared", "ub", "mat"]
    group = result.facts.buffer_facts["shared"]
    assert (group.memory, group.depth, group.fwd_ids, group.bwd_ids) == (ir.MemorySpace.DDR, 2, (0, 15), (2,))
    records = result.facts.op_accesses
    for target, op, expected in [
        (ir.SectionKind.Vector, "store", ("shared", "ub")),
        (ir.SectionKind.Cube, "load", ("mat", "shared")),
    ]:
        access, = [a for ops in records[target].values() for a in ops if a.op_name == op]
        assert access.operands == ((0, None, (expected[0],)), (1, None, (expected[1],)))


def test_factory_declarations_keep_their_call_sites():
    @pl.jit
    def kernel(ws: pl.Ptr[pl.DT_FP16]):
        pair = _pair(ws)
        first, second = pair
        _third = _channel(ws + 32768)

    facts = probe_kernel_facts(kernel)
    assert list(facts.buffer_facts) == ["first", "second", "_third"]
    assert not facts.unbound_decls and not facts.same_name_decls
    assert facts.buffer_facts["first"].site != facts.buffer_facts["_third"].site


# Stage shapes and diagnostics. Keep the call sites in the kernel so the parser
# reports the actual statement, including when a helper declared the buffer.
@pl.pipeline.stage
def read_vec(gm, ub):
    pl.load(ub.next(), gm.next(), [0, 0])


@pl.pipeline.stage
def write_cube(gm, acc):
    pl.store(gm.next(), acc.current(), [0, 0])


@pl.pipeline.stage
def read_slot(slot, ub):
    pl.load(ub.next(), slot, [0, 0])


@pl.pipeline.stage
def local_copy(src, scratch):
    pl.load(scratch.next(), src, [0, 0])


@pl.pipeline.stage
def local_copy_again(src, scratch):
    pl.load(scratch.next(), src, [0, 0])


@pl.pipeline.stage
def declare_inside(ws, ub):
    group = pl.make_tensor_group(ws, [64, 64], depth=2, fwd_ids=[0])
    read_vec_slot(group, ub)


def read_vec_slot(gm, ub):
    pl.load(ub.next(), gm.next(), [0, 0])


@pl.pipeline.stage
def helper_inside(ws, ub):
    read_vec_slot(_channel(ws), ub)


def _pick(gm):
    return gm.next()


@pl.vector_function
def _vf_read(slot):
    _reg = vf.load(slot)


@pl.pipeline.stage
def derive_pointer(gm):
    _ptr = pl.make_ptr(gm.next())


@pl.pipeline.stage
def derive_view(gm):
    _sub = pl.tensor_view(gm.next(), [0, 0], [32, 64])


@pl.pipeline.stage
def read_in_vf(gm):
    _vf_read(gm.next())


def _load_module(path, source):
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Short, independent DSL fragments keep the failing inputs out of legal kernels.
_WRITE = "with pl.section_vector(): produce(i, src, shared, ub)"
_READ = "with pl.section_cube(): consume(i, shared, mat)"
_READ_VEC = "with pl.section_vector(): read_vec(shared, ub)"
_WRITE_CUBE = "with pl.section_cube(): write_cube(shared, acc)"
_LOCAL_CUBE = "with pl.section_cube(): local_copy(src, mat)"
_LOCAL_VEC = "with pl.section_vector(): local_copy_again(src, ub)"
_DECL = "shared = pl.make_tensor_group(ws, [64, 64], depth=2, fwd_ids=[0, 1], bwd_ids=[2, 3])"


def _shape_kernel(tmp_path, body, declaration=_DECL):
    loop_body = "\n".join(body)
    source = f"""
import pypto_pro.language as pl
from test_gm_buffer import (
    _channel, _ub, _mat, _pick, produce, consume, read_vec, write_cube, read_slot,
    local_copy, local_copy_again, declare_inside, helper_inside, derive_pointer, derive_view, read_in_vf,
)

@pl.jit(arch="3510", pipeline=pl.pipeline.PipelineConfig(preload=1))
def kernel(src: pl.Tensor[[256, 64], pl.DT_FP16], ws: pl.Ptr[pl.DT_FP16], n: pl.DT_INT64):
    with pl.section_cube():
        mat = _mat()
        acc = pl.make_tile_group(
            type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
            addrs=0, mutex_ids=[4])
    with pl.section_vector():
        ub = _ub()
{textwrap.indent(declaration, "    ")}
    for i in pl.range(4):
{textwrap.indent(loop_body, "        ")}
"""
    return _load_module(tmp_path / "shape.py", source).kernel


def _check_diagnostic(kernel, error, reason, where):
    with pytest.raises(error, match=reason) as caught:
        transform(kernel)
    assert f"ErrCode: {int(error.error_code):06X}!" in str(caught.value)
    span = caught.value.span
    assert where in linecache.getline(span["filename"], span.get("line") or span["begin_line"])


@pytest.mark.parametrize("declaration,body,reason,where", [
    (_DECL, [_LOCAL_VEC, _LOCAL_CUBE], "no stage", _DECL),
    (_DECL, [_WRITE, _LOCAL_CUBE], "only one stage", _DECL),
    (_DECL, [_WRITE, _LOCAL_CUBE, _READ_VEC], "used only by", _DECL),
    (_DECL, [_WRITE, _LOCAL_CUBE, _LOCAL_VEC, _READ], "2 stage.*in between", _DECL),
    (_DECL, [_WRITE, _READ, _READ_VEC], "3 stages", _DECL),
    (_DECL, [_READ_VEC, _READ], "read_vec.*must write.*consume.*must read", "read_vec("),
    (_DECL, [_WRITE, _WRITE_CUBE], "produce.*must write.*write_cube.*must read", "write_cube("),
    (_DECL, [_READ_VEC, _WRITE_CUBE], "read_vec.*must write.*write_cube.*must read", "read_vec("),
    ("", [_DECL, _WRITE, _READ], "declared inside a loop", _DECL),
    (_DECL, ["with pl.section_vector(): declare_inside(ws, ub)", _READ], "not bound", "declare_inside("),
    (_DECL, ["with pl.section_vector(): helper_inside(ws, ub)", _READ], "not bound", "helper_inside("),
    (_DECL + "\nspare = _channel(ws + 16384).next()", [_WRITE, _READ], "not bound", "spare ="),
    (_DECL + "\nshared = _channel(ws + 16384)", [_WRITE, _READ], "second buffer", "ws + 16384"),
    ("with pl.section_cube(): shared = _channel(ws)\nwith pl.section_vector(): shared = _ub()",
     [_LOCAL_VEC, _READ], "second buffer", "shared = _ub()"),
    ("", [_DECL, "for j in pl.range(2):\n    " + _WRITE + "\n    " + _READ],
     "declared inside a loop", _DECL),
    (_DECL, [_WRITE_CUBE, "with pl.section_vector(): read_slot(shared.next(), ub)"],
     "outside any stage", "read_slot("),
    (_DECL, ["spare = shared.next()", _WRITE, _READ], "takes a slot from tensor group", "spare ="),
    (_DECL, ["spare = _pick(shared)", _WRITE, _READ], "takes a slot from tensor group", "_pick("),
    (_DECL, [_WRITE, _READ, "with pl.section_vector(): pl.load(ub.next(), shared[0], [0, 0])"],
     "outside any stage", "shared[0]"),
    (_DECL + "\nslot = shared.current()", [_WRITE, _READ, "with pl.section_vector(): pl.load(ub.next(), slot, [0, 0])"],
     "not inside a stage", "pl.load("),
])
def test_invalid_handover(tmp_path, declaration, body, reason, where):
    _check_diagnostic(_shape_kernel(tmp_path, body, declaration), InvalidOperation, reason, where)


@pytest.mark.parametrize("stage,operation", [
    ("derive_pointer", "pl.make_ptr"), ("derive_view", "pl.tensor_view"), ("read_in_vf", "vf.load"),
])
def test_untraceable_gm_access(tmp_path, stage, operation):
    kernel = _shape_kernel(tmp_path, [_WRITE_CUBE, f"with pl.section_vector(): {stage}(shared)"])
    _check_diagnostic(kernel, NotSupported, operation + ".*cross-core GM", operation)


@pytest.mark.parametrize("flag", [True, False])
@pytest.mark.parametrize("writer,reader,third", [
    (_WRITE, _READ, _READ_VEC), (_WRITE_CUBE, _READ_VEC, _READ),
])
def test_static_condition_discards_third_user(tmp_path, flag, writer, reader, third):
    live = writer + "\n    " + reader
    dead = live + "\n    " + third
    yes, no = (live, dead) if flag else (dead, live)
    branch = f"if {flag}:\n    {yes}\nelse:\n    {no}"
    result = transform(_shape_kernel(tmp_path, [branch]))
    stage_names = {"produce", "consume", "read_vec", "write_cube"}
    calls = [n.func.id for n in ast.walk(result.tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in stage_names]
    # The producer runs only in the main loop, the consumer also appears in the drain.
    expected = {"produce": 1, "consume": 2} if writer == _WRITE else {"write_cube": 1, "read_vec": 2}
    assert Counter(calls) == expected


@pytest.mark.parametrize("body,reason,where", [
    (["if i < n:\n    " + _WRITE, _READ], "not a compile-time constant", "if i < n"),
    ([_WRITE, _READ, "if i == n:\n    return"], "return.*pipeline loop", "return"),
    (["for j in pl.range(2):\n    " + _WRITE + "\n    " + _READ, "if i == n:\n    return"],
     "return.*outermost loop", "return"),
])
def test_invalid_control_flow(tmp_path, body, reason, where):
    _check_diagnostic(_shape_kernel(tmp_path, body), NotSupported, reason, where)


@pytest.mark.parametrize("direction", ["fwd_ids", "bwd_ids"])
@pytest.mark.parametrize("value", [-1, 16])
def test_event_id_range(tmp_path, direction, value):
    declaration = f"shared = pl.make_tensor_group(ws, [64, 64], depth=2, {direction}=[{value}])"
    _check_diagnostic(_shape_kernel(tmp_path, [_WRITE, _READ], declaration), OutOfRange,
                      f"shared.*{direction}.*{value}.*0..15", declaration)


@pytest.mark.parametrize("direction", ["fwd_ids", "bwd_ids"])
@pytest.mark.parametrize("count", [2, 4])
@pytest.mark.parametrize("base", ["ws, [64, 64], depth=3", "[ws, ws+4096, ws+8192], [64, 64]"])
def test_event_id_count(tmp_path, direction, count, base):
    other = "bwd_ids" if direction == "fwd_ids" else "fwd_ids"
    declaration = f"shared = pl.make_tensor_group({base}, {other}=[15], {direction}={list(range(count))})"
    _check_diagnostic(_shape_kernel(tmp_path, [_WRITE, _READ], declaration), InvalidArgument,
                      f"shared.*{count} {direction}.*3 slots", declaration)


def _first_channel(ws, rows, pitch, forward, backward):
    return pl.make_tensor_group(
        [ws, ws + 16384], [rows, 64], [pitch, 1], pl.DT_FP16, fwd_ids=forward, bwd_ids=backward)


# A three-stage loop exercises both directions. The middle stage is deliberately
# passed i as well, so every delayed call's actual task can be observed.
def _chain(preload, da=2, db=2, *, cube_first=False, tiled=False, indexed=False,
           shared=False, direction="both", explicit=False):
    def ids(start, depth, side):
        if direction not in ("both", side):
            return None
        count = 1 if shared is True or shared == side else depth
        return list(range(start, start + count))

    fa, ba = ids(0, da, "fwd"), ids(4, da, "bwd")
    fb, bb = ids(8, db, "fwd"), ids(12, db, "bwd")

    def advance(group, i, depth):
        return group.next()

    def by_index(group, i, depth):
        return group[(i + 1) % depth]

    pick = by_index if indexed else advance

    def read(tile, slot, row):
        if tiled:
            pl.load_tile(tile, slot, [row, 0])
        else:
            pl.load(tile, slot, [row * 32, 0])

    def write(slot, tile, row):
        if tiled:
            pl.store_tile(slot, tile, [row, 0])
        else:
            pl.store(slot, tile, [row * 32, 0])

    @pl.pipeline.stage
    def start_vec(i, src, a, ub):
        t = ub.next()
        sub = pl.get_subblock_idx()
        pl.load(t, src, [i * 64 + sub * 32, 0])
        write(pick(a, i, da), t, sub)

    def square(tile, acc, left, right):
        lhs = left.current()
        rhs = right.current()
        pl.move(lhs, tile)
        pl.move(rhs, tile)
        pl.matmul(acc, lhs, rhs)

    @pl.pipeline.stage
    def start_cube(i, src, a, mat, acc, left, right):
        t = mat.next()
        pl.load(t, src, [i * 64, 0])
        c = acc.current()
        square(t, c, left, right)
        write(pick(a, i, da), c, 0)

    @pl.pipeline.stage
    def middle_vec(i, a, b, ub):
        t = ub.next()
        sub = pl.get_subblock_idx()
        read(t, pick(a, i, da), sub)
        write(pick(b, i, db), t, sub)

    @pl.pipeline.stage
    def middle_cube(i, a, b, mat, acc, left, right):
        t = mat.next()
        read(t, pick(a, i, da), 0)
        c = acc.current()
        square(t, c, left, right)
        write(pick(b, i, db), c, 0)

    @pl.pipeline.stage
    def end(i, b, local):
        t = local.next()
        if cube_first:
            read(t, pick(b, i, db), 0)
        else:
            read(t, pick(b, i, db), pl.get_subblock_idx())

    start = start_cube if cube_first else start_vec
    middle = middle_vec if cube_first else middle_cube

    @pl.jit(arch="3510", auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=preload))
    def chain(src: pl.Tensor[[512, 64], pl.DT_FP16], ws: pl.Ptr[pl.DT_UINT8],
              rows: pl.DT_INT64, pitch: pl.DT_INT64, n: pl.DT_INT64):
        if explicit:
            a = _first_channel(ws, rows, pitch, fa, ba)
        else:
            a = pl.make_tensor_group(ws, [rows, 64], [pitch, 1], pl.DT_FP16, depth=da, fwd_ids=fa, bwd_ids=ba)
        b = pl.make_tensor_group(ws + 65536, [64, 64], dtype=pl.DT_FP16, depth=db, fwd_ids=fb, bwd_ids=bb)
        with pl.section_vector():
            ub = _ub()
        with pl.section_cube():
            mat = _mat()
            acc = pl.make_tile_group(
                type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
                addrs=0, mutex_ids=[4])
            left = pl.make_tile_group(
                type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left),
                addrs=0, mutex_ids=[5])
            right = pl.make_tile_group(
                type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
                addrs=0, mutex_ids=[6])
        for i in pl.range(0, n):
            if cube_first:
                with pl.section_cube():
                    start(i, src, a, mat, acc, left, right)
                with pl.section_vector():
                    middle(i, a, b, ub)
                with pl.section_cube():
                    end(i, b, mat)
            else:
                with pl.section_vector():
                    start(i, src, a, ub)
                with pl.section_cube():
                    middle(i, a, b, mat, acc, left, right)
                with pl.section_vector():
                    end(i, b, ub)

    return chain


def _graph(kernel):
    source_info = extract_func_source_info(kernel._func)
    facts = probe_kernel_facts(kernel, source_info)
    _prune_const_branches(source_info._func_def, kernel._closure_vars, facts.if_const_map)
    info, = analyze_pipeline(source_info._func_def, kernel._closure_vars, kernel._pipeline, facts)
    if kernel._pipeline.preload:
        _compute_delays(info, kernel._pipeline.preload)
    schedule = [stage.delay for stage in info.stages]
    return schedule, build_graph(info, schedule), info


@pytest.mark.parametrize("cube_first", [False, True])
@pytest.mark.parametrize("preload,depths", [(0, (1, 1)), (1, (2, 1)), (2, (2, 2)), (3, (2, 3))])
@pytest.mark.parametrize("extra,shared", [(0, True), (1, False)])
def test_gm_slot_lifetime(cube_first, preload, depths, extra, shared):
    da, db = (d + extra for d in depths)
    kernel = _chain(preload, da, db, cube_first=cube_first, shared=shared, explicit=da == 2)
    delays, graph, info = _graph(kernel)
    assert delays == [0, int(preload > 0), preload]
    assert graph.regions["a"] != graph.regions["b"]
    assert set(info.sync.addr_ranges).isdisjoint({"a", "b"})
    assert not {"a", "b"}.intersection(info.ctx_fields)
    assert [(name, graph.slots[graph.regions[name]]) for name in ("a", "b")] == [("a", da), ("b", db)]
    assert {(e.kind, e.src.stage, e.dst.stage, e.task_off, e.dist) for e in graph.edges} == {
        ("RAW", "start", "middle", 0, delays[1]),
        ("WAR", "middle", "start", da, da - delays[1]),
        ("RAW", "middle", "end", 0, preload - delays[1]),
        ("WAR", "end", "middle", db, db - preload + delays[1]),
    }
    plan = plan_sync(graph, info)
    assert len(plan.prefire) == len(plan.drain) == da + db
    assert len(plan.sites) == 8
    assert not plan.reuse_ids
    arrays = [node for node in ast.walk(transform(kernel).tree)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "struct_array"]
    assert [ast.literal_eval(node.args[0]) for node in arrays] == ([preload + 1] if preload else [])


@pytest.mark.parametrize("preload,da,db,group,required", [
    (1, 1, 1, "a", 2), (2, 1, 2, "a", 2), (3, 1, 3, "a", 2),
    (2, 2, 1, "b", 2), (3, 2, 2, "b", 3),
])
def test_one_slot_short(preload, da, db, group, required):
    producer, consumer = ("start", "middle") if group == "a" else ("middle", "end")
    reason = f"'{group}'.*{producer}.*{consumer}.*{required} slots are live"
    with pytest.raises(InvalidArgument, match=reason) as caught:
        transform(_chain(preload, da, db, shared=True))
    message = str(caught.value).splitlines()[0]
    assert "depth" in message and "address sequence" in message
    assert "mutex_ids" not in message
    assert caught.value.span["filename"] == __file__


@pytest.mark.parametrize("cube_first", [True, False])
@pytest.mark.parametrize("tiled", [True, False])
@pytest.mark.parametrize("direction", ["fwd", "bwd", "both"])
@pytest.mark.parametrize("preload", [0, 2])
def test_handover_pipes(cube_first, tiled, direction, preload):
    _, graph, info = _graph(_chain(preload, cube_first=cube_first, tiled=tiled, direction=direction))
    first, second = ("FIX", "MTE3") if cube_first else ("MTE3", "FIX")
    assert [(a.stage, a.buffer, a.role, a.pipe) for a in graph.accesses] == [
        ("start", "a", "W", first), ("middle", "a", "R", "MTE2"),
        ("middle", "b", "W", second), ("end", "b", "R", "MTE2"),
    ]
    plan = plan_sync(graph, info)
    expected = set()
    for name, writer, reader, pipe in (("a", "start", "middle", first), ("b", "middle", "end", second)):
        if direction != "bwd":
            expected.add((writer, "set_cross_core", pipe, f"_pl_fwd_ids_{name}"))
            expected.add((reader, "wait_cross_core", "MTE2", f"_pl_fwd_ids_{name}"))
        if direction != "fwd":
            expected.add((writer, "wait_cross_core", pipe, f"_pl_bwd_ids_{name}"))
            expected.add((reader, "set_cross_core", "MTE2", f"_pl_bwd_ids_{name}"))
    assert len(plan.sites) == len(expected)
    assert {(s.stage, s.op, s.pipe, s.ids_node.id) for s in plan.sites} == expected
    assert len(plan.prefire) == len(plan.drain) == (0 if direction == "fwd" else 4)


def test_gm_codegen(assert_ir_and_cce):
    result = transform(_chain(2, explicit=True))
    assert_targets_match_dumps(result, __file__, "vcv")
    programs, (cube, vector) = capture_codegen(result.kernel, NpuArch.DAV_3510, "", source_info=result.source_info)
    assert_ir_and_cce([programs[ir.SectionKind.Cube]], cube.content, case="test_gm_codegen-cube")
    assert_ir_and_cce([programs[ir.SectionKind.Vector]], vector.content, case="test_gm_codegen-vector")


def test_generated_module_reparses_without_a_second_transform(tmp_path):
    result = transform(_chain(2, explicit=True))
    source_info = result.source_info
    source, _ = build_generated_file_source(
        result.tree, source_info._source_file, source_info._line_offset, source_info._col_offset,
        source_info._source_lines_raw,
    )
    generated = _load_module(tmp_path / "pipeline_generated.py", source)
    standalone = generated._chain(2, explicit=True)
    assert standalone._pipeline is None
    for target in (ir.SectionKind.Cube, ir.SectionKind.Vector):
        program = parse_target_program(standalone, target).program
        assert_ir_matches_dump(program, target_dump_path(__file__, "vcv", target))


def _trace(result, count, monkeypatch):
    """Run only the generated control flow on the host. Each core has its own GM cursor."""
    trace = []
    tile = SimpleNamespace(next=lambda: None, current=lambda: None)
    active = None

    class Group:
        def __init__(self, base, *args, depth, **kwargs):
            self.name = "a" if base == 0 else "b"
            self.depth = depth
            self.cursors = Counter()

        def __getitem__(self, index):
            trace.append((self.name, index))

        def next(self):
            index = self.cursors[active] % self.depth
            self.cursors[active] += 1
            return self[index]

    def section(core):
        nonlocal active
        active = core
        return nullcontext()

    def beats(start, stop):
        for i in range(start, stop):
            trace.append("beat")
            yield i

    def stage(name):
        function = result.kernel._closure_vars[name]

        def call(i, *args):
            trace.append((name, i))
            function(i, *args)

        return call

    def noop(*args):
        pass

    system = SimpleNamespace(
        set_cross_core=lambda pipe, event_id: trace.append(("set", pipe.name, event_id)),
        wait_cross_core=lambda pipe, event_id: trace.append(("wait", pipe.name, event_id)),
    )
    host = SimpleNamespace(
        make_tensor_group=Group, range=beats, system=system, PipeType=pl.PipeType,
        section_cube=lambda: section("cube"), section_vector=lambda: section("vector"),
        struct_array=lambda depth, name, **fields: [SimpleNamespace(**fields) for _ in range(depth)],
        get_subblock_idx=lambda: 0, make_tile_group=lambda **kwargs: tile, TileType=lambda **kwargs: None,
        MemorySpace=pl.MemorySpace, DT_FP16=pl.DT_FP16, DT_FP32=pl.DT_FP32, ZN=pl.ZN,
        load=noop, store=noop, move=noop, matmul=noop,
    )
    env = dict(result.kernel._closure_vars, pl=host, src=None, ws=0, n=count, rows=64, pitch=128)
    env.update({name: stage(name) for name in ("start", "middle", "end")})
    # The DSL stage functions and their helpers resolve pl in this test module.
    monkeypatch.setitem(globals(), "pl", host)
    # Execute only the local test kernel body, with all DSL operations bound above.
    body = ast.Module(body=ast.parse(result.source).body[0].body, type_ignores=[])
    exec(compile(body, __file__, "exec"), env)
    return trace


def _expected_vcv(count, shared, indexed):
    # A has 2 slots, B has 3. IDs use task number even if physical slots start at 1.
    def event(base, task, depth):
        return base if shared is True or (shared == "bwd" and base in (4, 12)) else base + task % depth

    expected = []
    for base, depth in ((4, 2), (12, 3)):
        expected.extend(("set", "MTE2", event(base, t, depth)) for t in range(depth))
    for beat in range(count + 3):
        expected.append("beat")
        if beat < count:
            expected.extend([
                ("wait", "MTE3", event(4, beat, 2)), ("start", beat), ("a", (beat + indexed) % 2),
                ("set", "MTE3", event(0, beat, 2)),
            ])
        t = beat - 1
        if 0 <= t < count:
            expected.extend([
                ("wait", "MTE2", event(0, t, 2)), ("wait", "FIX", event(12, t, 3)),
                ("middle", t), ("a", (t + indexed) % 2), ("b", (t + indexed) % 3),
                ("set", "MTE2", event(4, t, 2)), ("set", "FIX", event(8, t, 3)),
            ])
        t = beat - 3
        if 0 <= t < count:
            expected.extend([
                ("wait", "MTE2", event(8, t, 3)), ("end", t), ("b", (t + indexed) % 3),
                ("set", "MTE2", event(12, t, 3)),
            ])
    for base, depth, pipe in ((4, 2, "MTE3"), (12, 3, "FIX")):
        expected.extend(("wait", pipe, event(base, t, depth)) for t in range(depth))
    return expected


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("shared", [False, True, "bwd"])
def test_fill_and_drain_events(monkeypatch, shared, indexed):
    result = transform(_chain(3, db=3, indexed=indexed, shared=shared))
    for count in (0, 1, 2, 7):
        with monkeypatch.context() as context:
            assert _trace(result, count, context) == _expected_vcv(count, shared, indexed)


def _two_loops(preloads, separate, split=False):
    @pl.jit(arch="3510", pipeline=pl.pipeline.PipelineConfig(preload=preloads))
    def kernel(src: pl.Tensor[[448, 64], pl.DT_FP16], ws: pl.Ptr[pl.DT_FP16]):
        first = _channel(ws)
        if separate:
            second = pl.make_tensor_group(ws + 16384, [64, 64], depth=2, fwd_ids=[4, 5], bwd_ids=[6, 7])
        else:
            second = first
        with pl.section_vector():
            ub = _ub()
        with pl.section_cube():
            mat = _mat()
        for i in pl.range(0, 3):
            with pl.section_vector():
                produce(i, src, first, ub)
            with pl.section_cube():
                if split:
                    local_copy(src, mat)
                else:
                    consume(i, first, mat)
        for j in pl.range(3, 7):
            with pl.section_vector():
                if split:
                    local_copy_again(src, ub)
                else:
                    produce(j, src, second, ub)
            with pl.section_cube():
                consume(j, second, mat)

    return kernel


@pytest.mark.parametrize("preloads", [[0, 2], [2, 0]])
@pytest.mark.parametrize("separate", [True, False])
def test_pipeline_boundary(preloads, separate):
    result = transform(_two_loops(preloads, separate))
    body = result.tree.body
    barrier, = [i for i, stmt in enumerate(body) if isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call) and stmt.value.func.attr == "sync_all"]
    assert body[barrier].value.keywords[0].value.attr == "MIX"
    for index, part in enumerate((body[:barrier], body[barrier + 1:])):
        loops = [stmt for stmt in part if isinstance(stmt, ast.For)]
        assert len(loops) == (2 if preloads[index] else 1)
        assert loops[0].target.id == ("i", "j")[index]
        group = "second" if separate and index else "first"
        ids = {node.id for stmt in part for node in ast.walk(stmt)
               if isinstance(node, ast.Name) and node.id.startswith(("_pl_fwd_ids_", "_pl_bwd_ids_"))}
        assert ids == {f"_pl_fwd_ids_{group}", f"_pl_bwd_ids_{group}"}
        assert isinstance(part[-1], ast.With)
        assert len(part[-1].body) == 2
        assert all(stmt.value.func.attr == "wait_cross_core" for stmt in part[-1].body)
    for target in (ir.SectionKind.Cube, ir.SectionKind.Vector):
        result.parse_target(target)


def test_handover_cannot_span_two_loops():
    _check_diagnostic(_two_loops([0, 2], False, split=True), InvalidOperation, "only one stage", "make_tensor_group")


@pytest.mark.parametrize("fwd,bwd", [
    ([0], (15,)), ((15, 7, 0), [4]), ([1], (0, 7, 15)), ((0, 1, 2), [3, 4, 15]),
])
def test_independent_event_periods(fwd, bwd):
    @pl.jit(arch="3510", pipeline=pl.pipeline.PipelineConfig(preload=1))
    def kernel(src: pl.Tensor[[256, 64], pl.DT_FP16], ws: pl.Ptr[pl.DT_FP16]):
        shared = pl.make_tensor_group([ws, ws + 4096, ws + 8192], [64, 64], fwd_ids=fwd, bwd_ids=bwd)
        with pl.section_cube():
            mat = _mat()
        with pl.section_vector():
            ub = _ub()
        for i in pl.range(4):
            with pl.section_vector():
                produce(i, src, shared, ub)
            with pl.section_cube():
                consume(i, shared, mat)

    _, graph, info = _graph(kernel)
    buf = info.sync.buffers["shared"]
    assert (buf.facts.depth, buf.fwd_ids, buf.bwd_ids) == (3, tuple(fwd), tuple(bwd))
    plan = plan_sync(graph, info)
    assert Counter((s.ids_node.id, s.slot_count) for s in plan.sites) == {
        ("_pl_fwd_ids_shared", len(fwd)): 2, ("_pl_bwd_ids_shared", len(bwd)): 2,
    }
    for sites in (plan.prefire, plan.drain):
        assert [(s.ids_node.id, s.id_index) for s in sites] == [
            ("_pl_bwd_ids_shared", i % len(bwd)) for i in range(3)
        ]


# The two UB handovers share an address as in FA. GM channels use disjoint
# storage and still reserve their own event IDs before reuse IDs are assigned.
def _mixed_channels(extra_ids):
    forward = [13, 14] if extra_ids == 3 else [13]
    backward = [15] if extra_ids == 3 else [14]

    @pl.pipeline.stage
    def qk(acc, scores, first, extra):
        c = acc.current()
        pl.move(scores.next(), c, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
        pl.store(first.next(), c, [0, 0])
        if extra_ids:
            pl.store(extra.next(), c, [0, 0])

    @pl.pipeline.stage
    def pack(scores, packed, first, extra, scratch):
        pl.move(packed.next(), scores.next())
        pl.load(scratch.current(), first.next(), [0, 0])
        if extra_ids:
            pl.load(scratch.current(), extra.next(), [0, 0])

    @pl.pipeline.stage
    def pv(packed, left, acc, values):
        pl.move(left.current(), packed.next())
        pl.move(values.next(), acc.current(), acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)

    @pl.pipeline.stage
    def finish(values, scratch):
        pl.relu(scratch.current(), values.next())

    @pl.jit(arch="3510", pipeline=pl.pipeline.PipelineConfig(preload=1))
    def kernel(ws: pl.Ptr[pl.DT_FP32]):
        vec = pl.TileType(shape=[32, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        scores = pl.make_tile_group(type=vec, addrs=0, mutex_ids=[0, 1], fwd_ids=[0, 1], bwd_ids=[2, 3])
        packed = pl.make_tile_group(
            type=pl.TileType(shape=[32, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat),
            addrs=0, mutex_ids=[2, 3, 4], fwd_ids=[4, 5, 6])
        values = pl.make_tile_group(type=vec, addrs=0, mutex_ids=[0, 1], fwd_ids=[7, 8], bwd_ids=[9, 10])
        first = pl.make_tensor_group(ws, [64, 64], depth=2, fwd_ids=[11], bwd_ids=[12])
        if extra_ids:
            extra = pl.make_tensor_group(ws + 8192, [64, 64], depth=2, fwd_ids=forward, bwd_ids=backward)
        else:
            extra = first
        with pl.section_cube():
            acc = pl.make_tile_group(
                type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
                addrs=0, mutex_ids=[5])
            left = pl.make_tile_group(
                type=pl.TileType(shape=[32, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Left),
                addrs=0, mutex_ids=[6])
        with pl.section_vector():
            scratch = pl.make_tile_group(type=vec, addrs=32768, mutex_ids=[7])
        for i in pl.range(4):
            with pl.section_cube():
                qk(acc, scores, first, extra)
            with pl.section_vector():
                pack(scores, packed, first, extra, scratch)
            with pl.section_cube():
                pv(packed, left, acc, values)
            with pl.section_vector():
                finish(values, scratch)

    return kernel


@pytest.mark.parametrize("extra_ids,expected", [(0, [13, 14]), (2, [15]), (3, [])])
def test_on_chip_address_reuse_respects_gm_event_ids(extra_ids, expected):
    _, graph, info = _graph(_mixed_channels(extra_ids))
    assert info.sync.addr_overlaps == [("scores", "values")]
    assert set(info.sync.addr_ranges).isdisjoint({"first", "extra"})
    assert {a.buffer for a in graph.accesses if a.buffer in ("first", "extra")} == (
        {"first", "extra"} if extra_ids else {"first"}
    )
    if not expected:
        with pytest.raises(OutOfRange, match="not enough free event ids"):
            plan_sync(graph, info)
    else:
        plan = plan_sync(graph, info)
        assert [ast.literal_eval(ids) for _, ids in plan.reuse_ids] == [expected]
