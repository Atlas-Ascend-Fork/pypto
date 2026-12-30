# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
"""Target candidates and explicit-section validation, built from supported DSL."""

from dataclasses import replace
import importlib
import linecache
from pathlib import Path
import re
from unittest.mock import patch

from pypto_pro._errors import InvalidArgument, InvalidOperation, InvalidVal, NameNotFound, NotSupported
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
import pypto_pro.language.distribute as pld
from pypto_pro.runtime.platform import NpuArch
import pytest

from pypto.pypto_impl import ir

jit = importlib.import_module("pypto_pro.runtime.jit")
CORES = (ir.SectionKind.Cube, ir.SectionKind.Vector)


def _parse_programs(kernel, **kwargs):
    return jit._parse_target_programs(kernel, jit.extract_func_source_info(kernel._func), **kwargs)


def _assert_ir(program, name):
    """Compare the entire candidate; normalize only process-local memref identities."""
    actual = re.sub(r"memref_id=\d+", "memref_id=<id>", str(program))
    expected = Path(__file__).with_name(f"{name}.pypto").read_text(encoding="utf-8")
    assert actual.rstrip("\n") == expected.rstrip("\n")


def _observe_candidate(kernel, core):
    """Inspect the parser's IR even when projection drops the entire target."""
    seen = []
    with patch.object(ir, "project_auto_cv_program", wraps=ir.project_auto_cv_program) as project:
        parsed = jit.parse_target_program(
            kernel, core, observer=lambda _, parser: seen.append(parser.matched_target)
        )
    (matched,) = seen
    program = parsed.program
    if kernel._auto_cv:
        project.assert_called_once()
        program = project.call_args.args[0]
    return program, matched, parsed


def _parse(kernel, core):
    return _observe_candidate(kernel, core)[0]


def _without_sections(dump):
    """Compare complete dumps against legacy parsing, ignoring only CV wrappers."""
    result = []
    depth = 0
    sections = []
    for line in dump.splitlines():
        if re.fullmatch(r"\s*section (Cube|Vector) \{\}", line):
            continue
        if re.fullmatch(r"\s*section (Cube|Vector) \{", line):
            sections.append(depth)
            depth += 1
            continue
        if sections and line.strip() == "}" and depth == sections[-1] + 1:
            depth -= 1
            sections.pop()
            continue
        result.append(line[4 * len(sections):])
        depth += line.count("{") - line.count("}")
    assert not sections
    return "\n".join(result).strip()


def _assert_legacy_equivalent(kernel, core, golden=None):
    candidate, _, _ = _observe_candidate(kernel, core)
    with patch.object(kernel, "_auto_cv", False):
        legacy = jit.parse_target_program(kernel, core).program
    assert _without_sections(str(candidate)) == str(legacy).strip()
    if golden is not None:
        _assert_ir(candidate, golden)
    return candidate


def _walk(stmt):
    yield stmt
    if isinstance(stmt, ir.SeqStmts):
        for child in stmt.stmts:
            yield from _walk(child)
    elif isinstance(stmt, ir.IfStmt):
        yield from _walk(stmt.then_body)
        if stmt.else_body is not None:
            yield from _walk(stmt.else_body)
    elif isinstance(stmt, (ir.ForStmt, ir.WhileStmt, ir.SectionStmt)):
        yield from _walk(stmt.body)


@pytest.mark.parametrize("core", CORES)
def test_section_dump_and_source_span(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def section_case():
        pl.system.bar_m()
        with pl.section_cube():
            pl.system.bar_fix()
        with pl.section_vector():
            pl.system.nop(1)
        pl.system.nop(0)

    program = _parse(section_case, core)
    _assert_ir(program, f"section_{core.name.lower()}")
    body = program.get_function("section_case").body
    sections = [stmt for stmt in _walk(body) if isinstance(stmt, ir.SectionStmt)]
    assert len(sections) == 1
    section = sections[0]
    assert section.section_kind == core
    assert linecache.getline(__file__, section.span.begin_line).strip() == f"with pl.section_{core.name.lower()}():"
    assert section.span.end_line > section.span.begin_line
    # Section-only validation leaves the candidate unchanged, including shared bar_m on V.
    assert str(ir.Pass.validate_target_ops(core, explicit_sections_only=True)(program)) == str(program)


@pytest.mark.parametrize("core", CORES)
def test_sectionless_mixed_branches_remain_in_both_candidates(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(enabled: pl.DT_BOOL):
        if enabled:
            pl.system.bar_m()
        else:
            pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)

    program, matched, _ = _observe_candidate(kernel, core)
    assert not matched
    branch = next(node for node in _walk(program.get_function("kernel").body) if isinstance(node, ir.IfStmt))
    assert branch.then_body.stmts[0].value.name == "system.bar_m"
    assert branch.else_body.stmts[0].value.name == "system.sync_all"
    with pytest.raises(ValueError, match=f"cannot execute on {core.name}"):
        ir.Pass.validate_target_ops(core)(program)


def test_section_only_scope_is_restored_after_nested_sections():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        with pl.section_vector():
            with pl.section_vector():
                pl.system.nop(0)
            pl.system.nop(1)
        pl.system.bar_m()

    program = _parse(kernel, ir.SectionKind.Vector)
    assert str(ir.Pass.validate_target_ops(ir.SectionKind.Vector, explicit_sections_only=True)(program)) == str(program)
    with pytest.raises(ValueError, match="cannot execute on Vector"):
        ir.Pass.validate_target_ops(ir.SectionKind.Vector)(program)


@pytest.mark.parametrize("explicit_sections_only", [False, True])
def test_section_does_not_override_validation_target(explicit_sections_only):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        with pl.section_cube():
            pl.system.bar_m()

    program = _parse(kernel, ir.SectionKind.Cube)
    with pytest.raises(ValueError, match="cannot execute on Vector"):
        ir.Pass.validate_target_ops(ir.SectionKind.Vector, explicit_sections_only=explicit_sections_only)(program)


@pytest.mark.parametrize("core", CORES)
def test_assignments_escape_sections_in_the_same_target(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        value = 2
        with pl.section_cube():
            value = 4
        other = value + 1
        pl.system.icache_preload(other)

    _assert_legacy_equivalent(kernel, core, f"assignments_{core.name.lower()}")


@pytest.mark.parametrize("core", CORES)
def test_runtime_reassignment_preserves_the_prior_alias(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        offset = n % 4
        saved = offset
        with pl.section_cube():
            offset = offset + 1
        pl.system.icache_preload(saved)
        pl.system.icache_preload(offset)

    _assert_legacy_equivalent(kernel, core, f"runtime_reassign_{core.name.lower()}")


@pytest.mark.parametrize("core", CORES)
def test_side_local_definition_and_nested_sections(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        with pl.section_cube():
            value = 4
            with pl.section_cube():
                pl.system.nop(0)
        with pl.section_cube():
            pl.system.icache_preload(value)
        with pl.section_vector():
            pass

    _assert_legacy_equivalent(kernel, core, f"side_local_{core.name.lower()}")


@pytest.mark.parametrize("auto_cv", [False, True])
@pytest.mark.parametrize("core", CORES)
def test_same_core_sections_share_bindings_and_one_wrapper(auto_cv, core):
    cube = core == ir.SectionKind.Cube

    @pl.jit(auto_cv=auto_cv, auto_mutex=False)
    def kernel():
        value = 2
        if cube:
            with pl.section_cube():
                with pl.section_cube():
                    value = 4
                    pl.system.nop(1)
                pl.system.nop(2)
        else:
            with pl.section_vector():
                with pl.section_vector():
                    value = 4
                    pl.system.nop(1)
                pl.system.nop(2)
        pl.system.icache_preload(value)

    mode = "enabled" if auto_cv else "disabled"
    program = _assert_legacy_equivalent(kernel, core, f"nested_{core.name.lower()}_{mode}")
    nodes = list(_walk(program.get_function("kernel").body))
    assert sum(isinstance(node, ir.SectionStmt) for node in nodes) == int(auto_cv)
    assert str(program).count("system.nop(") == 2
    assert "system.icache_preload(4)" in str(program)


@pytest.mark.parametrize("auto_cv", [False, True])
@pytest.mark.parametrize("core", CORES)
def test_opposite_nested_section_follows_auto_cv_mode(auto_cv, core):
    cube = core == ir.SectionKind.Cube

    @pl.jit(auto_cv=auto_cv, auto_mutex=False)
    def kernel():
        if cube:
            with pl.section_cube():
                with pl.section_vector():
                    pl.system.nop(0)
        else:
            with pl.section_vector():
                with pl.section_cube():
                    pl.system.nop(0)

    if not auto_cv:
        program = _parse(kernel, core)
        assert "system.nop(" not in str(program)
        return

    inner = "vector" if cube else "cube"
    outer = core.name.lower()
    message = f"Cannot nest pl.section_{inner}() inside pl.section_{outer}()"
    with pytest.raises(InvalidOperation, match=re.escape(message)) as caught:
        _parse(kernel, core)
    span = caught.value.span
    assert span["filename"] == __file__
    assert linecache.getline(__file__, span["line"]).strip() == f"with pl.section_{inner}():"


@pytest.mark.parametrize("auto_cv", [False, True])
@pytest.mark.parametrize("jump", ["break", "continue", "return"])
def test_same_core_nested_jump_is_emitted_once(auto_cv, jump):
    @pl.jit(auto_cv=auto_cv, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        for i in pl.range(0, n):
            with pl.section_cube():
                with pl.section_cube():
                    if jump == "break":
                        break
                    elif jump == "continue":
                        continue
                    else:
                        return
            pl.system.nop(9)
        pl.system.nop(3)

    mode = "enabled" if auto_cv else "disabled"
    program = _assert_legacy_equivalent(kernel, ir.SectionKind.Cube, f"nested_jump_{jump}_{mode}")
    loop = next(node for node in _walk(program.get_function("kernel").body) if isinstance(node, ir.ForStmt))
    nodes = list(_walk(loop.body))
    sections = [node for node in nodes if isinstance(node, ir.SectionStmt)]
    assert len(sections) == int(auto_cv)
    jump_type = {"break": ir.BreakStmt, "continue": ir.ContinueStmt, "return": ir.ReturnStmt}[jump]
    assert sum(isinstance(node, jump_type) for node in nodes) == 1
    if auto_cv:
        assert sum(isinstance(node, jump_type) for node in _walk(sections[0].body)) == 1
    assert "system.nop(9)" not in str(program)
    assert "system.nop(3)" in str(program)


@pytest.mark.parametrize("core", CORES)
def test_if_merge_and_section_in_each_branch(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(enabled: pl.DT_INT64):
        offset = 0
        if enabled:
            with pl.section_cube():
                offset = 4
            with pl.section_vector():
                offset = 2
        else:
            offset = 1
        pl.system.icache_preload(offset)

    _assert_legacy_equivalent(kernel, core, f"if_merge_{core.name.lower()}")


@pytest.mark.parametrize("core", CORES)
def test_if_only_merges_writes_on_the_current_target(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(enabled: pl.DT_BOOL):
        offset = 0
        if enabled:
            with pl.section_cube():
                offset = 4
        pl.system.icache_preload(offset)

    _assert_ir(_parse(kernel, core), f"if_single_writer_{core.name.lower()}")


@pytest.mark.parametrize("core", CORES)
def test_if_result_slots_follow_each_targets_writes(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(enabled: pl.DT_BOOL, n: pl.DT_INT64):
        common = n
        local = n
        if enabled:
            common = common + 1
            with pl.section_vector():
                local = local + 2
        pl.system.icache_preload(common)
        pl.system.icache_preload(local)

    program = _parse(kernel, core)
    branch = next(node for node in _walk(program.get_function("kernel").body) if isinstance(node, ir.IfStmt))
    expected = ["common_2"] if core == ir.SectionKind.Cube else ["common_2", "local_2"]
    assert [var.name for var in branch.return_vars] == expected
    for body in (branch.then_body, branch.else_body):
        assert isinstance(body.stmts[-1], ir.YieldStmt)
        assert len(body.stmts[-1].value) == len(expected)


@pytest.mark.parametrize("core", CORES)
def test_for_skipped_write_keeps_stamp_id_constant(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        stamp_id = 0
        for i in pl.range(0, n):
            with pl.section_cube():
                stamp_id = stamp_id + 1
        with pl.section_vector():
            pl.mark_stamp(pl.PipeType.V, stamp_id)
        with pl.section_cube():
            pl.system.icache_preload(stamp_id)

    _assert_ir(_parse(kernel, core), f"for_single_writer_{core.name.lower()}")


@pytest.mark.parametrize("core", CORES)
def test_while_keeps_common_and_target_specific_carries(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        i = 0
        stamp_id = 0
        while i < n:
            i = i + 1
            with pl.section_vector():
                stamp_id = stamp_id + 1
        with pl.section_cube():
            pl.mark_stamp(pl.PipeType.M, stamp_id)

    program = _parse(kernel, core)
    loop = next(node for node in _walk(program.get_function("kernel").body) if isinstance(node, ir.WhileStmt))
    expected = 1 if core == ir.SectionKind.Cube else 2
    assert len(loop.iter_args) == len(loop.return_vars) == expected
    for stmt in _walk(loop.body):
        if isinstance(stmt, (ir.BreakStmt, ir.ContinueStmt)):
            assert len(stmt.value) == expected


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("jump", ("break", "continue", "return"))
@pytest.mark.parametrize("loop", ("for", "while"))
def test_loop_jumps_are_inside_sections_and_emitted_once(core, jump, loop):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        offset = 0
        if loop == "for":
            for i in pl.range(0, n):
                offset = offset + 1
                with pl.section_cube():
                    if jump == "break":
                        break
                    elif jump == "continue":
                        continue
                    else:
                        return
                offset = offset + 2
        else:
            while offset < n:
                offset = offset + 1
                with pl.section_cube():
                    if jump == "break":
                        break
                    elif jump == "continue":
                        continue
                    else:
                        return
                offset = offset + 2
        pl.system.icache_preload(offset)

    program = _assert_legacy_equivalent(kernel, core, f"loop_{loop}_{jump}_{core.name.lower()}")
    if core == ir.SectionKind.Cube:
        sections = [node for node in _walk(program.get_function("kernel").body)
                    if isinstance(node, ir.SectionStmt)]
        assert len(sections) == 1
        jump_type = {"break": ir.BreakStmt, "continue": ir.ContinueStmt, "return": ir.ReturnStmt}[jump]
        assert sum(isinstance(node, jump_type) for node in _walk(sections[0].body)) == 1


@pytest.mark.parametrize("core", CORES)
def test_early_return_only_terminates_its_target(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        with pl.section_cube():
            return
        pl.system.nop(0)

    program = _assert_legacy_equivalent(kernel, core, f"early_return_{core.name.lower()}")
    assert ("system.nop" in str(program)) == (core == ir.SectionKind.Vector)


@pytest.mark.parametrize("core", CORES)
def test_conditional_return_keeps_the_other_path(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(stop: pl.DT_BOOL):
        if stop:
            with pl.section_cube():
                return
            with pl.section_vector():
                pl.system.nop(1)
        else:
            pl.system.nop(2)
        pl.system.nop(3)

    _assert_legacy_equivalent(kernel, core, f"conditional_return_{core.name.lower()}")


@pytest.mark.parametrize("core", CORES)
def test_empty_and_sibling_sections_preserve_order(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.nop(0)
        with pl.section_cube():
            pass
        with pl.section_vector():
            pass
        with pl.section_cube():
            pl.system.nop(1)
        pl.system.nop(2)
        with pl.section_vector():
            pl.system.nop(3)
        pl.system.nop(4)

    _assert_legacy_equivalent(kernel, core, f"empty_{core.name.lower()}")


@pytest.mark.parametrize("core", CORES)
def test_inline_helper_inherits_section_and_keeps_its_source(core):
    def helper():
        pl.system.nop(7)

    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        with pl.section_cube():
            helper()
        with pl.section_vector():
            helper()
        pl.system.nop(8)

    program = _assert_legacy_equivalent(kernel, core, f"inline_{core.name.lower()}")
    section = next(node for node in _walk(program.get_function("kernel").body) if isinstance(node, ir.SectionStmt))
    (call,) = (
        stmt.value
        for stmt in _walk(section.body)
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call) and stmt.value.name == "system.nop"
    )
    assert linecache.getline(__file__, call.span.begin_line).strip() == "pl.system.nop(7)"


@pytest.mark.parametrize("core", CORES)
def test_tile_alias_is_shared_but_vector_use_is_projected(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        tt = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        tile = pl.make_tile(tt, addr=4096)
        alias = tile
        with pl.section_vector():
            pl.neg(alias, tile)

    program, _, parsed = _observe_candidate(kernel, core)
    _assert_ir(program, f"tile_alias_{core.name.lower()}")
    assert parsed.max_vec_tile_end == 4096 + 256
    assert not parsed.requires_simt
    assert not parsed.has_tile_function


@pytest.mark.parametrize("core", CORES)
def test_dynamic_tuple_index_and_alias(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        values = (4, 6)
        idx = n % 2
        item = values[idx]
        alias = item
        with pl.section_cube():
            pl.system.icache_preload(alias)
        with pl.section_vector():
            pl.system.icache_preload(alias)

    _assert_legacy_equivalent(kernel, core, f"tuple_index_{core.name.lower()}")


def test_dynamic_tuple_index_keeps_the_same_backing_tuple_through_codegen(tmp_path):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        values = (4, 6)
        idx = n % 2
        item = values[idx]
        alias = item
        with pl.section_cube():
            pl.system.icache_preload(alias)

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    assert tuple(prepared.programs) == (ir.SectionKind.Cube,)
    body = prepared.programs[ir.SectionKind.Cube].get_function("kernel").body
    assignments = [stmt for stmt in body.stmts if isinstance(stmt, ir.AssignStmt)]
    (binding,) = (stmt for stmt in assignments if isinstance(stmt.value, ir.MakeTuple))
    (read,) = (stmt.value for stmt in assignments if isinstance(stmt.value, ir.GetItemExpr))
    assert read.value.same_as(binding.targets[0])
    generated = jit._codegen(prepared)
    assert generated.has_cube and not generated.has_vector


def test_anonymous_tuple_dynamic_index_survives_projection(tmp_path):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        item = (4, 6)[n % 2]
        with pl.section_vector():
            pl.system.icache_preload(item)

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    body = prepared.programs[ir.SectionKind.Vector].get_function("kernel").body
    assignments = [stmt for stmt in body.stmts if isinstance(stmt, ir.AssignStmt)]
    (binding,) = (stmt for stmt in assignments if isinstance(stmt.value, ir.MakeTuple))
    (read,) = (stmt.value for stmt in assignments if isinstance(stmt.value, ir.GetItemExpr))
    assert read.value.same_as(binding.targets[0])
    assert jit._codegen(prepared).has_vector


def test_nested_tuple_branches_keep_local_arrays_and_read_merged_value(tmp_path):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        if n > 0:
            pair = ((4, 6), n)
        else:
            pair = ((3, 5), n)
        item = pair[0][n % 2]
        with pl.section_cube():
            pl.system.icache_preload(item)

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    body = prepared.programs[ir.SectionKind.Cube].get_function("kernel").body
    (branch,) = (stmt for stmt in body.stmts if isinstance(stmt, ir.IfStmt))
    for arm in (branch.then_body, branch.else_body):
        inner, outer = (stmt for stmt in arm.stmts if isinstance(stmt, ir.AssignStmt))
        assert outer.value.elements[0].same_as(inner.targets[0])
        assert arm.stmts[-1].value[0].same_as(outer.targets[0])
    selected, read = (
        stmt for stmt in body.stmts if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.GetItemExpr)
    )
    assert selected.value.value.same_as(branch.return_vars[0])
    assert read.value.value.same_as(selected.targets[0])
    assert jit._codegen(prepared).has_cube


def test_equal_nested_tuples_fold_without_reusing_branch_local_array(tmp_path):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        if n > 0:
            pair = ((4, 6), 3)
        else:
            pair = ((4, 6), 3)
        item = pair[0][n % 2]
        with pl.section_cube():
            pl.system.nop(pair[0][1])
            pl.system.icache_preload(item)

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    body = prepared.programs[ir.SectionKind.Cube].get_function("kernel").body
    assignments = [stmt for stmt in body.stmts if isinstance(stmt, ir.AssignStmt)]
    (binding,) = (stmt for stmt in assignments if isinstance(stmt.value, ir.MakeTuple))
    (read,) = (stmt.value for stmt in assignments if isinstance(stmt.value, ir.GetItemExpr))
    assert read.value.same_as(binding.targets[0])
    assert "system.nop(6)" in str(body)
    assert jit._codegen(prepared).has_cube


def test_equal_tuple_branches_fold_static_index_and_keep_dynamic_merge(tmp_path):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        if n > 0:
            values = (4, 6)
        else:
            values = (4, 6)
        item = values[n % 2]
        with pl.section_cube():
            pl.system.nop(values[1])
            pl.system.icache_preload(item)

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    body = prepared.programs[ir.SectionKind.Cube].get_function("kernel").body
    (branch,) = (stmt for stmt in body.stmts if isinstance(stmt, ir.IfStmt))
    for arm in (branch.then_body, branch.else_body):
        (binding,) = (stmt for stmt in arm.stmts if isinstance(stmt, ir.AssignStmt))
        assert arm.stmts[-1].value[0].same_as(binding.targets[0])
    (read,) = (stmt.value for stmt in body.stmts
               if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.GetItemExpr))
    assert read.value.same_as(branch.return_vars[0])
    assert "system.nop(6)" in str(body)
    assert jit._codegen(prepared).has_cube


@pytest.mark.parametrize("core", CORES)
def test_static_tuple_and_named_member_fold_inside_sections(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        pair = (n, 3)
        info = pl.make_tuple(size=n, fixed=5)
        with pl.section_cube():
            pl.system.nop(pair[1])
        with pl.section_vector():
            pl.system.nop(info.fixed)

    program = _assert_legacy_equivalent(kernel, core)
    expected = 3 if core == ir.SectionKind.Cube else 5
    assert f"system.nop({expected})" in str(program)
    assert "getitem(" not in str(program)


@pytest.mark.parametrize("core", CORES)
def test_array_alias_write_and_common_read(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        data = pl.array(2, type=pl.DT_INT32)
        alias = data
        idx = n % 2
        with pl.section_cube():
            alias[idx] = 3
        with pl.section_vector():
            data[idx] = 5
        offset = data[idx]
        pl.system.icache_preload(offset)

    _assert_legacy_equivalent(kernel, core, f"array_alias_{core.name.lower()}")


@pytest.mark.parametrize("core", CORES)
def test_struct_and_struct_array_writes_stay_in_their_section(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        state = pl.struct("State", offset=0)
        slots = pl.struct_array(2, "Slot", value=0)
        idx = n % 2
        with pl.section_cube():
            state.offset = 3
            slots[0].value = state.offset
        with pl.section_vector():
            state.offset = 5
            slots[idx].value = state.offset
        pl.system.icache_preload(state.offset)

    program = _assert_legacy_equivalent(kernel, core)
    body = program.get_function("kernel").body
    section = next(node for node in _walk(body) if isinstance(node, ir.SectionStmt))
    assignments = [stmt for stmt in _walk(section.body) if isinstance(stmt, ir.AssignStmt)]
    writes = [stmt.value for stmt in assignments if isinstance(stmt.value, ir.Call) and stmt.value.name == "ptr.store"]
    # State and both slots are initialized before the section. Only the two updates belong inside it.
    common = [stmt for stmt in body.stmts if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)]
    state, slots = [stmt.targets[0] for stmt in common if stmt.value.name == "local.alloc"]
    initializers = [stmt.value for stmt in common if stmt.value.name == "ptr.store"]
    assert [call.args[1].value for call in initializers] == [0, 0, 0]
    assert len(writes) == 2
    assert [call.args[0].name for call in writes] == ["ptr.field", "ptr.field"]
    assert [call.args[0].kwargs["field"] for call in writes] == ["offset", "value"]
    assert writes[0].args[0].args[0] is state
    assert writes[0].args[1].value == (3 if core == ir.SectionKind.Cube else 5)
    # The slot address is materialized in the section before the field store.
    slot_var = writes[1].args[0].args[0]
    slot = next(stmt.value for stmt in assignments if stmt.targets and stmt.targets[0] is slot_var)
    assert isinstance(slot, ir.Call) and slot.name == "ptr.index"
    assert slot.args[0] is slots
    if core == ir.SectionKind.Cube:
        assert slot.args[1].value == 0
    else:
        assert slot.args[1].name == "idx_0"


def test_skipped_section_does_not_supply_a_missing_binding():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        with pl.section_cube():
            value = 4
        pl.system.icache_preload(value)

    with pytest.raises(NameNotFound, match="value"):
        _parse(kernel, ir.SectionKind.Vector)


def test_explicit_vector_conflict_reports_original_call():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        with pl.section_vector():
            if n:
                pl.system.bar_m()

    with pytest.raises(InvalidOperation, match="cannot execute on Vector") as caught:
        _parse(kernel, ir.SectionKind.Vector)
    span = caught.value.span
    assert span["filename"] == __file__
    assert linecache.getline(__file__, span["line"]).strip() == "pl.system.bar_m()"


def test_explicit_cube_conflict_inside_inline_helper():
    def vector_only():
        pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)

    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        with pl.section_cube():
            vector_only()

    with pytest.raises(InvalidOperation, match="cannot execute on Cube"):
        _parse(kernel, ir.SectionKind.Cube)


@pytest.mark.parametrize("core", CORES)
def test_nested_control_flow_keeps_jump_owners_and_loop_carries(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64, skip_at: pl.DT_INT64, stop_at: pl.DT_INT64):
        offset = 0
        for i in pl.range(0, n):
            with pl.section_cube():
                offset = offset + 1
                if i == skip_at:
                    continue
                if i == stop_at:
                    break
                if offset > 8:
                    return
            with pl.section_vector():
                for j in pl.range(0, n):
                    offset = offset + j
                    if j == stop_at:
                        break
            offset = offset + 2
        pl.system.icache_preload(offset)

    _assert_legacy_equivalent(kernel, core, f"mixed_control_{core.name.lower()}")


@pytest.mark.parametrize("core", CORES)
def test_section_around_loop_and_flattened_while(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        with pl.section_cube():
            for i in pl.range(0, n):
                if i > 0:
                    continue
                pl.system.nop(0)
            while True:
                pl.system.nop(1)
                break
        pl.system.nop(2)

    _assert_legacy_equivalent(kernel, core, f"section_loop_{core.name.lower()}")


@pytest.mark.parametrize("core", CORES)
def test_flattened_while_propagates_section_return(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        while True:
            with pl.section_cube():
                return
            break
        pl.system.nop(0)

    # Flattening must produce exactly the same IR as the direct section return.
    _assert_ir(_parse(kernel, core), f"early_return_{core.name.lower()}")


@pytest.mark.parametrize("core", CORES)
def test_flattened_section_return_only_terminates_its_if_branch(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(stop: pl.DT_BOOL):
        if stop:
            while True:
                with pl.section_cube():
                    return
                with pl.section_vector():
                    pl.system.nop(1)
                break
        else:
            pl.system.nop(2)
        pl.system.nop(3)

    _assert_ir(_parse(kernel, core), f"conditional_return_{core.name.lower()}")


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("jump", ["break", "continue"])
def test_skipped_section_jump_does_not_block_while_flattening(core, jump):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        i = 0
        while True:
            with pl.section_vector():
                i = i + 1
                if i < n:
                    if jump == "break":
                        break
                    else:
                        continue
            break
        pl.system.nop(0)

    program = _parse(kernel, core)
    body = program.get_function("kernel").body
    assert any(isinstance(node, ir.WhileStmt) for node in _walk(body)) == (core == ir.SectionKind.Vector)
    assert "system.nop(0)" in str(program)


@pytest.mark.parametrize("core", CORES)
def test_common_vf_call_is_deferred_until_placement(core):
    @pl.vector_function
    def vector_only():
        mask = vf.create_mask()  # noqa: F841

    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        vector_only()

    program = _parse(kernel, core)
    if core == ir.SectionKind.Cube:
        with pytest.raises(ValueError, match="cannot execute on Cube"):
            ir.Pass.validate_target_ops(core)(program)
    else:
        assert str(ir.Pass.validate_target_ops(core)(program)) == str(program)


def test_vf_invocation_checked_at_explicit_cube_call_site():
    @pl.vector_function
    def vector_only():
        mask = vf.create_mask()  # noqa: F841

    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        with pl.section_cube():
            vector_only()

    with pytest.raises(InvalidOperation, match="cannot execute on Cube"):
        _parse(kernel, ir.SectionKind.Cube)


def test_common_target_checks_are_deferred():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.icache_preload(15)
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=0)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=0)
        pl.mark_stamp(pl.PipeType.M, 0)
        pl.mark_stamp(pl.PipeType.V, 0)

    for core in CORES:
        _assert_ir(_parse(kernel, core), "public_checks")

    programs, _, _ = _parse_programs(kernel)
    cube, vector = (str(programs[core]) for core in CORES)
    for op in ("system.icache_preload(15)", "system.sync_src_dyn(", "system.sync_dst_dyn("):
        assert op in cube and op not in vector
    assert cube.count("system.mark_stamp(") == vector.count("system.mark_stamp(") == 1
    assert "system.mark_stamp(pipe=3, stamp_id=0)" in cube
    assert "system.mark_stamp(pipe=4, stamp_id=0)" in vector


@pytest.mark.parametrize("length, expected", [(0, CORES), (7, CORES), (8, CORES[:1]), (15, CORES[:1])])
def test_preload_length_selects_active_targets(length, expected):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.icache_preload(length)

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == expected


def test_common_dynamic_preload_keeps_its_producer_on_both_targets():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        offset = n % 4
        pl.system.icache_preload(offset)

    programs, _, _ = _parse_programs(kernel)
    for core in CORES:
        dump = str(programs[core])
        assert "%offset_0 = (%n_0 mod 4)" in dump
        assert "system.icache_preload(%offset_0)" in dump


@pytest.mark.parametrize("explicit, expected_counts", [(False, (2, 1)), (True, (1, 2))])
def test_auto_cv_preserves_duplicate_stamp_ids_from_common_code(explicit, expected_counts):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.mark_stamp(pl.PipeType.S, 7)
        if explicit:
            with pl.section_vector():
                pl.mark_stamp(pl.PipeType.V, 7)
        else:
            pl.mark_stamp(pl.PipeType.M, 7)

    programs, _, _ = _parse_programs(kernel)
    assert tuple(str(programs[core]).count("stamp_id=7") for core in CORES) == expected_counts


@pytest.mark.parametrize("targets", [CORES, CORES[::-1]])
def test_common_checks_resume_after_explicit_sections(targets):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        with pl.section_cube():
            pl.mark_stamp(pl.PipeType.M, 7)
        with pl.section_vector():
            pl.mark_stamp(pl.PipeType.V, 7)
        pl.system.icache_preload(8)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)

    for target in targets:
        program, _, _ = _observe_candidate(kernel, target)
        dump = str(program)
        assert dump.count("system.mark_stamp(") == 1
        assert "system.icache_preload(8)" in dump
        assert "system.sync_dst_dyn(" in dump


@pytest.mark.parametrize("core", CORES)
def test_common_sync_rejects_a_path_supported_by_neither_core(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.V, event_id=0)

    with pytest.raises(NotSupported, match="unsupported synchronization path on AIC or AIV"):
        _parse(kernel, core)


def test_explicit_preload_keeps_frontend_range_check():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        with pl.section_vector():
            pl.system.icache_preload(8)

    with pytest.raises(InvalidVal, match="at most 7"):
        _parse(kernel, ir.SectionKind.Vector)


@pytest.mark.parametrize("core", CORES)
def test_common_preload_still_rejects_id_outside_both_cores(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.icache_preload(16)

    with pytest.raises(InvalidVal, match="at most 15"):
        _parse(kernel, core)


def test_explicit_vector_rejects_cube_sync_path_before_projection():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        with pl.section_vector():
            pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=0)

    with patch.object(ir, "project_auto_cv_program") as project:
        with pytest.raises(InvalidOperation, match="cannot execute on Vector.*Cube"):
            jit.parse_target_program(kernel, ir.SectionKind.Vector)
        project.assert_not_called()


@pytest.mark.parametrize("auto_cv", [False, True])
def test_explicit_stamp_id_uniqueness_is_checked_only_without_auto_cv(auto_cv):
    @pl.jit(auto_cv=auto_cv, auto_mutex=False)
    def kernel():
        with pl.section_vector():
            pl.mark_stamp(pl.PipeType.V, 0)
            pl.mark_stamp(pl.PipeType.V, 0)

    if not auto_cv:
        with pytest.raises(InvalidArgument, match="Duplicate mark_stamp"):
            _parse(kernel, ir.SectionKind.Vector)
        return
    programs, _, _ = _parse_programs(kernel)
    assert str(programs[ir.SectionKind.Vector]).count("stamp_id=0") == 2


@pytest.mark.parametrize("core, supported", [(ir.SectionKind.Cube, "Vector"), (ir.SectionKind.Vector, "Cube")])
def test_explicit_stamp_rejects_wrong_core_before_projection(core, supported):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        with pl.section_cube():
            pl.mark_stamp(pl.PipeType.V, 0)
        with pl.section_vector():
            pl.mark_stamp(pl.PipeType.M, 1)

    with patch.object(ir, "project_auto_cv_program") as project:
        with pytest.raises(InvalidOperation, match=f"cannot execute on {core.name}.*{supported}"):
            jit.parse_target_program(kernel, core)
        project.assert_not_called()


def test_auto_cv_stamp_rejects_all_pipe_during_parsing():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.mark_stamp(pl.PipeType.ALL, 0)

    with pytest.raises(InvalidArgument, match="mark_stamp PIPE_ALL is unavailable on Cube or Vector"):
        _parse(kernel, ir.SectionKind.Cube)


@pytest.mark.parametrize("core", CORES)
def test_common_simt_launch_can_reach_both_candidates(core, monkeypatch):
    monkeypatch.setattr(jit, "get_current_arch", lambda: NpuArch.DAV_3510)

    @pl.vector_function(mode="simt", max_threads=1)
    def copy_one(src, out):
        out[0, 0] = src[0, 0]

    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(src: pl.Tensor[[1, 1], pl.DT_FP32], out: pl.Tensor[[1, 1], pl.DT_FP32]):
        copy_one[1](src, out)

    program, _, parsed = _observe_candidate(kernel, core)
    assert "simt.launch" in str(program)
    assert parsed.requires_simt
    assert not parsed.has_tile_function


@pytest.mark.parametrize("use_simt", [False, True])
@pytest.mark.parametrize("with_cube", [False, True])
def test_common_vf_definitions_follow_the_vector_launch_through_codegen(tmp_path, monkeypatch, use_simt, with_cube):
    monkeypatch.setattr(jit, "get_current_arch", lambda: NpuArch.DAV_3510)

    @pl.vector_function(mode="simt", max_threads=32)
    def nop_probe():
        pl.simt.nop(256)

    @pl.vector_function
    def mask_probe():
        mask = vf.create_mask()  # noqa: F841

    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        if with_cube:
            pl.system.bar_m()
        if use_simt:
            nop_probe[32]()
        else:
            mask_probe()

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    assert tuple(prepared.programs) == (CORES if with_cube else (ir.SectionKind.Vector,))
    if with_cube:
        cube = prepared.programs[ir.SectionKind.Cube]
        assert set(cube.functions) == {"kernel"}
        assert "system.bar_m(" in str(cube)
    vector = prepared.programs[ir.SectionKind.Vector]
    assert ("simt.launch(" if use_simt else "simd.call(") in str(vector)
    vf_type = ir.FunctionType.SimtVF if use_simt else ir.FunctionType.SimdVF
    assert any(func.func_type == vf_type for func in vector.functions.values())
    generated = jit._codegen(prepared)
    assert generated.has_vector and generated.has_cube == with_cube


@pytest.mark.parametrize("auto_cv", [False, True])
def test_simt_vf_vector_section_is_flattened_before_codegen(tmp_path, monkeypatch, auto_cv):
    monkeypatch.setattr(jit, "get_current_arch", lambda: NpuArch.DAV_3510)

    @pl.vector_function(mode="simt", max_threads=32)
    def nop_probe():
        with pl.section_vector():
            pl.simt.nop(256)

    @pl.jit(auto_cv=auto_cv, auto_mutex=False)
    def kernel():
        with pl.section_vector():
            nop_probe[32]()

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    vector = prepared.programs[ir.SectionKind.Vector]
    probe = next(f for f in vector.functions.values() if f.func_type == ir.FunctionType.SimtVF)
    assert "simt.nop(" in str(probe)
    assert not any(isinstance(stmt, ir.SectionStmt) for stmt in _walk(probe.body))
    generated = jit._codegen(prepared)
    assert generated.has_vector and not generated.has_cube


def test_common_tile_vfs_and_shared_callee_only_reach_vector_plugin(monkeypatch):
    @pl.vector_function(mode="simd_tile")
    def inner(dst):
        pl.add(dst, dst, 1)

    @pl.vector_function(mode="simd_tile")
    def first(dst):
        inner(dst)

    @pl.vector_function(mode="simd_tile")
    def second(dst):
        inner(dst)

    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.bar_m()
        tt = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, valid_shape=[1, 64])
        tile = pl.make_tile(tt, addr=0)
        first(tile)
        second(tile)

    parsed = jit.parse_target_program(kernel, ir.SectionKind.Cube)
    assert not parsed.has_tile_function

    plugin_inputs = []

    def record_plugin(program, function):
        plugin_inputs.append(program)
        return program, function

    monkeypatch.setattr(ir, "PGOVFRun", record_plugin)
    programs, _, _ = _parse_programs(kernel)
    assert set(programs[ir.SectionKind.Cube].functions) == {"kernel"}
    vector = programs[ir.SectionKind.Vector]
    assert len(plugin_inputs) == 1 and plugin_inputs[0] is vector
    types = [func.func_type for func in vector.functions.values()]
    assert types.count(ir.FunctionType.SimdTileVF) == 2
    assert types.count(ir.FunctionType.SimdTileCallee) == 1


@pytest.mark.parametrize("auto_cv, side", [(True, "vector"), (True, None), (False, "cube")])
def test_nested_tile_vf_inherits_execute_on_policy(auto_cv, side):
    @pl.vector_function(mode="simd_tile")
    def inner():
        pl.system.bar_all(execute_on=side)

    @pl.vector_function(mode="simd_tile")
    def outer():
        inner()

    @pl.jit(auto_cv=auto_cv, auto_mutex=False)
    def kernel():
        with pl.section_vector():
            outer()

    program = _parse(kernel, ir.SectionKind.Vector)
    callee = next(f for f in program.functions.values() if f.func_type == ir.FunctionType.SimdTileCallee)
    barrier = callee.body.stmts[0].value
    assert barrier.name == "system.bar_all"
    assert barrier.kwargs.get("execute_on") == (side if auto_cv else None)


@pytest.mark.parametrize("side, error", [("cube", InvalidOperation), ("bad", InvalidArgument)])
def test_tile_vf_rejects_invalid_execution_side(monkeypatch, side, error):
    @pl.vector_function(mode="simd_tile")
    def probe():
        pl.system.bar_all(execute_on=side)

    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        probe()

    monkeypatch.setattr(ir, "PGOVFRun", lambda *_: pytest.fail("invalid execute_on reached the VF plugin"))
    with pytest.raises(error, match="execute_on"):
        _parse_programs(kernel, arch=NpuArch.DAV_3510)


@pytest.mark.parametrize("auto_cv", [False, True])
def test_tile_vf_inherits_stamp_id_policy(auto_cv):
    @pl.vector_function(mode="simd_tile")
    def probe():
        pl.mark_stamp(pl.PipeType.V, 0)
        pl.mark_stamp(pl.PipeType.V, 0)

    @pl.jit(auto_cv=auto_cv, auto_mutex=False)
    def kernel():
        with pl.section_vector():
            probe()

    if auto_cv:
        assert str(_parse(kernel, ir.SectionKind.Vector)).count("stamp_id=0") == 2
    else:
        with pytest.raises(InvalidArgument, match="Duplicate mark_stamp"):
            _parse(kernel, ir.SectionKind.Vector)


@pytest.mark.parametrize("core", CORES)
def test_common_tile_vf_keeps_vector_preload_limit(core):
    @pl.vector_function(mode="simd_tile")
    def probe():
        pl.system.icache_preload(8)

    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        probe()

    with pytest.raises(InvalidVal, match="at most 7"):
        _parse(kernel, core)


def test_per_target_metadata_is_replaced_not_leaked(monkeypatch):
    monkeypatch.setattr(jit, "get_current_arch", lambda: NpuArch.DAV_3510)

    @pl.vector_function(mode="simt", max_threads=1)
    def copy_one(src, out):
        out[0, 0] = src[0, 0]

    @pl.vector_function(mode="simd_tile")
    def tile_helper(dst):
        return

    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(src: pl.Tensor[[1, 1], pl.DT_FP32, pl.Input],
               out: pl.Tensor[[1, 1], pl.DT_FP32, pl.Output]):
        with pl.section_vector():
            tt = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            tile = pl.make_tile(tt, addr=4096)
            tile_helper(tile)
            copy_one[1](src, out)

    directions = None
    for core in (ir.SectionKind.Vector, ir.SectionKind.Cube, ir.SectionKind.Vector):
        observed = []
        parsed = jit.parse_target_program(
            kernel, core, observer=lambda program, parser: observed.append((
                parser.target, parser.max_vec_tile_end, parser.requires_simt, parser.has_tile_function,
                dict(parser.type_resolver.param_directions),
            )),
        )
        vector = core == ir.SectionKind.Vector
        assert observed == [(core, 4352 if vector else 0, vector, vector, parsed.param_directions)]
        assert parsed.max_vec_tile_end == (4352 if vector else 0)
        assert parsed.requires_simt is vector
        assert parsed.has_tile_function is vector
        assert set(parsed.param_directions) == {0, 1}
        assert parsed.param_directions[0] != parsed.param_directions[1]
        if directions is None:
            directions = parsed.param_directions
        assert parsed.param_directions == directions


def test_explicit_cube_rejects_simt_launch_before_projection(monkeypatch):
    monkeypatch.setattr(jit, "get_current_arch", lambda: NpuArch.DAV_3510)

    @pl.vector_function(mode="simt", max_threads=1)
    def copy_one(src, out):
        out[0, 0] = src[0, 0]

    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(src: pl.Tensor[[1, 1], pl.DT_FP32], out: pl.Tensor[[1, 1], pl.DT_FP32]):
        with pl.section_cube():
            copy_one[1](src, out)

    with patch.object(ir, "project_auto_cv_program") as project:
        with pytest.raises(InvalidOperation, match="cannot execute on Cube.*Vector"):
            jit.parse_target_program(kernel, ir.SectionKind.Cube)
        project.assert_not_called()


@pytest.mark.parametrize("core", CORES)
def test_common_channel_methods_can_reach_both_candidates(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(win: pld.Window):
        ch = pld.channel(win, 64, index=1)
        ch.submit()
        ch.drain()

    assert "channel.submit" in str(_parse(kernel, core))


def test_explicit_cube_rejects_channel_before_projection():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(win: pld.Window):
        ch = pld.channel(win, 64, index=1)
        with pl.section_cube():
            ch.submit()

    with patch.object(ir, "project_auto_cv_program") as project:
        with pytest.raises(InvalidOperation, match="cannot execute on Cube.*Vector"):
            jit.parse_target_program(kernel, ir.SectionKind.Cube)
        project.assert_not_called()


@pytest.mark.parametrize("core", CORES)
def test_tile_group_cursor_and_auto_ids_are_target_local(core):
    @pl.jit(auto_cv=True)
    def kernel(n: pl.DT_INT64):
        tt = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        group = pl.make_tile_group(type=tt, addrs=0, mutex_ids="auto", depth=2)
        idx = n % 2
        selected = group[idx]
        with pl.section_vector():
            dst = group.next()
            pl.neg(dst, selected)
        current = group.current()  # noqa: F841

    program = _parse(kernel, core)
    dump = str(program)
    assert dump.count("block.make_mutex_tile(") == 2
    assert "struct.create(" in dump
    assert "%selected_0 = getitem(" in dump
    assert "%current_0 = getitem(" in dump
    if core == ir.SectionKind.Vector:
        assert "__pypto_auto_mutex_id_0" in dump and "__pypto_auto_mutex_id_1" in dump
        section = next(node for node in _walk(program.get_function("kernel").body) if isinstance(node, ir.SectionStmt))
        ops = [
            stmt.value.name for stmt in _walk(section.body)
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
        ]
        assert dump.count("struct.set(") == ops.count("struct.set") == 1
        assert "block.neg" in ops
    else:
        assert "__pypto_auto_mutex_id_" not in dump
        assert "struct.set(" not in dump
        assert "block.neg(" not in dump


def test_explicit_cube_rejects_move_from_vec_to_mat():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        vec = pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, layout=pl.NZ)
        mat = pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
        src = pl.make_tile_group(type=vec, addrs=0, depth=1)
        dst = pl.make_tile_group(type=mat, addrs=0, depth=1)
        with pl.section_cube():
            pl.move(dst.current(), src.current())

    with pytest.raises(InvalidOperation, match="cannot execute on Cube"):
        _parse(kernel, ir.SectionKind.Cube)


def test_auto_ids_are_allocated_after_projection_before_target_validation(monkeypatch):
    @pl.jit(auto_cv=True)
    def kernel():
        tt = pl.TileType(shape=[1, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        group = pl.make_tile_group(type=tt, addrs=0, mutex_ids="auto", depth=1)
        # Allocating before projection would reject this unused, overlapping range.
        pl.make_tile_group(type=tt, addrs=64, mutex_ids="auto", depth=1)
        with pl.section_vector():
            pl.exp(group[0], group[0])

    seen = []
    with patch.object(ir, "project_auto_cv_program", wraps=ir.project_auto_cv_program) as project:
        program = jit.parse_target_program(
            kernel, ir.SectionKind.Vector, observer=lambda program, parser: seen.append(program)
        ).program
    (observed,) = seen
    assert observed.same_as(program)
    before = str(project.call_args.args[0])
    assert before.count("block.make_mutex_tile(") == 2
    assert "__pypto_auto_mutex_id_0" in before
    assert "section Vector" in before
    assert "section " not in str(program)
    assert str(program).count("block.make_mutex_tile(") == 1
    assert "__pypto_auto_mutex_id_" not in str(program)

    validate = jit.validate_target_ops_or_raise

    def check_allocated_ids(target, program):
        assert "__pypto_auto_mutex_id_" not in str(program)
        validate(target, program)

    monkeypatch.setattr(jit, "validate_target_ops_or_raise", check_allocated_ids)
    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Vector,)
    final = str(programs[ir.SectionKind.Vector])
    assert "block.exp(" in final
    assert "__pypto_auto_mutex_id_" not in final
    assert "mutex_lock" in final and "mutex_unlock" in final


def test_set_validshape_on_alias_follows_the_vector_load_through_codegen(tmp_path):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(src: pl.Tensor[[32, 32], pl.DT_FP32], out: pl.Tensor[[32, 32], pl.DT_FP32], rows: pl.DT_INT64):
        tt = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        tile = pl.make_tile(tt, addr=0)
        alias = tile
        pl.set_validshape(alias, [rows, 32])
        pl.load(tile, src, [0, 0])
        pl.store(out, tile, [0, 0])

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    assert tuple(prepared.programs) == (ir.SectionKind.Vector,)
    dump = str(prepared.programs[ir.SectionKind.Vector])
    assert dump.index("block.set_validshape(") < dump.index("block.load(") < dump.index("block.store(")
    generated = jit._codegen(prepared)
    assert generated.has_vector and not generated.has_cube


def test_set_validshape_preserves_group_writes_and_prunes_unused_reinterpret():
    @pl.jit(auto_cv=True, auto_mutex=True)
    def kernel(src: pl.Tensor[[32, 32], pl.DT_FP32], index: pl.DT_INT64):
        tt = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        group = pl.make_tile_group(type=tt, addrs=0, depth=2, mutex_ids="auto")
        pl.set_validshape(group, [16, 32])
        view = pl.reinterpret(group, shape=[16, 64])
        pl.set_validshape(view, [8, 64])
        selected = group[index]
        pl.set_validshape(selected, [8, 32])
        pl.load(group[0], src, [0, 0])

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Vector,)
    dump = str(programs[ir.SectionKind.Vector])
    assert dump.count("block.set_validshape(") == 3
    assert "block.set_validshape(%selected_0, 8, 32)" in dump
    assert "block.reinterpret(" not in dump
    assert "__pypto_auto_mutex_id_" not in dump


def test_gemm_generated_set_validshape_does_not_activate_vector():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        mat = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
        left = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
        right = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
        acc = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
        a = pl.make_tile(mat, addr=0)
        b = pl.make_tile(mat, addr=8192)
        c = pl.make_tile(acc, addr=0)
        la = pl.make_tile_group(type=left, addrs=0, depth=2)
        lb = pl.make_tile_group(type=right, addrs=0, depth=2)
        pl.gemm(c, a, b, l0a=la, l0b=lb)

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Cube,)
    dump = str(programs[ir.SectionKind.Cube])
    assert dump.count("block.set_validshape(") == 3
    assert dump.count("block.move(") == 2
    assert "block.matmul(" in dump


def test_tile_group_keeps_advances_and_only_the_used_selection_through_codegen(tmp_path):
    @pl.jit(auto_cv=True, auto_mutex=True)
    def kernel(a: pl.Tensor[[1, 64], pl.DT_FP32], out: pl.Tensor[[1, 64], pl.DT_FP32]):
        tt = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        group = pl.make_tile_group(type=tt, addrs=[0, 256], mutex_ids="auto", depth=2)
        dead = pl.make_tile_group(type=tt, addrs=[512, 768], mutex_ids="auto", depth=2)
        first = group.next()  # noqa: F841
        unused = dead.next()  # noqa: F841
        second = group.next()
        current = group.current()  # noqa: F841
        previous = group.previous()  # noqa: F841
        with pl.section_vector():
            pl.load(second, a, [0, 0])
            pl.store(out, second, [0, 0])

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    assert tuple(prepared.programs) == (ir.SectionKind.Vector,)
    dump = str(prepared.programs[ir.SectionKind.Vector])
    assert dump.count("block.make_mutex_tile(") == 2
    assert dump.count("struct.create(") == 1
    assert dump.count("struct.set(") == 2
    assert "%group_0 = tuple(" in dump
    assert "_tg_dead_" not in dump
    assert "%second_0 = getitem(" in dump
    assert dump.count(" mod 2)") == 1
    for name in ("first", "current", "previous"):
        assert f"%{name}_0 = getitem(" not in dump
    assert "__pypto_auto_mutex_id_" not in dump
    assert "mutex_lock" in dump and "mutex_unlock" in dump
    generated = jit._codegen(prepared)
    assert generated.has_vector and not generated.has_cube


def test_unused_tensor_group_next_does_not_activate_vector():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(src: pl.Tensor[[2, 4], pl.DT_INT32]):
        group = pl.make_tensor_group(src, [4], depth=2)
        unused = group.next()  # noqa: F841
        pl.system.bar_m()

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Cube,)
    dump = str(programs[ir.SectionKind.Cube])
    assert "system.bar_m(" in dump
    assert "struct.set(" not in dump and "struct.create(" not in dump
    assert "ptr.make_tensor(" not in dump and "_tsg_" not in dump


def test_tensor_group_keeps_advances_without_pinning_the_group_or_unused_views(tmp_path):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(out: pl.Tensor[[2, 4], pl.DT_INT32]):
        group = pl.make_tensor_group(out, [4], depth=2)
        first = group.next()  # noqa: F841
        second = group.next()
        current = group.current()  # noqa: F841
        previous = group.previous()  # noqa: F841
        with pl.section_vector():
            second[0] = 1

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    assert tuple(prepared.programs) == (ir.SectionKind.Vector,)
    dump = str(prepared.programs[ir.SectionKind.Vector])
    assert dump.count("struct.create(") == 1
    assert dump.count("struct.set(") == 2
    assert dump.count(" mod 2)") == 1
    assert dump.count("ptr.make_tensor(") == 1
    assert "%second_0 = ptr.make_tensor(getitem(" in dump
    assert "block.setval(%second_0," in dump
    assert "%group_0 = tuple(" not in dump
    generated = jit._codegen(prepared)
    assert generated.has_vector and not generated.has_cube


def test_jit_projects_before_full_validation_without_dumping_candidates(tmp_path):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        with pl.section_cube():
            pl.system.bar_m()
        pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    assert tuple(prepared.programs) == CORES
    assert not list(tmp_path.glob("auto_cv_*.pypto"))
    for core in CORES:
        final = str(prepared.programs[core])
        assert "section " not in final
        assert ("system.bar_m(" in final) == (core == ir.SectionKind.Cube)
        assert ("system.sync_all(" in final) == (core == ir.SectionKind.Vector)
    assert not (tmp_path / "kernel.cpp").exists()


@pytest.mark.parametrize("side, expected", [("cube", CORES[0]), ("vector", CORES[1])])
def test_auto_cv_only_generates_the_active_target(tmp_path, side, expected):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        if n < 0:
            return
        pl.system.bar_all(execute_on=side)

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    assert tuple(prepared.programs) == (expected,)
    body = prepared.programs[expected].get_function("kernel").body
    assert any(isinstance(stmt, ir.IfStmt) for stmt in _walk(body))
    generated = jit._codegen(prepared)
    assert generated.has_cube == (expected == ir.SectionKind.Cube)
    assert generated.has_vector == (expected == ir.SectionKind.Vector)


@pl.struct
class AutoCVCopyPair:
    a: pl.DT_INT64
    b: pl.DT_INT64


@pl.struct
class AutoCVCopyState:
    child: AutoCVCopyPair
    cube_value: pl.DT_INT64
    vector_value: pl.DT_INT64


def _kernel_calls(program):
    return [
        stmt.value for stmt in _walk(program.get_function("kernel").body)
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
    ]


def test_gm_snapshot_and_updates_follow_the_whole_struct():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(state: AutoCVCopyState):
        tmp = pl.copy(state.child)
        tmp.a = 7
        with pl.section_cube():
            state.cube_value = tmp.a
        with pl.section_vector():
            state.vector_value = tmp.b

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == CORES
    for core, field in zip(CORES, ("a", "b")):
        calls = _kernel_calls(programs[core])
        assert [op.name for op in calls] == [
            "local.alloc", "ptr.field", "ptr.copy", "ptr.store", "ptr.load", "ptr.store",
        ]
        assert calls[1].kwargs["field"] == "child"
        assert [arg.type.memory_space for arg in calls[2].args] == [ir.MemorySpace.Local, ir.MemorySpace.DDR]
        assert calls[3].args[0].kwargs["field"] == "a" and calls[3].args[1].value == 7
        assert calls[4].args[0].kwargs["field"] == field


@pytest.mark.parametrize("overwrite_b", [False, True])
def test_gm_writeback_keeps_snapshot_even_after_full_overwrite(overwrite_b):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(state: AutoCVCopyState):
        tmp = pl.copy(state.child)
        tmp.a = 7
        if overwrite_b:
            tmp.b = 8
        with pl.section_cube():
            state.child = tmp

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Cube,)
    calls = _kernel_calls(programs[ir.SectionKind.Cube])
    stores = ["ptr.store"] * (2 if overwrite_b else 1)
    assert [op.name for op in calls] == ["local.alloc", "ptr.field", "ptr.copy", *stores, "ptr.copy"]
    assert calls[1].kwargs["field"] == "child"
    assert [arg.type.memory_space for arg in calls[2].args] == [ir.MemorySpace.Local, ir.MemorySpace.DDR]
    assert [op.args[1].value for op in calls if op.name == "ptr.store"] == ([7, 8] if overwrite_b else [7])
    assert [arg.type.memory_space for arg in calls[-1].args] == [ir.MemorySpace.DDR, ir.MemorySpace.Local]


def test_explicit_gm_copy_survives_even_when_the_field_is_overwritten():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(state: AutoCVCopyState):
        with pl.section_vector():
            tmp = pl.copy(state.child)
            tmp.a = 7
            state.vector_value = tmp.a

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Vector,)
    calls = _kernel_calls(programs[ir.SectionKind.Vector])
    assert [op.name for op in calls] == ["local.alloc", "ptr.field", "ptr.copy", "ptr.store", "ptr.load", "ptr.store"]
    assert calls[1].kwargs["field"] == "child"


def test_conditional_alias_write_only_activates_the_target_reading_the_array():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(enabled: pl.DT_BOOL):
        data = pl.array(2, type=pl.DT_INT32)
        alias = data
        data[0] = 1
        if enabled:
            alias[0] = 2
        event = data[0]
        pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=event)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=event)

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Cube,)
    cube = programs[ir.SectionKind.Cube]
    accesses = _scalar_array_accesses(cube, 0)
    assert [op.name for op in accesses] == ["ptr.store", "ptr.store", "ptr.load"]
    assert [op.name for op in _kernel_calls(cube)[-2:]] == ["system.sync_src_dyn", "system.sync_dst_dyn"]
    branch = next(stmt for stmt in cube.get_function("kernel").body.stmts if isinstance(stmt, ir.IfStmt))
    assert branch.then_body.stmts[0].value is accesses[1]
    assert [op.args[1].value for op in accesses[:2]] == [1, 2]


@pytest.mark.parametrize("kind, loop_type", [("for", ir.ForStmt), ("while", ir.WhileStmt)])
def test_loop_carried_array_update_only_activates_the_target_reading_the_array(kind, loop_type):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        data = pl.array(2, type=pl.DT_INT64)
        data[0] = 0
        if kind == "for":
            for i in pl.range(0, n):
                old = data[0]
                data[0] = 1 - old
        else:
            i = 0
            while i < n:
                old = data[0]
                data[0] = 1 - old
                i = i + 1
        event = data[0]
        pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=event)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=event)

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Cube,)
    cube = programs[ir.SectionKind.Cube]
    loop = next(stmt for stmt in cube.get_function("kernel").body.stmts if isinstance(stmt, loop_type))
    calls = [
        stmt.value.name for stmt in _walk(loop.body)
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
    ]
    assert calls.index("ptr.load") < calls.index("ptr.store")
    dump = str(cube)
    accesses = _scalar_array_accesses(cube, 0)
    assert [op.name for op in accesses] == ["ptr.store", "ptr.load", "ptr.store", "ptr.load"]
    assert "system.sync_src_dyn(" in dump and "system.sync_dst_dyn(" in dump


def test_auto_cv_preserves_explicit_assignments_and_shared_actions():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        seed = n * 64
        unused = n * 32  # noqa: F841
        with pl.section_cube():
            offset = seed + 1  # noqa: F841
        pl.system.bar_all()

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == CORES
    for core, program in programs.items():
        dump = str(program)
        assert "section " not in dump
        assert "system.bar_all(" in dump
        assert "unused" not in dump
        assert ("offset" in dump) == (core == ir.SectionKind.Cube)
        assert ("seed" in dump) == (core == ir.SectionKind.Cube)


def test_unused_scalar_results_keep_atomic_actions_and_drop_queries():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(x: pl.Tensor[[32], pl.DT_INT32]):
        cycle = pl.get_cycle()  # noqa: F841
        value = pl.getval(x, 0)  # noqa: F841
        loaded = pl.atomic_load(x, 0)  # noqa: F841
        old = pl.atomic_add(x, 0, 1)  # noqa: F841
        swapped = pl.atomic_cas(x, 0, 1, 2)  # noqa: F841

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == CORES
    for program in programs.values():
        assert [op.name for op in _kernel_calls(program)] == [
            "block.atomic_load", "block.atomic_rmw", "block.atomic_cas",
        ]


def test_atomic_actions_survive_pruning_unused_branch_and_loop_results():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(x: pl.Tensor[[32], pl.DT_INT32], n: pl.DT_INT64):
        old = pl.atomic_load(x, 0)
        if n > 0:
            old = pl.atomic_add(x, 0, 1)
        for i in pl.range(n):
            old = pl.atomic_add(x, 1, 1)
            if i == 3:
                break
        while n > 0:
            n = n - 1
            old = pl.atomic_add(x, 2, 1)  # noqa: F841

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == CORES
    for program in programs.values():
        assert [op.name for op in _kernel_calls(program)] == ["block.atomic_load"] + ["block.atomic_rmw"] * 3
        # Only the while counter is carried. The atomic results are unused on every exit.
        for stmt in _walk(program.get_function("kernel").body):
            if isinstance(stmt, (ir.IfStmt, ir.ForStmt, ir.WhileStmt)):
                assert len(stmt.return_vars) == (1 if isinstance(stmt, ir.WhileStmt) else 0)


def test_unused_channel_results_keep_submissions_and_drop_cursor_queries():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(win: pld.Window):
        ch = pld.channel(win, 64, index=1)
        cursor = ch.sq_pi()  # noqa: F841
        ch.submit()
        ch.submit(num_wqebb=0, num_cqe=0)
        ready = ch.try_drain()  # noqa: F841

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Vector,)
    calls = [op.name for op in _kernel_calls(programs[ir.SectionKind.Vector])]
    assert "channel.sq_pi" not in calls
    assert calls[-3:] == ["channel.submit", "channel.submit_positioned", "channel.try_drain"]


def test_unused_array_store_keeps_channel_submission():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(win: pld.Window):
        ch = pld.channel(win, 64, index=1)
        data = pl.array(2, type=pl.DT_UINT32)
        data[0] = ch.submit()

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Vector,)
    calls = [op.name for op in _kernel_calls(programs[ir.SectionKind.Vector])]
    assert calls.count("channel.submit") == 1
    assert "ptr.store" not in calls


@pytest.mark.parametrize("write", ["copy", "cursor", "validshape"])
def test_unused_write_keeps_atomic_load_in_operand(write):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(x: pl.Tensor[[32], pl.DT_INT64]):
        if write == "copy":
            dst = pl.array(2, type=AutoCVCopyPair)
            src = pl.array(2, type=AutoCVCopyPair)
            dst[pl.atomic_load(x, 0)] = src[0]
        else:
            tt = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            if write == "cursor":
                group = pl.make_tile_group(type=tt, addrs=0, depth=2)
                group.cursor.cursor = pl.atomic_load(x, 0)
            else:
                tile = pl.make_tile(tt, addr=0)
                pl.set_validshape(tile, [pl.atomic_load(x, 0), 32])

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == CORES
    for program in programs.values():
        assert [op.name for op in _kernel_calls(program)] == ["block.atomic_load"]


def test_unused_remote_tensor_keeps_nested_address_check_on_vector():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(win: pld.Window, src: pl.Tensor[[32], pl.DT_INT32]):
        remote = pld.remote_tensor(win, src, 1)  # noqa: F841

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Vector,)
    view, = _kernel_calls(programs[ir.SectionKind.Vector])
    assert view.name == "ptr.make_tensor"
    assert view.args[0].name == "dist.remote_ptr"


def test_atomic_loads_in_condition_and_loop_bound_survive_pruning_their_bodies():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(x: pl.Tensor[[32], pl.DT_INT32]):
        if pl.atomic_load(x, 0) > 0:
            pl.system.bar_m()
        for i in pl.range(pl.atomic_load(x, 1)):
            pl.system.bar_m()

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == CORES
    vector = programs[ir.SectionKind.Vector]
    assert [op.name for op in _kernel_calls(vector)] == ["block.atomic_load", "block.atomic_load"]
    assert not any(isinstance(stmt, (ir.IfStmt, ir.ForStmt)) for stmt in _walk(vector.get_function("kernel").body))


def test_auto_cv_excludes_inactive_target_launch_requirements(monkeypatch):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.bar_m()

    parse = jit.parse_target_program
    seen = []

    def record_parse(kernel, target, *args, **kwargs):
        seen.append(target)
        candidate = parse(kernel, target, *args, **kwargs)
        # Model a Vector candidate with extra launch requirements that projection discards.
        if target == ir.SectionKind.Vector:
            return replace(candidate, max_vec_tile_end=64 * 1024, requires_simt=True, has_tile_function=True)
        return candidate

    monkeypatch.setattr(jit, "parse_target_program", record_parse)
    monkeypatch.setattr(ir, "PGOVFRun", lambda *_: pytest.fail("inactive Vector reached PGOVFRun"))
    programs, _, dynamic_ub = _parse_programs(kernel)
    assert tuple(seen) == CORES
    assert tuple(programs) == (ir.SectionKind.Cube,)
    assert dynamic_ub == 0


def test_auto_cv_rejects_cube_only_op_left_on_vector_after_projection(monkeypatch):
    @pl.jit(auto_cv=True)
    def kernel():
        pl.system.bar_m()
        pl.system.bar_all()

    # Simulate a projection that incorrectly leaves a Cube-only operation on Vector.
    monkeypatch.setattr(ir, "project_auto_cv_program", lambda program, target: program)
    with pytest.raises(InvalidOperation, match="cannot execute on Vector"):
        _parse_programs(kernel)


def test_auto_cv_empty_targets_report_dsl_error(tmp_path):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        unused = n * 64  # noqa: F841

    for core in CORES:
        seen = []
        result = jit.parse_target_program(kernel, core, observer=lambda program, parser: seen.append(program))
        assert result.program is None and not result.matched
        assert seen == [None]

    with pytest.raises(InvalidOperation, match="no executable operations for either Cube or Vector") as caught:
        jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    assert caught.value.span["line"] == jit.extract_func_source_info(kernel._func).program_span.begin_line
    assert not list(tmp_path.glob("auto_cv_*.pypto"))


def test_jit_propagates_vector_parse_error_after_cube_succeeds(tmp_path):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        with pl.section_cube():
            x = 1
        y = x
        pl.system.icache_preload(y)

    with pytest.raises(NameNotFound, match="x") as caught:
        jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))

    assert linecache.getline(__file__, caught.value.span["line"]).strip() == "y = x"
    assert not list(tmp_path.glob("auto_cv_*.pypto"))


@pytest.mark.parametrize("failed", CORES)
def test_jit_stops_at_invalid_explicit_section(monkeypatch, failed):
    cube_fails = failed == ir.SectionKind.Cube

    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.nop(0)
        if cube_fails:
            with pl.section_cube():
                pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
        else:
            with pl.section_vector():
                pl.system.bar_m()

    parse = jit.parse_target_program
    seen = []

    def record_parse(kernel, target, *args, **kwargs):
        seen.append(target)
        return parse(kernel, target, *args, **kwargs)

    project = ir.project_auto_cv_program
    projected = []

    def record_projection(program, target):
        projected.append(target)
        return project(program, target)

    monkeypatch.setattr(jit, "parse_target_program", record_parse)
    monkeypatch.setattr(ir, "project_auto_cv_program", record_projection)
    with pytest.raises(InvalidOperation, match=f"cannot execute on {failed.name}"):
        _parse_programs(kernel, arch=NpuArch.DAV_3510)
    assert tuple(seen) == (CORES[:1] if cube_fails else CORES)
    assert tuple(projected) == (() if cube_fails else CORES[:1])


def test_default_keeps_legacy_target_projection():
    @pl.jit(auto_mutex=False)
    def kernel():
        with pl.section_cube():
            pl.system.bar_m()

    assert not kernel._auto_cv
    program = _parse(kernel, ir.SectionKind.Cube)
    _assert_ir(program, "default_cube")
    assert "section " not in str(program)
    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Cube,)
    assert str(programs[ir.SectionKind.Cube]) == str(program)


@pytest.mark.parametrize("value", (None, 0, 1, "true"))
def test_auto_cv_requires_bool(value):
    with pytest.raises(TypeError, match="auto_cv must be a bool"):
        pl.jit(auto_cv=value)


@pytest.mark.parametrize("mode", ("simt", "aicpu_kernel"))
def test_non_tile_modes_remain_unsupported(mode):
    with pytest.raises(NotSupported, match="auto_cv is not supported"):
        pl.jit(auto_cv=True, mode=mode)


def test_auto_cv_rejects_unified_core():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.bar_m()

    with pytest.raises(NotSupported, match="auto_cv is not supported on unified cores"):
        _parse_programs(kernel, arch=NpuArch.DAV_5101)


@pytest.mark.parametrize("arch", [NpuArch.DAV_3510, NpuArch.DAV_9201])
def test_auto_cv_projects_split_cores(arch):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        pl.system.bar_m()

    programs, _, _ = _parse_programs(kernel, arch=arch)
    assert tuple(programs) == (ir.SectionKind.Cube,)


def test_pipeline_is_mutually_exclusive():
    with pytest.raises(InvalidArgument, match="auto_cv and pipeline"):
        pl.jit(auto_cv=True, pipeline=pl.pipeline.PipelineConfig(preload=1))


@pytest.mark.parametrize("core,seeds,increment", [
    (ir.SectionKind.Cube, (1, 2), 1),
    (ir.SectionKind.Vector, (3, 4), 2),
])
def test_each_core_keeps_only_its_branch_and_loop_value(core, seeds, increment):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64, flag: pl.DT_BOOL):
        if flag:
            left = 1
            right = 3
        else:
            left = 2
            right = 4
        for i in pl.range(n):
            if i == 1:
                continue
            if i == 3:
                break
            left += 1
            right += 2
        with pl.section_cube():
            pl.system.icache_preload(left % 8)
        with pl.section_vector():
            pl.system.icache_preload(right % 8)

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == CORES
    statements = programs[core].get_function("kernel").body.stmts
    branch, = [s for s in statements if isinstance(s, ir.IfStmt)]
    loop, = [s for s in statements if isinstance(s, ir.ForStmt)]
    result, = branch.return_vars
    for arm, seed in zip((branch.then_body, branch.else_body), seeds):
        exit_stmt = arm.stmts[-1]
        assert isinstance(exit_stmt, ir.YieldStmt)
        assert [v.value for v in exit_stmt.value] == [seed]
    carry, = loop.iter_args
    assert carry.initValue is result
    jumps = [s for s in _walk(loop.body) if isinstance(s, (ir.BreakStmt, ir.ContinueStmt))]
    assert [type(s) for s in jumps] == [ir.ContinueStmt, ir.BreakStmt, ir.ContinueStmt]
    for jump in jumps[:2]:
        assert len(jump.value) == 1 and jump.value[0] is carry.iterVar
    update, = jumps[-1].value
    producer, = [s for s in loop.body.stmts if isinstance(s, ir.AssignStmt)
                 and any(v is update for v in s.targets)]
    assert producer.value.left is carry.iterVar
    assert producer.value.right.value == increment
    output, = loop.return_vars
    assert any(isinstance(s, ir.AssignStmt) and isinstance(s.value, ir.BinaryExpr)
               and s.value.left is output for s in statements)


@pytest.mark.parametrize("core", CORES)
def test_alias_keeps_all_writes_and_only_the_targets_reads(core):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        data = pl.array(2, type=pl.DT_INT32)
        alias = data
        data[0] = 1
        data[1] = 2
        old_left = alias[0]
        old_right = alias[1]
        alias[0] = 3
        alias[1] = 4
        data[0] = 5
        data[1] = 6
        with pl.section_cube():
            pl.system.icache_preload(old_left)
            pl.system.icache_preload(alias[0])
        with pl.section_vector():
            pl.system.icache_preload(old_right)
            pl.system.icache_preload(alias[1])

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == CORES
    calls = _kernel_calls(programs[core])
    slot = 0 if core == ir.SectionKind.Cube else 1
    accesses = _scalar_array_accesses(programs[core])
    assert [op.name for op in accesses] == [
        "ptr.store", "ptr.store", "ptr.load", "ptr.store", "ptr.store", "ptr.store", "ptr.store", "ptr.load",
    ]
    assert [op.args[1].value for op in accesses if op.name == "ptr.store"] == [1, 2, 3, 4, 5, 6]
    assert [op.args[0].args[1].value for op in accesses] == [0, 1, slot, 0, 1, 0, 1, slot]
    assert sum(c.name == "system.icache_preload" for c in calls) == 2


def test_loop_swap_needs_both_inputs_only_on_the_reading_core():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        left = n
        right = n + 1
        count = 0
        for i in pl.range(n):
            previous = left
            left = right
            right = previous
            count += 1
        with pl.section_cube():
            pl.system.icache_preload(left % 8)
        with pl.section_vector():
            pl.system.icache_preload(count % 8)

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == CORES
    for core, program in programs.items():
        function = program.get_function("kernel")
        loop, = [s for s in function.body.stmts if isinstance(s, ir.ForStmt)]
        assert loop.stop is function.params[0]
        jump = loop.body.stmts[-1]
        assert isinstance(jump, ir.ContinueStmt)
        slots = 2 if core == ir.SectionKind.Cube else 1
        assert len(loop.iter_args) == len(loop.return_vars) == len(jump.value) == slots
        if core == ir.SectionKind.Cube:
            left, right = loop.iter_args
            initial = function.body.stmts[0]
            assert initial.value is function.params[0] and left.initValue is initial.targets[0]
            previous, next_left, next_right, _ = loop.body.stmts
            assert previous.value is left.iterVar
            assert next_left.value is right.iterVar
            assert next_right.value is previous.targets[0]
            assert jump.value[0] is next_left.targets[0] and jump.value[1] is next_right.targets[0]
        else:
            assert loop.iter_args[0].initValue.value == 0


def _scalar_array_accesses(program, index=None):
    """Check the common allocation and, when specified, the expected element."""
    body = program.get_function("kernel").body
    base, = [
        stmt.targets[0] for stmt in _walk(body)
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call) and stmt.value.name == "local.alloc"
    ]
    accesses = [op for op in _kernel_calls(program) if op.name in ("ptr.load", "ptr.store")]
    for op in accesses:
        address = op.args[0]
        assert address.name == "ptr.index" and address.args[0] is base
        if index is not None:
            assert address.args[1].value == index
    return accesses


@pytest.mark.parametrize("selection", ["fixed", "dynamic_row", "dynamic_column"])
def test_multidimensional_array_keeps_all_writes(selection):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        grid = pl.array((2, 2), type=pl.DT_INT32)
        grid[0][0] = 1
        grid[0][1] = 2
        grid[1][0] = 3
        grid[1][1] = 4
        row = grid[1]
        row[1] = 5
        idx = n % 2
        if selection == "fixed":
            value = grid[1][1]
        elif selection == "dynamic_row":
            value = grid[idx][1]
        else:
            value = row[idx]
        with pl.section_cube():
            pl.system.icache_preload(value)

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Cube,)
    calls = _kernel_calls(programs[ir.SectionKind.Cube])
    assert [op.args[1].value for op in calls if op.name == "ptr.store"] == [1, 2, 3, 4, 5]
    assert sum(op.name == "ptr.load" for op in calls) == 1


def test_repeated_dynamic_row_alias_write_reaches_original_array():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        grid = pl.array((2, 2), type=pl.DT_INT32)
        idx = n % 2
        row = grid[idx]
        row[0] = 1
        row[0] = 2
        row[1] = 3
        with pl.section_vector():
            pl.system.icache_preload(grid[idx][0])

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Vector,)
    calls = _kernel_calls(programs[ir.SectionKind.Vector])
    assert [op.args[1].value for op in calls if op.name == "ptr.store"] == [1, 2, 3]


def test_subarray_alias_write_reaches_next_iteration_and_loop_exit():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(n: pl.DT_INT64):
        grid = pl.array((2, 2), type=pl.DT_INT64)
        grid[0][1] = 2
        grid[1][1] = 0
        row = grid[1]
        for i in pl.range(n):
            old = grid[1][1]
            row[1] = 1 - old
        with pl.section_cube():
            pl.system.icache_preload(grid[1][1])

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Cube,)
    calls = _kernel_calls(programs[ir.SectionKind.Cube])
    ops = [op for op in calls if op.name in ("ptr.store", "ptr.load")]
    assert [op.name for op in ops] == ["ptr.store", "ptr.store", "ptr.load", "ptr.store", "ptr.load"]
    assert [op.args[1].value for op in ops[:2]] == [2, 0]


def test_array_copy_only_activates_the_core_using_the_snapshot():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        data = pl.array(2, type=pl.DT_INT32)
        data[0] = 1
        data[1] = 2
        copied = pl.copy(data)
        event = copied[0]
        pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=event)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=event)

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Cube,)
    calls = _kernel_calls(programs[ir.SectionKind.Cube])
    assert [op.name for op in calls] == [
        "local.alloc", "local.alloc", "ptr.store", "ptr.store", "ptr.copy", "ptr.load",
        "system.sync_src_dyn", "system.sync_dst_dyn",
    ]
    dst, src = calls[4].args
    assert dst is not src and calls[5].args[0].args[0] is dst
    assert all(store.args[0].args[0] is src for store in calls[2:4])


def test_array_copy_preserves_source_and_destination_write_order():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        data = pl.array(2, type=pl.DT_INT32)
        data[0] = 1
        data[1] = 2
        copied = pl.copy(data)
        data[1] = 4
        copied[0] = 3
        with pl.section_cube():
            pl.system.icache_preload(copied[1])
        with pl.section_vector():
            pl.system.icache_preload(copied[0])
            pl.system.icache_preload(data[1])

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == CORES
    for core in CORES:
        calls = _kernel_calls(programs[core])
        writes = [op for op in calls if op.name in ("ptr.store", "ptr.copy")]
        assert [op.name for op in writes] == ["ptr.store", "ptr.store", "ptr.copy", "ptr.store", "ptr.store"]
        dst, src = writes[2].args
        assert dst is not src
        stores = [op for op in writes if op.name == "ptr.store"]
        assert [op.args[1].value for op in stores] == [1, 2, 4, 3]
        assert all(op.args[0].args[0] is src for op in stores[:3])
        assert stores[3].args[0].args[0] is dst


@pytest.mark.parametrize("conditional", [False, True])
def test_subarray_copy_keeps_all_writes_and_its_branch(conditional):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(enabled: pl.DT_BOOL):
        grid = pl.array((3, 2), type=pl.DT_INT32)
        grid[0][0] = 1
        grid[1][0] = 2
        grid[1][1] = 3
        grid[2][0] = 4
        if conditional:
            if enabled:
                grid[0] = grid[1]
        else:
            grid[0] = grid[1]
        with pl.section_cube():
            pl.system.icache_preload(grid[0][0])

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Cube,)
    calls = _kernel_calls(programs[ir.SectionKind.Cube])
    assert [op.args[1].value for op in calls if op.name == "ptr.store"] == [1, 2, 3, 4]
    copy, = [op for op in calls if op.name == "ptr.copy"]
    body = programs[ir.SectionKind.Cube].get_function("kernel").body
    branches = [stmt for stmt in body.stmts if isinstance(stmt, ir.IfStmt)]
    assert len(branches) == int(conditional)
    scope = branches[0].then_body if conditional else body
    assert any(isinstance(stmt, ir.AssignStmt) and stmt.value is copy for stmt in scope.stmts)


@pl.struct
class AutoCVArrayRecord:
    tag: pl.DT_INT64
    flags: pl.Array[2, pl.DT_INT64]


def test_struct_copy_keeps_writes_to_scalar_and_array_fields():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        record = AutoCVArrayRecord(tag=1, flags=[2, 3])
        copied = pl.copy(record)
        copied.tag = 4
        copied.flags[0] = 5
        with pl.section_cube():
            pl.system.icache_preload(copied.flags[1])
        with pl.section_vector():
            pl.system.icache_preload(copied.tag)
            pl.system.icache_preload(copied.flags[0])

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == CORES
    for core in CORES:
        calls = _kernel_calls(programs[core])
        assert [op.args[1].value for op in calls if op.name == "ptr.store"] == [1, 2, 3, 4, 5]
        assert sum(op.name == "ptr.copy" for op in calls) == 1
        assert sum(op.name == "ptr.load" for op in calls) == (1 if core == ir.SectionKind.Cube else 2)


@pytest.mark.parametrize("kind", ["array", "struct", "guard"])
def test_cube_rejects_vector_dependency_of_another_member(kind):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        tile = pl.make_tile(pl.TileType(shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=0)
        v = pl.getval(tile, 0)
        if kind == "struct":
            pair = AutoCVCopyPair(a=1, b=v)
            value = pair.a
        else:
            data = pl.array(2, type=pl.DT_INT64)
            data[0] = 1
            if kind == "guard":
                if v > 0:
                    data[1] = 2
            else:
                data[1] = v
            value = data[0]
        with pl.section_cube():
            pl.system.icache_preload(value)

    with pytest.raises(InvalidOperation, match="cannot execute on Cube.*Vector"):
        _parse_programs(kernel)


def test_separate_arrays_keep_vector_only_write_off_cube():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        tile = pl.make_tile(pl.TileType(shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=0)
        left = pl.array(2, type=pl.DT_INT64)
        right = pl.array(2, type=pl.DT_INT64)
        left[0] = 1
        right[0] = 2
        right[1] = pl.getval(tile, 0)
        with pl.section_cube():
            pl.system.icache_preload(left[0])
        with pl.section_vector():
            pl.system.icache_preload(right[0])

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == CORES
    for core in CORES:
        calls = _kernel_calls(programs[core])
        assert sum(op.name == "local.alloc" for op in calls) == 1
        stores = [op for op in calls if op.name == "ptr.store"]
        if core == ir.SectionKind.Cube:
            assert len(stores) == 1 and stores[0].args[1].value == 1
            assert all(op.name != "block.getval" for op in calls)
        else:
            assert len(stores) == 2 and stores[0].args[1].value == 2
            assert any(op.name == "block.getval" for op in calls)


@pytest.mark.parametrize("buffered", [False, True])
def test_channel_copy_only_activates_vector(buffered, tmp_path):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(win: pld.Window):
        ch = pld.channel(win, 64, index=1)
        if buffered:
            buffer = pld.BufferChannel()
            buffer.init(ch, 512, 512)
            copied = pl.copy(buffer)
            copied.nop()
        else:
            copied = pl.copy(ch)
            copied.lock()
            copied.unlock()

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    assert tuple(prepared.programs) == (ir.SectionKind.Vector,)
    calls = [op.name for op in _kernel_calls(prepared.programs[ir.SectionKind.Vector])]
    init, use = ("buffer_channel.init", "buffer_channel.nop") if buffered else ("channel.init", "channel.lock")
    assert calls.index(init) < calls.index("ptr.copy") < calls.index(use)
    assert not jit._codegen(prepared).has_cube


def test_set_validshape_keeps_the_original_group_index():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(src: pl.Tensor[[32, 32], pl.DT_FP32]):
        tt = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        group = pl.make_tile_group(type=tt, addrs=0, depth=2)
        selected = group[1]
        pl.set_validshape(selected, [16, 32])
        dst = group[0]
        pl.load(dst, src, [0, 0])

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Vector,)
    dump = str(programs[ir.SectionKind.Vector])
    assert re.search(r"%selected_0 = getitem\(\S+, 1\)", dump)
    assert re.search(r"%dst_0 = getitem\(\S+, 0\)", dump)
    assert dump.count("block.set_validshape(") == 1
    assert dump.index("block.set_validshape(%selected_0, 16, 32)") < dump.index("block.load(%dst_0,")


@pytest.mark.parametrize("dynamic", [True, False])
def test_set_validshape_on_tuple_when_loading_the_first_tile_directly(dynamic):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(src: pl.Tensor[[32, 32], pl.DT_FP32], index: pl.DT_INT64):
        tt = pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        a = pl.make_tile(tt, addr=0)
        b = pl.make_tile(tt, addr=4096)
        tiles = (a, b)
        if dynamic:
            pl.set_validshape(tiles[index], [16, 32])
        else:
            pl.set_validshape(tiles[1], [16, 32])
        pl.load(a, src, [0, 0])

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Vector,)
    dump = str(programs[ir.SectionKind.Vector])
    assert "block.load(%a_0," in dump
    if dynamic:
        assert "getitem(%tiles_0, %index_0)" in dump
        assert dump.count("block.set_validshape(") == 1
        assert dump.index("block.set_validshape(") < dump.index("block.load(")
    else:
        # The parser folds tiles[1] to b, so the write belongs only to the unused descriptor.
        assert "block.set_validshape(" not in dump
        assert dump.count("block.make_mutex_tile(") == 1


@pytest.mark.parametrize(
    "space",
    [pl.MemorySpace.Vec, pl.MemorySpace.Mat, pl.MemorySpace.Left, pl.MemorySpace.Right, pl.MemorySpace.Acc],
    ids=["vec", "mat", "left", "right", "acc"],
)
def test_fixed_selection_preserves_tile_group_on_consuming_cores(space):
    dtype = pl.DT_FP32 if space == pl.MemorySpace.Acc else pl.DT_FP16
    layout = pl.ZN if space == pl.MemorySpace.Right else pl.NZ
    shared = space in (pl.MemorySpace.Vec, pl.MemorySpace.Mat)

    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        tt = pl.TileType(shape=[32, 32], dtype=dtype, target_memory=space, layout=layout)
        group = pl.make_tile_group(type=tt, addrs=0, depth=2)
        group.next()
        with pl.section_cube():
            pl.set_validshape(group[0], [8, 32])
        with pl.section_vector():
            if shared:
                pl.set_validshape(group[0], [16, 32])
            else:
                pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == CORES
    for core, rows in ((ir.SectionKind.Cube, 8), (ir.SectionKind.Vector, 16)):
        if core == ir.SectionKind.Vector and not shared:
            assert [op.name for op in _kernel_calls(programs[core])] == ["system.sync_all"]
            continue
        dump = str(programs[core])
        assert dump.count("block.make_mutex_tile(") == 2
        assert "%group_0 = tuple(" in dump
        assert dump.count("struct.create(") == dump.count("struct.set(") == 1
        assert "getitem(%_tg_group_tiles_0, 0)" in dump
        updates = [op for op in _kernel_calls(programs[core]) if op.name == "block.set_validshape"]
        assert [[arg.value for arg in op.args[1:]] for op in updates] == [[rows, 32]]


def test_mat_group_current_follows_moves_on_both_cores(tmp_path):
    @pl.jit(auto_cv=True, auto_mutex=True)
    def kernel():
        vec = pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec, layout=pl.NZ)
        mat = pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ)
        left = pl.TileType(shape=[32, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ)
        src = pl.make_tile(vec, addr=0)
        group = pl.make_tile_group(type=mat, addrs=0, depth=2, mutex_ids="auto")
        dst = pl.make_tile(left, addr=0)
        group.next()
        pl.move(group.current(), src)
        pl.move(dst, group.current())

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    assert tuple(prepared.programs) == CORES
    for core, program in prepared.programs.items():
        dump = str(program)
        assert "%group_0 = tuple(" in dump
        assert dump.count("struct.create(") == dump.count("struct.set(") == 1
        assert dump.index("struct.set(") < dump.index(" mod 2)") < dump.index("block.move(")
        assert dump.count("target_memory=Mat") == 2
        assert dump.count("block.move(") == 1
        assert ("target_memory=Left" in dump) == (core == ir.SectionKind.Cube)
        assert ("target_memory=Vec" in dump) == (core == ir.SectionKind.Vector)
        assert "__pypto_auto_mutex_id_" not in dump
    generated = jit._codegen(prepared)
    assert generated.has_cube and generated.has_vector


@pytest.mark.parametrize("tile_group", [True, False], ids=["tile", "tensor"])
def test_unused_cursor_reset_does_not_activate_vector(tile_group):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(src: pl.Tensor[[2, 4], pl.DT_INT32]):
        if tile_group:
            tt = pl.TileType(shape=[1, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            group = pl.make_tile_group(type=tt, addrs=0, depth=2)
        else:
            group = pl.make_tensor_group(src, [4], depth=2)
        group.cursor.cursor = 0
        pl.system.bar_m()

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Cube,)
    assert [op.name for op in _kernel_calls(programs[ir.SectionKind.Cube])] == ["system.bar_m"]


@pytest.mark.parametrize("tile_group", [True, False], ids=["tile", "tensor"])
def test_cursor_assignment_and_next_follow_current_in_order(tile_group, tmp_path):
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel(out: pl.Tensor[[2, 4], pl.DT_INT32], start: pl.DT_INT64):
        if tile_group:
            tt = pl.TileType(shape=[1, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
            group = pl.make_tile_group(type=tt, addrs=0, depth=2)
        else:
            group = pl.make_tensor_group(out, [4], depth=2)
        group.cursor.cursor = start
        group.next()
        with pl.section_vector():
            selected = group.current()
            if tile_group:
                pl.exp(selected, selected)
            else:
                selected[0] = 1

    prepared = jit._parse_ir(kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    assert tuple(prepared.programs) == (ir.SectionKind.Vector,)
    program = prepared.programs[ir.SectionKind.Vector]
    writes = [op for op in _kernel_calls(program) if op.name == "struct.set"]
    assert len(writes) == 2
    assert writes[0].args[1].name == "start_0"
    assert isinstance(writes[1].args[1], ir.Add)
    assert writes[0].args[0].name == writes[1].args[0].name
    dump = str(program)
    assert dump.rindex("struct.set(") < dump.index(" mod 2)")
    assert jit._codegen(prepared).has_vector


def test_explicit_cursor_write_survives_without_a_read():
    @pl.jit(auto_cv=True, auto_mutex=False)
    def kernel():
        tt = pl.TileType(shape=[1, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        group = pl.make_tile_group(type=tt, addrs=0, depth=2)
        unused = pl.make_tile_group(type=tt, addrs=256, depth=2)
        unused.cursor.cursor = 1
        with pl.section_vector():
            group.cursor.cursor = 0

    programs, _, _ = _parse_programs(kernel)
    assert tuple(programs) == (ir.SectionKind.Vector,)
    calls = _kernel_calls(programs[ir.SectionKind.Vector])
    assert sum(op.name == "struct.create" for op in calls) == 1
    assert [op.args[1].value for op in calls if op.name == "struct.set"] == [0]
