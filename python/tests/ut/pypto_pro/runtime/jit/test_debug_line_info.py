# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
"""Native // line generation and real bisheng diagnostics, without device execution."""

import importlib
import inspect
from pathlib import Path
import re
import shutil

from pypto_pro import ir
from pypto_pro._errors import RuntimeFailure
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
from pypto_pro.runtime.platform import NpuArch
import pytest

from pypto.pypto_impl.codegen import CCECodegen

jit = importlib.import_module("pypto_pro.runtime.jit")


def helper_barrier():
    pl.system.bar_all()


@pl.jit(auto_mutex=False)
def control_kernel(count: pl.DT_INT32):
    with pl.section_cube():
        helper_barrier()
    with pl.section_vector():
        for i in pl.range(count):
            if i > 0:
                helper_barrier()
            else:
                pl.system.bar_all()


@pl.vector_function(mode="simd")
def copy_vf(dst, src):
    mask = vf.update_mask(16, dtype=pl.DT_FP32)
    value = vf.load_align(src, 0)
    vf.store_align(dst, value, mask, 0)


@pl.jit(auto_mutex=False)
def vf_kernel():
    with pl.section_vector():
        tt = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
        src = pl.make_tile(tt, addr=0)
        dst = pl.make_tile(tt, addr=0x1000)
        copy_vf(dst, src)


@pl.jit(mode="simt", max_threads=32)
def simt_kernel(out: pl.Tensor[[32], pl.DT_FP32]):
    index = pl.simt.thread_idx().x
    out[index] = 1.0


@pl.jit(auto_mutex=False)
def pmu_kernel():
    with pl.section_vector():
        pl.mark_stamp(pl.PipeType.S, 7)


@pl.pipeline.stage
def cube_stage(i):
    pl.system.bar_all()


@pl.pipeline.stage
def vector_stage(i):
    pl.system.bar_all()


@pl.jit(auto_mutex=False, pipeline=pl.pipeline.PipelineConfig(preload=0))
def pipeline_kernel():
    for i in pl.range(0, 2):
        with pl.section_cube():
            cube_stage(i)
        with pl.section_vector():
            vector_stage(i)


def compile_body():
    with pl.section_vector():
        pl.system.bar_all()


def _generate(kernel, tmp_path, *, debug_line_info=True, arch=NpuArch.DAV_3510):
    prepared = jit._parse_ir(kernel, arch, build_dir=str(tmp_path))
    return prepared.programs.values(), jit._codegen(prepared, debug_line_info=debug_line_info)


def _normalize_paths(source, tmp_path):
    return source.replace(str(tmp_path), "<build>").replace(str(Path(__file__).parent), "<tests>")


@pytest.mark.parametrize(
    "kernel",
    [control_kernel, vf_kernel, simt_kernel, pmu_kernel, pipeline_kernel],
    ids=["control", "vf", "simt", "pmu", "pipeline"],
)
def test_codegen_locations(kernel, tmp_path, assert_ir_and_cce):
    programs, generated = _generate(kernel, tmp_path)
    assert_ir_and_cce(programs, _normalize_paths(generated.content, tmp_path))
    if kernel is pipeline_kernel:
        assert f'"{tmp_path}/pipeline_generated.py"' in generated.content


def test_offline_codegen_preserves_source(tmp_path, assert_ir_and_cce):
    prepared = jit._parse_ir(control_kernel, NpuArch.DAV_3510, build_dir=str(tmp_path))
    default = jit._codegen(prepared)
    _, disabled = _generate(control_kernel, tmp_path, debug_line_info=False)
    assert_ir_and_cce(prepared.programs.values(), default.content)
    assert disabled.content == default.content
    assert "// line" not in default.content


def test_native_codegen_unknown_span_and_reuse(assert_ir_and_cce):
    known = ir.Span("original.py", 23, 1)
    body = ir.SeqStmts([ir.ReturnStmt([], ir.Span.unknown())], known)
    function = ir.Function("unknown_source", [], [], body, known, ir.FunctionType.InCore, True)
    program = ir.Program([function], "probe", known, ir.IRDebugInfo())
    generator = CCECodegen(ir.SectionKind.Vector, debug_line_info=True)
    source = generator.generate_single(program, NpuArch.DAV_3510)
    assert_ir_and_cce([program], source)
    assert generator.generate_single(program, NpuArch.DAV_3510) == source
    assert re.search(r'// line 23 "original.py"\n[^\n]*unknown_source', source)
    assert re.search(r'// line 23 "original.py"\n\s*return;', source)


@pytest.mark.parametrize("value", [0, 1, "false"])
def test_jit_rejects_invalid_debug_line_info(value):
    with pytest.raises(TypeError, match="debug_line_info must be a bool or None"):
        pl.jit(debug_line_info=value)(compile_body)


def test_jit_emits_line_info_and_reuses_compilation(tmp_path, monkeypatch, jit_programs, assert_ir_and_cce):
    monkeypatch.chdir(tmp_path)
    generated = []

    def compile_stub(cg, *args, **kwargs):
        generated.append(cg)
        return "unused.so"

    _stub_compile_and_bind(monkeypatch, compile_stub)
    kernel = pl.jit(compile_body, arch="3510", auto_mutex=False)
    compiled = kernel._ensure_compiled(())
    assert kernel._ensure_compiled(()) is compiled
    assert len(generated) == 1
    cg = generated[0]
    assert "__debug_line_info" not in cg.build_dir
    assert_ir_and_cce(jit_programs, _normalize_paths(cg.content, tmp_path))
    assert Path(cg.build_dir, "kernel.cpp").read_text() == cg.content


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("debug_line_info", [None, False, True])
def test_jit_debug_line_info_option(direct, debug_line_info, tmp_path, monkeypatch, jit_programs, assert_ir_and_cce):
    monkeypatch.chdir(tmp_path)
    generated = []

    def compile_stub(cg, *args, **kwargs):
        generated.append(cg)
        return "unused.so"

    _stub_compile_and_bind(monkeypatch, compile_stub)
    options = dict(arch="3510", auto_mutex=False, debug_line_info=debug_line_info)
    kernel = pl.jit(compile_body, **options) if direct else pl.jit(**options)(compile_body)
    compiled = kernel._ensure_compiled(())
    assert kernel._ensure_compiled(()) is compiled
    assert len(generated) == 1
    cg = generated[0]
    assert_ir_and_cce(jit_programs, _normalize_paths(cg.content, tmp_path))
    assert ("// line" in cg.content) is (debug_line_info is not False)
    assert Path(cg.build_dir, "kernel.cpp").read_text() == cg.content


@pytest.mark.parametrize(
    "span",
    [ir.Span.unknown(), ir.Span("invalid.py", 0, 1), ir.Span("invalid.py", 8, 0)],
    ids=["unknown", "zero-line", "invalid-column"],
)
def test_bisheng_reports_invalid_node_at_line_zero(span, tmp_path, caplog, assert_ir_and_cce):
    if shutil.which("bisheng") is None:
        pytest.skip("bisheng is required for compiler diagnostic integration")
    known = ir.Span("original.py", 23, 1)
    body = ir.SeqStmts([ir.ReturnStmt([], span)], span)
    function = ir.Function("invalid_source", [], [], body, known, ir.FunctionType.Opaque, True)
    program = ir.Program([function], "probe", known, ir.IRDebugInfo())
    prepared = jit._PreparedTargetPrograms(
        programs={ir.SectionKind.Vector: program},
        build_dir=str(tmp_path),
        declared_directions={},
        required_dynamic_ub_size=0,
        arch=NpuArch.DAV_3510,
        source_file="original.py",
        sanitizer=False,
    )
    generated = jit._codegen(prepared, debug_line_info=True)
    assert_ir_and_cce([program], generated.content)
    Path(generated.build_dir, "kernel.cpp").write_text(generated.content.replace("return;", "pypto_missing_symbol();"))
    target = jit.get_jit_compile_config().resolve_kernel_target(NpuArch.DAV_3510, has_cube=False, has_vector=True)
    assert jit._build_jit_so(generated, NpuArch.DAV_3510, False, 60, target=target) is None
    assert re.search(r"kernel\.cpp:\d+:\d+: error:.*pypto_missing_symbol", caplog.text)
    assert "note: DSL source: <unknown>:0" in caplog.text


@pytest.mark.parametrize("failure", ["direct", "template"])
@pytest.mark.parametrize("debug_line_info", [False, True])
def test_real_bisheng_reports_source_locations(failure, debug_line_info, tmp_path, monkeypatch, caplog):
    if shutil.which("bisheng") is None:
        pytest.skip("bisheng is required for compiler diagnostic integration")
    monkeypatch.chdir(tmp_path)
    compile_so = jit._build_jit_so

    def inject_failure(cg, *args, **kwargs):
        source = cg.content
        if failure == "template":
            Path(cg.build_dir, "failure.hpp").write_text(
                'template<int N> __aicore__ inline void debug_line_failure() {\n'
                '    static_assert(N == 0, "debug line info template probe");\n}\n'
            )
            source = '#include "failure.hpp"\n' + source.replace(
                "pipe_barrier(PIPE_ALL);",
                "debug_line_failure<1>();",
            )
        else:
            source = source.replace("pipe_barrier(PIPE_ALL);", "pypto_missing_symbol();")
        Path(cg.build_dir, "kernel.cpp").write_text(source)
        return compile_so(cg, *args, **kwargs)

    monkeypatch.setattr(jit, "_build_jit_so", inject_failure)
    kernel = pl.jit(
        compile_body, arch="3510", auto_mutex=False, compile_timeout=60, debug_line_info=debug_line_info
    )
    with pytest.raises(RuntimeFailure, match="Failed to compile kernel"):
        kernel._ensure_compiled(())
    source_lines, first_line = inspect.getsourcelines(compile_body)
    line = first_line + next(i for i, text in enumerate(source_lines) if "pl.system.bar_all()" in text)
    location = f"note: DSL source: {inspect.getsourcefile(compile_body)}:{line} "
    if failure == "template":
        assert "debug line info template probe" in caplog.text
        assert "requested here" in caplog.text
        assert re.search(r"kernel\.cpp:\d+:\d+: note:", caplog.text)
        assert re.search(r"failure\.hpp:\d+:\d+: error:", caplog.text)
    else:
        assert "pypto_missing_symbol" in caplog.text
        assert re.search(r"kernel\.cpp:\d+:\d+: error:", caplog.text)
    assert (location in caplog.text) is debug_line_info
    if debug_line_info:
        assert "    pl.system.bar_all()" in caplog.text
    assert not kernel._compiled_by_signature


@pytest.mark.parametrize(
    "kernel",
    [control_kernel, vf_kernel, simt_kernel, pmu_kernel, pipeline_kernel],
    ids=["control", "vf", "simt", "pmu", "pipeline"],
)
def test_debug_sources_compile_with_bisheng(kernel, tmp_path):
    if shutil.which("bisheng") is None:
        pytest.skip("bisheng is required for compiler integration")
    _, generated = _generate(kernel, tmp_path)
    target = jit.get_jit_compile_config().resolve_kernel_target(
        NpuArch.DAV_3510,
        has_cube=generated.has_cube,
        has_vector=generated.has_vector,
    )
    library = jit._build_jit_so(generated, NpuArch.DAV_3510, False, 60, target=target)
    assert library is not None
    assert Path(library).is_file()


@pytest.mark.parametrize("debug_line_info", [False, True])
@pytest.mark.parametrize("uses_cross_sync", [False, True])
def test_cross_sync_detection_distinguishes_dsl_filename_from_call(debug_line_info, uses_cross_sync):
    @pl.jit(auto_mutex=False)
    def kernel():
        with pl.section_vector():
            if uses_cross_sync:
                pl.system.set_cross_core(pipe=pl.PipeType.S, event_id=3)
            else:
                pl.system.bar_all()

    source_info = jit.extract_func_source_info(kernel._func)
    source_info._source_file = "/tmp/set_intra_block.py"
    programs, directions, dynamic_ub_size = jit._parse_target_programs(kernel, source_info)
    assert set(programs) == {ir.SectionKind.Vector}
    vector = jit._codegen_target_cce(
        programs[ir.SectionKind.Vector],
        NpuArch.DAV_3510,
        "",
        target=ir.SectionKind.Vector,
        required_dynamic_ub_size=dynamic_ub_size,
        debug_line_info=debug_line_info,
    )
    assert vector.bisheng_cross_sync is uses_cross_sync


def aicpu_body(out: pl.Tensor[[1], pl.DT_INT32]):
    pl.setval(out, 0, 1)


@pytest.mark.parametrize(
    "options",
    [{}, {"debug_line_info": None}, {"debug_line_info": False}, {"debug_line_info": True}],
    ids=["default", "auto", "disabled", "enabled"],
)
def test_aicpu_jit_line_info_and_reuses_compilation(options, tmp_path, monkeypatch, jit_programs, assert_ir_and_cce):
    if shutil.which("bisheng") is None:
        pytest.skip("bisheng is required for AICPU compiler integration")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ASCEND_WORK_PATH", str(tmp_path))
    kernel = pl.jit(aicpu_body, mode="aicpu_kernel", arch="3510", compile_timeout=60, **options)
    compiled = kernel._ensure_compiled((None,))
    assert kernel._ensure_compiled((None,)) is compiled
    assert Path(compiled.lib_path).is_file()
    source = next(Path(compiled.build_dir).glob("*/aicpu_body_aicpu.cpp")).read_text()
    assert_ir_and_cce(jit_programs, _normalize_paths(source, tmp_path))
    assert ("// line" in source) is (options.get("debug_line_info") is not False)


def test_aicpu_offline_codegen_preserves_source(assert_ir_and_cce):
    from pypto_pro.runtime.aicpu_compile import generate_aicpu_bare_body
    from pypto_pro.runtime.kernel import parse_target_program

    kernel = pl.jit(aicpu_body, mode="aicpu_kernel")
    program = parse_target_program(kernel, ir.SectionKind.Aicpu).program
    default = generate_aicpu_bare_body(program, NpuArch.DAV_3510, "aicpu_body")
    disabled = generate_aicpu_bare_body(program, NpuArch.DAV_3510, "aicpu_body", debug_line_info=False)
    assert_ir_and_cce([program], default)
    assert default == disabled
    assert "// line" not in default


@pytest.mark.parametrize("debug_line_info", [False, True])
@pytest.mark.parametrize("failure", ["direct", "template"])
def test_real_aicpu_bisheng_reports_source_locations(debug_line_info, failure, tmp_path, monkeypatch):
    from pypto_pro.runtime import aicpu_compile

    if shutil.which("bisheng") is None:
        pytest.skip("bisheng is required for AICPU compiler diagnostic integration")
    monkeypatch.chdir(tmp_path)
    compile_so = aicpu_compile.build_aicpu_jit_so
    source_paths = []

    def inject_failure(out_dir, op_name, cpp_path, host_path, so_path, arch, timeout):
        source = cpp_path.read_text()
        if failure == "template":
            cpp_path.with_name("failure.hpp").write_text(
                'template<int N> inline int debug_line_failure() {\n'
                '    static_assert(N == 0, "debug line info template probe");\n    return N;\n}\n'
            )
            source = '#include "failure.hpp"\n' + source.replace("((int32_t)1)", "debug_line_failure<1>()")
        else:
            source = source.replace("((int32_t)1)", "pypto_missing_symbol()")
        cpp_path.write_text(source)
        source_paths.append(cpp_path)
        return compile_so(out_dir, op_name, cpp_path, host_path, so_path, arch, timeout)

    monkeypatch.setattr(aicpu_compile, "build_aicpu_jit_so", inject_failure)
    kernel = pl.jit(
        aicpu_body, mode="aicpu_kernel", arch="3510", compile_timeout=60, debug_line_info=debug_line_info
    )
    with pytest.raises(RuntimeFailure, match="AICPU kernel compile failed") as exc_info:
        kernel._ensure_compiled((None,))
    if debug_line_info:
        source_lines, first_line = inspect.getsourcelines(aicpu_body)
        line = first_line + next(i for i, text in enumerate(source_lines) if "pl.setval" in text)
        location = f"note: DSL source: {inspect.getsourcefile(aicpu_body)}:{line} "
        assert location in str(exc_info.value)
        assert "    pl.setval(out, 0, 1)" in str(exc_info.value)
    else:
        assert "note: DSL source:" not in str(exc_info.value)
    level = "note" if failure == "template" else "error"
    assert re.search(re.escape(str(source_paths[0])) + rf":\d+:\d+: {level}:", str(exc_info.value))
    message = "debug line info template probe" if failure == "template" else "pypto_missing_symbol"
    assert message in str(exc_info.value)
    assert not kernel._compiled_by_signature


def test_pmu_reemission_preserves_source_location(tmp_path, monkeypatch, caplog):
    if shutil.which("bisheng") is None:
        pytest.skip("bisheng is required for compiler diagnostic integration")
    monkeypatch.chdir(tmp_path)
    compile_so = jit._build_jit_so

    def inject_failure(cg, *args, **kwargs):
        source = cg.content.replace("bisheng::cce::mark_stamp<PIPE_S, 7>();", "pypto_missing_symbol();")
        Path(cg.build_dir, "kernel.cpp").write_text(source)
        return compile_so(cg, *args, **kwargs)

    monkeypatch.setattr(jit, "_build_jit_so", inject_failure)
    kernel = pl.jit(pmu_kernel._func, arch="3510", auto_mutex=False, compile_timeout=60)
    with pytest.raises(RuntimeFailure, match="Failed to compile kernel"):
        kernel._ensure_compiled(())
    lines, first_line = inspect.getsourcelines(pmu_kernel._func)
    line = first_line + next(i for i, text in enumerate(lines) if "pl.mark_stamp" in text)
    assert f"note: DSL source: {__file__}:{line} " in caplog.text
    assert re.search(r"kernel\.cpp:\d+:\d+: error:", caplog.text)


def test_a6_simt_debug_source_compiles(tmp_path, assert_ir_and_cce):
    arch = NpuArch.DAV_9201
    programs, generated = _generate(simt_kernel, tmp_path, arch=arch)
    assert_ir_and_cce(programs, _normalize_paths(generated.content, tmp_path), case="test_codegen_locations[simt]")
    if shutil.which("bisheng") is None:
        pytest.skip("bisheng is required for compiler integration")
    target = jit.get_jit_compile_config().resolve_kernel_target(arch, has_cube=False, has_vector=True)
    library = jit._build_jit_so(generated, arch, False, 60, target=target)
    assert library is not None
    assert Path(library).is_file()


@pytest.fixture
def jit_programs(monkeypatch):
    """Capture the inputs of the actual JIT compilation, including AICPU."""
    from pypto_pro.runtime import aicpu_compile

    programs = []

    def capture(generate):
        def wrapped(program, *args, **kwargs):
            programs.append(program)
            return generate(program, *args, **kwargs)

        return wrapped

    monkeypatch.setattr(jit, "_codegen_target_cce", capture(jit._codegen_target_cce))
    monkeypatch.setattr(aicpu_compile, "generate_aicpu_bare_body", capture(aicpu_compile.generate_aicpu_bare_body))
    return programs


# Keep helpers below the kernels whose source lines are checked against golden files.
def _stub_compile_and_bind(monkeypatch, compile_stub):
    from unittest.mock import Mock

    monkeypatch.setattr(jit, "_build_jit_so", compile_stub)
    monkeypatch.setattr(jit, "_build_launch_entry", Mock())
