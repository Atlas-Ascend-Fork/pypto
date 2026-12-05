"""Exception dump schema: dtype encoding, kind-dependent codes, and launch-state keys.

These checks pin the contract between the Python schema builder and the two C++
consumers of ``dataType``: ``AppendScalarJson`` (switches on aclDataType) and
libascend_dump (reads its own DT_* codes). They also cover the per-launch state
keying that keeps concurrent launches of one kernel from overwriting each other.
"""

import importlib
import json
import logging
from pathlib import Path
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

_REPRO_SCRIPTS = Path(__file__).resolve().parents[5] / "tools" / "scripts"
sys.path.insert(0, str(_REPRO_SCRIPTS))

from pypto_pro.ir import DataType  # noqa: E402
from pypto_pro.runtime import exception_dump as dump  # noqa: E402
from pypto_pro.runtime.jit import ParamKind  # noqa: E402

_JIT = importlib.import_module("pypto_pro.runtime.jit")


# Dump DT_* codes, confirmed by on-board dumps (every entry below was observed).
ON_BOARD_DT_CODES = {
    "fp32": 1, "fp16": 2, "int8": 3, "uint8": 4,
    "uint16": 6, "int64": 8, "uint32": 9, "bfloat16": 27,
    "fp8e5m2": 34, "fp8e4m3fn": 35, "fp8e8m0": 36,
    "fp4e1m2": 40, "hf4": 41,
}


@pytest.mark.parametrize("dtype_name,code", sorted(ON_BOARD_DT_CODES.items(), key=lambda kv: kv[1]))
def test_dump_dtype_codes_match_on_board_observations(dtype_name, code):
    assert dump._PL_DTYPE_TO_DUMP_DTYPE[dtype_name] == code


def test_dump_codes_differ_from_acl_codes():
    """The whole defect was passing aclDataType where DT_* was expected."""
    assert dump._PL_DTYPE_TO_ACL_DTYPE[str(DataType.HF8)] == 34
    assert dump._PL_DTYPE_TO_DUMP_DTYPE[str(DataType.HF8)] == 33
    assert dump._PL_DTYPE_TO_ACL_DTYPE[str(DataType.FP16)] == 1
    assert dump._PL_DTYPE_TO_DUMP_DTYPE[str(DataType.FP16)] == 2


def test_dump_codes_are_unique_and_cover_every_acl_entry():
    codes = list(dump._PL_DTYPE_TO_DUMP_DTYPE.values())
    assert len(codes) == len(set(codes)), "two dtypes must not share one dump code"
    assert set(dump._PL_DTYPE_TO_ACL_DTYPE) <= set(dump._PL_DTYPE_TO_DUMP_DTYPE)
    assert str(DataType.FP64) in dump._PL_DTYPE_TO_DUMP_DTYPE
    assert str(DataType.INT4) in dump._PL_DTYPE_TO_DUMP_DTYPE


def _spec(name, kind, dtype, direction=None, shape=None):
    spec = MagicMock()
    spec.name = name
    spec.kind = kind
    spec.dtype = dtype
    spec.shape = shape or []
    spec.direction = direction
    return spec


def _compiled(specs, tmp_path, build_dir=None):
    compiled = MagicMock()
    compiled.kernel_name = "k"
    compiled.build_dir = str(build_dir or tmp_path)
    compiled.param_specs = specs
    compiled.debug_cmd = ""
    compiled.needs_print_debug = False
    compiled.target = "vec"
    compiled.lib_path = None
    compiled.sk_cap = 0
    return compiled


def _capture_registration(monkeypatch, supported=True):
    calls = {}

    class Lib:
        def pro_register_dump_schema(self, *args):
            calls["args"] = args
            return 0

    lib = Lib()
    monkeypatch.setattr(dump, "_ensure_lib", lambda: lib)
    monkeypatch.setattr(dump, "register_callback", lambda: True)
    monkeypatch.setattr(dump, "_active_dump_schemas", {})
    return calls


def test_scalar_keeps_acl_code_while_tensor_uses_dump_code(monkeypatch, tmp_path):
    """Scalars are serialised by an aclDataType switch; tensors go to libascend_dump."""
    specs = [
        _spec("a", ParamKind.TENSOR, DataType.FP16, direction=types.SimpleNamespace(value=0), shape=[4, 4]),
        _spec("s", ParamKind.SCALAR, DataType.FP32),
    ]
    calls = _capture_registration(monkeypatch)
    compiled = _compiled(specs, tmp_path)
    monkeypatch.setattr(_JIT, "_collect_dyn_vars", lambda specs: [])
    dump.prepare_dump_schema(compiled)
    data_types = list(calls["args"][4])
    assert data_types == [dump._PL_DTYPE_TO_DUMP_DTYPE[str(DataType.FP16)],
                          dump._PL_DTYPE_TO_ACL_DTYPE[str(DataType.FP32)]]


def test_unsupported_dtype_disables_once_with_warning(monkeypatch, tmp_path, caplog):
    specs = [_spec("a", ParamKind.TENSOR, DataType.UINT4, direction=types.SimpleNamespace(value=0), shape=[4])]
    _capture_registration(monkeypatch)
    compiled = _compiled(specs, tmp_path)
    monkeypatch.setattr(_JIT, "_collect_dyn_vars", lambda specs: [])
    monkeypatch.setattr(dump, "_unsupported_dump_dtype_reported", set())
    with caplog.at_level(logging.WARNING):
        assert dump.prepare_dump_schema(compiled) is None
        assert dump.prepare_dump_schema(compiled) is None
    warnings = [r for r in caplog.records if "no dump encoding" in r.getMessage()]
    assert len(warnings) == 1, "the same unsupported dtype must be reported once per kernel"


def test_sync_writes_state_for_each_stream(monkeypatch):
    """Two streams with identical (block_dim, sizes) must both reach the FFI layer."""
    compiled = MagicMock()
    compiled.kernel_name = "k"
    monkeypatch.setattr(dump, "_active_dump_schemas", {"k": (compiled, None)})
    monkeypatch.setattr(dump, "_launch_state_cache", {})
    written = []

    def fake_set(compiled_, device_id, stream_handle, block_dim, sizes):
        written.append((device_id, stream_handle, block_dim, sizes))

    monkeypatch.setattr(dump, "set_dump_runtime_info", fake_set)
    monkeypatch.setattr(dump, "_stream_key", lambda h: h)
    assert dump.sync_dump_runtime_info(compiled, 0, 11, 4, (8192,))
    assert dump.sync_dump_runtime_info(compiled, 0, 22, 4, (8192,))
    assert dump.sync_dump_runtime_info(compiled, 0, 22, 4, (8192,))
    assert written == [(0, 11, 4, (8192,)), (0, 22, 4, (8192,))]


def test_discard_drops_launch_state_cache(monkeypatch):
    compiled = MagicMock()
    compiled.kernel_name = "k"
    monkeypatch.setattr(dump, "_launch_state_cache", {("k", 0, 1): (4, ()), ("other", 0, 1): (1, ())})
    monkeypatch.setattr(dump, "_active_dump_schemas", {})
    dump.discard_dump_schema(compiled)
    assert dump._launch_state_cache == {("other", 0, 1): (1, ())}


def test_debug_command_carries_directory_placeholder(monkeypatch, tmp_path):
    compiled = _compiled([], tmp_path)
    compiled.kernel_name = "k"
    compiled.build_dir = str(tmp_path)
    (tmp_path / "call_kernel.cpp").write_text("int x;")
    monkeypatch.setenv("ASCEND_HOME_PATH", "/opt/ascend")
    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", "/opt/ascend")
    import shutil
    jit_mod = importlib.import_module("pypto_pro.runtime.jit")
    cfg_mod = importlib.import_module("pypto_pro.runtime.compile_config")
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/bisheng")
    monkeypatch.setattr(jit_mod, "get_current_arch", lambda: "3510")
    cfg = MagicMock()
    cfg.build_bisheng_flags.return_value = []
    cfg.build_llvm_args.return_value = []
    cfg.runtime_link_args.return_value = []
    monkeypatch.setattr(cfg_mod, "get_jit_compile_config", lambda: cfg)
    cmd = dump._build_debug_compile_cmd(compiled)
    assert "__PYPTO_DUMP_DIR__" in cmd
    assert "TILE_FWK_DEVICE_ID" not in cmd


# ---- offline replay tool (9.3.0 tool interface) ---------------------------

def _write_dump(path, header_tensors):
    header = "".join(header_tensors).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(16))
    return path


def _replay_dir(tmp_path, meta, with_own_so=True, with_cpp=True):
    d = tmp_path / "data-dump" / "0"
    d.mkdir(parents=True)
    _write_dump(d / "k.1.0.0.2026", ["type=input; index=0; shape=[2,8]; format=ND; dtype=DT_FLOAT; "
                                     "address=0x1000; size=32 bytes\n"])
    (d / "other_kernel_call_kernel.so").write_bytes(b"\x7fELF other")
    if with_own_so:
        (d / "k_call_kernel.so").write_bytes(b"\x7fELF own")
    if with_cpp:
        (d / "call_kernel.cpp").write_text(
            'extern "C" int64_t call_kernel(uint32_t blockDim, void* stream, uint8_t* a_0, '
            'int64_t __pypto_dyn_a_0, int64_t __pypto_dyn_a_1) { return 0; }')
    (d / "k_launch_args.json").write_text(json.dumps(meta))
    return d


def test_tool_refuses_other_kernel_so(monkeypatch, tmp_path):
    """A missing <kernel>_call_kernel.so must be reported, never replaced by another kernel's."""
    monkeypatch.syspath_prepend(str(_REPRO_SCRIPTS))
    tool = importlib.import_module("debug_aicore_error_pro_repro")
    d = _replay_dir(tmp_path, {"kernel_name": "k", "block_dim": 0, "abi": []}, with_own_so=False)
    monkeypatch.setattr(tool, "parse_args", lambda: SimpleNamespace(p=str(d), d=None, out=str(tmp_path / "o"), t=30))
    with pytest.raises(SystemExit) as exc:
        tool.main()
    assert exc.value.code == 1


def test_tool_replays_recorded_zero_block_dim_and_dyn_slots(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(_REPRO_SCRIPTS))
    tool = importlib.import_module("debug_aicore_error_pro_repro")
    meta = {"kernel_name": "k", "block_dim": 0,
            "abi": [{"name": "a_0", "kind": "ptr", "dtype": "fp16", "addr": 0x1000, "size": 32,
                     "shape": [2, 8], "dynamic_slots": [2, 3]}]}
    d = _replay_dir(tmp_path, meta)
    out = tmp_path / "test_single_op.py"
    tool.codegen_test_script(str(d / "k_call_kernel.so"), "k", str(d / "k.1.0.0.2026"),
                             [tool.TensorInfo(0x1000, 32, "float16", (2, 8), "input", 0)], 0, str(out),
                             block_dim=0, launch_meta=meta, work_dir=str(tmp_path))
    text = out.read_text()
    assert "_block_dim = 0" in text
    assert "_dyn_args = [2, 8]" in text


def test_tool_refuses_unresolvable_dyn_args(monkeypatch, tmp_path):
    """Without dynamic_slots the old tool dropped __pypto_dyn_* silently; now it refuses."""
    monkeypatch.syspath_prepend(str(_REPRO_SCRIPTS))
    tool = importlib.import_module("debug_aicore_error_pro_repro")
    meta = {"kernel_name": "k", "block_dim": 1,
            "abi": [{"name": "a_0", "kind": "ptr", "dtype": "fp16", "addr": 0x1000, "size": 32, "shape": [2, 8]}]}
    d = _replay_dir(tmp_path, meta)
    out = tmp_path / "test_single_op.py"
    with pytest.raises(ValueError, match="could not be resolved"):
        tool.codegen_test_script(str(d / "k_call_kernel.so"), "k", str(d / "k.1.0.0.2026"),
                                 [tool.TensorInfo(0x1000, 32, "float16", (2, 8), "input", 0)], 0, str(out),
                                 block_dim=1, launch_meta=meta, work_dir=str(tmp_path))


def test_reregistering_a_kernel_variant_drops_stale_launch_state_cache(monkeypatch, tmp_path):
    """The native side drops launch states when a same-name schema is re-registered;
    the Python dedup cache must follow, or the next sync skips the write silently."""
    from pypto_pro.runtime.jit import ParamKind
    specs = [_spec("a", ParamKind.TENSOR, DataType.FP16, direction=types.SimpleNamespace(value=0), shape=[4, 4])]
    _capture_registration(monkeypatch)
    monkeypatch.setattr(_JIT, "_collect_dyn_vars", lambda specs: [])
    monkeypatch.setattr(dump, "_unsupported_dump_dtype_reported", set())
    compiled = _compiled(specs, tmp_path)
    monkeypatch.setattr(dump, "_launch_state_cache", {("k", 0, 7): (8, ())})
    assert dump.prepare_dump_schema(compiled) is not None
    assert dump._launch_state_cache == {}, "stale per-launch cache entries must not survive re-registration"
