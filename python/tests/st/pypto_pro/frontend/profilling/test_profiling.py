#!/usr/bin/env python3
# coding: utf-8
# ruff: noqa: E501
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate core type and tensors for eager and captured PyPTO launches."""

from contextlib import suppress
import csv
import ctypes
import glob
import importlib
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import pypto_pro.language as pl
import pytest
import torch
import torch_npu

from pypto import pypto_impl

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"

pytestmark = pytest.mark.skip_jit_discovery(
    reason="Profiler collection and analysis need real launches and run once in the execution phase"
)


def _check_npu():
    try:
        torch.npu.set_device(ST_DEVICE)
        name = torch.npu.get_device_name()
        if pypto_impl.GetNPUArch() not in ("DAV_3510", "DAV_9201"):
            pytest.skip(f"Device {name} is not 3510/9201. Skip.")
        return True
    except RuntimeError as exc:
        pytest.skip(f"NPU unavailable: {exc}")
        return False


def _build_experimental_config():
    experimental_config_cls = getattr(torch_npu.profiler, "_ExperimentalConfig")
    return experimental_config_cls(
        export_type=[torch_npu.profiler.ExportType.Text],
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        data_simplification=False,
        op_attr=True,
    )


def _kernel_rows(output_dir, kernel_name):
    """Check both the PyTorch export and the underlying CANN op summary."""
    for pattern in ("kernel_details.csv", "op_summary_*.csv"):
        # Some toolkit builds analyze profiler output in a background process that
        # may still be running when the context manager exits; the first profiling
        # test in the suite is the most exposed to this cold-start delay.
        files = glob.glob(os.path.join(output_dir, "**", pattern), recursive=True)
        for _ in range(60):
            if files:
                break
            time.sleep(0.5)
            files = glob.glob(os.path.join(output_dir, "**", pattern), recursive=True)
        assert files, f"No {pattern} under {output_dir}"
        matches = []
        for csv_file in files:
            with open(csv_file, "r", encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    if any(kernel_name in row.get(column, "") for column in ("Type", "Name", "OP Type", "Op Name")):
                        matches.append(row)
        assert matches, f"No {kernel_name} record in {files}"
        logging.info("PyPTO %s: %s", pattern, matches)
        yield matches


# =============================================================================
# 被采集的 kernel — 简单 add 操作
# =============================================================================
@pl.jit()
def prof_add_kernel(
    a: pl.Tensor[[64, 64], pl.DT_FP32],
    b: pl.Tensor[[64, 64], pl.DT_FP32],
    out: pl.Tensor[[64, 64], pl.DT_FP32, pl.Output],
):
    tt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    ta = pl.make_tile(tt, addr=0x0000)
    tb = pl.make_tile(tt, addr=0x4000)
    tc = pl.make_tile(tt, addr=0x8000)
    with pl.section_vector():
        pl.load(ta, a, [0, 0])
        pl.load(tb, b, [0, 0])
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
        pl.add(tc, ta, tb)
        pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=1)
        pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=1)
        pl.store(out, tc, [0, 0])


@pl.jit()
def prof_cube_kernel(out: pl.Tensor[[32], pl.DT_INT32, pl.Output]):
    with pl.section_cube():
        out[0] = pl.get_block_num()


@pl.jit()
def prof_mixed_kernel(
    cube: pl.Tensor[[32], pl.DT_INT32, pl.Output],
    vector: pl.Tensor[[64], pl.DT_INT32, pl.Output],
):
    with pl.section_cube():
        cube[0] = pl.get_block_num()
    with pl.section_vector():
        vector[pl.get_block_idx() * 32] = pl.get_subblock_num()


def _case(kind):
    """Reference values also verify which engines and subblocks actually ran."""
    if kind == "vector":
        x = torch.randn(64, 64, device=ST_DEVICE, dtype=torch.float32)
        y = torch.randn_like(x)
        z = torch.zeros_like(x)
        return prof_add_kernel, (x, y, z), (z,), (x + y,), "AI_VECTOR_CORE", "64,64"
    cube = torch.zeros(32, dtype=torch.int32, device=ST_DEVICE)
    expected_cube = torch.zeros_like(cube)
    expected_cube[0] = 1
    if kind == "cube":
        return prof_cube_kernel, (cube,), (cube,), (expected_cube,), "AI_CORE", "32"
    vector = torch.zeros(64, dtype=torch.int32, device=ST_DEVICE)
    expected_vector = torch.zeros_like(vector)
    expected_vector[::32] = 2
    return (
        prof_mixed_kernel, (cube, vector), (cube, vector), (expected_cube, expected_vector), "MIX_AIC", "32;64"
    )


@pytest.mark.soc("950", "960")
@pytest.mark.skip(reason="parallel read/write")
@pytest.mark.parametrize("kind", ["cube", "vector", "mixed"])
@pytest.mark.parametrize("mode", ["graph_before_collection", "eager", "graph"])
def test_profiler_api_outputs(tmp_path, kind, mode):
    """Check exported tensors and core types, including graphs captured before collection."""
    _check_npu()
    output_dir = str(tmp_path / "profiling_output")
    kernel, args, outputs, expected, core_type, output_shapes = _case(kind)
    kernel[1](*args)
    torch.npu.synchronize()
    skip_first = 2 if mode == "graph_before_collection" else 0
    for actual, reference in zip(outputs, expected):
        torch.testing.assert_close(actual, reference)
        actual.zero_()
    torch.npu.synchronize()

    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        with_stack=False,
        record_shapes=False,
        profile_memory=True,
        experimental_config=_build_experimental_config(),
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1, skip_first=skip_first),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(output_dir, analyse_flag=True),
    ) as prof:
        for step in range(skip_first + 1):
            if mode == "eager":
                kernel[1](*args)
            else:
                if step == 0:
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph):
                        kernel[1](*args)
                graph.replay()
            torch.npu.synchronize()
            if step < skip_first:
                for actual in outputs:
                    actual.zero_()
                torch.npu.synchronize()
            prof.step()
    for actual, reference in zip(outputs, expected):
        torch.testing.assert_close(actual, reference)

    output_dtypes = {"vector": "FLOAT", "cube": "INT32", "mixed": "INT32;INT32"}[kind]
    for matches in _kernel_rows(output_dir, kernel.__name__):
        assert len(matches) == 1, matches
        for row in matches:
            assert row.get("Accelerator Core", row.get("Task Type")) == core_type, row
            assert row["Block Num"] == "1", row
            assert row["Mix Block Num"] == ("2" if kind == "mixed" else "0"), row
            assert row["Output Shapes"].strip('"') == output_shapes, row
            assert row["Output Data Types"] == output_dtypes, row
            if kind == "vector":
                assert row["Input Shapes"].strip('"') == "64,64;64,64", row

    trace_files = glob.glob(os.path.join(output_dir, "**", "trace_view.json"), recursive=True)
    if not trace_files:
        trace_files = glob.glob(os.path.join(output_dir, "**", "trace_result.json"), recursive=True)
    for _ in range(20):
        if trace_files:
            break
        time.sleep(0.5)
        trace_files = glob.glob(os.path.join(output_dir, "**", "trace_view.json"), recursive=True)
        if not trace_files:
            trace_files = glob.glob(os.path.join(output_dir, "**", "trace_result.json"), recursive=True)
    assert trace_files, f"No trace_view.json or trace_result.json under {output_dir}"
    for trace_file in trace_files:
        with open(trace_file, "r", encoding="utf-8") as stream:
            trace = json.load(stream)
        events = trace.get("traceEvents", []) if isinstance(trace, dict) else trace
        assert isinstance(events, list) and events, f"No trace events in {trace_file}"
        logging.info("Trace file: %s, events=%d", trace_file, len(events))


def _named_case(name, mode):
    @pl.jit(name=name)
    def prof_named_kernel(out: pl.Tensor[[256], pl.DT_INT32, pl.Output]):
        with pl.section_vector():
            # Separate cores' scalar stores by 512 bytes to avoid cache-line sharing.
            out[pl.get_block_idx() * 128] = 7

    out = torch.zeros(256, dtype=torch.int32, device=ST_DEVICE)
    launch = prof_named_kernel[1]
    library = None
    if mode == "graph_custom_op_core_limits":
        library = torch.library.Library("pypto_pro_profile_names", "FRAGMENT")
        op_name = "run_default" if name is None else "run_alias"
        library.define(f"{op_name}(Tensor(a!) out) -> ()")

        def custom_kernel(output):
            prof_named_kernel(output)

        torch.library.impl(library, op_name, "PrivateUse1")(custom_kernel)
        custom_op = getattr(torch.ops.pypto_pro_profile_names, op_name)

        def launch(output):
            with torch.npu.npugraph_ex.scope.limit_core_num(2, 2):
                custom_op(output)

    expected_output = torch.zeros_like(out)
    expected_output[0] = 7
    if mode == "graph_custom_op_core_limits":
        expected_output[128] = 7
    # Keep the custom-op registration alive until all graph replays finish.
    return launch, out, expected_output, library


_PROFILE_NAMES = [None, "pypto_pro_exact_profile_alias"]
_EXPECTED_NAMES = {"prof_named_kernel", "pypto_pro_exact_profile_alias"}


def _assert_op_names(output_dir):
    files = []
    names = set()
    for _ in range(60):
        files = glob.glob(os.path.join(output_dir, "**", "op_summary_*.csv"), recursive=True)
        names = set()
        for csv_file in files:
            with open(csv_file, encoding="utf-8", newline="") as stream:
                names.update(row.get("Op Name", "") for row in csv.DictReader(stream))
        if _EXPECTED_NAMES <= names:
            break
        time.sleep(0.5)
    assert _EXPECTED_NAMES <= names, f"Expected exact names {_EXPECTED_NAMES}; files={files}, observed={names}"


@pytest.mark.soc("950", "960")
@pytest.mark.parametrize("mode", ["graph_before_collection", "graph_custom_op_core_limits"])
def test_op_summary_exact_name(tmp_path, monkeypatch, mode):
    """Collect default and explicit names together, including graphs captured before collection."""
    _check_npu()
    monkeypatch.setenv("ASCEND_WORK_PATH", str(tmp_path))
    cases = [_named_case(name, mode) for name in _PROFILE_NAMES]
    for launch, out, expected_output, _ in cases:
        launch(out)
        torch.npu.synchronize()
        torch.testing.assert_close(out, expected_output, rtol=0, atol=0)
        out.zero_()
    torch.npu.synchronize()
    output_dir = str(tmp_path / "profiler")
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        experimental_config=_build_experimental_config(),
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1, skip_first=1),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(output_dir, analyse_flag=True),
    ) as prof:
        for step in range(2):
            if step == 0:
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    for launch, out, _, _ in cases:
                        launch(out)
            for _, out, _, _ in cases:
                out.zero_()
            # Finish resetting every output before submitting graph replay.
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            for _, out, expected_output, _ in cases:
                torch.testing.assert_close(out, expected_output, rtol=0, atol=0)
            prof.step()
    _assert_op_names(output_dir)


def _run_msprof_workloads():
    """Collect default and explicit eager operator names in one CLI session."""
    _check_npu()
    for name in _PROFILE_NAMES:
        launch, out, expected, _ = _named_case(name, "eager")
        launch(out)
        torch.npu.synchronize()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    print("All profiling workloads passed")


def _run_msprof(command, environment, log_path, timeout):
    # Files avoid waiting for pipe EOF from descendants after msprof exits.
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        timed_out = False
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            if timed_out or process.poll() is None:
                # subprocess.run only kills msprof itself, leaving its workload alive.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
    output = log_path.read_text(encoding="utf-8", errors="replace")
    if timed_out:
        phase = ("collector shutdown/export" if "All profiling workloads passed" in output
                 else "workload execution")
        pytest.fail(f"msprof timed out after {timeout}s during {phase}; log: {log_path}\n{output[-8000:]}")
    assert process.returncode == 0, f"msprof exited with {process.returncode}; log: {log_path}\n{output[-8000:]}"
    return output


@pytest.mark.soc("950", "960")
@pytest.mark.skipif(shutil.which("msprof") is None, reason="msprof is required for eager profiling")
def test_msprof_eager_names(tmp_path):
    """Check exact eager operator names from a single msprof capture."""
    _check_npu()
    output = tmp_path / "capture"
    environment = {**os.environ, "ASCEND_WORK_PATH": str(tmp_path / "work"), "PARALLEL_COMPILE": "0"}
    command = [shutil.which("msprof"), f"--output={output}", sys.executable, "-u",
               str(Path(__file__).resolve()), "--msprof-workloads"]
    log = _run_msprof(command, environment, tmp_path / "msprof.log", timeout=180)
    assert "All profiling workloads passed" in log, log
    _assert_op_names(str(output))


@pytest.mark.soc("950", "960")
def test_tensor_reports_stop_with_collection(tmp_path, monkeypatch):
    """Count reporting before/during/after collection, including loading a library while profiling."""
    _check_npu()
    monkeypatch.setenv("ASCEND_WORK_PATH", str(tmp_path))
    jit = importlib.import_module("pypto_pro.runtime.jit")
    generate = jit._generate_caller_cpp

    def instrument(*args, **kwargs):
        source = generate(*args, **kwargs)
        assert "aclprofRange" not in source
        source = source.replace(
            "pypto::ReportCaptureTensorInfo(",
            "pyptoTestReports += pyptoProfBegin != 0;\n"
            "        pyptoTestCaches += pyptoCaptureOn;\n"
            "        pypto::ReportCaptureTensorInfo(",
        )
        return (
            "static unsigned pyptoTestReports = 0, pyptoTestCaches = 0;\n"
            'extern "C" unsigned pypto_test_reports(bool live) { return live ? pyptoTestReports : pyptoTestCaches; }\n'
            + source
        )

    monkeypatch.setattr(jit, "_generate_caller_cpp", instrument)

    def make_case(name):
        @pl.jit(name=name)
        def switch_kernel(out: pl.Tensor[[32], pl.DT_INT32, pl.Output]):
            with pl.section_cube():
                out[0] = 3
        return switch_kernel, torch.zeros(32, dtype=torch.int32, device=ST_DEVICE)

    warm = make_case("switch_kernel_loaded_before_collection")
    cold = make_case("switch_kernel_loaded_during_collection")
    expected = torch.zeros(32, dtype=torch.int32, device=ST_DEVICE)
    expected[0] = 3

    def launch(case):
        kernel, out = case
        out.zero_()
        kernel(out)
        torch.npu.synchronize()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def counts(case):
        kernel, _ = case
        compiled, = kernel._compiled_by_signature.values()
        counter = ctypes.CDLL(compiled.lib_path).pypto_test_reports
        counter.argtypes = [ctypes.c_bool]
        counter.restype = ctypes.c_uint
        return counter(True), counter(False)

    # The cold kernel is first loaded inside collection; both libraries have
    # independent counters and share the same two start/stop transitions.
    launch(warm)
    assert counts(warm) == (0, 0)

    for session in range(2):
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            experimental_config=_build_experimental_config(),
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                str(tmp_path / f"profile_{session}"), analyse_flag=False,
            ),
        ) as prof:
            for case in (warm, cold):
                launch(case)
                assert counts(case) == (session + 1, 0)
            prof.step()
        for case in (warm, cold):
            launch(case)
            assert counts(case) == (session + 1, 0), "Tensor reports continued after collection stopped"


@pytest.mark.soc("950", "960")
@pytest.mark.skip(reason="parallel read/write")
def test_graph_replay_preserves_each_launch_shape(tmp_path):
    """Two tasks of one dynamic kernel retain distinct shapes across profiled replays."""
    _check_npu()

    @pl.jit()
    def shape_kernel(out: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32, pl.Output]):
        with pl.section_cube():
            out[0] = out.shape[0]

    outputs = [torch.zeros(n, dtype=torch.int32, device=ST_DEVICE) for n in (32, 64)]
    for out in outputs:
        shape_kernel(out)
    torch.npu.synchronize()
    output_dir = str(tmp_path / "profiling_output")
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        record_shapes=False,
        experimental_config=_build_experimental_config(),
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=2, repeat=1, skip_first=2),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(output_dir),
    ) as prof:
        for step in range(4):
            for out in outputs:
                out.zero_()
            torch.npu.synchronize()
            if step == 0:
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    for out in outputs:
                        shape_kernel(out)
            graph.replay()
            torch.npu.synchronize()
            for out in outputs:
                expected = torch.zeros_like(out)
                expected[0] = out.numel()
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
            prof.step()
    for matches in _kernel_rows(output_dir, shape_kernel.__name__):
        assert sorted(row["Output Shapes"].strip('"') for row in matches) == ["32", "32", "64", "64"]
        assert {row["Output Data Types"] for row in matches} == {"INT32"}
        assert {row["Output Formats"] for row in matches} == {"ND"}
        assert len({(row["Stream ID"], row["Task ID"]) for row in matches}) == 2


if __name__ == "__main__":
    if sys.argv[1:] == ["--msprof-workloads"]:
        _run_msprof_workloads()
    else:
        sys.exit(pytest.main([__file__, "-q", "-s"]))
