# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""3510 post-smoke regressions for JIT SuperKernel fusion and replay."""

import csv
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

pytestmark = pytest.mark.soc("950")
DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", "0"))


@pytest.fixture(scope="module")
def kernels():
    import torch
    import torch_npu  # noqa: F401 - registers the NPU backend

    torch.npu.set_device(DEVICE_ID)
    import sk_jit_kernels

    return sk_jit_kernels


def _check_fused_task(tasks, subkernels):
    assert len(tasks) == 1, f"Expected a single fused task, got {tasks}"
    op_type, name = tasks[0]
    assert op_type == "SuperKernel", tasks
    for subkernel in set(subkernels):
        assert name.count(subkernel) >= subkernels.count(subkernel), (subkernels, name)


def _profile_replay(model, output_dir, *args):
    """Collect one replay, excluding input preparation, warm-up and reference operations."""
    import torch
    from torch_npu import profiler

    config = profiler._ExperimentalConfig(
        export_type=[profiler.ExportType.Text],
        profiler_level=profiler.ProfilerLevel.Level1,
        aic_metrics=profiler.AiCMetrics.PipeUtilization,
        data_simplification=False,
        op_attr=True,
    )
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=config,
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1, skip_first=0),
        on_trace_ready=profiler.tensorboard_trace_handler(str(output_dir), analyse_flag=True),
    ) as prof:
        model(*args)
        torch.npu.synchronize()
        prof.step()

    # Export can finish after profile() returns. Missing evidence must fail the test.
    for _ in range(60):
        tasks = []
        for path in output_dir.rglob("kernel_details.csv"):
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    tasks.append((row.get("OP Type") or row.get("Type"), row.get("Op Name") or row.get("Name")))
        if tasks:
            return tasks
        time.sleep(0.5)
    pytest.fail(f"No kernel_details.csv rows exported under {output_dir}")


def _compile_graph(model):
    import torch

    return torch.compile(
        model, backend="npugraph_ex", dynamic=False, fullgraph=True,
        options={"static_kernel_compile": True, "super_kernel_optimize": True, "clone_input": False},
    )


@pytest.fixture
def graph_cache():
    import torch

    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.mark.post_smoke
@pytest.mark.skip_jit_discovery(reason="Requires real graph capture and profiler output")
@pytest.mark.parametrize(
    "case", ["first", "nonfirst", "same_symbol", "sk_st_plain", "sk_st_batch", "sk_st_scale"]
)
def test_jit_superkernel_replay(kernels, graph_cache, tmp_path, case):
    """Check narrow scalar slots and the small sub-kernel's actual grid in a larger container."""
    import torch

    def model(x):
        if case == "first":
            return torch.abs(kernels.scalar(x))
        if case == "nonfirst":
            return kernels.scalar(torch.abs(x))
        if case == "same_symbol":
            first = kernels.grid(x, "sk_st_plain", kernels.SMALL_GRID)
            return kernels.grid(first, "sk_st_plain", kernels.LARGE_GRID)
        return kernels.scalar(kernels.grid(x, case, kernels.SMALL_GRID))

    def reference(x, fused):
        if case == "first":
            return (x + 4).abs()
        if case == "nonfirst":
            return x.abs() + 4
        if case == "same_symbol":
            return x + 3
        # Only CAP_16 scales an 8-block launch to the consumer's 32-block grid.
        increment = 2 if fused and case == "sk_st_scale" else 1
        return x + increment + 4

    # Exactly representable signed data makes wrong rows and stale replays visible.
    cpu = torch.arange(kernels.ROWS * kernels.COLS).reshape(kernels.ROWS, kernels.COLS).float() / 32768 - 8
    x = cpu.to(f"npu:{DEVICE_ID}")
    eager = model(x)
    torch.npu.synchronize()
    torch.testing.assert_close(eager.cpu(), reference(cpu, False), rtol=0, atol=0)

    compiled = _compile_graph(model)
    captured = None
    for data in (cpu, cpu.flip(0) + 0.125):
        x = data.to(f"npu:{DEVICE_ID}")
        if captured is None:
            captured = x
        actual = compiled(x)
        torch.npu.synchronize()
        torch.testing.assert_close(actual.cpu(), reference(data, True), rtol=0, atol=0)

    peer = "Abs" if case in ("first", "nonfirst") else case
    names = ("sk_st_plain", "sk_st_plain") if case == "same_symbol" else ("sk_st_scalar", peer)
    # Replay the captured input: with clone_input=False a different tensor would
    # add an input copy task to the profile.
    _check_fused_task(_profile_replay(compiled, tmp_path, captured), names)


@pytest.mark.post_smoke
@pytest.mark.skip_jit_discovery(reason="Requires real graph capture and profiler output")
def test_jit_superkernel_cube(kernels, graph_cache, tmp_path):
    """Check a pure Cube matmul followed by a native vector operation."""
    import torch

    def model(a, b):
        return torch.abs(kernels.cube(a, b))

    # All dot products are small integers representable exactly in FP16.
    generator = torch.Generator().manual_seed(42)
    a = torch.randint(-3, 4, (kernels.CUBE_ROWS, kernels.TILE), generator=generator).half()
    b = torch.randint(-3, 4, (kernels.TILE, kernels.TILE), generator=generator).half()
    expected = (a.float() @ b.float()).abs().half()
    args = (a.to(f"npu:{DEVICE_ID}"), b.to(f"npu:{DEVICE_ID}"))
    eager = model(*args)
    torch.npu.synchronize()
    torch.testing.assert_close(eager.cpu(), expected, rtol=0, atol=0)
    compiled = _compile_graph(model)
    for _ in range(2):
        actual = compiled(*args)
        torch.npu.synchronize()
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    _check_fused_task(_profile_replay(compiled, tmp_path, *args), ("sk_st_cube", "Abs"))


@pytest.mark.post_smoke
@pytest.mark.skip_jit_discovery(reason="The example runs graph capture and profiling in its own process")
def test_jit_superkernel_early_start(tmp_path):
    """Exercise the paired SET/WAIT kernels, dynamic tail tiles and effective SK masks."""
    example = Path(__file__).resolve().parents[6] / "examples/03_advanced/superkernel/superkernel_pypto_pro.py"
    result = subprocess.run(
        [sys.executable, str(example)], cwd=tmp_path, timeout=300,
        env={**os.environ, "TILE_FWK_DEVICE_ID": str(DEVICE_ID)},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # The standalone example also returns 0 for an unsupported configuration.
    assert "PASS: SuperKernel PyPTO Pro early-start example passed (exp + add_one)" in result.stdout.splitlines(), (
        result.stdout + result.stderr
    )


@pytest.mark.post_smoke
@pytest.mark.parametrize("kind", ["sk_st_plain", "mixed"])
def test_jit_superkernel_stream_isolation(kernels, kind):
    """SK-enabled ordinary launches must retain their own block metadata on both streams."""
    import torch

    streams = [torch.npu.Stream(), torch.npu.Stream()]
    device = f"npu:{DEVICE_ID}"
    grids = (4, 8) if kind == "mixed" else (kernels.SMALL_GRID, kernels.LARGE_GRID)
    kernel = kernels.sk_st_mixed if kind == "mixed" else kernels.GRID_KERNELS[kind]
    launches = []
    # Prepare a separate destination for every launch so a later success cannot
    # overwrite evidence of stale block metadata. Submit both streams in turn.
    for step in range(8):
        for stream, blocks in zip(streams, grids):
            with torch.npu.stream(stream):
                if kind == "mixed":
                    args = tuple(
                        torch.full((kernels.PROBE_SIZE,), -1, dtype=torch.int32, device=device) for _ in range(2)
                    )
                else:
                    src = torch.arange(kernels.ROWS * kernels.COLS, dtype=torch.float32, device=device) + step
                    src = src.reshape(kernels.ROWS, kernels.COLS)
                    args = (src, torch.full_like(src, float("nan")))
                launches.append((kernel[stream, blocks], args, blocks))

    for launch, args, _blocks in launches:
        launch(*args)
    for stream in streams:
        stream.synchronize()

    for _, args, blocks in launches:
        if kind == "mixed":
            for buf, ratio in zip(args, (1, 2)):
                expected = torch.full((kernels.PROBE_SIZE // 32, 32), -1, dtype=torch.int32)
                expected[:blocks * ratio, 0] = blocks
                expected[:blocks * ratio, 1] = ratio
                torch.testing.assert_close(buf.cpu().reshape(-1, 32), expected, rtol=0, atol=0)
        else:
            src, dst = args
            increment = 1 if blocks == kernels.SMALL_GRID else 2
            torch.testing.assert_close(dst.cpu(), src.cpu() + increment, rtol=0, atol=0)
