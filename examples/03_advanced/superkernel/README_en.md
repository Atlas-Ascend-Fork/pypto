# SuperKernel Sample

This sample shows the minimal usage of **SuperKernel (SK)** for a PyPTO Pro kernel
written in the **SIMD (Tile)** programming style.

The directory contains two versions:

- `superkernel.py`: PyPTO Pro SIMD `exp` sub-kernel fused with the torch native `+ 1.0` sub-kernel.
- `superkernel_pypto_pro.py`: two PyPTO Pro SIMD sub-kernels (`exp` + `add_one`) fused by SuperKernel, demonstrating Early-Start pairing (`CAP_1_EARLY_START_WAIT` / `CAP_2_EARLY_START_SET`) and the graph-side `early_start` option.

## Overview

SuperKernel is an operator binary fusion technique: at graph compilation time, multiple
compiled sub-kernels are fused into one superkernel, reducing task scheduling and launch
overhead. With `@pypto_pro.language.jit(sk_cap=...)`, PyPTO Pro adds an `__sk__` entry and an `SK_BIND`
record to the generated `call_kernel.cpp`, so the kernel can be fused by SuperKernel.

## Sample Features

- **PyPTO Pro script**: uses `import pypto_pro.language as pl`, distinct from the `pypto` (tensor API) samples.
- **SIMD (Tile) kernel**: uses `pypto_pro.language.load` / `pypto_pro.language.exp` / `pypto_pro.language.store` inside
  `with pypto_pro.language.section_vector():`, and partitions row tiles with `pypto_pro.language.get_block_num()` /
  `pypto_pro.language.get_block_idx()`.
- **SK binding**: `@pypto_pro.language.jit(auto_mutex=True, sk_cap=pypto_pro.language.SkCap.CAP_4_DISABLE_DCCI_ALL)` emits the `__sk__` entry and the
  `SK_BIND` record; the normal `__global__` entry is kept for the non-fused path.
- **Fusion with a torch op**: the kernel is exposed through `torch.library.custom_op` to
  `torch.compile`, and is fused with `+ 1.0` into one superkernel through the
  `npugraph_ex` backend with `super_kernel_optimize` enabled.
- **PyPTO Pro operator counterpart (Early-Start)**: `superkernel_pypto_pro.py` uses two PyPTO Pro sub-kernels —
  producer `exp_tile_kernel` (`CAP_2_EARLY_START_SET | CAP_4_DISABLE_DCCI_ALL`, calling
  `pl.system.set_next_task_start` after its last `pl.store`) and consumer `add_one_tile_kernel`
  (`CAP_1_EARLY_START_WAIT | CAP_4_DISABLE_DCCI_ALL`, calling `pl.system.wait_pre_task_end` before
  the `pl.load` that reads the producer output). Early-Start is enabled on the graph side via
  `super_kernel_optimize_options={"early_start": 1}`.
- **Dynamic shapes (PyPTO Pro version)**: the two sub-kernels in `superkernel_pypto_pro.py` declare
  `pl.DYNAMIC` `rows`/`cols` and narrow each row tile with `set_validshape`, so one compiled kernel pair
  serves any shape with arbitrary `rows` and `cols <= MAX_N`; the test covers several shapes, while the
  fusion and Early-Start checks run on the baseline shape.
- **Precision and fusion checks**: the fused result is compared with eager `torch.exp(x) + 1`;
  profiling checks for a single fused SuperKernel task, and `superkernel_pypto_pro.py` additionally
  checks for the Early-Start SuperKernel entry.

## Code Structure

- **`superkernel.py`**:
  - `exp_tile_kernel`: SIMD (Tile) elementwise `exp` kernel with `sk_cap=pypto_pro.language.SkCap.CAP_4_DISABLE_DCCI_ALL`.
  - `_exp`: the PyPTO Pro sub-kernel wrapped as a `torch.library.custom_op`.
  - `ExpAddOne`: PyPTO Pro sub-kernel plus torch `+ 1.0`.
  - `test_superkernel`: warm-up, `torch.compile` (SuperKernel enabled), precision check, and a profiler check that the result runs as one fused SuperKernel task containing both the exp and Add sub-kernels.
- **`superkernel_pypto_pro.py`**:
  - `exp_tile_kernel`: PyPTO Pro SIMD elementwise `exp` kernel (producer) with `sk_cap=CAP_2_EARLY_START_SET | CAP_4_DISABLE_DCCI_ALL`; calls `set_next_task_start` after the tile loop.
  - `add_one_tile_kernel`: PyPTO Pro SIMD elementwise `+ 1` kernel (consumer) with `sk_cap=CAP_1_EARLY_START_WAIT | CAP_4_DISABLE_DCCI_ALL`; calls `wait_pre_task_end` before the tile loop.
  - `_exp` / `_add_one`: the two PyPTO Pro sub-kernels wrapped as `torch.library.custom_op`.
  - `ExpAddOnePro`: execution model with two PyPTO Pro sub-kernels (`exp` + `add_one`).
  - `test_superkernel_pro`: warm up both sub-kernels, `torch.compile` (SuperKernel + `early_start` enabled), precision check, and profiler checks for fusion and the Early-Start task.

## Running the Sample

### Environment Setup

```bash
# Configure the CANN environment variables
# After installation, configure the environment variables. For the actual path of set_env.sh, refer to the following command.
# The environment variable configuration above takes effect only in the current window. You can write the commands into an environment variable configuration file (for example, .bashrc) as needed.

# Default path installation, using the root user as an example (for non-root users, replace /usr/local with ${HOME})
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# Set the NPU device ID
export TILE_FWK_DEVICE_ID=0
```

### Execute the Script

```bash
python3 examples/03_advanced/superkernel/superkernel.py

# Run the PyPTO Pro Early-Start advanced example
python3 examples/03_advanced/superkernel/superkernel_pypto_pro.py
```

### Expected Output

```text
Input shape: (1024, 512)
Output shape: (1024, 512)
Input shape: (1024, 512)
Output shape: (1024, 512)
Input shape: (35, 100)
Output shape: (35, 100)
Input shape: (70, 512)
Output shape: (70, 512)
PASS: SuperKernel example passed (sk_cap=CAP_4_DISABLE_DCCI_ALL, SIMD Tile exp + torch add)
PASS: SuperKernel PyPTO Pro early-start example passed (exp + add_one)
```

## Precautions

- This sample requires a CANN / torch_npu version that supports SuperKernel. Fusion is
  unavailable when the `npugraph_ex` backend or `super_kernel_optimize` is not supported.
- Fusion verification relies on `torch_npu.profiler`; if profiler export fails (for example
  due to a CANN profiler internal error or contention in a shared environment), the test
  retries, prints a `WARN`, and skips the fusion assertion instead of failing.
- The first run triggers JIT compilation and takes noticeably longer than subsequent runs.
- To run a non-SK baseline, drop the `sk_cap` argument and set `super_kernel_optimize` to `False`.
- Early-Start requires both sides: the `sk_cap` bits must match the actual calls, and the graph side must set `super_kernel_optimize_options={"early_start": 1}`. If unfused or `early_start` is disabled, `set_next_task_start` / `wait_pre_task_end` are no-ops. Call each interface exactly once per core and TilingKey branch, outside the tile loop.
- The `exp -> add_one` chain is short; the sample focuses on the Early-Start pairing pattern and graph-side configuration, while the actual overlap benefit depends on parallelizable work after set or before wait.
- `superkernel_pypto_pro.py` requires Python 3.10+, a PyPTO Pro build supporting `pl.jit(sk_cap=...)`, and an Ascend 950 series NPU.
