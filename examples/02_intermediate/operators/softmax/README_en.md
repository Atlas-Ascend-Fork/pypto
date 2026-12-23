# Softmax Operator Development Sample

This sample demonstrates how to implement an efficient Softmax operator from the ground up using the PyPTO framework.

The directory contains two versions:

- `softmax.py`: PyPTO tensor programming style.
- `softmax_pypto_pro.py`: PyPTO Pro tile programming style implementing the same `dim=-1` row-wise softmax with explicit Vec tiles / TileGroups (`softmax_kernel`), plus a VF register-API implementation (`softmax_vf_kernel` using `pypto_pro.language.Vf`); since Pro tiles are 2D, it flattens the leading dims into `[rows, cols]` (e.g. `(32, 32, 1, 256)` -> `[1024, 256]`), and declares both dims `pl.DYNAMIC` so one compiled kernel serves any shape with `cols <= 512`.

## Overview

Softmax is an extremely commonly used operator in deep learning, especially in the Attention mechanism. This sample details the following implementation steps:
- **Numerically Stable Computation Strategy**: Preventing exponential overflow by subtracting the maximum value (Max Subtraction).
- **Dynamic Shape Support**: Handling variable batch sizes.
- **Explicit Tiling Configuration**: Optimizing NPU hardware execution efficiency.
- **Kernel Loop Processing**: Iterating over different data blocks through loops inside the kernel.

## Core Algorithm Implementation

### 1. Core Computation Logic (`softmax_core`)

```python
def softmax_core(x: pypto.Tensor) -> pypto.Tensor:
    # Find the maximum value along the last dimension
    row_max = pypto.amax(x, dim=-1, keepdim=True)
    # Subtract the maximum value for numerical stability
    sub = x - row_max
    # Compute the exponential
    exp = pypto.exp(sub)
    # Compute the sum of exponentials
    esum = pypto.sum(exp, dim=-1, keepdim=True)
    # Normalize
    return exp / esum
```

### 2. JIT Kernel Wrapper (`softmax_kernel`)

The kernel function manages tiling and looping:

```python
@pypto.frontend.jit
def softmax_kernel(
    x: pypto.Tensor(x_shape, pypto.DT_FP32),
):
    # Set the tiling shape
    pypto.set_vec_tile_shapes(1, 4, 1, 64)
    # Use pypto.loop to process data blocks
    for idx in pypto.loop(b_loop):
        # ... view partitioning and computation ...
```

## Code File Description

- **`softmax.py`**: Contains the complete Softmax implementation code and test verification logic.
- **`softmax_pypto_pro.py`**: PyPTO Pro counterpart containing dynamic-shape tile-op (`softmax_kernel`) and VF (`softmax_vf_kernel`) implementations, a `--list` / case-selection CLI, and precision tests against `torch.softmax` across several shapes.

## Running the Sample

### Environment Setup

```bash
# Configure the CANN environment variables
# After installation, configure the environment variables. For the actual path of set_env.sh, refer to the following command.
# The environment variable configuration above takes effect only in the current window. You can write the commands into an environment variable configuration file (for example, .bashrc) as needed.

# Default path installation, using the root user as an example (for non-root users, replace /usr/local with ${HOME})
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# Set the device ID
export TILE_FWK_DEVICE_ID=0
```

### Execute the Script

```bash
python3 softmax.py

# Run the PyPTO Pro version (requires an NPU and a matching PyPTO Pro environment)
python3 softmax_pypto_pro.py

# List PyPTO Pro samples
python3 softmax_pypto_pro.py --list

# Run the VF softmax case alone
python3 softmax_pypto_pro.py softmax::test_softmax_vf
```

## Profiling

Use `msprof op` to profile both kernels on `(1024, 256)` (flattened from `(32, 32, 1, 256)`), FP32, `BLOCK_DIM=1`. `runner.py` creates `[1024, 256]` inputs, warms up the target kernel 5 times, then launches it 5 times; `--kernel-name` must match the compiled kernel symbol (use wildcards such as `*softmax_kernel*` / `*softmax_vf_kernel*`), and `--replay-mode=application` is used to collect steady-state performance:

```bash
msprof op --output=./prof_tile --aic-metrics=PipeUtilization --replay-mode=application \
  --kernel-name="*softmax_kernel*" --launch-skip-before-match=5 --launch-count=5 \
  python3 runner.py

msprof op --output=./prof_vf --aic-metrics=PipeUtilization --replay-mode=application \
  --kernel-name="*softmax_vf_kernel*" --launch-skip-before-match=5 --launch-count=5 \
  python3 runner.py
```

### Tile-op vs VF Performance

At `(1024, 256)` (flattened from `(32, 32, 1, 256)`), FP32, `BLOCK_DIM=1`, collected with `msprof op --replay-mode=application` (median of 5 runs):

| Implementation | Task Duration (us) | aiv_vec_time (us) | aiv_vec_ratio |
|---|---:|---:|---:|
| Tile-op `softmax_kernel` | 75.50 | 61.52 | 82.3% |
| VF `softmax_vf_kernel` | **28.03** | **26.58** | **97.5%** |
| Speedup | **2.69x** | 2.31x | — |

```text
Tile-op softmax_kernel  |#######################################| 75.50 us
VF softmax_vf_kernel    |############## 28.03 us  (2.69x faster)
```

For the pipeline timeline, replace `--aic-metrics=PipeUtilization` with `PipeTimeline` (`--launch-count=1`); the generated `trace.json` can be opened in Perfetto. The figure below compares the tile and VF pipeline timelines at `(1024, 256)` (`PipeTimeline`, `BLOCK_DIM=1`; PMU Task Duration: tile 75.50 us, VF 28.03 us):

![Softmax pipeline timeline: tile vs VF](figures/softmax_pipeline_compare.svg)

## Key Features

- **Numerical Stability**: Achieved through the combination of `amax` and `sub`, which is standard practice for developing high-performance activation operators on the NPU.
- **PyTorch Verification**: The implementation result is compared against `torch.softmax` using `assert_allclose`.
- **High-Performance Tiling**: Demonstrates how to configure the optimal computation tile for the Vector Core.

## Precautions

- Operator performance heavily depends on the `set_vec_tile_shapes` setting. Tune it according to the actual hidden size.
- This sample demonstrates Softmax along `dim=-1`. To compute along other dimensions, adjust the dimension parameters of `amax` and `sum` accordingly.
- The PyPTO Pro version requires Python 3.10+, an available `pypto_pro` package, and an Ascend 950/960 series NPU; `--run_mode sim` is not supported (prints SKIP and exits).
- Pro tiles are 2D, so the Pro version flattens the leading dims into `[rows, cols]` for the last-dimension softmax (e.g. `(32, 32, 1, 256)` runs as `[1024, 256]`). Both kernel dims are `pl.DYNAMIC` and tiles are narrowed with `set_validshape`, so the same compiled kernel runs every test shape (`cols <= 512`); the first run triggers JIT compilation and is noticeably slower than subsequent runs.
