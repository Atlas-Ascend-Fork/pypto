# Hello World Sample

This sample demonstrates the simplest tensor addition operation in PyPTO. It is suitable for developers who are new to the framework to quickly understand the basic workflow.

The directory contains two versions that compute the same `out = x + y` on FP32 tensors: `hello_world.py` uses a [64, 64] tensor, while `hello_world_pypto_pro.py` supports dynamic `[rows, cols]` shapes:

- `hello_world.py`: PyPTO tensor programming style.
- `hello_world_pypto_pro.py`: PyPTO Pro tile programming style (`pypto_pro.language`).

## Overview

### PyPTO (Tensor style)

This sample demonstrates the complete PyPTO development process through a simple tensor addition:

- Define a kernel function using `@pypto.jit`.
- Create input data through PyTorch tensors.
- Call the JIT kernel to execute the computation and verify the result.

### PyPTO Pro (Tile style)

`hello_world_pypto_pro.py` is the PyPTO Pro counterpart of the same add operator:

- Imports `pypto_pro.language as pl` in the script and defines the kernel with `pypto_pro.language.jit`.
- Declares both dims as `pl.DYNAMIC`, tiles rows and columns with a fixed `[16, 64]` Vec tile, and narrows each tile with `pl.set_validshape` for tail tiles; one compiled kernel serves arbitrary `[rows, cols]` shapes and the test covers several shapes.
- Verifies the result against eager `x + y` with `torch.testing.assert_close`.

## Code Structure

- **`hello_world.py`**: PyPTO Hello World sample script containing the most basic tensor addition operation.
- **`hello_world_pypto_pro.py`**: PyPTO Pro Hello World counterpart containing the dynamic-shape tiled add kernel, environment/device checks, and an inline test.

## How To Run

### Environment Preparation

```bash
# Configure CANN environment variables
# After installation, configure the environment variables. Execute the following command based on the actual path of set_env.sh.
# The above environment variable configuration only takes effect in the current window. You can write the above commands into the environment variable configuration file (such as .bashrc) as needed.

# Default path installation, using root user as a sample (for non-root users, replace /usr/local with ${HOME})
source /usr/local/Ascend/ascend-toolkit/set_env.sh

```

### Execute the Script

```bash
# Run the Hello World sample
python3 hello_world.py

# Run in simulation mode
python3 hello_world.py --run_mode sim

# Run the PyPTO Pro version (requires an NPU and a matching PyPTO Pro environment)
python3 hello_world_pypto_pro.py

# Specify the device ID (defaults to TILE_FWK_DEVICE_ID, or 0 when unset)
TILE_FWK_DEVICE_ID=0 python3 hello_world_pypto_pro.py --run_mode npu
```

Expected output of the PyPTO Pro version:

```text
Input shape: (64, 64)
Output shape: (64, 64)
Input shape: (65, 100)
Output shape: (65, 100)
Input shape: (7, 15)
Output shape: (7, 15)
PASS: PyPTO Pro hello world add_kernel completed successfully
```

## Precautions

- The PyPTO Pro version requires Python 3.10+, an available `pypto_pro` package, and an Ascend 950/960 series NPU; `--run_mode sim` is not supported (prints SKIP and exits).
- The first run of the PyPTO Pro version triggers JIT compilation; subsequent shapes reuse the same compiled kernel and are noticeably faster.
- This sample is the first step for getting started. After completing it, continue learning with [Beginner Samples (01_beginner)](../01_beginner/README_en.md).
