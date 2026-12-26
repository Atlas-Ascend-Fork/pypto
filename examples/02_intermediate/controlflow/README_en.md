# Runtime Features

This directory demonstrates various advanced features of the PyPTO Runtime, helping developers handle complex execution logic in real-world scenarios.

## Overview

Beyond basic operator computation, real-world applications often need to handle dynamic shapes, conditional statements, and loop control. This directory covers the following content:
- **Dynamic Shapes**: Demonstrates how to handle fluctuating Batch Size or sequence length during inference.
- **Control Flow**: Includes conditional branches inside operators and complex loop structures (`pypto.loop`).
- **Input Order Flexibility**: Demonstrates the JIT kernel's tolerance for input parameter order.
- **PyPTO Pro Samples**: Provides Pro-mode implementations corresponding to the Tensor samples, using `pl.DYNAMIC`, `valid_shape`, `pl.load` / `pl.store`, and other Pro DSL features.

## Sample Code Features

- **`others/dynamic.py`**: Demonstrates the `dynamic_axis` annotation method and enabling support for unaligned dynamic shapes in JIT configuration.
- **`condition/condition.py`**: Demonstrates how to use `if_else` inside kernel functions to build complex logical branches.
- **`loop/`**: Introduces advanced usage of `pypto.loop`, such as loop unrolling and compile-time print debugging.
- **`others/kernel_input.py`**: Demonstrates the JIT kernel's tolerance for input parameter order.

## PyPTO Pro Samples

This directory also provides the following PyPTO Pro samples (files with the `_pro` suffix):

- **`condition/condition_pro.py`**: Four conditional-branch cases: nested conditions, a runtime bool condition, a runtime index condition, and loop-boundary index checks.
- **`loop/loop_pro.py`**: Three loop cases: basic loop, scalar addition, and dynamic batch axis.
- **`others/dynamic_pro.py`**: Four dynamic-shape cases: `dynamic_mul`, `dynamic_partial`, `dynamic_attention`, and `dynamic_multi_dim`.
- **`others/kernel_input_pro.py`**: Two input-argument cases showing explicit Tensor arguments and runtime scalar arguments in Pro.

Differences between the Pro and Tensor versions:

- Pro has no equivalent of the Tensor JIT `kernel_unordered_input` feature; `kernel_input_pro.py` demonstrates the standard positional input-argument style.
- Pro has no compile-time `print`, so `loop_compile_phase_print` is not ported.
- `condition_pro.py` uses a runtime bool scalar; the Tensor compile-time bool specialization is not separately implemented.
- Pro dynamic shapes use `pl.DYNAMIC` with direct `pl.load` / `pl.store`; `pypto.view` / `pypto.assemble` are not required.
- `dynamic_attention` currently requires `Sq` and `Sk` to be multiples of 16 with `Sk <= 64`, and K/V must use the same `Sk`.

## Code Structure

- **`condition/`**: Conditional branch samples directory. For details, refer to [condition/README_en.md](condition/README_en.md).
  - `condition.py`: Tensor conditional-branch samples.
  - `condition_pro.py`: Pro conditional-branch samples.
- **`loop/`**: Loop control topic directory. For details, refer to [loop/README_en.md](loop/README_en.md).
  - `loop.py`: Tensor loop samples.
  - `loop_pro.py`: Pro loop samples.
- **`others/`**: Other Runtime feature samples directory. For details, refer to [others/README_en.md](others/README_en.md).
  - `dynamic.py`: Tensor dynamic-shape samples.
  - `dynamic_pro.py`: Pro dynamic-shape samples.
  - `kernel_input.py`: Tensor input-order flexibility samples.
  - `kernel_input_pro.py`: Pro input-argument style samples.

## How To Run

### Environment Preparation

```bash
# Configure CANN environment variables
# After installation, configure the environment variables. Execute the following command based on the actual path of set_env.sh.
# The above environment variable configuration only takes effect in the current window. You can write the above commands into the environment variable configuration file (such as .bashrc) as needed.

# Default path installation, using root user as a sample (for non-root users, replace /usr/local with ${HOME})
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# Set device ID
export TILE_FWK_DEVICE_ID=0
```

### Execute the Script

Run the corresponding Python script directly:

```bash
# Tensor samples
python3 others/dynamic.py
python3 condition/condition.py
python3 others/kernel_input.py

# Pro samples
python3 condition/condition_pro.py
python3 loop/loop_pro.py
python3 others/dynamic_pro.py
python3 others/kernel_input_pro.py
```

Each `_pro.py` script supports `--list` to list cases and accepts a case ID to run a single case.

## Precautions

- Loops and conditional statements inside kernels directly affect code generation. For more underlying details, refer to `loop/README_en.md`.
- Pro and Tensor versions differ in compile-time capabilities, argument binding, and dynamic tiling; see each subdirectory README for details.
- Pro samples also require `TILE_FWK_DEVICE_ID` to select the NPU device.
