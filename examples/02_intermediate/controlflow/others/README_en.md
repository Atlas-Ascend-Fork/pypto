# Other Runtime Features Sample

This directory contains samples of other advanced runtime features in PyPTO.

## Overview

In addition to loops and conditional branches, PyPTO provides the following runtime features:
- **Dynamic Shapes**: Handling fluctuating batch sizes or sequence lengths during inference.
- **Kernel Input Order**: The JIT kernel tolerance for the order of input parameters.

## Code Structure

- **`dynamic.py`**: Dynamic shape handling samples, demonstrating the `dynamic_axis` marking method and the View/Assemble tiling strategy under dynamic dimensions.
  - `test_dynamic_mul`: Basic dynamic batch dimension.
  - `test_dynamic_partial`: Partial dynamic dimensions.
  - `test_dynamic_attention`: Multi-head attention with dynamic batch.
  - `test_dynamic_multi_dim`: Multiple dynamic dimensions.
- **`kernel_input.py`**: Input order flexibility samples, demonstrating the JIT kernel tolerance for parameter order.

## PyPTO Pro Version

- **`dynamic_pro.py`**: Pro dynamic-shape samples.
  - `dynamic_mul::test_dynamic_mul`: Single dynamic batch axis with tiling and `valid_shape` for tail batches.
  - `dynamic_partial::test_dynamic_partial`: Only the batch axis is dynamic; the remaining dimensions are static; softmax.
  - `dynamic_attention::test_dynamic_attention`: Dynamic batch and sequence lengths; tiled QK, AIV softmax, and full-K PV.
  - `dynamic_multi_dim::test_dynamic_multi_dim`: Dynamic batch and hidden dimensions with nested tiling and tail `valid_shape`.

  Current `dynamic_attention` constraints: `Sq` and `Sk` must be multiples of 16, `Sk <= 64`, and K/V must use the same `Sk`.

- **`kernel_input_pro.py`**: Pro input-argument samples.
  - `input_args_dynamic_tensor::test_input_args_dynamic_tensor`: Dynamic Tensor inputs/outputs and multiple outputs.
  - `input_args_scalar::test_input_args_scalar`: Tensor parameters with `pl.DT_FP32` / `pl.DT_BOOL` runtime scalar parameters.

Pro dynamic shapes use `pl.DYNAMIC` and direct `pl.load` / `pl.store`; `pypto.view` / `pypto.assemble` are not required. `kernel_input_pro.py` is not an equivalent of `kernel_unordered_input`; Pro binds kernel arguments by position, and this file demonstrates the standard Tensor + scalar input style.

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
# Run dynamic shape samples
python3 dynamic.py

# Run kernel input order samples
python3 kernel_input.py

# Run PyPTO Pro dynamic-shape samples
python3 dynamic_pro.py

# Run PyPTO Pro input-argument samples
python3 kernel_input_pro.py
```

## Precautions

- Mark only the necessary axes as dynamic dimensions and keep other dimensions as concrete values for better compile-time optimization.
- When using dynamic shapes, use `pypto.view` / `pypto.assemble` for explicit tiling management (Tensor version; Pro uses `pl.DYNAMIC` and direct `pl.load` / `pl.store`).
