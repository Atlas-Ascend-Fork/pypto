# Layer Normalization

This sample demonstrates how to implement commonly used normalization layers in deep learning using PyPTO, including standard LayerNorm and RMSNorm.

The directory contains two versions:

- `layer_norm.py`: PyPTO tensor programming style.
- `layer_norm_pypto_pro.py`: PyPTO Pro tile programming style implementing the same operators with explicit Vec tiles / TileGroups; `gamma`/`beta` are `[1, cols]`, both kernel dims are `pl.DYNAMIC`, and one compiled kernel serves any shape with `cols <= 512` (FP32).

## Overview

Normalization is a key component in the Transformer architecture. This sample covers the following content:
- **LayerNorm**: Standard layer normalization with mean and variance computation.
- **RMSNorm**: Root mean square normalization, a simplified variant of LayerNorm commonly used in large models such as LLaMA.
- **Static Shapes**: Efficient implementation with a fixed Batch Size.
- **Dynamic Shapes**: Implementation supporting variable Batch Size and dynamic rows/columns (`cols <= 512` in the Pro version).

## Code Structure

- **`layer_norm.py`**: Contains the core implementation of LayerNorm and RMSNorm along with their tests.
- **`layer_norm_pypto_pro.py`**: PyPTO Pro counterpart containing dynamic-shape `layer_norm_kernel` / `rms_norm_kernel` implementations, a `--list` / case-selection CLI, and precision tests against the PyTorch reference across several shapes.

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

```bash
# Run all normalization samples
python3 layer_norm.py

# List all available samples
python3 layer_norm.py --list

# Run the PyPTO Pro version (requires an NPU and a matching PyPTO Pro environment)
python3 layer_norm_pypto_pro.py

# List PyPTO Pro samples
python3 layer_norm_pypto_pro.py --list

# Run a specific PyPTO Pro sample
python3 layer_norm_pypto_pro.py layer_norm::test_layer_norm
```

## Algorithm Principle

### 1. LayerNorm
The formula is as follows:
```
mean = mean(x, dim=-1)
var = var(x, dim=-1)
normalized = (x - mean) / sqrt(var + eps)
output = gamma * normalized + beta
```
It includes learnable scaling parameter `gamma` and shift parameter `beta`.

### 2. RMSNorm
The formula is as follows:
```
rms = sqrt(mean(x^2) + eps)
output = gamma * (x / rms)
```
It only includes the scaling parameter `gamma` and has lower computational cost.

## Key Technical Points

### Dynamic Shape Support
When handling variable Batch, you need to mark `dynamic_axis` and enable support in the JIT configuration:
```python
# Mark the Batch dimension as dynamic
x_pto = pypto.from_torch(x_torch, dynamic_axis=[0])

# Configure in the JIT kernel
def layer_norm_dynamic(...):
    ...
```

The PyPTO Pro version declares both kernel dims as `pl.DYNAMIC` and narrows each tile with `set_validshape`, so the same compiled kernel runs every test shape (`cols <= 512`); `gamma`/`beta` are shaped `[1, cols]`.

### Reduction Operations
Normalization layers extensively use the `pypto.sum` operator to compute the mean and sum of squares.

## Precautions
- **Precision**: For normalization operations, the numerical range of intermediate results (such as variance) may be large. Use FP32 precision for internal computation and convert back to FP16 or BF16 for the final output.
- **Tiling**: Set the tile shape based on the `hidden_size` to ensure that the vector units are fully utilized.
- **Verification**: All outputs in this sample are compared against the native PyTorch implementation for precision verification.
- The PyPTO Pro version requires Python 3.10+, an available `pypto_pro` package, and an Ascend 950/960 series NPU; `--run_mode sim` is not supported (prints SKIP and exits).
- The PyPTO Pro version uses FP32 tensors and `[1, cols]` `gamma`/`beta`; both kernel dims are `pl.DYNAMIC` and tiles are narrowed with `set_validshape`, so the same compiled kernel runs every test shape (`cols <= 512`); the first run triggers JIT compilation and is noticeably slower than subsequent runs.
