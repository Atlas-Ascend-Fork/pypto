# Custom Activation Function Sample

This sample demonstrates how to compose basic PyPTO operators to implement custom, complex activation functions.

The directory contains two versions:

- `activation.py`: PyPTO tensor programming style, implementing the activation functions by composing basic operators such as `pypto.sigmoid` and `pypto.erf`.
- `activation_pypto_pro.py`: PyPTO Pro tile programming style, implementing the same activation functions with the vector APIs of `pypto_pro.language`.

## Overview

In modern Transformer architectures (such as LLaMA, GPT, and PaLM), non-standard activation functions are commonly used. This sample demonstrates the PyPTO implementation of the following activation functions:
- **SiLU (Swish)**: `x * sigmoid(x)`.
- **GELU**: `x * 0.5 * (1 + erf(x / sqrt(2)))`, the exact formula.
- **SwiGLU**: `Swish(gate) * up`, a type of gated linear unit.
- **GeGLU**: `GELU(gate) * up`.

## Code Structure

- **`activation.py`**: Contains the implementation logic for various custom activation functions and their comparative verification against native PyTorch operators.
- **`activation_pypto_pro.py`**: PyPTO Pro counterpart of `activation.py`, containing a tile-op kernel and a Reg (VF) kernel for each of SiLU, GELU, SwiGLU, and GeGLU, together with their verification against the PyTorch reference results.
  - `silu::test_silu` / `gelu::test_gelu` / `swiglu::test_swiglu` / `geglu::test_geglu`: Test cases of the four activation functions.
  - `dynamic_shape::test_dynamic_shape`: Verifies the tail-tile handling of the four activation functions on the shape (70, 200), where neither dimension is a multiple of the tile shape.
  - `silu_vf::test_silu_vf` / `gelu_vf::test_gelu_vf` / `swiglu_vf::test_swiglu_vf` / `geglu_vf::test_geglu_vf`: Test cases of the Reg (VF) kernels of the four activation functions.
  - `dynamic_shape_vf::test_dynamic_shape_vf`: Verifies the tail-tile handling of the Reg (VF) kernels on the shape (70, 200).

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
# Run all activation function samples
python3 activation.py

# List all available samples
python3 activation.py --list

# Run the PyPTO Pro version (requires an NPU and a matching PyPTO Pro environment)
python3 activation_pypto_pro.py

# List all PyPTO Pro cases
python3 activation_pypto_pro.py --list

# Run a specific PyPTO Pro case
python3 activation_pypto_pro.py gelu::test_gelu
```

## Implementation Pattern: Operator Composition

PyPTO allows you to compose operators like writing mathematical formulas. Using **SiLU** as a sample:

```python
def silu_activation(x: pypto.Tensor) -> pypto.Tensor:
    # 1. Compute sigmoid(x) = 1 / (1 + exp(-x))
    x_neg = pypto.mul(x, -1.0)
    exp_neg = pypto.exp(x_neg)
    sigmoid = pypto.div(1.0, pypto.add(exp_neg, 1.0))

    # 2. Compute x * sigmoid(x)
    return pypto.mul(x, sigmoid)
```

## Key Technical Points

- **Seamless Integration**: Custom activation functions can be used inside `@pypto.frontend.jit` kernels just like built-in operators.
- **Gating Mechanism**: Demonstrates the typical pattern for handling dual-input (Gate and Up) operators, which is very common in modern large models.
- **Precision Verification**: All operators are compared against the standard PyTorch implementation using `assert_allclose`.

## Precautions
- **Operator Fusion**: PyPTO fuses these composed operators as much as possible in the backend to reduce unnecessary memory reads and writes.
- **Data Type**: Develop with BF16 precision to ensure accuracy and benefit from hardware acceleration.
- **Tiling**: Activation functions are typically element-wise operations. The tile shape should fill the vector processing unit as much as possible.
- The PyPTO Pro version requires Python 3.10+, an available `pypto_pro` package, and an Ascend 950/960 series NPU; `--run_mode sim` is not supported (prints SKIP and exits).
- The vector APIs of PyPTO Pro do not provide `erf`, so the Pro version computes `erf` with a polynomial approximation (maximum difference from the exact GELU is about `2e-7`) and keeps the exact formula `x * 0.5 * (1 + erf(x / sqrt(2)))`; inputs and outputs are BF16, intermediate values are computed in FP32, and the Vec tile shape is (16, 128); the first run triggers JIT compilation and is noticeably slower than subsequent runs.
- The Pro version also provides a Reg (VF) kernel for each activation function: intermediate results are kept in the vector registers instead of separate UB tiles, which reduces the UB footprint from 84KB–180KB to 64KB–96KB; the BF16/FP32 conversions of the inputs and outputs are still performed in UB through `pypto_pro.language.cast`.
