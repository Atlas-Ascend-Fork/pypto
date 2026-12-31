# FFN Module (Feed-Forward Network)

This sample demonstrates how to implement a complete Feed-Forward Network (FFN) module using PyPTO. The module is designed for efficient execution on Ascend NPU hardware and supports multiple activation functions and dynamic shapes.

The directory contains two versions:

- `ffn_module.py`: PyPTO tensor programming style, computing through composed operators such as `pypto.matmul`, with tiling and the memory management of intermediate results handled by the framework.
- `ffn_module_pypto_pro.py`: PyPTO Pro tile programming style, implementing the same computation with separate Cube matrix multiplication kernels and Vector activation kernels, which are chained on the host side.

## Core Features

- **Multiple Activation Functions**: Supports GELU, SwiGLU, and ReLU activations.
- **Static and Dynamic Shapes**: Supports both fixed Batch Size and variable Batch Size scenarios.
- **Configurable Tiling**: Configurable tile shapes optimized for NPU performance.
- **Engineered Implementation**: Includes a configuration class (Dataclass), complete type annotations, and detailed documentation.

## Code Structure

- **`ffn_module.py`**: Core implementation of the FFN module and test script, containing multiple test cases and sample usages.
- **`ffn_module_pypto_pro.py`**: PyPTO Pro counterpart of `ffn_module.py`, containing the matrix multiplication, GELU, SwiGLU, and ReLU kernels together with the host-side orchestration, and keeping the four original test cases; the GELU and SwiGLU activation stages are also provided as Reg (VF) kernels.
  - `ffn_static_gelu::test_ffn_static_gelu` / `ffn_static_swiglu::test_ffn_static_swiglu` / `ffn_static_relu::test_ffn_static_relu`: GELU, SwiGLU, and ReLU cases with static shapes.
  - `ffn_dynamic_gelu::test_ffn_dynamic_gelu`: GELU case that processes a variable Batch Size in chunks of `basic_batch`.
  - `ffn_static_gelu_vf::test_ffn_static_gelu_vf` / `ffn_static_swiglu_vf::test_ffn_static_swiglu_vf`: GELU and SwiGLU cases whose activation stage uses the Reg (VF) kernels.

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

### Run Tests

```bash
# Run all test cases
python3 ffn_module.py

# List all available test cases
python3 ffn_module.py --list

# Run the PyPTO Pro version (requires an NPU and a matching PyPTO Pro environment)
python3 ffn_module_pypto_pro.py

# List all PyPTO Pro cases
python3 ffn_module_pypto_pro.py --list

# Run a specific PyPTO Pro case
python3 ffn_module_pypto_pro.py ffn_static_gelu::test_ffn_static_gelu
```

## FFN Architecture Description

The FFN module implements the standard Transformer feed-forward network logic:

### Standard FFN (GELU/ReLU)
```
Input [B, H]
  -> Gate Projection [B, H] @ [H, I] -> [B, I]
  -> Activation (GELU/ReLU)
  -> Down Projection [B, I] @ [I, H] -> [B, H]
  -> Output [B, H]
```

### SwiGLU FFN
```
Input [B, H]
  -> Gate Projection [B, H] @ [H, I] -> [B, I]
  -> Up Projection [B, H] @ [H, I] -> [B, I]
  -> SwiGLU(Gate, Up) -> [B, I]
  -> Down Projection [B, I] @ [I, H] -> [B, H]
  -> Output [B, H]
```
Where: `B` = Batch Size, `H` = Hidden Size, `I` = Intermediate Size.

## Key Configuration Parameters (`FFNConfig`)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `hidden_size` | `int` | Required | Hidden layer dimension size |
| `intermediate_size` | `int` | Required | Intermediate layer dimension size |
| `activation` | `str` | `"gelu"` | Activation function: `"gelu"`, `"swiglu"`, or `"relu"` |
| `dtype` | `pypto.DataType` | `DT_FP16` | Data type used for computation |
| `use_dynamic_shape` | `bool` | `False` | Whether to support dynamic Batch Size |
| `vec_tile_shape` | `tuple` | `(64, 128)` | Tile shape for vector operations |
| `cube_tile_shape` | `tuple` | `(64, 128, 128)` | Tile shape for matrix operations |
| `basic_batch` | `int` | `32` | Basic Batch size for dynamic processing |

## Best Practices
1. **Performance Tuning**: Adjust `vec_tile_shape` and `cube_tile_shape` based on the model scale. Larger Tiles typically provide better compute density but consume more internal cache.
2. **Data Type**: For LLM inference, use `DT_BF16` for a better balance of precision and performance.
3. **Dynamic Batch**: When the Batch Size of the inference service changes frequently, enable `use_dynamic_shape` and set a reasonable `basic_batch`.

## Precautions
- This module currently mainly supports 2D tensor input.
- GELU activation uses an approximate implementation commonly used in high-performance computing.
- Ensure that the NPU has sufficient memory to hold the weights and intermediate tensors.
- The PyPTO Pro version requires Python 3.10+, an available `pypto_pro` package, and an Ascend 950/960 series NPU; `--run_mode sim` is not supported (prints SKIP and exits).
- In the PyPTO Pro version, tile shapes are compile-time constants defined at the top of the script (Cube tile (16, 32, 32) and Vec tile (16, 128)); `FFNConfig.dtype` is a PyTorch data type (`torch.bfloat16` or `torch.float16`), and fields such as `vec_tile_shape` and `cube_tile_shape` are no longer used; for a dynamic Batch Size, the host side slices the input by `basic_batch` and launches the kernels chunk by chunk; the first run triggers JIT compilation and is noticeably slower than subsequent runs.
- The GELU and SwiGLU activation stages are also provided as Reg (VF) kernels, selected through the `use_vf` argument of `ffn_activation_kernel`; the VF kernels keep UB tiles only for the inputs, the outputs, and their FP32 conversions, while intermediate results stay in the vector registers.
