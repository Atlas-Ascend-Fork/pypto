# Tiling Operations

This directory contains usage samples of Tiling configuration operations in PyPTO, covering Cube Tiling and Vector Tiling.

The directory contains two versions:

- `tiling.py`: PyPTO tensor programming style, configuring tiling through `pypto.set_cube_tile_shapes` / `pypto.set_vec_tile_shapes`.
- `tiling_pypto_pro.py`: PyPTO Pro tile programming style, expressing tiling explicitly with `pypto_pro.language.TileType` / `pypto_pro.language.make_tile_group` shapes and groups (no `set_*_tile_shapes` calls), with dynamic-shape and tail-tile support.

## Overview

Tiling is the core of Ascend NPU performance optimization. By dividing tensor blocks reasonably, you can maximize the parallel utilization of hardware units (such as Cube units and Vector units) and optimize memory access patterns.

The samples cover the following content:
- **Cube Tile Shapes**: Tiling configuration designed specifically for matrix multiplication (Cube operations).
- **Vector Tile Shapes**: Tiling configuration designed specifically for element-wise operations and vector operations.

## Code File Description

- **`tiling.py`**: Contains all samples related to Tiling configuration.
  - `test_set_cube_tile_shapes_basic`: Basic usage of Cube Tiling.
  - `test_set_vec_tile_shapes_basic`: Basic usage of Vector Tiling.
  - `test_different_tile_shapes_on_results`: Verifies the consistency of computation results under different Tiling shapes.
  - `test_different_tile_shapes_on_runtime`: Demonstrates the impact of different Tiling configurations on runtime performance.
- **`tiling_pypto_pro.py`**: PyPTO Pro counterpart using explicit tile shapes for Cube matmul and Vec add samples with dynamic M/N/K or rows/cols shapes and tail-tile handling.
  - `test_cube_matmul_tiling_basic` / `test_cube_matmul_different_tile_shapes_result` / `test_cube_matmul_different_tile_shapes_runtime`: Cube matmul basic, result-consistency, and runtime comparison cases.
  - `test_vec_add_tiling_basic` / `test_vec_add_different_tile_shapes_result` / `test_vec_add_different_tile_shapes_runtime`: Vec add basic, result-consistency, and runtime comparison cases.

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

### Run the Samples

```bash
# Run all Tiling-related samples
python3 tiling.py

# List all available Tiling test cases
python3 tiling.py --list

# Run a specific test case
python3 tiling.py cube_tile::test_set_cube_tile_shapes_basic

# Run the PyPTO Pro version (requires an NPU and a matching PyPTO Pro environment)
python3 tiling_pypto_pro.py

# List all PyPTO Pro cases
python3 tiling_pypto_pro.py --list

# Run a specific PyPTO Pro case
python3 tiling_pypto_pro.py vec_tile::test_vec_add_tiling_basic
```

## Core API and Concepts

### 1. Cube Tiling (Matrix Multiplication)
Cube Tiling configures the tile sizes for three dimensions: M, K, and N.
```python
# Set Cube Tile shapes: [M_tile], [K_tile], [N_tile]
pypto.set_cube_tile_shapes([32, 32], [64, 64], [64, 64])
```

### 2. Vector Tiling (Vector and Element-wise Operations)
The number of Vector Tiling blocks must match the number of tensor dimensions (1 to 4).
```python
# Set Vector Tile shapes for a 3-dimensional tensor
pypto.set_vec_tile_shapes(1, 2, 8)
```

### 3. Impact of Tiling on Performance
- **Consistency**: Regardless of how you partition the Tiling, the final computation results remain consistent.
- **Performance**: Reasonable Tiling shapes can significantly reduce the number of data transfers between L1, L0 caches, and Global Memory, improving the utilization of compute units.

## Best Practices
- **Match Operator Type**: Use Cube Tiling for matrix operations and Vector Tiling for vector operations.
- **Align with Hardware**: Ascend NPU hardware typically has specific alignment requirements (such as 16x16 or 32x32). Refer to the hardware architecture specifications when choosing Tiling shapes.
- **Dynamic Adjustment**: When developing complex operators, experiment with different Tiling combinations to find the optimal performance.

## Precautions
- Configure Tiling inside the JIT kernel function, before the actual computation occurs.
- When verifying tile sizes, ensure that the tile shape does not exceed the actual shape of the tensor (unless the automatic padding mechanism is enabled).
- The PyPTO Pro version requires Python 3.10+, an available `pypto_pro` package, and an Ascend 950/960 series NPU; `--run_mode sim` is not supported (prints SKIP and exits).
- In PyPTO Pro, tile shapes are compile-time constants on `pypto_pro.language.TileType` and must satisfy UB/Cube alignment constraints; the Pro version declares dynamic `pl.DYNAMIC` shapes and narrows tail tiles with `set_validshape`, using Vec tile shapes (32, 64)/(64, 32)/(16, 64) and Cube tile shapes (32, 64, 32)/(32, 32, 64); tests cover the 64x64 baseline plus dynamic tail shapes; the first run triggers JIT compilation and is noticeably slower than subsequent runs.
