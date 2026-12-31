# 计算算子样例 (Compute Operations)

本目录包含 PyPTO 中各种计算算子的使用示例，包括逐元素运算、矩阵乘法和归约运算。

目录内提供两个版本：

- `elementwise_ops.py` / `matmul_ops.py` / `reduce_ops.py`：PyPTO Tensor 编程方式，通过 `pypto.set_vec_tile_shapes` / `pypto.set_cube_tile_shapes` 配置分块，数据搬运与分块调度由框架完成。
- `elementwise_ops_pypto_pro.py` / `matmul_ops_pypto_pro.py` / `reduce_ops_pypto_pro.py`：PyPTO Pro Tile 编程方式，通过 `pypto_pro.language.TileType` / `pypto_pro.language.make_tile_group` 显式描述 Tile，在 Kernel 中手动完成数据搬运（`pl.load` / `pl.store`）、分块循环与多核任务划分，并支持动态形状与尾块处理。

## 总览介绍

计算算子样例涵盖以下内容：
- **逐元素运算 (Element-wise Operations)**: 对张量的每个元素独立应用的算术运算，如加、减、乘、除、绝对值、指数、对数等。
- **矩阵乘法 (Matrix Multiplication)**: 各种配置下的矩阵乘法运算。
- **规约运算 (Reduction Operations)**: 沿指定维度对张量进行缩减的运算，如求和、最大值、最小值等。

## 代码文件说明

- **`elementwise_ops.py`**: 逐元素算子示例，涵盖 `abs`, `add`, `clip`, `div`, `exp`, `expm1`, `log`, `mul`, `neg`, `pow`, `rsqrt`, `sqrt`, `ceil`, `floor`, `trunc`, `round`, `sub`。
- **`matmul_ops.py`**: 矩阵乘法示例，涵盖基础矩阵乘法、批量矩阵乘法、广播矩阵乘法、带转置的矩阵乘法以及带 Bias 的矩阵乘法。
- **`reduce_ops.py`**: 归约算子示例，涵盖 `amax`, `amin`, `maximum`, `minimum`, `sum`。
- **`elementwise_ops_pypto_pro.py`**: `elementwise_ops.py` 的 PyPTO Pro 对应实现，涵盖 `abs`, `add`, `clip`, `div`, `exp`, `log`, `mul`, `neg`, `pow`, `round`, `rsqrt`, `ceil`, `floor`, `trunc`, `sqrt`, `sub`（暂未包含 `expm1`），共 33 个用例，含广播、标量与多行块（multi-block）场景。
- **`matmul_ops_pypto_pro.py`**: `matmul_ops.py` 的 PyPTO Pro 对应实现，涵盖基础矩阵乘法、批量矩阵乘法、广播矩阵乘法、带转置的矩阵乘法以及带 Bias 的矩阵乘法，共 7 个用例，含多分块与尾块（tail tile）场景。
- **`reduce_ops_pypto_pro.py`**: `reduce_ops.py` 的 PyPTO Pro 对应实现，涵盖 `amax`, `amin`, `maximum`, `minimum`, `sum`，共 10 个用例，含不同维度与多行块（multi-block）场景。

## 运行方法

### 环境准备

```bash
# 配置 CANN 环境变量
# 安装完成后请配置环境变量，请用户根据set_env.sh的实际路径执行如下命令。
# 上述环境变量配置只在当前窗口生效，用户可以按需将以上命令写入环境变量配置文件（如.bashrc文件）。

# 默认路径安装，以root用户为例（非root用户，将/usr/local替换为${HOME}）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 设置设备 ID
export TILE_FWK_DEVICE_ID=0
```

### 运行样例

每个脚本都支持列出所有用例或运行特定用例：

```bash
# 运行所有逐元素运算样例
python3 elementwise_ops.py

# 列出所有可用的逐元素运算用例
python3 elementwise_ops.py --list

# 运行特定的用例
python3 elementwise_ops.py abs::test_abs_basic

# 运行 PyPTO Pro 版本（需要 NPU 与匹配的 PyPTO Pro 环境）
python3 elementwise_ops_pypto_pro.py

# 列出 PyPTO Pro 版本的所有用例
python3 elementwise_ops_pypto_pro.py --list

# 运行 PyPTO Pro 版本的特定用例
python3 elementwise_ops_pypto_pro.py add::test_add_basic

# 矩阵乘法与归约运算的 PyPTO Pro 版本用法相同
python3 matmul_ops_pypto_pro.py
python3 reduce_ops_pypto_pro.py
```

## 算子特性说明

### 逐元素运算

支持广播（Broadcasting）机制和标量（Scalar）操作。

```python
@pypto.frontend.jit()
def add_example(
    a: pypto.Tensor(shape, dtype),
    b: pypto.Tensor(shape, dtype),
    out: pypto.Tensor(shape, dtype)
):
    pypto.set_vec_tile_shapes(2, 8)
    out[:] = pypto.add(a, b)

```

### 矩阵乘法

使用 Cube Tiling 进行高效计算，支持指定输出数据类型。

```python
@pypto.frontend.jit()
def matmul_example(
    a: pypto.Tensor((M, K), pypto.DT_BF16),
    b: pypto.Tensor((K, N), pypto.DT_BF16),
    out: pypto.Tensor((M, N), pypto.DT_BF16)
):
    pypto.set_cube_tile_shapes([32, 32], [64, 64], [64, 64])
    out[:] = pypto.matmul(a, b, out_dtype=pypto.DT_BF16)
```

### 归约运算

支持指定维度（dim）和是否保持维度（keepdim）。

```python
@pypto.frontend.jit()
def sum_example(
    x: pypto.Tensor(x_shape, dtype),
    out: pypto.Tensor(out_shape, dtype)
):
    pypto.set_vec_tile_shapes(2, 8)
    out[:] = pypto.sum(x, dim=0, keepdim=True)
```

## 注意事项

- 在进行矩阵乘法时，建议显式设置 Cube Tile 形状以获得最佳性能。
- 归约操作通常涉及到跨 Tile 的数据交互，请注意 Tiling 的划分策略。
- 所有的样例都包含与 PyTorch 原生算子的对比验证，确保计算结果的准确性。
- PyPTO Pro 版本要求 Python 3.10+、可用的 `pypto_pro` 包以及 Ascend 950/960 系列 NPU；仅在 NPU 上运行，不提供仿真（sim）模式，在不受支持的设备上会打印 SKIP 并退出。
- PyPTO Pro 的 Tile 形状是编译期常量：逐元素与归约样例使用 (32, 64) 的 Vec Tile，矩阵乘样例使用 (32, 32, 32) 的 Cube Tile；三个 Pro 样例均以 FP32 计算，声明动态 `pl.DYNAMIC` 形状，通过 `set_validshape` 处理尾块，并按核数划分行块；首次运行会触发 JIT 编译，耗时明显长于后续执行。
