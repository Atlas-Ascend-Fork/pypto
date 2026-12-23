# Layer Normalization 样例

本样例展示了如何使用 PyPTO 实现深度学习中常用的规范化层，包括标准 LayerNorm 和 RMSNorm。

目录内提供两个版本：

- `layer_norm.py`：PyPTO Tensor 编程方式。
- `layer_norm_pypto_pro.py`：PyPTO Pro Tile 编程方式，使用显式 Vec Tile / TileGroup 实现相同算子；`gamma`/`beta` 为 `[1, cols]`，kernel 两个维度都声明为 `pl.DYNAMIC`，同一份编译产物可处理任意 `cols <= 512` 的形状（FP32）。

## 总览介绍

规范化（Normalization）是 Transformer 架构中的关键组件。本样例涵盖了以下内容：
- **LayerNorm**: 带有均值（Mean）和方差（Variance）计算的标准层规范化。
- **RMSNorm**: 均方根规范化，是 LayerNorm 的一种简化变体，常用于 LLaMA 等大模型。
- **静态形状 (Static Shapes)**: 固定 Batch Size 的高效实现。
- **动态形状 (Dynamic Shapes)**: 支持可变 Batch Size 与动态行列（Pro 版本 `cols <= 512`）的实现方式。

## 代码结构

- **`layer_norm.py`**: 包含 LayerNorm 和 RMSNorm 的核心实现及其测试。
- **`layer_norm_pypto_pro.py`**: PyPTO Pro 对应实现，包含动态 shape 的 `layer_norm_kernel` / `rms_norm_kernel` 内核、`--list` / 用例选择 CLI 以及多组形状下与 PyTorch 参考实现的精度对比测试。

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

### 执行脚本

```bash
# 运行所有规范化样例
python3 layer_norm.py

# 列出所有可用的样例
python3 layer_norm.py --list

# 运行 PyPTO Pro 版本（需要 NPU 与匹配的 PyPTO Pro 环境）
python3 layer_norm_pypto_pro.py

# 列出 PyPTO Pro 版本的样例
python3 layer_norm_pypto_pro.py --list

# 运行指定 PyPTO Pro 样例
python3 layer_norm_pypto_pro.py layer_norm::test_layer_norm
```

## 算法原理简述

### 1. LayerNorm
公式如下：
```
mean = mean(x, dim=-1)
var = var(x, dim=-1)
normalized = (x - mean) / sqrt(var + eps)
output = gamma * normalized + beta
```
具有可学习的缩放参数 `gamma` 和平移参数 `beta`。

### 2. RMSNorm
公式如下：
```
rms = sqrt(mean(x^2) + eps)
output = gamma * (x / rms)
```
仅包含缩放参数 `gamma`，计算开销更低。

## 关键技术点

### 动态形状支持
在处理可变 Batch 时，需要标记 `dynamic_axis` 并在 JIT 配置中开启支持：
```python
# 标记 Batch 维度为动态
x_pto = pypto.from_torch(x_torch, dynamic_axis=[0])

# 在 JIT 内核中配置
def layer_norm_dynamic(...):
    ...
```

PyPTO Pro 版本将 kernel 的两个维度都声明为 `pl.DYNAMIC`，并通过 `set_validshape` 收窄每个 Tile 的有效范围，因此同一份编译产物可运行所有测试形状（`cols <= 512`）；`gamma`/`beta` 形状为 `[1, cols]`。

### 归约运算
规范化层大量使用了 `pypto.sum` 算子来计算均值和平方和。

## 注意事项
- **精度**: 对于规范化运算，中间结果（如方差）的数值范围可能较大，建议在内部计算时使用 FP32 精度，最后输出再转回 FP16/BF16。
- **Tiling**: 建议根据 `hidden_size` 的大小来设置分块形状，以确保向量单元被充分利用。
- **验证**: 本样例所有输出均与 PyTorch 原生实现进行了精度比对。
- PyPTO Pro 版本要求 Python 3.10+、可用的 `pypto_pro` 包以及 Ascend 950/960 系列 NPU；不支持 `--run_mode sim`（会打印 SKIP 并退出）。
- PyPTO Pro 版本使用 FP32 张量和 `[1, cols]` 的 `gamma`/`beta`；kernel 两个维度均为 `pl.DYNAMIC`，并通过 `set_validshape` 收窄每个 Tile 的有效范围，因此同一份编译产物可运行所有测试形状（`cols <= 512`）；首次运行会触发 JIT 编译，耗时明显长于后续执行。
