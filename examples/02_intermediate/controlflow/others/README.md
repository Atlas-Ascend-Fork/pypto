# 其他运行时特性样例 (Other Runtime Features)

本目录包含 PyPTO 运行时的其他高级特性示例。

## 总览介绍

除循环和条件分支外，PyPTO 还提供了以下运行时特性：
- **动态形状 (Dynamic Shapes)**: 处理推理过程中波动的 Batch Size 或序列长度。
- **输入顺序灵活性 (Kernel Input Order)**: JIT 内核对输入参数顺序的容错能力。

## 代码结构

- **`dynamic.py`**: 动态形状处理示例，展示 `dynamic_axis` 的标记方法及动态维度下的 View/Assemble 分块策略。
  - `test_dynamic_mul`: 基础动态 Batch 维度。
  - `test_dynamic_partial`: 部分动态维度。
  - `test_dynamic_attention`: 动态 Batch 的多头注意力。
  - `test_dynamic_multi_dim`: 多动态维度。
- **`kernel_input.py`**: 输入顺序灵活性示例，展示 JIT 内核对参数顺序的容错能力。

## PyPTO Pro 版本

- **`dynamic_pro.py`**: Pro 版动态形状样例。
  - `dynamic_mul::test_dynamic_mul`: 单动态 batch 轴，使用 tiling 和 `valid_shape` 处理尾块。
  - `dynamic_partial::test_dynamic_partial`: 仅 batch 动态，其余维度静态，执行 softmax。
  - `dynamic_attention::test_dynamic_attention`: 动态 batch 与序列长度；QK 分块、AIV softmax、完整 K 的 PV。
  - `dynamic_multi_dim::test_dynamic_multi_dim`: batch 和 hidden 两个动态维度，嵌套 tiling 与尾块 `valid_shape`。

  `dynamic_attention` 当前限制：`Sq`、`Sk` 必须是 16 的倍数，`Sk <= 64`，且 K/V 使用相同 `Sk`。

- **`kernel_input_pro.py`**: Pro 输入参数样例。
  - `input_args_dynamic_tensor::test_input_args_dynamic_tensor`: 动态 Tensor 输入/输出和多个输出。
  - `input_args_scalar::test_input_args_scalar`: Tensor 参数与 `pl.DT_FP32` / `pl.DT_BOOL` 运行时标量参数。

Pro 动态形状直接使用 `pl.DYNAMIC` 和 `pl.load` / `pl.store`，不依赖 `pypto.view` / `pypto.assemble`。`kernel_input_pro.py` 不是 `kernel_unordered_input` 的等价实现；Pro kernel 参数按签名位置绑定，该文件展示标准 Tensor + 标量输入风格。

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
# 运行动态形状示例
python3 dynamic.py

# 运行输入顺序示例
python3 kernel_input.py

# 运行 PyPTO Pro 动态形状示例
python3 dynamic_pro.py

# 运行 PyPTO Pro 输入参数示例
python3 kernel_input_pro.py
```

## 注意事项

- 动态维度仅标记必要的轴，保持其他维度为具体值以获得更好的编译优化。
- 使用动态形状时需配合 `pypto.view` / `pypto.assemble` 进行显式分块管理（适用于 Tensor 版；Pro 版使用 `pl.DYNAMIC` 和 `pl.load` / `pl.store`）。
