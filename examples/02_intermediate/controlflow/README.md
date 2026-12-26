# 运行时高级特性样例 (Runtime Features)

本目录展示了 PyPTO 运行时（Runtime）的各项高级特性，帮助开发者处理真实世界中复杂的执行逻辑。

## 总览介绍

除了基础的算子计算，实际应用中常需要处理动态形状、条件判断和循环控制。本目录涵盖了以下内容：
- **动态形状 (Dynamic Shapes)**: 演示如何处理推理过程中波动的 Batch Size 或序列长度。
- **控制流 (Control Flow)**: 包含算子内部的条件分支和复杂的循环结构 (`pypto.loop`)。
- **输入顺序灵活性**: 演示 JIT 内核对输入参数顺序的容错能力。
- **PyPTO Pro 样例**: 提供与 Tensor 版对应的 Pro 模式实现，使用 `pl.DYNAMIC`、`valid_shape`、`pl.load` / `pl.store` 等 Pro DSL 语法。

## 样例代码特性

- **`others/dynamic.py`**: 展示 `dynamic_axis` 的标记方法以及在 JIT 配置中开启对非对齐动态形状的支持。
- **`condition/condition.py`**: 展示如何在内核函数中使用 `if_else` 构建复杂的逻辑分支。
- **`loop/`**: 深入介绍 `pypto.loop` 的高级用法，如循环展开（Unroll）和编译期打印调试。
- **`others/kernel_input.py`**: 展示 JIT 内核对输入参数顺序的容错能力。

## PyPTO Pro 样例

本目录同时提供以下 PyPTO Pro 样例（文件名带 `_pro`）：

- **`condition/condition_pro.py`**: 4 个条件分支用例，包括嵌套条件、运行时 bool 条件、运行时索引条件和循环边界索引检查。
- **`loop/loop_pro.py`**: 3 个循环用例，包括基础循环、标量加法和动态 batch 轴。
- **`others/dynamic_pro.py`**: 4 个动态形状用例，包括 `dynamic_mul`、`dynamic_partial`、`dynamic_attention`、`dynamic_multi_dim`。
- **`others/kernel_input_pro.py`**: 2 个输入参数用例，展示 Pro 的显式 Tensor 参数和运行时标量参数。

Pro 版与 Tensor 版的主要差异：

- Pro 没有 Tensor JIT 的 `kernel_unordered_input` 语义；`kernel_input_pro.py` 改为展示标准输入参数风格。
- Pro 没有编译期 `print`，因此 `loop_compile_phase_print` 未移植。
- `condition_pro.py` 使用运行时 bool 标量；Tensor 版单独的 compile-time bool 特化未重复实现。
- Pro 动态形状通过 `pl.DYNAMIC` 和直接 `pl.load` / `pl.store` 实现，不需要 `pypto.view` / `pypto.assemble`。
- `dynamic_attention` 当前要求 `Sq`、`Sk` 为 16 的倍数且 `Sk <= 64`，K/V 使用相同 `Sk`。

## 代码结构

- **`condition/`**: 条件分支示例目录，详见 [condition/README.md](condition/README.md)。
  - `condition.py`: Tensor 版条件分支示例。
  - `condition_pro.py`: Pro 版条件分支示例。
- **`loop/`**: 循环控制专题目录，详见 [loop/README.md](loop/README.md)。
  - `loop.py`: Tensor 版循环示例。
  - `loop_pro.py`: Pro 版循环示例。
- **`others/`**: 其他运行时特性示例目录，详见 [others/README.md](others/README.md)。
  - `dynamic.py`: Tensor 版动态形状处理示例。
  - `dynamic_pro.py`: Pro 版动态形状处理示例。
  - `kernel_input.py`: Tensor 版输入顺序灵活性示例。
  - `kernel_input_pro.py`: Pro 版输入参数风格示例。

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

直接运行对应的 Python 脚本：

```bash
# Tensor 版
python3 others/dynamic.py
python3 condition/condition.py
python3 others/kernel_input.py

# Pro 版
python3 condition/condition_pro.py
python3 loop/loop_pro.py
python3 others/dynamic_pro.py
python3 others/kernel_input_pro.py
```

每个 `_pro.py` 脚本都支持 `--list` 查看用例，以及通过 `用例ID` 运行单个用例。

## 注意事项

- 内核中的循环和条件判断直接影响代码生成，建议参考 `loop/README.md` 了解更多底层细节。
- Pro 版与 Tensor 版在编译期能力、输入参数绑定和动态分块方式上存在差异，具体说明见各子目录的 README。
- Pro 样例同样需要通过 `TILE_FWK_DEVICE_ID` 指定 NPU 设备。
