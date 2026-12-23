# Hello World 样例

本样例展示了 PyPTO 最简单的张量加法操作，适合初次接触框架的开发者快速了解基本工作流。

目录内提供两个版本，二者计算相同的 `out = x + y`（FP32 张量）；`hello_world.py` 使用 [64, 64] 张量，`hello_world_pypto_pro.py` 支持动态 `[rows, cols]` 形状：

- `hello_world.py`：PyPTO Tensor 编程方式。
- `hello_world_pypto_pro.py`：PyPTO Pro Tile 编程方式（`pypto_pro.language`）。

## 总览介绍

### PyPTO（Tensor 方式）

本样例通过一个简单的张量加法演示了 PyPTO 的完整开发流程：

- 使用 `@pypto.jit` 定义内核函数。
- 通过 PyTorch 张量创建输入数据。
- 调用 JIT 内核执行计算并验证结果。

### PyPTO Pro（Tile 方式）

`hello_world_pypto_pro.py` 是上述加法算子的 PyPTO Pro 对应实现：

- 在脚本中通过 `import pypto_pro.language as pl` 导入，并使用 `pypto_pro.language.jit` 定义 Kernel。
- 声明 `pl.DYNAMIC` 动态维度，使用固定 `[16, 64]` Vec Tile 沿行、列循环切分，并通过 `pl.set_validshape` 收窄尾块有效区域；同一份编译产物可处理任意 `[rows, cols]` 形状，测试覆盖多组形状。
- 通过 `torch.testing.assert_close` 与 eager `x + y` 对比验证结果。

## 代码结构

- **`hello_world.py`**: PyPTO Hello World 示例脚本，包含最基础的张量加法操作。
- **`hello_world_pypto_pro.py`**: PyPTO Pro Hello World 对应实现，包含动态 shape 的 Tile 分块加法 Kernel、环境与设备检查以及内联测试。

## 运行方法

### 环境准备

```bash
# 配置 CANN 环境变量
# 安装完成后请配置环境变量，请用户根据set_env.sh的实际路径执行如下命令。
# 上述环境变量配置只在当前窗口生效，用户可以按需将以上命令写入环境变量配置文件（如.bashrc文件）。

# 默认路径安装，以root用户为例（非root用户，将/usr/local替换为${HOME}）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 执行脚本

```bash
# 运行 Hello World 示例
python3 hello_world.py

# 以仿真模式运行
python3 hello_world.py --run_mode sim

# 运行 PyPTO Pro 版本（需要 NPU 与匹配的 PyPTO Pro 环境）
python3 hello_world_pypto_pro.py

# 指定设备 ID（默认读取 TILE_FWK_DEVICE_ID，未设置时为 0）
TILE_FWK_DEVICE_ID=0 python3 hello_world_pypto_pro.py --run_mode npu
```

PyPTO Pro 版本预期输出：

```text
Input shape: (64, 64)
Output shape: (64, 64)
Input shape: (65, 100)
Output shape: (65, 100)
Input shape: (7, 15)
Output shape: (7, 15)
PASS: PyPTO Pro hello world add_kernel completed successfully
```

## 注意事项

- PyPTO Pro 版本要求 Python 3.10+、可用的 `pypto_pro` 包以及 Ascend 950/960 系列 NPU；不支持 `--run_mode sim`（会打印 SKIP 并退出）。
- PyPTO Pro 版本首次运行会触发 JIT 编译，后续不同动态形状复用同一编译产物，耗时明显短于首次执行。
- 本样例是入门的第一步，完成后建议继续学习 [初级样例 (01_beginner)](../01_beginner/README.md)。
