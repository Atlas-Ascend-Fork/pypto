# Softmax 算子开发样例

本样例展示了如何使用 PyPTO 框架从底层逻辑开始实现一个高效的 Softmax 算子。

目录内提供两个版本：

- `softmax.py`：PyPTO Tensor 编程方式。
- `softmax_pypto_pro.py`：PyPTO Pro Tile 编程方式，使用显式 Vec Tile / TileGroup 实现相同算子的 `dim=-1` 行级 Softmax（`softmax_kernel`），并提供基于 VF 寄存器 API 的 `softmax_vf_kernel`（`pypto_pro.language.Vf`）实现；由于 Pro Tile 为二维，将前导维展平为 `[rows, cols]` 处理（例如 `(32, 32, 1, 256)` 展平为 `[1024, 256]`），且两个维度都声明为 `pl.DYNAMIC`，同一份编译产物可处理任意 `cols <= 512` 的形状。

## 总览介绍

Softmax 是深度学习中极其常用的算子，尤其在 Attention 机制中。本样例详细介绍了以下实现步骤：
- **数值稳定的计算策略**: 通过减去最大值（Max Subtraction）防止指数运算溢出。
- **动态形状支持**: 处理不固定的 Batch Size。
- **显式分块 (Tiling) 配置**: 优化 NPU 硬件执行效率。
- **内核循环处理**: 在内核中通过循环遍历不同的数据分块。

## 核心算法实现

### 1. 核心计算逻辑 (`softmax_core`)

```python
def softmax_core(x: pypto.Tensor) -> pypto.Tensor:
    # 找到最后维度的最大值
    row_max = pypto.amax(x, dim=-1, keepdim=True)
    # 减去最大值，保证数值稳定性
    sub = x - row_max
    # 计算指数
    exp = pypto.exp(sub)
    # 计算指数之和
    esum = pypto.sum(exp, dim=-1, keepdim=True)
    # 归一化
    return exp / esum
```

### 2. JIT 内核封装 (`softmax_kernel`)

内核函数负责管理 Tiling 和循环：

```python
@pypto.frontend.jit
def softmax_kernel(
    x: pypto.Tensor(x_shape, pypto.DT_FP32),
):
    # 设置 Tiling 形状
    pypto.set_vec_tile_shapes(1, 4, 1, 64)
    # 使用 pypto.loop 处理数据分块
    for idx in pypto.loop(b_loop):
        # ... 视图划分与计算 ...
```

## 代码文件说明

- **`softmax.py`**: 包含完整的 Softmax 实现代码及测试验证逻辑。
- **`softmax_pypto_pro.py`**: PyPTO Pro 对应实现，包含动态 shape 的 Tile-op 版 `softmax_kernel` 与 VF 版 `softmax_vf_kernel`、`--list` / 用例选择 CLI 以及多组形状下与 `torch.softmax` 的精度对比测试。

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
python3 softmax.py

# 运行 PyPTO Pro 版本（需要 NPU 与匹配的 PyPTO Pro 环境）
python3 softmax_pypto_pro.py

# 列出 PyPTO Pro 版本的样例
python3 softmax_pypto_pro.py --list

# 单独运行 VF 版 Softmax 用例
python3 softmax_pypto_pro.py softmax::test_softmax_vf
```

## Profiling

使用 `msprof op` 对 `(1024, 256)`（由 `(32, 32, 1, 256)` 展平）、FP32、`BLOCK_DIM=1` 的两个 kernel 进行算子级 profiling。`runner.py` 负责构造 `[1024, 256]` 输入、预热目标 kernel 5 次后连续调用 5 次；`--kernel-name` 需匹配编译后的 kernel 符号（如 `*softmax_kernel*` / `*softmax_vf_kernel*`），并使用 `--replay-mode=application` 获取稳态性能：

```bash
msprof op --output=./prof_tile --aic-metrics=PipeUtilization --replay-mode=application \
  --kernel-name="*softmax_kernel*" --launch-skip-before-match=5 --launch-count=5 \
  python3 runner.py

msprof op --output=./prof_vf --aic-metrics=PipeUtilization --replay-mode=application \
  --kernel-name="*softmax_vf_kernel*" --launch-skip-before-match=5 --launch-count=5 \
  python3 runner.py
```

### Tile-op vs VF 性能

在 `(1024, 256)`（由 `(32, 32, 1, 256)` 展平）、FP32、`BLOCK_DIM=1` 下，使用 `msprof op --replay-mode=application` 采集 5 次取中位数：

| 实现 | Task Duration (us) | aiv_vec_time (us) | aiv_vec_ratio |
|---|---:|---:|---:|
| Tile-op `softmax_kernel` | 75.50 | 61.52 | 82.3% |
| VF `softmax_vf_kernel` | **28.03** | **26.58** | **97.5%** |
| Speedup | **2.69×** | 2.31× | — |

```text
Tile-op softmax_kernel  |#######################################| 75.50 us
VF softmax_vf_kernel    |############## 28.03 us  (2.69x faster)
```

需要采集流水时间线时，将 `--aic-metrics=PipeUtilization` 换为 `PipeTimeline`（`--launch-count=1`），生成的 `trace.json` 可在 Perfetto 中查看。下图对比了 `(1024, 256)` 下 tile 版与 VF 版的流水时序（`PipeTimeline`，`BLOCK_DIM=1`；PMU Task Duration：tile 75.50 µs，VF 28.03 µs）：

![Softmax pipeline timeline: tile vs VF](figures/softmax_pipeline_compare.svg)

## 关键特性

- **数值稳定性**: 通过 `amax` 和 `sub` 组合实现，这是在 NPU 上开发高性能激活算子的标准实践。
- **与 PyTorch 验证**: 实现结果通过 `assert_allclose` 与 `torch.softmax` 进行比对。
- **高性能 Tiling**: 展示了如何针对向量处理单元（Vector Core）配置最佳的计算分块。

## 注意事项

- 算子的性能高度依赖于 `set_vec_tile_shapes` 的设置，建议根据实际的隐层维度（Hidden Size）进行调优。
- 本样例展示的是在 dim=-1 上的 Softmax，如需在其他维度计算，需相应调整 `amax` 和 `sum` 的维度参数。
- PyPTO Pro 版本要求 Python 3.10+、可用的 `pypto_pro` 包以及 Ascend 950/960 系列 NPU；不支持 `--run_mode sim`（会打印 SKIP 并退出）。
- PyPTO Pro Tile 为二维，Pro 版本将前导维展平为 `[rows, cols]` 处理最后一维 Softmax（例如 `(32, 32, 1, 256)` 按 `[1024, 256]` 处理）。Kernel 两个维度均为 `pl.DYNAMIC`，并通过 `set_validshape` 收窄每个 Tile 的有效范围，因此同一份编译产物可运行所有测试形状（`cols <= 512`）；首次运行会触发 JIT 编译，耗时明显长于后续执行。
