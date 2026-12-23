# SuperKernel 样例 (SuperKernel Sample)

本示例展示 PyPTO Pro 在 **SIMD（Tile）** 编程方式下使用 **SuperKernel（SK）** 的最小用法。

目录内提供两个版本：

- `superkernel.py`：PyPTO Pro SIMD `exp` 子核 + torch 原生 `+ 1.0` 子核的融合示例。
- `superkernel_pypto_pro.py`：两个 PyPTO Pro SIMD 子核（`exp` + `add_one`）的融合示例，演示 Early-Start 配对（`CAP_1_EARLY_START_WAIT` / `CAP_2_EARLY_START_SET`）与图侧 `early_start` 配置。

## 总览介绍

SuperKernel 是一种算子二进制融合技术：图编译阶段把多个已编译的子核函数融合成一个超级核函数，减少任务调度与下发开销。PyPTO Pro 通过 `@pypto_pro.language.jit(sk_cap=...)` 在生成的 `call_kernel.cpp` 中增加 `__sk__` 入口和 `SK_BIND` 记录，使 kernel 可以被 SuperKernel 融合。

## 样例代码特性

- **PyPTO Pro 脚本**：使用 `import pypto_pro.language as pl`，与 `pypto`（tensor API）示例区分。
- **SIMD（Tile）核函数**：在 `with pypto_pro.language.section_vector():` 中使用 `pypto_pro.language.load` / `pypto_pro.language.exp` / `pypto_pro.language.store`，并通过 `pypto_pro.language.get_block_num()` / `pypto_pro.language.get_block_idx()` 按核切分行块。
- **SK 绑定**：`@pypto_pro.language.jit(auto_mutex=True, sk_cap=pypto_pro.language.SkCap.CAP_4_DISABLE_DCCI_ALL)` 生成 `__sk__` 入口与 `SK_BIND` 记录；普通 `__global__` 入口保留用于非融合场景。
- **与 torch 算子融合**：kernel 通过 `torch.library.custom_op` 暴露给 `torch.compile`，与 `+ 1.0` 一起经 `npugraph_ex` 后端、开启 `super_kernel_optimize` 后融合为一个超级核。
- **PyPTO Pro 算子对应（Early-Start）**：`superkernel_pypto_pro.py` 使用两个 PyPTO Pro 子核——生产者 `exp_tile_kernel`（`CAP_2_EARLY_START_SET | CAP_4_DISABLE_DCCI_ALL`，在最后一次 `pl.store` 后调用 `pl.system.set_next_task_start`）与消费者 `add_one_tile_kernel`（`CAP_1_EARLY_START_WAIT | CAP_4_DISABLE_DCCI_ALL`，在读取前序输出的 `pl.load` 之前调用 `pl.system.wait_pre_task_end`），图侧通过 `super_kernel_optimize_options={"early_start": 1}` 启用 Early-Start。
- **动态形状（PyPTO Pro 版）**：`superkernel_pypto_pro.py` 的两个子核声明 `pl.DYNAMIC` 的 `rows`/`cols`，按 row tile 切分并用 `set_validshape` 收窄每个 tile，同一份编译产物可处理任意 `rows`、`cols <= MAX_N` 的形状；测试覆盖多组形状，融合与 Early-Start 校验在基线形状上执行。
- **精度与融合校验**：融合后的结果与 eager `torch.exp(x) + 1` 对比；profiler 校验融合为单个 SuperKernel 任务，且 `superkernel_pypto_pro.py` 额外校验任务包含 Early-Start 入口。

## 代码结构

- **`superkernel.py`**：
  - `exp_tile_kernel`：SIMD（Tile）逐元素 `exp` kernel，`sk_cap=pypto_pro.language.SkCap.CAP_4_DISABLE_DCCI_ALL`。
  - `_exp`：包装为 `torch.library.custom_op` 的 PyPTO Pro 子核。
  - `ExpAddOne`：PyPTO Pro 子核 + torch `+ 1.0` 的执行模型。
  - `test_superkernel`：预热、`torch.compile`（SuperKernel 开启）、精度校验，并通过 profiler 校验融合为单个 SuperKernel 任务（包含 exp 与 Add 子核）。
- **`superkernel_pypto_pro.py`**：
  - `exp_tile_kernel`：PyPTO Pro SIMD 逐元素 `exp` kernel（生产者），`sk_cap=CAP_2_EARLY_START_SET | CAP_4_DISABLE_DCCI_ALL`，循环结束后调用 `set_next_task_start`。
  - `add_one_tile_kernel`：PyPTO Pro SIMD 逐元素 `+ 1` kernel（消费者），`sk_cap=CAP_1_EARLY_START_WAIT | CAP_4_DISABLE_DCCI_ALL`，循环前调用 `wait_pre_task_end`。
  - `_exp` / `_add_one`：分别包装为 `torch.library.custom_op` 的 PyPTO Pro 子核。
  - `ExpAddOnePro`：两个 PyPTO Pro 子核（`exp` + `add_one`）的执行模型。
  - `test_superkernel_pro`：预热两个子核、`torch.compile`（SuperKernel + `early_start` 开启）、精度校验，以及 profiler 融合与 Early-Start 任务校验。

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
python3 examples/03_advanced/superkernel/superkernel.py

# 运行 PyPTO Pro Early-Start 进阶版本
python3 examples/03_advanced/superkernel/superkernel_pypto_pro.py
```

### 预期输出

```text
Input shape: (1024, 512)
Output shape: (1024, 512)
Input shape: (1024, 512)
Output shape: (1024, 512)
Input shape: (35, 100)
Output shape: (35, 100)
Input shape: (70, 512)
Output shape: (70, 512)
PASS: SuperKernel example passed (sk_cap=CAP_4_DISABLE_DCCI_ALL, SIMD Tile exp + torch add)
PASS: SuperKernel PyPTO Pro early-start example passed (exp + add_one)
```

## 注意事项

- 本示例依赖支持 SuperKernel 的 CANN / torch_npu 版本；`npugraph_ex` 后端或 `super_kernel_optimize` 不可用时无法完成融合。
- 融合校验依赖 `torch_npu.profiler`；若 profiler 导出失败（例如 CANN profiler 内部错误、共享环境冲突），测试会重试后打印 `WARN` 并跳过融合断言，不判失败。
- 首次运行会触发 JIT 编译，耗时明显长于后续执行。
- 若需关闭 SK 做对照，可将 `sk_cap` 参数去掉，并把 `super_kernel_optimize` 置为 `False`。
- Early-Start 需两侧配套：`sk_cap` 能力位要与实际调用匹配，图侧需设置 `super_kernel_optimize_options={"early_start": 1}`；未融合或未启用 `early_start` 时 `set_next_task_start` / `wait_pre_task_end` 为空操作；每个核、每个 TilingKey 分支只调用一次，放在 tile 循环外。
- 本示例的 `exp → add_one` 链较短，重点展示 Early-Start 配对写法与图侧配置；实际重叠收益取决于算子在 set 之后 / wait 之前是否有可并行的工作。
- `superkernel_pypto_pro.py` 需要 Python 3.10+、支持 `pl.jit(sk_cap=...)` 的 PyPTO Pro 构建以及 Ascend 950 系列 NPU。
