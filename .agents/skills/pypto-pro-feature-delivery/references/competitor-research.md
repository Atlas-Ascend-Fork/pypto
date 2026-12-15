# 竞品实现调研指南（阶段 0）

- **免调研条件**：纯内部重构或仅补测既有实现且公开契约不变时，保留章节、表头与四家名，`受影响接口` 填 `不涉及公开接口：<改动>`，`PyPTO Pro 取舍` 填 `免调研：<原因及仓内依据>`，未调研行只留竞品名。
- **检索方法**：从成功判据提取行为/条件/可观察结果，用接口名、同义词与底层原语查找（如尾块搜 `mask`/`padding`/`boundary_check`，核对越界是否访存及返回值）。优先用用户指定版本或本地检出，否则查上游仓库与官方文档：

| 竞品 | 追实现入口 |
|---|---|
| CuTe DSL | `cutlass.cute` Python 接口 → CuTe 操作及同 layout/copy atom 调用点，[NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass) |
| cuTile | `cuda.tile` 接口 → 参数校验、Tile IR 与对应测试，[NVIDIA cuTile Python](https://github.com/NVIDIA/cutile-python) |
| Triton | `triton.language` → 语义检查、Triton IR；硬件相关查后端降级与测试，[Triton 源码](https://github.com/triton-lang/triton) |
| CANNBot-DSL | API 索引 → `cannbotdsl` 接口、`samples/` 算子与 `test/` 预期；内部机制查同版发行包，[CANNBot-DSL 仓库](https://gitcode.com/cann/cannbot-dsl/tree/master) |

- **结论口径**：
  - `已找到实现`：版本/commit + 源码文件与符号（或固定 commit 链接）+ 满足判据的逻辑；多原语组合须列组合方式与额外约束。
  - `仅文档或样例`：标明可确认行为及未核实实现层（算子写法需求中完整计算样例可作实现证据）。
  - `未找到`：记录已查版本、目录与关键词。
  - `无法核实`：源码不可访问时注明原因。
  - `明确不支持`：仅同版本文档明确限制或代码显式拒绝时使用。
- **取舍**：写清可借鉴的契约/思路/边界用例及执行域、内存布局或硬件差异影响，并带入后续模块/参数/用例分析；缺竞品证据时继续按 PyPTO Pro 需求与源码分析。
