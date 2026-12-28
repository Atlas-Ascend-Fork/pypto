---
name: pypto-pro-test-audit
description: 扫描并审计 PyPTO Pro 改动对应的 UT/ST 与 C++ 测试是否全面、是否命中高风险特性交叉盲区、以及是否存在伪通过或反模式断言，产出带优先级补测清单的结构化审计报告。每当用户准备提交 PR、修改 PyPTO Pro 代码后想检查用例是否漏测、评估 UT/ST 分层与前冒烟/后冒烟覆盖、审计测试代码质量、或核对用例与需求分析单是否闭环时，都应立即使用本技能。触发词：扫描用例、用例是否全面、漏测检查、测试审计、测试覆盖扫描、UT ST 审计、补测清单、test audit、test coverage audit。
---

# PyPTO Pro 用例全面性扫描与审计

基于代码改动（git diff / commit / 指定文件）与测试文件，结合确定性扫描脚本 `scripts/scan_test_coverage.py` 与特性关联图谱，系统识别漏测维度、高风险特性交叉盲区与伪通过断言，产出可直接落地的补测清单。默认只读审计，不自动修改生产代码或测试代码。

## 参考文件与加载时机

| 文件 | 用途 | 加载时机 |
|---|---|---|
| [scripts/scan_test_coverage.py](scripts/scan_test_coverage.py) | 确定性扫描 git diff / commit / 文件列表，映射改动层与耦合特性，检出 `PTA-001`~`PTA-012` 缺口与反模式 | 第 1 阶段执行 |
| [references/audit-rubric.md](references/audit-rubric.md) | 8 大审计维度、12 条规则（`PTA-001`~`PTA-012`）判据及 UT / ST 前冒烟 / 后冒烟分层标准 | 第 2 阶段语义补审前读取 |
| [references/anti-patterns.md](references/anti-patterns.md) | PyPTO Pro 测试伪通过与反模式正反例对照（子串断言、`equal_nan` 遮蔽、无合法对照等） | 第 2 阶段检出反模式或编写整改建议时读取 |
| [templates/audit-report.md](templates/audit-report.md) | 结构化审计报告模板 | 第 3 阶段产出报告前读取 |
| [../pypto-pro-feature-delivery/references/feature-links.json](../pypto-pro-feature-delivery/references/feature-links.json) | PyPTO Pro 特性双向耦合图谱与交叉测试重点 | 第 1 阶段由扫描脚本自动读取，第 2 阶段按需复核 |

## 审计输入与默认模式

根据用户场景选择一种输入模式（**默认推荐 `--diff`**，自动扫描当前工作区改动）：

- **工作区改动（默认推荐）**：`--diff`（扫描 `HEAD` 至工作区的未提交改动，含未跟踪测试文件）
- **暂存区提交前扫描**：`--staged`（仅扫描 `git diff --cached`，适合提交前 2 分钟门禁）
- **历史提交或 PR 分支**：`--commit <sha>` 或 `--base <ref>`（如 `--base origin/master`）
- **显式文件集合**：`--files <路径1> <路径2> ...`（离线扫描指定源码与测试文件）
- **可选分析单联动**　传入 `--analysis <分析单.md>`，有用例表时同时加 `--tests <用例表.md>`。沿用阶段 7 的范围选项，按任务选择 `--design-only`（仅设计）、`--ut-only`（仅 UT）或两者组合。需要校验基线证据时带上 `--verify-source`。这些选项只对本次调用生效。检查报告的「联动门禁选项」或 JSON 的 `delivery_flags`，确认范围与阶段 7 一致。

## 工作流程

按以下 3 个阶段顺序执行，每一阶段必须满足出口标准后再进入下一阶段。

### 第 1 阶段：确定性扫描与改动面映射

在仓库根目录执行扫描脚本，因为规则 `PTA-001`~`PTA-012`、AST 测试断言分析和 `feature-links.json` 关联推导必须依赖确定性脚本，避免人工漏看文件或凭直觉遗漏反模式：

```bash
# 默认推荐：扫描当前工作区相对 HEAD 的全部改动
python3 .agents/skills/pypto-pro-test-audit/scripts/scan_test_coverage.py --diff --markdown

# 提交前仅扫暂存区
python3 .agents/skills/pypto-pro-test-audit/scripts/scan_test_coverage.py --staged --markdown

# 扫描指定提交或相对基线分支的改动（可加 --json 便于程序消费）
python3 .agents/skills/pypto-pro-test-audit/scripts/scan_test_coverage.py --commit <sha> --markdown
python3 .agents/skills/pypto-pro-test-audit/scripts/scan_test_coverage.py --base origin/master --json
```

**出口标准**：成功获得脚本退出码（`0` 无阻断缺口、`1` 存在 `S0/S1` 缺口）以及改动层级、涉及特性节点、1 阶耦合盲区和 `PTA-*` findings 列表。

### 第 2 阶段：语义深度补审（脚本无法替代的部分）

读取 [references/audit-rubric.md](references/audit-rubric.md)（命中反模式时同步读取 [references/anti-patterns.md](references/anti-patterns.md)），针对第 1 阶段输出的改动文件和测试文件，逐一核实脚本无法静态判断的语义盲点：

1. **参数校验三态与 9 类约束**：核对新增/修改参数是否覆盖合法、边界（`L-1/L/U/U+1`、对齐 `kA±1`、窄化前越界）与异常三态；每个独立约束是否单独建例而非混在一起。
2. **VF / Tile / SSA 专项**：核对是否覆盖寄存器角色隔离、mask 尾 lane、Tile 物理对齐/footprint、`reinterpret` 多列 mutex，以及 Tile 原地写 vs Scalar/VF/SIMT SSA 控制流语义。
3. **精度定向输入**：核对是否避开了全 0/全 1/无 seed 随机数组，是否覆盖 `±0` 符号位、双侧 NaN、`.5` 半值舍入与饱和分离、唯一坐标编码 + 保护区哨兵、独立 CPU 基准。
4. **特性交叉盲区**：逐条核查第 1 阶段从 `feature-links.json` 推导出的 1 阶高度关联特性，判定每个关联特性在本次改动下是「已覆盖 / 需补测 / 不涉及（附源码依据）」。
5. **UT / ST 分层与前/后冒烟归属**：确认 IR 与 codegen 分支优先由 UT 做到全覆盖；关键端到端路径由 ST 上板验证并归入**前冒烟**，耗时的 corner case 归入**后冒烟**，不把纯 UT 误标为 ST，也不把低价值组合堆进前冒烟。
   按[测试检视规则](../pypto-pro-code-review/references/test.md)逐项追踪断言。ST 禁止直接或间接断言 IR、CCE 及其他生成源码。每份 `.cce` 都须有同一测试输入的 `.pypto`，核实 UT 实际完整比对了两者。

**出口标准**：所有改动文件对应的业务分支与 1 阶高耦合特性均有明确证据支撑的判定结论，且每一条语义缺口都指明具体源码位置与缺失场景。

### 第 3 阶段：输出结构化审计报告

读取 [templates/audit-report.md](templates/audit-report.md)，整合第 1 阶段脚本结果与第 2 阶段语义补审，输出完整审计报告。报告必须明确给出以下 6 项：

1. **审计结论与分级统计**：`PASS / NEED_TESTS / BLOCKED`（存在 `S0/S1` 未关闭缺口时必须为 `BLOCKED` 或 `NEED_TESTS`），列明 `S0/S1/S2` 计数与实测命令。
2. **改动层级 ↔ 测试层级映射表**：逐层列出触及的 `MOD-*`、对应已有测试文件及缺失层（C++ UT / Python Parser·IR·Codegen UT / ST 前冒烟 / ST 后冒烟）。
3. **自动扫描 findings（`PTA-*`）**：逐条列出文件、行号、规则编号与具体证据，不隐藏任何脚本报错。
4. **语义漏测清单（按 8 大维度）**：指出遗漏的参数边界、作用域对照、精度定向输入、控制流/SSA 场景及 UT/ST 分层建议。
5. **特性交叉盲区评估表**：列出由 `feature-links.json` 推导的 1 阶关联特性及其 `ORTH-*` 编号、判定态度与补测建议。
6. **按优先级排序的可执行补测清单**：每条补测项写明目标文件、归属层级（`UT` / `ST-前冒烟` / `ST-后冒烟`）、具体输入与断言方式。

**完成标准**：报告包含上述全部 6 项，每条发现均有具体文件/行号证据，明确区分「脚本实测结论」与「语义推断」，且未擅自修改仓内文件（除非用户额外要求按清单补写测试）。

## 错误处理与失败恢复

- **工作区无改动（`--diff` / `--staged` 为空）**：脚本返回退出码 `2` 并提示空 diff；立即向用户确认改用 `--commit <sha>`、`--base <ref>` 或 `--files <paths>`。
- **`feature-links.json` 不可读或格式异常**：脚本返回退出码 `2` 并打印错误路径到 stderr；修复或显式传入 `--feature-links <path>` 后重跑，不得忽略图谱失败假装通过。
- **测试文件存在 Python 语法错误**：脚本在对应文件记录 `PTA-001` 语法解析警告并继续扫描其余文件，在报告中明确标注该文件未完成 AST 审查。
- **联动参数错误**　`--tests` 和 `--verify-source` 依赖 `--analysis`，`--design-only` 和 `--ut-only` 依赖 `--tests`。缺少依赖时退出 2，按 stderr 补齐参数。分析单或用例表检查失败见 `PTA-011`。

## 维护与回归

修改扫描规则或脚本后，在仓库根目录运行单元测试验证全部规则正反用例：

```bash
python3 -m unittest discover -s .agents/skills/pypto-pro-test-audit/scripts -p 'test_*.py' -v
```
