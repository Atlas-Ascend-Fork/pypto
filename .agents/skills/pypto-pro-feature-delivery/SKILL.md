---
name: pypto-pro-feature-delivery
description: 为 PyPTO Pro 框架特性做需求分析、影响面与兼容性评估、接口和开发方案设计、特性正交检查，按需实现、分析 kernel 从 Host 调用到 Device 完成的运行时性能或补写 UT/ST。适用于 DSL、IR、Pass、后端、JIT 与设备交付的增量开发，提供可追溯的分析单、用例表和覆盖门禁。
---

# PyPTO Pro 特性增量交付

**[编码第一优先级](references/development-rules.md#编码第一优先级)** 以下两条对所有模块并列最高优先级。

1. 严格按本次任务和已确认的方案修改。范围外的问题（含已有 bug）只报告，未经开发者明确授权严禁修改。
2. 沿受支持的端到端路径核实实际行为，禁止为不可达或行为未定义的场景添加适配。

**[接口合理性优先于兼容性](references/development-rules.md#接口设计与兼容性)**。只有对外接口签名变化导致原本合法的旧代码无法编译，才判为不兼容，修改前须请开发者确认方案。签名未变的实现错误单独按功能缺陷处理。内部接口变更不涉及兼容性，但调用方改动较大时也必须先请开发者确认方案。

按交付范围产出**需求分析单**（阶段 0–5）、**代码改动**（阶段 6）和/或**用例集**（阶段 7–8）。共用编号，由 `scripts/check_analysis.py` 验模板结构、跨表关系与编号追溯（`PRA-001`~`PRA-014`），阶段 8 联动 `pypto-pro-test-audit`。

## 参考文件与加载时机

按阶段按需读取，**禁止预读全部文件**：

| 文件 | 用途 | 加载时机 |
|---|---|---|
| [templates/requirement-analysis.md](templates/requirement-analysis.md) | v2 需求分析单模板 | 阶段 0 开始时 |
| [references/competitor-research.md](references/competitor-research.md) | 四家竞品检索入口、结论口径与免调研条件 | 阶段 0 需调研时 |
| [references/architecture.md](references/architecture.md) | 主干七环节、架构与入口差异、函数和存储语义 | 阶段 1 模块判定时 |
| [references/frontend-contract.md](references/frontend-contract.md) | 前端与 Host 校验、9 类契约、聚合引用和跨核缓冲 | 阶段 2.1 前端拆解时 |
| [references/ir-impact.md](references/ir-impact.md) | IR 五段式排查、目标与 Pass 顺序、CCE 和独立 UCG-C++ | 阶段 3（仅涉及 IR/Pass/Codegen） |
| [scripts/feature_links.py](scripts/feature_links.py) + [references/feature-links.json](references/feature-links.json) | 特性双向耦合图谱（覆盖 `ORTH-01`~`30`，映射以词表为准） | 阶段 4 正交排查前运行 |
| [references/orthogonality.md](references/orthogonality.md) | `ORTH-01`~`30` 基线、作用域与控制流子表 | 阶段 4 核实源码时 |
| [scripts/check_analysis.py](scripts/check_analysis.py) + [references/analysis-rules.md](references/analysis-rules.md) | 确定性门禁（`PRA-001`~`PRA-014`）与引用规则 | 填表前查 `PRA-012`、`PRA-013` 和默认用例类型，阶段 2.2 查兼容性分析，阶段 5/7 跑门禁 |
| [references/development-rules.md](references/development-rules.md) | 兼容性复核、运行时性能分析、职责边界、后端指令契约与开发顺序 | 阶段 4/5 评估 `ORTH-16`、阶段 7 设计性能用例时按需查[运行时性能分析](references/development-rules.md#运行时性能分析)。阶段 6 按改动范围读取开发规则 |
| [templates/test-plan.md](templates/test-plan.md) + [references/test-design.md](references/test-design.md) + [references/case-library.md](references/case-library.md) | 用例模板、UT/ST 分层、精度防坑与场景库 | 阶段 7 设计/补写用例时 |
| [references/pypto_pro_development_guide.html](references/pypto_pro_development_guide.html) | 工程师通读示例手册与交互图谱（**仅人工查阅，Agent 流程勿读**） | 人工查阅时 |
| [../pypto-pro-test-audit/SKILL.md](../pypto-pro-test-audit/SKILL.md) | 代码 diff ↔ 测试覆盖与反模式扫描 | 阶段 8 交付自检时 |

## 范围路由与硬约束

未明确要求改生产代码时，默认停在分析或用例设计阶段：

| 用户请求 | 路径 | 完成标准 |
|---|---|---|
| 仅分析/评估/方案设计（默认起点） | 阶段 0–5 | 门禁退出码 0 的分析单与未决清单；不动生产代码 |
| 设计方案和用例表 | 阶段 0–5 → 7，明确要求审计已有代码时续至 8 | 用例标 `未执行`，联合门禁退出 0 并完成人工复核，指定审计时附结论 |
| 为已有实现补写测试 | 核对/补齐 0–5 → 7–8（契约不变可免调研） | 测试代码、联合门禁与阶段 8 审计；发现生产 bug 只报不改 |
| 明确要求开发交付 | 阶段 0–8 | 分析单、代码、兼容性回归与运行时性能结论、用例、实测日志与 `pypto-pro-test-audit` 结论 |

- **仓根执行**：核 `git rev-parse --show-toplevel`、`git status` 与工作区指引；改生产 C++ 按 [源码编译安装](../../../docs/zh/install/build_and_install.md) 重建安装，并按 `references/test-design.md` 在新进程核对加载的扩展路径。
- **对外文档只更新中文版**。修改 `docs/` 下的对外文档时，只改 `docs/zh/`，无需同步 `docs/en/`。面向使用接口的开发者，写清参数用途、默认行为和使用限制。
- **测试分层与配对**　按[用例设计规则](references/test-design.md)在 UT 中比对 IR 和生成代码。每份 `.cce` 都要配套并完整比对同一测试输入的 `.pypto`。ST 禁止断言 IR、CCE 或其他生成源码，即使同一用例也执行了上板验证。
- **不拍板、不造假**：缺关键契约先提问并继续独立调研，未定项标 `待确认` 并登记未决清单；禁删固定行/删表/填占位词过检、禁把未执行标 `通过`；实现漂移先改分析单。
- **门禁定位**：脚本仅验模板结构、指定跨表关系与编号覆盖（细则见 `references/analysis-rules.md`）；逐条对照需求和证据原文，核实现状、拟改行为、排除理由、豁免与实测日志，关键约束给区分新旧行为的反例。

## 最终分析报告

每次交付都在分析单「最终分析结论」和给用户的最终报告中分别写出以下两项。阶段 5 说明预计影响，阶段 6–8 用代码核对和实测结果更新。没有实测时明确标注静态推断和缺口。

- **兼容性结论**。对照 `COMP-*` 写明新旧公开签名、原样编译旧调用的结论和依据。若无法编译，指出引发错误的签名变化、受影响的写法、迁移方法和未决事项。
- **运行时 Host 侧性能分析结论**。对照 `ORTH-16` 说明每次启动增减的工作，分开报告首次调用与缓存命中、主机返回与设备完成的耗时。即使只改 Pass、Codegen 或设备代码，也要评估指令、同步和搬运变化对端到端耗时的影响。判定无影响须给出依据。必要劣化给出原因和缓解措施，严重劣化未消除不能判通过。

## 当前实现的核对入口

按分析单所列 SHA 复核以下分支。先查调用者和测试，再用图谱扩展候选。若工作区与基线不同，分别记录证据。

- **目标与生成** 从 `GetNpuArchSpec`、`_parse_target_programs` 和 `_codegen` 判断 `3510/9201` 分离核与 `5101` 统一核。单独判断 UCG-C++ 是否消费此 IR。SIMT 支持 `3510/9201`，区分独立 kernel、方括号启动的 VF 和直调 helper。
- **数据与同步** 分清 Tile 原地写、SSA 值、聚合存储引用。追踪 `pl.array(..., type=...)`、`@pl.struct`、`pl.copy` 的别名与寿命。涉及动态维时核 `TensorView` 归一化。跨核流水从 `pl.make_tensor_group`、`_cross_core_scanner.py` 查槽位与事件。
- **运行与交付** 先区分普通 SIMD 的原生绑定、独立 SIMT/AICPU 的 ctypes、OPC、`export_device` 和 `DeviceKernel`。检测链要核 C++ 回放与 Python 故障恢复，分开记录完整和部分证据。

## 阶段流程

| 阶段 | 动作 | 出口标准 |
|---|---|---|
| **0 需求契约** | 复制 `templates/requirement-analysis.md` 为 `分析单-<简称>.md`，填契约、基线 SHA、受影响接口（新增公开别名亦须调研），按 `references/competitor-research.md` 填竞品调研 | 契约可验收，竞品可复查或合规免调研（`PRA-014`） |
| **1 模块影响** | 读 `references/architecture.md`，沿调用链判 `MOD-01..11` | 「涉及」写明交付/独立验收责任；仅查阅填「不涉及」写清边界 |
| **2.1 前端契约** | 读 `references/frontend-contract.md`，按 9 类拆填 `PC/PD/RET-*` | 独立约束独立编号；未实现 sanitizer 不标已覆盖 |
| **2.2 兼容性分析** | 按[需求阶段的兼容性分析](references/analysis-rules.md#需求阶段的兼容性分析)逐项对照新旧签名，判断旧调用能否编译，填 `COMP-*` | 明确受影响的调用方、兼容性结论、迁移与验证方案。阶段 3–4 发现隐式影响时回填 |
| **3 IR 影响** | 涉及 IR/Pass/Codegen 时读 `references/ir-impact.md`，填 `IR-01..09`（否则写排除理由跳过） | 核反射与手写判等、属性、`io_text`、目标校验、`PGOVFRun`、同步和指令契约 |
| **4 特性正交** | 跑 `feature_links.py`（直接耦合 `--depth 1`，支持接口名和源码路径，需传导再 `--depth 2`），读 `references/orthogonality.md` 核码填 `ORTH-01..30`、`SCOPE/CF/PLAT/PREC/CROSS-*` | 每条 `CROSS-*` 关联 ≥2 个已标 `涉及` 的非 `CROSS` 项 |
| **5 分析门禁** | 跑分析门禁；涉及 IR 结构身份核阶段 3 同值与单字段异值观察 | 退出码 0，涉及项可验收，未决项已登记并暂停依赖实现 |
| **6 代码开发** | 读 `references/development-rules.md`，按涉及模块依赖顺序实现（支路从对应入口起）。改前做[兼容性分析](references/development-rules.md#代码开发中的兼容性分析)并记录性能基线，改后原样编译旧调用并做[运行时性能分析](references/development-rules.md#运行时性能分析) | 每项新增或修改的校验至少登记一条异常用例。将实现版本、真实 `file:line` 和验证结果追加到「说明」，保留「证据」基线定位 |
| **7 用例与门禁** | 复制 `templates/test-plan.md`，读 `references/test-design.md` 与 `case-library.md` 派生 `TC-*`，跑联合门禁 | 传任务范围参数退出码 0 并完成人工复核 |
| **8 交付自检** | 改动实现/测试或指定审计已有代码时，按范围跑 UT/ST 并留命令/退出码/日志，再调 `pypto-pro-test-audit`。仅设计且指定审计时只做静态审计 | 开发交付复核 `COMP-*` 与 `ORTH-16`。禁止严重性能劣化，必要开销须量化并解释。区分**实测结论**与**静态推导**，列清未决项、缺口与 `PTA-*` 结论 |

## 常用命令

替换示例文件名。命令在仓根以 Bash 执行。基于提交分析加 `--verify-source` 校验基线 SHA 与「证据」行号（格式见 [基线与证据核对](references/analysis-rules.md#基线与证据核对)）；阶段 6 后保留基线 SHA/行号，实现定位写入「说明」；若有涉及项仅能提供新增文件/外部资料/实测日志则省略 `--verify-source` 并人工核对。阶段 7/8 沿用同一组 `source_flags` 和 `scope_flags`（仅设计加 `--design-only`，仅 UT 加 `--ut-only`，已有实测省略 `--design-only`）。

```bash
analysis='分析单-example.md'
tests='用例表-example.md'
source_flags=(--verify-source)  # 无法逐项提供基线定位时改为空 ()
scope_flags=()                  # 仅设计 Host UT 时改为 (--design-only --ut-only)
# 阶段 4：双向特性联想（单起点默认 depth=2，多不同起点默认 1；--list 查表，--aliases 查别名）
python3 .agents/skills/pypto-pro-feature-delivery/scripts/feature_links.py --feature "pl.make_tensor_group" --feature "runtime/pipeline/_cross_core_scanner.py" --depth 1 --detail
# 阶段 5：基线分析单门禁（0 通过 / 1 内容缺漏或矛盾 / 2 参数或解析失败）
python3 .agents/skills/pypto-pro-feature-delivery/scripts/check_analysis.py --file "$analysis" "${source_flags[@]}" --summary
# 阶段 7：联合门禁
python3 .agents/skills/pypto-pro-feature-delivery/scripts/check_analysis.py --file "$analysis" --tests "$tests" "${source_flags[@]}" "${scope_flags[@]}" --summary
# 阶段 8：审计工作区改动（指定提交/文件时将 --diff 换为 --commit <SHA> 或 --files <路径...>）
python3 .agents/skills/pypto-pro-test-audit/scripts/scan_test_coverage.py --diff --analysis "$analysis" --tests "$tests" "${source_flags[@]}" "${scope_flags[@]}" --markdown
```

## 错误处理与维护

- **门禁退出 1**：按 `PRA-001`~`PRA-014`（`references/analysis-rules.md`）修复缺漏、跨表矛盾或未转义 `|`（写 `\|`）后重跑。
- **门禁退出 2**：读 stderr；报 `require --tests` 时补 `--tests "$tests"` 或去掉 `--design-only`/`--ut-only`；否则查路径、权限、UTF-8、未闭合围栏、重复二级标题或重复契约字段。
- **`feature_links.py` 退出 2**：保留已命中输出，核对 stderr 未命中项与 `--list`；接口区分大小写，文件按已登记路径或完整后缀匹配。未登记的入口需另查声明、实现和调用点；仅维护技能时才修改图谱。
- **维护与回归**：补维度→`orthogonality.md`/`case-library.md`（附 commit）；补规则→`analysis-rules.md`+`check_analysis.py`；改图谱→`feature-links.json`（保持双向对称与 `ORTH-01`~`30` 覆盖）后**必须同步 HTML 并跑自测**。先更新正文与 `data-feature` 表行，再同步内嵌数据。自测核对公开符号、源码入口、旧表兼容和 HTML 交互，安装 Node.js 后可执行交互测试：

```bash
python3 .agents/skills/pypto-pro-feature-delivery/scripts/feature_links.py --sync-html
python3 -B -m unittest discover -s .agents/skills/pypto-pro-feature-delivery/scripts -p 'test_*.py' -v
```
