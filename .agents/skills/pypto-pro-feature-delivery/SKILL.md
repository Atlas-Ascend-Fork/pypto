---
name: pypto-pro-feature-delivery
description: PyPTO Pro 特性增量交付技能：按用户范围产出经过结构完整、跨表一致性与编号追溯门禁校验的需求分析单（阶段 0-5）、代码实现（阶段 6）和/或分层测试用例（阶段 7-8），覆盖模块影响、前端 9 类参数契约、Pro IR 五段式接力、37 项特性双向正交图谱与 UT/ST 前后冒烟策略。每当用户提出需求分析、影响面评估、新接口或 op 设计、特性正交与交叉检查、UT/ST 用例设计与生成、验收清单整理、或担心特性改动漏改漏测时，都应立即使用本技能。触发词：需求分析、影响分析、特性正交、参数校验设计、用例设计、用例生成、验收清单、会不会漏、生成开发方案、feature delivery。
---

# PyPTO Pro 特性增量交付

按用户请求的交付范围产出**需求分析单**（阶段 0–5）、**代码改动**（阶段 6）和/或**用例集**（阶段 7–8）。所有分析项共用编号，由确定性脚本 `scripts/check_analysis.py` 校验结构完整、跨表逻辑一致（`PRA-001`~`PRA-013`）与编号追溯，并在阶段 8 联动 `pypto-pro-test-audit` 扫描代码 diff 与测试全面性。

## 参考文件与加载时机

按阶段按需读取，不要预读全部文件（以保持上下文精简、聚焦当前阶段）：

| 文件 | 用途 | 加载时机 |
|---|---|---|
| [templates/requirement-analysis.md](templates/requirement-analysis.md) | v2 需求分析单模板 | 阶段 0 开始时 |
| [references/architecture.md](references/architecture.md) | Pro 主干七环节、三条支路、函数机制与 SSA/Tile 语义 | 阶段 1 模块影响判定时 |
| [references/frontend-contract.md](references/frontend-contract.md) | 三层校验门、9 类参数契约与 sanitizer 可行性边界 | 阶段 2 前端契约拆解时 |
| [references/ir-impact.md](references/ir-impact.md) | Pro IR 五段式排查与硬契约（反射/ABI/kwargs/Pro Pass） | 阶段 3（仅当阶段 1 涉及 IR/Pass/Codegen 时读） |
| [scripts/feature_links.py](scripts/feature_links.py) + [references/feature-links.json](references/feature-links.json) | 37 项特性双向耦合图谱（100% 覆盖 `ORTH-01`~`30`）与源码/测试重点 | 阶段 4 特性正交排查前运行 |
| [references/orthogonality.md](references/orthogonality.md) | `ORTH-01`~`30` 正交基线、作用域子表与控制流子表 | 阶段 4 逐项核实源码时 |
| [scripts/check_analysis.py](scripts/check_analysis.py) + [references/analysis-rules.md](references/analysis-rules.md) | 分析单与用例表确定性门禁（`PRA-001`~`PRA-013`） | 阶段 5 与阶段 7 执行门禁时 |
| [references/development-rules.md](references/development-rules.md) | 三条代码质量底线（减腐化/减冗余/高可读）与开发顺序 | 阶段 6 代码开发前（仅开发任务读） |
| [templates/test-plan.md](templates/test-plan.md) + [references/test-design.md](references/test-design.md) + [references/case-library.md](references/case-library.md) | 用例模板、UT/ST 前后冒烟分层、精度防坑与场景库 | 阶段 7 设计/补写用例时 |
| [references/pypto_pro_development_guide.html](references/pypto_pro_development_guide.html) | 面向工程师通读的完整示例手册与 1.5.1 交互式特性交叉图谱 | 查阅深度正反示例或交互图谱时按需参考 |
| [../pypto-pro-test-audit/SKILL.md](../pypto-pro-test-audit/SKILL.md) | 提交前代码 diff ↔ 测试代码全面性与反模式扫描 | 阶段 8 交付自检时联动 |

## 范围路由与停止条件

根据用户意图选择对应路径（**未明确要求改生产代码时，默认停在分析或用例设计阶段**）：

| 用户请求 | 执行路径 | 停止与完成标准 |
|---|---|---|
| 仅分析、评估影响面或设计方案（默认推荐起点） | 阶段 0–5 | 交付通过门禁（退出码 0）的分析单与未决清单；不动生产代码 |
| 仅设计方案和用例表（不改代码） | 阶段 0–5 → 阶段 7 | 交付联合门禁（退出码 0）与人工复核后的分析单/用例表，用例标 `未执行`，跳过代码 diff 审计 |
| 为已有实现补写测试代码 | 核对/补齐阶段 0–5 → 阶段 7–8 | 交付测试代码、联合门禁与阶段 8 审计结论（`--diff` 或显式代码范围）；发现生产 bug 只报告不改生产代码 |
| 明确要求开发并交付特性 | 阶段 0–8 | 交付分析单、实现代码、用例、实测日志及 `pypto-pro-test-audit` 扫描结论 |

## 硬约束

- **在仓根执行**：先核对 `git rev-parse --show-toplevel`、`git status` 与工作区指引；纯分析与跑脚本无需 NPU，改生产 C++ 须重建并在新进程验证产物。
- **不拍板、不造假**：缺关键契约先提问并继续独立调研，定不下来填 `待确认`；严禁删固定行/删表过检查、严禁把未执行标 `通过`；实现与分析漂移时先改分析单。
- **门禁定位**：脚本通过仅保证结构完整、跨表不矛盾与编号覆盖，不证明业务结论正确、证据充分、豁免合理或测试已真实上板。

## 填表与门禁速记（避免首次返工）

- **契约字段**：`基线版本` 只填 7–40 位小写 commit SHA；`受影响接口` 填全名且不带 `()`，纯内部改动写 `不涉及公开接口：<原因>`。
- **三态与空值**：所有固定行必须保留并填 `涉及` / `不涉及` / `待确认`；`不涉及` 写一句具体排除理由（拒 `无`/`N/A`/`-`），无关列留空；单元格内 `|` 写 `\|`。
- **跨表一致性（`PRA-013`）**：`MOD-03` 涉及必有 `IR-*` 涉及/待确认；`MOD-04` 涉及必有 `IR-06` 涉及/待确认；`MOD-08/09/10/11` 分别与 `ORTH-03/24/13/30` 对齐；`ORTH-04/05/29` 涉及必有对应子表（`SCOPE-*`/`CF-*`/`PREC-*`）行涉及/待确认。
- **默认用例类型与豁免**：`PC/PD` 默认 `正向、边界、异常`，`SCOPE` 默认 `正向、异常`，`PREC` 默认 `精度`，`CROSS` 默认 `交叉`。省略某类或填 `不需要` 时，在 `豁免说明` 逐类写 `类型：原因` 并用分号 `；` 分隔。
- **未决清单（`PRA-005`）**：只能引用表态为 `待确认` 的 ID 且不可重复；若 `涉及` 项有局部未决子问题，拆成独立编号行标 `待确认` 再登记。
- **UT / ST 分层（`UT/ST` 列）**：优先用 `UT` 校验 IR 与 codegen 做到分支全覆盖；ST 关键上板场景标 `ST-前冒烟`，耗时 corner case 标 `ST-后冒烟`（亦兼容 `ST`）。

## 阶段流程

| 阶段 | 执行动作 | 可验证出口标准 |
|---|---|---|
| **0 需求契约** | 复制 `templates/requirement-analysis.md` 为 `分析单-<简称>.md`，填清一句话契约、明确不做、成功判据、SHA、受影响接口 | 他人仅看契约即可判定完成标准与验收方式 |
| **1 模块影响** | 读 `references/architecture.md`，自下而上判定 `MOD-01`..`MOD-11`（先查 IR/Pass/Codegen） | `涉及` 指到具体文件/符号，`不涉及` 写出排除机制 |
| **2 前端契约** | 读 `references/frontend-contract.md`，按 9 类校验拆填 `PC-*`/`PD-*`、`RET-*`、`COMP-*` | 每个独立约束独立编号；未实现的 sanitizer 检测不标已覆盖 |
| **3 IR 影响** | 若涉及 IR/Pass/Codegen 读 `references/ir-impact.md`，按五段填 `IR-01`..`IR-09`（不涉及则写排除理由跳过） | `GetFieldDescriptors`、canonical `int64_t` kwargs、Pro 内置 Pass 及 SIMD Tile VF 按需 `PGOVFRun` 插件均核实 |
| **4 特性正交** | 跑 `scripts/feature_links.py --feature <词> --detail`，读 `references/orthogonality.md` 逐行核对源码填 `ORTH-01`..`30`、`SCOPE-*`、`CF-*`、`PLAT-*`、`PREC-*`、`CROSS-*` | 每条 `CROSS-*` 至少关联 2 个已标 `涉及` 的非 `CROSS` 项 |
| **5 分析门禁** | 跑 `check_analysis.py --file <分析单> --summary` 至退出码 0，核对未决清单并暂停依赖未定契约的实现 | 退出码 0；**纯分析任务在此停止交付** |
| **6 代码开发** | 读 `references/development-rules.md`，按 `MOD-02/03 → 04 → 05` 逐项实现，守住减腐化/减冗余/高可读三条底线 | 每加校验同步登记用例；分析单回填真实 `file:line` |
| **7 用例与联合门禁** | 复制 `templates/test-plan.md`，读 `references/test-design.md` 与 `case-library.md` 派生 `TC-*`，分清 `UT` / `ST-前冒烟` / `ST-后冒烟` 与完整 golden，跑联合门禁 | `check_analysis.py --file <分析单> --tests <用例表> --summary` 退出码 0；**仅设计用例表任务经人工复核在此停止交付** |
| **8 交付自检** | 本次修改了实现或测试代码，或任务指定了待审计的已有代码范围时，按工作区指引运行 UT/ST 并留存命令、退出码及日志。调用 `pypto-pro-test-audit` 审计工作区代码改动（`--diff`）或指定范围（`--files` / `--commit`）的测试覆盖 | 明确区分**实测结论**与**静态推导**，列清未决项、验证缺口与 `PTA-*` 审计结论 |

## 常用命令

```bash
# 阶段 4：双向特性联想并输出源码入口、踩坑与测试重点（--list 查全表，--aliases 查别名）
python3 .agents/skills/pypto-pro-feature-delivery/scripts/feature_links.py --feature "tile layout" --feature "fp8" --detail

# 阶段 5：分析单门禁 + 覆盖摘要（退出 0 通过 / 1 内容缺漏或跨表矛盾 / 2 读取解析失败）
python3 .agents/skills/pypto-pro-feature-delivery/scripts/check_analysis.py --file <分析单路径> --summary

# 阶段 7：分析单 + 用例表联合门禁。仅交付设计表时，门禁通过并完成人工复核即交付。
python3 .agents/skills/pypto-pro-feature-delivery/scripts/check_analysis.py --file <分析单路径> --tests <用例表路径> --summary

# 阶段 8：以下命令审计本次工作区代码改动。审计指定提交或文件时，将 --diff 替换为 --commit <SHA> 或 --files <路径...>。
python3 .agents/skills/pypto-pro-test-audit/scripts/scan_test_coverage.py --diff --analysis <分析单路径> --tests <用例表路径> --markdown
```

## 错误处理与失败恢复

- **门禁返回退出码 1**：逐条按 `PRA-001`~`PRA-013` 修复内容缺漏、跨表矛盾或单元格未转义的 `|`（列数不匹配报 `PRA-003`，需写 `\|`）后重跑，禁止通过删行、删表或填占位词（`无`/`N/A`/`TODO`）绕过检查。
- **门禁返回退出码 2**：检查文件读取权限、UTF-8 编码、未闭合代码围栏、重复二级标题或重复契约字段。
- **`feature_links.py` 报未找到特性**：先执行 `--list` 核对词表；确属 Pro 新增独立特性时，在 `references/feature-links.json` 补充双向边、源码入口与 `ORTH-*` 映射后再执行。
- **需求契约关键项未定**：在对应分析项填 `待确认` 并完整登记「未决清单」，向用户提问澄清，同时继续推进不依赖该未决项的独立分析或验证。

## 维护与回归

漏检补齐路径：检查维度 → `references/orthogonality.md` / `case-library.md`（附 commit）；硬规则 → `references/analysis-rules.md` + `scripts/check_analysis.py`；关联边 → `references/feature-links.json`（保持 100% 双向对称与 `ORTH-01`~`30` 全覆盖）。修改脚本或配置后运行：

```bash
python3 -m unittest discover -s .agents/skills/pypto-pro-feature-delivery/scripts -p 'test_*.py' -v
```
