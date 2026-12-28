---
name: pypto-pro-feature-delivery
description: PyPTO Pro 特性增量交付技能：按用户范围产出经过结构完整、跨表一致性与编号追溯门禁校验的需求分析单（阶段 0-5）、代码实现（阶段 6）和/或分层测试用例（阶段 7-8），覆盖模块影响、前端 9 类参数契约、Pro IR 五段式接力、特性双向正交图谱与 UT/ST 前后冒烟策略。每当用户提出需求分析、影响面评估、新接口或 op 设计、特性正交与交叉检查、UT/ST 用例设计与生成、验收清单整理、或担心特性改动漏改漏测时，都应立即使用本技能。触发词：需求分析、影响分析、特性正交、参数校验设计、用例设计、用例生成、验收清单、会不会漏、生成开发方案、feature delivery。
---

# PyPTO Pro 特性增量交付

**[编码第一优先级](references/development-rules.md#编码第一优先级)** 以下两条对所有模块并列最高优先级。

1. 严格按本次任务和已确认的方案修改。范围外的问题（含已有 bug）只报告，未经开发者明确授权严禁修改。
2. 沿受支持的端到端路径核实实际行为，禁止为不可达或行为未定义的场景添加适配。

**[接口合理性优先于兼容性](references/development-rules.md#接口设计与兼容性)**。对外 API 的任何不兼容变更，都必须先请开发者确认方案。内部接口变更不涉及兼容性，但调用方改动较大时也必须先请开发者确认方案。

按交付范围产出**需求分析单**（阶段 0–5）、**代码改动**（阶段 6）和/或**用例集**（阶段 7–8）。共用编号，由 `scripts/check_analysis.py` 验模板结构、跨表关系与编号追溯（`PRA-001`~`PRA-014`），阶段 8 联动 `pypto-pro-test-audit`。

## 参考文件与加载时机

按阶段按需读取，**禁止预读全部文件**：

| 文件 | 用途 | 加载时机 |
|---|---|---|
| [templates/requirement-analysis.md](templates/requirement-analysis.md) | v2 需求分析单模板 | 阶段 0 开始时 |
| [references/competitor-research.md](references/competitor-research.md) | 四家竞品检索入口、结论口径与免调研条件 | 阶段 0 需调研时 |
| [references/architecture.md](references/architecture.md) | 主干七环节、三条支路、函数机制与数据语义 | 阶段 1 模块判定时 |
| [references/frontend-contract.md](references/frontend-contract.md) | 前端三层+Host 校验、9 类契约与错误类 | 阶段 2 前端拆解时 |
| [references/ir-impact.md](references/ir-impact.md) | Pro IR 五段式排查与反射/ABI/Pass 契约 | 阶段 3（仅涉及 IR/Pass/Codegen） |
| [scripts/feature_links.py](scripts/feature_links.py) + [references/feature-links.json](references/feature-links.json) | 特性双向耦合图谱（覆盖 `ORTH-01`~`30`，映射以词表为准） | 阶段 4 正交排查前运行 |
| [references/orthogonality.md](references/orthogonality.md) | `ORTH-01`~`30` 基线、作用域与控制流子表 | 阶段 4 核实源码时 |
| [scripts/check_analysis.py](scripts/check_analysis.py) + [references/analysis-rules.md](references/analysis-rules.md) | 确定性门禁（`PRA-001`~`PRA-014`）与引用规则 | 填表前先查 `PRA-012`、`PRA-013` 和默认用例类型，阶段 5/7 跑门禁 |
| [references/development-rules.md](references/development-rules.md) | 三条质量底线与开发顺序 | 阶段 6（仅开发任务） |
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
| 明确要求开发交付 | 阶段 0–8 | 分析单、代码、用例、实测日志与 `pypto-pro-test-audit` 结论 |

- **仓根执行**：核 `git rev-parse --show-toplevel`、`git status` 与工作区指引；改生产 C++ 按 [源码编译安装](../../../docs/zh/install/build_and_install.md) 重建安装，并按 `references/test-design.md` 在新进程核对加载的扩展路径。
- **对外文档只更新中文版**。修改 `docs/` 下的对外文档时，只改 `docs/zh/`，无需同步 `docs/en/`。面向使用接口的开发者，写清参数用途、默认行为和使用限制。
- **测试分层与配对**　按[用例设计规则](references/test-design.md)在 UT 中比对 IR 和生成代码。每份 `.cce` 都要配套并完整比对同一测试输入的 `.pypto`。ST 禁止断言 IR、CCE 或其他生成源码，即使同一用例也执行了上板验证。
- **不拍板、不造假**：缺关键契约先提问并继续独立调研，未定项标 `待确认` 并登记未决清单；禁删固定行/删表/填占位词过检、禁把未执行标 `通过`；实现漂移先改分析单。
- **门禁定位**：脚本仅验模板结构、指定跨表关系与编号覆盖（细则见 `references/analysis-rules.md`）；逐条对照需求和证据原文，核实现状、拟改行为、排除理由、豁免与实测日志，关键约束给区分新旧行为的反例。

## 阶段流程

| 阶段 | 动作 | 出口标准 |
|---|---|---|
| **0 需求契约** | 复制 `templates/requirement-analysis.md` 为 `分析单-<简称>.md`，填契约、基线 SHA、受影响接口（新增公开别名亦须调研），按 `references/competitor-research.md` 填竞品调研 | 契约可验收，竞品可复查或合规免调研（`PRA-014`） |
| **1 模块影响** | 读 `references/architecture.md`，沿调用链判 `MOD-01..11` | 「涉及」写明交付/独立验收责任；仅查阅填「不涉及」写清边界 |
| **2 前端契约** | 读 `references/frontend-contract.md`，按 9 类拆填 `PC/PD/RET/COMP-*` | 独立约束独立编号；未实现 sanitizer 不标已覆盖 |
| **3 IR 影响** | 涉及 IR/Pass/Codegen 时读 `references/ir-impact.md`，填 `IR-01..09`（否则写排除理由跳过） | 核全反射/手写判等、属性白名单、`io_text` 往返、Pro Pass 与 `PGOVFRun` |
| **4 特性正交** | 跑 `feature_links.py`（直接耦合 `--depth 1`，需传导再 `--depth 2`），读 `references/orthogonality.md` 核码填 `ORTH-01..30`、`SCOPE/CF/PLAT/PREC/CROSS-*` | 每条 `CROSS-*` 关联 ≥2 个已标 `涉及` 的非 `CROSS` 项 |
| **5 分析门禁** | 跑分析门禁；涉及 IR 结构身份核阶段 3 同值与单字段异值观察 | 退出码 0，涉及项可验收，未决项已登记并暂停依赖实现 |
| **6 代码开发** | 读 `references/development-rules.md`，按涉及模块依赖顺序实现（支路从对应入口起） | 每项新增或修改的校验至少登记一条异常用例。「说明」追加实现版本与真实 `file:line`，保留「证据」基线定位 |
| **7 用例与门禁** | 复制 `templates/test-plan.md`，读 `references/test-design.md` 与 `case-library.md` 派生 `TC-*`，跑联合门禁 | 传任务范围参数退出码 0 并完成人工复核 |
| **8 交付自检** | 改动实现/测试或指定审计已有代码时，按范围跑 UT/ST 并留命令/退出码/日志，再调 `pypto-pro-test-audit`。仅设计且指定审计时只做静态审计 | 区分**实测结论**与**静态推导**，列清未决项、缺口与 `PTA-*` 结论 |

## 常用命令

替换示例文件名。基于提交分析加 `--verify-source` 校验基线 SHA 与「证据」行号（格式见 [基线与证据核对](references/analysis-rules.md#基线与证据核对)）；阶段 6 后保留基线 SHA/行号，实现定位写入「说明」；若有涉及项仅能提供新增文件/外部资料/实测日志则省略 `--verify-source` 并人工核对。阶段 7/8 沿用同一组 `source_flags` 和 `scope_flags`（仅设计加 `--design-only`，仅 UT 加 `--ut-only`，已有实测省略 `--design-only`）。

```bash
analysis='分析单-example.md'
tests='用例表-example.md'
source_flags=(--verify-source)  # 无法逐项提供基线定位时改为空 ()
scope_flags=()                  # 仅设计 Host UT 时改为 (--design-only --ut-only)
# 阶段 4：双向特性联想（单起点默认 depth=2，多不同起点默认 1；--list 查表，--aliases 查别名）
python3 .agents/skills/pypto-pro-feature-delivery/scripts/feature_links.py --feature "tile layout" --feature "fp8" --depth 1 --detail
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
- **`feature_links.py` 退出 2**：保留已命中输出，核对 stderr 未命中项与 `--list`；现有 API 未登记先选最接近节点并查源码补齐（事后补 alias）；仅 Pro 新增独立特性才在 `feature-links.json` 增节点与双向边。
- **维护与回归**：补维度→`orthogonality.md`/`case-library.md`（附 commit）；补规则→`analysis-rules.md`+`check_analysis.py`；改图谱→`feature-links.json`（保持双向对称与 `ORTH-01`~`30` 覆盖）后**必须同步 HTML 并跑自测**（同步核对正文与 `data-feature` 行）：

```bash
python3 .agents/skills/pypto-pro-feature-delivery/scripts/feature_links.py --sync-html
python3 -m unittest discover -s .agents/skills/pypto-pro-feature-delivery/scripts -p 'test_*.py' -v
```
