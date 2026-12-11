---
name: pypto-pro-feature-delivery
description: PyPTO Pro 特性增量交付技能：按用户范围产出经过结构完整、跨表一致性与编号追溯门禁校验的需求分析单（阶段 0-5）、代码实现（阶段 6）和/或分层测试用例（阶段 7-8），覆盖模块影响、前端 9 类参数契约、Pro IR 五段式接力、特性双向正交图谱与 UT/ST 前后冒烟策略。每当用户提出需求分析、影响面评估、新接口或 op 设计、特性正交与交叉检查、UT/ST 用例设计与生成、验收清单整理、或担心特性改动漏改漏测时，都应立即使用本技能。触发词：需求分析、影响分析、特性正交、参数校验设计、用例设计、用例生成、验收清单、会不会漏、生成开发方案、feature delivery。
---

# PyPTO Pro 特性增量交付

按用户请求的交付范围产出**需求分析单**（阶段 0–5）、**代码改动**（阶段 6）和/或**用例集**（阶段 7–8）。所有分析项共用编号，由确定性脚本 `scripts/check_analysis.py` 校验结构完整、跨表逻辑一致（`PRA-001`~`PRA-014`）与编号追溯，并在阶段 8 联动 `pypto-pro-test-audit` 扫描代码 diff 与测试全面性。

## 参考文件与加载时机

按阶段按需读取，不要预读全部文件（以保持上下文精简、聚焦当前阶段）：

| 文件 | 用途 | 加载时机 |
|---|---|---|
| [templates/requirement-analysis.md](templates/requirement-analysis.md) | v2 需求分析单模板 | 阶段 0 开始时 |
| [references/architecture.md](references/architecture.md) | Pro 主干七环节、三条支路、函数机制与 SSA/Tile 语义 | 阶段 1 模块影响判定时 |
| [references/frontend-contract.md](references/frontend-contract.md) | 三层校验门、9 类参数契约与 sanitizer 可行性边界 | 阶段 2 前端契约拆解时 |
| [references/ir-impact.md](references/ir-impact.md) | Pro IR 五段式排查与硬契约（反射/ABI/kwargs/Pro Pass） | 阶段 3（仅当阶段 1 涉及 IR/Pass/Codegen 时读） |
| [scripts/feature_links.py](scripts/feature_links.py) + [references/feature-links.json](references/feature-links.json) | 特性双向耦合图谱（100% 覆盖 `ORTH-01`~`30`）与源码/测试重点 | 阶段 4 特性正交排查前运行 |
| [references/orthogonality.md](references/orthogonality.md) | `ORTH-01`~`30` 正交基线、作用域子表与控制流子表 | 阶段 4 逐项核实源码时 |
| [scripts/check_analysis.py](scripts/check_analysis.py) + [references/analysis-rules.md](references/analysis-rules.md) | 分析单与用例表确定性门禁（`PRA-001`~`PRA-014`） | 阶段 5 与阶段 7 执行门禁时 |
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
| 为已有实现补写测试代码 | 核对/补齐阶段 0–5 → 阶段 7–8（仅验证既有契约时可按阶段 0 免调研） | 交付测试代码、联合门禁与阶段 8 审计结论（`--diff` 或显式代码范围）；发现生产 bug 只报告不改生产代码 |
| 明确要求开发并交付特性 | 阶段 0–8 | 交付分析单、实现代码、用例、实测日志及 `pypto-pro-test-audit` 扫描结论 |

## 硬约束

- **在仓根执行**：先核对 `git rev-parse --show-toplevel`、`git status` 与工作区指引；纯分析与跑脚本无需 NPU，改生产 C++ 须重建并在新进程验证产物。
- **不拍板、不造假**：缺关键契约先提问并继续独立调研，定不下来填 `待确认`；严禁删固定行/删表过检查、严禁把未执行标 `通过`；实现与分析漂移时先改分析单。
- **门禁定位**：脚本通过仅保证结构完整、跨表不矛盾与编号覆盖，不证明业务结论正确、证据充分、豁免合理或测试已真实上板。

## 填表与门禁速记（避免首次返工）

- **契约字段**：`基线版本` 只填 7–40 位小写 commit SHA；`受影响接口` 填接口全名（不带 `()`，如 `pl.load_tile`）、公开环境变量（如 `PYPTO_SMOKE_STAGE` 或 `env:VAR`）或 CLI（如 `cli:build_ci.py` 或 `cli:<路径>`）。多个接口用顿号分隔，纯内部改动在 `不涉及公开接口：` 后写明具体改动，例如 `不涉及公开接口：仅重排 IR 打印器内部辅助函数`。纯内部改动或仅补测既有行为可按下节在「PyPTO Pro 取舍」中声明调研豁免。
- **三态与空值**：所有固定行必须保留并填 `涉及` / `不涉及` / `待确认`；`不涉及` 写一句具体排除理由（拒 `无`/`N/A`/`-`），无关列留空；单元格内 `|` 写 `\|`。
- **跨表一致性（`PRA-013`）**：`MOD-03` 涉及必有固定 `IR-01`..`IR-09` 涉及/待确认；`MOD-04` 涉及必有 `IR-06` 涉及/待确认（纯 `io_text`/`struct_type` 改动归 `MOD-03`）；`MOD-08/09/10/11` 分别与 `ORTH-03/24/13/30` 对齐；`ORTH-04/05/29` 与对应子表（`SCOPE-*`/`CF-*`/`PREC-*`，含扩展行）双向一致。
- **默认用例类型与豁免**：`PC/PD` 默认 `正向、边界、异常`，`SCOPE` 默认 `正向、异常`，`PREC` 默认 `精度`，`CROSS` 默认 `交叉`。省略某类或填 `不需要` 时，在 `豁免说明` 逐类写 `类型：原因` 并用分号 `；` 分隔。
- **未决清单（`PRA-005`）**：只能引用表态为 `待确认` 的 ID 且不可重复；若 `涉及` 项有局部未决子问题，拆成独立编号行标 `待确认` 再登记。
- **UT / ST 分层（`UT/ST` 列）**：优先用 `UT` 校验 IR 与 codegen 做到分支全覆盖；ST 关键上板场景标 `ST-前冒烟`（默认跑），耗时 corner case 标 `ST-后冒烟`（代码加 `@pytest.mark.post_smoke`，`PYPTO_SMOKE_STAGE=pre|post|all` 切换；亦兼容 `ST`）。

## 阶段流程

| 阶段 | 执行动作 | 可验证出口标准 |
|---|---|---|
| **0 需求契约** | 复制 `templates/requirement-analysis.md` 为 `分析单-<简称>.md`，填清一句话契约、明确不做、成功判据、SHA、受影响接口，再按下节填写「竞品实现调研」 | 契约可验收，竞品结论可按版本和位置复查，未找到实现时记录已查范围，免调研时记录适用原因与本仓依据（`PRA-014`） |
| **1 模块影响** | 读 `references/architecture.md`，沿调用链核对 `MOD-01`..`MOD-11`，按本次交付范围判定 | 标「涉及」须能指出该模块负责的改动或独立验收契约；仅查阅实现或借既有路径做对照时，在「不涉及」的说明中写清边界 |
| **2 前端契约** | 读 `references/frontend-contract.md`，按 9 类校验拆填 `PC-*`/`PD-*`、`RET-*`、`COMP-*` | 每个独立约束独立编号；未实现的 sanitizer 检测不标已覆盖 |
| **3 IR 影响** | 若涉及 IR/Pass/Codegen 读 `references/ir-impact.md`，按五段填 `IR-01`..`IR-09`（不涉及则写排除理由跳过） | 按改动范围核实对应不变量：节点/字段改核 `GetFieldDescriptors` 与 `Type`/`Var`/`MemRef` 手写判等，属性改核 canonical `int64_t`/`TypePtr` 与 `set_attr` 白名单，类型/序列化改核 `Program::structTypes_` 与 `io_text` 往返，执行路径改核 Pro Pass 及 SIMD Tile VF 下的 `PGOVFRun` |
| **4 特性正交** | 跑 `scripts/feature_links.py --feature <词> --depth 1 --detail`（查直接耦合；需间接传导再显式 `--depth 2`），读 `references/orthogonality.md` 逐行核对源码填 `ORTH-01`..`30`、`SCOPE-*`、`CF-*`、`PLAT-*`、`PREC-*`、`CROSS-*` | 每条 `CROSS-*` 至少关联 2 个已标 `涉及` 的非 `CROSS` 项 |
| **5 分析门禁** | 跑 `check_analysis.py --file <分析单> --summary`，复核涉及模块的交付责任；涉及 IR 结构身份时，核对阶段 3 的同值、单字段异值观察结果 | 退出码 0，涉及项能逐项验收，未决清单完整登记并暂停依赖未定契约的实现 |
| **6 代码开发** | 读 `references/development-rules.md`，按 `MOD-02/03 → 04 → 05` 逐项实现，守住减腐化/减冗余/高可读三条底线 | 每加校验同步登记用例；分析单回填真实 `file:line` |
| **7 用例与联合门禁** | 复制 `templates/test-plan.md`，读 `references/test-design.md` 与 `case-library.md` 派生 `TC-*`，分清 `UT` / `ST-前冒烟` / `ST-后冒烟` 与完整 golden，跑联合门禁 | `check_analysis.py --file <分析单> --tests <用例表> --summary` 退出码 0 并完成人工复核（停止条件见上方路由表） |
| **8 交付自检** | 本次修改了实现或测试代码，或任务指定了待审计的已有代码范围时，按工作区指引运行 UT/ST 并留存命令、退出码及日志。调用 `pypto-pro-test-audit` 审计工作区代码改动（`--diff`）或指定范围（`--files` / `--commit`）的测试覆盖 | 明确区分**实测结论**与**静态推导**，列清未决项、验证缺口与 `PTA-*` 审计结论 |

## 竞品实现调研

纯内部重构或仅为已有实现补测，且公开契约不变时，可免做四家调研。保留本节、表头和四个竞品名，在「受影响接口」用 `不涉及公开接口：` 说明改动范围，在「PyPTO Pro 取舍」用 `免调研：` 写明本次采用的仓内依据。例如，补测加载边界时可填 `免调研：按 pl.load_tile 现有文档的对齐约束补齐边界用例`。豁免时未调研的行只保留竞品名。

在判定模块影响前，先从成功判据提取要比较的行为、适用条件和可观察结果。用接口名、语义同义词和底层操作名查找实现。例如调研尾块加载时，可同时搜 `mask`、`padding`、`boundary_check`，再核对越界元素是否发起访存、返回什么值。

| 竞品 | 从哪里追实现 |
|---|---|
| CuTe DSL | 从 `cutlass.cute` 的 Python 接口追到对应的 CuTe 操作，结合使用相同 layout 或 copy atom 的调用点核对约束。[NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass) |
| cuTile | 从 `cuda.tile` 接口查参数校验和 Tile IR 操作，再用对应测试核对边界行为。[NVIDIA cuTile Python](https://github.com/NVIDIA/cutile-python) |
| Triton | 从 `triton.language` 接口追到语义检查和 Triton IR。结论依赖硬件时，再查对应后端的降级实现和测试。[Triton 源码](https://github.com/triton-lang/triton) |
| CANNBot-DSL | 从 API 索引定位 `cannbotdsl` 接口，在 `samples/` 查实际算子写法，在 `test/` 核对预期。需要解释 DSL 内部机制时，继续查同版本发行包中的实现。[CANNBot-DSL 仓库](https://gitcode.com/cann/cannbot-dsl/tree/master) |

优先使用用户指定的版本或本地检出，也可查上游仓库和官方文档。将每个竞品的结果填入分析单，按证据写结论。

- 填「已找到实现」时，给出版本或 commit、源码文件与符号（或固定到 commit 的链接），说明哪段逻辑满足成功判据。若通过多个原语组合实现，列出组合方式及额外约束。
- 填「仅文档或样例」时，标明能确认的接口行为及仍未核实的实现层。若需求本身是算子写法，包含完整计算逻辑的样例可以作为该算子的实现证据。
- 填「未找到」时，记录检查过的版本、目录和关键词。源码无法访问时填「无法核实」并写明原因。只有同版本文档明确限制或代码显式拒绝时，才对该条件写「明确不支持」。

最后写明哪些契约、实现思路或边界用例值得 PyPTO Pro 借鉴，以及执行域、内存布局或硬件差异如何影响取舍。将采纳的结论带入后续模块、参数或用例分析。缺少竞品证据时，继续按 PyPTO Pro 自身的需求和源码分析。

## 常用命令

```bash
# 阶段 4：双向特性联想（查 1 阶直接耦合显式传 --depth 1；--list 查全表，--aliases 查别名）
python3 .agents/skills/pypto-pro-feature-delivery/scripts/feature_links.py --feature "tile layout" --feature "fp8" --depth 1 --detail

# 阶段 5：分析单门禁 + 覆盖摘要（退出 0 通过 / 1 内容缺漏或跨表矛盾 / 2 读取解析失败）
python3 .agents/skills/pypto-pro-feature-delivery/scripts/check_analysis.py --file <分析单路径> --summary

# 阶段 7：分析单 + 用例表联合门禁
python3 .agents/skills/pypto-pro-feature-delivery/scripts/check_analysis.py --file <分析单路径> --tests <用例表路径> --summary

# 阶段 8：以下命令审计本次工作区代码改动。审计指定提交或文件时，将 --diff 替换为 --commit <SHA> 或 --files <路径...>。
python3 .agents/skills/pypto-pro-test-audit/scripts/scan_test_coverage.py --diff --analysis <分析单路径> --tests <用例表路径> --markdown
```

## 错误处理与失败恢复

- **门禁返回退出码 1**：逐条按 `PRA-001`~`PRA-014` 修复内容缺漏、跨表矛盾或单元格未转义的 `|`（列数不匹配报 `PRA-003`，需写 `\|`）后重跑，禁止通过删行、删表或填占位词（`无`/`N/A`/`TODO`）绕过检查。
- **门禁返回退出码 2**：检查文件读取权限、UTF-8 编码、未闭合代码围栏、重复二级标题或重复契约字段。
- **`feature_links.py` 报未找到特性**：先执行 `--list` 核对词表；若属现有公开 API 尚未登记别名，先选最接近的机制/模块节点继续分析并结合源码与测试补齐交叉项（事后可补入 alias）；仅当确属 Pro 新增独立特性时，才在 `references/feature-links.json` 新增节点及双向边。
- **需求契约关键项未定**：在对应分析项填 `待确认` 并完整登记「未决清单」，向用户提问澄清，同时继续推进不依赖该未决项的独立分析或验证。

## 维护与回归

漏检补齐路径：检查维度 → `references/orthogonality.md` / `case-library.md`（附 commit）；硬规则 → `references/analysis-rules.md` + `scripts/check_analysis.py`；关联边与别名 → `references/feature-links.json`（保持 100% 双向对称与 `ORTH-01`~`30` 全覆盖），改完 JSON 后**必须执行同步命令**将内嵌图谱回写到 HTML 手册，再运行自测：

```bash
python3 .agents/skills/pypto-pro-feature-delivery/scripts/feature_links.py --sync-html
python3 -m unittest discover -s .agents/skills/pypto-pro-feature-delivery/scripts -p 'test_*.py' -v
```
