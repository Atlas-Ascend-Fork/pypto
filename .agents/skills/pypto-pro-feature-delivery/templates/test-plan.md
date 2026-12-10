# 用例设计：<需求简称>

> 用例引用分析单的真实 ID（`PC-*`、`PD-*`、`RET-*`、`COMP-*`、`IR-*`、`SCOPE-*`、`CF-*`、`PREC-*`、`PLAT-*`、`CROSS-*`），不用宽泛模块编号替代具体校验点。
> 每行只有一种「用例类型」：`正向`、`边界`、`异常`、`功能`、`精度` 或 `交叉`。
> 「UT/ST」列可选：`UT`（优先覆盖 IR 与 codegen 全分支）、`ST-前冒烟`（默认前冒烟关键上板场景）、`ST-后冒烟`（标 `@pytest.mark.post_smoke` 的耗时 corner case，`PYPTO_SMOKE_STAGE=pre|post|all` 切换）或 `ST`。
> 「状态」填 `通过`、`失败` 或 `未执行`；`失败` 或 `未执行` 时必须在「说明」列写明原因。

## 用例

| 用例编号 | 关联分析项 | 校验类别 | 用例类型 | 用例设计 | UT/ST | 预期结果 | 状态 | 说明 |
|---|---|---|---|---|---|---|---|---|
| TC-001 |  |  |  |  |  |  |  |  |

没有适用用例时删除示例行，保留表头，并在「无需用例：」后说明本次豁免的依据。
只有分析单中全部涉及项均已明确豁免，且**无待确认项**时，才使用该写法（若仍有待确认项，可先在阶段 5 交付分析单）。

## 人工复核与提交前扫描

- 核对每条参数独立校验点（正向 / 边界 / 异常），作用域/模式拒绝用例均配紧邻合法对照。
- 核对 IR / Codegen 断言使用完整 golden（`.pypto` / `.pypto.cce` / `.pypto.cpp`）而非仅子串匹配。
- 核对精度用例使用定向输入（`±0` `signbit`、双侧 NaN 与 `isposinf`/`isneginf` 分步断言、`.5` 舍入与饱和分离、四象限异号整除/取模、坐标编码+哨兵、独立 CPU 基准）。
- 核对分层合理性：IR/codegen 全分支由 UT 覆盖，关键上板场景放 `ST-前冒烟`，corner case 放 `ST-后冒烟`（`@pytest.mark.post_smoke`）。
- 仅交付设计表时，用例标为 `未执行`。运行 `python3 .agents/skills/pypto-pro-feature-delivery/scripts/check_analysis.py --file <分析单.md> --tests <本文件> --summary`，退出码为 0 并完成上述人工复核，即在阶段 7 交付。
- 本次修改了实现或测试代码，或任务明确要求审计已有代码时，进入阶段 8。运行 `pypto-pro-test-audit`，按审计范围选用 `--diff`（工作区代码改动）、`--commit <SHA>` 或 `--files <路径...>`，并传入 `--analysis <分析单.md> --tests <本文件> --markdown`。
