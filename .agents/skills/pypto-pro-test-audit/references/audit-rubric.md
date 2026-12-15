# PyPTO Pro 测试全面性审计规则（PTA-001 ~ PTA-012）

本文件定义 `scripts/scan_test_coverage.py` 的确定性规则与第 2 阶段语义补审的 8 大维度。规则与
[pypto_pro_development_guide.html](../../pypto-pro-feature-delivery/references/pypto_pro_development_guide.html)
第 1、3、4 章保持一致。

## 严重级别定义

- **S0（阻断）**：伪造通过或完全无效测试（如注释掉断言、返回前跳过比对、全量无理由 skip）。
- **S1（必补）**：核心层漏测、新增校验无异常测试、代码生成缺少完整 golden 契约、IR 字段缺往返/结构比较 C++ UT、精度高危反模式。
- **S2（建议补齐）**：缺少紧邻合法对照、报错测试未校验具体错误消息、特性交叉盲区提醒、作用域/arch 双向配对缺口。

## 确定性扫描规则（`scripts/scan_test_coverage.py`）

| 规则 | 级别 | 检查对象 | 判定标准与触发条件 |
|---|---|---|---|
| `PTA-001` | S1 | 改动层 ↔ 测试层匹配 | 生产代码改动（`python/pypto_pro/`、`framework/src/interface/{ir,pypto_pro}/`、`python/src/bindings/`）无对应测试改动，或缺少对应层级测试（Parser/Op Builder 需 Python UT；Codegen/Backend 需 Codegen UT；C++ IR/Binding 需 C++ UT） |
| `PTA-002` | S1 | 新增参数校验与异常测试 | Diff 中新增 `@_api_decl`、`@op_impl`、`_errors.py` 报错抛出或 `require_*` 校验，但变更的测试中无 `pytest.raises(...)` 异常用例；或使用了宽泛的 `pytest.raises(Exception)` / `pytest.raises(BaseException)` 而非具体错误子类 |
| `PTA-003` | S2 | 异常用例配对合法对照 | 测试文件包含 `pytest.raises(...)` 负向断言，但同文件内没有任何无异常的正向测试函数，易出现「一刀切全拒绝」假通过 |
| `PTA-004` | S1 | Codegen / IR 完整 golden 契约 | 改动 `codegen/`、`backend/` 或 `ir/transforms/` 时，新增/修改的测试仅使用子串断言（如 `assert "TADD" in cpp` / `assert "vf.adds" in ir_text`）而未触及或引用 `.pypto` / `.pypto.cce` / `.pypto.cpp` 完整 golden 文件 |
| `PTA-005` | S1 | 精度测试高危反模式 | 测试文件中出现以下任一模式：① 使用 `equal_nan=True` 但同函数未做 `isnan` 掩码独立断言；② 使用 `torch.rand`/`randn`/`np.random` 未见固定 seed（`manual_seed` / `seed` / `default_rng`）；③ 使用明显过松容差（`atol >= 0.1` 或 `rtol >= 0.1`）且同行无说明注释 |
| `PTA-006` | S1 | ST 上板真实性与 UT/ST 边界 | `tests/st/pypto_pro/` 下改动测试缺少设备同步（`synchronize`）或缺少任何结果断言（`assert` / `assert_close` / `testing.`）；或 `tests/ut/pypto_pro/` 中直接调用 `.npu()` / `torch.npu.synchronize()` 混淆 UT 与 ST 边界 |
| `PTA-007` | S0/S1 | 防糊弄与测试压制检测 | Diff 新增行引入 `@pytest.mark.skip` / `pytest.skip(` / `@pytest.mark.xfail` 且无合理说明（如明确 arch/hardware 条件），或注释掉既有 `assert` / `assert_close` / `torch.equal` 语句 |
| `PTA-008` | S2 | 高风险特性交叉盲区 | 基于改动文件与 Diff 符号命中 `feature-links.json` 的起点特性，沿双向边推导 1 阶高度关联特性；当关键关联特性（如 `tile_alias ↔ auto_mutex`、`aicpu ↔ stride`、`dtype_bitwidth ↔ alignment`、`io_text ↔ codegen`）在变更测试中未出现节点名或该节点独有的别名时给出补测提醒。多个特性共用的别名（如 `debug_ops`、`enable_debug_print`）不能单独证明覆盖。英文标识符按完整名称匹配，`torch.matmul` 不能替代 `pl.matmul` |
| `PTA-009` | S1 | IR 节点/字段反射与往返闭环 | Diff 改动 `framework/include/ir/{type,expr,stmt,function,program}.h` 结构字段，但未同步触及 `test_io_text_dump_roundtrip`、`test_structural_equal` 或 `test_structural_hash` 等 C++ UT |
| `PTA-010` | S2 | 执行域与 arch 双向覆盖 | Diff 改动 `validate_target_ops`、`section_cube`/`section_vector`、`reg_ops`/`simt_ops` 或显式 `3510`/`9201` 分支判断，但测试未同时覆盖受支持与应拒绝的作用域/架构 |
| `PTA-011` | S1 | 分析单与用例表门禁联动 | 传入 `--analysis` 时调用 `pypto-pro-feature-delivery/scripts/check_analysis.py`。同步转发本次指定的 `--tests`、`--design-only`、`--ut-only` 和 `--verify-source`，以被审计仓库解析基线。门禁失败或无法读取结果均须报告 |
| `PTA-012` | S2 | 报错诊断契约（错误消息校验） | 测试中使用 `pytest.raises(Invalid*)` / `NotSupported` / `OutOfRange` 但未通过 `match=` 或 `exc_info.value` 断言报错消息（含期望值/实际值/可定位信息） |

## 第 2 阶段语义补审 8 大维度

1. **参数校验三态与 9 类约束**：核对必选/默认值、类型（拒绝 `bool`/像整数的 `float`/裸整数代枚举）、dtype、取值范围（`L-1/L/U/U+1` 与窄化前拦截）、序列/轴（长度/唯一性/范围分测）、shape/rank、layout/分形、对齐/地址（按实际单位 `kA±1`）、组合关系、跨语言表示（`int64` 位宽与负数整除）。
2. **VF / Tile / SSA 专项**：核对 `RegTensor/MaskReg/AddrReg/UnalignReg` 角色区分、VF mask 全开/全关/尾 lane、标量三形态（字面/折叠/动态）、unalign init/flush 配对、Tile 各 MemorySpace 对齐、`reinterpret` 与 `TileGroup` 多列 mutex；区分 Tile 原地写（非 SSA）与 Scalar/SIMD VF/SIMT VF（SSA）的各自验证重点。
3. **精度定向输入**：核对 `±0` 符号位（`signbit`）、双侧 NaN/Inf、饱和 vs 回绕、`.5` 半值舍入模式与饱和分离、算术/逻辑移位、arange 精度台阶、常量折叠双路对照、四象限整除取模、大数吃小数/FMA、唯一坐标编码 + 输出保护区哨兵、VF/SIMT 各自独立对照 CPU 基准。
4. **控制流与聚合类型**：核对 0/1/多轮循环、`a, b = b, a` 同时赋值交换、内层 `for` 重绑外层同名变量、单侧分支赋值（`NoneType` 占位）、`break`/`continue`/提前 `return`、三元条件单次求值，以及 `tuple`/`struct`/`array` 跨控制流传递与 `debugInfo` 类别保留。
5. **执行域与双核分离**：核对普通 `def` 内联展开（不切域）与 `@pl.vector_function`（`simd`/`simd_tile`/`simt` 顶层 VF 与嵌套 `Callee`）边界；Cube 与 Vector 双 target 均已实现或显式拒绝。
6. **特性交叉耦合**：结合 `feature-links.json` 中的 1 阶高度关联，重点覆盖共享存储/别名、自动同步、缓存键隔离（A→B→A）、控核/图捕获重放、auto-pipeline AST 重写、AICPU 独立链路、sanitizer 插桩。
7. **UT / ST 与前/后冒烟分层**：
   - **UT 优先**：优先使用 UT 校验 IR 和 codegen 使用正确，做到分支全覆盖（参数门、builder、IR、Pass、Codegen、Host mock launch）。
   - **ST 前冒烟**：上板验证核心端到端路径、代表性 dtype/shape 与关键高风险组合，严格控制执行时长。
   - **ST 后冒烟**：将耗时的 corner case、多维组合矩阵、极端尾块与长循环回归归入后冒烟，避免拖垮前冒烟或彻底漏测。
8. **Golden 与交付一致性**：确认 `.pypto` / `.pypto.cce` / `.pypto.cpp` golden 与新行为一致且 diff 经过人工核验；公开接口同步更新 `docs/zh/api/pro_api/` 与 `.pyi` 类型桩。
