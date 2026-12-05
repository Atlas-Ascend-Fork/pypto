# 用例设计方法（PyPTO Pro）

## 三条派生原则

1. **用例从分析单派生，不从直觉派生**。分析单里每一行「需要校验」都是用例源头；用例表引用具体编号
   （`PC-*` / `PD-*` / `IR-*` / `SCOPE-*` / `CF-*` / `PREC-*` / `CROSS-*`）。门禁检查结构与类型覆盖，人工复核约束列全与真实执行路径。
2. **三态覆盖 + 合法邻居对照**。每个参数校验点问三遍：合法输入能过吗（正向）、边界值能过吗（边界）、非法输入被明确拒绝吗（异常）；每条作用域/模式拒绝用例旁必须配紧邻合法对照。
3. **完整文本用 golden**。IR 与代码生成断言必须比对完整文件（`.pypto` / `.pypto.cce` / `.pypto.cpp`），禁止用子串匹配替代。

## UT 与 ST 分层策略（前冒烟 / 后冒烟）

- **优先使用 UT 校验 IR 和 codegen 使用正确，做到分支全覆盖**：参数门、builder 校验、IR 构造/序列化/结构比较、Pro Pass、CCE codegen、Host mock launch 全部放 UT（`python/tests/ut/pypto_pro/` 与 `framework/tests/ut/`），快速且全分支覆盖。
- **再用 ST 上板验证关键场景并放在前冒烟（`ST-前冒烟`）**：上板验证核心端到端路径、关键高风险交叉组合与精度基准，受前冒烟时长限制保持精炼。
- **耗时的 corner case 放后冒烟（`ST-后冒烟`）**：大矩阵组合、多维尾块矩阵、长循环轮转压力与极端边界回归归入后冒烟，既不拖垮前冒烟门禁也不漏测。

判据：被测逻辑在 NPU 上真实执行（输入在 NPU、显式 `synchronize()`、结果比对未关闭、参考答案正确）才归 ST；仅 `import torch_npu`、查询设备或编译通过仍是 UT。

按被测环节放子目录：

| 被测内容 | 目录 |
|---|---|
| op builder / 参数校验 | `python/tests/ut/pypto_pro/ir/op/` |
| parser / 参数门 / 控制流 / 聚合类型 | `python/tests/ut/pypto_pro/language/` |
| codegen 生成结果（配 `.pypto.cce` golden） | `python/tests/ut/pypto_pro/codegen/` |
| jit / pipeline / Host mock launch | `python/tests/ut/pypto_pro/runtime/` |
| C++ IR / 反射 / 往返 / Pass / Backend | `framework/tests/ut/interface/src/` |
| 上板端到端（区分前冒烟 / 后冒烟） | `python/tests/st/pypto_pro/frontend/<特性>/` |

## 参数校验用例矩阵

| 校验类别 | 正向 | 边界 | 异常 | 切断点 |
|---|---|---|---|---|
| dtype | 不同指令路径的合法 dtype | 最低/最高位宽 dtype | 不在白名单内、低比特不支持、跨操作数/标量不一致 | `ConstFloat` 混入整数 Tile、运行期标量精确匹配 |
| 形状 | 最小合法形状 | 单元素、末轴为 1、恰好满足分形 | 少一维、0/负维、形状不匹配、rank-1 传 `order` | 动态维 `int64` 位宽与非常量形状不误报 |
| layout | 每种支持的 layout 各测一例。以 3510 ND Tensor → Vec FP32 的 `load_tile` 为例，单列 `[32, 1]` 分别省略 layout、显式 `pl.DN`，两例均用 `order=[0, 1]` | 换成多列 `[32, 32]` DN，`order=[1, 0]` 通过 | 单列显式 `pl.ND` 或 `pl.ZN` 报 `InvalidFormat`，多列 DN 用 `order=[0, 1]` 也报 `InvalidFormat` | 先按 MemorySpace 推导默认布局再校验。核对单列 Vec 的列主序及 32B 跨步对齐 |
| 分形 | 标准 512B 分形 | 恰好填满内框（如 16×16） | 行/列不整除内框 | Acc 1024B 分形与 MX scale 32B 分形 |
| 参数类型 | 正确类型 | 省略 / 默认值 / `None` / `0` | 拼错、缺失、重复、位置/关键字错用、`bool`/`2.0` 混入 `int`、裸整数代枚举 | 漏写 `@_api_decl` 导致声明门未生效 |
| 取值范围 | 中间值 | `lo`、`hi`、`INT64_MIN`/`UINT64_MAX` | `lo-1`、`hi+1`、shift 超位宽、超存储带 `2**64`、常量除零 | 窄化截断前须先验范围 |
| 对齐 | 对齐的 addr/offset | `alignment` 本身、`0` | `alignment-1`、`alignment+1`、L1 分形切片错位 | 按 MemorySpace 字节对齐 vs `c0=256/bit` 元素对齐；动态 offset 不误报 |
| 作用域 | 允许的作用域 | 顶层 VF vs 嵌套 Callee | Cube 调 VF、普通 kernel 调 `vf.*`、VF 调受限 op | 每条拒绝必须配紧邻合法对照 |
| 设备/生命周期 | 连续同卡 NPU Tensor | 默认/显式 stream、`block_dim=1` | 非 NPU、跨设备、非连续 `x.T`/`x[:,::2]`、`block_dim=0` | Host 拦截须断言底层 `run` 未调用、含 arg 索引 |

## VF 与 Tile 专项必查点

- **VF 寄存器角色**：区分 `RegTensor`/`MaskReg`/`AddrReg`/`UnalignReg`（`MaskReg` 底层 `UINT16` 不可用于推数据结果 dtype）。
- **VF mask 与非对齐访存**：全开、全关、尾 lane（如 37/64）校验 `ZEROING`/`MERGING` 与尾部保护区；`load_unalign_init`/`store_unalign_flush` 成对验证。
- **VF 标量与 SSA**：分别测字面量、折叠常量、动态标量；确认 SIMD/SIMT VF 均按 SSA 生成（`backend_cce_vf_ops.cpp` 前置 `dst`）。
- **Tile 物理约束与视图组**：各 MemorySpace 对齐（Vec/Mat 32B、Acc/Bias 64B、Scaling 128B、Left/Right 512B、DDR 无限制）；`reinterpret` footprint 不超源、不继承 `valid_shape`；`TileGroup` 轮转次数 `> depth` 校验多列 `mutex_ids` 继承。

## 精度用例与防坑比对方案

全 0、全 1 或无 seed 随机数据容易隐藏 bug；Python 无限精度整数与 `float64` 不能直接当硬件参考。

| ID | 场景 | 定向输入与具体比对/解决方案 |
|---|---|---|
| PREC-01 | 特殊值 `±0` | 输入 `[-0.0, +0.0]`；普通 `==` 无法分辨符号位，必须同时断言 `torch.equal(torch.signbit(out), torch.signbit(ref))`（或整型按位视图比对） |
| PREC-02 | NaN / Inf | 分别放在二元操作数左/右侧；禁止盲目开 `equal_nan=True` 遮蔽意外 NaN——分步断言：① `isnan`、`isposinf`、`isneginf` 掩码逐位一致（防止 `+Inf`/`-Inf` 互换漏检；纯有限输入断言无 NaN/Inf）；② 仅对 `torch.isfinite(ref)` 做容差比对 |
| PREC-03 | 溢出与饱和 | 测最大有限值、超界值（如 `40000.0 → int16`）与次正规数；参考显式按 `SaturateMode` 模拟 `clip`/回绕并逐位比对，次正规数结合 FTZ 契约设合理 `atol` |
| PREC-04 | cast 舍入 | 专门构造正负半整数 `±0.5/±1.5/±2.5/±3.5`，将纯舍入与超界饱和拆成独立测试；区分 `ref.round()`（`CAST_RINT`）与 `ref.sign()*(ref.abs()+0.5).floor()`（`CAST_ROUND`），`rtol=0, atol=0` 逐位比对 |
| PREC-05 | 整数除法 / 取模 / shift | 测四象限正负组合（含异号且不整除如 `-7 // 3`、`-7 % 3`）、负数右移（`-8 >> 1` 区分算术/逻辑右移）、边界移位量 `0`/`w-1`；按具体接口契约用定宽整型参考逐位比对——DSL 标量 `//`、`%` 在常量折叠与运行期 CCE（`BuildPythonIntegerDivModExpression`）均遵循 Python floor division 语义（向负无穷取整、余数与除数同号，`-7 // 3 == -3`、`-7 % 3 == 2`）；非法移位量与静态除零在 UT 断言拒绝 |
| PREC-06 | arange / 索引生成 | 覆盖 0、负起点、FP16 `2040` 精度台阶（`>2048` 步进变 2）、`DECREASE_ORDER` 与尾 mask；逐 lane 全量比对，不抽查首尾 |
| PREC-07 | 常量折叠损失 | 同一表达式双路对照（`tiling_key`/`pl.const` 编译期路径 vs 运行期标量路径），测 `2**24+1`、`2**53+1` 与窄整型溢出，断言双路逐位一致 |
| PREC-08 | 低精度累加 / 尾块与多路径对照 | 测大数吃小数（`[1e4]+[1e-2]*1024`）与 FMA 相消；搬运/尾块用唯一坐标编码 `inp[r,c]=r*1000+c+1` + 输出周边哨兵（`-9999.0`）双断言保护区未改；VF/SIMT 多实现各自先对独立 CPU 基准校验再互比 |

## 特性交叉用例

使用 `scripts/feature_links.py --feature <特性> --detail` 沿 `feature-links.json`（37 项特性、130 条双向边）检索 1 阶高度关联特性，并围绕真实共享状态（片上内存/别名、`auto_mutex` 同步、缓存身份 A→B→A、控核/SK/图捕获、`auto-pipeline` AST 重写、AICPU Launch、Sanitizer）设计针对性组合，在分析单以 `CROSS-*` 登记并由用例表「交叉」类型引用。

## Golden 与提交前自动扫描

- Golden 后缀：IR 用 `.pypto`，CCE 设备代码用 `.pypto.cce`，Host 启动 C++ 用 `.pypto.cpp`；同基名存放或收进 `<test>_data/`，更新后必须人工看 diff。
- 仅交付分析单和用例表时，用例标为 `未执行`。阶段 7 联合门禁通过并完成人工复核即交付。
- 本次修改了实现或测试代码，或任务明确要求审计已有代码时，进入阶段 8，运行 [pypto-pro-test-audit](../../pypto-pro-test-audit/SKILL.md)。下例扫描工作区代码改动。审计指定提交或文件时，将 `--diff` 替换为 `--commit <SHA>` 或 `--files <路径...>`。
  ```bash
  python3 .agents/skills/pypto-pro-test-audit/scripts/scan_test_coverage.py --diff --analysis <分析单.md> --tests <用例表.md> --markdown
  ```
