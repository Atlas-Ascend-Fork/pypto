# 用例设计方法（PyPTO Pro）

## 三条派生原则

1. **用例从分析单派生，不从直觉派生**。分析单里每一行「需要校验」都是用例源头；用例表引用具体编号
   （`PC-*` / `PD-*` / `IR-*` / `SCOPE-*` / `CF-*` / `PREC-*` / `CROSS-*`）。门禁检查结构与类型覆盖，人工复核约束列全与真实执行路径。
2. **三态覆盖 + 合法邻居对照**。每个参数校验点问三遍：合法输入能过吗（正向）、边界值能过吗（边界）、非法输入被明确拒绝吗（异常）；每条作用域/模式拒绝用例旁必须配紧邻合法对照。
3. **完整文本用 golden**。IR 与代码生成断言必须比对完整文件（`.pypto` / `.pypto.cce` / `.pypto.cpp`），禁止用子串匹配替代。

## UT 与 ST 分层策略（前冒烟 / 后冒烟）

- **优先用 UT 比对生成的 IR、Pass 变换、CCE 与 Host 文本，覆盖本次改动影响的全部校验与代码生成分支**：参数门、builder 校验、IR 构造/序列化/结构比较、Pro Pass、CCE codegen、Host mock launch 全部放 UT（`python/tests/ut/pypto_pro/` 与 `framework/tests/ut/`），快速且全分支覆盖。
- **再用 ST 上板验证关键场景并放在前冒烟（`ST-前冒烟`）**：`python/tests/st/pypto_pro/frontend/` 下的 ST 用例默认归入前冒烟（`conftest.py`，`PR !8090`），验证核心端到端路径、关键高风险交叉组合与精度基准。
- **耗时的 corner case 放后冒烟（`ST-后冒烟`）**：大矩阵组合、多维尾块矩阵、长循环轮转压力与极端边界回归显式打 `@pytest.mark.post_smoke`（文件级 `pytestmark` 或单用例）；运行阶段由 `PYPTO_SMOKE_STAGE=pre|post|all`（默认 `pre`，显式 `-m` 优先）切换；若目标目录下无 `post_smoke` 用例，`PYPTO_SMOKE_STAGE=post` 会全部剔除并以 pytest 退出码 5 结束。

UT / ST 公共前置与执行硬规约（遗漏会导致用例静默未跑或测到 CANN 预装旧包）：
1. **在同一 shell 中 `export PYTHONPATH` 并核对包与 native binding 来源（防 `set_env.sh` 覆盖工作树）**：`source <CANN>/set_env.sh` 会将 CANN `site-packages` 置于 `PYTHONPATH` 顶部。每新 shell 必须先 `export PYTHONPATH`（不要只在单条检查命令前临时写环境变量），在同一 shell 核对 `pypto`、`pypto_pro` 与 `pypto.pypto_impl` `.so` 路径后再运行 `pytest`：
   ```bash
   source <CANN>/set_env.sh
   export PYPTOPRO_JIT_ARCH=3510   # 或 9201，按当前 NPU 匹配
   export PYTHONPATH="$PWD/python:${PYTHONPATH}"
   python3 -c "import pypto, pypto_pro, pypto.pypto_impl as m; print(pypto.__file__, pypto_pro.__file__, m.__file__)"
   python3 -m pytest <target_path> -q
   ```
   改了 C++/binding 须重编重装并在新进程重新核对 `pypto.pypto_impl` `.so` 路径；禁止在仓根裸跑 `pytest`（`pytest.ini` 会同时收集 UT 与 ST）。
2. **ST 必标 `@pytest.mark.soc(...)`**：根 `conftest.py` 在 ST 收集期查询 `get_soc_version()`（`260→"950"`、`270→"960"`、其余→`"910"`）；未标 `soc` 默认仅归 `"910"`，在 950/960 机器上会被静默滤掉。
3. **单卡串行 / 三阶段预编译 / CI 多卡隔离**：单卡排查用 `TILE_FWK_DEVICE_ID=<id> PARALLEL_COMPILE=0 pytest <path> -q -s -p no:randomly`；单卡目录加速可用 `PARALLEL_COMPILE=1`（`PARALLEL_COMPILE_JOBS` 控制线程，含子进程/profiler 用例须标 `@pytest.mark.skip_jit_discovery`，discovery 阶段 stub launch 不算上板验证）；CI 多卡用 `-n <N> --device ... --forked`（`pytest-forked` 子进程以 `os._exit()` 退出，**不会触发** `st/conftest.py` 的 `atexit` 清理，需要同步的 ST 必须在用例内显式调用 `torch.npu.synchronize()`），多卡分布式用例另加 `@pytest.mark.world_size(N)` 与 `--cards-per-case N -m "world_size"`。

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
| 形状 | 最小合法形状 | 单元素、末轴为 1、恰好满足分形 | 少一维、0/负维、形状不匹配、rank-1 传 `order`、公开 `pl.TileType` 的物理 `shape` 传运行期维度（报 `InvalidType`） | 区分三个入口：GM `Tensor` 支持动态维（全链路 `int64`）；公开 `pl.TileType` 物理 `shape` 各维须为编译期正整数。取 `shape=[16,64]`，将 `valid_shape` 省略或设为 `[-1,-1]`，应允许 `pl.set_validshape(t, [n, 64])`（`0 ≤ n ≤ 16`）；指定静态有效区后再调用应报 `InvalidOperation`；仅内部 `_validate_tile_type_params`/`_validate_tile_layout_alignments` 遇到符号维跳过静态校验不崩溃 |
| layout | 每种支持的 layout 各测一例。以 3510 ND Tensor → Vec FP32 的 `load_tile` 为例，单列 `[32, 1]` 分别省略 layout、显式 `pl.DN`，两例均用 `order=[0, 1]` | 换成多列 `[32, 32]` DN，`order=[1, 0]` 通过 | 单列显式 `pl.ND` 或 `pl.ZN` 报 `InvalidFormat`，多列 DN 用 `order=[0, 1]` 也报 `InvalidFormat` | 先按 MemorySpace 推导默认布局再校验。核对单列 Vec 的列主序及 32B 跨步对齐 |
| 分形 | 标准 512B 分形 | 恰好填满内框（如 16×16） | 行/列不整除内框 | Acc 1024B 分形与 MX scale 32B 分形 |
| 参数类型 | 正确类型（含三态可选布尔 `None`/`True`/`False`） | 省略 / 默认值 / `None` / `0` | 拼错、缺失、重复、位置/关键字错用、`bool`/`2.0` 混入 `int`、裸整数代枚举、C++ 关键字、`pl.struct` 不存在字段或错类型赋值 | 漏写 `@_api_decl` 导致声明门未生效；`pl.array(size, /, *, dtype=...)` 仅 1D 标量且 `size` 限位置/`dtype` 限关键字 |
| 取值范围 | 中间值 | `lo`、`hi`、`INT64_MIN`/`UINT64_MAX` | `lo-1`、`hi+1`、Tile 常量 shift 超位宽、超存储带 `2**64`、常量除零 | 窄化截断前须先验范围；shift 超位宽按接口契约区分（VF `vf.shift_right` 的 `reg_tensor` 模式须验证超位宽时的输出） |
| 对齐 | 对齐的 addr/offset | `alignment` 本身、`0` | `alignment-1`、`alignment+1`、L1 分形切片错位 | 按 MemorySpace 字节对齐 vs `c0=256/bit` 元素对齐；动态 offset 不误报 |
| 作用域 | 允许的作用域 | 顶层 VF vs 嵌套 Callee | Cube 调 VF、普通 kernel 调 `vf.*`、VF 调受限 op | 每条拒绝必须配紧邻合法对照 |
| 设备/生命周期 | 连续同卡 NPU Tensor | 默认/显式 stream、`block_dim=1` | 非 NPU、跨设备、显式 `block_dim=0`；AICPU Tensor 加测非连续 `x.T` / `x[:,::2]` | AICPU Tensor 非连续时断言未提交；Ptr 按 kernel 地址契约验证。AICore Host 接受同卡非连续 Tensor，用主机 mock 核实提交，用设备参考结果验证声称支持的 stride |

## VF 与 Tile 专项必查点

- **VF 寄存器角色**：区分 `RegTensor`/`MaskReg`/`AddrReg`/`UnalignReg`（`MaskReg` 底层 `UINT16` 不可用于推数据结果 dtype）。
- **VF mask 与非对齐访存**：全开、全关、尾 lane（如 37/64）校验 `ZEROING`/`MERGING` 与尾部保护区；`load_unalign_init`/`store_unalign_flush` 成对验证。
- **VF 标量与 SSA**：分别测字面量、折叠常量、动态标量；确认 SIMD/SIMT VF 均按 SSA 生成（`backend_cce_vf_ops.cpp` 前置 `dst`）。
- **Tile 物理约束与视图组**：分清三个入口——① GM Tensor 归 `MemorySpace.DDR`，**公开 `TileType`/`make_tile` 分配显式拒绝 `DDR`**（`NotSupported`）；② 9 类片上空间字节对齐：`Vec`/`Mat`/`ScaleLeft`/`ScaleRight` 32B（其中 `ScaleLeft`/`ScaleRight` 另须等于配套 `L0A`/`L0B` 地址 `>> 4`）、`Acc`/`Bias` 64B、`Scaling` 128B、`Left`/`Right` 512B；③ 仅底层对齐 helper `_validate_tile_addr_alignment` 对 `DDR` 早退。另核对 `reinterpret` footprint 不超源、不继承 `valid_shape`；`TileGroup` 轮转次数 `> depth` 校验多列 `mutex_ids` 继承。
- **Struct 与聚合存储**：前端测函数式 `pl.struct("Name", field=val)` 的 C++ 关键字拦截（`_struct_parser.py:_CPP_KEYWORDS`）、不存在字段/错类型赋值、跨分支同类型/字段布局一致，以及 1D 标量 `pl.array(N, /, *, dtype=...)` 的位置/关键字约束、低比特拒绝与静态越界 `OutOfRange`；核心 IR 侧（`PR !8209`）测 `StructType`/`StructField`、`Program::structTypes_` 拓扑序、`TypePtr` 属性、6 个源级局部存储 op（`local.alloc`/`ptr.{field,index,load,store,copy}`）与 `io_text` round-trip；`pl.ssbuf_load`/`pl.ssbuf_store` 注意当前后端按 `sizeof(T) / sizeof(uint32_t)` 搬运（非 4B 倍数会静默截断尾字节）。

## 精度用例与防坑比对方案

全 0、全 1 或无 seed 随机数据容易隐藏 bug；Python 无限精度整数与 `float64` 不能直接当硬件参考。

| ID | 场景 | 定向输入与具体比对/解决方案 |
|---|---|---|
| PREC-01 | 特殊值 `±0` | 输入 `[-0.0, +0.0]`；普通 `==` 无法分辨符号位，必须同时断言 `torch.equal(torch.signbit(out), torch.signbit(ref))`（或整型按位视图比对） |
| PREC-02 | NaN / Inf | 分别放在二元操作数左/右侧；禁止盲目开 `equal_nan=True` 遮蔽意外 NaN——分步断言：① `isnan`、`isposinf`、`isneginf` 掩码逐位一致（防止 `+Inf`/`-Inf` 互换漏检；纯有限输入断言无 NaN/Inf）；② 仅对 `torch.isfinite(ref)` 做容差比对 |
| PREC-03 | 溢出与饱和 | 测最大有限值、超界值（如 `40000.0 → int16`）与次正规数；参考显式按 `SaturateMode` 模拟 `clip`/回绕并逐位比对，次正规数结合 FTZ 契约设合理 `atol` |
| PREC-04 | cast 舍入 | **整数目标或显式取整操作**：构造正负半整数 `±0.5/±1.5/±2.5/±3.5` 与低精度奇数整数回归点（FP16 `±1025`/`2047`、BF16 `±129`/`255`），将纯舍入与超界饱和拆成独立测试；`CAST_RINT` 用 `ref.to(torch.float64).round()`，`CAST_ROUND`（远离零）须先升精度再按整数与小数部分计算 `x64 = ref.to(torch.float64); trunc = x64.trunc(); trunc + x64.sign() * ((x64 - trunc).abs() >= 0.5)`（**禁止直接在 FP16/BF16 上算 `ref.sign()*(ref.abs()+0.5).floor()`**，否则 FP16 `1025+0.5` 会先舍入成 `1026`、BF16 `129+0.5` 会先舍入成 `130` 导致把正确整数判错）；整数结果做 `rtol=0, atol=0` 逐元素精确相等比对。**浮点目标 cast**：按目标格式的相邻可表示数、两者的中点及中点两侧选输入，并依该转换路径的模式计算期望。FP32 的 `0.25` 用 `CAST_RINT` 或 `CAST_ROUND` 转 FP16/BF16 都应精确保留。若契约要求保留 `-0.0` 符号位须额外断言 `torch.signbit`，若要求特定 NaN payload/位型须改用对应整型视图逐位比对 |
| PREC-05 | 整数除法 / 取模 / shift | 测四象限正负组合（含异号且不整除如 `-7 // 3`、`-7 % 3`）、负数右移（`-8 >> 1` 区分算术/逻辑右移）、边界移位量 `0`/`w-1`；按具体接口契约用定宽整型参考逐位比对——DSL 标量 `//`、`%` 在常量折叠与运行期 CCE（`BuildPythonIntegerDivModExpression`）均遵循 Python floor division 语义（向负无穷取整、余数与除数同号，`-7 // 3 == -3`、`-7 % 3 == 2`）；**shift 超位宽须按接口契约区分**：Tile `pl.shl`/`pl.shr` 的编译期常量移位量超出 `[0, w-1]` 在 UT 断言 `InvalidVal`（静态除零同样在 UT 拒绝），而 VF `vf.shift_right` 的 `reg_tensor` 模式明确定义移位量大于位宽的结果（无符号及有符号正数输出 `0`、有符号负数输出 `-1`，负数移位仍为未定义），需按正式文档设计正向用例而非负测 |
| PREC-06 | arange / 索引生成 | 覆盖 0、负起点、FP16 `2040` 精度台阶（`>2048` 步进变 2）、`DECREASE_ORDER` 与尾 mask；逐 lane 全量比对，不抽查首尾 |
| PREC-07 | 常量折叠损失 | 同一表达式双路对照（`tiling_key`/`pl.const` 编译期路径 vs 运行期标量路径），测 `2**24+1`、`2**53+1` 与窄整型溢出，断言双路逐位一致 |
| PREC-08 | 低精度累加 / 尾块与多路径对照 | 测大数吃小数（`[1e4]+[1e-2]*1024`）与 FMA 相消；搬运/尾块构造坐标编码（如 `inp[r,c]=r*cols+c+1`）并**先在目标 dtype 下校验所有元素两两唯一**（从 0 开始，FP16 能连续精确表示整数到 `2048`，BF16 到 `256`；当总元素数或单轴宽超限时——例如宽度 `2050` 的单行在 FP16 下 `2048`/`2049` 均舍入为 `2048`，仅拆行/列两轮仍会碰撞——须按进制基数 `2 ≤ B ≤ 连续精确整数上限` 将行列坐标拆成多轮可精确表示的分量，如 `col // B` 与 `col % B`，并校验各轮结果组成的坐标元组在目标 dtype 下两两唯一）+ 输出周边哨兵（`-9999.0`）双断言保护区未改；VF/SIMT 多实现各自先对独立 CPU 基准校验再互比 |

## 特性交叉用例

使用 `scripts/feature_links.py --feature <特性> --depth 1 --detail` 沿 `feature-links.json`（37 项特性、139 条双向边）检索 1 阶高度关联特性（需间接传导时再单独执行 `--depth 2` 并注明扩展理由），并围绕真实共享状态（片上内存/别名、`auto_mutex` 同步、缓存身份 A→B→A、控核/SK/图捕获、`auto-pipeline` AST 重写、`pl.struct`/`pl.array` 聚合类型、AICPU Launch、Sanitizer）设计针对性组合，在分析单以 `CROSS-*` 登记并由用例表「交叉」类型引用。

## Golden 与提交前自动扫描

- Golden 后缀：IR 用 `.pypto`，CCE 设备代码用 `.pypto.cce`，Host 启动 C++ 用 `.pypto.cpp`；同基名存放或收进 `<test>_data/`，更新后必须人工看 diff。
- 仅交付分析单和用例表时，用例标为 `未执行`。阶段 7 联合门禁通过并完成人工复核即交付。
- 本次修改了实现或测试代码，或任务明确要求审计已有代码时，进入阶段 8，运行 [pypto-pro-test-audit](../../pypto-pro-test-audit/SKILL.md)。下例扫描工作区代码改动。审计指定提交或文件时，将 `--diff` 替换为 `--commit <SHA>` 或 `--files <路径...>`。
  ```bash
  python3 .agents/skills/pypto-pro-test-audit/scripts/scan_test_coverage.py --diff --analysis <分析单.md> --tests <用例表.md> --markdown
  ```
