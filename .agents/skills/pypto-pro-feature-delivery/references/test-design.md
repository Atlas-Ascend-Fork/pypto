# 用例设计方法（PyPTO Pro）

## 三条派生原则

1. **从分析单派生**：每条校验点在用例表引用真实编号（`MOD-*`/`ORTH-*`/`PC-*`/`PD-*`/`IR-*`/`SCOPE-*`/`CF-*`/`PREC-*`/`CROSS-*`）；门禁验结构与类型覆盖，人工复核约束完整与真实执行路径。
2. **三态 + 合法邻居对照**：每校验点覆盖正向、边界、异常；每条作用域/模式拒绝用例旁配紧邻合法对照。
3. **完整文本用 golden**　UT 整文件比对 IR 和生成代码，禁用片段代替。每份 `.cce` 必须配套同一测试程序或 IR 的 `.pypto`。

## UT / ST 分层与执行硬规约

- **UT 优先全分支覆盖**（`python/tests/ut/pypto_pro/`、`framework/tests/ut/`）：参数门、builder、IR 构造/序列化/结构比较、Pro Pass、CCE codegen、Host mock launch。
- **ST-前冒烟**：`python/tests/st/pypto_pro/frontend/` 默认归前冒烟（`conftest.py`，`PR !8090`），验证核心上板路径、高风险交叉与精度基准。
- **ST-后冒烟**：耗时 corner case（大矩阵、多维尾块、长轮转压力等）标 `@pytest.mark.post_smoke`；`PYPTO_SMOKE_STAGE=pre|post|all` 切换（默认 `pre`，显式 `-m` 优先；目录无 `post_smoke` 时 `post` 以退出码 5 结束）。
- **ST 判据**：输入在 NPU、真实执行、显式 `torch.npu.synchronize()`、结果比对开启且参考正确；仅 `import torch_npu`/查设备/编译通过仍属 UT。
- **ST 禁止断言 IR 或生成源码**　IR 文本、节点、类型、属性、指令顺序、CCE、Host 启动源码及流水线变换后的源码均在 UT 检查。禁止在 ST 中直接断言或通过 helper、回调、读取生成文件做对比。已有混合用例复用原内核和参数，将上述断言移入 UT，保留 ST 的上板行为与结果校验。

执行硬规约（防静默未跑或测到 CANN 旧包）：
1. **同 shell `export PYTHONPATH` 并核对 `.so` 来源**（CANN 环境脚本会把 CANN `site-packages` 置顶）：
   ```bash
   source "${CANN_ROOT:?请设置 CANN 安装目录}/set_env.sh"
   export PYPTOPRO_JIT_ARCH=3510   # 或 9201，按当前 NPU 匹配
   export PYTHONPATH="$PWD/python:${PYTHONPATH}"
   python3 -c "import pypto, pypto_pro, pypto.pypto_impl as m; print(pypto.__file__, pypto_pro.__file__, m.__file__)"
   python3 -m pytest "${target_path:?请设置目标测试路径}" -q
   ```
   改 C++/binding 时按 [源码编译安装](../../../../docs/zh/install/build_and_install.md) 编装 run 包（确认可清旧产物再用 `python3 build_ci.py --clean --no_isolation`），新进程重核 `pypto.pypto_impl` `.so` 路径；禁仓根裸跑 `pytest`。
2. **ST 必标 `@pytest.mark.soc(...)`**：根 `conftest.py` 映射 `260→"950"`、`270→"960"`、其余→`"910"`；未标默认仅 `"910"`，在 950/960 静默过滤。
3. **运行模式**：单卡排查 `TILE_FWK_DEVICE_ID=0 PARALLEL_COMPILE=0 python3 -m pytest "${target_path:?请设置目标测试路径}" -q -s -p no:randomly`；单卡目录加速 `PARALLEL_COMPILE=1`（`PARALLEL_COMPILE_JOBS` 控线程，子进程/profiler 加 `@pytest.mark.skip_jit_discovery`，discovery 阶段不算上板）；CI 多卡 `-n`/`--device`/`--forked`（`os._exit()` 不触发 `atexit`，须用例内显式 `torch.npu.synchronize()`）；多卡分布式加 `@pytest.mark.world_size(N)` 与 `--cards-per-case N -m "world_size"`。

目录：`ir/op/`（builder/参数）、`language/`（parser/门/控制流/聚合）、`codegen/`（CCE golden）、`runtime/`（jit/pipeline/Host mock）、`framework/tests/ut/interface/src/`（C++ IR/反射/Pass/Backend）、`python/tests/st/pypto_pro/frontend/<特性>/`（上板 ST）。

## 参数校验用例矩阵

| 类别 | 正向 | 边界 | 异常 | 切断点 |
|---|---|---|---|---|
| dtype | 各合法指令路径 | 最低/高位宽 | 越白名单、低比特拒、跨操作数/标量错配 | `ConstFloat` 入整数 Tile、动态标量精确匹配 |
| 形状 | 最小合法形 | 单元素、末轴 1、恰满足分形 | 缺维、0/负维、形错配、rank-1 传 `order`、公开 `pl.TileType` 物理 `shape` 传动态维（`InvalidType`） | 三入口：GM `Tensor` 动态维（`int64`）；`pl.TileType` 物理 `shape` 编译期正整；`shape=[16,64]` 省略或 `valid_shape=[-1,-1]` 允许 `pl.set_validshape(t, [n, 64])`（`0≤n≤16`），静态有效区调报 `InvalidOperation`；内部 `_validate_tile_type_params`/`_validate_tile_layout_alignments` 遇符号维跳过不崩 |
| layout | 各支持 layout | 3510 ND→Vec FP32 `load_tile`：单列 `[32,1]` 省略或 `pl.DN` 升序 `order=[0,1]`；多列 `[32,32]` DN 降序 `order=[1,0]` | 单列 `pl.ND`/`pl.ZN` 报 `InvalidFormat`，多列 DN 升序 `order=[0,1]` 报 `InvalidFormat` | 先推默认 layout 再校验；核单列列主序与 32B 跨步对齐 |
| 分形 | 标准 512B | 恰填内框（16×16） | 行/列不整除内框 | Acc 1024B、MX scale 32B |
| 参数类型 | 合法类型（含三态布尔 `None`/`True`/`False`） | 省略/默认/`None`/`0` | 拼错、缺失、重复、位置关键字错、`bool`/`2.0` 入 `int`、裸整数代枚举、C++ 关键字、`pl.struct` 无字段/错类型 | 漏 `@_api_decl` 跳声明门；`pl.array(size, /, *, dtype=...)` 1D 标量、`size` 限位置/`dtype` 限关键字 |
| 取值范围 | 中间值 | `lo`/`hi`/`INT64_MIN`/`UINT64_MAX` | `lo-1`/`hi+1`、Tile 常量 shift 超位宽、超存储带 `2**64`、常量除零 | 窄化前验界；shift 按契约分（VF `vf.shift_right` `reg_tensor` 超位宽有定义输出） |
| 对齐 | 对齐 addr/offset | `alignment`、`0` | `alignment±1`、L1 分形切片错位 | MemorySpace 字节对齐 vs `c0=256/bit` 元素对齐；动态 offset 不误报 |
| 作用域 | 允许域 | 顶层 VF vs 嵌套 Callee | Cube 调 VF、普通 kernel 调 `vf.*`、VF 调受限 op | 拒绝旁必配合法对照 |
| 设备/生命周期 | 连续同卡 NPU Tensor | 默认/显式 stream、`block_dim=1` | 非 NPU、跨卡、显式 `block_dim=0`；AICPU Tensor 加非连续 `x.T`/`x[:,::2]` | AICPU Tensor/Ptr 非 NPU 或跨卡均不提交。同卡非连续 Tensor 拒绝，Ptr 通过。AICore Host 接同卡非连续，mock 验提交、设备基准验 stride |

## VF、Tile 与聚合存储专项

- **VF 寄存器与 mask 递减**：区分 `RegTensor`/`MaskReg`/`AddrReg`/`UnalignReg`（部分 PredReg 用 UINT16 占位，`vf.update_mask` IR 元数据取显式 dtype 或输入标量，设备端省略 dtype 默认 b32，禁从占位反推数据 dtype）。省略 `post_update`（默认 `False`）和显式 `False` 均只返 mask，`True` 返 mask + 原 dtype 剩余标量（测字面量/变量/表达式）；b8/16/32/64 每轮 256/128/64/32 元素（b64 经 `plt_b32`+`punpack`），用 31/32/33 验两轮余量 `0/0/1`、`0/0/0` 及尾 lane/保护区。
- **VF 非对齐访存与收尾**：读侧 `vf.load_unalign_init → vf.load_unalign_pre → vf.load_unalign`，写侧 `vf.unalign_reg_for_store → vf.store_unalign → vf.store_unalign_post`（测全开/全关/尾 lane/tracker 错配/漏收尾/残余字节）。`store_unalign_post` 的 `tile`/`align_reg`/`stride` 限位置、`post_update` 限关键字；核 `backend_cce_vf_ops.cpp` 标量 `vstas` 普通与 `POST_UPDATE` 分支（b64 步长翻倍）及 AddrReg 模式（配 `vstu`/`vsta`，按键存在性拒 `post_update`，省略与显式 `False` 分测）；与 [接口说明](../../../../docs/zh/api/pro_api/SIMD-API/Reg-API/data_movement/store_unalign_post.md) 有歧义时分记签名、实现与待确认契约。
- **VF 标量/SSA 与 Tile/Struct**：VF 分测字面量/折叠常量/动态标量，确认 SSA 前置 `dst`。Tile 核 9 类片上对齐与拒 `DDR`（见 `frontend-contract.md` 维度 ⑦）、`reinterpret` footprint 不超源且不继承 `valid_shape`、`TileGroup` 轮转 `> depth` 验多列 `mutex_ids`。聚合存储：前端测 `pl.struct`（`_CPP_KEYWORDS`/字段/跨分支布局）与 `pl.array`（位置关键字/低比特/静态 `OutOfRange`）；核心 IR（`PR !8209`）测 `StructType`/`Program::structTypes_` 拓扑序/`TypePtr`/6 源级 `local.alloc`/`ptr.*` 与 `io_text` 往返；`pl.ssbuf_load`/`store` 注意非 4B 倍数截断。

## 精度用例与防坑方案

全 0/全 1/无 seed 随机易藏 bug；Python 无限精度整数与 `float64` 不直作硬件参考。

| ID | 场景 | 定向输入与比对方案 |
|---|---|---|
| PREC-01 | `±0` | 输入 `[-0.0, +0.0]`；断言 `torch.equal(torch.signbit(out), torch.signbit(ref))`（或整型按位视图） |
| PREC-02 | NaN / Inf | 分别放二元左右侧；禁盲开 `equal_nan=True`——先逐位断言 `isnan`/`isposinf`/`isneginf` 掩码一致（纯有限输入无 NaN/Inf），再仅对 `torch.isfinite(ref)` 比容差 |
| PREC-03 | 溢出与饱和 | 最大有限值、超界值（如 `40000.0 → int16`）、次正规数；按 `SaturateMode` 模拟 `clip`/回绕逐位比对，次正规结合 FTZ 设 `atol` |
| PREC-04 | cast 舍入 | **转整数/取整**：测 `±0.5/±1.5/±2.5/±3.5` 与低精度奇数点（FP16 `±1025`/`2047`、BF16 `±129`/`255`），拆分舍入与饱和；`CAST_RINT` 用 `ref.to(torch.float64).round()`，`CAST_ROUND`（远离零）须升 `float64` 算 `trunc = x64.trunc(); trunc + x64.sign() * ((x64 - trunc).abs() >= 0.5)`（**禁直接在 FP16/BF16 上算 `(abs+0.5).floor()`**，否则 `1025+0.5→1026`、`129+0.5→130` 误判），整数 `rtol=0, atol=0`。**转浮点**：选相邻可表示数、中点与两侧（FP32 `0.25` 转 FP16/BF16 精确保留）；需 `-0.0` 查 `signbit`，需 NaN payload 按整型位视图比 |
| PREC-05 | 整除/取模/shift | 四象限异号不整除（`-7 // 3 == -3`、`-7 % 3 == 2`，常量折叠与 `BuildPythonIntegerDivModExpression` 均走 Python floor division）、负数右移 `-8 >> 1`、边界 `0`/`w-1`；Tile `pl.shl`/`pl.shr` 常量超 `[0, w-1]` 及静态除零在 UT 报 `InvalidVal`，VF `vf.shift_right` `reg_tensor` 超位宽按文档正向测（无符号/正→`0`，负→`-1`，负移位未定义） |
| PREC-06 | arange / 索引 | `0`、负起点、FP16 `2040` 台阶（`>2048` 步进 2）、`DECREASE_ORDER`、尾 mask；逐 lane 全量比对 |
| PREC-07 | 常量折叠损失 | `tiling_key`/`pl.const` 编译期 vs 运行期双路逐位一致，测 `2**24+1`、`2**53+1`、窄整型溢出 |
| PREC-08 | 低精度累加/尾块 | 大数吃小数（`[1e4]+[1e-2]*1024`）、FMA 相消；坐标编码（`r*cols+c+1`）**先在目标 dtype 验两两唯一**（连续精确整数上限 FP16 `2048`、BF16 `256`；超限时按基数 `2≤B≤上限` 拆多轮如 `col//B`、`col%B` 并验坐标元组唯一）+ 周边哨兵 `-9999.0`；VF/SIMT 多实现各自对独立 CPU 基准后再互比 |

`vf.astype` 查 [类型转换表](../../../../docs/zh/api/pro_api/SIMD-API/Reg-API/type_conversion/astype.md)：FP16→INT16 等宽、省略 layout、仅 `ZEROING`；饱和开 `±40000 → 32767/−32768`，关取低 16 位得 `−25536/25536`；NaN→0，±Inf→极值；分查未选 lane 置零与掩码存储不改保护区。

## 特性交叉、Golden 与阶段 8

- 仓根运行 `python3 .agents/skills/pypto-pro-feature-delivery/scripts/feature_links.py --feature vf.update_mask --depth 1 --detail`（替换特性名；需间接传导再 `--depth 2`），围绕真实共享状态（内存/别名、`auto_mutex`、缓存 A→B→A、控核/SK/图捕获、`auto-pipeline`、`pl.struct`/`pl.array`、AICPU、Sanitizer）登记 `CROSS-*` 并用「交叉」用例覆盖。
- Golden 后缀 `.pypto`/`.pypto.cce`/`.pypto.cpp`，同基名或入 `<test>_data/`，更新须人工看 diff。
- 同一 UT 用实际传给 codegen 的输入生成 `.pypto`，用其输出生成 `.cce`，两份文件一并入库并分别完整比对。对齐参数、架构和目标，合并生成时按顺序保留所有目标的输入 IR。常用配对为 `foo.pypto` 与 `foo.pypto.cce`，统一代码生成沿用 `std.foo.pypto` 与 `std.foo.ucg.cce`。补齐缺失 IR 时沿用原用例，输出相同可共用 CCE，输入 IR 不同则分别校验。详见[检视规则](../../pypto-pro-code-review/references/test.md)。
- 仅设计时用例标 `未执行`，阶段 7 联合门禁通过并完成人工复核后，未指定审计即可交付。改动实现/测试或明确要求审计已有代码时，按 [SKILL.md 阶段 8 命令](../SKILL.md#常用命令)审计，沿用阶段 7 的 `source_flags` 和 `scope_flags`，只按审计范围替换 `--diff`。
