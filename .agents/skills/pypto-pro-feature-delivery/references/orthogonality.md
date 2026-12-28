# 特性正交矩阵（PyPTO Pro 基线）

分析单「特性正交」表逐行表态 `ORTH-01`~`ORTH-30`（`涉及`/`不涉及`/`待确认`）并按源码补充新机制。`scripts/feature_links.py`（`references/feature-links.json`）提供候选关联，不替代源码核实。仅「涉及」行填「证据」。其余行保留 ID、名称和表态，将依据写入「说明」，其他列留空。

## 1. 平台、编译特化与缓存

| ID | 核心判定与必查点 | 证据源 |
|---|---|---|
| `ORTH-01` 目标架构 | 核 `3510`（`a5` 弃用别名）、`9201`、`5101` 的实际支持。查平台能力表、PTO 头、内存模型、编译参数；`5101` 的统一核与 UCG-C++ 分开判断 | `framework/src/platform/platform.cpp`、`runtime/platform.py`、`runtime/compile_config.py`、`runtime/kirin/compile_config.py` |
| `ORTH-02` jit 缓存键 | 每个 `_TileJitKernel` 实例按 `(static_signature, dtype_hash, tilingkey_packed)` 复用变体。分别核对实例间隔离、实例内 A→B→A 复用和 `arch`、静态签名、datatype、tiling key 对应的产物目录（`debug_line_info` JIT 默认开、离线禁 `True`，`PR !8003`）。异步返回后须保持 `.so` 存活 | `runtime/jit.py`（`_resolve_spec_identity`、`_ensure_compiled`、`_prepare_parse_input`、`_make_artifact_build_dir`、`_make_tilingkey_dir`） |
| `ORTH-09` tiling-key 特化 | 常量折叠与动态路径一致、`is_valid` 裁剪非法组合。区分 Tiling 运行数据的 `tiling_mode=local_copy/direct_read` 与 key；核算 `tilingkey × datatype × arch` 编译预算 | `runtime/tilingkey.py`（`TilingKeyField`/`is_valid`） |
| `ORTH-10` datatype 特化 | 新 dtype 进 schema、`_validate_datatype_schema` 参数名匹配、`datatype.json` 与 A→B→A 目录隔离 | `runtime/jit.py`（`_validate_datatype_*`/`_datatype_hash`/`write_datatype_metadata`） |
| `ORTH-28` 编译期预算 | 变体数/编译时长是否触及 `compile_timeout`（默认 600s）或影响 AOT 并行编译 | `runtime/opc/_parallel_codegen.py` |

## 2. 执行域、控制流与同步模型

| ID | 核心判定与必查点 | 证据源 |
|---|---|---|
| `ORTH-04` 作用域 | 见「作用域子表」：`SectionKind` 四类，普通 `def` 内联、`@pl.vector_function` 生独立函数，分离核和 AICPU 走 `validate_target_ops`，统一核见 ORTH-08 | `framework/include/ir/stmt.h`、`transforms/validate_target_ops.cpp` |
| `ORTH-13` SIMT / SIMD VF | 核 `FunctionType`（`SIMD/SIMD_TILE/SIMT` 入口与 `CALLEE`）、寄存器角色（`Reg/Mask/Addr/UnalignReg`）、`SimtCallee` 限 `None`/单标量、SIMD Reg VF `while`/`if` 边界（见控制流子表）、SIMT 在 `3510/9201` 的 Vector 侧，分测独立入口和混合调用、Ptr 原子与远端 UB_MEM | `language/{_vf,_simt}_api.py`、`ir/op/{reg,simt}_ops.py`、`codegen/cce/cce_codegen.cpp` |
| `ORTH-24` AICPU 独立流程 | `SectionKind.Aicpu` 独立编译与 `validate_target_ops(Aicpu)`（`PR !8003`，不走 `auto_mutex`/`sanitizer`/`PGOVFRun`）、`aicpu_entry` 要求非空 Tensor/Ptr 均在选中流所在 NPU，仅 Tensor 须连续（`PR !7741`），细节见 `architecture.md` | `runtime/aicpu_compile.py`、`runtime/opc/aclnn_aicpu_codegen.py`、`runtime/jit.py` |
| `ORTH-08` CV 解析与生成 | `3510/9201` 分 target 检参数、动态维、符号和合并；`5101` 普通双目标按源序合为单 Program 与单入口。测纯 Cube、纯 Vector、交错 section、无 section 及跨段依赖，核 `include_all_sections` 和跳过单目标校验的边界 | `_parse_target_section`、`_parse_target_programs`、`_assemble_cv_source` |
| `ORTH-05` 控制流 | Tile 原地写，标量/寄存器为 SSA，聚合引用合流传地址。检查 `collect_written_vars`、`PhiState`/`LoopSlot`、`_validate_ref_merge` 与 `EmitCarriedAssignments` | `_control_flow_parser.py`、`_struct_parser.py`、`codegen/cce/cce_codegen.cpp` |
| `ORTH-06` 常量折叠 | 静态与动态路径一致、静态裁剪合法；核 `2^24`/`2^53` 防提前转浮点、负数整除/取模（`PR !6100`）、常量除零 | `_expr_evaluator.py`、`_expression_parser.py`、`ir/_operators.py` |
| `ORTH-07` auto-mutex 与手动同步 | `auto_mutex=True` 访存/别名/地址包含 mutex 与插同步（`AllocateMutexIds`→`InsertSync`）、真实 pipe（`PRO-CODEGEN-002`）、`auto_mutex=False` 禁 `mutex_ids`（`PR !7178`）、`PipeType.S` 组合（`PR !6905`）；**手动同步**核 `sync_src`/`sync_dst` 有向 `(set_pipe, wait_pipe)` 与 `event_id` 跨控制流配对及复用前已消费；**原子可见性**核 GM 原子与标量同址的 `dcci`、posted `atomic_store` 后本核 `dsb` 与跨核同步，见[原子操作约束](../../../../docs/zh/api/pro_api/SIMD-API/atomic/atomic_overview.md) | `transforms/auto_mutex_id_manager.cpp`、`transforms/insert_sync.cpp` |

## 3. 数据、内存与聚合类型

| ID | 核心判定与必查点 | 证据源 |
|---|---|---|
| `ORTH-17` 内存层级与别名 | 9 片上空间 + `DDR` + `Local`，按目标取子集。检查 `pl.reserve_memory` 和 Vec 高水位（局部指针/MemRef 空间一致且别名区分空间）；容量/原地写/`reinterpret`/`TileGroup` 多列 `mutex_ids`/地址包含（`04a88a364`）；后处理互斥（`relu_pre_mode` 限 `Acc` `PR !6651`，`pl.move` `DualModeSplitM/N` 与 `relu_pre_mode` 互斥 `PR !8135`）。**Scaling（FB）**：即 Fixpipe Buffer，按同一空间查容量（SoC `fbuf_size`）/复用/别名，L1 搬入按[接口约束](../../../../docs/zh/api/pro_api/SIMD-API/basic_data_structures/MemorySpace.md) 128B 对齐且单次 ≤4096B | `framework/include/ir/memory_space.h`、`ir/op/{tile,memory}_ops.py`、`auto_mutex_id_manager.cpp` |
| `ORTH-18` layout 与分形 | `5101` 禁显式 layout 及 Acc/Left/ScaleLeft/ScaleRight；`3510/9201` 的 `_apply_default_layout` 先于 `_validate_tile_layout_alignments`；512B/Acc 1024B/MX 32B（`PR !5979`）；GM NZ 映最后两维（`PR !5660`）；ND→Vec `load_tile` 交叉核列数/layout/`order`（`PR !7076`，见[参数校验用例矩阵](test-design.md#参数校验用例矩阵)） | `ir/op/{tile,memory}_ops.py` |
| `ORTH-19` dtype 位宽与对齐 | `c0=256/bit`（`PR !6963`）、9 片上字节对齐与拒 `DDR`（`PR !7467`，细节见 `frontend-contract.md`）、低比特白名单与 `reject_unsupported_types` 的 `9201` 专属声明检查、MX scale `addr>>4`（`PR !6868`）与末轴为 2（`PR !7393`） | `ir/op/{tile,memory}_ops.py` |
| `ORTH-20` stride 与 ListTensor | 非连续、跨设备、`make_list_tensor_desc`。`ParseStride` 清理旧文本全 `-2` 后，ND/NCHW/NCDHW 由 `NormalizeTensorView` 补连续 stride。核显式 stride、动态前缀、sub-byte 末轴与 `ptr.make_tensor` | `runtime/list_tensor.py`、`framework/src/interface/ir/type.cpp`、`ir/op/ptr_ops.cpp` |
| `ORTH-21` 动态 shape 与 `valid_shape` | 分清 **Tensor 动态 shape**（Host Launch ABI `int64`+sub-byte）与 **Tile `valid_shape`**（核内有效窗口，不直接耦合 Launch/控核）。核静态 `valid_shape` 不可动态改（`PR !7545`）、单侧分支运行时读（`PR !5403`）、`reinterpret` 不继承、`sanitizer_replay.py` 越界。**有效区边界**：声明静态维正且 ≤容量、`-1` 动态；省略/全动态可调 `set_validshape`，混静态维报 `InvalidOperation`；运行期已知常量下界普通 Tile 为 0、ConvTile 为 1；放开限制须分登对象、可改维与越界策略，不把动态值当常量 | `runtime/{shape_policy,entry_params,sanitizer_replay}.py`、`ir/op/tile_ops.py` |
| `ORTH-22` 多核切分与控核 | 实际核数 ≠ `block_dim` 或除不尽时的切分/尾块/跨核同步组；显式 `kernel[0]` 拒（`PR !6328`） | `get_block_idx`/`get_block_num` |
| `ORTH-23` distributed（`pld`） | 区分 UB_MEM 远端地址和 URMA 队列。查 `get_topology`/`validate_links`/`create_window(links=...)`、`win.channel_at(index)` 与 `pld.channel(win, buf, index=...)` 的索引，核 64B 对齐、容量、`nop`、`submit`、`drain`、`world_size` 与 barrier 顺序。**屏障**：`pld.barrier` 限 Vector 且全 rank 全部 AIV 参与（普通按 block/subblock 算号，SK 用逻辑号/数），各 AIV 跨步分摊 peer，交换前后各一次本地 `SyncAll`；核双槽 epoch、交替增减、leader 发布/等待，覆 peer 不整除、AIV>peer 及 ≥4 轮复用；默认刷各自 MTE3，核关闭分支与 MTE3→V 事件 0 不冲突；不排空写引擎，写可见性先 `Channel.drain`；`timeout` 为编译期 cycle（`None` 永久、`0` 不等、上界 `2^31-1`，前端拒非法） | `language/distribute.py`、`ir/op/dist_ops.py`、`include/pypto_distribute*.h`、[barrier 接口](../../../../docs/zh/api/pro_api/Communication-API/barrier.md) |

## 4. 运行时、流水、可观测与质量闭环

| ID | 核心判定与必查点 | 证据源 |
|---|---|---|
| `ORTH-03` auto-pipeline | 解析前重写 AST。检查新 op 读写角色、`_DESCRIPTOR_ONLY_OPS`、跨核 GM `make_tensor_group` 的槽数与双向事件。`preload=0` 也测，`_call_parser.py` 拒绝流水内 SIMT VF 启动 | `runtime/pipeline/{_analyzer,_cross_core_scanner,_sync_graph,_transformer}.py` |
| `ORTH-12` super-kernel | `sk_cap` 下逻辑 block 编号/数量、`__sk__`/`SK_BIND`、early-start V3 配置与同步组 | `runtime/jit.py`（`_make_sk_*`）、`include/pypto_block_meta.h` |
| `ORTH-14` 运行时 launch 与图捕获 | 普通 SIMD 核对原生绑定、DLPack/属性读取、动态维、结构体字节数和对齐；独立 SIMT 与 AICPU 查 ctypes。变更参数同步 `call_kernel`，切流、缓存命中及图重放验证每次实参 | `runtime/{entry_params,jit}.py`、`python/src/bindings/torch_launch_adapter.cpp`、`framework/src/interface/pypto_pro/runtime/kernel_launch.cpp`、`include/pypto_launch.h` |
| `ORTH-15` exception-dump | dump schema 由原生 `KernelSignature` 在绑定 kernel 时构建，dtype 到 dump 编码的映射见 `GetDumpTypeCode`（不支持的 dtype 绑定时单次告警并关闭 dump）、`(kernel, device, stream)` 隔离、回写真实 `block_dim`、`AdxTensorInfo.format=ADX_FORMAT_ND` 与 `_launch_args.json`（不含 `format`，`PR !8098`） | `runtime/exception_dump.py`（仅生成调试编译命令）、`framework/include/pypto_pro/runtime/exception_dump.h`、`runtime/{kernel_launch,exception_dump_callback}.cpp` |
| `ORTH-11` sanitizer | 对照普通 SIMD 内的 SIMT VF 插桩与独立 SIMT、AICPU 装饰期拒绝开启。按检测项核实记录布局。`ConvTile` 跳过部分边界。检查 ACL 恢复能力、流上初始化、正常完成与故障/中断的已提交前缀。初始化未证实、区域残缺或日志截断时标明证据范围，禁止据此判通过。区分等待超时重试与最终设备报错 | `transforms/sanitizer_pass.cpp`、`framework/include/ir/transforms/sanitizer_layout.h`、`runtime/{sanitizer_runtime,sanitizer_recovery,sanitizer_replay}.py`、`framework/src/interface/pypto_pro/sanitizer/replay.cpp` |
| `ORTH-25` 调试与观测 | `printf`/`dump_data`/`mark_stamp`/`profiler`/`pmu_trace`/`debug_line_info`（`PR !8003`）：**Data Dump** 核 stride/NZ C0/空间/有效区与 packed FP4 物理/逻辑序；**Profiling** 核打点架构/域/pipe 及 Host 双 shape 捕获重放；**设备打印/断言**核格式串、布尔条件、源码位置与共用 FIFO | `ir/op/debug_ops.py`、`include/pypto_{dump,profiler,assert}.h`、`runtime/{jit,compiler_diagnostics}.py`、`codegen/cce/code_emitter.cpp` |
| `ORTH-26` 诊断契约 | `_errors.py` 类、期望/实际/范围（`PR !8124`）、`Span`、首行错误码、`language/_cpp_keywords.py`、`compiler_diagnostics.py` 附 DSL 行（`PR !8003`） | `python/pypto_pro/{_errors,_error_codes}.py`、`_struct_parser.py`、`test_diagnostic_contracts.py` |
| `ORTH-16` 性能 | 从 Host 调用到 Device 完成的端到端耗时。核对缓存命中、参数处理、同步与搬运、double buffer、关闭 sanitizer/debug 时的开销。对照基线排查严重劣化，量化并解释必要开销 | `runtime/jit.py`、`framework/src/interface/pypto_pro/runtime/kernel_launch.cpp`、相关 codegen/pass、[运行时性能分析](development-rules.md#运行时性能分析) |
| `ORTH-29` 数值精度 | `AlgoMode` 省略、默认与高精度，VF 的 `precision`。核 `±0`、NaN/Inf、饱和/回绕、`.5` 舍入（`VFRoundMode`/`SaturateMode`）、移位、负整除、大数累加与折叠精度 | 见 `test-design.md` |
| `ORTH-27` 文本序列化与反射 | `GetFieldDescriptors`+手写分支、`.set_attr<T>`、`StructType` 外部标志、`TypePtr`、`InvalidExpr`、`TensorView`、`io_text` 往返、`structural_equal`/`hash`、`TupleTypeRegistry.types_equal()` 与跨 `.so` ABI | 见 `ir-impact.md` |
| `ORTH-30` 文档与 golden | `docs/{zh,en}/api/pro_api/`、`.pyi` 与 `.pypto`/`.pypto.cce`/`.pypto.cpp` golden 同步且人工看 diff | 对应文档与 golden |

## 作用域子表

| 作用域 | 判据 | 报错点 |
|---|---|---|
| Cube（section_cube） | op 操作数 MemorySpace 与 pipe 归属 Cube（禁调 SIMD/SIMT VF） | 分离核 `validate_target_ops`（`CoreMask::Cube`），统一核另查 parser/builder |
| Vector（section_vector） | 归属 Vector；可调 SIMD Reg/Tile VF、启动 SIMT VF | 分离核 `validate_target_ops`（`CoreMask::Vector`），统一核另查 parser/builder |
| AICPU（mode=aicpu_kernel） | `SectionKind.Aicpu` bare body（`uint32_t` 状态码 ABI）；允许标量/`Ptr`/局部聚合 `local.alloc`/`ptr.*`，禁 AICore/VF/SIMT | `validate_target_ops(Aicpu)` / `runtime/aicpu_compile.py` / parser |
| 纯 SIMT kernel（mode=simt） | Host 启动必填 `max_threads`（1–2048），仅 `3510` 与 `9201`，Vector target，检查线程块乘积。关闭 `auto_mutex`，不接受 `pipeline`、`tiling_key`、`datatype`、`sanitizer=True`、`sk_cap` | `jit` / `_validate_simt_launch_config` / `_infer_dynamic_ub_size` |
| SIMD VF / SIMT VF 函数体 | 区分 `SIMD/SIMD_TILE/SIMT_VF`（`fn[threads]` 必填 `max_threads`）与 `Callee`（直调 SIMT helper 必省略 `max_threads`；普通 `def` 内联不切域） | `_scope_manager.py` / `_call_parser.py` / `cce_codegen.cpp` |

**判定用例**：每条作用域禁止用例旁必配紧邻合法对照。

## 控制流子表

机制要点：① `collect_written_vars`（`_control_flow_parser.py`，`PR !6470`）；② `PhiState`/`LoopSlot`：单侧定义无外层绑定补 `ir.NoneType`（分支外读报 `NameNotFound`），双侧整型经 `_try_promote_if_merge_type` 提最小公共整型（`INT16+INT32→INT32`、`INT32+UINT32→INT64`），非整型同型同形，聚合按指针类型与存储寿命判定，值元组保 `debugInfo`；③ `CCECodegen::EmitCarriedAssignments` 用 `__next` 保同时赋值（`PR !6470`）；④ **SIMD Reg VF** 支持 `while True`+break、动态条件与携带状态循环（自然条件环内退出判断逐轮求值，continue 更迭代参，break 写返回槽），`cce_codegen.cpp:EmitFullPhiIf` 拒运行期非 bool 标量和 Tile 合流（bool 不受限），见 `python/tests/ut/pypto_pro/language/parser/test_control_flow.py` 与 `python/tests/st/pypto_pro/frontend/vf_api/test_vf_control_flow.py`。

| ID | 场景 | 需要确认的点 |
|---|---|---|
| CF-01 | if / else 分支内使用 | 整型公共提升、非整型/结构体/元组各自合流契约；三元条件仅求值一次 |
| CF-02 | for 循环（静态范围）内使用 | 0/1/多次迭代与末次步进边界 |
| CF-03 | while 循环内使用 | 每轮重算条件、多携带变量收敛退出；SIMD Reg VF 验动态次数、尾 mask 与未写区哨兵 |
| CF-04 | 两层及以上嵌套控制流 | 多层合流、内层 `for` 重绑外层同名变量（`collect_written_vars`）与作用域恢复 |
| CF-05 | break / continue | 提前跳出/跳过时同时赋值写回完整、同步仍成对 |
| CF-06 | 提前 return | 普通 `def` 内联多 `return` 避让 `return_val`/`returned` 冲突；AICPU `return <int>` 上报状态码；VF `Callee` 各路返回一致 |
| CF-07 | 动态 for（运行期边界） | 运行期上限/步长 0 次与多轮、同步配对、SIMD VF `uint16_t` 上界提升 |
| CF-08 | 循环携带变量（carry / yield） | `iterArgs_`/`returnVars_`/`ContinueStmt`/`BreakStmt` 数量一致；`a, b = b, a` 不覆写 |
| CF-09 | 分支内赋值并在分支后使用（phi 合流 / 单侧 NoneType 占位） | 单侧新变量补 `NoneType`（分支外读 `NameNotFound`），外层已有则合流；单侧 `set_validshape` 运行时读（`PR !5403`）；整型提升；兼容的引用可选不同根、不同字段，SIMD VF 禁引用合流 |
| CF-10 | 控制流中的返回值（各执行模式返回契约） | AICore void ABI（裸 `return`/`return None`）；AICPU `uint32_t` 状态码（裸 `return`=0、`return <int>` 上报 `KERNEL_STATUS`、非整型 `InvalidVal`）；`SimtVF` void、`SimtCallee` 限 `None`/单标量 |
| CF-11 | 控制流中通过出参写回（Tensor / Tile） | Tile 原地写各可达路径写满且同步齐；聚合引用写回选中的地址，`pl.copy` 的副本独立，拒绝循环局部分配逃逸；值元组保 `debugInfo` |
| CF-12 | 条件为编译期常量时的静态折叠分支 | 未命中分支静态裁剪，结果与运行期一致 |
