# 特性正交矩阵（PyPTO Pro 基线）

## 用法

本文件是 PyPTO Pro 的**正交基线清单（`ORTH-01`~`ORTH-30`）**。分析单「特性正交」表必须逐行表态
（`涉及` / `不涉及` / `待确认`），并按当前源码补充新机制。`scripts/feature_links.py` 沿双向图谱
（`references/feature-links.json`，100% 覆盖 `ORTH-01`~`ORTH-30`）给出候选关联提醒，
但不能替代回源码逐项核实。

每行填法：直接回答**判定问题**，按**检查方法**核对仓内真实代码，把源码文件/函数、文档、commit 或实测填入「证据」列。

## 1. 平台、编译特化与缓存

### ORTH-01 目标架构

- **判定问题**：新接口在 3510 / 9201 上分别可用吗？不可用时在编译期明确报 `NotSupported` 还是漏到后端生成非法指令？
- **检查方法**：核对 `@pl.jit(arch=...)`、前端 builder arch 校验、实际选中的 PTO 头文件与 `cce_codegen.cpp` 的 `IsRegisterBasedArch` 分支；确认 dtype 位宽与指令集差异。
- **证据源**：`runtime/platform.py`、`runtime/compile_config.py`、`codegen/cce/cce_codegen.cpp`。

### ORTH-02 jit 缓存键

- **判定问题**：新增参数或影响生成代码的语义变化是否进入缓存键？不进键会不会命中旧 `.so`？
- **检查方法**：核对 `KernelDef` 构造、`tiling_key` / `datatype` / `arch` / 静态签名子目录布局及缓存复用（`debug_line_info` 不改运行语义，JIT 默认开启，二进制交付禁 `True`，`PR !8003`）；异步 kernel 返回后 `.so` 句柄保持存活。
- **证据源**：`runtime/kernel.py`、`runtime/jit.py`（`_make_artifact_build_dir` / `_make_tilingkey_dir`）。

### ORTH-09 tiling-key 特化

- **判定问题**：新字段是否折叠为编译期常量？`is_valid` 是否裁剪非法组合？
- **检查方法**：核对常量折叠路径与动态路径一致性；核算 `tilingkey 组合 × datatype 组合 × arch` 编译预算。
- **证据源**：`runtime/tilingkey.py`（`TilingKeyField`、`is_valid`）。

### ORTH-10 datatype 特化

- **判定问题**：新 dtype 是否进入 datatype schema？特化产物目录与 `datatype.json` 是否一致？
- **检查方法**：核对 `_validate_datatype_schema` 参数名匹配、哈希目录与 A→B→A 交替调用隔离。
- **证据源**：`runtime/jit.py`（`_validate_datatype_*` / `_datatype_hash` / `write_datatype_metadata`）。

### ORTH-28 编译期预算

- **判定问题**：是否显著增加变体组合数或编译时长？是否触及 `compile_timeout`（默认 600s）或影响 AOT 并行编译？
- **检查方法**：核算特化维度乘积与新增 Pass 开销；核对 `runtime/opc/_parallel_codegen.py`。

## 2. 执行域、控制流与同步模型

### ORTH-04 作用域

见下文「作用域子表」。核心事实：
- `SectionKind` 包含四种：`Vector` / `Cube` / `VF` / `Aicpu`（`framework/include/ir/stmt.h`）。
- 普通 Python `def` 为解析期**原地内联展开**（不切换执行域）；只有 `@pl.vector_function` 生成独立设备函数。
- `validate_target_ops` 在 codegen 前按 `CoreMask` 交集判定落核合法性（覆盖 Cube / Vector / Aicpu）。

### ORTH-13 SIMT / SIMD VF 约束

- **判定问题**：SIMD Reg VF（`mode="simd"`）、SIMD Tile VF（`mode="simd_tile"`）、SIMT VF（`mode="simt"`）及各自嵌套 `Callee` 的可用接口、返回值与 ABI 是否一致？
- **检查方法**：核对 `FunctionType`（`SIMD_VF`/`SIMD_CALLEE`/`SIMD_TILE_VF`/`SIMD_TILE_CALLEE`/`SIMT_VF`/`SIMT_CALLEE`）、寄存器角色（`RegTensor`/`MaskReg`/`AddrReg`/`UnalignReg`）、`SimtCallee` 返回限 `None`/单标量、SIMD VF 禁 `while` 与运行期标量 phi `if/else`、SIMT 仅限 Vector target 与 `arch='3510'`。
- **证据源**：`language/_vf_api.py`、`language/_simt_api.py`、`ir/op/{reg,simt}_ops.py`、`codegen/cce/cce_codegen.cpp`。

### ORTH-24 AICPU 独立流程

- **判定问题**：AICPU kernel（`mode="aicpu_kernel"`）是否需要同步支持？bare body 约束与启动前校验满足吗？
- **检查方法**：确认 AICPU 走独立目标 `ir.SectionKind.Aicpu` 与 `validate_target_ops(SectionKind.Aicpu)`（`CoreMask::All` 放行 `ptr.make_ptr`/`ptr.make_tensor`、`struct.create`/`struct.set` 及源级 IR `local.alloc`/`ptr.*`）、独立编译（`runtime/aicpu_compile.py`、`aclnn_aicpu_codegen.py`，支持 `debug_line_info`，`PR !8003`），**不经过 AICore 专属 Pass（`auto_mutex`/`sanitizer`/`PGOVFRun`）**；确认 `aicpu_entry` 启动前校验 Tensor 连续性与同设备（`PR !7741`），且不把 Tensor 规则误套给 `Ptr`。

### ORTH-08 CV 自动分离

- **判定问题**：Cube 与 Vector 两次独立解析与代码生成的结果在 `_assemble_cv_source` 合并时是否参数、动态维与符号一致？
- **检查方法**：核对 `_parse_target_section`、`validate_target_ops` 与 `_parse_target_programs` → `_codegen` → `_assemble_cv_source`。

### ORTH-05 控制流与 SSA / 原地语义

见下文「控制流子表」。核心事实：
- 前端存储语义：除 **Tile 接口（片上固定地址原地写，非 SSA）**与 **1D 标量数组 `pl.array`（可变局部存储，赋名别名同一存储）**外，普通 Scalar、SIMD VF（`RegType`）、SIMT VF 均采用 **SSA 值表达**；函数式 `pl.struct("Name", field=val)` 跨分支/循环赋值须保证结构体类型名、字段名、顺序与类型完全一致（核心 IR 另已落地 `StructType` + 源级 `local.*`/`ptr.*`，见 `PR !8209`，尚未接入前端控制流）。
- 控制流值传播由三处协同保证：前端 `collect_written_vars`（`_control_flow_parser.py`）收集块内写集合（含内层 `for` 目标变量）、`PhiState`/`LoopSlot` 推导合流与单侧 `ir.NoneType` 空占位（分支外读报 `NameNotFound`）、后端 `CCECodegen::EmitCarriedAssignments` 通过 `__next` 临时量维持同时赋值语义（`PR !6470`）。

### ORTH-06 常量折叠

- **判定问题**：编译期常量路径与运行期动态路径结果是否一致？静态分支裁剪是否合法？
- **检查方法**：核对 `_expr_evaluator.py`、`_expression_parser.py` 与 `ir/_operators.py`；重点检查 `2^24` / `2^53` 附近整数是否提前转浮点、负数整除/取模方向（`PR !6100`）与常量除零拦截。

### ORTH-07 auto-mutex 与手动同步

- **判定问题**：`auto_mutex=True`（默认）时是否为新增访存、别名或地址包含子块正确分配 mutex ID 并插入同步？
- **检查方法**：核对 `auto_mutex_id_manager.cpp`（`pass::AllocateMutexIds`，`kernel.py` 调用）与 `insert_sync.cpp`（`pass::InsertSync`，`jit.py` 调用），确认新增访存的读写集合、真实硬件 pipe（`PRO-CODEGEN-002`）、`auto_mutex=False` 禁传 `mutex_ids`（`PR !7178`）以及 `PipeType.S` 同步模式组合（`PR !6905`）。
- **手动同步**。逐条对照 `pl.system.sync_src` 和 `sync_dst` 的有向 `(set_pipe, wait_pipe)` 与 `event_id`，沿分支、循环和提前退出核对配对。复用同一事件前，上一次等待应已消费对应信号。
- **原子可见性**。普通标量访存与绕过 DCache 的 GM 原子操作访问同一地址时，检查 `dcci` 的位置。对 posted `atomic_store`，检查后续本核访存所需的 `dsb` 和跨核交接所需的同步。[原子操作约束](../../../../docs/zh/api/pro_api/SIMD-API/atomic/atomic_overview.md)

## 3. 数据、内存与聚合类型

### ORTH-17 内存层级、容量与别名

- **判定问题**：涉及哪些 MemorySpace（`Vec`/`Mat`/`Acc`/`Left`/`Right`/`Bias`/`Scaling`/`ScaleLeft`/`ScaleRight`/`DDR` 共 10 类）？容量、原地写、`reinterpret`、`TileGroup` 轮转与地址包含（`04a88a364`）是否安全？
- **检查方法**：核对 `framework/include/ir/memory_space.h`、`ir/op/tile_ops.py`（`make_tile`/`make_tile_group`/`reinterpret`）、`ir/op/memory_ops.py` 与 `auto_mutex_id_manager.cpp`；确认多列 `mutex_ids` 继承、footprint 不越界、后处理参数与源空间/模式互斥（`relu_pre_mode` 限 `Acc`，`PR !6651`；`pl.move` 中 `DualModeSplitM`/`DualModeSplitN` 与 `relu_pre_mode` 互斥，`PR !8135`）。

### ORTH-18 layout / 分形 / ND-NZ / DN 推断

- **判定问题**：各操作数允许的 layout、默认推导顺序与分形对齐是否一致？
- **检查方法**：确认 `_validate_tile_layout_alignments` 在 `_apply_default_layout` 之后执行，核对普通 512B / Acc 1024B / MX scale 32B 分形（`PR !5979`）及 GM NZ 仅映射最后两维（`PR !5660`）。对 ND Tensor 到 Vec 的 `load_tile`，交叉检查列数、layout 和 `order`。单列省略 layout 与显式 DN 都测升序，显式 ND 测拒绝。多列 DN 分别测降序通过和升序拒绝（`PR !7076`）。参见[参数校验用例矩阵](test-design.md#参数校验用例矩阵)。

### ORTH-19 dtype 位宽与对齐

- **判定问题**：低比特（FP8/FP4/INT4）与各 MemorySpace 的对齐单位是否正确？不支持的低比特是否显式拒绝？
- **检查方法**：核对 `c0 = 256 / bit` 元素对齐（`PR !6963`）、9 类片上空间字节对齐（`Vec`/`Mat`/`ScaleLeft`/`ScaleRight` 32B、`Acc`/`Bias` 64B、`Scaling` 128B、`Left`/`Right` 512B；公开 `TileType` 分配显式拒绝 `DDR` 报 `NotSupported`，仅底层对齐 helper 对 `DDR` 早退，`PR !7467`）、低比特白名单（`PR !7181`/`!7763`）与 MX scale `addr >> 4`（`PR !6868`）及末轴为 2（`PR !7393`）。

### ORTH-20 stride、非连续输入与 ListTensor

- **判定问题**：非连续 Tensor、跨设备 Tensor 与变长 `ListTensor`（`make_list_tensor_desc`）的校验和 stride 语义是否完整？
- **检查方法**：核对 `runtime/jit.py`、`runtime/list_tensor.py` 与 `TensorView`（内存态空 stride 表示连续，文本 `-2` 哨兵须在 loader 归一化清零，`PR !7612`）。

### ORTH-21 动态 shape、shape policy 与 valid_shape

- **判定问题**：**Tensor 动态 shape**（`shape_policy.py` / `entry_params.py` 走 Host Launch ABI，含 `int64` 全链路与 sub-byte 打包换算）与 **Tile `valid_shape`**（核内片上有效窗口 `set_validshape` / `GetValidRow()/GetValidCol()`，不与 Launch/控核直接耦合，而是耦合 `memory`/`control_flow`/`simt_vf`/`sanitizer`/`pipeline`/`tile_alias`/`codegen`）是否分别处理正确？
- **检查方法**：核对 `runtime/shape_policy.py`、`runtime/entry_params.py`（Tensor 动态维 Launch ABI）、`ir/op/tile_ops.py`（静态 `valid_shape` 不可动态改，`PR !7545`）、单侧分支 `set_validshape` 运行时读取（`PR !5403`）、`pl.reinterpret` 不继承 `valid_shape` 以及 `sanitizer_replay.py` 越界校验。

### ORTH-22 多核切分与 block_dim（控核）

- **判定问题**：实际执行核数与请求 `block_dim` 不一致、任务除不尽实际核数时，切分、尾块与跨核同步组是否完整？
- **检查方法**：核对 `get_block_idx` / `get_block_num`、显式 `kernel[0](...)` 拒绝（`PR !6328`）与控核边界 ST。

### ORTH-23 distributed（pld）与跨设备

- **判定问题**：是否涉及跨卡通信？64B 地址对齐、通道容量、多卡 barrier 顺序与 `world_size` 约束是否满足？
- **证据源**：`language/distribute.py`、`ir/op/dist_ops.py`、`include/pypto_distribute.h`。

## 4. 运行时、流水与可观测工具链

### ORTH-03 auto-pipeline

- **判定问题**：新调用形式、聚合变量或新访存能否被 `runtime/pipeline/_analyzer.py` 识别？stage 划分与跨核同步是否仍正确？
- **检查方法**：确认 auto-pipeline 是解析前 AST 重写（`_prepare_parse_input` → `transform_pipeline`）；核对 `PipelineConfig` 参数校验（`PR !6384`）与不兼容模式显式拒绝（如拒绝 SIMT，`PR !7653`）。

### ORTH-12 super-kernel

- **判定问题**：开启 `sk_cap` 后，逻辑 block 编号/数量、`__sk__` / `SK_BIND` 入口与同步组是否仍成立？
- **证据源**：`runtime/jit.py`（`_make_sk_caller_parts` / `_make_sk_bind_block`）、`include/pypto_block_meta.h`。

### ORTH-14 运行时 launch 与图捕获重放

- **判定问题**：新参数是否同步 `entry_params` 与 `call_kernel` ABI？换 stream、命中缓存或进入 `npugraph` 图捕获重放时资源绑定是否安全？
- **证据源**：`runtime/entry_params.py`、`runtime/jit.py`、`include/pypto_launch.h`、`test_npugraph_scope.py`。

### ORTH-15 exception-dump

- **判定问题**：新增访存、dtype 或入口参数是否影响异常 dump schema（`_PL_DTYPE_TO_DUMP_DTYPE` 供 Tensor/Ptr/Tiling，`_PL_DTYPE_TO_ACL_DTYPE` 供 Scalar，表外 dtype 单次告警）、per-launch `(kernel, device, stream)` 状态隔离、真实 `block_dim` 回写？校验产物须分清位置：`AdxTensorInfo.format = ADX_FORMAT_ND` 写入 ADX 张量描述符（dump 数据头），`_launch_args.json` 记录 `direction`、`dynamic_slots`、`block_dim` 等启动信息（不含 `format`，`PR !8098`）。
- **证据源**：`runtime/exception_dump.py`、`backend/call_back/exception_dump_callback.cpp`。

### ORTH-11 sanitizer

- **判定问题**：编译期拦不住的动态越界/对齐/重叠是否需要接入 `sanitizer_pass.cpp`？日志二进制格式是否严守仅尾部追加契约？`ConvTile` 未适配边界跳过（`IsConvTile`，`PR !8135`）是否不影响同 kernel 普通 Tile 检测？关闭时是否零开销？
- **证据源**：`transforms/sanitizer_pass.cpp`、`framework/include/ir/transforms/sanitizer_layout.h`、`runtime/sanitizer_replay.py`。

### ORTH-25 调试与观测

- **判定问题**：新接口或缓冲形态在 `printf` / `dump_data` / `mark_stamp` / `profiler` / `pmu_trace` / `debug_line_info`（`// line` 注释，JIT 默认开、离线二进制交付禁 `True`，`PR !8003`）下是否可观测且不破坏正常计算？
- **Data Dump**（`data_dump`）核对 GM Tensor 的 stride、NZ 的 C0、Tile 内存空间和运行时有效区。用独立参考解码 packed FP4 窗口，比较物理序和逻辑序的实际元素。
- **Profiling**（`profiling`）核对设备打点的架构、执行域和 pipe。Host 侧用两个不同 shape 的启动先捕获再采集重放，逐任务检查算子名、核型、dtype 与 shape。
- **设备打印与断言**（`device_debug`）核对标量格式串、布尔条件、源码位置，以及 printf 与 Data Dump 共用的打印 FIFO。
- **证据源**：`ir/op/debug_ops.py`、`include/pypto_{dump,profiler,assert}.h`、`runtime/jit.py`、`runtime/compiler_diagnostics.py`、`codegen/cce/code_emitter.cpp`。

### ORTH-26 诊断契约

- **判定问题**：非法输入是否选中正确的 `_errors.py` 错误类、包含期望值/实际值/合法范围（`PR !8124`）、带用户 `Span` 并保留跨语言首行错误码？命名是否拦截 C++ 关键字（`language/parser/_struct_parser.py:_CPP_KEYWORDS`）？bisheng 编译失败时能否经 `compiler_diagnostics.py` 附 DSL 源码行（`PR !8003`）？
- **证据源**：`python/pypto_pro/_errors.py`、`_error_codes.py`、`language/parser/_struct_parser.py`（`_CPP_KEYWORDS`）、`runtime/compiler_diagnostics.py`、`test_diagnostic_contracts.py`。

## 5. 质量属性与闭环

### ORTH-16 性能

- **判定问题**：是否引入冗余同步/搬运、破坏 double buffer 或在 sanitizer/debug 关闭时增加开销？

### ORTH-29 数值精度

- **判定问题**：`±0` 符号位、双侧 NaN/Inf、饱和 vs 回绕、`.5` 半值舍入模式（`VFRoundMode` / `SaturateMode`）、移位符号扩展、负数整除、大数累加与常量折叠精度是否定义清晰？

### ORTH-27 文本序列化 round-trip 与反射

- **判定问题**：新增 IR 节点/字段是否登记到 `GetFieldDescriptors`（驱动常规 `IRNode` 相等/哈希与 Python binding）并同步核对 `Type` 子类、`Var`（`EqualVar`）/`MemRef`（`EqualMemRef`/`SameAllocation` 及 `hashVarIdentity`）以及 `io_text`（`TextDump`/`TextLoad`）的手写分支？`REGISTER_OP` 是否显式 `.set_attr<T>` 登记属性白名单？`StructType` / `Program::structTypes_`（构造收集、导出按 `StructDeclarationOrder` 拓扑序，`PR !8209`）、`TypePtr` 属性、`io_text` dump→load→dump 往返、C++ `structural_equal`/`hash`（`TupleType` 仅比有序元素类型，`StructType` 名义比对）、前端 `TupleTypeRegistry.types_equal()`（叠加 `debugInfo` 类别）与跨 `.so` ABI 是否闭环？

### ORTH-30 文档与 golden 一致性

- **判定问题**：`docs/zh/api/pro_api/`、`docs/en/api/pro_api/`、`.pyi` 桩及 `.pypto` / `.pypto.cce` / `.pypto.cpp` golden 是否同步更新且人工看过 diff？

## 作用域子表

| 作用域 | 判据 | 报错点 |
|---|---|---|
| Cube（section_cube） | op 操作数 MemorySpace 与 pipe 是否归属 Cube（禁调 SIMD/SIMT VF） | `validate_target_ops`（`CoreMask::Cube`） |
| Vector（section_vector） | 归属 Vector；允许调用 SIMD Reg VF / SIMD Tile VF / 启动 SIMT VF | `validate_target_ops`（`CoreMask::Vector`） |
| AICPU（mode=aicpu_kernel） | `SectionKind.Aicpu` bare body（`uint32_t` 状态码返回 ABI）；允许标量/`Ptr`/`struct.create`/`struct.set`（`validate_target_ops` 亦放行 6 个源级存储 op `local.alloc`/`ptr.{field,index,load,store,copy}`），禁 AICore / VF / SIMT 设施 | `validate_target_ops(Aicpu)` / `runtime/aicpu_compile.py` / parser 作用域检查 |
| 纯 SIMT kernel（mode=simt） | Host 启动入口须指定 `max_threads`，仅 Vector target，当前仅 `arch='3510'` | `_parse_target_programs` / `_codegen` / parser |
| SIMD VF / SIMT VF 函数体 | 区分 `SIMD_VF`/`SIMD_TILE_VF`/`SIMT_VF`（`fn[threads](...)` 须指定 `max_threads`）与各自 `Callee`（直接调用的 SIMT helper 须省略 `max_threads`，普通 `def` 内联不切域） | `_scope_manager.py` / `_call_parser.py` / `cce_codegen.cpp` |

**判定用例**：每条作用域禁止用例旁必须配一条紧邻的合法对照组。

## 控制流子表

关键机制（Pro 实际实现）：
1. **`collect_written_vars`**（`_control_flow_parser.py`）：收集块内赋值变量与内层 `for` 目标变量（`PR !6470`），决定外层合流集合。
2. **`PhiState` / `LoopSlot`、整型公共提升与单侧占位**：
   - **单侧赋值**：须区分进入分支前是否已有外层绑定——已有外层绑定时与外层值合流；分支内首次定义时未赋值侧补 `ir.NoneType` 占位（分支外读取报 `NameNotFound`）。
   - **双侧/多路合流**：① **整型标量**允许经 `_try_promote_if_merge_type` 提升至能容纳各路值的最小公共整型（如 `INT16 + INT32 → INT32`、`INT32 + UINT32 → INT64`，无公共整型才报错）；② **非整型标量/向量**须类型与 shape 一致；③ **`pl.struct`** 须类型名与字段布局完全一致；④ **值元组**须经 `TupleTypeRegistry.types_equal()` 保持元素类型与 `debugInfo` 类别一致。
3. **`CCECodegen::EmitCarriedAssignments`**：循环回边与 `break`/`continue` 通过 `__next` 临时量实现同时赋值语义，防止 `a, b = b, a` 退化为顺序覆写（`PR !6470`）。
4. **SSA vs Tile 出参差异**：Scalar/VF/SIMT 变量靠 phi/carry 传播；Tile 为原地修改缓冲，跨分支/循环需核对每条可达路径的写入、单侧 `set_validshape` 运行时读取（`PR !5403`）与 `auto_mutex` 同步配对。
5. **VF 专属限制**：SIMD Reg VF 内不支持 `while` 及运行期标量/Tile phi `if/else`（`cce_codegen.cpp:EmitFullPhiIf`）。

| ID | 场景 | 需要确认的点 |
|---|---|---|
| CF-01 | if / else 分支内使用 | 整型标量按最小公共整型提升、非整型/结构体/元组按各自合流契约检查；三元条件仅求值一次（无副作用重跑） |
| CF-02 | for 循环（静态范围）内使用 | 覆盖 0 次、1 次、多次迭代与末次步进边界 |
| CF-03 | while 循环内使用 | 每轮重算条件、多携带变量收敛退出；SIMD Reg VF 拒绝 `while` |
| CF-04 | 两层及以上嵌套控制流 | 多层合流、内层 `for` 重绑外层同名变量（`collect_written_vars`）与作用域恢复 |
| CF-05 | break / continue | 提前跳出或跳过本轮时同时赋值写回完整、同步仍成对 |
| CF-06 | 提前 return | 普通 `def` 内联多条 `return` 避让用户变量名 `return_val`/`returned` 冲突；AICPU 提前 `return <int>` 上报状态码；VF `Callee` 各路返回类型一致 |
| CF-07 | 动态 for（运行期边界） | 运行期上限/步长下 0 次与多轮行为、同步配对及 SIMD VF `uint16_t` 上界提升 |
| CF-08 | 循环携带变量（carry / yield） | `iterArgs_`/`returnVars_`/`ContinueStmt`/`BreakStmt` 数量一致；交叉交换（`a, b = b, a`）不覆写 |
| CF-09 | 分支内赋值并在分支后使用（phi 合流 / 单侧 NoneType 占位） | 单侧新变量补 `NoneType` 占位（分支外读报 `NameNotFound`），外层已有绑定则与外层合流；单侧 `set_validshape` 汇合后按运行时有效区读取；整型标量按公共类型提升，双侧 `pl.struct` 须类型名与字段布局一致 |
| CF-10 | 控制流中的返回值（各执行模式返回契约） | AICore `@pl.jit` 为 void ABI（仅裸 `return`/`return None`）；AICPU `@pl.jit(mode="aicpu_kernel")` 为 `uint32_t` 状态码 ABI（裸 `return`=0，`return <int>` 如 `return 1` 上报 `KERNEL_STATUS`，非整型报 `InvalidVal`）；`SimtVF` 须 void、`SimtCallee` 仅允许 `None` 或单标量 |
| CF-11 | 控制流中通过出参写回（Tensor / Tile） | Tile 原地写跨分支/循环各可达路径写满、同步齐全；`pl.struct` 值语义跨分支保持类型/字段一致，值元组跨控制流保 `debugInfo` 类别 |
| CF-12 | 条件为编译期常量时的静态折叠分支 | 未命中分支静态裁剪，常量条件结果与运行期语义一致 |
