# Pro 架构与模块地图

从用户入口反查实际消费者。下文 Python 短路径相对 `python/pypto_pro/`，C++ `transforms/` 相对 `framework/src/interface/ir/`，`backend/` 和 `codegen/` 相对 `framework/src/interface/pypto_pro/`。

## 七个环节与目标差异

1. `runtime/jit.py:jit` 生成 `_TileJitKernel`。实例内缓存键为 `(static_signature, dtype_hash, tilingkey_packed)`。`arch`、`debug_line_info`、`tiling_mode` 等装饰器配置随实例保存。按 `_ensure_compiled` 区分命中和 `_compile_variant` 冷编译。
2. `_parse_ir` → `_prepare_parse_input` 为本次编译建立 `KernelSourceInfo`，可先改写流水 AST。`_parse_target_programs` 选目标，`runtime/kernel.py:parse_target_program` 调 AstParser，按调用类型走形参门、类型门与 builder。
3. IRBuilder → `ir::Program`。追查 Function、类型、存储空间、属性与 `Span`，特别留意 `StructType`、`TensorView` 和 `MutexTileType`。
4. 解析时按开关分配 mutex ID。随后经 Python 侧的 `reject_unsupported_types`、按需 `validate_target_ops`、Tile VF 的 `PGOVFRun`、按开关 `insert_sync(int(arch))` 与 `sanitizer`。适用条件见 [IR 影响](ir-impact.md)。
5. `_codegen` → `_codegen_target_cce` → `_assemble_cv_source`。普通 SIMD 的目标选择见下表。独立的 UCG-C++ 检查和发射入口在 `codegen/unified/`，`get_jit_compile_config` 当前只接 CCE 后端。不要把 `unified_core` 当成启用 UCG 的选项。
6. `runtime/compile_config.py` 生成 bisheng 参数，区分 `kernel.cpp`、`call_kernel.cpp` 和离线交付。JIT 默认开启 `debug_line_info`，`compiler_diagnostics.py` 回映 DSL 行，离线二进制默认关闭并拒绝显式 `True`。
7. `_build_launch_entry` 区分三条路径。普通 SIMD 经 `_build_simd_launch_entry` 一次绑定原生入口，`python/src/bindings/torch_launch_adapter.cpp` 读取 Torch 参数，`framework/src/interface/pypto_pro/runtime/kernel_launch.cpp` 打包 ABI。独立 SIMT 走 ctypes 的 grid 与 thread block 各三维启动，AICPU 走独立 `aicpu_entry`。核对真实流、设备、参数顺序、临时 Tiling 生命周期和错误回传。

| 目标 | 普通 SIMD 解析与生成 | 编译与资源检查 |
|---|---|---|
| `3510`（弃用别名 `a5`） | Cube、Vector 分别解析，保留匹配目标再合并 | `-xasc`，混合核 1:2 |
| `9201` | 同样分目标，按目标校验 op | `-xasc`，混合核 1:1，另核 HF4 与 SIMT |
| `5101`（Kirin9050） | 普通双目标合为 Cube 入口，`include_all_sections=True` 按源码顺序保留两个域，纯 Vector 也走单 Program，合并体跳过单核放置校验 | `runtime/kirin/compile_config.py` 用 `-x cce`、`dav-l510`，混合配置 1:1。累加器使用 Mat，Mat→Vec 走 FIX |

平台能力由 `framework/src/platform/platform.cpp:GetNpuArchSpec` 经 `pypto_impl.GetNpuArchSpec` 共享。`runtime/platform.py` 负责归一化和 `is_unified_core`。区分可生成目标代码、当前板卡可 launch 和某条指令可用，分别找证据。

## 设备交付入口

按调用方要源码还是可加载对象选择 MOD-01/05/06/07：
- **`export_device`**（`python/pypto_pro/interop.py`）：导出 ABI v1 设备源码与传递依赖头（无 Host launcher），仅接未配置普通 SIMD 入口且归一化目标为 `3510`。核对启动特化、sanitizer、SK、tiling、打印依赖（区分传 codegen 的 `debug_line_info` 与触发拒绝的 `needs_print_debug`）、动态 UB 与跨任务同步拒绝路径。`shapes` 精确覆盖全部 Tensor（含固定 shape），核对 ND、秩、固定维与共享符号；按声明序保留按值标量与 Tensor，合并引擎访问方向，内部补动态维；单 Cube/单 Vector/混合的 AIV lanes 为 0/1/2；外部调度方单编单逻辑 block 并负责排空流水与写入可见性。见 [导出约束](../../../../docs/zh/api/pro_api/Utils-API/compilation_and_execution/export_device.md)。
- **`DeviceKernel.build_kernel`**（`runtime/device_compile.py`）：当前限定 `3510`、固定具体维度、仅单 Cube 或单 Vector 引擎、ND 按输入后输出排列，生成对象与 JSON；勿将此限制套到源码导出。

## 三条支路与数据语义

- **auto-pipeline（ORTH-03）** 由 `_prepare_parse_input` 在解析前调用。`runtime/pipeline/` 的 `_analyzer.py` 提取 stage，`_cross_core_scanner.py` 识别 TileGroup 和 GM TensorGroup 的读写角色，`_sync_graph.py` 安排同步，`_transformer.py` 生成 section 与环形缓冲。增加调用形式时核对别名和描述符操作，含 `preload=0`，保留对 SIMT 的拒绝。
- **AICPU（ORTH-24）**：须显式 `mode="aicpu_kernel"`（无自动分类），走 `SectionKind.Aicpu`、`runtime/aicpu_compile.py`、`runtime/opc/aclnn_aicpu_codegen.py`、`jit.py:aicpu_entry`；经 `validate_target_ops(Aicpu)`（`CoreMask::All` 放行 `ptr.make_ptr`/`ptr.make_tensor` 及 `local.alloc`/`ptr.{field,index,load,store,copy}`），生成 `uint32_t` 状态码 bare body（裸 `return`=0，`return <int>` 上报 `KERNEL_STATUS`，支持 `debug_line_info`，`PR !8003`）；**不走 AICore Pass（`auto_mutex`/`sanitizer`/`PGOVFRun`）**；launch 前检查非空 Tensor/Ptr 均在选中流所在 NPU，仅 Tensor 另验连续性（`PR !7741`）。`pl.numel(t)` 仅在此域接受 GM Tensor，静态维可折叠，动态维保留运行期表达式。
- **SIMT / SIMD VF（ORTH-13）**：核内函数分两类：① 普通 Python 函数（`@pl.inline` 已弃用）解析期**原地内联**（无独立 `ir::Function`、不切域）；② `@pl.vector_function` 生成独立 `ir::Function` 与执行域，分 `mode="simd"`/`"simd_tile"`/`"simt"`。C++ `FunctionType` 的入口为 `SIMD_VF`/`SIMD_TILE_VF`/`SIMT_VF`，子函数为 `*_CALLEE`，Python 绑定使用 `SimdVF`、`SimtCallee` 等名称。SIMT `max_threads` 约束：Host 启动 `@pl.jit(mode="simt", max_threads=...)` 与方括号启动 VF `fn[threads](...)` 必填 `max_threads`；直接调用的 SIMT helper（`SIMT_CALLEE`）**必须省略 `max_threads`**。SIMT 运行在 `3510` 或 `9201` 的 Vector 侧。区分纯 SIMT、Vector 启动 VF 和混合核内的 VF，核对 `max_threads` 在 1–2048 内以及实际线程数乘积。独立 `SimtKernel` 装饰期拒绝 `pipeline`、`tiling_key`、`datatype`、`sanitizer=True` 和 `sk_cap`，见 `runtime/jit.py`。
- **数据语义**：
  - **Tile（非 SSA 原地写）**：绑定固定片上地址（`TASSIGN`），算子落无返回值 `AssignStmt(targets_={}, value_=Call(...))`，靠 `auto_mutex`/`insert_sync` 保序。
  - **Scalar / SIMD VF（`RegType`）/ SIMT 逐线程标量（SSA）**：赋值生新 `Var`，分支靠 `IfStmt::returnVars_`+`YieldStmt`，循环靠 `IterArgStmt`+`ContinueStmt`/`BreakStmt`（`EmitCarriedAssignments` 用 `__next` 保同时赋值）；SIMD VF 后端自动声明 `RtWrap<T>` 前置为 `dst`。
  - **聚合存储与值元组** 见 [前端契约](frontend-contract.md)。`@pl.struct`、函数式 `pl.struct`、`pl.struct_array` 和 `pl.array` 通过 `local.alloc`、`ptr.{field,index,load,store,copy}` 降到 `backend_cce_local_ops.cpp`。`b = a` 共享存储，`pl.copy(a)` 分配独立副本。Eager JIT 的结构体形参按 GM 引用传入。`pl.make_tuple` 是值元组，内部引用仍保留别名，查 `TupleTypeRegistry.types_equal`。

## 模块 → 源码 → 可改动类型

| MOD | 环节 | 源码入口 | 常见改动 |
|---|---|---|---|
| 01 | 对外接口 & jit/aot | `python/pypto_pro/interop.py`、`runtime/{jit,kernel,shape_policy}.py`、`language/{_api,_vf_api,_simt_api,_system_api,distribute}.py`、`language/typing/*` | 新 `pl.jit` 参数、launch 入口、`@_api_decl`、`@pl.struct`、shape policy、设备导出 |
| 02 | AstParser | `language/parser/*`（含 `_struct_parser.py`）、`ir/op/{tile,memory,elementwise,matmul,reduction,vector,reg,simt,hif4,local,scalar,atomic,debug,dist,ptr,system}_ops.py` | 新 `@op_impl`/`@op_impl_ast`、参数门、控制流、聚合类型解析 |
| 03 | IRBuilder 与 IR | `ir/{type,builder,op_conversion,_utils,_limits}.py`、`framework/include/ir/`、`framework/src/interface/ir/`（含 `op/local_ops.cpp`、`transforms/io_text_*`、`transforms/struct_type.{h,cpp}`）、`python/src/bindings/ir/ir.cpp` | 新 Op/Attr(`TypePtr`)/Type(`StructType`/`structTypes_`)、`GetFieldDescriptors`、`f_deduce_type`、`type_check_pass.cpp`、`io_text`/`StructDeclarationOrder`、binding/`.pyi` |
| 04 | Pro Pass | `ir/op/hif4_ops.py`、`transforms/{auto_mutex_id_manager,validate_target_ops,insert_sync,sanitizer_pass}.cpp`、`transforms/{visitor,mutator,passes,pass_context}.cpp`、`python/src/bindings/ir/pass.cpp`（`PGOVFRun`）/`framework/src/passes/block_graph_pass/pgo_vf/pgo_vf_api.cpp` | Pass 匹配/同步/插桩/元数据透传、SIMD Tile VF `PGOVFRun` 分发（纯 `io_text`/`struct_type` 归 `MOD-03`） |
| 05 | Codegen | `framework/include/pypto_pro/codegen/cce/code_emitter.h`、`codegen/cce/{cce_codegen,code_emitter}.cpp`、`backend/backend_cce*.cpp`（含 `backend_cce_ops.cpp`、`backend_cce_block_out_ops.cpp`、`backend_cce_local_ops.cpp`）、`codegen/unified/{checker,unified_codegen_cpp,unified_codegen_utils}.cpp` | backend 生成、`struct`/`ssbuf` 降级、`debug_line_info`、`cce::GetOperandAsCode` |
| 06 | 编译 | `runtime/{platform,compile_config,compiler_diagnostics,device_compile}.py`、`runtime/kirin/compile_config.py`、`include/*.h`、`runtime/opc/*` | 编译选项、DSL 行号回映、打包头文件、tiling header、离线产物 |
| 07 | Launch | `runtime/{jit,entry_params,list_tensor,exception_dump,sanitizer_runtime,sanitizer_replay,sanitizer_recovery}.py`、`include/pypto_launch.h`、`python/src/bindings/pypto_pro/runtime.cpp`、`framework/src/interface/pypto_pro/runtime/` | ABI、entry_params、控核、SK、图捕获重放、exception-dump 状态/schema |
| 08 | auto-pipeline | `python/pypto_pro/runtime/pipeline/*` | stage 识别、ctx 生成、跨核 GM、同步图、不兼容校验 |
| 09 | AICPU | `runtime/aicpu_compile.py`、`runtime/opc/aclnn_aicpu_codegen.py`、`runtime/jit.py`（`aicpu_entry`） | `SectionKind.Aicpu`、bare body、launch 连续性/同设备 |
| 10 | SIMT / VF | `language/{_vf_api,_simt_api}.py`、`ir/op/{reg,simt}_ops.py`、`backend_cce_{vf,simt}_ops.cpp`、`include/pypto_distribute_simt*.h` | 函数体接口、SSA 寄存器/标量 ABI、Callee 约束 |
| 11 | 文档与 golden | `docs/{zh,en}/api/pro_api/`、`docs/zh/guide/programming_guide/pro/`、`python/tests/**/*.pypto*` | API 文档、目录索引、golden 更新 |

## 关键事实与判定用法

- **`SectionKind`**（`framework/include/ir/stmt.h`）为 `Vector`/`Cube`/`VF`/`Aicpu`。普通 SIMD 默认自动同步，独立 SIMT 与 AICPU 强制关闭。按 `FunctionType`、`SectionKind`、目标架构与真实指令 pipe 分别核实。
- **特化与运行参数** `tiling_key` 在编译期折叠，`is_valid` 用于启动校验与离线裁剪。Tiling 类实例传运行数据，`tiling_mode` 默认 `local_copy`，也可 `direct_read`。`datatype` 参与类型特化。`sanitizer` 默认关闭，检查与故障回放见 [ORTH-11](orthogonality.md)。
- **`MemorySpace`**（[MemorySpace](../../../../docs/zh/api/pro_api/SIMD-API/basic_data_structures/MemorySpace.md) 共 11 项）：`DDR`（GM）、九种片上空间 `Mat`(L1)/`Left`(L0A)/`Right`(L0B)/`Acc`(L0C)/`Vec`(UB)/`Bias`(BiasTable)/`Scaling`(Fixpipe Buffer, FB)/`ScaleLeft`(L0A_MX)/`ScaleRight`(L0B_MX)、及内核局部 `Local`（不可作硬件 Tile 目标，`PtrType` 空间规则见 `ir-impact.md`）。
- **反射与序列化**：`GetFieldDescriptors` 驱动 `IRNode` 判等/哈希与 binding；`Type` 子类、`Var`/`MemRef` 及 `io_text`（`PR !8163` 移除 `printer.cpp`，收口于 `TextDump`）有手写分支，详见 `ir-impact.md`。
- **阶段 1 判定**：沿 `MOD-01..11` 自下而上（`03`→`04`→`05`→前端/编译/Launch）。判「不涉及」写具体排除机制；如仅前端报错、合法邻居走原 CCE 降级则 MOD-05 可「不涉及」并说明报错前已终止，若需求约定合法调用生成新指令、统一核单入口或特定设备 ABI 则 MOD-05 须标「涉及」并列出比对产物。
