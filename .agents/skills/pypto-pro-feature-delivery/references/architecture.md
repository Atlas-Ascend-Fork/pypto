# Pro 架构与模块地图

严格限定 PyPTO Pro（不含非 Pro Tensor/PIL 路径）。主干七环节：

`1. 对外接口/JIT/AOT(@pl.jit: arch/auto_mutex/name/pipeline/tiling_key/datatype/compile_timeout/sanitizer/mode/max_threads/sk_cap/schedmode → _TileJitKernel；debug_line_info 存 JIT 并在 codegen 传入；[支路: auto-pipeline 解析前 AST 重写]) → 2. AstParser(check_declared_params/types + ir/op/*) → 3. IRBuilder/IR(Op/Attr[含 TypePtr]/StructType/Program::structTypes_/GetFieldDescriptors) → 4. Pro Pass(allocate_mutex_ids → validate_target_ops → PGOVFRun[按需] → insert_sync → sanitizer) → 5. CCE Codegen(Cube/Vector 各自 parse+codegen → _assemble_cv_source；CodeEmitter 输出 // line) → 6. 编译(bisheng kernel.cpp+call_kernel.cpp、compiler_diagnostics 回映 DSL 行号、opc) → 7. Launch(call_kernel、entry_params ABI、控核、SK/图捕获)`

`@pl.jit` 将函数、闭包和装饰器选项保存在 `_TileJitKernel` 实例中。AICore JIT 缓存未命中时，`_compile_variant` 先调用 `_parse_ir`，再将结果交给 `_codegen`。`_parse_ir` 中的 `_prepare_parse_input` 为本次编译创建 `KernelSourceInfo`，保存源码位置与 AST。auto-pipeline 只改写本次的 AST，随后 `_parse_target_programs` 按目标解析。

## 设备交付入口

按调用方要源码还是可加载对象选择 MOD-01/05/06/07：
- **`export_device`**（`python/pypto_pro/interop.py`）：导出 ABI v1 设备源码与传递依赖头（无 Host launcher），仅接未配置普通 SIMD 入口且归一化目标为 `3510`。核对启动特化、sanitizer、SK、tiling、打印依赖（区分传 codegen 的 `debug_line_info` 与触发拒绝的 `needs_print_debug`）、动态 UB 与跨任务同步拒绝路径。`shapes` 精确覆盖全部 Tensor（含固定 shape），核对 ND、秩、固定维与共享符号；按声明序保留按值标量与 Tensor，合并引擎访问方向，内部补动态维；单 Cube/单 Vector/混合的 AIV lanes 为 0/1/2；外部调度方单编单逻辑 block 并负责排空流水与写入可见性。见 [导出约束](../../../../docs/zh/api/pro_api/Utils-API/compilation_and_execution/export_device.md)。
- **`DeviceKernel.build_kernel`**（`runtime/device_compile.py`）：固定具体维度、仅单 Cube 或单 Vector 引擎、ND 按输入后输出排列，生成对象与 JSON；勿将此限制套到源码导出。

## 三条支路与数据语义

- **auto-pipeline（ORTH-03）**：非 IR Pass，解析前由 `jit.py:_prepare_parse_input` 在 `kernel._pipeline is not None` 时调 `runtime/pipeline/`（`_analyzer.py` 提 stage/访存/跨核、`_transformer.py` 生成 `section_cube/vector` 与 ctx 环形缓冲、`_sync_graph.py` 跨核同步；显式拒 SIMT，`PR !7653`）。新增语法/调用/buffer 形式可能能编能跑但流水排错或漏同步，须单独评估。
- **AICPU（ORTH-24）**：须显式 `mode="aicpu_kernel"`（无自动分类），走 `SectionKind.Aicpu`、`runtime/aicpu_compile.py`、`runtime/opc/aclnn_aicpu_codegen.py`、`jit.py:aicpu_entry`；经 `validate_target_ops(Aicpu)`（`CoreMask::All` 放行 `ptr.make_ptr`/`ptr.make_tensor`、`struct.create`/`struct.set` 及源级 `local.alloc`/`ptr.{field,index,load,store,copy}`），生成 `uint32_t` 状态码 bare body（裸 `return`=0，`return <int>` 上报 `KERNEL_STATUS`，支持 `debug_line_info`，`PR !8003`）；**不走 AICore Pass（`auto_mutex`/`sanitizer`/`PGOVFRun`）**；launch 前检查非空 Tensor/Ptr 均在选中流所在 NPU，仅 Tensor 另验连续性（`PR !7741`）。
- **SIMT / SIMD VF（ORTH-13）**：核内函数分两类：① 无装饰器普通 Python 函数解析期**原地内联**（无独立 `ir::Function`、不切域）；② `@pl.vector_function` 生成独立 `ir::Function` 与执行域，分 `mode="simd"`/`"simd_tile"`/`"simt"` 及顶层入口（`SIMD_VF`/`SIMD_TILE_VF`/`SIMT_VF`）与嵌套子函数（`*_CALLEE`）。SIMT `max_threads` 约束：Host 启动 `@pl.jit(mode="simt", max_threads=...)` 与方括号启动 VF `fn[threads](...)` 必填 `max_threads`；直接调用的 SIMT helper（`SIMT_CALLEE`）**必须省略 `max_threads`**。SIMT 仅 Vector target 且限 `arch='3510'`。
- **数据语义**：
  - **Tile（非 SSA 原地写）**：绑定固定片上地址（`TASSIGN`），算子落无返回值 `AssignStmt(targets_={}, value_=Call(...))`，靠 `auto_mutex`/`insert_sync` 保序。
  - **Scalar / SIMD VF（`RegType`）/ SIMT 逐线程标量（SSA）**：赋值生新 `Var`，分支靠 `IfStmt::returnVars_`+`YieldStmt`，循环靠 `IterArgStmt`+`ContinueStmt`/`BreakStmt`（`EmitCarriedAssignments` 用 `__next` 保同时赋值）；SIMD VF 后端自动声明 `RtWrap<T>` 前置为 `dst`。
  - **聚合类型与核心 IR 分层**：DSL 当前支持函数式 `pl.struct("Name", field=val)`（`struct.create`/`struct.set`，字段限标量或 1D 标量数组，`_struct_parser.py:_CPP_KEYWORDS` 拦 C++ 关键字，跨控制流同类型名与字段布局一致）、`pl.struct_array`、1D 标量 `pl.array(size, /, *, dtype=...)`（`array.create`，赋名别名同存储）及 `pl.make_tuple`（`TupleType` + 前端 `TupleTypeRegistry.types_equal()` 查 `debugInfo`）。核心 IR（`PR !8209`/`a63858706`）已落地 `StructType`/`StructField`、`Program::structTypes_`、`TypePtr` 属性及 6 个源级局部存储 op（`local.alloc`、`ptr.{field,index,load,store,copy}`，`framework/src/interface/ir/op/local_ops.cpp`、`python/pypto_pro/ir/op/local_ops.py`），**尚未接入 DSL 与 CCE 降级**（`ptr.make_ptr`/`ptr.make_tensor`/`ptr.addptr` 已有 CCE 降级）。

## 模块 → 源码 → 可改动类型

| MOD | 环节 | 源码入口 | 常见改动 |
|---|---|---|---|
| 01 | 对外接口 & jit/aot | `python/pypto_pro/interop.py`、`runtime/{jit,kernel,shape_policy}.py`、`language/{_api,_vf_api,_simt_api,_system_api,distribute}.py`、`language/typing/*` | 新 `pl.jit` 参数、launch 入口、`@_api_decl`、`pl.struct`、shape policy |
| 02 | AstParser | `language/parser/*`（含 `_struct_parser.py`）、`ir/op/{tile,memory,elementwise,matmul,reduction,vector,local,scalar,atomic,debug,dist,ptr,system}_ops.py` | 新 `@op_impl`/`@op_impl_ast`、参数门、控制流、聚合类型解析 |
| 03 | IRBuilder 与 IR | `ir/{type,builder,op_conversion,_utils,_limits}.py`、`framework/include/ir/`、`framework/src/interface/ir/`（含 `op/local_ops.cpp`、`transforms/io_text_*`、`transforms/struct_type.{h,cpp}`）、`python/src/bindings/ir/ir.cpp` | 新 Op/Attr(`TypePtr`)/Type(`StructType`/`structTypes_`)、`GetFieldDescriptors`、`f_deduce_type`、`type_check_pass.cpp`、`io_text`/`StructDeclarationOrder`、binding/`.pyi` |
| 04 | Pro Pass | `transforms/{auto_mutex_id_manager,validate_target_ops,insert_sync,sanitizer_pass}.cpp`、`transforms/{visitor,mutator,passes,pass_context}.cpp`、`python/src/bindings/ir/pass.cpp`（`PGOVFRun`）/`framework/src/passes/block_graph_pass/pgo_vf/pgo_vf_api.cpp` | Pass 匹配/同步/插桩/元数据透传、SIMD Tile VF `PGOVFRun` 分发（纯 `io_text`/`struct_type` 归 `MOD-03`） |
| 05 | Codegen | `framework/include/pypto_pro/codegen/cce/code_emitter.h`、`codegen/cce/{cce_codegen,code_emitter}.cpp`、`backend/backend_cce*.cpp`（含 `backend_cce_ops.cpp`、`backend_cce_block_out_ops.cpp`） | backend 生成、`struct`/`ssbuf` 降级、`debug_line_info`、`cce::GetOperandAsCode` |
| 06 | 编译 | `runtime/{platform,compile_config,compiler_diagnostics,device_compile}.py`、`include/*.h`、`runtime/opc/*` | 编译选项、DSL 行号回映、打包头文件、tiling header、离线产物 |
| 07 | Launch | `runtime/{jit,entry_params,list_tensor,exception_dump,sanitizer_replay}.py`、`include/pypto_launch.h` | ABI、entry_params、控核、SK、图捕获重放、exception-dump 状态/schema |
| 08 | auto-pipeline | `python/pypto_pro/runtime/pipeline/*` | stage 识别、ctx 生成、同步图、不兼容校验 |
| 09 | AICPU | `runtime/aicpu_compile.py`、`runtime/opc/aclnn_aicpu_codegen.py`、`runtime/jit.py`（`aicpu_entry`） | `SectionKind.Aicpu`、bare body、launch 连续性/同设备 |
| 10 | SIMT / VF | `language/{_vf_api,_simt_api}.py`、`ir/op/{reg,simt}_ops.py`、`backend_cce_{vf,simt}_ops.cpp` | 函数体接口、SSA 寄存器/标量 ABI、Callee 约束 |
| 11 | 文档与 golden | `docs/{zh,en}/api/pro_api/`、`python/tests/**/*.pypto*` | API 文档、目录索引、golden 更新 |

## 关键事实与判定用法

- **`SectionKind`**（`framework/include/ir/stmt.h`）：`Vector`/`Cube`/`VF`/`Aicpu`；普通 kernel 经 `_parse_target_programs` → `_codegen` → `_assemble_cv_source`；`validate_target_ops` 在 codegen 前按 `CoreMask` 拦截错核；`auto_mutex` 普通默认开、SIMT/AICPU 强制关（`allocate_mutex_ids` 在 `kernel.py`，`insert_sync` 在 `jit.py`）。
- **特化/调试/架构**：`tilingkey` 折叠为常量（`is_valid` 用于 launch 拒绝与离线裁剪）；`debug_line_info` JIT 默认开、离线默认关且显式 `True` 报 `NotSupported`（`PR !8003`）；`sanitizer` 默认关、AICPU 不支持、`ConvTile` 跳过未适配 GM/源 move 边界（`PR !8135`）；arch 仅 `3510`/`9201`（`a5` 为 `3510` 弃用别名）。
- **`MemorySpace`**（[MemorySpace](../../../../docs/zh/api/pro_api/SIMD-API/basic_data_structures/MemorySpace.md) 共 11 项）：`DDR`（GM）、九种片上空间 `Mat`(L1)/`Left`(L0A)/`Right`(L0B)/`Acc`(L0C)/`Vec`(UB)/`Bias`(BiasTable)/`Scaling`(Fixpipe Buffer, FB)/`ScaleLeft`(L0A_MX)/`ScaleRight`(L0B_MX)、及内核局部 `Local`（不可作硬件 Tile 目标，`PtrType` 空间规则见 `ir-impact.md`）。
- **反射与序列化**：`GetFieldDescriptors` 驱动 `IRNode` 判等/哈希与 binding；`Type` 子类、`Var`/`MemRef` 及 `io_text`（`PR !8163` 移除 `printer.cpp`，收口于 `TextDump`）有手写分支，详见 `ir-impact.md`。
- **阶段 1 判定**：沿 `MOD-01..11` 自下而上（`03`→`04`→`05`→前端/编译/Launch）。判「不涉及」写具体排除机制；如仅前端报错、合法邻居走原 CCE 降级则 MOD-05 可「不涉及」并说明报错前已终止，若需求约定合法调用生成新指令或特定设备 ABI 则 MOD-05 须标「涉及」并列出比对产物。
