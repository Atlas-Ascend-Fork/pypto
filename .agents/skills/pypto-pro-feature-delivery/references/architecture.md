# Pro 架构与模块地图

判断"这个需求会改到哪"之前，先建立主干、支路、函数机制与 SSA/Tile 语义的心智模型。本文件给出主干七环节、
三条支路、以及每个环节的源码入口与可改动类型（严格限定 PyPTO Pro，不包含非 Pro 的 Tensor/PIL 路径）。

## 主干

```text
                  ┌──────────────────────────────────────────────┐
                  │ 1. 对外接口 & jit / aot                       │
                  │    @pl.jit 参数：arch / auto_mutex / name     │
                  │    pipeline / tiling_key / datatype           │
                  │    compile_timeout / sanitizer / mode         │
                  │    max_threads / sk_cap / schedmode           │
                  │    → KernelDef；debug_line_info 存 JIT 对象   │
                  │    并在 codegen 时传入；launch kernel[...](...)│
                  └───────────────────┬──────────────────────────┘
                                      │  (AUTO-PIPELINE 支路在此插入：AST 重写)
                                      ▼
                  ┌──────────────────────────────────────────────┐
                  │ 2. AstParser                                  │
                  │    language/parser/*：AST → IR 调用与语句     │
                  │    两道参数门：check_declared_params /        │
                  │                check_declared_types           │
                  │    ir/op/*：@op_impl / local_ops builder      │
                  └───────────────────┬──────────────────────────┘
                                      ▼
                  ┌──────────────────────────────────────────────┐
                  │ 3. IRBuilder 与 IR                            │
                  │    Python: pypto_pro/ir（type / builder）     │
                  │    C++: framework/include/ir + src/interface/ir│
                  │    Op / Attr(含 TypePtr) / StructType /       │
                  │    Program::structTypes_ / GetFieldDescriptors│
                  └───────────────────┬──────────────────────────┘
                                      ▼
                  ┌──────────────────────────────────────────────┐
                  │ 4. Pro Pass（主干：interface/ir/transforms）  │
                  │    allocate_mutex_ids（runtime/kernel.py）    │
                  │    → validate_target_ops（Cube/Vector/Aicpu） │
                  │    → PGOVFRun（含 SIMD Tile VF 时按需插件）   │
                  │    → insert_sync（auto_mutex=True）           │
                  │    → sanitizer（开启时）                      │
                  └───────────────────┬──────────────────────────┘
                                      ▼
                  ┌──────────────────────────────────────────────┐
                  │ 5. Codegen（CCE）                             │
                  │    Cube 与 Vector 各自 parse + codegen        │
                  │    → _assemble_cv_source 合并；CodeEmitter    │
                  │    输出 // line 源码注；backend_cce*.cpp      │
                  └───────────────────┬──────────────────────────┘
                                      ▼
                  ┌──────────────────────────────────────────────┐
                  │ 6. 编译                                       │
                  │    bisheng 编译 kernel.cpp + call_kernel.cpp  │
                  │    compiler_diagnostics 回映 DSL 行号；opc    │
                  └───────────────────┬──────────────────────────┘
                                      ▼
                  ┌──────────────────────────────────────────────┐
                  │ 7. Launch                                     │
                  │    call_kernel(block_dim, stream, *args)      │
                  │    entry_params 决定 ABI；控核；SK / 图捕获   │
                  └──────────────────────────────────────────────┘
```

## 三条支路

**auto-pipeline（ORTH-03，最容易误判）**

不是 IR Pass。它在解析**之前**重写 kernel 函数的 AST：

- 入口：`python/pypto_pro/runtime/jit.py` 的 `_prepare_parse_input`，当
  `kernel_def._pipeline is not None` 时调用 `transform_pipeline`。
- 实现：`python/pypto_pro/runtime/pipeline/`，`_analyzer.py` 从 AST 提取 stage、
  访存表与跨核信息，`_transformer.py` 生成带 `pl.section_cube/vector` 与 ctx 环形缓冲的
  新函数体，`_sync_graph.py` 决定跨核同步；当前显式拒绝 SIMT 调用（`PR !7653`）。
- 含义：新增语法结构、新调用形式、新的 buffer 使用方式，pipeline 的分析器可能识别不了。
  典型表现是**能编译能跑，但流水排错或同步缺失**，不是编译报错。因此涉及
  kernel 函数体形状变化时必须单独评估。

**AICPU 独立流程（ORTH-24）**

`mode="aicpu_kernel"` 走独立目标 `ir.SectionKind.Aicpu` 与编译/快速启动路径（`runtime/aicpu_compile.py`、`runtime/opc/aclnn_aicpu_codegen.py`、`runtime/jit.py` 的 `aicpu_entry`）：经过 `validate_target_ops(SectionKind.Aicpu)`（放行 `CoreMask::All`，含 `ptr.make_ptr`/`ptr.make_tensor`、`struct.create`/`struct.set` 以及 6 个源级局部存储 op `local.alloc`/`ptr.{field,index,load,store,copy}`），生成 `uint32_t` 状态码返回 ABI 的 bare body（裸 `return` 表示 `KERNEL_STATUS_OK (0)`，`return <int>` 如 `return 1` 表示 `KERNEL_STATUS_PARAM_INVALID`，支持 `debug_line_info`，`PR !8003`），**不经过 AICore 专属 Pass（`auto_mutex` / `sanitizer` / `PGOVFRun`）**，且 launch 前独立校验 Tensor 连续性与同设备（`PR !7741`）。AICPU kernel 必须显式声明 mode，无 body 自动分类。

**SIMT / SIMD VF（ORTH-13）**

在 kernel 内调用辅助/子函数时，Pro 有**两类函数机制**（顶层入口仍为 `@pl.jit`）：

1. **普通 Python 函数（无装饰器）**：解析期**原地内联展开**到调用点，不生成独立 `ir::Function` 与设备调用 ABI，也不切换执行域。
2. **`@pl.vector_function(...)` 设备函数**：生成独立 `ir::Function` 与独立执行域，分为 **SIMD Reg VF（`mode="simd"`）**、**SIMD Tile VF（`mode="simd_tile"`）**、**SIMT VF（`mode="simt"`）**三种，并区分顶层入口（`SIMD_VF` / `SIMD_TILE_VF` / `SIMT_VF`）与内部嵌套被调子函数（`SIMD_CALLEE` / `SIMD_TILE_CALLEE` / `SIMT_CALLEE`）。SIMT 三类角色对 `max_threads` 约束不同：**Host 启动的 SIMT kernel**（`@pl.jit(mode="simt", max_threads=...)`）与**方括号启动的 SIMT VF**（`@pl.vector_function(mode="simt", max_threads=...)`，`fn[threads](...)`）须声明 `max_threads`；**直接调用的 SIMT helper**（`@pl.vector_function(mode="simt")` → `SIMT_CALLEE`）**必须省略 `max_threads`**（否则解析器报 `must omit max_threads`）。SIMT 只对 Vector target 生成且当前仅支持 `arch='3510'`。

## 两种前端数据语义与核心 IR 演进（SSA / Tile 原地写 / 聚合类型）

- **Tile 接口（非 SSA、固定片上地址原地写）**：`Tile` 绑定物理片上地址（`TASSIGN(tile, addr)`），算子调用（如 `pl.add(dst, src0, src1)`）落成无返回值的 `AssignStmt { targets_ = {}, value_ = Call(...) }`，原地改写缓冲，读写顺序与别名安全依靠 `auto_mutex` / `insert_sync` 保护。
- **普通 Scalar / SIMD VF（`RegType`） / SIMT VF（逐线程标量）（全为 SSA 值表达）**：每次赋值生成新 SSA `Var`（`x_0 -> x_1`），分支合流经 `IfStmt::returnVars_` + `YieldStmt`，循环携带经 `IterArgStmt` + `ContinueStmt`/`BreakStmt`（`CCECodegen::EmitCarriedAssignments` 借助 `__next` 保证同时赋值）；SIMD VF 后端自动声明 `RtWrap<T>` 并前置为指令 `dst`。
- **DSL 聚合类型与核心 IR `StructType` 分层现状**：
  - **当前 DSL 前端与后端**：支持函数式 `pl.struct("Name", field=val)`（落 `struct.create` / `struct.set`，字段限标量或 1D 标量数组，名称与字段名由 `_struct_parser.py:_CPP_KEYWORDS` 拦 C++ 关键字，跨控制流同类型名与字段布局须完全一致）、`pl.struct_array`、1D 标量数组 `pl.array(size: int, /, *, dtype: DType)`（落 `array.create`，赋给其他变量别名同一存储）以及值元组 `pl.make_tuple`（`TupleType` + 前端 `TupleTypeRegistry.types_equal()` 叠加 `debugInfo` 类别检查）。
  - **核心 IR 基础层（`PR !8209` / `a63858706`）**：已落地 `StructType`/`StructField`、`Program::structTypes_`、`TypePtr` 属性及 6 个源级局部存储 op：`local.alloc`、`ptr.field`、`ptr.index`、`ptr.load`、`ptr.store`、`ptr.copy`（`framework/src/interface/ir/op/local_ops.cpp`、`python/pypto_pro/ir/op/local_ops.py`）；这 6 个 op **当前仅源级 IR 可构造，尚未接入 DSL 语法与 CCE 后端降级**（注意 `ptr.make_ptr` / `ptr.make_tensor` / `ptr.addptr` 属于已有 CCE 后端降级的通用指针 op）。

## 模块 → 源码 → 可改动类型

| MOD | 环节 | 源码入口 | 常见改动类型 |
|---|---|---|---|
| 01 | 对外接口 & jit/aot | `python/pypto_pro/runtime/{jit,kernel,shape_policy}.py`、`language/{_api,_vf_api,_simt_api,_system_api,distribute}.py`、`language/typing/*` | 新 `pl.jit` 参数（如 `debug_line_info`）、launch 入口、`@_api_decl`、`pl.struct`、shape policy |
| 02 | AstParser | `python/pypto_pro/language/parser/*`（含 `_struct_parser.py` 及其 `_CPP_KEYWORDS`）、`python/pypto_pro/ir/op/{tile,memory,elementwise,matmul,reduction,vector,local,scalar,atomic,debug,dist,ptr,system}_ops.py` | 新 `@op_impl`/`@op_impl_ast`、参数门规则、控制流、`pl.struct`/`pl.array`/`pl.make_tuple` 解析 |
| 03 | IRBuilder 与 IR | `python/pypto_pro/ir/{type,builder,op_conversion,_utils,_limits}.py`、`framework/include/ir/`、`framework/src/interface/ir/`（含 `op/local_ops.cpp`、`transforms/io_text_*`、`transforms/struct_type.{h,cpp}`）、`python/src/bindings/ir/ir.cpp` | 新 Op / Attr（含 `TypePtr`） / Type（含 `StructType`、`Program::structTypes_`）、`GetFieldDescriptors`、`f_deduce_type`、`type_check_pass.cpp`、文本序列化 `io_text` / `StructDeclarationOrder`、binding 与 `.pyi` |
| 04 | Pro Pass | `framework/src/interface/ir/transforms/{auto_mutex_id_manager,validate_target_ops,insert_sync,sanitizer_pass}.cpp`、`transforms/{visitor,mutator,passes,pass_context}.cpp`，及 SIMD Tile VF 按需插件入口 `python/src/bindings/ir/pass.cpp`（`PGOVFRun`）/`framework/src/passes/block_graph_pass/pgo_vf/pgo_vf_api.cpp` | 修改或扩展 Pro 内置 Pass 的匹配、同步、插桩或元数据透传，或涉及 SIMD Tile VF 的 `PGOVFRun` 插件分发与可用性检查（纯 `io_text`/`struct_type` 序列化调整归 `MOD-03`） |
| 05 | Codegen | `framework/include/pypto_pro/codegen/cce/code_emitter.h`、`framework/src/interface/pypto_pro/codegen/cce/{cce_codegen,code_emitter}.cpp`、`framework/src/interface/pypto_pro/backend/backend_cce*.cpp`（含 `backend_cce_ops.cpp`、`backend_cce_block_out_ops.cpp`） | 新 backend 生成、`struct.create`/`struct.set` 与 `ssbuf` 降级、`debug_line_info` 源码注、`cce::GetOperandAsCode` |
| 06 | 编译 | `python/pypto_pro/runtime/{platform,compile_config,compiler_diagnostics}.py`、`include/*.h`、`runtime/opc/*` | 编译选项、报错 DSL 行号回映射、打包头文件、tiling header、离线二进制产物布局 |
| 07 | Launch | `python/pypto_pro/runtime/{jit,entry_params,list_tensor,exception_dump,sanitizer_replay}.py`、`include/pypto_launch.h` | ABI、entry_params、控核、SK、图捕获重放、per-launch dump 状态与 schema |
| 08 | auto-pipeline | `python/pypto_pro/runtime/pipeline/*` | stage 识别、ctx 生成、同步图、不兼容模式校验 |
| 09 | AICPU | `runtime/aicpu_compile.py`、`runtime/opc/aclnn_aicpu_codegen.py`、`runtime/jit.py`（`aicpu_entry`） | `SectionKind.Aicpu` 校验、bare body 约束、launch 连续性/同设备校验 |
| 10 | SIMT / VF | `language/{_vf_api,_simt_api}.py`、`ir/op/{reg,simt}_ops.py`、`backend_cce_{vf,simt}_ops.cpp` | 函数体接口、SSA 寄存器/标量 ABI、Callee 约束 |
| 11 | 文档与 golden | `docs/{zh,en}/api/pro_api/`、`python/tests/**/*.pypto*` | API 文档、目录索引、golden 更新 |

## 关键事实（判定时直接用）

- **四类 `SectionKind` 与目标生成**：`SectionKind` 包含 `Vector`、`Cube`、`VF`、`Aicpu`（`framework/include/ir/stmt.h`）。普通 kernel 经 `_parse_target_programs` 对 Cube/Vector 分别解析，再由 `_codegen` → `_assemble_cv_source` 生成并合并；SIMT 仅 Vector；AICPU 仅 `SectionKind.Aicpu`。
- **作用域在 codegen 前校验**：`validate_target_ops(target)` 在 codegen 之前按 `CoreMask` 交集判定（覆盖 Cube/Vector/Aicpu），非法放置必须在此报错。
- **auto_mutex 按配置和模式生效**：普通 kernel 默认 `auto_mutex=True`；SIMT kernel / AICPU 强制关闭。`allocate_mutex_ids` 在 `kernel.py`（`parse_target_program`）分配 ID，`insert_sync` 在 `jit.py` 按 target 插入同步。
- **tilingkey 折叠为常量**：纯编译期特化；`is_valid` 同时用于 launch 期拒绝与离线交付变体裁剪。
- **debug_line_info**：`@pl.jit(debug_line_info=None)` 在 JIT 默认开启（AICore/AICPU 均在生成代码插入 `// line` 注释，编译失败由 `compiler_diagnostics.py` 附 DSL 源码行），离线二进制交付默认关闭且显式 `True` 报 `NotSupported`（`PR !8003`）。
- **sanitizer 是可选运行期调试检测**：默认关闭，只覆盖已实现检测类型，AICPU 不支持，`ConvTile` 暂跳过未适配的 GM/源 move 边界检查（`PR !8135`）。
- **arch 只有 3510 / 9201**（`a5` 是 3510 弃用别名）；`MemorySpace` 含 10 种（`DDR`/`Vec`/`Mat`/`Left`/`Right`/`Scaling`/`Acc`/`Bias`/`ScaleLeft`/`ScaleRight`）。
- **文本序列化与反射**：`GetFieldDescriptors` 驱动 `IRNode` 的 `structural_equal`/`hash` 与 Python binding；`Type` 子类（含 `StructType`）在 `EqualType`/`HashType` 为手写分支，`io_text` dump·load（原 `printer.cpp` 已于 `PR !8163` 移除，文本输出统一收口于 `TextDump`）亦显式遍历声明字段，新增字段须按消费者逐类同步；`Program::structTypes_` 构造时收集、导出时按 `StructDeclarationOrder` 拓扑序写出。

## 使用方式

阶段 1 按 `MOD-01..MOD-11` 自下而上判定：先看是否落 IR（`03`）、是否进入 Pro Pass（`04`）、是否需改 Codegen（`05`），再向前端、编译与 Launch 传导。判「不涉及」时写具体排除机制，不能写「无」。

例如，需求只要求对一种不支持的调用在前端报错时，把诊断位置和合法邻居写在前端验收项。合法邻居继续走原有 CCE 降级，MOD-05 可填「不涉及」，并说明非法调用在生成代码前已终止。若需求还约定合法调用须生成特定的新指令或保持指定的设备代码 ABI，则 MOD-05 有独立验收责任，即使预计可复用现有实现，也应写「涉及」并列出要比对的产物。
