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
                  │    → KernelDef；launch 语法 kernel[...](...)  │
                  └───────────────────┬──────────────────────────┘
                                      │  (AUTO-PIPELINE 支路在此插入：AST 重写)
                                      ▼
                  ┌──────────────────────────────────────────────┐
                  │ 2. AstParser                                  │
                  │    language/parser/*：AST → IR 调用与语句     │
                  │    两道参数门：check_declared_params /        │
                  │                check_declared_types           │
                  │    ir/op/*：@op_impl 注册的 builder           │
                  └───────────────────┬──────────────────────────┘
                                      ▼
                  ┌──────────────────────────────────────────────┐
                  │ 3. IRBuilder 与 IR                            │
                  │    Python: pypto_pro/ir（type / builder）     │
                  │    C++: framework/include/ir + src/interface/ir│
                  │    Op / Attr / Type / GetFieldDescriptors     │
                  └───────────────────┬──────────────────────────┘
                                      ▼
                  ┌──────────────────────────────────────────────┐
                  │ 4. Pro Pass（主干：interface/ir/transforms）  │
                  │    allocate_mutex_ids（runtime/kernel.py）    │
                  │    → validate_target_ops（runtime/jit.py）    │
                  │    → PGOVFRun（含 SIMD Tile VF 时按需插件）   │
                  │    → insert_sync（auto_mutex=True）           │
                  │    → sanitizer（开启时）                      │
                  └───────────────────┬──────────────────────────┘
                                      ▼
                  ┌──────────────────────────────────────────────┐
                  │ 5. Codegen（CCE）                             │
                  │    Cube 与 Vector 各自 parse + codegen        │
                  │    → _assemble_cv_source 合并                 │
                  │    backend_cce*.cpp 按 op 提供生成实现        │
                  └───────────────────┬──────────────────────────┘
                                      ▼
                  ┌──────────────────────────────────────────────┐
                  │ 6. 编译                                       │
                  │    bisheng 编译 kernel.cpp + call_kernel.cpp  │
                  │    opc / aclnn 离线二进制路径                 │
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

- 入口：`python/pypto_pro/runtime/jit.py` 的 `_prepare_codegen_inputs`，当
  `kernel_def._pipeline is not None` 时调用 `transform_pipeline`。
- 实现：`python/pypto_pro/runtime/pipeline/`，`_analyzer.py` 从 AST 提取 stage、
  访存表与跨核信息，`_transformer.py` 生成带 `pl.section_cube/vector` 与 ctx 环形缓冲的
  新函数体，`_sync_graph.py` 决定跨核同步；当前显式拒绝 SIMT 调用（`PR !7653`）。
- 含义：新增语法结构、新调用形式、新的 buffer 使用方式，pipeline 的分析器可能识别不了。
  典型表现是**能编译能跑，但流水排错或同步缺失**，不是编译报错。因此涉及
  kernel 函数体形状变化时必须单独评估。

**AICPU 独立流程（ORTH-24）**

`mode="aicpu_kernel"` 走独立编译与快速启动路径（`runtime/aicpu_compile.py`、
`runtime/opc/aclnn_aicpu_codegen.py`、`runtime/jit.py` 的 `aicpu_entry`），生成 bare body，
**不经过 AICore Pass（不含 `auto_mutex` / `sanitizer`）**，且 launch 前独立校验 Tensor 连续性与同设备
（`PR !7741`）。AICPU kernel 没有 body 自动分类，必须显式声明 mode。

**SIMT / SIMD VF（ORTH-13）**

Pro 中只有**两类函数机制**：

1. **普通 Python 函数（无装饰器）**：解析期**原地内联展开**到调用点，不生成独立 `ir::Function` 与设备调用 ABI，也不切换执行域。
2. **`@pl.vector_function(...)` 设备函数**：生成独立 `ir::Function` 与独立执行域，分为 **SIMD Reg VF（`mode="simd"`）**、**SIMD Tile VF（`mode="simd_tile"`）**、**SIMT VF（`mode="simt"`）**三种，并区分顶层入口（`SIMD_VF` / `SIMD_TILE_VF` / `SIMT_VF`）与内部嵌套被调子函数（`SIMD_CALLEE` / `SIMD_TILE_CALLEE` / `SIMT_CALLEE`）。SIMT 三类角色对 `max_threads` 约束不同：**Host 启动的 SIMT kernel**（`@pl.jit(mode="simt", max_threads=...)`）与**方括号启动的 SIMT VF**（`@pl.vector_function(mode="simt", max_threads=...)`，`fn[threads](...)`）须声明 `max_threads`；**直接调用的 SIMT helper**（`@pl.vector_function(mode="simt")` → `SIMT_CALLEE`）**必须省略 `max_threads`**（否则解析器报 `must omit max_threads`）。SIMT 只对 Vector target 生成且当前仅支持 `arch='3510'`。

## SSA 与 Tile 原地写语义分界

在 PyPTO Pro 的 IR 与代码生成体系中：

- **Tile 接口（非 SSA、固定片上地址原地写）**：`Tile` 绑定物理片上地址（`TASSIGN(tile, addr)`），算子调用（如 `pl.add(dst, src0, src1)`）落成无返回值的 `AssignStmt { targets_ = {}, value_ = Call(...) }`，不产生新 Tile 变量，直接原地改写缓冲，读写顺序与别名安全依靠 `auto_mutex` / `insert_sync` 保护。
- **普通 Scalar / SIMD VF（`RegType`） / SIMT VF（逐线程标量）（全为 SSA 表达）**：每次赋值或计算生成新 SSA `Var`（`x_0 -> x_1`、`r_0 -> r_1`），分支合流经 `IfStmt::returnVars_` + `YieldStmt`，循环携带经 `IterArgStmt` + `ContinueStmt`/`BreakStmt`（由 `CCECodegen::EmitCarriedAssignments` 借助 `__next` 临时量保证同时赋值语义）；SIMD VF 后端（`backend_cce_vf_ops.cpp`）自动为每个 SSA 寄存器结果声明 `RtWrap<T>` 并前置为指令 `dst`。

## 模块 → 源码 → 可改动类型

| MOD | 环节 | 源码入口 | 常见改动类型 |
|---|---|---|---|
| 01 | 对外接口 & jit/aot | `python/pypto_pro/runtime/jit.py`、`runtime/kernel.py`、`runtime/shape_policy.py`、`language/_api.py`、`language/_vf_api.py`、`language/_simt_api.py`、`language/_system_api.py`、`language/distribute.py` | 新 `pl.jit` 参数、新 launch 入口、新 `@_api_decl` 声明、shape policy |
| 02 | AstParser | `python/pypto_pro/language/parser/*`、`python/pypto_pro/ir/op/{block,scalar,atomic,debug,dist,ptr,system}_ops.py` | 新 `@op_impl`、新 `@op_impl_ast`、参数门规则、控制流/聚合类型解析 |
| 03 | IRBuilder 与 IR | `python/pypto_pro/ir/{type,builder,op_conversion,_utils,_limits}.py`、`framework/include/ir/`、`framework/src/interface/ir/`、`python/src/bindings/ir/ir.cpp` | 新 Op / Attr / Type、`GetFieldDescriptors`、`f_deduce_type`、`verifier/type_check_pass.cpp`、binding 与 `.pyi` |
| 04 | Pro Pass | `framework/src/interface/ir/transforms/{auto_mutex_id_manager,validate_target_ops,insert_sync,sanitizer_pass}.cpp`、`visitor`/`mutator`/`printer`/`io_text_*`，及 SIMD Tile VF 按需插件入口 `python/src/bindings/ir/pass.cpp`（`PGOVFRun`）/`framework/src/passes/block_graph_pass/pgo_vf/pgo_vf_api.cpp` | 修改或扩展 Pro 内置 Pass 的匹配、同步、插桩或元数据透传，或涉及 SIMD Tile VF 的 `PGOVFRun` 插件分发与可用性检查 |
| 05 | Codegen | `framework/src/interface/pypto_pro/codegen/cce/*`、`framework/src/interface/pypto_pro/backend/backend_cce*.cpp` | 新 backend 生成、type_converter、scalar_lowering、`cce::GetOperandAsCode` |
| 06 | 编译 | `python/pypto_pro/runtime/platform.py`、`compile_config.py`、`include/*.h`、`runtime/opc/*` | 编译选项、打包头文件、tiling header、离线二进制产物布局 |
| 07 | Launch | `python/pypto_pro/runtime/jit.py`、`entry_params.py`、`list_tensor.py`、`exception_dump.py`、`sanitizer_replay.py`、`include/pypto_launch.h` | ABI、entry_params、控核、SK、图捕获重放、dump schema |
| 08 | auto-pipeline | `python/pypto_pro/runtime/pipeline/*` | stage 识别、ctx 生成、同步图、不兼容模式校验 |
| 09 | AICPU | `runtime/aicpu_compile.py`、`runtime/opc/aclnn_aicpu_codegen.py`、`runtime/jit.py`（`aicpu_entry`） | bare body 约束、launch 连续性/同设备校验 |
| 10 | SIMT / VF | `language/_vf_api.py`、`language/_simt_api.py`、`ir/op/{vf,simt}_ops.py`、`backend_cce_{vf,simt}_ops.cpp` | 函数体接口、SSA 寄存器/标量 ABI、Callee 约束 |
| 11 | 文档与 golden | `docs/zh/api/pro_api/`、`docs/en/api/pro_api/`、`python/tests/**/*.pypto*` | API 文档、目录索引、golden 更新 |

## 关键事实（判定时直接用）

- **Cube / Vector 双 target 生成**：`_parse_and_codegen_targets` 对 Cube 与 Vector 分别
  parse（SIMT kernel 只对 Vector），各产出一份独立 `ir::Program`，再 `_assemble_cv_source` 合并。
- **作用域在 codegen 前校验**：`validate_target_ops(target)` 在 codegen 之前跑，
  按 `CoreMask` 交集判定，非法放置必须在此报错。
- **auto_mutex 按配置和模式生效**：普通 kernel 默认 `auto_mutex=True`，可显式关闭；
  SIMT kernel / AICPU 强制关闭。`auto_mutex_id_manager` 在 `kernel.py` 分配 ID，`insert_sync` 在 `jit.py` 按 target 插入同步。
- **tilingkey 折叠为常量**：纯编译期特化；`is_valid` 同时用于 launch 期拒绝与离线交付变体裁剪。
- **sanitizer 是可选的运行期调试检测**：默认关闭，只覆盖已实现的检测类型，AICPU 不支持。
  动态约束须核对 Host launch、设备检查或 sanitizer 实际实现后才能声明已覆盖。
- **arch 只有 3510 / 9201**（`a5` 是 3510 的弃用别名，见 `runtime/platform.py`）；`IsRegisterBasedArch()` 不成立时 codegen 直接报 `NotImplemented`。
- **文本序列化与反射**：`GetFieldDescriptors` 驱动 printer / `io_text` dump·load / `structural_equal`·`hash` / Python binding，新增字段漏登记会被四套设施静默跳过。

## 使用方式

阶段 1 按 `MOD-01..MOD-11` 自下而上判定：先看是否落 IR（`03`）、是否进入 Pro Pass（`04`）、是否需改 Codegen（`05`），再向前端、编译与 Launch 传导。判「不涉及」时写具体排除机制，不能写「无」。
