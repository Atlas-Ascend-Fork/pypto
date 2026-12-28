# IR 影响五段式排查（PyPTO Pro）

IR 缺陷共性是**「写侧改了，读侧没跟上」**。按数据流五段核查（严格对应 PyPTO Pro 的 IR 与 `framework/src/interface/ir/transforms/`，不含非 Pro Tensor/PIL Pass）：

`声明 ──▶ 生产 ──▶ 变换（Pro Pass / PGOVFRun） ──▶ 消费（Codegen/同步/Dump） ──▶ 序列化与比较`

核心结构事实（`framework/include/ir/{program,function,stmt,type}.h`）：
- `ir::Function` 入参/返回字段为 `params_`/`returnTypes_`（`incast`/`outcast` 仅为 `io_text_dumper.cpp` 关键字）；`ir::Program::structTypes_` 构造时收集、导出按 `StructDeclarationOrder` 拓扑序写出。
- `stmt.h` 无 `ExprStmt`：Tile 原地算子为 `AssignStmt(targets_={}, value_=Call(...))`；Scalar/SIMD VF(`RegType`)/SIMT VF 为 SSA `Var`。
- `StructType`、`ArrayType`、`TypePtr` 属性和局部引用已贯通 DSL、IR、CCE。`local.alloc`、`ptr.{field,index,load,store,copy}` 见 `ir/op/local_ops.cpp` 与 `backend_cce_local_ops.cpp`。普通值元组和内部仍使用 `struct.create` 的调用点要分别核查。
- `InvalidExpr` 有独立节点、builder、访问器与文本关键字 `invalid`。区分无效表达式、`NoneType` 和空指针，查 `expr.h`、`builder.cpp`、`io_text_loader_sema_checker.cpp` 及实际消费者。

## 一、声明与生产

| 环节 | 位置 | 必查不变量与后果 |
|---|---|---|
| 节点与 `ObjectKind`/`kind_traits` | `framework/include/ir/{expr,stmt,type,program,core,kind_traits}.h`、`transforms/base/{functor,visitor}.h`、`transforms/struct_type.{h,cpp}` | 访问器、分发、拓扑序与类型检查需识别新节点 |
| **`GetFieldDescriptors` 与手写分支** | `reflection/field_traits.h`、`structural_{equal,hash}.cpp`、`io_text_{dumper,loader}.cpp` | 描述符驱动常规 `IRNode` 判等/哈希与 `ir.cpp:BindFields`，漏登即静默跳过；**三类手写分支须同步核对**：① `Type` 子类（`EqualType`/`HashType`：`StructType` 比 `name_`、`is_external_` 与有序 `fields_` 略 `span_`，`TupleType` 仅比有序元素类型、类别检查在前端 `TupleTypeRegistry.types_equal()`）；② `Var`（`EqualVar`）与 `MemRef`（`EqualMemRef`/`SameAllocation`，哈希叠加 `hashVarIdentity`）；③ `io_text` 显式遍历 |
| 跨 `.so` ABI / 枚举 / 桩 | `type.h`、`op_attr_types.h`、`python/src/bindings/ir/ir.cpp`、`python/pypto/pypto_impl/ir.pyi`、`python/pypto_pro/ir/type.py` | 跨 `.so` 放 `std::optional<T>` 的值结构体（如 `HardwareInfo`）须非平凡析构防 ABI 错位（`PR !7521`）；枚举用 `PYPTO_DECLARE_ENUM`/`EnumToString` 单一定义；同步 binding 与 `.pyi` |
| Python builder / 常量折叠 | `ir/op/*.py`、`_expr_evaluator.py`、`ir/_operators.py` | `_get_span_or_capture`、`create_op_call`；折叠与运行期精度/溢出/负数整除一致 |
| 属性规范化与 `OpRegistry` | `ir.cpp`（`ConvertKwargsDict`）、`expr.h`（`AnyCastFromIR<T>`）、`op_registry.{h,cpp}`（`SetAttrType`/`ValidateKwargs`）、`ir/op/`（含 `local_ops.cpp`）、`verifier/type_check_pass.cpp` | 整型属性统一 canonical `int64_t`/`vector<int64_t>` 经 `AnyCastFromIR<T>` 窄化，禁裸 `std::any_cast<int>`（`PR !7673`）；`TypePtr` 属性同步 `io_text_{dumper,loader}_attr.cpp`；**`REGISTER_OP` 必显式 `.set_attr<T>(name)`**（空名单不检未知 kwarg），测正/拼错/错类型；无返回值推 `NoneType`；Pass/backend 一律经 `OpRegistry::GetInstance().Create(...)`，禁 `std::make_shared<Call>`；同步 `type_check_pass.cpp` |

## 二、变换（Pro Pass 与 `PGOVFRun`）

**调度顺序** 见 `runtime/kernel.py` 和 `runtime/jit.py:_parse_target_programs`。按开关 `allocate_mutex_ids` 后，`reject_unsupported_types(programs, arch)` 检查 HF4 类声明。无匹配 section 时视为共享目标，按目标计算动态 UB。未合并的匹配目标先全部经过 `validate_target_ops`。`5101` 普通双目标使用 `include_all_sections=True` 合并后跳过此步。按 `has_tile_function` 调 `ir.PGOVFRun(program, None)`，将返回的 Program 交给可选 `insert_sync(int(arch))` 和 `sanitizer`。关闭自动同步仍可触发插件。用 `python/tests/ut/pypto_pro/test_tile_function.py` 验目标重入、只声明未调用、插件加载失败、`PGO_VF_SKIP` 与校验失败的顺序。

| Pass / 设施 | 位置 | 必查不变量 |
|---|---|---|
| `allocate_mutex_ids` | `transforms/auto_mutex_id_manager.cpp` | Tile 访存/别名/地址包含/`TileGroup` 占位重写与多列 mutex 计数 |
| `validate_target_ops` | `transforms/validate_target_ops.cpp` | 新增 op 落核 `CoreMask`（Cube/Vector/Aicpu；6 个局部存储 op 为 `CoreMask::All`），codegen 前精准拒错核 |
| `PGOVFRun` | `runtime/jit.py`、`python/src/bindings/ir/pass.cpp`（`GetPGOVFPlugin`）、`framework/src/passes/block_graph_pass/pgo_vf/pgo_vf_api.cpp` | 按 `has_tile_function` 分发、插件版本与 `PGO_VF_SKIP` 回退 |
| `insert_sync` | `transforms/insert_sync.cpp` | `auto_mutex=True` 时新访存读写集、批量搬运、VF section 与目标相关 pipe。对比 `5101` 的 Mat→Vec FIX 和其他目标的 V |
| `sanitizer` | `transforms/sanitizer_pass.cpp`、`sanitizer_layout.h` | `ConvTile` 跳过未适配 GM/源 move 边界（`PR !8135`）；`framework/src/interface/pypto_pro/sanitizer/` 下核 `collectors.cpp`、`checks/`、`replay.cpp`、`record_upgrade.h`。对齐 C++ 记录布局、binding、Python 回放与离线报告（`ORTH-11`） |
| `IRVisitor`/`IRMutator`/`PassPipeline` | `transforms/{visitor,mutator,passes,pass_context}.cpp` | **重建 `Function` 须完整透传 `span_`、`funcType_`、`entry_`、`attrs_`** |

排查法：在 `framework/src/interface/` 与 `python/pypto_pro/` 搜新节点/字段名，按写/读分组逐一核对读侧。

## 三、消费

| 消费者 | 位置 | 确认点 |
|---|---|---|
| CCE codegen | `codegen/cce/{cce_codegen,code_emitter}.cpp` | 分离核、统一核与 Aicpu 按支持范围实现或显式拒绝；`EmitCarriedAssignments` 同时赋值；`debugLineInfo_` 经 `CodeEmitter::EmitLine` 写 `// line` |
| UCG-C++ | `codegen/unified/{checker,unified_codegen_cpp,unified_codegen_utils}.cpp` | 查 `UnifiedCodeGenChecker` 与 `UnifiedCodeGenCpp` 的 Program、Function、Stmt 各入口，验证受支持子集与拒绝分支，见 `framework/tests/ut/interface/src/pypto_pro/codegen/unified/` |
| Backend op | `backend/backend_cce*.cpp`（含 `backend_cce_ops.cpp`、`backend_cce_block_out_ops.cpp`） | `REGISTER_BACKEND_OP` 完整；原生 Tile 经 `cce::GetOperandAsCode` 解包（禁手拼 `.data()`/`.tile`）；pipe 按真实指令标 |
| 类型/标量降级 | `codegen/cce/{scalar_lowering,type_converter}.cpp` | 新 dtype/结构体/标量正确降级到目标 arch C++ 类型 |
| `auto-pipeline` | `runtime/pipeline/{_analyzer,_cross_core_scanner,_sync_graph}.py` | 解析前 AST 重写能否识别新访存与 buffer |
| `exception_dump` | `runtime/exception_dump.py`（仅生成调试编译命令）、`framework/include/pypto_pro/runtime/exception_dump.h`、`runtime/{kernel_launch,exception_dump_callback}.cpp` | dump schema 由原生 `KernelSignature` 在绑定 kernel 时构建（`KernelDumpConfig`），dtype 到 dump 编码的映射见 `GetDumpTypeCode`、`(kernel, device, stream)` 状态隔离、真实 `block_dim`；`AdxTensorInfo.format = ADX_FORMAT_ND` 写 ADX 数据头，`_launch_args.json` 记 `direction`/`dynamic_slots`（`PR !8098`） |

## 四、序列化、结构身份与局部指针

- **结构身份验证契约**：分析单写清比较的**对象、唯一变化字段与预期**。构造两个独立同语义对象验 `structural_equal` 成立且同哈希；仅改目标字段验不等，并选有区分力样本（对 Call 属性比较 Call 本身；例 `python/tests/ut/pypto_pro/ir/test_storage_ops.py::test_local_alloc_equality_uses_type_attr` 用长度 4/4/5 验证；异值哈希断言限回归样本，一般哈希允许碰撞）；另验文本往返。
- **局部指针**：`type.h` 与 `ir.cpp` 的 `PtrType` 两重载（`DataType`/`TypePtr`）默认 `DDR`（对照 `.pyi` 核 `memory_space`）；`local.alloc` 生 `Local` 指针，`ptr.field`/`ptr.index` 换指向类型并继承空间；`MemRef::GetMemorySpace` 取自指针类型，同址异空间 `SameAllocation`/`MayAlias` 均为假；单改空间验 `EqualType`/`HashType`；旧 `ptr<T>` 恢复 `DDR`，导出仅非 `DDR` 写空间，验 dump/load/dump。
- **Tensor 与 Tile 默认值** 查 `framework/src/interface/ir/type.cpp`。`NormalizeTensorView` 为 ND/NCHW/NCDHW 补连续 stride，动态尺寸只影响其左侧轴，如 `[2,-1,4] → [-1,4,1]`。显式 stride 保留，NZ 等其他布局单验。`NormalizeTileView` 为省略的有效区填全动态维。查 `ptr.make_tensor` 的三操作数、空 stride 元组、秩匹配与 sub-byte 显式末轴 stride 必须常量 1。核对 `tensor_view_` 的 stride、layout 和可选 ptr 在类型比较、文本、CCE 访存和检测器之间的传递。
- **关键字与文本往返**：`io_text`（`PR !8163`/`588e350e1` 移除 `printer.cpp`，收口 `TextDump`；`io_text_{dumper,loader}{,_attr}.cpp`），语法变更同步 `transforms/io_text.md`。顶部按 `StructDeclarationOrder` 写 `structTypes_`。兼容文本中的全 `-2` stride 由 `ParseStride` 清空，再由类型构造归一化。非有限数、可精确往返的浮点字面量和 `invalid` 分别验证。对照 `PrintKwargValue`/`ConvertKwargValue` 分验标识符、引号自由串、dtype、内存空间、整/串列表的文本与加载后值/类型（见 `python/tests/ut/pypto_pro/ir/test_io_text_pro_load.py`）。必补 C++ UT（`framework/tests/ut/interface/src/ir/`）：`test_io_text_dump_roundtrip`、`test_structural_equal`、`test_structural_hash`，同步 `.pypto`/`.pypto.cce` golden。
- **自查底线**：优先复用现有 IR/`ir::Call`；核全 `GetFieldDescriptors`+手写分支+跨 `.so` 析构、canonical `int64_t`/`TypePtr`+`.set_attr`、Pass/`PGOVFRun` 透传、目标拆分/合并、独立 UCG 消费者及往返 UT。
