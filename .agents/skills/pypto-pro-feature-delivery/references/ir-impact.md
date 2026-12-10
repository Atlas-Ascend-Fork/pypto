# IR 影响五段式排查（PyPTO Pro）

## 为什么是五段而不是一张表

IR 缺陷的共性是**「写入侧改了，读取侧没跟上」**。只看「要不要加字段」必然漏掉消费端、反射或序列化往返。
按数据流向分五段逐一核查（严格对应 PyPTO Pro 的 IR 与 `framework/src/interface/ir/transforms/` 设施，不包含非 Pro 的 Tensor/PIL Pass）：

```text
声明 ──▶ 生产 ──▶ 变换（Pro Pass） ──▶ 消费（Codegen/同步/Dump） ──▶ 序列化与比较
```

先牢记三个基础结构事实（见 `framework/include/ir/{program,function,stmt,type}.h`）：
- `ir::Function` 的入参和返回类型字段是 `params_` 与 `returnTypes_`（**无** `incast`/`outcast` 成员，仅是 `io_text_dumper.cpp` 文本关键字）；`ir::Program` 维护 `structTypes_`（`std::map<std::string, StructTypePtr>`），构造时自动收集，导出时经 `StructDeclarationOrder` 按依赖拓扑序写出。
- `stmt.h` 无独立 `ExprStmt`：Tile 原地算子落为 `AssignStmt { targets_ = {}, value_ = Call(...) }`；Scalar / SIMD VF（`RegType`） / SIMT VF 为有目标 `Var` 的 SSA 表达。
- 核心 IR 层已新增具名 `StructType`/`StructField`、`TypePtr` call 属性及 6 个源级局部存储 op：`local.alloc`（`type=...`）、`ptr.field`、`ptr.index`、`ptr.load`、`ptr.store`、`ptr.copy`（`PR !8209` / `a63858706`，与 `TupleType` 严格分离）；这 6 个 op 目前**仅限源级 IR 层**，尚未接入 DSL 前端与 CCE 后端降级（DSL 侧仍走 `pl.struct` → `struct.create`/`struct.set`；另注意 `ptr.make_ptr` / `ptr.make_tensor` / `ptr.addptr` 属于已有 CCE 后端降级的通用指针 op）。

## 第一段：声明

| 声明点 | 位置 | 漏掉的后果 |
|---|---|---|
| 节点类与 `ObjectKind` / `kind_traits` | `framework/include/ir/{expr,stmt,type,program,core,kind_traits}.h`、`framework/include/ir/transforms/base/{functor,visitor}.h`、`framework/src/interface/ir/transforms/struct_type.{h,cpp}` | 访问器、分发器、结构拓扑排序与类型检查无法识别新节点（如 `StructType`、`StructField`） |
| **`GetFieldDescriptors` 与手写消费者核对（核心硬规则）** | 节点/类型类（`reflection/field_traits.h`）及 `structural_{equal,hash}.cpp`、`io_text_{dumper,loader}.cpp` | **最危险**：`GetFieldDescriptors` 驱动常规 `IRNode`（`Stmt`/`Expr`/`Function`/`Program`）的 `structural_equal`/`hash`（`EqualWithFields`/`HashNodeImpl`）与 Python binding（`ir.cpp:BindFields`），未登记字段会被静默跳过；**但有三类专用手写分支不会仅靠描述符覆盖**：① `Type` 子类（如 `StructType`）在 `EqualType`/`HashType` 为手写分支；② **`Var`（走 `EqualVar`）与 `MemRef`（走 `EqualMemRef` / `MemRef::SameAllocation`）在 `structural_equal.cpp` 中走专用分派而非通用字段反射，且在 `structural_hash.cpp` 中额外混入 `hashVarIdentity` 变量映射哈希**；③ `io_text` dump/load（已于 `PR !8163` 取代 `printer.cpp`）为显式遍历。新增语义字段必须逐类核对分派并用同值、异值与变量映射 UT 验证 |
| 跨 `.so` 值结构体 ABI | `framework/include/ir/type.h`（如 `HardwareInfo`） | 放入 `std::optional<T>` 跨预编译库与绑定库传递时，漏写非平凡析构函数会导致不同 GCC 传参约定错位崩溃（`PR !7521`） |
| 跨语言枚举 | `framework/include/ir/op_attr_types.h`（`PYPTO_DECLARE_ENUM` / `EnumToString`） | Python/C++ 枚举值漂移或手写字符串分裂 |
| Python binding 与 `.pyi` 桩 | `python/src/bindings/ir/ir.cpp`、`python/pypto/pypto_impl/ir.pyi`、`python/pypto_pro/ir/type.py` | Python 侧无法构造、访问或类型检查 |

## 第二段：生产

| 生产者 | 位置 | 要确认什么 |
|---|---|---|
| Python builder | `python/pypto_pro/ir/op/*.py` 的 `@op_impl` | 参数校验、`_get_span_or_capture`、公共 `create_op_call` 入口 |
| 跨语言属性规范化与 kwarg 白名单 | `python/src/bindings/ir/ir.cpp`（`ConvertKwargsDict`）、`framework/include/ir/{expr,op_registry}.h`（`AnyCastFromIR<T>`、`SetAttrType`）、`framework/src/interface/ir/op_registry.cpp`（`ValidateKwargs`） | 整数属性统一写入 canonical `int64_t`/`vector<int64_t>` 并经 `AnyCastFromIR<T>` 窄化，禁裸 `std::any_cast<int>`（`PR !7673`）；支持 **`TypePtr` 属性**（`PR !8209` / `a63858706`，已用于源级 `local.alloc(type=...)`），须同步 `io_text_{dumper,loader}_attr.cpp`。**新增/修改属性必须在 `REGISTER_OP` 显式 `.set_attr<T>(name)` 登记白名单**（`OpRegistry::Create` 仅在 `allowedKwargs` 非空时才调用 `ValidateKwargs`，零登记会静默放过拼错的未知 kwarg），并验证正确 key、拼错 key、错误类型三态 |
| 常量求值与折叠 | `python/pypto_pro/language/parser/_expr_evaluator.py`、`ir/_operators.py` | 常量折叠与运行期路径的精度、溢出与负数整除语义一致 |
| 公共 `OpRegistry` 与 `f_deduce_type` | `framework/src/interface/ir/op_registry.cpp`、`framework/src/interface/ir/op/`（含 `local_ops.cpp`） | 无返回值显式推导为 `NoneType`；带属性 op 须显式 `.set_attr<T>(name)`；Pass/backend 构造节点一律经 `OpRegistry::GetInstance().Create(...)`，禁止手工 `std::make_shared<Call>` |
| 类型检查器 | `framework/src/interface/ir/verifier/type_check_pass.cpp` | 新增 `Type` 或 `Expr` 时同步补全类型合法性检查 |

## 第三段：变换（PyPTO Pro 内置 Pass 与按需插件）

PyPTO Pro 的主干内置 Pass 位于 `framework/src/interface/ir/transforms/`，由 `runtime/kernel.py` 与 `runtime/jit.py` 编排；此外，当目标存在 SIMD Tile VF（`has_tile_function[target]`）时，`runtime/jit.py` 会在 `validate_target_ops` 之后、`insert_sync` 之前按需调用外部插件入口 `ir.PGOVFRun`：

| Pass / 基础设施 | 位置 | 何时受影响与必查不变量 |
|---|---|---|
| `allocate_mutex_ids`（`pass::AllocateMutexIds`） | `transforms/auto_mutex_id_manager.cpp` | 新增 Tile 访存、别名、地址包含子块或 `TileGroup` 轮转时，核对占位符重写与多列 mutex 计数 |
| `validate_target_ops`（`pass::ValidateTargetOps`） | `transforms/validate_target_ops.cpp` | 新增 op 的落核 `CoreMask` 归属（覆盖 Cube / Vector / **Aicpu**，如 6 个源级局部存储 op `local.alloc`/`ptr.{field,index,load,store,copy}` 为 `CoreMask::All`）；codegen 前按 target 精准拒绝错核调用 |
| `PGOVFRun`（按需插件） | `runtime/jit.py`（`has_tile_function` 触发）、`python/src/bindings/ir/pass.cpp`（`GetPGOVFPlugin`）、`framework/src/passes/block_graph_pass/pgo_vf/pgo_vf_api.cpp` | 仅当目标存在 SIMD Tile VF 时触发；核对分发条件（被调用 / 仅声明 / 普通 SIMD 不触发）、插件版本与 `PGO_VF_SKIP` 缺省回退报错路径（`NOT_IMPLEMENTED_ERROR`） |
| `insert_sync`（`pass::InsertSync`） | `transforms/insert_sync.cpp` | `auto_mutex=True` 时自动插同步；核对新访存的读写集合、pipe 与 VF section 特殊处理 |
| `sanitizer`（`pass::Sanitizer`） | `transforms/sanitizer_pass.cpp`、`sanitizer_layout.h` | 开启时注入运行期检测（`ConvTile` 跳过未适配的 GM/源 move 边界，`PR !8135`）；日志二进制格式严守**仅尾部追加**兼容契约，与 `sanitizer_replay.py` 同步 |
| `IRVisitor` / `IRMutator` / `PassPipeline` | `transforms/{visitor,mutator,passes,pass_context}.cpp` | **重建 `Function` 必须完整透传 `span_`、`funcType_`、`entry_` 与 `attrs_`**，防止挂载在函数上的属性经 Pass 后静默丢失 |

排查手段：在 `framework/src/interface/` 与 `python/pypto_pro/` 下搜新增节点/字段名，把命中分成「写」和「读」两组，逐个核对读侧不变量。

## 第四段：消费

| 消费者 | 位置 | 要确认什么 |
|---|---|---|
| CCE codegen | `codegen/cce/{cce_codegen,code_emitter}.cpp` | 新 op / 节点在 Cube/Vector/Aicpu 目标上有实现或显式拒绝；控制流写回保持同时赋值（`EmitCarriedAssignments`）；`debugLineInfo_` 经 `CodeEmitter::EmitLine` 输出 `// line` 注释 |
| Backend op 实现 | `backend/backend_cce*.cpp`（含 `backend_cce_ops.cpp`、`backend_cce_block_out_ops.cpp`） | `REGISTER_BACKEND_OP` 完整注册；原生 PTO Tile 经 `cce::GetOperandAsCode` 解包，不手拼 `.data()`/`.tile`；pipe 按真实硬件指令标 |
| `scalar_lowering` / `type_converter` | `codegen/cce/{scalar_lowering,type_converter}.cpp` | 新 dtype、结构体或标量运算正确降级到目标 arch C++ 类型 |
| `auto-pipeline` 分析器 | `python/pypto_pro/runtime/pipeline/_analyzer.py` / `_sync_graph.py` | 解析前 AST 重写层能否识别新访存调用与 buffer 形态 |
| 运行时异常 Dump | `runtime/exception_dump.py`、`backend/call_back/exception_dump_callback.cpp` | 核对 `_PL_DTYPE_TO_DUMP_DTYPE`（Tensor/Ptr/Tiling）与 `_PL_DTYPE_TO_ACL_DTYPE`（Scalar）、per-launch `(kernel, device, stream)` 状态隔离、回写真实 `block_dim`；ADX 张量描述符写 `AdxTensorInfo.format = ADX_FORMAT_ND`（dump 数据头），`_launch_args.json` sidecar 记录 `direction`/`dynamic_slots` 等启动信息（`PR !8098`） |

## 第五段：序列化与比较

当本次交付涉及 IR 的结构身份，在分析单写清比较的**对象、唯一变化的字段和预期结果**。先独立构造两个语义相同的对象，验 `structural_equal` 成立且哈希相同；再只改变目标字段，验结构不等，并按该字段既有哈希契约选择有区分力的样本。对 Call 属性要比较 Call 本身。例见 `python/tests/ut/pypto_pro/ir/test_storage_ops.py::test_local_alloc_equality_uses_type_attr`：三次分配的数组类型长度为 4、4、5，前两次调用等且同哈希，第三次与第一次不等且该样本哈希不同。异值样本的断言限于该回归样本；一般哈希允许碰撞。另行核对文本往返，避免只测同一个对象回读后仍相等。

| 环节 | 位置 | 要确认什么 |
|---|---|---|
| 文本导出（Dump） | `transforms/io_text_dumper.cpp`、`io_text_dumper_attr.cpp` | IR 文本输出已于 `PR !8163`（`588e350e1`）统一收口于 `TextDump`（`printer.cpp` 已移除）；顶部按 `StructDeclarationOrder` 写出 `Program::structTypes_`；完整导出 `TypePtr` 等属性；仅在文本层输出占位哨兵（如默认连续 `stride` 输出 `-2`） |
| 文本加载（Load） | `transforms/io_text_loader.cpp`、`io_text_loader_attr.cpp` | 无损还原 `StructType`、`TypePtr` 属性与内存态；**文本哨兵必须在加载期立即归一化清理**（如 `-2` 清空为空 vector，`PR !7612`） |
| 结构比较与哈希 | `interface/ir/structural_equal.cpp`、`structural_hash.cpp`、`language/parser/_tuple_type_registry.py` | **区分反射驱动与专用手写分支、C++ 层与前端层**：常规 `IRNode` 由 `GetFieldDescriptors` 驱动；**`Var`（`EqualVar`）与 `MemRef`（`EqualMemRef` / `SameAllocation`）在判等中不走通用字段反射，且在哈希中叠加 `hashVarIdentity`**；**`Type` 子类在 `EqualType`/`HashType` 为手写分支**——`StructType` 显式比对/哈希 `name_` 与有序 `fields_`（忽略 `span_`），`TupleType` **仅递归比对有序元素类型**（不查 `debugInfo_`）；值元组额外类别检查在前端 `TupleTypeRegistry.types_equal()` 完成 |
| 语法文档与 C++ UT | `transforms/io_text.md`、`framework/tests/ut/interface/src/ir/` | 同步语法文档，必补 `test_io_text_dump_roundtrip`、`test_structural_equal`、`test_structural_hash` |

## 排查清单

1. 是否能复用现有 IR 与 `ir::Call`？能复用就不新增基础 `Stmt`/`Expr`/`Type`。
2. 新增 IR 字段是否登记在 `GetFieldDescriptors`，并同步核对了 `Type` 子类、`Var`/`MemRef` 在 `structural_equal`/`hash` 以及 `io_text` 中的手写分支？跨 `.so` 放进 `std::optional` 的结构体是否定义了非平凡析构函数？
3. 属性是否按约定写入 canonical `int64_t`（经 `AnyCastFromIR<T>` 读取）或 `TypePtr` 属性，并在 `REGISTER_OP` 显式调用 `.set_attr<T>(name)` 登记 kwarg 白名单？
4. Pro 内置 Pass（含 `validate_target_ops` 对 Cube/Vector/Aicpu）、按需 `PGOVFRun` 插件及 `IRVisitor`/`IRMutator` 重建点是否完整透传 `attrs_`/`funcType_`/`entry_`/`span_`？
5. Cube 与 Vector 两个 target 的 codegen 是否均有实现或显式拒绝？
6. `dump → load → dump` 往返及 `structural_equal`/`hash` C++ UT 是否通过？是否同步更新 `.pypto` / `.pypto.cce` golden？
