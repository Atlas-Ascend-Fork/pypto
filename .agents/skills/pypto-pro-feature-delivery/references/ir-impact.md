# IR 影响五段式排查（PyPTO Pro）

## 为什么是五段而不是一张表

IR 缺陷的共性是**「写入侧改了，读取侧没跟上」**。只看「要不要加字段」必然漏掉消费端、反射或序列化往返。
按数据流向分五段逐一核查（严格对应 PyPTO Pro 的 IR 与 `framework/src/interface/ir/transforms/` 设施，不包含非 Pro 的 Tensor/PIL Pass）：

```text
声明 ──▶ 生产 ──▶ 变换（Pro Pass） ──▶ 消费（Codegen/同步/Dump） ──▶ 序列化与比较
```

先牢记两个基础结构事实（见 `framework/include/ir/{program,function,stmt}.h`）：
- `ir::Function` 的入参和返回类型字段是 `params_` 与 `returnTypes_`（**没有** `incast` / `outcast` 成员，那只是 `io_text_dumper.cpp` 输出的文本关键字）；
- `stmt.h` 中无独立 `ExprStmt`，Tile 原地修改类算子（无返回值）统一由 `AssignStmt { targets_ = {}, value_ = Call(...) }` 承载，而 Scalar / SIMD VF（`RegType`） / SIMT VF 的计算全部为有目标 `Var` 的 SSA 表达。

## 第一段：声明

| 声明点 | 位置 | 漏掉的后果 |
|---|---|---|
| 节点类与 `ObjectKind` / `kind_traits` | `framework/include/ir/{expr,stmt,type,core,kind_traits}.h`、`transforms/base/{functor,visitor}.h` | 访问器、分发器与类型检查无法识别新节点 |
| **`GetFieldDescriptors`（核心硬规则）** | 同一节点类（配合 `reflection/field_traits.h`） | **最危险**：printer、dumper/loader、`structural_equal`/`hash`、Python binding 全部按描述符驱动，未登记字段会被四套设施静默跳过 |
| 跨 `.so` 值结构体 ABI | `framework/include/ir/type.h`（如 `HardwareInfo`） | 放入 `std::optional<T>` 跨预编译库与绑定库传递时，漏写非平凡析构函数会导致不同 GCC 传参约定错位崩溃（`PR !7521`） |
| 跨语言枚举 | `framework/include/ir/op_attr_types.h`（`PYPTO_DECLARE_ENUM` / `EnumToString`） | Python/C++ 枚举值漂移或手写字符串分裂 |
| Python binding 与 `.pyi` 桩 | `python/src/bindings/ir/ir.cpp`、`python/pypto/pypto_impl/ir.pyi`、`python/pypto_pro/ir/type.py` | Python 侧无法构造、访问或类型检查 |

## 第二段：生产

| 生产者 | 位置 | 要确认什么 |
|---|---|---|
| Python builder | `python/pypto_pro/ir/op/*.py` 的 `@op_impl` | 参数校验、`_get_span_or_capture`、公共 `create_op_call` 入口 |
| 跨语言属性规范化 | `python/src/bindings/ir/ir.cpp`（`ConvertKwargsDict`）、`framework/include/ir/expr.h`（`AnyCastFromIR<T>`） | 前端与文本 loader 统一写入 canonical `int64_t` / `vector<int64_t>`，消费端一律经 `AnyCastFromIR<T>` 窄化，禁止裸 `std::any_cast<int>`（`PR !7673`） |
| 常量求值与折叠 | `python/pypto_pro/language/parser/_expr_evaluator.py`、`ir/_operators.py` | 常量折叠与运行期路径的精度、溢出与负数整除语义一致 |
| 公共 `OpRegistry` 与 `f_deduce_type` | `framework/src/interface/ir/op_registry.cpp`、`framework/src/interface/ir/op/` | 无返回值显式推导为 `NoneType`；Pass/backend 构造节点一律经 `OpRegistry::GetInstance().Create(...)`，禁止手工 `std::make_shared<Call>` |
| 类型检查器 | `framework/src/interface/ir/verifier/type_check_pass.cpp` | 新增 `Type` 或 `Expr` 时同步补全类型合法性检查 |

## 第三段：变换（PyPTO Pro 内置 Pass 与按需插件）

PyPTO Pro 的主干内置 Pass 位于 `framework/src/interface/ir/transforms/`，由 `runtime/kernel.py` 与 `runtime/jit.py` 编排；此外，当目标存在 SIMD Tile VF（`has_tile_function[target]`）时，`runtime/jit.py` 会在 `validate_target_ops` 之后、`insert_sync` 之前按需调用外部插件入口 `ir.PGOVFRun`：

| Pass / 基础设施 | 位置 | 何时受影响与必查不变量 |
|---|---|---|
| `allocate_mutex_ids`（`pass::AllocateMutexIds`） | `transforms/auto_mutex_id_manager.cpp` | 新增 Tile 访存、别名、地址包含子块或 `TileGroup` 轮转时，核对占位符重写与多列 mutex 计数 |
| `validate_target_ops`（`pass::ValidateTargetOps`） | `transforms/validate_target_ops.cpp` | 新增 op 的落核 `CoreMask` 归属；在 codegen 前按 target 精准拒绝错核调用 |
| `PGOVFRun`（按需插件） | `runtime/jit.py`（`has_tile_function` 触发）、`python/src/bindings/ir/pass.cpp`（`GetPGOVFPlugin`）、`framework/src/passes/block_graph_pass/pgo_vf/pgo_vf_api.cpp` | 仅当目标存在 SIMD Tile VF 时触发；核对分发条件（被调用 / 仅声明 / 普通 SIMD 不触发）、插件版本与 `PGO_VF_SKIP` 缺省回退报错路径（`NOT_IMPLEMENTED_ERROR`） |
| `insert_sync`（`pass::InsertSync`） | `transforms/insert_sync.cpp` | `auto_mutex=True` 时自动插同步；核对新访存的读写集合、pipe 与 VF section 特殊处理 |
| `sanitizer`（`pass::Sanitizer`） | `transforms/sanitizer_pass.cpp`、`sanitizer_layout.h` | 开启时注入运行期检测；日志二进制格式严守**仅尾部追加**兼容契约，与 `sanitizer_replay.py` 同步 |
| `IRVisitor` / `IRMutator` / `PassPipeline` | `transforms/{visitor,mutator,passes,pass_context}.cpp` | **重建 `Function` 必须完整透传 `span_`、`funcType_`、`entry_` 与 `attrs_`**，防止挂载在函数上的属性经 Pass 后静默丢失 |

排查手段：在 `framework/src/interface/` 与 `python/pypto_pro/` 下搜新增节点/字段名，把命中分成「写」和「读」两组，逐个核对读侧不变量。

## 第四段：消费

| 消费者 | 位置 | 要确认什么 |
|---|---|---|
| CCE codegen | `framework/src/interface/pypto_pro/codegen/cce/cce_codegen.cpp` | 新 op / 节点在 Cube 与 Vector 两个 target 上均有实现或显式拒绝；控制流写回保持同时赋值（`EmitCarriedAssignments`） |
| Backend op 实现 | `framework/src/interface/pypto_pro/backend/backend_cce*.cpp` | `REGISTER_BACKEND_OP` 完整注册；原生 PTO Tile 统一经 `cce::GetOperandAsCode` 解包，不手拼 `.data()` / `.tile`；pipe 按真实硬件指令标 |
| `scalar_lowering` / `type_converter` | `codegen/cce/{scalar_lowering,type_converter}.cpp` | 新 dtype、聚合类型或标量运算正确降级到目标 arch C++ 类型 |
| `auto-pipeline` 分析器 | `python/pypto_pro/runtime/pipeline/_analyzer.py` / `_sync_graph.py` | 解析前 AST 重写层能否识别新访存调用与 buffer 形态 |
| 运行时异常 Dump | `python/pypto_pro/runtime/exception_dump.py`、`backend/call_back/exception_dump_callback.cpp` | 新增访存上下文是否需要同步 dump schema |

## 第五段：序列化与比较

| 环节 | 位置 | 要确认什么 |
|---|---|---|
| 打印 | `transforms/printer.cpp` | 新节点/字段的可读输出 |
| 文本导出（Dump） | `transforms/io_text_dumper.cpp`、`io_text_dumper_attr.cpp` | 字段完整写出；仅在文本层输出占位哨兵（如默认连续 `stride` 输出 `-2`） |
| 文本加载（Load） | `transforms/io_text_loader.cpp`、`io_text_loader_attr.cpp` | 无损还原内存态；**文本哨兵必须在加载期立即归一化清理**（如 `-2` 清空为空 vector，禁止泄漏到内存 IR，`PR !7612`） |
| 结构比较与哈希 | `interface/ir/structural_equal.cpp`、`structural_hash.cpp` | 由 `GetFieldDescriptors` 驱动；比较 `tuple`/`struct`/`array` 须同时比对 `Program::debugInfo_` 语义类别 |
| 语法文档与 C++ UT | `transforms/io_text.md`、`framework/tests/ut/interface/src/ir/` | 同步语法文档，必补 `test_io_text_dump_roundtrip`、`test_structural_equal`、`test_structural_hash` |

## 排查清单

1. 是否能复用现有 IR 与 `ir::Call`？能复用就不新增基础 `Stmt`/`Expr`/`Type`。
2. 新增 IR 字段是否登记在 `GetFieldDescriptors`？跨 `.so` 放进 `std::optional` 的结构体是否定义了非平凡析构函数？
3. kwargs 是否统一写入 canonical `int64_t` 并由消费端经 `AnyCastFromIR<T>` 读取？
4. Pro 四个 Pass 及 `IRVisitor`/`IRMutator` 重建点是否完整透传 `attrs_`/`funcType_`/`entry_`/`span_`？
5. Cube 与 Vector 两个 target 的 codegen 是否均有实现或显式拒绝？
6. `dump → load → dump` 往返及 `structural_equal`/`hash` C++ UT 是否通过？是否同步更新 `.pypto` / `.pypto.cce` golden？
