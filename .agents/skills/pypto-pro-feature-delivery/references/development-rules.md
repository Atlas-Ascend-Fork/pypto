# 代码开发规则

将 [pypto-pro-code-review](../../pypto-pro-code-review/SKILL.md) 的 `PRO-*` 规则反向提炼为开发守则（不替代提交后独立检视；调试/Pass 性能/文档检视用对应 skill）。通用规则（`PRO-API/ENUM/ERROR/MODULE/FUNCTION/DATA/SIMPLE/TUPLE/TARGET/VALIDATE-001`）始终适用，见 [review-checklist.md](../../pypto-pro-code-review/references/review-checklist.md)。

## 编码第一优先级

以下两条规则对所有模块、所有代码改动（含局部修复）并列最高优先级。写入前和提交前逐块核对。

1. **严格限定在本次任务和已确认的方案内。** 每处改动都要能对应到方案中的具体要求。严禁顺手修复范围外的已有 bug、重构、移动代码或调整格式。发现范围外的问题只向开发者报告，获得明确授权后才能修改。
2. **以端到端的实际行为为准。** 从受支持的入口沿调用链追到使用处，核实输入来源、上游保证和本层职责。禁止为不可达或行为未定义的场景添加适配。

- 只为实际可达的场景或明确的接口契约编写防御、兼容和兜底逻辑。逐项核对复合条件，说明去掉每一项会影响哪个实际场景，或违反哪条契约。
- 不为不存在、端到端不可达或行为未定义的场景添加特殊校验、拒绝、默认值或回退逻辑。仅凭底层接口能构造某个状态，或手写 IR、单测能触发某个分支，不能认定生产路径需要兼容。
- 证据不足时先追查实际路径。对实际可达的故障和接口明确要求拒绝的输入，保留必要的边界检查。

## 开工前按涉及模块加载检视规则

| 分析单标「涉及」 | 加载规则文件 |
|---|---|
| MOD-01 / MOD-02 | [dsl-parser.md](../../pypto-pro-code-review/references/dsl-parser.md) |
| MOD-03 | [ir.md](../../pypto-pro-code-review/references/ir.md) |
| MOD-04 | [pass.md](../../pypto-pro-code-review/references/pass.md) |
| MOD-05 | [codegen-backend.md](../../pypto-pro-code-review/references/codegen-backend.md) |
| MOD-01 / MOD-06 / MOD-07 | [runtime.md](../../pypto-pro-code-review/references/runtime.md) |
| MOD-08（auto-pipeline） | AST 重写查 [dsl-parser.md](../../pypto-pro-code-review/references/dsl-parser.md)，编排查 [runtime.md](../../pypto-pro-code-review/references/runtime.md) |
| MOD-09（AICPU） | 编译启动查 [runtime.md](../../pypto-pro-code-review/references/runtime.md)，裸函数/返回 ABI 查 [codegen-backend.md](../../pypto-pro-code-review/references/codegen-backend.md) |
| MOD-10（SIMT / SIMD VF） | 按改动层选 [dsl-parser.md](../../pypto-pro-code-review/references/dsl-parser.md) / [ir.md](../../pypto-pro-code-review/references/ir.md) / [codegen-backend.md](../../pypto-pro-code-review/references/codegen-backend.md) |
| MOD-11 及新增测试 | [test.md](../../pypto-pro-code-review/references/test.md) |

## 一、减少架构腐化（职责边界与单一事实来源）

1. **职责与源头修复（`PRO-MODULE-001`）**：单 op 参数解释/后端约束/指令生成归该 op；公共 parser/codegen 仅管通用遍历/命名/类型转换/上下文；元数据缺失或失真必须追到最早失真源头修，禁下游建旁表/补丁兜底；编排层传特性元数据不拆下层策略。
2. **基础 IR 与类型一致（`PRO-IR-001~003` / `PRO-TUPLE-001`）**：优先复用现有 IR 与 `ir.Call`；新字段必登 `GetFieldDescriptors` 并核对 `Type`/`Var`/`MemRef`/`io_text` 手写分支（`PR !8163` 移除 `printer.cpp`）；`StructType` 名义比对与 `TupleType` 隔离，前端值元组经 `TupleTypeRegistry.types_equal()` 查 `debugInfo`；kernel 整型标量默认 `INT64`（超域用 `UINT64`），不因值小改 `UINT32`。
3. **枚举单一定义（`PRO-ENUM-001`）**：跨语言枚举仅在 `framework/include/ir/op_attr_types.h` 定义并绑定导入（复用 `PYPTO_DECLARE_ENUM`/`EnumToString`），禁双侧维护或裸整数重建；非连续值须有位运算/mask/ABI 依据。
4. **Pass 体系（`PRO-PASS-001~002`）**：通用分析/变换接入 `framework/src/interface/ir/transforms/`（`CreateProgramPass`/`CreateFunctionPass`/`PassImpl`）统一编排，禁藏入 `CCECodegen`；分析阶段完成跨分支/回边传播，查询读稳定结果不暗中递归补算。
5. **op 注册、pipe 与解包（`PRO-CODEGEN-001~003`）**：全 op 走 `OpRegistry`（带属性显式 `.set_attr<T>`）+ `f_deduce_type`（无返推 `NoneType`），Pass/backend 构造一律 `OpRegistry::GetInstance().Create(...)`（禁 `std::make_shared<Call>`）；直入 CCE 的 op 补齐 `REGISTER_BACKEND_OP`（前序 Pass 消除或仅源级 IR 如 `PR !8209` 的 `local.alloc`/`ptr.*` 不提前写无消费者 backend）；pipe 按真实硬件指令标，不凭域复制；消费原生 Tile 统一经 `cce::GetOperandAsCode(codegen, expr)` 解包（禁手拼 `.data()`/`.tile`），对象赋值/控制流保包装值语义。
6. **编译/运行/交付对齐（`PRO-RUNTIME-001~002` / `PRO-TARGET-001` / `PRO-API-001`）**：JIT/AOT 共享编译逻辑落公共流程（`_codegen`），`kernel.cpp`/`call_kernel.cpp`/cflag 职责分离；隔离编译期身份（`arch`/`tiling_key`/`datatype`/影响生成选项 → 缓存键）与运行期资源（`device`/`stream`/核数/SK 逻辑号）；公开 op 跨文档、原型、parser、IR、backend、binding、`.pyi` 对齐；面向 C++ 符号的名称（`@pl.jit(name=...)`、`pl.struct` 名/字段）经 `_struct_parser.py:_CPP_KEYWORDS` 拦关键字；Cube/Vector/Aicpu 均有实现或显式拒。

## 二、减少冗余代码（复用与克制）

1. **最小改动（`PRO-SIMPLE-001`）**：每处新增分支/hook/字段/helper/binding 必有真实生产消费者；不做无关重构或"风格对称"扩散。
2. **校验复用与解析（`PRO-ERROR-001` / `PRO-DSL-003~004`）**：先查 `python/pypto_pro/ir/_utils.py` 复用 `require_*`（确缺再提炼公共原语，不搬单 op 业务校验）；动态用 `require_int`、常量用 `require_const_int`、枚举用 `require_enum`；不重复上游已保证条件（谓词不同先辨缺口再删）。普通 op 走 `@op_impl`（含 `TileType`/`Img2ColConfig`/`simt.atomic_add`）；仅求值会丢所需语法时用 `@op_impl_ast`（当前仅 `const`、`make_tuple`、`struct`、`struct_array`，后两者并验字面量；`pl.Tensor[...]` 走 `_type_resolver.py`），禁以"需常量"绕过统一解析。
3. **表示精简与 Pass 复用（`PRO-DATA-001` / `PRO-DSL-005` / `PRO-PASS-003` / `PRO-CODEGEN-003`）**：IR 类型/运行时值已承载的事实不建旁表/冗余 wrapper/全局反查；复用 `IRVisitor`/`IRMutator` 基类遍历与元数据保留，迁移完成即清废弃旧表示分支。

## 三、高可读性（显式契约）

1. **显式签名（`PRO-DSL-006`）**：`@op_impl` 对照声明显式列固定业务参数名、顺序与默认值，禁 `*args`/`**kwargs` 再 `pop`（真变长如 `printf` 除外）。
2. **基于 IR Type 与边界分层（`PRO-DSL-001~002` / `PRO-DSL-007`）**：按解析后 IR `type` 判断，不猜 AST 形态/变量名；分离调用表达式边界与函数实例化边界，新模式按「caller 域 × callee 模式 × 入口/内部角色」派发。
3. **命名与诊断（`PRO-FUNCTION-001` / `PRO-ERROR-001` / `PRO-VALIDATE-001`）**：谓词/查询名与实际覆盖域一致，无冗余开关组合，不把合法 0 当关闭哨兵；严格区分 `_errors.py` 用户错与 `*Inner` 内部错，消息含期望/实际值与 `Span`（留跨语言首行错误码）；验证结论与实际执行层级匹配并列缺口。

## 四、开发顺序与提交前自检

仅实现分析单标「涉及」的模块（支路从对应入口起，生产者→消费者核验）；主干多层按序：**① MOD-02/03（声明与 IR）→ ② MOD-04（Pass 适配）→ ③ MOD-05（Cube/Vector 双 target codegen）→ ④ 新增或修改校验时同步登记用例行 → ⑤ 回写分析单「说明」实现位置与验证结果**（避免先写 codegen/用例后返工）。

提交前逐项核对：涉及项均有实现或复用依据；每项新增或修改的校验至少有一条异常用例，新增校验不重复上游。新 IR 字段登 `GetFieldDescriptors` 且 Pass 透传 `attrs_`/`funcType_`/`span_`；枚举单一定义、op 注册与解包合规、`@op_impl` 显式参数、双 target 与 JIT/AOT 对齐；错误类/消息/`Span` 合规；golden diff 已人工审阅、验证缺口已列明。
