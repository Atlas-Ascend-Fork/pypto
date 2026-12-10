# 代码开发规则

## 与检视规则的关系

本文件把 [pypto-pro-code-review](../../pypto-pro-code-review/SKILL.md) 全部通用及模块检视规则（`PRO-*`）提炼并反向表达为**开发阶段的编码守则**，按**减少架构腐化、减少冗余代码、保持代码高可读性**三条主线组织。遵循这些规则可显著降低常见返工，但不替代提交后的独立检视。

只列与**特性增量开发**相关的规则。调试、Pass 性能优化、文档检视仍用对应 skill。

## 开工前：按分析单决定加载哪些模块规则

| 分析单里标「涉及」的 | 加载的检视规则文件 |
|---|---|
| MOD-01 / MOD-02 | [dsl-parser.md](../../pypto-pro-code-review/references/dsl-parser.md) |
| MOD-03 | [ir.md](../../pypto-pro-code-review/references/ir.md) |
| MOD-04 | [pass.md](../../pypto-pro-code-review/references/pass.md) |
| MOD-05 | [codegen-backend.md](../../pypto-pro-code-review/references/codegen-backend.md) |
| MOD-01 / MOD-06 / MOD-07 | [runtime.md](../../pypto-pro-code-review/references/runtime.md) |
| MOD-11 及所有新增测试 | [test.md](../../pypto-pro-code-review/references/test.md) |

通用规则（`PRO-API-001`、`PRO-ENUM-001`、`PRO-ERROR-001`、`PRO-MODULE-001`、`PRO-FUNCTION-001`、
`PRO-DATA-001`、`PRO-SIMPLE-001`、`PRO-TUPLE-001`、`PRO-TARGET-001`、`PRO-VALIDATE-001`）始终适用，见
[review-checklist.md](../../pypto-pro-code-review/references/review-checklist.md)。

---

## 一、减少架构腐化（职责边界与单一事实来源）

1. **职责归属与从源头修复（`PRO-MODULE-001`）**：
   - 沿输入、输出、策略决定处和消费者界定职责，不只看目录名。单个 op 的参数解释、后端约束与指令生成归该 op；公共 parser/codegen 仅承担通用遍历、命名、类型转换与上下文管理。
   - 当下游缺少或读到失真元数据时，必须追查到最早失真的生产者或变换点修复，不得在下游建旁表、回溯或补丁兜底。
   - 编排层只调用负责功能的入口并传递特性元数据，不拆解下层策略再零散传参。
2. **保持基础 IR 通用性与类型一致（`PRO-IR-001` / `PRO-IR-002` / `PRO-IR-003` / `PRO-TUPLE-001`）**：
   - 特定功能优先用现有 IR 与 `ir.Call` op 表达，非必要不新增基础 `Stmt`/`Expr`/`Type`。
   - 新增 IR 字段必须登记到 `GetFieldDescriptors`（驱动常规 `IRNode` 相等/哈希与 Python binding），并同步核对 `Type` 子类、`Var`（`EqualVar`）/`MemRef`（`EqualMemRef`/`SameAllocation` 及 `hashVarIdentity`）在 `structural_equal`/`structural_hash` 的专用手写分支以及 `io_text`（`TextDump`/`TextLoad`，原 `printer.cpp` 已于 `PR !8163` 移除）显式遍历；具名 `StructType` 在核心 IR 按 `name_` + 有序 `fields_` 名义比较且与 `TupleType` 严格隔离；值 `TupleType` 在 C++ 层仅按有序元素类型比较，前端语义判等须经 `TupleTypeRegistry.types_equal()` 叠加 `debugInfo` 类别检查。
   - kernel 整数标量默认使用 `INT64`（仅值域超出时用 `UINT64`），不因硬件 ID 数值小随意改用 `UINT32`。
3. **跨语言枚举单一定义与设施复用（`PRO-ENUM-001`）**：
   - 跨 Python/C++ 使用的业务枚举在 C++ 公共属性层（`framework/include/ir/op_attr_types.h`）定义一次，Python 绑定并导入，禁止两侧独立维护成员或用裸整数重建含义。
   - 普通指令参数枚举复用 `PYPTO_DECLARE_ENUM` / `EnumToString`，按后端实际消费域声明类型；非连续整数值必须有真实的位运算、mask 或协议/ABI 契约依据。
4. **Pass 体系与分析完成边界（`PRO-PASS-001` / `PRO-PASS-002`）**：
   - 通用分析与 IR 变换必须接入 `framework/src/interface/ir/transforms/` 的 Pass 体系（`CreateProgramPass` / `CreateFunctionPass` / `PassImpl`），并由 Python 编译流程统一编排，禁止隐式藏入 `CCECodegen` 入口执行。
   - 分析结果表须在分析阶段完成跨分支/循环回边传播；查询接口读取稳定结果，不得在查询缺项时暗中递归补算或消费改写后的过期分析结果。
5. **后端 op 完整注册、pipe 准确与统一解包（`PRO-CODEGEN-001` / `PRO-CODEGEN-002` / `PRO-CODEGEN-003`）**：
   - 新增 op 按实际消费者分层履行注册义务：所有 op 均须完成公共 `OpRegistry` 注册（带属性者显式 `.set_attr<T>(name)`）与 `f_deduce_type`（无返回值显式推导为 `NoneType`），且 Pass/backend 构造节点一律走 `OpRegistry::GetInstance().Create(...)`、禁手工 `std::make_shared<Call>`；**直接进入 CCE codegen 的 op（含内部 op）必须同步补齐 `REGISTER_BACKEND_OP`**；会被前序 Pass 消除的内部 op 或当前仅限源级 IR 的 op（如 `PR !8209` 的 `local.alloc`、`ptr.field`/`index`/`load`/`store`/`copy`）不提前写无消费者的 backend 降级。
   - 注册 pipe 元数据须对照生成代码实际执行的硬件指令与访存，区分执行域（Cube/Vector）与指令流水线（S/V/MTE），不得凭所在域或相邻 op 复制猜测。
   - 消费原生 PTO Tile 或链式取 `.data()` 统一经 `cce::GetOperandAsCode(codegen, expr)` 解包，不得对 `GetExprAsCode` 直接拼 `.data()` 或在消费点手写 `.tile`；完整对象赋值与跨控制流传递保持完整包装值语义。
6. **编译、运行与交付路径对齐（`PRO-RUNTIME-001` / `PRO-RUNTIME-002` / `PRO-TARGET-001` / `PRO-API-001`）**：
   - JIT 与 AOT/opc 共享的编译逻辑统一落入公共流程（如 `_codegen`）；`kernel.cpp` 逻辑归 codegen，`call_kernel.cpp` 归 caller 生成，include/宏/cflag 由编译配置层按元数据统一决定。
   - 严格区分编译期身份（`arch`、`tiling_key`、`datatype`、影响生成代码的选项——变化必须隔离缓存键）与运行期资源（`device`、`stream`、实际启动核数、普通 block 编号 vs super-kernel 逻辑编号）。
   - 公开 op 逐层对齐正式文档及目录入口、API 原型、parser、IR、backend；向 Python 暴露的原生接口同步对齐 C++、binding 与 `.pyi` 类型桩；面向 C++ 符号生成的新名称（如 `@pl.jit(name=...)`、`pl.struct` 类型名/字段名）须经 `language/parser/_struct_parser.py` 的 `_CPP_KEYWORDS` 拦 C++ 关键字；架构相关常量保持单一来源，Cube/Vector/Aicpu 目标均需有实现或显式拒绝。

---

## 二、减少冗余代码（复用优先与克制改动）

1. **改动范围与整组用途（`PRO-SIMPLE-001`）**：
   - 每一处新增分支、hook、字段、helper、binding 都必须服务于本次需求且存在真实生产消费者；仅靠组内互调、自带测试或假设未来使用不能证明交付必要。
   - 不为「风格对称」扩大修改范围，不做与本次需求无关的顺手重构。
2. **输入校验复用与消除重复防御（`PRO-ERROR-001` / `PRO-DSL-003` / `PRO-DSL-004`）**：
   - 逐参数按顺序开发：先查 `python/pypto_pro/ir/_utils.py` 复用已有 `require_*` 原语 → 确缺能力再提炼有独立语义的公共原语（不把单 op 业务校验整段搬入公共目录）→ 按是否允许动态值分别选用 `require_int` 或 `require_const_int`（不为复用强行常量化）→ 枚举用 `require_enum(value, EnumClass)`，不将整数隐式转枚举。
   - 不重复校验上游已保证的条件（每个新增校验都应能答出「哪个上游未保证该条件」）；但两处谓词不同时须先识别缺口而非盲删。
   - 普通 op 必须走 `@op_impl` 与统一解析；只有确需原始 AST 语义（左值引用如 `simt.atomic_*`、上下文定型字面量如 `const`、用户定义字段名如 `make_tuple`/`struct`、类型描述符结构）时才用 `@op_impl_ast`，禁止以「需要常量值」为由绕过统一解析，也不在公共 dispatch 枚举 op 专属拒绝名单。
3. **数据结构与 DSL 表示精简（`PRO-DATA-001` / `PRO-DSL-005`）**：
   - 已被 IR 类型或运行时值承载的事实，不再维护重复旁表、标志或二次查询；本地操作数已携带等价信息时，不引入全局上下文反查定义方。
   - 若 parser 直接从 AST 生成 IR 类型，不为注解名另建无运行期消费者的 wrapper 类，也不为新增标记另建平行类型。
4. **Pass 复用基类能力，避免造轮子（`PRO-PASS-003`）**：
   - 充分复用 `IRVisitor` / `IRMutator` 及 Pass 工厂的递归遍历、未变更节点复用与元数据保留能力，不自写重复外层遍历、无用 `changed` 标记或冗余兜底分支。
   - 类型/表示迁移完成后清理已无独立入口契约的旧表示兼容分支（`PRO-CODEGEN-003`）。

---

## 三、保持代码高可读性（显式契约与清晰表达）

1. **显式函数签名，禁止隐藏固定参数（`PRO-DSL-006`）**：
   - `@op_impl` 函数对照 `language/_api.py`（或对应命名空间声明）逐一显式声明固定业务参数名、顺序与默认值；禁止藏入 `*args` / `**kwargs` 再通过字典取值或 `pop` 恢复（仅公开 API 确为变长如 `printf` 时保留变长实参）。
2. **基于 IR Type 与清晰调用边界表达逻辑（`PRO-DSL-001` / `PRO-DSL-002` / `PRO-DSL-007`）**：
   - 所有类型校验基于解析后的 IR node `type`，不凭 AST 表面形态或变量名猜测类型。
   - 严格区分调用表达式边界（语法、caller 执行域、形实参匹配）与函数实例化边界（某模式允许的参数种类与签名约束），新增执行模式时按「caller 域 × callee 模式 × 入口/内部角色」完整派发。
3. **函数职责清晰、命名名副其实（`PRO-FUNCTION-001`）**：
   - 分类谓词、状态查询与模式判断的名称必须准确反映其实际输入域与覆盖集合，禁止用全类别通称命名仅覆盖单一子类的判断；成组接口保持一致命名维度。
   - 消除冗余配置开关组合，关闭状态不得向其他行为泄露，合并配置时不得把合法零值当关闭哨兵。
4. **错误诊断自解释且分层明确（`PRO-ERROR-001` / `PRO-VALIDATE-001`）**：
   - 严格区分用户输入错误（`python/pypto_pro/_errors.py` 中的 `Invalid*` / `OutOfRange` / `NotSupported` 等）与框架内部不变量破坏（`CommonInner` / `PassInner` / `CodegenInner`）。
   - 报错消息必须同时给出期望值与实际值并携带用户源码 `Span`（跨语言保留首行错误码格式）。
   - 验证结论须与实际执行层级匹配（parser/IR、codegen、编译、NPU 运行各证其责），如实列明验证缺口。

---

## 四、分析单驱动的开发顺序

按分析单编号逐项推进，一次一项：

1. 先做 MOD-02 / MOD-03（声明与 IR 表达）。这一层不成立时，后面的校验和用例都没有落点。
2. 再做 MOD-04（Pass 适配）。新增 IR 后立即跑相关 Pass，确认字段透传且不被误剪。
3. 再做 MOD-05（codegen / backend）。Cube 与 Vector 两个 target 均须覆盖或显式拒绝。
4. 每加一条校验 → 立刻在用例表登记一行。校验与用例是孪生，分开写必漏。
5. 每完成一项 → 回写分析单的实现位置与验证结果。

**为什么按这个顺序**：IR 表达是后续所有环节的地基；先写 codegen 再改 IR 会导致返工，先写用例再定契约会导致用例围绕错误契约设计。

## 五、提交前自检

- 分析单里每个「涉及」项都有实现位置或经核验可直接复用的既有实现；纯分析任务记录计划位置。
- 每个新增/修改的校验都有对应用例行，含至少一条异常用例；新增校验均不重复上游已保证谓词。
- 新增 IR 字段已登记在 `GetFieldDescriptors`，Pass 重建节点完整透传 `attrs_` / `funcType_` / `span_`。
- 跨语言枚举保持单一定义；公共 op 注册完整（`OpRegistry` + `f_deduce_type`），直接进入 CCE codegen 的 op 补齐 `REGISTER_BACKEND_OP`（前序 Pass 消除的内部 op 或当前仅限源级 IR 的 op 如 `local.alloc`/`ptr.*` 除外，按第 1.5 条执行），且统一经 `OpRegistry::Create` / `cce::GetOperandAsCode`。
- `@op_impl` 显式声明固定参数；Cube 与 Vector 两个 target 都有实现或显式拒绝；JIT 与 AOT 共享逻辑已同步。
- 错误类选择与 `_errors.py` 的类表一致，消息含期望值与实际值、带 `Span`。
- golden 已更新且人工看过 diff；验证缺口（未跑的用例、未验证的 arch）已列明。
