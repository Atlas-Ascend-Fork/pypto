# 代码开发规则

将 [pypto-pro-code-review](../../pypto-pro-code-review/SKILL.md) 的 `PRO-*` 规则反向提炼为开发守则（不替代提交后独立检视；调试/Pass 性能/文档检视用对应 skill）。通用规则（`PRO-API/ENUM/ERROR/MODULE/FUNCTION/DATA/SIMPLE/TUPLE/TARGET/VALIDATE-001`）始终适用，见 [review-checklist.md](../../pypto-pro-code-review/references/review-checklist.md)。

## 编码第一优先级

以下两条规则对所有模块、所有代码改动（含局部修复）并列最高优先级。写入前和提交前逐块核对。

1. **严格限定在本次任务和已确认的方案内。** 每处改动都要能对应到方案中的具体要求。严禁顺手修复范围外的已有 bug、重构、移动代码或调整格式。发现范围外的问题只向开发者报告，获得明确授权后才能修改。
2. **以端到端的实际行为为准。** 从受支持的入口沿调用链追到使用处，核实输入来源、上游保证和本层职责。禁止为不可达或行为未定义的场景添加适配。

- 只为实际可达的场景或明确的接口契约编写防御、兼容和兜底逻辑。逐项核对复合条件，说明去掉每一项会影响哪个实际场景，或违反哪条契约。
- 不为不存在、端到端不可达或行为未定义的场景添加特殊校验、拒绝、默认值或回退逻辑。仅凭底层接口能构造某个状态，或手写 IR、单测能触发某个分支，不能认定生产路径需要兼容。
- 证据不足时先追查实际路径。对实际可达的故障和接口明确要求拒绝的输入，保留必要的边界检查。

## 接口设计与兼容性

- 先按参数语义和同类接口惯例确定签名。区分用户传入的参数和框架注入的元数据，沿调用链核实哪些调用方实际绑定了变更的参数。
- **对外 API** 仅在签名变化导致原本合法的旧代码编译失败时判为不兼容，修改前须请开发者确认方案。末尾增加可选参数且旧调用仍能编译，属于兼容变更。
- **内部接口** 变更不涉及兼容性，不为旧写法保留特判或兼容分支。调用方改动较大时，必须先请开发者确认方案。小范围改动在授权范围内直接同步并验证调用方。
- 需要确认时，向开发者说明受影响的调用方式、签名差异、编译错误、迁移成本和建议方案，取得明确同意后再修改。

### 代码开发中的兼容性分析

1. **保留基线。** 复核[需求阶段的结论](analysis-rules.md#需求阶段的兼容性分析)。核对公开声明、导出、类型桩和参数绑定，记录新旧签名。先在基线编译代表性的旧调用，分别覆盖受影响的位置、关键字、省略参数和重载写法。
2. **原样编译。** 固定环境、目标架构和输入，使用改后的实现重新编译同一份代码，排除旧缓存干扰。若失败，定位到具体签名变化，例如参数改名导致旧关键字无法绑定。对已确认的不兼容项，同时验证原调用的预期编译错误、迁移写法和不受影响的旧调用。发现计划外的签名破坏时，更新 `COMP-*` 并先确认方案。
3. **分别记录。** 在 `COMP-*` 的「说明」中追加实现位置、编译结果、用例编号和日志。签名未变的编译回归、编译成功但结果或副作用错误，单独登记功能缺陷并补回归用例。旧产物读取与重建按所属模块验证。不能靠改写旧调用或更新 golden 掩盖缺陷。

## 运行时性能分析

运行时性能按**单次 kernel 从 Host 开始调用到 Device 执行完成的端到端耗时**统计，覆盖 Host 参数处理、缓存查询、提交、排队、设备执行及等待完成的时间。Host 异步返回耗时、仅设备事件耗时可用于定位瓶颈，均不能替代端到端指标。

**沿启动路径核对 Host 开销**。以带 Tensor 参数的普通 SIMD JIT kernel 为例，区分首次编译、入口绑定与每次调用都要执行的工作。

- 在 `python/pypto_pro/runtime/jit.py` 查参数整理和 `_ensure_compiled` 的缓存查询。`_launch` 首次使用时绑定入口，之后复用入口，每次调用仍要确定设备和流。
- 在 `python/src/bindings/torch_launch_adapter.cpp` 查 `ReadLaunchConfig`、`PrepareLaunchArgs` 和 `ReadDumpBufferSizes`。实参校验与打包调用 `framework/src/interface/pypto_pro/runtime/kernel_launch.cpp` 的 `ValidateLaunchArg` 和 `PackLaunchArg`。
- 同一文件的 `KernelLaunchEntry::LaunchKernel` 在提交前调用 `PrepareDump`，成功后回填实际 block 数。启动记录的匹配、复用和异常回调见 `framework/src/interface/pypto_pro/runtime/exception_dump_callback.cpp`。
- `jit.py` 的 `_generate_caller_cpp` 和 `_generate_prof_range_snippet` 生成 `call_kernel.cpp` 中的启动逻辑。每次执行启动函数时，`python/pypto_pro/include/pypto_launch.h` 的 `ResolveLaunchBlockDim` 按当前流的核数限制确定 block 数。生成的代码分别检查 `GetProfStatus()` 和 `ACL_STREAM_ATTR_CACHE_OP_INFO`，按需准备张量信息。提交后由 `python/pypto_pro/include/pypto_profiler.h` 的 `ReportCaptureTensorInfo` 上报或缓存信息。

优化后核实缓存命中时的非法输入、切流和关闭采集但开启图信息缓存的行为。即使 Host 路径不变，也要追踪 Pass 或 Codegen 是否增加了设备指令、同步或搬运，再判断端到端影响。

1. **确定对照**。改前在 `ORTH-16` 记录受影响的入口、代表性输入和严重劣化判据及来源。覆盖已有默认路径，新增可选功能分别测关闭和开启。纯新增能力无可比基线时给出绝对耗时，另测受影响的旧路径。确认无运行时影响时说明调用链依据。
2. **保持条件一致**。在同一设备、软件栈、编译选项、核数、流和负载下，用相同的 shape、dtype、布局与输入对比基线和改后版本。核实实际加载版本，隔离两版产物。计时外准备输入、校验结果并预热至命中缓存。首次 JIT 编译和冷启动另列，编译预算归 `ORTH-28`。
3. **逐次计时**。在隔离的设备上先同步排空历史任务。用 Host 单调时钟计时，等本次调用涉及的流全部执行完毕后再停止计时。同步只用于测量，不改生产路径。以下为单卡示例，`kernel` 和 `args` 取自被测入口。

   ```python
   import time

   import torch
   import torch_npu

   torch.npu.synchronize()
   start_ns = time.perf_counter_ns()
   kernel(*args)
   returned_ns = time.perf_counter_ns()
   torch.npu.synchronize()
   completed_ns = time.perf_counter_ns()
   host_us = (returned_ns - start_ns) / 1_000
   elapsed_us = (completed_ns - start_ns) / 1_000
   ```

   `host_us` 是调用开始到返回的墙钟时间，包含调用内部可能发生的等待。`elapsed_us` 从同一起点量到设备完成同步。两者分别统计，不能相加，也不能用差值代表纯设备执行时间。

4. **统计与判定**。每个场景重复采样，记录预热和采样次数、P50、P95、绝对差值及同一分位的变化率 `(改后耗时 - 基线耗时) / 基线耗时 × 100%`。正值表示变慢。按需求或项目约定的预算判定，波动大时交替复测。没有既定门槛时，结合基线波动、绝对增量和实际业务影响说明判断依据，不能自行套用固定百分比。
5. **处理劣化**。不得引入严重劣化。超出预算或出现明显回退时，分解 Host 开销、同步、搬运和设备指令变化，优化后按同一方法复测。确实不可避免的劣化须说明受影响范围、量化损失、必须付出的原因、已尝试的替代方案及缓解措施。严重劣化未消除时标为未达标，不能仅凭解释判通过。缺设备、可比数据或判定依据时列明缺口，禁止声称无劣化。

涉及运行时的开发交付按场景分别填写 Host 与端到端两行。将下表放在最终报告、独立性能记录或分析单新增的二级章节 `## 运行时性能统计` 中。`## 特性正交` 只能保留原来的一张表，在 `ORTH-16` 的「说明」中引用统计位置、用例、复现命令和日志。仅做需求分析时给出静态结论和验证计划。

| 场景、版本与计时范围 | 设备与配置 | 预热/采样次数 | 基线 P50/P95 (µs) | 改后 P50/P95 (µs) | 差值 (µs) 与变化率 | 判据与结论 | 必要劣化原因及缓解措施 |
|---|---|---|---|---|---|---|---|

## 开工前按涉及模块加载检视规则

| 分析单标「涉及」 | 加载规则文件 |
|---|---|
| MOD-01 / MOD-02 | [dsl-parser.md](../../pypto-pro-code-review/references/dsl-parser.md) |
| MOD-03 | [ir.md](../../pypto-pro-code-review/references/ir.md) |
| MOD-04 | [pass.md](../../pypto-pro-code-review/references/pass.md) |
| MOD-05 | [codegen-backend.md](../../pypto-pro-code-review/references/codegen-backend.md)，涉及指令约束时参考 [pto-isa-contract.md](../../pypto-pro-code-review/references/pto-isa-contract.md) 的重载核对方法 |
| MOD-01 / MOD-06 / MOD-07 | [runtime.md](../../pypto-pro-code-review/references/runtime.md) |
| MOD-08（auto-pipeline） | AST 重写查 [dsl-parser.md](../../pypto-pro-code-review/references/dsl-parser.md)，编排查 [runtime.md](../../pypto-pro-code-review/references/runtime.md) |
| MOD-09（AICPU） | 编译启动查 [runtime.md](../../pypto-pro-code-review/references/runtime.md)，裸函数/返回 ABI 查 [codegen-backend.md](../../pypto-pro-code-review/references/codegen-backend.md) |
| MOD-10（SIMT / SIMD VF） | 按改动层选 [dsl-parser.md](../../pypto-pro-code-review/references/dsl-parser.md) / [ir.md](../../pypto-pro-code-review/references/ir.md) / [codegen-backend.md](../../pypto-pro-code-review/references/codegen-backend.md) |
| MOD-11 及新增测试 | [test.md](../../pypto-pro-code-review/references/test.md) |

## 一、减少架构腐化（职责边界与单一事实来源）

1. **职责与源头修复（`PRO-MODULE-001`）**：单 op 参数解释/后端约束/指令生成归该 op；公共 parser/codegen 仅管通用遍历/命名/类型转换/上下文；元数据缺失或失真必须追到最早失真源头修，禁下游建旁表/补丁兜底；编排层传特性元数据不拆下层策略。
2. **基础 IR 与类型一致（`PRO-IR-001~003` / `PRO-TUPLE-001`）**：优先复用现有 IR 与 `ir.Call`；新字段必登 `GetFieldDescriptors` 并核对 `Type`/`Var`/`MemRef`/`io_text` 手写分支（`PR !8163` 移除 `printer.cpp`）；`StructType` 核名称、外部标志与有序字段，和 `TupleType` 隔离，前端值元组经 `TupleTypeRegistry.types_equal()` 查 `debugInfo`；kernel 整型标量默认 `INT64`（超域用 `UINT64`），不因值小改 `UINT32`。
3. **枚举单一定义（`PRO-ENUM-001`）**：跨语言枚举仅在 `framework/include/ir/op_attr_types.h` 定义并绑定导入（复用 `PYPTO_DECLARE_ENUM`/`EnumToString`），禁双侧维护或裸整数重建；非连续值须有位运算/mask/ABI 依据。
4. **Pass 体系（`PRO-PASS-001~002`）**：通用分析/变换接入 `framework/src/interface/ir/transforms/`（`CreateProgramPass`/`CreateFunctionPass`/`PassImpl`）统一编排，禁藏入 `CCECodegen`；分析阶段完成跨分支/回边传播，查询读稳定结果不暗中递归补算。
5. **op 注册、pipe 与解包（`PRO-CODEGEN-001~003`）**：全 op 走 `OpRegistry`（带属性显式 `.set_attr<T>`）+ `f_deduce_type`（无返推 `NoneType`），Pass/backend 构造一律 `OpRegistry::GetInstance().Create(...)`（禁 `std::make_shared<Call>`）；直入 CCE 的 op 补齐 `REGISTER_BACKEND_OP`（含 `backend_cce_local_ops.cpp` 中的 `local.alloc` 与 `ptr.*`）；pipe 按真实硬件指令标，不凭域复制；消费原生 Tile 统一经 `cce::GetOperandAsCode(codegen, expr)` 解包（禁手拼 `.data()`/`.tile`），对象赋值/控制流保包装值语义。调用方需要从 Tile 取指针时先解包，VF 内已是指针 ABI 时不再解包。方法见下节。
6. **编译/运行/交付对齐（`PRO-RUNTIME-001~002` / `PRO-TARGET-001` / `PRO-API-001`）**：JIT/AOT 共享编译逻辑落公共流程（`_codegen`），`kernel.cpp`/`call_kernel.cpp`/cflag 职责分离；隔离编译期身份（实例选项与 `static_signature`/`dtype_hash`/`tilingkey_packed` 变体键）与运行期资源（`device`/`stream`/核数/SK 逻辑号）；公开 op 跨文档、原型、parser、IR、backend、binding、`.pyi` 对齐；面向 C++ 符号的名称（`@pl.jit(name=...)`、`pl.struct` 名/字段）经 `language/_cpp_keywords.py:CPP_KEYWORDS` 拦关键字；Cube/Vector/Aicpu 均有实现或显式拒。

### 新增或修改 backend op 时的核对方法

- 从一条受支持的 DSL 调用提取完整参数，追到 `REGISTER_OP`、`f_deduce_type`、调用点、`REGISTER_BACKEND_OP` 与最终指令重载。区分写出参、表达式结果和传入的原生 Tile。以 `pl.div` 为例，分别追 Tile 与标量重载、`algo` 省略和显式选择、`GetAlgoCCE` 生成的模板实参。需要核对指令约束时记录实际依赖版本与目标。
- 逐项检查 dtype、布局、静动态维、空间、对齐、读写方向及 pipe，记录哪一层保证条件、哪里能提前拒绝。合法对照要走通生成路径，负例一次只破坏一个条件。`insert_sync` 必须收到编译目标，尤其是 `5101` 的 Mat→Vec。核对新增访存在自动流水和 Sanitizer 的实际覆盖。
- 改类型时从源头查 `TensorType` 默认 stride、`MutexTileType` 的零 mutex 情形和引用的内存空间。分别跟踪赋值、tuple、控制流、内联与 VF ABI。涉及 UCG-C++ 时独立核对 checker 与 emitter。
- 改 launch 时先判定普通 SIMD 原生绑定、独立 SIMT 或 AICPU，再核对缓存命中、临时 Tiling、设备与 stream、异常 dump 和图捕获。设备源码导出与 `DeviceKernel` 另查各自的参数限制。

## 二、减少冗余代码（复用与克制）

1. **最小改动（`PRO-SIMPLE-001`）**：每处新增分支/hook/字段/helper/binding 必有真实生产消费者；不做无关重构或"风格对称"扩散。
2. **校验复用与解析（`PRO-ERROR-001` / `PRO-DSL-003~004`）**：先查 `python/pypto_pro/ir/_utils.py` 复用 `require_*`（确缺再提炼公共原语，不搬单 op 业务校验）；动态用 `require_int`、常量用 `require_const_int`、枚举用 `require_enum`；不重复上游已保证条件（谓词不同先辨缺口再删）。普通 op 走 `@op_impl`（含 `TileType`/`Img2ColConfig`/`pl.array`/`pl.copy`/`pl.simt.atomic_add`）；仅求值会丢所需语法时用 `@op_impl_ast`（当前仅 `const`、`make_tuple`、`struct`、`struct_array`，后两者并验字面量；`pl.Tensor[...]` 走 `_type_resolver.py`），禁以"需常量"绕过统一解析。
3. **表示精简与 Pass 复用（`PRO-DATA-001` / `PRO-DSL-005` / `PRO-PASS-003` / `PRO-CODEGEN-003`）**：IR 类型/运行时值已承载的事实不建旁表/冗余 wrapper/全局反查；复用 `IRVisitor`/`IRMutator` 基类遍历与元数据保留，迁移完成即清废弃旧表示分支。

## 三、高可读性（显式契约）

1. **显式签名（`PRO-DSL-006`）**：`@op_impl` 对照声明显式列固定业务参数名、顺序与默认值，禁 `*args`/`**kwargs` 再 `pop`（真变长如 `printf` 除外）。
2. **基于 IR Type 与边界分层（`PRO-DSL-001~002` / `PRO-DSL-007`）**：按解析后 IR `type` 判断，不猜 AST 形态/变量名；分离调用表达式边界与函数实例化边界，新模式按「caller 域 × callee 模式 × 入口/内部角色」派发。
3. **命名与诊断（`PRO-FUNCTION-001` / `PRO-ERROR-001` / `PRO-VALIDATE-001`）**：谓词/查询名与实际覆盖域一致，无冗余开关组合，不把合法 0 当关闭哨兵；严格区分 `_errors.py` 用户错与 `*Inner` 内部错，消息含期望/实际值与 `Span`（留跨语言首行错误码）；验证结论与实际执行层级匹配并列缺口。

## 四、开发顺序与提交前自检

仅实现分析单标「涉及」的模块（支路从对应入口起，生产者→消费者核验）；主干多层按序：**① MOD-02/03（声明与 IR）→ ② MOD-04（Pass 适配）→ ③ MOD-05（目标分离/合并与适用的 codegen）→ ④ 新增或修改校验时同步登记用例行 → ⑤ 回写分析单「说明」实现位置与验证结果**（避免先写 codegen/用例后返工）。

提交前逐项核对：涉及项均有实现或复用依据；每项新增或修改的校验至少有一条异常用例，新增校验不重复上游。新 IR 字段登 `GetFieldDescriptors` 且 Pass 透传 `attrs_`/`funcType_`/`span_`；枚举单一定义、op 注册与解包合规、`@op_impl` 显式参数、目标架构、JIT/AOT 与导出路径按适用范围对齐；错误类/消息/`Span` 合规；golden diff 已人工审阅、验证缺口已列明。
