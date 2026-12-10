# 前端表达与参数契约

## 前端三层校验与 Host Launch 边界

Pro 前端在四个时机执行校验，核心原则是**把每条校验放在最早能判断清楚且该由其负责的那一层，不跨层重复校验，也绝不放行非法输入指望后端兜底**：

| 层 | 入口 | 何时运行 | 能判什么 | 不能判什么 |
|---|---|---|---|---|
| 第一道：声明门（形参） | `check_declared_params` | 参数求值前，只看 `ast.Call` | 参数名拼错、必选缺失、重复传参、位置/关键字错用、非法 `*args`/`**kwargs` 解包 | 参数算出来的实际值 |
| 第二道：声明门（类型） | `check_declared_types` | 普通 `@op_impl` 参数求值后自动运行（`@op_impl_ast` 须由 handler 显式调用） | 值的角色跟注解是否匹配（按注解字面名查 `_LEAF_TYPES` / `_CLASS_ALIASES`） | 具体业务规则（dtype 白名单、shape、对齐、拒 `bool` 当 `int`） |
| 第三层：op builder | `ir/op/*.py` 的 `@op_impl` / `@op_impl_ast` | 构造 IR 时 | dtype、数值范围、对齐、memory space、作用域、跨参数组合 | 运行期才可知的动态值 |
| 第四层：Host launch | `runtime/jit.py`、`runtime/entry_params.py` | 每次调用启动前 | Tensor 与 stream 同卡、AICPU Tensor 连续性、核数预算、`block_dim=0` 拦截（无编译期 `span`，报错须带参数名与 arg 索引） | kernel 内部指令逻辑 |

三条硬规则与三条分发路径：

1. 通过 `_call_parser.py` 分发的公开 op/构造器接口（`@op_impl` / `@op_impl_ast`）**必须**在 `language/_api.py`（或 `_vf_api.py` / `_simt_api.py` / `_system_api.py` / `distribute.py`）用 `@_api_decl` 声明，否则声明门不触发（纯类型注解语法如 `pl.Tensor[...]` 走专用 `_type_resolver.py`）。分析参数校验责任时须分清实际走哪条分发路径：
   - **普通 `@op_impl`（`_dispatch_op`）**：自动依次运行 `_check_declared_params` → 表达式求值 → `_check_declared_types` → op builder。
   - **原始 AST `@op_impl_ast`（`_dispatch_ast_op`）**：**只自动运行 `_check_declared_params`**，然后把原始 `ast.Call` 交给 handler；类型门**不会**自动执行（仅 `TileType`/`Img2ColConfig`/`const` 等在 handler 内显式调用 `self._check_declared_types(...)`，其余如 `make_tuple`/`struct`/`dist.*` 由 handler 自行校验）。
   - **专用语法 parser**：如 `pl.Tensor[...]` 类型注解走 `_type_resolver.py`，不经 `_call_parser.py`。
2. 类型门按注解的**字面书写形式**识别角色（因为 `Tile`/`Tensor`/`Scalar` 运行时均为 `Any`），仅在无注解、`Any`/`object` 或未注册别名时跳过类型角色检查；且按 Python 习惯把 `bool` 当作 `int`，拒绝 `bool` 须在 builder 用 `require_int` / `require_const_int`。
3. 严禁声明后无消费者（静默忽略）的冗余参数（`PR !6756`）；`@op_impl` 显式声明全部固定业务参数，不藏进 `**kwargs` 再 `pop`。

## 九类参数校验逐项核对

| # | 校验维度 | 核心核对点与典型陷阱 |
|---|---|---|
| ① | 必选与默认值 | 必选/可选与声明一致；区分省略 / `None` / `0` / 空序列；内部哨兵（如 `kAutoBlockDim=0`）与用户显式 `0` 隔离；禁 `*args`/`**kwargs` 解包 |
| ② | 参数类型 | 拒绝 `bool` 与像整数的 `float`（`1.0`/`2.0`）混入整数；纯布尔开关（如 `auto_mutex`）拒非 `bool`，三态可选布尔（如 `debug_line_info`）接受 `None`/`True`/`False` 并拒其他类型（`TypeError`）；枚举拒裸整数；分清常量与动态 `Expr`；`pl.struct("Name", field=val)` 结构体名与字段名禁 C++ 关键字（`language/parser/_struct_parser.py:_CPP_KEYWORDS`），字段仅支持标量或 1D 标量数组、成员赋值须校验字段存在性与类型一致；`pl.array(size, /, *, dtype=...)` 为 1D 编译期正整数常量长度且仅支持标量 dtype |
| ③ | dtype | 白名单与低比特拒绝（如 `pl.min`/`max`/`astype`/`pl.array` 拒 FP4/FP8 存储类型）；跨操作数一致；字面量查可表示性 vs 运行期标量要求精确匹配（`require_scalar_with_dtype`）；arch/pto-isa 支持核验 |
| ④ | 数值范围 | 开闭边界（`L-1/L/U/U+1`）；Tile `pl.shl`/`pl.shr` 的 INT8 常量移位量限 `[0,7]`；VF `vf.shift_right` 的寄存器移位量大于位宽时按契约检查输出（如 INT8 的 `-2` 右移 9 位得 `-1`）；**窄化截断前**用 `ir/_limits.py` 校验；静态下标越界（`OutOfRange`）；静态除零；核数预算上限；离散合法集合（如 `fractal` 仅 `512/1024/32`） |
| ⑤ | 形状与维度 | 参数个数超限；序列长度/轴唯一性/轴范围**三项独立校验**；rank 不支持与 0/负维；`valid_shape` 维数、物理容量与静态锁定不可再动态改；MX scale 末轴为常量 2 且偏移为 0；多操作数形状匹配 |
| ⑥ | 布局与分形 | 先按 MemorySpace 推导默认布局，再查分形对齐（普通 512B / Acc 1024B / MX scale 32B）。GM NZ 仅支持最后两维，ND/DN 跨步须按 32B 对齐，AICPU 要求连续 Tensor。从 ND Tensor 用 `load_tile` 搬入 3510 Vec FP32 Tile 时，单列 `[32, 1]` 省略 layout 或显式 `pl.DN` 均可用升序 `order=[0, 1]`，显式 `pl.ND` 会报 `InvalidFormat`。多列 `[32, 32]` 显式 DN 则要求降序 `order=[1, 0]`。 |
| ⑦ | 单位与地址对齐 | 分清三个入口：① **GM Tensor** 位于 `MemorySpace.DDR`，**公开 `TileType` / `make_tile` 分配显式拒绝 `DDR`**（报 `NotSupported`）；② **9 类片上空间字节对齐**（`Vec`/`Mat`/`ScaleLeft`/`ScaleRight` 32B，其中 `ScaleLeft`/`ScaleRight` 另须等于配套 `L0A`/`L0B` 地址 `>> 4`；`Acc`/`Bias` 64B；`Scaling` 128B；`Left`/`Right` 512B）；③ 仅底层 `_validate_tile_addr_alignment` helper 对 `DDR` 早退。另核对低位宽元素对齐 `c0 = 256/bit`、L1 分形切片对齐、`pl.ssbuf_load`/`pl.ssbuf_store` 后端按 `sizeof(T) / sizeof(uint32_t)` 逐 word 搬运（非 4B 倍数会静默截断尾字节，当前无报错拦截）、块号 `tile_offsets` vs 元素偏移 `offsets`、动态 offset 静态不误报 |
| ⑧ | 参数间组合 | 枚举组合（`PipeType.S` 仅配 `INTRA_BLOCK`/`UNICAST_BLOCK`；`pl.move` 中 `DualModeSplitM`/`DualModeSplitN` 与 `relu_pre_mode` 互斥，`PR !8135`）；与 `@pl.jit`/交付模式互斥（`auto_mutex=False` 禁传 `mutex_ids`；`debug_line_info` 在 JIT 下 `None`/`True` 开启、`False` 关闭，离线二进制交付默认 `None` 关闭且拒绝显式 `True`，`PR !8003`）；`relu_pre_mode` 限 `Acc` 源；区间联合越界（`offset + extent`） |
| ⑨ | 跨语言数值表示 | 动态维全链路 `int64` / `ctypes.c_int64`；超 IR 存储带 `[INT64_MIN, UINT64_MAX]` 拒绝；`uint64` 大值走 `from_storage_int`；Python 与 C++ 负数整除/取模语义对齐；防常量提前转浮点丢精度（`>2^24` / `>2^53`） |

## 常量参数、动态参数与 Sanitizer 校验可行性边界

原则：**编译期能静态判断的放编译期校验；仅运行期可知的动态参数，按是否进入 Host ABI 或已接入 Sanitizer 明确归属，未覆盖项如实登记，禁止把默认关闭的 Sanitizer 当作参数契约替身。**

| 信息类型 | 校验落点 | 说明与边界 |
|---|---|---|
| 静态常量/结构/类型/对齐/作用域 | 编译期前端（`@op_impl` 自动走两道声明门；`@op_impl_ast` 自动走形参门 + handler 显式调类型门或自检；专用语法走 `_type_resolver`/`_struct_parser`；随后走 `validate_target_ops`） | 默认必跑，零运行期开销，报错带用户源码 `Span` |
| Host 启动参数（Tensor 设备/连续性/`block_dim`/stream） | Host launch 边界（`runtime/jit.py` / `entry_params.py`） | AICore 与 AICPU 均校验 Tensor 和 stream 同卡。AICPU 还要求 Tensor 连续，Ptr 只传地址，由 kernel 解释布局。AICore Host 当前会提交同卡非连续 Tensor，设备端能否正确读取取决于 kernel 的 stride 契约。对参数拒绝用例断言报错含参数名、索引且未提交 |
| 动态访存越界/动态切片对齐/片上地址重叠 | 可选 Sanitizer（`sanitizer_pass.cpp` + `sanitizer_layout.h` + `sanitizer_replay.py`） | **仅在显式开启且 AICore 已实现对应检测时生效**（AICPU 不支持；`ConvTile` GM 与源 move 边界暂跳过，`PR !8135`）；日志格式严守尾部追加兼容 |
| 无 Host 检查且 Sanitizer 未覆盖的动态值 | 不校验（明确记录缺口） | 不在文档或分析单谎称已拦截，也不把会挂死硬件的非法动态输入塞进普通 ST |

## 错误类选择与诊断契约

对照 `python/pypto_pro/_errors.py` 严格区分**用户输入错误**与**框架内部错误（`*Inner`）**：

| 情况 | 错误类 |
|---|---|
| 值或操作数类型不对 | `InvalidType` |
| 参数个数、位置/关键字用法、取值不在允许集合 | `InvalidArgument` |
| 语法、特性、平台/arch 组合不支持 | `NotSupported` |
| 该操作在此上下文、顺序或配置组合下不合法 | `InvalidOperation` |
| 形状、秩、维度或轴序不匹配 | `InvalidShape` |
| 值本身不可接受（非形状类，如对齐/移位量/步长） | `InvalidVal` |
| 索引、下标或容量越界 | `OutOfRange` |
| ND/NZ/DN 数据格式约束被违反 | `InvalidFormat` |
| Tile 自身参数（片上地址、大小、对齐）非法 | `InvalidTile` |
| 编译期拿不到必需的静态 shape | `DynamicShapeUnsupported` |
| 分支单侧赋值未定义读取 | `NameNotFound` |
| 内部不变量破坏（非用户错） | `CommonInner` / `PassInner` / `CodegenInner` |

报错必须携带用户源码 `Span`、同时给出**期望值与实际值**；跨语言错误保留首行 `ErrCode: Fxxxxx!` 格式供 `error_class_of_spec_message` 还原。

## 返回值、函数机制与兼容性

- **各执行模式的返回契约与函数机制**：
  - **AICore `@pl.jit` 顶层 kernel**：void ABI，仅支持裸 `return` 或 `return None`。
  - **AICPU `@pl.jit(mode="aicpu_kernel")`**：`uint32_t` 状态码 ABI——裸 `return` 表示 `KERNEL_STATUS_OK (0)`，`return <int>`（如 `return 1` 表示 `KERNEL_STATUS_PARAM_INVALID`）上报错误状态（非整型报 `InvalidVal`），非零状态在 Host 同步时暴露。
  - **普通 Python `def` 辅助函数**：解析期**原地内联展开**（不生成独立设备函数、不切域）。
  - **`@pl.vector_function`**（`simd` / `simd_tile` / `simt`）：生成独立设备函数，其中 `SimtVF` 须 void 返回、`SimtCallee` 仅允许 `None` 或单标量。
- **数据对象关注点**：`Tensor`（shape policy `DYNAMIC`/`STATIC`/`StaticTail`、stride 连续性、ListTensor 描述符）、`Tile`（物理地址/分形/对齐/原地写语义、`valid_shape` 静态锁定）、`Scalar`（kernel 默认 `INT64`，SSA 表达）、`Ptr`（独立于 Tensor 连续性约束）、**`pl.struct` / `pl.array`**（函数式具名结构体 `struct.create`/`struct.set`、1D 标量数组 `pl.array(N, /, *, dtype=...)` 赋名别名同一存储）、**值 `Tuple`**（`TupleType` + `debugInfo` 语义类别）。
- **兼容性**：新增可选参数不改变既有调用默认语义；默认值变化须同步文档与 release note；新增或变更打印/IR 文本须同步更新 golden。

## 参数表填写要点

独立约束分别编号为 `PC-*`（常量） / `PD-*`（动态），禁止把多个约束揉进同一行掩盖测试覆盖。具体填写：`类型校验` 写 `ir/_utils.py` 原语名，`取值范围` 写 `_limits.py` 或硬件边界来源，`对齐` 写明确单位（字节或 `c0` 元素），`校验方式` 写阶段 + 函数/检测类型 + 错误类 + 启用条件。
