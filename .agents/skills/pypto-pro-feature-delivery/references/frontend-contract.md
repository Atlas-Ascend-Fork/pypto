# 前端表达与参数契约

## 前端三层校验与 Host Launch 边界

原则：**在最早可判且归属该层的位置校验，不跨层重复，不放行非法输入指望后端兜底。**

| 层 | 入口 | 时机 | 负责 | 不负责 |
|---|---|---|---|---|
| 1. 声明门（形参） | `check_declared_params` | 求值前，看 `ast.Call` | 拼错、缺必选、重复传参、位置/关键字错用、非法 `*args`/`**kwargs` | 参数求值结果 |
| 2. 声明门（类型） | `check_declared_types` | 普通 `@op_impl` 求值后自动跑（`@op_impl_ast` 须 handler 显式调） | 字面注解角色匹配（`_LEAF_TYPES`/`_CLASS_ALIASES`） | dtype 白名单、shape、对齐、拒 `bool` 当 `int` |
| 3. op builder | `ir/op/*.py` | 构造 IR 时 | dtype、范围、对齐、memory space、作用域、跨参数组合 | 运行期动态值 |
| 4. Host launch | `runtime/jit.py`、`entry_params.py` | 启动前 | Tensor 与 stream 同卡、AICPU 连续性、核数预算、`block_dim=0`（无编译期 `span`，须带参数名与 arg 索引） | kernel 内部指令 |

分发与声明硬规则：
1. `_call_parser.py` 分发的公开 op/构造器**必须**在 `language/{_api,_vf_api,_simt_api,_system_api,distribute}.py` 用 `@_api_decl` 声明：
   - **普通 `@op_impl`（`_dispatch_op`）**：自动依次走 `_check_declared_params` → 求值 → `_check_declared_types` → builder。`TileType`、`Img2ColConfig`、`dist.barrier`、`simt.atomic_add` 均走此路；测试缺参、类型错与值域错的优先级及 span。
   - **原始 AST `@op_impl_ast`（`_dispatch_ast_op`）**：仅自动走 `_check_declared_params`；`scalar_ops.py` 的 `const` 显式调 `_check_declared_types`；`_struct_parser.py` 的 `make_tuple`/`struct`/`struct_array` 自检（后两者先验数组大小/结构体名字面量再解析用户字段）。
   - **专用语法**：`pl.Tensor[...]` 走 `_type_resolver.py`。
2. 类型门按注解**字面名**识别（`Tile`/`Tensor`/`Scalar` 运行期均为 `Any`），无注解/`Any`/`object`/未注册别名跳过；Python 把 `bool` 当 `int`，拒 `bool` 须用 `require_int`/`require_const_int`。
3. 禁无消费者冗余参数（`PR !6756`）；`@op_impl` 显式列固定业务参数，禁藏 `**kwargs` 再 `pop`。
4. **构造器常量边界**：`tile_ops.py` 的 `TileType` 要求 `shape` 与显式 `valid_shape` 为编译期整数序列；`memory_ops.py` 的 `Img2ColConfig` 要求 `kernel`(1–255)、`stride`(1–63)、`dilation`(1–63) 各两项常量整数，显式 `pad_value` 为常量整数，`padding` 恰四项（常量检 0–255、动态整数仅检类型）；分测折叠整数、`bool`、浮点、长度错、相邻越界与运行期整数。
5. **新增公开别名**：沿声明、分发、builder、op 注册核对原/新名，保留 span、位置与关键字；复用原指令时比对两路径 IR 与生成代码（注意 `reg_ops.py` 普通 VF builder 将注册名传 `create_op_call`，只改声明或列表不能保证复用原 op）。

## 九类参数校验核对点

| # | 维度 | 核心核对点与陷阱 |
|---|---|---|
| ① | 必选与默认值 | 区分省略/`None`/`0`/空序列；隔离内部哨兵（`kAutoBlockDim=0`）与显式 `0`；禁 `*args`/`**kwargs` 解包 |
| ② | 参数类型 | 拒 `bool`/像整数的 `float`(`1.0`/`2.0`) 混入 `int`；纯布尔开关（`auto_mutex`）拒非 `bool`，三态布尔（`debug_line_info`）接 `None`/`True`/`False` 拒其他（`TypeError`）；枚举拒裸整数；分清常量与动态 `Expr`；`pl.struct` 名称/字段禁 `_struct_parser.py:_CPP_KEYWORDS`、成员限标量/1D 标量数组、赋值验字段存在与类型；`pl.array(size, /, *, dtype=...)` 限 1D 编译期正整数常量与标量 dtype |
| ③ | dtype | 白名单与低比特拒绝（`pl.min`/`max`/`astype`/`pl.array` 拒 FP4/FP8 存储类型）；跨操作数一致；字面量查可表示性 vs 运行期标量精确匹配（`require_scalar_with_dtype`）；核对 arch/pto-isa |
| ④ | 数值范围 | 开闭边界（`L-1/L/U/U+1`）；Tile `pl.shl`/`pl.shr` INT8 常量移位限 `[0,7]`，VF `vf.shift_right` 寄存器超位宽按契约查输出（INT8 `-2 >> 9 == -1`）；**窄化截断前**用 `ir/_limits.py` 验界；静态越界 `OutOfRange`；静态除零；核数上限；离散合法集（`fractal` 仅 `512/1024/32`） |
| ⑤ | 形状与维度 | 参数超限；序列长度/轴唯一性/轴范围**三项独立校验**；不支持 rank 与 0/负维；`valid_shape` 维数/容量与静态锁定不可动态改；MX scale 末轴常量 2 且偏移 0；多操作数形状匹配 |
| ⑥ | 布局与分形 | 先按 MemorySpace 推默认布局再查分形（普通 512B / Acc 1024B / MX scale 32B）；GM NZ 仅映最后两维；ND/DN 跨步 32B 对齐；AICPU 需连续 Tensor；3510 ND Tensor → Vec FP32 `load_tile`：单列 `[32,1]` 省略 layout 或显式 `pl.DN` 均可升序 `order=[0,1]`，显式 `pl.ND` 报 `InvalidFormat`；多列 `[32,32]` DN 须降序 `order=[1,0]` |
| ⑦ | 单位与地址对齐 | 三入口区分：① GM Tensor 归 `DDR`，**公开 `TileType`/`make_tile` 显式拒 `DDR`**（`NotSupported`）；② 9 类片上字节对齐：`Vec`/`Mat`/`ScaleLeft`/`ScaleRight` 32B（后两者另须等于配套 `L0A`/`L0B` 地址 `>> 4`）、`Acc`/`Bias` 64B、`Scaling` 128B、`Left`/`Right` 512B；③ 仅底层 `_validate_tile_addr_alignment` 对 `DDR` 早退。另核 `c0=256/bit`、L1 分形切片对齐、`pl.ssbuf_load`/`pl.ssbuf_store` 按 `sizeof(T)/4` 搬运（非 4B 倍数静默截断，见 `language/_api.py` 和 `python/tests/ut/pypto_pro/codegen/test_ssbuf_copy.py`）、块号 `tile_offsets` vs 元素 `offsets`、动态 offset 不误报 |
| ⑧ | 参数间组合 | `PipeType.S` 仅配 `INTRA_BLOCK`/`UNICAST_BLOCK`；`pl.move` 中 `DualModeSplitM`/`DualModeSplitN` 与 `relu_pre_mode` 互斥（`PR !8135`）；`relu_pre_mode` 限 `Acc` 源；`auto_mutex=False` 禁传 `mutex_ids`；`debug_line_info` JIT `None`/`True` 开、`False` 关，离线默认 `None` 关且拒 `True`（`PR !8003`）；`offset+extent` 联合越界 |
| ⑨ | 跨语言表示 | 动态维全链路 `int64`/`ctypes.c_int64`；超 `[INT64_MIN, UINT64_MAX]` 拒；`uint64` 大值走 `from_storage_int`；负数整除/取模 Python/C++ 对齐；防常量提前转浮点丢精度（`>2^24`/`>2^53`） |

## 常量、动态与 Sanitizer 可行性边界

编译期可判的放前端；动态值按 Host ABI 或 Sanitizer 明确归属，未覆盖项如实登记，禁将默认关闭的 Sanitizer 冒充参数契约：
- **编译期前端**：静态常量/结构/类型/对齐/作用域（两道声明门 + builder + `validate_target_ops`），必跑、零开销、带 `Span`。
- **Host launch（`jit.py`/`entry_params.py`）**：AICore/AICPU 均验 Tensor 与 stream 同卡；AICPU 对非空 Tensor/Ptr 先查 NPU（`InvalidType`）再查同流设备（`InvalidArgument`），仅 Tensor 另查连续性（默认流只解析一次，显式流可异于当前卡，检查与提交复用同流）；AICore Host 提交同卡非连续 Tensor，读取取决于 stride 契约；拒绝用例须断言含参数名、索引且未提交。
- **可选 Sanitizer（`sanitizer_pass.cpp`/`sanitizer_layout.h`/`sanitizer_replay.py`）**：仅显式开启且 AICore 已实现项生效（AICPU 不支持，`ConvTile` 跳过未适配 GM/源 move 边界，`PR !8135`）；检测 ID 与语义字段按类尾部追加、行号固定末尾，区域计数与记录布局见 `ORTH-11`。
- **未覆盖动态值**：明确记缺口，不谎称已拦，不把挂死硬件输入塞普通 ST。

## 错误类、返回契约与填表要点

对照 `python/pypto_pro/_errors.py`（用户错 vs `*Inner` 内部错）：`InvalidType`（类型错）、`InvalidArgument`（个数/位置关键字/不在允许集）、`NotSupported`（语法/特性/arch 不支持）、`InvalidOperation`（上下文/顺序/配置组合非法）、`InvalidShape`（形状/秩/维/轴序）、`InvalidVal`（非形状值如对齐/移位/步长）、`OutOfRange`（索引/下标/容量越界）、`InvalidFormat`（ND/NZ/DN 违反）、`InvalidTile`（Tile 自身地址/大小/对齐非法）、`DynamicShapeUnsupported`（缺必需静态 shape）、`NameNotFound`（分支单侧未定义读）、`CommonInner`/`PassInner`/`CodegenInner`（内部不变量破坏）。报错须带 `Span` + **期望值与实际值**；跨语言保留首行 `ErrCode: Fxxxxx!` 供 `error_class_of_spec_message` 还原。

- **返回与兼容**：AICore `@pl.jit` void ABI（仅裸 `return`/`return None`）；AICPU `uint32_t` 状态码 ABI（裸 `return`=0，`return <int>` 上报 `KERNEL_STATUS`，非整型报 `InvalidVal`，Host 同步暴露）；普通 `def` 内联；`@pl.vector_function` 中 `SimtVF` void、`SimtCallee` 仅 `None`/单标量。数据对象关注 `Tensor`/`Tile`/`Scalar`(默认 `INT64`)/`Ptr`/`pl.struct`/`pl.array`/`Tuple`(`debugInfo`)；新增可选参数不改旧默认。默认值变化同步文档与发布说明（release note），打印或 IR 文本变化同步 golden。
- **参数表填法**：独立约束分编 `PC-*`/`PD-*`；`类型校验` 写 `ir/_utils.py` 原语，`取值范围` 写 `_limits.py`/硬件边界，`对齐` 写单位（字节或 `c0`），`校验方式` 写阶段+函数/检测类型+错误类+启用条件。
