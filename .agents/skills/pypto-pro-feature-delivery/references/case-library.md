# 校验场景库（PyPTO Pro）

归纳自本仓 PyPTO Pro 真实改动，供阶段 7 逐组对照补漏及同族接口契约推广（先核执行模式、dtype、MemorySpace 与语义前提）。

| 组 / 场景 | 必查校验点 | 证据 |
|---|---|---|
| **A. dtype 与位宽** | | |
| 白名单与跨操作数/标量匹配 | 逐操作数白名单报 `InvalidType`；整数 Tile 拒 `ConstFloat(1.0)`；字面量查可表示性 vs 动态标量精确匹配 | `require_dtype_in`/`require_dtypes_match`/`require_scalar_with_dtype`（`ir/_utils.py`）、`72695091d`（`!7626`）、`a124faa36`（`!7496`） |
| 低比特 / 归约轴 / datatype 特化 | `pl.min`/`max`/`astype`/`pl.array` 拒不支持低比特；归约轴 `dim=0/1` 白名单不同报 `NotSupported`；datatype schema 参数匹配/冲突/目录隔离 | `bf6bad737`（`!7181`）、`c01cbeb65`（`!7763`）、`6a652e733`（`!6412`）、`_validate_datatype_schema`（`runtime/jit.py`） |
| **B. 形状、秩与聚合类型** | | |
| 维度 / 个数 / `order` | 公开 `pl.TileType` 物理 `shape` 为编译期正整数（动态报 `InvalidType`，内部 `_validate_tile_*` 遇符号维跳过）；`pl.range` 仅收 1–3 个位置参数，零参、超过三个或传关键字参数报 `InvalidArgument`。`order` 长度/唯一/范围及 rank-1 分别拒 | `06b3b7243`（`!5979`）、`ir/op/tile_ops.py`、`93f44514a`（`!6462`）、`d8c01b005`（`!6578`） |
| `pl.fillpad` 多操作数 | Vec 要求源有效行数 ≤ 目标有效行数。NORMAL/INPLACE 要求物理形状相等，EXPAND 要求目标各维不小于源，违反上述形状约束报 `InvalidShape`。INPLACE 地址不同报 `InvalidOperation`。Mat 仅支持 NORMAL，源和目标类型不一致报 `InvalidType` | `ir/op/memory_ops.py`、`9685e5aeb`（`!7470`） |
| `valid_shape` / MX scale / 聚合 | 显式 `valid_shape` 同秩编译期常量（正整≤物理尺寸或 `-1`），含静态维调 `set_validshape` 报 `InvalidOperation`；MX scale 末轴常量 2 且偏移 0；`pl.array` 多维正整常量/标量或声明类/静越界 `OutOfRange`；函数式 `pl.struct` 限标量或一维同型标量数组，声明类可嵌套 | `2e6c4bb3e`（`!7545`）、`9b7bdfee7`（`!7393`）、`c01cbeb65`（`!7763`）、`2d1734b71`（`!6564`） |
| **C. layout 与分形** | | |
| 默认布局/分形/单列/GM NZ/Tensor layout | 先 `_apply_default_layout` 再 `_validate_tile_layout_alignments`（512B/Acc 1024B/MX 32B）；ND→单列 Vec `load_tile` 省略或 DN 允升序 `order`、ND 拒，多列 DN 需降序；GM `NZ` 仅映最后两维；Tensor 通用 `ND`/`NZ`(rank≥2)、卷积 `NCHW`(4)/`NCDHW`(5)，拒 `DN` 及错 rank | `06b3b7243`（`!5979`）、`a7de4de1b`（`!7076`）、`852afc477`（`!5660`）、`language/parser/_type_resolver.py`、`test_conv_store.py` |
| **D. 参数类型与绑定** | | |
| 声明门 / 开关 / 枚举容器 | 拼错/缺必选/重复/位置关键字/`*args`/`**kwargs` 拦截；禁无消费者参数；`bool`/`float` 入 `int` 逐元素拒，`auto_mutex` 拒非 `bool`；`require_enum` 拒整数、`require_list` 分 IR tuple 与 Python 容器 | `709ebbd36`（`!6693`）、`_argument_checker.py`、`94bd504ea`（`!6756`）、`2302bb518`（`!6384`）、`fa9f650b4`（`!6379`）、`python/pypto_pro/ir/_utils.py` |
| **E. 取值范围与跨语言** | | |
| 窄化 / shift / 除零 / `int64` / `block_dim` | `NumericLimits`/`fits`/`fits_storage_int` 拦超界与 `2**64`；Tile `pl.shl`/`shr` 常量移位 `[0, bits-1]` 越界报 `InvalidVal`（VF `vf.shift_right` `reg_tensor` 超位宽有定义输出，勿误泛化）；静态除零拦，负数 `//`/`%` 双路对齐 Python floor division；动态维全链路 `int64`；显式 `kernel[0]` 与超核预算拒（隔离 `kAutoBlockDim=0`） | `python/pypto_pro/ir/_limits.py`、`a124faa36`（`!7496`）、`ir/op/elementwise_ops.py`、`docs/zh/api/pro_api/SIMD-API/Reg-API/logical_computation/shift_right.md`、`5866c9b6f`（`!6100`）、`7b835c49b`（`!6485`）、`859743bb4`（`!6328`） |
| **F. 地址对齐、偏移与别名** | | |
| 片上对齐 / `c0` / L1 切片 / 别名 / dist & SSBUF | 9 类片上字节对齐，公开 `TileType` 拒 `DDR`（`NotSupported`），仅 `_validate_tile_addr_alignment` 早退；`c0=256/bit` 元素对齐、动态 offset 不误报；L1 分形切片静态前端拦/动态交 sanitizer；MX `scale_addr == data_addr >> 4`、`reinterpret` footprint、地址包含与 `TileGroup` 多列 `mutex_ids`；dist buffer 64B 对齐；`pl.ssbuf_load`/`pl.ssbuf_store` 验记录大小为 4B 倍数且对齐至少 4B 的静态断言 | `0e7e64fa2`（`!7467`）、`25fa34412`（`!6963`）、`3ae207435`（`!7444`）、`10542ffd1`（`!6868`）、`04a88a364`、`4c30b6b53`（`!7178`）、`ir/op/dist_ops.py`、`backend_cce_block_out_ops.cpp` |
| **G. 作用域与组合互斥** | | |
| 落核 / 同步后处理交付 / pipeline / Callee | 分离核 `validate_target_ops` 按 `CoreMask` 拦错核（Cube 禁 VF），统一核核对合并顺序；`PipeType.S` 仅配 `INTRA_BLOCK`/`UNICAST_BLOCK`；`relu_pre_mode` 限 `Acc` 且与 `pl.move` `DualModeSplitM/N` 互斥；离线交付禁 `debug_line_info=True`；auto-pipeline 拒 SIMT、`auto_mutex=False` 禁 `mutex_ids`；`SimtCallee` 多路返回一致且限 `None`/单标量 | `validate_target_ops.cpp`、`369b991a2`（`!6905`）、`143109f82`（`!6651`）、`759f08d6c`（`!8135`）、`28f67eb8f`（`!8003`）、`02fd15418`（`!7653`）、`PR !6852` |
| **H. 设备与生命周期** | | |
| AICPU / `ListTensor` / SK / `exception_dump` | AICPU 校验与提交复用同一流，非空 Tensor/Ptr 均拒非 NPU 和跨卡，同卡非连续仅拒 Tensor。`make_list_tensor_desc` 验非空/维数/计数；`sk_cap`/`schedmode` 对齐；`exception_dump` 双 dtype 映射、`(kernel, device, stream)` 隔离、真实 `block_dim`、`AdxTensorInfo.format=ADX_FORMAT_ND` 与 `_launch_args.json` | `1501e9197`（`!7741`）、`runtime/list_tensor.py`、`c46eeda4b`、`34aa8fef2`（`!8098`） |
| **I. 精度与控制流** | | |
| 精度 / 同时赋值与合流 | `VFRoundMode`/`SaturateMode`/`±0` `signbit`/双侧 NaN 与 `isposinf`/`isneginf`/唯一坐标+哨兵；`a,b=b,a` 交换、内层 `for` 重绑、内联 `returned` 避让、三元单次求值、单侧 `set_validshape`、聚合合流保所选地址、值元组保 `debugInfo` | `test-design.md`、`test_simt_kernel_scalar.py`、`289942aa3`（`!6470`）、`dc0248141`（`!5403`）、`2d1734b71`（`!6564`） |
| **J. IR 闭环与诊断** | | |
| 反射 ABI / Sanitizer / 诊断行号 | `GetFieldDescriptors`、canonical `int64_t`+`AnyCastFromIR`、`TypePtr`、`StructType`/`Program::structTypes_` 往返、`HardwareInfo` 非平凡析构、全 `-2` 的 stride 清空后按布局归一化；`sanitizer_layout.h` 按类尾部追加、`ConvTile` 跳过不伤普通 Tile；`_errors.py` 类/期望实际/`Span`/首行错误码、`debug_line_info`+`compiler_diagnostics.py` 附 DSL 行 | `876377478`（`!7673`）、`d20bdd637`（`!7521`）、`553777617`（`!7612`）、`a63858706`（`!8209`）、`759f08d6c`（`!8135`）、`39bc4b432`（`!8124`）、`28f67eb8f`（`!8003`）、`test_diagnostic_contracts.py` |

## 当前实现的交叉回归

按业务选择下列场景。每项给出了可以区分新旧行为的观察点，历史提交仅用于追溯，判定以分析单基线为准。

| 场景 | 关键对照 | 源码或回归入口 |
|---|---|---|
| A / C / G 三种架构 | 3510 与 9201 分目标生成，5101 混合体单入口保持交错顺序。5101 测禁显式布局、禁用空间、Mat→Vec 的 FIX、Vec→Mat 的 MTE3。HF4/SCALE 在 9201 正向、其他目标走类型拒绝 | `3c64f4cb5`、`0d9bf777f`、`test_cce_l5101_auto_mutex.py`、`test_hif4_scale_load_tile.py` |
| A / I Tile 算法 | `algo` 省略、显式默认与高精度，`div` 的标量/Tile 和 `expand_div` 的行/列。整数结果一致，浮点选次正规数与临界舍入。融合转换单测 `satmode`，`gather` 索引形式禁 `offset`、8 位数据拒 32 位索引 | `24708a1b1`、`70bb95443`、`7410966cf`、`40cd88b8c`、`10e599d5f` |
| B / H / I 结构与指针 | `@pl.struct` 嵌套、外部声明无字段、`pl.Array` 注解与 `pl.array((2,3), type=...)`。分测别名、字段内容拷贝、`pl.copy`、不同根合流和循环逃逸。GM 形参验证连续性、容量、地址对齐和序列化往返 | `1d3de3b7c`、`61c8d7d44`、`604f1224b`、`test_struct_serde.py`、`test_struct_merge.py` |
| B / C / F Tensor 与卷积 | ND 默认步长、显式/动态步长、NZ、sub-byte 末轴 stride=1、`tensor_view` 保留来源步长。卷积 `load_extent` 区分传输量与有效区，测 FP32 img2col、反向输入/权重和通道尾块 | `58d52ed46`、`d976a6066`、`9face0046`、`952f19186` |
| F / G 搬运与跨核 GM | `pl.move` 元组等距与不等距，合并条数 1/2/255/256，逐项等价与插桩。`make_tensor_group` 基址与序列双路，非连续槽距、`depth` 矛盾、`preload=0`、事件 0/15/16、跨槽复用与末轮排空 | `e4805e903`、`cd3b180dd`、`95e25a248`、`test_move_many.py`、`test_gm_buffer.py` |
| G / H SIMT 与通信 | 3510/9201 的独立 SIMT 与 VF、实参与常量转换、UB_MEM 远端指针、Ptr 线性偏移与 Tensor 逐轴坐标。URMA 对照链接顺序、索引、队列容量、`nop`、提交和排空 | `a00162897`、`b849179ba`、`b53ad1566`、`46c0d6130`、`test_distribute_link_plan.py` |
| H 运行时缓存命中 | 普通 SIMD 原生入口与独立 SIMT/AICPU 分测。A→B→A 后换流、换同签名实参、临时 Tiling 设备和生存期、`local_copy/direct_read`，异常时不提交 | `2b66cae17`、`3dfaa9cf6`、`test_argument_conversion.py` |
| J 检测回放 | 独立 SIMT 拒绝开启，普通 SIMD 内的 SIMT VF 分测读写坐标和嵌套调用。正常结束对照故障/中断。检查初始化证据、已提交记录、截断与旧版布局升级，区分等待重试和读取失败。未完成执行不推断缺失的结束事件 | `78a0e6ab5`、`017dabe3e`、`test_sanitizer_replay.py`、`test_sanitizer_recovery_transport.py` |
| J 公共 IR 与独立 UCG | `InvalidExpr` 与 `NoneType` 分开测；浮点字面量保真，`StructType` 外部标志单字段异值，UCG 按 Program/Function/Stmt 入口查 checker 和 emitter | `9fe386114`、`79b480a5e`、`28a9593b3`、`test_unified_codegen_cpp.cpp` |

## 补充回归场景

- **局部存储**（`497b4c286`）：`local.alloc` 经 `field`/`index` 到 `MemRef` 保 `Local`，另验 `DDR` 旧文本（`python/tests/ut/pypto_pro/ir/test_storage_ops.py`）。
- **屏障**（`c862d407d`）：普通与 SK 多轮验证 peer 分摊及 leader 等待（`include/pypto_distribute.h`）。
- **VF 控制流与 mask**：`test_natural_while_header` 两轮尾块对照哨兵区分循环条件与分支 phi；`vf.update_mask` `post_update` 连续调用按位宽验余量（见 `test-design.md`）。

## 覆盖判定表

阶段 7 逐行核对，不适用写具体理由：

| 组 | 是否适用 | 对应用例 | 不适用理由 |
|---|---|---|---|
| A dtype 与位宽 |  |  |  |
| B 形状维度秩与聚合类型 |  |  |  |
| C layout 与分形 |  |  |  |
| D 参数类型与绑定 |  |  |  |
| E 取值范围与跨语言表示 |  |  |  |
| F 地址对齐偏移与别名 |  |  |  |
| G 作用域与组合互斥 |  |  |  |
| H 设备与生命周期 |  |  |  |
| I 精度与控制流 |  |  |  |
| J IR 闭环与诊断质量 |  |  |  |
