# 校验场景库（PyPTO Pro）

## 用法

本库从本仓 PyPTO Pro 真实参数校验与正确性改动归纳而成，全部条目均附 Pro 源码入口或 commit。
阶段 7 逐类对照补漏，并用于新增同族接口时的契约推广（先核对执行模式、dtype、MemorySpace 与语义前提，再决定是否复用）。

## A. dtype 与位宽

| 场景 | 校验点 | 证据 |
|---|---|---|
| dtype 不在允许集合 | 逐操作数核对白名单，报 `InvalidType` 并列支持项 | `require_dtype_in` / `require_dtypes_match`（`ir/_utils.py`） |
| 跨操作数与标量 dtype 不匹配 | 整数 Tile 拒绝 `ConstFloat`（`1.0`）；字面量查可表示性，运行期标量要求精确匹配 | `72695091d`（`!7626`）、`a124faa36`（`!7496`，`require_scalar_with_dtype`） |
| 低比特不支持 | `pl.min` / `pl.max` / `pl.astype` / `pl.array` 显式拒绝不支持的低比特存储类型 | `bf6bad737`（`!7181`）、`c01cbeb65`（`!7763`） |
| dtype 联动归约轴 / 模式 | 归约轴（`dim=0` vs `dim=1`）对 `src_dtype` 白名单不同，不满足报 `NotSupported` | `6a652e733`（`!6412`） |
| dtype 特化组合 | datatype schema 参数名匹配、变量名冲突与目录隔离 | `_validate_datatype_schema`（`runtime/jit.py`） |

## B. 形状、维度、秩与聚合类型

| 场景 | 校验点 | 证据 |
|---|---|---|
| 维度非法或不足 | 公开 DSL `pl.TileType` 的物理 `shape` 须符合布局的秩要求，各维为编译期正整数，动态维如 `shape=(x.shape[0], 64)` 报 `InvalidType`；仅内部 `_validate_tile_type_params`/`_validate_tile_layout_alignments` 对直接构造的符号维跳过静态校验不崩溃 | `06b3b7243`（`!5979`）、`ir/op/tile_ops.py` |
| 参数个数超限 | `pl.range(0, 10, 1, 2)` 显式拒绝并附用法提示 | `93f44514a`（`!6462`） |
| `order` 长度 / 唯一性 / 范围 | 2D 传 `[0]`/`[0,1,2]`/`[0,0]`/`[0,2]` 及 rank-1 显式传 `order` 分别拒绝 | `d8c01b005`（`!6578`） |
| `valid_shape` 维数与静态锁定 | 显式 `valid_shape` 是与物理 `shape` 同秩的编译期常量序列，每维为不超过物理尺寸的正整数或动态标记 `-1`。省略或全部填 `-1` 时可在运行期调用 `pl.set_validshape()`，含任一静态维时调用报 `InvalidOperation` | `2e6c4bb3e`（`!7545`） |
| MX scale 末轴约束 | 末轴物理 phase 轴须为常量 2 且偏移为 0 | `9b7bdfee7`（`!7393`） |
| `pl.array` 与 `pl.struct` 约束 | `pl.array(size, /, *, dtype=...)` 仅 1D 正整数常量长度、禁非标量及存储专用低比特、静态越界报 `OutOfRange`；`pl.struct("Name", field=val)` 拒 C++ 关键字（`_struct_parser.py:_CPP_KEYWORDS`）、校验字段存在性与类型，成员限标量或 1D 标量数组 | `c01cbeb65`（`!7763`）、`2d1734b71`（`!6564`） |
| 多操作数形状匹配 | `pl.fillpad` 等核对 `src` 与 `out` 形状关系报 `InvalidShape` | `9685e5aeb`（`!7470`） |

## C. layout 与分形

| 场景 | 校验点 | 证据 |
|---|---|---|
| 分形对齐与默认布局顺序 | 先 `_apply_default_layout` 再 `_validate_tile_layout_alignments`；普通 512B / Acc 1024B / MX scale 32B | `06b3b7243`（`!5979`） |
| 单列 Vec Tile 与搬运轴序 | ND Tensor 经 `load_tile` 搬入单列 Vec Tile，省略 layout 或显式 DN 均允许升序 `order`，显式 ND 会被拒绝。多列 DN 目标要求降序 `order`。 | `a7de4de1b`（`!7076`） |
| GM NZ 搬运轴限制 | GM `layout=pl.NZ` 仅支持映射 Tensor 最后两维 | `852afc477`（`!5660`） |
| Tensor layout 白名单与 rank 组合 | 通用布局支持 `ND` 与 `NZ`（`NZ` 需 rank ≥ 2）；卷积布局支持 `NCHW`（限 rank 4）与 `NCDHW`（限 rank 5）；拒绝 `DN` 及非法 rank 组合（如 1D `NZ`、3D/5D `NCHW`、4D `NCDHW`） | `language/parser/_type_resolver.py`、`test_conv_store.py` |

## D. 参数类型与绑定（Python 侧）

| 场景 | 校验点 | 证据 |
|---|---|---|
| 声明门拦截 | 拼错关键字、缺必选、重复传参、位置/关键字错用、禁 `*args`/`**kwargs` 解包 | `709ebbd36`（`!6693`）、`language/parser/_argument_checker.py` |
| 声明默认值与无消费者参数 | 声明必选/默认值须与底层一致，禁止声明后静默忽略的参数 | `94bd504ea`（`!6756`） |
| `bool` / `float` 混入整数与非 `bool` 开关 | `PipelineConfig(preload=True/2.0)` 逐元素拒绝；`@pl.jit(auto_mutex=1/"true")` 拒绝非 `bool` | `2302bb518`（`!6384`）、`fa9f650b4`（`!6379`） |
| 枚举拒裸整数与容器类别 | `require_enum` 不接受整数；`require_list` 区分 IR tuple 与 Python 容器 | `python/pypto_pro/ir/_utils.py` |

## E. 取值范围与跨语言表示

| 场景 | 校验点 | 证据 |
|---|---|---|
| 窄化前范围与 IR 存储带 | 用 `ir/_limits.py` 的 `NumericLimits`/`fits`/`fits_storage_int` 拦截超界与 `2**64` | `python/pypto_pro/ir/_limits.py` |
| 位宽相关 shift 范围 | Tile `pl.shl`/`pl.shr` 的**编译期常量标量移位量**按位宽限 `[0, bits-1]`（如 `DT_INT8` `[0, 7]`、`DT_INT32` `[0, 31]`），越界报 `InvalidVal`；**不可泛化到所有移位接口**——例如 VF `vf.shift_right` 的 `reg_tensor` 模式允许移位量大于位宽并定义明确输出（无符号或正有符号输出 `0`、负有符号输出 `-1`，仅负数移位未定义） | `a124faa36`（`!7496`）、`ir/op/elementwise_ops.py`、`docs/zh/api/pro_api/SIMD-API/Reg-API/logical_computation/shift_right.md` |
| 静态除零与负数整除语义 | `x // 0` / `x % 0` 编译期拦截；DSL 标量负数 `//`/`%` 静态与运行期统一对齐 Python floor division 语义 | `5866c9b6f`（`!6100`） |
| 动态维 `int64` 全链路 | 动态维在 IR、codegen、Host caller、ctypes 全链路统一 `int64` | `7b835c49b`（`!6485`） |
| `block_dim` 哨兵隔离与核数上限 | 显式 `kernel[0](...)` 与超核预算拒绝，与省略走 `kAutoBlockDim=0` 隔离 | `859743bb4`（`!6328`） |

## F. 地址对齐、偏移与别名

| 场景 | 校验点 | 证据 |
|---|---|---|
| 片上空间字节对齐与 DDR 边界 | 9 类片上空间：`Vec`/`Mat`/`ScaleLeft`/`ScaleRight` 32B（其中 `ScaleLeft`/`ScaleRight` 另须 `== L0A/L0B >> 4`）、`Acc`/`Bias` 64B、`Scaling` 128B、`Left`/`Right` 512B；公开 `TileType` 分配显式拒绝 `DDR`（`NotSupported`），仅底层 `_validate_tile_addr_alignment` 对 `DDR` 早退 | `0e7e64fa2`（`!7467`）、`ir/op/tile_ops.py` |
| 传输 `c0` 元素对齐 | `Vec→Mat` 等按 `c0 = 256 / bit` 个元素对齐；动态 offset 静态不误报 | `25fa34412`（`!6963`） |
| L1 分形切片对齐 | 静态可知时前端拦，动态切片交 sanitizer 检测 | `3ae207435`（`!7444`） |
| MX scale 地址映射与别名同步 | `scale_addr == data_addr >> 4`；`reinterpret` footprint 不超源；地址包含与 `TileGroup` 多列 `mutex_ids` 继承 | `10542ffd1`（`!6868`）、`04a88a364`、`4c30b6b53`（`!7178`） |
| dist buffer 与 SSBUF 记录对齐 | dist buffer 需 64B 对齐与容量下限；`pl.ssbuf_load`/`pl.ssbuf_store` 后端按 `sizeof(T)/4` 逐 `uint32_t` 搬运，结构体尺寸非 4B 倍数时会静默截断尾字节（当前无报错拦截） | `python/pypto_pro/ir/op/dist_ops.py`、`framework/src/interface/pypto_pro/backend/backend_cce_block_out_ops.cpp` |

## G. 作用域、执行域与组合互斥

| 场景 | 校验点 | 证据 |
|---|---|---|
| 落核校验与双核分离 | `validate_target_ops` 按 `CoreMask` 交集在 codegen 前报错；Cube 禁调 VF | `validate_target_ops.cpp` |
| 跨核同步、后处理与交付模式互斥 | `PipeType.S` 仅配 `INTRA_BLOCK`/`UNICAST_BLOCK`；`relu_pre_mode` 限 `Acc` 源且与 `pl.move` 的 `DualModeSplitM`/`DualModeSplitN` 互斥；`debug_line_info=True` 禁用于离线二进制交付 | `369b991a2`（`!6905`）、`143109f82`（`!6651`）、`759f08d6c`（`!8135`）、`28f67eb8f`（`!8003`） |
| auto-pipeline 互斥 | auto-pipeline 显式拒绝 SIMT 调用；`auto_mutex=False` 禁传 `mutex_ids` | `02fd15418`（`!7653`）、`4c30b6b53`（`!7178`） |
| VF 子函数返回约束 | `SimtCallee` 多路返回类型一致且仅限 `None` 或单标量 | `PR !6852` |

## H. 设备与生命周期（Launch 侧）

| 场景 | 校验点 | 证据 |
|---|---|---|
| AICPU 连续性与同设备 | 校验与提交复用同一 stream；拒绝非 NPU、跨卡与非连续 Tensor，保持 `Ptr` 独立契约 | `1501e9197`（`!7741`） |
| 变长 `ListTensor` 描述符 | `make_list_tensor_desc` 校验非空、各张量维数一致及 per-tensor 计数匹配 | `python/pypto_pro/runtime/list_tensor.py` |
| `sk_cap` / `schedmode` 校准 | 入口生成与融合调度配置严格对齐 | `c46eeda4b` |
| `exception_dump` 元数据与状态隔离 | Tensor/Ptr/Tiling 走 `_PL_DTYPE_TO_DUMP_DTYPE`、Scalar 走 `_PL_DTYPE_TO_ACL_DTYPE`；per-launch 按 `(kernel, device, stream)` 隔离并回写真实 `block_dim`；`AdxTensorInfo.format = ADX_FORMAT_ND` 写入 ADX 张量描述符（dump 数据头），`_launch_args.json` 记录 `direction`/`dynamic_slots` 等启动信息 | `34aa8fef2`（`!8098`） |

## I. 精度与控制流回归

| 场景 | 校验点 | 证据 |
|---|---|---|
| 舍入与饱和 / 特殊值 | `VFRoundMode`、`SaturateMode`、`±0` `signbit`、双侧 NaN 与 `isposinf`/`isneginf` 符号分离、唯一坐标+哨兵 | `test-design.md`、`test_simt_kernel_scalar.py` |
| 控制流同时赋值与合流 | `a, b = b, a` 交叉交换、内层 `for` 重绑外层变量、内联 `returned` 避让、三元单次求值、单侧 `set_validshape`；双侧 `pl.struct` 赋值须保证类型名与字段布局完全一致，值元组跨控制流保 `debugInfo` 类别 | `289942aa3`（`!6470`）、`dc0248141`（`!5403`）、`2d1734b71`（`!6564`） |

## J. IR 闭环与诊断质量

| 场景 | 校验点 | 证据 |
|---|---|---|
| IR 反射、kwargs 与跨 `.so` ABI | `GetFieldDescriptors`、`ConvertKwargsDict` canonical `int64_t` + `AnyCastFromIR`、`TypePtr` 属性、`StructType`/`Program::structTypes_` 往返、`HardwareInfo` 非平凡析构、文本 `-2` 哨兵清零 | `876377478`（`!7673`）、`d20bdd637`（`!7521`）、`553777617`（`!7612`）、`a63858706`（`!8209`） |
| Sanitizer 兼容与 `ConvTile` 跳过 | `sanitizer_layout.h` 仅尾部追加；`ConvTile` 跳过未适配的 GM/源 move 边界，同 kernel 普通 Tile 仍检 | `759f08d6c`（`!8135`） |
| 诊断契约与编译错误行号映射 | 选对 `_errors.py` 类、含实际值/期望值/合法范围、带 `Span`、跨语言保留首行错误码；`debug_line_info` 在 bisheng 报错时由 `compiler_diagnostics.py` 附 DSL 源码行 | `39bc4b432`（`!8124`）、`28f67eb8f`（`!8003`）、`test_diagnostic_contracts.py` |

## 覆盖判定表

阶段 7 逐行核对，不适用写明具体理由：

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
