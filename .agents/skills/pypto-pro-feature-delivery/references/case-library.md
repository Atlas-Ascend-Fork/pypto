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
| 维度非法或不足 | Tile 至少 2 维、禁止 0/负维；非常量形状跳过静态校验不崩溃 | `06b3b7243`（`!5979`） |
| 参数个数超限 | `pl.range(0, 10, 1, 2)` 显式拒绝并附用法提示 | `93f44514a`（`!6462`） |
| `order` 长度 / 唯一性 / 范围 | 2D 传 `[0]`/`[0,1,2]`/`[0,0]`/`[0,2]` 及 rank-1 显式传 `order` 分别拒绝 | `d8c01b005`（`!6578`） |
| `valid_shape` 维数与静态锁定 | 维数须匹配物理 shape；静态 `valid_shape` 不可再调运行期 `set_validshape` | `2e6c4bb3e`（`!7545`） |
| MX scale 末轴约束 | 末轴物理 phase 轴须为常量 2 且偏移为 0 | `9b7bdfee7`（`!7393`） |
| `pl.array` 与 `pl.struct` 约束 | `pl.array` 仅 1D 正整数常量长度、禁非标量元素、静态越界报 `OutOfRange`；`pl.struct` 校验字段存在性与类型 | `c01cbeb65`（`!7763`）、`2d1734b71`（`!6564`） |
| 多操作数形状匹配 | `pl.fillpad` 等核对 `src` 与 `out` 形状关系报 `InvalidShape` | `9685e5aeb`（`!7470`） |

## C. layout 与分形

| 场景 | 校验点 | 证据 |
|---|---|---|
| 分形对齐与默认布局顺序 | 先 `_apply_default_layout` 再 `_validate_tile_layout_alignments`；普通 512B / Acc 1024B / MX scale 32B | `06b3b7243`（`!5979`） |
| 单列 Vec Tile 与搬运轴序 | ND Tensor 经 `load_tile` 搬入单列 Vec Tile，省略 layout 或显式 DN 均允许升序 `order`，显式 ND 会被拒绝。多列 DN 目标要求降序 `order`。 | `a7de4de1b`（`!7076`） |
| GM NZ 搬运轴限制 | GM `layout=pl.NZ` 仅支持映射 Tensor 最后两维 | `852afc477`（`!5660`） |
| Tensor layout 白名单 | `pl.Tensor` 仅允许 `ND` / `NZ`，拒绝 `DN` 等 | `a7de4de1b`（`!7076`） |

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
| 位宽相关 shift 范围 | `DT_INT8` shift 仅 `[0, 7]`、`DT_INT32` 仅 `[0, 31]`，越界报 `InvalidVal` | `a124faa36`（`!7496`） |
| 静态除零与负数整除语义 | `x // 0` / `x % 0` 编译期拦截；DSL 标量负数 `//`/`%` 静态与运行期统一对齐 Python floor division 语义 | `5866c9b6f`（`!6100`） |
| 动态维 `int64` 全链路 | 动态维在 IR、codegen、Host caller、ctypes 全链路统一 `int64` | `7b835c49b`（`!6485`） |
| `block_dim` 哨兵隔离与核数上限 | 显式 `kernel[0](...)` 与超核预算拒绝，与省略走 `kAutoBlockDim=0` 隔离 | `859743bb4`（`!6328`） |

## F. 地址对齐、偏移与别名

| 场景 | 校验点 | 证据 |
|---|---|---|
| 片上空间字节对齐 | Vec/Mat 32B、Acc/Bias 64B、Scaling 128B、Left/Right 512B、DDR 无限制 | `0e7e64fa2`（`!7467`） |
| 传输 `c0` 元素对齐 | `Vec→Mat` 等按 `c0 = 256 / bit` 个元素对齐；动态 offset 静态不误报 | `25fa34412`（`!6963`） |
| L1 分形切片对齐 | 静态可知时前端拦，动态切片交 sanitizer 检测 | `3ae207435`（`!7444`） |
| MX scale 地址映射与别名同步 | `scale_addr == data_addr >> 4`；`reinterpret` footprint 不超源；地址包含与 `TileGroup` 多列 `mutex_ids` 继承 | `10542ffd1`（`!6868`）、`04a88a364`、`4c30b6b53`（`!7178`） |
| dist buffer 对齐 | 64B 对齐与容量下限 | `python/pypto_pro/ir/op/dist_ops.py` |

## G. 作用域、执行域与组合互斥

| 场景 | 校验点 | 证据 |
|---|---|---|
| 落核校验与双核分离 | `validate_target_ops` 按 `CoreMask` 交集在 codegen 前报错；Cube 禁调 VF | `validate_target_ops.cpp` |
| 跨核同步与后处理组合 | `PipeType.S` 仅配 `INTRA_BLOCK`/`UNICAST_BLOCK`；`relu_pre_mode` 限 `Acc` 源 | `369b991a2`（`!6905`）、`143109f82`（`!6651`） |
| auto-pipeline 互斥 | auto-pipeline 显式拒绝 SIMT 调用；`auto_mutex=False` 禁传 `mutex_ids` | `02fd15418`（`!7653`）、`4c30b6b53`（`!7178`） |
| VF 子函数返回约束 | `SimtCallee` 多路返回类型一致且仅限 `None` 或单标量 | `PR !6852` |

## H. 设备与生命周期（Launch 侧）

| 场景 | 校验点 | 证据 |
|---|---|---|
| AICPU 连续性与同设备 | 校验与提交复用同一 stream；拒绝非 NPU、跨卡与非连续 Tensor，保持 `Ptr` 独立契约 | `1501e9197`（`!7741`） |
| 变长 `ListTensor` 描述符 | `make_list_tensor_desc` 校验非空、各张量维数一致及 per-tensor 计数匹配 | `python/pypto_pro/runtime/list_tensor.py` |
| `sk_cap` / `schedmode` 校准 | 入口生成与融合调度配置严格对齐 | `c46eeda4b` |

## I. 精度与控制流回归

| 场景 | 校验点 | 证据 |
|---|---|---|
| 舍入与饱和 / 特殊值 | `VFRoundMode`、`SaturateMode`、`±0` `signbit`、双侧 NaN、唯一坐标+哨兵 | `test-design.md`、`test_simt_kernel_scalar.py` |
| 控制流同时赋值与合流 | `a, b = b, a` 交叉交换、内层 `for` 重绑外层变量、内联 `returned` 避让、三元单次求值、单侧 `set_validshape` | `289942aa3`（`!6470`）、`dc0248141`（`!5403`） |

## J. IR 闭环与诊断质量

| 场景 | 校验点 | 证据 |
|---|---|---|
| IR 反射、kwargs 与跨 `.so` ABI | `GetFieldDescriptors`、`ConvertKwargsDict` canonical `int64_t` + `AnyCastFromIR`、`HardwareInfo` 非平凡析构、文本 `-2` 哨兵清零 | `876377478`（`!7673`）、`d20bdd637`（`!7521`）、`553777617`（`!7612`） |
| 诊断契约 | 选对 `_errors.py` 类、含实际值与期望值、带 `Span`、跨语言保留首行错误码、`CheckSkipped` 不静默 | `python/pypto_pro/_errors.py`、`test_diagnostic_contracts.py` |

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
