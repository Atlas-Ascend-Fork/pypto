# pypto_pro.language.move

## 产品支持情况

<!-- npu="960" id5 -->
- Ascend 960DT系列产品：支持
<!-- end id5 -->
<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：不支持
<!-- end id3 -->

## 功能说明

在L1 Buffer、L0A Buffer/L0B Buffer、L0C Buffer、UB等各级内存之间提供数据搬运功能，并可在搬运过程中实现随路格式转换和量化激活等操作。

dst_tile与src_tile还支持传入**等长的tuple/list**（多块成对搬运），按位置配对，语义等价于逐对调用move，适用于对角块等多块等距搬移场景；最终生成一条还是多条搬运指令由编译器决定，用户无需切换接口。

src_tile为**卷积权重Tile**（FRACTAL_Z/FRACTAL_Z_3D，L1 Buffer）时走权重提取路径：4维打包权重折叠为L0B的2维Right矩阵，由格式转换指令TEXTRACT完成（非普通TMOV），必须显式配置offset，详见[约束说明](#约束说明)中的卷积权重提取约束。

src_tile为**de/dy输出梯度窗口Tile**（NC1HWC0/NDC1HWC0，或分形排布NC1HW1HW0C0/NDC1HW1HW0C0，L1 Buffer）且配置`transpose=True`时走**转置折叠路径**（卷积反向dw的A矩阵通路）：窗口折叠为L0A的2维Left矩阵`[Cout, HoWo]`，每个（16个位置、16个通道）的小分形在搬运中转置，由TEXTRACT完成。详见[约束说明](#约束说明)中的de/dy窗口转置折叠约束。

## 函数原型

```python
pypto_pro.language.move(
    dst_tile: Union[Tile, Sequence[Tile]],
    src_tile: Union[Tile, Sequence[Tile]],
    /,
    offset: Optional[Sequence[int]] = None,
    *,
    acc_to_vec_mode: Optional[AccToVecMode] = None,
    relu_pre_mode: Optional[ReluPreMode] = None,
    scale: Optional[Union[int, float, Tile]] = None,
    phase: Optional[STPhase] = None,
    transpose: bool = False,
) -> None
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| dst_tile | 输出 | 目的操作数，可为单个Tile，或等长的Tile序列（tuple/list）。Tile类型支持的数据类型与分形详见[约束说明](#约束说明)；序列形式详细请参见[约束说明](#约束说明)中的“多块成对搬运约束”。 |
| src_tile | 输入 | 源操作数，可为单个Tile，或等长的Tile序列（tuple/list），长度与dst_tile一致。Tile类型支持的数据类型与分形详见[约束说明](#约束说明)；序列形式详细请参见[约束说明](#约束说明)中的“多块成对搬运约束”。 |
| offset | 输入 | 可选，以列表或元组传入，表示小Tile在大Tile中的相对位置，长度为2，格式为[offset_m, offset_n]，两项均可为整型常量或运行时整型标量表达式，单位为元素个数。<br>- 当源操作数的shape >= 目的操作数的shape时，表示从源操作数的第offset_m行offset_n列开始读，数据的搬运量取自目的操作数的valid_shape。<br>- 当源操作数的shape < 目的操作数的shape时，表示从目的操作数的第offset_m行offset_n列开始写，数据的搬运量取自源操作数的valid_shape。 |
| acc_to_vec_mode | 输入 | 可选，L0C Buffer→UB搬运时的数据分发模式，[pypto_pro.language.AccToVecMode](../basic_data_structures/AccToVecMode.md)类型，默认值为`None`。<br>- 不配置或配置为`None`时，仅将数据搬运至Vec0，不搬运至Vec1。<br>- DualModeSplitN与phase同时使用时，若N未32对齐，可能出现卡死现象。可以在矩阵乘运算前对L0B Buffer的N设置valid shape，使其向上对齐到32的倍数。 |
| relu_pre_mode | 输入 | 可选，L0C Buffer→UB或L1 Buffer搬运时是否开启随路ReLU操作，[pypto_pro.language.ReluPreMode](../basic_data_structures/ReluPreMode.md)类型。 |
| scale | 输入 | 可选，是否启用量化功能及设置量化模式下的量化参数，数据在搬出L0C Buffer时由Fixpipe乘以该比例并转换到目的数据类型。不支持与双目标搬运（AccToVecMode.DualModeSplitM / AccToVecMode.DualModeSplitN）同时使用。不同的传入形式会影响量化粒度，支持如下类型：<br>- **整型或浮点型常量**：先按数值转换为浮点值，再编码为FP32位模式（如scale = 2与scale = 2.0的编码结果相同），适用于整块Tile使用同一比例。<br>- **运行时标量表达式**：量化比例在运行时确定，需按数据类型传值。<br>&nbsp;&nbsp;- DT_FP32：直接传原始比例值（如0.5）。<br>&nbsp;&nbsp;- DT_INT32、DT_INT64：传预编码的float32位模式转成的整数（如0.5对应的位模式整数0x3F000000）。<br>- **Tile类型**：每列使用独立比例，需满足以下要求：<br>&nbsp;&nbsp;- 目标存储区域必须为Fixpipe Buffer。<br>&nbsp;&nbsp;- shape为[1, N]（列量化），N必须是16的倍数且N ≤ 512。<br>&nbsp;&nbsp;- dtype为DT_INT64。<br>&nbsp;&nbsp;- 目的操作数的Tile数据类型为DT_INT8时，Fixpipe Buffer中的Tile每个DT_INT64元素的bit46需置1，用于选择有符号量化；未置位时L0C Buffer中的负值会被按无符号解读。<br>&nbsp;&nbsp;- 用户需要先把比例数据从GM搬到L1 Buffer，再搬到Fixpipe Buffer，并完成MTE1→FIX同步。|
| phase | 输入 | 可选，L0C Buffer搬运时是否启用unit_flag同步，详见[Cube计算进阶](../../../../guide/programming_guide/pro/development/advanced_programming/cube_computation_advanced_usage.md)。 |
| transpose | 输入 | 可选，布尔类型，默认值为`False`，L1 Buffer到L0 Buffer搬运过程中是否进行小分形转置，仅支持src_tile为卷积Tile（NDC1HWC0/NC1HWC0/NC1HW1HW0C0/NDC1HW1HW0C0/FRACTAL_Z/FRACTAL_Z_3D）的情况。 |

## 约束说明

<!-- npu="960" id6 -->
- Ascend 960DT系列产品从L0C Buffer向UB搬运数据时，使用默认方式或指定`acc_to_vec_mode=pypto_pro.language.AccToVecMode.SingleModeVec0`，由一个Vector核接收整个矩阵。当前不支持`SingleModeVec1`、`DualModeSplitM`和`DualModeSplitN`。
- Ascend 960DT系列产品当前不支持卷积Tile（ConvTile）。
<!-- end id6 -->

- 卷积权重提取约束（src_tile为FRACTAL_Z/FRACTAL_Z_3D时）：

  - src_tile必须为L1 Buffer上的**4维**打包权重布局``[Cin1HkWk, Cout/16, 16, Cin0]``（FRACTAL_Z）或``[Cin1KdKhKw, Cout/16, 16, Cin0]``（FRACTAL_Z_3D），折叠为L0B上的2维Right矩阵``[Cin1HkWk × Cin0, Cout1 × Cout0]``；5维``[C1, H, W, N, C0]``形式不支持该路径。
  - **offset为必配参数**：``[offset_k, offset_n]``表示折叠后矩阵内的窗口起始位置（TEXTRACT的indexRow/indexCol）；``[0, 0]``取左上角窗口，允许L1 Tile大于L0 Tile时分块提取。
  - NC1HWC0/NDC1HWC0的fmap窗口不走move：fmap展开使用[pypto_pro.language.img2col](img2col.md)。

- de/dy窗口转置折叠约束（src_tile为NC1HWC0/NDC1HWC0特征图窗口或NC1HW1HW0C0/NDC1HW1HW0C0分形窗口，且`transpose=True`时）：

  - src_tile必须为L1 Buffer上的一个de/dy输出梯度窗口，只含一个批次和一个D平面：NC1HWC0为`[1, Cout1, Ho, Wo, C0]`、NDC1HWC0为`[1, 1, Cout1, Ho, Wo, C0]`、NC1HW1HW0C0为`[1, Cout1, HoWo/16, 16, C0]`或NDC1HW1HW0C0为`[1, 1, Cout1, HoWo/16, 16, C0]`（批次与D的循环由调用方实现）。分形窗口可由[pypto_pro.language.load](load.md)一次搬入。
  - dst_tile必须为L0A上的rank-2 Left矩阵`[m_l0, k_l0]`（NZ分形）：M沿Cout、K沿HoWo。
  - **offset为必配参数**：`[offset_howo, offset_cout]`表示窗口在折叠后矩阵`[HoWo, Cout]`内的起始位置（分别为位置方向、通道方向的偏移），取左上角窗口时为`[0, 0]`；一次load的L1窗口可经多次move分块折叠。
  - 不配置`transpose`（默认`False`）时，de/dy窗口的move会报错。

- 数据类型及分形约束：

  | 源 → 目的 | 分形要求 | 数据类型要求 |
  |---|---|---|
  | L1 Buffer → L0A/L0B Buffer（不配置offset） | 源支持ND、NZ、ZN、ZZ；L0A Buffer目的固定为NZ，L0B Buffer目的固定为ZN；源、目的Tile的物理shape必须相同。 | 源与目的必须相同，支持DT_INT8、DT_FP8E4M3FN、DT_FP8E5M2、DT_HF8、DT_FP16、DT_BF16、DT_FP32、DT_FP4E2M1、DT_FP4E1M2。 |
  | L1 Buffer → L0A/L0B Buffer（配置offset） | L0A Buffer支持ND/NZ/ZN → NZ，L0B Buffer支持NZ/ZN → ZN。 | 源与目的必须相同，支持DT_INT8、DT_FP8E4M3FN、DT_FP8E5M2、DT_HF8、DT_FP16、DT_BF16、DT_FP32、DT_FP4E2M1、DT_FP4E1M2。 |
  | L1 Buffer → L0B Buffer（ConvTile权重提取） | FRACTAL_Z / FRACTAL_Z_3D（4维）→ ZN。 | 源与目的数据类型一致。 |
  | L1 Buffer → L0A Buffer（de/dy窗口转置折叠，`transpose=True`） | NC1HWC0（5维）/ NDC1HWC0（6维）/ NC1HW1HW0C0（5维）/ NDC1HW1HW0C0（6维）→ NZ。 | 源与目的数据类型一致，仅支持DT_FP16、DT_BF16。 |
  | UB → UB（不配置offset） | 支持ND → ND、NZ → NZ、ND → NZ。 | 源与目的必须相同。<br>- ND → ND、NZ → NZ：支持DT_INT8、DT_INT16、DT_INT32、DT_UINT8、DT_UINT16、DT_UINT32、DT_FP16、DT_BF16、DT_FP32、DT_FP8E4M3FN、DT_FP8E5M2、DT_FP8E8M0、DT_HF8、DT_FP4E2M1、DT_FP4E1M2。<br>- ND → NZ：支持DT_INT8、DT_UINT8、DT_INT32、DT_FP16、DT_BF16、DT_FP32、DT_FP8E4M3FN、DT_FP8E5M2、DT_HF8、DT_FP4E2M1、DT_FP4E1M2。 |
  | UB → UB（配置offset） | 支持ND → ND、NZ → NZ。 | 源与目的必须相同，支持DT_INT8、DT_INT32、DT_FP16、DT_BF16、DT_FP32、DT_FP8E4M3FN、DT_FP8E5M2、DT_FP8E8M0、DT_HF8、DT_FP4E2M1、DT_FP4E1M2。 |
  | UB → L1 Buffer（不配置offset，或配置offset且目的Tile的shape不大于源Tile） | 源支持ND、NZ，目的不校验分形。 | 源与目的必须相同，支持DT_INT8、DT_FP8E4M3FN、DT_FP8E5M2、DT_HF8、DT_FP16、DT_BF16、DT_FP32、DT_FP4E2M1、DT_FP4E1M2、DT_FP8E8M0。 |
  | UB → L1 Buffer（配置offset且目的Tile的shape大于源Tile） | 源支持ND、NZ，目的不校验分形。 | 源与目的必须相同，支持DT_INT8、DT_INT32、DT_FP16、DT_BF16、DT_FP32、DT_FP8E4M3FN、DT_FP8E5M2、DT_FP8E8M0、DT_HF8、DT_FP4E2M1、DT_FP4E1M2。 |
  | L1 Buffer → BiasTable Buffer | 目的layout固定为ND；源、目的Tile的物理shape必须相同。 | 支持DT_INT32 → DT_INT32、DT_FP32 → DT_FP32、DT_FP16 → DT_FP32、DT_BF16 → DT_FP32。 |
  | L1 Buffer → Fixpipe Buffer | 不校验分形；源、目的Tile的物理shape必须相同。 | 目的必须为DT_INT64或DT_UINT64，源数据类型不做限制。 |
  | L1 Buffer → L0A_MX Buffer | 源与目的分形均为ZZ。 | 源与目的必须相同，仅支持DT_FP8E8M0。 |
  | L1 Buffer → L0B_MX Buffer | 源与目的分形均为NN。 | 源与目的必须相同，仅支持DT_FP8E8M0。 |
  | L0C Buffer → UB（不配置offset，不配置scale） | NZ → ND，NZ → DN，NZ → NZ。<br>目的Tile为NZ时：数据类型为DT_FP32时支持fractal=512或1024，双目标搬运（DualModeSplitM或DualModeSplitN）须显式设置fractal=1024；数据类型为DT_INT32时须显式设置fractal=1024。 | 支持DT_FP32 → DT_FP32/DT_FP16/DT_BF16，以及DT_INT32 → DT_INT32。 |
  | L0C Buffer → UB（配置offset，不配置scale） | NZ → ND，NZ → NZ。<br>目的Tile为NZ时：数据类型为DT_FP32时支持fractal=512或1024；数据类型为DT_INT32时须显式设置fractal=1024；数据类型为DT_FP16/DT_BF16且shape大于源Tile时仅支持fractal=512。 | 支持DT_FP32 → DT_FP32/DT_FP16/DT_BF16，以及DT_INT32 → DT_INT32。 |
  | L0C Buffer → UB（不配置offset，配置scale） | NZ → ND，NZ → DN，NZ → NZ。 | 支持DT_FP32 → DT_INT8/DT_UINT8/DT_HF8/DT_FP16/DT_BF16/DT_FP8E4M3FN，以及DT_INT32 → DT_INT8/DT_UINT8/DT_FP16/DT_BF16。 |
  | L0C Buffer → L1 Buffer（不配置offset，不配置scale） | NZ → NZ、NZ → ND、NZ → DN。<br>目的Tile为NZ时：数据类型为DT_FP32时支持fractal=512或1024；数据类型为DT_INT32时须显式设置fractal=1024。 | 支持DT_FP32 → DT_FP32/DT_FP16/DT_BF16，以及DT_INT32 → DT_INT32。 |
  | L0C Buffer → L1 Buffer（不配置offset，配置scale） | NZ → NZ、NZ → ND、NZ → DN。 | 支持DT_FP32 → DT_INT8/DT_UINT8/DT_FP16/DT_BF16/DT_HF8/DT_FP8E4M3FN，以及DT_INT32 → DT_INT8/DT_UINT8/DT_FP16/DT_BF16。 |
  | L0C Buffer → L1 Buffer（配置offset，不配置scale） | NZ → NZ。<br>目的Tile：数据类型为DT_FP32时支持fractal=512或1024；数据类型为DT_INT32时须显式设置fractal=1024，shape不大于源Tile且不开启ReLU时也可用fractal=512；数据类型为DT_FP16/DT_BF16且shape大于源Tile时仅支持fractal=512。 | 支持DT_FP32 → DT_FP32/DT_FP16/DT_BF16，以及DT_INT32 → DT_INT32。 |
  | L0C Buffer → L1 Buffer（配置offset，配置scale） | NZ → NZ。<br>数据类型为DT_FP16/DT_BF16时，仅支持fractal=512。 | 支持DT_FP32 → DT_INT8/DT_UINT8/DT_FP16/DT_BF16/DT_HF8/DT_FP8E4M3FN，以及DT_INT32 → DT_INT8/DT_UINT8/DT_FP16/DT_BF16。 |

<!-- npu="960" id4 -->
- Ascend 960DT系列产品：除上表所列组合外，还支持以下搬运：

  | 源 → 目的 | 分形要求 | 数据类型要求 |
  |---|---|---|
  | L1 Buffer → L0A Buffer（配置offset） | NZ → NZ。 | 源与目的必须相同，支持DT_HF4。 |
  | L1 Buffer → L0A Buffer（配置offset） | ND → NZ。 | 源与目的必须相同，支持DT_HF4。 |
  | L1 Buffer → L0A Buffer（配置offset） | ZN → NZ。 | 源与目的必须相同，支持DT_HF4。 |
  | L1 Buffer → L0B Buffer（配置offset） | NZ → ZN。 | 源与目的必须相同，支持DT_HF4。 |
  | L1 Buffer → L0B Buffer（配置offset） | ZN → ZN。 | 源与目的必须相同，支持DT_HF4。 |
  | L1 Buffer → L0A_MX Buffer（配置offset） | 源与目的分形均为ZZ。 | 源与目的必须相同，支持DT_UINT8。 |
  | L1 Buffer → L0B_MX Buffer（配置offset） | 源与目的分形均为NN。 | 源与目的必须相同，支持DT_UINT8。 |

  上表中的搬运均用于pypto_pro.language.matmul_mx或pypto_pro.language.matmul_mx_acc，其中DT_HF4用于HiFloat4权重，DT_UINT8用于HiFloat4量化系数。DT_HF4数据以及DT_UINT8 HiFloat4量化系数均不支持不配置offset的move。
<!-- end id4 -->

  UB → L1 Buffer 仅执行按字节物理拷贝，不做layout转换。源UB Tile为ND时，禁止直接用layout=NZ/ZN的L1 Buffer Tile承接，会产生错误分形数据。必须先通过pypto_pro.language.move在UB内将ND转换为NZ（UB → UB），再写入L1 Buffer的NZ/ZN Tile，正确用法参见[UB数据转置写入L1 Buffer](#ub数据转置写入l1-buffer)。<br><br>

  尾块场景下，需要搭配pypto_pro.language.set_validshape与[pypto_pro.language.TileType](../basic_data_structures/TileType.md)中的compact参数使用，否则可能出现精度失败或卡死现象。<br><br>

  L1 Buffer → L0A_MX Buffer/L0B_MX Buffer要求目的Tile必须满足L0A_MX Buffer地址 = L0A Buffer地址 >> 4或L0B_MX Buffer地址 = L0B Buffer地址 >> 4，否则MX矩阵乘时会读取错误的量化系数。

- 多块成对搬运约束（dst_tile/src_tile为tuple/list时）：

  - 两端必须同为序列（等长、非空、按位置配对）；仅支持L1 Buffer → L0A Buffer/L0B Buffer（Mat→Left、Mat→Right），且两端通路一致。
  - 源、目的layout必须相同：仅Mat NZ → L0A Buffer NZ、Mat ZN → L0B Buffer ZN这两种非转置组合会合并；其它布局组合（如Mat ND/NZ/ZZ → L0A Buffer、Mat ND/NZ/ZZ → L0B Buffer）的单块搬运走转置加载，成对形式退化为逐块搬运，结果与逐对调用pypto_pro.language.move一致。
  - 每块为整数个分形：`16m 行 × k0 列`，其中`k0 = 32B / sizeof(dtype)`；同一段内（含源端与目的端）`m`一致，两端dtype相同。支持的dtype与单分形（m=1）块形状如下：

  | dtype | k0 | 单分形块 |
  |---|---|---|
  | DT_FP16、DT_BF16 | 16 | 16×16 |
  | DT_INT8、DT_FP8E4M3FN、DT_FP8E5M2、DT_HF8 | 32 | 16×32 |
  | DT_FP32 | 8 | 16×8 |

  - 不支持DT_INT16、DT_UINT16、DT_INT32、DT_UINT32、DT_UINT8、DT_FP8E8M0、64-bit类型和DT_BOOL，这些dtype在单Tile搬运的组合表中没有L1 Buffer → L0A Buffer/L0B Buffer组合（DT_UINT8仅UB→UB，以及L1 Buffer → L0A_MX Buffer/L0B_MX Buffer；FP8E8M0仅Mat→Scale*/MX与UB→UB）。
  - DT_FP4E2M1、DT_FP4E1M2在单Tile搬运的组合表中支持L1 Buffer → L0A Buffer/L0B Buffer，但需走打包搬运路径，成对形式不参与合并。
  - DT_FP32的16×16块为2个K分形，不满足单一步长，不能合并。
  - 序列形式不支持`offset`、`acc_to_vec_mode`、`relu_pre_mode`、`scale`、`phase`、`transpose`，这些场景请使用单Tile调用。
  - 地址须满足"同一端共享基址 + 常量相对偏移"：支持编译期常量地址的Tile、同一父Tile的子块视图（如`tile[r:r+16, c:c+16]`，保留父Tile布局，含L0A Buffer/L0B Buffer切片），以及TileGroup(depth>1).current()选中的运行时slot（要求同一端所有块来自同一次current()，即同一基址；不同基址不合并）。
  - 切片可用于本搬运；但pypto_pro.language.matmul的操作数必须是整块L0A Buffer/L0B Buffer Tile，传入L0A Buffer/L0B Buffer切片会被pypto_pro.language.matmul、pypto_pro.language.matmul_acc、pypto_pro.language.matmul_mx、pypto_pro.language.matmul_mx_acc拒绝。
  - 不能合并的配对会退化为逐对调用pypto_pro.language.move；若该对的源是子块视图，则按等价的offset形式`pypto_pro.language.move(dst, 源父Tile, [row, col])`发射，与单Tile搬运算子能力保持一致。视图的偏移是**运行时值**时无法证明编译期等距，同样按该offset形式单搬（不参与合并）。
  - 相邻块在源端与目的端的字节增量须各自为常量，为512字节（Byte）的非负整数倍（允许0，表示重复同一块）且不超过65535×512字节；单条指令的重复次数不超过255，超出会分段生成多条指令。
  - 结果按书写顺序生效：目的区间重叠（含目的步长为0的同址写入）不做拦截，按书写顺序合并，后写覆盖；未覆盖区域保持原值。
  - 任一条件不满足的相邻对不参与合并，改为逐对发射，结果与逐对调用pypto_pro.language.move等价。

## 返回值说明

无。

## 调用示例

### L1 Buffer->L0A/L0B Buffer

```python
import os
import pypto_pro.language as pl
import torch

@pl.jit(auto_mutex=True)
def kernel(
    a: pl.Tensor[[64, 128], pl.DT_FP16],
    b: pl.Tensor[[128, 32], pl.DT_FP16],
    out: pl.Tensor[[64, 32], pl.DT_FP32],
):
    a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x00000, mutex_ids=[0])
    b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[128, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x10000, mutex_ids=[1])
    a_l0a = pl.make_tile_group(
        type=pl.TileType(shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
        addrs=0x0, mutex_ids=[2])
    b_l0b = pl.make_tile_group(
        type=pl.TileType(shape=[128, 32], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
        addrs=0x0, mutex_ids=[3])
    c_l0c = pl.make_tile_group(
        type=pl.TileType(shape=[64, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ),
        addrs=0x0, mutex_ids=[4])
    with pl.section_cube():
        cur_a = a_l1.current()
        cur_b = b_l1.current()
        al = a_l0a.current()
        br = b_l0b.current()
        ac = c_l0c.current()
        pl.load(cur_a, a, [0, 0])
        pl.load(cur_b, b, [0, 0])
        pl.move(al, cur_a)      # L1 -> L0A
        pl.move(br, cur_b)      # L1 -> L0B
        pl.matmul(ac, al, br)
        pl.store(out, ac, [0, 0])


if __name__ == "__main__":
    device = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
    torch.npu.set_device(device)
    torch.manual_seed(42)

    a = torch.randn([64, 128], device=device, dtype=torch.float16)
    b = torch.randn([128, 32], device=device, dtype=torch.float16)
    out = torch.zeros([64, 32], device=device, dtype=torch.float32)

    kernel(a, b, out)
    torch.npu.synchronize()

    ref = torch.matmul(a.float(), b.float())
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    print(f"max diff = {(out - ref).abs().max().item()}")
```

### L1 Buffer->L0A Buffer对角块搬运（多块成对形式）

以下示例把64×64矩阵的4个对角16×16子块搬到L0A Buffer：dst_tile与src_tile传入等长tuple，语义等价于4次单Tile的pypto_pro.language.move；编译器可将其合并为1条指令。

```python
import os
import pypto_pro.language as pl
import torch

@pl.jit(auto_mutex=True)
def kernel(
    a: pl.Tensor[[64, 64], pl.DT_FP16],
    ident: pl.Tensor[[64, 64], pl.DT_FP16],
    zero: pl.Tensor[[64, 64], pl.DT_FP16],
    out: pl.Tensor[[64, 64], pl.DT_FP32],
):
    l1_a = pl.make_tile_group(
        type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x00000, mutex_ids=[0])
    l1_zero = pl.make_tile_group(
        type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x10000, mutex_ids=[1])
    l1_ident = pl.make_tile_group(
        type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x20000, mutex_ids=[2])
    l0a = pl.make_tile_group(
        type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
        addrs=0x0, mutex_ids=[3])

    l0b = pl.make_tile_group(
        type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
        addrs=0x0, mutex_ids=[4])
    l0c = pl.make_tile_group(
        type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ),
        addrs=0x0, mutex_ids=[5])
    with pl.section_cube():
        src = l1_a.current()
        z = l1_zero.current()
        u = l1_ident.current()
        dst = l0a.current()
        right = l0b.current()
        acc = l0c.current()
        pl.load(src, a, [0, 0])
        pl.load(z, zero, [0, 0])
        pl.load(u, ident, [0, 0])
        pl.move(dst, z)  # 目的先清零
        pl.move(  # 4 个对角块成对搬运（源、目的都用子块视图）
            (dst[0:16, 0:16], dst[16:32, 16:32], dst[32:48, 32:48], dst[48:64, 48:64]),
            (src[0:16, 0:16], src[16:32, 16:32], src[32:48, 32:48], src[48:64, 48:64]),
        )
        pl.move(right, u)
        pl.matmul(acc, dst, right)
        pl.store(out, acc, [0, 0])


if __name__ == "__main__":
    device = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
    torch.npu.set_device(device)
    torch.manual_seed(42)

    a = torch.full((64, 64), -7.0, dtype=torch.float16, device=device)
    for b in range(4):
        a[b * 16:(b + 1) * 16, b * 16:(b + 1) * 16] = float(b + 1)
    ident = torch.eye(64, dtype=torch.float16, device=device)
    zero = torch.zeros((64, 64), dtype=torch.float16, device=device)
    out = torch.zeros((64, 64), dtype=torch.float32, device=device)

    kernel(a, ident, zero, out)
    torch.npu.synchronize()

    ref = torch.zeros((64, 64), dtype=torch.float32, device=device)
    for b in range(4):
        ref[b * 16:(b + 1) * 16, b * 16:(b + 1) * 16] = a[b * 16:(b + 1) * 16, b * 16:(b + 1) * 16].float()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    print(f"max diff = {(out - ref).abs().max().item()}")
```

### UB数据转置写入L1 Buffer

当左矩阵或右矩阵由Vector计算在UB中产生时，可先通过pypto_pro.language.move将ND转换为NZ，再将结果写入L1 Buffer：

- 不转置时，L1 Buffer Tile使用NZ，shape与UB中的NZ Tile相同。
- 转置时，L1 Buffer Tile使用ZN，shape的两个维度与UB中的NZ Tile互换。源Tile的NZ [R, C]与目的Tile的ZN [C, R]表示相同的物理分形。

| 矩阵 | 是否转置 | UB中的NZ Tile | L1 Buffer Tile |
|---|---|---|---|
| 左矩阵A[M, K] | 否 | shape=[M, K] | shape=[M, K]，NZ |
| 左矩阵A[M, K] | 是 | shape=[K, M] | shape=[M, K]，ZN |
| 右矩阵B[K, N] | 否 | shape=[K, N] | shape=[K, N]，NZ |
| 右矩阵B[K, N] | 是 | shape=[N, K] | shape=[K, N]，ZN |

分块写入L1 Buffer时，可通过offset指定写入位置；源Tile的有效区域必须完整落入目的Tile范围内。

以下示例中，vector_result表示Vector计算产生的[K, M]数据。第一次move将其转换为NZ，第二次move将其转置写入L1 Buffer，得到供左矩阵使用的[M, K]、ZN数据。

```python
import pypto_pro.language as pl

M, K = 64, 128

# 前序Vector计算的输出：UB中的ND [K, M]
vector_result = pl.make_tile(
    pl.TileType(
        shape=[K, M], dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Vec, layout=pl.ND,
    ),
    addr=0x0000,
)

# ND转换为NZ时使用的UB Tile
vector_nz = pl.make_tile(
    pl.TileType(
        shape=[K, M], dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Vec, layout=pl.NZ,
    ),
    addr=0x4000,
)

# 转置后的数据写入L1 Buffer，逻辑shape为[M, K]
lhs_l1 = pl.make_tile(
    pl.TileType(
        shape=[M, K], dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Mat, layout=pl.ZN,
    ),
    addr=0x20000,
)

with pl.section_vector():
    pl.move(vector_nz, vector_result)  # ND [K, M] → NZ [K, M]
    pl.move(lhs_l1, vector_nz)         # NZ [K, M] → ZN [M, K]
```

### 量化参数的使用

```python
# 方式一：scale为编译期常量
# acc:      L0C Buffer中的Tile,   DT_FP32
# vec_tile: UB Tile,    DT_INT8
pl.matmul(acc, q_left, k_right)
pl.move(vec_tile, acc, scale=0.5)        # L0C Buffer -> UB，随路按 0.5 量化为 INT8


# 方式二：scale为运行时标量
# 入参声明为DT_INT32、DT_INT64时，需先把比例编码成float32位模式，当前示例。
# 入参声明为DT_FP32时，直接传比例数值本身，无需编码。
import struct

@pl.jit()
def kernel(..., scale_bits: pl.DT_INT32):
    # ...
    pl.move(vec_tile, acc, scale=scale_bits)

scale_bits = struct.unpack("!I", struct.pack("!f", 0.5))[0]
kernel(..., scale_bits=scale_bits)


# 方式三：scale为Tile类型
# fp_mat:   L1 Buffer中的Tile,      shape [1, 64], DT_INT64
# fp_tile:  Fixpipe Buffer中的Tile, shape [1, 64], DT_INT64
# acc:      L0C Buffer中的Tile,                    DT_INT32
# vec_tile: UB Tile,                     DT_FP16
@pl.jit()
def kernel(..., fp_params: pl.Tensor[[1, 64], pl.DT_INT64]):
    # ...
    pl.load(fp_mat, fp_params, [0, 0])       # GM -> L1
    pl.move(fp_tile, fp_mat)                 # L1 Buffer -> Fixpipe Buffer
    pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.FIX, event_id=1)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.FIX, event_id=1)

    pl.matmul(acc, q_left, k_right)
    pl.move(vec_tile, acc, scale=fp_tile)    # L0C Buffer -> UB，按列独立比例反量化为DT_FP16

# 情况一、Kernel需要DT_INT64，若使用float32的比例张量，需要先进行转换
import torch_npu

scale_value = 2.0
scale_fp32 = torch.ones(1, 64, dtype=torch.float32, device=device) * scale_value
fp_params = torch_npu.npu_trans_quant_param(scale_fp32)

# 情况二、目的Tile数据类型为DT_INT8时，需要将Fixpipe Buffer中的Tile每个INT64元素的bit46置1
def _make_scale_tensor(device: str, scale_values: list) -> torch.Tensor:
    scale_bits_list = []
    for scale_value in scale_values:
        scale_bits = struct.unpack("!I", struct.pack("!f", scale_value))[0]
        scale_bits |= 1 << 46  # signed INT8 flag
        scale_bits_list.append(scale_bits)
    return torch.tensor(scale_bits_list, dtype=torch.int64, device=device).reshape(1, 64)

scale_values = [2.0] * 64
fp_params = _make_scale_tensor(device, scale_values)
```
