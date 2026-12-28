# pypto_pro.language.store

## 产品支持情况

<!-- npu="960" id4 -->
- Ascend 960DT系列产品：支持
<!-- end id4 -->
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

把UB或L0C Buffer中的Tile按绝对元素坐标写回GM，与[pypto_pro.language.load](load.md)对应。数据搬运过程中支持随路ReLU、量化或原子累加等操作。

dst_tensor注解为**NCHW或NCDHW**时走Fixpipe卷积写出路径：Acc矩阵经Fixpipe的nz2dn散列写出，按注解布局排布输出，详见[约束说明](#约束说明)中的卷积写出约束。

配置`order=[0, -1]`时走**卷积反向权值梯度（dw）直存路径**：L0C的FP32累加窗口直接写成NCDHW排布的dw Tensor `[Cout, Cin, Kd, Kh, Kw]`（Tile的行对应Cout，列对应Cin）。二维卷积也可以声明为带NCHW注解的rank-4 `[Cout, Cin, Kh, Kw]` Tensor（相当于Kd固定为1），此时offsets为4项。排布转换由Fixpipe的nz2dn写出完成，全程在Cube核上完成，不需要主机侧再做view/permute。累加窗口一次只写一个卷积核位置的输入通道，由offsets中的Kd、Kh、Kw三项指定该位置，详见[约束说明](#约束说明)中的dw直存约束。

## 函数原型

```python
pypto_pro.language.store(
    dst_tensor: Tensor,
    src_tile: Tile,
    /,
    offsets: Sequence[int],
    *,
    relu_pre_mode: Optional[ReluPreMode] = None,
    scale: Optional[Union[int, float, Tile]] = None,
    order: Optional[List[int]] = None,
    atomic: AtomicType = AtomicType.AtomicNone,
    phase: Optional[STPhase] = None,
    l2_cache_mode: Optional[TStoreL2Hint] = None,
) -> None
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| dst_tensor | 输出 | 目的操作数，Tensor类型，存储空间为GM。支持的数据类型和分形组合详见[约束说明](#约束说明)。注解为NCHW（rank-4）/NCDHW（rank-5）时走Fixpipe卷积写出路径。 |
| src_tile | 输入 | 源操作数，Tile类型，存储空间为UB或L0C Buffer。<br>- UB Tile的首地址须按32字节对齐；<br>- L0C Buffer Tile的首地址须按64字节对齐。<br>- dst_tensor注解为NCHW/NCDHW时src_tile必须为rank-2的L0C Buffer（Acc）Tile。 |
| offsets | 输入 | 表示目的Tensor各维度的绝对元素坐标，整数序列（列表或元组），每项可为整型常量或运行时整型标量表达式，长度须与目的Tensor的维数相同。<br>- 不支持负数。<br>- 对于高维NZ Tensor，最后两项对应M、N方向。 |
| relu_pre_mode | 输入 | 可选，L0C Buffer→GM搬运时是否开启随路ReLU操作，[pypto_pro.language.ReluPreMode](../basic_data_structures/ReluPreMode.md)类型。 |
| scale | 输入 | 可选，是否启用量化功能及设置量化模式下的量化参数，数据在搬出L0C Buffer时由Fixpipe乘以该比例并转换到目的数据类型。不同的传入形式会影响量化粒度，支持如下类型：<br>- **整型或浮点型常量**：先按数值转换为浮点值，再编码为FP32位模式（如scale = 2与scale = 2.0的编码结果相同），适用于整块tile使用同一比例。<br>- **运行时标量表达式**：量化比例在运行时确定，需按数据类型传值。<br>&nbsp;&nbsp;- DT_FP32：直接传原始比例值（如0.5）。<br>&nbsp;&nbsp;- DT_INT32、DT_INT64：传预编码的float32位模式转成的整数（如0.5对应的位模式整数0x3F000000）。<br>- **Tile类型**：每列使用独立比例，需满足以下要求：<br>&nbsp;&nbsp;- target_memory必须为[pypto_pro.language.MemorySpace](../basic_data_structures/MemorySpace.md)枚举的`Scaling`。<br>&nbsp;&nbsp;- shape为[1, N]（列量化），N必须是16的倍数且N ≤ 512。<br>&nbsp;&nbsp;- dtype为DT_INT64。<br>&nbsp;&nbsp;- 目的操作数的Tile数据类型为DT_INT8时，Scaling tile每个DT_INT64元素的bit46需置1，用于选择有符号量化；未置位时L0C Buffer中的负值会被按无符号解读。<br>&nbsp;&nbsp;- 用户需要先把比例数据从GM搬到L1 Buffer，再搬到Scaling，并完成MTE1→FIX同步。 |
| order | 输入 | 可选，维度映射，List[int]类型，指定源Tile各维度对应的目标Tensor维度。<br>- 各维度编号必须在目标Tensor的维度范围内、不能重复。<br>- 仅支持按升序排列。<br>- 省略时对应目标Tensor的最后两个维度。GM分形为NZ时，只能指定为目标Tensor的最后两个维度。<br>- 当Tensor为1维时，不支持传入order参数。<br>- 取值为`[0, -1]`时表示dw直存：Tile的行对应dw的第0维（Cout），列对应其余各维（三维卷积为Cin、Kd、Kh、Kw，二维卷积的rank-4输出为Cin、Kh、Kw），其余含负数的取值均报错。 |
| atomic | 输入 | 可选，原子写模式，[pypto_pro.language.AtomicType](../basic_data_structures/AtomicType.md)类型。<br>- 配置为AtomicAdd时，目的Tensor的数据类型仅支持DT_INT8、DT_FP16、DT_BF16、DT_INT16、DT_FP32、DT_INT32。 |
| phase | 输入 | 可选，unitFlag机制，[pypto_pro.language.STPhase](../basic_data_structures/STPhase.md)类型。 |
| l2_cache_mode | 输入 | 可选，本次GM写入的L2 Cache策略，[pypto_pro.language.TStoreL2Hint](../basic_data_structures/TStoreL2Hint.md)类型。默认使用NormalFirstVictim。 |

## 约束说明

- 卷积写出约束（dst_tensor注解为NCHW/NCDHW时）：

  - src_tile必须为rank-2的Acc（L0C Buffer）Tile，对应pto-isa指令TStoreAccNCHW、TStoreAccNCDHW：Acc矩阵经Fixpipe按注解布局散列写出（nz2dn），tile行沿（N, H, W）枚举连续排布、tile列按C轴步进。
  - offsets按目的Tensor各维元素坐标给出写回起始位置；每维不超过该维大小。
  - order、scale、relu_pre_mode、phase、atomic、l2_cache_mode均不支持，配置时报错。

- dw直存约束（`order=[0, -1]`时）：

  - src_tile必须为rank-2的Acc（L0C Buffer）Tile，数据类型为**DT_FP32**，形状为`[m_l0, n_l0]`；`m_l0`和`n_l0`必须是编译期常量，且都是16的正整数倍。
  - dst_tensor必须为**带NCDHW注解**的rank-5 `[Cout, Cin, Kd, Kh, Kw]`Tensor，或二维卷积时**带NCHW注解**的rank-4 `[Cout, Cin, Kh, Kw]`Tensor（相当于Kd固定为1），数据类型为DT_FP16/DT_BF16。NCDHW按行主序排布，无法容纳矩阵乘结果按16补齐的部分，因此声明的shape须为补齐后的范围（`Cout`为16的倍数、`Cin`为C0的倍数），计算完成后再切出逻辑范围。
  - N窗口只覆盖一个卷积核位置的输入通道：`n_l0 <= Cin`且为C0的倍数，由offsets中的Kd、Kh、Kw三项指定该卷积核位置。一次矩阵乘算出的全部`Kh×Kw`个卷积核位置（img2col按`kernel=[Kh, Kw]`展开得到的`[Cout, Cin1×Kh×Kw×C0]`累加窗口）不能走这条路径，应写入rank-2的NZ Tensor，写法见[调用示例](#调用示例)。
  - offsets按`[Cout, Cin, Kd, Kh, Kw]`（二维卷积的rank-4输出为`[Cout, Cin, Kh, Kw]`）给出写回起始位置：Cout方向的offset加上`m_l0`不能超过`Cout`；Cin方向的offset须为C0的倍数；Kd、Kh、Kw方向的offset须在对应维度的范围内。
  - scale、relu_pre_mode、phase、atomic、l2_cache_mode均不支持，配置时报错。

- 数据类型和分形要求

  | 源 → 目的 | 分形要求 | 数据类型要求 |
  |---|---|---|
  | UB → GM | 源与目的分形必须相同，支持ND、DN、NZ。 | 源与目的数据类型位宽必须相同，支持DT_INT8、DT_UINT8、DT_FP16、DT_BF16、DT_INT16、DT_UINT16、DT_FP32、DT_INT32、DT_UINT32、DT_INT64、DT_UINT64、DT_FP8E8M0、DT_FP8E4M3FN、DT_FP8E5M2、DT_HF8、DT_FP4E2M1、DT_FP4E1M2。 |
  | L0C Buffer → GM（不配置scale） | NZ → ND，NZ → NZ。 | 支持DT_FP32 → DT_FP32/DT_FP16/DT_BF16，以及DT_INT32 → DT_INT32/DT_FP16/DT_BF16。 |
  | L0C Buffer → GM（配置scale） | NZ → ND，NZ → NZ。 | 支持DT_FP32 → DT_INT8/DT_UINT8/DT_HF8/DT_FP8E4M3FN/DT_FP16/DT_BF16/DT_FP32，以及DT_INT32 → DT_INT8/DT_UINT8/DT_FP16/DT_BF16。 |

- GM NZ布局：其物理排布、分形轴和完整Tensor的shape约束见[Layout](../basic_data_structures/Layout.md)。store还需满足以下NZ搬运约束：
    - TileShape和valid M/N须满足M按16、N按目标Tensor dtype对应的C0对齐，N方向offset也须按C0对齐。
    - L0C Buffer中的Tile直接写回GM时，若一次写入多个N分形（valid N大于C0），写回范围须覆盖目标Tensor完整的NZ物理M轴。若部分M跨多个N分形时，需先搬到UB，再从UB写回GM。

- 接口不会自动清零目标Tensor。首次累加前，调用方必须将目标区域初始化为零或预期的累加初值。

- 多核同时累加同一目标地址时，每次更新具有原子性。由于浮点加法不满足结合律，更新顺序不同时结果可能存在微小差异。

## 返回值说明

无。

## 调用示例

### UB写回GM

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def add_kernel(
    a: pl.Tensor[[64, 64], pl.DT_FP16],
    b: pl.Tensor[[64, 64], pl.DT_FP16],
    out: pl.Tensor[[64, 64], pl.DT_FP16],
):
    tt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    tile_a = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    tile_b = pl.make_tile_group(type=tt, addrs=0x4000, mutex_ids=[1])
    tile_out = pl.make_tile_group(type=tt, addrs=0x8000, mutex_ids=[2])

    with pl.section_vector():
        cur_a = tile_a.current()
        cur_b = tile_b.current()
        cur_out = tile_out.current()
        pl.load(cur_a, a, [0, 0])
        pl.load(cur_b, b, [0, 0])
        pl.add(cur_out, cur_a, cur_b)
        pl.store(out, cur_out, [0, 0])
```

### 卷积反向权值梯度（dw）直存

配合[pypto_pro.language.move](move.md)的de/dy转置折叠与[pypto_pro.language.img2col](img2col.md)的B矩阵展开，把dw累加窗口直接按NCDHW排布写回dw Tensor。下面的例子对每个卷积核位置各做一次矩阵乘：x的窗口按卷积核位置错开，offsets中的后两项指定写回的卷积核位置。

```python
import pypto_pro.language as pl
import torch_npu  # noqa: F401 -- 注册npu后端

C0 = 16  # fp16：32 字节 / 2 字节


@pl.jit(auto_mutex=True)
def dw_kernel(
        dedy: pl.Tensor[[1, 16, 5, 16], pl.DT_FP16, pl.NCHW],
        x: pl.Tensor[[1, 16, 6, 17], pl.DT_FP16, pl.NCHW],    # x四周补一圈0后的形状
        dw: pl.Tensor[[16, 16, 1, 2, 2], pl.DT_FP16, pl.NCDHW],  # 二维卷积的Kd为1
):
    dy_l1_type = pl.TileType(shape=[1, 1, 5, 16, C0], dtype=pl.DT_FP16,
                              target_memory=pl.MemorySpace.Mat, layout=pl.NC1HWC0)
    x_l1_type = pl.TileType(shape=[1, 1, 5, 16, C0], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Mat, layout=pl.NC1HWC0)
    a_l0_type = pl.TileType(shape=[16, 80], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Left, layout=pl.NZ)
    b_l0_type = pl.TileType(shape=[80, 16], dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Right, layout=pl.ZN)
    c_l0_type = pl.TileType(shape=[16, 16], dtype=pl.DT_FP32,
                            target_memory=pl.MemorySpace.Acc, layout=pl.NZ)
    cfg = pl.Img2ColConfig(kernel=[1, 1], stride=[1, 1], dilation=[1, 1],
                           padding=[0, 0, 0, 0])
    dy_l1 = pl.make_tile_group(type=dy_l1_type, addrs=0x00000, depth=2, mutex_ids="auto")
    x_l1 = pl.make_tile_group(type=x_l1_type, addrs=0x10000, depth=2, mutex_ids="auto")
    a_l0 = pl.make_tile_group(type=a_l0_type, addrs=0x00000, depth=2, mutex_ids="auto")
    b_l0 = pl.make_tile_group(type=b_l0_type, addrs=0x08000, depth=2, mutex_ids="auto")
    c_l0 = pl.make_tile_group(type=c_l0_type, addrs=0x00000, depth=2, mutex_ids="auto")
    with pl.section_cube():
        for kh_i in pl.range(2):
            for kw_i in pl.range(2):
                dy = dy_l1.next()
                xx = x_l1.next()
                a = a_l0.next()
                b = b_l0.next()
                c = c_l0.next()
                pl.load(dy, dedy, [0, 0, 0, 0])
                pl.load(xx, x, [0, 0, kh_i, kw_i])              # x的窗口按卷积核位置错开
                pl.move(a, dy, [0, 0], transpose=True)          # NC1HWC0 -> L0A转置折叠
                pl.img2col(b, xx, config=cfg, pos_m=0, pos_k=0)  # 展开落L0B（B矩阵）
                pl.matmul(c, a, b)                               # 每个卷积核位置做一次矩阵乘
                pl.store(dw, c, [0, 0, 0, kh_i, kw_i], order=[0, -1])  # offsets的后两项指定卷积核位置
```

一次矩阵乘算出全部`Kh×Kw`个卷积核位置时，累加窗口是`[Cout, Cin1×Kh×Kw×C0]`，不能用`order=[0, -1]`写回。这时把dw声明为rank-2的NZ Tensor，用普通的store写出，框架生成一条TSTORE指令：

```python
dw: pl.Tensor[[16, 64], pl.DT_FP16, pl.NZ],    # [Cout, Cin1*Kh*Kw*C0]，Cout和Cin按16补齐
# ... img2col按kernel=[2, 2]展开，c为[16, 64]的累加窗口，一次算出全部4个卷积核位置
pl.matmul(c, a, b)
pl.store(dw, c, [0, 0])                        # 列偏移 = 通道块序号 × Kh×Kw×C0
```

写出的数据在内存中按`[Cin1×Kh×Kw, Cout1, 16, 16]`排列，即权重的分形（FRACTAL_Z）排布形式。这种写回一次须写出Tensor的全部行（上例中Cout为16），或者一次不超过16列；Cout更大时，需要把全部输出通道放进同一个累加窗口，窗口大小受L0C容量的限制。
