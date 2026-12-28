# pypto_pro.language.load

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

将GM Tensor中的数据搬入L1 Buffer或UB中的Tile。offsets按Tensor各维的绝对元素坐标指定搬运起始位置；Tensor维数大于Tile维数时，可通过order指定Tile的两个维度与Tensor维度的对应关系，并控制是否转置。

dst_tile为**卷积Tile（ConvTile）**时走卷积搬运路径：src_tensor须为注解了NCHW（rank-4 ``[N, C, H, W]``）或NCDHW（rank-5 ``[N, C, D, H, W]``）的框架原生GM Tensor，搬运与格式转换由DMA在MTE2路径一次完成，详见[约束说明](#约束说明)中的卷积搬运约束。

卷积搬运路径中，dst_tile的layout为NC1HW1HW0C0或NDC1HW1HW0C0时，特征图窗口按矩阵乘所需的分形格式一次搬入：窗口内的输出位置每16个为一组，组内各通道连续排列，窗口内的全部通道由一次搬运完成。搬入后的Tile可作为[pypto_pro.language.move](move.md)的源，折叠为卷积反向dw的A矩阵，无需在主机侧对通道数和位置数做补齐。

如果需要按Tile块编号指定搬运位置，使用[pypto_pro.language.load_tile](load_tile.md)。

## 函数原型

```python
pypto_pro.language.load(
    dst_tile: Tile,
    src_tensor: Tensor,
    /,
    offsets: Sequence[int],
    *,
    order: Optional[List[int]] = None,
    l2_cache_mode: Optional[TLoadL2Hint] = None,
) -> None
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| dst_tile | 输出 | 目的操作数，Tile类型，存储空间为L1 Buffer或UB，首地址必须按32字节对齐。接口按照该Tile的valid_shape搬运数据。支持的数据类型和分形组合详见[约束说明](#约束说明)。dst_tile为ConvTile时须在L1（Mat），布局由[pypto_pro.language.TileType](../basic_data_structures/TileType.md)的layout指定，有效形状支持pypto_pro.language.set_validshape设置。 |
| src_tensor | 输入 | 源操作数，Tensor类型，存储空间为GM。支持的数据类型和分形组合详见[约束说明](#约束说明)。dst_tile为ConvTile时，src_tensor须为NCHW/NCDHW注解的框架原生Tensor。 |
| offsets | 输入 | 表示源Tensor各维度的绝对元素坐标，整数序列（列表或元组），每项可为整型常量或运行时整型标量表达式，长度须与源Tensor的维数相同。<br>- 不支持负数。<br>- 未被order选中的维度使用对应值固定下标。<br>- 搬运起始位置必须位于源Tensor的shape范围内；边界Tile可通过pypto_pro.language.set_validshape设置有效形状，保证有效搬运范围不越过源Tensor边界。<br>- 例如，offsets=[64, 0]表示从二维Tensor的第64行、第0列开始搬运。 |
| order | 输入 | 可选，维度映射，长度为2或3的编译期整数列表。所有维度索引必须互不重复且位于src_tensor的维度范围内。<br>- 普通两轴搬运中，列表中的第i项表示dst_tile第i维对应src_tensor的维度。升序表示不转置，例如order=[0, 1]；降序表示转置，例如order=[1, 0]。<br>- 普通Tensor不设置order时，dst_tile默认对应src_tensor的最后两个维度，即[ndim - 2, ndim - 1]，且不转置。<br>- 搬运DT_FP8E8M0类型的MXFP8/MXFP4量化系数时，src_tensor的最后一维是物理phase轴，不能在order中选择；不设置order时，默认对应phase轴之前的两个维度，即[ndim - 3, ndim - 2]。<br>- GM ND Tensor搬入L1 Buffer时，也可显式指定三个轴索引，将两个源轴合并为一个Tile轴，详见[约束说明](#约束说明)中的三轴合并搬入L1 Buffer约束。<br>- 当Tensor为1维时，不支持传入order参数。 |
| l2_cache_mode | 输入 | 可选，本次GM读取的L2 Cache策略，[pypto_pro.language.TLoadL2Hint](../basic_data_structures/TLoadL2Hint.md)类型。默认使用NormalFirstVictim。<br>- GM → UB：支持NormalFirstVictim、NormalLastVictim、NormalPersistent、NotAllocKeep、NotAllocClean、NotAllocDrop。<br>- GM → L1 Buffer：支持NormalFirstVictim、NormalLastVictim、NormalPersistent、NotAllocKeep。 |

## 约束说明

<!-- npu="960" id6 -->
- Ascend 960DT系列产品当前不支持卷积Tile（ConvTile）。
<!-- end id6 -->

- 数据类型及分形约束：

  | 源 → 目的 | 分形要求 | 数据类型要求 |
  |---|---|---|
  | GM → UB | 源与目的分形必须相同，支持ND、DN、NZ。 | 源与目的数据类型位宽必须相同，支持DT_INT8、DT_UINT8、DT_FP16、DT_BF16、DT_INT16、DT_UINT16、DT_FP32、DT_INT32、DT_UINT32、DT_INT64、DT_UINT64、DT_FP8E8M0、DT_FP8E4M3FN、DT_FP8E5M2、DT_HF8、DT_FP4E2M1、DT_FP4E1M2。 |
  | GM → L1 Buffer | ND → NZ。 | 源与目的数据类型必须相同，支持DT_INT8、DT_UINT8、DT_FP16、DT_BF16、DT_INT16、DT_UINT16、DT_FP32、DT_INT32、DT_UINT32、DT_FP8E8M0、DT_FP8E4M3FN、DT_FP8E5M2、DT_HF8、DT_FP4E2M1、DT_FP4E1M2。 |
  | GM → L1 Buffer | DN → NZ。 | 源与目的数据类型必须相同，支持DT_INT8、DT_UINT8、DT_FP16、DT_BF16、DT_INT16、DT_UINT16、DT_FP32、DT_INT32、DT_UINT32、DT_FP8E8M0、DT_FP8E4M3FN、DT_FP8E5M2、DT_HF8。 |
  | GM → L1 Buffer | DN → ZN、NZ → NZ。 | 源与目的数据类型必须相同，支持DT_INT8、DT_UINT8、DT_FP16、DT_BF16、DT_INT16、DT_UINT16、DT_FP32、DT_INT32、DT_UINT32、DT_INT64、DT_UINT64、DT_FP8E8M0、DT_FP8E4M3FN、DT_FP8E5M2、DT_HF8、DT_FP4E2M1、DT_FP4E1M2。 |
  | GM → L1 Buffer | ND → ND。 | 源与目的数据类型必须相同，支持DT_INT8、DT_UINT8、DT_FP16、DT_BF16、DT_INT16、DT_UINT16、DT_FP32、DT_INT32、DT_UINT32、DT_INT64、DT_UINT64。 |
  | GM → L1 Buffer | DN → DN。目的Tile的最后一维大于1时，须指定降序order（如order=[1, 0]）。最后一维为1时，若目的Tile行维映射到的源Tensor轴的stride为1，可省略order。 | 源与目的数据类型必须相同，支持DT_INT8、DT_UINT8、DT_FP16、DT_BF16、DT_INT16、DT_UINT16、DT_FP32、DT_INT32、DT_UINT32、DT_INT64、DT_UINT64。 |
  | GM → L1 Buffer | ND/DN → ZZ/NN，仅用于pypto_pro.language.matmul_mx或pypto_pro.language.matmul_mx_acc的量化系数搬运。 | 源与目的数据类型必须为DT_FP8E8M0。 |
  | GM → L1 Buffer（ConvTile） | NCHW → NC1HWC0 / NC1HW1HW0C0 / FRACTAL_Z；NCDHW → NDC1HWC0 / NDC1HW1HW0C0 / FRACTAL_Z_3D。 | 源与目的数据类型必须相同，支持DT_INT8、DT_UINT8、DT_INT16、DT_UINT16、DT_INT32、DT_UINT32、DT_FP8E4M3FN、DT_FP8E5M2、DT_FP16、DT_BF16、DT_FP32；目的Tile布局为NC1HW1HW0C0、NDC1HW1HW0C0时，仅支持DT_FP16、DT_BF16。 |

  <!-- npu="960" id4 -->
  Ascend 960DT系列产品：除上表所列组合外，还支持以下搬运，均用于pypto_pro.language.matmul_mx或pypto_pro.language.matmul_mx_acc的HiFloat4权重和量化系数：

  | 源 → 目的 | 分形要求 | 数据类型要求 |
  |---|---|---|
  | GM → L1 Buffer | ND → NZ。 | 源与目的数据类型必须相同，支持DT_HF4。 |
  | GM → L1 Buffer | DN → ZN。 | 源与目的数据类型必须相同，支持DT_HF4。 |
  | GM → L1 Buffer | NZ → NZ。 | 源与目的数据类型必须相同，支持DT_HF4。 |
  | GM → L1 Buffer | HIF4_SCALE_ND → ZZ。 | 源数据类型为DT_HF4_SCALE，目的数据类型为DT_UINT8。 |
  | GM → L1 Buffer | HIF4_SCALE_DN → NN。 | 源数据类型为DT_HF4_SCALE，目的数据类型为DT_UINT8。 |
  | GM → L1 Buffer | HIF4_A_ZZ → ZZ。 | 源与目的数据类型必须相同，支持DT_UINT8。 |
  | GM → L1 Buffer | HIF4_B_NN → NN。 | 源与目的数据类型必须相同，支持DT_UINT8。 |

  - 搬运量化系数时，目的Tile的fractal为32。
  - 源Tensor的layout为HIF4_SCALE_ND、HIF4_SCALE_DN、HIF4_A_ZZ和HIF4_B_NN时，不支持通过降序order转置。
  <!-- end id4 -->

- NZ搬运约束：

  - src_tensor声明为NZ时，dst_tile必须为NZ，且只支持从src_tensor的最后两个维度正序搬运，不支持通过降序order转置。NZ的物理排布和Tensor shape约束详见[Layout](../basic_data_structures/Layout.md)。
  - dst_tile的shape和valid_shape中，M必须按16对齐，N必须按src_tensor数据类型对应的C0对齐；N方向的offset也必须按C0对齐。

- 卷积搬运约束（dst_tile为ConvTile时）：

  - dst_tile的layout决定搬运解释：NC1HWC0、NC1HW1HW0C0、FRACTAL_Z加载NCHW源（rank-4 `[N, C, H, W]`）；NDC1HWC0、NDC1HW1HW0C0、FRACTAL_Z_3D加载NCDHW源（rank-5 `[N, C, D, H, W]`）。格式转换由MTE2的DMA在搬运中完成。
  - 不支持order参数；l2_cache_mode可正常使用。
  - ConvTile的有效形状已适配pypto_pro.language.set_validshape，可设置有效搬运范围；源与目的数据类型必须一致。
  - 读取范围不超出源Tensor：窗口到达源Tensor边界时，实际读取的范围被限制在源Tensor以内，不会读取越界数据。NC1HWC0、NDC1HWC0按通道、D、H、W各维分别限制；NC1HW1HW0C0按通道和输出行限制，NDC1HW1HW0C0按通道、D和输出行限制。未被本次搬运写入的位置保留dst_tile中原有的内容；dst_tile的layout为NC1HW1HW0C0或NDC1HW1HW0C0时除外，框架会在搬运前自动清零，见下文。其他layout不会清零。以这些layout加载的Tile如果只使用窗口中落在源Tensor内的部分，可用pypto_pro.language.set_validshape把有效形状设为这部分，后续的pypto_pro.language.img2col通过padding参数把有效形状之外的位置按0处理。
  - NC1HW1HW0C0、NDC1HW1HW0C0约束：
    - dst_tile按整行存放，形状分别为`[N, C1, HoWo/16, 16, C0]`和`[N, D, C1, HoWo/16, 16, C0]`（Ho、Wo为输出的高和宽，HoWo为输出位置总数），其中`HoWo/16`为窗口可容纳的输出位置组数，每组16个位置，Tile可容纳的位置总数为`HoWo/16 × 16`。
    - 源Tensor的宽度W须为编译期常量。Tile可容纳的位置总数不小于W时，每次搬运读取连续的整行，行数为该总数除以W向下取整，且不超过源Tensor中剩余的行数；该总数小于W时，每次只读取一行中的部分位置，起始位置由offsets指定，个数不超过该总数。
    - 搬入的数据作为pypto_pro.language.move的源时，数据类型须为DT_FP16或DT_BF16。
    - 框架在每次搬运前自动将dst_tile的全部元素清零，窗口之外未被写入的位置因此为0，源Tensor无需做边界补零。
  - ConvTile搬运对应pto-isa指令：TLoadNCHW、TLoadNCHW2FractalZ、TLoadNCHW2NC1HW1HW0C0、TLoadNCDHW2NDC1HWC0、TLoadNCDHW2NDC1HW1HW0C0、TLoadNCDHW2FractalZ3D。

- MX矩阵乘量化系数搬运约束：

  - MXFP8/MXFP4量化系数（DT_FP8E8M0）：仅支持将DT_FP8E8M0的src_tensor搬入fractal为32、布局为ZZ或NN的L1 Buffer Tile，并作为pypto_pro.language.matmul_mx或pypto_pro.language.matmul_mx_acc的量化系数使用。
  - MXFP8/MXFP4量化系数（DT_FP8E8M0）：src_tensor的维数必须大于等于3，最后一维为长度等于2的物理phase轴，offsets中phase轴对应的偏移必须为0。显式设置order时，不能选择phase轴。
  - HiFloat4量化系数（DT_HF4_SCALE/DT_UINT8）的搬运约束见上方960DT约束及[matmul_mx](../cube_computation/matmul_mx.md)、[Layout](../basic_data_structures/Layout.md)。

- Tile地址复用约束：

  开启auto_mutex时，如果连续两次pypto_pro.language.load写入同一个UB或L1 Buffer地址，且两次搬运之间没有操作读取前一次搬入的数据，需要在两次搬运之间调用[pypto_pro.language.system.bar_mte2](../synchronization/bar_mte2.md)。pypto_pro.language.system.bar_mte2仅保证两次写操作的先后顺序；如果后续仍需使用前一次搬入的数据，应在复用地址前先读取或复制该数据。

- 三轴合并搬入L1 Buffer约束：

    - 对于GM中的ND Tensor `x[B, S, N, G, D]`，如果内轴是[S,D]， 由于G轴的间隔，导致常规搬运需要搬运N*G次[S,D]。如果S比较小，那么搬运的效率是不高的。对于G轴不是batch轴的场景：
    三轴`order`可以在搬入L1 Buffer的同时，将选中的S、G轴按`r = s * G + g`合并。
    源Tensor视图保持五维，搬运使用两个源轴各自的stride。

    - 通过[pypto_pro.language.make_tensor](../resource_management/make_tensor.md)进行视图合轴时，
    仅改变shape和stride，不搬运数据；待合并的相邻维度必须连续且不存在间隔，合并后Tensor视图的维数降低。
    例如，合并外层轴与内层轴时，需满足`stride(外层轴) = 内层轴长度 × stride(内层轴)`。
    三轴`order`则在搬运过程中收集两个源轴的数据，允许轴之间存在间隔，源Tensor视图的维数保持不变。

    | order | 目标Tile | 元素对应关系 |
    |---|---|---|
    | `[1, 3, 4]` | NZ，形状`[M, K]` | `dst[r, c] = x[b, s0 + r // G, h, r % G, k0 + c]` |
    | `[4, 3, 1]` | ZN，形状`[K, M]` | `dst[c, r] = x[b, s0 + r // G, h, r % G, k0 + c]` |

    - 反序形式保持合并轴内部的S、G顺序，只交换目标矩阵的两个轴。
    NZ `[M, K]`与ZN `[K, M]`对应相同的字节排布，因此两种形式使用相同的数据搬运，后续搬入L0时按目标布局读取。
    - 三个轴索引必须互不重复且在源Tensor范围内，仅接受严格升序或其完整反序。
    升序中的最后一个轴必须是源Tensor最内层轴，列stride必须为编译期常量1。
    升序形式要求NZ目标，反序形式要求ZN目标。
    - 升序中的中间轴长度G必须为正数，该轴的offset必须为编译期常量0。
    源、目标dtype必须相同，且元素位宽为8、16或32位，并满足上文数据类型要求。
    - 声明的合并轴长度M必须为编译期常量，范围为`[1, 65535]`。
    M不要求被G整除，静态与动态G均支持部分矩阵，也支持G大于M的情况。
    - `pl.set_validshape`限制本次搬运的有效范围，设置方法见[搬运尾块](#搬运尾块)。
    完整矩阵搬运后，如有剩余行，会再搬入一个部分矩阵；反序形式的合并轴对应Tile的有效列数。
    调用者须保证有效范围为正且不超过声明的Tile形状，并保证源Tensor覆盖全部请求元素。
    - 三轴形式当前不支持Vec（UB）、`load_tile`或`store`。
    Vector场景需要先将选中的GM数据搬入正确的UB位置，再使用`reinterpret`调整视图。
    `reinterpret`本身不会收集分散的GM数据。

    - 如果循环使用`S_step = M_TILE // G`推进S轴，仍需保证`M_TILE % G == 0`，否则相邻窗口会重叠。
    单次load支持部分矩阵，并不意味着上述循环能够正确覆盖整个Tensor。

- 普通ND Tensor搬入UB或L1 Buffer时，连续搬运轴的stride必须为1。

## 返回值说明

无。

## 调用示例

### 按绝对元素坐标搬运

将输入Tensor中行索引为64～127的数据搬入UB Tile，计算后写入输出Tensor中行索引为0～63的位置。

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def load_kernel(
    x: pl.Tensor[[128, 64], pl.DT_FP16],
    out: pl.Tensor[[64, 64], pl.DT_FP16],
):
    tile_type = pl.TileType(
        shape=[64, 64],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Vec,
    )
    x_tile = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0])
    out_tile = pl.make_tile_group(type=tile_type, addrs=0x2000, mutex_ids=[1])

    with pl.section_vector():
        current_x = x_tile.current()
        current_out = out_tile.current()
        pl.load(current_x, x, [64, 0])
        pl.add(current_out, current_x, current_x)
        pl.store(out, current_out, [0, 0])
```

### 从高维Tensor中选择维度搬运

高维Tensor的维度映射方式如下。

| Tensor shape | Tile对应的Tensor维度 | order | offsets示例 |
|---|---|---|---|
| [B, N, S, D] | S、D | 不设置，默认值为[2, 3] | [b, n, s_offset, 0] |
| [B, S, N, D] | S、D | [1, 3] | [b, s_offset, n, 0] |

以下示例显式设置order=[1, 3]，offsets中的第0项和第2项分别固定B、N的下标。

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def load_high_dim_kernel(
    x: pl.Tensor[[2, 64, 8, 128], pl.DT_FP16],
    out: pl.Tensor[[2, 64, 8, 128], pl.DT_FP16],
):
    tile_type = pl.TileType(
        shape=[64, 128],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Vec,
    )
    x_tile = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0])
    out_tile = pl.make_tile_group(type=tile_type, addrs=0x4000, mutex_ids=[1])

    with pl.section_vector():
        current_x = x_tile.current()
        current_out = out_tile.current()
        # 固定B=1、N=3，从S=0、D=0开始搬运。
        pl.load(current_x, x, [1, 0, 3, 0], order=[1, 3])
        pl.add(current_out, current_x, current_x)
        pl.store(out, current_out, [1, 0, 3, 0], order=[1, 3])
```

### Cube侧转置搬运

Cube计算中，左矩阵搬入L0A Buffer时使用shape=[M, K]、NZ，右矩阵搬入L0B Buffer时使用shape=[K, N]、ZN。L1 Buffer Tile的shape需要与对应的L0A Buffer或L0B Buffer Tile一致；从普通ND GM Tensor搬入L1 Buffer时，是否转置由order和L1 Buffer Tile的分形共同决定。

| 矩阵 | 是否转置 | GM Tensor shape | L1 Buffer Tile | order |
|---|---|---|---|---|
| 左矩阵A[M, K] | 否 | [M, K] | shape=[M, K]，NZ | 不设置，默认值为[0, 1] |
| 左矩阵A[M, K] | 是 | [K, M] | shape=[M, K]，ZN | [1, 0] |
| 右矩阵B[K, N] | 否 | [K, N] | shape=[K, N]，NZ | 不设置，默认值为[0, 1] |
| 右矩阵B[K, N] | 是 | [N, K] | shape=[K, N]，ZN | [1, 0] |

order=[1, 0]表示Tile的第0维对应Tensor的第1维、Tile的第1维对应Tensor的第0维，搬运时执行转置。

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def load_left_transpose_kernel(a_transposed: pl.Tensor[[128, 64], pl.DT_FP16]):
    tile_type = pl.TileType(
        shape=[64, 128],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Mat,
        layout=pl.ZN,
    )
    a_l1 = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0])

    with pl.section_cube():
        pl.load(a_l1.current(), a_transposed, [0, 0], order=[1, 0])
```

### 卷积特征图窗口按分形格式搬入

将NCHW Tensor中16个通道、64个输出位置的窗口按NC1HW1HW0C0一次搬入L1 Buffer，再折叠为卷积反向dw的A矩阵。dedy未做边界补零，窗口不足一个Tile时，未写入的位置为0。

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def load_fractal_kernel(
    dedy: pl.Tensor[[1, 16, 4, 16], pl.DT_FP16, pl.NCHW],
):
    # NC1HW1HW0C0：[N, C1, HoWo/16, 16, C0]，64个输出位置占4组
    dy_type = pl.TileType(
        shape=[1, 1, 4, 16, 16],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Mat,
        layout=pl.NC1HW1HW0C0,
    )
    # dw的A矩阵[Cout, HoWo]
    a_type = pl.TileType(
        shape=[16, 64],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Left,
        layout=pl.NZ,
    )
    dy_l1 = pl.make_tile_group(type=dy_type, addrs=0x00000, mutex_ids=[0])
    a_l0 = pl.make_tile_group(type=a_type, addrs=0x00000, mutex_ids=[1])

    with pl.section_cube():
        dy = dy_l1.current()
        a = a_l0.current()
        # 全部16个通道由一次搬运写入，框架在搬运前自动清零Tile
        pl.load(dy, dedy, [0, 0, 0, 0])
        pl.move(a, dy, [0, 0], transpose=True)
```

### 搬运尾块

输入Tensor的剩余数据小于Tile的shape时，需要根据后续操作是否读取无效区域分别处理：

- pypto_pro.language.set_validshape用于设置当前Tile的有效形状，使pypto_pro.language.load仅搬运valid_shape范围内的数据，避免越界读取GM。
- 如果后续操作会读取valid_shape以外的区域，例如归约或矩阵乘，需要在TileType中设置pad，并调用pypto_pro.language.fillpad将无效区域填充为安全值。求和时填充zero，取最大值或softmax时填充min，取最小值时填充max。

#### 后续操作不读取无效区域

以下示例只将尾块写回GM，后续操作不会读取无效区域，因此不需要调用pypto_pro.language.fillpad。

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def load_tail_kernel(
    x: pl.Tensor[[70, 128], pl.DT_FP16],
    out: pl.Tensor[[70, 128], pl.DT_FP16],
):
    tile_type = pl.TileType(
        shape=[64, 128],
        valid_shape=[-1, -1],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Vec,
    )
    x_tile = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0])

    with pl.section_vector():
        current_x = x_tile.current()
        pl.set_validshape(current_x, [6, 128])
        pl.load(current_x, x, [64, 0])
        pl.store(out, current_x, [64, 0])
```

#### 后续操作读取无效区域

后续操作会读取整个Tile时，需要把有效数据搬入带动态valid_shape的源Tile，再通过pypto_pro.language.fillpad写入配置了pad的目的Tile。以下示例将输入Tensor末尾6行搬入Tile，并把其余区域填充为0；补零后的Tile可用于求和等需要读取整个Tile的操作。

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def load_tail_with_padding_kernel(
    x: pl.Tensor[[70, 128], pl.DT_FP16],
    padded_out: pl.Tensor[[64, 128], pl.DT_FP16],
):
    src_type = pl.TileType(
        shape=[64, 128],
        valid_shape=[-1, -1],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Vec,
    )
    padded_type = pl.TileType(
        shape=[64, 128],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Vec,
        pad=pl.TilePad.zero,
    )
    src_tile = pl.make_tile_group(type=src_type, addrs=0x0000, mutex_ids=[0])
    padded_tile = pl.make_tile_group(type=padded_type, addrs=0x4000, mutex_ids=[1])

    with pl.section_vector():
        current_src = src_tile.current()
        current_padded = padded_tile.current()
        pl.set_validshape(current_src, [6, 128])
        pl.load(current_src, x, [64, 0])
        pl.fillpad(current_padded, current_src)
        pl.store(padded_out, current_padded, [0, 0])
```

多核任务中尾块数量、有效形状和任务索引的计算方法，详见[尾块处理](../../../../guide/programming_guide/pro/development/tiling/multi_core_tiling.md#尾块处理)。

### 复用Tile地址

开启auto_mutex并连续复用同一个UB或L1 Buffer地址时，根据前一次搬入的数据是否已经被读取决定是否需要手动同步。

```python
import pypto_pro.language as pl


# 前一次搬入的数据未被读取：复用地址前需要等待MTE2搬运完成。
pl.load(input_tile, x, [0, 0])
pl.system.bar_mte2()
pl.load(input_tile, x, [64, 0])

# 前一次搬入的数据已被Vector计算读取：数据依赖已经建立同步，
# 下一次搬运可以直接复用input_tile的地址。
pl.load(input_tile, x, [0, 0])
pl.add(output_tile, input_tile, input_tile)
pl.load(input_tile, x, [64, 0])
```

### 三轴合并搬运

对于shape为[1, 4, 2, 12, 128]的tensor，其中4和128分别对应矩阵计算的M和K轴。
一般我们直接用:`pl.load(nz.current(), x, [0, 0, 0, 0, 0], order=[1, 4])`搬运 4 * 128的数据进行计算。
但是这样效率太低。如果确定12这根轴不是Batch轴，那么可以将12和4进行合轴搬运来提升搬运效率。

```python
import pypto_pro.language as pl

@pl.jit(auto_mutex=True)
def load_merged_rows(x: pl.Tensor[[1, 4, 2, 12, 128], pl.DT_FP16]):
    nz = pl.make_tile_group(
        type=pl.TileType(shape=[48, 128], dtype=pl.DT_FP16,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x0000, mutex_ids=[0])
    # 也可以启用转置搬运，通过order的逆序实现
    zn = pl.make_tile_group(
        type=pl.TileType(shape=[128, 48], dtype=pl.DT_FP16,
                         target_memory=pl.MemorySpace.Mat, layout=pl.ZN),
        addrs=0x4000, mutex_ids=[1])
    with pl.section_cube():
        pl.load(nz.current(), x, [0, 0, 0, 0, 0], order=[1, 3, 4])
        pl.load(zn.current(), x, [0, 0, 0, 0, 0], order=[4, 3, 1])
```
