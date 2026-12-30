# pypto_pro.language.load_extent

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

将GM Tensor中的数据搬入L1 Buffer中的**卷积Tile（ConvTile）**，并通过extent显式指定源Tensor各维度需要搬运的元素个数。与[pypto_pro.language.load](load.md)相比，本接口不支持order和l2_cache_mode参数，且dst_tile仅支持卷积Tile；搬运到普通Tile时，请使用pypto_pro.language.load。

extent作为GM侧各维度的搬运窗口，不再由dst_tile的Shape推导；数据在L1 Buffer中仍按dst_tile的valid_shape打包。卷积反向等场景下，需要搬运的数据范围与由dst_tile的Shape推导出的搬运范围不一致时（例如通道数不是C0的整数倍，或同一个Tile需要按不同的范围搬运），可以使用本接口。

## 函数原型

```python
pypto_pro.language.load_extent(
    dst_tile: Tile,
    src_tensor: Tensor,
    /,
    offsets: Sequence[int],
    extent: Sequence[int],
) -> None
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| dst_tile | 输出 | 目的操作数，卷积Tile（ConvTile）类型，存储空间为L1 Buffer，首地址必须按32字节对齐。布局由[pypto_pro.language.TileType](../basic_data_structures/TileType.md)的layout指定。支持的数据类型和分形组合详见[约束说明](#约束说明)。 |
| src_tensor | 输入 | 源操作数，Tensor类型，存储空间为GM。src_tensor须为rank-4 ``[N, C, H, W]``（NCHW）或rank-5 ``[N, C, D, H, W]``（NCDHW）的框架原生Tensor，且数据已按该布局排布。支持的数据类型和分形组合详见[约束说明](#约束说明)。 |
| offsets | 输入 | 表示源Tensor各维度的绝对元素坐标，整数序列（列表或元组），每项可为整型常量或运行时整型标量表达式，长度须与源Tensor的维数相同。<br>- 取值范围为0 ≤ offsets[i] < 源Tensor第i维的大小，不支持负数。<br>- 例如，offsets=[0, 0, 2, 0]表示从NCHW Tensor的C=0、H=2、W=0位置开始搬运。 |
| extent | 输入 | 表示源Tensor各维度需要搬运的元素个数，整数序列（列表或元组），每项可为整型常量或运行时整型标量表达式，长度须与源Tensor的维数相同。<br>- 取值范围为0 ≤ extent[i]，且offsets[i] + extent[i] ≤ 源Tensor第i维的大小，不支持负数。<br>- extent即GM侧各维度的搬运窗口。 |

## 约束说明

- 不支持order和l2_cache_mode参数；需要维度映射、转置或配置L2 Cache策略时，请使用[pypto_pro.language.load](load.md)。

- dst_tile仅支持卷积Tile（ConvTile）；搬运到普通Tile时，请使用pypto_pro.language.load。

- 卷积搬运约束：

  - 源与目的数据类型必须相同，支持DT_FP16、DT_BF16。NC1HWC0、FRACTAL_Z加载NCHW源（rank-4 ``[N, C, H, W]``）；NDC1HWC0、FRACTAL_Z_3D加载NCDHW源（rank-5 ``[N, C, D, H, W]``）。
  - extent只决定GM侧的搬运范围。dst_tile为NC1HWC0或NDC1HWC0布局时，数据在L1 Buffer中按dst_tile的valid_shape打包，须通过[pypto_pro.language.set_validshape](../transpose_and_element_access/set_validshape.md)设置与extent对应的有效形状（N、H、W方向与extent相同，C1方向覆盖extent指定的通道数）；未设置时，有效形状等于dst_tile的声明Shape。

- Tile地址复用约束：

  开启auto_mutex时，如果连续两次pypto_pro.language.load_extent写入同一个L1 Buffer地址，且两次搬运之间没有操作读取前一次搬入的数据，需要在两次搬运之间调用[pypto_pro.language.system.bar_mte2](../synchronization/bar_mte2.md)。pypto_pro.language.system.bar_mte2仅保证两次写操作的先后顺序；如果后续仍需使用前一次搬入的数据，应在复用地址前先读取或复制该数据。

## 返回值说明

无。

## 调用示例

### 按显式范围搬入ConvTile

将NCHW Tensor中从H=2、W=0位置开始、各维度元素个数为[1, 16, 4, 8]的数据搬入L1 Buffer中的NC1HWC0格式ConvTile。

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def load_extent_conv_kernel(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16]):
    # NC1HWC0 [N=1, C1=1, H=4, W=8, C0=16]
    tile_type = pl.TileType(
        shape=[1, 1, 4, 8, 16],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Mat,
        layout=pl.Layout.NC1HWC0,
    )
    x_l1 = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0])

    with pl.section_cube():
        current_x = x_l1.current()
        pl.load_extent(current_x, x, [0, 0, 2, 0], extent=[1, 16, 4, 8])
```
