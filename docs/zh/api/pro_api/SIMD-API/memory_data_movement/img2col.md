# pypto_pro.language.img2col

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

完成image to column操作，将多维feature map转为二维矩阵，供后续[pypto_pro.language.matmul](../cube_computation/matmul.md)或[pypto_pro.language.matmul_acc](../cube_computation/matmul_acc.md)使用。

目的Tile也可配置在**L0B Buffer（MemorySpace.Right，ZN分形）**：展开逻辑与L0A路径完全相同，结果落入L0B的ZN分形，即**卷积反向dw的B矩阵通路**：行对应输出位置（GEMM的K轴），列沿 (C1, Kh, Kw, C0) 枚举（GEMM的N轴）。它配合[pypto_pro.language.move](move.md)的de/dy转置折叠（A矩阵）与[pypto_pro.language.store](store.md)的dw直存，构成完整的dw数据路。

## 函数原型

```python
pypto_pro.language.img2col(
    dst_tile: Tile,
    src_tile: Tile,
    /,
    *,
    config: Img2ColConfig,
    pos_m: int,
    pos_k: int,
) -> None
```

## 参数说明

| 参数名   | 输入/输出 | 说明                                                                                                                                                                                                                                                                                                     |
| -------- | --------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| dst_tile | 输出      | 目的操作数，Tile类型，数据类型与源一致（DT_FP16、DT_BF16；落点为L0A Buffer时还支持DT_FP32）。两种落点：存储空间为L0A Buffer、布局NZ（正向卷积A矩阵），或存储空间为L0B Buffer、布局ZN（卷积反向dw的B矩阵）。须为静态shape的二维Tile，shape须为推导结果[M, K]（推导公式见[约束说明](#约束说明)）。                                                                                                    |
| src_tile | 输入      | 源操作数，Tile类型，存储空间为L1 Buffer，数据类型支持DT_FP16、DT_BF16、DT_FP32，接受的布局为NC1HWC0（shape为[1, C1, H, W, C0]）或NDC1HWC0（shape为[1, 1, C1, H, W, C0]）。其中，N维必须为1，NDC1HWC0布局下D维也必须为1，C0必须等于32B / sizeof(dtype)（DT_FP16、DT_BF16时为16，DT_FP32时为8），C1 × C0必须在[1, 65535]范围内。 |
| config   | 输入      | 窗口几何参数，[pypto_pro.language.Img2ColConfig](../basic_data_structures/Img2ColConfig.md)类型，详见其参数说明。                                                                                                                                                                                        |
| pos_m    | 输入      | 输出矩阵 M 方向（行方向）的起始位置偏移，必须为非负整数，范围[0, Ho × Wo)；分段生成时的范围约束见[约束说明](#约束说明)。                                                                                                                                                                                |
| pos_k    | 输入      | 输出矩阵 K 方向（列方向）的起始位置偏移，必须为非负整数，范围[0, C1 × Kh × Kw × C0)；分段生成时的范围约束见[约束说明](#约束说明)。                                                                                                                                                                    |

## 约束说明

- 源与目的数据类型必须一致。
- DT_FP32数据类型下单个元素占4字节（C0=8），源Tile在L1 Buffer中的字节占用为C1 × H × W × 32字节（相同输入通道数下，因C1 = ceil(通道数 / C0)，C1至多为DT_FP16/DT_BF16的两倍、L1 Buffer占用相应增至两倍）；目的Tile在L0A Buffer中的字节占用为M × K × sizeof(dtype)，相同[M, K]下为DT_FP16/DT_BF16的两倍，规划分块时须按对应字节数核算缓存容量。
- 目的Tile的shape须为推导结果[M, K]：

  ```text
  M = align16(Ho × Wo)
  Ho = (H + padTop + padBottom - dilatedKh) // strideH + 1
  Wo = (W + padLeft + padRight - dilatedKw) // strideW + 1

  K = C1 × Kh × Kw × C0
  dilatedKh = (Kh - 1) × dilationH + 1
  dilatedKw = (Kw - 1) × dilationW + 1
  ```

  其中H、W、C1、C0为源Tile的窗口高宽与通道维度，Kh、Kw、stride、dilation、padding为config中的窗口几何参数；align16表示按16行向上对齐（L0A/L0B分形要求），补齐的行不参与后续计算。
- 源Tile的H、W、C1取其运行时有效shape（经[pypto_pro.language.set_validshape](../transpose_and_element_access/set_validshape.md)设置，未设置时等于声明shape）。[pypto_pro.language.load](load.md)按同一有效shape将窗口紧凑排布在L1 Buffer中（通道块依次存放），img2col据此寻址并判定越界补pad_value的范围，因此卷积尾块中超出有效范围的部分按padding处理，不参与计算。对卷积布局的Tile，必须在[pypto_pro.language.load](load.md)之前调用[pypto_pro.language.set_validshape](../transpose_and_element_access/set_validshape.md)设置有效shape；框架不校验该调用顺序，顺序错误时搬运结果不符合预期。此时上式中的Ho、Wo按有效H、W计算，K方向的实际生成列数为有效C1 × Kh × Kw × C0；目的Tile的静态shape仍须按声明shape满足上述推导，运行时还须保证pos_m + dst_tile有效行数 ≤ 有效shape下的Ho × Wo、pos_k + dst_tile有效列数 ≤ 有效C1 × Kh × Kw × C0。
- 分多次调用生成不同行段/列段时，须保证pos_m + dst_tile有效行数 ≤ Ho × Wo、pos_k + dst_tile有效列数 ≤ 有效C1 × Kh × Kw × C0，否则超出的输出位置无效，生成数据无定义。其中dst_tile有效行数/列数指经[pypto_pro.language.set_validshape](../transpose_and_element_access/set_validshape.md)设置的有效shape对应维度（未设置时有效行数=M、有效列数=K），每次调用从pos_m/pos_k开始生成dst_tile有效行数/列数的行段/列段。
- 目的Tile在L0B Buffer（dw B矩阵）时，每次调用生成的列数按dst_tile有效列数向上对齐到C0。

## 返回值说明

无。

## 调用示例

以[pypto_pro.language.load](load.md)载入L1 Buffer的特征图窗口为源，展开后与L0B权重矩阵做matmul：

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def conv2d_slice_kernel(
    fmap: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16],
):
    # 一个特征图窗口：NC1HWC0 [N=1, C1=1, H=8, W=8, C0=16]
    fmap_l1_type = pl.TileType(
        shape=[1, 1, 8, 8, 16], dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NC1HWC0)
    # 展开结果：Ho=Wo=8，M=align16(64)=64，K=C1*Kh*Kw*C0=1*3*3*16=144
    a_l0_type = pl.TileType(
        shape=[64, 144], dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Left, layout=pl.NZ)

    fmap_l1 = pl.make_tile_group(type=fmap_l1_type, addrs=0x00000, depth=2, mutex_ids="auto")
    a_l0 = pl.make_tile_group(type=a_l0_type, addrs=0x00000, depth=2, mutex_ids="auto")

    cfg = pl.Img2ColConfig(
        kernel=[3, 3], stride=[1, 1], dilation=[1, 1],
        padding=[1, 1, 1, 1],
    )

    with pl.section_cube():
        window = fmap_l1.next()
        a = a_l0.next()
        pl.load(window, fmap, [0, 0, 0, 0])
        pl.img2col(a, window, config=cfg, pos_m=0, pos_k=0)
```

3D卷积的D循环由调用方实现，每次载入一个深度切片：

```python
# NDC1HWC0窗口：[1, 1, C1, H, W, C0]，D维固定为1
fmap_l1_type = pl.TileType(
    shape=[1, 1, 1, 8, 8, 16], dtype=pl.DT_FP16,
    target_memory=pl.MemorySpace.Mat, layout=pl.Layout.NDC1HWC0)
# 按深度切片循环载入并展开，配合matmul_acc跨切片累加
```
