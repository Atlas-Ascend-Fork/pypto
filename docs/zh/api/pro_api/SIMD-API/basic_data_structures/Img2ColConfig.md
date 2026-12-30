# pypto_pro.language.Img2ColConfig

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

卷积窗口参数配置类，描述卷积计算所需的窗口参数配置，作为[pypto_pro.language.img2col](../memory_data_movement/img2col.md)的config入参使用。

## 原型定义

```python
pypto_pro.language.Img2ColConfig(
    *,
    kernel: Shape,
    stride: Shape,
    dilation: Shape,
    padding: Shape,
    pad_value: int = 0,
) -> Any
```

## 参数说明


| 参数名    | 输入/输出 | 说明                                                                                                                            |
| --------- | --------- | ------------------------------------------------------------------------------------------------------------------------------- |
| kernel    | 输入      | 卷积核高宽[Kh, Kw]，长度为2的列表，元素必须为整数，范围[1, 255]，必须为编译期常量。                                             |
| stride    | 输入      | 高宽方向滑动步长[strideH, strideW]，长度为2的列表，元素必须为整数，范围[1, 63]，必须为编译期常量。                              |
| dilation  | 输入      | 高宽方向膨胀系数[dilationH, dilationW]，长度为2的列表，元素必须为整数，范围[1, 63]，必须为编译期常量。                          |
| padding   | 输入      | 边界填充[padTop, padBottom, padLeft, padRight]，长度为4的列表，元素必须为整数，范围[0, 255]。                                   |
| pad_value | 输入      | 越界填充值，必须为整数，默认为0，必须为编译期常量。配置了padding时，该值作为越界元素的填充数值；未配置padding时，该参数不生效。 |

## 约束说明

无。

## 返回值说明

返回Img2ColConfig配置对象。

## 调用示例

以下示例构造3×3卷积核（kernel=[3, 3]）、stride=[1, 1]、dilation=[1, 1]、padding=[1, 1, 1, 1]、pad_value=0的窗口几何，并将L1 Buffer中的特征图窗口展开到L0A Buffer：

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

```python
# 运行时padding：循环位于内核体内（window、a为上文section_cube中获取的Tile），
# 每次迭代构造cfg后调用img2col；padding元素可为运行时整数标量，常量与运行时标量可混用
for pad in pl.range(0, 3, 1):
    cfg = pl.Img2ColConfig(
        kernel=[3, 3], stride=[1, 1], dilation=[1, 1],
        padding=[pad, pad, 1, 1],
    )
    pl.img2col(a, window, config=cfg, pos_m=0, pos_k=0)
```
