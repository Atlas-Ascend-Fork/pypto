# pypto_pro.language.div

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

两个操作数对应位置逐元素做除法。支持Tile-Tile和Tile-Scalar两种模式，其中后者的rhs为标量；同时支持原地计算。

- **Tile-Tile模式**：将lhs对应位置的元素除以rhs中的元素，将结果写入out。
- **Tile-Scalar模式**：将lhs中的每个元素除以rhs标量，将结果写入out。

## 函数原型

```python
pypto_pro.language.div(
    out: Tile,
    lhs: Tile,
    rhs: Union[Tile, int, float],
    *,
    algo: Optional[AlgoMode] = None,
) -> None
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| out | 输出 | 目的操作数，Tile类型，存放逐元素除法的结果。数据类型与lhs一致，支持DT_INT16、DT_UINT16、DT_INT32、DT_UINT32、DT_INT64、DT_UINT64、DT_FP16或DT_FP32。可与lhs或Tile类型的rhs为同一Tile，实现原地计算。 |
| lhs | 输入 | 左操作数（被除数），Tile类型。数据类型与out一致。 |
| rhs | 输入 | 右操作数（除数），Tile、整型或浮点型常量，或运行时标量表达式。传入Tile时执行Tile-Tile计算，数据类型与out一致，且shape与out、lhs一致；传入常量时执行Tile-Scalar计算，取值须在out数据类型的可表示范围内；传入运行时标量时，其取值将按out的元素类型转换，须在可表示范围内，否则精度损失未定义。 |
| algo | 输入 | 可选，编译期[pypto_pro.language.AlgoMode](../../basic_data_structures/AlgoMode.md)枚举值，用于选择除法的精度算法：DEFAULT表示指令默认精度，HIGH_PRECISION表示高精度展开。Tile-Tile与Tile-Scalar两种模式均生效。仅对DT_FP16、DT_FP32生效，整数类型传入`algo`不改变结果。缺省（不传）时使用指令默认精度。该参数只影响数值精度，不改变数据类型、shape和有效区域语义。取值必须在编译期确定，不能使用运行时Scalar或Tensor动态选择。 |

## 约束说明

无。

## 返回值说明

无。

## 调用示例

### Tile-Tile模式

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def div_kernel(a: pl.Tensor[[64, 64], pl.DT_FP32], b: pl.Tensor[[64, 64], pl.DT_FP32],
               out: pl.Tensor[[64, 64], pl.DT_FP32]):
    tt = pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    tile_a = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    tile_b = pl.make_tile_group(type=tt, addrs=0x4000, mutex_ids=[1])
    tile_out = pl.make_tile_group(type=tt, addrs=0x8000, mutex_ids=[2])
    with pl.section_vector():
        cur_a = tile_a.current()
        cur_b = tile_b.current()
        cur_out = tile_out.current()
        pl.load(cur_a, a, [0, 0])
        pl.load(cur_b, b, [0, 0])
        pl.div(cur_out, cur_a, cur_b)
        pl.store(out, cur_out, [0, 0])
```

实测结果示例如下。

<!-- pypto-doc-output:div:start -->
```bash
输入数据a：[[1 1.25 1.5 1.75 2 2.25 2.5 2.75 ...], [17 17.25 17.5 17.75 18 18.25 18.5 18.75 ...], [33 33.25 33.5 33.75 34 34.25 34.5 34.75 ...], [49 49.25 49.5 49.75 50 50.25 50.5 50.75 ...], ...]
输入数据b：[[10 10.5 11 11.5 12 12.5 13 13.5 ...], [42 42.5 43 43.5 44 44.5 45 45.5 ...], [74 74.5 75 75.5 76 76.5 77 77.5 ...], [106 106.5 107 107.5 108 108.5 109 109.5 ...], ...]
输出数据out：[[0.1 0.119048 0.136364 0.152174 0.166667 0.18 0.192308 0.203704 ...], [0.404762 0.405882 0.406977 0.408046 0.409091 0.410112 0.411111 0.412088 ...], [0.445946 0.446309 0.446667 0.44702 0.447368 0.447712 0.448052 0.448387 ...], [0.462264 0.462441 0.462617 0.462791 0.462963 0.463134 0.463303 0.46347 ...], ...]
```
<!-- pypto-doc-output:div:end -->

### Tile-Scalar模式

```python
# Tile每个元素除以Scalar值。
pl.div(out, lhs, 2.0)
```
