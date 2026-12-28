# pypto_pro.language.fillpad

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

保留有效数据并填充Tile的padding区域，用于尾块补齐。模式说明参见[pypto_pro.language.FillPadMode](../basic_data_structures/FillPadMode.md)。

## 函数原型

```python
pypto_pro.language.fillpad(out: Tile, src: Tile, *, mode: FillPadMode=FillPadMode.NORMAL) -> None
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| out | 输出 | 目的Tile，位于UB或L1 Buffer，支持4、8、16、32位存储类型。具体约束参见[约束说明](#约束说明)。 |
| src | 输入 | 源Tile，须与out位于同一种Buffer，元素位宽与out一致。具体约束参见[约束说明](#约束说明)。 |
| mode | 输入 | 可选，[pypto_pro.language.FillPadMode](../basic_data_structures/FillPadMode.md)枚举值，默认FillPadMode.NORMAL，须在编译期确定。 |

## 返回值说明

无。

## 约束说明

### UB Tile

- out.pad须配置为TilePad.zero、TilePad.max或TilePad.min。
- 在src有效行内补齐至out物理列末尾，其后整行填充至out有效行数。
- src有效行数不得超过out有效行数。NORMAL、INPLACE要求物理Shape相同，INPLACE还须共享同一地址；EXPAND要求目标各维物理Shape不小于源。

### L1 Buffer Tile

- 仅支持NORMAL，源、目的Tile类型须一致。
- pad仅支持TilePad.null和TilePad.zero，两者均补零。
- 仅按out有效Shape原地补零，不复制src。
- 按32字节整块补零尾行和右侧列块，不清零有效行末块内的padding。

## 调用示例

### NORMAL模式示例

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def fillpad_kernel(
    x: pl.Tensor[[8, 8], pl.DT_INT32],
    z: pl.Tensor[[8, 8], pl.DT_INT32],
):
    src_type = pl.TileType(shape=[8, 8], dtype=pl.DT_INT32,
                           target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    dst_type = pl.TileType(shape=[8, 8], dtype=pl.DT_INT32,
                           target_memory=pl.MemorySpace.Vec, pad=pl.TilePad.zero)
    src = pl.make_tile_group(type=src_type, addrs=0x0000, mutex_ids=[0])
    dst = pl.make_tile_group(type=dst_type, addrs=0x0100, mutex_ids=[1])
    with pl.section_vector():
        cur_src = src.current()
        cur_dst = dst.current()
        pl.set_validshape(cur_src, [5, 7])
        pl.load(cur_src, x, [0, 0])
        pl.fillpad(cur_dst, cur_src)
        pl.store(z, cur_dst, [0, 0])
```

### EXPAND模式示例

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def fillpad_expand_kernel(
    x: pl.Tensor[[8, 8], pl.DT_INT32],
    z: pl.Tensor[[8, 16], pl.DT_INT32],
):
    src_type = pl.TileType(shape=[8, 8], dtype=pl.DT_INT32,
                           target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    dst_type = pl.TileType(shape=[8, 16], dtype=pl.DT_INT32,
                           target_memory=pl.MemorySpace.Vec, pad=pl.TilePad.zero)
    src = pl.make_tile_group(type=src_type, addrs=0x0000, mutex_ids=[0])
    dst = pl.make_tile_group(type=dst_type, addrs=0x0100, mutex_ids=[1])
    with pl.section_vector():
        cur_src = src.current()
        cur_dst = dst.current()
        pl.set_validshape(cur_src, [5, 7])
        pl.load(cur_src, x, [0, 0])
        pl.fillpad(cur_dst, cur_src, mode=pl.FillPadMode.EXPAND)
        pl.store(z, cur_dst, [0, 0])
```

### INPLACE模式示例

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def fillpad_inplace_kernel(
    x: pl.Tensor[[8, 8], pl.DT_INT32],
    z: pl.Tensor[[8, 8], pl.DT_INT32],
):
    src_type = pl.TileType(shape=[8, 8], dtype=pl.DT_INT32,
                           target_memory=pl.MemorySpace.Vec,
                           pad=pl.TilePad.zero, valid_shape=[-1, -1])
    dst_type = pl.TileType(shape=[8, 8], dtype=pl.DT_INT32,
                           target_memory=pl.MemorySpace.Vec, pad=pl.TilePad.zero)
    src = pl.make_tile_group(type=src_type, addrs=0x0000, mutex_ids=[0])
    dst = pl.make_tile_group(type=dst_type, addrs=0x0000, mutex_ids=[1])
    with pl.section_vector():
        cur_src = src.current()
        cur_dst = dst.current()
        pl.set_validshape(cur_src, [5, 7])
        pl.load(cur_src, x, [0, 0])
        pl.fillpad(cur_dst, cur_src, mode=pl.FillPadMode.INPLACE)
        pl.store(z, cur_dst, [0, 0])
```
