# pypto_pro.language.simt.GridGroup.block_index

## 产品支持情况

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

查询当前线程块在网格中的X、Y、Z坐标。

## 函数原型

```python
pypto_pro.language.simt.GridGroup.block_index() -> Any
```

## 参数说明

无。

## 约束说明

只能在独立SIMT kernel或其SIMT helper中调用。

## 返回值说明

返回三维坐标对象，通过x、y、z读取各分量，每个分量均为DT_UINT32类型的Scalar。

## 调用示例

启动2个32线程的线程块，将查询结果按x、y、z分别写入三行。前32列均为[0, 0, 0]，后32列均为[1, 0, 0]。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.jit(mode="simt", max_threads=32)
def grid_block_index_example(output: pl.Tensor[[3, 64], pl.DT_UINT64]):
    grid = pl.simt.this_grid()
    rank = grid.thread_rank()
    coordinates = grid.block_index()
    output[0, rank] = pl.simt.cast(coordinates.x, pl.DT_UINT64)
    output[1, rank] = pl.simt.cast(coordinates.y, pl.DT_UINT64)
    output[2, rank] = pl.simt.cast(coordinates.z, pl.DT_UINT64)


output = torch.empty((3, 64), dtype=torch.uint64, device="npu:0")
grid_block_index_example[2, 32](output)
torch_npu.npu.synchronize()
```
