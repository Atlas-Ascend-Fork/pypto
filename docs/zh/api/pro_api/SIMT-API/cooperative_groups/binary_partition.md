# pypto_pro.language.simt.binary_partition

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

根据各线程的分组标签，将父组划分为至多两个子组，标签相同的线程会被分配到同一组中。

## 函数原型

```python
pypto_pro.language.simt.binary_partition(
    group: pypto_pro.language.simt.ThreadBlockTile | pypto_pro.language.simt.CoalescedGroup,
    predicate: Scalar,
    /,
) -> pypto_pro.language.simt.CoalescedGroup
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| group | 输入 | 待划分的父组，类型为[ThreadBlockTile](thread_block_tile/index.md)或[CoalescedGroup](coalesced_group/index.md)。 |
| predicate | 输入 | 用于划分子组的标签。输入为0时标签为0，输入不为0时标签为1。支持DT_BOOL、DT_INT32、DT_UINT32、DT_INT64或DT_UINT64 Scalar。 |

## 约束说明

- 只能在SIMT kernel、SIMT vector function或SIMT helper中调用。
- 父组所有线程必须共同调用本接口。

## 返回值说明

返回包含当前调用线程的[CoalescedGroup](coalesced_group/index.md)子组。父组中与当前线程标签相同的所有线程都在该子组中。

## 调用示例

每个8线程tile按组内编号是否小于3划分，前三个线程的子组大小为3，其余线程的子组大小为5。Host启动外层Kernel时使用一个逻辑Vector核。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.vector_function(mode="simt", max_threads=32)
def binary_partition_example(output):
    block = pl.simt.this_thread_block()
    tile = pl.simt.tiled_partition(block, 8)
    subgroup = pl.simt.binary_partition(tile, tile.thread_rank() < 3)
    output[0, block.thread_rank()] = subgroup.size()


@pl.jit()
def binary_partition_kernel(output: pl.Tensor[[1, 32], pl.DT_UINT32]):
    with pl.section_vector():
        binary_partition_example[32](output)


output = torch.empty((1, 32), dtype=torch.uint32, device="npu:0")
binary_partition_kernel[None, 1](output)
torch_npu.npu.synchronize()
```
