# pypto_pro.language.simt.CoalescedGroup.meta_group_rank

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

查询当前子组在直接父组中的编号。

## 函数原型

```python
pypto_pro.language.simt.CoalescedGroup.meta_group_rank() -> Scalar
```

## 参数说明

无。

## 约束说明

只能在SIMT kernel、SIMT vector function或SIMT helper中调用。

## 返回值说明

返回DT_UINT32 Scalar。

- 直接由[pypto_pro.language.simt.coalesced_threads](coalesced_threads.md)创建时，返回0。
- 通过[pypto_pro.language.simt.binary_partition](../binary_partition.md)划分时，若只形成一个子组，则返回0。若形成两个子组，则返回当前子组的分组标签（0或1）。

## 调用示例

Host启动外层Kernel时使用一个逻辑Vector核。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.vector_function(mode="simt", max_threads=32)
def coalesced_group_meta_group_rank_example(output):
    block = pl.simt.this_thread_block()
    tid = block.thread_rank()
    tile = pl.simt.tiled_partition(block, 8)
    group = pl.simt.binary_partition(tile, tile.thread_rank() % 2 != 0)
    output[0, tid] = group.meta_group_rank()


@pl.jit()
def coalesced_group_meta_group_rank_kernel(output: pl.Tensor[[1, 32], pl.DT_UINT32]):
    with pl.section_vector():
        coalesced_group_meta_group_rank_example[32](output)


output = torch.empty((1, 32), dtype=torch.uint32, device="npu:0")
coalesced_group_meta_group_rank_kernel[None, 1](output)
torch_npu.npu.synchronize()
```
