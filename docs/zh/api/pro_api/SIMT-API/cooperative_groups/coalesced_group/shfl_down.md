# pypto_pro.language.simt.CoalescedGroup.shfl_down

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

读取组内编号比当前线程大delta的线程的value。

## 函数原型

```python
pypto_pro.language.simt.CoalescedGroup.shfl_down(value: Scalar, delta: Scalar, /) -> Scalar
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| value | 输入 | 当前线程的源标量，支持DT_FP16、DT_BF16、DT_FP32、DT_INT32、DT_UINT32、DT_INT64、DT_UINT64。同次通信的组成员使用相同类型。 |
| delta | 输入 | 支持非BOOL整数Scalar或整数常量。非负组内编号偏移，取值范围为0～4294967295。 |

## 约束说明

- 只能在SIMT kernel、SIMT vector function或SIMT helper中调用。
- 同组成员须共同参与通信。
- 源线程须处于活动状态。

## 返回值说明

返回源线程的value，类型与value相同；越过组尾时返回当前线程的value。

## 调用示例

Host启动外层Kernel时使用一个逻辑Vector核。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.vector_function(mode="simt", max_threads=32)
def coalesced_group_shfl_down_example(output):
    block = pl.simt.this_thread_block()
    tid = block.thread_rank()
    tile = pl.simt.tiled_partition(block, 8)
    group = pl.simt.binary_partition(tile, tile.thread_rank() % 2 != 0)
    rank = group.thread_rank()
    output[0, tid] = group.shfl_down(rank, 1)


@pl.jit()
def coalesced_group_shfl_down_kernel(output: pl.Tensor[[1, 32], pl.DT_UINT32]):
    with pl.section_vector():
        coalesced_group_shfl_down_example[32](output)


output = torch.empty((1, 32), dtype=torch.uint32, device="npu:0")
coalesced_group_shfl_down_kernel[None, 1](output)
torch_npu.npu.synchronize()
```
