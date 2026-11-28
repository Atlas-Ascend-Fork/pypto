# pypto_pro.language.simt.CoalescedGroup.shfl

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

在CoalescedGroup内交换数据，读取src_rank指定线程的value。

## 函数原型

```python
pypto_pro.language.simt.CoalescedGroup.shfl(value: Scalar, src_rank: Scalar, /) -> Scalar
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| value | 输入 | 当前线程的源标量，支持DT_FP16、DT_BF16、DT_FP32、DT_INT32、DT_UINT32、DT_INT64、DT_UINT64。同次通信的组成员使用相同类型。 |
| src_rank | 输入 | 源线程的组内编号，支持非BOOL整数Scalar或整数常量。取非负值，按组大小取模。 |

## 约束说明

- 只能在SIMT kernel、SIMT vector function或SIMT helper中调用。
- 同组成员须共同参与通信。
- 源线程须处于活动状态。

## 返回值说明

返回指定源线程的value，类型与value相同。

## 调用示例

Host启动外层Kernel时使用一个逻辑Vector核。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.vector_function(mode="simt", max_threads=32)
def coalesced_group_shfl_example(output):
    block = pl.simt.this_thread_block()
    tid = block.thread_rank()
    tile = pl.simt.tiled_partition(block, 8)
    group = pl.simt.binary_partition(tile, tile.thread_rank() % 2 != 0)
    rank = group.thread_rank()
    output[0, tid] = group.shfl(rank, 0)


@pl.jit()
def coalesced_group_shfl_kernel(output: pl.Tensor[[1, 32], pl.DT_UINT32]):
    with pl.section_vector():
        coalesced_group_shfl_example[32](output)


output = torch.empty((1, 32), dtype=torch.uint32, device="npu:0")
coalesced_group_shfl_kernel[None, 1](output)
torch_npu.npu.synchronize()
```
