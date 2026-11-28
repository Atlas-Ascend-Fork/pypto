# pypto_pro.language.simt.CoalescedGroup.ballot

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

判断CoalescedGroup组内每个线程的输入是否不为0，并以位图返回结果。

## 函数原型

```python
pypto_pro.language.simt.CoalescedGroup.ballot(predicate: Scalar, /) -> Scalar
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| predicate | 输入 | 当前线程的输入值，支持DT_BOOL、DT_INT32、DT_UINT32、DT_INT64或DT_UINT64 Scalar，或可转换的整数常量。 |

## 约束说明

- 只能在SIMT kernel、SIMT vector function或SIMT helper中调用。
- 同组成员须共同调用本接口。

## 返回值说明

返回DT_UINT32 Scalar。第r位对应组内编号为r的线程。该线程的输入不为0时，该位为1，否则为0。其余高位为0。

例如，只有组内编号为0和2的线程传入非0值时，返回0b101。

## 调用示例

Host启动外层Kernel时使用一个逻辑Vector核。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.vector_function(mode="simt", max_threads=32)
def coalesced_group_ballot_example(output):
    block = pl.simt.this_thread_block()
    tid = block.thread_rank()
    tile = pl.simt.tiled_partition(block, 8)
    group = pl.simt.binary_partition(tile, tile.thread_rank() % 2 != 0)
    rank = group.thread_rank()
    output[0, tid] = group.ballot(rank < 2)


@pl.jit()
def coalesced_group_ballot_kernel(output: pl.Tensor[[1, 32], pl.DT_UINT32]):
    with pl.section_vector():
        coalesced_group_ballot_example[32](output)


output = torch.empty((1, 32), dtype=torch.uint32, device="npu:0")
coalesced_group_ballot_kernel[None, 1](output)
torch_npu.npu.synchronize()
```
