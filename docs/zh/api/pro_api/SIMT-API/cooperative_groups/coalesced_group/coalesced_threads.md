# pypto_pro.language.simt.coalesced_threads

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

将调用时当前Warp内的活动线程组成一个CoalescedGroup。

## 函数原型

```python
pypto_pro.language.simt.coalesced_threads() -> pypto_pro.language.simt.CoalescedGroup
```

## 参数说明

无。

## 约束说明

- 只能在SIMT kernel、SIMT vector function或SIMT helper中调用。
- 组成员在创建时确定，需要使用新的活动线程集合时应重新调用本接口。

## 返回值说明

返回当前线程所属的[CoalescedGroup](index.md)对象。

## 调用示例

偶数线程创建活动组并写出组内编号加1，奇数线程输出0。Host启动外层Kernel时使用一个逻辑Vector核。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.vector_function(mode="simt", max_threads=32)
def active_rank_example(output):
    tid = pl.simt.linear_thread_idx()
    output[0, tid] = 0
    if tid % 2 == 0:
        active = pl.simt.coalesced_threads()
        output[0, tid] = active.thread_rank() + 1


@pl.jit()
def active_rank_kernel(output: pl.Tensor[[1, 32], pl.DT_UINT32]):
    with pl.section_vector():
        active_rank_example[32](output)


output = torch.empty((1, 32), dtype=torch.uint32, device="npu:0")
active_rank_kernel[None, 1](output)
torch_npu.npu.synchronize()
```
