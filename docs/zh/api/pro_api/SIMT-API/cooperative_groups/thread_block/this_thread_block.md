# pypto_pro.language.simt.this_thread_block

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

获取当前线程所属的ThreadBlock对象，包含当前线程块中的所有线程。

## 函数原型

```python
pypto_pro.language.simt.this_thread_block() -> pypto_pro.language.simt.ThreadBlock
```

## 参数说明

无。

## 约束说明

- 只能在SIMT kernel、SIMT vector function或SIMT helper中调用。
- 实际启动的块内线程数须不超过max_threads。

## 返回值说明

返回当前线程所属的[ThreadBlock](index.md)对象。

## 调用示例

以下示例以三维尺寸8 × 4 × 4启动128个线程，写出各线程的块内编号。示例Tensor覆盖一个线程块，Host启动外层Kernel时应使用一个逻辑Vector核。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.vector_function(mode="simt", max_threads=128)
def block_rank_example(output):
    block = pl.simt.this_thread_block()
    tid = block.thread_rank()
    output[0, tid] = tid


@pl.jit()
def block_rank_kernel(output: pl.Tensor[[1, 128], pl.DT_UINT32]):
    with pl.section_vector():
        block_rank_example[8, 4, 4](output)


output = torch.empty((1, 128), dtype=torch.uint32, device="npu:0")
block_rank_kernel[None, 1](output)
torch_npu.npu.synchronize()
```
