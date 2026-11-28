# pypto_pro.language.simt.GridGroup.thread_rank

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

当前线程在整个网格中的连续编号。

## 函数原型

```python
pypto_pro.language.simt.GridGroup.thread_rank() -> Scalar
```

## 参数说明

无。

## 约束说明

只能在独立SIMT kernel或其SIMT helper中调用。

## 返回值说明

返回DT_UINT64类型的Scalar，按线程块编号及块内线程编号依次排列，范围为0至网格线程总数减1。

## 调用示例

启动2个32线程的线程块。输出为0～63。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.jit(mode="simt", max_threads=32)
def grid_thread_rank_example(output: pl.Tensor[[64], pl.DT_UINT64]):
    grid = pl.simt.this_grid()
    output[grid.thread_rank()] = grid.thread_rank()


output = torch.empty((64,), dtype=torch.uint64, device="npu:0")
grid_thread_rank_example[2, 32](output)
torch_npu.npu.synchronize()
```
