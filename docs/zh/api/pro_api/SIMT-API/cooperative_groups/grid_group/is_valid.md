# pypto_pro.language.simt.GridGroup.is_valid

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

查询当前网格组是否有效。

## 函数原型

```python
pypto_pro.language.simt.GridGroup.is_valid() -> Scalar
```

## 参数说明

无。

## 约束说明

只能在独立SIMT kernel或其SIMT helper中调用。

## 返回值说明

返回DT_BOOL类型的Scalar。在当前支持的独立SIMT kernel中，返回True。

## 调用示例

启动2个32线程的线程块。输出中的所有元素均为1。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.jit(mode="simt", max_threads=32)
def grid_is_valid_example(output: pl.Tensor[[64], pl.DT_UINT64]):
    grid = pl.simt.this_grid()
    output[grid.thread_rank()] = grid.is_valid()


output = torch.empty((64,), dtype=torch.uint64, device="npu:0")
grid_is_valid_example[2, 32](output)
torch_npu.npu.synchronize()
```
