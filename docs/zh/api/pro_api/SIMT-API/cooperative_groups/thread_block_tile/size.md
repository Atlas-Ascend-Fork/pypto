# pypto_pro.language.simt.ThreadBlockTile.size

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

返回当前ThreadBlockTile的成员数。

## 函数原型

```python
pypto_pro.language.simt.ThreadBlockTile.size() -> Scalar
```

## 参数说明

无。

## 约束说明

只能在SIMT kernel、SIMT vector function或SIMT helper中调用。

## 返回值说明

返回DT_UINT32 Scalar，其值为创建当前ThreadBlockTile时指定的大小。

## 调用示例

Host启动外层Kernel时使用一个逻辑Vector核。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.vector_function(mode="simt", max_threads=32)
def thread_block_tile_size_example(output):
    block = pl.simt.this_thread_block()
    tid = block.thread_rank()
    group = pl.simt.tiled_partition(block, 8)
    output[0, tid] = group.size()


@pl.jit()
def thread_block_tile_size_kernel(output: pl.Tensor[[1, 32], pl.DT_UINT32]):
    with pl.section_vector():
        thread_block_tile_size_example[32](output)


output = torch.empty((1, 32), dtype=torch.uint32, device="npu:0")
thread_block_tile_size_kernel[None, 1](output)
torch_npu.npu.synchronize()
```
