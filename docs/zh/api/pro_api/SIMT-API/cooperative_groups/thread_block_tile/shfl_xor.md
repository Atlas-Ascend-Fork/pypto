# pypto_pro.language.simt.ThreadBlockTile.shfl_xor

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

读取组内编号与lane_mask按位异或所对应的线程值。

## 函数原型

```python
pypto_pro.language.simt.ThreadBlockTile.shfl_xor(value: Scalar, lane_mask: Scalar, /) -> Scalar
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| value | 输入 | 当前线程的源标量，支持DT_FP16、DT_BF16、DT_FP32、DT_INT32、DT_UINT32、DT_INT64、DT_UINT64。同次通信的组成员使用相同类型。 |
| lane_mask | 输入 | 支持非BOOL整数Scalar或整数常量。与当前组内编号按位异或的掩码，取[0, group.size())。 |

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
def thread_block_tile_shfl_xor_example(output):
    block = pl.simt.this_thread_block()
    tid = block.thread_rank()
    group = pl.simt.tiled_partition(block, 8)
    rank = group.thread_rank()
    output[0, tid] = group.shfl_xor(rank, 1)


@pl.jit()
def thread_block_tile_shfl_xor_kernel(output: pl.Tensor[[1, 32], pl.DT_UINT32]):
    with pl.section_vector():
        thread_block_tile_shfl_xor_example[32](output)


output = torch.empty((1, 32), dtype=torch.uint32, device="npu:0")
thread_block_tile_shfl_xor_kernel[None, 1](output)
torch_npu.npu.synchronize()
```
