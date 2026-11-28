# pypto_pro.language.simt.ThreadBlockTile.sync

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

用于组内共享数据交接，保证调用线程的内存访问顺序。

## 函数原型

```python
pypto_pro.language.simt.ThreadBlockTile.sync() -> None
```

## 参数说明

无。

## 约束说明

- 只能在SIMT kernel、SIMT vector function或SIMT helper中调用。
- 同组成员须共同执行本次调用。
- 同步调用应作为独立语句使用。
- 仅用于单个Warp内的组同步。

## 返回值说明

无。

## 调用示例

以下示例展示组内同步的调用位置，同步后写出组内编号。Host启动外层Kernel时使用一个逻辑Vector核。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.vector_function(mode="simt", max_threads=32)
def thread_block_tile_sync_example(output):
    block = pl.simt.this_thread_block()
    tid = block.thread_rank()
    group = pl.simt.tiled_partition(block, 8)
    group.sync()
    output[0, tid] = group.thread_rank()


@pl.jit()
def thread_block_tile_sync_kernel(output: pl.Tensor[[1, 32], pl.DT_UINT32]):
    with pl.section_vector():
        thread_block_tile_sync_example[32](output)


output = torch.empty((1, 32), dtype=torch.uint32, device="npu:0")
thread_block_tile_sync_kernel[None, 1](output)
torch_npu.npu.synchronize()
```
