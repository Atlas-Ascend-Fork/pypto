# pypto_pro.language.simt.ThreadBlock.sync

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

设置线程块级屏障，等待当前线程块中的所有线程到达同步点后继续执行。用于块内线程之间的数据交接。

## 函数原型

```python
pypto_pro.language.simt.ThreadBlock.sync() -> None
```

## 参数说明

无。

## 约束说明

- 只能在SIMT kernel、SIMT vector function或SIMT helper中调用。
- 块内所有线程须在同一调用点执行同步。
- 同步调用应作为独立语句使用。

## 返回值说明

无。

## 调用示例

64个线程先写入共享UB Tile，再通过线程块同步读取另一个Warp对应线程的数据。输出依次为32～63、0～31。Host启动外层Kernel时使用一个逻辑Vector核。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.vector_function(mode="simt", max_threads=64)
def block_exchange_example(scratch, output):
    block = pl.simt.this_thread_block()
    tid = block.thread_rank()
    scratch[0, tid] = tid
    block.sync()
    output[0, tid] = scratch[0, tid ^ 32]


@pl.jit()
def block_exchange_kernel(output: pl.Tensor[[1, 64], pl.DT_UINT32]):
    scratch = pl.make_tile(
        pl.TileType(shape=[1, 64], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec),
        addr=0,
    )
    with pl.section_vector():
        block_exchange_example[64](scratch, output)


output = torch.empty((1, 64), dtype=torch.uint32, device="npu:0")
block_exchange_kernel[None, 1](output)
torch_npu.npu.synchronize()
```
