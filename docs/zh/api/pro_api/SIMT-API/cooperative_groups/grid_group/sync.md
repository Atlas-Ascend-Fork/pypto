# pypto_pro.language.simt.GridGroup.sync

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

设置网格级屏障。网格中的所有线程均到达同一个同步点后，各线程继续执行。适用于独立SIMT kernel中多个线程块之间的执行阶段衔接。

## 函数原型

```python
pypto_pro.language.simt.GridGroup.sync() -> None
```

## 参数说明

无。

## 约束说明

- 只能在独立SIMT kernel或其SIMT helper中调用。
- 网格线程块总数须不超过设备的物理AIV核数，由调用方保证。
- 网格中的所有线程块和所有线程须以相同顺序、相同次数到达同步点。
- 同步调用应作为独立语句使用。
- 跨线程块共享数据时，还须通过原子操作等方式保证数据对接收线程可见。

## 返回值说明

无。

## 调用示例

2个32线程的线程块分别累加共享计数器。全部线程完成累加并到达同步点后，通过原子操作读取计数器，输出中的所有元素均为64。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.jit(mode="simt", max_threads=32)
def grid_sync_example(
    counter: pl.Tensor[[1], pl.DT_INT32],
    output: pl.Tensor[[64], pl.DT_INT32],
):
    grid = pl.simt.this_grid()
    pl.simt.atomic_add(counter, [0], 1)
    grid.sync()
    output[grid.thread_rank()] = pl.simt.atomic_add(counter, [0], 0)


counter = torch.zeros((1,), dtype=torch.int32, device="npu:0")
output = torch.empty((64,), dtype=torch.int32, device="npu:0")
grid_sync_example[2, 32](counter, output)
torch_npu.npu.synchronize()
```
