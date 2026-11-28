# pypto_pro.language.simt.tiled_partition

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

按父组中的线程编号，将父组划分为大小为size的连续ThreadBlockTile子组。

## 函数原型

```python
pypto_pro.language.simt.tiled_partition(
    parent: pypto_pro.language.simt.ThreadBlock | pypto_pro.language.simt.ThreadBlockTile,
    size: Scalar,
    /,
) -> pypto_pro.language.simt.ThreadBlockTile
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| parent | 输入 | [pypto_pro.language.simt.ThreadBlock](thread_block/index.md)或[pypto_pro.language.simt.ThreadBlockTile](thread_block_tile/index.md)对象。 |
| size | 输入 | 子组大小，支持整数常量或非BOOL运行期整数Scalar。取值为1、2、4、8、16或32。 |

size还须满足以下要求。

- 同次划分的父组成员须传入相同值。
- size须整除父组的线程数。
- 以ThreadBlockTile为父组时，size须严格小于父组的线程数。
- 划分出的每个子组须完整位于单个Warp内。

size在运行期确定时，由调用方保证其取值和整除关系满足要求。

## 约束说明

- 只能在SIMT kernel、SIMT vector function或SIMT helper中调用。
- 父组的所有成员须共同执行划分。

## 返回值说明

返回当前线程所属的[ThreadBlockTile](thread_block_tile/index.md)子组。

## 调用示例

以下示例通过Scalar参数传入子组大小8，输出依次为8个0、8个1、8个2、8个3。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.jit(mode="simt", max_threads=32)
def partition_example(output: pl.Tensor[[32], pl.DT_UINT32], size: pl.DT_UINT32):
    block = pl.simt.this_thread_block()
    tile = pl.simt.tiled_partition(block, size)
    output[block.thread_rank()] = tile.meta_group_rank()


output = torch.empty((32,), dtype=torch.uint32, device="npu:0")
partition_example[1, 32](output, 8)
torch_npu.npu.synchronize()
```
