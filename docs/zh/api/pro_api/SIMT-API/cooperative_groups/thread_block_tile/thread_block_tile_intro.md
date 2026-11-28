# 简介

ThreadBlockTile是由父组中编号连续的线程组成的固定大小子组。每个子组完整位于单个Warp内，可独立进行数据交换和投票。

通过[pypto_pro.language.simt.tiled_partition](../tiled_partition.md)从ThreadBlock或已有的ThreadBlockTile划分子组，大小可取1、2、4、8、16或32。ThreadBlockTile可在独立SIMT kernel、SIMT入口函数及其SIMT辅助函数中使用。需要按条件进一步划分时，可通过[pypto_pro.language.simt.binary_partition](../binary_partition.md)得到CoalescedGroup。

## 成员接口

| 类别 | 方法 | 返回类型 | 功能 |
|---|---|---|---|
| 编号与大小 | [pypto_pro.language.simt.ThreadBlockTile.thread_rank](thread_rank.md) | DT_UINT32 Scalar | 当前线程在子组中的连续编号。 |
| 编号与大小 | [pypto_pro.language.simt.ThreadBlockTile.size](size.md) | DT_UINT32 Scalar | 创建当前子组时指定的线程数。 |
| 编号与大小 | [pypto_pro.language.simt.ThreadBlockTile.meta_group_rank](meta_group_rank.md) | DT_UINT32 Scalar | 当前子组在直接父组中的编号。 |
| 编号与大小 | [pypto_pro.language.simt.ThreadBlockTile.meta_group_size](meta_group_size.md) | DT_UINT32 Scalar | 直接父组被划分出的子组数量。 |
| 同步 | [pypto_pro.language.simt.ThreadBlockTile.sync](sync.md) | None | 保证调用线程的内存访问顺序。 |
| shfl类 | [pypto_pro.language.simt.ThreadBlockTile.shfl](shfl.md) | 与value相同的Scalar类型 | 读取组内指定编号线程的value。 |
| shfl类 | [pypto_pro.language.simt.ThreadBlockTile.shfl_up](shfl_up.md) | 与value相同的Scalar类型 | 读取较小组内编号线程的value，越过组首时返回自身value。 |
| shfl类 | [pypto_pro.language.simt.ThreadBlockTile.shfl_down](shfl_down.md) | 与value相同的Scalar类型 | 读取较大组内编号线程的value，越过组尾时返回自身value。 |
| shfl类 | [pypto_pro.language.simt.ThreadBlockTile.shfl_xor](shfl_xor.md) | 与value相同的Scalar类型 | 按组内编号与lane_mask的异或结果选择源线程。 |
| vote类 | [pypto_pro.language.simt.ThreadBlockTile.any](any.md) | DT_INT32 Scalar | 有线程的输入不为0时返回1，否则返回0。 |
| vote类 | [pypto_pro.language.simt.ThreadBlockTile.all](all.md) | DT_INT32 Scalar | 所有线程的输入均不为0时返回1，否则返回0。 |
| vote类 | [pypto_pro.language.simt.ThreadBlockTile.ballot](ballot.md) | DT_UINT32 Scalar | 返回位掩码，输入非0的线程所对应的位为1。 |

## 调用示例

将一个32线程的线程块划分为4个8线程子组。每个线程获得自己所属的子组，线程块内编号、子组编号和子组内编号的对应关系如下。

| 线程块内编号 | 子组编号 | 子组内编号 |
|---|---|---|
| 0～7 | 0 | 0～7 |
| 8～15 | 1 | 0～7 |
| 16～23 | 2 | 0～7 |
| 24～31 | 3 | 0～7 |

通过`tile.meta_group_rank()`区分子组，通过`tile.thread_rank()`区分子组内线程。需要对子组分别执行操作时，可按子组编号分支，并保证该子组的成员一致进入对应分支。

下面的示例用`tile.shfl(tid, 0)`在各子组中广播组内编号为0的线程的tid，输出依次为8个0、8个8、8个16、8个24。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.jit(mode="simt", max_threads=32)
def broadcast_tile_rank(out: pl.Tensor[[32], pl.DT_UINT32]):
    block = pl.simt.this_thread_block()
    tile = pl.simt.tiled_partition(block, 8)
    tid = block.thread_rank()
    out[tid] = tile.shfl(tid, 0)


out = torch.empty((32,), dtype=torch.uint32, device="npu:0")
broadcast_tile_rank[1, 32](out)
torch_npu.npu.synchronize()
```
