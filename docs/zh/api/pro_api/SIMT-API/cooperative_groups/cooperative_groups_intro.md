# 简介

协作组（Cooperative Groups）用于组织需要共同执行操作的SIMT线程。每个线程通过创建或划分接口获取自己所属的组，再通过组对象查询线程编号，也可调用相应组支持的同步、shfl类和vote类接口。

## 协作组类型

| 类型 | 成员范围 | 创建方式 | 适用场景 |
|---|---|---|---|
| [ThreadBlock](thread_block/thread_block_intro.md) | 当前线程块中的全部线程 | [pypto_pro.language.simt.this_thread_block](thread_block/this_thread_block.md) | 独立SIMT kernel、SIMT入口函数及其SIMT辅助函数 |
| [ThreadBlockTile](thread_block_tile/thread_block_tile_intro.md) | 从父组中连续划分的固定大小子组，位于单个Warp内 | [pypto_pro.language.simt.tiled_partition](tiled_partition.md) | 独立SIMT kernel、SIMT入口函数及其SIMT辅助函数 |
| [CoalescedGroup](coalesced_group/coalesced_group_intro.md) | 同一Warp中创建组时的活动线程，或父组中分组标签相同的线程 | [pypto_pro.language.simt.coalesced_threads](coalesced_group/coalesced_threads.md)、[pypto_pro.language.simt.binary_partition](binary_partition.md) | 独立SIMT kernel、SIMT入口函数及其SIMT辅助函数 |
| [GridGroup](grid_group/grid_group_intro.md) | 本次Kernel启动的整个网格中的全部线程 | [pypto_pro.language.simt.this_grid](grid_group/this_grid.md) | 仅限独立SIMT kernel及其SIMT辅助函数 |

定义独立SIMT kernel时，须通过max_threads指定每个线程块的线程数上限，例如`@pypto_pro.language.jit(mode="simt", max_threads=32)`。混合编程中的SIMT入口函数由`@pypto_pro.language.vector_function(mode="simt", max_threads=...)`定义。

## 组划分

- [pypto_pro.language.simt.tiled_partition](tiled_partition.md)按指定大小划分ThreadBlock或ThreadBlockTile，返回当前线程所属的ThreadBlockTile。子组大小可以是编译期整数常量或运行期整数Scalar。
- [pypto_pro.language.simt.binary_partition](binary_partition.md)按输入值为零或非零，将ThreadBlockTile或CoalescedGroup划分为至多两个CoalescedGroup。每个线程得到与自己标签相同的子组。
