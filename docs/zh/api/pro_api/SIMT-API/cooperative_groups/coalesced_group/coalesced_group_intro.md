# 简介

CoalescedGroup的成员位于同一个Warp内，可以是创建时的活动线程，也可以是父组中分组标签相同的线程。

根据成员来源，可通过以下两种方式创建CoalescedGroup。

- 按活动线程创建。调用[pypto_pro.language.simt.coalesced_threads](coalesced_threads.md)，将当前Warp内的活动线程组成一个组。若要使用新的活动线程集合，应重新调用该接口。
- 按分组标签划分。调用[pypto_pro.language.simt.binary_partition](../binary_partition.md)，从ThreadBlockTile或CoalescedGroup划分子组。

## 成员接口

| 类别 | 方法 | 返回类型 | 功能 |
|---|---|---|---|
| 编号与大小 | [pypto_pro.language.simt.CoalescedGroup.thread_rank](thread_rank.md) | DT_UINT32 Scalar | 当前线程在组内的连续编号。 |
| 编号与大小 | [pypto_pro.language.simt.CoalescedGroup.size](size.md) | DT_UINT32 Scalar | 组内线程总数。 |
| 编号与大小 | [pypto_pro.language.simt.CoalescedGroup.meta_group_rank](meta_group_rank.md) | DT_UINT32 Scalar | 当前子组在直接父组中的编号。 |
| 编号与大小 | [pypto_pro.language.simt.CoalescedGroup.meta_group_size](meta_group_size.md) | DT_UINT32 Scalar | 直接父组被划分出的子组数量。 |
| 同步 | [pypto_pro.language.simt.CoalescedGroup.sync](sync.md) | None | 保证调用线程的内存访问顺序。 |
| shfl类 | [pypto_pro.language.simt.CoalescedGroup.shfl](shfl.md) | 与value相同的Scalar类型 | 按组内编号选择源线程，非负src_rank按组大小取模。 |
| shfl类 | [pypto_pro.language.simt.CoalescedGroup.shfl_up](shfl_up.md) | 与value相同的Scalar类型 | 读取较小组内编号线程的value，越过组首时返回自身value。 |
| shfl类 | [pypto_pro.language.simt.CoalescedGroup.shfl_down](shfl_down.md) | 与value相同的Scalar类型 | 读取较大组内编号线程的value，越过组尾时返回自身value。 |
| vote类 | [pypto_pro.language.simt.CoalescedGroup.any](any.md) | DT_INT32 Scalar | 有线程的输入不为0时返回1，否则返回0。 |
| vote类 | [pypto_pro.language.simt.CoalescedGroup.all](all.md) | DT_INT32 Scalar | 所有线程的输入均不为0时返回1，否则返回0。 |
| vote类 | [pypto_pro.language.simt.CoalescedGroup.ballot](ballot.md) | DT_UINT32 Scalar | 返回位掩码，输入非0的线程所对应的位为1。 |
