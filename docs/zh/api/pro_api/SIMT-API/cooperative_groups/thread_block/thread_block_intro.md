# 简介

ThreadBlock由当前线程块内的全部线程组成。可以用它查询线程块的维度、线程在块内的编号和坐标，或同步块内所有线程。

通过[pypto_pro.language.simt.this_thread_block](this_thread_block.md)获取当前线程块对应的组。独立SIMT kernel、SIMT入口函数及其SIMT辅助函数均可使用ThreadBlock。

需要让固定数量的相邻线程协作时，可用[pypto_pro.language.simt.tiled_partition](../tiled_partition.md)将线程块划分为ThreadBlockTile。

## 成员接口

| 类别 | 方法 | 返回类型 | 功能 |
|---|---|---|---|
| 编号与大小 | [pypto_pro.language.simt.ThreadBlock.thread_rank](thread_rank.md) | DT_UINT32 Scalar | 当前线程在线程块中的连续编号。 |
| 编号与大小 | [pypto_pro.language.simt.ThreadBlock.size](size.md) | DT_UINT32 Scalar | 当前线程块中的线程总数。 |
| 坐标与维度 | [pypto_pro.language.simt.ThreadBlock.thread_index](thread_index.md) | 三维坐标对象 | 当前线程在线程块中的坐标。 |
| 坐标与维度 | [pypto_pro.language.simt.ThreadBlock.group_index](group_index.md) | 三维坐标对象 | 当前线程块在网格中的坐标。 |
| 坐标与维度 | [pypto_pro.language.simt.ThreadBlock.group_dim](group_dim.md) | 三维坐标对象 | 当前线程块在各维度上的线程数。 |
| 同步 | [pypto_pro.language.simt.ThreadBlock.sync](sync.md) | None | 等待线程块中的所有线程到达同步点。 |
