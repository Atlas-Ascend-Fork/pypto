# 简介

GridGroup包含一次独立SIMT kernel启动的全部线程。可以用它查询网格中的线程和线程块信息，或让不同线程块的线程在同一个同步点会合。

通过[pypto_pro.language.simt.this_grid](this_grid.md)获取当前网格对应的组。GridGroup仅可用于独立SIMT kernel及其SIMT辅助函数。Host侧通过`kernel[grid, block](...)`启动独立SIMT kernel，grid指定网格的线程块维度，block指定每个线程块的线程维度。

使用[pypto_pro.language.simt.GridGroup.sync](sync.md)进行跨线程块同步时，网格的线程块总数须不超过设备的物理AIV核数，所有线程须以相同顺序、相同次数到达同步点。跨线程块共享数据时，还须通过原子操作等方式保证数据对接收线程可见。

## 成员接口

| 类别 | 方法 | 返回类型 | 功能 |
|---|---|---|---|
| 有效性 | [pypto_pro.language.simt.GridGroup.is_valid](is_valid.md) | DT_BOOL Scalar | 查询当前网格组是否有效。 |
| 编号与大小 | [pypto_pro.language.simt.GridGroup.thread_rank](thread_rank.md) | DT_UINT64 Scalar | 当前线程在整个网格中的连续编号。 |
| 编号与大小 | [pypto_pro.language.simt.GridGroup.block_rank](block_rank.md) | DT_UINT64 Scalar | 当前线程块在网格中的连续编号。 |
| 编号与大小 | [pypto_pro.language.simt.GridGroup.size](size.md) | DT_UINT64 Scalar | 网格中的线程总数。 |
| 编号与大小 | [pypto_pro.language.simt.GridGroup.num_blocks](num_blocks.md) | DT_UINT64 Scalar | 网格中的线程块总数。 |
| 坐标与维度 | [pypto_pro.language.simt.GridGroup.block_index](block_index.md) | 三维坐标对象 | 当前线程块在网格中的坐标。 |
| 坐标与维度 | [pypto_pro.language.simt.GridGroup.group_dim](group_dim.md) | 三维坐标对象 | 网格在各维度上的线程块数。 |
| 同步 | [pypto_pro.language.simt.GridGroup.sync](sync.md) | None | 等待网格中的所有线程到达同一同步点。 |
