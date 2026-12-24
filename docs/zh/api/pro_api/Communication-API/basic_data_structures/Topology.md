# pypto_pro.language.distribute.Topology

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

Topology是[pypto_pro.language.distribute.get_topology](../get_topology.md)返回的只读拓扑快照，描述本rank所在进程组的网络层级，以及从本rank出发到该层每个对端的物理链路。快照为独立副本：访问其字段不会再次查询通信库，通信域销毁后仍可读取。

所有rank编号均为进程组内的局部编号；层编号沿用通信库的取值。`layers`中的每个元素为[NetworkLayer](NetworkLayer.md)，其链路为[Link](Link.md)。

## 原型定义

```python
class Topology:
    rank: int       # 本rank在进程组内的编号
    rank_size: int  # 进程组大小
    layers: tuple[NetworkLayer, ...]  # 各网络层级，按层级编号（id）升序排列

    # 返回指定层级的快照；层级不存在时抛出ValueError
    def get_layer(self, layer: int) -> NetworkLayer: ...

    # 返回本rank到peer的链路，可按层级和协议过滤
    def get_links(self, peer: int, *, layer: int = -1,
        protocol: CommProtocol | None = None,
    ) -> tuple[Link, ...]: ...
```

## 约束说明

- 快照内容为查询时刻的拓扑副本，不会随拓扑变化更新。
- 快照采用确定的遍历顺序：`layers`按层级编号升序排列；各层的`ranks`按rank升序排列；各层的`links`按`dst.rank`升序分组，同一对端的多条Link保留HCOMM原生顺序。
