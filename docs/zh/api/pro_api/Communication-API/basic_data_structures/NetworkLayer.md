# pypto_pro.language.distribute.NetworkLayer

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

NetworkLayer描述rank graph中的一个网络层级，由[Topology.layers](Topology.md)返回，也可通过[Topology.get_layer](Topology.md)按层编号查询。层内从本rank出发到各对端的链路为[Link](Link.md)。

## 原型定义

```python
class NetworkLayer:
    id: int                     # 网络层级编号
    type: str                   # 拓扑类型：CLOS、MESH、CUSTOM或UNKNOWN
    ranks: tuple[int, ...]      # 本rank在该层所在分组的rank列表，按rank升序排列
    links: tuple[Link, ...]     # 从本rank出发的链路；按dst.rank升序分组，同一对端保留HCOMM原生顺序；可能包含多个对端、同一对端多条链路或多种协议
```
