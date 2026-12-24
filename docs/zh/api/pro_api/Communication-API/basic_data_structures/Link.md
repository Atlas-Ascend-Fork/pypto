# pypto_pro.language.distribute.Link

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

Link是一条从本rank出发的有向链路，由[NetworkLayer.links](NetworkLayer.md)返回，也可通过[Topology.get_links](Topology.md)按对端、层级和协议查询。链路两端为[Endpoint](Endpoint.md)，协议为[CommProtocol](CommProtocol.md)。Link对象可作为[create_window](../create_window.md)的`links`通道计划项；同一内层link组中的所有Link必须共享同一源端点（`src`）。

## 原型定义

```python
class Link:
    src: Endpoint           # 源端，src.rank为本rank
    dst: Endpoint           # 目的端，dst.rank为对端
    protocol: CommProtocol  # 链路协议，如UB_CTP、UBC_TP、UB_RTP、ROCE
    hops: int               # 链路跳数；大于1表示经过Fabric转发
```
