# pypto_pro.language.distribute.get_topology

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

查询指定HCCL通信域的rank graph拓扑，返回只读的快照对象。该接口为主机侧操作，不是集合通信接口。

快照内容包括：

- 本rank及进程组大小；
- 每个网络层级的拓扑类型和本rank所在分组的rank列表；
- 从本rank出发到该层每个对端的物理链路，包括链路协议、跳数以及本端和对端地址。URMA可使用的UB链路（UB_CTP、UBC_TP、UB_RTP）和RoCE链路都会列出。`get_links`返回的Link对象可作为[create_window](create_window.md)的`links`通道计划项。

快照采用确定的遍历顺序：`layers`按层级编号升序排列；各层的`ranks`按rank升序排列；各层的`links`按`dst.rank`升序分组，同一对端的多条Link保留HCOMM原生顺序。

## 函数原型

```python
pypto_pro.language.distribute.get_topology(
    group: torch.distributed.ProcessGroup,
    layer: int = -1,
) -> Topology
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| group | 输入 | torch.distributed进程组，后端必须为hccl。 |
| layer | 输入 | 只查询指定的网络层级。-1查询全部层级；0通常为服务器内互连，1通常为服务器间网络。指定的层级必须存在于该通信域的rank graph中，否则抛出`RuntimeError`。查询结果中的`layers[i].id`可作为[create_window](create_window.md)的layer参数；注意create_window的-1表示自动选择最高层，而本接口的-1表示查询全部层级。 |

## 返回值说明

返回只读的[pypto_pro.language.distribute.Topology](basic_data_structures/Topology.md)快照对象。所有rank编号均为进程组内的局部编号；层编号沿用通信库的取值。各网络层级以及链路、端点的字段说明参见该文档。

## 约束说明

- group必须是已初始化的HCCL进程组，且对应的HCCL comm可用。
- 快照内容为查询时刻的拓扑副本；通信域销毁后仍可读取，但不会随拓扑变化更新。
- 该接口只读取拓扑信息，不创建窗口，也不改变通信状态。

## 调用示例

```python
import pypto_pro.language.distribute as pld


def show(group):
    topo = pld.get_topology(group)
    print(f"rank {topo.rank}/{topo.rank_size}")

    for layer in topo.layers:
        print(f"layer {layer.id}: {layer.type}, ranks={layer.ranks}")
        for peer in layer.ranks:
            if peer == topo.rank:
                continue
            for link in topo.get_links(peer, layer=layer.id):
                print(f"  peer {peer}: {link.protocol.name} hops={link.hops} "
                      f"{link.src.address_type.name}->{link.dst.address_type.name}")

    # Inspect only RoCE links to a peer; RoCE uses its own QP channel, not a Jetty channel.
    peer = (topo.rank + 1) % topo.rank_size
    roce_links = topo.get_links(peer, protocol=pld.CommProtocol.ROCE)
```
