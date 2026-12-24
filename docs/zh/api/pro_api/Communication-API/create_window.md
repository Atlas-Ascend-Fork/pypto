# pypto_pro.language.distribute.create_window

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

在指定的HCCL通信域上创建并连接一个对称窗口。该接口为全rank集合通信接口。

窗口创建时只分配框架自带的屏障区域（一条清零的L2 Cache Line，作为region 0注册），不分配业务数据内存。业务数据通过memories参数传入已有的NPU Tensor，按列表顺序零拷贝注册到窗口，随后接口内部完成建链并返回已连接的窗口。注册Protocol.URMA区域时，还需要通过links传入URMA通道计划；建链时按计划为每个内层link组获取本地Jetty并生成设备侧通道表。返回的窗口可以直接用于启动Kernel，无需再调用注册或连接接口。

## 函数原型

```python
pypto_pro.language.distribute.create_window(
    group: torch.distributed.ProcessGroup,
    name: str | None = None,
    memories: Iterable[tuple[torch.Tensor, Protocol]] | None = None,
    layer: int = -1,
    links: Sequence[Sequence[Link]] | None = None,
) -> Window
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| group | 输入 | torch.distributed进程组，后端必须为hccl。窗口的rank和nrank取自该进程组，nrank必须满足2 ≤ nrank ≤ 256。 |
| name | 输入 | 可选，窗口名称，同时作为区域标签前缀和URMA共享队列标签前缀：屏障区域为"\<name>_barrier"，第i个业务区域为"\<name>_mem\<i>"；省略时使用HCCL通信域名作为前缀。同一通信域上的多个窗口必须使用不同的名称；同一窗口内区域名称不能重复，不同列表位置使用不同的_mem\<i>后缀。 |
| memories | 输入 | 可选，业务内存列表，每项为`(tensor, protocol)`二元组。tensor必须是NPU设备上的连续Tensor；protocol为[pypto_pro.language.distribute.Protocol](basic_data_structures/Protocol.md)枚举值的按位或组合，具体成员与取值参见该文档。各区域按列表顺序注册；每个区域的大小为`tensor.numel() * tensor.element_size()`，必须大于0且为32字节的整数倍。省略时不注册业务内存，窗口只包含屏障区域。 |
| layer | 输入 | HCCL网络层级。`-1`表示自动选择最高层，显式取值可通过[pypto_pro.language.distribute.get_topology](get_topology.md)查询（`topology.layers[i].id`），且必须存在于该通信域的rank graph中，否则在本接口中报错；建链时会校验并记录解析后的层级。UB_MEM通道按对端从内层向外层搜索并选择第一条UB_MEM链路；URMA通道的链路完全由`links`计划指定。 |
| links | 输入 | 可选，URMA通道计划，类型为`Sequence[Sequence[Link]]`（列表或元组）；Link对象通常由[get_topology](get_topology.md)的`get_links`查询得到。外层列表的每个内层列表（内层link组）对应一个本地提交队列（Jetty），内层列表是一组共享同一本端端点的Link，不能为空；展平时保留调用方指定的顺序，先遍历外层组、再遍历组内Link，依次对应设备侧通道表下标0、1、…，供[channel](channel.md)的`index`和[Window.channel_at](Window-channel_at.md)使用。计划中的Link应从本rank指向对端，协议为URMA可用的UB链路（UB_CTP、UBC_TP、UB_RTP）。注册了Protocol.URMA区域时links必须非空；仅注册Protocol.UB_MEM时可省略。内层列表为空、Link缺少端点信息或同组Link本端端点不一致时，本接口在建链时报错。 |

## 返回值说明

返回已连接的[pypto_pro.language.distribute.Window](Window.md)对象，可直接作为Kernel参数启动使用。使用完毕后调用Window.close释放窗口。

## 约束说明

- 必须在所有rank上共同调用；每个rank必须传入相同顺序、相同名称（由name和列表位置决定）且大小一致的memories，否则建链失败。
- memories中包含Protocol.URMA区域时，links必须是非空列表；每个内层link组不能为空，且组内所有Link必须共享同一本端端点，否则建链失败。
- links中的Link应为本rank出发的链路，通常通过[get_topology](get_topology.md)按对端和协议查询；展平后的通道下标供设备侧接口在Kernel内选择通道使用。
- links计划的组序和组内Link顺序会原样映射到通道表下标，本接口不会按层级、对端或协议重新排序。
- 窗口会持有memories中每个tensor的引用，直到调用[Window.close](Window.md)释放窗口。临时Tensor（如`torch.empty(...)`）无需调用方额外保活。
- 本接口返回的窗口已经完成建链，不再提供单独的注册内存或连接接口。

## 调用示例

```python
import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


def _build_links(group):
    """从下一个rank开始按环形顺序为每个对端选择第一条UB_CTP链路。"""
    topo = pld.get_topology(group)
    plan = []
    for offset in range(1, topo.rank_size):
        peer = (topo.rank + offset) % topo.rank_size
        links = topo.get_links(peer, protocol=pld.CommProtocol.UB_CTP)
        assert links, f"rank {topo.rank}: no UB_CTP link to peer {peer}"
        plan.append([links[0]])
    return plan


@pl.jit
def probe_kernel(win: pld.Window, out: pl.Tensor[[2], pl.DT_INT64]):
    with pl.section_vector():
        if pl.get_block_idx() == 0:
            out[0] = win.rank()
            out[1] = win.nrank()


def run(rank: int, world_size: int):
    torch.npu.set_device(rank)
    dist.init_process_group(
        backend="hccl",
        init_method=f"tcp://{os.getenv('MASTER_ADDR', '127.0.0.1')}:{os.getenv('MASTER_PORT', '8361')}",
        world_size=world_size,
        rank=rank,
    )
    group = dist.distributed_c10d._get_default_group()

    ws = torch.zeros(4096, dtype=torch.uint8, device="npu")
    win = pld.create_window(
        group,
        name="probe_window",
        memories=[(ws, pld.Protocol.UB_MEM | pld.Protocol.URMA)],
        links=_build_links(group),
    )

    out = torch.full((2,), -1, dtype=torch.int64).npu()
    probe_kernel(win, out)
    torch.npu.synchronize()
    assert out.cpu().tolist() == [rank, world_size]

    win.close()
    dist.destroy_process_group()
```
