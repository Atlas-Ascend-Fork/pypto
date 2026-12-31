# pypto_pro.language.ssbuf_store

## 产品支持情况

<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id1 -->
<!-- npu="960" id2 -->
- Ascend 960DT系列产品：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- Atlas A3系列产品：不支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- Atlas A2系列产品：不支持
<!-- end id4 -->

## 功能说明

将Kernel中的局部结构体写入SSBUF（SuperScalar Buffer）的指定字节偏移处。用于向接收端传递批次号、块号、地址偏移等少量元数据。接收端通过[pypto_pro.language.ssbuf_load](ssbuf_load.md)读取数据。

## 函数原型

```python
pypto_pro.language.ssbuf_store(
    struct_var: Struct,
    offset: int,
    /,
) -> None
```

## 参数说明

两个参数均按位置传入。

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| struct_var | 输入 | 通过[pypto_pro.language.struct](../utilities/struct.md)创建的具名局部结构体，写入前应初始化各字段。 |
| offset | 输入 | 相对于SSBUF起始地址的字节偏移，支持整数常量和整数类型的Scalar表达式。取值范围和对齐要求见[约束说明](#约束说明)。 |

## 约束说明

- 收发双方须使用布局一致的具名结构体和相同的字节偏移。标量流水（S）按32位字搬运，结构体的大小（含填充）须为4字节的整数倍，类型对齐至少为4字节。
- 调用方须保证偏移非负、按4字节对齐且满足目标设备的对齐要求，整个区间`[offset, offset + sizeof(struct_var))`须位于当前核的可用SSBUF空间内。
- 跨核传输时，收发双方须在同一AI Core上执行同一个混合Kernel（MIX Kernel），才能共享SSBUF。
- 多个发送端不得同时写入重叠的地址区间。跨核传输时，写入完成后须调用[pypto_pro.language.system.set_cross_core](../synchronization/set_cross_core.md)通知接收端。

<!-- npu="950" id5 -->
- Ascend 950PR&950DT系列产品的SSBUF读写指令要求32字节对齐。
<!-- end id5 -->

## 返回值说明

无。

## 调用示例

Vector 0将一条消息写入SSBUF的偏移0处，Cube收到通知后从同一位置读取消息。字段`message.offset`的值32768是消息内容，SSBUF的读写偏移均为0。

```python
import pypto_pro.language as pl
import torch
import torch_npu


@pl.jit()
def ssbuf_copy_kernel(out: pl.Tensor[[3], pl.DT_INT32]):
    # Cube通过SSBUF接收Vector 0发送的结构体，并将各字段依次写入out。
    message = pl.struct("Message", batch=0, block=0, offset=0)

    with pl.section_vector():
        message.batch = 8
        message.block = 1
        message.offset = 32768
        if pl.get_subblock_idx() == 0:
            pl.ssbuf_store(message, 0)
            pl.system.set_cross_core(
                pipe=pl.PipeType.S,
                event_id=15,
                sync_mode=pl.CrossCoreSyncMode.UNICAST_BLOCK,
            )

    with pl.section_cube():
        pl.system.wait_cross_core(
            pipe=pl.PipeType.S,
            event_id=15,
            sync_mode=pl.CrossCoreSyncMode.UNICAST_BLOCK,
        )
        pl.ssbuf_load(message, 0)
        out[0] = message.batch
        out[1] = message.block
        out[2] = message.offset


out = torch.full((3,), -1, dtype=torch.int32, device="npu:0")
ssbuf_copy_kernel[1](out)
torch.npu.synchronize()
assert out.cpu().tolist() == [8, 1, 32768]
```
