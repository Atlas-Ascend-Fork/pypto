# pypto_pro.language.distribute.BufferChannel.read_reduce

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

追加一个读取并逐元素归约的操作到暂存缓冲区。

## 函数原型

```python
pypto_pro.language.distribute.BufferChannel.read_reduce(
    dst: Tensor, src: Ptr, /, *, op: ReduceOp,
    option: UrmaOption | int = UrmaOption.DEFAULT) -> None
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| dst | 输出 | 本地GM累加Tensor。元素类型必须与src指针一致，支持DT_INT8、DT_INT16、DT_INT32、DT_UINT32、DT_FP16、DT_FP32、DT_BF16。数据量不能超过256 MiB，字节数必须为32的整数倍；Tensor必须是连续的ND行主序布局。引擎写入dst，内容只能在[BufferChannel.drain](BufferChannel-drain.md)之后读取。 |
| src | 输入 | 远端源地址，由基础通道的Channel.remote_ptr返回或在其基础上偏移得到，必须保持在同一URMA区域内。 |
| op | 输入 | 归约模式，[pypto_pro.language.distribute.ReduceOp](basic_data_structures/ReduceOp.md)枚举值，必填。 |
| option | 输入 | 追加WQE的BODY标志字节，编译期[UrmaOption](basic_data_structures/UrmaOption.md)常量或等价的整型位掩码常量，CQE位会被忽略。 |

## 返回值说明

无。

## 约束说明

- 读取结果由引擎异步写入，需在[BufferChannel.drain](BufferChannel-drain.md)之后使用。
- 多个rank同时归约到同一目标地址时，对目的地址的归约操作由硬件串行化，但不同对端工作队列的提交与到达顺序不保证。强放置顺序只能约束同一对端（同一工作队列）内的SQE顺序；跨对端的累加顺序不保证。若需要确定性的浮点累加顺序，应逐对端提交并[BufferChannel.drain](BufferChannel-drain.md)等待。

## 调用示例

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def buffer_channel_read_reduce_kernel(win: pld.Window, ws: pl.Tensor[[1024], pl.DT_UINT8],
                                      acc: pl.Tensor[[16], pl.DT_FP32]):
    with pl.section_vector():
        me = win.rank()
        nr = win.nrank()

        ch = pld.channel(win, 0x2000, peer=(me + 1) % nr)
        bch = pld.buffer_channel(ch, 0x4000, 4096)
        src = pl.make_ptr(ch.remote_ptr(ws), pl.DT_FP32)
        bch.read_reduce(acc, src, op=pld.ReduceOp.SUM)
        bch.submit()
        bch.drain()
```
