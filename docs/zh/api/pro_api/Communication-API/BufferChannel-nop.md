# pypto_pro.language.distribute.BufferChannel.nop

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

向暂存缓冲区追加一个不搬运数据的NOP WQE，占用一个WQEBB。

## 函数原型

```python
pypto_pro.language.distribute.BufferChannel.nop(
    *, option: UrmaOption | int = UrmaOption.DEFAULT) -> None
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| option | 输入 | 追加WQE的BODY标志字节，编译期[UrmaOption](basic_data_structures/UrmaOption.md)常量或等价的整型位掩码常量，CQE位会被忽略。 |

## 返回值说明

无。

## 约束说明

- 该接口只追加，不发布，也没有submit和timeout参数。缓冲区满时触发错误，不会自动提交；必须调用[BufferChannel.submit](BufferChannel-submit.md)才会发布。
- 作为批次最后一条WQE时，批次的完成由该NOP携带：[BufferChannel.submit](BufferChannel-submit.md)在最后一条暂存WQE上统一设置FENCE和CQE。
- NOP不带SGE和远端地址，不访问对端窗口。

## 调用示例

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def buffer_channel_nop_kernel(win: pld.Window, ws: pl.Tensor[[1024], pl.DT_UINT8],
                              src: pl.Tensor[[64], pl.DT_UINT8]):
    with pl.section_vector():
        me = win.rank()
        nr = win.nrank()

        ch = pld.channel(win, 0x2000, peer=(me + 1) % nr)
        bch = pld.buffer_channel(ch, 0x4000, 4096)
        # 写后追加NOP，批次共两个WQEBB；再用一条独立的NOP携带批次完成。
        bch.write(ch.remote_ptr(ws), src)
        bch.nop()
        bch.submit()
        bch.drain()
        bch.nop()
        bch.submit()
        bch.drain()
```
