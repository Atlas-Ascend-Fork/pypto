# pypto_pro.language.distribute.BufferChannel.init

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

使用已打开的基础Channel对象和调用方预留的UB暂存缓冲区，原地初始化一个已分配的BufferChannel对象。支持普通BufferChannel对象以及`pl.array(..., type=pld.BufferChannel)`数组元素。

## 函数原型

```python
pypto_pro.language.distribute.BufferChannel.init(
    ch: Channel,
    ub_buf: int,
    buf_bytes: int,
) -> None
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| ch | 输入 | 已初始化的基础Channel对象。 |
| ub_buf | 输入 | 暂存缓冲区的UB字节地址，可以是编译期整数或Kernel内的整型标量地址表达式。必须按64字节对齐，且不能与Tile或其他通道的暂存区重叠。 |
| buf_bytes | 输入 | 暂存缓冲区大小，编译期整数，至少为128字节且为64字节的整数倍；`buf_bytes / 64`不能超过基础Channel的SQ深度。 |

## 返回值说明

无。

## 约束说明

- BufferChannel对象必须先通过`pld.BufferChannel()`或`pl.array(..., type=pld.BufferChannel)`分配。
- 基础Channel必须已经初始化，且其UB暂存区与`ub_buf`不重叠；二者生命周期保持一致。
- `init`只能在Vector执行域中调用；初始化后的对象才能调用write、read、submit、drain等方法。
- `ub_buf`为运行期表达式时，调用方需要自行保证UB地址范围和生命周期满足要求。

## 调用示例

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def buffer_channel_init_kernel(win: pld.Window, ws: pl.Tensor[[1024], pl.DT_UINT8],
                               src: pl.Tensor[[64], pl.DT_UINT8]):
    with pl.section_vector():
        ch = pld.Channel()
        ch.init(win.channel_at(0), 0x2000)

        bch = pld.BufferChannel()
        bch.init(ch, 0x4000, 4096)
        bch.write(ch.remote_ptr(ws), src)
        bch.submit()
        bch.drain()

        bchs = pl.array(2, type=pld.BufferChannel)
        for i in pl.range(2):
            bchs[i].init(ch, 0x5000 + i * 512, 512)
            bchs[i].nop()
```
