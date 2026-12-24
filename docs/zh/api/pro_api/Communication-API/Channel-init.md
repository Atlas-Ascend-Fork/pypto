# pypto_pro.language.distribute.Channel.init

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

使用通信资源句柄和UB暂存区原地初始化一个已分配的Channel对象。支持普通Channel对象以及`pl.array(..., type=pld.Channel)`数组元素。

## 函数原型

```python
pypto_pro.language.distribute.Channel.init(
    handle: int,
    ub_buf: int,
) -> None
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| handle | 输入 | 由[win.channel_at](Window-channel_at.md)按通道表下标获取的通道资源句柄；通道表由create_window的links计划展平得到。 |
| ub_buf | 输入 | UB暂存区字节地址。可以是编译期整数，也可以是Kernel内的整型标量地址表达式，例如`UB_BASE + i * 256`。地址必须按64字节对齐，至少为`pld.CHANNEL_UB_BYTES`（256）字节，且不能与Tile或其他通道的暂存区重叠。 |

## 返回值说明

无。

## 约束说明

- Channel对象必须先通过`pld.Channel()`或`pl.array(..., type=pld.Channel)`分配。
- `init`只能在Vector执行域中调用；初始化后的对象才能调用write、read、submit、drain等方法。
- `ub_buf`为运行期表达式时，调用方需要自行保证UB地址范围和生命周期满足要求。

## 调用示例

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def channel_init_kernel(win: pld.Window, ws: pl.Tensor[[1024], pl.DT_UINT8],
                        src: pl.Tensor[[64], pl.DT_UINT8]):
    with pl.section_vector():
        # 单个Channel对象。
        ch = pld.Channel()
        ch.init(win.channel_at(0), 0x2000)
        ch.write(ch.remote_ptr(ws), src)
        ch.drain()

        # Channel数组，按循环下标动态初始化。
        channels = pl.array(8, type=pld.Channel)
        for i in pl.range(8):
            channels[i].init(win.channel_at(i), 0x3000 + i * 256)
            channels[i].lock()
            channels[i].unlock()
```
