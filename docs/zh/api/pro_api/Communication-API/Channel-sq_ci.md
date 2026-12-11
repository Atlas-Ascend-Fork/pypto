# pypto_pro.language.distribute.Channel.sq_ci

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

返回已回收的SQ索引，单位为WQEBB。该值由CQ轮询推进：显式调用[Channel.drain](Channel-drain.md)消费CQE，或write/read等操作因队列容量不足触发自动回收时，该值随之推进；它不是硬件完成信号。

## 函数原型

```python
pypto_pro.language.distribute.Channel.sq_ci() -> int
```

## 参数说明

无。

## 返回值说明

| 返回值 | 说明 |
|---|---|
| int | 已回收的SQ索引（uint32，WQEBB数）。 |

## 约束说明

- 设备侧运行时值，只能在kernel内使用。
- 该值不是硬件完成信号：未发生CQ轮询时，即使引擎已完成也不会推进；非阻塞完成判断用[Channel.try_drain](Channel-try_drain.md)。
- 共享对端队列时，应在[Channel.lock](Channel-lock.md)/[Channel.unlock](Channel-unlock.md)范围内读取。

## 调用示例

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def channel_sq_ci_kernel(win: pld.Window, ws: pl.Tensor[[1024], pl.DT_UINT8],
                         src: pl.Tensor[[64], pl.DT_UINT8]):
    with pl.section_vector():
        me = win.rank()
        nr = win.nrank()
        ch = pld.channel(win, 0x2000, peer=(me + 1) % nr)
        ch.write(ch.remote_ptr(ws), src)
        ch.drain()
        # CQ轮询（drain或容量不足时的自动回收）推进sq_ci；与sq_pi、sq_depth配合可判断SQ剩余容量。
        free = ch.sq_depth() - (ch.sq_pi() - ch.sq_ci())
        if free > 0:
            ch.write(ch.remote_ptr(ws), src)
        ch.drain()
```
