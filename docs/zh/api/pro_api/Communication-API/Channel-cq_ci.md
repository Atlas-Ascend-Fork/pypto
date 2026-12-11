# pypto_pro.language.distribute.Channel.cq_ci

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

返回已消费的CQE计数。该值由CQ轮询推进：显式调用[Channel.drain](Channel-drain.md)消费CQE，或write/read等操作因队列容量不足触发自动回收时，该值随之推进。

## 函数原型

```python
pypto_pro.language.distribute.Channel.cq_ci() -> int
```

## 参数说明

无。

## 返回值说明

| 返回值 | 说明 |
|---|---|
| int | 已消费CQE计数（uint32）。 |

## 约束说明

- 设备侧运行时值，只能在kernel内使用。
- 该值不是硬件完成信号：未发生CQ轮询时，即使引擎已完成也不会推进；非阻塞完成判断用[Channel.try_drain](Channel-try_drain.md)。
- 共享对端队列时，应在[Channel.lock](Channel-lock.md)/[Channel.unlock](Channel-unlock.md)范围内读取。

## 调用示例

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def channel_cq_ci_kernel(win: pld.Window):
    with pl.section_vector():
        me = win.rank()
        nr = win.nrank()
        ch = pld.channel(win, 0x2000, peer=(me + 1) % nr)
        # cq_ci由CQ轮询推进（drain或容量不足时的自动回收）；与cq_pi比较可判断还有多少完成待消费。
        consumed = ch.cq_ci()
        expected = ch.cq_pi()
        if consumed < expected:
            ch.drain(target=expected)
```
