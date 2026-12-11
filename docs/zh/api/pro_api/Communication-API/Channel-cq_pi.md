# pypto_pro.language.distribute.Channel.cq_pi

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

返回期望的CQE计数（CQ生产者索引）。

## 函数原型

```python
pypto_pro.language.distribute.Channel.cq_pi() -> int
```

## 参数说明

无。

## 返回值说明

| 返回值 | 说明 |
|---|---|
| int | 期望CQE计数（uint32）。 |

## 约束说明

- 设备侧运行时值，只能在kernel内使用。
- [Channel.drain](Channel-drain.md)的`target`默认为该值。
- 共享对端队列时，应在[Channel.lock](Channel-lock.md)/[Channel.unlock](Channel-unlock.md)范围内读取。

## 调用示例

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def channel_cq_pi_kernel(win: pld.Window):
    with pl.section_vector():
        me = win.rank()
        nr = win.nrank()
        ch = pld.channel(win, 0x2000, peer=(me + 1) % nr)
        ch.drain(target=ch.cq_pi())
```
