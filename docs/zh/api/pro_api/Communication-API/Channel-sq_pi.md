# pypto_pro.language.distribute.Channel.sq_pi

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

返回SQ（Submission Queue，提交队列）生产者索引，单位为WQEBB，包含通过`submit=False`入队但尚未发布的WQE。

## 函数原型

```python
pypto_pro.language.distribute.Channel.sq_pi() -> int
```

## 参数说明

无。

## 返回值说明

| 返回值 | 说明 |
|---|---|
| int | SQ生产者索引（uint32，WQEBB数）。 |

## 约束说明

- 设备侧运行时值，只能在kernel内使用。
- 共享对端队列时，应在[Channel.lock](Channel-lock.md)/[Channel.unlock](Channel-unlock.md)范围内读取。
- [Channel.sq_ci](Channel-sq_ci.md)与[Channel.cq_ci](Channel-cq_ci.md)在CQ轮询中推进：显式调用[Channel.drain](Channel-drain.md)消费CQE，或write/read等操作因队列容量不足触发自动回收时，两者随之推进；它们不是硬件完成信号。非阻塞完成判断用[Channel.try_drain](Channel-try_drain.md)。

## 调用示例

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def channel_sq_pi_kernel(win: pld.Window, ws: pl.Tensor[[1024], pl.DT_UINT8],
                         src: pl.Tensor[[64], pl.DT_UINT8]):
    with pl.section_vector():
        me = win.rank()
        nr = win.nrank()
        ch = pld.channel(win, 0x2000, peer=(me + 1) % nr)
        # 暂存一条写请求：sq_pi随之推进，与sq_ci之差即尚未回收的WQEBB数。
        ch.write(ch.remote_ptr(ws), src, submit=False)
        if ch.sq_pi() - ch.sq_ci() > 0:
            ch.submit()
        ch.drain()
```
