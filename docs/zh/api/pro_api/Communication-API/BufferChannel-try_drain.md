# pypto_pro.language.distribute.BufferChannel.try_drain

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

非阻塞地回收基础通道CQ队首已就绪的CQE，并保留当前暂存批次。

## 函数原型

```python
pypto_pro.language.distribute.BufferChannel.try_drain(
    *,
    max: int | None = None,
) -> int
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| max | 输入 | 可选。整数，表示本次最多回收的CQE条数，取值范围为[0, 2^31-1]；0或None表示不限制条数。仅支持关键字传参。 |

## 返回值说明

| 返回值 | 说明 |
|---|---|
| int | 回收后的累计CQE位置（基础通道CQ CI，CQ消费者索引，uint32）。无进展时返回原位置；可与`submit()`返回的ticket（完成票据）按uint32计数回绕规则比较。 |

## 约束说明

- 不等待、不阻塞，调用后立即返回。
- 不执行隐式刷新或提交，暂存批次保持不变；需要先显式调用[BufferChannel.submit](BufferChannel-submit.md)发布批次，`try_drain`只回收已发布批次的完成记录。
- 遇到未就绪项立即停止；遇到错误CQE时与[BufferChannel.drain](BufferChannel-drain.md)一样触发错误。
- 返回值为uint32累计位置，会回绕；判断是否到达`submit()`返回的ticket时，应使用uint32差值距离：ticket减去当前位置为0或大于等于2^31表示已到达，否则表示仍在ticket之前。
- `max`取值无效（负数或超过2^31-1）时，编译期常量在解析期报错，运行期值在sanitizer构建触发错误。
- 多个AIV共享同一Jetty时，应在[Channel.lock](Channel-lock.md)/[Channel.unlock](Channel-unlock.md)范围内调用。

## 调用示例

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def buffer_channel_try_drain_kernel(win: pld.Window, ws: pl.Tensor[[1024], pl.DT_UINT8],
                                    src: pl.Tensor[[64], pl.DT_UINT8]):
    with pl.section_vector():
        ch = pld.channel(win, 0x2000, index=0)
        bch = pld.buffer_channel(ch, 0x4000, 4096)
        bch.write(ch.remote_ptr(ws), src)
        ticket = bch.submit()
        # 暂存下一批；try_drain不会隐式提交它。
        bch.write(ch.remote_ptr(ws), src)
        while True:
            if bch.try_drain(max=4) == ticket:
                break
            pl.system.nop(200)
        # 显式提交暂存批次，返回的ticket可用于定向drain。
        next_ticket = bch.submit()
        bch.drain(target=next_ticket)
```
