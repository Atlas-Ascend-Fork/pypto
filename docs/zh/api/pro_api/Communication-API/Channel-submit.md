# pypto_pro.language.distribute.Channel.submit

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

发布已暂存的WQE（doorbell），返回发布后的完成票据（ticket，即CQ PI，CQ生产者索引，表示期望CQE计数），可直接作为[Channel.drain](Channel-drain.md)的`target`，也可与[Channel.try_drain](Channel-try_drain.md)返回的CQ CI（CQ消费者索引）比较判断完成。无参数时按当前头部发布；带`num_wqebb`/`num_cqe`关键字参数时按定位区间发布，供直接向SQ写入WQE的调用者使用。

## 函数原型

```python
pypto_pro.language.distribute.Channel.submit(
    *,
    num_wqebb: int | None = None,
    num_cqe: int | None = None,
) -> int
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| num_wqebb | 输入 | 可选。调用者已在当前[Channel.sq_pi](Channel-sq_pi.md)位置写好，但尚未推进头部的WQEBB数；省略或为None时等价于0；取值为[0, 2^32-1]的整数。仅支持关键字传参。 |
| num_cqe | 输入 | 可选。该发布区间请求的CQE数，不得超过`num_wqebb`；省略或为None时等价于0；取值为[0, 2^32-1]的整数。仅支持关键字传参。 |

## 返回值说明

| 返回值 | 说明 |
|---|---|
| int | 发布后的完成票据（ticket，即CQ PI，CQ生产者索引，uint32，表示期望CQE计数），可作为[Channel.drain](Channel-drain.md)的`target`，也可与[Channel.try_drain](Channel-try_drain.md)返回的CQ CI（CQ消费者索引）比较判断完成。 |

## 约束说明

- 无参数时只触发doorbell，不改变头部与CQE计数，返回当前`cq_pi`。
- 定位发布要求调用者已把对应WQE写入SQ且未推进头部；每次非零调用都会按`num_wqebb`推进头部、按`num_cqe`增加期望CQE计数，重复调用会重复推进。
- 定位发布要求调用者在写入前确认区间不超过SQ剩余容量（`sq_depth - (sq_pi - sq_ci)`）；超出容量时sanitizer构建会在发布时触发错误。
- `num_cqe`不得超过`num_wqebb`；两侧均为编译期常量时在解析期校验，否则在设备侧触发错误。
- `num_wqebb`与`num_cqe`仅支持关键字传参，不接受位置参数。
- 多个AIV共享同一Jetty时应在[Channel.lock](Channel-lock.md)/[Channel.unlock](Channel-unlock.md)范围内调用。
- submit只发布请求，不等待通信完成；需要等待完成时调用[Channel.drain](Channel-drain.md)。

## 调用示例

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def channel_submit_kernel(win: pld.Window, ws: pl.Tensor[[1024], pl.DT_UINT8],
                          src_a: pl.Tensor[[64], pl.DT_UINT8],
                          src_b: pl.Tensor[[64], pl.DT_UINT8]):
    with pl.section_vector():
        ch = pld.channel(win, 0x2000, index=0)
        dst = ch.remote_ptr(ws)
        # 暂存两条写请求，由一次submit统一发布；返回值可直接作为drain目标。
        ch.write(dst, src_a, submit=False)
        ch.write(dst + 64, src_b, submit=False)
        target = ch.submit()
        ch.drain(target=target)
```
