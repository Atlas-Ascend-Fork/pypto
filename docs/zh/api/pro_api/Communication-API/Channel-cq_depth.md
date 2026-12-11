# pypto_pro.language.distribute.Channel.cq_depth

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

返回CQ容量，单位为CQE。

## 函数原型

```python
pypto_pro.language.distribute.Channel.cq_depth() -> int
```

## 参数说明

无。

## 返回值说明

| 返回值 | 说明 |
|---|---|
| int | CQ容量（uint32，CQE数）。 |

## 约束说明

- 设备侧运行时值，只能在kernel内使用。
- 定位发布（[Channel.submit](Channel-submit.md)）时，调用者应保证未消费的CQE数（`cq_pi`减去`cq_ci`）与本次请求的`num_cqe`之和不超过该容量。

## 调用示例

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def channel_cq_depth_kernel(win: pld.Window, ws: pl.Tensor[[1024], pl.DT_UINT8],
                            src: pl.Tensor[[64], pl.DT_UINT8]):
    with pl.section_vector():
        me = win.rank()
        nr = win.nrank()
        ch = pld.channel(win, 0x2000, peer=(me + 1) % nr)
        # 未消费的CQE数应小于CQ容量，再决定是否提交新的请求。
        if ch.cq_pi() - ch.cq_ci() < ch.cq_depth():
            ch.write(ch.remote_ptr(ws), src)
        ch.drain()
```
