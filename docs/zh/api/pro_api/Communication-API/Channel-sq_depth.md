# pypto_pro.language.distribute.Channel.sq_depth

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

返回SQ容量，单位为WQEBB。

## 函数原型

```python
pypto_pro.language.distribute.Channel.sq_depth() -> int
```

## 参数说明

无。

## 返回值说明

| 返回值 | 说明 |
|---|---|
| int | SQ容量（uint32，WQEBB数）。 |

## 约束说明

- 设备侧运行时值，只能在kernel内使用。
- 定位发布（[Channel.submit](Channel-submit.md)的`num_wqebb`）时，调用者应保证`num_wqebb`不超过SQ剩余容量（`sq_depth`减去`sq_pi`与`sq_ci`之差）。

## 调用示例

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def channel_sq_depth_kernel(win: pld.Window, ws: pl.Tensor[[1024], pl.DT_UINT8],
                            src: pl.Tensor[[64], pl.DT_UINT8]):
    with pl.section_vector():
        me = win.rank()
        nr = win.nrank()
        ch = pld.channel(win, 0x2000, peer=(me + 1) % nr)
        # SQ剩余容量 = 总容量 - 未回收的WQEBB数。
        free = ch.sq_depth() - (ch.sq_pi() - ch.sq_ci())
        if free > 0:
            ch.write(ch.remote_ptr(ws), src)
        ch.drain()
```
