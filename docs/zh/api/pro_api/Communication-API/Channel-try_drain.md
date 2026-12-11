# pypto_pro.language.distribute.Channel.try_drain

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

非阻塞地检查本通道是否还有未完成的引擎操作。

## 函数原型

```python
pypto_pro.language.distribute.Channel.try_drain() -> bool
```

## 参数说明

无。

## 返回值说明

| 返回值 | 说明 |
|---|---|
| bool | True表示本通道没有未完成的引擎操作；False表示仍有操作未完成。 |

## 约束说明

- 不等待、不阻塞，调用后立即返回。
- 不发布通过submit=False暂存的WQE；这些WQE需要调用[Channel.submit](Channel-submit.md)。
- 依据完成队列中最新期望完成记录的owner位判断：已消费的完成计数达到或超过本通道期望计数时直接返回True（可能由其他调用者已完成回收）；依赖按序完成（默认及缓冲选项），不回收CQE、不触发错误；CQE由[Channel.drain](Channel-drain.md)回收。
- 作用范围与[Channel.submit](Channel-submit.md)一致，是本通道级别的检查。

## 调用示例

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def channel_try_drain_kernel(win: pld.Window, ws: pl.Tensor[[1024], pl.DT_UINT8],
                             src: pl.Tensor[[64], pl.DT_UINT8]):
    with pl.section_vector():
        me = win.rank()
        nr = win.nrank()

        ch = pld.channel(win, 0x2000, peer=(me + 1) % nr)
        ch.write(ch.remote_ptr(ws), src, submit=False)
        ch.submit()
        # 在引擎写完成前持续轮询，并用nop退避等待。
        while True:
            if ch.try_drain():
                break
            pl.system.nop(200)
```
