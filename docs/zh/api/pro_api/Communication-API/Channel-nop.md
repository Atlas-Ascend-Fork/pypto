# pypto_pro.language.distribute.Channel.nop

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

向通道提交一条不搬运数据的NOP WQE，占用一个WQEBB。

## 函数原型

```python
pypto_pro.language.distribute.Channel.nop(
    *,
    submit: bool = True,
    timeout: int | None = None,
    option: UrmaOption | int = UrmaOption.DEFAULT) -> None
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| submit | 输入 | 编译期布尔值。False只暂存WQE，True（默认）立即发布。 |
| timeout | 输入 | 编译期设备cycle上限，取值范围为[0, 2^63-1]；None表示永久等待；0表示不等待。 |
| option | 输入 | WQE控制标志，[pypto_pro.language.distribute.UrmaOption](basic_data_structures/UrmaOption.md)编译期常量或等价的整型位掩码常量，必须包含CQE。 |

## 返回值说明

无。

## 约束说明

- 每次独立提交都会计入一次完成，因此option必须包含CQE；需要等待完成时调用[Channel.drain](Channel-drain.md)。
- 只提交一个WQEBB；不带SGE和远端地址，不访问对端窗口。
- 通道操作必须在Vector执行域内发起。

## 调用示例

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def channel_nop_kernel(win: pld.Window, ws: pl.Tensor[[1024], pl.DT_UINT8],
                       src: pl.Tensor[[64], pl.DT_UINT8]):
    with pl.section_vector():
        me = win.rank()
        nr = win.nrank()

        ch = pld.channel(win, 0x2000, peer=(me + 1) % nr)
        ch.nop()
        ch.drain()
        # 单WQEBB写后接一条NOP，再用submit统一发布并等待两条完成。
        ch.write(ch.remote_ptr(ws), src, submit=False)
        ch.nop(submit=False)
        ch.submit()
        ch.drain()
```
