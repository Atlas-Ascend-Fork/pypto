# pypto_pro.language.distribute.Window.channel_at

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

设备侧Kernel内通过Window参数查询已获取的通道资源，返回供[Channel.init](Channel-init.md)使用的资源句柄。该接口只在Kernel的Vector执行域内可用，Host侧Window对象不提供此方法。

## 函数原型

```python
pypto_pro.language.distribute.Window.channel_at(
    index: int | None = None,
    *,
    peer: int | None = None,
) -> int
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| index | 输入 | 通道表下标，与`peer`二选一。可使用编译期或运行期整型标量。共享窗口下通道表按AIV排列（每个AIV一个Jetty），有效范围为`[0, 当前设备的AIV数量)`；per-endpoint窗口下通道表按对端排列（跳过当前rank），有效范围为`[0, win.nrank() - 1)`。越界会在运行时触发错误。 |
| peer | 输入 | 目的rank，与`index`二选一。取值范围为`[0, win.nrank())`，必须是非负整型标量，Kernel内整型表达式可用。使用与`pld.channel(..., peer=...)`一致的peer映射策略：per-endpoint窗口下不能等于当前rank；共享窗口下使用当前AIV自己的Jetty，应使用`index`形式。 |

## 返回值说明

| 返回值 | 说明 |
|---|---|
| int | 通道资源句柄（设备侧int64），传递给[Channel.init](Channel-init.md)。 |

## 约束说明

- 只能在Kernel的Vector执行域内调用。
- `index`与`peer`必须且只能提供一个。
- 共享窗口（`win.is_shared()`为True）下每个AIV拥有独立Jetty，使用`index`形式；per-endpoint窗口下每个对端对应一个Jetty，使用`peer`形式。
- per-endpoint窗口下peer不能等于当前rank，否则会解析到错误的Jetty。
- 返回的句柄只用于初始化Channel对象，不应解释为普通整数参与算术运算。

## 调用示例

共享窗口（使用`index`形式）：

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def shared_channel_at_kernel(win: pld.Window, ws: pl.Tensor[[1024], pl.DT_UINT8],
                             src: pl.Tensor[[64], pl.DT_UINT8]):
    with pl.section_vector():
        # 共享窗口：通道表按AIV排列，index 取当前AIV的下标。
        aiv = pl.get_block_idx() * pl.get_subblock_num() + pl.get_subblock_idx()
        ch = pld.Channel()
        ch.init(win.channel_at(aiv), 0x2000)
        ch.write(ch.remote_ptr(ws), src)
        ch.drain()
```

per-endpoint窗口（使用`peer`形式）：

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def per_endpoint_channel_at_kernel(win: pld.Window):
    with pl.section_vector():
        # per-endpoint窗口：peer 不能等于当前rank。
        me, nr = win.rank(), win.nrank()
        channels = pl.array(4, type=pld.Channel)
        for i in pl.range(4):
            channels[i].init(win.channel_at(peer=(me + 1) % nr), 0x3000 + i * 256)
            channels[i].lock()
            channels[i].unlock()
```
