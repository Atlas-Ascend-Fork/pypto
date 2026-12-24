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

设备侧Kernel内通过Window参数按下标查询已获取的通道资源，返回供[Channel.init](Channel-init.md)使用的资源句柄。通道表由[create_window](create_window.md)的`links`计划按外层组序→内层Link序展平得到（保留Host侧指定的顺序），下标从0开始，所选Link决定通道的目的端。该接口只在Kernel的Vector执行域内可用，Kernel外调用会报错。

## 函数原型

```python
pypto_pro.language.distribute.Window.channel_at(
    index: int,
) -> int
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| index | 输入 | 通道表下标，取值范围为`[0, links计划展平后的总条目数)`。可使用编译期整数或Kernel内的运行期整型标量表达式；越界时sanitizer构建会触发错误。 |

## 返回值说明

| 返回值 | 说明 |
|---|---|
| int | 通道资源句柄（设备侧int64），传递给[Channel.init](Channel-init.md)。 |

## 约束说明

- 只能在Kernel的Vector执行域内调用。
- `index`必须是非负整型标量，且小于`links`计划展平后的总Link数；越界时sanitizer构建会触发错误。
- 窗口必须至少注册一个Protocol.URMA区域，并通过`create_window`提供非空`links`计划；未注册Protocol.URMA区域或未提供`links`时没有可用通道。
- 返回的句柄只用于初始化Channel对象，不应解释为普通整数参与算术运算。

## 调用示例

编译期下标：

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def channel_at_kernel(win: pld.Window, ws: pl.Tensor[[1024], pl.DT_UINT8],
                      src: pl.Tensor[[64], pl.DT_UINT8]):
    with pl.section_vector():
        # 通道表下标由Host侧links计划展平顺序决定；下标0对应计划中的第一个Link。
        ch = pld.Channel()
        ch.init(win.channel_at(0), 0x2000)
        ch.write(ch.remote_ptr(ws), src)
        ch.drain()
```

运行期下标（数组场景）：

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def channel_at_array_kernel(win: pld.Window):
    with pl.section_vector():
        # 按通道表下标逐个初始化；计划至少需要4个Link。
        channels = pl.array(4, type=pld.Channel)
        for i in pl.range(4):
            channels[i].init(win.channel_at(i), 0x3000 + i * 256)
            channels[i].lock()
            channels[i].unlock()
```
