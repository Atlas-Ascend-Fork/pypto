# pypto_pro.language.distribute.channel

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

在HCCL通信域的窗口上打开一个写引擎通道。通道绑定一个UB暂存区，用于向对端提交异步写、读、归约、NOP和原子操作。通道按[create_window](create_window.md)的`links`通道计划展平后的下标选择：`index`指向计划中的一个Link，决定通道的目的端和对端地址；Kernel内决定哪个AIV使用哪个下标。通道打开后，write和write_notify等方法不再接收peer参数。

Channel的方法由解析器拦截并转换为设备侧操作，在Kernel外调用会报错。通道对象可以通过本接口一次性打开并初始化，也可以先使用`pld.Channel()`分配对象，再调用[Channel.init](Channel-init.md)绑定资源；数组场景使用`pl.array(..., type=pld.Channel)`并逐个元素初始化。

## 函数原型

```python
pypto_pro.language.distribute.channel(
    win: Window,
    buffer: int,
    /,
    *,
    index: int,
) -> Channel
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| win | 输入 | 窗口，必须是Kernel的pypto_pro.language.distribute.Window参数。窗口必须至少注册了一个Protocol.URMA区域，并在create_window中提供了非空links计划。 |
| buffer | 输入 | UB暂存区地址，编译期整数。必须按64字节对齐，至少为pypto_pro.language.distribute.CHANNEL_UB_BYTES（256）字节，且不能与Tile或其他通道的暂存区重叠。前128字节用于存放对端和Jetty头部信息。 |
| index | 输入 | 通道表下标，取值范围为`[0, links计划展平后的总条目数)`，可以是编译期整数，也可以是Kernel内的整型标量表达式。下标按links计划外层组序→内层Link序展平编号，所选Link决定通道的目的端。越界时sanitizer构建会触发错误。 |

## 返回值说明

返回初始化完成的Channel设备侧对象，用于在Kernel的Vector执行域内调用写引擎方法。也可以通过`pld.Channel()`分配对象后调用[Channel.init](Channel-init.md)。

## 约束说明

- 只依赖标量操作，只能在Kernel的Vector执行域中创建和使用，不能作为普通Python对象构造或保存到主机侧。
- 使用本接口创建通道时必须是简单赋值的右值，不能放在控制流内部。通道对象存放在外层作用域：

  ```python
  ch = pypto_pro.language.distribute.channel(win, 0x2000, index=0)  # 正确
  ```

- 需要数组或动态下标初始化时，使用`pl.array(..., type=pld.Channel)`配合[Channel.init](Channel-init.md)逐个元素初始化。

- 窗口至少要有一个Protocol.URMA区域，且在create_window中提供非空links计划；否则无法获取通道资源。
- `index`必须落在links计划展平后的通道表范围内；越界时sanitizer构建会触发错误。
- 同一内层link组内的通道共享同一个本地Jetty；多个AIV共享同一Jetty（使用相同下标或同一内层link组内的不同下标）时，要使用[Channel.lock](Channel-lock.md)和[Channel.unlock](Channel-unlock.md)保护完整的提交流水。不同内层link组的通道使用不同Jetty，不存在共享争用。
- buffer必须是编译期常量，且不能与Tile或其他通道的暂存区重叠；框架会按`buffer + pypto_pro.language.distribute.CHANNEL_UB_BYTES`预留UB空间。
- 所有timeout、submit和option参数必须是编译期常量。
- 所有远端地址必须由[Channel.remote_ptr](Channel-remote_ptr.md)解析得到，并保持在同一URMA区域内；不要把[pypto_pro.language.distribute.remote_ptr](remote_ptr.md)返回的UB_MEM指针传给写引擎方法。
- 通道打开后，write、read、write_reduce、write_notify、nop和原子操作不再接收peer参数；需要切换目的端时应重新打开通道或选择另一个通道下标。

## 调用示例

```python
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld


@pl.jit(auto_mutex=True)
def channel_write_kernel(win: pld.Window, ws: pl.Tensor[[1024], pl.DT_UINT8],
                         src: pl.Tensor[[64], pl.DT_UINT8]):
    with pl.section_vector():
        # 打开通道表中下标0的通道，UB暂存区为[0x2000, 0x2100)。
        # 目的端由Host侧create_window的links计划展平后的第0项决定。
        ch = pld.channel(win, 0x2000, index=0)

        # 解析源区域在对端的URMA地址，提交64字节异步写并等待完成。
        dst = ch.remote_ptr(ws)
        ch.write(dst, src)
        ch.drain()
```
