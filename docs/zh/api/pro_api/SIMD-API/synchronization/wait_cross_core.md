# pypto_pro.language.system.wait_cross_core

## 产品支持情况

<!-- npu="960" id4 -->
- Ascend 960DT系列产品：支持
<!-- end id4 -->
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

核间同步控制接口，与[pypto_pro.language.system.set_cross_core](set_cross_core.md)配合使用。接口等待并消费指定事件ID对应的同步信号，具体同步机制和使用方法参见pypto_pro.language.system.set_cross_core。

## 函数原型

```python
pypto_pro.language.system.wait_cross_core(
    *,
    pipe: PipeType,
    event_id: int,
    sync_mode: CrossCoreSyncMode = pypto_pro.language.CrossCoreSyncMode.INTRA_BLOCK,
    execute_on: str | None = None,
) -> None
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| pipe | 输入 | [pypto_pro.language.PipeType](../basic_data_structures/PipeType.md)枚举值，表示等待期间被阻塞的硬件流水。接口只阻塞该流水中尚未下发的后续指令，已经下发的指令仍可继续执行。等待完成后，该流水才能继续执行后续指令。对于INTER_BLOCK、INTER_SUBBLOCK、INTRA_BLOCK和UNICAST_BLOCK，pipe均支持M、V、MTE1、MTE2、MTE3、FIX和S，不支持ALL。wait_cross_core的pipe用于指定等待期间被阻塞的流水，无需与配对的pypto_pro.language.system.set_cross_core的pipe相同。 |
| event_id | 输入 | 核间同步事件ID。支持整型常量或运行时整型标量表达式。INTER_BLOCK、INTER_SUBBLOCK、INTRA_BLOCK取0～15。UNICAST_BLOCK的取值范围和配对方式见[约束说明](#约束说明)。使用动态表达式时，须由调用方保证运行时取值合法。事件ID的计数器、复用、SET顺序、SyncAll占用冲突及自动流水编排冲突等约束，参见[pypto_pro.language.system.set_cross_core](set_cross_core.md#参数说明)。 |
| sync_mode | 输入 | 核间同步模式，用于指定参与同步的核以及SET/WAIT信号的配对方式。建议与配对的pypto_pro.language.system.set_cross_core使用相同模式；实际使用时须确保参与核和事件ID正确配对。取值参见[pypto_pro.language.CrossCoreSyncMode](../basic_data_structures/CrossCoreSyncMode.md)。 |
| execute_on | 输入 | 用于指定执行的核。在开启自动CV识别功能（@pypto_pro.language.jit(auto_cv=True)）后生效，仅支持编译期字符串"cube"、"vector"或None，其中当execute_on为None时，不指定执行核，若Cube与Vector均支持该调用则两核均执行，否则仅在支持该调用的核上执行。未开启自动CV识别功能时，该参数不参与核的选定。 |

## 约束说明

<!-- npu="960" id5 -->
- Ascend 960DT系列产品的混合Kernel中，每个逻辑Block包含一个AIC和一个AIV。使用`INTRA_BLOCK`或`UNICAST_BLOCK`时，AIC和AIV使用相同的`event_id`配对，取值为0～15。
- Ascend 960DT系列产品的每个逻辑Block仅有一个AIV，`INTER_SUBBLOCK`的AIV0/AIV1同步语义不适用，请勿按双AIV语义使用；需要在AIC与AIV之间同步时请使用`INTRA_BLOCK`或`UNICAST_BLOCK`，需要跨核同步时请使用`INTER_BLOCK`。
<!-- end id5 -->

<!-- npu="950" id6 -->
- Ascend 950PR&950DT系列产品的混合Kernel中，每个逻辑Block包含一个AIC和两个AIV。使用`UNICAST_BLOCK`时，AIV侧的`event_id`取0～15，AIC侧取0～31。AIV0的事件ID与AIC侧相同，AIV1的事件ID加16后与AIC侧配对。两个方向的配对规则相同。
<!-- end id6 -->

- 必须存在与当前调用匹配的pypto_pro.language.system.set_cross_core，并保证所有参与同步的核均能到达同步点，否则可能发生死锁。
- PIPE S可用于WAIT的所有同步模式；配对SET使用PIPE S时，仅支持INTRA_BLOCK和UNICAST_BLOCK模式。
- 使用INTER_BLOCK时还需满足[pypto_pro.language.system.set_cross_core的约束](set_cross_core.md#约束说明)。

## 返回值说明

无。

## 调用示例

### INTER_BLOCK

```python
with pl.section_vector():
    pl.system.wait_cross_core(
        pipe=pl.PipeType.MTE3,
        event_id=0,
        sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK,
    )
    # 所有AIV均到达同步点后执行的操作。
```

<!-- npu="950" id7 -->
### INTER_SUBBLOCK（Ascend 950PR&950DT系列产品）

以下示例适用于同一逻辑Block内有两个AIV的场景。

```python
with pl.section_vector():
    pl.system.wait_cross_core(
        pipe=pl.PipeType.V,
        event_id=1,
        sync_mode=pl.CrossCoreSyncMode.INTER_SUBBLOCK,
    )
    # 同一AI Core内的AIV0和AIV1均到达后继续。
```
<!-- end id7 -->

### INTRA_BLOCK

```python
with pl.section_cube():
    # 等待同一逻辑Block内所有AIV的信号。
    pl.system.wait_cross_core(
        pipe=pl.PipeType.MTE1,
        event_id=2,
        sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK,
    )
```

### UNICAST_BLOCK

```python
with pl.section_cube():
    # 仅等待AIV0的信号。
    pl.system.wait_cross_core(
        pipe=pl.PipeType.S,
        event_id=15,
        sync_mode=pl.CrossCoreSyncMode.UNICAST_BLOCK,
    )
```

### 完整Kernel示例

示例将64行数据平均分配给同一逻辑Block内的AIV。请根据产品选择一组`VEC_ROWS`配置，与下方的Kernel代码放在同一个Python文件中。

<!-- npu="950" id8 -->
#### VEC_ROWS配置（Ascend 950PR&950DT系列产品）

两个AIV各处理32行。

```python
VEC_ROWS = 32
```
<!-- end id8 -->

<!-- npu="960" id9 -->
#### VEC_ROWS配置（Ascend 960DT系列产品）

一个AIV处理全部64行。

```python
VEC_ROWS = 64
```
<!-- end id9 -->

#### 公共Kernel代码

```python
import pypto_pro.language as pl


@pl.jit()
def cross_core_kernel(
    x: pl.Tensor[[64, 64], pl.DT_FP32],
    y: pl.Tensor[[64, 64], pl.DT_FP32],
    rhs: pl.Tensor[[64, 64], pl.DT_FP32],
    out: pl.Tensor[[64, 64], pl.DT_FP32],
):
    v1_mat = pl.make_tile(
        pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat,
                    layout=pl.NZ),
        addr=0x10000)

    with pl.section_vector():
        sub_index = pl.get_subblock_idx()
        off = sub_index * VEC_ROWS

        tile_x = pl.make_tile(
            pl.TileType(shape=[VEC_ROWS, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addr=0x0000)
        tile_y = pl.make_tile(
            pl.TileType(shape=[VEC_ROWS, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addr=0x4000)
        tile_sum = pl.make_tile(
            pl.TileType(shape=[VEC_ROWS, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addr=0x8000)
        tile_nz = pl.make_tile(
            pl.TileType(shape=[VEC_ROWS, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                        layout=pl.NZ),
            addr=0xC000)

        pl.load(tile_x, x, [off, 0])
        pl.load(tile_y, y, [off, 0])
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
        pl.add(tile_sum, tile_x, tile_y)
        pl.move(tile_nz, tile_sum)
        pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=2)
        pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=2)
        pl.insert(v1_mat, tile_nz, [off, 0])
        pl.system.set_cross_core(
            pipe=pl.PipeType.MTE3,
            event_id=2,
            sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK,
        )

    with pl.section_cube():
        rhs_mat = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat,
                        layout=pl.NZ),
            addr=0x0000)
        v1_left = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Left,
                        layout=pl.NZ),
            addr=0x0000)
        rhs_right = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Right,
                        layout=pl.ZN),
            addr=0x0000)
        c_l0c = pl.make_tile(
            pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc,
                        layout=pl.NZ, fractal=1024),
            addr=0x0000)

        pl.load(rhs_mat, rhs, [0, 0])
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=0)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=0)
        pl.move(rhs_right, rhs_mat)
        pl.system.wait_cross_core(
            pipe=pl.PipeType.MTE1,
            event_id=2,
            sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK,
        )
        pl.move(v1_left, v1_mat)
        pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=0)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=0)
        pl.matmul(c_l0c, v1_left, rhs_right)
        pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.FIX, event_id=0)
        pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.FIX, event_id=0)
        pl.store(out, c_l0c, [0, 0])
```

### 开启自动CV识别后的同步调用

```python
import pypto_pro.language as pl


@pl.jit(auto_cv=True)
def wait_cross_core_auto_cv_kernel():
    pl.system.set_cross_core(
        pipe=pl.PipeType.MTE3,
        event_id=2,
        sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK,
        execute_on="vector",
    )
    pl.system.wait_cross_core(
        pipe=pl.PipeType.MTE1,
        event_id=2,
        sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK,
        execute_on="cube",
    )

```
