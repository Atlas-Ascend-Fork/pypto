# Cube计算进阶

常规Cube计算由框架自动处理流水同步。对于K维分块累加、L0C Buffer结果分阶段搬出等需要精细控制Cube计算流水与Fixpipe搬运流水的场景，可以通过`phase`参数使用硬件`unit_flag`完成同步。本节介绍这一进阶机制的适用场景、支持接口、同步语义、使用约束和代码示例。

## Phase使用场景

在Matmul计算过程中，如果Cube计算流水将结果写入L0C Buffer，随后需要通过Fixpipe将L0C Buffer中的数据搬运至GM、UB或L1 Buffer，可以通过配置AccPhase和STPhase，使用硬件unit_flag完成Cube与Fixpipe之间的同步。

相比框架默认插入的软件同步，配置`phase`可以减少Matmul计算流水与Fixpipe在L0C Buffer上的软件同步开销，提高流水并行度。

典型使用场景包括：

- K维分块Matmul，多次计算结果累加至同一块L0C Buffer后再搬出。
- Matmul结果需要搬运至UB，由Vector核继续进行后处理，例如Flash Attention中的Softmax计算。
- 其他需要在Cube计算流水与Fixpipe搬运流水之间使用硬件unit_flag完成同步的场景。

对于单次Matmul计算，如果没有使用硬件`unit_flag`进行流水同步的需求，可以不配置`phase`，由框架自动插入软件同步。

## Phase机制

Matmul系列接口的`phase`参数使用`pypto_pro.language.AccPhase`，Fixpipe搬出接口的`phase`参数使用`pypto_pro.language.STPhase`。

两者共同控制Cube计算流水与Fixpipe搬运流水之间的硬件unit_flag握手。

相关枚举说明请参见：

- [`pypto_pro.language.AccPhase`](../../../../../api/pro_api/SIMD-API/basic_data_structures/AccPhase.md)
- [`pypto_pro.language.STPhase`](../../../../../api/pro_api/SIMD-API/basic_data_structures/STPhase.md)

支持配置AccPhase的接口包括：

- [`pypto_pro.language.matmul`](../../../../../api/pro_api/SIMD-API/cube_computation/matmul.md)
- [`pypto_pro.language.matmul_acc`](../../../../../api/pro_api/SIMD-API/cube_computation/matmul_acc.md)
- [`pypto_pro.language.matmul_mx`](../../../../../api/pro_api/SIMD-API/cube_computation/matmul_mx.md)
- [`pypto_pro.language.matmul_mx_acc`](../../../../../api/pro_api/SIMD-API/cube_computation/matmul_mx_acc.md)

支持配置STPhase的接口包括：

- [`pypto_pro.language.store`](../../../../../api/pro_api/SIMD-API/memory_data_movement/store.md)
- [`pypto_pro.language.store_tile`](../../../../../api/pro_api/SIMD-API/memory_data_movement/store_tile.md)
- [`pypto_pro.language.move`](../../../../../api/pro_api/SIMD-API/memory_data_movement/move.md)
- [`pypto_pro.language.insert`](../../../../../api/pro_api/SIMD-API/memory_data_movement/insert.md)

### AccPhase

当Matmul系列接口配置pypto_pro.language.AccPhase.Partial或pypto_pro.language.AccPhase.Final时，会启用硬件unit_flag功能。

对于Cube向L0C Buffer写入数据：

- unit_flag = 0：允许硬件写入L0C Buffer。
- unit_flag = 1：写入操作暂停，直到unit_flag重新变为0。

Partial和Final的行为如下。

| 模式 | 检查unit_flag | 设置unit_flag |
| --- | --- | --- |
| Partial | 是，等待unit_flag = 0后写入 | 否，不改变unit_flag |
| Final | 是，等待unit_flag = 0后写入 | 是，写入完成后将unit_flag置为1 |

因此，在多次Matmul累加场景中，中间计算通常使用Partial，最后一次写入L0C Buffer的计算使用Final，通知Fixpipe可以开始读取数据。

### STPhase

当Fixpipe搬出接口配置pypto_pro.language.STPhase.Partial或pypto_pro.language.STPhase.Final时，同样会启用硬件unit_flag功能。

对于Fixpipe从L0C Buffer读取数据：

- unit_flag = 1：允许硬件读取L0C Buffer。
- unit_flag = 0：读取操作暂停，直到unit_flag变为1。

Partial和Final的行为如下。

| 模式 | 检查unit_flag | 设置unit_flag |
| --- | --- | --- |
| Partial | 是，等待unit_flag = 1后读取 | 否，不改变unit_flag |
| Final | 是，等待unit_flag = 1后读取 | 是，读取完成后将unit_flag置为0 |

STPhase.Final读取完成后将unit_flag恢复为0，使同一块L0C Buffer能够继续被后续Matmul计算使用。

### Phase与自动同步的关系

是否配置`phase`会影响框架在Matmul计算流水与Fixpipe之间使用的同步方式。

| 配置 | L0C Buffer同步 | 同步机制 |
| --- | --- | --- |
| 配置`phase` | 不插入Matmul计算流水与Fixpipe之间的软件同步 | 通过硬件unit_flag完成Matmul计算流水与Fixpipe之间的同步；L1 Buffer、L0A Buffer和L0B Buffer等其他Tile的自动同步不受影响 |
| 未配置`phase` | 插入Matmul计算流水与Fixpipe之间的软件同步 | 框架通过软件同步保证Matmul计算流水与Fixpipe的执行顺序 |

配置`phase`只影响Matmul计算流水与Fixpipe之间针对L0C Buffer的同步，不影响其他Buffer的自动同步机制。

## Phase使用约束

`phase`配置不当可能导致计算结果错误或设备卡死。使用时需要满足以下约束：

1. **AccPhase和STPhase需要配合使用。**

   如果Matmul系列接口配置了phase，对应从该L0C Buffer读取数据的store、store_tile、move或insert也需要正确配置phase。

2. **最后一次写入和读取需要使用Final模式。**

   对于同一块L0C Buffer，Matmul系列接口最后一次写操作需要使用AccPhase.Final，对应Fixpipe最后一次读操作需要使用STPhase.Final。

3. **矩阵乘在L0C Buffer中的写入范围必须和Fixpipe的实际读取范围一致。**

   数据搬出时，Fixpipe的读取范围应与矩阵乘在L0C Buffer中的写入范围一致，通常由源Tile的valid_shape确定。

   <!-- npu="960" id1 -->
   在Ascend 960DT系列产品上，调用pypto_pro.language.move将L0C Buffer中的NZ格式数据搬到UB时，转换为ND格式需对齐N维（列数），转换为DN格式需对齐M维（行数）。Fixpipe按目的Tile的数据类型将相应维度的搬运长度向上对齐到32字节的整数倍。例如，目的数据类型为DT_HF8、DT_FP16、DT_FP32时，分别按32、16、8个元素对齐。

   对齐后，Fixpipe可能读取矩阵乘未写入的L0C Buffer内存块，一直等待对应的unit_flag置位而导致超时，详见[错误案例四](#错误案例四l0c-buffer读写范围不匹配导致卡死)。
   <!-- end id1 -->

## Phase使用示例

### 单次matmul（无K维累加）

不传phase，框架自动插入同步：

```python
pl.matmul(ac, al, br)
pl.store(out, ac, [0, 0])
```

### K维分块累加（多块）

首块Partial，中间块Partial，末块Final，store用STPhase.Final：

```python
with pl.section_cube():
    ac = acc.current()
    for k in pl.range(0, K_TOTAL, TILE_K):
        ...
        if k == 0:
            pl.matmul(ac, al, br, phase=pl.AccPhase.Partial)        # 首块
        elif k < K_TOTAL - TILE_K:
            pl.matmul_acc(ac, ac, al, br, phase=pl.AccPhase.Partial) # 中间块
        else:
            pl.matmul_acc(ac, ac, al, br, phase=pl.AccPhase.Final)   # 末块
    pl.store(out, ac, [0, 0], phase=pl.STPhase.Final)                # Final 收尾
```

### Flash Attention示例

matmul 结果需要 Vector 核做后处理（如 softmax）时，必须通过 move 将累加器数据搬到 UB，store 只能直接写 GM，无法在 UB 上做后续计算。以 Flash Attention 的 QK matmul 为例：

<!-- npu="960" id3 -->
#### 单目标搬运（Ascend 960DT系列产品）

使用单目标方式将整个Tile搬入一个Vector核的UB，需按完整Tile调整接收端的形状和Buffer大小。

将Q和转置后的K沿归约维各分成两块，分别记为`q0`、`q1`和`kt0`、`kt1`。两次矩阵乘法的结果累加到`ac`中，再一次性搬入`qk_vec`。

以下片段中，`ac`、`qk_vec`和`tmp`的形状均为[64, 64]，保存每行最大值的`row_max`使用[64, 1]的DN布局。这四个Tile的数据类型均为FP32。

```python
with pl.section_cube():
    pl.system.set_mm_layout_transform(enabled=True)
    ac = acc.current()
    pl.matmul(ac, q0, kt0, phase=pl.AccPhase.Partial)
    pl.matmul_acc(ac, ac, q1, kt1, phase=pl.AccPhase.Final)
    pl.move(qk_vec, ac, acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0,
            phase=pl.STPhase.Final)
    pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=0)
    pl.system.set_mm_layout_transform(enabled=False)

with pl.section_vector():
    pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=0)
    # softmax：求每行最大值，再从该行各元素中减去最大值
    pl.maximum(row_max, qk_vec, tmp, dim=0)
    pl.expand_sub(tmp, qk_vec, row_max, dim=0)
    # ... exp / sum / scale ...
```
<!-- end id3 -->

<!-- npu="950" id4 -->
#### DualModeSplitN模式下的双目标搬运（Ascend 950PR&950DT系列产品）

```python
with pl.section_cube():
    ac = acc.current()
    for k in pl.range(0, K_TOTAL, TILE_K):
        ...
        if k == 0:
            pl.matmul(ac, q, k, phase=pl.AccPhase.Partial)
        else:
            pl.matmul_acc(ac, ac, q, k, phase=pl.AccPhase.Final)
    # 搬到 UB 供 Vector 核做 softmax（store 做不到 L0C→UB）
    pl.move(qk_vec, ac, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitN,
            phase=pl.STPhase.Final)
with pl.section_vector():
    # softmax: row max → sub → exp → sum → scale
    pl.maximum(reduce_max, qk_vec, tmp, dim=1)
    pl.expand_sub(tmp, qk_vec, reduce_max, dim=1)
    # ... exp / sum / scale ...
    pl.store(p_buf, qk_vec, [...])
```
<!-- end id4 -->

## Phase常见错误

### 错误案例一：matmul无Final导致卡死

```python
pl.matmul(ac, al, br, phase=pl.AccPhase.Partial)
pl.store(out, ac, [0, 0], phase=pl.STPhase.Final)
```

**现象**：卡死。

**原因**：matmul使用Partial只检查unit_flag不会设置unit_flag，unit_flag始终为0。store使用Final等待unit_flag被设置成1才能读取，但unit_flag永远不会被置1，Fixpipe一直等待 → 卡死。

### 错误案例二：store未配置phase导致精度问题

```python
for ki in pl.range(0, K_SQ, TILE_SQ):
    ...
    if ki == 0:
        pl.matmul(ac, al, br, phase=pl.AccPhase.Partial)
    else:
        pl.matmul_acc(ac, ac, al, br, phase=pl.AccPhase.Final)
pl.store(out, ac, [0, 0])
```

**现象**：精度问题。

**原因**：

- **软件同步角度**：store未配置phase，框架会自动插入Fixpipe同步；但matmul配置了phase，不会自动插入matmul计算流水同步。两种同步机制不匹配。
- **硬件unit_flag角度**：store未配置phase，不受硬件unit_flag值影响，Fixpipe不会等待unit_flag。

上述两种情况，Fixpipe搬运L0C Buffer数据都不会严格等待Matmul计算完成，导致读到未完成的数据。

### 错误案例三：循环内store(Final)后matmul卡死

```python
for ki in pl.range(0, K_SQ, TILE_SQ):
    ...
    pl.matmul(ac, al, br, phase=pl.AccPhase.Final)
    pl.store(out, ac, [0, 0], phase=pl.STPhase.Partial)
```

**现象**：卡死。

**原因**：

- 第一轮循环：matmul(Final)将unit_flag设置成1，store(Partial)能将L0C Buffer数据搬运出去，但未改变unit_flag的值（仍为1）。
- 第二轮循环：由于共用同一块L0C Buffer，matmul等待unit_flag变更为0，但unit_flag始终为1 → 卡死。

<!-- npu="960" id2 -->
### 错误案例四：L0C Buffer读写范围不匹配导致卡死

在Ascend 960DT系列产品上，以N维尾块为例。矩阵乘将72列有效结果写入L0C Buffer中的ac（NZ格式，DT_FP32）。随后，Fixpipe对结果进行标量量化，搬到UB中的dst（ND格式，DT_HF8）。

```python
import pypto_pro.language as pl

pl.matmul(ac, al, br, phase=pl.AccPhase.Final)
pl.move(dst, ac, scale=1.0, phase=pl.STPhase.Final)
```

**现象**：矩阵乘和搬出操作均配置了Final，搬出尾块时仍可能卡死。

**原因**：本例中，NZ转换为ND时需要对齐N维。目的Tile的数据类型为DT_HF8，每个元素占1字节，因此Fixpipe将每行的搬运列数向上对齐到32的整数倍，实际搬运96列。

如下图所示，L0C Buffer中每个16×16的DT_FP32分形由上下两个8×16的内存块组成，每块占512字节，对应一个unit_flag。沿N维，矩阵乘计算72列只覆盖5个分形，Fixpipe搬运96列需要读取6个分形。第6个分形未被写入，两个unit_flag均为0，导致Fixpipe一直等待。

**图1 L0C Buffer中矩阵乘与Fixpipe的分形覆盖范围**

![每个分形的上8行和下8行各对应一个标志位。计算72列覆盖5个分形，搬运96列需要读取6个分形，第6个分形的两个标志位均为0。](../../../../figures/pro/pro_l0c_unit_flag.svg "L0C Buffer中矩阵乘与Fixpipe的分形覆盖范围")

**解决方法**：确保矩阵乘的计算范围覆盖对齐后的搬运范围，或在计算和搬出时均不配置phase，改用软件同步（本例中仍搬运96列，仅前72列有效）。
<!-- end id2 -->
