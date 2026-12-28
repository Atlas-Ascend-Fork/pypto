# 自动CV并行流水

## 功能说明

CV融合算子中，Cube和Vector的计算相互依赖，若按串行流水执行，一个核工作时另一个核只能空等。为了提升CV之间的并行度，让上游核提前若干次迭代计算，下游核则处理上游已经算好的较早迭代的数据，两个核错开节奏、同时工作，从而把彼此的等待时间掩盖掉。

自动CV并行流水是pypto_pro.language.jit的一项编译期变换，包含两个能力：

- **自动流水排布**：把用户手写的CV融合算子串行流水kernel代码，自动改写成并行流水版本，提升性能；
- **自动核间同步**：框架根据跨核共享Buffer的读写关系和配置的同步ID，在生产者和消费者之间插入核间同步。

下图对比了同一个算子（4个stage，Cube/Vector交替）在串行流水与并行流水（Cube提前2次执行）下的执行图：

**图1 串行流水与并行流水的执行节奏对比**

![串行流水与并行流水的执行节奏对比](../../../../figures/pro/pro_parallel_pipeline_serial_vs_parallel.svg "串行流水与并行流水的执行节奏对比")

图中`sN·iM`表示第N个stage正在处理第M次迭代的数据，格子宽度代表该stage的耗时（各stage耗时不同，图中为示意值）。

需要注意的是，流水化的收益上限由**较慢的那个核**决定：图中Vector侧单次迭代的耗时高于Cube侧，稳态节奏就由Vector侧决定，Cube侧会出现等待间隙。stage划分越均衡（两个核的耗时越接近），流水填充得越满，收益越高。此外流水的建立和排空各需要若干拍，迭代次数越多，这部分开销占比越低。

## 使用方法

自动CV并行流水的使用约束分别列在以下各使用步骤后的“说明”中，开发时应结合对应步骤检查。

### 编写Stage函数

需要用户将算子划分为若干个计算流程，每个计算流程对应一个stage函数，通过@pypto_pro.language.pipeline.stage装饰器进行标识。

```python
import pypto_pro.language as pl

@pl.pipeline.stage
def stage1(ki, a, b_l1, a_l1_db, left_db, right_db, acc_db, mm1_vec_db):
    """Cube：mm1 = A_i @ B"""
    cur_a = a_l1_db.next()
    pl.load(cur_a, a, [ki * TILE, 0])
    ...  # 普通的 Tile/Buffer 操作，不用写任何同步
```

> [!NOTE]说明
>
> - stage函数不能嵌套stage，也不能有返回值；stage调用的普通函数不能返回Tile或Tile Group。
> - stage函数的参数支持标量（整数、浮点、布尔）、定长一维标量数组、Tensor、TensorGroup、Tile、Tile Group、普通元组、`pypto_pro.language.make_tuple()`的返回值，以及`pypto_pro.language.struct()`创建或`pypto_pro.language.struct`装饰器声明的结构体。结构体按字段逐个快照进流水context：必须在流水循环外创建、在循环内更新字段。结构体字段只支持标量和定长一维标量数组。不支持`pypto_pro.language.struct_array()`。在流水循环外由内联helper返回的结构体可以绑定到变量后再作为stage参数传入；建议在流水循环外统一创建结构体，避免在各分支中分别新建后合流。`pypto_pro.language.make_tuple()`和普通元组中的值需要在流水循环外确定，循环内不随迭代变化。

### 声明跨核共享Buffer

相邻的Cube和Vector stage可以通过片上Buffer或GM传递数据。同一条流水可以同时使用这两种方式。下文将轮转使用的每个位置称为一个slot。

| 存储位置 | 声明接口 | 一个slot对应的对象 |
|---|---|---|
| UB或L1 Buffer | [pypto_pro.language.make_tile_group](../../../../../api/pro_api/SIMD-API/resource_management/make_tile_group.md) | 一块Tile |
| GM | [pypto_pro.language.make_tensor_group](../../../../../api/pro_api/SIMD-API/resource_management/make_tensor_group.md) | 一个ND Tensor视图 |

启用自动流水并为跨核共享Buffer配置`fwd_ids`或`bwd_ids`后，框架按配置的方向插入核间同步。`preload=0`时也会插入同步。即使只需一个slot，也应使用TileGroup或TensorGroup声明跨核共享Buffer并配置同步ID。循环使用同一组slot时，建议同时配置两个方向。

| 参数 | 生产者 | 消费者 | 保证 |
|---|---|---|---|
| `fwd_ids` | 写完后发送信号 | 读取前等待信号 | 数据写完后才读取 |
| `bwd_ids` | 覆写前等待信号 | 读完后发送信号 | 数据读完后才覆写 |

只配置一个方向时，用户需自行保证另一个方向的依赖。例如，只配置`fwd_ids`时，生产者可能在消费者读完前覆写同一个slot。`mutex_ids`用于核内Tile同步，不能替代上述核间同步。

#### 配置同步ID和轮转顺序

每个方向的同步ID按`ids[t % len(ids)]`轮转，`t`是从0开始的有效任务序号。生产者和消费者须为同一个任务选取同一个slot，每个任务只用一个slot。两端可以采用以下任一种写法。

- **按游标取槽**。两端在各自的stage内为每个任务各调用一次`group.next()`。首次调用返回`group[0]`，之后按下标顺序循环。需要多次访问时，先将返回值赋给变量，避免重复推进游标。
- **按下标取槽**。两端使用相同的连续任务序号和起始偏移。例如，深度为3时，`group[(t + 1) % 3]`依次选取slot 1、2、0、1、2、0。下标访问不改变游标。嵌套循环或跳过部分迭代时，应按实际执行的任务连续计数，避免在循环交界处重复取槽或跳槽。

> [!NOTE]说明
>
> - 在kernel函数体内、所有循环之外声明跨核Buffer和核内Buffer，也可以在此处调用普通函数返回Buffer。不能在stage或stage调用的普通函数内声明这些Buffer。
> - 声明的返回值必须绑定到kernel函数体内的变量，不能直接作为实参传入调用。
> - 每个Buffer使用不同的变量名，不同section中也不能重名。
> - 自动流水不跟踪[pypto_pro.language.make_tile](../../../../../api/pro_api/SIMD-API/resource_management/make_tile.md)创建的单个Tile和[pypto_pro.language.make_tensor](../../../../../api/pro_api/SIMD-API/resource_management/make_tensor.md)创建的单个Tensor，不会为其插入核间同步，也不检查其地址是否与跨核Buffer重叠。用户需自行保证地址不冲突。
> - 算子使用上述Tile时，框架会提示该Tile未被跟踪。使用上述Tensor或未配置核间同步ID的TensorGroup时，框架不会提示缺少核间同步。
> - 在同一条流水中，每个跨核Buffer只能由相邻的两个stage使用。一个stage写入数据，另一个stage在另一种核上读取数据。需要把数据送到更后面的stage时，应逐级交接。
> - `fwd_ids`和`bwd_ids`分别为由编译期整数构成的非空列表或元组，ID取值范围为0～15。每个方向可按slot数量配置ID，也可只配置一个ID供所有slot共用。共用ID可能降低并行度。同一条流水中，GM和片上Buffer共用核间同步ID，建议为不同Buffer及不同方向分配不同的ID。
> - `preload=0`时，跨核Buffer至少需要1个slot。`preload>0`时，按主循环中的书写顺序从1开始给stage编号。生产者编号为奇数时至少需要2个slot，为偶数时至少需要`preload`个slot。slot数不足时编译器会提示所需的最小值。
> - 调整slot数时，需重新核算存储空间。按slot数量配置ID的方向也要同步调整ID数量。

#### 使用UB或L1 Buffer

`target_memory`指定Tile所在的存储空间。以下示例中，Cube将计算结果写入UB中的`mm1_vec_db`，Vector从中读取。每块Tile配置一个核内mutex ID，两个方向各配置两个核间同步ID。

<!-- npu="960" id1 -->
**单个AIV接收完整Tile（Ascend 960DT系列产品）**

以`TILE=64`为例，由一个AIV接收整个Tile。

```python
import pypto_pro.language as pl

mm1_vec_db = pl.make_tile_group(
    type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
    addrs=0x0000,
    mutex_ids=[12, 13],
    fwd_ids=[0, 1],
    bwd_ids=[2, 3],
)
```
<!-- end id1 -->

<!-- npu="950" id2 -->
**两个AIV按M轴拆分Tile（Ascend 950PR&950DT系列产品）**

可沿M轴将64行均分给两个AIV，每个AIV接收32行（`TILE_HALF`）。

```python
import pypto_pro.language as pl

mm1_vec_db = pl.make_tile_group(
    type=pl.TileType(shape=[TILE_HALF, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
    addrs=0x0000,
    mutex_ids=[12, 13],
    fwd_ids=[0, 1],
    bwd_ids=[2, 3],
)
```
<!-- end id2 -->

> [!NOTE]说明
>
> - 复用地址时最多允许两块Buffer复用，双方的Tile数和`mutex_ids`需要一致；`mutex_ids`不同不能形成地址互斥。
> - 调整Tile数时，还需要同步调整`mutex_ids`的数量和Buffer占用的地址空间。

#### 使用GM

以下示例在kernel的循环外声明GM双缓冲`mm1_gm_db`，由Cube写入计算结果，Vector读取。每个CV执行组使用两个64×64的FP32 Tensor，共占用32768字节。kernel入参`ws`的类型为`pl.Ptr[pl.DT_UINT8]`，因此可以按字节偏移。

```python
import pypto_pro.language as pl

group_id = pl.get_block_idx() // pl.get_subblock_num()
base = pl.addptr(ws, group_id * (2 * 64 * 64 * 4))
mm1_gm_db = pl.make_tensor_group(
    base, [64, 64], dtype=pl.DT_FP32,
    depth=2,
    fwd_ids=[0, 1],
    bwd_ids=[2, 3],
)
```

同一执行组内的AIC和AIV通过相同的`group_id`定位到同一段GM。若`ws`使用其他指针类型，请按指针的元素大小换算`pypto_pro.language.addptr`的偏移量。

> [!NOTE]说明
>
> - 自动流水不支持从GM跨核Buffer中选出的Tensor派生指针或新视图。
> - GM跨核Buffer不支持`mutex_ids`或地址复用。框架不分配GM，也不检查GM地址是否重叠。用户需为不同执行组、不同Buffer和组内各slot划分互不重叠的区域，保证容量和对齐满足访问要求。

以FlashAttention为例，Cube先将QK写入GM，Vector读取QK并计算Softmax，将结果P写入L1 Buffer。Cube读取P后计算PV，将PV写入另一块GM，最后由Vector读取PV并更新输出。QK和PV分别使用独立的TensorGroup，P使用TileGroup。

### 声明核内Buffer

未配置`fwd_ids`和`bwd_ids`的TileGroup为核内Buffer，其流水同步和地址复用由`mutex_ids`配合`auto_mutex`完成，不涉及核间同步。核内Buffer不要求恰好被相邻的两个stage使用：同一个核上的多个stage都可以使用同一个核内Buffer，这些stage之间也可以间隔其他stage。核内Buffer不能同时被Cube stage和Vector stage使用，框架不会为其插入核间同步，也不会报错。

#### 两种取槽写法

核内Buffer有两种取槽写法，它们决定了该Buffer能表达哪种数据流，也决定了slot数下限如何计算。

- **游标写法**：`group.next()`、`group.current()`、`group.previous()`。游标是每个核各一份的运行期计数器，`next()`使其前进一格，`current()`读取其当前所在位置。slot由这段代码执行时游标所在的位置决定。
- **下标写法**：`group[下标]`，不改变游标，slot由下标直接决定。用于流水时，下标需写成`(循环变量 + 编译期常量) % depth`的形式，其中循环变量是该stage本拍处理的任务所对应的变量，即stage的入参，例如`g[i % 3]`、`g[(i + 1) % 3]`。

同一个核内Buffer不要混用这两种写法。

#### 形态一：取出后在同一个stage内用完

一次迭代中取出的Tile，在本stage内写入并读完，不交给其他stage。这种形态使用游标写法即可。

该核上有多个stage各取一次槽时，游标在一次迭代中前进多次，各stage取到的slot相差固定的格数，因此只要slot数不小于一次迭代中的取槽次数，各stage取到的就是互不相同的slot，与`preload`取值无关。

slot数的正确性下限为1，此时该核的多个stage取到的是同一块Tile，`auto_mutex`会在后一个stage写入这块Tile之前插入等待，直到前一个stage把它读完；两个stage的指令因此不能同时执行，退化为串行，但计算结果仍然正确。

推荐把slot数配置为“一次迭代中取槽次数”的整数倍。取槽次数的1倍时，该核的每个stage各自独占一块Tile，stage之间不再有上述等待，可以同时执行；取2倍时，每个stage各独占两块Tile，同一个stage相邻两次迭代各用其中一块，下一次迭代的写入也不必等待上一次迭代的读取完成。

#### 形态二：在一个stage写入、在同核后面的stage读取

一次迭代中写入的数据，交给该核后面的某个stage读取。这种形态**必须使用下标写法**，写入和读取的stage各自用本拍任务所对应的循环变量计算下标，才会落在同一个slot上。

slot数下限按“从写入到最后一次读完”这段间隔计算。在该Buffer所在的核上，按主循环中的书写顺序只为**该核的**stage编号（第1个、第2个……，另一个核的stage不计入）；同一个核上相邻两个stage在流水上相差`preload`拍。设写入的stage是该核的第a个、最后一次读取的stage是第b个，则至少需要`(b - a) × preload + 1`个slot。

该Buffer在一次迭代中被写入多次时，每次写入到其下一次写入之前的最后一次读取各算一段，取各段结果的最大值。slot数不足时会在编译期报错，并提示所需的最小slot数。

### 编写主循环

主循环内stage函数按照依赖关系顺序进行书写，需要保证stage之间为CV交替。

```python
import pypto_pro.language as pl

for ki in pl.range(0, N_ITER):
    with pl.section_cube():
        stage1(ki, a, b_l1, a_l1_db, left_db, right_db, acc_db, mm1_vec_db)
    with pl.section_vector():
        stage2(ki, sub_id, mm1_vec_db, relu_vec_db, relu_nz_db, p_mat_db)
    with pl.section_cube():
        stage3(ki, d_l1, p_mat_db, left_db, right_db, acc_db, out_vec_db)
    with pl.section_vector():
        stage4(ki, sub_id, out, out_vec_db)
```

一个kernel内可以写多个独立的for循环，每个循环各自做流水变换，互不影响，多个循环按源码顺序先后执行，preload可以逐循环配置（见下一节）。相邻两条流水之间的全核同步由框架自动插入，不需要手写。

```python
import pypto_pro.language as pl

for ki in pl.range(0, N_ITER):        # 第一条流水
    with pl.section_cube():
        stage1(ki, ...)
    with pl.section_vector():
        stage2(ki, ...)

# 此处的全核同步由框架自动插入，无需手写

for kj in pl.range(0, M_ITER):        # 第二条流水
    with pl.section_cube():
        stage3(kj, ...)
    with pl.section_vector():
        stage4(kj, ...)
```

> [!NOTE]说明
>
> - 同一条流水的stage调用需要放在同一个for循环内，循环步长必须为正，不支持倒序迭代。每个`section_cube()`或`section_vector()`块只能包含一个stage调用，各stage需要按Cube、Vector严格交替排列；第一个stage与最后一个stage之间不能插入其他语句。
> - 流水循环体内不能直接获取或操作跨核Buffer，以及与跨核Buffer复用地址的核内Buffer，应把这些操作放进stage函数。同一个stage函数在一条流水中只能调用一次，不同stage函数不能重名。
> - 可以用if语句控制stage是否执行，但条件必须是编译期常量。在流水循环外调用`group.next()`取Tile时，需要使用单独的赋值语句，不能嵌入其他表达式；同一个变量只能取一次Tile，需要多个Tile时应使用多个变量。
> - 一个kernel可以包含多个独立的流水循环，但这些循环不能嵌在同一个外层循环中，循环之间的全核同步由框架自动插入。kernel内不要使用以`_pl_`开头的框架保留变量名。
> - kernel内不支持SIMT：该kernel不能是@pypto_pro.language.jit(mode="simt")定义的SIMT kernel，也不能调用@pypto_pro.language.vector_function(mode="simt", max_threads=N)声明的SIMT函数。

### 开启流水变换

在pypto_pro.language.jit接口中通过PipelineConfig参数进行配置：


| 参数    | 含义                                                                                                                                                                                                      |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| preload | 表示上游核提前迭代计算的次数，类型为int或list[int]。传入单个整数时，kernel内所有流水循环共用该值；传入列表时，按源码顺序为每个流水循环单独配置。取值为0的循环不做流水改写，只在原串行循环中插入核间同步。 |

**建议流程**：先配置**preload=0**执行，确认串行版本精度正确，再逐步调大preload开启流水。调大preload的同时，需按[声明跨核共享Buffer](#声明跨核共享buffer)后的说明检查各跨核Buffer的slot数是否够用，并按[声明核内Buffer](#声明核内buffer)检查各核内Buffer的Tile数是否够用。多个流水循环时可以只把其中一条配成0（如preload=[0, 2]），单独验证这条流水的串行精度。

调优时应同时观察`preload`和slot数对性能的影响。如果增加slot没有提升性能，可在满足slot数下限的前提下减少存储空间，并重新验证精度和性能。

> [!NOTE]说明
>
> - `preload`需要大于等于0；传入列表时，列表长度需要与kernel内流水循环的数量一致。

```python
import pypto_pro.language as pl

@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=0))
def pipeline_demo_kernel(...):
    ...
```

```python
import pypto_pro.language as pl

@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=2))
def pipeline_demo_kernel(...):
    ...
```

```python
import pypto_pro.language as pl

# kernel内有两个流水循环，第一条preload=1，第二条preload=2
@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=[1, 2]))
def pipeline_demo_kernel(...):
    ...
```

### 查看生成的代码

框架自动生成的并行流水代码保存在编译产物目录下，文件名为pipeline_generated.py，用户可以在该代码的基础上继续修改调试。

## 调用示例

<!-- npu="960" id3 -->
### SingleModeVec0模式下的单目标搬运（Ascend 960DT系列产品）

本示例计算`ReLU(A @ B) @ D`，每次迭代处理A的64行。`stage1`和`stage3`各执行一次矩阵乘法，均通过`SingleModeVec0`将完整的64×64结果搬入同一个AIV的UB。`stage2`对第一次矩阵乘法的结果执行ReLU，转为NZ格式后写回L1 Buffer。`stage4`将第二次矩阵乘法的结果写回GM。

```python
import os

import pypto_pro.language as pl
import pytest
import torch
import torch_npu

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"

TILE = 64
N_ITER = 4


@pl.pipeline.stage
def stage1(ki, a, b_l1, a_l1_db, left_db, right_db, acc_db, mm1_vec_db):
    """Cube：mm1 = A_i @ B"""
    cur_a = a_l1_db.next()
    pl.load(cur_a, a, [ki * TILE, 0])
    b_slot = b_l1.current()
    left = left_db.next()
    right = right_db.next()
    acc = acc_db.next()
    pl.move(left, cur_a)
    pl.move(right, b_slot)
    pl.matmul(acc, left, right)
    mm1_vec = mm1_vec_db.next()
    # 将整个计算结果从L0C Buffer搬入一个AIV的UB。
    pl.move(mm1_vec, acc, acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0)


@pl.pipeline.stage
def stage2(ki, sub_id, mm1_vec_db, relu_vec_db, relu_nz_db, p_mat_db):
    """Vector：对整个Tile执行ReLU，转为NZ格式后写回L1 Buffer"""
    mm1_vec = mm1_vec_db.next()
    relu_vec = relu_vec_db.next()
    pl.relu(relu_vec, mm1_vec)
    relu_nz = relu_nz_db.next()
    pl.move(relu_nz, relu_vec)  # ND -> NZ，insert要求源Tile为NZ
    p_mat = p_mat_db.next()
    pl.insert(p_mat, relu_nz, [sub_id * TILE, 0])


@pl.pipeline.stage
def stage3(ki, d_l1, p_mat_db, left_db, right_db, acc_db, out_vec_db):
    """Cube：mm2 = relu(mm1) @ D"""
    d_slot = d_l1.current()
    p_mat = p_mat_db.next()
    left = left_db.next()
    right = right_db.next()
    acc = acc_db.next()
    pl.move(left, p_mat)
    pl.move(right, d_slot)
    pl.matmul(acc, left, right)
    out_vec = out_vec_db.next()
    pl.move(out_vec, acc, acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0)


@pl.pipeline.stage
def stage4(ki, sub_id, out, out_vec_db):
    """Vector：写回本次迭代的全部64行"""
    out_vec = out_vec_db.next()
    pl.store(out, out_vec, [ki * TILE + sub_id * TILE, 0])


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=2))
def pipeline_demo_kernel(
    a: pl.Tensor[[N_ITER * TILE, TILE], pl.DT_FP32],
    b: pl.Tensor[[TILE, TILE], pl.DT_FP32],
    d: pl.Tensor[[TILE, TILE], pl.DT_FP32],
    out: pl.Tensor[[N_ITER * TILE, TILE], pl.DT_FP32],
):
    # ===== 跨核共享 Buffer：声明 fwd_ids/bwd_ids，框架据此自动插同步 =====
    mm1_vec_db = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addrs=0x0000, mutex_ids=[12, 13], fwd_ids=[0, 1], bwd_ids=[2, 3],
    )
    p_mat_db = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x8000, mutex_ids=[14, 15], fwd_ids=[4, 5], bwd_ids=[6, 7],
    )
    out_vec_db = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addrs=0x10000, mutex_ids=[16, 17], fwd_ids=[8, 9], bwd_ids=[10, 11],
    )

    # ===== Cube 侧局部 Buffer =====
    with pl.section_cube():
        a_l1_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x0000, mutex_ids=[0, 1],
        )
        b_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x10000, mutex_ids=[2],
        )
        d_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x14000, mutex_ids=[3],
        )
        left_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=0x0000, mutex_ids=[4, 5],
        )
        right_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
            addrs=0x0000, mutex_ids=[6, 7],
        )
        acc_db = pl.make_tile_group(
            type=pl.TileType(
                shape=[TILE, TILE], dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Acc, layout=pl.NZ, fractal=1024,
            ),
            addrs=0x0000, mutex_ids=[8, 9, 10, 11],
        )
        # B、D 在循环外一次搬入，全程复用
        b_slot = b_l1.current()
        d_slot = d_l1.current()
        pl.load(b_slot, b, [0, 0])
        pl.load(d_slot, d, [0, 0])

    # ===== Vector 侧局部 Buffer =====
    with pl.section_vector():
        sub_id = pl.get_subblock_idx()  # 每个逻辑Block只有一个AIV，sub_id为0。
        relu_vec_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=0x8000, mutex_ids=[18, 19],
        )
        relu_nz_db = pl.make_tile_group(
            type=pl.TileType(
                shape=[TILE, TILE], dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Vec, layout=pl.NZ,
            ),
            addrs=0x18000, mutex_ids=[20, 21],
        )

    # ===== 流水循环：按 Cube/Vector 交替调用 4 个 stage =====
    for ki in pl.range(0, N_ITER):
        with pl.section_cube():
            stage1(ki, a, b_l1, a_l1_db, left_db, right_db, acc_db, mm1_vec_db)
        with pl.section_vector():
            stage2(ki, sub_id, mm1_vec_db, relu_vec_db, relu_nz_db, p_mat_db)
        with pl.section_cube():
            stage3(ki, d_l1, p_mat_db, left_db, right_db, acc_db, out_vec_db)
        with pl.section_vector():
            stage4(ki, sub_id, out, out_vec_db)


@pytest.mark.soc("960")
def test_pipeline_demo_kernel():
    device = ST_DEVICE
    torch.npu.set_device(device)
    torch.manual_seed(0)
    a = torch.randn(N_ITER * TILE, TILE, device=device, dtype=torch.float32)
    b = torch.randn(TILE, TILE, device=device, dtype=torch.float32)
    d = torch.randn(TILE, TILE, device=device, dtype=torch.float32)
    out = torch.zeros(N_ITER * TILE, TILE, device=device, dtype=torch.float32)

    pipeline_demo_kernel[None, 1](a, b, d, out)
    torch.npu.synchronize()

    ref = torch.relu(a @ b) @ d
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
```
<!-- end id3 -->

<!-- npu="950" id4 -->
### DualModeSplitM模式下的双目标搬运（Ascend 950PR&950DT系列产品）

```python
import os

import pypto_pro.language as pl
import pytest
import torch
import torch_npu

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"

TILE = 64
TILE_HALF = TILE // 2  # dual mode 沿 M 劈开，每个 AIV 处理一半
N_ITER = 4


@pl.pipeline.stage
def stage1(ki, a, b_l1, a_l1_db, left_db, right_db, acc_db, mm1_vec_db):
    """Cube：mm1 = A_i @ B"""
    cur_a = a_l1_db.next()
    pl.load(cur_a, a, [ki * TILE, 0])
    b_slot = b_l1.current()
    left = left_db.next()
    right = right_db.next()
    acc = acc_db.next()
    pl.move(left, cur_a)
    pl.move(right, b_slot)
    pl.matmul(acc, left, right)
    mm1_vec = mm1_vec_db.next()
    # DualModeSplitM：[TILE, TILE] 的 acc 沿 M 劈开，每个 AIV 拿 [TILE_HALF, TILE]
    pl.move(mm1_vec, acc, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)


@pl.pipeline.stage
def stage2(ki, sub_id, mm1_vec_db, relu_vec_db, relu_nz_db, p_mat_db):
    """Vector：对本 AIV 那半做 relu，转 NZ 后按行偏移 insert 回 L1 Buffer"""
    mm1_vec = mm1_vec_db.next()
    relu_vec = relu_vec_db.next()
    pl.relu(relu_vec, mm1_vec)
    relu_nz = relu_nz_db.next()
    pl.move(relu_nz, relu_vec)  # ND -> NZ，insert要求源Tile为NZ
    p_mat = p_mat_db.next()
    pl.insert(p_mat, relu_nz, [sub_id * TILE_HALF, 0])


@pl.pipeline.stage
def stage3(ki, d_l1, p_mat_db, left_db, right_db, acc_db, out_vec_db):
    """Cube：mm2 = relu(mm1) @ D"""
    d_slot = d_l1.current()
    p_mat = p_mat_db.next()
    left = left_db.next()
    right = right_db.next()
    acc = acc_db.next()
    pl.move(left, p_mat)
    pl.move(right, d_slot)
    pl.matmul(acc, left, right)
    out_vec = out_vec_db.next()
    pl.move(out_vec, acc, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)


@pl.pipeline.stage
def stage4(ki, sub_id, out, out_vec_db):
    """Vector：每个 AIV 写回本迭代结果的一半"""
    out_vec = out_vec_db.next()
    pl.store(out, out_vec, [ki * TILE + sub_id * TILE_HALF, 0])


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=2))
def pipeline_demo_kernel(
    a: pl.Tensor[[N_ITER * TILE, TILE], pl.DT_FP32],
    b: pl.Tensor[[TILE, TILE], pl.DT_FP32],
    d: pl.Tensor[[TILE, TILE], pl.DT_FP32],
    out: pl.Tensor[[N_ITER * TILE, TILE], pl.DT_FP32],
):
    # ===== 跨核共享 Buffer：声明 fwd_ids/bwd_ids，框架据此自动插同步 =====
    mm1_vec_db = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_HALF, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addrs=0x0000, mutex_ids=[12, 13], fwd_ids=[0, 1], bwd_ids=[2, 3],
    )
    p_mat_db = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x8000, mutex_ids=[14, 15], fwd_ids=[4, 5], bwd_ids=[6, 7],
    )
    out_vec_db = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_HALF, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addrs=0x10000, mutex_ids=[16, 17], fwd_ids=[8, 9], bwd_ids=[10, 11],
    )

    # ===== Cube 侧局部 Buffer =====
    with pl.section_cube():
        a_l1_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x0000, mutex_ids=[0, 1],
        )
        b_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x10000, mutex_ids=[2],
        )
        d_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x14000, mutex_ids=[3],
        )
        left_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=0x0000, mutex_ids=[4, 5],
        )
        right_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
            addrs=0x0000, mutex_ids=[6, 7],
        )
        acc_db = pl.make_tile_group(
            type=pl.TileType(
                shape=[TILE, TILE], dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Acc, layout=pl.NZ, fractal=1024,
            ),
            addrs=0x0000, mutex_ids=[8, 9, 10, 11],
        )
        # B、D 在循环外一次搬入，全程复用
        b_slot = b_l1.current()
        d_slot = d_l1.current()
        pl.load(b_slot, b, [0, 0])
        pl.load(d_slot, d, [0, 0])

    # ===== Vector 侧局部 Buffer =====
    with pl.section_vector():
        sub_id = pl.get_subblock_idx()
        relu_vec_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE_HALF, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=0x8000, mutex_ids=[18, 19],
        )
        relu_nz_db = pl.make_tile_group(
            type=pl.TileType(
                shape=[TILE_HALF, TILE], dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Vec, layout=pl.NZ,
            ),
            addrs=0x18000, mutex_ids=[20, 21],
        )

    # ===== 流水循环：按 Cube/Vector 交替调用 4 个 stage =====
    for ki in pl.range(0, N_ITER):
        with pl.section_cube():
            stage1(ki, a, b_l1, a_l1_db, left_db, right_db, acc_db, mm1_vec_db)
        with pl.section_vector():
            stage2(ki, sub_id, mm1_vec_db, relu_vec_db, relu_nz_db, p_mat_db)
        with pl.section_cube():
            stage3(ki, d_l1, p_mat_db, left_db, right_db, acc_db, out_vec_db)
        with pl.section_vector():
            stage4(ki, sub_id, out, out_vec_db)


@pytest.mark.soc("950")
def test_pipeline_demo_kernel():
    device = ST_DEVICE
    torch.npu.set_device(device)
    torch.manual_seed(0)
    a = torch.randn(N_ITER * TILE, TILE, device=device, dtype=torch.float32)
    b = torch.randn(TILE, TILE, device=device, dtype=torch.float32)
    d = torch.randn(TILE, TILE, device=device, dtype=torch.float32)
    out = torch.zeros(N_ITER * TILE, TILE, device=device, dtype=torch.float32)

    pipeline_demo_kernel[None, 1](a, b, d, out)
    torch.npu.synchronize()

    ref = torch.relu(a @ b) @ d
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
```

#### 完整示例的流水与同步关系

下图对应上述完整示例的`N_ITER=4`和`preload=2`配置。`sN·iM`表示stage N正在处理第M次迭代；两个AIV执行相同的Vector stage，分别处理M方向的一半，因此合并画在一条Vector泳道中。方框宽度和空隙用于示意各stage的耗时与等待关系，不表示真实执行周期。

跨核同步ID按逻辑迭代对应的Buffer slot轮转，不按AIV编号分配。以`mm1_vec_db`为例，`stage1(i0)`通过Forward ID 0通知`stage2(i0)`，`stage1(i1)`通过Forward ID 1通知`stage2(i1)`；后续`i2`和`i3`分别复用slot 0和slot 1。两个AIV执行同一次Vector stage时，使用的是该迭代对应的同一个跨核事件；默认`INTRA_BLOCK`同步模式负责AIC与两个AIV之间的交接。

**图2 完整示例在preload=2时的执行顺序与同步关系**

![自动CV并行流水完整示例的流水与同步关系](../../../../figures/pro/pro_auto_parallel_pipeline_example.svg "自动CV并行流水完整示例的流水与同步关系")

- **并行preload**：填充阶段先让前级stage处理两个迭代。进入稳态后，Cube侧交错执行`stage1(i+2)`和`stage3(i)`，Vector侧交错执行`stage2(i+2)`和`stage4(i)`，AIC与AIV同时处理不同迭代的数据。主循环结束后，编译器继续排空已经进入流水的`stage3`和`stage4`任务。
- **核间同步**：编译器根据跨核Buffer的`fwd_ids`和`bwd_ids`自动插入`set_cross_core`和`wait_cross_core`。`mm1_vec_db`使用Forward ID 0/1和Backward ID 2/3，`p_mat_db`使用Forward ID 4/5和Backward ID 6/7，`out_vec_db`使用Forward ID 8/9和Backward ID 10/11。Forward事件保证消费者等待数据写完，Backward事件保证生产者等待消费者使用完毕后再覆写对应slot。
- **核内同步**：`auto_mutex=True`根据各Tile Group的`mutex_ids`管理同一AIC或AIV内部不同流水单元对Tile的读写、slot轮转和地址复用。`mutex_ids`负责核内同步，`fwd_ids`和`bwd_ids`负责AIC与AIV之间的数据交接，两者的作用范围不同。

本示例的`mm1_vec_db`和`out_vec_db`分别由奇数编号的stage1、stage3写入，因此至少需要2个Tile；`p_mat_db`由偶数编号的stage2写入，Tile数不能小于`preload`。当前`preload=2`，所以三块跨核Buffer均配置为2个Tile。

> [!NOTE]说明
>
> - 本示例按单个1:2 CV执行组设计，因此`block_dim`设置为1。扩展为多个执行组时，需要通过`pypto_pro.language.get_block_idx()`划分各执行组处理的GM数据和输出范围。`block_dim`的完整说明参见[Kernel核函数](../kernel_function.md#blockdim的含义与设置)。
<!-- end id4 -->
