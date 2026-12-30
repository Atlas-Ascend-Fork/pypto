# pypto_pro.language.make_tensor_group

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

在已有GM存储上创建一组形状、步长和元素类型相同的ND Tensor视图。传入单个基址时，组内Tensor依次排列。传入地址序列时，可以分别指定组内每个Tensor的起始地址。

与多次调用[pypto_pro.language.make_tensor](make_tensor.md)相比，make_tensor_group只需指定一次形状、步长和元素类型，并统一管理各Tensor的起始地址和轮转位置，无需手动维护轮转下标。也可以按下标直接访问组内Tensor。

创建TensorGroup和获取Tensor视图均不分配GM内存或搬运数据。返回的视图可直接传给[load](../memory_data_movement/load.md)或[store](../memory_data_movement/store.md)。

## 函数原型

```python
pypto_pro.language.make_tensor_group(
    ptr: Ptr | Tensor | list[Ptr] | list[Tensor] | tuple[Ptr, ...] | tuple[Tensor, ...],
    shape: Shape,
    stride: Optional[Shape] = None,
    dtype: Optional[DType] = None,
    *,
    depth: int | None = None,
    fwd_ids: list[int] | tuple[int, ...] | None = None,
    bwd_ids: list[int] | tuple[int, ...] | None = None,
) -> TensorGroup
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| ptr | 输入 | 单个GM [Ptr](../basic_data_structures/Ptr.md)或ND [Tensor](../basic_data_structures/Tensor.md)，也可传入非空列表或元组。序列元素必须全部为Ptr或全部为ND Tensor；即使源dtype相同，也不支持混传Ptr和Tensor。Tensor的起始地址取自其当前视图。 |
| shape | 输入 | 每个Tensor的形状，用列表或元组表示。序列长度须在编译期确定。每一维可以是整型常量或运行时整型标量表达式，取值须为正整数。 |
| stride | 输入 | 每个Tensor的步长，可选，单位为元素。显式传入时，序列长度须与shape的维数相同。每一项可以是整型常量或运行时整型标量表达式，取值须为非负整数。省略时按shape生成连续行主序步长。 |
| dtype | 输入 | Tensor元素类型，[DataType](../basic_data_structures/DataType.md)类型，可选。指定时按该类型解释地址，省略时沿用源元素类型。无论是否指定dtype，地址序列中各项的源元素类型须一致。 |
| depth | 输入 | 组内Tensor数量，编译期正整数，仅支持关键字传参。单基址时必填；地址序列时默认为序列长度，显式指定时须与其相等。 |
| fwd_ids | 输入 | 仅用于[自动CV并行流水](../../../../guide/programming_guide/pro/development/advanced_programming/auto_parallel_pipeline.md)，表示核间正向同步ID，整数序列（列表或元组），可选。未开启自动流水时忽略。 |
| bwd_ids | 输入 | 仅用于[自动CV并行流水](../../../../guide/programming_guide/pro/development/advanced_programming/auto_parallel_pipeline.md)，表示核间反向同步ID，整数序列（列表或元组），可选。未开启自动流水时忽略。 |

## 约束说明

- 组内Tensor仅支持ND布局。
- 传入单个基址时，相邻两个Tensor的起始地址相距 `1 + Σ((shape[k] - 1) × stride[k])` 个元素。省略stride时，该间距等于各维长度之积。下标为`i`的Tensor相对于基址的元素偏移为`i × 间距`。需要自定义间距时，可按顺序传入每个Tensor的起始地址。
- 对于4位数据类型（`DT_INT4`、`DT_UINT4`、`DT_FP4`、`DT_FP4E2M1`、`DT_FP4E1M2`和`DT_HF4`），每两个元素共用一个字节。硬件访存时按字节寻址，因此最内层维度的元素必须连续，显式传入的`stride`最后一项必须为常量`1`。使用单个基址创建多个Tensor时，相邻起始地址之间的元素间距须为偶数，确保每个Tensor都从字节边界开始。
- 组内Tensor只是地址视图。调用方必须保证shape、stride和dtype描述的所有访问均落在源对象的合法内存范围内，并满足dtype的地址对齐要求。
- 使用`group[i]`访问Tensor时，i支持编译期整数或运行时整数表达式，例如`g[i]`、`g[(i + 1) % 2]`。下标须满足`0 <= i < depth`。
- 未开启自动流水或未配置任何核间同步ID时，Cube与Vector通过GM交接数据需由调用方显式同步。

## 返回值说明

返回TensorGroup对象，支持以下访问方式：

| 访问方式 | 说明 |
|---|---|
| group.next() | 推进轮转位置并返回下一个Tensor；连续调用时按照TensorGroup大小循环选择Tensor。 |
| group.current() | 不推进轮转位置，返回当前Tensor。 |
| group.previous() | 不推进轮转位置，返回当前Tensor的前一个Tensor。 |
| group[i] | 返回下标为i的Tensor，i支持编译期整数或运行时整数表达式；该操作不读取或改变轮转位置。 |

初始轮转位置为`depth - 1`，首次调用`group.next()`返回`group[0]`。当depth为1时，上述三个方法和`group[0]`均返回同一个Tensor。若先执行`t = group.next()`，后续推进轮转位置时，`t`仍指向原来的Tensor。若写`alias = group`，两个名字共享同一个轮转位置。

## 调用示例

### 在两个Tensor之间轮转写入（双缓冲）

从同一段GM创建两个形状为 `[1, 64]` 的Tensor，`base` 起始处至少需要容纳128个FP32元素。每次循环读取输入的一行，并用 `group.next()` 交替选择写入位置。处理完4行后，`group[0]` 和 `group[1]` 分别保存输入的最后两行。

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def write_double_buffer(src: pl.Tensor[[4, 64], pl.DT_FP32], base: pl.Ptr[pl.DT_FP32]):
    tiles = pl.make_tile_group(
        type=pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addrs=0, mutex_ids=[0],
    )
    with pl.section_vector():
        group = pl.make_tensor_group(base, [1, 64], depth=2)
        tile = tiles.current()
        for row in pl.range(4):
            pl.load(tile, src, [row, 0])
            pl.store(group.next(), tile, [0, 0])
```

### 按下标选择输入Tensor

将两个形状相同的输入Tensor组成一组，深度由列表长度自动确定。传入 `i=0` 时将 `a` 复制到 `out`，传入 `i=1` 时将 `b` 复制到 `out`。

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def copy_selected_input(
    a: pl.Tensor[[1, 64], pl.DT_FP32], b: pl.Tensor[[1, 64], pl.DT_FP32],
    out: pl.Tensor[[1, 64], pl.DT_FP32], i: pl.DT_INT32,
):
    tiles = pl.make_tile_group(
        type=pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addrs=0, mutex_ids=[0],
    )
    with pl.section_vector():
        group = pl.make_tensor_group([a, b], [1, 64])
        tile = tiles.current()
        pl.load(tile, group[i], [0, 0])
        pl.store(out, tile, [0, 0])
```
