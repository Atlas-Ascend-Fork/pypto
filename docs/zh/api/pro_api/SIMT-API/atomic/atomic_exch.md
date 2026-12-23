# pypto_pro.language.simt.atomic_exch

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

以原子方式将源操作数value写入目的操作数target。

## 函数原型

```python
pypto_pro.language.simt.atomic_exch(
    target: Union[Tile, Tensor, Ptr],
    offset: Union[Sequence[int], int],
    value: Union[int, float],
) -> Scalar
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| target | 输入 | 目的容器，传入Tile、Tensor或GM Ptr，通过offset指定要更新的元素。<br>- UB Tile：必须位于UB，使用ND，支持DT_INT32、DT_UINT32、DT_FP32。<br>- GM Tensor：必须为ND，支持DT_INT32、DT_UINT32、DT_FP32、DT_INT64、DT_UINT64。<br>- GM Ptr：必须为GM类型标量指针，元素数据类型与GM Tensor相同，offset指定线性元素偏移。 |
| offset | 输入 | 元素坐标序列（Tile或Tensor）或线性元素偏移（GM Ptr）。Tile或Tensor传入每个轴对应的非负整数标量坐标序列，例如[0, col]，坐标数量必须与target的维数一致，静态坐标必须在对应维度范围内；GM Ptr传入一个非负整数标量表达式表示元素偏移，不支持坐标序列。 |
| value | 输入 | 源操作数，整型或浮点型常量，或相应类型的运行时标量表达式，表示待写入的新值。数据类型必须与target一致；数值字面量按target的数据类型处理，整数目的操作数不接受浮点字面量。 |

## 约束说明

只能在SIMT kernel、SIMT vector function或SIMT helper中调用。

## 返回值说明

返回写入前的target值，返回值类型与target一致。

## 调用示例

```python
import pypto_pro.language as pl

@pl.vector_function(mode="simt", max_threads=256)
def publish_fault(
    fault_flags,
    status,
    old_status,
):
    tid = pl.simt.linear_thread_idx()
    if fault_flags[0, tid] != 0:
        old_status[0, tid] = pl.simt.atomic_exch(status, [0, 0], 1)


@pl.jit()
def atomic_exch_kernel(
    fault_flags: pl.Tensor[[1, 256], pl.DT_UINT32],
    status: pl.Tensor[[1, 1], pl.DT_UINT32],
    old_status: pl.Tensor[[1, 256], pl.DT_UINT32],
):
    with pl.section_vector():
        publish_fault[256](fault_flags, status, old_status)
```
