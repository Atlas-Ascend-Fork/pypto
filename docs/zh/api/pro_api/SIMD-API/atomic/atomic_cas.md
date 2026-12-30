# pypto_pro.language.atomic_cas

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

对Global Memory中`tensor`指定位置的元素执行原子比较交换：读取旧值`old`，当`old`等于`compare`时将`value`写回该地址，否则保持地址内容不变；返回`old`。整个读取、比较和写回过程由硬件保证为原子操作。

## 函数原型

```python
pypto_pro.language.atomic_cas(
    tensor: Tensor,
    offset: int,
    compare: Union[int, float],
    value: Union[int, float],
) -> Scalar
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| tensor | 输出 | 目的操作数，GM Tensor（kernel参数或`pypto_pro.language.tensor_view`/`pypto_pro.language.make_tensor`视图），通过`offset`指定要更新的元素，接口对该元素执行原子读-改-写并返回旧值。支持DT_INT32、DT_UINT32、DT_FP32、DT_INT64、DT_UINT64。 |
| offset | 输入 | 元素位置，以元素为单位的线性偏移，与[getval](../transpose_and_element_access/getval.md)一致。支持整型常量或运行时整型标量表达式（包括循环变量）；取值范围0 ≤ offset < 总元素数，越界行为不确定。 |
| compare | 输入 | 期望值，整型或浮点型常量，或相应类型的运行时标量表达式。数据类型须与`tensor`元素类型一致。 |
| value | 输入 | 替换值，整型或浮点型常量，或相应类型的运行时标量表达式。数据类型须与`tensor`元素类型一致。 |

## 约束说明

- 本接口是单次比较交换，不是重试循环。将返回值与`compare`比较即可判断交换是否发生。
- 公共约束（调用位置、tensor限制、DCache一致性与顺序）见[标量原子操作概述](atomic_overview.md)。

## 返回值说明

返回更新前的元素值，类型与元素类型一致，详见[标量原子操作概述](atomic_overview.md)。可作为独立语句调用以丢弃返回值。

## 调用示例

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def atomic_cas_kernel(state: pl.Tensor[[64], pl.DT_INT32]):
    with pl.section_vector():
        old = pl.atomic_cas(state, 0, 0, 7)
        pl.setval(state, 1, old)
```
