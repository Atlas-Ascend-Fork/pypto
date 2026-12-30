# pypto_pro.language.atomic_dec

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

对Global Memory中`tensor`指定位置的无符号计数器元素执行原子递减：读取旧值`old`，按以下公式计算新值并写回，返回`old`。

$new = (old == 0 \lor old > limit) ? limit : (old - 1)$

整个读取、判断和写回过程由硬件保证为原子操作。

## 函数原型

```python
pypto_pro.language.atomic_dec(
    tensor: Tensor,
    offset: int,
    limit: Union[int, float],
) -> Scalar
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| tensor | 输出 | 目的操作数，GM Tensor（kernel参数或`pypto_pro.language.tensor_view`/`pypto_pro.language.make_tensor`视图），通过`offset`指定要更新的元素，接口对该元素执行原子读-改-写并返回旧值。支持DT_UINT32、DT_UINT64。 |
| offset | 输入 | 元素位置，以元素为单位的线性偏移，与[getval](../transpose_and_element_access/getval.md)一致。支持整型常量或运行时整型标量表达式（包括循环变量）；取值范围0 ≤ offset < 总元素数，越界行为不确定。 |
| limit | 输入 | 回绕上限，整型常量或相应类型的运行时标量表达式。数据类型须与`tensor`元素类型一致；数值字面量按元素类型处理，无符号元素不接受浮点字面量。 |

## 约束说明

公共约束（调用位置、tensor限制、DCache一致性与顺序）见[标量原子操作概述](atomic_overview.md)，本接口无额外约束。

## 返回值说明

返回更新前的元素值，类型与元素类型一致，详见[标量原子操作概述](atomic_overview.md)。可作为独立语句调用以丢弃返回值。

## 调用示例

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def atomic_dec_kernel(counter: pl.Tensor[[64], pl.DT_UINT32]):
    with pl.section_vector():
        old = pl.atomic_dec(counter, 0, 63)
        pl.setval(counter, 1, old)
```
