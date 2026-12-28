# pypto_pro.language.max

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

在Kernel代码中可直接使用Python内置max(lhs, rhs)，编译时会自动转换为pypto_pro.language.max(lhs, rhs)，取两个标量中的较大值。

## 函数原型

```python
pypto_pro.language.max(
    lhs: Union[int, float],
    rhs: Union[int, float],
    /,
) -> Scalar
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| lhs | 输入 | 左操作数（Python int、Python float或Kernel内整型或浮点型标量表达式）。 |
| rhs | 输入 | 右操作数（Python int、Python float或Kernel内整型或浮点型标量表达式）；同一数值类别（整型/浮点型）内按位宽较大一侧提升，位宽相同时取lhs类型；整型与浮点型混用时，两侧操作数转换为DT_FP32后比较。 |

## 约束说明

- **适用范围**：本接口仅用于标量取最大值，常用于循环边界、索引计算；针对Tile逐元素取最大值请使用[pypto_pro.language.maximum](../../SIMD-API/tile_computation/elementwise/maximum.md)。

## 返回值说明

返回lhs和rhs中较大的标量值。

## 调用示例

```python
import pypto_pro.language as pl

@pl.jit()
def example_kernel(...):
    bottom_k = max(1, trunk_len - topk + 1)
    end = pl.max(start, min_end)

    offset = max(i - window, 0)
    c = max(a, b)
```
