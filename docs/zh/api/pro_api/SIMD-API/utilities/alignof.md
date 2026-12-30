# pypto_pro.language.alignof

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

返回IR类型或已声明结构体的自然对齐字节数。当需要按结构体对齐要求准备启动实参、分配缓冲区或核对布局时使用本接口。

本接口与[pypto_pro.language.sizeof](./sizeof.md)、[pypto_pro.language.offsetof](./offsetof.md)使用相同的布局规则。

## 函数原型

```python
pypto_pro.language.alignof(type: Any) -> int
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| type | 输入 | 待查询的类型，支持：<br>- 已有IR类型，例如`pypto_pro.ir.ScalarType`、`pypto_pro.ir.ArrayType`、`pypto_pro.ir.StructType`、`pypto_pro.ir.PtrType`。<br>- `pypto_pro.language.DT_*`标量数据类型。<br>- 通过[pypto_pro.language.struct](./struct_decl.md)装饰的类或其对象。<br>- `pypto_pro.language.Array[N, T]`、`pypto_pro.language.Ptr[T]`注解。<br>不足一个字节的标量数据类型（`DT_INT4`、`DT_UINT4`、`DT_FP4`、`DT_HF4`）会被拒绝；`pypto_pro.ir.TensorType`、Python内置类型以及继承自`pypto_pro.language.struct`装饰类的子类不受支持，查询时会抛出异常。 |

## 约束说明

- 标量的对齐等于其字节大小；数组的对齐等于元素类型的对齐；结构体的对齐等于各字段对齐的最大值；不含字段的结构体对齐为1。
- 指针类型按8字节对齐。

## 返回值说明

返回`int`，表示该类型的自然对齐字节数。

## 调用示例

```python
import pypto_pro.language as pl


@pl.struct
class Inner:
    x: pl.DT_UINT32
    y: pl.DT_UINT64


@pl.struct
class Outer:
    flag: pl.DT_UINT32
    inner: Inner


assert pl.alignof(pl.DT_UINT32) == 4
assert pl.alignof(pl.DT_UINT64) == 8
assert pl.alignof(Inner) == 8
assert pl.alignof(Outer) == 8
```
