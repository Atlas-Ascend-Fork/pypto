# pypto_pro.language.offsetof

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

返回已声明结构体中简单字段的字节偏移。当需要在Host侧直接读写序列化缓冲区中的某个字段，或核对字段布局时使用本接口。

本接口与[pypto_pro.language.sizeof](./sizeof.md)、[pypto_pro.language.alignof](./alignof.md)使用相同的布局规则。

## 函数原型

```python
pypto_pro.language.offsetof(type: Any, field: str) -> int
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| type | 输入 | 已声明的结构体：通过[pypto_pro.language.struct](./struct_decl.md)装饰的类、其对象，或`pypto_pro.ir.StructType`。其他类型会被拒绝。 |
| field | 输入 | 简单字段名，必须是字符串。不支持嵌套路径（例如`"inner.x"`）和数组索引（例如`"flags[0]"`）；字段不存在时抛出异常。 |

## 约束说明

- 偏移从结构体起始地址算起，包含字段间填充。
- 嵌套结构体字段返回该字段自身的起始偏移，不返回其内部字段的偏移。

## 返回值说明

返回`int`，表示该字段相对结构体起始地址的字节偏移。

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


assert pl.offsetof(Outer, "flag") == 0
assert pl.offsetof(Outer, "inner") == 8
```
