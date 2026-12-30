# pypto_pro.language.from_torch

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

把连续张量起始处的字节按布局规则解码为已声明结构体的新Host侧对象。当需要读回结构体Kernel参数在Device上写入的结果，或解析按结构体布局编码的缓冲区时使用本接口。

本接口与[pypto_pro.language.to_torch](./to_torch.md)互为逆操作，使用相同的填充布局。

## 函数原型

```python
pypto_pro.language.from_torch(struct_type: type[_T], tensor: torch.Tensor) -> _T
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| struct_type | 输入 | 通过[pypto_pro.language.struct](./struct_decl.md)声明的结构体类。必须是类本身，不能是对象实例或继承自该类的子类。 |
| tensor | 输入 | 待解码的连续张量，数据类型不限，可以位于CPU或Device。张量字节数不少于`pypto_pro.language.sizeof(struct_type)`，本接口只读取起始的`sizeof`字节；非连续张量或字节数不足时抛出异常，也不要求张量存储按对齐地址分配。张量位于Device时，调用方需保证写入已完成同步。 |

## 约束说明

- 字段按小端序解码；填充字节被忽略。
- 支持的字段类型与[pypto_pro.language.to_torch](./to_torch.md)一致：整数、`DT_BOOL`、`DT_FP32`、`pypto_pro.language.DataType.FP64`（仅Host侧序列化支持，Kernel/设备侧仍不支持FP64，见[pypto_pro.language.DataType](../basic_data_structures/DataType.md)）、定长数组和嵌套结构体；`DT_FP16`、`DT_BF16`等不支持的标量数据类型会被拒绝。
- 指针字段按64位无符号地址解码，地址为0时返回`None`。
- 返回对象通过`__new__`创建并直接赋值字段，不调用类中自定义的`__init__`。

## 返回值说明

返回`struct_type`的新对象，字段值来自张量起始的`pypto_pro.language.sizeof(struct_type)`字节。

## 调用示例

```python
import pypto_pro.language as pl


@pl.struct
class Inner:
    x: pl.DT_UINT32
    y: pl.DT_UINT64


inner = Inner(x=37, y=2)
buf = pl.to_torch(inner)
restored = pl.from_torch(Inner, buf)
assert isinstance(restored, Inner)
assert (restored.x, restored.y) == (37, 2)

# 只读取起始的 sizeof(Inner) 字节，允许多余的尾部数据。
padded = pl.to_torch(inner).repeat(2)
assert pl.from_torch(Inner, padded).y == 2
```
