# pypto_pro.language.to_torch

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

把已声明的结构体值序列化为按布局规则排列的连续一维`torch.uint8`张量。当需要为结构体Kernel参数准备启动实参、在Host侧填充结构体缓冲区，或把结构体数据传到Device时使用本接口。

序列化结果可直接作为Kernel入口的结构体实参启动，并在Kernel执行后通过[pypto_pro.language.from_torch](./from_torch.md)读回。与[pypto_pro.language.struct](./struct_decl.md)使用相同的填充布局。

## 函数原型

```python
pypto_pro.language.to_torch(obj: Any, device: Any = None) -> torch.Tensor
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| obj | 输入 | 通过[pypto_pro.language.struct](./struct_decl.md)声明的结构体对象。字段值在序列化时校验，省略的字段必须先赋值，否则抛出异常。未定义自定义`__init__`的类只接受关键字参数；类中自定义的`__init__`会被保留。 |
| device | 输入 | 可选，返回张量所在设备，取值同`torch.Tensor.to`的`device`参数（例如`"npu"`、`"npu:0"`、`torch.device`）。缺省为`None`，返回CPU上的张量。在Device上写入后调用[pypto_pro.language.from_torch](./from_torch.md)前，调用方需保证写入已完成同步。 |

## 约束说明

- 支持的字段类型：有符号/无符号整数（`DT_INT8`、`DT_UINT8`、`DT_INT16`、`DT_UINT16`、`DT_INT32`、`DT_UINT32`、`DT_INT64`、`DT_UINT64`）、`DT_BOOL`、`DT_FP32`、`pypto_pro.language.DataType.FP64`（仅Host侧序列化支持，Kernel/设备侧仍不支持FP64，见[pypto_pro.language.DataType](../basic_data_structures/DataType.md)），以及定长数组（含多维数组）和嵌套结构体。`DT_FP16`、`DT_BF16`等不支持的标量数据类型会被拒绝。
- 指针字段编码为64位无符号地址，`None`表示空指针。
- 字段值在序列化时校验：整数取值范围、`DT_BOOL`的类型、数组长度和结构体类型必须符合字段声明。
- 字段按小端序编码；填充字节置零。

## 返回值说明

返回新建的连续一维`torch.uint8`张量，长度等于`pypto_pro.language.sizeof(obj)`字节；`device`为`None`时位于CPU。

## 调用示例

```python
import pypto_pro.language as pl
import torch


@pl.struct
class Inner:
    x: pl.DT_UINT32
    y: pl.DT_UINT64


inner = Inner(x=37, y=2)
buf = pl.to_torch(inner)
assert buf.dtype == torch.uint8
assert buf.numel() == pl.sizeof(Inner)
restored = pl.from_torch(Inner, buf)
assert (restored.x, restored.y) == (37, 2)
```
