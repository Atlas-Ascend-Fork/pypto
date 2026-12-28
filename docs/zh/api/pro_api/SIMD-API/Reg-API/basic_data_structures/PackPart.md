# PackPart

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

PackPart定义了vf.pack和vf.unpack的半区选择，用于指定打包或解包操作处理的是寄存器的上半区还是下半区。

## 原型定义

```python
class PackPart(enum.Enum):
     LOWER = ...  # 下半区，vf.pack和vf.unpack的默认值
     UPPER = ...  # 上半区
     UPPER_AND_LOWER = ...  # vf.interleave和vf.de_interleave的默认值，依次返回LOWER和UPPER两个结果
```

## 约束说明

<!-- npu="950" id6 -->
Ascend 950PR&950DT系列产品的[vf.interleave](../advanced_computation/interleave.md)和[vf.de_interleave](../advanced_computation/de_interleave.md)仅支持UPPER_AND_LOWER，返回两个寄存器。
<!-- end id6 -->

<!-- npu="960" id5 -->
Ascend 960DT系列产品的[vf.interleave](../advanced_computation/interleave.md)和[vf.de_interleave](../advanced_computation/de_interleave.md)可指定LOWER或UPPER，分别返回双输出中的第一个或第二个寄存器。
<!-- end id5 -->

## 调用示例

```python
import pypto_pro.language as pl

@pl.vector_function
def vf_kernel(src):
    dst = vf.pack(src, part=pl.PackPart.LOWER, dtype=pl.DT_UINT8)
```
