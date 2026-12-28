# MergeMode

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

MergeMode定义了VF计算指令中mask未选中元素（非活跃元素）在目标寄存器中的处理方式。适用于[vf.add](../basic_arithmetic/add.md)、[vf.sub](../basic_arithmetic/sub.md)、[vf.mul](../basic_arithmetic/mul.md)、[vf.div](../basic_arithmetic/div.md)等VF计算接口。

## 原型定义

```python
class MergeMode(enum.Enum):
     ZEROING = ...  # mask未选中位置置零（默认）
     MERGING = ...  # mask未选中位置保留目标寄存器原值
```

## 约束说明

<!-- npu="950" id5 -->
- Ascend 950PR&950DT系列产品的vf.add、vf.max、vf.min和vf.astype仅支持ZEROING。
<!-- end id5 -->

<!-- npu="960" id6 -->
- Ascend 960DT系列产品的[vf.add](../basic_arithmetic/add.md)、[vf.max](../basic_arithmetic/max.md)、[vf.min](../basic_arithmetic/min.md)和[vf.astype](../type_conversion/astype.md)在支持的数据类型组合下可选MERGING。使用MERGING时，必须以关键字参数传入dst，未写入结果的位置保留dst中对应元素的值。这四个接口使用ZEROING时不能传入dst。[vf.fused_mul_sub_dst](../composite_computation/fused_mul_sub_dst.md)中的dst是参与计算的被减数。该接口仅支持ZEROING，调用时必须将dst作为第一个位置参数传入。
<!-- end id6 -->

## 调用示例

```python
import pypto_pro.language as pl

@pl.vector_function
def vf_kernel():
    dst = vf.add(src0, src1, preg, mode=pl.MergeMode.ZEROING)
```
