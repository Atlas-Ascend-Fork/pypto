# pypto_pro.language.HF32RoundMode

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

在开启HF32模式下，控制Cube矩阵计算中DT_FP32输入转换为HF32精度时的舍入规则。

## 原型定义

```python
class HF32RoundMode(enum.IntEnum):
    NEAREST_AWAY = 0  # 就近舍入，距离相同时选择远离零的HF32可表示值。
    NEAREST_EVEN = 1  # 就近舍入，距离相同时选择偶数舍入，即保留的有效位最低位为0的HF32可表示值。
```
