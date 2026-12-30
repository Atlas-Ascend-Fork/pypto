# pypto_pro.language.HF32RoundMode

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

在开启HF32模式下，控制Cube矩阵计算中DT_FP32输入转换为HF32精度时的舍入规则。

## 原型定义

```python
class HF32RoundMode(enum.IntEnum):
    NEAREST_AWAY = 0  # 将FP32数值舍入为最接近的HF32可表示值；如果与两个相邻值的距离相同，以远离零的方式舍入，即选择绝对值较大的那个值。
    NEAREST_EVEN = 1  # 将FP32数值舍入为最接近的HF32可表示值；如果与两个相邻值的距离相同，以向偶数舍入的方式舍入，即选择保留尾数的最低位为0的那个值。
```
