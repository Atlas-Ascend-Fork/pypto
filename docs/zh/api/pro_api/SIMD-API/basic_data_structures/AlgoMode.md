# pypto_pro.language.AlgoMode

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

AlgoMode 用于为支持精度选择的数学接口选择计算精度，包括[exp](../tile_computation/math_functions/exp.md)、[log](../tile_computation/elementwise/log.md)、[sqrt](../tile_computation/elementwise/sqrt.md)、[rsqrt](../tile_computation/math_functions/rsqrt.md)、[recip](../tile_computation/math_functions/recip.md)、[div](../tile_computation/elementwise/div.md)和[expand_div](../tile_computation/math_functions/expand_div.md)：`DEFAULT` 采用指令默认实现，`HIGH_PRECISION` 采用高精度实现，计算开销更大。该枚举只影响计算结果精度，不改变数据的类型、shape和有效区域语义。

`HIGH_PRECISION` 的效果与接口和数据类型有关：对浮点类型（DT_FP16、DT_FP32）的sqrt、rsqrt、recip、div、expand_div采用高精度实现以减小数值误差；对exp、log仅在结果（exp）或输入（log）落入次正规数范围时提升精度，其余情况与`DEFAULT`的结果相同。recip的DT_INT16、DT_INT32，以及div、expand_div的整数类型不使用高精度实现，传入`HIGH_PRECISION`与`DEFAULT`的结果相同。

## 原型定义

```python
PYPTO_DECLARE_ENUM(AlgoMode,
    DEFAULT,        # 默认精度
    HIGH_PRECISION  # 高精度（更多计算开销）
)
```

## 参数说明

| 参数值 | 说明 |
|:-------|:-----|
| DEFAULT | 值0。采用指令默认实现；不传 `algo` 时默认使用该实现。 |
| HIGH_PRECISION | 值1。采用高精度实现，计算开销更大；具体效果见[功能说明](#功能说明)。 |

## 约束说明

- 取值必须是编译期可确定的枚举值，不能通过运行期Scalar或Tensor动态选择。
- 仅支持精度选择的接口接受该参数；其他接口传入该参数会在编译期报错。
- 只影响计算结果精度，不改变数据的类型、shape和有效区域语义。

## 调用示例

该枚举通过对应接口的可选参数 `algo` 传入；Tile 的构造与加载见[exp](../tile_computation/math_functions/exp.md)的完整示例。与不传 `algo` 的默认调用相比，传入 `algo=pypto_pro.language.AlgoMode.HIGH_PRECISION` 即可选择高精度实现。
