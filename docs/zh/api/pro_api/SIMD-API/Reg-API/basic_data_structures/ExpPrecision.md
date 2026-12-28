# ExpPrecision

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

ExpPrecision定义了[vf.exp](../basic_arithmetic/exp.md)的计算精度模式，通过precision_mode参数指定。输出的数据类型与输入一致。

## 原型定义

```python
class ExpPrecision(enum.Enum):
    NORMAL = ...  # 按输入的数据类型计算（默认）
    HIGH = ...    # 按DT_FP32计算，DT_FP16输入的结果舍入回DT_FP16
```

## 约束说明

<!-- npu="950" id5 -->
- Ascend 950PR&950DT系列产品仅支持NORMAL。
<!-- end id5 -->

<!-- npu="960" id6 -->
- Ascend 960DT系列产品支持NORMAL和HIGH。舍入、饱和及次正规数补偿规则见[vf.exp的约束说明](../basic_arithmetic/exp.md#约束说明)。
<!-- end id6 -->

## 调用示例

### 按输入的数据类型计算

```python
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf

@pl.vector_function
def exp_normal(src, dst):
    preg = vf.create_mask(dtype=pl.DT_FP16)
    x = vf.load_align(src, 0)
    result = vf.exp(x, preg, precision_mode=pl.ExpPrecision.NORMAL)
    vf.store_align(dst, result, preg)
```

<!-- npu="960" id7 -->
### DT_FP16高精度计算（Ascend 960DT系列产品）

```python
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf

@pl.vector_function
def exp_high(src, dst):
    preg = vf.create_mask(dtype=pl.DT_FP16)
    x = vf.load_align(src, 0)
    result = vf.exp(x, preg, precision_mode=pl.ExpPrecision.HIGH)
    vf.store_align(dst, result, preg)
```
<!-- end id7 -->
