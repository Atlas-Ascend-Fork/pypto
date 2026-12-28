# pypto_pro.language.FillPadMode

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

pypto_pro.language.fillpad接口使用的填充模式枚举，用于选择常规填充、扩展填充或原地填充。

## 原型定义

```python
class FillPadMode:
    NORMAL = 0   # 常规填充，保留有效数据并填充padding区域。
    EXPAND = 1   # 扩展填充，复制有效数据并填充目标Tile的剩余区域。
    INPLACE = 2  # 原地填充，仅填充padding区域，不复制有效数据。
```
