# pypto_pro.language.distribute.EndpointLocation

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

EndpointLocation描述[Endpoint](Endpoint.md)位于Device上还是Host上。

## 原型定义

```python
class EndpointLocation(enum.IntEnum):
    DEVICE = ...  # 端点在Device上
    HOST = ...    # 端点在Host上
```
