# pypto_pro.language.distribute.Endpoint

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

Endpoint是[Link](Link.md)的一端。`location`取值为[EndpointLocation](EndpointLocation.md)，`address_type`取值为[AddressType](AddressType.md)。

## 原型定义

```python
class Endpoint:
    rank: int                   # 端点所属的进程组内rank
    location: EndpointLocation  # 端点在Device上还是Host上
    device_id: int | None       # Device端点的物理设备号；未知时为None
    address_type: AddressType   # 地址类型：IPV4、IPV6、ID或EID
    address: str                # 端点地址
```
