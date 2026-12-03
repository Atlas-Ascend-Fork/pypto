# pypto_pro.language.distribute.AddressType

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

AddressType是[Endpoint.address_type](Endpoint.md)的地址类型。

## 原型定义

```python
class AddressType(enum.IntEnum):
    IPV4 = ...  # IPv4地址
    IPV6 = ...  # IPv6地址
    ID = ...    # ID地址
    EID = ...   # EID地址
```
