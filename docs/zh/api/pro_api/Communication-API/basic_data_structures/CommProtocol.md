# pypto_pro.language.distribute.CommProtocol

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

CommProtocol描述[Link](Link.md)的物理链路协议。

CommProtocol与[Protocol](Protocol.md)不同：后者选择注册内存的访问平面（UB_MEM/URMA），前者描述物理链路协议。URMA/Jetty通道可以建立在UB_CTP、UBC_TP或UB_RTP链路上；RoCE创建独立的QP通道，不是Jetty通道。[create_window](../create_window.md)的`links`计划应选择这些可承载Jetty的UB链路。

## 原型定义

```python
class CommProtocol(enum.IntEnum):
    HCCS = ...       # HCCS协议
    ROCE = ...       # RoCE，独立QP通道
    PCIE = ...       # PCIe协议
    SIO = ...        # SIO协议
    UB_CTP = ...     # UB_CTP，可承载Jetty
    UBC_TP = ...     # UBC_TP，可承载Jetty
    UB_MEM = ...     # UB_MEM
    UBOE = ...       # UBoE
    HCCS_ONLY = ...  # 一卡双DIE使用的HCCS
    UB_RTP = ...     # UB_RTP，可承载Jetty
```
