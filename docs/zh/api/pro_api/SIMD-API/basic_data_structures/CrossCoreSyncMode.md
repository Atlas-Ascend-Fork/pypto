# pypto_pro.language.CrossCoreSyncMode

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

核间同步模式枚举，用于指定[set_cross_core](../synchronization/set_cross_core.md)和[wait_cross_core](../synchronization/wait_cross_core.md)参与同步的核以及SET/WAIT信号的配对方式。

## 原型定义

```python
PYPTO_DECLARE_ENUM(CrossCoreSyncMode,
    INTER_BLOCK,
    INTER_SUBBLOCK,
    INTRA_BLOCK,
    UNICAST_BLOCK
)
```

## 参数说明

| 参数值 | 说明 |
|:-------|:-----|
| INTER_BLOCK | 模式值为0。多个AI Core之间的同类核全核同步。AIC场景同步本次Kernel启动的所有AIC，AIV场景同步本次Kernel启动的所有AIV；AIC与AIV不会在该模式下互相同步。 |
| INTER_SUBBLOCK | 模式值为1。同一AI Core内的AIV0与AIV1同步，不同AI Core之间互不影响。 |
| INTRA_BLOCK | 模式值为2。同一AI Core内的AIC与全部AIV同步。AIV到AIC方向由各AIV发送信号，AIC等待全部信号。AIC到AIV方向由AIC发送信号，各AIV分别等待。该值为set_cross_core和wait_cross_core的默认同步模式。 |
| UNICAST_BLOCK | 模式值为3。同一AI Core内的AIC与单个AIV同步。 |

## 约束说明

<!-- npu="960" id5 -->
- Ascend 960DT系列产品的每个逻辑Block有一个AIC和一个AIV。使用`INTRA_BLOCK`时，AIC只需等待一个AIV的信号。使用`UNICAST_BLOCK`时，AIC和AIV使用相同的事件ID配对，取值为0～15。
- Ascend 960DT系列产品的每个逻辑Block仅有一个AIV，`INTER_SUBBLOCK`的AIV0/AIV1同步语义不适用，请勿按双AIV语义使用；需要在AIC与AIV之间同步时请使用`INTRA_BLOCK`或`UNICAST_BLOCK`，需要跨核同步时请使用`INTER_BLOCK`。
<!-- end id5 -->

<!-- npu="950" id6 -->
- Ascend 950PR&950DT系列产品的每个逻辑Block有一个AIC和两个AIV。使用`INTRA_BLOCK`时，AIC需要等待两个AIV的信号。使用`UNICAST_BLOCK`时，AIC侧的事件ID 0～15对应AIV0，16～31对应AIV1。AIV侧的事件ID取0～15。
<!-- end id6 -->

具体事件ID范围、流水限制及各模式的SET/WAIT配对要求，请参见[set_cross_core](../synchronization/set_cross_core.md)和[wait_cross_core](../synchronization/wait_cross_core.md)。
