# pypto.Tensor.reciprocal

## Applicable Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Supported
<!-- end id3 -->

## Prototype

```python
reciprocal(self, precision_type: PrecisionType = PrecisionType.HIGH_PRECISION) -> 'Tensor'
```

## Parameters

| Parameter | Input/Output| Description                                                                |
|---------|-----------|----------------------------------------------------------------------|
| precision_type  | Input     | Precision type.<br> Supported type: PrecisionType.<br> The default value is PrecisionType.HIGH_PRECISION.<br> HIGH_PRECISION uses higher-precision computation to reduce precision loss. INTRINSIC directly uses the chip instructions for computation, which is faster.|

## Description

For details, see [pypto.reciprocal](../operation/pypto-reciprocal.md).
