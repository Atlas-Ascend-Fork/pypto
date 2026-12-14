# pypto.Element.value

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

## Description

Obtains data.

## Prototype

```python
value(self) -> int | float
```

## Parameters

NA

## Return Value

Returns the data in the element.

## Constraints

Read-only attribute.

## Examples

```python
t = pypto.Element(pypto.DT_FP32, 3)
t.value
```
