# pypto.Tensor.id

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

Obtains the unique ID of a tensor.

## Prototype

```python
id(self) -> int
```

## Parameters

None

## Return Value

Returns the unique ID of the tensor.

## Constraints

This is a read-only attribute.

## Examples

```python
t = pypto.tensor((4, 4), pypto.DT_FP32)
print(t.id) # Output the tensor ID.
```
