# pypto.Tensor.dim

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

Obtains the dimensions of a tensor.

## Prototype

```python
dim(self) -> int
```

## Parameters

None

## Return Value

Returns the tensor dimensions.

## Constraints

This is a read-only attribute.

## Examples

```python
t = pypto.tensor((2, 3, 4), pypto.DT_FP32)
out = t.dim
```

Result example:

```python
Output data out: 3
```
