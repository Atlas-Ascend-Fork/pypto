# pypto.Tensor.shape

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

Obtains the shapes of a tensor.

## Prototype

```python
shape(self) -> List[SymInt]
```

## Parameters

None

## Return Value

Returns the shape list of the tensor.

## Constraints

None

## Examples

```python
t = pypto.tensor((16, 32), pypto.DT_FP32)
out = t.shape
```

Result example:

```python
Output data out: [16, 32]
```
