# pypto.Tensor.format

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

Obtains the tensor format.

## Prototype

```python
format(self) -> TileOpFormat
```

## Parameters

None

## Return Value

TileOpFormat: Returns the tensor format.

## Constraints

This is a read-only attribute.

## Examples

```python
t = pypto.tensor((4, 4), pypto.DT_FP32, format=pypto.TileOpFormat.TILEOP_ND)
print(t.format)
```

Result example:

```text
Output: TileOpFormat.TILEOP_ND
```
