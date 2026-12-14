# pypto.unsqueeze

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

Adds a dimension to the input tensor.

## Prototype

```python
unsqueeze(input: Tensor, dim: int) -> Tensor
```

## Parameters

| Parameter | Input/Output| Description                                                                |
|---------|-----------|----------------------------------------------------------------------|
| input   | Input     | Source operand.<br>The supported data types are those supported by PyPTO. <br>Empty tensors are not supported. The shape size must not exceed 2147483647 (INT32_MAX).|
| dim     | Input     | Position (index) where the new dimension is inserted.<br>Negative indexes are supported.<br>The value must be within the range of [-input.dim - 1, input.dim].|

## Constraints

The input tensor does not support dynamic axes. That is, no axis in the shape of input can be marked as `pypto.DYNAMIC`.

## Return Value

Returns the output tensor with a new dimension of size 1 added at the dimension specified by dim. The output tensor shares data, and has identical attributes, with the input tensor.

## Examples

```python
x = pypto.tensor([2, 3], pypto.DT_FP32)
y = pypto.unsqueeze(x, 0)
```

Result example:

```python
Output data x: [[1, 2, 3],
            [4, 5, 6]]
Output data y: [[[1, 2, 3],
             [4, 5, 6]]]
```
