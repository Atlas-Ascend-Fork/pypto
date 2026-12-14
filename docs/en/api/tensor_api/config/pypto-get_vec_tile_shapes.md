# pypto.get\_vec\_tile\_shapes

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

Obtains the TileShape size in vector computation.

## Prototype

```python
get_vec_tile_shapes() -> List[int]
```

## Parameters

void

## Return Value

Returns the TileShape size of each dimension.

## Constraints

None

## Examples

```python
pypto.get_vec_tile_shapes()
```
