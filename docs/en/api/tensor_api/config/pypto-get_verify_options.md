# pypto.get\_verify\_options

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

Obtains the configured options of the precision debugging Verify feature.

## Prototype

```python
get_verify_options() -> Dict[str, Union[str, int, List[int], Dict[int, int]]]
```

## Parameters

None

## Return Value

Returns a dictionary containing the current settings of the precision debugging Verify feature.

## Constraints

None

## Examples

```python
pypto.get_verify_options()
```
