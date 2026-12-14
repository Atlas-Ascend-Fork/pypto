# pypto.experimental.get\_runtime\_options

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

Obtains the experimental configuration of the runtime in the current config.

## Prototype

```python
get_runtime_options() -> Dict[str, Union[str, int, List[int], Dict[int, int]]]
```

## Parameters

None

## Return Value

Returns a dict containing the experimental configuration of the runtime.

## Constraints

1. The return value is of the Dict type and contains the runtime configuration items of the runtime.
2. The types of different configuration items may vary, such as str, int, List[int], and List[str].

## Examples

```python
pypto.experimental.get_runtime_options()
```
