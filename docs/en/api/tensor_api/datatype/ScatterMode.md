# ScatterMode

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

ScatterMode defines the reduction mode of the scatter function.

## Prototype

```python
class ScatterMode(enum.Enum):
     NONE = ...     # Data movement only.
     ADD = ...      # Addition mode.
     MULTIPLY = ... # Multiplication mode
```
