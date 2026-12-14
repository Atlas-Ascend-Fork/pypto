# ReLuType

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

ReLuType defines the mode of the ReLU activation function. It is used to enable the ReLU function.

## Prototype

```python
class ReLuType(enum.Enum):
     NO_RELU= ...  # Disable the ReLU function.
     RELU= ...     # Enable the ReLU function.
```
