# ReduceMode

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

ReduceMode defines the execution mode of reduction operations. It is used to specify the reduction computation method in a multi-thread or multi-device environment to ensure the correctness and performance of the computation results.

## Prototype

```python
class ReduceMode(enum.Enum):
     ATOMIC_ADD = ...  # Atomic addition reduction. Atomic operations are used to ensure thread-safe data accumulation.
```
