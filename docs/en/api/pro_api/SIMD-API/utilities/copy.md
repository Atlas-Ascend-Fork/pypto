# pypto_pro.language.copy

## Applicable Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Not supported
<!-- end id3 -->

## Description

Copies a struct or aggregate array into new kernel-local storage and returns a reference to the copy. Use it when an independent value is required: a plain assignment between aggregate variables aliases the same storage, while pypto_pro.language.copy allocates new storage.

## Prototype

```python
pypto_pro.language.copy(obj: Any, /) -> Any
```

## Parameters

| Parameter| Input/Output| Description|
|---|---|---|
| obj | Input| A storage reference to a struct or a fixed-size aggregate array, created through pypto_pro.language.struct, pypto_pro.language.struct_array, or pypto_pro.language.array whose element type is a struct or aggregate type; scalar-element arrays cannot be copied.|

## Constraints

- The argument must be an aggregate storage reference; scalars, Tensors, Tiles and value tuples are rejected.
- The copy owns independent storage: writes through the copy do not affect the source, and writes through the source do not affect the copy.
- Aggregates containing pointer fields cannot be copied.
- The copy lives for the whole kernel, or for one iteration of the loop that creates it; a reference to a copy created inside a loop must not leave that iteration.

## Return Value

Returns a reference to the newly allocated copy.

## Examples

```python
import pypto_pro.language as pl


@pl.jit()
def copy_kernel(out: pl.Tensor[[2], pl.DT_INT32]):
    with pl.section_vector():
        original = pl.struct("Ctx", value=1)
        snapshot = pl.copy(original)
        original.value = 7
        pl.setval(out, 0, original.value)   # 7
        pl.setval(out, 1, snapshot.value)   # 1, the copy is independent
```
