# pypto_pro.language.struct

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

This page describes the decorator form of pypto_pro.language.struct. Applied as a decorator, it registers a plain class as a **named** struct type: the class name is the type name, and the annotated fields form the layout in declaration order. Calling the class (`Segment(...)`) allocates kernel-local storage and returns its reference.

The decorator form supports capabilities the call form does not: nested struct fields, multidimensional array fields, and struct arrays declared through pypto_pro.language.array(size, type=Segment).

## Prototype

```python
pypto_pro.language.struct(cls: type) -> type
```

The unified runtime entry is pypto_pro.language.struct(*args, **kwargs); the decorator form receives the decorated class and returns it unchanged. For the string-name call form see [pypto_pro.language.struct](./struct.md).

## Parameters

| Parameter| Input/Output| Description|
|---|---|---|
| cls | Input| The plain class to decorate. Its name is the struct type name; annotated fields form the layout in declaration order. Supported field annotations:<br>- Data type enum (for example pypto_pro.language.DT_UINT32): a scalar of that data type.<br>- pypto_pro.language.Array[N, T], pypto_pro.language.Array[(M, N), T]: fixed-size array; T may be a scalar, another declared struct, or a nested pypto_pro.language.Array.<br>- Another pypto_pro.language.struct class: nested struct; the nested class must be declared first.<br>- pypto_pro.language.Ptr[T]: pointer field (annotation only; constructing or copying a struct with pointer fields is not supported).<br>pypto_pro.language.Array[size, type] is an annotation helper: size is a positive compile-time integer or a dimension tuple, and type is one of the field types above.|

## Constraints

- The class name and every field name must be a valid identifier and must not be a C++ keyword.
- A field type must be written explicitly as a data type enum (for example pypto_pro.language.DT_UINT32), pypto_pro.language.Array, a pointer type, or another pypto_pro.language.struct class; Python built-in int and float are not accepted as field annotations.
- Struct types are nominal: two classes with identical layouts are still different types, and a declared struct is never interchangeable with a tuple.
- A nested struct must be declared before the class that uses it, so registration order is a valid C++ definition order.
- Re-registering the same name with a different layout is rejected.
- Instance fields are readable and writable (rec.tag = 7, rec.flags[0] = 1). An instance is a storage reference: alias = rec aliases the same storage; use [pypto_pro.language.copy](./copy.md) when an independent copy is required.
- Storage lives for the whole kernel, or for one iteration of the loop that creates it; a reference to storage created inside a loop must not leave that iteration. An inline helper returning an instance returns a reference to that instance, not a copy; use [pypto_pro.language.copy](./copy.md) when an independent copy is required. An instance that appears directly in a value tuple returned from an inline helper, or nested at any depth inside one, is returned by reference as well.

## Return Value

Returns the class (with the registered struct type attached).

## Examples

### Nested struct with an array field

```python
import pypto_pro.language as pl


@pl.struct
class Segment:
    src: pl.DT_UINT64
    retry: pl.DT_INT64
    ratio: pl.DT_FP32
    flags: pl.Array[8, pl.DT_UINT32]


@pl.struct
class SegmentPair:
    first: Segment
    second: Segment


@pl.jit()
def segment_kernel(out: pl.Tensor[[2], pl.DT_INT32]):
    with pl.section_vector():
        pair = SegmentPair()
        pair.first.src = 0x1000
        pair.first.flags[0] = 1
        pair.second.ratio = 0.5
        pl.setval(out, 0, pair.first.flags[0])
        pl.setval(out, 1, 2)
```

### Array of declared structs

```python
import pypto_pro.language as pl


@pl.struct
class Slot:
    tag: pl.DT_INT64


@pl.jit()
def slots_kernel(out: pl.Tensor[[2], pl.DT_INT64], index: pl.DT_INT64):
    with pl.section_vector():
        ring = pl.array(4, type=Slot)
        ring[0].tag = 10
        ring[1].tag = 20
        ref = ring[index]
        ref.tag = 30
        out[0] = ring[0].tag
        out[1] = ring[1].tag
```
