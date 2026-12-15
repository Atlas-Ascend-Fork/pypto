# pypto_pro.language.make_tuple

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

Creates a compile-time named tuple that aggregates multiple IR variables by field name. Field access is resolved to the corresponding original value at compile time, without allocating storage or incurring runtime overhead.

The named tuple is a **value tuple**: immutable, with no named type; its fields are the expressions written when it is constructed. In contrast, [pypto_pro.language.struct](./struct.md) creates a kernel-local **storage reference**: named, mutable, and addressable through field writes, and can be used to pass data across Pipelines.

## Prototype

```python
pypto_pro.language.make_tuple(**kwargs: Any) -> Any
```

## Parameters

| Parameter| Input/Output| Description|
|---|---|---|
| \*\*kwargs | Input| Named fields, passed in the form field=value, with at least one field specified. Field names must be valid identifiers. Field values support value expressions resolvable within the Kernel, including Python scalar values, Kernel scalar expressions, Tensor, Tile, Ptr, and Python tuples composed of these values, such as (tile0, tile1). Positional arguments are not supported, nor is expanding arguments through a dictionary, such as make_tuple(\*\*fields).|

## Constraints

A value tuple returned from an inline helper keeps the references it contains: every struct or array reference in it, directly or at any nesting depth, still refers to the same storage as inside the helper, and the returned tuple is an alias of that storage. A tuple constructed in the caller also merely aliases the storage of its elements. A value tuple carrying such references can be live across a control-flow merge, and its references still point to the selected storage; a value tuple can be unpacked (elements bind at parse time), and a constant subscript such as t[0] can be folded at compile time, while extracting a struct or array reference through a dynamic subscript such as t[i] is rejected. A helper with multiple or conditional exits may return a value tuple directly. To build a ring buffer of aggregates, use pypto_pro.language.array instead.

### Use Cases

- When a function returns multiple values, you can aggregate multiple Tiles or variables and return them.
- You can aggregate logically related variables and access them by field name.
- You can aggregate multiple Tiles in a ping-pong buffer and access them by field name.

### Differences from pypto_pro.language.struct

- Use pypto_pro.language.struct when data needs to be passed across pipelines, for example, when communicating through SSBUF, or when fields must be modified after construction.
- Use pypto_pro.language.make_tuple when only immutable variables need to be aggregated within the same pipeline.
- t = (s,) packs a struct reference into a value tuple; t only aliases the storage of s, and a constant subscript such as t[0].field remains readable through constant folding.

## Return Value

Returns a named tuple object containing all named fields.

## Examples

### Creating a Named Tuple and Accessing Fields

```python
import pypto_pro.language as pl

# Scenario 1: Scalar field packing + field access
@pl.jit()
def tuple_scalar_kernel(
    out: pl.Tensor[[2], pl.DT_INT32],
):
    s = pl.struct("TScalar", a=11, b=22)
    with pl.section_vector():
        t = pl.make_tuple(first=s.a, second=s.b)
        pl.setval(out, 0, t.first + t.second)
        pl.setval(out, 1, t.second - t.first)
# Scenario 2: Packing inside a for loop + struct field relay
@pl.jit()
def tuple_in_loop_kernel(
    out: pl.Tensor[[1], pl.DT_INT32],
):
    acc = pl.struct("LoopT", v=0, cur=0)
    with pl.section_vector():
        for i in pl.range(0, 4):
            acc.cur = i
            t = pl.make_tuple(x=acc.cur, y=acc.cur * 10)
            acc.v = acc.v + t.x + t.y
        pl.setval(out, 0, acc.v)
```
