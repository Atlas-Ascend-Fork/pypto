# pypto_pro.language.struct_array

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

Declares kernel-local storage for N identical structs accessed by index. The slot layout is inferred from the keyword argument order. The whole array is one allocation: declaration creates no per-slot temporary objects and performs no copies.

## Semantics

- **A slot is a storage reference**: ref = arr[i] references that slot's storage; ref.field = v writes the slot and is visible through arr[i]. The index is captured when the reference is formed: changing the index variable later does not retarget ref.
- **Named element type**: all elements share one named struct type determined by the name and field layout. Calls to pypto_pro.language.struct_array with the same name in one function must infer the same layout; conflicting layouts are rejected.
- **Scalar snapshot**: reading a scalar field takes its value at the read point.
- **Initialization**: every slot is initialized with the keyword values; its fields can then be read and written inside branches and loops.
- **Lifetime**: the array lives for the whole kernel. An array created inside a loop lives for one iteration of that loop, so a slot reference to it must not be carried into a later iteration or used after the loop.

## Prototype

```python
pypto_pro.language.struct_array(
    size: int,
    *args: Any,
    **kwargs: Any,
) -> Any
```

## Parameters

| Parameter| Input/Output| Description|
|---|---|---|
| size | Input| Array length.<br>- The value must be a compile-time constant positive integer.|
| \*args | Input| Struct type name. Only one string constant can and must be passed. The name can contain only letters, digits, and underscores, cannot start with a digit, and cannot be a C++ keyword.|
| \*\*kwargs | Input| Struct member variables, passed in the form field=value. At least one member variable must be specified. Expanding parameters through a dictionary is not supported, for example, struct_array(2, "run_info", \*\*fields).<br>- Member variable names must not be duplicated.<br>- Member variable names can contain only letters, digits, and underscores, cannot start with a digit, and cannot be a C++ keyword.<br>- Member variables support only the following types:<br>&nbsp;&nbsp;- **Scalar**: The initial value supports integers, floating-point numbers, booleans, or Scalar expressions. Non-literal values must match the field dtype exactly; literals adopt the field dtype (out-of-range literals are rejected).<br>&nbsp;&nbsp;- **One-dimensional scalar array**: A one-dimensional non-empty scalar array. The array length and element type must be determined at compile time, and the elements should be of the same data type. Nested named structs (created through make_tuple or struct) are not supported as member variables.<br>- The value of a scalar member variable can be modified through arr[i].field = value, and an array member variable can be read from or written to through arr[i].field[index]. A matching list literal may also assign a whole array field of a slot.|

## Constraints

- Assigning one slot reference to another aliases the same storage; use pypto_pro.language.copy when an independent copy of the aggregate is required.
- An inline helper returning a struct array returns a reference to that array, so the caller shares its storage instead of getting an independent copy; use pypto_pro.language.copy for an independent copy. A struct array that appears directly in a value tuple returned from an inline helper, or nested at any depth inside one, is returned by reference as well. Re-binding a slot reference across if/else or loops to storage created on each path is supported.
- A value tuple can be unpacked (elements bind at parse time), and a constant subscript can be folded at compile time; extracting a slot reference from a value tuple through a dynamic subscript such as t[i] is rejected. To build a simple ring buffer of aggregates, use pypto_pro.language.array instead.
- Arrays must not contain pointer fields; an array containing a pointer field cannot be copied.
- When accessing an element of a struct array or a one-dimensional array field through a subscript, the subscript must be within the valid index range of the corresponding array.

## Return Value

Returns the storage reference of the struct array. For each slot, the scalar field can be accessed through arr[i].field, and the array field element can be accessed through arr[i].field[j].

## Examples

### Reading and Writing Fields by Index

```python
import pypto_pro.language as pl


@pl.jit()
def struct_array_kernel(out: pl.Tensor[[4], pl.DT_INT32]):
    # Create a 2-slot struct array: scalar field + array field.
    run_infos = pl.struct_array(2, "run_info", batch_id=0, innerS1Realsize=[0, 0, 0, 0])

    # Modify the scalar field by index.
    run_infos[0].batch_id = 7
    run_infos[1].batch_id = 9

    # Modify the array field element by index.
    run_infos[0].innerS1Realsize[3] = 128
    run_infos[1].innerS1Realsize[1] = 64

    # Read back the array field element and output it.
    with pl.section_vector():
        pl.setval(out, 0, run_infos[0].batch_id)
        pl.setval(out, 1, run_infos[1].batch_id)
        pl.setval(out, 2, run_infos[0].innerS1Realsize[3])
        pl.setval(out, 3, run_infos[1].innerS1Realsize[1])
```

### Reading and Writing Array Fields in a Loop

```python
import pypto_pro.language as pl


@pl.jit()
def struct_array_field_kernel(out: pl.Tensor[[4], pl.DT_INT32]):
    # Create a 4-slot struct array with an array field.
    run_infos = pl.struct_array(4, "run_info", batch_id=0, innerS1Realsize=[0, 0, 0, 0])

    with pl.section_vector():
        # Assign a value to an array field element (arr[i].field[j] = val).
        for i in pl.range(0, 4):
            run_infos[i].innerS1Realsize[0] = i * 100

        # Read an array field element (arr[i].field[j]).
        for i in pl.range(0, 4):
            pl.setval(out, i, run_infos[i].innerS1Realsize[0])
```
