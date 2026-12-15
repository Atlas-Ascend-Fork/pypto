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

Declares a named struct type and creates a kernel-local instance of it. The field layout is determined at compile time. The field declaration order is consistent with the keyword argument order, and can be used to organize a small amount of metadata such as batch numbers, block numbers, and address offsets. Structs are also the recommended way to pass a set of scalars between Pipeline stages or through SSBUF.

The decorator form is documented in [pypto_pro.language.struct (decorator form)](./struct_decl.md).

## Semantics

- **Named type**: a type is determined by its name and ordered field layout. pypto_pro.language.struct("A", x=0) and pypto_pro.language.struct("B", x=0) are different types. Calls with the same name in one function must infer the same layout; conflicting layouts are rejected.
- **Values are storage references**: a struct variable represents kernel-local storage, not a copyable value. t = s makes t reference the same storage, so a write through t.x is visible at s.x. Use pypto_pro.language.copy(s) when an independent copy is required.
- **Scalar snapshot**: reading a scalar field takes its value at the read point; later writes to the field do not change an already-read value.
- **Write before read**: struct storage is uninitialized; a field must be written before it is read, and reading an unwritten field yields an undefined value. The compiler does not check initialization or infer initialization state across branches and loops (see the [array documentation](./array.md)).
- **Lifetime**: storage lives for the whole kernel. Storage created inside a loop lives for one iteration of that loop, so a reference to it must not be carried into a later iteration or used after the loop.
- **Control flow**: fields may be read and written inside branches and loops. Struct assignment, argument passing and helper return are reference semantics: an inline helper returning a struct returns a reference to the same storage, so a write through the returned value is also visible through the argument or through the variable the struct was created from. Use pypto_pro.language.copy(helper(...)) when an independent copy is required. A struct that appears directly in a value tuple returned from an inline helper, or nested at any depth inside one, is returned by reference as well. A variable may be re-bound across branches or iterations to a struct on other storage; after the merge it refers to whichever storage was selected.

## Prototype

```python
pypto_pro.language.struct(
    *args: Any,
    **kwargs: Any,
) -> Any
```

## Parameters

| Parameter| Input/Output| Description|
|---|---|---|
| \*args | Input| Struct type name. Only one string constant can and must be passed. The name can contain only letters, digits, and underscores, cannot start with a digit, and cannot be a C++ keyword.|
| \*\*kwargs | Input| Struct member variables, passed in the form field=value. At least one member variable must be specified. Expanding parameters through a dictionary is not supported, for example, struct("run_info", \*\*fields).<br>- Member variable names must not be duplicated.<br>- Member variable names can contain only letters, digits, and underscores, cannot start with a digit, and cannot be a C++ keyword.<br>- Member variables support only the following types:<br>&nbsp;&nbsp;- **Scalar**: The initial value supports integers, floating-point numbers, booleans, or Scalar expressions. Non-literal values must match the field dtype exactly; literals adopt the field dtype (out-of-range literals are rejected).<br>&nbsp;&nbsp;- **One-dimensional scalar array**: A one-dimensional non-empty scalar array. The array length and element type must be determined at compile time, and the elements should be of the same data type. Nested named structs (created through make_tuple or struct) are not supported as member variables.<br>- The value of a scalar member variable can be modified through arr.field = value, and array member variables can be read and written through arr.field[index]. A matching list literal may also assign a whole array field, for example s.offsets = [1, 2, 3, 4].|

## Constraints

- A struct cannot be initialized from a tuple or another struct. Assigning one struct variable to another aliases the same storage; use pypto_pro.language.copy when an independent copy is required.
- Wrap an inline helper call in pypto_pro.language.copy to get an independent copy of the returned struct; for re-binding a struct variable across if/else or loops, see the "Control flow" item under [Semantics](#semantics).
- A value tuple returned by an inline helper can be unpacked (elements bind at parse time), and a constant subscript such as t[0] can be folded at compile time; a dynamic subscript such as t[i] that would extract a struct reference is rejected. To build a ring buffer of aggregates, declare a struct array with pypto_pro.language.array.
- A struct may declare a pointer field, but cannot be constructed or copied when it contains one.
- When accessing elements of a one-dimensional array field by subscript, the subscript must be within the valid index range of that field.

## Return Value

Returns the storage reference of the named struct instance.

## Examples

### Reading and Writing Array Fields in a Loop

```python
import pypto_pro.language as pl


@pl.jit()
def struct_field_kernel(out: pl.Tensor[[5], pl.DT_INT32]):
    # Create a struct with an array field.
    s = pl.struct("RunInfo", batch_id=0, offsets=[0, 0, 0, 0])

    with pl.section_vector():
        # Assign a value to an array field element (s.arr_field[idx] = val).
        s.offsets[0] = 10
        s.offsets[1] = 20
        s.offsets[2] = 30
        s.offsets[3] = 40

        # Read an array field element (s.arr_field[idx]).
        total = 0
        for i in pl.range(0, 4):
            total = total + s.offsets[i]
        pl.setval(out, 0, s.offsets[0])
        pl.setval(out, 1, s.offsets[3])
        pl.setval(out, 2, total)
        pl.setval(out, 3, s.batch_id)
        pl.setval(out, 4, s.offsets[1] + s.offsets[2])
```
