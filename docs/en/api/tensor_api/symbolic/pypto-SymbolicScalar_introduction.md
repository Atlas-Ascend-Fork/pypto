# pypto.SymbolicScalar Overview

SymbolicScalar is used to enable dynamic representation of data, such as the shape and value of a tensor at the runtime, and arithmetic expressions derived from runtime data.

## Floor Division and Modulo Operators

SymbolicScalar supports arithmetic operators such as `+`, `-`, `*`, `//` and `%`, and the result is still a SymbolicScalar. `//` and `%` follow C++ integer division semantics: the quotient is truncated toward zero and the remainder takes the sign of the dividend, which differs from Python's floor semantics for negative operands. The rule is the same whether both operands are SymbolicScalar or the right operand is a Python int.

The following is an example:

```python
a = pypto.SymbolicScalar(-7)
a // 2    # -3, while native Python int arithmetic gives -4
a % 2     # -1, while native Python int arithmetic gives 1
```

`//` and `%` are mainly used for tensor indexing, loop bounds and shape calculation, where the operands are usually non-negative and both semantics agree. Do not apply them to negative operands. If Python floor semantics are required, compute the value with Python int first and then construct the SymbolicScalar.
