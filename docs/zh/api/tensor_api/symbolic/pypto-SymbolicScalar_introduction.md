# pypto.SymbolicScalar简介

SymbolicScalar用于实现数据的动态表达，比如Tensor运行时实际传入的Shape、Tensor运行时实际的数值，以及基于运行时数据产生的算术运算表达。

## 类型别名SymInt

SymInt是类型别名，等价于Union[int, SymbolicScalar]，用于标注那些既接受Python整数、又接受SymbolicScalar的参数。它出现在pypto.loop、pypto.loop_unroll、pypto.cond、pypto.is_loop_begin、pypto.is_loop_end、Tensor.shape、pypto.tril、pypto.triu等接口的类型签名中。

SymInt仅用于类型标注，不是可调用的运行时对象：

- 传入int：走静态值路径，用于编译期即可确定的取值，例如固定的循环次数或固定的对角线偏移。
- 传入SymbolicScalar：走符号化路径，取值在运行时才确定，例如pypto.loop返回的循环索引，或由张量shape构造的表达式。

## 整除与取模运算符

SymbolicScalar支持`+`、`-`、`*`、`//`、`%`等算术运算符，运算结果仍为SymbolicScalar。其中`//`和`%`遵循C++整除语义：商向零截断，余数的符号与被除数相同，与Python对负数的向下取整语义不同。两侧操作数或右侧为Python int时规则相同。

示例如下：

```python
a = pypto.SymbolicScalar(-7)
a // 2    # -3，Python原生int运算结果为-4
a % 2     # -1，Python原生int运算结果为1
```

`//`和`%`主要用于Tensor索引、循环边界和shape计算，此时操作数通常为非负，两种语义结果一致。禁止对负数使用`//`和`%`；若业务上需要Python的向下取整语义，请先在Python侧用int完成计算，再构造SymbolicScalar。
