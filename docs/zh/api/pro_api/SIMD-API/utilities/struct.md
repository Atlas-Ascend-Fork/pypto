# pypto_pro.language.struct

## 产品支持情况

<!-- npu="960" id4 -->
- Ascend 960DT系列产品：支持
<!-- end id4 -->
<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：不支持
<!-- end id3 -->

## 功能说明

声明一个具名结构体类型，并创建该类型的一个Kernel局部实例。字段布局由关键字参数按书写顺序推导。结构体用于组织批次号、块号、地址偏移等少量元数据，也是Pipeline各stage之间以及通过SSBUF传递一组标量的推荐方式。

pypto_pro.language.struct有两种用法：作为装饰器时把类注册为具名类型（参见[pypto_pro.language.struct（装饰器形式）](./struct_decl.md)）；带字符串名调用时按本节说明创建实例。

## 语义说明

- **具名类型**：类型由名称和有序字段布局共同确定。pypto_pro.language.struct("A", x=0)与pypto_pro.language.struct("B", x=0)是不同类型。同一函数内对同名结构体调用必须推导出相同布局，冲突布局会被拒绝。
- **值是存储引用**：结构体变量表示Kernel局部存储，而不是可拷贝的值。t = s让t引用同一份存储，通过t.x写入后，从s.x可读到更新后的值。需要独立副本时使用pypto_pro.language.copy(s)。
- **标量快照**：读取标量字段时在读取点取值，之后对字段的写入不会改变已经读出的值。
- **先写后读**：结构体存储未初始化，字段必须写入后再读取；读取未写入的字段会得到未定义值，编译器不做初始化检查。分支合流和循环不会推断字段的初始化状态（参见[数组文档](./array.md)）。
- **生命周期**：存储在整个Kernel内存活。在循环内创建的存储只在该循环的一次迭代内存活，对它的引用不得被带到后续迭代中，也不得在循环结束后使用。
- **控制流**：可以在分支和循环内读写字段。结构体赋值、参数传递和helper返回都是引用语义；inline helper返回结构体时返回的是同一份存储的引用，因此通过返回值写入后，也能通过实参或创建该结构体的变量读到。需要独立副本时使用pypto_pro.language.copy(helper(...))。结构体直接或嵌套出现在inline helper返回的值元组中时，同样按引用返回。变量可以跨分支/迭代重新绑定到位于其他存储上的结构体，合流后它指向被选中的那一份存储。

## 函数原型

```python
pypto_pro.language.struct(
    *args: Any,
    **kwargs: Any,
) -> Any
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| \*args | 输入 | 结构体类型名。必须且只能传入一个字符串常量。该名称只能包含字母、数字和下划线，不能以数字开头，且不能是C++关键字。 |
| \*\*kwargs | 输入 | 结构体成员变量，以field=value形式传入，至少指定一个成员变量。不支持通过字典展开参数，例如struct("run_info", \*\*fields)。<br>- 成员变量名称不可重复。<br>- 成员变量名称只能包含字母、数字和下划线，不能以数字开头，且不能是C++关键字。<br>- 成员变量仅支持如下类型：<br>&nbsp;&nbsp;- **标量**：初始值支持整数、浮点数、布尔值或Scalar表达式。非字面量必须与字段dtype完全一致；字面量会采用字段dtype（越界字面量会被拒绝）。<br>&nbsp;&nbsp;- **一维标量数组**：一维非空标量数组，数组长度和元素类型必须在编译期确定，元素必须为同一数据类型。不支持将嵌套的具名结构体（通过make_tuple、struct创建）作为成员变量。<br>- 标量字段通过s.field = value写入，数组字段元素通过s.field[index] = value写入；也可以用一个匹配的列表字面量整体赋值，例如s.offsets = [1, 2, 3, 4]。 |

## 约束说明

- 结构体不能由元组或另一个结构体初始化。结构体变量之间的赋值是引用别名；需要独立副本时使用pypto_pro.language.copy。
- 需要独立副本时用pypto_pro.language.copy包裹inline helper的调用；跨if/else或循环重新绑定结构体变量的规则详见[语义说明](#语义说明)中的“控制流”项。
- helper返回的值元组可以解包（元素在解析期绑定），常量下标（如t[0]）可在编译期折叠后读取；通过运行期下标（如t[i]）从值元组中取出结构体引用会被拒绝。需要一组聚合构成的环形缓冲时，改用pypto_pro.language.array声明结构体数组。
- 通过下标访问一维数组字段元素时，下标必须在该字段的有效索引范围内。
- 含指针字段的结构体可以声明，但不能构造或拷贝。

## 返回值说明

返回该具名结构体实例的存储引用。

## 调用示例

### 循环读写数组字段

```python
import pypto_pro.language as pl


@pl.jit()
def struct_field_kernel(out: pl.Tensor[[5], pl.DT_INT32]):
    # 创建带数组字段的结构体
    s = pl.struct("RunInfo", batch_id=0, offsets=[0, 0, 0, 0])

    with pl.section_vector():
        # 数组字段元素赋值（s.arr_field[idx] = val）
        s.offsets[0] = 10
        s.offsets[1] = 20
        s.offsets[2] = 30
        s.offsets[3] = 40

        # 数组字段元素读取（s.arr_field[idx]）
        total = 0
        for i in pl.range(0, 4):
            total = total + s.offsets[i]
        pl.setval(out, 0, s.offsets[0])
        pl.setval(out, 1, s.offsets[3])
        pl.setval(out, 2, total)
        pl.setval(out, 3, s.batch_id)
        pl.setval(out, 4, s.offsets[1] + s.offsets[2])
```
