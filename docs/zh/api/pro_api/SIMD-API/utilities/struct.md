# pypto_pro.language.struct

## 产品支持情况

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

声明一个具名结构体类型，并创建该类型的一个kernel局部实例。字段布局由关键字参数按书写顺序推导。结构体用于组织批次号、块号、地址偏移等少量元数据，也是pipeline各stage之间以及通过SSBUF传递一组标量的推荐方式。

pypto_pro.language.struct有两种用法：作为装饰器时把类注册为具名类型（参见[pypto_pro.language.struct_decl](./struct_decl.md)）；带字符串名调用时按本节说明创建实例。

## 语义说明

- **具名类型**：类型由名称和有序字段布局共同确定。pypto_pro.language.struct("A", x=0)与pypto_pro.language.struct("B", x=0)是不同类型。同一函数内对同名结构体调用必须推导出相同布局，冲突布局会被拒绝。
- **值是存储引用**：结构体变量表示kernel局部存储，而不是可拷贝的值。t = s让t引用同一份存储，通过t.x写入会从s.x读到。需要独立副本时使用pypto_pro.language.copy(s)。
- **标量快照**：读取标量字段时在读取点取值，之后对字段的写入不会改变已经读出的值。
- **先写后读**：标量字段必须写入后再读取。分支合流后，只有所有分支都写入的字段才算已初始化；循环中只有循环开始前已写入的字段（或常量非空循环中每次迭代都写入的字段）才能读取。读取未初始化字段会在编译期被诊断；检查覆盖本地结构体的直接字段，包括跨分支、循环和helper返回合并的引用；不诊断嵌套结构体字段的读取，数组元素不参与字段级检查（参见数组文档）。
- **生命周期**：存储存在于pypto_pro.language.struct(...)出现的语法作用域内，引用不得逃逸该作用域。
- **控制流**：可以在分支和循环内读写字段。结构体赋值和参数传递是引用语义；inline helper返回结构体时按值返回，每次return都把结果拷贝到调用方持有的独立存储。跨分支/迭代把变量重新绑定到另一个结构体实例时，仅当两侧引用指向同一存储根才支持；每个分支各自新建结构体（fresh-storage合流）会被诊断拒绝，因为那需要一次隐式拷贝。
- **不支持指针字段**：含指针字段的结构体、数组以及这类聚合的拷贝暂不支持。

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
- 跨if/else或循环重新绑定结构体变量时，仅支持同根引用；每条路径各自新建结构体（fresh-storage合流）会在编译期被拒绝。inline helper返回结构体时按值返回：每次return都会把结果拷贝到调用方持有的独立存储，修改返回值不会影响原存储。
- 不支持从运行期值元组中取出结构体引用：helper返回的结构体元组解包、对运行期元组取下标都会被拒绝；编译期常量元组的常量下标（如t[0]）可在编译期折叠后读取。需要一组聚合构成的环形缓冲时，改用pypto_pro.language.array声明结构体数组。
- 通过下标访问一维数组字段元素时，下标必须在该字段的有效索引范围内。
- 结构体不得包含指针字段，包含指针字段的结构体不能拷贝。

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
