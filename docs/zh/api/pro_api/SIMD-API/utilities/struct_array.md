# pypto_pro.language.struct_array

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

声明一块存有N个相同结构体的Kernel局部存储，通过arr[i]按索引访问。槽位布局由关键字参数按书写顺序推导。整个数组是单次分配：声明时不会产生逐槽临时对象，也没有拷贝。

## 语义说明

- **槽位是存储引用**：ref = arr[i]引用该槽位的存储，ref.field = v写入该槽位，通过arr[i]可见。索引在引用形成时被捕获：之后修改索引变量不会改变ref指向的槽位。
- **具名元素类型**：所有元素共享一个由名称和字段布局确定的具名结构体类型。同一函数内对同名pypto_pro.language.struct_array调用必须推导出相同布局，冲突布局会被拒绝。
- **标量快照**：读取标量字段时在读取点取值。
- **初始化**：每个槽位都用关键字中的值初始化，之后可在分支和循环内读写字段。
- **生命周期**：数组在整个Kernel内存活。在循环内创建的数组只在该循环的一次迭代内存活，对它的槽位引用不得被带到后续迭代中，也不得在循环结束后使用。

## 函数原型

```python
pypto_pro.language.struct_array(
    size: int,
    *args: Any,
    **kwargs: Any,
) -> Any
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| size | 输入 | 数组长度。<br>- 必须是编译时常量正整数。 |
| \*args | 输入 | 结构体类型名。必须且只能传入一个字符串常量。该名称只能包含字母、数字和下划线，不能以数字开头，且不能是C++关键字。 |
| \*\*kwargs | 输入 | 结构体成员变量，以field=value形式传入，至少指定一个成员变量。不支持通过字典展开参数，例如struct_array(2, "run_info", \*\*fields)。<br>- 成员变量名称不可重复。<br>- 成员变量名称只能包含字母、数字和下划线，不能以数字开头，且不能是C++关键字。<br>- 成员变量仅支持如下类型：<br>&nbsp;&nbsp;- **标量**：初始值支持整数、浮点数、布尔值或Scalar表达式。非字面量必须与字段dtype完全一致；字面量会采用字段dtype（越界字面量会被拒绝）。<br>&nbsp;&nbsp;- **一维标量数组**：一维非空标量数组，数组长度和元素类型必须在编译期确定，元素必须为同一数据类型。不支持将嵌套的具名结构体（通过make_tuple、struct创建）作为成员变量。<br>- 标量字段通过arr[i].field = value写入，数组字段元素通过arr[i].field[index] = value写入；槽位的数组字段也可以用一个匹配的列表字面量整体赋值。 |

## 约束说明

- 槽位引用之间的赋值是引用别名；需要聚合的独立副本时使用pypto_pro.language.copy。
- inline helper返回结构体数组时返回的是该数组的引用，调用方共享其存储，而不是得到独立副本；需要独立副本时使用pypto_pro.language.copy。结构体数组直接或嵌套出现在inline helper返回的值元组中时，同样按引用返回。跨if/else或循环把槽位引用重新绑定到各路径各自新建的存储是支持的。
- 值元组可以解包（元素在解析期绑定），常量下标可在编译期折叠后读取；通过运行期下标（如t[i]）从值元组中取出槽位引用会被拒绝。需要简单的聚合环形缓冲时，改用pypto_pro.language.array声明结构体数组。
- 通过下标访问结构体数组元素或一维数组字段元素时，下标必须在对应数组的有效索引范围内。
- 数组不得包含指针字段，包含指针字段的数组不能拷贝。

## 返回值说明

返回该结构体数组的存储引用。每个槽位内可通过arr[i].field访问标量字段、arr[i].field[j]访问数组字段元素。

## 调用示例

### 按索引读写字段

```python
import pypto_pro.language as pl


@pl.jit()
def struct_array_kernel(out: pl.Tensor[[4], pl.DT_INT32]):
    # 创建 2 槽结构体数组：标量字段 + 数组字段
    run_infos = pl.struct_array(2, "run_info", batch_id=0, innerS1Realsize=[0, 0, 0, 0])

    # 按索引修改标量字段
    run_infos[0].batch_id = 7
    run_infos[1].batch_id = 9

    # 按索引修改数组字段元素
    run_infos[0].innerS1Realsize[3] = 128
    run_infos[1].innerS1Realsize[1] = 64

    # 读回数组字段元素并输出
    with pl.section_vector():
        pl.setval(out, 0, run_infos[0].batch_id)
        pl.setval(out, 1, run_infos[1].batch_id)
        pl.setval(out, 2, run_infos[0].innerS1Realsize[3])
        pl.setval(out, 3, run_infos[1].innerS1Realsize[1])
```

### 循环读写数组字段

```python
import pypto_pro.language as pl


@pl.jit()
def struct_array_field_kernel(out: pl.Tensor[[4], pl.DT_INT32]):
    # 创建 4 槽结构体数组，含数组字段
    run_infos = pl.struct_array(4, "run_info", batch_id=0, innerS1Realsize=[0, 0, 0, 0])

    with pl.section_vector():
        # 数组字段元素赋值（arr[i].field[j] = val）
        for i in pl.range(0, 4):
            run_infos[i].innerS1Realsize[0] = i * 100

        # 数组字段元素读取（arr[i].field[j]）
        for i in pl.range(0, 4):
            pl.setval(out, i, run_infos[i].innerS1Realsize[0])
```
