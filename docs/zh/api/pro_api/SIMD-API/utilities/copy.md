# pypto_pro.language.copy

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

把结构体或数组拷贝到新的Kernel局部存储，并返回副本的引用。需要独立值时应使用它：引用变量之间的普通赋值是共享同一份存储的别名，而pypto_pro.language.copy会分配新的存储。

## 函数原型

```python
pypto_pro.language.copy(obj: Any, /) -> Any
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| obj | 输入 | 结构体或定长数组的存储引用，通过pypto_pro.language.struct、pypto_pro.language.struct_array或pypto_pro.language.array创建；标量元素数组和聚合元素数组均支持。 |

## 约束说明

- 参数必须是结构体或数组存储引用；标量、Tensor、Tile和值元组会被拒绝。
- 副本拥有独立存储：通过副本写入不影响源对象，反之亦然。
- 含指针字段的结构体或数组暂不支持拷贝。
- 副本在整个Kernel内存活；在循环内创建的副本只在该循环的一次迭代内存活，对它的引用不得离开该迭代。

## 返回值说明

返回新分配副本的引用。

## 调用示例

```python
import pypto_pro.language as pl


@pl.jit()
def copy_kernel(out: pl.Tensor[[2], pl.DT_INT32]):
    with pl.section_vector():
        original = pl.struct("Ctx", value=1)
        snapshot = pl.copy(original)
        original.value = 7
        pl.setval(out, 0, original.value)   # 7
        pl.setval(out, 1, snapshot.value)   # 1，副本独立
```
