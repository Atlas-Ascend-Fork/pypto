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

本节说明[pypto_pro.language.struct](./struct.md)的装饰器形式。作为装饰器使用时，它把普通类注册为**具名**结构体类型：类名是类型名，带注解的字段按声明顺序构成布局。通过调用类（`Segment(...)`）创建实例，会分配Kernel局部存储并返回其引用。

装饰器形式支持调用形式不具备的能力：嵌套结构体字段、多维数组字段，以及通过pypto_pro.language.array(size, type=Segment)声明结构体数组。

基于装饰器声明的结构体，本页还涉及三类用法：通过[pypto_pro.language.sizeof](./sizeof.md)、[pypto_pro.language.alignof](./alignof.md)、[pypto_pro.language.offsetof](./offsetof.md)在Host侧查询布局；通过[pypto_pro.language.to_torch](./to_torch.md)、[pypto_pro.language.from_torch](./from_torch.md)在Host侧与连续张量互相转换；以及把结构体直接作为Kernel形参，按GM结构体指针传递。

## 函数原型

```python
pypto_pro.language.struct(cls: type) -> type
```

运行时统一入口为`pypto_pro.language.struct(*args, **kwargs)`；装饰器形式接收被装饰的类并返回该类本身，带字符串名的调用形式原型见[pypto_pro.language.struct](./struct.md)。

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| cls | 输入 | 被装饰的普通类。类名即结构体类型名，带注解的字段按声明顺序构成布局。字段注解支持：<br>- 数据类型枚举（例如pypto_pro.language.DT_UINT32）：该数据类型的标量。<br>- pypto_pro.language.Array[N, T]、pypto_pro.language.Array[(M, N), T]：定长数组；T可以是标量、另一个已声明结构体或嵌套的pypto_pro.language.Array。<br>- 另一个pypto_pro.language.struct类：嵌套结构体；被嵌套的类必须先声明。<br>- pypto_pro.language.Ptr[T]：指针字段（仅注解；Kernel局部构造或拷贝含指针字段的结构体暂不支持）。<br>pypto_pro.language.Array[size, type]是注解辅助类型：size是正编译期整数或维度元组，type是上述字段类型之一。 |

## 约束说明

- 类名和每个字段名必须是合法标识符，且不能是C++关键字。
- 字段类型必须显式写成数据类型枚举（如pypto_pro.language.DT_UINT32）、pypto_pro.language.Array、指针类型或另一个pypto_pro.language.struct类；Python内置的int、float不能作为字段注解。
- 结构体类型是具名的：即使布局完全相同，两个类也是不同类型；已声明结构体与元组永远不通用。
- 嵌套结构体必须先于使用它的类声明，因此注册顺序就是合法的定义顺序。
- 同名重复注册且布局不同会被拒绝。
- 实例字段可读写（rec.tag = 7、rec.flags[0] = 1）。实例是存储引用：alias = rec引用同一份存储；需要独立副本时使用[pypto_pro.language.copy](./copy.md)。
- 存储在整个Kernel内存活；在循环内创建的存储只在该循环的一次迭代内存活，对它的引用不得离开该迭代。inline helper返回实例时返回的是该实例的引用，而不是副本；需要独立副本时使用[pypto_pro.language.copy](./copy.md)。实例直接或嵌套出现在inline helper返回的值元组中时，同样按引用返回。
- 作为Kernel形参时，仅支持通过`pypto_pro.language.jit`装饰的eager AICore SIMD Kernel入口（Cube/Vector执行域）；Vector Function、inline helper的形参以及AICPU、SIMT Kernel不支持结构体参数。形参类型必须是显式通过`pypto_pro.language.struct`声明的类，继承该类的子类会被拒绝。
- 作为Kernel形参的启动实参必须是连续张量，字节数不少于`pypto_pro.language.sizeof`，地址按`pypto_pro.language.alignof`对齐，并与启动流位于同一设备。

## 返回值说明

返回该类（类上附带已注册的结构体类型信息）。

## 调用示例

### 带数组字段的嵌套结构体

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

### 已声明结构体的数组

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
