# pypto_pro.interop.export_device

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

将PyPTO Pro SIMD Kernel导出为供外部调度器调用的单逻辑block设备函数。接口在Host侧运行IR解析、优化和CCE代码生成，返回设备侧C++源码、入口符号和调用所需的元数据。

## 函数原型

```python
pypto_pro.interop.export_device(
    kernel: object,
    *,
    shapes: Mapping[str, Sequence[int]],
    arch: str = "3510",
) -> DeviceCallable
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| kernel | 输入 | 通过`@pypto_pro.language.jit`定义的SIMD Kernel对象，直接传入函数名。 |
| shapes | 输入 | 从Tensor形参名到具体shape的映射。必须覆盖所有Tensor形参，包括已声明固定shape的形参。shape须与声明的rank和固定维度一致，共享同一动态维度的形参须给出相同的维度大小。无Tensor形参时传入`{}`。 |
| arch | 输入 | 目标架构，仅支持`"3510"`，默认值为`"3510"`。若Kernel已指定目标架构，则须一致。 |

## 返回值说明

返回`DeviceCallable`对象，包含以下字段。

| 字段 | 类型 | 说明 |
|---|---|---|
| source | `str` | 设备侧C++源码。 |
| symbol | `str` | 在`source`中定义的设备函数入口符号。 |
| parameters | `tuple[DeviceParameter, ...]` | 按原Kernel形参声明顺序排列的参数描述。 |
| cores | `tuple[str, ...]` | 调用需要的执行引擎。`aic`表示Cube，`aiv`表示Vector。 |
| headers | `tuple[tuple[str, bytes], ...]` | 源码依赖的PyPTO Pro头文件，每项为文件名和文件内容。 |
| compiler_version | `str` | 生成源码的PyPTO版本。 |
| abi_version | `int` | 导出接口的ABI版本，当前为`1`。 |

每个`DeviceParameter`包含原始形参名`name`、C++元素或标量类型`dtype`、具体形状`shape`和访问方向`access`。Tensor的`access`为`read`、`write`或`read_write`。按值传递的标量以`shape=None`和`access="scalar"`表示。

## 约束说明

- 导出的入口参数支持连续ND Tensor和按值传递的标量。传入Tensor视图首元素的指针，并按`parameters`中的顺序传递实参。
- Kernel须为普通SIMD入口。不支持启动时特化、TilingData、设备打印或dump、动态UB、跨block全局同步及任务间提前启动协议。
- 调用方使用CANN提供的毕昇编译器编译`source`。编译时须能找到PTO虚拟指令集头文件和`headers`返回的PyPTO Pro头文件。每份导出的`source`单独作为一个设备侧C++翻译单元编译。
- 调用方调度一个逻辑block，等待参与核完成、设备流水线排空，并确保Tensor写入对后继可见，再发布任务完成信号。

## 调用示例

```python
import pypto_pro.language as pl
from pypto_pro.interop import export_device


@pl.jit(auto_mutex=False)
def copy_first_element(
    src: pl.Tensor[[1, 64], pl.DT_FP32],
    dst: pl.Tensor[[1, 64], pl.DT_FP32],
):
    with pl.section_vector():
        value = pl.getval(src, 0)
        pl.setval(dst, 0, value)


artifact = export_device(copy_first_element, shapes={"src": (1, 64), "dst": (1, 64)})
assert [param.access for param in artifact.parameters] == ["read", "write"]
```
