# vf.exp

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

该接口根据mask，对源操作数src进行按元素指数操作，将结果写入目的操作数dst。计算公式如下：

$$dst_i = e^{src_i}$$

## 函数原型

```python
exp(
    src, preg, /, *,
    mode: Optional[MergeMode] = None,
    precision: Optional[bool] = None,
    precision_mode: Optional[ExpPrecision] = None
) -> dst
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| src | 输入 | 源操作数，[reg_tensor](../basic_data_structures/reg_tensor.md)，源操作数src与目的操作数dst的数据类型保持一致。支持的数据类型为：DT_FP16、DT_FP32。 |
| preg | 输入 | [mask_reg](../basic_data_structures/mask_reg.md)。 |
| mode | 输入 | 可选，对应[MergeMode](../basic_data_structures/MergeMode.md)类型。<br>- pypto_pro.language.MergeMode.ZEROING（默认），preg未筛选的元素在dst中置0。<br>- pypto_pro.language.MergeMode.MERGING当前不支持。 |
| precision | 输入 | 可选，默认为False。设为True时，对指数运算结果中的次正规数进行补偿。该参数不改变计算精度模式。 |
| precision_mode | 输入 | 可选，指定指数运算的计算精度，类型为[ExpPrecision](../basic_data_structures/ExpPrecision.md)，默认为NORMAL。支持范围见[约束说明](#约束说明)。 |

## 约束说明

<!-- npu="950" id5 -->
- Ascend 950PR&950DT系列产品仅支持NORMAL。precision为False时，不进行次正规数补偿。
<!-- end id5 -->

<!-- npu="960" id6 -->
- Ascend 960DT系列产品支持NORMAL和HIGH。
    - HIGH模式下，DT_FP16输入按DT_FP32计算，DT_FP32输入保持原精度。次正规数补偿在DT_FP32精度下进行。
    - 计算结果转回DT_FP16时，按就近舍入规则取值，恰好居中时取末位为偶数的值。该转换启用饱和，使用全局饱和模式时以[全局设置](../basic_data_structures/SaturationFlagMode.md)为准。
    - precision为False时，NORMAL模式不进行次正规数补偿，HIGH模式仅在编译时未启用次正规数清零时进行补偿。
<!-- end id6 -->

## 返回值说明

返回dst目的操作数，[reg_tensor](../basic_data_structures/reg_tensor.md)，支持的数据类型和src中的说明一致。

## 调用示例

### 标准模式调用示例

```python
import os
import pypto_pro.language as pl
import torch
import torch_npu

@pl.vector_function
def example_vf(src_tile, dst_tile):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    reg_a = vf.load_align(src_tile, 0)
    reg_out = vf.exp(reg_a, preg)
    vf.store_align(dst_tile, reg_out, preg)

@pl.jit()
def example_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    tf = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    in_a_grp = pl.make_tile_group(type=tf, addrs=0x0, mutex_ids=[0])
    in_a = in_a_grp.current()
    t_out_grp = pl.make_tile_group(type=tf, addrs=0x100, mutex_ids=[1])
    t_out = t_out_grp.current()
    with pl.section_vector():
        pl.load(in_a, a, [0, 0])
        example_vf(in_a, t_out)
        pl.store(out, t_out, [0, 0])

def test_example():
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    device = f"npu:{device_id}"
    core_nums = 1
    torch.npu.set_device(device)
    a = torch.randn([1, 64], device=device, dtype=torch.float32)
    out = torch.empty([1, 64], device=device, dtype=torch.float32)
    example_kernel[None, core_nums](a, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, torch.exp(a), rtol=1e-5, atol=1e-5)

if __name__ == "__main__":
    test_example()
    print("PASSED")
```

### 次正规数补偿调用示例

```python
import os
import pypto_pro.language as pl
import torch
import torch_npu

@pl.vector_function
def example_vf(src_tile, dst_tile):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    reg_a = vf.load_align(src_tile, 0)
    reg_out = vf.exp(reg_a, preg, precision=True)
    vf.store_align(dst_tile, reg_out, preg)

@pl.jit()
def example_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
):
    tf = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
    in_a_grp = pl.make_tile_group(type=tf, addrs=0x0, mutex_ids=[0])
    in_a = in_a_grp.current()
    t_out_grp = pl.make_tile_group(type=tf, addrs=0x100, mutex_ids=[1])
    t_out = t_out_grp.current()
    with pl.section_vector():
        pl.load(in_a, a, [0, 0])
        example_vf(in_a, t_out)
        pl.store(out, t_out, [0, 0])

def test_example():
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    device = f"npu:{device_id}"
    core_nums = 1
    torch.npu.set_device(device)
    a = torch.linspace(-90, -87.5, 64, device=device, dtype=torch.float32).reshape(1, 64)
    out = torch.empty([1, 64], device=device, dtype=torch.float32)
    example_kernel[None, core_nums](a, out)
    torch.npu.synchronize()
    ref = torch.exp(a.cpu().double()).float().to(device)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=0)

if __name__ == "__main__":
    test_example()
    print("PASSED")
```

<!-- npu="960" id7 -->
### DT_FP16高精度计算（Ascend 960DT系列产品）

将0.0008转换为DT_FP16作为输入。指定HIGH后，按DT_FP32计算指数，再将结果舍入到DT_FP16。128个输出元素的值均为1.0009765625。

```python
import os
import torch
import torch_npu
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf


@pl.vector_function
def exp_high_vf(src, dst):
    preg = vf.create_mask(dtype=pl.DT_FP16)
    x = vf.load_align(src, 0)
    result = vf.exp(x, preg, precision_mode=pl.ExpPrecision.HIGH)
    vf.store_align(dst, result, preg)


@pl.jit(arch="9201", auto_mutex=True)
def exp_high_kernel(x: pl.Tensor[[1, 128], pl.DT_FP16],
                    y: pl.Tensor[[1, 128], pl.DT_FP16]):
    tt = pl.TileType(shape=[1, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    inputs = pl.make_tile_group(type=tt, addrs=[0], mutex_ids=[0])
    outputs = pl.make_tile_group(type=tt, addrs=[256], mutex_ids=[1])
    with pl.section_vector():
        src = inputs.next()
        dst = outputs.next()
        pl.load(src, x, [0, 0])
        exp_high_vf(src, dst)
        pl.store(y, dst, [0, 0])


def test_example():
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    device = f"npu:{device_id}"
    core_nums = 1
    torch.npu.set_device(device)
    x = torch.full((1, 128), 0.0008, dtype=torch.float16)
    y = torch.empty_like(x, device=device)
    exp_high_kernel[None, core_nums](x.to(device), y)
    torch.npu.synchronize()
    # 在CPU上按DT_FP32计算指数，再将结果舍入到DT_FP16作为参考值。
    torch.testing.assert_close(y.cpu(), x.float().exp().half(), rtol=0, atol=0)

if __name__ == "__main__":
    test_example()
    print("PASSED")
```
<!-- end id7 -->
