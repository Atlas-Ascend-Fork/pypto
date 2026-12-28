# vf.astype_reciprocal

## 产品支持情况

<!-- npu="960" id4 -->
- Ascend 960DT系列产品：支持
<!-- end id4 -->
<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：不支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：不支持
<!-- end id3 -->

## 功能说明

根据layout从DT_FP8E6M2寄存器src中选取偶数或奇数下标的元素。对掩码preg选中的有限非零值，计算倒数并转换为DT_BF16。

$$
\mathrm{result}_i = \mathrm{BF16}\left(\frac{1}{\mathrm{src}_{2i+p}}\right), \quad 0 \le i < 128
$$

其中，i为输出元素下标。layout为pypto_pro.language.CastLayout.ZERO时，p取0，选取偶数下标的元素。layout为pypto_pro.language.CastLayout.ONE时，p取1，选取奇数下标的元素。若只需转换数据类型，请使用[astype](astype.md)。

## 函数原型

```python
astype_reciprocal(src, preg, /, *, dtype: DType, layout: Optional[CastLayout] = None) -> dst
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| src | 输入 | DT_FP8E6M2类型的[reg_tensor](../basic_data_structures/reg_tensor.md)。 |
| preg | 输入 | 必填，[mask_reg](../basic_data_structures/mask_reg.md)类型。按8位源元素设置掩码，每个输出元素使用对应源元素的掩码位。 |
| dtype | 输入 | 必填，目标[DataType](../../basic_data_structures/DataType.md)，仅支持DT_BF16。 |
| layout | 输入 | 可选，[CastLayout](../basic_data_structures/CastLayout.md)类型。可取pypto_pro.language.CastLayout.ZERO（默认）或pypto_pro.language.CastLayout.ONE。 |

## 约束说明

只支持DT_FP8E6M2到DT_BF16。未提供舍入、饱和或合并写入参数。

## 返回值说明

返回包含128个DT_BF16元素的[reg_tensor](../basic_data_structures/reg_tensor.md)。掩码未选中的位置为零。

## 调用示例

将数值2转换为DT_FP8E6M2，写入偶数下标。用相同布局取出这些元素并计算倒数，结果均为0.5。

```python
import os
import torch
import torch_npu
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf


@pl.vector_function
def example_vf(tile):
    preg = vf.create_mask(dtype=pl.DT_BF16)
    src = vf.full(2.0, dtype=pl.DT_BF16)
    scale = vf.astype(src, preg, dtype=pl.DT_FP8E6M2, layout=pl.CastLayout.ZERO)
    src_mask = vf.create_mask(dtype=pl.DT_UINT8)
    result = vf.astype_reciprocal(scale, src_mask, dtype=pl.DT_BF16, layout=pl.CastLayout.ZERO)
    vf.store_align(tile, result, preg)


@pl.jit(arch="9201", auto_mutex=True)
def example_kernel(y: pl.Tensor[[1, 128], pl.DT_BF16]):
    tt = pl.TileType(shape=[1, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec)
    group = pl.make_tile_group(type=tt, addrs=[0], mutex_ids=[0])
    with pl.section_vector():
        out = group.next()
        example_vf(out)
        pl.store(y, out, [0, 0])


def test_example():
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    device = f"npu:{device_id}"
    core_nums = 1
    torch.npu.set_device(device)
    y = torch.empty((1, 128), device=device, dtype=torch.bfloat16)
    example_kernel[None, core_nums](y)
    torch.npu.synchronize()
    expected = torch.full((1, 128), 0.5, dtype=torch.bfloat16)
    torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)

if __name__ == "__main__":
    test_example()
    print("PASSED")
```
