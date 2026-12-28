# vf.pack_datablock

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

从256字节的源寄存器src中取出每个32字节数据块的首个元素，按数据块顺序存入结果寄存器的前8个位置。输出元素的位宽和数据类型与输入一致。需要缩小元素位宽时，请使用[pack](pack.md)。

$$
\mathrm{result}_k = \mathrm{src}_{k \times (32 / w)}, \quad 0 \le k < 8
$$

其中，k为从0开始的数据块编号，w为每个元素占用的字节数。对于16位、32位和64位元素，相邻数据块首元素的下标间隔分别为16、8和4。

## 函数原型

```python
pack_datablock(src, /) -> dst
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| src | 输入 | 待提取的数据寄存器，类型为[reg_tensor](../basic_data_structures/reg_tensor.md)。 |

## 约束说明

支持DT_INT16、DT_UINT16、DT_FP16、DT_INT32、DT_UINT32、DT_FP32、DT_INT64、DT_UINT64。

## 返回值说明

返回与`src`同类型的[reg_tensor](../basic_data_structures/reg_tensor.md)。下标0至7为有效结果，其余位置的值未定义。

## 调用示例

源数据为0至63的连续整数。前8个有效结果依次为`[0, 8, 16, 24, 32, 40, 48, 56]`。示例使用[select](../comparison_and_selection/select.md)将其余位置显式置零后写回。

```python
import os
import torch
import torch_npu
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf


@pl.vector_function
def example_vf(tile):
    src = vf.arange(0, dtype=pl.DT_INT32)
    result = vf.pack_datablock(src)
    first_eight = vf.create_mask(pattern=pl.MaskPattern.VL8, dtype=pl.DT_INT32)
    zero = vf.full(0, dtype=pl.DT_INT32)
    padded = vf.select(result, zero, first_eight)
    all_p = vf.create_mask(dtype=pl.DT_INT32)
    vf.store_align(tile, padded, all_p)


@pl.jit(arch="9201", auto_mutex=True)
def example_kernel(y: pl.Tensor[[1, 64], pl.DT_INT32]):
    tt = pl.TileType(shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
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
    y = torch.empty((1, 64), device=device, dtype=torch.int32)
    example_kernel[None, core_nums](y)
    torch.npu.synchronize()
    expected = torch.zeros((1, 64), dtype=torch.int32)
    expected[0, :8] = torch.arange(0, 64, 8, dtype=torch.int32)
    torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)

if __name__ == "__main__":
    test_example()
    print("PASSED")
```
