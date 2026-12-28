# vf.fused_neg_mul_add_dst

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

对掩码preg选中的元素，将src0与src1的乘积加上dst，再对和取负。

$$
\mathrm{result}_i = -(\mathrm{src0}_i \times \mathrm{src1}_i + \mathrm{dst}_i)
$$

乘法与加法融合计算，中间乘积不单独舍入。preg未选中的元素置零。

## 函数原型

```python
fused_neg_mul_add_dst(dst, src0, src1, preg, /, *, mode: Optional[MergeMode] = None) -> dst
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
|---|---|---|
| dst | 输入 | 加数，[reg_tensor](../basic_data_structures/reg_tensor.md)类型，数据类型与src0一致。 |
| src0 | 输入 | 源操作数0，[reg_tensor](../basic_data_structures/reg_tensor.md)类型，支持DT_FP16、DT_BF16、DT_FP32。 |
| src1 | 输入 | 源操作数1，[reg_tensor](../basic_data_structures/reg_tensor.md)类型，数据类型与src0一致。 |
| preg | 输入 | 必填，[mask_reg](../basic_data_structures/mask_reg.md)类型，选择参与计算的元素。 |
| mode | 输入 | 可选，[MergeMode](../basic_data_structures/MergeMode.md)类型。默认且仅支持pypto_pro.language.MergeMode.ZEROING。 |

## 约束说明

dst必须作为第一个位置参数传入。指定mode时，必须使用关键字参数。

## 返回值说明

返回计算结果，[reg_tensor](../basic_data_structures/reg_tensor.md)类型，数据类型与dst一致。

## 调用示例

dst、src0和src1的元素值分别为7、2和3。preg选中前8个元素，计算结果均为-13，其余56个元素为零。

```python
import os
import torch
import torch_npu
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf


@pl.vector_function
def example_vf(tile):
    preg = vf.create_mask(pattern=pl.MaskPattern.VL8, dtype=pl.DT_FP32)
    all_p = vf.create_mask(dtype=pl.DT_FP32)
    old = vf.full(7.0, dtype=pl.DT_FP32)
    a = vf.full(2.0, dtype=pl.DT_FP32)
    b = vf.full(3.0, dtype=pl.DT_FP32)
    result = vf.fused_neg_mul_add_dst(old, a, b, preg)
    vf.store_align(tile, result, all_p)


@pl.jit(arch="9201", auto_mutex=True)
def example_kernel(y: pl.Tensor[[1, 64], pl.DT_FP32]):
    tt = pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec)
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
    y = torch.empty((1, 64), device=device, dtype=torch.float32)
    example_kernel[None, core_nums](y)
    torch.npu.synchronize()
    expected = torch.zeros((1, 64), dtype=torch.float32)
    expected[:, :8] = -13
    torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)

if __name__ == "__main__":
    test_example()
    print("PASSED")
```
