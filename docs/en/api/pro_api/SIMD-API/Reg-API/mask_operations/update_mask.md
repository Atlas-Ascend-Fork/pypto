# vf.update_mask

## Applicable Products

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Not supported
<!-- end id3 -->

## Description

Updates mask_reg from a scalar value. vf.update_mask generates a valid-bit mask of the corresponding length according to the current value of scalarValue. Taking the 16-bit-wide data type as an example, the mask generation process is shown in the figure below.

**Figure 1** Mask generation based on scalarValue for the 16-bit-wide data type in update_mask

![Mask generation based on scalarValue for the 16-bit-wide data type in update_mask](../../../figures/maskreg_b16_update_mask_gen.svg)

## Prototype

```python
update_mask(scalar, /, *, dtype: Optional[DType] = None, post_update: bool = False) -> dst
```

## Parameters

| Parameter| Input/Output| Description|
|---|---|---|
| scalar | Input| Scalar value, whose bit pattern defines the new mask pattern.|
| dtype | Input| Optional. The data type corresponding to the mask, which determines the mask width (default: pypto_pro.language.DT_FP32).<br>- The operand of this API is a register and does not involve address alignment.<br>- This API does not modify the value of any global register.|
| post_update | Input| Optional. Boolean, default False. When True, returns the tuple (preg, scalar), where scalar is the post-update value to pass to the next call. The return value must be received by two-target tuple unpacking.|

## Constraints

- Data type constraints:

  The dtype parameter determines the mask granularity (that is, how many bits correspond to one data element). The total bit width of the mask register is fixed at 256 bits.

  | dtype | Element Bit Width| Number of Elements| Mask Bits/Element| Total Mask Bits|
  |---|---|---|---|---|
  | DT_INT8 / DT_UINT8 / DT_FP8E4M3FN / DT_FP8E5M2 / DT_FP8E8M0 / DT_HF8 / DT_FP4E2M1 / DT_FP4E1M2 | 8 bits| 256 | 1 bit (b8 granularity)| 256 bits|
  | DT_FP16 / DT_UINT16 / DT_BF16 | 16 bits| 128 | 2 bits (b16 granularity)| 256 bits|
  | DT_FP32/DT_INT32/DT_UINT32 | 32 bits| 64 | 4 bits (b32 granularity)| 256 bits|
  | DT_INT64/DT_UINT64 | 64 bits| 32 | 8 bits (b64 granularity)| 256 bits|

  > **Note**: Both the FP8 type (FP8E4M3FN/FP8E5M2/FP8E8M0/HF8) and FP4 type (FP4E2M1/FP4E1M2) are both stored as b8 and processed at b8 granularity. The mask register is always of the [mask_reg](../basic_data_structures/mask_reg.md) type.
- When post_update=True, the return value must be received by two-target tuple unpacking (preg, scalar); the returned scalar is decremented by the number of elements processed in this call, determined by the dtype bit width (256/128/64/32 for b8/b16/b32/b64 respectively), and can be passed to the next vf.update_mask call.

## Return Value

- Default: returns the destination operand dst, which is of type [mask_reg](../basic_data_structures/mask_reg.md).
- post_update=True: returns the tuple (preg, scalar), where scalar is the post-update value.

## Examples

### Basic Call Example

```python
import os
import pypto_pro.language as pl
import torch
import torch_npu

@pl.vector_function
def example_vf(src_tile, dst_tile):
    preg = vf.update_mask(0xFFFFFFFF, dtype=pl.DT_FP16)
    reg = vf.load_align(src_tile, 0)
    vf.store_align(dst_tile, reg, preg)

@pl.jit()
def example_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16],
):
    tf = pl.TileType(shape=[1, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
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
    a = torch.randn([1, 128], device=device, dtype=torch.float16)
    out = torch.empty([1, 128], device=device, dtype=torch.float16)
    example_kernel[None, core_nums](a, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a, rtol=1e-5, atol=1e-5)

if __name__ == "__main__":
    test_example()
    print("PASSED")
```

### Using post_update=True

When generating the mask in chunks, use post_update=True to get the post-update scalar and receive the return value by two-target tuple unpacking:

```python
import os
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf
import torch
import torch_npu

@pl.vector_function
def example_post_update_vf(src_tile, dst_tile, count):
    for i in pl.range(4):
        preg, count = vf.update_mask(count, dtype=pl.DT_FP16, post_update=True)
        reg = vf.load_align(src_tile, i * 128)
        vf.store_align(dst_tile, reg, preg, i * 128)

@pl.jit()
def example_post_update_kernel(
    a: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP16],
):
    tf = pl.TileType(shape=[1, 512], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    in_a_grp = pl.make_tile_group(type=tf, addrs=0x0, mutex_ids=[0])
    in_a = in_a_grp.current()
    t_out_grp = pl.make_tile_group(type=tf, addrs=0x400, mutex_ids=[1])
    t_out = t_out_grp.current()
    with pl.section_vector():
        pl.load(in_a, a, [0, 0])
        example_post_update_vf(in_a, t_out, 512)
        pl.store(out, t_out, [0, 0])

def test_example_post_update():
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    device = f"npu:{device_id}"
    core_nums = 1
    torch.npu.set_device(device)
    a = torch.randn([1, 512], device=device, dtype=torch.float16)
    out = torch.empty([1, 512], device=device, dtype=torch.float16)
    example_post_update_kernel[None, core_nums](a, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a, rtol=1e-5, atol=1e-5)

if __name__ == "__main__":
    test_example_post_update()
    print("PASSED")
```
