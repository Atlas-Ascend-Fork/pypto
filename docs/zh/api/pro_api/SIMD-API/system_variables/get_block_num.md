# pypto_pro.language.get_block_num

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

获取本次实际启动的逻辑Block数量，用于多核控制和数据偏移计算。

## 函数原型

```python
pypto_pro.language.get_block_num() -> int
```

## 参数说明

无。

## 约束说明

<!-- npu="950" id5 -->
Ascend 950PR&950DT系列产品的混合Kernel中，每个逻辑Block有一个AIC和两个AIV。
<!-- end id5 -->

<!-- npu="960" id6 -->
Ascend 960DT系列产品的混合Kernel中，每个逻辑Block有一个AIC和一个AIV。
<!-- end id6 -->

## 返回值说明

返回DT_INT64类型的标量值，表示实际启动的逻辑Block数，可用于Kernel内的整数计算和数据索引。
Kernel启动配置和核数限制参见[blockDim的含义与设置](../../../../guide/programming_guide/pro/development/kernel_function.md#blockdim的含义与设置)。
按逻辑Block切分数据时，以本接口返回值作为循环步长。

仅启动Cube（AIC）或仅启动Vector（AIV）时，该值等于执行域逻辑核数。
在混合Kernel中，该值表示逻辑Block数。AIC逻辑核数为`get_block_num()`，
AIV逻辑核数为`get_block_num() * get_subblock_num()`。按AIV逻辑核切分数据时，以该核数作为循环步长。

## 调用示例

### 按实际Block数循环切分

在当前Stream可用的逻辑Block数至少为2时，下例显式指定2个逻辑Block。每个AIV以本接口返回值为步长，跨步处理64行Tile。通过[pypto_pro.language.printf](../../Utils-API/debugging/printf.md)打印实际启动的Block数。

```python
import os
import pypto_pro.language as pl
import torch

NUM_CORES = 2


@pl.jit(auto_mutex=True)
def multicore_add_kernel(
    x: pl.Tensor[[128, 128], pl.DT_FP16],
    y: pl.Tensor[[128, 128], pl.DT_FP16],
    z: pl.Tensor[[128, 128], pl.DT_FP16],
):
    tt = pl.TileType(shape=[64, 128], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec)
    tile_a = pl.make_tile_group(type=tt, addrs=0x0000, mutex_ids=[0])
    tile_b = pl.make_tile_group(type=tt, addrs=0x4000, mutex_ids=[1])
    tile_c = pl.make_tile_group(type=tt, addrs=0x8000, mutex_ids=[2])
    with pl.section_vector():
        vidx = pl.get_block_idx()              # 当前AIV的全局逻辑索引
        num_blocks = pl.get_block_num()        # 实际启动的Block数
        pl.printf("block_idx = %d, block_num = %d\n", vidx, num_blocks)
        for tile_idx in pl.range(vidx, 2, num_blocks):
            offset = tile_idx * 64
            cur_a = tile_a.current()
            cur_b = tile_b.current()
            cur_c = tile_c.current()
            pl.load(cur_a, x, [offset, 0])
            pl.load(cur_b, y, [offset, 0])
            pl.add(cur_c, cur_a, cur_b)
            pl.store(z, cur_c, [offset, 0])


if __name__ == "__main__":
    device = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
    torch.npu.set_device(device)
    torch.manual_seed(42)

    x = torch.rand([128, 128], device=device, dtype=torch.float16)
    y = torch.rand([128, 128], device=device, dtype=torch.float16)
    z = torch.zeros([128, 128], device=device, dtype=torch.float16)

    multicore_add_kernel[None, NUM_CORES](x, y, z)
    torch.npu.synchronize()

    torch.testing.assert_close(z, x + y, rtol=1e-2, atol=1e-2)
    print(f"max diff = {(z - (x + y)).abs().max().item()}")
```

回显（`=> Vec`后为核号，多核间输出顺序不固定）：

```text
=> Vec 0
block_idx = 0, block_num = 2

=> Vec 1
block_idx = 1, block_num = 2
```

### 显式指定1个Block时的返回值

复用上例的Kernel和输入x、y，将`block_dim`设为1。启动成功后，本接口返回1，单个AIV依次处理两个Tile。

```python
    z = torch.zeros([128, 128], device=device, dtype=torch.float16)
    multicore_add_kernel[None, 1](x, y, z)
    torch.npu.synchronize()
    torch.testing.assert_close(z, x + y, rtol=1e-2, atol=1e-2)  # 仍覆盖全部128行
```

回显：

```text
=> Vec 0
block_idx = 0, block_num = 1
```
