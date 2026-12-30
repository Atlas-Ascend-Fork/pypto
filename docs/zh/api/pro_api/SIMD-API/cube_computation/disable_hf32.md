# pypto_pro.language.system.disable_hf32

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

用于关闭矩阵乘计算的HF32模式，与[pypto_pro.language.system.enable_hf32](enable_hf32.md)配合使用。

## 函数原型

```python
pypto_pro.language.system.disable_hf32() -> None
```

## 参数说明

无。

## 约束说明

- HF32配置仅在Cube侧生效，应在执行矩阵计算的Cube区段内调用。
- 本接口不重置[pypto_pro.language.HF32RoundMode](../basic_data_structures/HF32RoundMode.md)配置，再次开启HF32模式时沿用关闭前的配置。如需在再次开启HF32模式后修改舍入规则，应调用[pypto_pro.language.system.set_hf32_round_mode](set_hf32_round_mode.md)。

## 返回值说明

无。

## 调用示例

```python
import pypto_pro.language as pl
import torch
import torch_npu

DIM = 16


@pl.jit(auto_mutex=True)
def hf32_rounding_kernel(
    a: pl.Tensor[[DIM, DIM], pl.DT_FP32],
    b: pl.Tensor[[DIM, DIM], pl.DT_FP32],
    out: pl.Tensor[[DIM, DIM], pl.DT_FP32],
):
    a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[DIM, DIM], dtype=pl.DT_FP32,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x0000, mutex_ids=[0])
    b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[DIM, DIM], dtype=pl.DT_FP32,
                         target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x2000, mutex_ids=[1])
    a_left = pl.make_tile_group(
        type=pl.TileType(shape=[DIM, DIM], dtype=pl.DT_FP32,
                         target_memory=pl.MemorySpace.Left, layout=pl.NZ),
        addrs=0, mutex_ids=[2])
    b_right = pl.make_tile_group(
        type=pl.TileType(shape=[DIM, DIM], dtype=pl.DT_FP32,
                         target_memory=pl.MemorySpace.Right, layout=pl.ZN),
        addrs=0, mutex_ids=[3])
    accumulator = pl.make_tile_group(
        type=pl.TileType(shape=[DIM, DIM], dtype=pl.DT_FP32,
                         target_memory=pl.MemorySpace.Acc, layout=pl.NZ, fractal=1024),
        addrs=0, mutex_ids=[4])

    with pl.section_cube():
        a_mat = a_l1.current()
        b_mat = b_l1.current()
        lhs = a_left.current()
        rhs = b_right.current()
        acc = accumulator.current()
        pl.load(a_mat, a, [0, 0])
        pl.load(b_mat, b, [0, 0])
        pl.move(lhs, a_mat)
        pl.move(rhs, b_mat)
        pl.system.enable_hf32()
        pl.system.set_hf32_round_mode(pl.HF32RoundMode.NEAREST_AWAY)
        pl.matmul(acc, lhs, rhs)
        pl.store(out, acc, [0, 0])
        pl.system.disable_hf32()


if __name__ == "__main__":
    torch.npu.set_device(0)
    identity = torch.eye(DIM, dtype=torch.float32)
    # 输入位于两个相邻HF32可表示值的中间，NEAREST_AWAY将其舍入为1 + 2**-10。
    input_value = 1 + 2**-11
    a = (identity * input_value).to("npu:0")
    b = identity.to("npu:0")
    out = torch.empty((DIM, DIM), device="npu:0", dtype=torch.float32)

    hf32_rounding_kernel[None, 1](a, b, out)
    torch.npu.synchronize()

    result = out.cpu()
    expected = identity * (1 + 2**-10)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    print("输入对角元素：", input_value)
    print("NEAREST_AWAY输出对角元素：", result[0, 0].item())
    print("结果校验通过。")
```
