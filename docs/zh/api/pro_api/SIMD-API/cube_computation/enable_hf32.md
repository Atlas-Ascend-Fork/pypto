# pypto_pro.language.system.enable_hf32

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

开启矩阵乘计算的HF32模式。开启后，DT_FP32输入会按所配置的舍入规则转换为HF32精度参与计算，可提升计算性能，但可能造成精度损失。适用于允许降低输入精度的矩阵计算场景，可与 [pypto_pro.language.matmul](matmul.md) 和 [pypto_pro.language.matmul_acc](matmul_acc.md) 配合使用。

可调用 [pypto_pro.language.system.set_hf32_round_mode](set_hf32_round_mode.md)配置舍入规则。完成相关计算后，可通过 [pypto_pro.language.system.disable_hf32](disable_hf32.md)关闭HF32模式。

## 函数原型

```python
pypto_pro.language.system.enable_hf32() -> None
```

## 参数说明

无。

## 约束说明

- 只有在Cube核配置，功能才能生效。

## 返回值说明

无。

## 调用示例

以下示例可在已安装 PyPTO、PyTorch 和 torch_npu，并完成 CANN 环境配置的 Ascend 950PR&950DT 系列设备上直接运行，默认使用第 0 张卡。

示例在 Cube 区段内开启 HF32，分别使用两种舍入模式完成矩阵乘法，等待计算完成后关闭 HF32。代码包含输入构造、内核调用和结果校验。

```python
import pypto_pro.language as pl
import torch
import torch_npu

DIM = 16


@pl.jit(auto_mutex=True)
def hf32_rounding_kernel(
    a: pl.Tensor[[DIM, DIM], pl.DT_FP32],
    b: pl.Tensor[[DIM, DIM], pl.DT_FP32],
    out: pl.Tensor[[2 * DIM, DIM], pl.DT_FP32],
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

        # 距离相等时远离零舍入，结果写入 out 的前 DIM 行。
        pl.system.set_hf32_round_mode(pl.HF32RoundMode.NEAREST_AWAY)
        pl.matmul(acc, lhs, rhs)
        # 等待矩阵操作完成后再切换舍入模式。
        pl.system.bar_m()
        pl.store(out, acc, [0, 0])
        pl.system.bar_fix()

        # 距离相等时向偶数舍入，结果写入 out 的后 DIM 行。
        pl.system.set_hf32_round_mode(round_mode=pl.HF32RoundMode.NEAREST_EVEN)
        pl.matmul(acc, lhs, rhs)
        pl.system.bar_m()
        pl.store(out, acc, [DIM, 0])
        pl.system.bar_fix()
        pl.system.disable_hf32()


if __name__ == "__main__":
    torch.npu.set_device(0)
    # 1 + 2**-11 正好位于两个相邻 HF32 可表示值之间。
    # NEAREST_AWAY 将它舍入为 1 + 2**-10，NEAREST_EVEN 将它舍入为 1。
    identity = torch.eye(DIM, dtype=torch.float32)
    a = (identity * (1 + 2**-11)).to("npu:0")
    b = identity.to("npu:0")
    out = torch.empty((2 * DIM, DIM), device="npu:0", dtype=torch.float32)

    hf32_rounding_kernel[None, 1](a, b, out)
    torch.npu.synchronize()

    result = out.cpu()
    expected_away = identity * (1 + 2**-10)
    expected_even = identity
    torch.testing.assert_close(result[:DIM], expected_away, rtol=0, atol=0)
    torch.testing.assert_close(result[DIM:], expected_even, rtol=0, atol=0)
    print("NEAREST_AWAY 计算结果：", result[0, 0].item())
    print("NEAREST_EVEN 计算结果：", result[DIM, 0].item())
    print("结果校验通过。")
```
