# pypto.argmax

## 产品支持情况

<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：支持
<!-- end id3 -->
<!-- npu="9030" id4 -->
- Kirin9030处理器系列产品：不支持
<!-- end id4 -->
<!-- npu="x90" id5 -->
- KirinX90处理器系列产品：不支持
<!-- end id5 -->
<!-- npu="9050" id6 -->
- Kirin9050处理器系列产品：不支持
<!-- end id6 -->

## 功能说明

沿dim归约的一组元素称为归约切片。每个归约切片返回一个最大值的索引，索引从0开始。对于二维输入，dim=0时按列归约，dim=1时按行归约。

## 函数原型

```python
argmax(input: Tensor, dim: int = -1, keepdim: bool = False, propagate_nan: bool = True) -> Tensor
```

## 参数说明

| 参数名 | 输入/输出 | 说明 |
| --- | --- | --- |
| input | 输入 | 输入Tensor，支持DT_FP16、DT_BF16和DT_FP32。输入须为1～4维非空Tensor，元素总数不超过INT32_MAX。 |
| dim | 输入 | 归约维度。支持单个维度和负索引，默认值为-1，表示最后一维。 |
| keepdim | 输入 | 是否保留归约维度，默认值为False。 |
| propagate_nan | 输入 | 编译期布尔常量，默认值为True。为True时传播NaN，含NaN的归约切片返回首个NaN的索引。为False时忽略NaN。 |

## 返回值说明

返回DT_INT32 Tensor。

- keepdim=True时保留dim指定的维度，该维度的长度为1，其余维度与输入Tensor一致。
- keepdim=False时移除dim指定的维度，TileShape仍保留原维数。调用其他Operation前，建议按输出Tensor的维数重新设置TileShape。

沿dim返回首个最大值的索引。NaN的处理取决于propagate_nan。

- propagate_nan=False时忽略NaN。归约切片全为NaN时返回0。
- propagate_nan=True时传播NaN。归约切片含NaN时返回首个NaN的索引。尾轴不切分的型号说明见[约束说明](#约束说明)。

## 约束说明

- 调用前通过set_vec_tile_shapes设置TileShape，维数与输入Tensor一致。若TileShape在dim上的长度小于输入Tensor在该维度上的长度，则归约轴切分。
- 输入Tile不超过64KB，且不支持TileOpFormat.TILEOP_NZ。UB行步长按32字节对齐，归约轴长度可以不对齐。

<!-- npu="A3,910b" id7 -->
- Atlas A2系列产品和Atlas A3系列产品在propagate_nan=True且尾轴不切分时，含NaN的归约切片返回首个NaN的索引。
<!-- end id7 -->
<!-- npu="950" id8 -->
- Ascend 950PR&950DT系列产品在propagate_nan=True且尾轴不切分时，DT_FP16输入转为DT_FP32计算。DT_FP16和DT_FP32输入的NaN索引取决于所用PTO-ISA版本的尾轴归约行为。如需保证返回首个NaN的索引，请切分尾轴。
<!-- end id8 -->

### UB临时空间

输入Tile、输出Tile、中间张量和临时空间的UB峰值须小于可用容量。以下公式仅计算临时空间，单位为字节。A(x)和B(x)分别表示向上对齐到32和256字节。

- **propagate_nan=True**。尾轴不切分时，每个Tile使用 `H * A(K * E)`。H为Tile倒数第二维的长度，一维输入取1。K为归约轴长度。DT_BF16输入的E取2，DT_FP32输入和转为DT_FP32计算的DT_FP16输入取4。尾轴切分或非尾轴归约时，按下表计算。
- **propagate_nan=False**。无论归约轴是否切分，均按下表计算。
- **跨块合并**。归约轴切分时额外计算合并临时空间。

下表按DT_FP32计算。H为行数，R为向上对齐到32字节的行字节数。尾轴归约以每个Tile的归约长度为列数。非尾轴归约以每个Tile的归约长度为行数，归约轴后的维度合并为列，其中输入尾维先按32字节对齐。

| 归约方向 | 每个Tile的临时空间 |
| --- | --- |
| 尾轴 | `S + max(96*H + G + 32, 64*H + 224)` |
| 非尾轴 | `S + R + 800` |

`S = H * (2*R + A(R / 32)) + B(R) - R`。R不超过256时，G为 `32*H`。R大于256且不超过512时，G为 `256*H`。R大于512时，G为 `256*H*floor(R / 512)`。

合并时，H和R分别取输出切片的行数和对齐后的行字节数。每次合并使用 `H * (R + A(R / 32)) + 32`，并按以下条件增加空间。

- R大于256且不是256的整数倍时，增加 `2 * (H*R + B(R) - R)`。
- propagate_nan=True且尾轴切分时，若R小于256，最后一次合并增加 `256 - R`。

## 调用示例

```python
import pypto
import torch
import torch_npu  # 注册NPU设备。


@pypto.frontend.jit()
def argmax_example(x: pypto.Tensor(), out: pypto.Tensor()):
    pypto.set_vec_tile_shapes(2, 2)
    out[:] = pypto.argmax(x, dim=-1, keepdim=True)


x = torch.tensor([[1, 4, 2, 0], [5, 2, 2, 1]], dtype=torch.float32, device="npu")
out = torch.empty((2, 1), dtype=torch.int32, device=x.device)
argmax_example(x, out)
print(out.cpu().tolist())
```

结果示例如下：

```text
[[1], [0]]
```
