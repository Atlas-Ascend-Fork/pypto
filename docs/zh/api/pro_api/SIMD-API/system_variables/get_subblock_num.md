# pypto_pro.language.get_subblock_num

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

获取当前block的subblock总数（即一个block关联的从核数量，又称task ratio）。

## 函数原型

```python
pypto_pro.language.get_subblock_num() -> int
```

## 参数说明

无。

## 约束说明

<!-- npu="950" id5 -->
Ascend 950PR&950DT系列产品的混合Kernel（AIC:AIV = 1:2）中，AIV核返回2。
<!-- end id5 -->

<!-- npu="960" id6 -->
Ascend 960DT系列产品的混合Kernel（AIC:AIV = 1:1）中，AIV核返回1。
<!-- end id6 -->

## 返回值说明

返回DT_INT64类型的subblock总数。返回值与核类型及编译模式有关：

- **AIC核**：始终返回1（AIC为block，无AIC从核）。
- **AIV核**：
  - 混合Kernel：返回每个逻辑Block中的AIV核数。
  - 纯Vector算子（aiv-only）：返回1（AIV为block，无subblock划分）。

## 调用示例

在融合算子中，get_block_idx()在AIV核上返回的是逻辑编号（block_idx * subblock_num + subblock_idx），通过除以get_subblock_num()可得到逻辑Block编号，使Cube与Vector两侧用统一的core_id切分数据：

```python
import os

import torch
import torch_npu
import pypto_pro.language as pl


@pl.jit()
def group_index(
    cube_ids: pl.Tensor[[2], pl.DT_INT64],
    vector_ids: pl.Tensor[[4], pl.DT_INT64],
):
    # 两个执行域分别按全局核索引写入所属的逻辑Block编号。
    with pl.section_cube():
        idx = pl.get_block_idx()
        core_id = idx // pl.get_subblock_num()
        pl.setval(cube_ids, idx, core_id)
    with pl.section_vector():
        idx = pl.get_block_idx()
        core_id = idx // pl.get_subblock_num()
        pl.setval(vector_ids, idx, core_id)


if __name__ == "__main__":
    device = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
    torch.npu.set_device(device)
    cube_ids = torch.full((2,), -1, dtype=torch.int64, device=device)
    vector_ids = torch.full((4,), -1, dtype=torch.int64, device=device)
    group_index[None, 2](cube_ids, vector_ids)
    torch.npu.synchronize()
    print(cube_ids.cpu().tolist(), vector_ids.cpu().tolist())
```

示例启动两个逻辑Block，`cube_ids`写入`[0, 1]`。`vector_ids`按最多四个AIV分配，每个AIV只写入自己对应的位置。

<!-- npu="960" id7 -->
### vector_ids的输出结果（Ascend 960DT系列产品）

两个AIV分别写入`0`和`1`，后两个位置保留初始值`-1`。
<!-- end id7 -->

<!-- npu="950" id8 -->
### vector_ids的输出结果（Ascend 950PR&950DT系列产品）

四个AIV分别写入所属的逻辑Block编号，结果为`[0, 0, 1, 1]`。
<!-- end id8 -->
