# pypto_pro.language.load_extent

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

Loads data from a GM Tensor into a **ConvTile** in the L1 Buffer. This API works the same way as [pypto_pro.language.load](load.md), except that extent explicitly specifies the number of elements to be transferred along each dimension of the source Tensor. Compared with pypto_pro.language.load, this API does not support the order and l2_cache_mode parameters, and dst_tile must be a ConvTile. To load into a standard Tile, use pypto_pro.language.load.

extent is used as the transfer window of each GM dimension instead of being derived from the Shape of dst_tile, and the data is still packed in the L1 Buffer according to the valid_shape of dst_tile. In scenarios such as convolution backward, when the data range to be loaded differs from the range derived from the Shape of dst_tile (for example, the number of channels is not a multiple of C0, or the same Tile needs to be loaded with different ranges), use this API.

## Prototype

```python
pypto_pro.language.load_extent(
    dst_tile: Tile,
    src_tensor: Tensor,
    /,
    offsets: Sequence[int],
    extent: Sequence[int],
) -> None
```

## Parameters

| Parameter| Input/Output| Description|
|---|---|---|
| dst_tile| Output| Destination operand, of the ConvTile type, stored in the L1 Buffer. The start address must be 32-byte aligned. The layout is specified by the layout of [pypto_pro.language.TileType](../basic_data_structures/TileType.md). For supported data types and fractal combinations, see [Constraints](#constraints).|
| src_tensor| Input| Source operand, of the Tensor type, stored in GM. src_tensor must be a framework-native Tensor of rank-4 ``[N, C, H, W]`` (NCHW) or rank-5 ``[N, C, D, H, W]`` (NCDHW) whose data is already stored in that layout. For supported data types and fractal combinations, see [Constraints](#constraints).|
| offsets| Input| Absolute element coordinates of each dimension of the source Tensor, an integer sequence (list or tuple). Each item can be an integer constant or a runtime integer scalar expression. The length must be the same as the number of dimensions of the source Tensor.<br>- The value range is 0 ≤ offsets[i] < the size of dimension i of the source Tensor. Negative numbers are not supported.<br>- For example, offsets=[0, 0, 2, 0] indicates that the load starts from C=0, H=2, and W=0 of an NCHW Tensor.|
| extent| Input| Number of elements to be transferred along each dimension of the source Tensor, an integer sequence (list or tuple). Each item can be an integer constant or a runtime integer scalar expression. The length must be the same as the number of dimensions of the source Tensor.<br>- The value range is 0 ≤ extent[i], with offsets[i] + extent[i] ≤ the size of dimension i of the source Tensor. Negative numbers are not supported.<br>- extent is the transfer window of each GM dimension.|

## Constraints

- The order and l2_cache_mode parameters are not supported. To use dimension mapping, transposition, or an L2 cache policy, use [pypto_pro.language.load](load.md).

- dst_tile must be a ConvTile. To load into a standard Tile, use pypto_pro.language.load.

- Constraints on convolution load:

  - The source and destination data types must be the same, and only DT_FP16 and DT_BF16 are supported. NC1HWC0 and FRACTAL_Z load an NCHW source (rank-4 ``[N, C, H, W]``), and NDC1HWC0 and FRACTAL_Z_3D load an NCDHW source (rank-5 ``[N, C, D, H, W]``).
  - extent only determines the transfer range on the GM side. When dst_tile uses the NC1HWC0 or NDC1HWC0 layout, the data is packed in the L1 Buffer according to the valid_shape of dst_tile. Use [pypto_pro.language.set_validshape](../transpose_and_element_access/set_validshape.md) to set a valid shape that corresponds to extent (the N, H, and W dimensions are the same as those of extent, and the C1 dimension covers the number of channels specified by extent). If it is not set, the valid shape is the declared Shape of dst_tile.

- Constraints on Tile address reuse:

  When auto_mutex is enabled, if two consecutive pypto_pro.language.load_extent operations write to the same L1 Buffer address and no operation reads the data loaded by the previous load between the two loads, call [pypto_pro.language.system.bar_mte2](../synchronization/bar_mte2.md) between the two loads. pypto_pro.language.system.bar_mte2 only guarantees the order of the two write operations. If the data loaded by the previous load is still needed later, read or copy the data before reusing the address.

## Return Value

None

## Examples

### Loading a ConvTile with an Explicit Range

Load the data of an NCHW Tensor starting from H=2 and W=0, with [1, 16, 4, 8] elements along each dimension, into an NC1HWC0 ConvTile in the L1 Buffer.

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def load_extent_conv_kernel(x: pl.Tensor[[1, 16, 8, 8], pl.DT_FP16]):
    # NC1HWC0 [N=1, C1=1, H=4, W=8, C0=16]
    tile_type = pl.TileType(
        shape=[1, 1, 4, 8, 16],
        dtype=pl.DT_FP16,
        target_memory=pl.MemorySpace.Mat,
        layout=pl.Layout.NC1HWC0,
    )
    x_l1 = pl.make_tile_group(type=tile_type, addrs=0x0000, mutex_ids=[0])

    with pl.section_cube():
        current_x = x_l1.current()
        pl.load_extent(current_x, x, [0, 0, 2, 0], extent=[1, 16, 4, 8])
```
