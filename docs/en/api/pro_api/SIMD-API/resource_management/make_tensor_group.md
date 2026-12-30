# pypto_pro.language.make_tensor_group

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

Creates a group of ND Tensor views with the same shape, strides, and element type in existing GM storage. With a single base address, the Tensors occupy consecutive regions. With a sequence of addresses, you specify the starting address of each Tensor independently.

Compared with calling [pypto_pro.language.make_tensor](make_tensor.md) multiple times, `make_tensor_group` lets you specify the shape, strides, and element type once. It manages the starting addresses and rotation position for the entire group. You can also access a Tensor directly by index.

Creating a TensorGroup or accessing a Tensor view in the group requires no GM allocation or data transfer. You can pass the views directly to [load](../memory_data_movement/load.md) or [store](../memory_data_movement/store.md).

## Prototype

```python
pypto_pro.language.make_tensor_group(
    ptr: Ptr | Tensor | list[Ptr] | list[Tensor] | tuple[Ptr, ...] | tuple[Tensor, ...],
    shape: Shape,
    stride: Optional[Shape] = None,
    dtype: Optional[DType] = None,
    *,
    depth: int | None = None,
    fwd_ids: list[int] | tuple[int, ...] | None = None,
    bwd_ids: list[int] | tuple[int, ...] | None = None,
) -> TensorGroup
```

## Parameters

| Parameter | Input/Output | Description |
|---|---|---|
| ptr | Input | A single GM [Ptr](../basic_data_structures/Ptr.md) or ND [Tensor](../basic_data_structures/Tensor.md), or a nonempty list or tuple of either type. A sequence must contain only Ptr objects or only ND Tensors. You cannot mix the two, even if they have the same element type. For a Tensor, the starting address is that of its current view. |
| shape | Input | Shape of each Tensor, specified as a list or tuple whose length must be known at compile time. Each dimension can be an integer constant or a runtime integer scalar expression and must evaluate to a positive integer. |
| stride | Input | Optional sequence specifying the stride of each dimension in elements. Its length must match the number of dimensions in `shape`. Each entry can be an integer constant or a runtime integer scalar expression and must evaluate to a non-negative integer. If omitted, the strides follow a contiguous row-major layout derived from `shape`. |
| dtype | Input | Optional Tensor element type, specified as a [DataType](../basic_data_structures/DataType.md). If specified, the views interpret the data at each address using this type. Otherwise, they inherit the source element type. All items in a sequence must have the same source element type, even when you specify `dtype`. |
| depth | Input | Number of Tensors in the group. This keyword-only argument must be a positive compile-time integer. It is required for a single base address. For a sequence, it defaults to the sequence length and must equal that length if specified. |
| fwd_ids | Input | Event ID for inter-core forward synchronization. This parameter is optional and is used only for [Automatic CV Parallel Pipeline](../../../../guide/programming_guide/pro/advanced_programming/auto_parallel_pipeline.md). The value is an integer sequence (list or tuple). It is ignored when the automatic pipeline is disabled. |
| bwd_ids | Input | Event ID for inter-core backward synchronization. This parameter is optional and is used only for [Automatic CV Parallel Pipeline](../../../../guide/programming_guide/pro/advanced_programming/auto_parallel_pipeline.md). The value is an integer sequence (list or tuple). It is ignored when the automatic pipeline is disabled. |

## Constraints

- All Tensors in the group must use the ND layout.
- With a single base address, the distance between consecutive starting addresses is `1 + Σ((shape[k] - 1) × stride[k])` elements. If you omit `stride`, the distance is the product of the dimensions in `shape`. The Tensor at index `i` starts at an offset of `i × distance` elements from the base address. To customize the spacing, pass the starting addresses in order.
- For 4-bit data types (`DT_INT4`, `DT_UINT4`, `DT_FP4`, `DT_FP4E2M1`, `DT_FP4E1M2`, and `DT_HF4`), two elements share one byte. The hardware addresses memory in bytes, so elements along the innermost dimension must be contiguous. If you specify `stride`, its last entry must be the constant `1`. When you create multiple Tensors from a single base address, the distance between consecutive starting addresses must be an even number of elements so that each Tensor starts on a byte boundary.
- Each Tensor is a view of existing storage. The caller must ensure that all accesses described by `shape`, `stride`, and `dtype` stay within the valid memory range of the source and meet the alignment requirements of `dtype`.
- In `group[i]`, the index can be a compile-time integer or a runtime integer expression, as in `g[i]` or `g[(i + 1) % 2]`. The index must satisfy `0 <= i < depth`.
- If automatic pipelining is disabled or no inter-core event IDs are configured, the caller must explicitly synchronize data transfers between Cube and Vector through GM.

## Return Value

Returns a TensorGroup object with the following access methods.

| Access Method | Description |
|---|---|
| group.next() | Advances the rotation position and returns the next Tensor. Repeated calls cycle through the group. |
| group.current() | Returns the current Tensor without advancing the rotation position. |
| group.previous() | Returns the Tensor immediately before the current Tensor without advancing the rotation position. |
| group[i] | Returns the Tensor at index `i`, which can be a compile-time integer or a runtime integer expression. This operation neither reads nor changes the rotation position. |

The initial rotation position is `depth - 1`, so the first call to `group.next()` returns `group[0]`. When `depth` is 1, all three methods and `group[0]` return the same Tensor. After `t = group.next()`, advancing the rotation position leaves `t` pointing to the same Tensor. After `alias = group`, both names share the same rotation position.

## Examples

### Alternate writes between two Tensors (double buffering)

Create two Tensors of shape `[1, 64]` in a single GM region. The region starting at `base` must hold at least 128 FP32 elements. Each iteration reads one input row and uses `group.next()` to alternate between the two destinations. After four iterations, `group[0]` holds the third row and `group[1]` holds the fourth.

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def write_double_buffer(src: pl.Tensor[[4, 64], pl.DT_FP32], base: pl.Ptr[pl.DT_FP32]):
    tiles = pl.make_tile_group(
        type=pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addrs=0, mutex_ids=[0],
    )
    with pl.section_vector():
        group = pl.make_tensor_group(base, [1, 64], depth=2)
        tile = tiles.current()
        for row in pl.range(4):
            pl.load(tile, src, [row, 0])
            pl.store(group.next(), tile, [0, 0])
```

### Select an input Tensor by index

Group two input Tensors of the same shape. The list length determines the group depth. The kernel copies `a` to `out` when `i=0` and `b` to `out` when `i=1`.

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True)
def copy_selected_input(
    a: pl.Tensor[[1, 64], pl.DT_FP32], b: pl.Tensor[[1, 64], pl.DT_FP32],
    out: pl.Tensor[[1, 64], pl.DT_FP32], i: pl.DT_INT32,
):
    tiles = pl.make_tile_group(
        type=pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addrs=0, mutex_ids=[0],
    )
    with pl.section_vector():
        group = pl.make_tensor_group([a, b], [1, 64])
        tile = tiles.current()
        pl.load(tile, group[i], [0, 0])
        pl.store(out, tile, [0, 0])
```
