# Automatic CV Parallel Pipeline

<!-- md-trans-meta sourceCommit=6d462eb91e1be85bc92f842fd449c778962e7249 translatedAt=2026-11-15T02:06:49.158Z pushedAt=2026-11-18T06:03:01.338Z nl=2 -->

## Description

In a CV fusion operator, the Cube and Vector computations depend on each other. If they are executed as a serial pipeline, one core can only idle while the other core is working. To improve the parallelism between Cube and Vector, the upstream core computes several iterations ahead, while the downstream core processes the data of earlier iterations that the upstream core has already completed. The two cores work simultaneously at staggered rhythms, thereby hiding each other's waiting time.

Automatic CV parallel pipeline is a compile-time transformation in pypto_pro.language.jit. It provides two capabilities:

- **Automatic pipeline scheduling**: automatically rewrites the hand-written serial pipeline kernel code of a CV fusion operator into a parallel pipeline version to improve performance;
- **Automatic inter-core synchronization**: the framework inserts synchronization between producers and consumers according to buffer accesses and the event IDs you configure.

The following figure compares the execution diagrams of the same operator (4 stages, with Cube/Vector alternating) under the serial pipeline and the parallel pipeline (Cube executed 2 iterations ahead):

**Figure 1** Execution rhythm comparison between the serial pipeline and the parallel pipeline

![Execution rhythm comparison between the serial pipeline and the parallel pipeline](../../../figures/pro/pro_parallel_pipeline_serial_vs_parallel.svg "Execution rhythm comparison between the serial pipeline and the parallel pipeline")

In the figure, `sN·iM` indicates that stage N is processing the data of iteration M, and the width of each cell represents the duration of that stage (the duration of each stage differs, and the values in the figure are illustrative).

Note that the upper limit of the pipelining benefit is determined by **the slower core**: in the figure, the per-iteration duration on the Vector side is higher than that on the Cube side, so the steady-state rhythm is determined by the Vector side, and the Cube side has waiting gaps. The more balanced the stage division (the closer the durations of the two cores), the fuller the pipeline is filled and the higher the benefit. In addition, establishing and draining the pipeline each require several beats. The more iterations there are, the lower the proportion of this overhead.

## Usage

The usage constraints of the automatic CV parallel pipeline are listed in the "Notes" following each usage step. Check the corresponding step during development.

### Writing the Stage Function

You need to divide the operator into several computation flows, each corresponding to a stage function identified by the @pypto_pro.language.pipeline.stage decorator.

```python
import pypto_pro.language as pl

@pl.pipeline.stage
def stage1(ki, a, b_l1, a_l1_db, left_db, right_db, acc_db, mm1_vec_db):
    """Cube: mm1 = A_i @ B"""
    cur_a = a_l1_db.next()
    pl.load(cur_a, a, [ki * TILE, 0])
    ...  # Ordinary Tile/Buffer operations; no synchronization needs to be written
```

> [!NOTE]
>
> - A stage function cannot nest another stage and cannot have a return value. An ordinary function called by a stage cannot return a Tile or Tile Group.
> - The parameters of a stage function support scalars (integers, floating-point numbers, and booleans), fixed-length one-dimensional scalar arrays, Tensor, TensorGroup, Tile, Tile Group, ordinary tuples, the return value of `pypto_pro.language.make_tuple()`, and structs created by `pypto_pro.language.struct()` or declared with the `pypto_pro.language.struct` decorator. A struct is snapshotted field by field into the pipeline context: it must be created outside the pipeline loop and have its fields updated inside the loop. Struct fields support only scalars and fixed-length one-dimensional scalar arrays. `pypto_pro.language.struct_array()` is not supported. A struct returned by a helper outside the pipeline loop can be bound to a variable and then passed as a stage argument; create the struct once outside the pipeline loop instead of creating it separately in each branch and then merging the results. The values in `pypto_pro.language.make_tuple()` and ordinary tuples must be determined outside the pipeline loop and must not change across iterations within the loop.

### Declaring Cross-Core Shared Buffers

Adjacent Cube and Vector stages can exchange data through on-chip buffers, GM, or both in the same pipeline. A slot is one position in a rotating buffer.

| Memory | Declaration | One slot |
|---|---|---|
| UB or L1 Buffer | [pypto_pro.language.make_tile_group](../../../../api/pro_api/SIMD-API/resource_management/make_tile_group.md) | One Tile |
| GM | [pypto_pro.language.make_tensor_group](../../../../api/pro_api/SIMD-API/resource_management/make_tensor_group.md) | One ND Tensor view |

Configure `fwd_ids` or `bwd_ids` to insert synchronization in the corresponding direction, even with `preload=0`. Even if you need only one slot, declare the cross-core buffer as a TileGroup or TensorGroup with event IDs. Configure both directions when cycling through the same slots.

| Parameter | Producer | Consumer | Effect |
|---|---|---|---|
| `fwd_ids` | Signals after writing | Waits before reading | The consumer reads only after the write completes. |
| `bwd_ids` | Waits before overwriting | Signals after reading | The producer overwrites a slot only after the read completes. |

If you configure only one direction, ensure the other dependency yourself. For example, with only `fwd_ids`, the producer may overwrite a slot before the consumer finishes reading it. The `mutex_ids` parameter controls Tile synchronization within a core and cannot replace cross-core synchronization.

#### Configuring Event IDs and Slot Rotation

Each direction uses `ids[t % len(ids)]`, where `t` counts tasks starting at zero. Both stages must select the same single slot for each task. Use either of the following approaches on both sides.

- **Cursor**. Call `group.next()` once per task in each stage. The first call returns `group[0]`. Subsequent calls cycle through the slots in order. To access the same slot more than once, assign the result to a variable.
- **Index**. Use the same consecutive task number and starting offset in both stages. For example, with a depth of 3, `group[(t + 1) % 3]` selects slots 1, 2, 0, 1, 2, 0 in sequence. Indexing leaves the cursor unchanged. For nested loops or skipped iterations, count the tasks actually executed so that you neither repeat nor skip slots at loop boundaries.

> [!NOTE]
>
> - Cross-core Buffers and intra-core Buffers must be declared in the kernel function body, outside all loops, and can also be returned by an ordinary function called in the kernel function body. They cannot be written inside a stage, nor inside an ordinary function called by a stage.
> - The return value of a declaration must be bound to a variable in the kernel function body and cannot be passed directly as an argument to a call.
> - Each Buffer must use a different variable name, and names cannot be duplicated across different sections.
> - Automatic pipelining does not track individual Tiles created by [pypto_pro.language.make_tile](../../../../api/pro_api/SIMD-API/resource_management/make_tile.md) or individual Tensors created by [pypto_pro.language.make_tensor](../../../../api/pro_api/SIMD-API/resource_management/make_tensor.md). It does not insert cross-core synchronization for them or check whether their addresses overlap with cross-core buffers. Ensure that their addresses do not conflict.
> - When an operation uses such a Tile, the framework warns that the Tile is untracked. It does not warn about missing cross-core synchronization for such a Tensor or a TensorGroup without cross-core event IDs.
> - In each pipeline that uses a cross-core buffer, exactly two adjacent stages must access it. One stage produces the data and the next consumes it on the other core. Pass data to later stages one stage at a time.
> - Each of `fwd_ids` and `bwd_ids` accepts a nonempty list or tuple of compile-time integers in the range 0 to 15. Each direction takes either one ID per slot or one shared ID. Sharing an ID can reduce parallelism. GM and on-chip buffers draw from the same pool of event IDs in a pipeline. Use distinct IDs for different buffers and directions.
> - With `preload=0`, a cross-core buffer needs at least one slot. With `preload>0`, number the stages from 1 in source order. An odd-numbered producer requires at least 2 slots. An even-numbered producer requires at least `preload` slots. The compiler reports the required minimum if there are too few slots.
> - When changing the slot count, recalculate the storage required and adjust each direction that uses one ID per slot.

#### Using UB or L1 Buffer

The `target_memory` parameter specifies where the Tile resides. In this example, Cube writes results to `mm1_vec_db` in UB and Vector reads them. Each Tile has one intra-core mutex ID, and each direction uses two cross-core event IDs.

```python
import pypto_pro.language as pl

mm1_vec_db = pl.make_tile_group(
    type=pl.TileType(shape=[TILE_HALF, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
    addrs=0x0000,
    mutex_ids=[12, 13],
    fwd_ids=[0, 1],
    bwd_ids=[2, 3],
)
```

> [!NOTE]
>
> - When reusing addresses, at most two Buffers are allowed to be reused, and the number of Tiles and `mutex_ids` of both must be consistent; different `mutex_ids` cannot form address mutual exclusion.
> - When adjusting the number of Tiles, you also need to synchronously adjust the number of `mutex_ids` and the address space occupied by the Buffer.

#### Using GM

In this example, Cube writes results to the GM double buffer `mm1_gm_db` and Vector reads them. Declare the buffer outside all loops in the kernel. Each CV execution group uses two 64 × 64 FP32 Tensors, for a total of 32768 bytes. The kernel parameter `ws` has type `pl.Ptr[pl.DT_UINT8]`, so the offset is in bytes.

```python
import pypto_pro.language as pl

group_id = pl.get_block_idx() // pl.get_subblock_num()
base = pl.addptr(ws, group_id * (2 * 64 * 64 * 4))
mm1_gm_db = pl.make_tensor_group(
    base, [64, 64], dtype=pl.DT_FP32,
    depth=2,
    fwd_ids=[0, 1],
    bwd_ids=[2, 3],
)
```

The AIC and AIVs in each group use the same `group_id` to locate their shared GM region. For other pointer types, express the offset for `pypto_pro.language.addptr` in elements of the input pointer type.

> [!NOTE]
>
> - Automatic pipelining does not support deriving a pointer or a new view from a Tensor selected from a GM cross-core buffer.
> - GM cross-core buffers do not support `mutex_ids` or address reuse. The framework neither allocates GM nor checks for overlapping GM addresses. Provide disjoint regions for execution groups, buffers, and slots, with sufficient capacity and proper alignment.

For example, in FlashAttention, Cube writes QK to GM. Vector reads QK, computes softmax, and writes the result P to an L1 Buffer. Cube reads P, computes PV, and writes PV to a separate GM region. Vector reads PV and updates the output. Use separate TensorGroups for QK and PV and a TileGroup for P.

### Writing the Main Loop

In the main loop, stage functions are written in dependency order, and the stages must alternate between CV.

```python
import pypto_pro.language as pl

for ki in pl.range(0, N_ITER):
    with pl.section_cube():
        stage1(ki, a, b_l1, a_l1_db, left_db, right_db, acc_db, mm1_vec_db)
    with pl.section_vector():
        stage2(ki, sub_id, mm1_vec_db, relu_vec_db, relu_nz_db, p_mat_db)
    with pl.section_cube():
        stage3(ki, d_l1, p_mat_db, left_db, right_db, acc_db, out_vec_db)
    with pl.section_vector():
        stage4(ki, sub_id, out, out_vec_db)
```

Multiple independent for loops can be written in a single kernel. Each loop undergoes its own pipeline transformation without affecting the others. The multiple loops execute sequentially in source code order, and preload can be configured per loop (see the next section). The full-core synchronization between two adjacent pipelines is automatically inserted by the framework and does not need to be written manually.

```python
import pypto_pro.language as pl

for ki in pl.range(0, N_ITER):        # First pipeline
    with pl.section_cube():
        stage1(ki, ...)
    with pl.section_vector():
        stage2(ki, ...)

# The full-core synchronization here is automatically inserted by the framework and does not need to be written manually

for kj in pl.range(0, M_ITER):        # Second pipeline
    with pl.section_cube():
        stage3(kj, ...)
    with pl.section_vector():
        stage4(kj, ...)
```

> [!NOTE]
>
> - Stage calls of the same pipeline must be placed in the same for loop. The loop step must be positive, and reverse iteration is not supported. Each `section_cube()` or `section_vector()` block can contain only one stage call, and stages must be strictly alternated between Cube and Vector. No other statements can be inserted between the first stage and the last stage.
> - Cross-core Buffers, and intra-core Buffers that reuse addresses with cross-core Buffers, cannot be directly obtained or operated on inside the pipeline loop body. These operations should be placed in stage functions. The same stage function can be called only once in a pipeline, and different stage functions cannot have the same name.
> - An if statement can be used to control whether a stage is executed, but the condition must be a compile-time constant. When calling `group.next()` outside the pipeline loop to obtain a Tile, a separate assignment statement is required and it cannot be embedded in other expressions. The same variable can obtain a Tile only once; use multiple variables when multiple Tiles are needed.
> - A kernel can contain multiple independent pipeline loops, but these loops cannot be nested in the same outer loop. Full-core synchronization between loops is automatically inserted by the framework. Do not use framework-reserved variable names starting with `_pl_` inside the kernel.

### Enabling Pipeline Transformation

In the pypto_pro.language.jit API, configure it through the PipelineConfig parameter:


| Parameter    | Description                                                                                                                                                                                                      |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| preload | Indicates the number of iterations that the upstream core computes in advance. The type is int or list[int]. When a single integer is passed, all pipeline loops in the kernel share this value. When a list is passed, each pipeline loop is configured separately in source code order. A loop with a value of 0 is not rewritten into a pipeline; only inter-core synchronization is inserted into the original serial loop. |

**Recommended process**: First configure **preload=0** and run to confirm that the serial version is accurate, then gradually increase preload to enable the pipeline. While increasing preload, check whether the number of slots in each cross-core buffer is sufficient according to the instructions following [Declaring Cross-Core Shared Buffers](#declaring-cross-core-shared-buffers). When there are multiple pipeline loops, you can set only one of them to 0 (for example, preload=[0, 2]) to verify the serial accuracy of that pipeline separately.

Measure the impact of both `preload` and the slot count. If additional slots do not improve performance, reduce storage while meeting the minimum slot count, then verify accuracy and performance again.

> [!NOTE]
>
> - `preload` must be greater than or equal to 0. When a list is passed, the list length must match the number of pipeline loops in the kernel.

```python
import pypto_pro.language as pl

@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=0))
def pipeline_demo_kernel(...):
    ...
```

```python
import pypto_pro.language as pl

@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=2))
def pipeline_demo_kernel(...):
    ...
```

```python
import pypto_pro.language as pl

# The kernel contains two pipeline loops: the first has preload=1, and the second has preload=2
@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=[1, 2]))
def pipeline_demo_kernel(...):
    ...
```

### Viewing the Generated Code

The parallel pipeline code automatically generated by the framework is saved in the compilation output directory under the file name pipeline_generated.py. You can continue to modify and debug based on this code.

## Examples

```python
import os

import pypto_pro.language as pl
import pytest
import torch
import torch_npu

ST_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
ST_DEVICE = f"npu:{ST_DEVICE_ID}"

TILE = 64
TILE_HALF = TILE // 2  # dual mode splits along M, and each AIV processes half
N_ITER = 4


@pl.pipeline.stage
def stage1(ki, a, b_l1, a_l1_db, left_db, right_db, acc_db, mm1_vec_db):
    """Cube: mm1 = A_i @ B"""
    cur_a = a_l1_db.next()
    pl.load(cur_a, a, [ki * TILE, 0])
    b_slot = b_l1.current()
    left = left_db.next()
    right = right_db.next()
    acc = acc_db.next()
    pl.move(left, cur_a)
    pl.move(right, b_slot)
    pl.matmul(acc, left, right)
    mm1_vec = mm1_vec_db.next()
    # DualModeSplitM: the acc of [TILE, TILE] is split along M, and each AIV takes [TILE_HALF, TILE]
    pl.move(mm1_vec, acc, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)


@pl.pipeline.stage
def stage2(ki, sub_id, mm1_vec_db, relu_vec_db, relu_nz_db, p_mat_db):
    """Vector: apply relu to this AIV's half, convert to NZ, and insert it back into the L1 Buffer by row offset"""
    mm1_vec = mm1_vec_db.next()
    relu_vec = relu_vec_db.next()
    pl.relu(relu_vec, mm1_vec)
    relu_nz = relu_nz_db.next()
    pl.move(relu_nz, relu_vec)  # ND -> NZ, insert requires the source Tile to be NZ
    p_mat = p_mat_db.next()
    pl.insert(p_mat, relu_nz, [sub_id * TILE_HALF, 0])


@pl.pipeline.stage
def stage3(ki, d_l1, p_mat_db, left_db, right_db, acc_db, out_vec_db):
    """Cube: mm2 = relu(mm1) @ D"""
    d_slot = d_l1.current()
    p_mat = p_mat_db.next()
    left = left_db.next()
    right = right_db.next()
    acc = acc_db.next()
    pl.move(left, p_mat)
    pl.move(right, d_slot)
    pl.matmul(acc, left, right)
    out_vec = out_vec_db.next()
    pl.move(out_vec, acc, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)


@pl.pipeline.stage
def stage4(ki, sub_id, out, out_vec_db):
    """Vector: Each AIV writes back half of the result of this iteration."""
    out_vec = out_vec_db.next()
    pl.store(out, out_vec, [ki * TILE + sub_id * TILE_HALF, 0])


@pl.jit(auto_mutex=True, pipeline=pl.pipeline.PipelineConfig(preload=2))
def pipeline_demo_kernel(
    a: pl.Tensor[[N_ITER * TILE, TILE], pl.DT_FP32],
    b: pl.Tensor[[TILE, TILE], pl.DT_FP32],
    d: pl.Tensor[[TILE, TILE], pl.DT_FP32],
    out: pl.Tensor[[N_ITER * TILE, TILE], pl.DT_FP32],
):
    # ===== Cross-core shared Buffer: Declare fwd_ids/bwd_ids, and the framework automatically inserts synchronization based on them =====
    mm1_vec_db = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_HALF, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addrs=0x0000, mutex_ids=[12, 13], fwd_ids=[0, 1], bwd_ids=[2, 3],
    )
    p_mat_db = pl.make_tile_group(
        type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=0x8000, mutex_ids=[14, 15], fwd_ids=[4, 5], bwd_ids=[6, 7],
    )
    out_vec_db = pl.make_tile_group(
        type=pl.TileType(shape=[TILE_HALF, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addrs=0x10000, mutex_ids=[16, 17], fwd_ids=[8, 9], bwd_ids=[10, 11],
    )

    # ===== Cube-side local Buffer =====
    with pl.section_cube():
        a_l1_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x0000, mutex_ids=[0, 1],
        )
        b_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x10000, mutex_ids=[2],
        )
        d_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=0x14000, mutex_ids=[3],
        )
        left_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Left, layout=pl.NZ),
            addrs=0x0000, mutex_ids=[4, 5],
        )
        right_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
            addrs=0x0000, mutex_ids=[6, 7],
        )
        acc_db = pl.make_tile_group(
            type=pl.TileType(
                shape=[TILE, TILE], dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Acc, layout=pl.NZ, fractal=1024,
            ),
            addrs=0x0000, mutex_ids=[8, 9, 10, 11],
        )
        # Move B and D in once outside the loop and reuse them throughout
        b_slot = b_l1.current()
        d_slot = d_l1.current()
        pl.load(b_slot, b, [0, 0])
        pl.load(d_slot, d, [0, 0])

    # ===== Vector-side local Buffer =====
    with pl.section_vector():
        sub_id = pl.get_subblock_idx()
        relu_vec_db = pl.make_tile_group(
            type=pl.TileType(shape=[TILE_HALF, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=0x8000, mutex_ids=[18, 19],
        )
        relu_nz_db = pl.make_tile_group(
            type=pl.TileType(
                shape=[TILE_HALF, TILE], dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Vec, layout=pl.NZ,
            ),
            addrs=0x18000, mutex_ids=[20, 21],
        )

    # ===== Pipeline loop: Call the 4 stages alternately by Cube/Vector =====
    for ki in pl.range(0, N_ITER):
        with pl.section_cube():
            stage1(ki, a, b_l1, a_l1_db, left_db, right_db, acc_db, mm1_vec_db)
        with pl.section_vector():
            stage2(ki, sub_id, mm1_vec_db, relu_vec_db, relu_nz_db, p_mat_db)
        with pl.section_cube():
            stage3(ki, d_l1, p_mat_db, left_db, right_db, acc_db, out_vec_db)
        with pl.section_vector():
            stage4(ki, sub_id, out, out_vec_db)


@pytest.mark.soc("950")
def test_pipeline_demo_kernel():
    device = ST_DEVICE
    torch.npu.set_device(device)
    torch.manual_seed(0)
    a = torch.randn(N_ITER * TILE, TILE, device=device, dtype=torch.float32)
    b = torch.randn(TILE, TILE, device=device, dtype=torch.float32)
    d = torch.randn(TILE, TILE, device=device, dtype=torch.float32)
    out = torch.zeros(N_ITER * TILE, TILE, device=device, dtype=torch.float32)

    pipeline_demo_kernel[None, 1](a, b, d, out)
    torch.npu.synchronize()

    ref = torch.relu(a @ b) @ d
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
```

### Pipeline and Synchronization Relationship of the Complete Example

The following figure corresponds to the `N_ITER=4` and `preload=2` configuration of the complete example above. `sN·iM` indicates that stage N is processing the M-th iteration. The two AIVs execute the same Vector stage and each processes half of the M direction, so they are merged into a single Vector lane in the figure. The box widths and gaps are used to illustrate the execution time and waiting relationship of each stage, and do not represent actual execution cycles.

Cross-core synchronization IDs rotate according to the Buffer slots corresponding to logical iterations, rather than being assigned by AIV number. Taking `mm1_vec_db` as an example, `stage1(i0)` notifies `stage2(i0)` through Forward ID 0, and `stage1(i1)` notifies `stage2(i1)` through Forward ID 1. Subsequently, `i2` and `i3` reuse slot 0 and slot 1, respectively. When the two AIVs execute the same Vector stage iteration, they use the same cross-core event corresponding to that iteration. The default `INTRA_BLOCK` synchronization mode handles the handover between the AIC and the two AIVs.

**Figure 2** Execution order and synchronization relationship of the complete example when preload=2

![Pipeline and synchronization relationship of the complete example of automatic CV parallel pipeline](../../../figures/pro/pro_auto_parallel_pipeline_example.svg "Pipeline and synchronization relationship of the complete example of automatic CV parallel pipeline")

- **Parallel preload**: During the fill phase, the preceding stages first process two iterations. After entering the steady state, the Cube side interleaves `stage1(i+2)` and `stage3(i)`, while the Vector side interleaves `stage2(i+2)` and `stage4(i)`. The AIC and AIVs process data of different iterations simultaneously. After the main loop ends, the compiler continues to drain the `stage3` and `stage4` tasks that have already entered the pipeline.
- **Inter-core synchronization**: The compiler automatically inserts `set_cross_core` and `wait_cross_core` based on the `fwd_ids` and `bwd_ids` of the cross-core Buffers. `mm1_vec_db` uses Forward IDs 0/1 and Backward IDs 2/3, `p_mat_db` uses Forward IDs 4/5 and Backward IDs 6/7, and `out_vec_db` uses Forward IDs 8/9 and Backward IDs 10/11. Forward events ensure that the consumer waits for the data to be written, while Backward events ensure that the producer waits for the consumer to finish using the data before overwriting the corresponding slot.
- **Intra-core synchronization**: `auto_mutex=True` manages, based on the `mutex_ids` of each Tile Group, the read/write of Tiles, slot rotation, and address reuse among different pipeline units within the same AIC or AIV. `mutex_ids` handles intra-core synchronization, while `fwd_ids` and `bwd_ids` handle data handover between the AIC and AIVs. Their scopes of effect are different.

In this example, `mm1_vec_db` and `out_vec_db` are written by the odd-numbered stage1 and stage3, respectively, so at least 2 Tiles are required. `p_mat_db` is written by the even-numbered stage2, so its Tile count cannot be less than `preload`. Since `preload=2` here, all three cross-core Buffers are configured with 2 Tiles.

> [!NOTE]
>
> - This example is designed for a single 1:2 CV execution group, so `block_dim` is set to 1. When extending to multiple execution groups, use `pypto_pro.language.get_block_idx()` to divide the GM data and output range processed by each execution group. For a complete description of `block_dim`, see [Kernel Function](../development/kernel_function.md#meaning-and-setting-of-blockdim).
