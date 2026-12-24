# Operator Implementations

This directory contains the frontend registration for all PyPTO IR operators: each operator's
name, its kwarg schema, and its type deduction. The CCE code generation for these operators
lives separately, under `src/interface/pypto_pro/backend/`.

## Directory Structure

```text
src/interface/ir/op/
├── tile_ops.cpp              # Tile creation, views, and metadata
├── ptr_ops.cpp               # Pointers, tensor views, and dynamic input
├── memory_ops.cpp            # Data movement and element access
├── matmul_ops.cpp            # Matrix computation
├── elementwise_ops.cpp       # Elementwise, broadcast, layout, and conversion
├── reduction_ops.cpp         # Row and column reductions
├── vector_ops.cpp            # Gather/scatter, sorting, and histograms
├── system_ops.cpp            # Synchronization, barriers, cache control, and system queries
├── atomic_ops.cpp            # Atomic operations
├── struct_ops.cpp            # Struct operations
├── debug_ops.cpp             # Debugging and sanitizer logging
├── dist_ops.cpp              # Distributed communication
├── simt_ops.cpp              # SIMT operators
├── reg_ops.cpp               # Register-level operations (Reg API)
├── type_inference.cpp        # Shared type deduction helpers
└── op_common.h               # Shared operand validation helpers
```

Files are organized by function. File names do not change operator namespaces or the explicit-output convention.

## Adding a New Operator

### 1. Choose or create a category file

Pick a file by function, or add a sibling file in this directory. A new file needs no build change: `framework/src/interface/CMakeLists.txt`
collects sources with `file(GLOB ... ir/op/*.cpp ir/op/*/*.cpp)`, so re-running CMake picks
it up.

### 2. Register the operator using the fluent API

```cpp
// Example: in matmul_ops.cpp
#include "ir/op_registry.h"
#include "ir/type.h"
#include "ir/type_inference.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace ir {
namespace {

// Helper for type deduction (optional, for code reuse across related operators).
// Both args and kwargs are passed in: kwargs carry the operator's attributes.
TypePtr DeduceBlockMatMulType(const std::vector<ExprPtr>& args,
                              const std::vector<std::pair<std::string, std::any>>& kwargs,
                              const std::string& op_name)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x3)
        << op_name << " requires 3 arguments (out, lhs, rhs)";
    // ... deduce from args[0]'s type, and from kwargs when an attribute changes the result ...
    return args[0]->GetType();
}

} // namespace

REGISTER_OP("block.matmul_example")
    .set_op_category("BlockOp")
    .set_description("Matrix multiplication of two tiles into a pre-allocated output tile")
    .add_argument("out", "Pre-allocated output tile (TileType)")
    .add_argument("lhs", "Left-hand side tile (TileType)")
    .add_argument("rhs", "Right-hand side tile (TileType)")
    .set_attr<bool>("a_trans")
    .f_deduce_type([]([[maybe_unused]] const std::vector<ExprPtr>& args,
                      [[maybe_unused]] const std::vector<std::pair<std::string, std::any>>& kwargs) {
        return DeduceBlockMatMulType(args, kwargs, "block.matmul_example");
    });

} // namespace ir
} // namespace pypto
```

`REGISTER_OP` uses static initialization, so the operator registers itself when the library
loads; there is no registration function to call.

Two things about the fluent calls:

- `set_op_category` groups the operator for tooling. Use the value the namespace already uses:
  `BlockOp`, `VFOp`, `SimtOp`, `SyncOp`, `PtrOp`, `StructOp`, `DebugOp`, `LanguageOp`.
- `set_attr<T>("name")` declares one keyword argument. It is also the allow-list that
  `ValidateKwargs` checks against, so an operator that declares no attribute accepts any
  keyword without complaint. `add_argument` is documentation only - nothing reads it back.

### 3. Implement the backend

Frontend registration alone makes an operator constructible but not compilable: a kernel that
uses an operator with no backend fails in CCE codegen with `Unknown call '<op>' reached CCE
codegen`. Add the code generation under `src/interface/pypto_pro/backend/` with
`REGISTER_BACKEND_OP(BackendCCE, "<op name>")`.

### 4. Write tests

- C++ registration contract: `framework/tests/ut/interface/src/ir/`
- Python-visible behaviour: `python/tests/ut/pypto_pro/ir/op/test_registry.py`
- Backend output: `framework/tests/ut/interface/src/pypto_pro/backend/`

## Benefits of This Structure

1. **Modularity**: related operators share a category file
2. **Maintainability**: easy to find and modify a specific operator
3. **Scalability**: adding operators does not bloat existing files
4. **Build performance**: changing one category does not recompile the others
5. **Clear organization**: operator files are organized by function

## Current Operators

A representative sample follows; read the source files for the complete list.

### Pointer and tensor views (`ptr_ops.cpp`)

- `tensor.data_ptr` - read the tensor's current data pointer
- `ptr.make_ptr` - reinterpret a pointer's element type
- `ptr.make_tensor` - build a tensor view from a pointer or an existing tensor
- `ptr.addptr` - offset a raw pointer with element semantics

### Block and related operators

- **Tile management** (`tile_ops.cpp`): `block.make_mutex_tile`, `block.subview`, `block.set_validshape`
- **Memory** (`memory_ops.cpp`): `block.load`, `block.store`, `block.move`, `block.insert`
- **Elementwise and broadcast** (`elementwise_ops.cpp`): `block.add`, `block.sel`, `block.row_expand`
- **Matmul** (`matmul_ops.cpp`): `block.matmul`, `block.matmul_acc`, `block.matmul_mx`
- **Reduction** (`reduction_ops.cpp`): `block.row_sum`, `block.col_max`
- **Vector indexing and sorting** (`vector_ops.cpp`): `block.gather`, `block.sort32`, `block.histogram`
- **Atomics** (`atomic_ops.cpp`): `block.atomic_rmw`, `block.atomic_cas`
- **Structs** (`struct_ops.cpp`): `struct.create`, `struct.set`

### Register-level operations (`reg_ops.cpp`)

Vector-function operators, emitted inside a VF section. Registers are declared implicitly by
the assignment form (`dst = vf.xxx(...)`).

- `vf.reg_tensor`, `vf.mask_reg` - register declarations (not callable directly)
- `vf.create_mask`, `vf.update_mask` - predicate registers
- `vf.load_align`, `vf.store_align` - aligned load / store
- `vf.full`, `vf.add`, `vf.max`, `vf.reduce_sum` - broadcast and compute

### SIMT operators (`simt_ops.cpp`)

- `simt.thread_idx`, `simt.block_idx`, `simt.block_dim`, `simt.grid_dim`,
  `simt.linear_thread_idx` - context queries
- `simt.exp`, `simt.sqrt`, `simt.abs`, `simt.fma` - scalar math
- `simt.atomic_add`, `simt.atomic_cas` - atomics
- `simt.syncthreads`, `simt.threadfence` - synchronisation

### System control (`system_ops.cpp`)

- `get_block_idx`, `get_block_num`, `get_spr`, `get_cycle` - scope and register queries
- `system.dcci`, `system.icache_preload` - cache control

- `system.sync_src_dyn`, `system.sync_dst_dyn` - pipe event set / wait
- `system.bar_m`, `system.bar_mte1`, `system.bar_mte2`, `system.bar_mte3`, `system.bar_all` - barriers
- `system.set_cross_core`, `system.wait_cross_core` - cross-core synchronisation

### Debug (`debug_ops.cpp`)

- `debug.dump_tensor`, `debug.dump_tile` - dump data
- `debug.printf`, `debug.assert`, `debug.trap`

## See Also

- [Type Inference Header](../../../../include/ir/type_inference.h)
- [Type Inference Implementation](type_inference.cpp)
- [Operator Registry Header](../../../../include/ir/op_registry.h)
- [Operator Registry Implementation](../op_registry.cpp)
- [CCE Backend Implementations](../../pypto_pro/backend/)
