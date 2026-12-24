# 算子实现

本目录存放所有 PyPTO IR 算子的**前端注册**：算子名、kwarg schema、类型推导。这些算子的
CCE 产码是分开的，在 `src/interface/pypto_pro/backend/` 下。

## 目录结构

```text
src/interface/ir/op/
├── tile_ops.cpp              # Tile 创建、视图与元数据
├── ptr_ops.cpp               # 指针、Tensor 视图与动态输入
├── memory_ops.cpp            # 数据搬运与元素读写
├── matmul_ops.cpp            # 矩阵计算
├── elementwise_ops.cpp       # 逐元素、广播、布局与类型转换
├── reduction_ops.cpp         # 行列归约
├── vector_ops.cpp            # gather/scatter、排序与直方图
├── system_ops.cpp            # 同步、屏障、缓存控制与系统查询
├── atomic_ops.cpp            # 原子操作
├── struct_ops.cpp            # 结构体操作
├── debug_ops.cpp             # 调试与 sanitizer 日志
├── dist_ops.cpp              # 分布式通信
├── simt_ops.cpp              # SIMT 算子
├── reg_ops.cpp               # 寄存器级操作（Reg API）
├── type_inference.cpp        # 共享类型推导工具
└── op_common.h               # 共享参数校验工具
```

文件按功能分类，文件名不改变 IR 算子的命名空间或显式输出约定。

## 新增一个算子

### 1. 选择或新建类别文件

按功能选择已有文件，或在本目录新建同级文件。**新建文件不需要改构建脚本**：
`framework/src/interface/CMakeLists.txt` 用 `file(GLOB ... ir/op/*.cpp ir/op/*/*.cpp)` 收集源文件，
重跑 CMake 即可。

### 2. 用流式 API 注册算子

```cpp
// 示例：在 matmul_ops.cpp 中
#include "ir/op_registry.h"
#include "ir/type.h"
#include "ir/type_inference.h"
#include "pypto_pro/error.h"

namespace pypto {
namespace ir {
namespace {

// 类型推导辅助函数（可选，便于相关算子间复用）
// args 和 kwargs 都会传进来：kwargs 承载算子的属性
TypePtr DeduceBlockMatMulType(const std::vector<ExprPtr>& args,
                              const std::vector<std::pair<std::string, std::any>>& kwargs,
                              const std::string& op_name)
{
    PRO_IR_CHECK(ExternalError::INVALID_ARGUMENT, args.size() == 0x3)
        << op_name << " requires 3 arguments (out, lhs, rhs)";
    // ... 由 args[0] 的类型推导；当某个属性会改变结果时，再看 kwargs ...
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

`REGISTER_OP` 依赖静态初始化，所以库加载时算子会自行注册，没有需要手动调用的注册函数。

关于这几个流式调用，有两点要注意：

- `set_op_category` 用于工具侧分组。取该命名空间已在用的值：
  `BlockOp`、`VFOp`、`SimtOp`、`SyncOp`、`PtrOp`、`StructOp`、`DebugOp`、`LanguageOp`。
- `set_attr<T>("name")` 声明一个关键字参数。它同时是 `ValidateKwargs` 的**白名单**，所以
  一个属性都不声明的算子会**不加拦阻地接受任何关键字**。`add_argument` 只是文档——
  没有任何代码会读回它。

### 3. 实现后端

只做前端注册的算子能被构造，但不能被编译：kernel 用了没有后端的算子，会在 CCE 产码阶段失败，
报 `Unknown call '<op>' reached CCE codegen`。产码实现放在 `src/interface/pypto_pro/backend/` 下，
用 `REGISTER_BACKEND_OP(BackendCCE, "<算子名>")` 注册。

### 4. 编写测试

- C++ 注册契约：`framework/tests/ut/interface/src/ir/`
- Python 侧可见的行为：`python/tests/ut/pypto_pro/ir/op/test_registry.py`
- 后端产出：`framework/tests/ut/interface/src/pypto_pro/backend/`

## 这种结构的好处

1. **模块化**：相关算子集中在同一类别文件
2. **可维护**：便于定位和修改特定算子
3. **可扩展**：新增算子不会让已有文件膨胀
4. **构建性能**：改动一个类别不会触发其他类别重新编译
5. **组织清晰**：按算子职责定位文件

## 现有算子

以下列出代表性算子，完整清单请看对应源码。

### 指针与张量视图（`ptr_ops.cpp`）

- `tensor.data_ptr` —— 读取张量当前的数据指针
- `ptr.make_ptr` —— 重解释指针的元素类型
- `ptr.make_tensor` —— 基于指针或已有张量构造张量视图
- `ptr.addptr` —— 按元素语义偏移裸指针

### Block 及相关算子

- **Tile 管理**（`tile_ops.cpp`）：`block.make_mutex_tile`、`block.subview`、`block.set_validshape`
- **数据搬运**（`memory_ops.cpp`）：`block.load`、`block.store`、`block.move`、`block.insert`
- **逐元素与广播**（`elementwise_ops.cpp`）：`block.add`、`block.sel`、`block.row_expand`
- **矩阵计算**（`matmul_ops.cpp`）：`block.matmul`、`block.matmul_acc`、`block.matmul_mx`
- **归约**（`reduction_ops.cpp`）：`block.row_sum`、`block.col_max`
- **向量索引与排序**（`vector_ops.cpp`）：`block.gather`、`block.sort32`、`block.histogram`
- **原子操作**（`atomic_ops.cpp`）：`block.atomic_rmw`、`block.atomic_cas`
- **结构体**（`struct_ops.cpp`）：`struct.create`、`struct.set`

### 寄存器级操作（`reg_ops.cpp`）

vector-function 算子，在 VF section 内发射。寄存器由赋值形式（`dst = vf.xxx(...)`）隐式声明。

- `vf.reg_tensor`、`vf.mask_reg` —— 寄存器声明（不可直接调用）
- `vf.create_mask`、`vf.update_mask` —— 谓词寄存器
- `vf.load_align`、`vf.store_align` —— 对齐的加载 / 存储
- `vf.full`、`vf.add`、`vf.max`、`vf.reduce_sum` —— 广播与计算

### SIMT 算子（`simt_ops.cpp`）

- `simt.thread_idx`、`simt.block_idx`、`simt.block_dim`、`simt.grid_dim`、
  `simt.linear_thread_idx` —— 上下文查询
- `simt.exp`、`simt.sqrt`、`simt.abs`、`simt.fma` —— 标量数学
- `simt.atomic_add`、`simt.atomic_cas` —— 原子操作
- `simt.syncthreads`、`simt.threadfence` —— 同步

### 系统控制（`system_ops.cpp`）

- `get_block_idx`、`get_block_num`、`get_spr`、`get_cycle` —— 作用域和寄存器查询
- `system.dcci`、`system.icache_preload` —— 缓存控制

- `system.sync_src_dyn`、`system.sync_dst_dyn` —— pipe 事件的 set / wait
- `system.bar_m`、`system.bar_mte1`、`system.bar_mte2`、`system.bar_mte3`、`system.bar_all` —— 屏障
- `system.set_cross_core`、`system.wait_cross_core` —— 跨核同步

### 调试（`debug_ops.cpp`）

- `debug.dump_tensor`、`debug.dump_tile` —— dump 数据
- `debug.printf`、`debug.assert`、`debug.trap`

## 另见

- [类型推导头文件](../../../../include/ir/type_inference.h)
- [类型推导实现](type_inference.cpp)
- [算子注册表头文件](../../../../include/ir/op_registry.h)
- [算子注册表实现](../op_registry.cpp)
- [CCE 后端实现](../../pypto_pro/backend/)
