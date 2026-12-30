# JIT编译

使用`@pypto_pro.language.jit()`声明的Kernel在首次启动时完成解析、代码生成和编译，不需要单独执行编译命令。JIT适合Kernel开发、功能验证和性能调试。

## JIT编译流程

首次启动Kernel时依次执行以下步骤：

1. 绑定Kernel实参和启动配置，确定动态参数与编译期特化信息。
2. 解析Kernel函数体，生成PyPTO IR并进行校验。
3. 对IR进行必要转换，生成Device代码和Host侧Launcher。
4. 编译并加载产物，然后向指定Stream下发Kernel。

编译和执行都由一次Kernel调用触发。Kernel启动相对于Host异步，但首次调用会先等待当前编译实例生成完成。

## 触发JIT编译

Kernel首次通过`kernel[stream, block_dim](...)`启动时触发JIT编译。以下以已定义的`add_kernel`为例，展示首次启动和同一编译签名下的复用：

```python
import torch
import torch_npu


x = torch.rand(64, 64, device="npu:0", dtype=torch.float16)
y = torch.rand_like(x)
out = torch.empty_like(x)

# 首次启动：编译并执行。
add_kernel[None, 1](x, y, out)
torch.npu.synchronize()

# 编译签名相同时复用当前进程中的编译结果。
add_kernel[None, 1](x, y, out)
```

Kernel的定义和启动语法参考[Kernel核函数](../kernel_function.md)。

### 查询可用核数

设置`block_dim`前，建议使用PyTorch NPU接口查询目标Stream当前可用的最大核数：

<!-- npu="950" id1 -->
#### 查询混合Kernel的可用核数（Ascend 950PR&950DT系列产品）

混合Kernel中，每个逻辑Block使用一个Cube核和两个Vector核。

```python
import torch
import torch_npu


stream = torch.npu.current_stream()
limits = torch.npu.get_stream_limit(stream)
max_vector_blocks = limits["vector_core_num"]
max_cube_blocks = limits["cube_core_num"]
max_mixed_blocks = min(max_cube_blocks, max_vector_blocks // 2)
```
<!-- end id1 -->

<!-- npu="960" id2 -->
#### 查询混合Kernel的可用核数（Ascend 960DT系列产品）

混合Kernel中，每个逻辑Block使用一个Cube核和一个Vector核。

```python
import torch
import torch_npu


stream = torch.npu.current_stream()
limits = torch.npu.get_stream_limit(stream)
max_vector_blocks = limits["vector_core_num"]
max_cube_blocks = limits["cube_core_num"]
max_mixed_blocks = min(max_cube_blocks, max_vector_blocks)
```
<!-- end id2 -->

#### 设置block_dim

纯Vector、纯Cube和混合Kernel分别以对应的`max_*_blocks`作为`block_dim`上限，再根据任务数量选择逻辑核数。若只需查询Device级限制，可使用`torch.npu.get_device_limit(torch.npu.current_device())`；指定Stream启动时，以目标Stream的查询结果为准。`block_dim`的含义和调用形式参见[Kernel核函数](../kernel_function.md#blockdim的含义与设置)。

## 编译签名与复用

同一Kernel对象按照编译签名区分编译实例。以下信息可能产生不同实例：

| 信息                           | 对编译实例的影响                                                                                           |
| ------------------------------ | ---------------------------------------------------------------------------------------------------------- |
| Tensor固定维度                 | 声明为固定值的维度在Kernel定义时编入IR，调用时Tensor的对应维度必须匹配。                                   |
| pypto_pro.language.STATIC维度  | 运行时取值参与特化，值变化时生成新实例。                                                                   |
| pypto_pro.language.DYNAMIC维度 | 维度值不参与特化，值变化时复用实例。                                                                       |
| Scalar入参（DT_*）             | 数据类型由Kernel参数标注确定，实参值在运行时传入；值变化时复用实例。                                       |
| TilingKey                      | 每个合法Key对应一个专用实例。                                                                              |
| datatype                       | 每组数据类型组合对应一个专用实例。                                                                         |
| 编译目标                       | 显式指定的目标在Kernel对象创建时确定；未指定时在首次启动时根据运行环境确定。不同目标使用不同的Kernel对象。 |

静态与动态shape的声明方式参考[Tensor创建和操作](../tensor_creation_and_operations.md)。Scalar入参和TilingData字段都是运行时数据，它们的值变化不会单独产生编译实例。TilingData和TilingKey的区别参考[Tiling参数定义与传递](../tiling/tiling_parameter_definition.md)。

`stream`和`block_dim`只影响本次启动，不参与编译签名；调整两者不会因此生成新的编译实例。

JIT复用范围限于当前Python进程。重新启动进程后会重新执行生成和编译流程；`build`目录中的文件用于加载和调试，不作为跨进程持久化缓存。

## JIT装饰器参数

`pypto_pro.language.jit`支持以下可配置参数：

| 参数            | 类型                                       | 说明                                                                                                                                                                                                                                                                                                                                                                                                                                             | 默认值                    |
| --------------- | ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------- |
| mode            | str或None                                  | 指定Kernel的编程模式。支持SIMD、SIMT和AI CPU编程，传入"simd"、None或省略时使用SIMD编程，传入"simt"时为SIMT编程，传入"aicpu_kernel"时为AI CPU编程（Kernel运行在控制CPU上，mode本身即选定执行域，函数体不使用任何section）。                                                                                                                                                                                                                                                                      | None                      |
| arch            | str                                        | 指定编译目标。通常省略，由运行环境自动确定。                                                                                                                                                                                                                                                                                                                                                                                                     | None                      |
| auto_mutex      | bool                                       | 是否根据TileGroup声明的mutex元数据，为框架能够识别的数据依赖自动插入同步。                                                                                                                                                                                                                                                                                                                                                                       | True                      |
| auto_cv         | bool                                       | 是否启用自动CV识别功能。设置为True后，框架对未显式指定执行域的操作，根据操作类型和数据依赖自动判断应由Cube还是Vector执行，分别构建Cube与Vector目标程序，并仅保留对应目标需要执行的语句；需要固定执行侧时仍可使用`pypto_pro.language.section_cube()`或`pypto_pro.language.section_vector()`。仅支持SIMD Kernel，不支持与`mode="simt"`、`mode="aicpu_kernel"`或`pipeline`同时配置。 | False                     |
| debug_line_info | bool或None                                 | 控制编译报错时是否附加对应的DSL源码文件名和行号。JIT模式默认开启，二进制模式不支持。                                                                                                                                                                                                                                                                                                                                                          | None                      |
| enable_debug_print | bool或None | 适用于AI Core的JIT编译和离线二进制编译。None和True保留printf、Tensor dump和Tile dump调用。False在生成C++源码时省略这些调用。AI CPU仅接受None。 | None |
| name            | str或None                                  | 自定义Kernel名称，用于区分编译产物，并作为profiling中显示的算子名。未设置时使用Python函数名。                                                                                                                                                                                                                                                                                                                                                    | None                      |
| pipeline        | pypto_pro.language.pipeline.PipelineConfig | 配置自动CV并行流水变换。                                                                                                                                                                                                                                                                                                                                                                                                                         | None                      |
| sanitizer       | bool                                       | 开启Kernel异常检测，检测GM访问越界、Tile访问越界、Tile内存区间重叠、同步与互斥配对错误、相位使用错误，检测结果写入报告文件，详见[异常检测工具](../../debug/ai_core/sanitizer.md)。                                                                                                                                                                                                                                                                | False                     |
| tiling_key      | TilingKey定义类                            | 绑定当前Kernel支持的TilingKey字段及其候选值。                                                                                                                                                                                                                                                                                                                                                                                                    | None                      |
| tiling_mode     | str或None                                  | 指定Kernel读取TilingData的方式，支持local_copy和direct_read两种模式。local_copy模式下，Kernel在入口处将完整的TilingData拷贝到局部结构体，后续从该结构体读取字段。direct_read模式下，Kernel通过指针读取字段，无需预先拷贝整个结构体。两种模式均可使用tiling.m、tiling.offsets[i]等写法访问字段。省略该参数或传入None时，使用local_copy。                                             | None                      |
| datatype        | dict[str, str]                             | 声明需要进行数据类型特化的Kernel参数，以及Kernel函数体中引用的数据类型变量名。                                                                                                                                                                                                                                                                                                                                                                   | None                      |
| compile_timeout | int                                        | 设置当前Kernel的编译超时时间，单位为秒。                                                                                                                                                                                                                                                                                                                                                                                                         | None（基础默认值为600秒） |
| max_threads     | int或None                                  | SIMT kernel每个Thread Block允许的最大线程数，取值为[1, 2048]，SIMT模式必填，SIMD模式不接受该参数。                                                                                                                                                                                                                                                                                                                                               | None                      |
| sk_cap          | pypto_pro.language.SkCap                   | SuperKernel标志位。设置后除`__global__`入口外，额外生成`__sk__`入口和`SK_BIND`记录，Kernel可被图编译侧融合；按位或组合`CAP_0_SK_ONLY`、`CAP_1_EARLY_START_WAIT`、`CAP_2_EARLY_START_SET`、`CAP_4_DISABLE_DCCI_ALL`、`CAP_8_DISABLE_BATCHMODE_CHECK`、`CAP_16_BLOCKDIM_SCALE_UP`。`None`表示不生成SK入口，`CAP_0_SK_ONLY`表示只生成SK绑定、不启用其他特性。只接受pypto_pro.language.SkCap成员及其按位或组合，不接受裸整数。 | None                      |
| schedmode       | int或None                                  | Kernel调度模式，写入`__global__`入口的`__schedmode__(mode)`限定符：0为普通模式，1为batch模式。默认`None`表示自动：JIT检测到Kernel调用`pypto_pro.language.system.sync_all()`时为1，否则为0；显式设置0/1时以显式配置为准。                                                                                                                                                                                                                 | None（自动）              |

<!-- npu="950" id3 -->
Ascend 950PR&950DT系列产品显式指定`arch`时，取值为`"3510"`。
<!-- end id3 -->

<!-- npu="960" id4 -->
Ascend 960DT系列产品显式指定`arch`时，取值为`"9201"`。
<!-- end id4 -->

设置`name`后，编译产物和profiling中的算子名均使用该名称。指定名称和默认函数名均须为合法的ASCII C++标识符，不能使用C++关键字、保留前缀`__`或`_`后接大写字母，以及`call_kernel`、`AICORE`、`SK_BIND`等保留名称。

```python
import pypto_pro.language as pl


@pl.jit(auto_mutex=True, compile_timeout=1200, name="add_kernel")
def add_kernel(x, y, out):
    ...
```

`auto_mutex=True`只处理框架能够通过TileGroup识别的数据依赖，不能替代所有显式同步。未使用TileGroup mutex元数据，或者依赖关系无法由框架识别时，需要根据数据流显式同步。

`tiling_key`和`datatype`用于生成编译期特化实例，不会作为Kernel函数的形参传入。启动Kernel时，需要在方括号中提供对应的TilingKey和datatype字典。两者的定义和启动参数位置参考[Kernel核函数](../kernel_function.md#使用tilingkey和datatype)，TilingKey字段规则参考[Tiling参数定义与传递](../tiling/tiling_parameter_definition.md#tilingkey)。

`pipeline`接收`pypto_pro.language.pipeline.PipelineConfig`对象，用于配置自动CV并行流水变换；未设置时不执行该变换。配置方法和使用约束参考[自动CV并行流水](../advanced_programming/auto_parallel_pipeline.md)。

`sk_cap`用于SuperKernel（SK）融合适配，取值为pypto_pro.language.SkCap的成员或其按位或组合，`None`表示不生成SK入口，`CAP_0_SK_ONLY`表示生成SK入口但不启用其他标志位。设置后JIT在Host侧Launcher中额外生成`__sk__`入口与`SK_BIND`记录，并在编译阶段追加SK相关的头文件路径和编译宏；`kernel.cpp`内容与普通构建一致。标志位含义如下：

| 成员                            | 位值 | 含义                                                                                                                                      |
| ------------------------------- | ---- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `CAP_0_SK_ONLY`                 | 0    | 只生成SK入口和`SK_BIND`，不启用早启、DCCI、batchmode或扩核特性                                                                            |
| `CAP_1_EARLY_START_WAIT`        | 1    | 核内调用pypto_pro.language.system.wait_pre_task_end，允许调用点之前的指令与前序子核重叠                                                   |
| `CAP_2_EARLY_START_SET`         | 2    | 核内调用pypto_pro.language.system.set_next_task_start，允许调用点之后的指令与后序子核重叠                                                 |
| `CAP_4_DISABLE_DCCI_ALL`        | 4    | 框架跳过子核调用前后的DCCI，常作为只需完成绑定的默认取值                                                                                  |
| `CAP_8_DISABLE_BATCHMODE_CHECK` | 8    | 跳过`__schedmode__`检查，使`schedmode=1`的Kernel仍可参与融合                                                                              |
| `CAP_16_BLOCKDIM_SCALE_UP`      | 16   | 表示算子已自行支持核数向上扩展。融合后，SuperKernel会按自身的核数启动该算子；算子需要自行保证在实际启动核数大于其原始核数时仍能正确执行。 |

`sk_cap`只声明Kernel可被融合，是否融合由图层决定；未融合时按普通Kernel执行，早启接口不产生效果。早启位需与配对子核中的接口配合使用（前序子核set、后序子核wait），且每个核、每个TilingKey分支只调用一次。

`schedmode`只影响Kernel的下发方式：`0`为普通模式，`1`为batch模式，JIT据此在入口上生成`__schedmode__`限定符。缺省为`None`，JIT会检测Kernel是否调用`pypto_pro.language.system.sync_all()`：调用了则自动按`1`生成，未调用则为`0`，从而避免因漏配`schedmode=1`在多流并发下卡死。显式设置`0/1`时以显式配置为准；显式`0`且调用了全核同步时保留`0`并打印告警。`schedmode=1`且需要和启动核数更大的算子融合时，需要设置`CAP_8_DISABLE_BATCHMODE_CHECK`跳过`__schedmode__`校验。

mode="aicpu_kernel"时，装饰器仅支持arch、name、compile_timeout、max_threads和debug_line_info；pipeline、tiling_key、datatype、sanitizer、sk_cap和schedmode属于Tile/SIMT或AI Core专属机制，装饰时抛出NotSupported并逐项点名；auto_mutex被强制关闭。sk_cap与schedmode依赖的`__sk__`、`SK_BIND`和`__schedmode__`等构造均为AI Core编译产物，AI CPU工具链不生成。

## Kernel下发与同步

编译完成后，JIT通过Host侧Launcher将Kernel提交到指定Stream。SIMD模式中，`kernel[None, block_dim](...)`使用当前Stream，`kernel[stream, block_dim](...)`使用显式Stream。SIMT kernel的启动方式参见[从Host启动SIMT kernel](../vector_computation/simt_computation.md#从host启动simt-kernel)。

AI CPU Kernel单任务串行执行，没有block_dim等启动配置，方括号中只接受Stream：`kernel(...)`使用当前Stream，`kernel[stream](...)`使用显式Stream；`kernel[stream, block_dim]`会被拒绝。AI CPU任务异步下发，Kernel返回值非零时任务被标记失败，要等Host同步时才报错，参见[AI CPU Kernel任务失败：流同步时报错](../../../../appendix/faq/aicpu-stream-task-failed.md)。

Kernel下发是异步操作。在读取输出、检查精度或统计完整执行时间前，同步相应Stream：

```python
import torch
import torch_npu


stream = torch.npu.Stream()
add_kernel[stream, num_cores](x, y, out)
stream.synchronize()
```

Stream和`block_dim`的完整说明参考[Kernel核函数](../kernel_function.md#调用kernel)。

## 编译产物

未设置`ASCEND_WORK_PATH`时，JIT产物以`./build/`为根目录；设置后，以`${ASCEND_WORK_PATH}/PYPTO_PRO/build/`为根目录。Kernel目录名称以`{kernel_name}__{arch}`开头；存在STATIC维度特化时追加`__shape_{hash}`；还会根据环境附加设备和分布式进程标识，例如`__d0`、`__r1`或`__d0_r1`。设备标识是当前NPU设备编号，Rank是分布式进程编号，不是Tensor的维度数。datatype和TilingKey实例还会分别使用`dt_{hash}`和`tk_{packed}`（未使用TilingKey时为`tk_none`）子目录。主要文件包括：

| 文件                  | 作用                                           |
| --------------------- | ---------------------------------------------- |
| kernel.cpp            | CodeGen生成的Device侧源码。                    |
| call_kernel.cpp       | Host侧Launcher源码，负责参数打包和Kernel下发。 |
| call_kernel_{hash}.so | 编译后的Launcher共享库。                       |
| *_tiling.h            | 使用TilingData时生成的结构体头文件。           |

AI CPU Kernel（mode="aicpu_kernel"）的产物集合不同：

| 文件                    | 作用                                           |
| ----------------------- | ---------------------------------------------- |
| {op}_aicpu.cpp          | codegen生成的运行在AI CPU上的Kernel代码。      |
| {op}_aicpu_host.cpp     | Host侧Launcher源码，负责参数打包和Kernel下发。 |
| lib{op}_aicpu_{hash}.so | 编译并链接后的共享库                           |

编译失败时，优先结合错误日志和`kernel.cpp`定位解析、代码生成或工具链问题。编译成功后，中间源码默认保留在产物目录中，可用于核对生成代码。

## 导出单个block的设备函数

已有调度器的运行时可直接调用Pro生成的设备函数。`inspect_kernel(kernel)`返回未经启动配置的Pro kernel的Python签名。`export_device`运行Pro的解析、优化和CCE代码生成，导出时无需启动设备或构建Host侧Launcher。

```python
from pypto_pro.interop import export_device
artifact = export_device(add_kernel, arch="3510", shapes={"x": (1, 64), "out": (1, 64)})
```

`artifact.source`定义了`artifact.symbol`。调用方使用CANN提供的毕昇编译器将每份`artifact.source`单独作为一个设备侧C++翻译单元编译。编译时须能找到PTO虚拟指令集头文件和`artifact.headers`返回的PyPTO Pro头文件。实参按声明顺序排列，连续ND Tensor传view首元素的指针，标量按值传递。导出结果包含参数类型、具体shape、读写方向和执行引擎。使用方调度一个逻辑block，等所有参与核执行完毕、排空其设备流水线，并确保写入对后继可见后，再发布完成信号。裸指针、跨block同步、tiling特化和Host诊断需要各自的启动协议。

参数和返回值说明见[pypto_pro.interop.export_device](../../../../../api/pro_api/Utils-API/compilation_and_execution/export_device.md)。
