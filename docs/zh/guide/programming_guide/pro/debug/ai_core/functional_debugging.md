# 功能调试

PyPTO Pro Kernel出现功能问题时，先固定可复现的输入Shape、数据类型、TilingKey和`block_dim`，再根据现象选择定位路径：首次调用时编译报错，查看前端异常和错误码；Kernel正常执行但结果不正确，定位精度问题；执行时出现AI Core Error、超时或挂死，采集设备侧异常现场。异常检测工具（sanitizer）用于排查内存访问、同步与互斥配对、相位使用等运行期问题，可在后两类问题中按需开启。

问题修复后，应关闭异常检测工具并移除临时调试打印，使用生产配置重新编译，覆盖原失败用例及相关Shape、数据类型、TilingKey和`block_dim`进行回归。

## 编译报错

被`@pypto_pro.language.jit()`装饰的Kernel在需要生成新编译实例时依次完成参数绑定、前端解析与校验、代码生成和编译。首先查看异常中的用户源码位置、错误描述和调用栈，判断失败环节。参数绑定、Python前端解析或IR校验失败时，重点检查接口参数、Shape、数据类型、内存空间及编译期约束。

如果报错带有PyPTO错误码，可结合[错误码参考](../../../../appendix/trouble_shooting/)判断所属组件并查阅处理建议。报错位置和错误描述仍是定位用户代码问题的直接依据。代码生成或工具链编译失败时，还应检查完整编译日志和生成代码。

JIT编译产物默认位于当前工作目录下的`build`目录；设置`ASCEND_WORK_PATH`后，位于`${ASCEND_WORK_PATH}/PYPTO_PRO/build`目录。可重点查看以下文件：

| 文件 | 用途 |
| --- | --- |
| `kernel.cpp` | 编译器生成的设备侧Kernel源码，可用于检查参数类型、控制流、地址计算和数据搬运。 |
| `pipeline_generated.py` | 启用[自动CV并行流水](../../development/advanced_programming/auto_parallel_pipeline.md)后生成的自动核间流水排布代码，可用于检查stage排布、preload和核间同步。 |

以上文件均为编译器生成的诊断产物。定位到问题后，应修改原始Python Kernel并重新编译，不要直接修改生成文件。

## 精度错误

当Kernel能够正常执行，但输出与参考实现不一致时，先确认输入、Shape、数据类型、布局和比较阈值一致，并在设备同步后读取结果。固定失败用例，再按[pypto-pro-precision-debug Skill](https://gitcode.com/cann/pypto-gym/blob/master/cannbot-skills/ops/pypto-pro-precision-debug/SKILL.md)提供的流程，沿实际数据路径查找第一个出错环节。

需要检查多核切分、循环边界、运行时参数或搬运偏移时，可使用[`pypto_pro.language.printf`](../../../../../api/pro_api/Utils-API/debugging/printf.md)打印Core编号、偏移、Shape和分支标志等标量信息。多核场景建议通过`pypto_pro.language.get_block_idx()`限制打印的Core，避免日志大量交错。该接口会引入运行时开销，仅用于功能调试，不应用于性能测试。

如果结果错乱、偶发错误，或怀疑GM/Tile访问越界、Tile内存区间重叠、mutex或sync未正确配对、相位使用错误，可在核函数装饰器上设置`@pypto_pro.language.jit(sanitizer=True)`，使用[异常检测工具](sanitizer.md)辅助定位。检出问题时，结果写入报告文件；工具的覆盖范围和使用约束详见该文档。异常检测会产生额外的运行时开销，完成排查后应关闭。

## AI Core Error

Kernel下发是异步操作。调试时应在启动后同步Stream，使设备侧异常在当前调用点暴露，并保留完整的报错信息和运行日志：

```python
kernel[None, block_dim](*args)
torch.npu.synchronize()
```

Kernel在设备上触发越界读写、死锁超时等AI Core Error后，可通过异常dump和离线复现工具还原现场，并将Error PC定位到Kernel源码行。执行用例前设置一个可写的工作目录：

```bash
export ASCEND_WORK_PATH=./wk
```

采集前请确保未设置`NPU_COLLECT_PATH`；如果已经设置，可执行`unset NPU_COLLECT_PATH`将其取消，否则无法生成离线复现所需的数据文件。建议在独立子进程中运行问题用例，以确保异常数据完整生成。

异常发生后，相关文件保存在以下目录：

```text
${ASCEND_WORK_PATH}/extra-info/data-dump/<device_id>/
```

其中`<device_id>`是实际发生异常的设备编号（Device ID），与CANN保存Tensor数据时使用的设备编号一致。

主要包括：

| 产物 | 用途 |
| --- | --- |
| dump数据文件 | 保存输入、输出和workspace Tensor的Shape、数据类型及原始数据。文件名以Kernel名称开头，格式为`<kernel>.<stream_id>.<task_id>.<...>.<timestamp>`。 |
| `<kernel>_launch_args.json` | 保存Kernel名称、`block_dim`以及完整的指针和标量启动参数。 |
| `<kernel>_call_kernel.so` | 带调试信息的Kernel执行体，用于离线复现和源码行定位。 |
| `call_kernel_<digest>.so` | 原始JIT产物副本，用于比对和高保真复现。 |
| `kernel.cpp`、`call_kernel.cpp`和相关头文件 | 异常Kernel对应的源码副本。 |

Kernel以auto方式启动时（不手动指定`block_dim`，由运行时决定核数），`<kernel>_launch_args.json`中的`block_dim`记录的是运行时实际使用的核数。同名Kernel在多个Stream或多个设备上同时启动时，每次启动的参数都会单独保存，不会相互覆盖；dump对应的是其中发生异常的那一次启动。

部分数据类型（如`DT_UINT4`）的Tensor无法写入dump文件。Kernel参数中含有这类Tensor时不会生成dump，运行日志中会记录一条告警。

`<kernel>_launch_args.json`中有两个字段需要单独说明：

- `direction`：标记每个指针参数是输入、输出还是workspace，取值为`input`、`output`或`workspace`。复现工具据此区分输入Tensor和输出Tensor。
- `dynamic_slots`：记录Tensor Shape的每一维与启动参数的对应关系。Shape的第`i`维如果是动态的（大小由启动参数传入），该字段第`i`项就是对应启动参数的序号；如果是静态的（大小已固定在Kernel中），第`i`项为`-1`。

复现之前，先到上述目录确认dump是否完整生成。目录下应同时存在dump数据文件、`<kernel>_call_kernel.so`、`call_kernel.cpp`和`<kernel>_launch_args.json`。这四类文件缺任何一个都无法离线复现，复现工具会直接报错退出。如果目录为空或缺少文件，先检查是否已取消`NPU_COLLECT_PATH`，再查看运行日志中是否有上面提到的数据类型不支持dump的告警。

确认无误后，使用以下命令解析dump并复现异常：

```bash
python tools/scripts/debug_aicore_error_pro_repro.py \
    -p <dump_dir> \
    [-d <device_id>] \
    [-out <output_dir>] \
    [-t <seconds>] \
    [--op-timeout <seconds>]
```

其中：

- `-p`：dump目录，即`extra-info/data-dump/<device_id>`。
- `-d`：复现使用的Device ID。不指定时，工具根据运行日志自动选择最早发生异常的设备。
- `-out`：报告输出目录，默认为工作目录下的`aicore_error_debug`。
- `-t`：单次复现的超时时间，默认600秒。首次复现和超时类故障的singlecommit对照各自按此时间计时。
- `--op-timeout`：复现时Kernel在设备上执行的超时时间。`-t`限制整个流程，`--op-timeout`只限制Kernel在设备上运行这一步。

工具会恢复Tensor数据和Kernel启动参数，生成并执行单算子复现脚本，再从本次运行的plog中提取Error PC。其中，Tensor的数据类型和输入输出方向取自`<kernel>_launch_args.json`，动态Shape参数也按该文件中的`dynamic_slots`还原。主要输出包括：

- `test_single_op.py`：可独立执行的单算子复现脚本。
- `reproduction_report.txt`：复现报告，分四段。基本信息记录选卡方式、复现张量和启动参数；原始故障证据给出Runtime返回码、设备错误位及其释义、原始Error PC和plog报错行；独立复现结果给出复现结果、错误码对比和复现Error PC；排查建议按复现结果和错误码列出条目，每条说明查看位置、排查动作和检查目标。
- `reproduction_report--singlecommit.txt`：仅超时类故障生成，记录singlecommit模式下的对照结果。

报告「基本信息」段末尾若出现`dump信息中没有输出张量信息`，说明Kernel的输出参数没有标注方向，dump数据文件头部和`<kernel>_launch_args.json`已把它们全部按输入记录。输入输出方向取自Kernel参数的Tensor类型标注：在shape和dtype之后声明[`pypto_pro.language.Output`](../../../../../api/pro_api/SIMD-API/basic_data_structures/Tensor.md)表示该参数是输出，例如：

```python
out: pypto_pro.language.Tensor[[64, 64], pypto_pro.language.DT_FP16, pypto_pro.language.Output]
```

要让输出Tensor被正确识别，定义Kernel时应按上面的方式标注每个输出参数。

多张卡上同时发生异常时，工具根据运行日志自动选取最早报错的卡进行复现；报告的「基本信息」段会记录选卡方式和首张报错卡。若各卡的报错时间无法区分（某张卡的日志里没有报错时间，或多张卡的报错时间完全相同），工具会报错退出并提示使用`-d`指定设备。

「独立复现结果」段的`复现结果`字段有五种取值：复现成功、无法确认是否复现、复现失败、未复现、复现执行失败。「排查建议」段会按该取值给出对应的条目：未复现时，建议核对单独复现的输入与执行条件；复现执行失败时，报告会附上复现进程的错误日志；复现失败时，报告末尾给出可直接执行的复现命令。

对于超时类故障，工具会自动在singlecommit模式下重跑一次作为对照：对照结果分两种情况：

- singlecommit下执行成功：说明问题与多核并发时的执行顺序有关。先在Kernel的装饰器中开启`auto_mutex=True`，验证是否缺少流水同步；开启后仍然超时，再核对核间同步接口。
- singlecommit下仍然超时：结合报告中的Error PC找到算子卡住的位置，再核对等待指令与配对的置位指令。

对照结果和对应的排查方向见报告「排查建议」段的第一条。

singlecommit对照需要通过驱动工具`msnpureport`修改设备配置，要求相应权限。权限不足、找不到`msnpureport`、设备已开启singlecommit或首次复现已达到`-t`时限时，对照不会执行，报告中的`对照结果`会标明未执行及原因。

若报告提示`Error PC not found in plog`，应检查CANN是否生成了symbol locator日志及日志目录配置。若报告提示源码行无法解析，应检查`ASCEND_HOME_PATH`和BiSheng工具链是否可用。旧版运行时生成的dump中，`<kernel>_launch_args.json`的`block_dim`可能为`0`，表示Kernel以auto方式启动；工具会沿用auto方式复现，由运行时重新决定核数。
若根据异常位置怀疑内存访问、同步与互斥配对、相位使用等问题，可尝试开启[异常检测工具](sanitizer.md)辅助排查。工具未检出问题时，还应结合异常报告继续检查同步、地址计算和Kernel源码。
