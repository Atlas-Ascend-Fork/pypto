# 源码访问与证据定位

需要查接口文档、定位实现或选择来源时读取。本文件负责“到哪里、怎样找到实际代码”；
最新基线与底层对照按 [源码对照](source-comparison.md) 执行，输入状态按 [主流程](../SKILL.md) 处理。

## 来源与版本

优先使用用户选定的故障项目、实际依赖与对应文档，不以技能所在的另一份 checkout 替代。
按“环境与版本及源码”或“本地 CANN 包”选择实现资料。源码分支只使用各仓库选定的远程、本地目录或无，
包分支只读该包内的 Python、头文件、文档及版本资料，不拉取远程 Pro/ISA，也不使用另一份 checkout 替代包内缺失的实现。
目标架构优先从 JIT 用例和编译配置核对，不要求用户另填芯片型号。

收到路径后只读核对，展示实际根目录，记录版本/commit/tag 和工作区改动状态。
有未提交修改时以读到的文件为准，不能只用 HEAD 代表内容。文档另存时分别记录版本关系。
CANN 无包、路径不可读、包内无目标文件分别记录，给出有限分析及具体缺口，不自动切换到源码分支；不安装或自动解压包。
版本未知的远程 master 只能作为参考，不能据此确认故障环境具有同样约束。

| 来源 | 入口/常用位置 |
|---|---|
| 本地 Pro | `framework`、`python/pypto_pro`、`docs/zh/api/pro_api` |
| 本地 ISA | `include/pto`、`docs` |
| Pro C++ | [framework](https://gitcode.com/cann/pypto/tree/master/framework) |
| Pro Python | [python/pypto_pro](https://gitcode.com/cann/pypto/tree/master/python/pypto_pro) |
| Pro 文档 | [pro_api](https://gitcode.com/cann/pypto/tree/master/docs/zh/api/pro_api) |
| ISA 代码 | [include/pto](https://gitcode.com/cann/pto-isa/tree/master/include/pto) |
| ISA 文档 | [docs](https://gitcode.com/cann/pto-isa/tree/master/docs) |
| Bisheng / 直接 CCE | 暂无远程代码或文档链接，使用已提供的 CANN 资源及诊断 |
| AscendC | 仅在有可比接口的一致性疑点时读取用户 CANN 包内实现 |

这些 URL 是查找入口。已知版本时读取匹配版本；远程参考记录实际 SHA（可取得时）和文件链接/行号，
仅源码分支中明确选择远程的仓库使用这些 URL。同仓代码与文档使用同一版本。目录列表、提交摘要和搜索片段不算读到实现。
目标文件移动或访问失败时记录具体缺口，不反复下载全仓，不绕过仅本地/指定基线限制。

## 找到接口契约

在所选包或源码版本的 Pro API 文档中（源码目录结构可参考 [Pro API 文档](../../../../docs/zh/api/pro_api/)），按实际 API 名查原型、参数、
产品支持、约束和公共类型说明；同名接口结合命名空间和模块筛选。
可用 `rg --files <文档根目录> -g '<接口名>.md'` 找入口。
根据 JIT 目标、参数来源、默认值、位置/关键字写法判断适用条件，不机械套用另一架构或 mode 的限制。

文档入口从原文对应接口查声明、校验、默认值及相关生成路径，无需构造报错链。
代码入口链接均以当前仓库结构为参考，目标版本文件树与实际调用关系优先。

## 从报错定位实际文件

1. 从首个实质诊断及 `included from` / `instantiation` 链提取路径、行号、符号和条件；
   区分 Pro 抛错、ISA 检查与 Bisheng 对直接 CCE/生成代码的诊断。
   ISA 经 CCE 报错须保留 ISA 层，不能只按打印诊断的程序归类。
2. 原报错文件可读时先核对原文件；否则优先在已提供 CANN/选定源码根目录找路径后缀或文件名：
   `rg --files --hidden --no-ignore <根目录> -g '<文件名>'`，
   再用 `rg -n -F '<符号或断言文本>' <候选文件>` 定位完整条件。
   Linux 日志映射到 Windows 文件时保留如 `include/pto/npu/a5/TMov.hpp` 的后缀证据。
3. 同名文件按路径后缀、架构、版本、错误文本及 `-I` 顺序筛选，不取第一个命中。
   `latest` 等链接核对真实目标，多套包确认本次实际版本；不递归扫描整块磁盘。
4. 阅读选中函数、宏/模板分支及 helper，记录实际根目录、文件/行号和映射依据。
   将条件对应到已有 kernel 的实参/类型或 Pro 路径的静态推导，解释为何触发；
   只有声明、文件不可读或映射无法确认时明确证据边界。
5. include 信息不足时查 [编译配置](../../../../python/pypto_pro/runtime/compile_config.py)
   与 [JIT 源码组装](../../../../python/pypto_pro/runtime/jit.py)。
   常见入口包括 `ASCEND_HOME_PATH` 下的 `include`、`pkg_inc`、`compiler/asc`、
   `compiler/asc/include` 及 Pro support header；以目标版本配置为准。
   环境变量存在不单独证明实际命中该文件。

从 pto-isa 的断言及实例化实参或 Bisheng 的具体校验诊断提取失败条件，对照同次 JIT 用例和 Pro 生成调用。
若能确认同一违规输入由 Pro 放行，按[提前拦截判据](problem-patterns.md#pro-是否应提前拦截)认定该路径漏拦，
即使包内缺少 Pro 源码或文档也能定界。只看到底层报错、无法确认调用来源时标明缺口。
实际依赖不可读时，远程参考不能冒充包内证据。

## CCE 取证的停止点

没有公开函数体时，以可取得的声明/包装、正式契约、诊断和编译证据分析，不反复寻找不存在的
编译器源码，不用 ISA 实现代替编译器或 AscendC 实现。缺关键支持条件时写明待负责人确认的
输入组合、版本与限制。声明不等于实现，编译成功不证明设备数值/地址行为正确。

## 回溯 Pro 的入口

以下是源码分支的路径索引。包分支按包内实际布局定位，不因索引指向当前工作区就改用工作区实现。
按实际调用选择相应文件及必要调用者，追到最早引入差异或遗漏校验的位置：

- [op 构造与校验（按接口选择模块）](../../../../python/pypto_pro/ir/op/)
- [Tensor 类型解析](../../../../python/pypto_pro/language/parser/_type_resolver.py)
- [表达式与 slice 解析](../../../../python/pypto_pro/language/parser/_expression_parser.py)
- [block 指令生成](../../../../framework/src/interface/pypto_pro/backend/backend_cce_block_out_ops.cpp)
- [SIMT 指令生成](../../../../framework/src/interface/pypto_pro/backend/backend_cce_simt_ops.cpp)
- [VF 指令生成](../../../../framework/src/interface/pypto_pro/backend/backend_cce_vf_ops.cpp)
