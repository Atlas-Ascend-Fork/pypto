# 术语表

| 术语/缩略语             | 含义                                                         |
| ----------------------- | ------------------------------------------------------------ |
| **PyPTO**               | PyPTO是CANN采用PTO编程范式的高性能编程框架，旨在简化算子开发流程，同时保留高性能计算的能力。 |
| **PTO**                 | PTO（Parallel Tensor/Tile Operation）是一种基于Tensor的编程范式，核心思想是将Tensor作为数据的基本表达方式，通过一系列对Tensor的基本运算来描述并组装完整的计算流程（或计算图）。 |
| **Operation**           | PyPTO中描述计算图中基本运算的单元。每个Operation定义了一个具体的计算逻辑，能够处理输入Tensor并生成输出Tensor。通过组合不同的Operation，可以实现复杂的计算逻辑。 |
| **计算图**              | PyPTO程序从抽象计算描述到硬件执行的完整编译流程。            |
| **Tensor Graph**        | Tensor Graph由Tensor和Operation节点构成，用于描述用户定义的计算流程。该图不涉及Tile展开与内存层级等底层语义，仅作为高层计算逻辑的表达。基于Tensor Graph的优化主要集中在与硬件无关的通用图优化技术上，例如冗余节点消除、常量折叠等。 |
| **Tile Graph**          | Tile Graph由Tile和TileOp构成。Tensor Graph根据TileShape展开，将Tensor分解为Tile，将Operation分解为TileOp。Tile Graph依据TileOp信息以及目标硬件的内存层级，自动推导Tile的存储位置，并在必要时插入内存搬运节点，确保数据在不同内存层级之间正确传输。 |
| **Block Graph**         | Block Graph通过将Tile Graph切分为多个子图，使得每个子图可以调度运行在单个AI Core上。Block Graph用于硬件相关的优化，包括指令编排、片上内存分配、同步操作插入等，从而提升硬件执行效率。 |
| **Execute Graph**       | Execute Graph是编译流程的最终产物，整合了所有优化结果，精确描述各Block Graph之间的依赖关系，用于设备调度器的调度执行。 |
| **泳道图**              | 泳道图用于直观展示计算图的实际调度与执行过程。通过IDE的可视化界面，开发者可以观察数据流动路径、操作间的依赖关系以及可能的性能瓶颈，从而更高效地分析和优化算子的执行性能。 |
| **TileShape**           | PyPTO中用于定义张量分块（Tiling）形状的参数，决定了操作在硬件上的并行粒度与数据划分模式。通过合理配置TileShape，可以优化内存使用与计算效率，使计算过程更好地适配硬件特性。 |
| **卷积Tile（ConvTile）** | 配合卷积布局（NC1HWC0等）在L1上声明的多维Tile类型对象，当前仅支持声明与分配。 |
| **Pass**                | PyPTO中用于编译优化计算图的阶段，以提升计算图的执行效率和硬件利用率。每个Pass可以对计算图进行特定的优化操作，例如图简化、算子融合、调度优化等。 |
| **合图**                | 将计算图中多个逻辑上独立的Operation合并为一个逻辑子图，并由该子图最终生成一个物理计算内核（Kernel）的过程，主要分为深度方向合图和广度方向合图两类。<br> |
| **同构子图**            | 在计算图中，拓扑结构、算子类型完全一致的局部片段。<br> |
| **同构子图组**          | 互为同构子图的片段，形成的集合被称为同构子图组。在广度方向合图Pass处理过程中，会为每一组同构子图生成一个唯一的特征标识，即hashorder。<br> |
| **stitch**              | 打破多个loop的边界，将没有依赖关系的多个leaf function执行任务缝合成一个大任务统一下发，减少同步开销，提升调度性能。 |
| **SuperKernel（SK）**   | 算子二进制融合技术：图编译阶段将多个已编译的子核函数融合成一个超级核函数，减少任务调度与下发开销。 |
| **AI CPU Kernel**        | 运行在SoC控制CPU（AI CPU）上的串行任务Kernel，通过pypto_pro.language.jit的mode="aicpu_kernel"声明。单任务执行、无多核启动规模与Tile编程，直接对GM做标量读写，通过返回值上报状态（0为成功，1为参数非法），适合tiling分核、偏移计算、动态shape预处理等控制流密集型任务。 |
| **早启（Early-Start）** | SuperKernel子核间的任务重叠执行能力：通过成对的set_next_task_start与wait_pre_task_end接口，使子核与相邻子核的指令并行执行。 |
| **对称窗口（Window）** | PyPTO Pro分布式编程中，由HCCL通信组内所有rank共同创建并按相同顺序映射同一内存区域的通信上下文。窗口不分配业务数据内存，业务内存通过create_window的memories参数注册，URMA通道计划通过create_window的links参数指定，create_window内部完成建链。 |
| **写引擎** | PyPTO Pro分布式接口中基于URMA的工作队列提交引擎，通过Channel提交异步写、读、归约、NOP和原子操作。 |
| **Jetty** | UB网络通信端点，作用类似RoCE的QP，承载URMA工作队列并连接本端与对端。create_window的links计划中每个内层link组对应一个本地Jetty；多个AIV共享同一Jetty时需使用Channel.lock/Channel.unlock保护提交序列。 |
| **WQE** | 工作队列元素（Work Queue Element），提交给通信引擎的一次请求描述，用于描述一次数据传输或原子操作。 |
| **WQEBB** | WQE基本块（WQE Basic Block），工作队列中64字节的槽位。一个WQE由一个或多个WQEBB组成，带通知的写操作和原子操作各占两个WQEBB。 |
| **SQ** | 提交队列（Submission Queue），软件向通信引擎提交请求的队列，队列元素为SQE。 |
| **CQ** | 完成队列（Completion Queue），通信引擎上报请求完成的队列，队列元素为CQE。 |
| **SQE** | 提交队列元素（Submission Queue Entry），软件写入提交队列的一次请求；引擎以其为单位执行，并在完成队列中上报对应的CQE。 |
| **CQE** | 完成队列元素（Completion Queue Element），通信引擎上报请求完成的记录。Channel中每个WQE产生一个CQE；BufferChannel的整个批次只产生一个CQE，供drain等待完成。 |
| **CQ PI（CQ生产者索引）** | 完成队列生产者索引，表示期望产生的CQE累计数量（uint32）；`submit()`返回该值作为完成票据（ticket），可作为`drain()`的`target`。 |
| **CQ CI（CQ消费者索引）** | 完成队列消费者索引，表示已回收的CQE累计数量（uint32）；`drain()`、`try_drain()`或队列容量不足时的自动回收会推进该值。 |
| **ticket** | 完成票据，指`submit()`返回的CQ PI值（uint32，期望CQE计数），用于与`drain()`/`try_drain()`的完成位置比较，判断对应提交是否已完成；比较时按uint32计数回绕规则计算差值。 |
| **协作组（Cooperative Groups）** | 用于组织SIMT线程协作的线程组。线程可以通过组对象查询组信息，并执行该组支持的同步、数据交换等操作。 |
| **值元组（Value Tuple）** | 由pypto_pro.language.make_tuple或普通元组构造的按值聚合：不可变、无具名类型，字段为构造时写入的表达式。 |
| **存储引用（Storage Reference）** | 指向Kernel局部存储的对象引用；pypto_pro.language.struct变量是存储引用，赋值与传参共享同一存储。 |
| **fresh-storage合流（Fresh-storage Merge）** | 入径引用不同存储的控制流合流；合流后的变量指向被选中的那一份存储，不产生副本。 |
| **inline helper（内联辅助函数）** | 可被内联展开的普通辅助函数；其返回的聚合按引用返回，调用方共享其存储。 |
| **SSBUF** | SuperScalar Buffer，用于在Cube与Vector的Pipeline之间传递少量标量数据的缓冲区。pypto_pro.language.ssbuf_store将结构体写入SSBUF，pypto_pro.language.ssbuf_load将数据从SSBUF读入结构体，传输以32位字为单位。 |
