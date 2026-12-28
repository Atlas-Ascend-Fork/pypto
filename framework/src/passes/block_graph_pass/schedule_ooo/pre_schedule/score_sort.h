/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file score_sort.h
 * \brief 按 UB 内存压力对 AIV op 进行分簇和排序，并与 PriorDFS 比较累计 UB 超额字节数。
 */

#ifndef PASS_SCORE_SORT_H
#define PASS_SCORE_SORT_H

#include "optimize_sort.h"

#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace npu::tile_fwk {

class ScoreSort : public OptimizeSort {
public:
    using OptimizeSort::OptimizeSort;

private:
    Status DoSortOps() override;
    // 依次执行建模、建簇、排序和 ALLOC 回插，任何一步失败都直接返回 FAILED
    Status BuildScoreOrder(std::vector<Operation*>& output);
    // 用 PriorDFS 对当前的 operations 排序，成功时把结果写回 operations
    Status SortByPriorDFS();

    using Bytes = int64_t;
    using MemIds = std::vector<int>;                                    // memId 升序去重
    using OpList = std::vector<Operation*>;                             // op magic 升序去重
    using OpSet = std::set<Operation*, Operation::OperationComparator>; // 与 depManager 相同的 op 集合
    template <typename T>
    using OpMap = std::map<Operation*, T, Operation::OperationComparator>; // 遍历序即 op magic 升序

    // === 常量 ===
    static constexpr size_t BITS_PER_WORD = std::numeric_limits<uint64_t>::digits; // 祖先位图中每个整数的位数

    // === 数据结构（不写进 IR） ===
    struct Access { // 对某个 memId 的一次访问，用来给先后使用同一个 memId 的 op 补上依赖
        Operation* op;
        LogicalTensorPtr tensor;
    };

    struct AccessHistory { // 同一个 memId 上的历史访问，按读、写分开保存
        std::vector<Access> reads;
        std::vector<Access> writes;
    };

    struct Buffer { // memId -> UB buffer 的静态信息
        Bytes bytes = 0;
        bool liveIn = false;  // 进入本列表时已驻留
        bool liveOut = false; // 离开本列表后仍被列表外的 op 使用
        size_t readers = 0;   // 读它的 op 数（同 op 去重）
        size_t accesses = 0;  // 读写它的 op 数（同 op 去重）
    };

    struct OpInfo { // 一个 op 的建模信息：它读写哪些 UB buffer，以及它到汇点的深度
        MemIds reads;
        MemIds writes;
        MemIds touched;                      // reads 与 writes 的并集
        size_t depth = 1;                    // 到汇点的最长路径
        std::array<double, 3> depthScores{}; // 三档参数对应的静态深度分
    };

    struct Cluster {
        int id = -1;
        Operation* branch = nullptr;   // 并查集根 op：同一 branch 的簇必须连续做完
        OpList ops;                    // 簇内执行序
        std::vector<int> predecessors; // 前驱簇 id，升序去重
        MemIds touchedBuffers; // 簇内所有 op 读写的 buffer 的并集，试算时只保存和恢复这些 buffer
    };

    struct BufferState {      // 调度过程中 buffer 的运行时状态
        bool live = false;    // 是否驻留
        size_t remaining = 0; // 剩余访问它的 op 数，减到 0 即释放
        size_t unread = 0;    // 剩余读它的 op 数
    };

    struct State { // 调度状态；试算时原地推进，结束后恢复
        Bytes resident = 0;
        std::unordered_map<int, BufferState> buffers;           // memId -> 运行时状态
        std::unordered_set<Operation*> done;                    // 已执行的 op
        std::unordered_map<Operation*, size_t> unfinishedPreds; // op -> 尚未执行的前驱数
    };

    struct Step { // 一个 op 的得分和瞬时峰值
        double score = 0;
        Bytes peak = 0;
    };

    struct Trial { // 一个簇的试算结果
        double score = 0;
        Bytes peak = 0;
        Bytes excess = 0;
    };

    struct Band {                        // 一档内存水位的打分参数
        std::array<double, 3> weights{}; // 依次为深度项、输入释放收益、新输出分配压力的权重
        double s4 = 0;                   // 合流后继带来的间接收益的权重
        double alpha = 0;                // 释放收益随已读读者比例增强的系数
        double beta = 0;                 // 分配压力随 buffer 读者数增加的系数
        double p = 0;                    // 间接收益按合流点未完成前驱数的 p 次方折扣
    };

    struct Parameters { // 三档水位的打分参数及档位阈值
        std::array<Band, 3> bands{};
        std::array<double, 2> thresholds{};
    };

    // 建簇过程中各步骤共用的临时数据，只在 BuildClusters() 内创建，子步骤通过引用使用
    struct ClusterBuild {
        OpList topo;                                       // op 的拓扑序
        std::unordered_map<Operation*, Operation*> parent; // 并查集，用来划分分支
        std::unordered_map<Operation*, size_t> opIndex;    // op -> 祖先位图中的列
        std::vector<std::vector<uint64_t>> ancestors;      // 祖先位图，每个 op 一行
        std::unordered_map<Operation*, Operation*> next;   // op -> 与它合并的后继
        std::unordered_set<Operation*> merged;             // 被合并到前一个 op 中的 op
        std::unordered_map<Operation*, int> owner;         // op -> 所在簇的编号
    };

    // === 辅助函数 ===
    static bool IsVecOp(Operation* op);
    static OpList GetOrdinaryOps(const std::vector<Operation*>& operations); // 非 alloc 的 op，保持传入顺序

    // === 建模：直接从 op 列表收集 UB buffer 与依赖 ===
    // requiresSimt 为真表示函数里有算子需要 SIMT，此时 UB 容量与后调度取得一致
    Status BuildModel(const std::vector<Operation*>& normal, bool taskLocal, bool requiresSimt = false);
    Status FinalizeModel(); // 确定 buffer 的边界属性，统计读写次数，建立后继表
    // 收集一个 op 的输入（write=false）或输出（write=true）UB buffer。
    // checkedTensors 记录本次建模中已经判断过边界属性的 logical tensor（按 magic），同一个 tensor 只判断一次
    Status Collect(const LogicalTensors& tensors, bool write, bool trackHazards, Operation* op, OpInfo& opInfo,
                   OpSet& predecessors, std::unordered_set<int>& checkedTensors);
    // 根据同一个 memId 上的历史访问，给先后使用这个 memId 的 op 补上依赖
    void AddMemoryDependencies(Operation* op, const LogicalTensorPtr& tensor, bool write, OpSet& predecessors);
    // 收集本次要回插的 ALLOC（按输出的 memId 索引），并记录 op 在原始 op 列表中的先后
    Status CollectAllocs(std::unordered_map<Operation*, size_t>& rawRank,
                         std::unordered_map<int, Operation*>& allocs) const;
    // 按 orderedOps_ 的顺序把 alloc 回插到首次使用之前，并校验依赖顺序
    Status ReinsertAlloc(std::vector<Operation*>& output);
    // 校验最终顺序：每个 op 都排在它的前驱之后，并且没有重复
    Status CheckDependencyOrder(const std::vector<Operation*>& output);

    // === 建簇：单入单出链，并查集把有依赖或共享 buffer 的 op 归入同一 branch ===
    OpList TopologicalOrder() const; // 有环时返回的序列长度小于 ops_.size()
    static bool ValidateParameters(const Parameters& parameters);
    Status BuildClusters();
    // BuildClusters() 的五个步骤，依次调用
    Status GroupBranches(ClusterBuild& build) const; // 拓扑序、分支、祖先关系
    void ComputeDepth(const OpList& topo);           // 每个 op 的深度，按拓扑序的逆序计算
    void FindMerges(ClusterBuild& build) const;      // 相邻 op 的合并关系
    bool CanMerge(Operation* op, Operation* successor,
                  const ClusterBuild& build) const; // 两个相邻的 op 能否合并成一个簇
    void CreateClusters(ClusterBuild& build);       // 生成簇
    Status LinkClusters(const ClusterBuild& build); // 簇之间的依赖，并检查是否成环
    void CollectClusterDependencies(size_t clusterId, const ClusterBuild& build); // 一个簇的前驱簇和后继簇
    Status CheckClusterTopology();                                  // 检查簇之间的依赖是否成环
    static Operation* FindRoot(ClusterBuild& build, Operation* op); // 并查集查找，并缩短查找路径
    static bool HasAncestor(const ClusterBuild& build, Operation* op, Operation* ancestor);

    // === 调度：每步对可执行簇试算打分，取得分最高者 ===
    State InitialState() const;
    Bytes AllocatedBytes(const OpInfo& info, const State& state) const; // 该 op 新写出且尚未驻留的 buffer 字节数
    void Advance(Operation* op, const OpInfo& info, Bytes peak, State& state) const;
    double ReadCredit(int memId, const State& state, double alpha) const;
    // 间接收益：执行这个 op 之后，它的合流后继离“能释放输入”又近了多少
    double IndirectCredit(Operation* current, const State& state, const Band& band);
    bool ScoreOp(Operation* current, const State& state,
                 Step& step); // 该 op 此刻不可执行或打分非有限时返回 false
    // 在 state 上原地推进簇内的 op 并打分，返回前把 state 恢复到调用前
    bool Evaluate(const Cluster& cluster, State& state, Trial& trial);
    // 只推进 state，不重新打分。用于提交胜出的簇，它的峰值和超额在试算时已经得到
    void ApplyCluster(const Cluster& cluster, State& state) const;
    Status RunSchedule();
    // RunSchedule() 的子步骤
    void ResetCandidates();                            // 初始化候选集合和分支计数
    void AddReady(int cluster);                        // 把前驱簇已全部排入的簇记为候选
    bool SelectCluster(Trial& best, int& winner);      // 取候选簇逐个试算，选出得分最高者
    void CommitCluster(int winner, const Trial& best); // 提交胜出的簇，并更新候选集合
    Status SimulateMemory(const OpList& order, Bytes& peak, Bytes& excess) const;
    // 打印簇的划分结果，以及最终采用的完整 op 序列。两者都是 DEBUG 日志
    void DumpClusters() const;
    void DumpOrder(const char* algorithm, const OpList& order) const;
    static const Parameters& Candidate3Parameters();

    // === 模型，建一次 ===
    const Parameters& parameters_ = Candidate3Parameters();
    std::map<int, Buffer> buffers_; // memId 升序；间接收益按此顺序累加
    OpMap<OpInfo> ops_; // op 到它的建模信息，按 op magic 升序；建簇顺序和平票取先都依赖这个顺序
    OpMap<OpList> predecessors_; // 含 depManager 中的依赖，以及先后使用同一个 memId 的 op 之间的依赖
    OpMap<OpList> successors_;
    std::vector<Cluster> clusters_;
    Bytes capacity_ = 0;
    bool taskLocal_ = false;
    Bytes normalBytes_ = 1; // 最大的 buffer 字节数，用于归一化
    size_t maxReaders_ = 1;
    size_t maxDepth_ = 1;

    // === 建模工作态 ===
    std::unordered_set<Operation*> normalSet_;        // 本列表内的非 alloc op
    std::unordered_set<int> written_;                 // 本列表内被写过的 memId
    std::unordered_map<int, AccessHistory> accesses_; // memId -> 按出现序的访问记录，读、写分开保存

    // === 调度工作态 ===
    // 基类 OptimizeSort 已有成员 state_（类型 ScheduleState），这里的调度状态必须换名，否则会遮住基类成员
    State schedState_;
    std::vector<BufferState> savedBuffers_;              // Evaluate 的暂存区，避免每次试算重新分配
    std::vector<std::pair<int, double>> creditByBuffer_; // ScoreOp 的暂存区：间接收益的收集结果，(memId, 贡献)
    std::vector<std::vector<int>> clusterSuccs_;         // 簇的后继簇 id
    std::vector<size_t> pendingPreds_; // 每个簇尚未排入的前驱簇数，减到 0 即成为候选
    std::set<int> ready_;              // 前驱簇已全部排入的簇 id，升序
    std::unordered_map<Operation*, std::set<int>> readyByBranch_; // branch 根 op -> 该 branch 内的候选簇 id
    std::unordered_map<Operation*, size_t> branchLeft_;           // 根 op -> 该 branch 未完成的簇数
    Operation* activeBranch_ = nullptr; // 正在连续完成的 branch 的根 op，nullptr 表示未锁定
    OpList orderedOps_;                 // 最终执行序，不含 alloc
    Bytes peak_ = 0;
    Bytes excess_ = 0;
};

} // namespace npu::tile_fwk
#endif // PASS_SCORE_SORT_H
