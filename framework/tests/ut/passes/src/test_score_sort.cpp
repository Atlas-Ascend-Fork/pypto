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
 * \file test_score_sort.cpp
 * \brief Unit tests for ScoreSort. Cases are numbered as in ScoreSort单元测试清单.md.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "interface/configs/config_manager.h"
#include "interface/function/function.h"
#include "interface/inner/tilefwk.h"
#include "interface/tensor/irbuilder.h"
#include "pass_test_utils.h"
#include "symbolic_scalar_test_utils.h"
#include "tilefwk/platform.h"
#include "tilefwk/tilefwk.h"
#define private public
#define protected public
#include "computational_graph_builder.h"
#include "passes/block_graph_pass/schedule_ooo/common/dep_manager.h"
#include "passes/block_graph_pass/schedule_ooo/pre_schedule/prior_dfs_sort.h"
#include "passes/block_graph_pass/schedule_ooo/pre_schedule/score_sort.h"
#include "passes/block_graph_pass/schedule_ooo/schedule_ooo.h"
#include "passes/pass_utils/pass_utils.h"

namespace npu::tile_fwk {
namespace {

constexpr int64_t KIB = 1024;
constexpr int64_t DEFAULT_UB_CAPACITY_KIB = 192; // 没有特别说明的用例使用的 UB 容量

// 形状为 {64, 4 * kib} 的 fp32 tensor 占 kib KiB
std::vector<int64_t> ShapeKiB(int64_t kib) { return {64, 4 * kib}; }

size_t PositionOf(const std::vector<Operation*>& ops, Operation* target)
{
    const auto it = std::find(ops.begin(), ops.end(), target);
    return it == ops.end() ? ops.size() : static_cast<size_t>(std::distance(ops.begin(), it));
}

// 把 op 序列拼成一行文字，用在断言失败的提示里
std::string DescribeOrder(const std::vector<Operation*>& ops)
{
    std::string text;
    for (auto* op : ops) {
        if (!text.empty()) {
            text += ", ";
        }
        text += op->GetOpcodeStr() + "[" + std::to_string(op->GetOpMagic()) + "]";
    }
    return text;
}

bool Contains(const ScoreSort::OpList& ops, Operation* target)
{
    return std::find(ops.begin(), ops.end(), target) != ops.end();
}

// 构图工具：按名字创建 tensor 和 op。创建 UB tensor 时会同时为它创建一个 ALLOC，
// 所以从图中取出的 op 列表与真实的输入一样带有 ALLOC
class Graph {
public:
    Graph() : function(builder.GetFunction()) {}

    // withAlloc 为 false 时不创建 ALLOC，供需要手动构造 ALLOC 的用例使用
    void AddUb(const std::string& name, int64_t kib = 16, bool withAlloc = true)
    {
        EXPECT_TRUE(builder.AddTensor(DataType::DT_FP32, ShapeKiB(kib), MemoryType::MEM_UB, name));
        if (withAlloc) {
            const std::string allocName = "alloc_" + name;
            Alloc(allocName, name);
            allocs_[MemId(name)] = allocName;
        }
    }

    void AddDdr(const std::string& name, int64_t kib = 16)
    {
        EXPECT_TRUE(builder.AddTensor(DataType::DT_FP32, ShapeKiB(kib), MemoryType::MEM_DEVICE_DDR, name));
    }

    void AddL1(const std::string& name, int64_t kib = 16)
    {
        EXPECT_TRUE(builder.AddTensor(DataType::DT_FP32, ShapeKiB(kib), MemoryType::MEM_L1, name));
    }

    Operation* Add(const std::string& name, Opcode opcode, std::vector<std::string> ins, std::vector<std::string> outs)
    {
        EXPECT_TRUE(builder.AddOp(opcode, ins, outs, name));
        Operation* op = builder.GetOp(name);
        EXPECT_NE(op, nullptr);
        return op;
    }

    Operation* CopyIn(const std::string& name, const std::string& ddr, const std::string& ub)
    {
        return Add(name, Opcode::OP_COPY_IN, {ddr}, {ub});
    }

    Operation* CopyOut(const std::string& name, const std::string& ub, const std::string& ddr)
    {
        return Add(name, Opcode::OP_COPY_OUT, {ub}, {ddr});
    }

    Operation* Alloc(const std::string& name, const std::string& ub)
    {
        return Add(name, Opcode::OP_UB_ALLOC, {}, {ub});
    }

    int MemId(const std::string& name) { return builder.GetTensor(name)->memoryrange.memId; }

    // 让后创建的 tensor 与先创建的 tensor 共用同一块 UB
    void ShareMemId(const std::string& target, const std::string& source)
    {
        builder.GetTensor(target)->memoryrange.memId = MemId(source);
    }

    // 取出图中的全部 op，包括 ALLOC。公共入口和 MakeSorter 需要完整的列表，只用这个函数的结果
    std::vector<Operation*> AllOps() { return function->Operations().DuplicatedOpList(); }

    // 取出图中给定的 op，并为它们的 UB 输出补上 ALLOC。输入的 ALLOC 不补：由列表之外的 op 产生的输入
    // 在入口处视为已经驻留。只用于列表之外还有其他 op 的图，例如 H1、H2
    std::vector<Operation*> OpsWithOutputAllocs(std::vector<Operation*> ops)
    {
        std::set<int> allocated;
        for (auto* op : ops) {
            if (DependencyManager::IsOpAlloc(op)) {
                allocated.insert(op->GetOutputOperand(0)->memoryrange.memId);
            }
        }
        // 循环体里会往 ops 追加 ALLOC，追加可能使迭代器失效，所以只在最初的元素个数范围内按下标遍历
        const size_t originalSize = ops.size();
        for (size_t i = 0; i < originalSize; ++i) {
            Operation* op = ops[i];
            if (DependencyManager::IsOpAlloc(op)) {
                continue;
            }
            for (const auto& tensor : op->GetOOperands()) {
                const int memId = tensor->memoryrange.memId;
                if (tensor->GetMemoryTypeOriginal() == MemoryType::MEM_UB && allocated.count(memId) == 0) {
                    const auto it = allocs_.find(memId);
                    if (it == allocs_.end()) {
                        ADD_FAILURE() << "no ALLOC for memId " << memId;
                        continue;
                    }
                    ops.push_back(builder.GetOp(it->second));
                    allocated.insert(memId);
                }
            }
        }
        return ops;
    }

    ComputationalGraphBuilder builder;
    Function* function;

private:
    std::map<int, std::string> allocs_; // memId -> ALLOC 的名字
};

// 创建排序器并做完整的初始化，与公共入口的做法相同。ops 必须带有 ALLOC，
// 用 AllOps() 或 OpsWithOutputAllocs() 取得；只传入普通 op 时初始化会失败
std::unique_ptr<ScoreSort> MakeSorter(Graph& graph, const std::vector<Operation*>& ops, int64_t capacityKiB)
{
    auto sorter = std::make_unique<ScoreSort>(ops, *graph.function);
    if (sorter->state_.Init(sorter->operations) != SUCCESS) {
        EXPECT_TRUE(false) << "failed to init ScheduleState";
        return nullptr;
    }
    sorter->state_.localMemSize[MemoryType::MEM_UB] = capacityKiB * KIB;
    return sorter;
}

// 只测试内部函数时使用，ops 不需要带有 ALLOC。
// 完整初始化会检查每个本地内存输出都有 ALLOC，这里只准备建模需要的状态，跳过这项检查
std::unique_ptr<ScoreSort> MakeModel(Graph& graph, const std::vector<Operation*>& ops, int64_t capacityKiB,
                                     bool taskLocal = false)
{
    auto sorter = std::make_unique<ScoreSort>(ops, *graph.function);
    auto& state = sorter->state_;
    state.localMemSize[MemoryType::MEM_UB] = capacityKiB * KIB;
    state.operations = sorter->operations;
    if (state.InitBufRefCount(sorter->operations) != SUCCESS) {
        EXPECT_TRUE(false) << "failed to init buffer ref counts";
        return nullptr;
    }
    auto& dependencies = state.depManager;
    dependencies.InitOpConsumerAndProducer(sorter->operations, true);
    dependencies.Clear();
    for (auto* op : sorter->operations) {
        dependencies.RegisterOp(op);
    }
    for (auto* op : sorter->operations) {
        if (!DependencyManager::IsOpAlloc(op)) {
            dependencies.FindDependencies(op, true);
        }
    }
    EXPECT_EQ(sorter->BuildModel(sorter->GetOrdinaryOps(sorter->operations), taskLocal), SUCCESS);
    EXPECT_EQ(sorter->BuildClusters(), SUCCESS);
    return sorter;
}

int ClusterIdOf(const ScoreSort& sorter, Operation* op)
{
    for (const auto& cluster : sorter.clusters_) {
        if (Contains(cluster.ops, op)) {
            return cluster.id;
        }
    }
    return -1;
}

void ExpectSameState(const ScoreSort::State& expected, const ScoreSort::State& actual)
{
    EXPECT_EQ(expected.resident, actual.resident);
    ASSERT_EQ(expected.buffers.size(), actual.buffers.size());
    for (const auto& entry : expected.buffers) {
        const auto it = actual.buffers.find(entry.first);
        ASSERT_NE(it, actual.buffers.end());
        EXPECT_EQ(entry.second.live, it->second.live);
        EXPECT_EQ(entry.second.remaining, it->second.remaining);
        EXPECT_EQ(entry.second.unread, it->second.unread);
    }
    EXPECT_EQ(expected.done, actual.done);
    EXPECT_EQ(expected.unfinishedPreds, actual.unfinishedPreds);
}

// 测试里独立实现的内存模型，用来核对 ScoreSort 的试算结果
struct MemorySim {
    explicit MemorySim(const ScoreSort& sorter) : capacity(sorter.capacity_), state(sorter.InitialState()) {}

    // 按模型规则执行一个 op：先计入新写出的 buffer，再释放末次访问的 buffer
    void Run(const ScoreSort& sorter, Operation* op)
    {
        const ScoreSort::OpInfo& info = sorter.ops_.at(op);
        int64_t allocated = 0;
        for (int memId : info.writes) {
            if (!state.buffers.at(memId).live) {
                allocated += sorter.buffers_.at(memId).bytes;
            }
        }
        const int64_t opPeak = state.resident + allocated;
        peak = std::max(peak, opPeak);
        excess += std::max<int64_t>(opPeak - capacity, 0);
        state.resident = opPeak;
        for (int memId : info.writes) {
            state.buffers.at(memId).live = true;
        }
        for (int memId : info.reads) {
            --state.buffers.at(memId).unread;
        }
        for (int memId : info.touched) {
            auto& buffer = state.buffers.at(memId);
            if (--buffer.remaining == 0 && !sorter.buffers_.at(memId).liveOut) {
                buffer.live = false;
                state.resident -= sorter.buffers_.at(memId).bytes;
            }
        }
    }

    int64_t capacity;
    ScoreSort::State state;
    int64_t peak = 0;
    int64_t excess = 0;
};

} // namespace

class ScoreSortTest : public ::testing::Test {
public:
    void SetUp() override { Program::GetInstance().Reset(); }
    void TearDown() override {}
};

// ===== 3.1 入口与模式 =====

// A2：相同的输入得到相同的结果
TEST_F(ScoreSortTest, ScoreModeIsDeterministic)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddUb("t1");
    g.AddUb("t2");
    g.CopyIn("c1", "d0", "t1");
    g.Add("a1", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    g.CopyOut("o1", "t2", "d1");

    g.function->paramConfigs_.oooSortModeAiv = "Score";
    const auto ops = g.AllOps();
    std::vector<Operation*> first;
    std::vector<Operation*> second;
    for (auto* result : {&first, &second}) {
        OptimizeSort sort(ops, *g.function);
        ASSERT_EQ(sort.SortOps(), SUCCESS);
        *result = sort.GetOperations();
    }
    EXPECT_EQ(first, second);
}

// A1：列表里含有非 vec 算子时，Score 内部改用 PriorDFS
TEST_F(ScoreSortTest, NonVecOpsInsideScoreUsePriorDFS)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddDdr("d2");
    g.AddUb("t1");
    g.AddUb("t2");
    g.Add("hub", Opcode::OP_HUB, {"d0"}, {"d1"}); // 核类型是 HUB，不是 vec
    g.CopyIn("copyin", "d0", "t1");
    g.Add("add", Opcode::OP_ADD, {"t1", "t1"}, {"t2"}); // 核类型是 AIV
    g.CopyOut("copyout", "t2", "d2");
    const auto ops = g.AllOps();

    // 列表里有 AIV 的 ADD、没有 AIC 算子，所以工厂选择 ScoreSort。
    // 列表里的 HUB 不是 vec 算子，ScoreSort 内部会回退到 PriorDFS
    ASSERT_EQ(OpcodeManager::Inst().GetCoreType(Opcode::OP_HUB), OpCoreType::HUB);
    ASSERT_EQ(OpcodeManager::Inst().GetCoreType(Opcode::OP_ADD), OpCoreType::AIV);
    g.function->paramConfigs_.oooSortModeAiv = "Score";
    EXPECT_EQ(OptimizeSort::ResolveOooSortMode(ops, g.function->paramConfigs_), "Score");
    OptimizeSort sort(ops, *g.function);
    ASSERT_EQ(sort.SortOps(), SUCCESS);

    // 最终顺序与 PriorDFS 的结果相同
    g.function->paramConfigs_.oooSortModeAiv = "";
    OptimizeSort prior(ops, *g.function);
    ASSERT_EQ(prior.SortOps(), SUCCESS);
    EXPECT_EQ(sort.GetOperations(), prior.GetOperations());

    // 直接调用 ScoreSort 的入口，验证它内部的保护逻辑
    g.function->paramConfigs_.oooSortModeAiv = "Score";
    auto sorter = MakeSorter(g, ops, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    ASSERT_EQ(sorter->DoSortOps(), SUCCESS);
    EXPECT_EQ(sorter->operations, prior.GetOperations());
}

// ===== 3.2 依赖及内存建模 =====

// B1：不同的 tensor 共用 memId 时补依赖
TEST_F(ScoreSortTest, SameMemIdDifferentTensorsAddsDependency)
{
    Graph g;
    g.AddDdr("d0");
    g.AddUb("t1");
    g.AddUb("t2");
    g.AddUb("t3");
    auto* o1 = g.CopyIn("o1", "d0", "t1");
    auto* o2 = g.Add("o2", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    auto* o3 = g.CopyIn("o3", "d0", "t3");
    g.ShareMemId("t3", "t1");

    auto sorter = MakeModel(g, {o1, o2, o3}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    const auto& predecessors = sorter->predecessors_.at(o3);
    EXPECT_EQ(predecessors.size(), 2U);
    EXPECT_TRUE(Contains(predecessors, o1));
    EXPECT_TRUE(Contains(predecessors, o2));
}

// B2：同一个逻辑 tensor 的两次写之间不补依赖
TEST_F(ScoreSortTest, SameTensorWritesAddNoDependency)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddUb("t1");
    auto* o1 = g.CopyIn("o1", "d0", "t1");
    auto* o3 = g.CopyIn("o3", "d0", "t1");
    auto* o2 = g.CopyOut("o2", "t1", "d1");

    auto sorter = MakeModel(g, {o1, o3, o2}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    // op1 → op3 是按列表顺序会补上的依赖，现在不再补
    EXPECT_FALSE(Contains(sorter->predecessors_.at(o3), o1));
    // op1 → op2 和 op3 → op2 来自 depManager
    EXPECT_TRUE(Contains(sorter->predecessors_.at(o2), o1));
    EXPECT_TRUE(Contains(sorter->predecessors_.at(o2), o3));
}

// B3：两次都是读时不补依赖
TEST_F(ScoreSortTest, BothReadsAddNoDependency)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddDdr("d2");
    g.AddUb("t1");
    auto* o1 = g.CopyIn("o1", "d0", "t1");
    auto* o2 = g.CopyOut("o2", "t1", "d1");
    auto* o3 = g.CopyOut("o3", "t1", "d2");

    auto sorter = MakeModel(g, {o1, o2, o3}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    EXPECT_TRUE(Contains(sorter->predecessors_.at(o3), o1));
    EXPECT_FALSE(Contains(sorter->predecessors_.at(o3), o2));
}

// B3（续）：同一个 raw tensor 的两个不重叠区间不补依赖，重叠的区间要补
TEST_F(ScoreSortTest, DisjointViewsAddNoDependency)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddDdr("d2");
    g.AddUb("base", 64); // 形状 {64, 256}
    const auto base = g.builder.GetTensor("base");
    const int memId = base->memoryrange.memId;
    // 在 base 上创建三个视图：vb 与 va 不重叠，vc 与 va 重叠
    auto addView = [&g, &base, memId](const std::string& name, int64_t columnOffset) {
        auto view = base->View(*g.function, std::vector<int64_t>{64, 128}, std::vector<int64_t>{0, columnOffset});
        view->SetMemoryTypeBoth(MemoryType::MEM_UB, true);
        view->memoryrange.memId = memId;
        g.builder.tensors_[name] = view;
    };
    addView("va", 0);
    addView("vb", 128);
    addView("vc", 0);
    auto* writer = g.CopyIn("writer", "d0", "va");
    auto* disjointReader = g.CopyOut("disjoint", "vb", "d1");
    auto* overlappingReader = g.CopyOut("overlapping", "vc", "d2");

    auto sorter = MakeModel(g, {writer, disjointReader, overlappingReader}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    // 三个视图共用同一个 memId，所以它们都在同一个 buffer 上
    ASSERT_EQ(sorter->buffers_.size(), 1U);
    // vb 与 va 不重叠，两者之间不补依赖
    EXPECT_FALSE(Contains(sorter->predecessors_.at(disjointReader), writer));
    // vc 与 va 重叠，按列表顺序补上 writer → overlappingReader
    EXPECT_TRUE(Contains(sorter->predecessors_.at(overlappingReader), writer));
}

// B4：读者数和访问数按不同的 op 计数
TEST_F(ScoreSortTest, ReadersAndAccessesCountDistinctOps)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddDdr("d2");
    g.AddUb("t1");
    g.AddUb("t2");
    g.CopyIn("w1", "d0", "t1");
    g.CopyIn("w2", "d0", "t1");
    g.CopyIn("w3", "d0", "t1");
    g.CopyOut("r1", "t1", "d1");
    g.CopyOut("r2", "t1", "d2");
    // 既读又写这块内存的 op：读 T1，写 T2。T2 与 T1 是不同的 logical tensor，共用一个 memId
    g.Add("inplace", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    g.ShareMemId("t2", "t1");

    auto sorter = MakeModel(g, g.function->Operations().DuplicatedOpList(), DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    const ScoreSort::Buffer& buffer = sorter->buffers_.at(g.MemId("t1"));
    EXPECT_EQ(buffer.readers, 3U);
    EXPECT_EQ(buffer.accesses, 6U);
}

// B5：建模阶段的 liveIn 和 liveOut 标志。运行阶段 liveOut 的 buffer 不释放，见 D2
TEST_F(ScoreSortTest, LiveInAndLiveOut)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddUb("t1");
    auto* producer = g.CopyIn("producer", "d0", "t1");
    auto* consumer = g.CopyOut("consumer", "t1", "d1");
    const int memId = g.MemId("t1");

    // 只排序消费者：buffer 在列表内没有被写过，算作进入列表时已驻留
    auto readerOnly = MakeModel(g, {consumer}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(readerOnly, nullptr);
    EXPECT_TRUE(readerOnly->buffers_.at(memId).liveIn);
    EXPECT_FALSE(readerOnly->buffers_.at(memId).liveOut);

    // 只排序生产者：消费者在列表之外
    auto writerOnly = MakeModel(g, {producer}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(writerOnly, nullptr);
    EXPECT_FALSE(writerOnly->buffers_.at(memId).liveIn);
    EXPECT_TRUE(writerOnly->buffers_.at(memId).liveOut);

    // 按 task 记账时，列表外的消费者不再保留这个 buffer
    auto taskLocal = MakeModel(g, {producer}, DEFAULT_UB_CAPACITY_KIB, true);
    ASSERT_NE(taskLocal, nullptr);
    EXPECT_FALSE(taskLocal->buffers_.at(memId).liveOut);
}

// B6：按 memId 补上的依赖会进入前驱集合，并影响合流点的前驱数量
TEST_F(ScoreSortTest, MemoryHazardEdgesAffectScoringDependencies)
{
    Graph g;
    g.AddDdr("d0");
    g.AddUb("t1");
    g.AddUb("t2");
    g.AddUb("t3");
    g.AddUb("t4");
    auto* o1 = g.CopyIn("o1", "d0", "t1");
    auto* o2 = g.Add("o2", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    auto* o3 = g.CopyIn("o3", "d0", "t3");
    auto* join = g.Add("join", Opcode::OP_ADD, {"t2", "t3"}, {"t4"});
    const ScoreSort::Band& band = ScoreSort::Candidate3Parameters().bands[1];
    // 先执行 o1、o2，让 T2 驻留，然后计算 o3 的间接收益
    auto indirectOfO3 = [&](ScoreSort& sorter) {
        auto state = sorter.InitialState();
        for (auto* op : {o1, o2}) {
            const auto& info = sorter.ops_.at(op);
            sorter.Advance(op, info, state.resident + sorter.AllocatedBytes(info, state), state);
        }
        return sorter.IndirectCredit(o3, state, band);
    };

    // T3 与 T1 的 memId 不同：没有补边，合流点只有 2 个前驱
    auto separate = MakeModel(g, {o1, o2, o3, join}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(separate, nullptr);
    EXPECT_EQ(separate->predecessors_.at(o3).size(), 0U);
    EXPECT_EQ(separate->predecessors_.at(join).size(), 2U);
    EXPECT_EQ(separate->InitialState().unfinishedPreds.at(join), 2U);
    const double separateIndirect = indirectOfO3(*separate);

    // T3 与 T1 共用 memId：补上 o1 → o3、o2 → o3，以及 o1 → join、o2 → join
    g.ShareMemId("t3", "t1");
    auto linked = MakeModel(g, {o1, o2, o3, join}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(linked, nullptr);
    EXPECT_EQ(linked->predecessors_.at(o3).size(), 2U);
    EXPECT_EQ(linked->predecessors_.at(join).size(), 3U);
    EXPECT_EQ(linked->InitialState().unfinishedPreds.at(join), 3U);
    // o1、o2 在同一个簇里，补边之前这个簇就是 join 的前驱簇，所以前驱簇的数量不变
    const auto& joinCluster = linked->clusters_.at(static_cast<size_t>(ClusterIdOf(*linked, join)));
    EXPECT_EQ(joinCluster.predecessors.size(), 2U);
    // 计算 o3 的间接收益时 o1、o2 都已执行，合流点的未完成前驱数在两种情况下都是 1，收益相同
    EXPECT_DOUBLE_EQ(indirectOfO3(*linked), separateIndirect);
    EXPECT_DOUBLE_EQ(separateIndirect, 16384.0);
}

// ===== 3.3 分支与簇 =====

// C1：单入单出的链合并成一个簇，深度正确
TEST_F(ScoreSortTest, SingleChainMergesIntoOneCluster)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddUb("t1");
    g.AddUb("t2");
    auto* o1 = g.CopyIn("o1", "d0", "t1");
    auto* o2 = g.Add("o2", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    auto* o3 = g.CopyOut("o3", "t2", "d1");

    auto sorter = MakeModel(g, {o1, o2, o3}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    ASSERT_EQ(sorter->clusters_.size(), 1U);
    EXPECT_EQ(sorter->clusters_[0].ops, ScoreSort::OpList({o1, o2, o3}));
    EXPECT_EQ(sorter->ops_.at(o1).depth, 3U);
    EXPECT_EQ(sorter->ops_.at(o2).depth, 2U);
    EXPECT_EQ(sorter->ops_.at(o3).depth, 1U);
}

// C2：有两个输入的 op 不合并
TEST_F(ScoreSortTest, TwoInputsInDifferentBuffersDoNotMerge)
{
    Graph g;
    g.AddDdr("d0");
    g.AddUb("t1");
    g.AddUb("t2");
    g.AddUb("t3");
    g.AddUb("t4");
    auto* o1 = g.CopyIn("o1", "d0", "t1");
    auto* o2 = g.Add("o2", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    auto* o3 = g.Add("o3", Opcode::OP_ADD, {"t2", "t2"}, {"t3"});
    auto* o4 = g.Add("o4", Opcode::OP_ADD, {"t3", "t1"}, {"t4"});

    auto sorter = MakeModel(g, {o1, o2, o3, o4}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    ASSERT_EQ(sorter->clusters_.size(), 2U);
    EXPECT_EQ(sorter->clusters_[0].ops, ScoreSort::OpList({o1, o2, o3}));
    EXPECT_EQ(sorter->clusters_[1].ops, ScoreSort::OpList({o4}));
}

// C3：一个分支开始后要排完才换分支
TEST_F(ScoreSortTest, BranchLockedUntilFinished)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddDdr("d2");
    g.AddUb("ta");
    g.AddUb("tx");
    g.AddUb("ty");
    g.AddUb("tb");
    auto* a1 = g.CopyIn("a1", "d0", "ta");
    g.CopyIn("x0", "d0", "tx"); // 让 A2 有两个输入，不会与 A1 合并
    auto* a2 = g.Add("a2", Opcode::OP_ADD, {"ta", "tx"}, {"ty"});
    auto* b1 = g.CopyIn("b1", "d0", "tb");
    g.CopyOut("b2", "tb", "d2");

    auto sorter = MakeModel(g, g.function->Operations().DuplicatedOpList(), DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    sorter->ResetCandidates();
    sorter->schedState_ = sorter->InitialState();
    const int branchA = ClusterIdOf(*sorter, a1);
    const Operation* rootA = sorter->clusters_.at(static_cast<size_t>(branchA)).branch;
    const int clusterA2 = ClusterIdOf(*sorter, a2);
    const int clusterB = ClusterIdOf(*sorter, b1);

    // 提交分支 A 的一个簇之后，分支 A 被锁定
    sorter->CommitCluster(branchA, ScoreSort::Trial());
    EXPECT_EQ(sorter->activeBranch_, rootA);
    // 分支 B 的簇没有前驱，所以已经在 ready 集合里，但锁定期间不会被选中
    EXPECT_TRUE(sorter->clusters_.at(static_cast<size_t>(clusterB)).predecessors.empty());
    EXPECT_EQ(sorter->ready_.count(clusterB), 1U);
    ScoreSort::Trial best;
    int winner = -1;
    ASSERT_TRUE(sorter->SelectCluster(best, winner));
    EXPECT_NE(winner, clusterB);
    EXPECT_EQ(sorter->clusters_.at(static_cast<size_t>(winner)).branch, rootA);
    sorter->CommitCluster(winner, best);
    ASSERT_TRUE(sorter->SelectCluster(best, winner));
    EXPECT_EQ(winner, clusterA2);
    sorter->CommitCluster(winner, best);
    // 分支 A 的簇全部排完后解除锁定，这时才能选到分支 B
    EXPECT_EQ(sorter->activeBranch_, nullptr);
    ASSERT_TRUE(sorter->SelectCluster(best, winner));
    EXPECT_EQ(winner, clusterB);
}

// C4：祖先关系可以传递，并且影响合并
TEST_F(ScoreSortTest, AncestorIsTransitive)
{
    Graph g;
    g.AddDdr("d0");
    g.AddUb("t1");
    g.AddUb("t2");
    g.AddUb("t3");
    g.AddUb("t4");
    auto* o1 = g.CopyIn("o1", "d0", "t1");
    auto* o2 = g.Add("o2", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    auto* x = g.Add("x", Opcode::OP_ADD, {"t2", "t2"}, {"t3"});
    auto* o3 = g.Add("o3", Opcode::OP_ADD, {"t1", "t3"}, {"t4"});

    auto sorter = MakeModel(g, {o1, o2, x, o3}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    // o1 的另一个后继 o3 只与 x 直接相连，o2 是 x 的祖先，所以 o1 仍然可以和 o2 合并
    EXPECT_EQ(ClusterIdOf(*sorter, o1), ClusterIdOf(*sorter, o2));
    EXPECT_EQ(ClusterIdOf(*sorter, o1), ClusterIdOf(*sorter, x));
    EXPECT_NE(ClusterIdOf(*sorter, o1), ClusterIdOf(*sorter, o3));
}

// C5：得分完全相同时选择编号小的簇
TEST_F(ScoreSortTest, EqualScoreSelectsSmallerClusterId)
{
    Graph g;
    g.AddDdr("d0");
    g.AddUb("t1");
    g.AddUb("t2");
    auto* o1 = g.CopyIn("o1", "d0", "t1");
    auto* o2 = g.CopyIn("o2", "d0", "t2");

    auto sorter = MakeModel(g, {o1, o2}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    ASSERT_EQ(sorter->clusters_.size(), 2U);
    ASSERT_EQ(sorter->clusters_[0].ops.front(), o1);
    sorter->ResetCandidates();
    sorter->schedState_ = sorter->InitialState();
    ScoreSort::Trial best;
    int winner = -1;
    ASSERT_TRUE(sorter->SelectCluster(best, winner));
    // 两个簇的得分相同，先遍历到的簇编号为 0
    EXPECT_EQ(winner, 0);
}

// ===== 3.4 内存生命周期 =====

// D1：先写入后释放
TEST_F(ScoreSortTest, AllocateThenRelease)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddUb("t1");
    g.AddUb("t2");
    auto* writer = g.CopyIn("writer", "d0", "t1");
    auto* reader = g.Add("reader", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    g.CopyOut("consumer", "t2", "d1");
    const int t1 = g.MemId("t1");
    const int t2 = g.MemId("t2");

    auto sorter = MakeModel(g, g.function->Operations().DuplicatedOpList(), DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    auto state = sorter->InitialState();
    sorter->Advance(writer, sorter->ops_.at(writer), sorter->AllocatedBytes(sorter->ops_.at(writer), state), state);
    const int64_t peak = state.resident + sorter->AllocatedBytes(sorter->ops_.at(reader), state);
    EXPECT_EQ(peak, 32 * KIB);
    sorter->Advance(reader, sorter->ops_.at(reader), peak, state);
    // T1 被释放，T2 因为后面还有消费者而保留
    EXPECT_FALSE(state.buffers.at(t1).live);
    EXPECT_TRUE(state.buffers.at(t2).live);
    EXPECT_EQ(state.resident, 16 * KIB);
}

// D2：运行阶段，liveOut 的 buffer 不释放。标志本身的判定见 B5
TEST_F(ScoreSortTest, LiveOutBufferNeverReleased)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddUb("t1");
    auto* writer = g.CopyIn("writer", "d0", "t1");
    g.CopyOut("consumer", "t1", "d1");
    const int t1 = g.MemId("t1");

    auto sorter = MakeModel(g, {writer}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    auto state = sorter->InitialState();
    sorter->Advance(writer, sorter->ops_.at(writer), sorter->AllocatedBytes(sorter->ops_.at(writer), state), state);
    EXPECT_TRUE(state.buffers.at(t1).live);
    EXPECT_EQ(state.resident, 16 * KIB);
}

// D3：读写同一块内存时不重复计入
TEST_F(ScoreSortTest, InPlaceWriteNotCountedTwice)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddUb("t1");
    g.AddUb("t2");
    auto* writer = g.CopyIn("writer", "d0", "t1");
    // inplace 读 T1 并写 T2。T2 与 T1 是不同的 logical tensor，共用一个 memId
    auto* inPlace = g.Add("inplace", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    g.CopyOut("copyout", "t2", "d1"); // 后续的消费者使这块内存不会被提前释放
    g.ShareMemId("t2", "t1");
    const int t1 = g.MemId("t1");

    auto sorter = MakeModel(g, g.function->Operations().DuplicatedOpList(), DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    auto state = sorter->InitialState();
    sorter->Advance(writer, sorter->ops_.at(writer), sorter->AllocatedBytes(sorter->ops_.at(writer), state), state);
    EXPECT_EQ(state.resident, 16 * KIB);
    // T2 所在的内存已经驻留，不新申请内存：峰值与执行前的驻留量相同，执行后这块内存仍然驻留
    EXPECT_EQ(sorter->AllocatedBytes(sorter->ops_.at(inPlace), state), 0);
    const int64_t peak = state.resident + sorter->AllocatedBytes(sorter->ops_.at(inPlace), state);
    EXPECT_EQ(peak, 16 * KIB);
    sorter->Advance(inPlace, sorter->ops_.at(inPlace), peak, state);
    EXPECT_EQ(state.resident, 16 * KIB);
    EXPECT_TRUE(state.buffers.at(t1).live);
}

// D4：同 memId 的原地复用链持续驻留，直到最后一次访问
TEST_F(ScoreSortTest, InPlaceChainStaysResidentUntilLastAccess)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddUb("t1");
    g.AddUb("t2");
    auto* writer = g.CopyIn("writer", "d0", "t1");
    auto* inPlace = g.Add("inplace", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    auto* reader = g.CopyOut("reader", "t2", "d1");
    g.ShareMemId("t2", "t1");
    const int memId = g.MemId("t1");

    auto sorter = MakeModel(g, {writer, inPlace, reader}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    auto state = sorter->InitialState();
    EXPECT_FALSE(state.buffers.at(memId).live);
    Operation* ops[] = {writer, inPlace, reader};
    for (Operation* current : ops) {
        const int64_t peak = state.resident + sorter->AllocatedBytes(sorter->ops_.at(current), state);
        sorter->Advance(current, sorter->ops_.at(current), peak, state);
        if (current != reader) {
            EXPECT_TRUE(state.buffers.at(memId).live);
            EXPECT_EQ(state.resident, 16 * KIB);
        }
    }
    EXPECT_FALSE(state.buffers.at(memId).live);
    EXPECT_EQ(state.resident, 0);
}

// D5：同一个输入产生的两个 buffer 各自释放
TEST_F(ScoreSortTest, MultipleOutputsReleasedSeparately)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddDdr("d2");
    g.AddUb("t0");
    g.AddUb("t1");
    g.AddUb("t2");
    auto* producer = g.CopyIn("producer", "d0", "t0");
    auto* writer1 = g.Add("writer1", Opcode::OP_ADD, {"t0", "t0"}, {"t1"});
    auto* writer2 = g.Add("writer2", Opcode::OP_ADD, {"t0", "t0"}, {"t2"});
    auto* reader1 = g.CopyOut("reader1", "t1", "d1");
    auto* reader2 = g.CopyOut("reader2", "t2", "d2");
    const int t0 = g.MemId("t0");
    const int t1 = g.MemId("t1");
    const int t2 = g.MemId("t2");

    auto sorter = MakeModel(g, g.function->Operations().DuplicatedOpList(), DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    auto state = sorter->InitialState();
    // 按依赖顺序逐个执行，每次的瞬时峰值等于当前驻留量加上新写出的字节数
    Operation* ops[] = {producer, writer1, writer2, reader1, reader2};
    const int64_t peaks[] = {16, 32, 48, 32, 16};
    const int64_t residents[] = {16, 32, 32, 16, 0};
    for (size_t i = 0; i < 5; ++i) {
        Operation* current = ops[i];
        const int64_t peak = state.resident + sorter->AllocatedBytes(sorter->ops_.at(current), state);
        EXPECT_EQ(peak, peaks[i] * KIB) << "op index " << i;
        sorter->Advance(current, sorter->ops_.at(current), peak, state);
        EXPECT_EQ(state.resident, residents[i] * KIB) << "op index " << i;
    }
    // T0 被两个 op 读取，在第二个 op 执行后才释放；T1、T2 各自在最后一次读取后释放
    EXPECT_FALSE(state.buffers.at(t0).live);
    EXPECT_FALSE(state.buffers.at(t1).live);
    EXPECT_FALSE(state.buffers.at(t2).live);
}

// ===== 3.5 评分及档位切换 =====

// E1：占用率恰好等于阈值时，属于更高的那一档
TEST_F(ScoreSortTest, BandSelectedAtThresholdBoundary)
{
    Graph g;
    g.AddDdr("d0");
    g.AddUb("t1");
    auto* writer = g.CopyIn("writer", "d0", "t1");

    auto sorter = MakeModel(g, {writer}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    const ScoreSort::Parameters& parameters = ScoreSort::Candidate3Parameters();
    const double capacity = static_cast<double>(DEFAULT_UB_CAPACITY_KIB * KIB);

    // 这个 op 没有输入，得分就是“深度项的权重”减去“分配压力项的权重”，据此判断它用了哪一档参数
    auto expectedScore = [&parameters](size_t level) {
        return parameters.bands[level].weights[0] - parameters.bands[level].weights[2];
    };
    auto scoreAt = [&sorter, writer](int64_t resident) {
        auto state = sorter->InitialState();
        state.resident = resident;
        ScoreSort::Step step;
        EXPECT_TRUE(sorter->ScoreOp(writer, state, step));
        return step.score;
    };
    const int64_t low = static_cast<int64_t>(std::floor(parameters.thresholds[0] * capacity));
    EXPECT_DOUBLE_EQ(scoreAt(low), expectedScore(0));
    EXPECT_DOUBLE_EQ(scoreAt(low + 1), expectedScore(1));
    const int64_t high = static_cast<int64_t>(std::floor(parameters.thresholds[1] * capacity));
    EXPECT_DOUBLE_EQ(scoreAt(high), expectedScore(1));
    EXPECT_DOUBLE_EQ(scoreAt(high + 1), expectedScore(2));
}

// E1（续）：一个簇内的三个 op 分别落在低、中、高三个档位，簇的得分是三者的平均值
TEST_F(ScoreSortTest, BandSelectedPerOpInsideCluster)
{
    Graph g;
    g.AddDdr("d0");
    g.AddUb("t1");
    g.AddUb("t2");
    g.AddUb("t3");
    g.AddUb("t4");
    auto* o1 = g.CopyIn("o1", "d0", "t1");
    auto* o2 = g.Add("o2", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    auto* o3 = g.Add("o3", Opcode::OP_ADD, {"t2", "t2"}, {"t3"});
    g.Add("o4", Opcode::OP_ADD, {"t1", "t3"}, {"t4"});

    // 容量 44 KiB：三个 op 执行时的占用率约为 0、0.36、0.73
    auto sorter = MakeModel(g, g.function->Operations().DuplicatedOpList(), 44);
    ASSERT_NE(sorter, nullptr);
    const size_t clusterId = static_cast<size_t>(ClusterIdOf(*sorter, o1));
    ASSERT_EQ(ClusterIdOf(*sorter, o2), static_cast<int>(clusterId));
    ASSERT_EQ(ClusterIdOf(*sorter, o3), static_cast<int>(clusterId));

    // 逐个 op 推进状态并打分，作为参照
    auto reference = sorter->InitialState();
    double total = 0;
    std::vector<double> scores;
    for (auto* op : {o1, o2, o3}) {
        ScoreSort::Step step;
        ASSERT_TRUE(sorter->ScoreOp(op, reference, step));
        scores.push_back(step.score);
        total += step.score;
        sorter->Advance(op, sorter->ops_.at(op), step.peak, reference);
    }
    // 三个档位的得分互不相同，说明确实发生了档位切换
    EXPECT_NE(scores[0], scores[1]);
    EXPECT_NE(scores[1], scores[2]);

    auto state = sorter->InitialState();
    ScoreSort::Trial trial;
    ASSERT_TRUE(sorter->Evaluate(sorter->clusters_.at(clusterId), state, trial));
    EXPECT_DOUBLE_EQ(trial.score, total / 3);
    EXPECT_DOUBLE_EQ(trial.score, (scores[0] + scores[1] + scores[2]) / 3);
}

// E2：释放收益的三种情况
TEST_F(ScoreSortTest, ReadCreditThreeCases)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddDdr("d2");
    g.AddDdr("d3");
    g.AddUb("t1");
    g.CopyIn("writer", "d0", "t1");
    g.CopyOut("r1", "t1", "d1");
    g.CopyOut("r2", "t1", "d2");
    g.CopyOut("r3", "t1", "d3");
    const int memId = g.MemId("t1");

    auto sorter = MakeModel(g, g.function->Operations().DuplicatedOpList(), DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    ASSERT_EQ(sorter->buffers_.at(memId).readers, 3U);
    const double alpha = 0.5;
    auto state = sorter->InitialState();
    auto& buffer = state.buffers.at(memId);

    // 最后一次访问：收益是整个 buffer 的大小
    buffer.remaining = 1;
    EXPECT_DOUBLE_EQ(sorter->ReadCredit(memId, state, alpha), 16384.0);

    // 最后一次读取之后还有写入：收益为 0
    buffer.remaining = 2;
    buffer.unread = 1;
    EXPECT_DOUBLE_EQ(sorter->ReadCredit(memId, state, alpha), 0.0);

    // 三个读者中已经读过一个：收益按公式计算
    buffer.remaining = 3;
    buffer.unread = 2;
    const double fraction = static_cast<double>(3 - 2) / 3;
    EXPECT_DOUBLE_EQ(sorter->ReadCredit(memId, state, alpha), 16384.0 * (1 + alpha * std::pow(fraction, 2.0)) / 2);
}

// E3：几个合流后继读同一个 buffer 时，这个 buffer 的间接收益只取最大值；不同 buffer 之间相加
TEST_F(ScoreSortTest, IndirectCreditTakesMaxPerBuffer)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("dp");
    g.AddDdr("dq");
    g.AddUb("t1", 64);
    g.AddUb("t2", 32);
    g.AddUb("tc");
    g.AddUb("to1");
    g.AddUb("to2");
    g.AddUb("to3");
    g.AddUb("to4");
    auto* producer = g.CopyIn("producer", "dp", "t1");
    auto* producer2 = g.CopyIn("producer2", "dq", "t2");
    auto* candidate = g.CopyIn("candidate", "d0", "tc");
    g.Add("add1", Opcode::OP_ADD, {"tc", "t1"}, {"to1"});
    g.Add("add2", Opcode::OP_ADD, {"tc", "t1"}, {"to2"});
    g.Add("add3", Opcode::OP_ADD, {"tc", "t2"}, {"to3"});
    g.Add("add4", Opcode::OP_ADD, {"tc", "t2"}, {"to4"});

    auto sorter = MakeModel(g, g.function->Operations().DuplicatedOpList(), DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    const int t1 = g.MemId("t1");
    const int t2 = g.MemId("t2");
    // T1、T2 各有两个读者，都是 candidate 的合流后继
    ASSERT_EQ(sorter->buffers_.at(t1).readers, 2U);
    ASSERT_EQ(sorter->buffers_.at(t2).readers, 2U);
    for (auto* next : sorter->successors_.at(candidate)) {
        ASSERT_EQ(sorter->predecessors_.at(next).size(), 2U);
    }

    // 两个生产者执行之后 T1、T2 驻留，每个合流后继都只剩 candidate 这一个未完成的前驱
    auto state = sorter->InitialState();
    for (auto* op : {producer, producer2}) {
        const auto& info = sorter->ops_.at(op);
        sorter->Advance(op, info, state.resident + sorter->AllocatedBytes(info, state), state);
    }
    ASSERT_TRUE(state.buffers.at(t1).live);
    ASSERT_TRUE(state.buffers.at(t2).live);
    const ScoreSort::Band& band = ScoreSort::Candidate3Parameters().bands[1]; // p 为 2
    ASSERT_DOUBLE_EQ(band.p, 2.0);
    // 每个合流后继的未完成前驱数是 1，不做折扣
    for (auto* next : sorter->successors_.at(candidate)) {
        ASSERT_EQ(state.unfinishedPreds.at(next), 1U);
    }
    // 两个读者都还没读：T1 的收益是 64 / 2 = 32 KiB，T2 是 32 / 2 = 16 KiB
    EXPECT_DOUBLE_EQ(sorter->ReadCredit(t1, state, band.alpha), 32768.0);
    EXPECT_DOUBLE_EQ(sorter->ReadCredit(t2, state, band.alpha), 16384.0);
    // T1 取两个后继中的最大值 32 KiB，T2 取 16 KiB，两者相加
    EXPECT_DOUBLE_EQ(sorter->IndirectCredit(candidate, state, band), 32768.0 + 16384.0);
    // 如果把四个后继的贡献直接相加，会得到这个值
    EXPECT_NE(sorter->IndirectCredit(candidate, state, band), 2 * 32768.0 + 2 * 16384.0);
}

// E4：合流点的未完成前驱数随执行变化，间接收益跟着变化。
// T1、T2、T3 是三个不同的 logical tensor，共用一个 memId，所以只走内部模型，不走完整的排序入口
TEST_F(ScoreSortTest, MissingPredecessorsChangeDynamically)
{
    Graph g;
    g.AddDdr("dp");
    g.AddDdr("da");
    g.AddDdr("dc");
    g.AddUb("t1", 64);
    g.AddUb("t2", 64);
    g.AddUb("t3", 64);
    g.AddUb("to1");
    g.AddUb("to2");
    auto* p1 = g.CopyIn("p1", "dp", "t1");
    auto* a = g.CopyIn("a", "da", "t2");
    auto* candidate = g.CopyIn("candidate", "dc", "t3");
    auto* join1 = g.Add("join1", Opcode::OP_ADD, {"t2", "t3"}, {"to1"});
    auto* join2 = g.Add("join2", Opcode::OP_ADD, {"t2", "t3"}, {"to2"});
    g.ShareMemId("t2", "t1");
    g.ShareMemId("t3", "t1");

    auto sorter = MakeModel(g, {p1, a, candidate, join1, join2}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    const int memId = g.MemId("t1");
    // 两个 ADD 都读 T2 和 T3，所以都要等 A 和 candidate
    ASSERT_TRUE(Contains(sorter->predecessors_.at(join1), a));
    ASSERT_TRUE(Contains(sorter->predecessors_.at(join1), candidate));
    ASSERT_TRUE(Contains(sorter->predecessors_.at(join2), a));
    ASSERT_TRUE(Contains(sorter->predecessors_.at(join2), candidate));
    ASSERT_EQ(sorter->buffers_.at(memId).readers, 2U);
    const ScoreSort::Band& band = ScoreSort::Candidate3Parameters().bands[1]; // p 为 2
    ASSERT_DOUBLE_EQ(band.p, 2.0);

    // P1 执行之后这块内存驻留。两个 ADD 都还有 A 和 candidate 两个前驱没有执行
    auto state = sorter->InitialState();
    const auto& info = sorter->ops_.at(p1);
    sorter->Advance(p1, info, state.resident + sorter->AllocatedBytes(info, state), state);
    ASSERT_TRUE(state.buffers.at(memId).live);
    ASSERT_EQ(state.unfinishedPreds.at(join1), 2U);
    ASSERT_EQ(state.unfinishedPreds.at(join2), 2U);
    // 两个读者都还没读，ReadCredit 是 64 / 2 = 32 KiB。未完成前驱数是 2，收益要除以 2 ^ 2
    const double credit = sorter->ReadCredit(memId, state, band.alpha);
    EXPECT_DOUBLE_EQ(credit, 32768.0);
    EXPECT_DOUBLE_EQ(sorter->IndirectCredit(candidate, state, band), credit / 4);

    // A 执行之后，两个 ADD 只剩 candidate 这一个前驱，不再折扣
    const auto& infoA = sorter->ops_.at(a);
    sorter->Advance(a, infoA, state.resident + sorter->AllocatedBytes(infoA, state), state);
    ASSERT_EQ(state.unfinishedPreds.at(join1), 1U);
    ASSERT_EQ(state.unfinishedPreds.at(join2), 1U);
    EXPECT_DOUBLE_EQ(sorter->ReadCredit(memId, state, band.alpha), credit);
    EXPECT_DOUBLE_EQ(sorter->IndirectCredit(candidate, state, band), credit);
}

// E5：簇的得分是各个 op 得分的平均值
TEST_F(ScoreSortTest, ClusterScoreIsAverageOverOps)
{
    Graph g;
    g.AddDdr("d0");
    g.AddUb("t1");
    g.AddUb("t2");
    g.AddUb("t3");
    auto* o1 = g.CopyIn("o1", "d0", "t1");
    g.Add("o2", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    g.Add("o3", Opcode::OP_ADD, {"t2", "t2"}, {"t3"});

    auto sorter = MakeModel(g, g.function->Operations().DuplicatedOpList(), DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    const auto& cluster = sorter->clusters_.at(static_cast<size_t>(ClusterIdOf(*sorter, o1)));
    ASSERT_EQ(cluster.ops.size(), 3U);

    auto reference = sorter->InitialState();
    double sum = 0;
    for (auto* op : cluster.ops) {
        ScoreSort::Step step;
        ASSERT_TRUE(sorter->ScoreOp(op, reference, step));
        sum += step.score;
        sorter->Advance(op, sorter->ops_.at(op), step.peak, reference);
    }
    auto state = sorter->InitialState();
    ScoreSort::Trial trial;
    ASSERT_TRUE(sorter->Evaluate(cluster, state, trial));
    EXPECT_DOUBLE_EQ(trial.score, sum / 3);
    EXPECT_NE(trial.score, sum);
}

// E6：分配压力考虑 buffer 的读者数量
TEST_F(ScoreSortTest, PressureAccountsForFanout)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddDdr("d2");
    g.AddDdr("d3");
    g.AddUb("t1", 64);
    g.AddUb("t2");
    g.AddUb("t9", 64);
    auto* op1 = g.CopyIn("op1", "d0", "t1");
    g.Add("op2", Opcode::OP_ADD, {"t1", "t1"}, {"t2"}); // 同一个 op 重复读取只计 1 次
    g.CopyOut("op3", "t1", "d1");
    g.CopyOut("op4", "t1", "d2");
    g.CopyIn("op9", "d0", "t9");
    g.CopyOut("r1", "t9", "d3");
    g.CopyOut("r2", "t9", "d1");
    g.CopyOut("r3", "t9", "d2");
    g.CopyOut("r4", "t9", "d3");

    auto sorter = MakeModel(g, g.function->Operations().DuplicatedOpList(), DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    // 多个 op 写同一个 buffer 不会增加读者数；同一个 op 重复读取只计 1 次
    EXPECT_EQ(sorter->buffers_.at(g.MemId("t1")).readers, 3U);
    EXPECT_EQ(sorter->buffers_.at(g.MemId("t9")).readers, 4U);
    EXPECT_EQ(sorter->maxReaders_, 4U);

    const ScoreSort::Band& band = ScoreSort::Candidate3Parameters().bands[1]; // beta 为 1.5
    ASSERT_DOUBLE_EQ(band.beta, 1.5);
    const auto& weights = band.weights;
    auto state = sorter->InitialState();
    state.resident = 80 * KIB; // 落在第二档
    ScoreSort::Step step;
    ASSERT_TRUE(sorter->ScoreOp(op1, state, step));
    // pressure = 64 KiB * (1 + 1.5 * 2 / 4) = 112 KiB
    const double pressure = 65536.0 * (1 + band.beta * 2 / sorter->maxReaders_);
    EXPECT_DOUBLE_EQ(pressure, 114688.0);
    EXPECT_DOUBLE_EQ(step.score, weights[0] * 2 / 2 + (weights[1] * 0 - weights[2] * pressure) / 65536.0);

    // 输出已经驻留时，pressure 为 0
    state = sorter->InitialState();
    state.buffers.at(g.MemId("t1")).live = true;
    state.resident = 80 * KIB;
    ASSERT_TRUE(sorter->ScoreOp(op1, state, step));
    EXPECT_DOUBLE_EQ(step.score, weights[0] * 2 / 2);
}

// ===== 3.6 试算与回滚 =====

// F1：试算后状态完全恢复
TEST_F(ScoreSortTest, EvaluateRestoresState)
{
    Graph g;
    g.AddDdr("d0");
    g.AddUb("t1");
    g.AddUb("t2");
    g.AddUb("t3");
    g.AddUb("t4");
    g.CopyIn("o1", "d0", "t1");
    g.Add("o2", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    g.Add("o3", Opcode::OP_ADD, {"t2", "t2"}, {"t3"});
    g.Add("o4", Opcode::OP_ADD, {"t3", "t1"}, {"t4"});

    auto sorter = MakeModel(g, g.function->Operations().DuplicatedOpList(), DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    sorter->ResetCandidates();
    sorter->schedState_ = sorter->InitialState();
    sorter->CommitCluster(0, ScoreSort::Trial());
    // 每一步只试算当前选中的簇，并检查试算前后的状态相同
    for (size_t step = 1; step < sorter->clusters_.size(); ++step) {
        ScoreSort::Trial best;
        int winner = -1;
        ASSERT_TRUE(sorter->SelectCluster(best, winner));
        const auto before = sorter->schedState_;
        ScoreSort::Trial trial;
        ASSERT_TRUE(sorter->Evaluate(sorter->clusters_.at(static_cast<size_t>(winner)), sorter->schedState_, trial));
        ExpectSameState(before, sorter->schedState_);
        sorter->CommitCluster(winner, best);
    }
}

// F2：试算和提交的结果与独立模拟一致
TEST_F(ScoreSortTest, TrialMatchesIndependentSimulation)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddUb("t1");
    g.AddUb("t2");
    g.AddUb("t3");
    g.AddUb("t4");
    g.AddUb("t5");
    g.CopyIn("o1", "d0", "t1");
    g.Add("o2", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    g.Add("o3", Opcode::OP_ADD, {"t2", "t2"}, {"t3"});
    g.Add("o4", Opcode::OP_ADD, {"t3", "t1"}, {"t4"});
    g.Add("o5", Opcode::OP_ADD, {"t4", "t2"}, {"t5"});

    auto sorter = MakeModel(g, g.function->Operations().DuplicatedOpList(), 40);
    ASSERT_NE(sorter, nullptr);
    sorter->ResetCandidates();
    sorter->schedState_ = sorter->InitialState();
    // 按调度器选出的顺序逐个簇推进，这是拓扑合法的顺序。独立模拟从同一个状态出发
    for (size_t step = 0; step < sorter->clusters_.size(); ++step) {
        ScoreSort::Trial best;
        int winner = -1;
        ASSERT_TRUE(sorter->SelectCluster(best, winner));
        const auto& cluster = sorter->clusters_.at(static_cast<size_t>(winner));
        MemorySim sim(*sorter);
        sim.state = sorter->schedState_;
        for (auto* op : cluster.ops) {
            sim.Run(*sorter, op);
        }
        ScoreSort::Trial trial;
        ASSERT_TRUE(sorter->Evaluate(cluster, sorter->schedState_, trial));
        EXPECT_EQ(trial.peak, sim.peak);
        EXPECT_EQ(trial.excess, sim.excess);
        // 提交后的状态与独立模拟的最终状态一致
        sorter->CommitCluster(winner, best);
        EXPECT_EQ(sorter->schedState_.resident, sim.state.resident);
        for (const auto& entry : sim.state.buffers) {
            EXPECT_EQ(sorter->schedState_.buffers.at(entry.first).live, entry.second.live);
        }
    }
}

// F3：试算失败时只恢复已执行的 op
TEST_F(ScoreSortTest, FailureRollsBackOnlyAdvancedOps)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddUb("t1");
    g.AddUb("t2");
    auto* o1 = g.CopyIn("o1", "d0", "t1");
    auto* o2 = g.Add("o2", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    auto* failing = g.CopyOut("failing", "t2", "d1"); // 读取的 T2 此时还没有写入

    auto sorter = MakeModel(g, {o1, o2, failing}, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    auto state = sorter->InitialState();
    const auto before = state;

    // 第一个 op 就失败
    ScoreSort::Cluster firstOnly;
    firstOnly.id = 0;
    firstOnly.ops = {failing};
    firstOnly.touchedBuffers = {g.MemId("t2")};
    ScoreSort::Trial trial;
    EXPECT_FALSE(sorter->Evaluate(firstOnly, state, trial));
    ExpectSameState(before, state);

    // 第一个 op 执行成功，第二个 op 失败
    ScoreSort::Cluster twoOps;
    twoOps.id = 0;
    twoOps.ops = {o1, failing};
    twoOps.touchedBuffers = {g.MemId("t1"), g.MemId("t2")};
    EXPECT_FALSE(sorter->Evaluate(twoOps, state, trial));
    ExpectSameState(before, state);
}

// ===== 3.7 ALLOC 回插 =====

// G1：ALLOC 紧邻第一次使用它的 op，多个 ALLOC 保持原有先后
TEST_F(ScoreSortTest, AllocPlacedRightBeforeFirstUse)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddDdr("d2");
    g.AddUb("t1", 16, false);
    g.AddUb("t2", 16, false);
    g.AddUb("t3", 16, false);
    g.Alloc("alloc1", "t1");
    g.Alloc("alloc2", "t2");
    auto* consumer = g.Add("consumer", Opcode::OP_ADD, {"t1", "t2"}, {"t3"});
    g.CopyOut("copyout", "t3", "d1");

    // 用 Operations(false) 取创建时的顺序。默认的 Operations() 会把函数的 op 列表原地排序，
    // 之后两个 ALLOC 的先后就不再是创建时的先后
    auto sorter = MakeModel(g, g.function->Operations(false).DuplicatedOpList(), DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    ASSERT_EQ(sorter->RunSchedule(), SUCCESS);
    std::vector<Operation*> output;
    ASSERT_EQ(sorter->ReinsertAlloc(output), SUCCESS);
    // 两个 ALLOC 都紧挨着第一个使用它们的 op，并且保持原有的先后
    const size_t position = PositionOf(output, g.builder.GetOp("alloc1"));
    ASSERT_LT(position + 2, output.size());
    EXPECT_EQ(output[position], g.builder.GetOp("alloc1"));
    EXPECT_EQ(output[position + 1], g.builder.GetOp("alloc2"));
    EXPECT_EQ(output[position + 2], consumer);
}

// G2：没有被引用的 ALLOC 导致回退，非 UB 的 ALLOC 也要回插
TEST_F(ScoreSortTest, UnusedAllocFallsBackAndNonUbAllocReinserted)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddUb("t1", 16, false);
    g.AddUb("t2", 16, false);
    g.AddUb("unused", 16, false);
    g.Alloc("alloc1", "t1");
    g.Alloc("allocUnused", "unused");
    g.CopyIn("copyin", "d0", "t1");
    g.CopyOut("copyout", "t1", "d1");

    // 有一个 ALLOC 的输出没有被任何 op 使用
    auto sorter = MakeModel(g, g.function->Operations().DuplicatedOpList(), DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    ASSERT_EQ(sorter->RunSchedule(), SUCCESS);
    std::vector<Operation*> output;
    EXPECT_EQ(sorter->ReinsertAlloc(output), FAILED);

    // 非 UB 的 ALLOC 同样被回插到第一次使用之前
    Graph l1Graph;
    l1Graph.AddDdr("d0");
    l1Graph.AddUb("t1", 16, false);
    l1Graph.AddL1("l1");
    l1Graph.Add("allocL1", Opcode::OP_L1_ALLOC, {}, {"l1"});
    auto* user = l1Graph.Add("user", Opcode::OP_ADD, {"l1", "l1"}, {"t1"});
    auto l1Sorter = MakeModel(l1Graph, l1Graph.function->Operations().DuplicatedOpList(), DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(l1Sorter, nullptr);
    ASSERT_EQ(l1Sorter->RunSchedule(), SUCCESS);
    std::vector<Operation*> l1Output;
    ASSERT_EQ(l1Sorter->ReinsertAlloc(l1Output), SUCCESS);
    const size_t position = PositionOf(l1Output, l1Graph.builder.GetOp("allocL1"));
    ASSERT_LT(position + 1, l1Output.size());
    EXPECT_EQ(l1Output[position + 1], user);
}

// ===== 3.8 E 的比较与回退 =====

// H1、H2 共用的图。L、TC、TB 各有一个列表之外的 op，所以 L 在入口处已经驻留，TC 和 TB 一直驻留
struct ExcessGraphOps {
    Operation* a1 = nullptr;
    Operation* a2 = nullptr;
    Operation* b1 = nullptr;
    Operation* b2 = nullptr;
    Operation* d1 = nullptr;
    Operation* d2 = nullptr;
    Operation* d3 = nullptr;
};

ExcessGraphOps BuildExcessComparisonGraph(Graph& g)
{
    g.AddDdr("d0");
    g.AddDdr("dc");
    g.AddDdr("dd1");
    g.AddDdr("dd2");
    g.AddDdr("dd3");
    g.AddUb("l", 32);
    g.AddUb("ta", 64);
    g.AddUb("tb", 64);
    g.AddUb("tbb", 64);
    g.AddUb("tc", 64);
    g.CopyIn("pl", "d0", "l"); // 不在排序列表中，所以 L 在入口处已经驻留
    ExcessGraphOps node;
    node.a1 = g.CopyIn("a1", "d0", "ta");
    node.a2 = g.Add("a2", Opcode::OP_ADD, {"ta", "l"}, {"tb"});
    node.b1 = g.CopyIn("b1", "d0", "tbb");
    node.b2 = g.Add("b2", Opcode::OP_ADD, {"tbb", "l"}, {"tc"});
    g.CopyOut("outside", "tc", "dc"); // 不在排序列表中，所以 TC 一直驻留
    node.d1 = g.CopyOut("d1", "tb", "dd1");
    node.d2 = g.CopyOut("d2", "tb", "dd2");
    node.d3 = g.CopyOut("d3", "tb", "dd3");
    g.CopyOut("outsideTb", "tb", "dd3"); // 不在排序列表中，所以 TB 一直驻留
    return node;
}

// H1：两个顺序的峰值相同时，只有累计超额能把它们区分开；最终顺序的累计超额不高于 PriorDFS 的
TEST_F(ScoreSortTest, ChooseByExcessNotPeak)
{
    Graph g;
    const ExcessGraphOps node = BuildExcessComparisonGraph(g);
    const auto ops = g.OpsWithOutputAllocs({node.a1, node.a2, node.b1, node.b2, node.d1, node.d2, node.d3});
    const ScoreSort::OpList sequential = {node.a1, node.a2, node.d1, node.d2, node.d3, node.b1, node.b2};
    const ScoreSort::OpList interleaved = {node.a1, node.b1, node.b2, node.a2, node.d1, node.d2, node.d3};

    // 模拟给定的顺序之前要先建立内存模型
    auto reference = MakeSorter(g, ops, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(reference, nullptr);
    std::vector<Operation*> scoreOrder;
    ASSERT_EQ(reference->BuildScoreOrder(scoreOrder), SUCCESS);
    const auto scoreSequence = reference->GetOrdinaryOps(scoreOrder);
    // 这两种顺序的最大峰值相同，只有累计超额不同
    ScoreSort::Bytes sequentialPeak = 0;
    ScoreSort::Bytes sequentialExcess = 0;
    ASSERT_EQ(reference->SimulateMemory(sequential, sequentialPeak, sequentialExcess), SUCCESS);
    ScoreSort::Bytes interleavedPeak = 0;
    ScoreSort::Bytes interleavedExcess = 0;
    ASSERT_EQ(reference->SimulateMemory(interleaved, interleavedPeak, interleavedExcess), SUCCESS);
    EXPECT_EQ(sequentialPeak, 224 * KIB);
    EXPECT_EQ(interleavedPeak, 224 * KIB);
    EXPECT_EQ(sequentialExcess, 32 * KIB);
    EXPECT_EQ(interleavedExcess, 64 * KIB);

    // Score 和 PriorDFS 各自排出的顺序，用同一个模型模拟
    g.function->paramConfigs_.oooSortModeAiv = "";
    OptimizeSort prior(ops, *g.function);
    ASSERT_EQ(prior.SortOps(), SUCCESS);
    const auto priorSequence = reference->GetOrdinaryOps(prior.GetOperations());
    ScoreSort::Bytes scorePeak = 0;
    ScoreSort::Bytes scoreExcess = 0;
    ASSERT_EQ(reference->SimulateMemory(scoreSequence, scorePeak, scoreExcess), SUCCESS);
    ScoreSort::Bytes priorPeak = 0;
    ScoreSort::Bytes priorExcess = 0;
    ASSERT_EQ(reference->SimulateMemory(priorSequence, priorPeak, priorExcess), SUCCESS);

    // 实际执行的实例：最终顺序的累计超额不高于 PriorDFS 的
    g.function->paramConfigs_.oooSortModeAiv = "Score";
    auto sorter = MakeSorter(g, ops, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    ASSERT_EQ(sorter->DoSortOps(), SUCCESS);
    const auto finalSequence = sorter->GetOrdinaryOps(sorter->operations);
    ScoreSort::Bytes finalPeak = 0;
    ScoreSort::Bytes finalExcess = 0;
    ASSERT_EQ(reference->SimulateMemory(finalSequence, finalPeak, finalExcess), SUCCESS);
    EXPECT_LE(finalExcess, priorExcess) << "Score: " << DescribeOrder(scoreSequence)
                                        << "\nPriorDFS: " << DescribeOrder(priorSequence);
    // Score 的超额不大于 PriorDFS 的超额时，采用的是 Score 的顺序
    if (scoreExcess <= priorExcess) {
        EXPECT_EQ(finalSequence, scoreSequence);
    } else {
        EXPECT_EQ(finalSequence, priorSequence);
    }
}

// H2：两种算法的超额相等时，采用 Score 的顺序
TEST_F(ScoreSortTest, EqualExcessUsesScore)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddDdr("d2");
    g.AddDdr("d3");
    g.AddUb("l", 32);
    g.AddUb("t1");
    g.AddUb("t2");
    g.AddUb("t3");
    g.CopyIn("pl", "d0", "l"); // 不在排序列表中，所以 L 在入口处已经驻留
    auto* x = g.Add("x", Opcode::OP_ADD, {"l", "l"}, {"t1"}); // 浅链：读 L，读完之后 L 可以释放
    auto* ox = g.CopyOut("ox", "t1", "d1");
    auto* c = g.CopyIn("c", "d2", "t2");
    auto* m = g.Add("m", Opcode::OP_ADD, {"t2", "t2"}, {"t3"}); // 深链：只有新分配，没有释放收益
    auto* o = g.CopyOut("o", "t3", "d3");
    const auto ops = g.OpsWithOutputAllocs({x, ox, c, m, o});

    // 容量足够大时，任何顺序的累计超额都是 0
    auto reference = MakeSorter(g, ops, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(reference, nullptr);
    std::vector<Operation*> scoreOrder;
    ASSERT_EQ(reference->BuildScoreOrder(scoreOrder), SUCCESS);
    const auto scoreSequence = reference->GetOrdinaryOps(scoreOrder);
    g.function->paramConfigs_.oooSortModeAiv = "";
    OptimizeSort prior(ops, *g.function);
    ASSERT_EQ(prior.SortOps(), SUCCESS);
    const auto priorSequence = reference->GetOrdinaryOps(prior.GetOperations());
    ScoreSort::Bytes scorePeak = 0;
    ScoreSort::Bytes scoreExcess = 0;
    ASSERT_EQ(reference->SimulateMemory(scoreSequence, scorePeak, scoreExcess), SUCCESS);
    ScoreSort::Bytes priorPeak = 0;
    ScoreSort::Bytes priorExcess = 0;
    ASSERT_EQ(reference->SimulateMemory(priorSequence, priorPeak, priorExcess), SUCCESS);
    EXPECT_EQ(scoreExcess, priorExcess);
    // Score 先排能释放 L 的浅链，PriorDFS 按深度先排深链，所以两种顺序不同。
    // 顺序不同，最终结果才能说明采用的是 Score
    EXPECT_EQ(scoreSequence, ScoreSort::OpList({x, ox, c, m, o}));
    EXPECT_EQ(priorSequence, ScoreSort::OpList({c, m, o, x, ox}));

    g.function->paramConfigs_.oooSortModeAiv = "Score";
    auto sorter = MakeSorter(g, ops, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    ASSERT_EQ(sorter->DoSortOps(), SUCCESS);
    EXPECT_EQ(sorter->operations, scoreOrder);
}

// H2（续）：两种算法的超额不同时，采用的是超额较小的那个顺序
TEST_F(ScoreSortTest, DifferentExcessSelectsSmaller)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddDdr("d2");
    g.AddDdr("d3");
    g.AddUb("l", 96);
    g.AddUb("tr");
    g.AddUb("t1", 64);
    g.AddUb("t2", 64);
    g.CopyIn("pl", "d0", "l"); // 不在排序列表中，所以 L 在入口处已经驻留
    auto* r = g.Add("r", Opcode::OP_ADD, {"l", "l"}, {"tr"}); // 读 L，读完之后 L 可以释放
    auto* q = g.CopyOut("q", "tr", "d1");
    auto* c = g.CopyIn("c", "d2", "t1");
    auto* m = g.Add("m", Opcode::OP_ADD, {"t1", "t1"}, {"t2"});
    auto* o = g.CopyOut("o", "t2", "d3");
    const auto ops = g.OpsWithOutputAllocs({r, q, c, m, o});

    auto reference = MakeSorter(g, ops, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(reference, nullptr);
    std::vector<Operation*> scoreOrder;
    ASSERT_EQ(reference->BuildScoreOrder(scoreOrder), SUCCESS);
    const auto scoreSequence = reference->GetOrdinaryOps(scoreOrder);
    g.function->paramConfigs_.oooSortModeAiv = "";
    OptimizeSort prior(ops, *g.function);
    ASSERT_EQ(prior.SortOps(), SUCCESS);
    const auto priorSequence = reference->GetOrdinaryOps(prior.GetOperations());
    ScoreSort::Bytes scorePeak = 0;
    ScoreSort::Bytes scoreExcess = 0;
    ASSERT_EQ(reference->SimulateMemory(scoreSequence, scorePeak, scoreExcess), SUCCESS);
    ScoreSort::Bytes priorPeak = 0;
    ScoreSort::Bytes priorExcess = 0;
    ASSERT_EQ(reference->SimulateMemory(priorSequence, priorPeak, priorExcess), SUCCESS);
    // Score 先执行 R，L 提前释放，之后 C、M 的分配不会超过 UB 容量，超额为 0。
    // PriorDFS 先执行较深的 C、M、O，此时 L 还占着 96 KiB，M 执行时的峰值超出容量 32 KiB
    EXPECT_EQ(scoreSequence, ScoreSort::OpList({r, q, c, m, o}));
    EXPECT_EQ(priorSequence, ScoreSort::OpList({c, m, o, r, q}));
    EXPECT_EQ(scoreExcess, 0);
    EXPECT_EQ(priorExcess, 32 * KIB);

    g.function->paramConfigs_.oooSortModeAiv = "Score";
    auto sorter = MakeSorter(g, ops, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    ASSERT_EQ(sorter->DoSortOps(), SUCCESS);
    // 超额较小的是 Score 的顺序
    EXPECT_EQ(sorter->operations, scoreOrder);
}

// H3：Score 排序失败时使用 PriorDFS
TEST_F(ScoreSortTest, ScoreFailureFallsBack)
{
    Graph g;
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddUb("t1");
    g.AddUb("t2");
    auto* o1 = g.CopyIn("o1", "d0", "t1");
    auto* o2 = g.CopyIn("o2", "d0", "t2");
    g.CopyOut("o3", "t1", "d1");
    const auto ops = g.AllOps();

    // 第一部分：建模之后加入一条形成环的依赖，建簇失败
    auto cyclic = MakeSorter(g, ops, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(cyclic, nullptr);
    ASSERT_EQ(cyclic->BuildModel(cyclic->GetOrdinaryOps(cyclic->operations), false), SUCCESS);
    cyclic->predecessors_.at(o1).push_back(o2);
    cyclic->predecessors_.at(o2).push_back(o1);
    EXPECT_EQ(cyclic->BuildClusters(), FAILED);

    // 第二部分：去掉 UB 容量后，Score 建模失败，回退到 PriorDFS
    g.function->paramConfigs_.oooSortModeAiv = "";
    OptimizeSort prior(ops, *g.function);
    ASSERT_EQ(prior.SortOps(), SUCCESS);
    g.function->paramConfigs_.oooSortModeAiv = "Score";
    auto sorter = MakeSorter(g, ops, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    sorter->state_.localMemSize.erase(MemoryType::MEM_UB);
    ASSERT_EQ(sorter->DoSortOps(), SUCCESS);
    EXPECT_EQ(sorter->operations, prior.GetOperations());
}

// ===== 3.10 混合函数 =====

// 本组用例在 A5 上覆盖 MIX 图的 task 排序路径。用例结束后恢复进入用例前的平台设置
class ArchScope {
public:
    ArchScope(const ArchScope&) = delete;
    ArchScope& operator=(const ArchScope&) = delete;

    explicit ArchScope(NPUArch arch) : saved_(Platform::Instance().GetSoc().GetNPUArch())
    {
        Platform::Instance().GetSoc().SetNPUArch(arch);
    }

    ~ArchScope() { Platform::Instance().GetSoc().SetNPUArch(saved_); }

private:
    NPUArch saved_;
};

// 混合图，结构与 test_schedule_ooo.cpp 的 TestOoO1C2V 相同：
// AIC 部分把数据搬到 L1、L0 做矩阵乘，AIV 部分在 UB 上做向量计算
struct MixGraphOps {
    Operation* adds1 = nullptr; // ADDS1：写出 UB 上的 T7，T7 由列表外的 L1_COPY_UB 读取
};

MixGraphOps BuildMixGraph(Graph& g)
{
    const std::vector<std::string> tensorNames{"t1",   "t3",   "t6",   "t7",   "t8",  "t10",
                                               "DDR1", "DDR2", "DDR3", "DDR4", "t11", "t12"};
    const std::vector<MemoryType> tensorMemTypes{
        MemoryType::MEM_L1,         MemoryType::MEM_L1,         MemoryType::MEM_UB,         MemoryType::MEM_UB,
        MemoryType::MEM_UB,         MemoryType::MEM_UB,         MemoryType::MEM_DEVICE_DDR, MemoryType::MEM_DEVICE_DDR,
        MemoryType::MEM_DEVICE_DDR, MemoryType::MEM_DEVICE_DDR, MemoryType::MEM_UB,         MemoryType::MEM_UB};
    const std::vector<Opcode> opCodes{
        Opcode::OP_L1_ALLOC, Opcode::OP_L1_ALLOC,  Opcode::OP_L0A_ALLOC,  Opcode::OP_L0B_ALLOC, Opcode::OP_L0C_ALLOC,
        Opcode::OP_UB_ALLOC, Opcode::OP_UB_ALLOC,  Opcode::OP_UB_ALLOC,   Opcode::OP_UB_ALLOC,  Opcode::OP_COPY_IN,
        Opcode::OP_COPY_IN,  Opcode::OP_L1_TO_L0A, Opcode::OP_L1_TO_L0B,  Opcode::OP_A_MUL_B,   Opcode::OP_L0C_COPY_UB,
        Opcode::OP_ADDS,     Opcode::OP_COPY_OUT,  Opcode::OP_L1_COPY_UB, Opcode::OP_ADDS,      Opcode::OP_COPY_OUT,
        Opcode::OP_UB_ALLOC, Opcode::OP_UB_ALLOC,  Opcode::OP_ADDS,       Opcode::OP_UB_COPY_L1};
    const std::vector<std::vector<std::string>> ioperands{
        {},     {},           {},     {},     {},     {},     {},     {},      {}, {"DDR1"}, {"DDR2"}, {"t1"},
        {"t3"}, {"t2", "t4"}, {"t5"}, {"t6"}, {"t7"}, {"t3"}, {"t8"}, {"t10"}, {}, {},       {"t11"},  {"t12"}};
    const std::vector<std::vector<std::string>> ooperands{
        {"t1"}, {"t3"}, {"t2"}, {"t4"}, {"t5"},   {"t6"}, {"t7"},  {"t8"},   {"t10"}, {"t11"}, {"t3"},  {"t2"},
        {"t4"}, {"t5"}, {"t6"}, {"t7"}, {"DDR3"}, {"t8"}, {"t10"}, {"DDR4"}, {"t11"}, {"t12"}, {"t12"}, {"t1"}};
    const std::vector<std::string> opNames{
        "L1_Alloc1", "L1_Alloc2",  "L0A_Alloc1", "L0B_Alloc1", "L0C_Alloc1", "UB_Alloc1", "UB_Alloc2",   "UB_Alloc3",
        "UB_Alloc4", "COPY_IN1",   "COPY_IN2",   "L1_TO_L0A",  "L1_TO_L0B",  "A_MUL_B",   "L0C_COPY_UB", "ADDS1",
        "COPY_OUT1", "L1_COPY_UB", "ADDS2",      "COPY_OUT2",  "UB_Alloc5",  "UB_Alloc6", "ADDS3",       "UB_COPY_L1"};
    EXPECT_TRUE(g.builder.AddTensors(DataType::DT_FP32, {16, 16}, tensorMemTypes, tensorNames, 0));
    EXPECT_TRUE(g.builder.AddTensors(DataType::DT_FP32, {16, 16},
                                     {MemoryType::MEM_L0A, MemoryType::MEM_L0B, MemoryType::MEM_L0C},
                                     {"t2", "t4", "t5"}, 0));
    EXPECT_TRUE(g.builder.AddOps(opCodes, ioperands, ooperands, opNames, true));
    g.builder.GetOp("ADDS1")->SetAttribute(OpAttributeKey::isCube, false);
    MixGraphOps ops;
    ops.adds1 = g.builder.GetOp("ADDS1");
    return ops;
}

// I1：函数里含有 AIC 算子时，BuildScoreOrder 自动改为按 task 记账
TEST_F(ScoreSortTest, TaskLocalAccountingDerivedFromFunction)
{
    ArchScope arch(NPUArch::DAV_3510);
    Graph g;
    const MixGraphOps mix = BuildMixGraph(g);
    // 只把 ADDS1 和为它的输出 T7 分配内存的 ALLOC 交给排序器
    Operation* allocOfT7 = nullptr;
    for (auto* producer : g.builder.GetTensor("t7")->GetProducers()) {
        if (DependencyManager::IsOpAlloc(producer)) {
            allocOfT7 = producer;
        }
    }
    ASSERT_NE(allocOfT7, nullptr);
    const std::vector<Operation*> ops = {mix.adds1, allocOfT7};
    auto sorter = MakeSorter(g, ops, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(sorter, nullptr);
    std::vector<Operation*> order;
    ASSERT_EQ(sorter->BuildScoreOrder(order), SUCCESS);
    // 函数里有 AIC 算子，所以按 task 记账；跨 task 的输出 T7 不再保留
    EXPECT_TRUE(sorter->taskLocal_);
    EXPECT_FALSE(sorter->buffers_.at(g.MemId("t7")).liveOut);

    // 对照：同样的 op 放在纯 AIV 函数里，按整张图记账，T7 的 liveOut 保持为真
    Graph pure;
    pure.AddDdr("d0");
    pure.AddDdr("d1");
    pure.AddUb("t7");
    auto* writer = pure.CopyIn("writer", "d0", "t7");
    pure.CopyOut("outside", "t7", "d1");
    const auto pureOps = pure.OpsWithOutputAllocs({writer});
    auto pureSorter = MakeSorter(pure, pureOps, DEFAULT_UB_CAPACITY_KIB);
    ASSERT_NE(pureSorter, nullptr);
    std::vector<Operation*> pureOrder;
    ASSERT_EQ(pureSorter->BuildScoreOrder(pureOrder), SUCCESS);
    EXPECT_FALSE(pureSorter->taskLocal_);
    EXPECT_TRUE(pureSorter->buffers_.at(pure.MemId("t7")).liveOut);
}

// I2：配置为 Score 时，混合图经过完整的调度流程能够成功，结果保持依赖顺序
TEST_F(ScoreSortTest, ScoreModeRunsThroughOoOSchedule)
{
    ArchScope arch(NPUArch::DAV_3510);
    Graph g;
    BuildMixGraph(g);
    g.function->paramConfigs_.oooSortModeAiv = "Score";
    const auto before = g.function->Operations().DuplicatedOpList();
    ASSERT_EQ(before.size(), 24U);

    OoOSchedule oooSchedule;
    std::pair<uint64_t, Function*> program(0, g.function);
    int64_t workspaceSize = 0;
    std::vector<Operation*> opList = before;
    const Status result = oooSchedule.Schedule(opList, *g.function, program, workspaceSize);
    // 调度流程会把新的顺序写回函数
    const auto after = g.function->Operations(false).DuplicatedOpList();
    ASSERT_EQ(result, SUCCESS);

    // 原有的 op 都还在，也没有重复
    const std::set<Operation*> beforeSet(before.begin(), before.end());
    const std::set<Operation*> afterSet(after.begin(), after.end());
    EXPECT_EQ(afterSet.size(), after.size());
    for (auto* op : before) {
        EXPECT_NE(afterSet.count(op), 0U);
    }
    // 每个 op 都排在它输入的生产者之后，ALLOC 也因此排在第一次使用它的 op 之前
    std::set<Operation*> emitted;
    for (auto* op : after) {
        for (const auto& tensor : op->GetIOperands()) {
            for (auto* producer : tensor->GetProducers()) {
                if (producer != op && beforeSet.count(producer) != 0) {
                    EXPECT_NE(emitted.count(producer), 0U) << "op " << op->GetOpMagic() << " precedes its producer";
                }
            }
        }
        emitted.insert(op);
    }
}

// ===== 3.11 SIMT 容量 =====

// J1、J2 共用的图。LB、LA、LC 由列表之外的 op 产出，在入口处已经驻留。
// A1 读 LA 并写出很小的 TA；A2 读 TA 和 LC，写出一块很大的 TB；R 读 LB，读完之后 LB 可以释放
struct SimtGraphOps {
    Operation* a1 = nullptr;
    Operation* a2 = nullptr;
    Operation* r = nullptr;
    Operation* outside = nullptr; // 列表之外的 op，用来放置需要 SIMT 的标记
};

SimtGraphOps BuildSimtGraph(Graph& g)
{
    g.AddDdr("d0");
    g.AddDdr("d1");
    g.AddDdr("d2");
    g.AddDdr("d3");
    g.AddUb("lb", 64);
    g.AddUb("la", 128);
    g.AddUb("lc", 16);
    g.AddUb("ta", 1);
    g.AddUb("tb", 166);
    g.CopyIn("plb", "d0", "lb");
    g.CopyIn("pla", "d1", "la");
    SimtGraphOps ops;
    ops.outside = g.CopyIn("plc", "d2", "lc");
    ops.a1 = g.Add("a1", Opcode::OP_ADD, {"la", "la"}, {"ta"});
    ops.a2 = g.Add("a2", Opcode::OP_ADD, {"ta", "lc"}, {"tb"});
    ops.r = g.CopyOut("r", "lb", "d3");
    return ops;
}

// J1：函数里有算子需要 SIMT 时，UB 容量与后调度取得一致
TEST_F(ScoreSortTest, SimtCapacityFollowsPostSchedule)
{
    ArchScope arch(NPUArch::DAV_3510);
    const std::string simtAttr = OP_ATTR_PREFIX + "requires_simt";
    Graph g;
    const SimtGraphOps node = BuildSimtGraph(g);
    const auto ops = g.OpsWithOutputAllocs({node.a1, node.a2, node.r});

    // 没有算子需要 SIMT 时使用默认容量，这里把默认容量设为 A5 的 248 KiB
    auto plain = MakeSorter(g, ops, 248);
    ASSERT_NE(plain, nullptr);
    std::vector<Operation*> order;
    ASSERT_EQ(plain->BuildScoreOrder(order), SUCCESS);
    EXPECT_EQ(plain->capacity_, 248 * KIB);

    // 标记显式设为 false 时同样使用默认容量
    node.outside->SetAttribute(simtAttr, false);
    auto disabled = MakeSorter(g, ops, 248);
    ASSERT_NE(disabled, nullptr);
    ASSERT_EQ(disabled->BuildScoreOrder(order), SUCCESS);
    EXPECT_EQ(disabled->capacity_, 248 * KIB);

    // 需要 SIMT 的算子不在排序列表中也能识别，容量是 A5 的 SIMT 容量 216 KiB
    node.outside->SetAttribute(simtAttr, true);
    auto simt = MakeSorter(g, ops, 248);
    ASSERT_NE(simt, nullptr);
    ASSERT_EQ(simt->BuildScoreOrder(order), SUCCESS);
    EXPECT_EQ(simt->capacity_, 216 * KIB);
}

// J2：UB 容量不同时，最终采用的顺序可能不同
TEST_F(ScoreSortTest, SimtCapacityChangesSelectedOrder)
{
    ArchScope arch(NPUArch::DAV_3510);
    Graph g;
    const SimtGraphOps node = BuildSimtGraph(g);
    const auto ops = g.OpsWithOutputAllocs({node.a1, node.a2, node.r});
    // Score 先排 A1、A2，此时 LB 还占着内存；PriorDFS 先执行 R，把 LB 释放
    const ScoreSort::OpList scoreFirst = {node.a1, node.a2, node.r};
    const ScoreSort::OpList releaseFirst = {node.r, node.a1, node.a2};
    g.function->paramConfigs_.oooSortModeAiv = "Score";

    // 容量 248 KiB 时两种顺序都不超限，采用的是 Score 的顺序
    auto plain = MakeSorter(g, ops, 248);
    ASSERT_NE(plain, nullptr);
    ASSERT_EQ(plain->DoSortOps(), SUCCESS);
    const auto plainSequence = plain->GetOrdinaryOps(plain->operations);
    EXPECT_EQ(plainSequence, scoreFirst) << "actual: " << DescribeOrder(plainSequence);

    // 容量 216 KiB 时 Score 的顺序会超限，采用的是 PriorDFS 的顺序
    node.outside->SetAttribute(OP_ATTR_PREFIX + "requires_simt", true);
    auto simt = MakeSorter(g, ops, 248);
    ASSERT_NE(simt, nullptr);
    ASSERT_EQ(simt->DoSortOps(), SUCCESS);
    const auto simtSequence = simt->GetOrdinaryOps(simt->operations);
    EXPECT_EQ(simtSequence, releaseFirst) << "actual: " << DescribeOrder(simtSequence);
}

} // namespace npu::tile_fwk
