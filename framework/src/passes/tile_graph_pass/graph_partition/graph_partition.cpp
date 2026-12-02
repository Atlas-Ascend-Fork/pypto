/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file graph_partitioner.cpp
 * \brief
 */

#include "graph_partition.h"
#include <algorithm>
#include "interface/function/function.h"
#include "passes/pass_check/iso_partitioner_checker.h"
#include "passes/pass_log/pass_log.h"
#include "passes/tile_graph_pass/graph_partition/graph_partition_token_dependency.h"

namespace npu::tile_fwk {

namespace {

Status RunIsoPartition(Function& function)
{
    APASS_LOG_INFO_F(Elements::Function, "===> Start GraphPartition. Mode: IsoPartitioner.");
    IsoPartitioner partitioner;
    if (partitioner.SetParameter(function.paramConfigs_.sgParallelNum, function.paramConfigs_.sgPgLowerBound, true) !=
        SUCCESS) {
        APASS_LOG_ERROR_F(Elements::Config,
                          "Set parameters of IsoPartitioner failed, sgParallelNum: %d, sgPgLowerBound: %d, "
                          "expected both to be non-negative.",
                          function.paramConfigs_.sgParallelNum, function.paramConfigs_.sgPgLowerBound);
        return FAILED;
    }
    if (partitioner.PartitionGraph(function) != SUCCESS) {
        APASS_LOG_ERROR_F(Elements::Function, "GraphPartition failed, function: %s, total ops: %zu.",
                          function.GetRawName().c_str(), function.Operations().size());
        return FAILED;
    }
    if (FinalizePartitionWithTokenDependency(function) != SUCCESS) {
        APASS_LOG_ERROR_F(Elements::Function,
                          "FinalizePartitionWithTokenDependency failed (RunIsoPartition), function: %s.",
                          function.GetRawName().c_str());
        return FAILED;
    }
    APASS_LOG_INFO_F(Elements::Function, "===> End GraphPartition.");
    return SUCCESS;
}

Status RunOspPartition(Function& function, const std::string& partitionMode)
{
    APASS_LOG_INFO_F(Elements::Function, "===> Start GraphPartition. Mode: %s", partitionMode.c_str());
    OspMode mode = (partitionMode == "OspBsp") ? OspMode::MERKLEBSP : OspMode::SARKAR;

    OspPartitioner partitioner(mode);
    if (partitioner.SetParameter(function) != SUCCESS) {
        APASS_LOG_ERROR_F(Elements::Config, "Set parameters of OspPartitioner failed.");
        return FAILED;
    }
    if (partitioner.PartitionGraph(function) != SUCCESS) {
        APASS_LOG_ERROR_F(Elements::Function, "GraphPartitionOSP failed, function: %s, total ops: %zu.",
                          function.GetRawName().c_str(), function.Operations().size());
        return FAILED;
    }
    if (FinalizePartitionWithTokenDependency(function) != SUCCESS) {
        APASS_LOG_ERROR_F(Elements::Function,
                          "FinalizePartitionWithTokenDependency failed (RunOspPartition), function: %s.",
                          function.GetRawName().c_str());
        return FAILED;
    }
    APASS_LOG_INFO_F(Elements::Function, "===> End GraphPartitionOSP.");
    return SUCCESS;
}

Status CheckContract(Function& function)
{
    for (const auto& op : function.Operations()) {
        if (op.GetOpcode() != Opcode::OP_CONTRACT) {
            continue;
        }
        for (const auto& output : op.GetOOperands()) {
            if (output == nullptr) {
                continue;
            }
            for (const auto& consumer : output->GetConsumers()) {
                if (consumer == nullptr || consumer->GetOpcode() != Opcode::OP_CONTRACT) {
                    continue;
                }
                APASS_LOG_ERROR_F(Elements::Operation, "GraphPartition found consecutive contract ops [%d] and [%d].%s",
                                  op.GetOpMagic(), consumer->GetOpMagic(), GetFormatBacktrace(op).c_str());
                return FAILED;
            }
        }
    }
    return SUCCESS;
}

} // namespace

Status GraphPartition::RunOnFunction(Function& function)
{
    if (CheckContract(function) != SUCCESS) {
        return FAILED;
    }
    const std::string partitionMode = function.paramConfigs_.sgPartitionAlgorithm;

    if (partitionMode == "Iso") {
        return RunIsoPartition(function);
    } else if (partitionMode == "OspSarkar" || partitionMode == "OspBsp") {
        return RunOspPartition(function, partitionMode);
    } else {
        APASS_LOG_ERROR_F(Elements::Operation, "Invalid partition mode: %s, expected one of Iso, OspSarkar or OspBsp.",
                          partitionMode.c_str());
        return FAILED;
    }
}

Status GraphPartition::PreCheck(Function& function)
{
    GraphPartitionChecker checker;
    return checker.DoPreCheck(function);
}

Status GraphPartition::PostCheck(Function& function)
{
    GraphPartitionChecker checker;
    return checker.DoPostCheck(function);
}

} // namespace npu::tile_fwk
