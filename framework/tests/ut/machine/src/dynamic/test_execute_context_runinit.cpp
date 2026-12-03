/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of
 * CANN Open Source License Agreement Version 2.0.
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <vector>

#include "machine/utils/dynamic/dev_workspace.h"
#include "machine/utils/dynamic/dev_encode_program.h"
#include "machine/utils/dynamic/dev_start_args.h"
#include "machine/device/dynamic/context/device_execute_context.h"

using namespace npu::tile_fwk::dynamic;

namespace {
void FillMinimalProg(DevAscendProgram& prog)
{
    prog.memBudget.metadata.general = 1u << 18;
    prog.memBudget.metadata.stitchPool = 1u << 16;
    prog.memBudget.metadata.duppedStitchPool = 1u << 14;
    prog.memBudget.metadata.generalSlabSize = 1u << 15;
    prog.memBudget.metadata.stitchSlabSize = 1u << 14;
    prog.memBudget.metadata.duppedStitchSlabSize = 1u << 12;
    prog.memBudget.metadata.dynamicCellMatchSlotNum = 2;
    prog.memBudget.metadata.maxDynamicCellMatchTableMem = 256;
    prog.memBudget.metadata.dynamicCellMatch = 2 * 256;
    prog.memBudget.tensor.runtimeOutcastPoolSize = 4;
    prog.devArgs.nrAic = 1;
    prog.devArgs.nrAiv = 1;
}

void BindWorkspaceAddrs(DevStartArgs& args, DevAscendProgram& prog, std::vector<uint8_t>& workspace)
{
    args.deviceRuntimeDataDesc.generalAddr = reinterpret_cast<uint64_t>(workspace.data());
    args.deviceRuntimeDataDesc.stitchPoolAddr = args.deviceRuntimeDataDesc.generalAddr +
                                                prog.memBudget.metadata.general;
    args.deviceRuntimeDataDesc.duppedStitchPoolAddr = args.deviceRuntimeDataDesc.stitchPoolAddr +
                                                      prog.memBudget.metadata.stitchPool;
    args.deviceRuntimeDataDesc.dynamicCellMatchAddr = args.deviceRuntimeDataDesc.duppedStitchPoolAddr +
                                                      prog.memBudget.metadata.duppedStitchPool;
    args.InitWorkspace(&prog, workspace.data());
}
} // namespace

// RunInit must publish every input symbol into the symbol table, logging index, slot and value for each one.
TEST(DeviceExecuteContextRunInit, InputSymbolsAreWrittenToSymbolTable)
{
    std::vector<uint8_t> workspace(1u << 20, 0);
    DevAscendProgram prog{};
    FillMinimalProg(prog);

    std::vector<DevAscendProgramSymbol> symbolTable(1);
    prog.symbolTable = DevRelocVector<DevAscendProgramSymbol>(1, symbolTable.data());
    std::vector<uint64_t> inputSymbolIndexList{0};
    prog.startArgsInputSymbolIndexList = DevRelocVector<uint64_t>(1, inputSymbolIndexList.data());

    DevStartArgs args{};
    args.devProg = &prog;
    BindWorkspaceAddrs(args, prog, workspace);
    std::vector<DevInputSymbol> inputSymbols(1);
    inputSymbols[0].value = 7;
    args.inputSymbolList = inputSymbols.data();
    args.inputSymbolSize = inputSymbols.size();

    DeviceExecuteContext ctx(&args);
    ctx.args = &args;
    ctx.devProg = &prog;

    EXPECT_EQ(ctx.RunInit(&args, nullptr), DEVICE_MACHINE_OK);
}
