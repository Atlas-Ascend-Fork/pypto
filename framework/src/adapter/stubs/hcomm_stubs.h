/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hcomm_stubs.h
 * \brief
 */

#pragma once

#include "adapter/api/hcomm_define.h"
#include "adapter/api/hcomm_res_define.h"

namespace npu::tile_fwk {
HcommResult StubGetCommName(HcommHandle comm, char* commName);

HcommResult StubGetL0TopoTypeEx(const char* group, HCommTopo* topoType, uint32_t flag);

HcommResult StubGetCommHandleByGroup(const char* group, HcommHandle* commHandle);

HcommResult StubGetRootInfo(HcommRootInfo* rootInfo);

HcommResult StubCommInitRootInfo(uint32_t nRanks, const HcommRootInfo* rootInfo, uint32_t rank, HcommHandle* comm);

HcommResult StubCommDestroy(HcommHandle comm);

HcommResult StubAllocComResourceByTiling(HcommHandle comm, void* stream, void* Mc2Tiling, void** commContext);

HcommResult StubCommGetHandleWithName(const char* commName, HcommHandle* comm);

HcommResult StubCommMemReg(HcommHandle comm, const char* memTag, const CommMem* mem, HcclMemHandle* memHandle);

HcommResult StubGetRankId(HcommHandle comm, uint32_t* rank);

HcommResult StubGetRankSize(HcommHandle comm, uint32_t* rankSize);

HcommResult StubRankGraphGetLayers(HcommHandle comm, uint32_t** netLayers, uint32_t* netLayerNum);

HcommResult StubRankGraphGetLinks(HcommHandle comm, uint32_t netLayer, uint32_t srcRank, uint32_t dstRank,
                                  CommLink** links, uint32_t* linkNum);

HcommResult StubRankGraphGetRanksByLayer(HcommHandle comm, uint32_t netLayer, uint32_t** ranks, uint32_t* rankNum);

HcommResult StubRankGraphGetTopoTypeByLayer(HcommHandle comm, uint32_t netLayer, HCommTopo* topoType);

HcommResult StubChannelAcquire(HcommHandle comm, CommEngine engine, const HcclChannelDesc* channelDescs,
                               uint32_t channelNum, ChannelHandle* channels);

HcommResult StubHcclChannelConfigCreate(HcclChannelConfig* config);

HcommResult StubHcclChannelConfigDestroy(HcclChannelConfig config);

HcommResult StubHcclChannelConfigSetInt(HcclChannelConfig config, HcclChannelConfigType type, uint32_t value);

HcommResult StubHcclChannelConfigSetStr(HcclChannelConfig config, HcclChannelConfigType type, const char* value);

HcommResult StubHcclChannelAcquireWithConfig(HcommHandle comm, CommEngine engine, const HcclChannelDesc* channelDescs,
                                             uint32_t channelNum, HcclChannelConfig config, ChannelHandle* channels);

HcommResult StubChannelGetRemoteMems(HcommHandle comm, ChannelHandle channel, uint32_t* memNum, CommMem** remoteMems,
                                     char*** memTags);

HcommResult StubAllGather(void* sendBuf, void* recvBuf, uint64_t sendCount, HcommDataType dataType, HcommHandle comm,
                          void* stream);
} // namespace npu::tile_fwk
