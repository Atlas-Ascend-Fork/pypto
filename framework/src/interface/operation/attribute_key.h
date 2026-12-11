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
 * \file attribute_key.h
 * \brief Attribute key definitions used by Operation attribute APIs
 */

#pragma once

#include <string>

namespace npu::tile_fwk {
class OpAttributeKey {
public:
    static const std::string aicpuCall;
    static const std::string scalar;
    static const std::string vectorScalar;
    static const std::string dynScalar;
    static const std::string isGlobalInput;
    static const std::string seqNo;
    static const std::string color;
    static const std::string isCube;
    static const std::string blockPadding;
    static const std::string broadcastLastAxis;
    static const std::string tilePadding;
    static const std::string reshapePadding;
    static const std::string shapePadded;
    static const std::string needAlloc;
    static const std::string needCopy;
    static const std::string dontTouch;
    static const std::string tag;
    static const std::string distTilingInfo;
    static const std::string sameInOut;
    static const std::string expandDims;
    static const std::string inputCombineAxis;
    static const std::string outputCombineAxis;
    static const std::string inputCombineAxisDone;
    static const std::string outputCombineAxisDone;
    static const std::string inplaceIdx;
    static const std::string inplaceInfo;
    static const std::string partialDtypeMismatch;
    static const std::string cacheMode;
    static const std::string panzBlockSize;
    static const std::string requiresBoundaryCopy;
    static const std::string excludeBufferReuse;
    static const std::string bindTensor;
    static const std::string startOffset;
    static const std::string distOpAttr;
    static const std::string isDistCopyOut;
    static const std::string subBlockIdx;
    static const std::string accumulate;
    static const std::string indicesSize;
    static const std::string brcbIdx;
    static const std::string brcOperand;
    static const std::string topkAlgo;
    static const std::string quantFlag;
    static const std::string loopGroup;
    static const std::string loopAxes;
    static const std::string loopGroupStart;
    static const std::string loopGroupEnd;
    static const std::string dynloopGroup;
    static const std::string dynloopAxes;
    static const std::string dynloopGroupStart;
    static const std::string dynloopGroupEnd;
    static const std::string lastUse;
    static const std::string isUpper;
    static const std::string blockSize;
    static const std::string transMode;
    static const std::string workspaceBaseOffset;
    static const std::string copyInMode;
    static const std::string copyOutMode;
    static const std::string localCopyLocalMode;
    static const std::string copyIsNZ;
    static const std::string isGemv;
    // Presence keeps VIEW/ASSEMBLE as aliases instead of expanding them into SLICE/CONTRACT.
    static const std::string skipSliceContractExpand;
    static const std::string scaleValue;
    static const std::string rowPad;
    static const std::string ownerRank;
    static const std::string maxTileNum;
    static const std::string perRankDataShape;
    static const std::string perRankTileNum;
    static const std::string totalTileNum;
    static const std::string precisionType;
    static const std::string perm;
    static const std::string mxQuantMode;
    static const std::string mxQuantAxis;
    static const std::string mxQuantPerformanceMode;
    static const std::string hif4ScaleAlg;
    static const std::string hif4QuantAxis;
    static const std::string gmTensorParamIdxInCall;
    static const std::string staticValidShape;
    // HashOrder attribute keys
    static const std::string l1ReuseHashOrder;
    static const std::string l1ReuseSubgraphCount;
    static const std::string cubeMergeHashOrder;
    static const std::string cubeMergeSubgraphCount;
    static const std::string vecMergeHashOrder;
    static const std::string vecMergeSubgraphCount;
    static const std::string atomicAdd;
    static const std::string mxScaleLayout;
    static const std::string mxScalePadded;
    static const std::string splitMN; // for L0C->UB Dual Dst
    // HashOrder attribute keys for conv
    static const std::string postK;
    static const std::string postM;
    static const std::string postN;
    static const std::string filterH;
    static const std::string filterW;
    static const std::string strideH;
    static const std::string strideW;
    static const std::string skipH;
    static const std::string skipW;
    static const std::string dilationH;
    static const std::string dilationW;
    static const std::string paddingLeft;
    static const std::string paddingRight;
    static const std::string paddingTop;
    static const std::string paddingBottom;
    static const std::string symPaddingLeft;
    static const std::string symPaddingRight;
    static const std::string symPaddingTop;
    static const std::string symPaddingBottom;
    static const std::string padValue;
    static const std::string repeatStride;
    static const std::string repeatTime;
    static const std::string wStride;
    static const std::string srcGmConvValidShape;
    static const std::string l0cValidMN;
    static const std::string l0cTileShape; // L0C 搬出后落点侧这一片的静态形状
    static const std::string rmwMode;
    static const std::string transDataOffset;
    static const std::string isConv;
    static const std::string groupReshapeNoSplit;
    static const std::string hwk;
    static const std::string kL0Size;
    static const std::string nL0Size;
    static const std::string k0Idx;
    static const std::string n0Idx;
    static const std::string kL0TileSize;
    static const std::string writeConflict;
    static const std::string parallel;
    static const std::string unrollBranchId;
    static const std::string smallChannel;
};

const std::string CONV_GROUPS_ATTR = "op_attr_groups";
const std::string FAKE_TRANS_IN_FORMAT_ATTR = "op_attr_fake_trans_in_format";
const std::string FAKE_TRANS_OUT_FORMAT_ATTR = "op_attr_fake_trans_out_format";

class ConvOpAttributeKey {
public:
    static const std::string cin;
    static const std::string cout;
    static const std::string paddingLeft;
    static const std::string paddingTop;
    static const std::string paddingRight;
    static const std::string paddingBottom;
    static const std::string strideh;
    static const std::string stridew;
    static const std::string hposX;
    static const std::string hsteP;
    static const std::string wposX;
    static const std::string wstep;
    static const std::string hoffsetY;
    static const std::string woffsetY;
    static const std::string reluType;
    static const std::string reluAlpha;
    static const std::string clearFlag;
    static const std::string hasAccFlag;
    static const std::string hasEltFlag;
    static const std::string hasBiasFlag;
    static const std::string eltBrcbFlag;
    static const std::string fmapSrcNum;
    static const std::string eltMode;
    static const std::string fmapC0;
};

class FixpOpAttributeKey {
public:
    static const std::string hStart;
    static const std::string hEnd;
    static const std::string quantPreScalar;
    static const std::string quantPostScalar;
    static const std::string antiqScalar;
    static const std::string hasQuantPreVector;
    static const std::string hasQuantPostVector;
    static const std::string hasAntiqVector;
    static const std::string fbAddrSpace;
};

class PoolOpAttributeKey {
public:
    static const std::string poolh;
    static const std::string poolw;
};

class TensorAttributeKey {
public:
    static const std::string tensorAddr;
};

} // namespace npu::tile_fwk
