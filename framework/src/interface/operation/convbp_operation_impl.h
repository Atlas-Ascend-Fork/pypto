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
 * \file convbp_operation_impl.h
 * \brief
 */

#pragma once
#include <memory>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "interface/configs/config_manager.h"
#include "interface/operation/attribute.h"
#include "opcode.h"
#include "tilefwk/tensor.h"
#include "tilefwk/tile_shape.h"

namespace npu::tile_fwk {
class Function;
class Operation;
using LogicalTensorPtr = std::shared_ptr<LogicalTensor>;

namespace ConvBp {
constexpr const int NCL_N_IDX = 0;
constexpr const int NCL_C_IDX = 1;
constexpr const int NCL_L_IDX = 2;
constexpr const int NCHW_N_IDX = 0;
constexpr const int NCHW_C_IDX = 1;
constexpr const int NCHW_H_IDX = 2;
constexpr const int NCHW_W_IDX = 3;
constexpr const int NCDHW_N_IDX = 0;
constexpr const int NCDHW_C_IDX = 1;
constexpr const int NCDHW_D_IDX = 2;
constexpr const int NCDHW_H_IDX = 3;
constexpr const int NCDHW_W_IDX = 4;
constexpr const int NDC1HWC0_N_IDX = 0;
constexpr const int NDC1HWC0_D_IDX = 1;
constexpr const int NDC1HWC0_C1_IDX = 2;
constexpr const int NDC1HWC0_H_IDX = 3;
constexpr const int NDC1HWC0_W_IDX = 4;
constexpr const int NDC1HWC0_C0_IDX = 5;
constexpr const int NC1HWC0_N_IDX = 0;
constexpr const int NC1HWC0_C1_IDX = 1;
constexpr const int NC1HWC0_H_IDX = 2;
constexpr const int NC1HWC0_W_IDX = 3;
constexpr const int NC1HWC0_C0_IDX = 4;
constexpr const int INPUT_GRAD_OUTPUT_IDX = 0;
constexpr const int INPUT_WEIGHT_IDX = 1;
constexpr const int INPUT_INPUT_IDX = 1;
constexpr const int INPUT_BIAS_IDX = 2;
constexpr const int FILTER_GRAD_OUTPUT_IDX = 0;
constexpr const int FILTER_INPUT_IDX = 1;

const std::string OP_ATTR_PREFIX = "op_attr_";
const std::string CONV_PADDINGS_ATTR = OP_ATTR_PREFIX + "paddings";
const std::string CONV_DILATIONS_ATTR = OP_ATTR_PREFIX + "dilations";
const std::string CONV_STRIDES_ATTR = OP_ATTR_PREFIX + "strides";
const std::string CONV_ORI_GRAD_OUTPUT_SHAPE_ATTR = OP_ATTR_PREFIX + "ori_gradOutput_shape";
const std::string CONV_ORI_WEIGHT_SHAPE_ATTR = OP_ATTR_PREFIX + "ori_weight_shape";
const std::string CONV_ORI_INPUT_SHAPE_ATTR = OP_ATTR_PREFIX + "ori_input_shape";
const std::string CONV_ORI_RES_SHAPE_ATTR = OP_ATTR_PREFIX + "ori_res_shape";
const std::string CONV_BIAS_ATTR = OP_ATTR_PREFIX + "bias_flag";
const std::string CONV_3D_FLAG = OP_ATTR_PREFIX + "is_conv3d";
const std::vector<int64_t> CONV2D_ATTR_DEFAULT_LIST = {1, 1};
const std::vector<int64_t> CONV3D_ATTR_DEFAULT_LIST = {1, 1, 1};
const std::vector<int64_t> CONV2D_PAD_ATTR_DEFAULT_LIST = {0, 0, 0, 0};
const std::vector<int64_t> CONV3D_PAD_ATTR_DEFAULT_LIST = {0, 0, 0, 0, 0, 0};

class LoadStoreConvBpOpAttributeKey {
public:
    static const std::string copyInMode;
    static const std::string copyOutMode;
    static const std::string isGradOutput;
};

struct ConvBpAttrParam {
    std::vector<int64_t> paddings = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> strides = {1, 1, 1};
    std::vector<int64_t> dilations = {1, 1, 1};
    std::vector<int64_t> oriGradOutputShape = {0, 0, 0, 0};
    std::vector<int64_t> oriWeightShape = {0, 0, 0, 0};
    std::vector<int64_t> oriInputShape = {0, 0, 0, 0};
    std::vector<int64_t> oriResShape = {0, 0, 0, 0};
    std::vector<SymbolicScalar> dynValidResShape;
    int64_t groups = 0;
    bool isConv1D = false;
    bool isConv3D = false;
    int32_t oriDim = 1;
    bool hasBias = false;
    bool isInOutTensorNZ = false;

    ConvBpAttrParam() = default;

    ConvBpAttrParam(std::vector<int64_t> paddingsList, std::vector<int64_t> stridesList,
                    std::vector<int64_t> dilationsList, int64_t groupsValue)
    {
        paddings = paddingsList;
        strides = stridesList;
        dilations = dilationsList;
        groups = groupsValue;
    }
};

struct ConvBpGraphNodes {
    LogicalTensorPtr gradOutputTensorPtr = nullptr;
    LogicalTensorPtr weightTensorPtr = nullptr;
    LogicalTensorPtr inputTensorPtr = nullptr;
    LogicalTensorPtr cL0PartialSumPtr = nullptr;
    LogicalTensorPtr biasTensorPtr = nullptr;
    LogicalTensorPtr resTensorPtr = nullptr;
};

struct ConvBpFilterGraphNodes {
    LogicalTensorPtr gradOutputTensorPtr = nullptr;
    LogicalTensorPtr inputTensorPtr = nullptr;
    LogicalTensorPtr cL0PartialSumPtr = nullptr;
    LogicalTensorPtr resTensorPtr = nullptr;
};

struct ConvBpTileInfo {
    int64_t orgBatch = 0;
    int64_t orgCin = 0;
    int64_t orgCout = 0;
    int64_t orgDin = 0;
    int64_t orgDout = 0;
    int64_t orgBatchDout = 0;
    int64_t orgHin = 0;
    int64_t orgWin = 0;
    int64_t orgHinWin = 0;
    int64_t orgHout = 0;
    int64_t orgWout = 0;
    int64_t orgHoutWout = 0;
    int64_t orgKh = 0;
    int64_t orgKw = 0;
    int64_t orgKd = 0;
    int64_t expandHout = 0;
    int64_t expandWout = 0;
    int64_t bpPadUp = 0;
    int64_t bpPadDown = 0;
    int64_t bpPadLeft = 0;
    int64_t bpPadRight = 0;
    int64_t kPerGroup = 0;
    int64_t cinPerGroup = 0;
    int64_t cin1PerGroup = 0;
    int64_t coutPerGroup = 0;
    int64_t cout1PerGroup = 0;
    int64_t cin0 = 0;
    int64_t cout0 = 0;
    int64_t cin1KdKhKwCin0 = 0;

    int64_t mL1 = 0;
    int64_t kL1 = 0;
    int64_t nL1 = 0;
    int64_t mL0 = 0;
    int64_t kL0 = 0;
    int64_t nL0 = 0;
};

struct ConvBpIterInfo {
    int64_t groupOffset = 0;
    int64_t batchOffset = 0;
    int64_t dinOffset = 0;
    int64_t doutOffset = 0;
    int64_t batchDoutOffset = 0;
    int64_t dkOffset = 0;

    int64_t hinL1Offset = 0;
    int64_t winL1Offset = 0;
    int64_t houtL1Offset = 0;
    int64_t woutL1Offset = 0;
    int64_t mL1Offset = 0;
    int64_t nL1Offset = 0;
    int64_t kL1Offset = 0;

    int64_t houtL0Offset = 0;
    int64_t woutL0Offset = 0;
    int64_t mL0Offset = 0;
    int64_t nL0Offset = 0;
    int64_t kL0Offset = 0;

    int64_t hinL1Size = 0;
    int64_t winL1Size = 0;
    int64_t houtL1Size = 0;
    int64_t woutL1Size = 0;
    int64_t mL1Size = 0;
    int64_t nL1Size = 0;
    int64_t kL1Size = 0;
    int64_t mL0Size = 0;
    int64_t nL0Size = 0;
    int64_t kL0Size = 0;

    bool aL1UpadateFlag = false;
    bool bL1UpadateFlag = false;
    bool isFirstK = false;
    bool isLastK = false;
    // load3dv2 params
    int64_t repeatStride = 0;
    int64_t repeatTime = 1;
    int64_t wStride = 0;
};

void ConstructTileGraph(Function& function, const TileShape& tileShape, const std::vector<LogicalTensorPtr>& operandVec,
                        const LogicalTensorPtr& cTensorPtr, const Operation& op);

void ConstructDwTileGraph(Function& function, const TileShape& tileShape,
                          const std::vector<LogicalTensorPtr>& operandVec, const LogicalTensorPtr& cTensorPtr,
                          const Operation& op);

} // namespace ConvBp
} // namespace npu::tile_fwk
