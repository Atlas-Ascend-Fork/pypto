// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.
//
// Low-level data-movement helpers that must run inside __tf__ (raw MTE/FixPipe
// instructions such as load_cbuf_to_ca/cb). Add new special-case moves here,
// grouped by source -> destination path. Cube kernels include this header
// unconditionally (it must stay inside the arch guard); the templates only
// instantiate when used, so unused kernels pay nothing.
#ifndef PYPTO_DATAMOVE_DEFINED
#define PYPTO_DATAMOVE_DEFINED

#include <pto/pto-inst.hpp>

// L1 -> L0A: one instruction copies `count` blocks of `m_step` fractals each,
// with `src_stride` / `dst_stride` measured in 512B fractals.
template <typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void __pypto_strided_l1l0a(typename DstTileData::TileDType __out__ dst,
                                               typename SrcTileData::TileDType __in__ src, uint8_t m_step,
                                               uint8_t count, uint16_t src_stride, uint16_t dst_stride)
{
    using DataType = typename SrcTileData::DType;
    __ca__ DataType* dstAddr = (__ca__ DataType*)__cce_get_tile_ptr(dst);
    __cbuf__ DataType* srcAddr = (__cbuf__ DataType*)__cce_get_tile_ptr(src);
    load_cbuf_to_ca(dstAddr, srcAddr, 0, 0, m_step, count, src_stride, dst_stride, 0);
}

// L1 -> L0B: same batch form; `Transpose` selects the transposed load.
template <typename DstTileData, typename SrcTileData, bool Transpose = false>
__tf__ PTO_INTERNAL void __pypto_strided_l1l0b(typename DstTileData::TileDType __out__ dst,
                                               typename SrcTileData::TileDType __in__ src, uint8_t m_step,
                                               uint8_t count, uint16_t src_stride, uint16_t dst_stride)
{
    using DataType = typename SrcTileData::DType;
    __cb__ DataType* dstAddr = (__cb__ DataType*)__cce_get_tile_ptr(dst);
    __cbuf__ DataType* srcAddr = (__cbuf__ DataType*)__cce_get_tile_ptr(src);
    load_cbuf_to_cb(dstAddr, srcAddr, 0, 0, m_step, count, src_stride, dst_stride, Transpose);
}

#endif // PYPTO_DATAMOVE_DEFINED
