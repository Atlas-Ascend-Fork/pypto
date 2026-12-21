# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""IR construction helpers for vector indexing, sorting, and histogram operations.

These functions accept IR ``Expr`` objects and return ``Call`` expressions.
Implementations registered via ``@op_impl`` receive parsed values from the
common frontend dispatcher.
"""

from __future__ import annotations

from pypto.pypto_impl import ir as _ir_core
from pypto.pypto_impl.ir import (
    DataType,
    Expr,
    Layout,
    Span,
)
from pypto_pro.ir._utils import (
    _span,
    require_const_bool,
    require_const_int,
    require_dtype_in,
    require_dtypes_match,
)

from ..._errors import (
    InvalidArgument,
    InvalidFormat,
    InvalidType,
    InvalidVal,
    OutOfRange,
)
from ._op_registry import op_impl
from .tile_ops import _operand_layout

# TGATHER/TSCATTER index tiles are 16/32-bit integers.
_GATHER_IDX_DTYPES: tuple[DataType, ...] = (
    DataType.INT16, DataType.UINT16, DataType.INT32, DataType.UINT32,
)
# TGATHER compare counters and TGATHERB byte offsets are 32-bit integers.
_GATHER_INT32_DTYPES: tuple[DataType, ...] = (DataType.INT32, DataType.UINT32)
# TGATHER source types declared by pto-isa (index and pattern paths).
# HF8 is included per the ISA contract; some bisheng versions still lack the
# __hif8 intrinsic overloads, which is tracked as a toolchain issue. FP4 has
# no TGATHER support at all.
_GATHER_SRC_DTYPES: tuple[DataType, ...] = (
    DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16,
    DataType.INT32, DataType.UINT32, DataType.INT64, DataType.UINT64,
    DataType.FP16, DataType.BF16, DataType.FP32,
    DataType.FP8E4M3FN, DataType.FP8E5M2, DataType.HF8,
)
# TGATHER compare path source types: no 64-bit, bfloat16 or fp8 overloads.
_GATHER_CMP_SRC_DTYPES: tuple[DataType, ...] = (
    DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16,
    DataType.INT32, DataType.UINT32, DataType.FP16, DataType.FP32,
)
# TMRGSORT/TSORT32 (3510) operate on half/float only.
_SORT_DTYPES: tuple[DataType, ...] = (DataType.FP16, DataType.FP32)
# THISTOGRAM (3510) counts 16/32-bit unsigned source elements into a u32 bin tile
# with a u8 filter index (mirrors the block.histogram IR registration).
_HISTOGRAM_SRC_DTYPES: tuple[DataType, ...] = (DataType.UINT16, DataType.UINT32)
_HISTOGRAM_IDX_DTYPES: tuple[DataType, ...] = (DataType.UINT8,)
_HISTOGRAM_DST_DTYPES: tuple[DataType, ...] = (DataType.UINT32,)
# TCI (3510) fills 16/32-bit integer tiles with arithmetic sequences.
_FILL_INDEX_DTYPES: tuple[DataType, ...] = (
    DataType.INT16, DataType.UINT16, DataType.INT32, DataType.UINT32,
)


@op_impl("gather")
def _ir_gather(
    self, out: Expr, src: Expr, indices_or_k_value: Expr, tmp_or_cdst: Expr | None = None,
    tmp: Expr | None = None, *, cmp_mode: Expr | None = None, offset: Expr | None = None,
    span: Span | None = None,
) -> Expr:
    # An omitted cmp_mode selects the index form, even though the public default is 0.
    kwargs = {}
    cmp_mode_value = None
    if cmp_mode is not None:
        cmp_mode_value = require_const_int(cmp_mode, subject="'cmp_mode'")
        if cmp_mode_value not in (0, 4):
            raise InvalidVal(f"'cmp_mode' must be 0 (EQ) or 4 (GT), got {cmp_mode_value}")
        kwargs["cmp_mode"] = cmp_mode_value
    if offset is not None:
        kwargs["offset"] = require_const_int(
            offset, subject="'offset'",
        )
    if cmp_mode is not None:
        # Compare form (TGATHER with CmpMode): 32-bit counter destination; src is
        # limited to the compare-path types, uint16 data has no GT path and the
        # k-value tile uses the src dtype or uint16/uint32.
        # IR args: [out, src, k_value, cdst, tmp]
        if tmp_or_cdst is None or tmp is None:
            raise InvalidVal("gather: compare form requires cdst and tmp tiles")
        require_dtype_in(getattr(out.type, "dtype", None), _GATHER_INT32_DTYPES, subject="gather")
        src_dt = getattr(src.type, "dtype", None)
        require_dtype_in(src_dt, _GATHER_CMP_SRC_DTYPES, subject="gather")
        if src_dt == DataType.UINT16 and cmp_mode_value == 4:
            raise InvalidType("gather: 16-bit unsigned data supports only cmp_mode=0 (EQ), got cmp_mode=4")
        k_dt = getattr(indices_or_k_value.type, "dtype", None)
        if k_dt is not None and k_dt != src_dt and k_dt not in (DataType.UINT16, DataType.UINT32):
            raise InvalidType(f"gather: k_value tile must use the src dtype or uint16/uint32, got {k_dt}")
        require_dtype_in(getattr(tmp_or_cdst.type, "dtype", None), _GATHER_INT32_DTYPES, subject="gather")
    else:
        # Index form (TGATHER CheckValid): dst/src share one of the TGATHER source
        # dtypes; index tiles are 16/32-bit integers, 64-bit data requires a
        # 32-bit index and 8-bit data requires a 16-bit index.
        # IR args: [out, src, indices] or [out, src, indices, tmp]
        if tmp is not None:
            raise InvalidVal("gather: index form does not accept the fifth tmp tile")
        if offset is not None:
            raise InvalidVal(
                "gather: 'offset' is only supported in the compare form (with cmp_mode); "
                "remove it in index form"
            )
        require_dtypes_match([getattr(out.type, "dtype", None)], getattr(src.type, "dtype", None), subject="gather")
        idx_dt = getattr(indices_or_k_value.type, "dtype", None)
        require_dtype_in(idx_dt, _GATHER_IDX_DTYPES, subject="gather")
        src_dt = getattr(src.type, "dtype", None)
        require_dtype_in(src_dt, _GATHER_SRC_DTYPES, subject="gather")
        if src_dt is not None and idx_dt is not None and src_dt.get_bit() == 64 and idx_dt.get_bit() != 32:
            raise InvalidType(f"gather: 64-bit data requires a 32-bit index tile, got {idx_dt}")
        if src_dt is not None and idx_dt is not None and src_dt.get_bit() == 8 and idx_dt.get_bit() != 16:
            raise InvalidType(f"gather: 8-bit data requires a 16-bit index tile, got {idx_dt}")
    ir_args = [out, src, indices_or_k_value]
    if tmp_or_cdst is not None:
        ir_args.append(tmp_or_cdst)
    if tmp is not None:
        ir_args.append(tmp)
    return _ir_core.create_op_call("block.gather", ir_args, kwargs, span or _span())


@op_impl("gatherb")
def _ir_gatherb(self, out: Expr, src: Expr, offsets: Expr, *, span: Span | None = None) -> Expr:
    # TGATHERB (3510): 1/2/4-byte destination elements, 32-bit byte-offset tiles.
    out_dt = getattr(out.type, "dtype", None)
    if out_dt is not None and out_dt.get_bit() not in (8, 16, 32):
        raise InvalidType(f"gatherb: unsupported out dtype {out_dt}, supported: b8/b16/b32")
    require_dtype_in(getattr(offsets.type, "dtype", None), _GATHER_INT32_DTYPES, subject="gatherb")
    return _ir_core.create_op_call("block.gatherb", [out, src, offsets], {}, span or _span())


@op_impl("gathermask")
def _ir_gathermask(
    self, out: Expr, src: Expr, *,
    pattern_mode: Expr, span: Span | None = None,
) -> Expr:
    pattern_mode = require_const_int(
        pattern_mode, subject="'pattern_mode'",
    )
    src_dt = getattr(src.type, "dtype", None)
    require_dtype_in(src_dt, _GATHER_SRC_DTYPES, subject="gathermask")
    require_dtypes_match([getattr(out.type, "dtype", None)], src_dt, subject="gathermask")
    return _ir_core.create_op_call(
        "block.gathermask", [out, src], {"pattern_mode": pattern_mode}, span or _span(),
    )


@op_impl("scatter")
def _ir_scatter(self, out: Expr, src: Expr, idx: Expr, *, span: Span | None = None) -> Expr:
    # TSCATTER (3510) index pairing: b8→b16, b16→b16, b32→b32, b64→b32.
    src_dt = getattr(src.type, "dtype", None)
    require_dtypes_match([getattr(out.type, "dtype", None)], src_dt, subject="scatter")
    idx_dt = getattr(idx.type, "dtype", None)
    require_dtype_in(idx_dt, _GATHER_IDX_DTYPES, subject="scatter")
    if src_dt is not None and idx_dt is not None:
        required_idx_bit = {8: 16, 16: 16, 32: 32, 64: 32}.get(src_dt.get_bit())
        if required_idx_bit is not None and idx_dt.get_bit() != required_idx_bit:
            raise InvalidType(
                f"scatter: {src_dt.get_bit()}-bit data requires a {required_idx_bit}-bit index tile, got {idx_dt}"
            )
    return _ir_core.create_op_call("block.scatter", [out, src, idx], {}, span or _span())


@op_impl("sort32")
def _ir_sort32(self, dst: Expr, src: Expr, idx: Expr, tmp: Expr | None = None, *, span: Span | None = None) -> Expr:
    # TSORT32 (3510): half/float values with uint32 indices.
    dt = getattr(src.type, "dtype", None)
    require_dtype_in(dt, _SORT_DTYPES, subject="sort32")
    require_dtypes_match([getattr(dst.type, "dtype", None)], dt, subject="sort32")
    require_dtype_in(getattr(idx.type, "dtype", None), (DataType.UINT32,), subject="sort32")
    args = [dst, src, idx] + ([tmp] if tmp is not None else [])
    return _ir_core.create_op_call("block.sort32", args, {}, span or _span())


def _check_mrgsort_block_len(dt: DataType | None, block_len: int, span: Span | None) -> None:
    """Validate block_len against TMRGSORT's fixed 8-byte record layout."""
    if dt is None or dt.get_bit() % 8 != 0:
        return
    # The ISA computes numStructures = blockLen * sizeof(dtype) >> 3, so the
    # block must contain a whole number of 8-byte structures.
    block_bytes = block_len * (dt.get_bit() // 8)
    if block_bytes % 8 != 0:
        raise InvalidArgument(
            f"mrgsort: block_len * sizeof({dt}) = {block_bytes} bytes is not a multiple of 8; "
            f"block_len={block_len} is invalid for this dtype "
            f"(FP16 requires a multiple of 4, FP32 a multiple of 2).",
            span=span or _span(),
        )
    records = block_bytes // 8
    if not 1 <= records <= 4095:
        raise OutOfRange(
            f"mrgsort: records per block = block_len * sizeof({dt}) / 8 = {records} "
            f"must be in [1, 4095], got block_len={block_len}.",
            span=span or _span(),
        )


@op_impl("mrgsort")
def _ir_mrgsort(
    self, dst: Expr, src: Expr, *,
    block_len: Expr, span: Span | None = None,
) -> Expr:
    block_len = require_const_int(
        block_len, subject="'block_len'",
    )
    # TMRGSORT (3510): half/float only.
    dt = getattr(src.type, "dtype", None)
    require_dtype_in(dt, _SORT_DTYPES, subject="mrgsort")
    require_dtypes_match([getattr(dst.type, "dtype", None)], dt, subject="mrgsort")
    _check_mrgsort_block_len(dt, block_len, span)
    return _ir_core.create_op_call("block.mrgsort", [dst, src], {"block_len": block_len}, span or _span())


@op_impl("mrgsort2")
def _ir_mrgsort2(
    self, src0: Expr, src1: Expr, dst: Expr, tmp: Expr, *args: Expr,
    exhausted: Expr | None = None, span: Span | None = None,
) -> Expr:
    # None marks omission so the default does not add a new IR attribute.
    kwargs = {}
    if exhausted is not None:
        kwargs["exhausted"] = require_const_bool(exhausted, subject="'exhausted'")
    # TMRGSORT (3510): half/float only. Reorder to the backend argument layout
    # [dst, src0, tmp, src1, ...] — the plain fall-through produced misordered
    # IR args that the CCE codegen read as (dst=src0, src0=src1, tmp=dst, src1=tmp).
    dt = getattr(src0.type, "dtype", None)
    require_dtype_in(dt, _SORT_DTYPES, subject="mrgsort2")
    require_dtypes_match(
        [
            getattr(src1.type, "dtype", None),
            getattr(dst.type, "dtype", None),
            *(getattr(arg.type, "dtype", None) for arg in args),
        ],
        dt,
        subject="mrgsort2",
    )
    return _ir_core.create_op_call("block.mrgsort2", [dst, src0, tmp, src1, *args], kwargs, span or _span())


def _check_histogram_layout(what: str, expr: Expr, expected: Layout) -> None:
    """Reject an explicitly wrong Tile layout for a histogram operand."""
    layout = _operand_layout(expr.type)
    if layout is not None and layout != expected:
        raise InvalidFormat(
            f"histogram: {what} must use layout {expected.name}, got {layout.name}"
        )


@op_impl("histogram")
def _ir_histogram(
    self, dst: Expr, src: Expr, idx: Expr, *, is_msb: Expr, span: Span | None = None,
) -> Expr:
    is_msb = require_const_bool(is_msb, subject="'is_msb'")
    # THISTOGRAM (3510): u16/u32 source, u8 filter index, u32 bin destination.
    src_dt = getattr(src.type, "dtype", None)
    require_dtype_in(src_dt, _HISTOGRAM_SRC_DTYPES, subject="histogram")
    require_dtype_in(getattr(idx.type, "dtype", None), _HISTOGRAM_IDX_DTYPES, subject="histogram")
    require_dtype_in(getattr(dst.type, "dtype", None), _HISTOGRAM_DST_DTYPES, subject="histogram")
    _check_histogram_layout("src", src, Layout.ND)
    _check_histogram_layout("dst", dst, Layout.ND)
    if not is_msb:
        if src_dt == DataType.UINT16:
            _check_histogram_layout("idx", idx, Layout.DN)
        elif src_dt == DataType.UINT32:
            _check_histogram_layout("idx", idx, Layout.ND)
    return _ir_core.create_op_call("block.histogram", [dst, src, idx], {"is_msb": is_msb}, span or _span())


@op_impl("fill_index")
def _ir_fill_index(self, out: Expr, start: Expr, *, span: Span | None = None) -> Expr:
    # TCI (3510): 16/32-bit integer tiles.
    require_dtype_in(getattr(out.type, "dtype", None), _FILL_INDEX_DTYPES, subject="fill_index")
    return _ir_core.create_op_call("block.fill_index", [out, start], {}, span or _span())
