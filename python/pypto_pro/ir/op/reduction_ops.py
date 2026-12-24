# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""IR construction helpers for reduction operations.

These functions accept IR ``Expr`` objects and return ``Call`` expressions.
Implementations registered via ``@op_impl`` receive parsed values from the
common frontend dispatcher.
"""

from __future__ import annotations

from pypto.pypto_impl import ir as _ir_core
from pypto.pypto_impl.ir import (
    DataType,
    Expr,
    Span,
)
from pypto_pro.ir._utils import (
    _is_int,
    _normalize_expr,
    _span,
    require_const_int,
    require_dtype_in,
    require_dtypes_match,
)

from ..._errors import (
    NotSupported,
)
from ._op_registry import op_impl


@op_impl("row_sum")
def _ir_row_sum(self, out: Expr, src: Expr, tmp: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(src.type, "dtype", None)
    require_dtype_in(dt, _ROW_SUM_DTYPES, subject="row_sum")
    require_dtypes_match([dt], getattr(out.type, "dtype", None), subject="row_sum")
    return _ir_core.create_op_call("block.row_sum", [out, src, tmp], {}, span or _span())


@op_impl("col_sum")
def _ir_col_sum(self, out: Expr, src: Expr, tmp: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(src.type, "dtype", None)
    require_dtype_in(dt, _COL_SUM_DTYPES, subject="col_sum")
    require_dtypes_match([dt], getattr(out.type, "dtype", None), subject="col_sum")
    return _ir_core.create_op_call("block.col_sum", [out, src, tmp], {}, span or _span())


# TROWARGMAX/TROWARGMIN (3510) 2-arg idx-only form: half/float source, 32-bit index.
_ARG_IDX32_DTYPES: tuple[DataType, ...] = (DataType.INT32, DataType.UINT32)
_ARG_SRC_DTYPES: tuple[DataType, ...] = (DataType.FP16, DataType.FP32)

# TROWPROD (3510): half/float/int16/int32; TCOLPROD adds uint16/uint32/bfloat16.
_ROW_PROD_DTYPES: tuple[DataType, ...] = (
    DataType.INT16, DataType.INT32, DataType.FP16, DataType.FP32,
)
_COL_PROD_DTYPES: tuple[DataType, ...] = (
    DataType.INT16, DataType.UINT16, DataType.INT32, DataType.UINT32,
    DataType.FP16, DataType.FP32, DataType.BF16,
)


# ---------------------------------------------------------------------------
# Builder helpers for merged interfaces
# ---------------------------------------------------------------------------


# Reduce input-dtype support per dim on Ascend 950PR/950DT, from the ISA
# instruction dtype lists (pto-isa docs/isa/TROWMAX_zh.md etc.). Row and col
# instructions differ: e.g. TROWMAX/TROWMIN have no bf16 while TCOLMAX/TCOLMIN
# do, and TROWSUM lacks int8/uint8/uint16/uint32/bf16 while TCOLSUM supports
# them. Checked against the reduce input (src) dtype; argmax/argmin have no ISA
# dtype list and are not gated here.
_ROW_SUM_DTYPES = (
    DataType.FP16,
    DataType.FP32,
    DataType.INT32,
    DataType.INT64,
    DataType.UINT64,
    DataType.INT16
)
_ROW_MAX_MIN_DTYPES = (
    DataType.FP16,
    DataType.FP32,
    DataType.INT32,
    DataType.INT64,
    DataType.UINT64,
    DataType.INT16,
    DataType.INT8,
    DataType.UINT8
)
_COL_MAX_MIN_DTYPES = (
    DataType.FP16,
    DataType.FP32,
    DataType.INT8,
    DataType.UINT8,
    DataType.INT16,
    DataType.UINT16,
    DataType.INT32,
    DataType.UINT32,
    DataType.INT64,
    DataType.UINT64,
    DataType.BF16,
)
_COL_SUM_DTYPES = (
    DataType.FP16,
    DataType.FP32,
    DataType.INT8,
    DataType.UINT8,
    DataType.INT16,
    DataType.UINT16,
    DataType.INT32,
    DataType.UINT32,
    DataType.INT64,
    DataType.UINT64,
    DataType.BF16,
)
_DIM_REDUCE_DTYPES: dict[str, tuple[tuple[DataType, ...], tuple[DataType, ...]]] = {
    "max": (_ROW_MAX_MIN_DTYPES, _COL_MAX_MIN_DTYPES),
    "min": (_ROW_MAX_MIN_DTYPES, _COL_MAX_MIN_DTYPES),
    "sum": (_ROW_SUM_DTYPES, _COL_SUM_DTYPES),
    "prod": (_ROW_PROD_DTYPES, _COL_PROD_DTYPES),
}


def _create_dim_op(
    args: list[Expr], *, row_op: str, col_op: str, dim: int | Expr = 0, span: Span | None = None, **kwargs
) -> Expr:
    """Dispatch to row-wise or col-wise IR op based on dim."""
    if _is_int(dim):
        dim = _normalize_expr(dim, span)
    dim = require_const_int(dim, subject="'dim'", lower_bound=0, upper_bound=1)
    op_name = col_op.removeprefix("col_")
    src_dtype = getattr(getattr(args[1], "type", None), "dtype", None)
    dtype_sets = _DIM_REDUCE_DTYPES.get(op_name)
    if dtype_sets is not None and src_dtype is not None:
        # Row/col ISA instructions have different dtype ranges (e.g. TROWMAX
        # lacks bf16 while TCOLMAX supports it); validate the reduce input
        # dtype against the per-dim ISA support on Ascend 950.
        allowed = dtype_sets[dim]
        if src_dtype not in allowed:
            allowed_names = ", ".join(str(d) for d in allowed)
            raise NotSupported(
                f"{op_name}: dim={dim} reduce does not support src dtype {src_dtype}, supported: {allowed_names}"
            )
    ir_name = row_op if dim == 0 else col_op
    return _ir_core.create_op_call(f"block.{ir_name}", args, kwargs, span)


@op_impl("sum")
def _ir_sum(self, out: Expr, src: Expr, tmp: Expr, *, span: Span | None = None, dim: int | Expr = 0) -> Expr:
    dt = getattr(src.type, "dtype", None)
    require_dtypes_match([dt], getattr(out.type, "dtype", None), subject="sum")
    return _create_dim_op([out, src, tmp], row_op="row_sum", col_op="col_sum", dim=dim, span=span)


@op_impl("prod")
def _ir_prod(self, out: Expr, src: Expr, tmp: Expr, *, span: Span | None = None, dim: int | Expr = 0) -> Expr:
    # TROWPROD and TCOLPROD admit different dtype sets on 3510; validate per dim
    # (TROWPROD: half/float/int16/int32; TCOLPROD adds uint16/uint32/bfloat16).
    dt = getattr(src.type, "dtype", None)
    require_dtypes_match([dt], getattr(out.type, "dtype", None), subject="prod")
    return _create_dim_op([out, src, tmp], row_op="row_prod", col_op="col_prod", dim=dim, span=span)


@op_impl("argmax")
def _ir_argmax(self, out: Expr, src: Expr, *, span: Span | None = None, dim: int | Expr = 0) -> Expr:
    # 3510 TROWARGMAX/TROWARGMIN (2-arg idx-only form): half/float source,
    # 32-bit index destination.
    require_dtype_in(getattr(src.type, "dtype", None), _ARG_SRC_DTYPES, subject="argmax")
    require_dtype_in(getattr(out.type, "dtype", None), _ARG_IDX32_DTYPES, subject="argmax")
    return _create_dim_op([out, src], row_op="row_argmax", col_op="col_argmax", dim=dim, span=span)


@op_impl("argmin")
def _ir_argmin(self, out: Expr, src: Expr, *, span: Span | None = None, dim: int | Expr = 0) -> Expr:
    # 3510 TROWARGMIN/TCOLARGMIN (2-arg idx-only form): half/float source,
    # 32-bit index destination.
    require_dtype_in(getattr(src.type, "dtype", None), _ARG_SRC_DTYPES, subject="argmin")
    require_dtype_in(getattr(out.type, "dtype", None), _ARG_IDX32_DTYPES, subject="argmin")
    return _create_dim_op([out, src], row_op="row_argmin", col_op="col_argmin", dim=dim, span=span)


# Fixed-axis spellings were previously handled by the block-op fallback.
@op_impl("row_max")
def _build_row_max(self, out: Expr, src: Expr, tmp: Expr, *, span: Span) -> Expr:
    return _ir_core.create_op_call("block.row_max", [out, src, tmp], {}, span)


@op_impl("row_min")
def _build_row_min(self, out: Expr, src: Expr, tmp: Expr, *, span: Span) -> Expr:
    return _ir_core.create_op_call("block.row_min", [out, src, tmp], {}, span)


@op_impl("col_max")
def _build_col_max(self, out: Expr, src: Expr, tmp: Expr, *, span: Span) -> Expr:
    return _ir_core.create_op_call("block.col_max", [out, src, tmp], {}, span)


@op_impl("col_min")
def _build_col_min(self, out: Expr, src: Expr, tmp: Expr, *, span: Span) -> Expr:
    return _ir_core.create_op_call("block.col_min", [out, src, tmp], {}, span)


@op_impl("row_prod")
def _build_row_prod(self, out: Expr, src: Expr, tmp: Expr, *, span: Span) -> Expr:
    return _ir_core.create_op_call("block.row_prod", [out, src, tmp], {}, span)


@op_impl("col_prod")
def _build_col_prod(self, out: Expr, src: Expr, tmp: Expr, *, span: Span) -> Expr:
    return _ir_core.create_op_call("block.col_prod", [out, src, tmp], {}, span)
