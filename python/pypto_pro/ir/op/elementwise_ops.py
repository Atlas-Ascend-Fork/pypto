# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""IR construction helpers for elementwise operations.

These functions accept IR ``Expr`` objects and return ``Call`` expressions.
Implementations registered via ``@op_impl`` receive parsed values from the
common frontend dispatcher.
"""

from __future__ import annotations

from pypto.pypto_impl import ir as _ir_core
from pypto.pypto_impl.ir import (
    AlgoMode,
    CmpMode,
    DataType,
    Expr,
    QuantMode,
    RoundMode,
    SaturateMode,
    Span,
)
from pypto.pypto_impl.ir import TileType as _IRTileType  # IR-level TileType (C++ binding);
from pypto_pro.ir._utils import (
    _const_int_value,
    _const_int_values,
    _is_int,
    _normalize_expr,
    _span,
    require_const_int,
    require_dtype_in,
    require_dtypes_match,
    require_int,
    require_scalar_with_dtype,
)

from ..._errors import (
    InvalidShape,
    InvalidType,
    InvalidVal,
    NotSupported,
)
from ._op_registry import op_impl
from .reduction_ops import _create_dim_op


def _ir_binary_cast(
    op_name: str,
    out: Expr,
    lhs: Expr,
    rhs: Expr,
    target_type: int | DataType,
    *,
    span: Span | None = None,
    mode: RoundMode = RoundMode.CAST_ROUND,
    satmode: SaturateMode | None = None,
) -> Expr:
    # The fused multiply is computed in the source domain: both sources must
    # share one dtype (the out dtype differs by design -- it is target_type).
    lhs_dt = getattr(lhs.type, "dtype", None)
    require_dtype_in(lhs_dt, _CAST_BINARY_SRC_DTYPES[op_name], subject=op_name)
    require_dtypes_match([getattr(rhs.type, "dtype", None)], lhs_dt, subject=op_name)
    out_dt = getattr(out.type, "dtype", None)
    if isinstance(target_type, DataType) and out_dt is not None and out_dt != target_type:
        raise InvalidType(
            f"{op_name}: out dtype {out_dt} does not match target_type {target_type}; "
            f"declare the out tile with the target dtype"
        )
    # Omitted satmode keeps the underlying TCVT path's own default saturation, the same
    # contract as pl.cast: the kwarg is only written when the caller asks for a mode.
    # The argument checker guarantees a SaturateMode member (ON/OFF) otherwise.
    if isinstance(getattr(satmode, "type", None), _ir_core.NoneType):
        satmode = None
    kwargs = {"target_type": target_type, "mode": mode}
    if satmode is not None:
        kwargs["satmode"] = satmode
    return _ir_core.create_op_call(
        f"block.{op_name}",
        [out, lhs, rhs],
        kwargs,
        span or _span(),
    )


def _ir_sel(out: Expr, mask: Expr, lhs: Expr, rhs: Expr, tmp: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _SEL_DTYPES, subject="sel")
    # AscendC SelectImpl enforces dst/src0/src1 to share one type via its
    # template; the byte-mask tile is intentionally not dtype-constrained.
    require_dtypes_match([getattr(lhs.type, "dtype", None), getattr(rhs.type, "dtype", None)], dt, subject="sel")
    return _ir_core.create_op_call("block.sel", [out, mask, lhs, rhs, tmp], {}, span or _span())


def _ir_sels(out: Expr, mask: Expr, src: Expr, tmp: Expr, scalar: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _SEL_DTYPES, subject="sels")
    require_dtypes_match([getattr(src.type, "dtype", None)], dt, subject="sels")
    require_scalar_with_dtype(scalar, dt, subject="pl.select scalar operand")
    actual_span = span or _span()
    return _ir_core.create_op_call("block.sels", [out, mask, src, tmp, scalar], {}, actual_span)


@op_impl("neg")
def _ir_neg(self, out: Expr, src: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _NEG_DTYPES, subject="neg")
    require_dtypes_match([getattr(src.type, "dtype", None)], dt, subject="neg")
    return _ir_core.create_op_call("block.neg", [out, src], {}, span or _span())


@op_impl("not_")
def _ir_not(self, out: Expr, src: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _BITWISE_DTYPES, subject="not")
    require_dtypes_match([getattr(src.type, "dtype", None)], dt, subject="not")
    return _ir_core.create_op_call("block.not", [out, src], {}, span or _span())


@op_impl("abs")
def _ir_abs(self, out: Expr, src: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _ABS_DTYPES, subject="abs")
    require_dtypes_match([getattr(src.type, "dtype", None)], dt, subject="abs")
    return _ir_core.create_op_call("block.abs", [out, src], {}, span or _span())


@op_impl("relu")
def _ir_relu(self, out: Expr, src: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _RELU_DTYPES, subject="relu")
    require_dtypes_match([getattr(src.type, "dtype", None)], dt, subject="relu")
    return _ir_core.create_op_call("block.relu", [out, src], {}, span or _span())


@op_impl("exp")
def _ir_exp(self, out: Expr, src: Expr, *, span: Span | None = None, algo: AlgoMode | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _FLOAT_UNARY_DTYPES, subject="exp")
    require_dtypes_match([getattr(src.type, "dtype", None)], dt, subject="exp")
    kwargs = {} if algo is None else {"algo": algo}
    return _ir_core.create_op_call("block.exp", [out, src], kwargs, span or _span())


@op_impl("log")
def _ir_log(self, out: Expr, src: Expr, *, span: Span | None = None, algo: AlgoMode | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _FLOAT_UNARY_DTYPES, subject="log")
    require_dtypes_match([getattr(src.type, "dtype", None)], dt, subject="log")
    kwargs = {} if algo is None else {"algo": algo}
    return _ir_core.create_op_call("block.log", [out, src], kwargs, span or _span())


@op_impl("sqrt")
def _ir_sqrt(self, out: Expr, src: Expr, *, span: Span | None = None, algo: AlgoMode | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _FLOAT_UNARY_DTYPES, subject="sqrt")
    require_dtypes_match([getattr(src.type, "dtype", None)], dt, subject="sqrt")
    kwargs = {} if algo is None else {"algo": algo}
    return _ir_core.create_op_call("block.sqrt", [out, src], kwargs, span or _span())


@op_impl("rsqrt")
def _ir_rsqrt(self, out: Expr, src: Expr, *, span: Span | None = None, algo: AlgoMode | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _FLOAT_UNARY_DTYPES, subject="rsqrt")
    require_dtypes_match([getattr(src.type, "dtype", None)], dt, subject="rsqrt")
    kwargs = {} if algo is None else {"algo": algo}
    return _ir_core.create_op_call("block.rsqrt", [out, src], kwargs, span or _span())


@op_impl("recip")
def _ir_recip(self, out: Expr, src: Expr, *, span: Span | None = None, algo: AlgoMode | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _RECIP_DTYPES, subject="recip")
    require_dtypes_match([getattr(src.type, "dtype", None)], dt, subject="recip")
    kwargs = {} if algo is None else {"algo": algo}
    return _ir_core.create_op_call("block.recip", [out, src], kwargs, span or _span())


@op_impl("axpy")
def _ir_axpy(self, out: Expr, src: Expr, alpha: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    src_dt = getattr(src.type, "dtype", None)
    require_dtype_in(dt, _AXPY_DTYPES, subject="axpy")
    require_dtype_in(src_dt, _AXPY_DTYPES, subject="axpy")
    if dt != src_dt:
        if not (dt == DataType.FP32 and src_dt == DataType.FP16):
            raise InvalidType(
                f"axpy: dtype mismatch between out ({dt}) and src ({src_dt}). "
                f"Supported: same type, or src=FP16 + out=FP32."
            )
    # TAXPY takes the multiplier in the src dtype (the half upconvert path keeps a half
    # scalar), so the scalar must be representable there -- checking it against the out
    # dtype lets an fp16-infinite multiplier such as 70000.0 through on the fp16->fp32 path.
    # A reachable src with no src dtype implies out has none either (the mismatch check
    # above rejects every other combination), so src_dt alone carries the scalar dtype.
    # A literal settles in the IR storage dtypes and is value-checked against that src
    # dtype, while a runtime multiplier carries a declared dtype that has to match it.
    actual_span = span or _span()
    require_scalar_with_dtype(alpha, src_dt, subject="pl.axpy multiplier")
    return _ir_core.create_op_call("block.axpy", [out, src, alpha], {}, actual_span)


@op_impl("add_relu")
def _ir_add_relu(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _RELU_DTYPES, subject="add_relu")
    require_dtypes_match([getattr(lhs.type, "dtype", None), getattr(rhs.type, "dtype", None)], dt, subject="add_relu")
    return _ir_core.create_op_call("block.add_relu", [out, lhs, rhs], {}, span or _span())


@op_impl("sub_relu")
def _ir_sub_relu(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _RELU_DTYPES, subject="sub_relu")
    require_dtypes_match([getattr(lhs.type, "dtype", None), getattr(rhs.type, "dtype", None)], dt, subject="sub_relu")
    return _ir_core.create_op_call("block.sub_relu", [out, lhs, rhs], {}, span or _span())


@op_impl("fused_mul_add")
def _ir_fused_mul_add(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    # TMADD semantics: out = lhs * out + rhs (out is an in-place operand).
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _FLOAT_UNARY_DTYPES, subject="fused_mul_add")
    require_dtypes_match(
        [getattr(lhs.type, "dtype", None), getattr(rhs.type, "dtype", None)],
        dt,
        subject="fused_mul_add",
    )
    return _ir_core.create_op_call("block.fused_mul_add", [out, lhs, rhs], {}, span or _span())


@op_impl("fused_mul_add_relu")
def _ir_fused_mul_add_relu(self, out: Expr, a: Expr, b: Expr, *, span: Span | None = None) -> Expr:
    # TMADD + ReLU fusion: out = relu(a * out + b).
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _FLOAT_UNARY_DTYPES, subject="fused_mul_add_relu")
    require_dtypes_match(
        [getattr(a.type, "dtype", None), getattr(b.type, "dtype", None)],
        dt,
        subject="fused_mul_add_relu",
    )
    return _ir_core.create_op_call("block.fused_mul_add_relu", [out, a, b], {}, span or _span())


@op_impl("mul_add_dst")
def _ir_mul_add_dst(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    # TMULA semantics: out = lhs * rhs + out (out is an in-place accumulator).
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _FLOAT_UNARY_DTYPES, subject="mul_add_dst")
    require_dtypes_match(
        [getattr(lhs.type, "dtype", None), getattr(rhs.type, "dtype", None)],
        dt,
        subject="mul_add_dst",
    )
    return _ir_core.create_op_call("block.mul_add_dst", [out, lhs, rhs], {}, span or _span())


@op_impl("xor")
def _ir_xor(self, out: Expr, lhs: Expr, rhs: Expr, tmp: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _BITWISE_DTYPES, subject="xor")
    if not isinstance(getattr(rhs, "type", None), _ir_core.TileType):
        from pypto_pro.language.parser.diagnostics import check_const_expr_fits_dtype

        require_dtypes_match([getattr(lhs.type, "dtype", None)], dt, subject="xor")
        check_const_expr_fits_dtype(rhs, dt, api="pl.xor")
        # TXORS carries a trailing unused tmp operand in the pto-isa signature.
        return _ir_core.create_op_call("block.xors", [out, lhs, rhs, tmp], {}, span or _span())
    require_dtypes_match([getattr(lhs.type, "dtype", None), getattr(rhs.type, "dtype", None)], dt, subject="xor")
    return _ir_core.create_op_call("block.xor", [out, lhs, rhs, tmp], {}, span or _span())


@op_impl("expands")
def _ir_expands(self, out: Expr, scalar: Expr, *, span: Span | None = None) -> Expr:
    from pypto_pro.language.parser.diagnostics import check_const_expr_fits_dtype

    out_dtype = getattr(out.type, "dtype", None)
    require_dtype_in(out_dtype, _EXPANDS_DTYPES, subject="expands")
    # The splat value lands in the out tile, so it has to be representable there. Without this the
    # scalar was only bounded by the IR storage band, which is far wider than a narrow tile dtype.
    check_const_expr_fits_dtype(scalar, out_dtype, api="pl.expands")
    return _ir_core.create_op_call("block.expands", [out, scalar], {}, span or _span())


# Per-op supported dtype sets (aligned with ISA static_assert constraints)
_BINARY_DTYPES: tuple[DataType, ...] = (
    DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16,
    DataType.INT32, DataType.UINT32, DataType.INT64, DataType.UINT64,
    DataType.FP16, DataType.FP32, DataType.BF16,
)
_MUL_DTYPES: tuple[DataType, ...] = tuple(
    d for d in _BINARY_DTYPES if d not in (DataType.INT8, DataType.UINT8)
)
# TPARTMUL (3510) has no 8-bit or 64-bit variants.
_PARTMUL_DTYPES: tuple[DataType, ...] = (
    DataType.INT16, DataType.UINT16, DataType.INT32, DataType.UINT32,
    DataType.FP16, DataType.FP32, DataType.BF16,
)
_DIV_DTYPES: tuple[DataType, ...] = tuple(
    d for d in _MUL_DTYPES if d != DataType.BF16
)
# Bitwise/shift ISA admits 64-bit integers: TAND/TOR/TXOR (and the *S scalar
# forms) are sizeof-based b8/b16/b32/b64, TSHL/TSHRS and TSHR/TSHRS pin
# int64/uint64 explicitly, TNOT covers u/i 8..64.
_BITWISE_DTYPES: tuple[DataType, ...] = (
    DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16,
    DataType.INT32, DataType.UINT32, DataType.INT64, DataType.UINT64,
)
_NEG_DTYPES: tuple[DataType, ...] = (
    DataType.INT16, DataType.UINT16, DataType.INT32, DataType.UINT32,
    DataType.INT64, DataType.UINT64, DataType.FP16, DataType.FP32, DataType.BF16,
)
_ABS_DTYPES: tuple[DataType, ...] = (
    DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64, DataType.FP16, DataType.FP32,
)
_RELU_DTYPES: tuple[DataType, ...] = (DataType.INT32, DataType.FP16, DataType.FP32)
_AXPY_DTYPES: tuple[DataType, ...] = (DataType.FP16, DataType.FP32)
_CMP_DTYPES: tuple[DataType, ...] = _BINARY_DTYPES
_EXPANDS_DTYPES: tuple[DataType, ...] = _BINARY_DTYPES
_SEL_DTYPES: tuple[DataType, ...] = _BINARY_DTYPES + (DataType.BOOL,)
# Row/col expand variants broadcast a per-row (per-col) vector over a tile.
# Row/col expand ISA admits the full binary set: TROWEXPAND/TCOLEXPAND are
# sizeof-based b8/b16/b32/b64 and the dedicated TROWEXPANDADD/MAX/MIN/MUL/
# SUB/DIV (plus TCOLEXPANDADD via TCOLEXPANDOP) pin int64/uint64 explicitly.
_ROW_EXPAND_DTYPES: tuple[DataType, ...] = _BINARY_DTYPES
# TROWEXPANDMUL/TCOLEXPANDMUL have no 8-bit variants; TROWEXPANDDIV/
# TCOLEXPANDDIV additionally have no bfloat16 variant.
_EXPAND_MUL_DTYPES: tuple[DataType, ...] = tuple(
    d for d in _ROW_EXPAND_DTYPES if d not in (DataType.INT8, DataType.UINT8)
)
_EXPAND_DIV_DTYPES: tuple[DataType, ...] = tuple(
    d for d in _EXPAND_MUL_DTYPES if d != DataType.BF16
)
# Unary float math (TEXP/TLOG/TSQRT/TRSQRT: half/float only).
_FLOAT_UNARY_DTYPES: tuple[DataType, ...] = (DataType.FP16, DataType.FP32)
# TRECIP delegates to TDIVS(dst, 1, src), which also admits integer 1/x.
_RECIP_DTYPES: tuple[DataType, ...] = (DataType.INT16, DataType.INT32, DataType.FP16, DataType.FP32)
# TREM/TREMS (3510): half/float/int16/uint16/int32/uint32/int64/uint64.
_REM_DTYPES: tuple[DataType, ...] = (
    DataType.INT16, DataType.UINT16, DataType.INT32, DataType.UINT32,
    DataType.INT64, DataType.UINT64, DataType.FP16, DataType.FP32,
)
# Fused binary+cast ops compute in the source domain before TCVT:
# add/sub_relu_cast run TRELU on the source (half/float/int32), mul_cast runs
# TMUL (no 8-bit).
_CAST_BINARY_SRC_DTYPES: dict[str, tuple[DataType, ...]] = {
    "add_relu_cast": _RELU_DTYPES,
    "sub_relu_cast": _RELU_DTYPES,
    "mul_cast": _MUL_DTYPES,
}


def _check_transpose_align(out: Expr, src: Expr, dt: DataType | None) -> None:
    """TTRANS (3510) statically asserts ``Cols * sizeof(T) % 32 == 0`` on both tiles.

    Both tiles are rank 2 by IR construction (TileType only supports rank-2
    shapes), so the two axes are simply rows and cols; static-only (dynamic
    shapes are skipped — never over-rejects).
    """
    if dt is None or dt.get_bit() % 8 != 0:
        return
    esz = dt.get_bit() // 8
    for expr in (src, out):
        tile_type = getattr(expr, "type", None)
        if not isinstance(tile_type, _ir_core.TileType):
            continue
        shape = _const_int_values(tile_type.shape)
        if shape is None:
            continue
        for axis in (0, 1):
            if (shape[axis] * esz) % 32 != 0:
                raise InvalidType(
                    f"transpose: dimension {axis} of the tile ({shape[axis]} x {esz}B = "
                    f"{shape[axis] * esz}B) is not 32-byte aligned; TTRANS requires "
                    f"Cols * sizeof(T) % 32 == 0 on both dst and src"
                )


@op_impl("transpose")
def _ir_transpose(self, out: Expr, src: Expr, *, span: Span | None = None) -> Expr:
    actual_span = span or _span()
    dt = getattr(out.type, "dtype", None)
    if dt is not None and dt.get_bit() not in (8, 16, 32):
        raise InvalidType(f"transpose: unsupported dtype {dt}, supported: b8/b16/b32", span=actual_span)
    src_dt = getattr(src.type, "dtype", None)
    # transpose.md requires out.dtype == src.dtype; a same-size pair (fp16/bf16) must not slip
    # through to a late backend compile error.
    if src_dt is not None and dt is not None and src_dt != dt:
        raise InvalidType(
            f"transpose: dtype mismatch between dst ({dt}) and src ({src_dt}); dtype must match src",
            span=actual_span,
        )
    # Tiles are rank 2 by IR construction (TileType only supports rank-2 shapes;
    # rejected when the tile is created — tile_ops.cpp), so a statically known
    # shape below is always [rows, cols]: no N-dim generalization is needed.
    _check_transpose_align(out, src, dt)
    # transpose.md: out.shape must be src.shape with the two axes swapped.
    out_shape = _const_int_values(out.type.shape) if isinstance(out.type, _IRTileType) else None
    src_shape = _const_int_values(src.type.shape) if isinstance(src.type, _IRTileType) else None
    if out_shape is not None and src_shape is not None:
        expected = [src_shape[1], src_shape[0]]
        if out_shape != expected:
            raise InvalidShape(
                f"transpose: out shape {out_shape} is not the transpose of src shape {src_shape} (shape mismatch)",
                span=actual_span,
            )
    # transpose.md: out must not be the same tile as src.
    return _ir_core.create_op_call(
        "block.transpose",
        [out, src],
        {},
        actual_span,
    )


# Supported (src, dst) dtype pairs for the tile-level cast, from
# docs/zh/api/pro_api/SIMD-API/tile_computation/type_conversion/cast.md
# (the supported-conversions table: pairs not listed there are unsupported). Checked
# before codegen so an unsupported pair fails at IR build, not in bisheng.
_CAST_SUPPORTED_PAIRS: frozenset[tuple[str, str]] = frozenset(
    (getattr(DataType, _src).to_string(), getattr(DataType, _dst).to_string())
    for _src, _dsts in {
        "FP32": ("FP32", "FP16", "BF16", "INT16", "INT32", "INT64", "FP8E4M3FN", "FP8E5M2", "HF8"),
        "FP16": ("FP32", "INT8", "UINT8", "INT16", "INT32", "HF8"),
        "BF16": ("FP32", "INT32", "FP16", "FP4E2M1", "FP4E1M2"),
        "FP4E2M1": ("BF16",),
        "FP4E1M2": ("BF16",),
        "UINT8": ("FP16", "UINT16"),
        "INT8": ("FP16", "INT16", "INT32"),
        "INT16": ("FP16", "FP32", "UINT32", "INT32", "UINT8"),
        "INT32": ("FP32", "INT64", "UINT8", "INT16", "UINT16"),
        "UINT32": ("UINT8", "UINT16", "INT16"),
        "INT64": ("FP32", "INT32"),
        "FP8E4M3FN": ("FP32",),
        "FP8E5M2": ("FP32",),
        "HF8": ("FP32",),
    }.items()
    for _dst in _dsts
)

# The f32 -> fp8 conversions round to nearest even in hardware: the CCE intrinsic rejects every
# other mode ("The 4th argument of this vcvt (f322e5m2) can only be: ROUND_R"), so pto-isa's
# cast32to8 family hard-codes ROUND_R. Reject the rest here rather than let the requested mode be
# dropped silently. CAST_NONE means "the path's default rule", which is RNE for float->float.
_CAST_RINT_ONLY_PAIRS: frozenset[tuple[str, str]] = frozenset(
    (DataType.FP32.to_string(), getattr(DataType, _dst).to_string()) for _dst in ("FP8E4M3FN", "FP8E5M2")
)
_CAST_RINT_ONLY_MODES: frozenset[RoundMode] = frozenset({RoundMode.CAST_NONE, RoundMode.CAST_RINT})


def _tile_valid_shape_ints(tile_type: "_IRTileType") -> list[int] | None:
    """Declared valid shape of a tile, when every dimension is a compile-time constant.

    Returns None when the valid shape is omitted, dynamic (-1) or only known at runtime (for
    example a tile narrowed later by ``pl.set_validshape``): the declared ``shape`` is only an
    upper bound, so comparing it would reject layouts the runtime valid shapes satisfy.
    """
    view = getattr(tile_type, "tile_view", None)
    valid = getattr(view, "valid_shape", None) if view is not None else None
    if not valid:
        return None
    ints = [_const_int_value(dim) for dim in valid]
    if any(dim is None or dim == -1 for dim in ints):
        return None  # dynamic (-1) or not statically known
    return ints


@op_impl("cast")
def _ir_cast(self,
    out: Expr,
    src: Expr,
    *,
    span: Span | None = None,
    mode: RoundMode | None = None,
    satmode: SaturateMode | None = None,
) -> Expr:
    actual_span = span or _span()
    # An omitted (or explicitly None) satmode means "keep the underlying TCVT path's
    # own default", so the kwarg is not written to the op at all. None may arrive as
    # the argument checker's NoneType placeholder, the same normalization mode uses.
    # The argument checker already guarantees a SaturateMode member (ON/OFF) otherwise.
    if isinstance(getattr(satmode, "type", None), _ir_core.NoneType):
        satmode = None
    if isinstance(getattr(mode, "type", None), _ir_core.NoneType):
        # An explicitly passed None arrives as the argument checker's NoneType placeholder
        # (the same normalization _prepare_scale/_build_reinterpret apply); it means the
        # same as omitting the kwarg, not a placeholder to forward to the op call.
        mode = None
    target_type = out.type.dtype
    src_dtype = getattr(src.type, "dtype", None)
    pair = None
    if src_dtype is not None:
        pair = (src_dtype.to_string(), target_type.to_string())
        if pair not in _CAST_SUPPORTED_PAIRS:
            raise NotSupported(
                f"cast: unsupported dtype conversion {src_dtype} -> {target_type}",
                hint="the source/target dtype combination is not in the supported set; "
                "see the cast API reference for the list of valid pairs.",
                span=actual_span,
            )
    if pair in _CAST_RINT_ONLY_PAIRS:
        # An unasked-for mode means this path's only real behaviour: round to nearest even.
        if mode is None:
            mode = RoundMode.CAST_RINT
        elif mode not in _CAST_RINT_ONLY_MODES:
            # Same contract as the vf.astype path's check for this conversion (INVALID_TYPE).
            raise InvalidType(
                f"cast: FP32 -> {target_type} only supports CAST_RINT/CAST_NONE, got {mode}",
                hint="this conversion rounds to nearest even in hardware, so "
                "CAST_FLOOR/CAST_CEIL/CAST_TRUNC/CAST_ROUND/CAST_ODD cannot be honoured -- "
                "use CAST_RINT or CAST_NONE.",
                span=actual_span,
            )
    elif mode is None:
        mode = RoundMode.CAST_ROUND
    # cast.md: src's valid region must cover the out.valid_shape conversion region. The check
    # only fires when both valid shapes are declared constants: an omitted or dynamic valid shape
    # (narrowed later by pl.set_validshape) has no static value to compare, and cast.md allows the
    # physical shapes of src and out to differ.
    out_shape = _tile_valid_shape_ints(out.type) if isinstance(out.type, _IRTileType) else None
    src_shape = _tile_valid_shape_ints(src.type) if isinstance(src.type, _IRTileType) else None
    if out_shape is not None and src_shape is not None and len(out_shape) == len(src_shape):
        if any(s < o for s, o in zip(src_shape, out_shape)):
            raise InvalidShape(
                f"cast: src valid shape {src_shape} does not cover out valid shape {out_shape}; "
                f"the src valid region must cover the out.valid_shape conversion region",
                span=actual_span,
            )

    kwargs = {"target_type": target_type, "mode": mode}
    if satmode is not None:
        kwargs["satmode"] = satmode
    return _ir_core.create_op_call("block.cast", [out, src], kwargs, actual_span)



@op_impl("add_relu_cast")
def _ir_add_relu_cast(self,
    out: Expr,
    lhs: Expr,
    rhs: Expr,
    target_type: int | DataType,
    *,
    span: Span | None = None,
    mode: RoundMode = RoundMode.CAST_ROUND,
    satmode: SaturateMode | None = None,
) -> Expr:
    return _ir_binary_cast("add_relu_cast", out, lhs, rhs, target_type, span=span, mode=mode, satmode=satmode)


@op_impl("sub_relu_cast")
def _ir_sub_relu_cast(self,
    out: Expr,
    lhs: Expr,
    rhs: Expr,
    target_type: int | DataType,
    *,
    span: Span | None = None,
    mode: RoundMode = RoundMode.CAST_ROUND,
    satmode: SaturateMode | None = None,
) -> Expr:
    return _ir_binary_cast("sub_relu_cast", out, lhs, rhs, target_type, span=span, mode=mode, satmode=satmode)


@op_impl("mul_cast")
def _ir_mul_cast(self,
    out: Expr,
    lhs: Expr,
    rhs: Expr,
    target_type: int | DataType,
    *,
    span: Span | None = None,
    mode: RoundMode = RoundMode.CAST_ROUND,
    satmode: SaturateMode | None = None,
) -> Expr:
    return _ir_binary_cast("mul_cast", out, lhs, rhs, target_type, span=span, mode=mode, satmode=satmode)


def _ir_cmp(out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None, cmp_mode: int | Expr = 0) -> Expr:
    dt = getattr(lhs.type, "dtype", None)
    require_dtype_in(dt, _CMP_DTYPES, subject="cmp")
    require_dtypes_match([getattr(rhs.type, "dtype", None)], dt, subject="cmp")
    if _is_int(cmp_mode):
        cmp_mode = _normalize_expr(cmp_mode, span)
    cmp_mode = require_const_int(cmp_mode, subject="cmp_mode")
    return _ir_core.create_op_call(
        "block.cmp",
        [out, lhs, rhs],
        {"cmp_mode": cmp_mode},
        span or _span(),
    )


def _ir_cmps(out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None, cmp_mode: int | Expr = 0) -> Expr:
    dt = getattr(lhs.type, "dtype", None)
    require_dtype_in(dt, _CMP_DTYPES, subject="cmps")
    # Constants follow the scalar type/range rules; runtime operands must match the lhs dtype.
    require_scalar_with_dtype(rhs, dt, subject="pl.cmps comparison operand")
    if _is_int(cmp_mode):
        cmp_mode = _normalize_expr(cmp_mode, span)
    cmp_mode = require_const_int(cmp_mode, subject="cmp_mode")
    return _ir_core.create_op_call(
        "block.cmps",
        [out, lhs, rhs],
        {"cmp_mode": cmp_mode},
        span or _span(),
    )


@op_impl("quant")
def _ir_quant(self,
    out: Expr,
    src: Expr,
    scale: Expr,
    *,
    span: Span | None = None,
    mode: QuantMode = QuantMode.SYM,
    offset: Expr | None = None,
) -> Expr:
    # 3510 TQUANT: INT8_SYM converts FP32→INT8, INT8_ASYM converts FP32→UINT8;
    # both consume FP32 scale/offset tiles.
    require_dtype_in(getattr(src.type, "dtype", None), (DataType.FP32,), subject="quant")
    require_dtype_in(getattr(scale.type, "dtype", None), (DataType.FP32,), subject="quant")
    if mode == QuantMode.SYM:
        require_dtype_in(getattr(out.type, "dtype", None), (DataType.INT8,), subject="quant")
    elif mode == QuantMode.ASYM:
        require_dtype_in(getattr(out.type, "dtype", None), (DataType.UINT8,), subject="quant")
        if offset is not None:
            require_dtype_in(getattr(offset.type, "dtype", None), (DataType.FP32,), subject="quant")
    ins = [out, src, scale]
    if mode == QuantMode.ASYM:
        if offset is None:
            raise InvalidVal("quant in 'asym' mode requires an offset argument")
        ins.append(offset)
    return _ir_core.create_op_call("block.quant", ins, {"mode": mode}, span or _span())


@op_impl("dequant")
def _ir_dequant(self, out: Expr, src: Expr, scale: Expr, offset: Expr, *, span: Span | None = None) -> Expr:
    # 3510 TDEQUANT: FP32 output from INT8/INT16 sources with FP32 scale/offset tiles.
    require_dtype_in(getattr(out.type, "dtype", None), (DataType.FP32,), subject="dequant")
    require_dtype_in(getattr(src.type, "dtype", None), (DataType.INT8, DataType.INT16), subject="dequant")
    require_dtype_in(getattr(scale.type, "dtype", None), (DataType.FP32,), subject="dequant")
    require_dtype_in(getattr(offset.type, "dtype", None), (DataType.FP32,), subject="dequant")
    return _ir_core.create_op_call("block.dequant", [out, src, scale, offset], {}, span or _span())

def _create_tile_scalar_op(
    out: Expr, lhs: Expr, rhs: Expr, *, tile_op: str, scalar_op: str, span: Span | None = None, **kwargs
) -> Expr:
    """Dispatch to tile-tile or tile-scalar IR op based on rhs type."""
    if isinstance(getattr(rhs, "type", None), _ir_core.TileType):
        target_op = f"block.{tile_op}"
    else:
        from pypto_pro.language.parser.diagnostics import check_const_expr_fits_dtype

        target_op = f"block.{scalar_op}"
        out_dtype = getattr(getattr(out, "type", None), "dtype", None)
        check_const_expr_fits_dtype(rhs, out_dtype, api=f"pl.{tile_op}")
    return _ir_core.create_op_call(target_op, [out, lhs, rhs], kwargs, span)


# ---------------------------------------------------------------------------
# Builders for binary ops (tile-tile / tile-scalar dispatch)
#   rhs is Tile   -> block.add / block.sub / ... / block.and
#   rhs is Scalar -> block.adds / block.subs / ... / block.ands
# ---------------------------------------------------------------------------
@op_impl("adds")
def _build_adds(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _ir_core.create_op_call("block.adds", [out, lhs, rhs], {}, span)


@op_impl("subs")
def _build_subs(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _ir_core.create_op_call("block.subs", [out, lhs, rhs], {}, span)


@op_impl("muls")
def _build_muls(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span) -> Expr:
    return _ir_core.create_op_call("block.muls", [out, lhs, rhs], {}, span)


@op_impl("add")
def _ir_add(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _BINARY_DTYPES, subject="add")
    # rhs consistency is only enforced for the tile-tile path; the
    # tile-scalar path keeps the fits-dtype contract in
    # _create_tile_scalar_op (mirrors the AscendC same-type template).
    rhs_type = getattr(rhs, "type", None)
    rhs_dt = getattr(rhs_type, "dtype", None) if isinstance(rhs_type, _ir_core.TileType) else None
    require_dtypes_match([getattr(lhs.type, "dtype", None), rhs_dt], dt, subject="add")
    return _create_tile_scalar_op(out, lhs, rhs, tile_op="add", scalar_op="adds", span=span)


@op_impl("sub")
def _ir_sub(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _BINARY_DTYPES, subject="sub")
    # rhs consistency is only enforced for the tile-tile path; the
    # tile-scalar path keeps the fits-dtype contract in
    # _create_tile_scalar_op (mirrors the AscendC same-type template).
    rhs_type = getattr(rhs, "type", None)
    rhs_dt = getattr(rhs_type, "dtype", None) if isinstance(rhs_type, _ir_core.TileType) else None
    require_dtypes_match([getattr(lhs.type, "dtype", None), rhs_dt], dt, subject="sub")
    return _create_tile_scalar_op(out, lhs, rhs, tile_op="sub", scalar_op="subs", span=span)


@op_impl("mul")
def _ir_mul(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _MUL_DTYPES, subject="mul")
    # rhs consistency is only enforced for the tile-tile path; the
    # tile-scalar path keeps the fits-dtype contract in
    # _create_tile_scalar_op (mirrors the AscendC same-type template).
    rhs_type = getattr(rhs, "type", None)
    rhs_dt = getattr(rhs_type, "dtype", None) if isinstance(rhs_type, _ir_core.TileType) else None
    require_dtypes_match([getattr(lhs.type, "dtype", None), rhs_dt], dt, subject="mul")
    return _create_tile_scalar_op(out, lhs, rhs, tile_op="mul", scalar_op="muls", span=span)


@op_impl("div")
def _ir_div(
    self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None, algo: AlgoMode | None = None
) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _DIV_DTYPES, subject="div")
    # rhs consistency is only enforced for the tile-tile path; the
    # tile-scalar path keeps the fits-dtype contract in
    # _create_tile_scalar_op (mirrors the AscendC same-type template).
    rhs_type = getattr(rhs, "type", None)
    rhs_dt = getattr(rhs_type, "dtype", None) if isinstance(rhs_type, _ir_core.TileType) else None
    require_dtypes_match([getattr(lhs.type, "dtype", None), rhs_dt], dt, subject="div")
    kwargs = {} if algo is None else {"algo": algo}
    return _create_tile_scalar_op(out, lhs, rhs, tile_op="div", scalar_op="divs", span=span, **kwargs)


@op_impl("rem")
def _ir_rem(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _REM_DTYPES, subject="rem")
    # rhs consistency is only enforced for the tile-tile path; the
    # tile-scalar path keeps the fits-dtype contract in
    # _create_tile_scalar_op (mirrors the AscendC same-type template).
    rhs_type = getattr(rhs, "type", None)
    rhs_dt = getattr(rhs_type, "dtype", None) if isinstance(rhs_type, _ir_core.TileType) else None
    require_dtypes_match([getattr(lhs.type, "dtype", None), rhs_dt], dt, subject="rem")
    return _create_tile_scalar_op(out, lhs, rhs, tile_op="rem", scalar_op="rems", span=span)


@op_impl("and_")
def _ir_and(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _BITWISE_DTYPES, subject="and")
    # rhs consistency is only enforced for the tile-tile path; the
    # tile-scalar path keeps the fits-dtype contract in
    # _create_tile_scalar_op (mirrors the AscendC same-type template).
    rhs_type = getattr(rhs, "type", None)
    rhs_dt = getattr(rhs_type, "dtype", None) if isinstance(rhs_type, _ir_core.TileType) else None
    require_dtypes_match([getattr(lhs.type, "dtype", None), rhs_dt], dt, subject="and")
    return _create_tile_scalar_op(out, lhs, rhs, tile_op="and", scalar_op="ands", span=span)


@op_impl("or_")
def _ir_or(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _BITWISE_DTYPES, subject="or")
    # rhs consistency is only enforced for the tile-tile path; the
    # tile-scalar path keeps the fits-dtype contract in
    # _create_tile_scalar_op (mirrors the AscendC same-type template).
    rhs_type = getattr(rhs, "type", None)
    rhs_dt = getattr(rhs_type, "dtype", None) if isinstance(rhs_type, _ir_core.TileType) else None
    require_dtypes_match([getattr(lhs.type, "dtype", None), rhs_dt], dt, subject="or")
    return _create_tile_scalar_op(out, lhs, rhs, tile_op="or", scalar_op="ors", span=span)


@op_impl("shl")
def _ir_shl(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _BITWISE_DTYPES, subject="shl")
    # rhs consistency is only enforced for the tile-tile path; the
    # tile-scalar path keeps the fits-dtype contract in
    # _create_tile_scalar_op (mirrors the AscendC same-type template).
    rhs_type = getattr(rhs, "type", None)
    rhs_dt = getattr(rhs_type, "dtype", None) if isinstance(rhs_type, _ir_core.TileType) else None
    require_dtypes_match([getattr(lhs.type, "dtype", None), rhs_dt], dt, subject="shl")
    # The shift amount is bounded by the lhs element width (shl API reference).
    # require_int validates the value only when rhs is a literal: a runtime
    # integer scalar passes unchecked, and the tile-tile rhs (data, not a
    # constant) is skipped by the tile guard.
    lhs_dtype = getattr(lhs.type, "dtype", None)
    if lhs_dtype is not None and not isinstance(rhs_type, _ir_core.TileType):
        bits = lhs_dtype.get_bit()
        require_int(rhs, subject="pl.shl shift amount", lower_bound=0, upper_bound=bits - 1)
    return _create_tile_scalar_op(out, lhs, rhs, tile_op="shl", scalar_op="shls", span=span)


@op_impl("shr")
def _ir_shr(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _BITWISE_DTYPES, subject="shr")
    # rhs consistency is only enforced for the tile-tile path; the
    # tile-scalar path keeps the fits-dtype contract in
    # _create_tile_scalar_op (mirrors the AscendC same-type template).
    rhs_type = getattr(rhs, "type", None)
    rhs_dt = getattr(rhs_type, "dtype", None) if isinstance(rhs_type, _ir_core.TileType) else None
    require_dtypes_match([getattr(lhs.type, "dtype", None), rhs_dt], dt, subject="shr")
    # The shift amount is bounded by the lhs element width (shr API reference).
    # require_int validates the value only when rhs is a literal: a runtime
    # integer scalar passes unchecked, and the tile-tile rhs (data, not a
    # constant) is skipped by the tile guard.
    lhs_dtype = getattr(lhs.type, "dtype", None)
    if lhs_dtype is not None and not isinstance(rhs_type, _ir_core.TileType):
        bits = lhs_dtype.get_bit()
        require_int(rhs, subject="pl.shr shift amount", lower_bound=0, upper_bound=bits - 1)
    return _create_tile_scalar_op(out, lhs, rhs, tile_op="shr", scalar_op="shrs", span=span)


# ---------------------------------------------------------------------------
# Builders for min/max (element-wise + reduce overload via dim kwarg)
# ---------------------------------------------------------------------------
@op_impl("minimum")
def _ir_minimum(self,
    out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None, dim: int | Expr | None = None,
) -> Expr:
    if isinstance(getattr(dim, "type", None), _ir_core.NoneType):
        dim = None
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _BINARY_DTYPES, subject="minimum")
    # Tile operands must share one dtype; scalars use the shared constant
    # compatibility and runtime dtype checks.
    rhs_type = getattr(rhs, "type", None)
    rhs_dt = getattr(rhs_type, "dtype", None) if isinstance(rhs_type, _ir_core.TileType) else None
    require_dtypes_match([getattr(lhs.type, "dtype", None), rhs_dt], dt, subject="minimum")
    if dim is not None:
        return _create_dim_op([out, lhs, rhs], row_op="row_min", col_op="col_min", dim=dim, span=span)
    if not isinstance(rhs_type, _ir_core.TileType):
        require_scalar_with_dtype(rhs, dt, subject="pl.minimum scalar operand")
    return _create_tile_scalar_op(out, lhs, rhs, tile_op="minimum", scalar_op="mins", span=span)


@op_impl("maximum")
def _ir_maximum(self,
    out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None, dim: int | Expr | None = None,
) -> Expr:
    if isinstance(getattr(dim, "type", None), _ir_core.NoneType):
        dim = None
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _BINARY_DTYPES, subject="maximum")
    # Tile operands must share one dtype; scalars use the shared constant
    # compatibility and runtime dtype checks.
    rhs_type = getattr(rhs, "type", None)
    rhs_dt = getattr(rhs_type, "dtype", None) if isinstance(rhs_type, _ir_core.TileType) else None
    require_dtypes_match([getattr(lhs.type, "dtype", None), rhs_dt], dt, subject="maximum")
    if dim is not None:
        return _create_dim_op([out, lhs, rhs], row_op="row_max", col_op="col_max", dim=dim, span=span)
    if not isinstance(rhs_type, _ir_core.TileType):
        require_scalar_with_dtype(rhs, dt, subject="pl.maximum scalar operand")
    return _create_tile_scalar_op(out, lhs, rhs, tile_op="maximum", scalar_op="maxs", span=span)


@op_impl("select")
def _ir_select(self, out: Expr, mask: Expr, lhs: Expr, rhs: Expr, tmp: Expr, *, span: Span | None = None) -> Expr:
    if isinstance(getattr(rhs, "type", None), _ir_core.TileType):
        return _ir_sel(out, mask, lhs, rhs, tmp, span=span)
    return _ir_sels(out, mask, lhs, tmp, rhs, span=span)


@op_impl("eq")
def _ir_eq(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    if isinstance(getattr(rhs, "type", None), _ir_core.TileType):
        return _ir_cmp(out, lhs, rhs, span=span, cmp_mode=CmpMode.EQ.value)
    return _ir_cmps(out, lhs, rhs, span=span, cmp_mode=CmpMode.EQ.value)


@op_impl("ne")
def _ir_ne(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    if isinstance(getattr(rhs, "type", None), _ir_core.TileType):
        return _ir_cmp(out, lhs, rhs, span=span, cmp_mode=CmpMode.NE.value)
    return _ir_cmps(out, lhs, rhs, span=span, cmp_mode=CmpMode.NE.value)


@op_impl("lt")
def _ir_lt(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    if isinstance(getattr(rhs, "type", None), _ir_core.TileType):
        return _ir_cmp(out, lhs, rhs, span=span, cmp_mode=CmpMode.LT.value)
    return _ir_cmps(out, lhs, rhs, span=span, cmp_mode=CmpMode.LT.value)


@op_impl("le")
def _ir_le(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    if isinstance(getattr(rhs, "type", None), _ir_core.TileType):
        return _ir_cmp(out, lhs, rhs, span=span, cmp_mode=CmpMode.LE.value)
    return _ir_cmps(out, lhs, rhs, span=span, cmp_mode=CmpMode.LE.value)


@op_impl("gt")
def _ir_gt(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    if isinstance(getattr(rhs, "type", None), _ir_core.TileType):
        return _ir_cmp(out, lhs, rhs, span=span, cmp_mode=CmpMode.GT.value)
    return _ir_cmps(out, lhs, rhs, span=span, cmp_mode=CmpMode.GT.value)


@op_impl("ge")
def _ir_ge(self, out: Expr, lhs: Expr, rhs: Expr, *, span: Span | None = None) -> Expr:
    if isinstance(getattr(rhs, "type", None), _ir_core.TileType):
        return _ir_cmp(out, lhs, rhs, span=span, cmp_mode=CmpMode.GE.value)
    return _ir_cmps(out, lhs, rhs, span=span, cmp_mode=CmpMode.GE.value)


@op_impl("row_expand_sub")
def _build_row_expand_sub(self, out: Expr, src: Expr, row_vec: Expr, *, span: Span) -> Expr:
    return _ir_core.create_op_call("block.row_expand_sub", [out, src, row_vec], {}, span)


@op_impl("row_expand_mul")
def _build_row_expand_mul(self, out: Expr, src: Expr, row_vec: Expr, *, span: Span) -> Expr:
    return _ir_core.create_op_call("block.row_expand_mul", [out, src, row_vec], {}, span)


@op_impl("row_expand_div")
def _build_row_expand_div(self, out: Expr, src: Expr, row_vec: Expr, *, span: Span) -> Expr:
    return _ir_core.create_op_call("block.row_expand_div", [out, src, row_vec], {}, span)


@op_impl("col_expand_sub")
def _build_col_expand_sub(self, out: Expr, src: Expr, col_vec: Expr, *, span: Span) -> Expr:
    return _ir_core.create_op_call("block.col_expand_sub", [out, src, col_vec], {}, span)


@op_impl("col_expand_mul")
def _build_col_expand_mul(self, out: Expr, src: Expr, col_vec: Expr, *, span: Span) -> Expr:
    return _ir_core.create_op_call("block.col_expand_mul", [out, src, col_vec], {}, span)


@op_impl("expand_max")
def _ir_expand_max(self, out: Expr, src: Expr, scalar: Expr, *, span: Span | None = None, dim: int | Expr = 0) -> Expr:
    dt = getattr(src.type, "dtype", None)
    require_dtype_in(dt, _ROW_EXPAND_DTYPES, subject="expand_max")
    require_dtypes_match(
        [getattr(out.type, "dtype", None), getattr(scalar.type, "dtype", None)], dt, subject="expand_max"
    )
    return _create_dim_op([out, src, scalar], row_op="row_expand_max", col_op="col_expand_max", dim=dim, span=span)


@op_impl("expand_min")
def _ir_expand_min(self, out: Expr, src: Expr, scalar: Expr, *, span: Span | None = None, dim: int | Expr = 0) -> Expr:
    dt = getattr(src.type, "dtype", None)
    require_dtype_in(dt, _ROW_EXPAND_DTYPES, subject="expand_min")
    require_dtypes_match(
        [getattr(out.type, "dtype", None), getattr(scalar.type, "dtype", None)], dt, subject="expand_min"
    )
    return _create_dim_op([out, src, scalar], row_op="row_expand_min", col_op="col_expand_min", dim=dim, span=span)


@op_impl("expand_mul")
def _ir_expand_mul(self, out: Expr, src: Expr, scalar: Expr, *, span: Span | None = None, dim: int | Expr = 0) -> Expr:
    dt = getattr(src.type, "dtype", None)
    require_dtype_in(dt, _EXPAND_MUL_DTYPES, subject="expand_mul")
    require_dtypes_match(
        [getattr(out.type, "dtype", None), getattr(scalar.type, "dtype", None)], dt, subject="expand_mul"
    )
    return _create_dim_op([out, src, scalar], row_op="row_expand_mul", col_op="col_expand_mul", dim=dim, span=span)


@op_impl("expand_sub")
def _ir_expand_sub(self, out: Expr, src: Expr, scalar: Expr, *, span: Span | None = None, dim: int | Expr = 0) -> Expr:
    dt = getattr(src.type, "dtype", None)
    require_dtype_in(dt, _ROW_EXPAND_DTYPES, subject="expand_sub")
    require_dtypes_match(
        [getattr(out.type, "dtype", None), getattr(scalar.type, "dtype", None)], dt, subject="expand_sub"
    )
    return _create_dim_op([out, src, scalar], row_op="row_expand_sub", col_op="col_expand_sub", dim=dim, span=span)


@op_impl("expand_div")
def _ir_expand_div(
    self,
    out: Expr,
    src: Expr,
    scalar: Expr,
    *,
    span: Span | None = None,
    dim: int | Expr = 0,
    algo: AlgoMode | None = None,
) -> Expr:
    dt = getattr(src.type, "dtype", None)
    require_dtype_in(dt, _EXPAND_DIV_DTYPES, subject="expand_div")
    require_dtypes_match(
        [getattr(out.type, "dtype", None), getattr(scalar.type, "dtype", None)], dt, subject="expand_div"
    )
    kwargs = {} if algo is None else {"algo": algo}
    return _create_dim_op(
        [out, src, scalar], row_op="row_expand_div", col_op="col_expand_div", dim=dim, span=span, **kwargs
    )


@op_impl("expand_add")
def _ir_expand_add(self, out: Expr, src: Expr, scalar: Expr, *, span: Span | None = None, dim: int | Expr = 0) -> Expr:
    dt = getattr(src.type, "dtype", None)
    require_dtype_in(dt, _ROW_EXPAND_DTYPES, subject="expand_add")
    require_dtypes_match(
        [getattr(out.type, "dtype", None), getattr(scalar.type, "dtype", None)], dt, subject="expand_add"
    )
    return _create_dim_op([out, src, scalar], row_op="row_expand_add", col_op="col_expand_add", dim=dim, span=span)


@op_impl("expand_expdif")
def _ir_expand_expdif(
    self, out: Expr, src: Expr, scalar: Expr, *, span: Span | None = None, dim: int | Expr = 0,
) -> Expr:
    # TROWEXPANDEXPDIF/TCOLEXPANDEXPDIF only provide half/float variants.
    dt = getattr(src.type, "dtype", None)
    require_dtype_in(dt, _FLOAT_UNARY_DTYPES, subject="expand_expdif")
    require_dtypes_match(
        [getattr(out.type, "dtype", None), getattr(scalar.type, "dtype", None)], dt, subject="expand_expdif"
    )
    return _create_dim_op(
        [out, src, scalar], row_op="row_expand_expdif", col_op="col_expand_expdif", dim=dim, span=span
    )


# ---------------------------------------------------------------------------
# Partial merge / gather / scatter / sort / histogram ops
# (validation mirrors the pto-isa 3510 TxxxCheck functions)
# ---------------------------------------------------------------------------
@op_impl("partadd")
def _ir_partadd(self, out: Expr, src0: Expr, src1: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _BINARY_DTYPES, subject="partadd")
    require_dtypes_match([getattr(src0.type, "dtype", None), getattr(src1.type, "dtype", None)], dt, subject="partadd")
    return _ir_core.create_op_call("block.partadd", [out, src0, src1], {}, span or _span())


@op_impl("partmax")
def _ir_partmax(self, out: Expr, src0: Expr, src1: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _BINARY_DTYPES, subject="partmax")
    require_dtypes_match([getattr(src0.type, "dtype", None), getattr(src1.type, "dtype", None)], dt, subject="partmax")
    return _ir_core.create_op_call("block.partmax", [out, src0, src1], {}, span or _span())


@op_impl("partmin")
def _ir_partmin(self, out: Expr, src0: Expr, src1: Expr, *, span: Span | None = None) -> Expr:
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _BINARY_DTYPES, subject="partmin")
    require_dtypes_match([getattr(src0.type, "dtype", None), getattr(src1.type, "dtype", None)], dt, subject="partmin")
    return _ir_core.create_op_call("block.partmin", [out, src0, src1], {}, span or _span())


@op_impl("partmul")
def _ir_partmul(self, out: Expr, src0: Expr, src1: Expr, *, span: Span | None = None) -> Expr:
    # TPARTMUL (3510) has no 8-bit or 64-bit variants.
    dt = getattr(out.type, "dtype", None)
    require_dtype_in(dt, _PARTMUL_DTYPES, subject="partmul")
    require_dtypes_match([getattr(src0.type, "dtype", None), getattr(src1.type, "dtype", None)], dt, subject="partmul")
    return _ir_core.create_op_call("block.partmul", [out, src0, src1], {}, span or _span())
