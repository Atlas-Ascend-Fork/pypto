# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Matrix multiplication builders and operand validation."""

from __future__ import annotations

from typing import Any

from pypto.pypto_impl import NpuArch
from pypto.pypto_impl import ir as _ir_core
from pypto.pypto_impl.ir import (
    AccPhase,
    Call,
    ConstInt,
    DataType,
    Expr,
    MemorySpace,
    Span,
)
from pypto.pypto_impl.ir import TileType as _IRTileType  # IR-level TileType (C++ binding);
from pypto_pro.ir._utils import (
    _const_int_values,
    _get_span_or_capture,
    _normalize_expr,
    _span,
    require_const_bool,
    require_enum,
    unwrap_type,
)

from ..._errors import (
    InvalidArgument,
    InvalidOperation,
    InvalidShape,
    InvalidType,
    InvalidVal,
)
from . import matmul_epilogue_ops as _epilogue
from ._op_registry import op_impl
from .tile_ops import _frontend_dtype_name

_3510_MATMUL_DTYPE_COMBOS = (
    # INT8
    (DataType.INT8, DataType.INT8, DataType.INT32),

    # FP16 / BF16 / FP32
    (DataType.FP16, DataType.FP16, DataType.FP32),
    (DataType.BF16, DataType.BF16, DataType.FP32),
    (DataType.FP32, DataType.FP32, DataType.FP32),

    # FP8
    (DataType.FP8E4M3FN, DataType.FP8E4M3FN, DataType.FP32),
    (DataType.FP8E4M3FN, DataType.FP8E5M2, DataType.FP32),
    (DataType.FP8E5M2, DataType.FP8E4M3FN, DataType.FP32),
    (DataType.FP8E5M2, DataType.FP8E5M2, DataType.FP32),

    # HF8
    (DataType.HF8, DataType.HF8, DataType.FP32),
)


_9201_MATMUL_DTYPE_COMBOS = (
    *_3510_MATMUL_DTYPE_COMBOS,

    (DataType.FP16, DataType.INT8, DataType.FP32),
    (DataType.BF16, DataType.INT8, DataType.FP32),
    (DataType.FP16, DataType.FP8E4M3FN, DataType.FP32),
    (DataType.BF16, DataType.FP8E4M3FN, DataType.FP32),
)


_MATMUL_DTYPE_COMBOS = {
    NpuArch.DAV_3510: _3510_MATMUL_DTYPE_COMBOS,
    NpuArch.DAV_9201: _9201_MATMUL_DTYPE_COMBOS,
}


def _check_matmul_dtype(
    op_name: str,
    arch: NpuArch,
    dst: Expr,
    lhs: Expr,
    rhs: Expr,
    *,
    bias: Expr | None,
    acc: Expr | None,
    quant_pre: Expr | None,
) -> None:
    """Validate MATMUL dtype combinations for configured architectures."""
    supports_epilogue = _epilogue.supports_cube_epilogue(arch)
    combos = _epilogue.DTYPE_COMBOS if supports_epilogue else _MATMUL_DTYPE_COMBOS.get(arch)

    # 当前平台没有配置 MATMUL frontend dtype rules 时不做硬拦截。
    if combos is None:
        return

    lhs_dtype = getattr(lhs.type, "dtype", None)
    rhs_dtype = getattr(rhs.type, "dtype", None)
    dst_dtype = getattr(dst.type, "dtype", None)

    # 静态信息不足时避免误伤。
    if lhs_dtype is None or rhs_dtype is None or dst_dtype is None:
        return

    combo = (
        lhs_dtype,
        rhs_dtype,
        dst_dtype,
    )

    if combo not in combos:
        raise InvalidType(
            f"{op_name}: unsupported dtype combination "
            f"A={_frontend_dtype_name(lhs_dtype)}, "
            f"B={_frontend_dtype_name(rhs_dtype)}, "
            f"C={_frontend_dtype_name(dst_dtype)}; "
            "please check whether MATMUL supports the current A, B, and C dtypes."
        )

    if supports_epilogue:
        _epilogue.check_operand_dtypes(op_name, arch, dst, lhs_dtype, quant_pre=quant_pre, bias=bias, acc=acc)
        return

    if acc is not None:
        acc_dtype = getattr(acc.type, "dtype", None)
        if acc_dtype is not None and acc_dtype != dst_dtype:
            raise InvalidType(
                f"{op_name}: Acc dtype must match C dtype, "
                f"got Acc={_frontend_dtype_name(acc_dtype)}, "
                f"C={_frontend_dtype_name(dst_dtype)}."
            )

    if bias is not None:
        bias_dtype = getattr(bias.type, "dtype", None)
        if bias_dtype is not None and bias_dtype != dst_dtype:
            raise InvalidType(
                f"{op_name}: Bias dtype must match C dtype, "
                f"got Bias={_frontend_dtype_name(bias_dtype)}, "
                f"C={_frontend_dtype_name(dst_dtype)}."
            )


def _validate_acc_phase(op_name: str, phase: AccPhase | None) -> None:
    if phase is not None:
        require_enum(phase, AccPhase, subject=f"{op_name}: phase")


def _reject_sliced_l0_operands(parser: Any, op_name: str, *operands: tuple[str, Expr]) -> None:
    """Reject L0A/L0B sub-views: the matmul instruction has no stride parameter.

    A sub-view descriptor points at the parent + offset while keeping the parent
    shape, so matmul cannot describe the window. Slicing stays available for
    pl.move; matmul operands must be whole tiles.
    """
    subview_meta = getattr(parser, "subview_meta", None) or {}
    for operand_name, tile in operands:
        if tile in subview_meta:
            raise InvalidOperation(
                f"{op_name}: {operand_name} is a sub-view of an L0A/L0B tile, but the matmul "
                "instruction has no stride parameter, so a sliced operand cannot be described. "
                "Pass the whole L0 tile, or copy the block into a full L0 tile with pl.move first."
            )


def _check_tile_memory_space(
    op_name: str, operand_name: str, expr: Expr, expected: MemorySpace, expected_desc: str
) -> None:
    mem = getattr(getattr(getattr(expr, "type", None), "memref", None), "memory_space_", None)
    if mem is not None and mem != expected:
        raise InvalidOperation(f"{op_name}: {operand_name} must be in {expected_desc}, got {mem.name}")


def _check_matmul_operands(
    op_name: str,
    arch: NpuArch,
    dst: Expr,
    lhs: Expr,
    rhs: Expr,
    *,
    phase: AccPhase | None,
    quant_pre: Expr | None,
    bias: Expr | None = None,
    acc: Expr | None = None,
) -> None:
    _validate_acc_phase(op_name, phase)
    supports_epilogue = _epilogue.supports_cube_epilogue(arch)
    dst_space = _epilogue.MAT_SPACE if supports_epilogue else (MemorySpace.Acc, "L0C (Acc)")
    lhs_space = _epilogue.MAT_SPACE if supports_epilogue else (MemorySpace.Left, "L0A (Left)")
    _check_tile_memory_space(op_name, "dst_tile", dst, *dst_space)
    if acc is not None:
        _check_tile_memory_space(op_name, "acc_tile", acc, *dst_space)
    _check_tile_memory_space(op_name, "lhs_tile", lhs, *lhs_space)
    _check_tile_memory_space(op_name, "rhs_tile", rhs, MemorySpace.Right, "L0B (Right)")
    if supports_epilogue:
        _epilogue.check_matmul_contract(op_name, arch, dst, lhs, rhs, phase, acc)
    if bias is not None:
        _check_tile_memory_space(op_name, "bias_tile", bias, MemorySpace.Bias, "BiasTable (Bias)")
    _check_matmul_dtype(op_name, arch, dst, lhs, rhs, bias=bias, acc=acc, quant_pre=quant_pre)
    if acc is not None:
        if supports_epilogue:
            _epilogue.check_accumulator(arch, dst, acc, phase)
        elif not _ir_core.structural_equal(unwrap_type(dst.type), unwrap_type(acc.type), enable_auto_mapping=False):
            raise InvalidType("matmul_acc: acc_tile type must match dst_tile type")


def _ir_matmul(
    dst: Expr, lhs: Expr, rhs: Expr, bias: Expr | None = None, *,
    span: Span | None = None, phase: AccPhase | None = None, quant_pre: Expr | None = None,
) -> Expr:
    from pypto_pro.runtime.jit import get_current_arch

    actual_span = span or _span()
    arch = get_current_arch()
    quant_pre = _epilogue.normalize_quant_pre("matmul", arch, quant_pre)
    _check_matmul_operands("matmul", arch, dst, lhs, rhs, bias=bias, phase=phase, quant_pre=quant_pre)
    kwargs: dict[str, Any] = {}
    if phase is not None:
        kwargs["phase"] = phase
    # quant_pre 是宏指令的操作数（读取 FIX_QUANT_PRE），必须进 args_ 才能被依赖与生命周期分析看到。
    op_args: list[Expr] = [dst, lhs, rhs]
    if bias is not None:
        op_args.append(bias)
    if quant_pre is not None:
        op_args.append(quant_pre)
    return _ir_core.create_op_call("block.matmul", op_args, kwargs, actual_span)


@op_impl("matmul_acc")
def _ir_matmul_acc(
    self,
    dst: Expr,
    acc: Expr,
    lhs: Expr,
    rhs: Expr,
    *,
    span: Span | None = None,
    phase: AccPhase | None = None,
    quant_pre: Expr | None = None,
) -> Expr:
    from pypto_pro.runtime.jit import get_current_arch

    actual_span = span or _span()
    arch = get_current_arch()
    quant_pre = _epilogue.normalize_quant_pre("matmul_acc", arch, quant_pre)
    _reject_sliced_l0_operands(self, "matmul_acc", ("lhs_tile", lhs), ("rhs_tile", rhs))
    _check_matmul_operands("matmul_acc", arch, dst, lhs, rhs, acc=acc, phase=phase, quant_pre=quant_pre)
    kwargs: dict[str, Any] = {}
    if phase is not None:
        kwargs["phase"] = phase
    # quant_pre 是宏指令的操作数（读取 FIX_QUANT_PRE），必须进 args_ 才能被依赖与生命周期分析看到。
    op_args: list[Expr] = [dst, acc, lhs, rhs]
    if quant_pre is not None:
        op_args.append(quant_pre)
    return _ir_core.create_op_call("block.matmul_acc", op_args, kwargs, actual_span)


@op_impl("matmul")
def _build_matmul(
    self, dst_tile: Expr, lhs_tile: Expr, rhs_tile: Expr, bias_tile: Expr | None = None, /,
    *, phase: AccPhase | None = None, quant_pre: Expr | None = None, span: Span,
) -> Expr:
    _reject_sliced_l0_operands(
        self, "matmul", ("lhs_tile", lhs_tile), ("rhs_tile", rhs_tile),
    )
    return _ir_matmul(dst_tile, lhs_tile, rhs_tile, bias_tile, phase=phase, quant_pre=quant_pre, span=span)


_MX_GROUP_SIZE = 32
_MX_SCALE_ADDR_SHIFT = 4
_HIF4_SCALE_GROUP_SIZE = 64
_HIF4_SCALE_BYTES = 4

_3510_MX_INPUT_COMBOS = (
    (DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    (DataType.FP8E4M3FN, DataType.FP8E5M2),
    (DataType.FP8E5M2, DataType.FP8E4M3FN),
    (DataType.FP8E5M2, DataType.FP8E5M2),
    (DataType.FP4E2M1, DataType.FP4E2M1),
    (DataType.FP4E2M1, DataType.FP4E1M2),
    (DataType.FP4E1M2, DataType.FP4E2M1),
    (DataType.FP4E1M2, DataType.FP4E1M2),
)

_9201_MX_INPUT_COMBOS = (
    *_3510_MX_INPUT_COMBOS,
    (DataType.FP16, DataType.FP4E2M1),
    (DataType.BF16, DataType.FP4E2M1),
    (DataType.FP8E4M3FN, DataType.FP4E2M1),
    (DataType.FP8E4M3FN, DataType.HF4),
    (DataType.FP16, DataType.HF4),
    (DataType.BF16, DataType.HF4),
    (DataType.HF4, DataType.HF4),
)

_MX_INPUT_COMBOS = {
    NpuArch.DAV_3510: _3510_MX_INPUT_COMBOS,
    NpuArch.DAV_9201: _9201_MX_INPUT_COMBOS,
}


def _check_mx_scale_tile(
    op_name: str,
    scale: Expr | None,
    data: Expr,
    *,
    is_left: bool,
) -> None:
    """Validate an MX scale tile and its shape/address relationship to the paired data tile."""
    if is_left:
        scale_name, data_name, group_axis = "scale_a", "lhs_tile", 1
        expected_space, expected_desc = MemorySpace.ScaleLeft, "L0A (ScaleLeft)"
    else:
        scale_name, data_name, group_axis = "scale_b", "rhs_tile", 0
        expected_space, expected_desc = MemorySpace.ScaleRight, "L0B (ScaleRight)"

    if scale is None:
        raise InvalidArgument(f"{op_name}: {scale_name} is required")
    scale_type = getattr(scale, "type", None)
    if not isinstance(scale_type, _IRTileType):
        raise InvalidType(f"{op_name}: {scale_name} must be a Tile")
    _is_hif4 = getattr(getattr(data, "type", None), "dtype", None) == DataType.HF4
    _expected_scale_dtype = DataType.UINT8 if _is_hif4 else DataType.FP8E8M0
    _expected_scale_name = "UINT8" if _is_hif4 else "FP8E8M0"
    if scale_type.dtype != _expected_scale_dtype:
        raise InvalidType(f"{op_name}: {scale_name} must use {_expected_scale_name} dtype, got {scale_type.dtype}")
    _check_tile_memory_space(op_name, scale_name, scale, expected_space, expected_desc)

    data_type = data.type
    data_shape = _const_int_values(data_type.shape)
    scale_shape = _const_int_values(scale_type.shape)
    if data_shape is not None and scale_shape is not None:
        is_hif4 = data_type.dtype == DataType.HF4
        expected_shape = data_shape.copy()
        if is_hif4:
            expected_shape[group_axis] //= _HIF4_SCALE_GROUP_SIZE
            expected_shape[group_axis] *= _HIF4_SCALE_BYTES
        else:
            expected_shape[group_axis] //= _MX_GROUP_SIZE
        if scale_shape != expected_shape:
            groups = "HiF4 scale groups" if is_hif4 else "MX groups"
            raise InvalidType(
                f"{op_name}: {scale_name} shape must match {data_name} {groups}, "
                f"expected {expected_shape} for {data_name} shape {data_shape}, got {scale_shape}."
            )

    # 3510 mad_mx receives only the L0A/L0B data pointers and derives the
    # corresponding L0AMX/L0BMX address by shifting right four bits.  Skip
    # auto-allocated tiles or non-constant addresses, which cannot be proven here.
    data_memref = data_type.memref
    scale_memref = scale_type.memref
    if data_memref is None or scale_memref is None:
        return

    data_addr = data_memref.addr
    scale_addr = scale_memref.addr
    if not isinstance(data_addr, ConstInt) or not isinstance(scale_addr, ConstInt):
        return

    expected_scale_addr = data_addr.value >> _MX_SCALE_ADDR_SHIFT
    if scale_addr.value != expected_scale_addr:
        raise InvalidVal(
            f"{op_name}: {scale_name} address must equal {data_name} address >> {_MX_SCALE_ADDR_SHIFT}, "
            f"got {data_name}=0x{data_addr.value:X}, expected {scale_name}=0x{expected_scale_addr:X}, "
            f"actual {scale_name}=0x{scale_addr.value:X}."
        )


def _check_mx_operands(
    op_name: str,
    dst: Expr,
    lhs: Expr,
    rhs: Expr,
    scale_a: Expr,
    scale_b: Expr,
    acc: Expr | None = None,
    bias: Expr | None = None,
) -> None:
    """Run the common declared-type and shape checks for MX matmul variants."""
    _check_tile_memory_space(op_name, "dst_tile", dst, MemorySpace.Acc, "L0C (Acc)")
    _check_tile_memory_space(op_name, "lhs_tile", lhs, MemorySpace.Left, "L0A (Left)")
    _check_tile_memory_space(op_name, "rhs_tile", rhs, MemorySpace.Right, "L0B (Right)")
    if acc is not None:
        _check_tile_memory_space(op_name, "acc_tile", acc, MemorySpace.Acc, "L0C (Acc)")
    if bias is not None:
        _check_tile_memory_space(op_name, "bias_tile", bias, MemorySpace.Bias, "BiasTable (Bias)")

    from pypto_pro.runtime.jit import get_current_arch

    a_dtype, b_dtype, dst_dtype = lhs.type.dtype, rhs.type.dtype, dst.type.dtype
    valid_input_dtypes = (a_dtype, b_dtype) in _MX_INPUT_COMBOS.get(get_current_arch(), _3510_MX_INPUT_COMBOS)
    if not valid_input_dtypes or dst_dtype != DataType.FP32:
        raise InvalidType(
            f"{op_name}: (lhs,rhs) must be FP8/FP4 combo and dst FP32, "
            f"got ({a_dtype},{b_dtype},{dst_dtype})."
        )

    lhs_shape = _const_int_values(lhs.type.shape)
    rhs_shape = _const_int_values(rhs.type.shape)
    lhs_k = lhs_shape[1] if lhs_shape is not None else None
    rhs_k = rhs_shape[0] if rhs_shape is not None else None

    for name, k_value in (("lhs", lhs_k), ("rhs", rhs_k)):
        if k_value is not None and k_value % 64 != 0:
            raise InvalidShape(
                f"{op_name}: K dimension must be a multiple of 64 for MX matmul, got {name} K={k_value}."
            )

    if acc is not None:
        if acc.type.dtype != DataType.FP32:
            raise InvalidType(f"{op_name}: acc_tile must use FP32 dtype, got {acc.type.dtype}.")
        if not _ir_core.structural_equal(
            unwrap_type(dst.type), unwrap_type(acc.type), enable_auto_mapping=False
        ):
            raise InvalidType(f"{op_name}: acc_tile type must match dst_tile type")

    if bias is not None and bias.type.dtype != DataType.FP32:
        raise InvalidType(f"{op_name}: bias_tile must use FP32 dtype, got {bias.type.dtype}.")

    _check_mx_scale_tile(op_name, scale_a, lhs, is_left=True)
    _check_mx_scale_tile(op_name, scale_b, rhs, is_left=False)


def _ir_matmul_mx(
    dst: Expr, lhs: Expr, rhs: Expr, scale_a: Expr, scale_b: Expr,
    bias_tile: Expr | None = None, *, span: Span | None = None, phase: AccPhase | None = None
) -> Expr:
    actual_span = span or _span()
    _validate_acc_phase("matmul_mx", phase)
    _check_mx_operands("matmul_mx", dst, lhs, rhs, scale_a, scale_b, bias=bias_tile)
    kwargs: dict[str, Any] = {}
    if phase is not None:
        kwargs["phase"] = phase
    operands = [dst, lhs, rhs, scale_a, scale_b]
    if bias_tile is not None:
        operands.append(bias_tile)
    return _ir_core.create_op_call("block.matmul_mx", operands, kwargs, actual_span)


def _ir_matmul_mx_acc(
    dst: Expr, acc: Expr, lhs: Expr, rhs: Expr, scale_a: Expr, scale_b: Expr,
    *, span: Span | None = None, phase: AccPhase | None = None
) -> Expr:
    actual_span = span or _span()
    _validate_acc_phase("matmul_mx_acc", phase)
    _check_mx_operands("matmul_mx_acc", dst, lhs, rhs, scale_a, scale_b, acc)
    kwargs: dict[str, Any] = {}
    if phase is not None:
        kwargs["phase"] = phase
    return _ir_core.create_op_call(
        "block.matmul_mx_acc", [dst, acc, lhs, rhs, scale_a, scale_b], kwargs, actual_span
    )


@op_impl("matmul_mx")
def _build_matmul_mx(
    self, dst_tile: Expr, lhs_tile: Expr, rhs_tile: Expr, /, scale_a: Expr, scale_b: Expr,
    bias_tile: Expr | None = None, *, phase: AccPhase | None = None, span: Span,
) -> Expr:
    _reject_sliced_l0_operands(
        self, "matmul_mx", ("lhs_tile", lhs_tile), ("rhs_tile", rhs_tile),
    )
    result = _ir_matmul_mx(
        dst_tile, lhs_tile, rhs_tile, scale_a, scale_b, bias_tile, phase=phase, span=span,
    )
    self._check_mx_plane_slots("matmul_mx", (dst_tile, lhs_tile, rhs_tile, scale_a, scale_b))
    return result


@op_impl("matmul_mx_acc")
def _build_matmul_mx_acc(
    self, dst_tile: Expr, acc_tile: Expr, lhs_tile: Expr, rhs_tile: Expr, /, scale_a: Expr, scale_b: Expr,
    *, phase: AccPhase | None = None, span: Span,
) -> Expr:
    _reject_sliced_l0_operands(
        self, "matmul_mx_acc", ("lhs_tile", lhs_tile), ("rhs_tile", rhs_tile),
    )
    result = _ir_matmul_mx_acc(dst_tile, acc_tile, lhs_tile, rhs_tile, scale_a, scale_b, phase=phase, span=span)
    self._check_mx_plane_slots("matmul_mx_acc", (dst_tile, acc_tile, lhs_tile, rhs_tile, scale_a, scale_b))
    return result


def set_mm_layout_transform(*, enabled: bool, span: Span | None = None) -> Call:
    """Set matmul layout transform mode for fixpipe drain direction.

    When enabled, fixpipe drains L0C in N-direction (column-first) instead of
    M-direction (row-first). This allows cube and fixpipe to access L0C along
    orthogonal axes within the same slot, eliminating RAW hazards and enabling
    single-buffer L0C with K-accumulation.

    Args:
        enabled: True to enable N-direction drain, False to restore M-direction.
        span: Optional source span (auto-captured when omitted).

    Returns:
        Call expression for set_ctrl_spr.
    """
    actual_span = _get_span_or_capture(span)
    args = [_normalize_expr(value, actual_span) for value in (51, 51, int(enabled))]
    return _ir_core.create_op_call("set_ctrl_spr", args, {}, actual_span)


@op_impl("system.set_mm_layout_transform")
def _build_system_set_mm_layout_transform(self, *, enabled, span: Span):
    enabled = require_const_bool(enabled, subject="enabled")
    return set_mm_layout_transform(enabled=enabled, span=span)
