# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Operand rules for Cube epilogue matmul and matmul_acc."""

from __future__ import annotations

from pypto.pypto_impl import NpuArch
from pypto.pypto_impl import ir as _ir_core
from pypto.pypto_impl.ir import AccPhase, DataType, Expr, MemorySpace
from pypto.pypto_impl.ir import TileType as _IRTileType
from pypto_pro.ir._utils import _const_int_values, unwrap_type

from ..._errors import InvalidArgument, InvalidOperation, InvalidShape, InvalidType, NotSupported
from .tile_ops import _ACC_FRACTAL, _DEFAULT_FRACTAL, _frontend_dtype_name

# Keep in sync with kCubeEpilogueArchs in tilefwk/platform.h.
_CUBE_EPILOGUE_ARCHS = frozenset({NpuArch.DAV_5101})

MAT_SPACE = (MemorySpace.Mat, "L1 (Mat)")
DTYPE_COMBOS = (
    # FP16 输入
    (DataType.FP16, DataType.FP16, DataType.FP16),
    (DataType.FP16, DataType.FP16, DataType.INT8),
    (DataType.FP16, DataType.FP16, DataType.INT32),
    # INT8 输入
    (DataType.INT8, DataType.INT8, DataType.FP16),
    (DataType.INT8, DataType.INT8, DataType.INT8),
    (DataType.INT8, DataType.INT8, DataType.INT32),
)

_MN_ALIGN = 16
_K_BYTE_ALIGN = 32
_QUANT_PRE_N_MAX = 256


def supports_cube_epilogue(arch: NpuArch) -> bool:
    return arch in _CUBE_EPILOGUE_ARCHS


def normalize_quant_pre(op_name: str, arch: NpuArch, quant_pre: Expr | None) -> Expr | None:
    """Validate the keyword on the current target before folding an explicit DSL None."""
    # An omitted keyword uses the Python default. Explicit None arrives as an IR expression.
    if quant_pre is None:
        return None
    if not supports_cube_epilogue(arch):
        targets = ", ".join(sorted(map(str, _CUBE_EPILOGUE_ARCHS)))
        raise NotSupported(
            f"{op_name}: quant_pre is only supported on {targets} (macro-instruction pre-quant), got '{arch}'"
        )
    if isinstance(getattr(quant_pre, "type", None), _ir_core.NoneType):
        return None
    return quant_pre


def _dtype_nbytes(dtype: DataType | None) -> int | None:
    get_bit = getattr(dtype, "get_bit", None)
    if not callable(get_bit):
        return None
    return max(1, (int(get_bit()) + 7) // 8)


def _tag_accumulator(tile: Expr) -> None:
    """INT32 partials in Mat need the same 1024-byte fractal for the macro write and AccFrom read.

    The default 512-byte Mat fractal would misalign the second block of 16 columns.
    """
    tile_type = getattr(tile, "type", None)
    if tile_type is None or getattr(tile_type, "dtype", None) != DataType.INT32:
        return
    hw = getattr(tile_type, "hardware_info", None)
    if hw is None:
        return
    from .memory_ops import _hw_attr

    if _hw_attr(hw, "fractal") in (None, _DEFAULT_FRACTAL):
        hw.fractal = _ACC_FRACTAL


def check_matmul_contract(
    op_name: str,
    arch: NpuArch,
    dst: Expr,
    lhs: Expr,
    rhs: Expr,
    phase: AccPhase | None,
    acc: Expr | None,
) -> None:
    """Tag partial sums and check static dimensions when all three shapes are known."""
    if acc is not None:
        _tag_accumulator(acc)
    _tag_accumulator(dst)
    dst_dtype = getattr(dst.type, "dtype", None)
    if phase == AccPhase.Partial and dst_dtype is not None and dst_dtype != DataType.INT32:
        raise InvalidArgument(
            f"{op_name}: phase=Partial is in-place INT32 accumulation on {arch.name}; "
            f"dst must be INT32, got {_frontend_dtype_name(dst_dtype)}"
        )
    dst_shape = _const_int_values(dst.type.shape)
    lhs_shape = _const_int_values(lhs.type.shape)
    rhs_shape = _const_int_values(rhs.type.shape)
    if dst_shape is None or lhs_shape is None or rhs_shape is None:
        return
    if len(dst_shape) != 2 or len(lhs_shape) != 2 or len(rhs_shape) != 2:
        raise InvalidShape(f"{op_name}: {arch.name} matmul tiles must be rank 2")
    m, n = dst_shape
    if lhs_shape[0] != m:
        raise InvalidArgument(f"{op_name}: lhs must be [M, K] on {arch.name}; a transposed A is not supported")
    k = lhs_shape[1]
    if rhs_shape not in ([k, n], [n, k]):
        raise InvalidShape(
            f"{op_name}: rhs shape must be [K, N] or [N, K] on {arch.name}, "
            f"got {rhs_shape} for M={m}, K={k}, N={n}"
        )
    if m == 1:
        raise InvalidArgument(
            f"{op_name}: GEMV (M==1) is not supported on {arch.name}; "
            "validM rounds up to 16 and would read out of bounds"
        )
    if m % _MN_ALIGN != 0 or n % _MN_ALIGN != 0:
        raise InvalidArgument(
            f"{op_name}: M and N must be multiples of {_MN_ALIGN} on {arch.name}, got M={m}, N={n}"
        )
    lhs_dtype = getattr(lhs.type, "dtype", None)
    nbytes = _dtype_nbytes(lhs_dtype)
    if nbytes is not None and (k * nbytes) % _K_BYTE_ALIGN != 0:
        raise InvalidArgument(
            f"{op_name}: K * sizeof(lhs dtype) must be a multiple of {_K_BYTE_ALIGN} on {arch.name}, "
            f"got K={k}, dtype={_frontend_dtype_name(lhs_dtype)}"
        )


def _check_quant_pre(
    op_name: str,
    arch: NpuArch,
    lhs_dtype: DataType,
    dst_dtype: DataType,
    quant_pre: Expr | None,
    dst: Expr,
) -> None:
    """Require a per-channel Scaling tile exactly when the macro performs quantization."""
    if dst_dtype == DataType.INT32:
        if quant_pre is not None:
            raise InvalidArgument(f"{op_name}: quant_pre must be None for INT32 output on {arch.name}")
        return
    if dst_dtype == DataType.INT8:
        if quant_pre is None:
            raise InvalidArgument(f"{op_name}: quant_pre is required for INT8 output on {arch.name}")
    elif dst_dtype == DataType.FP16:
        if lhs_dtype == DataType.INT8:
            if quant_pre is None:
                raise InvalidArgument(f"{op_name}: quant_pre is required for INT8→FP16 output on {arch.name}")
        else:  # lhs == FP16
            if quant_pre is not None:
                raise InvalidArgument(f"{op_name}: quant_pre must be None for FP16→FP16 output on {arch.name}")
            return
    qt = getattr(quant_pre, "type", None)
    if not isinstance(qt, _IRTileType):
        raise InvalidType(f"{op_name}: quant_pre must be a Tile, got {type(qt).__name__}")
    qt_mem = getattr(getattr(qt, "memref", None), "memory_space", None)
    if qt_mem != MemorySpace.Scaling:
        raise InvalidType(
            f"{op_name}: quant_pre Tile must be in MemorySpace.Scaling (FIX_QUANT_PRE) on {arch.name}, got {qt_mem}"
        )
    qt_dtype = getattr(qt, "dtype", None)
    if qt_dtype is not None and qt_dtype != DataType.INT64:
        raise InvalidType(
            f"{op_name}: quant_pre dtype must be INT64 (packed fp19) on {arch.name}, "
            f"got {_frontend_dtype_name(qt_dtype)}"
        )
    shape = _const_int_values(qt.shape)
    if shape is None:
        return
    if len(shape) != 2 or shape[0] != 1:
        raise InvalidShape(f"{op_name}: quant_pre shape must be [1, N] on {arch.name}, got {shape}")
    quant_n = shape[1]
    if quant_n > _QUANT_PRE_N_MAX:
        raise InvalidArgument(
            f"{op_name}: quant_pre N must be <= {_QUANT_PRE_N_MAX} (2048 bytes) on {arch.name}, got {quant_n}"
        )
    dst_shape = _const_int_values(dst.type.shape)
    if dst_shape is not None and len(dst_shape) == 2 and quant_n != dst_shape[1]:
        raise InvalidShape(
            f"{op_name}: quant_pre N must equal dst N on {arch.name}, got quant_pre N={quant_n}, dst N={dst_shape[1]}"
        )


def check_operand_dtypes(
    op_name: str,
    arch: NpuArch,
    dst: Expr,
    lhs_dtype: DataType,
    *,
    quant_pre: Expr | None,
    bias: Expr | None,
    acc: Expr | None,
) -> None:
    dst_dtype = dst.type.dtype
    _check_quant_pre(op_name, arch, lhs_dtype, dst_dtype, quant_pre, dst)
    if acc is not None:
        acc_dtype = getattr(acc.type, "dtype", None)
        if acc_dtype is not None and acc_dtype not in (dst_dtype, DataType.INT32):
            raise InvalidType(
                f"{op_name}: Acc dtype must match C dtype, "
                f"got Acc={_frontend_dtype_name(acc_dtype)}, C={_frontend_dtype_name(dst_dtype)}."
            )
    if bias is not None:
        bias_dtype = getattr(bias.type, "dtype", None)
        if bias_dtype is not None and bias_dtype != dst_dtype:
            raise InvalidType(
                f"{op_name}: bias dtype must be INT32 when C is INT32 and must match C dtype "
                f"otherwise on {arch.name}, got Bias={_frontend_dtype_name(bias_dtype)}, "
                f"C={_frontend_dtype_name(dst_dtype)}"
            )


def check_accumulator(arch: NpuArch, dst: Expr, acc: Expr, phase: AccPhase | None) -> None:
    """Only AccFrom can convert a separate INT32 partial sum on the final K slice."""
    if phase == AccPhase.Final and acc.type.dtype == DataType.INT32 and dst.type.dtype != DataType.INT32:
        if _const_int_values(dst.type.shape) != _const_int_values(acc.type.shape):
            raise InvalidType("matmul_acc: acc_tile shape must match dst_tile shape")
        return
    if not _ir_core.structural_equal(unwrap_type(dst.type), unwrap_type(acc.type), enable_auto_mapping=False):
        raise InvalidType("matmul_acc: acc_tile type must match dst_tile type")
    # Like the macros, the 5101 TMATMUL_ACC implementation reads dst even for plain FP16.
    # Its separate input argument does not select the accumulator address.
    if not _ir_core.structural_equal(dst.type.memref.addr, acc.type.memref.addr, enable_auto_mapping=False):
        raise InvalidOperation(f"matmul_acc: acc_tile and dst_tile must share backing storage on {arch.name}")
