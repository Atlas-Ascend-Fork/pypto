# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Memory operation builders and layout/dtype transfer checks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import struct
from typing import Any, Optional

from pypto.pypto_impl import NpuArch
from pypto.pypto_impl import ir as _ir_core
from pypto.pypto_impl.ir import (
    AccToVecMode,
    AtomicType,
    ConstInt,
    DataType,
    Expr,
    FillPadMode,
    Layout,
    MemorySpace,
    ReluPreMode,
    Span,
    STPhase,
    TilePad,
    TLoadL2Hint,
    TStoreL2Hint,
)
from pypto.pypto_impl.ir import TileType as _IRTileType  # IR-level TileType (C++ binding);
from pypto_pro.ir._operators import make_binary as _make_binary_op
from pypto_pro.ir._utils import (
    _const_int_value,
    _const_int_values,
    _is_int_type,
    _is_none,
    _normalize_expr,
    _span,
    _to_make_tuple,
    require_const_bool,
    require_const_int,
    require_const_int_list,
    require_const_number,
    require_dtype_in,
    require_dtypes_match,
    require_enum,
    require_int,
    require_list,
    require_scalar_dtype,
    unwrap_type,
)

from ..._errors import (
    InvalidArgument,
    InvalidFormat,
    InvalidOperation,
    InvalidShape,
    InvalidTile,
    InvalidType,
    InvalidVal,
    NotSupported,
    OutOfRange,
)
from ._op_registry import op_impl
from .hif4_ops import (
    HF4_SCALE_LAYOUTS,
    HF4_SCALE_WORD_LAYOUTS,
    compute_hf4_scale_tile_offsets,
    extra_combos,
    reject_transposed_order,
)
from .tile_ops import (
    _ACC_FRACTAL,
    _DEFAULT_FRACTAL,
    _DEFAULT_LAYOUTS_3510,
    _MX_SCALE_FRACTAL,
    _PAD_VALUES,
    _conv_c0_elems,
    _frontend_dtype_name,
    _is_conv_layout,
    _operand_layout,
    _static_last_axis,
    _static_shape_ints,
    _tile_layout,
)


def _prepare_scale(scale: Expr | None) -> Expr | None:
    if _is_none(scale):
        return None
    if isinstance(scale, (_ir_core.ConstInt, _ir_core.ConstFloat, _ir_core.ConstBool)):
        value = require_const_number(scale, subject="'scale'")
        scale = ConstInt(
            _encode_deq_scalar(float(value)), DataType.UINT64, scale.span,
        )
    _validate_scaling_tile(scale)
    return scale


def _prepare_order(order: Expr | None) -> list[int] | None:
    return None if order is None else require_const_int_list(order, subject="order")


def _l2_cache_mode_attr(
    l2_cache_mode, expected_type: type, op_name: str, *, dst_tile: Expr | None = None
) -> dict[str, int]:
    if l2_cache_mode is None or isinstance(getattr(l2_cache_mode, "type", None), _ir_core.NoneType):
        return {}
    if not isinstance(l2_cache_mode, expected_type):
        raise InvalidType(
            f"{op_name}: l2_cache_mode expects {expected_type.__name__}, got {type(l2_cache_mode).__name__}"
        )
    dst_mem = getattr(getattr(getattr(dst_tile, "type", None), "memref", None), "memory_space", None)
    if dst_mem == MemorySpace.Mat and l2_cache_mode in (
        TLoadL2Hint.NotAllocClean,
        TLoadL2Hint.NotAllocDrop,
    ):
        raise InvalidArgument(
            f"{op_name}: L1 loads support only NormalFirstVictim, NormalLastVictim, "
            "NormalPersistent, or NotAllocKeep"
        )
    return {"l2_cache_mode": l2_cache_mode.value}


def _compute_absolute_offsets(
    tile_offsets: _ir_core.MakeTuple,
    tile_shape: list,
    tile_dims: list[int] | None,
    span: Span,
    *,
    access_size: Any | None = None,
) -> _ir_core.MakeTuple:
    """Convert tile-relative offsets to absolute tensor offsets."""
    offsets = []
    for i, tile_offset in enumerate(tile_offsets.elements):
        if access_size is not None:
            shape = access_size
        elif tile_dims is not None and i in tile_dims:
            shape = tile_shape[tile_dims.index(i)]
        else:
            offsets.append(tile_offset)
            continue

        if isinstance(tile_offset, ConstInt) and isinstance(shape, ConstInt):
            offset = ConstInt(tile_offset.value * shape.value, DataType.INT64, span)
        else:
            offset = _ir_core.Mul(tile_offset, shape, DataType.INT64, span)
        offsets.append(offset)
    return _ir_core.MakeTuple(offsets, span)


def _validate_offsets(
    op_name: str,
    offsets: Sequence[int | Expr],
    shape: Sequence[int | Expr],
    *,
    check_bounds: bool = True,
) -> None:
    """Validate offset rank, values, and optionally static starting-coordinate bounds."""
    if len(offsets) != len(shape):
        raise InvalidShape(
            f"{op_name}: Tensor rank {len(shape)} requires exactly {len(shape)} offsets, got {len(offsets)}"
        )

    for i, (off, limit) in enumerate(zip(offsets, shape)):
        limit_val = _const_int_value(limit) if check_bounds else None
        upper_bound = limit_val - 1 if limit_val is not None else None
        require_int(
            off,
            subject=f"{op_name}: offset[{i}]",
            lower_bound=0,
            upper_bound=upper_bound,
        )


def _validate_offset_alignment(
    op_name: str,
    offsets: Sequence[int | Expr],
    alignments: Sequence[int],
) -> None:
    """Validate statically known offsets against per-axis element alignments."""
    for i, (off, alignment) in enumerate(zip(offsets, alignments)):
        if alignment <= 1:
            continue
        off_val = _const_int_value(off)
        if off_val is not None and off_val % alignment != 0:
            raise InvalidVal(f"{op_name}: offset[{i}] must be a multiple of {alignment}, got {off_val}")


def _validate_extent(
    op_name: str,
    offsets: Sequence[int | Expr],
    extent: Sequence[int | Expr],
    shape: Sequence[int | Expr],
) -> None:
    """Validate transfer-size rank and values for static dims.

    Each entry satisfies ``0 <= extent[i] <= shape[i]``, and a static start leaves room for
    it: ``offsets[i] + extent[i] <= shape[i]``.
    """
    if len(extent) != len(shape):
        raise InvalidShape(
            f"{op_name}: Tensor rank {len(shape)} requires exactly {len(shape)} extent entries, "
            f"got {len(extent)}"
        )
    for i, (offset, size, limit) in enumerate(zip(offsets, extent, shape, strict=True)):
        require_int(size, subject=f"{op_name}: extent[{i}]", lower_bound=0, upper_bound=_const_int_value(limit))
        offset_value = _const_int_value(offset)
        size_value = _const_int_value(size)
        limit_value = _const_int_value(limit)
        if (offset_value is not None and size_value is not None and limit_value is not None
                and offset_value + size_value > limit_value):
            raise InvalidVal(
                f"{op_name}: offsets[{i}] + extent[{i}] must be at most {limit_value}, "
                f"got {offset_value} + {size_value}",
            )


def _validate_transfer_offset_alignment(
    op_name: str,
    transfer_kind: str,
    src_tile: Expr,
    dst_tile: Expr,
    offsets: Sequence[int | Expr],
) -> None:
    """Validate TINSERT/TEXTRACT offsets using the transfer path's element alignments."""
    src_mem = src_tile.type.memref.memory_space_
    dst_mem = dst_tile.type.memref.memory_space_
    src_layout = _tile_layout(src_tile.type)
    dst_layout = _tile_layout(dst_tile.type)
    layouts = (src_layout, dst_layout)
    c0 = 256 // int(src_tile.type.dtype.get_bit())
    alignments = (1, 1)

    if (src_mem, dst_mem) == (MemorySpace.Vec, MemorySpace.Mat):
        alignments = (1, c0)
    elif (src_mem, dst_mem) == (MemorySpace.Vec, MemorySpace.Vec):
        is_fp4_extract = (
            transfer_kind == "extract"
            and layouts == (Layout.ND, Layout.ND)
            and src_tile.type.dtype in (
                DataType.FP4E2M1,
                DataType.FP4E1M2,
            )
        )
        if layouts == (Layout.NZ, Layout.NZ) or is_fp4_extract:
            alignments = (1, c0)

    _validate_offset_alignment(op_name, offsets, alignments)


def _validate_nz_transfer_axes(
    tensor_type: _ir_core.TensorType,
    tile_dims: list[int] | None,
    op_name: str,
) -> None:
    """Require a GM NZ transfer's 2D Tile to map to the Tensor's final M/N axes."""
    tensor_view = getattr(tensor_type, "tensor_view", None)
    if tensor_view is None or tensor_view.layout != Layout.NZ:
        return

    tensor_ndim = len(tensor_type.shape)
    expected_dims = list(range(tensor_ndim - 2, tensor_ndim))
    if tile_dims != expected_dims:
        raise InvalidFormat(f"{op_name}: NZ transfer only supports the last two tensor axes")


def _hw_attr(hw, field: str) -> "int | None":
    """One hardware_info field as an int, or None when unset/negative sentinel."""
    if hw is None:
        return None
    value = getattr(hw, field, None)
    if value is None:
        return None
    value = int(value)
    return value if value >= 0 else None


def _resolve_mx_scale_load_dims(
    dst_tile: Expr,
    src_tensor: Expr,
    offsets: Sequence[Expr],
    tile_dims: list[int] | None,
    order: list[int] | None,
    op_name: str,
) -> list[int] | None:
    """Validate and resolve the matrix axes selected by an MX scale load.

    An MX scale Tensor carries a trailing physical phase axis of static extent 2.
    That axis is storage metadata: its offset must be a compile-time zero and it
    cannot be selected as either Tile matrix axis.
    """
    dst_type = dst_tile.type
    src_type = src_tensor.type
    dst_mem = getattr(getattr(dst_type, "memref", None), "memory_space", None)
    is_mx_load = (
        src_type.dtype == DataType.FP8E8M0
        and dst_type.dtype == DataType.FP8E8M0
        and dst_mem == MemorySpace.Mat
        and _tile_layout(dst_type) in (Layout.ZZ, Layout.NN)
        and _hw_attr(getattr(dst_type, "hardware_info", None), "fractal") == _MX_SCALE_FRACTAL
    )
    if not is_mx_load:
        return tile_dims

    tensor_rank = len(src_type.shape)
    if tensor_rank < 3:
        raise InvalidShape(f"{op_name}: MX scale Tensor must contain two matrix axes and one physical phase axis")

    phase_extent = _const_int_value(src_type.shape[-1])
    if phase_extent != 2:
        raise InvalidShape(
            f"{op_name}: MX scale Tensor trailing physical phase axis must be statically equal to 2, "
            f"got {phase_extent}"
        )
    if _const_int_value(offsets[-1]) != 0:
        raise InvalidArgument(
            f"{op_name}: MX scale Tensor physical phase axis offset must be a compile-time zero"
        )

    # With no explicit order, MX lowering selects the two axes immediately before
    # the phase axis rather than the ordinary load default (the final two axes).
    selected_dims = [tensor_rank - 3, tensor_rank - 2] if order is None else tile_dims
    if tensor_rank - 1 in selected_dims:
        raise InvalidShape(
            f"{op_name}: MX scale order cannot select the trailing physical phase axis, "
            f"got {selected_dims}"
        )
    return selected_dims


# Conv-layout loads (GM -> L1): the GM side is a plain ND Tensor whose shape spells
# NCHW [N, C, H, W] or NCDHW [N, C, D, H, W]; the dst is a conv-layout ConvTile.
_CONV_LOAD_TENSOR_RANKS: dict = {
    Layout.NC1HWC0: 4,       # tensor [N, C, H, W] -> tile [N, C1, H, W, C0]
    Layout.FRACTAL_Z: 4,     # tensor [N, C, H, W] -> tile [C1HW, N/16, 16, C0]
    Layout.NDC1HWC0: 5,      # tensor [N, C, D, H, W] -> tile [N, D, C1, H, W, C0]
    Layout.NC1HW1HW0C0: 4,   # tensor [N, C, H, W] -> tile [N, C1, HW/16, 16, C0] (whole rows)
    Layout.NDC1HW1HW0C0: 5,  # tensor [N, C, D, H, W] -> tile [N, D, C1, HW/16, 16, C0] (whole rows)
    Layout.FRACTAL_Z_3D: 5,  # tensor [N, C, D, H, W] -> tile [C1DHW, N/16, 16, C0]
}

_CONV_LOAD_DTYPES: tuple[DataType, ...] = (DataType.FP16, DataType.BF16, DataType.FP32)
_CONV_LOAD_EXTENT_DTYPES: tuple[DataType, ...] = (DataType.FP16, DataType.BF16)
_CONV_STORE_OUT_DTYPES: tuple[DataType, ...] = (DataType.FP16, DataType.BF16, DataType.FP32)
_CONV_STORE_SRC_DTYPES: tuple[DataType, ...] = (DataType.FP32,)


def _validate_mat_load(op_name: str, dst_tile: Expr, is_transpose: bool) -> None:
    """Validate L1 loads without treating an ordinary INT32 bias as an accumulator."""
    from pypto_pro.runtime.jit import get_current_arch

    if get_current_arch() != NpuArch.DAV_5101:
        return
    tile_type = getattr(dst_tile, "type", None)
    if getattr(getattr(tile_type, "memref", None), "memory_space_", None) != MemorySpace.Mat:
        return
    if is_transpose:
        raise InvalidArgument(f"{op_name}: transposed load into Mat (A) is not supported on DAV_5101")
    if getattr(tile_type, "dtype", None) == DataType.INT32 and (
        _hw_attr(getattr(tile_type, "hardware_info", None), "fractal") == _ACC_FRACTAL
    ):
        raise NotSupported(
            f"{op_name}: cannot load into an INT32 Mat accumulator with fractal={_ACC_FRACTAL} "
            "on DAV_5101; initialize the accumulator with the first matmul slice"
        )


def _validate_store_source(op_name: str, src_tile: Expr) -> MemorySpace | None:
    """DAV_5101 stores Mat results directly, except for the INT32 partial sum."""
    from pypto_pro.runtime.jit import get_current_arch

    memory = getattr(getattr(src_tile.type, "memref", None), "memory_space_", None)
    if memory is None or memory in (MemorySpace.Vec, MemorySpace.Acc):
        return memory
    if get_current_arch() == NpuArch.DAV_5101:
        if memory != MemorySpace.Mat:
            raise InvalidOperation(f"{op_name}: expected Vec or Mat on DAV_5101, got {memory.name}")
        if src_tile.type.dtype == DataType.INT32:
            raise InvalidType(
                f"{op_name}: cannot store INT32 Mat to GM on DAV_5101; "
                "s32 may only be consumed by matmul_acc(phase=Final)"
            )
        return memory
    raise InvalidOperation(f"{op_name}: src tile must be in Vec (UB) or Acc (L0C) memory, got {memory.name}")


def _ir_load_conv(
    dst_tile: Expr,
    src_tensor: Expr,
    offsets_tuple: _ir_core.MakeTuple,
    *,
    op_name: str,
    span: Span,
    l2_cache_mode: TLoadL2Hint | None = None,
) -> Expr:
    """Load an NCHW/NCDHW ND Tensor into an L1 conv-layout ConvTile.

    Lowers to pto-isa's conv TLOAD methods (TLoadNCHW / TLoadNCDHW2NDC1HWC0 /
    TLoadNCHW2FractalZ / TLoadNCDHW2FractalZ3D, selected by the dst layout);
    the offsets are element-level per GM axis, like any other load.
    """
    layout = _tile_layout(dst_tile.type)
    expected_rank = _CONV_LOAD_TENSOR_RANKS[layout]
    tensor_rank = len(src_tensor.type.shape)
    if tensor_rank != expected_rank:
        shape_text = "NCDHW [N, C, D, H, W]" if expected_rank == 5 else "NCHW [N, C, H, W]"
        raise NotSupported(
            f"{op_name}: a {layout.name} destination loads from an {shape_text} Tensor "
            f"(rank {expected_rank}), got rank {tensor_rank}",
            span=span,
        )
    if src_tensor.type.dtype != dst_tile.type.dtype:
        raise InvalidType(f"{op_name}: dtype mismatch between src tensor and dst tile", span=span)
    require_dtype_in(src_tensor.type.dtype, _CONV_LOAD_DTYPES, subject=f"{op_name}: src tensor")
    require_dtype_in(dst_tile.type.dtype, _CONV_LOAD_DTYPES, subject=f"{op_name}: dst tile")
    # The one-shot fractal layouts feed the dw A-matrix, whose GEMM operands are FP16 or BF16;
    # the other conv-load data types are not verified for them.
    if _tile_layout(dst_tile.type) in (Layout.NC1HW1HW0C0, Layout.NDC1HW1HW0C0):
        require_dtype_in(
            dst_tile.type.dtype,
            (DataType.FP16, DataType.BF16),
            subject=f"{op_name}: dst tile with the NC1HW1HW0C0 / NDC1HW1HW0C0 layout",
        )
    _validate_offsets(op_name, offsets_tuple.elements, src_tensor.type.shape)
    kwargs: dict[str, Any] = _l2_cache_mode_attr(l2_cache_mode, TLoadL2Hint, op_name)
    return _ir_core.create_op_call("block.load", [dst_tile, src_tensor, offsets_tuple], kwargs, span)


def _ir_load_extent(
    dst_tile: Expr,
    src_tensor: Expr,
    offsets: Expr,
    *,
    extent: Expr,
    span: Span | None = None,
) -> Expr:
    """Load into a conv-layout Tile, with ``extent`` giving the GM transfer window per Tensor axis.

    ``extent`` is the amount transferred along each axis and never changes the valid shape of
    ``dst_tile``. Only a conv-layout Tile is supported as ``dst_tile``; any other Tile is rejected.
    """
    op_name = "load_extent"
    actual_span = span or _span()
    layout = _tile_layout(dst_tile.type)
    if not _is_conv_layout(layout):
        raise NotSupported(
            f"{op_name}: only a conv-layout destination Tile (NC1HWC0/NDC1HWC0/FRACTAL_Z/FRACTAL_Z_3D) is supported, "
            f"got layout {layout.name if layout is not None else 'none'}; use load for other Tiles",
            span=actual_span,
        )

    offsets_tuple = _to_make_tuple(offsets, actual_span)
    extent_tuple = _to_make_tuple(extent, actual_span)
    _validate_offsets(op_name, offsets_tuple.elements, src_tensor.type.shape)
    _validate_extent(op_name, offsets_tuple.elements, extent_tuple.elements, src_tensor.type.shape)

    expected_rank = _CONV_LOAD_TENSOR_RANKS[layout]
    tensor_rank = len(src_tensor.type.shape)
    if tensor_rank != expected_rank:
        shape_text = "NCDHW [N, C, D, H, W]" if expected_rank == 5 else "NCHW [N, C, H, W]"
        raise NotSupported(
            f"{op_name}: a {layout.name} destination loads from an {shape_text} Tensor "
            f"(rank {expected_rank}), got rank {tensor_rank}",
            span=actual_span,
        )
    if src_tensor.type.dtype != dst_tile.type.dtype:
        raise InvalidType(f"{op_name}: dtype mismatch between src tensor and dst tile", span=actual_span)
    require_dtype_in(src_tensor.type.dtype, _CONV_LOAD_EXTENT_DTYPES, subject=f"{op_name}: src tensor")
    require_dtype_in(dst_tile.type.dtype, _CONV_LOAD_EXTENT_DTYPES, subject=f"{op_name}: dst tile")
    return _ir_core.create_op_call(
        "block.load_extent", [dst_tile, src_tensor, offsets_tuple, extent_tuple], {}, actual_span
    )


def _ir_load(
    dst_tile: Expr,
    src_tensor: Expr,
    offsets: Expr,
    *,
    span: Span | None = None,
    order: list[int] | None = None,
    l2_cache_mode: TLoadL2Hint | None = None,
) -> Expr:
    op_name = "load"
    actual_span = span or _span()
    offsets_tuple = _to_make_tuple(offsets, actual_span)

    if _is_conv_layout(_tile_layout(dst_tile.type)):
        if order is not None:
            raise NotSupported(
                "load: order is not supported for a conv-layout destination Tile", span=actual_span
            )
        return _ir_load_conv(
            dst_tile, src_tensor, offsets_tuple, op_name=op_name, span=actual_span,
            l2_cache_mode=l2_cache_mode
        )

    tensor_ndim = len(src_tensor.type.shape)
    tile_ndim = len(dst_tile.type.shape)
    tile_dims, is_transpose = _resolve_order(order, tensor_ndim, tile_ndim, op_name)
    _validate_mat_load(op_name, dst_tile, is_transpose)

    _, tile_dims, _ = _validate_load_operands(dst_tile, src_tensor, tile_dims, op_name)
    reject_transposed_order(op_name, _operand_layout(src_tensor.type), is_transpose, tile_dims)
    _validate_offsets(op_name, offsets_tuple.elements, src_tensor.type.shape)
    resolved_tile_dims = _resolve_mx_scale_load_dims(
        dst_tile, src_tensor, offsets_tuple.elements, tile_dims, order, op_name
    )
    _validate_nz_transfer_axes(src_tensor.type, resolved_tile_dims, op_name)
    _validate_load_stride(dst_tile, src_tensor, resolved_tile_dims, is_transpose, op_name)
    nd_inner = _validate_merged_row_load(dst_tile, src_tensor, resolved_tile_dims, op_name, order=order)
    if nd_inner is not None and _const_int_value(offsets_tuple.elements[resolved_tile_dims[1]]) != 0:
        raise InvalidArgument(f"{op_name}: a merged-row load's middle axis offset must be a compile-time zero")

    kwargs: dict[str, Any] = _l2_cache_mode_attr(
        l2_cache_mode, TLoadL2Hint, op_name, dst_tile=dst_tile
    )
    if nd_inner is not None:
        kwargs["nd_inner"] = nd_inner
    if is_transpose:
        kwargs["is_transpose"] = is_transpose
    # Preserve explicit orders and MX-specific axis mappings in the IR.
    if resolved_tile_dims is not None and (order is not None or resolved_tile_dims != tile_dims):
        kwargs["tile_dims"] = resolved_tile_dims
    _check_layout_dtype(op_name, src_tensor, dst_tile, is_transpose=is_transpose)
    return _ir_core.create_op_call(f"block.{op_name}", [dst_tile, src_tensor, offsets_tuple], kwargs, actual_span)


def _ir_load_tile(
    dst_tile: Expr,
    src_tensor: Expr,
    tile_offsets: Expr,
    *,
    span: Span | None = None,
    order: list[int] | None = None,
    l2_cache_mode: TLoadL2Hint | None = None,
) -> Expr:
    op_name = "load_tile"
    actual_span = span or _span()
    src_layout = _operand_layout(src_tensor.type)
    offsets_tuple = _to_make_tuple(tile_offsets, actual_span)

    tensor_ndim = len(src_tensor.type.shape)
    tile_ndim = len(dst_tile.type.shape)
    tile_dims, is_transpose = _resolve_order(order, tensor_ndim, tile_ndim, op_name)
    _validate_mat_load(op_name, dst_tile, is_transpose)
    if tile_dims is not None and len(tile_dims) > tile_ndim:
        raise InvalidArgument(
            f"{op_name}: a merged-row order (more axes than the Tile has dims) is only supported "
            f"by pl.load; tile-block offsets have no single stride to multiply once the Tile's "
            f"rows span two tensor axes. Use pl.load with element offsets."
        )

    tile_shape, tile_dims, access_size = _validate_load_operands(
        dst_tile,
        src_tensor,
        tile_dims,
        op_name,
    )
    _validate_offsets(op_name, offsets_tuple.elements, src_tensor.type.shape, check_bounds=False)
    resolved_tile_dims = _resolve_mx_scale_load_dims(
        dst_tile, src_tensor, offsets_tuple.elements, tile_dims, order, op_name
    )
    _validate_nz_transfer_axes(src_tensor.type, resolved_tile_dims, op_name)
    _validate_load_stride(dst_tile, src_tensor, resolved_tile_dims, is_transpose, op_name)

    # Block strides follow Tile-axis order; IR tile_dims remain ascending.
    offset_tile_dims = resolved_tile_dims[::-1] if is_transpose else resolved_tile_dims
    reject_transposed_order(op_name, src_layout, is_transpose, tile_dims)
    if src_layout in HF4_SCALE_WORD_LAYOUTS:
        abs_offsets = compute_hf4_scale_tile_offsets(offsets_tuple, tile_shape, src_layout, actual_span)
    else:
        abs_offsets = _compute_absolute_offsets(
            offsets_tuple,
            tile_shape,
            offset_tile_dims,
            actual_span,
            access_size=access_size,
        )
    _validate_offsets(op_name, abs_offsets.elements, src_tensor.type.shape)
    _check_layout_dtype("load_tile", src_tensor, dst_tile, is_transpose=is_transpose)
    kwargs: dict[str, Any] = _l2_cache_mode_attr(
        l2_cache_mode, TLoadL2Hint, op_name, dst_tile=dst_tile
    )
    if is_transpose:
        kwargs["is_transpose"] = is_transpose
    if resolved_tile_dims is not None and (order is not None or resolved_tile_dims != tile_dims):
        kwargs["tile_dims"] = resolved_tile_dims
    return _ir_core.create_op_call("block.load", [dst_tile, src_tensor, abs_offsets], kwargs, actual_span)


def _encode_deq_scalar(scale: float) -> int:
    scale_bits = struct.unpack("!I", struct.pack("!f", scale))[0]
    return scale_bits


def _resolve_scale_param(scale: Expr | None) -> tuple[Expr | None, Expr | None]:
    if scale is None:
        return None, None
    scale_type = getattr(scale, "type", None)
    if isinstance(scale_type, _ir_core.TileType):
        # User-prepared per-channel Scaling tile, validated before this builder.
        return None, scale
    if not isinstance(scale_type, _ir_core.ScalarType):
        raise InvalidType(
            f"scale must be a scalar expression or a Scaling Tile, got {type(scale_type).__name__}"
        )
    # Literal scales have already been encoded by the constant consumer.
    if isinstance(scale, ConstInt) and scale_type.dtype == DataType.UINT64:
        return scale, None
    # Runtime FP32 is bitcast by codegen; integer scalars carry pre-encoded bits.
    if scale_type.dtype not in (DataType.FP32, DataType.INT32, DataType.INT64):
        raise InvalidType(
            f"scale runtime scalar dtype {scale_type.dtype} is not supported — pass "
            f"an FP32 scalar (auto-reinterpreted as its IEEE-754 bit pattern) or an "
            f"INT32/INT64 scalar carrying the pre-encoded float32 bit pattern "
            f"(struct.pack(\"!f\", scale))"
        )
    return scale, None


# pl.store(..., order=_DW_STORE_ORDER) selects the dw store: the tile rows map to the dw axis 0
# (Cout), the tile columns to the flattened remaining axes (Cin, Kd, Kh, Kw).
_DW_STORE_ORDER = [0, -1]


def _ir_store_dw(
    dst_tensor: Expr,
    src_tile: Expr,
    offsets_tuple: _ir_core.MakeTuple,
    src_mem: Any,
    *,
    relu_pre_mode: ReluPreMode | None,
    scale: Any,
    atomic: AtomicType,
    phase: STPhase | None,
    l2_cache_mode: TStoreL2Hint | None,
    span: Span,
) -> Expr:
    """Store the dw (grad_weight) output: an L0C Acc tile written to GM as NCDHW-ordered bytes.

    Selected by ``order=[0, -1]``.

    The destination is a rank-5 ``[Cout, Cin, Kd, Kh, Kw]`` Tensor with a NCDHW annotation or, for a
    2-D conv, a rank-4 ``[Cout, Cin, Kh, Kw]`` Tensor with an NCHW annotation. The N window is one
    kernel tap's pure-channel ``[Cout, Cin]`` window: the Kd/Kh/Kw offsets name the tap. A whole-tap
    ``[Cout, Cin1*Kh*Kw*C0]`` window is written into a rank-2 NZ Tensor by a plain store.

    Restrictions:
    - src is a rank-2 FP32 Acc (L0C) tile; the dst dtype is FP16/BF16;
    - the declared dst shape carries the fractal padding (``Cout % 16 == 0``, ``Cin % C0 == 0``):
      the row-major bytes cannot absorb it, so slice the logical ``[Cout, Cin, ...]`` out afterwards;
    - ``n_l0`` is at most ``Cin`` and a multiple of ``C0``;
    - the Cin offset is C0-aligned; scale/relu_pre_mode/phase/atomic/l2_cache_mode are rejected.
    """
    op_name = "store"
    if scale is not None or relu_pre_mode is not None or phase is not None:
        raise NotSupported(
            f"{op_name}: scale/relu_pre_mode/phase are not supported for a dw store",
            span=span,
        )
    if atomic != AtomicType.AtomicNone:
        raise NotSupported(f"{op_name}: atomic is not supported for a dw store", span=span)
    if l2_cache_mode is not None:
        raise NotSupported(f"{op_name}: l2_cache_mode is not supported for a dw store", span=span)

    if len(src_tile.type.shape) != 2:
        raise InvalidShape(
            f"{op_name}: a dw store source must be the rank-2 per-tap matrix [Cout, Cin], "
            f"got rank {len(src_tile.type.shape)}",
            span=span,
        )
    if src_mem is not None and src_mem != MemorySpace.Acc:
        raise NotSupported(
            f"{op_name}: a dw store source must be an Acc (L0C) tile — the FP32 accumulation "
            f"window; got memory {src_mem.name}",
            span=span,
        )
    src_dt = getattr(src_tile.type, "dtype", None)
    if src_dt != DataType.FP32:
        raise InvalidType(
            f"{op_name}: a dw store source tile must hold the FP32 L0C accumulation, "
            f"got dtype {src_dt}",
            span=span,
        )

    _dst_declared = getattr(getattr(dst_tensor.type, "tensor_view", None), "layout", None)
    tensor_rank = len(dst_tensor.type.shape)
    _expected_layout = Layout.NCDHW if tensor_rank == 5 else Layout.NCHW
    if tensor_rank not in (4, 5) or _dst_declared != _expected_layout:
        raise NotSupported(
            f"{op_name}: a dw store writes an NCDHW-annotated rank-5 [Cout, Cin, Kd, Kh, Kw] "
            f"Tensor — or, for a 2-D conv, an NCHW-annotated "
            f"rank-4 [Cout, Cin, Kh, Kw] Tensor; got rank {tensor_rank}, layout "
            f"{_dst_declared.name if _dst_declared is not None else 'none'}",
            span=span,
            hint="Declare dw as pl.Tensor[[Cout1*16, Cin1*C0, Kd, Kh, Kw], dtype, pl.NCDHW] or "
                 "pl.Tensor[[Cout1*16, Cin1*C0, Kh, Kw], dtype, pl.NCHW].",
        )
    dst_dt = getattr(dst_tensor.type, "dtype", None)
    require_dtype_in(dst_dt, (DataType.FP16, DataType.BF16), subject=f"{op_name}: dw output")
    _validate_offsets(op_name, offsets_tuple.elements, dst_tensor.type.shape)

    cout_off = _const_int_value(offsets_tuple.elements[0])
    cin_off = _const_int_value(offsets_tuple.elements[1])
    # a 2-D dw [Cout, Cin, Kh, Kw] has no Kd axis: the offsets are [Cout, Cin, Kh, Kw]
    kd_off = 0 if tensor_rank == 4 else _const_int_value(offsets_tuple.elements[2])
    kh_off = _const_int_value(offsets_tuple.elements[tensor_rank - 2])
    kw_off = _const_int_value(offsets_tuple.elements[tensor_rank - 1])
    tile_shape = _const_int_values(src_tile.type.shape)
    if tile_shape is None:
        raise InvalidShape(
            f"{op_name}: a dw store requires a compile-time constant L0C tile shape",
            span=span,
        )
    m_l0, n_l0 = tile_shape
    for name, extent in (("m_l0", m_l0), ("n_l0", n_l0)):
        if extent <= 0 or extent % 16 != 0:
            raise InvalidShape(
                f"{op_name}: the dw store L0C tile {name} ({extent}) must be a positive multiple "
                f"of 16 (the GEMM fractal)",
                span=span,
            )

    c0 = _conv_c0_elems(dst_dt)
    dst_shape = _const_int_values(dst_tensor.type.shape)
    if dst_shape is not None and all(dim is not None for dim in dst_shape):
        if tensor_rank == 5:
            cout, cin, kd, kh, kw = dst_shape
        else:
            cout, cin, kh, kw = dst_shape
            kd = 1
        if cin % c0 != 0 or cout % 16 != 0:
            raise InvalidShape(
                f"{op_name}: the NCDHW dw store writes NCDHW-ordered bytes that cannot absorb "
                f"the fractal padding — declare the padded shape (Cout % 16 == 0, Cin % C0 == 0), "
                f"i.e. (Cout1*16, Cin1*C0, Kd, Kh, Kw), and slice the logical [Cout, Cin, ...] "
                f"out afterwards; got Cout={cout}, Cin={cin}",
                span=span,
            )
        if m_l0 > cout or n_l0 > cin:
            raise InvalidShape(
                f"{op_name}: the dw L0C window [{m_l0}, {n_l0}] exceeds the NCDHW output "
                f"extents [Cout={cout}, Cin={cin}]",
                span=span,
                hint="order=[0, -1] stores one kernel tap's [Cout, Cin] window. A whole-tap "
                     "[Cout, Cin1*Kh*Kw*C0] window goes into a rank-2 NZ Tensor with a plain store.",
            )
        if n_l0 % c0 != 0:
            raise InvalidShape(
                f"{op_name}: the dw L0C tile n_l0 ({n_l0}) must be a multiple of C0 ({c0}) "
                f"for the NCDHW route",
                span=span,
            )

    if kd_off is not None and not 0 <= kd_off < kd:
        raise InvalidShape(
            f"{op_name}: the dw store Kd offset ({kd_off}) must be a tap index in [0, {kd})",
            span=span,
        )
    if kh_off is not None and not 0 <= kh_off < kh:
        raise InvalidShape(
            f"{op_name}: the dw store Kh offset ({kh_off}) must be a tap index in [0, {kh})",
            span=span,
        )
    if kw_off is not None and not 0 <= kw_off < kw:
        raise InvalidShape(
            f"{op_name}: the dw store Kw offset ({kw_off}) must be a tap index in [0, {kw})",
            span=span,
        )
    if cin_off is not None and cin_off % c0 != 0:
        raise InvalidShape(
            f"{op_name}: the dw store Cin offset ({cin_off}) must be a multiple of C0 ({c0})",
            span=span,
        )
    if cout_off is not None and dst_shape is not None and cout_off + m_l0 > cout:
        raise InvalidShape(
            f"{op_name}: offset[0] ({cout_off}) + m_l0 ({m_l0}) exceeds the output "
            f"Cout extent ({cout})",
            span=span,
        )

    # order=[0, -1] rides on tile_dims: every other store names non-negative axes
    dw_kwargs: dict[str, Any] = {"tile_dims": [0, -1]}
    return _ir_core.create_op_call(
        f"block.{op_name}",
        [dst_tensor, src_tile, offsets_tuple],
        dw_kwargs,
        span,
    )


def _ir_store_conv(
    dst_tensor: Expr,
    src_tile: Expr,
    offsets_tuple: _ir_core.MakeTuple,
    *,
    op_name: str,
    span: Span,
    order: list[int] | None,
    scale: Any,
    relu_pre_mode: ReluPreMode | None,
    phase: STPhase | None,
    atomic: AtomicType,
    l2_cache_mode: TStoreL2Hint | None,
) -> Expr:
    """Store a rank-2 Acc (L0C) tile into an NCHW/NCDHW annotated GM Tensor.

    Lowers to pto-isa's fixpipe TStoreAccNCHW / TStoreAccNCDHW: the tile is the
    per-store fractal block and the offsets name the window start per GM axis.
    """
    _dst_declared = getattr(getattr(dst_tensor.type, "tensor_view", None), "layout", None)
    src_mem = getattr(getattr(src_tile.type, "memref", None), "memory_space", None)
    if src_mem != MemorySpace.Acc or len(src_tile.type.shape) != 2:
        raise NotSupported(
            f"{op_name}: storing into a {_dst_declared.name} Tensor requires a rank-2 Acc tile "
            "(the fixpipe TStoreAccNCHW/NCDHW path)",
            span=span,
        )
    dst_dtype = dst_tensor.type.dtype
    require_dtype_in(dst_dtype, _CONV_STORE_OUT_DTYPES, subject=f"{op_name}: dst tensor")
    src_dtype = src_tile.type.dtype
    require_dtype_in(src_dtype, _CONV_STORE_SRC_DTYPES, subject=f"{op_name}: src Acc tile")
    src_fractal = _hw_attr(getattr(src_tile.type, "hardware_info", None), "fractal")
    if src_fractal not in (None, _ACC_FRACTAL):
        raise InvalidFormat(
            f"{op_name}: the Acc tile for a {_dst_declared.name} Tensor requires the Acc fractal "
            f"({_ACC_FRACTAL}), got {src_fractal}",
            span=span,
        )
    if order is not None or scale is not None or relu_pre_mode is not None or phase is not None:
        raise NotSupported(
            f"{op_name}: order/scale/relu_pre_mode/phase are not supported for a {_dst_declared.name} Tensor",
            span=span,
        )
    if atomic != AtomicType.AtomicNone:
        raise NotSupported(
            f"{op_name}: atomic is not supported for a {_dst_declared.name} Tensor", span=span
        )
    if l2_cache_mode is not None:
        raise NotSupported(
            f"{op_name}: l2_cache_mode is not supported for a {_dst_declared.name} Tensor", span=span
        )
    _validate_offsets(op_name, offsets_tuple.elements, dst_tensor.type.shape)
    return _ir_core.create_op_call(f"block.{op_name}", [dst_tensor, src_tile, offsets_tuple], {}, span)


def _ir_store(
    dst_tensor: Expr,
    src_tile: Expr,
    offsets: Expr,
    *,
    span: Span | None = None,
    relu_pre_mode: ReluPreMode | None = None,
    scale: Any = None,
    order: list[int] | None = None,
    atomic: AtomicType = AtomicType.AtomicNone,
    phase: STPhase | None = None,
    l2_cache_mode: TStoreL2Hint | None = None,
) -> Expr:
    op_name = "store"
    actual_span = span or _span()
    offsets_tuple = _to_make_tuple(offsets, actual_span)

    if not isinstance(dst_tensor.type, _ir_core.TensorType):
        raise InvalidType(f"{op_name}: dst must be a Tensor, got {type(dst_tensor.type).__name__}")

    if not isinstance(src_tile.type, _ir_core.TileType):
        raise InvalidType(f"{op_name}: src must be a Tile, got {type(src_tile.type).__name__}")
    _src_mem = _validate_store_source(op_name, src_tile)

    if phase is not None:
        require_enum(phase, STPhase, subject=f"{op_name}: phase")
    require_enum(atomic, AtomicType, subject=f"{op_name}: atomic")
    if atomic == AtomicType.AtomicAdd:
        require_dtype_in(
            dst_tensor.type.dtype, _STORE_ATOMIC_ADD_DTYPES, subject=f"{op_name}: AtomicAdd destination"
        )

    if order is not None and any(axis < 0 for axis in order):
        if order != _DW_STORE_ORDER:
            raise InvalidVal(
                f"{op_name}: a dw store takes order={_DW_STORE_ORDER} (tile rows -> dw axis 0, tile "
                f"columns -> the remaining axes), got order={order}",
                span=actual_span,
            )
        return _ir_store_dw(
            dst_tensor, src_tile, offsets_tuple, _src_mem,
            relu_pre_mode=relu_pre_mode, scale=scale,
            atomic=atomic, phase=phase, l2_cache_mode=l2_cache_mode,
            span=actual_span,
        )

    _dst_declared = getattr(getattr(dst_tensor.type, "tensor_view", None), "layout", None)
    if _dst_declared in (Layout.NCHW, Layout.NCDHW):
        return _ir_store_conv(
            dst_tensor,
            src_tile,
            offsets_tuple,
            op_name=op_name,
            span=actual_span,
            order=order,
            scale=scale,
            relu_pre_mode=relu_pre_mode,
            phase=phase,
            atomic=atomic,
            l2_cache_mode=l2_cache_mode,
        )

    tensor_ndim = len(dst_tensor.type.shape)
    tile_shape = list(src_tile.type.shape)
    tile_dims, access_size = _validate_tile_dims(order, tensor_ndim, tile_shape, op_name)
    tile_ndim = len(tile_shape)
    if order is not None and order != sorted(order):
        raise InvalidVal(f"{op_name}: order must be ascending, got {order}")
    _validate_nz_transfer_axes(dst_tensor.type, tile_dims, op_name)
    _validate_offsets(op_name, offsets_tuple.elements, dst_tensor.type.shape)

    pre_quant_scalar, fp_tile = _resolve_scale_param(scale)
    is_quant = pre_quant_scalar is not None or fp_tile is not None
    _check_layout_dtype(op_name, src_tile, dst_tensor, quant=is_quant)
    if relu_pre_mode is not None and _src_mem is not None and _src_mem != _ir_core.MemorySpace.Acc:
        raise NotSupported(f"{op_name}: relu_pre_mode is only supported for Acc (L0C) source tiles")
    kwargs = _build_store_kwargs(
        relu_pre_mode=relu_pre_mode,
        tile_dims=tile_dims,
        tensor_ndim=tensor_ndim,
        tile_ndim=tile_ndim,
        atomic=atomic,
        phase=phase,
    )
    kwargs.update(_l2_cache_mode_attr(l2_cache_mode, TStoreL2Hint, op_name))
    operands: list[Expr] = [dst_tensor, src_tile, offsets_tuple]
    if fp_tile is not None:
        operands.append(fp_tile)
    elif pre_quant_scalar is not None:
        operands.append(pre_quant_scalar)
    return _ir_core.create_op_call(f"block.{op_name}", operands, kwargs, actual_span)


def _ir_store_tile(
    dst_tensor: Expr,
    src_tile: Expr,
    tile_offsets: Expr,
    *,
    span: Span | None = None,
    relu_pre_mode: ReluPreMode | None = None,
    scale: Any = None,
    order: list[int] | None = None,
    atomic: AtomicType = AtomicType.AtomicNone,
    phase: STPhase | None = None,
    l2_cache_mode: TStoreL2Hint | None = None,
) -> Expr:
    op_name = "store_tile"
    actual_span = span or _span()
    offsets_tuple = _to_make_tuple(tile_offsets, actual_span)

    if not isinstance(dst_tensor.type, _ir_core.TensorType):
        raise InvalidType(f"{op_name}: dst must be a Tensor, got {type(dst_tensor.type).__name__}")

    if not isinstance(src_tile.type, _ir_core.TileType):
        raise InvalidType(f"{op_name}: src must be a Tile, got {type(src_tile.type).__name__}")
    _src_mem = _validate_store_source(op_name, src_tile)

    if phase is not None:
        require_enum(phase, STPhase, subject=f"{op_name}: phase")
    require_enum(atomic, AtomicType, subject=f"{op_name}: atomic")
    if atomic == AtomicType.AtomicAdd:
        require_dtype_in(
            dst_tensor.type.dtype, _STORE_ATOMIC_ADD_DTYPES, subject=f"{op_name}: AtomicAdd destination"
        )

    tensor_ndim = len(dst_tensor.type.shape)
    tile_shape = list(src_tile.type.shape)
    tile_dims, access_size = _validate_tile_dims(order, tensor_ndim, tile_shape, op_name)
    tile_ndim = len(tile_shape)
    if order is not None and order != sorted(order):
        raise InvalidVal(f"{op_name}: order must be ascending, got {order}")
    _validate_nz_transfer_axes(dst_tensor.type, tile_dims, op_name)
    _validate_offsets(op_name, offsets_tuple.elements, dst_tensor.type.shape, check_bounds=False)
    abs_offsets = _compute_absolute_offsets(
        offsets_tuple,
        tile_shape,
        tile_dims,
        actual_span,
        access_size=access_size,
    )
    _validate_offsets(op_name, abs_offsets.elements, dst_tensor.type.shape)

    pre_quant_scalar, fp_tile = _resolve_scale_param(scale)
    is_quant = pre_quant_scalar is not None or fp_tile is not None
    _check_layout_dtype(op_name, src_tile, dst_tensor, quant=is_quant)
    if relu_pre_mode is not None and _src_mem is not None and _src_mem != _ir_core.MemorySpace.Acc:
        raise NotSupported(f"{op_name}: relu_pre_mode is only supported for Acc (L0C) source tiles")
    kwargs = _build_store_kwargs(
        relu_pre_mode=relu_pre_mode,
        tile_dims=tile_dims,
        tensor_ndim=tensor_ndim,
        tile_ndim=tile_ndim,
        atomic=atomic,
        phase=phase,
    )
    kwargs.update(_l2_cache_mode_attr(l2_cache_mode, TStoreL2Hint, op_name))
    operands: list[Expr] = [dst_tensor, src_tile, abs_offsets]
    if fp_tile is not None:
        operands.append(fp_tile)
    elif pre_quant_scalar is not None:
        operands.append(pre_quant_scalar)
    return _ir_core.create_op_call("block.store", operands, kwargs, actual_span)


def _init_output_const_int(expr: Expr) -> Optional[int]:
    """Compile-time value of a ConstInt, unfolded for unsigned dtypes; None otherwise."""
    if not isinstance(expr, ConstInt):
        return None
    from pypto_pro.ir._limits import from_storage_int

    return from_storage_int(expr.value, expr.type.dtype)


def _check_init_output_count(name: str, expr: Expr) -> None:
    """init_output offset/size are element counts: integer scalars only.

    A float offset/size (Python literal or float ScalarType) used to surface only
    at CCE compile time as ``ptr + 1.5f``; reject it here with a span instead.
    """
    expr_type = getattr(expr, "type", None)
    if _is_int_type(expr_type):
        return
    if isinstance(expr_type, _ir_core.ScalarType):
        got = f"a {expr_type.dtype} scalar"
    else:
        got = type(expr_type).__name__
    raise InvalidType(f"init_output: {name} must be an integer scalar (element count), got {got}")


def _check_init_output_bounds(
    tensor_type: _ir_core.TensorType,
    offset_expr: Expr,
    size_expr: Expr,
) -> None:
    """Statically check the flat element window, only where every value is a constant.

    Dynamic offset/size (per-core multicore pattern) or a dynamic tensor dim skips
    the check — never over-rejects. numel uses the flat [1, numel] view the op
    addresses GM through, so the layout (ND/NZ) is irrelevant.
    """
    offset_val = _init_output_const_int(offset_expr)
    size_val = _init_output_const_int(size_expr)
    if offset_val is not None and offset_val < 0:
        raise InvalidShape(f"init_output: offset must be non-negative, got {offset_val}")
    if size_val is not None and size_val <= 0:
        raise InvalidShape(f"init_output: size must be a positive element count, got {size_val}")
    if offset_val is None or size_val is None:
        return
    # TensorType.shape has the same dim structure as TileType.shape (ConstInt/int
    # for static dims, other Exprs for dynamic ones).
    static_shape = _const_int_values(tensor_type.shape)
    if static_shape is None:
        return
    numel = 1
    for dim in static_shape:
        numel *= dim
    if offset_val + size_val > numel:
        raise InvalidShape(
            f"init_output: offset ({offset_val}) + size ({size_val}) exceeds tensor element count ({numel})"
        )


@op_impl("numel")
def _build_numel(self, tensor: Expr, *, span: Span | None = None) -> Expr:
    """``pl.numel(t)`` -- element count of the tensor (AICPU kernel surface).

    Mirrors the cpp ``tensor->NumElements()``: the shape product, folded from
    the tensor's TensorType dims (compile-time type computation; dynamic
    dims stay runtime, no device op call is emitted). Only AICPU kernels
    support the surface: the builder itself rejects other function types so
    the rejection is the standard op-channel message regardless of syntax.
    """
    from ..._errors import InvalidType, NotSupported
    if self._target != _ir_core.SectionKind.Aicpu:
        raise NotSupported(
            "pl.numel() is only supported in aicpu kernels",
            span=span,
            parser_retry=True,
        )
    if not isinstance(tensor, _ir_core.Expr) or not isinstance(tensor.type, _ir_core.TensorType):
        raise InvalidType("pl.numel() requires a tensor", span=span)
    if not tensor.type.shape:
        return _ir_core.ConstInt(1, _ir_core.DataType.INT64, span)
    count = None
    for dim in tensor.type.shape:
        term = dim if isinstance(dim, _ir_core.Expr) else _ir_core.ConstInt(dim, _ir_core.DataType.INT64, span)
        count = term if count is None else _make_binary_op("mul", count, term, span)
    return count


@op_impl("init_output")
def _ir_init_output(self,
    tensor: Expr,
    *,
    offset: Expr | None = None,
    size: Expr,
    value: Expr | None = None,
    span: Span | None = None,
) -> Expr:
    actual_span = span or _span()
    if not isinstance(tensor.type, _ir_core.TensorType):
        raise InvalidVal(f"init_output: tensor must be a Tensor, got {type(tensor.type).__name__}")
    tensor_dtype = getattr(tensor.type, "dtype", None)
    require_dtype_in(tensor_dtype, _INIT_OUTPUT_DTYPES, subject="init_output")

    offset_expr = ConstInt(0, DataType.INT64, actual_span) if offset is None else offset
    size_expr = size
    value_expr = ConstInt(0, DataType.INT64, actual_span) if value is None else value

    _check_init_output_count("offset", offset_expr)
    _check_init_output_count("size", size_expr)
    _check_init_output_bounds(tensor.type, offset_expr, size_expr)
    # The fill value lands in the tensor's elements (TEXPANDS on a temp tile), so a
    # literal must be representable in the tensor dtype; runtime scalars carry no
    # value to check. Same policy as pl.expands, which lowers through TEXPANDS too.
    from pypto_pro.language.parser.diagnostics import check_const_expr_fits_dtype

    check_const_expr_fits_dtype(value_expr, tensor_dtype, api="pl.init_output")

    return _ir_core.create_op_call(
        "block.init_output",
        [tensor, offset_expr, size_expr, value_expr],
        {},
        actual_span,
    )


def _check_move_shape_compat(
    out: Expr,
    src: Expr,
    offset: Expr | None,
    acc_to_vec_mode: AccToVecMode | None,
    actual_span: Span,
) -> None:
    """Validate src/dst tile shape compatibility for ``block.move``.

    Rules follow the PTO ISA dispatch:

    - ``acc_to_vec_mode`` set (Acc→Vec split move): shape is governed by the
      split mode and runtime valid shape.
    - ``offset`` given (TEXTRACT sub-block extraction): ``dst <= src`` per-dim.
    - No ``offset`` with a Mat source: ``dst == src``. PTO-ISA enforces equal
      physical Rows/Cols for every Mat-source TMOV.
    - Other TMOV paths derive their transfer extent from runtime valid shapes;
      there is no generic equal-shape or transposed-shape requirement.

    The complete ``offset + transfer extent`` window is not checked here because
    the effective extent may be set dynamically. Runtime DFX handles that bound.
    """
    out_type = out.type
    src_type = src.type
    dst_shape = _const_int_values(out_type.shape)
    src_shape = _const_int_values(src_type.shape)
    if dst_shape is None or src_shape is None:
        return  # symbolic shape — cannot verify statically
    if acc_to_vec_mode is not None:
        return  # Acc→Vec split mode: shape relation determined by mode
    src_mem = getattr(getattr(src_type, "memref", None), "memory_space_", None)
    if offset is None:
        if src_mem == MemorySpace.Mat and dst_shape != src_shape:
            raise InvalidShape(
                f"pl.move: dst tile shape {dst_shape} != src tile shape {src_shape} "
                "— without offset, a Mat-source move requires equal shapes.",
                span=actual_span,
            )
        return
    for axis, (d, s) in enumerate(zip(dst_shape, src_shape)):
        if d > s:
            raise InvalidShape(
                f"pl.move: with offset, dst dim {axis} ({d}) exceeds src dim ({s}) "
                f"— dst must be a sub-rectangle of src "
                f"(dst shape={dst_shape}, src shape={src_shape}).",
                span=actual_span,
            )


_FRACTAL_TRANSPOSE: dict[Layout, Layout] = {
    Layout.NZ: Layout.ZN,
    Layout.ZN: Layout.NZ,
    Layout.NN: Layout.ZZ,
    Layout.ZZ: Layout.NN,
    Layout.ND: Layout.DN,
    Layout.DN: Layout.ND,
}


def _is_fractal_transpose(a: Layout, b: Layout) -> bool:
    """True when layouts a, b are transpose-pairs (Z<->N flipped)."""
    return _FRACTAL_TRANSPOSE.get(a) == b


def _require_fractal(
    op_name: str,
    *,
    src: tuple[_IRTileType, tuple[int, ...]] | None = None,
    dst: tuple[_IRTileType, tuple[int, ...]] | None = None,
) -> None:
    """Check each supplied Tile against its own allowed fractal sizes."""
    for operand, label in ((src, "source Tile"), (dst, "destination Tile")):
        if operand is None:
            continue
        tile_type, allowed = operand
        fractal = _hw_attr(getattr(tile_type, "hardware_info", None), "fractal")
        if fractal is None:
            fractal = _DEFAULT_FRACTAL
        if fractal not in allowed:
            expected = " or ".join(map(str, allowed))
            raise InvalidFormat(f"{op_name}: {label} requires fractal={expected}, got {fractal}")


def _validate_move_insert_fractal(
    op_name: str, src: Expr, dst: Expr, *, dual_mode: bool = False,
    relu_pre_mode: ReluPreMode | None = None, quant: bool = False,
) -> None:
    """Validate TMOV, TEXTRACT, and TINSERT fractal limits after layout and dtype checks."""
    display_op = "move" if op_name == "extract" else op_name
    src_type, dst_type = src.type, dst.type
    src_memory = _loc_name(src_type)
    dst_memory = _loc_name(dst_type)

    # Reinterpret can change layout or dtype while preserving the original fractal.
    if src_memory == "Mat" and dst_memory in ("ScaleLeft", "ScaleRight"):
        _require_fractal(
            display_op,
            src=(src_type, (_MX_SCALE_FRACTAL,)),
            dst=(dst_type, (_MX_SCALE_FRACTAL,)),
        )
        return
    if src_memory != "Acc" or _tile_layout(dst_type) != Layout.NZ:
        return

    dst_dtype = dst_type.dtype

    # INT32 NZ512 is limited to unchanged L1 extraction.
    # FP32 NZ512 channel split cannot be combined with dual destinations.
    if (
        dst_dtype == DataType.INT32
        and not (op_name == "extract" and dst_memory == "Mat" and relu_pre_mode is None)
    ) or (dst_dtype == DataType.FP32 and dual_mode):
        dst_fractals = (_ACC_FRACTAL,)
    elif dst_dtype in (DataType.FP16, DataType.BF16) and (
        op_name == "insert" or (op_name == "extract" and quant)
    ):
        # Half NZ1024 TINSERT calculates offsets in 32-column groups. Tile uses 16 columns.
        # NZ1024 TEXTRACT only supports unscaled FP32 conversions to FP16/BF16.
        dst_fractals = (_DEFAULT_FRACTAL,)
    else:
        dst_fractals = (_DEFAULT_FRACTAL, _ACC_FRACTAL)

    _require_fractal(display_op, dst=(dst_type, dst_fractals))


def _maybe_dispatch_to_insert(
    out: Expr,
    src: Expr,
    offset: Expr | None,
    acc_to_vec_mode: AccToVecMode | None,
) -> bool:
    """Whether ``move`` should dispatch to ``insert`` (TINSERT).

    Rule A: offset given, dst is a super-block of src (fractal-transpose
    pairs compare via dst[::-1]).
    Rule B: equal-shape fractal transpose on Vec->Mat (TMOV can't convert layout).
    """
    if acc_to_vec_mode is not None:
        return False

    out_type = out.type
    src_type = src.type
    if not isinstance(out_type, _IRTileType) or not isinstance(src_type, _IRTileType):
        return False
    dst_shape = _const_int_values(out_type.shape)
    src_shape = _const_int_values(src_type.shape)
    if dst_shape is None or src_shape is None:
        return False

    dst_layout = _tile_layout(out_type)
    src_layout = _tile_layout(src_type)
    layout_transpose = (
        dst_layout is not None
        and src_layout is not None
        and _is_fractal_transpose(dst_layout, src_layout)
    )
    dst_cmp = dst_shape[::-1] if layout_transpose else dst_shape

    is_shape_insert = (
        offset is not None
        and all(d >= s for d, s in zip(dst_cmp, src_shape))
        and any(d > s for d, s in zip(dst_cmp, src_shape))
    )

    out_mem = getattr(getattr(out_type, "memref", None), "memory_space_", None)
    src_mem = getattr(getattr(src_type, "memref", None), "memory_space_", None)
    is_equal_transpose_vec_mat = (
        layout_transpose
        and dst_shape == src_shape[::-1]
        and src_mem == MemorySpace.Vec
        and out_mem == MemorySpace.Mat
    )

    return is_shape_insert or is_equal_transpose_vec_mat




def _ir_move_conv_extract(
        dst_tile: Expr,
        src_tile: Expr,
        offset_tuple: _ir_core.MakeTuple | None,
        *,
        transpose: bool = False,
        span: Span,
) -> Expr:
    """Move a conv-layout L1 tile into an L0 matrix (TEXTRACT's ConvTile path).

    Two folds share this entry, selected by the source layout:

    - FRACTAL_Z / FRACTAL_Z_3D (forward): the 4-D packed weight folds into a 2-D
      Right (L0B) matrix. ``offset = [offset_k, offset_n]`` names the window start
      inside the folded matrix, so the L1 tile may be larger than the L0 tile.
    - NC1HWC0 / NDC1HWC0 / NC1HW1HW0C0 / NDC1HW1HW0C0 (dw): one de/dy window of a
      single batch (and D plane) folds into a 2-D Left (L0A) matrix with every
      (16 position, 16 channel) block transposed, the dw A-matrix ``[Cout, HoWo]``.
      It needs ``transpose=True``; ``offset = [offset_howo, offset_cout]`` names
      the window start inside the folded source.
    """
    src_layout = _tile_layout(src_tile.type)
    is_fmap = src_layout in (Layout.NC1HWC0, Layout.NDC1HWC0, Layout.NC1HW1HW0C0, Layout.NDC1HW1HW0C0)
    if is_fmap:
        if not transpose:
            raise NotSupported(
                "move: a de/dy window folds into an L0A Left matrix only with transpose=True",
                span=span,
            )
        # The fold lands in L0A as the rank-2 NZ A-matrix [Cout, HoWo] of the dw GEMM, whose
        # operands are FP16 or BF16.
        dst_mem = getattr(getattr(dst_tile.type, "memref", None), "memory_space", None)
        if dst_mem != MemorySpace.Left:
            raise NotSupported(
                "move: a de/dy window folds into a Left (L0A) Tile, got destination memory "
                f"{dst_mem.name if dst_mem is not None else 'none'}",
                span=span,
                hint="Declare the destination with target_memory=pl.MemorySpace.Left.",
            )
        dst_layout = _tile_layout(dst_tile.type)
        if dst_layout != Layout.NZ:
            raise NotSupported(
                "move: a de/dy window folds into an NZ-layout Left (L0A) Tile, got destination layout "
                f"{dst_layout.name if dst_layout is not None else 'none'}",
                span=span,
            )
        if len(dst_tile.type.shape) != 2:
            raise InvalidShape(
                "move: a de/dy window folds into a rank-2 Left (L0A) matrix [Cout, HoWo], got "
                f"rank {len(dst_tile.type.shape)}",
                span=span,
            )
        src_dt = getattr(src_tile.type, "dtype", None)
        dst_dt = getattr(dst_tile.type, "dtype", None)
        require_dtype_in(src_dt, (DataType.FP16, DataType.BF16), subject="move: de/dy window source")
        require_dtypes_match([dst_dt], src_dt, subject="move: de/dy window destination")
        # TEXTRACT reads the window as [HoWo, Cout]: more than one batch (or D plane)
        # would be folded as if it were one.
        shape = _static_shape_ints(src_tile.type.shape, "move: de/dy window source")
        expected_rank = 5 if src_layout in (Layout.NC1HWC0, Layout.NC1HW1HW0C0) else 6
        if len(shape) != expected_rank or shape[0] != 1 or (expected_rank == 6 and shape[1] != 1):
            raise InvalidShape(
                f"move: a de/dy window source must hold one batch and one D plane, shape "
                f"[1, (1,) Cout1, ..., C0] of rank {expected_rank}, got {list(shape)}",
                span=span,
            )
    elif src_layout not in (Layout.FRACTAL_Z, Layout.FRACTAL_Z_3D):
        raise NotSupported(
            f"move: a conv-layout source must be a packed weight (FRACTAL_Z / FRACTAL_Z_3D) or a "
            f"de/dy window (NC1HWC0 / NDC1HWC0 / NC1HW1HW0C0 / NDC1HW1HW0C0), got layout "
            f"{src_layout.name if src_layout is not None else 'none'}",
            span=span,
        )
    if not is_fmap and len(src_tile.type.shape) != 4:
        raise NotSupported(
            f"move: a conv-layout source must be the 4-D packed shape "
            f"[Cin1HkWk, Cout/16, 16, Cin0], got rank {len(src_tile.type.shape)}",
            span=span,
            hint="Use the packed 4-D FRACTAL_Z/FRACTAL_Z_3D form; the 5-D [C1, H, W, N, C0] "
                 "form is not supported by this move path.",
        )
    if offset_tuple is None:
        raise InvalidArgument(
            "move: a conv-layout source requires an explicit offset [offset_k, offset_n] — the "
            "window start inside the folded matrix; pass [0, 0] for the top-left window",
            span=span,
        )
    kwargs = {"transpose": True} if transpose else {}
    return _ir_core.create_op_call("block.move", [dst_tile, src_tile, offset_tuple], kwargs, span)


def _ir_move(
    dst_tile: Expr,
    src_tile: Expr,
    offset: Expr | None = None,
    *,
    span: Span | None = None,
    acc_to_vec_mode: AccToVecMode | None = None,
    relu_pre_mode: ReluPreMode | None = None,
    scale: Any = None,
    phase: STPhase | None = None,
    transpose: Expr | None = None,
) -> Expr:
    actual_span = span or _span()
    if not isinstance(dst_tile.type, _ir_core.TileType):
        raise InvalidType(f"move: dst must be a Tile, got {type(dst_tile.type).__name__}")
    if not isinstance(src_tile.type, _ir_core.TileType):
        raise InvalidType(f"move: src must be a Tile, got {type(src_tile.type).__name__}")

    offset_tuple = None
    if offset is not None:
        offset_tuple = _to_make_tuple(offset, actual_span)
        if len(offset_tuple.elements) != 2:
            raise InvalidArgument("move: offset must contain exactly 2 elements")

    if phase is not None:
        require_enum(phase, STPhase, subject="move: phase")
    transpose = transpose is not None and require_const_bool(transpose, subject="move: transpose")

    src_layout = _tile_layout(src_tile.type)
    if _is_conv_layout(src_layout):
        if acc_to_vec_mode is not None or relu_pre_mode is not None or phase is not None or scale is not None:
            raise NotSupported(
                "move: acc_to_vec_mode/relu_pre_mode/phase/scale are not supported for a "
                "conv-layout source",
                span=actual_span,
            )
        return _ir_move_conv_extract(
            dst_tile, src_tile, offset_tuple, transpose=transpose, span=actual_span,
        )

    if transpose:
        got = src_layout.name if src_layout is not None else "none"
        raise NotSupported(
            "move: transpose is only supported for a conv-layout "
            f"(NDC1HWC0/NC1HWC0/FRACTAL_Z/FRACTAL_Z_3D) source, got layout {got}",
            span=actual_span,
        )

    if _maybe_dispatch_to_insert(dst_tile, src_tile, offset_tuple, acc_to_vec_mode):
        actual_offset = offset_tuple if offset_tuple is not None else [0, 0]
        return _ir_insert(
            dst_tile,
            src_tile,
            actual_offset,
            span=actual_span,
            relu_pre_mode=relu_pre_mode,
            scale=scale,
            phase=phase,
        )

    _dst_mem = getattr(getattr(dst_tile.type, "memref", None), "memory_space_", None)
    _src_mem = getattr(getattr(src_tile.type, "memref", None), "memory_space_", None)
    from pypto_pro.runtime.jit import get_current_arch

    # 5101 没有 L0C：matmul + vector 融合时结果要从 L1 直接搬到 UB 交给向量，这条通路是 FIXP
    # （pto `TMovImplFromMat` 的 `TileType::Vec` 分支即 `TMovCbufToUb`，NZ→ND、同型）。
    arch = get_current_arch()
    _supported_move_paths = {
        (MemorySpace.Mat, MemorySpace.Left),
        (MemorySpace.Mat, MemorySpace.Right),
        (MemorySpace.Acc, MemorySpace.Mat),
        (MemorySpace.Acc, MemorySpace.Vec),
        (MemorySpace.Vec, MemorySpace.Vec),
        (MemorySpace.Mat, MemorySpace.Scaling),
        (MemorySpace.Vec, MemorySpace.Mat),
        (MemorySpace.Mat, MemorySpace.Bias),
        (MemorySpace.Mat, MemorySpace.ScaleLeft),
        (MemorySpace.Mat, MemorySpace.ScaleRight),
    }
    if arch == NpuArch.DAV_5101:
        _supported_move_paths.add((MemorySpace.Mat, MemorySpace.Vec))
    if (_src_mem, _dst_mem) not in _supported_move_paths:
        raise NotSupported(
            f"move: unsupported data path src({_src_mem.name})->dst({_dst_mem.name}), "
            f"supported paths: Mat->Left, Mat->Right, Mat->Scaling, Mat->Bias, Mat->ScaleLeft, "
            f"Mat->ScaleRight, Acc->Mat, Acc->Vec, Vec->Vec, Vec->Mat"
            + (", Mat->Vec" if arch == NpuArch.DAV_5101 else "")
        )
    if acc_to_vec_mode is not None and (_src_mem, _dst_mem) not in {
        (MemorySpace.Acc, MemorySpace.Vec),
    }:
        raise NotSupported("move: acc_to_vec_mode is only supported for Acc-to-Vec moves")

    dual_mode = acc_to_vec_mode in (AccToVecMode.DualModeSplitM, AccToVecMode.DualModeSplitN)
    if dual_mode:
        if arch == NpuArch.DAV_9201:
            raise NotSupported(
                "move: acc_to_vec_mode DualModeSplitM/DualModeSplitN is not yet supported on "
                "arch '9201' because pto-isa does not currently support dual-destination Acc-to-Vec moves "
                "on dav-9201",
                span=actual_span,
            )
        if relu_pre_mode is not None:
            raise NotSupported(
                "move: relu_pre_mode cannot be combined with dual-mode acc_to_vec_mode "
                "(DualModeSplitM/DualModeSplitN)",
                span=actual_span,
            )

    if relu_pre_mode is not None and (_src_mem, _dst_mem) not in {
        (MemorySpace.Acc, MemorySpace.Vec),
        (MemorySpace.Acc, MemorySpace.Mat),
    }:
        raise NotSupported("move: relu_pre_mode is only supported for Acc-to-Vec or Acc-to-Mat moves")
    if phase is not None and (_src_mem, _dst_mem) not in {
        (MemorySpace.Acc, MemorySpace.Vec),
        (MemorySpace.Acc, MemorySpace.Mat),
    }:
        raise NotSupported("move: phase is only supported for Acc-to-Vec or Acc-to-Mat moves")
    if phase is not None and offset_tuple is not None and _dst_mem == MemorySpace.Vec:
        raise NotSupported("move: Acc-to-Vec phase cannot be combined with offset")

    _check_move_shape_compat(dst_tile, src_tile, offset_tuple, acc_to_vec_mode, actual_span)
    if offset_tuple is not None:
        _validate_offsets("move", offset_tuple.elements, src_tile.type.shape)

    pre_quant_scalar, fp_tile = _resolve_scale_param(scale)
    if fp_tile is not None and (_src_mem, _dst_mem) not in {
        (MemorySpace.Acc, MemorySpace.Vec),
        (MemorySpace.Acc, MemorySpace.Mat),
    }:
        raise NotSupported("move: Scaling Tile scale only supports Acc-to-Vec or Acc-to-Mat moves")

    is_quant = pre_quant_scalar is not None or fp_tile is not None
    is_acc_to_mat = _src_mem == MemorySpace.Acc and _dst_mem == MemorySpace.Mat
    if offset_tuple is not None and is_quant and not is_acc_to_mat:
        raise NotSupported(
            "move: offset cannot be combined with scale — the fixpipe quantization "
            "paths (per-channel Tile or per-tensor scalar) do not support sub-block "
            "extraction offsets"
        )

    # The CCE backend lowers every non-insert move with an offset to TEXTRACT.
    # Its layout/dtype matrix differs from plain TMOV (notably Vec -> Vec does
    # not perform ND -> NZ conversion), so validate it with the extract table.
    transfer_kind = "extract" if offset_tuple is not None else "move"
    _check_layout_dtype(transfer_kind, src_tile, dst_tile, quant=is_quant)
    _validate_move_insert_fractal(
        transfer_kind, src_tile, dst_tile, dual_mode=dual_mode, relu_pre_mode=relu_pre_mode, quant=is_quant,
    )
    if offset_tuple is not None:
        _validate_transfer_offset_alignment("move", "extract", src_tile, dst_tile, offset_tuple.elements)

    if is_quant and dual_mode:
        raise NotSupported(
            "scale cannot be combined with dual-mode acc_to_vec_mode — the fixpipe dual-destination "
            "control word does not support quantization (hardware limit); use a single-vec mode "
            "(SingleModeVec0/SingleModeVec1) or drop the scale"
        )
    kwargs: dict[str, Any] = {}
    if acc_to_vec_mode is not None:
        kwargs["acc_to_vec_mode"] = acc_to_vec_mode
    if relu_pre_mode is not None:
        kwargs["relu_pre_mode"] = relu_pre_mode
    if phase is not None:
        kwargs["phase"] = phase
    if fp_tile is not None:
        args = [dst_tile, src_tile]
        if offset_tuple is not None:
            args.append(offset_tuple)
        args.append(fp_tile)
        return _ir_core.create_op_call("block.move", args, kwargs, actual_span)
    args = [dst_tile, src_tile]
    if offset_tuple is not None:
        args.append(offset_tuple)
    if pre_quant_scalar is not None:
        args.append(pre_quant_scalar)
    return _ir_core.create_op_call("block.move", args, kwargs, actual_span)


_MOVE_MANY_FRACTAL_BYTES = 512
_MOVE_MANY_MAX_REPEAT = 255
# Dtypes the L1->L0 MTE1 move accepts as a whole number of 32B c0 blocks, limited to
# the combinations the single-Tile pl.move gate carries (fp32 yes, int32/uint32 no).
# 4-bit types need the packed `_s4` instruction; int16/uint16/64-bit have no overload.
_MOVE_MANY_DTYPES = (
    DataType.FP16,
    DataType.BF16,
    DataType.FP32,
    DataType.INT8,
    DataType.FP8E4M3FN,
    DataType.FP8E5M2,
    DataType.HF8,
)


def _is_move_sequence(value: Any) -> bool:
    """Whether a pl.move operand carries a tuple IR type (written as list/tuple).

    Only the form is judged here; element legality (every element is a Tile) is
    checked by ``_ir_move_many``.
    """
    return isinstance(getattr(value, "type", None), _ir_core.TupleType)


_MOVE_ADDR_STATIC = "static"
_MOVE_ADDR_DYNAMIC = "dynamic"


def _subview_byte_offset(call: Expr) -> "int | None":
    """Constant byte offset of a ``block.subview`` window inside its container.

    Mirrors ``pto::GetTileOffset`` so the batch-move proof can treat the view as
    ``base + constant``: ND/DN use row/column strides, NZ/ZN use the fractal grid
    of the container's *physical* shape. Returns None when a slice start is runtime.
    """
    if not isinstance(call, _ir_core.Call) or len(call.args) != 3:
        return None
    container, offsets = call.args[0], call.args[1]
    container_type = getattr(container, "type", None)
    if not isinstance(container_type, _IRTileType):
        return None
    if not isinstance(offsets, _ir_core.MakeTuple) or len(offsets.elements) != 2:
        return None
    offsets_values = _const_int_values(list(offsets.elements))
    shape = _const_int_values(list(container_type.shape))
    if offsets_values is None or shape is None or len(shape) != 2:
        return None
    layout = _tile_layout(container_type)
    hardware_info = getattr(container_type, "hardware_info", None)
    if layout is None or hardware_info is None:
        return None
    row_start, col_start = offsets_values
    rows_static, cols_static = shape
    dtype_bits = int(container_type.dtype.get_bit())
    if layout == Layout.ND:
        element_offset = row_start * cols_static + col_start
    elif layout == Layout.DN:
        element_offset = col_start * rows_static + row_start
    elif layout in (Layout.NZ, Layout.ZN):
        c0 = 256 // dtype_bits
        fractal = hardware_info.fractal
        if fractal == 1024:
            inner_rows, inner_cols = 16, 16
        elif layout == Layout.NZ:
            inner_rows, inner_cols = 16, c0
        else:
            inner_rows, inner_cols = c0, 16
        inner_numel = inner_rows * inner_cols
        block_row, block_col = row_start // inner_rows, col_start // inner_cols
        inner_row, inner_col = row_start % inner_rows, col_start % inner_cols
        if layout == Layout.NZ:
            element_offset = ((rows_static // inner_rows) * block_col + block_row) * inner_numel + \
                inner_row * inner_cols + inner_col
        else:
            element_offset = ((cols_static // inner_cols) * block_row + block_col) * inner_numel + \
                inner_col * inner_rows + inner_row
    else:
        return None
    return element_offset * dtype_bits // 8


def _resolve_move_address(tile: Expr, parser: Any = None) -> "tuple | None":
    """Resolve a Tile to ``(kind, base, constant byte offset)``.

    ``static`` means the offset is an absolute compile-time address; ``dynamic`` means
    the tile is a view of a runtime-selected base (``base`` is that base Expr). One
    level of sub-view is supported: its constant byte offset is added on top of its
    container's address. A view whose container is itself a view is not merged.
    A value merged from several views (recorded as None) has no known window, so
    it is not resolved either.
    """
    subview_meta = getattr(parser, "subview_meta", None) if parser is not None else None
    if subview_meta is not None and tile in subview_meta:
        call = subview_meta[tile]
        if call is None:
            return None
        container = call.args[0]
        if container in subview_meta:
            return None
        byte_offset = _subview_byte_offset(call)
        if byte_offset is None:
            return None
        parent = _resolve_move_address(container, parser)
        if parent is None:
            return None
        kind, base, parent_offset = parent
        return (kind, base, parent_offset + byte_offset)
    # Every spelling of one tile (the tile itself and its aliases) must give the
    # same base, so an operand is first reduced to the tile it names.
    root = parser.alias_root_of(tile) if hasattr(parser, "alias_root_of") else tile
    if parser is not None and parser.is_runtime_slot(root):
        # A tile selected from a rotating TileGroup slot carries a static memref addr
        # (that of one slot) but its runtime address is chosen by the cursor.
        return (_MOVE_ADDR_DYNAMIC, root, 0)
    memref = getattr(getattr(root, "type", None), "memref", None)
    addr = getattr(memref, "addr", None)
    if isinstance(addr, ConstInt):
        return (_MOVE_ADDR_STATIC, None, int(addr.value))
    return (_MOVE_ADDR_DYNAMIC, root, 0)


def _move_many_k0(dtype) -> "int | None":
    """Elements in one 32B c0 block for a supported dtype, or None."""
    if dtype not in _MOVE_MANY_DTYPES:
        return None
    return (32 * 8) // int(dtype.get_bit())


def _const_int_or_folded(expr: Expr) -> "int | None":
    """Constant int of a scalar expression, folding simple arithmetic."""
    value = _const_int_value(expr)
    if value is not None:
        return value
    for op_type, fold in ((_ir_core.Sub, lambda a, b: a - b),
                          (_ir_core.Add, lambda a, b: a + b),
                          (_ir_core.Mul, lambda a, b: a * b)):
        if isinstance(expr, op_type):
            left, right = _const_int_or_folded(expr.left), _const_int_or_folded(expr.right)
            return None if left is None or right is None else fold(left, right)
    return None


def _valid_shape_touched(tile: Expr, parser: Any = None) -> bool:
    """Whether ``tile`` (or a parent view / group slot) got a runtime valid shape."""
    modified = getattr(parser, "valid_shape_modified", None) if parser is not None else None
    if not modified:
        return False
    buffer_refs_of = getattr(parser, "buffer_refs_of", None)
    if buffer_refs_of is not None:
        for ref in buffer_refs_of(tile):
            group = id(ref.buffer)
            # A runtime-selected slot may be any slot of its group, and a fixed slot
            # may be the one a runtime selection picked.
            if ref.slot is None:
                if any(key[0] == group for key in modified):
                    return True
            elif (group, ref.slot) in modified or (group, None) in modified:
                return True
    # A view already resolves to its parent tile, so the alias root suffices.
    expr = parser.alias_root_of(tile) if hasattr(parser, "alias_root_of") else tile
    return expr is not None and expr in modified


def _move_many_block_fractals(tile: Expr, parser: Any = None) -> "int | None":
    """M fractals per block: rows 16*m, cols one k0, address resolvable."""
    tile_type = getattr(tile, "type", None)
    if not isinstance(tile_type, _IRTileType):
        return None
    k0 = _move_many_k0(tile_type.dtype)
    if k0 is None:
        return None
    subview_meta = getattr(parser, "subview_meta", None) if parser is not None else None
    call = subview_meta.get(tile) if subview_meta else None
    if subview_meta is not None and tile in subview_meta and call is None:
        return None
    if call is not None:
        valid = call.args[2]
        shape = None
        if isinstance(valid, _ir_core.MakeTuple):
            values = [_const_int_or_folded(element) for element in valid.elements]
            shape = None if any(value is None for value in values) else values
    else:
        dims = list(tile_type.shape)
        shape = _const_int_values(dims) if len(dims) == 2 else None
        view = getattr(tile_type, "tile_view", None)
        valid = getattr(view, "valid_shape", None) if view is not None else None
        if shape is not None and valid is not None:
            values = [_const_int_value(dim) for dim in valid]
            static_values = [value for value in values if value is not None and value != -1]
            if all(value is not None and value != -1 for value in values):
                # A statically declared tail block moves only its valid extent.
                shape = values
            elif static_values:
                # Partially dynamic valid shape: the extent is not provable.
                return None
    if shape is None or len(shape) != 2:
        return None
    rows_value, cols_value = shape
    if cols_value != k0 or rows_value < 16 or rows_value % 16:
        return None
    if _resolve_move_address(tile, parser) is None:
        return None
    return rows_value // 16


def _is_move_many_block(tile: Expr, parser: Any = None) -> bool:
    """One block of m whole fractals (16*m rows x k0 columns)."""
    return _move_many_block_fractals(tile, parser) is not None


def _move_many_effective_layout(tile_type) -> "Layout | None":
    """Tile layout, or the 3510 default of its memory space when the type carries none."""
    layout = _tile_layout(tile_type)
    if layout is not None:
        return layout
    memref = getattr(tile_type, "memref", None)
    space = getattr(memref, "memory_space_", None)
    return _DEFAULT_LAYOUTS_3510.get(space) if space is not None else None


def _is_move_many_pair(dst: Expr, src: Expr, parser: Any = None) -> bool:
    """Whether one pair may take part in a merged instruction.

    This is a merge-eligibility test, not an input-validity test: a pair that fails
    it still lowers to a single ``block.move`` (see ``_ir_move_many``).

    The layout check keeps the merged instruction on the non-transpose load path
    (Mat NZ -> Left NZ, Mat ZN -> Right ZN). Any other source/destination layout
    pair needs the separate transposed load (img2colv2 / *_transpose), which a
    plain ``load_cbuf_to_ca/cb`` batch cannot reproduce.
    """
    if not isinstance(dst.type, _IRTileType) or not isinstance(src.type, _IRTileType):
        return False
    dst_mem = getattr(getattr(dst.type, "memref", None), "memory_space_", None)
    src_mem = getattr(getattr(src.type, "memref", None), "memory_space_", None)
    if (src_mem, dst_mem) not in ((MemorySpace.Mat, MemorySpace.Left),
                                  (MemorySpace.Mat, MemorySpace.Right)):
        return False
    if _move_many_effective_layout(dst.type) != _move_many_effective_layout(src.type):
        return False
    if _valid_shape_touched(dst, parser) or _valid_shape_touched(src, parser):
        # The single move follows the runtime valid shape; a merged instruction
        # uses the static block shape, so the two would differ.
        return False
    return _is_move_many_block(dst, parser) and _is_move_many_block(src, parser)


def _side_stride(resolved: "list") -> "int | None":
    """Constant byte stride of one side, or None when it cannot be proven.

    All-static addresses give absolute offsets. All-dynamic ones must share one base
    Expr (the same ``current()`` result); their offsets are view offsets from that base.
    """
    kinds = {item[0] for item in resolved}
    if kinds == {_MOVE_ADDR_STATIC}:
        offsets = [item[2] for item in resolved]
    elif kinds == {_MOVE_ADDR_DYNAMIC}:
        if len({id(item[1]) for item in resolved}) != 1:
            return None
        offsets = [item[2] for item in resolved]
    else:
        return None
    deltas = {later - earlier for earlier, later in zip(offsets, offsets[1:])}
    return deltas.pop() if len(deltas) == 1 else None


def _move_many_run_attrs(run: "list", parser: Any = None) -> "dict[str, int] | None":
    """Attrs for one equidistant run, or None when it cannot become one instruction."""
    if len(run) < 2 or len(run) > _MOVE_MANY_MAX_REPEAT:
        return None
    first_dst, first_src = run[0]
    path = (first_src.type.memref.memory_space_, first_dst.type.memref.memory_space_)
    dtype = first_src.type.dtype
    m_step = _move_many_block_fractals(first_dst, parser)
    for dst, src in run:
        if not _is_move_many_pair(dst, src, parser):
            return None
        if (src.type.memref.memory_space_, dst.type.memref.memory_space_) != path or src.type.dtype != dtype:
            return None
        if (_move_many_block_fractals(dst, parser) != m_step
                or _move_many_block_fractals(src, parser) != m_step):
            return None
    src_resolved = [_resolve_move_address(src, parser) for _dst, src in run]
    dst_resolved = [_resolve_move_address(dst, parser) for dst, _src in run]
    if any(item is None for item in src_resolved) or any(item is None for item in dst_resolved):
        return None
    src_delta = _side_stride(src_resolved)
    dst_delta = _side_stride(dst_resolved)
    if src_delta is None or dst_delta is None:
        return None
    # Merge exactly as written: overlapping destinations are allowed (the hardware
    # iterates k in order, so "later write wins" still holds; verified on 950).
    for delta in (src_delta, dst_delta):
        if delta < 0 or delta % _MOVE_MANY_FRACTAL_BYTES:
            return None
        if delta // _MOVE_MANY_FRACTAL_BYTES > 0xFFFF:
            return None
    return {"count": len(run), "src_stride": src_delta, "dst_stride": dst_delta, "m_step": m_step}


def _split_move_runs(pairs: "list", parser: Any = None) -> "list[list]":
    """Greedily split written-order pairs into equidistant runs.

    A run keeps growing while appending the next pair still yields mergeable attrs;
    otherwise the next pair starts a new run. Runs of length 1 lower to single moves.
    """
    runs = [[pairs[0]]]
    for pair in pairs[1:]:
        if _move_many_run_attrs(runs[-1] + [pair], parser) is not None:
            runs[-1].append(pair)
        else:
            runs.append([pair])
    return runs


def _move_many_offset_fallback(dst: Expr, src: Expr, parser: Any = None) -> "list | None":
    """Offset form for a source sub-view paired with an independent destination.

    A Mat sub-view keeps the parent shape in its IR type, so the plain per-pair
    move would reject the shape mismatch. ``pl.move(dst, parent, [row, col])`` is
    the documented single-Tile way to extract that window, so the fallback stays
    equivalent to what the user could write without the tuple form.
    """
    subview_meta = getattr(parser, "subview_meta", None) if parser is not None else None
    src_view = subview_meta.get(src) if subview_meta else None
    if src_view is None or (subview_meta is not None and dst in subview_meta):
        return None
    src_mem = getattr(getattr(src.type, "memref", None), "memory_space_", None)
    dst_mem = getattr(getattr(dst.type, "memref", None), "memory_space_", None)
    if (src_mem, dst_mem) not in ((MemorySpace.Mat, MemorySpace.Left), (MemorySpace.Mat, MemorySpace.Right)):
        return None
    src_shape = _const_int_values(src.type.shape)
    dst_shape = _const_int_values(dst.type.shape)
    if src_shape is None or dst_shape is None or src_shape == dst_shape:
        return None
    offsets = src_view.args[1]
    if not isinstance(offsets, _ir_core.MakeTuple):
        return None
    return src_view.args[0], list(offsets.elements)


def _ir_move_many(
    self, dst_tile: Expr, src_tile: Expr, offset, acc_to_vec_mode, relu_pre_mode, scale, phase, *,
    transpose, span: Span,
) -> Expr:
    """pl.move(tuple, tuple): group equidistant runs, keep the rest as single moves.

    A run of >=2 consecutive pairs that share one memory path and dtype, are each a
    16x16 fp16/bf16 block with a compile-time address, and have constant source/target
    byte deltas becomes one ``block.move_many`` (one native instruction). Every other
    pair — other shapes, other paths, unprovable addresses — falls back to the existing
    single ``block.move`` path, so the pair form stays equivalent to one ``pl.move``
    per pair and order is preserved.
    """
    if (offset is not None or acc_to_vec_mode is not None or relu_pre_mode is not None
            or scale is not None or phase is not None or transpose is not None):
        raise NotSupported(
            "move: the tuple form does not support offset/acc_to_vec_mode/relu_pre_mode/scale/phase/transpose; "
            "use a single-Tile pl.move for those",
            span=span,
        )
    dsts = list(_to_make_tuple(dst_tile, span).elements)
    srcs = list(_to_make_tuple(src_tile, span).elements)
    if len(dsts) != len(srcs):
        raise InvalidArgument(
            f"move: dst/src sequence lengths differ ({len(dsts)} vs {len(srcs)})", span=span)
    if not dsts:
        raise InvalidArgument("move: the dst/src sequences must not be empty", span=span)

    pairs = list(zip(dsts, srcs))
    for dst, src in pairs:
        if not isinstance(dst.type, _IRTileType) or not isinstance(src.type, _IRTileType):
            raise InvalidType("move: every dst/src sequence element must be a Tile", span=span)

    runs = _split_move_runs(pairs, self)

    calls = []
    for run in runs:
        attrs = _move_many_run_attrs(run, self)
        if attrs is None:
            for dst, src in run:
                fallback = _move_many_offset_fallback(dst, src, self)
                if fallback is None:
                    calls.append(_ir_move(dst, src, span=span))
                    continue
                container, offsets = fallback
                calls.append(_ir_move(dst, container, offset=offsets, span=span))
            continue
        # The batch op must never accept a layout/dtype pair the single-Tile path
        # rejects (e.g. fp16 -> bf16 used to merge because the block shape only
        # pins the c0 width). Fallback pairs keep _ir_move's own gate.
        for dst, src in run:
            _check_layout_dtype("move", src, dst)
        dst_tuple = _ir_core.MakeTuple([dst for dst, _ in run], span)
        src_tuple = _ir_core.MakeTuple([src for _, src in run], span)
        calls.append(_ir_core.create_op_call("block.move_many", [dst_tuple, src_tuple], attrs, span))

    for call in calls[:-1]:
        self.builder.emit(_ir_core.AssignStmt([], call, span))
    return calls[-1]


_IMG2COL_DTYPES: tuple[DataType, ...] = (DataType.FP16, DataType.BF16, DataType.FP32)
_IMG2COL_M_ALIGN = 16
_IMG2COL_MAX_FILTER = 0xFF
_IMG2COL_MAX_STRIDE_DILATION = 63
_IMG2COL_MAX_PAD = 0xFF
_IMG2COL_MAX_CHANNEL = 0xFFFF
_IMG2COL_SRC_LAYOUTS: tuple[Layout, ...] = (Layout.NC1HWC0, Layout.NDC1HWC0)


def _require_config_ints(
        value: Any, name: str, length: int, lower: int, upper: int
) -> tuple[int, ...]:
    """Validate one Img2ColConfig geometry field: ``length`` ints in ``[lower, upper]``."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise InvalidType(
            f"Img2ColConfig {name} must be a list of {length} compile-time integers, got {value!r}."
        )
    if len(value) != length:
        raise InvalidArgument(
            f"Img2ColConfig {name} must contain exactly {length} elements, got {len(value)} ({value!r})."
        )
    for element in value:
        if isinstance(element, bool) or not isinstance(element, int):
            raise InvalidType(
                f"Img2ColConfig {name} must contain integers, got {element!r} "
                f"({type(element).__name__})."
            )
        if not lower <= element <= upper:
            raise InvalidVal(
                f"Img2ColConfig {name} elements must be in [{lower}, {upper}] "
                f"(img2col hardware register width), got {element}."
            )
    return tuple(value)


@dataclass
class Img2ColConfig:
    """Window geometry for ``pl.img2col``.

    kernel/stride/dilation describe the convolution window and stay compile-time
    constants; padding entries are constant ints or runtime integer scalars, and
    pad_value describes the feature-map border fill.
    """

    kernel: Sequence[int]
    stride: Sequence[int]
    dilation: Sequence[int]
    padding: Sequence["int | Expr"]
    pad_value: int = 0

    def __post_init__(self):
        self.kernel = _require_config_ints(self.kernel, "kernel", 2, 1, _IMG2COL_MAX_FILTER)
        self.stride = _require_config_ints(self.stride, "stride", 2, 1, _IMG2COL_MAX_STRIDE_DILATION)
        self.dilation = _require_config_ints(self.dilation, "dilation", 2, 1, _IMG2COL_MAX_STRIDE_DILATION)
        # padding: 4 entries, each a constant int in [0, 255] or a runtime integer
        # scalar. Constants fold to Python ints (range-checked against the img2col
        # hardware register width); runtime expressions stay expressions and are
        # only checked to be integer scalars — their values reach the hardware
        # registers at run time, so the [0, 255] range cannot be enforced here.
        if isinstance(self.padding, (str, bytes)) or not isinstance(self.padding, (list, tuple)):
            raise InvalidType(
                f"Img2ColConfig padding must be a list of 4 integers, got {self.padding!r}."
            )
        if len(self.padding) != 4:
            raise InvalidArgument(
                f"Img2ColConfig padding must contain exactly 4 elements, got {len(self.padding)} ({self.padding!r})."
            )
        self.padding = tuple(
            _require_padding_element(element, f"Img2ColConfig padding[{index}]")
            for index, element in enumerate(self.padding)
        )
        if isinstance(self.pad_value, bool) or not isinstance(self.pad_value, int):
            raise InvalidType(f"Img2ColConfig pad_value must be an integer, got {self.pad_value!r}.")


def _require_padding_element(element: Any, subject: str) -> "int | Expr":
    """One padding entry: a constant int in ``[0, 255]`` or a runtime integer scalar."""
    if isinstance(element, bool) or not isinstance(element, (int, float, Expr)):
        raise InvalidType(
            f"{subject} must contain integers, got {element!r} ({type(element).__name__})."
        )
    expr = element if isinstance(element, Expr) else _normalize_expr(element)
    constant = require_int(expr, subject=subject, lower_bound=0, upper_bound=_IMG2COL_MAX_PAD)
    return constant if constant is not None else expr


def _img2col_out_extent(
        pad_before: int, extent: int, pad_after: int, kernel: int, dilation: int, stride: int
) -> int:
    """Output positions along one axis: floor((in + padL + padR - dilatedK)/s) + 1."""
    dilated = (kernel - 1) * dilation + 1
    return (extent + pad_before + pad_after - dilated) // stride + 1


def _ir_img2col(
        dst_tile: Expr,
        src_tile: Expr,
        /,
        *,
        config: "Img2ColConfig",
        pos_m: Expr,
        pos_k: Expr,
        span: Span | None = None,
) -> Expr:
    """Expand one L1 feature-map window into an L0 matrix.

    dst (Left, NZ) receives [align16(H*W), C1*Kh*Kw*C0] — the forward A-matrix.
    dst (Right, ZN) receives [HoWo, CinHkWk] in the ZN fractal — the dw B-matrix,
    same expansion logic with the result landing in L0B. src is a conv-layout
    TileType holding exactly one window. ``pos_m``/``pos_k`` name the
    window/K enumeration offsets of the generated block, and the four
    config ``padding`` entries ride as operands after them — constants or
    runtime integer scalars feeding the fmatrix pad registers.
    """
    if not isinstance(config, Img2ColConfig):
        raise InvalidType(f"img2col: config must be a pl.Img2ColConfig, got {type(config).__name__}")
    if not isinstance(dst_tile.type, _IRTileType):
        raise InvalidType(f"img2col: dst must be a Tile, got {type(dst_tile.type).__name__}")
    if not isinstance(src_tile.type, _IRTileType):
        raise InvalidType(f"img2col: src must be a Tile, got {type(src_tile.type).__name__}")

    dst_mem = getattr(getattr(dst_tile.type, "memref", None), "memory_space_", None)
    src_mem = getattr(getattr(src_tile.type, "memref", None), "memory_space_", None)
    if dst_mem not in (MemorySpace.Left, MemorySpace.Right):
        raise NotSupported(
            f"img2col: dst must be allocated in Left (L0A) or Right (L0B) memory, got {dst_mem}",
            hint="Declare the destination with target_memory=pl.MemorySpace.Left (forward "
                 "A-matrix) or pl.MemorySpace.Right (dw B-matrix).",
        )
    if src_mem != MemorySpace.Mat:
        raise NotSupported(
            f"img2col: src must be allocated in Mat (L1) memory, got {src_mem}",
            hint="Declare the feature-map window with target_memory=pl.MemorySpace.Mat.",
        )
    dst_layout = _tile_layout(dst_tile.type)
    src_dt = getattr(src_tile.type, "dtype", None)
    dst_dt = getattr(dst_tile.type, "dtype", None)
    require_dtype_in(src_dt, _IMG2COL_DTYPES, subject="img2col")
    require_dtypes_match([dst_dt], src_dt, subject="img2col")

    src_layout = _tile_layout(src_tile.type)
    if src_layout not in _IMG2COL_SRC_LAYOUTS:
        got = src_layout.name if src_layout is not None else "none"
        raise InvalidFormat(
            f"img2col: src must be a conv-layout tile holding one feature-map window — layout "
            f"NC1HWC0 (shape [1, C1, H, W, C0]) or NDC1HWC0 (shape [1, 1, C1, H, W, C0]), got "
            f"layout {got}",
            hint="Declare the window with layout=pl.NC1HWC0 (or pl.NDC1HWC0) and "
                 "target_memory=pl.MemorySpace.Mat.",
        )

    kh, kw = config.kernel
    sh, sw = config.stride
    dh, dw = config.dilation
    # Re-validated on the op build path (the config also checks on construction);
    # runtime scalars survive as operands while constants fold back to ints.
    pads = tuple(
        _require_padding_element(element, f"img2col: padding[{index}]")
        for index, element in enumerate(config.padding)
    )

    src_shape = _static_shape_ints(src_tile.type.shape, "img2col: src")
    expected_rank = 5 if src_layout == Layout.NC1HWC0 else 6
    if len(src_shape) != expected_rank:
        raise InvalidShape(
            f"img2col: src shape must be rank {expected_rank} for layout {src_layout.name}, "
            f"got rank {len(src_shape)} (shape {src_shape})"
        )
    n, d, c1, fmap_h, fmap_w, c0 = (
        src_shape if expected_rank == 6 else (src_shape[0], 1, *src_shape[1:])
    )

    if n != 1:
        raise InvalidShape(
            f"img2col: src must hold exactly one feature-map window (N=1), got N={n}; "
            f"declare one window per tile and iterate with multiple tiles"
        )
    if d != 1:
        raise InvalidShape(
            f"img2col: src must hold exactly one feature-map window per call (D=1 for NDC1HWC0), "
            f"got D={d}; the D loop is caller-side — declare one tile per d-slice"
        )
    expected_c0 = _conv_c0_elems(src_dt)
    if c0 != expected_c0:
        raise InvalidShape(
            f"img2col: src C0 ({c0}) must equal 32B / element size = {expected_c0} for dtype {src_dt}"
        )
    channel_size = c1 * c0
    if not 1 <= channel_size <= _IMG2COL_MAX_CHANNEL:
        raise InvalidShape(
            f"img2col: src channel depth C1 * C0 must be in "
            f"[1, {_IMG2COL_MAX_CHANNEL}] (img2col hardware register width), got {channel_size}"
        )

    require_int(pos_m, subject="img2col: pos_m", lower_bound=0)
    require_int(pos_k, subject="img2col: pos_k", lower_bound=0)

    if dst_mem == MemorySpace.Left and dst_layout != Layout.NZ:
        raise NotSupported(
            f"img2col: a Left (L0A) destination must carry the NZ fractal layout, got layout "
            f"{dst_layout.name if dst_layout is not None else 'none'}",
            span=span,
        )
    if dst_mem == MemorySpace.Right and dst_layout != Layout.ZN:
        raise NotSupported(
            f"img2col: a Right (L0B) destination must carry the ZN fractal layout, got layout "
            f"{dst_layout.name if dst_layout is not None else 'none'}",
            span=span,
            hint="Declare the destination with layout=pl.ZN (shape [HoWo, Cin*Kh*Kw]).",
        )

    return _ir_core.create_op_call(
        "block.img2col",
        # padding rides as operands (like pos_m/pos_k): constants fold to
        # ConstInt, runtime scalars reach the fmatrix pad registers at run time.
        [dst_tile, src_tile, pos_m, pos_k, *(_normalize_expr(pad) for pad in pads)],
        {
            "kernel_h": kh,
            "kernel_w": kw,
            "stride_h": sh,
            "stride_w": sw,
            "dilation_h": dh,
            "dilation_w": dw,
            "pad_value": config.pad_value,
            "fmap_h": fmap_h,
            "fmap_w": fmap_w,
            "channel_size": channel_size,
        },
        span or _span(),
    )


def _normalize_2d_sequence(value: Any, parameter: str, span: Span) -> tuple[Expr, Expr]:
    sequence = _to_make_tuple(value, span)
    if len(sequence.elements) != 2:
        raise InvalidArgument(f"{parameter} must contain exactly 2 elements")
    return sequence.elements[0], sequence.elements[1]


def _ir_insert(
    dst_tile: Expr,
    src_tile: Expr,
    offset: Expr,
    *,
    span: Span | None = None,
    relu_pre_mode: ReluPreMode | None = None,
    scale: Any = None,
    phase: STPhase | None = None,
) -> Expr:
    actual_span = span or _span()
    if phase is not None:
        require_enum(phase, STPhase, subject="insert: phase")

    dst_mem = getattr(getattr(dst_tile.type, "memref", None), "memory_space_", None)
    src_mem = getattr(getattr(src_tile.type, "memref", None), "memory_space_", None)
    if (scale is not None or relu_pre_mode is not None or phase is not None) and not (
        src_mem == MemorySpace.Acc and dst_mem == MemorySpace.Mat
    ):
        raise NotSupported("insert: scale, relu_pre_mode, and phase are only supported for Acc-to-Mat inserts")
    row, col = _normalize_2d_sequence(offset, "offset", actual_span)
    dst_shape = dst_tile.type.shape
    if _is_fractal_transpose(_tile_layout(dst_tile.type), _tile_layout(src_tile.type)):
        dst_shape = dst_shape[::-1]
    _validate_offsets("insert", [row, col], dst_shape)
    pre_quant_scalar, fp_tile = _resolve_scale_param(scale)
    _check_layout_dtype("insert", src_tile, dst_tile, quant=pre_quant_scalar is not None or fp_tile is not None)
    _validate_move_insert_fractal("insert", src_tile, dst_tile)
    _validate_transfer_offset_alignment("insert", "insert", src_tile, dst_tile, (row, col))

    kwargs: dict[str, Any] = {}
    if relu_pre_mode is not None:
        kwargs["relu_pre_mode"] = relu_pre_mode
    if phase is not None:
        kwargs["phase"] = phase
    args = [dst_tile, src_tile, row, col]
    if fp_tile is not None:
        args.append(fp_tile)
    elif pre_quant_scalar is not None:
        args.append(pre_quant_scalar)
    return _ir_core.create_op_call("block.insert", args, kwargs, actual_span)


def _check_scalar_access_supported(op_name: str, container: Expr) -> None:
    """Validate the container constraints for scalar getval/setval access."""
    tile_type = container.type
    if isinstance(tile_type, _IRTileType):
        memref = getattr(tile_type, "memref", None)
        memory_space = getattr(memref, "memory_space_", None)
        if memory_space is not None and memory_space != MemorySpace.Vec:

            raise InvalidOperation(
                f"{op_name}: Tile element access requires a Vec-memory Tile (UB), got {memory_space.name}",
                parser_retry=True,
            )

    require_scalar_dtype(
        container.type.dtype, subject=f"{op_name} does not support container",
    )


def _validate_load_operands(
    out: Expr,
    tensor: Expr,
    tile_dims: list[int] | None,
    op_name: str,
) -> tuple[list[Any], list[int] | None, Any | None]:
    if not isinstance(out.type, _ir_core.TileType):
        raise InvalidType(f"{op_name}: dst must be a Tile, got {type(out.type).__name__}")
    dst_mem = getattr(getattr(out.type, "memref", None), "memory_space", None)
    if dst_mem is not None and dst_mem not in (_ir_core.MemorySpace.Vec, _ir_core.MemorySpace.Mat):
        raise InvalidOperation(f"{op_name}: dst tile must be in Vec (UB) or Mat (L1) memory, got {dst_mem.name}")

    if not isinstance(tensor.type, _ir_core.TensorType):
        raise InvalidType(f"{op_name}: src must be a Tensor, got {type(tensor.type).__name__}")

    tensor_ndim = len(tensor.type.shape)
    tile_shape = list(out.type.shape)
    tile_dims, access_size = _validate_tile_dims(tile_dims, tensor_ndim, tile_shape, op_name)
    return tile_shape, tile_dims, access_size


def _has_unit_last_axis(shape: "Sequence[int] | _ir_core.MakeTuple") -> bool:
    """Whether the tile's innermost dimension is statically 1."""
    return _static_last_axis(shape) == 1


def _validate_load_stride(
    out: Expr, tensor: Expr, tile_dims: list[int] | None, is_transpose: bool, op_name: str
) -> None:
    """Ordinary ND loads copy a contiguous burst, not a strided gather."""
    view = tensor.type.tensor_view
    if view is None or view.layout != Layout.ND or not view.stride:
        return
    if _tile_layout(out.type) in (Layout.ZZ, Layout.NN):
        return  # MX scale loads use a separate physical phase axis.
    if tile_dims is not None and len(tile_dims) != 2:
        return  # Merged-row loads have their own validation.

    axis = 0 if tile_dims is None else tile_dims[-1]
    # Match codegen's DN single-column access: its burst runs along rows.
    if tile_dims is not None and not is_transpose and _has_unit_last_axis(out.type.shape):
        axis = tile_dims[0]
    stride = _const_int_value(view.stride[axis])
    if stride is not None and stride != 1:
        raise InvalidArgument(
            f"{op_name}: ND loads require a stride of 1 "
            f"on contiguous axis {axis}, got {stride}"
        )


def _validate_merged_row_load(
    out: Expr, tensor: Expr, tile_dims, op_name: str, order: list[int] | None = None
) -> "int | None":
    """Validate the merged-row form of ``load``: ``order`` names 3 tensor axes for a rank-2 Tile.

    The Tile's row index is then the flattening of two tensor axes,
    ``row = i_outer * inner + i_inner`` -- which is what lets a Tensor [B, S, N, G, D] feed a
    matmul that wants (S, G) as one axis. 3510's nd2nz DMA issues it as ``ndNum`` ND matrices of
    ``inner`` rows each, through TLOAD. This returns ``inner``,
    or None when the call is the ordinary 2-axis form.

    Two spellings are accepted, and the dst Tile says which one is meant:

      ``order=[1, 3, 4]``  ascending, NZ dst [merged, cols] -- the operand as nd2nz writes it.
      ``order=[4, 3, 1]``  the exact reverse, ZN dst [cols, merged] -- the transposed operand.

    The reversed spelling is not a different transfer: nd2nz cannot transpose, and it does not
    have to. An NZ [M, K] tile and a ZN [K, M] tile at one address are the *same bytes* -- with
    the fractal's inner extents swapped by the layout (NZ: InnerRows R0, InnerCols C0; ZN: the
    reverse), both offsets reduce to ``M*C0*(c/C0) + C0*r + (c % C0)`` -- so the DMA is issued
    unchanged and only the destination's label differs. The Mat->L0 move then realizes the
    transpose. That is why the reverse is the whole-list flip, matching the 2-axis convention
    where ``order=[1, 0]`` means the transpose of ``order=[0, 1]``: it names the transpose of
    what the ascending order loads, so the merged axis still runs (outer, inner) along it.

    ``order`` is the caller's list before ``_resolve_order`` sorted it. The sorted form is not
    enough here: sorting maps [1, 4, 3], [1, 3, 4] and [4, 3, 1] onto the same ``tile_dims``,
    and they mean three different things (a different column axis, and the two spellings above),
    so validating the sorted list would accept [1, 4, 3] and silently transfer another one's
    data.
    """
    if tile_dims is None or len(tile_dims) != 3:
        return None

    if out.type.dtype != tensor.type.dtype:
        raise InvalidType(f"{op_name}: dtype mismatch between dst tile and src tensor")
    if int(tensor.type.dtype.get_bit()) not in (8, 16, 32):
        raise InvalidType(f"{op_name}: merged-row loads require 8, 16 or 32-bit elements")
    view = getattr(tensor.type, "tensor_view", None)
    if view is not None and view.stride and _const_int_value(view.stride[-1]) != 1:
        raise InvalidArgument(f"{op_name}: merged-row loads require a compile-time column stride of 1")

    tile_shape = list(out.type.shape)
    if len(tile_shape) != 2:
        raise InvalidArgument(
            f"{op_name}: a 3-axis order merges two tensor axes into the Tile's row axis, so the "
            f"Tile must be rank 2, got shape {tile_shape}"
        )

    ascending = sorted(tile_dims)
    raw_order = list(order) if order is not None else ascending
    is_transposed = raw_order == ascending[::-1]
    if raw_order != ascending and not is_transposed:
        raise InvalidArgument(
            f"{op_name}: a merged-row order must be ascending, or its exact reverse for a "
            f"transposed operand, got {raw_order}. nd2nz writes the two merged axes to the "
            f"Tile's rows and the Tensor's innermost axis to its columns; any other permutation "
            f"names a column axis it cannot walk. Use {ascending} for [merged, cols] into an NZ "
            f"Tile, or {ascending[::-1]} for the transpose, [cols, merged] into a ZN Tile."
        )

    dst_mem = getattr(getattr(out.type, "memref", None), "memory_space", None)
    if dst_mem is not None and dst_mem != _ir_core.MemorySpace.Mat:
        raise InvalidArgument(
            f"{op_name}: merged-row loads currently require a Mat (L1) destination, got {dst_mem.name}. "
            f"For Vec (UB), load the selected data into a packed tile before using pl.reinterpret; "
            f"reinterpret alone does not gather noncontiguous GM data."
        )

    dst_layout = _tile_layout(out.type)
    if _hw_attr(out.type.hardware_info, "fractal") not in (None, 512):
        raise InvalidFormat(f"{op_name}: merged-row loads require a 512-byte fractal")
    if is_transposed:
        # The transposed spelling is the same DMA into the same bytes under the other label, so
        # the Tile must carry that label: NZ's transpose pair, with the shape reversed to match.
        if dst_layout != Layout.ZN:
            raise InvalidArgument(
                f"{op_name}: the reversed merged order {raw_order} loads the transposed operand, "
                f"so the dst tile must be the ZN alias of the NZ tile {ascending} would fill: "
                f"shape [cols, merged] and layout=pl.ZN, got shape {tile_shape} and layout "
                f"{dst_layout.name if dst_layout is not None else None}. The bytes are identical "
                f"either way -- only the label decides which orientation the Mat->L0 move reads."
            )
    elif dst_layout != Layout.NZ:
        raise InvalidFormat(f"{op_name}: a 3-axis order requires an NZ dst tile (the nd2nz destination layout)")

    tensor_ndim = len(tensor.type.shape)
    if tile_dims[2] != tensor_ndim - 1:
        raise InvalidArgument(
            f"{op_name}: a 3-axis order's last axis must be the Tensor's innermost axis "
            f"({tensor_ndim - 1}), got {tile_dims[2]}: nd2nz reads each row as contiguous elements "
            f"and has no column stride"
        )

    # The merged axis is the Tile's rows as nd2nz writes them -- the ZN alias reverses the shape,
    # so it is that Tile's columns.
    merged_dim = tile_shape[1] if is_transposed else tile_shape[0]
    rows = _const_int_value(merged_dim)
    if rows is None:
        raise InvalidShape(f"{op_name}: a 3-axis order needs a compile-time Tile row count, got {merged_dim}")
    if not 0 < rows <= 0xFFFF:
        raise InvalidShape(f"{op_name}: nd2nz destination row stride is 16-bit; got {rows} merged rows")

    inner = _const_int_value(tensor.type.shape[tile_dims[1]])
    if inner is None:
        # Keep a dynamic middle extent for lowering. It splits the runtime valid
        # region into complete matrices and an optional partial final matrix.
        return -1
    if inner <= 0:
        raise InvalidArgument(
            f"{op_name}: a 3-axis order's middle axis {tile_dims[1]} must have a positive extent, got {inner}"
        )
    # Lowering splits the valid merged extent for static and dynamic inner extents alike.
    # An inner extent larger than the tile is clipped by TLOAD lowering, so it need not fit
    # the DMA's 16-bit nValue field. Defer extents exceeding the int attribute to the source
    # type instead of narrowing them before that normalization.
    if inner > 0x7FFFFFFF:
        return -1
    return inner


def _build_store_kwargs(
    *,
    relu_pre_mode: ReluPreMode | None,
    tile_dims: list[int] | None,
    tensor_ndim: int,
    tile_ndim: int,
    atomic: AtomicType,
    phase: STPhase | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if relu_pre_mode is not None:
        kwargs["relu_pre_mode"] = relu_pre_mode
    if tile_dims is not None:
        default_tile_dims = list(range(tensor_ndim - tile_ndim, tensor_ndim))
        if tile_dims != default_tile_dims:
            kwargs["tile_dims"] = tile_dims
    if atomic != AtomicType.AtomicNone:
        kwargs["atomic"] = atomic
    if phase is not None:
        kwargs["phase"] = phase
    return kwargs
# init_output fills GM through a flat [1, numel] view, so only the element width
# matters: the doc-supported b8/b16/b32/b64 integer and float types.
_INIT_OUTPUT_DTYPES: tuple[DataType, ...] = (
    DataType.UINT8, DataType.INT8,
    DataType.UINT16, DataType.INT16, DataType.BF16, DataType.FP16,
    DataType.UINT32, DataType.INT32, DataType.FP32,
    DataType.UINT64, DataType.INT64,
)
# pto-isa SetAtomicAdd checks the destination GM element type.
_STORE_ATOMIC_ADD_DTYPES: tuple[DataType, ...] = (
    DataType.INT8,
    DataType.FP16, DataType.BF16, DataType.INT16,
    DataType.FP32, DataType.INT32,
)


def _resolve_order(
    order: list[int] | None,
    tensor_ndim: int,
    tile_ndim: int,
    op_name: str,
) -> tuple[list[int], bool]:
    """Resolve the ``order`` kwarg into ``(tile_dims, is_transpose)``.

    ``order`` maps each Tile dimension to a Tensor axis (absolute index).
    Ascending order means no transposition; descending order means transposition
    (DN layout). Internally we decompose into ``tile_dims`` (sorted ascending,
    consumed by C++ codegen) and ``is_transpose`` (bool, consumed by codegen).
    """
    if order is None:
        if tensor_ndim == 1:
            return None, False
        order = list(range(tensor_ndim - tile_ndim, tensor_ndim))
    is_transpose = len(order) >= 2 and order[0] > order[1]
    tile_dims = sorted(order)
    return tile_dims, is_transpose


def _validate_rank1_tensor_tile_shape(tile_shape: list[Any], op_name: str) -> Any:
    shape_values = [_const_int_value(dim) for dim in tile_shape]
    if 1 not in shape_values:
        raise InvalidShape(
            f"{op_name}: rank-1 Tensor requires a rank-2 Tile with one dimension equal to 1, "
            f"got Tile shape {shape_values}"
        )

    access_size = tile_shape[0] if shape_values[1] == 1 else tile_shape[1]
    return access_size


def _validate_tile_dims(
    tile_dims: list[int] | None,
    tensor_ndim: int,
    tile_shape: list[Any],
    op_name: str,
) -> tuple[list[int] | None, Any | None]:
    if tensor_ndim == 1:
        if tile_dims is not None:
            raise InvalidArgument(
                f"{op_name}: order is not supported for rank-1 Tensors (the axis mapping is "
                f"expressed by the Tile shape), got {tile_dims}"
            )
        access_size = _validate_rank1_tensor_tile_shape(tile_shape, op_name)
        return None, access_size

    tile_ndim = len(tile_shape)
    if (tile_dims is not None and len(tile_dims) != tile_ndim
            and not (op_name == "load" and tile_ndim == 2 and len(tile_dims) == 3)):
        expected = f"{tile_ndim} axes"
        if op_name == "load" and tile_ndim == 2:
            expected += " (or 3 axes for a merged-row load)"
        raise InvalidShape(
            f"{op_name}: order must name {expected}, got {tile_dims}; omit order to use the default mapping"
        )

    if tile_dims is None:
        tile_dims = list(range(tensor_ndim - tile_ndim, tensor_ndim))
    if len(set(tile_dims)) != len(tile_dims):
        raise InvalidShape(f"{op_name}: order axes must be unique, got {tile_dims}")
    for dim in tile_dims:
        if dim < 0 or dim >= tensor_ndim:
            raise InvalidShape(f"{op_name}: order axis {dim} is out of range for Tensor rank {tensor_ndim}")
    return tile_dims, None


def _ir_getval(
    container: Expr, offset: Expr, *, preserve_dtype: bool = False, span: Span | None = None
) -> Expr:
    actual_span = span or _span()
    _ctype = container.type
    if not isinstance(_ctype, (_ir_core.TileType, _ir_core.TensorType)):

        raise InvalidVal(
            f"getval: 'container' must be a Tile or Tensor, got {type(_ctype).__name__}",
            hint="getval reads a scalar from a Tile/Tensor slot; to access a struct/tiling "
            "field, use attribute access (e.g. tiling.axis1) instead.",
            parser_retry=True,
        )
    _check_scalar_access_supported("getval", container)
    kwargs = {"preserve_dtype": True} if preserve_dtype else {}
    return _ir_core.create_op_call("block.getval", [container, offset], kwargs, actual_span)


def _ir_setval(container: Expr, offset: Expr, value: Expr, *, span: Span | None = None) -> Expr:
    actual_span = span or _span()
    _ctype = container.type
    if not isinstance(_ctype, (_ir_core.TileType, _ir_core.TensorType)):

        raise InvalidVal(
            f"setval: 'container' must be a Tile or Tensor, got {type(_ctype).__name__}",
            hint="setval writes a scalar into a Tile/Tensor slot; to write a struct/tiling "
            "field, use attribute assignment (e.g. tiling.axis1 = ...) instead.",
            parser_retry=True,
        )
    _check_scalar_access_supported("setval", container)
    from pypto_pro.language.parser.diagnostics import check_const_expr_fits_dtype

    check_const_expr_fits_dtype(value, container.type.dtype, api="pl.setval")
    return _ir_core.create_op_call("block.setval", [container, offset, value], {}, actual_span)


def _effective_gm_layout(type_: "_IRTileType | _ir_core.TensorType", is_transpose: bool) -> "Layout":
    """Effective GM layout for load: NZ declaration wins, else order decides (降序→DN, 否则 ND)."""
    declared = _operand_layout(type_)
    if declared == Layout.NZ or declared in HF4_SCALE_LAYOUTS:
        return declared
    return Layout.DN if is_transpose else Layout.ND

@op_impl("array")
def _build_array(self, size: Expr, /, *, type: DataType | type, span: Span) -> Expr:
    """Declare ``pl.array(size, type=...)``"""
    if isinstance(size, _ir_core.MakeTuple):
        dims = require_const_int_list(size, subject="pl.array() size", lower_bound=1, min_length=1)
    else:
        dims = [require_const_int(size, subject="pl.array() size", lower_bound=1)]

    if isinstance(type, DataType):
        require_scalar_dtype(type, subject="pl.array() element")
        element_type = _ir_core.ScalarType(type)
    else:
        # Lazy: language.typing.struct pulls in the language package while ir.op initializes.
        from ...language.typing.struct import _struct_type_of
        element_type = _struct_type_of(type)
        if element_type is None:
            raise InvalidType(
                f"pl.array() type must be a scalar dtype or @pl.struct class, got {type!r}",
                span=span,
            )
    array_type = element_type
    for dim in reversed(dims):
        array_type = _ir_core.ArrayType(array_type, dim)
    return self._declare_array_storage(array_type, span)


# Data movement dtype and layout combinations.
_ANY_LAYOUT = object()

# Layout/dtype combinations shared by TMOV and TEXTRACT (3510/9201).
_MOVE_EXTRACT_COMMON_COMBOS = (
    # Mat -> Left.
    ("Mat", "Left", Layout.NZ, Layout.NZ, DataType.INT8, DataType.INT8),
    ("Mat", "Left", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Mat", "Left", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Mat", "Left", Layout.NZ, Layout.NZ, DataType.HF8, DataType.HF8),
    ("Mat", "Left", Layout.NZ, Layout.NZ, DataType.FP16, DataType.FP16),
    ("Mat", "Left", Layout.NZ, Layout.NZ, DataType.BF16, DataType.BF16),
    ("Mat", "Left", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP32),
    ("Mat", "Left", Layout.NZ, Layout.NZ, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Mat", "Left", Layout.NZ, Layout.NZ, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Mat", "Left", Layout.ND, Layout.NZ, DataType.INT8, DataType.INT8),
    ("Mat", "Left", Layout.ND, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Mat", "Left", Layout.ND, Layout.NZ, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Mat", "Left", Layout.ND, Layout.NZ, DataType.HF8, DataType.HF8),
    ("Mat", "Left", Layout.ND, Layout.NZ, DataType.FP16, DataType.FP16),
    ("Mat", "Left", Layout.ND, Layout.NZ, DataType.BF16, DataType.BF16),
    ("Mat", "Left", Layout.ND, Layout.NZ, DataType.FP32, DataType.FP32),
    ("Mat", "Left", Layout.ND, Layout.NZ, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Mat", "Left", Layout.ND, Layout.NZ, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Mat", "Left", Layout.ZN, Layout.NZ, DataType.INT8, DataType.INT8),
    ("Mat", "Left", Layout.ZN, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Mat", "Left", Layout.ZN, Layout.NZ, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Mat", "Left", Layout.ZN, Layout.NZ, DataType.HF8, DataType.HF8),
    ("Mat", "Left", Layout.ZN, Layout.NZ, DataType.FP16, DataType.FP16),
    ("Mat", "Left", Layout.ZN, Layout.NZ, DataType.BF16, DataType.BF16),
    ("Mat", "Left", Layout.ZN, Layout.NZ, DataType.FP32, DataType.FP32),
    ("Mat", "Left", Layout.ZN, Layout.NZ, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Mat", "Left", Layout.ZN, Layout.NZ, DataType.FP4E2M1, DataType.FP4E2M1),
    # Mat -> Right.
    ("Mat", "Right", Layout.NZ, Layout.ZN, DataType.INT8, DataType.INT8),
    ("Mat", "Right", Layout.NZ, Layout.ZN, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Mat", "Right", Layout.NZ, Layout.ZN, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Mat", "Right", Layout.NZ, Layout.ZN, DataType.HF8, DataType.HF8),
    ("Mat", "Right", Layout.NZ, Layout.ZN, DataType.FP16, DataType.FP16),
    ("Mat", "Right", Layout.NZ, Layout.ZN, DataType.BF16, DataType.BF16),
    ("Mat", "Right", Layout.NZ, Layout.ZN, DataType.FP32, DataType.FP32),
    ("Mat", "Right", Layout.NZ, Layout.ZN, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Mat", "Right", Layout.NZ, Layout.ZN, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Mat", "Right", Layout.ZN, Layout.ZN, DataType.INT8, DataType.INT8),
    ("Mat", "Right", Layout.ZN, Layout.ZN, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Mat", "Right", Layout.ZN, Layout.ZN, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Mat", "Right", Layout.ZN, Layout.ZN, DataType.HF8, DataType.HF8),
    ("Mat", "Right", Layout.ZN, Layout.ZN, DataType.FP16, DataType.FP16),
    ("Mat", "Right", Layout.ZN, Layout.ZN, DataType.BF16, DataType.BF16),
    ("Mat", "Right", Layout.ZN, Layout.ZN, DataType.FP32, DataType.FP32),
    ("Mat", "Right", Layout.ZN, Layout.ZN, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Mat", "Right", Layout.ZN, Layout.ZN, DataType.FP4E2M1, DataType.FP4E2M1),
    # Mat -> ScaleLeft.
    ("Mat", "ScaleLeft", Layout.ZZ, Layout.ZZ, DataType.INT8, DataType.INT8),
    ("Mat", "ScaleLeft", Layout.ZZ, Layout.ZZ, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Mat", "ScaleLeft", Layout.ZZ, Layout.ZZ, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Mat", "ScaleLeft", Layout.ZZ, Layout.ZZ, DataType.HF8, DataType.HF8),
    ("Mat", "ScaleLeft", Layout.ZZ, Layout.ZZ, DataType.FP16, DataType.FP16),
    ("Mat", "ScaleLeft", Layout.ZZ, Layout.ZZ, DataType.BF16, DataType.BF16),
    ("Mat", "ScaleLeft", Layout.ZZ, Layout.ZZ, DataType.FP32, DataType.FP32),
    ("Mat", "ScaleLeft", Layout.ZZ, Layout.ZZ, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Mat", "ScaleLeft", Layout.ZZ, Layout.ZZ, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Mat", "ScaleLeft", Layout.ZZ, Layout.ZZ, DataType.FP8E8M0, DataType.FP8E8M0),

    # Mat -> ScaleRight.
    ("Mat", "ScaleRight", Layout.NN, Layout.NN, DataType.INT8, DataType.INT8),
    ("Mat", "ScaleRight", Layout.NN, Layout.NN, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Mat", "ScaleRight", Layout.NN, Layout.NN, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Mat", "ScaleRight", Layout.NN, Layout.NN, DataType.HF8, DataType.HF8),
    ("Mat", "ScaleRight", Layout.NN, Layout.NN, DataType.FP16, DataType.FP16),
    ("Mat", "ScaleRight", Layout.NN, Layout.NN, DataType.BF16, DataType.BF16),
    ("Mat", "ScaleRight", Layout.NN, Layout.NN, DataType.FP32, DataType.FP32),
    ("Mat", "ScaleRight", Layout.NN, Layout.NN, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Mat", "ScaleRight", Layout.NN, Layout.NN, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Mat", "ScaleRight", Layout.NN, Layout.NN, DataType.FP8E8M0, DataType.FP8E8M0),

    # Vec -> Vec.
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.FP8E8M0, DataType.FP8E8M0),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.HF8, DataType.HF8),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.INT8, DataType.INT8),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.FP16, DataType.FP16),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.BF16, DataType.BF16),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.FP32, DataType.FP32),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.INT32, DataType.INT32),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E8M0, DataType.FP8E8M0),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.HF8, DataType.HF8),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.INT8, DataType.INT8),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.FP16, DataType.FP16),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.BF16, DataType.BF16),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP32),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.INT32, DataType.INT32),

    # Vec -> Mat is a physical copy; the destination layout does not select a conversion path.
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.INT8, DataType.INT8),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.HF8, DataType.HF8),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.FP16, DataType.FP16),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.BF16, DataType.BF16),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.FP32, DataType.FP32),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.FP8E8M0, DataType.FP8E8M0),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.INT8, DataType.INT8),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.HF8, DataType.HF8),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.FP16, DataType.FP16),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.BF16, DataType.BF16),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.FP32, DataType.FP32),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.FP8E8M0, DataType.FP8E8M0),

    # Acc -> Vec.
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.FP32, DataType.FP16),
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.FP32, DataType.BF16),
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.FP32, DataType.FP32),
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.INT32, DataType.INT32),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP16),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.BF16),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP32),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.INT32, DataType.INT32),

    # Acc -> Mat.
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP32),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP16),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.BF16),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.INT32, DataType.INT32),
)

_MOVE_COMBOS = (
    *_MOVE_EXTRACT_COMMON_COMBOS,

    # Additional layout/dtype combinations supported only by TMOV.
    # Mat -> Left/Right layouts rejected by TEXTRACT.
    ("Mat", "Left", Layout.ZZ, Layout.NZ, DataType.INT8, DataType.INT8),
    ("Mat", "Left", Layout.ZZ, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Mat", "Left", Layout.ZZ, Layout.NZ, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Mat", "Left", Layout.ZZ, Layout.NZ, DataType.HF8, DataType.HF8),
    ("Mat", "Left", Layout.ZZ, Layout.NZ, DataType.FP16, DataType.FP16),
    ("Mat", "Left", Layout.ZZ, Layout.NZ, DataType.BF16, DataType.BF16),
    ("Mat", "Left", Layout.ZZ, Layout.NZ, DataType.FP32, DataType.FP32),
    ("Mat", "Left", Layout.ZZ, Layout.NZ, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Mat", "Left", Layout.ZZ, Layout.NZ, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Mat", "Right", Layout.ND, Layout.ZN, DataType.INT8, DataType.INT8),
    ("Mat", "Right", Layout.ND, Layout.ZN, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Mat", "Right", Layout.ND, Layout.ZN, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Mat", "Right", Layout.ND, Layout.ZN, DataType.HF8, DataType.HF8),
    ("Mat", "Right", Layout.ND, Layout.ZN, DataType.FP16, DataType.FP16),
    ("Mat", "Right", Layout.ND, Layout.ZN, DataType.BF16, DataType.BF16),
    ("Mat", "Right", Layout.ND, Layout.ZN, DataType.FP32, DataType.FP32),
    ("Mat", "Right", Layout.ND, Layout.ZN, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Mat", "Right", Layout.ND, Layout.ZN, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Mat", "Right", Layout.ZZ, Layout.ZN, DataType.INT8, DataType.INT8),
    ("Mat", "Right", Layout.ZZ, Layout.ZN, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Mat", "Right", Layout.ZZ, Layout.ZN, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Mat", "Right", Layout.ZZ, Layout.ZN, DataType.HF8, DataType.HF8),
    ("Mat", "Right", Layout.ZZ, Layout.ZN, DataType.FP16, DataType.FP16),
    ("Mat", "Right", Layout.ZZ, Layout.ZN, DataType.BF16, DataType.BF16),
    ("Mat", "Right", Layout.ZZ, Layout.ZN, DataType.FP32, DataType.FP32),
    ("Mat", "Right", Layout.ZZ, Layout.ZN, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Mat", "Right", Layout.ZZ, Layout.ZN, DataType.FP4E2M1, DataType.FP4E2M1),

    # Acc -> Vec DN layout rejected by TEXTRACT.
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.FP32, DataType.FP16),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.FP32, DataType.BF16),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.FP32, DataType.FP32),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.INT32, DataType.INT32),

    # Mat -> Bias.
    ("Mat", "Bias", _ANY_LAYOUT, Layout.ND, DataType.INT32, DataType.INT32),
    ("Mat", "Bias", _ANY_LAYOUT, Layout.ND, DataType.FP32, DataType.FP32),
    ("Mat", "Bias", _ANY_LAYOUT, Layout.ND, DataType.FP16, DataType.FP32),
    ("Mat", "Bias", _ANY_LAYOUT, Layout.ND, DataType.BF16, DataType.FP32),

    # Mat -> Scaling.
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.FP8E4M3FN, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.FP8E4M3FN, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.FP8E5M2, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.FP8E5M2, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.FP8E8M0, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.FP8E8M0, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.FP4E2M1, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.FP4E2M1, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.FP4E1M2, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.FP4E1M2, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.HF8, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.HF8, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.INT8, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.INT8, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.FP16, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.FP16, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.BF16, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.BF16, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.INT16, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.INT16, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.FP32, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.FP32, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.INT32, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.INT32, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.INT64, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.INT64, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.UINT8, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.UINT8, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.UINT16, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.UINT16, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.UINT32, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.UINT32, DataType.UINT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.UINT64, DataType.INT64),
    ("Mat", "Scaling", _ANY_LAYOUT, _ANY_LAYOUT, DataType.UINT64, DataType.UINT64),

    # Vec -> Vec.
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.INT16, DataType.INT16),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.UINT8, DataType.UINT8),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.UINT16, DataType.UINT16),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.UINT32, DataType.UINT32),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.INT16, DataType.INT16),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.UINT8, DataType.UINT8),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.UINT16, DataType.UINT16),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.UINT32, DataType.UINT32),
    ("Vec", "Vec", Layout.ND, Layout.NZ, DataType.INT8, DataType.INT8),
    ("Vec", "Vec", Layout.ND, Layout.NZ, DataType.UINT8, DataType.UINT8),
    ("Vec", "Vec", Layout.ND, Layout.NZ, DataType.INT32, DataType.INT32),
    ("Vec", "Vec", Layout.ND, Layout.NZ, DataType.FP16, DataType.FP16),
    ("Vec", "Vec", Layout.ND, Layout.NZ, DataType.BF16, DataType.BF16),
    ("Vec", "Vec", Layout.ND, Layout.NZ, DataType.FP32, DataType.FP32),
    ("Vec", "Vec", Layout.ND, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Vec", "Vec", Layout.ND, Layout.NZ, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Vec", "Vec", Layout.ND, Layout.NZ, DataType.HF8, DataType.HF8),
    ("Vec", "Vec", Layout.ND, Layout.NZ, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Vec", "Vec", Layout.ND, Layout.NZ, DataType.FP4E2M1, DataType.FP4E2M1),

    # Acc -> Mat.
    ("Acc", "Mat", Layout.NZ, Layout.ND, DataType.FP32, DataType.FP32),
    ("Acc", "Mat", Layout.NZ, Layout.ND, DataType.FP32, DataType.FP16),
    ("Acc", "Mat", Layout.NZ, Layout.ND, DataType.FP32, DataType.BF16),
    ("Acc", "Mat", Layout.NZ, Layout.ND, DataType.INT32, DataType.INT32),
    ("Acc", "Mat", Layout.NZ, Layout.DN, DataType.FP32, DataType.FP32),
    ("Acc", "Mat", Layout.NZ, Layout.DN, DataType.FP32, DataType.FP16),
    ("Acc", "Mat", Layout.NZ, Layout.DN, DataType.FP32, DataType.BF16),
    ("Acc", "Mat", Layout.NZ, Layout.DN, DataType.INT32, DataType.INT32),
)


_MOVE_QUANT_COMBOS = (
    # Acc -> Vec, scalar/vector quantized.
    # Supported quantized dtype conversions:
    # FP32 -> INT8 / UINT8 / HF8 / FP16 / BF16 / FP8E4M3FN
    # INT32 -> INT8 / UINT8 / FP16 / BF16

    # ══ Acc -> Vec · NZ -> ND ══
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.FP32, DataType.INT8),
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.FP32, DataType.UINT8),
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.FP32, DataType.HF8),
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.FP32, DataType.FP16),
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.FP32, DataType.BF16),
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.FP32, DataType.FP8E4M3FN),
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.INT32, DataType.INT8),
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.INT32, DataType.UINT8),
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.INT32, DataType.FP16),
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.INT32, DataType.BF16),

    # ══ Acc -> Vec · NZ -> DN ══
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.FP32, DataType.INT8),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.FP32, DataType.UINT8),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.FP32, DataType.HF8),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.FP32, DataType.FP16),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.FP32, DataType.BF16),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.FP32, DataType.FP8E4M3FN),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.INT32, DataType.INT8),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.INT32, DataType.UINT8),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.INT32, DataType.FP16),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.INT32, DataType.BF16),

    # ══ Acc -> Vec · NZ -> NZ ══
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.INT8),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.UINT8),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.HF8),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP16),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.BF16),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP8E4M3FN),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.INT32, DataType.INT8),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.INT32, DataType.UINT8),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.INT32, DataType.FP16),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.INT32, DataType.BF16),

    # Acc -> Mat, scalar/vector quantized.
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.INT8),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.UINT8),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP16),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.BF16),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.HF8),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP8E4M3FN),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.INT32, DataType.INT8),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.INT32, DataType.UINT8),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.INT32, DataType.FP16),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.INT32, DataType.BF16),
    ("Acc", "Mat", Layout.NZ, Layout.ND, DataType.FP32, DataType.INT8),
    ("Acc", "Mat", Layout.NZ, Layout.ND, DataType.FP32, DataType.UINT8),
    ("Acc", "Mat", Layout.NZ, Layout.ND, DataType.FP32, DataType.FP16),
    ("Acc", "Mat", Layout.NZ, Layout.ND, DataType.FP32, DataType.BF16),
    ("Acc", "Mat", Layout.NZ, Layout.ND, DataType.FP32, DataType.HF8),
    ("Acc", "Mat", Layout.NZ, Layout.ND, DataType.FP32, DataType.FP8E4M3FN),
    ("Acc", "Mat", Layout.NZ, Layout.ND, DataType.INT32, DataType.INT8),
    ("Acc", "Mat", Layout.NZ, Layout.ND, DataType.INT32, DataType.UINT8),
    ("Acc", "Mat", Layout.NZ, Layout.ND, DataType.INT32, DataType.FP16),
    ("Acc", "Mat", Layout.NZ, Layout.ND, DataType.INT32, DataType.BF16),
    ("Acc", "Mat", Layout.NZ, Layout.DN, DataType.FP32, DataType.INT8),
    ("Acc", "Mat", Layout.NZ, Layout.DN, DataType.FP32, DataType.UINT8),
    ("Acc", "Mat", Layout.NZ, Layout.DN, DataType.FP32, DataType.FP16),
    ("Acc", "Mat", Layout.NZ, Layout.DN, DataType.FP32, DataType.BF16),
    ("Acc", "Mat", Layout.NZ, Layout.DN, DataType.FP32, DataType.HF8),
    ("Acc", "Mat", Layout.NZ, Layout.DN, DataType.FP32, DataType.FP8E4M3FN),
    ("Acc", "Mat", Layout.NZ, Layout.DN, DataType.INT32, DataType.INT8),
    ("Acc", "Mat", Layout.NZ, Layout.DN, DataType.INT32, DataType.UINT8),
    ("Acc", "Mat", Layout.NZ, Layout.DN, DataType.INT32, DataType.FP16),
    ("Acc", "Mat", Layout.NZ, Layout.DN, DataType.INT32, DataType.BF16),
)


_INSERT_COMBOS = (
    # Vec -> Vec; ND -> ND, NZ -> NZ
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.INT8, DataType.INT8),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.INT32, DataType.INT32),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.FP16, DataType.FP16),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.BF16, DataType.BF16),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.FP32, DataType.FP32),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.HF8, DataType.HF8),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.FP8E8M0, DataType.FP8E8M0),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Vec", "Vec", Layout.ND, Layout.ND, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.INT8, DataType.INT8),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.INT32, DataType.INT32),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.FP16, DataType.FP16),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.BF16, DataType.BF16),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP32),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.HF8, DataType.HF8),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E8M0, DataType.FP8E8M0),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Vec", "Vec", Layout.NZ, Layout.NZ, DataType.FP4E2M1, DataType.FP4E2M1),

    # Vec -> Mat is a physical copy; the destination layout does not select a conversion path.
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.INT8, DataType.INT8),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.INT32, DataType.INT32),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.FP16, DataType.FP16),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.BF16, DataType.BF16),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.FP32, DataType.FP32),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.HF8, DataType.HF8),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.FP8E8M0, DataType.FP8E8M0),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Vec", "Mat", Layout.ND, _ANY_LAYOUT, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.INT8, DataType.INT8),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.INT32, DataType.INT32),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.FP16, DataType.FP16),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.BF16, DataType.BF16),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.FP32, DataType.FP32),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.HF8, DataType.HF8),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.FP8E8M0, DataType.FP8E8M0),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Vec", "Mat", Layout.NZ, _ANY_LAYOUT, DataType.FP4E2M1, DataType.FP4E2M1),

    # Acc -> Vec.
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.FP32, DataType.FP16),
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.FP32, DataType.BF16),
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.FP32, DataType.FP32),
    ("Acc", "Vec", Layout.NZ, Layout.ND, DataType.INT32, DataType.INT32),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.FP32, DataType.FP16),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.FP32, DataType.BF16),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.FP32, DataType.FP32),
    ("Acc", "Vec", Layout.NZ, Layout.DN, DataType.INT32, DataType.INT32),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP16),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.BF16),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP32),
    ("Acc", "Vec", Layout.NZ, Layout.NZ, DataType.INT32, DataType.INT32),

    # Acc -> Mat.
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP16),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.BF16),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP32),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.INT32, DataType.INT32),
)

# A move carrying an offset is emitted as TEXTRACT, not TMOV. TEXTRACT is a
# strict subset of TMOV, so reuse only the explicitly shared combinations.
_EXTRACT_COMBOS = _MOVE_EXTRACT_COMMON_COMBOS

def _layout_matches(
    actual: Layout | None,
    expected: Any,
) -> bool:
    return actual is None or expected is _ANY_LAYOUT or actual == expected


def _layout_dtype_combo_matches(
    actual: tuple[Any, ...],
    rule: tuple[Any, ...],
) -> bool:
    src_loc, dst_loc, src_layout, dst_layout, src_dtype, dst_dtype = actual
    (
        rule_src_loc,
        rule_dst_loc,
        rule_src_layout,
        rule_dst_layout,
        rule_src_dtype,
        rule_dst_dtype,
    ) = rule

    return (
        src_loc == rule_src_loc
        and dst_loc == rule_dst_loc
        and _layout_matches(src_layout, rule_src_layout)
        and _layout_matches(dst_layout, rule_dst_layout)
        and src_dtype == rule_src_dtype
        and dst_dtype == rule_dst_dtype
    )


# load 合法组合表（3510/9201 共用；load / load_tile 共用）
_LOAD_COMBOS = (
    # ND → ND（同位宽组合）
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP4E2M1, DataType.FP4E2M1),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP4E2M1, DataType.FP4E1M2),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP4E1M2, DataType.FP4E2M1),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP4E1M2, DataType.FP4E1M2),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.INT8, DataType.INT8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.INT8, DataType.UINT8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.INT8, DataType.FP8E8M0),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.INT8, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.INT8, DataType.FP8E5M2),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.INT8, DataType.HF8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.UINT8, DataType.INT8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.UINT8, DataType.UINT8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.UINT8, DataType.FP8E8M0),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.UINT8, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.UINT8, DataType.FP8E5M2),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.UINT8, DataType.HF8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E8M0, DataType.INT8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E8M0, DataType.UINT8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E8M0, DataType.FP8E8M0),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E8M0, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E8M0, DataType.FP8E5M2),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E8M0, DataType.HF8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E4M3FN, DataType.INT8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E4M3FN, DataType.UINT8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E4M3FN, DataType.FP8E8M0),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E4M3FN, DataType.FP8E5M2),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E4M3FN, DataType.HF8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E5M2, DataType.INT8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E5M2, DataType.UINT8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E5M2, DataType.FP8E8M0),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E5M2, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E5M2, DataType.FP8E5M2),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP8E5M2, DataType.HF8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.HF8, DataType.INT8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.HF8, DataType.UINT8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.HF8, DataType.FP8E8M0),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.HF8, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.HF8, DataType.FP8E5M2),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.HF8, DataType.HF8),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP16, DataType.FP16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP16, DataType.BF16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP16, DataType.INT16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP16, DataType.UINT16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.BF16, DataType.FP16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.BF16, DataType.BF16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.BF16, DataType.INT16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.BF16, DataType.UINT16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.INT16, DataType.FP16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.INT16, DataType.BF16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.INT16, DataType.INT16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.INT16, DataType.UINT16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.UINT16, DataType.FP16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.UINT16, DataType.BF16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.UINT16, DataType.INT16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.UINT16, DataType.UINT16),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP32, DataType.FP32),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP32, DataType.INT32),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.FP32, DataType.UINT32),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.INT32, DataType.FP32),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.INT32, DataType.INT32),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.INT32, DataType.UINT32),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.UINT32, DataType.FP32),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.UINT32, DataType.INT32),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.UINT32, DataType.UINT32),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.INT64, DataType.INT64),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.INT64, DataType.UINT64),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.UINT64, DataType.INT64),
    ("GM", "Vec", Layout.ND, Layout.ND, DataType.UINT64, DataType.UINT64),
    # DN → DN（同位宽组合，单列形态 [N,1]）
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP4E2M1, DataType.FP4E2M1),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP4E2M1, DataType.FP4E1M2),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP4E1M2, DataType.FP4E2M1),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP4E1M2, DataType.FP4E1M2),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.INT8, DataType.INT8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.INT8, DataType.UINT8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.INT8, DataType.FP8E8M0),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.INT8, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.INT8, DataType.FP8E5M2),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.INT8, DataType.HF8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.UINT8, DataType.INT8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.UINT8, DataType.UINT8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.UINT8, DataType.FP8E8M0),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.UINT8, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.UINT8, DataType.FP8E5M2),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.UINT8, DataType.HF8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E8M0, DataType.INT8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E8M0, DataType.UINT8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E8M0, DataType.FP8E8M0),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E8M0, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E8M0, DataType.FP8E5M2),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E8M0, DataType.HF8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E4M3FN, DataType.INT8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E4M3FN, DataType.UINT8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E4M3FN, DataType.FP8E8M0),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E4M3FN, DataType.FP8E5M2),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E4M3FN, DataType.HF8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E5M2, DataType.INT8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E5M2, DataType.UINT8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E5M2, DataType.FP8E8M0),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E5M2, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E5M2, DataType.FP8E5M2),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP8E5M2, DataType.HF8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.HF8, DataType.INT8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.HF8, DataType.UINT8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.HF8, DataType.FP8E8M0),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.HF8, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.HF8, DataType.FP8E5M2),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.HF8, DataType.HF8),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP16, DataType.FP16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP16, DataType.BF16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP16, DataType.INT16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP16, DataType.UINT16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.BF16, DataType.FP16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.BF16, DataType.BF16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.BF16, DataType.INT16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.BF16, DataType.UINT16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.INT16, DataType.FP16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.INT16, DataType.BF16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.INT16, DataType.INT16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.INT16, DataType.UINT16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.UINT16, DataType.FP16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.UINT16, DataType.BF16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.UINT16, DataType.INT16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.UINT16, DataType.UINT16),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP32, DataType.FP32),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP32, DataType.INT32),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.FP32, DataType.UINT32),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.INT32, DataType.FP32),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.INT32, DataType.INT32),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.INT32, DataType.UINT32),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.UINT32, DataType.FP32),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.UINT32, DataType.INT32),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.UINT32, DataType.UINT32),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.INT64, DataType.INT64),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.INT64, DataType.UINT64),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.UINT64, DataType.INT64),
    ("GM", "Vec", Layout.DN, Layout.DN, DataType.UINT64, DataType.UINT64),
    # NZ → NZ（同位宽组合；NZ2NZ 无 64bit 限制）
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP4E2M1, DataType.FP4E2M1),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP4E2M1, DataType.FP4E1M2),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP4E1M2, DataType.FP4E2M1),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP4E1M2, DataType.FP4E1M2),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.INT8, DataType.INT8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.INT8, DataType.UINT8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.INT8, DataType.FP8E8M0),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.INT8, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.INT8, DataType.FP8E5M2),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.INT8, DataType.HF8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.UINT8, DataType.INT8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.UINT8, DataType.UINT8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.UINT8, DataType.FP8E8M0),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.UINT8, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.UINT8, DataType.FP8E5M2),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.UINT8, DataType.HF8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E8M0, DataType.INT8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E8M0, DataType.UINT8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E8M0, DataType.FP8E8M0),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E8M0, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E8M0, DataType.FP8E5M2),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E8M0, DataType.HF8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.INT8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.UINT8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E8M0),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E5M2),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.HF8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.INT8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.UINT8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.FP8E8M0),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.FP8E5M2),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.HF8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.HF8, DataType.INT8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.HF8, DataType.UINT8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.HF8, DataType.FP8E8M0),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.HF8, DataType.FP8E4M3FN),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.HF8, DataType.FP8E5M2),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.HF8, DataType.HF8),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP16, DataType.FP16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP16, DataType.BF16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP16, DataType.INT16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP16, DataType.UINT16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.BF16, DataType.FP16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.BF16, DataType.BF16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.BF16, DataType.INT16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.BF16, DataType.UINT16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.INT16, DataType.FP16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.INT16, DataType.BF16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.INT16, DataType.INT16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.INT16, DataType.UINT16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.UINT16, DataType.FP16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.UINT16, DataType.BF16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.UINT16, DataType.INT16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.UINT16, DataType.UINT16),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP32),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.INT32),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.FP32, DataType.UINT32),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.INT32, DataType.FP32),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.INT32, DataType.INT32),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.INT32, DataType.UINT32),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.UINT32, DataType.FP32),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.UINT32, DataType.INT32),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.UINT32, DataType.UINT32),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.INT64, DataType.INT64),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.INT64, DataType.UINT64),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.UINT64, DataType.INT64),
    ("GM", "Vec", Layout.NZ, Layout.NZ, DataType.UINT64, DataType.UINT64),
    # ND → NZ（禁 64bit；源、目的同类型）
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.FP4E2M1, DataType.FP4E2M1),
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.FP4E1M2, DataType.FP4E1M2),
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.INT8, DataType.INT8),
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.UINT8, DataType.UINT8),
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.FP8E8M0, DataType.FP8E8M0),
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.FP8E5M2, DataType.FP8E5M2),
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.HF8, DataType.HF8),
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.FP16, DataType.FP16),
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.BF16, DataType.BF16),
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.INT16, DataType.INT16),
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.UINT16, DataType.UINT16),
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.FP32, DataType.FP32),
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.INT32, DataType.INT32),
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.UINT32, DataType.UINT32),
    # DN → NZ（禁 64bit、禁 FP4；源、目的同类型）
    ("GM", "Mat", Layout.DN, Layout.NZ, DataType.INT8, DataType.INT8),
    ("GM", "Mat", Layout.DN, Layout.NZ, DataType.UINT8, DataType.UINT8),
    ("GM", "Mat", Layout.DN, Layout.NZ, DataType.FP8E8M0, DataType.FP8E8M0),
    ("GM", "Mat", Layout.DN, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("GM", "Mat", Layout.DN, Layout.NZ, DataType.FP8E5M2, DataType.FP8E5M2),
    ("GM", "Mat", Layout.DN, Layout.NZ, DataType.HF8, DataType.HF8),
    ("GM", "Mat", Layout.DN, Layout.NZ, DataType.FP16, DataType.FP16),
    ("GM", "Mat", Layout.DN, Layout.NZ, DataType.BF16, DataType.BF16),
    ("GM", "Mat", Layout.DN, Layout.NZ, DataType.INT16, DataType.INT16),
    ("GM", "Mat", Layout.DN, Layout.NZ, DataType.UINT16, DataType.UINT16),
    ("GM", "Mat", Layout.DN, Layout.NZ, DataType.FP32, DataType.FP32),
    ("GM", "Mat", Layout.DN, Layout.NZ, DataType.INT32, DataType.INT32),
    ("GM", "Mat", Layout.DN, Layout.NZ, DataType.UINT32, DataType.UINT32),
    # ND → ND（源、目的同类型）
    ("GM", "Mat", Layout.ND, Layout.ND, DataType.INT8, DataType.INT8),
    ("GM", "Mat", Layout.ND, Layout.ND, DataType.UINT8, DataType.UINT8),
    ("GM", "Mat", Layout.ND, Layout.ND, DataType.FP16, DataType.FP16),
    ("GM", "Mat", Layout.ND, Layout.ND, DataType.BF16, DataType.BF16),
    ("GM", "Mat", Layout.ND, Layout.ND, DataType.INT16, DataType.INT16),
    ("GM", "Mat", Layout.ND, Layout.ND, DataType.UINT16, DataType.UINT16),
    ("GM", "Mat", Layout.ND, Layout.ND, DataType.FP32, DataType.FP32),
    ("GM", "Mat", Layout.ND, Layout.ND, DataType.INT32, DataType.INT32),
    ("GM", "Mat", Layout.ND, Layout.ND, DataType.UINT32, DataType.UINT32),
    ("GM", "Mat", Layout.ND, Layout.ND, DataType.INT64, DataType.INT64),
    ("GM", "Mat", Layout.ND, Layout.ND, DataType.UINT64, DataType.UINT64),
    # DN → DN（源、目的同类型）
    ("GM", "Mat", Layout.DN, Layout.DN, DataType.INT8, DataType.INT8),
    ("GM", "Mat", Layout.DN, Layout.DN, DataType.UINT8, DataType.UINT8),
    ("GM", "Mat", Layout.DN, Layout.DN, DataType.FP16, DataType.FP16),
    ("GM", "Mat", Layout.DN, Layout.DN, DataType.BF16, DataType.BF16),
    ("GM", "Mat", Layout.DN, Layout.DN, DataType.INT16, DataType.INT16),
    ("GM", "Mat", Layout.DN, Layout.DN, DataType.UINT16, DataType.UINT16),
    ("GM", "Mat", Layout.DN, Layout.DN, DataType.FP32, DataType.FP32),
    ("GM", "Mat", Layout.DN, Layout.DN, DataType.INT32, DataType.INT32),
    ("GM", "Mat", Layout.DN, Layout.DN, DataType.UINT32, DataType.UINT32),
    ("GM", "Mat", Layout.DN, Layout.DN, DataType.INT64, DataType.INT64),
    ("GM", "Mat", Layout.DN, Layout.DN, DataType.UINT64, DataType.UINT64),
    # ND → ZZ（仅 FP8E8M0；MX_A ND→ZZ 通路）
    ("GM", "Mat", Layout.ND, Layout.ZZ, DataType.FP8E8M0, DataType.FP8E8M0),
    # DN → ZZ（仅 FP8E8M0；MX_A DN→ZZ 通路）
    ("GM", "Mat", Layout.DN, Layout.ZZ, DataType.FP8E8M0, DataType.FP8E8M0),
    # ND → NN（仅 FP8E8M0；MX_B ND→NN 通路）
    ("GM", "Mat", Layout.ND, Layout.NN, DataType.FP8E8M0, DataType.FP8E8M0),
    # DN → NN（仅 FP8E8M0；MX_B DN→NN 通路）
    ("GM", "Mat", Layout.DN, Layout.NN, DataType.FP8E8M0, DataType.FP8E8M0),
    # DN → ZN（源、目的同类型）
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.FP4E2M1, DataType.FP4E2M1),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.FP4E1M2, DataType.FP4E1M2),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.INT8, DataType.INT8),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.UINT8, DataType.UINT8),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.FP8E8M0, DataType.FP8E8M0),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.FP8E5M2, DataType.FP8E5M2),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.HF8, DataType.HF8),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.FP16, DataType.FP16),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.BF16, DataType.BF16),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.INT16, DataType.INT16),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.UINT16, DataType.UINT16),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.FP32, DataType.FP32),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.INT32, DataType.INT32),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.UINT32, DataType.UINT32),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.INT64, DataType.INT64),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.UINT64, DataType.UINT64),
    # NZ → NZ（源、目的同类型）
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.FP4E2M1, DataType.FP4E2M1),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.FP4E1M2, DataType.FP4E1M2),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.INT8, DataType.INT8),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.UINT8, DataType.UINT8),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.FP8E8M0, DataType.FP8E8M0),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.FP8E5M2),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.HF8, DataType.HF8),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.FP16, DataType.FP16),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.BF16, DataType.BF16),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.INT16, DataType.INT16),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.UINT16, DataType.UINT16),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP32),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.INT32, DataType.INT32),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.UINT32, DataType.UINT32),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.INT64, DataType.INT64),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.UINT64, DataType.UINT64),
)

# store 合法组合表（3510/9201 共用；store / store_tile 共用，非量化路径）
_STORE_COMBOS = (
    # ND → ND（17 种 × 同位宽组合）
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP4E2M1, DataType.FP4E1M2),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP4E1M2, DataType.FP4E2M1),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.INT8, DataType.INT8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.INT8, DataType.UINT8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.INT8, DataType.FP8E8M0),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.INT8, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.INT8, DataType.FP8E5M2),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.INT8, DataType.HF8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.UINT8, DataType.INT8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.UINT8, DataType.UINT8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.UINT8, DataType.FP8E8M0),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.UINT8, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.UINT8, DataType.FP8E5M2),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.UINT8, DataType.HF8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E8M0, DataType.INT8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E8M0, DataType.UINT8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E8M0, DataType.FP8E8M0),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E8M0, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E8M0, DataType.FP8E5M2),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E8M0, DataType.HF8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E4M3FN, DataType.INT8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E4M3FN, DataType.UINT8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E4M3FN, DataType.FP8E8M0),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E4M3FN, DataType.FP8E5M2),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E4M3FN, DataType.HF8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E5M2, DataType.INT8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E5M2, DataType.UINT8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E5M2, DataType.FP8E8M0),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E5M2, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP8E5M2, DataType.HF8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.HF8, DataType.INT8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.HF8, DataType.UINT8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.HF8, DataType.FP8E8M0),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.HF8, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.HF8, DataType.FP8E5M2),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.HF8, DataType.HF8),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP16, DataType.FP16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP16, DataType.BF16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP16, DataType.INT16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP16, DataType.UINT16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.BF16, DataType.FP16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.BF16, DataType.BF16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.BF16, DataType.INT16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.BF16, DataType.UINT16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.INT16, DataType.FP16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.INT16, DataType.BF16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.INT16, DataType.INT16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.INT16, DataType.UINT16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.UINT16, DataType.FP16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.UINT16, DataType.BF16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.UINT16, DataType.INT16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.UINT16, DataType.UINT16),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP32, DataType.FP32),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP32, DataType.INT32),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.FP32, DataType.UINT32),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.INT32, DataType.FP32),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.INT32, DataType.INT32),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.INT32, DataType.UINT32),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.UINT32, DataType.FP32),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.UINT32, DataType.INT32),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.UINT32, DataType.UINT32),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.INT64, DataType.INT64),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.INT64, DataType.UINT64),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.UINT64, DataType.INT64),
    ("Vec", "GM", Layout.ND, Layout.ND, DataType.UINT64, DataType.UINT64),
    # DN → DN（17 种 × 同位宽组合，单列形态 [N,1]）
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP4E2M1, DataType.FP4E1M2),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP4E1M2, DataType.FP4E2M1),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.INT8, DataType.INT8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.INT8, DataType.UINT8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.INT8, DataType.FP8E8M0),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.INT8, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.INT8, DataType.FP8E5M2),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.INT8, DataType.HF8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.UINT8, DataType.INT8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.UINT8, DataType.UINT8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.UINT8, DataType.FP8E8M0),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.UINT8, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.UINT8, DataType.FP8E5M2),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.UINT8, DataType.HF8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E8M0, DataType.INT8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E8M0, DataType.UINT8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E8M0, DataType.FP8E8M0),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E8M0, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E8M0, DataType.FP8E5M2),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E8M0, DataType.HF8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E4M3FN, DataType.INT8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E4M3FN, DataType.UINT8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E4M3FN, DataType.FP8E8M0),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E4M3FN, DataType.FP8E5M2),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E4M3FN, DataType.HF8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E5M2, DataType.INT8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E5M2, DataType.UINT8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E5M2, DataType.FP8E8M0),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E5M2, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP8E5M2, DataType.HF8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.HF8, DataType.INT8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.HF8, DataType.UINT8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.HF8, DataType.FP8E8M0),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.HF8, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.HF8, DataType.FP8E5M2),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.HF8, DataType.HF8),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP16, DataType.FP16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP16, DataType.BF16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP16, DataType.INT16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP16, DataType.UINT16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.BF16, DataType.FP16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.BF16, DataType.BF16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.BF16, DataType.INT16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.BF16, DataType.UINT16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.INT16, DataType.FP16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.INT16, DataType.BF16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.INT16, DataType.INT16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.INT16, DataType.UINT16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.UINT16, DataType.FP16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.UINT16, DataType.BF16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.UINT16, DataType.INT16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.UINT16, DataType.UINT16),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP32, DataType.FP32),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP32, DataType.INT32),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.FP32, DataType.UINT32),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.INT32, DataType.FP32),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.INT32, DataType.INT32),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.INT32, DataType.UINT32),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.UINT32, DataType.FP32),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.UINT32, DataType.INT32),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.UINT32, DataType.UINT32),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.INT64, DataType.INT64),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.INT64, DataType.UINT64),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.UINT64, DataType.INT64),
    ("Vec", "GM", Layout.DN, Layout.DN, DataType.UINT64, DataType.UINT64),
    # NZ → NZ（17 种 × 同位宽组合）
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP4E2M1, DataType.FP4E2M1),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP4E2M1, DataType.FP4E1M2),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP4E1M2, DataType.FP4E2M1),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP4E1M2, DataType.FP4E1M2),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.INT8, DataType.INT8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.INT8, DataType.UINT8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.INT8, DataType.FP8E8M0),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.INT8, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.INT8, DataType.FP8E5M2),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.INT8, DataType.HF8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.UINT8, DataType.INT8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.UINT8, DataType.UINT8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.UINT8, DataType.FP8E8M0),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.UINT8, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.UINT8, DataType.FP8E5M2),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.UINT8, DataType.HF8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E8M0, DataType.INT8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E8M0, DataType.UINT8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E8M0, DataType.FP8E8M0),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E8M0, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E8M0, DataType.FP8E5M2),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E8M0, DataType.HF8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.INT8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.UINT8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E8M0),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.FP8E5M2),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E4M3FN, DataType.HF8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.INT8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.UINT8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.FP8E8M0),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.FP8E5M2),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP8E5M2, DataType.HF8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.HF8, DataType.INT8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.HF8, DataType.UINT8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.HF8, DataType.FP8E8M0),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.HF8, DataType.FP8E4M3FN),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.HF8, DataType.FP8E5M2),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.HF8, DataType.HF8),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP16, DataType.FP16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP16, DataType.BF16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP16, DataType.INT16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP16, DataType.UINT16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.BF16, DataType.FP16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.BF16, DataType.BF16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.BF16, DataType.INT16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.BF16, DataType.UINT16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.INT16, DataType.FP16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.INT16, DataType.BF16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.INT16, DataType.INT16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.INT16, DataType.UINT16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.UINT16, DataType.FP16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.UINT16, DataType.BF16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.UINT16, DataType.INT16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.UINT16, DataType.UINT16),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP32),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP32, DataType.INT32),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.FP32, DataType.UINT32),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.INT32, DataType.FP32),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.INT32, DataType.INT32),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.INT32, DataType.UINT32),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.UINT32, DataType.FP32),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.UINT32, DataType.INT32),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.UINT32, DataType.UINT32),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.INT64, DataType.INT64),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.INT64, DataType.UINT64),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.UINT64, DataType.INT64),
    ("Vec", "GM", Layout.NZ, Layout.NZ, DataType.UINT64, DataType.UINT64),
# ══ Acc → GM ══
    # 同类型：NZ → ND / NZ → NZ（CheckStaticAcc 对 ND/NZ dtype 白名单一致，
    # TStoreAccND/TStoreAccNZ 共用 fixpipe copy_matrix_cc_to_gm）
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.FP32, DataType.FP32),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP32),
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.INT32, DataType.INT32),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.INT32, DataType.INT32),
    # 跨类型（fixpipe 数值转换，无 scale）：NZ → ND / NZ → NZ
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.FP32, DataType.FP16),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP16),
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.FP32, DataType.BF16),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.FP32, DataType.BF16),
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.INT32, DataType.FP16),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.INT32, DataType.FP16),
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.INT32, DataType.BF16),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.INT32, DataType.BF16),
)

# store 量化合法组合表（3510/9201 共用；store / store_tile 带 scale）
_STORE_QUANT_COMBOS = (
    # FP32 累加量化：NZ → ND / NZ → NZ
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.FP32, DataType.INT8),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.FP32, DataType.INT8),
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.FP32, DataType.UINT8),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.FP32, DataType.UINT8),
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.FP32, DataType.FP16),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP16),
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.FP32, DataType.BF16),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.FP32, DataType.BF16),
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.FP32, DataType.HF8),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.FP32, DataType.HF8),
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.FP32, DataType.FP8E4M3FN),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP8E4M3FN),
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.FP32, DataType.FP32),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP32),
    # INT32 累加量化：NZ → ND / NZ → NZ
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.INT32, DataType.INT8),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.INT32, DataType.INT8),
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.INT32, DataType.UINT8),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.INT32, DataType.UINT8),
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.INT32, DataType.FP16),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.INT32, DataType.FP16),
    ("Acc", "GM", Layout.NZ, Layout.ND, DataType.INT32, DataType.BF16),
    ("Acc", "GM", Layout.NZ, Layout.NZ, DataType.INT32, DataType.BF16),
)


_INSERT_QUANT_COMBOS = (
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.INT8),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.UINT8),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP16),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.BF16),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.HF8),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.FP32, DataType.FP8E4M3FN),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.INT32, DataType.INT8),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.INT32, DataType.UINT8),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.INT32, DataType.FP16),
    ("Acc", "Mat", Layout.NZ, Layout.NZ, DataType.INT32, DataType.BF16),
)


# ---------------------------------------------------------------------------
# 9050（kirin9050 / dav-l510）layout × dtype 合法组合表
#
# 依据 pto-isa `include/pto/npu/kirin9050/{TLoad,TStore,TMov,TExtract,TInsert}.hpp` 与
# `include/pto/common/arch/register/{tload_common,tstore_common}.hpp` 的 static_assert 推导；
# 这些组合描述编译期约束。
#
# 9050 的空间与布局由角色唯一决定：`Mat`=NZ、`Right`=ZN、`Bias`/`Scaling`=ND、
# `Vec`=ND（未声明 layout 时 `HardwareInfo` 默认 row_major + none_box，即 ND）；`Acc`/`Left`
# 不可创建，因此表里没有它们的端点。GM 侧默认 ND，显式声明 NZ 生效，B 转置时有效排布为 DN。
#
# 拷贝通路一律**同型**：pto 的 `CommonCheck`/`StaticCheck`/`CheckStaticVecCommon` 都要求
# src/dst dtype 相同（低位宽等价 reinterpret 只是 `sizeof` 相等的副作用，不写入表）。
# ---------------------------------------------------------------------------
_L5101_COPY_B8 = (DataType.INT8, DataType.UINT8, DataType.FP8E4M3FN, DataType.FP8E5M2)
_L5101_COPY_B16 = (DataType.INT16, DataType.UINT16, DataType.FP16, DataType.BF16)
_L5101_COPY_B32 = (DataType.INT32, DataType.UINT32, DataType.FP32)
_L5101_COPY_B64 = (DataType.INT64, DataType.UINT64)
_L5101_COPY_ALL = _L5101_COPY_B8 + _L5101_COPY_B16 + _L5101_COPY_B32 + _L5101_COPY_B64

# load：`TLOAD_TILE_IMPL` 只派发 Mat / Vec 两种目标（Right 目标不生成搬运）。
_L5101_LOAD_COMBOS = (
    # GM ND→Mat NZ（ND2NZ）与 DN→Mat NZ（DN2NZ）：pto 的这两条通路不接受 b64。
    *[
        ("GM", "Mat", gm, Layout.NZ, dt, dt)
        for gm in (Layout.ND, Layout.DN)
        for dt in _L5101_COPY_B8 + _L5101_COPY_B16 + _L5101_COPY_B32
    ],
    # GM NZ→Mat NZ（NZ2NZ）：8/16/32 位（预排好 NZ 的权重直接搬）。
    # b64 不在其中：NZ 下的 b64 tile 在 5101 上没有消费者——`Mat→Scaling` 要求源只有一行
    # （NZ 最少 16 行），store 不收 b64，`Mat→Vec`/`Mat→Right` 也不收。
    *[
        ("GM", "Mat", Layout.NZ, Layout.NZ, dt, dt)
        for dt in _L5101_COPY_B8 + _L5101_COPY_B16 + _L5101_COPY_B32
    ],
    # GM ND→Mat ND（ND2ND）：quant_pre 的 int64 打包数据按线性单行进 L1（pto 的 ND2ND 不限制 b64）。
    *[("GM", "Mat", Layout.ND, Layout.ND, dt, dt) for dt in _L5101_COPY_B64],
    # GM ND→Vec ND（ND2ND）：`StaticCheck` 允许 8/16/32/64 位。
    *[("GM", "Vec", Layout.ND, Layout.ND, dt, dt) for dt in _L5101_COPY_ALL],
)

# store：Mat(L1 NZ)→GM 走 `TStoreMatNz2Nd`/`TStoreMatNz2Nz`（仅 8/16/32 位）；UB 侧走
# `CheckStaticVecCommon` 的 ND→ND。
_L5101_STORE_COMBOS = (
    *[
        ("Mat", "GM", Layout.NZ, gm, dt, dt)
        for gm in (Layout.ND, Layout.NZ)
        for dt in _L5101_COPY_B8 + _L5101_COPY_B16 + _L5101_COPY_B32
    ],
    *[("Vec", "GM", Layout.ND, Layout.ND, dt, dt) for dt in _L5101_COPY_ALL],
)

# 9050 的 TSTORE 量化重载全部 `static_assert` 失败（L1→GM 无 fixpipe），量化 store/insert 一律拒绝；
# `TINSERT` 同理没有量化重载。空元组表示「没有任何合法组合」，即命中即报错。
_L5101_QUANT_COMBOS: tuple = ()

# move：`TMOV_IMPL` 的 src 只接受 Acc/Mat/Vec（Left、Scaling 作源直接 static_assert 失败）。
_L5101_MOVE_COMBOS = (
    # Mat→Right：`CommonCheck` 要求同型，且 Right 只接受 half / int8。
    ("Mat", "Right", Layout.NZ, Layout.ZN, DataType.FP16, DataType.FP16),
    ("Mat", "Right", Layout.NZ, Layout.ZN, DataType.INT8, DataType.INT8),
    # Mat→Scaling：quant_pre 的 per-channel scale 打包（fp19 的 int64 数据），经 `TMovToFb`。
    ("Mat", "Scaling", Layout.ND, Layout.ND, DataType.INT64, DataType.INT64),
    # Mat→Vec：L1 结果交给向量（matmul + vector 融合），走 `TMovCbufToUb` 的 NZ→ND。
    # pto 这里只要求 src/dst 同型；b64 暂不登记（没有用到该宽度的融合通路）。
    *[
        ("Mat", "Vec", Layout.NZ, Layout.ND, dt, dt)
        for dt in _L5101_COPY_B8 + _L5101_COPY_B16 + _L5101_COPY_B32
    ],
    # Mat→Bias：经 BT 广播下发，bias 与输出同型。
    *[
        ("Mat", "Bias", Layout.NZ, Layout.ND, dt, dt)
        for dt in _L5101_COPY_B8 + _L5101_COPY_B16 + _L5101_COPY_B32
    ],
    # Vec→Vec（`TMovToVec`）与 Vec→Mat（`TExtractVecToMat`）。
    *[("Vec", "Vec", Layout.ND, Layout.ND, dt, dt) for dt in _L5101_COPY_ALL],
    *[("Vec", "Mat", Layout.ND, Layout.NZ, dt, dt) for dt in _L5101_COPY_ALL],
)

# extract（即带 offset 的 move）：`TEXTRACT_TILE_IMPL` 只支持 (u)int8/16、int32、half，且 src/dst 同型。
_L5101_EXTRACT_DTYPES = (
    DataType.INT8,
    DataType.UINT8,
    DataType.INT16,
    DataType.UINT16,
    DataType.INT32,
    DataType.FP16,
)
_L5101_EXTRACT_COMBOS = (
    *[("Mat", "Right", Layout.NZ, Layout.ZN, dt, dt) for dt in (DataType.FP16, DataType.INT8)],
    *[("Vec", "Mat", Layout.ND, Layout.NZ, dt, dt) for dt in _L5101_EXTRACT_DTYPES],
    *[("Mat", "Vec", Layout.NZ, Layout.ND, dt, dt) for dt in _L5101_EXTRACT_DTYPES],
)

# insert：`TINSERT_IMPL` 支持 Vec→Vec、Vec→Mat、Mat→Mat，类型白名单比拷贝通路窄（无 16/64 位整型）。
_L5101_INSERT_DTYPES = (
    DataType.INT8,
    DataType.FP8E4M3FN,
    DataType.FP8E5M2,
    DataType.FP16,
    DataType.BF16,
    DataType.FP32,
    DataType.INT32,
)
_L5101_INSERT_COMBOS = (
    *[("Vec", "Mat", Layout.ND, Layout.NZ, dt, dt) for dt in _L5101_INSERT_DTYPES],
    *[("Vec", "Vec", Layout.ND, Layout.ND, dt, dt) for dt in _L5101_INSERT_DTYPES],
    *[("Mat", "Mat", Layout.NZ, Layout.NZ, dt, dt) for dt in _L5101_INSERT_DTYPES],
)

_L5101_LAYOUT_DTYPE_COMBOS = {
    "load": (_L5101_LOAD_COMBOS, None),
    "load_tile": (_L5101_LOAD_COMBOS, None),
    "store": (_L5101_STORE_COMBOS, _L5101_QUANT_COMBOS),
    "store_tile": (_L5101_STORE_COMBOS, _L5101_QUANT_COMBOS),
    "move": (_L5101_MOVE_COMBOS, _L5101_QUANT_COMBOS),
    "extract": (_L5101_EXTRACT_COMBOS, _L5101_QUANT_COMBOS),
    "insert": (_L5101_INSERT_COMBOS, _L5101_QUANT_COMBOS),
}

_LAYOUT_DTYPE_COMBOS = {
    "load": {arch: (_LOAD_COMBOS, None) for arch in (NpuArch.DAV_3510, NpuArch.DAV_9201)},
    "load_tile": {arch: (_LOAD_COMBOS, None) for arch in (NpuArch.DAV_3510, NpuArch.DAV_9201)},
    "store": {arch: (_STORE_COMBOS, _STORE_QUANT_COMBOS) for arch in (NpuArch.DAV_3510, NpuArch.DAV_9201)},
    "store_tile": {
        arch: (_STORE_COMBOS, _STORE_QUANT_COMBOS)
        for arch in (NpuArch.DAV_3510, NpuArch.DAV_9201)
    },
    "move": {arch: (_MOVE_COMBOS, _MOVE_QUANT_COMBOS) for arch in (NpuArch.DAV_3510, NpuArch.DAV_9201)},
    "extract": {
        arch: (_EXTRACT_COMBOS, _INSERT_QUANT_COMBOS)
        for arch in (NpuArch.DAV_3510, NpuArch.DAV_9201)
    },
    "insert": {arch: (_INSERT_COMBOS, _INSERT_QUANT_COMBOS) for arch in (NpuArch.DAV_3510, NpuArch.DAV_9201)},
}

for _op, _rules in _L5101_LAYOUT_DTYPE_COMBOS.items():
    _LAYOUT_DTYPE_COMBOS[_op][NpuArch.DAV_5101] = _rules


def _loc_name(type_: "_IRTileType | _ir_core.TensorType") -> str | None:
    """Memory-space key of a Tile or Tensor: 'GM' for tensors, MemorySpace name for tiles."""
    if isinstance(type_, _ir_core.TensorType):
        return "GM"
    mem = getattr(getattr(type_, "memref", None), "memory_space", None)  # type: ignore[attr-defined]
    return mem.name if mem is not None else None


def _check_layout_dtype(
    op: str,
    src: Expr,
    dst: Expr,
    *,
    is_transpose: bool | None = None,
    quant: bool = False,
) -> None:
    """Validate the layout × dtype combination of a data-movement op.

    把 src/dst 解析为六元组 (src_loc, dst_loc, src_layout, dst_layout, src_dtype, dst_dtype)，
    按操作对应的匹配规则与合法组合表比较，命中即合法。

    Args:
        op: data-movement kind（load / load_tile / store / store_tile / move / extract / insert）。
        src: source operand —— tile 或 tensor。
        dst: destination operand —— tile 或 tensor。
        is_transpose: load 专用——降序 order 时 GM 有效排布为 DN（仅 load 传入）；
                      为 None 时 GM 排布取 tensor 声明值（store 场景）。
        quant: 量化路径时查量化组合表，非量化时查主组合表（按 NpuArch 索引）。
    """
    from pypto_pro.runtime.jit import get_current_arch

    arch = get_current_arch()
    combos_by_arch = _LAYOUT_DTYPE_COMBOS.get(op)
    if combos_by_arch is None:
        return
    combos_entry = combos_by_arch.get(arch)
    if combos_entry is None:
        # 该架构暂未配置支持表——不做硬拦截，后续按平台补表后自动生效。
        return
    combos = combos_entry[1] if quant else combos_entry[0]
    if combos is None:
        return
    extra = extra_combos(op, arch, quant)
    if extra:
        combos = (*combos, *extra)

    src_loc = _loc_name(src.type)
    dst_loc = _loc_name(dst.type)
    src_layout = _operand_layout(src.type)
    dst_layout = _operand_layout(dst.type)
    src_dtype = getattr(src.type, "dtype", None)
    dst_dtype = getattr(dst.type, "dtype", None)
    if (
        src_dtype is None
        or dst_dtype is None
        or src_loc is None
        or dst_loc is None
    ):
        # 解析不出确定信息（动态/未声明 layout）时不做硬拦截，避免误伤。
        return
    if op in ("load", "load_extent", "load_tile", "store", "store_tile") and (
        src_layout is None or dst_layout is None
    ):
        return
    if is_transpose is not None and src_loc == "GM":
        src_layout = _effective_gm_layout(src.type, is_transpose)
        # Mirror codegen's IsDNAccessLayout: a single-column access (tile last dim == 1)
        # declares the GM tensor as Layout::DN, so the emitted load is DN -> DN even when
        # the tensor itself is ND. Without this, a valid column load into a DN tile would
        # be misreported as an unsupported ND -> DN combination.
        if dst_layout == Layout.DN:
            if _has_unit_last_axis(dst.type.shape):
                src_layout = Layout.DN
            elif src_layout == Layout.ND:
                raise InvalidFormat(f"{op}: DN Tile requires a descending order mapping")
    elif src_loc != "GM" and dst_loc == "GM":
        # Mirror codegen's IsDNAccessLayout on the store side: a single-column tile
        # (last dim == 1) makes codegen declare the GM tensor as Layout::DN, so the
        # emitted store is DN -> DN even when the tensor is ND.
        if src_layout == Layout.DN and _has_unit_last_axis(src.type.shape):
            dst_layout = Layout.DN

    combo = (src_loc, dst_loc, src_layout, dst_layout, src_dtype, dst_dtype)
    if any(_layout_dtype_combo_matches(combo, rule) for rule in combos):
        return
    kind = "quantized " if quant else ""
    display_op = "move" if op == "extract" else op
    src_layout_name = src_layout.name if src_layout is not None else "unknown"
    dst_layout_name = dst_layout.name if dst_layout is not None else "unknown"
    hint = (
        " Hint: if the Tile dtype is not supported by store, use `pl.reinterpret` to view it as a "
        "same-bit-width supported dtype, then store it."
        if op in ("store", "store_tile")
        else ""
    )
    raise InvalidType(
        f"{display_op}: unsupported {kind}layout/dtype combination "
        f"src={src_loc}({src_layout_name},{_frontend_dtype_name(src_dtype)}) "
        f"-> dst={dst_loc}({dst_layout_name},{_frontend_dtype_name(dst_dtype)}); "
        f"please check whether the data path supports the current memory space, layout, and dtype.{hint}"
    )


def _validate_fp_shape_dtype(fp_shape_ints: list[int], scale_dtype: DataType, what: str) -> None:
    """Validate a per-channel scale Tile against the FixPipe deqTensor constraints.

    Hardware FixPipe deqTensor (pto-isa TMov.hpp): row must be 1;
    col * sizeof(int64) 128B-aligned (col % 16 == 0); col * sizeof(int64) <= 4KB FB (col <= 512).
    ``[N, 1]`` per-row scaling is NOT supported — it fails at compile time with
    "TMov: When TileType is Scaling, row must be 1."
    """
    if len(fp_shape_ints) != 2:
        raise InvalidShape(f"{what} must be 2D, got shape {fp_shape_ints}")
    if fp_shape_ints[0] != 1:
        raise NotSupported(
            f"{what} must have shape [1, N] (row == 1), got [{fp_shape_ints[0]}, {fp_shape_ints[1]}]. "
            f"Hardware FixPipe deqTensor only supports per-column scaling ([1, N]); "
            f"[N, 1] per-row scaling is not supported. "
            f"Per-token (row-wise) quantization must be done in the Vector (UB) domain."
        )
    if fp_shape_ints[1] % 16 != 0:
        raise InvalidTile(
            f"{what} [1, N]: N must be a multiple of 16 (128B alignment for INT64), "
            f"got [{fp_shape_ints[0]}, {fp_shape_ints[1]}]"
        )
    if fp_shape_ints[1] > 512:
        raise OutOfRange(
            f"{what} [1, N]: N must be <= 512 (4KB fixpipe buffer limit for INT64), "
            f"got [{fp_shape_ints[0]}, {fp_shape_ints[1]}]"
        )
    if scale_dtype == DataType.FP32:
        raise InvalidType(
            f"{what} dtype FP32 is not supported. "
            f"Please convert FP32 scale to INT64 using torch_npu.npu_trans_quant_param() before passing to kernel. "
            f"Example: scale_int64 = torch_npu.npu_trans_quant_param(scale_fp32.npu())"
        )
    if scale_dtype != DataType.INT64:
        raise InvalidType(
            f"{what} dtype must be INT64, got {scale_dtype}. "
            f"For FP32 scale, use torch_npu.npu_trans_quant_param() to convert to INT64."
        )


def _validate_scaling_tile(scale: Expr | None) -> None:
    """Pre-hook: validate a user-prepared Scaling tile when scale is a Tile (per-channel quantization).

    Per-channel quantization requires a user-prepared deqTensor tile: the user
    builds a Scaling tile (MemorySpace.Scaling, [1, N] INT64), owns the data
    flow (load -> move -> sync MTE1->FIX before the store/move/insert), and passes it
    as ``scale``. This hook only validates it — no auto-allocation of
    Scaling/Mat tiles and no sync events are emitted. The validated tile stays
    in the ``scale`` kwarg and is resolved by ``_resolve_scale_param`` in the
    builder to the store/move/insert Scaling Tile operand.

    A GM Tensor scale is rejected at parse time: the automatic per-channel path
    (auto-allocated Mat intermediate + auto sync events) has been removed; users
    must prepare the Scaling tile themselves.

    Scale tile shape constraint:
    - Hardware FixPipe deqTensor only supports per-column scaling: scale tile must be
      ``[1, N]`` (row == 1), with ``N % 16 == 0`` (128B alignment) and ``N <= 512`` (4KB
      fixpipe buffer). ``[N, 1]`` per-row scaling is rejected here with a clear error
      (hardware would otherwise fail compilation with "TMov: row must be 1").

    FP32 scale tile limitation:
    - Only INT64 scale tiles are supported; FP32 scale tensors must be converted
      on the host side via ``torch_npu.npu_trans_quant_param`` before being loaded
      into the Scaling tile.
    """
    if scale is None:
        return
    scale_type = getattr(scale, "type", None)

    if isinstance(scale_type, _ir_core.TileType):
        mem = getattr(getattr(scale_type, "memref", None), "memory_space", None)
        if mem != MemorySpace.Scaling:
            raise InvalidOperation(
                f"scale Tile must be allocated in MemorySpace.Scaling for per-channel quantization, got {mem}"
            )
        fp_shape_ints = _static_shape_ints(scale_type.shape, "scale tile")
        _validate_fp_shape_dtype(fp_shape_ints, scale_type.dtype, "scale tile")
        return

    if isinstance(scale_type, _ir_core.TensorType):
        raise InvalidVal(
            "scale Tensor is not supported for per-channel quantization — pass a "
            "user-prepared Scaling Tile (MemorySpace.Scaling, shape [1, N], INT64) "
            "instead, and ensure it is ready (load -> move -> sync MTE1->FIX) before "
            "the store/move/insert"
        )

    return  # scalar / runtime bits -> handled by _resolve_scale_param


@op_impl("load")
def _build_load(
    self, dst_tile: Expr, src_tensor: Expr, /, offsets: Expr,
    *, order: Expr | None = None, l2_cache_mode: TLoadL2Hint | None = None, span: Span,
) -> Expr:
    order = _prepare_order(order)
    return _ir_load(dst_tile, src_tensor, offsets, order=order, l2_cache_mode=l2_cache_mode, span=span)


@op_impl("load_extent")
def _build_load_extent(
    self, dst_tile: Expr, src_tensor: Expr, /, offsets: Expr, extent: Expr, *, span: Span,
) -> Expr:
    return _ir_load_extent(dst_tile, src_tensor, offsets, extent=extent, span=span)


@op_impl("load_tile")
def _build_load_tile(
    self, dst_tile: Expr, src_tensor: Expr, /, tile_offsets: Expr,
    *, order: Expr | None = None, l2_cache_mode: TLoadL2Hint | None = None, span: Span,
) -> Expr:
    order = _prepare_order(order)
    return _ir_load_tile(dst_tile, src_tensor, tile_offsets, order=order, l2_cache_mode=l2_cache_mode, span=span)


@op_impl("store")
def _build_store(
    self, dst_tensor: Expr, src_tile: Expr, /, offsets: Expr, *,
    relu_pre_mode: ReluPreMode | None = None, scale: Expr | None = None, order: Expr | None = None,
    atomic: AtomicType = AtomicType.AtomicNone, phase: STPhase | None = None,
    l2_cache_mode: TStoreL2Hint | None = None, span: Span,
) -> Expr:
    scale = _prepare_scale(scale)
    order = _prepare_order(order)
    return _ir_store(
        dst_tensor, src_tile, offsets, relu_pre_mode=relu_pre_mode, scale=scale,
        order=order, atomic=atomic, phase=phase, l2_cache_mode=l2_cache_mode,
        span=span,
    )


@op_impl("store_tile")
def _build_store_tile(
    self, dst_tensor: Expr, src_tile: Expr, /, tile_offsets: Expr, *,
    relu_pre_mode: ReluPreMode | None = None, scale: Expr | None = None, order: Expr | None = None,
    atomic: AtomicType = AtomicType.AtomicNone, phase: STPhase | None = None,
    l2_cache_mode: TStoreL2Hint | None = None, span: Span,
) -> Expr:
    scale = _prepare_scale(scale)
    order = _prepare_order(order)
    return _ir_store_tile(
        dst_tensor, src_tile, tile_offsets, relu_pre_mode=relu_pre_mode, scale=scale,
        order=order, atomic=atomic, phase=phase, l2_cache_mode=l2_cache_mode, span=span,
    )


@op_impl("move")
def _build_move(
    self, dst_tile: Expr, src_tile: Expr, /, offset: Expr | None = None, *,
    acc_to_vec_mode: AccToVecMode | None = None, relu_pre_mode: ReluPreMode | None = None,
    scale: Expr | None = None, phase: STPhase | None = None, transpose: Expr | None = None, span: Span,
) -> Expr:
    # Both operands must use the same form: a tuple/list of Tiles, or a single
    # Tile. Validating here keeps a mixed call from falling into the single-Tile
    # shape checks and names the correct form in the error.
    dst_is_seq = _is_move_sequence(dst_tile)
    src_is_seq = _is_move_sequence(src_tile)
    if dst_is_seq != src_is_seq:
        single = "src_tile" if dst_is_seq else "dst_tile"
        raise InvalidArgument(
            f"move: dst_tile and src_tile must both be sequences, or both be a single Tile; "
            f"got a sequence on one side and a single Tile for {single}. Wrap the single Tile "
            f"in a tuple/list, or use one pl.move per pair",
            span=span,
        )
    if dst_is_seq:
        return _ir_move_many(
            self, dst_tile, src_tile, offset, acc_to_vec_mode, relu_pre_mode, scale, phase, transpose=transpose,
            span=span,
        )
    scale = _prepare_scale(scale)
    return _ir_move(
        dst_tile, src_tile, offset, acc_to_vec_mode=acc_to_vec_mode, relu_pre_mode=relu_pre_mode,
        scale=scale, phase=phase, transpose=transpose, span=span,
    )


@op_impl("img2col")
def _build_img2col(self, *args, span: Span, **kwargs):
    return _ir_img2col(*args, span=span, **kwargs)


@op_impl("Img2ColConfig")
def _build_img2col_config(
    self, *, kernel: Expr, stride: Expr, dilation: Expr, padding: Expr, pad_value: Expr | None = None, span: Span,
) -> Img2ColConfig:
    kwargs = {}
    try:
        kernel = require_const_int_list(kernel, subject="kernel")
        stride = require_const_int_list(stride, subject="stride")
        dilation = require_const_int_list(dilation, subject="dilation")
        padding = require_list(padding, subject="padding")
        if pad_value is not None:
            kwargs["pad_value"] = require_const_int(pad_value, subject="pad_value")
    except InvalidType as error:
        error.hint = (
            "Img2ColConfig kernel/stride/dilation must contain compile-time integer "
            "constants; padding accepts compile-time constants or runtime integer scalars."
        )
        raise
    return Img2ColConfig(
        kernel=kernel, stride=stride, dilation=dilation, padding=padding, **kwargs,
    )


@op_impl("insert")
def _build_insert(
    self, dst_tile: Expr, src_tile: Expr, /, offset: Expr, *,
    relu_pre_mode: ReluPreMode | None = None, scale: Expr | None = None,
    phase: STPhase | None = None, span: Span,
) -> Expr:
    scale = _prepare_scale(scale)
    return _ir_insert(dst_tile, src_tile, offset, relu_pre_mode=relu_pre_mode, scale=scale, phase=phase, span=span)


@op_impl("getval")
def _build_getval(self, container: Expr, offset: Expr, *, span: Span) -> Expr:
    return _ir_getval(container, offset, span=span)


@op_impl("setval")
def _build_setval(self, container: Expr, offset: Expr, value: Expr, *, span: Span) -> Expr:
    return _ir_setval(container, offset, value, span=span)


@op_impl("ssbuf_store")
def _ir_ssbuf_store(self, struct_var: Expr, offset: Expr, /, *, span: Span | None = None) -> Expr:
    return _ir_core.create_op_call("block.ssbuf_store", [struct_var, offset], {}, span or _span())


@op_impl("ssbuf_load")
def _ir_ssbuf_load(self, struct_var: Expr, offset: Expr, /, *, span: Span | None = None) -> Expr:
    return _ir_core.create_op_call("block.ssbuf_load", [struct_var, offset], {}, span or _span())


def _validate_fillpad(out: Expr, src: Expr, mode: FillPadMode) -> None:
    # TFillPad (3510) specializes on 1/2/4-byte elements (sub-byte types are
    # filled as byte patterns) and requires dst/src to share the element size.
    out_dt = out.type.dtype
    src_dt = src.type.dtype
    if out_dt.get_bit() not in (4, 8, 16, 32):
        raise InvalidType(f"fillpad: unsupported dtype {out_dt}, supported: b4/b8/b16/b32")
    if out_dt.get_bit() != src_dt.get_bit():
        raise InvalidType(f"fillpad: dtype size mismatch between dst ({out_dt}) and src ({src_dt})")

    out_space = out.type.memref.memory_space
    src_space = src.type.memref.memory_space
    if out_space not in (MemorySpace.Vec, MemorySpace.Mat) or src_space != out_space:
        raise InvalidOperation("fillpad: src and out must use the same Vec or Mat memory space")
    pad = int(out.type.hardware_info.pad)

    # Mat shares one ISA TileData type; Vec allows different pad/valid-shape types.
    # Unwrap mutex counts, which are not part of the ISA TileData type.
    if out_space == MemorySpace.Mat:
        if not _ir_core.structural_equal(unwrap_type(out.type), unwrap_type(src.type), enable_auto_mapping=False):
            raise InvalidType("fillpad: src and out Mat (L1) tile types must match")
        if mode != FillPadMode.NORMAL:
            raise InvalidArgument("fillpad: Mat (L1) tiles only support NORMAL mode")
        if _tile_layout(out.type) != Layout.NZ:
            hw = out.type.hardware_info
            raise InvalidArgument(
                f"fillpad: Mat (L1) tiles must use NZ layout, but got conv_layout={hw.conv_layout}, "
                f"blayout={int(hw.blayout)}, slayout={int(hw.slayout)}"
            )
        if pad not in (_PAD_VALUES[TilePad.null], _PAD_VALUES[TilePad.zero]):
            raise InvalidArgument(
                "fillpad: out.hardware_info.pad must be TilePad.null or TilePad.zero for a Mat tile, "
                f"but got {pad}"
            )
        return

    if pad == _PAD_VALUES[TilePad.null]:
        raise InvalidArgument(f"fillpad: out.hardware_info.pad must not be TilePad.null, but got {pad}")
    out_shape = _const_int_values(out.type.shape)
    src_shape = _const_int_values(src.type.shape)

    src_valid_rows = _const_int_value(src.type.tile_view.valid_shape[0])
    out_valid_rows = _const_int_value(out.type.tile_view.valid_shape[0])
    if (
        src_valid_rows is not None
        and out_valid_rows is not None
        and 0 <= out_valid_rows < src_valid_rows
    ):
        raise InvalidShape(
            f"fillpad: src valid rows ({src_valid_rows}) must not exceed out valid rows ({out_valid_rows})"
        )

    if mode == FillPadMode.EXPAND:
        if any(out_dim < src_dim for out_dim, src_dim in zip(out_shape, src_shape)):
            raise InvalidShape(
                "fillpad: out tile rows/cols must be >= src tile rows/cols, "
                f"but got out={tuple(out_shape)}, src={tuple(src_shape)}"
            )
        return

    if out_shape != src_shape:
        raise InvalidShape(
            "fillpad: src and out tile rows/cols must match, "
            f"but got out={tuple(out_shape)}, src={tuple(src_shape)}"
        )
    if mode == FillPadMode.INPLACE and not _ir_core.structural_equal(out.type.memref.addr, src.type.memref.addr):
        raise InvalidOperation("fillpad: src and out must share backing storage")


@op_impl("fillpad")
def _ir_fillpad(self,
    out: Expr,
    src: Expr,
    *,
    span: Span | None = None,
    mode: FillPadMode = FillPadMode.NORMAL,
) -> Expr:
    _validate_fillpad(out, src, mode)
    return _ir_core.create_op_call(
        "block.fillpad",
        [out, src],
        {"mode": mode},
        span or _span(),
    )
