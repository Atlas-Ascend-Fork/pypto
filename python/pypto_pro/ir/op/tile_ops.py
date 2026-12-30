# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tile descriptors, allocation, views, and shared shape/layout validation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import threading
from typing import Any, Optional

from pypto.pypto_impl import NpuArch
from pypto.pypto_impl import ir as _ir_core
from pypto.pypto_impl.ir import (
    ConstInt,
    DataType,
    Expr,
    Layout,
    MemorySpace,
    Span,
    TilePad,
)
from pypto.pypto_impl.ir import TileType as _IRTileType  # IR-level TileType (C++ binding);
from pypto_pro.ir._utils import (
    _const_int_value,
    _is_int,
    _is_none,
    _span,
    _to_make_tuple,
    require_const_int,
    require_const_int_list,
    require_int,
)

from ..._errors import (
    CapacityUnknown,
    DynamicShapeUnsupported,
    InvalidArgument,
    InvalidFormat,
    InvalidOperation,
    InvalidShape,
    InvalidTile,
    InvalidType,
    InvalidVal,
    NotSupported,
    OutOfRange,
    PyptoProError,
    _warn_located,
    message_of,
)

# NOTE: a DSL-descriptor dataclass named ``TileType`` is defined later in this
# module and shadows this import, so use ``_IRTileType`` for isinstance checks.
from ._op_registry import op_impl


def _validate_validshape_bounds(tile: Expr, valid_shape: Sequence[Expr]) -> None:
    """Check the set_validshape contract: a shared static-dim gate, one value per shape
    dim (a 2-D tile passes its row/col), and a per-form lower bound.

    The IR TileType constructor normalizes an omitted valid_shape to all -1 (dynamic),
    so only an all-dynamic tile (omitted or all -1) is runtime-settable here.

    The lower bound branches per form: a conv tile (rank != 2) requires each value in
    (0, dim] -- ConvTile has no 0-width region and no fillpad -- while a 2-D tile also
    allows 0, an empty valid region being a legal fillpad state.
    """
    tile_type = getattr(tile, "type", None)
    if not isinstance(tile_type, _IRTileType):
        # Not a statically-typed tile (MutexTileType inherits TileType, so every tile
        # passes): the IR op's type deduction rejects it with the authoritative error.
        return
    # A conv tile is rank != 2; every non-conv tile is rank-2 by the IR gate.
    conv = len(tile_type.shape) != 2

    if tile_type.tile_view is not None and any(
        isinstance(dim, ConstInt) and dim.value != -1 for dim in tile_type.tile_view.valid_shape
    ):
        raise InvalidOperation(
            "set_validshape cannot modify a TileType with static valid_shape; "
            "only an all-dynamic tile (valid_shape omitted or all -1) is runtime-settable"
        )

    if len(valid_shape) != len(tile_type.shape):
        raise InvalidShape(
            f"set_validshape requires {len(tile_type.shape)} values, got {len(valid_shape)}."
        )
    for i, dim in enumerate(valid_shape):
        require_int(
            dim,
            subject=f"set_validshape dim[{i}]",
            lower_bound=1 if conv else 0,
            upper_bound=_const_int_value(tile_type.shape[i]),
        )


def _ir_set_validshape(
    tile: Expr,
    shape: Expr,
    *,
    span: Span | None = None,
) -> Expr:
    actual_span = span or _span()
    dims = list(_to_make_tuple(shape, actual_span).elements)
    _validate_validshape_bounds(tile, dims)
    return _ir_core.create_op_call("block.set_validshape", [tile, *dims], {}, actual_span)


_LAYOUT_TO_BS: dict[Layout, tuple[int, int]] = {
    Layout.ND: (1, 0),
    Layout.DN: (2, 0),
    Layout.NZ: (2, 1),
    Layout.ZN: (1, 2),
    Layout.NN: (2, 2),
    Layout.ZZ: (1, 1),
}

_BS_TO_LAYOUT: dict[tuple[int, int], Layout] = {v: k for k, v in _LAYOUT_TO_BS.items()}


# 3510 cube buffers (L0A/L0B/L0C) do not support these layouts.
_REJECTED_LAYOUTS_ON_3510 = (Layout.ZZ, Layout.NN)


def _tile_layout(tile_type: "_IRTileType") -> "Layout | None":
    """Return the Layout of a TileType.

    A conv tile carries its layout in ``hardware_info.conv_layout`` (blayout/slayout do
    not describe it); every other tile derives it from blayout/slayout.
    """
    hw = getattr(tile_type, "hardware_info", None)
    if hw is None:
        return None
    if int(hw.conv_layout) >= 0:
        return Layout(int(hw.conv_layout))
    return _BS_TO_LAYOUT.get((int(hw.blayout), int(hw.slayout)))


_DEFAULT_LAYOUTS_3510: dict[MemorySpace, Layout] = {
    MemorySpace.Mat: Layout.NZ,
    MemorySpace.Left: Layout.NZ,
    MemorySpace.Right: Layout.ZN,
    MemorySpace.Bias: Layout.ND,
    MemorySpace.Scaling: Layout.ND,
    MemorySpace.Acc: Layout.NZ,
    MemorySpace.ScaleLeft: Layout.ZZ,
    MemorySpace.ScaleRight: Layout.NN,
}

# DAV_5101 derives the layout from the memory role. Vec keeps its implicit ND layout.
_DEFAULT_LAYOUTS_L5101: dict[MemorySpace, Layout] = {
    MemorySpace.Mat: Layout.NZ,
    MemorySpace.Right: Layout.ZN,
    MemorySpace.Bias: Layout.ND,
    MemorySpace.Scaling: Layout.ND,
}

_DEFAULT_FRACTAL = 512  # fractalABSize
_ACC_FRACTAL = 1024  # fractalCSize
_MX_SCALE_FRACTAL = 32  # fractalMxSize

_mem_id_state = threading.local()

_PAD_VALUES = {
    TilePad.null: 0,
    TilePad.zero: 1,
    TilePad.max: 2,
    TilePad.min: 3,
}


def _normalize_tile_pad(pad: "int | TilePad | None") -> "int | None":
    if pad is None:
        return None
    if pad in _PAD_VALUES:
        return _PAD_VALUES[pad]
    if isinstance(pad, int):
        if pad not in _PAD_VALUES.values():
            raise InvalidArgument("TileType.pad must be one of TilePad.null/zero/max/min")
        return pad
    raise InvalidType("TileType.pad must be a enum TilePad or compile-time integer 0/1/2/3")


def _static_last_axis(shape: "Sequence[int] | _ir_core.MakeTuple") -> "int | None":
    """The tile's innermost dimension when it is a compile-time integer, else None."""
    dims = shape.elements if isinstance(shape, _ir_core.MakeTuple) else shape
    if not dims:
        return None
    last = dims[-1]
    return last if _is_int(last) else _const_int_value(last)


def _validate_subbyte_tile_shape(tt: "TileType") -> None:
    """A sub-byte tile must span whole storage units along the axis its elements pack into.

    Several sub-byte elements share a byte, and only the innermost axis can carry that packing,
    so a tile that ends mid-byte has no address for its own edge. Tensors are exempt: their
    innermost extent may be dynamic, and it is the tile that decides what a transfer touches.
    """
    pack = 8 // tt.dtype.get_bit()
    if pack <= 1:
        return
    last = _static_last_axis(tt.shape)
    if last is not None and last % pack != 0:
        raise InvalidShape(
            f"a {tt.dtype.to_string()} tile's last dimension must be a multiple of {pack} "
            f"({pack} elements share a storage unit), got {last}. Pad the tile to the next "
            f"multiple of {pack}."
        )


_C0_SIZE_BYTE = 32  # pto C0_SIZE_BYTE: one fractal byte-block along the innermost axis

# Conv data layouts. A TileType whose `layout` is one of these selects the pto::ConvTile
# path (multi-dim, L1-only) instead of the 2-D pto::Tile path; see pto/common/type.hpp
# Layout and pto/common/pto_tile.hpp ConvTile/ConvTileShape.
_CONV_LAYOUTS = frozenset(
    {Layout.NC1HWC0, Layout.NDC1HWC0, Layout.NC1HW1HW0C0, Layout.NDC1HW1HW0C0, Layout.FRACTAL_Z, Layout.FRACTAL_Z_3D}
)

# dtypes a pto::ConvTile may carry (a5 CheckConvTileData). Keyed by DataType.to_string()
# because the pybind DataType object is not hashable.
_CONV_TILE_DTYPE_NAMES = frozenset(
    {
        "int8", "uint8", "int16", "uint16", "int32", "uint32",
        "fp8e4m3fn", "fp8e5m2", "fp16", "bfloat16", "fp32",
    }
)


def _is_conv_layout(layout: "Layout | None") -> bool:
    """Whether ``layout`` selects the multi-dim pto::ConvTile path."""
    return layout in _CONV_LAYOUTS


def _conv_c0_elems(dtype: DataType) -> int:
    """C0: elements of one 32-byte block along the innermost conv-tile axis."""
    return _C0_SIZE_BYTE // ((dtype.get_bit() + 7) // 8)


def _validate_conv_tile_type(tt: "TileType") -> None:
    """Validate a conv-layout TileType (pto::ConvTile: L1-only, shape fixed by the layout).

    The per-layout shape contract mirrors pto (a5 TLoad/TExtract):
      NC1HWC0      [N, C1, H, W, C0]            (5D)
      NDC1HWC0     [N, D, C1, H, W, C0]         (6D)
      NC1HW1HW0C0  [N, C1, HW/16, 16, C0]       (5D, whole rows, HoWo 16-aligned)
      NDC1HW1HW0C0 [N, D, C1, HW/16, 16, C0]    (6D, whole rows, HoWo 16-aligned)
      FRACTAL_Z    [C1HW, N/16, 16, C0] (4D) or [C1, H, W, N, C0] (5D, N a multiple of 16)
      FRACTAL_Z_3D [C1DHW, N/16, 16, C0]        (4D)
    where C0 = 32B / sizeof(dtype). The 4D forms spell out the packed ``N/16`` quotient, so only
    the 5D form carries an N that has to be checked for 16-alignment: a non-multiple N would make
    ``BufferSize = Πdims`` cover less than the packed box the layout actually occupies.
    """
    from pypto_pro.runtime.jit import get_current_arch

    arch = get_current_arch()
    if arch not in (NpuArch.DAV_3510, NpuArch.DAV_9201):
        raise NotSupported(
            f"conv-layout tiles are only supported on 3510/9201, got architecture '{arch}'."
        )
    if tt.target_memory != MemorySpace.Mat:
        raise InvalidVal(
            f"a conv-layout tile ({tt.layout.name}) is a pto::ConvTile and must live in L1; "
            f"set target_memory=MemorySpace.Mat, got {tt.target_memory.name}."
        )
    if tt.dtype.to_string() not in _CONV_TILE_DTYPE_NAMES:
        allowed = ", ".join(sorted(_CONV_TILE_DTYPE_NAMES))
        raise InvalidType(f"conv-layout tiles only support dtypes {{{allowed}}}, got {tt.dtype}.")
    if tt.fractal is not None:
        raise InvalidVal(
            f"conv-layout tile ({tt.layout.name}) is a pto::ConvTile; drop the 'fractal' argument "
            f"(got fractal={tt.fractal})."
        )
    if tt.pad is not None:
        raise InvalidVal(
            f"conv-layout tile ({tt.layout.name}) is a pto::ConvTile; drop the 'pad' argument "
            f"(a ConvTile has no padding mode, got pad={tt.pad!r})."
        )
    if tt.compact is not None and tt.compact != 1:
        raise InvalidVal(
            f"conv-layout tile ({tt.layout.name}) is a pto::ConvTile; drop the 'compact' argument "
            f"(a ConvTile is always normal compact mode, got compact={tt.compact!r})."
        )

    shape = _const_shape_ints(tt.shape)
    if shape is None:
        return  # symbolic dimensions: the layout shape contract cannot be checked yet

    c0 = _conv_c0_elems(tt.dtype)
    layout = tt.layout

    def require_rank(rank: int) -> None:
        if len(shape) != rank:
            raise InvalidShape(
                f"TileType with layout {layout.name} requires shape rank {rank}, got rank "
                f"{len(shape)} (shape {tt.shape!r})."
            )

    def require_dim(val: int, want: int, name: str) -> None:
        if val != want:
            raise InvalidShape(
                f"TileType with layout {layout.name} requires its {name} to be "
                f"{want} for dtype {tt.dtype.to_string()}, got {val} (shape {tt.shape!r})."
            )

    def require_multiple_of(val: int, mod: int, name: str) -> None:
        if val % mod != 0:
            raise InvalidShape(
                f"TileType with layout {layout.name} requires its {name} dimension to be a multiple of "
                f"{mod} (the packed fractal box width), got {val} (shape {tt.shape!r})."
            )

    if layout == Layout.NC1HWC0:
        require_rank(5)
        require_dim(shape[-1], c0, "last dimension (C0)")
    elif layout == Layout.NDC1HWC0:
        require_rank(6)
        require_dim(shape[-1], c0, "last dimension (C0)")
    elif layout in (Layout.NC1HW1HW0C0, Layout.NDC1HW1HW0C0):
        require_rank(5 if layout == Layout.NC1HW1HW0C0 else 6)
        require_dim(shape[-2], _FIXED_ROW_SIZE, "second-to-last dimension (the fixed 16 of [HW/16, 16, C0])")
        require_dim(shape[-1], c0, "last dimension (C0)")
    elif layout == Layout.FRACTAL_Z:
        if len(shape) == 5:  # [C1, H, W, N, C0]
            require_multiple_of(shape[-2], _FIXED_ROW_SIZE, "N")
            require_dim(shape[-1], c0, "last dimension (C0)")
        elif len(shape) == 4:  # [C1HW, N/16, 16, C0]
            require_dim(
                shape[-2], _FIXED_ROW_SIZE, "second-to-last dimension (the fixed 16 of [N/16, 16, C0])"
            )
            require_dim(shape[-1], c0, "last dimension (C0)")
        else:
            raise InvalidShape(
                f"TileType with layout FRACTAL_Z requires shape rank 4 ([C1HW, N/16, 16, C0]) or "
                f"5 ([C1, H, W, N, C0]), got rank {len(shape)} (shape {tt.shape!r})."
            )
    elif layout == Layout.FRACTAL_Z_3D:
        require_rank(4)  # [C1DHW, N/16, 16, C0]
        require_dim(shape[-2], _FIXED_ROW_SIZE, "second-to-last dimension (the fixed 16 of [N/16, 16, C0])")
        require_dim(shape[-1], c0, "last dimension (C0)")


def _apply_default_layout(tt: "TileType") -> None:
    from pypto_pro.runtime.jit import get_current_arch

    arch = get_current_arch()

    # 5101：layout 由编译器按角色推导，用户显式声明即报错；Acc / Left 空间禁用。
    if arch == NpuArch.DAV_5101:
        if tt.layout is not None:
            raise InvalidVal(
                f"{arch}: tile layout is derived by the compiler from operand role, "
                f"explicit layout={tt.layout.name} is not allowed"
            )
        if tt.target_memory in (
            MemorySpace.Acc, MemorySpace.Left, MemorySpace.ScaleLeft, MemorySpace.ScaleRight,
        ):
            raise InvalidVal(f"{tt.target_memory.name} memory space is not supported on {arch}")
        default_layout = _DEFAULT_LAYOUTS_L5101.get(tt.target_memory)
        if tt.target_memory == MemorySpace.Mat and tt.dtype == DataType.INT64:
            # Packed per-channel scales must fit in a single linear row for TMovToFb.
            default_layout = Layout.ND
        if default_layout is not None:
            tt.layout = default_layout
        return
    if arch not in (NpuArch.DAV_3510, NpuArch.DAV_9201):
        raise NotSupported(f"PyPTO Pro only supports arch '3510' or '9201', got '{arch}'")
    layout_dict = _DEFAULT_LAYOUTS_3510
    default_layout = layout_dict.get(tt.target_memory)

    if default_layout is None:
        return

    if tt.layout is None:
        tt.layout = default_layout

    # L1 ZZ/NN scale views and the dedicated scale buffers use the PTO MX fractal size.
    is_mx_scale_tile = tt.target_memory in (MemorySpace.ScaleLeft, MemorySpace.ScaleRight) or (
        tt.target_memory == MemorySpace.Mat and tt.layout in (Layout.ZZ, Layout.NN)
    )
    if is_mx_scale_tile:
        if tt.fractal not in (None, _MX_SCALE_FRACTAL):
            raise InvalidFormat(
                f"{tt.target_memory.name} MX scale tiles require fractal={_MX_SCALE_FRACTAL}, got {tt.fractal}"
            )
        tt.fractal = _MX_SCALE_FRACTAL

    allowed_layouts = {default_layout}
    if tt.target_memory == MemorySpace.Mat:
        allowed_layouts.update({Layout.ZN, Layout.ND, Layout.DN})
        if tt.dtype == DataType.FP8E8M0 or (tt.fractal == _MX_SCALE_FRACTAL and arch == NpuArch.DAV_9201):
            allowed_layouts.update({Layout.ZZ, Layout.NN})

    if (
        tt.target_memory in (MemorySpace.Left, MemorySpace.Right, MemorySpace.Acc)
        and tt.layout in _REJECTED_LAYOUTS_ON_3510
    ):
        raise InvalidVal(
            f"{tt.target_memory.name} tiles do not support {tt.layout.name} layout on '{arch}'; "
            f"use the default {default_layout.name} layout instead."
        )

    if tt.layout not in allowed_layouts:
        space_name = tt.target_memory.name
        allowed_text = ", ".join(f.name for f in sorted(allowed_layouts, key=lambda x: x.name))
        raise InvalidVal(
            f"{space_name} tiles require layout in {{{allowed_text}}}, "
            f"got {tt.layout.name}. "
            f"Default for '{arch}' is {default_layout.name}."
        )

    if tt.target_memory == MemorySpace.Acc and tt.dtype in (DataType.FP32, DataType.INT32):
        if tt.fractal not in (None, _ACC_FRACTAL):
            raise InvalidFormat(
                f"Acc tiles with {_frontend_dtype_name(tt.dtype)} require fractal={_ACC_FRACTAL}, "
                f"got {tt.fractal}"
            )
        tt.fractal = _ACC_FRACTAL


# CompactMode enum (pto/type.hpp): Null=0, Normal=1, RowPlusOne=2,
# RowAlignedPadding=3. Any other integer is not a valid compact mode.
_COMPACT_VALUES = frozenset({0, 1, 2, 3})


# ---------------------------------------------------------------------------
# Layout × dtype 合法组合表（按平台 arch 分；9201 当前复用 3510 规则）。
#
# 每个合法组合是一个六元组 (src_loc, dst_loc, src_layout, dst_layout, src_dtype, dst_dtype)，
# 均为 pto-isa 实际支持（static_assert 允许范围）且经真实上板实测。
# 匹配方式：把待校验的操作数解析为同构六元组，六个元素全部相等即命中——
# 不区分同类型/跨类型/量化子表，也不做 src_dtype == dst_dtype 预判。
#
# 表按 op 分组，每组按 src_loc→dst_loc 与排布分类罗列；规则完全相同的
# layout/dtype 组合可由公共 dtype 对生成，最终仍按完整六元组精确匹配。
# ---------------------------------------------------------------------------


def _operand_layout(type_: "_IRTileType | _ir_core.TensorType") -> "Layout | None":
    """Layout of a Tile (hardware_info) or Tensor (tensor_view)."""
    if isinstance(type_, _ir_core.TensorType):
        return type_.tensor_view.layout
    return _tile_layout(type_)  # type: ignore[arg-type]


def _frontend_dtype_name(dtype: DataType) -> str:
    """前端数据类型名（如 ``DT_FP16``），与 ``pl.TileType(dtype=pl.DT_FP16)`` 一致。"""
    raw = str(dtype)
    if raw == "bfloat16":
        return "DT_BF16"
    return f"DT_{raw.upper()}"


@dataclass
class TileType:
    """Tile type descriptor containing shape, dtype, and TileView parameters."""

    shape: "Sequence[int] | _ir_core.MakeTuple"
    dtype: DataType
    target_memory: MemorySpace = MemorySpace.Vec
    valid_shape: Optional[Sequence[int]] = None
    layout: Optional[Layout] = None
    fractal: Optional[int] = None
    pad: Optional[int] = None
    compact: Optional[int] = 1
    strides: Optional[Sequence[int]] = None

    def __post_init__(self):
        _validate_tile_type_params(self)
        self.pad = _normalize_tile_pad(self.pad)
        if _is_conv_layout(self.layout):
            _validate_conv_tile_type(self)
            return
        _validate_subbyte_tile_shape(self)
        _apply_default_layout(self)
        if self.fractal not in (None, _MX_SCALE_FRACTAL, _DEFAULT_FRACTAL, _ACC_FRACTAL):
            raise InvalidFormat(
                f"TileType fractal must be {_MX_SCALE_FRACTAL}, {_DEFAULT_FRACTAL} or {_ACC_FRACTAL}, "
                f"got {self.fractal}."
            )
        _validate_tile_layout_alignments(self)


# Memory-space address alignment requirements (in bytes).
# Hardware constraint: misaligned tile addresses cause silent corruption or
# device-side runtime errors on move/load/store operations.
# - L1 (Mat) buffer:      32-byte alignment
# - L0A (Left) buffer:   512-byte alignment
# - L0B (Right) buffer:  512-byte alignment
# - L0C (Acc) buffer:     64-byte alignment
# - Vec (UB) buffer:      32-byte alignment
# - BiasTable (Bias):     64-byte alignment
# - Fixpipe (Scaling):    128-byte alignment
_MEMORY_ALIGNMENT: dict[MemorySpace, int] = {
    MemorySpace.Mat: 32,
    MemorySpace.Vec: 32,
    MemorySpace.Left: 512,
    MemorySpace.Right: 512,
    MemorySpace.Acc: 64,
    MemorySpace.Bias: 64,
    MemorySpace.Scaling: 128,
    MemorySpace.ScaleLeft: 32,
    MemorySpace.ScaleRight: 32,
}


def _validate_tile_addr_alignment(
    addr: int,
    target_memory: MemorySpace,
    span: "Span | None" = None,
) -> None:
    """Validate that a tile address is properly aligned for its memory space.

    Raises ValueError with a descriptive message if the address is misaligned.
    """
    required = _MEMORY_ALIGNMENT.get(target_memory)
    if required is None:
        return  # DDR has no enforced tile alignment
    if addr % required != 0:
        mem_name = str(target_memory).replace("MemorySpace.", "")
        raise InvalidTile(
            f"Tile address 0x{addr:05X} ({addr}) is not {required}-byte aligned "
            f"for memory space {mem_name}. "
            f"Address must be a multiple of {required}.",
            span=span,
        )


def _get_memory_capacity(target_memory: MemorySpace, span: Span | None = None) -> int:
    """On-chip buffer capacity (bytes) for ``target_memory``.

    The target platform comes from the pypto_pro compile flow: ``pl.jit``
    resolves arch (explicit argument, PYPTOPRO_JIT_ARCH, or hardware probe)
    and exports it via PYPTOPRO_JIT_ARCH before kernel parsing, so reading it
    here is reliable. The capacity is queried per-target via
    ``pypto_impl.GetMemoryLimitForArch`` (state-free, no platform-switch
    staleness), which also owns the memory-space key mapping and the arch ->
    platform ini selection. Returns 0 (caller warns and skips validation)
    when the capacity cannot be determined, instead of failing the build.
    """
    from pypto_pro.runtime.jit import get_current_arch
    from pypto_pro.runtime.platform import get_memory_limit

    arch = get_current_arch()
    cap = get_memory_limit(arch, target_memory.name)
    if cap <= 0 and target_memory in (
        MemorySpace.Vec, MemorySpace.Mat, MemorySpace.Left, MemorySpace.Right,
        MemorySpace.Acc, MemorySpace.Bias, MemorySpace.Scaling,
        MemorySpace.ScaleLeft, MemorySpace.ScaleRight,
    ):
        _warn_located(
            f"Cannot determine {target_memory.name} capacity for arch {arch}; tile capacity validation "
            "was skipped. Check the installed platform ini and native bindings.",
            CapacityUnknown,
            span,
        )
    # The platform ini reports the software-usable UB size, which may be smaller
    # than the physical buffer (e.g., ub_size=253952 = 256K - 8K reserved). Tile
    # address capacity must be checked against the physical buffer size.
    if target_memory == MemorySpace.Vec and cap == 256 * 1024 - 8 * 1024:
        cap = 256 * 1024
    return cap


def _validate_tile_addr_capacity(
    addr: int,
    size: int,
    target_memory: MemorySpace,
    span: "Span | None" = None,
) -> None:
    """Validate that addr + size does not exceed the buffer capacity.

    Mirrors SA-0353 in ``tassign_check.hpp`` (``end_addr <= capacity``).
    Also rejects negative addresses and non-positive sizes, which are
    nonsensical for on-chip buffer allocation and would silently bypass
    the capacity check (negative addr wraps to a large uint at runtime).
    Without this check, an out-of-bounds tile address silently passes
    compilation and triggers an AICore hardware trap (error 507015) at runtime.
    """
    mem_name = str(target_memory).replace("MemorySpace.", "")
    if addr < 0:
        raise InvalidTile(
            f"Tile addr {addr} is negative for memory space {mem_name}. "
            f"Address must be a non-negative integer.", span=span,
        )
    if size <= 0:
        raise InvalidTile(
            f"Tile size {size} must be positive for memory space {mem_name}.", span=span,
        )
    capacity = _get_memory_capacity(target_memory, span)
    if capacity <= 0:
        return
    end_addr = addr + size
    if end_addr > capacity:
        raise OutOfRange(
            f"Tile addr 0x{addr:X} + size {size} (0x{end_addr:X}) exceeds "
            f"{mem_name} capacity 0x{capacity:X} ({capacity} bytes). "
            f"Use a smaller address so that addr + tile_size <= {capacity}.", span=span,
        )


_MAKE_TILE_HINT = (
    "A tile occupies a fixed range of its memory space, so it needs an address, "
    "e.g. pl.make_tile(tile_type, addr=0x0); use pl.make_tile_group(type=..., "
    "addrs=..., depth=...) to lay several tiles out from one base address."
)


def tile_slot_size(shape: "Sequence[int] | _ir_core.MakeTuple", dtype: DataType) -> int:
    """Byte footprint of one tile, derived from its static shape and dtype.

    Shared by pl.make_tile()'s byte span and make_tile_group()'s slot stride,
    so a group slot is exactly as wide as a standalone tile of the same TileType.
    Sub-byte elements are packed before the total is rounded up to whole bytes.

    Raises ValueError when the shape is not a tuple of compile-time positive
    integers.
    """
    dims = list(shape.elements) if isinstance(shape, _ir_core.MakeTuple) else list(shape)
    static_dims = _const_shape_ints(dims)
    if static_dims is None:
        raise DynamicShapeUnsupported(f"tile shape must contain compile-time integers, got {dims}")
    if any(dim <= 0 for dim in static_dims):
        raise InvalidShape(f"tile shape dimensions must be positive, got {static_dims}")
    elems = 1
    for dim in static_dims:
        elems *= dim
    return (elems * int(dtype.get_bit()) + 7) // 8


def _const_shape_ints(shape) -> list[int] | None:
    """Read descriptor dimensions represented by Python ints or IR constants."""
    values = shape.elements if isinstance(shape, _ir_core.MakeTuple) else shape
    if not isinstance(values, (list, tuple)):
        return None
    dims = [value if _is_int(value) else _const_int_value(value) for value in values]
    return None if any(value is None for value in dims) else dims


# Tile config constants, mirrored from pto_tile.hpp TileConfig.
_ALIGNED_SIZE = 32  # alignedSize
_FIXED_ROW_SIZE = 16  # fixedRowSize
_FIXED_COL_SIZE = 16  # fixedColSize
_FIXED_MX_ROW_SIZE = 16  # fixedMxRowSize
_FIXED_MX_COL_SIZE = 2  # fixedMxColSize


def _validate_tile_layout_alignments(tt: "TileType") -> None:
    """Reject tile shapes the pto::Tile static_asserts would reject in kernel C++.

    Must run after ``_apply_default_layout`` so the effective layout and fractal
    defaults (Acc FP32/INT32 -> 1024, MX scale -> 32) are already in place;
    otherwise a boxed layout would be checked against the wrong inner box.
    """
    shape = _const_shape_ints(tt.shape)
    if shape is None or len(shape) < 2:
        return  # runtime dims or rank<2: no compile-time alignment to validate
    rows, cols = shape[0], shape[1]
    if rows <= 0 or cols <= 0:
        return
    dtype_size = max(1, (tt.dtype.get_bit() + 7) // 8)

    # A 1-wide tile has only its rows left to align, so the ISA accepts it in one
    # encoding only: BLayout::RowMajor needs Cols * sizeof(dtype) % 32 == 0, which
    # a 1-wide tile cannot satisfy, and codegen therefore emits ColMajor (DN). A
    # fractal layout would be silently rewritten (e.g. ZN on a [N, 1] tile -> NN).
    if tt.layout is not None and cols == 1 and tt.layout not in (
        Layout.DN,
    ):
        raise InvalidFormat(
            f"a tile whose last axis is 1 requires layout DN, got {tt.layout.name}: a "
            f"1-wide tile cannot meet the 32-byte column alignment a fractal layout needs, so "
            f"it is always emitted column-major. Use layout=pl.DN, or "
            f"widen the tile if you need {tt.layout.name}."
        )

    # Bias tiles are emitted NoneBox with Rows == 1: only the column stride matters.
    if tt.target_memory == MemorySpace.Bias:
        stride = cols * dtype_size
        if stride % _ALIGNED_SIZE != 0:
            raise InvalidShape(
                f"TileType Bias tile shape {tt.shape!r} {cols} * {dtype_size}B = "
                f"{stride}B must be {_ALIGNED_SIZE}-byte aligned (minimum "
                f"shape [1, {_ALIGNED_SIZE // dtype_size}] for "
                f"dtype {tt.dtype.to_string()})."
            )
        return

    slayout = _LAYOUT_TO_BS[tt.layout][1] if tt.layout is not None else 0

    # NoneBox (ND/DN, or Vec without a layout): the leading stride must be
    # 32-byte aligned; the stride axis is Cols for RowMajor and Rows for ColMajor.
    if slayout == 0:
        blayout = _LAYOUT_TO_BS[tt.layout][0] if tt.layout is not None else 1
        if cols == 1:
            blayout = 2  # codegen forces ColMajor on 1-wide tiles
        dim = cols if blayout == 1 else rows
        dim_name = "Cols" if blayout == 1 else "Rows"
        stride = dim * dtype_size
        if stride % _ALIGNED_SIZE != 0:
            raise InvalidType(
                f"Tile with {tt.layout.name if tt.layout is not None else 'default'} layout "
                f"(no inner box) requires {dim_name} * sizeof(dtype) = {dim} * {dtype_size} "
                f"= {stride} to be {_ALIGNED_SIZE}-byte aligned, got remainder "
                f"{stride % _ALIGNED_SIZE}. Pad {dim_name} so that "
                f"{dim_name} * sizeof(dtype) is a multiple of {_ALIGNED_SIZE}."
            )
        return

    # Boxed layout (NZ/ZN/ZZ/NN): inner box mirrors pto_tile.hpp Tile::getInnerRow/
    # getInnerCol — fractalCSize (_ACC_FRACTAL=1024) is fixed 16x16; fractalMxSize
    # (_MX_SCALE_FRACTAL=32) and fractalABSize (_DEFAULT_FRACTAL=512) follow slayout:
    # inner RowMajor → 16 x other, inner ColMajor → other x 16, where
    # other = alignedSize / sizeof(dtype) for 512 and fixedMxColSize(2) /
    # fixedMxRowSize(16) for 32.
    fractal = tt.fractal if tt.fractal is not None else _DEFAULT_FRACTAL
    if fractal == _ACC_FRACTAL:
        inner_rows, inner_cols = _FIXED_ROW_SIZE, _FIXED_COL_SIZE
    elif fractal == _MX_SCALE_FRACTAL:
        if slayout == 1:  # isInnerRowMajor → fixedMxRowSize=16, fixedMxColSize=2
            inner_rows, inner_cols = _FIXED_MX_ROW_SIZE, _FIXED_MX_COL_SIZE
        else:  # inner ColMajor → fixedMxColSize=2, fixedMxRowSize=16
            inner_rows, inner_cols = _FIXED_MX_COL_SIZE, _FIXED_MX_ROW_SIZE
    else:  # fractal == _DEFAULT_FRACTAL
        other_side = _ALIGNED_SIZE // dtype_size
        if slayout == 1:  # inner RowMajor (NZ, ZZ)
            inner_rows, inner_cols = _FIXED_ROW_SIZE, other_side
        else:  # inner ColMajor (ZN, NN)
            inner_rows, inner_cols = other_side, _FIXED_COL_SIZE

    layout_name = tt.layout.name if tt.layout is not None else "default"
    _pfx = f"Tile with {layout_name} layout (fractal={fractal})"
    if not (
        tt.target_memory == MemorySpace.Vec or fractal == _MX_SCALE_FRACTAL or rows == 1 or rows % inner_rows == 0
    ):
        raise InvalidVal(
            f"{_pfx} requires Rows ({rows}) to be a multiple of inner box rows "
            f"({inner_rows}), got remainder {rows % inner_rows}. "
            f"Pad Rows to a multiple of {inner_rows}, "
            f"or use Vec memory space, or set Rows=1."
        )
    if cols % inner_cols != 0:
        raise InvalidVal(
            f"{_pfx} requires Cols ({cols}) to be a multiple of inner box cols "
            f"({inner_cols}), got remainder {cols % inner_cols}. "
            f"Pad Cols to a multiple of {inner_cols}."
        )


def _validate_tile_type_params(tt: "TileType") -> None:
    """Reject invalid TileType parameter values early with actionable errors.

    Runs in ``TileType.__post_init__`` so both the AST-parsed path
    (``pl.TileType(...)`` inside a kernel) and direct Python construction are
    covered. Invalid values otherwise surface as opaque device/runtime errors
    (e.g. zero/negative tile sizes, misaligned derived addresses).
    """
    if not isinstance(tt.dtype, DataType):
        raise InvalidType(
            f"TileType dtype must be a pl.DT_* / DataType value, got {tt.dtype!r} "
            f"({type(tt.dtype).__name__})."
        )
    if not isinstance(tt.target_memory, MemorySpace):
        raise InvalidType(
            f"TileType target_memory must be a pl.MemorySpace value, got {tt.target_memory!r} "
            f"({type(tt.target_memory).__name__})."
        )
    if tt.target_memory == MemorySpace.DDR:
        raise NotSupported(
            "TileType target_memory does not support MemorySpace.DDR: a tile is a compile-time "
            "on-chip buffer, while DDR is off-chip GM.",
            hint="Use an on-chip memory space, e.g. target_memory=pl.MemorySpace.Vec.",
        )

    shape = _const_shape_ints(tt.shape)
    if shape is None:
        # Symbolic/dynamic dimensions (e.g. a runtime tensor dim) are allowed to
        # survive into the TileType; consuming code (make_tile/make_tile_group)
        # reports them when a compile-time size is actually required.
        pass
    else:
        if not shape:
            raise InvalidShape(f"TileType shape must not be empty, got {tt.shape!r}.")
        if any(s <= 0 for s in shape):
            raise InvalidArgument(
                f"TileType shape dimensions must be positive, got {tt.shape!r}. "
                f"Zero or negative tile dimensions produce invalid tile allocations."
            )

        if tt.target_memory == MemorySpace.Bias and shape[0] != 1:
            raise InvalidShape(
                f"TileType Bias tiles must have exactly 1 row (hardware Rows==1 constraint, "
                f"see TMatmul.hpp/TMov.hpp), got shape {tt.shape!r} with {shape[0]} rows. "
                f"Use shape=[1, N] for the Bias tile."
            )

    valid_shape = _const_shape_ints(tt.valid_shape)
    if valid_shape is not None and shape is not None:
        if len(valid_shape) != len(shape):
            raise InvalidShape(
                f"TileType valid_shape {tt.valid_shape!r} has rank {len(valid_shape)}, "
                f"which must match shape rank {len(shape)}."
            )
        for vs, s in zip(valid_shape, shape):
            if vs == -1:
                continue  # -1: dynamic valid dimension, set at runtime
            if vs <= 0:
                raise InvalidShape(
                    f"TileType valid_shape dimensions must be positive or -1 (dynamic), "
                    f"got {tt.valid_shape!r}."
                )
            if vs > s:
                raise InvalidShape(
                    f"TileType valid_shape dimension {vs} exceeds tile shape dimension {s}."
                )

    if tt.fractal is not None and not _is_int(tt.fractal):
        raise InvalidType(f"TileType fractal must be an integer, got {tt.fractal!r}.")

    if tt.compact is not None:
        if isinstance(tt.compact, bool) or not isinstance(tt.compact, int) or tt.compact not in _COMPACT_VALUES:
            raise InvalidArgument(
                f"TileType compact must be one of {sorted(_COMPACT_VALUES)} "
                f"(CompactMode: null=0/normal=1/row_plus_one=2/row_aligned_padding=3), "
                f"got {tt.compact!r}."
            )

    if tt.strides is not None:
        if not _is_conv_layout(tt.layout):
            got = tt.layout.name if tt.layout is not None else "none"
            raise InvalidVal(
                f"TileType strides is only supported for a conv-layout "
                f"(NDC1HWC0/NC1HWC0/FRACTAL_Z/FRACTAL_Z_3D) tile; drop the 'strides' argument "
                f"(got strides={tt.strides!r} with layout {got})."
            )
        if (
            not isinstance(tt.strides, (list, tuple)) or len(tt.strides) != 2
            or any(not _is_int(s) or not 1 <= s <= 255 for s in tt.strides)
        ):
            raise InvalidArgument(
                f"TileType strides must be [stride_h, stride_w] of positive integers not exceeding 255, "
                f"got {tt.strides!r}."
            )


def make_mutex_tile_expr(
    shape: "Sequence[int] | _ir_core.MakeTuple",
    dtype: DataType,
    target_memory: MemorySpace,
    *,
    addr: "int",
    size: "int | None" = None,
    valid_shape: "Sequence[int] | _ir_core.MakeTuple | None" = None,
    layout: "Layout | None" = None,
    fractal: "int | None" = None,
    pad: "int | None" = None,
    compact: "int | None" = 1,
    strides: "Sequence[int] | None" = None,
    mutex_ids: "Sequence[int | Expr] | _ir_core.MakeTuple" = (),
    span: "Span | None" = None,
) -> Expr:
    """Create the block.make_mutex_tile allocation expression used by block buffers.

    This is the IR builder, which takes the tile's fields spread out. The DSL
    entry point is ``pl.make_tile(tile_type, *, addr)``, whose parse
    handler unpacks the TileType and calls this without mutex IDs. Framework
    callers can supply mutex_ids; omission binds no IDs. Both paths create
    the same internal op, with an empty mutex tuple for the zero-ID case.

    ``addr`` is required: it is what attaches a MemRef to the tile type, and a
    tile without one is placed nowhere in particular. ``size`` defaults to the
    footprint derived from ``shape`` and ``dtype``. The internal ``size`` override
    describes an allocation larger than that footprint; it is not exposed by the DSL.
    """
    actual_span = span or _span()
    shape_tuple = _to_make_tuple(shape, actual_span)
    valid_shape_tuple = (
        _to_make_tuple(valid_shape, actual_span) if valid_shape is not None else _ir_core.MakeTuple([], actual_span)
    )
    args = [shape_tuple, valid_shape_tuple, _to_make_tuple(mutex_ids, actual_span)]
    blayout: "int | None" = None
    slayout: "int | None" = None
    conv_layout: "int | None" = None
    if layout is not None:
        if _is_conv_layout(layout):
            # A conv layout has no blayout/slayout (2-D box) form; carry it as the
            # conv_layout attr so codegen can emit pto::ConvTile with the matching pto Layout.
            conv_layout = int(layout)
        else:
            b, s = _LAYOUT_TO_BS[layout]
            blayout = b
            slayout = s
    kwargs: dict[str, Any] = {
        "dtype": dtype,
        "target_memory": target_memory,
        "blayout": blayout,
        "slayout": slayout,
        "fractal": fractal,
        "pad": pad,
        "compact": compact,
        "conv_layout": conv_layout,
    }
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    if strides is not None:
        kwargs["stride_h"], kwargs["stride_w"] = strides
    if addr is None:
        raise InvalidVal(f"make_mutex_tile_expr() requires 'addr', but it is missing. {_MAKE_TILE_HINT}", span=span)
    if size is None:
        try:
            size = tile_slot_size(shape_tuple, dtype)
        except PyptoProError as exc:
            raise InvalidOperation(
                f"pl.make_tile() cannot derive its byte span from the tile type: {message_of(exc)}. "
                "Use a static positive shape in pl.TileType.",
                span=span,
            ) from exc
    if not _is_int(addr):
        addr = require_const_int(addr, subject="make_mutex_tile_expr addr")
    if not _is_int(size):
        size = require_const_int(size, subject="make_mutex_tile_expr size")
    _validate_tile_addr_alignment(addr, target_memory, span)
    _validate_tile_addr_capacity(addr, size, target_memory, span)
    current_mem_id = getattr(_mem_id_state, "value", 0) + 1
    _mem_id_state.value = current_mem_id
    kwargs["memref_addr"] = addr
    kwargs["memref_size"] = size
    kwargs["memref_id"] = current_mem_id
    return _ir_core.create_op_call("block.make_mutex_tile", args, kwargs, actual_span)


# ---------------------------------------------------------------------------
# Value-facing implementations — registered at import time
# ---------------------------------------------------------------------------


@op_impl("TileType")
def _build_tile_type(
    self, *, shape: Expr, dtype: DataType, target_memory: MemorySpace = MemorySpace.Vec,
    valid_shape: Expr | None = None, layout: Layout | None = None, fractal: Expr | None = None,
    pad: TilePad | Expr | None = None, compact: Expr | None = None, strides: Expr | None = None, span: Span,
) -> TileType:
    try:
        shape = require_const_int_list(shape, subject="shape")
        valid_shape = None if _is_none(valid_shape) else require_const_int_list(valid_shape, subject="valid_shape")
        strides = None if _is_none(strides) else require_const_int_list(strides, subject="strides")
    except InvalidType as error:
        error.hint = (
            "TileType shape/valid_shape must contain compile-time constants; "
            "use pl.set_validshape() for a runtime valid shape."
        )
        raise

    kwargs = {}
    if not _is_none(pad):
        kwargs["pad"] = pad if isinstance(pad, TilePad) else require_const_int(pad, subject="pad")
    # An omitted compact uses TileType's default; an explicit DSL None is an IR expression.
    if compact is not None:
        kwargs["compact"] = None if _is_none(compact) else require_const_int(compact, subject="compact")
    return TileType(
        shape=shape, dtype=dtype, target_memory=target_memory, valid_shape=valid_shape,
        layout=None if _is_none(layout) else layout,
        fractal=None if _is_none(fractal) else require_const_int(fractal, subject="fractal"),
        strides=strides,
        **kwargs,
    )


@op_impl("make_tile")
def _build_make_tile(self, tile_type, /, *, addr, span: Span) -> Expr:
    kwargs = vars(tile_type).copy()
    try:
        kwargs["addr"] = require_const_int(addr, subject="'addr'")
    except InvalidType as error:
        error.hint = (
            "addr is fixed while parsing; pass a literal, or a variable bound to "
            "literals/constants — not a runtime value such as a tensor shape or loop index"
        )
        raise
    tile = make_mutex_tile_expr(**kwargs, span=span)
    self._record_tile_high_water(tile)
    return tile


@op_impl("reserve_memory")
def _build_reserve_memory(self, addr, size, *, target_memory=MemorySpace.Vec, span: Span) -> Expr:
    addr_value = require_const_int(addr, subject="pl.reserve_memory addr", lower_bound=0, alignment=32)
    size_value = require_const_int(size, subject="pl.reserve_memory size", lower_bound=1)
    if not isinstance(target_memory, MemorySpace):
        raise InvalidType(
            f"pl.reserve_memory target_memory must be a pl.MemorySpace value, got {target_memory!r} "
            f"({type(target_memory).__name__})."
        )
    if target_memory in (MemorySpace.DDR, MemorySpace.Local):
        raise NotSupported(
            f"pl.reserve_memory target_memory does not support MemorySpace.{target_memory.name}: "
            "reserve_memory declares an on-chip buffer range.",
            hint="Use an on-chip memory space, e.g. target_memory=pl.MemorySpace.Vec.",
        )
    if target_memory == MemorySpace.Vec:
        self._record_vec_high_water(addr_value, size_value)
    return addr


# ---------------------------------------------------------------------------
# reinterpret — Tile/TileGroup metadata reinterpretation (zero data movement)
# ---------------------------------------------------------------------------


def _ir_reinterpret(
    src: Expr, *, shape: "Sequence[int] | None" = None,
    dtype: "DataType | None" = None, layout: "Layout | None" = None,
    span: "Span | None" = None,
) -> Expr:
    """Keep the runtime source explicit; the backend binds its current address."""
    actual_span = span or _span()
    if not isinstance(src.type, _IRTileType):
        raise InvalidType(f"reinterpret: expected a Tile, got {type(src.type).__name__}")
    source_type = src.type
    if source_type.memref is None:
        raise InvalidArgument(
            "reinterpret: source tile has no MemRef (bind it with pl.make_tile first)",
        )
    new_shape = list(shape) if shape is not None else _static_shape_ints(source_type.shape, "reinterpret: source")
    new_dtype = dtype if dtype is not None else source_type.dtype
    new_layout = layout if layout is not None else _tile_layout(source_type)
    if _is_conv_layout(new_layout):
        raise NotSupported(
            "reinterpret: the target layout of a reinterpret cannot be a conv layout "
            "(conv-layout tiles support declaration and allocation only); to reinterpret a "
            "conv-layout tile, specify an explicit non-conv layout",
            span=span,
        )
    b, s = _LAYOUT_TO_BS[new_layout]
    return _ir_core.create_op_call(
        "block.reinterpret", [src, _to_make_tuple(new_shape, actual_span)],
        {"dtype": new_dtype, "blayout": b, "slayout": s}, actual_span,
    )


@op_impl("reinterpret")
def _build_reinterpret(
    self, tile: Expr, /, *, dtype: DataType | None = None, shape: Expr | None = None,
    layout: Layout | None = None, span: Span,
) -> Expr:
    kwargs = {"dtype": dtype, "shape": shape, "layout": layout}
    for key, value in kwargs.items():
        if _is_none(value):
            kwargs[key] = None

    new_shape = kwargs.get("shape")
    if new_shape is not None:
        new_shape = require_const_int_list(
            new_shape, subject="shape", min_length=1,
        )
        kwargs["shape"] = new_shape

    if kwargs.get("dtype") is None and kwargs.get("shape") is None and kwargs.get("layout") is None:
        raise InvalidType(
            "pl.reinterpret() requires at least one of dtype/shape/layout to override",
            hint="e.g. pl.reinterpret(tile, shape=[64, 64], dtype=pl.DT_BF16)",
        )

    if kwargs.get("dtype") is not None and kwargs.get("shape") is None:
        raise InvalidShape(
            "pl.reinterpret() 'shape' is required when 'dtype' changes",
            hint="state the new element count explicitly: pl.reinterpret(tile, dtype=..., shape=[rows, cols])",
        )

    # All override args are validated once above, before dispatch: neither the
    # tile branch nor the tile_group branch re-validates them. The "is a Tile"
    # check lives in _ir_reinterpret, which both branches go through.
    if self.is_tile_group(tile):
        return self._build_reinterpreted_group(tile, kwargs, span)

    new_tile = _ir_reinterpret(tile, shape=new_shape, dtype=kwargs.get("dtype"), layout=kwargs.get("layout"), span=span)
    self._transfer_auto_mutex_type(new_tile, tile)

    # The reinterpreted tile shares the source's buffer, so it inherits the group
    # origin. It is a new tile with its own extent, not another name for the source.
    self._transfer_group_metadata(new_tile, tile, alias=False)
    return new_tile


def _static_shape_ints(shape: Sequence[Expr], what: str) -> list[int]:
    """Read the compile-time integer dimensions of a tile/tensor type."""
    return [require_const_int(dim, subject=f"{what} shape dimension") for dim in shape]


def _mark_valid_shape_modified(parser, tile: Expr) -> None:
    """Record that ``tile`` gets a runtime valid shape.

    Batch moves derive their extent from the shape known at parse time, so an
    operand whose valid shape may change at runtime must stay on the per-pair
    single-move path. A tile of a group is recorded by its group and slot, so
    another spelling of the same slot is recognised while the other slots of the
    group keep merging. A tile without a group is recorded by its alias root.
    """
    modified = getattr(parser, "valid_shape_modified", None)
    if modified is None:
        return
    keys = _slot_keys(parser, tile)
    modified.update(keys)
    if keys:
        return
    root = parser.alias_root_of(tile) if hasattr(parser, "alias_root_of") else tile
    if root is not None:
        modified.add(root)


def _slot_keys(parser, tile) -> tuple:
    """``(group identity, slot)`` for each group slot ``tile`` refers to."""
    buffer_refs_of = getattr(parser, "buffer_refs_of", None)
    if buffer_refs_of is None:
        return ()
    return tuple((id(ref.buffer), ref.slot) for ref in buffer_refs_of(tile))


@op_impl("set_validshape")
def _build_set_validshape(self, tile: Expr, shape: Expr, *, span: Span) -> Expr:
    if self.is_tile_group(tile):
        group_var = tile

        # tile_group_meta is keyed by the handle expression itself, not by id():
        # an id() lookup never hits, silently collapsing the group to one tile.
        meta = self.tile_group_meta.get(group_var, (1, None))
        n_tiles = meta[0]
        tiles = self.lower_attr_access(group_var, "tiles", span)

        _mark_valid_shape_modified(self, group_var)
        for i in range(n_tiles):
            tile_ir = _ir_core.GetItemExpr(tiles, ConstInt(i, DataType.INT64, span), span)
            vs_call = _ir_set_validshape(tile_ir, shape, span=span)
            self.builder.emit(_ir_core.AssignStmt([], vs_call, span))

        return ConstInt(0, DataType.INT64, span)

    _mark_valid_shape_modified(self, tile)
    return _ir_set_validshape(tile, shape, span=span)
