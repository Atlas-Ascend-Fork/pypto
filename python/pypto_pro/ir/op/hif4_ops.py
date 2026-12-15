# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""HiF4 (HF4 / HF4_SCALE) specifics shared by the data-movement ops and the JIT.

The HiF4 dtypes and GM layouts stay registered in the IR for every arch, but PyPTO Pro
supports them on DAV_9201 only. This module keeps the pieces that are specific to them --
the layout set, the extra layout/dtype combinations, the ``load_tile`` offset mapping, the
transposed-order rejection and the arch check -- so that ``memory_ops`` and ``jit`` only
hold thin call sites.
"""

from __future__ import annotations

from pypto.pypto_impl import NpuArch
from pypto.pypto_impl import ir as _ir_core
from pypto.pypto_impl.ir import ConstInt, DataType, Layout, Span

from ..._errors import InvalidFormat, InvalidShape, NotSupported
from .._utils import _const_int_value

# HF4 scale GM layouts. Their orientation (A=>ZZ, B=>NN) is fixed by the declaration and
# the ISA exposes no transposed load/extract for them, so `order` transposition is rejected.
HF4_SCALE_LAYOUTS: tuple[Layout, ...] = (
    Layout.HIF4_SCALE_ND,
    Layout.HIF4_SCALE_DN,
    Layout.HIF4_A_ZZ,
    Layout.HIF4_B_NN,
)

# The ND / DN pair stores packed hif4_scale words; A_ZZ / B_NN are plain uint8 patches.
HF4_SCALE_WORD_LAYOUTS: tuple[Layout, ...] = (Layout.HIF4_SCALE_ND, Layout.HIF4_SCALE_DN)

# 9201 在共用组合表之外额外支持的 load 组合（HiF4 权重 / 缩放系数，仅 9201 生效）。
_LOAD_COMBOS = (
    ("GM", "Mat", Layout.ND, Layout.NZ, DataType.HF4, DataType.HF4),
    ("GM", "Mat", Layout.DN, Layout.ZN, DataType.HF4, DataType.HF4),
    ("GM", "Mat", Layout.NZ, Layout.NZ, DataType.HF4, DataType.HF4),
    ("GM", "Mat", Layout.HIF4_SCALE_ND, Layout.ZZ, DataType.HF4_SCALE, DataType.UINT8),
    ("GM", "Mat", Layout.HIF4_SCALE_DN, Layout.NN, DataType.HF4_SCALE, DataType.UINT8),
    ("GM", "Mat", Layout.HIF4_A_ZZ, Layout.ZZ, DataType.UINT8, DataType.UINT8),
    ("GM", "Mat", Layout.HIF4_B_NN, Layout.NN, DataType.UINT8, DataType.UINT8),
)

# 9201 在共用组合表之外额外支持的 extract 组合（HiF4 权重 / 缩放系数，仅 9201 生效）。
_EXTRACT_COMBOS = (
    ("Mat", "Left", Layout.NZ, Layout.NZ, DataType.HF4, DataType.HF4),
    ("Mat", "Left", Layout.ND, Layout.NZ, DataType.HF4, DataType.HF4),
    ("Mat", "Left", Layout.ZN, Layout.NZ, DataType.HF4, DataType.HF4),
    ("Mat", "Right", Layout.NZ, Layout.ZN, DataType.HF4, DataType.HF4),
    ("Mat", "Right", Layout.ZN, Layout.ZN, DataType.HF4, DataType.HF4),
    ("Mat", "ScaleLeft", Layout.ZZ, Layout.ZZ, DataType.UINT8, DataType.UINT8),
    ("Mat", "ScaleRight", Layout.NN, Layout.NN, DataType.UINT8, DataType.UINT8),
)

# 按操作索引的 9201 额外组合表（仅非量化路径）。
_COMBOS_BY_OP = {
    "load": _LOAD_COMBOS,
    "load_tile": _LOAD_COMBOS,
    "extract": _EXTRACT_COMBOS,
}

# HF4 / HIF4-only dtypes and layouts. They remain registered in the IR (so offline /
# arch-agnostic tooling can represent them) but are DAV_9201-only at the PyPTO Pro level;
# any kernel that declares them for another target arch is rejected right after parsing.
ONLY_DTYPES = (DataType.HF4, DataType.HF4_SCALE)
ONLY_LAYOUTS = (
    Layout.HIF4_SCALE_ND,
    Layout.HIF4_SCALE_DN,
    Layout.HIF4_A_ZZ,
    Layout.HIF4_B_NN,
)
_TYPE_CHILD_ATTRS = (
    "stmts", "targets", "value", "args", "then_body", "else_body", "body",
    "return_vars", "iter_args", "loop_var", "condition", "operands", "elements",
)


def extra_combos(op: str, arch: NpuArch, quant: bool) -> tuple | None:
    """Layout/dtype combinations ``op`` supports on ``arch`` beyond the shared table."""
    if quant or arch != NpuArch.DAV_9201:
        return None
    return _COMBOS_BY_OP.get(op)


def compute_hf4_scale_tile_offsets(
    tile_offsets: _ir_core.MakeTuple,
    tile_shape: list,
    src_layout: Layout,
    span: Span,
) -> _ir_core.MakeTuple:
    """Convert HF4-scale tile-block indices into the word-based offsets codegen reads.

    An HF4 scale Tensor is declared ``[K // 64 groups, X]`` while its bytes are laid
    out ``[X, groups]``; the UINT8 L1 Tile packs four uint8 per K group. The L1 Tile's
    group axis is its columns for the ``ND`` family and its rows for the ``DN`` family.
    A tile-block offset advances a whole Tile, so the group axis moves ``extent // 4``
    words and the X axis moves its full extent. The resulting tuple is ``[group, X]``,
    which is exactly what ``block.load`` uses to form the word start address.
    """
    if src_layout not in HF4_SCALE_WORD_LAYOUTS:
        raise InvalidFormat(
            f"load_tile: HF4 scale tensors require the HIF4_SCALE_ND or HIF4_SCALE_DN "
            f"layout, got {src_layout}"
        )
    group_is_cols = src_layout == Layout.HIF4_SCALE_ND
    group_extent = tile_shape[1] if group_is_cols else tile_shape[0]
    x_extent = tile_shape[0] if group_is_cols else tile_shape[1]
    group_pitch = _const_int_value(group_extent)
    x_pitch = _const_int_value(x_extent)
    if group_pitch is None or group_pitch % 4 != 0:
        raise InvalidShape(
            f"load_tile: an HF4 scale Tile's group-axis extent must be a static multiple of 4, "
            f"got {group_extent}"
        )
    if x_pitch is None:
        raise InvalidShape(
            f"load_tile: an HF4 scale Tile's non-group-axis extent must be static, got {x_extent}"
        )

    group_offset, x_offset = tile_offsets.elements
    group_scale = ConstInt(group_pitch // 4, DataType.INT64, span)
    x_scale = ConstInt(x_pitch, DataType.INT64, span)
    offsets = []
    for block, scale in ((group_offset, group_scale), (x_offset, x_scale)):
        if isinstance(block, ConstInt):
            offsets.append(ConstInt(block.value * scale.value, DataType.INT64, span))
        else:
            offsets.append(_ir_core.Mul(block, scale, DataType.INT64, span))
    return _ir_core.MakeTuple(offsets, span)


def reject_transposed_order(op_name: str, src_layout: Layout | None, is_transpose: bool,
                            tile_dims: list | None) -> None:
    """Reject an ``order`` that transposes a load from an HF4 scale GM layout."""
    if src_layout in HF4_SCALE_LAYOUTS and (
        is_transpose or (tile_dims is not None and tile_dims != [0, 1])
    ):
        raise NotSupported(
            f"{op_name}: HF4 scale tensors follow their declared layout; order transposition "
            f"is not supported, got tile_dims {tile_dims}"
        )


def _iter_ir_types(root):
    """Yield every declared Type reachable from an IR node (params, stmt targets, exprs)."""
    seen = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node is None:
            continue
        if isinstance(node, (list, tuple)):
            stack.extend(node)
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        node_type = getattr(node, "type", None)
        if node_type is not None:
            yield node_type
        for name in _TYPE_CHILD_ATTRS:
            child = getattr(node, name, None)
            if isinstance(child, (list, tuple)):
                stack.extend(child)
            elif isinstance(child, _ir_core.IRNode):
                stack.append(child)


def first_hf4_decl(programs):
    """Return a description of the first HF4 dtype / HIF4 layout found, or None."""
    for program in programs.values():
        if program is None:
            continue
        for func in program.functions.values():
            for root in [*func.params, func.body]:
                for type_ in _iter_ir_types(root):
                    dtype = getattr(type_, "dtype", None)
                    if isinstance(dtype, DataType) and dtype in ONLY_DTYPES:
                        return f"dtype {dtype}"
                    view = getattr(type_, "tensor_view", None)
                    layout = getattr(view, "layout", None) if view is not None else None
                    if isinstance(layout, Layout) and layout in ONLY_LAYOUTS:
                        return f"layout {layout}"
    return None


def reject_unsupported_types(programs, arch: NpuArch) -> None:
    """Reject HF4 / HIF4-only declarations when the target arch is not DAV_9201."""
    if arch == NpuArch.DAV_9201:
        return
    bad = first_hf4_decl(programs)
    if bad is not None:
        raise NotSupported(
            f"{bad} is only supported on DAV_9201; current arch is {arch}"
        )
