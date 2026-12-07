# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""PyPTO Language module - Type-safe DSL API for writing IR functions."""

__all__ = [
    "mark_stamp",
    "inline",
    "vector_function",
    "parser",
    "Tensor",
    "Ptr",
    "Scalar",
    "DYNAMIC",
    "STATIC",
    "system",
    "simt",
    "mutex",
    "TileType",
    "Img2ColConfig",
    "make_tile",
    "make_tensor",
    "tensor_view",
    "make_ptr",
    "addptr",
    "struct",
    "make_tuple",
    "struct_array",
    "array",
    "FunctionType",
    "MemRef",
    "MemorySpace",
    "TilePad",
    "PipeType",
    "Layout",
    "ND",
    "DN",
    "NZ",
    "ZN",
    "NN",
    "ZZ",
    "NC1HWC0",
    "NDC1HWC0",
    "FRACTAL_Z",
    "FRACTAL_Z_3D",
    "Input",
    "Local",
    "Output",
    "ReluPreMode",
    "AtomicType",
    "STPhase",
    "AccPhase",
    "AccToVecMode",
    "RoundMode",
    "QuantMode",
    "CrossCoreSyncMode",
    "SyncCoreType",
    "SkCap",
    "CacheLine",
    "TLoadL2Hint",
    "TStoreL2Hint",
    "DcciDst",
    "MemDsb",
    "DT_FP4",
    "DT_FP8E4M3FN",
    "DT_FP8E5M2",
    "DT_FP8E8M0",
    "DT_FP4E2M1",
    "DT_FP4E1M2",
    "DT_FP16",
    "DT_FP32",
    "DT_BF16",
    "DT_HF4",
    "DT_HF8",
    "DT_INT4",
    "DT_INT8",
    "DT_INT16",
    "DT_INT32",
    "DT_INT64",
    "DT_UINT4",
    "DT_UINT8",
    "DT_UINT16",
    "DT_UINT32",
    "DT_UINT64",
    "DT_BOOL",
    "Array",
    # --- DSL stubs ---
    # Data-movement block ops
    "load",
    "load_tile",
    "store",
    "store_tile",
    "init_output",
    "move",
    "img2col",
    "insert",
    "ssbuf_store",
    "ssbuf_load",
    # Binary element-wise (unified: tile-tile + tile-scalar)
    "add",
    "adds",
    "sub",
    "subs",
    "mul",
    "muls",
    "div",
    "maximum",
    "minimum",
    # Bitwise element-wise
    "and_",
    "or_",
    "shl",
    "shr",
    "xor",
    "not_",
    "expands",
    # Unary element-wise
    "neg",
    "abs",
    "exp",
    "log",
    "sqrt",
    "rsqrt",
    "recip",
    "relu",
    "fillpad",
    "FillPadMode",
    # Type conversion
    "cast",
    "add_relu_cast",
    "sub_relu_cast",
    "mul_cast",
    # Compare / select
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "select",
    # Fused ops
    "add_relu",
    "sub_relu",
    "mul_add_dst",
    "fused_mul_add",
    "fused_mul_add_relu",
    "axpy",
    "partadd",
    "partmax",
    "partmin",
    "partmul",
    # Matrix
    "matmul",
    "matmul_acc",
    "matmul_mx",
    "matmul_mx_acc",
    "gemm",
    "gemm_mx",
    "transpose",
    # Reductions
    "sum",
    "prod",
    "argmax",
    "argmin",
    "expand_max",
    "expand_min",
    "expand_mul",
    "expand_sub",
    "expand_div",
    "expand_add",
    "expand_expdif",
    # Gather / scatter / sort
    "gather",
    "gatherb",
    "gathermask",
    "scatter",
    "mrgsort",
    "mrgsort2",
    "sort32",
    "histogram",
    # Quantization / index / misc
    "quant",
    "dequant",
    "rem",
    "getval",
    "numel",
    "setval",
    # Scalar atomics on GM Tensor elements
    "atomic_add",
    "atomic_sub",
    "atomic_exch",
    "atomic_max",
    "atomic_min",
    "atomic_inc",
    "atomic_dec",
    "atomic_and",
    "atomic_or",
    "atomic_xor",
    "atomic_cas",
    "atomic_load",
    "atomic_store",
    "reinterpret",
    "set_validshape",
    "set_mask_count",
    "set_mask_norm",
    "set_vec_mask",
    "set_ctrl_spr",
    "set_saturation_flag",
    "get_ctrl_spr",
    "get_spr",
    "get_cycle",
    "get_saturation_flag",
    "reset_ctrl_spr",
    "reset_mask",
    "fill_index",
    # Namespaces
    "Vf",
    # Debug
    "pto_assert",
    "printf",
    "dump_data",
    "trap",
    # Scalar
    "min",
    "max",
    "scalar_abs",
    "ceil",
    "floor",
    "ceildiv",
    "const",
    "copy",
    "astype",
    # Control flow
    "range",
    "section_vector",
    "section_cube",
    # Utility
    "get_block_idx",
    "get_subblock_idx",
    "get_block_num",
    "get_subblock_num",
    "dynamic_input_ptr",
    "dynamic_input_dim",
    "make_tile_group",
    # Frontend (runtime) aliases
    "jit",
    "pipeline",
    "make_list_tensor_desc",
    # VF enums
    "MaskPattern",
    "MergeMode",
    "ReduceMode",
    "CompareMode",
    "DuplicatePos",
    "CastLayout",
    "VFRoundMode",
    "SaturateMode",
    "SaturationFlagMode",
    "BinType",
    "HistType",
    "SqueezeMode",
    "PackPart",
    "MaskWidth",
    "LoadDist",
    "StoreDist",
    "DataCopyMode",
    "MemBarMode",
    "IndexOrder",
]

from types import SimpleNamespace
from typing import Any

from pypto.ir import (
    AccPhase,
    AccToVecMode,
    AtomicType,
    BinType,
    CacheLine,
    CastLayout,
    CompareMode,
    CrossCoreSyncMode,
    DataCopyMode,
    DcciDst,
    DuplicatePos,
    FillPadMode,
    HistType,
    IndexOrder,
    LoadDist,
    MaskPattern,
    MaskWidth,
    MemBarMode,
    MemDsb,
    MergeMode,
    PackPart,
    QuantMode,
    ReduceMode,
    ReluPreMode,
    RoundMode,
    SaturateMode,
    SaturationFlagMode,
    SqueezeMode,
    StoreDist,
    STPhase,
    SyncCoreType,
    TLoadL2Hint,
    TStoreL2Hint,
    VFRoundMode,
)
from pypto.pypto_impl.ir import (
    DataType,
    FunctionType,
    Layout,
    MemorySpace,
    MemRef,
    PipeType,
    TilePad,
)
from pypto_pro.ir.op.block_ops import Img2ColConfig, TileType
from pypto_pro.ir.op.ptr_ops import addptr, make_ptr, make_tensor, tensor_view
from pypto_pro.runtime import SkCap, jit, make_list_tensor_desc, pipeline

from . import parser
from ._api import (
    abs,
    add,
    add_relu,
    add_relu_cast,
    adds,
    and_,
    argmax,
    argmin,
    array,
    astype,
    atomic_add,
    atomic_and,
    atomic_cas,
    atomic_dec,
    atomic_exch,
    atomic_inc,
    atomic_load,
    atomic_max,
    atomic_min,
    atomic_or,
    atomic_store,
    atomic_sub,
    atomic_xor,
    axpy,
    cast,
    ceil,
    ceildiv,
    const,
    copy,
    dequant,
    div,
    dump_data,
    dynamic_input_dim,
    dynamic_input_ptr,
    eq,
    exp,
    expand_add,
    expand_div,
    expand_expdif,
    expand_max,
    expand_min,
    expand_mul,
    expand_sub,
    expands,
    fill_index,
    fillpad,
    floor,
    fused_mul_add,
    fused_mul_add_relu,
    gather,
    gatherb,
    gathermask,
    ge,
    gemm,
    gemm_mx,
    get_block_idx,
    get_block_num,
    get_ctrl_spr,
    get_cycle,
    get_saturation_flag,
    get_spr,
    get_subblock_idx,
    get_subblock_num,
    getval,
    gt,
    histogram,
    img2col,
    init_output,
    insert,
    le,
    load,
    load_tile,
    log,
    lt,
    make_tile,
    make_tile_group,
    mark_stamp,
    matmul,
    matmul_acc,
    matmul_mx,
    matmul_mx_acc,
    max,
    maximum,
    min,
    minimum,
    move,
    mrgsort,
    mrgsort2,
    mul,
    mul_add_dst,
    mul_cast,
    muls,
    ne,
    neg,
    not_,
    numel,
    or_,
    partadd,
    partmax,
    partmin,
    partmul,
    printf,
    prod,
    pto_assert,
    quant,
    range,
    recip,
    reinterpret,
    relu,
    rem,
    reset_ctrl_spr,
    reset_mask,
    rsqrt,
    scalar_abs,
    scatter,
    section_cube,
    section_vector,
    select,
    set_ctrl_spr,
    set_mask_count,
    set_mask_norm,
    set_saturation_flag,
    set_validshape,
    set_vec_mask,
    setval,
    shl,
    shr,
    sort32,
    sqrt,
    ssbuf_load,
    ssbuf_store,
    store,
    store_tile,
    sub,
    sub_relu,
    sub_relu_cast,
    subs,
    sum,
    transpose,
    trap,
    xor,
)
from ._simt_api import Simt as simt  # noqa: N813
from ._system_api import System as system  # noqa: N813
from ._vf_api import Vf
from .parser.decorator import inline, vector_function
from .typing import DYNAMIC, STATIC, Array, Input, Local, Output, Ptr, Scalar, Tensor
from .typing.struct import declare_struct as _declare_struct

# Legacy spelling of the two system mutex ops; the declarations are the same ones,
# so neither spelling exposes the framework-internal span parameter.
mutex = SimpleNamespace(mutex_lock=system.mutex_lock, mutex_unlock=system.mutex_unlock)

# Public frontend dtype constants follow the python/pypto DT_* spelling.
DT_FP4 = DataType.FP4
DT_FP8E4M3FN = DataType.FP8E4M3FN
DT_FP8E5M2 = DataType.FP8E5M2
DT_FP8E8M0 = DataType.FP8E8M0
DT_FP4E2M1 = DataType.FP4E2M1
DT_FP4E1M2 = DataType.FP4E1M2
DT_FP16 = DataType.FP16
DT_FP32 = DataType.FP32
DT_BF16 = DataType.BF16
DT_HF4 = DataType.HF4
DT_HF8 = DataType.HF8
DT_INT4 = DataType.INT4
DT_INT8 = DataType.INT8
DT_INT16 = DataType.INT16
DT_INT32 = DataType.INT32
DT_INT64 = DataType.INT64
DT_UINT4 = DataType.UINT4
DT_UINT8 = DataType.UINT8
DT_UINT16 = DataType.UINT16
DT_UINT32 = DataType.UINT32
DT_UINT64 = DataType.UINT64
DT_BOOL = DataType.BOOL


def struct(*args: Any, **kwargs: Any) -> Any:
    """Declare a nominal struct type.

    Decorator form: ``@pl.struct`` registers the class as an ``ir.StructType`` in
    the internal declaration registry and returns the class unchanged::

        @pl.struct
        class Segment:
            src: pl.DT_UINT64
            retry: pl.DT_INT64
            ratio: pl.DT_FP32
            flags: pl.Array[8, pl.DT_UINT32]

    Every field annotation must be an explicit storable IR type: a ``pl.DT_*``
    dtype, ``pl.Array``, a pointer type, or another ``@pl.struct`` class. A field
    that names another struct requires that struct to be declared with
    ``@pl.struct`` first.

    Inside a kernel, ``pl.struct("StructName", field=val, ...)`` requires exactly
    one string-literal name. The parser lowers it to kernel-local struct storage
    and field stores. This runtime helper also accepts fields without a name, but
    that form cannot be parsed as a kernel struct.
    """
    if len(args) == 1 and isinstance(args[0], type) and not kwargs:
        return _declare_struct(args[0])
    if args:
        # Discard the leading name positionally at runtime; the parser uses the AST
        # to extract it during IR generation.
        _name = args[0]  # kept for clarity; not used at runtime
        return SimpleNamespace(**kwargs)
    return SimpleNamespace(**kwargs)


def struct_array(size: int, *args: Any, **kwargs: Any) -> Any:
    """Create a struct array.

    Two forms are accepted:
      - Legacy: ``pl.struct_array(N, field=val, ...)``
      - With name: ``pl.struct_array(N, "StructName", field=val, ...)``
    """
    return [SimpleNamespace(**kwargs) for _ in range(size)]


def make_tuple(**kwargs: Any) -> Any:
    """Create a named-tuple aggregate of IR expressions for attribute access.

    Unlike ``pl.struct``, ``pl.make_tuple`` aggregates IR variables under field names
    without forcing a C++ struct to be generated. The parser lowers it to a
    ``MakeTuple(elements)`` and records its field names in the parser's tuple type
    registry; subsequent ``t.field`` accesses become ``GetItem(t, index)`` and
    parser-side constant propagation resolves constant indices to the original
    elements (no struct definition emitted).
    """
    return SimpleNamespace(**kwargs)


ND = Layout.ND
DN = Layout.DN
NZ = Layout.NZ
ZN = Layout.ZN
NN = Layout.NN
ZZ = Layout.ZZ
NCHW = Layout.NCHW
NCDHW = Layout.NCDHW
NC1HWC0 = Layout.NC1HWC0
NDC1HWC0 = Layout.NDC1HWC0
FRACTAL_Z = Layout.FRACTAL_Z
FRACTAL_Z_3D = Layout.FRACTAL_Z_3D
