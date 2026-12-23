# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

from pypto.pypto_impl import ir as _ir_core
from pypto.pypto_impl.ir import Call, Expr, Span

from ..._errors import InvalidArgument, InvalidShape, InvalidType, InvalidVal
from .._operators import make_binary
from .._utils import (
    _const_int_value,
    _get_span_or_capture,
    _is_int,
    _is_none,
    _is_struct_type,
    _normalize_expr,
    require_const_bool,
    require_const_int,
    require_enum,
    require_int,
    require_struct_type,
)
from ._op_registry import op_impl
from .ptr_ops import as_ptr, make_ptr, make_tensor


class WindowBuilder:
    """Builders for ``pld.Window`` methods."""

    def rank(self, window: Expr, /, *, span: Span) -> Call:
        field = _ir_core.ConstInt(0, _ir_core.DataType.INT64, span)
        return _ir_core.create_op_call("dist.window_get", [window, field], {}, span)

    def nrank(self, window: Expr, /, *, span: Span) -> Call:
        field = _ir_core.ConstInt(1, _ir_core.DataType.INT64, span)
        return _ir_core.create_op_call("dist.window_get", [window, field], {}, span)

    def channel_at(self, window: Expr, /, index=None, *, peer=None, span: Span | None = None) -> Call:
        api = "win.channel_at"
        window = _window_param(window, api, "win")
        index = _optional_int_operand(index, api, "index") if index is not None else None
        peer = _optional_int_operand(peer, api, "peer") if peer is not None else None
        if (index is None) == (peer is None):
            raise InvalidArgument(f"{api} requires exactly one of 'index' and 'peer'")
        selector = index if index is not None else peer
        require_int(selector, subject=f"{api} {'index' if index is not None else 'peer'}", lower_bound=0)
        return _ir_core.create_op_call("dist.channel_at", [window, selector], {"by_peer": index is None}, span)


def barrier(
    window: Expr,
    timeout: int | None = None,
    *,
    flush_store: bool = True,
    span: Span | None = None,
) -> Call:
    """``pld.barrier(win[, timeout][, flush_store])`` -> dist.barrier.

    Semantics are documented on :func:`pypto_pro.language.distribute.barrier`.
    """
    actual_span = _get_span_or_capture(span)
    return _ir_core.create_op_call(
        "dist.barrier", [window],
        {
            "timeout_cycles": _timeout_value(timeout, "pld.barrier"),
            "flush_store": flush_store,
        },
        actual_span,
    )


@op_impl("dist.barrier")
def _build_barrier(self, window, timeout=None, *, flush_store=None, span: Span | None = None):
    timeout_cycles = None
    if not _is_none(timeout):
        timeout_cycles = require_const_int(
            timeout,
            subject="timeout",
            hint=(
                "timeout is a compile-time device-cycle bound; pass a literal or a variable "
                "bound to one, not a runtime value."
            ),
        )
    flags = {}
    if flush_store is not None:
        flags["flush_store"] = require_const_bool(
            flush_store,
            subject="flush_store",
            hint="flush_store is a compile-time flag; pass a True/False literal or a variable bound to one.",
        )
    return barrier(window, timeout_cycles, span=span, **flags)


@op_impl("dist.remote_tensor")
def _build_remote_tensor(self, window, tensor, peer, *, span: Span | None = None):
    """``pld.remote_tensor(win, tensor, peer)`` -> tensor view over the peer's region.

    Sugar for ``ptr.make_tensor(pld.remote_ptr(win, tensor, peer), tensor.shape)``: the
    view keeps the source shape, so element offsets address the peer's element."""
    source = tensor if isinstance(tensor, _ir_core.Expr) else None
    if source is None or not isinstance(source.type, _ir_core.TensorType):
        raise InvalidType(
            "pld.remote_tensor 'tensor' must be a kernel tensor parameter registered in "
            "pld.create_window(memories=...); use pld.remote_ptr + pl.make_tensor for a raw-pointer view",
        )
    window = _window_param(window, "pld.remote_tensor", "win")
    peer_operand = peer
    require_int(peer_operand, subject="pld.remote_tensor peer")
    ptr = _ir_core.create_op_call(
        "dist.remote_ptr",
        [window, make_ptr(source, None, span=span), peer_operand],
        {},
        span,
    )
    return make_tensor(ptr, source.type.shape, None, None, span)


@op_impl("dist.remote_ptr")
def _build_remote_ptr(self, window, tensor, peer, *, span: Span | None = None):
    """``ptr = pld.remote_ptr(win, tensor_or_ptr, peer)`` -> typed UB_MEM remote pointer."""
    window = _window_param(window, "pld.remote_ptr", "win")
    peer_operand = peer
    require_int(peer_operand, subject="pld.remote_ptr peer")
    return _ir_core.create_op_call(
        "dist.remote_ptr",
        [window, as_ptr(tensor, subject="pld.remote_ptr first argument", span=span), peer_operand],
        {},
        span,
    )


def _window_param(window, api, arg_name):
    """A parsed operand that must be a kernel window parameter (``pld.Window`` Var)."""
    if not isinstance(window, _ir_core.Var) or not _is_struct_type(window.type, name="Window"):
        raise InvalidType(f"{api} {arg_name} must be a kernel window parameter")
    return window


def _optional_int_operand(value, api, arg_name):
    """An int operand; an explicit None means the argument was not given."""
    if _is_none(value):
        return None
    require_int(value, subject=f"{api} {arg_name}")
    return value


def _timeout_operand(value, api):
    """Compile-time ``timeout`` keyword; an explicit None waits forever."""
    if _is_none(value):
        return _timeout_value(None, api)
    constant = _const_int_value(value)
    if constant is None:
        raise InvalidType(f"{api} timeout must be a compile-time integer")
    return _timeout_value(constant, api)


def _signal_ptr_operand(value, api, arg_name, span):
    """Signal-word operand: a pointer to a remote 64-bit integer slot.

    The fused write-with-notify forms take the remote pointer from ``remote_ptr`` and
    require a 64-bit word (the hardware notify value is a ``uint64_t``). The framework
    cannot verify where a pointer came from.
    """
    if isinstance(value, _ir_core.Expr) and isinstance(value.type, _ir_core.PtrType):
        ptr = value
    else:
        raise InvalidType(
            f"{api} {arg_name} must be a remote pointer resolved by ch.remote_ptr(...)")
    dtype = _ptr_dtype(ptr, api)
    supported = dtype in (_ir_core.DataType.INT64, _ir_core.DataType.UINT64)
    kinds = "64-bit integer signal words"
    if not supported:
        raise InvalidType(f"{api} {arg_name} must point at {kinds}, got {dtype}")
    return ptr


def _timeout_value(timeout, api):
    """``timeout=`` compile-time cycles (``None`` -> -1 = forever; ``0`` = no wait)."""
    if _is_none(timeout):
        return -1
    if isinstance(timeout, _ir_core.ConstInt):
        timeout = int(timeout.value)
    if not _is_int(timeout):
        raise InvalidType(f"{api} timeout must be an int or None, got {timeout!r}")
    if timeout < 0:
        raise InvalidVal(
            f"{api} timeout must be a non-negative device-cycle count "
            f"(None = forever, 0 = no wait), but got {timeout}",
        )
    return timeout


def _shape_byte_count(shape, dtype, span):
    total = _normalize_expr(dtype.get_bit(), span)
    for dim in shape:
        total = make_binary("mul", total, _normalize_expr(dim, span), span)
    total = make_binary("floordiv", total, _normalize_expr(8, span), span)
    return total


def _static_shape_byte_count(shape, dtype):
    """Byte size of a fully static shape, or None when any dim is runtime."""
    total = 1
    for dim in shape:
        value = _const_int_value(dim)
        if value is None:
            return None
        total *= value
    return total * dtype.get_bit() // 8


_WRITE_VALUE_DTYPES = (
    _ir_core.DataType.INT32,
    _ir_core.DataType.UINT32,
    _ir_core.DataType.INT64,
    _ir_core.DataType.UINT64,
    _ir_core.DataType.FP32,
)


def _parse_write_scalar(source, dtype, *, api="ch.write"):
    """Scalar write form: one word cast to the destination pointer dtype, inline in the WQE."""
    if dtype not in _WRITE_VALUE_DTYPES:
        supported = "/".join(str(d) for d in _WRITE_VALUE_DTYPES)
        raise InvalidType(
            f"{api} scalar form does not support dtype {dtype}; supported: {supported}"
        )
    source_type = getattr(source, "type", None)
    if isinstance(source, _ir_core.Expr) and isinstance(source_type, _ir_core.ScalarType) and (
        source_type.dtype.is_int() or source_type.dtype.is_float()
    ):
        if dtype.is_int() and source_type.dtype.is_float():
            raise InvalidType(
                f"{api} scalar must be an integer for dtype {dtype}, "
                f"got a {source_type.dtype} scalar",
            )
        return source
    raise InvalidType(
        f"{api} source must be a kernel GM tensor or an int/float scalar",
    )


class _ChannelCreate:
    """Internal: ``pld.channel`` deferred to the assignment parser, which knows the
    let-binding target (a nested call must not steal the outer name)."""

    __slots__ = ("window", "peer", "ub_addr")

    def __init__(self, window, peer, ub_addr):
        self.window = window
        self.peer = peer
        self.ub_addr = ub_addr


class _BufferChannelCreate:
    """Internal: ``pld.buffer_channel`` deferred to the assignment parser, same
    mechanism as :class:`_ChannelCreate`."""

    __slots__ = ("ch", "buf_addr", "buf_bytes")

    def __init__(self, ch, buf_addr, buf_bytes):
        self.ch = ch
        self.buf_addr = buf_addr
        self.buf_bytes = buf_bytes


# WQE flag byte layout shared with hcomm's WqeEntry: odr[2:0], fence[3], cqe[5].
_URMA_OPTION_MASK = 0x2F
_URMA_OPTION_DEFAULT = 0x2D
_URMA_OPTION_CQE = 0x20
_URMA_OPTION_ODR_CONFLICT = 0x03


def _urma_option_bits(value, api):
    """Compile-time ``pld.UrmaOption`` (IntFlag or int) -> validated flag-bits int."""
    if isinstance(value, _ir_core.ConstInt):
        option = int(value.value)
    elif _is_int(value):
        option = int(value)
    else:
        raise InvalidType(
            f"{api} option must be a compile-time pld.UrmaOption, got {value!r}",
            hint="pass a pld.UrmaOption member (or an int literal), not a runtime value",
        )
    if option < 0 or option & ~_URMA_OPTION_MASK:
        raise InvalidVal(
            f"{api} option sets unsupported WQE flag bits, got {option:#x}"
        )
    if option & _URMA_OPTION_ODR_CONFLICT == _URMA_OPTION_ODR_CONFLICT:
        raise InvalidVal(
            f"{api} option cannot set ODR_RELAX and ODR_STRONG together"
        )
    return option


def _urma_option(value, api):
    """Compile-time ``pld.UrmaOption`` -> WQE flag byte with a per-WQE completion."""
    option = _urma_option_bits(value, api)
    if not option & _URMA_OPTION_CQE:
        raise InvalidVal(
            f"{api} option must include pld.UrmaOption.CQE (drain waits for one "
            f"completion per batch), got {option:#x}"
        )
    return option


def _urma_append_option(value, api):
    """Compile-time ``pld.UrmaOption`` -> BODY flag byte of a staged append.

    A caller-set cqe bit is ignored (stripped): bch.submit publishes one completion
    per batch (fence+cqe land on the last staged WQE), so staged WQEBBs never carry
    their own."""
    return _urma_option_bits(value, api) & ~_URMA_OPTION_CQE


@op_impl("dist.channel")
def _build_channel(
    self, win: Expr, buffer: Expr, /, *, peer: Expr | None = None, span: Span,
) -> _ChannelCreate:
    """Build a channel object for the assignment parser to bind."""
    from ...language.distribute import CHANNEL_UB_BYTES

    window = _window_param(win, "pld.channel", "win")
    ub_addr = require_const_int(buffer, subject="pld.channel buffer", lower_bound=0, alignment=64)

    if peer is None:
        # An omitted peer selects the shared window's per-AIV jetty.
        peer = _normalize_expr(-1, span)
    else:
        require_int(
            peer,
            subject="pld.channel peer",
            lower_bound=0,
            hint="Omit 'peer' for the shared (per-AIV jetty) form.",
        )

    self.max_vec_tile_end = max(self.max_vec_tile_end, ub_addr + CHANNEL_UB_BYTES)

    return _ChannelCreate(window, peer, ub_addr)


@op_impl("dist.buffer_channel")
def _build_buffer_channel(
    self, ch: Expr, buf_addr: Expr, buf_bytes: Expr, /, *, span: Span,
) -> _BufferChannelCreate:
    """Build a buffer channel object for the assignment parser to bind."""
    require_struct_type(ch.type, subject="pld.buffer_channel ch", name="Channel")
    buf_addr = require_const_int(
        buf_addr, subject="pld.buffer_channel buf_addr", lower_bound=0, alignment=64
    )
    buf_bytes = require_const_int(
        buf_bytes, subject="pld.buffer_channel buf_bytes", lower_bound=128, alignment=64, multiple=True
    )

    # The buffer may be used by SIMT code; update the max_vec_tile_end for the whole
    # reservation, like pld.channel does for its scratch.
    self.max_vec_tile_end = max(self.max_vec_tile_end, buf_addr + buf_bytes)

    return _BufferChannelCreate(ch, buf_addr, buf_bytes)


def _ptr_dtype(ptr, api):
    ptr_type = getattr(ptr, "type", None)
    if not isinstance(ptr_type, _ir_core.PtrType):
        raise InvalidType(f"{api} pointer operand must have PtrType")
    elem_type = ptr_type.type
    if not isinstance(elem_type, _ir_core.ScalarType):
        raise InvalidType(f"{api} pointer operand must point at a scalar type, got {elem_type}")
    return elem_type.dtype


def _submit_flag(value, api):
    if _is_none(value):
        return True
    return require_const_bool(
        value,
        subject=f"{api} submit",
        hint="submit is a compile-time flag; pass a True/False literal or a variable bound to one.",
    )


def _option_from_operand(value, api, *, append=False):
    value = _URMA_OPTION_DEFAULT if value is None else value
    return _urma_append_option(value, api) if append else _urma_option(value, api)


def _channel_flags(api, submit, timeout, option):
    return {
        "submit": _submit_flag(submit, api),
        "timeout_cycles": _timeout_operand(timeout, api),
        "option": _option_from_operand(option, api),
    }


def _append_options(api, option):
    return {"option": _option_from_operand(option, api, append=True)}


def _check_dense_stride(type_, stride, api, name, span):
    """Reject explicitly strided views: v1 copies dense row-major rows only."""
    shape = list(type_.shape)
    strides = list(stride) if stride else []
    if len(strides) != len(shape):
        return
    expected = 1
    for axis in range(len(shape) - 1, -1, -1):
        actual = _const_int_value(strides[axis])
        dim = _const_int_value(shape[axis])
        if actual is None:
            return
        if actual != expected:
            raise InvalidShape(
                f"{api} {name} must be dense row-major, but axis {axis} has stride {actual} "
                f"(expected {expected})",
                span=span,
            )
        if dim is None:
            return
        expected *= dim


def _check_tensor_source_layout(source, api, span, name="source"):
    """v1 payload transfers assume a contiguous ND tensor."""
    tensor_view = getattr(source.type, "tensor_view", None)
    if tensor_view is None:
        return
    layout = getattr(tensor_view, "layout", None)
    if layout is not None and layout != _ir_core.Layout.ND:
        raise InvalidType(
            f"{api} v1 supports contiguous row-major (ND) {name}s only, got layout {layout}",
            span=span,
        )
    _check_dense_stride(source.type, getattr(tensor_view, "stride", None), api, name, span)


_REDUCE_DTYPES = (
    _ir_core.DataType.INT8,
    _ir_core.DataType.INT16,
    _ir_core.DataType.INT32,
    _ir_core.DataType.UINT32,
    _ir_core.DataType.FP16,
    _ir_core.DataType.FP32,
    _ir_core.DataType.BF16,
)

_REDUCE_OPS = (0x8, 0x9, 0xA)  # ReduceOp.MAX / MIN / SUM wire codes

_ATOMIC_DTYPES = (
    _ir_core.DataType.INT32,
    _ir_core.DataType.UINT32,
    _ir_core.DataType.INT64,
    _ir_core.DataType.UINT64,
)


def _atomic_fetch_operand(source, api):
    """Local GM tensor receiving the engine's fetch result: same dtype as the
    target pointer, exactly one element when the shape is static."""
    if not isinstance(source, _ir_core.Var) or not isinstance(source.type, _ir_core.TensorType):
        raise InvalidType(
            f"{api} fetch must be a kernel GM tensor (the engine writes the previous value there)"
        )
    return source


def _reduce_op_value(op, api):
    from ...language.distribute import ReduceOp

    reduce_op = int(require_enum(op, ReduceOp, subject=f"{api} op").value)
    if reduce_op not in _REDUCE_OPS:
        raise InvalidVal(
            f"{api} op must be a pld.ReduceOp member (SUM/MAX/MIN), got {reduce_op}")
    return reduce_op


def _channel_cursor(ch, op, span):
    return _ir_core.create_op_call(op, [ch], {}, span)


def _emit_write(ch, dst, src, attrs, *, api, prefix, span):
    dst = as_ptr(dst, subject=f"{api} destination", span=span)
    if isinstance(src, _ir_core.Var) and isinstance(src.type, _ir_core.TensorType):
        _check_tensor_source_layout(src, api, span)
        num_bytes = _shape_byte_count(src.type.shape, src.type.dtype, span)
        return _ir_core.create_op_call(
            f"{prefix}.write", [ch, dst, num_bytes, src], attrs, span)
    value = _parse_write_scalar(src, _ptr_dtype(dst, api), api=api)
    return _ir_core.create_op_call(
        f"{prefix}.write_value", [ch, dst, value], attrs, span)


def _emit_read(ch, dst, src, attrs, *, api, prefix, span):
    if not isinstance(src, _ir_core.Expr) or not isinstance(src.type, _ir_core.PtrType):
        raise InvalidType(
            f"{api} source must be a remote pointer resolved by ch.remote_ptr(...) "
            "(the engine pulls from the peer's region)")
    if not isinstance(dst, _ir_core.Var) or not isinstance(dst.type, _ir_core.TensorType):
        raise InvalidType(
            f"{api} destination must be a kernel GM tensor (the engine writes the fetched bytes into it)")
    _check_tensor_source_layout(dst, api, span, name="destination")
    num_bytes = _shape_byte_count(dst.type.shape, dst.type.dtype, span)
    return _ir_core.create_op_call(
        f"{prefix}.read", [ch, src, num_bytes, dst], attrs, span)


def _emit_write_reduce(ch, dst, src, op, attrs, *, api, prefix, span):
    reduce_op = _reduce_op_value(op, api)
    dst = as_ptr(dst, subject=f"{api} destination", span=span)
    if not isinstance(src, _ir_core.Var) or not isinstance(src.type, _ir_core.TensorType):
        raise InvalidType(
            f"{api} source must be a kernel GM tensor (the engine reads the reduction operands from GM)")
    if src.type.dtype not in _REDUCE_DTYPES:
        raise InvalidType(
            f"{api} does not support dtype {src.type.dtype}; "
            "supported: int8/int16/int32/uint32/float16/float32/bfloat16")
    _check_tensor_source_layout(src, api, span)
    dst_dtype = _ptr_dtype(dst, api)
    if dst_dtype != src.type.dtype:
        raise InvalidType(
            f"{api} source dtype must match the destination pointer ({dst_dtype}), got {src.type.dtype}")
    num_bytes = _shape_byte_count(src.type.shape, src.type.dtype, span)
    return _ir_core.create_op_call(
        f"{prefix}.write_reduce",
        [ch, dst, num_bytes, src],
        {"reduce_op": reduce_op, **attrs},
        span,
    )


def _emit_read_reduce(ch, dst, src, op, attrs, *, api, prefix, span):
    reduce_op = _reduce_op_value(op, api)
    if not isinstance(dst, _ir_core.Var) or not isinstance(dst.type, _ir_core.TensorType):
        raise InvalidType(
            f"{api} destination must be a kernel GM tensor (the engine accumulates into it)")
    if dst.type.dtype not in _REDUCE_DTYPES:
        raise InvalidType(
            f"{api} does not support dtype {dst.type.dtype}; "
            "supported: int8/int16/int32/uint32/float16/float32/bfloat16")
    _check_tensor_source_layout(dst, api, span, name="destination")
    if not isinstance(src, _ir_core.Expr) or not isinstance(src.type, _ir_core.PtrType):
        raise InvalidType(
            f"{api} source must be a remote pointer resolved by ch.remote_ptr(...) "
            "(the engine pulls and accumulates from the peer's region)")
    src_dtype = _ptr_dtype(src, api)
    if src_dtype != dst.type.dtype:
        raise InvalidType(
            f"{api} destination dtype must match the source pointer ({src_dtype}), got {dst.type.dtype}")
    num_bytes = _shape_byte_count(dst.type.shape, dst.type.dtype, span)
    return _ir_core.create_op_call(
        f"{prefix}.read_reduce",
        [ch, src, num_bytes, dst],
        {"reduce_op": reduce_op, **attrs},
        span,
    )


def _atomic_operands(ch, dst, fetch, *, api, span):
    dst = as_ptr(dst, subject=f"{api} destination", span=span)
    dtype = _ptr_dtype(dst, api)
    if dtype not in _ATOMIC_DTYPES:
        raise InvalidType(f"{api} destination must point at a 32/64-bit integer word, got {dtype}")
    fetch = _atomic_fetch_operand(fetch, api)
    if fetch.type.dtype != dtype:
        raise InvalidType(
            f"{api} fetch tensor dtype must match the destination pointer ({dtype}), got {fetch.type.dtype}")
    fetch_bytes = _static_shape_byte_count(fetch.type.shape, fetch.type.dtype)
    if fetch_bytes is not None and fetch_bytes != dtype.get_bit() // 8:
        raise InvalidVal(
            f"{api} fetch tensor must hold exactly one {dtype} element, got shape {fetch.type.shape}")
    return dst, fetch


def _emit_atomic_fetch_add(ch, dst, fetch, val, attrs, *, api, prefix, span):
    dst, fetch = _atomic_operands(ch, dst, fetch, api=api, span=span)
    require_int(val, subject=f"{api} val")
    return _ir_core.create_op_call(
        f"{prefix}.atomic_fetch_add", [ch, dst, fetch, val], attrs, span)


def _emit_atomic_cas(ch, dst, fetch, expected, desired, attrs, *, api, prefix, span):
    dst, fetch = _atomic_operands(ch, dst, fetch, api=api, span=span)
    require_int(expected, subject=f"{api} expected")
    require_int(desired, subject=f"{api} desired")
    return _ir_core.create_op_call(
        f"{prefix}.atomic_cas", [ch, dst, fetch, expected, desired], attrs, span)


def _emit_write_notify(ch, dst, src, signal, val, attrs, *, api, prefix, span, check_layout):
    dst = as_ptr(dst, subject=f"{api} destination", span=span)
    if not isinstance(src, _ir_core.Var) or not isinstance(src.type, _ir_core.TensorType):
        raise InvalidType(
            f"{api} tensor must be a kernel GM tensor (the fused WQE reads its source from GM)")
    if check_layout:
        _check_tensor_source_layout(src, api, span)
    signal = _signal_ptr_operand(signal, api, "signal", span)
    require_int(val, subject=f"{api} val")
    num_bytes = _shape_byte_count(src.type.shape, src.type.dtype, span)
    return _ir_core.create_op_call(
        f"{prefix}.write_notify",
        [ch, dst, num_bytes, src, signal, val],
        attrs,
        span,
    )


def _emit_drain(ch, timeout, target, *, api, prefix, span):
    timeout_cycles = _timeout_operand(timeout, api)
    args = [ch]
    target = _optional_int_operand(target, api, "target")
    if target is not None:
        args.append(target)
    return _ir_core.create_op_call(f"{prefix}.drain", args, {"timeout_cycles": timeout_cycles}, span)


class ChannelBuilder:
    """Builders for ``pld.Channel`` methods."""

    def init(self, ch, handle, ub_buf, /, *, span):
        api = "ch.init"
        require_int(handle, subject=f"{api} handle", lower_bound=0)
        require_int(ub_buf, subject=f"{api} ub_buf", lower_bound=0)
        return _ir_core.create_op_call("channel.init", [ch, handle, ub_buf], {}, span)

    def remote_ptr(self, ch, tensor, /, *, span):
        dst = as_ptr(tensor, subject="ch.remote_ptr destination", span=span)
        return _ir_core.create_op_call("channel.remote_ptr", [ch, dst], {}, span)

    def write(self, ch, dst, src, /, *, submit=None, timeout=None, option=None, span):
        attrs = _channel_flags("ch.write", submit, timeout, option)
        return _emit_write(ch, dst, src, attrs, api="ch.write", prefix="channel", span=span)

    def read(self, ch, dst, src, /, *, submit=None, timeout=None, option=None, span):
        attrs = _channel_flags("ch.read", submit, timeout, option)
        return _emit_read(ch, dst, src, attrs, api="ch.read", prefix="channel", span=span)

    def write_reduce(self, ch, dst, src, /, *, op, submit=None, timeout=None, option=None, span):
        attrs = _channel_flags("ch.write_reduce", submit, timeout, option)
        return _emit_write_reduce(
            ch, dst, src, op, attrs, api="ch.write_reduce", prefix="channel", span=span)

    def read_reduce(self, ch, dst, src, /, *, op, submit=None, timeout=None, option=None, span):
        attrs = _channel_flags("ch.read_reduce", submit, timeout, option)
        return _emit_read_reduce(
            ch, dst, src, op, attrs, api="ch.read_reduce", prefix="channel", span=span)

    def atomic_fetch_add(self, ch, dst, fetch, val, /, *, submit=None, timeout=None, option=None, span):
        api = "ch.atomic_fetch_add"
        attrs = _channel_flags(api, submit, timeout, option)
        return _emit_atomic_fetch_add(
            ch, dst, fetch, val, attrs, api=api, prefix="channel", span=span)

    def atomic_cas(self, ch, dst, fetch, expected, desired, /, *, submit=None, timeout=None, option=None, span):
        api = "ch.atomic_cas"
        attrs = _channel_flags(api, submit, timeout, option)
        return _emit_atomic_cas(
            ch, dst, fetch, expected, desired, attrs, api=api, prefix="channel", span=span)

    def write_notify(self, ch, dst, src, signal, val, /, *, submit=None, timeout=None, option=None, span):
        api = "ch.write_notify"
        attrs = _channel_flags(api, submit, timeout, option)
        return _emit_write_notify(
            ch, dst, src, signal, val, attrs, api=api, prefix="channel", span=span, check_layout=True)

    def nop(self, ch, /, *, submit=None, timeout=None, option=None, span):
        attrs = _channel_flags("ch.nop", submit, timeout, option)
        return _ir_core.create_op_call("channel.nop", [ch], attrs, span)

    def sq_pi(self, ch, /, *, span):
        return _channel_cursor(ch, "channel.sq_pi", span)

    def sq_ci(self, ch, /, *, span):
        return _channel_cursor(ch, "channel.sq_ci", span)

    def sq_depth(self, ch, /, *, span):
        return _channel_cursor(ch, "channel.sq_depth", span)

    def cq_pi(self, ch, /, *, span):
        return _channel_cursor(ch, "channel.cq_pi", span)

    def cq_ci(self, ch, /, *, span):
        return _channel_cursor(ch, "channel.cq_ci", span)

    def cq_depth(self, ch, /, *, span):
        return _channel_cursor(ch, "channel.cq_depth", span)

    def submit(self, ch, /, *, num_wqebb=None, num_cqe=None, span):
        operands = {}
        constants = {}
        for name, value in (("num_wqebb", num_wqebb), ("num_cqe", num_cqe)):
            operand = _optional_int_operand(value, "ch.submit", name)
            if operand is None:
                continue
            operands[name] = operand
            const = _const_int_value(operand)
            if const is not None:
                if const < 0:
                    raise InvalidVal(f"ch.submit {name} must be non-negative, got {const}")
                if const > 0xFFFFFFFF:
                    raise InvalidVal(f"ch.submit {name} must fit in uint32, got {const}")
                constants[name] = const
        if not operands:
            return _ir_core.create_op_call("channel.submit", [ch], {}, span)
        if len(constants) == len(operands):
            wqebb = constants.get("num_wqebb", 0)
            cqe = constants.get("num_cqe", 0)
            if cqe > wqebb:
                raise InvalidVal(f"ch.submit num_cqe ({cqe}) must not exceed num_wqebb ({wqebb})")
        zero = _normalize_expr(0, span)
        args = [ch, operands.get("num_wqebb", zero), operands.get("num_cqe", zero)]
        return _ir_core.create_op_call("channel.submit_positioned", args, {}, span)

    def drain(self, ch, /, *, timeout=None, target=None, span):
        return _emit_drain(ch, timeout, target, api="ch.drain", prefix="channel", span=span)

    def try_drain(self, ch, /, *, span):
        return _ir_core.create_op_call("channel.try_drain", [ch], {}, span)

    def lock(self, ch, /, *, span):
        return _ir_core.create_op_call("channel.lock", [ch], {}, span)

    def unlock(self, ch, /, *, span):
        return _ir_core.create_op_call("channel.unlock", [ch], {}, span)


class BufferChannelBuilder:
    """Builders for ``pld.BufferChannel`` methods (staged appends)."""

    def init(self, bch, ch, ub_buf, buf_bytes, /, *, span):
        api = "bch.init"
        require_struct_type(ch.type, subject=f"{api} ch", name="Channel")
        require_int(ub_buf, subject=f"{api} ub_buf", lower_bound=0)
        buf_bytes = require_const_int(
            buf_bytes, subject=f"{api} buf_bytes", lower_bound=128, alignment=64, multiple=True
        )
        return _ir_core.create_op_call(
            "buffer_channel.init", [bch, ch, ub_buf], {"buf_bytes": buf_bytes}, span
        )

    def write(self, ch, dst, src, /, *, option=None, span):
        attrs = _append_options("bch.write", option)
        return _emit_write(ch, dst, src, attrs, api="bch.write", prefix="buffer_channel", span=span)

    def submit(self, ch, /, *, timeout=None, span):
        timeout_cycles = _timeout_operand(timeout, "bch.submit")
        return _ir_core.create_op_call(
            "buffer_channel.submit", [ch], {"timeout_cycles": timeout_cycles}, span)

    def drain(self, ch, /, *, timeout=None, target=None, span):
        return _emit_drain(ch, timeout, target, api="bch.drain", prefix="buffer_channel", span=span)

    def try_drain(self, ch, /, *, span):
        return _ir_core.create_op_call("buffer_channel.try_drain", [ch], {}, span)

    def read(self, ch, dst, src, /, *, option=None, span):
        attrs = _append_options("bch.read", option)
        return _emit_read(
            ch, dst, src, attrs, api="bch.read", prefix="buffer_channel", span=span)

    def write_reduce(self, ch, dst, src, /, *, op, option=None, span):
        attrs = _append_options("bch.write_reduce", option)
        return _emit_write_reduce(
            ch, dst, src, op, attrs, api="bch.write_reduce", prefix="buffer_channel", span=span)

    def read_reduce(self, ch, dst, src, /, *, op, option=None, span):
        attrs = _append_options("bch.read_reduce", option)
        return _emit_read_reduce(
            ch, dst, src, op, attrs, api="bch.read_reduce", prefix="buffer_channel", span=span)

    def write_notify(self, ch, dst, src, signal, val, /, *, option=None, span):
        api = "bch.write_notify"
        return _emit_write_notify(
            ch, dst, src, signal, val, _append_options(api, option),
            api=api, prefix="buffer_channel", span=span, check_layout=False)

    def nop(self, ch, /, *, option=None, span):
        return _ir_core.create_op_call(
            "buffer_channel.nop", [ch], _append_options("bch.nop", option), span)

    def atomic_fetch_add(self, ch, dst, fetch, val, /, *, option=None, span):
        api = "bch.atomic_fetch_add"
        return _emit_atomic_fetch_add(
            ch, dst, fetch, val, _append_options(api, option),
            api=api, prefix="buffer_channel", span=span)

    def atomic_cas(self, ch, dst, fetch, expected, desired, /, *, option=None, span):
        api = "bch.atomic_cas"
        return _emit_atomic_cas(
            ch, dst, fetch, expected, desired, _append_options(api, option),
            api=api, prefix="buffer_channel", span=span)
