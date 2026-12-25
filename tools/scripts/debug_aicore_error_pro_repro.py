#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

r"""PyPTO Pro AICORE Error 离线复现工具。

从异常 dump 的 extra-info/data-dump 目录中读取 tensor 数据和编译产物，
构建单算子复现脚本并执行，验证 AICORE error 是否重现。

用法示例
--------
python debug_aicore_error_pro_repro.py -p <work_dir> [-d <device_id>]
"""

import argparse
import dataclasses
import inspect
import json
import logging
import math
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from aicore_error_advice.evidence import (  # noqa: E402
    collect_dump_records,
    collect_original_failures,
    error_evidence,
    is_device_execution_timeout,
    original_error_evidence,
    parse_original_logs,
    replay_plog_errors,
    reproduction_outcome,
)
from aicore_error_advice.report import (  # noqa: E402
    align_colon_lines,
    format_basic_info,
    format_error_code_advice,
    format_original_failure,
    format_plog_errors,
    format_replay_error_pcs,
    format_report,
    format_selection_info,
    format_singlecommit_supplement,
    format_troubleshooting_guidance,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")

_REPLAY_PASS = "PASS: No AICORE error — execution succeeded"
_SINGLECOMMIT_REPORT = "reproduction_report--singlecommit.txt"


_STR_TO_TORCH = {
    "float16": "torch.float16", "float32": "torch.float32", "float64": "torch.float64",
    "int8": "torch.int8", "int16": "torch.int16", "int32": "torch.int32", "int64": "torch.int64",
    "uint8": "torch.uint8", "uint16": "torch.int16", "uint32": "torch.int32", "uint64": "torch.int64",
    "bfloat16": "torch.bfloat16", "bool": "torch.bool",
    "fp8e4m3fn": "torch.float8_e4m3fn", "fp8e5m2": "torch.float8_e5m2", "fp8e8m0": "torch.uint8",
    "hf8": "torch.uint8", "fp4e2m1": "torch.uint8", "fp4e1m2": "torch.uint8",
    "hf4": "torch.uint8", "int4": "torch.uint8",
}

_STR_TO_NP = {
    "float16": "np.float16", "float32": "np.float32", "float64": "np.float64",
    "int8": "np.int8", "int16": "np.int16", "int32": "np.int32", "int64": "np.int64",
    "uint8": "np.uint8", "uint16": "np.int16", "uint32": "np.int32", "uint64": "np.int64",
    "bfloat16": "np.int16", "bool": "np.bool_",
    "fp8e4m3fn": "np.uint8", "fp8e5m2": "np.uint8", "fp8e8m0": "np.uint8",
    "hf8": "np.uint8", "fp4e2m1": "np.uint8", "fp4e1m2": "np.uint8", "hf4": "np.uint8", "int4": "np.uint8",
}

_DTYPE_TO_SIZE = {
    "float16": 2, "float32": 4, "float64": 8,
    "int8": 1, "int16": 2, "int32": 4, "int64": 8,
    "uint8": 1, "uint16": 2, "uint32": 4, "uint64": 8,
    "bfloat16": 2, "bool": 1,
    "fp8e4m3fn": 1, "fp8e5m2": 1, "fp8e8m0": 1, "hf8": 1,
}

_DT_NAME_TO_STR = {
    "FLOAT": "float32", "FLOAT16": "float16", "DOUBLE": "float64",
    "INT8": "int8", "INT16": "int16", "INT32": "int32", "INT64": "int64",
    "UINT8": "uint8", "UINT16": "uint16", "UINT32": "uint32", "UINT64": "uint64",
    "BOOL": "bool", "BF16": "bfloat16",
    "FLOAT8_E5M2": "fp8e5m2", "FLOAT8_E4M3FN": "fp8e4m3fn", "FLOAT8_E8M0": "fp8e8m0",
    "HIFLOAT8": "hf8",
    "FLOAT4_E2M1": "fp4e2m1", "FLOAT4_E1M2": "fp4e1m2", "HIFLOAT4": "hf4", "INT4": "int4",
}
# The sidecar's ``dtype`` is the PyPTO DataType name and never depended on the
# dump library's enum, so it is authoritative for both new and old dumps.
_SIDECAR_DTYPE_ALIASES = {"fp16": "float16", "fp32": "float32", "bfloat16": "bfloat16", "fp64": "float64"}
_SIDECAR_DTYPES = frozenset(_STR_TO_TORCH) | set(_SIDECAR_DTYPE_ALIASES.values()) | {"bfloat16"}
_PACKED_DTYPES = frozenset(("fp4e2m1", "fp4e1m2", "hf4", "int4"))

_SIZE_TO_DTYPE = {1: "uint8", 2: "float16", 4: "float32", 8: "float64"}
_PACKED_FP4_DTYPES = frozenset(("fp4e2m1", "fp4e1m2", "hf4", "int4"))  # 4-bit packed: two per byte


@dataclasses.dataclass
class TensorInfo:
    addr: int
    size: int
    dtype_str: str
    shape: tuple
    io_type: str
    index: int


def _dump_payload_offset(content: bytes, file_size=None) -> int:
    """CANN dump records start with an eight-byte protobuf header length."""
    if len(content) < 8:
        raise ValueError("Truncated dump: missing the eight-byte header length")
    offset = 8 + struct.unpack_from("<Q", content)[0]
    if offset > (len(content) if file_size is None else file_size):
        raise ValueError("Truncated dump: header length exceeds file size")
    return offset


def _read_dump_header(dump_file):
    with open(dump_file, "rb") as f:
        offset = _dump_payload_offset(f.read(8), os.fstat(f.fileno()).st_size)
        return f.read(offset - 8).decode("utf-8", errors="replace")


_DUMP_TENSOR_RE = re.compile(
    r"type=(\w+);\s*index=(\d+);\s*shape=\[([\d,]*)\];\s*format=\w+;\s*dtype=DT_(\w+);"
    r"\s*address=(0x[0-9a-fA-F]+);\s*size=(\d+)\s*bytes"
)


def _parse_dump_file(dump_file: str, launch_meta: Optional[dict] = None) -> Tuple[str, List[TensorInfo]]:
    """Parse the first CANN dump record without treating appended records or tensor bytes as metadata.

    ``launch_meta`` is the ``<kernel>_launch_args.json`` sidecar. Its ``dtype`` and
    ``direction`` fields come from the framework and are correct for old dumps too,
    so they take precedence over the dump header, which older runtimes wrote with a
    mismatched dtype enum and with every tensor labelled ``input``.
    """
    text = _read_dump_header(dump_file)
    sidecar_by_addr: Dict[int, dict] = {}
    if launch_meta:
        for entry in launch_meta.get("abi", []):
            if entry.get("kind") == "ptr" and entry.get("addr"):
                sidecar_by_addr.setdefault(int(entry["addr"]), entry)

    tensors: List[TensorInfo] = []
    for m in _DUMP_TENSOR_RE.finditer(text):
        io_type, index = m.group(1), int(m.group(2))
        shape = tuple(int(x) for x in m.group(3).split(",")) if m.group(3) else ()
        addr, size = int(m.group(5), 16), int(m.group(6))
        sidecar = sidecar_by_addr.get(addr)

        # dtype priority: sidecar (framework name) > header name > size/shape inference.
        elems = 1
        for s in shape:
            elems *= s
        per_elem = size // elems if elems else 0
        dtype_str = None
        if sidecar is not None:
            dtype_str = _SIDECAR_DTYPE_ALIASES.get(str(sidecar.get("dtype")), sidecar.get("dtype"))
            dtype_str = dtype_str if dtype_str in _SIDECAR_DTYPES else None
        if dtype_str is None:
            dtype_str = _DT_NAME_TO_STR.get(m.group(4))
        if dtype_str is None:
            dtype_str = _SIZE_TO_DTYPE.get(per_elem, "float16") if elems else "uint8"
        elif elems and dtype_str not in _PACKED_DTYPES and _DTYPE_TO_SIZE.get(dtype_str, -1) != per_elem:
            # Only a header-derived dtype may be overridden by the size heuristic; a
            # sidecar dtype is authoritative and is reported, not replaced.
            fixed = _SIZE_TO_DTYPE.get(per_elem, dtype_str)
            logging.warning(f"  tensor[{index}] dtype {dtype_str} mismatch with size/shape, using {fixed}")
            dtype_str = fixed
        if sidecar is not None and sidecar.get("direction") in ("output", "workspace"):
            io_type = sidecar["direction"]

        tensors.append(TensorInfo(addr, size, dtype_str, shape, io_type, index))
        logging.info(f"  tensor[{index}] {io_type} addr=0x{addr:x} size={size} dtype={dtype_str} shape={shape}")

    basename = os.path.basename(dump_file)
    parts = basename.split(".")
    kernel_name = parts[0] if parts else "unknown"

    return kernel_name, tensors


def _replay_storage_shape(tensor: TensorInfo) -> tuple:
    """Return the dumped storage shape, which is packed along the last axis for FP4."""
    if tensor.dtype_str not in _PACKED_FP4_DTYPES:
        return tensor.shape if tensor.shape else (-1,)
    if not tensor.shape or tensor.shape[-1] % 2:
        raise ValueError(f"FP4 tensor[{tensor.index}] needs an even innermost logical dimension")
    storage_shape = tensor.shape[:-1] + (tensor.shape[-1] // 2,)
    if math.prod(storage_shape) != tensor.size:
        raise ValueError(f"FP4 tensor[{tensor.index}] dump size does not match its packed shape")
    return storage_shape


# C type name in call_kernel.cpp -> ctypes expression for argtypes binding.
_C_CTYPE_MAP = {
    "void*": "ctypes.c_void_p",
    "uint8_t*": "ctypes.c_void_p",
    "uint16_t*": "ctypes.c_void_p",
    "uint32_t*": "ctypes.c_void_p",
    "uint64_t*": "ctypes.c_void_p",
    "int8_t*": "ctypes.c_void_p",
    "int16_t*": "ctypes.c_void_p",
    "int32_t*": "ctypes.c_void_p",
    "int64_t*": "ctypes.c_void_p",
    "float*": "ctypes.c_void_p",
    "double*": "ctypes.c_void_p",
    "bool": "ctypes.c_bool",
    "int8_t": "ctypes.c_int8",
    "uint8_t": "ctypes.c_uint8",
    "int16_t": "ctypes.c_int16",
    "uint16_t": "ctypes.c_uint16",
    "int32_t": "ctypes.c_int32",
    "uint32_t": "ctypes.c_uint32",
    "int64_t": "ctypes.c_int64",
    "uint64_t": "ctypes.c_uint64",
    "float": "ctypes.c_float",
    "double": "ctypes.c_double",
}


def _load_launch_meta(path: Path, kernel_name: str) -> dict:
    """Read the launch ABI and block dimension recorded by the PyPTO dump callback."""
    try:
        with path.open(encoding="utf-8") as file:
            meta = json.load(file)
    except ValueError as exc:
        raise ValueError(f"Invalid launch metadata {path}: {exc}") from exc
    if not isinstance(meta, dict) or meta.get("kernel_name") != kernel_name:
        raise ValueError(f"Invalid launch metadata {path}: expected kernel {kernel_name}")
    abi = meta.get("abi")
    if not isinstance(abi, list) or not abi or not all(isinstance(entry, dict) for entry in abi):
        raise ValueError(f"Invalid launch metadata {path}: missing launch ABI")
    block_dim = meta.get("block_dim")
    if type(block_dim) is not int or not 0 <= block_dim <= 0xFFFFFFFF:
        raise ValueError(f"Invalid launch metadata {path}: missing or invalid block_dim")
    return meta


def _scalar_replay_expr(value) -> str:
    """Return a Python expression that preserves nonfinite launch scalars."""
    if isinstance(value, float):
        if math.isnan(value):
            return "float('nan')"
        if math.isinf(value):
            return "float('-inf')" if value < 0 else "float('inf')"
    return repr(value)


def _parse_call_kernel_signature(ck_cpp: str) -> Tuple[List[str], List[str], bool, bool]:
    """Validate the C launch signature and recover the argument and return types.

    The last result is True when the caller takes one packed ``uint64_t*`` argument
    instead of one typed argument per kernel parameter.
    """
    error = "Cannot restore launch ABI: call_kernel.cpp signature is missing or unsupported"
    try:
        with open(ck_cpp, encoding="utf-8", errors="replace") as f:
            ck_text = f.read()
    except OSError as exc:
        raise ValueError(error) from exc
    signature = re.search(r'extern\s+"C"\s+(\w+)\s+call_kernel\s*\(([^()]*)\)', ck_text)
    if signature is None or signature[1] not in ("void", "int64_t"):
        raise ValueError(error)
    names, types = [], []
    for param in signature[2].split(","):
        match = re.fullmatch(r"(.+[\s*])([A-Za-z_]\w*)", param.strip())
        if match is None:
            raise ValueError(error)
        types.append(re.sub(r"\s*\*\s*", "*", match[1].strip()))
        names.append(match[2])
    if types[:2] != ["uint32_t", "void*"] or any(ctype not in _C_CTYPE_MAP for ctype in types[2:]):
        raise ValueError(error)
    packed = types[2:] == ["uint64_t*"]
    return names[2:], [_C_CTYPE_MAP[ctype] for ctype in types[2:]], signature[1] == "int64_t", packed


def _replay_pointer(entry, tensors_by_addr):
    """Return the dumped tensor and logical shape that stand in for one pointer sidecar entry."""
    name = entry["name"]
    address = entry.get("addr")
    if address == 0:
        is_null = entry.get("is_null")
        if is_null is False:
            raise ValueError(f"Cannot restore launch ABI: runtime could not resolve non-null pointer {name}")
        if is_null is not True:
            raise ValueError(f"Cannot restore launch ABI: zero address for {name} without a valid is_null "
                             "marker; capture a new dump with a compatible runtime")
        return None, None
    candidates = tensors_by_addr.get(address)
    if not candidates:
        raise ValueError(f"Cannot restore launch ABI: no dumped tensor for {name}")
    expected_shape = tuple(entry.get("shape") or ())
    expected_size = entry.get("size")
    matching = [tensor for tensor in candidates if not expected_size or tensor.size == expected_size]
    if not matching:
        raise ValueError(f"Cannot restore launch ABI: inconsistent size for {name}")
    tensor = next((item for item in matching if item.shape == expected_shape), None)
    if tensor is None and (not expected_shape or not any(item.shape for item in matching)):
        tensor = matching[0]
    if tensor is None:
        raise ValueError(f"Cannot restore launch ABI: inconsistent shape for {name}")
    # Several dumped tensors may share the address; the largest allocation is the storage.
    return max(candidates, key=lambda item: item.size), tuple(tensor.shape)


def _bind_launch_arguments(arg_names, arg_ctypes, tensors, launch_meta):
    """Recover every ABI argument, rejecting incomplete or ambiguous bindings before launch."""
    if not arg_names or len(arg_names) != len(arg_ctypes) or any(ct is None for ct in arg_ctypes):
        raise ValueError("Cannot restore launch ABI: call_kernel.cpp signature is missing or unsupported")
    tensors_by_addr = {}
    for tensor in tensors:
        tensors_by_addr.setdefault(tensor.addr, []).append(tensor)
    entries = launch_meta["abi"]
    if [entry.get("name") for entry in entries] != arg_names[:len(entries)]:
        raise ValueError("Cannot restore launch ABI: sidecar/order differs from call_kernel.cpp")
    launch, shapes = [], {}
    for entry, ct in zip(entries, arg_ctypes):
        name = entry["name"]
        if entry.get("kind") == "ptr" and ct == "ctypes.c_void_p":
            storage, shape = _replay_pointer(entry, tensors_by_addr)
            if storage is None:
                shapes[name] = None
                launch.append("ctypes.c_void_p(0)")
                continue
            shapes[name] = shape
            launch.append(f"ctypes.c_void_p(t_{storage.io_type}_{storage.index}.data_ptr())")
        elif (entry.get("kind") == "scalar" and ct != "ctypes.c_void_p"
              and isinstance(entry.get("value"), (int, float, bool))):
            launch.append(_scalar_replay_expr(entry["value"]))
        elif entry.get("kind") == "window" and ct == "ctypes.c_void_p":
            logging.warning(f"launch-args: distributed Window descriptor for {name} cannot be"
                            " restored offline; passing null")
            launch.append("ctypes.c_void_p(0)")
        else:
            raise ValueError(f"Cannot restore launch ABI: unsupported value/type for {name}")
    # Dynamic-dimension tail args (__pypto_dyn_*). Newer sidecars record, per tensor,
    # the launch-argument slot feeding each dynamic dimension; when present it is the
    # authoritative mapping and the signature is only used for the count/order check.
    tail_count = len(arg_names) - len(entries)
    slot_map: Dict[int, str] = {}
    if tail_count:
        for entry in entries:
            slots = entry.get("dynamic_slots")
            if not slots or entry.get("kind") != "ptr":
                continue
            shape = shapes.get(entry.get("name"))
            for axis, slot in enumerate(slots):
                if slot is None or slot < 0:
                    continue
                if shape is None:
                    slot_map[int(slot)] = "0"
                elif axis < len(shape):
                    slot_map[int(slot)] = repr(shape[axis])
        if slot_map:
            if len(slot_map) != tail_count:
                raise ValueError("Cannot restore launch ABI: sidecar dynamic_slots do not match the "
                                 f"signature's {tail_count} dynamic dimension arguments")
            return launch, [slot_map[slot] for slot in sorted(slot_map)]
    dynamic = []
    for name, ct in zip(arg_names[len(entries):], arg_ctypes[len(entries):]):
        match = re.fullmatch(r"__pypto_dyn_(.+)_(\d+)", name)
        if match is None or ct not in ("ctypes.c_int64", "ctypes.c_int32"):
            raise ValueError(f"Cannot restore launch ABI: missing scalar or unsupported dynamic dimension {name}")
        base, axis = match.group(1), int(match.group(2))
        candidates = [key for key in (base, base + "_0") if key in shapes]
        if len(candidates) != 1:
            raise ValueError(f"Cannot restore launch ABI: unresolved or ambiguous dynamic dimension {name}")
        shape = shapes[candidates[0]]
        if shape is not None and axis >= len(shape):
            raise ValueError(f"Cannot restore launch ABI: unresolved or ambiguous dynamic dimension {name}")
        dynamic.append("0" if shape is None else repr(shape[axis]))
    return launch, dynamic


def _bind_packet_arguments(tensors, launch_meta):
    """Recover the 64-bit launch packet of a packed caller from the per-parameter sidecar.

    Pointers travel as addresses, scalars as their eight-byte slot value and the dynamic
    dimensions follow the parameters in the slot order recorded by ``dynamic_slots``.
    """
    tensors_by_addr = {}
    for tensor in tensors:
        tensors_by_addr.setdefault(tensor.addr, []).append(tensor)
    entries = launch_meta["abi"]
    words, slot_map = [], {}
    for entry in entries:
        name = entry.get("name")
        kind = entry.get("kind")
        shape = None
        if kind == "ptr":
            storage, shape = _replay_pointer(entry, tensors_by_addr)
            words.append("0" if storage is None else f"t_{storage.io_type}_{storage.index}.data_ptr()")
        elif kind == "scalar" and isinstance(entry.get("value"), (int, float, bool)):
            value = entry["value"]
            if isinstance(value, bool):
                words.append(str(int(value)))
            elif isinstance(value, float):
                # FP32 scalars occupy the low 32 bits of their slot as IEEE-754 bits.
                words.append(f"_f32({_scalar_replay_expr(value)})")
            else:
                words.append(repr(value))
        elif kind == "window":
            logging.warning(f"launch-args: distributed Window descriptor for {name} cannot be"
                            " restored offline; passing null")
            words.append("0")
        else:
            raise ValueError(f"Cannot restore launch ABI: unsupported value/type for {name}")
        for axis, slot in enumerate(entry.get("dynamic_slots") or ()):
            if kind != "ptr" or slot is None or slot < 0:
                continue
            if shape is None:
                slot_map[int(slot)] = "0"
            elif axis < len(shape):
                slot_map[int(slot)] = repr(shape[axis])
    if sorted(slot_map) != list(range(len(entries), len(entries) + len(slot_map))):
        raise ValueError("Cannot restore launch ABI: sidecar dynamic_slots do not form the packet tail")
    return words, [slot_map[slot] for slot in sorted(slot_map)]


def _elf_sections(data: bytes) -> Dict[str, Tuple[int, int]]:
    """Parse a little-endian ELF64's section table: name -> (file offset, size)."""
    if len(data) < 64 or data[:4] != b"\x7fELF":
        return {}
    e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
    e_shentsize = struct.unpack_from("<H", data, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", data, 0x3C)[0]
    e_shstrndx = struct.unpack_from("<H", data, 0x3E)[0]
    if not e_shoff or not e_shnum:
        return {}

    def shdr(i):
        base = e_shoff + i * e_shentsize
        sh_name = struct.unpack_from("<I", data, base)[0]
        sh_offset = struct.unpack_from("<Q", data, base + 0x18)[0]
        sh_size = struct.unpack_from("<Q", data, base + 0x20)[0]
        sh_type = struct.unpack_from("<I", data, base + 4)[0]
        sh_link = struct.unpack_from("<I", data, base + 0x28)[0]
        sh_entsize = struct.unpack_from("<Q", data, base + 0x38)[0]
        return sh_name, sh_offset, sh_size, sh_type, sh_link, sh_entsize

    str_off = shdr(e_shstrndx)[1]
    out: Dict[str, Tuple[int, int]] = {}
    for i in range(e_shnum):
        sh_name, sh_offset, sh_size, sh_type, sh_link, sh_entsize = shdr(i)
        end = data.index(b"\0", str_off + sh_name)
        name = data[str_off + sh_name:end].decode("utf-8", "replace")
        out[name] = (sh_offset, sh_size)
    return out


def _find_bisheng_tools() -> Optional[Tuple[str, str, str]]:
    """Locate the bisheng toolchain's ld.lld + llvm-objdump + llvm-symbolizer.

    The pair relocations in the embedded device ELF's .debug_line are applied at
    link time by this lld, so linking the embedded ELF once through it yields a
    file whose line table stock LLVM consumers can decode.  llvm-symbolizer
    with --inlines then extracts the full inline call chain (intrinsic →
    user kernel) from the linked DWARF.

    Returns (ld_lld, llvm_objdump, llvm_symbolizer) or None when the toolchain
    is unavailable.
    """
    override = os.environ.get("PYPTO_BISHENG_BIN")
    roots = []
    if override:
        roots.append(override)
    ascend = os.environ.get("ASCEND_HOME_PATH")
    if ascend:
        roots.append(os.path.join(ascend, "tools", "bisheng_compiler", "bin"))
        roots.append(os.path.join(ascend, "..", "tools", "bisheng_compiler", "bin"))
        roots.append(os.path.join(ascend, "bin"))
        roots.append(os.path.join(ascend, "tools", "mssanitizer", "bin"))
        roots.append(os.path.join(ascend, "tools", "msopprof", "bin"))
    candidates = []
    for root in roots:
        ld = os.path.join(root, "ld.lld")
        objdump = os.path.join(root, "llvm-objdump")
        symbolizer = os.path.join(root, "llvm-symbolizer")
        if os.path.isfile(ld) and os.path.isfile(objdump) and os.path.isfile(symbolizer):
            candidates.append((ld, objdump, symbolizer))
    if candidates:
        return candidates[0]
    # Fallback: look for llvm-symbolizer separately if not in the same dir
    for root in roots:
        ld = os.path.join(root, "ld.lld")
        objdump = os.path.join(root, "llvm-objdump")
        if not os.path.isfile(ld) or not os.path.isfile(objdump):
            continue
        for sym_root in roots:
            symbolizer = os.path.join(sym_root, "llvm-symbolizer")
            if os.path.isfile(symbolizer):
                return (ld, objdump, symbolizer)
    return None


def _resolve_pc_to_source_via_tools(so_path: str, pc: int, tools: Tuple[str, str, str],
                                    symbol: str = "", symbol_offset: int = 0
                                    ) -> Optional[Tuple[str, int, List[Tuple[str, int]]]]:
    """Resolve a device Error-PC to (file, line, inline_chain) via bisheng tools.

    1. Cut the embedded device ELF (section __aicore_rel_binary) out of the .so.
    2. ld.lld -Ttext=0 links it, applying the CCE pair relocations to
       .debug_line and placing .text at address 0 (PC offsets need no rebase).
       (-shared is NOT used: kernels with pl.printf reference
       DebugTunnel globals whose R_AICORE_MOVADRP_G4 relocations are rejected
       in shared mode; plain relocation output links fine.)
    3. When the plog carries symbol+offset, rebase the PC through the symbol
       table: fatobj (mix) kernels have their AIV entry symbol at a non-zero
       .text offset, which shifts fixedPCOffset by exactly that amount.
    4. llvm-symbolizer --inlines maps the PC to the FULL inline call chain
       (innermost intrinsic → outer helper → user kernel code), upgrading the
       localization from "which intrinsic" to "which user-kernel call site".
       Falls back to llvm-objdump -d -l (single row) when the symbolizer is
       unavailable.

    The linked device ELF is persisted next to the .so as
    <kernel>_device_linked.so (relocations applied, .text at 0), so the dump
    directory keeps a directly-symbolizable device image for offline analysis.

    Returns (file, line, chain) where chain is a list of (file, line) from
    innermost to outermost inline frame; chain has a single entry on the
    objdump fallback path.
    """
    import shutil
    import tempfile

    ld, objdump, symbolizer = tools
    data = open(so_path, "rb").read()
    outer = _elf_sections(data)
    rel = outer.get("__aicore_rel_binary")
    if rel is None:
        return None
    tmp = tempfile.mkdtemp(prefix="pc_resolve_")
    try:
        obj = os.path.join(tmp, "device.o")
        with open(obj, "wb") as f:
            f.write(data[rel[0]:rel[0] + rel[1]])
        linked = os.path.join(tmp, "device_linked.so")
        try:
            subprocess.run([ld, "-Ttext=0", obj, "-o", linked],
                           capture_output=True, timeout=120, check=True)
        except (subprocess.SubprocessError, OSError):
            return None
        base = os.path.basename(so_path)
        stem = base[:-len("_call_kernel.so")] if base.endswith("_call_kernel.so") else "device"
        try:
            shutil.copyfile(linked, os.path.join(os.path.dirname(so_path), f"{stem}_device_linked.so"))
        except OSError:
            pass
        if symbol:
            try:
                syms = subprocess.run([objdump, "--syms", linked],
                                      capture_output=True, text=True, timeout=120, check=True)
                for line in syms.stdout.splitlines():
                    parts = line.split()
                    if len(parts) >= 6 and parts[3] == ".text" and parts[5] == symbol:
                        pc = int(parts[0], 16) + symbol_offset
                        logging.info(f"symbol {symbol}+0x{symbol_offset:x} -> PC 0x{pc:x}")
                        break
            except (subprocess.SubprocessError, OSError, ValueError):
                pass
        chain = _resolve_pc_via_symbolizer(symbolizer, linked, pc)
        if chain is not None:
            # Pick the innermost user-source frame (not CANN include headers,
            # not call_kernel.cpp) as primary, so the user sees the exact
            # instruction call site (e.g. the TSTORE line) in their kernel,
            # not the outermost dispatch wrapper.
            primary_file, primary_line = chain[-1]
            for c_file, c_line in chain:
                if "/include/" not in c_file and not c_file.endswith("call_kernel.cpp"):
                    primary_file, primary_line = c_file, c_line
                    break
            return primary_file, primary_line, chain
        return _resolve_pc_via_objdump(objdump, linked, pc)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _resolve_pc_via_symbolizer(symbolizer: str, linked: str, pc: int
                               ) -> Optional[List[Tuple[str, int]]]:
    """Map PC to the full inline chain via llvm-symbolizer --inlines.

    Output pairs (function name, file:line:col) from innermost to outermost;
    e.g. an inlined intrinsic reports the intrinsic header frame followed by
    each enclosing inline site up to the user kernel. Returns [(file, line)...]
    or None when the tool is unavailable or no frame resolves.
    """
    try:
        result = subprocess.run(
            [symbolizer, "--obj", linked, "--inlines", "--output-style=LLVM"],
            input=f"0x{pc:x}\n", capture_output=True, text=True, timeout=120,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    if result.returncode != 0:
        return None
    raw = [s.strip() for s in result.stdout.splitlines()]
    # Strip empty lines; remainder is pairs of (func, file:line:col) from
    # innermost to outermost. Empty lines appear when a frame's DILocation
    # spans multiple scopes — skip them conservatively.
    lines = [s for s in raw if s]
    loc_re = re.compile(r"^(.+):(\d+):(\d+)$")
    chain: List[Tuple[str, int]] = []
    for i in range(0, len(lines) - 1, 2):
        m = loc_re.match(lines[i + 1])
        if m and "/" in m.group(1):
            chain.append((m.group(1), int(m.group(2))))
    return chain if chain else None


def _resolve_pc_via_objdump(objdump: str, linked: str, pc: int
                            ) -> Optional[Tuple[str, int, List[Tuple[str, int]]]]:
    """Fallback: map PC to a single (file, line) via llvm-objdump -d -l."""
    try:
        result = subprocess.run(
            [objdump, "-d", "-l", linked],
            capture_output=True, text=True, timeout=120,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    if result.returncode != 0:
        return None
    rows: List[Tuple[int, str, int]] = []
    marker = re.compile(r"^(.+[^()]):(\d+)$")
    addr_re = re.compile(r"^\s+([0-9a-fA-F]+):")
    cur_file: Optional[str] = None
    cur_line = 0
    for raw in result.stdout.splitlines():
        line = raw.rstrip()
        m = marker.match(line)
        if m and "/" in m.group(1):
            cur_file, cur_line = m.group(1), int(m.group(2))
            continue
        ma = addr_re.match(line)
        if ma and cur_file is not None:
            rows.append((int(ma.group(1), 16), cur_file, cur_line))
    valid = [r for r in rows if r[2] and r[0] <= pc]
    if not valid:
        return None
    src = (valid[-1][1], valid[-1][2])
    return src[0], src[1], [src]


def _resolve_pc_to_source(so_path: str, pc: int, symbol: str = "", symbol_offset: int = 0) -> Optional[Tuple[str, int]]:
    """Map a device Error-PC offset to (file, line) via the bisheng toolchain.

    The device code's .debug_line carries CCE pair relocations that stock DWARF
    consumers cannot apply. The toolchain's own ld.lld applies them at link
    time, so the embedded device ELF is linked once (-Ttext=0, no rebase
    needed) and decoded with llvm-symbolizer (preferred) or llvm-objdump
    (fallback). Returns None when the toolchain is unavailable.
    """
    tools = _find_bisheng_tools()
    if tools is None:
        logging.warning("bisheng toolchain not found, Error-PC source line unavailable")
        return None
    result = _resolve_pc_to_source_via_tools(
        so_path, pc, tools, symbol=symbol, symbol_offset=symbol_offset)
    if result:
        return result[0], result[1]
    return None


def _resolve_pc_to_source_with_chain(so_path: str, pc: int, symbol: str = "", symbol_offset: int = 0
                                     ) -> Optional[Tuple[str, int, List[Tuple[str, int]]]]:
    """Like _resolve_pc_to_source, but returns the full inline chain.

    Returns (file, line, chain) where chain is [(file, line), ...] from
    innermost (intrinsic) to outermost (kernel entry), or None.
    """
    tools = _find_bisheng_tools()
    if tools is None:
        logging.warning("bisheng toolchain not found, Error-PC source line unavailable")
        return None
    return _resolve_pc_to_source_via_tools(so_path, pc, tools, symbol=symbol, symbol_offset=symbol_offset)


def _source_snippet(src_file: str, src_line: int, context: int = 3) -> str:
    """Render a few source lines around src_line for the localization report."""
    try:
        with open(src_file, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return ""
    start = max(src_line - context, 1)
    end = min(src_line + context, len(lines))
    out = []
    for n in range(start, end + 1):
        marker = ">" if n == src_line else " "
        out.append(f"  {marker} {n:5d} | {lines[n - 1].rstrip()}")
    return "\n".join(out) + "\n"


# -------------------------------------------------------------------
# Timeout-class diagnosis: compare execution under msnpureport singlecommit
# -------------------------------------------------------------------



def _find_msnpureport() -> str:
    """Locate the msnpureport driver tool (mirrors debug_aicore_error.py)."""
    env_path = os.environ.get("MSNPUREPORT_PATH", "")
    if env_path and os.path.isfile(env_path):
        return env_path
    ascend_home = os.environ.get("ASCEND_HOME_PATH", "")
    if ascend_home:
        ascend_root = os.path.dirname(os.path.abspath(ascend_home))
        cand = os.path.join(ascend_root, "driver", "tools", "msnpureport")
        if os.path.isfile(cand):
            return cand
    return "/usr/local/Ascend/driver/tools/msnpureport"


def _is_docker_env() -> bool:
    if os.path.exists("/.dockerenv"):
        return True
    try:
        with open("/proc/1/cgroup", "r") as f:
            content = f.read()
            if "docker" in content or "kubepods" in content:
                return True
    except (OSError, PermissionError):
        pass
    return False


def _msnpureport_config(tool, device_id, is_docker, *options):
    cmd = [tool, "config", *options, "-d", str(device_id)]
    if is_docker:
        cmd.append("--docker")
    cmd_str = " ".join(cmd)
    logging.info("msnpureport config: %s", cmd_str)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        output = result.stdout.strip()
        if result.stderr:
            output += "\n" + result.stderr.strip()
        return result.returncode == 0, cmd_str, output
    except (subprocess.TimeoutExpired, OSError) as exc:
        return False, cmd_str, f"[ERROR] {exc}"


def run_singlecommit_diagnosis(script_path: str, device_id: int, out_dir: str,
                                timeout: int) -> dict:
    """Compare with singlecommit enabled only when the original setting is disabled."""
    result: dict = {"executed": False, "passed": False, "sc_work": "",
                    "sc_start": 0.0, "output": "", "log": "", "reason": ""}
    tool = _find_msnpureport()
    if not os.path.isfile(tool):
        result["reason"] = "找不到驱动工具 msnpureport"
        result["log"] = "msnpureport not found, singlecommit diagnosis skipped\n"
        logging.warning(result["log"].strip())
        return result

    is_docker = _is_docker_env()
    ok, cmd_str, config = _msnpureport_config(tool, device_id, is_docker, "--get")
    log_lines = [f"msnpureport read config: {cmd_str}", config, ""]
    modes = re.findall(
        r"^[ \t|]*(?:(?:ai[ \t]*core|aic)[ \t]+)?single[ _-]*commit(?:[ \t]+mode)?"
        r"[ \t]*[:=|][ \t]*(0|1|off|on|enable[d]?|disable[d]?)[ \t|]*$",
        config, re.IGNORECASE | re.MULTILINE,
    )
    enabled_states = {mode.lower() in {"1", "on", "enable", "enabled"} for mode in modes}
    if not ok or enabled_states != {False}:
        reason = "singlecommit already enabled" if ok and enabled_states == {True} else (
            "could not read a unique singlecommit setting"
        )
        result["reason"] = ("设备原本已启用 singlecommit，无法与未开启 singlecommit 的运行作对照"
                            if ok and enabled_states == {True} else "无法读取唯一的 singlecommit 配置")
        message = f"Singlecommit diagnosis skipped: {reason}"
        logging.warning(message)
        result["log"] = "\n".join([*log_lines, message]) + "\n"
        return result

    result["sc_work"] = out_dir
    run_output = ""
    try:
        ok, cmd_str, msn_out = _msnpureport_config(tool, device_id, is_docker, "--set", "--singlecommit", "1")
        log_lines += [f"msnpureport enable single-step: {cmd_str}", msn_out, ""]
        if not ok:
            logging.warning("enable singlecommit failed: %s", msn_out)
            result["reason"] = "驱动拒绝开启 singlecommit，见诊断日志中的命令输出"
            log_lines.append("Singlecommit diagnosis skipped: enable command failed")
            return result

        env = os.environ.copy()
        env["ASCEND_WORK_PATH"] = out_dir
        logging.info("========== Re-executing under singlecommit=1 ==========")
        result["sc_start"] = time.time()
        try:
            r = subprocess.run([sys.executable, script_path], capture_output=True,
                               text=True, timeout=timeout, env=env)
            run_output = r.stdout or ""
            if r.stderr:
                run_output += "\n[stderr]\n" + r.stderr
            result["passed"] = r.returncode == 0 and _REPLAY_PASS in run_output.splitlines()
            result["executed"] = True
        except subprocess.TimeoutExpired as exc:
            captured = (exc.stdout or b"", exc.stderr or b"")
            run_output = "\n".join(text.decode("utf-8", errors="replace") if isinstance(text, bytes) else text
                                   for text in captured)
            result["reason"] = f"对照进程超过工具等待时限（{timeout} 秒）"
            run_output += f"\n[ERROR] repro timed out ({timeout}s) under singlecommit=1"
            result["executed"] = True
        except OSError as exc:
            result["reason"] = "无法启动对照进程，见诊断日志中的错误信息"
            run_output = f"[ERROR] could not start singlecommit replay: {exc}"
        result["output"] = run_output
        log_lines.append(f"Re-execute (singlecommit=1):\n{run_output}")
    finally:
        restored, cmd_str, msn_out = _msnpureport_config(tool, device_id, is_docker, "--set", "--singlecommit", "0")
        if not restored:
            logging.warning("restore singlecommit failed: %s", msn_out)
        log_lines += ["", f"msnpureport restore: {cmd_str}",
                      msn_out if restored else f"[ERROR] restore command failed: {msn_out}", ""]
        result["log"] = "\n".join(log_lines) + "\n"
    return result


def _read_error_plogs(work_dir: str, since: float, pid: Optional[int]):
    """Read candidate plogs; original evidence requires dump anchoring and replay requires its PID."""
    directories = (os.path.join(work_dir, "log"), os.environ.get("ASCEND_PROCESS_LOG_PATH"),
                   os.path.join(os.path.expanduser("~"), "ascend", "log"))
    if pid is None:
        directories = (os.path.join(work_dir, "log"),)
    plogs = {}
    for base_dir in directories:
        if not base_dir or not os.path.isdir(base_dir):
            continue
        for root, _, fnames in os.walk(base_dir):
            for fname in fnames:
                if not fname.startswith(f"plog-{pid}_" if pid is not None else "plog-"):
                    continue
                fpath = os.path.realpath(os.path.join(root, fname))
                try:
                    mtime = os.path.getmtime(fpath)
                except OSError:
                    continue
                if mtime >= since:
                    plogs[fpath] = mtime
    for path in sorted(plogs, key=plogs.get, reverse=True):
        try:
            with open(path, encoding="utf-8", errors="replace") as log:
                yield path, log.read()
        except OSError:
            continue


def _reproduction_pid(output: str) -> Optional[int]:
    """Get the process identity emitted by the generated reproduction script."""
    match = re.search(r"^Reproduction PID: ([0-9]+)$", output, re.MULTILINE)
    return int(match.group(1)) if match else None


def _locate_error_pc(so_path: str, work_dir: str, since: float) -> Optional[Tuple[int, str, Optional[Tuple[str, int]]]]:
    """Locate this process's Error PC and resolve it using the embedded helpers."""
    pc_line_re = re.compile(r"Error PC information\..*?fixedPCOffset=0x([0-9a-fA-F]+)")
    sym_re = re.compile(r"Error symbol information\..*?symbol=(\S+?)(?:\+0x([0-9a-fA-F]+))?\.?\s*$", re.MULTILINE)
    for _, text in _read_error_plogs(work_dir, since, os.getpid()):
        m = pc_line_re.search(text)
        if m:
            sym, sym_off = "", 0
            ms = sym_re.search(text)
            if ms:
                sym = ms.group(1)
                sym_off = int(ms.group(2), 16) if ms.group(2) else 0
            pc = int(m.group(1), 16)
            src = _resolve_pc_to_source(so_path, pc, symbol=sym, symbol_offset=sym_off)
            return pc, sym, src
    return None


_PC_ALL_RE = re.compile(
    r"Error PC information\.\s*coreId=(\d+),\s*coreType=(\d+).*?"
    r"fixedPCOffset=0x([0-9a-fA-F]+)")
_SYM_ALL_RE = re.compile(
    r"Error symbol information\.\s*coreId=(\d+),\s*coreType=(\d+),\s*"
    r"symbol=(\S+?)(?:\+0x([0-9a-fA-F]+))?\.?\s*$",
    re.MULTILINE)


def _dump_source_location(location, dump_dir):
    if not location:
        return None
    source, line = location
    copy = Path(dump_dir) / Path(source).name
    return (str(copy) if copy.is_file() else source, line)


def _locate_error_pcs(so_path: str, work_dir: str, since: float, pid: Optional[int] = None) -> List[dict]:
    """Collect logged Error PCs from the reproduction process and resolve their source locations."""
    if pid is None:
        return []
    aggregated: Dict[Tuple[str, int, str, int], dict] = {}
    for _, text in _read_error_plogs(work_dir, since, pid):
        if not _PC_ALL_RE.search(text):
            continue
        pcs_by_core: Dict[Tuple[str, str], List[int]] = {}
        syms_by_core: Dict[Tuple[str, str], List[Tuple[str, int]]] = {}
        for m in _PC_ALL_RE.finditer(text):
            pcs_by_core.setdefault((m.group(1), m.group(2)), []).append(int(m.group(3), 16))
        for m in _SYM_ALL_RE.finditer(text):
            sym = m.group(3)
            off = int(m.group(4), 16) if m.group(4) else 0
            syms_by_core.setdefault((m.group(1), m.group(2)), []).append((sym, off))
        for key, pcs in pcs_by_core.items():
            syms = syms_by_core.get(key, [])
            for i, pc in enumerate(pcs):
                sym, off = syms[i] if i < len(syms) else ("", 0)
                akey = (key[1], pc, sym, off)
                rec = aggregated.get(akey)
                if rec is None:
                    rec = {"core_type": int(key[1]), "core_ids": set(), "pc": pc,
                           "symbol": sym, "symbol_offset": off, "src": None}
                    aggregated[akey] = rec
                rec["core_ids"].add(int(key[0]))

    records = []

    def lookup(pc, **symbol):
        return _resolve_pc_to_source_with_chain(so_path, pc, **symbol)

    for rec in aggregated.values():
        resolved = lookup(rec["pc"], symbol=rec["symbol"], symbol_offset=rec["symbol_offset"])
        if resolved:
            rec["src"] = _dump_source_location(resolved[:2], Path(so_path).parent)
            rec["inline_chain"] = resolved[2]
        else:
            rec["src"] = None
            rec["inline_chain"] = None
        rec["core_ids"] = sorted(rec["core_ids"])
        records.append(rec)
    return records


def _format_error_pc_records(records: List[dict], dump_dir: str) -> str:
    """Render logged Error PCs, source mappings, and inline call chains."""
    if not records:
        return "Error PC：复现日志中未找到可归属到本次运行的记录。\n"
    out: List[str] = []
    for rec in records:
        label = "AICORE(cube)" if rec["core_type"] == 0 else "AIVECTOR(vec)"
        sym_repr = f"{rec['symbol']}+0x{rec['symbol_offset']:x}" if rec["symbol"] else "<unknown>"
        out.append(f"[{label} cores={','.join(str(c) for c in rec['core_ids'])}] "
                   f"ErrorPC: 0x{rec['pc']:x}  symbol={sym_repr}")
        chain = rec.get("inline_chain") or ([rec["src"]] if rec["src"] else [])
        if chain:
            src_file, src_line = rec["src"] if rec["src"] is not None else chain[-1]
            for idx, (c_file, c_line) in enumerate(chain):
                # Prefer the source copies shipped inside the dump dir so the
                # report never depends on the (ephemeral) build tree.
                c_file, c_line = _dump_source_location((c_file, c_line), dump_dir)
                arrow = "->" if os.path.basename(c_file) == os.path.basename(src_file) and c_line == src_line else " |"
                out.append(f"    {arrow} {c_file}:{c_line}")
            src_file, src_line = rec["src"] if rec["src"] is not None else chain[-1]
            snippet = _source_snippet(src_file, src_line)
            if snippet:
                out.append(snippet.rstrip("\n"))
        else:
            out.append("    Source: <line table not resolvable in call_kernel.so>")
        out.append("")
    return "\n".join(out)


def codegen_test_script(
    call_kernel_so: str,
    kernel_name: str,
    dump_file: str,
    tensors: List[TensorInfo],
    device_id: int,
    output_path: str,
    launch_meta: dict,
    block_dim: int = 1,
    work_dir: str = "",
    op_timeout: Optional[int] = None,
) -> None:
    """生成单算子复现脚本。"""
    with open(dump_file, "rb") as f:
        all_data = f.read()

    text_end = _dump_payload_offset(all_data)

    tensor_data_list = []
    offset = text_end
    if sum(t.size for t in tensors) > len(all_data) - offset:
        raise ValueError("Truncated dump tensor payload")
    for t in sorted(tensors, key=lambda x: x.index):
        tensor_data = all_data[offset:offset + t.size]
        tensor_data_list.append(tensor_data)
        offset += t.size

    bin_dir = os.path.dirname(output_path)
    load_lines: List[str] = []
    tensors_sorted = sorted(tensors, key=lambda x: x.index)

    ck_cpp = os.path.join(os.path.dirname(call_kernel_so), "call_kernel.cpp")
    arg_names, arg_ctypes, returns_dimension, packed = _parse_call_kernel_signature(ck_cpp)
    if packed:
        launch_exprs, dyn_vals = _bind_packet_arguments(tensors_sorted, launch_meta)
    else:
        launch_exprs, dyn_vals = _bind_launch_arguments(arg_names, arg_ctypes, tensors_sorted, launch_meta)

    for t, data in zip(tensors_sorted, tensor_data_list):
        bin_path = os.path.join(bin_dir, f"tensor_{t.io_type}_{t.index}.bin")
        with open(bin_path, "wb") as f:
            f.write(data)

        var = f"t_{t.io_type}_{t.index}"
        torch_dtype = _STR_TO_TORCH.get(t.dtype_str, "torch.float16")
        np_dtype = _STR_TO_NP.get(t.dtype_str, "np.float16")
        shape_repr = repr(_replay_storage_shape(t))
        load_lines.append(f"{var}_bin = r'{bin_path}'")
        load_lines.append(f"{var}_np = np.fromfile({var}_bin, dtype={np_dtype})")
        load_lines.append(f"{var}_np = {var}_np.reshape({shape_repr})")
        load_lines.append(f"{var} = torch.tensor(")
        load_lines.append(f"    {var}_np, device=device).view({torch_dtype})")

    lines = [
        "#!/usr/bin/env python3",
        "# Auto-generated by debug_aicore_error_pro_repro.py",
        f"# Kernel: {kernel_name}",
        f"# Device: {device_id}",
        f"# block_dim: {block_dim}",
        "",
        "import ctypes",
        "import logging",
        "import os",
        "import re",
        "import struct",
        "import subprocess",
        "import sys",
        "import time",
        "from typing import Dict, List, Optional, Tuple",
        "",
        "import numpy as np",
        "import torch",
        "import torch_npu  # noqa: F401",
        "",
        "",
    ]

    # Embed the Error-PC line resolver so this script is self-contained: on
    # reproduction it prints the source file/line itself, without needing the
    # repro tool or the build directory. Sourced live via inspect so the copy
    # can never drift from the tool's own implementation.
    lines.append(inspect.getsource(_elf_sections).rstrip())
    lines.append("")
    lines.append(inspect.getsource(_find_bisheng_tools).rstrip())
    lines.append("")
    lines.append(inspect.getsource(_resolve_pc_via_symbolizer).rstrip())
    lines.append("")
    lines.append(inspect.getsource(_resolve_pc_via_objdump).rstrip())
    lines.append("")
    lines.append(inspect.getsource(_resolve_pc_to_source_via_tools).rstrip())
    lines.append("")
    lines.append(inspect.getsource(_resolve_pc_to_source).rstrip())
    lines.append("")
    lines.append(inspect.getsource(_read_error_plogs).rstrip())
    lines.append("")
    lines.append(inspect.getsource(_locate_error_pc).rstrip())
    lines.append("")
    lines.append("")

    lines += [
        f"device = torch.device('npu:{device_id}')",
        "torch.npu.set_device(device)",
        "print(f'Reproduction PID: {os.getpid()}', flush=True)",
        "print(f'Reproduction device: {torch.npu.get_device_name(device)}', flush=True)",
        "",
        f"_so_path = r'{call_kernel_so}'",
        "_SO = ctypes.CDLL(_so_path)",
        "",
        f"_work_dir = r'{work_dir}'",
        "",
    ]
    lines.extend(load_lines)
    if op_timeout is not None:
        lines += ["_acl = ctypes.CDLL('libascendcl.so')",
                  "_acl.aclrtSetOpExecuteTimeOut.argtypes = [ctypes.c_uint32]",
                  "_acl.aclrtSetOpExecuteTimeOut.restype = ctypes.c_int",
                  f"_timeout_status = _acl.aclrtSetOpExecuteTimeOut({op_timeout})",
                  "if _timeout_status != 0:",
                  "    raise RuntimeError(f'Cannot set device execution timeout: {_timeout_status}')",
                  f"print('Reproduction device timeout: {op_timeout} s (ACL)', flush=True)"]
    lines += [
        "",
        f"_launch_vals = [{', '.join(launch_exprs)}]",
        f"_dyn_args = [{', '.join(dyn_vals)}]",
        "_stream = torch.npu.current_stream()",
        f"_block_dim = {block_dim}",
        "",
    ]
    if packed:
        lines += [
            "_f32 = lambda v: int.from_bytes(struct.pack('<f', v), 'little')",
            "_packet = (ctypes.c_uint64 * (len(_launch_vals) + len(_dyn_args)))(*_launch_vals, *_dyn_args)",
            "_SO.call_kernel.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]",
            "_SO.call_kernel.restype = ctypes.c_int64",
            f"print('Recovered ABI: {len(launch_exprs)} arguments, {len(dyn_vals)} dynamic dimensions', "
            "flush=True)",
            "print(f'Dynamic dimensions: {_dyn_args}', flush=True)",
            "print(f'Launching kernel with block_dim={_block_dim}', flush=True)",
            "_launch_result = _SO.call_kernel(_block_dim, getattr(_stream, '_as_parameter_'), _packet)",
        ]
    else:
        lines += [
            "_SO.call_kernel.argtypes = [ctypes.c_uint32, ctypes.c_void_p, "
            f"{', '.join(arg_ctypes)}]",
            f"_SO.call_kernel.restype = {'ctypes.c_int64' if returns_dimension else 'None'}",
            f"print('Recovered ABI: {len(launch_exprs)} arguments, {len(dyn_vals)} dynamic dimensions', "
            "flush=True)",
            "print(f'Dynamic dimensions: {_dyn_args}', flush=True)",
            "print(f'Launching kernel with block_dim={_block_dim}', flush=True)",
            "_launch_result = _SO.call_kernel(_block_dim, getattr(_stream, '_as_parameter_'), "
            "*_launch_vals, *_dyn_args)",
        ]
    lines += [
        "if _launch_result is not None and _launch_result < 0:",
        "    raise RuntimeError(f'call_kernel launch setup failed: {_launch_result}')",
        "print(f'Launch returned: {_launch_result}', flush=True)",
        "try:",
        "    torch.npu.synchronize()",
        f"    print({_REPLAY_PASS!r})",
        "    sys.exit(0)",
        "except Exception as e:",
        "    print(f'Execution failed: {e}')",
        "    _work = os.environ.get('ASCEND_WORK_PATH') or _work_dir",
        "    _hit = _locate_error_pc(_so_path, _work, time.time() - 120.0)",
        "    if _hit:",
        "        _pc, _sym, _src = _hit",
        "        print(f'ErrorPC: 0x{_pc:x}')",
        "        print(f'Symbol: {_sym or \"<unknown>\"}')",
        "        if _src:",
        "            _local = os.path.join(os.path.dirname(_so_path), os.path.basename(_src[0]))",
        "            if os.path.isfile(_local):",
        "                _src = (_local, _src[1])",
        "            print(f'Source: {_src[0]}:{_src[1]}')",
        "    else:",
        "        print('ErrorPC: <not found in plog>')",
        "    sys.exit(1)",
        "",
    ]
    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    logging.info(f"Test script generated: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="PyPTO Pro AICORE Error Offline Reproduction Tool")
    parser.add_argument("-p", type=str, required=True,
                        help="Original ASCEND_WORK_PATH or any directory inside it;"
                             " the earliest device-error print selects the input")
    parser.add_argument("-d", type=str, default=None,
                        help="Device whose dump is analyzed and replayed (default: the earliest erroring device)")
    parser.add_argument("-out", type=str, default=None,
                        help="Output directory (default: <work_dir>/aicore_error_debug)")
    parser.add_argument("-t", type=int, default=600, help="Timeout (seconds)")
    parser.add_argument("--op-timeout", type=int, default=None,
                        help="Override this reproduction process's device execution timeout in seconds")
    args = parser.parse_args()
    if args.op_timeout is not None and not 0 < args.op_timeout <= 0xFFFFFFFF:
        parser.error("--op-timeout must be in [1, 4294967295] seconds")
    return args


def _work_dir_from_dump_dir(dump_dir: str) -> str:
    """Find the original work root from an entry directory within its collected artifacts."""
    entry = Path(dump_dir).resolve()
    for candidate in (entry, *entry.parents):
        if (candidate / "extra-info" / "data-dump").is_dir():
            return str(candidate)
    raise ValueError(f"No original extra-info/data-dump directory found above {entry}")


def _map_original_pcs(original, call_kernel_so):
    """Keep original PC offsets and map them with the original A5 debug artifact when available."""
    locations = {}
    groups = original.get("pc_groups", {})
    can_map = groups and call_kernel_so and original.get("device_name", "").startswith("Ascend950")
    tools = _find_bisheng_tools() if can_map else None
    for start, current in groups:
        offset = int(current, 16) - int(start, 16)
        if offset >= 0 and int(start, 16) != 0:
            resolved = None
            if tools:
                try:
                    source = _resolve_pc_to_source_via_tools(
                        call_kernel_so, offset, tools, symbol=original.get("error_symbol", ""),
                        symbol_offset=original.get("error_symbol_offset", 0))
                    resolved = _dump_source_location(source[:2], Path(call_kernel_so).parent) if source else None
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    logging.warning("Original ErrorPC 0x%x mapping skipped: %s", offset, exc)
            locations[(start, current)] = (offset, resolved)
    return locations


def _scan_dump_directory(dump_root):
    """Collect this run's timestamp-suffixed CANN dump files."""
    root = Path(dump_root)
    if not root.is_dir():
        return []
    return [path for device in root.iterdir() if device.name.isdigit() and device.is_dir()
            for path in device.iterdir() if path.suffix[1:].isdigit() and path.is_file()]


def _first_erroring_device(devices, error_times):
    if len(devices) == 1:
        return next(iter(devices)), ""
    missing = sorted((device for device in devices if not error_times.get(device)), key=int)
    if missing:
        return None, f"plog has no AICore Error time for device {', '.join(missing)}"
    earliest = min(error_times[device] for device in devices)
    first = sorted((device for device in devices if error_times[device] == earliest), key=int)
    if len(first) > 1:
        return None, f"same AICore Error time for devices {', '.join(first)}"
    return first[0], ""


def _select_device_dump(device, error_time, paths, records):
    timed = [record for record in records if record["error_ts"] is not None]
    if timed:
        choices = {Path(record["path"]) for record in timed if record["error_ts"] == error_time}
    else:
        linked = {Path(record["path"]) for record in records}
        choices = linked if len(linked) == 1 else paths
    if not choices:
        raise ValueError(f"Missing dump for device {device}'s AICore Error")
    if len(choices) > 1:
        raise ValueError(f"Ambiguous dump for device {device}: {', '.join(str(path) for path in sorted(choices))}")
    return next(iter(choices))


def _select_replay_dump(logged, error_times, on_disk, requested_device):
    devices = error_times.keys() | {path.parent.name for path in on_disk} | {record["device"] for record in logged}
    if not devices:
        raise ValueError("No dump files or AICore Error records found in this work directory.")
    if requested_device is not None and requested_device not in devices:
        raise ValueError(f"No dump or AICore Error record found for device {requested_device}.")
    processes_by_device = {}
    for record in logged:
        pid = record.get("pid")
        if pid is not None:
            processes_by_device.setdefault(record["device"], set()).add(pid)
    repeated = sorted((device for device, pids in processes_by_device.items() if len(pids) > 1), key=int)
    if repeated:
        reason = f"multiple original dump processes for device {', '.join(repeated)}"
        if requested_device is None or requested_device in repeated:
            raise ValueError(f"Cannot select a dump: {reason}. Use an ASCEND_WORK_PATH from one original run.")
        first = None
    else:
        first, reason = _first_erroring_device(devices, error_times)
    if first is None and requested_device is None:
        raise ValueError(f"Cannot determine the first erroring device: {reason}. Use -d to select a device.")
    device = requested_device if requested_device is not None else first
    paths = {path for path in on_disk if path.parent.name == device}
    records = [record for record in logged if record["device"] == device]
    dump = _select_device_dump(device, error_times.get(device), paths, records)
    return dump, first if first is not None else f"undetermined ({reason})"


def _prepare_replay(dump_path):
    kernel_name = dump_path.name.split(".", 1)[0]
    dump_dir = dump_path.parent
    call_kernel_so = dump_dir / f"{kernel_name}_call_kernel.so"
    launch_meta_path = dump_dir / f"{kernel_name}_launch_args.json"
    required = (dump_path, call_kernel_so, dump_dir / "call_kernel.cpp", launch_meta_path)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError(f"Missing required replay files: {', '.join(missing)}")
    launch_meta = _load_launch_meta(launch_meta_path, kernel_name)
    _, tensors = _parse_dump_file(dump_path, launch_meta)
    if not tensors:
        raise ValueError(f"No tensors parsed from dump file {dump_path}")
    return kernel_name, tensors, str(call_kernel_so), launch_meta


def main():
    args = parse_args()

    input_dir = os.path.abspath(args.p)
    if not os.path.isdir(input_dir):
        logging.error(f"input directory not found: {input_dir}")
        sys.exit(1)
    try:
        work_dir = _work_dir_from_dump_dir(input_dir)
    except ValueError as exc:
        logging.error(str(exc))
        sys.exit(1)
    if args.out is None:
        args.out = os.path.join(work_dir, "aicore_error_debug")
    original_logs = parse_original_logs(_read_error_plogs(work_dir, 0, None))
    dump_root = os.path.join(work_dir, "extra-info", "data-dump")
    logged, error_times = collect_dump_records(original_logs, dump_root)
    try:
        requested_device = str(int(args.d)) if args.d is not None else None
    except ValueError:
        logging.error(f"Invalid -d value {args.d!r}: must be a device number.")
        sys.exit(1)
    try:
        dump_path, first_error_device = _select_replay_dump(
            logged, error_times, _scan_dump_directory(dump_root), requested_device)
    except (OSError, ValueError) as exc:
        logging.error(str(exc))
        sys.exit(1)

    dump_file = str(dump_path)
    device_id = int(dump_path.parent.name)
    script_path = os.path.join(args.out, "test_single_op.py")
    try:
        kernel_name, tensors, call_kernel_so, launch_meta = _prepare_replay(dump_path)
        os.makedirs(args.out, exist_ok=True)
        codegen_test_script(call_kernel_so, kernel_name, dump_file, tensors, device_id, script_path,
                            block_dim=launch_meta["block_dim"], launch_meta=launch_meta, work_dir=work_dir,
                            op_timeout=args.op_timeout)
    except (OSError, ValueError, TypeError, struct.error) as exc:
        logging.error(f"Cannot reproduce on device {device_id} from {dump_file}: {exc}")
        sys.exit(1)

    selection_info = format_selection_info(device_id, requested_device is not None)
    logging.info(selection_info.rstrip())
    logging.info(f"Reproduction device ID = {device_id}")
    report_path = os.path.join(args.out, "reproduction_report.txt")
    original = collect_original_failures(original_logs, [dump_file])[dump_file]
    replay_dir = Path(call_kernel_so).parent
    launch_target = f"{replay_dir / (kernel_name + '_launch_args.json')}；{script_path}"
    original_kernel = dump_path.name.split(".", 1)[0]
    original_so = str(dump_path.with_name(f"{original_kernel}_call_kernel.so"))
    try:
        original_pc_locations = _map_original_pcs(original, original_so)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        original_pc_locations = {}
        logging.warning(f"Original PC mapping skipped: {exc}")
    for offset, resolved in original_pc_locations.values():
        if resolved:
            logging.info("Original ErrorPC: 0x%x -> %s:%s", offset, resolved[0], resolved[1])
    original_evidence = original_error_evidence(original)
    original_advice = format_original_failure(original, original_evidence, original_pc_locations.values())
    repro_start = time.time()
    repro_env = os.environ.copy()
    repro_env["ASCEND_WORK_PATH"] = work_dir
    replay_command = [sys.executable, script_path]
    timed_out = False
    logging.info("========== Executing Single-Operator Test ==========")
    try:
        result = subprocess.run(replay_command, capture_output=True, text=True,
                                timeout=args.t, env=repro_env)
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        captured = [value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""
                    for value in (exc.stdout, exc.stderr)]
        result = subprocess.CompletedProcess(exc.cmd, 124, captured[0],
                                             captured[1] + f"\nTool wait timed out ({args.t}s)")
    except OSError as exc:
        result = subprocess.CompletedProcess(replay_command, 1, "", f"{type(exc).__name__}: {exc}")

    output = result.stdout or ""
    if result.stderr:
        output += "\n[stderr]\n" + result.stderr
    print(output)

    repro_pid = _reproduction_pid(output)
    replay_logs = list(_read_error_plogs(work_dir, repro_start, repro_pid)) if repro_pid is not None else []
    advice_output = output + "".join("\n" + text for _, text in replay_logs)
    replay = error_evidence(advice_output)
    passed = result.returncode == 0 and _REPLAY_PASS in output.splitlines()
    outcome = reproduction_outcome(replay, original_evidence, passed=passed)
    device_error_observed = outcome in ("reproduced", "reproduced_unverified", "code_mismatch")
    replay_pcs = _locate_error_pcs(call_kernel_so, work_dir, repro_start, repro_pid) \
        if outcome != "not_reproduced" else []
    advice = format_error_code_advice(replay, original_evidence, outcome, launch_target=launch_target)
    if device_error_observed or replay_pcs:
        logging.info("%s", _format_error_pc_records(replay_pcs, str(replay_dir)).rstrip())
        advice += format_replay_error_pcs(replay_pcs)
    elif outcome == "not_reproduced":
        advice += align_colon_lines(["复现 ErrorPC：本次单算子复现正常结束，未采到复现 ErrorPC。"])[0] + "\n"
    if outcome == "execution_failed":
        error_log = "\n".join(line for line in output.splitlines()
                              if not line.startswith("Reproduction PID:")).strip()
        advice += "\n复现运行错误日志：\n" + (error_log or "复现进程未输出错误信息。") + "\n"
    kernel_source = replay_dir / "kernel.cpp"
    source_target = str(kernel_source) if kernel_source.is_file() else f"复现核函数 {kernel_name} 的源码"
    timeout_config = re.search(r"^Reproduction device timeout: (\d+) s \(ACL\)$", output, re.MULTILINE)
    logging.info(f"Reproduction result: {outcome}")
    sc_info = ""
    sc_supplement, sc_records = "", []
    reproduced_timeout = outcome == "reproduced" and is_device_execution_timeout(replay)
    original_timeout = original_evidence is not None and is_device_execution_timeout(original_evidence)
    if original_timeout and outcome != "execution_failed":
        if timed_out:
            sc_supplement = format_singlecommit_supplement("未执行（首次复现进程已达到工具等待时限，无法进行对照）")
        else:
            sc = run_singlecommit_diagnosis(script_path, device_id, args.out, args.t)
            sc_logs, sc_evidence = [], None
            sc_pid = _reproduction_pid(sc["output"])
            if sc_pid is not None:
                sc_logs = list(_read_error_plogs(sc["sc_work"], sc["sc_start"], sc_pid))
                sc_evidence = error_evidence(sc["output"] + "".join("\n" + text for _, text in sc_logs))
            sc_timeout = sc_evidence is not None and is_device_execution_timeout(sc_evidence)
            if sc["reason"]:
                status = f"未完成（{sc['reason']}）" if sc["executed"] else f"未执行（{sc['reason']}）"
                sc_kind = "timeout" if sc["executed"] else "skipped"
            elif sc["passed"]:
                status = "单提交模式下以相同输入重新执行，算子正常执行完成"
                sc_kind = "passed"
            elif sc_timeout:
                status = "单提交模式下以相同输入重新执行，算子故障依旧复现" if reproduced_timeout \
                    else "单提交模式下以相同输入重新执行，算子未执行完成（设备执行超时）"
                sc_kind = "device_timeout"
            elif sc_evidence is not None and (sc_evidence.runtime_codes or sc_evidence.codes):
                codes = sc_evidence.runtime_codes or [str(code) for code in sc_evidence.codes]
                status = f"单提交模式下以相同输入重新执行，算子报其他设备异常（{', '.join(codes)}）"
                sc_kind = "device_error"
            else:
                status = "单提交模式下对照进程运行出错，未采到设备异常证据"
                sc_kind = "run_error"
            sc_supplement = format_singlecommit_supplement(
                status, report_name=_SINGLECOMMIT_REPORT, kind=sc_kind, sc_evidence=sc_evidence,
                reproduced_timeout=reproduced_timeout, outcome=outcome)
            sc_info = f"对照结果：{status}。\n"
            logging.info("%s", sc["log"].rstrip())
            if sc["executed"] and not sc["passed"]:
                sc_records = _locate_error_pcs(call_kernel_so, sc["sc_work"], sc["sc_start"],
                                               _reproduction_pid(sc["output"]))
                logging.info("%s", _format_error_pc_records(sc_records, str(replay_dir)).rstrip())
                sc_info += format_replay_error_pcs(sc_records, run="对照")
            if sc["log"]:
                sc_info += f"\n对照诊断日志：\n{sc['log'].rstrip()}\n"

    guidance = format_troubleshooting_guidance(
        replay, outcome, original=original_evidence, replay_output=advice_output, timed_out=timed_out,
        source_target=source_target, launch_target=launch_target,
        device_timeout_seconds=timeout_config.group(1) if timeout_config else None,
        replay_pcs=replay_pcs,
        replay_command=f"export ASCEND_WORK_PATH={shlex.quote(work_dir)}\n{shlex.join(replay_command)}",
        singlecommit_supplement=sc_supplement, singlecommit_pcs=sc_records,
    )

    basic_info = selection_info + format_basic_info(
        dump_path, kernel_name, first_error_device, device_id, call_kernel_so, tensors)
    replay_plog = format_plog_errors("复现", replay_plog_errors(replay_logs))
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(format_report((
            ("基本信息", basic_info),
            ("原始故障证据", original_advice),
            ("独立复现结果", advice + replay_plog),
            ("排查建议", guidance),
        )))
    logging.info(f"Report saved: {report_path}")

    if sc_info:
        sc_path = os.path.join(args.out, _SINGLECOMMIT_REPORT)
        with open(sc_path, "w", encoding="utf-8") as f:
            f.write(format_report((("Singlecommit 执行结果", sc_info),)))
        logging.info(f"Singlecommit report saved: {sc_path}")
    return 124 if timed_out else int(outcome == "execution_failed")


if __name__ == "__main__":
    sys.exit(main())
