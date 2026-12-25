# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check generated HostArgs submission and device-side scalar decoding without an NPU."""

import ctypes
import importlib
import shutil
import struct
import subprocess
from types import SimpleNamespace

from pypto_pro.runtime.platform import NpuArch
import pytest

jit = importlib.import_module("pypto_pro.runtime.jit")

SCALARS = [
    ("bool", ctypes.c_bool),
    ("int8_t", ctypes.c_int8),
    ("uint8_t", ctypes.c_uint8),
    ("int16_t", ctypes.c_int16),
    ("uint16_t", ctypes.c_uint16),
    ("int32_t", ctypes.c_int32),
    ("uint32_t", ctypes.c_uint32),
    ("float", ctypes.c_float),
    ("int64_t", ctypes.c_int64),
    ("uint64_t", ctypes.c_uint64),
]


@pytest.fixture(scope="module")
def native_scalar_launcher(tmp_path_factory):
    # Use the same compiler as the ASC launcher, including its C++17 bit-cast builtin.
    compiler = shutil.which("bisheng")
    if compiler is None:
        pytest.skip("bisheng is required to compile the scalar launch adapters")
    root = tmp_path_factory.mktemp("scalar_launch_abi")
    (root / "pypto_launch.h").write_text("""#pragma once
#include <cassert>
#include <cstddef>
#include <cstdint>
namespace pypto {
template<int, int> int64_t ResolveLaunchBlockDim(uint32_t n, void*) { return n; }
enum class LaunchError { FunctionLookup, KernelLaunch };
inline int64_t EncodeLaunchError(LaunchError, int code) { return -code; }
}
using aclError = int;
using aclrtFuncHandle = const void*;
constexpr aclError ACL_SUCCESS = 0;
inline aclError aclrtGetFuncBySymbol(const void* symbol, aclrtFuncHandle* function)
{
    *function = symbol;
    return ACL_SUCCESS;
}
aclError aclrtLaunchKernelWithHostArgs(aclrtFuncHandle, uint32_t, void*, const void*,
                                     const void*, size_t, const void*, uint32_t);
""")
    params = [(typ, f"v{i}", False) for i, (typ, _) in enumerate(SCALARS)]
    # Exercise a pointer between narrow scalars and trailing dimensions.
    # Neither may shift when a preceding scalar is widened.
    params.insert(1, ("uint64_t", "out", True))
    params.extend([("int64_t", "rows", False), ("int64_t", "cols", False)])
    signature = ", ".join(f"{typ}{'*' if ptr else ''} {name}" for typ, name, ptr in params)
    stores = "\n".join(
        f"    std::memcpy(&out[{i}], &v{i}, sizeof(v{i}));" for i in range(len(SCALARS))
    )
    (root / "kernel.cpp").write_text(f"""#include <cstring>
#define __global__
#define __vector__
#define __gm__
static void probe_impl({signature})
{{
{stores}
    out[10] = rows;
    out[11] = cols;
}}
""")
    target = jit.get_jit_compile_config().resolve_kernel_target(NpuArch.DAV_3510, has_cube=False, has_vector=True)
    check_launch_slots = """template<class... Args> void CheckLaunchSlots(Args... args)
{
    static_assert(((sizeof(Args) == 8) && ...), "Every physical launch slot must occupy eight bytes");
    probe(args...);
}
"""
    specs = [SimpleNamespace(kind=jit.ParamKind.PTR if ptr else jit.ParamKind.SCALAR)
             for _, _, ptr in params[:-2]]
    caller = jit._generate_caller_cpp(
        params, "kernel.cpp", "probe", target=target, prof_param_specs=specs,
        global_entry=jit._make_global_entry("probe", params, target=target),
    )
    # Stub the device submission only: read each physical slot as the device would.
    decoded = ", ".join(
        f"reinterpret_cast<{typ}*>(words[{i}])" if ptr else
        f"static_cast<{jit._scalar_launch_abi(typ, name)[0]}>(words[{i}])"
        for i, (typ, name, ptr) in enumerate(params)
    )
    caller += check_launch_slots + f"""
aclError aclrtLaunchKernelWithHostArgs(aclrtFuncHandle function, uint32_t, void*, const void*,
                                     const void* packet, size_t size, const void*, uint32_t)
{{
    assert(function == reinterpret_cast<const void*>(&probe));
    assert(size == {len(params)} * sizeof(uint64_t));
    const auto* words = static_cast<const uint64_t*>(packet);
    CheckLaunchSlots({decoded});
    return ACL_SUCCESS;
}}
"""
    source = root / "caller.cpp"
    source.write_text(caller)
    library = root / "caller.so"
    result = subprocess.run(
        [compiler, "-x", "c++", "-std=c++17", "-O2", "-shared", "-fPIC", f"-I{root}",
         str(source), "-o", str(library)], capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    lib = ctypes.CDLL(str(library))
    lib.call_kernel.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.call_kernel.restype = ctypes.c_int64
    return lib


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("float_bits", [0x00000000, 0x80000000, 0x3FA00000, 0x7F800000, 0xFF800000, 0x7FC12345])
def test_scalar_launch_round_trip(native_scalar_launcher, upper, float_bits):
    values = []
    for typ, ctype in SCALARS:
        bits = ctypes.sizeof(ctype) * 8
        if typ == "float":
            value = struct.unpack("f", struct.pack("I", float_bits))[0]
        elif typ == "bool":
            value = upper
        elif typ.startswith("uint"):
            value = (1 << bits) - 1 if upper else 0
        else:
            value = (1 << (bits - 1)) - 1 if upper else -(1 << (bits - 1))
        values.append(value)
    # Compare bytes, including signed zero/NaN payloads and the full uint64 range.
    expected = [int.from_bytes(bytes(ctype(value)), "little") for (_, ctype), value in zip(SCALARS, values)]
    out = (ctypes.c_uint64 * 12)()
    packed = [int(value) if typ != "float" else float_bits for (typ, _), value in zip(SCALARS, values)]
    packed.insert(1, ctypes.addressof(out))
    words = (ctypes.c_uint64 * (len(packed) + 2))(*packed, 65, 96)
    assert native_scalar_launcher.call_kernel(1, None, words) == 1
    assert list(out) == [*expected, 65, 96]
