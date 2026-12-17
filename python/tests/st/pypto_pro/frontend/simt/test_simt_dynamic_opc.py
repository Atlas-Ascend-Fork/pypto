# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile and launch a single-Vector SIMD kernel with a SIMT VF for two tiling keys."""

import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pypto_pro.language as pl
from pypto_pro.runtime.tilingkey import TilingKeyField
import pytest


class ProbeKey:
    Kind = TilingKeyField(bits=1, values=[0, 1])


@dataclass
class ProbeTiling:
    offset: int


@pl.vector_function(mode="simt", max_threads=32)
def _vf(data, work, offset):
    i = pl.simt.linear_thread_idx()
    data[0, i] = data[0, i] + work[0, i] + pl.simt.cast(offset, pl.DT_INT32)


@pl.jit(tiling_key=ProbeKey, auto_mutex=True, enable_debug_print=False)
def simt_opc_probe(
    src: pl.Ptr[pl.DT_INT32],
    dst: pl.Ptr[pl.DT_INT32],
    workspace: pl.Ptr[pl.DT_INT32],
    tiling: ProbeTiling,
):
    src_view = pl.make_tensor(src, shape=[1, 32], stride=[32, 1])
    dst_view = pl.make_tensor(dst, shape=[1, 32], stride=[32, 1])
    work = pl.make_tensor(workspace, shape=[1, 32], stride=[32, 1])
    address = 0 if Kind == 0 else 8 * 1024  # noqa: F821
    tile_type = pl.TileType(shape=[1, 32], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec)
    data = pl.make_tile_group(type=tile_type, addrs=address, mutex_ids=[0])
    with pl.section_vector():
        pl.load(data.current(), src_view, [0, 0])
        _vf[32](data.current(), work, tiling.offset + Kind * 10)  # noqa: F821
        pl.store(dst_view, data.current(), [0, 0])


def _compile_opc(arch, soc):
    from asc_op_compile_base.asc_op_compiler import OpInfo
    from asc_op_compile_base.common.buildcfg import build_config
    from asc_op_compile_base.common.context.op_context import OpContext
    from asc_op_compile_base.common.context.op_info import OpInfo as ContextOpInfo
    from asc_op_compile_base.common.platform import get_soc_spec, set_current_compile_soc_info
    from pypto_pro.runtime.opc.pypto_compile import prepare_binary_headers, pypto_compile_op

    set_current_compile_soc_info(soc)
    assert get_soc_spec("SHORT_SOC_VERSION") != "unknown", f"CANN OPC has no platform data for {soc}"
    source = Path(__file__).resolve()
    header_dir = Path(prepare_binary_headers(str(source), arch))
    shutil.copyfile(header_dir / "ProbeKey_tilingkey.h", source.with_name("ProbeKey_tilingkey.h"))

    desc = dict(shape=[-1, -1], ori_shape=[-1, -1], dtype="int32", format="ND", ori_format="ND", param_type="required")
    src = dict(desc, name="src", param_name="src")
    dst = dict(desc, name="dst", param_name="dst")
    context_info = ContextOpInfo("simt_opc_probe", "ProbeSimtOpc")
    context_info.inputs = [src]
    context_info.outputs = [dst]
    context_info.attrs = []
    op_info = OpInfo(
        kernel_name="simt_opc_probe", op_type="ProbeSimtOpc", inputs=[src], outputs=[dst], attrs=[],
        impl_mode="", origin_inputs=[src], origin_outputs=[dst], param_type_dynamic=True, mc2_ctx=[],
        param_type_list=["required", "required"], init_value_list=[None, None], output_shape_depend_on_compute=[],
    )
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    tikcpp = cann / "compiler" / "tikcpp"
    include_dirs = (
        tikcpp, tikcpp / "tikcfw", tikcpp / "tikcfw" / "impl", tikcpp / "tikcfw" / "interface",
        cann / "include", cann / "asc" / "include", cann / "pkg_inc" / "op_common",
    )
    options = ["-x", "cce", *(f"-I{directory}" for directory in include_dirs)]
    with build_config(kernel_meta_parent_dir=str(source.parent)), OpContext("dynamic") as context:
        context.add_op_info(context_info)
        pypto_compile_op(str(source), "simt_opc_probe", op_info, options, arch=arch)


# The host supplies the same launch attributes that a dynamic operator's tiling would set.
_LAUNCHER = r"""
#include <acl/acl_rt.h>
#include <cstdio>

extern "C" aclError launch_probe(const char* path, uint64_t key, uint32_t ub, aclrtStream stream, void** args)
{
    aclrtBinHandle binary = nullptr;
    aclError error = aclrtBinaryLoadFromFile(path, nullptr, &binary);
    if (error != ACL_SUCCESS) {
        std::fprintf(stderr, "aclrtBinaryLoadFromFile failed: %d\n", error);
        return error;
    }

    aclrtFuncHandle function = nullptr;
    error = aclrtBinaryGetFunctionByEntry(binary, key, &function);
    if (error == ACL_SUCCESS) {
        aclrtLaunchKernelAttr attr{};
        attr.id = ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE;
        attr.value.dynUBufSize = ub;
        aclrtLaunchKernelCfg config{&attr, 1};
        error = aclrtLaunchKernelWithHostArgs(function, 1, stream, &config, args, 4 * sizeof(void*), nullptr, 0);
        if (error == ACL_SUCCESS) {
            error = aclrtSynchronizeStream(stream);
        }
    } else {
        std::fprintf(stderr, "aclrtBinaryGetFunctionByEntry failed for key %llu: %d\n",
                     static_cast<unsigned long long>(key), error);
    }
    const aclError unloadError = aclrtBinaryUnLoad(binary);
    return error == ACL_SUCCESS ? unloadError : error;
}
"""


@pytest.mark.soc("950", "960")
@pytest.mark.skip_jit_discovery("runs OPC and loads a device binary directly")
def test_simt_dynamic_opc_two_keys(tmp_path, record_property):
    from pypto_pro.runtime.platform import get_platform_info
    import torch
    import torch_npu  # noqa: F401

    device = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    torch.npu.set_device(device)
    arch = str(get_platform_info(force_refresh=True).arch)
    soc = torch.npu.get_device_name(device)
    cann = Path(os.environ["ASCEND_HOME_PATH"])

    source = tmp_path / "probe.py"
    shutil.copyfile(__file__, source)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (env.get("PYTHONPATH"), str(cann / "python/site-packages"))))
    subprocess.run([sys.executable, str(source), arch, soc], cwd=tmp_path, env=env, check=True, timeout=240)

    meta_dir = tmp_path / "kernel_meta"
    metadata = json.loads((meta_dir / "simt_opc_probe.json").read_text())
    binary = meta_dir / (metadata["binFileName"] + metadata["binFileSuffix"])
    assert hashlib.sha256(binary.read_bytes()).hexdigest() == metadata["sha256"]
    assert metadata["coreType"] == "VectorCore"
    assert metadata["opParaSize"] == 8
    assert metadata["workspace"]["num"] == 1
    entries = {entry["kernelName"] for entry in metadata["kernelList"]}
    assert entries == {"simt_opc_probe_0", "simt_opc_probe_1"}

    launcher_cpp = tmp_path / "launch.cpp"
    launcher_cpp.write_text(_LAUNCHER)
    launcher_lib = tmp_path / "launch.so"
    subprocess.run(
        [
            "g++", "-shared", "-fPIC", str(launcher_cpp), f"-I{cann / 'include'}", f"-L{cann / 'lib64'}",
            "-lascendcl", f"-Wl,-rpath,{cann / 'lib64'}", "-o", str(launcher_lib),
        ],
        check=True, timeout=60,
    )
    launch = ctypes.CDLL(str(launcher_lib)).launch_probe
    launch.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
    ]
    launch.restype = ctypes.c_int

    npu = f"npu:{device}"
    src = torch.arange(32, dtype=torch.int32, device=npu)
    dst = torch.empty_like(src)
    workspace = torch.arange(32, dtype=torch.int32, device=npu) * 2
    bias = 7
    tiling = torch.zeros(4, dtype=torch.int64, device=npu)
    tiling[0] = bias
    args = (ctypes.c_void_p * 4)(*(arg.data_ptr() for arg in (src, dst, workspace, tiling)))
    stream = torch.npu.current_stream().npu_stream
    for key, ub in ((0, 0), (1, 128)):
        dst.fill_(-1)
        # The direct runtime call bypasses PyTorch's task queue.
        torch.npu.synchronize()
        error = launch(os.fsencode(binary), key, ub, stream, args)
        assert error == 0, f"Launch of tiling key {key} with {ub} dynamic UB bytes failed with error {error}"
        torch.testing.assert_close(dst.cpu(), torch.arange(32, dtype=torch.int32) * 3 + bias + key * 10, rtol=0, atol=0)

    record_property("opc", json.dumps({"binary_sha256": metadata["sha256"], "dynamic_ub_by_key": {"0": 0, "1": 128}}))


if __name__ == "__main__":
    _compile_opc(*sys.argv[1:])
