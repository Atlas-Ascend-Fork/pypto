// clang-format off
#include "pypto_launch.h"
#include "acl/acl_prof.h"
#include "pypto_profiler.h"
#include "kernel.cpp"
extern "C" __global__ __mix__(1, 2) void kernel(__gm__ float* src_0, __gm__ float* out_0, __gm__ int64_t* cube_0)
{
    ::kernel_impl(src_0, out_0, cube_0);
}
extern "C" int64_t call_kernel(uint32_t blockDim, void* stream, uint64_t* packedArgs)
{
    const int64_t launchDim = pypto::ResolveLaunchBlockDim<1, 2>(blockDim, stream);
    if (launchDim < 0) {
        return launchDim;
    }
    blockDim = static_cast<uint32_t>(launchDim);
    {
        // Collection and graph metadata caching independently need tensors.
        const bool pyptoProfOn = pypto::GetProfStatus();
        aclrtStreamAttrValue pyptoCaptureAttr{};
        const bool pyptoCaptureOn =
            aclrtGetStreamAttribute(stream, ACL_STREAM_ATTR_CACHE_OP_INFO, &pyptoCaptureAttr) == ACL_SUCCESS &&
            pyptoCaptureAttr.cacheOpInfoSwitch;
        if (pyptoProfOn || pyptoCaptureOn) {
        aclprofTensor pyptoProfTensors[] = {
        {0, 2, 0, 2, {216, 256, 0, 0, 0, 0, 0, 0}},
        {0, 2, 0, 2, {216, 256, 0, 0, 0, 0, 0, 0}},
        {0, 2, 9, 1, {32, 0, 0, 0, 0, 0, 0, 0}},
        };
        aclprofTensorInfo pyptoProfInfo{};
        pyptoProfInfo.opNameId = aclprofStr2Id("kernel");
        pyptoProfInfo.opTypeId = aclprofStr2Id("PyPTO");
        pyptoProfInfo.resv = 0;
        pyptoProfInfo.tensorNum = 3;
        pyptoProfInfo.kernelType = 4;
        pyptoProfInfo.blockNums = (blockDim & 0xffffU) | (2U << 16);
        pyptoProfInfo.stream = stream;
        pyptoProfInfo.tensors = pyptoProfTensors;
        const uint64_t pyptoProfBegin = pypto::BeginCaptureTensorReport(pyptoProfOn);
    aclrtFuncHandle pyptoFunction{};
    aclError pyptoLaunchStatus = aclrtGetFuncBySymbol(
        reinterpret_cast<const void*>(&::kernel), &pyptoFunction);
    if (pyptoLaunchStatus != ACL_SUCCESS) {
        return pypto::EncodeLaunchError(pypto::LaunchError::FunctionLookup, pyptoLaunchStatus);
    }
    aclrtLaunchKernelAttr pyptoLaunchAttr{};
    pyptoLaunchAttr.id = ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE;
    pyptoLaunchAttr.value.dynUBufSize = 212992;
    aclrtLaunchKernelCfg pyptoLaunchConfig{&pyptoLaunchAttr, 1};
    pyptoLaunchStatus = aclrtLaunchKernelWithHostArgs(
        pyptoFunction, blockDim, stream, &pyptoLaunchConfig, packedArgs, 3 * sizeof(uint64_t), nullptr, 0);
    if (pyptoLaunchStatus != ACL_SUCCESS) {
        return pypto::EncodeLaunchError(pypto::LaunchError::KernelLaunch, pyptoLaunchStatus);
    }
        pypto::ReportCaptureTensorInfo(pyptoProfInfo, pyptoProfBegin, pyptoCaptureOn);
        } else {
        aclrtFuncHandle pyptoFunction{};
    aclError pyptoLaunchStatus = aclrtGetFuncBySymbol(
        reinterpret_cast<const void*>(&::kernel), &pyptoFunction);
    if (pyptoLaunchStatus != ACL_SUCCESS) {
        return pypto::EncodeLaunchError(pypto::LaunchError::FunctionLookup, pyptoLaunchStatus);
    }
    aclrtLaunchKernelAttr pyptoLaunchAttr{};
    pyptoLaunchAttr.id = ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE;
    pyptoLaunchAttr.value.dynUBufSize = 212992;
    aclrtLaunchKernelCfg pyptoLaunchConfig{&pyptoLaunchAttr, 1};
    pyptoLaunchStatus = aclrtLaunchKernelWithHostArgs(
        pyptoFunction, blockDim, stream, &pyptoLaunchConfig, packedArgs, 3 * sizeof(uint64_t), nullptr, 0);
    if (pyptoLaunchStatus != ACL_SUCCESS) {
        return pypto::EncodeLaunchError(pypto::LaunchError::KernelLaunch, pyptoLaunchStatus);
    }
        }
    }
    return launchDim;
}
