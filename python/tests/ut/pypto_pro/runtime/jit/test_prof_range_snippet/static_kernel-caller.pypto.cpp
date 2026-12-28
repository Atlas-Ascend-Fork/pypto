// clang-format off
#include "pypto_launch.h"
#include "acl/acl_prof.h"
#include "pypto_profiler.h"
#include "kernel.cpp"
extern "C" int64_t call_kernel(uint32_t blockDim, void* stream, uint64_t* packedArgs)
{
    const int64_t launchDim = pypto::ResolveLaunchBlockDim<0, 1>(blockDim, stream);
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
        {0, 2, 0, 2, {64, 64, 0, 0, 0, 0, 0, 0}},
        {1, 2, 0, 2, {64, 64, 0, 0, 0, 0, 0, 0}},
        };
        aclprofTensorInfo pyptoProfInfo{};
        pyptoProfInfo.opNameId = aclprofStr2Id("static_kernel");
        pyptoProfInfo.opTypeId = aclprofStr2Id("PyPTO");
        pyptoProfInfo.resv = 0;
        pyptoProfInfo.tensorNum = 2;
        pyptoProfInfo.kernelType = 2;
        pyptoProfInfo.blockNums = blockDim;
        pyptoProfInfo.stream = stream;
        pyptoProfInfo.tensors = pyptoProfTensors;
        const uint64_t pyptoProfBegin = pypto::BeginCaptureTensorReport(pyptoProfOn);
    aclrtFuncHandle pyptoFunction{};
    aclError pyptoLaunchStatus = aclrtGetFuncBySymbol(
        reinterpret_cast<const void*>(&::static_kernel), &pyptoFunction);
    if (pyptoLaunchStatus != ACL_SUCCESS) {
        return pypto::EncodeLaunchError(pypto::LaunchError::FunctionLookup, pyptoLaunchStatus);
    }
    pyptoLaunchStatus = aclrtLaunchKernelWithHostArgs(
        pyptoFunction, blockDim, stream, nullptr, packedArgs, 2 * sizeof(uint64_t), nullptr, 0);
    if (pyptoLaunchStatus != ACL_SUCCESS) {
        return pypto::EncodeLaunchError(pypto::LaunchError::KernelLaunch, pyptoLaunchStatus);
    }
        pypto::ReportCaptureTensorInfo(pyptoProfInfo, pyptoProfBegin, pyptoCaptureOn);
        } else {
        aclrtFuncHandle pyptoFunction{};
    aclError pyptoLaunchStatus = aclrtGetFuncBySymbol(
        reinterpret_cast<const void*>(&::static_kernel), &pyptoFunction);
    if (pyptoLaunchStatus != ACL_SUCCESS) {
        return pypto::EncodeLaunchError(pypto::LaunchError::FunctionLookup, pyptoLaunchStatus);
    }
    pyptoLaunchStatus = aclrtLaunchKernelWithHostArgs(
        pyptoFunction, blockDim, stream, nullptr, packedArgs, 2 * sizeof(uint64_t), nullptr, 0);
    if (pyptoLaunchStatus != ACL_SUCCESS) {
        return pypto::EncodeLaunchError(pypto::LaunchError::KernelLaunch, pyptoLaunchStatus);
    }
        }
    }
    return launchDim;
}
