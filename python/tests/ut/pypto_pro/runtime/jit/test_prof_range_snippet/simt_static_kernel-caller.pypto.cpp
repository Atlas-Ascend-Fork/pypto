// clang-format off
#include "acl/acl_prof.h"
#include "pypto_profiler.h"
#include "kernel.cpp"
extern "C" int64_t call_kernel(uint32_t gridX, uint32_t gridY, uint32_t gridZ, uint32_t threadBlockX, uint32_t threadBlockY, uint32_t threadBlockZ, void* stream, uint8_t* a_0, uint8_t* out_0)
{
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
        pyptoProfInfo.opNameId = aclprofStr2Id("simt_static_kernel");
        pyptoProfInfo.opTypeId = aclprofStr2Id("PyPTO");
        pyptoProfInfo.resv = 0;
        pyptoProfInfo.tensorNum = 2;
        pyptoProfInfo.kernelType = 2;
        pyptoProfInfo.blockNums = gridX * gridY * gridZ;
        pyptoProfInfo.stream = stream;
        pyptoProfInfo.tensors = pyptoProfTensors;
        const uint64_t pyptoProfBegin = pypto::BeginCaptureTensorReport(pyptoProfOn);
    ::simt_static_kernel<<<dim3(gridX, gridY, gridZ), dim3(threadBlockX, threadBlockY, threadBlockZ), 0, stream>>>((float *)a_0, (float *)out_0);
        pypto::ReportCaptureTensorInfo(pyptoProfInfo, pyptoProfBegin, pyptoCaptureOn);
        } else {
        ::simt_static_kernel<<<dim3(gridX, gridY, gridZ), dim3(threadBlockX, threadBlockY, threadBlockZ), 0, stream>>>((float *)a_0, (float *)out_0);
        }
    }
    return 0;
}
