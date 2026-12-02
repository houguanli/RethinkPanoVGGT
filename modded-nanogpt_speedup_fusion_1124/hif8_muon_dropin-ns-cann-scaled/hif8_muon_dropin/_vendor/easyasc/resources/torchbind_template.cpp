#include "torch/extension.h" 
#include "torch_npu/csrc/core/npu/NPUStream.h" 
#include "acl/acl.h" 
#include "aclnn_test_xxx.h" 

#define CHECK_RET(x) \
    do { \
        auto __ret = x; \
        if (__ret != ACL_SUCCESS) { \
            std::cerr << __FILE__ << ":" << __LINE__ << " Error:" << __ret << std::endl; \
        } \
    } while (0); 

// One workspace per process, grown on demand. Allocating and freeing it around
// every call cost tens of microseconds of host time, and the free raced the kernel
// it belonged to: aclnn launches asynchronously, so aclrtFree returned the buffer
// while the kernel could still be reading it.
static void* easyasc_aclnn_workspace(uint64_t bytes) {
    static void* buf = nullptr;
    static uint64_t cap = 0;
    if (bytes == 0) return nullptr;
    if (bytes > cap) {
        if (buf != nullptr) { CHECK_RET(aclrtFree(buf)); buf = nullptr; cap = 0; }
        CHECK_RET(aclrtMalloc(&buf, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        cap = bytes;
    }
    return buf;
}

#define PREPARE_OP() uint64_t workspaceSize = 0; aclOpExecutor* executor = nullptr; void* workspaceAddr = nullptr; 
#define EXECOP(opname, stream, ...) \
    CHECK_RET(opname##GetWorkspaceSize(__VA_ARGS__, &workspaceSize, &executor)); \
    workspaceAddr = easyasc_aclnn_workspace(workspaceSize); \
    CHECK_RET(opname(workspaceAddr, workspaceSize, executor, stream)); \
    CHECK_RET(aclDestroyAclOpExecutor(executor));


aclTensor* toAclTensor(at::Tensor x, aclDataType aclT){ 
    std::vector<int64_t> shape = x.sizes().vec(); 
    std::vector<int64_t> strides = x.strides().vec(); 
    return aclCreateTensor(shape.data(), shape.size(), aclT, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), (void*)(x.storage().data())); 
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { 
    m.def("test_xxx", &test_xxx, "test_xxx"); 
}
