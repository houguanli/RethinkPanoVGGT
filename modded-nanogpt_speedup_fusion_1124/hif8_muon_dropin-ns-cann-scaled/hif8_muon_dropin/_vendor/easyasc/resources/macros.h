#pragma once 
#include <cassert>

#define CHECK_RET(x)                                                                        \
    do {                                                                                    \
        auto __ret = x;                                                                 \
        if (__ret != ACL_SUCCESS) {                                                      \
            std::cerr << __FILE__ << ":" << __LINE__ << " Error:" << __ret << std::endl; \
        }                                                                                   \
    } while (0);


#define PREPARE_OP() \
    uint64_t workspaceSize = 0; \
    uint64_t workspaceCapacity = 0; \
    aclOpExecutor* executor = nullptr; \
    void* workspaceAddr = nullptr; 


#define ENSURE_OP_WORKSPACE(stream) \
    do { \
        if (workspaceSize > workspaceCapacity) { \
            CHECK_RET(aclrtSynchronizeStream(stream)); \
            if (workspaceAddr != nullptr) { \
                CHECK_RET(aclrtFree(workspaceAddr)); \
                workspaceAddr = nullptr; \
            } \
            workspaceCapacity = 0; \
            if (workspaceSize > 0) { \
                CHECK_RET(aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST)); \
                workspaceCapacity = workspaceSize; \
            } \
        } \
    } while (0);


#define EXECOP(opname, stream, ...) \
    do { \
        CHECK_RET(opname##GetWorkspaceSize(__VA_ARGS__, &workspaceSize, &executor)); \
        ENSURE_OP_WORKSPACE(stream); \
        CHECK_RET(opname(workspaceSize > 0 ? workspaceAddr : nullptr, workspaceSize, executor, stream)); \
        if (executor != nullptr) { \
            CHECK_RET(aclDestroyAclOpExecutor(executor)); \
            executor = nullptr; \
        } \
    } while (0);


#define RELEASE_OP_WORKSPACE(stream) \
    do { \
        CHECK_RET(aclrtSynchronizeStream(stream)); \
        if (workspaceAddr != nullptr) { \
            CHECK_RET(aclrtFree(workspaceAddr)); \
            workspaceAddr = nullptr; \
        } \
        workspaceCapacity = 0; \
    } while (0);


#define INT4 int8_t, aclDataType::ACL_INT4
#define INT8 int8_t, aclDataType::ACL_INT8
#define INT16 int16_t, aclDataType::ACL_INT16
#define INT32 int32_t, aclDataType::ACL_INT32
#define INT64 int64_t, aclDataType::ACL_INT64
#define BF16 int16_t, aclDataType::ACL_BF16
#define FP16 int16_t, aclDataType::ACL_FLOAT16
#define FP32 float, aclDataType::ACL_FLOAT
#define BOOL char, aclDataType::ACL_BOOL
#define HIF8 uint8_t, aclDataType::ACL_HIFLOAT8
#define UINT8 uint8_t, aclDataType::ACL_UINT8
#define UINT16 uint16_t, aclDataType::ACL_UINT16
#define UINT32 uint32_t, aclDataType::ACL_UINT32
#define UINT64 uint64_t, aclDataType::ACL_UINT64
#define E5M2 uint64_t, aclDataType::ACL_FLOAT8_E5M2
#define E4M3 uint64_t, aclDataType::ACL_FLOAT8_E4M3FN
#define COMPLEX32 uint32_t, aclDataType::ACL_COMPLEX32
#define COMPLEX64 uint64_t, aclDataType::ACL_COMPLEX64

#define assertm(exp, msg) assert(((void)msg, exp))

#define PROFILE_ALL ACL_PROF_ACL_API|ACL_PROF_TASK_TIME|ACL_PROF_AICORE_METRICS|ACL_PROF_HCCL_TRACE
