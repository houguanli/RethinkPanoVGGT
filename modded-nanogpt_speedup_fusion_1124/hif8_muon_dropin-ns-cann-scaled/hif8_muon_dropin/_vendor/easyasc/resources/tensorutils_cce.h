// EasyASC CCE target support header (a5 / dav-c310 only).
//
// Bare-CCE counterpart of tensorutils.h: same names, same call shapes, but the
// implementations sit directly on compiler intrinsics and address-space
// pointers -- no kernel_operator.h, no TPipe, no runtime event allocation.
// The semantic contract for every shim is tensorutils.h as specified in
// agent/references/cce-target/internals.md; deviations are commented at the
// definition.
//
// Compile-unit model (verified on-board, batch 0): the ccec/bisheng flow
// predefines __DAV_VEC__ / __DAV_C310_VEC__ in the dav-c310-vec unit and
// __DAV_CUBE__ / __DAV_C310_CUBE__ in the dav-c310-cube unit, plus
// __NPU_ARCH__=3510 and __CCE_AICORE__=310 in both. Vector-only intrinsics
// (UB copies, PIPE_V flags) are compile errors in the cube unit, so all vec
// code paths must be discarded at compile time via `if ASCEND_IS_AIV`
// (a constexpr-if) inside inline functions that the cube unit never odr-uses.
#pragma once

#include <stdint.h>

// Resolve shared CANN definitions before the compatibility blocks below.
// A late kernel_common.h include redefines the entry metadata, core constants,
// and workspace size that a plain/SIMT CCE unit has already supplied locally.
#if defined(__has_include) && __has_include("basic_api/kernel_common.h")
#include "basic_api/kernel_common.h"
#define EASYASC_CCE_HAS_KERNEL_COMMON
#endif

// Device-side guard only: ascendc_library also feeds the kernel source through
// a HOST bisheng unit (launcher-stub generation) that carries no
// -D__DAV_C310__ but still parses everything in CCE language mode, so the
// arch check must not fire there. __CCE_AICORE__ is predefined in the device
// units only (== 310 on this flow, board-verified in batch 0).
#if defined(__CCE_AICORE__) && !defined(__DAV_C310__)
#error "tensorutils_cce.h supports only the a5/dav-c310 compile flow (-D__DAV_C310__)"
#endif

// ---------------------------------------------------------------------------
// Micro (@vf) kernels (batch 6). The MicroAPI surface is CANN's AscendC::Reg
// namespace, and its reg_compute interface headers are pure __simd_callee__
// wrappers over the VF intrinsics -- no TPipe, no events, no framework
// runtime -- so a micro-carrying kernel includes them directly instead of
// this header reproducing ~7500 lines of dtype dispatch (B64 carry chains,
// complex two-register splits, ...). The emitter defines
// __CCE_MICRO_KERNEL__ at the top of every generated file of such a kernel;
// the CANN side is included FIRST, and each compatibility block below yields
// to the corresponding CANN include guard, so the two never double-define.
// Board-verified: a bare -x cce dav-c310 unit compiles the reg_compute
// interface set under the ascendc_library include paths (which already carry
// .../asc and -std=c++17).
#if defined(__CCE_MICRO_KERNEL__)
#include "reg_compute/kernel_reg_compute_intf.h"
namespace MicroAPI = AscendC::Reg;
// The AscendC build sees these at top level (kernel_operator.h re-exports);
// the micro emission spells them bare (CMPMODE::GT, RoundMode::..., DivAlgo::...).
using AscendC::CMPMODE;
using AscendC::DivAlgo;
using AscendC::RoundMode;
#endif

// ---------------------------------------------------------------------------
// Entry-point compatibility: macros and structs that kernel_operator.h used to
// provide and that the generated entry .cpp plus the cmake auto_gen wrapper
// reference. Definitions are copied verbatim from CANN 9.2
// asc/impl/basic_api/utils/kernel_utils_macros.h (guards kept so a future mix
// with AscendC headers does not double-define).
// ---------------------------------------------------------------------------

#ifndef GM_ADDR
#define GM_ADDR __gm__ uint8_t*
#endif

// The whole entry-compat block yields to CANN's kernel_utils_macros.h when a
// micro kernel pulled it in above (same definitions, CANN's copy wins).
#ifndef ASCENDC_MODULE_UTILS_MACROS_H

#ifndef __PLUGIN__KERNEL_META_TYPE_ENUME_DEFINED__
#define __PLUGIN__KERNEL_META_TYPE_ENUME_DEFINED__
enum KernelMetaType : uint8_t {
    KERNEL_TYPE_AIV_ONLY,
    KERNEL_TYPE_AIC_ONLY,
    KERNEL_TYPE_MIX_AIV_1_0,
    KERNEL_TYPE_MIX_AIC_1_0,
    KERNEL_TYPE_MIX_AIC_1_1,
    KERNEL_TYPE_MIX_AIC_1_2,
    KERNEL_TYPE_AICORE,
    KERNEL_TYPE_VECTORCORE,
    KERNEL_TYPE_MIX_AICORE,
    KERNEL_TYPE_MIX_VECTOR_CORE,
    KERNEL_TYPE_MAX,
};
#endif

// Expands to nothing in a normal device compile; during bisheng's pre-compile
// feature scan it must define a variable the scanner reads to pick the
// packaging (aiv-only / aic-only / mix).
#ifndef ENABLE_FEATURE_FOR_COMPILE
#ifdef __CHECK_FEATURE_AT_PRECOMPILE
#define ENABLE_FEATURE_FOR_COMPILE(f, val) auto __enable_feature_for_compile_##f = val
#else
#define ENABLE_FEATURE_FOR_COMPILE(f, val)
#endif
#endif
#ifndef KERNEL_TASK_TYPE_DEFAULT
#define KERNEL_TASK_TYPE_DEFAULT(value) ENABLE_FEATURE_FOR_COMPILE(default, value)
#endif
#ifndef KERNEL_TASK_TYPE
#define KERNEL_TASK_TYPE(key, value) ENABLE_FEATURE_FOR_COMPILE(key, value)
#endif

// Registration TLVs referenced by the auto_gen_<kernel>.cpp wrapper that
// ascendc_library generates around the kernel source.
enum KernelType {
    K_TYPE_AICORE = 1,
    K_TYPE_AIC = 2,
    K_TYPE_AIV = 3,
    K_TYPE_MIX_AIC_MAIN = 4,
    K_TYPE_MIX_AIV_MAIN = 5,
    K_TYPE_AIC_ROLLBACK = 6,
    K_TYPE_AIV_ROLLBACK = 7,
    K_TYPE_MAX
};
enum FuncMetaType {
    F_TYPE_KTYPE = 1,
    F_TYPE_CROSS_CORE_SYNC = 2,
    F_TYPE_MIX_TASK_RATION = 3,
    F_TYPE_L0_EXCEPTION_DFX = 4,
    F_TYPE_L0_EXCEPTION_DFX_ARGSINFO = 5,
    F_TYPE_L0_EXCEPTION_DFX_IS_TIK = 6,
    F_TYPE_DETERMINISTIC_INFO = 13,
    F_TYPE_FUNCTION_ENTRY_INFO = 14,
    F_TYPE_BLOCK_NUM_INFO = 15,
    F_TYPE_MAX
};
struct BaseTlv {
    unsigned short type;
    unsigned short len;
};
struct FunMetaKType {
    BaseTlv head;
    unsigned int ktype;
};
struct FunMetaCrossCoreType {
    BaseTlv head;
    unsigned int usedCrossCoreSync;
};
struct FunMetaMixCoreType {
    BaseTlv head;
    unsigned short taskRation0;
    unsigned short taskRation1;
};
struct FunLevelKType {
    struct FunMetaKType ktypeMeta;
};
struct FunLevelCrossCoreType {
    struct FunMetaKType ktypeMeta;
    struct FunMetaCrossCoreType crossCoreType;
};
struct FunLevelMixCoreType {
    struct FunMetaKType ktypeMeta;
    struct FunMetaMixCoreType mixCoreType;
};

#endif  // ASCENDC_MODULE_UTILS_MACROS_H (entry-compat block)

// ---------------------------------------------------------------------------
// Compile-unit discrimination. Same shape as AscendC's sys_macros.h: the
// generated `if ASCEND_IS_AIV { ... }` is an `if constexpr`, which is what
// keeps vec-only intrinsics out of the cube unit (and vice versa). Both
// blocks yield to the CANN originals in a micro-kernel unit.
// ---------------------------------------------------------------------------
#ifndef IMPL_UTILS_SYS_CONSTANTS_H
namespace AscendC {
constexpr int32_t MIX = 0;
constexpr int32_t AIC = 1;
constexpr int32_t AIV = 2;
}  // namespace AscendC
#endif

#ifndef IMPL_UTILS_SYS_MACROS_H
#if defined(__DAV_CUBE__)
constexpr int32_t g_coreType = AscendC::AIC;
#elif defined(__DAV_VEC__)
constexpr int32_t g_coreType = AscendC::AIV;
#else
constexpr int32_t g_coreType = AscendC::MIX;
#endif
#endif  // IMPL_UTILS_SYS_MACROS_H
#ifndef ASCEND_IS_AIV
#define ASCEND_IS_AIV constexpr(g_coreType == AscendC::AIV)
#define ASCEND_IS_AIC constexpr(g_coreType == AscendC::AIC)
#define ASCEND_IS_NOT_AIV constexpr(g_coreType != AscendC::AIV)
#define ASCEND_IS_NOT_AIC constexpr(g_coreType != AscendC::AIC)
#endif

// ---------------------------------------------------------------------------
// Workspace plumbing. Copied from dav_3510 kernel_operator_common_impl.h /
// kernel_operator_swap_mem_intf.h: the auto_gen wrapper calls these under
// HAVE_WORKSPACE with AscendC:: qualification, and split_workspace emits
// GetUserWorkspace directly.
// ---------------------------------------------------------------------------
#ifndef __BLOCK_LOCAL__
#define __BLOCK_LOCAL__ [[block_local]]
#endif

__BLOCK_LOCAL__ __inline__ __gm__ uint8_t* g_cce_sysWorkspace;

namespace AscendC {
// Yields to CANN kernel_utils_constants.h in a micro-kernel unit (same value).
#ifndef ASCENDC_MODULE_UTILS_CONSTANTS_H
constexpr uint64_t RESERVED_WORKSPACE = 16 * 1024 * 1024;  // a5 system region
#endif

__aicore__ inline void SetSysWorkspace(GM_ADDR workspace)
{
    if (g_cce_sysWorkspace == nullptr) {
        g_cce_sysWorkspace = workspace;
    }
}

__aicore__ inline void SetSysWorkspaceForce(GM_ADDR workspace)
{
    g_cce_sysWorkspace = workspace;
}

__aicore__ inline GM_ADDR GetSysWorkSpacePtr()
{
    return g_cce_sysWorkspace;
}

__aicore__ inline GM_ADDR GetUserWorkspace(GM_ADDR workspace)
{
    (void)(workspace);
    return g_cce_sysWorkspace + RESERVED_WORKSPACE;
}

// __NPU_ARCH__ == 3510 falls into no branch of the AscendC implementation:
// overflow write-back is a no-op on a5. Yields to the CANN original (whose
// 3510 leg is the same no-op) in a micro-kernel unit.
#ifndef ASCENDC_MODULE_UTILS_CEIL_OOM_QUE_H
__aicore__ inline void WriteBackOverflow(GM_ADDR overflowStatus)
{
    (void)overflowStatus;
}
#endif
}  // namespace AscendC

using AscendC::GetUserWorkspace;

// ---------------------------------------------------------------------------
// Scalar helpers (tensorutils.h L122-191, pure C, copied with identical
// semantics -- including the quirks: CeilDiv(x, 0) == 0, Min/Max return the
// first argument's type).
// ---------------------------------------------------------------------------
__aicore__ constexpr int Align8B(int x) { return (x + 7) / 8 * 8; }
__aicore__ constexpr int Align16B(int x) { return (x + 15) / 16 * 16; }
__aicore__ constexpr int Align32B(int x) { return (x + 31) / 32 * 32; }
__aicore__ constexpr int Align64B(int x) { return (x + 63) / 64 * 64; }
__aicore__ constexpr int Align128B(int x) { return (x + 127) / 128 * 128; }
__aicore__ constexpr int Align256B(int x) { return (x + 255) / 256 * 256; }
__aicore__ constexpr int Align512B(int x) { return (x + 511) / 512 * 512; }

__aicore__ inline int CeilDiv(int a, int b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

template <typename T1, typename T2>
__aicore__ inline T1 Min(T1 a, T2 b)
{
    return (a < b) ? a : (T1)b;
}

template <typename T1, typename T2>
__aicore__ inline T1 Max(T1 a, T2 b)
{
    return (a < b) ? (T1)b : a;
}

// Returns base+offset BEFORE bumping; offset accumulates in BYTES.
template <typename T, typename T1, typename T2>
__aicore__ inline T1 shiftAddr(T1 base, uint64_t size, T2& offset)
{
    auto res = base + offset;
    offset += size * sizeof(T);
    return res;
}

// Scalar system queries (AscendC spellings; the bare get_block_idx()/
// get_subblockid() forms are compiler intrinsics and already valid).
__aicore__ inline int64_t GetBlockNum()
{
    return get_block_num();
}

__aicore__ inline int64_t GetBlockIdx()
{
    if ASCEND_IS_AIV {
        return get_block_idx() * get_subblockdim() + get_subblockid();
    } else {
        return get_block_idx();
    }
}

// ---------------------------------------------------------------------------
// Pipe barrier shim. Faithful passthrough: unlike AscendC's a5 PipeBarrier
// (which drops PIPE_V "for auto-sync" and static_asserts on PIPE_S), the CCE
// target's synchronisation is fully explicit, so every requested barrier is
// emitted as-is.
// ---------------------------------------------------------------------------
template <pipe_t p>
__aicore__ inline void PipeBarrier()
{
    pipe_barrier(p);
}

// ---------------------------------------------------------------------------
// GlobalTensor / Tensor: thin address wrappers (user motivation #1).
//   * GlobalTensor<T> holds a __gm__ T*; operator[] is an ELEMENT offset.
//   * Tensor<T, P> holds the absolute on-chip byte address as uint64_t plus a
//     compile-time TPosition (batch 5): same-name cube shims must dispatch
//     load_cbuf_to_ca vs load_cbuf_to_cb on whether the destination is L0A or
//     L0B, which AscendC resolves through the LocalTensor's runtime position
//     and the CCE dialect resolves through this template parameter. P defaults
//     to VECCALC so every UB tensor keeps its batch-1 spelling `Tensor<T>`.
// int4/fp4x2 sub-byte offset corrections are deferred to the vec batches
// that introduce those dtypes.
// ---------------------------------------------------------------------------
template <typename T>
struct GlobalTensor {
    __gm__ T* p_ = nullptr;

    __aicore__ inline GlobalTensor() {}
    __aicore__ inline explicit GlobalTensor(__gm__ T* p) : p_(p) {}
    __aicore__ inline void SetGlobalBuffer(__gm__ T* p) { p_ = p; }
    __aicore__ inline __gm__ T* GetPhyAddr(int64_t offset = 0) const { return p_ + offset; }
    __aicore__ inline __gm__ T* ptr() const { return p_; }
    __aicore__ inline __gm__ void* void_ptr() const { return (__gm__ void*)p_; }
    __aicore__ inline GlobalTensor<T> operator[](int64_t offset) const
    {
        return GlobalTensor<T>(p_ + offset);
    }
    __aicore__ inline T GetValue(int64_t i) const { return p_[i]; }
    __aicore__ inline void SetValue(int64_t i, T v) const { p_[i] = v; }
    template <typename T2>
    __aicore__ inline GlobalTensor<T2> ReinterpretCast() const
    {
        return GlobalTensor<T2>((__gm__ T2*)p_);
    }
};

// AscendC-name positions the emitter can bake into a tensor's type. Only the
// on-chip spaces the CCE dialect distinguishes are listed: VECCALC = UB,
// A1 = L1, A2 = L0A, B2 = L0B, CO1 = L0C, C2 = the bias table (BT).
enum class TPosition { VECCALC, A1, A2, B2, CO1, C2 };

template <typename T, TPosition P = TPosition::VECCALC>
struct Tensor {
    uint64_t addr_ = 0;  // absolute byte address inside the tensor's memory

    __aicore__ inline Tensor() {}
    __aicore__ inline explicit Tensor(uint64_t addr) : addr_(addr) {}
    // Pointer constructors double as position checks: the emitter builds each
    // tensor from the pointer type of its own space, so a mismatched pair is
    // an emitter bug and must not compile.
    __aicore__ inline explicit Tensor(__ubuf__ T* p) : addr_((uint64_t)p)
    {
        static_assert(P == TPosition::VECCALC, "UB pointer on a non-UB Tensor");
    }
    __aicore__ inline explicit Tensor(__cbuf__ T* p) : addr_((uint64_t)p)
    {
        static_assert(P == TPosition::A1, "L1 pointer on a non-L1 Tensor");
    }
    __aicore__ inline explicit Tensor(__ca__ T* p) : addr_((uint64_t)p)
    {
        static_assert(P == TPosition::A2, "L0A pointer on a non-L0A Tensor");
    }
    __aicore__ inline explicit Tensor(__cb__ T* p) : addr_((uint64_t)p)
    {
        static_assert(P == TPosition::B2, "L0B pointer on a non-L0B Tensor");
    }
    __aicore__ inline explicit Tensor(__cc__ T* p) : addr_((uint64_t)p)
    {
        static_assert(P == TPosition::CO1, "L0C pointer on a non-L0C Tensor");
    }

    __aicore__ inline __ubuf__ T* ubuf() const { return (__ubuf__ T*)addr_; }
    __aicore__ inline __cbuf__ T* cbuf() const { return (__cbuf__ T*)addr_; }
    __aicore__ inline __ca__ T* ca() const { return (__ca__ T*)addr_; }
    __aicore__ inline __cb__ T* cb() const { return (__cb__ T*)addr_; }
    __aicore__ inline __cc__ T* cc() const { return (__cc__ T*)addr_; }

    // AscendC-compatible spellings used by reused handler text.
    __aicore__ inline uint64_t GetPhyAddr(int64_t offset = 0) const
    {
        return addr_ + (uint64_t)(offset * (int64_t)sizeof(T));
    }
    __aicore__ inline Tensor<T, P> operator[](int64_t offset) const
    {
        return Tensor<T, P>(addr_ + (uint64_t)(offset * (int64_t)sizeof(T)));
    }
    // UB-position scalar access (the emitter only produces these for UB).
    __aicore__ inline T GetValue(int64_t i) const
    {
        static_assert(P == TPosition::VECCALC, "GetValue is UB-only");
        return *((__ubuf__ T*)addr_ + i);
    }
    __aicore__ inline void SetValue(int64_t i, T v) const
    {
        static_assert(P == TPosition::VECCALC, "SetValue is UB-only");
        *((__ubuf__ T*)addr_ + i) = v;
    }
    template <typename T2>
    __aicore__ inline Tensor<T2, P> ReinterpretCast() const
    {
        return Tensor<T2, P>(addr_);
    }
};

template <typename T>
using LocalTensor = Tensor<T>;

// ---------------------------------------------------------------------------
// Events with STATIC flag ids (plan D3). Same rotation/drain semantics as the
// tensorutils.h classes (internals.md section 6); the only change is that ids
// arrive as non-type template parameters from easyasc/lowering/events.py
// instead of TPipe::AllocEventID at run time. preset=true arms every slot in
// the constructor and drains unmatched sets in the destructor.
// ---------------------------------------------------------------------------
template <pipe_t p1, pipe_t p2, int id1, bool preset>
class SEvent {
public:
    __aicore__ inline SEvent()
    {
        if constexpr (preset) {
            setall();
        }
    }
    __aicore__ inline ~SEvent()
    {
        if constexpr (preset) {
            release();
        }
    }
    __aicore__ inline void wait() { wait_flag(p1, p2, (event_t)id1); }
    __aicore__ inline void set() { set_flag(p1, p2, (event_t)id1); }
    __aicore__ inline void setall() { set(); }
    __aicore__ inline void release() { wait(); }
};

template <pipe_t p1, pipe_t p2, int id1, int id2, bool preset>
class DEvent {
public:
    __aicore__ inline DEvent()
    {
        if constexpr (preset) {
            setall();
        }
    }
    __aicore__ inline ~DEvent()
    {
        if constexpr (preset) {
            release();
        }
    }
    __aicore__ inline void wait()
    {
        if (wait_cnt % 2 == 0) {
            wait_flag(p1, p2, (event_t)id1);
        } else {
            wait_flag(p1, p2, (event_t)id2);
        }
        wait_cnt += 1;
    }
    __aicore__ inline void set()
    {
        if (set_cnt % 2 == 0) {
            set_flag(p1, p2, (event_t)id1);
        } else {
            set_flag(p1, p2, (event_t)id2);
        }
        set_cnt += 1;
    }
    __aicore__ inline void setall()
    {
        set();
        set();
    }
    __aicore__ inline void release()
    {
        for (int i = wait_cnt; i < set_cnt; ++i) {
            wait();
        }
    }

private:
    int wait_cnt = 0;
    int set_cnt = 0;
};

template <pipe_t p1, pipe_t p2, int id1, int id2, int id3, bool preset>
class TEvent {
public:
    __aicore__ inline TEvent()
    {
        if constexpr (preset) {
            setall();
        }
    }
    __aicore__ inline ~TEvent()
    {
        if constexpr (preset) {
            release();
        }
    }
    __aicore__ inline void wait()
    {
        if (wait_cnt % 3 == 0) {
            wait_flag(p1, p2, (event_t)id1);
        } else if (wait_cnt % 3 == 1) {
            wait_flag(p1, p2, (event_t)id2);
        } else {
            wait_flag(p1, p2, (event_t)id3);
        }
        wait_cnt += 1;
    }
    __aicore__ inline void set()
    {
        if (set_cnt % 3 == 0) {
            set_flag(p1, p2, (event_t)id1);
        } else if (set_cnt % 3 == 1) {
            set_flag(p1, p2, (event_t)id2);
        } else {
            set_flag(p1, p2, (event_t)id3);
        }
        set_cnt += 1;
    }
    __aicore__ inline void setall()
    {
        set();
        set();
        set();
    }
    __aicore__ inline void release()
    {
        for (int i = wait_cnt; i < set_cnt; ++i) {
            wait();
        }
    }

private:
    int wait_cnt = 0;
    int set_cnt = 0;
};

template <pipe_t p1, pipe_t p2, int id1, int id2, int id3, int id4, bool preset>
class QEvent {
public:
    __aicore__ inline QEvent()
    {
        if constexpr (preset) {
            setall();
        }
    }
    __aicore__ inline ~QEvent()
    {
        if constexpr (preset) {
            release();
        }
    }
    __aicore__ inline void wait()
    {
        if (wait_cnt % 4 == 0) {
            wait_flag(p1, p2, (event_t)id1);
        } else if (wait_cnt % 4 == 1) {
            wait_flag(p1, p2, (event_t)id2);
        } else if (wait_cnt % 4 == 2) {
            wait_flag(p1, p2, (event_t)id3);
        } else {
            wait_flag(p1, p2, (event_t)id4);
        }
        wait_cnt += 1;
    }
    __aicore__ inline void set()
    {
        if (set_cnt % 4 == 0) {
            set_flag(p1, p2, (event_t)id1);
        } else if (set_cnt % 4 == 1) {
            set_flag(p1, p2, (event_t)id2);
        } else if (set_cnt % 4 == 2) {
            set_flag(p1, p2, (event_t)id3);
        } else {
            set_flag(p1, p2, (event_t)id4);
        }
        set_cnt += 1;
    }
    __aicore__ inline void setall()
    {
        set();
        set();
        set();
        set();
    }
    __aicore__ inline void release()
    {
        for (int i = wait_cnt; i < set_cnt; ++i) {
            wait();
        }
    }

private:
    int wait_cnt = 0;
    int set_cnt = 0;
};

// ---------------------------------------------------------------------------
// Cross-core synchronisation (batch 4). a5/C310 semantics from tensorutils.h
// L10-60: cube<->vec point-to-point rides mode 0x4 (intra-block); the AIC side
// must set/wait BOTH flag N and N+16 because AIV1's N is remapped to N+16,
// while the AIV side handles a single N. The ALL*/INTRACORE groups stay on the
// FFTS path (mode 0x0/0x1). ffts message packing from dav_3510
// kernel_operator_sync_impl.h: 0x1 | mode<<4 | flagId<<8.
// ---------------------------------------------------------------------------
template <int modeId, pipe_t pipe>
__aicore__ inline void CrossCoreSetFlag(uint16_t flagId)
{
    if constexpr (modeId == 0x4) {
        set_intra_block(pipe, flagId);
    } else {
        ffts_cross_core_sync(pipe,
                             0x1ull | ((uint64_t)(modeId & 0x3) << 4) |
                                 ((uint64_t)(flagId & 0xf) << 8));
    }
}

template <int modeId, pipe_t pipe>
__aicore__ inline void CrossCoreWaitFlag(uint16_t flagId)
{
    if constexpr (modeId == 0x4) {
        wait_intra_block(pipe, flagId);
    } else {
        wait_flag_dev(pipe, flagId);
    }
}

#define ALLCUBE_READY(i, pipe) CrossCoreSetFlag<0x0, pipe>(i)
#define ALLVEC_READY(i, pipe) CrossCoreSetFlag<0x0, pipe>(i)
#define INTRACORE_ALLVEC_READY(i, pipe) CrossCoreSetFlag<0x1, pipe>(i)
#define CUBE_READY(i, pipe)                 \
    do {                                    \
        CrossCoreSetFlag<0x4, pipe>(i);     \
        CrossCoreSetFlag<0x4, pipe>((i) + 16); \
    } while (0)
#define VEC_READY(i, pipe) CrossCoreSetFlag<0x4, pipe>(i)
#define ALLCUBE_WAIT(i, pipe) CrossCoreWaitFlag<0x0, pipe>(i)
#define ALLVEC_WAIT(i, pipe) CrossCoreWaitFlag<0x0, pipe>(i)
#define INTRACORE_ALLVEC_WAIT(i, pipe) CrossCoreWaitFlag<0x1, pipe>(i)
#define WAIT_CUBE(i, pipe) CrossCoreWaitFlag<0x4, pipe>(i)
#define WAIT_VEC(i, pipe)                    \
    do {                                     \
        CrossCoreWaitFlag<0x4, pipe>(i);     \
        CrossCoreWaitFlag<0x4, pipe>((i) + 16); \
    } while (0)

// ---------------------------------------------------------------------------
// Multi-buffers (batch 4). Same rotation contract as tensorutils.h L207-335
// (get(i) selects lane i % N; no synchronisation of their own) but the lane
// base addresses arrive from the emission-time allocator instead of N
// InitBuffer calls.
// ---------------------------------------------------------------------------
template <typename T, TPosition POS = TPosition::VECCALC>
class DBuff {
public:
    template <typename P>
    __aicore__ inline DBuff(P p1, P p2) : t1_(p1), t2_(p2)
    {
    }
    __aicore__ inline Tensor<T, POS> get(int i) const
    {
        if (i % 2 == 0) {
            return t1_;
        }
        return t2_;
    }

private:
    Tensor<T, POS> t1_, t2_;
};

template <typename T, TPosition POS = TPosition::VECCALC>
class TBuff {
public:
    template <typename P>
    __aicore__ inline TBuff(P p1, P p2, P p3) : t1_(p1), t2_(p2), t3_(p3)
    {
    }
    __aicore__ inline Tensor<T, POS> get(int i) const
    {
        if (i % 3 == 0) {
            return t1_;
        }
        if (i % 3 == 1) {
            return t2_;
        }
        return t3_;
    }

private:
    Tensor<T, POS> t1_, t2_, t3_;
};

template <typename T, TPosition POS = TPosition::VECCALC>
class QBuff {
public:
    template <typename P>
    __aicore__ inline QBuff(P p1, P p2, P p3, P p4) : t1_(p1), t2_(p2), t3_(p3), t4_(p4)
    {
    }
    __aicore__ inline Tensor<T, POS> get(int i) const
    {
        if (i % 4 == 0) {
            return t1_;
        }
        if (i % 4 == 1) {
            return t2_;
        }
        if (i % 4 == 2) {
            return t3_;
        }
        return t4_;
    }

private:
    Tensor<T, POS> t1_, t2_, t3_, t4_;
};

// ---------------------------------------------------------------------------
// Atomic-store configuration (batch 3). dav_3510 semantics: pick the dtype
// SPR, then the op SPR; SetAtomicNone clears both. Type set mirrors the
// AscendC specialisations (float/half/int16/int32/int8/bf16).
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void _cce_set_atomic_dtype()
{
    static_assert(sizeof(T) == 4 || sizeof(T) == 2 || sizeof(T) == 1,
                  "unsupported atomic dtype");
    if constexpr (__is_same(T, float)) {
        set_atomic_f32();
    } else if constexpr (__is_same(T, half)) {
        set_atomic_f16();
    } else if constexpr (__is_same(T, bfloat16_t)) {
        set_atomic_bf16();
    } else if constexpr (__is_same(T, int16_t)) {
        set_atomic_s16();
    } else if constexpr (__is_same(T, int32_t)) {
        set_atomic_s32();
    } else if constexpr (__is_same(T, int8_t)) {
        set_atomic_s8();
    } else {
        static_assert(__is_same(T, float), "unsupported atomic dtype");
    }
}

template <typename T>
__aicore__ inline void SetAtomicAdd()
{
    if ASCEND_IS_AIV {
        _cce_set_atomic_dtype<T>();
        set_atomic_add();
    }
}

template <typename T>
__aicore__ inline void SetAtomicMax()
{
    if ASCEND_IS_AIV {
        set_atomic_max();
        _cce_set_atomic_dtype<T>();
    }
}

template <typename T>
__aicore__ inline void SetAtomicMin()
{
    if ASCEND_IS_AIV {
        set_atomic_min();
        _cce_set_atomic_dtype<T>();
    }
}

template <typename T>
__aicore__ inline void SetAtomicType()
{
    if ASCEND_IS_AIV {
        _cce_set_atomic_dtype<T>();
    }
}

__aicore__ inline void SetAtomicNone()
{
    if ASCEND_IS_AIV {
        set_atomic_none();
    }
}

// ---------------------------------------------------------------------------
// HF32 mode + data-cache maintenance (batch 9 closing sweep; both have real
// a5 users in the cann-bench kernels). SetHF32Mode is CTRL[46] verbatim from
// CANN kernel_reg.h (HF32_MODE_BIT); DataCacheCleanAndInvalid is the
// three-template-arg dcci form the dav-3510 arch list carries, and the enum
// values feed the intrinsic as raw uint64 so they must match kernel_reg.h
// exactly. The enums sit in namespace AscendC because the emitted template
// arguments are AscendC-qualified.
// ---------------------------------------------------------------------------
// CANN defines both enums itself, in this same namespace, in
// impl/basic_api/kernel_reg.h. The official operator-package build generates a
// wrapper that pulls basic_api/kernel_common.h into the *same* translation
// unit as this header, so defining them here unconditionally is a redefinition
// error there. Take CANN's definitions from the early kernel_common.h include
// whenever that header is reachable, and keep the local copy only for bare-CCE
// include paths without it. The static asserts below hold the raw uint64 values
// passed to the intrinsics in either case.
#ifndef EASYASC_CCE_HAS_KERNEL_COMMON
namespace AscendC {
enum class CacheLine : uint64_t { SINGLE_CACHE_LINE = 0, ENTIRE_DATA_CACHE };
enum class DcciDst : uint64_t { CACHELINE_ALL = 0, CACHELINE_UB, CACHELINE_OUT, CACHELINE_ATOMIC };
}  // namespace AscendC
#endif

static_assert(static_cast<uint64_t>(AscendC::CacheLine::ENTIRE_DATA_CACHE) == 1,
              "CacheLine values must match CANN's kernel_reg.h");
static_assert(static_cast<uint64_t>(AscendC::DcciDst::CACHELINE_ATOMIC) == 3,
              "DcciDst values must match CANN's kernel_reg.h");

__aicore__ inline void SetHF32Mode(bool hf32Mode)
{
    constexpr int32_t HF32_MODE_BIT = 46;
    if (hf32Mode) {
        set_ctrl(sbitset1(get_ctrl(), HF32_MODE_BIT));
    } else {
        set_ctrl(sbitset0(get_ctrl(), HF32_MODE_BIT));
    }
}

template <typename T, AscendC::CacheLine entireType, AscendC::DcciDst dcciDst>
__aicore__ inline void DataCacheCleanAndInvalid(GlobalTensor<T> dst)
{
    dcci((__gm__ void*)dst.GetPhyAddr(), static_cast<uint64_t>(entireType),
         static_cast<uint64_t>(dcciDst));
}

// ---------------------------------------------------------------------------
// Vector-mask SPR (batch 3). NORMAL writes the 128-bit mask pair; COUNTER
// mode's single-arg form parks the count in the low word. SetMaskCount /
// SetMaskNorm flip CTRL[56] through their dedicated intrinsics.
// ---------------------------------------------------------------------------
#ifndef FULL_MASK
#define FULL_MASK (0xFFFFFFFFFFFFFFFF)
#endif

enum class MaskMode : uint8_t { NORMAL = 0, COUNTER };

template <typename T, MaskMode mode = MaskMode::NORMAL>
__aicore__ inline void SetVectorMask(const uint64_t maskHigh, const uint64_t maskLow)
{
    if ASCEND_IS_NOT_AIC {
        set_vector_mask(maskHigh, maskLow);
    }
}

template <typename T, MaskMode mode>
__aicore__ inline void SetVectorMask(int32_t len)
{
    static_assert(mode == MaskMode::COUNTER,
                  "single-argument SetVectorMask is the COUNTER form");
    SetVectorMask<T, mode>(0, (uint64_t)len);
}

__aicore__ inline void ResetMask()
{
    if ASCEND_IS_NOT_AIC {
        set_vector_mask(FULL_MASK, FULL_MASK);
    }
}

__aicore__ inline void SetMaskCount()
{
    if ASCEND_IS_NOT_AIC {
        set_mask_count();
    }
}

__aicore__ inline void SetMaskNorm()
{
    if ASCEND_IS_NOT_AIC {
        set_mask_norm();
    }
}

// tensorutils.h L134: branch ladder building a <=128-lane mask; always sets
// through the half (128-lane) template regardless of data dtype.
__aicore__ inline void SetVectorMaskByCount(int count)
{
    uint64_t maskHigh = 0;
    uint64_t maskLow = 0;
    if (count <= 0) {
        maskHigh = 0;
        maskLow = 0;
    } else if (count < 64) {
        maskLow = (1ULL << count) - 1;
        maskHigh = 0;
    } else if (count == 64) {
        maskLow = (uint64_t)-1;
        maskHigh = 0;
    } else if (count < 128) {
        maskLow = (uint64_t)-1;
        maskHigh = (1ULL << (count - 64)) - 1;
    } else {
        maskLow = (uint64_t)-1;
        maskHigh = (uint64_t)-1;
    }
    SetVectorMask<half, MaskMode::NORMAL>(maskHigh, maskLow);
}

// ---------------------------------------------------------------------------
// Sort family (batch 3). Sort32 -> vbs (repeat rides config[63:56]);
// MERGESORT4 / MERGESORT2SEQ -> vmrgsort4 with the element lengths packed in
// src1 (4x16 bit) and repeat/validBit/suspension in config (dav_3510
// MrgSortCal packing). Entries are 8-byte score+index pairs, so the per-list
// offset is len*2*4/sizeof(T) elements.
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void Sort32(Tensor<T> dst, Tensor<T> src, Tensor<uint32_t> idx, int repeat)
{
    static_assert(sizeof(T) == 2 || sizeof(T) == 4, "Sort32 supports half/float");
    if ASCEND_IS_AIV {
        uint64_t config = (uint64_t)(uint8_t)repeat << 56;
        vbs(dst.ubuf(), src.ubuf(), idx.ubuf(), config);
    }
}

template <typename T>
__aicore__ inline void _cce_vmrgsort4(__ubuf__ T* dst, __ubuf__ T* a0, __ubuf__ T* a1,
                                      __ubuf__ T* a2, __ubuf__ T* a3, uint16_t len0, uint16_t len1,
                                      uint16_t len2, uint16_t len3, uint16_t validBit,
                                      uint16_t repeat)
{
    uint64_t config = 0;
    config |= (uint64_t)(repeat & 0xFF);
    config |= (uint64_t)(validBit & 0xF) << 8;
    // ifExhaustedSuspension is always false in the tensorutils shims.
    uint64_t src1 = 0;
    src1 |= (uint64_t)(len0 & 0xFFFF);
    src1 |= (uint64_t)(len1 & 0xFFFF) << 16;
    src1 |= (uint64_t)(len2 & 0xFFFF) << 32;
    src1 |= (uint64_t)(len3 & 0xFFFF) << 48;
    __ubuf__ T* addrArray[4] = {a0, a1, a2, a3};
    vmrgsort4(dst, addrArray, src1, config);
}

template <typename T>
__aicore__ inline void MERGESORT4(Tensor<T> dst, Tensor<T> src)
{
    if ASCEND_IS_AIV {
        const int step = 32 * 2 * 4 / (int)sizeof(T);
        _cce_vmrgsort4<T>(dst.ubuf(), src.ubuf(), src[step].ubuf(), src[2 * step].ubuf(),
                          src[3 * step].ubuf(), 32, 32, 32, 32, 0b1111, 1);
    }
}

template <typename T>
__aicore__ inline void MERGESORT4(Tensor<T> dst, Tensor<T> src, const uint16_t length_per_seq,
                                  const uint8_t repeat)
{
    if ASCEND_IS_AIV {
        const int step = (int)length_per_seq * 2 * 4 / (int)sizeof(T);
        _cce_vmrgsort4<T>(dst.ubuf(), src.ubuf(), src[step].ubuf(), src[2 * step].ubuf(),
                          src[3 * step].ubuf(), length_per_seq, length_per_seq, length_per_seq,
                          length_per_seq, 0b1111, repeat);
    }
}

template <typename T>
__aicore__ inline void MERGESORT2SEQ(Tensor<T> dst, Tensor<T> src1, Tensor<T> src2,
                                     const uint16_t size1, const uint16_t size2)
{
    if ASCEND_IS_AIV {
        _cce_vmrgsort4<T>(dst.ubuf(), src1.ubuf(), src2.ubuf(), src2.ubuf(), src2.ubuf(), size1,
                          size2, 0, 0, 3, 1);
    }
}

// ---------------------------------------------------------------------------
// UB-side datamoves (tensorutils.h section 11). Byte-unit DataCopyPad
// semantics on the align_v2 intrinsics; the stride310 formulas are the ones
// from dav_3510 kernel_operator_data_copy_impl.h, board-verified in batch 0:
//   GM-side  stride310 = strideBytes + burstBytes            (uint64)
//   UB-side  stride310 = AlignUp(stride*32 + burstBytes, 32) (uint32)
// GM2UBPAD keeps DataCopyPad's no-padding default (isPad=false, pads 0).
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void GM2UBPAD(Tensor<T> dst, GlobalTensor<T> src, int nBurst, int burstLenByte,
                                int srcStrideByte, int dstStride)
{
    if ASCEND_IS_AIV {
        uint32_t burst = (uint32_t)burstLenByte;
        uint64_t src310 = (uint64_t)(uint32_t)srcStrideByte + burst;
        uint32_t dst310 = ((uint32_t)dstStride * 32u + burst + 31u) & ~31u;
        if constexpr (sizeof(T) == 8) {
            copy_gm_to_ubuf_align_v2((__ubuf__ uint32_t*)dst.ubuf(), (__gm__ uint32_t*)src.ptr(), 0,
                                     (uint16_t)nBurst, burst, 0, 0, false, 0, src310, dst310);
        } else if constexpr (sizeof(T) == 4) {
            copy_gm_to_ubuf_align_v2((__ubuf__ uint32_t*)dst.ubuf(), (__gm__ uint32_t*)src.ptr(), 0,
                                     (uint16_t)nBurst, burst, 0, 0, false, 0, src310, dst310);
        } else if constexpr (sizeof(T) == 2) {
            copy_gm_to_ubuf_align_v2((__ubuf__ uint16_t*)dst.ubuf(), (__gm__ uint16_t*)src.ptr(), 0,
                                     (uint16_t)nBurst, burst, 0, 0, false, 0, src310, dst310);
        } else {
            copy_gm_to_ubuf_align_v2((__ubuf__ uint8_t*)dst.ubuf(), (__gm__ uint8_t*)src.ptr(), 0,
                                     (uint16_t)nBurst, burst, 0, 0, false, 0, src310, dst310);
        }
    }
}

template <typename T>
__aicore__ inline void UB2GMPAD(GlobalTensor<T> dst, Tensor<T> src, int nBurst, int burstLenByte,
                                int srcStride, int dstStrideByte)
{
    if ASCEND_IS_AIV {
        uint32_t burst = (uint32_t)burstLenByte;
        uint64_t dst310 = (uint64_t)(uint32_t)dstStrideByte + burst;
        uint32_t src310 = ((uint32_t)srcStride * 32u + burst + 31u) & ~31u;
        copy_ubuf_to_gm_align_v2((__gm__ void*)dst.ptr(), (__ubuf__ void*)src.ubuf(), 0,
                                 (uint16_t)nBurst, burst, 0, dst310, src310);
    }
}

// Classic 32B-block forms: burstLen and both strides are in 32-byte blocks and
// pass through unchanged (copy_ubuf_to_ubuf/copy_ubuf_to_cbuf keep the legacy
// operand set on this arch).
template <typename T>
__aicore__ inline void UB2UB(Tensor<T> dst, Tensor<T> src, int nBurst, int burstLen, int srcStride,
                             int dstStride)
{
    if ASCEND_IS_AIV {
        copy_ubuf_to_ubuf((__ubuf__ void*)dst.ubuf(), (__ubuf__ void*)src.ubuf(), 0,
                          (uint16_t)nBurst, (uint16_t)burstLen, (uint16_t)srcStride,
                          (uint16_t)dstStride);
    }
}

template <typename T>
__aicore__ inline void UB2L1(Tensor<T, TPosition::A1> dst, Tensor<T> src, int nBurst, int burstLen, int srcStride,
                             int dstStride)
{
    if ASCEND_IS_AIV {
        copy_ubuf_to_cbuf((__cbuf__ void*)dst.cbuf(), (__ubuf__ void*)src.ubuf(), 0,
                          (uint16_t)nBurst, (uint16_t)burstLen, (uint16_t)srcStride,
                          (uint16_t)dstStride);
    }
}

// UB ND [msrc, Nsrc-strided] -> L1 NZ [ceil16(mdst) rows]: one datablock per
// burst, column-fractal loop outside (tensorutils.h L1205).
template <typename T>
__aicore__ inline void UB2L1_ND2NZ(Tensor<T, TPosition::A1> dst, Tensor<T> src, int mdst, int ndst, int msrc,
                                   int nsrc, int Nsrc)
{
    if ASCEND_IS_AIV {
        (void)ndst;
        const int C0 = 32 / (int)sizeof(T);
        uint16_t blockCount = (uint16_t)msrc;
        uint16_t blockLen = 1;
        uint16_t srcStride = (uint16_t)((Nsrc + C0 - 1) / C0 - 1);
        uint16_t dstStride = 0;
        int loops = (nsrc + C0 - 1) / C0;
        int dstFracStride = C0 * ((mdst + 15) / 16 * 16);
        for (int i = 0; i < loops; ++i) {
            copy_ubuf_to_cbuf((__cbuf__ void*)dst[i * dstFracStride].cbuf(),
                              (__ubuf__ void*)src[i * C0].ubuf(), 0, blockCount, blockLen,
                              srcStride, dstStride);
        }
    }
}

// UB NZ tile -> L1 NZ tile; blockLen/strides are in NZ rows (= one datablock).
// msrc = valid rows to move, Msrc = the source tile's physical fractal-row
// stride (defaults to msrc), dstStride skips the destination's padding rows.
template <typename T>
__aicore__ inline void UB2L1_NZ(Tensor<T, TPosition::A1> dst, Tensor<T> src, int mdst, int ndst, int msrc,
                                int nsrc, int Msrc = -1)
{
    if ASCEND_IS_AIV {
        (void)ndst;
        const int C0 = 32 / (int)sizeof(T);
        if (Msrc < 0) {
            Msrc = msrc;
        }
        uint16_t blockCount = (uint16_t)((nsrc + C0 - 1) / C0);
        uint16_t blockLen = (uint16_t)msrc;
        uint16_t srcStride = (uint16_t)(Msrc - msrc);
        uint16_t dstStride = (uint16_t)((mdst + 15) / 16 * 16 - msrc);
        copy_ubuf_to_cbuf((__cbuf__ void*)dst.cbuf(), (__ubuf__ void*)src.ubuf(), 0, blockCount,
                          blockLen, srcStride, dstStride);
    }
}

// ---------------------------------------------------------------------------
// GM <-> L1 (tensorutils.h section 7). 32B-block DataCopy semantics on the
// align_v2 intrinsic: unit is 32 bytes, the L1 flavour passes isPad=true
// unconditionally (dav_3510 CopyGmToCbufAlignV2), pad counts stay zero.
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void GM2L1(Tensor<T, TPosition::A1> dst, GlobalTensor<T> src, int nBurst, int burstLen,
                             int srcStride, int dstStride)
{
    if ASCEND_IS_AIC {
        uint32_t burst = (uint32_t)burstLen * 32u;
        uint64_t src310 = (uint64_t)(uint32_t)srcStride * 32u + burst;
        uint32_t dst310 = ((uint32_t)dstStride * 32u + burst + 31u) & ~31u;
        if constexpr (sizeof(T) == 8) {
            copy_gm_to_cbuf_align_v2((__cbuf__ uint32_t*)dst.cbuf(), (__gm__ uint32_t*)src.ptr(),
                                     0, (uint16_t)nBurst, burst, 0, 0, true, 0, src310, dst310);
        } else if constexpr (sizeof(T) == 4) {
            copy_gm_to_cbuf_align_v2((__cbuf__ uint32_t*)dst.cbuf(), (__gm__ uint32_t*)src.ptr(),
                                     0, (uint16_t)nBurst, burst, 0, 0, true, 0, src310, dst310);
        } else if constexpr (sizeof(T) == 2) {
            copy_gm_to_cbuf_align_v2((__cbuf__ uint16_t*)dst.cbuf(), (__gm__ uint16_t*)src.ptr(),
                                     0, (uint16_t)nBurst, burst, 0, 0, true, 0, src310, dst310);
        } else {
            copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t*)dst.cbuf(), (__gm__ uint8_t*)src.ptr(),
                                     0, (uint16_t)nBurst, burst, 0, 0, true, 0, src310, dst310);
        }
    }
}

template <typename T>
__aicore__ inline void GM2L1PAD(Tensor<T, TPosition::A1> dst, GlobalTensor<T> src, int nBurst, int burstLenByte,
                                int srcStrideByte, int dstStride)
{
    if ASCEND_IS_AIC {
        uint32_t burst = (uint32_t)burstLenByte;
        uint64_t src310 = (uint64_t)(uint32_t)srcStrideByte + burst;
        uint32_t dst310 = ((uint32_t)dstStride * 32u + burst + 31u) & ~31u;
        if constexpr (sizeof(T) == 8) {
            copy_gm_to_cbuf_align_v2((__cbuf__ uint32_t*)dst.cbuf(), (__gm__ uint32_t*)src.ptr(),
                                     0, (uint16_t)nBurst, burst, 0, 0, true, 0, src310, dst310);
        } else if constexpr (sizeof(T) == 4) {
            copy_gm_to_cbuf_align_v2((__cbuf__ uint32_t*)dst.cbuf(), (__gm__ uint32_t*)src.ptr(),
                                     0, (uint16_t)nBurst, burst, 0, 0, true, 0, src310, dst310);
        } else if constexpr (sizeof(T) == 2) {
            copy_gm_to_cbuf_align_v2((__cbuf__ uint16_t*)dst.cbuf(), (__gm__ uint16_t*)src.ptr(),
                                     0, (uint16_t)nBurst, burst, 0, 0, true, 0, src310, dst310);
        } else {
            copy_gm_to_cbuf_align_v2((__cbuf__ uint8_t*)dst.cbuf(), (__gm__ uint8_t*)src.ptr(),
                                     0, (uint16_t)nBurst, burst, 0, 0, true, 0, src310, dst310);
        }
    }
}

// ND2NZ / DN2NZ DMA: parameters ride the MTE2_NZ_PARA SPR
// ([15:0]=nd/dnNum, [31:16]=loop2 dst stride (nStride), [47:32]=loop3 dst
// stride (C0Stride), [63:48]=matrixStride*sizeof(T)/32), then the intrinsic
// takes byte-unit source strides. dtype is transferred through the
// byte-width-equivalent carrier type (int8_t/half/float).
template <typename T>
__aicore__ inline void _cce_gm2l1_nd2nz_raw(__cbuf__ T* dst, __gm__ T* src, uint16_t ndNum,
                                            uint16_t nValue, uint16_t dValue,
                                            int srcNdMatrixStride, int srcDValue,
                                            uint16_t dstNzC0Stride, uint16_t dstNzNStride,
                                            int dstNzMatrixStride)
{
    uint64_t para = (uint64_t)(uint16_t)(dstNzMatrixStride * (int)sizeof(T) / 32) << 48;
    para |= (uint64_t)dstNzC0Stride << 32;
    para |= (uint64_t)dstNzNStride << 16;
    para |= (uint64_t)ndNum;
    set_mte2_nz_para(para);
    uint64_t loop1SrcStride = (uint64_t)srcDValue * sizeof(T);
    uint64_t loop4SrcStride = (uint64_t)srcNdMatrixStride * sizeof(T);
    if constexpr (sizeof(T) == 1) {
        copy_gm_to_cbuf_multi_nd2nz((__cbuf__ int8_t*)dst, (__gm__ int8_t*)src, 0, loop1SrcStride,
                                    0, nValue, dValue, loop4SrcStride, false);
    } else if constexpr (sizeof(T) == 2) {
        copy_gm_to_cbuf_multi_nd2nz((__cbuf__ half*)dst, (__gm__ half*)src, 0, loop1SrcStride, 0,
                                    nValue, dValue, loop4SrcStride, false);
    } else {
        copy_gm_to_cbuf_multi_nd2nz((__cbuf__ float*)dst, (__gm__ float*)src, 0, loop1SrcStride, 0,
                                    nValue, dValue, loop4SrcStride, false);
    }
}

template <typename T>
__aicore__ inline void GM2L1_ND2NZ(Tensor<T, TPosition::A1> dst, GlobalTensor<T> src, int h, int w, int W,
                                   int Hdst)
{
    if ASCEND_IS_AIC {
        _cce_gm2l1_nd2nz_raw<T>(dst.cbuf(), src.ptr(), 1, (uint16_t)h, (uint16_t)w, 0, W,
                                (uint16_t)((Hdst + 15) / 16 * 16), 1, 0);
    }
}

// GM stores the transposed matrix: GM[n, m] -> dst NZ[m, n]; W is the GM row
// stride (>= h).
template <typename T>
__aicore__ inline void GM2L1_DN2NZ(Tensor<T, TPosition::A1> dst, GlobalTensor<T> src, int h, int w, int W,
                                   int Hdst)
{
    if ASCEND_IS_AIC {
        uint64_t para = (uint64_t)0 << 48;
        para |= (uint64_t)(uint16_t)((Hdst + 15) / 16 * 16) << 32;
        para |= (uint64_t)1 << 16;
        para |= (uint64_t)1;
        set_mte2_nz_para(para);
        uint64_t loop1SrcStride = (uint64_t)W * sizeof(T);
        copy_gm_to_cbuf_multi_dn2nz(dst.cbuf(), src.ptr(), 0, loop1SrcStride, 0, (uint16_t)h,
                                    (uint16_t)w, 0, false);
    }
}

// Logical e8m0 scale [rows, kGroups] row-major -> the packed physical stream
// l1_to_l0_mx needs; two e8m0 bytes ride one half lane (tensorutils.h L574).
template <typename T>
__aicore__ inline void GM2L1_MX_SCALE_DN2NZ(Tensor<T, TPosition::A1> dst, GlobalTensor<T> src, int rows,
                                            int kGroups, int srcKGroups)
{
    static_assert(sizeof(T) == 1, "GM2L1_MX_SCALE_DN2NZ expects a 1-byte scale dtype");
    if ASCEND_IS_AIC {
        int dstHalfCols = CeilDiv(kGroups, 2);
        int srcHalfCols = CeilDiv(srcKGroups, 2);
        uint64_t para = (uint64_t)0 << 48;
        para |= (uint64_t)(uint16_t)dstHalfCols << 32;
        para |= (uint64_t)1 << 16;
        para |= (uint64_t)1;
        set_mte2_nz_para(para);
        uint64_t loop1SrcStride = (uint64_t)srcHalfCols * sizeof(half);
        copy_gm_to_cbuf_multi_dn2nz((__cbuf__ half*)dst.cbuf(), (__gm__ half*)src.ptr(), 0,
                                    loop1SrcStride, 0, (uint16_t)dstHalfCols, (uint16_t)rows, 0,
                                    false);
    }
}

// float-only ND2ZZ staging (tensorutils.h L602): row-fractal batches of 16
// rows into ZZ; W >= 4096 falls back to per-batch calls to stay inside the
// matrix-stride field; Hdst is unused (kept for signature parity).
__aicore__ inline void GM2L1_ND2ZZ(Tensor<float, TPosition::A1> dst, GlobalTensor<float> src, int h, int w, int W,
                                   int Hdst)
{
    if ASCEND_IS_AIC {
        (void)Hdst;
        if (W < 4096) {
            if (h / 16 > 0) {
                _cce_gm2l1_nd2nz_raw<float>(dst.cbuf(), src.ptr(), (uint16_t)(h / 16), 16,
                                            (uint16_t)w, W * 16, W, 16, 1, Align16B(w) * 16);
            }
        } else {
            for (int i = 0; i < h / 16; ++i) {
                _cce_gm2l1_nd2nz_raw<float>(dst[i * 16 * Align16B(w)].cbuf(),
                                            src[i * 16 * W].ptr(), 1, 16, (uint16_t)w, 0, W, 16, 1,
                                            0);
            }
        }
        if (h % 16 != 0) {
            int tail_start = h / 16 * 16;
            _cce_gm2l1_nd2nz_raw<float>(dst[tail_start * Align16B(w)].cbuf(),
                                        src[tail_start * W].ptr(), 1, (uint16_t)(h % 16),
                                        (uint16_t)w, 0, W, 16, 1, 0);
        }
    }
}

// ---------------------------------------------------------------------------
// TransDataTo5HD (tensorutils.h section 8): 16x16 b16 (or 8x16 b32) block
// transpose via the VA address registers + scatter_vnchwconv. Row strides are
// in elements (each row base must be 32B aligned); rep strides are in 32B
// blocks and are forced to 0 when repeat == 1 (the hardware treats them as a
// base offset in the single-repeat case).
// ---------------------------------------------------------------------------
#ifndef NCHW_CONV_ADDR_LIST_SIZE
#define NCHW_CONV_ADDR_LIST_SIZE 16
#endif

template <typename T>
__aicore__ inline void TRANSDATA5HD(Tensor<T> dst, Tensor<T> src, int repeat, int srcRowStride,
                                    int dstRowStride, int srcRepStride, int dstRepStride)
{
    static_assert(sizeof(T) == 2 || sizeof(T) == 4,
                  "TRANSDATA5HD supports b16/b32 element types");
    if ASCEND_IS_AIV {
        uint64_t dstList[NCHW_CONV_ADDR_LIST_SIZE];
        uint64_t srcList[NCHW_CONV_ADDR_LIST_SIZE];
        for (int i = 0; i < NCHW_CONV_ADDR_LIST_SIZE; ++i) {
            dstList[i] = dst[i * dstRowStride].GetPhyAddr();
            srcList[i] = src[i * srcRowStride].GetPhyAddr();
        }
        uint16_t dstRep = (repeat == 1) ? 0 : (uint16_t)dstRepStride;
        uint16_t srcRep = (repeat == 1) ? 0 : (uint16_t)srcRepStride;
        set_va_reg_sb(VA0, dstList);
        set_va_reg_sb(VA1, dstList + 8);
        set_va_reg_sb(VA2, srcList);
        set_va_reg_sb(VA3, srcList + 8);
        if constexpr (sizeof(T) == 2) {
            scatter_vnchwconv_b16(VA0, VA2, (uint8_t)repeat, dstRep, srcRep);
        } else {
            scatter_vnchwconv_b32(VA0, VA2, (uint8_t)repeat, dstRep, srcRep);
        }
    }
}

// ---------------------------------------------------------------------------
// ND DMA (GM -> UB multi-dim strided copy with padding). Struct shapes and the
// SPR/intrinsic sequence are the dav_3510 implementation verbatim (minus CPU
// debug); dim <= 5, b64 rides two b32 lanes via an extra fused axis.
// ---------------------------------------------------------------------------
namespace AscendC {

// Both yield to the CANN originals (same layouts, copied from them) when a
// micro-kernel unit pulled the data-copy interface headers in.
#ifndef ASCENDC_MODULE_STRUCT_DATA_COPY_H
struct NdDmaConfig {
    static constexpr uint16_t unsetPad = 0xffff;
    bool isNearestValueMode = false;
    uint16_t loopLpSize = unsetPad;
    uint16_t loopRpSize = unsetPad;
    bool ascOptimize = false;
};
constexpr NdDmaConfig kDefaultNdDmaConfig = {false, NdDmaConfig::unsetPad, NdDmaConfig::unsetPad,
                                             false};

template <uint8_t dim>
struct MultiCopyLoopInfo {
    static_assert(dim >= 1 && dim <= 5, "MultiCopy dims must be between 1 and 5.");
    uint64_t loopSrcStride[dim] = {0};
    uint32_t loopDstStride[dim] = {0};
    uint32_t loopSize[dim] = {0};
    uint8_t loopLpSize[dim] = {0};
    uint8_t loopRpSize[dim] = {0};
};
#endif

template <uint8_t dim>
using NdDmaLoopInfo = MultiCopyLoopInfo<dim>;

}  // namespace AscendC

__aicore__ inline void NdDmaDci()
{
    nd_dma_dci();
}

template <uint8_t dim, const AscendC::NdDmaConfig& config>
__aicore__ inline void _cce_set_nddma_loop_info(const AscendC::MultiCopyLoopInfo<dim>& params,
                                                const uint8_t idx, uint64_t& padCount,
                                                uint32_t& loopSize, uint64_t& loopStride)
{
    constexpr uint8_t loopEncodingOffset = 16;
    constexpr uint8_t lpEncodingOffset = 16;
    constexpr uint8_t rpEncodingOffset = 8;
    constexpr uint8_t srcStrideEncodingOffset = 20;
    const uint8_t loopLpSize = config.loopLpSize == AscendC::NdDmaConfig::unsetPad
                                   ? params.loopLpSize[idx]
                                   : (uint8_t)config.loopLpSize;
    const uint8_t loopRpSize = config.loopRpSize == AscendC::NdDmaConfig::unsetPad
                                   ? params.loopRpSize[idx]
                                   : (uint8_t)config.loopRpSize;
    padCount |= (uint64_t)(loopLpSize & 0xff) << (loopEncodingOffset * idx - lpEncodingOffset);
    padCount |= (uint64_t)(loopRpSize & 0xff) << (loopEncodingOffset * idx - rpEncodingOffset);
    loopSize = params.loopSize[idx];
    loopStride = (params.loopSrcStride[idx] << srcStrideEncodingOffset) |
                 (uint64_t)(params.loopDstStride[idx] & 0xfffff);
}

template <uint8_t prevDim, uint8_t actualDim, bool hasPad>
__aicore__ inline AscendC::MultiCopyLoopInfo<actualDim> _cce_nddma_fuse_axis(
    const AscendC::MultiCopyLoopInfo<prevDim> params)
{
    AscendC::MultiCopyLoopInfo<actualDim> newParams;
    newParams.loopSize[0] = 2;
    newParams.loopSrcStride[0] = 1;
    newParams.loopDstStride[0] = 1;
    for (uint32_t i = 1; i < actualDim; i++) {
        newParams.loopSize[i] = params.loopSize[i - 1];
        newParams.loopSrcStride[i] = params.loopSrcStride[i - 1] * 2;
        newParams.loopDstStride[i] = params.loopDstStride[i - 1] * 2;
        if constexpr (hasPad) {
            newParams.loopLpSize[i] = params.loopLpSize[i - 1];
            newParams.loopRpSize[i] = params.loopRpSize[i - 1];
        }
    }
    return newParams;
}

template <typename T, uint8_t dim, const AscendC::NdDmaConfig& config = AscendC::kDefaultNdDmaConfig>
__aicore__ inline void GM2UB_ND_DMA(Tensor<T> dst, GlobalTensor<T> src,
                                    const AscendC::NdDmaLoopInfo<dim>& loopInfo, T constantValue)
{
    if ASCEND_IS_AIV {
        static_assert(dim <= 5, "nddma only supports dim <= 5");
        NdDmaDci();
        if constexpr (sizeof(T) == 8) {
            // b64 rides two b32 lanes through a fused innermost axis; only
            // constant-0 padding is representable.
            static_assert(dim <= 4, "cce target: b64 nddma supports dim <= 4");
            auto newParams = _cce_nddma_fuse_axis<dim, dim + 1, true>(loopInfo);
            GM2UB_ND_DMA<uint32_t, dim + 1, config>(dst.template ReinterpretCast<uint32_t>(),
                                                    src.template ReinterpretCast<uint32_t>(),
                                                    newParams, 0u);
            return;
        } else {
            uint32_t loop0Size = loopInfo.loopSize[0];
            uint32_t loop1Size = 1, loop2Size = 1, loop3Size = 1, loop4Size = 1;
            uint64_t padCount = 0;
            uint8_t loop0LeftPad = config.loopLpSize == AscendC::NdDmaConfig::unsetPad
                                       ? loopInfo.loopLpSize[0]
                                       : (uint8_t)config.loopLpSize;
            uint8_t loop0RightPad = config.loopRpSize == AscendC::NdDmaConfig::unsetPad
                                        ? loopInfo.loopRpSize[0]
                                        : (uint8_t)config.loopRpSize;
            uint64_t loop0Stride = (loopInfo.loopSrcStride[0] << 20) |
                                   (uint64_t)(loopInfo.loopDstStride[0] & 0xfffff);
            uint64_t loop1Stride = 0, loop2Stride = 0, loop3Stride = 0, loop4Stride = 0;
            if constexpr (dim > 1) {
                _cce_set_nddma_loop_info<dim, config>(loopInfo, 1, padCount, loop1Size, loop1Stride);
            }
            if constexpr (dim > 2) {
                _cce_set_nddma_loop_info<dim, config>(loopInfo, 2, padCount, loop2Size, loop2Stride);
            }
            if constexpr (dim > 3) {
                _cce_set_nddma_loop_info<dim, config>(loopInfo, 3, padCount, loop3Size, loop3Stride);
            }
            if constexpr (dim > 4) {
                _cce_set_nddma_loop_info<dim, config>(loopInfo, 4, padCount, loop4Size, loop4Stride);
            }
            set_pad_cnt_nddma(padCount);
            set_loop0_stride_nddma(loop0Stride);
            set_loop1_stride_nddma(loop1Stride);
            set_loop2_stride_nddma(loop2Stride);
            set_loop3_stride_nddma(loop3Stride);
            set_loop4_stride_nddma(loop4Stride);
            set_pcie_rd_ctrl(0);
            if constexpr (sizeof(T) == 1) {
                uint8_t pad;
                __builtin_memcpy(&pad, &constantValue, 1);
                set_pad_val_nddma(pad);
                nddma_out_to_ub_b8((__ubuf__ T*)dst.ubuf(), (__gm__ T*)src.ptr(), 0, loop0Size,
                                   loop1Size, loop2Size, loop3Size, loop4Size, loop0LeftPad,
                                   loop0RightPad, !config.isNearestValueMode, 0);
            } else if constexpr (sizeof(T) == 2) {
                uint16_t pad;
                __builtin_memcpy(&pad, &constantValue, 2);
                set_pad_val_nddma(pad);
                nddma_out_to_ub_b16((__ubuf__ T*)dst.ubuf(), (__gm__ T*)src.ptr(), 0, loop0Size,
                                    loop1Size, loop2Size, loop3Size, loop4Size, loop0LeftPad,
                                    loop0RightPad, !config.isNearestValueMode, 0);
            } else {
                uint32_t pad;
                __builtin_memcpy(&pad, &constantValue, 4);
                set_pad_val_nddma(pad);
                nddma_out_to_ub_b32((__ubuf__ T*)dst.ubuf(), (__gm__ T*)src.ptr(), 0, loop0Size,
                                    loop1Size, loop2Size, loop3Size, loop4Size, loop0LeftPad,
                                    loop0RightPad, !config.isNearestValueMode, 0);
            }
        }
    }
}

// ===========================================================================
// Cube family (batch 5). Semantic contract: tensorutils.h's __DAV_C310__
// branches, lowered from AscendC API calls to the bare intrinsics they resolve
// to in CANN 9.2 dav_3510 impl (board-audited call chains recorded in
// agent/references/cce-target/plan.md batch-5 notes). Every body is guarded by
// `if ASCEND_IS_AIC` exactly like the AscendC implementations, so the vec unit
// compiles these templates to empty functions without touching cube-only
// intrinsics.
// ===========================================================================

// Narrow-float dtype aliases. The compiler's language-level names live in
// __clang_cce_types.h (float8_e4m3_t = __fp8e4m3, float4_e2m1x2_t =
// __fp4e2m1x2, hifloat8_t = __hif8, ... -- board-audited); the CANN AscendC
// spellings the emitter uses (fp8_e4m3fn_t, fp4x2_e2m1_t, mx_fp8_*) are CANN
// header typedefs over them, reproduced here. AscendC's mx_* wrappers only
// exist to route LoadData/Mmad overloads, and the CCE dialect routes by shim
// name instead, so plain aliases keep the emitted spellings compiling.
typedef float8_e4m3_t fp8_e4m3fn_t;
typedef float8_e5m2_t fp8_e5m2_t;
typedef float8_e8m0_t fp8_e8m0_t;
typedef float4_e2m1x2_t fp4x2_e2m1_t;
typedef float4_e1m2x2_t fp4x2_e1m2_t;
using mx_fp8_e4m3_t = fp8_e4m3fn_t;
using mx_fp8_e5m2_t = fp8_e5m2_t;

namespace CceInternal {
template <typename A, typename B>
struct IsSame {
    static constexpr bool value = false;
};
template <typename A>
struct IsSame<A, A> {
    static constexpr bool value = true;
};

// L0 load dispatch: the same-name shims take Tensor<T, A2-or-B2> and pick the
// matching intrinsic at compile time. The intrinsic's transpose argument must
// be a compile-time bool ("Bool Const Expr", board diagnostic), so it rides a
// template parameter -- mirroring the literal-1/0 call pairs in dav_3510 impl.
template <bool TRANS, typename T, TPosition P>
__aicore__ inline void L0Load2D(Tensor<T, P> dst, Tensor<T, TPosition::A1> src, int mStart,
                                int kStart, int mStep, int kStep, int srcStride, int dstStride)
{
    static_assert(P == TPosition::A2 || P == TPosition::B2,
                  "L0 load destination must be L0A or L0B");
    if ASCEND_IS_AIC {
        if constexpr (P == TPosition::A2) {
            load_cbuf_to_ca(dst.ca(), src.cbuf(), mStart, kStart, mStep, kStep, srcStride,
                            dstStride, TRANS);
        } else {
            load_cbuf_to_cb(dst.cb(), src.cbuf(), mStart, kStart, mStep, kStep, srcStride,
                            dstStride, TRANS);
        }
    }
}
}  // namespace CceInternal

// L1 NZ -> L0 NZ (no transpose). tensorutils.h C310 branch: LoadData2DParamsV2
// {mStep=ceil(mdst/16), kStep=ceil(ndst/C0), srcStride=ceil(msrc/16),
//  dstStride=ceil(mdst/16)} -> the 9-arg plain-struct intrinsic form.
template <typename T, TPosition P>
__aicore__ inline void L0NZ2NZ(Tensor<T, P> dst, Tensor<T, TPosition::A1> src, int mdst, int ndst,
                               int msrc, int nsrc)
{
    int C0 = 32 / sizeof(T);
    CceInternal::L0Load2D<false>(dst, src, 0, 0, (mdst + 15) / 16, (ndst + C0 - 1) / C0,
                                 (msrc + 15) / 16, (mdst + 15) / 16);
}

// L1 NZ -> L0 ZN (transposing load). dstStride switches to ceil(ndst/16).
template <typename T, TPosition P>
__aicore__ inline void L0NZ2ZN(Tensor<T, P> dst, Tensor<T, TPosition::A1> src, int mdst, int ndst,
                               int msrc, int nsrc)
{
    int C0 = 32 / sizeof(T);
    CceInternal::L0Load2D<true>(dst, src, 0, 0, (mdst + 15) / 16, (ndst + C0 - 1) / C0,
                                (msrc + 15) / 16, (ndst + 15) / 16);
}

// The six loads that are silent no-ops in tensorutils.h's __DAV_C310__ branches
// (empty #elif bodies). The a5 handler dispatch never emits them; if a future
// dispatch change reaches one, refuse to reproduce the silence.
#define _CCE_A5_NOOP_LOAD(NAME)                                                              \
    template <typename T, TPosition P1, TPosition P2>                                        \
    __aicore__ inline void NAME(Tensor<T, P1>, Tensor<T, P2>, int, int, int, int)            \
    {                                                                                        \
        static_assert(sizeof(T) == 0,                                                        \
                      #NAME " is a silent no-op on a5 (empty __DAV_C310__ branch in "        \
                            "tensorutils.h); the cce target refuses to emit it");            \
    }
_CCE_A5_NOOP_LOAD(L0NZ2ZZ)
_CCE_A5_NOOP_LOAD(L0NZ2NN)
_CCE_A5_NOOP_LOAD(L0ZZ2ZZ)
_CCE_A5_NOOP_LOAD(L0ZZ2NZ)
_CCE_A5_NOOP_LOAD(L0ZZ2NN)
_CCE_A5_NOOP_LOAD(L0ZZ2ZN)
#undef _CCE_A5_NOOP_LOAD

// MX (scaled fp8/fp4) L1 -> L0 loads: the data fractal goes through the plain
// 9-arg load (fp4 via the _s4 form), then the e8m0 scale plane through the
// *_mx intrinsic at dataAddr/16 (the fixed L0<->L0MX address mapping).
namespace CceInternal {
template <typename T>
struct IsFp4 {
    static constexpr bool value =
        IsSame<T, fp4x2_e2m1_t>::value || IsSame<T, fp4x2_e1m2_t>::value;
};

template <bool TRANS, typename T, typename TMx, TPosition P>
__aicore__ inline void L0LoadMx(Tensor<T, P> dst, Tensor<T, TPosition::A1> src,
                                Tensor<TMx, TPosition::A1> srcMx, int mStep, int kStep,
                                int srcStride, int dstStride, int mxXStep,
                                int mxYStep, int mxSrcStride, int mxDstStride)
{
    static_assert(P == TPosition::A2 || P == TPosition::B2,
                  "MX L0 load destination must be L0A or L0B");
    if ASCEND_IS_AIC {
        if constexpr (P == TPosition::A2) {
            if constexpr (IsFp4<T>::value) {
                load_cbuf_to_ca_s4(dst.ca(), src.cbuf(), 0, 0, mStep, kStep, srcStride, dstStride,
                                   TRANS);
            } else {
                load_cbuf_to_ca(dst.ca(), src.cbuf(), 0, 0, mStep, kStep, srcStride, dstStride,
                                TRANS);
            }
            load_cbuf_to_ca_mx(dst.GetPhyAddr(0) / 16, (__cbuf__ void*)((__cbuf__ fp8_e8m0_t*)srcMx.GetPhyAddr(0)), 0, 0,
                               mxXStep, mxYStep, mxSrcStride, mxDstStride);
        } else {
            if constexpr (IsFp4<T>::value) {
                load_cbuf_to_cb_s4(dst.cb(), src.cbuf(), 0, 0, mStep, kStep, srcStride, dstStride,
                                   TRANS);
            } else {
                load_cbuf_to_cb(dst.cb(), src.cbuf(), 0, 0, mStep, kStep, srcStride, dstStride,
                                TRANS);
            }
            load_cbuf_to_cb_mx(dst.GetPhyAddr(0) / 16, (__cbuf__ void*)((__cbuf__ fp8_e8m0_t*)srcMx.GetPhyAddr(0)), 0, 0,
                               mxXStep, mxYStep, mxSrcStride, mxDstStride);
        }
    }
}
}  // namespace CceInternal

// tensorutils.h L0NZ2NZ_MX: derived steps, no transpose; the scale plane packs
// two C0 groups per e8m0 column.
template <typename TDst, typename TSrc, typename TMx, TPosition P>
__aicore__ inline void L0NZ2NZ_MX(Tensor<TDst, P> dst, Tensor<TSrc, TPosition::A1> src,
                                  Tensor<TMx, TPosition::A1> srcMx, int mdst, int ndst, int msrc,
                                  int nsrc)
{
    int C0 = 32 / sizeof(TSrc);
    int mStep = CeilDiv(mdst, 16);
    int kStep = CeilDiv(ndst, C0);
    int dataSrcStride = CeilDiv(msrc, 16);
    int dataDstStride = CeilDiv(mdst, 16);
    int mxKStep = CeilDiv(ndst, C0 * 2);
    int mxSrcStride = CeilDiv(nsrc, C0 * 2);
    CceInternal::L0LoadMx<false>(dst.template ReinterpretCast<TSrc>(), src, srcMx, mStep, kStep,
                                 dataSrcStride, dataDstStride, mStep, mxKStep, mxSrcStride, mxKStep);
}

template <typename TDst, typename TSrc, typename TMx, TPosition P>
__aicore__ inline void L0NZ2ZN_MX(Tensor<TDst, P> dst, Tensor<TSrc, TPosition::A1> src,
                                  Tensor<TMx, TPosition::A1> srcMx, int mdst, int ndst, int msrc,
                                  int nsrc)
{
    int C0 = 32 / sizeof(TSrc);
    int mStep = CeilDiv(mdst, 16);
    int kStep = CeilDiv(ndst, C0);
    int dataSrcStride = CeilDiv(msrc, 16);
    int dataDstStride = CeilDiv(ndst, 16);
    int mxXStep = CeilDiv(ndst, 16);
    int mxKStep = CeilDiv(mdst, C0 * 2);
    int mxSrcStride = CeilDiv(msrc, C0 * 2);
    CceInternal::L0LoadMx<true>(dst.template ReinterpretCast<TSrc>(), src, srcMx, mStep, kStep,
                                dataSrcStride, dataDstStride, mxXStep, mxKStep, mxSrcStride, mxKStep);
}

// L1 NC1HWC0 fmap -> L0A img2col window (tensorutils.h __DAV_C310__ branch).
// Three registers first -- FMATRIX (l1H/l1W/pads), PADDING (value 0), and the
// load3d repeat SPR -- then one C0 fractal per img2colv2 call, walking kStartPt
// by C0 and the L0A dst by one K fractal. The repeat SPR merges what AscendC
// splits across SetLoadDataRepeat (software state) and SetLoadDataRepeatStride
// (dstStride |= ceil(mExt/16) << 32, enTranspose=false here).
template <typename T>
__aicore__ inline void L12L0A_IMG2COL(Tensor<T, TPosition::A2> dst, Tensor<T, TPosition::A1> src,
                                      int h, int w, int c, int kh, int kw, int padL, int padR,
                                      int padT, int padB, int strideH, int strideW, int dilationH,
                                      int dilationW, int k0, int m0, int kExt, int mExt)
{
    if ASCEND_IS_AIC {
        uint64_t regFMatrix = 0;
        regFMatrix |= (uint64_t)(w & 0xFFFF);
        regFMatrix |= (uint64_t)(h & 0xFFFF) << 16;
        regFMatrix |= (uint64_t)(padL & 0xFF) << 32;
        regFMatrix |= (uint64_t)(padR & 0xFF) << 40;
        regFMatrix |= (uint64_t)(padT & 0xFF) << 48;
        regFMatrix |= (uint64_t)(padB & 0xFF) << 56;
        set_fmatrix(regFMatrix);
        set_padding(0);  // padValue fixed 0 (Load3DSetPaddingCal bitcode of (T)0)
        int C0 = 32 / sizeof(T);
        int dstKFracStride = ((mExt + 15) / 16 * 16) * C0;
        int nChunk = (kExt + C0 - 1) / C0;
        // repeatStride=0 | repeatTime=1 << 16 | repeatMode=0 << 24 |
        // dstStride=ceil(mExt/16) << 32 (the enTranspose=false leg).
        uint64_t rptConfig = ((uint64_t)1 << 16) | ((uint64_t)((mExt + 15) / 16) << 32);
        for (int i = 0; i < nChunk; i++) {
            set_l3d_rpt(rptConfig);
            img2colv2_cbuf_to_ca((__ca__ T*)dst.GetPhyAddr(i * dstKFracStride), src.cbuf(),
                                 (uint16_t)C0, (uint16_t)mExt, (uint16_t)(k0 + i * C0),
                                 (uint16_t)m0, (uint8_t)strideW, (uint8_t)strideH, (uint8_t)kw,
                                 (uint8_t)kh, (uint8_t)dilationW, (uint8_t)dilationH, false, false,
                                 false, false, (uint16_t)c);
        }
    }
}

// L1 bias row -> C2 bias table (tensorutils.h LoadBias2C2 formula). Same-width
// entries occupy two 16-bit C2 slots (even burst), narrow sources one slot.
// convControl (board-audited 3510 intf dispatch): same dtype or bf16->float =
// false, half->float = true; everything else is unsupported.
template <typename TDst, typename TSrc>
__aicore__ inline void L1_TO_BT(Tensor<TDst, TPosition::C2> dstC2, Tensor<TSrc, TPosition::A1> srcL1,
                                int n)
{
    static_assert(CceInternal::IsSame<TDst, TSrc>::value ||
                      (CceInternal::IsSame<TSrc, bfloat16_t>::value &&
                       CceInternal::IsSame<TDst, float>::value) ||
                      (CceInternal::IsSame<TSrc, half>::value &&
                       CceInternal::IsSame<TDst, float>::value),
                  "L1_TO_BT: dav-3510 supports same-dtype, bf16->float and half->float only");
    if ASCEND_IS_AIC {
        constexpr int oneDataLen = (sizeof(TDst) == sizeof(TSrc)) ? 2 : 1;
        uint16_t lenBurst = (uint16_t)(((n * oneDataLen * 2) + 31) / 32);
        if (sizeof(TDst) == sizeof(TSrc)) {
            lenBurst = (uint16_t)(((lenBurst + 1) / 2) * 2);
        }
        constexpr bool convControl =
            CceInternal::IsSame<TSrc, half>::value && CceInternal::IsSame<TDst, float>::value;
        copy_cbuf_to_bt(dstC2.GetPhyAddr(0), srcL1.cbuf(), convControl, (uint16_t)1, lenBurst,
                        (uint16_t)0, (uint16_t)0);
    }
}

// C = (init ? 0 : C) + A@B. tensorutils.h MMAD: m is ceil16'd, everything else
// passes through; the bare mad's trailing flags are the MmadParams defaults
// (disableGemv=false, cmatrixSource=false).
template <typename T1, typename T2, typename T3>
__aicore__ inline void MMAD(Tensor<T1, TPosition::CO1> dst, Tensor<T2, TPosition::A2> src0,
                            Tensor<T3, TPosition::B2> src1, uint16_t m, uint16_t k, uint16_t n,
                            bool cmatrixInitVal, uint8_t unitFlag = 0)
{
    if ASCEND_IS_AIC {
        mad(dst.cc(), src0.ca(), src1.cb(), (uint16_t)((m + 15) / 16 * 16), k, n, unitFlag, false,
            false, cmatrixInitVal);
    }
}

// C = bias + A@B on the is_init tile. The bare mad carries the bias-table
// address in Xd[63:32] next to the L0C address in Xd[31:0] (dav_3510 MmadCal),
// with cmatrixSource=1 and cmatrixInitVal forced 0.
template <typename T1, typename T2, typename T3, typename TB>
__aicore__ inline void MMAD_BIAS(Tensor<T1, TPosition::CO1> dst, Tensor<T2, TPosition::A2> src0,
                                 Tensor<T3, TPosition::B2> src1, Tensor<TB, TPosition::C2> bias,
                                 uint16_t m, uint16_t k, uint16_t n, uint8_t unitFlag = 0)
{
    if ASCEND_IS_AIC {
        uint64_t xd = (dst.GetPhyAddr(0) & 0xffffffffULL) | ((bias.GetPhyAddr(0) & 0xffffffffULL) << 32);
        mad((__cc__ T1*)xd, src0.ca(), src1.cb(), (uint16_t)((m + 15) / 16 * 16), k, n, unitFlag,
            false, true, false);
    }
}

namespace CceInternal {
template <typename T>
struct IsMxOperand {
    static constexpr bool value = IsSame<T, mx_fp8_e4m3_t>::value ||
                                  IsSame<T, mx_fp8_e5m2_t>::value || IsFp4<T>::value;
};
}  // namespace CceInternal

// MX matmul: mad_mx over fp8/fp4 operands whose per-block e8m0 scales live in
// the L0MX planes loaded by L0NZ2NZ_MX/L0NZ2ZN_MX. Type gate mirrors
// tensorutils.h MMAD_MX.
template <typename T1, typename T2, typename T3>
__aicore__ inline void MMAD_MX(Tensor<T1, TPosition::CO1> dst, Tensor<T2, TPosition::A2> src0,
                               Tensor<T3, TPosition::B2> src1, uint16_t m, uint16_t k, uint16_t n,
                               bool cmatrixInitVal)
{
    static_assert(CceInternal::IsSame<T1, float>::value, "MMAD_MX requires float L0C destination");
    static_assert(CceInternal::IsMxOperand<T2>::value && CceInternal::IsMxOperand<T3>::value,
                  "MMAD_MX requires MX FP8 or FP4 sources");
    if ASCEND_IS_AIC {
        mad_mx(dst.cc(), src0.ca(), src1.cb(), (uint16_t)((m + 15) / 16 * 16), k, n, (uint8_t)0,
               false, false, cmatrixInitVal);
    }
}

template <typename T1, typename T2, typename T3, typename TB>
__aicore__ inline void MMAD_MX_BIAS(Tensor<T1, TPosition::CO1> dst, Tensor<T2, TPosition::A2> src0,
                                    Tensor<T3, TPosition::B2> src1, Tensor<TB, TPosition::C2> bias,
                                    uint16_t m, uint16_t k, uint16_t n)
{
    static_assert(CceInternal::IsSame<T1, float>::value,
                  "MMAD_MX_BIAS requires float L0C destination");
    static_assert(CceInternal::IsMxOperand<T2>::value && CceInternal::IsMxOperand<T3>::value,
                  "MMAD_MX_BIAS requires MX FP8 or FP4 sources");
    if ASCEND_IS_AIC {
        uint64_t xd = (dst.GetPhyAddr(0) & 0xffffffffULL) | ((bias.GetPhyAddr(0) & 0xffffffffULL) << 32);
        mad_mx((__cc__ T1*)xd, src0.ca(), src1.cb(), (uint16_t)((m + 15) / 16 * 16), k, n,
               (uint8_t)0, false, true, false);
    }
}

// ---------------------------------------------------------------------------
// L0C outbound stores (fixpipe). QuantMode_t / QuantMode_post / the quant-mode
// enumerators (NoQuant, F322F16, ..., QF322*_PRE) come from the compiler's own
// cce_aicore_intrinsics.h -- no redefinition here. The AscendC call chain
// (dav_3510 FixpipeL0C2*Impl) is: LOOP3/CHANNEL SPRs for the ND/DN layouts,
// set_quant_pre for scalar-quant modes, a PIPE_FIX barrier, then one
// copy_matrix_cc_to_{gm,ub,cbuf}.
// ---------------------------------------------------------------------------
namespace CceInternal {
template <typename T>
struct IsIntegral {
    static constexpr bool value =
        IsSame<T, int8_t>::value || IsSame<T, uint8_t>::value || IsSame<T, int16_t>::value ||
        IsSame<T, uint16_t>::value || IsSame<T, int32_t>::value || IsSame<T, uint32_t>::value ||
        IsSame<T, int64_t>::value || IsSame<T, uint64_t>::value;
};
template <typename T>
struct IsSignedInt {
    static constexpr bool value =
        IsSame<T, int8_t>::value || IsSame<T, int16_t>::value || IsSame<T, int32_t>::value ||
        IsSame<T, int64_t>::value;
};

__aicore__ inline bool IsScalarQuantMode(QuantMode_t quantPre)
{
    return (quantPre == DEQF16 || quantPre == QF322B8_PRE || quantPre == REQ8 ||
            quantPre == QS322BF16_PRE || quantPre == QF322F16_PRE || quantPre == QF322BF16_PRE ||
            quantPre == QF322FP8_PRE || quantPre == QF322HIF8_PRE ||
            quantPre == QF322HIF8_PRE_HYBRID || quantPre == QF322F32_PRE);
}
}  // namespace CceInternal

// Pack a fixpipe scalar-quant deqScalar (bit layout shared with a2/V220,
// a5-validated through tensorutils.h): [31:13] fp32 scale top bits,
// [45:37] signed int9 offset, [46] signed-saturation (set by the caller).
__aicore__ inline uint64_t PackDeqScalar(float scale, int offset)
{
    union {
        float f;
        uint32_t u;
    } cvt;
    cvt.f = scale;
    uint64_t deq = (uint64_t)(cvt.u & 0xFFFFE000u);
    deq |= ((uint64_t)((uint32_t)offset & 0x1FFu)) << 37;
    return deq;
}

// Fixpipe scalar quant MODE + packed deqScalar from the (dst T, L0C-src T2)
// dtype pair -- a verbatim port of tensorutils.h ResolveFixpipeQuant with the
// C310 branches always on (this header is a5-only).
template <typename T, typename T2>
__aicore__ inline void ResolveFixpipeQuant(QuantMode_t& q, uint64_t& deqScalar, float scale,
                                           int offset, bool scaledQuant, bool hif8Hybrid)
{
    using namespace CceInternal;
    deqScalar = 0;
    if constexpr (IsSame<T, float>::value && IsSame<T2, float>::value) {
        if (scaledQuant) {
            q = QF322F32_PRE;
            deqScalar = PackDeqScalar(scale, 0);
        } else {
            q = NoQuant;
        }
    } else if constexpr (IsSame<T, half>::value && IsSame<T2, float>::value) {
        if (scaledQuant) {
            q = QF322F16_PRE;
            deqScalar = PackDeqScalar(scale, 0);
        } else {
            q = F322F16;
        }
    } else if constexpr (IsSame<T, bfloat16_t>::value && IsSame<T2, float>::value) {
        if (scaledQuant) {
            q = QF322BF16_PRE;
            deqScalar = PackDeqScalar(scale, 0);
        } else {
            q = F322BF16;
        }
    } else if constexpr (IsSame<T, bfloat16_t>::value && IsIntegral<T2>::value) {
        q = QS322BF16_PRE;
        deqScalar = PackDeqScalar(scale, 0);
    } else if constexpr (IsSame<T, half>::value && IsIntegral<T2>::value) {
        q = DEQF16;
        deqScalar = PackDeqScalar(scale, 0);
    } else if constexpr (sizeof(T) == 1 && IsIntegral<T>::value && IsSame<T2, float>::value) {
        q = QF322B8_PRE;
        deqScalar = PackDeqScalar(scale, offset);
        if constexpr (IsSignedInt<T>::value) {
            deqScalar |= (1ULL << 46);
        }
    } else if constexpr (sizeof(T) == 1 && IsIntegral<T>::value && IsIntegral<T2>::value) {
        q = REQ8;
        deqScalar = PackDeqScalar(scale, offset);
        if constexpr (IsSignedInt<T>::value) {
            deqScalar |= (1ULL << 46);
        }
    } else if constexpr (IsSame<T, fp8_e4m3fn_t>::value && IsSame<T2, float>::value) {
        q = QF322FP8_PRE;
        deqScalar = PackDeqScalar(scale, 0);
    } else if constexpr (IsSame<T, hifloat8_t>::value && IsSame<T2, float>::value) {
        q = hif8Hybrid ? QF322HIF8_PRE_HYBRID : QF322HIF8_PRE;
        deqScalar = PackDeqScalar(scale, 0);
    } else {
        q = NoQuant;
    }
}

// L0C [m, n] -> GM ND rows (NZ2ND). LOOP3 carries the Nz2NdParams defaults
// {ndNum=1, srcNdStride=0, dstNdStride=0}; dstStride N is in ELEMENTS.
template <typename T, typename T2>
__aicore__ inline void L0C2GM_NZ2ND(GlobalTensor<T> dst, Tensor<T2, TPosition::CO1> src, int m,
                                    int n, int N, int nz_M, bool reluEn, float scale = 1.0f,
                                    int offset = 0, bool scaledQuant = false,
                                    bool hif8Hybrid = false)
{
    if ASCEND_IS_AIC {
        QuantMode_t q;
        uint64_t deqScalar;
        ResolveFixpipeQuant<T, T2>(q, deqScalar, scale, offset, scaledQuant, hif8Hybrid);
        set_loop3_para((uint64_t)1);  // dstNdStride 0 << 32 | srcNdStride 0 << 16 | ndNum 1
        if (CceInternal::IsScalarQuantMode(q)) {
            set_quant_pre(deqScalar);
        }
        pipe_barrier(PIPE_FIX);
        copy_matrix_cc_to_gm(dst.ptr(), src.cc(), 0, (uint16_t)n, (uint16_t)m, (uint32_t)N,
                             (uint16_t)((nz_M + 15) / 16 * 16), 0, 0, 0, (uint64_t)q,
                             (uint8_t)reluEn, false, true, (uint64_t)NoConv, 0, false, false, 0,
                             false, false, false, false, false, false);
    }
}

// L0C [m, n] -> GM kept NZ: dstStride = strip-to-strip mPad*16 ELEMENTS
// (C310 element convention), no LOOP3 (NZ format has no loop3 leg).
template <typename T, typename T2>
__aicore__ inline void L0C2GM_NZ2NZ(GlobalTensor<T> dst, Tensor<T2, TPosition::CO1> src, int m,
                                    int n, int mPad, int nz_M, bool reluEn = false,
                                    float scale = 1.0f, int offset = 0, bool scaledQuant = false,
                                    bool hif8Hybrid = false)
{
    if ASCEND_IS_AIC {
        QuantMode_t q;
        uint64_t deqScalar;
        ResolveFixpipeQuant<T, T2>(q, deqScalar, scale, offset, scaledQuant, hif8Hybrid);
        if (CceInternal::IsScalarQuantMode(q)) {
            set_quant_pre(deqScalar);
        }
        pipe_barrier(PIPE_FIX);
        copy_matrix_cc_to_gm(dst.ptr(), src.cc(), 0, (uint16_t)n, (uint16_t)m,
                             (uint32_t)(mPad * 16), (uint16_t)((nz_M + 15) / 16 * 16), 0, 0, 0,
                             (uint64_t)q, (uint8_t)reluEn, false, false, (uint64_t)NoConv, 0,
                             false, false, 0, false, false, false, false, false, false);
    }
}

// L0C [m, n] -> GM transposed DN plane (NZ2DN / COLUMN_MAJOR). Nz2DnParams
// {1, 0, 0, 1}: LOOP3 = 1, CHANNEL = srcNzC0Stride 1 << 48 (a zero C0 stride
// pins the source m-walk to row 0 -- tensorutils.h note, Ascend950-verified).
template <typename T, typename T2>
__aicore__ inline void L0C2GM_NZ2DN(GlobalTensor<T> dst, Tensor<T2, TPosition::CO1> src, int m,
                                    int n, int M_dst, int nz_M, bool reluEn = false,
                                    float scale = 1.0f, int offset = 0, bool scaledQuant = false,
                                    bool hif8Hybrid = false, uint8_t unitFlag = 0)
{
    if ASCEND_IS_AIC {
        QuantMode_t q;
        uint64_t deqScalar;
        ResolveFixpipeQuant<T, T2>(q, deqScalar, scale, offset, scaledQuant, hif8Hybrid);
        set_loop3_para((uint64_t)1);  // dstDnMatrixStride 0 << 32 | srcNzMatrixStride 0 << 16 | dnNum 1
        set_channel_para((uint64_t)1 << 48);  // srcNzC0Stride = 1
        if (CceInternal::IsScalarQuantMode(q)) {
            set_quant_pre(deqScalar);
        }
        pipe_barrier(PIPE_FIX);
        copy_matrix_cc_to_gm(dst.ptr(), src.cc(), 0, (uint16_t)n, (uint16_t)m, (uint32_t)M_dst,
                             (uint16_t)((nz_M + 15) / 16 * 16), 0, 0, unitFlag, (uint64_t)q,
                             (uint8_t)reluEn, false, false, (uint64_t)NoConv, 0, false, false, 0,
                             false, false, false, false, false, true);
    }
}

// L0C -> L1 (tensorutils.h C310 branch, verbatim intrinsic form). fp32->fp32
// takes the channel-split leg: dstStride in C0=8 rows (dst_M ceil16 * 8) with
// isChannelSplit=true; every other pair uses dst_M ceil16 * 16 and a plain
// cast mode. No relu support yet (tensorutils.h note kept).
template <typename T, typename T2>
__aicore__ inline void L0C2L1(Tensor<T, TPosition::A1> dst, Tensor<T2, TPosition::CO1> src, int m,
                              int n, int dst_M, int nz_M, bool reluEn)
{
    if ASCEND_IS_AIC {
        QuantMode_t q;
        if constexpr (CceInternal::IsSame<T, float>::value && CceInternal::IsSame<T2, float>::value) {
            q = NoQuant;
        } else if constexpr (CceInternal::IsSame<T, half>::value &&
                             CceInternal::IsSame<T2, float>::value) {
            q = F322F16;
        } else if constexpr (CceInternal::IsSame<T, bfloat16_t>::value &&
                             CceInternal::IsSame<T2, float>::value) {
            q = F322BF16;
        } else {
            q = NoQuant;
        }
        if constexpr (CceInternal::IsSame<T, float>::value && CceInternal::IsSame<T2, float>::value) {
            copy_matrix_cc_to_cbuf(dst.cbuf(), src.cc(), 0, (uint16_t)n, (uint16_t)m,
                                   (uint32_t)((dst_M + 15) / 16 * 16 * 8),
                                   (uint16_t)((nz_M + 15) / 16 * 16), 0, 0, 0, NoQuant,
                                   (uint8_t)reluEn, true, false, 0, 0, false, false, 0, false,
                                   false, false, false, false, false);
        } else {
            copy_matrix_cc_to_cbuf(dst.cbuf(), src.cc(), 0, (uint16_t)n, (uint16_t)m,
                                   (uint32_t)((dst_M + 15) / 16 * 16 * 16),
                                   (uint16_t)((nz_M + 15) / 16 * 16), 0, 0, 0, q,
                                   (uint8_t)reluEn, false, false, 0, 0, false, false, 0, false,
                                   false, false, false, false, false);
        }
    }
}

// L0C -> UB (NZ2ND, a5-only). copy_matrix_cc_to_ub carries dualDstCtl /
// subBlockId in the two slots where the GM form has cacheMode; quant dispatch
// shared with L0C2GM_NZ2ND.
template <typename T, typename T2>
__aicore__ inline void L0C2UB_NZ2ND(Tensor<T> dst, Tensor<T2, TPosition::CO1> src, int m, int n,
                                    int N, int nz_M, int dualMode, bool subBlkId,
                                    bool reluEn = false, float scale = 1.0f, int offset = 0,
                                    bool scaledQuant = false, bool hif8Hybrid = false)
{
    if ASCEND_IS_AIC {
        QuantMode_t q;
        uint64_t deqScalar;
        ResolveFixpipeQuant<T, T2>(q, deqScalar, scale, offset, scaledQuant, hif8Hybrid);
        set_loop3_para((uint64_t)1);
        if (CceInternal::IsScalarQuantMode(q)) {
            set_quant_pre(deqScalar);
        }
        pipe_barrier(PIPE_FIX);
        copy_matrix_cc_to_ub(dst.ubuf(), src.cc(), 0, (uint16_t)n, (uint16_t)m, (uint32_t)N,
                             (uint16_t)((nz_M + 15) / 16 * 16), (uint8_t)dualMode,
                             (bool)subBlkId, 0, 0, (uint64_t)q, (uint8_t)reluEn, false, true,
                             (uint64_t)NoConv, 0, false, false, 0, false, false, false, false,
                             false, false);
    }
}

// ---------------------------------------------------------------------------
// InitConstValue: fill L1 with a constant through the MTE2 matrix-init
// intrinsic. repeatBit = blockNum << 16 | dstGap << 32 | repeatTimes; the
// value lane is dtype-routed exactly like dav_3510 InitConstValueCal.
// ---------------------------------------------------------------------------
template <typename T>
struct InitConstValueParams {
    uint16_t repeatTimes = 0;
    uint16_t blockNum = 0;
    uint16_t dstGap = 0;
    T initValue = 0;
};

template <typename T>
__aicore__ inline void InitConstValue(Tensor<T, TPosition::A1> dst,
                                      const InitConstValueParams<T>& params)
{
    if ASCEND_IS_AIC {
        int64_t repeatBit = ((uint64_t)params.blockNum << 16) | ((uint64_t)params.dstGap << 32) |
                            (uint64_t)params.repeatTimes;
        if constexpr (CceInternal::IsSame<T, bfloat16_t>::value) {
            create_cbuf_matrix_bf16(dst.cbuf(), repeatBit, params.initValue);
        } else if constexpr (CceInternal::IsSame<T, half>::value ||
                             CceInternal::IsSame<T, uint32_t>::value) {
            create_cbuf_matrix(dst.cbuf(), repeatBit, params.initValue);
        } else if constexpr (CceInternal::IsSame<T, int16_t>::value ||
                             CceInternal::IsSame<T, uint16_t>::value) {
            half hv;
            uint16_t raw = (uint16_t)params.initValue;
            __builtin_memcpy(&hv, &raw, 2);
            create_cbuf_matrix(dst.cbuf(), repeatBit, hv);
        } else if constexpr (CceInternal::IsSame<T, float>::value ||
                             CceInternal::IsSame<T, int32_t>::value) {
            uint32_t raw;
            __builtin_memcpy(&raw, &params.initValue, 4);
            create_cbuf_matrix(dst.cbuf(), repeatBit, raw);
        } else {
            static_assert(sizeof(T) == 0, "InitConstValue: unsupported dtype on dav-3510");
        }
    }
}

// ===========================================================================
// SIMT (@simt) kernels (batch 8). The emitted surface is twelve Simt::*
// symbols (VF_CALL/Dim3, four index getters, five atomics, ThreadBarrier,
// Ffs). CANN's AscendC::Simt wrappers are one-liners over the compiler's
// CUDA-style SIMT layer (__clang_cce_simt*.h: threadIdx/blockDim/blockIdx/
// gridDim, the atomicAdd family, __sync_workitems, __ffs, cce::dim3 and
// cce::async_invoke -- itself one SPR write of the block geometry plus a
// direct call, gated on __DAV_VEC__), so this shim sits on that layer
// directly instead of including CANN's simt_api headers. Semantics
// transcribed from CANN 9.2 asc/impl/simt_api/cpp/dav_3510/
// kernel_simt_{common,atomic,warp_level,math}_impl.h and
// asc/include/simt_api/cpp/kernel_simt_utils.h; deviations are commented at
// the definition. SIMT-callable bodies carry __simt_callee__ exactly like
// CANN's __SIMT_DEVICE_FUNCTIONS_DECL__.
// ===========================================================================
#if defined(__CCE_SIMT_KERNEL__)
namespace Simt {

using Dim3 = cce::dim3;

// CANN gates the launch on SPLIT_CORE_VEC (a vec-unit build macro); the
// observable behaviour is "launch on the vec unit, empty elsewhere", which
// the unit's own arch macro expresses directly.
template <auto funcPtr, typename... Args>
__aicore__ inline void VF_CALL(Dim3 threadNums, Args&&... args)
{
#if defined(__DAV_VEC__)
    cce::async_invoke<funcPtr>(threadNums, args...);
#endif
}

template <int32_t dim = 0>
__simt_callee__ inline uint32_t GetThreadIdx()
{
    static_assert(dim >= 0 && dim <= 2, "dim is out of range [0, 2]");
    if constexpr (dim == 0) {
        return threadIdx.x;
    } else if constexpr (dim == 1) {
        return threadIdx.y;
    }
    return threadIdx.z;
}

template <int32_t dim = 0>
__simt_callee__ inline uint32_t GetThreadNum()
{
    static_assert(dim >= 0 && dim <= 2, "dim is out of range [0, 2]");
    if constexpr (dim == 0) {
        return blockDim.x;
    } else if constexpr (dim == 1) {
        return blockDim.y;
    }
    return blockDim.z;
}

__simt_callee__ inline uint32_t GetBlockIdx() { return blockIdx.x; }

__simt_callee__ inline uint32_t GetBlockNum() { return gridDim.x; }

__simt_callee__ inline void ThreadBarrier() { __sync_workitems(); }

__simt_callee__ inline int32_t Ffs(int32_t x) { return __ffs(x); }
__simt_callee__ inline int32_t Ffs(int64_t x) { return __ffs(static_cast<long long>(x)); }

__simt_callee__ inline int32_t WarpAllSync(int32_t predicate) { return __all(predicate); }
__simt_callee__ inline int32_t WarpAnySync(int32_t predicate) { return __any(predicate); }
__simt_callee__ inline uint32_t WarpBallotSync(int32_t predicate) { return __ballot(predicate); }
__simt_callee__ inline uint32_t WarpActiveMask() { return __activemask(); }

template <typename T>
__simt_callee__ inline T WarpShflSync(T value, int32_t source, int32_t width = 32)
{
    return __shfl(value, source, width);
}

template <typename T>
__simt_callee__ inline T WarpShflUpSync(T value, uint32_t delta, int32_t width = 32)
{
    return __shfl_up(value, delta, width);
}

template <typename T>
__simt_callee__ inline T WarpShflDownSync(T value, uint32_t delta, int32_t width = 32)
{
    return __shfl_down(value, delta, width);
}

template <typename T>
__simt_callee__ inline T WarpShflXorSync(T value, int32_t mask, int32_t width = 32)
{
    return __shfl_xor(value, mask, width);
}

template <typename T>
__simt_callee__ inline T WarpReduceAddSync(T value) { return __reduce_add(value); }
template <typename T>
__simt_callee__ inline T WarpReduceMaxSync(T value) { return __reduce_max(value); }
template <typename T>
__simt_callee__ inline T WarpReduceMinSync(T value) { return __reduce_min(value); }

namespace SimtInternal {
template <typename T, typename... Args>
inline constexpr bool IsAnyOf = (CceInternal::IsSame<T, Args>::value || ...);
}  // namespace SimtInternal

// Atomics: return-old for the dtypes whose hardware op returns it, otherwise
// fire-and-forget plus a (non-atomic) readback -- the CANN dispatch verbatim.
// Deviation: the GM support lists drop half2/bfloat16x2_t -- EasyASC has no
// paired dtype, so that branch is unreachable from any emission.
template <typename T>
__simt_callee__ inline T AtomicAdd(__ubuf__ T* address, T val)
{
    if constexpr (SimtInternal::IsAnyOf<T, int32_t, uint32_t, float>) {
        return atomicAdd(address, val);
    } else {
        atomicAdd(address, val);
        return *address;
    }
}

template <typename T>
__simt_callee__ inline T AtomicAdd(__gm__ T* address, T val)
{
    if constexpr (SimtInternal::IsAnyOf<T, int32_t, uint32_t, int64_t, uint64_t, float>) {
        return atomicAdd(address, val);
    } else {
        atomicAdd(address, val);
        return *address;
    }
}

template <typename T>
__simt_callee__ inline T AtomicSub(__ubuf__ T* address, T val)
{
    if constexpr (SimtInternal::IsAnyOf<T, int32_t, uint32_t, float>) {
        return atomicSub(address, val);
    } else {
        atomicAdd(address, -val);
        return *address;
    }
}

template <typename T>
__simt_callee__ inline T AtomicSub(__gm__ T* address, T val)
{
    if constexpr (SimtInternal::IsAnyOf<T, int32_t, uint32_t, int64_t, uint64_t, float>) {
        return atomicSub(address, val);
    } else {
        atomicAdd(address, -val);
        return *address;
    }
}

template <typename T>
__simt_callee__ inline T AtomicMax(__ubuf__ T* address, T val)
{
    if constexpr (SimtInternal::IsAnyOf<T, int32_t, uint32_t, float>) {
        return atomicMax(address, val);
    } else {
        atomicMax(address, val);
        return *address;
    }
}

template <typename T>
__simt_callee__ inline T AtomicMax(__gm__ T* address, T val)
{
    if constexpr (SimtInternal::IsAnyOf<T, int32_t, uint32_t, int64_t, uint64_t, float>) {
        return atomicMax(address, val);
    } else {
        atomicMax(address, val);
        return *address;
    }
}

template <typename T>
__simt_callee__ inline T AtomicMin(__ubuf__ T* address, T val)
{
    if constexpr (SimtInternal::IsAnyOf<T, int32_t, uint32_t, float>) {
        return atomicMin(address, val);
    } else {
        atomicMin(address, val);
        return *address;
    }
}

template <typename T>
__simt_callee__ inline T AtomicMin(__gm__ T* address, T val)
{
    if constexpr (SimtInternal::IsAnyOf<T, int32_t, uint32_t, int64_t, uint64_t, float>) {
        return atomicMin(address, val);
    } else {
        atomicMin(address, val);
        return *address;
    }
}

template <typename T>
__simt_callee__ inline T AtomicCas(__ubuf__ T* address, T compare, T val)
{
    return atomicCAS(address, compare, val);
}

template <typename T>
__simt_callee__ inline T AtomicCas(__gm__ T* address, T compare, T val)
{
    return atomicCAS(address, compare, val);
}

}  // namespace Simt
#endif  // __CCE_SIMT_KERNEL__
