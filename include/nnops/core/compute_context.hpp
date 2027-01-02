#pragma once
/// @file compute_context.hpp
/// @brief ComputeContext — backend-specific execution parameters.
///
/// Each backend reads only the fields it cares about. The operator functions
/// route on `backend` (a backend with no kernel for the operator returns
/// Status::unsupported); the remaining fields carry that backend's handles.
///
/// Vulkan: descriptor sets are one-shot. vulkan_record_dispatch allocates one
/// per call from vulkan_descriptor_pool and never frees it individually; the
/// caller reclaims them by resetting the pool once the submitted work has
/// completed. The pool must therefore outlive the command buffer. (A pool
/// created with VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT may instead
/// free sets individually.) vulkan_buffers holds one VkBuffer per tensor,
/// inputs first — [A, B, output] for eltwise, [input, output] for unary.

#include "nnops/core/parallel_for.hpp"
#include "nnops/core/backend.hpp"
#include <cstddef>
#include <cstdint>
#include <new>

namespace nnops {

/// One shared-memory buffer handed to the Hexagon backend.
///
/// The backend reads only these handles for tensor data (the same convention as
/// Vulkan's VkBuffers); TensorView data pointers are ignored. The buffer must
/// be allocated from rpcmem and mapped into the DSP domain — the optional
/// nnops::hexagon::Buffer helper does both.
struct HexagonBuffer {
    /// The DSP only writes this buffer (never reads its prior contents), so
    /// the host request can skip flushing/invalidating it before submission.
    static constexpr uint32_t kOutputOnly = 1u << 0;

    int32_t fd = -1;          ///< rpcmem_to_fd() of the shared-memory block
    uint32_t flags = 0;       ///< kOutputOnly or 0 (default: input/read-write)
    void* ptr = nullptr;      ///< host virtual address
    uint64_t dsp_va = 0;      ///< fastrpc_mmap result (reserved; 0 when unmapped)
    uint64_t size = 0;        ///< buffer size in bytes
};

/// Caller-provided scratch allocator for the CPU operators.
///
/// allocate()/deallocate() are reached from operator compute() paths, including
/// from inside parallel_for bodies, so both must be thread-safe. allocate()
/// returns a 64-byte aligned block of at least @p bytes (nullptr on failure);
/// deallocate() receives a block from allocate() requested with the same size
/// and must not throw. The allocator must outlive every ComputeContext that
/// references it. The operator library owns no allocator of its own: without
/// one, the context falls back to 64-byte aligned new/delete.
class ScratchAllocator {
public:
    virtual ~ScratchAllocator() = default;
    virtual void* allocate(size_t bytes) = 0;
    virtual void deallocate(void* ptr) noexcept = 0;
};

/// Caller-provided device scratch allocator for the CUDA operators.
///
/// allocate()/deallocate() are called from operator compute() paths on the
/// thread driving the CUDA stream, with the opaque cudaStream_t as @p stream.
/// allocate() returns a device pointer aligned to
/// ComputeContext::cuda_scratch_alignment (nullptr on failure); deallocate()
/// receives the exact @p bytes requested and must not throw. Both calls are
/// stream-ordered on @p stream: a block returned by deallocate() may be reused
/// by later work on the same stream, while work already enqueued on that stream
/// must have finished with it before reuse. A caller-owned persistent arena
/// can therefore serve graph capture/replay without stream-ordered allocations
/// or CUDA graph memory nodes. Without an allocator the CUDA operators fall
/// back to nnops' private stream-ordered pool (outside graph capture).
class CudaScratchAllocator {
public:
    virtual ~CudaScratchAllocator() = default;
    virtual void* allocate(size_t bytes, void* stream) = 0;
    virtual void deallocate(void* ptr, size_t bytes, void* stream) noexcept = 0;
};

/// Execution context passed to operator compute() calls.
struct ComputeContext {
    /// Backend every operator call routes to: the operator functions resolve
    /// their kernel from this field, and a backend with no kernel (or one not
    /// compiled in) returns Status::unsupported.
    Backend backend = Backend::CPU;

    /// CPU hooks: parallelism, worker count, thread id.
    CpuBackend cpu;

    /// Optional caller arena for CPU operator scratch. Null selects the
    /// default, 64-byte aligned new/delete. See ScratchAllocator for the
    /// thread-safety and lifetime contract.
    ScratchAllocator* scratch = nullptr;

    /// Alignment guaranteed for every scratch block (matches the SIMD pack
    /// paths' 64-byte rows).
    static constexpr size_t scratch_alignment = 64;

    /// Alignment guaranteed for CUDA scratch blocks (host-table staging and
    /// vectorized kernel access).
    static constexpr size_t cuda_scratch_alignment = 256;

    /// Allocate @p bytes of scratch (64-byte aligned); nullptr on failure.
    /// Safe to call from worker threads.
    void* allocate(size_t bytes) const
    {
        if (scratch != nullptr) {
            return scratch->allocate(bytes);
        }
        return ::operator new(bytes != 0 ? bytes : 1,
                              std::align_val_t{scratch_alignment}, std::nothrow);
    }

    /// Release a block from allocate() (nullptr is a no-op).
    void deallocate(void* ptr) const noexcept
    {
        if (ptr == nullptr) {
            return;
        }
        if (scratch != nullptr) {
            scratch->deallocate(ptr);
        } else {
            ::operator delete(ptr, std::align_val_t{scratch_alignment});
        }
    }

    /// Optional caller arena for CUDA operator scratch. Null selects nnops'
    /// private stream-ordered pool; graph capture requires an arena (or a null
    /// result fails the operator rather than recording a graph memory node).
    CudaScratchAllocator* cuda_scratch = nullptr;

    /// Allocate @p bytes of device scratch for the CUDA backend on cuda_stream;
    /// nullptr when no caller allocator is installed or allocation failed.
    void* cuda_allocate(size_t bytes) const
    {
        if (cuda_scratch == nullptr || bytes == 0) {
            return nullptr;
        }
        return cuda_scratch->allocate(bytes, cuda_stream);
    }

    /// Release a block from cuda_allocate() on cuda_stream (nullptr is a no-op).
    void cuda_deallocate(void* ptr, size_t bytes) const noexcept
    {
        if (ptr != nullptr && cuda_scratch != nullptr) {
            cuda_scratch->deallocate(ptr, bytes, cuda_stream);
        }
    }

    void* cuda_stream = nullptr;  ///< cudaStream_t, opaque.

    /// CUDA Gather/Scatter index-range validation. With the default true an
    /// out-of-range index returns Status::invalid_argument, matching the CPU:
    /// the operator runs a device check of the index tensor and synchronizes
    /// the stream to read its flag, so the call is host-blocking. Set false for
    /// async pipelines and CUDA graph capture: the kernels are bounds-safe and
    /// clamp out-of-range indices (after the negative wrap) to [0, dim-1] with
    /// no host round trip. A stream that is being captured always takes the
    /// clamping behavior, since a host round trip is illegal inside a capture.
    bool cuda_validate_indices = true;

    // ---- Vulkan backend fields ----
    void* vulkan_cmd_buffer = nullptr;  ///< VkCommandBuffer.

    void* vulkan_device = nullptr;  ///< VkDevice.

    void* vulkan_descriptor_pool = nullptr;  ///< VkDescriptorPool; see header.

    const void* vulkan_buffers = nullptr;  ///< VkBuffer handles, inputs first; see header.

    int vulkan_buffers_count = 0;  ///< Entries in vulkan_buffers.

    /// Metal buffers (id<MTLBuffer> bridged to void*), inputs first,
    /// output last; the backend owns the device, queue and pipelines.
    const void* metal_buffers = nullptr;
    int metal_buffers_count = 0;

    // ---- Hexagon backend fields ----
    /// Opaque nnops::hexagon::Session pointer (created by the host helper).
    void* hexagon_session = nullptr;

    /// Shared-memory buffers, inputs first, output last (same ordering as the
    /// Vulkan buffer list). The backend submits only these buffers to the DSP.
    const HexagonBuffer* hexagon_buffers = nullptr;

    int hexagon_buffers_count = 0;
};

namespace detail {

/// Thread-local ComputeContext active for the current CUDA operator call.
/// CUDA backend entry points install it with CudaScratchScope so helpers that
/// only receive a raw stream still allocate through ComputeContext's CUDA
/// allocate/deallocate interface.
inline const ComputeContext*& cuda_context_slot() noexcept
{
    static thread_local const ComputeContext* slot = nullptr;
    return slot;
}

}  // namespace detail

/// The ComputeContext active on this thread for a CUDA operator call, or null
/// outside operator dispatch.
inline const ComputeContext* current_cuda_context() noexcept
{
    return detail::cuda_context_slot();
}

/// The caller allocator active on this thread, or null for nnops' fallback.
inline CudaScratchAllocator* current_cuda_scratch() noexcept
{
    const ComputeContext* ctx = detail::cuda_context_slot();
    return ctx != nullptr ? ctx->cuda_scratch : nullptr;
}

/// Scopes a ComputeContext to the current thread for the duration of one
/// operator call (restoring any outer binding).
class CudaScratchScope {
public:
    explicit CudaScratchScope(const ComputeContext& ctx) noexcept
        : previous_(detail::cuda_context_slot())
    {
        detail::cuda_context_slot() = &ctx;
    }
    ~CudaScratchScope() noexcept { detail::cuda_context_slot() = previous_; }

    CudaScratchScope(const CudaScratchScope&) = delete;
    CudaScratchScope& operator=(const CudaScratchScope&) = delete;

private:
    const ComputeContext* previous_ = nullptr;
};

}  // namespace nnops
