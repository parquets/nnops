#pragma once
/// @file index_check.cuh
/// @brief The host-synchronising index-range pre-pass Gather and Scatter share.
///
/// The CPU validates every index against the data extent and returns
/// `invalid_argument`; a device kernel cannot fail mid-stream, so these ops run
/// a small check kernel first, copy its one-flag result back and synchronise.
/// The pre-pass is one read of the index tensor and one host round trip, paid
/// only when the call asks for the exact CPU error contract: the caller can
/// set `ComputeContext::cuda_validate_indices = false` (async pipelines), and
/// a stream that is being captured skips it automatically because a host round
/// trip is illegal inside a capture. Both skip paths rely on the kernels'
/// bounds-safe clamp of out-of-range indices (see gather.cu / scatter.cu).

#include "cuda_common.cuh"
#include "common/workspace.hpp"
#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"

#include <algorithm>

namespace nnops::backend::cuda {

struct IndexCheckGeom {
    int64_t dims[8] = {};
    int64_t strides[8] = {};
    int64_t rank = 0;
    int64_t total = 0;
    int64_t limit = 0;
    int64_t nd_limits[8] = {};
    bool per_dim_limits = false;
    int32_t* bad = nullptr;
};

template <class I>
__global__ void index_check_kernel(const I* __restrict__ idx, IndexCheckGeom g)
{
    const int64_t step = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < g.total; i += step) {
        int64_t rem = i;
        int64_t off = 0;
        int64_t last = 0;
        for (int64_t d = g.rank - 1; d >= 0; --d) {
            const int64_t n = g.dims[d];
            const int64_t c = n > 0 ? rem % n : 0;
            rem = n > 0 ? rem / n : 0;
            off += c * g.strides[d];
            if (d == g.rank - 1) {
                last = c;
            }
        }
        const int64_t v = static_cast<int64_t>(idx[off]);
        const int64_t lim = g.per_dim_limits ? g.nd_limits[last] : g.limit;
        if (v < -lim || v >= lim) {
            *g.bad = 1;
        }
    }
}

/// Check every element of @p indices against @p limit (or, when @p nd_limits
/// is non-null, against `nd_limits[j]` where j is the element's slot along the
/// index tensor's last axis — the tuple position). s32/s64 indices; returns
/// `invalid_argument` on an out-of-range value, matching the CPU. The caller
/// should check the dtype dispatch first only if it prefers `unsupported` to
/// win over a bad index.
inline Status check_index_view(const TensorView& indices, int64_t limit,
                               const int64_t* nd_limits, const ComputeContext& ctx)
{
    const auto stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    const int64_t total = indices.numel();
    if (total <= 0) {
        return Status::ok;
    }
    const int64_t rank = indices.rank();
    if (rank <= 0 || rank > 8) {
        return Status::ok;
    }
    const DataType dt = indices.data_type();
    if (dt != DataType::s32 && dt != DataType::s64) {
        return Status::unsupported;
    }
    if (!ctx.cuda_validate_indices || stream_is_capturing(stream)) {
        // No host round trip: the caller opted out, or the stream is being
        // captured (where a synchronizing API is illegal). The operator kernel
        // clamps out-of-range indices after the negative wrap.
        return Status::ok;
    }
    DeviceScratch bad;
    if (!bad.alloc(4, stream)) {
        return Status::out_of_memory;
    }
    const cudaError_t memset_err = cudaMemsetAsync(bad.ptr, 0, 4, stream);
    if (memset_err != cudaSuccess) {
        (void)cudaGetLastError();
        return cuda_error_status(memset_err);
    }
    IndexCheckGeom g;
    g.rank = rank;
    g.total = total;
    g.limit = limit;
    g.per_dim_limits = nd_limits != nullptr;
    if (nd_limits != nullptr) {
        for (int d = 0; d < 8; ++d) {
            g.nd_limits[d] = nd_limits[d];
        }
    }
    for (int64_t d = 0; d < rank; ++d) {
        g.dims[d] = indices.shape(d);
        g.strides[d] = indices.stride_elems(d);
    }
    g.bad = static_cast<int32_t*>(bad.ptr);
    constexpr int kThreads = 256;
    const int64_t blocks = std::min<int64_t>((total + kThreads - 1) / kThreads, 65535);
    if (dt == DataType::s64) {
        index_check_kernel<int64_t><<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
            indices.ptr<int64_t>(), g);
    } else {
        index_check_kernel<int32_t><<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
            indices.ptr<int32_t>(), g);
    }
    const Status launch_status = cuda_launch_status();
    if (!is_ok(launch_status)) {
        return launch_status;
    }
    int32_t hbad = 0;
    const cudaError_t copy_err =
        cudaMemcpyAsync(&hbad, bad.ptr, 4, cudaMemcpyDeviceToHost, stream);
    if (copy_err != cudaSuccess) {
        (void)cudaGetLastError();
        return cuda_error_status(copy_err);
    }
    const cudaError_t sync_err = cudaStreamSynchronize(stream);
    if (sync_err != cudaSuccess) {
        (void)cudaGetLastError();
        return cuda_error_status(sync_err);
    }
    return hbad != 0 ? Status::invalid_argument : Status::ok;
}

} // namespace nnops::backend::cuda
