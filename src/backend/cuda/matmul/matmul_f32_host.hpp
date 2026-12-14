/// @file matmul_f32_host.hpp
/// @brief Host-callable entry of the hand-written f32 GEMM (plain C++, so a
///        host translation unit such as a benchmark can reach it).
///
/// The call struct is the shared dense one (`matmul_dense_host.hpp`) plus this
/// engine's pose:

#pragma once

#include "matmul_dense_host.hpp"

#include <cuda_runtime_api.h>

namespace nnops::backend::cuda {

/// The pose the f32 kernel covers: an f32 destination and a batch axis whose
/// strides may be zero for a broadcast operand.
struct F32Call : GemmParams {
    /// A arrives `[M, K]` row-major unless this is set, in which case it is
    /// `[K, M]` and `lda` is that storage's row stride.
    bool trans_a = false;
    bool trans_b = false;
};

/// Launch the hand-written f32 kernel; false when the call is outside its pose.
/// `force` skips the grid-fill gate, so a shallow product runs on this tile too.
bool f32_dense_call(const F32Call& call, cudaStream_t stream, bool force = false);

/// One launch for a whole MoE stage: `group` is one device-side entry per expert
/// (rows and A/B/C/bias bases), `experts` its length and `call.m` the route count
/// that bounds any expert's rows; one block per (expert, m tile, n tile).
/// `trans_b` must be true.
bool f32_grouped_call(const F32Call& call, const GemmGroupEntry* group, int experts,
                      const int32_t* off, int32_t* mt_off, cudaStream_t stream);

namespace detail {
bool f32_run_tile9(const F32Call& call, cudaStream_t stream);
bool f32_run_tile1(const F32Call& call, cudaStream_t stream);
bool f32_run_tile2(const F32Call& call, cudaStream_t stream);
bool f32_grouped_tile9(const GemmParams& q, const GemmGroupEntry* group, int experts,
                       const int32_t* off, int32_t* mt_off, cudaStream_t stream);
bool f32_grouped_tile1(const GemmParams& q, const GemmGroupEntry* group, int experts,
                       const int32_t* off, int32_t* mt_off, cudaStream_t stream);
bool f32_grouped_tile_thin(const GemmParams& q, const GemmGroupEntry* group, int experts,
                           const int32_t* off, int32_t* mt_off, cudaStream_t stream);
} // namespace detail

} // namespace nnops::backend::cuda
