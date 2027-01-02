/// @file matmul_i8_host.hpp
/// @brief The declaration of the hand-written int8 tile's dispatch, kept apart
///        from the kernel so the forty-eight instantiations live in the four
///        matmul_i8_tiles_*.cu translation units instead of every one that
///        includes matmul_i8_kernel.cuh.
///
/// The pose gate the callers rely on: an s32/s8/u8/f32/f16/bf16 destination, s8
/// or u8 A, and a word-addressable source for whichever fill has to transpose.
/// A false return means the caller keeps its own engine, so this never fails a
/// call -- it only declines it.

#pragma once

#include "matmul_i8_common.cuh"

#include "nnops/core/data_type.hpp"
#include "nnops/core/epilogue.hpp"
#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"

#include <cuda_runtime.h>
#include <span>

namespace nnops::backend::cuda {

/// `tile` picks a menu row explicitly (-1 takes the automatic one).
bool i8_dense_tile(GemmI8Params q, DataType a_dt, bool trans_a, bool trans_b,
                   cudaStream_t stream, int tile = -1);

/// Stage the per-token/per-channel parameters, sweep the reductions, run the
/// tile or narrow-m kernel, and return a Status.
Status dense_gemm_i8_status(GemmI8Params q, DataType a_dt, bool trans_a, bool trans_b,
                            cudaStream_t stream);

/// Bind a product's views and quantization parameters, then run the integer
/// engine. MatMul and Linear resolve the extents and packed-B pose themselves.
Status i8_gemm_route(const TensorView& a, const TensorView& b, TensorView& output,
                     const TensorView* bias, int64_t M, int64_t N, int64_t K, bool trans_a,
                     bool trans_b, bool packed_b, I8OutKind kind, const Epilogue& epi,
                     cudaStream_t stream);

namespace detail {
constexpr int kI8TileCount = 3;
constexpr int kI8DefaultTile = 0;
constexpr int kI8NarrowRows = 16;

/// Per-translation-unit tile-menu slices (matmul_i8_tiles_*.cu).
bool i8_launch_tiles_s8_fp(int tile, GemmI8Params q, bool trans_a, bool trans_b, int batch,
                           cudaStream_t stream);
bool i8_launch_tiles_s8_dq(int tile, GemmI8Params q, bool trans_a, bool trans_b, int batch,
                           cudaStream_t stream);
bool i8_launch_tiles_u8_fp(int tile, GemmI8Params q, bool trans_a, bool trans_b, int batch,
                           cudaStream_t stream);
bool i8_launch_tiles_u8_dq(int tile, GemmI8Params q, bool trans_a, bool trans_b, int batch,
                           cudaStream_t stream);

/// Narrow-m kernels (matmul_i8_narrow.cu).
int i8_narrow_splits(const GemmParams& p);
bool i8_launch_narrow(const GemmI8Params& q, DataType a_dt, bool trans_b, int splits,
                      cudaStream_t stream);
void i8_launch_narrow_reduce(const GemmI8Params& q, cudaStream_t stream);
} // namespace detail

} // namespace nnops::backend::cuda
