/// @file matmul_f16_host.hpp
/// @brief Host-callable entry of the hand-written PTX f16 GEMM (plain C++, so a
///        host translation unit such as a benchmark can reach it).
///
/// The kernel itself is nvcc-only (see matmul_f16.cuh); this interface is
/// what matmul_f16.cu implements. The call struct is the shared dense one
/// (`matmul_dense_host.hpp`) plus this engine's pose:

#pragma once

#include "matmul_dense_host.hpp"

#include <cuda_runtime_api.h>

namespace nnops::backend::cuda {

/// The poses the hand-written kernel covers today: A row-major `[M, K]` or
/// transposed `[K, M]` (the panel keeps the arrival order and the fragment
/// loads go through ldmatrix.trans), B k-major `[N, K]` (Linear's weight,
/// MatMul's transposed B) or n-major `[K, N]`, f16 or bf16 in and out, the
/// batch axis and the operator epilogue.
struct F16Call : DenseGemmCall {
    bool trans_a = false;
    bool trans_b = true;
    /// The element type of all three operands: f16 when false, bf16 when true.
    /// The two share the panels and the mainloop, and differ in the whole
    /// accumulator path: f16 takes `mma...f16.f16.f16.f16` (twice the
    /// tensor-core rate on GA10x) as one running half sum over the reduction --
    /// or, when `cuda_f16_chunk` asks for it, sums cut into k chunks that flush
    /// to an f16 plane; bf16 has only the f32-accumulate form, and keeps a
    /// float sum through a float epilogue.
    bool bf16 = false;
};

/// Launch one element type's tile menu: the f16 and bf16 kernels are compiled in
/// separate translation units so the instantiations build in parallel.
bool f16_tile_half_lo(const F16Call& call, int tile, cudaStream_t stream);
bool f16_tile_half_hi(const F16Call& call, int tile, cudaStream_t stream);
bool f16_tile_bf16(const F16Call& call, int tile, cudaStream_t stream);

/// Launch the hand-written kernel; false when the call is outside its pose.
/// `force` skips the grid-fill gate: a shallow product runs on this tile too,
/// at whatever rate it gets.
bool f16_dense_call(const F16Call& call, cudaStream_t stream, bool force = false);

/// The automatic tile's grid for an (m, n) product and the resident slots it is
/// measured against. The narrow-m gate reads the pair to decide whether the
/// tiled engine would leave the machine part empty.
int f16_auto_tile_blocks(int64_t m, int64_t n);
int f16_auto_tile_slots();

} // namespace nnops::backend::cuda
