/// @file matmul_dense_host.hpp
/// @brief The call struct the two hand-written dense engines share, minus the
///        pose flags each engine owns.
///
/// The f16 (and bf16) and the f32 engine ask a call the same questions -- the
/// operands and their pitches, the operator epilogue, up to four batch axes, the
/// fill widths -- and differ only in the element type and in which transposes
/// the tile supports, so those flags stay on the derived structs
/// (`matmul_f16_host.hpp`, `matmul_f32_host.hpp`) and everything else lives
/// here. Plain C++ on purpose: a host translation unit such as a benchmark
/// includes it without the kernel headers.
///
/// For the epilogue the element type is understood: `bias` and `residual` point
/// at arrays of the operand's type (f16/bf16 or f32), and `epilogue` is
/// EpilogueActivateType as an int, which keeps this header free of the
/// operator's includes.

#pragma once

#include "../qdq_stage.hpp"

#include <cstdint>

namespace nnops::backend::cuda {

struct DenseGemmCall {
    const void* a = nullptr;
    const void* b = nullptr;
    void* c = nullptr;
    int m = 0, n = 0, k = 0;
    int64_t lda = 0, ldb = 0, ldc = 0;
    float alpha = 1.0f;

    /// The operator epilogue: bias and residual arrays, beta times the old
    /// destination, the clip, the activation, the Q→DQ round trip.
    const void* bias = nullptr;
    bool bias_row = false;
    float beta = 0.0f;
    const void* residual = nullptr;
    int64_t ldr = 0;
    int epilogue = 0;
    float ep_alpha = 0.0f;
    float ep_beta = 1.0f;
    float min_clip = -3.402823466e+38f;
    float max_clip = 3.402823466e+38f;
    QdqStage qdq;

    /// Up to four leading batch axes as (size, stride) pairs; a broadcast axis
    /// carries stride 0.
    int batch_rank = 0;
    int64_t batch = 1;
    int64_t bsize[4] = {1, 1, 1, 1};
    int64_t a_bstr[4] = {0, 0, 0, 0};
    int64_t b_bstr[4] = {0, 0, 0, 0};
    int64_t c_bstr[4] = {0, 0, 0, 0};
    /// The residual's batch strides, when `residual` is set.
    int64_t r_bstr[4] = {0, 0, 0, 0};

    /// Tile index into the compiled candidate list (-1 = the automatic pick).
    /// A bench sweeps it; every production caller leaves it alone.
    int tile = -1;
    /// 1 when both operands take the 16 B fill. Kept for the q4 twin; the
    /// dense fill uses the per-operand widths below.
    int vec = 1;
    /// Bytes per panel copy, resolved per operand by the entry point (16/8/4).
    int avec = 16;
    int bvec = 16;
};

/// Whether the batch axes describe one dense `[batch*m, k]` slice: axis d's
/// stride is (the sizes below it) times one slice. A size-1 axis advances
/// nothing, so whatever stride it carries is irrelevant.
inline bool dense_batch_strides(const int64_t* size, const int64_t* stride, int rank, int64_t m,
                                int64_t ld)
{
    int64_t step = m * ld;
    for (int d = rank - 1; d >= 0; --d) {
        const int64_t n = size[d] > 0 ? size[d] : 1;
        if (n == 1) {
            continue;
        }
        if (stride[d] != step) {
            return false;
        }
        step *= n;
    }
    return true;
}

/// Fold a broadcast-batched product into one taller matrix.
///
/// A transformer's projections are a batched MatMul whose weight is a single
/// matrix: Swin-T poses its window attention as `[64, 49, 96] x [96, 288]` and
/// its MLP as `[1, 56, 56, 96] x [96, 384]`, and both reach the engines as
/// batch = 64 / 56 calls of m = 49 / 56. The batch axis then buys nothing the
/// m axis does not -- the grid is m tiles x n tiles x batch either way -- while
/// it costs the tile picker its view of the whole product: the m = 56 slices
/// are 12% dead rows of a 64-row tile and the reduction stays 3 k tiles, so the
/// product is priced as a starved short-K GEMM. Flattened, the same work is one
/// 3136-row product that the deep/wide rows (f16) or the 64x64 row (f32) can
/// take. Measured on Swin-T f16: 3.95 -> 2.69 ms.
///
/// The fold is exact when B is shared by every batch (all its strides zero) and
/// A's, C's and the residual's batch axes are the dense slices of the flattened
/// matrix. A row bias would have to be re-indexed by the local row, so it
/// declines the fold; a broadcast (stride-zero) residual or activation would
/// too.
inline bool fold_broadcast_batch(DenseGemmCall& call)
{
    if (call.batch <= 1 || call.batch_rank <= 0 || call.bias_row || call.m <= 0) {
        return false;
    }
    for (int d = 0; d < call.batch_rank; ++d) {
        if (call.b_bstr[d] != 0) {
            return false;
        }
    }
    const int64_t m = call.m;
    if (!dense_batch_strides(call.bsize, call.a_bstr, call.batch_rank, m, call.lda) ||
        !dense_batch_strides(call.bsize, call.c_bstr, call.batch_rank, m, call.ldc)) {
        return false;
    }
    if (call.residual != nullptr &&
        !dense_batch_strides(call.bsize, call.r_bstr, call.batch_rank, m, call.ldr)) {
        return false;
    }
    const int64_t total = m * call.batch;
    if (total > (int64_t{1} << 30)) {
        return false;
    }
    call.m = int(total);
    call.batch = 1;
    call.batch_rank = 0;
    return true;
}

} // namespace nnops::backend::cuda
