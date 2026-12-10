/// @file matmul_dense.cuh
/// @brief The device-side parameter block the two hand-written dense engines
///        share, and the one mapping from a host call into it.
///
/// `matmul_f16.cuh` and `matmul_f32.cuh` used to declare the same fifteen fields
/// twice, and `f16_run`, `q4_run` and `f32_run` each copied them field by field
/// into their own block. What actually differs goes on the derived structs:
/// the f16 engine adds the split-plane count, the chunked-accumulator plane and
/// its chunk depth; the f32 engine adds nothing.
///
/// The batch contract is the one `dense_batch_offset` resolves: up to four leading
/// axes as (size, stride) pairs, stride 0 for a broadcast operand.

#pragma once

#include "matmul_dense_host.hpp"
#include "matmul_epilogue.cuh"

#include <cstdint>

namespace nnops::backend::cuda {

struct DenseGemmParams {
    const void* a = nullptr;
    const void* b = nullptr;
    void* c = nullptr;
    int64_t m = 0, n = 0, k = 0;
    int64_t lda = 0, ldb = 0, ldc = 0;
    float alpha = 1.0f;
    /// The operator epilogue: alpha, bias, beta, clamp, activation, residual.
    GemmEpilogue epi;
    int batch_rank = 0;
    int64_t batch = 1;
    int64_t bsize[4] = {1, 1, 1, 1};
    int64_t a_bstr[4] = {0, 0, 0, 0};
    int64_t b_bstr[4] = {0, 0, 0, 0};
    int64_t c_bstr[4] = {0, 0, 0, 0};
    int64_t r_bstr[4] = {0, 0, 0, 0};
    /// Split-K scratch: [splits][batch][m][n] f32 planes, or null for one pass.
    float* partial = nullptr;
    /// 1 when both operands take the 16 B fill. The q4 twin still reads it;
    /// the dense fill switches on `avec`/`bvec` below.
    int vec = 1;
    /// Bytes per cp.async panel copy, resolved per operand: 16, 8 or 4.
    int avec = 16;
    int bvec = 16;
};

/// Everything a call says except the engine's own extras. `batch` is the
/// product of the axis sizes (the grid's z extent), never zero.
inline DenseGemmParams dense_params_from(const DenseGemmCall& call)
{
    DenseGemmParams q;
    q.a = call.a;
    q.b = call.b;
    q.c = call.c;
    q.m = call.m;
    q.n = call.n;
    q.k = call.k;
    q.lda = call.lda;
    q.ldb = call.ldb;
    q.ldc = call.ldc;
    q.alpha = call.alpha;
    q.epi.bias = call.bias;
    q.epi.bias_row = call.bias_row;
    q.epi.alpha = call.alpha;
    q.epi.beta = call.beta;
    q.epi.residual = call.residual;
    q.epi.ldr = call.ldr;
    q.epi.type = static_cast<EpilogueActivateType>(call.epilogue);
    q.epi.ep_alpha = call.ep_alpha;
    q.epi.ep_beta = call.ep_beta;
    q.epi.min_clip = call.min_clip;
    q.epi.max_clip = call.max_clip;
    q.epi.qdq = call.qdq;
    q.batch_rank = call.batch_rank;
    q.batch = call.batch > 0 ? call.batch : 1;
    q.vec = call.vec;
    q.avec = call.avec;
    q.bvec = call.bvec;
    for (int d = 0; d < 4; ++d) {
        q.bsize[d] = call.bsize[d];
        q.a_bstr[d] = call.a_bstr[d];
        q.b_bstr[d] = call.b_bstr[d];
        q.c_bstr[d] = call.c_bstr[d];
        q.r_bstr[d] = call.r_bstr[d];
    }
    return q;
}

} // namespace nnops::backend::cuda
