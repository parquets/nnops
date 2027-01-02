/// @file matmul_dense_host.hpp
/// @brief The one parameter block a dense GEMM carries, and the batch helpers
///        built on it.
///
/// Every dense route reads this block -- the hand-written f16/bf16 and f32
/// tiles, the w4a16 twin, the narrow-m loops, the split-K reduce, and the
/// integer engines behind their own `GemmI8Params` -- so an operator fills it
/// once and each engine adds only the pose flags it owns. Plain C++ on purpose:
/// a host translation unit such as a benchmark includes it without the kernel
/// headers. `float2` (the exact-GELU table the epilogue may point at) is the one
/// CUDA type, and it comes from the POD vector header rather than a runtime one.

#pragma once

#include "../qdq_stage.hpp"
#include "nnops/core/epilogue.hpp"

#include <cstdint>
#include <limits>
#include <vector_types.h>

namespace nnops::backend::cuda {

/// The operator-level GEMM epilogue, one element at a time: scale the product,
/// add the bias, add beta times the old destination, clamp, activate, then add
/// the residual after the activation (Linear's add_to and Conv2D's residual
/// both ask for that order).
struct GemmEpilogue {
    const void* bias = nullptr;
    bool bias_row = false; ///< the bias is indexed by row, else by column
    float alpha = 1.0f;
    float beta = 0.0f;
    const void* residual = nullptr;
    int64_t ldr = 0;
    EpilogueActivateType type = EpilogueActivateType::None;
    float ep_alpha = 0.0f;
    float ep_beta = 1.0f;
    float min_clip = -std::numeric_limits<float>::infinity();
    float max_clip = std::numeric_limits<float>::infinity();
    QdqStage qdq;
    /// The 16-bit drains' accuracy budget is the f16 they write (one ulp at 1 is
    /// 1e-3), so they take `tanh.approx`: one MUFU instead of the exponential and
    /// reciprocal sigmoid needs. The epilogue's cost is a special-pipe op a
    /// element -- measured 27 us on 4.2M outputs, for a table gather or for
    /// `__expf` alike -- so halving the ops is the only thing that moves it. A
    /// f32 output keeps the accurate forms (1e-4 relative is its budget).
    bool fast_math = false;
    /// When set, GeluExact reads this table of Phi(x) = 0.5(1+erf(x/√2))
    /// (1024 nodes over [-6, 6], linear interpolation) instead of libdevice's
    /// `erff`. Both GEMM engines set it, including their split-K reduce passes.
    /// One entry costs a gather plus an fma; `erff` in this epilogue costs a
    /// third of a 1370x3072x768 product.
    const float2* act_lut = nullptr;
};

/// The exact-GELU Phi table's device copy for the current device, resolved
/// once per device and shared by every engine; null when the symbol address
/// could not be resolved, in which case the epilogues fall back to `erff`.
/// Defined in matmul_epilogue_lut.cu.
const float2* gelu_phi_lut();

/// Everything a dense GEMM needs besides the element type and the two
/// transpose flags (which are template parameters, since they pick the copy
/// atoms). Strides are in elements; batch strides are 0 for a broadcast axis.
struct GemmParams {
    const void* a = nullptr;
    const void* b = nullptr;
    void* c = nullptr;

    int m = 0, n = 0, k = 0;
    int64_t lda = 0, ldb = 0, ldc = 0;

    /// The operator epilogue: alpha, bias, beta, clamp, activation, residual,
    /// the Q→DQ round trip.
    GemmEpilogue epi;

    // ---- split-K ----------------------------------------------------------
    // `k_splits` cuts the reduction into that many ranges, one per blockIdx.z
    // slice (z = batch · k_splits + split); each block writes its f32
    // accumulator tile to `partial` instead of running the epilogue, and a
    // second kernel sums the planes and applies the epilogue once. 1 means the
    // plain single-pass kernel and `partial` unused.
    int k_splits = 1;
    float* partial = nullptr; ///< [batch][split][m][n], row-major
    /// The row count of one split's plane slice. A grouped launch's planes are
    /// `[split][routes][n]`, because every expert's slice starts at its route
    /// offset; 0 means the dense layout, whose stride is m.
    int64_t split_plane_ld = 0;

    /// A caller's split count for the narrow-m loop, 0 for the automatic
    /// choice. The loop's own rule sizes the split by K and the L2 planes and
    /// never looks at N, so a short gate row (a recurrent step's N = gates·H)
    /// leaves the machine half empty; a caller that knows its shape family can
    /// say so. It only opens the loop for a pose the automatic rule keeps on
    /// the tile (f16 with more than one row), so every existing caller is
    /// unchanged. Clamped by the k tiles and the plane budget like the auto.
    int splits_hint = 0;

    /// Up to four leading batch axes as (size, stride) pairs; a broadcast axis
    /// carries stride 0.
    int batch_rank = 0;
    /// The product of the axis sizes (the grid's z extent), never zero.
    int64_t batch = 1;
    int64_t bsize[4] = {1, 1, 1, 1};
    int64_t a_bstr[4] = {0, 0, 0, 0};
    int64_t b_bstr[4] = {0, 0, 0, 0};
    int64_t c_bstr[4] = {0, 0, 0, 0};
    /// The residual's batch strides, when `epi.residual` is set.
    int64_t r_bstr[4] = {0, 0, 0, 0};

    /// Tile index into the compiled candidate list (-1 = the automatic pick).
    /// A bench sweeps it; every production caller leaves it alone.
    int tile = -1;
    /// 1 when both operands take the 16 B fill. The q4 twin still reads it;
    /// the dense fill switches on `avec`/`bvec` below.
    int vec = 1;
    /// Bytes per cp.async panel copy, resolved per operand: 16, 8 or 4.
    int avec = 16;
    int bvec = 16;
};

/// The attributes' activation and clip, with the folded Q→DQ round trip. A
/// route that carries its operands as raw pointers starts here and fills the
/// bias, scale and residual slots itself.
inline GemmEpilogue gemm_epilogue(const Epilogue& epi)
{
    GemmEpilogue e;
    e.type = epi.type;
    e.ep_alpha = epi.alpha;
    e.ep_beta = epi.beta;
    e.min_clip = epi.min_clip;
    e.max_clip = epi.max_clip;
    e.qdq = make_qdq_stage(epi);
    return e;
}

/// One expert's slice of a grouped GEMM — MoE's per-expert FFN, where every
/// expert has its own row count and its own A/B/C base. The grouped tile looks
/// its expert up from the flat m-tile index through the device-built mt_off
/// prefix (moe_plan.cuh), and the grid carries an upper bound on the tiles, so
/// no expert offset ever comes back to the host. Plain data on purpose: one
/// array lives in device memory and the kernels read it by index.
struct GemmGroupEntry {
    const void* a = nullptr;
    const void* b = nullptr;
    void* c = nullptr;
    const void* bias = nullptr; ///< the expert's column slice, on the c operand
    /// This expert's slice of the split plane, when one is in use: the route
    /// offset times the stage's n, in the plane's element width.
    void* partial = nullptr;
    /// This expert's slice of the chunk-fold plane (see GemmParams::gacc),
    /// same layout and width rules.
    void* acc = nullptr;
    int m = 0; ///< this expert's rows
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
inline bool fold_broadcast_batch(GemmParams& p)
{
    if (p.batch <= 1 || p.batch_rank <= 0 || p.epi.bias_row || p.m <= 0) {
        return false;
    }
    for (int d = 0; d < p.batch_rank; ++d) {
        if (p.b_bstr[d] != 0) {
            return false;
        }
    }
    const int64_t m = p.m;
    if (!dense_batch_strides(p.bsize, p.a_bstr, p.batch_rank, m, p.lda) ||
        !dense_batch_strides(p.bsize, p.c_bstr, p.batch_rank, m, p.ldc)) {
        return false;
    }
    if (p.epi.residual != nullptr &&
        !dense_batch_strides(p.bsize, p.r_bstr, p.batch_rank, m, p.epi.ldr)) {
        return false;
    }
    const int64_t total = m * p.batch;
    if (total > (int64_t{1} << 30)) {
        return false;
    }
    p.m = int(total);
    p.batch = 1;
    p.batch_rank = 0;
    return true;
}

} // namespace nnops::backend::cuda
