/// @file matmul_qblock_fused.cpp
/// @brief Fused block-quant small-M MatMul — decode straight into the product.
///
/// The packed route re-decodes every Q4 block into uniform panels, writes
/// them to scratch and reads them back. At small M there are too few
/// output rows to amortise that round trip, so this route skips it: no packed
/// B, no workspace, no k-blocking — each kernel sweeps K once and decodes B in
/// registers. The kernels are per-arch (mma_qblock.hpp: AVX2+FMA on x86_64,
/// NEON on aarch64; f32/f16 everywhere, plus bf16 on aarch64); a format or
/// dtype with no kernel falls through to the packed route.
///
/// The walk: one flat task list over (batch, n tile), a tile being two
/// 32-value blocks; inside a tile the rows go out one panel at a time, the
/// width the arch's policy names (fused_max_m_* / panel_* in its Q4Block).
///
/// Admission is the block policy's measured per-layout M limit
/// (arch::Q4_1Block::fused_max_m_trans / _trans_f16 / _copy in mma_qblock.hpp;
/// Q4_0 shares the same limits);
/// past it the driver falls through to the packed route. qblock_fused_max_m_override is
/// the benchmark-only cap on that test: negative keeps the policy's limits, 0
/// disables the route (how a ladder pins itself to the packed arm), > 0 caps M.
///
/// A bias primes each tile with beta·C_old + bias before the k loop, so the
/// route then always accumulates — the overwriting mode would drop the seed —
/// and the last-k clamp and the epilogue run on the biased sum, as on the
/// tiled route.

#include "matmul_internal.h"
#include "backend/cpu/simd_kernel/simd_epilogue.hpp" // tile_scale / epilogue_inplace

#include <algorithm>

namespace nnops::backend::cpu {

#if defined(NNOPS_ARCH_X86_64) || defined(NNOPS_ARCH_AARCH64)

int qblock_fused_max_m_override = -1;

namespace {

constexpr int QBLOCK_FUSED_NTILE = 2 * arch::Q4_1Block::block_elems;
// The transposed (Linear weight) kernel walks one N row at a time, so its
// tile width only sets the task granularity. 64-row tiles left a 2048-wide
// projection with 32 tasks on 20 threads (12 threads ran two tiles while the
// rest idled); a narrower tile balances the pool and still streams whole rows.
constexpr int QBLOCK_FUSED_NTILE_TRANS = 8;

template <class BQ, class AC, bool ZERO, bool TRANS, int MR>
inline void qblock_fused_rows(int mr, int nc, int K, AC* c, int ldc, const AC* a, int lda,
                              const uint8_t* B, int64_t row_blocks, int n_start, float alpha,
                              float cmin, float cmax)
{
    if (mr >= MR) {
        if constexpr (TRANS) {
            arch::mma_qblock_trans<BQ, AC, MR, ZERO>(nc, K, c, ldc, a, lda, B, row_blocks, n_start,
                                                     alpha, cmin, cmax);
        } else {
            arch::mma_qblock_copy<BQ, AC, MR, ZERO>(nc, K, c, ldc, a, lda, B, row_blocks, n_start,
                                                    alpha, cmin, cmax);
        }
    } else if constexpr (MR > 1) {
        qblock_fused_rows<BQ, AC, ZERO, TRANS, MR - 1>(mr, nc, K, c, ldc, a, lda, B, row_blocks,
                                                       n_start, alpha, cmin, cmax);
    }
}

template <class BQ, class AC, bool ZERO, bool TRANS>
inline void qblock_fused_dispatch(int M, int nc, int K, AC* C, int ldc, const AC* A, int lda,
                                  const uint8_t* B, int64_t row_blocks, int n_start, float alpha,
                                  float cmin, float cmax)
{
    constexpr int kPanel = TRANS ? BQ::panel_trans : BQ::panel_copy;
    for (int m = 0; m < M; m += kPanel) {
        qblock_fused_rows<BQ, AC, ZERO, TRANS, kPanel>(
            std::min(kPanel, M - m), nc, K, C + static_cast<int64_t>(m) * ldc, ldc,
            A + static_cast<int64_t>(m) * lda, lda, B, row_blocks, n_start, alpha, cmin, cmax);
    }
}

template <class BQ, class AC, bool ZERO>
inline void qblock_fused_run(bool trans, int M, int nc, int K, AC* C, int ldc, const AC* A, int lda,
                             const uint8_t* B, int64_t row_blocks, int n_start, float alpha,
                             float cmin, float cmax)
{
    if (trans) {
        qblock_fused_dispatch<BQ, AC, ZERO, true>(M, nc, K, C, ldc, A, lda, B, row_blocks, n_start,
                                                  alpha, cmin, cmax);
    } else {
        qblock_fused_dispatch<BQ, AC, ZERO, false>(M, nc, K, C, ldc, A, lda, B, row_blocks, n_start,
                                                   alpha, cmin, cmax);
    }
}

template <class BQ, class AC>
inline void qblock_fused_all(const MatMulAttributes& attrs, TensorView& output,
                             std::span<const TensorView> inputs, const ComputeContext& ctx,
                             bool trans, int M, int N, int K)
{
    const auto& a = inputs[0];
    const auto& b = inputs[1];

    const int lda = static_cast<int>(a.row_stride_elems());
    const int ldc = static_cast<int>(output.row_stride_elems());
    const int64_t row_blocks = b.row_stride_elems();

    const AC* a_base = a.ptr<AC>();
    const uint8_t* b_base = static_cast<const uint8_t*>(b.ptr<void>());
    AC* c_base = output.ptr<AC>();

    const auto [cmin, cmax] = kblock_clamp(attrs, /*last_k=*/true);
    const bool epilogue = has_inplace_epilogue(attrs);
    const AC* bias = inputs.size() > 2 ? inputs[2].ptr<AC>() : nullptr;
    // The pre-activation residual is the beta = 1 order: C keeps its contents
    // and every tile accumulates onto them, with the bias added on top.
    const float beta = attrs.residual_pre_activation ? 1.0f : attrs.beta;
    const bool prime_c = (bias != nullptr);
    const bool scale_c = !prime_c && beta != 0.0f && beta != 1.0f;

    const BatchWalk batch(a, b);
    const int nt = trans ? QBLOCK_FUSED_NTILE_TRANS : QBLOCK_FUSED_NTILE;
    const int64_t n_tiles = (N + nt - 1) / nt;

    ctx.cpu.run(0, batch.total * n_tiles, [&](int64_t task) {
        const int64_t bi = task / n_tiles;
        const int64_t t = task % n_tiles;
        const int n_start = static_cast<int>(t) * nt;
        const int nc = std::min(nt, static_cast<int>(N) - n_start);

        int64_t a_off, b_off, c_off;
        batch.offsets(bi, output, a_off, b_off, c_off);
        const AC* a_p = a_base + a_off;
        const uint8_t* b_p = block_rhs_at(b_base, b_off, BQ::dtype);
        AC* c_p = c_base + c_off + n_start;

        if (prime_c) {
            tile_scale_add_bias(c_p, ldc, beta, bias + n_start, M, nc);
        } else if (scale_c) {
            tile_scale(c_p, ldc, beta, M, nc);
        }

        // The clamp belongs on the finished sum, not on the partial.
        if (beta == 0.0f && !prime_c) {
            qblock_fused_run<BQ, AC, true>(trans, M, nc, K, c_p, ldc, a_p, lda, b_p, row_blocks,
                                           n_start, attrs.alpha, cmin, cmax);
        } else {
            qblock_fused_run<BQ, AC, false>(trans, M, nc, K, c_p, ldc, a_p, lda, b_p, row_blocks,
                                            n_start, attrs.alpha, cmin, cmax);
        }

        if (epilogue) {
            epilogue_inplace(M, nc, c_p, ldc, static_cast<const AC*>(nullptr), attrs.epilogue);
        }
    });
}

template <class BQ, class AC>
inline bool qblock_fused_try(const MatMulAttributes& attrs, TensorView& output,
                             std::span<const TensorView> inputs, const ComputeContext& ctx, int M,
                             int N, int K)
{
    const bool trans = attrs.transpose_b;
    int max_m = trans ? BQ::fused_max_m_trans : BQ::fused_max_m_copy;
    if constexpr (std::is_same_v<AC, half>) {
        if (trans) {
            max_m = BQ::fused_max_m_trans_f16;
        }
    }
    if (qblock_fused_max_m_override >= 0) {
        max_m = qblock_fused_max_m_override;
    }
    if (M > max_m) {
        return false;
    }
    qblock_fused_all<BQ, AC>(attrs, output, inputs, ctx, trans, M, N, K);
    return true;
}

} // namespace

namespace {

/// The activation dtype picks the operand/output type; @p FMT is the block
/// format the B policy decodes.
template <DataType FMT>
bool qblock_fused_format(const MatMulAttributes& attrs, TensorView& output,
                         std::span<const TensorView> inputs, const ComputeContext& ctx, int M,
                         int N, int K)
{
    switch (inputs[0].data_type()) {
    case DataType::f32:
        return qblock_fused_try<arch::Q4Block<FMT>, float>(attrs, output, inputs, ctx, M, N, K);
    case DataType::f16:
        return qblock_fused_try<arch::Q4Block<FMT>, half>(attrs, output, inputs, ctx, M, N, K);
#ifdef NNOPS_ARCH_AARCH64
    case DataType::bf16:
        return qblock_fused_try<arch::Q4Block<FMT>, bfloat16>(attrs, output, inputs, ctx, M, N, K);
#endif
    default:
        return false;
    }
}

} // namespace

bool matmul_qblock_fused(const MatMulAttributes& attrs, TensorView& output,
                         std::span<const TensorView> inputs, const ComputeContext& ctx, int M,
                         int N, int K)
{
    if (K <= 0 || N <= 0) {
        return false;
    }
    const DataType bdt = inputs[1].data_type();
    if (!is_block_packed_dtype(bdt)) {
        return false;
    }
    switch (bdt) {
    case DataType::q4_0:
        return qblock_fused_format<DataType::q4_0>(attrs, output, inputs, ctx, M, N, K);
    case DataType::q8_0:
        return qblock_fused_format<DataType::q8_0>(attrs, output, inputs, ctx, M, N, K);
    default:
        return qblock_fused_format<DataType::q4_1>(attrs, output, inputs, ctx, M, N, K);
    }
}

#endif // NNOPS_ARCH_X86_64 || NNOPS_ARCH_AARCH64

} // namespace nnops::backend::cpu
