/// @file matmul_op.cuh
/// @brief Shared front end of the dense GEMM operators — batch broadcasting,
///        the 16 B vectorisable test, and the launch wrapper that turns a
///        configured GemmParams into a Status.
///
/// MatMul and Linear differ only in how they read their operands (Linear is
/// MatMul with transpose_b and a rank-2 weight), so both resolve their shapes
/// and strides here and nothing else.

#pragma once

#include "detail/bench_knobs.hpp"
#include "matmul_f16_host.hpp"
#include "matmul_f32_host.hpp"
#include "matmul_narrow.cuh"
#include "matmul_q4_host.hpp"
#include "nnops/core/data_type.hpp"
#include "nnops/core/status.hpp"
#include "nnops/core/tensor_view.hpp"

#include <algorithm>

namespace nnops::backend::cuda {

/// Fill the broadcast batch shape and the per-axis batch strides of every
/// operand. `c` (and the optional residual `r`) supply their own strides;
/// a broadcast axis carries stride 0, so every batch slice reads the same data.
///
/// The call is refused rather than truncated when it has more than four batch
/// axes (rank above six) or when the flattened batch outgrows a 16-bit grid
/// axis: the batch rides blockIdx.z in the tile kernels, multiplied by the k
/// splits, and blockIdx.y in the split-K reduce pass.
inline bool gemm_batch_layout(const TensorView& a, const TensorView& b, const TensorView& c,
                              const TensorView* r, GemmParams& p)
{
    const int64_t al = a.rank() - 2;
    const int64_t bl = b.rank() - 2;
    const int64_t rank = std::max<int64_t>(al, bl);
    if (rank > kGemmMaxBatchRank) {
        return false;
    }

    p.batch_rank = static_cast<int>(rank);
    int64_t count = 1;
    for (int64_t d = 0; d < rank; ++d) {
        const int64_t ai = al - 1 - d;
        const int64_t bi = bl - 1 - d;
        const int64_t ad = ai >= 0 ? a.shape(ai) : 1;
        const int64_t bd = bi >= 0 ? b.shape(bi) : 1;
        if (ad != bd && ad != 1 && bd != 1) {
            return false;
        }

        const int64_t slot = rank - 1 - d;
        p.bsize[slot] = std::max(ad, bd);
        p.a_bstr[slot] = (ad == 1) ? 0 : a.stride_elems(ai);
        p.b_bstr[slot] = (bd == 1) ? 0 : b.stride_elems(bi);

        const int64_t ci = c.rank() - 3 - d;
        p.c_bstr[slot] = ci >= 0 ? c.stride_elems(ci) : 0;
        p.r_bstr[slot] = (r != nullptr && ci >= 0) ? r->stride_elems(ci) : 0;

        // Capping each axis first keeps the running product inside int64 and
        // makes the two checks below the same bound.
        if (p.bsize[slot] > kGemmMaxGridAxis) {
            return false;
        }
        count *= p.bsize[slot];
        if (count > kGemmMaxGridAxis) {
            return false;
        }
    }
    p.batch = count;
    return true;
}

/// Fold a unit M axis into the batch when the batch slices are consecutive
/// rows of one matrix.
///
/// A transformer's sequence-major projection arrives as `[S, 1, K] x [K, N]`:
/// the ONNX graph transposes `[1, S, K]` to `[S, 1, K]`, and the batch axis
/// then carries the sequence while the matrix has one row. Left alone, the
/// engine runs S separate M = 1 products and streams the weight S times. When
/// the tensor is dense over that axis -- `a_batch[d]` is the row pitch times
/// the slice count after it, `c_batch[d]` the same against `ldc`, and B is
/// broadcast -- the same memory is one `[S, K] x [K, N]` product, and the
/// weight is read once. The ViT's QKV projection has exactly this pose.
inline void gemm_coalesce_unit_m(GemmParams& p, bool transpose_a)
{
    if (transpose_a || p.m != 1 || p.batch_rank <= 0) {
        return;
    }
    int64_t rows = 1;
    for (int d = p.batch_rank - 1; d >= 0; --d) {
        if (p.bsize[d] > 1) {
            if (p.a_bstr[d] != rows * p.lda || p.c_bstr[d] != rows * p.ldc ||
                p.b_bstr[d] != 0) {
                return;
            }
        }
        rows *= p.bsize[d];
    }
    if (rows <= 1 || rows > (int64_t{1} << 31) - 1) {
        return;
    }
    p.m = static_cast<int>(rows);
    p.batch = 1;
    p.batch_rank = 0;
    for (int d = 0; d < 4; ++d) {
        p.bsize[d] = 1;
        p.a_bstr[d] = 0;
        p.b_bstr[d] = 0;
        p.c_bstr[d] = 0;
        p.r_bstr[d] = 0;
    }
}

/// A 16 B cp.async needs every vector address aligned: the two base pointers
/// and each row stride (the k and batch offsets are multiples of the row
/// stride). Anything else takes the scalar-fill kernel.
inline bool gemm_vectorizable(const GemmParams& p, int64_t elem_size)
{
    const int64_t vec = 16 / elem_size;
    return (reinterpret_cast<uintptr_t>(p.a) % 16 == 0) &&
           (reinterpret_cast<uintptr_t>(p.b) % 16 == 0) && (p.lda % vec == 0) && (p.ldb % vec == 0);
}

/// The hand-written 16-bit engine's view of a configured product: the shared
/// block plus the two pose flags it owns.
inline F16Call make_f16_call(const GemmParams& p, bool trans_a, bool trans_b, bool bf16)
{
    F16Call call;
    static_cast<GemmParams&>(call) = p;
    call.trans_a = trans_a;
    call.trans_b = trans_b;
    call.bf16 = bf16;
    return call;
}

/// The hand-written f32 engine's view of the same product.
inline F32Call make_f32_call(const GemmParams& p, bool trans_a, bool trans_b)
{
    F32Call call;
    static_cast<GemmParams&>(call) = p;
    call.trans_a = trans_a;
    call.trans_b = trans_b;
    return call;
}

/// A block-packed weight's view of the same product: the dense 16-bit call
/// with B reinterpreted as a llama.cpp block stream.
inline Q4Call make_q4_call(const GemmParams& p, bool trans_a, bool trans_b, bool bf16,
                           DataType fmt)
{
    Q4Call call;
    call.gemm = make_f16_call(p, trans_a, trans_b, bf16);
    call.b_row_blocks = p.ldb;
    call.fmt = int(fmt);
    return call;
}

/// Launch the w4a16 engine; false when the call is outside its pose.
inline Status q4_gemm_status(const Q4Call& call, DataType dtype, cudaStream_t stream)
{
    if (dtype != DataType::f16 && dtype != DataType::bf16) {
        return Status::unsupported;
    }
    if (call.gemm.m <= 0 || call.gemm.n <= 0 || call.gemm.k <= 0) {
        return Status::unsupported;
    }
    // Same grid bound as the dense f16 engine: the n axis is blockIdx.y.
    if ((int64_t(call.gemm.n) + 63) / 64 > kGemmMaxGridAxis) {
        return Status::unsupported;
    }
    if (!q4_dense_call(call, stream)) {
        return Status::unsupported;
    }
    return cuda_launch_status();
}

/// Launch a fully configured dense GEMM; f32, f16 and bf16 only.
///
/// Three engines, tried in the order that made them fastest: the tiled
/// hand-written kernel while its grid fills the machine, the narrow-m pair for
/// a product of at most sixteen rows, and then the tiled kernel again with its
/// fill gate bypassed. The last step is what makes every pose reachable: a
/// shape the gate declines still runs, just at the rate its grid allows.
///
inline Status dense_gemm_status(const GemmParams& p, DataType dtype, bool transpose_a,
                                bool transpose_b, cudaStream_t stream)
{
    const GemmElem elem = dtype == DataType::f32  ? GemmElem::F32 :
                          dtype == DataType::f16  ? GemmElem::F16 :
                          dtype == DataType::bf16 ? GemmElem::BF16 :
                                                    GemmElem::F32;
    if (dtype != DataType::f32 && dtype != DataType::f16 && dtype != DataType::bf16) {
        return Status::unsupported;
    }
    if (p.m <= 0 || p.n <= 0 || p.k <= 0) {
        return Status::unsupported;
    }
    // The f32 tile walks the n axis on blockIdx.y, which is 16-bit. 64 is the
    // narrowest n tile, so this bound covers both of them (and the f16 tile,
    // whose grid is flat along x, never hits it).
    if ((int64_t(p.n) + 63) / 64 > kGemmMaxGridAxis) {
        return Status::unsupported;
    }

    const int64_t elem_size = static_cast<int64_t>(data_type_size(dtype));
    const bool vectorized = gemm_vectorizable(p, elem_size);

    // A caller that named its split count wants the narrow-m loop first, even
    // for the poses the automatic ladder would hand to the tile (f16 with more
    // than one row, a K under the loop's floor). The splits it asked for are
    // what puts enough column blocks on the machine when N is short.
    if (p.splits_hint > 0 && (elem == GemmElem::F16 || elem == GemmElem::F32)) {
        if (detail::small_nt_applies(p, elem, transpose_a, transpose_b, vectorized)) {
            const bool half = elem == GemmElem::F16;
            const bool ran = half ? detail::launch_small_nt<__half>(p, stream)
                                  : detail::launch_small_nt<float>(p, stream);
            if (ran) {
                return cuda_launch_status();
            }
        }
    }

    // A 16-row f16 product is a bandwidth problem, and the FFMA streaming loop
    // reads B exactly once. When the tiled grid would leave the machine part
    // empty -- the decode shapes, where one 64x64 tile column is the whole
    // grid -- it is the better engine (16x4096x4096 0.115 ms against the
    // tile's 0.133, 16x2048x8192 0.105 against 0.134), so it is tried first
    // there. `detail::cuda_narrow_m > 0` forces it for a bench.
    if (elem == GemmElem::F16 && nnops::detail::cuda_narrow_m.load(std::memory_order_relaxed) != 0) {
        const bool force = nnops::detail::cuda_narrow_m.load(std::memory_order_relaxed) > 0;
        if (detail::small_m_applies(p, elem, transpose_a, transpose_b, vectorized) &&
            (force || f16_auto_tile_blocks(p.m, p.n) < f16_auto_tile_slots())) {
            if (detail::launch_small_m<__half>(p, stream)) {
                return cuda_launch_status();
            }
        }
        if (force && detail::small_nt_applies(p, elem, transpose_a, transpose_b, vectorized)) {
            if (detail::launch_small_nt<__half>(p, stream)) {
                return cuda_launch_status();
            }
        }
    }

    // The tiled kernel, while its grid fills the machine.
    if (dtype == DataType::f32) {
        if (f32_dense_call(make_f32_call(p, transpose_a, transpose_b), stream)) {
            return cuda_launch_status();
        }
    } else if (f16_dense_call(
                   make_f16_call(p, transpose_a, transpose_b, dtype == DataType::bf16), stream)) {
        return cuda_launch_status();
    }

    // A product of at most sixteen rows is a bandwidth problem; the narrow-m
    // loop streams B once instead of computing a tile's worth of mma for it.
    if (elem == GemmElem::F16 || elem == GemmElem::F32) {
        const bool half = elem == GemmElem::F16;
        bool ran = false;
        if (detail::small_m_applies(p, elem, transpose_a, transpose_b, vectorized)) {
            ran = half ? detail::launch_small_m<__half>(p, stream) :
                         detail::launch_small_m<float>(p, stream);
        }
        if (!ran && detail::small_nt_applies(p, elem, transpose_a, transpose_b, vectorized)) {
            ran = half ? detail::launch_small_nt<__half>(p, stream) :
                         detail::launch_small_nt<float>(p, stream);
        }
        if (ran && cudaGetLastError() == cudaSuccess) {
            return Status::ok;
        }
    }

    // The tiled kernel again, with the fill gate bypassed.
    if (dtype == DataType::f32) {
        if (f32_dense_call(make_f32_call(p, transpose_a, transpose_b), stream, true)) {
            return cuda_launch_status();
        }
    } else if (f16_dense_call(
                   make_f16_call(p, transpose_a, transpose_b, dtype == DataType::bf16), stream,
                   true)) {
        return cuda_launch_status();
    }
    return Status::unsupported;
}

// ============================================================
// Operator routes
// ============================================================

/// The operator epilogue as the dense engines read it: the attributes'
/// activation and clip, the caller's bias and residual, the operator's alpha
/// and beta.
inline GemmEpilogue gemm_epilogue(const Epilogue& epi, const TensorView* bias, float alpha,
                                  float beta, const TensorView* residual = nullptr,
                                  int64_t ldr = 0)
{
    GemmEpilogue e = gemm_epilogue(epi);
    e.bias = bias != nullptr ? bias->ptr<void>() : nullptr;
    e.alpha = alpha;
    e.beta = beta;
    e.residual = residual != nullptr ? residual->ptr<void>() : nullptr;
    e.ldr = residual != nullptr ? ldr : 0;
    return e;
}

/// Fill the shared dense parameter block from a product's views.
inline GemmParams gemm_params_from_views(const TensorView& a, const TensorView& b,
                                         TensorView& c, const TensorView* bias, int64_t M,
                                         int64_t N, int64_t K, float alpha, float beta,
                                         const Epilogue& epi, const TensorView* residual,
                                         int splits_hint = 0)
{
    GemmParams p;
    p.a = a.ptr<void>();
    p.b = b.ptr<void>();
    p.c = c.ptr<void>();
    p.m = static_cast<int>(M);
    p.n = static_cast<int>(N);
    p.k = static_cast<int>(K);
    p.lda = a.row_stride_elems();
    p.ldb = b.row_stride_elems();
    p.ldc = c.row_stride_elems();
    p.epi = gemm_epilogue(epi, bias, alpha, beta, residual, p.ldc);
    p.splits_hint = splits_hint;
    return p;
}

/// One configured dense product, from the extents down. MatMul and Linear
/// resolve M, N and K (and the residual) in their own front ends; the fill, the
/// batch fold and the engine ladder are the same call for both. `splits_hint`
/// opens the narrow-m loop first (see GemmParams): Linear's gated form sets it
/// for a short M, where that loop's f32 accumulation is both the faster engine
/// and the one whose halves the gate×value combine wants.
inline Status dense_gemm_route(const TensorView& a, const TensorView& b, TensorView& c,
                               const TensorView* bias, int64_t M, int64_t N, int64_t K,
                               float alpha, float beta, bool trans_a, bool trans_b,
                               const Epilogue& epi, const TensorView* residual,
                               cudaStream_t stream, int splits_hint = 0)
{
    GemmParams p = gemm_params_from_views(a, b, c, bias, M, N, K, alpha, beta, epi, residual,
                                          splits_hint);
    if (!gemm_batch_layout(a, b, c, residual, p)) {
        return Status::unsupported;
    }
    gemm_coalesce_unit_m(p, trans_a);
    return dense_gemm_status(p, a.data_type(), trans_a, trans_b, stream);
}

/// The w4a16 twin of `dense_gemm_route`: the same block over a block-packed B.
/// The weight's row stride is already in blocks, which is what the kernel walks.
inline Status q4_gemm_route(const TensorView& a, const TensorView& b, TensorView& c,
                            const TensorView* bias, int64_t M, int64_t N, int64_t K, float alpha,
                            float beta, bool trans_a, bool trans_b, const Epilogue& epi,
                            const TensorView* residual, cudaStream_t stream)
{
    GemmParams p = gemm_params_from_views(a, b, c, bias, M, N, K, alpha, beta, epi, residual);
    if (!gemm_batch_layout(a, b, c, residual, p)) {
        return Status::unsupported;
    }
    return q4_gemm_status(
        make_q4_call(p, trans_a, trans_b, a.data_type() == DataType::bf16, b.data_type()),
        a.data_type(), stream);
}

} // namespace nnops::backend::cuda
