/// @file matmul_q4.cu
/// @brief The w4a16 GEMM's entry point: the block-packed weight, the 16-bit
///        activation, and the pose checks around them.
///
/// Both 16-bit element types are instantiated here — eight kernels in all
/// (four poses each), the same tile and the same decode, so neither type pays
/// for a translation unit of its own.

#include "matmul_q4_kernel.cuh"
#include "matmul_q4_host.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace nnops::backend::cuda {

namespace {

template <class Elem> bool q4_dispatch(const Q4Call& call, cudaStream_t stream)
{
    return q4_run<Q4Tile, Elem>(call, stream);
}

/// One row block of the narrow loop on either read: the staged block stream or
/// the per-column global read.
template <class Elem, int BM>
void q4_narrow_launch(const GemmParams& q, const Q4Call& call, int block_bytes, bool direct,
                      dim3 grid, cudaStream_t stream)
{
    if (direct) {
        q4_small_nt_direct_kernel<Elem, BM><<<grid, detail::kSmallNTCols, 0, stream>>>(
            q, call.b_row_blocks, call.fmt, block_bytes);
    } else {
        q4_small_nt_kernel<Elem, BM><<<grid, detail::kSmallNTCols, 0, stream>>>(
            q, call.b_row_blocks, call.fmt, block_bytes);
    }
}

/// The narrow-m GEMV: column-parallel, decode in registers, one f32 plane per
/// split and the dense reduce (which carries the whole epilogue).
template <class Elem> bool q4_launch_small_nt(const Q4Call& call, cudaStream_t stream)
{
    const GemmParams p = call.gemm;
    const int splits = detail::small_nt_splits(p);
    const int64_t bytes = int64_t(splits) * p.m * p.n * int64_t(sizeof(float));
    const detail::GemmWorkspace ws = detail::gemm_workspace_alloc(bytes, stream);
    if (ws.ptr == nullptr) {
        return false;
    }

    GemmParams q = p;
    q.k_splits = splits;
    q.partial = static_cast<float*>(ws.ptr);
    const int block_bytes = int(data_type_block_bytes(DataType(call.fmt)));
    const dim3 grid(static_cast<unsigned>((p.n + detail::kSmallNTCols - 1) / detail::kSmallNTCols),
                    1, static_cast<unsigned>(splits));
    // Which read of the block stream: `-1` automatic, 0 forces the staged read,
    // 1 the per-column one this kernel shipped with. Automatic takes the staged
    // read where it measured ahead — q8_0's 34-byte block costs nine loads a
    // column (1.2-2.0x), and one row against a vocab-sized weight is the case
    // where the stream is the whole call (1.1-1.25x at n = 32000).
    int arm = ::nnops::detail::cuda_q4_narrow.load(std::memory_order_relaxed);
    if (arm < 0) {
        arm = (DataType(call.fmt) == DataType::q8_0 || (p.m == 1 && p.n >= 16384)) ? 0 : 1;
    }
    const bool direct = arm == 1;
    // The row block is the instantiation: a product with eight rows does not pay
    // for sixteen lanes' worth of accumulator chains.
    const int rows = p.m == 1 ? 1 : (p.m <= 4 ? 4 : (p.m <= 8 ? 8 : detail::kSmallMRows));
    if (rows == 1) {
        q4_narrow_launch<Elem, 1>(q, call, block_bytes, direct, grid, stream);
    } else if (rows == 4) {
        q4_narrow_launch<Elem, 4>(q, call, block_bytes, direct, grid, stream);
    } else if (rows == 8) {
        q4_narrow_launch<Elem, 8>(q, call, block_bytes, direct, grid, stream);
    } else {
        q4_narrow_launch<Elem, detail::kSmallMRows>(q, call, block_bytes, direct, grid, stream);
    }
    detail::launch_splitk_reduce<Elem>(q, stream);
    detail::gemm_workspace_free(ws, stream);
    return cudaGetLastError() == cudaSuccess;
}

/// The pose the column-parallel loop covers: a `Linear` weight, at most
/// sixteen rows, one batch element, and a k deep enough for the loop to have
/// something to cut. Everything else is the tile.
///
/// Where this *beats the dense f16 route* is narrower, and measured at
/// 4096x4096 (ms): 1 row 0.115 against 0.136, 2 rows 0.117 against 0.135, 4
/// rows 0.118 against 0.136, then 8 rows 0.186 against 0.144 and 16 rows 0.178
/// against 0.149 — past four rows the decode's four instructions a value
/// outweigh the bytes it saves. The loop still runs to sixteen because there it
/// beats the q4 tile it would otherwise fall back to (0.178 against 0.237): the
/// choice here is between the block weight's own two engines, not against f16.
/// At N = 32000 even one row is only parity (0.92 against 0.84), so the
/// hidden-size GEMM is where the win lives.
inline bool q4_narrow_applies(const Q4Call& call)
{
    return !call.gemm.trans_a && call.gemm.trans_b && call.gemm.m >= 1 &&
           call.gemm.m <= detail::kSmallMRows && call.gemm.batch == 1 &&
           call.gemm.k >= 1024 && call.gemm.n >= 1;
}

} // namespace

bool q4_grouped_call(const Q4Call& call_in, const GemmGroupEntry* group, int experts,
                     const int32_t* off, int32_t* mt_off, cudaStream_t stream)
{
    using S = Q4Tile;
    if (group == nullptr || off == nullptr || mt_off == nullptr || experts <= 0 ||
        call_in.gemm.m <= 0 || call_in.gemm.n <= 0 || call_in.gemm.k <= 0 ||
        call_in.gemm.trans_a || !call_in.gemm.trans_b || call_in.gemm.bf16) {
        return false;
    }
    if (call_in.fmt != int(DataType::q4_0) && call_in.fmt != int(DataType::q4_1) &&
        call_in.fmt != int(DataType::q8_0)) {
        return false;
    }
    const int splits = call_in.gemm.k_splits > 0 ? call_in.gemm.k_splits : 1;
    const dim3 grid(unsigned((call_in.gemm.m + S::BM - 1) / S::BM + experts),
                    unsigned((call_in.gemm.n + S::BN - 1) / S::BN), unsigned(splits));
    if (grid.y > 65535 || grid.z > 65535) {
        return false;
    }
    if (!q4_grouped_prepare<S, __half, true>()) {
        return false;
    }
    F16Params q = f16_params_from(call_in.gemm);
    q.epi.act_lut = gelu_phi_lut();
    q.split_k = splits;
    const int arm = ::nnops::detail::cuda_q4_fill.load(std::memory_order_relaxed);

    // A thin average route count takes the 32x64 row, as on the dense f16
    // route: half the m waste and a fifth resident CTA.
    if (call_in.gemm.m <= 16 * experts) {
        using D = TileThin;
        const dim3 dgrid(unsigned((call_in.gemm.m + D::BM - 1) / D::BM + experts),
                         unsigned((call_in.gemm.n + D::BN - 1) / D::BN), unsigned(splits));
        if (dgrid.y <= 65535 && dgrid.z <= 65535 && q4_grouped_prepare<D, __half, true>()) {
            moe_mtile_kernel<<<1, 1, 0, stream>>>(off, mt_off, experts, D::BM);
            q4_gemm_grouped_kernel<D, __half, true>
                <<<dgrid, D::threads, D::kSmemBytes, stream>>>(q, group, call_in.b_row_blocks,
                                                               call_in.fmt, arm, mt_off, experts);
            return cudaGetLastError() == cudaSuccess;
        }
    }

    moe_mtile_kernel<<<1, 1, 0, stream>>>(off, mt_off, experts, S::BM);
    q4_gemm_grouped_kernel<S, __half, true>
        <<<grid, S::threads, S::kSmemBytes, stream>>>(q, group, call_in.b_row_blocks,
                                                      call_in.fmt, arm, mt_off, experts);
    return cudaGetLastError() == cudaSuccess;
}

bool q4_dense_call(const Q4Call& call_in, cudaStream_t stream)
{
    if (call_in.gemm.m <= 0 || call_in.gemm.n <= 0 || call_in.gemm.k <= 0) {
        return false;
    }
    if (call_in.fmt != int(DataType::q4_0) && call_in.fmt != int(DataType::q4_1) &&
        call_in.fmt != int(DataType::q8_0)) {
        return false;
    }

    // Only A rides cp.async: the weight's block stream is read with plain loads
    // at the block's own alignment, so it imposes no vector bound.
    Q4Call call = call_in;
    call.gemm.vec = ((reinterpret_cast<uintptr_t>(call.gemm.a) % 16) == 0 &&
                     (reinterpret_cast<uintptr_t>(call.gemm.c) % 16) == 0 &&
                     (call.gemm.lda % 8) == 0)
                        ? 1
                        : 0;

    if (q4_narrow_applies(call)) {
        if (call.gemm.bf16 ? q4_launch_small_nt<__nv_bfloat16>(call, stream)
                           : q4_launch_small_nt<__half>(call, stream)) {
            return true;
        }
        // A split plane that could not be had falls back to the tile, which
        // needs no workspace.
    }

    return call.gemm.bf16 ? q4_dispatch<__nv_bfloat16>(call, stream)
                          : q4_dispatch<__half>(call, stream);
}

} // namespace nnops::backend::cuda
