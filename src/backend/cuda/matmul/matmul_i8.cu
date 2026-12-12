/// @file matmul_i8.cu
/// @brief The host front of the hand-written int8 tile: the tile menu, the
///        automatic pick, the launch, and the packed-B pack pass.
///
/// The kernels live in matmul_i8_kernel.cuh and only this translation unit
/// instantiates them. The kernel is a template with three tiles x four poses x
/// two element types x two destination families, and while the dispatch lived
/// inline every translation unit that included it -- matmul.cu, linear.cu and
/// conv2d.cu -- instantiated all forty-eight of them, which tripled a full
/// rebuild. One definition, one set of instantiations, and only this file pays
/// for them.

#include "matmul_i8_host.hpp"
#include "matmul_pack_cuda.h"

#include "matmul_i8_kernel.cuh"
#include "detail/bench_knobs.hpp"

namespace nnops::backend::cuda {

/// Which menu row the automatic path takes. Both choices are the fill's: the two
/// poses differ in which operand arrives along the wrong axis, and a transposed
/// operand can only be staged synchronously, so its cost per MAC is 1/tile rows.
/// A k-contiguous B (NT) leaves only A's vector copy, so the widest tile wins as
/// soon as it has a wave to fill (4096^3: 1.79 ms against 2.33 for the 128x64
/// tile, and 2.31 for the tiled engine it replaces). An n-major B (NN) pays the
/// byte transpose on every tile, and the 128-row tile is what halves it -- but
/// only once the grid is deep enough to keep the machine busy without the extra
/// rows (2.30 against 3.29 there, while at 512^3 the smaller tile is ahead).
int i8_auto_tile(const GemmParams& g, bool trans_b)
{
    const int sm = detail::device_sm_count();
    if (trans_b) {
        const int64_t blocks = int64_t((g.m + 127) / 128) * ((g.n + 127) / 128);
        // The 128x128 tile holds two CTAs an SM, so a grid of a wave or two
        // leaves half the pipe idle and its long epilogue exposed. Measured on
        // the model shapes (ViT-B/DepthAnything MLP and QKV, K = 384..768):
        // 64x64 wins there, while from ~3K blocks (4096^3) the two are equal.
        // Demand several waves before widening.
        return (sm <= 0 || blocks >= int64_t(sm) * 8) ? 2 : 0;
    }
    const int64_t blocks = int64_t((g.m + 127) / 128) * ((g.n + 63) / 64);
    return (sm <= 0 || blocks >= int64_t(sm) * 4) ? 1 : 0;
}

/// The hand-written int8 tile. `tile` picks a candidate explicitly (-1 takes the
/// default row); false means the caller keeps its own engine, which is the
/// contract for a pose this kernel does not cover.
bool i8_dense_tile(GemmI8Params q, DataType a_dt, bool trans_a, bool trans_b,
                          cudaStream_t stream, int tile)
{
    if (a_dt != DataType::s8 && a_dt != DataType::u8) {
        return false;
    }
    const GemmParams& g = q.g;
    if (g.m <= 0 || g.n <= 0 || g.k <= 0) {
        return false;
    }
    if (q.r_a == nullptr || q.r_b == nullptr) {
        return false;
    }
    // The transposed fills read 4-byte words where they can and fall back to
    // a byte scatter where they cannot, so no pose is refused on alignment.
    const int batch = detail::gemm_batch_count(g);
    if (batch <= 0) {
        return false;
    }
    if (tile < 0) {
        tile = i8_auto_tile(g, trans_b);
    }
    if (tile >= detail::kI8TileCount) {
        tile = detail::kI8DefaultTile;
    }
    const bool dequant = q.out == I8OutKind::F32 || q.out == I8OutKind::F16 ||
                         q.out == I8OutKind::BF16;
    if (a_dt == DataType::u8) {
        return dequant ?
                   detail::i8_run_tile<uint8_t, true>(q, trans_a, trans_b, batch, stream, tile) :
                   detail::i8_run_tile<uint8_t, false>(q, trans_a, trans_b, batch, stream, tile);
    }
    return dequant ? detail::i8_run_tile<int8_t, true>(q, trans_a, trans_b, batch, stream, tile) :
                     detail::i8_run_tile<int8_t, false>(q, trans_a, trans_b, batch, stream, tile);
}

// ============================================================
// PackedBQuant — the constant-B blob
// ============================================================

namespace {

/// One block a row: the k-contiguous copy and that row's sum in one read. `TB`
/// is the source orientation (a `[N, K]` B is copied as is, a `[K, N]` one is
/// transposed).
template <bool TB>
__global__ void matmul_pack_b_quant_kernel(const int8_t* __restrict__ src,
                                           int8_t* __restrict__ dst,
                                           int32_t* __restrict__ r_b, int k, int64_t ldb)
{
    const int row = int(blockIdx.x);
    int32_t s = 0;
    for (int i = int(threadIdx.x); i < k; i += int(blockDim.x)) {
        const int8_t v = TB ? src[int64_t(row) * ldb + i] : src[int64_t(i) * ldb + row];
        dst[int64_t(row) * k + i] = v;
        s += int32_t(v);
    }
    detail::i8_block_sum_store(s, r_b + row);
}

} // namespace

TensorDesc matmul_packed_b_quant_desc(const MatMulAttributes& attrs, const TensorDesc& weight)
{
    TensorDesc d{};
    if (weight.rank != 2 || weight.dtype != DataType::s8) {
        return d;
    }
    const int64_t n = attrs.transpose_b ? weight.dims[0] : weight.dims[1];
    const int64_t k = attrs.transpose_b ? weight.dims[1] : weight.dims[0];
    if (n <= 0 || k <= 0 || n > (int64_t(1) << 24) || k > (int64_t(1) << 24)) {
        return d;
    }
    const detail::PackedBQuantGeom g = detail::packed_b_quant_geom(n, k);
    d.rank = 2;
    d.dtype = DataType::s8;
    d.layout = TensorLayout::PackedBCudaQuant;
    d.dims[0] = n;
    d.dims[1] = (g.total + n - 1) / n;
    d.row_stride_elems = d.dims[1];
    return d;
}

Status matmul_packed_b_quant_pack(const MatMulAttributes& attrs, const TensorView& weight,
                                  TensorView& out, const ComputeContext& ctx)
{
    const TensorDesc pose = matmul_packed_b_quant_desc(attrs, weight.desc());
    if (pose.rank == 0 || out.layout() != pose.layout || out.rank() != 2 ||
        out.shape(0) != pose.dims[0] || out.shape(1) != pose.dims[1]) {
        return Status::invalid_argument;
    }
    const int64_t n = pose.dims[0];
    const int64_t k = attrs.transpose_b ? weight.shape(1) : weight.shape(0);
    const detail::PackedBQuantGeom g = detail::packed_b_quant_geom(n, k);
    if (out.numel() * int64_t(data_type_size(out.data_type())) < g.total) {
        return Status::invalid_argument;
    }
    char* const base = out.ptr<char>();
    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    const int8_t* src = weight.ptr<int8_t>();
    const int64_t ldb = weight.row_stride_elems();
    constexpr int kThreads = 128;
    if (attrs.transpose_b) {
        matmul_pack_b_quant_kernel<true><<<unsigned(n), kThreads, 0, stream>>>(
            src, reinterpret_cast<int8_t*>(base + g.data),
            reinterpret_cast<int32_t*>(base + g.r_b), int(k), ldb);
    } else {
        matmul_pack_b_quant_kernel<false><<<unsigned(n), kThreads, 0, stream>>>(
            src, reinterpret_cast<int8_t*>(base + g.data),
            reinterpret_cast<int32_t*>(base + g.r_b), int(k), ldb);
    }
    const QuantParams& qp = weight.quant_params();
    const auto copy_array = [&](const void* p, int64_t off) {
        return p == nullptr || cudaMemcpyAsync(base + off, p, size_t(n * 4),
                                               cudaMemcpyHostToDevice, stream) == cudaSuccess;
    };
    if (!copy_array(qp.zero_point_data, g.zp) || !copy_array(qp.scale_data, g.sc)) {
        cudaGetLastError();
        return Status::internal;
    }
    return cuda_launch_status();
}

} // namespace nnops::backend::cuda
