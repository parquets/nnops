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

#include "matmul_op.cuh"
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
        return dequant ? detail::i8_launch_tiles_u8_dq(tile, q, trans_a, trans_b, batch, stream) :
                         detail::i8_launch_tiles_u8_fp(tile, q, trans_a, trans_b, batch, stream);
    }
    return dequant ? detail::i8_launch_tiles_s8_dq(tile, q, trans_a, trans_b, batch, stream) :
                     detail::i8_launch_tiles_s8_fp(tile, q, trans_a, trans_b, batch, stream);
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
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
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
    const auto copy_array = [&](const void* p, int64_t off) -> cudaError_t {
        return p == nullptr ? cudaSuccess
                            : cudaMemcpyAsync(base + off, p, size_t(n * 4),
                                              cudaMemcpyHostToDevice, stream);
    };
    const cudaError_t zp_err = copy_array(qp.zero_point_data, g.zp);
    const cudaError_t sc_err = copy_array(qp.scale_data, g.sc);
    if (zp_err != cudaSuccess || sc_err != cudaSuccess) {
        (void)cudaGetLastError();
        return cuda_error_status(zp_err != cudaSuccess ? zp_err : sc_err);
    }
    return cuda_launch_status();
}

/// The int8 twin of `dense_gemm_status`: stage the per-token/per-channel
/// parameters, sweep the two reductions, run the tile, and return a Status.
Status dense_gemm_i8_status(GemmI8Params q, DataType a_dt, bool trans_a, bool trans_b,
                                   cudaStream_t stream)
{
    const GemmParams& p = q.g;
    if (a_dt != DataType::s8 && a_dt != DataType::u8) {
        return Status::unsupported;
    }
    // The fp write-back requantizes into a storage grid. A raw int32
    // destination has none, so an fp bias or an activation on it has no
    // implementation — refused rather than silently dropped.
    if (q.epi_fp && q.out == I8OutKind::S32) {
        return Status::unsupported;
    }
    if (p.m <= 0 || p.n <= 0 || p.k <= 0) {
        return Status::unsupported;
    }

    // A tile grid past a billion blocks is not a product anyone means to run;
    // the guard keeps the workspace arithmetic below inside int64 without a
    // second thought about the block count.
    const int64_t num_m = (p.m + 63) / 64;
    const int64_t num_n = (p.n + 63) / 64;
    if (num_m * num_n > (int64_t(1) << 30)) {
        return Status::unsupported;
    }

    // The exact-GELU table is one statically initialized device array; the
    // epilogue reads its per-device address only when it runs GeluExact.
    q.g.epi.act_lut =
        q.g.epi.type == EpilogueActivateType::GeluExact ? gelu_phi_lut() : nullptr;

    q.a_row_major = !trans_a;
    q.b_row_major = trans_b;
    q.a_vec = !trans_a && i8_operand_vectorizable(p.a, p.lda);
    q.b_vec = trans_b && i8_operand_vectorizable(p.b, p.ldb);

    const int64_t batch = detail::gemm_batch_count(p);
    const bool need_scale = q.out != I8OutKind::S32;

    // A decode-shaped product (at most sixteen rows) takes the column-parallel
    // narrow kernel: the tile would compute four times the rows it needs, and
    // B is the only operand that matters.
    const bool narrow = !trans_a && p.m >= 1 && p.m <= detail::kI8NarrowRows && p.n >= 4 &&
                        p.k >= 256 && batch == 1 && (reinterpret_cast<uintptr_t>(p.a) % 4 == 0) &&
                        (p.lda % 4 == 0) && (reinterpret_cast<uintptr_t>(p.b) % 4 == 0) &&
                        (p.ldb % 4 == 0);
    const int splits = narrow ? detail::i8_narrow_splits(p) : 1;
    const int64_t partial_bytes =
        (splits > 1) ? int64_t(splits) * batch * int64_t(p.m) * p.n * int64_t(sizeof(int32_t)) : 0;

    // ---- workspace -------------------------------------------------------
    // The two reduction planes, then the staged parameter arrays. Each staged
    // array is a host pointer by contract (the same one the CPU route reads),
    // so the launcher owns its device copy.
    // A prepacked B blob carries its own column sums, so the plane is skipped.
    const bool r_b_given = q.r_b != nullptr && q.r_b_device;
    const int64_t r_a_off = 0;
    const int64_t r_b_off =
        r_b_given ? -1 : r_a_off + batch * int64_t(p.m) * int64_t(sizeof(int32_t));
    int64_t cursor = r_a_off + batch * int64_t(p.m) * int64_t(sizeof(int32_t)) +
                     (r_b_given ? 0 : batch * int64_t(p.n) * int64_t(sizeof(int32_t)));

    const auto stage = [&](const void* src, int64_t bytes, int64_t& off) {
        if (src == nullptr) {
            off = -1;
            return;
        }
        off = cursor;
        cursor += (bytes + 15) & ~int64_t(15);
    };
    int64_t off_zpa = -1, off_zpb = -1, off_sca = -1, off_scb = -1;
    // A per-row table the caller already staged (or a dynamic one the
    // quantization kernel wrote) is device memory: neither staged nor replaced.
    // The same holds for a prepacked B's per-channel arrays.
    const bool sc_a_dev = q.sc_a != nullptr && q.sc_a_device;
    const bool zp_a_dev = q.zp_a != nullptr && q.zp_a_device;
    const bool sc_b_dev = q.sc_b != nullptr && q.sc_b_device;
    const bool zp_b_dev = q.zp_b != nullptr && q.zp_b_device;
    if (!zp_a_dev) {
        stage(q.zp_a, int64_t(p.m) * 4, off_zpa);
    }
    if (!zp_b_dev) {
        stage(q.zp_b, int64_t(p.n) * 4, off_zpb);
    }
    if (need_scale) {
        if (!sc_a_dev) {
            stage(q.sc_a, int64_t(p.m) * 4, off_sca);
        }
        if (!sc_b_dev) {
            stage(q.sc_b, int64_t(p.n) * 4, off_scb);
        }
    }
    const int64_t off_partial = cursor;
    cursor += partial_bytes;

    const detail::GemmWorkspace ws = detail::gemm_workspace_alloc(cursor, stream);
    if (ws.ptr == nullptr) {
        return Status::out_of_memory;
    }
    char* base = static_cast<char*>(ws.ptr);

    q.r_a = reinterpret_cast<int32_t*>(base + r_a_off);
    if (!r_b_given) {
        q.r_b = reinterpret_cast<int32_t*>(base + r_b_off);
    }
    const auto copy_in = [&](const void* src, int64_t off, int64_t bytes) -> cudaError_t {
        if (off < 0) {
            return cudaSuccess;
        }
        return cudaMemcpyAsync(base + off, src, size_t(bytes), cudaMemcpyHostToDevice, stream);
    };
    cudaError_t copy_err = copy_in(q.zp_a, off_zpa, int64_t(p.m) * 4);
    if (copy_err == cudaSuccess) {
        copy_err = copy_in(q.zp_b, off_zpb, int64_t(p.n) * 4);
    }
    if (copy_err == cudaSuccess && need_scale) {
        copy_err = copy_in(q.sc_a, off_sca, int64_t(p.m) * 4);
    }
    if (copy_err == cudaSuccess && need_scale) {
        copy_err = copy_in(q.sc_b, off_scb, int64_t(p.n) * 4);
    }
    if (copy_err != cudaSuccess) {
        detail::gemm_workspace_free(ws, stream);
        (void)cudaGetLastError();
        return cuda_error_status(copy_err);
    }
    q.zp_a = zp_a_dev ? q.zp_a :
             (off_zpa >= 0 ? reinterpret_cast<const int32_t*>(base + off_zpa) : nullptr);
    if (!zp_b_dev) {
        q.zp_b = off_zpb >= 0 ? reinterpret_cast<const int32_t*>(base + off_zpb) : nullptr;
    }
    q.sc_a = sc_a_dev ? q.sc_a :
             (off_sca >= 0 ? reinterpret_cast<const float*>(base + off_sca) : nullptr);
    if (!sc_b_dev) {
        q.sc_b = off_scb >= 0 ? reinterpret_cast<const float*>(base + off_scb) : nullptr;
    }

    // ---- reductions ------------------------------------------------------
    constexpr int kSumThreads = 128;
    const dim3 ra_grid(unsigned(p.m), unsigned(batch), 1);
    const dim3 rb_grid(unsigned(p.n), unsigned(batch), 1);
    if (a_dt == DataType::u8) {
        detail::i8_row_sums_kernel<uint8_t><<<ra_grid, kSumThreads, 0, stream>>>(q, q.r_a);
    } else {
        detail::i8_row_sums_kernel<int8_t><<<ra_grid, kSumThreads, 0, stream>>>(q, q.r_a);
    }
    if (!r_b_given) {
        if (q.b_row_major) {
            detail::i8_col_sums_kernel<<<rb_grid, kSumThreads, 0, stream>>>(q, q.r_b);
        } else {
            // The transposed walk accumulates with atomics; the plane is per call.
            cudaMemsetAsync(q.r_b, 0, size_t(batch) * size_t(p.n) * sizeof(int32_t), stream);
            const int64_t cols_per_block = int64_t(kSumThreads) * 4;
            const dim3 rb_grid2(unsigned((p.n + cols_per_block - 1) / cols_per_block),
                                unsigned(batch), 8);
            detail::i8_col_sums_kernel<<<rb_grid2, kSumThreads, 0, stream>>>(q, q.r_b);
        }
    }

    // ---- narrow m --------------------------------------------------------
    if (narrow) {
        q.a_shift = (a_dt == DataType::u8) ? -128 : 0;
        q.g.k_splits = splits;
        q.g.partial = splits > 1 ? reinterpret_cast<float*>(base + off_partial) : nullptr;
        const bool ok = detail::i8_launch_narrow(q, a_dt, trans_b, splits, stream);
        if (ok && splits > 1) {
            detail::i8_launch_narrow_reduce(q, stream);
        }
        detail::gemm_workspace_free(ws, stream);
        if (!ok) {
            return Status::unsupported;
        }
        return cuda_launch_status();
    }
    // ---- the tile --------------------------------------------------------
    // The hand-written PTX tile owns every pose: its gate is the destination
    // kind, the transposed-side word addressing and a non-empty reduction
    // scratch, all of which the launcher above has already established. A
    // refusal here means an operand whose row stride is not word-addressable,
    // which no engine below covers any more.
    const bool ran = i8_dense_tile(q, a_dt, trans_a, trans_b, stream, -1);
    detail::gemm_workspace_free(ws, stream);
    if (!ran) {
        return Status::unsupported;
    }
    return cuda_launch_status();
}

/// Bind one product's operands, quantization parameters and destination kind,
/// then run the integer engine. MatMul and Linear resolve the extents and the
/// packed-B pose in their own front ends; everything below is the same call.
Status i8_gemm_route(const TensorView& a, const TensorView& b, TensorView& output,
                            const TensorView* bias, int64_t M, int64_t N, int64_t K,
                            bool trans_a, bool trans_b, bool packed_b, I8OutKind kind,
                            const Epilogue& epi, cudaStream_t stream)
{
    GemmI8Params q;
    q.g.a = a.ptr<void>();
    q.g.b = b.ptr<void>();
    q.g.c = output.ptr<void>();
    q.g.m = static_cast<int>(M);
    q.g.n = static_cast<int>(N);
    q.g.k = static_cast<int>(K);
    q.g.lda = a.row_stride_elems();
    q.g.ldb = packed_b ? K : b.row_stride_elems();
    q.g.ldc = output.row_stride_elems();
    q.g.epi = gemm_epilogue(epi);

    if (!gemm_batch_layout(a, b, output, nullptr, q.g)) {
        return Status::unsupported;
    }
    // The ViT QKV pose: `[S, 1, K] x [K, N]` is one `[S, K]` product. Without
    // this the integer engine runs S M=1 tiles, each streaming the weight.
    gemm_coalesce_unit_m(q.g, trans_a);

    const QuantParams& qa = a.quant_params();
    const QuantParams& qb = b.quant_params();
    q.zp_a = qa.zero_point_data;
    q.zp_a_scalar = qa.zero_point;
    q.sc_a = qa.scale_data;
    q.sc_a_scalar = qa.scale;
    q.zp_b_scalar = qb.zero_point;
    q.sc_b_scalar = qb.scale;
    if (packed_b) {
        // The blob's sections: B rows, then the column sums and the per-channel
        // arrays the pack pass wrote once. They are device memory, so the
        // launcher stages nothing and skips the column-sum sweep.
        const bool has_zp = qb.zero_point_data != nullptr;
        const bool has_sc = qb.scale_data != nullptr;
        const detail::PackedBQuantGeom g = detail::packed_b_quant_geom(N, K);
        const char* const base = static_cast<const char*>(b.ptr<void>());
        q.g.b = base + g.data;
        if (has_zp) {
            q.zp_b = reinterpret_cast<const int32_t*>(base + g.zp);
            q.zp_b_device = true;
        }
        if (has_sc) {
            q.sc_b = reinterpret_cast<const float*>(base + g.sc);
            q.sc_b_device = true;
        }
        q.r_b = reinterpret_cast<int32_t*>(const_cast<char*>(base) + g.r_b);
        q.r_b_device = true;
    } else {
        q.zp_b = qb.zero_point_data;
        q.sc_b = qb.scale_data;
    }

    q.out = kind;
    const bool int_out = kind == I8OutKind::S32 || kind == I8OutKind::S8 || kind == I8OutKind::U8;
    if (int_out) {
        const QuantParams& qc = output.quant_params();
        q.out_scale = qc.scale_data != nullptr ? qc.scale_data[0] : qc.scale;
        q.out_zp = qc.zero_point_data != nullptr ? qc.zero_point_data[0] : qc.zero_point;
    }
    // An integer destination whose epilogue needs the value as a float (a
    // folded activation, a clip bound, or a real-valued bias) takes the
    // dequantize → epilogue → requantize write-back, the conv route's epi_fp.
    q.epi_fp = int_out && (epilogue_needs_fp(epi) ||
                           (bias != nullptr && (bias->data_type() == DataType::f32 ||
                                                bias->data_type() == DataType::f16)));
    if (bias != nullptr) {
        q.bias_half = q.epi_fp && bias->data_type() == DataType::f16;
        q.bias_int = q.epi_fp && bias->data_type() == DataType::s32;
        q.bias = q.epi_fp ? bias->ptr<void>() : bias->ptr<int32_t>();
    }
    q.relu = int_out && !q.epi_fp && epi.type == EpilogueActivateType::Relu;
    DeviceScratch quant_sc, quant_zp;
    const Status qst = stage_epi_quant(epi, q, stream, quant_sc, quant_zp);
    if (!is_ok(qst)) {
        return qst;
    }

    // A packed blob is the k-contiguous [N, K] pose whatever the operator's own
    // transpose flag says.
    return dense_gemm_i8_status(q, a.data_type(), trans_a, packed_b ? true : trans_b, stream);
}


} // namespace nnops::backend::cuda
