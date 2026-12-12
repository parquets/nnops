#pragma once
/// @file matmul_dq.cuh
/// @brief The offline-quantized-activation GEMM: a floating A carrying
///        QuantParams against an s8 B, quantized to `act_quant_dtype` and run
///        on the int8 tensor-core engine, the int32 accumulate dequantized back
///        into A's dtype.
///
/// MatMul's `is_fp_quant_matmul` pair and Linear (its transposed twin) share
/// this. The CPU's route quantizes A into a dense s8 buffer too whenever it
/// cannot fuse the pack, so the device route starts from the same A_q and rides
/// the engine that is already bit-for-bit with the CPU's integer arithmetic:
///
///     out = (raw − zp_a·R_b[n] − (R_a[m] − K·zp_a)·zp_b[n]) · s_a[m] · s_b[n]
///
/// One product per batch element: the per-token scale table is cut at that
/// batch's first physical row, which is the row base the CPU's batch walk uses.
/// A broadcast A keeps row base 0, since its batch stride is zero.
///
/// A's parameters are the caller's (offline), and may carry a zero point. The
/// activation quantization itself uses the same reciprocal-multiply,
/// round-to-nearest-even, saturating store as the CPU arch kernel.
///
/// The fused epilogue is the engine's (clip + activation); a residual
/// (`Linear`'s add_to) has no fold in the integer engine and is refused here.

#include "matmul_i8_kernel.cuh"
#include "matmul_op.cuh"
#include "quant_rows.cuh"
#include "nnops/core/quant_params.hpp"
#include "nnops/core/tensor_view.hpp"

#include <limits>

namespace nnops::backend::cuda {
namespace detail {

/// One batched product's operands and epilogue. Pointers are the operator's;
/// `act_dt` is the integer storage A is quantized into, and `epi` is the same
/// block every dense route finishes through.
struct DqCall {
    const TensorView* a = nullptr;
    const TensorView* b = nullptr;
    TensorView* c = nullptr;
    const TensorView* bias = nullptr;
    bool trans_a = false;
    bool trans_b = false;
    DataType act_dt = DataType::s8;
    GemmEpilogue epi;
};

inline Status dense_gemm_dq_status(const DqCall& call, cudaStream_t stream)
{
    const TensorView& a = *call.a;
    const TensorView& b = *call.b;
    TensorView& c = *call.c;

    if (call.trans_a) {
        return Status::unsupported;
    }
    const DataType dt = a.data_type();
    const DataType odt = c.data_type();
    if ((dt != DataType::f32 && dt != DataType::f16) || odt != dt) {
        return Status::unsupported;
    }
    if (call.act_dt != DataType::s8 && call.act_dt != DataType::u8) {
        return Status::unsupported;
    }

    const int64_t M = a.shape(a.rank() - 2);
    const int64_t K = a.shape(a.rank() - 1);
    // A prepacked B blob carries N but no K, and is always the k-contiguous
    // [N, K] pose the engine takes as the transposed operand.
    const bool packed_b = is_cuda_matmul_b(b.layout());
    const int64_t N =
        packed_b ? b.shape(0) : (call.trans_b ? b.shape(b.rank() - 2) : b.shape(b.rank() - 1));
    if (M <= 0 || N <= 0 || K <= 0) {
        return Status::ok;
    }

    const QuantParams& qa = a.quant_params();
    // A's parameters must define the quantization this route performs: an
    // inactive set has no meaning for a float A, and a per-channel table is not
    // a per-token one. Both are refused before any device work, the CPU's answer.
    if (!qa.is_active() || (qa.granularity != QuantGranularity::PerTensor &&
                            qa.granularity != QuantGranularity::PerToken)) {
        return Status::invalid_argument;
    }
    const int64_t rows = a.total_rows();
    if (rows <= 0) {
        return Status::ok;
    }
    const bool row_scale = qa.scale_data != nullptr;
    const bool row_zp = qa.zero_point_data != nullptr;
    if ((row_scale || row_zp) && qa.num_scales < rows) {
        return Status::invalid_argument;
    }

    // A_q, then the per-row tables the quantization kernel reads. They stay
    // device-resident for the engine's dequantize (`sc_a_device`).
    int64_t cursor = rows * K;
    int64_t sc_off = -1, zp_off = -1;
    if (row_scale) {
        cursor = (cursor + 15) & ~int64_t(15);
        sc_off = cursor;
        cursor += rows * 4;
    }
    if (row_zp) {
        cursor = (cursor + 15) & ~int64_t(15);
        zp_off = cursor;
        cursor += rows * 4;
    }

    const GemmWorkspace ws = gemm_workspace_alloc(cursor, stream);
    if (ws.ptr == nullptr) {
        return Status::out_of_memory;
    }
    char* base = static_cast<char*>(ws.ptr);
    int8_t* aq = reinterpret_cast<int8_t*>(base);

    const float* sc_dev = nullptr;
    const int32_t* zp_dev = nullptr;
    bool staged = true;
    if (row_scale) {
        sc_dev = reinterpret_cast<const float*>(base + sc_off);
        staged = cudaMemcpyAsync(base + sc_off, qa.scale_data, size_t(rows * 4),
                                 cudaMemcpyHostToDevice, stream) == cudaSuccess;
    }
    if (staged && row_zp) {
        zp_dev = reinterpret_cast<const int32_t*>(base + zp_off);
        staged = cudaMemcpyAsync(base + zp_off, qa.zero_point_data, size_t(rows * 4),
                                 cudaMemcpyHostToDevice, stream) == cudaSuccess;
    }

    Status st = Status::internal;
    if (staged) {
        st = qrows::quantize_fixed(dt, call.act_dt, a.ptr<void>(), rows, K, a.row_stride_elems(),
                                   aq, sc_dev, zp_dev, qa.scale, qa.zero_point, stream);
    }
    if (!is_ok(st)) {
        gemm_workspace_free(ws, stream);
        return st;
    }

    // The quantized view D is described by is dense, which is what makes the
    // batch offsets below dense too.
    const TensorView aq_view(a.shape_span(), call.act_dt, aq, TensorLayout::Dense, qa);
    GemmI8Params layout;
    layout.g.m = static_cast<int>(M);
    layout.g.n = static_cast<int>(N);
    layout.g.k = static_cast<int>(K);
    layout.g.lda = K;  // the quantized copy is dense
    layout.g.ldb = packed_b ? K : b.row_stride_elems();
    layout.g.ldc = c.row_stride_elems();
    if (!gemm_batch_layout(aq_view, b, c, nullptr, layout.g)) {
        gemm_workspace_free(ws, stream);
        return Status::unsupported;
    }
    // The ViT QKV pose (`[S, 1, K] x [K, N]`) is one `[S, K]` product: without
    // this the loop below runs S M=1 products and streams the weight S times.
    gemm_coalesce_unit_m(layout.g, /*transpose_a=*/false);
    const int64_t batch = gemm_batch_count(layout.g);
    const int64_t c_esz = static_cast<int64_t>(data_type_size(odt));

    for (int64_t bi = 0; bi < batch && is_ok(st); ++bi) {
        const int64_t a_off = gemm_batch_offset(layout.g, layout.g.a_bstr, bi);

        GemmI8Params q;
        q.g.a = aq + a_off;
        q.g.b = static_cast<const int8_t*>(b.ptr<void>()) +
                gemm_batch_offset(layout.g, layout.g.b_bstr, bi);
        q.g.c = static_cast<char*>(c.ptr<void>()) +
                gemm_batch_offset(layout.g, layout.g.c_bstr, bi) * c_esz;
        q.bias = call.bias != nullptr ? call.bias->ptr<void>() : nullptr;
        // layout.g.m carries a coalesced unit-M batch as rows.
        q.g.m = layout.g.m;
        q.g.n = static_cast<int>(N);
        q.g.k = static_cast<int>(K);
        q.g.lda = K;
        q.g.ldb = packed_b ? K : b.row_stride_elems();
        q.g.ldc = c.row_stride_elems();
        q.g.epi = call.epi;

        const int64_t row_base = a_off / K;
        q.sc_a = row_scale ? sc_dev + row_base : nullptr;
        q.sc_a_scalar = qa.scale;
        q.sc_a_device = row_scale;
        q.zp_a = row_zp ? zp_dev + row_base : nullptr;
        q.zp_a_scalar = qa.zero_point;
        q.zp_a_device = row_zp;

        const QuantParams& qb = b.quant_params();
        q.zp_b_scalar = qb.zero_point;
        q.sc_b_scalar = qb.scale;
        if (packed_b) {
            // The blob's column sums and per-channel arrays are device memory
            // the pack pass wrote once: shared by every batch element, never
            // staged and never swept.
            const PackedBQuantGeom g = packed_b_quant_geom(N, K);
            const char* const blob = static_cast<const char*>(b.ptr<void>());
            if (qb.zero_point_data != nullptr) {
                q.zp_b = reinterpret_cast<const int32_t*>(blob + g.zp);
                q.zp_b_device = true;
            }
            if (qb.scale_data != nullptr) {
                q.sc_b = reinterpret_cast<const float*>(blob + g.sc);
                q.sc_b_device = true;
            }
            q.r_b = reinterpret_cast<int32_t*>(const_cast<char*>(blob) + g.r_b);
            q.r_b_device = true;
        } else {
            q.zp_b = qb.zero_point_data;
            q.sc_b = qb.scale_data;
        }

        q.out = odt == DataType::f32 ? I8OutKind::F32 : I8OutKind::F16;
        st = dense_gemm_i8_status(q, call.act_dt, /*trans_a=*/false,
                                  packed_b ? true : call.trans_b, stream);
    }

    gemm_workspace_free(ws, stream);
    return st;
}

/// One route for both operators: the operands and poses in, the quantize →
/// integer engine → dequantize path out.
inline Status dq_gemm_route(const TensorView& a, const TensorView& b, TensorView& c,
                            const TensorView* bias, bool trans_a, bool trans_b,
                            DataType act_dt, const Epilogue& epi, cudaStream_t stream)
{
    DqCall call;
    call.a = &a;
    call.b = &b;
    call.c = &c;
    call.bias = bias;
    call.trans_a = trans_a;
    call.trans_b = trans_b;
    call.act_dt = act_dt;
    call.epi = gemm_epilogue(epi);
    return dense_gemm_dq_status(call, stream);
}

} // namespace detail
} // namespace nnops::backend::cuda
