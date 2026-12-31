/// @file linear.cu
/// @brief CUDA Linear — the same dense GEMM as MatMul, with a [N, K] weight, a
///        [N] bias and the residual applied after the activation.
///
/// Linear's add_to adds the old output *after* the epilogue, so the kernel takes
/// it as the post-activation residual rather than as beta·C_old: the residual is
/// in place in the output buffer and each thread reads its element before
/// overwriting it. There is no alpha or beta on this operator — the activation
/// is everything the caller asked for.
///
/// The gated form (SwiGLU/GeGLU) reads the weight as [2N, K] and combines the
/// two halves in one output pass (gate_combine.cu): the GEMM writes the pooled
/// [rows, 2N] tile raw, then `epilogue(act(gate)·(value+beta))` goes to the
/// output, with add_to after the epilogue.
///
/// f32, f16 and bf16; an integer pair takes
/// matmul_i8_host.hpp's MatMulInteger route (s32, s8/u8, f32/f16 destinations), but
/// not add_to — an integer residual is not folded there yet. A floating x with
/// active QuantParams against the same s8 weight takes matmul_dq.cuh, its add_to
/// refused for the same reason.

#include "gate_combine.cuh"
#include "gemm_common.cuh"
#include "matmul_dq.cuh"
#include "matmul_i8_host.hpp"
#include "matmul_f32_host.hpp"
#include "matmul_f16_host.hpp"
#include "matmul_q6k_host.hpp"
#include "detail/bench_knobs.hpp"
#include "matmul_op.cuh"
#include "nnops/ops/linear.hpp"
#include "nnops/ops/matmul.hpp" // is_int8_matmul

namespace nnops::backend::cuda {

/// The gated form: one GEMM over the whole [2N, K] weight into a pooled
/// [rows, 2N] tile, then the gate×value combine into the caller's [rows, N]
/// output. Both halves must exist before the combine, so it cannot ride the
/// GEMM's epilogue — but the path is one GEMM plus one output pass, where a
/// graph would otherwise run the GEMM, a slice, an activation and a multiply.
/// The combine applies Linear's epilogue and, after it, add_to.
template <class T>
Status linear_gated_cuda(const LinearAttributes& attrs, TensorView& output, const TensorView& x,
                         const TensorView& w, const TensorView* bias, int64_t M, int64_t K,
                         cudaStream_t stream)
{
    const int64_t n2 = w.shape(0);
    const int64_t n = n2 / 2;
    const int64_t rows = output.total_rows();
    const DataType dt = x.data_type();
    const int64_t esz = static_cast<int64_t>(sizeof(T));

    detail::GemmWorkspace ws =
        detail::gemm_workspace_alloc(rows * n2 * esz, stream);
    if (ws.ptr == nullptr) {
        return Status::out_of_memory;
    }

    // The temporary carries the output's leading dims, so the GEMM's batch
    // strides fall out of its dense rows.
    int64_t tshape[TensorView::kMaxRank] = {};
    const int64_t rank = output.rank();
    for (int64_t d = 0; d + 1 < rank; ++d) {
        tshape[d] = output.shape(d);
    }
    tshape[rank - 1] = n2;
    TensorView tmp(std::span<const int64_t>(tshape, static_cast<size_t>(rank)), dt, ws.ptr,
                   n2 * esz);

    // A short M takes the narrow-m loop first: it accumulates in f32 where the
    // tile's f16 running sum does not, and this path multiplies two such sums
    // together. It is also the faster engine at these row counts.
    const int hint = (M <= 16 && dt != DataType::bf16) ? 1 : 0;
    Status st = dense_gemm_route(x, w, tmp, bias, M, n2, K, /*alpha=*/1.0f, /*beta=*/0.0f,
                                 /*trans_a=*/false, /*trans_b=*/true, Epilogue{}, nullptr,
                                 stream, hint);
    if (is_ok(st)) {
        const auto* base = static_cast<const T*>(tmp.ptr<T>());
        st = gate_combine(dt, attrs.gate_activation, base, n2, base + n, n2, output.ptr<void>(),
                          output.row_stride_elems(), rows, n, attrs.gate_alpha, attrs.gate_beta,
                          attrs.gate_limit, attrs.epilogue, attrs.add_to, stream);
    }
    detail::gemm_workspace_free(ws, stream);
    return st;
}

/// Gated form over a packed Q4/Q4_1 [2N, K] weight: the block GEMM writes the
/// pooled [rows, 2N] tile, then the gate x value combine applies Linear's
/// epilogue (and add_to) into the caller's [rows, N] output.
template <class T>
Status linear_gated_packed_cuda(const LinearAttributes& attrs, TensorView& output,
                                const TensorView& x, const TensorView& w,
                                const TensorView* bias, int64_t M, int64_t K,
                                cudaStream_t stream)
{
    const int64_t n2 = w.shape(0);
    const int64_t n = n2 / 2;
    const int64_t rows = output.total_rows();
    const DataType dt = x.data_type();
    const int64_t esz = static_cast<int64_t>(sizeof(T));

    detail::GemmWorkspace ws = detail::gemm_workspace_alloc(rows * n2 * esz, stream);
    if (ws.ptr == nullptr) {
        return Status::out_of_memory;
    }
    int64_t tshape[TensorView::kMaxRank] = {};
    const int64_t rank = output.rank();
    for (int64_t d = 0; d + 1 < rank; ++d) {
        tshape[d] = output.shape(d);
    }
    tshape[rank - 1] = n2;
    TensorView tmp(std::span<const int64_t>(tshape, static_cast<size_t>(rank)), dt, ws.ptr,
                   n2 * esz);

    Status st = q4_gemm_route(x, w, tmp, bias, M, n2, K, /*alpha=*/1.0f, /*beta=*/0.0f,
                              /*trans_a=*/false, /*trans_b=*/true, Epilogue{}, nullptr, stream);
    if (is_ok(st)) {
        const auto* base = static_cast<const T*>(tmp.ptr<T>());
        st = gate_combine(dt, attrs.gate_activation, base, n2, base + n, n2, output.ptr<void>(),
                          output.row_stride_elems(), rows, n, attrs.gate_alpha, attrs.gate_beta,
                          attrs.gate_limit, attrs.epilogue, attrs.add_to, stream);
    }
    detail::gemm_workspace_free(ws, stream);
    return st;
}

Status linear_cuda(const LinearAttributes& attrs, TensorView& output,
                   std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const TensorView& x = inputs[0];
    const TensorView& w = inputs[1];
    const TensorView* bias = inputs.size() > 2 ? &inputs[2] : nullptr;
    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);

    const DataType dt = x.data_type();
    const bool packed_b = is_cuda_matmul_b(w.layout());
    const int64_t M = x.shape(x.rank() - 2);
    const int64_t K = x.shape(x.rank() - 1);
    const int64_t N = w.shape(0);
    // A prepacked blob carries N but no K (the reduction comes from x); the raw
    // [N, K] weight must agree with x's.
    const bool k_ok = packed_b || w.shape(1) == K;

    // The gated form carries gate and value halves ([2N, K]); the weight may be
    // dense fp or a runtime block-packed Q4_0/Q4_1 stream.
    if (attrs.gated) {
        if (output.numel() == 0) {
            return Status::ok;
        }
        if (packed_b || x.rank() < 2 || w.rank() != 2) {
            return Status::unsupported;
        }
        if (!k_ok) {
            return Status::invalid_argument;
        }
        if (is_block_packed_dtype(w.data_type()) &&
            (w.data_type() == DataType::q4_0 || w.data_type() == DataType::q4_1)) {
            if (dt != DataType::f16) {
                return Status::unsupported;
            }
            return linear_gated_packed_cuda<__half>(attrs, output, x, w, bias, M, K, stream);
        }
        if (w.data_type() != dt || (dt != DataType::f32 && dt != DataType::f16)) {
            return Status::unsupported;
        }
        return dt == DataType::f32
                   ? linear_gated_cuda<float>(attrs, output, x, w, bias, M, K, stream)
                   : linear_gated_cuda<__half>(attrs, output, x, w, bias, M, K, stream);
    }

    if (is_int8_matmul(dt, w.data_type())) {
        if (output.numel() == 0) {
            return Status::ok;
        }
        if (attrs.add_to) {
            return Status::unsupported;
        }
        I8OutKind kind;
        if (!i8_out_kind(output.data_type(), kind)) {
            return Status::unsupported;
        }
        if (!k_ok) {
            return Status::invalid_argument;
        }
        return i8_gemm_route(x, w, output, bias, M, N, K, /*trans_a=*/false, /*trans_b=*/true,
                             packed_b, kind, attrs.epilogue, stream);
    }
    if (w.data_type() == DataType::s8 && (dt == DataType::f32 || dt == DataType::f16)) {
        if (output.numel() == 0) {
            return Status::ok;
        }
        if (attrs.add_to) {
            return Status::unsupported;
        }
        // Linear has no act_quant_dtype of its own; the operator's default (s8)
        // is the only storage this route quantizes into.
        return x.quant_params().is_active()
                   ? detail::dq_gemm_route(x, w, output, bias, /*trans_a=*/false, /*trans_b=*/true,
                                   DataType::s8, attrs.epilogue, stream)
                   : Status::invalid_argument;
    }
    if (w.data_type() == DataType::q6_k) {
        if (output.numel() == 0) {
            return Status::ok;
        }
        if (!k_ok) {
            return Status::invalid_argument;
        }
        if (x.numel() != output.total_rows() * K ||
            output.data_type() != dt) {
            return Status::unsupported;
        }
        return q6k_gemm_route(x, w, output, bias, output.total_rows(), N, K,
                              /*trans_a=*/false, /*trans_b=*/true, attrs.epilogue,
                              attrs.add_to ? &output : nullptr, stream);
    }
    if (is_block_packed_dtype(w.data_type())) {
        if (output.numel() == 0) {
            return Status::ok;
        }
        if (!k_ok) {
            return Status::invalid_argument;
        }
        // add_to is the post-activation residual here, not beta times the old
        // value.
        return q4_gemm_route(x, w, output, bias, M, N, K, /*alpha=*/1.0f, /*beta=*/0.0f,
                             /*trans_a=*/false, /*trans_b=*/true, attrs.epilogue,
                             attrs.add_to ? &output : nullptr, stream);
    }
    if ((dt != DataType::f32 && dt != DataType::f16 && dt != DataType::bf16) ||
        w.data_type() != dt) {
        return Status::unsupported;
    }
    if (output.numel() == 0) {
        return Status::ok;
    }
    if (!k_ok) {
        return Status::invalid_argument;
    }

    // Same ladder as MatMul: Linear's weight is already [N, K], so the pose is
    // the n-major one throughout.
    return dense_gemm_route(x, w, output, bias, M, N, K, /*alpha=*/1.0f, /*beta=*/0.0f,
                            /*trans_a=*/false, /*trans_b=*/true, attrs.epilogue,
                            attrs.add_to ? &output : nullptr, stream);
}

} // namespace nnops::backend::cuda
