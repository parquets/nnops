/// @file linear.cu
/// @brief CUDA Linear — the same dense GEMM as MatMul, with a [N, K] weight, a
///        [N] bias and the residual applied after the activation.
///
/// Linear's add_to adds the old output *after* the epilogue, so the kernel takes
/// it as the post-activation residual rather than as beta·C_old: the residual is
/// in place in the output buffer and each thread reads its element before
/// overwriting it. There is no alpha or beta on this operator — the activation
/// is everything the caller asked for. f32, f16 and bf16; an integer pair takes
/// matmul_i8_kernel.cuh's MatMulInteger route (s32, s8/u8, f32/f16 destinations), but
/// not add_to — an integer residual is not folded there yet. A floating x with
/// active QuantParams against the same s8 weight takes matmul_dq.cuh, its add_to
/// refused for the same reason.

#include "matmul_dq.cuh"
#include "matmul_i8_kernel.cuh"
#include "matmul_f32_host.hpp"
#include "matmul_f16_host.hpp"
#include "detail/bench_knobs.hpp"
#include "matmul_op.cuh"
#include "nnops/ops/linear.hpp"
#include "nnops/ops/matmul.hpp" // is_int8_matmul

namespace nnops::backend::cuda {

Status linear_cuda(const LinearAttributes& attrs, TensorView& output,
                   std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const TensorView& x = inputs[0];
    const TensorView& w = inputs[1];
    const TensorView* bias = inputs.size() > 2 ? &inputs[2] : nullptr;
    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);

    // The SwiGLU combine has no CUDA route yet; the op is CPU-only in that form.
    if (attrs.gated) {
        return Status::unsupported;
    }
    const DataType dt = x.data_type();
    const bool packed_b = is_cuda_matmul_b(w.layout());
    const int64_t M = x.shape(x.rank() - 2);
    const int64_t K = x.shape(x.rank() - 1);
    const int64_t N = w.shape(0);
    // A prepacked blob carries N but no K (the reduction comes from x); the raw
    // [N, K] weight must agree with x's.
    const bool k_ok = packed_b || w.shape(1) == K;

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
