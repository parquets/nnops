/// @file matmul.cu
/// @brief CUDA MatMul - the dense GEMM behind the batched, transposable
///        operator front end.
///
/// The op resolves the logical (M, N, K) out of the two transpose flags and
/// hands the kernel the physical row strides, so a pitched tensor's pitch simply
/// becomes the row stride of whichever physical axis is the row. Batch dims
/// broadcast numpy-style from the right and travel as (size, stride) pairs with
/// stride 0 for a broadcast axis; blockIdx.z walks the flattened product.
///
/// The ceiling is rank six (four batch axes), and the flattened batch has to fit
/// the 16-bit blockIdx.z — the front end refuses both rather than truncating, so
/// such a call reports unsupported instead of failing at launch.
///
/// Elementwise contract (mirrors the CPU kernels): C = activate(clamp(beta·C_old
/// + bias + alpha·A·B)), bias indexed by the column and never scaled by alpha,
/// clamp and activation both on the finished sum. f32, f16 and bf16 take that
/// route; an integer pair (u8|s8 × s8) takes matmul_i8_host.hpp and writes the
/// MatMulInteger destinations (s32, s8/u8 requantized, f32/f16 dequantized).
/// A floating A carrying active QuantParams against the same s8 B takes
/// matmul_dq.cuh: A is quantized with its own parameters, the int8 engine runs,
/// and the accumulate is dequantized back into A's dtype.

#include "matmul_dq.cuh"
#include "matmul_i8_host.hpp"
#include "matmul_f32_host.hpp"
#include "matmul_f16_host.hpp"
#include "detail/bench_knobs.hpp"
#include "matmul_op.cuh"
#include "matmul_q6k_host.hpp"
#include "nnops/ops/matmul.hpp"

namespace nnops::backend::cuda {

namespace {

/// The logical (M, K, N) of one MatMul product. A prepacked B carries N but no
/// K -- the reduction comes from A -- and it is always the k-contiguous [N, K]
/// pose, so it resolves as a transposed B with the extents of one.
struct MatMulDims {
    int64_t m, k, kb, n;
    bool trans_b;
};

inline MatMulDims matmul_dims(const MatMulAttributes& attrs, const TensorView& a,
                              const TensorView& b, bool packed_b)
{
    MatMulDims d;
    d.m = attrs.transpose_a ? a.shape(a.rank() - 1) : a.shape(a.rank() - 2);
    d.k = attrs.transpose_a ? a.shape(a.rank() - 2) : a.shape(a.rank() - 1);
    d.trans_b = packed_b ? true : attrs.transpose_b;
    d.kb = packed_b ? d.k : (d.trans_b ? b.shape(b.rank() - 1) : b.shape(b.rank() - 2));
    d.n = packed_b ? b.shape(0) : (d.trans_b ? b.shape(b.rank() - 2) : b.shape(b.rank() - 1));
    return d;
}

} // namespace

Status matmul_cuda(const MatMulAttributes& attrs, TensorView& output,
                   std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    const ::nnops::CudaScratchScope cuda_scratch_scope(ctx);
    const TensorView& a = inputs[0];
    const TensorView& b = inputs[1];
    const TensorView* bias = inputs.size() > 2 ? &inputs[2] : nullptr;
    const cudaStream_t stream = static_cast<cudaStream_t>(ctx.cuda_stream);
    const DataType dt = a.data_type();

    if (is_int8_matmul(dt, b.data_type())) {
        if (output.numel() == 0) {
            return Status::ok;
        }
        I8OutKind kind;
        if (!i8_out_kind(output.data_type(), kind)) {
            return Status::unsupported;
        }
        const bool packed_b = is_cuda_matmul_b(b.layout());
        const MatMulDims d = matmul_dims(attrs, a, b, packed_b);
        if (d.k != d.kb) {
            return Status::invalid_argument;
        }
        return i8_gemm_route(a, b, output, bias, d.m, d.n, d.k, attrs.transpose_a,
                             attrs.transpose_b, packed_b, kind, attrs.epilogue, stream);
    }
    if (b.data_type() == DataType::s8 && (dt == DataType::f32 || dt == DataType::f16)) {
        if (output.numel() == 0) {
            return Status::ok;
        }
        // An inactive parameter set has no defined meaning here (a float A is
        // not a quantized tensor), which is the CPU's answer too.
        return a.quant_params().is_active()
                   ? detail::dq_gemm_route(a, b, output, bias, attrs.transpose_a, attrs.transpose_b,
                                   attrs.act_quant_dtype, attrs.epilogue, stream)
                   : Status::invalid_argument;
    }
    if (b.data_type() == DataType::q6_k) {
        if (output.numel() == 0) {
            return Status::ok;
        }
        if (!attrs.transpose_b || attrs.transpose_a || attrs.alpha != 1.0f ||
            attrs.beta != 0.0f || a.rank() != 2 || output.rank() != 2) {
            return Status::unsupported;
        }
        return q6k_gemm_route(a, b, output, bias, a.shape(0), b.shape(0),
                              a.shape(1), attrs.transpose_a, attrs.transpose_b,
                              attrs.epilogue, nullptr, stream);
    }
    if (is_block_packed_dtype(b.data_type())) {
        if (output.numel() == 0) {
            return Status::ok;
        }
        const MatMulDims d = matmul_dims(attrs, a, b, /*packed_b=*/false);
        if (d.k != d.kb) {
            return Status::invalid_argument;
        }
        return q4_gemm_route(a, b, output, bias, d.m, d.n, d.k, attrs.alpha, attrs.beta,
                             attrs.transpose_a, attrs.transpose_b, attrs.epilogue, nullptr,
                             stream);
    }
    if ((dt != DataType::f32 && dt != DataType::f16 && dt != DataType::bf16) ||
        b.data_type() != dt) {
        return Status::unsupported;
    }
    if (output.numel() == 0) {
        return Status::ok;
    }

    const MatMulDims d = matmul_dims(attrs, a, b, /*packed_b=*/false);
    if (d.k != d.kb) {
        return Status::invalid_argument;
    }
    // One ladder for every float product: the tiled hand-written kernel, the
    // narrow-m pair, then the tile again with its fill gate bypassed.
    return dense_gemm_route(a, b, output, bias, d.m, d.n, d.k, attrs.alpha, attrs.beta,
                            attrs.transpose_a, attrs.transpose_b, attrs.epilogue, nullptr,
                            stream);
}

} // namespace nnops::backend::cuda
