/// @file linear.cpp
/// @brief CPU Linear: output = epilogue(X × Wᵀ + bias), optional add_to.
///
/// Linear is MatMul with transpose_b plus an optional per-column bias, so it
/// drives the MatMul kernel instead of duplicating the GEMM:
///
///   - f32/f16 X and W: MatMul's fp route; the output keeps X's dtype.
///   - f32/f16 X × block-packed (Q4_0/Q4_1/Q8_0) W: MatMul's block-quant
///     routes — the fused small-M kernels decode into the accumulator, the
///     packed plan decodes into its panels — so the weight stays in its
///     32-value block form (18/20/34 bytes). The output keeps X's dtype.
///   - u8|s8 X × s8 W:  MatMul's int8 route, with the output dtype taken from
///     `attrs.output_dtype` — f32/f16 dequantizes every int32 accumulate with
///     X's and W's QuantParams, s32/s8/u8 keeps it integral (requantizing the
///     last two with the output's QuantParams).
///
/// Bias and the activation are MatMul's: it adds the bias between the product
/// and the epilogue (an fp bias on an fp output, an int32 bias on an integer
/// one). Linear forwards its third input and sets the epilogue; what is left
/// here is add_to. The pre-activation order folds into the GEMM call even with
/// an active epilogue — `residual_pre_activation` has every route, int8
/// included, add the destination's old contents to the sum before the clamp
/// and the activation — and an identity epilogue folds either way, since the
/// two orders then agree. The post-activation order with an active epilogue
/// goes through a compact M×N temporary instead. add_to on an integer output is
/// not implemented (the residual would need its own requantized add).

#include "nnops/ops/linear.hpp"
#include "nnops/ops/matmul.hpp"
#include "nnops/detail/assert.hpp"
#include "nnops/detail/half.hpp"
#include "backend/cpu/matmul/matmul.h"
#include "backend/cpu/common/dtype_dispatch.hpp"
#include "backend/cpu/common/scratch.hpp"
#include "backend/cpu/simd_kernel/simd_epilogue.hpp"
#include "backend/cpu/simd_kernel/tiled_map.hpp"
#include "backend/cpu/common/gate_combine.hpp"
#include "nnops/detail/validate.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

namespace nnops::backend::cpu {

namespace {

/// fp keeps X's dtype; the quantized path follows attrs.output_dtype, else f32.
DataType linear_output_dtype(const LinearAttributes& attrs, DataType x_dt) noexcept
{
    if (is_float_dtype(x_dt)) {
        return x_dt;
    }
    switch (attrs.output_dtype) {
    case DataType::f16:
    case DataType::s32:
    case DataType::s8:
    case DataType::u8:
        return attrs.output_dtype;
    default:
        return DataType::f32;
    }
}

/// Raw data pointer of a view, for building a promoted (rank-1 → rank-2) view.
void* view_data(const TensorView& t) noexcept
{
    return const_cast<void*>(static_cast<const void*>(t.ptr<uint8_t>()));
}

/// The gated form: one MatMul over the [2N, K] weight into a pooled [rows, 2N]
/// tile, then the gated combine into the caller's [rows, N] output. Both halves
/// must exist before the combine, so the gate cannot ride MatMul's epilogue —
/// but the whole path is one GEMM plus one output pass, where a graph would
/// otherwise run the GEMM, a split, an activation and a multiply.
///
/// The activation comes from `gate_activation`: Silu is SwiGLU, Gelu (tanh) is
/// GeGLU — the form Gemma's FFN needs. The combine itself is the shared
/// gate_combine helper, so MoE's experts and this path evaluate one formula.
template <EpilogueActivateType Act, typename T>
void gated_combine_act(const T* base, int64_t n2, int64_t n, T* out, int64_t out_pitch,
                       int64_t rows, bool add_to, const Epilogue& ep, float alpha, float beta,
                       float limit, const ComputeContext& ctx)
{
    const float* const tag = nullptr;
    const auto vlim = simd::v_set1_f32x8(limit);
    const auto vnlim = simd::v_neg(vlim);
    const auto vbeta = simd::v_set1_f32x8(beta);
    const bool clamp = std::isfinite(limit);

    // act(gate) · (value + beta), both halves clamped to ±limit when finite.
    auto vec = [=](auto g, auto v) {
        if (clamp) {
            g = simd::v_max(simd::v_min(g, vlim), vnlim);
            v = simd::v_max(simd::v_min(v, vlim), vnlim);
        }
        return apply_epilogue_vec(
            ep, tag, simd::v_mul(gate_act_vec<Act>(g, tag, alpha), simd::v_add(v, vbeta)));
    };
    auto scalar = [=](float g, float v) {
        if (clamp) {
            g = std::max(std::min(g, limit), -limit);
            v = std::max(std::min(v, limit), -limit);
        }
        return apply_epilogue(ep, gate_act_scalar<Act>(g, alpha) * (v + beta));
    };

    // Rows are independent: split them over the pool, one tiled map per row.
    // A single-row (decode) or tiny call keeps the map inline so the pool's
    // wake cost does not dominate the combine.
    if (rows <= 4) {
        kernel::tiled_map_simd<T, 2>({base, base + n}, {n2, n2}, out, out_pitch, rows, n, add_to,
                                     vec, scalar);
        return;
    }
    ctx.cpu.run(0, rows, [&](int64_t r) {
        const std::array<const T*, 2> in{base + r * n2, base + n + r * n2};
        const std::array<int64_t, 2> pitch{n2, n2};
        kernel::tiled_map_simd<T, 2>(in, pitch, out + r * out_pitch, out_pitch, 1, n, add_to,
                                     vec, scalar);
    });
}

template <typename T>
Status linear_gated_impl(const LinearAttributes& attrs, TensorView& output,
                         std::span<const TensorView> inputs, int64_t rows, int64_t n2,
                         const ComputeContext& ctx)
{
    const int64_t n = n2 / 2;
    ScratchPtr tmp(ctx, static_cast<size_t>(rows) * static_cast<size_t>(n2) * sizeof(T));
    if (!tmp) {
        return Status::out_of_memory;
    }
    // The temporary keeps the output's leading dims: a batched activation
    // against a rank-2 destination falls out of MatMul's flatten and its batch
    // walk then collapses every slice onto the same rows.
    int64_t tshape[TensorView::kMaxRank] = {};
    const int64_t rank = std::max<int64_t>(output.rank(), 2);
    for (int64_t d = 0; d + 1 < rank; ++d) {
        tshape[d] = output.shape(d);
    }
    tshape[rank - 1] = n2;
    TensorView mt(std::span<const int64_t>(tshape, static_cast<size_t>(rank)), flt_data_type<T>(),
                  tmp.get(), n2 * static_cast<int64_t>(sizeof(T)));

    MatMulAttributes ma;
    ma.transpose_b = true;
    ma.epilogue = Epilogue{}; // the combine applies Linear's
    NNOPS_TRY(matmul_cpu(ma, mt, inputs, ctx));

    T* base = mt.ptr<T>();
    T* out = output.ptr<T>();
    const int64_t out_pitch = output.row_stride_elems();
    const Epilogue ep = attrs.epilogue;
    const bool add_to = attrs.add_to;

    switch (attrs.gate_activation) {
    case EpilogueActivateType::Silu:
        gated_combine_act<EpilogueActivateType::Silu>(base, n2, n, out, out_pitch, rows, add_to, ep,
                                                      attrs.gate_alpha, attrs.gate_beta,
                                                      attrs.gate_limit, ctx);
        return Status::ok;
    case EpilogueActivateType::Gelu:
        gated_combine_act<EpilogueActivateType::Gelu>(base, n2, n, out, out_pitch, rows, add_to, ep,
                                                      attrs.gate_alpha, attrs.gate_beta,
                                                      attrs.gate_limit, ctx);
        return Status::ok;
    case EpilogueActivateType::Relu:
        gated_combine_act<EpilogueActivateType::Relu>(base, n2, n, out, out_pitch, rows, add_to, ep,
                                                      attrs.gate_alpha, attrs.gate_beta,
                                                      attrs.gate_limit, ctx);
        return Status::ok;
    case EpilogueActivateType::Sigmoid:
        gated_combine_act<EpilogueActivateType::Sigmoid>(base, n2, n, out, out_pitch, rows, add_to,
                                                         ep, attrs.gate_alpha, attrs.gate_beta,
                                                         attrs.gate_limit, ctx);
        return Status::ok;
    case EpilogueActivateType::Tanh:
        gated_combine_act<EpilogueActivateType::Tanh>(base, n2, n, out, out_pitch, rows, add_to, ep,
                                                      attrs.gate_alpha, attrs.gate_beta,
                                                      attrs.gate_limit, ctx);
        return Status::ok;
    case EpilogueActivateType::None:
        gated_combine_act<EpilogueActivateType::None>(base, n2, n, out, out_pitch, rows, add_to, ep,
                                                      attrs.gate_alpha, attrs.gate_beta,
                                                      attrs.gate_limit, ctx);
        return Status::ok;
    default:
        break;
    }
    return Status::unsupported;
}

/// out += src over every row; MatMul already put bias and activation through
/// `src`. That is the epilogue helper's post-activation add with an identity
/// epilogue, so the arithmetic is the shared vector kernel's.
template <class T>
void residual_add(TensorView& out, const TensorView& src, const ComputeContext& ctx)
{
    const int64_t cols = out.shape(out.rank() - 1);
    const int64_t rows = out.total_rows();
    if (cols <= 0 || rows <= 0) {
        return;
    }

    ctx.cpu.run(0, rows, [&](int64_t r) {
        epilogue_inplace<T>(1, static_cast<int>(cols), out.ptr<T>(static_cast<size_t>(r)),
                            static_cast<int>(out.row_stride_elems()),
                            static_cast<const T*>(nullptr), Epilogue{},
                            src.ptr<T>(static_cast<size_t>(r)), true);
    });
}

} // anonymous namespace

Status linear_cpu(const LinearAttributes& attrs, TensorView& output,
                  std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    NNOPS_ASSERT(inputs.size() >= 2 && inputs.size() <= 3);
    const auto& x = inputs[0];
    const auto& w = inputs[1];
    const bool has_bias = inputs.size() > 2;

    NNOPS_ASSERT(x.rank() >= 1);
    NNOPS_ASSERT(w.rank() == 2);

    const DataType x_dt = x.data_type();
    const DataType w_dt = w.data_type();
    const DataType out_dt = linear_output_dtype(attrs, x_dt);
    NNOPS_ASSERT(output.data_type() == out_dt);

    const bool quant = is_int8_matmul(x_dt, w_dt);
    // A block-packed weight (Q4_0/Q4_1/Q8_0) is self-describing and decodes to
    // X's type inside MatMul, so it pairs with a float activation only.
    // f32/f16 decode into the uniform panels; on aarch64 bf16 decodes into the
    // BFMMLA layout.
    const bool block_rhs = is_block_packed_dtype(w_dt) &&
                           (x_dt == DataType::f32 || x_dt == DataType::f16 ||
                            (nnops::detail::bf16_cpu_enabled && x_dt == DataType::bf16));
    NNOPS_ASSERT(quant || block_rhs || (x_dt == w_dt && is_float_dtype(x_dt)));
    // Integer output -> int32 bias (MatMul's rule).
    const bool int_out =
        out_dt == DataType::s32 || out_dt == DataType::s8 || out_dt == DataType::u8;
    NNOPS_ASSERT_MSG(!(attrs.add_to && int_out), "Linear: add_to needs an fp output");
    if (has_bias) {
        NNOPS_ASSERT(inputs[2].data_type() == (int_out ? DataType::s32 : out_dt));
        NNOPS_ASSERT(inputs[2].numel() >= w.shape(0));
    }

    const int64_t K = x.shape(x.rank() - 1);
    // In the gated form the weight is [2N, K] and the output's last dim is N.
    const int64_t N = attrs.gated ? w.shape(0) / 2 : w.shape(0);

    // A rank-1 X (and its [N] output) is one row over the same buffers.
    std::optional<TensorView> x_row, out_row;
    if (x.rank() == 1) {
        const int64_t xs[2] = {1, K};
        x_row.emplace(std::span<const int64_t>(xs, 2), x_dt, view_data(x),
                      K * static_cast<int64_t>(data_type_size(x_dt)), x.layout(), x.quant_params());
        const int64_t os[2] = {1, N};
        // The quant params ride along: an s8/u8 output requantizes with them.
        out_row.emplace(std::span<const int64_t>(os, 2), out_dt, view_data(output),
                        N * static_cast<int64_t>(data_type_size(out_dt)), output.layout(),
                        output.quant_params());
    }
    TensorView& ov = out_row ? *out_row : output;

    TensorView minputs[3] = {x_row ? *x_row : x, w, TensorView{}};
    if (has_bias) {
        minputs[2] = inputs[2];
    }
    const std::span<const TensorView> min(minputs, has_bias ? size_t{3} : size_t{2});

    if (attrs.gated) {
        if (x_dt == DataType::bf16) {
#ifdef NNOPS_ARCH_AARCH64
            return linear_gated_impl<bfloat16>(attrs, ov, min, ov.total_rows(), w.shape(0), ctx);
#else
            return Status::unsupported;
#endif
        }
        return x_dt == DataType::f32 ? linear_gated_impl<float>(attrs, ov, min, ov.total_rows(),
                                                                w.shape(0), ctx) :
                                       linear_gated_impl<half>(attrs, ov, min, ov.total_rows(),
                                                               w.shape(0), ctx);
    }

    MatMulAttributes ma;
    ma.transpose_b = true;
    ma.output_dtype = out_dt; // read only on the int8 route
    ma.epilogue = attrs.epilogue;

    // The pre-activation residual folds into the GEMM: every route — fp,
    // block-quant and int8 — adds the destination's old contents to the product
    // before the clamp and the activation. An identity epilogue folds either
    // way, since the two orders then agree.
    const bool fold =
        attrs.add_to && (attrs.residual_pre_activation || !epilogue_is_active(attrs.epilogue));
    ma.residual_pre_activation = fold;

    if (attrs.add_to && !fold) {
        // MatMul writes a compact temporary; the residual is added after its epilogue.
        const int64_t out_rows = ov.total_rows();
        ScratchPtr tmp(ctx, static_cast<size_t>(out_rows) * static_cast<size_t>(N) *
                    data_type_size(out_dt));
        TensorView mt(ov.shape_span(), out_dt, tmp.get());
        matmul_cpu(ma, mt, min, ctx);

        if (out_dt == DataType::f32) {
            residual_add<float>(ov, mt, ctx);
        } else if (out_dt == DataType::bf16) {
#ifdef NNOPS_ARCH_AARCH64
            residual_add<bfloat16>(ov, mt, ctx);
#else
            return Status::unsupported;
#endif
        } else {
            residual_add<half>(ov, mt, ctx);
        }
        return Status::ok;
    }

    // MatMul's status is Linear's — e.g. a prepacked weight whose K disagrees
    // with the activation is refused there, and the caller must see that.
    return matmul_cpu(ma, ov, min, ctx);
}

} // namespace nnops::backend::cpu
