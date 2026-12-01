/// @file gru.cpp
/// @brief GRU operator dispatch.
///
///   z_t = f(clip(X_t Wz^T + H_{t-1} Rz^T + Wbz + Rbz))
///   r_t = f(clip(X_t Wr^T + H_{t-1} Rr^T + Wbr + Rbr))
///   h~_t = g(clip(X_t Wh^T + (r_t ⊙ H_{t-1}) Rh^T + Wbh + Rbh))     lbr = 0
///   h~_t = g(clip(X_t Wh^T + r_t ⊙ (H_{t-1} Rh^T + Rbh) + Wbh))     lbr = 1
///   H_t = (1 - z_t) ⊙ h~_t + z_t ⊙ H_{t-1}
///
/// Two phases per timestep, because h~ needs r. The first pass covers z and r and
/// leaves r⊙H_{t-1} (or r) behind for the second, whose epilogue finishes the
/// step; linear_before_reset moves Rbh across the reset gate and needs the
/// recurrent product for h unsummed, which is the only reason that variant costs
/// a second accumulator. Both cost the same flops.

#include "nnops/ops/gru.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"
#include "recurrent_common.hpp"

#include "backend/cpu/rnn/recurrent.h"
#if defined(NNOPS_HAS_CUDA)
#include "backend/cuda/rnn/recurrent.h"
#endif

namespace nnops {

namespace {

auto resolve_gru_kernel(Backend backend) -> detail::RecurrentKernelFn
{
    switch (backend) {
    case Backend::CPU:
        return backend::cpu::recurrent_cpu;
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::recurrent_cuda;
#endif
    default:
        return nullptr;
    }
}

detail::RecurrentSpec gru_spec(const GruAttributes& a)
{
    detail::RecurrentSpec s;
    s.mode = RecurrentMode::Gru;
    s.hidden_size = a.hidden_size;
    s.directions = rnn_num_directions(a.direction);
    s.direction = a.direction;
    s.act_f = a.activation_f;
    s.act_g = a.activation_g;
    s.act_h = a.activation_g;
    s.alpha_f = a.alpha_f;
    s.alpha_g = a.alpha_g;
    s.alpha_h = a.alpha_g;
    s.beta_f = a.beta_f;
    s.beta_g = a.beta_g;
    s.beta_h = a.beta_g;
    s.clip = a.clip;
    s.linear_before_reset = a.linear_before_reset;
    return s;
}

constexpr size_t kSlots = 8;

} // anonymous namespace

Status gru_output_desc(const GruAttributes& attrs, const RecurrentInputsDesc& in,
                       TensorDesc& y, TensorDesc& y_h)
{
    if (in.x.rank < 3 || in.r.rank < 3) {
        return Status::invalid_argument;
    }
    // Position 2 is R; W's slot is not read for the shape.
    const TensorDesc rec_in[] = {in.x, TensorDesc{}, in.r};
    const std::vector<TensorDesc> shape =
        recurrent_output_shape(attrs.hidden_size, rnn_num_directions(attrs.direction),
                               /*with_cell=*/false, rec_in);
    y = shape[0];
    y_h = shape[1];
    return Status::ok;
}

Status gru_validate(const GruAttributes& attrs, const RecurrentInputsDesc& in,
                   const TensorDesc& y, const TensorDesc& y_h)
{
    TensorDesc slots[8];
    const std::span<const TensorDesc> inputs(slots, detail::recurrent_flatten(in, slots));
    const TensorDesc out_arr[] = {y, y_h};
    const std::span<const TensorDesc> outputs(out_arr, 2);
    if (attrs.layout != 0) {
        return Status::unsupported;
    }
    return detail::recurrent_check(gru_spec(attrs), inputs, outputs, /*with_cell=*/false);
}

Status gru(const GruAttributes& attrs, TensorView& y, TensorView& y_h,
           const RecurrentInputs& inputs, const ComputeContext& ctx)
{
    TensorView slots[kSlots];
    const std::span<const TensorView> in(slots, detail::recurrent_flatten(inputs, slots));
    TensorView outs[] = {y, y_h};

    NNOPS_TRY(detail::recurrent_bf16_gate(ctx.backend, outs, in));
    NNOPS_TRY(gru_validate(attrs, recurrent_descs(inputs), y.desc(), y_h.desc()));
    return detail::recurrent_run(ctx.backend, gru_spec(attrs), resolve_gru_kernel(ctx.backend),
                                 outs, in, ctx);
}

Status gru_prepack_weight_desc(const GruAttributes& attrs, const RecurrentInputs& inputs,
                        const ComputeContext& ctx, TensorDesc& out)
{
    TensorView slots[kSlots];
    const std::span<const TensorView> in(slots, detail::recurrent_flatten(inputs, slots));
    return detail::recurrent_prepack_query(ctx.backend, gru_spec(attrs), in, ctx, out);
}

Status gru_prepack_weight(const GruAttributes& attrs, const RecurrentInputs& inputs, TensorView& dst,
                   const ComputeContext& ctx)
{
    TensorView slots[kSlots];
    const std::span<const TensorView> in(slots, detail::recurrent_flatten(inputs, slots));
    return detail::recurrent_prepack_fill(ctx.backend, gru_spec(attrs), in, dst, ctx);
}

} // namespace nnops
