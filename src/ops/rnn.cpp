/// @file rnn.cpp
/// @brief RNN operator dispatch.
///
///   H_t = g(clip(X_t W^T + H_{t-1} R^T + Wb + Rb))
///
/// One gate, so the fused epilogue is the shortest of the three: activate, store
/// into H, store into Y. The input projection and the tile geometry come from
/// recurrent_common.hpp; see include/nnops/ops/rnn.hpp.

#include "nnops/ops/rnn.hpp"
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

auto resolve_rnn_kernel(Backend backend) -> detail::RecurrentKernelFn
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

detail::RecurrentSpec rnn_spec(const RnnAttributes& a)
{
    detail::RecurrentSpec s;
    s.mode = RecurrentMode::Rnn;
    s.hidden_size = a.hidden_size;
    s.directions = rnn_num_directions(a.direction);
    s.direction = a.direction;
    // RNN has one activation, and the kernel reads the gate one.
    s.act_f = s.act_g = s.act_h = a.activation;
    s.alpha_f = s.alpha_g = s.alpha_h = a.activation_alpha;
    s.beta_f = s.beta_g = s.beta_h = a.activation_beta;
    s.clip = a.clip;
    return s;
}

constexpr size_t kSlots = 8;

} // anonymous namespace

Status rnn_output_desc(const RnnAttributes& attrs, const RecurrentInputsDesc& in,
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

Status rnn_validate(const RnnAttributes& attrs, const RecurrentInputsDesc& in,
                   const TensorDesc& y, const TensorDesc& y_h)
{
    TensorDesc slots[8];
    const std::span<const TensorDesc> inputs(slots, detail::recurrent_flatten(in, slots));
    const TensorDesc out_arr[] = {y, y_h};
    const std::span<const TensorDesc> outputs(out_arr, 2);
    if (attrs.layout != 0) {
        return Status::unsupported;
    }
    return detail::recurrent_check(rnn_spec(attrs), inputs, outputs, /*with_cell=*/false);
}

Status rnn(const RnnAttributes& attrs, TensorView& y, TensorView& y_h,
           const RecurrentInputs& inputs, const ComputeContext& ctx)
{
    TensorView slots[kSlots];
    const std::span<const TensorView> in(slots, detail::recurrent_flatten(inputs, slots));
    TensorView outs[] = {y, y_h};

    NNOPS_TRY(detail::recurrent_bf16_gate(ctx.backend, outs, in));
    NNOPS_TRY(rnn_validate(attrs, recurrent_descs(inputs), y.desc(), y_h.desc()));
    return detail::recurrent_run(ctx.backend, rnn_spec(attrs), resolve_rnn_kernel(ctx.backend),
                                 outs, in, ctx);
}

Status rnn_prepack_weight_desc(const RnnAttributes& attrs, const RecurrentInputs& inputs,
                        const ComputeContext& ctx, TensorDesc& out)
{
    TensorView slots[kSlots];
    const std::span<const TensorView> in(slots, detail::recurrent_flatten(inputs, slots));
    return detail::recurrent_prepack_query(ctx.backend, rnn_spec(attrs), in, ctx, out);
}

Status rnn_prepack_weight(const RnnAttributes& attrs, const RecurrentInputs& inputs, TensorView& dst,
                   const ComputeContext& ctx)
{
    TensorView slots[kSlots];
    const std::span<const TensorView> in(slots, detail::recurrent_flatten(inputs, slots));
    return detail::recurrent_prepack_fill(ctx.backend, rnn_spec(attrs), in, dst, ctx);
}

} // namespace nnops
