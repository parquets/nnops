/// @file lstm.cpp
/// @brief LSTM operator dispatch.
///
///   i_t, o_t, f_t = f(clip(·)),  c~_t = g(clip(·))   (ONNX gate order i, o, f, c)
///   C_t = f_t ⊙ C_{t-1} + i_t ⊙ c~_t
///   H_t = o_t ⊙ h(C_t)
///
/// The four gates of one hidden block are adjacent columns of the fused gate
/// tile, so a tile pass produces C and H together — the cell state never exists
/// as a separate tensor, and neither does the gate buffer.
///
/// Peepholes (input 7) are not implemented: a non-empty P is rejected rather
/// than silently ignored, since ignoring them would be a wrong answer.

#include "nnops/ops/lstm.hpp"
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

auto resolve_lstm_kernel(Backend backend) -> detail::RecurrentKernelFn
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

detail::RecurrentSpec lstm_spec(const LstmAttributes& a)
{
    detail::RecurrentSpec s;
    s.mode = RecurrentMode::Lstm;
    s.hidden_size = a.hidden_size;
    s.directions = rnn_num_directions(a.direction);
    s.direction = a.direction;
    s.act_f = a.activation_f;
    s.act_g = a.activation_g;
    s.act_h = a.activation_h;
    s.alpha_f = a.alpha_f;
    s.alpha_g = a.alpha_g;
    s.alpha_h = a.alpha_h;
    s.beta_f = a.beta_f;
    s.beta_g = a.beta_g;
    s.beta_h = a.beta_h;
    s.clip = a.clip;
    s.input_forget = a.input_forget;
    return s;
}

constexpr size_t kSlots = 8;

} // anonymous namespace

Status lstm_output_desc(const LstmAttributes& attrs, const RecurrentInputsDesc& in,
                        TensorDesc& y, TensorDesc& y_h, TensorDesc& y_c)
{
    if (in.x.rank < 3 || in.r.rank < 3) {
        return Status::invalid_argument;
    }
    // Position 2 is R; W's slot is not read for the shape.
    const TensorDesc rec_in[] = {in.x, TensorDesc{}, in.r};
    const std::vector<TensorDesc> shape =
        recurrent_output_shape(attrs.hidden_size, rnn_num_directions(attrs.direction),
                               /*with_cell=*/true, rec_in);
    y = shape[0];
    y_h = shape[1];
    y_c = shape[2];
    return Status::ok;
}

Status lstm_validate(const LstmAttributes& attrs, const RecurrentInputsDesc& in,
                   const TensorDesc& y, const TensorDesc& y_h, const TensorDesc& y_c)
{
    TensorDesc slots[8];
    const std::span<const TensorDesc> inputs(slots, detail::recurrent_flatten(in, slots));
    const TensorDesc out_arr[] = {y, y_h, y_c};
    const std::span<const TensorDesc> outputs(out_arr, 3);
    if (attrs.layout != 0) {
        return Status::unsupported;
    }
    return detail::recurrent_check(lstm_spec(attrs), inputs, outputs, /*with_cell=*/true);
}

Status lstm(const LstmAttributes& attrs, TensorView& y, TensorView& y_h, TensorView& y_c,
            const RecurrentInputs& inputs, const ComputeContext& ctx)
{
    TensorView slots[kSlots];
    const std::span<const TensorView> in(slots, detail::recurrent_flatten(inputs, slots));
    TensorView outs[] = {y, y_h, y_c};

    NNOPS_TRY(detail::recurrent_bf16_gate(ctx.backend, outs, in));
    NNOPS_TRY(lstm_validate(attrs, recurrent_descs(inputs), y.desc(), y_h.desc(),
                            y_c.desc()));
    return detail::recurrent_run(ctx.backend, lstm_spec(attrs), resolve_lstm_kernel(ctx.backend),
                                 outs, in, ctx);
}

Status lstm_prepack_weight_desc(const LstmAttributes& attrs, const RecurrentInputs& inputs,
                         const ComputeContext& ctx, TensorDesc& out)
{
    TensorView slots[kSlots];
    const std::span<const TensorView> in(slots, detail::recurrent_flatten(inputs, slots));
    return detail::recurrent_prepack_query(ctx.backend, lstm_spec(attrs), in, ctx, out);
}

Status lstm_prepack_weight(const LstmAttributes& attrs, const RecurrentInputs& inputs, TensorView& dst,
                    const ComputeContext& ctx)
{
    TensorView slots[kSlots];
    const std::span<const TensorView> in(slots, detail::recurrent_flatten(inputs, slots));
    return detail::recurrent_prepack_fill(ctx.backend, lstm_spec(attrs), in, dst, ctx);
}

} // namespace nnops
