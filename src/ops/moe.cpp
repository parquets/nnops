/// @file moe.cpp
/// @brief MoE (Mixture-of-Experts) operator dispatch.

#include "nnops/ops/moe.hpp"
#include "nnops/detail/assert.hpp"
#include "dispatch.hpp"
#include "nnops/detail/shape_inference.hpp"

#include <vector>

namespace nnops {

NNOPS_DECLARE_CPU(MoEAttributes, moe_cpu)
NNOPS_DECLARE_CUDA(MoEAttributes, moe_cuda)

namespace {

constexpr size_t kMoESlots = 9;

/// Flatten the named slots into the kernel's positional span. Trailing absent
/// optionals are dropped; an interior absent slot stays, since the slots after
/// it are still addressed by position. Five slots is the floor (the last
/// required input is fc2_experts_weights).
template <class T>
size_t flatten(const MoEInputsT<T>& in, T (&slots)[kMoESlots])
{
    slots[0] = in.input;
    slots[1] = in.router_probs;
    slots[2] = in.fc1_experts_weights;
    slots[3] = in.fc1_experts_bias;
    slots[4] = in.fc2_experts_weights;
    slots[5] = in.fc2_experts_bias;
    slots[6] = in.fc3_experts_weights;
    slots[7] = in.fc3_experts_bias;
    slots[8] = in.router_weights;

    size_t n = kMoESlots;
    while (n > 5 && detail::absent(slots[n - 1])) {
        --n;
    }
    return n;
}

} // anonymous namespace

Status moe_output_desc(const MoEAttributes&, const MoEInputsDesc& in, TensorDesc& out)
{
    if (in.input.rank < 1) {
        return Status::invalid_argument;
    }
    const TensorDesc shape_in[] = {in.input};
    out = moe_output_shape(shape_in)[0];
    return Status::ok;
}

Status moe_validate(const MoEAttributes&, const MoEInputsDesc& in, const TensorDesc& out)
{
    TensorDesc slots[kMoESlots];
    const size_t n = flatten(in, slots);
    const std::span<const TensorDesc> inputs(slots, n);
    const TensorDesc out_arr[] = {out};
    const std::span<const TensorDesc> outputs(out_arr, 1);
    // At least 5 inputs (input, router_probs, fc1_w, fc1_b, fc2_w); fc1_b and
    // the tail may be omitted or passed as an empty view, so only the count
    // bounds and the required head are checked here.
    NNOPS_TRY(detail::check_counts(inputs.size(), outputs.size(), 5, 9, 1));
    return detail::require(is_layout_supported(inputs[0].layout, LayoutSupport::Any));
}

Status moe(const MoEAttributes& attrs, TensorView& out, const MoEInputs& inputs,
           const ComputeContext& ctx)
{
    TensorView slots[kMoESlots];
    const size_t n = flatten(inputs, slots);

    if (out.is_empty()) {
        return Status::invalid_argument;
    }

    // Required: input, router_probs, fc1_w, fc2_w. fc1_b sits at index 3 and
    // may be empty.
    for (size_t i : {size_t{0}, size_t{1}, size_t{2}, size_t{4}}) {
        if (slots[i].is_empty()) {
            return Status::invalid_argument;
        }
    }
    const DataType dt0 = slots[0].data_type();
    if (!detail::dtype_in<DataType::f32, DataType::f16>(ctx.backend, dt0)) {
        return Status::unsupported;
    }
    // The three expert weights (fc1, fc2, fc3) may be block-packed
    // (Q4_0/Q4_1/Q8_0) — the forms MatMul already takes as a right-hand side —
    // while the activations, the biases and the router stay in the activation
    // dtype.
    for (size_t i = 0; i < n; ++i) {
        if (slots[i].is_empty() || slots[i].data_type() == dt0) {
            continue;
        }
        const bool weight = (i == 2 || i == 4 || i == 6);
        if (!weight || !is_block_packed_dtype(slots[i].data_type())) {
            return Status::invalid_argument;
        }
    }

    NNOPS_TRY(moe_validate(attrs, moe_descs(inputs), out.desc()));

    switch (ctx.backend) {
    case Backend::CPU:
        return backend::cpu::moe_cpu(attrs, out, std::span<const TensorView>(slots, n), ctx);
#if defined(NNOPS_HAS_CUDA)
    case Backend::CUDA:
        return backend::cuda::moe_cuda(attrs, out, std::span<const TensorView>(slots, n), ctx);
#endif
    default:
        return Status::unsupported;
    }
}

} // namespace nnops
