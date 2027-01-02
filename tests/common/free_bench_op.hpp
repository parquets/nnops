#pragma once

#include "common/desc_span_api.hpp"
/// @file free_bench_op.hpp
/// @brief The object shape the operator benchmarks still write, over the free API.
///
/// The library exposes operators as free functions only. A benchmark that
/// keeps one configured operator alive across a timing loop is holding "these
/// attributes, this backend" as a value — which is all these holders are. Each
/// call forwards to the free function with the holder's backend stamped onto
/// the context, the same thing create(attrs, backend) used to fix.
///
/// This is bench scaffolding, not a library surface: nothing here dispatches,
/// allocates, or is visible to a caller of nnops.

#include "nnops/core/compute_context.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/ops/attention.hpp"
#include "nnops/ops/linear.hpp"
#include "nnops/ops/linear_attention.hpp"
#include "nnops/ops/matmul.hpp"
#include "nnops/ops/moe.hpp"
#include "nnops/ops/multi_latent_attention.hpp"
#include "nnops/ops/gru.hpp"
#include "nnops/ops/lstm.hpp"
#include "nnops/ops/recurrent.hpp"
#include "nnops/ops/rnn.hpp"
#include "nnops/ops/rope.hpp"

#include <memory>
#include <span>
#include <vector>

namespace nnops::test {

/// What a bench drives: the output query, the call, and the two-step prepack.
class BenchOp {
public:
    virtual ~BenchOp() = default;

    virtual std::vector<TensorDesc> getOutputTensorDesc(
        std::span<const TensorDesc> inputs) const = 0;

    virtual Status compute(std::span<TensorView> outputs,
                           std::span<const TensorView> inputs,
                           const ComputeContext& ctx = {}) = 0;

    Status compute(TensorView& output, std::span<const TensorView> inputs,
                   const ComputeContext& ctx = {})
    {
        return compute(std::span<TensorView>(&output, 1), inputs, ctx);
    }

    /// Query (empty outputs[0]) or fill, matching the library pair.
    virtual void prepackWeights(std::span<const TensorView> inputs,
                                std::span<TensorView> outputs,
                                const ComputeContext& ctx = {})
    {
        (void)inputs;
        (void)outputs;
        (void)ctx;
    }
};

namespace detail {

/// The context a free call gets: the caller's, with this holder's backend.
inline ComputeContext with_backend(const ComputeContext& ctx, Backend backend)
{
    ComputeContext c = ctx;
    c.backend = backend;
    return c;
}

/// The query view for a packed blob: descriptor metadata plus the source
/// weight's quantization parameters and the blob's row pitch.
inline TensorView query_view(const TensorDesc& d, const TensorView& source)
{
    const std::vector<int64_t> shape(d.dims.begin(), d.dims.begin() + d.rank);
    const int64_t unit = static_cast<int64_t>(data_type_size(d.dtype));
    return TensorView(shape, d.dtype, nullptr, d.row_stride_elems * unit, d.layout,
                      source.quant_params());
}

}  // namespace detail

/// MatMul with an optional bias; the prepack pair is MatMul's own.
class MatMulOp final : public BenchOp {
public:
    using BenchOp::compute;

    static std::unique_ptr<MatMulOp> create(const MatMulAttributes& attrs = {},
                                            Backend backend = Backend::CPU)
    {
        return std::unique_ptr<MatMulOp>(new MatMulOp(attrs, backend));
    }

    std::vector<TensorDesc> getOutputTensorDesc(
        std::span<const TensorDesc> inputs) const override
    {
        TensorDesc d;
        if (!is_ok(matmul_output_desc(attrs_, inputs, d))) {
            return {};
        }
        return {d};
    }

    Status compute(std::span<TensorView> outputs, std::span<const TensorView> inputs,
                   const ComputeContext& ctx = {}) override
    {
        return matmul(attrs_, outputs[0], inputs[0], inputs[1],
                      inputs.size() > 2 ? inputs[2] : TensorView{},
                      detail::with_backend(ctx, backend_));
    }

    void prepackWeights(std::span<const TensorView> inputs,
                        std::span<TensorView> outputs,
                        const ComputeContext& ctx = {}) override
    {
        if (inputs.empty() || outputs.empty()) {
            return;
        }
        const ComputeContext c = detail::with_backend(ctx, backend_);
        if (outputs[0].is_empty()) {
            TensorDesc d;
            if (!is_ok(matmul_prepack_weight_desc(attrs_, inputs[0], c, d))) {
                return;
            }
            outputs[0] = detail::query_view(d, inputs[0]);
            return;
        }
        (void)matmul_prepack_weight(attrs_, inputs[0], outputs[0], c);
    }

private:
    MatMulOp(const MatMulAttributes& attrs, Backend backend)
        : attrs_(attrs), backend_(backend) {}

    MatMulAttributes attrs_;
    Backend backend_;
};

/// Linear: MatMul with the weight's transpose fixed.
class LinearOp final : public BenchOp {
public:
    using BenchOp::compute;

    static std::unique_ptr<LinearOp> create(const LinearAttributes& attrs = {},
                                            Backend backend = Backend::CPU)
    {
        return std::unique_ptr<LinearOp>(new LinearOp(attrs, backend));
    }

    std::vector<TensorDesc> getOutputTensorDesc(
        std::span<const TensorDesc> inputs) const override
    {
        TensorDesc d;
        if (!is_ok(linear_output_desc(attrs_, inputs, d))) {
            return {};
        }
        return {d};
    }

    Status compute(std::span<TensorView> outputs, std::span<const TensorView> inputs,
                   const ComputeContext& ctx = {}) override
    {
        return linear(attrs_, outputs[0], inputs[0], inputs[1],
                      inputs.size() > 2 ? inputs[2] : TensorView{},
                      detail::with_backend(ctx, backend_));
    }

    void prepackWeights(std::span<const TensorView> inputs,
                        std::span<TensorView> outputs,
                        const ComputeContext& ctx = {}) override
    {
        if (inputs.empty() || outputs.empty()) {
            return;
        }
        const ComputeContext c = detail::with_backend(ctx, backend_);
        if (outputs[0].is_empty()) {
            TensorDesc d;
            if (!is_ok(linear_prepack_weight_desc(attrs_, inputs[0], c, d))) {
                return;
            }
            outputs[0] = detail::query_view(d, inputs[0]);
            return;
        }
        (void)linear_prepack_weight(attrs_, inputs[0], outputs[0], c);
    }

private:
    LinearOp(const LinearAttributes& attrs, Backend backend)
        : attrs_(attrs), backend_(backend) {}

    LinearAttributes attrs_;
    Backend backend_;
};

/// MoE: the nine positional slots map onto the named inputs.
class MoEOp final : public BenchOp {
public:
    using BenchOp::compute;

    static std::unique_ptr<MoEOp> create(const MoEAttributes& attrs = {},
                                         Backend backend = Backend::CPU)
    {
        return std::unique_ptr<MoEOp>(new MoEOp(attrs, backend));
    }

    std::vector<TensorDesc> getOutputTensorDesc(
        std::span<const TensorDesc> inputs) const override
    {
        TensorDesc d;
        if (!is_ok(moe_output_desc(attrs_, inputs, d))) {
            return {};
        }
        return {d};
    }

    Status compute(std::span<TensorView> outputs, std::span<const TensorView> inputs,
                   const ComputeContext& ctx = {}) override
    {
        MoEInputs in;
        const auto at = [inputs](size_t i) {
            return i < inputs.size() ? inputs[i] : TensorView{};
        };
        in.input               = at(0);
        in.router_probs        = at(1);
        in.fc1_experts_weights = at(2);
        in.fc1_experts_bias    = at(3);
        in.fc2_experts_weights = at(4);
        in.fc2_experts_bias    = at(5);
        in.fc3_experts_weights = at(6);
        in.fc3_experts_bias    = at(7);
        in.router_weights      = at(8);
        return moe(attrs_, outputs[0], in, detail::with_backend(ctx, backend_));
    }

private:
    MoEOp(const MoEAttributes& attrs, Backend backend)
        : attrs_(attrs), backend_(backend) {}

    MoEAttributes attrs_;
    Backend backend_;
};


namespace detail {

inline AttentionInputs attention_slots(std::span<const TensorView> in)
{
    AttentionInputs a;
    const auto at = [in](size_t i) { return i < in.size() ? in[i] : TensorView{}; };
    a.query = at(0);
    a.key = at(1);
    a.value = at(2);
    a.attention_bias = at(3);
    a.key_padding_mask = at(4);
    a.head_sink = at(5);
    a.cu_seqlens_q = at(6);
    a.cu_seqlens_k = at(7);
    a.output_gate = at(8);
    return a;
}

inline CausalAttentionInputs causal_attention_slots(std::span<const TensorView> in)
{
    CausalAttentionInputs c;
    const auto at = [in](size_t i) { return i < in.size() ? in[i] : TensorView{}; };
    c.query = at(0);
    c.k_cache = at(1);
    c.v_cache = at(2);
    c.kv_seqlens = at(3);
    c.position_ids = at(4);
    c.k_scale = at(5);
    c.v_scale = at(6);
    c.head_sink = at(7);
    c.output_gate = at(8);
    return c;
}

inline MultiLatentAttentionInputs mla_slots(const MultiLatentAttentionAttributes& attrs,
                                            std::span<const TensorView> in)
{
    MultiLatentAttentionInputs m;
    size_t i = 0;
    const auto take = [&](TensorView& dst) {
        if (i < in.size()) { dst = in[i]; }
        ++i;
    };
    take(m.query);
    take(m.key);
    if (!attrs.absorbed) { take(m.value); }
    take(m.attention_bias);
    take(m.past_key);
    if (!attrs.absorbed) { take(m.past_value); }
    take(m.seqlens_k);
    take(m.position_ids);
    take(m.cu_seqlens_q);
    take(m.cu_seqlens_k);
    return m;
}

inline LinearAttentionInputs linear_attention_slots(std::span<const TensorView> in)
{
    LinearAttentionInputs l;
    const auto at = [in](size_t i) { return i < in.size() ? in[i] : TensorView{}; };
    l.query = at(0);
    l.key = at(1);
    l.value = at(2);
    l.gate = at(3);
    l.conv_weight = at(4);
    l.beta = at(5);
    return l;
}

inline RecurrentInputs recurrent_slots(std::span<const TensorView> in)
{
    RecurrentInputs r;
    const auto at = [in](size_t i) { return i < in.size() ? in[i] : TensorView{}; };
    r.x = at(0);
    r.w = at(1);
    r.r = at(2);
    r.b = at(3);
    r.sequence_lens = at(4);
    r.initial_h = at(5);
    r.initial_c = at(6);
    r.p = at(7);
    return r;
}

inline RoPEInputs rope_slots(std::span<const TensorView> in)
{
    RoPEInputs r;
    const auto at = [in](size_t i) { return i < in.size() ? in[i] : TensorView{}; };
    r.input = at(0);
    r.scale = at(1);
    r.bias = at(2);
    r.cos = at(3);
    r.sin = at(4);
    r.position_ids = at(5);
    return r;
}

}  // namespace detail

/// attention() / causal_attention(): the contract is a holder field, the way
/// create(attrs, backend) used to fix the backend.
class AttentionOp final : public BenchOp {
public:
    using BenchOp::compute;

    static std::unique_ptr<AttentionOp> create(const AttentionAttributes& attrs, bool causal,
                                               Backend backend = Backend::CPU)
    {
        return std::unique_ptr<AttentionOp>(new AttentionOp(attrs, causal, backend));
    }

    std::vector<TensorDesc> getOutputTensorDesc(
        std::span<const TensorDesc> inputs) const override
    {
        TensorDesc d;
        if (!is_ok(attention_output_desc(inputs, d))) {
            return {};
        }
        return {d};
    }

    Status compute(std::span<TensorView> outputs, std::span<const TensorView> inputs,
                   const ComputeContext& ctx = {}) override
    {
        const ComputeContext c = detail::with_backend(ctx, backend_);
        return causal_ ? causal_attention(attrs_, outputs[0],
                                          detail::causal_attention_slots(inputs), c)
                       : attention(attrs_, outputs[0], detail::attention_slots(inputs), c);
    }

private:
    AttentionOp(const AttentionAttributes& attrs, bool causal, Backend backend)
        : attrs_(attrs), causal_(causal), backend_(backend) {}

    AttentionAttributes attrs_;
    bool causal_;
    Backend backend_;
};

/// multi_latent_attention().
class MultiLatentAttentionOp final : public BenchOp {
public:
    using BenchOp::compute;

    static std::unique_ptr<MultiLatentAttentionOp> create(
        const MultiLatentAttentionAttributes& attrs, Backend backend = Backend::CPU)
    {
        return std::unique_ptr<MultiLatentAttentionOp>(
            new MultiLatentAttentionOp(attrs, backend));
    }

    std::vector<TensorDesc> getOutputTensorDesc(
        std::span<const TensorDesc> inputs) const override
    {
        TensorDesc d;
        if (!is_ok(multi_latent_attention_output_desc(attrs_, inputs, d))) {
            return {};
        }
        return {d};
    }

    Status compute(std::span<TensorView> outputs, std::span<const TensorView> inputs,
                   const ComputeContext& ctx = {}) override
    {
        return multi_latent_attention(attrs_, outputs[0], detail::mla_slots(attrs_, inputs),
                                      detail::with_backend(ctx, backend_));
    }

private:
    MultiLatentAttentionOp(const MultiLatentAttentionAttributes& attrs, Backend backend)
        : attrs_(attrs), backend_(backend) {}

    MultiLatentAttentionAttributes attrs_;
    Backend backend_;
};

/// linear_attention(): two outputs, the state read and overwritten.
class LinearAttentionOp final : public BenchOp {
public:
    using BenchOp::compute;

    static std::unique_ptr<LinearAttentionOp> create(const LinearAttentionAttributes& attrs,
                                                     Backend backend = Backend::CPU)
    {
        return std::unique_ptr<LinearAttentionOp>(new LinearAttentionOp(attrs, backend));
    }

    std::vector<TensorDesc> getOutputTensorDesc(
        std::span<const TensorDesc> inputs) const override
    {
        TensorDesc o, st;
        if (!is_ok(linear_attention_output_desc(attrs_, inputs, o, st))) {
            return {};
        }
        return {o, st};
    }

    Status compute(std::span<TensorView> outputs, std::span<const TensorView> inputs,
                   const ComputeContext& ctx = {}) override
    {
        return linear_attention(attrs_, outputs[0], outputs[1],
                                detail::linear_attention_slots(inputs),
                                detail::with_backend(ctx, backend_));
    }

private:
    LinearAttentionOp(const LinearAttentionAttributes& attrs, Backend backend)
        : attrs_(attrs), backend_(backend) {}

    LinearAttentionAttributes attrs_;
    Backend backend_;
};

/// rope().
class RoPEOp final : public BenchOp {
public:
    using BenchOp::compute;

    static std::unique_ptr<RoPEOp> create(const RoPEAttributes& attrs,
                                          Backend backend = Backend::CPU)
    {
        return std::unique_ptr<RoPEOp>(new RoPEOp(attrs, backend));
    }

    std::vector<TensorDesc> getOutputTensorDesc(
        std::span<const TensorDesc> inputs) const override
    {
        TensorDesc d;
        if (!is_ok(rope_output_desc(inputs, d))) {
            return {};
        }
        return {d};
    }

    Status compute(std::span<TensorView> outputs, std::span<const TensorView> inputs,
                   const ComputeContext& ctx = {}) override
    {
        return rope(attrs_, outputs[0], detail::rope_slots(inputs),
                    detail::with_backend(ctx, backend_));
    }

private:
    RoPEOp(const RoPEAttributes& attrs, Backend backend) : attrs_(attrs), backend_(backend) {}

    RoPEAttributes attrs_;
    Backend backend_;
};

/// The recurrent family: one holder over the three attribute structs, with the
/// mode selecting which one compute() reads.
class RecurrentOp final : public BenchOp {
public:
    using BenchOp::compute;

    static std::unique_ptr<RecurrentOp> create(const RnnAttributes& attrs,
                                               Backend backend = Backend::CPU)
    {
        RecurrentOp* p = new RecurrentOp(backend);
        p->rnn_ = attrs;
        p->mode_ = RecurrentMode::Rnn;
        return std::unique_ptr<RecurrentOp>(p);
    }

    static std::unique_ptr<RecurrentOp> create(const GruAttributes& attrs,
                                               Backend backend = Backend::CPU)
    {
        RecurrentOp* p = new RecurrentOp(backend);
        p->gru_ = attrs;
        p->mode_ = RecurrentMode::Gru;
        return std::unique_ptr<RecurrentOp>(p);
    }

    static std::unique_ptr<RecurrentOp> create(const LstmAttributes& attrs,
                                               Backend backend = Backend::CPU)
    {
        RecurrentOp* p = new RecurrentOp(backend);
        p->lstm_ = attrs;
        p->mode_ = RecurrentMode::Lstm;
        return std::unique_ptr<RecurrentOp>(p);
    }

    std::vector<TensorDesc> getOutputTensorDesc(
        std::span<const TensorDesc> inputs) const override
    {
        TensorDesc y, yh, yc;
        switch (mode_) {
        case RecurrentMode::Rnn:
            return is_ok(rnn_output_desc(rnn_, inputs, y, yh))
                       ? std::vector<TensorDesc>{y, yh}
                       : std::vector<TensorDesc>{};
        case RecurrentMode::Gru:
            return is_ok(gru_output_desc(gru_, inputs, y, yh))
                       ? std::vector<TensorDesc>{y, yh}
                       : std::vector<TensorDesc>{};
        default:
            return is_ok(lstm_output_desc(lstm_, inputs, y, yh, yc))
                       ? std::vector<TensorDesc>{y, yh, yc}
                       : std::vector<TensorDesc>{};
        }
    }

    Status compute(std::span<TensorView> outputs, std::span<const TensorView> inputs,
                   const ComputeContext& ctx = {}) override
    {
        const ComputeContext c = detail::with_backend(ctx, backend_);
        TensorView no_out{};
        TensorView& yc = outputs.size() > 2 ? outputs[2] : no_out;
        switch (mode_) {
        case RecurrentMode::Rnn:
            return rnn(rnn_, outputs[0], outputs[1], detail::recurrent_slots(inputs), c);
        case RecurrentMode::Gru:
            return gru(gru_, outputs[0], outputs[1], detail::recurrent_slots(inputs), c);
        default:
            return lstm(lstm_, outputs[0], outputs[1], yc, detail::recurrent_slots(inputs), c);
        }
    }

    void prepackWeights(std::span<const TensorView> inputs, std::span<TensorView> outputs,
                        const ComputeContext& ctx = {}) override
    {
        if (inputs.empty() || outputs.empty()) {
            return;
        }
        const ComputeContext c = detail::with_backend(ctx, backend_);
        const RecurrentInputs in = detail::recurrent_slots(inputs);
        if (outputs[0].is_empty()) {
            TensorDesc d;
            const bool ok = mode_ == RecurrentMode::Rnn ? is_ok(rnn_prepack_weight_desc(rnn_, in, c, d))
                          : mode_ == RecurrentMode::Gru ? is_ok(gru_prepack_weight_desc(gru_, in, c, d))
                                                        : is_ok(lstm_prepack_weight_desc(lstm_, in, c, d));
            if (!ok) {
                return;
            }
            outputs[0] = detail::query_view(d, inputs[1]);
            return;
        }
        if (mode_ == RecurrentMode::Rnn) {
            (void)rnn_prepack_weight(rnn_, in, outputs[0], c);
        } else if (mode_ == RecurrentMode::Gru) {
            (void)gru_prepack_weight(gru_, in, outputs[0], c);
        } else {
            (void)lstm_prepack_weight(lstm_, in, outputs[0], c);
        }
    }

private:
    explicit RecurrentOp(Backend backend) : backend_(backend) {}

    RecurrentMode mode_ = RecurrentMode::Lstm;
    RnnAttributes rnn_;
    GruAttributes gru_;
    LstmAttributes lstm_;
    Backend backend_;
};

}  // namespace nnops::test
