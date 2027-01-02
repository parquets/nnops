/// @file test_bf16.cpp
/// @brief bf16 dtype support across the CPU (AArch64) and CUDA operators: an
///        f32-vs-bf16 oracle sweep.
///
/// For every op the same call is run twice: once with every fp tensor in f32
/// (the oracle), once with the same values stored as bf16. Both runs draw from
/// one seeded generator, so the bf16 run differs only by the rounding of its
/// inputs plus whatever the kernel does. The outputs are compared with a
/// per-family relative tolerance, sized for bf16's 8-bit mantissa and — on the
/// GEMM-family ops — for the kc-blocked accumulation through C, which is the
/// same drift the f16 kernels already carry (see kBF16AccumTol).
///
/// The sweep exists because validate() admits bf16 wherever it admits f16
/// (dtype_in), so an op that claims bf16 must have a kernel behind it; the
/// shared view check in compute() refuses bf16 on a backend that has none.
/// MatMul has its own numeric suite in test_matmul; this file covers the rest
/// of the operator surface, including the NHWC Conv2D/conv1d/depthwise/
/// transpose variants, conv3d, the normalization and softmax kernels,
/// embedding, pooling, the elementwise set and the movement ops, plus a CUDA
/// section at the end.
///
/// On x86-64 a bf16 call must be refused rather than mis-run; the final test
/// asserts that.

#include "nnops/core/data_type.hpp"
#include "nnops/core/tensor_view.hpp"
#include "nnops/ops/activation.hpp"
#include "nnops/ops/clamp.hpp"
#include "nnops/ops/concat.hpp"
#include "nnops/ops/conv1d.hpp"
#include "nnops/ops/conv2d.hpp"
#include "nnops/ops/conv3d.hpp"
#include "nnops/ops/cumsum.hpp"
#include "nnops/ops/depthwise_conv.hpp"
#include "nnops/ops/depthwise_transpose_conv.hpp"
#include "nnops/ops/eltwise.hpp"
#include "nnops/ops/embed.hpp"
#include "nnops/ops/gather.hpp"
#include "nnops/ops/attention.hpp"
#include "nnops/ops/linear.hpp"
#include "nnops/ops/linear_attention.hpp"
#include "nnops/ops/multi_latent_attention.hpp"
#include "nnops/ops/moe.hpp"
#include "nnops/ops/norm.hpp"
#include "nnops/ops/pad.hpp"
#include "nnops/ops/permute.hpp"
#include "nnops/ops/pool1d.hpp"
#include "nnops/ops/pooling.hpp"
#include "nnops/ops/reduce.hpp"
#include "nnops/ops/resize.hpp"
#include "nnops/ops/rope.hpp"
#include "nnops/ops/slice.hpp"
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/split.hpp"
#include "nnops/ops/topk.hpp"
#include "nnops/ops/tile.hpp"
#include "nnops/ops/transpose_conv2d.hpp"
#include "nnops/ops/transpose_conv3d.hpp"
#include "nnops/ops/unary.hpp"
#include "nnops/ops/where.hpp"

#include "common/random_tensor.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include "common/cuda_test_helper.hpp"
#include "detail/bench_knobs.hpp"
#include "nnops/ops/argminmax.hpp"
#include "nnops/ops/matmul.hpp"
#include "nnops/ops/scatter.hpp"
#include <utility>

#if defined(NNOPS_ARCH_AARCH64)
#include "backend/cpu/aarch64/mma_bf16.hpp"
#include "detail/bench_knobs.hpp"
#include "nnops/ops/argminmax.hpp"
#include "nnops/ops/matmul.hpp"
#include "nnops/ops/scatter.hpp"
#include "common/cuda_test_helper.hpp"
#include <utility>
#include "common/cuda_test_helper.hpp"
#endif

using namespace nnops;
using nnops::backend::cpu::bfloat16;
using nnops::test::bf16_to_f32;
using nnops::test::f32_to_bf16;

namespace {

/// One operator input: its shape, layout, and how its values are drawn.
struct InSpec {
    std::vector<int64_t> shape;
    TensorLayout layout = TensorLayout::Dense;
    bool index = false;      ///< s32 index input (gather / embed); dtype-independent
    int64_t index_mod = 1;   ///< indices land in [0, index_mod)
    bool cond = false;       ///< u8 0/1 mask input (where)
    float lo = -1.0f;        ///< fp value range
    float hi = 1.0f;
    /// When > 0, values snap to multiples of `step`. A step a power of two is
    /// exact in bf16, so a rank-ordered output (topk) cannot reorder between
    /// the f32 and bf16 runs over near-equal neighbours.
    float step = 0.0f;
    bool empty = false;      ///< an absent optional, passed as a default view
};

/// The functional-API pair the operator cases use: output inference and the
/// call.
struct FreeOp {
    std::function<std::vector<TensorDesc>(std::span<const TensorDesc>)> out_desc;
    std::function<Status(std::span<TensorView>, std::span<const TensorView>,
                         const ComputeContext&)> compute;
};

/// A fixed-arity conv-family call as a FreeOp: the output descriptor and the
/// call both take the attributes first, and bias is the optional third view.
template <class Attrs, class DescFn, class ComputeFn>
FreeOp make_conv_op(const Attrs& attrs, DescFn desc, ComputeFn compute)
{
    return {[attrs, desc](std::span<const TensorDesc> d) {
                TensorDesc o;
                return is_ok(desc(attrs, d, o)) ? std::vector<TensorDesc>{o}
                                                : std::vector<TensorDesc>{};
            },
            [attrs, compute](std::span<TensorView> o, std::span<const TensorView> i,
                             const ComputeContext& c) {
                return compute(attrs, o[0], i[0], i[1],
                               i.size() > 2 ? i[2] : TensorView{}, c);
            }};
}

/// The same pair for any fixed-arity free operator: the call is positional.
template <class Attrs, class DescFn, class Call>
FreeOp make_op(const Attrs& attrs, DescFn desc, Call call)
{
    return {[attrs, desc](std::span<const TensorDesc> d) {
                TensorDesc o;
                return is_ok(desc(attrs, d, o)) ? std::vector<TensorDesc>{o}
                                                : std::vector<TensorDesc>{};
            },
            [attrs, call](std::span<TensorView> o, std::span<const TensorView> i,
                          const ComputeContext& c) { return call(attrs, o, i, c); }};
}

/// Split is the one variadic-output op: its descriptor query fills N entries.
template <class Call>
FreeOp make_split_op(const SplitAttributes& attrs, Call call)
{
    return {[attrs](std::span<const TensorDesc> d) {
                std::vector<TensorDesc> outs(static_cast<size_t>(attrs.output_count()));
                return is_ok(split_output_desc(attrs, d, outs)) ? outs
                                                                : std::vector<TensorDesc>{};
            },
            [attrs, call](std::span<TensorView> o, std::span<const TensorView> i,
                          const ComputeContext& c) { return call(attrs, o, i, c); }};
}

/// Positional inputs -> NormInputs (the kernel's documented slot order).
NormInputs norm_inputs(const NormAttributes& attrs, std::span<const TensorView> in)
{
    NormInputs n;
    if (in.empty()) {
        return n;
    }
    const bool gated = attrs.gate_activation != EpilogueActivateType::None;
    const size_t trailing =
        (gated ? 1u : 0u) + (attrs.modulate ? (attrs.modulation_gate ? 3u : 2u) : 0u);
    const size_t base = in.size() - trailing;
    size_t i = 0;
    n.input = in[i++];
    switch (attrs.type) {
    case NormType::BatchNorm:
        n.scale = in[i++]; n.bias = in[i++]; n.mean = in[i++]; n.variance = in[i++];
        break;
    case NormType::LayerNorm:
    case NormType::GroupNorm:
        n.scale = in[i++];
        if (base >= 3) {
            n.bias = in[i++];
        }
        break;
    case NormType::RMSNorm:
        n.scale = in[i++];
        break;
    default:
        break;
    }
    if (attrs.add_residual) {
        n.residual = in[i++];
    }
    if (gated) {
        n.gate = in[i++];
    }
    if (attrs.modulate) {
        n.mod_scale = in[i++];
        n.mod_shift = in[i++];
        if (attrs.modulation_gate) {
            n.mod_gate = in[i++];
        }
    }
    return n;
}

/// TopK's two-output pair.
FreeOp make_topk_op(const TopKAttributes& attrs)
{
    return {[attrs](std::span<const TensorDesc> d) {
                TensorDesc v, i;
                return is_ok(topk_output_desc(attrs, d, v, i))
                           ? std::vector<TensorDesc>{v, i}
                           : std::vector<TensorDesc>{};
            },
            [attrs](std::span<TensorView> o, std::span<const TensorView> i,
                    const ComputeContext& c) { return topk(attrs, o[0], o[1], i[0], c); }};
}


/// Positional inputs -> the named attention structs.
AttentionInputs attention_inputs(std::span<const TensorView> in)
{
    AttentionInputs a;
    if (in.size() > 0) { a.query = in[0]; }
    if (in.size() > 1) { a.key = in[1]; }
    if (in.size() > 2) { a.value = in[2]; }
    if (in.size() > 3) { a.attention_bias = in[3]; }
    if (in.size() > 4) { a.key_padding_mask = in[4]; }
    if (in.size() > 5) { a.head_sink = in[5]; }
    if (in.size() > 6) { a.cu_seqlens_q = in[6]; }
    if (in.size() > 7) { a.cu_seqlens_k = in[7]; }
    if (in.size() > 8) { a.output_gate = in[8]; }
    return a;
}

CausalAttentionInputs causal_attention_inputs(std::span<const TensorView> in)
{
    CausalAttentionInputs c;
    if (in.size() > 0) { c.query = in[0]; }
    if (in.size() > 1) { c.k_cache = in[1]; }
    if (in.size() > 2) { c.v_cache = in[2]; }
    if (in.size() > 3) { c.kv_seqlens = in[3]; }
    if (in.size() > 4) { c.position_ids = in[4]; }
    if (in.size() > 5) { c.k_scale = in[5]; }
    if (in.size() > 6) { c.v_scale = in[6]; }
    if (in.size() > 7) { c.head_sink = in[7]; }
    if (in.size() > 8) { c.output_gate = in[8]; }
    return c;
}

MultiLatentAttentionInputs mla_inputs(const MultiLatentAttentionAttributes& attrs,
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

LinearAttentionInputs linear_attention_inputs(std::span<const TensorView> in)
{
    LinearAttentionInputs l;
    if (in.size() > 0) { l.query = in[0]; }
    if (in.size() > 1) { l.key = in[1]; }
    if (in.size() > 2) { l.value = in[2]; }
    if (in.size() > 3) { l.gate = in[3]; }
    if (in.size() > 4) { l.conv_weight = in[4]; }
    if (in.size() > 5) { l.beta = in[5]; }
    return l;
}

RoPEInputs rope_inputs(std::span<const TensorView> in)
{
    RoPEInputs r;
    if (in.size() > 0) { r.input = in[0]; }
    if (in.size() > 1) { r.scale = in[1]; }
    if (in.size() > 2) { r.bias = in[2]; }
    if (in.size() > 3) { r.cos = in[3]; }
    if (in.size() > 4) { r.sin = in[4]; }
    if (in.size() > 5) { r.position_ids = in[5]; }
    return r;
}

FreeOp make_attention_op(const AttentionAttributes& attrs, bool causal)
{
    return {[attrs](std::span<const TensorDesc> d) {
                TensorDesc o;
                return is_ok(attention_output_desc(d, o)) ? std::vector<TensorDesc>{o}
                                                          : std::vector<TensorDesc>{};
            },
            [attrs, causal](std::span<TensorView> o, std::span<const TensorView> i,
                            const ComputeContext& c) {
                return causal ? causal_attention(attrs, o[0], causal_attention_inputs(i), c)
                              : attention(attrs, o[0], attention_inputs(i), c);
            }};
}

FreeOp make_mla_op(const MultiLatentAttentionAttributes& attrs)
{
    return {[attrs](std::span<const TensorDesc> d) {
                TensorDesc o;
                return is_ok(multi_latent_attention_output_desc(attrs, d, o))
                           ? std::vector<TensorDesc>{o}
                           : std::vector<TensorDesc>{};
            },
            [attrs](std::span<TensorView> o, std::span<const TensorView> i,
                    const ComputeContext& c) {
                return multi_latent_attention(attrs, o[0], mla_inputs(attrs, i), c);
            }};
}

FreeOp make_linear_attention_op(const LinearAttentionAttributes& attrs)
{
    return {[attrs](std::span<const TensorDesc> d) {
                TensorDesc o, st;
                return is_ok(linear_attention_output_desc(attrs, d, o, st))
                           ? std::vector<TensorDesc>{o, st}
                           : std::vector<TensorDesc>{};
            },
            [attrs](std::span<TensorView> o, std::span<const TensorView> i,
                    const ComputeContext& c) {
                return linear_attention(attrs, o[0], o[1], linear_attention_inputs(i), c);
            }};
}

FreeOp make_rope_op(const RoPEAttributes& attrs)
{
    return {[](std::span<const TensorDesc> d) {
                TensorDesc o;
                return is_ok(rope_output_desc(d, o)) ? std::vector<TensorDesc>{o}
                                                     : std::vector<TensorDesc>{};
            },
            [attrs](std::span<TensorView> o, std::span<const TensorView> i,
                    const ComputeContext& c) {
                return rope(attrs, o[0], rope_inputs(i), c);
            }};
}

constexpr size_t kAlign = 64;

void* align64(void* p) noexcept
{
    const auto a = reinterpret_cast<uintptr_t>(p);
    return reinterpret_cast<void*>((a + kAlign - 1) & ~static_cast<uintptr_t>(kAlign - 1));
}

/// One output of a run, in the output's storage order and as f32 values.
struct RunOut {
    std::vector<int64_t> shape;
    std::vector<float> values;
};

/// Run `make()` over `ins` with every fp tensor stored as `dt`; index inputs
/// stay s32 in both runs.
std::vector<RunOut> run_op(const FreeOp& op, std::span<const InSpec> ins,
                           DataType dt, uint64_t seed)
{
    // All storage first, then every view: a TensorView holds a raw pointer, so
    // nothing it points at may move once the views exist.
    std::vector<std::vector<float>> f32_st;
    std::vector<std::vector<bfloat16>> bf_st;
    std::vector<std::vector<int32_t>> idx_st;
    std::vector<std::vector<uint8_t>> cond_st;
    f32_st.resize(ins.size());
    bf_st.resize(ins.size());
    idx_st.resize(ins.size());
    cond_st.resize(ins.size());
    nnops::test::XorShift128 rng(seed);
    for (size_t i = 0; i < ins.size(); ++i) {
        if (ins[i].empty) { continue; }
        int64_t n = 1;
        for (int64_t d : ins[i].shape) { n *= d; }
        if (ins[i].index) {
            idx_st[i].resize(static_cast<size_t>(n));
            for (int64_t j = 0; j < n; ++j) {
                idx_st[i][static_cast<size_t>(j)] = static_cast<int32_t>(
                    rng.next_u64() % static_cast<uint64_t>(ins[i].index_mod));
            }
        } else if (ins[i].cond) {
            cond_st[i].resize(static_cast<size_t>(n));
            for (int64_t j = 0; j < n; ++j) {
                cond_st[i][static_cast<size_t>(j)] =
                    static_cast<uint8_t>(rng.next_u64() & 1u);
            }
        } else {
            f32_st[i].resize(static_cast<size_t>(n));
            rng.fill_float(f32_st[i].data(), n, ins[i].lo, ins[i].hi);
            if (ins[i].step > 0.0f) {
                for (float& v : f32_st[i]) {
                    v = std::round(v / ins[i].step) * ins[i].step;
                }
            }
            if (dt != DataType::f32) { bf_st[i] = f32_to_bf16(f32_st[i]); }
        }
    }

    std::vector<TensorView> views;
    views.reserve(ins.size());
    for (size_t i = 0; i < ins.size(); ++i) {
        const auto shape = std::span<const int64_t>(ins[i].shape);
        if (ins[i].empty) {
            views.emplace_back();
        } else if (ins[i].index) {
            views.emplace_back(shape, DataType::s32, idx_st[i].data(), ins[i].layout);
        } else if (ins[i].cond) {
            views.emplace_back(shape, DataType::u8, cond_st[i].data(), ins[i].layout);
        } else if (dt == DataType::f32) {
            views.emplace_back(shape, DataType::f32, f32_st[i].data(), ins[i].layout);
        } else {
            views.emplace_back(shape, DataType::bf16, bf_st[i].data(), ins[i].layout);
        }
    }

    std::vector<TensorDesc> descs;
    descs.reserve(views.size());
    for (const auto& v : views) { descs.push_back(v.desc()); }
    const auto odescs = op.out_desc(descs);

    // Outputs are allocated over-aligned: the kernels store with 16-byte vector
    // writes, and a std::vector's buffer is only max_align_t.
    std::vector<std::vector<uint8_t>> obuf(odescs.size());
    std::vector<TensorView> outs;
    outs.reserve(odescs.size());
    for (size_t i = 0; i < odescs.size(); ++i) {
        const int64_t bytes = odescs[i].numel() *
                              static_cast<int64_t>(data_type_size(odescs[i].dtype));
        obuf[i].resize(static_cast<size_t>(bytes) + kAlign);
        const auto shape = std::span<const int64_t>(odescs[i].dims.data(),
                                                    static_cast<size_t>(odescs[i].rank));
        outs.emplace_back(shape, odescs[i].dtype, align64(obuf[i].data()),
                          odescs[i].layout);
    }

    const Status st = op.compute(outs, views, ComputeContext{});
    if (!is_ok(st)) {
        throw std::runtime_error(std::string("compute returned status ")
                                 + std::to_string(static_cast<int>(st)));
    }

    std::vector<RunOut> res;
    res.reserve(outs.size());
    for (size_t i = 0; i < outs.size(); ++i) {
        RunOut r;
        r.shape.assign(odescs[i].dims.begin(),
                       odescs[i].dims.begin() + odescs[i].rank);
        const int64_t n = odescs[i].numel();
        r.values.resize(static_cast<size_t>(n));
        const void* src = outs[i].ptr<const void>();
        switch (odescs[i].dtype) {
        case DataType::f32:
            std::memcpy(r.values.data(), src, static_cast<size_t>(n) * sizeof(float));
            break;
        case DataType::bf16: {
            std::vector<bfloat16> tmp(static_cast<size_t>(n));
            std::memcpy(tmp.data(), src, static_cast<size_t>(n) * sizeof(bfloat16));
            r.values = bf16_to_f32(tmp);
            break;
        }
        case DataType::f16: {
            std::vector<backend::cpu::half> tmp(static_cast<size_t>(n));
            std::memcpy(tmp.data(), src, static_cast<size_t>(n) * sizeof(backend::cpu::half));
            r.values = nnops::test::f16_to_f32(tmp);
            break;
        }
        case DataType::s32:
            for (int64_t j = 0; j < n; ++j) {
                r.values[static_cast<size_t>(j)] =
                    static_cast<float>(outs[i].ptr<int32_t>()[j]);
            }
            break;
        case DataType::s64:
            for (int64_t j = 0; j < n; ++j) {
                r.values[static_cast<size_t>(j)] =
                    static_cast<float>(outs[i].ptr<int64_t>()[j]);
            }
            break;
        default:
            throw std::runtime_error("run_op: unexpected output dtype");
        }
        res.push_back(std::move(r));
    }
    return res;
}

/// Run the f32 oracle and the bf16 call, and throw with the worst mismatch if
/// any element is off by more than `tol` relative to its scale.
void check_case(const char* name, const FreeOp& op, std::vector<InSpec> ins,
                float tol, uint64_t seed = 12345)
{
    std::vector<RunOut> ref, got;
    try {
        ref = run_op(op, ins, DataType::f32, seed);
        got = run_op(op, ins, DataType::bf16, seed);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(name) + ": " + e.what());
    }

    if (ref.size() != got.size()) {
        throw std::runtime_error(std::string(name) + ": output count differs");
    }
    for (size_t o = 0; o < ref.size(); ++o) {
        if (ref[o].values.size() != got[o].values.size()) {
            throw std::runtime_error(std::string(name) + ": output " +
                                     std::to_string(o) + " size differs");
        }
        float worst = 0.0f;
        size_t worst_i = 0;
        for (size_t i = 0; i < ref[o].values.size(); ++i) {
            const float r = ref[o].values[i];
            const float g = got[o].values[i];
            const float scale = std::max(1.0f, std::max(std::abs(r), std::abs(g)));
            const float rel = std::abs(g - r) / scale;
            if (rel > worst) { worst = rel; worst_i = i; }
        }
        if (!(worst <= tol)) {
            char msg[320];
            std::snprintf(msg, sizeof(msg),
                          "%s: output %zu element %zu: bf16 %g vs f32 %g "
                          "(rel %.4g > tol %.4g)",
                          name, o, worst_i, got[o].values[worst_i],
                          ref[o].values[worst_i], worst, tol);
            throw std::runtime_error(msg);
        }
    }
}

// ---- elementwise / reduction ------------------------------------------------

void run_elementwise()
{
    // One activation, one unary, one eltwise, one clamp, one reduce.
    for (auto at : {ActivationType::Relu, ActivationType::Gelu,
                    ActivationType::Silu, ActivationType::Sigmoid}) {
        ActivationAttributes a;
        a.type = at;
        check_case("activation",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return activation_output_desc(at, d, o); },
                           [](const ActivationAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return activation(at, o[0], i[0], {}, c);
                           }),
                   {{{2, 3, 4, 5}}}, 2e-2f);
    }
    for (auto ut : {UnaryType::Exp, UnaryType::Tanh, UnaryType::Neg}) {
        UnaryAttributes a;
        a.type = ut;
        check_case("unary",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return unary_output_desc(at, d, o); },
                           [](const UnaryAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return unary(at, o[0], i[0], c);
                           }),
                   {{{3, 5, 7}}}, 2e-2f);
    }
    for (auto et : {EltwiseType::Add, EltwiseType::Mul}) {
        EltwiseAttributes a;
        a.type = et;
        check_case("eltwise",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return eltwise_output_desc(at, d, o); },
                           [](const EltwiseAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return eltwise(at, o[0], i[0], i[1], c);
                           }),
                   {{{2, 3, 8}}, {{2, 3, 8}}}, 2e-2f);
    }
    ClampAttributes c;
    c.min_val = -0.5f;
    c.max_val = 0.5f;
    check_case("clamp",
               make_op(c, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return clamp_output_desc(at, d, o); },
                       [](const ClampAttributes& at, std::span<TensorView> o,
                          std::span<const TensorView> i, const ComputeContext& c) {
                           return clamp(at, o[0], i[0], c);
                       }),
               {{{2, 16}}}, 2e-2f);

    for (auto rt : {ReduceType::Sum, ReduceType::Mean, ReduceType::Max}) {
        ReduceAttributes a;
        a.type = rt;
        a.axes = {1};
        check_case("reduce",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return reduce_output_desc(at, d, o); },
                           [](const ReduceAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return reduce(at, o[0], i[0], c);
                           }),
                   {{{2, 4, 8}}}, 5e-2f);
    }
}

// ---- softmax / norm ---------------------------------------------------------

void run_normalization()
{
    SoftmaxAttributes sa;
    sa.axis = -1;
    check_case("softmax",
               make_op(sa, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return softmax_output_desc(at, d, o); },
                       [](const SoftmaxAttributes& at, std::span<TensorView> o,
                          std::span<const TensorView> i, const ComputeContext& c) {
                           return softmax(at, o[0], i[0], c);
                       }),
               {{{2, 5, 7}, TensorLayout::NHWC}}, 3e-2f);

    {
        NormAttributes a;
        a.type = NormType::LayerNorm;
        a.axis = -1;
        check_case("layernorm",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return norm_output_desc(at, d, o); },
                           [](const NormAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return norm(at, o[0], norm_inputs(at, i), c);
                           }),
                   {{{2, 8, 16}}, {{16}}, {{16}}}, 3e-2f);
    }
    {
        NormAttributes a;
        a.type = NormType::RMSNorm;
        a.axis = -1;
        check_case("rmsnorm",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return norm_output_desc(at, d, o); },
                           [](const NormAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return norm(at, o[0], norm_inputs(at, i), c);
                           }),
                   {{{2, 8, 16}}, {{16}}}, 3e-2f);
    }
    {
        NormAttributes a;
        a.type = NormType::GroupNorm;
        a.num_groups = 4;
        check_case("groupnorm",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return norm_output_desc(at, d, o); },
                           [](const NormAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return norm(at, o[0], norm_inputs(at, i), c);
                           }),
                   {{{2, 4, 4, 8}, TensorLayout::NHWC}, {{8}}, {{8}}}, 3e-2f);
    }
}

// ---- conv family ------------------------------------------------------------

void run_conv()
{
    {
        Conv2DAttributes a;
        a.kernel_size = {3, 3};
        a.padding = {1, 1};
        check_case("conv2d_cl_3x3", make_conv_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return conv2d_output_desc(at, d, o); }, conv2d),
                   {{{1, 8, 8, 4}, TensorLayout::NHWC},
                    {{3, 3, 4, 6}, TensorLayout::HWIO}}, 5e-2f);
    }
    {
        Conv2DAttributes a;
        a.kernel_size = {1, 1};
        check_case("conv2d_cl_1x1", make_conv_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return conv2d_output_desc(at, d, o); }, conv2d),
                   {{{1, 6, 6, 4}, TensorLayout::NHWC},
                    {{1, 1, 4, 6}, TensorLayout::HWIO}, {{6}}}, 5e-2f);
    }
    {
        DepthwiseConvAttributes a;
        a.kernel_size = {1, 3, 3};
        a.padding = {0, 1, 1};
        check_case("depthwise", make_conv_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return depthwise_conv_output_desc(at, d, o); }, depthwise_conv),
                   {{{1, 8, 8, 4}, TensorLayout::NHWC},
                    {{1, 3, 3, 4}, TensorLayout::HWCM}}, 5e-2f);
    }
    {
        DepthwiseTransposeConv2DAttributes a;
        a.kernel_size = {3, 3};
        a.stride = {2, 2};
        a.padding = {1, 1};
        a.output_padding = {1, 1};
        check_case("depthwise_transpose",
                   make_conv_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return depthwise_transpose_conv2d_output_desc(at, d, o); },
                                depthwise_transpose_conv2d),
                   {{{1, 6, 6, 4}, TensorLayout::NHWC}, {{4, 1, 3, 3}}}, 5e-2f);
    }
    {
        TransposeConv2DAttributes a;
        a.kernel_size = {3, 3};
        a.stride = {2, 2};
        a.padding = {1, 1};
        a.output_padding = {1, 1};
        check_case("transpose_conv2d",
                   make_conv_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return transpose_conv2d_output_desc(at, d, o); }, transpose_conv2d),
                   {{{1, 6, 6, 3}, TensorLayout::NHWC}, {{3, 4, 3, 3}}}, 5e-2f);
    }
    {
        Conv1DAttributes a;
        a.kernel_size = 3;
        a.padding = 1;
        check_case("conv1d", make_conv_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return conv1d_output_desc(at, d, o); }, conv1d),
                   {{{1, 20, 4}, TensorLayout::NHWC},
                    {{3, 4, 6}, TensorLayout::HWIO}}, 5e-2f);
    }
    {
        Conv3DAttributes a;
        a.kernel_size = {2, 2, 2};
        check_case("conv3d", make_conv_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return conv3d_output_desc(at, d, o); }, conv3d),
                   {{{1, 5, 5, 5, 2}, TensorLayout::NDHWC},
                    {{2, 2, 2, 2, 3}, TensorLayout::DHWIO}}, 5e-2f);
    }
}

// ---- matmul family ----------------------------------------------------------

void run_matmul_family()
{
    {
        // [M, K] · [N, K]ᵀ: the plain Linear.
        LinearAttributes a;
        check_case("linear", make_conv_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return linear_output_desc(at, d, o); }, linear),
                   {{{4, 16}}, {{8, 16}}, {{8}}}, 1e-1f);
    }
    {
        // The gated (SwiGLU) form: one GEMM over [2N, K], then the combine.
        LinearAttributes a;
        a.gated = true;
        check_case("linear_gated", make_conv_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return linear_output_desc(at, d, o); }, linear),
                   {{{4, 16}}, {{8, 16}}, {{8}}}, 1e-1f);
    }
    {
        EmbedAttributes a;
        check_case("embed",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return embed_output_desc(at, d, o); },
                           [](const EmbedAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return embed(at, o[0], i[0], i[1], c);
                           }),
                   {{{10, 8}}, {{3, 4}, TensorLayout::Dense, true, 10}}, 2e-2f);
    }
    {
        // One expert, top-1, identity activation: the MoE router + expert GEMM
        // path without needing the gather order to match a reference.
        MoEAttributes a;
        a.k = 1;
        a.activation = MoEActivation::Identity;
        check_case("moe",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return moe_output_desc(at, d, o); },
                           [](const MoEAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               MoEInputs mi;
                               const auto at_slot = [i](size_t k) {
                                   return k < i.size() ? i[k] : TensorView{};
                               };
                               mi.input               = at_slot(0);
                               mi.router_probs        = at_slot(1);
                               mi.fc1_experts_weights = at_slot(2);
                               mi.fc1_experts_bias    = at_slot(3);
                               mi.fc2_experts_weights = at_slot(4);
                               mi.fc2_experts_bias    = at_slot(5);
                               mi.fc3_experts_weights = at_slot(6);
                               mi.fc3_experts_bias    = at_slot(7);
                               mi.router_weights      = at_slot(8);
                               return moe(at, o[0], mi, c);
                           }),
                   {{{4, 8}}, {{4, 2}}, {{2, 8, 8}},
                    {.empty = true}, {{2, 8, 8}}, {.empty = true}}, 1e-1f);
    }
}

// ---- attention --------------------------------------------------------------

void run_attention()
{
    {
        // [B, S, H·D] merged layout, H = Hkv = 4, no mask, no causal.
        AttentionAttributes a;
        a.num_heads = 4;
        check_case("group_query_attention_mha", make_attention_op(a, /*causal=*/false),
                   {{{2, 4, 32}}, {{2, 6, 32}}, {{2, 6, 32}}}, 1e-1f);
    }
    {
        // Grouped heads (H = 4, Hkv = 2) in the explicit form: the decode and
        // standard routes share this dispatch.
        AttentionAttributes a;
        a.num_heads = 4;
        a.kv_num_heads = 2;
        check_case("group_query_attention", make_attention_op(a, /*causal=*/false),
                   {{{2, 4, 32}}, {{2, 6, 16}}, {{2, 6, 16}}}, 1e-1f);
    }
    {
        // Decode route: one query row and no mask, so both products are GEMV.
        AttentionAttributes a;
        a.num_heads = 4;
        check_case("group_query_attention_mha_decode", make_attention_op(a, /*causal=*/false),
                   {{{2, 1, 32}}, {{2, 32, 32}}, {{2, 32, 32}}}, 1e-1f);
    }
    {
        // Flash route: Sq·Sk past kFlashMinScores (1 << 16), so the streaming
        // kernel replaces the standard one.
        AttentionAttributes a;
        a.num_heads = 2;
        check_case("group_query_attention_mha_flash", make_attention_op(a, /*causal=*/false),
                   {{{1, 300, 16}}, {{1, 384, 16}}, {{1, 384, 16}}}, 1e-1f);
    }
    {
        // Recurrent form: [B, H, S, D] in, output plus the [B, Hkv, D, D] state.
        LinearAttentionAttributes a;
        a.num_heads = 2;
        a.num_kv_heads = 1;
        a.head_dim = 8;
        check_case("linear_attention", make_linear_attention_op(a),
                   {{{1, 2, 4, 8}}, {{1, 1, 4, 8}}, {{1, 1, 4, 8}}, {{1, 1, 4, 8}}},
                   1e-1f);
    }
    {
        // The absorbed latent form shares the attention kernels, so it must
        // carry bf16 too. q width = H·Dkv, kv width = Hkv·Dkv.
        MultiLatentAttentionAttributes a;
        a.num_heads = 2;
        a.kv_num_heads = 1;
        a.kv_lora_rank = 12;
        a.qk_rope_head_dim = 4;
        a.qk_nope_head_dim = 8;
        a.v_head_dim = 8;
        a.causal = false;
        check_case("multi_latent_attention", make_mla_op(a),
                   {{{1, 4, 32}}, {{1, 6, 16}}}, 1e-1f);
    }
}

// ---- pooling / movement -----------------------------------------------------

void run_pooling_and_movement()
{
    for (auto pt : {PoolingType::Max, PoolingType::Average}) {
        PoolingAttributes a;
        a.type = pt;
        a.kernel_shape = {1, 3, 3};
        a.stride = {1, 2, 2};
        a.padding = {0, 1, 1};
        check_case("pooling",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return pooling_output_desc(at, d, o); },
                           [](const PoolingAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return pooling(at, o[0], i[0], c);
                           }),
                   {{{1, 8, 8, 4}, TensorLayout::NHWC}}, 3e-2f);
    }
    {
        ConcatAttributes a;
        a.axis = 1;
        check_case("concat",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return concat_output_desc(at, d, o); },
                           [](const ConcatAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return concat(at, o[0], i, c);
                           }),
                   {{{2, 3, 4}}, {{2, 5, 4}}}, 2e-2f);
    }
    {
        TileAttributes a;
        a.repeats = {2, 1};
        check_case("tile",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return tile_output_desc(at, d, o); },
                           [](const TileAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return tile(at, o[0], i[0], c);
                           }),
                   {{{2, 3}}}, 2e-2f);
    }
    {
        PermuteAttributes a;
        a.perm = {2, 0, 1};
        check_case("permute",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return permute_output_desc(at, d, o); },
                           [](const PermuteAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return permute(at, o[0], i[0], c);
                           }),
                   {{{2, 3, 4}}}, 2e-2f);
    }
    {
        SliceAttributes a;
        a.starts = {1};
        a.ends = {7};
        a.axes = {1};
        check_case("slice",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return slice_output_desc(at, d, o); },
                           [](const SliceAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return slice(at, o[0], i[0], c);
                           }),
                   {{{3, 8}}}, 2e-2f);
    }
    {
        PadAttributes a;
        a.mode = PadAttributes::Mode::Constant;
        a.pads = {0, 1, 1, 0};
        a.constant_value = 0.5f;
        check_case("pad",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return pad_output_desc(at, d, o); },
                           [](const PadAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return pad(at, o[0], i[0], c);
                           }),
                   {{{2, 3}}}, 2e-2f);
    }
    {
        GatherAttributes a;
        a.axis = 0;
        check_case("gather",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return gather_output_desc(at, d, o); },
                           [](const GatherAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return gather(at, o[0], i[0], i[1], c);
                           }),
                   {{{4, 5}}, {{6, 2}, TensorLayout::Dense, true, 4}}, 2e-2f);
    }
}

}  // namespace

// ---- the remaining float operators -----------------------------------------

void run_misc_ops()
{
    for (bool rev : {false, true}) {
        for (bool excl : {false, true}) {
            CumSumAttributes a;
            a.axis = 1;
            a.reverse = rev;
            a.exclusive = excl;
            check_case("cumsum",
                       make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return cumsum_output_desc(at, d, o); },
                               [](const CumSumAttributes& at, std::span<TensorView> o,
                                  std::span<const TensorView> i, const ComputeContext& c) {
                                   return cumsum(at, o[0], i[0], c);
                               }),
                       {{{2, 6}}}, 2e-2f);
        }
    }
    {
        SplitAttributes a;
        a.axis = 1;
        a.split = {2, 6};
        check_case("split",
                   make_split_op(a,
                           [](const SplitAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return split(at, o, i[0], c);
                           }),
                   {{{3, 8}}}, 2e-2f);
    }
    {
        // Values on a 1/8 grid: exactly representable in bf16, so the top-k
        // ordering is the same in both runs.
        TopKAttributes a;
        a.k = 3;
        a.axis = -1;
        check_case("topk", make_topk_op(a),
                   {{{.shape = {4, 6}, .lo = 0.0f, .hi = 1.0f, .step = 0.125f}}},
                   2e-2f);
    }
    {
        // Resize takes NHWC: [N, H, W, C] in, [N, OH, OW, C] out.
        for (auto mode : {ResizeMode::Nearest, ResizeMode::Linear}) {
            ResizeAttributes a;
            a.mode = mode;
            a.output_size = {0, 5, 7};
            check_case("resize",
                       make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return resize_output_desc(at, d, o); },
                               [](const ResizeAttributes& at, std::span<TensorView> o,
                                  std::span<const TensorView> i, const ComputeContext& c) {
                                   return resize(at, o[0], i[0], c);
                               }),
                       {{{.shape = {1, 4, 5, 3}, .layout = TensorLayout::NHWC}}},
                       3e-2f);
        }
    }
    {
        // [B, S, H, R]: adjacent pairs rotate, each row one position further.
        RoPEAttributes a;
        a.base = 500.0f;
        a.interleaved = true;
        check_case("rope", make_rope_op(a),
                   {{{2, 3, 2, 8}}}, 5e-2f);
    }
    {
        Pool1DAttributes a;
        a.kernel_shape = 3;
        a.stride = 2;
        a.padding = 1;
        check_case("pool1d",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return pool1d_output_desc(at, d, o); },
                           [](const Pool1DAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return pool1d(at, o[0], i[0], c);
                           }),
                   {{{1, 9, 4}, TensorLayout::NHWC}}, 3e-2f);
    }
    {
        TransposeConv3DAttributes a;
        a.kernel_size = {2, 2, 2};
        check_case("transpose_conv3d",
                   make_conv_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return transpose_conv3d_output_desc(at, d, o); }, transpose_conv3d),
                   {{{1, 3, 3, 3, 2}, TensorLayout::NDHWC}, {{2, 3, 2, 2, 2}}}, 5e-2f);
    }
    {
        // cond is u8; the two value operands decide the output dtype.
        WhereAttributes a;
        std::vector<InSpec> where_ins(3);
        where_ins[0].shape = {2, 3};
        where_ins[0].cond = true;
        where_ins[1].shape = {2, 3};
        where_ins[2].shape = {2, 3};
        check_case("where",
                   make_op(a, [](auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return where_output_desc(at, d, o); },
                           [](const WhereAttributes& at, std::span<TensorView> o,
                              std::span<const TensorView> i, const ComputeContext& c) {
                               return where(at, o[0], i[0], i[1], i[2], c);
                           }),
                   where_ins, 2e-2f);
    }
}

#if defined(NNOPS_ARCH_AARCH64)
NNOPS_TEST(bf16_elementwise) { run_elementwise(); }
NNOPS_TEST(bf16_normalization) { run_normalization(); }
NNOPS_TEST(bf16_conv) { run_conv(); }
NNOPS_TEST(bf16_matmul_family) { run_matmul_family(); }
NNOPS_TEST(bf16_attention) { run_attention(); }
NNOPS_TEST(bf16_pooling_and_movement) { run_pooling_and_movement(); }
NNOPS_TEST(bf16_misc_ops) { run_misc_ops(); }
#endif

#if defined(NNOPS_ARCH_AARCH64)
namespace {

using backend::cpu::bfloat16;
namespace mma = backend::cpu::aarch64;

/// One mrxncxkc tile through the three B forms the MMA entries accept, against
/// a naive f32 GEMM: packed panels, those same panels through the direct entry,
/// and a caller's own [K][N] matrix read in place (`ldb > 0`, the in-place 1x1
/// conv route). The shapes under it straddle a panel edge (16 columns) and a
/// k-group edge (4), which is where the tail paths live.
template <bool Zero, int Seed>
void check_mma_tile(int mr, int nc, int kc, float lo, float hi) {
    const int ldc = nc + 3;
    std::mt19937 rng(static_cast<unsigned>(mr * 977 + nc * 31 + kc));
    std::uniform_real_distribution<float> rnd(-1.0f, 1.0f);

    std::vector<bfloat16> a(static_cast<size_t>(mr) * kc);
    std::vector<bfloat16> bmat(static_cast<size_t>(kc) * nc);
    std::vector<bfloat16> c0(static_cast<size_t>(mr) * ldc);
    std::vector<bfloat16> bias(static_cast<size_t>(std::max(mr, nc)) + 8);
    for (auto& v : a) { v = bfloat16(rnd(rng)); }
    for (auto& v : bmat) { v = bfloat16(rnd(rng)); }
    for (auto& v : c0) { v = bfloat16(rnd(rng)); }
    for (auto& v : bias) { v = bfloat16(rnd(rng)); }

    std::vector<float> want(static_cast<size_t>(mr) * nc);
    for (int i = 0; i < mr; ++i) {
        for (int j = 0; j < nc; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < kc; ++k) {
                acc += static_cast<float>(a[static_cast<size_t>(i) * kc + k]) *
                       static_cast<float>(bmat[static_cast<size_t>(k) * nc + j]);
            }
            if (Seed == 1) { acc += static_cast<float>(bias[i]); }
            else if (Seed == 2) { acc += static_cast<float>(bias[j]); }
            if constexpr (!Zero) {
                acc += static_cast<float>(c0[static_cast<size_t>(i) * ldc + j]);
            }
            want[static_cast<size_t>(i) * nc + j] = std::min(std::max(acc, lo), hi);
        }
    }

    // Packed B: ceil(nc / 16) panels, each one bf16_b_panel_stride(kc) long.
    const int panels = (nc + 15) / 16;
    std::vector<bfloat16> bpack(static_cast<size_t>(panels) * mma::bf16_b_panel_stride(kc),
                                bfloat16(0.0f));
    for (int p = 0; p < panels; ++p) {
        mma::pack_rhs_bf16_copy(
            bpack.data() + static_cast<size_t>(p) * mma::bf16_b_panel_stride(kc),
            bmat.data() + 16 * p, nc, kc, 1.0f, std::min(16, nc - 16 * p));
    }

    const int rung = (mr > 4) ? 0 : (mr > 1 ? 1 : 2);
    const auto expect = [&](const std::vector<bfloat16>& c) {
        for (int i = 0; i < mr; ++i) {
            for (int j = 0; j < nc; ++j) {
                const float got = static_cast<float>(c[static_cast<size_t>(i) * ldc + j]);
                const float ref = want[static_cast<size_t>(i) * nc + j];
                NNOPS_EXPECT_NEAR(got, ref, 3e-2f * (1.0f + std::fabs(ref)));
            }
        }
    };

    const auto pack_fn = mma::mma_pack_fns_bf16<Zero, Seed>[rung];
    const auto direct_fn = mma::mma_direct_fns_bf16<Zero, Seed>[rung];
    {
        std::vector<bfloat16> c = c0;
        pack_fn(mr, nc, kc, c.data(), ldc, a.data(), bpack.data(), lo, hi, bias.data());
        expect(c);
    }
    {
        std::vector<bfloat16> c = c0;
        direct_fn(mr, nc, kc, c.data(), ldc, a.data(), kc, bpack.data(), /*ldb=*/-1,
                  lo, hi, bias.data());
        expect(c);
    }
    {
        std::vector<bfloat16> c = c0;
        direct_fn(mr, nc, kc, c.data(), ldc, a.data(), kc, bmat.data(), /*ldb=*/nc,
                  lo, hi, bias.data());
        expect(c);
    }
}

}  // namespace

NNOPS_TEST(bf16_mma_routes) {
    // mr straddles the rungs ({8,4,1}), nc the 16-column panel, kc the 4-value
    // k-group; every entry in the seed × zero matrix runs on each shape.
    const int shapes[][3] = {{1, 1, 1},  {1, 33, 1}, {2, 17, 3}, {3, 15, 1},
                             {4, 16, 7},  {5, 33, 4}, {7, 31, 32}, {8, 8, 8},
                             {8, 40, 13}, {6, 47, 2}};
    for (const auto& s : shapes) {
        const int mr = s[0], nc = s[1], kc = s[2];
        check_mma_tile<false, 0>(mr, nc, kc, -1e9f, 1e9f);
        check_mma_tile<true, 0>(mr, nc, kc, -1e9f, 1e9f);
        check_mma_tile<false, 1>(mr, nc, kc, -0.5f, 0.5f);
        check_mma_tile<false, 2>(mr, nc, kc, -1e9f, 1e9f);
        check_mma_tile<true, 2>(mr, nc, kc, 0.0f, 1e9f);
    }
}
#endif

#if !defined(NNOPS_ARCH_AARCH64)
NNOPS_TEST(bf16_unsupported_on_x86) {
    // bf16 has no x86 kernel, and the refusal lives in the shared view check
    // that compute() runs — validate() is the descriptor-only twin and never
    // dispatches, so it lists no dtype here either.
    LinearAttributes a;
    std::vector<float> x(4 * 16), w(8 * 16), b(8);
    const int64_t xs_shape[] = {4, 16};
    const int64_t ws_shape[] = {8, 16};
    const int64_t bs_shape[] = {8};
    TensorView xv(xs_shape, DataType::bf16, x.data());
    TensorView wv(ws_shape, DataType::bf16, w.data());
    TensorView bv(bs_shape, DataType::bf16, b.data());
    const TensorDesc ins[] = {xv.desc(), wv.desc(), bv.desc()};
    TensorDesc od_desc;
    NNOPS_EXPECT_TRUE(is_ok(linear_output_desc(a, ins, od_desc)));
    NNOPS_EXPECT_EQ(od_desc.dtype, DataType::bf16);
    std::vector<uint8_t> y(4 * 8 * 2 + 64);
    const int64_t ys_shape[] = {4, 8};
    TensorView yv(ys_shape, od_desc.dtype, y.data());
    NNOPS_EXPECT_EQ(linear(a, yv, xv, wv, bv), Status::unsupported);

    // An operator that lists no dtype in validate() is caught by the same
    // view check, so compute() refuses rather than dispatching into a kernel
    // that has no bf16 case.
    TopKAttributes ta;
    ta.k = 2;
    std::vector<float> t(8);
    const int64_t t_shape[] = {8};
    TensorView tv(t_shape, DataType::bf16, t.data());
    const TensorDesc tin[] = {tv.desc()};
    TensorDesc vd, idd;
    NNOPS_EXPECT_TRUE(is_ok(topk_output_desc(ta, tin, vd, idd)));
    std::vector<float> tv_buf(static_cast<size_t>(vd.numel()));
    std::vector<int32_t> ti_buf(static_cast<size_t>(idd.numel()));
    const int64_t out_shape[] = {2};
    TensorView ov(out_shape, vd.dtype, tv_buf.data());
    TensorView oi(out_shape, idd.dtype, ti_buf.data());
    NNOPS_EXPECT_EQ(topk(ta, ov, oi, tv), Status::unsupported);
}
#endif

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_bf16 {

using namespace nnops;
using namespace nnops::test;

namespace {

/// bf16 keeps 8 mantissa bits, so one ulp is 0.4% of a value. Both sides round
/// the same f32 arithmetic away from that, so the budget is one ulp of relative
/// slack plus a floor for the sums that land near zero.
constexpr float kTolAbs = 2e-3f;
constexpr float kTolRel = 2e-2f;

HostTensor rnd(std::vector<int64_t> shape, bool padded = false, uint64_t seed = 17,
               float lo = -0.5f, float hi = 0.5f,
               TensorLayout layout = TensorLayout::Dense)
{
    return make_host_random(shape, DataType::f32, padded, seed, lo, hi, layout);
}

/// An index tensor, always f32-free so run_op_bf16 passes it through untouched.
HostTensor idxs(std::vector<int64_t> shape, std::vector<int64_t> values)
{
    HostTensor t;
    const TensorView probe(shape, DataType::s64, nullptr);
    t.bytes.assign(probe.storage_bytes(), std::byte{0});
    auto* p = reinterpret_cast<int64_t*>(t.bytes.data());
    const size_t n = std::min(values.size(), static_cast<size_t>(probe.numel()));
    for (size_t i = 0; i < n; ++i) { p[i] = values[i]; }
    t.view = TensorView(shape, DataType::s64, t.bytes.data());
    return t;
}

/// Values that survive the bf16 round trip exactly and are distinct along
/// `axis`, so TopK and ArgMinMax must agree on which element they picked.
HostTensor distinct(std::vector<int64_t> shape, int64_t axis)
{
    HostTensor t = make_host_zeroed(shape, DataType::f32, false);
    TensorView& v = t.view;
    const int64_t rank = v.rank();
    int64_t coords[TensorView::kMaxRank] = {};
    for (int64_t e = 0; e < v.numel(); ++e) {
        int64_t off = 0;
        for (int64_t d = 0; d < rank; ++d) { off += coords[d] * v.stride_elems(d); }
        v.ptr<float>()[off] = static_cast<float>(coords[axis]) * 0.5f;
        for (int64_t d = rank - 1; d >= 0; --d) {
            if (++coords[d] < v.shape(d)) { break; }
            coords[d] = 0;
        }
    }
    return t;
}

PoolingAttributes window(PoolingType type, int64_t k, int64_t stride = 1,
                         int64_t pad = 0)
{
    PoolingAttributes a;
    a.type = type;
    a.kernel_shape = {k, k, k};
    a.stride = {stride, stride, stride};
    a.padding = {pad, pad, pad};
    a.dilation = {1, 1, 1};
    return a;
}

/// A fixed-arity conv-family call as a Bf16Op: the descriptor and the call,
/// both parameterized by the backend the runner is on.
template <class Attrs, class DescFn, class ComputeFn>
nnops::test::Bf16Op conv_bf16_op(const Attrs& attrs, DescFn desc, ComputeFn compute)
{
    return {[attrs, desc](std::span<const TensorDesc> d, Backend) {
                TensorDesc o;
                if (!is_ok(desc(attrs, d, o))) {
                    return std::vector<TensorDesc>{};
                }
                return std::vector<TensorDesc>{o};
            },
            [attrs, compute](Backend be, std::span<TensorView> o,
                             std::span<const TensorView> i) {
                const TensorView bias = i.size() > 2 ? i[2] : TensorView{};
                ComputeContext ctx = be == Backend::CUDA ? cuda_context() : cpu_context();
                return compute(attrs, o[0], i[0], i[1], bias, ctx);
            }};
}

/// Split is the variadic-output case: its descriptor query fills N entries.
template <class Call>
nnops::test::Bf16Op bf16_split_op(const SplitAttributes& attrs, Call call)
{
    return {[attrs](std::span<const TensorDesc> d, Backend) {
                std::vector<TensorDesc> outs(static_cast<size_t>(attrs.output_count()));
                return is_ok(split_output_desc(attrs, d, outs)) ? outs
                                                                : std::vector<TensorDesc>{};
            },
            [attrs, call](Backend be, std::span<TensorView> o,
                          std::span<const TensorView> i) {
                ComputeContext ctx = be == Backend::CUDA ? cuda_context() : cpu_context();
                return call(attrs, o, i, ctx);
            }};
}

/// Positional inputs -> NormInputs (the kernel's documented slot order).
NormInputs norm_inputs(const NormAttributes& attrs, std::span<const TensorView> in)
{
    NormInputs n;
    if (in.empty()) {
        return n;
    }
    const bool gated = attrs.gate_activation != EpilogueActivateType::None;
    const size_t trailing =
        (gated ? 1u : 0u) + (attrs.modulate ? (attrs.modulation_gate ? 3u : 2u) : 0u);
    const size_t base = in.size() - trailing;
    size_t i = 0;
    n.input = in[i++];
    switch (attrs.type) {
    case NormType::BatchNorm:
        n.scale = in[i++]; n.bias = in[i++]; n.mean = in[i++]; n.variance = in[i++];
        break;
    case NormType::LayerNorm:
    case NormType::GroupNorm:
        n.scale = in[i++];
        if (base >= 3) {
            n.bias = in[i++];
        }
        break;
    case NormType::RMSNorm:
        n.scale = in[i++];
        break;
    default:
        break;
    }
    if (attrs.add_residual) {
        n.residual = in[i++];
    }
    if (gated) {
        n.gate = in[i++];
    }
    if (attrs.modulate) {
        n.mod_scale = in[i++];
        n.mod_shift = in[i++];
        if (attrs.modulation_gate) {
            n.mod_gate = in[i++];
        }
    }
    return n;
}

/// The free-operator twin of conv_bf16_op: `call(attrs, out, ins, ctx)` runs the
/// operator on the arm's backend.
template <class Attrs, class DescFn, class Call>
nnops::test::Bf16Op bf16_free_op(const Attrs& attrs, DescFn desc, Call call)
{
    return {[attrs, desc](std::span<const TensorDesc> d, Backend) {
                TensorDesc o;
                if (!is_ok(desc(attrs, d, o))) {
                    return std::vector<TensorDesc>{};
                }
                return std::vector<TensorDesc>{o};
            },
            [attrs, call](Backend be, std::span<TensorView> o,
                          std::span<const TensorView> i) {
                ComputeContext ctx = be == Backend::CUDA ? cuda_context() : cpu_context();
                return call(attrs, o, i, ctx);
            }};
}

/// Norm is the named-input operator, so it needs its own adapter.
nnops::test::Bf16Op norm_bf16_op(const NormAttributes& attrs)
{
    return bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return norm_output_desc(at, d, o); },
                        [](const NormAttributes& a, std::span<TensorView> o,
                           std::span<const TensorView> i, const ComputeContext& c) {
                            return norm(a, o[0], norm_inputs(a, i), c);
                        });
}

/// TopK writes two outputs, so it does not fit bf16_free_op()'s one-descriptor
/// shape.
nnops::test::Bf16Op topk_bf16_op(const TopKAttributes& attrs)
{
    return {[attrs](std::span<const TensorDesc> d, Backend) {
                TensorDesc v, i;
                return is_ok(topk_output_desc(attrs, d, v, i))
                           ? std::vector<TensorDesc>{v, i}
                           : std::vector<TensorDesc>{};
            },
            [attrs](Backend be, std::span<TensorView> o, std::span<const TensorView> i) {
                ComputeContext ctx = be == Backend::CUDA ? cuda_context() : cpu_context();
                return topk(attrs, o[0], o[1], i[0], ctx);
            }};
}

}  // namespace

NNOPS_TEST(cuda_bf16_unary) {
    // The pack8 path (two 16 B vectors per iteration) needs a 2D row long
    // enough for it; the rank-1 case takes the flat grid-stride script.
    for (UnaryType type : {UnaryType::Exp, UnaryType::Tanh, UnaryType::Abs,
                           UnaryType::Neg, UnaryType::Sign, UnaryType::Recip,
                           UnaryType::Round, UnaryType::Ceil, UnaryType::Floor}) {
        HostTensor a = rnd({2, 3, 7, 11}, true, 17);
        const HostTensor in[] = {a};
        run_op_bf16(bf16_free_op(UnaryAttributes{type, false}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return unary_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return unary(a, o[0], i[0], c); }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_unary");
    }
    {
        HostTensor a = rnd({257}, false, 19, 0.05f, 2.0f);
        const HostTensor in[] = {a};
        run_op_bf16(bf16_free_op(UnaryAttributes{UnaryType::Sqrt, false}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return unary_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return unary(a, o[0], i[0], c); }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_unary_sqrt");
    }
}

NNOPS_TEST(cuda_bf16_eltwise) {
    for (EltwiseType type : {EltwiseType::Add, EltwiseType::Sub, EltwiseType::Mul,
                             EltwiseType::Min, EltwiseType::Max}) {
        HostTensor a = rnd({2, 3, 5, 13}, true, 17);
        HostTensor b = rnd({2, 3, 5, 13}, true, 29);
        const HostTensor in[] = {a, b};
        run_op_bf16(bf16_free_op(EltwiseAttributes{type, false}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return eltwise_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return eltwise(a, o[0], i[0], i[1], c); }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_eltwise");
    }
    {
        HostTensor a = rnd({4, 6, 9}, true, 17);
        HostTensor b = rnd({4, 6, 9}, true, 29, 0.25f, 1.0f);
        const HostTensor in[] = {a, b};
        run_op_bf16(bf16_free_op(EltwiseAttributes{EltwiseType::Div, false}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return eltwise_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return eltwise(a, o[0], i[0], i[1], c); }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_eltwise_div");
    }
}

NNOPS_TEST(cuda_bf16_activation) {
    for (ActivationType type : {ActivationType::Relu, ActivationType::Sigmoid,
                                ActivationType::Tanh, ActivationType::Gelu,
                                ActivationType::Silu, ActivationType::Elu,
                                ActivationType::HardSwish,
                                ActivationType::HardSigmoid,
                                ActivationType::Softplus, ActivationType::Mish,
                                ActivationType::Selu, ActivationType::GeluExact,
                                ActivationType::QuickGelu}) {
        ActivationAttributes attrs;
        attrs.type = type;
        attrs.alpha = type == ActivationType::Selu ? 1.6732632f
                      : type == ActivationType::HardSigmoid ? 0.2f
                      : type == ActivationType::QuickGelu ? 1.702f
                                                          : 0.01f;
        attrs.beta = type == ActivationType::Selu ? 1.0507010f
                     : type == ActivationType::HardSigmoid ? 0.5f
                                                           : 1.0f;
        HostTensor a = rnd({2, 5, 9}, true, 17, -2.0f, 2.0f);
        const HostTensor in[] = {a};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return activation_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return activation(a, o[0], i[0], {}, c); }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_activation");
    }
}

// ============================================================
// GEMM family
// ============================================================

NNOPS_TEST(cuda_bf16_matmul) {
    const int64_t shapes[][2] = {{64, 64}, {65, 63}, {5, 7}, {129, 250}};
    for (const auto& s : shapes) {
        HostTensor a = rnd({s[0], 96}, true, 17);
        HostTensor b = rnd({96, s[1]}, true, 29);
        const HostTensor in[] = {a, b};
        run_op_bf16(bf16_free_op(MatMulAttributes{}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); },
                    [](const MatMulAttributes& at, auto o, auto i, auto& c) {
                        return matmul(at, o[0], i[0], i[1],
                                      i.size() > 2 ? i[2] : TensorView{}, c);
                    }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_matmul");
    }

    // K shorter than one 16-element MMA step, and a k tile plus a partial one.
    for (int64_t k : {1, 17, 130}) {
        HostTensor a = rnd({40, k}, true, 17);
        HostTensor b = rnd({k, 40}, true, 29);
        const HostTensor in[] = {a, b};
        run_op_bf16(bf16_free_op(MatMulAttributes{}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); },
                    [](const MatMulAttributes& at, auto o, auto i, auto& c) {
                        return matmul(at, o[0], i[0], i[1],
                                      i.size() > 2 ? i[2] : TensorView{}, c);
                    }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_matmul_ragged_k");
    }

    // Both transpose flags: each picks a different copy atom and LDSM operand.
    for (int flags = 0; flags < 4; ++flags) {
        MatMulAttributes attrs;
        attrs.transpose_a = (flags & 1) != 0;
        attrs.transpose_b = (flags & 2) != 0;
        HostTensor a = rnd({attrs.transpose_a ? 48 : 37, attrs.transpose_a ? 37 : 48}, true, 17);
        HostTensor b = rnd({attrs.transpose_b ? 91 : 48, attrs.transpose_b ? 48 : 91}, true, 29);
        const HostTensor in[] = {a, b};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); },
                    [](const MatMulAttributes& at, auto o, auto i, auto& c) {
                        return matmul(at, o[0], i[0], i[1],
                                      i.size() > 2 ? i[2] : TensorView{}, c);
                    }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_matmul_transposes");
    }

    {
        // A grid one tile deep against a long reduction: the split-K cut, whose
        // partial planes are f32 whatever the operand type.
        HostTensor a = rnd({16, 2048}, true, 17);
        HostTensor b = rnd({2048, 256}, true, 29);
        const HostTensor in[] = {a, b};
        run_op_bf16(bf16_free_op(MatMulAttributes{}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); },
                    [](const MatMulAttributes& at, auto o, auto i, auto& c) {
                        return matmul(at, o[0], i[0], i[1],
                                      i.size() > 2 ? i[2] : TensorView{}, c);
                    }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_matmul_splitk");
    }

    {
        // Bias, alpha and a relu epilogue: bf16 flows through the epilogue too.
        MatMulAttributes attrs;
        attrs.alpha = 0.5f;
        attrs.epilogue.type = EpilogueActivateType::Relu;
        HostTensor a = rnd({37, 65}, false, 17);
        HostTensor b = rnd({65, 43}, false, 29);
        HostTensor bias = rnd({43}, false, 31, -0.25f, 0.25f);
        const HostTensor in[] = {a, b, bias};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); },
                    [](const MatMulAttributes& at, auto o, auto i, auto& c) {
                        return matmul(at, o[0], i[0], i[1],
                                      i.size() > 2 ? i[2] : TensorView{}, c);
                    }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_matmul_epilogue");
    }
}

NNOPS_TEST(cuda_bf16_matmul_ptx) {
    // The hand-written PTX kernel counts bf16 as its own element type -- same
    // registers, different mma opcode -- so it is checked on both B layouts and
    // on a geometry the grid gate would otherwise skip.
    {
        HostTensor a = rnd({512, 96}, true, 17);
        HostTensor b = rnd({96, 640}, true, 29);
        const HostTensor in[] = {a, b};
        run_op_bf16(bf16_free_op(MatMulAttributes{}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); },
                    [](const MatMulAttributes& at, auto o, auto i, auto& c) {
                        return matmul(at, o[0], i[0], i[1],
                                      i.size() > 2 ? i[2] : TensorView{}, c);
                    }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_matmul_ptx_nn");
    }
    {
        MatMulAttributes attrs;
        attrs.transpose_b = true;
        HostTensor a = rnd({512, 96}, false, 17);
        HostTensor b = rnd({640, 96}, false, 29);
        const HostTensor in[] = {a, b};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); },
                    [](const MatMulAttributes& at, auto o, auto i, auto& c) {
                        return matmul(at, o[0], i[0], i[1],
                                      i.size() > 2 ? i[2] : TensorView{}, c);
                    }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_matmul_ptx_tn_even");
    }
    {
        MatMulAttributes attrs;
        attrs.transpose_b = true;
        HostTensor a = rnd({2057, 96}, false, 17);
        HostTensor b = rnd({4103, 96}, false, 29);
        const HostTensor in[] = {a, b};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return matmul_output_desc(at, d, o); },
                    [](const MatMulAttributes& at, auto o, auto i, auto& c) {
                        return matmul(at, o[0], i[0], i[1],
                                      i.size() > 2 ? i[2] : TensorView{}, c);
                    }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_matmul_ptx_tn");
    }
    {
        LinearAttributes attrs;
        HostTensor x = rnd({640, 96}, true, 17);
        HostTensor w = rnd({512, 96}, true, 29);
        const HostTensor in[] = {x, w};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return linear_output_desc(at, d, o); },
                    [](const LinearAttributes& at, auto o, auto i, auto& c) {
                        return linear(at, o[0], i[0], i[1],
                                      i.size() > 2 ? i[2] : TensorView{}, c);
                    }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_linear_ptx");
    }
}

NNOPS_TEST(cuda_bf16_linear) {
    for (int64_t m : {1, 7, 65}) {
        LinearAttributes attrs;
        HostTensor x = rnd({m, 96}, true, 11);
        HostTensor w = rnd({64, 96}, false, 13);
        HostTensor bias = rnd({64}, false, 19, -0.25f, 0.25f);
        const HostTensor in[] = {x, w, bias};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return linear_output_desc(at, d, o); },
                    [](const LinearAttributes& at, auto o, auto i, auto& c) {
                        return linear(at, o[0], i[0], i[1],
                                      i.size() > 2 ? i[2] : TensorView{}, c);
                    }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_linear");
    }
    {
        LinearAttributes attrs;
        attrs.epilogue.type = EpilogueActivateType::Gelu;
        HostTensor x = rnd({33, 130}, true, 11);
        HostTensor w = rnd({40, 130}, false, 13);
        const HostTensor in[] = {x, w};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return linear_output_desc(at, d, o); },
                    [](const LinearAttributes& at, auto o, auto i, auto& c) {
                        return linear(at, o[0], i[0], i[1],
                                      i.size() > 2 ? i[2] : TensorView{}, c);
                    }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_linear_epilogue");
    }
}

// ============================================================
// Convolution family
// ============================================================

NNOPS_TEST(cuda_bf16_conv2d) {
    struct Case {
        int64_t ic = 8, oc = 16, kh = 3, kw = 3, sh = 1, sw = 1, ph = 1, pw = 1;
        bool bias = false;
    };
    std::vector<Case> cases;
    {
        Case c;                      // 3x3 s1 p1
        cases.push_back(c);
    }
    {
        Case c;                      // 1x1 pointwise
        c.kh = c.kw = 1;
        c.ph = c.pw = 0;
        c.oc = 24;
        cases.push_back(c);
    }

    for (const Case& c : cases) {
        Conv2DAttributes attrs;
        attrs.kernel_size = {c.kh, c.kw};
        attrs.stride = {c.sh, c.sw};
        attrs.padding = {c.ph, c.pw};

        HostTensor act = rnd({1, 10, 12, c.ic}, false, 23, -0.5f, 0.5f,
                             TensorLayout::NHWC);
        HostTensor wgt = rnd({c.kh, c.kw, c.ic, c.oc}, false, 29, -0.25f, 0.25f,
                             TensorLayout::HWIO);
        std::vector<HostTensor> own = {act, wgt};
        if (c.bias) { own.push_back(rnd({c.oc}, false, 31, -0.25f, 0.25f)); }
        run_op_bf16(conv_bf16_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return conv2d_output_desc(at, d, o); }, conv2d),
                    std::span<const HostTensor>(own), kTolAbs, kTolRel,
                    "cuda_bf16_conv2d");
    }
}

NNOPS_TEST(cuda_bf16_transpose_conv2d) {
    TransposeConv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.stride = {2, 2};
    attrs.padding = {1, 1};

    HostTensor act = rnd({1, 7, 9, 6}, false, 23, -0.5f, 0.5f,
                         TensorLayout::NHWC);
    HostTensor wgt = rnd({6, 4, 3, 3}, false, 29, -0.25f, 0.25f);
    HostTensor bias = rnd({4}, false, 31, -0.25f, 0.25f);
    const HostTensor in[] = {act, wgt, bias};
    run_op_bf16(conv_bf16_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return transpose_conv2d_output_desc(at, d, o); }, transpose_conv2d),
                std::span<const HostTensor>(in), kTolAbs, kTolRel,
                "cuda_bf16_transpose_conv2d");
}

NNOPS_TEST(cuda_bf16_depthwise_conv) {
    DepthwiseConvAttributes attrs;
    attrs.kernel_size = {1, 3, 3};
    attrs.padding = {0, 1, 1};

    const int64_t C = 8;
    HostTensor in = rnd({1, 9, 11, C}, false, 17, -1.0f, 1.0f,
                        TensorLayout::NHWC);
    HostTensor w = rnd({3, 3, C}, false, 23, -0.5f, 0.5f, TensorLayout::HWCM);
    HostTensor b = rnd({C}, false, 29, -0.25f, 0.25f);
    const HostTensor ins[] = {in, w, b};
    run_op_bf16(conv_bf16_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return depthwise_conv_output_desc(at, d, o); }, depthwise_conv),
                std::span<const HostTensor>(ins), kTolAbs, kTolRel,
                "cuda_bf16_depthwise_conv");
}

NNOPS_TEST(cuda_bf16_depthwise_transpose_conv) {
    DepthwiseTransposeConv2DAttributes attrs;
    attrs.kernel_size = {2, 2};
    attrs.stride = {2, 2};

    const int64_t C = 7;
    HostTensor act = rnd({1, 5, 6, C}, false, 23, -0.5f, 0.5f,
                         TensorLayout::NHWC);
    HostTensor wgt = rnd({2, 2, C}, false, 29, -0.25f, 0.25f,
                         TensorLayout::HWCM);
    const HostTensor in[] = {act, wgt};
    run_op_bf16(conv_bf16_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return depthwise_transpose_conv2d_output_desc(at, d, o); },
                             depthwise_transpose_conv2d),
                std::span<const HostTensor>(in), kTolAbs, kTolRel,
                "cuda_bf16_depthwise_transpose_conv");
}

// ============================================================
// Reductions and windows
// ============================================================

NNOPS_TEST(cuda_bf16_pooling) {
    for (PoolingType type : {PoolingType::Max, PoolingType::Average}) {
        PoolingAttributes attrs = window(type, 3, 2, 1);
        if (type == PoolingType::Average) { attrs.exclude_pad = true; }
        HostTensor a = rnd({1, 9, 11, 8}, false, 13, -1.0f, 1.0f,
                           TensorLayout::NHWC);
        const HostTensor in[] = {a};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return pooling_output_desc(at, d, o); },
                        [](const PoolingAttributes& a, std::span<TensorView> o,
                           std::span<const TensorView> i, const ComputeContext& c) {
                            return pooling(a, o[0], i[0], c);
                        }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_pooling");
    }
}

NNOPS_TEST(cuda_bf16_softmax) {
    for (bool log_softmax : {false, true}) {
        SoftmaxAttributes attrs;
        // The rank-3 channel-last dims are [N, L, C]; softmax over the 37-long
        // axis is position 1.
        attrs.axis = 1;
        attrs.log_softmax = log_softmax;
        HostTensor a = rnd({2, 37, 5}, false, 17, -2.0f, 2.0f,
                           TensorLayout::NHWC);
        const HostTensor in[] = {a};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return softmax_output_desc(at, d, o); },
                        [](const SoftmaxAttributes& a, std::span<TensorView> o,
                           std::span<const TensorView> i, const ComputeContext& c) {
                            return softmax(a, o[0], i[0], c);
                        }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_softmax");
    }
}

NNOPS_TEST(cuda_bf16_norm) {
    {
        NormAttributes attrs;
        attrs.type = NormType::LayerNorm;
        HostTensor x = rnd({4, 8, 16}, true, 23, -1.0f, 1.0f);
        HostTensor scale = rnd({16}, false, 81, -1.0f, 1.0f);
        HostTensor bias = rnd({16}, false, 82, -1.0f, 1.0f);
        const HostTensor in[] = {x, scale, bias};
        run_op_bf16(norm_bf16_op(attrs),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_layernorm");
    }
    {
        NormAttributes attrs;
        attrs.type = NormType::RMSNorm;
        HostTensor x = rnd({4, 7, 32}, true, 23, -1.0f, 1.0f);
        HostTensor scale = rnd({32}, false, 91, -1.0f, 1.0f);
        const HostTensor in[] = {x, scale};
        run_op_bf16(norm_bf16_op(attrs),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_rmsnorm");
    }
    {
        NormAttributes attrs;
        attrs.type = NormType::GroupNorm;
        attrs.num_groups = 4;
        HostTensor x = rnd({2, 6, 7, 8}, false, 23, -1.0f, 1.0f,
                           TensorLayout::NHWC);
        HostTensor scale = rnd({8}, false, 95, -1.0f, 1.0f);
        HostTensor bias = rnd({8}, false, 96, -1.0f, 1.0f);
        const HostTensor in[] = {x, scale, bias};
        run_op_bf16(norm_bf16_op(attrs),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_groupnorm");
    }
}

NNOPS_TEST(cuda_bf16_reduce) {
    for (ReduceType type : {ReduceType::Sum, ReduceType::Mean, ReduceType::Max,
                            ReduceType::Min}) {
        ReduceAttributes attrs;
        attrs.type = type;
        attrs.axes.push_back(-1);
        attrs.keepdims = true;
        HostTensor a = rnd({3, 4, 13}, true, 17, -1.0f, 1.0f);
        const HostTensor in[] = {a};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return reduce_output_desc(at, d, o); },
                        [](const ReduceAttributes& a, std::span<TensorView> o,
                           std::span<const TensorView> i, const ComputeContext& c) {
                            return reduce(a, o[0], i[0], c);
                        }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_reduce");
    }
}

NNOPS_TEST(cuda_bf16_resize) {
    for (ResizeMode mode : {ResizeMode::Nearest, ResizeMode::Linear,
                            ResizeMode::Cubic}) {
        ResizeAttributes attrs;
        attrs.mode = mode;
        attrs.output_size = {0, 13, 17};
        HostTensor a = rnd({1, 7, 9, 4}, false, 17, -1.0f, 1.0f,
                           TensorLayout::NHWC);
        const HostTensor in[] = {a};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return resize_output_desc(at, d, o); },
                        [](const ResizeAttributes& a, std::span<TensorView> o,
                           std::span<const TensorView> i, const ComputeContext& c) {
                            return resize(a, o[0], i[0], c);
                        }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_resize");
    }
}

NNOPS_TEST(cuda_bf16_cumsum) {
    for (bool reverse : {false, true}) {
        CumSumAttributes attrs;
        attrs.axis = 1;
        attrs.reverse = reverse;
        HostTensor a = rnd({3, 11, 5}, true, 17, -1.0f, 1.0f);
        const HostTensor in[] = {a};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return cumsum_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return cumsum(a, o[0], i[0], c); }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_cumsum");
    }
}

// ============================================================
// Movement
// ============================================================

NNOPS_TEST(cuda_bf16_move) {
    {
        HostTensor a = rnd({2, 3, 4, 5}, true, 17);
        const HostTensor in[] = {a};
        run_op_bf16(bf16_free_op(PermuteAttributes{{0, 1, 3, 2}}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return permute_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return permute(a, o[0], i[0], c); }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_permute");
    }
    {
        SliceAttributes attrs;
        attrs.starts = {1, 2};
        attrs.ends = {5, 7};
        attrs.axes = {1, 2};
        HostTensor a = rnd({3, 8, 9}, true, 17);
        const HostTensor in[] = {a};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return slice_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return slice(a, o[0], i[0], c); }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_slice");
    }
    {
        HostTensor a = rnd({2, 3, 4}, true, 17);
        HostTensor b = rnd({2, 5, 4}, true, 29);
        const HostTensor in[] = {a, b};
        run_op_bf16(bf16_free_op(ConcatAttributes{1}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return concat_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return concat(a, o[0], i, c); }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_concat");
    }
    {
        HostTensor a = rnd({2, 6, 4}, true, 17);
        const HostTensor in[] = {a};
        run_op_bf16(bf16_split_op(SplitAttributes{1, {2, 4}, 0},
                                  [](auto& a, auto o, auto i, auto& c) {
                                      return split(a, o, i[0], c);
                                  }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_split");
    }
    {
        HostTensor a = rnd({3, 5}, true, 17);
        TileAttributes attrs;
        attrs.repeats = {2, 3};
        const HostTensor in[] = {a};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return tile_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return tile(a, o[0], i[0], c); }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_tile");
    }
    for (PadAttributes::Mode mode : {PadAttributes::Mode::Constant,
                                     PadAttributes::Mode::Edge,
                                     PadAttributes::Mode::Reflect}) {
        PadAttributes attrs;
        attrs.pads = {0, 1, 1, 1, 0, 1, 1, 1};
        attrs.mode = mode;
        attrs.constant_value = 0.25f;
        HostTensor a = rnd({2, 3, 6, 7}, true, 17);
        const HostTensor in[] = {a};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return pad_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return pad(a, o[0], i[0], c); }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_pad");
    }
}

// ============================================================
// Index-driven
// ============================================================

NNOPS_TEST(cuda_bf16_gather_scatter) {
    {
        GatherAttributes attrs;
        attrs.axis = 1;
        HostTensor data = rnd({4, 6, 3}, true, 17);
        HostTensor index = idxs({4, 3, 3}, {0, 2, 5, 1, 4, 3, 5, 0, 2, 2, 3, 1});
        const HostTensor in[] = {data, index};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return gather_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return gather(a, o[0], i[0], i[1], c); }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_gather");
    }
    {
        // Index sets are duplicate-free, so each destination element sees one
        // update and both routes apply the same single operation.
        ScatterElementsAttributes attrs;
        attrs.axis = 1;
        HostTensor data = rnd({4, 6}, false, 17);
        HostTensor index = idxs({4, 3}, {0, 2, 5, 1, 4, 0, 5, 2, 3, 4, 1, 0});
        HostTensor updates = rnd({4, 3}, false, 29);
        const HostTensor in[] = {data, index, updates};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return scatter_elements_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return scatter_elements(a, o[0], i[0], i[1], i[2], c); }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_scatter");
    }
    {
        ScatterElementsAttributes attrs;
        attrs.axis = 1;
        attrs.reduction = ScatterReduction::Add;
        HostTensor data = rnd({4, 6}, false, 17);
        HostTensor index = idxs({4, 3}, {0, 2, 5, 1, 4, 0, 5, 2, 3, 4, 1, 0});
        HostTensor updates = rnd({4, 3}, false, 29);
        const HostTensor in[] = {data, index, updates};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return scatter_elements_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return scatter_elements(a, o[0], i[0], i[1], i[2], c); }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_scatter_add");
    }
}

NNOPS_TEST(cuda_bf16_topk_argmax) {
    {
        TopKAttributes attrs;
        attrs.axis = -1;
        attrs.k = 3;
        HostTensor a = distinct({3, 9}, 1);
        const HostTensor in[] = {a};
        run_op_bf16(topk_bf16_op(attrs),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_topk");
    }
    {
        ArgMinMaxAttributes attrs;
        attrs.axis = 1;
        HostTensor a = distinct({4, 7}, 1);
        const HostTensor in[] = {a};
        run_op_bf16(bf16_free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return argminmax_output_desc(at, d, o); },
                        [](const ArgMinMaxAttributes& a, std::span<TensorView> o,
                           std::span<const TensorView> i, const ComputeContext& c) {
                            return argmax(a, o[0], i[0], c);
                        }),
                    std::span<const HostTensor>(in), kTolAbs, kTolRel,
                    "cuda_bf16_argmax");
    }
}
}  // namespace cuda_merged_merged_bf16
#endif  // NNOPS_HAS_CUDA
