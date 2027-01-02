/// @file test_group_query_attention.cpp
/// @brief attention() / causal_attention() tests against the CPU reference.
///
/// reference::attention_ref is f32 only, so f16 is compared against
/// the f32 reference on the same values with the arch-aware kF16AccumTol.
///
/// The operator has two input contracts, one per function (the test's local
/// `causal` flag picks between them):
///   - attention(): explicit Q, K, V and an external mask — the ViT /
///     encoder form, tested in merged and per-head layouts with padding masks,
///     additive bias, broadcast bias and packed documents;
///   - causal_attention(): Q and a [B, H_kv, S, D] cache the caller wrote —
///     the decoder form, tested across prefill, decode, per-batch positions and
///     the standard / flash / decode routes, in fp and int8.
///
/// Both forms cover the three head ratios that matter (MQA, a grouped ratio
/// and H_kv == H) and both routes (standard, and flash once Sq*Sk reaches
/// kFlashMinScores = 1 << 16). The threaded cases drive the decode route over a
/// long run so the plan splits it into KV slices.

#include "nnops/ops/attention.hpp"
#include "ops/validate_api.hpp"
#include "backend/cpu/attention/attention.h"   // AttentionConfig / get_attention_plan
#include "backend/cpu/attention/attention_internal.h" // int8 column sums
#include "common/test_harness.hpp"
#include "common/cpu_pool.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"
#include "common/test_helpers.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "nnops/ops/multi_latent_attention.hpp"
#include "common/cuda_test_helper.hpp"
#ifdef NNOPS_HAS_CUDA
#include "backend/cuda/attention/attention_mla_host.hpp"
#endif
#include <cstdint>
#include <initializer_list>
#include <span>
#ifdef NNOPS_HAS_CUDA
#include "backend/cuda/attention/attention_mla_host.hpp"
#endif
#include "common/cuda_test_helper.hpp"
#include <cstdint>
#include <initializer_list>
#include <span>
#include "common/cuda_test_helper.hpp"

using namespace nnops;

namespace {

/// The test's attributes plus the contract flag the single class used to carry:
/// the two functions take the same struct and the caller names the contract.
struct TestAttrs : AttentionAttributes {
    bool causal = true;
};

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

std::vector<TensorDesc> attention_desc(std::span<const TensorDesc> inputs)
{
    TensorDesc out;
    if (!is_ok(attention_output_desc(inputs, out))) {
        return {};
    }
    return {out};
}

Status attention_run(bool causal, const AttentionAttributes& attrs, TensorView& out,
                     std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return causal ? causal_attention(attrs, out, causal_attention_inputs(inputs), ctx)
                  : attention(attrs, out, attention_inputs(inputs), ctx);
}

Status attention_contract_validate(bool causal, const AttentionAttributes& attrs,
                                   std::span<const TensorDesc> inputs,
                                   std::span<const TensorDesc> outputs)
{
    return causal ? causal_attention_validate(attrs, inputs, outputs)
                  : attention_validate(attrs, inputs, outputs);
}

}  // namespace

namespace cpu = nnops::backend::cpu;

namespace nnops::backend::cpu::reference {
void attention_ref(bool causal, const AttentionAttributes& attrs,
                   TensorView& output,
                   std::span<const TensorView> inputs,
                   const ComputeContext& ctx);
}

namespace {

TensorDesc td(std::initializer_list<int64_t> dims) {
    TensorDesc d;
    d.rank = static_cast<int64_t>(dims.size());
    for (int64_t v : dims) { d.dims.push_back(v); }
    return d;
}

/// Descriptor list addressed by slot; unset slots stay empty.
struct SlotDescs {
    std::vector<TensorDesc> d;
    SlotDescs& put(size_t slot, const TensorDesc& t) {
        while (d.size() <= slot) { d.push_back(TensorDesc{}); }
        d[slot] = t;
        return *this;
    }
};

struct Case {
    std::vector<int64_t> qshape;   // [B, Sq, H*D] or a rank-4 form
    std::vector<int64_t> kshape;   // the step's K/V block, same rank as Q
    int64_t heads = 4;
    int64_t kv_heads = 2;
    float scale = 0.0f;
    bool causal = true;            // selects the cache form
    bool mask = false;             // explicit form only
    int64_t past = 0;              // cache rows before the step's block
    int route = -1;                // 0 standard, 1 flash, 2 decode; -1 unchecked
    std::vector<int32_t> seqlens;  // per-batch valid run length; empty = full
    float softcap = 0.0f;
    int64_t window = 0;
    bool head_bias = false;        // [B, H, Sq, Sk] rather than [Sq, Sk]
    EpilogueActivateType gate = EpilogueActivateType::None;
    AttentionHeadLayout layout = AttentionHeadLayout::Auto;
    bool int8 = false;             // quantize the cache
    bool per_tensor = false;       // one scale instead of one per token
    int64_t sink = 0;              // always-visible leading cache rows
    std::vector<int64_t> pos_ids;  // per-batch first query row; empty = derived
    bool head_sink = false;        // the [H] virtual-key input
    bool quantize_q = false;       // dynamic int8 query over an int8 cache
    bool quantize_pv = false;      // int8 probabilities for P·V
    /// Snap Q onto the int8 grid the dynamic path will quantize it to, so that
    /// path's product is exact and the comparison can keep the fp tolerance.
    bool q_on_grid = false;
};

/// Element of a Q/K/V-like view: rank 3 is merged [B, S, H*D], rank 4 is
/// [B, H, S, D] or, with @p bshd, [B, S, H, D].
float head_elem(const TensorView& v, bool bshd, int64_t b, int64_t s, int64_t h, int64_t d,
                int64_t dhead)
{
    const float* p = v.ptr<float>();
    if (v.rank() == 3) {
        return p[b * v.stride_elems(0) + s * v.stride_elems(1) + h * dhead + d];
    }
    if (bshd) {
        return p[b * v.stride_elems(0) + s * v.stride_elems(1) + h * v.stride_elems(2) + d];
    }
    return p[b * v.stride_elems(0) + h * v.stride_elems(1) + s * v.stride_elems(2) + d];
}

/// Fixed-size pool over a CpuBackend (test_conv2d.cpp pattern); items are
/// claimed atomically. Installed only for the cases that need a worker grid.
using nnops::test::SimplePool;

/// Everything one call needs, with the buffers kept alive beside the views.
struct Built {
    TestAttrs attrs;
    std::vector<std::vector<float>> keep_f32;
    std::vector<std::vector<int8_t>> keep_i8;
    std::vector<int32_t> sl;
    std::vector<int64_t> pos;
    std::vector<TensorDesc> descs;
    std::vector<TensorView> ins;
    bool ok = false;
};

/// Symmetric int8 quantization of one [B, Hkv, Skv, D] cache: one scale per
/// token ([B, Hkv, Skv]) or one for the whole tensor.
void quantize_cache(const std::vector<float>& x, int64_t B, int64_t Hkv, int64_t Skv,
                    int64_t D, bool per_tensor, std::vector<int8_t>& q,
                    std::vector<float>& scale)
{
    const int64_t n = static_cast<int64_t>(x.size());
    q.resize(static_cast<size_t>(n));
    const auto quant = [](float v, float s) {
        const float t = std::round(v / s);
        return static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, t)));
    };
    if (per_tensor) {
        float amax = 0.0f;
        for (float v : x) { amax = std::max(amax, std::fabs(v)); }
        const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
        scale.assign(1, s);
        for (int64_t i = 0; i < n; ++i) {
            q[static_cast<size_t>(i)] = quant(x[static_cast<size_t>(i)], s);
        }
        return;
    }
    scale.assign(static_cast<size_t>(B * Hkv * Skv), 1.0f);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < Hkv; ++h) {
            for (int64_t t = 0; t < Skv; ++t) {
                const int64_t base = ((b * Hkv + h) * Skv + t) * D;
                float amax = 0.0f;
                for (int64_t d = 0; d < D; ++d) {
                    amax = std::max(amax, std::fabs(x[static_cast<size_t>(base + d)]));
                }
                const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
                scale[static_cast<size_t>((b * Hkv + h) * Skv + t)] = s;
                for (int64_t d = 0; d < D; ++d) {
                    q[static_cast<size_t>(base + d)] =
                        quant(x[static_cast<size_t>(base + d)], s);
                }
            }
        }
    }
}

/// Assemble the input list of @p c. In the cache form the step's rows are
/// copied into a [B, H_kv, Skv, D] cache at each batch's own tail, so the
/// query block is always the last Sq rows of the run.
Built build(const Case& c, uint64_t seed)
{
    Built b;
    b.attrs.num_heads = c.heads;
    b.attrs.kv_num_heads = c.kv_heads;
    b.attrs.scale = c.scale;
    b.attrs.causal = c.causal;
    b.attrs.softcap = c.softcap;
    b.attrs.local_window_size = c.window > 0 ? c.window : -1;
    b.attrs.sink_tokens = c.sink;
    b.attrs.output_gate = c.gate;
    b.attrs.head_layout = c.layout;
    b.attrs.quantize_query = c.quantize_q;
    b.attrs.quantize_pv = c.quantize_pv;

    const bool bshd = c.layout == AttentionHeadLayout::BSHD;
    const bool merged = c.kshape.size() == 3;
    const int64_t B = c.qshape[0];
    const int64_t Hkv = c.kv_heads;
    const int64_t D = merged ? c.kshape[2] / Hkv : c.kshape[3];
    const int64_t Sk_new = merged ? c.kshape[1] : (bshd ? c.kshape[1] : c.kshape[2]);
    const int64_t Sq = merged ? c.qshape[1] : (bshd ? c.qshape[1] : c.qshape[2]);
    if (Sq <= 0 || Sk_new <= 0 || D <= 0 || B <= 0) {
        return b;
    }

    auto [qv, q] = test::make_random_tensor(c.qshape, -1.0f, 1.0f, seed);
    if (c.q_on_grid) {
        // Per (batch, head, query row): the row's own symmetric int8 grid, the
        // same pick the kernel makes, so its product is exact.
        float* qp = q.ptr<float>();
        for (int64_t bb = 0; bb < B; ++bb) {
            for (int64_t h = 0; h < c.heads; ++h) {
                for (int64_t s = 0; s < Sq; ++s) {
                    float amax = 0.0f;
                    for (int64_t d = 0; d < D; ++d) {
                        amax = std::max(amax, std::fabs(head_elem(q, bshd, bb, s, h, d, D)));
                    }
                    const float sc = amax > 0.0f ? amax / 127.0f : 1.0f;
                    for (int64_t d = 0; d < D; ++d) {
                        const float x = head_elem(q, bshd, bb, s, h, d, D);
                        const float qi = std::clamp(std::nearbyintf(x / sc), -127.0f, 127.0f);
                        // Write through the same addressing head_elem reads.
                        if (q.rank() == 3) {
                            qp[bb * q.stride_elems(0) + s * q.stride_elems(1) + h * D + d] =
                                qi * sc;
                        } else if (bshd) {
                            qp[bb * q.stride_elems(0) + s * q.stride_elems(1) +
                               h * q.stride_elems(2) + d] = qi * sc;
                        } else {
                            qp[bb * q.stride_elems(0) + h * q.stride_elems(1) +
                               s * q.stride_elems(2) + d] = qi * sc;
                        }
                    }
                }
            }
        }
    }
    b.keep_f32.push_back(std::move(qv));
    auto [kv, k] = test::make_random_tensor(c.kshape, -1.0f, 1.0f, seed + 1);
    b.keep_f32.push_back(std::move(kv));
    auto [vv, v] = test::make_random_tensor(c.kshape, -1.0f, 1.0f, seed + 2);
    b.keep_f32.push_back(std::move(vv));

    TensorView past_k, past_v;
    if (c.past > 0) {
        auto ps = c.kshape;
        ps[merged ? 1 : (bshd ? 1 : 2)] = c.past;
        auto [a, ka] = test::make_random_tensor(ps, -1.0f, 1.0f, seed + 3);
        b.keep_f32.push_back(std::move(a));
        past_k = ka;
        auto [bv, vb] = test::make_random_tensor(ps, -1.0f, 1.0f, seed + 4);
        b.keep_f32.push_back(std::move(bv));
        past_v = vb;
    }

    b.ins.assign(9, TensorView{});
    b.ins[0] = q;

    if (!c.causal) {
        b.ins[1] = k;
        b.ins[2] = v;
        if (c.mask) {
            const std::vector<int64_t> ms = c.head_bias
                ? std::vector<int64_t>{B, c.heads, Sq, Sk_new}
                : std::vector<int64_t>{Sq, Sk_new};
            auto [mv, m] = test::make_random_tensor(ms, -2.0f, 2.0f, seed + 5);
            b.keep_f32.push_back(std::move(mv));
            b.ins[3] = m;
        }
        if (!c.seqlens.empty()) {
            b.sl = c.seqlens;
            b.ins[4] = TensorView(std::vector<int64_t>{static_cast<int64_t>(b.sl.size())},
                                  DataType::s32, b.sl.data());
        }
    } else {
        if (c.mask) {
            return b; // the cache form derives its mask from the positions
        }
        int64_t Skv = c.past + Sk_new;
        for (const int32_t L : c.seqlens) {
            Skv = std::max<int64_t>(Skv, L);
        }
        if (Skv < Sq) {
            return b;
        }

        const auto build_one = [&](const TensorView& nv, const TensorView& pv,
                                   std::vector<float>& out) -> bool {
            out.assign(static_cast<size_t>(B * Hkv * Skv * D), 0.0f);
            for (int64_t bb = 0; bb < B; ++bb) {
                const int64_t L = c.seqlens.empty() ? Skv : c.seqlens[static_cast<size_t>(bb)];
                const int64_t start = L - Sk_new;
                if (L < Sq || start < 0 || start > c.past) {
                    return false;
                }
                for (int64_t h = 0; h < Hkv; ++h) {
                    for (int64_t t = 0; t < L; ++t) {
                        for (int64_t d = 0; d < D; ++d) {
                            const float e = (t < start)
                                ? head_elem(pv, bshd, bb, c.past - start + t, h, d, D)
                                : head_elem(nv, bshd, bb, t - start, h, d, D);
                            out[static_cast<size_t>(((bb * Hkv + h) * Skv + t) * D + d)] = e;
                        }
                    }
                }
            }
            return true;
        };
        std::vector<float> ck, cv;
        if (!build_one(k, past_k, ck) || !build_one(v, past_v, cv)) {
            return b;
        }

        const std::vector<int64_t> cdims = {B, Hkv, Skv, D};
        if (!c.int8) {
            b.keep_f32.push_back(std::move(ck));
            b.ins[1] = TensorView(std::span<const int64_t>(cdims), DataType::f32,
                                  b.keep_f32.back().data());
            b.keep_f32.push_back(std::move(cv));
            b.ins[2] = TensorView(std::span<const int64_t>(cdims), DataType::f32,
                                  b.keep_f32.back().data());
        } else {
            std::vector<int8_t> qk, qv;
            std::vector<float> sk, sv;
            quantize_cache(ck, B, Hkv, Skv, D, c.per_tensor, qk, sk);
            quantize_cache(cv, B, Hkv, Skv, D, c.per_tensor, qv, sv);
            b.keep_i8.push_back(std::move(qk));
            b.ins[1] = TensorView(std::span<const int64_t>(cdims), DataType::s8,
                                  b.keep_i8.back().data());
            b.keep_i8.push_back(std::move(qv));
            b.ins[2] = TensorView(std::span<const int64_t>(cdims), DataType::s8,
                                  b.keep_i8.back().data());
            const std::vector<int64_t> sdim = c.per_tensor
                ? std::vector<int64_t>{1}
                : std::vector<int64_t>{B, Hkv, Skv};
            b.keep_f32.push_back(std::move(sk));
            b.ins[5] = TensorView(sdim, DataType::f32, b.keep_f32.back().data());
            b.keep_f32.push_back(std::move(sv));
            b.ins[6] = TensorView(sdim, DataType::f32, b.keep_f32.back().data());
        }
        if (!c.seqlens.empty()) {
            b.sl = c.seqlens;
            b.ins[3] = TensorView(std::vector<int64_t>{static_cast<int64_t>(b.sl.size())},
                                  DataType::s32, b.sl.data());
        }
        if (!c.pos_ids.empty()) {
            b.pos = c.pos_ids;
            b.ins[4] = TensorView(std::vector<int64_t>{static_cast<int64_t>(b.pos.size())},
                                  DataType::s64, b.pos.data());
        }
    }

    if (c.gate != EpilogueActivateType::None) {
        auto [gv, g] = test::make_random_tensor(c.qshape, -4.0f, 4.0f, seed + 6);
        b.keep_f32.push_back(std::move(gv));
        b.ins[8] = g;
    }
    if (c.head_sink) {
        auto [sv, sink] = test::make_random_tensor({c.heads}, -3.0f, 3.0f, seed + 7);
        b.keep_f32.push_back(std::move(sv));
        b.ins[c.causal ? 7 : 5] = sink;
    }

    b.descs.clear();
    for (const auto& t : b.ins) { b.descs.push_back(t.desc()); }
    b.ok = true;
    return b;
}

/// fast path vs reference on f32; returns false on the first mismatch.
/// @p rel_tol / @p abs_tol widen the fp threshold for a case whose arithmetic
/// the path changes on purpose (int8 logits), returning the worst deviation.
bool fast_vs_ref(const Case& c, bool& used_flash, cpu::AttentionPlan* plan_out = nullptr,
                 const CpuBackend* pool = nullptr, float rel_tol = 1e-3f,
                 float abs_tol = 1e-4f, float* worst_out = nullptr)
{
    Built b = build(c, 100);
    if (!b.ok) {
        std::printf("        case could not be assembled");
        for (const auto d : c.qshape) { std::printf(" %lld", (long long)d); }
        std::printf(" /");
        for (const auto d : c.kshape) { std::printf(" %lld", (long long)d); }
        std::printf(" heads %lld kv %lld\n", (long long)c.heads, (long long)c.kv_heads);
        return false;
    }
    const auto out_descs = attention_desc(b.descs);
    if (out_descs.size() != 1) {
        std::printf("        expected one output, got %zu\n", out_descs.size());
        return false;
    }
    const int64_t out_numel = out_descs[0].numel();

    cpu::AttentionConfig pcfg;
    pcfg.num_heads = c.heads;
    pcfg.num_kv_heads = c.kv_heads;
    pcfg.causal = c.causal;
    pcfg.softcap = c.softcap;
    pcfg.window = c.window;
    pcfg.bshd = c.layout == AttentionHeadLayout::BSHD;
    pcfg.quantize_q = c.quantize_q;
    pcfg.quantize_pv = c.quantize_pv;
    if (c.causal) {
        pcfg.seqlens_slot = 3;
        pcfg.seqlens_is_length = true;
        pcfg.pos_ids_slot = 4;
        pcfg.k_scale_slot = 5;
        pcfg.v_scale_slot = 6;
        pcfg.sink_slot = 7;
        pcfg.gate_slot = 8;
    } else {
        pcfg.bias_slot = 3;
        pcfg.kpm_slot = 4;
        pcfg.sink_slot = 5;
        pcfg.cu_q_slot = 6;
        pcfg.cu_k_slot = 7;
        pcfg.gate_slot = 8;
        pcfg.kv_bshd = pcfg.bshd;
    }
    const cpu::AttentionPlan plan = cpu::get_attention_plan(
        pcfg, b.descs, out_descs, pool != nullptr ? pool->worker_count() : 1,
        pool != nullptr && pool->thread_slot_count() > 0);
    used_flash = plan.use_flash;
    if (plan_out) { *plan_out = plan; }
    if (c.route >= 0) {
        const int got = plan.use_decode ? 2 : (plan.use_flash ? 1 : 0);
        if (got != c.route) {
            std::printf("        route mismatch: want %d, got %d\n", c.route, got);
            return false;
        }
    }

    std::vector<float> fast_buf(static_cast<size_t>(out_numel));
    auto fast_out = test::make_channel_first(out_descs[0], fast_buf.data());
    ComputeContext fast_ctx;
    if (pool != nullptr) { fast_ctx.cpu = *pool; }
    if (attention_run(b.attrs.causal, b.attrs, fast_out, b.ins, fast_ctx) != Status::ok) {
        std::printf("        compute rejected the call\n");
        return false;
    }

    std::vector<float> ref_buf(static_cast<size_t>(out_numel));
    auto ref_out = test::make_channel_first(out_descs[0], ref_buf.data());
    nnops::backend::cpu::reference::attention_ref(b.attrs.causal, b.attrs, ref_out, b.ins, {});

    float max_diff = 0.0f;
    float max_ref = 0.0f;
    for (int64_t i = 0; i < out_numel; ++i) {
        const float diff = std::abs(fast_buf[static_cast<size_t>(i)] -
                                    ref_buf[static_cast<size_t>(i)]);
        max_diff = std::max(max_diff, diff);
        max_ref = std::max(max_ref, std::abs(ref_buf[static_cast<size_t>(i)]));
        const float thr = abs_tol + rel_tol * std::max(std::abs(fast_buf[static_cast<size_t>(i)]),
                                                       std::abs(ref_buf[static_cast<size_t>(i)]));
        if (diff > thr) {
            std::printf("        worst mismatch at %lld: fast %.6f vs ref %.6f\n",
                        (long long)i, (double)fast_buf[static_cast<size_t>(i)],
                        (double)ref_buf[static_cast<size_t>(i)]);
            return false;
        }
    }
    // The worst deviation against the output's largest component: one scale for
    // the whole tile, so a tiny reference element cannot inflate it.
    if (worst_out != nullptr) {
        *worst_out = max_ref > 0.0f ? max_diff / max_ref : max_diff;
    }
    return true;
}

} // anonymous namespace

// ============================================================
// Shapes and descriptor rules
// ============================================================

NNOPS_TEST(gqa_output_shape_follows_q) {
    TestAttrs attrs;
    attrs.num_heads = 8;
    attrs.kv_num_heads = 2;
    attrs.causal = false;


    TensorDesc q = td({1, 5, 8 * 16});     // [B, Sq, H*D]
    TensorDesc k = td({1, 9, 2 * 16});     // [B, Sk, H_kv*D]
    TensorDesc v = td({1, 9, 2 * 16});
    const TensorDesc descs[] = {q, k, v};
    auto outs = attention_desc(descs);

    NNOPS_EXPECT_EQ(outs.size(), size_t(1));
    NNOPS_EXPECT_EQ(outs[0].rank, int64_t(3));
    NNOPS_EXPECT_EQ(outs[0].dims[0], int64_t(1));
    NNOPS_EXPECT_EQ(outs[0].dims[1], int64_t(5));
    NNOPS_EXPECT_EQ(outs[0].dims[2], int64_t(8 * 16));

    const TensorDesc out_descs[] = {outs[0]};
    NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, descs, out_descs) == Status::ok);

    // H % H_kv != 0 is not a legal grouping.
    TestAttrs bad;
    bad.num_heads = 8;
    bad.kv_num_heads = 3;
    bad.causal = false;
    NNOPS_EXPECT_TRUE(attention_contract_validate(bad.causal, bad, descs, out_descs) == Status::invalid_argument);

    // K's kv-head width must match kv_num_heads.
    TensorDesc k_bad = td({1, 9, 8 * 16});
    const TensorDesc bad_descs[] = {q, k_bad, v};
    NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, bad_descs, out_descs) == Status::invalid_argument);
}

NNOPS_TEST(gqa_rejects_seq_mismatch) {
    TestAttrs attrs;
    attrs.num_heads = 4;
    attrs.kv_num_heads = 2;
    attrs.causal = false;

    TensorDesc q = td({1, 5, 4 * 8});
    TensorDesc k = td({1, 9, 2 * 8});
    TensorDesc v = td({1, 7, 2 * 8});   // shorter value run
    const TensorDesc descs[] = {q, k, v};
    const TensorDesc out_descs[] = {td({1, 5, 4 * 8})};
    NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, descs, out_descs) == Status::invalid_argument);
}

// ============================================================
// Explicit form (ViT / encoder)
// ============================================================

NNOPS_TEST(gqa_explicit_matches_ref) {
    const Case cases[] = {
        // MQA: one kv head for every query head, merged.
        {{1, 6, 8 * 8},   {1, 6, 1 * 8},  8, 1, 0.0f, false},
        // Grouped ratio 2, merged.
        {{2, 5, 6 * 8},   {2, 5, 3 * 8},  6, 3, 0.0f, false},
        // Ratio 4 with a non-default scale.
        {{1, 4, 8 * 16},  {1, 4, 2 * 16}, 8, 2, 0.5f, false},
        // Additive mask, shared by every batch and head.
        {{1, 6, 4 * 8},   {1, 6, 2 * 8},  4, 2, 0.0f, false, true},
        // Per-head additive bias.
        {{2, 5, 4 * 8},   {2, 5, 2 * 8},  4, 2, 0.0f, false, true, 0, -1, {}, 0.0f, 0, true},
        // Cross attention: a shorter query run reading a longer key run.
        {{1, 3, 4 * 8},   {1, 9, 1 * 8},  4, 1, 0.0f, false},
        // Per-batch padding lengths: each batch reads its own prefix.
        {{2, 4, 4 * 8},   {2, 7, 2 * 8},  4, 2, 0.0f, false, false, 0, -1, {7, 3}},
        // Explicit [B, H, S, D] / [B, H_kv, S, D].
        {{2, 6, 5, 8},    {2, 3, 5, 8},   6, 3, 0.0f, false},
        // H_kv == H is plain MHA.
        {{1, 7, 4 * 8},   {1, 7, 4 * 8},  4, 4, 0.0f, false},
        // Multi-k-block head dim (D = 192 splits 128 + 64 at Kc = 128).
        {{1, 4, 2 * 192}, {1, 4, 1 * 192}, 2, 1, 0.0f, false},
    };

    for (const auto& c : cases) {
        bool flash = false;
        NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash));
        (void)flash;
    }
}

NNOPS_TEST(gqa_explicit_flash_matches_ref) {
    // Sq*Sk >= 65536 routes through the online-softmax flash path.
    const Case cases[] = {
        {{1, 256, 8 * 64}, {1, 256, 1 * 64}, 8, 1, 0.0f, false, false, 0, -1, {}, 0.0f, 0, true},
        {{1, 320, 4 * 32}, {1, 320, 2 * 32}, 4, 2, 0.0f, false},
        {{1, 256, 2 * 128}, {1, 512, 1 * 128}, 2, 1, 0.0f, false},
    };

    for (const auto& c : cases) {
        bool flash = false;
        const bool ok = fast_vs_ref(c, flash);
        NNOPS_EXPECT_TRUE(flash);
        NNOPS_EXPECT_TRUE(ok);
    }
}

// ============================================================
// Cache form (decoder)
// ============================================================

NNOPS_TEST(gqa_cache_prefill_matches_ref) {
    // A full prefill: the step's rows are the whole cache, so every row reads
    // the bottom-right causal prefix.
    const Case cases[] = {
        {{1, 6, 8 * 8},   {1, 6, 1 * 8},  8, 1, 0.0f, true},
        {{2, 5, 6 * 8},   {2, 5, 3 * 8},  6, 3, 0.0f, true},
        {{1, 4, 8 * 16},  {1, 4, 2 * 16}, 8, 2, 0.5f, true},
        // Explicit [B, H, S, D] query over the BNSH cache.
        {{2, 6, 5, 8},    {2, 3, 5, 8},   6, 3, 0.0f, true},
        // H_kv == H.
        {{1, 7, 4 * 8},   {1, 7, 4 * 8},  4, 4, 0.0f, true},
        {{1, 4, 2 * 192}, {1, 4, 1 * 192}, 2, 1, 0.0f, true},
    };

    for (const auto& c : cases) {
        bool flash = false;
        NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash));
    }
}

NNOPS_TEST(gqa_cache_decode_matches_ref) {
    // A single query row against a run the caller wrote earlier: the GEMV
    // route streams K and V once, and the current row is the last one.
    const Case cases[] = {
        {{1, 1, 8 * 8},    {1, 1, 1 * 8},   8, 1, 0.0f, true, false, 11, 2},
        {{1, 1, 8 * 16},   {1, 1, 4 * 16},  8, 4, 0.0f, true, false, 10, 2},
        {{1, 1, 2 * 192},  {1, 1, 1 * 192}, 2, 1, 0.0f, true, false, 6, 2},
        {{2, 4, 1, 8},     {2, 2, 1, 8},    4, 2, 0.0f, true, false, 4, 2},
        {{1, 1, 4 * 8},    {1, 1, 4 * 8},   4, 4, 0.0f, true, false, 0, 2},
        {{1, 1, 4 * 16},   {1, 1, 2 * 16},  4, 2, 0.5f, true, false, 12, 2},
        // Two kDecodeChunk blocks in one task: the online rescale.
        {{1, 1, 8 * 8},    {1, 1, 2 * 8},   8, 2, 0.0f, true, false, 2047, 2},
    };

    for (const auto& c : cases) {
        bool flash = false;
        cpu::AttentionPlan plan;
        NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash, &plan));
        NNOPS_EXPECT_TRUE(plan.use_decode);
    }
}

NNOPS_TEST(gqa_cache_seqlens_matches_ref) {
    // Each batch's run length comes from kv_seqlens: the query block sits at
    // the end of that run, so batches at different positions share one call.
    const Case cases[] = {
        {{2, 6, 4 * 8}, {2, 6, 1 * 8},  4, 1, 0.0f, true, false, 3, -1, {9, 6}},
        {{2, 5, 4 * 8}, {2, 5, 2 * 8},  4, 2, 0.0f, true, false, 3, -1, {8, 5}},
        {{2, 4, 4 * 8}, {2, 4, 2 * 8},  4, 2, 0.0f, true, false, 3, -1, {7, 4}},
        {{2, 4, 3, 8},  {2, 2, 4, 8},   4, 2, 0.0f, true, false, 2, -1, {6, 4}},
        {{2, 1, 8 * 8}, {2, 1, 1 * 8},  8, 1, 0.0f, true, false, 11, 2, {12, 6}},
    };

    for (const auto& c : cases) {
        bool flash = false;
        NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash));
        (void)flash;
    }
}

NNOPS_TEST(gqa_cache_flash_matches_ref) {
    // The flash route bounds its KV stream by the batch's run.
    const Case cases[] = {
        {{1, 256, 8 * 64}, {1, 256, 1 * 64}, 8, 1, 0.0f, true},
        {{1, 320, 4 * 32}, {1, 320, 2 * 32}, 4, 2, 0.0f, true},
        {{1, 256, 2 * 128}, {1, 256, 1 * 128}, 2, 1, 0.0f, true},
        // Per-batch runs on the flash route.
        {{2, 256, 4 * 64}, {2, 256, 2 * 64}, 4, 2, 0.0f, true, false, 44, -1, {300, 256}},
    };

    for (const auto& c : cases) {
        bool flash = false;
        const bool ok = fast_vs_ref(c, flash);
        NNOPS_EXPECT_TRUE(flash);
        NNOPS_EXPECT_TRUE(ok);
    }
}

NNOPS_TEST(gqa_cache_decode_split_matches_ref) {
    // A long decode run hands the head-batched plan fewer tasks than workers,
    // so it cuts the run into KV slices and merges the partial states.
    SimplePool pool(8);
    const Case cases[] = {
        {{1, 1, 8 * 64},   {1, 1, 2 * 64}, 8, 2, 0.0f, true, false, 2047, 2},
        {{1, 1, 16 * 32},  {1, 1, 1 * 32}, 16, 1, 0.0f, true, false, 1499, 2},
        {{1, 1, 8 * 32},   {1, 1, 2 * 32}, 8, 2, 0.0f, true, false, 1000, 2},
        // Per-batch runs with a split.
        {{2, 1, 8 * 32},   {2, 1, 2 * 32}, 8, 2, 0.0f, true, false, 999, 2, {1000, 700}},
    };

    for (const auto& c : cases) {
        bool flash = false;
        cpu::AttentionPlan plan;
        NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash, &plan, &pool.cpu));
        NNOPS_EXPECT_TRUE(plan.use_decode);
        NNOPS_EXPECT_TRUE(plan.decode_splits > 1);
    }
}

// ============================================================
// int8 KV cache
// ============================================================

NNOPS_TEST(gqa_int8_cache_matches_ref) {
    // The cache stores symmetric integers and the external scale comes back on
    // read: per tensor here, across the standard, flash and decode routes.
    const Case cases[] = {
        // Standard, prefill.
        {{1, 6, 8 * 8},    {1, 6, 1 * 8},   8, 1, 0.0f, true, false, 0, 0, {}, 0, 0, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, true},
        // Decode over a written run.
        {{1, 1, 8 * 16},   {1, 1, 4 * 16},  8, 4, 0.0f, true, false, 10, 2, {}, 0, 0, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, true},
        // Flash.
        {{1, 256, 2 * 64}, {1, 256, 1 * 64}, 2, 1, 0.0f, true, false, 0, 1, {}, 0, 0, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, true},
        // Per-batch runs.
        {{2, 4, 4 * 8},    {2, 4, 2 * 8},   4, 2, 0.0f, true, false, 2, -1, {6, 4}, 0, 0, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, true},
    };

    for (const auto& c : cases) {
        bool flash = false;
        NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash));
    }
}

NNOPS_TEST(gqa_int8_per_tensor_matches_ref) {
    // One scale for the whole cache, the other supported granularity.
    const Case cases[] = {
        {{1, 6, 8 * 8},    {1, 6, 1 * 8},  8, 1, 0.0f, true, false, 0, 0, {}, 0, 0, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, true, true},
        {{1, 1, 4 * 16},   {1, 1, 2 * 16}, 4, 2, 0.0f, true, false, 9, 2, {}, 0, 0, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, true, true},
        {{1, 256, 2 * 64}, {1, 256, 1 * 64}, 2, 1, 0.0f, true, false, 0, 1, {}, 0, 0, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, true, true},
    };

    for (const auto& c : cases) {
        bool flash = false;
        NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash));
    }
}

// ============================================================
// Dynamic-query int8 Q·Kᵀ (flash route over an int8 cache)
// ============================================================

namespace {

/// An int8-cache flash case with the dynamic query on, filled in by hand: the
/// positional Case aggregate has grown too long for the trailing fields.
Case i8_case(std::vector<int64_t> qshape, std::vector<int64_t> kshape, int64_t heads,
              int64_t kv_heads)
{
    Case c;
    c.qshape = std::move(qshape);
    c.kshape = std::move(kshape);
    c.heads = heads;
    c.kv_heads = kv_heads;
    c.causal = true;
    c.int8 = true;
    c.route = 1; // flash
    return c;
}

} // anonymous namespace

NNOPS_TEST(gqa_qk_int8_exact_matches_ref) {
    // Q snapped onto the grid the dynamic path quantizes to, so its integer
    // product is exact: the comparison keeps the fp threshold, which is what
    // makes this a correctness check of the pack, the scale picks and the score
    // dequantization rather than an accuracy check.
    const auto qk = [](std::vector<int64_t> qs, std::vector<int64_t> ks, int64_t h, int64_t kv) {
        Case c = i8_case(std::move(qs), std::move(ks), h, kv);
        c.quantize_q = true;
        c.q_on_grid = true;
        return c;
    };
    std::vector<Case> cases;
    // Per-token K scale, GQA with head batching (G = 4), the plain path.
    cases.push_back(qk({1, 512, 8 * 128}, {1, 512, 2 * 128}, 8, 2));
    // Per-tensor K scale: the per-key factor folds into the row multiplier.
    cases.push_back(qk({2, 512, 4 * 64}, {2, 512, 2 * 64}, 4, 2));
    cases.back().per_tensor = true;
    // The virtual sink key joins the denominator after the dequantized logits.
    cases.push_back(qk({1, 256, 4 * 96}, {1, 256, 2 * 96}, 4, 2));
    cases.back().head_sink = true;
    // A sliding window: the band split and the out-of-range -inf fill run on
    // dequantized scores.
    cases.push_back(qk({1, 512, 4 * 128}, {1, 512, 2 * 128}, 4, 2));
    cases.back().window = 96;
    cases.back().sink = 8;
    // Per-batch run lengths: one batch's prefix is shorter than the cache, so
    // its causal diagonal sits further left than the other's.
    cases.push_back(qk({2, 256, 4 * 64}, {2, 320, 2 * 64}, 4, 2));
    cases.back().past = 64;
    cases.back().seqlens = {384, 350};
    // A query-key width the integer pack's 4-wide k group does not divide: the
    // fp path runs (the plan says so) and still matches.
    cases.push_back(qk({1, 256, 4 * 102}, {1, 256, 2 * 102}, 4, 2));
    // A last query block three rows short of a full Br tile. The int8 M-panel
    // count is not monotonic in the row count (63 rows is 12 panels, 64 is 11),
    // so this is the shape that overruns a slot sized from the tile width.
    cases.push_back(qk({1, 319, 4 * 64}, {1, 319, 2 * 64}, 4, 2));

    for (const auto& c : cases) {
        const bool want_i8 = (c.kshape[2] / c.kv_heads) % 4 == 0;
        bool flash = false;
        cpu::AttentionPlan plan;
        NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash, &plan));
        NNOPS_EXPECT_TRUE(flash);
        NNOPS_EXPECT_TRUE(plan.flash_qk_i8 == want_i8);
    }
}

NNOPS_TEST(gqa_qk_int8_accuracy) {
    // Random Q over an int8 cache: the logits carry the dynamic quantization
    // error on purpose, so this is an accuracy bound, not an exactness one.
    Case c = i8_case({1, 1024, 8 * 128}, {1, 1024, 4 * 128}, 8, 4);
    c.quantize_q = true;
    c.q_on_grid = false;
    bool flash = false;
    cpu::AttentionPlan plan;
    float worst = 0.0f;
    NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash, &plan, nullptr, /*rel=*/5e-2f, /*abs=*/5e-3f, &worst));
    NNOPS_EXPECT_TRUE(flash);
    NNOPS_EXPECT_TRUE(plan.flash_qk_i8);
    std::printf("        int8 Q·Kᵀ worst deviation %.5f of the output's largest component\n",
                (double)worst);
    NNOPS_EXPECT_TRUE(worst <= 5e-3f);
}

NNOPS_TEST(gqa_qk_int8_off_without_the_attribute) {
    // Same shape, attribute off: the fp path, bit-identical to before this
    // feature existed. An fp cache with the attribute on is the same story.
    Case c = i8_case({1, 512, 8 * 128}, {1, 512, 2 * 128}, 8, 2);
    bool flash = false;
    cpu::AttentionPlan plan;
    NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash, &plan));
    NNOPS_EXPECT_TRUE(flash);
    NNOPS_EXPECT_TRUE(!plan.flash_qk_i8);

    Case fp = c;
    fp.int8 = false;
    fp.quantize_q = true;
    NNOPS_EXPECT_TRUE(fast_vs_ref(fp, flash, &plan));
    NNOPS_EXPECT_TRUE(!plan.flash_qk_i8);
}

NNOPS_TEST(gqa_pv_int8_col_sums) {
    // The biased-P correction an s8-only MMA (aarch64) needs sums the V tile by
    // column; the helper is arch-neutral, so pin its convention here where the
    // rest of that route can only be cross-compiled.
    const int rows = 37;
    const int cols = 23;
    std::vector<int8_t> v(static_cast<size_t>(rows * cols));
    uint32_t rng = 12345u;
    for (auto& x : v) {
        rng = rng * 1664525u + 1013904223u;
        x = static_cast<int8_t>(static_cast<int>(rng >> 24) - 128);
    }
    float sums[23];
    cpu::i8_col_sums(v.data(), cols, rows, cols, sums);
    for (int d = 0; d < cols; ++d) {
        int32_t want = 0;
        for (int t = 0; t < rows; ++t) {
            want += v[static_cast<size_t>(t * cols + d)];
        }
        NNOPS_EXPECT_TRUE(sums[d] == static_cast<float>(want));
    }
}

NNOPS_TEST(gqa_pv_int8_matches_ref) {
    // int8 P·V with Q·Kᵀ still fp, so the only error is the probability grid:
    // the V scale fold (per token), its absence (per tensor), a head-batched
    // group, the virtual sink key and a sliding window.
    const auto pv = [](std::vector<int64_t> qs, std::vector<int64_t> ks, int64_t h, int64_t kv) {
        Case c = i8_case(std::move(qs), std::move(ks), h, kv);
        c.quantize_pv = true;
        return c;
    };
    std::vector<Case> cases;
    cases.push_back(pv({1, 512, 8 * 128}, {1, 512, 2 * 128}, 8, 2));
    cases.push_back(pv({2, 384, 4 * 64}, {2, 384, 2 * 64}, 4, 2));
    cases.back().per_tensor = true;
    cases.push_back(pv({1, 256, 4 * 96}, {1, 256, 2 * 96}, 4, 2));
    cases.back().head_sink = true;
    cases.push_back(pv({1, 512, 4 * 128}, {1, 512, 2 * 128}, 4, 2));
    cases.back().window = 96;
    cases.back().sink = 8;
    cases.push_back(pv({1, 64, 4 * 32}, {1, 64, 2 * 32}, 4, 2));
    cases.back().route = -1; // short enough for the materialized route: fp P·V
    // Key tiles that are not a multiple of the vector width: the fused exp pass
    // and the pack both run their scalar tails (a 63-row and a 2-row tile).
    cases.push_back(pv({1, 319, 4 * 64}, {1, 319, 2 * 64}, 4, 2));
    cases.push_back(pv({1, 258, 4 * 64}, {1, 258, 2 * 64}, 4, 2));

    for (const auto& c : cases) {
        const bool want_pv = c.route == 1;
        bool flash = false;
        cpu::AttentionPlan plan;
        float worst = 0.0f;
        NNOPS_EXPECT_TRUE(
            fast_vs_ref(c, flash, &plan, nullptr, /*rel=*/2e-2f, /*abs=*/2e-3f, &worst));
        NNOPS_EXPECT_TRUE(plan.flash_pv_i8 == want_pv);
        NNOPS_EXPECT_TRUE(!plan.flash_qk_i8);
    }
}

NNOPS_TEST(gqa_pv_int8_accuracy) {
    // Random P over the int8 grid: the bound is the weight rounding itself
    // (±1/510 per weight), not the logits.
    Case c = i8_case({1, 1024, 8 * 128}, {1, 1024, 4 * 128}, 8, 4);
    c.quantize_pv = true;
    bool flash = false;
    cpu::AttentionPlan plan;
    float worst = 0.0f;
    NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash, &plan, nullptr, /*rel=*/5e-2f, /*abs=*/5e-3f, &worst));
    NNOPS_EXPECT_TRUE(flash);
    NNOPS_EXPECT_TRUE(plan.flash_pv_i8);
    std::printf("        int8 P·V worst deviation %.5f of the output's largest component\n",
                (double)worst);
    NNOPS_EXPECT_TRUE(worst <= 1e-2f);
}

NNOPS_TEST(gqa_qk_pv_int8_accuracy) {
    // Both products integer: the whole attention block on the 8-bit grid, the
    // configuration the papers report end-to-end.
    Case c = i8_case({1, 1024, 8 * 128}, {1, 1024, 4 * 128}, 8, 4);
    c.quantize_q = true;
    c.quantize_pv = true;
    bool flash = false;
    cpu::AttentionPlan plan;
    float worst = 0.0f;
    NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash, &plan, nullptr, /*rel=*/5e-2f, /*abs=*/5e-3f, &worst));
    NNOPS_EXPECT_TRUE(flash);
    NNOPS_EXPECT_TRUE(plan.flash_qk_i8);
    NNOPS_EXPECT_TRUE(plan.flash_pv_i8);
    std::printf("        int8 Q·Kᵀ + P·V worst deviation %.5f\n", (double)worst);
    NNOPS_EXPECT_TRUE(worst <= 1e-2f);
}

NNOPS_TEST(gqa_pv_int8_off_without_the_attribute) {
    // An fp cache with the attribute on is the same story as the fp route.
    Case c = i8_case({1, 512, 8 * 128}, {1, 512, 2 * 128}, 8, 2);
    bool flash = false;
    cpu::AttentionPlan plan;
    NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash, &plan));
    NNOPS_EXPECT_TRUE(!plan.flash_pv_i8);

    Case fp = c;
    fp.int8 = false;
    fp.quantize_pv = true;
    NNOPS_EXPECT_TRUE(fast_vs_ref(fp, flash, &plan));
    NNOPS_EXPECT_TRUE(!plan.flash_pv_i8);
}

// ============================================================
// Logit softcap and sliding window (cache form)
// ============================================================

NNOPS_TEST(gqa_softcap_matches_ref) {
    const Case cases[] = {
        // Standard route.
        {{1, 6, 4 * 8},   {1, 6, 2 * 8},   4, 2, 0.0f, true, false, 0, 0, {}, 2.0f},
        // Flash route.
        {{1, 256, 2 * 64}, {1, 256, 1 * 64}, 2, 1, 0.0f, true, false, 0, 1, {}, 1.5f},
        // Decode: the scale folds into the cap pass.
        {{2, 1, 8 * 8},   {2, 1, 2 * 8},   8, 2, 0.0f, true, false, 299, 2, {}, 3.0f},
        // A run that starts before the step's block.
        {{1, 4, 4 * 16},  {1, 4, 2 * 16},  4, 2, 0.0f, true, false, 61, -1, {}, 2.0f},
    };

    for (const auto& c : cases) {
        bool flash = false;
        NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash));
    }
}

NNOPS_TEST(gqa_window_matches_ref) {
    // Row i's valid range is [pos_i - window + 1, pos_i]: the window raises the
    // lower bound instead of lowering the upper one.
    const Case cases[] = {
        {{1, 8, 4 * 8},    {1, 8, 2 * 8},    4, 2, 0.0f, true, false, 0, 0, {}, 0.0f, 3},
        {{1, 5, 4 * 8},    {1, 5, 2 * 8},    4, 2, 0.0f, true, false, 0, 0, {}, 0.0f, 64},
        {{1, 1, 8 * 8},    {1, 1, 1 * 8},    8, 1, 0.0f, true, false, 499, 2, {}, 0.0f, 16},
        {{1, 4, 4 * 16},   {1, 4, 2 * 16},   4, 2, 0.0f, true, false, 61, -1, {}, 0.0f, 8},
        {{1, 256, 2 * 64}, {1, 256, 1 * 64}, 2, 1, 0.0f, true, false, 0, 1, {}, 0.0f, 100},
        {{2, 6, 4 * 8},    {2, 6, 1 * 8},    4, 1, 0.0f, true, false, 3, 0, {9, 6}, 0.0f, 3},
        {{1, 8, 4 * 8},    {1, 8, 2 * 8},    4, 2, 0.0f, true, false, 0, 0, {}, 2.0f, 5},
    };

    for (const auto& c : cases) {
        bool flash = false;
        NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash));
    }
}

NNOPS_TEST(gqa_window_sink_matches_ref) {
    // Streaming sinks: the first `sink` cache rows stay visible outside the
    // sliding window, on every route (Gemma-3-style local layers keep 4).
    const Case cases[] = {
        // Standard: 8 query rows over an 8-row run, window 3, sinks 4.
        {{1, 8, 4 * 8}, {1, 8, 2 * 8}, 4, 2, 0.0f, true, false, 0, 0, {}, 0.0f, 3, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, false, false, 4},
        // Flash over a long cache.
        {{1, 256, 2 * 64}, {1, 256, 1 * 64}, 2, 1, 0.0f, true, false, 200, 1, {}, 0.0f, 64,
         false, EpilogueActivateType::None, AttentionHeadLayout::Auto, false, false, 4},
        // Decode over a long cache.
        {{1, 1, 8 * 8}, {1, 1, 2 * 8}, 8, 2, 0.0f, true, false, 500, 2, {}, 0.0f, 16, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, false, false, 4},
        // Per-batch run lengths.
        {{2, 6, 4 * 8}, {2, 6, 1 * 8}, 4, 1, 0.0f, true, false, 3, 0, {9, 7}, 0.0f, 4, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, false, false, 4},
        // Sinks wider than the window.
        {{1, 6, 4 * 8}, {1, 6, 2 * 8}, 4, 2, 0.0f, true, false, 2, -1, {}, 0.0f, 2, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, false, false, 5},
        // Sinks + softcap.
        {{1, 6, 4 * 8}, {1, 6, 2 * 8}, 4, 2, 0.0f, true, false, 3, 0, {}, 2.0f, 3, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, false, false, 4},
    };

    for (const auto& c : cases) {
        bool flash = false;
        NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash));
    }
}

NNOPS_TEST(gqa_position_ids_matches_ref) {
    // Per-batch first-row positions, the same int64 [B] input RoPE takes: the
    // derived bottom-right value, a block that starts elsewhere (its causal
    // limit clamps to the run), and a visible prefix shorter than the chunk.
    const Case cases[] = {
        // Equal to kv_seqlens - Sq: identical to the derived path.
        {{2, 4, 4 * 8}, {2, 4, 2 * 8}, 4, 2, 0.0f, true, false, 4, 0, {}, 0.0f, 0, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, false, false, 0, {4, 4}},
        // The block sits one position later than the cache tail.
        {{2, 4, 4 * 8}, {2, 4, 2 * 8}, 4, 2, 0.0f, true, false, 4, 0, {}, 0.0f, 0, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, false, false, 0, {5, 4}},
        // Visible prefix shorter than the query block: the draft rows are in
        // the cache, only the committed prefix is visible.
        {{2, 4, 4 * 8}, {2, 4, 2 * 8}, 4, 2, 0.0f, true, false, 4, 0, {6, 4}, 0.0f, 0, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, false, false, 0, {4, 2}},
        // Decode, per batch: the first row is the cache tail for batch 0 and
        // one behind it for batch 1.
        {{2, 1, 8 * 8}, {2, 1, 2 * 8}, 8, 2, 0.0f, true, false, 6, 2, {}, 0.0f, 0, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, false, false, 0, {6, 5}},
        // Window measured from the position, not from the cache row.
        {{1, 8, 4 * 8}, {1, 8, 2 * 8}, 4, 2, 0.0f, true, false, 0, -1, {}, 0.0f, 3, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, false, false, 0, {2}},
        // Softcap rides the same positions.
        {{1, 6, 4 * 8}, {1, 6, 2 * 8}, 4, 2, 0.0f, true, false, 2, 0, {}, 2.0f, 3, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, false, false, 0, {4}},
    };

    for (const auto& c : cases) {
        bool flash = false;
        NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash));
    }
}

// ============================================================
// f16
// ============================================================

NNOPS_TEST(gqa_f16_matches_ref) {
    const Case cases[] = {
        // Explicit standard, explicit flash.
        {{1, 6, 8 * 8},    {1, 6, 1 * 8},  8, 1, 0.0f, false},
        {{1, 256, 8 * 64}, {1, 256, 1 * 64}, 8, 1, 0.0f, false},
        // Cache standard, cache flash, cache decode.
        {{2, 5, 6 * 16},   {2, 5, 3 * 16}, 6, 3, 0.0f, true},
        {{1, 256, 8 * 64}, {1, 256, 1 * 64}, 8, 1, 0.0f, true},
        {{1, 1, 4 * 16},   {1, 1, 2 * 16}, 4, 2, 0.0f, true, false, 9, 2},
        // f16 query over an int8 cache.
        {{1, 6, 4 * 8},    {1, 6, 2 * 8},  4, 2, 0.0f, true, false, 0, 0, {}, 0, 0, false,
         EpilogueActivateType::None, AttentionHeadLayout::Auto, true},
    };

    const float tol = test::kF16AccumTol;
    for (const auto& c : cases) {
        Built b = build(c, 300);
        NNOPS_EXPECT_TRUE(b.ok);

        const auto out_descs = attention_desc(b.descs);
        const int64_t n = out_descs[0].numel();

        std::vector<float> ref_buf(static_cast<size_t>(n));
        auto ref_out = test::make_channel_first(out_descs[0], ref_buf.data());
        nnops::backend::cpu::reference::attention_ref(b.attrs.causal, b.attrs, ref_out, b.ins, {});

        // Convert every f32 activation and metadata view to f16 by hand: the
        // cache keeps its dtype, the query/output/mask move to half.
        std::vector<std::vector<cpu::half>> half_bufs;
        std::vector<TensorView> ins16 = b.ins;
        for (size_t i = 0; i < b.ins.size(); ++i) {
            const TensorView& t = b.ins[i];
            if (t.is_empty() || t.data_type() != DataType::f32 ||
                (c.causal && (i == 5 || i == 6))) {
                continue;
            }
            const int64_t elems = t.numel();
            std::vector<cpu::half> h(static_cast<size_t>(elems));
            const float* src = t.ptr<float>();
            for (int64_t e = 0; e < elems; ++e) {
                h[static_cast<size_t>(e)] = cpu::float_to_half(src[e]);
            }
            half_bufs.push_back(std::move(h));
            ins16[i] = TensorView(t.shape_span(), DataType::f16, half_bufs.back().data(),
                                  t.layout());
        }
        std::vector<TensorDesc> descs16;
        for (const auto& t : ins16) { descs16.push_back(t.desc()); }
        const auto out16_desc = attention_desc(descs16);

        std::vector<cpu::half> got_buf(static_cast<size_t>(n));
        auto got = test::make_channel_first(out16_desc[0], got_buf.data());
        NNOPS_EXPECT_TRUE(attention_run(b.attrs.causal, b.attrs, got, ins16) == Status::ok);

        const auto got_f32 = test::f16_to_f32(got_buf);
        float worst = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            worst = std::max(worst, std::abs(got_f32[static_cast<size_t>(i)] -
                                             ref_buf[static_cast<size_t>(i)]));
        }
        if (worst > tol) {
            std::printf("        f16 deviation %f > tol %f\n", (double)worst, (double)tol);
        }
        NNOPS_EXPECT_TRUE(worst <= tol);
    }
}

// ============================================================
// Packed varlen (cu_seqlens), explicit form
// ============================================================

namespace {

/// One packed varlen call over [1, total, W] tensors, each segment run as its
/// own [1, len, W] problem.
struct VarlenCase {
    std::vector<int32_t> cu_q;
    std::vector<int32_t> cu_k;
    int64_t heads = 4;
    int64_t kv_heads = 2;
    int64_t dim = 8;
    int route = -1;        // per segment; -1 unchecked
    float softcap = 0.0f;
    int64_t window = 0;
    EpilogueActivateType gate = EpilogueActivateType::None;
};

bool varlen_vs_ref(const VarlenCase& c)
{
    const int64_t total_q = c.cu_q.back();
    const int64_t total_k = c.cu_k.back();
    auto [q_vec, q] = test::make_random_tensor({1, total_q, c.heads * c.dim},
                                               -1.0f, 1.0f, 700);
    auto [k_vec, k] = test::make_random_tensor({1, total_k, c.kv_heads * c.dim},
                                               -1.0f, 1.0f, 701);
    auto [v_vec, v] = test::make_random_tensor({1, total_k, c.kv_heads * c.dim},
                                               -1.0f, 1.0f, 702);
    (void)q_vec; (void)k_vec; (void)v_vec;

    std::vector<int32_t> qo(c.cu_q), ko(c.cu_k);
    const int64_t nseg[1] = {static_cast<int64_t>(qo.size())};
    TensorView cu_q_view(nseg, DataType::s32, qo.data());
    TensorView cu_k_view(nseg, DataType::s32, ko.data());

    TestAttrs attrs;
    attrs.num_heads = c.heads;
    attrs.kv_num_heads = c.kv_heads;
    attrs.causal = false;
    attrs.softcap = c.softcap;
    attrs.local_window_size = c.window > 0 ? c.window : -1;
    attrs.output_gate = c.gate;


    std::vector<TensorView> ins(9, TensorView{});
    ins[0] = q;
    ins[1] = k;
    ins[2] = v;
    ins[6] = cu_q_view;
    ins[7] = cu_k_view;
    std::vector<float> g_vec;
    if (c.gate != EpilogueActivateType::None) {
        auto [gv, gt] = test::make_random_tensor(
            {1, total_q, c.heads * c.dim}, -3.0f, 3.0f, 703);
        g_vec = std::move(gv);
        ins[8] = gt;
    }
    std::vector<TensorDesc> descs;
    descs.reserve(ins.size());
    for (const auto& t : ins) { descs.push_back(t.desc()); }

    const TensorDesc out_desc = td({1, total_q, c.heads * c.dim});
    const TensorDesc out_descs[] = {out_desc};
    if (attention_contract_validate(attrs.causal, attrs, descs, out_descs) != Status::ok) {
        std::printf("        varlen validate rejected the call\n");
        return false;
    }

    // Every segment must take the route the case asked for.
    if (c.route >= 0) {
        for (size_t s = 0; s + 1 < qo.size(); ++s) {
            const int64_t lq = qo[s + 1] - qo[s];
            if (lq == 0) { continue; }
            const int64_t lk = ko[s + 1] - ko[s];
            cpu::AttentionConfig pcfg;
            pcfg.num_heads = c.heads;
            pcfg.num_kv_heads = c.kv_heads;
            pcfg.softcap = c.softcap;
            pcfg.window = c.window;
            const TensorDesc sd[] = {td({1, lq, c.heads * c.dim}),
                                     td({1, lk, c.kv_heads * c.dim}),
                                     td({1, lk, c.kv_heads * c.dim})};
            const TensorDesc so[] = {td({1, lq, c.heads * c.dim})};
            const cpu::AttentionPlan plan = cpu::get_attention_plan(pcfg, sd, so, 1, false);
            const int got = plan.use_decode ? 2 : (plan.use_flash ? 1 : 0);
            if (got != c.route) {
                std::printf("        segment %zu route mismatch: want %d, got %d\n",
                            s, c.route, got);
                return false;
            }
        }
    }

    const int64_t n = out_desc.numel();
    std::vector<float> fast_buf(static_cast<size_t>(n));
    auto fast_out = test::make_channel_first(out_desc, fast_buf.data());
    ComputeContext ctx;
    if (attention_run(attrs.causal, attrs, fast_out, ins, ctx) != Status::ok) {
        std::printf("        varlen compute failed\n");
        return false;
    }

    std::vector<float> ref_buf(static_cast<size_t>(n));
    auto ref_out = test::make_channel_first(out_desc, ref_buf.data());
    nnops::backend::cpu::reference::attention_ref(attrs.causal, attrs, ref_out, ins, {});

    for (int64_t i = 0; i < n; ++i) {
        const float diff = std::abs(fast_buf[static_cast<size_t>(i)] -
                                    ref_buf[static_cast<size_t>(i)]);
        const float thr = 1e-4f + 1e-3f * std::max(std::abs(fast_buf[static_cast<size_t>(i)]),
                                                   std::abs(ref_buf[static_cast<size_t>(i)]));
        if (diff > thr) {
            std::printf("        varlen mismatch at %lld: fast %.6f vs ref %.6f\n",
                        (long long)i, (double)fast_buf[static_cast<size_t>(i)],
                        (double)ref_buf[static_cast<size_t>(i)]);
            return false;
        }
    }
    return true;
}

} // anonymous namespace

NNOPS_TEST(gqa_varlen_matches_ref) {
    // Packed segments are independent documents: no query reads a key from a
    // neighbouring segment.
    const VarlenCase cases[] = {
        {{0, 5, 6, 10}, {0, 6, 7, 15}, 4, 2, 8, -1},
        {{0, 4, 9},     {0, 4, 12},    4, 1, 16, 0},
        {{0, 0, 3},     {0, 4, 7},     4, 2, 8, 0},
        {{0, 256, 512}, {0, 300, 600}, 4, 2, 64, 1},
        {{0, 1, 2},     {0, 300, 500}, 8, 1, 8, 2},
        {{0, 6, 9},     {0, 6, 12},    4, 2, 8, 0, 2.0f, 3},
        {{0, 3, 7},     {0, 3, 9},     2, 1, 24, 0},
        {{0, 5, 6, 10}, {0, 6, 7, 15}, 4, 2, 8, -1, 0.0f, 0,
         EpilogueActivateType::Sigmoid},
    };

    for (const auto& c : cases) {
        NNOPS_EXPECT_TRUE(varlen_vs_ref(c));
    }
}

NNOPS_TEST(gqa_varlen_validation) {
    TestAttrs attrs;
    attrs.num_heads = 4;
    attrs.kv_num_heads = 2;
    attrs.causal = false;

    const TensorDesc q = td({1, 10, 4 * 8});
    const TensorDesc k = td({1, 15, 2 * 8});
    const TensorDesc v = td({1, 15, 2 * 8});
    const TensorDesc out = td({1, 10, 4 * 8});
    TensorDesc cu;
    cu.rank = 1;
    cu.dims = {4};
    cu.dtype = DataType::s32;

    const TensorDesc outs[] = {out};
    const auto packed = [&](const TensorDesc& qq, const TensorDesc& kk, const TensorDesc& vv) {
        SlotDescs s;
        s.put(0, qq).put(1, kk).put(2, vv).put(6, cu).put(7, cu);
        return s.d;
    };
    NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, packed(q, k, v), outs) == Status::ok);
    {
        SlotDescs s;
        s.put(0, q).put(1, k).put(2, v).put(6, cu);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::invalid_argument);
    }
    {
        TensorDesc cu_k = cu;
        cu_k.dims = {3};
        SlotDescs s;
        s.put(0, q).put(1, k).put(2, v).put(6, cu).put(7, cu_k);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::invalid_argument);
    }
    {
        TensorDesc one = cu;
        one.dims = {1};
        SlotDescs s;
        s.put(0, q).put(1, k).put(2, v).put(6, one).put(7, one);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::invalid_argument);
    }
    {
        TensorDesc wrong_dtype = cu;
        wrong_dtype.dtype = DataType::f32;
        SlotDescs s;
        s.put(0, q).put(1, k).put(2, v).put(6, wrong_dtype).put(7, cu);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::invalid_argument);
    }
    {
        // A shared bias does not apply across documents.
        SlotDescs s;
        s.put(0, q).put(1, k).put(2, v).put(3, td({10, 15})).put(6, cu).put(7, cu);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::invalid_argument);
    }
    {
        // A packed batch is merged only.
        const TensorDesc q4 = td({1, 4, 10, 8});
        const TensorDesc k4 = td({1, 2, 15, 8});
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, packed(q4, k4, k4), outs) ==
                          Status::invalid_argument);
    }
}

// ============================================================
// Output gate (Qwen3-Next / 3.5 / 4)
// ============================================================

NNOPS_TEST(gqa_output_gate_hand) {
    // The gate is one pass over the finished output, so the gated call is
    // exactly plain * act(gate) element for element.
    const std::vector<int64_t> qshape = {2, 3, 2 * 8};
    const std::vector<int64_t> kshape = {2, 5, 1 * 8};

    Case plain_case;
    plain_case.qshape = qshape;
    plain_case.kshape = kshape;
    plain_case.heads = 2;
    plain_case.kv_heads = 1;
    plain_case.causal = false;
    Built plain_b = build(plain_case, 200);
    NNOPS_EXPECT_TRUE(plain_b.ok);

    Case gate_case = plain_case;
    gate_case.gate = EpilogueActivateType::Sigmoid;
    Built gate_b = build(gate_case, 200);
    NNOPS_EXPECT_TRUE(gate_b.ok);

    const auto out_descs = attention_desc(plain_b.descs);
    const int64_t n = out_descs[0].numel();
    std::vector<float> plain(static_cast<size_t>(n));
    auto plain_out = test::make_channel_first(out_descs[0], plain.data());
    NNOPS_EXPECT_TRUE(attention_run(plain_b.attrs.causal, plain_b.attrs, plain_out, plain_b.ins) == Status::ok);

    std::vector<float> got(static_cast<size_t>(n));
    auto got_out = test::make_channel_first(out_descs[0], got.data());
    NNOPS_EXPECT_TRUE(attention_run(gate_b.attrs.causal, gate_b.attrs, got_out, gate_b.ins) == Status::ok);

    const float* gate = gate_b.ins[8].ptr<float>();
    for (int64_t i = 0; i < n; ++i) {
        const float want = plain[static_cast<size_t>(i)] / (1.0f + std::exp(-gate[i]));
        NNOPS_EXPECT_NEAR(got[static_cast<size_t>(i)], want, 1e-5f);
    }
}

NNOPS_TEST(gqa_output_gate_matches_ref) {
    const EpilogueActivateType acts[] = {
        EpilogueActivateType::Sigmoid,
        EpilogueActivateType::Silu,
        EpilogueActivateType::Gelu,
        EpilogueActivateType::Tanh,
        EpilogueActivateType::Relu,
    };
    for (const auto act : acts) {
        Case e = {};
        e.qshape = {2, 4, 4 * 8};
        e.kshape = {2, 7, 2 * 8};
        e.heads = 4;
        e.kv_heads = 2;
        e.causal = false;
        e.gate = act;
        bool flash = false;
        NNOPS_EXPECT_TRUE(fast_vs_ref(e, flash));

        Case k = {};
        k.qshape = {1, 4, 4 * 8};
        k.kshape = {1, 4, 2 * 8};
        k.heads = 4;
        k.kv_heads = 2;
        k.causal = true;
        k.gate = act;
        NNOPS_EXPECT_TRUE(fast_vs_ref(k, flash));

        Case d = {};
        d.qshape = {1, 1, 4 * 8};
        d.kshape = {1, 1, 2 * 8};
        d.heads = 4;
        d.kv_heads = 2;
        d.causal = true;
        d.past = 11;
        d.gate = act;
        NNOPS_EXPECT_TRUE(fast_vs_ref(d, flash));

        Case f = {};
        f.qshape = {1, 256, 2 * 64};
        f.kshape = {1, 256, 1 * 64};
        f.heads = 2;
        f.kv_heads = 1;
        f.causal = true;
        f.gate = act;
        NNOPS_EXPECT_TRUE(fast_vs_ref(f, flash));
    }
}

NNOPS_TEST(gqa_output_gate_validation) {
    // The gate is the trailing slot, present exactly when the attribute names
    // an activation, and shaped like Q (the output).
    TestAttrs attrs;
    attrs.num_heads = 4;
    attrs.kv_num_heads = 2;
    attrs.causal = false;
    attrs.output_gate = EpilogueActivateType::Sigmoid;

    const TensorDesc q = td({1, 5, 4 * 8});
    const TensorDesc k = td({1, 9, 2 * 8});
    const TensorDesc out = td({1, 5, 4 * 8});
    const TensorDesc outs[] = {out};
    const auto with_gate = [&](const TensorDesc& g) {
        SlotDescs s;
        s.put(0, q).put(1, k).put(2, k).put(8, g);
        return s.d;
    };
    NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, with_gate(q), outs) == Status::ok);
    {
        const TensorDesc ins[] = {q, k, k};
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, ins, outs) == Status::invalid_argument);
    }
    NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, with_gate(td({1, 5, 4 * 7})), outs) ==
                      Status::invalid_argument);
    {
        TensorDesc g = q;
        g.dtype = DataType::f16;
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, with_gate(g), outs) == Status::invalid_argument);
    }
    {
        TestAttrs plain;
        plain.num_heads = 4;
        plain.kv_num_heads = 2;
        plain.causal = false;
        NNOPS_EXPECT_TRUE(attention_contract_validate(plain.causal, plain, with_gate(q), outs) ==
                          Status::invalid_argument);
    }
    {
        TestAttrs bad = attrs;
        bad.output_gate = EpilogueActivateType::LeakyRelu;
        NNOPS_EXPECT_TRUE(attention_contract_validate(bad.causal, bad, with_gate(q), outs) == Status::unsupported);
    }
}

// ============================================================
// Layouts, broadcast bias and the slot contract
// ============================================================

NNOPS_TEST(gqa_bshd_matches_ref) {
    // rank-4 [B, S, H, D] Q/K/V in the explicit form, and a BSHD query over
    // the BNSH cache in the cache form.
    Case e = {};
    e.qshape = {2, 3, 4, 8};
    e.kshape = {2, 5, 2, 8};
    e.heads = 4;
    e.kv_heads = 2;
    e.causal = false;
    e.layout = AttentionHeadLayout::BSHD;
    {
        bool flash = false;
        NNOPS_EXPECT_TRUE(fast_vs_ref(e, flash));
    }

    Case k = {};
    k.qshape = {2, 3, 4, 8};
    k.kshape = {2, 5, 2, 8};
    k.heads = 4;
    k.kv_heads = 2;
    k.causal = true;
    k.layout = AttentionHeadLayout::BSHD;
    {
        bool flash = false;
        NNOPS_EXPECT_TRUE(fast_vs_ref(k, flash));
    }
}

NNOPS_TEST(gqa_bias_broadcast_matches_ref) {
    // attention_bias admits a batch or head extent of 1, exactly as
    // onnxruntime's shape inference declares it.
    const int64_t B = 2, H = 4, Hkv = 2, Sq = 3, Sk = 5, D = 8;

    TestAttrs attrs;
    attrs.num_heads = H;
    attrs.kv_num_heads = Hkv;
    attrs.causal = false;

    const std::vector<std::vector<int64_t>> shapes = {
        {1, H, Sq, Sk}, {B, 1, Sq, Sk}, {1, 1, Sq, Sk}, {B, H, Sq, Sk}, {Sq, Sk}};
    for (const auto& ms : shapes) {
        auto [qv, q] = test::make_random_tensor({B, Sq, H * D}, -1.0f, 1.0f, 320);
        auto [kv, k] = test::make_random_tensor({B, Sk, Hkv * D}, -1.0f, 1.0f, 321);
        auto [vv, v] = test::make_random_tensor({B, Sk, Hkv * D}, -1.0f, 1.0f, 322);
        auto [mv, m] = test::make_random_tensor(ms, -2.0f, 2.0f, 323);

        std::vector<TensorView> ins(9, TensorView{});
        ins[0] = q;
        ins[1] = k;
        ins[2] = v;
        ins[3] = m;
        std::vector<TensorDesc> descs;
        for (const auto& t : ins) { descs.push_back(t.desc()); }
        const auto out_descs = attention_desc(descs);
        std::vector<float> got(static_cast<size_t>(out_descs[0].numel()));
        auto got_out = test::make_channel_first(out_descs[0], got.data());
        ComputeContext ctx;
        NNOPS_EXPECT_TRUE(attention_run(attrs.causal, attrs, got_out, ins, ctx) == Status::ok);

        std::vector<float> want(got.size());
        auto want_out = test::make_channel_first(out_descs[0], want.data());
        nnops::backend::cpu::reference::attention_ref(attrs.causal, attrs, want_out, ins, {});
        for (size_t i = 0; i < got.size(); ++i) { NNOPS_EXPECT_NEAR(got[i], want[i], 1e-4f); }
    }
}

NNOPS_TEST(gqa_key_padding_mask_matches_ref) {
    // The int32 keep-mask forms: one row per batch, one per query row, and the
    // rank-1 length vector.
    const int64_t B = 2, H = 4, Hkv = 2, Sq = 3, Sk = 6, D = 8;

    TestAttrs attrs;
    attrs.num_heads = H;
    attrs.kv_num_heads = Hkv;
    attrs.causal = false;

    for (int form = 0; form < 3; ++form) {
        auto [qv, q] = test::make_random_tensor({B, Sq, H * D}, -1.0f, 1.0f, 330);
        auto [kv, k] = test::make_random_tensor({B, Sk, Hkv * D}, -1.0f, 1.0f, 331);
        auto [vv, v] = test::make_random_tensor({B, Sk, Hkv * D}, -1.0f, 1.0f, 332);
        (void)qv; (void)kv; (void)vv;

        std::vector<int32_t> mask;
        std::vector<int64_t> shape;
        if (form == 0) {
            shape = {B, Sk};
            mask.assign(static_cast<size_t>(B * Sk), 1);
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t j = 0; j < Sk; ++j) {
                    mask[static_cast<size_t>(b * Sk + j)] = (j + b) % 3 == 0 ? 0 : 1;
                }
            }
        } else if (form == 1) {
            shape = {B, Sq, Sk};
            mask.assign(static_cast<size_t>(B * Sq * Sk), 1);
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t i = 0; i < Sq; ++i) {
                    for (int64_t j = 0; j < Sk; ++j) {
                        mask[static_cast<size_t>((b * Sq + i) * Sk + j)] =
                            (j > i + b) ? 0 : 1;
                    }
                }
            }
        } else {
            shape = {B};
            mask = {6, 4};
        }
        TensorView mv(std::span<const int64_t>(shape), DataType::s32, mask.data());

        std::vector<TensorView> ins(9, TensorView{});
        ins[0] = q;
        ins[1] = k;
        ins[2] = v;
        ins[4] = mv;
        std::vector<TensorDesc> descs;
        for (const auto& t : ins) { descs.push_back(t.desc()); }
        const auto out_descs = attention_desc(descs);
        std::vector<float> got(static_cast<size_t>(out_descs[0].numel()));
        auto got_out = test::make_channel_first(out_descs[0], got.data());
        ComputeContext ctx;
        NNOPS_EXPECT_TRUE(attention_run(attrs.causal, attrs, got_out, ins, ctx) == Status::ok);

        std::vector<float> want(got.size());
        auto want_out = test::make_channel_first(out_descs[0], want.data());
        nnops::backend::cpu::reference::attention_ref(attrs.causal, attrs, want_out, ins, {});
        for (size_t i = 0; i < got.size(); ++i) { NNOPS_EXPECT_NEAR(got[i], want[i], 1e-4f); }
    }
}

NNOPS_TEST(gqa_slot_contract) {
    TestAttrs attrs;
    attrs.num_heads = 4;
    attrs.kv_num_heads = 2;
    attrs.causal = false;

    const TensorDesc q = td({2, 3, 4 * 8});
    const TensorDesc k = td({2, 5, 2 * 8});
    const TensorDesc out = td({2, 3, 4 * 8});
    const TensorDesc outs[] = {out};
    {
        SlotDescs s;
        s.put(0, q).put(1, k).put(2, k).put(3, td({3, 3}));   // bias of the wrong shape
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::invalid_argument);
    }
    {
        SlotDescs s;
        s.put(0, q).put(1, k).put(2, k);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::ok);
    }
    {
        // A rank-1 key_padding_mask is one length per batch.
        TensorDesc sl;
        sl.rank = 1;
        sl.dims = {3};
        sl.dtype = DataType::s32;
        SlotDescs s;
        s.put(0, q).put(1, k).put(2, k).put(4, sl);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::invalid_argument);
    }
}

NNOPS_TEST(gqa_cache_validation) {
    TestAttrs attrs;
    attrs.num_heads = 4;
    attrs.kv_num_heads = 2;
    attrs.causal = true;

    const TensorDesc q = td({2, 2, 4 * 8});
    const TensorDesc ck = td({2, 2, 6, 8});
    const TensorDesc out = td({2, 2, 4 * 8});
    const TensorDesc outs[] = {out};
    TensorDesc sl;
    sl.rank = 1;
    sl.dims = {2};
    sl.dtype = DataType::s32;
    TensorDesc one;
    one.rank = 1;
    one.dims = {1};
    one.dtype = DataType::f32;

    const auto base = [&](SlotDescs& s) { s.put(0, q).put(1, ck).put(2, ck); };
    {
        SlotDescs s;
        base(s);
        s.put(3, sl);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::ok);
    }
    {
        // A cache the query cannot fit in.
        SlotDescs s;
        s.put(0, td({2, 7, 4 * 8})).put(1, ck).put(2, ck);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::invalid_argument);
    }
    {
        // The caches must be a matching pair of rank-4 BNSH tensors.
        SlotDescs s;
        s.put(0, q).put(1, td({2, 6, 2, 8})).put(2, ck);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::invalid_argument);
    }
    {
        // the seqlens vector is int32 [B].
        TensorDesc bad = sl;
        bad.dtype = DataType::f32;
        SlotDescs s;
        base(s);
        s.put(3, bad);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::invalid_argument);
    }
    {
        // An int8 cache without scales is incomplete.
        TensorDesc c8 = ck;
        c8.dtype = DataType::s8;
        SlotDescs s;
        s.put(0, q).put(1, c8).put(2, c8);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::invalid_argument);
    }
    {
        // ... and the scales must be f32, one value or [B, H_kv, Skv].
        TensorDesc c8 = ck;
        c8.dtype = DataType::s8;
        SlotDescs s;
        s.put(0, q).put(1, c8).put(2, c8).put(5, one).put(6, one);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::ok);
        // Per token: [B, H_kv, Skv].
        SlotDescs t;
        t.put(0, q).put(1, c8).put(2, c8).put(5, td({2, 2, 6})).put(6, one);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, t.d, outs) == Status::ok);
        SlotDescs u;
        u.put(0, q).put(1, c8).put(2, c8).put(5, td({2, 2, 5})).put(6, one);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, u.d, outs) == Status::invalid_argument);
        SlotDescs w;
        w.put(0, q).put(1, c8).put(2, c8).put(5, td({3})).put(6, one);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, w.d, outs) == Status::invalid_argument);
        // An fp cache carries no scales.
        SlotDescs v;
        base(v);
        v.put(5, one).put(6, one);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, v.d, outs) == Status::invalid_argument);
    }
    {
        // position_ids is int64 [B].
        TensorDesc pos;
        pos.rank = 1;
        pos.dims = {2};
        pos.dtype = DataType::s64;
        SlotDescs s;
        base(s);
        s.put(4, pos);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::ok);
        TensorDesc bad = pos;
        bad.dtype = DataType::s32;
        SlotDescs t;
        base(t);
        t.put(4, bad);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, t.d, outs) == Status::invalid_argument);
        TensorDesc shortv = pos;
        shortv.dims = {3};
        SlotDescs u;
        base(u);
        u.put(4, shortv);
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, u.d, outs) == Status::invalid_argument);
    }
    {
        // The cache form has no mask input.
        SlotDescs s;
        base(s);
        s.put(3, td({2, 8}));
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::invalid_argument);
    }
    {
        // head_sink sits after the scales.
        SlotDescs s;
        base(s);
        s.put(7, td({4}));
        NNOPS_EXPECT_TRUE(attention_contract_validate(attrs.causal, attrs, s.d, outs) == Status::ok);
    }
}

// ============================================================
// H_kv == H is ordinary MHA: the degenerate spellings must agree
// ============================================================

NNOPS_TEST(gqa_degenerate_kv_zero_equals_h) {
    auto [q_vec, q] = test::make_random_tensor({1, 6, 4 * 8}, -1.0f, 1.0f, 200);
    auto [k_vec, k] = test::make_random_tensor({1, 6, 4 * 8}, -1.0f, 1.0f, 201);
    auto [v_vec, v] = test::make_random_tensor({1, 6, 4 * 8}, -1.0f, 1.0f, 202);

    // kv_num_heads = 0 means H (the MHA spelling).
    TestAttrs mha_attrs;
    mha_attrs.num_heads = 4;
    mha_attrs.causal = false;

    TestAttrs gqa_attrs;
    gqa_attrs.num_heads = 4;
    gqa_attrs.kv_num_heads = 4;
    gqa_attrs.causal = false;

    const TensorDesc descs[] = {q.desc(), k.desc(), v.desc()};
    const TensorView ins[] = {q, k, v};


    auto mha_desc = attention_desc(descs)[0];
    auto gqa_desc = attention_desc(descs)[0];
    NNOPS_EXPECT_EQ(mha_desc.dims[2], gqa_desc.dims[2]);

    std::vector<float> a_buf(static_cast<size_t>(mha_desc.numel()));
    std::vector<float> b_buf(static_cast<size_t>(gqa_desc.numel()));
    auto a = test::make_channel_first(mha_desc, a_buf.data());
    auto b = test::make_channel_first(gqa_desc, b_buf.data());

    attention_run(mha_attrs.causal, mha_attrs, a, ins);
    attention_run(gqa_attrs.causal, gqa_attrs, b, ins);

    NNOPS_EXPECT_TRUE(test::allclose(a, b, 1e-6f, 1e-6f));
}

// ============================================================
// Flash head batching and KV splitting (the automatic plan rules)
// ============================================================

NNOPS_TEST(gqa_flash_head_batch_matches_ref) {
    // G=4 with enough query blocks: the plan batches four heads per task.
    Case c = {};
    c.qshape = {1, 256, 32 * 128};
    c.kshape = {1, 512, 8 * 128};
    c.heads = 32;
    c.kv_heads = 8;
    c.causal = false; // explicit form; 256*512 crosses the flash threshold
    bool flash = false;
    cpu::AttentionPlan plan;
    NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash, &plan));
    NNOPS_EXPECT_TRUE(flash);
    NNOPS_EXPECT_EQ(plan.flash_heads, 4);
    NNOPS_EXPECT_EQ(plan.flash_splits, 1);

    // A grid too small to batch keeps one head per task.
    Case small = {};
    small.qshape = {1, 256, 2 * 64};
    small.kshape = {1, 512, 1 * 64};
    small.heads = 2;
    small.kv_heads = 1;
    small.causal = false;
    NNOPS_EXPECT_TRUE(fast_vs_ref(small, flash, &plan));
    NNOPS_EXPECT_TRUE(flash);
    NNOPS_EXPECT_EQ(plan.flash_heads, 1);
    NNOPS_EXPECT_EQ(plan.flash_splits, 1);
}

NNOPS_TEST(gqa_flash_split_matches_ref) {
    // A grid with fewer units than workers cuts the run into KV slices.
    SimplePool pool(4);
    const auto check = [&](const Case& c) {
        bool flash = false;
        cpu::AttentionPlan plan;
        NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash, &plan, &pool.cpu));
        NNOPS_EXPECT_TRUE(flash);
        NNOPS_EXPECT_TRUE(plan.flash_splits > 1);
    };
    {
        Case c = {};
        c.qshape = {1, 128, 2 * 64};
        c.kshape = {1, 512, 1 * 64};
        c.heads = 2;
        c.kv_heads = 1;
        c.causal = false;
        check(c);
    }
    {
        // A symmetric int8 cache: the per-token K/V scales at the slice edges.
        Case c = {};
        c.qshape = {1, 128, 2 * 64};
        c.kshape = {1, 512, 1 * 64};
        c.heads = 2;
        c.kv_heads = 1;
        c.causal = false;
        c.int8 = true;
        check(c);
    }
    {
        // A [past | new] run: a slice can straddle the segment boundary.
        Case c = {};
        c.qshape = {1, 128, 2 * 64};
        c.kshape = {1, 128, 1 * 64};
        c.heads = 2;
        c.kv_heads = 1;
        c.past = 512;
        check(c);
    }
    {
        // Head sink: the merge adds the virtual logit exactly once.
        SimplePool wide(16);
        Case c = {};
        c.qshape = {1, 256, 2 * 64};
        c.kshape = {1, 256, 1 * 64};
        c.heads = 2;
        c.kv_heads = 1;
        c.head_sink = true;
        bool flash = false;
        cpu::AttentionPlan plan;
        NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash, &plan, &wide.cpu));
        NNOPS_EXPECT_TRUE(flash);
        NNOPS_EXPECT_TRUE(plan.flash_splits > 1);
    }
}

// ============================================================
// Decode with per-head (BNSH) storage: heads step by a whole plane
// ============================================================

NNOPS_TEST(gqa_decode_bhsd_matches_ref) {
    Case c = {};
    c.qshape = {2, 8, 1, 16};   // [B, H, Sq, D], the cache-form query order
    c.kshape = {2, 2, 32, 16};  // [B, H_kv, Skv, D]
    c.heads = 8;
    c.kv_heads = 2;
    c.causal = true;
    c.route = 2;
    bool flash = false;
    NNOPS_EXPECT_TRUE(fast_vs_ref(c, flash));
    NNOPS_EXPECT_TRUE(!flash);
}

// ============================================================
// Attention sink (head_sink)
// ============================================================

namespace {

bool gqa_sink_case(const Case& c, uint64_t seed)
{
    Built b = build(c, seed);
    if (!b.ok) {
        return false;
    }
    auto [sv, sink] = test::make_random_tensor({c.heads}, -3.0f, 3.0f, seed + 5);
    b.keep_f32.push_back(std::move(sv));
    b.ins[c.causal ? 7 : 5] = sink;
    b.descs.clear();
    for (const auto& t : b.ins) { b.descs.push_back(t.desc()); }

    const auto out_descs = attention_desc(b.descs);
    const int64_t n = out_descs[0].numel();
    std::vector<float> got(static_cast<size_t>(n));
    auto got_out = test::make_channel_first(out_descs[0], got.data());
    ComputeContext ctx;
    if (attention_run(b.attrs.causal, b.attrs, got_out, b.ins, ctx) != Status::ok) {
        std::printf("        sink compute rejected the call\n");
        return false;
    }

    std::vector<float> want(static_cast<size_t>(n));
    auto want_out = test::make_channel_first(out_descs[0], want.data());
    nnops::backend::cpu::reference::attention_ref(b.attrs.causal, b.attrs, want_out, b.ins, {});
    for (int64_t i = 0; i < n; ++i) {
        if (std::abs(got[static_cast<size_t>(i)] - want[static_cast<size_t>(i)]) > 1e-4f) {
            std::printf("        sink mismatch at %lld: %.6f vs %.6f\n", (long long)i,
                        (double)got[static_cast<size_t>(i)],
                        (double)want[static_cast<size_t>(i)]);
            return false;
        }
    }
    return true;
}

} // anonymous namespace

NNOPS_TEST(gqa_head_sink_matches_ref) {
    // The sink is a virtual key with value zero: it only grows the denominator.
    Case standard = {};
    standard.qshape = {2, 3, 4 * 8};
    standard.kshape = {2, 3, 2 * 8};
    standard.heads = 4;
    standard.kv_heads = 2;
    NNOPS_EXPECT_TRUE(gqa_sink_case(standard, 500));

    Case flash = {};
    flash.qshape = {1, 256, 2 * 64};
    flash.kshape = {1, 256, 1 * 64};
    flash.heads = 2;
    flash.kv_heads = 1;
    NNOPS_EXPECT_TRUE(gqa_sink_case(flash, 510));

    Case decode = {};
    decode.qshape = {1, 1, 8 * 16};
    decode.kshape = {1, 1, 2 * 16};
    decode.heads = 8;
    decode.kv_heads = 2;
    decode.past = 60;
    NNOPS_EXPECT_TRUE(gqa_sink_case(decode, 520));

    // Explicit form, with the sink in its own slot.
    Case explicit_case = {};
    explicit_case.qshape = {2, 3, 4 * 8};
    explicit_case.kshape = {2, 5, 2 * 8};
    explicit_case.heads = 4;
    explicit_case.kv_heads = 2;
    explicit_case.causal = false;
    NNOPS_EXPECT_TRUE(gqa_sink_case(explicit_case, 530));
}

NNOPS_TEST(gqa_head_sink_hand) {
    // One key, one head, D = 1: q = k = 1 with scale 1 gives score 1; the sink
    // logit 0 holds e^-1 of the weight, so the output is 3 / (1 + e^-1).
    const int64_t qshape[] = {1, 1, 1};
    const int64_t kshape[] = {1, 1, 1};
    std::vector<float> qd{1.0f}, kd{1.0f}, vd{3.0f}, sd{0.0f};
    TensorView q(qshape, DataType::f32, qd.data());
    TensorView k(kshape, DataType::f32, kd.data());
    TensorView v(kshape, DataType::f32, vd.data());
    TensorView sink(std::vector<int64_t>{1}, DataType::f32, sd.data());

    TestAttrs attrs;
    attrs.num_heads = 1;
    attrs.kv_num_heads = 1;
    attrs.causal = false;
    attrs.scale = 1.0f;

    std::vector<TensorView> ins(9, TensorView{});
    ins[0] = q;
    ins[1] = k;
    ins[2] = v;
    ins[5] = sink;
    std::vector<TensorDesc> descs;
    for (const auto& t : ins) { descs.push_back(t.desc()); }
    const auto out_descs = attention_desc(descs);
    std::vector<float> out_buf(1);
    auto out = test::make_channel_first(out_descs[0], out_buf.data());
    NNOPS_EXPECT_TRUE(attention_run(attrs.causal, attrs, out, ins) == Status::ok);
    NNOPS_EXPECT_NEAR(out_buf[0], 3.0f / (1.0f + std::exp(-1.0f)), 1e-5f);
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_attention {

using namespace nnops;
using namespace nnops::test;

namespace {

// ============================================================
// Host-tensor helpers
// ============================================================

HostTensor i32_tensor(const std::vector<int32_t>& v)
{
    HostTensor t;
    t.bytes.resize(v.size() * sizeof(int32_t));
    std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
    const int64_t d[1] = {static_cast<int64_t>(v.size())};
    t.view = TensorView(std::span<const int64_t>(d, 1), DataType::s32, t.bytes.data());
    return t;
}

HostTensor i64_tensor(const std::vector<int64_t>& v)
{
    HostTensor t;
    t.bytes.resize(v.size() * sizeof(int64_t));
    std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
    const int64_t d[1] = {static_cast<int64_t>(v.size())};
    t.view = TensorView(std::span<const int64_t>(d, 1), DataType::s64, t.bytes.data());
    return t;
}

/// One element of a Q/K/V-like view, addressed like the operators do.
float head_elem(const TensorView& v, bool bshd, int64_t b, int64_t s, int64_t h, int64_t d,
                int64_t dhead)
{
    const float* p = v.ptr<float>();
    if (v.rank() == 3) {
        return p[b * v.stride_elems(0) + s * v.stride_elems(1) + h * dhead + d];
    }
    if (bshd) {
        return p[b * v.stride_elems(0) + s * v.stride_elems(1) + h * v.stride_elems(2) + d];
    }
    return p[b * v.stride_elems(0) + h * v.stride_elems(1) + s * v.stride_elems(2) + d];
}

void quantize_cache(const std::vector<float>& x, int64_t B, int64_t Hkv, int64_t Skv, int64_t D,
                    bool per_tensor, std::vector<int8_t>& q, std::vector<float>& scale)
{
    const int64_t n = static_cast<int64_t>(x.size());
    q.resize(static_cast<size_t>(n));
    const auto quant = [](float v, float s) {
        const float t = std::round(v / s);
        return static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, t)));
    };
    if (per_tensor) {
        float amax = 0.0f;
        for (float v : x) {
            amax = std::max(amax, std::fabs(v));
        }
        const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
        scale.assign(1, s);
        for (int64_t i = 0; i < n; ++i) {
            q[static_cast<size_t>(i)] = quant(x[static_cast<size_t>(i)], s);
        }
        return;
    }
    scale.assign(static_cast<size_t>(B * Hkv * Skv), 1.0f);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < Hkv; ++h) {
            for (int64_t t = 0; t < Skv; ++t) {
                const int64_t base = ((b * Hkv + h) * Skv + t) * D;
                float amax = 0.0f;
                for (int64_t d = 0; d < D; ++d) {
                    amax = std::max(amax, std::fabs(x[static_cast<size_t>(base + d)]));
                }
                const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
                scale[static_cast<size_t>((b * Hkv + h) * Skv + t)] = s;
                for (int64_t d = 0; d < D; ++d) {
                    q[static_cast<size_t>(base + d)] =
                        quant(x[static_cast<size_t>(base + d)], s);
                }
            }
        }
    }
}

/// Wrap an f32 vector as a dense HostTensor.
HostTensor f32_tensor(std::vector<float> v, std::vector<int64_t> dims)
{
    HostTensor t;
    t.bytes.resize(v.size() * sizeof(float));
    std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
    t.view = TensorView(dims, DataType::f32, t.bytes.data());
    return t;
}

/// The same vector rounded to `dt` and stored as that type.
HostTensor tensor_from_f32(const std::vector<float>& v, std::vector<int64_t> dims, DataType dt)
{
    if (dt == DataType::f32) {
        return f32_tensor(v, dims);
    }
    HostTensor t = make_host_zeroed(dims, dt, false);
    if (dt == DataType::f16) {
        auto* p = reinterpret_cast<nnops::backend::cpu::half*>(t.bytes.data());
        for (size_t i = 0; i < v.size(); ++i) {
            simd::s_store(&p[i], v[i]);
        }
    } else {
        auto* p = reinterpret_cast<nnops::backend::cpu::bfloat16*>(t.bytes.data());
        for (size_t i = 0; i < v.size(); ++i) {
            simd::s_store(&p[i], v[i]);
        }
    }
    return t;
}

// ============================================================
// Explicit-form builder
// ============================================================

enum class KpmKind { None, Lengths, Keep2, Keep3 };

struct ExplicitOpt {
    bool bias = false;
    bool head_bias = false;
    KpmKind kpm = KpmKind::None;
    std::vector<int32_t> lengths;
    bool gate = false;
    bool bshd = false;
    bool causal = false;
};

std::vector<HostTensor> build_explicit(const std::vector<int64_t>& qdims, int64_t Sk, int64_t H,
                                       int64_t Hkv, const ExplicitOpt& o, DataType dt,
                                       uint64_t seed)
{
    const bool merged = qdims.size() == 3;
    const int64_t B = qdims[0];
    const int64_t Sq = merged ? qdims[1] : (o.bshd ? qdims[1] : qdims[2]);
    const int64_t D = merged ? qdims[2] / H : qdims[3];

    std::vector<int64_t> kd;
    if (merged) {
        kd = {B, Sk, Hkv * D};
    } else if (o.bshd) {
        kd = {B, Sk, Hkv, D};
    } else {
        kd = {B, Hkv, Sk, D};
    }

    std::vector<HostTensor> in(9);
    in[0] = make_host_random(qdims, dt, false, seed, -1.0f, 1.0f);
    in[1] = make_host_random(kd, dt, false, seed + 1, -1.0f, 1.0f);
    in[2] = make_host_random(kd, dt, false, seed + 2, -1.0f, 1.0f);
    if (o.bias) {
        const std::vector<int64_t> md = o.head_bias ? std::vector<int64_t>{B, H, Sq, Sk}
                                                    : std::vector<int64_t>{Sq, Sk};
        in[3] = make_host_random(md, dt, false, seed + 3, -2.0f, 2.0f);
    }
    switch (o.kpm) {
    case KpmKind::Lengths:
        in[4] = i32_tensor(o.lengths);
        break;
    case KpmKind::Keep2: {
        HostTensor t = make_host_zeroed(std::vector<int64_t>{B, Sk}, DataType::s32, false);
        auto* p = reinterpret_cast<int32_t*>(t.bytes.data());
        for (int64_t i = 0; i < B * Sk; ++i) {
            p[i] = (i % 5 == 0) ? 0 : 1;
        }
        in[4] = std::move(t);
        break;
    }
    case KpmKind::Keep3: {
        HostTensor t = make_host_zeroed(std::vector<int64_t>{B, Sq, Sk}, DataType::s32, false);
        auto* p = reinterpret_cast<int32_t*>(t.bytes.data());
        for (int64_t i = 0; i < B * Sq * Sk; ++i) {
            p[i] = (i % 7 == 0) ? 0 : 1;
        }
        in[4] = std::move(t);
        break;
    }
    default:
        break;
    }
    if (o.gate) {
        in[8] = make_host_random(qdims, dt, false, seed + 6, -4.0f, 4.0f);
    }
    return in;
}

void expect_explicit(const std::vector<int64_t>& qdims, int64_t Sk, int64_t H, int64_t Hkv,
                     const ExplicitOpt& o, DataType dt, float tol_abs, float tol_rel,
                     const char* what)
{
    AttentionAttributes attrs;
    attrs.num_heads = H;
    attrs.kv_num_heads = Hkv;
    attrs.head_layout = o.bshd ? AttentionHeadLayout::BSHD : AttentionHeadLayout::Auto
        ;
    if (o.gate) {
        attrs.output_gate = EpilogueActivateType::Silu;
    }
    auto in = build_explicit(qdims, Sk, H, Hkv, o, dt, 101);
    run_op_close(test::attention_op(attrs, /*causal=*/false), in, tol_abs, tol_rel, what);
}

// ============================================================
// Cache-form builder
// ============================================================

struct CacheOpt {
    int64_t past = 0;
    std::vector<int32_t> seqlens;
    std::vector<int64_t> pos_ids;
    bool int8 = false;
    bool per_tensor = false;
    /// The two dequantization scales are independent tensors, so the value
    /// side keeps its own granularity.
    bool v_per_tensor = false;
    /// The operator's dynamic integer route over that s8 cache.
    bool quantize_q = false;
    bool quantize_pv = false;
    int64_t window = -1;
    int64_t sink = 0;
    float softcap = 0.0f;
    bool head_sink = false;
    bool gate = false;
    bool bshd = false;
    DataType dt = DataType::f32;
};

std::vector<HostTensor> build_cache(const std::vector<int64_t>& qdims, int64_t Sk_new, int64_t H,
                                    int64_t Hkv, const CacheOpt& o, uint64_t seed)
{
    const bool merged = qdims.size() == 3;
    const int64_t B = qdims[0];
    const int64_t Sq = merged ? qdims[1] : (o.bshd ? qdims[1] : qdims[2]);
    const int64_t D = merged ? qdims[2] / H : qdims[3];

    int64_t Skv = o.past + Sk_new;
    for (int32_t L : o.seqlens) {
        Skv = std::max<int64_t>(Skv, L);
    }

    // The step's K/V and the optional past, both merged [B, S, Hkv*D].
    HostTensor knew = make_host_random(std::vector<int64_t>{B, Sk_new, Hkv * D}, DataType::f32, false, seed + 1);
    HostTensor vnew = make_host_random(std::vector<int64_t>{B, Sk_new, Hkv * D}, DataType::f32, false, seed + 2);
    HostTensor kpast = make_host_random(std::vector<int64_t>{B, std::max<int64_t>(o.past, 1), Hkv * D}, DataType::f32,
                                        false, seed + 3);
    HostTensor vpast = make_host_random(std::vector<int64_t>{B, std::max<int64_t>(o.past, 1), Hkv * D}, DataType::f32,
                                        false, seed + 4);

    std::vector<float> ck(static_cast<size_t>(B * Hkv * Skv * D), 0.0f);
    std::vector<float> cv(static_cast<size_t>(B * Hkv * Skv * D), 0.0f);
    for (int64_t b = 0; b < B; ++b) {
        const int64_t L = o.seqlens.empty() ? Skv : o.seqlens[static_cast<size_t>(b)];
        const int64_t start = L - Sk_new;
        for (int64_t h = 0; h < Hkv; ++h) {
            for (int64_t t = 0; t < L; ++t) {
                for (int64_t d = 0; d < D; ++d) {
                    const float ke = (t < start)
                        ? head_elem(kpast.view, false, b, o.past - start + t, h, d, D)
                        : head_elem(knew.view, false, b, t - start, h, d, D);
                    const float ve = (t < start)
                        ? head_elem(vpast.view, false, b, o.past - start + t, h, d, D)
                        : head_elem(vnew.view, false, b, t - start, h, d, D);
                    const size_t idx = static_cast<size_t>(((b * Hkv + h) * Skv + t) * D + d);
                    ck[idx] = ke;
                    cv[idx] = ve;
                }
            }
        }
    }

    std::vector<HostTensor> in(9);
    in[0] = make_host_random(qdims, o.dt, false, seed, -1.0f, 1.0f);
    const std::vector<int64_t> cdims = {B, Hkv, Skv, D};
    if (o.int8) {
        std::vector<int8_t> qk, qv;
        std::vector<float> sk, sv;
        quantize_cache(ck, B, Hkv, Skv, D, o.per_tensor, qk, sk);
        quantize_cache(cv, B, Hkv, Skv, D, o.v_per_tensor, qv, sv);
        HostTensor tk = make_host_zeroed(cdims, DataType::s8, false);
        HostTensor tv = make_host_zeroed(cdims, DataType::s8, false);
        std::memcpy(tk.bytes.data(), qk.data(), qk.size());
        std::memcpy(tv.bytes.data(), qv.data(), qv.size());
        in[1] = std::move(tk);
        in[2] = std::move(tv);
        const std::vector<int64_t> sd =
            o.per_tensor ? std::vector<int64_t>{1} : std::vector<int64_t>{B, Hkv, Skv};
        const std::vector<int64_t> sdv =
            o.v_per_tensor ? std::vector<int64_t>{1} : std::vector<int64_t>{B, Hkv, Skv};
        HostTensor s1 = make_host_zeroed(sd, DataType::f32, false);
        HostTensor s2 = make_host_zeroed(sdv, DataType::f32, false);
        std::memcpy(s1.bytes.data(), sk.data(), sk.size() * sizeof(float));
        std::memcpy(s2.bytes.data(), sv.data(), sv.size() * sizeof(float));
        in[5] = std::move(s1);
        in[6] = std::move(s2);
    } else {
        in[1] = tensor_from_f32(ck, cdims, o.dt);
        in[2] = tensor_from_f32(cv, cdims, o.dt);
    }
    if (!o.seqlens.empty()) {
        in[3] = i32_tensor(o.seqlens);
    }
    if (!o.pos_ids.empty()) {
        in[4] = i64_tensor(o.pos_ids);
    }
    if (o.head_sink) {
        // The op validates the sink against the query's dtype, so it follows
        // `o.dt` rather than staying f32.
        in[7] = make_host_random(std::vector<int64_t>{H}, o.dt, false, seed + 7, -3.0f, 3.0f);
    }
    if (o.gate) {
        in[8] = make_host_random(qdims, o.dt, false, seed + 6, -4.0f, 4.0f);
    }
    return in;
}

void expect_cache(const std::vector<int64_t>& qdims, int64_t Sk_new, int64_t H, int64_t Hkv,
                  const CacheOpt& o, float tol_abs, float tol_rel, const char* what)
{
    AttentionAttributes attrs;
    attrs.num_heads = H;
    attrs.kv_num_heads = Hkv;
    attrs.softcap = o.softcap;
    attrs.local_window_size = o.window;
    attrs.sink_tokens = o.sink;
    attrs.head_layout = o.bshd ? AttentionHeadLayout::BSHD : AttentionHeadLayout::Auto;
    attrs.quantize_query = o.quantize_q;
    attrs.quantize_pv = o.quantize_pv;
    if (o.gate) {
        attrs.output_gate = EpilogueActivateType::Silu;
    }
    auto in = build_cache(qdims, Sk_new, H, Hkv, o, 201);
    run_op_close(test::attention_op(attrs, /*causal=*/true), in, tol_abs, tol_rel, what);
}

// ============================================================
// MLA builder
// ============================================================

struct MlaOpt {
    bool absorbed = true;
    bool causal = true;
    int64_t past = 0;
    bool mask = false;
    std::vector<int32_t> seqlens;
    int64_t vdim = 0;
    int64_t position_offset = -1;
    DataType dt = DataType::f32;
};

void expect_mla(int64_t B, int64_t Sq, int64_t Sk, int64_t H, int64_t Hkv, int64_t rank,
                int64_t rope, const MlaOpt& o, float tol_abs, float tol_rel, const char* what)
{
    MultiLatentAttentionAttributes attrs;
    attrs.absorbed = o.absorbed;
    attrs.num_heads = H;
    attrs.kv_num_heads = Hkv;
    attrs.kv_lora_rank = rank;
    attrs.qk_rope_head_dim = rope;
    attrs.qk_nope_head_dim = o.absorbed ? rank : rank; // only the scale default reads it
    attrs.v_head_dim = o.vdim;
    attrs.causal = o.causal;
    attrs.position_offset = o.position_offset;

    const int64_t dk = o.absorbed ? (rank + rope) : (attrs.qk_nope_head_dim + rope);
    const int64_t vd = o.vdim > 0 ? o.vdim : rank;
    const int64_t Sk_all = Sk + o.past;

    std::vector<HostTensor> in(o.absorbed ? 8 : 10);
    in[0] = make_host_random(std::vector<int64_t>{B, Sq, H * dk}, o.dt, false, 301, -1.0f, 1.0f);
    in[1] = make_host_random(std::vector<int64_t>{B, Sk, Hkv * dk}, o.dt, false, 302, -1.0f, 1.0f);
    if (!o.absorbed) {
        in[2] = make_host_random(std::vector<int64_t>{B, Sk, Hkv * vd}, o.dt, false, 303, -1.0f, 1.0f);
    }
    const size_t mask_slot = o.absorbed ? 2 : 3;
    const size_t past_slot = o.absorbed ? 3 : 4;
    const size_t seq_slot = o.absorbed ? 4 : 6;
    if (o.mask) {
        // The CPU core wants the mask in the data dtype, so an f16 call masks
        // in f16.
        in[mask_slot] = make_host_random(std::vector<int64_t>{Sq, Sk_all}, o.dt, false, 304, -2.0f, 2.0f);
    }
    if (o.past > 0) {
        in[past_slot] = make_host_random(std::vector<int64_t>{B, o.past, Hkv * dk}, o.dt, false, 305);
        if (!o.absorbed) {
            in[past_slot + 1] =
                make_host_random(std::vector<int64_t>{B, o.past, Hkv * vd}, o.dt, false, 306);
        }
    }
    if (!o.seqlens.empty()) {
        in[seq_slot] = i32_tensor(o.seqlens);
    }

    const test::BackendOp make = test::mla_op(attrs);
    run_op_close(make, in, tol_abs, tol_rel, what);
}

/// expect_mla, plus whether the absorbed tile carried the call. A decline falls
/// back to the general route and answers just as correctly, so comparing
/// outputs cannot tell the two apart — the tile's own call count can.
void expect_mla_route(int64_t B, int64_t Sq, int64_t Sk, int64_t H, int64_t Hkv, int64_t rank,
                      int64_t rope, const MlaOpt& o, bool want_tile, float tol_abs,
                      float tol_rel, const char* what)
{
    const int64_t before = nnops::backend::cuda::attention_mla_runs();
    expect_mla(B, Sq, Sk, H, Hkv, rank, rope, o, tol_abs, tol_rel, what);
    const int64_t ran = nnops::backend::cuda::attention_mla_runs() - before;
    if (ran != (want_tile ? 1 : 0)) {
        throw std::runtime_error(std::string(what) + ": absorbed tile runs " +
                                 std::to_string(ran) + ", wanted " +
                                 (want_tile ? "1" : "0"));
    }
}

} // namespace

// ============================================================
// Tests
// ============================================================

NNOPS_TEST(cuda_gqa_explicit_matches_cpu) {
    const float tol = 2e-4f, rel = 2e-3f;
    // MQA, grouped and MHA ratios, merged.
    expect_explicit({1, 6, 8 * 8}, 6, 8, 1, {}, DataType::f32, tol, rel, "explicit MQA");
    expect_explicit({2, 5, 6 * 8}, 5, 6, 3, {}, DataType::f32, tol, rel, "explicit grouped");
    expect_explicit({1, 7, 4 * 8}, 7, 4, 4, {}, DataType::f32, tol, rel, "explicit MHA");
    // Cross attention: a shorter query run over a longer key run.
    expect_explicit({1, 3, 4 * 8}, 9, 4, 1, {}, DataType::f32, tol, rel, "explicit cross");
    // Rank-4 BNSH and BSHD.
    ExplicitOpt bnsd;
    expect_explicit({2, 6, 5, 8}, 5, 6, 3, bnsd, DataType::f32, tol, rel, "explicit BNSD");
    ExplicitOpt bshd;
    bshd.bshd = true;
    expect_explicit({2, 4, 6, 8}, 6, 6, 2, bshd, DataType::f32, tol, rel, "explicit BSHD");
    // f16.
    expect_explicit({1, 6, 8 * 16}, 6, 8, 2, {}, DataType::f16, kF16AccumTol, 5e-2f,
                    "explicit f16");
}

NNOPS_TEST(cuda_gqa_explicit_masks_matches_cpu) {
    const float tol = 2e-4f, rel = 2e-3f;
    ExplicitOpt bias;
    bias.bias = true;
    expect_explicit({1, 6, 4 * 8}, 6, 4, 2, bias, DataType::f32, tol, rel, "explicit bias");
    ExplicitOpt hb;
    hb.bias = true;
    hb.head_bias = true;
    expect_explicit({2, 5, 4 * 8}, 5, 4, 2, hb, DataType::f32, tol, rel, "explicit head bias");
    ExplicitOpt keep2;
    keep2.kpm = KpmKind::Keep2;
    expect_explicit({2, 5, 4 * 8}, 5, 4, 2, keep2, DataType::f32, tol, rel, "explicit keep2");
    ExplicitOpt keep3;
    keep3.kpm = KpmKind::Keep3;
    expect_explicit({2, 4, 4 * 8}, 6, 4, 2, keep3, DataType::f32, tol, rel, "explicit keep3");
    ExplicitOpt lens;
    lens.kpm = KpmKind::Lengths;
    lens.lengths = {7, 3};
    expect_explicit({2, 4, 4 * 8}, 7, 4, 2, lens, DataType::f32, tol, rel, "explicit lengths");
    ExplicitOpt gate;
    gate.gate = true;
    expect_explicit({1, 5, 4 * 8}, 5, 4, 2, gate, DataType::f32, tol, rel, "explicit gate");
    // Single-query-row explicit form takes the decode kernel, bias included.
    ExplicitOpt d;
    d.bias = true;
    expect_explicit({1, 1, 4 * 8}, 9, 4, 1, d, DataType::f32, tol, rel, "explicit decode");
}

NNOPS_TEST(cuda_gqa_long_shapes_matches_cpu) {
    const float tol = 5e-4f, rel = 3e-3f;
    // Several query blocks (Sq = 40) over several KV tiles (Sk = 100): the
    // block grid and the online-softmax rescaling both leave their single-tile
    // special case here.
    expect_explicit({1, 40, 4 * 32}, 100, 4, 2, {}, DataType::f32, tol, rel, "explicit long");
    expect_explicit({1, 40, 4 * 32}, 100, 4, 2, {}, DataType::f16, kF16AccumTol, 5e-2f,
                    "explicit long f16");
    CacheOpt pre;
    expect_cache({1, 40, 4 * 32}, 100, 4, 2, pre, tol, rel, "cache long prefill");
    // Decode against a 200-row run: many tiles, one valid query row.
    CacheOpt dec;
    dec.past = 200;
    expect_cache({1, 1, 4 * 32}, 1, 4, 2, dec, tol, rel, "cache long decode");
    // Window + sink over a long run: the hole between the sink band and the
    // window band is where a per-row bound bug shows up.
    CacheOpt win;
    win.past = 40;
    win.window = 8;
    win.sink = 3;
    expect_cache({1, 20, 4 * 16}, 48, 4, 2, win, tol, rel, "cache long window+sink");
    // int8 per token over a long run.
    CacheOpt q8;
    q8.past = 20;
    q8.int8 = true;
    expect_cache({1, 20, 4 * 16}, 40, 4, 2, q8, tol, rel, "int8 long");
}

// The 16-bit tensor-core tile (attention_f16.cuh): 64 query rows x 32 keys a
// block, 16 rows a warp, an f16-accumulate score and an f32-accumulate output.
// It carries the shapes with a head and value width of 32, 64, 128 or 192/128,
// an additive bias (read per score), a keep mask and a logit softcap.
/// The fused projection form: one [B, Sq, 3, H, D] tensor in, and Q/K/V read as
/// its axis-2 slices. Those slices are pitched views of the rows a qkv gather
/// would have copied, so the fused call has to answer exactly what three
/// materialized operands do — which is what the split arm here computes.
NNOPS_TEST(cuda_gqa_fused_qkv_matches_split) {
    const int64_t B = 2, S = 40, H = 4, D = 32;
    const DataType dt = DataType::f16;
    HostTensor qkv = make_host_random(std::vector<int64_t>{B, S, 3, H, D}, dt, false, 37);

    // The three operands, laid out the way the export's gathers produce them.
    HostTensor split[3];
    for (int i = 0; i < 3; ++i) {
        split[i] = make_host_zeroed(std::vector<int64_t>{B, S, H * D}, dt, false);
        const auto* src = reinterpret_cast<const uint16_t*>(qkv.bytes.data());
        auto* dst = reinterpret_cast<uint16_t*>(split[i].bytes.data());
        for (int64_t r = 0; r < B * S; ++r) {
            for (int64_t c = 0; c < H * D; ++c) {
                dst[r * H * D + c] = src[(r * 3 + i) * H * D + c];
            }
        }
    }

    AttentionAttributes attrs;
    attrs.num_heads = H;
    std::vector<TensorView> split_views;
    for (auto& t : split) {
        split_views.push_back(t.view);
    }
    std::vector<HostTensor> split_in = {split[0], split[1], split[2]};
    HostTensor want = make_host_zeroed(std::vector<int64_t>{B, S, H * D}, dt, false);
    TensorView want_view = want.view;
    NNOPS_EXPECT_TRUE(test::attention_op(attrs, /*causal=*/false)
                          .compute(Backend::CPU, std::span<TensorView>(&want_view, 1),
                                   split_views) == Status::ok);

    AttentionAttributes fused = attrs;
    fused.fused_qkv = true;
    // The CPU answer is the split one's, element for element...
    HostTensor got = make_host_zeroed(std::vector<int64_t>{B, S, H * D}, dt, false);
    TensorView got_view = got.view;
    std::vector<TensorView> fused_views = {qkv.view};
    NNOPS_EXPECT_TRUE(test::attention_op(fused, /*causal=*/false)
                          .compute(Backend::CPU, std::span<TensorView>(&got_view, 1),
                                   fused_views) == Status::ok);
    float worst = 0.0f;
    for (size_t i = 0; i < B * S * H * D; ++i) {
        const float a = simd::s_load(reinterpret_cast<const nnops::backend::cpu::half*>(
                                         want.bytes.data()) + i);
        const float b = simd::s_load(reinterpret_cast<const nnops::backend::cpu::half*>(
                                         got.bytes.data()) + i);
        worst = std::max(worst, std::fabs(a - b));
    }
    NNOPS_EXPECT_TRUE(worst == 0.0f);

    // ...and so is the device's, through the same one-operand entry.
    std::vector<HostTensor> fused_in = {qkv};
    run_op_close(test::attention_op(attrs, /*causal=*/false), split_in, 2e-4f, 2e-3f,
                 "split qkv");
    run_op_close(test::attention_op(fused, /*causal=*/false), fused_in, 2e-4f, 2e-3f,
                 "fused qkv");
}

NNOPS_TEST(cuda_gqa_tensor_core_matches_cpu) {
    // `causal` is the cache form here (validate() reads it as the route), so
    // the causal cases are cache calls over a written run.
    CacheOpt c;
    c.dt = DataType::f16;
    // Two query blocks over four key chunks.
    expect_cache({1, 256, 4 * 128}, 256, 4, 2, c, kF16AccumTol, 5e-2f, "tc f16 causal");
    // A ragged last query block and a run that is not a multiple of the chunk.
    expect_cache({1, 200, 4 * 128}, 200, 4, 2, c, kF16AccumTol, 5e-2f, "tc f16 causal ragged");
    // The 64-wide instantiation over a short run.
    expect_cache({1, 128, 4 * 64}, 192, 4, 2, c, kF16AccumTol, 5e-2f, "tc f16 d64");
    // One kv head over a run four times the query block (MQA, offset causal).
    CacheOpt mqa = c;
    mqa.past = 384;
    expect_cache({1, 128, 4 * 128}, 128, 4, 1, mqa, kF16AccumTol, 5e-2f, "tc f16 mqa");
    // The output gate rides the epilogue.
    CacheOpt gated = c;
    gated.gate = true;
    expect_cache({1, 128, 4 * 128}, 128, 4, 2, gated, kF16AccumTol, 5e-2f, "tc f16 gate");
    // The explicit form is the non-causal one: every key visible.
    expect_explicit({1, 128, 4 * 64}, 96, 4, 2, {}, DataType::f16, kF16AccumTol, 5e-2f,
                    "tc f16 full");
    // Swin's window attention: 32-wide heads, which the gate used to route to
    // the FFMA tile.
    expect_explicit({1, 64, 4 * 32}, 96, 4, 2, {}, DataType::f16, kF16AccumTol, 5e-2f,
                    "tc f16 d32 full");
    // The additive score bias, the path the shifted-window mask rides.
    ExplicitOpt b;
    b.bias = true;
    expect_explicit({1, 64, 4 * 32}, 96, 4, 2, b, DataType::f16, kF16AccumTol, 5e-2f,
                    "tc f16 d32 bias");
    expect_explicit({1, 128, 4 * 64}, 96, 4, 2, b, DataType::f16, kF16AccumTol, 5e-2f,
                    "tc f16 d64 bias");
    b.head_bias = true;
    expect_explicit({1, 64, 4 * 32}, 96, 4, 2, b, DataType::f16, kF16AccumTol, 5e-2f,
                    "tc f16 d32 head bias");
    // The keep mask (per-batch and per-query-row forms), which the tile now
    // gathers per score.
    ExplicitOpt keep2;
    keep2.kpm = KpmKind::Keep2;
    expect_explicit({1, 128, 4 * 64}, 96, 4, 2, keep2, DataType::f16, kF16AccumTol, 5e-2f,
                    "tc f16 d64 keep2");
    ExplicitOpt keep3;
    keep3.kpm = KpmKind::Keep3;
    expect_explicit({1, 128, 4 * 64}, 96, 4, 2, keep3, DataType::f16, kF16AccumTol, 5e-2f,
                    "tc f16 d64 keep3");
}

NNOPS_TEST(cuda_gqa_tensor_core_cache_matches_cpu) {
    // The mask arms a cache call can add to the tile: window + sink over a
    // prefilled past, and the gate.
    CacheOpt win;
    win.past = 40;
    win.window = 8;
    win.sink = 3;
    win.dt = DataType::f16;
    expect_cache({1, 128, 4 * 128}, 128, 4, 2, win, kF16AccumTol, 5e-2f, "tc f16 window+sink");
    // A window wider than a chunk but narrower than a warp's row span: a chunk
    // can sit below every row's causal end yet still straddle the floors, and
    // "this chunk needs no mask" has to be decided by the warp's *last* row.
    CacheOpt wide;
    wide.past = 17;
    wide.window = 40;
    wide.dt = DataType::f16;
    expect_cache({1, 128, 4 * 128}, 512, 4, 2, wide, kF16AccumTol, 5e-2f, "tc f16 window 40");
    CacheOpt gated;
    gated.past = 16;
    gated.gate = true;
    gated.dt = DataType::f16;
    expect_cache({1, 64, 4 * 128}, 64, 4, 2, gated, kF16AccumTol, 5e-2f, "tc f16 cache gate");
    CacheOpt hsh;
    hsh.past = 40;
    hsh.head_sink = true;
    hsh.dt = DataType::f16;
    expect_cache({1, 128, 4 * 128}, 128, 4, 2, hsh, kF16AccumTol, 5e-2f, "tc f16 head sink");
    // The logit softcap, over a past segment so more than one chunk sees it.
    CacheOpt cap;
    cap.past = 40;
    cap.softcap = 2.0f;
    cap.dt = DataType::f16;
    expect_cache({1, 128, 4 * 128}, 128, 4, 2, cap, kF16AccumTol, 5e-2f, "tc f16 softcap");
}

/// A long run — 1369 keys is 43 chunks — where the f16 output accumulator is
/// folded into its float sum at every chunk boundary. The tolerance is the one
/// a single chunk's f16 rounding needs, not one that grows with the run: carried
/// in f16 the whole way, DepthAnything-vits measured 81% more error end to end.
NNOPS_TEST(cuda_gqa_tensor_core_long_run) {
    CacheOpt c;
    c.dt = DataType::f16;
    expect_cache({1, 64, 4 * 64}, 1369, 4, 2, c, 4e-3f, 4e-3f, "tc f16 long run");
    c.past = 512;
    expect_cache({1, 64, 4 * 64}, 1369, 4, 2, c, 4e-3f, 4e-3f, "tc f16 long run past");
}

NNOPS_TEST(cuda_mla_tensor_core_matches_cpu) {
    // Dqk 192 (rank 128 + rope 64) by Dv 128 is the third instantiation, and the
    // absorbed form reads V off the key row.
    MlaOpt f16;
    f16.dt = DataType::f16;
    expect_mla(1, 128, 128, 4, 1, 128, 64, f16, kF16AccumTol, 5e-2f, "mla f16 tc");
    MlaOpt past = f16;
    past.past = 40;
    expect_mla(1, 64, 64, 2, 1, 128, 64, past, kF16AccumTol, 5e-2f, "mla f16 tc past");
}

NNOPS_TEST(cuda_mla_absorbed_latent_matches_cpu) {
    // The dedicated absorbed tile serves sixteen query heads under one KV head
    // at the DeepSeek geometry: 576 = 512 latent + 64 rope a key row, and the
    // value is the 512 latent channels the key panel already holds.
    MlaOpt f16;
    f16.dt = DataType::f16;
    expect_mla_route(1, 64, 64, 16, 1, 512, 64, f16, true, kF16AccumTol, 5e-2f, "mla latent f16");
    // A past segment spliced ahead of the step's rows, and per-batch lengths.
    MlaOpt past = f16;
    past.past = 37;
    expect_mla_route(1, 32, 32, 16, 1, 512, 64, past, true, kF16AccumTol, 5e-2f,
                     "mla latent past");
    MlaOpt seq = f16;
    seq.past = 20;
    seq.seqlens = {28, 20};
    expect_mla_route(2, 8, 8, 16, 1, 512, 64, seq, true, kF16AccumTol, 5e-2f, "mla latent seqlens");
    // A decode row over a run the split cuts into spans (and the merge pass),
    // and one behind a past segment at the same shape.
    expect_mla_route(1, 1, 300, 16, 1, 512, 64, f16, true, kF16AccumTol, 5e-2f,
                     "mla latent decode split");
    MlaOpt dpast = f16;
    dpast.past = 100;
    expect_mla_route(1, 1, 50, 16, 1, 512, 64, dpast, true, kF16AccumTol, 5e-2f,
                     "mla latent decode past");
    MlaOpt nc = f16;
    nc.causal = false;
    expect_mla_route(1, 8, 40, 16, 1, 512, 64, nc, true, kF16AccumTol, 5e-2f,
                     "mla latent non-causal");
    // A masked call is the additive-bias fallback (the tile takes no per-score
    // gather), and a narrow latent (192 x 128) stays on the m16n8k16 tile,
    // which is 2x faster there — both must decline cleanly and answer right.
    MlaOpt dm = f16;
    dm.mask = true;
    expect_mla_route(1, 20, 40, 16, 1, 512, 64, dm, false, kF16AccumTol, 5e-2f,
                     "mla latent mask falls back");
    expect_mla_route(1, 64, 64, 16, 1, 128, 64, f16, false, kF16AccumTol, 5e-2f,
                     "mla narrow declines");
}

NNOPS_TEST(cuda_gqa_tensor_core_bf16_matches_cpu) {
    // bf16 rides the same tile through the bf16 mma; the cache is built in f32
    // storage because run_op_bf16 rounds both sides itself.
    CacheOpt c;
    AttentionAttributes attrs;
    attrs.num_heads = 4;
    attrs.kv_num_heads = 2;
    auto in = build_cache({1, 128, 4 * 128}, 128, 4, 2, c, 211);
    const test::BackendOp make = test::attention_op(attrs, /*causal=*/true);
    run_op_bf16(make, in, kF16AccumTol, 5e-2f, "tc bf16 causal");
}

NNOPS_TEST(cuda_gqa_bf16_matches_cpu) {
    auto in = build_explicit({1, 6, 4 * 8}, 6, 4, 2, {}, DataType::f32, 601);
    AttentionAttributes attrs;
    attrs.num_heads = 4;
    attrs.kv_num_heads = 2;
    const test::BackendOp make = test::attention_op(attrs, /*causal=*/false);
    run_op_bf16(make, in, kF16AccumTol, 5e-2f, "gqa bf16");
}

NNOPS_TEST(cuda_gqa_cache_matches_cpu) {
    const float tol = 2e-4f, rel = 2e-3f;
    CacheOpt prefill;
    expect_cache({1, 6, 8 * 8}, 6, 8, 1, prefill, tol, rel, "cache prefill MQA");
    CacheOpt grouped;
    expect_cache({2, 5, 6 * 8}, 5, 6, 3, grouped, tol, rel, "cache prefill grouped");
    // Decode: one query row against a written run.
    CacheOpt dec;
    dec.past = 11;
    expect_cache({1, 1, 8 * 8}, 1, 8, 2, dec, tol, rel, "cache decode");
    // Per-batch run lengths (the query block sits at each batch's tail).
    CacheOpt sl;
    sl.past = 3;
    sl.seqlens = {9, 6};
    expect_cache({2, 6, 4 * 8}, 6, 4, 1, sl, tol, rel, "cache seqlens");
    // position_ids override the bottom-right diagonal.
    CacheOpt pos;
    pos.past = 11;
    pos.pos_ids = {10, 6};
    expect_cache({2, 1, 8 * 8}, 1, 8, 2, pos, tol, rel, "cache pos_ids");
    // BNSH query over the BNSH cache.
    CacheOpt bnsd;
    bnsd.past = 3;
    expect_cache({2, 6, 5, 8}, 5, 6, 3, bnsd, tol, rel, "cache BNSD");
}

NNOPS_TEST(cuda_gqa_cache_features_matches_cpu) {
    const float tol = 2e-4f, rel = 2e-3f;
    CacheOpt win;
    win.past = 7;
    win.window = 4;
    win.sink = 2;
    expect_cache({1, 6, 8 * 8}, 6, 8, 2, win, tol, rel, "cache window+sink");
    CacheOpt cap;
    cap.past = 5;
    cap.softcap = 2.0f;
    expect_cache({1, 5, 4 * 8}, 5, 4, 2, cap, tol, rel, "cache softcap");
    CacheOpt hs;
    hs.past = 5;
    hs.head_sink = true;
    expect_cache({1, 4, 4 * 8}, 4, 4, 2, hs, tol, rel, "cache head sink");
    CacheOpt gate;
    gate.past = 3;
    gate.gate = true;
    expect_cache({1, 4, 4 * 8}, 4, 4, 2, gate, tol, rel, "cache gate");

    // The decode kernel owns the Sq == 1 shape, so the feature flags need one
    // single-row case each.
    CacheOpt dcap;
    dcap.past = 9;
    dcap.softcap = 1.5f;
    expect_cache({1, 1, 4 * 8}, 1, 4, 2, dcap, tol, rel, "decode softcap");
    CacheOpt dwin;
    dwin.past = 20;
    dwin.window = 5;
    dwin.sink = 2;
    expect_cache({1, 1, 4 * 8}, 1, 4, 2, dwin, tol, rel, "decode window+sink");
    CacheOpt dhs;
    dhs.past = 9;
    dhs.head_sink = true;
    expect_cache({1, 1, 8 * 8}, 1, 8, 2, dhs, tol, rel, "decode head sink");
    CacheOpt dgate;
    dgate.past = 9;
    dgate.gate = true;
    expect_cache({1, 1, 4 * 8}, 1, 4, 2, dgate, tol, rel, "decode gate");
    CacheOpt dpos;
    dpos.past = 9;
    dpos.pos_ids = {4};
    expect_cache({1, 1, 4 * 8}, 1, 4, 2, dpos, tol, rel, "decode pos_ids");
    // A sink in the query's dtype, not f32.
    CacheOpt dhsh;
    dhsh.past = 9;
    dhsh.head_sink = true;
    dhsh.dt = DataType::f16;
    expect_cache({1, 1, 8 * 8}, 1, 8, 2, dhsh, kF16AccumTol, 5e-2f, "decode f16 head sink");
    // A value width of 192 over a group of 4: the head batch has to shrink to
    // a *divisor* of the group when the shared partials no longer fit.
    CacheOpt d192;
    d192.past = 200;
    expect_cache({1, 1, 32 * 192}, 1, 32, 8, d192, tol, rel, "decode dv 192 group 4");
}

NNOPS_TEST(cuda_gqa_int8_cache_matches_cpu) {
    const float tol = 1e-3f, rel = 5e-3f;
    CacheOpt per_tensor;
    per_tensor.past = 7;
    per_tensor.int8 = true;
    per_tensor.per_tensor = true;
    expect_cache({1, 6, 8 * 8}, 6, 8, 2, per_tensor, tol, rel, "int8 per tensor");
    CacheOpt per_token;
    per_token.past = 7;
    per_token.int8 = true;
    expect_cache({1, 5, 8 * 16}, 5, 8, 4, per_token, tol, rel, "int8 per token");
    CacheOpt dec;
    dec.past = 15;
    dec.int8 = true;
    expect_cache({1, 1, 8 * 8}, 1, 8, 2, dec, tol, rel, "int8 decode");
    // The two scales are separate tensors with separate granularities.
    CacheOpt mixed;
    mixed.past = 7;
    mixed.int8 = true;
    mixed.v_per_tensor = true;
    expect_cache({1, 6, 8 * 8}, 6, 8, 2, mixed, tol, rel, "int8 k token v tensor");
    CacheOpt mixed_t;
    mixed_t.past = 7;
    mixed_t.int8 = true;
    mixed_t.per_tensor = true;
    expect_cache({1, 6, 8 * 8}, 6, 8, 2, mixed_t, tol, rel, "int8 k tensor v token");
    CacheOpt dmixed;
    dmixed.past = 15;
    dmixed.int8 = true;
    dmixed.v_per_tensor = true;
    expect_cache({1, 1, 8 * 8}, 1, 8, 2, dmixed, tol, rel, "int8 decode k token v tensor");
}

/// The dynamic integer route: the CPU flash core as the oracle, both sides
/// reading the same s8 cache and quantizing on the fly, so the comparison is
/// one integer product against another rather than against the fp route.
///
/// The shape is above the flash threshold (Sq·Sk >= 2^16) on purpose — below
/// it the CPU runs the standard route, which has no integer product to compare
/// with. Every case here is a configuration the device tile carries: an f32
/// query only takes it when P·V is integer too (there is no f32 tensor core
/// for the 16-bit value product), and an integer P·V is independent of the
/// query dtype.
NNOPS_TEST(cuda_gqa_quantize_matches_cpu) {
    const float tol = 1e-3f, rel = 5e-3f;
    // An f16 query is compared at the f16 accumulator tolerance: the CPU's f16
    // route keeps its score tile and probabilities in half, so it is the noisier
    // of the two by far whatever the product is.
    const float htol = kF16AccumTol, hrel = 5e-2f;
    const std::vector<int64_t> q = {1, 128, 4 * 128};

    CacheOpt qk_f16;
    qk_f16.int8 = true;
    qk_f16.quantize_q = true;
    qk_f16.dt = DataType::f16;
    expect_cache(q, 512, 4, 2, qk_f16, htol, hrel, "quantize_q f16 per token");

    CacheOpt both_f32;
    both_f32.int8 = true;
    both_f32.quantize_q = true;
    both_f32.quantize_pv = true;
    expect_cache(q, 512, 4, 2, both_f32, tol, rel, "quantize_q+pv f32 per token");

    CacheOpt both_f16;
    both_f16.int8 = true;
    both_f16.per_tensor = true;
    both_f16.quantize_q = true;
    both_f16.quantize_pv = true;
    both_f16.dt = DataType::f16;
    expect_cache(q, 512, 4, 2, both_f16, htol, hrel, "quantize_q+pv f16 per tensor");

    CacheOpt qmixed;
    qmixed.int8 = true;
    qmixed.quantize_q = true;
    qmixed.v_per_tensor = true;
    qmixed.dt = DataType::f16;
    expect_cache(q, 512, 4, 2, qmixed, htol, hrel, "quantize_q k token v tensor");

    // A run shorter than one vector tile's four keys per lane still has to
    // quantize and mask correctly.
    CacheOpt ragged;
    ragged.int8 = true;
    ragged.quantize_q = true;
    ragged.quantize_pv = true;
    expect_cache({1, 200, 4 * 64}, 700, 4, 2, ragged, tol, rel, "quantize_q+pv d64 ragged");

    // The same wide-window mask over the integer tile's chunk shortcut.
    CacheOpt wide8;
    wide8.past = 17;
    wide8.window = 40;
    wide8.int8 = true;
    wide8.quantize_q = true;
    wide8.dt = DataType::f16;
    expect_cache({1, 128, 4 * 128}, 512, 4, 2, wide8, htol, hrel, "quantize_q f16 window 40");
}

NNOPS_TEST(cuda_gqa_varlen_matches_cpu) {
    const float tol = 2e-4f, rel = 2e-3f;
    AttentionAttributes attrs;
    attrs.num_heads = 4;
    attrs.kv_num_heads = 2;

    const int64_t D = 8, total_q = 6, total_k = 9;
    auto in = build_explicit({1, total_q, 4 * D}, total_k, 4, 2, {}, DataType::f32, 401);
    in[6] = i32_tensor({0, 3, 6});
    in[7] = i32_tensor({0, 5, 9});
    const test::BackendOp make = test::attention_op(attrs, /*causal=*/false);
    run_op_close(make, in, tol, rel, "gqa varlen");
}

NNOPS_TEST(cuda_mla_matches_cpu) {
    const float tol = 2e-4f, rel = 2e-3f;
    expect_mla(1, 6, 6, 4, 1, 16, 8, {}, tol, rel, "mla absorbed");
    MlaOpt narrow;
    narrow.vdim = 8;
    expect_mla(1, 5, 5, 4, 1, 16, 8, narrow, tol, rel, "mla absorbed narrow value");
    MlaOpt masked;
    masked.mask = true;
    expect_mla(2, 4, 5, 3, 1, 16, 8, masked, tol, rel, "mla absorbed mask");
    // Non-absorbed takes its own V.
    MlaOpt nonabs;
    nonabs.absorbed = false;
    expect_mla(1, 5, 5, 4, 2, 16, 8, nonabs, tol, rel, "mla non-absorbed");
    // A past segment spliced ahead of the step's rows.
    MlaOpt past;
    past.past = 4;
    expect_mla(1, 5, 4, 4, 1, 16, 8, past, tol, rel, "mla past segment");
    MlaOpt seq;
    seq.past = 3;
    seq.seqlens = {7, 5};
    expect_mla(2, 4, 4, 4, 1, 16, 8, seq, tol, rel, "mla seqlens_k");
    // A long causal run: several query blocks over several KV tiles.
    expect_mla(1, 40, 100, 4, 1, 16, 8, {}, 5e-4f, 3e-3f, "mla long");
    // Decode over a long run, and a wide value (Dv=512 exercises the decode
    // kernel's two-column-per-thread path).
    expect_mla(1, 1, 200, 4, 1, 16, 8, {}, 5e-4f, 3e-3f, "mla decode long");
    MlaOpt dm;
    dm.mask = true;
    expect_mla(1, 1, 6, 4, 1, 16, 8, dm, 5e-4f, 3e-3f, "mla decode mask");
    expect_mla(1, 1, 300, 4, 1, 512, 64, {}, 1e-3f, 5e-3f, "mla decode wide value");
    // Dqk 192 by Dv 64 in half falls off the tensor tile's instantiation list
    // onto the register-blocked one at its 16-key V slice -- eight values a
    // thread, the width the two-vector staging has to fill.
    MlaOpt deep;
    deep.absorbed = false;
    deep.vdim = 64;
    deep.dt = DataType::f16;
    expect_mla(1, 40, 40, 4, 2, 128, 64, deep, kF16AccumTol, 5e-2f, "mla deep f16");
}

NNOPS_TEST(cuda_gqa_quantize_kv_matches_cpu) {
    // Dynamic int8 K/V on the explicit form: above the flash threshold, an
    // f16 query and a 64x64 head pair the CUDA integer tile carries.
    AttentionAttributes attrs;
    attrs.num_heads = 4;
    attrs.kv_num_heads = 2;
    attrs.quantize_kv = true;
    auto in = build_explicit({1, 256, 4 * 64}, 256, 4, 2, ExplicitOpt{}, DataType::f16, 101);
    run_op_close(test::attention_op(attrs, /*causal=*/false), in, 5e-2f, 5e-2f,
                 "quantize_kv f16");
}

NNOPS_TEST(cuda_gqa_negative_scale_matches_cpu) {
    AttentionAttributes attrs;
    attrs.num_heads = 4;
    attrs.kv_num_heads = 2;
    attrs.scale = -0.125f;
    auto in = build_explicit({1, 8, 4 * 16}, 8, 4, 2, ExplicitOpt{}, DataType::f32, 103);
    run_op_close(test::attention_op(attrs, /*causal=*/false), in, 1e-4f, 1e-3f,
                 "negative scale");
}
}  // namespace cuda_merged_merged_attention
#endif  // NNOPS_HAS_CUDA
