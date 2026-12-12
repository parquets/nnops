/// @file test_cuda_moe.cpp
/// @brief CUDA MoE against the CPU backend on the same inputs.
///
/// The CPU route is the oracle: the router scoring, the top-K tie-break, the
/// renormalization and scaling, the three gated layouts and the phase-B mixing
/// all have one definition there, and a difference on the device is a bug. The
/// device's route order differs (the slot cursor is atomic), so the comparison is
/// on the mixed result rather than on the route table.
///
/// Only compiled under NNOPS_HAS_CUDA.

#include "nnops/core/compute_context.hpp"
#include "nnops/detail/half.hpp"
#include "nnops/detail/q4.hpp"
#include "nnops/ops/linear.hpp"
#include "nnops/ops/moe.hpp"

#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/cuda_test_helper.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#ifdef NNOPS_HAS_CUDA

using namespace nnops;
using namespace nnops::test;

namespace {

/// The MoE call in the fixed-arity shape cpu_run_fn/cuda_run_fn take.
auto moe_call(const MoEAttributes& attrs)
{
    return [attrs](TensorView& o, std::span<const TensorView> v,
                   const ComputeContext& c) {
        MoEInputs in;
        const auto at = [v](size_t i) { return i < v.size() ? v[i] : TensorView{}; };
        in.input               = at(0);
        in.router_probs        = at(1);
        in.fc1_experts_weights = at(2);
        in.fc1_experts_bias    = at(3);
        in.fc2_experts_weights = at(4);
        in.fc2_experts_bias    = at(5);
        in.fc3_experts_weights = at(6);
        in.fc3_experts_bias    = at(7);
        in.router_weights      = at(8);
        return moe(attrs, o, in, c);
    };
}

/// One problem: the shapes, the nine host buffers, and which optionals are
/// supplied. Weights may be Q4_1 blocks instead of the activation dtype.
struct MoeProblem {
    int64_t T = 4, H = 8, E = 2, I = 8;
    DataType dtype = DataType::f32;
    bool padded = true;  ///< activations, biases and the router

    HostTensor input, router, fc1w, fc1b, fc2w, fc2b, fc3w, fc3b, rw;
    bool has_fc1b = true, has_fc2b = true, has_fc3w = false, has_fc3b = false, has_rw = false;

    void build(uint64_t seed = 1, bool with_fc3 = false)
    {
        has_fc3w = with_fc3;
        has_fc3b = with_fc3;

        input   = make_host_random(std::vector<int64_t>{T, H}, dtype, padded, seed + 1);
        router  = make_host_random(std::vector<int64_t>{T, E}, dtype, padded, seed + 2);
        fc1w    = make_host_random(std::vector<int64_t>{E, I, H}, dtype, padded, seed + 3);
        fc1b    = make_host_random(std::vector<int64_t>{E, I}, dtype, false, seed + 4);
        fc2w    = make_host_random(std::vector<int64_t>{E, H, I}, dtype, padded, seed + 5);
        fc2b    = make_host_random(std::vector<int64_t>{E, H}, dtype, false, seed + 6);
        fc3w    = make_host_random(std::vector<int64_t>{E, I, H}, dtype, padded, seed + 7);
        fc3b    = make_host_random(std::vector<int64_t>{E, I}, dtype, false, seed + 8);
        rw      = make_host_random(std::vector<int64_t>{T, E}, dtype, padded, seed + 9);
    }

    /// Fuse gate and value into one 2I-wide fc1 row — the Interleaved/Block
    /// layouts — and drop fc3.
    void fuse_swiglu(uint64_t seed)
    {
        fc1w = make_host_random(std::vector<int64_t>{E, 2 * I, H}, dtype, padded, seed + 3);
        fc1b = make_host_random(std::vector<int64_t>{E, 2 * I}, dtype, false, seed + 4);
        has_fc3w = false;
        has_fc3b = false;
    }

    /// Q4_1 blocks for the three expert weights; the CPU route decodes the same
    /// bytes, so both sides see one weight.
    void quantize_weights(uint64_t seed)
    {
        fc1w = make_host_q4(std::vector<int64_t>{E, I, H}, DataType::q4_1, seed + 3);
        fc2w = make_host_q4(std::vector<int64_t>{E, H, I}, DataType::q4_1, seed + 5);
        if (has_fc3w) {
            fc3w = make_host_q4(std::vector<int64_t>{E, I, H}, DataType::q4_1, seed + 7);
        }
    }

    /// The nine slots as views; an absent optional is an empty view.
    std::vector<TensorView> views() const
    {
        std::vector<TensorView> v(9);
        v[0] = input.view;
        v[1] = router.view;
        v[2] = fc1w.view;
        if (has_fc1b) { v[3] = fc1b.view; }
        v[4] = fc2w.view;
        if (has_fc2b) { v[5] = fc2b.view; }
        if (has_fc3w) { v[6] = fc3w.view; }
        if (has_fc3b) { v[7] = fc3b.view; }
        if (has_rw) { v[8] = rw.view; }
        return v;
    }

    /// The same nine slots as host buffers (nullptr = absent), for upload.
    const HostTensor* slot(size_t i) const
    {
        switch (i) {
        case 0: return &input;
        case 1: return &router;
        case 2: return &fc1w;
        case 3: return has_fc1b ? &fc1b : nullptr;
        case 4: return &fc2w;
        case 5: return has_fc2b ? &fc2b : nullptr;
        case 6: return has_fc3w ? &fc3w : nullptr;
        case 7: return has_fc3b ? &fc3b : nullptr;
        case 8: return has_rw ? &rw : nullptr;
        default: return nullptr;
        }
    }
};

/// Run the CPU oracle and the device route on the same inputs and compare.
void expect_matches_cpu(MoeProblem& p, const MoEAttributes& attrs, const char* what,
                        float tol_abs = 1e-4f, float tol_rel = 1e-4f)
{
    const std::vector<TensorView> ins = p.views();

    HostTensor ref = make_host_zeroed(p.input.view.shape_span(), p.dtype, false);
    cpu_run_fn(moe_call(attrs), ref.view, ins);

    std::vector<DeviceTensor> dins(9);
    std::vector<TensorView> dviews(9);
    for (size_t i = 0; i < 9; ++i) {
        const HostTensor* h = p.slot(i);
        if (h != nullptr) {
            dins[i] = to_device(*h);
            dviews[i] = dins[i].view;
        }
    }

    HostTensor got = make_host_zeroed(p.input.view.shape_span(), p.dtype, false);
    DeviceTensor dout = alloc_like(got.view, got);
    cuda_run_fn(moe_call(attrs), dout.view, dviews);
    from_device(dout, got);

    expect_same(got, ref, tol_abs, tol_rel, what);
}

void expect_f16_matches_cpu(MoeProblem& p, const MoEAttributes& attrs, const char* what)
{
    expect_matches_cpu(p, attrs, what, nnops::test::kF16AccumTol, 2e-2f);
}

}  // anonymous namespace

// ============================================================
// Routing and the plain expert FFN
// ============================================================

NNOPS_TEST(cuda_moe_f32_small)
{
    MoeProblem p;
    p.T = 3; p.H = 4; p.E = 2; p.I = 4;
    p.build(11);

    MoEAttributes attrs;
    attrs.k = 1;
    attrs.activation = MoEActivation::Silu;
    expect_matches_cpu(p, attrs, "cuda_moe_f32_small");
}

// Large enough that the per-expert products take the tiled engine.
NNOPS_TEST(cuda_moe_f32_tiled)
{
    MoeProblem p;
    p.T = 64; p.H = 128; p.E = 8; p.I = 256;
    p.build(21);

    MoEAttributes attrs;
    attrs.k = 2;
    attrs.activation = MoEActivation::Silu;
    expect_matches_cpu(p, attrs, "cuda_moe_f32_tiled");
}

NNOPS_TEST(cuda_moe_no_biases)
{
    MoeProblem p;
    p.T = 8; p.H = 16; p.E = 4; p.I = 16;
    p.build(31);
    p.has_fc1b = false;
    p.has_fc2b = false;

    MoEAttributes attrs;
    attrs.k = 2;
    expect_matches_cpu(p, attrs, "cuda_moe_no_biases");
}

NNOPS_TEST(cuda_moe_fc2_bias_only)
{
    MoeProblem p;
    p.T = 6; p.H = 16; p.E = 3; p.I = 16;
    p.build(41);
    p.has_fc1b = false;

    MoEAttributes attrs;
    attrs.k = 2;
    expect_matches_cpu(p, attrs, "cuda_moe_fc2_bias_only");
}

NNOPS_TEST(cuda_moe_activations)
{
    const MoEActivation acts[] = {MoEActivation::Relu, MoEActivation::Gelu,
                                  MoEActivation::Silu, MoEActivation::Identity};
    const char* names[] = {"relu", "gelu", "silu", "identity"};
    for (int i = 0; i < 4; ++i) {
        MoeProblem p;
        p.T = 9; p.H = 16; p.E = 3; p.I = 16;
        p.build(static_cast<uint64_t>(100 + i));

        MoEAttributes attrs;
        attrs.k = 2;
        attrs.activation = acts[i];
        expect_matches_cpu(p, attrs, names[i]);
    }
}

// ============================================================
// Router
// ============================================================

NNOPS_TEST(cuda_moe_router_gating)
{
    const MoERouterGating modes[] = {MoERouterGating::Softmax, MoERouterGating::Sigmoid,
                                     MoERouterGating::SqrtSoftplus};
    const char* names[] = {"softmax", "sigmoid", "sqrt_softplus"};
    for (int i = 0; i < 3; ++i) {
        MoeProblem p;
        p.T = 12; p.H = 16; p.E = 4; p.I = 16;
        p.build(61);

        MoEAttributes attrs;
        attrs.k = 2;
        attrs.router_gating = modes[i];
        expect_matches_cpu(p, attrs, names[i]);
    }
}

NNOPS_TEST(cuda_moe_normalize_and_scale)
{
    // DeepSeek-V3's combination: sigmoid scoring, renormalized top-K, then 2.5.
    MoeProblem p;
    p.T = 12; p.H = 16; p.E = 8; p.I = 16;
    p.build(101);

    MoEAttributes attrs;
    attrs.k = 2;
    attrs.router_gating = MoERouterGating::Sigmoid;
    attrs.normalize_routing_weights = true;
    attrs.routed_scaling_factor = 2.5f;
    expect_matches_cpu(p, attrs, "cuda_moe sigmoid+normalize+scale");
}

NNOPS_TEST(cuda_moe_router_weights)
{
    MoeProblem p;
    p.T = 10; p.H = 16; p.E = 4; p.I = 16;
    p.build(81);
    p.has_rw = true;
    XorShift128 rng(999);
    rng.fill_float(reinterpret_cast<float*>(p.rw.bytes.data()), p.rw.view.numel(), 0.1f, 0.6f);

    MoEAttributes attrs;
    attrs.k = 2;
    expect_matches_cpu(p, attrs, "cuda_moe router_weights");

    attrs.normalize_routing_weights = true;
    expect_matches_cpu(p, attrs, "cuda_moe router_weights + normalize");
}

// Identical experts and logits: the tie must go to the lower index on the device
// too, which the separate weight table turns into an observable output scale.
NNOPS_TEST(cuda_moe_tie_break)
{
    MoeProblem p;
    p.T = 6; p.H = 8; p.E = 2; p.I = 8;
    p.build(401);
    p.has_rw = true;

    const auto copy_expert = [](HostTensor& h, int64_t per_expert) {
        auto* f = reinterpret_cast<float*>(h.bytes.data());
        std::copy_n(f, static_cast<size_t>(per_expert), f + per_expert);
    };
    copy_expert(p.fc1w, p.I * p.H);
    copy_expert(p.fc1b, p.I);
    copy_expert(p.fc2w, p.H * p.I);
    copy_expert(p.fc2b, p.H);
    std::fill(p.router.bytes.begin(), p.router.bytes.end(), std::byte{0});

    auto* rwf = reinterpret_cast<float*>(p.rw.bytes.data());
    for (int64_t t = 0; t < p.T; ++t) {
        rwf[t * 2 + 0] = 1.0f;
        rwf[t * 2 + 1] = 2.0f;
    }

    MoEAttributes attrs;
    attrs.k = 1;
    expect_matches_cpu(p, attrs, "cuda_moe tie-break");
}

// Every token routed to expert 0; the empty experts must be skipped rather than
// launched at size zero.
NNOPS_TEST(cuda_moe_empty_experts)
{
    MoeProblem p;
    p.T = 16; p.H = 16; p.E = 4; p.I = 16;
    p.padded = false;
    p.build(301);
    auto* r = reinterpret_cast<float*>(p.router.bytes.data());
    for (int64_t t = 0; t < p.T; ++t) {
        for (int64_t e = 0; e < p.E; ++e) {
            r[t * p.E + e] = (e == 0) ? 20.0f : -20.0f;
        }
    }

    MoEAttributes attrs;
    attrs.k = 1;
    expect_matches_cpu(p, attrs, "cuda_moe empty experts");
}

// ============================================================
// Gated experts
// ============================================================

NNOPS_TEST(cuda_moe_swiglu)
{
    const SwiGLULayout layouts[] = {SwiGLULayout::Separate, SwiGLULayout::Interleaved,
                                    SwiGLULayout::Block};
    const char* names[] = {"separate", "interleaved", "block"};
    for (int i = 0; i < 3; ++i) {
        MoeProblem p;
        p.T = 12; p.H = 16; p.E = 4; p.I = 24;
        p.build(211, /*with_fc3=*/i == 0);
        if (i != 0) {
            p.fuse_swiglu(211);
        }

        MoEAttributes attrs;
        attrs.k = 2;
        attrs.activation = MoEActivation::SwiGLU;
        attrs.swiglu_layout = layouts[i];
        attrs.normalize_routing_weights = true;
        expect_matches_cpu(p, attrs, (std::string("cuda_moe swiglu ") + names[i]).c_str());

        attrs.activation_alpha = 1.702f;
        attrs.activation_beta = 1.0f;
        attrs.swiglu_limit = 7.0f;
        expect_matches_cpu(p, attrs, (std::string("cuda_moe swiglu ") + names[i] +
                                     " gpt-oss").c_str());
    }
}

NNOPS_TEST(cuda_moe_geglu)
{
    const SwiGLULayout layouts[] = {SwiGLULayout::Separate, SwiGLULayout::Interleaved,
                                    SwiGLULayout::Block};
    const char* names[] = {"separate", "interleaved", "block"};
    for (int i = 0; i < 3; ++i) {
        MoeProblem p;
        p.T = 12; p.H = 16; p.E = 4; p.I = 24;
        p.build(221, /*with_fc3=*/i == 0);
        if (i != 0) {
            p.fuse_swiglu(221);
        }

        MoEAttributes attrs;
        attrs.k = 2;
        attrs.activation = MoEActivation::GeGLU;
        attrs.swiglu_layout = layouts[i];
        attrs.activation_beta = 0.5f;
        attrs.swiglu_limit = 7.0f;
        expect_matches_cpu(p, attrs, (std::string("cuda_moe geglu ") + names[i]).c_str());
    }
}

// ============================================================
// f16, rank-3 inputs, block-packed weights
// ============================================================

NNOPS_TEST(cuda_moe_f16)
{
    MoeProblem p;
    p.T = 8; p.H = 32; p.E = 4; p.I = 32;
    p.dtype = DataType::f16;
    p.build(701);

    MoEAttributes attrs;
    attrs.k = 2;
    attrs.activation = MoEActivation::Silu;
    expect_f16_matches_cpu(p, attrs, "cuda_moe f16");

    MoEAttributes gated = attrs;
    gated.activation = MoEActivation::SwiGLU;
    gated.swiglu_layout = SwiGLULayout::Block;
    p.fuse_swiglu(701);
    expect_f16_matches_cpu(p, gated, "cuda_moe f16 swiglu block");
}

NNOPS_TEST(cuda_moe_rank3_input)
{
    // The leading axes only multiply the token count; the router keeps one row
    // per token and the output keeps the input's rank.
    MoeProblem p;
    p.T = 8; p.H = 16; p.E = 4; p.I = 16;
    p.build(501);
    HostTensor in = make_host_random(std::vector<int64_t>{2, 4, p.H}, p.dtype, p.padded, 501);
    p.input = std::move(in);

    MoEAttributes attrs;
    attrs.k = 2;
    expect_matches_cpu(p, attrs, "cuda_moe rank3 input");
}

// A long f16 reduction: from K = 768 up the f16 accumulator's running sum is
// cut in half and the two halves are summed in f32, which is the dense engine's
// own accuracy bound. K here is 1024.
NNOPS_TEST(cuda_moe_f16_long_k)
{
    MoeProblem p;
    p.T = 32; p.H = 1024; p.E = 4; p.I = 1024;
    p.dtype = DataType::f16;
    p.build(901);

    // The f16 running sum rounds every step, so a K = 1024 product carries the
    // engine's documented error (about 1e-4 a k step); the cut at half the
    // reduction halves it, and the budget is sized for what remains -- doubled
    // again for the gated chain, which multiplies two such sums.
    const float tol = std::max(nnops::test::kF16AccumTol, 1.6e-4f * 1024.0f);

    MoEAttributes attrs;
    attrs.k = 2;
    attrs.activation = MoEActivation::Silu;
    expect_matches_cpu(p, attrs, "cuda_moe f16 long k", tol, 2e-2f);

    // The same through the gated Block layout, whose FC2 reads a 2I-wide row.
    MoEAttributes gated = attrs;
    gated.activation = MoEActivation::SwiGLU;
    gated.swiglu_layout = SwiGLULayout::Block;
    p.fuse_swiglu(901);
    expect_matches_cpu(p, gated, "cuda_moe f16 long k swiglu", tol, 2e-2f);
}

// The deep row's chunk fold: a full 128 rows an expert, so the pipelined tile
// writes its fold plane at half the reduction. Checked against the CPU like the
// split path above.
NNOPS_TEST(cuda_moe_f16_fold_deep)
{
    MoeProblem p;
    p.T = 512; p.H = 1024; p.E = 4; p.I = 1024;
    p.dtype = DataType::f16;
    p.build(921);

    const float tol = std::max(nnops::test::kF16AccumTol, 1.6e-4f * 1024.0f);
    MoEAttributes attrs;
    attrs.k = 2;
    attrs.activation = MoEActivation::Silu;
    expect_matches_cpu(p, attrs, "cuda_moe f16 fold deep", tol, 2e-2f);
}

NNOPS_TEST(cuda_moe_q4_1_f16)
{
    MoeProblem p;
    p.T = 8; p.H = 64; p.E = 2; p.I = 96;
    p.dtype = DataType::f16;
    p.build(802);
    p.quantize_weights(802);

    MoEAttributes attrs;
    attrs.k = 2;
    attrs.activation = MoEActivation::Silu;
    expect_f16_matches_cpu(p, attrs, "cuda_moe q4_1");
}

#endif  // NNOPS_HAS_CUDA
