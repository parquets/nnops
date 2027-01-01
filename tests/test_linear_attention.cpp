/// @file test_linear_attention.cpp
/// @brief Unit tests for the LinearAttention operator.
///
/// The SIMD kernel is checked against `reference::linear_attention_ref`, which
/// lives in its own translation unit and shares no code with it — so agreement
/// is evidence about the math rather than about a shared bug. On top of that sit
/// a hand-computed case, invariants (incremental decoding, conv causality, the
/// decay/gate semantics), an f16 case, and a genuinely threaded run.
///
/// Two things the tests pin that a kernel-vs-reference compare cannot:
///  - Optional input slots are positional: conv_w is index 4, beta is index 5.
///    A beta supplied in the fifth slot is read as conv taps, and both sides
///    misread the list identically, so the compare still passes.
///  - outputs[1] (the state) is read, then overwritten in place; decoding one
///    token at a time (each call S == 1) is what pins the in-place update.
///
/// The absolute tolerance is what decides near zero: the delta step subtracts
/// two nearly equal quantities (`v[j] - r[j]`), so a near-zero entry carries an
/// absolute error set by the magnitude of the terms that cancelled — ~eps times
/// the largest state entry, not eps times its own. A problem whose state grows
/// past order 1 therefore needs a looser atol.

#include "nnops/ops/linear_attention.hpp"
#include "ops/validate_api.hpp"
#include "detail/bench_knobs.hpp"
#include "common/test_harness.hpp"
#include "common/cpu_pool.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"
#include "common/test_helpers.hpp"

#include <atomic>
#include <cmath>
#include <cstring>
#include <span>
#include <string>
#include <thread>
#include <vector>
#include "nnops/detail/half.hpp"
#include "common/cuda_test_helper.hpp"
#ifdef NNOPS_HAS_CUDA
#include "backend/cuda/attention/linear_attention_wy_host.hpp"
#endif
#ifdef NNOPS_HAS_CUDA
#include "backend/cuda/attention/linear_attention_wy_host.hpp"
#endif
#include "common/cuda_test_helper.hpp"
#include "common/cuda_test_helper.hpp"

using namespace nnops;

namespace {

LinearAttentionInputs la_inputs(std::span<const TensorView> in)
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

std::vector<TensorDesc> la_desc(const LinearAttentionAttributes& attrs,
                                std::span<const TensorDesc> inputs)
{
    TensorDesc out, state;
    if (!is_ok(linear_attention_output_desc(attrs, inputs, out, state))) {
        return {};
    }
    return {out, state};
}

Status la_run(const LinearAttentionAttributes& attrs, std::span<TensorView> outs,
              std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return linear_attention(attrs, outs[0], outs[1], la_inputs(inputs), ctx);
}

}  // namespace


// Test-local declaration; the reference is defined in its own translation unit.
namespace nnops::backend::cpu::reference {
void linear_attention_ref(const LinearAttentionAttributes& attrs,
                          std::span<TensorView> outputs,
                          std::span<const TensorView> inputs,
                          const ComputeContext& ctx);
}

// Minimal fixed-size pool exposing a CpuBackend; items in [begin, end) are
// claimed via an atomic counter. Without it the op only ever runs through the
// default ComputeContext, whose `run()` is sequential — the parallel path would
// never execute.
using nnops::test::SimplePool;

namespace {

using nnops::backend::cpu::half;
using nnops::test::XorShift128;

// ============================================================
// Problem setup
// ============================================================

inline TensorView f32_view(std::vector<float>& buf, const std::vector<int64_t>& shape) {
    return TensorView(std::span<const int64_t>(shape.data(), shape.size()),
                      DataType::f32, buf.data(), TensorLayout::Dense);
}

inline TensorView f16_view(std::vector<half>& buf, const std::vector<int64_t>& shape) {
    return TensorView(std::span<const int64_t>(shape.data(), shape.size()),
                      DataType::f16, buf.data(), TensorLayout::Dense);
}

/// Attributes, input buffers and initial state for one problem; shapes derive
/// from (B, H_q, H_k, H_v, S, Dk, Dv). H_v / Dv of 0 mean "same as H_kv / Dk",
/// which is the plain Gated Delta Net.
struct Problem {
    LinearAttentionAttributes attrs;
    int64_t B = 1, H = 1, H_kv = 1, S = 4, D = 8;
    int64_t H_v = 0;         // value heads; 0 -> H_kv
    int64_t D_v = 0;         // value width; 0 -> D
    int64_t CK = 0;          // convolution taps; 0 => the conv weights are absent
    bool has_beta = false;

    std::vector<float> q, k, v, gate, conv_w, beta, state0;

    int64_t hv() const { return H_v > 0 ? H_v : H_kv; }
    int64_t dv() const { return D_v > 0 ? D_v : D; }

    std::vector<int64_t> sh_q()  const { return {B, H, S, D}; }
    std::vector<int64_t> sh_o()  const { return {B, H, S, dv()}; }
    std::vector<int64_t> sh_k()  const { return {B, H_kv, S, D}; }
    std::vector<int64_t> sh_v()  const { return {B, hv(), S, dv()}; }
    std::vector<int64_t> sh_g()  const { return {B, hv(), S, D}; }
    std::vector<int64_t> sh_st() const { return {B, hv(), D, dv()}; }
    std::vector<int64_t> sh_cw() const { return {(H + H_kv) * D + hv() * dv(), 1, CK}; }
    std::vector<int64_t> sh_bt() const { return {B, hv(), S}; }
};

void fill(std::vector<float>& buf, int64_t n, float lo, float hi, uint64_t seed) {
    buf.assign(static_cast<size_t>(n), 0.0f);
    XorShift128 rng(seed);
    rng.fill_float(buf.data(), n, lo, hi);
}

/// Random problem. `gate_lo/hi` bound the gate, which the kernel exponentiates:
/// [-2, 0] gives decay factors around [0.14, 1].
Problem make_problem(LinearAttentionAttributes attrs, int64_t B, int64_t H, int64_t H_kv,
                     int64_t S, int64_t D, int64_t CK = 0, bool has_beta = false,
                     float gate_lo = -2.0f, float gate_hi = 0.0f, uint64_t seed = 7,
                     int64_t H_v = 0, int64_t D_v = 0)
{
    Problem p;
    p.attrs = attrs;
    p.B = B; p.H = H; p.H_kv = H_kv; p.S = S; p.D = D;
    p.H_v = H_v; p.D_v = D_v;
    p.CK = CK; p.has_beta = has_beta;

    const int64_t hv = p.hv(), dv = p.dv();
    fill(p.q, B * H * S * D, -1.0f, 1.0f, seed + 1);
    fill(p.k, B * H_kv * S * D, -1.0f, 1.0f, seed + 2);
    fill(p.v, B * hv * S * dv, -1.0f, 1.0f, seed + 3);
    fill(p.gate, B * hv * S * D, gate_lo, gate_hi, seed + 4);
    fill(p.state0, B * hv * D * dv, -1.0f, 1.0f, seed + 5);
    if (CK > 0) {
        fill(p.conv_w, ((H + H_kv) * D + hv * dv) * CK, -0.5f, 0.5f, seed + 6);
    }
    if (has_beta) {
        fill(p.beta, B * hv * S, 0.0f, 1.0f, seed + 7);
    }
    return p;
}

struct Result {
    std::vector<float> out, state;
};

/// Run the problem through either the optimized kernel or the reference.
Result run(Problem& p, bool use_reference, const ComputeContext& ctx = {})
{
    const auto sq = p.sh_q(), so = p.sh_o(), sk = p.sh_k(),
               sv = p.sh_v(), sg = p.sh_g(), sst = p.sh_st();

    Result r;
    r.out.assign(static_cast<size_t>(p.B * p.H * p.S * p.dv()), 0.0f);
    r.state = p.state0;   // State is read, then overwritten in place

    TensorView q  = f32_view(p.q, sq);
    TensorView k  = f32_view(p.k, sk);
    TensorView v  = f32_view(p.v, sv);
    TensorView g  = f32_view(p.gate, sg);
    TensorView o  = f32_view(r.out, so);
    TensorView st = f32_view(r.state, sst);

    std::vector<TensorView> outputs = {o, st};
    std::vector<TensorView> ins = {q, k, v, g};
    // Optional slots are positional (conv_w is 4, beta is 5), so conv_w must be
    // occupied — by an empty view — whenever beta is supplied.
    TensorView cw, bt;
    if (p.CK > 0) { cw = f32_view(p.conv_w, p.sh_cw()); }
    if (p.CK > 0 || p.has_beta) { ins.push_back(cw); }
    if (p.has_beta) {
        bt = f32_view(p.beta, p.sh_bt());
        ins.push_back(bt);
    }

    if (use_reference) {
        nnops::backend::cpu::reference::linear_attention_ref(p.attrs, outputs, ins, ctx);
    } else {
        la_run(p.attrs, outputs, ins, ctx);
    }
    return r;
}

/// Kernel vs reference on the same data, for both outputs. `atol` is absolute;
/// see the file header for why that is the meaningful measure here.
void expect_kernel_matches_reference(Problem& p, const ComputeContext& ctx = {},
                                     const std::string& what = "linear_attention",
                                     float atol = 1e-6f)
{
    Result want = run(p, /*use_reference=*/true);
    Result got  = run(p, /*use_reference=*/false, ctx);

    const auto so = p.sh_o(), sst = p.sh_st();
    {
        TensorView gv = f32_view(got.out, so);
        TensorView wv = f32_view(want.out, so);
        if (!test::allclose(gv, wv, 1e-4f, atol)) {
            std::cerr << "  [" << what << "] output max_abs_diff = "
                      << test::max_diff(gv, wv) << "\n";
        }
        NNOPS_EXPECT_TRUE(test::allclose(gv, wv, 1e-4f, atol));
    }
    {
        TensorView gv = f32_view(got.state, sst);
        TensorView wv = f32_view(want.state, sst);
        if (!test::allclose(gv, wv, 1e-4f, atol)) {
            std::cerr << "  [" << what << "] state max_abs_diff = "
                      << test::max_diff(gv, wv) << "\n";
        }
        NNOPS_EXPECT_TRUE(test::allclose(gv, wv, 1e-4f, atol));
    }
}

}  // anonymous namespace

// ============================================================
// Operator creation and attributes
// ============================================================

NNOPS_TEST(linear_attention_default_attrs) {
    LinearAttentionAttributes attrs;
    NNOPS_EXPECT_EQ(attrs.head_dim, int64_t(64));
    NNOPS_EXPECT_EQ(attrs.num_heads, int64_t(8));
    NNOPS_EXPECT_EQ(attrs.num_kv_heads, int64_t(0));
    NNOPS_EXPECT_NEAR(attrs.scale, 0.0f, 1e-6f);
    NNOPS_EXPECT_EQ(attrs.conv_kernel_size, int64_t(4));
}

// ============================================================
// Shape inference
// ============================================================

NNOPS_TEST(linear_attention_shape_inference) {
    LinearAttentionAttributes attrs;
    attrs.head_dim = 64;
    attrs.num_heads = 4;
    attrs.num_kv_heads = 2;

    // Q: [B=1, H=4, S=1, D=64]
    TensorDesc q_desc;
    q_desc.rank = 4;
    q_desc.dims = {1, 4, 1, 64};
    q_desc.dtype = DataType::f32;
    q_desc.layout = TensorLayout::Dense;

    // K: [B=1, H_kv=2, S=1, D=64]
    TensorDesc k_desc;
    k_desc.rank = 4;
    k_desc.dims = {1, 2, 1, 64};
    k_desc.dtype = DataType::f32;
    k_desc.layout = TensorLayout::Dense;

    // V: same as K
    TensorDesc v_desc = k_desc;

    // Gate: [B=1, H_kv=2, S=1, D=64] — per *kv* head, not per query head. Under
    // GQA several query heads share one recurrent state, so they must share one
    // decay too; a per-query-head gate would be ambiguous.
    TensorDesc g_desc = k_desc;

    // 4 inputs: Q, K, V, Gate (State is in outputs, not inputs)
    const TensorDesc desc_arr[] = {q_desc, k_desc, v_desc, g_desc};
    auto descs = la_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs.size(), size_t(2));

    // outputs[0] = Output, same shape as Q
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(4));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(1));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(4));
    NNOPS_EXPECT_EQ(descs[0].dims[2], int64_t(1));
    NNOPS_EXPECT_EQ(descs[0].dims[3], int64_t(64));
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);

    // outputs[1] = State [B=1, H_kv=2, D=64, D=64]
    NNOPS_EXPECT_EQ(descs[1].rank, int64_t(4));
    NNOPS_EXPECT_EQ(descs[1].dims[0], int64_t(1));
    NNOPS_EXPECT_EQ(descs[1].dims[1], int64_t(2));
    NNOPS_EXPECT_EQ(descs[1].dims[2], int64_t(64));
    NNOPS_EXPECT_EQ(descs[1].dims[3], int64_t(64));
    NNOPS_EXPECT_EQ(descs[1].dtype, DataType::f32);
}

// ============================================================
// Hand-computed case — pins the whole pipeline
// ============================================================
//
// B = H = H_kv = 1, D = 2, S = 2, no conv, no beta (=> 1.0), gate = 0 (no
// decay), scale = 1, initial state = 0.
//
//   q0 = [1, 1]  k0 = [1, 2]  v0 = [3, 4]
//   q1 = [1, 0]  k1 = [1, 1]  v1 = [1, 0]
//
// t = 0: r = 0, so d = v0 and S = k0 (x) v0 = [[3, 4], [6, 8]];
//        o0 = q0 . S = [9, 12].
// t = 1: r = S[0] + S[1] = [9, 12], d = v1 - r = [-8, -12];
//        S += k1 (x) d = [[-5, -8], [-2, -4]], o1 = q1 . S = [-5, -8].
//
// d != v at t = 1, so a kernel that dropped the (V - K@S) correction would
// produce o1 = [1, 0] and be caught.

NNOPS_TEST(linear_attention_hand_computed) {
    Problem p;
    p.attrs.scale = 1.0f;   // fixed scale keeps the expected values exact
    p.attrs.num_heads = 1;
    p.attrs.num_kv_heads = 1;
    p.B = 1; p.H = 1; p.H_kv = 1; p.S = 2; p.D = 2;
    p.CK = 0;

    p.q = {1.0f, 1.0f,  1.0f, 0.0f};   // [B,H,S,D]
    p.k = {1.0f, 2.0f,  1.0f, 1.0f};
    p.v = {3.0f, 4.0f,  1.0f, 0.0f};
    p.gate = {0.0f, 0.0f,  0.0f, 0.0f};
    p.state0.assign(4, 0.0f);

    const std::vector<float> want_out   = {9.0f, 12.0f,  -5.0f, -8.0f};
    const std::vector<float> want_state = {-5.0f, -8.0f,  -2.0f, -4.0f};

    Result got  = run(p, /*use_reference=*/false);
    Result ref  = run(p, /*use_reference=*/true);

    for (size_t i = 0; i < want_out.size(); ++i) {
        NNOPS_EXPECT_NEAR(got.out[i], want_out[i], 1e-5f);
        NNOPS_EXPECT_NEAR(ref.out[i], want_out[i], 1e-5f);
    }
    for (size_t i = 0; i < want_state.size(); ++i) {
        NNOPS_EXPECT_NEAR(got.state[i], want_state[i], 1e-5f);
        NNOPS_EXPECT_NEAR(ref.state[i], want_state[i], 1e-5f);
    }
}

// ============================================================
// Kernel vs reference (f32)
// ============================================================

NNOPS_TEST(linear_attention_matches_reference_basic) {
    // No GQA; S is long enough for the state to stop being dominated by state0.
    LinearAttentionAttributes a;
    a.head_dim = 16; a.num_heads = 2; a.num_kv_heads = 2;
    Problem p = make_problem(a, /*B=*/2, /*H=*/2, /*H_kv=*/2, /*S=*/6, /*D=*/16);
    expect_kernel_matches_reference(p, {}, "basic");
}

NNOPS_TEST(linear_attention_matches_reference_gqa) {
    // 4 query heads over 2 kv heads: each group reads one state and one shared
    // per-kv-head gate.
    LinearAttentionAttributes a;
    a.head_dim = 32; a.num_heads = 4; a.num_kv_heads = 2;
    Problem p = make_problem(a, /*B=*/2, /*H=*/4, /*H_kv=*/2, /*S=*/5, /*D=*/32);
    expect_kernel_matches_reference(p, {}, "gqa");
}

NNOPS_TEST(linear_attention_matches_reference_odd_head_dim) {
    // D = 100 is not a multiple of the SIMD lane count (8), so this exercises
    // the scalar tails in every vectorized stage.
    LinearAttentionAttributes a;
    a.head_dim = 100; a.num_heads = 3; a.num_kv_heads = 3;
    Problem p = make_problem(a, /*B=*/1, /*H=*/3, /*H_kv=*/3, /*S=*/4, /*D=*/100);
    // Reordered accumulation (vector blocks of eight, then a scalar tail, on top
    // of fma-vs-mul-add) and a state that grows past order 1: the absolute error
    // scales with the state, so 1e-4 — still far too tight to hide a real
    // indexing or recurrence error.
    expect_kernel_matches_reference(p, {}, "odd_head_dim", 1e-4f);
}

NNOPS_TEST(linear_attention_matches_reference_head_dim_one) {
    // Degenerate D = 1: the state is a 1x1 scalar, every vector tail runs.
    LinearAttentionAttributes a;
    a.head_dim = 1; a.num_heads = 2; a.num_kv_heads = 2;
    Problem p = make_problem(a, /*B=*/1, /*H=*/2, /*H_kv=*/2, /*S=*/3, /*D=*/1);
    expect_kernel_matches_reference(p, {}, "head_dim_one");
}

NNOPS_TEST(linear_attention_matches_reference_with_conv) {
    // Causal depthwise conv1d over the packed Q | K | V channels.
    LinearAttentionAttributes a;
    a.head_dim = 16; a.num_heads = 4; a.num_kv_heads = 2;
    a.conv_kernel_size = 4;
    Problem p = make_problem(a, /*B=*/1, /*H=*/4, /*H_kv=*/2, /*S=*/7, /*D=*/16,
                             /*CK=*/4);
    expect_kernel_matches_reference(p, {}, "conv");
}

NNOPS_TEST(linear_attention_matches_reference_with_beta) {
    // Explicit per-token update rate in place of the default 1.0.
    LinearAttentionAttributes a;
    a.head_dim = 16; a.num_heads = 2; a.num_kv_heads = 2;
    Problem p = make_problem(a, /*B=*/2, /*H=*/2, /*H_kv=*/2, /*S=*/5, /*D=*/16,
                             /*CK=*/0, /*has_beta=*/true);
    expect_kernel_matches_reference(p, {}, "beta");
}

NNOPS_TEST(linear_attention_matches_reference_conv_and_beta) {
    LinearAttentionAttributes a;
    a.head_dim = 24; a.num_heads = 4; a.num_kv_heads = 2;
    a.conv_kernel_size = 3;
    Problem p = make_problem(a, /*B=*/2, /*H=*/4, /*H_kv=*/2, /*S=*/6, /*D=*/24,
                             /*CK=*/3, /*has_beta=*/true);
    expect_kernel_matches_reference(p, {}, "conv+beta");
}

NNOPS_TEST(linear_attention_matches_reference_explicit_scale) {
    LinearAttentionAttributes a;
    a.head_dim = 16; a.num_heads = 2; a.num_kv_heads = 1;
    a.scale = 0.37f;   // overrides the 1/sqrt(D) default
    Problem p = make_problem(a, /*B=*/1, /*H=*/2, /*H_kv=*/1, /*S=*/4, /*D=*/16);
    expect_kernel_matches_reference(p, {}, "explicit_scale");
}

// ============================================================
// Threaded run
// ============================================================
//
// B * H_kv = 8 independent state matrices over a 4-worker pool.

NNOPS_TEST(linear_attention_matches_reference_threaded) {
    LinearAttentionAttributes a;
    a.head_dim = 16; a.num_heads = 4; a.num_kv_heads = 4;
    a.conv_kernel_size = 3;

    SimplePool pool(4);
    Problem p = make_problem(a, /*B=*/2, /*H=*/4, /*H_kv=*/4, /*S=*/8, /*D=*/16,
                             /*CK=*/3, /*has_beta=*/true);
    expect_kernel_matches_reference(p, pool.context(), "threaded");
}

// ============================================================
// Invariants
// ============================================================

// Feeding the sequence one token at a time, carrying the state forward, must
// reproduce the whole-sequence run — the core contract for incremental decoding.
//
// B = H = H_kv = 1 keeps each token's slice contiguous, so a per-token view is
// just a pointer offset. A convolution would break that: a length-1 call has no
// left context, so convolution and incremental decoding are mutually exclusive
// (see linear_attention.hpp).
NNOPS_TEST(linear_attention_incremental_decode_matches_full_sequence) {
    LinearAttentionAttributes a;
    a.head_dim = 8; a.num_heads = 1; a.num_kv_heads = 1;
    const int64_t S = 5, D = 8;

    Problem p = make_problem(a, /*B=*/1, /*H=*/1, /*H_kv=*/1, S, D,
                             /*CK=*/0, /*has_beta=*/true);
    p.state0.assign(static_cast<size_t>(D * D), 0.0f);   // decode starts from a cold state

    Result full = run(p, /*use_reference=*/false);

    std::vector<float> got_out(static_cast<size_t>(S * D), 0.0f);
    std::vector<float> state = p.state0;

    for (int64_t t = 0; t < S; ++t) {
        const std::vector<int64_t> sh_q1  = {1, 1, 1, D};
        const std::vector<int64_t> sh_kv1 = {1, 1, 1, D};
        const std::vector<int64_t> sh_bt1 = {1, 1, 1};
        const std::vector<int64_t> sh_st  = {1, 1, D, D};

        // Narrow views onto token t of each input, and into row t of the output.
        TensorView q(std::span<const int64_t>(sh_q1.data(), sh_q1.size()),
                     DataType::f32, p.q.data() + t * D, TensorLayout::Dense);
        TensorView k(std::span<const int64_t>(sh_kv1.data(), sh_kv1.size()),
                     DataType::f32, p.k.data() + t * D, TensorLayout::Dense);
        TensorView v(std::span<const int64_t>(sh_kv1.data(), sh_kv1.size()),
                     DataType::f32, p.v.data() + t * D, TensorLayout::Dense);
        TensorView g(std::span<const int64_t>(sh_kv1.data(), sh_kv1.size()),
                     DataType::f32, p.gate.data() + t * D, TensorLayout::Dense);
        TensorView b(std::span<const int64_t>(sh_bt1.data(), sh_bt1.size()),
                     DataType::f32, p.beta.data() + t, TensorLayout::Dense);
        TensorView o(std::span<const int64_t>(sh_q1.data(), sh_q1.size()),
                     DataType::f32, got_out.data() + t * D, TensorLayout::Dense);
        TensorView st(std::span<const int64_t>(sh_st.data(), sh_st.size()),
                      DataType::f32, state.data(), TensorLayout::Dense);

        std::vector<TensorView> outputs = {o, st};
        // Empty conv_w slot: this problem has beta but no conv, and the slots
        // are positional.
        std::vector<TensorView> ins = {q, k, v, g, TensorView{}, b};
        la_run(a, outputs, ins, {});
    }

    NNOPS_EXPECT_EQ(got_out.size(), full.out.size());
    for (size_t i = 0; i < full.out.size(); ++i) {
        NNOPS_EXPECT_NEAR(got_out[i], full.out[i], 1e-5f);
    }
    for (size_t i = 0; i < full.state.size(); ++i) {
        NNOPS_EXPECT_NEAR(state[i], full.state[i], 1e-5f);
    }
}

// The carried state must actually be read: running from a nonzero state has to
// differ from running from a cold one.
NNOPS_TEST(linear_attention_initial_state_is_read) {
    LinearAttentionAttributes a;
    a.head_dim = 8; a.num_heads = 2; a.num_kv_heads = 2;

    Problem p = make_problem(a, /*B=*/1, /*H=*/2, /*H_kv=*/2, /*S=*/3, /*D=*/8);
    Result with_state = run(p, /*use_reference=*/false);

    Problem cold = p;
    cold.state0.assign(cold.state0.size(), 0.0f);
    Result from_zero = run(cold, /*use_reference=*/false);

    float diff = 0.0f;
    for (size_t i = 0; i < with_state.out.size(); ++i) {
        diff = std::max(diff, std::abs(with_state.out[i] - from_zero.out[i]));
    }
    NNOPS_EXPECT_TRUE(diff > 1e-3f);

    // ... and the kernel must agree with the reference either way.
    expect_kernel_matches_reference(p, {}, "initial_state");
}

// beta sits at index 5 and defaults to 1.0; both halves are pinned here because
// the failure mode is silent — a beta in the fifth slot is read as conv taps,
// and a kernel-vs-reference compare cannot see it, since both sides misread the
// list identically and neither has a conv to disagree about.
NNOPS_TEST(linear_attention_beta_default_is_one) {
    LinearAttentionAttributes a;
    a.head_dim = 8; a.num_heads = 2; a.num_kv_heads = 1;

    Problem p = make_problem(a, /*B=*/2, /*H=*/2, /*H_kv=*/1, /*S=*/4, /*D=*/8,
                             /*CK=*/0, /*has_beta=*/true);

    // beta == 1.0 everywhere must reproduce the no-beta default exactly: the
    // update is `1.0f * (v - r)`, and multiplying by 1.0 is exact.
    Problem ones = p;
    ones.beta.assign(ones.beta.size(), 1.0f);
    Result got = run(ones, /*use_reference=*/false);

    Problem none = p;
    none.has_beta = false;
    none.beta.clear();
    Result want = run(none, /*use_reference=*/false);

    for (size_t i = 0; i < got.out.size(); ++i) {
        NNOPS_EXPECT_EQ(got.out[i], want.out[i]);
    }
    for (size_t i = 0; i < got.state.size(); ++i) {
        NNOPS_EXPECT_EQ(got.state[i], want.state[i]);
    }

    // And a beta that is *not* 1.0 has to change the result — otherwise the
    // equality above is satisfied by ignoring the input.
    Problem half = p;
    half.beta.assign(half.beta.size(), 0.5f);
    Result shrunk = run(half, /*use_reference=*/false);

    float diff = 0.0f;
    for (size_t i = 0; i < shrunk.out.size(); ++i) {
        diff = std::max(diff, std::abs(shrunk.out[i] - want.out[i]));
    }
    NNOPS_EXPECT_TRUE(diff > 1e-3f);
}

// A gate that decays the state to nothing must erase the carried state, making
// the initial value irrelevant.
NNOPS_TEST(linear_attention_decay_forgets_initial_state) {
    LinearAttentionAttributes a;
    a.head_dim = 8; a.num_heads = 1; a.num_kv_heads = 1;

    Problem p = make_problem(a, /*B=*/1, /*H=*/1, /*H_kv=*/1, /*S=*/4, /*D=*/8,
                             /*CK=*/0, /*has_beta=*/false,
                             /*gate_lo=*/-1e4f, /*gate_hi=*/-1e4f);   // exp(-1e4) == 0

    Result with_state = run(p, /*use_reference=*/false);

    Problem cold = p;
    cold.state0.assign(cold.state0.size(), 0.0f);
    Result from_zero = run(cold, /*use_reference=*/false);

    for (size_t i = 0; i < with_state.out.size(); ++i) {
        NNOPS_EXPECT_NEAR(with_state.out[i], from_zero.out[i], 1e-4f);
    }
    for (size_t i = 0; i < with_state.state.size(); ++i) {
        NNOPS_EXPECT_NEAR(with_state.state[i], from_zero.state[i], 1e-4f);
    }

    // The reference must agree that the state was forgotten.
    expect_kernel_matches_reference(p, {}, "decay_forgets");
}

// The convolution is causal: perturbing the inputs at t >= t0 must leave every
// output at t < t0 bit-identical. This is the guard against a conv that leaks
// future tokens (e.g. by centring the kernel or reading past t).
NNOPS_TEST(linear_attention_conv_is_causal) {
    LinearAttentionAttributes a;
    a.head_dim = 8; a.num_heads = 1; a.num_kv_heads = 1;
    a.conv_kernel_size = 4;

    Problem p = make_problem(a, /*B=*/1, /*H=*/1, /*H_kv=*/1, /*S=*/6, /*D=*/8, /*CK=*/4);
    const int64_t S = p.S, D = p.D;
    const int64_t t0 = 3;

    Result before = run(p, /*use_reference=*/false);

    // Perturb Q/K/V at every token from t0 on.
    for (int64_t t = t0; t < S; ++t) {
        for (int64_t d = 0; d < D; ++d) {
            p.q[static_cast<size_t>(t * D + d)] += 5.0f;
            p.k[static_cast<size_t>(t * D + d)] -= 3.0f;
            p.v[static_cast<size_t>(t * D + d)] += 2.0f;
        }
    }
    Result after = run(p, /*use_reference=*/false);

    for (int64_t t = 0; t < t0; ++t) {
        for (int64_t d = 0; d < D; ++d) {
            const size_t i = static_cast<size_t>(t * D + d);
            NNOPS_EXPECT_NEAR(before.out[i], after.out[i], 0.0f);
        }
    }
    // The perturbation must actually have changed something, or the test is vacuous.
    float changed = 0.0f;
    for (int64_t t = t0; t < S; ++t) {
        for (int64_t d = 0; d < D; ++d) {
            const size_t i = static_cast<size_t>(t * D + d);
            changed = std::max(changed, std::abs(before.out[i] - after.out[i]));
        }
    }
    NNOPS_EXPECT_TRUE(changed > 1e-3f);
}

// ============================================================
// f16
// ============================================================
//
// The reference computes in f32 on the exact values the f16 inputs represent, so
// the comparison isolates accumulation from input quantization. The kernel
// accumulates in f32 anyway — f16 only appears at the I/O boundary — so the
// error is a couple of roundings, well inside kF16AccumTol.

NNOPS_TEST(linear_attention_f16_matches_reference) {
    LinearAttentionAttributes a;
    a.num_kv_heads = 2;
    a.conv_kernel_size = 3;

    // [B, H_q, H_k, H_v, S, Dk, Dv, CK, beta]
    struct G {
        int64_t B, H, H_kv, H_v, S, D, D_v, CK;
        bool beta;
    };
    const G cases[] = {
        {1, 2, 2, 0, 3, 8, 0, 3, true},   // plain: Dk == Dv, H_v == H_k
        {1, 4, 2, 4, 3, 8, 0, 0, false},  // Qwen3-Next head ratio
        {1, 4, 2, 4, 3, 8, 0, 3, true},   // ... with the conv over all three
        {1, 2, 2, 2, 3, 8, 4, 0, false},  // narrower value
    };

    int64_t ci = 0;
    for (const auto& c : cases) {
        const int64_t case_idx = ci++;
        Problem p32 = make_problem(a, c.B, c.H, c.H_kv, c.S, c.D, c.CK, c.beta,
                                   /*gate_lo=*/-1.0f, /*gate_hi=*/0.0f,
                                   /*seed=*/7, c.H_v, c.D_v);

        // Round every input through f16, then use the *rounded* values as the
        // f32 reference input.
        Problem p = p32;
        p.q      = test::f16_to_f32(test::f32_to_f16(p32.q));
        p.k      = test::f16_to_f32(test::f32_to_f16(p32.k));
        p.v      = test::f16_to_f32(test::f32_to_f16(p32.v));
        p.gate   = test::f16_to_f32(test::f32_to_f16(p32.gate));
        p.conv_w = test::f16_to_f32(test::f32_to_f16(p32.conv_w));
        p.beta   = test::f16_to_f32(test::f32_to_f16(p32.beta));
        p.state0 = test::f16_to_f32(test::f32_to_f16(p32.state0));

        Result want = run(p, /*use_reference=*/true);

        // Now the same problem in f16, through the optimized kernel.
        const auto sq = p.sh_q(), so = p.sh_o(), sk = p.sh_k(), sv = p.sh_v(),
                   sg = p.sh_g(), sst = p.sh_st(), scw = p.sh_cw(), sbt = p.sh_bt();

        auto q16 = test::f32_to_f16(p.q);
        auto k16 = test::f32_to_f16(p.k);
        auto v16 = test::f32_to_f16(p.v);
        auto g16 = test::f32_to_f16(p.gate);
        auto w16 = test::f32_to_f16(p.conv_w);
        auto b16 = test::f32_to_f16(p.beta);

        std::vector<half> out16(static_cast<size_t>(c.B * c.H * c.S * p.dv()));
        std::vector<half> st16 = test::f32_to_f16(p.state0);

        TensorView q  = f16_view(q16, sq);
        TensorView k  = f16_view(k16, sk);
        TensorView v  = f16_view(v16, sv);
        TensorView g  = f16_view(g16, sg);
        TensorView o  = f16_view(out16, so);
        TensorView st = f16_view(st16, sst);

        // Optional slots are positional; an absent one is a default TensorView
        // (rank 0), not a shaped view over an empty buffer.
        std::vector<TensorView> ins = {q, k, v, g};
        TensorView cw, bt;
        if (c.CK > 0) { cw = f16_view(w16, scw); }
        if (c.CK > 0 || c.beta) { ins.push_back(cw); }
        if (c.beta) {
            bt = f16_view(b16, sbt);
            ins.push_back(bt);
        }

        std::vector<TensorView> outputs = {o, st};

        const Status sts = la_run(a, outputs, ins, {});
        NNOPS_EXPECT_TRUE(sts == Status::ok);

        float worst_out = 0.0f, worst_st = 0.0f;
        for (size_t i = 0; i < want.out.size(); ++i) {
            worst_out = std::max(worst_out,
                                 std::abs(simd::s_load(&out16[i]) - want.out[i]));
        }
        for (size_t i = 0; i < want.state.size(); ++i) {
            worst_st = std::max(worst_st,
                                std::abs(simd::s_load(&st16[i]) - want.state[i]));
        }
        if (worst_out > test::kF16AccumTol || worst_st > test::kF16AccumTol) {
            std::cerr << "  [f16 case " << case_idx << "] max_abs_diff = "
                      << worst_out << " / " << worst_st
                      << " (tol " << test::kF16AccumTol << ")\n";
        }
        NNOPS_EXPECT_TRUE(worst_out <= test::kF16AccumTol);
        NNOPS_EXPECT_TRUE(worst_st <= test::kF16AccumTol);
    }
}

// ============================================================
// Value geometry: H_v != H_k and D_v != D_k
// ============================================================

NNOPS_TEST(linear_attention_matches_reference_more_value_heads) {
    // H_v = 2·H_k (the Qwen3-Next ratio) with the query heads expanded over the
    // value heads: each key head feeds two independent states, and its K row is
    // read once per state.
    LinearAttentionAttributes a;
    a.head_dim = 16; a.num_heads = 4; a.num_kv_heads = 2;
    Problem p = make_problem(a, /*B=*/2, /*H=*/4, /*H_kv=*/2, /*S=*/5, /*D=*/16,
                             /*CK=*/0, /*has_beta=*/false,
                             /*gate_lo=*/-2.0f, /*gate_hi=*/0.0f, /*seed=*/7,
                             /*H_v=*/4, /*D_v=*/0);
    expect_kernel_matches_reference(p, {}, "more_value_heads");
}

NNOPS_TEST(linear_attention_matches_reference_narrow_value) {
    // D_v < D_k: the state is [Dk, Dv], the decay and the rank-1 update run one
    // row per key channel but only Dv columns, and the readout is Dv wide.
    LinearAttentionAttributes a;
    a.head_dim = 32; a.num_heads = 2; a.num_kv_heads = 2;
    Problem p = make_problem(a, /*B=*/2, /*H=*/2, /*H_kv=*/2, /*S=*/5, /*D=*/32,
                             /*CK=*/0, /*has_beta=*/false,
                             /*gate_lo=*/-2.0f, /*gate_hi=*/0.0f, /*seed=*/7,
                             /*H_v=*/2, /*D_v=*/16);
    expect_kernel_matches_reference(p, {}, "narrow_value");
}

NNOPS_TEST(linear_attention_matches_reference_both_unequal) {
    // Both axes differ, with the conv and beta: the packed conv channels are
    // [H_q*Dk Q | H_k*Dk K | H_v*Dv V] and each row convolves at its own width.
    LinearAttentionAttributes a;
    a.head_dim = 24; a.num_heads = 4; a.num_kv_heads = 2;
    a.conv_kernel_size = 3;
    Problem p = make_problem(a, /*B=*/2, /*H=*/4, /*H_kv=*/2, /*S=*/6, /*D=*/24,
                             /*CK=*/3, /*has_beta=*/true,
                             /*gate_lo=*/-2.0f, /*gate_hi=*/0.0f, /*seed=*/7,
                             /*H_v=*/4, /*D_v=*/16);
    expect_kernel_matches_reference(p, {}, "both_unequal");
}

NNOPS_TEST(linear_attention_matches_reference_grouped_narrow) {
    // Two query heads over one value head (H_q = 2·H_v) *and* a narrower value:
    // both query heads read one state, at Dv columns each.
    LinearAttentionAttributes a;
    a.head_dim = 16; a.num_heads = 2; a.num_kv_heads = 1;
    Problem p = make_problem(a, /*B=*/2, /*H=*/2, /*H_kv=*/1, /*S=*/5, /*D=*/16,
                             /*CK=*/0, /*has_beta=*/false,
                             /*gate_lo=*/-2.0f, /*gate_hi=*/0.0f, /*seed=*/7,
                             /*H_v=*/1, /*D_v=*/8);
    expect_kernel_matches_reference(p, {}, "grouped_narrow");
}

// One state, two query heads: the two output rows are two different reads of the
// same state, so zeroing one query row must not move the other.
NNOPS_TEST(linear_attention_query_heads_read_shared_state) {
    LinearAttentionAttributes a;
    a.head_dim = 8; a.num_heads = 2; a.num_kv_heads = 1;

    Problem p = make_problem(a, /*B=*/1, /*H=*/2, /*H_kv=*/1, /*S=*/3, /*D=*/8);
    const int64_t dv = p.dv(), S = p.S;
    Result before = run(p, /*use_reference=*/false);

    Problem zero_q1 = p;
    for (int64_t t = 0; t < S; ++t) {
        for (int64_t d = 0; d < p.D; ++d) {
            zero_q1.q[static_cast<size_t>((1 * S + t) * p.D + d)] = 0.0f;
        }
    }
    Result after = run(zero_q1, /*use_reference=*/false);

    // Head 0 is untouched...
    for (int64_t t = 0; t < S; ++t) {
        for (int64_t d = 0; d < dv; ++d) {
            NNOPS_EXPECT_NEAR(after.out[static_cast<size_t>(t * dv + d)],
                              before.out[static_cast<size_t>(t * dv + d)], 0.0f);
        }
    }
    // ... and head 1 is now zero, so its readout contributes nothing.
    for (int64_t t = 0; t < S; ++t) {
        for (int64_t d = 0; d < dv; ++d) {
            NNOPS_EXPECT_NEAR(after.out[static_cast<size_t>((1 * S + t) * dv + d)],
                              0.0f, 0.0f);
        }
    }
    // The state itself is shared, so it did not move either.
    for (size_t i = 0; i < before.state.size(); ++i) {
        NNOPS_EXPECT_NEAR(after.state[i], before.state[i], 0.0f);
    }
}

// ============================================================
// Validation
// ============================================================

static TensorDesc td(std::initializer_list<int64_t> dims) {
    TensorDesc d;
    d.rank = static_cast<int64_t>(dims.size());
    for (int64_t v : dims) { d.dims.push_back(v); }
    d.dtype  = DataType::f32;
    d.layout = TensorLayout::Dense;
    return d;
}

NNOPS_TEST(linear_attention_validate_value_geometry) {
    // H_q = 4, H_k = 2, H_v = 4, Dk = 16, Dv = 8: the value head owns the state
    // and the output columns.
    LinearAttentionAttributes a;
    a.head_dim = 16; a.num_heads = 4; a.num_kv_heads = 2;
    a.conv_kernel_size = 3;

    const TensorDesc q  = td({1, 4, 5, 16});
    const TensorDesc k  = td({1, 2, 5, 16});
    const TensorDesc v  = td({1, 4, 5, 8});
    const TensorDesc g  = td({1, 4, 5, 16});
    const TensorDesc o  = td({1, 4, 5, 8});
    const TensorDesc st = td({1, 4, 16, 8});

    {
        const TensorDesc ins[] = {q, k, v, g};
        const TensorDesc outs[] = {o, st};
        NNOPS_EXPECT_TRUE(linear_attention_validate(a, ins, outs) == Status::ok);
    }
    {
        // The inferred descriptors agree with the ones validate accepts.
        const TensorDesc ins[] = {q, k, v, g};
        auto descs = la_desc(a, ins);
        NNOPS_EXPECT_EQ(descs.size(), size_t(2));
        NNOPS_EXPECT_EQ(descs[0].dims[3], int64_t(8));
        NNOPS_EXPECT_EQ(descs[1].dims[1], int64_t(4));
        NNOPS_EXPECT_EQ(descs[1].dims[2], int64_t(16));
        NNOPS_EXPECT_EQ(descs[1].dims[3], int64_t(8));
    }
    {
        // The gate decays one state row per key channel: per value head, Dk wide.
        const TensorDesc g_bad = td({1, 4, 5, 8});
        const TensorDesc ins[] = {q, k, v, g_bad};
        const TensorDesc outs[] = {o, st};
        NNOPS_EXPECT_TRUE(linear_attention_validate(a, ins, outs) == Status::invalid_argument);
    }
    {
        // V's head count must be a multiple of the key heads'.
        const TensorDesc v_bad = td({1, 3, 5, 8});
        const TensorDesc ins[] = {q, k, v_bad, g};
        const TensorDesc outs[] = {o, st};
        NNOPS_EXPECT_TRUE(linear_attention_validate(a, ins, outs) == Status::invalid_argument);
    }
    {
        // 6 query heads over 4 value heads neither expand nor follow the keys.
        const TensorDesc q_bad = td({1, 6, 5, 16});
        const TensorDesc o_bad = td({1, 6, 5, 8});
        const TensorDesc ins[] = {q_bad, k, v, g};
        const TensorDesc outs[] = {o_bad, st};
        NNOPS_EXPECT_TRUE(linear_attention_validate(a, ins, outs) == Status::invalid_argument);
    }
    {
        // The state is [B, H_v, Dk, Dv]; the last two axes cannot be swapped.
        const TensorDesc st_bad = td({1, 4, 8, 16});
        const TensorDesc ins[] = {q, k, v, g};
        const TensorDesc outs[] = {o, st_bad};
        NNOPS_EXPECT_TRUE(linear_attention_validate(a, ins, outs) == Status::invalid_argument);
    }
    {
        // Conv channels pack Q | K | V at their own widths: 4*16 + 2*16 + 4*8 = 128.
        const TensorDesc w     = td({128, 1, 3});
        const TensorDesc ins[] = {q, k, v, g, w};
        const TensorDesc outs[] = {o, st};
        NNOPS_EXPECT_TRUE(linear_attention_validate(a, ins, outs) == Status::ok);

        const TensorDesc w_bad = td({120, 1, 3});   // Dv taken for Dk
        const TensorDesc ins_bad[] = {q, k, v, g, w_bad};
        NNOPS_EXPECT_TRUE(linear_attention_validate(a, ins_bad, outs) == Status::invalid_argument);
    }
    {
        // beta: [B, H_v, S].
        const TensorDesc w     = td({128, 1, 3});
        const TensorDesc beta  = td({1, 4, 5});
        const TensorDesc ins[] = {q, k, v, g, w, beta};
        const TensorDesc outs[] = {o, st};
        NNOPS_EXPECT_TRUE(linear_attention_validate(a, ins, outs) == Status::ok);

        const TensorDesc b_bad = td({1, 2, 5});   // key heads, not value heads
        const TensorDesc ins_bad[] = {q, k, v, g, w, b_bad};
        NNOPS_EXPECT_TRUE(linear_attention_validate(a, ins_bad, outs) == Status::invalid_argument);
    }
}

// ============================================================
// Chunked prefill
// ============================================================
//
// From kChunkMinSeq tokens up the kernel runs the chunked ("WY") route. It is
// not bit-identical to the per-token loop — it reassociates the state's
// contributions into a per-chunk sum — so it is held to the same naive
// reference as everything else. NNOPS_LINEAR_ATTENTION_ROUTE forces one route
// or the other, which is how the two are compared on one problem: the automatic
// choice against the explicit arms, and the arms against each other.

namespace {

void set_route(const char* value) {
    int route = 0;
    if (value != nullptr) {
        if (std::strcmp(value, "token") == 0) { route = -1; }
        else if (std::strcmp(value, "chunk") == 0) { route = 1; }
    }
    ::nnops::detail::linear_attention_route.store(route, std::memory_order_relaxed);
}

/// The kernel under a forced route; `nullptr` restores the automatic choice.
Result run_route(Problem& p, const char* route, const ComputeContext& ctx = {}) {
    set_route(route);
    Result r = run(p, /*use_reference=*/false, ctx);
    set_route(nullptr);
    return r;
}

/// Max |a - b| over the output and the state, as one number.
float result_diff(const Problem& p, Result a, Result b) {
    const auto so = p.sh_o(), sst = p.sh_st();
    TensorView av_o = f32_view(a.out, so), bv_o = f32_view(b.out, so);
    TensorView av_s = f32_view(a.state, sst), bv_s = f32_view(b.state, sst);
    return std::max(test::max_diff(av_o, bv_o), test::max_diff(av_s, bv_s));
}

}  // anonymous namespace

NNOPS_TEST(linear_attention_chunked_matches_reference) {
    // 128 tokens = four full chunks, with the head grouping, the convolution
    // and beta all live at once.
    LinearAttentionAttributes a;
    a.head_dim = 32; a.num_heads = 4; a.num_kv_heads = 2; a.conv_kernel_size = 3;
    Problem p = make_problem(a, /*B=*/2, /*H=*/4, /*H_kv=*/2, /*S=*/128, /*D=*/32,
                             /*CK=*/3, /*has_beta=*/true, /*gate_lo=*/-1.0f,
                             /*gate_hi=*/0.0f, /*seed=*/7, /*H_v=*/2, /*D_v=*/16);
    expect_kernel_matches_reference(p, {}, "chunked gqa conv beta", 1e-5f);
    // ... and that really was the chunked route.
    NNOPS_EXPECT_TRUE(result_diff(p, run_route(p, nullptr), run_route(p, "chunk")) == 0.0f);
}

NNOPS_TEST(linear_attention_chunked_tail_matches_reference) {
    // 100 tokens = three chunks and a 4-token tail: the tail chunk is where a
    // chunk shorter than kChunk has to behave.
    LinearAttentionAttributes a;
    a.head_dim = 24; a.num_heads = 2; a.num_kv_heads = 2; a.conv_kernel_size = 3;
    Problem p = make_problem(a, /*B=*/1, /*H=*/2, /*H_kv=*/2, /*S=*/100, /*D=*/24,
                             /*CK=*/3, /*has_beta=*/true);
    expect_kernel_matches_reference(p, {}, "chunked tail", 1e-5f);
}

NNOPS_TEST(linear_attention_chunked_partial_block) {
    // 76 = four full chunks plus a 12-token tail. The products inside a chunk
    // are blocked eight rows at a time, so this tail runs one blocked block
    // and then four rows through the row-wise path — the seam the full-chunk
    // cases never touch.
    LinearAttentionAttributes a;
    a.head_dim = 16; a.num_heads = 2; a.num_kv_heads = 2;
    Problem p = make_problem(a, /*B=*/1, /*H=*/2, /*H_kv=*/2, /*S=*/76, /*D=*/16,
                             /*CK=*/0, /*has_beta=*/false, /*gate_lo=*/-1.0f,
                             /*gate_hi=*/0.0f, /*seed=*/23);
    expect_kernel_matches_reference(p, {}, "chunked partial block", 1e-5f);
}

NNOPS_TEST(linear_attention_token_route_group_decomposition) {
    // Gqq = 3, so the fused decode sweep runs a group of two query heads and a
    // group of one; Dv = 4 is below one SIMD lane, so the whole product is the
    // scalar tail. Both are paths the wider test shapes skip.
    LinearAttentionAttributes a;
    a.head_dim = 12; a.num_heads = 3; a.num_kv_heads = 1;
    Problem p = make_problem(a, /*B=*/1, /*H=*/3, /*H_kv=*/1, /*S=*/32, /*D=*/12,
                             /*CK=*/0, /*has_beta=*/false, /*gate_lo=*/-1.0f,
                             /*gate_hi=*/0.0f, /*seed=*/29, /*H_v=*/1, /*D_v=*/4);
    expect_kernel_matches_reference(p, {}, "token groups 2+1, Dv 4", 1e-5f);
}

NNOPS_TEST(linear_attention_chunked_matches_token_route) {
    // Both routes over one problem, at a key width that is not a multiple of
    // the SIMD lane count and a value width that is neither.
    LinearAttentionAttributes a;
    a.head_dim = 20; a.num_heads = 3; a.num_kv_heads = 1; a.conv_kernel_size = 2;
    Problem p = make_problem(a, /*B=*/1, /*H=*/3, /*H_kv=*/1, /*S=*/77, /*D=*/20,
                             /*CK=*/2, /*has_beta=*/true, /*gate_lo=*/-1.0f,
                             /*gate_hi=*/0.0f, /*seed=*/11, /*H_v=*/3, /*D_v=*/12);
    NNOPS_EXPECT_TRUE(result_diff(p, run_route(p, "chunk"), run_route(p, "token")) < 1e-5f);

    // Forcing the chunked route below kChunkMinSeq is legal: the whole sequence
    // is one short chunk.
    LinearAttentionAttributes b;
    b.head_dim = 16; b.num_heads = 1; b.num_kv_heads = 1;
    Problem s = make_problem(b, /*B=*/1, /*H=*/1, /*H_kv=*/1, /*S=*/5, /*D=*/16,
                             /*CK=*/0, /*has_beta=*/false);
    NNOPS_EXPECT_TRUE(result_diff(s, run_route(s, "chunk"), run_route(s, "token")) < 1e-6f);
}

NNOPS_TEST(linear_attention_chunked_long_sequence) {
    // Enough chunks that the state's error has room to accumulate.
    LinearAttentionAttributes a;
    a.head_dim = 16; a.num_heads = 2; a.num_kv_heads = 2;
    Problem p = make_problem(a, /*B=*/1, /*H=*/2, /*H_kv=*/2, /*S=*/1024, /*D=*/16,
                             /*CK=*/0, /*has_beta=*/false, /*gate_lo=*/-1.0f);
    expect_kernel_matches_reference(p, {}, "chunked 1024", 1e-5f);
}

NNOPS_TEST(linear_attention_chunked_threaded) {
    SimplePool pool(4);
    LinearAttentionAttributes a;
    a.head_dim = 16; a.num_heads = 2; a.num_kv_heads = 1; a.conv_kernel_size = 3;
    Problem p = make_problem(a, /*B=*/2, /*H=*/2, /*H_kv=*/1, /*S=*/192, /*D=*/16,
                             /*CK=*/3, /*has_beta=*/true);
    expect_kernel_matches_reference(p, pool.context(), "chunked threaded", 1e-5f);
}

NNOPS_TEST(linear_attention_chunked_f16) {
    LinearAttentionAttributes a;
    a.head_dim = 16; a.num_heads = 2; a.num_kv_heads = 2; a.conv_kernel_size = 3;
    Problem p32 = make_problem(a, /*B=*/1, /*H=*/2, /*H_kv=*/2, /*S=*/96, /*D=*/16,
                               /*CK=*/3, /*has_beta=*/true, /*gate_lo=*/-1.0f);

    // The reference reads the f16-rounded inputs, so the compare is about the
    // route and not about the input precision.
    Problem p = p32;
    p.q      = test::f16_to_f32(test::f32_to_f16(p32.q));
    p.k      = test::f16_to_f32(test::f32_to_f16(p32.k));
    p.v      = test::f16_to_f32(test::f32_to_f16(p32.v));
    p.gate   = test::f16_to_f32(test::f32_to_f16(p32.gate));
    p.conv_w = test::f16_to_f32(test::f32_to_f16(p32.conv_w));
    p.beta   = test::f16_to_f32(test::f32_to_f16(p32.beta));
    p.state0 = test::f16_to_f32(test::f32_to_f16(p32.state0));
    const Result want = run(p, /*use_reference=*/true);

    const auto sq = p.sh_q(), so = p.sh_o(), sk = p.sh_k(), sv = p.sh_v(),
               sg = p.sh_g(), sst = p.sh_st(), scw = p.sh_cw(), sbt = p.sh_bt();
    auto q16 = test::f32_to_f16(p.q);
    auto k16 = test::f32_to_f16(p.k);
    auto v16 = test::f32_to_f16(p.v);
    auto g16 = test::f32_to_f16(p.gate);
    auto w16 = test::f32_to_f16(p.conv_w);
    auto b16 = test::f32_to_f16(p.beta);
    std::vector<half> out16(static_cast<size_t>(p.B * p.H * p.S * p.dv()));
    std::vector<half> st16 = test::f32_to_f16(p.state0);

    TensorView q = f16_view(q16, sq), k = f16_view(k16, sk),
               v = f16_view(v16, sv), g = f16_view(g16, sg);
    TensorView o = f16_view(out16, so), st = f16_view(st16, sst);
    TensorView cw = f16_view(w16, scw), bt = f16_view(b16, sbt);

    std::vector<TensorView> outs = {o, st};
    const TensorView ins[] = {q, k, v, g, cw, bt};
    NNOPS_EXPECT_TRUE(la_run(p.attrs, outs, ins) == Status::ok);

    const auto got_o = test::f16_to_f32(out16);
    const auto got_s = test::f16_to_f32(st16);
    float worst = 0.0f;
    for (size_t i = 0; i < got_o.size(); ++i) {
        worst = std::max(worst, std::fabs(got_o[i] - want.out[i]));
    }
    for (size_t i = 0; i < got_s.size(); ++i) {
        worst = std::max(worst, std::fabs(got_s[i] - want.state[i]));
    }
    NNOPS_EXPECT_TRUE(worst < 2e-3f);
}

NNOPS_TEST(linear_attention_chunked_falls_back_when_decay_overflows) {
    // A gate this negative pushes one chunk's cumulative log decay past what
    // its +- scaling can hold (kChunk * 6 > 80), so the route must hand the
    // sequence back to the per-token loop before computing anything — which
    // makes the result bit-identical to the forced per-token run. A guard that
    // did not fire would scale by inf and come back with NaNs.
    LinearAttentionAttributes a;
    a.head_dim = 16; a.num_heads = 2; a.num_kv_heads = 2;
    Problem p = make_problem(a, /*B=*/1, /*H=*/2, /*H_kv=*/2, /*S=*/96, /*D=*/16,
                             /*CK=*/0, /*has_beta=*/false,
                             /*gate_lo=*/-7.0f, /*gate_hi=*/-6.0f);
    const Result auto_r = run_route(p, nullptr);
    // The first tokens still carry the initial state, so the outputs are not
    // all zeros and the compare below is not vacuous.
    float peak = 0.0f;
    for (float v : auto_r.out) { peak = std::max(peak, std::fabs(v)); }
    NNOPS_EXPECT_TRUE(peak > 1e-6f);
    NNOPS_EXPECT_TRUE(result_diff(p, auto_r, run_route(p, "token")) == 0.0f);
    expect_kernel_matches_reference(p, {}, "fallback", 1e-6f);
}


#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_linear_attention {

using namespace nnops;
using namespace nnops::test;

namespace {

/// One problem: geometry, dtype, layout padding and the comparison budget.
struct Case {
    LinearAttentionAttributes attrs;
    int64_t B = 1, H = 1, Hk = 1, S = 8, D = 32;
    int64_t Hv = 0;   // value heads; 0 -> Hk
    int64_t Dv = 0;   // value width; 0 -> D
    int64_t CK = 0;   // conv taps; 0 -> no conv weights
    bool has_beta = false;
    bool padded = false;
    // Gate stored as [B, Hv, S, 1] (one log-decay per token and head, broadcast
    // across Dk) rather than [B, Hv, S, Dk].
    bool gate_broadcast = false;
    DataType dt = DataType::f32;
    uint64_t seed = 11;
    float atol = 1e-5f;
    float rtol = 1e-4f;
    // Log-decay range. The default is steep on purpose (a decay of 0.14 to 1 a
    // token); the chunked route needs the mild range a trained gate produces,
    // because its panels hold 1/L_s in f16.
    float glo = -2.0f, ghi = 0.0f;
    // Q, K and V are drawn from [-xs, xs]. A mild gate barely contracts, so a
    // unit-scale input drives the state of a long sequence out of f16 — the
    // route's own copies of the tests draw small inputs to stay inside it.
    float xs = 1.0f;
};

int64_t hv_of(const Case& c) { return c.Hv > 0 ? c.Hv : c.Hk; }
int64_t dv_of(const Case& c) { return c.Dv > 0 ? c.Dv : c.D; }

/// Point a host tensor's view at its own storage again. Copying a HostTensor
/// copies the bytes but leaves the view aimed at the source's buffer, so any
/// tensor that travelled by copy (or was built from a temporary in an
/// initializer list) has to be re-aimed before use.
void repoint(HostTensor& t)
{
    if (t.view.rank() == 0) {
        return;
    }
    t.view = TensorView(t.view.shape_span(), t.view.data_type(), t.bytes.data(), t.view.pitch(),
                        t.view.layout());
}

/// A copy whose view points into the copy's own storage. A plain struct copy
/// keeps pointing at the source's bytes — the state is read and overwritten in
/// place, so both backends need their own initial copy.
HostTensor clone_host(const HostTensor& src)
{
    HostTensor t;
    t.bytes = src.bytes;
    t.view = TensorView(src.view.shape_span(), src.view.data_type(), t.bytes.data(),
                        src.view.pitch(), src.view.layout());
    return t;
}

/// The problem's inputs and the two output slots, all in host memory.
struct Problem {
    LinearAttentionAttributes attrs;
    std::vector<HostTensor> ins;
    HostTensor out;
    HostTensor state;
};

Problem build(const Case& c)
{
    const int64_t hv = hv_of(c), dv = dv_of(c);

    const std::vector<int64_t> sq = {c.B, c.H, c.S, c.D};
    const std::vector<int64_t> sk = {c.B, c.Hk, c.S, c.D};
    const std::vector<int64_t> sv = {c.B, hv, c.S, dv};
    const std::vector<int64_t> sg =
        c.gate_broadcast ? std::vector<int64_t>{c.B, hv, c.S, 1}
                         : std::vector<int64_t>{c.B, hv, c.S, c.D};
    const std::vector<int64_t> so = {c.B, c.H, c.S, dv};
    const std::vector<int64_t> sst = {c.B, hv, c.D, dv};
    const std::vector<int64_t> scw = {(c.H + c.Hk) * c.D + hv * dv, 1, c.CK};
    const std::vector<int64_t> sbt = {c.B, hv, c.S};

    Problem p;
    // K's head count and the tap count are attributes, not inferred: the op
    // takes them from the caller and checks the tensors against them.
    p.attrs = c.attrs;
    if (c.Hk != c.H) {
        p.attrs.num_kv_heads = c.Hk;
    }
    if (c.CK > 0) {
        p.attrs.conv_kernel_size = c.CK;
    }

    p.ins = {make_host_random(sq, c.dt, c.padded, c.seed + 1, -c.xs, c.xs),
             make_host_random(sk, c.dt, c.padded, c.seed + 2, -c.xs, c.xs),
             make_host_random(sv, c.dt, c.padded, c.seed + 3, -c.xs, c.xs),
             make_host_random(sg, c.dt, c.padded, c.seed + 4, c.glo, c.ghi)};

    // Optional slots are positional: conv_w is 4 and beta is 5, so beta needs
    // an empty view in slot 4 when there are no taps.
    if (c.CK > 0) {
        p.ins.push_back(make_host_random(scw, c.dt, c.padded, c.seed + 6, -0.5f, 0.5f));
    } else if (c.has_beta) {
        p.ins.push_back(HostTensor{});
    }
    if (c.has_beta) {
        p.ins.push_back(make_host_random(sbt, c.dt, c.padded, c.seed + 7, 0.0f, 1.0f));
    }

    p.out = make_host_zeroed(so, c.dt, c.padded);
    p.state = make_host_random(sst, c.dt, c.padded, c.seed + 5, -1.0f, 1.0f);
    for (auto& t : p.ins) {
        repoint(t);
    }
    repoint(p.out);
    repoint(p.state);
    return p;
}

/// Logical-order floats of a view, walking its strides — a padded view's rows
/// are not contiguous, so a flat read of its bytes would compare padding.
std::vector<float> flatten(const HostTensor& t)
{
    const TensorView& v = t.view;
    const int64_t n = v.numel();
    const int64_t rank = v.rank();
    const auto esz = static_cast<int64_t>(data_type_size(v.data_type()));
    const char* base = reinterpret_cast<const char*>(t.bytes.data());
    std::vector<float> out(static_cast<size_t>(n));
    int64_t idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int64_t k = 0; k < n; ++k) {
        int64_t off = 0;
        for (int64_t d = 0; d < rank; ++d) {
            off += idx[d] * v.stride_elems(d);
        }
        out[static_cast<size_t>(k)] = to_floats(base + off * esz, v.data_type(), 1)[0];
        for (int64_t d = rank - 1; d >= 0; --d) {
            if (++idx[d] < v.shape(d)) {
                break;
            }
            idx[d] = 0;
        }
    }
    return out;
}

void compare(const HostTensor& got, const HostTensor& want, float atol, float rtol,
             const char* what)
{
    expect_close(flatten(got), flatten(want), atol, rtol, what);
}

void run_route(Backend be, const LinearAttentionAttributes& attrs, std::vector<TensorView>& outs,
               const std::vector<TensorView>& ins, const char* what)
{
    const test::BackendOp op = test::linear_attention_op(attrs);
    const Status st = op.compute(be, outs, ins);
    if (st != Status::ok) {
        throw std::runtime_error(std::string(what) + ": compute returned " + to_string(st));
    }
    if (be == Backend::CUDA) {
        CudaBuffer::sync();
    }
}

/// Run the problem through the CPU backend; returns the outputs.
void run_cpu(const Problem& p, HostTensor& out, HostTensor& state)
{
    std::vector<TensorView> outs = {out.view, state.view};
    std::vector<TensorView> ins;
    for (auto& t : p.ins) {
        ins.push_back(t.view);
    }
    run_route(Backend::CPU, p.attrs, outs, ins, "cpu");
}

/// Run the problem through the CUDA backend over device copies; the outputs
/// land in `out` and `state`.
void run_cuda(const Problem& p, HostTensor& out, HostTensor& state)
{
    std::vector<DeviceTensor> dev;
    dev.reserve(p.ins.size());
    for (auto& t : p.ins) {
        dev.push_back(to_device(t));
    }
    DeviceTensor out_dev = alloc_like(out.view, out);
    DeviceTensor st_dev = alloc_like(state.view, state);
    std::vector<TensorView> outs = {out_dev.view, st_dev.view};
    std::vector<TensorView> ins;
    for (auto& d : dev) {
        ins.push_back(d.view);
    }
    run_route(Backend::CUDA, p.attrs, outs, ins, "cuda");
    from_device(out_dev, out);
    from_device(st_dev, state);
}

/// Build one problem, run both backends and compare both outputs.
void expect_case(const Case& c, const char* what)
{
    Problem p = build(c);
    HostTensor out_cpu = make_host_zeroed(p.out.view.shape_span(), c.dt, c.padded);
    HostTensor st_cpu = clone_host(p.state);   // read, then overwritten in place
    run_cpu(p, out_cpu, st_cpu);

    HostTensor out_dev = make_host_zeroed(p.out.view.shape_span(), c.dt, c.padded);
    HostTensor st_dev = clone_host(p.state);
    run_cuda(p, out_dev, st_dev);

    compare(out_dev, out_cpu, c.atol, c.rtol, (std::string(what) + " output").c_str());
    compare(st_dev, st_cpu, c.atol, c.rtol, (std::string(what) + " state").c_str());
}

/// Incremental decoding: the same single token fed `steps` times, the state
/// carried forward in place on both backends.
void expect_decode(const Case& c, int64_t steps, const char* what)
{
    Case one = c;
    one.S = 1;
    Problem p = build(one);

    HostTensor out_cpu = make_host_zeroed(p.out.view.shape_span(), c.dt, c.padded);
    HostTensor st_cpu = clone_host(p.state);
    {
        std::vector<TensorView> outs = {out_cpu.view, st_cpu.view};
        std::vector<TensorView> ins;
        for (auto& t : p.ins) {
            ins.push_back(t.view);
        }
        for (int64_t t = 0; t < steps; ++t) {
            run_route(Backend::CPU, p.attrs, outs, ins, what);
        }
    }

    HostTensor out_dev = make_host_zeroed(p.out.view.shape_span(), c.dt, c.padded);
    HostTensor st_dev = clone_host(p.state);
    std::vector<DeviceTensor> dev;
    for (auto& t : p.ins) {
        dev.push_back(to_device(t));
    }
    DeviceTensor od = alloc_like(out_dev.view, out_dev);
    DeviceTensor sd = alloc_like(st_dev.view, st_dev);
    {
        std::vector<TensorView> outs = {od.view, sd.view};
        std::vector<TensorView> ins;
        for (auto& d : dev) {
            ins.push_back(d.view);
        }
        for (int64_t t = 0; t < steps; ++t) {
            run_route(Backend::CUDA, p.attrs, outs, ins, what);
        }
    }
    from_device(od, out_dev);
    from_device(sd, st_dev);

    compare(out_dev, out_cpu, c.atol, c.rtol, (std::string(what) + " decode output").c_str());
    compare(st_dev, st_cpu, c.atol, c.rtol, (std::string(what) + " decode state").c_str());
}

} // anonymous namespace

// ============================================================
// Cases
// ============================================================

NNOPS_TEST(linear_attention_cuda_plain) { expect_case(Case{}, "plain"); }

NNOPS_TEST(linear_attention_cuda_beta)
{
    Case c;
    c.has_beta = true;
    expect_case(c, "beta");
}

NNOPS_TEST(linear_attention_cuda_conv)
{
    Case c;
    c.CK = 4;
    expect_case(c, "conv");
}

NNOPS_TEST(linear_attention_cuda_conv_beta)
{
    Case c;
    c.CK = 4;
    c.has_beta = true;
    c.S = 12;
    expect_case(c, "conv+beta");
}

NNOPS_TEST(linear_attention_cuda_conv_short)
{
    // Fewer taps than the four the register window holds: the oldest slots keep
    // their zero weights and the left-of-zero rows stay out of the sum.
    Case c;
    c.CK = 3;
    c.S = 9;
    expect_case(c, "conv 3 taps");
}

NNOPS_TEST(linear_attention_cuda_conv_one)
{
    Case c;
    c.CK = 1;
    c.S = 5;
    expect_case(c, "conv 1 tap");
}

NNOPS_TEST(linear_attention_cuda_conv_wide)
{
    // More taps than the ring holds: the leading ones come from global memory.
    Case c;
    c.CK = 6;
    c.S = 9;
    expect_case(c, "conv 6 taps");
}

NNOPS_TEST(linear_attention_cuda_gqa)
{
    Case c;
    c.H = 6;
    c.Hk = 3;
    c.S = 10;
    c.D = 32;
    expect_case(c, "gqa");
}

NNOPS_TEST(linear_attention_cuda_qwen3_next)
{
    Case c;
    c.H = 4;
    c.Hk = 2;   // H_v = 4: two value heads per key head
    c.Hv = 4;
    c.S = 8;
    c.D = 64;
    c.Dv = 64;
    c.CK = 4;
    c.has_beta = true;
    expect_case(c, "qwen3-next");
}

NNOPS_TEST(linear_attention_cuda_narrow_value)
{
    Case c;
    c.H = 2;
    c.Hk = 2;
    c.S = 8;
    c.D = 64;
    c.Dv = 40;   // not Dk, and not a whole column slab
    c.has_beta = true;
    expect_case(c, "narrow value");
}

NNOPS_TEST(linear_attention_cuda_dk128)
{
    Case c;
    c.H = 2;
    c.Hk = 2;
    c.S = 8;
    c.D = 128;
    c.Dv = 128;
    expect_case(c, "dk 128");
}

NNOPS_TEST(linear_attention_cuda_dk256_conv)
{
    // Dk past a thread's own 16-row group: the block walks two slots of raw
    // rows, and the four-tap fold's register taps belong to one channel each.
    Case c;
    c.H = 1;
    c.Hk = 1;
    c.S = 8;
    c.D = 256;
    c.Dv = 256;
    c.CK = 4;
    expect_case(c, "dk 256 conv");
}

NNOPS_TEST(linear_attention_cuda_dk_odd)
{
    Case c;
    c.H = 2;
    c.Hk = 2;
    c.S = 8;
    c.D = 48;   // pads to the 16-row slice
    c.Dv = 24;
    c.CK = 4;
    expect_case(c, "odd head dim");
}

NNOPS_TEST(linear_attention_cuda_narrow_key)
{
    // Dk under 16 puts one thread in every row group, so the block's column
    // slab is wider than the block — the value staging walks more than one
    // column per thread.
    Case c;
    c.H = 1;
    c.Hk = 1;
    c.S = 6;
    c.D = 8;
    c.Dv = 256;
    expect_case(c, "narrow key");
}

NNOPS_TEST(linear_attention_cuda_narrow_key_conv)
{
    // The other axis of the same split: Dk under 16 puts one thread in every
    // row group, so the value slab is two slots wide and the fold walks the
    // second one -- and the ring's zero rows are wider than the thread count.
    Case c;
    c.H = 1;
    c.Hk = 1;
    c.S = 6;
    c.D = 8;
    c.Dv = 256;
    c.CK = 4;
    expect_case(c, "narrow key conv");
}

NNOPS_TEST(linear_attention_cuda_padded)
{
    Case c;
    c.padded = true;
    c.CK = 4;
    c.has_beta = true;
    c.S = 10;
    expect_case(c, "padded");
}

NNOPS_TEST(linear_attention_cuda_long)
{
    Case c;
    c.H = 2;
    c.Hk = 2;
    c.S = 128;   // the CPU route chunks from 64 tokens up
    c.D = 64;
    c.CK = 4;
    c.has_beta = true;
    c.atol = 2e-5f;
    c.rtol = 2e-4f;
    expect_case(c, "long");
}

NNOPS_TEST(linear_attention_cuda_f16)
{
    Case c;
    c.dt = DataType::f16;
    c.H = 2;
    c.Hk = 2;
    c.S = 8;
    c.D = 64;
    c.Dv = 32;
    c.CK = 4;
    c.has_beta = true;
    c.atol = kF16AccumTol;
    c.rtol = 5e-2f;
    expect_case(c, "f16");
}

NNOPS_TEST(linear_attention_cuda_decode)
{
    Case c;
    c.H = 2;
    c.Hk = 2;
    c.S = 1;
    c.D = 64;
    c.Dv = 64;
    c.has_beta = true;
    expect_decode(c, 16, "decode");
}

// ============================================================
// The chunked-WY prototype's recurrent kernel (kernel 2)
// ============================================================
//
// The prototype reads the panels a chunk-local pass would have built (W, U,
// the gated Q and K, and the chunk decay), so the test synthesizes random ones
// and checks the recurrence against the same algebra in f32. Three roundings
// the kernel performs are mirrored: X, Aq and the state go through f16.

namespace {

namespace nb = nnops::backend::cpu;

constexpr int64_t kWyC = 64;
constexpr int64_t kWyDk = 128;
constexpr int64_t kWyDv = 128;

float rnd16(float x)
{
    return nb::half_to_float(nb::float_to_half(x));
}

struct WyProblem {
    HostTensor w, u, qe, ka, lc, out, state;
    int64_t B = 1, Hv = 1, L = 1;
    float scale = 1.0f;
};

WyProblem build_wy(int64_t B, int64_t Hv, int64_t L, float scale, uint64_t seed)
{
    WyProblem p;
    p.B = B;
    p.Hv = Hv;
    p.L = L;
    p.scale = scale;
    const auto f16 = DataType::f16;
    const auto f32 = DataType::f32;
    // The panels are drawn small on purpose: the reference emulates the
    // kernel's f16 roundings, and a state that grows into the hundreds turns
    // every sum-order flip into a whole f16 ulp (0.5 at 832), swamping the
    // comparison with quantization noise the kernel cannot avoid either.
    p.w = make_host_random(std::vector<int64_t>{B, Hv, L, kWyC, kWyDk}, f16, false, seed + 1,
                           -0.05f, 0.05f);
    p.u = make_host_random(std::vector<int64_t>{B, Hv, L, kWyC, kWyDv}, f16, false, seed + 2,
                           -0.05f, 0.05f);
    p.qe = make_host_random(std::vector<int64_t>{B, Hv, L, kWyC, kWyDk}, f16, false, seed + 3,
                            -0.05f, 0.05f);
    p.ka = make_host_random(std::vector<int64_t>{B, Hv, L, kWyC, kWyDk}, f16, false, seed + 4,
                            -0.05f, 0.05f);
    p.lc = make_host_random(std::vector<int64_t>{B, Hv, L, kWyDk}, f32, false, seed + 5, 0.5f,
                            1.0f);
    p.out = make_host_zeroed(std::vector<int64_t>{B, Hv, kWyC * L, kWyDv}, f16, false);
    p.state = make_host_random(std::vector<int64_t>{B, Hv, kWyDk, kWyDv}, f16, false, seed + 6,
                               -0.05f, 0.05f);
    return p;
}

void wy_reference(const WyProblem& p, std::vector<float>& out, std::vector<float>& state)
{
    const auto f16 = DataType::f16;
    const std::vector<float> w = to_floats(p.w.bytes.data(), f16, p.w.view.numel());
    const std::vector<float> u = to_floats(p.u.bytes.data(), f16, p.u.view.numel());
    const std::vector<float> qe = to_floats(p.qe.bytes.data(), f16, p.qe.view.numel());
    const std::vector<float> ka = to_floats(p.ka.bytes.data(), f16, p.ka.view.numel());
    const std::vector<float> lc = to_floats(p.lc.bytes.data(), DataType::f32, p.lc.view.numel());
    const std::vector<float> st_in = to_floats(p.state.bytes.data(), f16, p.state.view.numel());

    const int64_t S = kWyC * p.L;
    out.assign(static_cast<size_t>(p.B * p.Hv * S * kWyDv), 0.0f);
    state.assign(static_cast<size_t>(p.B * p.Hv * kWyDk * kWyDv), 0.0f);

    std::vector<float> x(static_cast<size_t>(kWyC * kWyDv));
    std::vector<float> aq(static_cast<size_t>(kWyC * kWyC));
    std::vector<float> sv(static_cast<size_t>(kWyDk * kWyDv));

    for (int64_t b = 0; b < p.B; ++b) {
        for (int64_t h = 0; h < p.Hv; ++h) {
            const int64_t bh = b * p.Hv + h;
            for (int64_t i = 0; i < kWyDk * kWyDv; ++i) {
                sv[static_cast<size_t>(i)] = st_in[static_cast<size_t>(bh * kWyDk * kWyDv + i)];
            }
            for (int64_t c = 0; c < p.L; ++c) {
                const float* W = &w[static_cast<size_t>((bh * p.L + c) * kWyC * kWyDk)];
                const float* U = &u[static_cast<size_t>((bh * p.L + c) * kWyC * kWyDv)];
                const float* QE = &qe[static_cast<size_t>((bh * p.L + c) * kWyC * kWyDk)];
                const float* KA = &ka[static_cast<size_t>((bh * p.L + c) * kWyC * kWyDk)];
                const float* LC = &lc[static_cast<size_t>((bh * p.L + c) * kWyDk)];

                for (int64_t r = 0; r < kWyC; ++r) {
                    for (int64_t j = 0; j < kWyDv; ++j) {
                        float acc = 0.0f;
                        for (int64_t i = 0; i < kWyDk; ++i) {
                            acc += W[r * kWyDk + i] * sv[static_cast<size_t>(i * kWyDv + j)];
                        }
                        x[static_cast<size_t>(r * kWyDv + j)] =
                            rnd16(U[r * kWyDv + j] - acc);
                    }
                }
                for (int64_t r = 0; r < kWyC; ++r) {
                    for (int64_t s2 = 0; s2 < kWyC; ++s2) {
                        float acc = 0.0f;
                        if (s2 <= r) {
                            for (int64_t i = 0; i < kWyDk; ++i) {
                                acc += QE[r * kWyDk + i] * KA[s2 * kWyDk + i];
                            }
                            acc = rnd16(acc);
                        }
                        aq[static_cast<size_t>(r * kWyC + s2)] = acc;
                    }
                }
                float* O = &out[static_cast<size_t>((bh * S + c * kWyC) * kWyDv)];
                for (int64_t r = 0; r < kWyC; ++r) {
                    for (int64_t j = 0; j < kWyDv; ++j) {
                        float acc = 0.0f;
                        for (int64_t i = 0; i < kWyDk; ++i) {
                            acc += QE[r * kWyDk + i] * sv[static_cast<size_t>(i * kWyDv + j)];
                        }
                        for (int64_t s2 = 0; s2 <= r; ++s2) {
                            acc += aq[static_cast<size_t>(r * kWyC + s2)] *
                                   x[static_cast<size_t>(s2 * kWyDv + j)];
                        }
                        O[r * kWyDv + j] = rnd16(p.scale * acc);
                    }
                }
                for (int64_t i = 0; i < kWyDk; ++i) {
                    for (int64_t j = 0; j < kWyDv; ++j) {
                        float acc = 0.0f;
                        for (int64_t s2 = 0; s2 < kWyC; ++s2) {
                            acc += KA[s2 * kWyDk + i] * x[static_cast<size_t>(s2 * kWyDv + j)];
                        }
                        sv[static_cast<size_t>(i * kWyDv + j)] =
                            rnd16(LC[i] * (sv[static_cast<size_t>(i * kWyDv + j)] + acc));
                    }
                }
            }
            for (int64_t i = 0; i < kWyDk * kWyDv; ++i) {
                state[static_cast<size_t>(bh * kWyDk * kWyDv + i)] = sv[static_cast<size_t>(i)];
            }
        }
    }
}

void expect_wy(int64_t B, int64_t Hv, int64_t L, uint64_t seed, float atol, float rtol,
               const char* what)
{
    WyProblem p = build_wy(B, Hv, L, 1.0f / std::sqrt(static_cast<float>(kWyDk)), seed);
    std::vector<float> out_ref, st_ref;
    wy_reference(p, out_ref, st_ref);

    std::vector<DeviceTensor> dev;
    for (const HostTensor* t : {&p.w, &p.u, &p.qe, &p.ka, &p.lc}) {
        dev.push_back(to_device(*t));
    }
    DeviceTensor d_out = alloc_like(p.out.view, p.out);
    DeviceTensor d_state = alloc_like(p.state.view, p.state);

    nnops::backend::cuda::LaWyParams lp;
    lp.w = dev[0].view.ptr<void>();
    lp.u = dev[1].view.ptr<void>();
    lp.qe = dev[2].view.ptr<void>();
    lp.ka = dev[3].view.ptr<void>();
    lp.lc = dev[4].view.ptr<void>();
    lp.o = d_out.view.ptr<void>();
    lp.st = d_state.view.ptr<void>();
    lp.b = B;
    lp.hv = Hv;
    lp.s = kWyC * L;
    lp.l = L;
    lp.scale = p.scale;
    NNOPS_EXPECT_TRUE(nnops::backend::cuda::la_wy_recurrent_cuda(lp, nullptr));
    CudaBuffer::sync();

    HostTensor out_dev =
        make_host_zeroed(p.out.view.shape_span(), DataType::f16, false);
    HostTensor st_dev =
        make_host_zeroed(p.state.view.shape_span(), DataType::f16, false);
    from_device(d_out, out_dev);
    from_device(d_state, st_dev);
    const std::vector<float> out_got =
        to_floats(out_dev.bytes.data(), DataType::f16, out_dev.view.numel());
    const std::vector<float> st_got =
        to_floats(st_dev.bytes.data(), DataType::f16, st_dev.view.numel());
    expect_close(out_got, out_ref, atol, rtol, (std::string(what) + " output").c_str());
    expect_close(st_got, st_ref, atol, rtol, (std::string(what) + " state").c_str());
}

} // namespace

// ============================================================
// The chunked-WY route as the operator takes it
// ============================================================
//
// The route is only representable while the panels' 1/L_s stays inside f16, so
// the gates are drawn from a trained layer's range here and nothing like the
// [-2, 0] the other cases use. The chunk is 64 rows at Dk = Dv = 128, so the
// shapes are the ones a prefill actually has; the CPU oracle is on its own
// chunked (C = 16) route at these lengths, which is a different association of
// the same sum, and the panels and the state are f16 on the GPU side.

namespace {

/// expect_case, plus the only observable the operator offers for which route it
/// took: the route's own call count.
void expect_route(const Case& c, bool want_route, const char* what)
{
    const int64_t before = nnops::backend::cuda::la_wy_route_runs();
    expect_case(c, what);
    const int64_t ran = nnops::backend::cuda::la_wy_route_runs() - before;
    if (ran != (want_route ? 1 : 0)) {
        throw std::runtime_error(std::string(what) + ": route runs " + std::to_string(ran) +
                                 ", wanted " + (want_route ? "1" : "0"));
    }
}

Case wy_case(int64_t H, int64_t Hk, int64_t Hv, int64_t S)
{
    Case c;
    c.dt = DataType::f16;
    c.H = H;
    c.Hk = Hk;
    c.Hv = Hv;
    c.S = S;
    c.D = 128;
    c.Dv = 128;
    c.CK = 4;
    c.has_beta = true;
    c.glo = -0.05f;
    c.ghi = 0.0f;
    c.xs = 0.2f;
    return c;
}

} // namespace

NNOPS_TEST(linear_attention_cuda_wy_route)
{
    // Two chunks, the conv and the delta rate: the smallest call the route
    // takes at all.
    Case c = wy_case(2, 2, 0, 128);
    c.atol = 5e-4f;
    c.rtol = 1e-2f;
    expect_route(c, true, "wy route");
}

NNOPS_TEST(linear_attention_cuda_wy_route_qwen)
{
    // Qwen3-Next's head geometry (two value heads a key head) over three
    // chunks, and the optional slots absent: no conv, no beta. A missing beta
    // is 1.0 and a missing conv is the identity, both on the panel side.
    Case c = wy_case(4, 2, 4, 192);
    c.CK = 0;
    c.has_beta = false;
    c.atol = 5e-4f;
    c.rtol = 1e-2f;
    expect_route(c, true, "wy route qwen3-next");
}

NNOPS_TEST(linear_attention_cuda_wy_route_qwen_conv)
{
    // The head geometry with everything on: the conv channel bases are the
    // packed Q | K | V blob's, which is where a key head shared by two value
    // heads can go wrong, and four chunks cross a boundary more than once.
    Case c = wy_case(4, 2, 4, 256);
    c.atol = 5e-4f;
    c.rtol = 1e-2f;
    expect_route(c, true, "wy route qwen3-next conv");
}

NNOPS_TEST(linear_attention_cuda_wy_route_falls_back)
{
    // The same geometry with a steep gate: the panels would leave f16, so the
    // operator has to run the per-token kernel and match the oracle anyway.
    Case c = wy_case(2, 2, 0, 128);
    c.glo = -2.0f;
    c.ghi = 0.0f;
    c.atol = kF16AccumTol;
    c.rtol = 5e-2f;
    expect_route(c, false, "wy route fallback");
}

NNOPS_TEST(linear_attention_cuda_chunk_mma_f32)
{
    // The f32 Dk = Dv = 128 chunked bf16 hi/lo tensor-core route, with the
    // broadcast [B, Hv, S, 1] gate layout the model's GdnPrepare emits. Two
    // heads take the split-V (V = 32) launch; twenty heads take the full
    // V = 128 launch on this 38-SM part.
    Case c;
    c.dt = DataType::f32;
    c.B = 1;
    c.H = 2;
    c.Hk = 2;
    c.S = 96;
    c.D = 128;
    c.Dv = 128;
    c.CK = 0;
    c.has_beta = true;
    c.gate_broadcast = true;
    c.glo = -1.0f;
    c.ghi = 0.0f;
    c.xs = 0.25f;
    c.atol = 5e-4f;
    c.rtol = 1e-2f;
    expect_case(c, "chunk mma split-V");

    Case wide = c;
    wide.H = 20;
    wide.Hk = 20;
    wide.S = 80;
    wide.seed = 31;
    expect_case(wide, "chunk mma full-V");
}

NNOPS_TEST(linear_attention_cuda_wy_kernel2)
{
    // Two heads, four chunks: the chain is what the kernel is about, and a
    // second head catches a head-offset mistake. A single head and two chunks
    // is the other extreme (one block, one recurrence step pair).
    //
    // The budget is the f16 roundings' own: Aq and X are rounded by both sides,
    // but the mma's f32 accumulation order is not the reference's, so an entry
    // sitting on a rounding boundary can flip by one ulp — 5e-4 of a term whose
    // scale is O(0.25), and a readout that cancels to 4e-3 amplifies it. A
    // layout error is O(0.1), three orders above this budget.
    expect_wy(1, 2, 4, 71, 2e-3f, 5e-3f, "wy kernel2");
    expect_wy(1, 1, 2, 73, 2e-3f, 5e-3f, "wy kernel2 single head");
}
}  // namespace cuda_merged_merged_linear_attention
#endif  // NNOPS_HAS_CUDA
