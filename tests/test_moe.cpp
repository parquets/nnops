/// @file test_moe.cpp
/// @brief Tests for the MoE operator (CPU and CUDA, f32/f16 and Q4_1 weights).
///
/// The kernel is checked against `reference::moe_ref`, which shares no code with
/// it. The threaded cases (the two top-K sweeps and the skewed-routing case)
/// inject a real thread pool (SimpleMoEPool) through ComputeContext; everything
/// else runs on the default context, which is sequential. The pool rendezvouses
/// its workers before any body runs, so they all start together — a broken
/// kernel that accumulates into output[token] per expert only loses an update
/// when two workers are inside their loops at once, so thread-creation stagger
/// alone makes it merely probable. Measured against a knowingly broken kernel,
/// the threaded cases caught it in about four runs out of five, hence the
/// repeats. The structural proof lives in moe_hand_computed, which pins the
/// two-phase arithmetic for k == 2 against an exact expected value.

#include "nnops/ops/moe.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/detail/half.hpp"
#include "nnops/detail/q4.hpp"

#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "nnops/ops/linear.hpp"
#include "common/cuda_test_helper.hpp"
#include <cmath>
#include <cstddef>
#include <utility>
#include "common/cuda_test_helper.hpp"

using namespace nnops;

namespace {

/// The nine positional views as the named slots moe() takes. Absent optionals
/// are empty views at both ends of the conversion, so the "omit by leaving it
/// empty" rule survives the name change.
MoEInputs moe_inputs(std::span<const TensorView> v)
{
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
    return in;
}

/// The descriptor query as the one-element vector the call sites index.
std::vector<TensorDesc> moe_out_desc(const MoEAttributes& attrs,
                                     std::span<const TensorDesc> d)
{
    TensorDesc o;
    if (!is_ok(moe_output_desc(attrs, d, o))) {
        return {};
    }
    return {o};
}

}  // namespace

namespace nnops::backend::cpu::reference {
void moe_ref(const MoEAttributes& attrs,
             TensorView& output,
             std::span<const TensorView> inputs,
             const ComputeContext& ctx);
}

/// Fixed-size pool whose workers rendezvous before the first body call (see the
/// file header).
struct SimpleMoEPool {
    explicit SimpleMoEPool(int nthreads) : nthreads_(nthreads) {
        cpu.parallel_for = [this](int64_t begin, int64_t end, const ParallelForBody& body) {
            this->parallel_for(begin, end, body);
        };
        cpu.num_threads = [this]() { return nthreads_; };
        cpu.thread_id = []() { return current_thread_id_; };
    }

    void parallel_for(int64_t begin, int64_t end, const ParallelForBody& body) {
        const int64_t count = end - begin;
        const int nw = nthreads_;

        std::atomic<int64_t> next{0};
        std::atomic<int> arrived{0};
        std::atomic<bool> go{false};

        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nw));
        for (int t = 0; t < nw; ++t) {
            workers.emplace_back([&, t]() {
                current_thread_id_ = t;
                if (arrived.fetch_add(1, std::memory_order_acq_rel) == nw - 1) {
                    go.store(true, std::memory_order_release);
                }
                while (!go.load(std::memory_order_acquire)) { /* spin */ }
                for (;;) {
                    const int64_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= count) { break; }
                    body(begin + i);
                }
            });
        }
        for (auto& w : workers) { w.join(); }
    }

    int nthreads_;
    CpuBackend cpu;
    inline static thread_local int current_thread_id_ = 0;
};

namespace {

using nnops::backend::cpu::half;
using nnops::test::XorShift128;

// ============================================================
// Problem setup
// ============================================================

/// One tensor: a shape plus f32 and f16 host buffers; the problem's dtype picks
/// the live one.
struct Buf {
    std::vector<int64_t> shape;
    std::vector<float> f32;
    std::vector<half>  f16;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) { n *= d; }
        return n;
    }

    void fill(uint64_t seed, float lo = -1.0f, float hi = 1.0f) {
        f32.resize(static_cast<size_t>(numel()));
        XorShift128 rng(seed);
        rng.fill_float(f32.data(), numel(), lo, hi);
    }

    void to_f16() { f16 = nnops::test::f32_to_f16(f32); }

    /// Rewrite f32 from the f16 values, so a reference run sees the numbers the
    /// f16 kernel saw.
    void round_trip_f16() { f32 = nnops::test::f16_to_f32(f16); }

    TensorView view(DataType dt) const {
        if (dt == DataType::f16) {
            return TensorView(shape, dt, const_cast<half*>(f16.data()), TensorLayout::Dense);
        }
        return TensorView(shape, dt, const_cast<float*>(f32.data()), TensorLayout::Dense);
    }
};

/// One expert weight in Q4_1 blocks, plus the values those blocks decode to.
/// The kernel gets `bytes`; the reference gets `decoded`, so the only thing
/// under test is the storage format, not the quantizer.
struct Q4Weight {
    std::vector<uint8_t> bytes;
    Buf decoded;

    void from(const Buf& dense) {
        const int64_t rows = dense.shape[0] * dense.shape[1];
        const int64_t cols = dense.shape[2];
        const int64_t row_bytes =
            static_cast<int64_t>(data_type_row_bytes(DataType::q4_1, cols));

        bytes.assign(static_cast<size_t>(rows * row_bytes), 0);
        decoded.shape = dense.shape;
        decoded.f32.assign(static_cast<size_t>(rows * cols), 0.0f);

        for (int64_t r = 0; r < rows; ++r) {
            uint8_t* blk = bytes.data() + r * row_bytes;
            quantize_q4(dense.f32.data() + r * cols, cols, blk);
            pack_q4(blk, cols, decoded.f32.data() + r * cols);
        }
    }

    TensorView view() const {
        return TensorView(decoded.shape, DataType::q4_1,
                          const_cast<uint8_t*>(bytes.data()), TensorLayout::Dense);
    }
};

/// A whole MoE problem: shapes, the nine buffers, and which optional ones are
/// supplied.
struct MoEProblem {
    int64_t T = 4, H = 8, E = 2, I = 8;
    DataType dtype = DataType::f32;

    Buf input, router, fc1w, fc1b, fc2w, fc2b, fc3w, fc3b, rw;
    bool has_fc1b = true, has_fc2b = true;
    bool has_fc3w = false, has_fc3b = false, has_rw = false;

    /// When set, the expert weights are Q4_1 blocks and only the reference run
    /// sees the dense values they decode to.
    bool q4_weights = false;
    Q4Weight q4_fc1w, q4_fc2w, q4_fc3w;

    /// Build with random data; fc3 and its bias are passed only when requested
    /// (SwiGLU is the only path that reads them).
    void build(uint64_t seed = 1, bool with_fc3 = false) {
        input.shape  = {T, H};
        router.shape = {T, E};
        fc1w.shape   = {E, I, H};
        fc1b.shape   = {E, I};
        fc2w.shape   = {E, H, I};
        fc2b.shape   = {E, H};
        fc3w.shape   = {E, I, H};
        fc3b.shape   = {E, I};
        rw.shape     = {T, E};

        input.fill(seed + 1);
        router.fill(seed + 2);
        fc1w.fill(seed + 3);
        fc1b.fill(seed + 4);
        fc2w.fill(seed + 5);
        fc2b.fill(seed + 6);
        fc3w.fill(seed + 7);
        fc3b.fill(seed + 8);
        rw.fill(seed + 9);

        has_fc3w = with_fc3;
        has_fc3b = with_fc3;
    }

    /// Fuse gate and value into one 2I-wide fc1 row — the Interleaved/Block
    /// SwiGLU layouts — and drop fc3, as a model with packed weights supplies
    /// it. The row order itself is the layout, so random weights are valid for
    /// either.
    void fuse_swiglu(uint64_t seed) {
        fc1w.shape = {E, 2 * I, H};
        fc1b.shape = {E, 2 * I};
        fc1w.fill(seed + 3);
        fc1b.fill(seed + 4);
        has_fc3w = false;
        has_fc3b = false;
    }

    void to_f16_all() {
        for (Buf* b : all()) { b->to_f16(); }
        dtype = DataType::f16;
    }

    void round_trip_f16_all() {
        for (Buf* b : all()) { b->round_trip_f16(); }
        dtype = DataType::f32;
    }

    std::vector<Buf*> all() {
        std::vector<Buf*> bufs = {&input, &router, &fc1w, &fc2w};
        if (has_fc1b) { bufs.push_back(&fc1b); }
        if (has_fc2b) { bufs.push_back(&fc2b); }
        if (has_fc3w) { bufs.push_back(&fc3w); }
        if (has_fc3b) { bufs.push_back(&fc3b); }
        if (has_rw)   { bufs.push_back(&rw); }
        return bufs;
    }

    /// Quantize the expert weights to Q4_1; the decoded values stay available
    /// for the reference run.
    void quantize_weights() {
        q4_fc1w.from(fc1w);
        q4_fc2w.from(fc2w);
        if (has_fc3w) { q4_fc3w.from(fc3w); }
        q4_weights = true;
    }

    /// All nine inputs; absent optionals are empty views, so the op's
    /// `is_empty()` handling is exercised rather than truncated away. With
    /// @p quantized the weights are handed over as their Q4_1 blocks.
    std::vector<TensorView> inputs(DataType dt, bool quantized = false) {
        // Quantized: the blocks. Otherwise, if the problem is a quantized one,
        // the decoded values — the reference must see exactly what the kernel
        // decodes, and it always runs in f32.
        const auto weight_view = [&](const Buf& dense, const Q4Weight& q) {
            if (!q4_weights) { return dense.view(dt); }
            return quantized ? q.view() : q.decoded.view(DataType::f32);
        };

        std::vector<TensorView> ins;
        ins.reserve(9);
        ins.push_back(input.view(dt));
        ins.push_back(router.view(dt));
        ins.push_back(weight_view(fc1w, q4_fc1w));
        ins.push_back(has_fc1b ? fc1b.view(dt) : TensorView{});
        ins.push_back(weight_view(fc2w, q4_fc2w));
        ins.push_back(has_fc2b ? fc2b.view(dt) : TensorView{});
        ins.push_back(has_fc3w ? weight_view(fc3w, q4_fc3w) : TensorView{});
        ins.push_back(has_fc3b ? fc3b.view(dt) : TensorView{});
        ins.push_back(has_rw   ? rw.view(dt)   : TensorView{});
        return ins;
    }

    std::vector<int64_t> out_shape() const { return {T, H}; }
};

// ============================================================
// Runners
// ============================================================

/// Run the kernel at `dt` or the f32 reference, and return the output as f32.
std::vector<float> run_moe(MoEProblem& p, const MoEAttributes& attrs,
                           const ComputeContext& ctx, DataType dt, bool use_ref)
{
    auto ins = p.inputs(dt, p.q4_weights && !use_ref);
    const auto oshape = p.out_shape();
    const size_t n_out = static_cast<size_t>(p.T * p.H);

    std::vector<float> out_f32;
    std::vector<half>  out_f16;
    TensorView out;
    if (dt == DataType::f16) {
        out_f16.resize(n_out);
        out = TensorView(oshape, DataType::f16, out_f16.data(), TensorLayout::Dense);
    } else {
        out_f32.assign(n_out, 0.0f);
        out = TensorView(oshape, DataType::f32, out_f32.data(), TensorLayout::Dense);
    }

    if (use_ref) {
        nnops::backend::cpu::reference::moe_ref(attrs, out, ins, ctx);
    } else {
        NNOPS_EXPECT_TRUE(is_ok(moe(attrs, out, moe_inputs(ins), ctx)));
    }

    if (dt == DataType::f16) { return nnops::test::f16_to_f32(out_f16); }
    return out_f32;
}

std::vector<float> run_kernel(MoEProblem& p, const MoEAttributes& attrs,
                              const ComputeContext& ctx = {})
{
    return run_moe(p, attrs, ctx, p.dtype, /*use_ref=*/false);
}

std::vector<float> run_ref(MoEProblem& p, const MoEAttributes& attrs)
{
    return run_moe(p, attrs, ComputeContext{}, DataType::f32, /*use_ref=*/true);
}

// ============================================================
// Comparison
// ============================================================

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b)
{
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, std::abs(a[i] - b[i]));
    }
    return worst;
}

/// allclose-style check (atol + rtol*|expected|) naming the worst element, so a
/// failure is diagnosable without a debugger.
void expect_close(const std::vector<float>& got, const std::vector<float>& want,
                  float rtol, float atol, const std::string& what)
{
    if (got.size() != want.size()) {
        throw std::runtime_error(what + ": size mismatch");
    }
    bool bad = false;
    float worst_excess = 0.0f;
    size_t worst_i = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float d = std::abs(got[i] - want[i]);
        const float thr = atol + rtol * std::max(std::abs(got[i]), std::abs(want[i]));
        if (d > thr && (d - thr) > worst_excess) {
            worst_excess = d - thr;
            worst_i = i;
            bad = true;
        }
    }
    if (bad) {
        throw std::runtime_error(what + ": element " + std::to_string(worst_i) +
                                 " got " + std::to_string(got[worst_i]) +
                                 " want " + std::to_string(want[worst_i]) +
                                 " (excess " + std::to_string(worst_excess) + ")");
    }
}

void expect_matches_ref(MoEProblem& p, const MoEAttributes& attrs,
                        const ComputeContext& ctx = {},
                        float rtol = 1e-4f, float atol = 1e-5f,
                        const std::string& what = "moe")
{
    auto got  = run_kernel(p, attrs, ctx);
    auto want = run_ref(p, attrs);
    expect_close(got, want, rtol, atol, what);
}

// ============================================================
// Tests
// ============================================================

// Descriptor / workspace contract: shape- and dtype-preserving, and no
// caller-side workspace (staging comes from the internal pool).
NNOPS_TEST(moe_output_desc)
{
    MoEAttributes attrs;
    TensorDesc d;
    d.layout = TensorLayout::Dense;
    d.dtype  = DataType::f32;
    d.rank   = 2;
    d.dims   = {4, 8};

    const std::vector<TensorDesc> ins(5, d);
    const auto descs = moe_out_desc(attrs, ins);

    NNOPS_EXPECT_EQ(descs.size(), size_t(1));
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(4));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(8));
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);

    // Rank is carried through as-is: only the trailing dim is the hidden size.
    TensorDesc d3 = d;
    d3.rank = 3;
    d3.dims = {2, 3, 8};
    const std::vector<TensorDesc> ins3(5, d3);
    const auto descs3 = moe_out_desc(attrs, ins3);
    NNOPS_EXPECT_EQ(descs3[0].rank, int64_t(3));
    NNOPS_EXPECT_EQ(descs3[0].dims[2], int64_t(8));
}

// Small expert: M*N*K stays under GEMM_FAST_PATH_THRESHOLD, so the inner GEMMs
// take the naive small path. expert_gemm memsets the output first, so nothing
// left in recycled pool memory survives into the GEMM.
NNOPS_TEST(moe_f32_small_experts)
{
    MoEProblem p;
    p.T = 3; p.H = 4; p.E = 2; p.I = 4;
    p.build(/*seed=*/11);

    MoEAttributes attrs;
    attrs.k = 1;
    attrs.activation = MoEActivation::Silu;

    expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, "moe_f32_small k=1");
}

// Large enough that H*I*n_e clears the threshold and the tiled MMA path runs.
NNOPS_TEST(moe_f32_tiled_path)
{
    MoEProblem p;
    p.T = 64; p.H = 128; p.E = 8; p.I = 256;
    p.build(/*seed=*/21);

    MoEAttributes attrs;
    attrs.k = 2;
    attrs.activation = MoEActivation::Silu;

    expect_matches_ref(p, attrs, {}, 1e-4f, 1e-4f, "moe_f32_tiled k=2");
}

// No biases at all: inputs[3] and inputs[5] arrive empty.
NNOPS_TEST(moe_f32_no_biases)
{
    MoEProblem p;
    p.T = 8; p.H = 16; p.E = 4; p.I = 16;
    p.build(/*seed=*/31);
    p.has_fc1b = false;
    p.has_fc2b = false;

    MoEAttributes attrs;
    attrs.k = 2;

    expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, "moe_f32_no_biases");
}

// Only one of the two biases present, to pin down the optional-input indexing.
NNOPS_TEST(moe_f32_fc2_bias_only)
{
    MoEProblem p;
    p.T = 6; p.H = 16; p.E = 3; p.I = 16;
    p.build(/*seed=*/41);
    p.has_fc1b = false;

    MoEAttributes attrs;
    attrs.k = 2;

    expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, "moe_f32_fc2_bias_only");
}

// The core top-K > 1 case under real threads: every token is served by k == E
// experts, so all workers pass through the accumulate step. E is pinned to the
// pool size so all experts are in flight at once; the repeats are there because
// detection is probabilistic (see the file header).
NNOPS_TEST(moe_f32_topk_threaded)
{
    MoEProblem p;
    p.T = 4096; p.H = 64; p.E = 4; p.I = 8;
    p.build(/*seed=*/51);

    MoEAttributes attrs;
    attrs.k = 4;
    attrs.activation = MoEActivation::Gelu;

    SimpleMoEPool pool(4);
    ComputeContext ctx;
    ctx.cpu = pool.cpu;

    auto want = run_ref(p, attrs);
    for (int rep = 0; rep < 3; ++rep) {
        auto got = run_kernel(p, attrs, ctx);
        expect_close(got, want, 1e-4f, 1e-4f,
                     "moe_f32_topk_threaded rep " + std::to_string(rep));
    }
}

// Same, with an expert count that does not divide the worker count and a k that
// splits every expert group unevenly, so the tasks finish at different times
// instead of all at once.
NNOPS_TEST(moe_f32_topk_threaded_uneven)
{
    MoEProblem p;
    p.T = 1024; p.H = 32; p.E = 7; p.I = 8;
    p.build(/*seed=*/61);

    MoEAttributes attrs;
    attrs.k = 5;
    attrs.activation = MoEActivation::Relu;

    SimpleMoEPool pool(6);
    ComputeContext ctx;
    ctx.cpu = pool.cpu;

    auto want = run_ref(p, attrs);
    for (int rep = 0; rep < 4; ++rep) {
        auto got = run_kernel(p, attrs, ctx);
        expect_close(got, want, 1e-4f, 1e-4f,
                     "moe_f32_topk_threaded_uneven rep " + std::to_string(rep));
    }
}

// Skewed routing with a long token tail: the dominant expert collects about
// three times its fair share of rows, so the row split cuts it into chunks and
// the blocks share it instead of each walking the whole tail. The reference is
// oblivious to the grid, so this pins the chunk boundaries and the per-chunk
// gather / FC2 offsets.
NNOPS_TEST(moe_skewed_routing_threaded)
{
    MoEProblem p;
    p.T = 512; p.H = 64; p.E = 4; p.I = 96;
    p.build(/*seed=*/62);

    // ~70% of the tokens to expert 0, ~20% to expert 1, the rest spread.
    for (int64_t t = 0; t < p.T; ++t) {
        const int64_t band = t % 10;
        for (int64_t e = 0; e < p.E; ++e) {
            int64_t winner;
            if (band < 7) { winner = 0; }
            else if (band < 9) { winner = 1; }
            else { winner = 2 + (t / 10) % 2; }
            p.router.f32[static_cast<size_t>(t * p.E + e)] =
                (e == winner) ? 6.0f : -6.0f;
        }
    }

    MoEAttributes attrs;
    attrs.k = 1;
    attrs.activation = MoEActivation::Gelu;

    SimpleMoEPool pool(8);
    ComputeContext ctx;
    ctx.cpu = pool.cpu;

    auto want = run_ref(p, attrs);
    for (int rep = 0; rep < 3; ++rep) {
        auto got = run_kernel(p, attrs, ctx);
        expect_close(got, want, 1e-4f, 1e-4f,
                     "moe_skewed_routing_threaded rep " + std::to_string(rep));
    }
}

// Renormalization on and off must both track the reference.
NNOPS_TEST(moe_normalize_routing_weights)
{
    MoEProblem p;
    p.T = 12; p.H = 16; p.E = 4; p.I = 16;
    p.build(/*seed=*/71);

    MoEAttributes plain;
    plain.k = 2;
    expect_matches_ref(p, plain, {}, 1e-4f, 1e-5f, "moe normalize=off");

    MoEAttributes norm = plain;
    norm.normalize_routing_weights = true;
    expect_matches_ref(p, norm, {}, 1e-4f, 1e-5f, "moe normalize=on");

    // Renormalizing the top-2 of a 4-way softmax must actually change the
    // output, otherwise the case above proves nothing.
    NNOPS_EXPECT_TRUE(max_abs_diff(run_kernel(p, plain), run_kernel(p, norm)) > 1e-3f);
}

// A separate mixing-weight table: selection still comes from softmax(logits),
// the weights come from router_weights[t, id]. Checked with and without the
// renormalization on top.
NNOPS_TEST(moe_router_weights)
{
    MoEProblem p;
    p.T = 10; p.H = 16; p.E = 4; p.I = 16;
    p.build(/*seed=*/81);
    p.has_rw = true;
    // Small positive weights in [0.1, 0.6) so renormalization is well-conditioned.
    XorShift128 rng(999);
    rng.fill_float(p.rw.f32.data(), p.rw.numel(), 0.1f, 0.6f);

    MoEAttributes attrs;
    attrs.k = 2;
    expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, "moe router_weights");

    attrs.normalize_routing_weights = true;
    expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, "moe router_weights + normalize");

    // router_weights must be *used*: q has the same seed but no weight table, so
    // it falls back to the softmax probabilities and must differ.
    MoEProblem q;
    q.T = 10; q.H = 16; q.E = 4; q.I = 16;
    q.build(/*seed=*/81);

    MoEAttributes plain;
    plain.k = 2;
    NNOPS_EXPECT_TRUE(max_abs_diff(run_kernel(p, plain), run_kernel(q, plain)) > 1e-3f);
}

// Every router gating function must track the reference, and each must actually
// change the result — a kernel-vs-reference comparison alone would pass
// vacuously if the attribute were ignored, since both sides would ignore it
// together.
NNOPS_TEST(moe_router_gating_functions)
{
    const MoERouterGating modes[] = {MoERouterGating::Softmax, MoERouterGating::Sigmoid,
                                     MoERouterGating::SqrtSoftplus};
    const char* names[] = {"softmax", "sigmoid", "sqrt_softplus"};

    MoEProblem p;
    p.T = 12; p.H = 16; p.E = 4; p.I = 16;
    p.build(/*seed=*/61);

    std::vector<std::vector<float>> outs;
    for (int i = 0; i < 3; ++i) {
        MoEAttributes attrs;
        attrs.k = 2;
        attrs.router_gating = modes[i];
        expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f,
                           std::string("moe gating ") + names[i]);
        outs.push_back(run_kernel(p, attrs));
    }

    // Pairwise distinct: the three score the same logits differently, so their
    // mixing weights differ (softmax renormalizes the row, the other two do not).
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            NNOPS_EXPECT_TRUE(max_abs_diff(outs[i], outs[j]) > 1e-3f);
        }
    }
}

// Hand-computed routing weights, one gating function at a time, on a problem
// where the output *is* the selected routing weight:
//
//   T = 1, H = 1, E = 3, I = 1, k = 1, Identity activation, no biases
//   x = [1], every expert weight = 1  =>  out = the selected expert's weight
//
//   logits = [0, 1, 2]  ->  argmax is expert 2 under all three functions:
//     softmax      e^2/(1+e+e^2)        = 0.665240956
//     sigmoid      1/(1+e^-2)           = 0.880797078
//     sqrt_softplus sqrt(ln(1+e^2))     = 1.458399418
//
// The three are all monotonic in the logits, so they select the *same* expert
// and only disagree on the weight — which is exactly the property being pinned
// here. (It also means a 2-expert case would prove nothing: softmax([0,b]) is
// sigmoid(b), so the two coincide.)
NNOPS_TEST(moe_sigmoid_routing_hand_computed)
{
    MoEProblem p;
    p.T = 1; p.H = 1; p.E = 3; p.I = 1;
    p.build(/*seed=*/601);
    p.has_fc1b = false;
    p.has_fc2b = false;

    p.input.f32  = {1.0f};
    p.router.f32 = {0.0f, 1.0f, 2.0f};
    p.fc1w.f32   = {1.0f, 1.0f, 1.0f};
    p.fc2w.f32   = {1.0f, 1.0f, 1.0f};

    const MoERouterGating modes[] = {MoERouterGating::Softmax, MoERouterGating::Sigmoid,
                                     MoERouterGating::SqrtSoftplus};
    const float expect[] = {0.665240956f, 0.880797078f, 1.458399418f};

    for (int i = 0; i < 3; ++i) {
        MoEAttributes attrs;
        attrs.k = 1;
        attrs.activation = MoEActivation::Identity;
        attrs.router_gating = modes[i];

        auto got = run_kernel(p, attrs);
        NNOPS_EXPECT_EQ(got.size(), size_t(1));
        NNOPS_EXPECT_NEAR(got[0], expect[i], 1e-5f);

        // Same numbers through the reference: the two agree on the score, not
        // just on the final value.
        expect_close(got, run_ref(p, attrs), 0.0f, 1e-5f, "moe gating hand computed");
    }
}

// The routed scaling factor is llama.cpp's w_scale / DeepSeek-V3's 2.5. It is a
// pure multiplier on the routed output — the experts are combined linearly in
// the routing weight — which pins its semantics independently of the reference.
NNOPS_TEST(moe_routed_scaling_factor)
{
    MoEProblem p;
    p.T = 10; p.H = 16; p.E = 4; p.I = 16;
    p.build(/*seed=*/91);

    MoEAttributes attrs;
    attrs.k = 2;
    expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, "moe scale=1");

    MoEAttributes scaled = attrs;
    scaled.routed_scaling_factor = 2.5f;
    expect_matches_ref(p, scaled, {}, 1e-4f, 1e-5f, "moe scale=2.5");

    auto plain_out  = run_kernel(p, attrs);
    auto scaled_out = run_kernel(p, scaled);
    NNOPS_EXPECT_TRUE(max_abs_diff(plain_out, scaled_out) > 1e-3f);
    for (size_t i = 0; i < plain_out.size(); ++i) {
        NNOPS_EXPECT_NEAR(scaled_out[i], 2.5f * plain_out[i], 1e-4f);
    }
}

// The DeepSeek-V3 combination: sigmoid scoring, renormalize the top-K, then
// scale. Sigmoid scores do not sum to 1 and the renormalization is what puts
// them back on the softmax scale — so it must genuinely matter here.
NNOPS_TEST(moe_sigmoid_routing_normalized)
{
    MoEProblem p;
    p.T = 12; p.H = 16; p.E = 8; p.I = 16;
    p.build(/*seed=*/101);

    MoEAttributes attrs;
    attrs.k = 2;
    attrs.router_gating = MoERouterGating::Sigmoid;
    attrs.normalize_routing_weights = true;
    attrs.routed_scaling_factor = 2.5f;
    expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, "moe sigmoid+normalize+scale");

    MoEAttributes raw = attrs;
    raw.normalize_routing_weights = false;
    NNOPS_EXPECT_TRUE(max_abs_diff(run_kernel(p, attrs), run_kernel(p, raw)) > 1e-3f);
}

// SqrtSoftplus over logits that run past the guard at 20 (above it the kernel
// returns x instead of log1p(exp(x))). The reference takes the same branch, so
// agreement alone proves nothing here — the finiteness check is what catches a
// missing guard, since exp(100) is inf and sqrt(inf) is still inf.
//
// The logits are laid out explicitly rather than randomly: the fill here is
// uniform over [-1, 1] and never reaches even the guard at 20, let alone the
// ~88.7 past which a missing guard would show up as inf.
NNOPS_TEST(moe_sqrt_softplus_routing_large_logits)
{
    MoEProblem p;
    p.T = 6; p.H = 8; p.E = 4; p.I = 8;
    p.build(/*seed=*/111);
    p.router.f32 = {
        -1000.0f,  -50.0f,    0.0f,   95.0f,   // -1000 underflows to softplus 0
         -95.0f,   50.0f,   20.0f,  100.0f,
          80.0f,   88.0f,   90.0f,  120.0f,   // 88.7 is the overflow threshold
         -120.0f,  -90.0f,  -20.0f,   30.0f,
           0.0f,     0.0f,    0.0f,    0.0f,
         200.0f, -200.0f,   89.0f,  -89.0f,
    };

    MoEAttributes attrs;
    attrs.k = 2;
    attrs.router_gating = MoERouterGating::SqrtSoftplus;
    expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, "moe sqrt_softplus large logits");

    // sqrt(softplus(95)) is sqrt(95) ~ 9.7 under the guard; without it the score
    // is inf and so is the output.
    for (float v : run_kernel(p, attrs)) {
        NNOPS_EXPECT_TRUE(std::isfinite(v));
    }
}

// Every non-gated activation.
NNOPS_TEST(moe_activations)
{
    const MoEActivation acts[] = {MoEActivation::Relu, MoEActivation::Gelu,
                                  MoEActivation::Silu, MoEActivation::Identity};
    const char* names[] = {"relu", "gelu", "silu", "identity"};

    for (int i = 0; i < 4; ++i) {
        MoEProblem p;
        p.T = 9; p.H = 16; p.E = 3; p.I = 16;
        p.build(static_cast<uint64_t>(100 + i));

        MoEAttributes attrs;
        attrs.k = 2;
        attrs.activation = acts[i];

        expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f,
                           std::string("moe activation ") + names[i]);
    }
}

// SwiGLU with the Separate (fc3) layout, including the non-default GPT-OSS
// scaling and a finite clamp — the clamping branch is otherwise never entered.
NNOPS_TEST(moe_swiglu_separate)
{
    MoEProblem p;
    p.T = 12; p.H = 16; p.E = 4; p.I = 24;
    p.build(/*seed=*/201, /*with_fc3=*/true);

    MoEAttributes attrs;
    attrs.k = 2;
    attrs.activation = MoEActivation::SwiGLU;
    attrs.swiglu_layout = SwiGLULayout::Separate;

    // Standard SwiGLU first (alpha=1, beta=0, no clamp).
    expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, "moe swiglu swiglu");

    // GPT-OSS parameters, with the clamp active.
    attrs.activation_alpha = 1.702f;
    attrs.activation_beta  = 1.0f;
    attrs.swiglu_limit     = 7.0f;
    expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, "moe swiglu gpt-oss params");

    // A very tight limit forces the clamp on essentially every element, so the
    // clamped and unclamped results must differ.
    MoEAttributes tight = attrs;
    tight.swiglu_limit = 0.1f;
    NNOPS_EXPECT_TRUE(max_abs_diff(run_kernel(p, attrs), run_kernel(p, tight)) > 1e-3f);
}

// The fused SwiGLU layouts pack gate and value into fc1 (fc1_out == 2 * I):
// Interleaved pairs them adjacently (GPT-OSS), Block concatenates the halves
// (Llama/Gemma). One GEMM covers both halves, so what is under test is that the
// combine picks the right rows and that FC2 sees the compact I-wide result.
NNOPS_TEST(moe_swiglu_fused_layouts)
{
    const SwiGLULayout layouts[] = {SwiGLULayout::Interleaved, SwiGLULayout::Block};
    const char* names[] = {"moe swiglu interleaved", "moe swiglu block"};

    for (int i = 0; i < 2; ++i) {
        MoEProblem p;
        p.T = 12; p.H = 16; p.E = 4; p.I = 24;
        p.build(/*seed=*/211);
        p.fuse_swiglu(/*seed=*/211);

        MoEAttributes attrs;
        attrs.k = 2;
        attrs.activation = MoEActivation::SwiGLU;
        attrs.swiglu_layout = layouts[i];
        attrs.normalize_routing_weights = true;

        const std::string name = names[i];
        expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, name);

        // GPT-OSS parameters enter the clamp and the value offset.
        attrs.activation_alpha = 1.702f;
        attrs.activation_beta  = 1.0f;
        attrs.swiglu_limit     = 7.0f;
        expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, name + " gpt-oss params");
    }
}

// Same layouts through f16 and Q4_1 weights: the fused row is what both the
// combine and the block-packed FC2 input address.
NNOPS_TEST(moe_swiglu_fused_f16_q4_1)
{
    const SwiGLULayout layouts[] = {SwiGLULayout::Interleaved, SwiGLULayout::Block};
    const char* names[] = {"moe swiglu interleaved", "moe swiglu block"};

    for (int i = 0; i < 2; ++i) {
        const std::string name = names[i];

        {
            MoEProblem p;
            p.T = 8; p.H = 32; p.E = 4; p.I = 32;
            p.build(/*seed=*/213);
            p.fuse_swiglu(/*seed=*/213);

            MoEAttributes attrs;
            attrs.k = 2;
            attrs.activation = MoEActivation::SwiGLU;
            attrs.swiglu_layout = layouts[i];

            p.to_f16_all();
            auto got = run_kernel(p, attrs);
            p.round_trip_f16_all();
            auto want = run_ref(p, attrs);
            expect_close(got, want, 0.0f, nnops::test::kF16AccumTol, name + " f16");
        }

        {
            MoEProblem p;
            p.T = 6; p.H = 40; p.E = 3; p.I = 70;
            p.build(/*seed=*/214);
            p.fuse_swiglu(/*seed=*/214);
            p.quantize_weights();

            MoEAttributes attrs;
            attrs.k = 2;
            attrs.activation = MoEActivation::SwiGLU;
            attrs.swiglu_layout = layouts[i];

            expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, name + " q4_1");
        }
    }
}

// GeGLU: the same three layouts and combine, with GeLU standing in for the
// alpha-scaled SiLU on the gate half — the Gemma FFN.
NNOPS_TEST(moe_geglu)
{
    {
        MoEProblem p;
        p.T = 12; p.H = 16; p.E = 4; p.I = 24;
        p.build(/*seed=*/221, /*with_fc3=*/true);

        MoEAttributes attrs;
        attrs.k = 2;
        attrs.activation = MoEActivation::GeGLU;
        attrs.swiglu_layout = SwiGLULayout::Separate;
        expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, "moe geglu separate");

        // beta and the clamp apply to the gated forms alike, while alpha is
        // SiLU's alone: changing it must leave a GeGLU result untouched.
        MoEAttributes tuned = attrs;
        tuned.activation_beta = 0.5f;
        tuned.swiglu_limit = 7.0f;
        tuned.activation_alpha = 1.702f;
        expect_matches_ref(p, tuned, {}, 1e-4f, 1e-5f, "moe geglu beta+clamp");

        MoEAttributes other_alpha = tuned;
        other_alpha.activation_alpha = 0.5f;
        NNOPS_EXPECT_TRUE(max_abs_diff(run_kernel(p, tuned),
                                       run_kernel(p, other_alpha)) == 0.0f);
    }

    const SwiGLULayout layouts[] = {SwiGLULayout::Interleaved, SwiGLULayout::Block};
    const char* names[] = {"moe geglu interleaved", "moe geglu block"};
    for (int i = 0; i < 2; ++i) {
        MoEProblem p;
        p.T = 12; p.H = 16; p.E = 4; p.I = 24;
        p.build(/*seed=*/222);
        p.fuse_swiglu(/*seed=*/222);

        MoEAttributes attrs;
        attrs.k = 2;
        attrs.activation = MoEActivation::GeGLU;
        attrs.swiglu_layout = layouts[i];
        attrs.normalize_routing_weights = true;
        expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, names[i]);
    }
}

// Every token routed to one expert, leaving the others with n_e == 0. The
// empty-expert path must skip its GEMMs rather than launch zero-sized ones.
NNOPS_TEST(moe_skewed_routing_empty_experts)
{
    MoEProblem p;
    p.T = 16; p.H = 16; p.E = 4; p.I = 16;
    p.build(/*seed=*/301);

    // Expert 0 dominates; experts 1..3 are pushed far below it.
    for (int64_t t = 0; t < p.T; ++t) {
        for (int64_t e = 0; e < p.E; ++e) {
            p.router.f32[static_cast<size_t>(t * p.E + e)] = (e == 0) ? 20.0f : -20.0f;
        }
    }

    MoEAttributes attrs;
    attrs.k = 1;

    expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, "moe skewed routing");

    // Sanity: the empty experts really were skipped. Every token went to expert
    // 0, so scrambling the weights of experts 1..3 must not move the output.
    auto before = run_kernel(p, attrs);
    for (size_t i = static_cast<size_t>(p.I * p.H); i < p.fc1w.f32.size(); ++i) {
        p.fc1w.f32[i] = 1234.0f;
    }
    for (size_t i = static_cast<size_t>(p.H * p.I); i < p.fc2w.f32.size(); ++i) {
        p.fc2w.f32[i] = -1234.0f;
    }
    auto after = run_kernel(p, attrs);
    expect_close(after, before, 0.0f, 0.0f, "moe skewed routing ignores empty experts");
}

// Ties go to the lower expert index. Both experts carry identical weights and
// both logits are 0, so the tie is exact; the mixing weight comes from
// router_weights, which turns the selected index into an output scale (table A:
// expert 0 -> 1.0, expert 1 -> 2.0).
NNOPS_TEST(moe_tie_break_prefers_lower_index)
{
    MoEProblem p;
    p.T = 6; p.H = 8; p.E = 2; p.I = 8;
    p.build(/*seed=*/401);
    p.has_rw = true;

    // Identical experts: copy expert 0's weights over expert 1's.
    const auto copy_expert = [](Buf& b, int64_t per_expert) {
        std::copy_n(b.f32.begin(), static_cast<size_t>(per_expert),
                    b.f32.begin() + static_cast<size_t>(per_expert));
    };
    copy_expert(p.fc1w, p.I * p.H);
    copy_expert(p.fc1b, p.I);
    copy_expert(p.fc2w, p.H * p.I);
    copy_expert(p.fc2b, p.H);

    // Identical logits -> an exact tie in the softmax.
    std::fill(p.router.f32.begin(), p.router.f32.end(), 0.0f);

    MoEAttributes attrs;
    attrs.k = 1;

    // Weight table A: expert 0 -> 1.0, expert 1 -> 2.0.
    for (int64_t t = 0; t < p.T; ++t) {
        p.rw.f32[static_cast<size_t>(t * 2 + 0)] = 1.0f;
        p.rw.f32[static_cast<size_t>(t * 2 + 1)] = 2.0f;
    }
    auto lower = run_kernel(p, attrs);
    auto lower_ref = run_ref(p, attrs);  // must see table A as well

    // Weight table B: expert 0 -> 2.0, expert 1 -> 1.0. Same weights, swapped.
    for (int64_t t = 0; t < p.T; ++t) {
        p.rw.f32[static_cast<size_t>(t * 2 + 0)] = 2.0f;
        p.rw.f32[static_cast<size_t>(t * 2 + 1)] = 1.0f;
    }
    auto alt = run_kernel(p, attrs);

    // Table A must land on expert 0's weight (1.0), table B on the same expert's
    // weight (2.0): so alt == 2 * lower, and neither is the expert-1 branch.
    NNOPS_EXPECT_TRUE(max_abs_diff(lower, alt) > 1e-3f);
    for (size_t i = 0; i < lower.size(); ++i) {
        NNOPS_EXPECT_NEAR(alt[i], 2.0f * lower[i], 1e-5f);
    }

    // And the reference must agree with the kernel on the same tie.
    expect_close(lower, lower_ref, 1e-4f, 1e-5f, "moe tie-break");
}

// Hand-computed 2x2 case: no threading, just the routing arithmetic checked
// against numbers worked out on paper.
//
//   x = [1, 2], logits = [0, 0] -> p = [0.5, 0.5], k = 2 (both, in index order)
//   expert 0: W1 = I, W2 = I        -> out0 = [1, 2]
//   expert 1: W1 = swap, W2 = I     -> out1 = [2, 1]
//   output = 0.5*[1,2] + 0.5*[2,1]  = [1.5, 1.5]
//
// Both experts serve the same single token, which is exactly the case that a
// per-expert `out[token] +=` update would corrupt.
NNOPS_TEST(moe_hand_computed)
{
    MoEProblem p;
    p.T = 1; p.H = 2; p.E = 2; p.I = 2;
    p.build(/*seed=*/501);
    p.has_fc1b = false;
    p.has_fc2b = false;

    p.input.f32 = {1.0f, 2.0f};
    p.router.f32 = {0.0f, 0.0f};

    p.fc1w.f32 = {1.0f, 0.0f,   0.0f, 1.0f,    // expert 0: identity
                  0.0f, 1.0f,   1.0f, 0.0f};  // expert 1: swap
    p.fc2w.f32 = {1.0f, 0.0f,   0.0f, 1.0f,    // expert 0: identity
                  1.0f, 0.0f,   0.0f, 1.0f};  // expert 1: identity

    MoEAttributes attrs;
    attrs.k = 2;
    attrs.activation = MoEActivation::Identity;

    auto got = run_kernel(p, attrs);
    NNOPS_EXPECT_EQ(got.size(), size_t(2));
    NNOPS_EXPECT_NEAR(got[0], 1.5f, 1e-6f);
    NNOPS_EXPECT_NEAR(got[1], 1.5f, 1e-6f);

    // Same numbers via the reference, so the two implementations agree on the
    // routing order and the mixing arithmetic, not just on the final value.
    auto want = run_ref(p, attrs);
    expect_close(got, want, 0.0f, 1e-6f, "moe hand computed");
}

// A single expert with k == 1: the degenerate case where top-K is trivial.
NNOPS_TEST(moe_single_expert)
{
    MoEProblem p;
    p.T = 5; p.H = 16; p.E = 1; p.I = 16;
    p.build(/*seed=*/601);

    MoEAttributes attrs;
    attrs.k = 1;

    expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, "moe single expert");
}

// f16: the kernel runs the whole FC1 -> activation -> FC2 chain in f16, while
// the reference recomputes the same problem in f32. Both see the same inputs —
// the f16 buffers are converted back to f32 for the reference — so the tolerance
// only has to cover the f16 chain, and kF16AccumTol is the arch-specific bound
// the other f16 GEMM-family tests share (x86 widens to f32 and adds there,
// aarch64 accumulates in native fp16). It is sized for K near 256, and this case
// runs K = 32 twice (H = I = 32), so the margin is wide.
NNOPS_TEST(moe_f16)
{
    MoEProblem p;
    p.T = 8; p.H = 32; p.E = 4; p.I = 32;
    p.build(/*seed=*/701);

    MoEAttributes attrs;
    attrs.k = 2;
    attrs.activation = MoEActivation::Silu;

    p.to_f16_all();
    auto got = run_kernel(p, attrs);

    // Feed the reference exactly the values the kernel consumed.
    p.round_trip_f16_all();
    auto want = run_ref(p, attrs);

    expect_close(got, want, 0.0f, nnops::test::kF16AccumTol, "moe f16");
}

// Q4_1 expert weights: the kernel slices the block stream by row and MatMul
// decodes inside its GEMM, while the reference sees the values those blocks
// decode to. H and I are both off the 32-value block, so every weight row ends
// in a partial block.
NNOPS_TEST(moe_q4_1_weights)
{
    MoEProblem p;
    p.T = 6; p.H = 40; p.E = 3; p.I = 70;
    p.build(/*seed=*/801);
    p.quantize_weights();

    MoEAttributes attrs;
    attrs.k = 2;
    attrs.activation = MoEActivation::Silu;

    expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, "moe q4_1");
}

// Same, through SwiGLU: fc3 is the third block-packed weight, and the gate
// value combine stays in the activation dtype.
NNOPS_TEST(moe_q4_1_swiglu)
{
    MoEProblem p;
    p.T = 8; p.H = 64; p.E = 2; p.I = 96;
    p.build(/*seed=*/802, /*with_fc3=*/true);
    p.quantize_weights();

    MoEAttributes attrs;
    attrs.k = 2;
    attrs.activation = MoEActivation::SwiGLU;

    expect_matches_ref(p, attrs, {}, 1e-4f, 1e-5f, "moe q4_1 swiglu");
}

// Enough routes per expert that the GEMM leaves the fused small-M decode and
// takes the Q4 prefill route (K >= 256): 128 routes over 2 experts is 64 rows
// per expert.
//
// The prefill route quantizes the activation to q8 per 32-value block (one
// scale per block, amax/127), so it is a w4a8 approximation: the output carries
// that quantization error against the exact-f32 reference, not just f32 dot
// reordering. Measured worst case on this shape is |d| ~ 0.41 on outputs of
// magnitude ~22 (1.9%); the bound below is that error scaled to the output
// magnitude — compare moe_q4_1_weights, whose small products stay on the fused
// decode (weights decoded to f32, no activation quantization) and match to 1e-5.
NNOPS_TEST(moe_q4_1_packed_route)
{
    MoEProblem p;
    p.T = 64; p.H = 128; p.E = 2; p.I = 256;
    p.build(/*seed=*/803);
    p.quantize_weights();

    MoEAttributes attrs;
    attrs.k = 2;
    attrs.activation = MoEActivation::Relu;

    expect_matches_ref(p, attrs, {}, 2e-2f, 5e-1f, "moe q4_1 packed");
}

}  // anonymous namespace

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_moe {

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
}  // namespace cuda_merged_merged_moe
#endif  // NNOPS_HAS_CUDA
