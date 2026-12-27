/// @file bench_norm.cpp
/// @brief Norm's pre-add residual against the graph chain it replaces.
///
/// Three arms over the same [M, H] activation:
///   norm   RMSNorm alone                       — two passes, 3·N elements moved
///   chain  Add(x, r) then RMSNorm              — four passes, 6·N
///   fused  RMSNorm with the residual input     — two passes, 5·N
/// The fused arm drops the intermediate tensor and one dispatch, so the row
/// shows what a transformer block's `norm(x + sublayer(x))` costs when the add
/// is folded in. `NNOPS_BENCH_THREADS=1,4` pins the ladder, as in the others.

#include "nnops/ops/norm.hpp"
#include "nnops/ops/activation.hpp"
#include "nnops/ops/eltwise.hpp"
#include "common/bench_harness.hpp"
#include "common/cpu_pool.hpp"
#include "common/random_tensor.hpp"
#include "common/test_helpers.hpp"
#include "nnops/detail/half.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <thread>
#include <vector>

using namespace nnops;

namespace {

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

}  // namespace

namespace {

using nnops::test::BenchPool;

using nnops::test::time_ms;

using nnops::test::median_of;

using nnops::test::bench_threads;

struct Shape { int64_t M, H; };

void run_shape(const Shape& s, DataType dt, const std::vector<int>& threads) {
    const int64_t elems = s.M * s.H;
    auto [xv, x] = test::make_random_tensor({s.M, s.H}, -1.0f, 1.0f, 31);
    auto [rv, r] = test::make_random_tensor({s.M, s.H}, -1.0f, 1.0f, 32);
    auto [sv, sc] = test::make_random_tensor({s.H}, 0.5f, 1.5f, 33);

    std::vector<float> xb(xv.begin(), xv.end());
    std::vector<float> rb(rv.begin(), rv.end());
    std::vector<float> sb(sv.begin(), sv.end());
    std::vector<nnops::backend::cpu::half> xh, rh, sh;
    if (dt == DataType::f16) {
        xh = test::f32_to_f16(xb); rh = test::f32_to_f16(rb); sh = test::f32_to_f16(sb);
    }

    const int64_t shape[] = {s.M, s.H};
    const int64_t sshape[] = {s.H};
    TensorView xv_(std::span<const int64_t>(shape, 2), dt,
                   dt == DataType::f16 ? static_cast<void*>(xh.data()) : xb.data());
    TensorView rv_(std::span<const int64_t>(shape, 2), dt,
                   dt == DataType::f16 ? static_cast<void*>(rh.data()) : rb.data());
    TensorView sv_(std::span<const int64_t>(sshape, 1), dt,
                   dt == DataType::f16 ? static_cast<void*>(sh.data()) : sb.data());

    std::vector<float> ob(static_cast<size_t>(elems)), tb(static_cast<size_t>(elems));
    std::vector<nnops::backend::cpu::half> oh(static_cast<size_t>(elems)),
                                           th(static_cast<size_t>(elems));
    TensorView out(std::span<const int64_t>(shape, 2), dt,
                   dt == DataType::f16 ? static_cast<void*>(oh.data()) : ob.data());
    TensorView tmp(std::span<const int64_t>(shape, 2), dt,
                   dt == DataType::f16 ? static_cast<void*>(th.data()) : tb.data());

    NormAttributes nattrs;
    nattrs.type = NormType::RMSNorm;

    NormAttributes fattrs = nattrs;
    fattrs.add_residual = true;

    EltwiseAttributes eattrs;
    eattrs.type = EltwiseType::Add;

    const TensorView norm_in[]  = {xv_, sv_};
    const TensorView fused_in[] = {xv_, sv_, rv_};
    const TensorView add_in[]   = {xv_, rv_};
    const TensorView tmp_in[]   = {tmp, sv_};

    const int iters = elems <= (int64_t{1} << 16) ? 50
                    : elems <= (int64_t{1} << 20) ? 10 : 3;

    std::printf("    %4lldx%-6lld %s |", (long long)s.M, (long long)s.H,
                dt == DataType::f16 ? "f16" : "f32");
    for (int nt : threads) {
        BenchPool pool(nt);
        ComputeContext ctx = nnops::test::bench_context();
        ctx.cpu = pool.cpu;
        const ComputeContext& use_ctx = (nt > 1) ? ctx : nnops::test::bench_context();

        std::vector<double> vn, vc, vf;
        for (int round = 0; round < 3; ++round) {
            vn.push_back(time_ms([&] {
                norm(nattrs, out, norm_inputs(nattrs, norm_in), use_ctx);
            }, iters));
            vc.push_back(time_ms([&] {
                eltwise(eattrs, tmp, add_in[0], add_in[1], use_ctx);
                norm(nattrs, out, norm_inputs(nattrs, tmp_in), use_ctx);
            }, iters));
            vf.push_back(time_ms([&] {
                norm(fattrs, out, norm_inputs(fattrs, fused_in), use_ctx);
            }, iters));
        }
        const double tn = median_of(vn), tc = median_of(vc), tf = median_of(vf);
        std::printf("  %2dT chain %8.3f fused %8.3f = %.2fx |", nt, tc, tf,
                    tc / tf);
    }
    std::printf("\n");
}

}  // namespace

NNOPS_BENCH(norm_pre_add_residual) {
    std::printf("  RMSNorm(x + r) fused against Add + RMSNorm  (ms/call, GB/s = 5 reads/writes)\n");
    const std::vector<int> threads = bench_threads({1, 2, 4}, 5);
    const Shape shapes[] = {{1, 4096}, {16, 4096}, {512, 4096}, {16, 11008}};
    for (const Shape& s : shapes) {
        run_shape(s, DataType::f32, threads);
    }
    run_shape({16, 4096}, DataType::f16, threads);
}

// ---------------------------------------------------------------------------
// RMSNormGated: the fused gate against the three-op graph chain it replaces.
// ---------------------------------------------------------------------------

void run_gated_shape(const Shape& s, DataType dt, const std::vector<int>& threads)
{
    const int64_t elems = s.M * s.H;
    auto [xb, x0] = test::make_random_tensor({s.M, s.H}, -1.0f, 1.0f, 41);
    auto [gb, g0] = test::make_random_tensor({s.M, s.H}, -2.0f, 2.0f, 42);
    auto [sb, s0] = test::make_random_tensor({s.H}, 0.5f, 1.5f, 43);
    (void)x0; (void)g0; (void)s0;

    std::vector<nnops::backend::cpu::half> xh, gh, sh;
    if (dt == DataType::f16) {
        xh = test::f32_to_f16(xb);
        gh = test::f32_to_f16(gb);
        sh = test::f32_to_f16(sb);
    }
    void* xp = dt == DataType::f16 ? static_cast<void*>(xh.data()) : xb.data();
    void* gp = dt == DataType::f16 ? static_cast<void*>(gh.data()) : gb.data();
    void* sp = dt == DataType::f16 ? static_cast<void*>(sh.data()) : sb.data();

    std::vector<float> ob(static_cast<size_t>(elems)), tb(static_cast<size_t>(elems)),
                       ab(static_cast<size_t>(elems));
    std::vector<nnops::backend::cpu::half> oh(static_cast<size_t>(elems)),
                                           th(static_cast<size_t>(elems)),
                                           ah(static_cast<size_t>(elems));
    void* op = dt == DataType::f16 ? static_cast<void*>(oh.data()) : ob.data();
    void* tp = dt == DataType::f16 ? static_cast<void*>(th.data()) : tb.data();
    void* ap = dt == DataType::f16 ? static_cast<void*>(ah.data()) : ab.data();

    const int64_t shape[] = {s.M, s.H};
    const int64_t sshape[] = {s.H};
    TensorView x(std::span<const int64_t>(shape, 2), dt, xp);
    TensorView g(std::span<const int64_t>(shape, 2), dt, gp);
    TensorView sc(std::span<const int64_t>(sshape, 1), dt, sp);
    TensorView out(std::span<const int64_t>(shape, 2), dt, op);
    TensorView tmp(std::span<const int64_t>(shape, 2), dt, tp);
    TensorView act(std::span<const int64_t>(shape, 2), dt, ap);

    NormAttributes nattrs;
    nattrs.type = NormType::RMSNorm;
    NormAttributes gattrs = nattrs;
    gattrs.gate_activation = EpilogueActivateType::Silu;
    ActivationAttributes aattrs;
    aattrs.type = ActivationType::Silu;
    EltwiseAttributes eattrs;
    eattrs.type = EltwiseType::Mul;

    const TensorView norm_in[] = {x, sc};
    const TensorView gate_in[] = {x, sc, g};
    const TensorView act_in[] = {g};
    const TensorView mul_in[] = {tmp, act};

    const int iters = elems <= (int64_t{1} << 16) ? 50
                    : elems <= (int64_t{1} << 20) ? 10 : 3;

    std::printf("    %4lldx%-6lld %s |", (long long)s.M, (long long)s.H,
                dt == DataType::f16 ? "f16" : "f32");
    for (int nt : threads) {
        BenchPool pool(nt);
        ComputeContext ctx = nnops::test::bench_context();
        ctx.cpu = pool.cpu;
        const ComputeContext& use_ctx = (nt > 1) ? ctx : nnops::test::bench_context();

        std::vector<double> chain, fused;
        for (int round = 0; round < 3; ++round) {
            chain.push_back(time_ms([&] {
                norm(nattrs, tmp, norm_inputs(nattrs, norm_in), use_ctx);
                activation(aattrs, act, act_in[0], {}, use_ctx);
                eltwise(eattrs, out, mul_in[0], mul_in[1], use_ctx);
            }, iters));
            fused.push_back(time_ms([&] {
                norm(gattrs, out, norm_inputs(gattrs, gate_in), use_ctx);
            }, iters));
        }
        const double tc = median_of(chain), tf = median_of(fused);
        std::printf("  %2dT chain %8.3f fused %8.3f = %.2fx |", nt, tc, tf, tc / tf);
    }
    std::printf("\n");
}

// ---------------------------------------------------------------------------
// GroupNorm: the channel-last group pass (SIMD channel loop).
// ---------------------------------------------------------------------------

void run_group_shape(int64_t N, int64_t H, int64_t W, int64_t C, int64_t G,
                     DataType dt, const std::vector<int>& threads)
{
    const int64_t elems = N * H * W * C;
    auto [xb, _x] = test::make_random_tensor({N, H, W, C}, -1.0f, 1.0f, 51);
    auto [sb, _s] = test::make_random_tensor({C}, 0.5f, 1.5f, 52);
    auto [bb, _b] = test::make_random_tensor({C}, -0.3f, 0.3f, 53);
    (void)_x; (void)_s; (void)_b;

    std::vector<nnops::backend::cpu::half> xh, sh, bh;
    if (dt == DataType::f16) {
        xh = test::f32_to_f16(xb);
        sh = test::f32_to_f16(sb);
        bh = test::f32_to_f16(bb);
    }
    void* xp = dt == DataType::f16 ? static_cast<void*>(xh.data()) : xb.data();
    void* sp = dt == DataType::f16 ? static_cast<void*>(sh.data()) : sb.data();
    void* bp = dt == DataType::f16 ? static_cast<void*>(bh.data()) : bb.data();

    std::vector<float> ob(static_cast<size_t>(elems));
    std::vector<nnops::backend::cpu::half> oh(static_cast<size_t>(elems));
    void* op = dt == DataType::f16 ? static_cast<void*>(oh.data()) : ob.data();

    const int64_t shape[] = {N, H, W, C};
    const int64_t cshape[] = {C};
    TensorView x(std::span<const int64_t>(shape, 4), dt, xp, TensorLayout::NHWC);
    TensorView s(std::span<const int64_t>(cshape, 1), dt, sp);
    TensorView b(std::span<const int64_t>(cshape, 1), dt, bp);
    TensorView out(std::span<const int64_t>(shape, 4), dt, op, TensorLayout::NHWC);

    NormAttributes attrs;
    attrs.type = NormType::GroupNorm;
    attrs.num_groups = G;
    NormInputs in;
    in.input = x;
    in.scale = s;
    in.bias = b;

    const int iters = elems <= (int64_t{1} << 16) ? 50
                    : elems <= (int64_t{1} << 20) ? 10 : 3;
    std::printf("    [%lld,%lld,%lld,%lld] G=%lld %s |", (long long)N, (long long)H,
                (long long)W, (long long)C, (long long)G,
                dt == DataType::f16 ? "f16" : "f32");
    for (int nt : threads) {
        BenchPool pool(nt);
        ComputeContext ctx = nnops::test::bench_context();
        ctx.cpu = pool.cpu;
        const ComputeContext& use_ctx = (nt > 1) ? ctx : nnops::test::bench_context();
        std::vector<double> v;
        for (int round = 0; round < 3; ++round) {
            v.push_back(time_ms([&] { norm(attrs, out, in, use_ctx); }, iters));
        }
        const double ms = median_of(v);
        const double bytes = static_cast<double>(elems) * 3.0 *
                             (dt == DataType::f16 ? 2.0 : 4.0);
        std::printf("  %2dT %8.3f ms %7.1f GB/s |", nt, ms, bytes / (ms * 1.0e6));
    }
    std::printf("\n");
}

NNOPS_BENCH(norm_group_norm) {
    std::printf("--- GroupNorm channel-last ---\n");
    const std::vector<int> threads = bench_threads({1, 2, 4}, 5);
    run_group_shape(1, 64, 64, 128, 32, DataType::f32, threads);
    run_group_shape(1, 32, 32, 256, 32, DataType::f32, threads);
    run_group_shape(1, 64, 64, 128, 32, DataType::f16, threads);
    run_group_shape(1, 32, 32, 256, 32, DataType::f16, threads);
}

NNOPS_BENCH(norm_gated) {
    std::printf("  RMSNormGated fused against RMSNorm -> Silu -> Mul\n");
    const std::vector<int> threads = bench_threads({1, 2, 4}, 5);
    const Shape shapes[] = {{1, 4096}, {16, 4096}, {512, 4096}, {16, 11008}};
    for (const Shape& s : shapes) {
        run_gated_shape(s, DataType::f32, threads);
    }
    run_gated_shape({16, 4096}, DataType::f16, threads);
    run_gated_shape({512, 4096}, DataType::f16, threads);
    run_gated_shape({16, 11008}, DataType::f16, threads);
}

// ---------------------------------------------------------------------------
// InstanceNorm: per-(sample, channel) over spatial, NHWC.
// ---------------------------------------------------------------------------

void run_instance_shape(int64_t N, int64_t H, int64_t W, int64_t C, DataType dt,
                        const std::vector<int>& threads)
{
    const int64_t elems = N * H * W * C;
    auto [xb, _x] = test::make_random_tensor({N, H, W, C}, -1.0f, 1.0f, 61);
    auto [sb, _s] = test::make_random_tensor({C}, 0.5f, 1.5f, 62);
    auto [bb, _b] = test::make_random_tensor({C}, -0.3f, 0.3f, 63);
    (void)_x; (void)_s; (void)_b;

    std::vector<nnops::backend::cpu::half> xh, sh, bh;
    if (dt == DataType::f16) {
        xh = test::f32_to_f16(xb);
        sh = test::f32_to_f16(sb);
        bh = test::f32_to_f16(bb);
    }
    void* xp = dt == DataType::f16 ? static_cast<void*>(xh.data()) : xb.data();
    void* sp = dt == DataType::f16 ? static_cast<void*>(sh.data()) : sb.data();
    void* bp = dt == DataType::f16 ? static_cast<void*>(bh.data()) : bb.data();

    std::vector<float> ob(static_cast<size_t>(elems));
    std::vector<nnops::backend::cpu::half> oh(static_cast<size_t>(elems));
    void* op = dt == DataType::f16 ? static_cast<void*>(oh.data()) : ob.data();

    const int64_t shape[] = {N, H, W, C};
    const int64_t cshape[] = {C};
    TensorView x(std::span<const int64_t>(shape, 4), dt, xp, TensorLayout::NHWC);
    TensorView s(std::span<const int64_t>(cshape, 1), dt, sp);
    TensorView b(std::span<const int64_t>(cshape, 1), dt, bp);
    TensorView out(std::span<const int64_t>(shape, 4), dt, op, TensorLayout::NHWC);

    NormAttributes attrs;
    attrs.type = NormType::InstanceNorm;
    NormInputs in;
    in.input = x;
    in.scale = s;
    in.bias = b;

    const int iters = elems <= (int64_t{1} << 16) ? 50
                    : elems <= (int64_t{1} << 20) ? 10 : 3;
    std::printf("    [%lld,%lld,%lld,%lld] %s |", (long long)N, (long long)H,
                (long long)W, (long long)C, dt == DataType::f16 ? "f16" : "f32");
    for (int nt : threads) {
        BenchPool pool(nt);
        ComputeContext ctx = nnops::test::bench_context();
        ctx.cpu = pool.cpu;
        const ComputeContext& use_ctx = (nt > 1) ? ctx : nnops::test::bench_context();
        std::vector<double> v;
        for (int round = 0; round < 3; ++round) {
            v.push_back(time_ms([&] { norm(attrs, out, in, use_ctx); }, iters));
        }
        const double ms = median_of(v);
        const double bytes = static_cast<double>(elems) * 3.0 *
                             (dt == DataType::f16 ? 2.0 : 4.0);
        std::printf("  %2dT %8.3f ms %7.1f GB/s |", nt, ms, bytes / (ms * 1.0e6));
    }
    std::printf("\n");
}

NNOPS_BENCH(norm_instance_norm) {
    std::printf("--- InstanceNorm channel-last ---\n");
    const std::vector<int> threads = bench_threads({1, 2, 4}, 5);
    run_instance_shape(1, 64, 64, 3, DataType::f32, threads);
    run_instance_shape(1, 64, 64, 64, DataType::f32, threads);
    run_instance_shape(1, 32, 32, 256, DataType::f32, threads);
    run_instance_shape(1, 128, 128, 64, DataType::f32, threads);
    run_instance_shape(1, 64, 64, 64, DataType::f16, threads);
    run_instance_shape(1, 32, 32, 256, DataType::f16, threads);
}
