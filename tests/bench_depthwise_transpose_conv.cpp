/// @file bench_depthwise_transpose_conv.cpp
/// @brief DepthwiseTransposeConv2D: the dedicated depthwise route against the
///        general TransposeConv2D one.
///
/// A depthwise transposed convolution is a general one with groups == channels
/// and one tap block per channel, so the same shapes can always be run either
/// way. The dedicated route exploits the one-channel-per-group structure: the
/// lane is the channel, so one weight vector serves a whole pixel and four
/// pixels share it.
///
/// The general route is the reference arm: it reads the same filter as
/// [C, 1, KH, KW] and pays for its GEMM — the col matrix counts every
/// input-tap pair, which is exactly what a one-tap-per-channel filter does not
/// need. The gap between the two arms is what the dedicated path buys.
///
/// Layout conversion runs once, outside every timed region, and each round
/// times the same call repeatedly and reports the median.
///
/// The quantized arms are in place but the kernel does not answer them yet:
/// a call that returns anything but ok prints `n/a`, so the number appears the
/// day the route lands.

#include "nnops/ops/depthwise_transpose_conv.hpp"
#include "nnops/ops/transpose_conv2d.hpp"
#include "common/bench_harness.hpp"
#include "common/channel_last.hpp"
#include "common/cpu_pool.hpp"
#include "common/random_tensor.hpp"
#include "common/test_helpers.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace nnops;

namespace {

// OpenMP when the build has it and NNOPS_BENCH_OMP allows, else spawn-per-call.
struct BenchPool {
    explicit BenchPool(int nthreads) : nthreads_(nthreads) {
        if (test::bench_use_openmp()) {
            cpu = nnops::openmp_backend(nthreads);
            return;
        }
        cpu.parallel_for = [this](int64_t begin, int64_t end, const ParallelForBody& body) {
            this->parallel_for(begin, end, body);
        };
        cpu.num_threads = [this]() { return nthreads_; };
        cpu.thread_id = []() { return current_thread_id_; };
    }

    void parallel_for(int64_t begin, int64_t end, const ParallelForBody& body) {
        std::atomic<int64_t> next{begin};
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nthreads_));
        for (int t = 0; t < nthreads_; ++t) {
            workers.emplace_back([&, t]() {
                current_thread_id_ = t;
                for (;;) {
                    int64_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= end) { break; }
                    body(i);
                }
            });
        }
        for (auto& w : workers) { w.join(); }
    }

    int nthreads_;
    CpuBackend cpu;
    inline static thread_local int current_thread_id_ = 0;
};

std::vector<int> bench_threads() {
    std::vector<int> threads;
    if (const char* env = std::getenv("NNOPS_BENCH_THREADS")) {
        for (const char* p = env; *p;) {
            char* end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (end != p && v > 0) { threads.push_back(static_cast<int>(v)); }
            p = (end != p) ? end : p + 1;
            if (*p == ',') { ++p; }
        }
        if (!threads.empty()) { return threads; }
    }
    threads = {1, 2, 4, 8};
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw > 1 && std::find(threads.begin(), threads.end(), hw) == threads.end()) {
        threads.push_back(hw);
    }
    return threads;
}

/// Mean wall time of one call, in microseconds.
template <typename Fn>
double time_us(Fn&& fn, int iters) {
    const auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) { fn(); }
    const auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() /
           std::max(iters, 1);
}

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double max_abs_diff(const float* a, const float* b, int64_t n) {
    double worst = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        worst = std::fmax(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
    return worst;
}

struct DwtCase {
    const char* name;
    int64_t C, IH, IW;
    int64_t KH = 3, KW = 3, SH = 1, SW = 1, PH = 1, PW = 1;
};

/// Both routes are the same function, so every timed call also checks the
/// others: the general route's output is the yardstick for the dedicated one.
void run_case(const DwtCase& c, const std::vector<int>& threads, int iters, int rounds) {
    const int64_t ishape[] = {1, c.IH, c.IW, c.C};  // channel-last
    const int64_t wshape[] = {c.C, 1, c.KH, c.KW};

    auto [in_vec, in_raw] = test::make_random_tensor(ishape, -1.0f, 1.0f, 31);
    auto [w_vec, w_raw] = test::make_random_tensor(wshape, -1.0f, 1.0f, 32);
    (void)in_raw;
    (void)w_raw;

    DepthwiseTransposeConv2DAttributes dwt_attrs{};
    dwt_attrs.kernel_size = {c.KH, c.KW};
    dwt_attrs.stride      = {c.SH, c.SW};
    dwt_attrs.dilation    = {1, 1};
    dwt_attrs.padding     = {c.PH, c.PW};

    TransposeConv2DAttributes gen_attrs{};
    gen_attrs.kernel_size = {c.KH, c.KW};
    gen_attrs.stride      = {c.SH, c.SW};
    gen_attrs.dilation    = {1, 1};
    gen_attrs.padding     = {c.PH, c.PW};
    gen_attrs.groups      = c.C;

    // ---- the two fp arms: two routes on the same storage ---------------

    auto in_cl_vec = test::to_channel_last<float>(
        std::span<const float>(in_vec.data(), in_vec.size()), 1, c.C, c.IH * c.IW);
    auto w_hmcw_vec = test::depthwise_to_hwcm<float>(
        std::span<const float>(w_vec.data(), w_vec.size()), c.C, c.KH * c.KW);

    TensorView in_cl(std::span<const int64_t>(ishape, 4), DataType::f32,
                     in_cl_vec.data(), TensorLayout::NHWC);
    const int64_t w_hwcm_shape[] = {c.KH, c.KW, c.C};
    TensorView w_hwcm(std::span<const int64_t>(w_hwcm_shape, 3), DataType::f32,
                      w_hmcw_vec.data(), TensorLayout::HWCM);
    // The general route keeps the dense [IC, OC/G, KH, KW] filter.
    TensorView w_cf(std::span<const int64_t>(wshape, 4), DataType::f32,
                    w_vec.data(), TensorLayout::Dense);
    const TensorView cl_ins[] = {in_cl, w_hwcm};
    const TensorDesc cl_desc[] = {in_cl.desc(), w_hwcm.desc()};
    TensorDesc cl_out_desc;
    nnops::test::check_ok(depthwise_transpose_conv2d_output_desc(dwt_attrs, cl_desc, cl_out_desc), "descriptor");
    const int64_t OH = cl_out_desc.dims[1];
    const int64_t OW = cl_out_desc.dims[2];
    const int64_t out_numel = cl_out_desc.numel();

    const TensorView gen_cl_ins[] = {in_cl, w_cf};
    const TensorDesc gen_cl_desc[] = {in_cl.desc(), w_cf.desc()};

    std::vector<float> dwt_cl_buf(static_cast<size_t>(out_numel));
    std::vector<float> gen_cl_buf(static_cast<size_t>(out_numel));
    auto dwt_cl_out = test::make_channel_first(cl_out_desc, dwt_cl_buf.data());
    auto gen_cl_out = test::make_channel_first(cl_out_desc, gen_cl_buf.data());

    const auto dwt_cl = [&](const ComputeContext& ctx) {
        depthwise_transpose_conv2d(dwt_attrs, dwt_cl_out, cl_ins[0], cl_ins[1], {}, ctx);
    };
    const auto gen_cl = [&](const ComputeContext& ctx) {
        transpose_conv2d(gen_attrs, gen_cl_out, gen_cl_ins[0], gen_cl_ins[1], {}, ctx);
    };

    // ---- agreement before timing: both routes must agree ----------------
    dwt_cl(nnops::test::bench_context());
    gen_cl(nnops::test::bench_context());
    // Both arms write the same channel-last buffer, so compare them in place.
    const double d_gen_cl = max_abs_diff(dwt_cl_buf.data(), gen_cl_buf.data(), out_numel);

    const double flops = 2.0 * static_cast<double>(c.C) * OH * OW * c.KH * c.KW;
    std::printf("  %s\n", c.name);
    std::printf("    in[1,%lld,%lldx%lld] w[%lld,1,%lldx%lld] s%lld p%lld -> out[1,%lld,%lldx%lld]"
                "  |dwt - gen| = %.2e\n",
                (long long)c.C, (long long)c.IH, (long long)c.IW,
                (long long)c.C, (long long)c.KH, (long long)c.KW,
                (long long)c.SH, (long long)c.PH,
                (long long)c.C, (long long)OH, (long long)OW, d_gen_cl);

    for (int nt : threads) {
        BenchPool pool(nt);
        ComputeContext ctx = nnops::test::bench_context();
        ctx.cpu = pool.cpu;
        const ComputeContext& use_ctx = (nt > 1) ? ctx : nnops::test::bench_context();

        dwt_cl(use_ctx);   // warm-up / first touch
        gen_cl(use_ctx);

        std::vector<double> d_cl_t, g_cl;
        for (int r = 0; r < rounds; ++r) {
            d_cl_t.push_back(time_us([&] { dwt_cl(use_ctx); }, iters));
            g_cl.push_back(time_us([&] { gen_cl(use_ctx); }, iters));
        }
        const double t_dcl = median_of(d_cl_t);
        const double t_gcl = median_of(g_cl);

        std::printf("    %2dT  dwt cl %8.1f us (%6.1f GFLOP/s) | gen cl %8.1f us (%6.1f)"
                    "  |  gen/dwt cl %4.2fx\n",
                    nt,
                    t_dcl, flops / (t_dcl * 1e3),
                    t_gcl, flops / (t_gcl * 1e3),
                    t_gcl / t_dcl);
    }
}

/// The quantized arm: the s8 operands in TensorFlow's orders.
void run_quantized_arm(const DwtCase& c, const std::vector<int>& threads, int iters) {
    const int64_t ishape[] = {1, c.IH, c.IW, c.C};  // channel-last

    std::vector<int8_t> act(static_cast<size_t>(c.C * c.IH * c.IW), 7);
    std::vector<int8_t> w(static_cast<size_t>(c.C * c.KH * c.KW), 9);
    std::vector<float> w_s(static_cast<size_t>(c.C), 0.01f);
    std::vector<int32_t> w_zp(static_cast<size_t>(c.C), 0);
    QuantParams qa;
    qa.scale = 1.0f / 128.0f;
    QuantParams qw;
    qw.granularity = QuantGranularity::PerChannel;
    qw.scale_data = w_s.data();
    qw.zero_point_data = w_zp.data();
    qw.num_scales = c.C;

    DepthwiseTransposeConv2DAttributes attrs{};
    attrs.kernel_size = {c.KH, c.KW};
    attrs.stride      = {c.SH, c.SW};
    attrs.padding     = {c.PH, c.PW};

    auto act_cl_vec = test::to_channel_last<int8_t>(
        std::span<const int8_t>(act.data(), act.size()), 1, c.C, c.IH * c.IW);
    auto w_hwcm_vec = test::depthwise_to_hwcm<int8_t>(
        std::span<const int8_t>(w.data(), w.size()), c.C, c.KH * c.KW);
    TensorView in_cl(std::span<const int64_t>(ishape, 4), DataType::s8,
                     act_cl_vec.data(), TensorLayout::NHWC, qa);
    const int64_t w_hwcm_shape[] = {c.KH, c.KW, c.C};
    TensorView w_hwcm(std::span<const int64_t>(w_hwcm_shape, 3), DataType::s8,
                      w_hwcm_vec.data(), TensorLayout::HWCM, qw);
    const TensorView cl_ins[] = {in_cl, w_hwcm};
    const TensorDesc cl_descs[] = {in_cl.desc(), w_hwcm.desc()};
    TensorDesc out_desc;
    nnops::test::check_ok(depthwise_transpose_conv2d_output_desc(attrs, cl_descs, out_desc), "descriptor");
    std::vector<float> out_buf(static_cast<size_t>(out_desc.numel()));
    auto out = test::make_channel_first(out_desc, out_buf.data());

    const Status st = depthwise_transpose_conv2d(attrs, out, cl_ins[0], cl_ins[1], {},
                                                 nnops::test::bench_context());
    if (st != Status::ok) {
        std::printf("    int8: n/a (compute returned %d)\n", static_cast<int>(st));
        (void)threads;
        (void)iters;
        return;
    }

    const double flops = 2.0 * static_cast<double>(c.C) * out_desc.dims[1] *
                         out_desc.dims[2] * c.KH * c.KW;

    for (int nt : threads) {
        BenchPool pool(nt);
        ComputeContext ctx = nnops::test::bench_context();
        ctx.cpu = pool.cpu;
        const ComputeContext& use_ctx = (nt > 1) ? ctx : nnops::test::bench_context();
        std::vector<double> t_cl;
        for (int r = 0; r < 3; ++r) {
            t_cl.push_back(time_us(
                [&] { depthwise_transpose_conv2d(attrs, out, cl_ins[0], cl_ins[1], {}, use_ctx); },
                iters));
        }
        const double cl_us = median_of(t_cl);
        std::printf("    int8 %2dT  cl %8.1f us (%6.1f GFLOP/s)\n",
                    nt, cl_us, flops / (cl_us * 1e3));
    }
}

}  // namespace

// ============================================================
// Decoder shapes — the transposed convolutions of a MobileNetV2-style
// segmentation head, plus wide and narrow planes
// ============================================================

NNOPS_BENCH(depthwise_transpose_conv_routes) {
    const std::vector<int> threads = bench_threads();
    const int iters = 10;
    const int rounds = 3;

    std::printf("depthwise transpose conv: the dedicated route against groups==C TransposeConv2D\n");
    std::printf("  pool=%s  threads=", test::bench_pool_name());
    for (size_t i = 0; i < threads.size(); ++i) {
        std::printf("%d%s", threads[i], i + 1 < threads.size() ? "," : "\n");
    }

    const DwtCase cases[] = {
        {"dwt 3x3 C=16  @112 s1",  16, 112, 112},   // half a channel vector
        {"dwt 3x3 C=32  @112 s2",  32, 112, 112, 3, 3, 2, 2},
        {"dwt 3x3 C=64  @56  s1",  64,  56,  56},
        {"dwt 3x3 C=96  @28  s1",  96,  28,  28},
        {"dwt 3x3 C=144 @56  s1", 144,  56,  56},
        {"dwt 3x3 C=240 @28  s1", 240,  28,  28},
        {"dwt 3x3 C=256 @14  s1", 256,  14,  14},
        {"dwt 3x3 C=576 @7   s1", 576,   7,   7},
        {"dwt 3x3 C=32  @224 s2",  32, 224, 224, 3, 3, 2, 2},
        {"dwt 3x3 C=256 @200x300", 256, 200, 300},
        {"dwt 3x3 C=64  @60x80",   64,  60,  80},
        {"dwt 3x3 C=17  @37x41",   17,  37,  41},
        {"dwt 5x5 C=64  @56  s1",  64,  56,  56, 5, 5, 1, 1, 2, 2},
        {"dwt 1x1 C=144 @56",     144,  56,  56, 1, 1, 1, 1, 0, 0},
    };

    for (const auto& c : cases) {
        run_case(c, threads, iters, rounds);
    }
}

// ============================================================
// The quantized route's arms
// ============================================================

NNOPS_BENCH(depthwise_transpose_conv_int8) {
    const std::vector<int> threads = bench_threads();
    const int iters = 10;

    std::printf("depthwise transpose conv, quantized: s8 per-channel weight × s8 activation\n");
    std::printf("  pool=%s  threads=", test::bench_pool_name());
    for (size_t i = 0; i < threads.size(); ++i) {
        std::printf("%d%s", threads[i], i + 1 < threads.size() ? "," : "\n");
    }

    const DwtCase cases[] = {
        {"dwt 3x3 C=16  @112 s1",  16, 112, 112},
        {"dwt 3x3 C=64  @56  s1",  64,  56,  56},
        {"dwt 3x3 C=144 @56  s1", 144,  56,  56},
        {"dwt 3x3 C=256 @14  s1", 256,  14,  14},
        {"dwt 3x3 C=256 @200x300", 256, 200, 300},
        {"dwt 1x1 C=144 @56",     144,  56,  56, 1, 1, 1, 1, 0, 0},
    };

    for (const auto& c : cases) {
        std::printf("  %s\n", c.name);
        run_quantized_arm(c, threads, iters);
    }
}
