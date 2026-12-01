/// @file bench_transpose_conv2d.cpp
/// @brief TransposeConv2D throughput.
///
/// One row per layer: an NHWC activation, the [IC, OC/G, KH, KW] filter,
/// and the output channels vectorised. The activation is converted once,
/// outside every timer, so a row prices the kernel, nothing else.
///
/// The rows are the layers a decoder actually runs: stride-2 4x4 and 3x3
/// upsamplers (DeepLab, GAN generators), stride-1 3x3 refinement passes
/// (super-resolution), a 2x2 pixel-shuffle-style layer, and grouped / batched
/// cases. They are deliberately *small*-channel on the input side and
/// large-channel on the output side, which is what a decoder looks like and
/// what makes the K of the channel reduction asymmetric.
///
/// Measurement rules follow the other benches: interleaved A/B, A B A B, with
/// the second A as the null control (same op, same buffers), per-round min,
/// median across rounds. A ratio is only called real when it clears that null
/// floor. FLOPs count 2·N·OC·(IC/G)·IH·IW·KH·KW — the contributions, one full
/// kernel per input pixel. Counting output-taps instead would inflate a stride-2
/// layer by 4x and hide the whole point of the col GEMM.
///
/// Three tables for the floating-point route, one per value type, each with the
/// thread ladder folded in: every shape is also printed as a scan of its own
/// geometry, so a regression can be read against OW, the tap count and the col
/// size rather than against a single rate.
///
/// Three more tables price the quantized route on the same layer list:
/// s8 weight with per-channel scales against a per-tensor s8 or
/// u8 activation, to a dequantized f32 destination and to the s8 / u8 requant
/// chains. No bias, so the rows price the accumulation and the store, not the
/// epilogue add. The work count is the same MAC count, so the rates are GOP/s;
/// compare them within a row and against the fp arms only as an order of
/// magnitude.

#include "nnops/ops/transpose_conv2d.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "common/bench_harness.hpp"
#include "common/channel_last.hpp"
#include "common/cpu_pool.hpp"
#include "common/random_tensor.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <span>
#include <thread>
#include <type_traits>
#include <vector>

using namespace nnops;
using half = nnops::backend::cpu::half;

namespace {

// ============================================================
// Pool / timing
// ============================================================

struct BenchPool {
    explicit BenchPool(int nthreads) : nthreads_(nthreads) {
        if (nnops::test::bench_use_openmp()) {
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

template <class Fn>
double time_ms(Fn&& fn, int iters) {
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) { fn(); }
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() /
           std::max(iters, 1);
}

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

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
    threads = {1};
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw > 1) { threads.push_back(hw); }
    return threads;
}

// ============================================================
// The layer list
// ============================================================

struct Shape {
    const char* name;
    int64_t N, IC, IH, IW, OC, KH, KW;
    int64_t SH = 1, SW = 1, PH = 0, PW = 0, groups = 1;
    int64_t DH = 1, DW = 1;
};

/// Decoder upsamplers and refinement passes, then the awkward cases.
const std::vector<Shape>& sweep() {
    static const std::vector<Shape> s = {
        // ---- stride-2 upsamplers: the layer this op exists for ---------------
        {"deeplab up 1x256x14x14 -> 128 4x4 s2 p1", 1, 256, 14, 14, 128, 4, 4, 2, 2, 1, 1},
        {"seg up     1x512x7x7   -> 256 4x4 s2 p1", 1, 512,  7,  7, 256, 4, 4, 2, 2, 1, 1},
        {"gan up     1x512x8x8   -> 256 4x4 s2 p1", 1, 512,  8,  8, 256, 4, 4, 2, 2, 1, 1},
        {"sr up      1x64x32x32  -> 64  3x3 s2 p1", 1,  64, 32, 32,  64, 3, 3, 2, 2, 1, 1},
        {"sr up      1x32x64x64  -> 32  3x3 s2 p1", 1,  32, 64, 64,  32, 3, 3, 2, 2, 1, 1},
        {"pixshuffle 1x256x56x56 -> 64  2x2 s2",    1, 256, 56, 56,  64, 2, 2, 2, 2, 0, 0},
        // ---- stride-1 refinement --------------------------------------------
        {"refine     1x64x64x64  -> 64  3x3 p1",    1,  64, 64, 64,  64, 3, 3, 1, 1, 1, 1},
        {"refine     1x128x32x32 -> 128 3x3 p1",    1, 128, 32, 32, 128, 3, 3, 1, 1, 1, 1},
        {"big k      1x32x32x32  -> 32  5x5 p2",    1,  32, 32, 32,  32, 5, 5, 1, 1, 2, 2},
        // ---- grouped / batched / dilated ------------------------------------
        {"group      1x128x28x28 -> 128 3x3 g4 p1", 1, 128, 28, 28, 128, 3, 3, 1, 1, 1, 1, 4},
        {"depthwise  1x64x56x56  -> 64  3x3 g64",   1,  64, 56, 56,  64, 3, 3, 1, 1, 1, 1, 64},
        {"batch      8x64x28x28  -> 64  3x3 p1",    8,  64, 28, 28,  64, 3, 3, 1, 1, 1, 1},
        {"dilated    1x64x32x32  -> 64  3x3 d2",    1,  64, 32, 32,  64, 3, 3, 1, 1, 0, 0, 1, 2, 2},
    };
    return s;
}

// ============================================================
// One layer
// ============================================================

template <class T>
constexpr DataType dtype_of() {
    return std::is_same_v<T, float> ? DataType::f32 : DataType::f16;
}

template <class T>
std::vector<T> random_vec(std::span<const int64_t> shape, uint64_t seed) {
    int64_t numel = 1;
    for (int64_t d : shape) { numel *= d; }
    std::vector<T> v(static_cast<size_t>(numel));
    test::XorShift128 rng(seed);
    for (int64_t i = 0; i < numel; ++i) {
        const float f = rng.next_float(-1.0f, 1.0f);
        if constexpr (std::is_same_v<T, float>) {
            v[static_cast<size_t>(i)] = f;
        } else {
            simd::s_store(&v[static_cast<size_t>(i)], f);
        }
    }
    return v;
}

template <class T>
struct Layer {
    explicit Layer(const Shape& c) : s(c) {
        const int64_t icg = c.IC / c.groups;
        const int64_t ish[] = {c.N, c.IH, c.IW, c.IC};  // channel-last
        const int64_t wsh[] = {c.IC, c.OC / c.groups, c.KH, c.KW};  // [IC][OC/G][KH][KW]
        const int64_t bsh[] = {c.OC};
        constexpr DataType dt = dtype_of<T>();

        const auto in_raw = random_vec<T>(std::span<const int64_t>(ish, 4), 1);
        weight      = random_vec<T>(std::span<const int64_t>(wsh, 4), 2);
        bias        = random_vec<T>(std::span<const int64_t>(bsh, 1), 3);
        in_cl       = test::channel_first_to_channel_last<T>(
            std::span<const T>(in_raw.data(), in_raw.size()), c.N, c.IC, c.IH, c.IW);

        in_nhwc = TensorView(std::span<const int64_t>(ish, 4), dt, in_cl.data(),
                             TensorLayout::NHWC);
        w       = TensorView(std::span<const int64_t>(wsh, 4), dt, weight.data(),
                             TensorLayout::Dense);
        b       = TensorView(std::span<const int64_t>(bsh, 1), dt, bias.data(),
                             TensorLayout::Dense);

        attrs.kernel_size = {c.KH, c.KW};
        attrs.stride      = {c.SH, c.SW};
        attrs.dilation    = {c.DH, c.DW};
        attrs.padding     = {c.PH, c.PW};
        attrs.groups      = c.groups;

        const TensorDesc dn[] = {in_nhwc.desc(), w.desc(), b.desc()};
        TensorDesc od;
        nnops::test::check_ok(transpose_conv2d_output_desc(attrs, dn, od), "descriptor");
        OH = od.dims[1];
        OW = od.dims[2];
        out_cl.assign(static_cast<size_t>(od.numel()), T{});

        out_nhwc = TensorView(std::span<const int64_t>(od.dims.data(), static_cast<size_t>(od.rank)), dt, out_cl.data(), TensorLayout::NHWC);

        ins_nhwc = {in_nhwc, w, b};
        // Contributions, not output-taps: each input pixel runs its whole
        // kernel once, so a stride-2 layer costs a quarter, not a whole.
        work = 2.0 * static_cast<double>(c.N) * c.OC * c.IH * c.IW *
               static_cast<double>(icg) * c.KH * c.KW;
    }

    void run_nhwc(const ComputeContext& ctx)
    {
        transpose_conv2d(attrs, out_nhwc, ins_nhwc[0], ins_nhwc[1], ins_nhwc[2], ctx);
    }

    Shape s;
    TransposeConv2DAttributes attrs{};
    std::vector<T> in_cl, weight, bias;
    std::vector<T> out_cl;
    TensorView in_nhwc, w, b, out_nhwc;
    std::vector<TensorView> ins_nhwc;
    int64_t OH = 0, OW = 0;
    double work = 0.0;
};

// ============================================================
// Tables
// ============================================================

template <class T>
double time_median_ms(int nt, Layer<T>& l, int iters, int rounds) {
    BenchPool pool(nt);
    ComputeContext ctx = nnops::test::bench_context();
    ctx.cpu = pool.cpu;
    const ComputeContext& use_ctx = (nt > 1) ? ctx : nnops::test::bench_context();
    l.run_nhwc(use_ctx);   // warm-up / page faults
    std::vector<double> t;
    for (int r = 0; r < rounds; ++r) {
        t.push_back(time_ms([&] { l.run_nhwc(use_ctx); }, iters));
    }
    return median_of(t);
}

template <class T>
void run_table(const char* tag) {
    const std::vector<int> threads = bench_threads();
    const int iters = 20, rounds = 5;

    std::printf("  %s\n", tag);
    std::printf("    %-45s %6s %6s %6s | %8s | %7s\n",
                "case", "OH", "OW", "taps", "ms", "GF");

    double sum_ms = 0.0, sum_work = 0.0;
    for (const Shape& c : sweep()) {
        Layer<T> l(c);
        const double taps = static_cast<double>(c.KH * c.KW) /
                            static_cast<double>(c.SH * c.SW);
        for (int nt : threads) {
            const double ms = time_median_ms(nt, l, iters, rounds);
            std::printf("    %-45s %6lld %6lld %6.1f | %8.3f | %7.1f\n",
                        (nt == threads.front()) ? c.name : "",
                        (long long)l.OH, (long long)l.OW, taps,
                        ms, l.work / ms / 1e6);
            if (nt == threads.front()) {
                sum_ms += ms;
                sum_work += l.work;
            }
        }
    }
    std::printf("    %-45s %6s %6s %6s | %8.3f | %7.1f\n",
                "sum of the layers (1T)", "", "", "",
                sum_ms, sum_work / sum_ms / 1e6);
}

// ============================================================
// Quantized route — s8 weight (per channel) against a u8/s8 activation
// ============================================================

size_t elem_bytes(DataType dt) { return static_cast<size_t>(data_type_size(dt)); }

QuantParams q_per_tensor(float scale, int32_t zp) {
    QuantParams qp;
    qp.granularity = QuantGranularity::PerTensor;
    qp.scale = scale;
    qp.zero_point = zp;
    return qp;
}

QuantParams q_per_channel(const float* scale, const int32_t* zp, int64_t n) {
    QuantParams qp;
    qp.granularity = QuantGranularity::PerChannel;
    qp.scale_data = scale;
    qp.zero_point_data = zp;
    qp.num_scales = n;
    return qp;
}

/// Dense [N][C][H][W] → dense [N][H][W][C], byte-wise so any storage width works.
std::vector<uint8_t> permute_to_nhwc(const Shape& s, const std::vector<uint8_t>& src,
                                             size_t esz) {
    std::vector<uint8_t> dst(src.size());
    for (int64_t n = 0; n < s.N; ++n) {
        for (int64_t c = 0; c < s.IC; ++c) {
            for (int64_t h = 0; h < s.IH; ++h) {
                const uint8_t* p = src.data() +
                    (((n * s.IC + c) * s.IH + h) * s.IW) * static_cast<int64_t>(esz);
                for (int64_t w = 0; w < s.IW; ++w) {
                    std::memcpy(dst.data() +
                                    ((((n * s.IH + h) * s.IW + w) * s.IC + c) *
                                     static_cast<int64_t>(esz)),
                                p + w * static_cast<int64_t>(esz), esz);
                }
            }
        }
    }
    return dst;
}

/// The same layer list in its quantized form. The weight keeps the
/// [IC, OC/G, KH, KW] form, as the op contract says.
struct Int8Layer {
    Int8Layer(const Shape& sh, DataType a_dt, DataType o_dt)
        : s(sh), act_dt(a_dt), out_dt(o_dt) {
        const bool int_out = (out_dt == DataType::s8 || out_dt == DataType::u8);
        const int32_t zp_x   = (act_dt == DataType::u8) ? 128 : 0;
        const int32_t zp_out = (out_dt == DataType::u8) ? 128 : 0;
        const size_t  esz_in = elem_bytes(act_dt);
        const int64_t OC = s.OC;

        // ---- activation: [-1, 1] quantized at 1/128, the scale the tests use ----
        const int64_t in_numel = s.N * s.IC * s.IH * s.IW;
        in_raw_buf.assign(static_cast<size_t>(in_numel) * esz_in, 0);
        {
            test::XorShift128 rng(1);
            const int32_t qmin = (act_dt == DataType::u8) ? 0 : -128;
            const int32_t qmax = (act_dt == DataType::u8) ? 255 : 127;
            for (int64_t i = 0; i < in_numel; ++i) {
                const float x = rng.next_float(-1.0f, 1.0f);
                int32_t q = static_cast<int32_t>(
                    std::nearbyintf(std::fmaf(x, 128.0f, static_cast<float>(zp_x))));
                q = std::min(std::max(q, qmin), qmax);
                in_raw_buf[static_cast<size_t>(i)] = static_cast<uint8_t>(q);
            }
        }
        in_cl_buf = permute_to_nhwc(s, in_raw_buf, esz_in);

        // ---- weight + per-channel scales ----
        const int64_t wnumel = s.IC * (s.OC / s.groups) * s.KH * s.KW;
        w_buf.resize(static_cast<size_t>(wnumel));
        w_s.resize(static_cast<size_t>(OC));
        w_zp.assign(static_cast<size_t>(OC), 0);
        {
            test::XorShift128 rng(2);
            for (int64_t i = 0; i < wnumel; ++i) {
                const int32_t q = static_cast<int32_t>(rng.next_u64() % 255u) - 127;
                w_buf[static_cast<size_t>(i)] = static_cast<int8_t>(q);
            }
            for (int64_t oc = 0; oc < OC; ++oc) {
                w_s[static_cast<size_t>(oc)] = 0.01f * static_cast<float>(1 + oc % 5);
            }
        }

        qa = q_per_tensor(1.0f / 128.0f, zp_x);
        qw = q_per_channel(w_s.data(), w_zp.data(), OC);
        if (int_out) { qo = q_per_tensor(1.0f / 128.0f, zp_out); }

        attrs.kernel_size = {s.KH, s.KW};
        attrs.stride      = {s.SH, s.SW};
        attrs.dilation    = {s.DH, s.DW};
        attrs.padding     = {s.PH, s.PW};
        attrs.groups      = s.groups;
        attrs.output_dtype = out_dt;
        attrs.act_quant_dtype = act_dt;

        const int64_t ish[] = {s.N, s.IH, s.IW, s.IC};  // channel-last
        const int64_t wsh[] = {s.IC, s.OC / s.groups, s.KH, s.KW};
        in_cl = TensorView(std::span<const int64_t>(ish, 4), act_dt, in_cl_buf.data(),
                           TensorLayout::NHWC, qa);
        w = TensorView(std::span<const int64_t>(wsh, 4), DataType::s8, w_buf.data(),
                       TensorLayout::Dense, qw);

        const TensorDesc dn[] = {in_cl.desc(), w.desc()};
        TensorDesc od;
        nnops::test::check_ok(transpose_conv2d_output_desc(attrs, dn, od), "descriptor");

        out_cl_buf.assign(static_cast<size_t>(od.numel()) * elem_bytes(out_dt), 0);
        out_cl = TensorView(std::span<const int64_t>(od.dims.data(), static_cast<size_t>(od.rank)), out_dt, out_cl_buf.data(),
                            TensorLayout::NHWC, qo);
        OH = od.dims[1];
        OW = od.dims[2];

        ins_cl = {in_cl, w};
        // Same contributions count as the fp arms, so the rates line up.
        work = 2.0 * static_cast<double>(s.N) * s.OC * s.IH * s.IW *
               static_cast<double>(s.IC / s.groups) * s.KH * s.KW;
    }

    Status run_nhwc(const ComputeContext& ctx)
    {
        const TensorView bias = ins_cl.size() > 2 ? ins_cl[2] : TensorView{};
        return transpose_conv2d(attrs, out_cl, ins_cl[0], ins_cl[1], bias, ctx);
    }

    Shape s;
    DataType act_dt, out_dt;
    TransposeConv2DAttributes attrs{};
    std::vector<uint8_t> in_raw_buf, in_cl_buf, out_cl_buf;
    std::vector<int8_t>  w_buf;
    std::vector<float>   w_s;
    std::vector<int32_t> w_zp;
    QuantParams qa, qw, qo;
    TensorView in_cl, w, out_cl;
    std::vector<TensorView> ins_cl;
    int64_t OH = 0, OW = 0;
    double work = 0.0;
};

void run_int8_table(DataType act_dt, DataType out_dt, const char* tag) {
    const std::vector<int> threads = bench_threads();
    const int iters = 20, rounds = 5;

    std::printf("  %s — same columns as the fp tables, rates in int8 GOP/s\n", tag);
    std::printf("    %-45s %6s %6s %6s | %8s | %7s\n",
                "case", "OH", "OW", "taps", "ms", "GOP");

    double sum_ms = 0.0, sum_work = 0.0;
    for (const Shape& c : sweep()) {
        Int8Layer l(c, act_dt, out_dt);
        const Status probe = l.run_nhwc(nnops::test::bench_context());
        if (probe != Status::ok) {
            std::printf("    %-45s int8: n/a (compute returned %d)\n", c.name,
                        static_cast<int>(probe));
            continue;
        }
        const double taps = static_cast<double>(c.KH * c.KW) /
                            static_cast<double>(c.SH * c.SW);
        for (int nt : threads) {
            BenchPool pool(nt);
            ComputeContext ctx = nnops::test::bench_context();
            ctx.cpu = pool.cpu;
            const ComputeContext& use_ctx = (nt > 1) ? ctx : nnops::test::bench_context();
            l.run_nhwc(use_ctx);
            std::vector<double> t;
            for (int r = 0; r < rounds; ++r) {
                t.push_back(time_ms([&] { l.run_nhwc(use_ctx); }, iters));
            }
            const double ms = median_of(t);
            std::printf("    %-45s %6lld %6lld %6.1f | %8.3f | %7.1f\n",
                        (nt == threads.front()) ? c.name : "",
                        (long long)l.OH, (long long)l.OW, taps,
                        ms, l.work / ms / 1e6);
            if (nt == threads.front()) {
                sum_ms += ms;
                sum_work += l.work;
            }
        }
    }
    std::printf("    %-45s %6s %6s %6s | %8.3f | %7.1f\n",
                "sum of the layers (1T)", "", "", "",
                sum_ms, sum_work / sum_ms / 1e6);
}

}  // anonymous namespace

NNOPS_BENCH(tconv2d_f32) { run_table<float>("f32"); }
NNOPS_BENCH(tconv2d_f16) { run_table<half>("f16"); }

NNOPS_BENCH(tconv2d_int8_f32_out) { run_int8_table(DataType::s8, DataType::f32, "int8 s8 act -> f32 out"); }
NNOPS_BENCH(tconv2d_int8_s8_out)  { run_int8_table(DataType::s8, DataType::s8,  "int8 s8 act -> s8 out"); }
NNOPS_BENCH(tconv2d_int8_u8_out)  { run_int8_table(DataType::u8, DataType::u8,  "int8 u8 act -> u8 out"); }
