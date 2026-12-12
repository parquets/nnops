/// @file bench_conv2d.cpp
/// @brief Conv2D throughput on NHWC activations, plus the algorithm and
///        filter-order tables that ride the same instrument.
///
/// The activation is NHWC (HWIO weight, pixel tiles straight out of the
/// row). Every row is timed on identical values, prepared once outside the
/// timed region, so what a row shows is the algorithm — and for the MobileNetV2
/// graph table, the cold cost its neighbours leave each layer.
///
/// measure_ab is the interleaved A/B the rest of the benches use: within a round
/// the two arms alternate, the second run of A is the null control, and a
/// verdict is only real when it clears that drift floor.
///
/// The shapes are the layers a CNN actually runs — 1x1
/// expansions and projections, 3x3 stacks, 5x5/7x7 stems, grouped and batched
/// layers — not one square. The depthwise row is the one exception to "Conv2D":
/// it runs the DepthwiseConv operator, whose layouts are the ones a depthwise
/// layer actually dispatches with (bench_depthwise has that operator's table).
///
/// Three more comparisons ride the same instrument:
///  - Winograd vs implicit GEMM on the same NHWC activation, with U
///    prepacked outside every timer; only k3s1 routes to Winograd.
///  - Winograd's dynamic s8 activation vs the int8 implicit GEMM on the same
///    s8 filter — the two routes a quantized model actually chooses between.
///  - Raw filter vs conv2d_prepack_weight, which packs the filter once outside
///    every timer. The packed arm must never lose — the caller already paid.
///  - MobileNetV2's convs in graph order, every call timed alone, so a row is
///    the cold cost its neighbours leave it.

#include "nnops/ops/conv2d.hpp"
#include "nnops/ops/depthwise_conv.hpp"
#include "nnops/detail/half.hpp"
#include "common/bench_harness.hpp"
#include "common/channel_last.hpp"
#include "common/cpu_pool.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <thread>
#include <type_traits>
#include <vector>

using namespace nnops;
using half = nnops::backend::cpu::half;

namespace {

inline float bench_as_float(float v) { return v; }
inline float bench_as_float(half v) { return nnops::backend::cpu::half_to_float(v); }

// ---- functional-API call helpers -------------------------------------------

/// Output descriptor as the one-element vector the call sites index.
std::vector<TensorDesc> bconv_desc(const Conv2DAttributes& attrs,
                                   std::span<const TensorDesc> d)
{
    TensorDesc o;
    if (!is_ok(conv2d_output_desc(attrs, d, o))) {
        return {};
    }
    return {o};
}

Status bconv_run(const Conv2DAttributes& attrs, TensorView& out,
                 std::span<const TensorView> in, const ComputeContext& ctx)
{
    return conv2d(attrs, out, in[0], in[1], in.size() > 2 ? in[2] : TensorView{}, ctx);
}

/// The class contract's query-or-fill, per call.
void bprepack_into(const Conv2DAttributes& attrs, std::span<const TensorView> in,
                   std::span<TensorView> out, const ComputeContext& ctx = {})
{
    if (in.empty() || out.empty()) {
        return;
    }
    if (out[0].is_empty()) {
        std::optional<TensorDesc> act;
        if (in.size() > 1) {
            act = in[1].desc();
        }
        TensorDesc d;
        if (!is_ok(conv2d_prepack_weight_desc(attrs, in[0], act, ctx, d))) {
            return;
        }
        std::vector<int64_t> shape(d.dims.begin(), d.dims.begin() + d.rank);
        const int64_t unit = static_cast<int64_t>(data_type_stride_unit(d.dtype));
        out[0] = TensorView(shape, d.dtype, nullptr, d.row_stride_elems * unit, d.layout,
                            in[0].quant_params());
        return;
    }
    conv2d_prepack_weight(attrs, in[0], out[0], ctx);
}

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

/// One interleaved A/B measurement at @p nt threads, in per-call ms.
struct AbResult {
    double a_ms = 0.0, b_ms = 0.0;   ///< median over rounds of the per-round min
    double null_pct = 0.0;           ///< median A2/A1 drift — the noise floor
};

template <class FA, class FB>
AbResult measure_ab(int nt, FA&& a, FB&& b, int iters, int rounds) {
    BenchPool pool(nt);
    ComputeContext ctx = nnops::test::bench_context();
    ctx.cpu = pool.cpu;
    const ComputeContext& use_ctx = (nt > 1) ? ctx : nnops::test::bench_context();

    auto run_a = [&]() { a(use_ctx); };
    auto run_b = [&]() { b(use_ctx); };
    run_a(); run_b(); run_a(); run_b();   // warm-up / page faults

    std::vector<double> a_ms, b_ms, null_pct;
    for (int r = 0; r < rounds; ++r) {
        const double a1 = time_ms(run_a, iters);
        const double b1 = time_ms(run_b, iters);
        const double a2 = time_ms(run_a, iters);   // null control
        const double b2 = time_ms(run_b, iters);
        a_ms.push_back(std::min(a1, a2));
        b_ms.push_back(std::min(b1, b2));
        null_pct.push_back(std::abs(a2 - a1) / std::min(a1, a2) * 100.0);
    }
    return {median_of(a_ms), median_of(b_ms), median_of(null_pct)};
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
    /// Depthwise rows run the DepthwiseConv operator, not Conv2D with groups == IC.
    bool dw = false;
};

/// Layer shapes from ResNet / MobileNet / Inception, plus the awkward planes.
const std::vector<Shape>& sweep() {
    static const std::vector<Shape> s = {
        // ---- 1x1: the dominant shape in a modern network --------------------
        {"pointwise 1x1 56x56  64->64",     1,   64,  56,  56,   64, 1, 1},
        {"expand    1x1 56x56  24->144",    1,   24,  56,  56,  144, 1, 1},
        {"project   1x1 56x56 144->24",     1,  144,  56,  56,   24, 1, 1},
        // The N sweep at fixed M and K: the project layer's twin with 3 and 9
        // full nr=16 panels, so the panel tail is the only thing that changes.
        {"pointwise 1x1 56x56 144->48",     1,  144,  56,  56,   48, 1, 1},
        {"pointwise 1x1 56x56 144->144",    1,  144,  56,  56,  144, 1, 1},
        {"pointwise 1x1 28x28 128->128",    1,  128,  28,  28,  128, 1, 1},
        {"project   1x1 14x14 576->96",     1,  576,  14,  14,   96, 1, 1},
        {"classifier 1x1  7x7 1280->1280",  1, 1280,   7,   7, 1280, 1, 1},
        // ---- 3x3 ------------------------------------------------------------
        {"conv 3x3 s1 56x56  64->64",       1,   64,  56,  56,   64, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s2 56x56 128->128",      1,  128,  56,  56,  128, 3, 3, 2, 2, 1, 1},
        {"conv 3x3 s1 28x28 256->256",      1,  256,  28,  28,  256, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s2 14x14 512->512",      1,  512,  14,  14,  512, 3, 3, 2, 2, 1, 1},
        {"conv 3x3 s1  7x7  512->512",      1,  512,   7,   7,  512, 3, 3, 1, 1, 1, 1},
        // ---- wide kernels ---------------------------------------------------
        // Both model stems: the tiny filter, 7x7 for ResNet and 3x3 for
        // MobileNet, where the gather the direct route skips is largest.
        {"stem 7x7 s2 224x224 3->64",       1,    3, 224, 224,   64, 7, 7, 2, 2, 3, 3},
        {"stem 3x3 s2 224x224 3->32",       1,    3, 224, 224,   32, 3, 3, 2, 2, 1, 1},
        {"conv 5x5 s1 28x28  32->32",       1,   32,  28,  28,   32, 5, 5, 1, 1, 2, 2},
        {"conv 5x5 s2 56x56  16->32",       1,   16,  56,  56,   32, 5, 5, 2, 2, 2, 2},
        // ---- grouped / batched ----------------------------------------------
        {"group 3x3 56x56 128->128 g4",     1,  128,  56,  56,  128, 3, 3, 1, 1, 1, 1, 4},
        {"depthwise 3x3 112x112 32",        1,   32, 112, 112,   32, 3, 3, 1, 1, 1, 1, 32, true},
        {"conv 3x3 s1 14x14 128->128 n8",   8,  128,  14,  14,  128, 3, 3, 1, 1, 1, 1},
    };
    return s;
}

/// MobileNetV2's own layer shapes, one row per distinct geometry, so a
/// per-layer reference (oneDNN's benchdnn, say) can be lined up row by row.
const std::vector<Shape>& mobilenetv2_shapes() {
    static const std::vector<Shape> s = {
        {"mnv2 stem k3s2 224 3->32",   1,    3, 224, 224,   32, 3, 3, 2, 2, 1, 1},
        {"mnv2 pw @112 32->16",        1,   32, 112, 112,   16, 1, 1},
        {"mnv2 pw @112 16->96",        1,   16, 112, 112,   96, 1, 1},
        {"mnv2 pw @56  96->24",        1,   96,  56,  56,   24, 1, 1},
        {"mnv2 pw @56  24->144",       1,   24,  56,  56,  144, 1, 1},
        {"mnv2 pw @56  144->24",       1,  144,  56,  56,   24, 1, 1},
        {"mnv2 pw @28  144->32",       1,  144,  28,  28,   32, 1, 1},
        {"mnv2 pw @28  32->192",       1,   32,  28,  28,  192, 1, 1},
        {"mnv2 pw @28  192->32",       1,  192,  28,  28,   32, 1, 1},
        {"mnv2 pw @14  192->64",       1,  192,  14,  14,   64, 1, 1},
        {"mnv2 pw @14  64->384",       1,   64,  14,  14,  384, 1, 1},
        {"mnv2 pw @14  384->64",       1,  384,  14,  14,   64, 1, 1},
        {"mnv2 pw @14  384->96",       1,  384,  14,  14,   96, 1, 1},
        {"mnv2 pw @14  96->576",       1,   96,  14,  14,  576, 1, 1},
        {"mnv2 pw @14  576->96",       1,  576,  14,  14,   96, 1, 1},
        {"mnv2 pw @7   576->160",      1,  576,   7,   7,  160, 1, 1},
        {"mnv2 pw @7   160->960",      1,  160,   7,   7,  960, 1, 1},
        {"mnv2 pw @7   960->160",      1,  960,   7,   7,  160, 1, 1},
        {"mnv2 pw @7   960->320",      1,  960,   7,   7,  320, 1, 1},
        {"mnv2 pw @7   320->1280",     1,  320,   7,   7, 1280, 1, 1},
    };
    return s;
}

// ============================================================
// Floating-point A/B: one layer in both layouts
// ============================================================

template <class T>
constexpr DataType dtype_of() {
    return std::is_same_v<T, float> ? DataType::f32 : DataType::f16;
}

/// One table row: the entry point.
struct AbLayer {
    virtual ~AbLayer() = default;
    virtual void run_nhwc(const ComputeContext&) = 0;
    double work = 0.0;   ///< 2 * MACs, for the GFLOPS column
};

template <class T>
std::vector<T> random_vec(std::span<const int64_t> shape, uint64_t seed) {
    if constexpr (std::is_same_v<T, float>) {
        auto [v, _] = test::make_random_tensor(shape, -1.0f, 1.0f, seed);
        return v;
    } else {
        auto [v, _] = test::make_random_f16_tensor(shape, -1.0f, 1.0f, seed);
        return v;
    }
}

template <class T>
struct AbFp : AbLayer {
    explicit AbFp(const Shape& c) : s(c) {
        icg = c.IC / c.groups;
        const int64_t ish[] = {c.N, c.IH, c.IW, c.IC};  // channel-last
        const int64_t wsh[] = {c.KH, c.KW, icg, c.OC};        // HWIO
        const int64_t bsh[] = {c.OC};
        constexpr DataType dt = dtype_of<T>();

        const auto in_raw = random_vec<T>(std::span<const int64_t>(ish, 4), 1);
        const auto w_raw  = random_vec<T>(std::span<const int64_t>(wsh, 4), 2);
        bias     = random_vec<T>(std::span<const int64_t>(bsh, 1), 3);
        in_cl    = test::channel_first_to_channel_last<T>(std::span<const T>(in_raw.data(), in_raw.size()),
                                          c.N, c.IC, c.IH, c.IW);
        w_cl     = w_raw;

        in_nhwc = TensorView(std::span<const int64_t>(ish, 4), dt, in_cl.data(),
                             TensorLayout::NHWC);
        w_nhwc  = TensorView(std::span<const int64_t>(wsh, 4), dt, w_cl.data(),
                             TensorLayout::HWIO);
        b_v     = TensorView(std::span<const int64_t>(bsh, 1), dt, bias.data());

        attrs.kernel_size = {c.KH, c.KW};
        attrs.stride = {c.SH, c.SW};
        attrs.padding = {c.PH, c.PW};
        attrs.groups = c.groups;

        const TensorDesc d0[] = {in_nhwc.desc(), w_nhwc.desc()};
        const auto od = bconv_desc(attrs, d0);
        OH = od[0].dims[1];
        OW = od[0].dims[2];
        work = 2.0 * static_cast<double>(c.N) * c.OC * OH * OW * icg * c.KH * c.KW;

        out_nhwc_buf.assign(static_cast<size_t>(od[0].numel()), T{});
        out_nhwc = TensorView(std::span<const int64_t>(od[0].dims.data(), 4), dt,
                              out_nhwc_buf.data(), TensorLayout::NHWC);
    }

    void run_nhwc(const ComputeContext& ctx) override {
        const TensorView ins[] = {in_nhwc, w_nhwc, b_v};
        bconv_run(attrs, out_nhwc, ins, ctx);
    }

    Shape s;
    int64_t icg = 1, OH = 0, OW = 0;
    Conv2DAttributes attrs{};
    std::vector<T> in_cl, w_cl, bias;
    std::vector<T> out_nhwc_buf;
    TensorView in_nhwc, w_nhwc, b_v;
    TensorView out_nhwc;
};

// ============================================================
// Quantized: s8 weight, u8 activation, f32 output
// ============================================================

struct AbI8 : AbLayer {
    explicit AbI8(const Shape& c, bool folded = false, bool i32_bias = false)
        : s(c), i32_bias_(i32_bias) {
        icg = c.IC / c.groups;
        const int64_t ish[] = {c.N, c.IH, c.IW, c.IC};  // channel-last
        const int64_t wsh[] = {c.OC, icg, c.KH, c.KW};        // OIHW
        const int64_t wsh_cl[] = {c.KH, c.KW, icg, c.OC};     // HWIO
        const int64_t bsh[] = {c.OC};
        const float s_x = 1.0f / 128.0f;   // 2^-7, exact in binary
        const int32_t zp_x = 128;

        const int64_t act_n = c.N * c.IC * c.IH * c.IW;
        act_raw.resize(static_cast<size_t>(act_n));
        {
            test::XorShift128 rng(11);
            for (auto& v : act_raw) {
                v = static_cast<uint8_t>(quant_u8(rng.next_float(-1.0f, 1.0f), s_x, zp_x));
            }
        }
        act_cl = test::channel_first_to_channel_last<uint8_t>(
            std::span<const uint8_t>(act_raw.data(), act_raw.size()),
            c.N, c.IC, c.IH, c.IW);

        w_oihw.resize(static_cast<size_t>(c.OC * icg * c.KH * c.KW));
        {
            test::XorShift128 rng(12);
            for (auto& v : w_oihw) {
                v = static_cast<int8_t>(quant_s8(rng.next_float(-1.0f, 1.0f), 127.0f));
            }
        }
        w_hwio = test::oihw_to_hwio<int8_t>(
            std::span<const int8_t>(w_oihw.data(), w_oihw.size()), c.OC, icg, c.KH, c.KW);

        w_s.resize(static_cast<size_t>(c.OC));
        w_zp.assign(static_cast<size_t>(c.OC), 0);
        bias.resize(static_cast<size_t>(c.OC));
        for (int64_t oc = 0; oc < c.OC; ++oc) {
            w_s[static_cast<size_t>(oc)] = 0.01f * static_cast<float>(1 + oc % 5);
        }
        {
            test::XorShift128 rng(13);
            for (auto& v : bias) { v = rng.next_float(-0.5f, 0.5f); }
        }

        attrs.kernel_size = {c.KH, c.KW};
        attrs.stride = {c.SH, c.SW};
        attrs.padding = {c.PH, c.PW};
        attrs.groups = c.groups;
        if (folded) {
            // What a QDQ graph's conv looks like after the fold: the quantize /
            // dequantize round trip and the clip ride the epilogue, and the
            // destination is Q2's u8 grid.
            attrs.output_dtype = DataType::u8;
            attrs.epilogue.qdq_scale = 0.05f;
            attrs.epilogue.qdq_zero_point = 128;
            attrs.epilogue.qdq_min = 0;
            attrs.epilogue.qdq_max = 255;
            attrs.epilogue.min_clip = 0.0f;
            attrs.epilogue.max_clip = 6.0f;
        }

        QuantParams qa;
        qa.granularity = QuantGranularity::PerTensor;
        qa.scale = s_x;
        qa.zero_point = zp_x;
        QuantParams qw;
        qw.granularity = QuantGranularity::PerChannel;
        qw.scale_data = w_s.data();
        qw.zero_point_data = w_zp.data();
        qw.num_scales = c.OC;

        in_nhwc = TensorView(std::span<const int64_t>(ish, 4), DataType::u8,
                             act_cl.data(), TensorLayout::NHWC, qa);
        w_nhwc  = TensorView(std::span<const int64_t>(wsh_cl, 4), DataType::s8,
                             w_hwio.data(), TensorLayout::HWIO, qw);
        if (i32_bias_) {
            // What the QDQ fold hands a conv: b_i32 = round(b / (s_a*s_b)).
            bias_i32.resize(static_cast<size_t>(c.OC));
            for (int64_t oc = 0; oc < c.OC; ++oc) {
                bias_i32[static_cast<size_t>(oc)] = static_cast<int32_t>(std::nearbyintf(
                    bias[static_cast<size_t>(oc)] / (s_x * w_s[static_cast<size_t>(oc)])));
            }
            b_v = TensorView(std::span<const int64_t>(bsh, 1), DataType::s32, bias_i32.data());
        } else {
            b_v = TensorView(std::span<const int64_t>(bsh, 1), DataType::f32, bias.data());
        }

        const TensorDesc d0[] = {in_nhwc.desc(), w_nhwc.desc(), b_v.desc()};
        const auto od = bconv_desc(attrs, d0);
        OH = od[0].dims[1];
        OW = od[0].dims[2];
        work = 2.0 * static_cast<double>(c.N) * c.OC * OH * OW * icg * c.KH * c.KW;

        if (folded) {
            QuantParams qo;
            qo.granularity = QuantGranularity::PerTensor;
            qo.scale = 0.02f;
            qo.zero_point = 128;
            out_u8.assign(static_cast<size_t>(od[0].numel()), 0);
            out_nhwc = TensorView(std::span<const int64_t>(od[0].dims.data(), 4), DataType::u8,
                                  out_u8.data(), TensorLayout::NHWC, qo);
        } else {
            out_nhwc_buf.assign(static_cast<size_t>(od[0].numel()), 0.0f);
            out_nhwc = TensorView(std::span<const int64_t>(od[0].dims.data(), 4), DataType::f32,
                                  out_nhwc_buf.data(), TensorLayout::NHWC);
        }
        folded_ = folded;
    }

    static int32_t quant_u8(float x, float inv, int32_t zp) {
        const int32_t q = static_cast<int32_t>(std::nearbyintf(
            std::fmaf(x, inv, static_cast<float>(zp))));
        return std::min(std::max(q, 0), 255);
    }
    static int32_t quant_s8(float x, float inv) {
        const int32_t q = static_cast<int32_t>(std::nearbyintf(x * inv));
        return std::min(std::max(q, -128), 127);
    }

    void run_nhwc(const ComputeContext& ctx) override {
        const TensorView ins[] = {in_nhwc, w_nhwc, b_v};
        bconv_run(attrs, out_nhwc, ins, ctx);
    }

    Shape s;
    int64_t icg = 1, OH = 0, OW = 0;
    Conv2DAttributes attrs{};
    std::vector<uint8_t> act_raw, act_cl;
    std::vector<int8_t> w_oihw, w_hwio;
    std::vector<float> w_s, bias;
    std::vector<int32_t> w_zp;
    std::vector<float> out_nhwc_buf;
    std::vector<uint8_t> out_u8;
    TensorView in_nhwc, w_nhwc, b_v;
    TensorView out_nhwc;
    bool folded_ = false;
    bool i32_bias_ = false;
    std::vector<int32_t> bias_i32;
};

// ============================================================
// Winograd vs implicit GEMM
// ============================================================
//
// A = implicit GEMM on the raw HWIO filter, B = Winograd with U prepacked; both
// write the same NHWC output, so the row is purely the algorithm.

/// k3s1 shapes from 224 down to 7x7 — how far the Winograd policy should reach.
const std::vector<Shape>& wino_sweep() {
    static const std::vector<Shape> s = {
        {"conv 3x3 s1  224x224   3->64", 1,    3, 224, 224,   64, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1  224x224  64->64", 1,   64, 224, 224,   64, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1 112x112  32->32",  1,   32, 112, 112,   32, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1 112x112  64->64",  1,   64, 112, 112,   64, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1  56x56  32->32",   1,   32,  56,  56,   32, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1  56x56  64->64",   1,   64,  56,  56,   64, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1  56x56 128->128",  1,  128,  56,  56,  128, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1  56x56 256->256",  1,  256,  56,  56,  256, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1  28x28  32->32",   1,   32,  28,  28,   32, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1  28x28  64->64",   1,   64,  28,  28,   64, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1  28x28 128->128",  1,  128,  28,  28,  128, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1  28x28 256->256",  1,  256,  28,  28,  256, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1  28x28 512->512",  1,  512,  28,  28,  512, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1  14x14  32->32",   1,   32,  14,  14,   32, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1  14x14  64->64",   1,   64,  14,  14,   64, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1  14x14 128->128",  1,  128,  14,  14,  128, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1  14x14 256->256",  1,  256,  14,  14,  256, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1   7x7   64->64",   1,   64,   7,   7,   64, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1   7x7  256->256",  1,  256,   7,   7,  256, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1   7x7  512->512",  1,  512,   7,   7,  512, 3, 3, 1, 1, 1, 1},
        {"conv 3x3 s1  28x28 128->128 n4", 4, 128, 28,  28,  128, 3, 3, 1, 1, 1, 1},
    };
    return s;
}

template <class T>
struct AbWino {
    /// @param nt the pool this row will be timed on. It has to reach prepack:
    /// the order policy weighs the plane against the worker count, and a
    /// prepack that assumed one worker would bake a different U than the call
    /// it is being measured against.
    /// @param order pins the transform order (2 = F(2,3), 4 = F(4,3)); 0 lets
    /// prepack pick it from the channel count and the plane.
    explicit AbWino(const Shape& c, int nt, int64_t order = 0) : s(c) {
        const int64_t ish[] = {c.N, c.IH, c.IW, c.IC};  // channel-last
        const int64_t wsh[] = {c.KH, c.KW, c.IC, c.OC};   // HWIO
        constexpr DataType dt = dtype_of<T>();

        // Same values on both routes, converted once outside every timer.
        const auto in32 = random_vec<T>(std::span<const int64_t>(ish, 4), 1);
        const auto w32  = random_vec<T>(std::span<const int64_t>(wsh, 4), 2);
        in_cl = test::channel_first_to_channel_last<T>(std::span<const T>(in32.data(), in32.size()),
                                      c.N, c.IC, c.IH, c.IW);
        w_hwio = w32;   // already [KH][KW][IC][OC]

        in_v = TensorView(std::span<const int64_t>(ish, 4), dt, in_cl.data(),
                          TensorLayout::NHWC);
        w_v  = TensorView(std::span<const int64_t>(wsh, 4), dt, w_hwio.data(),
                          TensorLayout::HWIO);

        Conv2DAttributes attrs{};
        attrs.kernel_size = {c.KH, c.KW};
        attrs.stride = {c.SH, c.SW};
        attrs.padding = {c.PH, c.PW};
        attrs.groups = c.groups;
        im_attrs = attrs;
        im_attrs.algorithm = ConvAlgorithm::ImplicitGemm;
        wn_attrs = attrs;
        wn_attrs.algorithm = ConvAlgorithm::Winograd;
        wn_attrs.winograd_order = static_cast<WinogradOrder>(order);

        const TensorDesc d0[] = {in_v.desc(), w_v.desc()};
        const auto od = bconv_desc(im_attrs, d0);
        out_desc = od[0];
        OH = od[0].dims[1];
        OW = od[0].dims[2];
        work_im = 2.0 * static_cast<double>(c.N) * c.OC * OH * OW * c.IC * 9.0;

        out_buf.assign(static_cast<size_t>(od[0].numel()), T{});
        out_v = test::make_channel_first(out_desc, out_buf.data());

        // Prepack U (query -> allocate -> pack), once and outside every timer.
        // The activation rides along so an unpinned order can weigh the plane.
        {
            // A worker count without a grid hook: prepack still runs serially,
            // but thread_slot_count() reports the team the row will run on.
            ComputeContext ctx = nnops::test::bench_context();
            const int team = nt;
            ctx.cpu.num_threads = [team]() { return team; };
            ctx.cpu.thread_id = []() { return 0; };
            TensorView q;
            TensorView wi[] = {w_v, in_v};
            TensorView wo[] = {q};
            bprepack_into(wn_attrs, wi, wo, ctx);
            q = wo[0];
            u_buf.assign(static_cast<size_t>(q.storage_bytes() / sizeof(T)), T{});
            u_v = TensorView(q.shape_span(), q.data_type(), u_buf.data(), q.pitch(),
                             q.layout());
            TensorView wo2[] = {u_v};
            bprepack_into(wn_attrs, wi, wo2, ctx);
        }
        // The transform order is prepack's choice, and it is what the row's
        // FLOP count has to reflect: 16 positions over 2x2 tiles or 36 over
        // 4x4. Read it back off the U rather than guessing alongside it.
        const int64_t pos  = u_v.shape(0);
        const int64_t tile = (pos == 36) ? 4 : 2;
        ord = (pos == 36) ? "F(4,3)" : "F(2,3)";
        const int64_t ntiles = ((OH + tile - 1) / tile) * ((OW + tile - 1) / tile);
        work_wn = 2.0 * static_cast<double>(c.N) * c.OC * ntiles * c.IC *
                  static_cast<double>(pos);
    }

    void run_im(const ComputeContext& ctx) {
        const TensorView ins[] = {in_v, w_v};
        bconv_run(im_attrs, out_v, ins, ctx);
    }
    void run_wn(const ComputeContext& ctx) {
        const TensorView ins[] = {in_v, u_v};
        bconv_run(wn_attrs, out_v, ins, ctx);
    }

    Shape s;
    const char* ord = "F(2,3)";   // the transform order prepack chose
    int64_t OH = 0, OW = 0;
    double work_im = 0.0, work_wn = 0.0;
    Conv2DAttributes im_attrs, wn_attrs;
    std::vector<T> in_cl, w_hwio, u_buf, out_buf;
    TensorView in_v, w_v, u_v, out_v;
    TensorDesc out_desc{};
};

template <class T>
void run_wino_table(const char* title) {
    const int iters = 10, rounds = 3;
    std::printf("\n== %s ==\n", title);
    for (int nt : bench_threads()) {
        std::printf("  %d thread%s\n", nt, nt == 1 ? "" : "s");
        std::printf("    %-32s %7s %8s %8s | %8s %8s | %s | %s\n",
                    "layer", "order", "im gemm ms", "GFLOPS", "wino ms", "GFLOPS",
                    "wino time", "verdict");
        int wins = 0, losses = 0, ties = 0;
        double tot_im = 0.0, tot_wn = 0.0;
        for (const auto& c : wino_sweep()) {
            auto op = std::make_unique<AbWino<T>>(c, nt);
            const AbResult r = measure_ab(nt,
                [&](const ComputeContext& x) { op->run_im(x); },
                [&](const ComputeContext& x) { op->run_wn(x); },
                iters, rounds);
            const double ratio = r.b_ms / r.a_ms;
            const bool real = std::abs(r.a_ms - r.b_ms) / r.a_ms * 100.0 > r.null_pct;
            const char* verdict = !real ? "tie (noise)"
                                : (ratio < 1.0 ? "wino wins" : "im gemm wins");
            if (!real) { ++ties; } else if (ratio < 1.0) { ++wins; } else { ++losses; }
            tot_im += r.a_ms;
            tot_wn += r.b_ms;
            std::printf("    %-32s %7s %8.3f %8.1f | %8.3f %8.1f | %8.2fx | %s\n",
                        c.name, op->ord, r.a_ms, op->work_im / r.a_ms / 1e6,
                        r.b_ms, op->work_wn / r.b_ms / 1e6, ratio, verdict);
        }
        std::printf("    %-32s %7s %8.3f %8s | %8.3f %8s | %8.2fx | "
                    "%d win, %d lose, %d tie\n",
                    "sum of the layers", "", tot_im, "", tot_wn, "",
                    tot_wn / tot_im, wins, losses, ties);
    }
}

// ============================================================
// The transform order: F(2,3) against F(4,3)
// ============================================================
//
// Both arms run the same Winograd kernel on the same activation and
// differ only in U — 16 positions over 2x2 tiles against 36 over 4x4 — so a row
// prices the order, and the totals say whether the 1.78x fewer multiplies reach
// the wall clock on this route.

template <class T>
void run_wino_order_ab(const char* title) {
    const int iters = 10, rounds = 3;
    std::printf("\n== %s ==\n", title);
    for (int nt : bench_threads()) {
        std::printf("  %d thread%s\n", nt, nt == 1 ? "" : "s");
        std::printf("    %-32s | %8s %8s | %8s %8s | %s | %s\n",
                    "layer", "F(2,3) ms", "GFLOPS", "F(4,3) ms", "GFLOPS",
                    "F43/F23", "null");
        double tot23 = 0.0, tot43 = 0.0;
        for (const auto& c : wino_sweep()) {
            auto op23 = std::make_unique<AbWino<T>>(c, nt, 2);
            auto op43 = std::make_unique<AbWino<T>>(c, nt, 4);
            const AbResult r = measure_ab(nt,
                [&](const ComputeContext& x) { op23->run_wn(x); },
                [&](const ComputeContext& x) { op43->run_wn(x); },
                iters, rounds);
            tot23 += r.a_ms;
            tot43 += r.b_ms;
            const bool real =
                std::abs(r.b_ms - r.a_ms) / r.a_ms * 100.0 > r.null_pct;
            std::printf("    %-32s | %8.3f %8.1f | %8.3f %8.1f | %5.2fx%s | %.1f%%\n",
                        c.name, r.a_ms, op23->work_wn / r.a_ms / 1e6,
                        r.b_ms, op43->work_wn / r.b_ms / 1e6, r.b_ms / r.a_ms,
                        real ? "" : " (noise)", r.null_pct);
        }
        std::printf("    %-32s | %8.3f %8s | %8.3f %8s | %5.2fx |\n",
                    "sum of the layers", tot23, "", tot43, "", tot43 / tot23);
    }
}

// ============================================================
// Winograd's dynamically quantized activation vs the int8 implicit GEMM
// ============================================================
//
// The same s8 filter (per-channel scales) and the same fp activation. A is the
// existing quantized route: it materializes the activation with the caller's
// per-tensor scale and runs the im2col int8 GEMM. B transforms, takes a row
// absmax per transform position and runs the int8 GEMM in the transform domain.
// Both write the same destination, so a row is the route.

template <class T>
struct AbWinoDq {
    explicit AbWinoDq(const Shape& c, int nt) : s(c) {
        const int64_t ish[] = {c.N, c.IH, c.IW, c.IC};   // channel-last
        const int64_t wsh[] = {c.KH, c.KW, c.IC / c.groups, c.OC}; // HWIO
        constexpr DataType dt = dtype_of<T>();
        const int64_t OC = c.OC, IC = c.IC;

        const auto in32 = random_vec<T>(std::span<const int64_t>(ish, 4), 1);
        in_cl = test::channel_first_to_channel_last<T>(
            std::span<const T>(in32.data(), in32.size()), c.N, c.IC, c.IH, c.IW);
        in_v = TensorView(std::span<const int64_t>(ish, 4), dt, in_cl.data(),
                          TensorLayout::NHWC);

        // The filter is a quantized model's: fp values, per-channel s8 storage.
        const auto w32 = random_vec<T>(std::span<const int64_t>(wsh, 4), 2);
        w_scale.assign(static_cast<size_t>(OC), 1.0f);
        w_s8.resize(w32.size());
        for (int64_t oc = 0; oc < OC; ++oc) {
            float amax = 0.0f;
            for (int64_t k = 0; k < 9; ++k) {
                for (int64_t ic = 0; ic < IC / c.groups; ++ic) {
                    amax = std::max(amax, std::fabs(bench_as_float(
                        w32[static_cast<size_t>((k * (IC / c.groups) + ic) * OC + oc)])));
                }
            }
            w_scale[static_cast<size_t>(oc)] = amax > 0.0f ? amax / 127.0f : 1.0f;
        }
        for (size_t i = 0; i < w32.size(); ++i) {
            const float s = w_scale[i % static_cast<size_t>(OC)];
            const long q = std::lround(bench_as_float(w32[i]) / s);
            w_s8[i] = static_cast<int8_t>(std::min<long>(127, std::max<long>(-127, q)));
        }
        wq.granularity = QuantGranularity::PerChannel;
        wq.scale_data = w_scale.data();
        wq.num_scales = OC;
        w_v = TensorView(std::span<const int64_t>(wsh, 4), DataType::s8, w_s8.data(),
                         TensorLayout::HWIO, wq);

        // The implicit route wants an activation scale; use the plane's absmax,
        // the best a static per-tensor calibration could do.
        float amax = 0.0f;
        for (const T& v : in_cl) { amax = std::max(amax, std::fabs(bench_as_float(v))); }
        act_qp.scale = amax > 0.0f ? amax / 127.0f : 1.0f;
        in_v_imq = TensorView(std::span<const int64_t>(ish, 4), dt, in_cl.data(),
                              TensorLayout::NHWC, act_qp);

        Conv2DAttributes attrs{};
        attrs.kernel_size = {c.KH, c.KW};
        attrs.stride = {c.SH, c.SW};
        attrs.padding = {c.PH, c.PW};
        attrs.groups = c.groups;
        im_attrs = attrs;
        im_attrs.algorithm = ConvAlgorithm::ImplicitGemm;
        wn_attrs = attrs;
        wn_attrs.algorithm = ConvAlgorithm::Winograd;
        wn_attrs.winograd_dynamic_quant = true;

        const TensorDesc d0[] = {in_v.desc(), w_v.desc()};
        const auto od = bconv_desc(im_attrs, d0);
        out_desc = od[0];
        OH = od[0].dims[1];
        OW = od[0].dims[2];
        work_im = 2.0 * static_cast<double>(c.N) * c.OC * OH * OW * c.IC * 9.0;

        out_buf.assign(static_cast<size_t>(od[0].numel()), T{});
        out_v = test::make_channel_first(out_desc, out_buf.data());

        // Prepack the s8 U (query -> allocate -> pack), outside every timer.
        ComputeContext ctx = nnops::test::bench_context();
        const int team = nt;
        ctx.cpu.num_threads = [team]() { return team; };
        ctx.cpu.thread_id = []() { return 0; };
        TensorView q;
        TensorView wi[] = {w_v, in_v};
        TensorView wo[] = {q};
        bprepack_into(wn_attrs, wi, wo, ctx);
        q = wo[0];
        if (q.rank() == 0) {
            return; // this geometry has no int8 Winograd panel set
        }
        u_buf.assign(static_cast<size_t>(q.storage_bytes()), int8_t{});
        u_v = TensorView(q.shape_span(), q.data_type(), u_buf.data(), q.pitch(), q.layout());
        TensorView wo2[] = {u_v};
        bprepack_into(wn_attrs, wi, wo2, ctx);
        ok = true;

        const int64_t pos = u_v.shape(0);
        const int64_t tile = (pos == 36) ? 4 : 2;
        ord = (pos == 36) ? "F(4,3)" : "F(2,3)";
        const int64_t ntiles = ((OH + tile - 1) / tile) * ((OW + tile - 1) / tile);
        work_wn = 2.0 * static_cast<double>(c.N) * c.OC * ntiles * c.IC *
                  static_cast<double>(pos);
    }

    void run_im(const ComputeContext& ctx) {
        const TensorView ins[] = {in_v_imq, w_v};
        bconv_run(im_attrs, out_v, ins, ctx);
    }
    void run_wn(const ComputeContext& ctx) {
        const TensorView ins[] = {in_v, u_v};
        bconv_run(wn_attrs, out_v, ins, ctx);
    }

    Shape s;
    bool ok = false;
    const char* ord = "F(2,3)";
    int64_t OH = 0, OW = 0;
    double work_im = 0.0, work_wn = 0.0;
    QuantParams wq{}, act_qp{};
    Conv2DAttributes im_attrs, wn_attrs;
    std::vector<T> in_cl, out_buf;
    std::vector<float> w_scale;
    std::vector<int8_t> w_s8, u_buf;
    TensorView in_v, in_v_imq, w_v, u_v, out_v;
    TensorDesc out_desc{};
};

template <class T>
void run_wino_dq_table(const char* title) {
    const int iters = 10, rounds = 3;
    std::printf("\n== %s ==\n", title);
    for (int nt : bench_threads()) {
        std::printf("  %d thread%s\n", nt, nt == 1 ? "" : "s");
        std::printf("    %-32s %7s %8s %8s | %8s %8s | %s | %4s | %s\n",
                    "layer", "order", "int8 im ms", "GFLOPS", "wino dq ms", "GFLOPS",
                    "dq time", "rec", "verdict");
        int wins = 0, losses = 0, ties = 0, skipped = 0;
        int rec_use = 0, rec_lost = 0, rec_missed = 0;
        double tot_im = 0.0, tot_wn = 0.0;
        for (const auto& c : wino_sweep()) {
            auto op = std::make_unique<AbWinoDq<T>>(c, nt);
            if (!op->ok) {
                ++skipped;
                continue;
            }
            const AbResult r = measure_ab(nt,
                [&](const ComputeContext& x) { op->run_im(x); },
                [&](const ComputeContext& x) { op->run_wn(x); },
                iters, rounds);
            const double ratio = r.b_ms / r.a_ms;
            const bool real = std::abs(r.a_ms - r.b_ms) / r.a_ms * 100.0 > r.null_pct;
            const char* verdict = !real ? "tie (noise)"
                                : (ratio < 1.0 ? "dq wins" : "int8 im wins");
            if (!real) { ++ties; } else if (ratio < 1.0) { ++wins; } else { ++losses; }
            // The route recommendation this row is priced for: a "use" that the
            // timer contradicts, or a "skip" the timer says was a win, is the
            // fence being wrong at this geometry/team size.
            const bool rec = nnops::winograd_dynamic_quant_applicable(
                op->wn_attrs, c.IC / c.groups, c.OC / c.groups, c.IH, c.IW, nt);
            if (rec) { ++rec_use; }
            if (real && ratio >= 1.0 && rec) { ++rec_lost; }
            if (real && ratio < 1.0 && !rec) { ++rec_missed; }
            tot_im += r.a_ms;
            tot_wn += r.b_ms;
            std::printf("    %-32s %7s %8.3f %8.1f | %8.3f %8.1f | %8.2fx | %4s | %s\n",
                        c.name, op->ord, r.a_ms, op->work_im / r.a_ms / 1e6,
                        r.b_ms, op->work_wn / r.b_ms / 1e6, ratio,
                        rec ? "use" : "skip", verdict);
        }
        std::printf("    %-32s %7s %8.3f %8s | %8.3f %8s | %8.2fx | "
                    "%d win, %d lose, %d tie | rec %d use, %d lost, %d missed",
                    "sum of the layers", "", tot_im, "", tot_wn, "",
                    tot_wn / std::max(1e-9, tot_im), wins, losses, ties, rec_use,
                    rec_lost, rec_missed);
        if (skipped > 0) {
            std::printf(" (%d skipped: no s8 U)", skipped);
        }
        std::printf("\n");
    }
}

// ============================================================
// Winograd's dynamic s8 activation vs the fp Winograd route
// ============================================================
//
// Both arms are F(2,3) Winograd on the same layer and activation; A keeps the
// fp weight (and so the fp transform-domain GEMM), B is the same layer with
// per-channel s8 weights and the per-row dynamic activation. This is the
// question a model with fp weights asks: is quantizing the layer worth it over
// the fp Winograd it already has?

template <class T>
struct AbWinoDqVsFp {
    explicit AbWinoDqVsFp(const Shape& c, int nt) : s(c) {
        const int64_t ish[] = {c.N, c.IH, c.IW, c.IC};             // channel-last
        const int64_t wsh[] = {c.KH, c.KW, c.IC / c.groups, c.OC};  // HWIO
        constexpr DataType dt = dtype_of<T>();
        const int64_t OC = c.OC, IC = c.IC;

        const auto in_raw = random_vec<T>(std::span<const int64_t>(ish, 4), 1);
        in_cl = test::channel_first_to_channel_last<T>(
            std::span<const T>(in_raw.data(), in_raw.size()), c.N, c.IC, c.IH, c.IW);
        in_v = TensorView(std::span<const int64_t>(ish, 4), dt, in_cl.data(),
                          TensorLayout::NHWC);

        w_fp = random_vec<T>(std::span<const int64_t>(wsh, 4), 2);
        // The same values, quantized per output channel for the dynamic arm.
        w_scale.assign(static_cast<size_t>(OC), 1.0f);
        w_s8.resize(w_fp.size());
        for (int64_t oc = 0; oc < OC; ++oc) {
            float amax = 0.0f;
            for (int64_t k = 0; k < 9; ++k) {
                for (int64_t ic = 0; ic < IC / c.groups; ++ic) {
                    amax = std::max(amax, std::fabs(bench_as_float(
                        w_fp[static_cast<size_t>((k * (IC / c.groups) + ic) * OC + oc)])));
                }
            }
            w_scale[static_cast<size_t>(oc)] = amax > 0.0f ? amax / 127.0f : 1.0f;
        }
        for (size_t i = 0; i < w_fp.size(); ++i) {
            const float sc = w_scale[i % static_cast<size_t>(OC)];
            const long q = std::lround(bench_as_float(w_fp[i]) / sc);
            w_s8[i] = static_cast<int8_t>(std::min<long>(127, std::max<long>(-127, q)));
        }
        wq.granularity = QuantGranularity::PerChannel;
        wq.scale_data = w_scale.data();
        wq.num_scales = OC;

        w_fp_v = TensorView(std::span<const int64_t>(wsh, 4), dt, w_fp.data(),
                            TensorLayout::HWIO);
        w_s8_v = TensorView(std::span<const int64_t>(wsh, 4), DataType::s8, w_s8.data(),
                            TensorLayout::HWIO, wq);

        Conv2DAttributes attrs{};
        attrs.kernel_size = {c.KH, c.KW};
        attrs.stride = {c.SH, c.SW};
        attrs.padding = {c.PH, c.PW};
        attrs.groups = c.groups;
        attrs.algorithm = ConvAlgorithm::Winograd;
        attrs.winograd_order = WinogradOrder::F23;
        fp_attrs = attrs;
        dq_attrs = attrs;
        dq_attrs.winograd_dynamic_quant = true;

        const TensorDesc d0[] = {in_v.desc(), w_s8_v.desc()};
        const auto od = bconv_desc(dq_attrs, d0);
        out_desc = od[0];
        OH = od[0].dims[1];
        OW = od[0].dims[2];
        out_buf.assign(static_cast<size_t>(od[0].numel()), T{});
        out_v = test::make_channel_first(out_desc, out_buf.data());

        // Both arms are F(2,3) over the same tiles.
        const int64_t tiles = ((OH + 1) / 2) * ((OW + 1) / 2);
        work = 2.0 * static_cast<double>(c.N) * c.OC * tiles * c.IC * 16.0;

        ComputeContext ctx = nnops::test::bench_context();
        const int team = nt;
        ctx.cpu.num_threads = [team]() { return team; };
        ctx.cpu.thread_id = []() { return 0; };
        TensorView wi_fp[] = {w_fp_v, in_v};
        TensorView q_fp;
        TensorView wo_fp[] = {q_fp};
        bprepack_into(fp_attrs, wi_fp, wo_fp, ctx);
        q_fp = wo_fp[0];
        if (q_fp.rank() == 0) { return; }
        u_fp_buf.assign(static_cast<size_t>(q_fp.storage_bytes() / sizeof(T)), T{});
        u_fp_v = TensorView(q_fp.shape_span(), q_fp.data_type(), u_fp_buf.data(), q_fp.pitch(),
                            q_fp.layout());
        TensorView wo_fp2[] = {u_fp_v};
        bprepack_into(fp_attrs, wi_fp, wo_fp2, ctx);

        TensorView wi_dq[] = {w_s8_v, in_v};
        TensorView q_dq;
        TensorView wo_dq[] = {q_dq};
        bprepack_into(dq_attrs, wi_dq, wo_dq, ctx);
        q_dq = wo_dq[0];
        if (q_dq.rank() == 0) { return; }
        u_dq_buf.assign(static_cast<size_t>(q_dq.storage_bytes()), int8_t{});
        u_dq_v = TensorView(q_dq.shape_span(), q_dq.data_type(), u_dq_buf.data(), q_dq.pitch(),
                            q_dq.layout());
        TensorView wo_dq2[] = {u_dq_v};
        bprepack_into(dq_attrs, wi_dq, wo_dq2, ctx);
        ok = true;
    }

    void run_fp(const ComputeContext& ctx) {
        const TensorView ins[] = {in_v, u_fp_v};
        bconv_run(fp_attrs, out_v, ins, ctx);
    }
    void run_dq(const ComputeContext& ctx) {
        const TensorView ins[] = {in_v, u_dq_v};
        bconv_run(dq_attrs, out_v, ins, ctx);
    }

    Shape s;
    bool ok = false;
    int64_t OH = 0, OW = 0;
    double work = 0.0;
    QuantParams wq{};
    Conv2DAttributes fp_attrs, dq_attrs;
    std::vector<T> in_cl, w_fp, u_fp_buf, out_buf;
    std::vector<float> w_scale;
    std::vector<int8_t> w_s8, u_dq_buf;
    TensorView in_v, w_fp_v, w_s8_v, u_fp_v, u_dq_v, out_v;
    TensorDesc out_desc{};
};

template <class T>
void run_wino_dq_vs_fp_table(const char* title) {
    const int iters = 10, rounds = 3;
    std::printf("\n== %s ==\n", title);
    for (int nt : bench_threads()) {
        std::printf("  %d thread%s\n", nt, nt == 1 ? "" : "s");
        std::printf("    %-32s %8s %8s | %8s %8s | %s | %s\n",
                    "layer", "fp wino ms", "GFLOPS", "dq wino ms", "GFLOPS",
                    "dq time", "verdict");
        int wins = 0, losses = 0, ties = 0, skipped = 0;
        double tot_fp = 0.0, tot_dq = 0.0;
        for (const auto& c : wino_sweep()) {
            auto op = std::make_unique<AbWinoDqVsFp<T>>(c, nt);
            if (!op->ok) {
                ++skipped;
                continue;
            }
            const AbResult r = measure_ab(nt,
                [&](const ComputeContext& x) { op->run_fp(x); },
                [&](const ComputeContext& x) { op->run_dq(x); },
                iters, rounds);
            const double ratio = r.b_ms / r.a_ms;
            const bool real = std::abs(r.a_ms - r.b_ms) / r.a_ms * 100.0 > r.null_pct;
            const char* verdict = !real ? "tie (noise)"
                                : (ratio < 1.0 ? "dq wins" : "fp wino wins");
            if (!real) { ++ties; } else if (ratio < 1.0) { ++wins; } else { ++losses; }
            tot_fp += r.a_ms;
            tot_dq += r.b_ms;
            std::printf("    %-32s %8.3f %8.1f | %8.3f %8.1f | %8.2fx | %s\n",
                        c.name, r.a_ms, op->work / r.a_ms / 1e6,
                        r.b_ms, op->work / r.b_ms / 1e6, ratio, verdict);
        }
        std::printf("    %-32s %8.3f %8s | %8.3f %8s | %8.2fx | "
                    "%d win, %d lose, %d tie",
                    "sum of the layers", tot_fp, "", tot_dq, "",
                    tot_dq / std::max(1e-9, tot_fp), wins, losses, ties);
        if (skipped > 0) {
            std::printf(" (%d skipped)", skipped);
        }
        std::printf("\n");
    }
}

// ============================================================
// The prepacked filter: the same call, raw vs packed
// ============================================================
//
// A passes the raw filter, so compute() packs it once per call (per task when it
// does not fit the arena); B passes the prepackWeights blob. Same output buffer,
// so a row prices the per-call pack.

template <class T>
struct AbPacked {
    explicit AbPacked(const Shape& c) : s(c) {
        icg = c.IC / c.groups;
        const int64_t ish[] = {c.N, c.IH, c.IW, c.IC};  // channel-last
        const int64_t wsh[] = {c.KH, c.KW, icg, c.OC};   // HWIO
        const int64_t bsh[] = {c.OC};
        constexpr DataType dt = dtype_of<T>();

        const auto in_raw = random_vec<T>(std::span<const int64_t>(ish, 4), 1);
        in_buf = test::channel_first_to_channel_last<T>(std::span<const T>(in_raw.data(), in_raw.size()),
                                       c.N, c.IC, c.IH, c.IW);
        w_raw = random_vec<T>(std::span<const int64_t>(wsh, 4), 2);
        bias = random_vec<T>(std::span<const int64_t>(bsh, 1), 3);

        in_v = TensorView(std::span<const int64_t>(ish, 4), dt, in_buf.data(),
                          TensorLayout::NHWC);
        w_v  = TensorView(std::span<const int64_t>(wsh, 4), dt,
                          w_raw.data(), TensorLayout::HWIO);
        b_v  = TensorView(std::span<const int64_t>(bsh, 1), dt, bias.data());

        attrs.kernel_size = {c.KH, c.KW};
        attrs.stride = {c.SH, c.SW};
        attrs.padding = {c.PH, c.PW};
        attrs.groups = c.groups;
        attrs.algorithm = ConvAlgorithm::ImplicitGemm;

        const TensorDesc d0[] = {in_v.desc(), w_v.desc(), b_v.desc()};
        const auto od = bconv_desc(attrs, d0);
        out_desc = od[0];
        OH = od[0].dims[1];
        OW = od[0].dims[2];
        work = 2.0 * static_cast<double>(c.N) * c.OC * OH * OW * icg * c.KH * c.KW;

        out_buf.assign(static_cast<size_t>(od[0].numel()), T{});
        out_v = test::make_channel_first(out_desc, out_buf.data());

        // Query, allocate, pack — once, outside every timer.
        TensorView q;
        const TensorView wi[] = {w_v};
        TensorView wo[] = {q};
        bprepack_into(attrs, wi, wo);
        q = wo[0];
        blob.assign(static_cast<size_t>(q.storage_bytes() / sizeof(T)), T{});
        p_v = TensorView(q.shape_span(), q.data_type(), blob.data(), q.pitch(),
                         q.layout(), q.quant_params());
        const TensorView wi2[] = {w_v};
        TensorView wo2[] = {p_v};
        bprepack_into(attrs, wi2, wo2);
        has_packed = q.rank() == 2;
    }

    void run_raw(const ComputeContext& ctx) {
        const TensorView ins[] = {in_v, w_v, b_v};
        bconv_run(attrs, out_v, ins, ctx);
    }
    /// A narrow 3x3..7x7 filter has no packed form by design — the direct route
    /// convolves the raw filter — so the caller must not read a packed timing.
    bool has_packed = false;

    void run_packed(const ComputeContext& ctx) {
        const TensorView ins[] = {in_v, p_v, b_v};
        bconv_run(attrs, out_v, ins, ctx);
    }

    Shape s;
    int64_t icg = 1, OH = 0, OW = 0;
    double work = 0.0;
    Conv2DAttributes attrs{};
    std::vector<T> in_buf, w_raw, bias, blob, out_buf;
    TensorView in_v, w_v, b_v, p_v, out_v;
    TensorDesc out_desc{};
};

/// Same buffers as AbI8: the s8 blob is the weight panels plus the per-channel
/// sums the epilogue compensates with.
struct AbPackedI8 : AbI8 {
    explicit AbPackedI8(const Shape& c, bool folded = false, bool i32_bias = false)
        : AbI8(c, folded, i32_bias) {
        Conv2DAttributes pattrs{};
        pattrs.kernel_size = {c.KH, c.KW};
        pattrs.stride = {c.SH, c.SW};
        pattrs.padding = {c.PH, c.PW};
        pattrs.groups = c.groups;
        pattrs.algorithm = ConvAlgorithm::ImplicitGemm;
        if (folded_) {
            pattrs.output_dtype = attrs.output_dtype;
            pattrs.epilogue = attrs.epilogue;
        }
        p_attrs = pattrs;

        in  = &in_nhwc;
        w   = &w_nhwc;
        out = &out_nhwc;

        TensorView q;
        const TensorView wi[] = {*w};
        TensorView wo[] = {q};
        bprepack_into(p_attrs, wi, wo);
        q = wo[0];
        p_blob.assign(static_cast<size_t>(q.storage_bytes()), int8_t{});
        p_v = TensorView(q.shape_span(), q.data_type(), p_blob.data(), q.pitch(),
                         q.layout(), q.quant_params());
        const TensorView wi2[] = {*w};
        TensorView wo2[] = {p_v};
        bprepack_into(p_attrs, wi2, wo2);
    }

    void run_raw(const ComputeContext& ctx) {
        const TensorView ins[] = {*in, *w, b_v};
        bconv_run(p_attrs, *out, ins, ctx);
    }
    bool has_packed = true;   // the s8 blob has no narrow-filter exception

    void run_packed(const ComputeContext& ctx) {
        const TensorView ins[] = {*in, p_v, b_v};
        bconv_run(p_attrs, *out, ins, ctx);
    }

    Conv2DAttributes p_attrs{};
    TensorView *in = nullptr, *w = nullptr, *out = nullptr;
    std::vector<int8_t> p_blob;
    TensorView p_v;
};

/// One table: every layer at every thread count, raw filter vs prepacked.
template <class Layer>
void run_filter_table(const char* title,
                      const std::vector<Shape>& shapes = sweep()) {
    const int iters = 10, rounds = 3;
    std::printf("\n== %s ==\n", title);
    for (int nt : bench_threads()) {
        std::printf("  %d thread%s\n", nt, nt == 1 ? "" : "s");
        std::printf("    %-34s %8s %8s | %8s %8s | %s | %s\n",
                    "layer", "raw ms", "GFLOPS", "packed ms", "GFLOPS",
                    "packed time", "verdict");
        int wins = 0, losses = 0, ties = 0;
        double tot_raw = 0.0, tot_packed = 0.0;
        for (const auto& c : shapes) {
            if (c.dw) { continue; }   // a depthwise layer is a different operator
            Layer l(c);
            // No packed form: the caller keeps the raw filter, so both columns
            // are the raw time.
            const bool pk = l.has_packed;
            const AbResult r = measure_ab(nt,
                [&](const ComputeContext& x) { l.run_raw(x); },
                [&](const ComputeContext& x) { pk ? l.run_packed(x) : l.run_raw(x); },
                iters, rounds);
            if (!pk) {
                std::printf("    %-34s %8.3f %8.1f | %8s %8s | %8s | %s\n", c.name,
                            r.a_ms, l.work / r.a_ms / 1e6, "= raw", "= raw", "-",
                            "no packed form");
                tot_raw += r.a_ms;
                tot_packed += r.a_ms;
                ++ties;
                continue;
            }
            const double ratio = r.b_ms / r.a_ms;
            const bool real = std::abs(r.a_ms - r.b_ms) / r.a_ms * 100.0 > r.null_pct;
            const char* verdict = !real ? "tie (noise)"
                                : (ratio < 1.0 ? "packed wins" : "RAW WINS");
            if (!real) { ++ties; } else if (ratio < 1.0) { ++wins; } else { ++losses; }
            tot_raw += r.a_ms;
            tot_packed += r.b_ms;
            std::printf("    %-34s %8.3f %8.1f | %8.3f %8.1f | %8.2fx | %s\n",
                        c.name, r.a_ms, l.work / r.a_ms / 1e6,
                        r.b_ms, l.work / r.b_ms / 1e6, ratio, verdict);
        }
        std::printf("    %-34s %8.3f %8s | %8.3f %8s | %8.2fx | "
                    "%d win, %d lose, %d tie\n",
                    "sum of the layers", tot_raw, "", tot_packed, "",
                    tot_packed / tot_raw, wins, losses, ties);
    }
}

// ============================================================
// The layer list as a graph: every conv cold
// ============================================================

const std::vector<Shape>& mobile_graph() {
    static const std::vector<Shape> s = {
        {"stem   3x3 s2 224   3->32",    1,    3, 224, 224,   32, 3, 3, 2, 2, 1, 1},
        {"proj   @112      32->16",       1,   32, 112, 112,   16, 1, 1},
        {"expand @112      16->96",       1,   16, 112, 112,   96, 1, 1},
        {"proj   @56       96->24",       1,   96,  56,  56,   24, 1, 1},
        {"expand @56       24->144",      1,   24,  56,  56,  144, 1, 1},
        {"proj   @56      144->24",       1,  144,  56,  56,   24, 1, 1},
        {"expand @56       24->144",      1,   24,  56,  56,  144, 1, 1},
        {"proj   @28      144->32",       1,  144,  28,  28,   32, 1, 1},
        {"expand @28       32->192",      1,   32,  28,  28,  192, 1, 1},
        {"proj   @28      192->32",       1,  192,  28,  28,   32, 1, 1},
        {"expand @28       32->192",      1,   32,  28,  28,  192, 1, 1},
        {"proj   @28      192->32",       1,  192,  28,  28,   32, 1, 1},
        {"expand @28       32->192",      1,   32,  28,  28,  192, 1, 1},
        {"proj   @14      192->64",       1,  192,  14,  14,   64, 1, 1},
        {"expand @14       64->384",      1,   64,  14,  14,  384, 1, 1},
        {"proj   @14      384->64",       1,  384,  14,  14,   64, 1, 1},
        {"expand @14       64->384",      1,   64,  14,  14,  384, 1, 1},
        {"proj   @14      384->64",       1,  384,  14,  14,   64, 1, 1},
        {"expand @14       64->384",      1,   64,  14,  14,  384, 1, 1},
        {"proj   @14      384->64",       1,  384,  14,  14,   64, 1, 1},
        {"expand @14       64->384",      1,   64,  14,  14,  384, 1, 1},
        {"proj   @14      384->96",       1,  384,  14,  14,   96, 1, 1},
        {"expand @14       96->576",      1,   96,  14,  14,  576, 1, 1},
        {"proj   @14      576->96",       1,  576,  14,  14,   96, 1, 1},
        {"expand @14       96->576",      1,   96,  14,  14,  576, 1, 1},
        {"proj   @14      576->96",       1,  576,  14,  14,   96, 1, 1},
        {"expand @14       96->576",      1,   96,  14,  14,  576, 1, 1},
        {"proj   @7       576->160",      1,  576,   7,   7,  160, 1, 1},
        {"expand @7       160->960",      1,  160,   7,   7,  960, 1, 1},
        {"proj   @7       960->160",      1,  960,   7,   7,  160, 1, 1},
        {"expand @7       160->960",      1,  160,   7,   7,  960, 1, 1},
        {"proj   @7       960->160",      1,  960,   7,   7,  160, 1, 1},
        {"expand @7       160->960",      1,  160,   7,   7,  960, 1, 1},
        {"proj   @7       960->320",      1,  960,   7,   7,  320, 1, 1},
        {"head   @7       320->1280",     1,  320,   7,   7, 1280, 1, 1},
    };
    return s;
}

}  // namespace

/// MobileNetV2's convs in graph order; rows and the total are medians over @c passes.
NNOPS_BENCH(conv2d_mobile_graph) {
    const int passes = 5;
    std::printf("\n== f32: MobileNetV2's convs as a graph (cold) ==\n");
    for (int nt : bench_threads()) {
        std::printf("  %d thread%s\n", nt, nt == 1 ? "" : "s");
        std::vector<std::unique_ptr<AbFp<float>>> ops;
        for (const auto& c : mobile_graph()) {
            ops.push_back(std::make_unique<AbFp<float>>(c));
        }
        BenchPool pool(nt);
        ComputeContext ctx = nnops::test::bench_context();
        ctx.cpu = pool.cpu;
        const ComputeContext& use_ctx = (nt > 1) ? ctx : nnops::test::bench_context();

        for (auto& op : ops) { op->run_nhwc(use_ctx); }   // warm-up

        std::vector<std::vector<double>> row(ops.size());
        std::vector<double> pass_ms;
        for (int pass = 0; pass < passes; ++pass) {
            double sum = 0.0;
            for (size_t i = 0; i < ops.size(); ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                ops[i]->run_nhwc(use_ctx);
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0).count();
                row[i].push_back(ms);
                sum += ms;
            }
            pass_ms.push_back(sum);
        }
        for (auto& r : row) { std::sort(r.begin(), r.end()); }
        std::sort(pass_ms.begin(), pass_ms.end());

        std::printf("    %-24s %8s %8s\n", "layer", "ms", "GFLOPS");
        double sum = 0.0;
        for (size_t i = 0; i < ops.size(); ++i) {
            const double ms = row[i][row[i].size() / 2];
            sum += ms;
            std::printf("    %-24s %8.3f %8.1f\n", ops[i]->s.name, ms,
                        ops[i]->work / ms / 1e6);
        }
        std::printf("    %-24s %8.3f\n", "sum of the rows", sum);
        std::printf("    %-24s %8.3f ms per pass (median of %d)\n",
                    "the graph", pass_ms[pass_ms.size() / 2], passes);
    }
}

NNOPS_BENCH(conv2d_wino_order_ab_f32) {
    run_wino_order_ab<float>("f32: Winograd, F(2,3) vs F(4,3)");
}

NNOPS_BENCH(conv2d_wino_order_ab_f16) {
    run_wino_order_ab<half>("f16: Winograd, F(2,3) vs F(4,3)");
}

NNOPS_BENCH(conv2d_wino_vs_implicit_f32) {
    run_wino_table<float>(
        "f32: implicit GEMM (HWIO) vs Winograd (U panels)");
}

NNOPS_BENCH(conv2d_wino_vs_implicit_f16) {
    run_wino_table<half>(
        "f16: implicit GEMM (HWIO) vs Winograd (U panels)");
}

NNOPS_BENCH(conv2d_wino_dq_vs_implicit_f32) {
    run_wino_dq_table<float>(
        "f32 act: int8 implicit GEMM vs Winograd, dynamic s8 activation");
}

NNOPS_BENCH(conv2d_wino_dq_vs_implicit_f16) {
    run_wino_dq_table<half>(
        "f16 act: int8 implicit GEMM vs Winograd, dynamic s8 activation");
}

NNOPS_BENCH(conv2d_wino_dq_vs_fp_f32) {
    run_wino_dq_vs_fp_table<float>(
        "f32: fp Winograd vs Winograd with s8 weights + dynamic activation (F(2,3))");
}

NNOPS_BENCH(conv2d_wino_dq_vs_fp_f16) {
    run_wino_dq_vs_fp_table<half>(
        "f16: fp Winograd vs Winograd with s8 weights + dynamic activation (F(2,3))");
}

NNOPS_BENCH(conv2d_filter_prepacked_f32) {
    run_filter_table<AbPacked<float>>(
        "f32: the raw HWIO filter vs the same filter through prepackWeights");
}

NNOPS_BENCH(conv2d_mobilenetv2_shapes_f32) {
    run_filter_table<AbPacked<float>>(
        "f32: MobileNetV2's layer shapes, the raw HWIO filter vs prepacked",
        mobilenetv2_shapes());
}

NNOPS_BENCH(conv2d_mobilenetv2_shapes_f16) {
    run_filter_table<AbPacked<half>>(
        "f16: MobileNetV2's layer shapes, the raw HWIO filter vs prepacked",
        mobilenetv2_shapes());
}

NNOPS_BENCH(conv2d_filter_prepacked_f16) {
    run_filter_table<AbPacked<half>>(
        "f16: the raw HWIO filter vs the same filter through prepackWeights");
}

NNOPS_BENCH(conv2d_filter_prepacked_int8) {
    run_filter_table<AbPackedI8>(
        "int8: the raw s8 HWIO filter vs the same filter through prepackWeights");
}

NNOPS_BENCH(conv2d_i8_layer1_probe) {
    // One shape in a loop, so it can be compared like-for-like against
    // matmul_i8_layer1 (same M/N/K): the two GOPS say where the conv's gather
    // and epilogue take what the kernel does not.
    const Shape c{"conv 3x3 s1 56x56 64->64", 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1};
    AbPackedI8 l(c);
    const ComputeContext ctx = nnops::test::bench_context();
    for (int i = 0; i < 5; ++i) {
        l.run_packed(ctx);
    }
    constexpr int iters = 100;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        l.run_packed(ctx);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    std::printf("  conv i8 layer1: %.3f ms  %.1f GOPS\n", ms, l.work / ms / 1e6);
}

NNOPS_BENCH(conv2d_i8_deeplab_shapes) {
    // DeepLabV3's own conv geometries (75x100 planes), one row per distinct
    // shape, as a quantized graph runs them: u8 destination on the folded Q2
    // grid with the round trip in the store, and the int32 bias the
    // QuantOutputFusion pass hands the conv. Lines up row by row with
    // onnxruntime's per-node profile of the same model.
    const std::vector<Shape> shapes = {
        {"aspp 1x1 75x100 2048->256", 1, 2048, 75, 100, 256, 1, 1},
        {"aspp 3x3 75x100 2048->256", 1, 2048, 75, 100, 256, 3, 3, 1, 1, 1, 1},
        {"l4c2 3x3 75x100 512->512",  1,  512, 75, 100, 512, 3, 3, 1, 1, 1, 1},
        {"l4c1 1x1 75x100 2048->512", 1, 2048, 75, 100, 512, 1, 1},
        {"l4ds 1x1 75x100 1024->2048", 1, 1024, 75, 100, 2048, 1, 1, 2, 2},
        {"l4c3 1x1 75x100  512->2048", 1,  512, 75, 100, 2048, 1, 1},
        {"proj 1x1 75x100 1280->256", 1, 1280, 75, 100, 256, 1, 1},
        {"l3c2 3x3 75x100  256->256",  1,  256, 75, 100, 256, 3, 3, 1, 1, 1, 1},
        {"l4c2 3x3 75x100 1024->1024", 1, 1024, 75, 100, 1024, 3, 3, 1, 1, 1, 1},
    };
    const ComputeContext ctx = nnops::test::bench_context();
    std::printf("    %-30s %9s %8s\n", "layer", "ms", "GOPS");
    for (const auto& c : shapes) {
        AbPackedI8 l(c, /*folded=*/true, /*i32_bias=*/true);
        for (int i = 0; i < 3; ++i) {
            l.run_packed(ctx);
        }
        constexpr int iters = 10;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            l.run_packed(ctx);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        std::printf("    %-30s %9.3f %8.1f\n", c.name, ms, l.work / ms / 1e6);
    }
}

NNOPS_BENCH(conv2d_i8_pointwise_model_shapes) {
    // The 1x1 geometries the detection graphs call (YOLOv8n's C2f and head
    // planes), run as a quantized graph does: u8 in and u8 out on the folded
    // Q2 grid, with the int32 bias the QuantOutputFusion pass hands the conv.
    // These are the shapes the pointwise route's whole-row tile was sized
    // against; the 3x3 rows are the multi-tap reference points beside them.
    const std::vector<Shape> shapes = {
        {"pw 160x160  32->32", 1,  32, 160, 160,  32, 1, 1},
        {"pw 160x160  48->32", 1,  48, 160, 160,  32, 1, 1},
        {"pw 160x160  32->16", 1,  32, 160, 160,  16, 1, 1},
        {"pw  80x80   64->64", 1,  64,  80,  80,  64, 1, 1},
        {"pw  80x80  128->64", 1, 128,  80,  80,  64, 1, 1},
        {"pw  40x40  128->32", 1, 128,  40,  40,  32, 1, 1},
        {"pw  40x40   96->16", 1,  96,  40,  40,  16, 1, 1},
        {"k3  80x80   64->64", 1,  64,  80,  80,  64, 3, 3, 1, 1, 1, 1},
        {"k3 160x160  32->32", 1,  32, 160, 160,  32, 3, 3, 1, 1, 1, 1},
    };
    const ComputeContext ctx = nnops::test::bench_context();
    std::printf("    %-30s %9s %8s\n", "layer", "ms", "GOPS");
    for (const auto& c : shapes) {
        AbPackedI8 l(c, /*folded=*/true, /*i32_bias=*/true);
        for (int i = 0; i < 3; ++i) {
            l.run_packed(ctx);
        }
        constexpr int iters = 10;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            l.run_packed(ctx);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        std::printf("    %-30s %9.3f %8.1f\n", c.name, ms, l.work / ms / 1e6);
    }
}

NNOPS_BENCH(conv2d_i8_layer1_folded_probe) {
    // The QDQ-folded twin: u8 destination, the quantize/dequantize round trip
    // and the clip in the epilogue — what a quantized model actually runs.
    const Shape c{"conv 3x3 s1 56x56 64->64", 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1};
    AbPackedI8 l(c, /*folded=*/true);
    const ComputeContext ctx = nnops::test::bench_context();
    for (int i = 0; i < 5; ++i) {
        l.run_packed(ctx);
    }
    constexpr int iters = 100;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        l.run_packed(ctx);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    std::printf("  conv i8 layer1 folded: %.3f ms  %.1f GOPS\n", ms, l.work / ms / 1e6);
}

// ============================================================
// One call, warm vs after a cache scrub
// ============================================================

// The head 1x1 is 0.27 ms in the loop above and 0.37 ms in MobileNetV2's graph.
// This runs the *same* call with and without a scrub in between, which is the
// only thing the graph does differently: it streams the network's other layers
// through the cache between two uses of this filter. The sweep is the point --
// a scrub that only reaches L2 proves nothing, and the answer to "is the
// in-graph loss a cache effect?" is the scrub size at which the curve moves.
NNOPS_BENCH(conv2d_head_cache_probe) {
    const Shape c{"head 1x1 7x7 320->1280", 1, 320, 7, 7, 1280, 1, 1};
    AbPacked<float> l(c);
    const ComputeContext ctx = nnops::test::bench_context();
    const int iters = 24, rounds = 5;

    // A scrub of size S leaves the filter wherever it fits: below the 2 MB L2
    // nothing spills, between L2 and the 24 MB L3 it survives there, past L3 it
    // comes from DRAM. The curve says which level the graph loses.
    std::vector<char> scrub(std::size_t{32} << 20, char{1});
    const std::size_t mb = std::size_t{1} << 20;

    // Random line order, reads only. A sequential sweep is not enough on this
    // CPU: its streaming policy keeps a long linear read in a slice of the
    // cache, so a 64 MB sweep leaves a 5 MB filter resident and the probe
    // reports bandwidth the machine does not have. Writing instead would leave
    // tens of MB of dirty lines writing back through the timed call, which
    // steals the very bandwidth being measured.
    std::vector<std::size_t> lines(scrub.size() / 64);
    for (std::size_t i = 0; i < lines.size(); ++i) { lines[i] = i * 64; }
    {
        std::mt19937 g(12345);
        std::shuffle(lines.begin(), lines.end(), g);
    }
    static volatile double scrub_sink = 0.0;
    const auto scrub_to = [&](std::size_t bytes) {
        const std::size_t n = std::min(lines.size(), bytes / 64);
        const char* p = scrub.data();
        double acc = 0.0;
        for (std::size_t i = 0; i < n; ++i) { acc += p[lines[i]]; }
        scrub_sink = acc;
    };

    const auto one = [&] {
        const auto t0 = std::chrono::high_resolution_clock::now();
        l.run_packed(ctx);
        const auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    const auto sweep = [&](std::size_t bytes) {
        std::vector<double> v;
        for (int r = 0; r < rounds; ++r) {
            double best = 1e9;
            for (int i = 0; i < iters; ++i) {
                if (bytes != 0) { scrub_to(bytes); }
                best = std::min(best, one());
            }
            v.push_back(best);
        }
        return median_of(v);
    };

    l.run_packed(ctx);
    l.run_packed(ctx);
    std::printf("\n== head 1x1 7x7 320->1280: warm vs a cache scrub, 1 thread ==\n");
    std::printf("    %-10s %8s %9s\n", "scrub", "ms", "GFLOPS");
    for (const std::size_t s : {std::size_t{0}, mb, 2 * mb, 4 * mb, 8 * mb,
                                 16 * mb, 32 * mb}) {
        const double ms = sweep(s);
        char label[32];
        if (s == 0) { std::snprintf(label, sizeof label, "none"); }
        else { std::snprintf(label, sizeof label, "%zu MB", s / mb); }
        std::printf("    %-10s %8.3f %9.1f\n", label, ms, l.work / ms / 1e6);
    }
}
