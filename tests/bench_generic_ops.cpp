/// @file bench_generic_ops.cpp
/// @brief Rows for the ops that share the portable SIMD / pool paths: compare,
///        where (f32/f16), topk/argmax, the vectorized floor/round/trunc/sign
///        unary types and shrink/threshold activations, non-spatial BatchNorm,
///        non-compact Flatten, NonMaxSuppression and audio resample.
///
/// `NNOPS_BENCH_THREADS=1,4` pins the ladder; unset runs 1 and 4 threads.

#include "nnops/ops/activation.hpp"
#include "nnops/ops/argminmax.hpp"
#include "nnops/ops/audio_preprocess.hpp"
#include "nnops/ops/compare.hpp"
#include "nnops/ops/flatten.hpp"
#include "nnops/ops/non_max_suppression.hpp"
#include "nnops/ops/norm.hpp"
#include "nnops/ops/topk.hpp"
#include "nnops/ops/unary.hpp"
#include "nnops/ops/where.hpp"
#include "common/bench_harness.hpp"
#include "common/cpu_pool.hpp"
#include "common/test_helpers.hpp"

#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

using namespace nnops;

namespace {

using nnops::test::BenchPool;
using nnops::test::bench_thread_pin;
using nnops::test::median_of;
using nnops::test::time_ms;

struct Row {
    const char* name;
    int64_t bytes;
    int iters;
};

template <class Fn>
void arm(const Row& row, int nt, Fn&& run)
{
    BenchPool pool(nt);
    ComputeContext ctx = nnops::test::bench_context();
    ctx.cpu = pool.cpu;
    const ComputeContext& use_ctx = (nt > 1) ? ctx : nnops::test::bench_context();

    std::vector<double> times;
    for (int round = 0; round < 3; ++round) {
        times.push_back(time_ms([&] { run(use_ctx); }, row.iters));
    }
    const double ms = median_of(times);
    const double gbs = static_cast<double>(row.bytes) / (ms * 1.0e6);
    std::printf("  %-36s %2dT %8.3f ms %7.1f GB/s\n", row.name, nt, ms, gbs);
}

template <class Fn>
void row_all_arms(const Row& row, const std::vector<int>& threads, Fn&& run)
{
    for (int nt : threads) { arm(row, nt, run); }
}

std::vector<float> random_f32(int64_t n, uint32_t seed)
{
    std::vector<float> v(static_cast<size_t>(n));
    uint32_t s = seed;
    for (int64_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[static_cast<size_t>(i)] = (static_cast<float>(s >> 9) * (1.0f / 8388608.0f)) - 1.0f;
    }
    return v;
}

} // namespace

NNOPS_BENCH(compare_where) {
    std::printf("--- compare / where (8-lane SIMD body) ---\n");
    const std::vector<int> one = bench_thread_pin({1});
    constexpr int64_t N = int64_t{1} << 20;
    {
        std::vector<float> a = random_f32(N, 41), b = random_f32(N, 42);
        std::vector<uint8_t> o(static_cast<size_t>(N));
        const int64_t sh[] = {N};
        TensorView av(sh, DataType::f32, a.data());
        TensorView bv(sh, DataType::f32, b.data());
        TensorView ov(sh, DataType::u8, o.data());
        CompareAttributes attrs;
        attrs.type = CompareType::Greater;
        const Row row{"compare gt f32 [1M]", N * 9, 20};
        row_all_arms(row, one, [&](const ComputeContext& ctx) { compare(attrs, ov, av, bv, ctx); });
    }
    {
        std::vector<float> af = random_f32(N, 43), bf = random_f32(N, 44);
        auto a = test::f32_to_f16(af), b = test::f32_to_f16(bf);
        std::vector<uint8_t> o(static_cast<size_t>(N));
        const int64_t sh[] = {N};
        TensorView av(sh, DataType::f16, a.data());
        TensorView bv(sh, DataType::f16, b.data());
        TensorView ov(sh, DataType::u8, o.data());
        CompareAttributes attrs;
        attrs.type = CompareType::LessOrEqual;
        const Row row{"compare le f16 [1M]", N * 5, 20};
        row_all_arms(row, one, [&](const ComputeContext& ctx) { compare(attrs, ov, av, bv, ctx); });
    }
    {
        constexpr int64_t M = 2048, Nn = 4096;
        std::vector<float> x = random_f32(M * Nn, 45), y = random_f32(M * Nn, 46);
        std::vector<float> o(static_cast<size_t>(M * Nn));
        std::vector<uint8_t> mask(static_cast<size_t>(Nn));
        for (int64_t i = 0; i < Nn; ++i) mask[static_cast<size_t>(i)] = static_cast<uint8_t>(i & 1);
        const int64_t msh[] = {1, 1, Nn};
        const int64_t ash[] = {M, Nn};
        TensorView vm(msh, DataType::u8, mask.data());
        TensorView vx(ash, DataType::f32, x.data());
        TensorView vy(ash, DataType::f32, y.data());
        TensorView vo(ash, DataType::f32, o.data());
        const Row row{"where f32 [2048,4096] mask[4096]", M * Nn * 13, 10};
        row_all_arms(row, one, [&](const ComputeContext& ctx) {
            where(WhereAttributes{}, vo, vm, vx, vy, ctx);
        });
    }
    {
        constexpr int64_t M = 2048, Nn = 4096;
        auto x = test::f32_to_f16(random_f32(M * Nn, 47));
        auto y = test::f32_to_f16(random_f32(M * Nn, 48));
        std::vector<nnops::backend::cpu::half> o(static_cast<size_t>(M * Nn));
        std::vector<uint8_t> mask(static_cast<size_t>(Nn));
        for (int64_t i = 0; i < Nn; ++i) mask[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 3 == 0);
        const int64_t msh[] = {1, 1, Nn};
        const int64_t ash[] = {M, Nn};
        TensorView vm(msh, DataType::u8, mask.data());
        TensorView vx(ash, DataType::f16, x.data());
        TensorView vy(ash, DataType::f16, y.data());
        TensorView vo(ash, DataType::f16, o.data());
        const Row row{"where f16 [2048,4096] mask[4096]", M * Nn * 7, 10};
        row_all_arms(row, one, [&](const ComputeContext& ctx) {
            where(WhereAttributes{}, vo, vm, vx, vy, ctx);
        });
    }
}

NNOPS_BENCH(topk_argmax) {
    std::printf("--- topk / argmax (mask filter) ---\n");
    const std::vector<int> one = bench_thread_pin({1});
    constexpr int64_t V = 151936, K = 64;
    {
        std::vector<float> a = random_f32(V, 51);
        std::vector<float> ov_data(static_cast<size_t>(K));
        std::vector<int64_t> oi(static_cast<size_t>(K));
        const int64_t ash[] = {1, V}, osh[] = {1, K};
        TensorView va(ash, DataType::f32, a.data());
        TensorView vov(osh, DataType::f32, ov_data.data());
        TensorView voi(osh, DataType::s64, oi.data());
        TopKAttributes attrs;
        attrs.type = TopKType::Max;
        attrs.axis = -1;
        attrs.k = K;
        attrs.sorted = true;
        const Row row{"topk 64 of 151936 f32", V * 4, 20};
        row_all_arms(row, one, [&](const ComputeContext& ctx) { topk(attrs, vov, voi, va, ctx); });
    }
    {
        std::vector<float> a = random_f32(V, 52);
        std::vector<int64_t> oi(1);
        const int64_t ash[] = {1, V}, osh[] = {1};
        TensorView va(ash, DataType::f32, a.data());
        TensorView voi(osh, DataType::s64, oi.data());
        ArgMinMaxAttributes attrs;
        attrs.type = ArgMinMaxType::Max;
        attrs.axis = -1;
        const Row row{"argmax 151936 f32", V * 4, 20};
        row_all_arms(row, one, [&](const ComputeContext& ctx) { argmax(attrs, voi, va, ctx); });
    }
    {
        auto ah = test::f32_to_f16(random_f32(V, 53));
        std::vector<int64_t> oi(1);
        const int64_t ash[] = {1, V}, osh[] = {1};
        TensorView va(ash, DataType::f16, ah.data());
        TensorView voi(osh, DataType::s64, oi.data());
        ArgMinMaxAttributes attrs;
        attrs.type = ArgMinMaxType::Max;
        attrs.axis = -1;
        const Row row{"argmax 151936 f16", V * 2, 20};
        row_all_arms(row, one, [&](const ComputeContext& ctx) { argmax(attrs, voi, va, ctx); });
    }
}

NNOPS_BENCH(unary_activation) {
    std::printf("--- unary / activation element-wise [1M] f32 ---\n");
    const std::vector<int> one = bench_thread_pin({1});
    constexpr int64_t N = int64_t{1} << 20;
    std::vector<float> a = random_f32(N, 61);
    std::vector<float> o(static_cast<size_t>(N));
    const int64_t sh[] = {N};
    TensorView va(sh, DataType::f32, a.data());
    TensorView vo(sh, DataType::f32, o.data());
    const TensorView ins[] = {va};
    auto bench_unary = [&](const char* name, UnaryType t) {
        UnaryAttributes attrs;
        attrs.type = t;
        const Row row{name, N * 8, 10};
        row_all_arms(row, one, [&](const ComputeContext& ctx) { unary(attrs, vo, ins[0], ctx); });
    };
    bench_unary("unary floor", UnaryType::Floor);
    bench_unary("unary ceil", UnaryType::Ceil);
    bench_unary("unary trunc", UnaryType::Trunc);
    bench_unary("unary round", UnaryType::Round);
    bench_unary("unary sign", UnaryType::Sign);
    {
        ActivationAttributes attrs;
        attrs.type = ActivationType::Shrink;
        attrs.alpha = 0.5f;
        attrs.beta = 0.5f;
        const Row row{"activation shrink", N * 8, 10};
        row_all_arms(row, one, [&](const ComputeContext& ctx) {
            activation(attrs, vo, ins[0], {}, ctx);
        });
    }
    {
        ActivationAttributes attrs;
        attrs.type = ActivationType::Threshold;
        attrs.alpha = 0.1f;
        const Row row{"activation threshold", N * 8, 10};
        row_all_arms(row, one, [&](const ComputeContext& ctx) {
            activation(attrs, vo, ins[0], {}, ctx);
        });
    }
}

NNOPS_BENCH(threaded_ops) {
    std::printf("--- non-spatial BatchNorm / non-compact Flatten / NMS / audio resample ---\n");
    const std::vector<int> threads = bench_thread_pin({1, 4});

    // BatchNorm non-spatial: per-element scale/bias/mean/var over [2048,4096].
    {
        constexpr int64_t M = 2048, Nn = 4096;
        const int64_t n = M * Nn;
        std::vector<float> x = random_f32(n, 71);
        std::vector<float> sc = random_f32(n, 72), bi = random_f32(n, 73);
        std::vector<float> me = random_f32(n, 74), va = random_f32(n, 75);
        for (float& v : va) v = std::fabs(v) + 0.1f;
        std::vector<float> o(static_cast<size_t>(n));
        const int64_t sh[] = {M, Nn};
        NormAttributes attrs;
        attrs.type = NormType::BatchNorm;
        attrs.spatial = false;
        NormInputs ins;
        ins.input = TensorView(sh, DataType::f32, x.data());
        ins.scale = TensorView(sh, DataType::f32, sc.data());
        ins.bias = TensorView(sh, DataType::f32, bi.data());
        ins.mean = TensorView(sh, DataType::f32, me.data());
        ins.variance = TensorView(sh, DataType::f32, va.data());
        TensorView vo(sh, DataType::f32, o.data());
        const Row row{"batch_norm nonspatial [2048,4096]", n * 6 * 4, 5};
        row_all_arms(row, threads, [&](const ComputeContext& ctx) { norm(attrs, vo, ins, ctx); });
    }

    // Flatten with a pitched (non-compact) input: [4096,512] rows at 520 stride.
    {
        constexpr int64_t R = 4096, K = 512, PAD = 8;
        std::vector<float> x(static_cast<size_t>(R * (K + PAD)));
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = static_cast<float>(static_cast<int>(i % 37) - 18);
        }
        std::vector<float> o(static_cast<size_t>(R * K));
        const int64_t sh[] = {R, K};
        TensorView vx(sh, DataType::f32, x.data(), (K + PAD) * 4);
        TensorView vo(sh, DataType::f32, o.data());
        const Row row{"flatten pitched [4096,512]", R * K * 4 * 2, 10};
        row_all_arms(row, threads, [&](const ComputeContext& ctx) {
            flatten(FlattenAttributes{}, vo, vx, ctx);
        });
    }

    // NMS: [1,8400,4] boxes x [1,80,8400] scores (typical detector output).
    {
        constexpr int64_t N = 8400, C = 80;
        std::vector<float> box(static_cast<size_t>(N * 4));
        uint32_t st = 0x9e3779b9u;
        auto next = [&]() {
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            return static_cast<float>(st & 0xFFFFu) / 65535.0f;
        };
        for (int64_t i = 0; i < N; ++i) {
            const float y1 = next() * 0.7f, x1 = next() * 0.7f;
            box[static_cast<size_t>(i * 4 + 0)] = y1;
            box[static_cast<size_t>(i * 4 + 1)] = x1;
            box[static_cast<size_t>(i * 4 + 2)] = y1 + 0.05f + next() * 0.4f;
            box[static_cast<size_t>(i * 4 + 3)] = x1 + 0.05f + next() * 0.4f;
        }
        std::vector<float> scores(static_cast<size_t>(C * N));
        for (float& s : scores) s = next();
        const int64_t bsh[] = {1, N, 4}, ssh[] = {1, C, N};
        TensorView vb(bsh, DataType::f32, box.data());
        TensorView vs(ssh, DataType::f32, scores.data());
        int64_t max_out = 8;
        float iou = 0.5f, thr = 0.05f;
        const int64_t onesh[] = {1};
        TensorView mo(onesh, DataType::s64, &max_out);
        TensorView io(onesh, DataType::f32, &iou);
        TensorView tshv(onesh, DataType::f32, &thr);
        const int64_t cap = max_out * C;
        std::vector<int64_t> idx(static_cast<size_t>(cap * 3));
        int64_t cnt = 0;
        const int64_t ish[] = {cap, 3};
        TensorView vi(ish, DataType::s64, idx.data());
        TensorView vc(onesh, DataType::s64, &cnt);
        NonMaxSuppressionInputs ins;
        ins.boxes = vb;
        ins.scores = vs;
        ins.max_output_boxes_per_class = mo;
        ins.iou_threshold = io;
        ins.score_threshold = tshv;
        const Row row{"nms [1,8400] x 80 classes", N * 4 * 4 + C * N * 4, 3};
        row_all_arms(row, threads, [&](const ComputeContext& ctx) {
            nnops::test::check_ok(
                non_max_suppression(NonMaxSuppressionAttributes{}, vi, vc, ins, ctx),
                "nms");
        });
    }

    // Audio resample: 30 s stereo s16 48 kHz -> 16 kHz, and mono s16 same rate.
    {
        constexpr int64_t frames = 1440000;
        std::vector<int16_t> pcm(static_cast<size_t>(frames * 2));
        for (int64_t i = 0; i < frames; ++i) {
            const int16_t v = static_cast<int16_t>(
                std::sin(2.0 * 3.141592653589793 * 440.0 * double(i) / 48000.0) * 16000.0);
            pcm[static_cast<size_t>(i * 2 + 0)] = v;
            pcm[static_cast<size_t>(i * 2 + 1)] = static_cast<int16_t>(v / 2);
        }
        std::vector<uint8_t> bytes(pcm.size() * sizeof(int16_t));
        std::memcpy(bytes.data(), pcm.data(), bytes.size());
        const int64_t bsh[] = {static_cast<int64_t>(bytes.size())};
        TensorView vin(bsh, DataType::u8, bytes.data());
        AudioResampleAttributes attrs;
        attrs.format = PcmFormat::s16;
        attrs.frames = frames;
        attrs.channels = 2;
        attrs.sample_rate = 48000;
        attrs.target_sample_rate = 16000;
        TensorDesc desc;
        nnops::test::check_ok(audio_resample_output_desc(attrs, vin.desc(), desc),
                              "resample desc");
        std::vector<float> out(static_cast<size_t>(desc.dims[0]));
        const int64_t osh[] = {desc.dims[0]};
        TensorView vout(osh, DataType::f32, out.data());
        const Row row{"audio_resample 30s stereo 48k->16k", frames * 4 * 2, 5};
        row_all_arms(row, threads, [&](const ComputeContext& ctx) {
            nnops::test::check_ok(audio_resample(attrs, vout, vin, ctx), "resample");
        });

        attrs.channels = 1;
        attrs.sample_rate = 16000;
        attrs.target_sample_rate = 16000;
        attrs.frames = 480000;
        nnops::test::check_ok(audio_resample_output_desc(attrs, vin.desc(), desc),
                              "resample desc mono");
        std::vector<float> out_m(static_cast<size_t>(desc.dims[0]));
        const int64_t oshm[] = {desc.dims[0]};
        TensorView voutm(oshm, DataType::f32, out_m.data());
        const Row row2{"audio_resample 30s mono 16k s16", 480000 * 2 * 2, 5};
        row_all_arms(row2, threads, [&](const ComputeContext& ctx) {
            nnops::test::check_ok(audio_resample(attrs, voutm, vin, ctx), "resample mono");
        });
    }
}
