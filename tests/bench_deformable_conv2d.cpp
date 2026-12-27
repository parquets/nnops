/// @file bench_deformable_conv2d.cpp
/// @brief CPU DeformableConv2D throughput in GFLOPS across typical DCNv2
///        shapes (3x3, stride 1/2, 64..512 channels), with the plain Conv2D
///        of the same geometry as a reference arm.
///
/// GFLOPS counts the convolution MACs only: 2 * N*OH*OW*OC*(IC/G)*KH*KW,
/// matching the Conv2D reference (the bilinear sampling work is not counted).

#include "nnops/ops/deformable_conv2d.hpp"
#include "nnops/ops/conv2d.hpp"
#include "common/bench_harness.hpp"
#include "common/cpu_pool.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

using namespace nnops;

namespace {

using nnops::test::BenchPool;
using nnops::test::bench_context;
using nnops::test::bench_threads;
using nnops::test::check_ok;
using nnops::test::median_of;
using nnops::test::time_ms;

std::vector<float> rand_f32(int64_t n, uint32_t seed)
{
    std::vector<float> v(static_cast<size_t>(n));
    uint32_t s = seed;
    for (int64_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[static_cast<size_t>(i)] = (static_cast<float>(s >> 9) * (1.0f / 8388608.0f)) - 1.0f;
    }
    return v;
}

struct Shape {
    const char* name;
    int64_t IH, IW, IC, OC;
    int64_t stride;
    int64_t groups;
    int64_t offset_groups;
    bool mask;
};

}  // namespace

NNOPS_BENCH(deformable_conv2d) {
    const std::vector<int> threads = bench_threads({1, 4});
    const Shape shapes[] = {
        {"3x3 64->64   56x56 s1", 56, 56, 64, 64, 1, 1, 1, true},
        {"3x3 128->128 56x56 s2", 56, 56, 128, 128, 2, 1, 1, true},
        {"3x3 256->256 28x28 s1", 28, 28, 256, 256, 1, 1, 1, true},
        {"3x3 512->512 14x14 s1", 14, 14, 512, 512, 1, 1, 1, true},
    };
    for (const Shape& sh : shapes) {
        const int64_t N = 1, KH = 3, KW = 3, pad = 1;
        const int64_t G = sh.groups, OG = sh.offset_groups;
        const int64_t karea = KH * KW;
        const int64_t OH = (sh.IH + 2 * pad - 3) / sh.stride + 1;
        const int64_t OW = (sh.IW + 2 * pad - 3) / sh.stride + 1;

        std::vector<float> x = rand_f32(N * sh.IH * sh.IW * sh.IC, 1);
        std::vector<float> w =
            rand_f32(KH * KW * (sh.IC / G) * sh.OC, 2);
        std::vector<float> off = rand_f32(N * OH * OW * 2 * OG * karea, 3);
        std::vector<float> bias = rand_f32(sh.OC, 4);
        std::vector<float> mask =
            sh.mask ? rand_f32(N * OH * OW * OG * karea, 5) : std::vector<float>{};
        std::vector<float> out(static_cast<size_t>(N * OH * OW * sh.OC), 0.0f);

        const int64_t xshape[] = {N, sh.IH, sh.IW, sh.IC};
        const int64_t wshape[] = {KH, KW, sh.IC / G, sh.OC};
        const int64_t oshape[] = {N, OH, OW, 2 * OG * karea};
        const int64_t mshape[] = {N, OH, OW, OG * karea};
        const int64_t bshape[] = {sh.OC};
        const int64_t yshape[] = {N, OH, OW, sh.OC};

        DeformableConv2DAttributes attrs;
        attrs.kernel_size = {KH, KW};
        attrs.padding = {pad, pad};
        attrs.stride = {sh.stride, sh.stride};
        attrs.groups = G;
        attrs.offset_groups = OG;

        TensorDesc wd;
        wd.rank = 4;
        wd.dims = {KH, KW, sh.IC / G, sh.OC};
        wd.layout = TensorLayout::HWIO;
        wd.dtype = DataType::f32;
        TensorDesc pd;
        check_ok(deformable_conv2d_prepack_weight_desc(attrs, TensorView(wshape, DataType::f32,
                                                                        w.data(),
                                                                        TensorLayout::HWIO),
                                                       ComputeContext{}, pd),
                 "prepack desc");
        const std::vector<int64_t> pshape(pd.dims.begin(), pd.dims.begin() + pd.rank);
        std::vector<float> blob(static_cast<size_t>(pd.numel()), 0.0f);
        TensorView packed(pshape, DataType::f32, blob.data(),
                          pd.row_stride_elems * static_cast<int64_t>(sizeof(float)),
                          pd.layout);
        check_ok(deformable_conv2d_prepack_weight(
                     attrs,
                     TensorView(wshape, DataType::f32, w.data(), TensorLayout::HWIO), packed,
                     ComputeContext{}),
                 "prepack fill");

        // Plain Conv2D reference with the same shapes.
        std::vector<float> conv_out(out.size(), 0.0f);
        Conv2DAttributes cattrs;
        cattrs.kernel_size = {KH, KW};
        cattrs.padding = {pad, pad};
        cattrs.stride = {sh.stride, sh.stride};
        cattrs.groups = G;

        const double flops = 2.0 * static_cast<double>(N * OH * OW * sh.OC * (sh.IC / G) *
                                                       karea);

        for (int nt : threads) {
            BenchPool pool(nt);
            ComputeContext ctx = bench_context();
            ctx.cpu = pool.cpu;

            auto geom = [&](int arm) {
                TensorView xv(xshape, DataType::f32, x.data(), TensorLayout::NHWC);
                TensorView ov(oshape, DataType::f32, off.data(), TensorLayout::NHWC);
                TensorView bv(bshape, DataType::f32, bias.data(), TensorLayout::Dense);
                TensorView mv = sh.mask
                                    ? TensorView(mshape, DataType::f32, mask.data(),
                                                 TensorLayout::NHWC)
                                    : TensorView{};
                TensorView yv(yshape, DataType::f32, out.data(), TensorLayout::NHWC);
                TensorView wv = arm == 0
                                    ? TensorView(wshape, DataType::f32, w.data(),
                                                 TensorLayout::HWIO)
                                    : packed;
                return std::array<TensorView, 6>{xv, wv, ov, bv, mv, yv};
            };

            auto time_arm = [&](int arm, int iters) {
                std::vector<double> ts;
                // warm-up
                {
                    auto a = geom(arm);
                    check_ok(deformable_conv2d(attrs, a[5], a[0], a[1], a[2], a[3], a[4], ctx),
                             "dcn warmup");
                }
                for (int r = 0; r < 3; ++r) {
                    ts.push_back(time_ms(
                        [&] {
                            auto a = geom(arm);
                            check_ok(deformable_conv2d(attrs, a[5], a[0], a[1], a[2], a[3],
                                                       a[4], ctx),
                                     "dcn");
                        },
                        iters));
                }
                return median_of(ts);
            };

            const int iters = sh.IC <= 128 ? 5 : 3;
            const double raw_ms = time_arm(0, iters);
            const double pk_ms = time_arm(1, iters);
            std::printf("  %-26s %2dT raw %8.3f ms %7.1f GF/s  prepacked %8.3f ms %7.1f GF/s\n",
                        sh.name, nt, raw_ms, flops / (raw_ms * 1.0e6), pk_ms,
                        flops / (pk_ms * 1.0e6));

            // Conv2D reference
            {
                TensorView xv(xshape, DataType::f32, x.data(), TensorLayout::NHWC);
                TensorView wv(wshape, DataType::f32, w.data(), TensorLayout::HWIO);
                TensorView bv(bshape, DataType::f32, bias.data(), TensorLayout::Dense);
                TensorView yv(yshape, DataType::f32, conv_out.data(), TensorLayout::NHWC);
                std::vector<double> ts;
                check_ok(conv2d(cattrs, yv, xv, wv, bv, ctx), "conv2d warmup");
                for (int r = 0; r < 3; ++r) {
                    ts.push_back(time_ms(
                        [&] { check_ok(conv2d(cattrs, yv, xv, wv, bv, ctx), "conv2d"); },
                        iters));
                }
                const double cms = median_of(ts);
                std::printf("  %-26s %2dT conv2d ref %8.3f ms %7.1f GF/s\n", sh.name, nt,
                            cms, flops / (cms * 1.0e6));
            }
        }
    }
}
