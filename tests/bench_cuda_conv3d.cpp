/// @file bench_cuda_conv3d.cpp
/// @brief CUDA Conv3D and TransposeConv3D throughput.
///
/// M is the output voxels, N the output channels of one group, K the reduction
/// IC/G·KD·KH·KW — the same product in both directions, which is why they share
/// a kernel. GFLOPS is 2·batch·OC·OD·OH·OW·(IC/G)·KD·KH·KW, the MACs actually
/// performed; a transposed convolution's zero-divisible taps are multiply-free
/// in principle but this kernel's gather still walks them, so its row counts the
/// full K and its number is a floor.
///
/// The layers are the ones a vision transformer's patch embedding runs (a 3-D
/// k3s1p1 over a small channel count, where K is tiny and the tile cannot fill),
/// a video-model 3-D convolution, and the matching upsampling transposes.
///
/// Two sections beyond the layer tables, each an instrument rather than a score.
/// `cuda_conv3d_dense` times a dense GEMM of the identical M, N, K — the shape's
/// ceiling with no gather, through the dense engine's own tile — and
/// `cuda_conv3d_production` runs the tile the picker takes on the video shapes,
/// with batch 8. Timed windows submit eight calls and divide
/// (`cuda_median_ms`'s `inner`) so a sub-millisecond row is not mostly launch
/// jitter.
///
/// Only compiled under NNOPS_HAS_CUDA.

#include "nnops/ops/conv3d.hpp"
#include "nnops/ops/matmul.hpp"
#include "nnops/ops/transpose_conv3d.hpp"
#include "common/bench_harness.hpp"
#include "common/cuda_bench_helper.hpp"
#include "common/cuda_test_helper.hpp"
#include "detail/bench_knobs.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#ifdef NNOPS_HAS_CUDA

using namespace nnops;

namespace {

/// The fixed-arity call in the shape cuda_launch_fn / cpu_run_fn take.
auto matmul_call(const MatMulAttributes& attrs)
{
    return [attrs](TensorView& o, std::span<const TensorView> i,
                   const ComputeContext& c) {
        return matmul(attrs, o, i[0], i[1], i.size() > 2 ? i[2] : TensorView{}, c);
    };
}

}  // namespace
using namespace nnops::test;

namespace {

struct C3Bench {
    int64_t n = 1, id = 16, ih = 16, iw = 16, ic = 8, oc = 64;
    int64_t kd = 3, kh = 3, kw = 3;
    int64_t sd = 1, sh = 1, sw = 1;
    int64_t pd = 1, ph = 1, pw = 1;
    int64_t groups = 1;
    DataType dtype = DataType::f32;

    int64_t span(int64_t i, int64_t k, int64_t s, int64_t d, int64_t p) const
    {
        return (i + 2 * p - d * (k - 1) - 1) / s + 1;
    }
    int64_t od() const { return span(id, kd, sd, 1, pd); }
    int64_t oh() const { return span(ih, kh, sh, 1, ph); }
    int64_t ow() const { return span(iw, kw, sw, 1, pw); }
    double flops() const
    {
        return 2.0 * double(n) * double(oc) * double(od()) * double(oh()) * double(ow()) *
               double(ic / groups) * double(kd) * double(kh) * double(kw);
    }
};

std::string c3_geometry(const C3Bench& c, const char* tag)
{
    char buf[192];
    std::snprintf(buf, sizeof(buf), "%s n%lld %lldx%lldx%lldx%lld k%lld s%lld%s",
                  tag, (long long)c.n, (long long)c.id, (long long)c.ih, (long long)c.iw,
                  (long long)c.ic, (long long)c.kd, (long long)c.sd,
                  c.groups > 1 ? " g" : "");
    std::string s(buf);
    if (c.groups > 1) {
        s += std::to_string(c.groups);
    }
    s += c.dtype == DataType::f16 ? " f16" : " f32";
    return s;
}

double run_conv3d(const C3Bench& c, bool print = true)
{
    Conv3DAttributes attrs;
    attrs.kernel_size = {c.kd, c.kh, c.kw};
    attrs.stride = {c.sd, c.sh, c.sw};
    attrs.padding = {c.pd, c.ph, c.pw};
    attrs.groups = c.groups;

    HostTensor act = make_host_random(std::vector<int64_t>{c.n, c.id, c.ih, c.iw, c.ic}, c.dtype,
                                      false, 23, -0.5f, 0.5f, TensorLayout::NDHWC);
    HostTensor wgt = make_host_random(
        std::vector<int64_t>{c.kd, c.kh, c.kw, c.ic / c.groups, c.oc}, c.dtype, false, 29,
        -0.25f, 0.25f, TensorLayout::DHWIO);
    HostTensor out = make_host_zeroed(
        std::vector<int64_t>{c.n, c.od(), c.oh(), c.ow(), c.oc}, c.dtype, false,
        TensorLayout::NDHWC);

    DeviceTensor dact = to_device(act);
    DeviceTensor dwgt = to_device(wgt);
    DeviceTensor dout = to_device(out);

    const TensorView ins[] = {dact.view, dwgt.view};
    TensorView o = dout.view;
    const auto call = [&](TensorView& out, std::span<const TensorView> i,
                          const ComputeContext& cctx) {
        return conv3d(attrs, out, i[0], i[1], i.size() > 2 ? i[2] : TensorView{}, cctx);
    };
    const double ms = cuda_median_ms([&] { cuda_launch_fn(call, o, ins); }, 3, 11, 8);
    if (print) {
        print_cuda_row("conv3d", c3_geometry(c, "ndhwc"), ms, cuda_gflops(ms, c.flops()));
    }
    return cuda_gflops(ms, c.flops());
}

/// The transposed pose: the same product with o + pad − k·dil divided by the
/// stride. The output size is the operator's formula, so output_padding is 0.
double run_tconv3d(const C3Bench& c, bool print = true)
{
    TransposeConv3DAttributes attrs;
    attrs.kernel_size = {c.kd, c.kh, c.kw};
    attrs.stride = {c.sd, c.sh, c.sw};
    attrs.padding = {c.pd, c.ph, c.pw};
    attrs.groups = c.groups;

    const int64_t od = (c.id - 1) * c.sd - 2 * c.pd + (c.kd - 1) + 1;
    const int64_t oh = (c.ih - 1) * c.sh - 2 * c.ph + (c.kh - 1) + 1;
    const int64_t ow = (c.iw - 1) * c.sw - 2 * c.pw + (c.kw - 1) + 1;

    HostTensor act = make_host_random(std::vector<int64_t>{c.n, c.id, c.ih, c.iw, c.ic}, c.dtype,
                                      false, 31, -0.5f, 0.5f, TensorLayout::NDHWC);
    HostTensor wgt = make_host_random(
        std::vector<int64_t>{c.ic, c.oc / c.groups, c.kd, c.kh, c.kw}, c.dtype, false, 37,
        -0.25f, 0.25f);
    HostTensor out = make_host_zeroed(
        std::vector<int64_t>{c.n, od, oh, ow, c.oc}, c.dtype, false, TensorLayout::NDHWC);

    DeviceTensor dact = to_device(act);
    DeviceTensor dwgt = to_device(wgt);
    DeviceTensor dout = to_device(out);

    const TensorView ins[] = {dact.view, dwgt.view};
    TensorView o = dout.view;
    const auto call = [&](TensorView& out, std::span<const TensorView> i,
                          const ComputeContext& cctx) {
        return transpose_conv3d(attrs, out, i[0], i[1], i.size() > 2 ? i[2] : TensorView{},
                                cctx);
    };
    const double ms = cuda_median_ms([&] { cuda_launch_fn(call, o, ins); }, 3, 11, 8);
    const double flops = 2.0 * double(c.n) * double(c.oc) * double(od * oh * ow) *
                         double(c.ic / c.groups) * double(c.kd * c.kh * c.kw);
    if (print) {
        print_cuda_row("tconv3d", c3_geometry(c, "ndhwc"), ms, cuda_gflops(ms, flops));
    }
    return cuda_gflops(ms, flops);
}

/// The same product with no gather at all: A is a dense [M][K] plane and B the
/// kernel's own [K][OC/G]. It is the shape's MMA ceiling through the dense GEMM
/// engine, so the gap to the convolution row is what the gather costs (and what
/// a different tile would be worth, since the engine picks its own).
double run_dense_twin(const C3Bench& c, DataType dt)
{
    const int64_t m = c.od() * c.oh() * c.ow();
    const int64_t k = (c.ic / c.groups) * c.kd * c.kh * c.kw;
    const int64_t n = c.oc / c.groups;

    MatMulAttributes attrs; // NN: B is [K, N]
    HostTensor ha = make_host_random(std::vector<int64_t>{m, k}, dt, false, 17, -0.5f, 0.5f);
    HostTensor hb = make_host_random(std::vector<int64_t>{k, n}, dt, false, 29, -0.5f, 0.5f);
    HostTensor hc = make_host_zeroed(std::vector<int64_t>{m, n}, dt, false);

    DeviceTensor da = to_device(ha);
    DeviceTensor db = to_device(hb);
    DeviceTensor dc = to_device(hc);

    const TensorView ins[] = {da.view, db.view};
    TensorView out = dc.view;
    const double ms = cuda_median_ms([&] { cuda_launch_fn(matmul_call(attrs), out, ins); }, 3, 11, 8);

    char buf[128];
    std::snprintf(buf, sizeof(buf), "dense twin %lldx%lldx%lld", (long long)m, (long long)n,
                  (long long)k);
    print_cuda_row("conv3d", buf, ms, cuda_gflops(ms, c.flops()));
    return cuda_gflops(ms, c.flops());
}

} // anonymous namespace

NNOPS_BENCH(cuda_conv3d)
{
    print_cuda_header("CUDA Conv3D (NDHWC x DHWIO)");

    // A patch embedding: K = 3·27, so the tile is the reduction.
    C3Bench embed;
    embed.ic = 8;
    embed.oc = 96;
    embed.id = embed.ih = embed.iw = 16;
    run_conv3d(embed);
    embed.dtype = DataType::f16;
    run_conv3d(embed);

    // A video-shaped convolution: enough K and N to fill the tile.
    C3Bench video;
    video.ic = 128;
    video.oc = 128;
    video.id = 8;
    video.ih = video.iw = 32;
    run_conv3d(video);
    video.dtype = DataType::f16;
    run_conv3d(video);

    // A grouped layer, and the depthwise pose a graph would reroute.
    C3Bench g = video;
    g.groups = 4;
    run_conv3d(g);
    C3Bench dw = video;
    dw.ic = dw.oc = 64;
    dw.groups = 64;
    run_conv3d(dw);
}

/// The same products with the gather taken out: a dense GEMM of the identical M,
/// N, K, so the rows above are read against that shape's MMA ceiling.
NNOPS_BENCH(cuda_conv3d_dense)
{
    print_cuda_header("CUDA Conv3D: the same product as a dense GEMM");
    C3Bench video;
    video.ic = 128;
    video.oc = 128;
    video.id = 8;
    video.ih = video.iw = 32;
    run_dense_twin(video, DataType::f32);
    run_dense_twin(video, DataType::f16);
}

/// What the picker ships, on the classic video-model shapes and at batch 8: the
/// both-axes 128x128 tile where the group is 128 channels and the grid is deep,
/// the 64x128 or 64x64 tile otherwise. GFLOPS against the 3060 Ti's 64.3k f16
/// accumulate peak.
NNOPS_BENCH(cuda_conv3d_production)
{
    print_cuda_header("CUDA Conv3D f16, the tile the picker takes");
    struct G { int64_t n, id, ih, iw, ic, oc; };
    const G cases[] = {{1, 8, 32, 32, 128, 128},  {1, 16, 32, 32, 128, 128},
                       {1, 12, 32, 32, 128, 128}, {1, 32, 32, 32, 128, 128},
                       {1, 4, 32, 32, 128, 128},  {1, 8, 16, 16, 256, 256},
                       {8, 8, 32, 32, 128, 128},  {8, 16, 16, 16, 128, 128}};
    for (const G& g : cases) {
        C3Bench c;
        c.n = g.n;
        c.id = g.id;
        c.ih = g.ih;
        c.iw = g.iw;
        c.ic = g.ic;
        c.oc = g.oc;
        c.dtype = DataType::f16;
        const double gf = run_conv3d(c, false);
        std::printf("    %-30s %8.0f GFLOPS  %5.1f%% of 64.3k\n",
                    c3_geometry(c, "ndhwc").c_str(), gf, gf / 64300.0 * 100.0);
    }
    C3Bench t;
    t.ic = 128;
    t.oc = 128;
    t.id = t.ih = t.iw = 16;
    t.sd = t.sh = t.sw = 2;
    t.dtype = DataType::f16;
    const double tf = run_tconv3d(t, false);
    std::printf("    %-30s %8.0f GFLOPS  %5.1f%% of 64.3k\n",
                c3_geometry(t, "tconv3d").c_str(), tf, tf / 64300.0 * 100.0);
}

NNOPS_BENCH(cuda_transpose_conv3d)
{
    print_cuda_header("CUDA TransposeConv3D (NDHWC x [IC][OC/G][KD][KH][KW])");

    // A 2x upsampling stage of a video decoder.
    C3Bench up;
    up.ic = 128;
    up.oc = 128;
    up.id = 4;
    up.ih = up.iw = 16;
    up.sd = up.sh = up.sw = 2;
    up.pd = up.ph = up.pw = 1;
    run_tconv3d(up);
    up.dtype = DataType::f16;
    run_tconv3d(up);

    // Unit stride at the same size, where every tap contributes — the video
    // shape the forward bench runs, so the two poses are one row apart.
    C3Bench same = up;
    same.dtype = DataType::f32;
    same.sd = same.sh = same.sw = 1;
    same.id = 8;
    same.ih = same.iw = 32;
    run_tconv3d(same);
    same.dtype = DataType::f16;
    run_tconv3d(same);

    // A depthwise geometry: one channel a group on both sides, which is its own
    // kernel (the channel in a 16 B lane, the taps split by stride class). The
    // first row is small enough that its launch and filter pack are most of the
    // time; the last is where the rate shows.
    C3Bench dw;
    dw.ic = dw.oc = 64;
    dw.groups = 64;
    dw.id = 4;
    dw.ih = dw.iw = 16;
    dw.sd = dw.sh = dw.sw = 2;
    dw.pd = dw.ph = dw.pw = 1;
    run_tconv3d(dw);
    C3Bench dwf = dw;
    dwf.dtype = DataType::f16;
    run_tconv3d(dwf);
    C3Bench dwbig;
    dwbig.ic = dwbig.oc = 128;
    dwbig.groups = 128;
    dwbig.id = 8;
    dwbig.ih = dwbig.iw = 32;
    dwbig.sd = dwbig.sh = dwbig.sw = 2;
    dwbig.pd = dwbig.ph = dwbig.pw = 1;
    dwbig.dtype = DataType::f16;
    run_tconv3d(dwbig);

    // A small-channel patch-decoder pose and a grouped one.
    C3Bench small;
    small.ic = 16;
    small.oc = 32;
    small.id = small.ih = small.iw = 12;
    small.sd = small.sh = small.sw = 2;
    small.pd = small.ph = small.pw = 1;
    run_tconv3d(small);
    small.groups = 4;
    small.oc = 64;
    run_tconv3d(small);
}


namespace {

/// Quantized Conv3D timing on the same geometry as the f16 table.
double run_conv3d_i8(const C3Bench& c, DataType odt, bool print = true)
{
    Conv3DAttributes attrs;
    attrs.kernel_size = {c.kd, c.kh, c.kw};
    attrs.stride = {c.sd, c.sh, c.sw};
    attrs.padding = {c.pd, c.ph, c.pw};
    attrs.groups = c.groups;
    attrs.output_dtype = odt;

    HostTensor act = make_host_zeroed(
        std::vector<int64_t>{c.n, c.id, c.ih, c.iw, c.ic}, DataType::u8, false,
        TensorLayout::NDHWC);
    HostTensor wgt = make_host_zeroed(
        std::vector<int64_t>{c.kd, c.kh, c.kw, c.ic / c.groups, c.oc}, DataType::s8, false,
        TensorLayout::DHWIO);
    HostTensor out = make_host_zeroed(
        std::vector<int64_t>{c.n, c.od(), c.oh(), c.ow(), c.oc}, odt, false,
        TensorLayout::NDHWC);
    {
        XorShift128 rng(23);
        for (auto& b : act.bytes) { b = std::byte(uint8_t(rng.next_u64() & 0xFFu)); }
        for (auto& b : wgt.bytes) { b = std::byte(uint8_t(rng.next_u64() & 0xFFu)); }
    }
    QuantParams qa;
    qa.scale = 0.0078125f;
    qa.zero_point = 128;
    std::vector<float> ws(static_cast<size_t>(c.oc));
    std::vector<int32_t> wzp(static_cast<size_t>(c.oc), 0);
    for (int64_t i = 0; i < c.oc; ++i) { ws[static_cast<size_t>(i)] = 0.01f * float(1 + i % 5); }
    QuantParams qw;
    qw.granularity = QuantGranularity::PerChannel;
    qw.scale_data = ws.data();
    qw.zero_point_data = wzp.data();
    qw.num_scales = c.oc;
    qw.scale = 0.01f;
    QuantParams qo;
    qo.scale = 0.03f;
    qo.zero_point = 0;

    DeviceTensor dact = to_device(act);
    DeviceTensor dwgt = to_device(wgt);
    DeviceTensor dout = to_device(out);
    TensorView av = with_quant_params(dact.view, qa);
    TensorView wv = with_quant_params(dwgt.view, qw);
    TensorView ov = with_quant_params(dout.view, qo);
    const TensorView ins[] = {av, wv};
    const auto call = [&](TensorView& o, std::span<const TensorView> i,
                          const ComputeContext& cctx) {
        return conv3d(attrs, o, i[0], i[1], i.size() > 2 ? i[2] : TensorView{}, cctx);
    };
    const double ms = cuda_median_ms([&] { cuda_launch_fn(call, ov, ins); }, 3, 11, 8);
    if (print) {
        std::string label = c3_geometry(c, "int8");
        if (odt != DataType::u8) { label += odt == DataType::f32 ? " ->f32" : " ->f16"; }
        print_cuda_row("conv3d", label, ms, cuda_gflops(ms, c.flops()));
    }
    return cuda_gflops(ms, c.flops());
}

}  // namespace

NNOPS_BENCH(cuda_conv3d_int8)
{
    print_cuda_header("CUDA Conv3D int8 vs f16 (u8 in, s8 weight, u8 out)");
    C3Bench embed;
    embed.ic = 8; embed.oc = 96; embed.id = embed.ih = embed.iw = 16;
    C3Bench video;
    video.ic = 128; video.oc = 128; video.id = 8; video.ih = video.iw = 32;
    C3Bench g = video; g.groups = 4;
    for (const C3Bench& b : {embed, video, g}) {
        C3Bench bf = b;
        bf.dtype = DataType::f16;
        const double f16_gf = run_conv3d(bf, false);
        const double i8_gf = run_conv3d_i8(b, DataType::u8, false);
        const double f16_ms = f16_gf > 0 ? b.flops() / (f16_gf * 1e6) : 0.0;
        const double i8_ms = i8_gf > 0 ? b.flops() / (i8_gf * 1e6) : 0.0;
        std::printf("    %-38s f16 %8.3f ms %8.0f GF | int8 %8.3f ms %8.0f GF | speedup %.2fx\n",
                    c3_geometry(bf, "ndhwc").c_str(), f16_ms, f16_gf, i8_ms, i8_gf,
                    i8_ms > 0 ? f16_ms / i8_ms : 0.0);
    }
}

#endif // NNOPS_HAS_CUDA
