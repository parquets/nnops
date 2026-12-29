/// @file bench_cuda_transpose_conv2d.cpp
/// @brief CUDA TransposeConv2D throughput.
///
/// The residue-class GEMM poses one stride-1 correlation per output class, with
/// M the output pixels of that class, N the output channels per group and K the
/// (IC/G)-times-taps reduction (the taps are the ones the class actually hits).
/// The activation row is read per channel lane.
///
/// The layers are the ones a decoder runs — stride-2 4x4 / 3x3 upsamplers, a
/// 2x2 pixel shuffle, stride-1 refinement passes — plus the awkward cases: a 5x5
/// kernel, a grouped layer, a depthwise group (the 16 B channel lane), a
/// batch, and a dilated 3x3.
///
/// GFLOPS is 2·N·OC·(IC/G)·IH·IW·KH·KW — the contributions, one full kernel per
/// input pixel, the same count the CPU bench uses. Counting output taps instead
/// inflates a stride-2 layer by 4x for no work the kernel does.
///
/// Only compiled under NNOPS_HAS_CUDA.

#include "nnops/ops/transpose_conv2d.hpp"
#include "common/bench_harness.hpp"
#include "common/cuda_test_helper.hpp"
#include "common/cuda_bench_helper.hpp"

#include <cstdio>
#include <string>
#include <vector>

#ifdef NNOPS_HAS_CUDA

using namespace nnops;
using namespace nnops::test;

namespace {

struct TConvBenchCase {
    const char* name = "";
    int64_t n = 1, ic = 64, ih = 32, iw = 32, oc = 64;
    int64_t kh = 3, kw = 3;
    int64_t sh = 1, sw = 1;
    int64_t dh = 1, dw = 1;
    int64_t ph = 1, pw = 1;
    int64_t oph = 0, opw = 0;
    int64_t groups = 1;
    DataType dtype = DataType::f32;

    int64_t oh() const { return (ih - 1) * sh - 2 * ph + dh * (kh - 1) + oph + 1; }
    int64_t ow() const { return (iw - 1) * sw - 2 * pw + dw * (kw - 1) + opw + 1; }
    int64_t icg() const { return ic / groups; }
    int64_t ocg() const { return oc / groups; }
    double flops() const
    {
        return 2.0 * double(n) * double(oc) * double(ih) * double(iw) *
               double(icg()) * double(kh) * double(kw);
    }
};

std::string tconv_geometry(const TConvBenchCase& c, const char* layout)
{
    char buf[224];
    int n = std::snprintf(buf, sizeof(buf),
                          "%s %s n%lld %lldx%lldx%lld k%lld%s%lld s%lld%s%lld -> "
                          "%lldx%lld",
                          layout, c.name, (long long)c.n, (long long)c.ih,
                          (long long)c.iw, (long long)c.ic, (long long)c.kh,
                          c.kw != c.kh ? "x" : "", (long long)c.kw,
                          (long long)c.sh, c.sw != c.sh ? "x" : "",
                          (long long)c.sw, (long long)c.oh(), (long long)c.ow());
    if (c.groups > 1 && n < static_cast<int>(sizeof(buf))) {
        n += std::snprintf(buf + n, sizeof(buf) - size_t(n), " g%lld",
                           (long long)c.groups);
    }
    if (c.dh > 1 && n < static_cast<int>(sizeof(buf))) {
        std::snprintf(buf + n, sizeof(buf) - size_t(n), " d%lld", (long long)c.dh);
    }
    return buf;
}

/// Build the case's three device tensors and the operator, upload once, and
/// return the median GPU milliseconds of a single compute().
double measure(const TConvBenchCase& c, int inner = 1)
{
    TransposeConv2DAttributes attrs;
    attrs.kernel_size = {c.kh, c.kw};
    attrs.stride = {c.sh, c.sw};
    attrs.dilation = {c.dh, c.dw};
    attrs.padding = {c.ph, c.pw};
    attrs.output_padding = {c.oph, c.opw};
    attrs.groups = c.groups;

    const TensorLayout act_layout = TensorLayout::NHWC;
    const TensorLayout out_layout = act_layout;

    HostTensor act = make_host_random(std::vector<int64_t>{c.n, c.ih, c.iw, c.ic},
                                      c.dtype, false, 23, -0.5f, 0.5f, act_layout);
    // The filter is [IC, OC/G, KH, KW] in both memory orders.
    HostTensor wgt = make_host_random(
        std::vector<int64_t>{c.ic, c.ocg(), c.kh, c.kw}, c.dtype, false, 29, -0.25f,
        0.25f, TensorLayout::Dense);
    HostTensor out = make_host_zeroed(
        std::vector<int64_t>{c.n, c.oh(), c.ow(), c.oc}, c.dtype, false, out_layout);

    DeviceTensor dact = to_device(act);
    DeviceTensor dwgt = to_device(wgt);
    DeviceTensor dout = to_device(out);

    const TensorView ins[] = {dact.view, dwgt.view};
    TensorView o = dout.view;
    const auto call = [&](TensorView& out, std::span<const TensorView> i,
                          const ComputeContext& cctx) {
        return transpose_conv2d(attrs, out, i[0], i[1],
                                i.size() > 2 ? i[2] : TensorView{}, cctx);
    };
    auto launch = [&] { cuda_launch_fn(call, o, ins); };
    return cuda_median_ms(launch, 3, 11, inner);
}

double run_tconv(const TConvBenchCase& c, const char* label)
{
    const double ms = measure(c);
    print_cuda_row(label, tconv_geometry(c, "nhwc"),
                   ms, cuda_gflops(ms, c.flops()));
    return cuda_gflops(ms, c.flops());
}

/// The decoder layer list from bench_transpose_conv2d.cpp.
std::vector<TConvBenchCase> decoder_layers()
{
    std::vector<TConvBenchCase> v;
    auto add = [&v](const char* name, int64_t n, int64_t ic, int64_t ih, int64_t iw,
                    int64_t oc, int64_t kh, int64_t kw, int64_t sh, int64_t sw,
                    int64_t ph, int64_t pw, int64_t groups = 1, int64_t dh = 1,
                    int64_t dw = 1) {
        TConvBenchCase c;
        c.name = name;
        c.n = n; c.ic = ic; c.ih = ih; c.iw = iw; c.oc = oc;
        c.kh = kh; c.kw = kw; c.sh = sh; c.sw = sw; c.ph = ph; c.pw = pw;
        c.groups = groups; c.dh = dh; c.dw = dw;
        v.push_back(c);
    };

    add("up", 1, 256, 14, 14, 128, 4, 4, 2, 2, 1, 1);   // deeplab
    add("up", 1, 512, 7, 7, 256, 4, 4, 2, 2, 1, 1);     // seg
    add("up", 1, 512, 8, 8, 256, 4, 4, 2, 2, 1, 1);     // gan
    add("up", 1, 64, 32, 32, 64, 3, 3, 2, 2, 1, 1);     // sr
    add("up", 1, 32, 64, 64, 32, 3, 3, 2, 2, 1, 1);     // sr
    add("pixshuffle", 1, 256, 56, 56, 64, 2, 2, 2, 2, 0, 0);
    add("refine", 1, 64, 64, 64, 64, 3, 3, 1, 1, 1, 1);
    add("refine", 1, 128, 32, 32, 128, 3, 3, 1, 1, 1, 1);
    add("big k", 1, 32, 32, 32, 32, 5, 5, 1, 1, 2, 2);
    add("group", 1, 128, 28, 28, 128, 3, 3, 1, 1, 1, 1, 4);
    add("depthwise", 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, 64);
    add("depthwise s2", 1, 64, 28, 28, 64, 3, 3, 2, 2, 1, 1, 64);
    add("depthwise wide", 1, 128, 32, 32, 128, 3, 3, 1, 1, 1, 1, 128);
    add("depthwise n8", 8, 32, 64, 64, 32, 3, 3, 1, 1, 1, 1, 32);
    add("batch", 8, 64, 28, 28, 64, 3, 3, 1, 1, 1, 1);
    add("dilated", 1, 64, 32, 32, 64, 3, 3, 1, 1, 0, 0, 1, 2, 2);
    return v;
}

void run_table(DataType dt, const char* label)
{
    for (TConvBenchCase c : decoder_layers()) {
        c.dtype = dt;
        run_tconv(c, label);
    }
}

}  // namespace

NNOPS_BENCH(cuda_transpose_conv2d) {
    print_cuda_header("CUDA TransposeConv2D (f32)");
    run_table(DataType::f32, "f32");
}

NNOPS_BENCH(cuda_transpose_conv2d_f16) {
    print_cuda_header("CUDA TransposeConv2D f16 (tensor core)");
    run_table(DataType::f16, "f16");
}

NNOPS_BENCH(cuda_transpose_conv2d_small) {
    print_cuda_header("CUDA TransposeConv2D small planes and output_padding (f32)");
    // The class's M is the output pixels of one residue class, so a 7x7 input
    // with stride 2 gives a 13x13 output and ~42 pixels per class — below the
    // 64-pixel tile, and four times over. And output_padding, which only grows
    // the destination.
    for (int64_t side : {7, 14}) {
        TConvBenchCase c;
        c.name = "s2 small";
        c.ic = c.oc = 64;
        c.ih = c.iw = side;
        c.sh = c.sw = 2;
        run_tconv(c, "nhwc");
    }
    TConvBenchCase p;
    p.name = "s2 outpad";
    p.ic = p.oc = 64; p.ih = p.iw = 16; p.sh = p.sw = 2;
    p.oph = p.opw = 1;
    run_tconv(p, "nhwc");
}


namespace {

double measure_i8(const TConvBenchCase& c, DataType odt, int inner = 1)
{
    TransposeConv2DAttributes attrs;
    attrs.kernel_size = {c.kh, c.kw};
    attrs.stride = {c.sh, c.sw};
    attrs.dilation = {c.dh, c.dw};
    attrs.padding = {c.ph, c.pw};
    attrs.output_padding = {c.oph, c.opw};
    attrs.groups = c.groups;
    attrs.output_dtype = odt;

    const TensorLayout lay = TensorLayout::NHWC;
    HostTensor act = make_host_zeroed(std::vector<int64_t>{c.n, c.ih, c.iw, c.ic},
                                      DataType::u8, false, lay);
    HostTensor wgt = make_host_zeroed(std::vector<int64_t>{c.ic, c.ocg(), c.kh, c.kw},
                                      DataType::s8, false, TensorLayout::Dense);
    HostTensor out = make_host_zeroed(std::vector<int64_t>{c.n, c.oh(), c.ow(), c.oc},
                                      odt, false, lay);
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
        return transpose_conv2d(attrs, o, i[0], i[1], i.size() > 2 ? i[2] : TensorView{},
                                cctx);
    };
    return cuda_median_ms([&] { cuda_launch_fn(call, ov, ins); }, 3, 11, inner);
}

}  // namespace

NNOPS_BENCH(cuda_transpose_conv2d_int8)
{
    print_cuda_header("CUDA TransposeConv2D int8 vs f16");
    std::printf("    %-52s %9s %9s %9s %9s %7s\n", "layer", "f16 ms", "i8u8 ms",
                "i8f16 ms", "GF/s", "vs f16");
    for (TConvBenchCase b : decoder_layers()) {
        b.dtype = DataType::f16;
        const double f16_ms = measure(b, 8);
        const double i8u8 = measure_i8(b, DataType::u8, 8);
        const double i8f16 = measure_i8(b, DataType::f16, 8);
        const char* lay = (b.groups > 1 && b.ocg() == 1) ? "dw" : "int8";
        char geom[256];
        std::snprintf(geom, sizeof(geom), "%s", tconv_geometry(b, lay).c_str());
        const double best = i8u8 < i8f16 ? i8u8 : i8f16;
        std::printf("    %-52s %9.4f %9.4f %9.4f %9.0f %6.2fx\n", geom, f16_ms, i8u8, i8f16,
                    cuda_gflops(i8u8, b.flops()), f16_ms / (best > 0 ? best : 1e-9));
    }
}

#endif  // NNOPS_HAS_CUDA
