/// @file bench_cuda_conv2d.cpp
/// @brief CUDA Conv2D throughput.
///
/// M is the output pixels, N is the output channels per group, K is
/// IC/G·KH·KW. The route reads a coalesced activation row and an HWIO filter
/// n-major.
///
/// The layers are the ones a CNN actually runs: a 7x7 stride-2 stem, the 3x3
/// stack of a ResNet stage, the 1x1 expansions and projections of a MobileNet
/// block, a grouped layer, and a depthwise-shaped one (groups = IC, which the
/// separate DepthwiseConv operator would own in a graph — it is here because the
/// conv kernel still accepts it and a graph that does not reroute pays this).
///
/// GFLOPS is 2·batch·OC·OH·OW·(IC/G)·KH·KW, i.e. the MACs actually performed;
/// the zero-padding ring is not counted, since a stride-2 border tap and an
/// interior tap cost the same in this kernel's gather.
///
/// Only compiled under NNOPS_HAS_CUDA.

#include "nnops/ops/conv2d.hpp"
#include "common/bench_harness.hpp"
#include "common/cuda_test_helper.hpp"
#include "detail/bench_knobs.hpp"
#include "common/cuda_bench_helper.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef NNOPS_HAS_CUDA

using namespace nnops;
using namespace nnops::test;

namespace {

struct ConvBenchCase {
    int64_t n = 1, ic = 64, ih = 56, iw = 56, oc = 64;
    int64_t kh = 3, kw = 3;
    int64_t sh = 1, sw = 1;
    int64_t dh = 1, dw = 1;
    int64_t ph = 1, pw = 1;
    int64_t groups = 1;
    DataType dtype = DataType::f32;
    ConvAlgorithm algorithm = ConvAlgorithm::ImplicitGemm;

    int64_t oh() const { return (ih + 2 * ph - dh * (kh - 1) - 1) / sh + 1; }
    int64_t ow() const { return (iw + 2 * pw - dw * (kw - 1) - 1) / sw + 1; }
    int64_t icg() const { return ic / groups; }
    int64_t ocg() const { return oc / groups; }
    double flops() const
    {
        return 2.0 * double(n) * double(oc) * double(oh()) * double(ow()) *
               double(icg()) * double(kh) * double(kw);
    }
};

std::string conv_geometry(const ConvBenchCase& c, const char* layout)
{
    char buf[192];
    int n = std::snprintf(buf, sizeof(buf),
                          "%s n%lld %lldx%lldx%lld k%lld%s%lld s%lld%s%lld",
                          layout, (long long)c.n, (long long)c.ih,
                          (long long)c.iw, (long long)c.ic, (long long)c.kh,
                          c.kw != c.kh ? "x" : "", (long long)c.kw,
                          (long long)c.sh, c.sw != c.sh ? "x" : "",
                          (long long)c.sw);
    // A grouped layer computes the same output as a dense one but only a
    // fraction of the MACs, so its row is meaningless without the group count.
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
double measure(const ConvBenchCase& c, int inner = 1)
{
    Conv2DAttributes attrs;
    attrs.kernel_size = {c.kh, c.kw};
    attrs.stride = {c.sh, c.sw};
    attrs.dilation = {c.dh, c.dw};
    attrs.padding = {c.ph, c.pw};
    attrs.groups = c.groups;
    attrs.algorithm = c.algorithm;

    const TensorLayout act_layout = TensorLayout::NHWC;
    const TensorLayout wgt_layout = TensorLayout::HWIO;

    HostTensor act = make_host_random(std::vector<int64_t>{c.n, c.ih, c.iw, c.ic}, c.dtype, false, 23,
                                      -0.5f, 0.5f, act_layout);
    HostTensor wgt = make_host_random(
        std::vector<int64_t>{c.kh, c.kw, c.icg(), c.oc},
        c.dtype, false, 29, -0.25f, 0.25f, wgt_layout);
    HostTensor out =
        make_host_zeroed(std::vector<int64_t>{c.n, c.oh(), c.ow(), c.oc}, c.dtype,
                         false, act_layout);

    DeviceTensor dact = to_device(act);
    DeviceTensor dwgt = to_device(wgt);
    DeviceTensor dout = to_device(out);

    const TensorView ins[] = {dact.view, dwgt.view};
    TensorView o = dout.view;
    const auto call = [&](TensorView& out, std::span<const TensorView> i,
                          const ComputeContext& cctx) {
        return conv2d(attrs, out, i[0], i[1], i.size() > 2 ? i[2] : TensorView{}, cctx);
    };
    auto launch = [&] { cuda_launch_fn(call, o, ins); };
    return cuda_median_ms(launch, 3, 11, inner);
}

/// Time one convolution and print its row. Returns GFLOPS.
double run_conv(const ConvBenchCase& c, const char* label, bool print = true,
                int inner = 1)
{
    const double ms = measure(c, inner);
    if (print) {
        print_cuda_row(label, conv_geometry(c, "nhwc"), ms,
                       cuda_gflops(ms, c.flops()));
    }
    return cuda_gflops(ms, c.flops());
}

std::vector<ConvBenchCase> cnn_layers()
{
    std::vector<ConvBenchCase> v;

    ConvBenchCase stem;   // 224x224x3, 7x7 s2 p3 -> 112x112x64
    stem.ic = 3; stem.ih = stem.iw = 224; stem.oc = 64;
    stem.kh = stem.kw = 7; stem.sh = stem.sw = 2; stem.ph = stem.pw = 3;
    v.push_back(stem);

    ConvBenchCase s56;   // 56x56x64, 3x3
    s56.ic = s56.oc = 64; s56.ih = s56.iw = 56;
    v.push_back(s56);

    ConvBenchCase expand;   // 56x56x64 -> 256, 1x1
    expand.ic = 64; expand.oc = 256; expand.ih = expand.iw = 56;
    expand.kh = expand.kw = 1; expand.ph = expand.pw = 0;
    v.push_back(expand);

    ConvBenchCase s28;
    s28.ic = 128; s28.oc = 128; s28.ih = s28.iw = 28;
    v.push_back(s28);

    ConvBenchCase s14;
    s14.ic = 256; s14.oc = 256; s14.ih = s14.iw = 14;
    v.push_back(s14);

    ConvBenchCase s7;   // 7x7x512, 1x1
    s7.ic = 512; s7.oc = 512; s7.ih = s7.iw = 7;
    s7.kh = s7.kw = 1; s7.ph = s7.pw = 0;
    v.push_back(s7);

    ConvBenchCase grouped;   // 56x56, 4 groups
    grouped.ic = grouped.oc = 64; grouped.ih = grouped.iw = 56; grouped.groups = 4;
    v.push_back(grouped);

    ConvBenchCase dw;   // depthwise-shaped: one group per channel
    dw.ic = dw.oc = 64; dw.ih = dw.iw = 112; dw.groups = 64;
    v.push_back(dw);

    ConvBenchCase batched;   // a four-frame batch
    batched.n = 4; batched.ic = batched.oc = 64; batched.ih = batched.iw = 56;
    v.push_back(batched);

    ConvBenchCase wide;   // 5x5, 128 channels
    wide.ic = wide.oc = 128; wide.ih = wide.iw = 28;
    wide.kh = wide.kw = 5; wide.ph = wide.pw = 2;
    v.push_back(wide);

    return v;
}

/// The same stack on planes large enough that the pixel axis alone fills the
/// machine several times over. The CNN set above is one image at a time, so
/// most of its rows are under one wave of the 64-pixel tile and price latency,
/// not the tile: 56x56x64 is 49 blocks against 114 resident. These rows answer
/// what the kernel does when the grid is not the excuse.
std::vector<ConvBenchCase> wide_layers()
{
    std::vector<ConvBenchCase> v;
    ConvBenchCase c;

    c.ic = c.oc = 64; c.ih = c.iw = 224;            v.push_back(c); // 3x3
    c.ic = c.oc = 64; c.ih = c.iw = 112;            v.push_back(c);
    c.ic = 128; c.oc = 128; c.ih = c.iw = 112;      v.push_back(c);
    c.ic = 256; c.oc = 256; c.ih = c.iw = 56;       v.push_back(c);

    c = ConvBenchCase{}; c.ic = 64; c.oc = 256; c.ih = c.iw = 112;
    c.kh = c.kw = 1; c.ph = c.pw = 0;               v.push_back(c); // pointwise
    c = ConvBenchCase{}; c.ic = 64; c.oc = 128; c.ih = c.iw = 224;
    c.sh = c.sw = 2; c.ph = c.pw = 0;               v.push_back(c); // stride 2

    // Past a wave several times over and at the widths the large-image
    // backbones use: 448x448x64 and 224x224x128 are each 14.8 GFLOP a call, so
    // a row reads as a steady-state rate rather than a launch.
    c = ConvBenchCase{}; c.ic = 64; c.oc = 64; c.ih = c.iw = 448;  v.push_back(c);
    c = ConvBenchCase{}; c.ic = 64; c.oc = 64; c.ih = c.iw = 512;  v.push_back(c);
    c = ConvBenchCase{}; c.ic = 128; c.oc = 128; c.ih = c.iw = 224; v.push_back(c);
    c = ConvBenchCase{}; c.n = 4; c.ic = c.oc = 64; c.ih = c.iw = 224; v.push_back(c);
    c = ConvBenchCase{}; c.ic = 256; c.oc = 256; c.ih = c.iw = 224;
    c.kh = c.kw = 1; c.ph = c.pw = 0;               v.push_back(c); // pointwise

    return v;
}

/// int8: a pre-quantized u8 activation against an s8 filter, per-tensor
/// activation parameters and per-channel weight ones, into an s8 destination.
/// The same layer set as the fp tables, so the rows are comparable.
double run_conv_i8(const ConvBenchCase& c, const char* label, bool packed = false,
                   bool print = true, DataType adt = DataType::u8, int inner = 1)
{
    Conv2DAttributes attrs;
    attrs.kernel_size = {c.kh, c.kw};
    attrs.stride = {c.sh, c.sw};
    attrs.dilation = {c.dh, c.dw};
    attrs.padding = {c.ph, c.pw};
    attrs.groups = c.groups;
    attrs.output_dtype = DataType::s8;

    const int64_t icg = c.icg();
    test::XorShift128 rng(23);

    std::vector<uint8_t> a(static_cast<size_t>(c.n * c.ic * c.ih * c.iw));
    for (auto& e : a) { e = static_cast<uint8_t>(rng.next_u64() & 0xFFu); }
    std::vector<int8_t> w(static_cast<size_t>(c.oc * icg * c.kh * c.kw));
    for (auto& e : w) {
        e = static_cast<int8_t>(int32_t(rng.next_u64() % 25) - 12);
    }
    std::vector<float> w_s(static_cast<size_t>(c.oc));
    std::vector<int32_t> w_zp(static_cast<size_t>(c.oc));
    for (int64_t i = 0; i < c.oc; ++i) {
        w_s[static_cast<size_t>(i)] = 0.008f + 0.001f * float(i % 5);
        w_zp[static_cast<size_t>(i)] = int32_t(i % 7) - 3;
    }

    QuantParams qa;
    qa.scale = 0.0078125f;
    qa.zero_point = adt == DataType::u8 ? 128 : 0;
    QuantParams qw;
    qw.granularity = QuantGranularity::PerChannel;
    qw.scale_data = w_s.data();
    qw.zero_point_data = w_zp.data();
    qw.num_scales = c.oc;
    qw.scale = 0.008f;
    qw.zero_point = 0;
    QuantParams qc;
    qc.scale = 0.03f;
    qc.zero_point = 0;

    const auto view = [](const std::vector<int64_t>& sh, DataType dt, void* d,
                         TensorLayout lay, const QuantParams& qp) {
        return TensorView(std::span<const int64_t>(sh.data(), sh.size()), dt, d,
                          lay, qp);
    };
    const TensorLayout alay = TensorLayout::NHWC;
    const TensorLayout wlay = TensorLayout::HWIO;
    const std::vector<int64_t> ashape = {c.n, c.ih, c.iw, c.ic};
    const std::vector<int64_t> wshape = {c.kh, c.kw, icg, c.oc};

    TensorView av = view(ashape, adt, a.data(), alay, qa);
    TensorView wv = view(wshape, DataType::s8, w.data(), wlay, qw);
    const TensorDesc descs[] = {av.desc(), wv.desc()};
    const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return conv2d_output_desc(at, d, o); }, descs).front();
    const std::vector<int64_t> odims(od.dims.begin(), od.dims.begin() + od.rank);
    int64_t on = 1;
    for (auto d : odims) { on *= d; }

    CudaBuffer da(a.size()), dw(w.size());
    CudaBuffer dout(static_cast<size_t>(on));
    da.upload(a.data(), a.size());
    dw.upload(w.data(), w.size());
    dout.zero();
    TensorView dav = view(ashape, DataType::u8, da.data(), alay, qa);
    TensorView dwv = view(wshape, DataType::s8, dw.data(), wlay, qw);
    TensorView dcv = view(odims, od.dtype, dout.data(), od.layout, qc);

    // The packed arm packs once, outside the timer, exactly as a caller with a
    // loaded model would.
    CudaBuffer dblob;
    std::vector<int64_t> bshape;
    TensorView bv;
    if (packed) {
        TensorDesc qd;
        if (!is_ok(conv2d_prepack_weight_desc(attrs, dwv, std::nullopt, cuda_context(), qd)) ||
            qd.rank != 2) {
            throw std::runtime_error("conv2d int8: the packed filter query is empty");
        }
        dblob = CudaBuffer(static_cast<size_t>(qd.numel()));
        bshape = {qd.dims[0], qd.dims[1]};
        bv = view(bshape, DataType::s8, dblob.data(), qd.layout, qw);
        if (!is_ok(conv2d_prepack_weight(attrs, dwv, bv, cuda_context()))) {
            throw std::runtime_error("conv2d int8: the pack failed");
        }
        NNOPS_CUDA_CHECK(cudaDeviceSynchronize());
    }
    std::vector<TensorView> ins = {dav, packed ? bv : dwv};
    const auto call = [&](TensorView& out, std::span<const TensorView> i,
                          const ComputeContext& cctx) {
        return conv2d(attrs, out, i[0], i[1], i.size() > 2 ? i[2] : TensorView{}, cctx);
    };
    const double ms = cuda_median_ms([&] { cuda_launch_fn(call, dcv, ins); }, 3, 11, inner);
    if (print) {
        print_cuda_row(label, conv_geometry(c, "nhwc"), ms, cuda_gflops(ms, c.flops()));
    }
    return cuda_gflops(ms, c.flops());
}

void run_table_i8(const char* label)
{
    for (ConvBenchCase c : cnn_layers()) {
        run_conv_i8(c, label);
    }
}

void run_table(DataType dt, const char* label)
{
    for (ConvBenchCase c : cnn_layers()) {
        c.dtype = dt;
        run_conv(c, label);
    }
}

/// The wide-plane set, all three dtypes back to back so the rows stay
/// comparable: the same geometry is one row each for f32, f16 and int8.
void run_table_wide()
{
    for (ConvBenchCase c : wide_layers()) {
        run_conv_i8(c, "i8");
        c.dtype = DataType::f32;
        run_conv(c, "f32");
        c.dtype = DataType::f16;
        run_conv(c, "f16");
    }
}

}  // namespace

NNOPS_BENCH(cuda_conv2d) {
    print_cuda_header("CUDA Conv2D (f32)");
    run_table(DataType::f32, "f32");
}

NNOPS_BENCH(cuda_conv2d_i8) {
    print_cuda_header("CUDA Conv2D int8 (u8 x s8 -> s8)");
    run_table_i8("i8 nhwc");
}

/// The prepacked filter against the raw one, both arms alternated inside this
/// process: the filter gather is the one part of the int8 kernel a caller can
/// pay for once, and this is the only instrument on this host that can see the
/// difference.
NNOPS_BENCH(cuda_conv2d_i8_packed) {
    print_cuda_header("CUDA Conv2D int8: raw filter vs PackedHWIOCuda");
    for (ConvBenchCase c : wide_layers()) {
        double best[2] = {0.0, 0.0};
        for (int rep = 0; rep < 3; ++rep) {
            for (int arm = 0; arm < 2; ++arm) {
                best[arm] = std::max(best[arm], run_conv_i8(c, "i8", arm == 1, false));
            }
        }
        std::printf("  %-8s %-34s raw %8.0f packed %8.0f GFLOPS  %.2fx\n", "i8",
                    conv_geometry(c, "nhwc").c_str(), best[0], best[1], best[1] / best[0]);
    }
}

NNOPS_BENCH(cuda_conv2d_i8_s8) {
    print_cuda_header("CUDA Conv2D int8 s8 x s8 -> s8: raw vs packed, and the u8 twin");
    for (ConvBenchCase c : wide_layers()) {
        // 0: raw s8, 1: packed s8, 2: packed u8 (the same kernel on the unsigned
        // activation, so the zero-point and signed-dp4a cost shows up as a ratio).
        double best[3] = {0.0, 0.0, 0.0};
        for (int rep = 0; rep < 3; ++rep) {
            best[0] = std::max(best[0], run_conv_i8(c, "i8s8", false, false, DataType::s8));
            best[1] = std::max(best[1], run_conv_i8(c, "i8s8", true, false, DataType::s8));
            best[2] = std::max(best[2], run_conv_i8(c, "i8", true, false, DataType::u8));
        }
        std::printf("  %-8s %-34s raw %8.0f packed %8.0f (u8 %8.0f) GFLOPS  %.2fx\n", "i8s8",
                    conv_geometry(c, "nhwc").c_str(), best[0], best[1], best[2],
                    best[1] / best[0]);
    }
}

NNOPS_BENCH(cuda_conv2d_i8_splitk) {
    print_cuda_header("CUDA Conv2D int8 s8: split-K off vs the automatic rule");
    for (ConvBenchCase c : cnn_layers()) {
        double best[2] = {0.0, 0.0};
        // The arm order flips every repetition: this host's clock ramps over a
        // process, so an arm that is always measured second inherits the ramp
        // and a 20% ratio swing can be nothing but that.
        for (int rep = 0; rep < 4; ++rep) {
            for (int arm = 0; arm < 2; ++arm) {
                const int a = (rep & 1) ? 1 - arm : arm;
                nnops::detail::cuda_splitk.store(a == 0 ? 0 : -1, std::memory_order_relaxed);
                const double g = run_conv_i8(c, "i8", true, false, DataType::s8, 8);
                best[a] = std::max(best[a], g);
            }
        }
        nnops::detail::cuda_splitk.store(-1, std::memory_order_relaxed);
        std::printf("  %-8s %-34s whole %8.0f split %8.0f GFLOPS  %.2fx\n", "i8s8",
                    conv_geometry(c, "nhwc").c_str(), best[0], best[1], best[1] / best[0]);
    }
}

/// The fp arms have their own split rule (half wave for f32, quarter for f16);
/// this is the only instrument that sees whether it fires where it should.
NNOPS_BENCH(cuda_conv2d_splitk) {
    print_cuda_header("CUDA Conv2D fp: split-K off vs the automatic rule");
    for (DataType dt : {DataType::f32, DataType::f16}) {
        const char* label = dt == DataType::f32 ? "f32" : "f16";
        for (ConvBenchCase c : cnn_layers()) {
            c.dtype = dt;
            double best[2] = {0.0, 0.0};
            for (int rep = 0; rep < 4; ++rep) {
                for (int arm = 0; arm < 2; ++arm) {
                    const int a = (rep & 1) ? 1 - arm : arm;
                    nnops::detail::cuda_splitk.store(a == 0 ? 0 : -1,
                                                     std::memory_order_relaxed);
                    best[a] = std::max(best[a], run_conv(c, label, false, 8));
                }
            }
            nnops::detail::cuda_splitk.store(-1, std::memory_order_relaxed);
            std::printf("  %-8s %-34s whole %8.0f split %8.0f GFLOPS  %.2fx\n", label,
                        conv_geometry(c, "nhwc").c_str(), best[0], best[1],
                        best[1] / best[0]);
        }
    }
}

/// The split count as a knob on the shapes the rule cuts. Each count is a
/// competition between the parallelism a cut buys and the second launch it
/// costs, so the optimum is per shape and no single ratio can be derived from
/// another.
NNOPS_BENCH(cuda_conv2d_splitk_sweep) {
    print_cuda_header("CUDA Conv2D split-K: the split count, shape by shape");
    struct Probe { int64_t ic, oc, side, k; };
    const Probe probes[] = {
        {128, 128, 28, 3},   // K = 1152: the shallow end
        {256, 256, 14, 3},   // K = 2304
        {128, 128, 28, 5},   // K = 3200
        {512, 512, 7, 1},    // K = 512, a plane smaller than one tile row
    };
    for (DataType dt : {DataType::f32, DataType::f16}) {
        const char* label = dt == DataType::f32 ? "f32" : "f16";
        for (const Probe& pr : probes) {
            ConvBenchCase c;
            c.dtype = dt;
            c.ic = c.oc = pr.ic;
            c.ih = c.iw = pr.side;
            c.kh = c.kw = pr.k;
            c.ph = c.pw = pr.k / 2;
            const int counts[] = {0, 2, 3, 4, 6, 8, 12};
            double best[7] = {0};
            // These kernels are 25-70 us, so a single reading carries 15% of
            // launch jitter. Best of four, with the count order rotated each
            // repetition so the clock ramp cannot favour one column.
            for (int rep = 0; rep < 4; ++rep) {
                for (int i = 0; i < 7; ++i) {
                    const int k = (i + rep) % 7;
                    nnops::detail::cuda_splitk.store(counts[k], std::memory_order_relaxed);
                    best[k] = std::max(best[k], run_conv(c, label, false, 8));
                }
            }
            nnops::detail::cuda_splitk.store(-1, std::memory_order_relaxed);
            std::printf("  %-4s %-30s", label, conv_geometry(c, "nhwc").c_str());
            for (int i = 0; i < 7; ++i) {
                std::printf(" %5.0f", best[i]);
            }
            std::printf("   (n = 0 2 3 4 6 8 12)\n");
        }
    }
}

/// The 1x1 route against the conv kernel it replaces: the pixel axis as the
/// GEMM's M, the channels as K, the HWIO filter's rows as B. Both arms are the
/// same call with `detail::cuda_conv_pw` flipped, order-flipped per repetition.
NNOPS_BENCH(cuda_conv2d_pointwise) {
    print_cuda_header("CUDA Conv2D 1x1: implicit-GEMM conv kernel vs the dense GEMM");
    struct Pw { int64_t n, ic, oc, side; DataType dt; };
    const Pw cases[] = {
        // One plane, the channel depth as the variable: K is the reduction and
        // N the output width, and the two engines cross over somewhere in here.
        {1, 64, 256, 112, DataType::f16},
        {1, 128, 128, 112, DataType::f16},
        {1, 256, 256, 112, DataType::f16},
        {1, 512, 512, 112, DataType::f16},
        // The depth as the variable at the two smaller planes that clear the
        // route's pixel floor, so the crossover can be read as a curve and not
        // from one row.
        {1, 64, 64, 64, DataType::f16},
        {1, 128, 128, 64, DataType::f16},
        {1, 256, 256, 64, DataType::f16},
        {1, 512, 512, 64, DataType::f16},
        {1, 128, 128, 80, DataType::f16},
        {1, 128, 128, 96, DataType::f16},
        {1, 256, 256, 80, DataType::f16},
        {1, 256, 256, 96, DataType::f16},
        {1, 512, 512, 96, DataType::f16},
        {1, 64, 64, 224, DataType::f16},
        {1, 128, 128, 224, DataType::f16},
        // The shallowest depth the zoo poses on a wide plane.
        {1, 32, 32, 112, DataType::f16},
        {1, 32, 64, 224, DataType::f16},
        // MobileNetV2's own planes: the expand that is the model's single
        // largest kernel, the two 56^2 expands, and the 14^2 tail.
        {1, 16, 96, 112, DataType::f16},
        {1, 24, 144, 56, DataType::f16},
        {1, 576, 96, 14, DataType::f16},
        {1, 96, 576, 14, DataType::f16},
        {1, 256, 256, 64, DataType::f32},
        // The plane as the variable at K = N = 256.
        {1, 256, 256, 56, DataType::f16},
        {1, 256, 256, 28, DataType::f16},
        {1, 256, 256, 224, DataType::f16},
        // f32 twins, and the tail plane.
        {1, 64, 256, 112, DataType::f32},
        {1, 256, 256, 112, DataType::f32},
        {1, 256, 256, 224, DataType::f32},
        {1, 512, 512, 7, DataType::f16},
        {1, 512, 512, 7, DataType::f32},
    };
    for (const Pw& w : cases) {
        ConvBenchCase c;
        c.n = w.n; c.ic = w.ic; c.oc = w.oc; c.ih = c.iw = w.side;
        c.kh = c.kw = 1; c.ph = c.pw = 0; c.dtype = w.dt;
        const char* label = w.dt == DataType::f32 ? "f32" : "f16";
        double best[2] = {0.0, 0.0};
        for (int rep = 0; rep < 4; ++rep) {
            for (int arm = 0; arm < 2; ++arm) {
                const int a = (rep & 1) ? 1 - arm : arm;
                nnops::detail::cuda_conv_pw.store(a == 0 ? 0 : 1, std::memory_order_relaxed);
                best[a] = std::max(best[a], run_conv(c, label, false, 8));
            }
        }
        nnops::detail::cuda_conv_pw.store(-1, std::memory_order_relaxed);
        std::printf("  %-4s %-34s conv %8.0f gemm %8.0f GFLOPS  %.2fx\n", label,
                    conv_geometry(c, "nhwc").c_str(), best[0], best[1],
                    best[1] / best[0]);
    }
}

/// The 3x3 halo route against the tap-by-tap gather, interleaved per repetition
/// (the arms are the same call with `detail::cuda_conv_direct` flipped). The
/// last two rows are shapes the halo gate declines, so their ratio is the noise
/// floor of the comparison rather than a result.
NNOPS_BENCH(cuda_conv2d_direct_ab) {
    print_cuda_header("CUDA Conv2D 3x3 f16: the staged band and the 16-warp tile");
    struct C3 { int64_t side, ic, oc; };
    // The wide planes the band's gate takes -- 64x64 is its smallest (one block
    // an SM), 224x224 its edge (the output row is not a whole number of 64-pixel
    // blocks). The declined shapes read the same kernel twice, which is the
    // comparison's noise floor.
    const C3 cases[] = {{512, 64, 64},  {448, 64, 64},   {512, 64, 128},
                        {224, 64, 64}, {64, 64, 64},    {56, 64, 64},
                        {112, 256, 256}, {28, 128, 128}};
    auto& direct = nnops::detail::cuda_conv_direct;
    // 0 the tap-by-tap gather, 1 the staged band.
    auto set_arm = [&](int a) { direct.store(a, std::memory_order_relaxed); };
    const int kArms = 2;

    for (const C3& s : cases) {
        ConvBenchCase c;
        c.dtype = DataType::f16;
        c.ic = s.ic; c.oc = s.oc;
        c.ih = c.iw = s.side;
        double best[kArms] = {0.0, 0.0};
        for (int rep = 0; rep < 4; ++rep) {
            for (int arm = 0; arm < kArms; ++arm) {
                const int a = (rep & 1) ? kArms - 1 - arm : arm;
                set_arm(a);
                best[a] = std::max(best[a], run_conv(c, "f16", false, 8));
            }
        }
        direct.store(-1, std::memory_order_relaxed);
        std::printf("  %-42s gather %8.0f band %8.0f GFLOPS  | %5.3f\n",
                    conv_geometry(c, "nhwc").c_str(), best[0], best[1], best[1] / best[0]);
    }
}

/// What the f16 accumulate is worth on the conv kernel, isolated: the f16 arm
/// runs `mma...f16.f16.f16.f16`, and the bf16 arm runs the same tile, same fill,
/// same epilogue shape with `mma...f32.bf16.bf16.f32`, which on GA10x is the
/// same rate as an f16 operand pair into f32 (half the f16-accumulate rate). The
/// two arms therefore differ in the accumulate and little else. `cuda_conv_pw`
/// is held at 0 so the conv kernel runs on both. For contrast, cuBLAS's own
/// 4096^3 product is 1.98x from the same opcode swap (`cuda_matmul_cublas16`).
NNOPS_BENCH(cuda_conv2d_acc16_ab) {
    print_cuda_header("CUDA Conv2D 1x1: f16 accumulate vs the f32-accumulate twin (bf16)");
    struct Pw { int64_t side, ic, oc; };
    const Pw cases[] = {{112, 256, 256}, {112, 128, 128}, {112, 64, 64},
                        {224, 256, 256}, {56, 256, 256}};
    nnops::detail::cuda_conv_pw.store(0, std::memory_order_relaxed);
    for (const Pw& w : cases) {
        ConvBenchCase c;
        c.ic = w.ic; c.oc = w.oc;
        c.ih = c.iw = w.side;
        c.kh = c.kw = 1; c.ph = c.pw = 0;
        double best[2] = {0.0, 0.0};
        for (int rep = 0; rep < 4; ++rep) {
            for (int arm = 0; arm < 2; ++arm) {
                const int a = (rep & 1) ? 1 - arm : arm;
                c.dtype = a == 0 ? DataType::f16 : DataType::bf16;
                best[a] = std::max(best[a], run_conv(c, a == 0 ? "f16" : "bf16", false, 8));
            }
        }
        std::printf("  %-40s acc16 %8.0f acc32 %8.0f GFLOPS  | %.3fx\n",
                    conv_geometry(c, "nhwc").c_str(), best[0], best[1],
                    best[0] / best[1]);
    }
    nnops::detail::cuda_conv_pw.store(-1, std::memory_order_relaxed);
}

/// The f16 running sum's error against a CPU reference that widens every add,
/// with the k-tile order as the variable: HWIO's tap-slow walk and the tap-fast
/// one are the same products summed in a different order, so this is what says
/// whether reordering k costs accuracy. max |err| is printed both absolutely and
/// as a percentage of the reference's largest output.
NNOPS_BENCH(cuda_conv2d_f16_acc_error) {
    print_cuda_header("CUDA Conv2D f16: max |err| vs the CPU f32 sum");
    struct C3 { int64_t side, ic, oc; };
    const C3 cases[] = {{224, 256, 256}, {224, 128, 128}, {112, 256, 256}, {56, 256, 256}};
    for (const C3& s : cases) {
        Conv2DAttributes attrs;
        attrs.kernel_size = {3, 3};
        attrs.stride = {1, 1};
        attrs.dilation = {1, 1};
        attrs.padding = {1, 1};
        const TensorLayout act_layout = TensorLayout::NHWC;
        HostTensor act = make_host_random(std::vector<int64_t>{1, s.side, s.side, s.ic},
                                          DataType::f16, false, 23, -0.5f, 0.5f, act_layout);
        HostTensor wgt = make_host_random(std::vector<int64_t>{3, 3, s.ic, s.oc}, DataType::f16,
                                          false, 29, -0.25f, 0.25f, TensorLayout::HWIO);
        const std::vector<int64_t> odims = {1, s.side, s.side, s.oc};
        const auto call = [&](TensorView& out, std::span<const TensorView> i,
                              const ComputeContext& cctx) {
            return conv2d(attrs, out, i[0], i[1], TensorView{}, cctx);
        };
        HostTensor ref = make_host_zeroed(odims, DataType::f16, false, act_layout);
        std::vector<TensorView> ins = {act.view, wgt.view};
        cpu_run_fn(call, ref.view, ins);
        DeviceTensor dact = to_device(act);
        DeviceTensor dwgt = to_device(wgt);
        std::vector<TensorView> dins = {dact.view, dwgt.view};
        const std::vector<float> rf =
            to_floats(ref.bytes.data(), DataType::f16, static_cast<size_t>(ref.view.numel()));
        float rmax = 0.0f;
        for (float v : rf) {
            rmax = std::max(rmax, std::fabs(v));
        }
        ConvBenchCase geo;
        geo.dtype = DataType::f16;
        geo.ic = s.ic; geo.oc = s.oc;
        geo.ih = geo.iw = s.side;
        geo.kh = geo.kw = 3; geo.ph = geo.pw = 1;
        std::printf("  %-30s", conv_geometry(geo, "nhwc").c_str());
        HostTensor got = make_host_zeroed(odims, DataType::f16, false, act_layout);
        DeviceTensor dout = alloc_like(got.view, got);
        cuda_run_fn(call, dout.view, dins);
        from_device(dout, got);
        const std::vector<float> gf =
            to_floats(got.bytes.data(), DataType::f16, static_cast<size_t>(got.view.numel()));
        float emax = 0.0f;
        for (size_t i = 0; i < rf.size(); ++i) {
            emax = std::max(emax, std::fabs(gf[i] - rf[i]));
        }
        std::printf(" max |err| %7.4f (%.2f%%)\n", emax, 100.0f * emax / rmax);
    }
}

/// The 1x1 route's filter pose, priced end to end: the transposed copy is inside
/// the timed call, so a row is the product plus the copy it buys. Both arms are
/// the dense-GEMM route (`cuda_conv_pw` forced), so the conv kernel is out of
/// the comparison; the last row's IC is outside the short-K window and should
/// read as a tie.
NNOPS_BENCH(cuda_conv2d_pw_pose) {
    print_cuda_header("CUDA Conv2D 1x1 f16: HWIO filter (n-major B) vs a transposed copy (k-major B)");
    struct Pw { int64_t side, ic, oc; };
    const Pw cases[] = {{224, 256, 256}, {224, 128, 128}, {448, 256, 256}, {112, 512, 512}};
    auto& pose = nnops::detail::cuda_conv_pw_pose;
    nnops::detail::cuda_conv_pw.store(1, std::memory_order_relaxed);
    for (const Pw& w : cases) {
        ConvBenchCase c;
        c.dtype = DataType::f16;
        c.ic = w.ic; c.oc = w.oc;
        c.ih = c.iw = w.side;
        c.kh = c.kw = 1; c.ph = c.pw = 0;
        double best[2] = {0.0, 0.0};
        for (int rep = 0; rep < 4; ++rep) {
            for (int arm = 0; arm < 2; ++arm) {
                const int a = (rep & 1) ? 1 - arm : arm;
                pose.store(a, std::memory_order_relaxed);
                best[a] = std::max(best[a], run_conv(c, "f16", false, 8));
            }
        }
        pose.store(-1, std::memory_order_relaxed);
        std::printf("  %-40s hwio %8.0f  tp %8.0f GFLOPS  | %.3fx\n",
                    conv_geometry(c, "nhwc").c_str(), best[0], best[1], best[1] / best[0]);
    }
    nnops::detail::cuda_conv_pw.store(-1, std::memory_order_relaxed);
}

NNOPS_BENCH(cuda_conv2d_f16) {
    print_cuda_header("CUDA Conv2D f16 (tensor core)");
    run_table(DataType::f16, "f16");
}

/// The 1x1 layers the ONNX zoo poses, one row per (IC, OC, plane) triple that
/// appears in the models: the pixel axis is M, the input channels K, the output
/// channels N. The GEMM these prices is the same one `cuda_matmul_onnx` reports,
/// so the two sections answer the conv route's own overhead.
NNOPS_BENCH(cuda_conv2d_onnx_pw) {
    print_cuda_header("CUDA Conv2D 1x1: the shapes the ONNX models pose");
    struct Pw { int64_t ic, oc, ih, iw; const char* name; };
    const Pw cases[] = {
        // deeplabv3_resnet50 at 520x520 (the atrous head's 75x100 planes)
        {256, 1024, 75, 100, "deeplab k256 n1024"},
        {1024, 256, 75, 100, "deeplab k1024 n256"},
        {64, 256, 150, 200, "deeplab k64 n256"},
        {128, 512, 75, 100, "deeplab k128 n512"},
        {512, 128, 75, 100, "deeplab k512 n128"},
        {512, 2048, 75, 100, "deeplab k512 n2048"},
        // densenet121, one row per input depth its concats produce
        {64, 128, 56, 56, "densenet k64"},   {96, 128, 56, 56, "densenet k96"},
        {128, 128, 56, 56, "densenet k128"}, {160, 128, 56, 56, "densenet k160"},
        {192, 128, 56, 56, "densenet k192"}, {224, 128, 56, 56, "densenet k224"},
        {256, 128, 56, 56, "densenet k256"}, {320, 128, 56, 56, "densenet k320"},
        {384, 128, 56, 56, "densenet k384"}, {448, 128, 56, 56, "densenet k448"},
        {512, 128, 56, 56, "densenet k512"}, {576, 128, 56, 56, "densenet k576"},
        {640, 128, 56, 56, "densenet k640"}, {768, 128, 56, 56, "densenet k768"},
        {896, 128, 56, 56, "densenet k896"}, {1024, 128, 56, 56, "densenet k1024"},
        // mobilenet v2/v3
        {64, 384, 14, 14, "mbv2 k64 n384"},  {32, 192, 28, 28, "mbv2 k32 n192"},
        {384, 64, 14, 14, "mbv2 k384 n64"},  {96, 576, 14, 14, "mbv2 k96 n576"},
        {160, 960, 7, 7, "mbv2 k160 n960"},  {24, 144, 56, 56, "mbv2 k24 n144"},
        {96, 576, 7, 7, "mbv3 k96 n576"},    {40, 240, 14, 14, "mbv3 k40 n240"},
        {240, 64, 1, 1, "mbv3 k240 n64"},    {576, 144, 1, 1, "mbv3 k576 n144"},
        // regnet_y_400mf
        {208, 208, 14, 14, "regnet k208"},   {440, 440, 7, 7, "regnet k440"},
        {104, 104, 28, 28, "regnet k104"},   {208, 52, 1, 1, "regnet k208 n52"},
        {52, 208, 1, 1, "regnet k52 n208"},  {440, 110, 1, 1, "regnet k440 n110"},
        // efficientnet_b0
        {192, 1152, 7, 7, "effb0 k192 n1152"},
        {1152, 48, 1, 1, "effb0 k1152 n48"},
        {80, 480, 14, 14, "effb0 k80 n480"},
        {480, 20, 1, 1, "effb0 k480 n20"},
        // shufflenet_v2 and resnet18
        {116, 116, 14, 14, "shuffle k116"},  {58, 58, 28, 28, "shuffle k58"},
        {24, 58, 28, 28, "shuffle k24 n58"}, {24, 58, 56, 56, "shuffle k24 n58 s56"},
        {64, 128, 28, 28, "resnet k64 n128"},
        {128, 256, 14, 14, "resnet k128 n256"},
        {256, 512, 7, 7, "resnet k256 n512"},
    };
    for (DataType dt : {DataType::f32, DataType::f16}) {
        const double peak = dt == DataType::f32 ? 16.2 : 32.6;
        std::printf("\n  --- %s, peak %.1f TFLOPS ---\n",
                    dt == DataType::f32 ? "f32" : "f16", peak);
        for (const Pw& w : cases) {
            ConvBenchCase c;
            c.ic = w.ic; c.oc = w.oc; c.ih = w.ih; c.iw = w.iw;
            c.kh = c.kw = 1; c.ph = c.pw = 0;
            c.dtype = dt;
            const double ms = measure(c, 5);
            const double gf = cuda_gflops(ms, c.flops());
            std::printf("  %-5s %-24s M=%-6lld K=%-5lld N=%-5lld %8.4f ms %8.0f GFLOPS %5.1f%%\n",
                        dt == DataType::f32 ? "f32" : "f16", w.name,
                        (long long)(w.ih * w.iw), (long long)w.ic, (long long)w.oc,
                        ms, gf, gf / (peak * 1000.0) * 100.0);
        }
    }
}

NNOPS_BENCH(cuda_conv2d_wide) {
    print_cuda_header("CUDA Conv2D wide planes (all dtypes)");
    run_table_wide();
}

/// The layers the classic backbones actually pose, one row a convolution, at the
/// input resolution the model is run at. The 1x1 stages of ResNet/MobileNet and
/// the depthwise stages have their own benches; this is the plain and atrous
/// 3x3s, which is where the time goes in VGG and the ResNet stem/body.
///
/// The `%` column is against the f16-accumulate peak (64.3k) for f16 and the
/// f32-accumulate peak (16.2k) for f32, which is the rate the tile can reach.
/// The same layers at batch 8. The batch multiplies M, which is what a starved
/// plane is short of: the grid gets eight times deeper (the wave tail and the
/// per-block ramp amortize), the filter is reused by every batch, and the split
/// rule stops cutting the planes that no longer need it.
NNOPS_BENCH(cuda_conv2d_batch) {
    print_cuda_header("CUDA Conv2D f16: batch 1 vs 8, the backbone layers");
    struct L { int64_t ic, oc, ih, k, s, d; const char* name; };
    const L layers[] = {
        {64, 64, 224, 3, 1, 1, "vgg16 conv1_2"},
        {64, 128, 112, 3, 1, 1, "vgg16 conv2_1"},
        {128, 128, 112, 3, 1, 1, "vgg16 conv2_2"},
        {128, 256, 56, 3, 1, 1, "vgg16 conv3_1"},
        {256, 256, 56, 3, 1, 1, "vgg16 conv3_2"},
        {256, 512, 28, 3, 1, 1, "vgg16 conv4_1"},
        {512, 512, 14, 3, 1, 1, "vgg16 conv5_1"},
        {3, 64, 224, 7, 2, 1, "rn18 stem 7x7 s2"},
        {64, 64, 112, 3, 1, 1, "rn18 layer1"},
        {64, 128, 112, 3, 2, 1, "rn18 layer2 s2"},
        {128, 128, 56, 3, 1, 1, "rn18 layer2"},
        {128, 256, 56, 3, 2, 1, "rn18 layer3 s2"},
        {256, 256, 28, 3, 1, 1, "rn18 layer3"},
        {256, 512, 28, 3, 2, 1, "rn18 layer4 s2"},
        {512, 512, 14, 3, 1, 1, "rn18 layer4"},
        {64, 64, 56, 3, 1, 1, "rn50 l1 3x3"},
        {128, 128, 28, 3, 1, 1, "rn50 l2 3x3"},
        {256, 256, 14, 3, 1, 1, "rn50 l3 3x3"},
        {512, 512, 7, 3, 1, 1, "rn50 l4 3x3"},
        {128, 128, 130, 3, 1, 2, "dl3 l2 d2"},
        {256, 256, 65, 3, 1, 4, "dl3 l3 d4"},
        {256, 256, 224, 3, 1, 1, "224x224x256"},
        {256, 256, 224, 3, 2, 1, "224x224x256 s2"},
    };
    const double peak = 64.3;
    for (const L& l : layers) {
        ConvBenchCase c;
        c.dtype = DataType::f16;
        c.ic = l.ic; c.oc = l.oc;
        c.ih = c.iw = l.ih;
        c.kh = c.kw = l.k;
        c.sh = c.sw = l.s;
        c.dh = c.dw = l.d;
        c.ph = c.pw = int(l.d * (l.k - 1) / 2);
        double best[2] = {0.0, 0.0};
        for (int rep = 0; rep < 3; ++rep) {
            for (int arm = 0; arm < 2; ++arm) {
                const int a = (rep & 1) ? 1 - arm : arm;
                c.n = a == 0 ? 1 : 8;
                best[a] = std::max(best[a], run_conv(c, "f16", false, 8));
            }
        }
        std::printf("  %-18s %-30s b1 %7.0f  b8 %7.0f | %.2fx  (b8 %5.1f%%)\n", l.name,
                    conv_geometry(c, "nhwc").c_str(), best[0], best[1], best[1] / best[0],
                    best[1] / (peak * 1000.0) * 100.0);
    }
}

NNOPS_BENCH(cuda_conv2d_backbones) {
    print_cuda_header("CUDA Conv2D: classic backbone layer shapes");
    struct L { int64_t ic, oc, ih, k, s, d; const char* name; };
    const L layers[] = {
        // VGG16 at 224 (the 3-channel stem is the sz=3, K = 27 row)
        {3, 64, 224, 3, 1, 1, "vgg16 conv1_1"},
        {64, 64, 224, 3, 1, 1, "vgg16 conv1_2"},
        {64, 128, 112, 3, 1, 1, "vgg16 conv2_1"},
        {128, 128, 112, 3, 1, 1, "vgg16 conv2_2"},
        {128, 256, 56, 3, 1, 1, "vgg16 conv3_1"},
        {256, 256, 56, 3, 1, 1, "vgg16 conv3_2"},
        {256, 512, 28, 3, 1, 1, "vgg16 conv4_1"},
        {512, 512, 28, 3, 1, 1, "vgg16 conv4_2"},
        {512, 512, 14, 3, 1, 1, "vgg16 conv5_1"},
        // ResNet-18
        {3, 64, 224, 7, 2, 1, "rn18 stem 7x7 s2"},
        {64, 64, 112, 3, 1, 1, "rn18 layer1"},
        {64, 128, 112, 3, 2, 1, "rn18 layer2 s2"},
        {128, 128, 56, 3, 1, 1, "rn18 layer2"},
        {128, 256, 56, 3, 2, 1, "rn18 layer3 s2"},
        {256, 256, 28, 3, 1, 1, "rn18 layer3"},
        {256, 512, 28, 3, 2, 1, "rn18 layer4 s2"},
        {512, 512, 14, 3, 1, 1, "rn18 layer4"},
        // ResNet-50's bottleneck 3x3s
        {64, 64, 56, 3, 1, 1, "rn50 l1 3x3"},
        {128, 128, 28, 3, 1, 1, "rn50 l2 3x3"},
        {256, 256, 14, 3, 1, 1, "rn50 l3 3x3"},
        {512, 512, 7, 3, 1, 1, "rn50 l4 3x3"},
        // DeepLabV3's atrous head (resnet50 at 520)
        {128, 128, 130, 3, 1, 2, "dl3 l2 d2"},
        {256, 256, 65, 3, 1, 4, "dl3 l3 d4"},
        // MobileNetV2/V3's 3x3 stages that are not depthwise (the expand tail)
        {96, 96, 56, 3, 1, 1, "mbv2 96 @56"},
        {160, 160, 28, 3, 1, 1, "mbv2 160 @28"},
        {320, 320, 14, 3, 1, 1, "mbv3 320 @14"},
    };
    for (DataType dt : {DataType::f16, DataType::f32}) {
        const double peak = dt == DataType::f16 ? 64.3 : 16.2;
        std::printf("\n  --- %s, peak %.1f TFLOPS ---\n", dt == DataType::f16 ? "f16" : "f32",
                    peak);
        for (const L& l : layers) {
            ConvBenchCase c;
            c.dtype = dt;
            c.ic = l.ic; c.oc = l.oc;
            c.ih = c.iw = l.ih;
            c.kh = c.kw = l.k;
            c.sh = c.sw = l.s;
            c.dh = c.dw = l.d;
            c.ph = c.pw = int(l.d * (l.k - 1) / 2);
            // The split-count curve, the auto rule's decision under it: a
            // wave-starved plane wants a cut, but past a few k tiles a split
            // only buys the reduce kernel's launch.
            auto& sk = nnops::detail::cuda_splitk;
            const int kArms = 5;
            const int kSplit[kArms] = {0, 2, 3, 4, 6};
            double best[kArms] = {};
            for (int rep = 0; rep < 3; ++rep) {
                for (int arm = 0; arm < kArms; ++arm) {
                    const int a = (rep & 1) ? kArms - 1 - arm : arm;
                    sk.store(a == 0 ? -1 : kSplit[a], std::memory_order_relaxed);
                    best[a] = std::max(best[a], run_conv(c, "f16", false, 8));
                }
            }
            sk.store(-1, std::memory_order_relaxed);
            double top = best[0];
            for (int arm = 1; arm < kArms; ++arm) {
                top = std::max(top, best[arm]);
            }
            std::printf("  %-18s %-30s auto %7.0f | n2 %6.0f n3 %6.0f n4 %6.0f n6 %6.0f"
                        " | best %.2f (%5.1f%%)\n",
                        l.name, conv_geometry(c, "nhwc").c_str(), best[0], best[1], best[2],
                        best[3], best[4], top / best[0], top / (peak * 1000.0) * 100.0);
        }
    }
}

/// Where the input-channel axis stops hurting: the same 3x3 plane at 224
/// (64 out) over 3..64 input channels. The stem poses ic = 3, which is one
/// k tile of twenty-seven gathered elements, and the answer is that the
/// reduction is not what the block costs -- 88 us at ic = 3 against 110 at
/// ic = 32, ten times the products. A direct one-warp-a-pixel kernel was
/// written against this (a staged row window, the filter in shared) and lost
/// 2-3x to the tile on every stem pose, so the tile keeps them; what the row
/// prices is the per-block cost a replacement has to beat: ~1.2 us a block
/// (24.6 us over 196 blocks at the MobileNetV2 stem).
NNOPS_BENCH(cuda_conv2d_ic_sweep) {
    print_cuda_header("CUDA Conv2D f16 3x3 @224: the input-channel axis");
    for (int64_t ic : {3, 4, 8, 16, 32, 64}) {
        ConvBenchCase c;
        c.dtype = DataType::f16;
        c.ic = ic; c.oc = 64;
        c.ih = c.iw = 224;
        run_conv(c, "ic");
    }
    // The stem's own stride and input channels, against the same product with
    // the stride removed: stride 2 changes the gather, not the reduction.
    ConvBenchCase s2;
    s2.dtype = DataType::f16;
    s2.ic = 3; s2.oc = 32;
    s2.ih = s2.iw = 224; s2.sh = s2.sw = 2; s2.ph = s2.pw = 1;
    run_conv(s2, "mbv2 stem");
    ConvBenchCase s2b = s2;
    s2b.sh = s2b.sw = 1; s2b.ph = s2b.pw = 0;
    run_conv(s2b, "3->32 s1");
    ConvBenchCase r7;
    r7.dtype = DataType::f16;
    r7.ic = 3; r7.oc = 64; r7.kh = r7.kw = 7; r7.sh = r7.sw = 2; r7.ph = r7.pw = 3;
    r7.ih = r7.iw = 224;
    run_conv(r7, "rn18 stem");
}

/// One conv from the environment, launched twice, so a profiler reaches any
/// pose without a rebuild:
///   NNOPS_CONV_PROBE="ic,oc,side,k,s" bench_cuda_conv2d cuda_conv2d_probe_one
/// The second launch is the one a `--launch-skip 1 --launch-count 1` run
/// profiles, the first being the module load and the first-touch.
NNOPS_BENCH(cuda_conv2d_probe_one) {
    const char* spec = std::getenv("NNOPS_CONV_PROBE");
    if (spec == nullptr) {
        std::printf("  set NNOPS_CONV_PROBE=ic,oc,side,k,s[,d]\n");
        return;
    }
    long long ic = 0, oc = 0, side = 0, k = 0, st = 0, dil = 1;
    if (std::sscanf(spec, "%lld,%lld,%lld,%lld,%lld,%lld", &ic, &oc, &side, &k, &st, &dil) < 5) {
        std::printf("  bad NNOPS_CONV_PROBE '%s'\n", spec);
        return;
    }
    ConvBenchCase c;
    c.dtype = DataType::f16;
    c.ic = ic; c.oc = oc; c.ih = c.iw = side;
    c.kh = c.kw = k;
    c.sh = c.sw = st;
    c.dh = c.dw = dil;
    c.ph = c.pw = int(dil * (k - 1) / 2);
    run_conv(c, "probe", true, 1);
    run_conv(c, "probe", true, 1);
}

NNOPS_BENCH(cuda_conv2d_shapes) {
    print_cuda_header("CUDA Conv2D stride, dilation and small planes (f32 nhwc)");
    // The shapes the implicit GEMM is most likely to mis-tile: planes whose
    // pixel count is not a multiple of the 64-pixel tile (49 and 196 pixels), a
    // stride-2 border, and a dilated 3x3 whose taps leave the plane.
    for (int64_t side : {7, 14, 28}) {
        ConvBenchCase c;
        c.ic = c.oc = 64;
        c.ih = c.iw = side;
        run_conv(c, "s1");
    }
    {
        ConvBenchCase c;
        c.ic = c.oc = 128; c.ih = c.iw = 56; c.sh = c.sw = 2; c.ph = c.pw = 0;
        run_conv(c, "s2");
    }
    {
        ConvBenchCase c;
        c.ic = c.oc = 64; c.ih = c.iw = 28; c.dh = c.dw = 2; c.ph = c.pw = 2;
        run_conv(c, "d2");
    }
}

/// The DPT head DepthAnything-v2 poses, at the 518-square input it is run at:
/// 3x3 stride-1 convolutions over 32-64 channels on planes from 19 to 518
/// pixels a side, the 1x1 output projection, and the 14x14 patch embedding.
///
/// Every one of them is thin in the output-channel axis — 32 channels against a
/// 64-wide n tile — and the two full-resolution ones (`output_conv1` 64->32 at
/// 296, `output_conv2.0` 32->32 at 518) are a third of the model's convolution
/// time in a 9.3 ms run.
NNOPS_BENCH(cuda_conv2d_dpt_head) {
    print_cuda_header("CUDA Conv2D: DepthAnything-v2 DPT head (518 input)");
    struct L { int64_t ic, oc, side, k, s, p; const char* name; };
    const L layers[] = {
        {3, 384, 518, 14, 14, 0, "patch_embed"},
        {384, 384, 37, 3, 1, 1, "preact 37"},
        {384, 384, 19, 3, 2, 1, "preact 19 s2"},
        {384, 48, 37, 1, 1, 0, "layer1_rn 1x1"},
        {48, 64, 148, 3, 1, 1, "layer1_rn 3x3"},
        {96, 64, 74, 3, 1, 1, "layer2_rn 3x3"},
        {192, 64, 37, 3, 1, 1, "layer3_rn 3x3"},
        {384, 64, 19, 3, 1, 1, "layer4_rn 3x3"},
        {64, 64, 296, 3, 1, 1, "refinenet 296"},
        {64, 64, 148, 3, 1, 1, "refinenet 148"},
        {64, 64, 74, 3, 1, 1, "refinenet 74"},
        {64, 64, 37, 3, 1, 1, "refinenet 37"},
        {64, 64, 19, 3, 1, 1, "refinenet 19"},
        {64, 32, 296, 3, 1, 1, "output_conv1"},
        {32, 32, 518, 3, 1, 1, "output_conv2.0"},
        {32, 1, 518, 1, 1, 0, "output_conv2.2"},
    };
    for (DataType dt : {DataType::f16, DataType::f32}) {
        std::printf("\n  --- %s ---\n", dt == DataType::f16 ? "f16" : "f32");
        for (const L& l : layers) {
            ConvBenchCase c;
            c.ic = l.ic;
            c.oc = l.oc;
            c.ih = c.iw = l.side;
            c.kh = c.kw = l.k;
            c.sh = c.sw = l.s;
            c.ph = c.pw = l.p;
            c.dtype = dt;
            run_conv(c, l.name);
        }
    }
}

NNOPS_BENCH(cuda_depthwise_layers) {
    print_cuda_header("CUDA depthwise (groups = IC, rerouted out of the GEMM)");
    // The depthwise stack a MobileNetV2 block walks, plus the 5x5.
    struct Dw { int64_t side, c, k, s; };
    const Dw layers[] = {
        {112, 32, 3, 1}, {112, 64, 3, 2}, {56, 64, 3, 1}, {56, 128, 3, 2},
        {28, 128, 3, 1}, {28, 256, 3, 2}, {14, 256, 3, 1}, {14, 512, 3, 2},
        {7, 512, 3, 1}, {56, 64, 5, 1},
    };
    // The route the operator recommends for this geometry is the depthwise
    // kernel; the grouped GEMM is kept alongside as the contrast (it prices the
    // window as `groups` one-column matmuls).
    for (const Dw& l : layers) {
        ConvBenchCase base;
        base.ic = base.oc = l.c;
        base.ih = base.iw = l.side;
        base.kh = base.kw = l.k;
        base.sh = base.sw = l.s;
        base.ph = base.pw = l.k / 2;
        base.groups = l.c;
        ConvBenchCase c = base;
        c.dtype = DataType::f32;
        c.algorithm = ConvAlgorithm::Depthwise;
        run_conv(c, "dw f32", true, 20);
        c.dtype = DataType::f16;
        run_conv(c, "dw f16", true, 20);
        ConvBenchCase g = base;
        g.algorithm = ConvAlgorithm::ImplicitGemm;
        run_conv(g, "gemm f32", true, 20);
    }
}

#endif  // NNOPS_HAS_CUDA
