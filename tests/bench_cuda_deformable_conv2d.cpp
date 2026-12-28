/// @file bench_cuda_deformable_conv2d.cpp
/// @brief CUDA DeformableConv2D throughput in GFLOPS across typical DCNv2
///        shapes (3x3, stride 1/2, 64..512 channels), raw vs prepacked weight,
///        f32 and f16, with the plain Conv2D of the same geometry as a
///        reference arm.
///
/// GFLOPS counts the convolution MACs only: 2 * N*OH*OW*OC*(IC/G)*KH*KW,
/// matching the CPU bench and Conv2D (the bilinear sampling work is not
/// counted).
///
/// Only compiled under NNOPS_HAS_CUDA.

#include "nnops/ops/deformable_conv2d.hpp"
#include "nnops/ops/conv2d.hpp"
#include "common/bench_harness.hpp"
#include "common/cuda_bench_helper.hpp"
#include "common/cuda_test_helper.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef NNOPS_HAS_CUDA

using namespace nnops;
using namespace nnops::test;

namespace {

struct Shape {
    const char* name;
    int64_t ih, iw, ic, oc;
    int64_t stride;
    int64_t groups;
    int64_t offset_groups;
    bool mask;
};

struct DcnCase {
    Shape sh;
    int64_t n = 1, kh = 3, kw = 3, pad = 1;
    DataType dt = DataType::f32;

    int64_t oh() const { return (sh.ih + 2 * pad - kh) / sh.stride + 1; }
    int64_t ow() const { return (sh.iw + 2 * pad - kw) / sh.stride + 1; }
    double flops() const
    {
        return 2.0 * double(n) * double(oh()) * double(ow()) * double(sh.oc) *
               double(sh.ic / sh.groups) * double(kh) * double(kw);
    }
};

std::string dcn_geometry(const DcnCase& c)
{
    char buf[192];
    int n = std::snprintf(buf, sizeof(buf), "n%lld %lldx%lldx%lld k%lld%lld s%lld",
                          (long long)c.n, (long long)c.sh.ih, (long long)c.sh.iw,
                          (long long)c.sh.ic, (long long)c.kh, (long long)c.kw,
                          (long long)c.sh.stride);
    if (c.sh.groups > 1 && n < int(sizeof(buf))) {
        n += std::snprintf(buf + n, sizeof(buf) - size_t(n), " g%lld",
                           (long long)c.sh.groups);
    }
    if (c.sh.offset_groups > 1 && n < int(sizeof(buf))) {
        std::snprintf(buf + n, sizeof(buf) - size_t(n), " og%lld",
                      (long long)c.sh.offset_groups);
    }
    return buf;
}

/// Build the case's device tensors, time raw and prepacked compute() on the
/// stream, and print both rows. `measure` returns median milliseconds.
struct Prepared {
    DeviceTensor x, w, off, bias, mask, packed;
};

Prepared prepare(const DcnCase& c, bool need_packed)
{
    const Shape& s = c.sh;
    const int64_t karea = c.kh * c.kw;
    const int64_t G = s.groups, OG = s.offset_groups;
    const int64_t OH = c.oh(), OW = c.ow();

    HostTensor x = make_host_random(std::vector<int64_t>{c.n, s.ih, s.iw, s.ic}, c.dt, false,
                                    23, -0.5f, 0.5f, TensorLayout::NHWC);
    HostTensor w = make_host_random(std::vector<int64_t>{c.kh, c.kw, s.ic / G, s.oc}, c.dt,
                                    false, 29, -0.25f, 0.25f, TensorLayout::HWIO);
    HostTensor off = make_host_random(std::vector<int64_t>{c.n, OH, OW, 2 * OG * karea}, c.dt,
                                      false, 31, -1.0f, 1.0f, TensorLayout::NHWC);
    HostTensor bias = make_host_random(std::vector<int64_t>{s.oc}, c.dt, false, 37, -0.5f, 0.5f);
    HostTensor mask = s.mask
                          ? make_host_random(std::vector<int64_t>{c.n, OH, OW, OG * karea},
                                             c.dt, false, 41, 0.1f, 1.3f, TensorLayout::NHWC)
                          : HostTensor{};

    DeformableConv2DAttributes attrs;
    attrs.kernel_size = {c.kh, c.kw};
    attrs.padding = {c.pad, c.pad};
    attrs.stride = {s.stride, s.stride};
    attrs.groups = G;
    attrs.offset_groups = OG;

    Prepared p;
    p.x = to_device(x);
    p.w = to_device(w);
    p.off = to_device(off);
    p.bias = to_device(bias);
    p.mask = s.mask ? to_device(mask) : DeviceTensor{};
    if (need_packed) {
        TensorDesc pd;
        const Status st = deformable_conv2d_prepack_weight_desc(attrs, p.w.view, cuda_context(),
                                                                 pd);
        if (!is_ok(st)) {
            throw std::runtime_error(std::string("dcn prepack desc: ") + to_string(st));
        }
        HostTensor zero = make_host_zeroed(pd.dims, pd.dtype, false, pd.layout);
        p.packed = to_device(zero);
        const Status ps = deformable_conv2d_prepack_weight(attrs, p.w.view, p.packed.view,
                                                            cuda_context());
        if (!is_ok(ps)) {
            throw std::runtime_error(std::string("dcn prepack: ") + to_string(ps));
        }
        CudaBuffer::sync();
    }
    return p;
}

double time_dcn(const DcnCase& c, Prepared& p, bool packed, int inner)
{
    const Shape& s = c.sh;
    const int64_t OH = c.oh(), OW = c.ow();
    HostTensor zero = make_host_zeroed(std::vector<int64_t>{c.n, OH, OW, s.oc}, c.dt, false,
                                       TensorLayout::NHWC);
    DeviceTensor out = to_device(zero);

    DeformableConv2DAttributes attrs;
    attrs.kernel_size = {c.kh, c.kw};
    attrs.padding = {c.pad, c.pad};
    attrs.stride = {s.stride, s.stride};
    attrs.groups = s.groups;
    attrs.offset_groups = s.offset_groups;

    TensorView out_v = out.view;
    const TensorView w_v = packed ? p.packed.view : p.w.view;
    const TensorView bias_v = p.bias.view;
    const TensorView mask_v = s.mask ? p.mask.view : TensorView{};
    auto launch = [&] {
        TensorView o = out_v;
        const Status st = deformable_conv2d(attrs, o, p.x.view, w_v, p.off.view, bias_v, mask_v,
                                            cuda_context());
        if (!is_ok(st)) {
            throw std::runtime_error(std::string("dcn compute: ") + to_string(st));
        }
    };
    return cuda_median_ms(launch, 3, 9, inner);
}

double time_conv2d_ref(const DcnCase& c, int inner)
{
    const Shape& s = c.sh;
    const int64_t OH = c.oh(), OW = c.ow();
    const int64_t G = s.groups;
    HostTensor x = make_host_random(std::vector<int64_t>{c.n, s.ih, s.iw, s.ic}, c.dt, false,
                                    23, -0.5f, 0.5f, TensorLayout::NHWC);
    HostTensor w = make_host_random(std::vector<int64_t>{c.kh, c.kw, s.ic / G, s.oc}, c.dt,
                                    false, 29, -0.25f, 0.25f, TensorLayout::HWIO);
    HostTensor bias = make_host_random(std::vector<int64_t>{s.oc}, c.dt, false, 37, -0.5f, 0.5f);
    HostTensor zero = make_host_zeroed(std::vector<int64_t>{c.n, OH, OW, s.oc}, c.dt, false,
                                       TensorLayout::NHWC);
    DeviceTensor dx = to_device(x);
    DeviceTensor dw = to_device(w);
    DeviceTensor db = to_device(bias);
    DeviceTensor out = to_device(zero);

    Conv2DAttributes attrs;
    attrs.kernel_size = {c.kh, c.kw};
    attrs.padding = {c.pad, c.pad};
    attrs.stride = {s.stride, s.stride};
    attrs.groups = G;

    TensorView out_v = out.view;
    auto launch = [&] {
        TensorView o = out_v;
        const Status st = conv2d(attrs, o, dx.view, dw.view, db.view, cuda_context());
        if (!is_ok(st)) {
            throw std::runtime_error(std::string("conv2d ref: ") + to_string(st));
        }
    };
    return cuda_median_ms(launch, 3, 9, inner);
}

}  // namespace

NNOPS_BENCH(cuda_deformable_conv2d) {
    const Shape shapes[] = {
        {"3x3 64->64   56x56 s1", 56, 56, 64, 64, 1, 1, 1, true},
        {"3x3 128->128 56x56 s2", 56, 56, 128, 128, 2, 1, 1, true},
        {"3x3 256->256 28x28 s1", 28, 28, 256, 256, 1, 1, 1, true},
        {"3x3 512->512 14x14 s1", 14, 14, 512, 512, 1, 1, 1, true},
        {"3x3 128->128 28x28 og2", 28, 28, 128, 128, 1, 1, 2, true},
    };
    for (DataType dt : {DataType::f32, DataType::f16}) {
        print_cuda_header(dt == DataType::f32 ? "CUDA DeformableConv2D (f32)"
                                              : "CUDA DeformableConv2D (f16)");
        for (const Shape& s : shapes) {
            DcnCase c;
            c.sh = s;
            c.dt = dt;
            const int inner = s.ic <= 64 ? 5 : 3;
            Prepared p = prepare(c, true);
            const double raw_ms = time_dcn(c, p, false, inner);
            const double pk_ms = time_dcn(c, p, true, inner);
            const double conv_ms = time_conv2d_ref(c, inner);
            std::printf("  %-24s %-24s raw %8.4f ms %8.1f GFLOPS  packed %8.4f ms "
                        "%8.1f GFLOPS  conv2d ref %8.4f ms %8.1f GFLOPS\n",
                        s.name, dcn_geometry(c).c_str(), raw_ms, cuda_gflops(raw_ms, c.flops()),
                        pk_ms, cuda_gflops(pk_ms, c.flops()), conv_ms,
                        cuda_gflops(conv_ms, c.flops()));
        }
    }
}

#endif  // NNOPS_HAS_CUDA

