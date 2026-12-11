/// @file test_cuda_conv2d.cpp
/// @brief CUDA Conv2D against the CPU backend.
///
/// Each case builds one activation/filter pair, runs the operator on both
/// backends over the same bytes, and compares. The CPU route is the oracle, so
/// the plane sizes, the padding ring, the bias placement and the add_to
/// ordering are all pinned by the operator's own contract.
///
/// Geometry coverage follows what the implicit GEMM branches on: kernel size
/// 1x1/3x3 and a non-square 3x2, stride 1 and 2, dilation 2, groups 1/2 and a
/// depthwise-shaped group count, and plane sizes that leave a partial pixel
/// tile (a 7x7 output is 49 pixels against a 64-pixel tile).
///
/// Only compiled under NNOPS_HAS_CUDA.

#include "nnops/ops/conv2d.hpp"
#include "nnops/detail/half.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/cuda_test_helper.hpp"
#include "detail/bench_knobs.hpp"
#include "common/channel_last.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef NNOPS_HAS_CUDA

using namespace nnops;
using namespace nnops::test;

namespace {

struct ConvCase {
    int64_t n = 1, ic = 8, ih = 14, iw = 14;
    int64_t oc = 16;
    int64_t kh = 3, kw = 3;
    int64_t sh = 1, sw = 1;
    int64_t dh = 1, dw = 1;
    int64_t ph = 1, pw = 1;
    int64_t groups = 1;
    DataType dtype = DataType::f32;
    bool use_bias = false;
    bool add_to = false;
    bool pre_act = false;
    ConvAlgorithm algorithm = ConvAlgorithm::ImplicitGemm;
    Epilogue epilogue{};
};

struct Outputs {
    HostTensor tensor;
    int64_t oh = 0, ow = 0;
};

/// Run one case on both backends and compare. Returns the reference result so a
/// caller can cross-check two routes against each other.
Outputs run_case(const ConvCase& c, const char* what)
{
    Conv2DAttributes attrs;
    attrs.kernel_size = {c.kh, c.kw};
    attrs.stride = {c.sh, c.sw};
    attrs.dilation = {c.dh, c.dw};
    attrs.padding = {c.ph, c.pw};
    attrs.groups = c.groups;
    attrs.algorithm = c.algorithm;
    attrs.epilogue = c.epilogue;
    attrs.add_to = c.add_to;
    attrs.residual_pre_activation = c.pre_act;

    const TensorLayout act_layout = TensorLayout::NHWC;
    const TensorLayout wgt_layout = TensorLayout::HWIO;

    const int64_t icg = c.ic / c.groups;
    const int64_t ocg = c.oc / c.groups;

    // NHWC dims are the storage order: [N, H, W, C].
    HostTensor act = make_host_random(std::vector<int64_t>{c.n, c.ih, c.iw, c.ic}, c.dtype,
                                      false, 23, -0.5f, 0.5f, act_layout);
    HostTensor wgt = make_host_random(
        std::vector<int64_t>{c.kh, c.kw, icg, c.oc},
        c.dtype, false, 29, -0.25f, 0.25f, wgt_layout);
    HostTensor bias;
    if (c.use_bias) {
        bias = make_host_random(std::vector<int64_t>{c.oc}, c.dtype, false, 31, -0.25f, 0.25f);
    }
    (void)ocg;

    std::vector<TensorDesc> descs = {act.view.desc(), wgt.view.desc()};
    if (c.use_bias) { descs.push_back(bias.view.desc()); }

    const std::vector<TensorDesc> outs = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return conv2d_output_desc(at, d, o); }, descs);
    NNOPS_EXPECT_TRUE(!outs.empty());
    const TensorDesc od = outs.front();

    Outputs res;
    // NHWC output dims are [N, H, W, C], so H and W sit above the channel axis.
    res.oh = od.dims[static_cast<size_t>(od.rank - 3)];
    res.ow = od.dims[static_cast<size_t>(od.rank - 2)];

    const auto seed = [&](uint64_t s) {
        return c.add_to ? make_host_random(od.dims, od.dtype, false, s, 0.0f, 0.5f,
                                           act_layout)
                        : make_host_zeroed(od.dims, od.dtype, false, act_layout);
    };
    HostTensor out_ref = seed(37);
    HostTensor out_dev = seed(37);

    std::vector<TensorView> cpu_ins = {act.view, wgt.view};
    if (c.use_bias) { cpu_ins.push_back(bias.view); }
    const auto call = [&](TensorView& o, std::span<const TensorView> i,
                          const ComputeContext& cctx) {
        const TensorView b = i.size() > 2 ? i[2] : TensorView{};
        return conv2d(attrs, o, i[0], i[1], b, cctx);
    };
    cpu_run_fn(call, out_ref.view, cpu_ins);

    DeviceTensor dact = to_device(act);
    DeviceTensor dwgt = to_device(wgt);
    DeviceTensor dbias;
    std::vector<TensorView> dev_ins = {dact.view, dwgt.view};
    if (c.use_bias) {
        dbias = to_device(bias);
        dev_ins.push_back(dbias.view);
    }
    DeviceTensor dout = alloc_like(out_dev.view, out_dev);
    cuda_run_fn(call, dout.view, dev_ins);
    from_device(dout, out_dev);

    // The f16 conv accumulates in the tensor core's f16 form by default, which
    // rounds the running sum every 16 k products: the bound grows with K, as in
    // the matmul suite.
    const int64_t k_depth = (c.ic / std::max<int64_t>(c.groups, 1)) * c.kh * c.kw;
    float tol_abs = c.dtype == DataType::f16
                        ? std::max(kF16AccumTol, static_cast<float>(k_depth) * 3.0e-4f)
                        : 1e-3f;
    const float tol_rel = c.dtype == DataType::f16 ? 2e-2f : 1e-4f;
    // A folded Q→DQ round trip is a quantizer: the two engines sum K in
    // different orders, so a product a few ulp either side of a code boundary
    // lands one step apart. One step is the contract's own resolution.
    if (c.epilogue.qdq_scale > 0.0f) {
        tol_abs = std::max(tol_abs, 1.5f * c.epilogue.qdq_scale);
    }
    expect_same(out_dev, out_ref, tol_abs, tol_rel, what);

    res.tensor = std::move(out_ref);
    return res;
}

}  // namespace

NNOPS_TEST(cuda_conv2d_geometry) {
    {
        ConvCase c;
        c.ic = 8; c.oc = 16;         run_case(c, "cuda_conv2d_geometry");
    }
    {
        ConvCase c;   // stride 2
        c.ic = 8; c.oc = 16; c.sh = c.sw = 2;
        c.ph = c.pw = 0;
        run_case(c, "cuda_conv2d_geometry");
    }
    {
        ConvCase c;   // 1x1
        c.ic = 16; c.oc = 32; c.kh = c.kw = 1;
        c.ph = c.pw = 0;
        run_case(c, "cuda_conv2d_geometry");
    }
    {
        ConvCase c;   // non-square filter, dilation 2
        c.ic = 6; c.oc = 12; c.kh = 3; c.kw = 2;
        c.dh = c.dw = 2; c.ph = 2; c.pw = 0;
        run_case(c, "cuda_conv2d_geometry");
    }
    {
        ConvCase c;   // 7x7 plane, several batches
        c.n = 2; c.ic = 16; c.oc = 24;         c.ih = c.iw = 7;
        run_case(c, "cuda_conv2d_geometry");
    }
}

/// A 1x1 convolution to one output channel takes the per-pixel dot route rather
/// than the dense GEMM's n = 1 tile: depth and segmentation heads end on this
/// shape, and at 518x518 it is a bandwidth pass over the activation.
NNOPS_TEST(cuda_conv2d_pw_one_channel) {
    ConvCase c;
    c.ic = 32;
    c.oc = 1;
    c.kh = c.kw = 1;
    c.ph = c.pw = 0;
    c.ih = c.iw = 64; ///< 4096 pixels, where the dense route's gate opens
    c.dtype = DataType::f16;
    c.use_bias = true;
    run_case(c, "cuda_conv2d_pw_one_channel");
    // The reduction's tail: an ic the 8-wide vector does not divide.
    ConvCase tail = c;
    tail.ic = 33;
    tail.ih = tail.iw = 32;
    run_case(tail, "cuda_conv2d_pw_one_channel tail");
    // The epilogue's activation and a batch axis riding the same kernel.
    Epilogue ep;
    ep.type = EpilogueActivateType::Relu;
    ConvCase act = c;
    act.n = 2;
    act.epilogue = ep;
    run_case(act, "cuda_conv2d_pw_one_channel relu");
}

NNOPS_TEST(cuda_conv2d_groups) {
    ConvCase c;
    c.ic = 8; c.oc = 16; c.groups = 2;
    run_case(c, "cuda_conv2d_groups");

    ConvCase d;
    d.ic = 8; d.oc = 8; d.groups = 8;
    run_case(d, "cuda_conv2d_groups");
}

NNOPS_TEST(cuda_conv2d_f16_add_to) {
    Epilogue ep;
    ep.type = EpilogueActivateType::Relu;

    ConvCase c;
    c.ic = 8; c.oc = 16; c.dtype = DataType::f16;
    c.use_bias = true; c.add_to = true; c.epilogue = ep;
    run_case(c, "cuda_conv2d_f16_add_to");

    // The same write-back where the 1x1 route lands: on the dense GEMM add_to
    // is the epilogue's residual pointer, and the clip bounds are its own.
    Epilogue pe;
    pe.type = EpilogueActivateType::LeakyRelu;
    pe.alpha = 0.1f;
    pe.min_clip = -1.0f;
    pe.max_clip = 1.0f;

    ConvCase p;
    p.ic = 32; p.oc = 48; p.kh = p.kw = 1; p.ph = p.pw = 0;
    p.dtype = DataType::f16;
    p.use_bias = true; p.add_to = true; p.epilogue = pe;
    run_case(p, "cuda_conv2d_f16_add_to");

    ConvCase q = p;
    q.dtype = DataType::f32;
    run_case(q, "cuda_conv2d_f16_add_to");

    // The same write-back on the wide-plane tile (128x64 of output), whose
    // Relu tag is its own instantiation of the kernel.
    ConvCase w;
    w.ic = 128; w.oc = 128; w.ih = w.iw = 112; w.kh = w.kw = 3; w.ph = w.pw = 1;
    w.dtype = DataType::f16;
    w.use_bias = true; w.add_to = true; w.epilogue = ep;
    run_case(w, "cuda_conv2d_f16_add_to");
}

/// The ResNet block's order: `relu(conv + identity)` rather than
/// `relu(conv) + identity`. The destination is pre-seeded with the residual
/// either way; the pre-activation form folds it in before the clamp and the
/// activation, which is the CUDA epilogue's beta slot on the dense route and
/// the store's own read on the tiled ones. Both routes and both dtypes.
NNOPS_TEST(cuda_conv2d_pre_activation_residual) {
    Epilogue relu;
    relu.type = EpilogueActivateType::Relu;

    // The implicit-GEMM tile with the residual folded in before the Relu tag.
    ConvCase c;
    c.ic = 8; c.oc = 16; c.dtype = DataType::f16;
    c.use_bias = true; c.add_to = true; c.pre_act = true; c.epilogue = relu;
    run_case(c, "cuda_conv2d_pre_activation_residual");

    // The 1x1 route (dense GEMM, where the term is beta * C) with a clamp that
    // must apply to the sum.
    Epilogue pe;
    pe.type = EpilogueActivateType::LeakyRelu;
    pe.alpha = 0.1f;
    pe.min_clip = -0.5f;
    pe.max_clip = 0.5f;
    ConvCase p;
    p.ic = 32; p.oc = 48; p.kh = p.kw = 1; p.ph = p.pw = 0;
    p.dtype = DataType::f16;
    p.use_bias = true; p.add_to = true; p.pre_act = true; p.epilogue = pe;
    run_case(p, "cuda_conv2d_pre_activation_residual");

    ConvCase q = p;
    q.dtype = DataType::f32;
    run_case(q, "cuda_conv2d_pre_activation_residual");

    // A wide plane: the 128x64 tile whose Relu tag is its own instantiation.
    ConvCase w;
    w.ic = 128; w.oc = 128; w.ih = w.iw = 112; w.kh = w.kw = 3; w.ph = w.pw = 1;
    w.dtype = DataType::f16;
    w.use_bias = true; w.add_to = true; w.pre_act = true; w.epilogue = relu;
    run_case(w, "cuda_conv2d_pre_activation_residual");

    // The depthwise route reads the same contract.
    ConvCase d;
    d.ic = d.oc = 32; d.groups = 32; d.dtype = DataType::f16;
    d.kh = d.kw = 3; d.ph = d.pw = 1;
    d.use_bias = true; d.add_to = true; d.pre_act = true; d.epilogue = relu;
    run_case(d, "cuda_conv2d_pre_activation_residual");
}

NNOPS_TEST(cuda_conv2d_qdq_epilogue) {
    // The QDQ output boundary folds into the write-back: the round trip runs
    // before the clip, then the activation — the CPU's order, on both the
    // implicit-GEMM and the depthwise routes.
    Epilogue rt;
    rt.qdq_scale = 0.011f;
    rt.qdq_zero_point = 5;
    rt.qdq_min = 0;
    rt.qdq_max = 255;

    ConvCase c;
    c.ic = 16; c.oc = 24;
    c.use_bias = true;
    c.epilogue = rt;
    run_case(c, "cuda_conv2d_qdq");

    // A round trip plus a clip and a non-Relu activation (what an integer
    // destination used to drop).
    Epilogue full = rt;
    full.min_clip = -1.5f;
    full.max_clip = 2.5f;
    full.type = EpilogueActivateType::HardSwish;

    ConvCase f;
    f.ic = 16; f.oc = 24; f.dtype = DataType::f16;
    f.use_bias = true;
    f.epilogue = full;
    run_case(f, "cuda_conv2d_qdq");

    // And the wide-plane tile's general tag: the round trip, the clip and a
    // switch-body activation together.
    ConvCase fw = f;
    fw.ic = 128; fw.oc = 128; fw.ih = fw.iw = 112; fw.kh = fw.kw = 3; fw.ph = fw.pw = 1;
    run_case(fw, "cuda_conv2d_qdq");

    // The depthwise route has its own epilogue helper; pin it too.
    ConvCase d;
    d.ic = 16; d.oc = 16; d.groups = 16;
    d.algorithm = ConvAlgorithm::Depthwise;
    d.use_bias = true;
    d.epilogue = full;
    run_case(d, "cuda_conv2d_qdq_depthwise");
}

NNOPS_TEST(cuda_conv2d_wide_channels) {
    // More than 64 output channels and more than 64 pixels: this is the shape
    // that exercises the second piece of a CTA tile wider than the 64-wide MMA
    // tile, which every smaller case here masks out completely.
    ConvCase c;
    c.ic = 64; c.oc = 128; c.ih = c.iw = 14; c.dtype = DataType::f16;
        c.use_bias = true;
    run_case(c, "cuda_conv2d_wide_channels");
}

NNOPS_TEST(cuda_conv2d_wide_planes) {
    // Planes of thousands of pixels rather than tens, so the grid is full and
    // the three things a small case masks all run at scale: the M edge and the
    // partial last tile, the split-K range, and the epilogue's per-row pixel
    // decode. 7x7 and 14x14 sit under one wave of the 64-pixel tile.
    struct Wide {
        int64_t n, ic, oc, side, kh, sh, groups;
        DataType dtype;
    };
    const Wide cases[] = {
        {1, 64, 64, 112, 3, 1, 1, DataType::f32},
        {1, 64, 64, 112, 3, 1, 1, DataType::f16},
        {1, 64, 128, 112, 3, 1, 1, DataType::f16},
        {1, 32, 32, 224, 1, 1, 1, DataType::f16},
        {1, 64, 64, 224, 3, 2, 1, DataType::f32},
        {2, 48, 64, 112, 3, 1, 1, DataType::f16},
        {1, 32, 32, 224, 3, 1, 2, DataType::f32},
        // Past the 65535-pixel wall the old guard stood at, and a stride-2 plane
        // that lands exactly on it: both are the fill's 32-bit offset span, and
        // the CPU oracle is what proves the span is the right bound.
        {1, 32, 32, 320, 3, 1, 1, DataType::f16},
        {1, 16, 32, 512, 3, 2, 1, DataType::f32},
        // The halo-staged 3x3 route: a 64-channel group and an output row that
        // is a whole number of 64-pixel blocks, which is its shape gate. The
        // four rows are the gate's edges -- one block a row, several, more than
        // one n tile, and a grouped layer whose slice is still 64 wide.
        {1, 64, 64, 64, 3, 1, 1, DataType::f16},
        {1, 64, 64, 128, 3, 1, 1, DataType::f16},
        {1, 64, 128, 192, 3, 1, 1, DataType::f16},
        {1, 128, 64, 128, 3, 1, 2, DataType::f16},
        // The wide-plane tile (128x64 of output, 32x32 warps): a plane past its
        // 12544-pixel line with a reduction past its K = 1152 one -- the two
        // gates together -- plus an oc that is not a multiple of the tile so the
        // n edge runs at scale.
        {1, 128, 128, 112, 3, 1, 1, DataType::f16},
        {1, 256, 200, 112, 3, 1, 1, DataType::f16},
        // Deep enough for the tap-fast k order (four k tiles a channel group)
        // and a group count that is not one of the tile's multiples.
        {1, 256, 256, 112, 3, 1, 1, DataType::f16},
        {1, 512, 320, 112, 3, 1, 1, DataType::f16},
        // The same tile over the longer tap walks the route also covers.
        {1, 128, 128, 112, 5, 1, 1, DataType::f16},
        {1, 64, 64, 112, 7, 1, 1, DataType::f16},
        // The 1x1 route on its dense-GEMM pose: past the gate (m = 16384) and in
        // the short-K window, so the filter takes the transposed copy.
        {1, 256, 256, 128, 1, 1, 1, DataType::f16},
        // A narrow-N f32 pointwise: the f32 engine's short-K row, where N is
        // smaller than its 64-wide tile (EfficientNet's first project conv).
        {1, 32, 16, 112, 1, 1, 1, DataType::f32},
    };
    for (const Wide& w : cases) {
        ConvCase c;
        c.n = w.n;
        c.ic = w.ic;
        c.oc = w.oc;
        c.ih = c.iw = w.side;
        c.kh = c.kw = w.kh;
        c.sh = c.sw = w.sh;
        c.ph = c.pw = w.kh / 2;
        c.groups = w.groups;
        c.dtype = w.dtype;
        c.use_bias = true;
        run_case(c, "cuda_conv2d_wide_planes");
    }
}

NNOPS_TEST(cuda_conv2d_i8) {
    // The quantized route on CUDA: a pre-quantized u8/s8 activation against an
    // s8 HWIO filter, compared bit for bit with the CPU route.
    // Integer destinations are exact by construction (the accumulate is int32);
    // the dequantizing ones use the fp tolerance.
    struct I8Conv {
        int64_t n, ic, ih, iw, oc, kh, kw, sh, sw, dh, dw, ph, pw, groups;
        DataType adt, odt;
        bool bias, relu;
        uint64_t seed;
        bool cl = true;    // NHWC activation + HWIO filter
        int32_t zp_x = 999;  // 999 keeps the default; else an explicit value
        bool sym_w = false;  // all-zero per-channel weight zero points
        Epilogue epi{};      // a plain/Relu epilogue unless set below
        bool fp_bias = false; // an integer destination's f32 bias (fp_stage)
    };
    // The QDQ boundary: an integer destination takes the dequantize → epilogue →
    // requantize write-back, and its bias is f32.
    Epilogue qdq_epi;
    qdq_epi.qdq_scale = 0.011f;
    qdq_epi.qdq_zero_point = 5;
    qdq_epi.qdq_min = 0;
    qdq_epi.qdq_max = 255;
    qdq_epi.min_clip = -1.0f;
    qdq_epi.max_clip = 2.0f;
    qdq_epi.type = EpilogueActivateType::HardSwish;

    // Every (activation, destination) pair the quantized route resolves,
    // (NHWC activation + HWIO filter).
    const I8Conv cases[] = {
        // Isolation: s8 activation with a zero point of 0 and symmetric weights,
        // so the raw accumulate is the whole answer.
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, false, false, 77, true, 0, true},
        // Only the -zp_a·R_b[n] half is live (the weight zero points are zero).
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::s8, false, false, 79, true, 128, true},
        // Only the -(R_a[m] - K·zp_a)·zp_b[n] half is live (the activation zero
        // point is zero).
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, false, false, 78, true, 0, false},

        // IC/G a multiple of 16 so the vector A-fill runs.
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::s8, true, true, 111, true},
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, true, false, 113, true},
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::u8, true, true, 115, true},
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::u8, true, true, 117, true},
        {1, 16, 8, 8, 8, 1, 1, 1, 1, 1, 1, 0, 0, 1, DataType::u8, DataType::f32, true, true, 119, true},
        {1, 16, 8, 8, 8, 1, 1, 1, 1, 1, 1, 0, 0, 1, DataType::s8, DataType::f32, false, false, 121, true},
        {1, 16, 8, 8, 8, 3, 3, 2, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::f16, true, true, 123, true},
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 2, 1, 1, 1, 1, DataType::s8, DataType::f16, true, true, 125, true},
        // Groups split ICG to 8, so this one takes the scalar fill.
        {1, 16, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 2, DataType::u8, DataType::s8, true, true, 127, true},
        // Planes wider than the 64-pixel tile, on both fills: the per-pixel
        // activation sums are shared memory indexed by tile row.
        {1, 16, 16, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::s8, true, true, 133, true},
        {1, 16, 12, 12, 16, 3, 3, 1, 1, 1, 1, 1, 1, 2, DataType::u8, DataType::u8, true, true, 137, true},

        // And planes of thousands of pixels, for the same three reasons as the
        // fp wide-plane table.
        {1, 64, 112, 112, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::s8, true, true, 211, true},
        {1, 32, 224, 224, 32, 1, 1, 1, 1, 1, 1, 0, 0, 1, DataType::s8, DataType::f32, false, false, 213, true},

        // Depthwise-shaped groups (IC/G = OC/G = 1) stay on the quantized GEMM.
        {1, 16, 8, 8, 16, 3, 3, 1, 1, 1, 1, 1, 1, 16, DataType::s8, DataType::u8, true, true, 131, true},

        // s8 -> s8 (symmetric quantization) beyond the first cases' 8x8 tile:
        // 128 channels a CTA is the wide tile, OC = 24 misses the 16 B copy-out
        // unit and falls to the 4 B one, and the grouped one splits ICG to 16.
        {1, 128, 16, 16, 128, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, true, false, 301, true, 0, true},
        {1, 32, 32, 32, 24, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, true, true, 303, true, -6, false},
        {1, 32, 16, 16, 32, 3, 3, 1, 1, 1, 1, 1, 1, 2, DataType::s8, DataType::s8, true, false, 305, true, 0, false},
        {1, 64, 56, 56, 128, 1, 1, 1, 1, 1, 1, 0, 0, 1, DataType::s8, DataType::s8, true, false, 307, true, 0, true},

        // Planes small enough for the k reduction to be cut, so the split
        // reduce's plane sums and the per-split activation sums are what
        // produce the answer; the second one leaves through the dequant path.
        {1, 256, 14, 14, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, true, true, 311, true, 0, false},
        {1, 128, 7, 7, 128, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::f32, false, false, 313, true, 0, false},

        // The QDQ output boundary on an integer destination, with the f32 bias
        // the folded chain carries: both storage signs, a clip and a non-Relu
        // activation, and an oc tail that leaves the 16 B copy-out unit (the
        // scalar copy-out has to carry the required codes too).
        {1, 16, 8, 8, 24, 3, 3, 1, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::u8, true, false, 401, true, 128, false, qdq_epi, true},
        {1, 16, 8, 8, 32, 3, 3, 1, 1, 1, 1, 1, 1, 2, DataType::s8, DataType::s8, true, false, 403, true, 0, false, qdq_epi, true},

        // The folded graph's common shape: a plain epilogue, a uint8
        // destination, and the Conv bias left in f32 (ONNX keeps it there).
        // The MobileNetV2 divergence first showed up on exactly this pose at
        // 14x14x576, so it gets its own row at the model's geometry.
        {1, 576, 14, 14, 96, 1, 1, 1, 1, 1, 1, 0, 0, 1, DataType::u8, DataType::u8, true, false, 407, true, 126, false, Epilogue{}, true},
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const I8Conv& c = cases[ci];
        const int64_t icg = c.ic / c.groups;
        test::XorShift128 rng(c.seed);
        const int64_t an = c.n * c.ic * c.ih * c.iw;
        std::vector<uint8_t> a(static_cast<size_t>(an));
        for (auto& e : a) { e = static_cast<uint8_t>(rng.next_u64() & 0xFFu); }
        const int64_t wn = c.oc * icg * c.kh * c.kw;
        std::vector<int8_t> w(static_cast<size_t>(wn));
        for (auto& e : w) {
            e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127);
        }

        std::vector<float> w_s(static_cast<size_t>(c.oc));
        std::vector<int32_t> w_zp(static_cast<size_t>(c.oc));
        for (int64_t i = 0; i < c.oc; ++i) {
            w_s[static_cast<size_t>(i)] = 0.008f + 0.001f * float(i % 5);
            w_zp[static_cast<size_t>(i)] = c.sym_w ? 0 : int32_t(i % 7) - 3;
        }

        QuantParams qa;
        qa.scale = 0.0078125f;
        qa.zero_point = c.zp_x != 999 ? c.zp_x : (c.adt == DataType::u8 ? 128 : -6);
        QuantParams qw;
        qw.granularity = QuantGranularity::PerChannel;
        qw.scale_data = w_s.data();
        qw.zero_point_data = w_zp.data();
        qw.num_scales = c.oc;
        qw.scale = 0.008f;
        qw.zero_point = 0;
        QuantParams qc;
        qc.scale = 0.03f;
        qc.zero_point = c.odt == DataType::u8 ? 110 : 0;

        const bool int_out = c.odt == DataType::s32 || c.odt == DataType::s8 ||
                             c.odt == DataType::u8;
        const DataType bdt = int_out ? (c.fp_bias ? DataType::f32 : DataType::s32) : c.odt;
        std::vector<uint8_t> bias_bytes;
        if (c.bias) {
            bias_bytes.resize(static_cast<size_t>(c.oc) *
                              size_t(data_type_size(bdt)));
            for (int64_t i = 0; i < c.oc; ++i) {
                if (bdt == DataType::s32) {
                    reinterpret_cast<int32_t*>(bias_bytes.data())[i] =
                        int32_t(rng.next_u64() % 2001) - 1000;
                } else if (bdt == DataType::f16) {
                    reinterpret_cast<nnops::backend::cpu::half*>(
                        bias_bytes.data())[i] =
                        nnops::backend::cpu::float_to_half(
                            rng.next_float(-0.5f, 0.5f));
                } else {
                    reinterpret_cast<float*>(bias_bytes.data())[i] =
                        rng.next_float(-0.5f, 0.5f);
                }
            }
        }

        Conv2DAttributes attrs;
        attrs.kernel_size = {c.kh, c.kw};
        attrs.stride = {c.sh, c.sw};
        attrs.dilation = {c.dh, c.dw};
        attrs.padding = {c.ph, c.pw};
        attrs.groups = c.groups;
        attrs.output_dtype = c.odt;
        attrs.epilogue = c.epi;
        if (c.relu) { attrs.epilogue.type = EpilogueActivateType::Relu; }

        const auto view = [](const std::vector<int64_t>& sh, DataType dt,
                             void* d, TensorLayout lay,
                             const QuantParams& qp = {}) {
            return TensorView(std::span<const int64_t>(sh.data(), sh.size()), dt,
                              d, lay, qp);
        };
        const TensorLayout alay = TensorLayout::NHWC;
        const TensorLayout wlay = TensorLayout::HWIO;
        const std::vector<int64_t> ashape = {c.n, c.ih, c.iw, c.ic};
        const std::vector<int64_t> wshape = {c.kh, c.kw, icg, c.oc};

        TensorView av = view(ashape, c.adt, a.data(), alay, qa);
        TensorView wv = view(wshape, DataType::s8, w.data(), wlay, qw);
        TensorView biasv;
        std::vector<TensorView> ins = {av, wv};
        std::vector<TensorDesc> descs = {av.desc(), wv.desc()};
        if (c.bias) {
            biasv = view({c.oc}, bdt, bias_bytes.data(), TensorLayout::Dense);
            ins.push_back(biasv);
            descs.push_back(biasv.desc());
        }

        const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return conv2d_output_desc(at, d, o); }, descs).front();
        const auto call = [&](TensorView& o, std::span<const TensorView> i,
                              const ComputeContext& cctx) {
            const TensorView b = i.size() > 2 ? i[2] : TensorView{};
            return conv2d(attrs, o, i[0], i[1], b, cctx);
        };
        const std::vector<int64_t> odims(od.dims.begin(), od.dims.begin() + od.rank);
        int64_t on = 1;
        for (auto d : odims) { on *= d; }
        const size_t obytes = static_cast<size_t>(on) *
                              size_t(data_type_size(od.dtype));
        std::vector<uint8_t> out_cpu(obytes, 0);
        std::vector<uint8_t> out_dev(obytes, 0);
        TensorView cv = view(odims, od.dtype, out_cpu.data(), od.layout, qc);
        cpu_run_fn(call, cv, ins);

        CudaBuffer da(static_cast<size_t>(an)), dw(static_cast<size_t>(wn));
        da.upload(a.data(), a.size());
        dw.upload(w.data(), w.size());
        TensorView dav = view(ashape, c.adt, da.data(), alay, qa);
        TensorView dwv = view(wshape, DataType::s8, dw.data(), wlay, qw);
        CudaBuffer dbias;
        std::vector<TensorView> dins = {dav, dwv};
        if (c.bias) {
            dbias = CudaBuffer(bias_bytes.size());
            dbias.upload(bias_bytes.data(), bias_bytes.size());
            dins.push_back(view({c.oc}, bdt, dbias.data(), TensorLayout::Dense));
        }
        CudaBuffer dout(obytes);
        TensorView dcv = view(odims, od.dtype, dout.data(), od.layout, qc);
        // Twice: the automatic split-K rule, then a forced cut. The forced arm is
        // the one compared with the CPU below, and the two must agree with each
        // other on every shape -- not just the ones the heuristic picks.
        auto run_arm = [&](int forced) {
            nnops::detail::cuda_splitk.store(forced, std::memory_order_relaxed);
            dout.zero();
            cuda_run_fn(call, dcv, dins);
            dout.download(out_dev.data(), obytes);
        };
        run_arm(-1);
        std::vector<uint8_t> out_auto(out_dev);
        run_arm(3);
        nnops::detail::cuda_splitk.store(-1, std::memory_order_relaxed);
        NNOPS_EXPECT_TRUE(out_auto == out_dev);

        if (int_out) {
            if (std::memcmp(out_cpu.data(), out_dev.data(), obytes) != 0) {
                const size_t esz = size_t(data_type_size(od.dtype));
                const size_t n = obytes / esz;
                size_t bad = 0;
                while (bad < n &&
                       std::memcmp(out_cpu.data() + bad * esz,
                                   out_dev.data() + bad * esz, esz) == 0) {
                    ++bad;
                }
                char msg[512];
                const auto cpu_at = [&](size_t k) {
                    return od.dtype == DataType::s8 ? int(int8_t(out_cpu[k]))
                                                    : int(out_cpu[k]);
                };
                const auto cuda_at = [&](size_t k) {
                    return od.dtype == DataType::s8 ? int(int8_t(out_dev[k]))
                                                    : int(out_dev[k]);
                };
                int off = std::snprintf(msg, sizeof(msg),
                              "conv2d_i8 case %zu (cl=%d act=%d out=%d): elem %zu; "
                              "cpu:", ci, int(c.cl), int(c.adt), int(c.odt), bad);
                for (size_t k = 0; k < 8 && k < n; ++k) {
                    off += std::snprintf(msg + off, sizeof(msg) - size_t(off), " %d",
                                         od.dtype == DataType::s8
                                             ? int(int8_t(out_cpu[k]))
                                             : int(out_cpu[k]));
                }
                off += std::snprintf(msg + off, sizeof(msg) - size_t(off), " | cuda:");
                for (size_t k = 0; k < 8 && k < n; ++k) {
                    off += std::snprintf(msg + off, sizeof(msg) - size_t(off), " %d",
                                         cuda_at(k));
                }
                off += std::snprintf(msg + off, sizeof(msg) - size_t(off),
                                     " | at bad elem: cpu %d cuda %d", cpu_at(bad),
                                     cuda_at(bad));
                throw std::runtime_error(msg);
            }
            continue;
        }
        const size_t n = obytes / size_t(data_type_size(od.dtype));
        for (size_t i = 0; i < n; ++i) {
            float x = 0.0f, y = 0.0f;
            if (od.dtype == DataType::f16) {
                x = nnops::backend::cpu::half_to_float(
                    reinterpret_cast<const nnops::backend::cpu::half*>(
                        out_dev.data())[i]);
                y = nnops::backend::cpu::half_to_float(
                    reinterpret_cast<const nnops::backend::cpu::half*>(
                        out_cpu.data())[i]);
            } else {
                x = reinterpret_cast<const float*>(out_dev.data())[i];
                y = reinterpret_cast<const float*>(out_cpu.data())[i];
            }
            NNOPS_EXPECT_TRUE(std::fabs(x - y) <=
                              1e-4f * std::max(1.0f, std::fabs(y)));
        }
    }

    // An s32 destination has no Conv2D route on either backend (MatMul keeps it).
    {
        const int64_t ashape[] = {1, 8, 8, 4};   // NHWC [N, H, W, C]
        const int64_t wshape[] = {3, 3, 4, 6};
        std::vector<uint8_t> a(1 * 4 * 8 * 8, 1);
        std::vector<int8_t> w(6 * 4 * 3 * 3, 1);
        QuantParams qa;
        qa.scale = 0.01f;
        qa.zero_point = 128;
        QuantParams qw;
        qw.scale = 0.01f;
        qw.zero_point = 0;
        TensorView av(ashape, DataType::u8, a.data(), TensorLayout::NHWC, qa);
        TensorView wv(wshape, DataType::s8, w.data(), TensorLayout::HWIO, qw);
        const int64_t cshape[] = {1, 6, 6, 6};
        std::vector<int32_t> out(1 * 6 * 6 * 6, 0);
        TensorView cv(cshape, DataType::s32, out.data(), TensorLayout::NHWC);

        Conv2DAttributes attrs;
        attrs.kernel_size = {3, 3};
        attrs.padding = {1, 1};
        attrs.output_dtype = DataType::s32;
        NNOPS_EXPECT_EQ(conv2d(attrs, cv, av, wv, {}, cuda_context()),
                        Status::unsupported);
    }
}

/// The prepacked filter is the same bytes the gather would have produced, so
/// the packed call must be bit-identical to the raw one — not merely close. The
/// cases walk the packer's three tails: an oc block the tile only half fills, an
/// icg that does not divide a 16-byte run, and a group count that makes every
/// group one row wide.
NNOPS_TEST(cuda_conv2d_i8_packed_filter) {
    struct PackedCase {
        int64_t ic, ih, iw, oc, kh, kw, groups;
    };
    const PackedCase cases[] = {
        // ResNet's stem: three input channels, a 7x7 window, and a K that is
        // not a whole tile -- the blob's padded tail.
        {3, 224, 224, 64, 7, 7, 1},
        {64, 32, 32, 64, 3, 3, 1},
        {16, 8, 8, 40, 3, 3, 1},
        {8, 8, 8, 16, 3, 3, 8},
        {64, 16, 16, 128, 1, 1, 1},
        {24, 8, 8, 64, 3, 3, 1},
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const PackedCase& c = cases[ci];
        const int64_t icg = c.ic / c.groups;
        test::XorShift128 rng(311 + ci);

        const int64_t an = c.ic * c.ih * c.iw;
        std::vector<uint8_t> a(static_cast<size_t>(an));
        for (auto& e : a) { e = static_cast<uint8_t>(rng.next_u64() & 0xFFu); }
        const int64_t wn = c.oc * icg * c.kh * c.kw;
        std::vector<int8_t> w(static_cast<size_t>(wn));
        for (auto& e : w) { e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127); }

        std::vector<float> w_s(static_cast<size_t>(c.oc));
        std::vector<int32_t> w_zp(static_cast<size_t>(c.oc));
        for (int64_t i = 0; i < c.oc; ++i) {
            w_s[static_cast<size_t>(i)] = 0.008f + 0.001f * float(i % 5);
            w_zp[static_cast<size_t>(i)] = int32_t(i % 7) - 3;
        }
        QuantParams qa;
        qa.scale = 0.0078125f;
        qa.zero_point = 128;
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

        Conv2DAttributes attrs;
        attrs.kernel_size = {c.kh, c.kw};
        attrs.padding = {c.kh / 2, c.kw / 2};
        attrs.groups = c.groups;
        attrs.output_dtype = DataType::s8;

        const auto view = [](const std::vector<int64_t>& sh, DataType dt, void* d,
                             TensorLayout lay, const QuantParams& qp) {
            return TensorView(std::span<const int64_t>(sh.data(), sh.size()), dt, d, lay, qp);
        };
        const std::vector<int64_t> ashape = {1, c.ih, c.iw, c.ic};
        const std::vector<int64_t> wshape = {c.kh, c.kw, icg, c.oc};
        TensorView av = view(ashape, DataType::u8, nullptr, TensorLayout::NHWC, qa);
        TensorView wv = view(wshape, DataType::s8, nullptr, TensorLayout::HWIO, qw);
        const std::vector<TensorDesc> descs = {av.desc(), wv.desc()};
        const TensorDesc od = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return conv2d_output_desc(at, d, o); }, descs).front();
        const std::vector<int64_t> odims(od.dims.begin(), od.dims.begin() + od.rank);
        int64_t on = 1;
        for (auto d : odims) { on *= d; }

        CudaBuffer da(static_cast<size_t>(an)), dw(static_cast<size_t>(wn));
        da.upload(a.data(), a.size());
        dw.upload(w.data(), w.size());
        TensorView dav = view(ashape, DataType::u8, da.data(), TensorLayout::NHWC, qa);
        TensorView dwv = view(wshape, DataType::s8, dw.data(), TensorLayout::HWIO, qw);

        // The raw arm, then the two-step pack and the same call over the blob.
        CudaBuffer draw(static_cast<size_t>(on));
        draw.zero();
        TensorView drawv = view(odims, DataType::s8, draw.data(), od.layout, qc);
        conv2d(attrs, drawv, dav, dwv, {}, cuda_context());

        TensorDesc qd;
        NNOPS_EXPECT_EQ(conv2d_prepack_weight_desc(attrs, dwv, std::nullopt, cuda_context(), qd),
                        Status::ok);
        NNOPS_EXPECT_TRUE(qd.rank == 2);
        NNOPS_EXPECT_TRUE(qd.layout == TensorLayout::PackedHWIOCuda);
        NNOPS_EXPECT_EQ(qd.dims[0], c.oc);
        CudaBuffer dblob(static_cast<size_t>(qd.numel()));
        const std::vector<int64_t> bshape = {qd.dims[0], qd.dims[1]};
        TensorView bv = view(bshape, DataType::s8, dblob.data(), qd.layout, qw);
        NNOPS_EXPECT_EQ(conv2d_prepack_weight(attrs, dwv, bv, cuda_context()), Status::ok);
        NNOPS_CUDA_CHECK(cudaDeviceSynchronize());

        CudaBuffer dpacked(static_cast<size_t>(on));
        dpacked.zero();
        TensorView dpackedv = view(odims, DataType::s8, dpacked.data(), od.layout, qc);
        conv2d(attrs, dpackedv, dav, bv, {}, cuda_context());

        std::vector<int8_t> raw(static_cast<size_t>(on)), packed(static_cast<size_t>(on));
        draw.download(raw.data(), raw.size());
        dpacked.download(packed.data(), packed.size());
        if (std::memcmp(raw.data(), packed.data(), raw.size()) != 0) {
            size_t bad = 0;
            while (bad < raw.size() && raw[bad] == packed[bad]) { ++bad; }
            char msg[512];
            std::snprintf(msg, sizeof(msg),
                          "conv2d_i8 packed case %zu (ic=%lld oc=%lld g=%lld k%lldx%lld): "
                          "elem %zu of %zu; raw %d packed %d",
                          ci, (long long)c.ic, (long long)c.oc, (long long)c.groups,
                          (long long)c.kh, (long long)c.kw, bad, raw.size(), int(raw[bad]),
                          int(packed[bad]));
            throw std::runtime_error(msg);
        }
    }
}

/// The quantized depthwise route against the quantized GEMM it replaced. Both
/// accumulate the same int32 — the GEMM through its zero-point compensation,
/// this kernel per channel vector — and share the epilogue arithmetic, so the
/// two CUDA arms must agree byte for byte. The CPU twin dequantizes the filter
/// and accumulates in f32, so its codes are allowed one step of difference.
NNOPS_TEST(cuda_conv2d_i8_depthwise) {
    // The quantized depthwise route against the quantized GEMM it replaced, and
    // both against a naive reference. The two CUDA routes accumulate the same
    // int32 — the GEMM through its zero-point compensation, this kernel per
    // channel vector — and share the epilogue arithmetic, so they must agree
    // byte for byte. The reference pins the padding rule: a tap outside the
    // window contributes nothing, which is what a padded activation equal to
    // the zero point means.
    struct DwCase {
        int64_t n, c, ih, iw, k, sh, sw, dh, dw, ph, pw;
        DataType adt, odt;
        bool bias, relu;
        uint64_t seed;
        int32_t zp_x;
        Epilogue epi{};
    };
    Epilogue qdq_epi;
    qdq_epi.qdq_scale = 0.011f;
    qdq_epi.qdq_zero_point = 5;
    qdq_epi.qdq_min = 0;
    qdq_epi.qdq_max = 255;
    qdq_epi.min_clip = -2.0f;
    qdq_epi.max_clip = 3.0f;
    qdq_epi.type = EpilogueActivateType::Relu;

    const DwCase cases[] = {
        // Channel widths that pick each vector: 16 (16 B), 24 and 8 (8 B), 12
        // and 20 (4 B), 7 (the scalar script). Both storage signs.
        {1, 16, 8, 8, 3, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::u8, true, true, 11, 128},
        {1, 16, 8, 8, 3, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, false, false, 12, 0},
        {1, 24, 9, 9, 3, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::s8, true, false, 13, 128},
        {1, 12, 7, 7, 3, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::u8, true, true, 14, -3},
        {1, 20, 7, 7, 3, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::u8, true, true, 14, -3},
        {1, 8, 7, 7, 3, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::u8, true, true, 14, -3},
        {1, 7, 7, 7, 3, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::s8, true, false, 20, 0},
        // Stride 2, then dilation 2.
        {1, 32, 11, 11, 3, 2, 2, 1, 1, 1, 1, DataType::u8, DataType::u8, true, false, 15, 120},
        {1, 32, 10, 10, 3, 1, 1, 2, 2, 2, 2, DataType::s8, DataType::s8, true, true, 16, 0},
        // 1x1 and 5x5 taps.
        {1, 16, 6, 6, 1, 1, 1, 1, 1, 0, 0, DataType::u8, DataType::u8, true, true, 17, 128},
        {1, 16, 9, 9, 5, 1, 1, 1, 1, 2, 2, DataType::u8, DataType::s8, false, false, 18, 110},
        // The dequantizing stores.
        {1, 16, 8, 8, 3, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::f32, true, true, 21, 128},
        {1, 16, 8, 8, 3, 1, 1, 1, 1, 1, 1, DataType::s8, DataType::f16, false, false, 22, 0},
        // The folded QDQ boundary on an integer destination, whose bias the
        // Depthwise contract makes f32.
        {1, 16, 8, 8, 3, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::u8, true, false, 23, 128,
         qdq_epi},
        // A real layer's geometry: 64 channels on a 56x56 plane.
        {1, 64, 56, 56, 3, 1, 1, 1, 1, 1, 1, DataType::u8, DataType::u8, true, true, 24, 124},
    };

    const auto view = [](const std::vector<int64_t>& sh, DataType dt, void* d, TensorLayout lay,
                         const QuantParams& qp) {
        return TensorView(std::span<const int64_t>(sh.data(), sh.size()), dt, d, lay, qp);
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const DwCase& c = cases[ci];
        test::XorShift128 rng(c.seed);
        const int64_t an = c.n * c.ih * c.iw * c.c;
        std::vector<uint8_t> a(static_cast<size_t>(an));
        for (auto& e : a) {
            e = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        }
        const int64_t wn = c.c * c.k * c.k;
        std::vector<int8_t> w(static_cast<size_t>(wn));
        for (auto& e : w) {
            e = static_cast<int8_t>(int32_t(rng.next_u64() % 255) - 127);
        }
        std::vector<float> w_s(static_cast<size_t>(c.c));
        std::vector<int32_t> w_zp(static_cast<size_t>(c.c));
        for (int64_t i = 0; i < c.c; ++i) {
            w_s[static_cast<size_t>(i)] = 0.008f + 0.001f * float(i % 5);
            w_zp[static_cast<size_t>(i)] = int32_t(i % 5) - 2;
        }

        QuantParams qa;
        qa.scale = 0.0078125f;
        qa.zero_point = c.zp_x;
        QuantParams qw;
        qw.granularity = QuantGranularity::PerChannel;
        qw.scale_data = w_s.data();
        qw.zero_point_data = w_zp.data();
        qw.num_scales = c.c;
        qw.scale = 0.008f;
        qw.zero_point = 0;
        QuantParams qc;
        qc.scale = 0.03f;
        qc.zero_point = c.odt == DataType::u8 ? 110 : 0;

        const bool int_out = c.odt == DataType::s8 || c.odt == DataType::u8;
        const DataType bdt = int_out ? DataType::f32 : c.odt;
        std::vector<uint8_t> bias_bytes;
        if (c.bias) {
            bias_bytes.resize(static_cast<size_t>(c.c) * size_t(data_type_size(bdt)));
            for (int64_t i = 0; i < c.c; ++i) {
                if (bdt == DataType::f16) {
                    reinterpret_cast<nnops::backend::cpu::half*>(bias_bytes.data())[i] =
                        nnops::backend::cpu::float_to_half(rng.next_float(-0.5f, 0.5f));
                } else {
                    reinterpret_cast<float*>(bias_bytes.data())[i] =
                        rng.next_float(-0.5f, 0.5f);
                }
            }
        }

        Conv2DAttributes attrs;
        attrs.kernel_size = {c.k, c.k};
        attrs.stride = {c.sh, c.sw};
        attrs.dilation = {c.dh, c.dw};
        attrs.padding = {c.ph, c.pw};
        attrs.groups = c.c;
        attrs.output_dtype = c.odt;
        attrs.epilogue = c.epi;
        if (c.relu) {
            attrs.epilogue.type = EpilogueActivateType::Relu;
        }

        const std::vector<int64_t> ashape = {c.n, c.ih, c.iw, c.c};
        const std::vector<int64_t> wshape = {c.k, c.k, 1, c.c};
        std::vector<TensorView> ins = {
            view(ashape, c.adt, a.data(), TensorLayout::NHWC, qa),
            view(wshape, DataType::s8, w.data(), TensorLayout::HWIO, qw)};
        std::vector<TensorDesc> descs = {ins[0].desc(), ins[1].desc()};
        if (c.bias) {
            ins.push_back(
                view({c.c}, bdt, bias_bytes.data(), TensorLayout::Dense, QuantParams{}));
            descs.push_back(ins.back().desc());
        }
        const TensorDesc od =
            desc_one(attrs,
                     [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) {
                         return conv2d_output_desc(at, d, o);
                     },
                     descs)
                .front();
        const std::vector<int64_t> odims(od.dims.begin(), od.dims.begin() + od.rank);
        int64_t on = 1;
        for (auto d : odims) {
            on *= d;
        }
        const size_t obytes = static_cast<size_t>(on) * size_t(data_type_size(od.dtype));

        const auto run = [&](void* out, ConvAlgorithm algorithm, const ComputeContext& cctx) {
            Conv2DAttributes at = attrs;
            at.algorithm = algorithm;
            TensorView o = view(odims, od.dtype, out, od.layout, qc);
            const TensorView b = ins.size() > 2 ? ins[2] : TensorView{};
            return conv2d(at, o, ins[0], ins[1], b, cctx);
        };

        CudaBuffer da(static_cast<size_t>(an)), dw(static_cast<size_t>(wn));
        da.upload(a.data(), a.size());
        dw.upload(w.data(), w.size());
        ins[0] = view(ashape, c.adt, da.data(), TensorLayout::NHWC, qa);
        ins[1] = view(wshape, DataType::s8, dw.data(), TensorLayout::HWIO, qw);
        CudaBuffer dbias;
        if (c.bias) {
            dbias = CudaBuffer(bias_bytes.size());
            dbias.upload(bias_bytes.data(), bias_bytes.size());
            ins[2] = view({c.c}, bdt, dbias.data(), TensorLayout::Dense, QuantParams{});
        }
        std::vector<uint8_t> out_gemm(obytes, 0);
        std::vector<uint8_t> out_dw(obytes, 0);
        CudaBuffer dgemm(obytes), ddw(obytes);
        NNOPS_EXPECT_EQ(run(dgemm.data(), ConvAlgorithm::ImplicitGemm, cuda_context()),
                        Status::ok);
        NNOPS_EXPECT_EQ(run(ddw.data(), ConvAlgorithm::Depthwise, cuda_context()), Status::ok);
        NNOPS_CUDA_CHECK(cudaDeviceSynchronize());
        dgemm.download(out_gemm.data(), obytes);
        ddw.download(out_dw.data(), obytes);

        if (out_gemm != out_dw) {
            size_t bad = 0;
            while (bad < obytes && out_gemm[bad] == out_dw[bad]) {
                ++bad;
            }
            char msg[512];
            std::snprintf(msg, sizeof(msg),
                          "conv2d_i8 depthwise case %zu (c=%lld k%lld stride %lld): byte %zu; "
                          "gemm %d depthwise %d",
                          ci, (long long)c.c, (long long)c.k, (long long)c.sh, bad,
                          int(out_gemm[bad]), int(out_dw[bad]));
            throw std::runtime_error(msg);
        }

        // The naive reference: the accumulate over the taps inside the window,
        // the dequantizing store's f32 epilogue, then the requant.
        const int64_t OH = od.dims[od.rank - 3];
        const int64_t OW = od.dims[od.rank - 2];
        const size_t n = obytes / size_t(data_type_size(od.dtype));
        for (size_t i = 0; i < n; ++i) {
            const int64_t ch = int64_t(i) % c.c;
            const int64_t rest = int64_t(i) / c.c;
            const int64_t ow = rest % OW;
            const int64_t oh = (rest / OW) % OH;
            int64_t acc = 0;
            for (int64_t kh = 0; kh < c.k; ++kh) {
                const int64_t ih = oh * c.sh + kh * c.dh - c.ph;
                if (ih < 0 || ih >= c.ih) {
                    continue;
                }
                for (int64_t kw = 0; kw < c.k; ++kw) {
                    const int64_t iw = ow * c.sw + kw * c.dw - c.pw;
                    if (iw < 0 || iw >= c.iw) {
                        continue;
                    }
                    const size_t xi = size_t((ih * c.iw + iw) * c.c + ch);
                    const size_t wi = size_t((kh * c.k + kw) * c.c + ch);
                    const int32_t xa =
                        c.adt == DataType::s8
                            ? int32_t(reinterpret_cast<const int8_t*>(a.data())[xi])
                            : int32_t(a[xi]);
                    acc += (xa - c.zp_x) * (int32_t(w[wi]) - w_zp[size_t(ch)]);
                }
            }
            float f = float(acc) * (qa.scale * w_s[size_t(ch)]);
            if (c.bias) {
                f += bdt == DataType::f16
                         ? nnops::backend::cpu::half_to_float(
                               reinterpret_cast<const nnops::backend::cpu::half*>(
                                   bias_bytes.data())[ch])
                         : reinterpret_cast<const float*>(bias_bytes.data())[ch];
            }
            f = nnops::apply_epilogue(attrs.epilogue, f);
            if (int_out) {
                const bool u8_dst = od.dtype == DataType::u8;
                float q = std::nearbyintf(f * (1.0f / qc.scale)) + float(qc.zero_point);
                q = std::min(std::max(q, u8_dst ? 0.0f : -128.0f), u8_dst ? 255.0f : 127.0f);
                const int x = od.dtype == DataType::s8
                                  ? int(reinterpret_cast<const int8_t*>(out_dw.data())[i])
                                  : int(out_dw[i]);
                NNOPS_EXPECT_TRUE(std::abs(x - int(q)) <= 1);
                continue;
            }
            float y = 0.0f;
            if (od.dtype == DataType::f16) {
                y = nnops::backend::cpu::half_to_float(
                    reinterpret_cast<const nnops::backend::cpu::half*>(out_dw.data())[i]);
                f = nnops::backend::cpu::half_to_float(
                    nnops::backend::cpu::float_to_half(f));
            } else {
                y = reinterpret_cast<const float*>(out_dw.data())[i];
            }
            NNOPS_EXPECT_TRUE(std::fabs(f - y) <= 1e-4f * std::max(1.0f, std::fabs(f)));
        }
    }
}

#endif  // NNOPS_HAS_CUDA
