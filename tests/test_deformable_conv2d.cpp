/// @file test_deformable_conv2d.cpp
/// @brief DeformableConv2D tests (CPU and CUDA, f32/f16).
///
/// Starts from the ONNX DeformConv backend-test cases (basic with and without
/// padding, mask + bias, multiple offset groups) transposed into nnops'
/// channel-last convention, then sweeps groups/offset_groups, asymmetric
/// padding, stride/dilation, epilogue and add_to against a scalar reference
/// that follows the ONNX reference implementation.

#include "nnops/ops/deformable_conv2d.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#ifdef NNOPS_HAS_CUDA
#include "common/cuda_test_helper.hpp"
#include "common/cuda_general_helpers.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <thread>
#include <vector>

using namespace nnops;

namespace {

thread_local int tls_worker_id = 0;

TensorDesc nhwc_desc(int64_t N, int64_t H, int64_t W, int64_t C, DataType dt = DataType::f32)
{
    TensorDesc d;
    d.rank = 4;
    d.dims = {N, H, W, C};
    d.layout = TensorLayout::NHWC;
    d.dtype = dt;
    return d;
}

TensorDesc hwio_desc(int64_t KH, int64_t KW, int64_t ICG, int64_t OC, DataType dt = DataType::f32)
{
    TensorDesc d;
    d.rank = 4;
    d.dims = {KH, KW, ICG, OC};
    d.layout = TensorLayout::HWIO;
    d.dtype = dt;
    return d;
}

TensorDesc bias_desc(int64_t OC, DataType dt = DataType::f32)
{
    TensorDesc d;
    d.rank = 1;
    d.dims = {OC};
    d.layout = TensorLayout::Dense;
    d.dtype = dt;
    return d;
}

/// NCHW -> NHWC element order.
std::vector<float> to_nhwc(const std::vector<float>& x, int64_t N, int64_t C, int64_t H,
                           int64_t W)
{
    std::vector<float> out(x.size());
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t w = 0; w < W; ++w) {
                for (int64_t c = 0; c < C; ++c) {
                    out[static_cast<size_t>(((n * H + h) * W + w) * C + c)] =
                        x[static_cast<size_t>(((n * C + c) * H + h) * W + w)];
                }
            }
        }
    }
    return out;
}

/// Run the operator on f32 NHWC data; returns the output (empty on error) and
/// status through st.
Status run_dcn_f32(const DeformableConv2DAttributes& attrs, int64_t N, int64_t IH, int64_t IW,
                   int64_t IC, int64_t KH, int64_t KW, int64_t OC, int64_t OH, int64_t OW,
                   const std::vector<float>& x, const std::vector<float>& w,
                   const std::vector<float>& off, const std::vector<float>& bias,
                   const std::vector<float>& mask, std::vector<float>& out)
{
    const int64_t G = attrs.groups;
    const int64_t OG = attrs.offset_groups;
    const int64_t karea = KH * KW;
    TensorDesc xd = nhwc_desc(N, IH, IW, IC);
    TensorDesc wd = hwio_desc(KH, KW, IC / G, OC);
    TensorDesc od = nhwc_desc(N, OH, OW, 2 * OG * karea);
    TensorDesc bd = bias.empty() ? TensorDesc{} : bias_desc(OC);
    TensorDesc md = mask.empty() ? TensorDesc{} : nhwc_desc(N, OH, OW, OG * karea);
    TensorDesc outd;
    const Status st = deformable_conv2d_output_desc(attrs, xd, wd, od, bd, md, outd);
    if (!is_ok(st)) {
        return st;
    }
    out.assign(static_cast<size_t>(outd.numel()), 0.0f);

    const int64_t xshape[] = {N, IH, IW, IC};
    const int64_t wshape[] = {KH, KW, IC / G, OC};
    const int64_t oshape[] = {N, OH, OW, 2 * OG * karea};
    const int64_t mshape[] = {N, OH, OW, OG * karea};
    const int64_t bshape[] = {OC};
    const int64_t yshape[] = {N, OH, OW, OC};
    TensorView xv(xshape, DataType::f32, const_cast<float*>(x.data()), TensorLayout::NHWC);
    TensorView wv(wshape, DataType::f32, const_cast<float*>(w.data()), TensorLayout::HWIO);
    TensorView ov(oshape, DataType::f32, const_cast<float*>(off.data()), TensorLayout::NHWC);
    TensorView bv = bias.empty()
                        ? TensorView{}
                        : TensorView(bshape, DataType::f32, const_cast<float*>(bias.data()),
                                     TensorLayout::Dense);
    TensorView mv = mask.empty()
                        ? TensorView{}
                        : TensorView(mshape, DataType::f32, const_cast<float*>(mask.data()),
                                     TensorLayout::NHWC);
    TensorView yv(yshape, DataType::f32, out.data(), TensorLayout::NHWC);
    return deformable_conv2d(attrs, yv, xv, wv, ov, bv, mv);
}

/// Scalar f32 reference for the ONNX DeformConv formula on NHWC buffers,
/// WITHOUT epilogue/add_to (callers post-process); bias is added.
std::vector<float> dcn_ref(const DeformableConv2DAttributes& attrs, int64_t N, int64_t IH,
                           int64_t IW, int64_t IC, int64_t KH, int64_t KW, int64_t OC,
                           int64_t OH, int64_t OW, const std::vector<float>& x,
                           const std::vector<float>& w, const std::vector<float>& off,
                           const std::vector<float>& bias, const std::vector<float>& mask)
{
    const int64_t G = attrs.groups;
    const int64_t OG = attrs.offset_groups;
    const int64_t karea = KH * KW;
    const int64_t ICG = IC / G;
    const int64_t OCG = OC / G;
    const int64_t IC_per_og = IC / OG;
    const int64_t SH = attrs.stride[0], SW = attrs.stride[1];
    const int64_t DH = attrs.dilation[0], DW = attrs.dilation[1];
    const bool explicit_pad = attrs.padding_begin[0] != 0 || attrs.padding_begin[1] != 0 ||
                              attrs.padding_end[0] != 0 || attrs.padding_end[1] != 0;
    const int64_t PH = explicit_pad ? attrs.padding_begin[0] : attrs.padding[0];
    const int64_t PW = explicit_pad ? attrs.padding_begin[1] : attrs.padding[1];

    std::vector<float> y(static_cast<size_t>(N * OH * OW * OC), 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t oh = 0; oh < OH; ++oh) {
            for (int64_t ow = 0; ow < OW; ++ow) {
                for (int64_t g = 0; g < G; ++g) {
                    for (int64_t ocl = 0; ocl < OCG; ++ocl) {
                        const int64_t oc = g * OCG + ocl;
                        float sum = bias.empty() ? 0.0f : bias[static_cast<size_t>(oc)];
                        for (int64_t t = 0; t < karea; ++t) {
                            const int64_t kh = t / KW;
                            const int64_t kw = t % KW;
                            for (int64_t icl = 0; icl < ICG; ++icl) {
                                const int64_t gic = g * ICG + icl;
                                const int64_t og = gic / IC_per_og;
                                const int64_t ch = og * karea + t;
                                const int64_t obase =
                                    static_cast<size_t>(((n * OH + oh) * OW + ow) * (2 * OG * karea));
                                const float dy = off[static_cast<size_t>(obase + ch * 2)];
                                const float dx = off[static_cast<size_t>(obase + ch * 2 + 1)];
                                const float yf = static_cast<float>(oh * SH - PH + kh * DH) + dy;
                                const float xf = static_cast<float>(ow * SW - PW + kw * DW) + dx;
                                float sample = 0.0f;
                                if (std::isfinite(yf) && std::isfinite(xf) &&
                                    std::fabs(yf) < 1.0e8f && std::fabs(xf) < 1.0e8f) {
                                    const float fy = std::floor(yf), fx = std::floor(xf);
                                    const int64_t y0 = static_cast<int64_t>(fy);
                                    const int64_t x0 = static_cast<int64_t>(fx);
                                    const int64_t y1 = y0 + 1, x1 = x0 + 1;
                                    const float ly = yf - fy, lx = xf - fx;
                                    const float hy = 1.0f - ly, hx = 1.0f - lx;
                                    auto add_corner = [&](int64_t yy, int64_t xx, float wt) {
                                        if (yy < 0 || yy >= IH || xx < 0 || xx >= IW) {
                                            return;
                                        }
                                        const size_t idx =
                                            static_cast<size_t>(((n * IH + yy) * IW + xx) * IC + gic);
                                        sample += wt * x[idx];
                                    };
                                    add_corner(y0, x0, hy * hx);
                                    add_corner(y0, x1, hy * lx);
                                    add_corner(y1, x0, ly * hx);
                                    add_corner(y1, x1, ly * lx);
                                }
                                if (!mask.empty()) {
                                    const size_t midx = static_cast<size_t>(
                                        ((n * OH + oh) * OW + ow) * (OG * karea) + ch);
                                    sample *= mask[midx];
                                }
                                const float wv = w[static_cast<size_t>((t * ICG + icl) * OC + oc)];
                                sum += sample * wv;
                            }
                        }
                        y[static_cast<size_t>(((n * OH + oh) * OW + ow) * OC + oc)] = sum;
                    }
                }
            }
        }
    }
    return y;
}

std::vector<float> make_vec(int64_t n, uint32_t seed, float lo, float hi)
{
    std::vector<float> v(static_cast<size_t>(n));
    uint32_t s = seed;
    for (int64_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = static_cast<float>(s >> 8) * (1.0f / 16777216.0f);
        v[static_cast<size_t>(i)] = lo + (hi - lo) * u;
    }
    return v;
}

int64_t out_size(int64_t in, int64_t k, int64_t s, int64_t d, int64_t pb, int64_t pe)
{
    return (in + pb + pe - (d * (k - 1) + 1)) / s + 1;
}

void check_problem(const DeformableConv2DAttributes& attrs, int64_t N, int64_t IH, int64_t IW,
                   int64_t IC, int64_t KH, int64_t KW, int64_t OC, bool has_bias,
                   bool has_mask)
{
    const int64_t G = attrs.groups;
    const int64_t OG = attrs.offset_groups;
    const int64_t karea = KH * KW;
    const bool explicit_pad = attrs.padding_begin[0] != 0 || attrs.padding_begin[1] != 0 ||
                              attrs.padding_end[0] != 0 || attrs.padding_end[1] != 0;
    const int64_t pt = explicit_pad ? attrs.padding_begin[0] : attrs.padding[0];
    const int64_t pl = explicit_pad ? attrs.padding_begin[1] : attrs.padding[1];
    const int64_t pb = explicit_pad ? attrs.padding_end[0] : attrs.padding[0];
    const int64_t pr = explicit_pad ? attrs.padding_end[1] : attrs.padding[1];
    const int64_t OH = out_size(IH, KH, attrs.stride[0], attrs.dilation[0], pt, pb);
    const int64_t OW = out_size(IW, KW, attrs.stride[1], attrs.dilation[1], pl, pr);
    if (OH <= 0 || OW <= 0) {
        return;
    }

    auto x = make_vec(N * IH * IW * IC, 11, -1.0f, 1.0f);
    auto w = make_vec(KH * KW * (IC / G) * OC, 22, -0.8f, 0.8f);
    auto off = make_vec(N * OH * OW * 2 * OG * karea, 33, -1.4f, 1.4f);
    auto bias = has_bias ? make_vec(OC, 44, -0.5f, 0.5f) : std::vector<float>{};
    auto mask = has_mask ? make_vec(N * OH * OW * OG * karea, 55, 0.1f, 1.3f)
                         : std::vector<float>{};

    std::vector<float> out;
    const Status st = run_dcn_f32(attrs, N, IH, IW, IC, KH, KW, OC, OH, OW, x, w, off, bias,
                                  mask, out);
    NNOPS_EXPECT_TRUE(is_ok(st));
    const auto ref = dcn_ref(attrs, N, IH, IW, IC, KH, KW, OC, OH, OW, x, w, off, bias, mask);
    NNOPS_EXPECT_EQ(ref.size(), out.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        const float tol = 1e-4f * std::max(1.0f, std::fabs(ref[i]));
        NNOPS_EXPECT_NEAR(out[i], ref[i], tol);
    }
}

}  // namespace

// ============================================================
// ONNX DeformConv backend-test cases, in NHWC order
// ============================================================

NNOPS_TEST(deform_conv2d_onnx_basic_padding) {
    // X 1x1x3x3 arange(9), W 1x1x2x2 ones, pads=[1,1,1,1].
    // offset NCHW [1,8,4,4], offset[0,0,0,0]=0.5, offset[0,5,1,2]=-0.1.
    const int64_t N = 1, IH = 3, IW = 3, IC = 1, KH = 2, KW = 2, OC = 1, OH = 4, OW = 4;
    std::vector<float> x_nchw(9);
    for (int i = 0; i < 9; ++i) { x_nchw[static_cast<size_t>(i)] = static_cast<float>(i); }
    auto x = x_nchw;  // C = 1, NCHW == NHWC element order
    std::vector<float> w(4, 1.0f);
    std::vector<float> off_nchw(8 * 4 * 4, 0.0f);
    off_nchw[0 * 16 + 0 * 4 + 0] = 0.5f;
    off_nchw[5 * 16 + 1 * 4 + 2] = -0.1f;
    auto off = to_nhwc(off_nchw, 1, 8, 4, 4);

    DeformableConv2DAttributes attrs;
    attrs.kernel_size = {2, 2};
    attrs.padding_begin = {1, 1};
    attrs.padding_end = {1, 1};
    std::vector<float> out;
    NNOPS_EXPECT_TRUE(is_ok(run_dcn_f32(attrs, N, IH, IW, IC, KH, KW, OC, OH, OW, x, w, off,
                                        {}, {}, out)));
    const float expected[16] = {
        0.0f, 1.0f, 3.0f, 2.0f,
        3.0f, 8.0f, 11.9f, 7.0f,
        9.0f, 20.0f, 24.0f, 13.0f,
        6.0f, 13.0f, 15.0f, 8.0f,
    };
    for (int i = 0; i < 16; ++i) {
        NNOPS_EXPECT_NEAR(out[static_cast<size_t>(i)], expected[i], 1e-4f);
    }
}

NNOPS_TEST(deform_conv2d_onnx_basic_no_padding) {
    // Same X/W, pads=0, output 2x2; offset[0,0,0,0]=0.5, offset[0,5,0,1]=-0.1.
    const int64_t N = 1, IH = 3, IW = 3, IC = 1, KH = 2, KW = 2, OC = 1, OH = 2, OW = 2;
    std::vector<float> x(9);
    for (int i = 0; i < 9; ++i) { x[static_cast<size_t>(i)] = static_cast<float>(i); }
    std::vector<float> w(4, 1.0f);
    std::vector<float> off_nchw(8 * 2 * 2, 0.0f);
    off_nchw[0 * 4 + 0 * 2 + 0] = 0.5f;
    off_nchw[5 * 4 + 0 * 2 + 1] = -0.1f;
    auto off = to_nhwc(off_nchw, 1, 8, 2, 2);

    DeformableConv2DAttributes attrs;
    attrs.kernel_size = {2, 2};
    std::vector<float> out;
    NNOPS_EXPECT_TRUE(is_ok(run_dcn_f32(attrs, N, IH, IW, IC, KH, KW, OC, OH, OW, x, w, off,
                                        {}, {}, out)));
    const float expected[4] = {9.5f, 11.9f, 20.0f, 24.0f};
    for (int i = 0; i < 4; ++i) {
        NNOPS_EXPECT_NEAR(out[static_cast<size_t>(i)], expected[i], 1e-4f);
    }
}

NNOPS_TEST(deform_conv2d_onnx_mask_bias) {
    const int64_t N = 1, IH = 3, IW = 3, IC = 1, KH = 2, KW = 2, OC = 1, OH = 2, OW = 2;
    std::vector<float> x(9);
    for (int i = 0; i < 9; ++i) { x[static_cast<size_t>(i)] = static_cast<float>(i); }
    std::vector<float> w(4, 1.0f);
    std::vector<float> bias = {1.0f};
    std::vector<float> off_nchw(8 * 2 * 2, 0.0f);
    off_nchw[0 * 4 + 0 * 2 + 0] = 0.5f;
    off_nchw[5 * 4 + 0 * 2 + 1] = -0.1f;
    auto off = to_nhwc(off_nchw, 1, 8, 2, 2);
    std::vector<float> mask_nchw(4 * 2 * 2, 1.0f);
    mask_nchw[2 * 4 + 1 * 2 + 1] = 0.2f;  // mask[0,2,1,1]
    auto mask = to_nhwc(mask_nchw, 1, 4, 2, 2);

    DeformableConv2DAttributes attrs;
    attrs.kernel_size = {2, 2};
    std::vector<float> out;
    NNOPS_EXPECT_TRUE(is_ok(run_dcn_f32(attrs, N, IH, IW, IC, KH, KW, OC, OH, OW, x, w, off,
                                        bias, mask, out)));
    const float expected[4] = {10.5f, 12.9f, 21.0f, 19.4f};
    for (int i = 0; i < 4; ++i) {
        NNOPS_EXPECT_NEAR(out[static_cast<size_t>(i)], expected[i], 1e-4f);
    }
}

NNOPS_TEST(deform_conv2d_onnx_multiple_offset_groups) {
    // X channels: arange(9) and arange(8,-1,-1); W ones (1,2,2,2); offset_group=2.
    const int64_t N = 1, IH = 3, IW = 3, IC = 2, KH = 2, KW = 2, OC = 1, OH = 2, OW = 2;
    std::vector<float> x_nchw(2 * 9);
    for (int i = 0; i < 9; ++i) {
        x_nchw[static_cast<size_t>(0 * 9 + i)] = static_cast<float>(i);
        x_nchw[static_cast<size_t>(1 * 9 + i)] = static_cast<float>(8 - i);
    }
    auto x = to_nhwc(x_nchw, 1, 2, 3, 3);
    std::vector<float> w(2 * 2 * 2, 1.0f);
    std::vector<float> off_nchw(16 * 2 * 2, 0.0f);
    off_nchw[0 * 4 + 0 * 2 + 0] = 0.5f;
    off_nchw[13 * 4 + 0 * 2 + 1] = -0.1f;
    auto off = to_nhwc(off_nchw, 1, 16, 2, 2);

    DeformableConv2DAttributes attrs;
    attrs.kernel_size = {2, 2};
    attrs.offset_groups = 2;
    std::vector<float> out;
    NNOPS_EXPECT_TRUE(is_ok(run_dcn_f32(attrs, N, IH, IW, IC, KH, KW, OC, OH, OW, x, w, off,
                                        {}, {}, out)));
    const float expected[4] = {33.5f, 32.1f, 32.0f, 32.0f};
    for (int i = 0; i < 4; ++i) {
        NNOPS_EXPECT_NEAR(out[static_cast<size_t>(i)], expected[i], 1e-4f);
    }
}

// ============================================================
// Scalar reference sweeps
// ============================================================

NNOPS_TEST(deform_conv2d_matches_reference) {
    {
        DeformableConv2DAttributes attrs;
        attrs.kernel_size = {3, 3};
        attrs.padding = {1, 1};
        check_problem(attrs, 1, 5, 6, 3, 3, 3, 5, true, false);
    }
    {
        // Two conv groups, two offset groups, stride/dilation, asymmetric pads,
        // mask + bias.
        DeformableConv2DAttributes attrs;
        attrs.kernel_size = {3, 2};
        attrs.stride = {2, 1};
        attrs.dilation = {1, 2};
        attrs.padding_begin = {1, 0};
        attrs.padding_end = {0, 2};
        attrs.groups = 2;
        attrs.offset_groups = 2;
        check_problem(attrs, 1, 5, 6, 4, 3, 2, 6, true, true);
    }
    {
        // One conv group spanning multiple offset groups (IC=4, OG=2): the two
        // halves of the group sample different offsets.
        DeformableConv2DAttributes attrs;
        attrs.kernel_size = {3, 3};
        attrs.padding = {1, 1};
        attrs.groups = 1;
        attrs.offset_groups = 2;
        check_problem(attrs, 1, 4, 5, 4, 3, 3, 3, false, true);
    }
    {
        // Two conv groups inside one offset group.
        DeformableConv2DAttributes attrs;
        attrs.kernel_size = {2, 3};
        attrs.padding = {1, 1};
        attrs.groups = 2;
        attrs.offset_groups = 1;
        check_problem(attrs, 2, 4, 5, 4, 2, 3, 4, true, false);
    }
    {
        // Odd output-channel count exercises the scalar tail past the 8-lane
        // body (OC = 13, one group).
        DeformableConv2DAttributes attrs;
        attrs.kernel_size = {3, 3};
        attrs.padding = {1, 1};
        check_problem(attrs, 1, 4, 4, 5, 3, 3, 13, true, true);
    }
}

NNOPS_TEST(deform_conv2d_epilogue_and_add_to) {
    const int64_t N = 1, IH = 4, IW = 5, IC = 3, KH = 3, KW = 3, OC = 5;
    DeformableConv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.padding = {1, 1};
    const int64_t OH = 4, OW = 5;
    auto x = make_vec(N * IH * IW * IC, 101, -1.0f, 1.0f);
    auto w = make_vec(KH * KW * IC * OC, 102, -0.8f, 0.8f);
    auto off = make_vec(N * OH * OW * 2 * KH * KW, 103, -1.2f, 1.2f);
    auto bias = make_vec(OC, 104, -0.5f, 0.5f);
    auto old = make_vec(N * OH * OW * OC, 105, -0.5f, 0.5f);
    const auto raw = dcn_ref(attrs, N, IH, IW, IC, KH, KW, OC, OH, OW, x, w, off, bias, {});

    {
        // epilogue Relu, no residual
        attrs.epilogue.type = EpilogueActivateType::Relu;
        std::vector<float> out;
        NNOPS_EXPECT_TRUE(is_ok(run_dcn_f32(attrs, N, IH, IW, IC, KH, KW, OC, OH, OW, x, w, off,
                                            bias, {}, out)));
        for (size_t i = 0; i < raw.size(); ++i) {
            NNOPS_EXPECT_NEAR(out[i], std::max(raw[i], 0.0f), 1e-4f);
        }
    }
    {
        // add_to, post-activation residual: relu(conv) + old
        attrs.epilogue.type = EpilogueActivateType::Relu;
        attrs.add_to = true;
        attrs.residual_pre_activation = false;
        std::vector<float> out = old;
        const int64_t xshape[] = {N, IH, IW, IC};
        const int64_t wshape[] = {KH, KW, IC, OC};
        const int64_t oshape[] = {N, OH, OW, 2 * KH * KW};
        const int64_t bshape[] = {OC};
        const int64_t yshape[] = {N, OH, OW, OC};
        TensorView xv(xshape, DataType::f32, x.data(), TensorLayout::NHWC);
        TensorView wv(wshape, DataType::f32, w.data(), TensorLayout::HWIO);
        TensorView ov(oshape, DataType::f32, off.data(), TensorLayout::NHWC);
        TensorView bv(bshape, DataType::f32, bias.data(), TensorLayout::Dense);
        TensorView yv(yshape, DataType::f32, out.data(), TensorLayout::NHWC);
        NNOPS_EXPECT_TRUE(is_ok(deformable_conv2d(attrs, yv, xv, wv, ov, bv, TensorView{})));
        for (size_t i = 0; i < raw.size(); ++i) {
            NNOPS_EXPECT_NEAR(out[i], std::max(raw[i], 0.0f) + old[i], 1e-4f);
        }
    }
    {
        // add_to, residual_pre_activation: relu(conv + old)
        attrs.epilogue.type = EpilogueActivateType::Relu;
        attrs.add_to = true;
        attrs.residual_pre_activation = true;
        std::vector<float> out = old;
        const int64_t xshape[] = {N, IH, IW, IC};
        const int64_t wshape[] = {KH, KW, IC, OC};
        const int64_t oshape[] = {N, OH, OW, 2 * KH * KW};
        const int64_t bshape[] = {OC};
        const int64_t yshape[] = {N, OH, OW, OC};
        TensorView xv(xshape, DataType::f32, x.data(), TensorLayout::NHWC);
        TensorView wv(wshape, DataType::f32, w.data(), TensorLayout::HWIO);
        TensorView ov(oshape, DataType::f32, off.data(), TensorLayout::NHWC);
        TensorView bv(bshape, DataType::f32, bias.data(), TensorLayout::Dense);
        TensorView yv(yshape, DataType::f32, out.data(), TensorLayout::NHWC);
        NNOPS_EXPECT_TRUE(is_ok(deformable_conv2d(attrs, yv, xv, wv, ov, bv, TensorView{})));
        for (size_t i = 0; i < raw.size(); ++i) {
            NNOPS_EXPECT_NEAR(out[i], std::max(raw[i] + old[i], 0.0f), 1e-4f);
        }
    }
}

NNOPS_TEST(deform_conv2d_f16) {
    const int64_t N = 1, IH = 4, IW = 5, IC = 4, KH = 3, KW = 3, OC = 6, OH = 4, OW = 5;
    DeformableConv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.padding = {1, 1};
    const int64_t K_total = KH * KW * IC;
    auto x32 = make_vec(N * IH * IW * IC, 201, -1.0f, 1.0f);
    auto w32 = make_vec(KH * KW * IC * OC, 202, -0.8f, 0.8f);
    auto off32 = make_vec(N * OH * OW * 2 * KH * KW, 203, -1.2f, 1.2f);
    const auto ref = dcn_ref(attrs, N, IH, IW, IC, KH, KW, OC, OH, OW, x32, w32, off32, {}, {});

    auto x16 = test::f32_to_f16(x32);
    auto w16 = test::f32_to_f16(w32);
    auto off16 = test::f32_to_f16(off32);
    std::vector<nnops::backend::cpu::half> out16(static_cast<size_t>(N * OH * OW * OC));

    const int64_t xshape[] = {N, IH, IW, IC};
    const int64_t wshape[] = {KH, KW, IC, OC};
    const int64_t oshape[] = {N, OH, OW, 2 * KH * KW};
    const int64_t yshape[] = {N, OH, OW, OC};
    TensorView xv(xshape, DataType::f16, x16.data(), TensorLayout::NHWC);
    TensorView wv(wshape, DataType::f16, w16.data(), TensorLayout::HWIO);
    TensorView ov(oshape, DataType::f16, off16.data(), TensorLayout::NHWC);
    TensorView yv(yshape, DataType::f16, out16.data(), TensorLayout::NHWC);
    NNOPS_EXPECT_TRUE(is_ok(deformable_conv2d(attrs, yv, xv, wv, ov, TensorView{},
                                              TensorView{})));
    const auto got = test::f16_to_f32(out16);
    for (size_t i = 0; i < ref.size(); ++i) {
        NNOPS_EXPECT_NEAR(got[i], ref[i],
                          test::kF16AccumTolFor(K_total) * std::max(1.0f, std::fabs(ref[i])));
    }
}

NNOPS_TEST(deform_conv2d_f16_vector_mask_bias) {
    // IC = 24 exercises the 8-lane sampling vector body and the tail; stride 2,
    // dilation 2, mask + bias, non-multiple-of-16 OC.
    const int64_t N = 1, IH = 7, IW = 8, IC = 24, KH = 3, KW = 3, OC = 17;
    DeformableConv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.stride = {2, 2};
    attrs.dilation = {2, 1};
    attrs.padding = {1, 1};
    const int64_t OH = 3, OW = 4;
    const int64_t K_total = KH * KW * IC;
    auto x32 = make_vec(N * IH * IW * IC, 301, -1.0f, 1.0f);
    auto w32 = make_vec(KH * KW * IC * OC, 302, -0.8f, 0.8f);
    auto off32 = make_vec(N * OH * OW * 2 * KH * KW, 303, -1.2f, 1.2f);
    auto b32 = make_vec(OC, 304, -0.5f, 0.5f);
    auto m32 = make_vec(N * OH * OW * KH * KW, 305, 0.1f, 1.3f);

    auto x16 = test::f32_to_f16(x32);
    auto w16 = test::f32_to_f16(w32);
    auto off16 = test::f32_to_f16(off32);
    auto b16 = test::f32_to_f16(b32);
    auto m16 = test::f32_to_f16(m32);
    // Reference over the values the half tensors actually carry.
    const auto xr = test::f16_to_f32(x16);
    const auto wr = test::f16_to_f32(w16);
    const auto offr = test::f16_to_f32(off16);
    const auto br = test::f16_to_f32(b16);
    const auto mr = test::f16_to_f32(m16);
    const auto ref = dcn_ref(attrs, N, IH, IW, IC, KH, KW, OC, OH, OW, xr, wr, offr, br, mr);

    std::vector<nnops::backend::cpu::half> out16(static_cast<size_t>(N * OH * OW * OC));
    const int64_t xshape[] = {N, IH, IW, IC};
    const int64_t wshape[] = {KH, KW, IC, OC};
    const int64_t oshape[] = {N, OH, OW, 2 * KH * KW};
    const int64_t mshape[] = {N, OH, OW, KH * KW};
    const int64_t bshape[] = {OC};
    const int64_t yshape[] = {N, OH, OW, OC};
    TensorView xv(xshape, DataType::f16, x16.data(), TensorLayout::NHWC);
    TensorView wv(wshape, DataType::f16, w16.data(), TensorLayout::HWIO);
    TensorView ov(oshape, DataType::f16, off16.data(), TensorLayout::NHWC);
    TensorView bv(bshape, DataType::f16, b16.data(), TensorLayout::Dense);
    TensorView mv(mshape, DataType::f16, m16.data(), TensorLayout::NHWC);
    TensorView yv(yshape, DataType::f16, out16.data(), TensorLayout::NHWC);
    NNOPS_EXPECT_TRUE(is_ok(deformable_conv2d(attrs, yv, xv, wv, ov, bv, mv)));
    const auto got = test::f16_to_f32(out16);
    for (size_t i = 0; i < ref.size(); ++i) {
        NNOPS_EXPECT_NEAR(got[i], ref[i],
                          test::kF16AccumTolFor(K_total) * std::max(1.0f, std::fabs(ref[i])));
    }
}

NNOPS_TEST(deform_conv2d_f16_grouped_prepacked) {
    // Two conv groups / two offset groups, IC/G = 8 (one 8-lane sample chunk),
    // OC/G = 6 (partial panel), raw vs prepacked weight.
    const int64_t N = 1, IH = 5, IW = 6, IC = 16, KH = 3, KW = 3, OC = 12;
    const int64_t G = 2, OG = 2, OH = 5, OW = 6;
    const int64_t K_total = KH * KW * (IC / G);
    DeformableConv2DAttributes attrs;
    attrs.kernel_size = {KH, KW};
    attrs.padding = {1, 1};
    attrs.groups = G;
    attrs.offset_groups = OG;
    auto x32 = make_vec(N * IH * IW * IC, 401, -1.0f, 1.0f);
    auto w32 = make_vec(KH * KW * (IC / G) * OC, 402, -0.8f, 0.8f);
    auto off32 = make_vec(N * OH * OW * 2 * OG * KH * KW, 403, -1.2f, 1.2f);
    auto b32 = make_vec(OC, 404, -0.5f, 0.5f);
    auto m32 = make_vec(N * OH * OW * OG * KH * KW, 405, 0.1f, 1.3f);
    auto x16 = test::f32_to_f16(x32);
    auto w16 = test::f32_to_f16(w32);
    auto off16 = test::f32_to_f16(off32);
    auto b16 = test::f32_to_f16(b32);
    auto m16 = test::f32_to_f16(m32);
    const auto ref = dcn_ref(attrs, N, IH, IW, IC, KH, KW, OC, OH, OW,
                             test::f16_to_f32(x16), test::f16_to_f32(w16),
                             test::f16_to_f32(off16), test::f16_to_f32(b16),
                             test::f16_to_f32(m16));

    const int64_t xshape[] = {N, IH, IW, IC};
    const int64_t wshape[] = {KH, KW, IC / G, OC};
    const int64_t oshape[] = {N, OH, OW, 2 * OG * KH * KW};
    const int64_t mshape[] = {N, OH, OW, OG * KH * KW};
    const int64_t bshape[] = {OC};
    const int64_t yshape[] = {N, OH, OW, OC};
    TensorView xv(xshape, DataType::f16, x16.data(), TensorLayout::NHWC);
    TensorView wv(wshape, DataType::f16, w16.data(), TensorLayout::HWIO);
    TensorView ov(oshape, DataType::f16, off16.data(), TensorLayout::NHWC);
    TensorView bv(bshape, DataType::f16, b16.data(), TensorLayout::Dense);
    TensorView mv(mshape, DataType::f16, m16.data(), TensorLayout::NHWC);

    TensorDesc pd;
    NNOPS_EXPECT_TRUE(is_ok(deformable_conv2d_prepack_weight_desc(attrs, wv, {}, pd)));
    std::vector<nnops::backend::cpu::half> blob(static_cast<size_t>(pd.numel()));
    TensorView packed(
        std::span<const int64_t>(pd.dims.data(), static_cast<size_t>(pd.rank)), DataType::f16,
        blob.data(), pd.row_stride_elems * static_cast<int64_t>(sizeof(nnops::backend::cpu::half)),
        TensorLayout::PackedDeformHWIO);
    NNOPS_EXPECT_TRUE(is_ok(deformable_conv2d_prepack_weight(attrs, wv, packed, {})));

    for (int arm = 0; arm < 2; ++arm) {
        std::vector<nnops::backend::cpu::half> out16(static_cast<size_t>(N * OH * OW * OC));
        TensorView yv(yshape, DataType::f16, out16.data(), TensorLayout::NHWC);
        NNOPS_EXPECT_TRUE(is_ok(deformable_conv2d(attrs, yv, xv, arm == 0 ? wv : packed, ov,
                                                  bv, mv)));
        const auto got = test::f16_to_f32(out16);
        for (size_t i = 0; i < ref.size(); ++i) {
            NNOPS_EXPECT_NEAR(got[i], ref[i],
                          test::kF16AccumTolFor(K_total) * std::max(1.0f, std::fabs(ref[i])));
        }
    }
}

NNOPS_TEST(deform_conv2d_validation) {
    const int64_t N = 1, IH = 4, IW = 4, IC = 4, KH = 3, KW = 3, OC = 4, OH = 4, OW = 4;
    const auto x = make_vec(N * IH * IW * IC, 1, -1.0f, 1.0f);
    const auto w = make_vec(KH * KW * IC * OC, 2, -1.0f, 1.0f);
    const auto off = make_vec(N * OH * OW * 2 * KH * KW, 3, -1.0f, 1.0f);
    DeformableConv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.padding = {1, 1};
    std::vector<float> out;
    NNOPS_EXPECT_TRUE(is_ok(run_dcn_f32(attrs, N, IH, IW, IC, KH, KW, OC, OH, OW, x, w, off,
                                        {}, {}, out)));

    // Bad offset channel count: the descriptor itself is malformed.
    {
        const int64_t xshape[] = {N, IH, IW, IC};
        const int64_t wshape[] = {KH, KW, IC, OC};
        const int64_t bshape[] = {N, OH, OW, 2 * KH * KW - 1};
        const int64_t yshape[] = {N, OH, OW, OC};
        std::vector<float> bad_off(static_cast<size_t>(N * OH * OW * (2 * KH * KW - 1)), 0.0f);
        std::vector<float> y(static_cast<size_t>(N * OH * OW * OC), 0.0f);
        TensorView xv(xshape, DataType::f32, const_cast<float*>(x.data()), TensorLayout::NHWC);
        TensorView wv(wshape, DataType::f32, const_cast<float*>(w.data()), TensorLayout::HWIO);
        TensorView ov(bshape, DataType::f32, bad_off.data(), TensorLayout::NHWC);
        TensorView yv(yshape, DataType::f32, y.data(), TensorLayout::NHWC);
        NNOPS_EXPECT_EQ(deformable_conv2d(attrs, yv, xv, wv, ov, TensorView{}, TensorView{}),
                        Status::invalid_argument);
    }
    // Unsupported dtype (s8 activation).
    {
        const int64_t xshape[] = {N, IH, IW, IC};
        const int64_t wshape[] = {KH, KW, IC, OC};
        const int64_t oshape[] = {N, OH, OW, 2 * KH * KW};
        const int64_t yshape[] = {N, OH, OW, OC};
        std::vector<int8_t> xi(x.size(), 0), wi(w.size(), 0), oi(off.size(), 0), yi(out.size(), 0);
        TensorView xv(xshape, DataType::s8, xi.data(), TensorLayout::NHWC);
        TensorView wv(wshape, DataType::s8, wi.data(), TensorLayout::HWIO);
        TensorView ov(oshape, DataType::s8, oi.data(), TensorLayout::NHWC);
        TensorView yv(yshape, DataType::s8, yi.data(), TensorLayout::NHWC);
        NNOPS_EXPECT_EQ(deformable_conv2d(attrs, yv, xv, wv, ov, TensorView{}, TensorView{}),
                        Status::unsupported);
    }
}

NNOPS_TEST(deform_conv2d_prepack_matches_raw) {
    const int64_t N = 1, IH = 5, IW = 6, IC = 6, KH = 3, KW = 2, OC = 8, OH = 5, OW = 7;
    const int64_t G = 2, OG = 2, karea = KH * KW, OCG = OC / G, K = karea * (IC / G);
    DeformableConv2DAttributes attrs;
    attrs.kernel_size = {KH, KW};
    attrs.padding = {1, 1};
    attrs.groups = G;
    attrs.offset_groups = OG;
    const auto x = make_vec(N * IH * IW * IC, 401, -1.0f, 1.0f);
    const auto w = make_vec(KH * KW * (IC / G) * OC, 402, -0.8f, 0.8f);
    const auto off = make_vec(N * OH * OW * 2 * OG * karea, 403, -1.2f, 1.2f);
    const auto bias = make_vec(OC, 404, -0.5f, 0.5f);
    const auto mask = make_vec(N * OH * OW * OG * karea, 405, 0.1f, 1.3f);

    std::vector<float> raw_out;
    NNOPS_EXPECT_TRUE(is_ok(run_dcn_f32(attrs, N, IH, IW, IC, KH, KW, OC, OH, OW, x, w, off,
                                        bias, mask, raw_out)));

    const int64_t wshape[] = {KH, KW, IC / G, OC};
    TensorView wv(wshape, DataType::f32, const_cast<float*>(w.data()), TensorLayout::HWIO);
    TensorDesc pd;
    NNOPS_EXPECT_TRUE(is_ok(deformable_conv2d_prepack_weight_desc(attrs, wv, {}, pd)));
    NNOPS_EXPECT_EQ(pd.rank, 3);
    NNOPS_EXPECT_EQ(pd.dims[0], G);
    NNOPS_EXPECT_EQ(pd.dims[1], K);
    NNOPS_EXPECT_EQ(pd.dims[2], OCG);
    NNOPS_EXPECT_EQ(pd.layout, TensorLayout::PackedDeformHWIO);
    NNOPS_EXPECT_EQ(pd.dtype, DataType::f32);

    std::vector<float> blob(static_cast<size_t>(pd.numel()), -99.0f);
    TensorView packed(
        std::span<const int64_t>(pd.dims.data(), static_cast<size_t>(pd.rank)), DataType::f32,
        blob.data(), pd.row_stride_elems * static_cast<int64_t>(sizeof(float)),
        TensorLayout::PackedDeformHWIO);
    NNOPS_EXPECT_TRUE(is_ok(deformable_conv2d_prepack_weight(attrs, wv, packed, {})));

    // The blob is the raw HWIO with each group's column slice concatenated.
    for (int64_t g = 0; g < G; ++g) {
        for (int64_t k = 0; k < K; ++k) {
            for (int64_t o = 0; o < OCG; ++o) {
                NNOPS_EXPECT_EQ(blob[static_cast<size_t>((g * K + k) * OCG + o)],
                                w[static_cast<size_t>(k * OC + g * OCG + o)]);
            }
        }
    }

    // Compute with the packed weight must match the raw route bit for bit.
    const int64_t xshape[] = {N, IH, IW, IC};
    const int64_t oshape[] = {N, OH, OW, 2 * OG * karea};
    const int64_t mshape[] = {N, OH, OW, OG * karea};
    const int64_t bshape[] = {OC};
    const int64_t yshape[] = {N, OH, OW, OC};
    std::vector<float> packed_out(static_cast<size_t>(N * OH * OW * OC), 0.0f);
    TensorView xv(xshape, DataType::f32, const_cast<float*>(x.data()), TensorLayout::NHWC);
    TensorView ov(oshape, DataType::f32, const_cast<float*>(off.data()), TensorLayout::NHWC);
    TensorView bv(bshape, DataType::f32, const_cast<float*>(bias.data()), TensorLayout::Dense);
    TensorView mv(mshape, DataType::f32, const_cast<float*>(mask.data()), TensorLayout::NHWC);
    TensorView yv(yshape, DataType::f32, packed_out.data(), TensorLayout::NHWC);
    NNOPS_EXPECT_TRUE(is_ok(deformable_conv2d(attrs, yv, xv, packed, ov, bv, mv)));
    NNOPS_EXPECT_TRUE(std::memcmp(raw_out.data(), packed_out.data(),
                                  raw_out.size() * sizeof(float)) == 0);

    // Wrong destination layout and a non-fp weight are refused.
    {
        std::vector<float> bad(static_cast<size_t>(pd.numel()), 0.0f);
        const int64_t badshape[] = {G, K, OCG};
        TensorView bad_view(badshape, DataType::f32, bad.data(), TensorLayout::Dense);
        NNOPS_EXPECT_EQ(deformable_conv2d_prepack_weight(attrs, wv, bad_view, {}),
                        Status::invalid_argument);
    }
    {
        std::vector<int8_t> ws(static_cast<size_t>(KH * KW * (IC / G) * OC), 0);
        const int64_t s8shape[] = {KH, KW, IC / G, OC};
        TensorView s8w(s8shape, DataType::s8, ws.data(), TensorLayout::HWIO);
        TensorDesc qd;
        NNOPS_EXPECT_EQ(deformable_conv2d_prepack_weight_desc(attrs, s8w, {}, qd),
                        Status::unsupported);
    }
}

/// Serial vs 4-thread bit-exactness, both the per-task scratch fallback (no
/// thread-id hooks) and the per-worker scratch path (thread-id + slots hooks).
NNOPS_TEST(deform_conv2d_parallel_matches_serial) {
    const int64_t N = 2, IH = 5, IW = 6, IC = 4, KH = 3, KW = 3, OC = 8, OH = 5, OW = 6;
    DeformableConv2DAttributes attrs;
    attrs.kernel_size = {3, 3};
    attrs.padding = {1, 1};
    attrs.groups = 2;
    attrs.offset_groups = 2;
    const int64_t karea = KH * KW;
    const auto x = make_vec(N * IH * IW * IC, 301, -1.0f, 1.0f);
    const auto w = make_vec(KH * KW * (IC / 2) * OC, 302, -0.8f, 0.8f);
    const auto off = make_vec(N * OH * OW * 2 * 2 * karea, 303, -1.2f, 1.2f);

    const int64_t xshape[] = {N, IH, IW, IC};
    const int64_t wshape[] = {KH, KW, IC / 2, OC};
    const int64_t oshape[] = {N, OH, OW, 2 * 2 * karea};
    const int64_t yshape[] = {N, OH, OW, OC};

    const auto run = [&](const ComputeContext& ctx, std::vector<float>& dst) {
        TensorView xv(xshape, DataType::f32, const_cast<float*>(x.data()), TensorLayout::NHWC);
        TensorView wv(wshape, DataType::f32, const_cast<float*>(w.data()), TensorLayout::HWIO);
        TensorView ov(oshape, DataType::f32, const_cast<float*>(off.data()), TensorLayout::NHWC);
        TensorView yv(yshape, DataType::f32, dst.data(), TensorLayout::NHWC);
        return deformable_conv2d(attrs, yv, xv, wv, ov, TensorView{}, TensorView{}, ctx);
    };

    std::vector<float> serial(static_cast<size_t>(N * OH * OW * OC), -7.0f);
    NNOPS_EXPECT_TRUE(is_ok(run(ComputeContext{}, serial)));

    // 4 threads: without thread-id hooks the kernel allocates its column
    // scratch per task; with them it reuses one slot per worker.
    for (int with_ids = 0; with_ids < 2; ++with_ids) {
        std::vector<float> par(serial.size(), -7.0f);
        ComputeContext ctx;
        ctx.cpu.num_threads = []() { return 4; };
        if (with_ids) {
            ctx.cpu.thread_slots = []() { return 4; };
            ctx.cpu.thread_id = []() { return tls_worker_id; };
        }
        ctx.cpu.parallel_for = [&](int64_t begin, int64_t end, const ParallelForBody& body) {
            const int64_t per = (end - begin + 3) / 4;
            std::vector<std::thread> workers;
            auto work = [&](int64_t lo, int64_t hi, int tid) {
                tls_worker_id = tid;
                for (int64_t i = lo; i < hi; ++i) {
                    body(i);
                }
            };
            for (int t = 1; t < 4; ++t) {
                const int64_t lo = begin + t * per;
                const int64_t hi = std::min(lo + per, end);
                if (lo >= hi) { continue; }
                workers.emplace_back(work, lo, hi, t);
            }
            work(begin, std::min(begin + per, end), 0);
            for (auto& wk : workers) { wk.join(); }
        };
        NNOPS_EXPECT_TRUE(is_ok(run(ctx, par)));
        NNOPS_EXPECT_TRUE(serial.size() == par.size());
        NNOPS_EXPECT_TRUE(std::memcmp(serial.data(), par.data(),
                                      serial.size() * sizeof(float)) == 0);
    }
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_deformable_conv2d {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::cg;

namespace {

std::pair<int64_t, int64_t> dcn_hw(const DeformableConv2DAttributes& a, int64_t IH, int64_t IW)
{
    if (a.auto_pad != DeformableConv2DAttributes::AutoPad::NOTSET) {
        return {(IH + a.stride[0] - 1) / a.stride[0],
                (IW + a.stride[1] - 1) / a.stride[1]};
    }
    const bool explicit_pad = a.padding_begin[0] != 0 || a.padding_begin[1] != 0 ||
                              a.padding_end[0] != 0 || a.padding_end[1] != 0;
    const int64_t pt = explicit_pad ? a.padding_begin[0] : a.padding[0];
    const int64_t pl = explicit_pad ? a.padding_begin[1] : a.padding[1];
    const int64_t pb = explicit_pad ? a.padding_end[0] : a.padding[0];
    const int64_t pr = explicit_pad ? a.padding_end[1] : a.padding[1];
    return {out_size(IH, a.kernel_size[0], a.stride[0], a.dilation[0], pt, pb),
            out_size(IW, a.kernel_size[1], a.stride[1], a.dilation[1], pl, pr)};
}

BackendOp dcn_op(const DeformableConv2DAttributes& attrs)
{
    return free_op(
        attrs,
        [](const DeformableConv2DAttributes& a, std::span<const TensorDesc> d, TensorDesc& o) {
            const TensorDesc bias = d.size() > 3 ? d[3] : TensorDesc{};
            const TensorDesc mask = d.size() > 4 ? d[4] : TensorDesc{};
            return deformable_conv2d_output_desc(a, d[0], d[1], d[2], bias, mask, o);
        },
        [](const DeformableConv2DAttributes& a, std::span<TensorView> o,
           std::span<const TensorView> i, const ComputeContext& c) {
            const TensorView bias = i.size() > 3 ? i[3] : TensorView{};
            const TensorView mask = i.size() > 4 ? i[4] : TensorView{};
            return deformable_conv2d(a, o[0], i[0], i[1], i[2], bias, mask, c);
        });
}

/// One complete case: uploads the same host tensors through cg_check's CPU
/// oracle and compares the CUDA result against it.
void run_case(const DeformableConv2DAttributes& attrs, int64_t N, int64_t IH, int64_t IW,
              int64_t IC, int64_t OC, DataType dt, uint64_t seed, bool has_bias, bool has_mask,
              double tol, const char* what)
{
    const int64_t KH = attrs.kernel_size[0], KW = attrs.kernel_size[1];
    const int64_t karea = KH * KW;
    const int64_t G = attrs.groups, OG = attrs.offset_groups;
    const auto [OH, OW] = dcn_hw(attrs, IH, IW);
    HostTensor x = cg_as_nhwc(cg_rand_t({N, IH, IW, IC}, dt, false, seed + 1, -1.0f, 1.0f));
    HostTensor w = cg_as_layout(
        cg_rand_t({KH, KW, IC / G, OC}, dt, false, seed + 2, -0.8f, 0.8f), TensorLayout::HWIO);
    HostTensor off =
        cg_as_nhwc(cg_rand_t({N, OH, OW, 2 * OG * karea}, dt, false, seed + 3, -1.2f, 1.2f));
    HostTensor bias;
    HostTensor mask;
    if (has_bias) {
        bias = cg_rand_t({OC}, dt, false, seed + 4, -0.5f, 0.5f);
    }
    if (has_mask) {
        mask = cg_as_nhwc(
            cg_rand_t({N, OH, OW, OG * karea}, dt, false, seed + 5, 0.1f, 1.3f));
    }
    const HostTensor* bptr = has_bias ? &bias : nullptr;
    const HostTensor* mptr = has_mask ? &mask : nullptr;
    cg_check(dcn_op(attrs), {&x, &w, &off, bptr, mptr}, tol, what);
}

/// add_to / residual_pre_activation with a non-zero destination seed: the
/// plain cg_check allocates a zero output, so a residual read would be lost.
void run_add_to_case(const DeformableConv2DAttributes& attrs, int64_t N, int64_t IH, int64_t IW,
                     int64_t IC, int64_t OC, DataType dt, uint64_t seed, const char* what)
{
    const int64_t KH = attrs.kernel_size[0], KW = attrs.kernel_size[1];
    const int64_t karea = KH * KW;
    const int64_t G = attrs.groups, OG = attrs.offset_groups;
    const auto [OH, OW] = dcn_hw(attrs, IH, IW);
    HostTensor x = cg_as_nhwc(cg_rand_t({N, IH, IW, IC}, dt, false, seed + 1, -1.0f, 1.0f));
    HostTensor w = cg_as_layout(
        cg_rand_t({KH, KW, IC / G, OC}, dt, false, seed + 2, -0.8f, 0.8f), TensorLayout::HWIO);
    HostTensor off =
        cg_as_nhwc(cg_rand_t({N, OH, OW, 2 * OG * karea}, dt, false, seed + 3, -1.2f, 1.2f));
    HostTensor out_shape =
        cg_rand_t({N, OH, OW, OC}, dt, false, seed + 4, -1.0f, 1.0f);
    HostTensor out_init = cg_as_nhwc(out_shape);
    HostTensor cpu_out =
        make_host_zeroed(std::vector<int64_t>{N, OH, OW, OC}, dt, false, TensorLayout::NHWC);
    std::memcpy(cpu_out.bytes.data(), out_init.bytes.data(), out_init.bytes.size());

    const std::vector<int64_t> xshape = {N, IH, IW, IC};
    const std::vector<int64_t> wshape = {KH, KW, IC / G, OC};
    const std::vector<int64_t> oshape = {N, OH, OW, 2 * OG * karea};
    const std::vector<int64_t> yshape = {N, OH, OW, OC};
    TensorView xv(xshape, dt, x.bytes.data(), TensorLayout::NHWC);
    TensorView wv(wshape, dt, w.bytes.data(), TensorLayout::HWIO);
    TensorView ov(oshape, dt, off.bytes.data(), TensorLayout::NHWC);
    TensorView yv(yshape, dt, cpu_out.bytes.data(), TensorLayout::NHWC);
    const Status cs = deformable_conv2d(attrs, yv, xv, wv, ov, TensorView{}, TensorView{},
                                        cpu_context());
    if (!is_ok(cs)) {
        throw std::runtime_error(std::string(what) + ": cpu compute failed");
    }

    DeviceTensor dx = to_device(x);
    DeviceTensor dw = to_device(w);
    DeviceTensor doff = to_device(off);
    DeviceTensor dout = to_device(out_init);
    TensorView dy = dout.view;
    const TensorView ins[] = {dx.view, dw.view, doff.view, TensorView{}, TensorView{}};
    const Status gs = deformable_conv2d(attrs, dy, ins[0], ins[1], ins[2], ins[3], ins[4],
                                        cuda_context());
    if (!is_ok(gs)) {
        throw std::runtime_error(std::string(what) + ": cuda compute failed");
    }
    CudaBuffer::sync();
    HostTensor got =
        make_host_zeroed(std::vector<int64_t>{N, OH, OW, OC}, dt, false, TensorLayout::NHWC);
    from_device(dout, got);
    const double tol = dt == DataType::f16 ? 0.2 : 1e-3;
    cg_expect_close_any(got, cpu_out, tol, what);
}

}  // namespace

NNOPS_TEST(cuda_deform_conv2d_f32_basic)
{
    DeformableConv2DAttributes a;
    a.kernel_size = {3, 3};
    a.padding = {1, 1};
    run_case(a, 1, 5, 6, 8, 12, DataType::f32, 500, true, true, 1e-3,
             "cuda dcn f32 basic mask+bias");
    run_case(a, 1, 5, 6, 8, 12, DataType::f32, 520, false, false, 1e-3,
             "cuda dcn f32 basic no bias/mask");
    run_case(a, 2, 5, 6, 8, 12, DataType::f32, 540, true, false, 1e-3,
             "cuda dcn f32 batch bias");
}

NNOPS_TEST(cuda_deform_conv2d_f32_variants)
{
    {
        DeformableConv2DAttributes a;
        a.kernel_size = {3, 2};
        a.padding = {1, 1};
        a.stride = {2, 1};
        a.groups = 2;
        a.offset_groups = 2;
        run_case(a, 1, 6, 7, 16, 12, DataType::f32, 600, true, true, 1e-3,
                 "cuda dcn f32 grouped stride");
    }
    {
        DeformableConv2DAttributes a;
        a.kernel_size = {3, 3};
        a.padding = {1, 1};
        a.stride = {2, 2};
        a.dilation = {2, 1};
        run_case(a, 1, 7, 8, 24, 19, DataType::f32, 620, true, true, 1e-3,
                 "cuda dcn f32 dilation odd oc");
    }
    {
        DeformableConv2DAttributes a;
        a.kernel_size = {3, 3};
        a.padding_begin = {1, 0};
        a.padding_end = {2, 1};
        a.stride = {1, 2};
        run_case(a, 1, 6, 7, 12, 10, DataType::f32, 640, true, false, 1e-3,
                 "cuda dcn f32 asymmetric pad");
    }
    for (auto ap : {DeformableConv2DAttributes::AutoPad::SAME_UPPER,
                    DeformableConv2DAttributes::AutoPad::SAME_LOWER}) {
        DeformableConv2DAttributes a;
        a.kernel_size = {3, 3};
        a.stride = {2, 2};
        a.auto_pad = ap;
        run_case(a, 1, 7, 8, 8, 8, DataType::f32, 660, false, true, 1e-3,
                 ap == DeformableConv2DAttributes::AutoPad::SAME_UPPER
                     ? "cuda dcn f32 SAME_UPPER"
                     : "cuda dcn f32 SAME_LOWER");
    }
    {
        // A k-group crossing an offset-group boundary (IC_per_og = 12 against
        // the 8-channel fill group): the per-channel scalar fallback inside
        // the vector route.
        DeformableConv2DAttributes a;
        a.kernel_size = {3, 3};
        a.padding = {1, 1};
        a.offset_groups = 2;
        run_case(a, 1, 5, 6, 24, 8, DataType::f32, 690, true, true, 1e-3,
                 "cuda dcn f32 cross offset group");
    }
    {
        // IC = 12 is not a multiple of the narrow tile's 8-channel fill group:
        // the element-wise A fill path.
        DeformableConv2DAttributes a;
        a.kernel_size = {3, 3};
        a.padding = {1, 1};
        a.offset_groups = 2;
        run_case(a, 1, 5, 6, 12, 8, DataType::f32, 695, true, true, 1e-3,
                 "cuda dcn f32 scalar A fill");
    }
}

NNOPS_TEST(cuda_deform_conv2d_f32_epilogue)
{
    DeformableConv2DAttributes a;
    a.kernel_size = {3, 3};
    a.padding = {1, 1};
    const EpilogueActivateType acts[] = {
        EpilogueActivateType::None,     EpilogueActivateType::Relu,
        EpilogueActivateType::Relu6,    EpilogueActivateType::LeakyRelu,
        EpilogueActivateType::Sigmoid,  EpilogueActivateType::Tanh,
        EpilogueActivateType::Silu,     EpilogueActivateType::HardSwish,
        EpilogueActivateType::Elu,      EpilogueActivateType::Gelu,
        EpilogueActivateType::GeluExact};
    uint64_t seed = 700;
    for (EpilogueActivateType t : acts) {
        DeformableConv2DAttributes ea = a;
        ea.epilogue.type = t;
        ea.epilogue.alpha = 0.2f;
        ea.epilogue.beta = 1.0f;
        run_case(ea, 1, 5, 6, 8, 8, DataType::f32, seed, true, false, 2e-3,
                 "cuda dcn f32 epilogue");
        seed += 10;
    }
    {
        DeformableConv2DAttributes ea = a;
        ea.epilogue.min_clip = -0.5f;
        ea.epilogue.max_clip = 1.5f;
        ea.epilogue.type = EpilogueActivateType::Relu;
        ea.epilogue.qdq_scale = 0.03f;
        ea.epilogue.qdq_zero_point = 5;
        ea.epilogue.qdq_min = 0;
        ea.epilogue.qdq_max = 255;
        run_case(ea, 1, 5, 6, 8, 8, DataType::f32, 800, true, true, 2e-2,
                 "cuda dcn f32 clip+qdq");
    }
    {
        DeformableConv2DAttributes ea = a;
        ea.epilogue.quant = EpilogueQuantType::Requantize;
        ea.epilogue.quant_scales = nullptr;
        ea.epilogue.quant_zero_points = nullptr;
        ea.epilogue.quant_param_count = 0;
        run_case(ea, 1, 5, 6, 8, 8, DataType::f32, 810, true, false, 1e-3,
                 "cuda dcn f32 quant per-tensor");
    }
    {
        // Per-output-channel scale table (host arrays staged by the backend).
        DeformableConv2DAttributes ea = a;
        static const float scales[8] = {0.05f, 0.04f, 0.06f, 0.03f,
                                        0.05f, 0.07f, 0.045f, 0.055f};
        static const int32_t zps[8] = {3, 1, 2, 0, 4, 1, 2, 3};
        ea.epilogue.quant = EpilogueQuantType::Dequantize;
        ea.epilogue.quant_scales = scales;
        ea.epilogue.quant_zero_points = zps;
        ea.epilogue.quant_param_count = 8;
        run_case(ea, 1, 5, 6, 8, 8, DataType::f32, 820, true, false, 1e-3,
                 "cuda dcn f32 quant per-channel");
    }
    {
        DeformableConv2DAttributes ea = a;
        ea.add_to = true;
        ea.residual_pre_activation = false;
        run_add_to_case(ea, 1, 5, 6, 8, 8, DataType::f32, 830,
                        "cuda dcn f32 add_to");
        ea.residual_pre_activation = true;
        run_add_to_case(ea, 1, 5, 6, 8, 8, DataType::f32, 840,
                        "cuda dcn f32 add_to pre_act");
    }
}

NNOPS_TEST(cuda_deform_conv2d_f16)
{
    {
        DeformableConv2DAttributes a;
        a.kernel_size = {3, 3};
        a.padding = {1, 1};
        a.stride = {2, 2};
        a.dilation = {2, 1};
        run_case(a, 1, 7, 8, 32, 16, DataType::f16, 900, true, true, 0.2,
                 "cuda dcn f16 vector mask+bias");
    }
    {
        // IC = 4 and OC = 6: neither the vector A fill nor the vector B fill.
        DeformableConv2DAttributes a;
        a.kernel_size = {3, 3};
        a.padding = {1, 1};
        run_case(a, 1, 4, 5, 4, 6, DataType::f16, 920, true, true, 0.2,
                 "cuda dcn f16 scalar fill");
    }
    {
        // Two groups / two offset groups: IC/G = 8 falls to the scalar A fill,
        // IC/G = 16 takes the 16-channel vector fill.
        DeformableConv2DAttributes a;
        a.kernel_size = {3, 3};
        a.padding = {1, 1};
        a.groups = 2;
        a.offset_groups = 2;
        run_case(a, 1, 5, 6, 16, 12, DataType::f16, 940, true, true, 0.2,
                 "cuda dcn f16 grouped scalar fill");
        run_case(a, 1, 5, 6, 32, 12, DataType::f16, 945, true, true, 0.2,
                 "cuda dcn f16 grouped vector fill");
        run_case(a, 1, 5, 6, 32, 24, DataType::f16, 960, true, false, 0.2,
                 "cuda dcn f16 grouped vector oc");
    }
    {
        // Cross-offset-group k-group: IC_per_og = 24 against the 16-channel
        // fill group; the per-channel scalar fallback inside the vector route.
        DeformableConv2DAttributes a;
        a.kernel_size = {3, 3};
        a.padding = {1, 1};
        a.offset_groups = 2;
        run_case(a, 1, 5, 6, 48, 16, DataType::f16, 980, true, true, 0.2,
                 "cuda dcn f16 cross offset group");
        // IC = 24 is not a multiple of 16: the element-wise A fill.
        run_case(a, 1, 5, 6, 24, 16, DataType::f16, 985, true, true, 0.2,
                 "cuda dcn f16 scalar A fill");
    }
    {
        DeformableConv2DAttributes a;
        a.kernel_size = {3, 3};
        a.padding = {1, 1};
        a.add_to = true;
        a.residual_pre_activation = true;
        run_add_to_case(a, 1, 5, 6, 16, 8, DataType::f16, 990,
                        "cuda dcn f16 add_to pre_act");
    }
}

NNOPS_TEST(cuda_deform_conv2d_wide_tile)
{
    DeformableConv2DAttributes a;
    a.kernel_size = {3, 3};
    a.padding = {1, 1};
    for (DataType dt : {DataType::f32, DataType::f16}) {
        const double tol = dt == DataType::f16 ? 0.2 : 1e-3;
        const char* tag = dt == DataType::f16 ? "f16" : "f32";
        // OC > 64 takes the 64x128 tile; 72 and 68 exercise the n tail (vector
        // and scalar filter fill respectively).
        const std::string n72 = std::string("cuda dcn wide tile ") + tag + " oc72";
        const std::string n68 = std::string("cuda dcn wide tile ") + tag + " oc68";
        run_case(a, 1, 5, 6, 16, 72, dt, 1040, true, true, tol, n72.c_str());
        run_case(a, 1, 5, 6, 16, 68, dt, 1050, true, true, tol, n68.c_str());
    }
}

NNOPS_TEST(cuda_deform_conv2d_splitk)
{
    {
        DeformableConv2DAttributes a;
        a.kernel_size = {3, 3};
        a.padding = {1, 1};
        run_case(a, 1, 14, 14, 64, 64, DataType::f32, 1000, true, true, 2e-3,
                 "cuda dcn f32 split-K");
    }
    {
        DeformableConv2DAttributes a;
        a.kernel_size = {3, 3};
        a.padding = {1, 1};
        run_case(a, 1, 14, 14, 64, 64, DataType::f16, 1020, true, true, 0.25,
                 "cuda dcn f16 split-K");
    }
}

NNOPS_TEST(cuda_deform_conv2d_prepack)
{
    for (DataType dt : {DataType::f32, DataType::f16}) {
        const int64_t N = 1, IH = 5, IW = 6, IC = 32, KH = 3, KW = 3, OC = 12;
        const int64_t G = 2, OG = 2, karea = KH * KW, ICG = IC / G, OCG = OC / G;
        const int64_t K = karea * ICG;
        DeformableConv2DAttributes a;
        a.kernel_size = {KH, KW};
        a.padding = {1, 1};
        a.groups = G;
        a.offset_groups = OG;
        const auto [OH, OW] = dcn_hw(a, IH, IW);

        HostTensor x = cg_as_nhwc(cg_rand_t({N, IH, IW, IC}, dt, false, 1101, -1.0f, 1.0f));
        HostTensor w = cg_as_layout(
            cg_rand_t({KH, KW, ICG, OC}, dt, false, 1102, -0.8f, 0.8f), TensorLayout::HWIO);
        HostTensor off =
            cg_as_nhwc(cg_rand_t({N, OH, OW, 2 * OG * karea}, dt, false, 1103, -1.2f, 1.2f));
        HostTensor bias = cg_rand_t({OC}, dt, false, 1104, -0.5f, 0.5f);
        HostTensor mask =
            cg_as_nhwc(cg_rand_t({N, OH, OW, OG * karea}, dt, false, 1105, 0.1f, 1.3f));

        const double tol = dt == DataType::f16 ? 0.2 : 1e-3;
        // CPU oracle on the raw weight.
        const HostTensor* ins_ptrs[5] = {&x, &w, &off, &bias, &mask};
        std::vector<TensorDesc> descs;
        for (const HostTensor* t : ins_ptrs) {
            descs.push_back(t->view.desc());
        }
        TensorDesc od;
        if (!is_ok(deformable_conv2d_output_desc(a, descs[0], descs[1], descs[2], descs[3],
                                                 descs[4], od))) {
            throw std::runtime_error("cuda dcn prepack: output desc failed");
        }
        HostTensor cpu_out = make_host_zeroed(od.dims, dt, false, od.layout);
        const std::vector<int64_t> xshape = {N, IH, IW, IC};
        const std::vector<int64_t> wshape = {KH, KW, ICG, OC};
        const std::vector<int64_t> oshape = {N, OH, OW, 2 * OG * karea};
        const std::vector<int64_t> mshape = {N, OH, OW, OG * karea};
        const std::vector<int64_t> yshape = {N, OH, OW, OC};
        const std::vector<int64_t> bshape = {OC};
        TensorView xv(xshape, dt, x.bytes.data(), TensorLayout::NHWC);
        TensorView wv(wshape, dt, w.bytes.data(), TensorLayout::HWIO);
        TensorView ov(oshape, dt, off.bytes.data(), TensorLayout::NHWC);
        TensorView bv(bshape, dt, bias.bytes.data(), TensorLayout::Dense);
        TensorView mv(mshape, dt, mask.bytes.data(), TensorLayout::NHWC);
        TensorView yv(yshape, dt, cpu_out.bytes.data(), TensorLayout::NHWC);
        if (!is_ok(deformable_conv2d(a, yv, xv, wv, ov, bv, mv, cpu_context()))) {
            throw std::runtime_error("cuda dcn prepack: cpu raw failed");
        }

        // Descriptor query agrees between the CPU and CUDA backends.
        TensorDesc pdc, pdg;
        if (!is_ok(deformable_conv2d_prepack_weight_desc(a, wv, cpu_context(), pdc)) ||
            !is_ok(deformable_conv2d_prepack_weight_desc(a, wv, cuda_context(), pdg))) {
            throw std::runtime_error("cuda dcn prepack: desc failed");
        }
        if (pdg.layout != TensorLayout::PackedDeformHWIO || pdg.rank != 3 ||
            pdg.dims[0] != G || pdg.dims[1] != K || pdg.dims[2] != OCG ||
            pdg.dtype != dt || pdg.row_stride_elems != OCG ||
            pdg.dims[0] != pdc.dims[0] || pdg.dims[1] != pdc.dims[1] ||
            pdg.dims[2] != pdc.dims[2]) {
            throw std::runtime_error("cuda dcn prepack: desc mismatch");
        }

        // Prepack on the device.
        DeviceTensor dw = to_device(w);
        const std::vector<int64_t> pdshape = {G, K, OCG};
        HostTensor blob_h = make_host_zeroed(pdshape, dt, false, TensorLayout::PackedDeformHWIO);
        DeviceTensor blob_d = to_device(blob_h);
        const Status ps = deformable_conv2d_prepack_weight(a, dw.view, blob_d.view,
                                                           cuda_context());
        if (!is_ok(ps)) {
            throw std::runtime_error("cuda dcn prepack: pack failed");
        }
        CudaBuffer::sync();
        from_device(blob_d, blob_h);

        // The blob is the raw HWIO with each group's column slice concatenated.
        const int64_t esz = dt == DataType::f16 ? 2 : 4;
        for (int64_t g = 0; g < G; ++g) {
            for (int64_t k = 0; k < K; ++k) {
                for (int64_t o = 0; o < OCG; ++o) {
                    const size_t dst_i = static_cast<size_t>((g * K + k) * OCG + o);
                    const size_t src_idx = static_cast<size_t>(k * OC + (g * OCG + o));
                    if (std::memcmp(blob_h.bytes.data() + dst_i * esz,
                                    w.bytes.data() + src_idx * esz, static_cast<size_t>(esz)) !=
                        0) {
                        throw std::runtime_error("cuda dcn prepack: blob mismatch");
                    }
                }
            }
        }

        // Compute with the packed device blob against the CPU raw oracle.
        DeviceTensor dx = to_device(x);
        DeviceTensor doff = to_device(off);
        DeviceTensor dbias = to_device(bias);
        DeviceTensor dmask = to_device(mask);
        HostTensor got = make_host_zeroed(od.dims, dt, false, od.layout);
        DeviceTensor dout = alloc_like(got.view, got);
        TensorView douts[] = {dout.view};
        const TensorView dins[] = {dx.view, blob_d.view, doff.view, dbias.view, dmask.view};
        const Status gs = deformable_conv2d(a, douts[0], dins[0], dins[1], dins[2], dins[3],
                                            dins[4], cuda_context());
        if (!is_ok(gs)) {
            throw std::runtime_error("cuda dcn prepack: packed compute failed");
        }
        CudaBuffer::sync();
        from_device(dout, got);
        cg_expect_close_any(got, cpu_out, tol, "cuda dcn prepack compute");
    }
}

}  // namespace cuda_merged_deformable_conv2d
#endif  // NNOPS_HAS_CUDA
