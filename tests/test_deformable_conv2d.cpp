/// @file test_deformable_conv2d.cpp
/// @brief DeformableConv2D tests (CPU, f32/f16).
///
/// Starts from the ONNX DeformConv backend-test cases (basic with and without
/// padding, mask + bias, multiple offset groups) transposed into nnops'
/// channel-last convention, then sweeps groups/offset_groups, asymmetric
/// padding, stride/dilation, epilogue and add_to against a scalar reference
/// that follows the ONNX reference implementation.

#include "nnops/ops/deformable_conv2d.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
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
