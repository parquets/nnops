/// @file test_depthwise_conv.cpp
/// @brief DepthwiseConv tests on NHWC activations.
///
/// The same values in both orders — dense plus the raw [C, 1, ...] filter for
/// the reference, NHWC plus TensorFlow's [KD][KH][KW][C]
/// filter for the kernel. The route reads the filter as the graph holds it, so
/// the only plumbing is the transpose between the orders. A call covers 8
/// channels, or 16 (two vectors) where the 3x3 kernel can take both halves —
/// which the C values below pick out: sub-vector, partial, full and multi-block.
///
/// The shape sweep picks the geometries that strand an edge mask: a plane one
/// row or one column wide, C of 1 and past a vector, a filter larger than a
/// vector, stride 2 with dilation 2 (the two compose, so the tap at the far
/// edge is read and the one past it is not), and 3D volumes with a kernel
/// shorter than the rank on one axis.

#include "nnops/ops/conv2d.hpp"
#include "nnops/ops/depthwise_conv.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"
#include "common/channel_last.hpp"

#include <vector>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <cstdint>
#include "common/cuda_test_helper.hpp"
#include <array>
#include "common/cuda_test_helper.hpp"

using namespace nnops;
using backend::cpu::half;

// The reference kernel is defined in the backend, so declare it here.
namespace nnops::backend::cpu::reference {
    void depthwise_conv_ref(const DepthwiseConvAttributes& attrs,
                            TensorView& output,
                            std::span<const TensorView> inputs,
                            const ComputeContext& ctx);
}

// ============================================================
// Quantized depthwise conv — s8/u8 in and out, PerTensor activation and
// output, PerChannel weight.
// ============================================================

static QuantParams make_per_tensor(float scale, int32_t zp) {
    QuantParams qp;
    qp.granularity = QuantGranularity::PerTensor;
    qp.scale = scale;
    qp.zero_point = zp;
    return qp;
}

static QuantParams make_per_channel(const std::vector<float>& scales,
                                    const std::vector<int32_t>& zps) {
    QuantParams qp;
    qp.granularity = QuantGranularity::PerChannel;
    qp.scale = 1.0f;      // unused when per-channel
    qp.zero_point = 0;
    qp.scale_data = scales.data();
    qp.zero_point_data = zps.data();
    qp.num_scales = static_cast<int64_t>(scales.size());
    return qp;
}

// ============================================================
// Depthwise conv — NHWC activation, HWCM filter
// ============================================================

/// Taps of a depthwise filter, whose shape is [C, 1, (KD,) KH, KW].
static int64_t dw_taps(const std::vector<int64_t>& w_shape)
{
    int64_t t = 1;
    for (size_t i = 2; i < w_shape.size(); ++i) { t *= w_shape[i]; }
    return t;
}

/// Product of the spatial dims of an [N, C, (D,) H, W] shape — a shape vector
/// or a TensorDesc's dims, which is a SmallVector.
template <class Shape>
static int64_t dw_spatial_elems(const Shape& shape)
{
    int64_t s = 1;
    for (size_t i = 2; i < shape.size(); ++i) { s *= shape[i]; }
    return s;
}

/// Dense [N, C, spatial...] desc for a channel-last [N, spatial..., C] output —
/// the order the references read and write.
static TensorDesc dense_from_cl(const TensorDesc& cl, int64_t N, int64_t C)
{
    TensorDesc d;
    d.rank = cl.rank;
    d.dtype = cl.dtype;
    d.layout = TensorLayout::Dense;
    d.dims.push_back(N);
    d.dims.push_back(C);
    for (int64_t i = 1; i + 1 < cl.rank; ++i) { d.dims.push_back(cl.dims[i]); }
    return d;
}

/// Channel-last [N, spatial..., C] dims for a dense [N, C, spatial...] shape.
static void cl_dims_from(const std::vector<int64_t>& dense, int64_t* out)
{
    const int64_t rank = static_cast<int64_t>(dense.size());
    out[0] = dense[0];
    for (int64_t d = 2; d < rank; ++d) { out[d - 1] = dense[d]; }
    out[rank - 1] = dense[1];
}

/// A dense [N, C, spatial...] desc re-expressed channel-last, for shape queries.
static TensorDesc cl_desc_of(const TensorDesc& dense, const std::vector<int64_t>& dense_shape)
{
    TensorDesc d = dense;
    int64_t dims[8] = {};
    cl_dims_from(dense_shape, dims);
    d.dims = std::span<const int64_t>(dims, dense_shape.size());
    d.layout = (dense_shape.size() == 5) ? TensorLayout::NDHWC : TensorLayout::NHWC;
    return d;
}

template <typename T>
static void test_vs_ref(const std::vector<int64_t>& in_shape,
                             const std::vector<int64_t>& w_shape,
                             const DepthwiseConvAttributes& attrs,
                             bool has_bias,
                             float tol)
{
    constexpr DataType dt = std::is_same_v<T, float> ? DataType::f32 : DataType::f16;
    const auto to_T = [](float v) -> T {
        if constexpr (std::is_same_v<T, float>) {
            return v;
        } else {
            T h;
            simd::s_store(&h, v);
            return h;
        }
    };
    const auto as_f = [](T v) -> float {
        if constexpr (std::is_same_v<T, float>) { return v; }
        else { return simd::s_load(&v); }
    };

    const int64_t N     = in_shape[0];
    const int64_t C     = in_shape[1];
    const int64_t inS   = dw_spatial_elems(in_shape);
    const int64_t taps  = dw_taps(w_shape);
    const int64_t srank = static_cast<int64_t>(in_shape.size()) - 2;
    const TensorLayout cl = (srank == 3) ? TensorLayout::NDHWC : TensorLayout::NHWC;

    auto [in_vec, in_channel_first] = test::make_random_tensor(in_shape);
    auto [w_vec,  w_channel_first]  = test::make_random_tensor(w_shape);
    std::vector<float> b_vec;
    TensorView b_channel_first;
    if (has_bias) {
        auto p = test::make_random_tensor({C});
        b_vec = std::move(p.first);
        b_channel_first = p.second;
    }

    // ---- Reference, in dense order ----------------------------------------------
    const TensorDesc ref_in[] = {cl_desc_of(in_channel_first.desc(), in_shape),
                                 w_channel_first.desc(), b_channel_first.desc()};
    TensorDesc ref_cl_desc;
    NNOPS_EXPECT_EQ(depthwise_conv_output_desc(
                        attrs, std::span<const TensorDesc>(ref_in, has_bias ? 3 : 2),
                        ref_cl_desc),
                    Status::ok);
    const TensorDesc ref_desc = dense_from_cl(ref_cl_desc, N, C);
    const int64_t outS  = ref_desc.numel() / (N * C);
    const int64_t out_n = N * C * outS;

    const auto residual_at = [](int64_t i) {
        return static_cast<float>(i % 5) * 0.5f - 1.0f;
    };
    std::vector<float> ref_buf(static_cast<size_t>(out_n));
    for (int64_t i = 0; attrs.add_to && i < out_n; ++i) {
        ref_buf[static_cast<size_t>(i)] = residual_at(i);
    }
    auto ref = test::make_channel_first(ref_desc, ref_buf.data());
    {
        ComputeContext ctx;
        const TensorView r[] = {in_channel_first, w_channel_first, b_channel_first};
        backend::cpu::reference::depthwise_conv_ref(
            attrs, ref, std::span<const TensorView>(r, has_bias ? 3 : 2), ctx);
    }

    // ---- The same values, in NHWC order ----------------------------------
    const auto in_cl_f = test::to_channel_last<float>(in_vec, N, C, inS);
    const auto w_cl_f  = test::depthwise_to_hwcm<float>(w_vec, C, taps);
    std::vector<T> in_cl(in_cl_f.size());
    std::vector<T> w_cl(w_cl_f.size());
    for (size_t i = 0; i < in_cl.size(); ++i) { in_cl[i] = to_T(in_cl_f[i]); }
    for (size_t i = 0; i < w_cl.size(); ++i)  { w_cl[i]  = to_T(w_cl_f[i]); }

    int64_t in_shape_cl[8] = {};
    cl_dims_from(in_shape, in_shape_cl);
    TensorView in_v(std::span<const int64_t>(in_shape_cl, in_shape.size()), dt,
                    in_cl.data(), cl);
    const int64_t KD = (srank == 3) ? w_shape[2] : 1;
    const int64_t KH = w_shape[w_shape.size() - 2];
    const int64_t KW = w_shape.back();
    const int64_t wsh[] = {KD, KH, KW, C};
    TensorView w_v(std::span<const int64_t>(wsh, 4), dt, w_cl.data(),
                   TensorLayout::HWCM);

    std::vector<T> b_cl;
    TensorView b_v;
    if (has_bias) {
        b_cl.resize(static_cast<size_t>(C));
        for (int64_t c = 0; c < C; ++c) {
            b_cl[static_cast<size_t>(c)] = to_T(b_vec[static_cast<size_t>(c)]);
        }
        const int64_t bsh[] = {C};
        b_v = TensorView(std::span<const int64_t>(bsh, 1), dt, b_cl.data());
    }

    const TensorDesc cl_in[] = {in_v.desc(), w_v.desc(), b_v.desc()};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(depthwise_conv_output_desc(
                        attrs, std::span<const TensorDesc>(cl_in, has_bias ? 3 : 2), out_desc),
                    Status::ok);
    NNOPS_EXPECT_TRUE(out_desc.layout == cl);
    NNOPS_EXPECT_EQ(out_desc.numel(), out_n);

    // The destination is pixel-major, so the shortcut has to be permuted the
    // same way the activation is.
    std::vector<T> res_cf(static_cast<size_t>(out_n));
    for (int64_t i = 0; attrs.add_to && i < out_n; ++i) {
        res_cf[static_cast<size_t>(i)] = to_T(residual_at(i));
    }
    std::vector<T> out_buf(attrs.add_to
                               ? test::to_channel_last<T>(res_cf, N, C, outS)
                               : std::vector<T>(static_cast<size_t>(out_n)));
    TensorView out_v(std::span<const int64_t>(out_desc.dims.data(), static_cast<size_t>(out_desc.rank)), dt, out_buf.data(), cl);

    NNOPS_EXPECT_TRUE(is_ok(depthwise_conv(attrs, out_v, in_v, w_v,
                                           has_bias ? b_v : TensorView{})));

    // ---- Back to dense order for the comparison ---------------------------------
    const auto got = test::to_channel_first<T>(out_buf, N, C, outS);
    for (int64_t i = 0; i < out_n; ++i) {
        NNOPS_EXPECT_NEAR(as_f(got[static_cast<size_t>(i)]),
                          ref_buf[static_cast<size_t>(i)], tol);
    }
}

NNOPS_TEST(dwconv_vs_ref_basic) {
    test_vs_ref<float>({2, 8, 16, 16}, {8, 1, 3, 3},
        DepthwiseConvAttributes{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}},
        false, 1e-4f);
}

NNOPS_TEST(dwconv_vs_ref_partial_block) {
    // C=5: an 8-lane call with three lanes masked; OH=7 leaves a three-row group.
    test_vs_ref<float>({1, 5, 9, 11}, {5, 1, 3, 3},
        DepthwiseConvAttributes{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}},
        false, 1e-4f);
}

NNOPS_TEST(dwconv_vs_ref_short_tail_block) {
    // C=12: one channel block whose second vector has four live lanes. The tail
    // vector has to store four lanes, not eight — a full store at a row's end
    // lands on the next row's first pixel, which the sweep already wrote.
    test_vs_ref<float>({1, 12, 7, 7}, {12, 1, 3, 3},
        DepthwiseConvAttributes{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}},
        false, 1e-4f);
    test_vs_ref<float>({1, 12, 5, 6}, {12, 1, 1, 1},
        DepthwiseConvAttributes{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}},
        true, 1e-4f);
}

NNOPS_TEST(dwconv_2d_rejects_a_depth_axis) {
    // A rank-4 activation has one depth plane: a KD or D pad makes the kernel's
    // tap lookup miss it, so the call is refused rather than returning the bias.
    DepthwiseConvAttributes kd{{2, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    DepthwiseConvAttributes pd{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}};
    float in_buf[8 * 4 * 4] = {};
    float w_buf[8 * 9] = {};
    float out_buf[8 * 4 * 4] = {};
    const int64_t ish[] = {1, 4, 4, 8};
    const int64_t wsh[] = {3, 3, 1, 8};
    const int64_t osh[] = {1, 4, 4, 8};
    for (const DepthwiseConvAttributes* a : {&kd, &pd}) {
        TensorView in_v(ish, DataType::f32, in_buf, TensorLayout::NHWC);
        TensorView w_v(wsh, DataType::f32, w_buf, TensorLayout::HWCM);
        TensorView out_v(osh, DataType::f32, out_buf, TensorLayout::NHWC);
        NNOPS_EXPECT_EQ(depthwise_conv(*a, out_v, in_v, w_v, TensorView{}),
                        Status::invalid_argument);
    }
}

NNOPS_TEST(dwconv_vs_ref_stride2_padding) {
    test_vs_ref<float>({1, 6, 14, 13}, {6, 1, 3, 3},
        DepthwiseConvAttributes{{1, 3, 3}, {1, 2, 2}, {1, 1, 1}, {0, 1, 1}},
        false, 1e-4f);
}

NNOPS_TEST(dwconv_vs_ref_dilation) {
    test_vs_ref<float>({1, 4, 10, 10}, {4, 1, 3, 3},
        DepthwiseConvAttributes{{1, 3, 3}, {1, 1, 1}, {1, 2, 2}, {0, 0, 0}},
        false, 1e-4f);
}

NNOPS_TEST(dwconv_vs_ref_bias) {
    test_vs_ref<float>({2, 8, 8, 8}, {8, 1, 3, 3},
        DepthwiseConvAttributes{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}},
        true, 1e-4f);
}

NNOPS_TEST(dwconv_vs_ref_add_to) {
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    attrs.add_to = true;
    test_vs_ref<float>({1, 3, 8, 8}, {3, 1, 3, 3}, attrs, false, 1e-4f);
}

NNOPS_TEST(dwconv_vs_ref_relu) {
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    attrs.epilogue.type = EpilogueActivateType::Relu;
    test_vs_ref<float>({1, 5, 6, 11}, {5, 1, 3, 3}, attrs, false, 1e-4f);
}

NNOPS_TEST(dwconv_vs_ref_pre_act) {
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    attrs.add_to = true;
    attrs.residual_pre_activation = true;
    attrs.epilogue.type = EpilogueActivateType::Relu;
    test_vs_ref<float>({1, 5, 6, 11}, {5, 1, 3, 3}, attrs, false, 1e-4f);
}

NNOPS_TEST(dwconv_vs_ref_pre_act_wide) {
    // C=17: the two-vector 3x3 kernel followed by the one-lane tail, both
    // reading their own destination before the epilogue.
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    attrs.add_to = true;
    attrs.residual_pre_activation = true;
    attrs.epilogue.type = EpilogueActivateType::Relu;
    test_vs_ref<float>({1, 17, 7, 7}, {17, 1, 3, 3}, attrs, true, 1e-4f);
}

NNOPS_TEST(dwconv_vs_ref_pre_act_generic) {
    // A 1x1 filter keeps the 1x1 shape off the 3x3 kernels and on the generic
    // row kernel.
    DepthwiseConvAttributes attrs{{1, 1, 1}, {1, 2, 2}, {1, 1, 1}, {0, 0, 0}};
    attrs.add_to = true;
    attrs.residual_pre_activation = true;
    attrs.epilogue.type = EpilogueActivateType::Relu;
    test_vs_ref<float>({1, 8, 9, 9}, {8, 1, 1, 1}, attrs, false, 1e-4f);
}

NNOPS_TEST(dwconv_vs_ref_f16_pre_act) {
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    attrs.add_to = true;
    attrs.residual_pre_activation = true;
    attrs.epilogue.type = EpilogueActivateType::Relu;
    test_vs_ref<backend::cpu::half>({1, 8, 10, 10}, {8, 1, 3, 3},
        attrs, false, 5e-3f);
}

NNOPS_TEST(dwconv_vs_ref_1x1_stride2) {
    test_vs_ref<float>({1, 8, 9, 9}, {8, 1, 1, 1},
        DepthwiseConvAttributes{{1, 1, 1}, {1, 2, 2}, {1, 1, 1}, {0, 0, 0}},
        false, 1e-4f);
}

NNOPS_TEST(dwconv_vs_ref_multi_block) {
    // C=17: one full sixteen-wide block plus a one-lane block; the plane is
    // small enough that the filter axis splits across tasks.
    test_vs_ref<float>({1, 17, 7, 7}, {17, 1, 3, 3},
        DepthwiseConvAttributes{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}},
        true, 1e-4f);
}

NNOPS_TEST(dwconv_vs_ref_f16) {
    test_vs_ref<backend::cpu::half>({1, 8, 10, 10}, {8, 1, 3, 3},
        DepthwiseConvAttributes{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}},
        false, 5e-3f);
}

NNOPS_TEST(dwconv_vs_ref_f16_wide) {
    // The two-vector 3x3 kernel is generic over T; half is a different
    // `v_load`/`v_fmadd`, so it gets its own wide case.
    test_vs_ref<backend::cpu::half>({1, 32, 10, 10}, {32, 1, 3, 3},
        DepthwiseConvAttributes{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}},
        true, 5e-3f);
}

NNOPS_TEST(dwconv_vs_ref_wide_stride2) {
    // C=16 is exactly one sixteen-wide block: the two-vector 3x3 kernel's
    // stride-2 instantiation, whose row table reads R*2+2 input rows instead of
    // R+2 — a different index set from the stride-1 cases above.
    test_vs_ref<float>({1, 16, 15, 15}, {16, 1, 3, 3},
        DepthwiseConvAttributes{{1, 3, 3}, {1, 2, 2}, {1, 1, 1}, {0, 1, 1}},
        true, 1e-4f);
}

NNOPS_TEST(dwconv_vs_ref_wide_block) {
    // C=48: three full sixteen-wide blocks, each handed to the two-vector 3x3
    // kernel at its own width. Passing the *remaining* channel count instead
    // routes the full blocks through the generic path — the same values, so
    // only a timing run would notice.
    test_vs_ref<float>({1, 48, 9, 9}, {48, 1, 3, 3},
        DepthwiseConvAttributes{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}},
        false, 1e-4f);
}

NNOPS_TEST(dwconv_ndhwc_vs_ref_3d) {
    test_vs_ref<float>({1, 4, 4, 6, 9}, {4, 1, 3, 3, 3},
        DepthwiseConvAttributes{{3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}},
        true, 1e-4f);
}

// ---- Quantized: same task grid, HWCM weight ------------------------------

template <typename InT, typename OutT, typename WT = InT>
static void dwconv_q_test(const std::vector<int64_t>& in_shape,
                               const std::vector<int64_t>& w_shape,
                               const DepthwiseConvAttributes& attrs,
                               const QuantParams& in_qp,
                               const QuantParams& w_qp,
                               const QuantParams& out_qp,
                               bool has_bias,
                               const std::vector<InT>& in_override = {},
                               const std::vector<WT>& w_override = {})
{
    // An integer destination requantizes; an fp one takes the dequantizing
    // store, whose bias is the destination's own type (see depthwise_conv.hpp).
    constexpr bool kFpOut = std::is_same_v<OutT, float> || std::is_same_v<OutT, half>;
    constexpr DataType in_dt  = std::is_same_v<InT, int8_t> ? DataType::s8 : DataType::u8;
    constexpr DataType w_dt   = std::is_same_v<WT, int8_t> ? DataType::s8 : DataType::u8;
    constexpr DataType out_dt = std::is_same_v<OutT, int8_t>   ? DataType::s8
                              : std::is_same_v<OutT, uint8_t> ? DataType::u8
                              : std::is_same_v<OutT, float>   ? DataType::f32
                                                              : DataType::f16;
    using BiasT = std::conditional_t<kFpOut, OutT, float>;
    constexpr DataType bias_dt = kFpOut ? out_dt : DataType::f32;

    auto numel = [](const std::vector<int64_t>& s) {
        int64_t n = 1;
        for (int64_t d : s) { n *= d; }
        return n;
    };
    const int64_t N     = in_shape[0];
    const int64_t C     = in_shape[1];
    const int64_t inS   = dw_spatial_elems(in_shape);
    const int64_t taps  = dw_taps(w_shape);
    const int64_t srank = static_cast<int64_t>(in_shape.size()) - 2;
    const TensorLayout cl = (srank == 3) ? TensorLayout::NDHWC : TensorLayout::NHWC;

    std::vector<InT> in_data(static_cast<size_t>(numel(in_shape)));
    std::vector<WT> w_data(static_cast<size_t>(numel(w_shape)));
    for (size_t i = 0; i < in_data.size(); ++i) {
        int32_t v = static_cast<int32_t>((i * 7 + 3) % 9) - 4;
        if constexpr (std::is_same_v<InT, uint8_t>) { v += 4; }
        in_data[i] = static_cast<InT>(v);
    }
    for (size_t i = 0; i < w_data.size(); ++i) {
        int32_t v = static_cast<int32_t>((i * 5 + 1) % 5) - 2;
        if constexpr (std::is_same_v<WT, uint8_t>) { v += 2; }
        w_data[i] = static_cast<WT>(v);
    }
    if (!in_override.empty()) {
        in_data = in_override;
    }
    if (!w_override.empty()) {
        w_data = w_override;
    }
    std::vector<BiasT> bias_data;
    if (has_bias) {
        std::vector<float> bf(static_cast<size_t>(C));
        for (int64_t c = 0; c < C; ++c) {
            bf[static_cast<size_t>(c)] = (c % 5) * 0.25f;
        }
        if constexpr (std::is_same_v<BiasT, half>) {
            bias_data = test::f32_to_f16(bf);
        } else {
            bias_data.assign(bf.begin(), bf.end());
        }
    }

    TensorView in_channel_first(std::span<const int64_t>(in_shape), in_dt, in_data.data(),
                       TensorLayout::Dense, in_qp);
    TensorView w_channel_first(std::span<const int64_t>(w_shape), w_dt, w_data.data(),
                      TensorLayout::Dense, w_qp);
    TensorView b_channel_first;
    if (has_bias) {
        const int64_t bsh[] = {C};
        b_channel_first = TensorView(std::span<const int64_t>(bsh, 1), bias_dt,
                            bias_data.data());
    }

    // ---- Reference, in dense order ----------------------------------------------
    const TensorDesc ref_in[] = {cl_desc_of(in_channel_first.desc(), in_shape),
                                 w_channel_first.desc(), b_channel_first.desc()};
    TensorDesc ref_cl_desc;
    NNOPS_EXPECT_EQ(depthwise_conv_output_desc(
                        attrs, std::span<const TensorDesc>(ref_in, has_bias ? 3 : 2),
                        ref_cl_desc),
                    Status::ok);
    const TensorDesc ref_dense = dense_from_cl(ref_cl_desc, N, C);
    const int64_t outS = ref_dense.numel() / (N * C);
    const int64_t n_out = N * C * outS;
    // A shortcut in the output's domain, so the pre- and post-epilogue orders
    // give different answers under a clamp or a ReLU.
    std::vector<OutT> residual_buf(static_cast<size_t>(n_out));
    for (int64_t i = 0; i < n_out; ++i) {
        if constexpr (kFpOut) {
            const float v = static_cast<float>(i % 5) * 0.5f - 1.0f;
            if constexpr (std::is_same_v<OutT, half>) {
                residual_buf[static_cast<size_t>(i)] = nnops::backend::cpu::float_to_half(v);
            } else {
                residual_buf[static_cast<size_t>(i)] = v;
            }
        } else {
            residual_buf[static_cast<size_t>(i)] = static_cast<OutT>(
                out_qp.zero_point + static_cast<int32_t>(i % 5) - 2);
        }
    }
    std::vector<OutT> ref_buf(static_cast<size_t>(n_out));
    if (attrs.add_to) {
        ref_buf = residual_buf;
    }
    TensorView ref_out(std::span<const int64_t>(ref_dense.dims.data(),
                                                static_cast<size_t>(ref_dense.rank)),
                       out_dt, ref_buf.data(), TensorLayout::Dense, out_qp);
    {
        ComputeContext ctx;
        const TensorView r[] = {in_channel_first, w_channel_first, b_channel_first};
        backend::cpu::reference::depthwise_conv_ref(
            attrs, ref_out, std::span<const TensorView>(r, has_bias ? 3 : 2),
            ctx);
    }

    // ---- The run: NHWC activation, HWCM filter ------------------------------------
    auto in_cl = test::to_channel_last<InT>(in_data, N, C, inS);
    auto w_cl  = test::depthwise_to_hwcm<WT>(w_data, C, taps);

    int64_t in_shape_cl[8] = {};
    cl_dims_from(in_shape, in_shape_cl);
    TensorView in_v(std::span<const int64_t>(in_shape_cl, in_shape.size()), in_dt,
                    in_cl.data(), cl, in_qp);
    const int64_t KD = (srank == 3) ? w_shape[2] : 1;
    const int64_t KH = w_shape[w_shape.size() - 2];
    const int64_t KW = w_shape.back();
    const int64_t wsh[] = {KD, KH, KW, C};
    TensorView w_v(std::span<const int64_t>(wsh, 4), w_dt, w_cl.data(),
                   TensorLayout::HWCM, w_qp);

    TensorView b_v;
    if (has_bias) {
        const int64_t bsh[] = {C};
        b_v = TensorView(std::span<const int64_t>(bsh, 1), bias_dt,
                         bias_data.data());
    }

    const TensorDesc cl_in[] = {in_v.desc(), w_v.desc(), b_channel_first.desc()};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(depthwise_conv_output_desc(
                        attrs, std::span<const TensorDesc>(cl_in, has_bias ? 3 : 2), out_desc),
                    Status::ok);
    NNOPS_EXPECT_TRUE(out_desc.layout == cl);

    std::vector<OutT> out_buf(attrs.add_to
                                  ? test::to_channel_last<OutT>(residual_buf, N, C, outS)
                                  : std::vector<OutT>(static_cast<size_t>(n_out)));
    TensorView out_v(std::span<const int64_t>(out_desc.dims.data(), static_cast<size_t>(out_desc.rank)), out_dt, out_buf.data(), cl, out_qp);
    NNOPS_EXPECT_TRUE(is_ok(depthwise_conv(attrs, out_v, in_v, w_v, b_v)));

    // ---- Compare in the output's domain -----------------------------------
    const auto got = test::to_channel_first<OutT>(out_buf, N, C, outS);
    const float out_scale = out_qp.scale;
    const float out_zero  = static_cast<float>(out_qp.zero_point);
    for (int64_t i = 0; i < n_out; ++i) {
        float fa, fb;
        if constexpr (kFpOut) {
            // The kernel and the reference accumulate the taps in the same
            // order but form the bias first here, so allow a few f32 steps (and
            // one half rounding at the store).
            fa = nnops::simd::s_load(&ref_buf[static_cast<size_t>(i)]);
            fb = nnops::simd::s_load(&got[static_cast<size_t>(i)]);
            NNOPS_EXPECT_NEAR(fa, fb, 1e-4f + 1e-3f * std::fabs(fa));
        } else {
            fa = (static_cast<float>(ref_buf[static_cast<size_t>(i)]) - out_zero) * out_scale;
            fb = (static_cast<float>(got[static_cast<size_t>(i)]) - out_zero) * out_scale;
            NNOPS_EXPECT_NEAR(fa, fb, out_scale * 1.001f);
        }
    }
}

NNOPS_TEST(dwconv_q_s8_to_s8) {
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}};
    std::vector<float> wscales(8, 1.0f);
    std::vector<int32_t> wzps(8, 0);
    dwconv_q_test<int8_t, int8_t>({1, 8, 8, 8}, {8, 1, 3, 3}, attrs,
        make_per_tensor(1.0f, 0), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), false);
}

NNOPS_TEST(dwconv_q_u8_to_u8_partial_bias) {
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    std::vector<float> wscales(5, 1.0f);
    std::vector<int32_t> wzps(5, 0);
    dwconv_q_test<uint8_t, uint8_t>({1, 5, 6, 6}, {5, 1, 3, 3}, attrs,
        make_per_tensor(1.0f, 0), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 128), true);
}

NNOPS_TEST(dwconv_q_s8_pre_act) {
    // The quantized route dequantizes the destination into the sum, so the
    // clamp sees the residual on the correct side of the output quantizer.
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    attrs.add_to = true;
    attrs.residual_pre_activation = true;
    attrs.epilogue.type = EpilogueActivateType::Relu;
    std::vector<float> wscales(8, 1.0f);
    std::vector<int32_t> wzps(8, 0);
    dwconv_q_test<int8_t, int8_t>({1, 8, 8, 8}, {8, 1, 3, 3}, attrs,
        make_per_tensor(1.0f, 0), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), true);
}

NNOPS_TEST(dwconv_q_u8_pre_act_clamp) {
    // u8 with a non-zero zero point and a clamp: the residual arrives as a
    // quantized value and must be dequantized around that zero point.
    DepthwiseConvAttributes attrs{{1, 2, 2}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}};
    attrs.add_to = true;
    attrs.residual_pre_activation = true;
    attrs.epilogue.min_clip = -0.25f;
    attrs.epilogue.max_clip = 0.75f;
    std::vector<float> wscales(5, 1.0f);
    std::vector<int32_t> wzps(5, 0);
    dwconv_q_test<uint8_t, uint8_t>({1, 5, 6, 6}, {5, 1, 2, 2}, attrs,
        make_per_tensor(1.0f, 128), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 128), true);
}

NNOPS_TEST(dwconv_q_short_tail_block) {
    // C=12: a single channel block with four live tail lanes. The quantized
    // staged route runs the same row kernel, so the tail store has to stop
    // after those four — a full-vector store would zero the next pixel's head
    // (the output zero point is what the earlier bug produced there).
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    attrs.epilogue.type = EpilogueActivateType::Relu;
    std::vector<float> wscales12(12, 1.0f);
    std::vector<int32_t> wzps12(12, 0);
    dwconv_q_test<uint8_t, uint8_t>({1, 12, 7, 7}, {12, 1, 3, 3}, attrs,
        make_per_tensor(1.0f, 0), make_per_channel(wscales12, wzps12),
        make_per_tensor(1.0f, 110), true);
    dwconv_q_test<int8_t, int8_t>({1, 12, 7, 7}, {12, 1, 3, 3}, attrs,
        make_per_tensor(1.0f, 0), make_per_channel(wscales12, wzps12),
        make_per_tensor(1.0f, 0), false);
    // The 1x1 shape takes the generic two-vector path with no padding at all,
    // so only the store's width can move a value.
    DepthwiseConvAttributes point{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}};
    dwconv_q_test<uint8_t, uint8_t>({1, 12, 6, 6}, {12, 1, 1, 1}, point,
        make_per_tensor(1.0f, 0), make_per_channel(wscales12, wzps12),
        make_per_tensor(1.0f, 110), false);
}

NNOPS_TEST(dwconv_q_multi_block_s8) {
    // C=17: two full vectors, a one-lane tail, and a split channel axis.
    DepthwiseConvAttributes attrs{{1, 2, 2}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}};
    std::vector<float> wscales(17, 1.0f);
    std::vector<int32_t> wzps(17, 0);
    dwconv_q_test<int8_t, int8_t>({1, 17, 5, 5}, {17, 1, 2, 2}, attrs,
        make_per_tensor(1.0f, 0), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), false);
}

NNOPS_TEST(dwconv_q_u8_wide_direct_path) {
    // C=32 is whole sixteen-lane blocks, which routes the activation through
    // the raw-code 3x3 kernels: the input scale folds into the weight and the
    // input zero point into the bias, with border taps corrected in the store.
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    attrs.epilogue.type = EpilogueActivateType::Relu6;
    std::vector<float> wscales(32);
    std::vector<int32_t> wzps(32);
    for (int c = 0; c < 32; ++c) {
        wscales[static_cast<size_t>(c)] = 0.01f * static_cast<float>(1 + c % 5);
        wzps[static_cast<size_t>(c)] = (c % 3) - 1;
    }
    dwconv_q_test<uint8_t, uint8_t>({1, 32, 8, 9}, {32, 1, 3, 3}, attrs,
        make_per_tensor(1.0f / 64.0f, 128), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f / 50.0f, 120), true);
}

// ---- The integer kernel's fast/general split and correction terms --------

NNOPS_TEST(dwconv_q_fast_asym_u8_act) {
    // u8 activation with a non-128 zero point against s8 symmetric weights:
    // AArch64 takes the fast s8 path, folding (128 - zp)·Σw into the
    // correction seeded on interior pixels and per valid tap on the border.
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    attrs.epilogue.type = EpilogueActivateType::Relu6;
    std::vector<float> wscales(24);
    std::vector<int32_t> wzps(24, 0);
    for (int c = 0; c < 24; ++c) {
        wscales[static_cast<size_t>(c)] = 0.02f * static_cast<float>(1 + c % 4);
    }
    dwconv_q_test<uint8_t, uint8_t, int8_t>({1, 24, 9, 11}, {24, 1, 3, 3}, attrs,
        make_per_tensor(1.0f / 32.0f, 100), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f / 64.0f, 110), true);
}

NNOPS_TEST(dwconv_q_fast_s8_act_nonzero_zp_stride2) {
    // s8 activation with a non-zero zero point (offset 0, correction -zp·Σw)
    // and a stride-2 3x3 window: borders exercise the per-tap correction.
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 2, 2}, {1, 1, 1}, {0, 1, 1}};
    attrs.epilogue.type = EpilogueActivateType::Relu;
    std::vector<float> wscales(16, 0.5f);
    std::vector<int32_t> wzps(16, 0);
    dwconv_q_test<int8_t, int8_t, int8_t>({1, 16, 8, 9}, {16, 1, 3, 3}, attrs,
        make_per_tensor(0.25f, 3), make_per_channel(wscales, wzps),
        make_per_tensor(0.5f, 0), true);
}

NNOPS_TEST(dwconv_q_general_weight_zp_fallback) {
    // A weight zero point that pushes the centered taps past s8 (2 - (-127) =
    // 129) rejects the fast path: the general int16 kernel must agree with the
    // reference with an activation zero point too.
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    attrs.epilogue.type = EpilogueActivateType::Relu;
    std::vector<float> wscales(8, 0.25f);
    std::vector<int32_t> wzps = {0, 0, 0, 0, 0, 0, 0, -127};
    dwconv_q_test<uint8_t, float, int8_t>({1, 8, 7, 7}, {8, 1, 3, 3}, attrs,
        make_per_tensor(0.125f, 100), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), true);
}

NNOPS_TEST(dwconv_q_fast_5x5_generic_geometry) {
    // 5x5 goes through the generic geometry with the integer fast path and an
    // activation zero point (offset correction on every border).
    DepthwiseConvAttributes attrs{{1, 5, 5}, {1, 1, 1}, {1, 1, 1}, {0, 2, 2}};
    attrs.epilogue.type = EpilogueActivateType::HardSwish;
    std::vector<float> wscales(8, 0.125f);
    std::vector<int32_t> wzps(8, 0);
    dwconv_q_test<uint8_t, uint8_t, int8_t>({1, 8, 9, 9}, {8, 1, 5, 5}, attrs,
        make_per_tensor(0.05f, 110), make_per_channel(wscales, wzps),
        make_per_tensor(0.04f, 100), true);
}

NNOPS_TEST(dwconv_q_fast_3d_asym) {
    // The 3-D generic geometry (volume taps) with the fast path and an
    // activation zero point.
    DepthwiseConvAttributes attrs{{3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}};
    std::vector<float> wscales(8, 0.25f);
    std::vector<int32_t> wzps(8, 0);
    dwconv_q_test<uint8_t, float, int8_t>({1, 8, 3, 4, 5}, {8, 1, 3, 3, 3}, attrs,
        make_per_tensor(0.125f, 100), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), false);
}

NNOPS_TEST(dwconv_q_fast_extreme_codes) {
    // Full-range s8: (-128) × (-128) = 16384 fits the s8×s8→s16 widening
    // product, and nine taps sum in int32 (no int16 partial sum). The u8
    // zero code paired with in_zp 0 checks the offset correction cancels.
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}};
    std::vector<float> wscales(8, 1.0f);
    std::vector<int32_t> wzps(8, 0);
    const std::vector<int8_t> in_s8(8 * 3 * 3, static_cast<int8_t>(-128));
    const std::vector<int8_t> w_s8(8 * 9, static_cast<int8_t>(-128));
    dwconv_q_test<int8_t, float, int8_t>({1, 8, 3, 3}, {8, 1, 3, 3}, attrs,
        make_per_tensor(1.0f, 0), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), false, in_s8, w_s8);
    const std::vector<uint8_t> in_u8(8 * 3 * 3, uint8_t{0});
    dwconv_q_test<uint8_t, float, int8_t>({1, 8, 3, 3}, {8, 1, 3, 3}, attrs,
        make_per_tensor(1.0f, 0), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), false, in_u8, w_s8);
}

NNOPS_TEST(dwconv_q_generic_paired_dilation) {
    // Dilation makes the 3x3 take the generic geometry (paired interior).
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 2, 2}, {0, 2, 2}};
    attrs.epilogue.type = EpilogueActivateType::Relu;
    std::vector<float> wscales(8, 0.25f);
    std::vector<int32_t> wzps(8, 0);
    dwconv_q_test<uint8_t, float, int8_t>({1, 8, 9, 9}, {8, 1, 3, 3}, attrs,
        make_per_tensor(0.125f, 100), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), false);
}

NNOPS_TEST(dwconv_q_generic_extreme_codes) {
    // Full-range s8 through the generic geometry: the -128 weight disables the
    // int16 paired path, so the exact per-tap widen lands on the right sum.
    DepthwiseConvAttributes attrs{{1, 5, 5}, {1, 1, 1}, {1, 1, 1}, {0, 2, 2}};
    std::vector<float> wscales(8, 1.0f);
    std::vector<int32_t> wzps(8, 0);
    const std::vector<int8_t> in_s8(8 * 5 * 5, static_cast<int8_t>(-128));
    const std::vector<int8_t> w_s8(8 * 25, static_cast<int8_t>(-128));
    dwconv_q_test<int8_t, float, int8_t>({1, 8, 5, 5}, {8, 1, 5, 5}, attrs,
        make_per_tensor(1.0f, 0), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), false, in_s8, w_s8);
}

// ---- The dequantizing store: an fp destination ---------------------------

NNOPS_TEST(dwconv_q_s8_to_f32) {
    // The quantized Conv2D's layer output: an s8 activation against per-channel
    // s8 weights, dequantized into f32 rather than requantized.
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    attrs.epilogue.type = EpilogueActivateType::Relu;
    std::vector<float> wscales = {0.5f, 0.75f, 1.0f, 1.5f, 2.0f, 0.25f, 1.25f, 0.625f};
    std::vector<int32_t> wzps = {-1, 0, 2, 0, -3, 1, 0, 4};
    dwconv_q_test<int8_t, float>({1, 8, 7, 7}, {8, 1, 3, 3}, attrs,
        make_per_tensor(0.125f, 3), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), true);
}

NNOPS_TEST(dwconv_q_u8_to_f32_pre_act_clamp) {
    // A pre-activation residual on the fp destination: the shortcut is an f32
    // value and joins the sum before the clamp.
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    attrs.add_to = true;
    attrs.residual_pre_activation = true;
    attrs.epilogue.min_clip = -0.25f;
    attrs.epilogue.max_clip = 1.5f;
    std::vector<float> wscales(5, 0.5f);
    std::vector<int32_t> wzps(5, 0);
    dwconv_q_test<uint8_t, float>({1, 5, 6, 6}, {5, 1, 3, 3}, attrs,
        make_per_tensor(0.25f, 128), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), true);
}

NNOPS_TEST(dwconv_q_s8_to_f32_add_to) {
    // Plain add_to: epilogue(conv) + residual, both in f32.
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    attrs.add_to = true;
    std::vector<float> wscales(8, 0.5f);
    std::vector<int32_t> wzps(8, 0);
    dwconv_q_test<int8_t, float>({1, 8, 6, 5}, {8, 1, 3, 3}, attrs,
        make_per_tensor(0.5f, 0), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), false);
}

NNOPS_TEST(dwconv_q_s8_to_f16) {
    // The f16 destination narrows once at the store; the bias is f16 too.
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}};
    std::vector<float> wscales(8, 0.5f);
    std::vector<int32_t> wzps(8, 0);
    dwconv_q_test<int8_t, half>({1, 8, 8, 8}, {8, 1, 3, 3}, attrs,
        make_per_tensor(0.25f, 0), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), true);
}

NNOPS_TEST(dwconv_q_s8_to_f32_tail) {
    // C=17 leaves a one-lane tail, so the masked DeqDst path runs.
    DepthwiseConvAttributes attrs{{1, 2, 2}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}};
    std::vector<float> wscales(17, 0.5f);
    std::vector<int32_t> wzps(17, 0);
    dwconv_q_test<int8_t, float>({1, 17, 5, 5}, {17, 1, 2, 2}, attrs,
        make_per_tensor(0.25f, 0), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), false);
}

NNOPS_TEST(dwconv_q_u8_act_s8_weight_to_f32) {
    // A u8 activation against an s8 weight: the QDQ pair an ONNX importer
    // produces. Each operand keeps its own type through the staging path.
    DepthwiseConvAttributes attrs{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    attrs.epilogue.type = EpilogueActivateType::Relu;
    std::vector<float> wscales = {0.5f, 0.75f, 1.0f, 1.5f, 2.0f, 0.25f, 1.25f, 0.625f};
    std::vector<int32_t> wzps = {-1, 0, 2, 0, -3, 1, 0, 4};
    dwconv_q_test<uint8_t, float, int8_t>({1, 8, 7, 7}, {8, 1, 3, 3}, attrs,
        make_per_tensor(0.125f, 128), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), true);
}

NNOPS_TEST(dwconv_q_s8_to_f32_3d) {
    // The 3D volume shares the kernel and the store.
    DepthwiseConvAttributes attrs{{3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}};
    std::vector<float> wscales(6, 0.5f);
    std::vector<int32_t> wzps(6, 0);
    dwconv_q_test<int8_t, float>({1, 6, 4, 5, 5}, {6, 1, 3, 3, 3}, attrs,
        make_per_tensor(0.25f, 0), make_per_channel(wscales, wzps),
        make_per_tensor(1.0f, 0), true);
}

// ============================================================
// Conv2D's depthwise geometry — group == in_channels runs on these kernels
// ============================================================

/// A Conv2D whose group count equals its input channels is the depthwise
/// geometry, and compute() hands it to these kernels instead of the grouped
/// GEMM. The filter arrives in the order the GEMM path carries rather than the
/// depthwise one, but the two index alike, so nothing is converted. Compare it
/// against depthwise_conv_ref on the same values.
static void conv2d_depthwise_vs_ref(const std::vector<int64_t>& in_shape,
                                    const DepthwiseConvAttributes& dw,
                                    bool has_bias)
{
    const int64_t N    = in_shape[0];
    const int64_t C    = in_shape[1];
    const int64_t H    = in_shape[2];
    const int64_t W    = in_shape[3];
    const int64_t S    = H * W;
    const int64_t KH   = dw.kernel_size[1];
    const int64_t KW   = dw.kernel_size[2];
    const int64_t taps = KH * KW;

    auto [in_vec, in_cf] = test::make_random_tensor(in_shape);
    auto [w_vec,  w_cf]  = test::make_random_tensor({C, 1, KH, KW});
    std::vector<float> b_vec;
    TensorView b_cf;
    if (has_bias) {
        auto p = test::make_random_tensor({C});
        b_vec = std::move(p.first);
        b_cf  = p.second;
    }

    // ---- The reference: the depthwise operator's own shape rule and kernel ---
    const TensorDesc ref_in[] = {cl_desc_of(in_cf.desc(), in_shape), w_cf.desc(),
                                 b_cf.desc()};
    TensorDesc ref_cl_desc;
    NNOPS_EXPECT_EQ(depthwise_conv_output_desc(
                        dw, std::span<const TensorDesc>(ref_in, has_bias ? 3 : 2),
                        ref_cl_desc),
                    Status::ok);
    const TensorDesc ref_desc = dense_from_cl(ref_cl_desc, N, C);
    const int64_t out_n = ref_cl_desc.numel();

    const auto residual_at = [](int64_t i) {
        return static_cast<float>(i % 5) * 0.5f - 1.0f;
    };
    std::vector<float> ref_buf(static_cast<size_t>(out_n));
    for (int64_t i = 0; dw.add_to && i < out_n; ++i) {
        ref_buf[static_cast<size_t>(i)] = residual_at(i);
    }
    auto ref = test::make_channel_first(ref_desc, ref_buf.data());
    {
        ComputeContext ctx;
        const TensorView r[] = {in_cf, w_cf, b_cf};
        backend::cpu::reference::depthwise_conv_ref(
            dw, ref, std::span<const TensorView>(r, has_bias ? 3 : 2), ctx);
    }

    // ---- Conv2D at the same geometry ----------------------------------------
    Conv2DAttributes attrs;
    attrs.kernel_size = {KH, KW};
    attrs.stride      = {dw.stride[1], dw.stride[2]};
    attrs.dilation    = {dw.dilation[1], dw.dilation[2]};
    attrs.padding     = {dw.padding[1], dw.padding[2]};
    attrs.groups      = C;
    attrs.epilogue    = dw.epilogue;
    attrs.add_to      = dw.add_to;
    attrs.residual_pre_activation = dw.residual_pre_activation;
    attrs.algorithm   = ConvAlgorithm::Depthwise;

    std::vector<float> out_buf(static_cast<size_t>(out_n));
    for (int64_t i = 0; dw.add_to && i < out_n; ++i) {
        out_buf[static_cast<size_t>(i)] = residual_at(i);
    }
    if (dw.add_to) {
        out_buf = test::to_channel_last<float>(out_buf, N, C, out_n / (N * C));
    }
    auto in_cl = test::to_channel_last<float>(in_vec, N, C, S);
    auto w_cl  = test::depthwise_to_hwcm<float>(w_vec, C, taps);

    // The dims are channel-last: [N, H, W, C].
    const int64_t in_cl_shape[] = {N, H, W, C};
    TensorView in_v(in_cl_shape, DataType::f32, in_cl.data(), TensorLayout::NHWC);
    const int64_t w_cl_shape[] = {KH, KW, 1, C};
    TensorView w_v(w_cl_shape, DataType::f32, w_cl.data(), TensorLayout::HWIO);

    const TensorDesc cl_in[] = {in_v.desc(), w_v.desc(), b_cf.desc()};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(conv2d_output_desc(
                        attrs, std::span<const TensorDesc>(cl_in, has_bias ? 3 : 2), out_desc),
                    Status::ok);
    NNOPS_EXPECT_EQ(out_desc.numel(), out_n);
    NNOPS_EXPECT_TRUE(out_desc.layout == TensorLayout::NHWC);

    auto out = test::make_channel_first(out_desc, out_buf.data());
    NNOPS_EXPECT_TRUE(is_ok(conv2d(attrs, out, in_v, w_v, has_bias ? b_cf : TensorView{})));
    out_buf = test::to_channel_first<float>(out_buf, N, C, out_desc.numel() / (N * C));

    for (int64_t i = 0; i < out_n; ++i) {
        NNOPS_EXPECT_NEAR(out_buf[static_cast<size_t>(i)],
                          ref_buf[static_cast<size_t>(i)], 1e-4f);
    }
}

NNOPS_TEST(conv2d_group_eq_channels_depthwise) {
    // Padding, bias and a relu epilogue: the pieces the depthwise route has to
    // carry across, not just the multiply-add. Also an NHWC activation and an
    // HWIO [KH, KW, 1, C] filter.
    DepthwiseConvAttributes dw{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    dw.epilogue.type = EpilogueActivateType::Relu;
    conv2d_depthwise_vs_ref({1, 8, 8, 9}, dw, true);
}

NNOPS_TEST(conv2d_group_eq_channels_depthwise_pre_act) {
    // The reroute forwards the flag: a Conv2D with group == in_channels must
    // not silently apply its shortcut after the activation.
    DepthwiseConvAttributes dw{{1, 3, 3}, {1, 1, 1}, {1, 1, 1}, {0, 1, 1}};
    dw.add_to = true;
    dw.residual_pre_activation = true;
    dw.epilogue.type = EpilogueActivateType::Relu;
    conv2d_depthwise_vs_ref({1, 8, 8, 9}, dw, true);
}

NNOPS_TEST(conv2d_group_eq_channels_depthwise_add_to) {
    // C=17 leaves a one-lane tail past two full vectors, and the filter is
    // smaller than its padding-free plane, so the output is not the input's size.
    DepthwiseConvAttributes dw{{1, 2, 2}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}};
    dw.add_to = true;
    conv2d_depthwise_vs_ref({1, 17, 7, 6}, dw, false);
}

/// The quantized pair through Conv2D: an s8 activation and an s8 HWIO filter
/// with an fp destination (the dequantizing store). The recommendation must
/// name Depthwise and compute() must reproduce the depthwise reference.
template <typename InT = int8_t, typename WT = int8_t>
static void conv2d_q_depthwise_vs_ref(int64_t C, bool epilogue)
{
    const int64_t N = 1, H = 7, W = 6, KH = 3, KW = 3;
    const int64_t OH = H, OW = W;  // pad 1
    const int64_t taps = KH * KW;

    std::vector<InT> in_cf(static_cast<size_t>(N * C * H * W));
    for (size_t i = 0; i < in_cf.size(); ++i) {
        int32_t v = static_cast<int32_t>((i * 7 + 3) % 9) - 4;
        if constexpr (std::is_same_v<InT, uint8_t>) { v += 4; }
        in_cf[i] = static_cast<InT>(v);
    }
    std::vector<WT> w_cf(static_cast<size_t>(C * taps));
    for (size_t i = 0; i < w_cf.size(); ++i) {
        int32_t v = static_cast<int32_t>((i * 5 + 1) % 5) - 2;
        if constexpr (std::is_same_v<WT, uint8_t>) { v += 2; }
        w_cf[i] = static_cast<WT>(v);
    }
    std::vector<float> wscales(static_cast<size_t>(C));
    std::vector<int32_t> wzps(static_cast<size_t>(C));
    for (int64_t c = 0; c < C; ++c) {
        wscales[static_cast<size_t>(c)] = 0.25f + 0.125f * static_cast<float>(c % 4);
        wzps[static_cast<size_t>(c)] = static_cast<int32_t>(c % 3) - 1;
    }
    std::vector<float> bias(static_cast<size_t>(C));
    for (int64_t c = 0; c < C; ++c) {
        bias[static_cast<size_t>(c)] = (c % 5) * 0.25f;
    }

    const QuantParams in_qp = make_per_tensor(
        0.125f, std::is_same_v<InT, uint8_t> ? 128 : 2);
    const QuantParams w_qp = make_per_channel(wscales, wzps);
    constexpr DataType in_dt = std::is_same_v<InT, int8_t> ? DataType::s8 : DataType::u8;
    constexpr DataType w_dt = std::is_same_v<WT, int8_t> ? DataType::s8 : DataType::u8;

    // ---- Reference: dense activation, HWCM filter, fp output ---------------
    const int64_t in_cf_shape[] = {N, C, H, W};
    const int64_t w_cf_shape[] = {C, 1, KH, KW};
    TensorView in_ref(std::span<const int64_t>(in_cf_shape, 4), in_dt, in_cf.data(),
                      TensorLayout::Dense, in_qp);
    TensorView w_ref(std::span<const int64_t>(w_cf_shape, 4), w_dt, w_cf.data(),
                     TensorLayout::Dense, w_qp);
    const int64_t b_shape[] = {C};
    TensorView b_ref(std::span<const int64_t>(b_shape, 1), DataType::f32, bias.data());

    DepthwiseConvAttributes dw;
    dw.kernel_size = {1, KH, KW};
    dw.stride = {1, 1, 1};
    dw.dilation = {1, 1, 1};
    dw.padding = {0, 1, 1};
    if (epilogue) {
        dw.epilogue.type = EpilogueActivateType::Relu;
    }
    const TensorDesc ref_in[] = {cl_desc_of(in_ref.desc(), {N, C, H, W}), w_ref.desc(),
                                 b_ref.desc()};
    TensorDesc ref_cl_desc;
    NNOPS_EXPECT_EQ(depthwise_conv_output_desc(dw, std::span<const TensorDesc>(ref_in, 3),
                                               ref_cl_desc), Status::ok);
    TensorDesc ref_desc = dense_from_cl(ref_cl_desc, N, C);
    // The depthwise op's descriptor query reports the input's dtype (the
    // destination is the caller's view); this call writes f32.
    ref_desc.dtype = DataType::f32;
    const int64_t n_out = ref_cl_desc.numel();
    std::vector<float> ref_buf(static_cast<size_t>(n_out));
    auto ref_v = test::make_channel_first(ref_desc, ref_buf.data());
    {
        ComputeContext cctx;
        const TensorView r[] = {in_ref, w_ref, b_ref};
        backend::cpu::reference::depthwise_conv_ref(dw, ref_v,
                                                    std::span<const TensorView>(r, 3), cctx);
    }

    // ---- The call: channel-last activation, HWIO filter, f32 output --------
    Conv2DAttributes attrs;
    attrs.kernel_size = {KH, KW};
    attrs.stride = {1, 1};
    attrs.dilation = {1, 1};
    attrs.padding = {1, 1};
    attrs.groups = C;
    if (epilogue) {
        attrs.epilogue.type = EpilogueActivateType::Relu;
    }

    auto in_cl = test::to_channel_last<InT>(in_cf, N, C, H * W);
    auto w_cl = test::depthwise_to_hwcm<WT>(w_cf, C, taps);
    const int64_t in_cl_shape[] = {N, H, W, C};
    const int64_t w_cl_shape[] = {KH, KW, 1, C};
    TensorView in_v(in_cl_shape, in_dt, in_cl.data(), TensorLayout::NHWC, in_qp);
    TensorView w_v(w_cl_shape, w_dt, w_cl.data(), TensorLayout::HWIO, w_qp);
    TensorView b_v(std::span<const int64_t>(b_shape, 1), DataType::f32, bias.data());

    // The recommendation must name the route compute() will take.
    Conv2DAttributes rec = attrs;
    conv2d_recommend_attrs(rec, in_v.desc(), w_v.desc(), ComputeContext{});
    NNOPS_EXPECT_TRUE(rec.algorithm == ConvAlgorithm::Depthwise);
    attrs = rec;

    const TensorDesc cl_in[] = {in_v.desc(), w_v.desc(), b_v.desc()};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(conv2d_output_desc(attrs, std::span<const TensorDesc>(cl_in, 3), out_desc),
                    Status::ok);
    NNOPS_EXPECT_TRUE(out_desc.dtype == DataType::f32);
    NNOPS_EXPECT_TRUE(out_desc.layout == TensorLayout::NHWC);

    std::vector<float> out_buf(static_cast<size_t>(n_out));
    TensorView out_v(std::span<const int64_t>(out_desc.dims.data(),
                                              static_cast<size_t>(out_desc.rank)),
                     out_desc.dtype, out_buf.data(), TensorLayout::NHWC);
    NNOPS_EXPECT_TRUE(is_ok(conv2d(attrs, out_v, in_v, w_v, b_v)));

    const auto got = test::to_channel_first<float>(out_buf, N, C, n_out / (N * C));
    for (int64_t i = 0; i < n_out; ++i) {
        const float fa = ref_buf[static_cast<size_t>(i)];
        const float fb = got[static_cast<size_t>(i)];
        NNOPS_EXPECT_NEAR(fa, fb, 1e-4f + 1e-3f * std::fabs(fa));
    }
    NNOPS_EXPECT_TRUE(OH * OW == n_out / (N * C));
}

NNOPS_TEST(conv2d_depthwise_quantized_fp_out) {
    conv2d_q_depthwise_vs_ref(8, true);
}

NNOPS_TEST(conv2d_depthwise_quantized_fp_out_tail) {
    // C=17 exercises the masked store and the split channel axis.
    conv2d_q_depthwise_vs_ref(17, false);
}

NNOPS_TEST(conv2d_depthwise_quantized_u8_act_s8_weight) {
    // The ONNX QDQ pairing: a u8 activation against an s8 per-channel weight,
    // dequantizing into an f32 output. The kernels read each operand through
    // its own integer type.
    conv2d_q_depthwise_vs_ref<uint8_t, int8_t>(8, true);
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_depthwise_conv {

using namespace nnops;
using namespace nnops::test;

namespace {

struct DwCase {
    std::vector<int64_t> in_shape;   // NHWC [N, H, W, C] or NDHWC [N, D, H, W, C]
    std::array<int64_t, 3> kernel = {1, 3, 3};
    std::array<int64_t, 3> stride = {1, 1, 1};
    std::array<int64_t, 3> dilation = {1, 1, 1};
    std::array<int64_t, 3> padding = {0, 0, 0};
    Epilogue epilogue{};
    DataType dtype = DataType::f32;
    bool bias = false;
    bool add_to = false;
};

std::pair<float, float> tolerance(DataType dt)
{
    return dt == DataType::f16 ? std::pair<float, float>{kF16AccumTol, 2e-2f}
                               : std::pair<float, float>{1e-5f, 1e-5f};
}

void run_case(const DwCase& c, const char* what)
{
    DepthwiseConvAttributes attrs;
    attrs.kernel_size = c.kernel;
    attrs.stride = c.stride;
    attrs.dilation = c.dilation;
    attrs.padding = c.padding;
    attrs.epilogue = c.epilogue;
    attrs.add_to = c.add_to;

    const int64_t C = c.in_shape.back();   // the channel is the innermost dim
    const int64_t srank = static_cast<int64_t>(c.in_shape.size()) - 2;
    const bool three_d = srank == 3;
    const TensorLayout in_layout =
        three_d ? TensorLayout::NDHWC : TensorLayout::NHWC;

    HostTensor in = make_host_random(c.in_shape, c.dtype, false, 17, -1.0f, 1.0f,
                                     in_layout);

    // The HWCM [(KD,) KH, KW, C] filter, whose every tap is a contiguous run of C.
    std::vector<int64_t> w_shape;
    if (three_d) { w_shape.push_back(c.kernel[0]); }
    w_shape.push_back(c.kernel[1]);
    w_shape.push_back(c.kernel[2]);
    w_shape.push_back(C);
    HostTensor w = make_host_random(w_shape, c.dtype, false, 23, -0.5f, 0.5f,
                                    TensorLayout::HWCM);

    HostTensor b;
    if (c.bias) {
        b = make_host_random(std::vector<int64_t>{C}, c.dtype, false, 29, -0.25f,
                             0.25f);
    }

    std::vector<TensorDesc> descs = {in.view.desc(), w.view.desc()};
    if (c.bias) { descs.push_back(b.view.desc()); }

    const std::vector<TensorDesc> outs = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return depthwise_conv_output_desc(at, d, o); }, descs);
    NNOPS_EXPECT_TRUE(!outs.empty());
    const TensorDesc od = outs.front();
    NNOPS_EXPECT_TRUE(od.layout == in_layout);

    // add_to reads the destination, so both runs must start from the same bytes.
    const auto seed = [&](uint64_t s) {
        return c.add_to ? make_host_random(od.dims, od.dtype, false, s, -1.0f,
                                           1.0f, in_layout)
                        : make_host_zeroed(od.dims, od.dtype, false, in_layout);
    };
    HostTensor out_ref = seed(41);
    HostTensor out_dev = seed(41);

    std::vector<TensorView> cpu_ins = {in.view, w.view};
    if (c.bias) { cpu_ins.push_back(b.view); }
    const auto call = [&](TensorView& o, std::span<const TensorView> i,
                          const ComputeContext& cctx) {
        const TensorView b = i.size() > 2 ? i[2] : TensorView{};
        return depthwise_conv(attrs, o, i[0], i[1], b, cctx);
    };
    cpu_run_fn(call, out_ref.view, cpu_ins);


    DeviceTensor din = to_device(in);
    DeviceTensor dw = to_device(w);
    DeviceTensor db;
    std::vector<TensorView> dev_ins = {din.view, dw.view};
    if (c.bias) {
        db = to_device(b);
        dev_ins.push_back(db.view);
    }
    DeviceTensor dout = alloc_like(out_dev.view, out_dev);
    cuda_run_fn(call, dout.view, dev_ins);
    from_device(dout, out_dev);

    const auto [tol_abs, tol_rel] = tolerance(c.dtype);
    expect_same(out_dev, out_ref, tol_abs, tol_rel, what);
}

}  // namespace

// ============================================================
// NHWC
// ============================================================

NNOPS_TEST(cuda_dwconv_vector_lane) {
    // C = 4 (f32) and 8 (f16) divide the 16 B vector exactly; 5 and 17 leave a
    // scalar tail, both a short one and one longer than a vector.
    for (int64_t C : {4, 5, 8, 17}) {
        for (DataType dt : {DataType::f32, DataType::f16}) {
            if (dt == DataType::f32 && (C == 8 || C == 17)) { continue; }
            DwCase c;
            c.in_shape = {2, 9, 11, C};
            c.dtype = dt;
            run_case(c, "cuda_dwconv_vector_lane");
        }
    }
}

NNOPS_TEST(cuda_dwconv_window) {
    DwCase c;
    c.in_shape = {1, 14, 13, 16};
    c.stride = {1, 2, 2};
    c.padding = {0, 1, 1};
    c.bias = true;
    run_case(c, "cuda_dwconv_window");

    c.in_shape = {1, 10, 10, 8};
    c.stride = {1, 1, 1};
    c.dilation = {1, 2, 2};
    c.padding = {0, 0, 0};
    c.epilogue.type = EpilogueActivateType::HardSwish;
    c.add_to = true;
    run_case(c, "cuda_dwconv_window");
}

NNOPS_TEST(cuda_dwconv_f16) {
    DwCase c;
    c.in_shape = {1, 7, 7, 8};
    c.dtype = DataType::f16;
    c.kernel = {1, 1, 1};
    c.stride = {1, 2, 2};
    run_case(c, "cuda_dwconv_f16");
    c.kernel = {1, 3, 3};
    c.stride = {1, 1, 1};
    c.padding = {0, 1, 1};
    c.epilogue.type = EpilogueActivateType::Gelu;
    c.bias = true;
    run_case(c, "cuda_dwconv_f16");
}

NNOPS_TEST(cuda_dwconv_3d) {
    DwCase c;
    c.in_shape = {1, 3, 5, 6, 8};
    c.kernel = {2, 2, 2};
    c.stride = {1, 1, 1};
    run_case(c, "cuda_dwconv_3d");
    c.kernel = {3, 3, 3};
    c.padding = {1, 1, 1};
    c.bias = true;
    c.add_to = true;
    run_case(c, "cuda_dwconv_3d");
}
}  // namespace cuda_merged_merged_depthwise_conv
#endif  // NNOPS_HAS_CUDA
