/// @file test_depthwise_transpose_conv.cpp
/// @brief DepthwiseTransposeConv2D tests on NHWC activations.
///
/// The same values in both orders — dense order plus the raw [C, 1, KH, KW]
/// filter for the reference, NHWC plus TensorFlow's [KH][KW][C] filter (HWCM)
/// for the kernel. The route reads the filter as the graph holds it, so the
/// only plumbing is the transpose between the orders.
///
/// The cases sweep the branch structure rather than only the shapes: stride 1
/// takes the contiguous-store lane, stride 2 the residue-class split; a 1x1
/// kernel leaves the interior window empty, dilation moves the taps; the
/// channel counts pick out sub-vector, partial, full and multi-block sweeps.
///
/// The threaded cases run the same call on a real pool and compare bytes:
/// every output element is accumulated by exactly one task in a fixed tap
/// order, so the thread count may not change the result.

#include "nnops/ops/transpose_conv2d.hpp"
#include "nnops/ops/depthwise_transpose_conv.hpp"
#include "nnops/core/compute_context.hpp"
#include "nnops/detail/half.hpp"
#include "common/test_harness.hpp"
#include "common/cpu_pool.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"
#include "common/channel_last.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_test_helper.hpp"

using namespace nnops;
using nnops::backend::cpu::half;

// The reference kernel is defined in tests/reference/.
namespace nnops::backend::cpu::reference {
    void depthwise_transpose_conv_ref(const DepthwiseTransposeConv2DAttributes& attrs,
                                      TensorView& output,
                                      std::span<const TensorView> inputs,
                                      const ComputeContext& ctx);
}

// ============================================================
// The route
// ============================================================

template <class Shape>
static int64_t dwt_spatial_elems(const Shape& shape)
{
    int64_t s = 1;
    for (size_t i = 2; i < shape.size(); ++i) { s *= shape[i]; }
    return s;
}

/// Channel-last [N, H, W, C] dims for a dense [N, C, H, W] shape.
static void dwt_cl_dims(const std::vector<int64_t>& dense, int64_t* out)
{
    out[0] = dense[0];
    out[1] = dense[2];
    out[2] = dense[3];
    out[3] = dense[1];
}

template <typename T>
static void test_vs_ref(const std::vector<int64_t>& in_shape,
                                     const std::vector<int64_t>& w_shape,
                                     const DepthwiseTransposeConv2DAttributes& attrs,
                                     bool has_bias = false,
                                     float tol = 1e-4f)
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

    const int64_t N   = in_shape[0];
    const int64_t C   = in_shape[1];
    const int64_t inS = dwt_spatial_elems(in_shape);
    const int64_t taps = w_shape[2] * w_shape[3];

    auto [in_vec, in_channel_first] = test::make_random_tensor(in_shape);
    auto [w_vec,  w_channel_first]  = test::make_random_tensor(w_shape);
    std::vector<float> b_vec;
    TensorView b_channel_first;
    if (has_bias) {
        auto p = test::make_random_tensor({C});
        b_vec = std::move(p.first);
        b_channel_first = p.second;
    }

    // ---- Reference, in dense order ---------------------------------------------
    // Shape inference speaks channel-last whatever the storage.
    int64_t cl_dims[4] = {};
    dwt_cl_dims(in_shape, cl_dims);
    TensorDesc in_for_shape = in_channel_first.desc();
    in_for_shape.dims = std::span<const int64_t>(cl_dims, 4);
    in_for_shape.layout = TensorLayout::NHWC;
    const TensorDesc ref_in[] = {
        in_for_shape, w_channel_first.desc(), b_channel_first.desc()};
    TensorDesc ref_cl_desc;
    NNOPS_EXPECT_EQ(depthwise_transpose_conv2d_output_desc(
                        attrs, std::span<const TensorDesc>(ref_in, has_bias ? 3 : 2),
                        ref_cl_desc),
                    Status::ok);
    const int64_t outS  = ref_cl_desc.numel() / (N * C);
    const int64_t out_n = N * C * outS;
    const int64_t ref_dims[] = {N, C, ref_cl_desc.dims[1], ref_cl_desc.dims[2]};
    TensorDesc ref_desc;
    ref_desc.rank = 4;
    ref_desc.dims = std::span<const int64_t>(ref_dims, 4);
    ref_desc.dtype = dt;
    ref_desc.layout = TensorLayout::Dense;

    // The residual, snapshotted before the reference overwrites its copy.
    std::vector<float> res_cf(static_cast<size_t>(out_n), 0.0f);
    if (attrs.add_to) {
        for (int64_t i = 0; i < out_n; ++i) {
            res_cf[static_cast<size_t>(i)] =
                static_cast<float>(i % 5) * 0.5f - 1.0f;
        }
    }
    std::vector<float> ref_buf(res_cf);
    auto ref = test::make_channel_first(ref_desc, ref_buf.data());
    {
        ComputeContext ctx;
        const TensorView r[] = {in_channel_first, w_channel_first, b_channel_first};
        backend::cpu::reference::depthwise_transpose_conv_ref(
            attrs, ref, std::span<const TensorView>(r, has_bias ? 3 : 2), ctx);
    }

    // ---- The same values, in NHWC/HWCM order -----------------------------------
    const auto in_cl_f = test::to_channel_last<float>(in_vec, N, C, inS);
    const auto w_cl_f  = test::depthwise_to_hwcm<float>(w_vec, C, taps);
    std::vector<T> in_cl(in_cl_f.size());
    std::vector<T> w_cl(w_cl_f.size());
    for (size_t i = 0; i < in_cl.size(); ++i) { in_cl[i] = to_T(in_cl_f[i]); }
    for (size_t i = 0; i < w_cl.size(); ++i)  { w_cl[i]  = to_T(w_cl_f[i]); }

    int64_t in_shape_cl[4] = {};
    dwt_cl_dims(in_shape, in_shape_cl);
    TensorView in_v(std::span<const int64_t>(in_shape_cl, 4), dt, in_cl.data(),
                    TensorLayout::NHWC);
    const int64_t wsh[] = {w_shape[2], w_shape[3], C};
    TensorView w_v(std::span<const int64_t>(wsh, 3), dt, w_cl.data(),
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
    NNOPS_EXPECT_EQ(depthwise_transpose_conv2d_output_desc(
                        attrs, std::span<const TensorDesc>(cl_in, has_bias ? 3 : 2), out_desc),
                    Status::ok);
    NNOPS_EXPECT_TRUE(out_desc.layout == TensorLayout::NHWC);
    NNOPS_EXPECT_EQ(out_desc.numel(), out_n);

    // The same residual, permuted into the NHWC order the kernel writes.
    std::vector<T> out_buf(static_cast<size_t>(out_n), to_T(0.0f));
    if (attrs.add_to) {
        const auto res_cl = test::to_channel_last<float>(res_cf, N, C, outS);
        for (size_t i = 0; i < out_buf.size(); ++i) {
            out_buf[i] = to_T(res_cl[i]);
        }
    }
    TensorView out_v(std::span<const int64_t>(out_desc.dims.data(), static_cast<size_t>(out_desc.rank)), dt, out_buf.data(), TensorLayout::NHWC);

    NNOPS_EXPECT_TRUE(is_ok(depthwise_transpose_conv2d(
        attrs, out_v, in_v, w_v, has_bias ? b_v : TensorView{})));

    // ---- Back to dense order for the comparison --------------------------------
    const auto got = test::to_channel_first<T>(out_buf, N, C, outS);
    for (int64_t i = 0; i < out_n; ++i) {
        NNOPS_EXPECT_NEAR(as_f(got[static_cast<size_t>(i)]),
                          ref_buf[static_cast<size_t>(i)], tol);
    }
}

// ============================================================
// Shape table
// ============================================================

NNOPS_TEST(dwtconv_vs_ref_basic) {
    test_vs_ref<float>({2, 16, 10, 10}, {16, 1, 3, 3},
        DepthwiseTransposeConv2DAttributes{{3, 3}, {1, 1}, {1, 1}, {0, 0}, {0, 0}},
        false, 1e-4f);
}

NNOPS_TEST(dwtconv_vs_ref_partial_block) {
    // Five channels: one vector chunk, a scalar tail.
    test_vs_ref<float>({1, 5, 8, 9}, {5, 1, 3, 3},
        DepthwiseTransposeConv2DAttributes{{3, 3}, {2, 2}, {1, 1}, {1, 1}, {0, 0}},
        false, 1e-4f);
}

NNOPS_TEST(dwtconv_vs_ref_multi_block) {
    // Seventeen channels cross the 16-wide chunk boundary and end on a
    // one-channel tail.
    test_vs_ref<float>({1, 17, 7, 9}, {17, 1, 3, 3},
        DepthwiseTransposeConv2DAttributes{{3, 3}, {1, 1}, {1, 1}, {1, 1}, {0, 0}},
        true, 1e-4f);
}

NNOPS_TEST(dwtconv_vs_ref_stride2_dilation) {
    test_vs_ref<float>({1, 8, 9, 10}, {8, 1, 3, 3},
        DepthwiseTransposeConv2DAttributes{{3, 3}, {2, 2}, {2, 2}, {0, 0}, {0, 0}},
        false, 1e-4f);
}

NNOPS_TEST(dwtconv_vs_ref_add_to_relu) {
    DepthwiseTransposeConv2DAttributes attrs{{3, 3}, {2, 2}, {1, 1}, {1, 1}, {0, 0}};
    attrs.add_to = true;
    attrs.epilogue.type = EpilogueActivateType::Relu;
    test_vs_ref<float>({1, 6, 6, 11}, {6, 1, 3, 3}, attrs, false, 1e-4f);
}

NNOPS_TEST(dwtconv_vs_ref_pre_act) {
    // Seventeen channels end on a one-lane tail past the vector chunks, so the
    // residual load runs through the same partial-block staging as the store.
    DepthwiseTransposeConv2DAttributes attrs{{3, 3}, {1, 1}, {1, 1}, {1, 1}, {0, 0}};
    attrs.epilogue.type = EpilogueActivateType::Relu;
    attrs.add_to = true;
    attrs.residual_pre_activation = true;
    test_vs_ref<float>({1, 17, 7, 9}, {17, 1, 3, 3}, attrs, true, 1e-4f);
}

NNOPS_TEST(dwtconv_vs_ref_f16_pre_act) {
    DepthwiseTransposeConv2DAttributes attrs{{3, 3}, {2, 2}, {1, 1}, {1, 1}, {0, 0}};
    attrs.epilogue.type = EpilogueActivateType::Relu;
    attrs.add_to = true;
    attrs.residual_pre_activation = true;
    test_vs_ref<half>({1, 24, 9, 9}, {24, 1, 3, 3}, attrs, false,
                                   test::kF16AccumTol);
}

NNOPS_TEST(dwtconv_vs_ref_output_padding) {
    test_vs_ref<float>({2, 4, 6, 8}, {4, 1, 3, 3},
        DepthwiseTransposeConv2DAttributes{{3, 3}, {2, 2}, {1, 1}, {0, 0}, {1, 1}},
        true, 1e-4f);
}

NNOPS_TEST(dwtconv_vs_ref_1x1_stride2) {
    test_vs_ref<float>({1, 8, 9, 9}, {8, 1, 1, 1},
        DepthwiseTransposeConv2DAttributes{{1, 1}, {2, 2}, {1, 1}, {0, 0}, {0, 0}},
        false, 1e-4f);
}

NNOPS_TEST(dwtconv_vs_ref_f16) {
    test_vs_ref<half>({1, 8, 8, 10}, {8, 1, 3, 3},
        DepthwiseTransposeConv2DAttributes{{3, 3}, {1, 1}, {1, 1}, {1, 1}, {0, 0}},
        true, test::kF16AccumTol);
    test_vs_ref<half>({1, 24, 9, 9}, {24, 1, 3, 3},
        DepthwiseTransposeConv2DAttributes{{3, 3}, {2, 2}, {1, 1}, {1, 1}, {0, 0}},
        false, test::kF16AccumTol);
}

// ============================================================
// Threading
// ============================================================

using nnops::test::SimplePool;

namespace {

struct ThreadCase {
    int64_t in[4];
    int64_t kh, kw, sh, sw, ph, pw;
};

}  // namespace

NNOPS_TEST(dwtconv_threaded_matches_serial) {
    const ThreadCase cases[] = {
        {{1, 48, 22, 22}, 3, 3, 2, 2, 1, 1},
        {{2, 17, 18, 19}, 3, 3, 1, 1, 1, 1},
        {{1, 8, 16, 16},   1, 1, 2, 2, 0, 0},
        // Row grids too small for the pool: the route splits each row's residue
        // steps into strips here, so the serial run must agree.
        {{1, 3, 5, 7},     3, 3, 1, 1, 1, 1},
        {{2, 2, 4, 4},     3, 3, 2, 2, 1, 1},
    };

    for (const auto& c : cases) {
        DepthwiseTransposeConv2DAttributes attrs{
            {c.kh, c.kw}, {c.sh, c.sw}, {1, 1}, {c.ph, c.pw}, {0, 0}};

        auto [in_vec, _] = test::make_random_tensor(
            std::span<const int64_t>(c.in, 4));
        auto [w_vec, __] = test::make_random_tensor({c.in[1], 1, c.kh, c.kw});

        const auto in_cl = test::to_channel_last<float>(in_vec, c.in[0], c.in[1],
                                                        c.in[2] * c.in[3]);
        const auto w_cl = test::depthwise_to_hwcm<float>(w_vec, c.in[1], c.kh * c.kw);
        const int64_t in_dims_cl[] = {c.in[0], c.in[2], c.in[3], c.in[1]};
        TensorView in(std::span<const int64_t>(in_dims_cl, 4), DataType::f32,
                      const_cast<float*>(in_cl.data()), TensorLayout::NHWC);
        const int64_t wsh[] = {c.kh, c.kw, c.in[1]};
        TensorView w(std::span<const int64_t>(wsh, 3), DataType::f32,
                     const_cast<float*>(w_cl.data()), TensorLayout::HWCM);

        const TensorDesc in_desc[] = {in.desc(), w.desc()};
        TensorDesc out_desc;
        NNOPS_EXPECT_EQ(depthwise_transpose_conv2d_output_desc(attrs, in_desc, out_desc),
                        Status::ok);
        const size_t out_numel = static_cast<size_t>(out_desc.numel());

        std::vector<float> serial(out_numel);
        TensorView serial_v(std::span<const int64_t>(out_desc.dims.data(), static_cast<size_t>(out_desc.rank)), DataType::f32, serial.data(),
                            TensorLayout::NHWC);
        NNOPS_EXPECT_TRUE(is_ok(depthwise_transpose_conv2d(attrs, serial_v, in, w, {})));

        for (int nthreads : {2, 4, 8}) {
            SimplePool pool(nthreads);
            ComputeContext ctx;
            ctx.cpu = pool.cpu;

            std::vector<float> threaded(out_numel);
            TensorView out_v(std::span<const int64_t>(out_desc.dims.data(), static_cast<size_t>(out_desc.rank)), DataType::f32, threaded.data(),
                             TensorLayout::NHWC);
            NNOPS_EXPECT_TRUE(is_ok(depthwise_transpose_conv2d(attrs, out_v, in, w, {}, ctx)));

            const bool same = std::memcmp(serial.data(), threaded.data(),
                                          out_numel * sizeof(float)) == 0;
            NNOPS_EXPECT_TRUE(same);
            if (!same) {
                throw std::runtime_error(
                    "dwtconv threaded mismatch (" + std::to_string(nthreads) +
                    " threads)");
            }
        }
    }
}

// ============================================================
// Descriptor and refusals
// ============================================================

NNOPS_TEST(dwtconv_output_desc) {
    const int64_t ishape[] = {2, 7, 9, 4};   // [N, H, W, C]
    std::vector<float> in_buf(2 * 4 * 7 * 9, 0.0f);
    TensorView in(std::span<const int64_t>(ishape, 4), DataType::f32, in_buf.data(),
                  TensorLayout::NHWC);
    const int64_t wshape[] = {3, 3, 4};
    std::vector<float> w_buf(3 * 3 * 4, 0.0f);
    TensorView w(std::span<const int64_t>(wshape, 3), DataType::f32, w_buf.data(),
                 TensorLayout::HWCM);

    DepthwiseTransposeConv2DAttributes attrs{{3, 3}, {2, 2}, {1, 1}, {1, 1}, {1, 1}};

    const TensorDesc in_desc[] = {in.desc(), w.desc()};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(depthwise_transpose_conv2d_output_desc(attrs, in_desc, out_desc),
                    Status::ok);
    NNOPS_EXPECT_EQ(out_desc.rank, 4);
    // [N, OH, OW, C]
    NNOPS_EXPECT_EQ(out_desc.dims[0], 2);
    NNOPS_EXPECT_EQ(out_desc.dims[3], 4);
    // (7-1)*2 - 2 + 1*(3-1) + 1 + 1 = 14; (9-1)*2 - 2 + 2 + 1 + 1 = 18
    NNOPS_EXPECT_EQ(out_desc.dims[1], 14);
    NNOPS_EXPECT_EQ(out_desc.dims[2], 18);
    NNOPS_EXPECT_TRUE(out_desc.layout == TensorLayout::NHWC);
    NNOPS_EXPECT_TRUE(out_desc.dtype == DataType::f32);
}

NNOPS_TEST(dwtconv_refusals) {
    DepthwiseTransposeConv2DAttributes attrs{{3, 3}, {1, 1}, {1, 1}, {0, 0}, {0, 0}};

    const int64_t ishape[] = {1, 4, 6, 6};
    std::vector<float> in_buf(4 * 36, 0.0f);
    TensorView in(std::span<const int64_t>(ishape, 4), DataType::f32, in_buf.data(),
                  TensorLayout::NHWC);
    const int64_t wshape[] = {3, 3, 4};
    std::vector<float> w_buf(3 * 3 * 4, 0.0f);
    TensorView w(std::span<const int64_t>(wshape, 3), DataType::f32, w_buf.data(),
                 TensorLayout::HWCM);
    const TensorDesc in_desc[] = {in.desc(), w.desc()};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(depthwise_transpose_conv2d_output_desc(attrs, in_desc, out_desc),
                    Status::ok);
    std::vector<float> out_buf(static_cast<size_t>(out_desc.numel()));
    auto out = test::make_channel_first(out_desc, out_buf.data());

    // An NHWC activation takes the transpose-conv [C, 1, KH, KW] filter as well
    // as HWCM, but one filter per channel is the geometry here: a multiplier is
    // refused.
    {
        auto [wm_vec, wm] = test::make_random_tensor({4, 2, 3, 3});
        NNOPS_EXPECT_TRUE(depthwise_transpose_conv2d(attrs, out, in, wm, {}) ==
                          Status::invalid_argument);
    }

    // Channel counts must agree.
    {
        auto [w3_vec, w3] = test::make_random_tensor({3, 1, 3, 3});
        NNOPS_EXPECT_TRUE(depthwise_transpose_conv2d(attrs, out, in, w3, {}) ==
                          Status::invalid_argument);
    }

    // Only f32/f16 here: an s8 weight selects the quantized route (whose own
    // suite covers it), and an s8 activation against an fp weight is a mixed
    // pair no route takes.
    {
        std::vector<int8_t> in_i8(4 * 36, 1);
        TensorView in_s8(std::span<const int64_t>(ishape, 4), DataType::s8,
                         in_i8.data(), TensorLayout::NHWC);
        NNOPS_EXPECT_TRUE(depthwise_transpose_conv2d(attrs, out, in_s8, w, {}) ==
                          Status::unsupported);
    }
}

// ============================================================
// TransposeConv2D's depthwise geometry — group == in_channels runs on these
// kernels
// ============================================================

/// A TransposeConv2D whose group count equals its input channels is the
/// depthwise geometry, and compute() hands it to these kernels instead of the
/// per-group col GEMM. Its filter is [IC, OC/G, KH, KW] = [C, 1, KH, KW], which
/// an NHWC activation has repacked. Compare against
/// depthwise_transpose_conv_ref on the same values.
static void transpose_conv2d_depthwise_vs_ref(
    const std::vector<int64_t>& in_shape,
    const DepthwiseTransposeConv2DAttributes& dw,
    bool has_bias)
{
    const int64_t N  = in_shape[0];
    const int64_t C  = in_shape[1];
    const int64_t H  = in_shape[2];
    const int64_t W  = in_shape[3];
    const int64_t S  = H * W;
    const int64_t KH = dw.kernel_size[0];
    const int64_t KW = dw.kernel_size[1];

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
    int64_t cl_dims[4] = {};
    dwt_cl_dims(in_shape, cl_dims);
    TensorDesc in_for_shape = in_cf.desc();
    in_for_shape.dims = std::span<const int64_t>(cl_dims, 4);
    in_for_shape.layout = TensorLayout::NHWC;
    const TensorDesc ref_in[] = {in_for_shape, w_cf.desc(), b_cf.desc()};
    TensorDesc ref_cl_desc;
    NNOPS_EXPECT_EQ(depthwise_transpose_conv2d_output_desc(
                        dw, std::span<const TensorDesc>(ref_in, has_bias ? 3 : 2),
                        ref_cl_desc),
                    Status::ok);
    const int64_t out_n = ref_cl_desc.numel();
    const int64_t out_S = out_n / (N * C);
    const int64_t ref_dims[] = {N, C, ref_cl_desc.dims[1], ref_cl_desc.dims[2]};
    TensorDesc ref_desc;
    ref_desc.rank = 4;
    ref_desc.dims = std::span<const int64_t>(ref_dims, 4);
    ref_desc.dtype = DataType::f32;
    ref_desc.layout = TensorLayout::Dense;

    std::vector<float> res_cf(static_cast<size_t>(out_n), 0.0f);
    if (dw.add_to) {
        for (int64_t i = 0; i < out_n; ++i) {
            res_cf[static_cast<size_t>(i)] = static_cast<float>(i % 5) * 0.5f - 1.0f;
        }
    }
    std::vector<float> ref_buf(res_cf);
    auto ref = test::make_channel_first(ref_desc, ref_buf.data());
    {
        ComputeContext ctx;
        const TensorView r[] = {in_cf, w_cf, b_cf};
        backend::cpu::reference::depthwise_transpose_conv_ref(
            dw, ref, std::span<const TensorView>(r, has_bias ? 3 : 2), ctx);
    }

    // ---- TransposeConv2D at the same geometry --------------------------------
    TransposeConv2DAttributes attrs;
    attrs.kernel_size    = dw.kernel_size;
    attrs.stride         = dw.stride;
    attrs.dilation       = dw.dilation;
    attrs.padding        = dw.padding;
    attrs.output_padding = dw.output_padding;
    attrs.groups         = C;
    attrs.epilogue       = dw.epilogue;
    attrs.add_to         = dw.add_to;
    attrs.residual_pre_activation = dw.residual_pre_activation;
    attrs.algorithm      = TransposeConv2DAlgorithm::Depthwise;

    // A residual is a logical [N,C,OH,OW] value, so the NHWC buffer takes it
    // permuted rather than in the dense order it was built in.
    std::vector<float> out_buf(res_cf);
    if (dw.add_to) {
        out_buf = test::to_channel_last<float>(res_cf, N, C, out_S);
    }
    auto in_cl = test::to_channel_last<float>(in_vec, N, C, S);
    const int64_t in_cl_shape[] = {N, H, W, C};
    TensorView in_v(in_cl_shape, DataType::f32, in_cl.data(), TensorLayout::NHWC);

    const TensorDesc cl_in[] = {in_v.desc(), w_cf.desc(), b_cf.desc()};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(transpose_conv2d_output_desc(
                        attrs, std::span<const TensorDesc>(cl_in, has_bias ? 3 : 2), out_desc),
                    Status::ok);
    NNOPS_EXPECT_EQ(out_desc.numel(), out_n);
    NNOPS_EXPECT_TRUE(out_desc.layout == TensorLayout::NHWC);

    auto out = test::make_channel_first(out_desc, out_buf.data());
    NNOPS_EXPECT_TRUE(is_ok(transpose_conv2d(
        attrs, out, in_v, w_cf, has_bias ? b_cf : TensorView{})));
    out_buf = test::to_channel_first<float>(out_buf, N, C, out_S);

    for (int64_t i = 0; i < out_n; ++i) {
        NNOPS_EXPECT_NEAR(out_buf[static_cast<size_t>(i)],
                          ref_buf[static_cast<size_t>(i)], 1e-4f);
    }
}

NNOPS_TEST(tconv2d_group_eq_channels_depthwise) {
    DepthwiseTransposeConv2DAttributes dw{{3, 3}, {1, 1}, {1, 1}, {1, 1}, {0, 0}};
    dw.epilogue.type = EpilogueActivateType::Relu;
    transpose_conv2d_depthwise_vs_ref({1, 8, 8, 9}, dw, true);
}

NNOPS_TEST(tconv2d_group_eq_channels_depthwise_add_to) {
    // C=17 leaves a one-lane tail past two full vectors; stride 2 makes the
    // output plane a different size from the input's.
    DepthwiseTransposeConv2DAttributes dw{{2, 2}, {2, 2}, {1, 1}, {0, 0}, {0, 0}};
    dw.add_to = true;
    transpose_conv2d_depthwise_vs_ref({1, 17, 7, 6}, dw, false);
}

NNOPS_TEST(tconv2d_group_eq_channels_depthwise_pre_act) {
    DepthwiseTransposeConv2DAttributes dw{{2, 2}, {2, 2}, {1, 1}, {0, 0}, {0, 0}};
    dw.epilogue.type = EpilogueActivateType::Relu;
    dw.add_to = true;
    dw.residual_pre_activation = true;
    transpose_conv2d_depthwise_vs_ref({1, 17, 7, 6}, dw, false);
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_depthwise_transpose_conv {

using namespace nnops;
using namespace nnops::test;

namespace {

struct DwCase {
    int64_t n = 1, c = 17, ih = 9, iw = 9;
    int64_t kh = 3, kw = 3;
    int64_t sh = 1, sw = 1;
    int64_t dh = 1, dw = 1;
    int64_t ph = 1, pw = 1;
    int64_t oph = 0, opw = 0;
    DataType dtype = DataType::f32;
    bool use_bias = false;
    bool add_to = false;
    bool pre_act = false;
    /// NHWC activation carrying the [C][1][KH][KW] filter, the form the
    /// grouped TransposeConv2D passes through unconverted.
    bool filter_channel_first = false;
    Epilogue epilogue{};
};

/// Run one case on both backends over the same bytes and compare.
void run_case(const DwCase& c, const char* what)
{
    DepthwiseTransposeConv2DAttributes attrs;
    attrs.kernel_size = {c.kh, c.kw};
    attrs.stride = {c.sh, c.sw};
    attrs.dilation = {c.dh, c.dw};
    attrs.padding = {c.ph, c.pw};
    attrs.output_padding = {c.oph, c.opw};
    attrs.add_to = c.add_to;
    attrs.residual_pre_activation = c.pre_act;
    attrs.epilogue = c.epilogue;

    const TensorLayout layout = TensorLayout::NHWC;

    // NHWC dims are the storage order: [N, H, W, C].
    HostTensor act = make_host_random(std::vector<int64_t>{c.n, c.ih, c.iw, c.c},
                                      c.dtype, false, 23, -0.5f, 0.5f, layout);
    const bool hwcm = !c.filter_channel_first;
    HostTensor wgt = hwcm
        ? make_host_random(std::vector<int64_t>{c.kh, c.kw, c.c}, c.dtype, false,
                           29, -0.25f, 0.25f, TensorLayout::HWCM)
        : make_host_random(std::vector<int64_t>{c.c, 1, c.kh, c.kw}, c.dtype,
                           false, 29, -0.25f, 0.25f);
    HostTensor bias;
    if (c.use_bias) {
        bias = make_host_random(std::vector<int64_t>{c.c}, c.dtype, false, 31,
                                -0.25f, 0.25f);
    }

    std::vector<TensorDesc> descs = {act.view.desc(), wgt.view.desc()};
    if (c.use_bias) { descs.push_back(bias.view.desc()); }

    const std::vector<TensorDesc> outs = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return depthwise_transpose_conv2d_output_desc(at, d, o); }, descs);
    NNOPS_EXPECT_TRUE(!outs.empty());
    const TensorDesc od = outs.front();

    // The residual seed is the same on both sides; a plain case starts at zero.
    const auto seed = [&](uint64_t s) {
        return c.add_to ? make_host_random(od.dims, od.dtype, false, s, 0.0f, 0.5f,
                                           layout)
                        : make_host_zeroed(od.dims, od.dtype, false, layout);
    };
    HostTensor out_ref = seed(37);
    HostTensor out_dev = seed(37);

    std::vector<TensorView> cpu_ins = {act.view, wgt.view};
    if (c.use_bias) { cpu_ins.push_back(bias.view); }
    const auto call = [&](TensorView& o, std::span<const TensorView> i,
                          const ComputeContext& cctx) {
        const TensorView b = i.size() > 2 ? i[2] : TensorView{};
        return depthwise_transpose_conv2d(attrs, o, i[0], i[1], b, cctx);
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

    const float tol_abs = c.dtype == DataType::f16 ? kF16AccumTol : 1e-3f;
    const float tol_rel = c.dtype == DataType::f16 ? 2e-2f : 1e-4f;
    expect_same(out_dev, out_ref, tol_abs, tol_rel, what);
}

}  // namespace

// ============================================================
// NHWC
// ============================================================

NNOPS_TEST(cuda_dwt_nhwc) {
    for (DataType dt : {DataType::f32, DataType::f16}) {
        DwCase c;
        c.c = 16; c.dtype = dt; c.use_bias = true;
        run_case(c, "cuda_dwt_last");
        c.sh = c.sw = 2;
        run_case(c, "cuda_dwt_last_stride2");
    }
}

NNOPS_TEST(cuda_dwt_nhwc_narrow) {
    // Channels that are not a whole 16 B vector and a row that is not aligned:
    // the entry's scalar fallback, not the 16 B lane.
    for (DataType dt : {DataType::f32, DataType::f16}) {
        for (int64_t ch : {int64_t(5), int64_t(7)}) {
            DwCase c;
            c.c = ch; c.ih = c.iw = 5; c.dtype = dt;
            run_case(c, "cuda_dwt_last_narrow");
        }
    }
}

NNOPS_TEST(cuda_dwt_nhwc_filter_form) {
    // The grouped route hands an NHWC activation its [C][1][KH][KW]
    // filter; the entry reads it in place rather than repacking.
    DwCase c;
    c.c = 12; c.ih = c.iw = 6; c.filter_channel_first = true;
    run_case(c, "cuda_dwt_last_cf_filter");
}

NNOPS_TEST(cuda_dwt_epilogue_quant) {
    static const float scales[16] = {0.05f, 0.07f, 0.06f, 0.08f, 0.04f, 0.09f, 0.055f, 0.065f,
                                     0.045f, 0.075f, 0.05f, 0.085f, 0.06f, 0.07f, 0.08f, 0.055f};
    static const int32_t zps[16] = {3, -2, 1, 0, 4, -5, 2, 1, -1, 3, 0, 2, -3, 4, 1, -2};
    for (EpilogueQuantType qt : {EpilogueQuantType::Requantize,
                                 EpilogueQuantType::Dequantize}) {
        Epilogue ep;
        ep.type = EpilogueActivateType::Relu;
        ep.quant = qt;
        ep.quant_scales = scales;
        ep.quant_zero_points = zps;
        ep.quant_param_count = 16;
        DwCase c;
        c.c = 16; c.ih = c.iw = 9; c.use_bias = true;
        c.epilogue = ep;
        run_case(c, "cuda_dwt_epilogue_quant");
        c.add_to = true;
        c.pre_act = true;
        run_case(c, "cuda_dwt_epilogue_quant_add_to");
    }
}
}  // namespace cuda_merged_merged_depthwise_transpose_conv
#endif  // NNOPS_HAS_CUDA
