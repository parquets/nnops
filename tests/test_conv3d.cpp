/// @file test_conv3d.cpp
/// @brief Conv3D correctness tests (CPU and CUDA) — NDHWC, f32/f16 and int8.
///
/// Two kinds of case: hand-computed small shapes that pin exact output values,
/// and random cases against reference::conv3d_channel_first_ref
/// (tests/reference). The golden is dense, so each case converts
/// its activation to NDHWC for the operator and converts the operator's output
/// back for the comparison. The pitched cases give the output or the filter a
/// row stride wider than its row, which is what selects the staged write pass
/// and the gather fallback respectively.
///
/// Input:   [N, ID, IH, IW, IC] (channel-last, NDHWC)
/// Weight:  [KD, KH, KW, IC/G, OC] (DHWIO — TensorFlow's conv3d filter)
/// Output:  [N, OD, OH, OW, OC]

#include "nnops/ops/conv3d.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"
#include "common/channel_last.hpp"
#include "common/compare.hpp"
#include "common/cpu_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <thread>
#include <vector>
#include <cstdint>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_test_helper.hpp"

using namespace nnops;

/// Pool sizes the threaded cases run under. `NNOPS_TEST_THREADS` (a comma list,
/// e.g. "1,2,3,4,5,6") overrides the defaults — the test-side twin of the
/// benches' NNOPS_BENCH_THREADS.
static std::vector<int> test_thread_counts(std::initializer_list<int> defaults)
{
    const char* s = std::getenv("NNOPS_TEST_THREADS");
    if (s == nullptr) {
        return std::vector<int>(defaults);
    }
    std::vector<int> out;
    for (const char* p = s; *p != '\0';) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) { // a separator, not a number
            ++p;
            continue;
        }
        if (v > 0 && v <= 1024) {
            out.push_back(static_cast<int>(v));
        }
        p = end;
    }
    return out.empty() ? std::vector<int>(defaults) : out;
}

// Defined in tests/reference/; the dense-order scalar golden.
namespace nnops::backend::cpu::reference {
    void conv3d_channel_first_ref(const Conv3DAttributes& attrs,
                                  TensorView& output,
                                  std::span<const TensorView> inputs,
                                  const ComputeContext& ctx);
    void conv3d_int8_ref(const Conv3DAttributes& attrs,
                         TensorView& output,
                         std::span<const TensorView> inputs,
                         const ComputeContext& ctx);
}

/// Space @p v's logical rows back to back — what the comparison reads, so a
/// pitched view can be checked against a dense one.
static std::vector<float> depitch(const TensorView& v, int64_t row_len)
{
    std::vector<float> out(static_cast<size_t>(v.numel()));
    const float* p = v.ptr<float>();
    const int64_t stride = v.row_stride_elems();
    const int64_t rows = v.numel() / row_len;
    for (int64_t r = 0; r < rows; ++r) {
        std::copy_n(p + r * stride, row_len, out.data() + r * row_len);
    }
    return out;
}

/// Zero the logical rows of @p v, or seed them row by row from a dense buffer.
static void init_rows(TensorView& v, const std::vector<float>& seed, int64_t row_len)
{
    float* p = v.ptr<float>();
    const int64_t stride = v.row_stride_elems();
    const int64_t rows = v.numel() / row_len;
    for (int64_t r = 0; r < rows; ++r) {
        if (seed.empty()) {
            std::fill_n(p + r * stride, row_len, 0.0f);
        } else {
            std::copy_n(seed.data() + r * row_len, row_len, p + r * stride);
        }
    }
}

/// Query, allocate, pack — the two-step prepack contract, returning the blob
/// view.
static TensorView prepack_filter(const Conv3DAttributes& attrs, const TensorView& weight,
                                 std::vector<uint8_t>& blob)
{
    ComputeContext ctx;
    TensorDesc q;
    NNOPS_EXPECT_EQ(conv3d_prepack_weight_desc(attrs, weight, ctx, q), Status::ok);
    NNOPS_EXPECT_TRUE(q.rank > 0);
    const int64_t pitch = q.row_stride_elems * static_cast<int64_t>(data_type_stride_unit(q.dtype));
    const TensorView shape_view(std::span<const int64_t>(q.dims.data(), static_cast<size_t>(q.rank)), q.dtype, nullptr, pitch, q.layout,
                                weight.quant_params());
    blob.assign(shape_view.storage_bytes(), 0);
    TensorView pv(std::span<const int64_t>(q.dims.data(), static_cast<size_t>(q.rank)), q.dtype, blob.data(), pitch, q.layout, weight.quant_params());
    NNOPS_EXPECT_EQ(conv3d_prepack_weight(attrs, weight, pv, ctx), Status::ok);
    return pv;
}

/// One case against the scalar golden. `residual` fills the destination with a
/// mixed-sign tensor first, so add_to's two orders cannot agree by accident.
/// `pitch_w` gives the filter rows a wider stride (the gather fallback) and
/// `pitch_out` does the same to the output rows (the staged write pass).
/// `packed` hands the operator the prepacked blob instead of the raw filter.
static void test_vs_ref(const std::vector<int64_t>& in_shape,
                        const std::vector<int64_t>& w_shape,
                        const Conv3DAttributes& attrs,
                        bool has_bias = false,
                        bool residual = false,
                        bool pitch_w = false,
                        bool pitch_out = false,
                        bool packed = false)
{
    const int64_t N = in_shape[0];
    const int64_t IC = in_shape[1];
    const int64_t in_spatial = in_shape[2] * in_shape[3] * in_shape[4];
    const int64_t OC = w_shape[4];

    auto [in_vec, in_cf] = test::make_random_tensor(in_shape);
    auto [w_vec,  w_view]  = test::make_random_tensor(w_shape);
    // The operator takes the filter tagged DHWIO; the reference reads the same
    // element order densely.
    TensorView w_dhwio(w_shape, DataType::f32, w_vec.data(), TensorLayout::DHWIO);
    std::vector<float> b_vec;
    TensorView b_view;
    if (has_bias) {
        auto p = test::make_random_tensor({OC});
        b_vec = std::move(p.first);
        b_view = p.second;
    }

    auto in_cl = test::to_channel_last<float>(in_vec, N, IC, in_spatial);
    // Channel-last dims: [N, ID, IH, IW, IC].
    const int64_t in_dims[] = {in_shape[0], in_shape[2], in_shape[3], in_shape[4], in_shape[1]};
    TensorView in_view(in_dims, DataType::f32, in_cl.data(), TensorLayout::NDHWC);

    // A pitched filter: same values, rows pushed apart. The operator has to notice
    // it cannot read the filter as one flat matrix.
    std::vector<float> w_pad;
    TensorView w_op = w_dhwio;
    if (pitch_w) {
        const int64_t row_len = w_dhwio.row_stride_elems();
        const int64_t rows = w_dhwio.numel() / row_len;
        const int64_t pitch =
            ((row_len * static_cast<int64_t>(sizeof(float)) + 31) / 32) * 32 + 32;
        w_pad.assign(static_cast<size_t>(rows * (pitch / 4)), 0.0f);
        for (int64_t r = 0; r < rows; ++r) {
            std::copy_n(w_vec.data() + r * row_len, row_len,
                        w_pad.data() + r * (pitch / 4));
        }
        w_op = TensorView(std::span<const int64_t>(w_shape), DataType::f32,
                          w_pad.data(), pitch, TensorLayout::DHWIO);
    }

    std::vector<uint8_t> blob;
    TensorView w_use = w_op;
    if (packed) {
        w_use = prepack_filter(attrs, w_op, blob);
    }

    TensorDesc out_desc;
    if (has_bias) {
        const TensorDesc d[] = {in_view.desc(), w_use.desc(), b_view.desc()};
        NNOPS_EXPECT_EQ(conv3d_output_desc(attrs, d, out_desc), Status::ok);
    } else {
        const TensorDesc d[] = {in_view.desc(), w_use.desc()};
        NNOPS_EXPECT_EQ(conv3d_output_desc(attrs, d, out_desc), Status::ok);
    }
    const auto numel = static_cast<size_t>(out_desc.numel());
    // The output desc is channel-last: [N, OD, OH, OW, OC].
    const int64_t OD = out_desc.dims[1];
    const int64_t OH = out_desc.dims[2];
    const int64_t OW = out_desc.dims[3];
    const int64_t out_spatial = OD * OH * OW;
    const int64_t out_row = OW * OC;
    // The reference reads and writes dense [N, OC, OD, OH, OW].
    const int64_t ref_dims[] = {N, OC, OD, OH, OW};

    std::vector<float> seed_cf;
    std::vector<float> seed_cl;
    if (residual) {
        seed_cl = test::make_random_tensor(std::span<const int64_t>(out_desc.dims.data(), static_cast<size_t>(out_desc.rank))).first;
        seed_cf = test::to_channel_first<float>(seed_cl, N, OC, out_spatial);
    }

    // The operator's output: dense, or one row pitch wide.
    std::vector<float> out_buf(numel);
    TensorView out = test::make_channel_first(out_desc, out_buf.data());
    if (pitch_out) {
        const int64_t pitch = out_desc.row_pitch(32) + 32;
        out_buf.assign(static_cast<size_t>((numel / out_row) * (pitch / 4)), 0.0f);
        out = TensorView(std::span<const int64_t>(out_desc.dims.data(), static_cast<size_t>(out_desc.rank)), DataType::f32, out_buf.data(), pitch,
                         TensorLayout::NDHWC);
    }
    init_rows(out, seed_cl, out_row);
    {
        ComputeContext ctx;
        const TensorView bias = has_bias ? b_view : TensorView{};
        NNOPS_EXPECT_EQ(conv3d(attrs, out, in_view, w_use, bias, ctx), Status::ok);
    }

    std::vector<float> ref_buf = seed_cf.empty() ? std::vector<float>(numel, 0.0f) : seed_cf;
    TensorView out_ref(std::span<const int64_t>(ref_dims, 5), DataType::f32, ref_buf.data());
    {
        ComputeContext ctx;
        if (has_bias) {
            const TensorView ins[] = {in_cf, w_view, b_view};
            backend::cpu::reference::conv3d_channel_first_ref(attrs, out_ref, ins, ctx);
        } else {
            const TensorView ins[] = {in_cf, w_view};
            backend::cpu::reference::conv3d_channel_first_ref(attrs, out_ref, ins, ctx);
        }
    }

    const std::vector<float> got_cl = pitch_out ? depitch(out, out_row) : out_buf;
    const auto got_cf = test::to_channel_first<float>(got_cl, N, OC, out_spatial);
    TensorView got_view(std::span<const int64_t>(ref_dims, 5), DataType::f32,
                        const_cast<float*>(got_cf.data()));
    NNOPS_EXPECT_TRUE(test::allclose(got_view, out_ref, 1e-4f, 1e-4f));
}

NNOPS_TEST(conv3d_kernel1x1_exact) {
    // Input [1, 2, 2, 2, 2] all 3.0; weight [OC=1, IC=2, 1, 1, 1] = {2.0, 3.0},
    // bias 1.0, so every output voxel is 3·2 + 3·3 + 1 = 16.
    const int64_t ishape[] = {1, 2, 2, 2, 2};
    const int64_t wshape[] = {1, 1, 1, 2, 1}; // DHWIO: one tap, two channels
    const int64_t bshape[] = {1};

    std::vector<float> in_data(16, 3.0f);
    std::vector<float> w_data = {2.0f, 3.0f};
    std::vector<float> b_data = {1.0f};
    TensorView in_view(ishape, DataType::f32, in_data.data(), TensorLayout::NDHWC);
    TensorView w_view(wshape, DataType::f32, w_data.data(), TensorLayout::DHWIO);
    TensorView b_view(bshape, DataType::f32, b_data.data());

    Conv3DAttributes attrs;

    const TensorDesc d[] = {in_view.desc(), w_view.desc(), b_view.desc()};
    TensorDesc desc;
    NNOPS_EXPECT_EQ(conv3d_output_desc(attrs, d, desc), Status::ok);
    NNOPS_EXPECT_EQ(desc.rank, 5);
    // [N, OD, OH, OW, OC]
    NNOPS_EXPECT_EQ(desc.dims[1], 2);
    NNOPS_EXPECT_EQ(desc.dims[2], 2);
    NNOPS_EXPECT_EQ(desc.dims[3], 2);
    NNOPS_EXPECT_EQ(desc.dims[4], 1);

    std::vector<float> out_buf(8, 0.0f);
    auto out = test::make_channel_first(desc, out_buf.data());
    {
        ComputeContext ctx;
        NNOPS_EXPECT_EQ(conv3d(attrs, out, in_view, w_view, b_view, ctx), Status::ok);
    }
    for (float v : out_buf) { NNOPS_EXPECT_NEAR(v, 16.0f, 1e-5f); }
}

NNOPS_TEST(conv3d_output_shape_formula) {
    // O = floor((I + 2P - D·(K-1) - 1) / S) + 1, one term per axis.
    Conv3DAttributes attrs;
    attrs.kernel_size = {3, 4, 2};
    attrs.stride      = {2, 3, 1};
    attrs.dilation    = {1, 1, 1};
    attrs.padding     = {1, 1, 2};

    auto [in_vec, in_dense] = test::make_random_tensor({1, 4, 5, 6, 7});
    auto [w_vec,  w_dense]  = test::make_random_tensor({3, 4, 2, 4, 3}); // DHWIO
    TensorView w_view(w_dense.shape_span(), DataType::f32, w_vec.data(), TensorLayout::DHWIO);
    // Channel-last: [N, ID, IH, IW, IC].
    const int64_t ishape[] = {1, 5, 6, 7, 4};
    TensorView in_view(ishape, DataType::f32, in_vec.data(), TensorLayout::NDHWC);
    (void)in_dense;
    const TensorDesc d[] = {in_view.desc(), w_view.desc()};
    TensorDesc desc;
    NNOPS_EXPECT_EQ(conv3d_output_desc(attrs, d, desc), Status::ok);

    // OD = floor((5 + 2 - 2 - 1)/2) + 1 = 3
    // OH = floor((6 + 2 - 3 - 1)/3) + 1 = 2
    // OW = floor((7 + 4 - 1 - 1)/1) + 1 = 10
    // [N, OD, OH, OW, OC]
    NNOPS_EXPECT_EQ(desc.dims[1], 3);
    NNOPS_EXPECT_EQ(desc.dims[2], 2);
    NNOPS_EXPECT_EQ(desc.dims[3], 10);
    NNOPS_EXPECT_EQ(desc.dims[4], 3);
}

NNOPS_TEST(conv3d_k3_pad1) {
    Conv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.padding     = {1, 1, 1};

    test_vs_ref({1, 8, 4, 5, 6}, {3, 3, 3, 8, 16}, attrs, /*has_bias=*/true);
}

NNOPS_TEST(conv3d_k2_stride2) {
    Conv3DAttributes attrs;
    attrs.kernel_size = {2, 2, 2};
    attrs.stride      = {2, 2, 2};
    attrs.padding     = {0, 0, 0};

    test_vs_ref({2, 8, 4, 6, 6}, {2, 2, 2, 8, 8}, attrs);
}

NNOPS_TEST(conv3d_grouped) {
    Conv3DAttributes attrs;
    attrs.kernel_size = {2, 3, 2};
    attrs.stride      = {1, 2, 1};
    attrs.padding     = {0, 1, 0};
    attrs.groups      = 4;

    test_vs_ref({1, 12, 3, 4, 3}, {2, 3, 2, 3, 20}, attrs, /*has_bias=*/true);
}

NNOPS_TEST(conv3d_depthwise) {
    // IC/G = OC/G = 1: the Depthwise route owns the shape (the ImplicitGemm
    // route would run one 1-wide GEMM per channel). Stride and dilation all
    // have to reach it intact.
    {
        Conv3DAttributes attrs;
        attrs.kernel_size = {3, 3, 3};
        attrs.padding     = {1, 1, 1};
        attrs.groups      = 8;
        attrs.algorithm   = Conv3DAlgorithm::Depthwise;
        test_vs_ref({1, 8, 3, 4, 4}, {3, 3, 3, 1, 8}, attrs, /*has_bias=*/true);
    }
    {
        Conv3DAttributes attrs;
        attrs.kernel_size = {2, 3, 2};
        attrs.stride      = {2, 1, 2};
        attrs.dilation    = {2, 1, 1};
        attrs.padding     = {1, 1, 0};
        attrs.groups      = 6;
        attrs.algorithm   = Conv3DAlgorithm::Depthwise;
        test_vs_ref({1, 6, 5, 4, 6}, {2, 3, 2, 1, 6}, attrs);
    }
    {
        Conv3DAttributes attrs;
        attrs.kernel_size = {3, 3, 3};
        attrs.padding     = {1, 1, 1};
        attrs.groups      = 8;
        attrs.algorithm   = Conv3DAlgorithm::Depthwise;
        // The channel-lane kernel walks the filter as one dense run, so a
        // pitched filter is a different route's input (see conv3d_pitched_weight).
        test_vs_ref({1, 8, 3, 4, 4}, {3, 3, 3, 1, 8}, attrs, /*has_bias=*/true,
                    /*residual=*/true);
    }
}

NNOPS_TEST(conv3d_dilated) {
    Conv3DAttributes attrs;
    attrs.kernel_size = {2, 3, 2};
    attrs.dilation    = {2, 2, 2};
    attrs.padding     = {1, 1, 1};

    test_vs_ref({1, 4, 4, 4, 4}, {2, 3, 2, 4, 6}, attrs);
}

NNOPS_TEST(conv3d_pointwise) {
    // 1x1x1 stride 1: the input plane is A, with no gather at all.
    Conv3DAttributes attrs;

    test_vs_ref({1, 16, 2, 3, 5}, {1, 1, 1, 16, 8}, attrs, /*has_bias=*/true);
}

NNOPS_TEST(conv3d_pointwise_blocked) {
    // The same shortcut with the pixel blocks split across the depth axis.
    Conv3DAttributes attrs;

    test_vs_ref({2, 32, 5, 3, 3}, {1, 1, 1, 32, 16}, attrs);
}

NNOPS_TEST(conv3d_residual_post_act) {
    // y = relu6(conv + bias) + residual — the order Conv3D's add_to takes.
    Conv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.padding     = {1, 1, 1};
    attrs.epilogue    = {EpilogueActivateType::Relu6};
    attrs.add_to      = true;

    test_vs_ref({1, 8, 3, 4, 4}, {3, 3, 3, 8, 8}, attrs, /*has_bias=*/true,
                /*residual=*/true);
}

NNOPS_TEST(conv3d_multiblock) {
    // A col far past one block on three axes at once (kdim = 16·27 = 432 rows).
    Conv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.padding     = {1, 1, 1};

    test_vs_ref({1, 16, 4, 10, 10}, {3, 3, 3, 16, 16}, attrs, /*has_bias=*/true);
}

NNOPS_TEST(conv3d_row_split) {
    // kdim·OH·OW past the col cap, so a block is a run of rows inside one depth
    // slice — the roi_h branch rather than whole slices.
    Conv3DAttributes attrs;
    attrs.kernel_size = {5, 5, 5};
    attrs.padding     = {2, 2, 2};

    test_vs_ref({1, 256, 2, 2, 40}, {5, 5, 5, 256, 8}, attrs);
}

NNOPS_TEST(conv3d_pitched_output) {
    // A row stride wider than OW·OC: the GEMM cannot write the tile where it lands.
    Conv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.padding     = {1, 1, 1};

    test_vs_ref({1, 8, 3, 4, 5}, {3, 3, 3, 8, 8}, attrs, /*has_bias=*/true,
                /*residual=*/true, /*pitch_w=*/false, /*pitch_out=*/true);
}

NNOPS_TEST(conv3d_pitched_weight) {
    // Filter rows that are not its logical k width: the gather fallback.
    Conv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.padding     = {1, 1, 1};

    test_vs_ref({1, 8, 3, 4, 5}, {3, 3, 3, 8, 8}, attrs, /*has_bias=*/true,
                /*residual=*/false, /*pitch_w=*/true);
}

NNOPS_TEST(conv3d_prepacked_filter) {
    // The blob is the same arithmetic in another arrangement, so every shape
    // family the raw path takes has to agree with the scalar golden: a k3, the
    // pointwise 1x1x1, a grouped case (one group's B is a column slice) and a
    // depthwise one (OC/G = 1, i.e. one 1-wide panel), plus the staged write.
    Conv3DAttributes k3;
    k3.kernel_size = {3, 3, 3};
    k3.padding = {1, 1, 1};
    test_vs_ref({1, 8, 3, 4, 5}, {3, 3, 3, 8, 8}, k3, /*has_bias=*/true, false, false,
                false, /*packed=*/true);

    Conv3DAttributes pointwise;
    test_vs_ref({1, 16, 2, 3, 5}, {1, 1, 1, 16, 8}, pointwise, /*has_bias=*/true, false,
                false, false, /*packed=*/true);

    Conv3DAttributes grouped;
    grouped.kernel_size = {2, 3, 2};
    grouped.stride = {1, 2, 1};
    grouped.padding = {0, 1, 0};
    grouped.groups = 4;
    test_vs_ref({1, 12, 3, 4, 3}, {2, 3, 2, 3, 20}, grouped, /*has_bias=*/true, false,
                false, false, /*packed=*/true);

    {
        // The Depthwise route has no blob: the query declines so the caller
        // keeps the raw filter, which compute() runs through the channel-lane
        // depthwise kernel instead of one 1-wide GEMM per channel.
        Conv3DAttributes depthwise;
        depthwise.kernel_size = {3, 3, 3};
        depthwise.padding = {1, 1, 1};
        depthwise.groups = 8;
        depthwise.algorithm = Conv3DAlgorithm::Depthwise;
        const int64_t w_shape[] = {3, 3, 3, 1, 8};
        std::vector<float> w(static_cast<size_t>(27 * 8), 0.0f);
        TensorView wt(std::span<const int64_t>(w_shape, 5), DataType::f32, w.data(),
                      TensorLayout::DHWIO);
        ComputeContext ctx;
        TensorDesc q;
        NNOPS_EXPECT_EQ(conv3d_prepack_weight_desc(depthwise, wt, ctx, q), Status::unsupported);
    }

    test_vs_ref({1, 8, 3, 4, 5}, {3, 3, 3, 8, 8}, k3, /*has_bias=*/true,
                /*residual=*/true, false, /*pitch_out=*/true, /*packed=*/true);
}

NNOPS_TEST(conv3d_prepacked_wide_filter) {
    // More output channels than one RHS panel (>16 on x86-64) and more than one
    // K block: the prepacked blob spans several panels and k segments, which
    // the whole-K packed layout used to misread once MatMul decoded it.
    Conv3DAttributes k3;
    k3.kernel_size = {3, 3, 3};
    k3.padding = {1, 1, 1};
    test_vs_ref({1, 6, 2, 2, 2}, {3, 3, 3, 6, 17}, k3, /*has_bias=*/true, false,
                false, false, /*packed=*/true);
    test_vs_ref({1, 16, 3, 3, 3}, {3, 3, 3, 16, 32}, k3, /*has_bias=*/true, false,
                false, false, /*packed=*/true);
    test_vs_ref({1, 16, 3, 3, 3}, {3, 3, 3, 16, 64}, k3, /*has_bias=*/true, false,
                false, false, /*packed=*/true);
}

NNOPS_TEST(conv3d_f16) {
    using half = nnops::backend::cpu::half;

    Conv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.padding     = {1, 1, 1};

    const std::vector<int64_t> in_shape = {1, 8, 3, 4, 4};
    const std::vector<int64_t> w_shape  = {3, 3, 3, 8, 16}; // DHWIO
    const int64_t in_spatial = in_shape[2] * in_shape[3] * in_shape[4];

    auto [in_vec, in_f32] = test::make_random_tensor(in_shape);
    auto [w_vec,  w_f32]  = test::make_random_tensor(w_shape);

    const auto in16 = test::f32_to_f16(in_vec);
    const auto w16  = test::f32_to_f16(w_vec);
    auto in_r = test::f16_to_f32(in16);
    auto w_r  = test::f16_to_f32(w16);

    // Channel-last activation dims [N, ID, IH, IW, IC].
    const int64_t in_dims[] = {in_shape[0], in_shape[2], in_shape[3], in_shape[4], in_shape[1]};
    // Dense dims for the reference [N, IC, ID, IH, IW].
    const int64_t in_dims_cf[] = {in_shape[0], in_shape[1], in_shape[2], in_shape[3], in_shape[4]};
    TensorView w_f32_dhwio(w_f32.shape_span(), DataType::f32, w_vec.data(),
                           TensorLayout::DHWIO);
    const TensorDesc d[] = {in_f32.desc(), w_f32_dhwio.desc()};
    TensorDesc desc;
    NNOPS_EXPECT_EQ(conv3d_output_desc(attrs, d, desc), Status::ok);
    const auto numel = static_cast<size_t>(desc.numel());
    const int64_t N = in_shape[0];
    const int64_t IC = in_shape[1];
    const int64_t OC = w_shape[4];
    // [N, OD, OH, OW, OC]
    const int64_t out_spatial = desc.dims[1] * desc.dims[2] * desc.dims[3];
    const int64_t ref_dims5[] = {N, OC, desc.dims[1], desc.dims[2], desc.dims[3]};

    TensorView in_ref(std::span<const int64_t>(in_dims_cf, 5), DataType::f32, in_r.data());
    TensorView w_ref(w_shape, DataType::f32, w_r.data());
    std::vector<float> ref_buf(numel, 0.0f);
    TensorView out_ref(std::span<const int64_t>(ref_dims5, 5), DataType::f32, ref_buf.data());
    {
        const TensorView ins[] = {in_ref, w_ref};
        ComputeContext ctx;
        backend::cpu::reference::conv3d_channel_first_ref(attrs, out_ref, ins, ctx);
    }

    auto in16_cl = test::to_channel_last<half>(in16, N, IC, in_spatial);
    TensorView in16_view(in_dims, DataType::f16, in16_cl.data(), TensorLayout::NDHWC);
    TensorView w16_view(w_shape, DataType::f16, const_cast<half*>(w16.data()),
                        TensorLayout::DHWIO);
    std::vector<half> out16(numel);
    TensorView out16_view(std::span<const int64_t>(desc.dims.data(), static_cast<size_t>(desc.rank)), DataType::f16, out16.data(),
                          TensorLayout::NDHWC);
    {
        ComputeContext ctx;
        NNOPS_EXPECT_EQ(conv3d(attrs, out16_view, in16_view, w16_view, {}, ctx), Status::ok);
    }

    const auto got_cl = test::f16_to_f32(out16);
    const auto got_cf = test::to_channel_first<float>(got_cl, N, OC, out_spatial);
    TensorView got_view(std::span<const int64_t>(ref_dims5, 5), DataType::f32,
                        const_cast<float*>(got_cf.data()));
    NNOPS_EXPECT_TRUE(test::allclose(got_view, out_ref, test::kF16AccumTol,
                                     test::kF16AccumTol));
}

// ============================================================
// Thread identity
// ============================================================

/// Fixed-size pool over a CpuBackend (the test_conv2d.cpp pattern).
using nnops::test::SimplePool;

NNOPS_TEST(conv3d_threaded_matches_serial) {
    // The grid splits over batches, oc chunks and output rows, and every task
    // writes rows of its own, so a thread count may only change accumulation
    // order. The residual puts the staged write pass under the comparison.
    const std::vector<int64_t> in_shape = {2, 16, 4, 8, 8};
    const std::vector<int64_t> w_shape  = {3, 3, 3, 16, 32}; // DHWIO
    const int64_t N = in_shape[0];
    const int64_t IC = in_shape[1];
    const int64_t in_spatial = in_shape[2] * in_shape[3] * in_shape[4];

    auto [in_vec, in_dense] = test::make_random_tensor(in_shape);
    auto [w_vec,  w_dense]  = test::make_random_tensor(w_shape);
    TensorView w_view(w_shape, DataType::f32, w_vec.data(), TensorLayout::DHWIO);
    (void)in_dense;
    (void)w_dense;

    auto in_cl = test::to_channel_last<float>(in_vec, N, IC, in_spatial);
    // Channel-last dims: [N, ID, IH, IW, IC].
    const int64_t in_dims[] = {in_shape[0], in_shape[2], in_shape[3], in_shape[4], in_shape[1]};
    TensorView in_view(in_dims, DataType::f32, in_cl.data(), TensorLayout::NDHWC);

    Conv3DAttributes attrs;
    attrs.kernel_size = {3, 3, 3};
    attrs.padding     = {1, 1, 1};
    attrs.add_to      = true;

    const TensorDesc d[] = {in_view.desc(), w_view.desc()};
    TensorDesc out_desc;
    NNOPS_EXPECT_EQ(conv3d_output_desc(attrs, d, out_desc), Status::ok);
    const auto numel = static_cast<size_t>(out_desc.numel());
    // [N, OD, OH, OW, OC]
    const int64_t OC = out_desc.dims[4];
    const int64_t OW = out_desc.dims[3];
    const int64_t out_spatial = out_desc.dims[1] * out_desc.dims[2] * OW;
    const int64_t out_row = OW * OC;
    // The seed is already channel-last, the order the destination is written in.
    const auto seed = test::make_random_tensor(std::span<const int64_t>(out_desc.dims.data(), static_cast<size_t>(out_desc.rank))).first;

    std::vector<float> ref_buf = seed;
    TensorView ref = test::make_channel_first(out_desc, ref_buf.data());
    init_rows(ref, seed, out_row);
    {
        NNOPS_EXPECT_EQ(conv3d(attrs, ref, in_view, w_view, {}, ComputeContext{}), Status::ok);
    }

    for (int nt : test_thread_counts({2, 4, 20})) {
        std::vector<float> out_buf = seed;
        TensorView out = test::make_channel_first(out_desc, out_buf.data());
        init_rows(out, seed, out_row);
        SimplePool pool(nt);
        ComputeContext ctx;
        ctx.cpu = pool.cpu;
        NNOPS_EXPECT_EQ(conv3d(attrs, out, in_view, w_view, {}, ctx), Status::ok);
        NNOPS_EXPECT_TRUE(test::allclose(out, ref, 1e-5f, 1e-5f));
    }
}

// ============================================================
// Quantized route — s8 filter, u8/s8/f32/f16 activation
// ============================================================

namespace {

using qhalf = nnops::backend::cpu::half;
using nnops::backend::cpu::half_to_float;
using nnops::backend::cpu::float_to_half;

inline float q_as_float(float v) { return v; }
inline float q_as_float(qhalf v) { return half_to_float(v); }
inline float q_as_float(int8_t v) { return static_cast<float>(v); }
inline float q_as_float(uint8_t v) { return static_cast<float>(v); }

inline size_t q_elem_size(DataType dt) { return static_cast<size_t>(data_type_size(dt)); }

inline QuantParams q_per_tensor(float scale, int32_t zp)
{
    QuantParams qp;
    qp.granularity = QuantGranularity::PerTensor;
    qp.scale = scale;
    qp.zero_point = zp;
    return qp;
}

inline QuantParams q_per_channel(const float* scale, const int32_t* zp, int64_t n)
{
    QuantParams qp;
    qp.granularity = QuantGranularity::PerChannel;
    qp.scale_data = scale;
    qp.zero_point_data = zp;
    qp.num_scales = n;
    return qp;
}

/// float → s8/u8 storage, with the arithmetic the quantizers use.
inline int32_t q_quant(float x, float inv_scale, int32_t zp, bool u8)
{
    const int32_t qmin = u8 ? 0 : -128;
    const int32_t qmax = u8 ? 255 : 127;
    int32_t q = static_cast<int32_t>(std::nearbyintf(x * inv_scale)) + zp;
    return std::min(std::max(q, qmin), qmax);
}

struct QCase3 {
    int64_t n = 1, id = 4, ih = 6, iw = 6, ic = 8;
    int64_t oc = 8, icg = 8;
    std::array<int64_t, 3> k = {3, 3, 3};
    std::array<int64_t, 3> s = {1, 1, 1};
    std::array<int64_t, 3> d = {1, 1, 1};
    std::array<int64_t, 3> p = {1, 1, 1};
    int64_t groups = 1;
    DataType act = DataType::u8;
    DataType out = DataType::u8;
    DataType act_q = DataType::s8;
    bool bias = false;
    bool asym_w = false;
    float s_x = 0.0078125f; // 1/128 — exact in binary
    int32_t zp_x = 0;
    float s_out = 0.03125f;
    int32_t zp_out = 0;
    EpilogueActivateType ep = EpilogueActivateType::None;
    uint64_t seed = 1;
};

/// Run one quantized case through the kernel and the NDHWC reference on the
/// same stored values; an integer destination must agree bit for bit, an fp one
/// within a small relative tolerance. @p packed hands the kernel the prepacked
/// blob instead of the raw filter.
std::string run_q_case(const QCase3& c, const ComputeContext& ctx = {}, bool packed = false)
{
    const int64_t in_n = c.n * c.id * c.ih * c.iw * c.ic;
    const int64_t icg = c.icg;
    const int64_t OC = c.oc;
    const bool is_u8 = c.act == DataType::u8;
    const bool int_out = c.out == DataType::s8 || c.out == DataType::u8;

    // Activation, NDHWC storage directly — both arms read the same order.
    const size_t aesz = q_elem_size(c.act);
    std::vector<uint8_t> act_buf(static_cast<size_t>(in_n) * aesz);
    {
        test::XorShift128 rng(c.seed);
        const float inv = 1.0f / c.s_x;
        for (int64_t i = 0; i < in_n; ++i) {
            const float v = rng.next_float(-1.0f, 1.0f);
            if (c.act == DataType::f32) {
                reinterpret_cast<float*>(act_buf.data())[i] = v;
            } else if (c.act == DataType::f16) {
                reinterpret_cast<qhalf*>(act_buf.data())[i] = float_to_half(v);
            } else if (is_u8) {
                act_buf[static_cast<size_t>(i)] =
                    static_cast<uint8_t>(q_quant(v, inv, c.zp_x, true));
            } else {
                reinterpret_cast<int8_t*>(act_buf.data())[i] =
                    static_cast<int8_t>(q_quant(v, inv, c.zp_x, false));
            }
        }
    }

    // Filter [OC][IC/G][KD][KH][KW].
    const int64_t wn = OC * icg * c.k[0] * c.k[1] * c.k[2];
    std::vector<int8_t> w_buf(static_cast<size_t>(wn));
    {
        test::XorShift128 rng(c.seed + 1);
        for (auto& v : w_buf) {
            v = static_cast<int8_t>(q_quant(rng.next_float(-1.0f, 1.0f), 127.0f, 0, false));
        }
    }

    std::vector<float> w_s(static_cast<size_t>(OC));
    std::vector<int32_t> w_zp(static_cast<size_t>(OC));
    for (int64_t oc = 0; oc < OC; ++oc) {
        w_s[static_cast<size_t>(oc)] = 0.01f * static_cast<float>(1 + oc % 5);
        w_zp[static_cast<size_t>(oc)] =
            c.asym_w ? static_cast<int32_t>(-40 + (oc * 7) % 60) : 0;
    }

    std::vector<uint8_t> bias_buf;
    if (c.bias) {
        bias_buf.resize(static_cast<size_t>(OC) * (int_out ? sizeof(int32_t) : q_elem_size(c.out)));
        test::XorShift128 rng(c.seed + 2);
        for (int64_t oc = 0; oc < OC; ++oc) {
            if (int_out) {
                reinterpret_cast<int32_t*>(bias_buf.data())[oc] =
                    static_cast<int32_t>(rng.next_float(-1500.0f, 1500.0f));
            } else if (c.out == DataType::f16) {
                reinterpret_cast<qhalf*>(bias_buf.data())[oc] =
                    float_to_half(rng.next_float(-0.5f, 0.5f));
            } else {
                reinterpret_cast<float*>(bias_buf.data())[oc] = rng.next_float(-0.5f, 0.5f);
            }
        }
    }

    const QuantParams qa = q_per_tensor(c.s_x, c.zp_x);
    const QuantParams qw = q_per_channel(w_s.data(), w_zp.data(), OC);
    const QuantParams qo = int_out ? q_per_tensor(c.s_out, c.zp_out) : QuantParams{};

    Conv3DAttributes attrs;
    attrs.kernel_size = c.k;
    attrs.stride = c.s;
    attrs.dilation = c.d;
    attrs.padding = c.p;
    attrs.groups = c.groups;
    attrs.epilogue.type = c.ep;
    attrs.output_dtype = c.out;
    attrs.act_quant_dtype = c.act_q;

    const int64_t ish[] = {c.n, c.id, c.ih, c.iw, c.ic};
    const int64_t wsh[] = {c.k[0], c.k[1], c.k[2], icg, OC}; // DHWIO
    const int64_t bsh[] = {OC};
    TensorView in(ish, c.act, act_buf.data(), TensorLayout::NDHWC, qa);
    TensorView wt(wsh, DataType::s8, w_buf.data(), TensorLayout::DHWIO, qw);
    const DataType bdt = int_out ? DataType::s32 : c.out;
    TensorView bv(bsh, bdt, bias_buf.empty() ? nullptr : bias_buf.data());

    std::vector<TensorView> ins = {in, wt};
    if (c.bias) {
        ins.push_back(bv);
    }
    // The oracle always reads the raw filter; the kernel may get the blob.
    const std::vector<TensorView> ref_ins = ins;
    std::vector<uint8_t> blob;
    if (packed) {
        ins[1] = prepack_filter(attrs, wt, blob);
    }
    std::vector<TensorDesc> descs;
    for (const auto& v : ins) {
        descs.push_back(v.desc());
    }
    TensorDesc od;
    if (!is_ok(conv3d_output_desc(attrs, descs, od))) {
        return "output_desc failed";
    }
    const DataType odt = od.dtype;
    const int64_t out_n = od.numel();

    std::vector<uint8_t> ref_buf(static_cast<size_t>(od.nbytes()), 0);
    {
        TensorView ref_out(std::span<const int64_t>(od.dims.data(), static_cast<size_t>(od.rank)), odt, ref_buf.data(), TensorLayout::NDHWC, qo);
        nnops::backend::cpu::reference::conv3d_int8_ref(attrs, ref_out, ref_ins, ctx);
    }

    std::vector<uint8_t> op_buf(static_cast<size_t>(od.nbytes()), 0);
    {
        TensorView op_out(std::span<const int64_t>(od.dims.data(), static_cast<size_t>(od.rank)), odt, op_buf.data(), TensorLayout::NDHWC, qo);
        const TensorView bias = ins.size() > 2 ? ins[2] : TensorView{};
        const Status st = conv3d(attrs, op_out, ins[0], ins[1], bias, ctx);
        if (!is_ok(st)) {
            return std::string("kernel returned ") + to_string(st);
        }
    }

    auto compare = [&](auto tag) -> std::string {
        using T = decltype(tag);
        const T* got = reinterpret_cast<const T*>(op_buf.data());
        const T* want = reinterpret_cast<const T*>(ref_buf.data());
        int64_t nbad = 0, first = -1;
        for (int64_t i = 0; i < out_n; ++i) {
            const float a = q_as_float(got[i]);
            const float b = q_as_float(want[i]);
            const bool same = int_out ? (a == b)
                                      : (std::abs(a - b) <= 1e-5f * std::max(1.0f, std::abs(b)));
            if (!same) {
                if (first < 0) {
                    first = i;
                }
                ++nbad;
            }
        }
        if (nbad == 0) {
            return {};
        }
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "%lld of %lld elements differ (first at %lld: kernel %.9g, ref %.9g)",
                      static_cast<long long>(nbad), static_cast<long long>(out_n),
                      static_cast<long long>(first), double(q_as_float(got[first])),
                      double(q_as_float(want[first])));
        return msg;
    };

    if (odt == DataType::f32) {
        return compare(float{});
    }
    if (odt == DataType::f16) {
        return compare(qhalf{});
    }
    if (odt == DataType::s8) {
        return compare(int8_t{});
    }
    return compare(uint8_t{});
}

} // namespace


NNOPS_TEST(conv3d_int8_threaded_matches_serial) {
    QCase3 c;
    c.n = 2;
    c.id = 4;
    c.ih = 8;
    c.iw = 8;
    c.ic = 16;
    c.icg = 16;
    c.oc = 16;
    c.groups = 1;
    c.bias = true;
    c.ep = EpilogueActivateType::Relu;

    const std::string serial = run_q_case(c, ComputeContext{});
    if (!serial.empty()) {
        throw std::runtime_error("conv3d int8 serial: " + serial);
    }
    for (int nt : test_thread_counts({2, 4})) {
        SimplePool pool(nt);
        ComputeContext ctx;
        ctx.cpu = pool.cpu;
        const std::string diff = run_q_case(c, ctx);
        if (!diff.empty()) {
            throw std::runtime_error("conv3d int8 threaded (" + std::to_string(nt) + "T): " +
                                     diff);
        }
    }
}

NNOPS_TEST(conv3d_int8_prepacked) {
    // The s8 blob keeps each group's dense matrix, so every activation dtype
    // reads it: u8 (the QLinearConv pair), s8 against an fp destination, and a
    // grouped filter whose groups are column slices.
    QCase3 base;
    base.bias = true;
    base.ep = EpilogueActivateType::Relu;

    for (int variant = 0; variant < 3; ++variant) {
        QCase3 c = base;
        if (variant == 1) {
            c.act = DataType::s8;
            c.zp_x = -3;
            c.out = DataType::f32;
        } else if (variant == 2) {
            c.groups = 2;
            c.icg = c.ic / 2;
            c.asym_w = true;
        }
        const std::string diff = run_q_case(c, ComputeContext{}, /*packed=*/true);
        if (!diff.empty()) {
            throw std::runtime_error("conv3d int8 prepacked (variant " +
                                     std::to_string(variant) + "): " + diff);
        }
    }
}

NNOPS_TEST(conv3d_int8_refusals) {
    std::vector<uint8_t> a(1 * 2 * 2 * 2 * 4, 0);
    std::vector<int8_t> w(4 * 4 * 1 * 1 * 1, 1);
    std::vector<uint8_t> o(1 * 2 * 2 * 2 * 4, 0);

    const int64_t ish[] = {1, 2, 2, 2, 4};
    const int64_t wsh[] = {1, 1, 1, 4, 4}; // DHWIO
    TensorView in(ish, DataType::u8, a.data(), TensorLayout::NDHWC);
    TensorView wt(wsh, DataType::s8, w.data(), TensorLayout::DHWIO);

    // add_to has no residual stage on the integer path.
    {
        Conv3DAttributes attrs;
        attrs.kernel_size = {1, 1, 1};
        attrs.add_to = true;
        TensorView out(ish, DataType::u8, o.data(), TensorLayout::NDHWC);
        NNOPS_EXPECT_EQ(conv3d(attrs, out, in, wt, {}, ComputeContext{}),
                        Status::unsupported);
    }

    // An fp activation needs its quantization parameters.
    {
        std::vector<float> af(static_cast<size_t>(1 * 2 * 2 * 2 * 4), 0.5f);
        std::vector<float> of(static_cast<size_t>(1 * 2 * 2 * 2 * 4), 0.0f);
        TensorView in_fp(ish, DataType::f32, af.data(), TensorLayout::NDHWC);
        Conv3DAttributes attrs;
        attrs.kernel_size = {1, 1, 1};
        attrs.output_dtype = DataType::f32;
        TensorView out(ish, DataType::f32, of.data(), TensorLayout::NDHWC);
        NNOPS_EXPECT_EQ(conv3d(attrs, out, in_fp, wt, {}, ComputeContext{}),
                        Status::invalid_argument);
    }

    // A blob packed for another K is refused rather than misread as panels.
    {
        Conv3DAttributes attrs;
        attrs.kernel_size = {1, 1, 1};
        std::vector<uint8_t> blob;
        const TensorView packed = prepack_filter(attrs, wt, blob);

        std::vector<uint8_t> a8(1 * 2 * 2 * 2 * 8, 0);
        std::vector<uint8_t> o8(1 * 2 * 2 * 2 * 4, 0);
        const int64_t ish8[] = {1, 2, 2, 2, 8};
        TensorView in8(ish8, DataType::u8, a8.data(), TensorLayout::NDHWC);
        TensorView out(ish, DataType::u8, o8.data(), TensorLayout::NDHWC);
        NNOPS_EXPECT_EQ(conv3d(attrs, out, in8, packed, {}, ComputeContext{}),
                        Status::invalid_argument);
    }
}

// ============================================================
// Asymmetric padding — the 3D gather's leading pad and the output extent's
// two ends are independent per axis. The reference reads the same pad_begin.
// ============================================================

NNOPS_TEST(conv3d_asymmetric_padding_matches_ref) {
    Conv3DAttributes attrs;
    attrs.kernel_size = {2, 2, 2};
    attrs.stride = {1, 1, 1};
    attrs.padding_begin = {1, 0, 2};
    attrs.padding_end = {0, 2, 1};
    // DHWIO weight [KD, KH, KW, IC, OC], NHWC-family activation [N, IC, ID, IH, IW].
    test_vs_ref({1, 3, 4, 5, 6}, {2, 2, 2, 3, 4}, attrs, /*has_bias=*/true);
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_conv3d {

using namespace nnops;
using namespace nnops::test;

namespace {

struct C3Case {
    int64_t n = 1, id = 5, ih = 6, iw = 7, ic = 8, oc = 16;
    int64_t kd = 3, kh = 3, kw = 3;
    int64_t sd = 1, sh = 1, sw = 1;
    int64_t dd = 1, dh = 1, dw = 1;
    int64_t pd = 1, ph = 1, pw = 1;
    int64_t groups = 1;
    DataType dtype = DataType::f32;
    bool use_bias = false;
    bool add_to = false;
    bool padded = false;
    Epilogue epilogue{};
};

void run_case(const C3Case& c, const char* what)
{
    Conv3DAttributes attrs;
    attrs.kernel_size = {c.kd, c.kh, c.kw};
    attrs.stride = {c.sd, c.sh, c.sw};
    attrs.dilation = {c.dd, c.dh, c.dw};
    attrs.padding = {c.pd, c.ph, c.pw};
    attrs.groups = c.groups;
    attrs.epilogue = c.epilogue;
    attrs.add_to = c.add_to;

    const int64_t icg = c.ic / c.groups;
    HostTensor act = make_host_random(std::vector<int64_t>{c.n, c.id, c.ih, c.iw, c.ic}, c.dtype,
                                      false, 11, -0.5f, 0.5f, TensorLayout::NDHWC);
    HostTensor wgt = make_host_random(std::vector<int64_t>{c.kd, c.kh, c.kw, icg, c.oc}, c.dtype,
                                      false, 13, -0.25f, 0.25f, TensorLayout::DHWIO);
    HostTensor bias;
    if (c.use_bias) {
        bias = make_host_random(std::vector<int64_t>{c.oc}, c.dtype, false, 17, -0.25f, 0.25f);
    }

    std::vector<TensorDesc> descs = {act.view.desc(), wgt.view.desc()};
    if (c.use_bias) {
        descs.push_back(bias.view.desc());
    }
    const std::vector<TensorDesc> outs = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return conv3d_output_desc(at, d, o); }, descs);
    NNOPS_EXPECT_TRUE(!outs.empty());
    const TensorDesc od = outs.front();

    const auto seed = [&](uint64_t s) {
        return c.add_to ? make_host_random(od.dims, od.dtype, c.padded, s, 0.0f, 0.5f,
                                           TensorLayout::NDHWC)
                        : make_host_zeroed(od.dims, od.dtype, c.padded, TensorLayout::NDHWC);
    };
    HostTensor out_ref = seed(19);
    HostTensor out_dev = seed(19);

    std::vector<TensorView> cpu_ins = {act.view, wgt.view};
    if (c.use_bias) {
        cpu_ins.push_back(bias.view);
    }
    const auto call = [&](TensorView& o, std::span<const TensorView> i,
                          const ComputeContext& cctx) {
        const TensorView b = i.size() > 2 ? i[2] : TensorView{};
        return conv3d(attrs, o, i[0], i[1], b, cctx);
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

} // anonymous namespace

NNOPS_TEST(cuda_conv3d_smallest)
{
    // One voxel, one tap, four channels: the smallest product the kernel can
    // form, which pins the panel layout and the one-stage path.
    C3Case c;
    c.id = c.ih = c.iw = 1;
    c.ic = 4;
    c.oc = 4;
    c.kd = c.kh = c.kw = 1;
    c.pd = c.ph = c.pw = 0;
    c.use_bias = false;
    run_case(c, "cuda_conv3d_smallest");
}

NNOPS_TEST(cuda_conv3d_voxel_rows)
{
    // A second voxel row on every axis, one tap: the row table's decode.
    C3Case c;
    c.id = c.ih = c.iw = 2;
    c.ic = 4;
    c.oc = 4;
    c.kd = c.kh = c.kw = 1;
    c.pd = c.ph = c.pw = 0;
    run_case(c, "cuda_conv3d_voxel_rows");
}

NNOPS_TEST(cuda_conv3d_k_stages)
{
    // K past one f32 stage: 20 channels, one tap, so the ring wraps.
    C3Case c;
    c.id = c.ih = c.iw = 2;
    c.ic = 20;
    c.oc = 8;
    c.kd = c.kh = c.kw = 1;
    c.pd = c.ph = c.pw = 0;
    run_case(c, "cuda_conv3d_k_stages");
}

NNOPS_TEST(cuda_conv3d_axis_taps)
{
    // Three taps along W only, still inside one stage: one axis carries the
    // whole tap list, which is the decode's per-axis split.
    C3Case c;
    c.id = c.ih = 2;
    c.iw = 4;
    c.ic = 4;
    c.oc = 8;
    c.kd = c.kh = 1;
    c.kw = 3;
    c.pd = c.ph = 0;
    c.pw = 1;
    run_case(c, "cuda_conv3d_axis_taps");
}

NNOPS_TEST(cuda_conv3d_patch_embed)
{
    // The pose a vision transformer's 3-D patch embedding runs: a k3s1p1 filter
    // over three or four input channels, one tap stride.
    for (DataType dt : {DataType::f32, DataType::f16}) {
        C3Case c;
        c.ic = 4;
        c.oc = 24;
        c.dtype = dt;
        run_case(c, "cuda_conv3d_k3p1");
    }

    C3Case c;
    c.ic = 3;
    c.oc = 12;
    c.kd = c.kh = c.kw = 2;
    c.pd = c.ph = c.pw = 0;
    c.sd = c.sh = c.sw = 2;
    run_case(c, "cuda_conv3d_k2s2");
}

NNOPS_TEST(cuda_conv3d_per_axis)
{
    // Each spatial axis carries its own kernel and stride, which is what the tap
    // decode has to keep straight.
    C3Case c;
    c.kd = 2;
    c.kh = 3;
    c.kw = 1;
    c.pd = 0;
    c.ph = 1;
    c.pw = 0;
    c.sd = 1;
    c.sh = 2;
    c.sw = 1;
    run_case(c, "cuda_conv3d_per_axis");

    C3Case d;
    d.dd = 2;
    d.dh = 1;
    d.dw = 3;
    d.pd = 2;
    d.ph = 1;
    d.pw = 3;
    run_case(d, "cuda_conv3d_dilated");
}

NNOPS_TEST(cuda_conv3d_groups)
{
    C3Case c;
    c.ic = 16;
    c.oc = 32;
    c.groups = 4;
    run_case(c, "cuda_conv3d_groups");

    // Depthwise: one channel a group on both sides.
    C3Case dw;
    dw.ic = 16;
    dw.oc = 16;
    dw.groups = 16;
    dw.id = dw.ih = dw.iw = 4;
    for (DataType dt : {DataType::f32, DataType::f16}) {
        dw.dtype = dt;
        run_case(dw, "cuda_conv3d_depthwise");
    }
}

NNOPS_TEST(cuda_conv3d_epilogue)
{
    Epilogue relu;
    relu.type = EpilogueActivateType::Relu;
    Epilogue silu;
    silu.type = EpilogueActivateType::Silu;

    for (const Epilogue& ep : {relu, silu}) {
        C3Case c;
        c.use_bias = true;
        c.add_to = true;
        c.epilogue = ep;
        run_case(c, "cuda_conv3d_epilogue");
    }

    // The clip is the second half of the epilogue contract, and it composes
    // with the activation rather than being replaced by it: on its own, beside
    // the two activations the CPU folds into an accumulator clamp, and beside a
    // non-foldable one. All four must reach the same output.
    for (auto type : {EpilogueActivateType::None, EpilogueActivateType::Relu,
                      EpilogueActivateType::Relu6, EpilogueActivateType::LeakyRelu}) {
        Epilogue clipped;
        clipped.type = type;
        clipped.alpha = 0.1f;
        clipped.min_clip = -0.1f;
        clipped.max_clip = 0.2f;
        C3Case k;
        k.use_bias = true;
        k.epilogue = clipped;
        run_case(k, "cuda_conv3d_clip");
    }
    // The same bounds on a grouped geometry, whose group loop is a different
    // walk of the same finish.
    {
        Epilogue clipped;
        clipped.type = EpilogueActivateType::Relu;
        clipped.min_clip = -0.1f;
        clipped.max_clip = 0.2f;
        C3Case g;
        g.ic = 16;
        g.oc = 32;
        g.groups = 4;
        g.epilogue = clipped;
        run_case(g, "cuda_conv3d_clip_groups");
    }

}

NNOPS_TEST(cuda_conv3d_tiles)
{
    // More than one block on both axes of the tile: M past 64 voxels and OCG
    // past 64 channels.
    C3Case c;
    c.id = c.ih = c.iw = 5;
    c.ic = 8;
    c.oc = 80;
    c.use_bias = true;
    run_case(c, "cuda_conv3d_tiles");

    // A padded output: every row the kernel stores through carries a pitch.
    C3Case p;
    p.id = p.ih = p.iw = 4;
    p.ic = 5;
    p.oc = 40;
    p.padded = true;
    run_case(p, "cuda_conv3d_padded_out");
}

NNOPS_TEST(cuda_conv3d_tap_table)
{
    // The tap list is longer than the shared table holds (27), so the fill takes
    // the fallback that computes each tap from its index — 5x5x5 is 125 taps.
    C3Case c;
    c.id = c.ih = c.iw = 6;
    c.ic = 4;
    c.oc = 8;
    c.kd = c.kh = c.kw = 5;
    c.pd = c.ph = c.pw = 2;
    run_case(c, "cuda_conv3d_tap_table");

    // Channel counts that do not divide a stage: the walk crosses a tap
    // boundary between stages, and again twice in one stage.
    for (int64_t ic : {12, 40}) {
        C3Case w;
        w.ic = ic;
        w.oc = 8;
        w.dtype = DataType::f16;
        run_case(w, "cuda_conv3d_walk_carry");
    }
}

/// The wide-group shapes, which are the only ones the 128-channel tiles can take:
/// every other conv3d case here has an output group under 128, so the wide tile's
/// grid never reaches the 1.5 waves its gate asks for and the path went untested.
NNOPS_TEST(cuda_conv3d_wide_group)
{
    for (int64_t oc : {int64_t{128}, int64_t{256}}) {
        C3Case c;
        c.id = 8;
        c.ih = 8;
        c.iw = 8;
        c.ic = 128;
        c.oc = oc;
        c.dtype = DataType::f16;
        run_case(c, "cuda_conv3d_wide_group");
    }
    // One k tile (K = 27): isolates the 128-voxel fill from the k loop.
    C3Case one;
    one.id = 8;
    one.ih = 8;
    one.iw = 8;
    one.ic = 1;
    one.oc = 128;
    one.dtype = DataType::f16;
    run_case(one, "cuda_conv3d_wide_k1tile");

    // A 128-channel group whose volume keeps the grid over the wave line.
    C3Case d;
    d.id = 24;
    d.ih = 24;
    d.iw = 24;
    d.ic = 128;
    d.oc = 128;
    d.dtype = DataType::f16;
    d.use_bias = true;
    run_case(d, "cuda_conv3d_wide_group_d24");
}

/// The picker's three tiles, taken by geometry rather than forced: a 64-channel
/// group runs the narrow tile, 96 channels a group on a plane whose grid is deep
/// enough the 64x128 one, and 128 channels on a volume whose grid fills the
/// machine the both-axes 128x128. All three are checked against the CPU oracle --
/// the both-axes tile once read a wrong A panel for the upper half of k while
/// every 64-voxel test in this file passed, because the GEMM's k-step swizzle was
/// an XOR on the *absolute* shared address (which needs a 128 B aligned panel
/// base, and the row table leaves it 64 B off at 128 rows).
NNOPS_TEST(cuda_conv3d_tile_menu)
{
    struct G { int64_t ic, oc, id, ih, iw; };
    const G shapes[] = {{128, 64, 8, 24, 24},   // narrow: a 64-channel group
                        {128, 96, 24, 24, 24},  // 64x128: 96 channels, deep grid
                        {128, 128, 24, 24, 24}, // both axes: 128 channels, deep grid
                        {64, 128, 8, 8, 8},     // below the wave line: narrow
                        {128, 128, 6, 5, 7}};   // odd extents, one m block
    for (const G& g : shapes) {
        C3Case c;
        c.id = g.id;
        c.ih = g.ih;
        c.iw = g.iw;
        c.ic = g.ic;
        c.oc = g.oc;
        c.dtype = DataType::f16;
        run_case(c, "cuda_conv3d_tile_menu");
    }
}

NNOPS_TEST(cuda_conv3d_batched)
{
    C3Case c;
    c.n = 2;
    c.id = 3;
    c.ih = 4;
    c.iw = 5;
    c.ic = 6;
    c.oc = 18;
    c.groups = 3;
    c.use_bias = true;
    run_case(c, "cuda_conv3d_batched");
}

NNOPS_TEST(cuda_conv3d_epilogue_quant)
{
    static const float scales[16] = {0.05f, 0.07f, 0.06f, 0.08f, 0.04f, 0.09f, 0.055f, 0.065f,
                                     0.045f, 0.075f, 0.05f, 0.085f, 0.06f, 0.07f, 0.08f, 0.055f};
    static const int32_t zps[16] = {3, -2, 1, 0, 4, -5, 2, 1, -1, 3, 0, 2, -3, 4, 1, -2};
    for (EpilogueQuantType qt : {EpilogueQuantType::Requantize,
                                 EpilogueQuantType::Dequantize}) {
        for (int count : {0, 16}) {
            Epilogue ep;
            ep.type = EpilogueActivateType::Relu;
            ep.quant = qt;
            ep.quant_scales = scales;
            ep.quant_zero_points = zps;
            ep.quant_param_count = count;
            C3Case c;
            c.use_bias = true;
            c.add_to = true;
            c.epilogue = ep;
            run_case(c, "cuda_conv3d_epilogue_quant");
        }
    }
    // Per-tensor fallback: null tables take scale 1 / zero 0 (identity).
    {
        Epilogue ep;
        ep.quant = EpilogueQuantType::Requantize;
        ep.quant_scales = nullptr;
        ep.quant_zero_points = nullptr;
        ep.quant_param_count = 0;
        C3Case c;
        c.use_bias = true;
        c.epilogue = ep;
        run_case(c, "cuda_conv3d_epilogue_quant_identity");
    }
}
}  // namespace cuda_merged_merged_conv3d
#endif  // NNOPS_HAS_CUDA


#ifdef NNOPS_HAS_CUDA
namespace {
using namespace nnops::test;

// Run one QCase3 on the CUDA backend and compare with the CPU reference.
std::string run_q_case_cuda(const QCase3& c) {
    const int64_t in_n = c.n * c.id * c.ih * c.iw * c.ic;
    const int64_t icg = c.icg;
    const int64_t OC = c.oc;
    const bool is_u8 = c.act == DataType::u8;
    const bool int_out = c.out == DataType::s8 || c.out == DataType::u8;

    const size_t aesz = q_elem_size(c.act);
    std::vector<uint8_t> act_buf(static_cast<size_t>(in_n) * aesz);
    {
        test::XorShift128 rng(c.seed);
        const float inv = 1.0f / c.s_x;
        for (int64_t i = 0; i < in_n; ++i) {
            const float v = rng.next_float(-1.0f, 1.0f);
            if (c.act == DataType::f32) {
                reinterpret_cast<float*>(act_buf.data())[i] = v;
            } else if (c.act == DataType::f16) {
                reinterpret_cast<qhalf*>(act_buf.data())[i] = float_to_half(v);
            } else if (is_u8) {
                act_buf[static_cast<size_t>(i)] = static_cast<uint8_t>(q_quant(v, inv, c.zp_x, true));
            } else {
                reinterpret_cast<int8_t*>(act_buf.data())[i] =
                    static_cast<int8_t>(q_quant(v, inv, c.zp_x, false));
            }
        }
    }
    const int64_t wn = OC * icg * c.k[0] * c.k[1] * c.k[2];
    std::vector<int8_t> w_buf(static_cast<size_t>(wn));
    {
        test::XorShift128 rng(c.seed + 1);
        for (auto& v : w_buf) {
            v = static_cast<int8_t>(q_quant(rng.next_float(-1.0f, 1.0f), 127.0f, 0, false));
        }
    }
    std::vector<float> w_s(static_cast<size_t>(OC));
    std::vector<int32_t> w_zp(static_cast<size_t>(OC));
    for (int64_t oc = 0; oc < OC; ++oc) {
        w_s[static_cast<size_t>(oc)] = 0.01f * static_cast<float>(1 + oc % 5);
        w_zp[static_cast<size_t>(oc)] =
            c.asym_w ? static_cast<int32_t>(-40 + (oc * 7) % 60) : 0;
    }
    std::vector<uint8_t> bias_buf;
    if (c.bias) {
        bias_buf.resize(static_cast<size_t>(OC) * (int_out ? sizeof(int32_t) : q_elem_size(c.out)));
        test::XorShift128 rng(c.seed + 2);
        for (int64_t oc = 0; oc < OC; ++oc) {
            if (int_out) {
                reinterpret_cast<int32_t*>(bias_buf.data())[oc] =
                    static_cast<int32_t>(rng.next_float(-1500.0f, 1500.0f));
            } else if (c.out == DataType::f16) {
                reinterpret_cast<qhalf*>(bias_buf.data())[oc] =
                    float_to_half(rng.next_float(-0.5f, 0.5f));
            } else {
                reinterpret_cast<float*>(bias_buf.data())[oc] = rng.next_float(-0.5f, 0.5f);
            }
        }
    }
    const QuantParams qa = q_per_tensor(c.s_x, c.zp_x);
    const QuantParams qw = q_per_channel(w_s.data(), w_zp.data(), OC);
    const QuantParams qo = int_out ? q_per_tensor(c.s_out, c.zp_out) : QuantParams{};
    Conv3DAttributes attrs;
    attrs.kernel_size = c.k;
    attrs.stride = c.s;
    attrs.dilation = c.d;
    attrs.padding = c.p;
    attrs.groups = c.groups;
    attrs.epilogue.type = c.ep;
    attrs.output_dtype = c.out;
    attrs.act_quant_dtype = c.act_q;

    const int64_t ish[] = {c.n, c.id, c.ih, c.iw, c.ic};
    const int64_t wsh[] = {c.k[0], c.k[1], c.k[2], icg, OC};
    const int64_t bsh[] = {OC};
    TensorView in(ish, c.act, act_buf.data(), TensorLayout::NDHWC, qa);
    TensorView wt(wsh, DataType::s8, w_buf.data(), TensorLayout::DHWIO, qw);
    const DataType bdt = int_out ? DataType::s32 : c.out;
    TensorView bv(bsh, bdt, bias_buf.empty() ? nullptr : bias_buf.data());
    std::vector<TensorView> ins = {in, wt};
    if (c.bias) {
        ins.push_back(bv);
    }
    std::vector<TensorDesc> descs;
    for (const auto& v : ins) {
        descs.push_back(v.desc());
    }
    TensorDesc od;
    if (!is_ok(conv3d_output_desc(attrs, descs, od))) {
        return "output_desc failed";
    }
    const int64_t out_n = od.numel();
    std::vector<uint8_t> ref_buf(static_cast<size_t>(od.nbytes()), 0);
    {
        TensorView ref_out(std::span<const int64_t>(od.dims.data(), static_cast<size_t>(od.rank)),
                           od.dtype, ref_buf.data(), TensorLayout::NDHWC, qo);
        nnops::backend::cpu::reference::conv3d_int8_ref(attrs, ref_out, ins, {});
    }
    CudaBuffer dact(act_buf.size()), dwgt(w_buf.size()), dout(static_cast<size_t>(od.nbytes()));
    dact.upload(act_buf.data(), act_buf.size());
    dwgt.upload(w_buf.data(), w_buf.size());
    dout.zero();
    TensorView din(ish, c.act, dact.data(), TensorLayout::NDHWC, qa);
    TensorView dwt(wsh, DataType::s8, dwgt.data(), TensorLayout::DHWIO, qw);
    CudaBuffer dbias;
    std::vector<TensorView> dins = {din, dwt};
    if (c.bias) {
        dbias = CudaBuffer(bias_buf.size());
        dbias.upload(bias_buf.data(), bias_buf.size());
        dins.push_back(TensorView(bsh, bdt, dbias.data()));
    }
    TensorView doutv(std::span<const int64_t>(od.dims.data(), static_cast<size_t>(od.rank)), od.dtype,
                     dout.data(), TensorLayout::NDHWC, qo);
    const Status st = conv3d(attrs, doutv, dins[0], dins[1],
                             c.bias ? dins[2] : TensorView{}, cuda_context());
    if (!is_ok(st)) {
        return std::string("cuda returned ") + to_string(st);
    }
    CudaBuffer::sync();
    std::vector<uint8_t> op_buf(static_cast<size_t>(od.nbytes()), 0);
    dout.download(op_buf.data(), op_buf.size());

    auto compare = [&](auto tag) -> std::string {
        using T = decltype(tag);
        const T* got = reinterpret_cast<const T*>(op_buf.data());
        const T* want = reinterpret_cast<const T*>(ref_buf.data());
        for (int64_t i = 0; i < out_n; ++i) {
            const float a = q_as_float(got[i]);
            const float b = q_as_float(want[i]);
            const bool same = int_out ? (a == b)
                                      : (std::abs(a - b) <= 1e-5f * std::max(1.0f, std::abs(b)));
            if (!same) {
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                              "elem %lld (pixel %lld ch %lld): cuda %.9g vs ref %.9g",
                              (long long)i, (long long)(i / OC), (long long)(i % OC),
                              double(a), double(b));
                return msg;
            }
        }
        return {};
    };
    if (od.dtype == DataType::f32) { return compare(float{}); }
    if (od.dtype == DataType::f16) { return compare(qhalf{}); }
    if (od.dtype == DataType::s8) { return compare(int8_t{}); }
    return compare(uint8_t{});
}

NNOPS_TEST(cuda_conv3d_int8_matches_ref) {
    QCase3 base;
    base.n = 2;
    base.id = 4;
    base.ih = 6;
    base.iw = 6;
    base.ic = 16;
    base.icg = 16;
    base.oc = 16;
    base.bias = true;
    base.ep = EpilogueActivateType::Relu;

    std::vector<QCase3> cases;
    cases.push_back(base); // u8 -> u8, Relu
    {
        QCase3 c = base;
        c.act = DataType::s8;
        c.zp_x = -5;
        c.out = DataType::f32;
        cases.push_back(c);
    }
    {
        QCase3 c = base;
        c.act = DataType::u8;
        c.zp_x = 132;
        c.out = DataType::f16;
        c.asym_w = true;
        cases.push_back(c);
    }
    {
        QCase3 c = base;
        c.act = DataType::f32;
        c.act_q = DataType::u8;
        c.out = DataType::f32;
        c.ep = EpilogueActivateType::None;
        cases.push_back(c);
    }
    {
        QCase3 c = base;
        c.act = DataType::f16;
        c.act_q = DataType::s8;
        c.out = DataType::f16;
        c.asym_w = true;
        cases.push_back(c);
    }
    {
        QCase3 c = base;
        c.groups = 2;
        c.icg = 8;
        c.asym_w = true;
        c.out = DataType::s8;
        c.s = {2, 1, 1};
        c.p = {0, 1, 1};
        c.d = {1, 2, 1};
        cases.push_back(c);
    }
    for (size_t i = 0; i < cases.size(); ++i) {
        const std::string diff = run_q_case_cuda(cases[i]);
        if (!diff.empty()) {
            throw std::runtime_error("cuda conv3d int8 case " + std::to_string(i) + ": " + diff);
        }
    }
}
}  // namespace
#endif  // NNOPS_HAS_CUDA
