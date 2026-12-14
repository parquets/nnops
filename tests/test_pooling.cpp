/// Unit tests for Pooling on NHWC/NDHWC planes.
///
/// The scalar reference, written in dense order, holds the truth; the run is
/// converted back to that order for the comparison. The quantization lane is
/// the channel, so a quantized plane is stored channels-innermost as well.
///
/// Window walks: the kernels, the reference and the tests share one convention —
/// taps are spaced by the dilation and only the leading pad exists explicitly, the
/// trailing half of a SAME pad being implicit.

#include "nnops/ops/pooling.hpp"
#include "ops/validate_api.hpp"

#include "common/test_harness.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"
#include "common/test_helpers.hpp"
#include "common/channel_last.hpp"

#include <array>
#include <vector>
#include <cmath>
#include <limits>
#include <cstdint>
#include <type_traits>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_test_helper.hpp"

using namespace nnops;

namespace {

/// The two calls every case makes: the descriptor query, then the run
/// keeps the one-element list the test bodies index.
std::vector<TensorDesc> pooling_desc(const PoolingAttributes& attrs,
                                     std::span<const TensorDesc> inputs)
{
    TensorDesc out;
    if (!is_ok(pooling_output_desc(attrs, inputs, out))) {
        return {};
    }
    return {out};
}

Status pooling_run(const PoolingAttributes& attrs, TensorView& out,
                   std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return pooling(attrs, out, inputs[0], ctx);
}

Status pooling_run(const PoolingAttributes& attrs, std::span<TensorView> outs,
                   std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return pooling(attrs, outs[0], inputs[0], ctx);
}

}  // namespace

// Forward declare the reference pooling kernel (scalar, dense order, ground truth).
namespace nnops::backend::cpu::reference {
    void pooling_ref(const PoolingAttributes& attrs,
                     TensorView& output,
                     std::span<const TensorView> inputs,
                     const ComputeContext& ctx);
}

// ============================================================
// Quantized pooling (s8/u8, PerTensor): the kernel lanes the channel, which is
// the innermost axis of the stored plane
// ============================================================

static QuantParams make_per_tensor_q(float scale, int32_t zp) {
    QuantParams qp;
    qp.granularity = QuantGranularity::PerTensor;
    qp.scale = scale;
    qp.zero_point = zp;
    return qp;
}

// ============================================================
// Pooling — the lane is the channel, so a plane is stored [N][H][W][C]. Each
// case keeps a copy in both orders and compares the result, converted back,
// against the scalar reference.
// ============================================================

/// Product of the spatial dims of a [N, C, (D,) H, W] shape.
template <class Shape>
static int64_t pool_spatial_elems(const Shape& shape)
{
    int64_t s = 1;
    for (size_t i = 2; i < shape.size(); ++i) { s *= shape[i]; }
    return s;
}

/// Channel-last [N, spatial..., C] dims for a dense [N, C, spatial...] shape.
static void pool_cl_dims(const std::vector<int64_t>& dense, int64_t* out)
{
    const int64_t rank = static_cast<int64_t>(dense.size());
    out[0] = dense[0];
    for (int64_t d = 2; d < rank; ++d) { out[d - 1] = dense[d]; }
    out[rank - 1] = dense[1];
}

/// The channel-last desc of a dense one, for shape queries.
static TensorDesc pool_cl_desc(const TensorDesc& dense, const std::vector<int64_t>& shape)
{
    TensorDesc d = dense;
    int64_t dims[8] = {};
    pool_cl_dims(shape, dims);
    d.dims = std::span<const int64_t>(dims, shape.size());
    d.layout = (shape.size() == 5) ? TensorLayout::NDHWC : TensorLayout::NHWC;
    return d;
}

template <typename T>
static void test_vs_ref(const std::vector<int64_t>& shape,
                             const PoolingAttributes& attrs,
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

    const int64_t N   = shape[0];
    const int64_t C   = shape[1];
    const int64_t inS = pool_spatial_elems(shape);
    const TensorLayout cl = (shape.size() == 5) ? TensorLayout::NDHWC
                                                : TensorLayout::NHWC;

    auto [in_vec, in_channel_first] = test::make_random_tensor(shape);

    // ---- Reference, in dense order ----------------------------------------------
    // Shape inference speaks channel-last whatever the storage, so the query
    // uses the NHWC dims while the reference keeps the dense tensor.
    const TensorDesc ref_in[] = {pool_cl_desc(in_channel_first.desc(), shape)};
    auto ref_descs = pooling_desc(attrs, ref_in);
    const int64_t rank = static_cast<int64_t>(shape.size());
    const int64_t outS = ref_descs[0].numel() / (N * C);
    const int64_t out_n = N * C * outS;
    int64_t ref_dims[8] = {};
    ref_dims[0] = N;
    ref_dims[1] = C;
    for (int64_t d = 1; d + 1 < rank; ++d) {
        ref_dims[d + 1] = ref_descs[0].dims[static_cast<size_t>(d)];
    }
    TensorDesc ref_desc;
    ref_desc.rank = rank;
    ref_desc.dims = std::span<const int64_t>(ref_dims, static_cast<size_t>(rank));
    ref_desc.dtype = dt;
    ref_desc.layout = TensorLayout::Dense;

    std::vector<float> ref_buf(static_cast<size_t>(out_n),
                               attrs.add_to ? 1.0f : 0.0f);
    auto ref = test::make_channel_first(ref_desc, ref_buf.data());
    {
        ComputeContext ctx;
        const TensorView r[] = {in_channel_first};
        backend::cpu::reference::pooling_ref(attrs, ref, r, ctx);
    }

    // ---- The same values, in NHWC order ----------------------------------
    const auto in_cl_f = test::to_channel_last<float>(in_vec, N, C, inS);
    std::vector<T> in_cl(in_cl_f.size());
    for (size_t i = 0; i < in_cl.size(); ++i) { in_cl[i] = to_T(in_cl_f[i]); }

    int64_t in_shape_cl[8] = {};
    pool_cl_dims(shape, in_shape_cl);
    TensorView in_v(std::span<const int64_t>(in_shape_cl, shape.size()), dt, in_cl.data(), cl);
    const TensorDesc cl_in[] = {in_v.desc()};
    auto out_descs = pooling_desc(attrs, cl_in);
    NNOPS_EXPECT_TRUE(out_descs[0].layout == cl);
    NNOPS_EXPECT_EQ(out_descs[0].numel(), out_n);

    std::vector<T> out_buf(static_cast<size_t>(out_n),
                           to_T(attrs.add_to ? 1.0f : 0.0f));
    TensorView out_v(std::span<const int64_t>(out_descs[0].dims.data(),
                                              static_cast<size_t>(out_descs[0].rank)),
                     dt, out_buf.data(), cl);

    const TensorView ins[] = {in_v};
    NNOPS_EXPECT_TRUE(is_ok(pooling_run(attrs, out_v, ins)));

    // ---- Back to dense order for the comparison ---------------------------------
    const auto got = test::to_channel_first<T>(out_buf, N, C, outS);
    for (int64_t i = 0; i < out_n; ++i) {
        NNOPS_EXPECT_NEAR(as_f(got[static_cast<size_t>(i)]),
                          ref_buf[static_cast<size_t>(i)], tol);
    }
}

NNOPS_TEST(pooling_max_padding) {
    PoolingAttributes attrs;
    attrs.type = PoolingType::Max;
    attrs.kernel_shape = {1, 3, 3};
    attrs.stride       = {1, 1, 1};
    attrs.padding      = {0, 1, 1};
    test_vs_ref<float>({1, 8, 10, 10}, attrs, 1e-4f);
}

NNOPS_TEST(pooling_max_stride2_odd_width) {
    // Odd width and a short channel block (C=5) at once: the 16-lane chunk
    // runs with five live lanes.
    PoolingAttributes attrs;
    attrs.type = PoolingType::Max;
    attrs.kernel_shape = {1, 3, 3};
    attrs.stride       = {1, 2, 2};
    attrs.padding      = {0, 1, 1};
    test_vs_ref<float>({2, 5, 13, 15}, attrs, 1e-4f);
}

NNOPS_TEST(pooling_avg_padding) {
    PoolingAttributes attrs;
    attrs.type = PoolingType::Average;
    attrs.kernel_shape = {1, 3, 3};
    attrs.stride       = {1, 1, 1};
    attrs.padding      = {0, 1, 1};
    test_vs_ref<float>({1, 16, 9, 9}, attrs, 1e-4f);
}

NNOPS_TEST(pooling_avg_exclude_pad) {
    PoolingAttributes attrs;
    attrs.type = PoolingType::Average;
    attrs.exclude_pad  = true;
    attrs.kernel_shape = {1, 3, 3};
    attrs.stride       = {1, 1, 1};
    attrs.padding      = {0, 1, 1};
    test_vs_ref<float>({1, 3, 7, 7}, attrs, 1e-4f);
}

NNOPS_TEST(pooling_add_to) {
    PoolingAttributes attrs;
    attrs.type = PoolingType::Average;
    attrs.add_to       = true;
    attrs.kernel_shape = {1, 2, 2};
    attrs.stride       = {1, 2, 2};
    test_vs_ref<float>({1, 8, 8, 8}, attrs, 1e-4f);
}

NNOPS_TEST(pooling_f16) {
    PoolingAttributes attrs;
    attrs.type = PoolingType::Average;
    attrs.kernel_shape = {1, 2, 2};
    attrs.stride       = {1, 2, 2};
    test_vs_ref<backend::cpu::half>({1, 8, 8, 8}, attrs, 5e-3f);
}

NNOPS_TEST(pooling_global) {
    // The whole-plane form: one pixel out per image, so with few rows the
    // split has nothing but the channel axis.
    PoolingAttributes attrs;
    attrs.type   = PoolingType::Average;
    attrs.global = true;
    test_vs_ref<float>({2, 11, 9, 13}, attrs, 1e-4f);

    PoolingAttributes mx = attrs;
    mx.type = PoolingType::Max;
    test_vs_ref<float>({2, 11, 9, 13}, mx, 1e-4f);
}

NNOPS_TEST(pooling_3d) {
    PoolingAttributes attrs;
    attrs.type = PoolingType::Max;
    attrs.kernel_shape = {2, 2, 2};
    attrs.stride       = {2, 2, 2};
    test_vs_ref<float>({1, 4, 6, 8, 8}, attrs, 1e-4f);
}

NNOPS_TEST(pooling_3d_avg_padding) {
    PoolingAttributes attrs;
    attrs.type = PoolingType::Average;
    attrs.kernel_shape = {2, 2, 2};
    attrs.stride       = {1, 1, 1};
    attrs.padding      = {1, 1, 1};
    test_vs_ref<float>({1, 5, 4, 5, 6}, attrs, 1e-4f);
}

NNOPS_TEST(pooling_2d_dilation) {
    // C = 5 ends on a short block, and the dilated window keeps the row-group
    // walk's bounds checks busy on the clipped side windows.
    PoolingAttributes attrs;
    attrs.type         = PoolingType::Max;
    attrs.kernel_shape = {1, 3, 3};
    attrs.dilation     = {1, 2, 2};
    test_vs_ref<float>({1, 5, 7, 9}, attrs, 1e-4f);

    attrs.type        = PoolingType::Average;
    attrs.exclude_pad = true;
    attrs.padding     = {0, 1, 1};
    test_vs_ref<float>({2, 8, 9, 11}, attrs, 1e-4f);

    attrs.exclude_pad = false;
    attrs.padding     = {0, 0, 0};
    attrs.kernel_shape = {1, 2, 2};
    attrs.dilation     = {1, 2, 2};
    test_vs_ref<backend::cpu::half>({1, 16, 8, 8}, attrs, 5e-3f);
}

NNOPS_TEST(pooling_3d_dilation) {
    PoolingAttributes attrs;
    attrs.type         = PoolingType::Average;
    attrs.kernel_shape = {2, 2, 2};
    attrs.dilation     = {2, 2, 1};
    test_vs_ref<float>({1, 6, 5, 6, 7}, attrs, 1e-4f);
}

// ---- Quantized ---------------------------------------------------------

template <typename InT, typename OutT>
static void pooling_q_test(const std::vector<int64_t>& shape,
                                const PoolingAttributes& attrs,
                                const QuantParams& in_qp,
                                const QuantParams& out_qp)
{
    constexpr DataType in_dt  = std::is_same_v<InT, int8_t> ? DataType::s8 : DataType::u8;
    constexpr DataType out_dt = std::is_same_v<OutT, int8_t> ? DataType::s8 : DataType::u8;

    auto numel = [](const std::vector<int64_t>& s) {
        int64_t n = 1;
        for (int64_t d : s) n *= d;
        return n;
    };
    const int64_t N   = shape[0];
    const int64_t C   = shape[1];
    const int64_t inS = pool_spatial_elems(shape);

    std::vector<InT> in_data(static_cast<size_t>(numel(shape)));
    for (size_t i = 0; i < in_data.size(); ++i) {
        int32_t v = static_cast<int32_t>((i * 7 + 3) % 9) - 4;
        if constexpr (std::is_same_v<InT, uint8_t>) { v += 4; }
        in_data[i] = static_cast<InT>(v);
    }

    TensorView in_channel_first(std::span<const int64_t>(shape), in_dt, in_data.data(),
                       TensorLayout::Dense, in_qp);

    // ---- Reference (dense order, ground truth) ----
    // Shape inference speaks channel-last whatever the storage.
    const TensorDesc ref_in[] = {pool_cl_desc(in_channel_first.desc(), shape)};
    const TensorDesc cl_out = pooling_desc(attrs, ref_in)[0];
    const int64_t rank = static_cast<int64_t>(shape.size());
    const int64_t outS = cl_out.numel() / (N * C);
    int64_t ref_dims[8] = {};
    ref_dims[0] = N;
    ref_dims[1] = C;
    for (int64_t d = 1; d + 1 < rank; ++d) { ref_dims[d + 1] = cl_out.dims[static_cast<size_t>(d)]; }
    std::vector<OutT> ref_buf(static_cast<size_t>(N * C * outS));
    TensorView ref_out(std::span<const int64_t>(ref_dims, static_cast<size_t>(rank)),
                       out_dt, ref_buf.data(), TensorLayout::Dense, out_qp);
    {
        ComputeContext ctx;
        const TensorView ins[] = {in_channel_first};
        backend::cpu::reference::pooling_ref(attrs, ref_out, ins, ctx);
    }

    // ---- The run under test ------------------------------------------------
    auto in_cl = test::to_channel_last<InT>(in_data, N, C, inS);
    const TensorLayout cl = (shape.size() == 5) ? TensorLayout::NDHWC
                                                : TensorLayout::NHWC;
    int64_t in_shape_cl[8] = {};
    pool_cl_dims(shape, in_shape_cl);
    TensorView in_v(std::span<const int64_t>(in_shape_cl, shape.size()), in_dt, in_cl.data(),
                    cl, in_qp);

    const TensorDesc cl_in[] = {in_v.desc()};
    auto out_desc = pooling_desc(attrs, cl_in)[0];
    NNOPS_EXPECT_TRUE(out_desc.layout == cl);

    std::vector<OutT> out_buf(static_cast<size_t>(N * C * outS));
    TensorView out_v(std::span<const int64_t>(out_desc.dims.data(),
                                              static_cast<size_t>(out_desc.rank)),
                     out_dt, out_buf.data(), cl, out_qp);
    const TensorView ins[] = {in_v};
    NNOPS_EXPECT_TRUE(is_ok(pooling_run(attrs, out_v, ins)));

    // ---- Compare dequantized, within one output step ----------------------
    const auto got = test::to_channel_first<OutT>(out_buf, N, C, outS);
    const float out_scale = out_qp.scale;
    const float out_zero  = static_cast<float>(out_qp.zero_point);
    const int64_t n = N * C * outS;
    for (int64_t i = 0; i < n; ++i) {
        const float fa = (static_cast<float>(ref_buf[static_cast<size_t>(i)]) - out_zero) * out_scale;
        const float fb = (static_cast<float>(got[static_cast<size_t>(i)]) - out_zero) * out_scale;
        NNOPS_EXPECT_NEAR(fa, fb, out_scale * 1.001f);
    }
}

NNOPS_TEST(pooling_q_max_fast_path) {
    // Matching scale/zero_point and dtype: the raw-integer max, on full blocks.
    PoolingAttributes attrs;
    attrs.type = PoolingType::Max;
    attrs.kernel_shape = {1, 3, 3};
    attrs.stride       = {1, 1, 1};
    attrs.padding      = {0, 1, 1};
    pooling_q_test<int8_t, int8_t>({1, 8, 8, 8}, attrs,
        make_per_tensor_q(1.0f, 0), make_per_tensor_q(1.0f, 0));
}

NNOPS_TEST(pooling_q_max_short_block) {
    // C=5: the block is five lanes, short of the eight-lane fast path, so it
    // dequantizes.
    PoolingAttributes attrs;
    attrs.type = PoolingType::Max;
    attrs.kernel_shape = {1, 2, 2};
    attrs.stride       = {1, 2, 2};
    pooling_q_test<int8_t, int8_t>({1, 5, 6, 6}, attrs,
        make_per_tensor_q(1.0f, 0), make_per_tensor_q(1.0f, 0));
}

NNOPS_TEST(pooling_q_max_scale_change) {
    // Differing scale and zero_point: the max cannot run on the raw integers,
    // so it dequantizes, compares, and requantizes.
    PoolingAttributes attrs;
    attrs.type = PoolingType::Max;
    attrs.kernel_shape = {1, 2, 2};
    attrs.stride       = {1, 2, 2};
    pooling_q_test<int8_t, uint8_t>({1, 4, 8, 8}, attrs,
        make_per_tensor_q(2.0f, 0), make_per_tensor_q(1.0f, 128));
}

NNOPS_TEST(pooling_q_u8_to_s8) {
    // Mixed dtype (u8 -> s8) takes the same float path.
    PoolingAttributes attrs;
    attrs.type = PoolingType::Max;
    attrs.kernel_shape = {1, 2, 2};
    attrs.stride       = {1, 2, 2};
    pooling_q_test<uint8_t, int8_t>({1, 8, 8, 8}, attrs,
        make_per_tensor_q(1.0f, 0), make_per_tensor_q(1.0f, 0));
}

NNOPS_TEST(pooling_q_avg_exclude_pad) {
    PoolingAttributes attrs;
    attrs.type = PoolingType::Average;
    attrs.exclude_pad  = true;
    attrs.kernel_shape = {1, 3, 3};
    attrs.stride       = {1, 1, 1};
    attrs.padding      = {0, 1, 1};
    pooling_q_test<int8_t, int8_t>({1, 3, 5, 5}, attrs,
        make_per_tensor_q(1.0f, 0), make_per_tensor_q(1.0f, 0));
}

NNOPS_TEST(pooling_q_avg_reqantize) {
    PoolingAttributes attrs;
    attrs.type = PoolingType::Average;
    attrs.kernel_shape = {1, 3, 3};
    attrs.stride       = {1, 1, 1};
    attrs.padding      = {0, 1, 1};
    pooling_q_test<int8_t, uint8_t>({1, 6, 6, 7}, attrs,
        make_per_tensor_q(2.0f, 0), make_per_tensor_q(1.0f, 128));
}

NNOPS_TEST(pooling_q_global) {
    // Quantized global takes the window walk with the window spelled out; the
    // driver then runs it a row group at a time.
    const auto qp = make_per_tensor_q(1.0f, 0);
    PoolingAttributes attrs;
    attrs.type   = PoolingType::Average;
    attrs.global = true;
    pooling_q_test<int8_t, int8_t>({2, 11, 9, 13}, attrs, qp, qp);

    PoolingAttributes mx = attrs;
    mx.type = PoolingType::Max;
    pooling_q_test<int8_t, int8_t>({2, 11, 9, 13}, mx, qp, qp);
}

// ============================================================
// Adaptive pooling — the window of output index o spans
// [floor(o·I/O), ceil((o+1)·I/O)) on each axis, so a size whose I % O != 0 has
// no fixed kernel/stride form. The scalar reference walks the same bounds.
// ============================================================

NNOPS_TEST(pooling_adaptive) {
    PoolingAttributes attrs;
    attrs.type = PoolingType::Average;
    attrs.output_size = {0, 3, 4};
    test_vs_ref<float>({2, 5, 9, 11}, attrs, 1e-4f);

    PoolingAttributes mx = attrs;
    mx.type = PoolingType::Max;
    test_vs_ref<float>({2, 11, 7, 13}, mx, 1e-4f);
}

NNOPS_TEST(pooling_adaptive_3d) {
    PoolingAttributes attrs;
    attrs.type = PoolingType::Max;
    attrs.output_size = {2, 2, 3};
    test_vs_ref<float>({1, 4, 5, 6, 7}, attrs, 1e-4f);
}

NNOPS_TEST(pooling_adaptive_f16) {
    PoolingAttributes attrs;
    attrs.type = PoolingType::Average;
    attrs.output_size = {0, 3, 3};
    test_vs_ref<backend::cpu::half>({1, 8, 8, 8}, attrs, 5e-3f);
}

NNOPS_TEST(pooling_adaptive_rejects_quantized) {
    TensorDesc in;
    in.rank   = 4;
    in.layout = TensorLayout::NHWC;
    in.dtype  = DataType::s8;
    for (int64_t d : {1, 4, 8, 8}) { in.dims.push_back(d); }

    TensorDesc out;
    out.rank   = 4;
    out.layout = TensorLayout::NHWC;
    out.dtype  = DataType::s8;
    for (int64_t d : {1, 4, 3, 3}) { out.dims.push_back(d); }

    PoolingAttributes attrs;
    attrs.output_size = {0, 3, 3};

    const TensorDesc ins[] = {in};
    const TensorDesc outs[] = {out};
    NNOPS_EXPECT_TRUE(pooling_validate(attrs, ins, outs) == Status::unsupported);
}

// ============================================================
// ceil_mode — the output is rounded up, and a last window that would start in
// the trailing padding is dropped. The window walk itself is unchanged: the
// kernel already bounds-tests every tap.
// ============================================================

NNOPS_TEST(pooling_ceil_mode_hand_checked) {
    // [1, H=5, W=1, C=4], kernel 2x1, stride 2: floor gives 2 windows, ceil 3.
    const int64_t shape[] = {1, 5, 1, 4};
    float data[] = {
        1, 2, 3, 4,   // h0
        5, 6, 7, 8,   // h1
        3, 3, 3, 3,   // h2
        7, 7, 7, 7,   // h3
        2, 2, 2, 2,   // h4
    };
    TensorView in(shape, DataType::f32, data, TensorLayout::NHWC);

    PoolingAttributes attrs;
    attrs.type = PoolingType::Max;
    attrs.kernel_shape = {1, 2, 1};
    attrs.stride = {1, 2, 1};
    attrs.auto_pad = PoolingAttributes::AutoPad::NOTSET;

    TensorDesc out_desc;
    attrs.ceil_mode = false;
    NNOPS_EXPECT_TRUE(is_ok(pooling_output_desc(attrs, in.desc(), out_desc)));
    NNOPS_EXPECT_EQ(out_desc.dims[1], 2);

    attrs.ceil_mode = true;
    NNOPS_EXPECT_TRUE(is_ok(pooling_output_desc(attrs, in.desc(), out_desc)));
    NNOPS_EXPECT_EQ(out_desc.dims[1], 3);

    float out[12] = {};
    auto ov = test::make_channel_first(out_desc, out);
    NNOPS_EXPECT_TRUE(is_ok(pooling(attrs, ov, in)));

    const float want[12] = {5, 6, 7, 8, 7, 7, 7, 7, 2, 2, 2, 2};
    for (int i = 0; i < 12; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

NNOPS_TEST(pooling_ceil_mode_average_divisor) {
    const int64_t shape[] = {1, 5, 1, 4};
    float data[] = {
        1, 2, 3, 4,
        5, 6, 7, 8,
        3, 3, 3, 3,
        7, 7, 7, 7,
        2, 2, 2, 2,
    };
    TensorView in(shape, DataType::f32, data, TensorLayout::NHWC);

    PoolingAttributes attrs;
    attrs.type = PoolingType::Average;
    attrs.kernel_shape = {1, 2, 1};
    attrs.stride = {1, 2, 1};
    attrs.ceil_mode = true;

    TensorDesc out_desc;
    NNOPS_EXPECT_TRUE(is_ok(pooling_output_desc(attrs, in.desc(), out_desc)));
    NNOPS_EXPECT_EQ(out_desc.dims[1], 3);

    // exclude_pad: the last one-tap window divides by its one valid tap.
    attrs.exclude_pad = true;
    float out_ex[12] = {};
    auto ov_ex = test::make_channel_first(out_desc, out_ex);
    NNOPS_EXPECT_TRUE(is_ok(pooling(attrs, ov_ex, in)));
    const float want_ex[12] = {3, 4, 5, 6, 5, 5, 5, 5, 2, 2, 2, 2};
    for (int i = 0; i < 12; ++i) { NNOPS_EXPECT_NEAR(out_ex[i], want_ex[i], 1e-6f); }

    // count_include_pad: the phantom tap past the image counts as zero, so the
    // divisor stays the kernel area (2).
    attrs.exclude_pad = false;
    float out_in[12] = {};
    auto ov_in = test::make_channel_first(out_desc, out_in);
    NNOPS_EXPECT_TRUE(is_ok(pooling(attrs, ov_in, in)));
    const float want_in[12] = {3, 4, 5, 6, 5, 5, 5, 5, 1, 1, 1, 1};
    for (int i = 0; i < 12; ++i) { NNOPS_EXPECT_NEAR(out_in[i], want_in[i], 1e-6f); }
}

NNOPS_TEST(pooling_ceil_mode_drops_last_window) {
    // H=4, kernel 2, stride 2: ceil would name a third window, but it would
    // start at the input's end, so it is dropped. Output stays 2.
    const int64_t shape[] = {1, 4, 1, 2};
    float data[] = {1, 1, 2, 2, 3, 3, 4, 4};
    TensorView in(shape, DataType::f32, data, TensorLayout::NHWC);

    PoolingAttributes attrs;
    attrs.type = PoolingType::Max;
    attrs.kernel_shape = {1, 2, 1};
    attrs.stride = {1, 2, 1};
    attrs.ceil_mode = true;

    TensorDesc out_desc;
    NNOPS_EXPECT_TRUE(is_ok(pooling_output_desc(attrs, in.desc(), out_desc)));
    NNOPS_EXPECT_EQ(out_desc.dims[1], 2);
}

NNOPS_TEST(pooling_ceil_mode_vs_ref) {
    PoolingAttributes attrs;
    attrs.type = PoolingType::Average;
    attrs.kernel_shape = {1, 3, 3};
    attrs.stride = {1, 2, 2};
    attrs.padding = {0, 1, 1};
    attrs.ceil_mode = true;
    test_vs_ref<float>({2, 7, 11, 13}, attrs, 1e-4f);

    attrs.type = PoolingType::Max;
    attrs.exclude_pad = true;
    attrs.padding = {0, 0, 0};
    test_vs_ref<float>({1, 5, 9, 9}, attrs, 1e-4f);
}

// ============================================================
// Asymmetric padding — the window's leading edge moves with padding_begin and
// the output extent uses both ends.
// ============================================================

NNOPS_TEST(pooling_asymmetric_padding_hand_checked) {
    // [1, H=3, W=1, C=1], kernel 2x1, stride 1; one leading and one trailing
    // H pad gives (3 + 1 + 1 - 2) + 1 = 4 output rows.
    const int64_t shape[] = {1, 3, 1, 1};
    float data[] = {1.0f, 5.0f, 2.0f};
    TensorView in(shape, DataType::f32, data, TensorLayout::NHWC);

    PoolingAttributes attrs;
    attrs.type = PoolingType::Max;
    attrs.kernel_shape = {1, 2, 1};
    attrs.stride = {1, 1, 1};
    attrs.padding_begin = {0, 1, 0};
    attrs.padding_end = {0, 1, 0};

    TensorDesc out_desc;
    NNOPS_EXPECT_TRUE(is_ok(pooling_output_desc(attrs, in.desc(), out_desc)));
    NNOPS_EXPECT_EQ(out_desc.dims[1], 4);

    float out[4] = {};
    auto ov = test::make_channel_first(out_desc, out);
    NNOPS_EXPECT_TRUE(is_ok(pooling(attrs, ov, in)));

    // Windows start at -1, 0, 1, 2: {1}, {1,5}, {5,2}, {2}.
    const float want[4] = {1.0f, 5.0f, 5.0f, 2.0f};
    for (int i = 0; i < 4; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

NNOPS_TEST(pooling_asymmetric_padding_average_exclude_pad) {
    const int64_t shape[] = {1, 3, 1, 1};
    float data[] = {1.0f, 5.0f, 2.0f};
    TensorView in(shape, DataType::f32, data, TensorLayout::NHWC);

    PoolingAttributes attrs;
    attrs.type = PoolingType::Average;
    attrs.kernel_shape = {1, 2, 1};
    attrs.stride = {1, 1, 1};
    attrs.padding_begin = {0, 1, 0};
    attrs.padding_end = {0, 1, 0};
    attrs.exclude_pad = true;

    TensorDesc out_desc;
    NNOPS_EXPECT_TRUE(is_ok(pooling_output_desc(attrs, in.desc(), out_desc)));
    NNOPS_EXPECT_EQ(out_desc.dims[1], 4);

    float out[4] = {};
    auto ov = test::make_channel_first(out_desc, out);
    NNOPS_EXPECT_TRUE(is_ok(pooling(attrs, ov, in)));

    const float want[4] = {1.0f, 3.0f, 3.5f, 2.0f};
    for (int i = 0; i < 4; ++i) { NNOPS_EXPECT_NEAR(out[i], want[i], 1e-6f); }
}

NNOPS_TEST(pooling_asymmetric_padding_vs_ref) {
    PoolingAttributes attrs;
    attrs.type = PoolingType::Max;
    attrs.kernel_shape = {1, 3, 2};
    attrs.stride = {1, 2, 1};
    attrs.padding_begin = {0, 1, 0};
    attrs.padding_end = {0, 2, 3};
    test_vs_ref<float>({1, 9, 8, 7}, attrs, 1e-4f);

    attrs.type = PoolingType::Average;
    attrs.exclude_pad = true;
    test_vs_ref<float>({2, 5, 7, 6}, attrs, 1e-4f);
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_pooling {

using namespace nnops;
using namespace nnops::test;

namespace {

/// The device/CPU pair the cases below drive through cuda_run_fn/cpu_run_fn.
auto pooling_call(const PoolingAttributes& attrs)
{
    return [attrs](TensorView& out, std::span<const TensorView> in,
                   const ComputeContext& ctx) {
        return pooling(attrs, out, in[0], ctx);
    };
}

}  // namespace

struct PoolCase {
    std::vector<int64_t> shape;
    PoolingAttributes attrs;
    DataType dtype = DataType::f32;
    TensorLayout layout = TensorLayout::NHWC;
    bool add_to = false;
};

/// f16 rounds through the kernel's accumulator and the CPU's; f32 has nothing
/// to round in max and one divide in average.
std::pair<float, float> tolerance(DataType dt)
{
    return dt == DataType::f16 ? std::pair<float, float>{kF16AccumTol, 2e-2f}
                               : std::pair<float, float>{1e-5f, 1e-5f};
}

void run_case(const PoolCase& c, const char* what)
{
    PoolingAttributes attrs = c.attrs;
    attrs.add_to = c.add_to;

    // NHWC views stay dense: their strides never consult the pitch.
    HostTensor in = make_host_random(c.shape, c.dtype, false, 13, -1.0f, 1.0f,
                                     c.layout);

    const TensorDesc in_desc = in.view.desc();
    const std::vector<TensorDesc> outs = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return pooling_output_desc(at, d, o); }, {&in_desc, 1});
    NNOPS_EXPECT_TRUE(!outs.empty());
    const TensorDesc od = outs.front();
    NNOPS_EXPECT_TRUE(od.layout == c.layout);

    // add_to reads the destination, so both runs must start from the same bytes.
    const auto seed = [&](uint64_t s) {
        return c.add_to ? make_host_random(od.dims, od.dtype, false, s, -1.0f, 1.0f,
                                           c.layout)
                        : make_host_zeroed(od.dims, od.dtype, false, c.layout);
    };
    HostTensor out_ref = seed(41);
    HostTensor out_dev = seed(41);

    const TensorView cpu_ins[] = {in.view};
    cpu_run_fn(pooling_call(attrs), out_ref.view, cpu_ins);

    DeviceTensor din = to_device(in);
    DeviceTensor dout = alloc_like(out_dev.view, out_dev);
    const TensorView dev_ins[] = {din.view};
    cuda_run_fn(pooling_call(attrs), dout.view, dev_ins);
    from_device(dout, out_dev);

    const auto [tol_abs, tol_rel] = tolerance(c.dtype);
    expect_same(out_dev, out_ref, tol_abs, tol_rel, what);
}

PoolingAttributes window(PoolingType type, int64_t k, int64_t stride = 1,
                         int64_t pad = 0, int64_t dilation = 1)
{
    PoolingAttributes a;
    a.type = type;
    a.kernel_shape = {k, k, k};
    a.stride = {stride, stride, stride};
    a.padding = {pad, pad, pad};
    a.dilation = {dilation, dilation, dilation};
    return a;
}

// ============================================================
// NHWC
// ============================================================

NNOPS_TEST(cuda_pooling_vector_lane) {
    // C = 4 (f32) and 8 (f16) divide the 16 B vector exactly; 5 and 17 leave a
    // scalar tail, both a short one and one longer than a vector.
    for (int64_t C : {4, 5, 8, 17}) {
        for (PoolingType type : {PoolingType::Max, PoolingType::Average}) {
            PoolCase c;
            c.shape = {2, 9, 11, C};
            c.layout = TensorLayout::NHWC;
            c.attrs = window(type, 3, 2, 1);
            run_case(c, "cuda_pooling_vector_lane");
        }
    }
}

NNOPS_TEST(cuda_pooling_average_exclude_pad) {
    PoolCase c;
    c.shape = {1, 8, 10, 16};
    c.layout = TensorLayout::NHWC;
    c.attrs = window(PoolingType::Average, 3, 2, 1);
    c.attrs.exclude_pad = true;
    run_case(c, "cuda_pooling_average_exclude_pad");
    c.add_to = true;
    run_case(c, "cuda_pooling_average_exclude_pad");
}

NNOPS_TEST(cuda_pooling_f16) {
    PoolCase c;
    c.shape = {1, 7, 7, 8};
    c.dtype = DataType::f16;
    c.layout = TensorLayout::NHWC;
    c.attrs = window(PoolingType::Max, 2, 2);
    run_case(c, "cuda_pooling_f16");
    c.attrs = window(PoolingType::Average, 3, 1, 1);
    run_case(c, "cuda_pooling_f16");
}

NNOPS_TEST(cuda_pooling_rows) {
    // Unit stride and a square kernel: the kernel that walks two
    // output rows per thread. The max window pads, so its last row is short;
    // the exclude_pad average divides by a count that changes at the border.
    for (DataType dt : {DataType::f32, DataType::f16}) {
        PoolCase c;
        c.shape = {1, 10, 10, 16};
        c.dtype = dt;
        c.layout = TensorLayout::NHWC;
        c.attrs = window(PoolingType::Max, 3, 1, 1);
        run_case(c, "cuda_pooling_rows");
        c.attrs = window(PoolingType::Average, 2, 1, 1);
        c.attrs.exclude_pad = true;
        run_case(c, "cuda_pooling_rows");
    }
    // A 3D unit-stride window takes the same walk with a depth loop.
    PoolCase d;
    d.shape = {1, 3, 6, 6, 8};
    d.layout = TensorLayout::NDHWC;
    d.attrs = window(PoolingType::Average, 3, 1, 1);
    d.attrs.exclude_pad = true;
    run_case(d, "cuda_pooling_rows");
}

NNOPS_TEST(cuda_pooling_flat_fallback) {
    // (image, depth, row) past blockIdx.z's range, on a window that is neither
    // square nor of the walkable sizes: the flat script.
    PoolCase c;
    c.shape = {1, 300, 250, 2, 8};
    c.layout = TensorLayout::NDHWC;
    c.attrs = window(PoolingType::Max, 1, 1, 0);
    run_case(c, "cuda_pooling_flat_fallback");
}

NNOPS_TEST(cuda_pooling_3d) {
    PoolCase c;
    c.shape = {1, 3, 5, 6, 8};
    c.layout = TensorLayout::NDHWC;
    c.attrs = window(PoolingType::Max, 2, 2);
    run_case(c, "cuda_pooling_3d");
    c.attrs = window(PoolingType::Average, 2, 1, 1);
    c.attrs.exclude_pad = true;
    run_case(c, "cuda_pooling_3d");
}

NNOPS_TEST(cuda_pooling_global_nhwc) {
    for (int64_t C : {8, 5, 17}) {
        for (PoolingType type : {PoolingType::Max, PoolingType::Average}) {
            PoolCase c;
            c.shape = {2, 6, 7, C};
            c.layout = TensorLayout::NHWC;
            c.attrs.global = true;
            c.attrs.type = type;
            run_case(c, "cuda_pooling_global_nhwc");
        }
    }
    PoolCase d;
    d.shape = {1, 3, 4, 5, 4};
    d.layout = TensorLayout::NDHWC;
    d.attrs.global = true;
    d.attrs.type = PoolingType::Average;
    d.add_to = true;
    run_case(d, "cuda_pooling_global_nhwc");
}

NNOPS_TEST(cuda_pooling_adaptive) {
    // Adaptive pooling: output index o covers input [floor(o*I/O),
    // ceil((o+1)*I/O)) -- a window a fixed kernel/stride cannot express, which
    // is what this used to compute instead.
    for (PoolingType type : {PoolingType::Max, PoolingType::Average}) {
        for (std::array<int64_t, 3> os :
             {std::array<int64_t, 3>{0, 3, 4}, std::array<int64_t, 3>{0, 1, 1},
              std::array<int64_t, 3>{0, 5, 2}}) {
            PoolCase c;
            c.shape = {2, 7, 9, 8};
            c.attrs.type = type;
            c.attrs.output_size = os;
            run_case(c, type == PoolingType::Max ? "adaptive max" : "adaptive average");
        }
    }
    // 3D, and an output larger than the input on one axis.
    PoolCase d3;
    d3.shape = {1, 4, 5, 6, 8};
    d3.attrs.type = PoolingType::Max;
    d3.attrs.output_size = {2, 2, 3};
    run_case(d3, "adaptive 3d max");
    PoolCase big;
    big.shape = {1, 5, 8, 8};
    big.attrs.type = PoolingType::Average;
    big.attrs.output_size = {0, 9, 9};
    run_case(big, "adaptive larger output");
}

// ============================================================
// Quantized pooling — the channel lane over int8 storage
// ============================================================
//
// PerTensor parameters on both sides, the CPU's quantized contract. Max is
// exact in any domain, and Average divides two f32 values that came from the
// same integers, so the two routes agree within one integer step.

namespace {

QuantParams qtensor(float scale, int32_t zp)
{
    QuantParams qp;
    qp.scale = scale;
    qp.zero_point = zp;
    return qp;
}

void run_quant_pool(std::vector<int64_t> shape, PoolingAttributes attrs, DataType dt,
                    bool global, const char* what)
{
    attrs.global = global;
    const bool s8 = dt == DataType::s8;

    HostTensor x = make_host_int(shape, dt, 601, s8 ? -128 : 0, s8 ? 127 : 255);
    const TensorLayout layout = shape.size() == 5 ? TensorLayout::NDHWC : TensorLayout::NHWC;
    x.view = TensorView(x.view.shape_span(), dt, x.bytes.data(), layout);

    const QuantParams xq = qtensor(0.02f, s8 ? -5 : 128);
    const QuantParams yq = qtensor(0.05f, s8 ? 3 : 110);
    const TensorView ins[] = {with_quant_params(x.view, xq)};
    const HostTensor* owners[] = {&x};

    run_quant_op(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return pooling_output_desc(at, d, o); },
                         [](const PoolingAttributes& a, std::span<TensorView> o,
                            std::span<const TensorView> i, const ComputeContext& c) {
                             return pooling(a, o[0], i[0], c);
                         }),
                 std::span<const TensorView>(ins, 1),
                 std::span<const HostTensor* const>(owners, 1), yq, 1.0f, what);
}

}  // namespace

NNOPS_TEST(cuda_pooling_quant_lane) {
    // C = 16 is one vector; 5 leaves a scalar tail.
    for (int64_t C : {16, 5}) {
        for (PoolingType type : {PoolingType::Max, PoolingType::Average}) {
            PoolingAttributes a;
            a.type = type;
            a.kernel_shape = {1, 3, 3};
            a.stride = {1, 2, 2};
            a.padding = {0, 1, 1};
            a.dilation = {1, 1, 1};
            a.exclude_pad = (type == PoolingType::Average);
            run_quant_pool({2, 9, 11, C}, a, C == 16 ? DataType::s8 : DataType::u8, false,
                           "pooling quant lane");
        }
    }
}

NNOPS_TEST(cuda_pooling_quant_3d_and_global) {
    PoolingAttributes a;
    a.type = PoolingType::Max;
    a.kernel_shape = {2, 2, 2};
    a.stride = {1, 2, 2};
    a.padding = {1, 1, 1};
    a.dilation = {1, 1, 1};
    run_quant_pool({1, 4, 5, 6, 8}, a, DataType::s8, false, "pooling quant 3d");

    PoolingAttributes g;
    g.type = PoolingType::Average;
    g.kernel_shape = {1, 1, 1};
    g.stride = {1, 1, 1};
    g.padding = {0, 0, 0};
    g.dilation = {1, 1, 1};
    run_quant_pool({2, 7, 9, 16}, g, DataType::u8, true, "pooling quant global");
}
}  // namespace cuda_merged_merged_pooling
#endif  // NNOPS_HAS_CUDA
