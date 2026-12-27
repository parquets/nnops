/// @file test_norm.cpp
/// @brief Norm operator tests (CPU reference) — BatchNorm, LayerNorm, RMSNorm,
///        GroupNorm and L2Norm through the shared Norm class / NormAttributes,
///        distinguished by NormType. Class API only.
///
/// The quantized section (s8/u8 X) is the part that needs context. X carries its
/// own PerTensor/PerToken params: the kernel dequantizes one row at a time, runs
/// the float norm row kernel on it, then stores f32/f16 as-is or requantizes
/// with the output TensorView's params. Only axis == rank-1 is defined, so one
/// norm row is exactly one quantization row (the unit of a PerToken
/// scale/zero_point), and the test derives the row width from numel / rows.
///
/// No reference kernel takes integer input, so the expected values are built by
/// hand: dequantize to f32, run reference::norm_ref on that, and requantize by
/// hand when the output is integer.

#include "nnops/ops/norm.hpp"
#include "common/test_harness.hpp"
#include "common/channel_last.hpp"
#include "common/cpu_pool.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "ops/validate_api.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_test_helper.hpp"

using namespace nnops;

namespace {

/// Positional inputs -> the named slots. The tests were written against the
/// kernel's positional list; this splits it with the rule the header documents
/// (type slots, then residual, gate, and the modulation trio).
NormInputs norm_inputs(const NormAttributes& attrs, std::span<const TensorView> in)
{
    NormInputs n;
    if (in.empty()) {
        return n;
    }
    const bool gated = attrs.gate_activation != EpilogueActivateType::None;
    const size_t trailing =
        (gated ? 1u : 0u) + (attrs.modulate ? (attrs.modulation_gate ? 3u : 2u) : 0u);
    const size_t base = in.size() - trailing;

    size_t i = 0;
    n.input = in[i++];
    switch (attrs.type) {
    case NormType::BatchNorm:
        n.scale = in[i++];
        n.bias = in[i++];
        n.mean = in[i++];
        n.variance = in[i++];
        break;
    case NormType::LayerNorm:
    case NormType::GroupNorm:
        n.scale = in[i++];
        if (base >= 3) {
            n.bias = in[i++];
        }
        break;
    case NormType::InstanceNorm:
        if (base >= 2) {
            n.scale = in[i++];
        }
        if (base >= 3) {
            n.bias = in[i++];
        }
        break;
    case NormType::RMSNorm:
        n.scale = in[i++];
        break;
    case NormType::L2Norm:
        break;
    default:
        break;
    }
    if (attrs.add_residual) {
        n.residual = in[i++];
    }
    if (gated) {
        n.gate = in[i++];
    }
    if (attrs.modulate) {
        n.mod_scale = in[i++];
        n.mod_shift = in[i++];
        if (attrs.modulation_gate) {
            n.mod_gate = in[i++];
        }
    }
    return n;
}

std::vector<TensorDesc> norm_desc(const NormAttributes& attrs,
                                  std::span<const TensorDesc> inputs)
{
    TensorDesc out;
    if (!is_ok(norm_output_desc(attrs, inputs, out))) {
        return {};
    }
    return {out};
}

Status norm_run(const NormAttributes& attrs, TensorView& out,
                std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return norm(attrs, out, norm_inputs(attrs, inputs), ctx);
}

Status norm_run(const NormAttributes& attrs, std::span<TensorView> outs,
                std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return norm(attrs, outs[0], norm_inputs(attrs, inputs), ctx);
}

}  // namespace

// The layout-aware scalar norm reference (dense or NHWC).
namespace nnops::backend::cpu::reference {
void norm_ref(const NormAttributes& attrs,
              TensorView& output,
              std::span<const TensorView> inputs,
              const ComputeContext& ctx);
}

// ============================================================
// BatchNorm
// ============================================================

NNOPS_TEST(norm_batchnorm_spatial) {
    const int64_t N = 2, C = 8, H = 3, W = 4;

    auto [in_vec, in_channel_first] = test::make_random_tensor({N, C, H, W}, -1.0f, 1.0f, 300);

    std::vector<float> scale(C), bias(C), mean(C), var(C);
    for (int64_t c = 0; c < C; ++c) {
        const auto i = static_cast<size_t>(c);
        scale[i] = 0.5f + 0.1f * static_cast<float>(c);
        bias[i]  = 0.05f * static_cast<float>(c);
        mean[i]  = 0.1f * static_cast<float>(c) - 0.3f;
        var[i]   = 1.0f + 0.2f * static_cast<float>(c);
    }

    const int64_t shape_c[] = {C};
    TensorView s(shape_c, DataType::f32, scale.data());
    TensorView b(shape_c, DataType::f32, bias.data());
    TensorView m(shape_c, DataType::f32, mean.data());
    TensorView v(shape_c, DataType::f32, var.data());

    NormAttributes attrs;
    attrs.type = NormType::BatchNorm;
    attrs.spatial = true;

    // Golden: the layout-aware scalar reference on the dense input.
    auto dx = in_channel_first.desc();
    auto ds = s.desc();
    auto db = b.desc();
    auto dm = m.desc();
    auto dv = v.desc();
    const TensorDesc desc_arr[] = {dx, ds, db, dm, dv};
    auto descs = norm_desc(attrs, desc_arr);

    std::vector<float> ref_buf(static_cast<size_t>(descs[0].numel()));
    auto ref_out = test::make_channel_first(descs[0], ref_buf.data());
    const TensorView ref_ins[] = {in_channel_first, s, b, m, v};
    {
        ComputeContext ctx;
        backend::cpu::reference::norm_ref(attrs, ref_out, ref_ins, ctx);
    }

    // NHWC: convert in, normalize, convert back.
    const int64_t S = H * W;
    std::vector<float> cl_buf = test::to_channel_last(
        std::span<const float>(in_channel_first.ptr<float>(),
                               static_cast<size_t>(in_channel_first.numel())),
        N, C, S);
    const int64_t shape_cl[] = {N, H, W, C};
    TensorView x_cl(std::span<const int64_t>(shape_cl, 4), DataType::f32, cl_buf.data(),
                    TensorLayout::NHWC);

    const TensorDesc cl_norm_desc[] = {x_cl.desc(), ds, db, dm, dv};
    auto cl_out_desc = norm_desc(attrs, cl_norm_desc);
    NNOPS_EXPECT_EQ(cl_out_desc[0].layout, TensorLayout::NHWC);

    std::vector<float> cl_out_buf(static_cast<size_t>(cl_out_desc[0].numel()));
    TensorView out_cl(std::span<const int64_t>(cl_out_desc[0].dims.data(),
                                              static_cast<size_t>(cl_out_desc[0].rank)),
                      DataType::f32, cl_out_buf.data(), TensorLayout::NHWC);
    const TensorView cl_ins[] = {x_cl, s, b, m, v};
    TensorView cl_outs[] = {out_cl};
    norm_run(attrs, cl_outs, cl_ins);

    std::vector<float> back_buf = test::to_channel_first(
        std::span<const float>(out_cl.ptr<float>(), static_cast<size_t>(out_cl.numel())),
        N, C, S);
    TensorView back(in_channel_first.shape_span(), DataType::f32, back_buf.data());

    NNOPS_EXPECT_TRUE(test::allclose(back, ref_out, 1e-4f, 1e-4f));
}

// ============================================================
// LayerNorm
// ============================================================

NNOPS_TEST(norm_layernorm_simple_last_axis) {
    const int64_t shape[] = {4};
    const int64_t scale_shape[] = {4};

    float x_data[]  = {1.0f, 2.0f, 3.0f, 4.0f};
    float s_data[]  = {1.0f, 1.0f, 1.0f, 1.0f};

    TensorView x(shape, DataType::f32, x_data);
    TensorView s(scale_shape, DataType::f32, s_data);

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;

    auto dx = x.desc();
    auto ds = s.desc();
    const TensorDesc desc_arr[] = {dx, ds};
    auto outs = norm_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(outs[0].rank, 1);
    NNOPS_EXPECT_EQ(outs[0].dims[0], int64_t{4});
    NNOPS_EXPECT_EQ(outs[0].layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(outs[0].dtype, DataType::f32);

    std::vector<float> out_buf(static_cast<size_t>(outs[0].numel()));
    auto out = test::make_channel_first(outs[0], out_buf.data());

    const TensorView ins[] = {x, s};
    norm_run(attrs, out, ins);

    float mean = 2.5f;
    float var = 1.25f;
    float eps = 1e-5f;
    float inv_std = 1.0f / std::sqrt(var + eps);
    for (int i = 0; i < 4; ++i) {
        float expected = (x_data[i] - mean) * inv_std;
        NNOPS_EXPECT_NEAR(out_buf[i], expected, 1e-3f);
    }
}

NNOPS_TEST(norm_layernorm_with_bias) {
    const int64_t shape[] = {2};
    const int64_t scale_shape[] = {2};

    float x_data[]  = {0.0f, 2.0f};
    float s_data[]  = {2.0f, 3.0f};
    float b_data[]  = {1.0f, -1.0f};

    TensorView x(shape, DataType::f32, x_data);
    TensorView s(scale_shape, DataType::f32, s_data);
    TensorView b(scale_shape, DataType::f32, b_data);

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;

    auto dx = x.desc();
    auto ds = s.desc();
    auto db = b.desc();
    const TensorDesc desc_arr[] = {dx, ds, db};
    auto outs = norm_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(outs[0].rank, 1);
    NNOPS_EXPECT_EQ(outs[0].dims[0], int64_t{2});
    NNOPS_EXPECT_EQ(outs[0].layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(outs[0].dtype, DataType::f32);

    std::vector<float> out_buf(static_cast<size_t>(outs[0].numel()));
    auto out = test::make_channel_first(outs[0], out_buf.data());

    const TensorView ins[] = {x, s, b};
    norm_run(attrs, out, ins);

    float mean = 1.0f;
    float var = 1.0f;
    float inv_std = 1.0f / std::sqrt(var + 1e-5f);
    for (int i = 0; i < 2; ++i) {
        float norm = (x_data[i] - mean) * inv_std;
        float expected = norm * s_data[i] + b_data[i];
        NNOPS_EXPECT_NEAR(out_buf[i], expected, 1e-3f);
    }
}

NNOPS_TEST(norm_layernorm_2d_axis_1) {
    const int64_t shape[] = {2, 3};
    const int64_t scale_shape[] = {3};

    float x_data[]  = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    float s_data[]  = {1.0f, 1.0f, 1.0f};

    TensorView x(shape, DataType::f32, x_data);
    TensorView s(scale_shape, DataType::f32, s_data);

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;
    attrs.axis = 1;

    auto dx = x.desc();
    auto ds = s.desc();
    const TensorDesc desc_arr[] = {dx, ds};
    auto outs = norm_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(outs[0].rank, 2);
    NNOPS_EXPECT_EQ(outs[0].dims[0], int64_t{2});
    NNOPS_EXPECT_EQ(outs[0].dims[1], int64_t{3});
    NNOPS_EXPECT_EQ(outs[0].layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(outs[0].dtype, DataType::f32);

    std::vector<float> out_buf(static_cast<size_t>(outs[0].numel()));
    auto out = test::make_channel_first(outs[0], out_buf.data());

    const TensorView ins[] = {x, s};
    norm_run(attrs, out, ins);

    float var = (1.0f + 0.0f + 1.0f) / 3.0f;
    float inv_std = 1.0f / std::sqrt(var + 1e-5f);

    NNOPS_EXPECT_NEAR(out_buf[0], (1.0f - 2.0f) * inv_std, 1e-3f);
    NNOPS_EXPECT_NEAR(out_buf[1], (2.0f - 2.0f) * inv_std, 1e-3f);
    NNOPS_EXPECT_NEAR(out_buf[2], (3.0f - 2.0f) * inv_std, 1e-3f);
    NNOPS_EXPECT_NEAR(out_buf[3], (4.0f - 5.0f) * inv_std, 1e-3f);
    NNOPS_EXPECT_NEAR(out_buf[4], (5.0f - 5.0f) * inv_std, 1e-3f);
    NNOPS_EXPECT_NEAR(out_buf[5], (6.0f - 5.0f) * inv_std, 1e-3f);
}

NNOPS_TEST(norm_layernorm_random) {
    auto [in_vec, input] = test::make_random_tensor({4, 8}, -1.0f, 1.0f);
    std::vector<float> scale_buf(8, 1.0f);

    int64_t shape_s[] = {8};
    TensorView s(shape_s, DataType::f32, scale_buf.data());

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;

    auto di = input.desc();
    auto ds = s.desc();
    const TensorDesc desc_arr[] = {di, ds};
    auto outs = norm_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(outs[0].rank, 2);
    NNOPS_EXPECT_EQ(outs[0].dims[0], int64_t{4});
    NNOPS_EXPECT_EQ(outs[0].dims[1], int64_t{8});
    NNOPS_EXPECT_EQ(outs[0].layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(outs[0].dtype, DataType::f32);

    std::vector<float> out_buf(static_cast<size_t>(outs[0].numel()));
    auto out = test::make_channel_first(outs[0], out_buf.data());

    const TensorView ins[] = {input, s};
    norm_run(attrs, out, ins);

    for (int r = 0; r < 4; ++r) {
        float row_mean = 0.0f;
        for (int c = 0; c < 8; ++c) { row_mean += out_buf[r * 8 + c]; }
        row_mean /= 8.0f;
        NNOPS_EXPECT_NEAR(row_mean, 0.0f, 1e-3f);

        float row_var = 0.0f;
        for (int c = 0; c < 8; ++c) {
            float d = out_buf[r * 8 + c] - row_mean;
            row_var += d * d;
        }
        row_var /= 8.0f;
        NNOPS_EXPECT_NEAR(row_var, 1.0f, 0.1f);
    }
}

NNOPS_TEST(norm_layernorm_random_f16) {
    auto [x_f32_vec, _] = test::make_random_tensor({4, 8}, -1.0f, 1.0f, 400);
    auto [s_f32_vec, __] = test::make_random_tensor({8}, 0.5f, 2.0f, 401);
    auto [b_f32_vec, ___] = test::make_random_tensor({8}, -0.5f, 0.5f, 402);

    auto x_f16 = test::f32_to_f16(x_f32_vec);
    auto s_f16 = test::f32_to_f16(s_f32_vec);
    auto b_f16 = test::f32_to_f16(b_f32_vec);

    const int64_t x_shape[] = {4, 8};
    const int64_t c_shape[] = {8};
    TensorView x(x_shape, DataType::f16, x_f16.data());
    TensorView s(c_shape, DataType::f16, s_f16.data());
    TensorView b(c_shape, DataType::f16, b_f16.data());

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;

    auto dx = x.desc();
    auto ds = s.desc();
    auto db = b.desc();
    const TensorDesc desc_arr[] = {dx, ds, db};
    auto outs = norm_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(outs[0].dtype, DataType::f16);

    std::vector<nnops::backend::cpu::half> out_buf(static_cast<size_t>(outs[0].numel()));
    auto out = test::make_channel_first(outs[0], out_buf.data());

    const TensorView ins[] = {x, s, b};
    norm_run(attrs, out, ins);

    for (size_t i = 0; i < out_buf.size(); ++i) {
        float v = simd::s_load(&out_buf[i]);
        NNOPS_EXPECT_TRUE(std::isfinite(v));
        NNOPS_EXPECT_TRUE(std::abs(v) < 100.0f);
    }
}

// ============================================================
// RMSNorm
// ============================================================

NNOPS_TEST(norm_rmsnorm_simple_last_axis) {
    const int64_t shape[] = {4};
    const int64_t scale_shape[] = {4};

    float x_data[]  = {1.0f, 2.0f, 3.0f, 4.0f};
    float s_data[]  = {1.0f, 1.0f, 1.0f, 1.0f};

    TensorView x(shape, DataType::f32, x_data);
    TensorView s(scale_shape, DataType::f32, s_data);

    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;

    auto d_x = x.desc();
    auto d_s = s.desc();
    const TensorDesc desc_arr[] = {d_x, d_s};
    auto descs = norm_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(1));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(4));
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {x, s};
    norm_run(attrs, y, ins);

    float sum_sq = 1.0f + 4.0f + 9.0f + 16.0f;
    float rms = std::sqrt(sum_sq / 4.0f + 1e-5f);
    for (int i = 0; i < 4; ++i) {
        float expected = x_data[i] / rms;
        NNOPS_EXPECT_NEAR(out_buf[i], expected, 1e-3f);
    }
}

NNOPS_TEST(norm_rmsnorm_with_scale) {
    const int64_t shape[] = {2};
    const int64_t scale_shape[] = {2};

    float x_data[]  = {2.0f, 4.0f};
    float s_data[]  = {0.5f, 2.0f};

    TensorView x(shape, DataType::f32, x_data);
    TensorView s(scale_shape, DataType::f32, s_data);

    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;

    auto d_x = x.desc();
    auto d_s = s.desc();
    const TensorDesc desc_arr[] = {d_x, d_s};
    auto descs = norm_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(1));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {x, s};
    norm_run(attrs, y, ins);

    float rms = std::sqrt(10.0f + 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[0], 2.0f / rms * 0.5f, 1e-3f);
    NNOPS_EXPECT_NEAR(out_buf[1], 4.0f / rms * 2.0f, 1e-3f);
}

NNOPS_TEST(norm_rmsnorm_2d_axis_1) {
    const int64_t shape[] = {2, 2};
    const int64_t scale_shape[] = {2};

    float x_data[]  = {1.0f, 1.0f, 2.0f, 0.0f};
    float s_data[]  = {1.0f, 1.0f};

    TensorView x(shape, DataType::f32, x_data);
    TensorView s(scale_shape, DataType::f32, s_data);

    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;
    attrs.axis = 1;

    auto d_x = x.desc();
    auto d_s = s.desc();
    const TensorDesc desc_arr[] = {d_x, d_s};
    auto descs = norm_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {x, s};
    norm_run(attrs, y, ins);

    float rms0 = std::sqrt(1.0f + 1e-5f);
    float rms1 = std::sqrt(2.0f + 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[0], 1.0f / rms0, 1e-3f);
    NNOPS_EXPECT_NEAR(out_buf[1], 1.0f / rms0, 1e-3f);
    NNOPS_EXPECT_NEAR(out_buf[2], 2.0f / rms1, 1e-3f);
    NNOPS_EXPECT_NEAR(out_buf[3], 0.0f, 1e-3f);
}

NNOPS_TEST(norm_rmsnorm_random) {
    auto [in_vec, input] = test::make_random_tensor({3, 6}, -1.0f, 1.0f);
    std::vector<float> scale_buf(6, 1.0f);

    const int64_t scale_shape[] = {6};
    TensorView s(scale_shape, DataType::f32, scale_buf.data());

    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;

    auto d_x = input.desc();
    auto d_s = s.desc();
    const TensorDesc desc_arr[] = {d_x, d_s};
    auto descs = norm_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(3));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(6));
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {input, s};
    norm_run(attrs, y, ins);

    for (int r = 0; r < 3; ++r) {
        float sum_sq = 0.0f;
        for (int c = 0; c < 6; ++c) {
            sum_sq += y.ptr<float>()[r * 6 + c] * y.ptr<float>()[r * 6 + c];
        }
        float rms = std::sqrt(sum_sq / 6.0f);
        NNOPS_EXPECT_NEAR(rms, 1.0f, 0.1f);
    }
}

NNOPS_TEST(norm_rmsnorm_random_f16) {
    auto [x_f32_vec, _] = test::make_random_tensor({3, 6}, -1.0f, 1.0f, 500);
    auto [s_f32_vec, __] = test::make_random_tensor({6}, 0.5f, 2.0f, 501);

    auto x_f16 = test::f32_to_f16(x_f32_vec);
    auto s_f16 = test::f32_to_f16(s_f32_vec);

    const int64_t x_shape[] = {3, 6};
    const int64_t s_shape[] = {6};
    TensorView x(x_shape, DataType::f16, x_f16.data());
    TensorView s(s_shape, DataType::f16, s_f16.data());

    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;

    auto d_x = x.desc();
    auto d_s = s.desc();
    const TensorDesc desc_arr[] = {d_x, d_s};
    auto descs = norm_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);

    std::vector<nnops::backend::cpu::half> out_buf(static_cast<size_t>(descs[0].numel()));
    auto y = test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {x, s};
    norm_run(attrs, y, ins);

    for (int r = 0; r < 3; ++r) {
        float sum_sq = 0.0f;
        for (int c = 0; c < 6; ++c) {
            float v = simd::s_load(&out_buf[static_cast<size_t>(r * 6 + c)]);
            NNOPS_EXPECT_TRUE(std::isfinite(v));
            sum_sq += v * v;
        }
        float rms = std::sqrt(sum_sq / 6.0f);
        NNOPS_EXPECT_TRUE(rms > 0.01f && rms < 100.0f);
    }
}

// ============================================================
// 1-centered weight (one_plus_weight) — Gemma's zero-centered norms
// ============================================================

NNOPS_TEST(norm_one_plus_weight_rmsnorm_hand) {
    // y = x / rms(x) * (1 + w), with w the stored *offset* rather than the
    // scale. Written out by hand, and the same weight without the attribute is
    // run alongside so a kernel that ignored the flag could not pass both.
    const int64_t shape[]  = {2, 4};
    const int64_t sshape[] = {4};
    const float x_data[] = {1.0f, 2.0f, 3.0f, 4.0f,
                            0.5f, -1.5f, 2.5f, -0.5f};
    const float w_data[] = {0.5f, -0.25f, 0.0f, 2.0f};

    TensorView x(shape, DataType::f32, const_cast<float*>(x_data));
    TensorView w(sshape, DataType::f32, const_cast<float*>(w_data));

    const TensorDesc desc_arr[] = {x.desc(), w.desc()};

    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;
    attrs.one_plus_weight = true;

    auto outs = norm_desc(attrs, desc_arr);
    std::vector<float> got(static_cast<size_t>(outs[0].numel()), 0.0f);
    auto y = test::make_channel_first(outs[0], got.data());

    const TensorView ins[] = {x, w};
    NNOPS_EXPECT_TRUE(norm_run(attrs, y, ins) == Status::ok);

    for (int row = 0; row < 2; ++row) {
        float sum_sq = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const float v = x_data[4 * row + i];
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(sum_sq / 4.0f + 1e-5f);
        for (int i = 0; i < 4; ++i) {
            const float want = x_data[4 * row + i] * inv_rms * (w_data[i] + 1.0f);
            NNOPS_EXPECT_NEAR(got[static_cast<size_t>(4 * row + i)], want, 1e-5f);
        }
    }

    // Same weight, plain attributes: the scale is w itself.
    NormAttributes plain;
    plain.type = NormType::RMSNorm;
    std::vector<float> plain_buf(static_cast<size_t>(outs[0].numel()), 0.0f);
    auto y_plain = test::make_channel_first(outs[0], plain_buf.data());
    NNOPS_EXPECT_TRUE(norm_run(plain, y_plain, ins) == Status::ok);

    // The flag has to be observable: every input is non-zero, so no column can
    // come out the same (w = 0 scales the plain form to zero).
    for (int i = 0; i < 8; ++i) {
        NNOPS_EXPECT_TRUE(std::abs(got[static_cast<size_t>(i)] -
                                   plain_buf[static_cast<size_t>(i)]) > 1e-4f);
    }
}

NNOPS_TEST(norm_one_plus_weight_layernorm_with_bias) {
    // The +1 touches the scale only; the bias is added afterwards.
    const int64_t shape[]  = {1, 3};
    const int64_t sshape[] = {3};
    const float x_data[] = {1.0f, 2.0f, 6.0f};
    const float w_data[] = {0.25f, -0.5f, 1.0f};
    const float b_data[] = {0.1f, 0.2f, -0.3f};

    TensorView x(shape, DataType::f32, const_cast<float*>(x_data));
    TensorView w(sshape, DataType::f32, const_cast<float*>(w_data));
    TensorView b(sshape, DataType::f32, const_cast<float*>(b_data));

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;
    attrs.one_plus_weight = true;

    const TensorDesc desc_arr[] = {x.desc(), w.desc(), b.desc()};
    auto outs = norm_desc(attrs, desc_arr);
    std::vector<float> got(static_cast<size_t>(outs[0].numel()), 0.0f);
    auto y = test::make_channel_first(outs[0], got.data());

    const TensorView ins[] = {x, w, b};
    NNOPS_EXPECT_TRUE(norm_run(attrs, y, ins) == Status::ok);

    const float mean = 3.0f;
    const float var = (4.0f + 1.0f + 9.0f) / 3.0f;
    const float inv_std = 1.0f / std::sqrt(var + 1e-5f);
    for (int i = 0; i < 3; ++i) {
        const float want = (x_data[i] - mean) * inv_std * (w_data[i] + 1.0f) + b_data[i];
        NNOPS_EXPECT_NEAR(got[static_cast<size_t>(i)], want, 1e-5f);
    }
}

NNOPS_TEST(norm_one_plus_weight_matches_shifted_weight) {
    // The attribute is exactly a stored `w + 1`, so both forms agree — over the
    // SIMD row, a scalar weight (the broadcast branch), the pre-add residual,
    // and the strided general path the row kernel does not cover.
    constexpr float kEpsF32 = 1e-3f;
    auto [x_vec, x] = test::make_random_tensor({3, 40}, -2.0f, 2.0f, 800);
    auto [w_vec, w] = test::make_random_tensor({40}, -0.4f, 0.4f, 801);
    auto [r_vec, r] = test::make_random_tensor({3, 40}, -0.5f, 0.5f, 802);
    auto [b_vec, b] = test::make_random_tensor({40}, -0.2f, 0.2f, 803);
    (void)x_vec; (void)r_vec;
    std::vector<float> w_shifted(w_vec);
    for (auto& v : w_shifted) { v += 1.0f; }

    const int64_t wshape[] = {40};
    TensorView w1(wshape, DataType::f32, w_shifted.data());

    // Scalar weight: the broadcast branch, one element of storage. Scale and
    // bias broadcast together, so the scalar form takes a scalar bias too.
    const int64_t one_shape[] = {1};
    const float scalar_w = 0.125f;
    const float scalar_w1 = 1.125f;
    const float scalar_b = 0.05f;
    TensorView w_scalar(one_shape, DataType::f32, const_cast<float*>(&scalar_w));
    TensorView w1_scalar(one_shape, DataType::f32, const_cast<float*>(&scalar_w1));
    TensorView b_scalar(one_shape, DataType::f32, const_cast<float*>(&scalar_b));

    for (NormType type : {NormType::LayerNorm, NormType::RMSNorm}) {
        for (int residual = 0; residual < 2; ++residual) {
            for (int scalar = 0; scalar < 2; ++scalar) {
                const TensorView& wa = scalar ? w_scalar : w;
                const TensorView& wb = scalar ? w1_scalar : w1;

                NormAttributes on;
                on.type = type;
                on.one_plus_weight = true;
                on.add_residual = (residual != 0);
                NormAttributes off = on;
                off.one_plus_weight = false;

                // LayerNorm's residual form keeps the bias slot, so it is a
                // four-input call; RMSNorm has no bias.
                std::vector<TensorView> ins_on = {x, wa};
                std::vector<TensorView> ins_off = {x, wb};
                if (type == NormType::LayerNorm) {
                    const TensorView& bias = scalar ? b_scalar : b;
                    ins_on.push_back(bias);
                    ins_off.push_back(bias);
                }
                if (residual) {
                    ins_on.push_back(r);
                    ins_off.push_back(r);
                }

                std::vector<TensorDesc> d_on;
                std::vector<TensorDesc> d_off;
                for (const auto& t : ins_on) { d_on.push_back(t.desc()); }
                for (const auto& t : ins_off) { d_off.push_back(t.desc()); }

                auto out_on = norm_desc(on, d_on);
                auto out_off = norm_desc(off, d_off);

                std::vector<float> buf_on(static_cast<size_t>(out_on[0].numel()), 0.0f);
                std::vector<float> buf_off(static_cast<size_t>(out_off[0].numel()), 0.0f);
                auto y_on = test::make_channel_first(out_on[0], buf_on.data());
                auto y_off = test::make_channel_first(out_off[0], buf_off.data());

                NNOPS_EXPECT_TRUE(norm_run(on, y_on, ins_on) == Status::ok);
                NNOPS_EXPECT_TRUE(norm_run(off, y_off, ins_off) == Status::ok);
                NNOPS_EXPECT_TRUE(test::allclose(y_on, y_off, kEpsF32, kEpsF32));
            }
        }
    }

    // Strided: axis 0 makes the normalized span the whole tensor, which the
    // general (offset-walking) path handles; one_plus is still the scale.
    {
        const int64_t flat_w_shape[] = {120};
        std::vector<float> w_flat(120, 0.05f);
        std::vector<float> w1_flat(120, 1.05f);
        TensorView wa(flat_w_shape, DataType::f32, w_flat.data());
        TensorView wb(flat_w_shape, DataType::f32, w1_flat.data());

        NormAttributes on;
        on.type = NormType::LayerNorm;
        on.axis = 0;
        on.one_plus_weight = true;
        NormAttributes off = on;
        off.one_plus_weight = false;

        const TensorDesc d_on[] = {x.desc(), wa.desc()};
        const TensorDesc d_off[] = {x.desc(), wb.desc()};
        auto out_on = norm_desc(on, d_on);
        auto out_off = norm_desc(off, d_off);

        std::vector<float> buf_on(static_cast<size_t>(out_on[0].numel()), 0.0f);
        std::vector<float> buf_off(static_cast<size_t>(out_off[0].numel()), 0.0f);
        auto y_on = test::make_channel_first(out_on[0], buf_on.data());
        auto y_off = test::make_channel_first(out_off[0], buf_off.data());

        const TensorView ins_on[] = {x, wa};
        const TensorView ins_off[] = {x, wb};
        NNOPS_EXPECT_TRUE(norm_run(on, y_on, ins_on) == Status::ok);
        NNOPS_EXPECT_TRUE(norm_run(off, y_off, ins_off) == Status::ok);
        NNOPS_EXPECT_TRUE(test::allclose(y_on, y_off, kEpsF32, kEpsF32));
    }
}

NNOPS_TEST(norm_one_plus_weight_f16) {
    // The stored offset is what makes this usable in f16: w = 0.02 is exactly
    // representable, 1 + w rounds — so the kernel must add the one per element
    // rather than fold it into a weight.
    auto [x_vec, _x] = test::make_random_tensor({2, 32}, -1.0f, 1.0f, 810);
    auto [w_vec, _w] = test::make_random_tensor({32}, -0.1f, 0.1f, 811);
    (void)_x; (void)_w;

    auto x_f16 = test::f32_to_f16(x_vec);
    auto w_f16 = test::f32_to_f16(w_vec);

    const int64_t x_shape[] = {2, 32};
    const int64_t w_shape[] = {32};
    TensorView x(x_shape, DataType::f16, x_f16.data());
    TensorView w(w_shape, DataType::f16, w_f16.data());

    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;
    attrs.one_plus_weight = true;

    const TensorDesc desc_arr[] = {x.desc(), w.desc()};
    auto outs = norm_desc(attrs, desc_arr);
    NNOPS_EXPECT_EQ(static_cast<int>(outs[0].dtype), static_cast<int>(DataType::f16));

    std::vector<nnops::backend::cpu::half> got(static_cast<size_t>(outs[0].numel()));
    auto y = test::make_channel_first(outs[0], got.data());
    const TensorView ins[] = {x, w};
    NNOPS_EXPECT_TRUE(norm_run(attrs, y, ins) == Status::ok);

    // Golden from the f16 values widened to f32.
    for (int row = 0; row < 2; ++row) {
        float sum_sq = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float v = simd::s_load(&x_f16[static_cast<size_t>(32 * row + i)]);
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(sum_sq / 32.0f + 1e-5f);
        for (int i = 0; i < 32; ++i) {
            const float xv = simd::s_load(&x_f16[static_cast<size_t>(32 * row + i)]);
            const float wv = simd::s_load(&w_f16[static_cast<size_t>(i)]);
            const float want = xv * inv_rms * (wv + 1.0f);
            NNOPS_EXPECT_NEAR(simd::s_load(&got[static_cast<size_t>(32 * row + i)]),
                              want, 5e-3f);
        }
    }
}

NNOPS_TEST(norm_one_plus_weight_rejected_types) {
    // Only the two row-kernel scale types read `scale` element-wise; BatchNorm
    // folds ns/nb, GroupNorm broadcasts one pair, L2Norm has no scale.
    const int64_t shape[] = {1, 4, 1, 1};
    const int64_t cshape[] = {4};

    std::vector<float> x_buf(4, 1.0f);
    std::vector<float> c_buf(4, 1.0f);
    TensorView x(shape, DataType::f32, x_buf.data(), TensorLayout::NHWC);
    TensorView c(cshape, DataType::f32, c_buf.data());
    TensorView one(cshape, DataType::f32, c_buf.data());

    const TensorDesc out_desc[] = {x.desc()};

    auto expect_unsupported = [&](NormType type, std::span<const TensorDesc> ins) {
        NormAttributes attrs;
        attrs.type = type;
        attrs.one_plus_weight = true;
        NNOPS_EXPECT_TRUE(norm_validate(attrs, ins, std::span<const TensorDesc>(out_desc, 1)) ==
                          Status::unsupported);
    };

    const TensorDesc bn_desc[] = {x.desc(), c.desc(), c.desc(), c.desc(), c.desc()};
    const TensorDesc xb_desc[] = {x.desc(), c.desc()};
    const TensorDesc x_desc[]  = {x.desc()};
    expect_unsupported(NormType::BatchNorm, std::span<const TensorDesc>(bn_desc, 5));
    expect_unsupported(NormType::GroupNorm, std::span<const TensorDesc>(xb_desc, 2));
    expect_unsupported(NormType::L2Norm,    std::span<const TensorDesc>(x_desc, 1));

    // The two that do read it validate clean.
    for (NormType type : {NormType::LayerNorm, NormType::RMSNorm}) {
        NormAttributes attrs;
        attrs.type = type;
        attrs.one_plus_weight = true;
        const TensorDesc desc[] = {x.desc(), one.desc()};
        NNOPS_EXPECT_TRUE(norm_validate(attrs, std::span<const TensorDesc>(desc, 2),
                                       std::span<const TensorDesc>(out_desc, 1)) ==
                          Status::ok);
    }
}

// ============================================================
// RMSNormGated — `rms_norm(x) * act(gate)` (GatedDeltaNet)
// ============================================================

namespace {

/// Scalar act(g) the gated form multiplies by.
float gated_act(EpilogueActivateType a, float g) {
    switch (a) {
    case EpilogueActivateType::Silu:    return g / (1.0f + std::exp(-g));
    case EpilogueActivateType::Gelu:    return 0.5f * g *
        (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g)));
    case EpilogueActivateType::Relu:    return g > 0.0f ? g : 0.0f;
    case EpilogueActivateType::Sigmoid: return 1.0f / (1.0f + std::exp(-g));
    case EpilogueActivateType::Tanh:    return std::tanh(g);
    default:                            return g;
    }
}

}  // anonymous namespace

NNOPS_TEST(norm_rmsnorm_gated_hand) {
    // y = x / rms(x) * (1 + w) * silu(g): written out by hand, over a row pair,
    // so a kernel that dropped the gate (or applied it to x) cannot match.
    const int64_t shape[]  = {2, 4};
    const int64_t sshape[] = {4};
    const float x_data[] = {1.0f, 2.0f, 3.0f, 4.0f,
                            0.5f, -1.5f, 2.5f, -0.5f};
    const float w_data[] = {0.1f, -0.2f, 0.0f, 0.4f};
    const float g_data[] = {0.5f, -1.0f, 2.0f, -0.25f,
                            1.5f, 0.0f, -2.0f, 0.75f};

    TensorView x(shape, DataType::f32, const_cast<float*>(x_data));
    TensorView w(sshape, DataType::f32, const_cast<float*>(w_data));
    TensorView g(shape, DataType::f32, const_cast<float*>(g_data));

    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;
    attrs.one_plus_weight = true;
    attrs.gate_activation = EpilogueActivateType::Silu;

    const TensorDesc desc_arr[] = {x.desc(), w.desc(), g.desc()};
    auto outs = norm_desc(attrs, desc_arr);
    std::vector<float> got(static_cast<size_t>(outs[0].numel()), 0.0f);
    auto y = test::make_channel_first(outs[0], got.data());

    const TensorView ins[] = {x, w, g};
    NNOPS_EXPECT_TRUE(norm_run(attrs, y, ins) == Status::ok);

    for (int row = 0; row < 2; ++row) {
        float sum_sq = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const float v = x_data[4 * row + i];
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(sum_sq / 4.0f + 1e-5f);
        for (int i = 0; i < 4; ++i) {
            const int idx = 4 * row + i;
            const float s = w_data[i] + 1.0f;
            const float silu = g_data[idx] / (1.0f + std::exp(-g_data[idx]));
            const float want = x_data[idx] * inv_rms * s * silu;
            NNOPS_EXPECT_NEAR(got[static_cast<size_t>(idx)], want, 1e-5f);
        }
    }
}

NNOPS_TEST(norm_rmsnorm_gated_activations) {
    // Every activation the gated form admits, over the same row: the expected
    // value is a scalar evaluation of act() against the same normalized row.
    auto [x_vec, x] = test::make_random_tensor({3, 16}, -1.5f, 1.5f, 820);
    auto [w_vec, w] = test::make_random_tensor({16}, -0.3f, 0.3f, 821);
    auto [g_vec, g] = test::make_random_tensor({3, 16}, -2.0f, 2.0f, 822);

    for (EpilogueActivateType act : {EpilogueActivateType::Silu,
                                     EpilogueActivateType::Gelu,
                                     EpilogueActivateType::Relu,
                                     EpilogueActivateType::Sigmoid,
                                     EpilogueActivateType::Tanh}) {
        NormAttributes attrs;
        attrs.type = NormType::RMSNorm;
        attrs.gate_activation = act;

        const TensorDesc desc_arr[] = {x.desc(), w.desc(), g.desc()};
        auto outs = norm_desc(attrs, desc_arr);
        std::vector<float> got(static_cast<size_t>(outs[0].numel()), 0.0f);
        auto y = test::make_channel_first(outs[0], got.data());

        const TensorView ins[] = {x, w, g};
        NNOPS_EXPECT_TRUE(norm_run(attrs, y, ins) == Status::ok);

        for (int row = 0; row < 3; ++row) {
            float sum_sq = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const float v = x_vec[static_cast<size_t>(16 * row + i)];
                sum_sq += v * v;
            }
            const float inv_rms = 1.0f / std::sqrt(sum_sq / 16.0f + 1e-5f);
            for (int i = 0; i < 16; ++i) {
                const size_t idx = static_cast<size_t>(16 * row + i);
                const float want = x_vec[idx] * inv_rms * w_vec[idx % 16] *
                                   gated_act(act, g_vec[idx]);
                NNOPS_EXPECT_NEAR(got[idx], want, 1e-4f);
            }
        }
    }
}

NNOPS_TEST(norm_rmsnorm_gated_residual) {
    // `norm(x + r) * act(g)`: the residual feeds the reduction and the gate is
    // applied last, so the slot order [X, scale, residual, gate] matters.
    const int64_t shape[]  = {1, 4};
    const int64_t sshape[] = {4};
    const float x_data[] = {1.0f, -1.0f, 0.5f, 2.0f};
    const float w_data[] = {1.0f, 0.5f, 1.5f, 0.0f};
    const float r_data[] = {0.5f, 0.5f, -0.5f, -1.0f};
    const float g_data[] = {1.0f, -1.0f, 0.25f, -0.25f};

    TensorView x(shape, DataType::f32, const_cast<float*>(x_data));
    TensorView w(sshape, DataType::f32, const_cast<float*>(w_data));
    TensorView r(shape, DataType::f32, const_cast<float*>(r_data));
    TensorView g(shape, DataType::f32, const_cast<float*>(g_data));

    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;
    attrs.add_residual = true;
    attrs.gate_activation = EpilogueActivateType::Silu;

    const TensorDesc desc_arr[] = {x.desc(), w.desc(), r.desc(), g.desc()};
    auto outs = norm_desc(attrs, desc_arr);
    std::vector<float> got(static_cast<size_t>(outs[0].numel()), 0.0f);
    auto y = test::make_channel_first(outs[0], got.data());

    const TensorView ins[] = {x, w, r, g};
    NNOPS_EXPECT_TRUE(norm_run(attrs, y, ins) == Status::ok);

    float sum_sq = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const float v = x_data[i] + r_data[i];
        sum_sq += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(sum_sq / 4.0f + 1e-5f);
    for (int i = 0; i < 4; ++i) {
        const float silu = g_data[i] / (1.0f + std::exp(-g_data[i]));
        const float want = (x_data[i] + r_data[i]) * inv_rms * w_data[i] * silu;
        NNOPS_EXPECT_NEAR(got[static_cast<size_t>(i)], want, 1e-5f);
    }
}

NNOPS_TEST(norm_rmsnorm_gated_f16) {
    // The gate row is read in the same dtype as the activation and applied to
    // the f16 row, so the whole path stays f16-resident.
    auto [x_vec, _x] = test::make_random_tensor({2, 32}, -1.0f, 1.0f, 830);
    auto [w_vec, _w] = test::make_random_tensor({32}, -0.2f, 0.2f, 831);
    auto [g_vec, _g] = test::make_random_tensor({2, 32}, -1.0f, 1.0f, 832);
    (void)_x; (void)_w; (void)_g;

    auto x_f16 = test::f32_to_f16(x_vec);
    auto w_f16 = test::f32_to_f16(w_vec);
    auto g_f16 = test::f32_to_f16(g_vec);

    const int64_t shape[] = {2, 32};
    const int64_t sshape[] = {32};
    TensorView x(shape, DataType::f16, x_f16.data());
    TensorView w(sshape, DataType::f16, w_f16.data());
    TensorView g(shape, DataType::f16, g_f16.data());

    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;
    attrs.gate_activation = EpilogueActivateType::Silu;

    const TensorDesc desc_arr[] = {x.desc(), w.desc(), g.desc()};
    auto outs = norm_desc(attrs, desc_arr);
    NNOPS_EXPECT_EQ(static_cast<int>(outs[0].dtype), static_cast<int>(DataType::f16));

    std::vector<nnops::backend::cpu::half> got(static_cast<size_t>(outs[0].numel()));
    auto y = test::make_channel_first(outs[0], got.data());
    const TensorView ins[] = {x, w, g};
    NNOPS_EXPECT_TRUE(norm_run(attrs, y, ins) == Status::ok);

    for (int row = 0; row < 2; ++row) {
        float sum_sq = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float v = simd::s_load(&x_f16[static_cast<size_t>(32 * row + i)]);
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(sum_sq / 32.0f + 1e-5f);
        for (int i = 0; i < 32; ++i) {
            const size_t idx = static_cast<size_t>(32 * row + i);
            const float xv = simd::s_load(&x_f16[idx]);
            const float wv = simd::s_load(&w_f16[static_cast<size_t>(i)]);
            const float gv = simd::s_load(&g_f16[idx]);
            const float want = xv * inv_rms * wv * gated_act(EpilogueActivateType::Silu, gv);
            NNOPS_EXPECT_NEAR(simd::s_load(&got[idx]), want, 5e-3f);
        }
    }
}

NNOPS_TEST(norm_gated_validate_rules) {
    const int64_t shape[] = {2, 4};
    const int64_t sshape[] = {4};
    std::vector<float> buf(8, 1.0f);
    TensorView x(shape, DataType::f32, buf.data());
    TensorView s(sshape, DataType::f32, buf.data());
    TensorView g(shape, DataType::f32, buf.data());
    const TensorDesc out_desc[] = {x.desc()};
    const auto outs = std::span<const TensorDesc>(out_desc, 1);

    auto make = [](NormType type, EpilogueActivateType act, int64_t axis = -1) {
        NormAttributes attrs;
        attrs.type = type;
        attrs.gate_activation = act;
        attrs.axis = axis;
        return attrs;
    };

    // RMSNorm is the one gated form.
    {
        const TensorDesc ins[] = {x.desc(), s.desc(), g.desc()};
        NNOPS_EXPECT_TRUE(norm_validate(make(NormType::RMSNorm, EpilogueActivateType::Silu),
                          std::span<const TensorDesc>(ins, 3), outs) ==
                          Status::ok);
        // Without the gate the third slot would be read as nothing at all.
        NNOPS_EXPECT_TRUE(norm_validate(make(NormType::RMSNorm, EpilogueActivateType::Silu),
                          std::span<const TensorDesc>(ins, 2), outs) ==
                          Status::invalid_argument);
        // Only the contiguous tail has a per-element gate row.
        NNOPS_EXPECT_TRUE(norm_validate(make(NormType::RMSNorm, EpilogueActivateType::Silu, 0), std::span<const TensorDesc>(ins, 3), outs) ==
                          Status::unsupported);
        // A gate element per X element is what the row kernel reads.
        const int64_t narrow[] = {2, 2};
        TensorView g_narrow(narrow, DataType::f32, buf.data());
        const TensorDesc bad[] = {x.desc(), s.desc(), g_narrow.desc()};
        NNOPS_EXPECT_TRUE(norm_validate(make(NormType::RMSNorm, EpilogueActivateType::Silu),
                          std::span<const TensorDesc>(bad, 3), outs) ==
                          Status::invalid_argument);
        // The gated form has no quantized route.
        TensorView x_q(shape, DataType::s8, buf.data());
        const TensorDesc q[] = {x_q.desc(), s.desc(), g.desc()};
        NNOPS_EXPECT_TRUE(norm_validate(make(NormType::RMSNorm, EpilogueActivateType::Silu),
                          std::span<const TensorDesc>(q, 3), outs) ==
                          Status::unsupported);
        // LeakyRelu is not in the row kernel's set.
        NNOPS_EXPECT_TRUE(norm_validate(make(NormType::RMSNorm, EpilogueActivateType::LeakyRelu), std::span<const TensorDesc>(ins, 3), outs) ==
                          Status::unsupported);
    }

    // The other types have no gated consumer.
    {
        const TensorDesc ln[] = {x.desc(), s.desc(), g.desc()};
        NNOPS_EXPECT_TRUE(norm_validate(make(NormType::LayerNorm, EpilogueActivateType::Silu), std::span<const TensorDesc>(ln, 3), outs) ==
                          Status::unsupported);
        const TensorDesc l2[] = {x.desc(), g.desc()};
        NNOPS_EXPECT_TRUE(norm_validate(make(NormType::L2Norm, EpilogueActivateType::Silu), std::span<const TensorDesc>(l2, 2), outs) ==
                          Status::unsupported);
    }
}

// ============================================================
// L2Norm
// ============================================================

NNOPS_TEST(norm_l2norm_simple_last_axis) {
    const int64_t shape[] = {2};

    float x_data[] = {3.0f, 4.0f};

    TensorView x(shape, DataType::f32, x_data);

    NormAttributes attrs;
    attrs.type = NormType::L2Norm;

    auto dx = x.desc();
    const TensorDesc desc_arr[] = {dx};
    auto descs = norm_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(1));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].layout, TensorLayout::Dense);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {x};
    norm_run(attrs, y, ins);

    // norm = sqrt(9 + 16 + eps) ≈ 5
    float norm_val = std::sqrt(25.0f + 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[0], 3.0f / norm_val, 1e-3f);
    NNOPS_EXPECT_NEAR(out_buf[1], 4.0f / norm_val, 1e-3f);
}

NNOPS_TEST(norm_l2norm_2d_axis_1) {
    const int64_t shape[] = {2, 2};

    float x_data[] = {3.0f, 4.0f, 0.0f, 5.0f};

    TensorView x(shape, DataType::f32, x_data);

    NormAttributes attrs;
    attrs.type = NormType::L2Norm;
    attrs.axis = 1;

    auto dx = x.desc();
    const TensorDesc desc_arr[] = {dx};
    auto descs = norm_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(2));

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {x};
    norm_run(attrs, y, ins);

    float n0 = std::sqrt(25.0f + 1e-5f);
    float n1 = std::sqrt(25.0f + 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[0], 3.0f / n0, 1e-3f);
    NNOPS_EXPECT_NEAR(out_buf[1], 4.0f / n0, 1e-3f);
    NNOPS_EXPECT_NEAR(out_buf[2], 0.0f / n1, 1e-3f);
    NNOPS_EXPECT_NEAR(out_buf[3], 5.0f / n1, 1e-3f);
}

NNOPS_TEST(norm_l2norm_random) {
    auto [in_vec, input] = test::make_random_tensor({4, 8}, -1.0f, 1.0f);

    NormAttributes attrs;
    attrs.type = NormType::L2Norm;

    auto dx = input.desc();
    const TensorDesc desc_arr[] = {dx};
    auto descs = norm_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(4));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(8));

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {input};
    norm_run(attrs, y, ins);

    // A normalized row has sum of squares ≈ 1
    for (int r = 0; r < 4; ++r) {
        float sum_sq = 0.0f;
        for (int c = 0; c < 8; ++c) {
            sum_sq += out_buf[r * 8 + c] * out_buf[r * 8 + c];
        }
        NNOPS_EXPECT_NEAR(sum_sq, 1.0f, 0.1f);
    }
}

NNOPS_TEST(norm_l2norm_add_to) {
    const int64_t shape[] = {2};

    float x_data[] = {3.0f, 4.0f};

    TensorView x(shape, DataType::f32, x_data);

    NormAttributes attrs;
    attrs.type = NormType::L2Norm;
    attrs.add_to = true;

    auto dx = x.desc();
    const TensorDesc desc_arr[] = {dx};
    auto descs = norm_desc(attrs, desc_arr);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 10.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {x};
    norm_run(attrs, y, ins);

    float norm_val = std::sqrt(25.0f + 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[0], 10.0f + 3.0f / norm_val, 1e-3f);
    NNOPS_EXPECT_NEAR(out_buf[1], 10.0f + 4.0f / norm_val, 1e-3f);
}

NNOPS_TEST(norm_l2norm_random_f16) {
    auto [x_f32_vec, _] = test::make_random_tensor({3, 6}, -1.0f, 1.0f, 700);
    auto x_f16 = test::f32_to_f16(x_f32_vec);

    const int64_t x_shape[] = {3, 6};
    TensorView x(x_shape, DataType::f16, x_f16.data());

    NormAttributes attrs;
    attrs.type = NormType::L2Norm;

    auto dx = x.desc();
    const TensorDesc desc_arr[] = {dx};
    auto descs = norm_desc(attrs, desc_arr);

    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);

    std::vector<nnops::backend::cpu::half> out_buf(static_cast<size_t>(descs[0].numel()));
    auto y = test::make_channel_first(descs[0], out_buf.data());

    const TensorView ins[] = {x};
    norm_run(attrs, y, ins);

    for (size_t i = 0; i < out_buf.size(); ++i) {
        float v = simd::s_load(&out_buf[i]);
        NNOPS_EXPECT_TRUE(std::isfinite(v));
    }
}

NNOPS_TEST(norm_residual_pre_add) {
    // `y = norm(x + r)` — the transformer block's residual + norm in one pass.
    // The expectation is written out by hand from x + r, so a pass that
    // normalized x alone (or added the residual after) cannot match it.
    const int64_t shape[]  = {2, 4};
    const int64_t sshape[] = {4};

    const float x_data[] = { 1.0f, -2.0f,  3.0f,   0.5f,
                             0.0f,  1.0f, -1.0f,   2.0f};
    const float r_data[] = { 0.5f,  0.5f, -1.0f,   1.5f,
                             1.0f, -1.0f,  0.0f,   0.5f};
    const float s_data[] = { 1.0f,  2.0f,  0.5f,   1.0f};
    const float b_data[] = { 0.1f, -0.2f,  0.3f,   0.0f};
    constexpr float kEps = 1e-5f;

    TensorView x(shape, DataType::f32, const_cast<float*>(x_data));
    TensorView r(shape, DataType::f32, const_cast<float*>(r_data));
    TensorView s(sshape, DataType::f32, const_cast<float*>(s_data));
    TensorView b(sshape, DataType::f32, const_cast<float*>(b_data));
    TensorView no_bias;

    // ---- LayerNorm(x + r), with bias ----
    {
        NormAttributes attrs;
        attrs.type = NormType::LayerNorm;
        attrs.add_residual = true;

        const TensorDesc desc_arr[] = {x.desc(), s.desc(), b.desc(), r.desc()};
        auto descs = norm_desc(attrs, desc_arr);
        std::vector<float> got(static_cast<size_t>(descs[0].numel()), 0.0f);
        auto y = test::make_channel_first(descs[0], got.data());

        const TensorView ins[] = {x, s, b, r};
        NNOPS_EXPECT_TRUE(norm_run(attrs, y, ins) == Status::ok);

        for (int row = 0; row < 2; ++row) {
            float sum = x_data[4 * row + 0] + r_data[4 * row + 0] +
                        x_data[4 * row + 1] + r_data[4 * row + 1] +
                        x_data[4 * row + 2] + r_data[4 * row + 2] +
                        x_data[4 * row + 3] + r_data[4 * row + 3];
            const float mean = sum / 4.0f;
            float var = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const float d = (x_data[4 * row + i] + r_data[4 * row + i]) - mean;
                var += d * d;
            }
            var /= 4.0f;
            const float inv = 1.0f / std::sqrt(var + kEps);
            for (int i = 0; i < 4; ++i) {
                const float v = (x_data[4 * row + i] + r_data[4 * row + i] - mean) * inv;
                const float want = v * s_data[i] + b_data[i];
                NNOPS_EXPECT_NEAR(got[static_cast<size_t>(4 * row + i)], want, 1e-4f);
            }
        }
    }

    // ---- RMSNorm(x + r): third input, no bias slot ----
    {
        NormAttributes attrs;
        attrs.type = NormType::RMSNorm;
        attrs.add_residual = true;

        const TensorDesc desc_arr[] = {x.desc(), s.desc(), r.desc()};
        auto descs = norm_desc(attrs, desc_arr);
        std::vector<float> got(static_cast<size_t>(descs[0].numel()), 0.0f);
        auto y = test::make_channel_first(descs[0], got.data());

        const TensorView ins[] = {x, s, r};
        NNOPS_EXPECT_TRUE(norm_run(attrs, y, ins) == Status::ok);

        for (int row = 0; row < 2; ++row) {
            float sum_sq = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const float v = x_data[4 * row + i] + r_data[4 * row + i];
                sum_sq += v * v;
            }
            const float inv = 1.0f / std::sqrt(sum_sq / 4.0f + kEps);
            for (int i = 0; i < 4; ++i) {
                const float v = x_data[4 * row + i] + r_data[4 * row + i];
                NNOPS_EXPECT_NEAR(got[static_cast<size_t>(4 * row + i)], v * inv * s_data[i],
                                  1e-4f);
            }
        }
    }

    // ---- L2Norm(x + r): second input ----
    {
        NormAttributes attrs;
        attrs.type = NormType::L2Norm;
        attrs.add_residual = true;

        const TensorDesc desc_arr[] = {x.desc(), r.desc()};
        auto descs = norm_desc(attrs, desc_arr);
        std::vector<float> got(static_cast<size_t>(descs[0].numel()), 0.0f);
        auto y = test::make_channel_first(descs[0], got.data());

        const TensorView ins[] = {x, r};
        NNOPS_EXPECT_TRUE(norm_run(attrs, y, ins) == Status::ok);

        for (int row = 0; row < 2; ++row) {
            float sum_sq = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const float v = x_data[4 * row + i] + r_data[4 * row + i];
                sum_sq += v * v;
            }
            const float inv = 1.0f / std::sqrt(sum_sq + kEps);
            for (int i = 0; i < 4; ++i) {
                const float v = x_data[4 * row + i] + r_data[4 * row + i];
                NNOPS_EXPECT_NEAR(got[static_cast<size_t>(4 * row + i)], v * inv, 1e-4f);
            }
        }
    }

    // The fused form is the contiguous tail only.
    {
        NormAttributes attrs;
        attrs.type = NormType::LayerNorm;
        attrs.axis = 0;
        attrs.add_residual = true;

        const TensorDesc desc_arr[] = {x.desc(), s.desc(), b.desc(), r.desc()};
        auto descs = norm_desc(attrs, desc_arr);
        std::vector<float> got(static_cast<size_t>(descs[0].numel()), 0.0f);
        auto y = test::make_channel_first(descs[0], got.data());
        const TensorView ins[] = {x, s, b, r};
        NNOPS_EXPECT_TRUE(norm_run(attrs, y, ins) == Status::unsupported);
    }
}

// ============================================================
// Quantized input (s8/u8) — LayerNorm / RMSNorm / L2Norm
// ============================================================

namespace nnops::backend::cpu::reference {
void norm_ref(const NormAttributes& attrs,
              TensorView& output,
              std::span<const TensorView> inputs,
              const ComputeContext& ctx);
}

namespace {

// Fixed-size thread pool exposing a CpuBackend; items are claimed via an atomic counter.
using nnops::test::SimplePool;

// ---- quant-param builders (test_matmul_int8 pattern) ----

QuantParams per_tensor(float scale, int32_t zp) {
    QuantParams qp;
    qp.granularity = QuantGranularity::PerTensor;
    qp.scale = scale;
    qp.zero_point = zp;
    return qp;
}

QuantParams per_token(const float* scale, const int32_t* zp, int64_t n) {
    QuantParams qp;
    qp.granularity = QuantGranularity::PerToken;
    qp.scale_data = scale;
    qp.zero_point_data = zp;
    qp.num_scales = n;
    return qp;
}

/// Channel-first s8/u8 view over `data` carrying explicit quant params.
TensorView make_q(std::span<const int64_t> shape, DataType dt, void* data,
                  const QuantParams& qp, TensorLayout layout = TensorLayout::Dense) {
    return TensorView(shape, dt, data, layout, qp);
}

/// Row `row`'s (scale, zero_point); a missing zero_point buffer reads as 0.
void row_qparam(const QuantParams& qp, int64_t row, float& scale, int32_t& zp) {
    if (qp.scale_data != nullptr) {
        scale = qp.scale_data[row];
        zp = (qp.zero_point_data != nullptr) ? qp.zero_point_data[row] : 0;
    } else {
        scale = qp.scale;
        zp = qp.zero_point;
    }
}

/// x = (q - zero_point) * scale.
float dequant_one(int64_t q, float scale, int32_t zp) {
    return (static_cast<float>(q) - static_cast<float>(zp)) * scale;
}

int32_t qmin_for(DataType dt) { return dt == DataType::u8 ? 0 : -128; }
int32_t qmax_for(DataType dt) { return dt == DataType::u8 ? 255 : 127; }

/// Round to nearest as the arch quant kernel does, then clamp to the target dtype's range.
int32_t requant_one(float v, float scale, int32_t zp, DataType dt) {
    const int32_t q = static_cast<int32_t>(std::nearbyintf(v / scale)) + zp;
    return std::min(std::max(q, qmin_for(dt)), qmax_for(dt));
}

/// Element `idx` as a signed integer (both dtypes store one byte per element).
int64_t raw_at(const uint8_t* bytes, int64_t idx, DataType dt) {
    if (dt == DataType::u8) { return static_cast<int64_t>(bytes[idx]); }
    return static_cast<int64_t>(reinterpret_cast<const int8_t*>(bytes)[idx]);
}

/// Quantize a contiguous f32 [rows, n] buffer with `qp`'s row params.
std::vector<uint8_t> quantize_rows(const float* src, int64_t rows, int64_t n,
                                   const QuantParams& qp, DataType dt) {
    std::vector<uint8_t> out(static_cast<size_t>(rows * n));
    for (int64_t r = 0; r < rows; ++r) {
        float s; int32_t z;
        row_qparam(qp, r, s, z);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t idx = r * n + i;
            out[static_cast<size_t>(idx)] =
                static_cast<uint8_t>(requant_one(src[idx], s, z, dt));
        }
    }
    return out;
}

/// Expect the quantized path to match hand-dequant -> reference norm -> hand-requant.
void expect_quant_norm(const NormAttributes& attrs,
                       const TensorView& x_q,
                       std::span<const TensorView> extra_inputs,
                       const QuantParams& y_qp,
                       int64_t num_rows,
                       float tol,
                       const ComputeContext& ctx = {})
{
    const DataType   x_dt = x_q.data_type();
    const DataType   y_dt = attrs.output_dtype;
    const auto&      x_qp = x_q.quant_params();
    const uint8_t*   x_bytes = x_q.ptr<uint8_t>();
    const int64_t    n = x_q.numel() / num_rows;
    const auto       shape = x_q.shape_span();

    std::vector<float> x_f32(static_cast<size_t>(num_rows * n));
    for (int64_t r = 0; r < num_rows; ++r) {
        float s; int32_t z;
        row_qparam(x_qp, r, s, z);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t idx = r * n + i;
            x_f32[static_cast<size_t>(idx)] = dequant_one(raw_at(x_bytes, idx, x_dt), s, z);
        }
    }

    TensorView x_ref(shape, DataType::f32, x_f32.data(), x_q.layout());
    std::vector<TensorView> ref_ins;
    ref_ins.push_back(x_ref);
    for (const auto& t : extra_inputs) { ref_ins.push_back(t); }

    std::vector<float> want(static_cast<size_t>(num_rows * n));
    TensorView want_view(shape, DataType::f32, want.data(), x_q.layout());
    nnops::backend::cpu::reference::norm_ref(
        attrs, want_view, std::span<const TensorView>(ref_ins), {});

    std::vector<TensorDesc> in_descs;
    in_descs.push_back(x_q.desc());
    for (const auto& t : extra_inputs) { in_descs.push_back(t.desc()); }
    const auto out_desc = norm_desc(attrs, std::span<const TensorDesc>(in_descs));
    NNOPS_EXPECT_EQ(static_cast<int>(out_desc[0].dtype), static_cast<int>(y_dt));

    const size_t numel = static_cast<size_t>(num_rows * n);
    std::vector<float> y_f32(y_dt == DataType::f32 ? numel : 0);
    std::vector<nnops::backend::cpu::half> y_f16(y_dt == DataType::f16 ? numel : 0);
    std::vector<uint8_t> y_bytes(is_quantized_dtype(y_dt) ? numel : 0);
    void* y_data = (y_dt == DataType::f32) ? static_cast<void*>(y_f32.data())
                 : (y_dt == DataType::f16) ? static_cast<void*>(y_f16.data())
                 : static_cast<void*>(y_bytes.data());

    TensorView out = make_q(shape, y_dt, y_data,
                            is_quantized_dtype(y_dt) ? y_qp : QuantParams{},
                            x_q.layout());

    std::vector<TensorView> ins;
    ins.push_back(x_q);
    for (const auto& t : extra_inputs) { ins.push_back(t); }
    norm_run(attrs, out, std::span<const TensorView>(ins), ctx);

    if (y_dt == DataType::f32) {
        for (size_t i = 0; i < numel; ++i) {
            NNOPS_EXPECT_NEAR(y_f32[i], want[i], tol);
        }
    } else if (y_dt == DataType::f16) {
        for (size_t i = 0; i < numel; ++i) {
            NNOPS_EXPECT_NEAR(simd::s_load(&y_f16[i]), want[i], tol);
        }
    } else {
        // Integer output: one LSB of slack for rounding / reassociation.
        for (int64_t r = 0; r < num_rows; ++r) {
            float s; int32_t z;
            row_qparam(y_qp, r, s, z);
            for (int64_t i = 0; i < n; ++i) {
                const int64_t idx = r * n + i;
                const int64_t want_q = requant_one(want[static_cast<size_t>(idx)], s, z, y_dt);
                NNOPS_EXPECT_TRUE(std::abs(raw_at(y_bytes.data(), idx, y_dt) - want_q) <= 1);
            }
        }
    }
}

/// Sweep {PerTensor, PerToken} input params x {f32, f16, s8} output for one norm
/// type; integer output reuses the input's granularity, so both param paths hit.
void sweep_quant_norm(NormType type, bool with_bias, const ComputeContext& ctx = {})
{
    constexpr int64_t kRows = 4;
    constexpr int64_t kDim  = 12;

    auto [x_data, _x] = test::make_random_tensor({kRows, kDim}, -1.0f, 1.0f, 900);
    auto [s_data, s_view] = test::make_random_tensor({kDim}, 0.25f, 2.0f, 901);
    auto [b_data, b_view] = test::make_random_tensor({kDim}, -0.5f, 0.5f, 902);
    (void)_x; (void)s_data; (void)b_data;

    // PerTensor 1/127 maps the [-1, 1] input onto the full s8 range. PerToken
    // scales vary per row and carry non-zero zero points, so the row mapping is
    // observable.
    const QuantParams x_qp_pt = per_tensor(1.0f / 127.0f, 0);
    const float row_scale[] = {0.0079f, 0.0081f, 0.0077f, 0.0083f};
    const int32_t row_zp[]  = {0, -3, 5, -8};
    const QuantParams x_qp_pr = per_token(row_scale, row_zp, kRows);

    const QuantParams y_qp_pt = per_tensor(1.0f / 64.0f, 0);
    const float out_scale[] = {1.0f / 64.0f, 1.0f / 60.0f, 1.0f / 68.0f, 1.0f / 62.0f};
    const int32_t out_zp[]  = {0, 0, 0, 0};
    const QuantParams y_qp_pr = per_token(out_scale, out_zp, kRows);

    const int64_t shape[] = {kRows, kDim};

    for (int g = 0; g < 2; ++g) {
        const bool per_row = (g == 1);
        const QuantParams& x_qp = per_row ? x_qp_pr : x_qp_pt;
        const QuantParams& y_qp = per_row ? y_qp_pr : y_qp_pt;

        std::vector<uint8_t> x_bytes =
            quantize_rows(x_data.data(), kRows, kDim, x_qp, DataType::s8);
        TensorView x_q = make_q(shape, DataType::s8, x_bytes.data(), x_qp);

        std::vector<TensorView> extras;
        if (type != NormType::L2Norm) {
            extras.push_back(s_view);
            if (with_bias) { extras.push_back(b_view); }
        }

        for (DataType y_dt : {DataType::f32, DataType::f16, DataType::s8}) {
            NormAttributes attrs;
            attrs.type = type;
            attrs.axis = -1;
            attrs.output_dtype = y_dt;
            const float tol = (y_dt == DataType::f16) ? 1e-2f : 1e-3f;
            expect_quant_norm(attrs, x_q, std::span<const TensorView>(extras), y_qp,
                              kRows, tol, ctx);
        }
    }
}

}  // anonymous namespace

NNOPS_TEST(norm_quant_layernorm_all_combos) {
    sweep_quant_norm(NormType::LayerNorm, /*with_bias=*/true);
}

NNOPS_TEST(norm_quant_rmsnorm_all_combos) {
    sweep_quant_norm(NormType::RMSNorm, /*with_bias=*/false);
}

NNOPS_TEST(norm_quant_l2norm_all_combos) {
    sweep_quant_norm(NormType::L2Norm, /*with_bias=*/false);
}

NNOPS_TEST(norm_quant_threaded_matches_serial) {
    // The per-row staging buffer comes from the memory pool, so the parallel
    // path must produce the same values as the serial one.
    SimplePool pool(4);
    ComputeContext ctx;
    ctx.cpu = pool.cpu;
    sweep_quant_norm(NormType::LayerNorm, /*with_bias=*/true, ctx);
}

NNOPS_TEST(norm_quant_3d_per_token_no_zero_point) {
    // 3D [B, S, H]: PerToken row r maps to param r, and a null zero_point
    // buffer means zero_point == 0.
    constexpr int64_t kRows = 6;
    constexpr int64_t kDim  = 8;
    const int64_t shape[] = {2, 3, kDim};

    auto [x_data, _x] = test::make_random_tensor({2, 3, kDim}, -1.0f, 1.0f, 910);
    auto [s_data, s_view] = test::make_random_tensor({kDim}, 0.5f, 1.5f, 911);
    (void)_x; (void)s_data;

    const float row_scale[] = {0.0075f, 0.0078f, 0.0082f, 0.0073f, 0.0080f, 0.0076f};
    const QuantParams x_qp = per_token(row_scale, nullptr, kRows);
    std::vector<uint8_t> x_bytes =
        quantize_rows(x_data.data(), kRows, kDim, x_qp, DataType::s8);
    TensorView x_q = make_q(shape, DataType::s8, x_bytes.data(), x_qp);

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;   // no bias -> the HasBias=false instantiation
    attrs.axis = -1;
    const TensorView extras[] = {s_view};

    expect_quant_norm(attrs, x_q, std::span<const TensorView>(extras, 1),
                      QuantParams{}, kRows, 1e-3f);
}

NNOPS_TEST(norm_quant_u8_input) {
    // u8 with a non-zero zero_point: the dequantize/reference mapping flips to
    // the unsigned convention.
    constexpr int64_t kRows = 3;
    constexpr int64_t kDim  = 10;
    const int64_t shape[] = {kRows, kDim};

    auto [x_data, _x] = test::make_random_tensor({kRows, kDim}, -0.5f, 1.5f, 920);
    (void)_x;

    const QuantParams x_qp = per_tensor(2.0f / 255.0f, 128);
    std::vector<uint8_t> x_bytes =
        quantize_rows(x_data.data(), kRows, kDim, x_qp, DataType::u8);
    TensorView x_q = make_q(shape, DataType::u8, x_bytes.data(), x_qp);

    NormAttributes attrs;
    attrs.type = NormType::L2Norm;
    attrs.axis = -1;

    expect_quant_norm(attrs, x_q, std::span<const TensorView>(), QuantParams{},
                      kRows, 1e-3f);
}

NNOPS_TEST(norm_quant_one_plus_weight) {
    // The quantized route funnels into the same f32 row kernel, so the
    // 1-centered weight has to survive dequantize -> normalize -> write back.
    constexpr int64_t kRows = 4;
    constexpr int64_t kDim  = 12;
    const int64_t shape[] = {kRows, kDim};

    auto [x_data, _x] = test::make_random_tensor({kRows, kDim}, -1.0f, 1.0f, 930);
    auto [w_data, w_view] = test::make_random_tensor({kDim}, -0.3f, 0.3f, 931);
    (void)_x; (void)w_data;

    const QuantParams x_qp = per_tensor(1.0f / 127.0f, 0);
    std::vector<uint8_t> x_bytes =
        quantize_rows(x_data.data(), kRows, kDim, x_qp, DataType::s8);
    TensorView x_q = make_q(shape, DataType::s8, x_bytes.data(), x_qp);

    for (NormType type : {NormType::LayerNorm, NormType::RMSNorm}) {
        NormAttributes attrs;
        attrs.type = type;
        attrs.axis = -1;
        attrs.one_plus_weight = true;
        attrs.output_dtype = DataType::f32;
        const TensorView extras[] = {w_view};
        expect_quant_norm(attrs, x_q, std::span<const TensorView>(extras, 1),
                          QuantParams{}, kRows, 1e-3f);
    }
}

NNOPS_TEST(norm_quant_output_desc_follows_output_dtype) {
    // A quantized X makes the output follow attrs.output_dtype; a float X still
    // follows X.
    const int64_t shape[] = {2, 4};
    uint8_t x_bytes[8] = {};
    const int64_t s_shape[] = {4};
    float s_data[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    TensorView s(s_shape, DataType::f32, s_data);

    const QuantParams x_qp = per_tensor(0.01f, 0);
    TensorView x_q = make_q(shape, DataType::s8, x_bytes, x_qp);

    const TensorDesc in_descs[] = {x_q.desc(), s.desc()};

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;
    NNOPS_EXPECT_EQ(static_cast<int>(norm_desc(attrs, in_descs)[0].dtype),
                    static_cast<int>(DataType::f32));  // default

    attrs.output_dtype = DataType::s8;
    NNOPS_EXPECT_EQ(static_cast<int>(norm_desc(attrs, in_descs)[0].dtype),
                    static_cast<int>(DataType::s8));

    attrs.output_dtype = DataType::f16;
    NNOPS_EXPECT_EQ(static_cast<int>(norm_desc(attrs, in_descs)[0].dtype),
                    static_cast<int>(DataType::f16));

    // Float X is unaffected by output_dtype.
    float x_f32[8] = {};
    TensorView x_float(shape, DataType::f32, x_f32);
    const TensorDesc f_descs[] = {x_float.desc(), s.desc()};
    NNOPS_EXPECT_EQ(static_cast<int>(norm_desc(attrs, f_descs)[0].dtype),
                    static_cast<int>(DataType::f32));
}

// ============================================================
// Default-attributes checks
// ============================================================

NNOPS_TEST(norm_default_attrs) {
    NormAttributes attrs;
    NNOPS_EXPECT_EQ(static_cast<int>(attrs.type), static_cast<int>(NormType::LayerNorm));
    NNOPS_EXPECT_EQ(attrs.axis, int64_t(-1));
    NNOPS_EXPECT_EQ(attrs.num_groups, int64_t(1));
    NNOPS_EXPECT_NEAR(attrs.epsilon, 1e-5f, 1e-9f);
    NNOPS_EXPECT_EQ(attrs.spatial, true);
    NNOPS_EXPECT_EQ(attrs.add_to, false);
    NNOPS_EXPECT_EQ(static_cast<int>(attrs.output_dtype), static_cast<int>(DataType::f32));
}

// ============================================================
// Adaptive normalization — AdaLN / AdaLN-Zero / FiLM
// ============================================================

namespace {

/// Run the operator and the f32 reference on the same call and compare.
void expect_norm_matches_reference(const NormAttributes& attrs,
                                   std::span<const TensorView> ins,
                                   std::span<const TensorDesc> descs,
                                   float tol = 2e-4f)
{
    auto outs = norm_desc(attrs, descs);

    std::vector<float> got(static_cast<size_t>(outs[0].numel()));
    auto out = test::make_channel_first(outs[0], got.data());

    std::vector<float> want(static_cast<size_t>(outs[0].numel()));
    auto ref_out = test::make_channel_first(outs[0], want.data());
    {
        ComputeContext ctx;
        backend::cpu::reference::norm_ref(attrs, ref_out, ins, ctx);
    }

    TensorView outs_v[] = {out};
    NNOPS_EXPECT_TRUE(norm_run(attrs, outs_v, ins) == Status::ok);
    for (size_t i = 0; i < got.size(); ++i) {
        NNOPS_EXPECT_NEAR(got[i], want[i], tol);
    }
}

} // anonymous namespace

NNOPS_TEST(norm_layernorm_adaln_per_sample) {
    // DiT's AdaLN: no learned affine, one (scale, shift) per sample broadcast
    // over the token axis.
    auto [x_buf, x] = test::make_random_tensor({2, 3, 4}, -1.0f, 1.0f, 900);
    auto [ms_buf, ms] = test::make_random_tensor({2, 1, 4}, -0.5f, 0.5f, 901);
    auto [mt_buf, mt] = test::make_random_tensor({2, 1, 4}, -0.5f, 0.5f, 902);

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;
    attrs.modulate = true;

    TensorView empty;
    const TensorView ins[] = {x, empty, ms, mt};
    const TensorDesc descs[] = {x.desc(), empty.desc(), ms.desc(), mt.desc()};

    expect_norm_matches_reference(attrs, ins, descs);
    (void)x_buf; (void)ms_buf; (void)mt_buf;
}

NNOPS_TEST(norm_layernorm_adaln_zero) {
    // AdaLN-Zero: the gate input multiplies the modulated row.
    auto [x_buf, x] = test::make_random_tensor({2, 3, 4}, -1.0f, 1.0f, 910);
    auto [ms_buf, ms] = test::make_random_tensor({2, 1, 4}, -0.5f, 0.5f, 911);
    auto [mt_buf, mt] = test::make_random_tensor({2, 1, 4}, -0.5f, 0.5f, 912);
    auto [g_buf, g] = test::make_random_tensor({2, 3, 4}, -0.5f, 0.5f, 913);

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;
    attrs.modulate = true;
    attrs.modulation_gate = true;

    TensorView empty;
    const TensorView ins[] = {x, empty, ms, mt, g};
    const TensorDesc descs[] = {x.desc(), empty.desc(), ms.desc(), mt.desc(), g.desc()};

    expect_norm_matches_reference(attrs, ins, descs);
    (void)x_buf; (void)ms_buf; (void)mt_buf; (void)g_buf;
}

NNOPS_TEST(norm_layernorm_adaln_with_affine) {
    // AdaLN on a LayerNorm that still carries its learned affine.
    auto [x_buf, x] = test::make_random_tensor({2, 3, 4}, -1.0f, 1.0f, 920);
    auto [s_buf, s] = test::make_random_tensor({4}, 0.5f, 1.5f, 921);
    auto [b_buf, b] = test::make_random_tensor({4}, -0.2f, 0.2f, 922);
    auto [ms_buf, ms] = test::make_random_tensor({4}, -0.5f, 0.5f, 923);
    auto [mt_buf, mt] = test::make_random_tensor({4}, -0.5f, 0.5f, 924);

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;
    attrs.modulate = true;

    const TensorView ins[] = {x, s, b, ms, mt};
    const TensorDesc descs[] = {x.desc(), s.desc(), b.desc(), ms.desc(), mt.desc()};

    expect_norm_matches_reference(attrs, ins, descs);
    (void)x_buf; (void)s_buf; (void)b_buf; (void)ms_buf; (void)mt_buf;
}

NNOPS_TEST(norm_layernorm_adaln_plain_scale) {
    // modulation_scale_offset = 0: `scale * norm(x) + shift`, no `(1 + scale)`.
    auto [x_buf, x] = test::make_random_tensor({3, 5}, -1.0f, 1.0f, 930);
    auto [ms_buf, ms] = test::make_random_tensor({3, 5}, -0.5f, 0.5f, 931);
    auto [mt_buf, mt] = test::make_random_tensor({3, 5}, -0.5f, 0.5f, 932);

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;
    attrs.modulate = true;
    attrs.modulation_scale_offset = 0.0f;

    TensorView empty;
    const TensorView ins[] = {x, empty, ms, mt};
    const TensorDesc descs[] = {x.desc(), empty.desc(), ms.desc(), mt.desc()};

    expect_norm_matches_reference(attrs, ins, descs);
    (void)x_buf; (void)ms_buf; (void)mt_buf;
}

NNOPS_TEST(norm_rmsnorm_ada_per_token) {
    // adaRMSNorm: per-token conditioning, learned scale still present.
    auto [x_buf, x] = test::make_random_tensor({2, 3, 4}, -1.0f, 1.0f, 940);
    auto [s_buf, s] = test::make_random_tensor({4}, 0.5f, 1.5f, 941);
    auto [ms_buf, ms] = test::make_random_tensor({2, 3, 4}, -0.5f, 0.5f, 942);
    auto [mt_buf, mt] = test::make_random_tensor({2, 3, 4}, -0.5f, 0.5f, 943);
    auto [g_buf, g] = test::make_random_tensor({2, 3, 4}, -0.5f, 0.5f, 944);

    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;
    attrs.modulate = true;
    attrs.modulation_gate = true;

    const TensorView ins[] = {x, s, ms, mt, g};
    const TensorDesc descs[] = {x.desc(), s.desc(), ms.desc(), mt.desc(), g.desc()};

    expect_norm_matches_reference(attrs, ins, descs);
    (void)x_buf; (void)s_buf; (void)ms_buf; (void)mt_buf; (void)g_buf;
}

NNOPS_TEST(norm_l2norm_modulation) {
    auto [x_buf, x] = test::make_random_tensor({2, 4}, -1.0f, 1.0f, 950);
    auto [ms_buf, ms] = test::make_random_tensor({2, 4}, -0.5f, 0.5f, 951);
    auto [mt_buf, mt] = test::make_random_tensor({2, 4}, -0.5f, 0.5f, 952);

    NormAttributes attrs;
    attrs.type = NormType::L2Norm;
    attrs.modulate = true;

    const TensorView ins[] = {x, ms, mt};
    const TensorDesc descs[] = {x.desc(), ms.desc(), mt.desc()};

    expect_norm_matches_reference(attrs, ins, descs);
    (void)x_buf; (void)ms_buf; (void)mt_buf;
}

NNOPS_TEST(norm_groupnorm_film_per_channel) {
    // Diffusion Policy's FiLM: GroupNorm followed by a per-channel scale/shift.
    const int64_t N = 2, C = 8, H = 2, W = 3;
    auto [x_vec, x_dense] = test::make_random_tensor({N, C, H, W}, -1.0f, 1.0f, 960);
    auto [s_buf, s] = test::make_random_tensor({C}, 0.5f, 1.5f, 961);
    auto [b_buf, b] = test::make_random_tensor({C}, -0.2f, 0.2f, 962);
    auto [ms_buf, ms] = test::make_random_tensor({C}, -0.5f, 0.5f, 963);
    auto [mt_buf, mt] = test::make_random_tensor({C}, -0.5f, 0.5f, 964);

    NormAttributes attrs;
    attrs.type = NormType::GroupNorm;
    attrs.num_groups = 2;
    attrs.modulate = true;

    // Reference reads the dense [N, C, H, W] copy.
    const TensorView ref_ins[] = {x_dense, s, b, ms, mt};
    const TensorDesc ref_descs[] = {x_dense.desc(), s.desc(), b.desc(), ms.desc(), mt.desc()};
    auto outs = norm_desc(attrs, ref_descs);

    std::vector<float> want(static_cast<size_t>(outs[0].numel()));
    auto ref_out = test::make_channel_first(outs[0], want.data());
    {
        ComputeContext ctx;
        backend::cpu::reference::norm_ref(attrs, ref_out, ref_ins, ctx);
    }

    // The operator reads NHWC.
    std::vector<float> cl_buf = test::to_channel_last(
        std::span<const float>(x_vec.data(), x_vec.size()), N, C, H * W);
    const int64_t shp[] = {N, H, W, C};
    TensorView x_cl(shp, DataType::f32, cl_buf.data(), TensorLayout::NHWC);

    const TensorDesc op_descs[] = {x_cl.desc(), s.desc(), b.desc(), ms.desc(), mt.desc()};
    auto op_outs = norm_desc(attrs, op_descs);
    NNOPS_EXPECT_EQ(op_outs[0].layout, TensorLayout::NHWC);

    std::vector<float> got(static_cast<size_t>(op_outs[0].numel()));
    TensorView out_cl(std::span<const int64_t>(op_outs[0].dims.data(),
                                               static_cast<size_t>(op_outs[0].rank)),
                      DataType::f32, got.data(), TensorLayout::NHWC);

    const TensorView ins[] = {x_cl, s, b, ms, mt};
    TensorView outs_v[] = {out_cl};
    NNOPS_EXPECT_TRUE(norm_run(attrs, outs_v, ins) == Status::ok);

    std::vector<float> got_dense = test::to_channel_first(
        std::span<const float>(got.data(), got.size()), N, C, H * W);
    for (size_t i = 0; i < got_dense.size(); ++i) {
        NNOPS_EXPECT_NEAR(got_dense[i], want[i], 2e-4f);
    }
    (void)s_buf; (void)b_buf; (void)ms_buf; (void)mt_buf;
}

NNOPS_TEST(norm_groupnorm_film_per_sample) {
    // FiLM with a per-sample conditioning table [N, C].
    const int64_t N = 2, C = 4, H = 2, W = 2;
    auto [x_vec, x_dense] = test::make_random_tensor({N, C, H, W}, -1.0f, 1.0f, 970);
    auto [s_buf, s] = test::make_random_tensor({C}, 0.5f, 1.5f, 971);
    auto [ms_buf, ms] = test::make_random_tensor({N, C}, -0.5f, 0.5f, 972);
    auto [mt_buf, mt] = test::make_random_tensor({N, C}, -0.5f, 0.5f, 973);

    NormAttributes attrs;
    attrs.type = NormType::GroupNorm;
    attrs.num_groups = 1;
    attrs.modulate = true;

    const TensorView ref_ins[] = {x_dense, s, ms, mt};
    const TensorDesc ref_descs[] = {x_dense.desc(), s.desc(), ms.desc(), mt.desc()};
    auto outs = norm_desc(attrs, ref_descs);

    std::vector<float> want(static_cast<size_t>(outs[0].numel()));
    auto ref_out = test::make_channel_first(outs[0], want.data());
    {
        ComputeContext ctx;
        backend::cpu::reference::norm_ref(attrs, ref_out, ref_ins, ctx);
    }

    std::vector<float> cl_buf = test::to_channel_last(
        std::span<const float>(x_vec.data(), x_vec.size()), N, C, H * W);
    const int64_t shp[] = {N, H, W, C};
    TensorView x_cl(shp, DataType::f32, cl_buf.data(), TensorLayout::NHWC);

    const TensorDesc op_descs[] = {x_cl.desc(), s.desc(), ms.desc(), mt.desc()};
    auto op_outs = norm_desc(attrs, op_descs);
    NNOPS_EXPECT_EQ(op_outs[0].layout, TensorLayout::NHWC);

    std::vector<float> got(static_cast<size_t>(op_outs[0].numel()));
    TensorView out_cl(std::span<const int64_t>(op_outs[0].dims.data(),
                                               static_cast<size_t>(op_outs[0].rank)),
                      DataType::f32, got.data(), TensorLayout::NHWC);

    const TensorView ins[] = {x_cl, s, ms, mt};
    TensorView outs_v[] = {out_cl};
    NNOPS_EXPECT_TRUE(norm_run(attrs, outs_v, ins) == Status::ok);

    std::vector<float> got_dense = test::to_channel_first(
        std::span<const float>(got.data(), got.size()), N, C, H * W);
    for (size_t i = 0; i < got_dense.size(); ++i) {
        NNOPS_EXPECT_NEAR(got_dense[i], want[i], 2e-4f);
    }
    (void)s_buf; (void)ms_buf; (void)mt_buf;
}

NNOPS_TEST(norm_layernorm_adaln_f16) {
    // The f16 route runs the same row kernels; compare with the f32 reference
    // computed on the same (rounded) values.
    auto [x_f32, _x] = test::make_random_tensor({2, 3, 8}, -1.0f, 1.0f, 980);
    auto [ms_f32, _ms] = test::make_random_tensor({2, 1, 8}, -0.5f, 0.5f, 981);
    auto [mt_f32, _mt] = test::make_random_tensor({2, 1, 8}, -0.5f, 0.5f, 982);

    auto x_h = test::f32_to_f16(x_f32);
    auto ms_h = test::f32_to_f16(ms_f32);
    auto mt_h = test::f32_to_f16(mt_f32);

    const int64_t xs[] = {2, 3, 8};
    const int64_t ms_shape[] = {2, 1, 8};
    TensorView x(xs, DataType::f16, x_h.data());
    TensorView ms(ms_shape, DataType::f16, ms_h.data());
    TensorView mt(ms_shape, DataType::f16, mt_h.data());

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;
    attrs.modulate = true;

    TensorView empty;
    const TensorView ins[] = {x, empty, ms, mt};
    const TensorDesc descs[] = {x.desc(), empty.desc(), ms.desc(), mt.desc()};

    auto outs = norm_desc(attrs, descs);
    std::vector<nnops::backend::cpu::half> got(static_cast<size_t>(outs[0].numel()));
    TensorView out(std::span<const int64_t>(outs[0].dims.data(),
                                            static_cast<size_t>(outs[0].rank)),
                   DataType::f16, got.data());
    TensorView outs_v[] = {out};
    NNOPS_EXPECT_TRUE(norm_run(attrs, outs_v, ins) == Status::ok);

    // Reference on the values as f16 stored them.
    auto x_back = test::f16_to_f32(x_h);
    auto ms_back = test::f16_to_f32(ms_h);
    auto mt_back = test::f16_to_f32(mt_h);
    TensorView xf(xs, DataType::f32, x_back.data());
    TensorView msf(ms_shape, DataType::f32, ms_back.data());
    TensorView mtf(ms_shape, DataType::f32, mt_back.data());
    const TensorView ref_ins[] = {xf, empty, msf, mtf};
    const TensorDesc ref_descs[] = {xf.desc(), empty.desc(), msf.desc(), mtf.desc()};
    auto ref_outs = norm_desc(attrs, ref_descs);
    std::vector<float> want(static_cast<size_t>(ref_outs[0].numel()));
    auto ref_out = test::make_channel_first(ref_outs[0], want.data());
    {
        ComputeContext ctx;
        backend::cpu::reference::norm_ref(attrs, ref_out, ref_ins, ctx);
    }
    auto got_f32 = test::f16_to_f32(got);
    for (size_t i = 0; i < got_f32.size(); ++i) {
        NNOPS_EXPECT_NEAR(got_f32[i], want[i], 2e-2f);
    }
}

NNOPS_TEST(norm_modulation_rejects) {
    const int64_t shape[] = {2, 4};
    std::vector<float> x_buf(8, 1.0f);
    TensorView x(shape, DataType::f32, x_buf.data());
    TensorView empty;

    auto [m_buf, m] = test::make_random_tensor({2, 4}, -0.5f, 0.5f, 990);
    (void)m_buf;

    const TensorDesc out_desc[] = {x.desc()};
    const auto check = [&](const NormAttributes& attrs, std::span<const TensorDesc> ins) {
        return norm_validate(attrs, ins, std::span<const TensorDesc>(out_desc, 1));
    };

    // BatchNorm has no row to modulate.
    {
        NormAttributes a;
        a.type = NormType::BatchNorm;
        a.modulate = true;
        const TensorDesc ins[] = {x.desc(), x.desc(), x.desc(), x.desc(), x.desc(),
                                  m.desc(), m.desc()};
        NNOPS_EXPECT_TRUE(check(a, std::span<const TensorDesc>(ins, 7)) ==
                          Status::unsupported);
    }
    // RMSNormGated and AdaLN-Zero both want the trailing gate slot.
    {
        NormAttributes a;
        a.type = NormType::RMSNorm;
        a.modulate = true;
        a.gate_activation = EpilogueActivateType::Silu;
        const TensorDesc ins[] = {x.desc(), x.desc(), x.desc(), m.desc(), m.desc()};
        NNOPS_EXPECT_TRUE(check(a, std::span<const TensorDesc>(ins, 5)) ==
                          Status::unsupported);
    }
    // A modulation gate without modulation.
    {
        NormAttributes a;
        a.type = NormType::LayerNorm;
        a.modulation_gate = true;
        const TensorDesc ins[] = {x.desc(), x.desc()};
        NNOPS_EXPECT_TRUE(check(a, std::span<const TensorDesc>(ins, 2)) ==
                          Status::invalid_argument);
    }
    // Width mismatch.
    {
        NormAttributes a;
        a.type = NormType::LayerNorm;
        a.modulate = true;
        auto [bad_buf, bad] = test::make_random_tensor({2, 3}, -0.5f, 0.5f, 991);
        (void)bad_buf;
        const TensorDesc ins[] = {x.desc(), empty.desc(), bad.desc(), bad.desc()};
        NNOPS_EXPECT_TRUE(check(a, std::span<const TensorDesc>(ins, 4)) ==
                          Status::invalid_argument);
    }
    // A non-tail normalized axis has no row-kernel route.
    {
        const int64_t s3[] = {2, 3, 4};
        std::vector<float> buf(24, 1.0f);
        TensorView x3(s3, DataType::f32, buf.data());
        NormAttributes a;
        a.type = NormType::LayerNorm;
        a.axis = 1;
        a.modulate = true;
        std::vector<float> mb(24, 0.5f);
        TensorView mm(s3, DataType::f32, mb.data());
        const TensorDesc ins[] = {x3.desc(), empty.desc(), mm.desc(), mm.desc()};
        NNOPS_EXPECT_TRUE(check(a, std::span<const TensorDesc>(ins, 4)) ==
                          Status::unsupported);
    }
    // CPU only: the descriptor rules admit the call, the compute entry does
    // not (the modulated row kernel is the CPU's).
    {
        NormAttributes a;
        a.type = NormType::LayerNorm;
        a.modulate = true;
        std::vector<float> y_buf(8, 0.0f);
        TensorView y(shape, DataType::f32, y_buf.data());
        const TensorView ins[] = {x, empty, m, m};
        ComputeContext ctx;
        ctx.backend = Backend::CUDA;
        NNOPS_EXPECT_TRUE(norm_run(a, y, ins, ctx) == Status::unsupported);
    }
    // FiLM's AdaLN-Zero gate is per channel like the other two slots.
    {
        const int64_t xg[] = {1, 2, 2, 4};
        std::vector<float> buf(16, 1.0f);
        TensorView x4(xg, DataType::f32, buf.data(), TensorLayout::NHWC);
        const int64_t cs[] = {4};
        std::vector<float> cbuf(4, 1.0f);
        TensorView c(cs, DataType::f32, cbuf.data());
        std::vector<float> badbuf(3, 1.0f);
        const int64_t bads[] = {3};
        TensorView badc(bads, DataType::f32, badbuf.data());

        NormAttributes a;
        a.type = NormType::GroupNorm;
        a.modulate = true;
        a.modulation_gate = true;
        const TensorDesc ins[] = {x4.desc(), c.desc(), c.desc(), c.desc(), badc.desc()};
        const TensorDesc out_g[] = {x4.desc()};
        NNOPS_EXPECT_TRUE(norm_validate(a, std::span<const TensorDesc>(ins, 5),
                                       std::span<const TensorDesc>(out_g, 1)) ==
                          Status::invalid_argument);
    }
}

// ============================================================
// Output epilogue — full chain on every norm type
// ============================================================

namespace {

Epilogue epilogue_clip_only(float lo, float hi)
{
    Epilogue ep;
    ep.min_clip = lo;
    ep.max_clip = hi;
    return ep;
}

Epilogue epilogue_act(EpilogueActivateType type, float alpha = 0.0f, float beta = 1.0f)
{
    Epilogue ep;
    ep.type = type;
    ep.alpha = alpha;
    ep.beta = beta;
    return ep;
}

}  // namespace

NNOPS_TEST(norm_epilogue_row_types_all_stages) {
    auto [x_buf, x] = test::make_random_tensor({3, 16}, -1.5f, 1.5f, 1001);
    auto [w_buf, w] = test::make_random_tensor({16}, 0.5f, 1.5f, 1002);
    auto [b_buf, b] = test::make_random_tensor({16}, -0.3f, 0.3f, 1003);
    (void)x_buf; (void)w_buf; (void)b_buf;

    std::vector<Epilogue> stages;
    stages.push_back(epilogue_clip_only(-0.4f, 0.4f));
    stages.push_back(epilogue_act(EpilogueActivateType::Relu));
    Epilogue relu6 = epilogue_act(EpilogueActivateType::Relu6);
    relu6.min_clip = -0.2f;
    relu6.max_clip = 3.0f;
    stages.push_back(relu6);
    stages.push_back(epilogue_act(EpilogueActivateType::LeakyRelu, 0.2f));
    stages.push_back(epilogue_act(EpilogueActivateType::Silu));
    stages.push_back(epilogue_act(EpilogueActivateType::Gelu));
    stages.push_back(epilogue_act(EpilogueActivateType::GeluExact));
    stages.push_back(epilogue_act(EpilogueActivateType::Sigmoid));
    stages.push_back(epilogue_act(EpilogueActivateType::Tanh));
    stages.push_back(epilogue_act(EpilogueActivateType::HardSwish, 0.0f, 2.0f));
    stages.push_back(epilogue_act(EpilogueActivateType::Elu, 0.5f));

    // The full chain: round trip, clip, activation, then a per-channel
    // quantization table (one entry per normalized position).
    float q_scale[16];
    int32_t q_zero[16];
    for (int i = 0; i < 16; ++i) {
        q_scale[i] = 0.04f + 0.002f * static_cast<float>(i);
        q_zero[i] = i - 8;
    }
    Epilogue full = epilogue_act(EpilogueActivateType::HardSwish, 0.0f, 1.5f);
    full.qdq_scale = 0.05f;
    full.qdq_zero_point = -7;
    full.min_clip = -0.5f;
    full.max_clip = 1.0f;
    full.quant = EpilogueQuantType::Requantize;
    full.quant_scales = q_scale;
    full.quant_zero_points = q_zero;
    full.quant_param_count = 16;
    stages.push_back(full);

    Epilogue deq = epilogue_act(EpilogueActivateType::Relu);
    deq.quant = EpilogueQuantType::Dequantize;
    deq.quant_scales = q_scale;
    deq.quant_zero_points = q_zero;
    deq.quant_param_count = 16;
    stages.push_back(deq);

    for (NormType type : {NormType::LayerNorm, NormType::RMSNorm, NormType::L2Norm}) {
        for (const Epilogue& ep : stages) {
            NormAttributes attrs;
            attrs.type = type;
            attrs.epilogue = ep;
            if (type == NormType::LayerNorm) {
                const TensorView ins[] = {x, w, b};
                const TensorDesc descs[] = {x.desc(), w.desc(), b.desc()};
                expect_norm_matches_reference(attrs, ins, descs, 5e-4f);
            } else if (type == NormType::RMSNorm) {
                // The reference output starts zero, so add_to's old value is
                // zero on both sides; it still exercises the add_to store.
                attrs.add_to = true;
                const TensorView ins[] = {x, w};
                const TensorDesc descs[] = {x.desc(), w.desc()};
                expect_norm_matches_reference(attrs, ins, descs, 5e-4f);
            } else {
                const TensorView ins[] = {x};
                const TensorDesc descs[] = {x.desc()};
                expect_norm_matches_reference(attrs, ins, descs, 5e-4f);
            }
        }
    }
}

NNOPS_TEST(norm_epilogue_groupnorm_and_batchnorm) {
    const int64_t N = 2, C = 8, H = 2, W = 3;
    auto [x_vec, x_dense] = test::make_random_tensor({N, C, H, W}, -1.5f, 1.5f, 1010);
    auto [s_buf, s] = test::make_random_tensor({C}, 0.5f, 1.5f, 1011);
    auto [b_buf, b] = test::make_random_tensor({C}, -0.3f, 0.3f, 1012);
    auto [m_buf, m] = test::make_random_tensor({C}, -0.3f, 0.3f, 1013);
    auto [v_buf, v] = test::make_random_tensor({C}, 0.5f, 1.5f, 1014);
    (void)s_buf; (void)b_buf; (void)m_buf; (void)v_buf;

    float q_scale[C];
    int32_t q_zero[C];
    for (int64_t c = 0; c < C; ++c) {
        q_scale[c] = 0.05f + 0.005f * static_cast<float>(c);
        q_zero[c] = static_cast<int32_t>(c) - 4;
    }
    Epilogue ep = epilogue_act(EpilogueActivateType::LeakyRelu, 0.25f);
    ep.min_clip = -0.6f;
    ep.max_clip = 0.9f;
    ep.qdq_scale = 0.1f;
    ep.qdq_zero_point = 3;
    ep.qdq_min = -128;
    ep.qdq_max = 127;
    ep.quant = EpilogueQuantType::Requantize;
    ep.quant_scales = q_scale;
    ep.quant_zero_points = q_zero;
    ep.quant_param_count = C;

    // Helper: reference on the dense input, operator on the NHWC view.
    const auto check_nhwc = [&](const NormAttributes& attrs, size_t n_aux) {
        const TensorView ref_ins_full[] = {x_dense, s, b, m, v};
        std::vector<TensorView> ref_ins(ref_ins_full, ref_ins_full + n_aux);
        std::vector<TensorDesc> ref_descs;
        for (const auto& t : ref_ins) { ref_descs.push_back(t.desc()); }
        auto outs = norm_desc(attrs, ref_descs);
        std::vector<float> want(static_cast<size_t>(outs[0].numel()));
        auto ref_out = test::make_channel_first(outs[0], want.data());
        {
            ComputeContext ctx;
            backend::cpu::reference::norm_ref(attrs, ref_out, ref_ins, ctx);
        }
        std::vector<float> cl_buf = test::to_channel_last(
            std::span<const float>(x_vec.data(), x_vec.size()), N, C, H * W);
        const int64_t shp[] = {N, H, W, C};
        TensorView x_cl(shp, DataType::f32, cl_buf.data(), TensorLayout::NHWC);
        const TensorView op_ins_full[] = {x_cl, s, b, m, v};
        std::vector<TensorView> op_ins(op_ins_full, op_ins_full + n_aux);
        std::vector<TensorDesc> op_descs;
        for (const auto& t : op_ins) { op_descs.push_back(t.desc()); }
        auto op_outs = norm_desc(attrs, op_descs);
        std::vector<float> got(static_cast<size_t>(op_outs[0].numel()));
        TensorView out_cl(std::span<const int64_t>(op_outs[0].dims.data(),
                                                   static_cast<size_t>(op_outs[0].rank)),
                          op_outs[0].dtype, got.data(), TensorLayout::NHWC);
        TensorView outs_v[] = {out_cl};
        NNOPS_EXPECT_TRUE(norm_run(attrs, outs_v, op_ins) == Status::ok);
        std::vector<float> got_dense = test::to_channel_first(
            std::span<const float>(got.data(), got.size()), N, C, H * W);
        for (size_t i = 0; i < got_dense.size(); ++i) {
            NNOPS_EXPECT_NEAR(got_dense[i], want[i], 5e-4f);
        }
    };

    NormAttributes gn;
    gn.type = NormType::GroupNorm;
    gn.num_groups = 2;
    gn.epilogue = ep;
    check_nhwc(gn, 3);

    NormAttributes bn;
    bn.type = NormType::BatchNorm;
    bn.spatial = true;
    bn.epilogue = ep;
    check_nhwc(bn, 5);

    // Non-spatial BatchNorm: the quantization table indexes the last dim.
    auto [nx, x_nd] = test::make_random_tensor({2, 3, 4}, -1.5f, 1.5f, 1015);
    auto [ns_buf, ns] = test::make_random_tensor({2, 3, 4}, 0.5f, 1.5f, 1016);
    auto [nb_buf, nb] = test::make_random_tensor({2, 3, 4}, -0.3f, 0.3f, 1017);
    auto [nm_buf, nm] = test::make_random_tensor({2, 3, 4}, -0.3f, 0.3f, 1018);
    auto [nv_buf, nv] = test::make_random_tensor({2, 3, 4}, 0.5f, 1.5f, 1019);
    (void)nx; (void)ns_buf; (void)nb_buf; (void)nm_buf; (void)nv_buf;
    NormAttributes bnd;
    bnd.type = NormType::BatchNorm;
    bnd.spatial = false;
    bnd.epilogue = ep;
    bnd.add_to = true;
    const TensorView nd_ins[] = {x_nd, ns, nb, nm, nv};
    const TensorDesc nd_descs[] = {x_nd.desc(), ns.desc(), nb.desc(), nm.desc(), nv.desc()};
    expect_norm_matches_reference(bnd, nd_ins, nd_descs, 5e-4f);
}

NNOPS_TEST(norm_epilogue_gated_and_modulated) {
    // RMSNormGated + epilogue.
    auto [x_buf, x] = test::make_random_tensor({2, 8}, -1.5f, 1.5f, 1020);
    auto [w_buf, w] = test::make_random_tensor({8}, 0.5f, 1.5f, 1021);
    auto [g_buf, g] = test::make_random_tensor({2, 8}, -2.0f, 2.0f, 1022);
    (void)x_buf; (void)w_buf; (void)g_buf;
    NormAttributes gated;
    gated.type = NormType::RMSNorm;
    gated.gate_activation = EpilogueActivateType::Silu;
    gated.epilogue = epilogue_act(EpilogueActivateType::HardSwish, 0.0f, 2.0f);
    gated.epilogue.min_clip = -0.8f;
    gated.epilogue.max_clip = 0.8f;
    const TensorView gins[] = {x, w, g};
    const TensorDesc gdescs[] = {x.desc(), w.desc(), g.desc()};
    expect_norm_matches_reference(gated, gins, gdescs, 5e-4f);

    // Modulated LayerNorm + epilogue with a quantizing stage (scalar path).
    auto [mx_buf, mx] = test::make_random_tensor({2, 3, 4}, -1.5f, 1.5f, 1023);
    auto [ms_buf, ms] = test::make_random_tensor({2, 1, 4}, -0.5f, 0.5f, 1024);
    auto [mt_buf, mt] = test::make_random_tensor({2, 1, 4}, -0.5f, 0.5f, 1025);
    (void)mx_buf; (void)ms_buf; (void)mt_buf;
    float qs[4] = {0.03f, 0.035f, 0.04f, 0.045f};
    int32_t qz[4] = {1, -2, 3, -1};
    NormAttributes mod;
    mod.type = NormType::LayerNorm;
    mod.modulate = true;
    mod.epilogue = epilogue_act(EpilogueActivateType::Silu);
    mod.epilogue.quant = EpilogueQuantType::Requantize;
    mod.epilogue.quant_scales = qs;
    mod.epilogue.quant_zero_points = qz;
    mod.epilogue.quant_param_count = 4;
    TensorView empty;
    const TensorView mins[] = {mx, empty, ms, mt};
    const TensorDesc mdescs[] = {mx.desc(), empty.desc(), ms.desc(), mt.desc()};
    expect_norm_matches_reference(mod, mins, mdescs, 5e-4f);
}

NNOPS_TEST(norm_quant_input_epilogue) {
    // The quantized-input row route applies the same epilogue before its
    // dequantized / requantized store.
    constexpr int64_t kRows = 3;
    constexpr int64_t kDim = 12;
    auto [x_data, _x] = test::make_random_tensor({kRows, kDim}, -1.0f, 1.0f, 1030);
    auto [s_data, s_view] = test::make_random_tensor({kDim}, 0.5f, 1.5f, 1031);
    auto [b_data, b_view] = test::make_random_tensor({kDim}, -0.5f, 0.5f, 1032);
    (void)_x; (void)s_data; (void)b_data;
    const QuantParams x_qp = per_tensor(1.0f / 127.0f, 0);
    std::vector<uint8_t> x_bytes = quantize_rows(x_data.data(), kRows, kDim, x_qp, DataType::s8);
    const int64_t qshape[] = {kRows, kDim};
    TensorView x_q = make_q(qshape, DataType::s8, x_bytes.data(), x_qp);

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;
    attrs.output_dtype = DataType::f32;
    attrs.epilogue = epilogue_act(EpilogueActivateType::Relu);
    attrs.epilogue.min_clip = -0.5f;
    attrs.epilogue.max_clip = 0.5f;

    const TensorView extras[] = {s_view, b_view};
    expect_quant_norm(attrs, x_q, std::span<const TensorView>(extras, 2), QuantParams{},
                      kRows, 2e-3f);
}

// ============================================================
// InstanceNorm
// ============================================================

namespace {

TensorView make_view(const std::vector<int64_t>& shape, DataType dt, void* data,
                     TensorLayout layout)
{
    return TensorView(std::span<const int64_t>(shape.data(), shape.size()), dt, data, layout);
}

std::vector<float> channel_last_data(const std::vector<int64_t>& shape, uint64_t seed,
                                     float lo, float hi)
{
    auto [v, _] = test::make_random_tensor(shape, lo, hi, seed);
    (void)_;
    return v;
}

}  // anonymous namespace

NNOPS_TEST(norm_instancenorm_hand) {
    // [1, 2, 2, 1] NHWC: one channel, spatial values 1..4. Mean 2.5, biased
    // variance 1.25; scale 2, bias 0.5, eps 1e-5.
    const std::vector<int64_t> shape{1, 2, 2, 1};
    std::vector<float> x{1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> sc{2.0f};
    std::vector<float> bi{0.5f};
    TensorView xv = make_view(shape, DataType::f32, x.data(), TensorLayout::NHWC);
    TensorView sv = make_view({1}, DataType::f32, sc.data(), TensorLayout::Dense);
    TensorView bv = make_view({1}, DataType::f32, bi.data(), TensorLayout::Dense);

    NormAttributes attrs;
    attrs.type = NormType::InstanceNorm;
    const TensorDesc descs[] = {xv.desc(), sv.desc(), bv.desc()};
    auto outs = norm_desc(attrs, descs);
    NNOPS_EXPECT_EQ(outs[0].rank, 4);
    NNOPS_EXPECT_EQ(outs[0].layout, TensorLayout::NHWC);
    NNOPS_EXPECT_EQ(outs[0].dtype, DataType::f32);

    std::vector<float> out(4, 0.0f);
    TensorView yv = make_view(shape, DataType::f32, out.data(), TensorLayout::NHWC);
    const TensorView ins[] = {xv, sv, bv};
    NNOPS_EXPECT_TRUE(norm_run(attrs, yv, ins) == Status::ok);

    const float mean = 2.5f;
    const float inv = 1.0f / std::sqrt(1.25f + attrs.epsilon);
    const float xs[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    for (int i = 0; i < 4; ++i) {
        const float want = (xs[i] - mean) * inv * 2.0f + 0.5f;
        NNOPS_EXPECT_NEAR(out[static_cast<size_t>(i)], want, 1e-5f);
    }
}

NNOPS_TEST(norm_instancenorm_matches_reference) {
    // NHWC rank 3/4/5, with and without the learned affine.
    const std::vector<std::vector<int64_t>> shapes = {
        {1, 5, 4},        // [N, L, C]
        {2, 3, 4, 5},     // [N, H, W, C]
        {2, 2, 3, 4, 6},  // [N, D, H, W, C]
    };
    const TensorLayout layouts[] = {TensorLayout::NHWC, TensorLayout::NHWC,
                                    TensorLayout::NDHWC};
    for (size_t si = 0; si < shapes.size(); ++si) {
        const auto& shape = shapes[si];
        const int64_t C = shape.back();
        auto x_data = channel_last_data(shape, 501 + si, -1.0f, 1.0f);
        auto s_data = channel_last_data({C}, 511 + si, 0.5f, 1.5f);
        auto b_data = channel_last_data({C}, 521 + si, -0.5f, 0.5f);
        TensorView xv = make_view(shape, DataType::f32, x_data.data(), layouts[si]);
        TensorView sv = make_view({C}, DataType::f32, s_data.data(), TensorLayout::Dense);
        TensorView bv = make_view({C}, DataType::f32, b_data.data(), TensorLayout::Dense);

        for (int affine = 0; affine < 3; ++affine) {
            NormAttributes attrs;
            attrs.type = NormType::InstanceNorm;
            std::vector<TensorView> views;
            std::vector<TensorDesc> descs;
            views.push_back(xv);
            descs.push_back(xv.desc());
            if (affine >= 1) {
                views.push_back(sv);
                descs.push_back(sv.desc());
            }
            if (affine == 2) {
                views.push_back(bv);
                descs.push_back(bv.desc());
            }
            expect_norm_matches_reference(attrs, views, descs);
        }
    }
}

NNOPS_TEST(norm_instancenorm_add_to_epilogue) {
    const std::vector<int64_t> shape{2, 3, 4, 8};
    auto x_data = channel_last_data(shape, 601, -1.0f, 1.0f);
    auto s_data = channel_last_data({8}, 602, 0.5f, 1.5f);
    auto b_data = channel_last_data({8}, 603, -0.5f, 0.5f);
    TensorView xv = make_view(shape, DataType::f32, x_data.data(), TensorLayout::NHWC);
    TensorView sv = make_view({8}, DataType::f32, s_data.data(), TensorLayout::Dense);
    TensorView bv = make_view({8}, DataType::f32, b_data.data(), TensorLayout::Dense);

    for (int ep = 0; ep < 2; ++ep) {
        NormAttributes attrs;
        attrs.type = NormType::InstanceNorm;
        attrs.add_to = true;
        if (ep == 1) {
            attrs.epilogue = epilogue_act(EpilogueActivateType::Relu);
            attrs.epilogue.min_clip = -1.5f;
            attrs.epilogue.max_clip = 1.5f;
        }
        const TensorDesc descs[] = {xv.desc(), sv.desc(), bv.desc()};
        auto outs = norm_desc(attrs, descs);
        std::vector<float> got(static_cast<size_t>(outs[0].numel()));
        std::vector<float> want = channel_last_data(shape, 604 + ep, -0.5f, 0.5f);
        auto out = make_view(shape, DataType::f32, got.data(), TensorLayout::NHWC);
        std::memcpy(got.data(), want.data(), got.size() * sizeof(float));
        const TensorView ins[] = {xv, sv, bv};
        NNOPS_EXPECT_TRUE(norm_run(attrs, out, ins) == Status::ok);

        std::vector<float> ref = want;
        auto ref_out = make_view(shape, DataType::f32, ref.data(), TensorLayout::NHWC);
        {
            ComputeContext ctx;
            backend::cpu::reference::norm_ref(attrs, ref_out, ins, ctx);
        }
        for (size_t i = 0; i < got.size(); ++i) {
            NNOPS_EXPECT_NEAR(got[i], ref[i], 2e-4f);
        }
    }
}

NNOPS_TEST(norm_instancenorm_f16) {
    const std::vector<int64_t> shape{1, 4, 5, 6};
    auto x_f32 = channel_last_data(shape, 701, -1.0f, 1.0f);
    auto s_f32 = channel_last_data({6}, 702, 0.5f, 1.5f);
    auto b_f32 = channel_last_data({6}, 703, -0.5f, 0.5f);
    auto x16 = test::f32_to_f16(x_f32);
    auto s16 = test::f32_to_f16(s_f32);
    auto b16 = test::f32_to_f16(b_f32);
    const auto xr = test::f16_to_f32(x16);
    const auto sr = test::f16_to_f32(s16);
    const auto br = test::f16_to_f32(b16);

    TensorView xv = make_view(shape, DataType::f16, x16.data(), TensorLayout::NHWC);
    TensorView sv = make_view({6}, DataType::f16, s16.data(), TensorLayout::Dense);
    TensorView bv = make_view({6}, DataType::f16, b16.data(), TensorLayout::Dense);
    NormAttributes attrs;
    attrs.type = NormType::InstanceNorm;
    const TensorDesc descs[] = {xv.desc(), sv.desc(), bv.desc()};
    auto outs = norm_desc(attrs, descs);
    NNOPS_EXPECT_EQ(outs[0].dtype, DataType::f16);
    std::vector<nnops::backend::cpu::half> out16(static_cast<size_t>(outs[0].numel()));
    auto yv = make_view(shape, DataType::f16, out16.data(), TensorLayout::NHWC);
    const TensorView ins[] = {xv, sv, bv};
    NNOPS_EXPECT_TRUE(norm_run(attrs, yv, ins) == Status::ok);

    auto ref_x = channel_last_data(shape, 0, 0.0f, 0.0f);
    ref_x = xr;
    auto ref_s = sr;
    auto ref_b = br;
    TensorView rxv = make_view(shape, DataType::f32, ref_x.data(), TensorLayout::NHWC);
    TensorView rsv = make_view({6}, DataType::f32, ref_s.data(), TensorLayout::Dense);
    TensorView rbv = make_view({6}, DataType::f32, ref_b.data(), TensorLayout::Dense);
    std::vector<float> ref(static_cast<size_t>(outs[0].numel()));
    auto ref_out = make_view(shape, DataType::f32, ref.data(), TensorLayout::NHWC);
    const TensorView rins[] = {rxv, rsv, rbv};
    {
        ComputeContext ctx;
        backend::cpu::reference::norm_ref(attrs, ref_out, rins, ctx);
    }
    const auto got = test::f16_to_f32(out16);
    for (size_t i = 0; i < ref.size(); ++i) {
        NNOPS_EXPECT_NEAR(got[i], ref[i], test::kF16AccumTol * std::max(1.0f, std::fabs(ref[i])));
    }
}

NNOPS_TEST(norm_instancenorm_threaded_matches_serial) {
    // Channel-block tasks are independent, so 1T and 4T are bit-identical.
    const std::vector<int64_t> shape{2, 9, 11, 20};
    auto x_data = channel_last_data(shape, 801, -1.0f, 1.0f);
    auto s_data = channel_last_data({20}, 802, 0.5f, 1.5f);
    auto b_data = channel_last_data({20}, 803, -0.5f, 0.5f);
    TensorView xv = make_view(shape, DataType::f32, x_data.data(), TensorLayout::NHWC);
    TensorView sv = make_view({20}, DataType::f32, s_data.data(), TensorLayout::Dense);
    TensorView bv = make_view({20}, DataType::f32, b_data.data(), TensorLayout::Dense);
    NormAttributes attrs;
    attrs.type = NormType::InstanceNorm;
    const TensorDesc descs[] = {xv.desc(), sv.desc(), bv.desc()};
    auto outs = norm_desc(attrs, descs);
    const size_t n = static_cast<size_t>(outs[0].numel());
    std::vector<float> serial(n, 0.0f), par(n, 0.0f);
    auto ys = make_view(shape, DataType::f32, serial.data(), TensorLayout::NHWC);
    auto yp = make_view(shape, DataType::f32, par.data(), TensorLayout::NHWC);
    const TensorView ins[] = {xv, sv, bv};
    NNOPS_EXPECT_TRUE(norm_run(attrs, ys, ins, ComputeContext{}) == Status::ok);
    nnops::test::SimplePool pool(4);
    ComputeContext ctx;
    ctx.cpu = pool.cpu;
    NNOPS_EXPECT_TRUE(norm_run(attrs, yp, ins, ctx) == Status::ok);
    NNOPS_EXPECT_TRUE(std::memcmp(serial.data(), par.data(), n * sizeof(float)) == 0);
}

NNOPS_TEST(norm_instancenorm_validation) {
    const std::vector<int64_t> shape{1, 3, 4, 5};
    auto x_data = channel_last_data(shape, 901, -1.0f, 1.0f);
    auto s_data = channel_last_data({5}, 902, 0.5f, 1.5f);
    auto b_data = channel_last_data({5}, 903, -0.5f, 0.5f);
    auto bad_data = channel_last_data({4}, 904, 0.5f, 1.5f);
    TensorView xv = make_view(shape, DataType::f32, x_data.data(), TensorLayout::NHWC);
    TensorView sv = make_view({5}, DataType::f32, s_data.data(), TensorLayout::Dense);
    TensorView bv = make_view({5}, DataType::f32, b_data.data(), TensorLayout::Dense);
    TensorView bad_sv = make_view({4}, DataType::f32, bad_data.data(), TensorLayout::Dense);
    std::vector<float> out(static_cast<size_t>(60), 0.0f);
    auto yv = make_view(shape, DataType::f32, out.data(), TensorLayout::NHWC);

    NormAttributes attrs;
    attrs.type = NormType::InstanceNorm;

    // bias without scale
    {
        NormInputs in;
        in.input = xv;
        in.bias = bv;
        NNOPS_EXPECT_EQ(norm(attrs, yv, in, {}), Status::invalid_argument);
    }
    // wrong scale shape
    {
        const TensorView ins[] = {xv, bad_sv};
        NNOPS_EXPECT_EQ(norm_run(attrs, yv, ins), Status::invalid_argument);
    }
    // dense layout is unsupported
    {
        TensorView xd = make_view(shape, DataType::f32, x_data.data(), TensorLayout::Dense);
        const TensorView ins[] = {xd, sv};
        auto yd = make_view(shape, DataType::f32, out.data(), TensorLayout::Dense);
        NNOPS_EXPECT_EQ(norm_run(attrs, yd, ins), Status::unsupported);
    }
    // residual / one-plus-weight / modulation / gate are not InstanceNorm forms
    {
        NormAttributes a = attrs;
        a.add_residual = true;
        const TensorView ins[] = {xv, sv, bv, xv};
        NNOPS_EXPECT_EQ(norm_run(a, yv, ins), Status::unsupported);
    }
    {
        NormAttributes a = attrs;
        a.one_plus_weight = true;
        const TensorView ins[] = {xv, sv, bv};
        NNOPS_EXPECT_EQ(norm_run(a, yv, ins), Status::unsupported);
    }
    {
        NormAttributes a = attrs;
        a.modulate = true;
        NormInputs in;
        in.input = xv;
        in.scale = sv;
        in.bias = bv;
        in.mod_scale = sv;
        in.mod_shift = bv;
        NNOPS_EXPECT_EQ(norm(a, yv, in, {}), Status::unsupported);
    }
    // quantized X is not defined for InstanceNorm
    {
        TensorView xq = make_view(shape, DataType::s8, x_data.data(), TensorLayout::NHWC);
        const TensorDesc descs[] = {xq.desc(), sv.desc()};
        NormAttributes a = attrs;
        auto outs = norm_desc(a, descs);
        NNOPS_EXPECT_TRUE(!outs.empty());
        NNOPS_EXPECT_EQ(outs[0].dtype, DataType::f32);
        // norm() rejects at validate() before reading quant params.
        const TensorView ins[] = {xq, sv};
        auto yq = make_view(shape, DataType::f32, out.data(), TensorLayout::NHWC);
        NNOPS_EXPECT_EQ(norm_run(a, yq, ins), Status::unsupported);
    }
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_merged_norm {

using namespace nnops;
using namespace nnops::test;

namespace {

/// Positional inputs -> NormInputs (the kernel's documented slot order).
NormInputs norm_inputs(const NormAttributes& attrs, std::span<const TensorView> in)
{
    NormInputs n;
    if (in.empty()) {
        return n;
    }
    const bool gated = attrs.gate_activation != EpilogueActivateType::None;
    const size_t trailing =
        (gated ? 1u : 0u) + (attrs.modulate ? (attrs.modulation_gate ? 3u : 2u) : 0u);
    const size_t base = in.size() - trailing;
    size_t i = 0;
    n.input = in[i++];
    switch (attrs.type) {
    case NormType::BatchNorm:
        n.scale = in[i++]; n.bias = in[i++]; n.mean = in[i++]; n.variance = in[i++];
        break;
    case NormType::LayerNorm:
    case NormType::GroupNorm:
        n.scale = in[i++];
        if (base >= 3) {
            n.bias = in[i++];
        }
        break;
    case NormType::InstanceNorm:
        if (base >= 2) {
            n.scale = in[i++];
        }
        if (base >= 3) {
            n.bias = in[i++];
        }
        break;
    case NormType::RMSNorm:
        n.scale = in[i++];
        break;
    default:
        break;
    }
    if (attrs.add_residual) {
        n.residual = in[i++];
    }
    if (gated) {
        n.gate = in[i++];
    }
    if (attrs.modulate) {
        n.mod_scale = in[i++];
        n.mod_shift = in[i++];
        if (attrs.modulation_gate) {
            n.mod_gate = in[i++];
        }
    }
    return n;
}

/// The fn-based twin of cuda_run/cpu_run.
auto norm_call(const NormAttributes& attrs)
{
    return [attrs](TensorView& out, std::span<const TensorView> in,
                   const ComputeContext& ctx) {
        return norm(attrs, out, norm_inputs(attrs, in), ctx);
    };
}

/// The BackendOp shape run_op_close/run_quant_op take.
BackendOp norm_op(const NormAttributes& attrs)
{
    return {[attrs](std::span<const TensorDesc> d, Backend) {
                TensorDesc o;
                return is_ok(norm_output_desc(attrs, d, o)) ? std::vector<TensorDesc>{o}
                                                           : std::vector<TensorDesc>{};
            },
            [attrs](Backend be, std::span<TensorView> o, std::span<const TensorView> i) {
                ComputeContext ctx = be == Backend::CUDA ? cuda_context() : cpu_context();
                return norm(attrs, o[0], norm_inputs(attrs, i), ctx);
            }};
}

}  // namespace


namespace {

struct NormCase {
    NormType type = NormType::LayerNorm;
    std::vector<int64_t> shape;
    int64_t axis = -1;
    int64_t groups = 1;
    DataType dtype = DataType::f32;
    TensorLayout layout = TensorLayout::Dense;
    bool bias = false;
    bool affine = true;
    bool residual = false;
    bool add_to = false;
    bool scalar_scale = false;
    bool spatial = true;
    /// Force a dense view: the non-spatial BatchNorm map reads a
    /// flat range, which only means anything when the rows have no padding.
    bool dense = false;
    Epilogue epilogue{};
};

/// Two f32 reductions of the same row (the CPU's and the block's) round
/// differently, and f16 has to survive both the accumulation and the store.
std::pair<float, float> tolerance(DataType dt)
{
    return dt == DataType::f16 ? std::pair<float, float>{kF16AccumTol, 3e-2f}
                               : std::pair<float, float>{2e-4f, 2e-4f};
}

void run_case(const NormCase& c, const char* what)
{
    NormAttributes attrs;
    attrs.type = c.type;
    attrs.axis = c.axis;
    attrs.num_groups = c.groups;
    attrs.spatial = c.spatial;
    attrs.add_to = c.add_to;
    attrs.add_residual = c.residual;
    attrs.epilogue = c.epilogue;

    const int64_t rank = static_cast<int64_t>(c.shape.size());
    const bool padded = !c.dense && !is_channel_last(c.layout);
    HostTensor x = make_host_random(c.shape, c.dtype, padded, 23, -1.0f, 1.0f,
                                    c.layout);

    const int64_t ax = c.axis < 0 ? c.axis + rank : c.axis;
    int64_t norm_size = 1;
    for (int64_t d = ax; d < rank; ++d) {
        norm_size *= c.shape[static_cast<size_t>(d)];
    }
    // The channel is dim 1 for a dense tensor and innermost for channel-last,
    // whose dims are the storage order.
    const int64_t C = (rank >= 2)
        ? (is_channel_last(c.layout) ? c.shape[static_cast<size_t>(rank - 1)]
                                     : c.shape[1])
        : 1;

    std::vector<HostTensor> own;
    const auto add = [&](std::vector<int64_t> sh, uint64_t seed, float lo, float hi,
                         bool pad, TensorLayout lay) {
        own.push_back(make_host_random(sh, c.dtype, pad, seed, lo, hi, lay));
    };

    // Slot order, per the operator's contract:
    //   BatchNorm [X, scale, bias, mean, var]
    //   LayerNorm [X, scale, bias?, residual?]
    //   RMSNorm   [X, scale, residual?]
    //   GroupNorm [X, scale, bias?]
    //   L2Norm    [X, residual?]
    switch (c.type) {
    case NormType::BatchNorm: {
        const std::vector<int64_t> sh = c.spatial
            ? std::vector<int64_t>{C} : c.shape;
        const bool pad = c.spatial ? false : padded;
        const TensorLayout lay = c.spatial ? TensorLayout::Dense : c.layout;
        add(sh, 71, -1.0f, 1.0f, pad, lay);   // scale
        add(sh, 72, -1.0f, 1.0f, pad, lay);   // bias
        add(sh, 73, -1.0f, 1.0f, pad, lay);   // mean
        add(sh, 74, 0.05f, 1.5f, pad, lay);   // var — must stay positive
        break;
    }
    case NormType::LayerNorm: {
        const std::vector<int64_t> sh = {c.scalar_scale ? 1 : norm_size};
        add(sh, 81, -1.0f, 1.0f, false, TensorLayout::Dense);
        if (c.bias) { add(sh, 82, -1.0f, 1.0f, false, TensorLayout::Dense); }
        if (c.residual) { add(c.shape, 83, -1.0f, 1.0f, padded, c.layout); }
        break;
    }
    case NormType::RMSNorm: {
        const std::vector<int64_t> sh = {c.scalar_scale ? 1 : norm_size};
        add(sh, 91, -1.0f, 1.0f, false, TensorLayout::Dense);
        if (c.residual) { add(c.shape, 92, -1.0f, 1.0f, padded, c.layout); }
        break;
    }
    case NormType::GroupNorm: {
        add({C}, 95, -1.0f, 1.0f, false, TensorLayout::Dense);
        if (c.bias) { add({C}, 96, -1.0f, 1.0f, false, TensorLayout::Dense); }
        break;
    }
    case NormType::InstanceNorm: {
        if (c.affine) {
            add({C}, 95, -1.0f, 1.0f, false, TensorLayout::Dense);
            if (c.bias) { add({C}, 96, -1.0f, 1.0f, false, TensorLayout::Dense); }
        }
        break;
    }
    case NormType::L2Norm:
        if (c.residual) { add(c.shape, 97, -1.0f, 1.0f, padded, c.layout); }
        break;
    }

    // `ins` is the call's view list; `aux` is the owner behind each slot (null
    // for the empty bias slot), which the device upload needs.
    std::vector<TensorView> ins;
    std::vector<const HostTensor*> aux;
    ins.push_back(x.view);
    const auto slot = [&](size_t i) {
        ins.push_back(own[i].view);
        aux.push_back(&own[i]);
    };
    switch (c.type) {
    case NormType::BatchNorm:
        for (size_t i = 0; i < own.size(); ++i) { slot(i); }
        break;
    case NormType::LayerNorm:
        // A residual needs the bias slot filled: check_views rejects an empty
        // view, so the cases pair the two.
        NNOPS_EXPECT_TRUE(!c.residual || c.bias);
        slot(0);
        if (c.bias) { slot(1); }
        if (c.residual) { slot(2); }
        break;
    case NormType::RMSNorm:
        slot(0);
        if (c.residual) { slot(1); }
        break;
    case NormType::GroupNorm:
        slot(0);
        if (c.bias) { slot(1); }
        break;
    case NormType::InstanceNorm:
        if (c.affine) {
            slot(0);
            if (c.bias) { slot(1); }
        }
        break;
    case NormType::L2Norm:
        if (c.residual) { slot(0); }
        break;
    }

    std::vector<TensorDesc> in_descs;
    in_descs.reserve(ins.size());
    for (const auto& v : ins) { in_descs.push_back(v.desc()); }

    const std::vector<TensorDesc> outs = desc_one(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return norm_output_desc(at, d, o); }, in_descs);
    NNOPS_EXPECT_TRUE(!outs.empty());
    const TensorDesc od = outs.front();
    NNOPS_EXPECT_TRUE(od.layout == c.layout);
    NNOPS_EXPECT_TRUE(od.dtype == c.dtype);

    // add_to reads the destination, so both runs must start from the same bytes.
    const auto seed = [&](uint64_t s) {
        return c.add_to ? make_host_random(od.dims, od.dtype, padded, s, -1.0f, 1.0f,
                                           c.layout)
                        : make_host_zeroed(od.dims, od.dtype, padded, c.layout);
    };
    HostTensor out_ref = seed(41);
    HostTensor out_dev = seed(41);

    cpu_run_fn(norm_call(attrs), out_ref.view, ins);

    DeviceTensor din = to_device(x);
    std::vector<DeviceTensor> daux;
    daux.reserve(aux.size());
    for (const HostTensor* h : aux) { daux.push_back(to_device(*h)); }
    DeviceTensor dout = alloc_like(out_dev.view, out_dev);

    std::vector<TensorView> dev_ins;
    dev_ins.push_back(din.view);
    for (auto& d : daux) { dev_ins.push_back(d.view); }
    cuda_run_fn(norm_call(attrs), dout.view, dev_ins);
    from_device(dout, out_dev);

    const auto [tol_abs, tol_rel] = tolerance(c.dtype);
    expect_same(out_dev, out_ref, tol_abs, tol_rel, what);
}

}  // namespace

// ============================================================
// LayerNorm
// ============================================================

NNOPS_TEST(cuda_layer_norm_tail) {
    NormCase c;
    c.shape = {2, 3, 16};
    run_case(c, "cuda_layer_norm_tail");
    c.bias = true;
    run_case(c, "cuda_layer_norm_tail_bias");
    c.bias = false;
    c.scalar_scale = true;
    run_case(c, "cuda_layer_norm_tail_scalar");
    c.scalar_scale = false;
    c.add_to = true;
    run_case(c, "cuda_layer_norm_tail_add_to");
}

NNOPS_TEST(cuda_layer_norm_inner_axis) {
    // An axis with dims on both sides: the pre group decodes a mixed radix.
    NormCase c;
    c.shape = {2, 5, 4, 16};
    c.dense = true;
    c.axis = 1;
    run_case(c, "cuda_layer_norm_inner_axis");
    c.axis = 0;
    run_case(c, "cuda_layer_norm_inner_axis_outer");
    c.axis = 2;
    run_case(c, "cuda_layer_norm_inner_axis_mid");
}

NNOPS_TEST(cuda_layer_norm_residual) {
    // The residual slot trails the bias, so every residual case carries one.
    // NHWC is left out on purpose: its tail is strided, which the CPU
    // route's fused `norm(x + r)` does not define (it asserts on it and, in a
    // release build, drops the residual).
    NormCase c;
    c.shape = {2, 3, 16};
    c.residual = true;
    c.bias = true;
    run_case(c, "cuda_layer_norm_residual");
    c.add_to = true;
    run_case(c, "cuda_layer_norm_residual_add_to");
}

NNOPS_TEST(cuda_layer_norm_row_span) {
    // The row kernel keeps a row in shared memory when it fits beside the block's
    // scratch (a 32 KB row does) and re-reads it from global memory when it does
    // not (80 KB does not), so both scripts run here. Every other case in this
    // file has a row of a few dozen elements, which is always the resident one.
    NormCase c;
    c.dense = true;
    c.shape = {2, 8000};
    c.bias = true;
    run_case(c, "cuda_layer_norm_row_resident");
    c.shape = {2, 20000};
    run_case(c, "cuda_layer_norm_row_over_budget");
    c.residual = true;
    run_case(c, "cuda_layer_norm_row_over_budget_residual");
}

NNOPS_TEST(cuda_layer_norm_nhwc) {
    NormCase c;
    c.shape = {2, 5, 6};  // NHWC storage order: [N, L, C]
    c.layout = TensorLayout::NHWC;
    run_case(c, "cuda_layer_norm_nhwc");
    c.bias = true;
    run_case(c, "cuda_layer_norm_nhwc_bias");
    // Over the spatial dims as well as the channels.
    c.bias = false;
    c.axis = 1;
    run_case(c, "cuda_layer_norm_nhwc_inner");
}

NNOPS_TEST(cuda_layer_norm_f16) {
    NormCase c;
    c.shape = {2, 3, 16};
    c.dtype = DataType::f16;
    c.bias = true;
    run_case(c, "cuda_layer_norm_f16");
    c.layout = TensorLayout::NHWC;
    c.shape = {2, 8, 4};  // [N, L, C]
    run_case(c, "cuda_layer_norm_f16");
    // A one-element scale tensor: the row kernel broadcasts it, and the CPU's
    // SIMD path has to as well instead of loading a lane past its end.
    c.layout = TensorLayout::Dense;
    c.bias = false;
    c.scalar_scale = true;
    run_case(c, "cuda_layer_norm_f16_scalar");
}

// ============================================================
// RMSNorm
// ============================================================

NNOPS_TEST(cuda_rms_norm_tail) {
    NormCase c;
    c.type = NormType::RMSNorm;
    c.shape = {3, 4, 24};
    run_case(c, "cuda_rms_norm_tail");
    c.scalar_scale = true;
    run_case(c, "cuda_rms_norm_tail_scalar");
    c.scalar_scale = false;
    c.add_to = true;
    run_case(c, "cuda_rms_norm_tail_add_to");
}

NNOPS_TEST(cuda_rms_norm_inner_axis) {
    NormCase c;
    c.type = NormType::RMSNorm;
    c.shape = {2, 6, 5};
    c.dense = true;
    c.axis = 1;
    run_case(c, "cuda_rms_norm_inner_axis");
}

NNOPS_TEST(cuda_rms_norm_residual) {
    NormCase c;
    c.type = NormType::RMSNorm;
    c.shape = {2, 4, 12};
    c.residual = true;
    run_case(c, "cuda_rms_norm_residual");
}

NNOPS_TEST(cuda_rms_norm_and_f16) {
    NormCase c;
    c.type = NormType::RMSNorm;
    c.shape = {2, 8, 7};  // [N, L, C]
    c.layout = TensorLayout::NHWC;
    run_case(c, "cuda_rms_norm");
    c.dtype = DataType::f16;
    run_case(c, "cuda_rms_norm_f16");
}

// ============================================================
// L2Norm
// ============================================================

NNOPS_TEST(cuda_l2_norm) {
    NormCase c;
    c.type = NormType::L2Norm;
    c.shape = {3, 4, 24};
    run_case(c, "cuda_l2_norm");
    c.residual = true;
    run_case(c, "cuda_l2_norm_residual");
    c.residual = false;
    c.add_to = true;
    run_case(c, "cuda_l2_norm_add_to");
}

NNOPS_TEST(cuda_l2_norm_inner_axis) {
    NormCase c;
    c.type = NormType::L2Norm;
    c.shape = {2, 6, 5};
    c.dense = true;
    c.axis = 1;
    run_case(c, "cuda_l2_norm_inner_axis");
    c.layout = TensorLayout::NHWC;
    c.shape = {2, 5, 6};  // [N, L, C]; L is storage axis 1
    c.axis = 1;
    run_case(c, "cuda_l2_norm_inner_axis");
}

// ============================================================
// GroupNorm
// ============================================================

NNOPS_TEST(cuda_group_norm_group_shapes) {
    NormCase c;
    c.type = NormType::GroupNorm;
    c.layout = TensorLayout::NHWC;
    // One channel per group is instance norm; one group over all of them is the
    // layer-norm-like extreme.
    c.shape = {2, 3, 5, 4};  // NHWC storage order: [N, H, W, C]
    c.groups = 4;
    run_case(c, "cuda_group_norm_instance");
    c.shape = {2, 2, 3, 6};
    c.groups = 1;
    run_case(c, "cuda_group_norm_single");
    c.shape = {3, 7, 6};     // [N, L, C]
    c.groups = 3;
    run_case(c, "cuda_group_norm_rank3");
    c.shape = {2, 4, 3, 8};
    c.groups = 2;            // channels_per_group = 4
    run_case(c, "cuda_group_norm cpg4");
}

NNOPS_TEST(cuda_instance_norm) {
    NormCase c;
    c.type = NormType::InstanceNorm;
    c.layout = TensorLayout::NHWC;
    c.shape = {2, 5, 6, 8};  // NHWC storage order: [N, H, W, C]
    c.bias = true;
    run_case(c, "cuda_instance_norm");
    c.shape = {1, 3, 4, 12};
    c.affine = false;
    c.bias = false;
    run_case(c, "cuda_instance_norm_no_affine");
    c.dtype = DataType::f16;
    c.affine = true;
    c.bias = true;
    c.shape = {2, 4, 4, 8};
    run_case(c, "cuda_instance_norm_f16");
}

NNOPS_TEST(cuda_group_norm_and_f16) {
    NormCase c;
    c.type = NormType::GroupNorm;
    c.shape = {2, 5, 6, 8};   // NHWC storage order: [N, H, W, C]
    c.layout = TensorLayout::NHWC;
    c.groups = 4;
    run_case(c, "cuda_group_norm");
    c.dtype = DataType::f16;
    c.bias = true;
    run_case(c, "cuda_group_norm_f16");
}

// ============================================================
// BatchNorm
// ============================================================

NNOPS_TEST(cuda_batch_norm_nhwc) {
    NormCase c;
    c.type = NormType::BatchNorm;
    c.shape = {2, 4, 3, 5};  // NHWC storage order: [N, H, W, C]
    c.layout = TensorLayout::NHWC;
    run_case(c, "cuda_batch_norm_nhwc");
}

NNOPS_TEST(cuda_batch_norm_nonspatial) {
    NormCase c;
    c.type = NormType::BatchNorm;
    c.shape = {2, 3, 4, 5};
    c.spatial = false;
    c.dense = true;
    run_case(c, "cuda_batch_norm_nonspatial");
    c.add_to = true;
    run_case(c, "cuda_batch_norm_nonspatial_add_to");
}

NNOPS_TEST(cuda_batch_norm_f16) {
    NormCase c;
    c.type = NormType::BatchNorm;
    c.shape = {2, 3, 8};  // [N, L, C]
    c.dtype = DataType::f16;
    c.layout = TensorLayout::NHWC;
    run_case(c, "cuda_batch_norm_f16");
}

NNOPS_TEST(cuda_norm_one_plus_weight) {
    // Gemma's zero-centered weight: the stored tensor is the offset from one,
    // so the row kernel must apply `w + 1`. The flag is part of the contract
    // for LayerNorm and RMSNorm alike.
    const std::vector<int64_t> shape{1, 4, 8};
    const uint64_t seeds[] = {11, 12};
    for (NormType type : {NormType::LayerNorm, NormType::RMSNorm}) {
        NormAttributes attrs;
        attrs.type = type;
        attrs.axis = -1;
        attrs.one_plus_weight = true;
        HostTensor x = make_host_random(shape, DataType::f32, false, seeds[0], -1.0f, 1.0f);
        HostTensor w = make_host_random(std::vector<int64_t>{8}, DataType::f32, false,
                                        seeds[1], -1.0f, 1.0f);
        const HostTensor ins[] = {x, w};
        run_op_close(norm_op(attrs), ins, 2e-4f, 2e-4f,
                     type == NormType::RMSNorm ? "rmsnorm one_plus_weight"
                                               : "layernorm one_plus_weight");
    }
}

NNOPS_TEST(cuda_norm_gate) {
    // RMSNormGated: `y = rms_norm(x) * scale * act(gate)`, the gate a trailing
    // input shaped like X. The fused step multiplies the row before `add_to`.
    const std::vector<int64_t> shape{1, 4, 8};
    for (EpilogueActivateType act :
         {EpilogueActivateType::Silu, EpilogueActivateType::Gelu, EpilogueActivateType::Relu}) {
        for (bool residual : {false, true}) {
            NormAttributes attrs;
            attrs.type = NormType::RMSNorm;
            attrs.axis = -1;
            attrs.gate_activation = act;
            attrs.add_residual = residual;
            HostTensor x = make_host_random(shape, DataType::f32, false, 51, -1.0f, 1.0f);
            HostTensor w = make_host_random(std::vector<int64_t>{8}, DataType::f32, false, 52,
                                            -1.0f, 1.0f);
            HostTensor r = make_host_random(shape, DataType::f32, false, 53, -1.0f, 1.0f);
            HostTensor g = make_host_random(shape, DataType::f32, false, 54, -2.0f, 2.0f);
            std::vector<HostTensor> own;
            own.push_back(std::move(x));
            own.push_back(std::move(w));
            if (residual) { own.push_back(std::move(r)); }
            own.push_back(std::move(g));
            std::vector<TensorView> ins;
            for (auto& t : own) { ins.push_back(t.view); }
            run_op_close(norm_op(attrs),
                         std::span<const HostTensor>(own.data(), own.size()), 2e-4f, 2e-4f,
                         residual ? "rmsnorm gated + residual" : "rmsnorm gated");
        }
    }
}

// ============================================================
// Quantized input — dequantize, normalize, write back
// ============================================================
//
// The row is the quantization unit, so a per-token pair addresses exactly the
// row it belongs to. The CPU's row sum and the block's reduction tree round
// differently, so an integer destination is compared within one step and a
// dequantized f32 destination within a small budget.

namespace {

QuantParams qtensor(float scale, int32_t zp)
{
    QuantParams qp;
    qp.scale = scale;
    qp.zero_point = zp;
    return qp;
}

void qtoken(int64_t rows, uint64_t seed, std::vector<float>& scale, std::vector<int32_t>& zp,
            QuantParams& qp)
{
    scale.resize(static_cast<size_t>(rows));
    zp.resize(static_cast<size_t>(rows));
    XorShift128 rng(seed);
    for (int64_t r = 0; r < rows; ++r) {
        scale[static_cast<size_t>(r)] = rng.next_float(0.01f, 0.04f);
        zp[static_cast<size_t>(r)] = static_cast<int32_t>(rng.next_u64() % 9) - 4;
    }
    qp.granularity = QuantGranularity::PerToken;
    qp.scale_data = scale.data();
    qp.zero_point_data = zp.data();
    qp.num_scales = rows;
}

}  // namespace

NNOPS_TEST(cuda_layer_norm_quant_input) {
    std::vector<HostTensor> own;
    own.push_back(make_host_int(std::vector<int64_t>{4, 32}, DataType::s8, 511, -128, 127));
    own.push_back(make_host_random(std::vector<int64_t>{32}, DataType::f32, false, 512, -1.0f,
                                   1.0f));
    own.push_back(make_host_random(std::vector<int64_t>{32}, DataType::f32, false, 513, -1.0f,
                                   1.0f));

    const QuantParams xq = qtensor(0.02f, -3);
    const QuantParams yq = qtensor(0.01f, 7);
    const TensorView ins[] = {with_quant_params(own[0].view, xq), own[1].view, own[2].view};
    const HostTensor* owners[] = {&own[0], &own[1], &own[2]};

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;
    attrs.axis = -1;
    attrs.output_dtype = DataType::s8;
    run_quant_op(norm_op(attrs),
                 std::span<const TensorView>(ins, 3),
                 std::span<const HostTensor* const>(owners, 3), yq, 1.0f,
                 "layer_norm quant s8 per-tensor");
}

NNOPS_TEST(cuda_layer_norm_quant_per_token_u8_out) {
    const int64_t rows = 6, cols = 24;
    std::vector<HostTensor> own;
    own.push_back(make_host_int(std::vector<int64_t>{rows, cols}, DataType::s8, 521, -128, 127));
    own.push_back(make_host_random(std::vector<int64_t>{cols}, DataType::f32, false, 522, -1.0f,
                                   1.0f));
    own.push_back(make_host_random(std::vector<int64_t>{cols}, DataType::f32, false, 523,
                                   -1.0f, 1.0f));

    std::vector<float> xs, ys;
    std::vector<int32_t> xz, yz;
    QuantParams xq, yq;
    qtoken(rows, 524, xs, xz, xq);
    qtoken(rows, 525, ys, yz, yq);
    for (int64_t r = 0; r < rows; ++r) {
        yz[static_cast<size_t>(r)] = 90 + static_cast<int32_t>(r);
    }
    const TensorView ins[] = {with_quant_params(own[0].view, xq), own[1].view, own[2].view};
    const HostTensor* owners[] = {&own[0], &own[1], &own[2]};

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;
    attrs.axis = -1;
    attrs.output_dtype = DataType::u8;
    run_quant_op(norm_op(attrs),
                 std::span<const TensorView>(ins, 3),
                 std::span<const HostTensor* const>(owners, 3), yq, 1.0f,
                 "layer_norm quant per-token u8");
}

NNOPS_TEST(cuda_rms_norm_quant_dequantized_output) {
    const int64_t rows = 3, cols = 48;
    std::vector<HostTensor> own;
    own.push_back(make_host_int(std::vector<int64_t>{rows, cols}, DataType::u8, 531, 0, 255));
    own.push_back(make_host_random(std::vector<int64_t>{cols}, DataType::f32, false, 532, 0.5f,
                                   1.5f));

    std::vector<float> xs;
    std::vector<int32_t> xz;
    QuantParams xq;
    qtoken(rows, 533, xs, xz, xq);
    for (int64_t r = 0; r < rows; ++r) {
        xz[static_cast<size_t>(r)] = 110 + static_cast<int32_t>(r);
    }
    const TensorView ins[] = {with_quant_params(own[0].view, xq), own[1].view};
    const HostTensor* owners[] = {&own[0], &own[1]};

    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;
    attrs.axis = -1;
    attrs.output_dtype = DataType::f32;
    run_quant_op(norm_op(attrs),
                 std::span<const TensorView>(ins, 2),
                 std::span<const HostTensor* const>(owners, 2), QuantParams{}, 1e-3f,
                 "rms_norm quant per-token f32 out");
}

NNOPS_TEST(cuda_l2_norm_quant) {
    std::vector<HostTensor> own;
    own.push_back(make_host_int(std::vector<int64_t>{8, 16}, DataType::s8, 541, -128, 127));

    const QuantParams xq = qtensor(0.03f, 1);
    const TensorView ins[] = {with_quant_params(own[0].view, xq)};
    const HostTensor* owners[] = {&own[0]};

    NormAttributes attrs;
    attrs.type = NormType::L2Norm;
    attrs.axis = -1;
    attrs.output_dtype = DataType::f32;
    run_quant_op(norm_op(attrs),
                 std::span<const TensorView>(ins, 1),
                 std::span<const HostTensor* const>(owners, 1), QuantParams{}, 1e-4f,
                 "l2_norm quant");
}
// ============================================================
// Output epilogue — CPU/CUDA parity
// ============================================================

NNOPS_TEST(cuda_norm_epilogue_chain) {
    Epilogue ep;
    ep.qdq_scale = 0.1f;
    ep.qdq_zero_point = -3;
    ep.qdq_min = -128;
    ep.qdq_max = 127;
    ep.min_clip = -0.5f;
    ep.max_clip = 1.0f;
    ep.type = EpilogueActivateType::LeakyRelu;
    ep.alpha = 0.2f;

    NormCase c;
    c.epilogue = ep;
    c.type = NormType::LayerNorm;
    c.shape = {2, 4, 8};
    c.bias = true;
    run_case(c, "cuda_layer_norm epilogue chain");

    c = NormCase{};
    c.epilogue = ep;
    c.type = NormType::RMSNorm;
    c.shape = {3, 16};
    run_case(c, "cuda_rms_norm epilogue chain");

    c = NormCase{};
    c.epilogue = ep;
    c.type = NormType::L2Norm;
    c.shape = {2, 4, 8};
    run_case(c, "cuda_l2_norm epilogue chain");

    c = NormCase{};
    c.epilogue = ep;
    c.type = NormType::GroupNorm;
    c.shape = {2, 4, 3, 6};
    c.layout = TensorLayout::NHWC;
    c.groups = 2;
    run_case(c, "cuda_group_norm epilogue chain");

    c = NormCase{};
    c.epilogue = ep;
    c.type = NormType::BatchNorm;
    c.shape = {2, 3, 4, 8};
    c.layout = TensorLayout::NHWC;
    run_case(c, "cuda_batch_norm spatial epilogue chain");

    c = NormCase{};
    c.epilogue = ep;
    c.type = NormType::BatchNorm;
    c.shape = {2, 3, 4, 8};
    c.spatial = false;
    c.dense = true;
    c.add_to = true;
    run_case(c, "cuda_batch_norm nonspatial epilogue chain");
}

NNOPS_TEST(cuda_norm_epilogue_quant_stage) {
    float scales[8];
    int32_t zeros[8];
    for (int i = 0; i < 8; ++i) {
        scales[i] = 0.05f + 0.004f * static_cast<float>(i);
        zeros[i] = i - 4;
    }
    Epilogue ep;
    ep.type = EpilogueActivateType::Silu;
    ep.min_clip = -0.8f;
    ep.max_clip = 0.8f;
    ep.quant = EpilogueQuantType::Requantize;
    ep.quant_scales = scales;
    ep.quant_zero_points = zeros;
    ep.quant_param_count = 8;

    NormCase c;
    c.epilogue = ep;
    c.type = NormType::LayerNorm;
    c.shape = {2, 8};
    c.bias = true;
    run_case(c, "cuda_layer_norm epilogue quant stage");

    c = NormCase{};
    c.epilogue = ep;
    c.type = NormType::BatchNorm;
    c.shape = {2, 3, 4, 8};
    c.layout = TensorLayout::NHWC;
    run_case(c, "cuda_batch_norm epilogue quant stage");

    c = NormCase{};
    c.epilogue = ep;
    c.type = NormType::GroupNorm;
    c.shape = {2, 3, 4, 8};
    c.layout = TensorLayout::NHWC;
    c.groups = 4;
    run_case(c, "cuda_group_norm epilogue quant stage");

    // Dequantize stage, per-tensor fallback via count 1.
    Epilogue deq = ep;
    deq.quant = EpilogueQuantType::Dequantize;
    deq.quant_param_count = 1;
    deq.type = EpilogueActivateType::Relu;
    c = NormCase{};
    c.epilogue = deq;
    c.type = NormType::RMSNorm;
    c.shape = {3, 8};
    c.scalar_scale = true;
    run_case(c, "cuda_rms_norm epilogue dequantize stage");
}

NNOPS_TEST(cuda_norm_gated_modulated_epilogue) {
    // RMSNormGated + epilogue, compared CPU vs CUDA through the shared op path.
    const std::vector<int64_t> shape{1, 4, 8};
    NormAttributes attrs;
    attrs.type = NormType::RMSNorm;
    attrs.axis = -1;
    attrs.gate_activation = EpilogueActivateType::Silu;
    attrs.epilogue.type = EpilogueActivateType::Relu;
    attrs.epilogue.min_clip = -0.5f;
    attrs.epilogue.max_clip = 0.5f;
    attrs.epilogue.qdq_scale = 0.1f;
    attrs.epilogue.qdq_zero_point = 1;

    HostTensor x = make_host_random(shape, DataType::f32, false, 61, -1.0f, 1.0f);
    HostTensor w = make_host_random(std::vector<int64_t>{8}, DataType::f32, false, 62, -1.0f,
                                    1.0f);
    HostTensor g = make_host_random(shape, DataType::f32, false, 63, -2.0f, 2.0f);
    const HostTensor ins[] = {x, w, g};
    run_op_close(norm_op(attrs), ins, 2e-4f, 2e-4f, "cuda_rms_norm gated epilogue");
}

NNOPS_TEST(cuda_norm_quant_input_epilogue) {
    std::vector<HostTensor> own;
    own.push_back(make_host_int(std::vector<int64_t>{4, 32}, DataType::s8, 571, -128, 127));
    own.push_back(make_host_random(std::vector<int64_t>{32}, DataType::f32, false, 572, -1.0f,
                                   1.0f));
    own.push_back(make_host_random(std::vector<int64_t>{32}, DataType::f32, false, 573, -1.0f,
                                   1.0f));

    const QuantParams xq = qtensor(0.02f, -3);
    const QuantParams yq = qtensor(0.01f, 7);
    const TensorView ins[] = {with_quant_params(own[0].view, xq), own[1].view, own[2].view};
    const HostTensor* owners[] = {&own[0], &own[1], &own[2]};

    NormAttributes attrs;
    attrs.type = NormType::LayerNorm;
    attrs.axis = -1;
    attrs.output_dtype = DataType::f32;
    attrs.epilogue.type = EpilogueActivateType::HardSwish;
    attrs.epilogue.min_clip = -0.5f;
    attrs.epilogue.max_clip = 0.5f;
    run_quant_op(norm_op(attrs),
                 std::span<const TensorView>(ins, 3),
                 std::span<const HostTensor* const>(owners, 3), QuantParams{}, 2e-3f,
                 "layer_norm quant epilogue");
}

}  // namespace cuda_merged_merged_norm
#endif  // NNOPS_HAS_CUDA
