/// @file test_rope.cpp
/// @brief Unit tests for RoPE, checked against a scalar reference.
///
/// Covers the interleaved and split-half layouts, mRoPE sections with
/// per-section bases, 2-D through 4-D shapes, the f16 path, and the edge cases
/// (zero input, single position). The position offset and the four
/// long-context scaling modes (Linear, Dynamic NTK, YaRN, Llama3) are checked
/// against a scalar reference that spells the HuggingFace formulas out again,
/// and the offset also against the shift property (a one-row call at offset k
/// equals row k of a run starting at 0).

#include "nnops/ops/rope.hpp"
#include "ops/validate_api.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"

#include <algorithm>
#include <cmath>
#include <vector>
#include "nnops/nnops.hpp"
#include "nnops/ops/cast.hpp"   // not in the umbrella header
#include "nnops/ops/cumsum.hpp" // ditto
#include "nnops/ops/reduce.hpp"
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/topk.hpp"
#include "nnops/ops/pool1d.hpp" // not in the umbrella header
#include "common/cuda_test_helper.hpp"
#include <cstring>
#include <stdexcept>
#include <string>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_general_helpers.hpp"

using namespace nnops;

namespace {

RoPEInputs rope_inputs(std::span<const TensorView> in)
{
    RoPEInputs r;
    if (in.size() > 0) { r.input = in[0]; }
    if (in.size() > 1) { r.scale = in[1]; }
    if (in.size() > 2) { r.bias = in[2]; }
    if (in.size() > 3) { r.cos = in[3]; }
    if (in.size() > 4) { r.sin = in[4]; }
    if (in.size() > 5) { r.position_ids = in[5]; }
    return r;
}

std::vector<TensorDesc> rope_desc(std::span<const TensorDesc> inputs)
{
    TensorDesc out;
    if (!is_ok(rope_output_desc(inputs, out))) {
        return {};
    }
    return {out};
}

Status rope_run(const RoPEAttributes& attrs, TensorView& out,
                std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return rope(attrs, out, rope_inputs(inputs), ctx);
}

Status rope_run(const RoPEAttributes& attrs, std::span<TensorView> outs,
                std::span<const TensorView> inputs, const ComputeContext& ctx = {})
{
    return rope_run(attrs, outs[0], inputs, ctx);
}

}  // namespace


// ============================================================
// Helper: scalar RoPE reference
// ============================================================

static float rope_theta(int64_t pos, int64_t pair_idx, int64_t head_dim,
                        float base, bool interleaved) {
    float dim_f = static_cast<float>(head_dim);
    return static_cast<float>(pos) /
        std::pow(base, 2.0f * static_cast<float>(pair_idx) / dim_f);
}

static void compute_rope_ref(const float* x, float* y,
                              int64_t seq_len, int64_t head_dim,
                              float base, bool interleaved) {
    const int64_t half = head_dim / 2;
    for (int64_t pos = 0; pos < seq_len; ++pos) {
        if (interleaved) {
            for (int64_t d = 0; d < head_dim; d += 2) {
                int64_t pair_idx = d / 2;
                float theta = rope_theta(pos, pair_idx, head_dim, base, true);
                float cv = std::cos(theta);
                float sv = std::sin(theta);

                float x0 = x[pos * head_dim + d];
                float x1 = x[pos * head_dim + d + 1];
                y[pos * head_dim + d]     = x0 * cv - x1 * sv;
                y[pos * head_dim + d + 1] = x1 * cv + x0 * sv;
            }
        } else {
            for (int64_t d = 0; d < half; ++d) {
                int64_t pair_idx = d;
                float theta = rope_theta(pos, pair_idx, head_dim, base, false);
                float cv = std::cos(theta);
                float sv = std::sin(theta);

                float x0 = x[pos * head_dim + d];
                float x1 = x[pos * head_dim + d + half];
                y[pos * head_dim + d]        = x0 * cv - x1 * sv;
                y[pos * head_dim + d + half] = x1 * cv + x0 * sv;
            }
        }
    }
}

// ============================================================
// Helper: scalar reference for the offset and scaling modes
// ============================================================

struct RefScaling {
    RoPEScalingType type = RoPEScalingType::None;
    float factor = 1.0f;
    int64_t orig = 0;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
    float attention_factor = 0.0f;
    float l3_low = 1.0f;
    float l3_high = 4.0f;
};

static float ref_correction_dim(int64_t dim, float rotations, float base,
                                int64_t orig) {
    return static_cast<float>(dim)
         * std::log(static_cast<float>(orig) / (rotations * 6.283185307179586f))
         / (2.0f * std::log(base));
}

static float rope_theta_scaled(int64_t pos, int64_t pair, int64_t dim,
                               float base, int64_t run_end,
                               const RefScaling& s) {
    const float dim_f = static_cast<float>(dim);
    const float extrap = static_cast<float>(pos)
                       / std::pow(base, 2.0f * static_cast<float>(pair) / dim_f);

    if (s.type == RoPEScalingType::Linear) { return extrap / s.factor; }

    if (s.type == RoPEScalingType::Dynamic) {
        const double len = std::max(static_cast<double>(run_end),
                                    static_cast<double>(s.orig));
        const double mult = s.factor * len / static_cast<double>(s.orig)
                          - (static_cast<double>(s.factor) - 1.0);
        const double e = dim > 2 ? static_cast<double>(dim) / static_cast<double>(dim - 2)
                                 : 1.0;
        const double b = base * std::pow(mult, e);
        return static_cast<float>(static_cast<double>(pos)
               / std::pow(b, 2.0 * static_cast<double>(pair) / static_cast<double>(dim)));
    }

    if (s.type == RoPEScalingType::YaRN) {
        const float low = std::max(0.0f, std::floor(
            ref_correction_dim(dim, s.beta_fast, base, s.orig)));
        const float high = std::min(static_cast<float>(dim - 1), std::ceil(
            ref_correction_dim(dim, s.beta_slow, base, s.orig)));
        const float ramp = std::clamp(
            (static_cast<float>(pair) - low) / std::max(0.001f, high - low),
            0.0f, 1.0f);
        return (extrap / s.factor) * ramp + extrap * (1.0f - ramp);
    }

    if (s.type == RoPEScalingType::Llama3) {
        const float wavelen = 6.283185307179586f
            * std::pow(base, 2.0f * static_cast<float>(pair) / dim_f);
        const float low_w = static_cast<float>(s.orig) / s.l3_low;
        const float high_w = static_cast<float>(s.orig) / s.l3_high;
        if (wavelen > low_w) { return extrap / s.factor; }
        if (wavelen >= high_w) {
            const float smooth = std::clamp(
                (static_cast<float>(s.orig) / wavelen - s.l3_low)
                    / (s.l3_high - s.l3_low), 0.0f, 1.0f);
            return extrap * ((1.0f - smooth) / s.factor + smooth);
        }
    }

    return extrap;
}

static float ref_attention_magnitude(const RefScaling& s) {
    if (s.type != RoPEScalingType::YaRN) { return 1.0f; }
    if (s.attention_factor > 0.0f) { return s.attention_factor; }
    return s.factor > 1.0f ? 1.0f + 0.1f * std::log(s.factor) : 1.0f;
}

static void compute_rope_ref_scaled(const float* x, float* y,
                                    int64_t seq_len, int64_t head_dim,
                                    float base, bool interleaved,
                                    int64_t position_offset,
                                    const RefScaling& s,
                                    int64_t rotary_dim = -1,
                                    const float* gamma = nullptr,
                                    const float* beta = nullptr,
                                    float eps = 1e-5f) {
    if (rotary_dim < 0) { rotary_dim = head_dim; }
    const int64_t half = rotary_dim / 2;
    const int64_t run_end = position_offset + seq_len;
    const float magnitude = ref_attention_magnitude(s);
    std::vector<float> row_buf(static_cast<size_t>(head_dim));

    for (int64_t row = 0; row < seq_len; ++row) {
        const int64_t pos = position_offset + row;
        const float* src = x + row * head_dim;
        float* dst = y + row * head_dim;

        if (gamma) {
            float sum_sq = 0.0f;
            for (int64_t d = 0; d < head_dim; ++d) { sum_sq += src[d] * src[d]; }
            const float inv = 1.0f / std::sqrt(
                sum_sq / static_cast<float>(head_dim) + eps);
            for (int64_t d = 0; d < head_dim; ++d) {
                row_buf[static_cast<size_t>(d)] =
                    src[d] * inv * gamma[d] + (beta ? beta[d] : 0.0f);
            }
            src = row_buf.data();
        }

        // Lanes past rotary_dim pass through untouched.
        for (int64_t d = rotary_dim; d < head_dim; ++d) { dst[d] = src[d]; }

        const auto rotate = [&](int64_t pair, int64_t i0, int64_t i1) {
            const float theta = rope_theta_scaled(pos, pair, rotary_dim, base,
                                                  run_end, s);
            const float cv = std::cos(theta) * magnitude;
            const float sv = std::sin(theta) * magnitude;

            const float x0 = src[i0];
            const float x1 = src[i1];
            dst[i0] = x0 * cv - x1 * sv;
            dst[i1] = x1 * cv + x0 * sv;
        };
        for (int64_t d = 0; d < half; ++d) {
            if (interleaved) {
                rotate(d, 2 * d, 2 * d + 1);
            } else {
                rotate(d, d, d + half);
            }
        }
    }
}

// ============================================================
// Hand-verified small tests
// ============================================================

NNOPS_TEST(rope_simple_interleaved) {
    const int64_t shape[] = {2, 4};
    float x_data[] = {1.0f, 0.0f, 2.0f, 0.0f,
                      0.0f, 1.0f, 0.0f, 2.0f};

    TensorView x(shape, DataType::f32, x_data);

    RoPEAttributes attrs;
    attrs.base = 1.0f;
    attrs.interleaved = true;

    auto d_x = x.desc();
    const TensorDesc desc_arr[] = {d_x};
    auto descs = rope_desc(desc_arr);
    NNOPS_EXPECT_EQ(descs.size(), 1u);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(4));
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f32);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {x};
    rope_run(attrs, y, ins);

    // base=1.0, head_dim=4:
    //   pair 0: theta = pos / 1^(0/4) = pos
    //   pair 1: theta = pos / 1^(2/4) = pos
    // So both pairs rotate by angle = pos radians.
    // pos=0: cos(0)=1, sin(0)=0 → identity
    NNOPS_EXPECT_NEAR(out_buf[0], 1.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 0.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 2.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[3], 0.0f, 1e-5f);

    // pos=1: cos(1)≈0.5403, sin(1)≈0.8415
    float c = std::cos(1.0f);
    float s = std::sin(1.0f);
    float e4 = 0.0f * c - 1.0f * s;  // -s
    float e5 = 1.0f * c + 0.0f * s;  // c
    float e6 = 0.0f * c - 2.0f * s;  // -2s
    float e7 = 2.0f * c + 0.0f * s;  // 2c
    NNOPS_EXPECT_NEAR(out_buf[4], e4, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[5], e5, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[6], e6, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[7], e7, 1e-5f);
}

NNOPS_TEST(rope_simple_splithalf) {
    const int64_t shape[] = {1, 4};
    float x_data[] = {1.0f, 2.0f, 3.0f, 4.0f};

    TensorView x(shape, DataType::f32, x_data);

    RoPEAttributes attrs;
    attrs.base = 10000.0f;
    attrs.interleaved = false;

    auto d_x = x.desc();
    const TensorDesc desc_arr[] = {d_x};
    auto descs = rope_desc(desc_arr);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {x};
    rope_run(attrs, y, ins);

    // head_dim=4, half=2
    // pair 0 (d=0↔d=2): theta = 0 / 10000^(0/4) = 0, cos=1, sin=0
    // pair 1 (d=1↔d=3): theta = 0 / 10000^(2/4) = 0, cos=1, sin=0
    // pos=0 → identity
    NNOPS_EXPECT_NEAR(out_buf[0], 1.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 2.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 3.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[3], 4.0f, 1e-5f);
}

// ============================================================
// Compare against reference for random data
// ============================================================

NNOPS_TEST(rope_random_interleaved) {
    const int64_t seq_len = 8;
    const int64_t head_dim = 16;
    const int64_t shape[] = {seq_len, head_dim};
    const int N = seq_len * head_dim;

    auto [in_vec, in_view] = test::make_random_tensor(shape, -2.0f, 2.0f, 100);

    RoPEAttributes attrs;
    attrs.base = 10000.0f;
    attrs.interleaved = true;

    auto d_x = in_view.desc();
    const TensorDesc da[] = {d_x};
    auto descs = rope_desc(da);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {in_view};
    rope_run(attrs, y, ins);

    std::vector<float> ref(static_cast<size_t>(N), 0.0f);
    compute_rope_ref(in_vec.data(), ref.data(), seq_len, head_dim,
                     10000.0f, true);

    for (int i = 0; i < N; ++i) {
        NNOPS_EXPECT_NEAR(out_buf[i], ref[i], 1e-4f);
    }
}

NNOPS_TEST(rope_random_splithalf) {
    const int64_t seq_len = 8;
    const int64_t head_dim = 16;
    const int64_t shape[] = {seq_len, head_dim};
    const int N = seq_len * head_dim;

    auto [in_vec, in_view] = test::make_random_tensor(shape, -2.0f, 2.0f, 101);

    RoPEAttributes attrs;
    attrs.base = 10000.0f;
    attrs.interleaved = false;

    auto d_x = in_view.desc();
    const TensorDesc da[] = {d_x};
    auto descs = rope_desc(da);

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {in_view};
    rope_run(attrs, y, ins);

    std::vector<float> ref(static_cast<size_t>(N), 0.0f);
    compute_rope_ref(in_vec.data(), ref.data(), seq_len, head_dim,
                     10000.0f, false);

    for (int i = 0; i < N; ++i) {
        NNOPS_EXPECT_NEAR(out_buf[i], ref[i], 1e-4f);
    }
}

// ============================================================
// Multi-dimensional shapes
// ============================================================

NNOPS_TEST(rope_3d_batch) {
    const int64_t shape[] = {2, 3, 8};
    auto [in_vec, in_view] = test::make_random_tensor(shape, -2.0f, 2.0f, 102);

    RoPEAttributes attrs;
    attrs.base = 10000.0f;
    attrs.interleaved = true;

    auto d_x = in_view.desc();
    const TensorDesc da[] = {d_x};
    auto descs = rope_desc(da);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(3));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(3));
    NNOPS_EXPECT_EQ(descs[0].dims[2], int64_t(8));

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {in_view};
    rope_run(attrs, y, ins);

    // Only a finiteness check here; the rotation itself is covered by the
    // reference tests.
    for (int b = 0; b < 2; ++b) {
        for (int s = 0; s < 3; ++s) {
            for (int d = 0; d < 8; ++d) {
                int idx = b * (3 * 8) + s * 8 + d;
                NNOPS_EXPECT_TRUE(std::isfinite(out_buf[static_cast<size_t>(idx)]));
            }
        }
    }
}

NNOPS_TEST(rope_4d_multihead) {
    const int64_t shape[] = {2, 4, 3, 8};
    auto [in_vec, in_view] = test::make_random_tensor(shape, -2.0f, 2.0f, 103);

    RoPEAttributes attrs;
    attrs.base = 10000.0f;
    attrs.interleaved = false;

    auto d_x = in_view.desc();
    const TensorDesc da[] = {d_x};
    auto descs = rope_desc(da);
    NNOPS_EXPECT_EQ(descs[0].rank, int64_t(4));
    NNOPS_EXPECT_EQ(descs[0].dims[0], int64_t(2));
    NNOPS_EXPECT_EQ(descs[0].dims[1], int64_t(4));
    NNOPS_EXPECT_EQ(descs[0].dims[2], int64_t(3));
    NNOPS_EXPECT_EQ(descs[0].dims[3], int64_t(8));

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {in_view};
    rope_run(attrs, y, ins);

    std::vector<float> ref(static_cast<size_t>(2 * 4 * 3 * 8), 0.0f);
    for (int b = 0; b < 2; ++b) {
        for (int h = 0; h < 4; ++h) {
            compute_rope_ref(in_vec.data() + (b * 4 * 3 * 8 + h * 3 * 8),
                             ref.data()    + (b * 4 * 3 * 8 + h * 3 * 8),
                             3, 8, 10000.0f, false);
        }
    }
    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_NEAR(out_buf[i], ref[i], 1e-4f);
    }
}

NNOPS_TEST(rope_different_bases) {
    // 2 positions: pos=0 gives identity for all bases,
    // pos=1 gives visible rotation difference between base=1 and base=1000000.
    const int64_t shape[] = {2, 4};
    float x_data[] = {1.0f, 0.0f, 1.0f, 0.0f,
                      1.0f, 0.0f, 1.0f, 0.0f};

    TensorView x(shape, DataType::f32, x_data);

    // base=1.0: theta = pos, rotate by pos radians
    RoPEAttributes attrs1;
    attrs1.base = 1.0f;
    auto dx = x.desc();
    const TensorDesc da[] = {dx};
    auto d = rope_desc(da);

    std::vector<float> out1(static_cast<size_t>(d[0].numel()), 0.0f);
    auto y1 = test::make_channel_first(d[0], out1.data());
    const TensorView x_arr[] = {x};
    rope_run(attrs1, y1, x_arr);

    // base=1000000.0: pair 1's theta ≈ 0, so only that pair stays near-identity
    RoPEAttributes attrs2;
    attrs2.base = 1000000.0f;

    std::vector<float> out2(static_cast<size_t>(d[0].numel()), 0.0f);
    auto y2 = test::make_channel_first(d[0], out2.data());
    rope_run(attrs2, y2, x_arr);

    float diff = 0.0f;
    for (size_t i = 0; i < out1.size(); ++i) {
        diff += std::abs(out1[i] - out2[i]);
    }
    NNOPS_EXPECT_TRUE(diff > 0.1f);
}

// ============================================================
// mRoPE: multi-section with different bases
// ============================================================

NNOPS_TEST(mrope_two_sections_same_base) {
    // A single mRoPE section covering the whole head_dim should produce
    // the same result as standard RoPE (same section dim = same frequency formula).
    const int64_t shape[] = {2, 8};
    float x_data[] = {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f,
                      0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f};

    TensorView x(shape, DataType::f32, x_data);

    RoPEAttributes attrs;
    attrs.base = 10000.0f;
    attrs.interleaved = true;
    attrs.mrope_section_dims = {8};

    auto dx = x.desc();
    const TensorDesc da[] = {dx};
    auto d = rope_desc(da);
    std::vector<float> out_buf(static_cast<size_t>(d[0].numel()), 0.0f);
    auto y = test::make_channel_first(d[0], out_buf.data());
    const TensorView ins[] = {x};
    rope_run(attrs, y, ins);

    RoPEAttributes attrs_std;
    attrs_std.base = 10000.0f;
    attrs_std.interleaved = true;

    std::vector<float> out_std(static_cast<size_t>(d[0].numel()), 0.0f);
    auto y_std = test::make_channel_first(d[0], out_std.data());
    const TensorView ins2[] = {x};
    rope_run(attrs_std, y_std, ins2);

    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_NEAR(out_buf[i], out_std[i], 1e-5f);
    }
}

NNOPS_TEST(mrope_different_bases) {
    // One pair per section, each at exponent 0: theta = pos for either base.
    const int64_t shape[] = {1, 4};
    float x_data[] = {1.0f, 0.0f, 1.0f, 0.0f};

    TensorView x(shape, DataType::f32, x_data);

    RoPEAttributes attrs;
    attrs.base = 1.0f;  // fallback when mrope_section_bases is empty
    attrs.interleaved = true;
    attrs.mrope_section_dims = {2, 2};
    attrs.mrope_section_bases = {1.0f, 1000000.0f};

    auto dx = x.desc();
    const TensorDesc da[] = {dx};
    auto d = rope_desc(da);
    std::vector<float> out_buf(static_cast<size_t>(d[0].numel()), 0.0f);
    auto y = test::make_channel_first(d[0], out_buf.data());
    const TensorView ins[] = {x};
    rope_run(attrs, y, ins);

    // pos=0: cos=1, sin=0 → identity
    NNOPS_EXPECT_NEAR(out_buf[0], 1.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 0.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 1.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[3], 0.0f, 1e-5f);
}

// ============================================================
// Position offset and long-context scaling
// ============================================================

/// Rotate a random tensor and compare every element with the scalar reference.
/// `norm_scale` / `norm_bias` (head_dim wide) exercise the fused pre-norm.
static void check_rope_scaled(const RoPEAttributes& attrs,
                              std::initializer_list<int64_t> shape,
                              int64_t position_offset,
                              const RefScaling& scaling,
                              float tol = 1e-4f,
                              uint64_t seed = 200,
                              const std::vector<float>* norm_scale = nullptr,
                              const std::vector<float>* norm_bias = nullptr) {
    auto [in_vec, in_view] = test::make_random_tensor(shape, -2.0f, 2.0f, seed);

    auto d_x = in_view.desc();
    const TensorDesc da[] = {d_x};
    auto descs = rope_desc(da);

    const int64_t seq_len = d_x.dims[static_cast<size_t>(d_x.rank) - 2];
    const int64_t head_dim = d_x.dims[static_cast<size_t>(d_x.rank) - 1];

    // Copies, because a TensorView holds a mutable pointer into the buffer.
    std::vector<float> scale_copy;
    std::vector<float> bias_copy;
    std::vector<TensorView> ins;
    ins.push_back(in_view);
    if (norm_scale) {
        scale_copy = *norm_scale;
        const int64_t g_shape[] = {head_dim};
        ins.emplace_back(g_shape, DataType::f32, scale_copy.data());
    }
    if (norm_bias) {
        bias_copy = *norm_bias;
        const int64_t b_shape[] = {head_dim};
        ins.emplace_back(b_shape, DataType::f32, bias_copy.data());
    }

    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());
    rope_run(attrs, y, ins);

    const int64_t stride = seq_len * head_dim;
    const int64_t outer = static_cast<int64_t>(in_vec.size()) / stride;
    const int64_t rotary_dim = attrs.rotary_dim > 0 ? attrs.rotary_dim : head_dim;

    std::vector<float> ref(out_buf.size(), 0.0f);
    for (int64_t o = 0; o < outer; ++o) {
        compute_rope_ref_scaled(in_vec.data() + o * stride,
                                ref.data() + o * stride,
                                seq_len, head_dim, attrs.base,
                                attrs.interleaved, position_offset, scaling,
                                rotary_dim,
                                norm_scale ? scale_copy.data() : nullptr,
                                norm_bias ? bias_copy.data() : nullptr,
                                attrs.norm_epsilon);
    }
    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_NEAR(out_buf[i], ref[i], tol);
    }
}

NNOPS_TEST(rope_position_offset_matches_ref) {
    RoPEAttributes attrs;
    attrs.position_offset = 1023;

    check_rope_scaled(attrs, {2, 5, 16}, 1023, RefScaling{});
}

NNOPS_TEST(rope_position_ids_per_batch) {
    // Each batch rotates at its own first-row position: [B, S, D] with the
    // int64 [B] position_ids input, so element (b, row) sits at ids[b] + row.
    const int64_t B = 3, S = 5, D = 16;
    const int64_t shape[] = {B, S, D};
    auto [in_vec, in_view] = test::make_random_tensor(shape, -2.0f, 2.0f, 401);

    RoPEAttributes attrs;
    attrs.position_offset = 1000;   // overridden by the input
    std::vector<int64_t> ids = {7, 0, 128};

    const TensorDesc da[] = {in_view.desc()};
    auto descs = rope_desc(da);
    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());

    TensorView pos_view(std::vector<int64_t>{B}, DataType::s64, ids.data());
    std::vector<TensorView> ins = {in_view};
    for (int i = 0; i < 4; ++i) { ins.push_back(TensorView{}); }   // [1]..[4]
    ins.push_back(pos_view);                                       // [5]
    NNOPS_EXPECT_TRUE(rope_run(attrs, y, ins) == Status::ok);

    std::vector<float> ref(out_buf.size(), 0.0f);
    const int64_t stride = S * D;
    for (int64_t b = 0; b < B; ++b) {
        compute_rope_ref_scaled(in_vec.data() + b * stride, ref.data() + b * stride, S, D,
                                attrs.base, attrs.interleaved, ids[static_cast<size_t>(b)],
                                RefScaling{});
    }
    for (size_t i = 0; i < out_buf.size(); ++i) { NNOPS_EXPECT_NEAR(out_buf[i], ref[i], 1e-4f); }

    // Equal ids are the scalar path: the two calls agree element for element.
    RoPEAttributes scalar;
    scalar.position_offset = 42;
    std::vector<float> scalar_buf(out_buf.size(), 0.0f);
    auto sy = test::make_channel_first(descs[0], scalar_buf.data());
    const TensorView s_ins[] = {in_view};
    NNOPS_EXPECT_TRUE(rope_run(scalar, sy, s_ins) == Status::ok);

    std::vector<int64_t> same = {42, 42, 42};
    TensorView same_view(std::vector<int64_t>{B}, DataType::s64, same.data());
    std::vector<TensorView> same_ins = {in_view};
    for (int i = 0; i < 4; ++i) { same_ins.push_back(TensorView{}); }
    same_ins.push_back(same_view);
    std::vector<float> ids_buf(out_buf.size(), 0.0f);
    auto iy = test::make_channel_first(descs[0], ids_buf.data());
    NNOPS_EXPECT_TRUE(rope_run(attrs, iy, same_ins) == Status::ok);
    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_NEAR(ids_buf[i], scalar_buf[i], 1e-6f);
    }

    // A rank-2 [S, D] input takes a one-element vector.
    const int64_t flat[] = {4, 8};
    auto [fv, fview] = test::make_random_tensor(flat, -2.0f, 2.0f, 402);
    std::vector<int64_t> one = {9};
    TensorView one_view(std::vector<int64_t>{1}, DataType::s64, one.data());
    std::vector<TensorView> f_ins = {fview};
    for (int i = 0; i < 4; ++i) { f_ins.push_back(TensorView{}); }
    f_ins.push_back(one_view);
    RoPEAttributes f_attrs;
    const TensorDesc fda[] = {fview.desc()};
    auto fdescs = rope_desc(fda);
    std::vector<float> f_buf(static_cast<size_t>(fdescs[0].numel()), 0.0f);
    auto fy = test::make_channel_first(fdescs[0], f_buf.data());
    NNOPS_EXPECT_TRUE(rope_run(f_attrs, fy, f_ins) == Status::ok);
    std::vector<float> f_ref(f_buf.size(), 0.0f);
    compute_rope_ref_scaled(fv.data(), f_ref.data(), 4, 8, f_attrs.base, f_attrs.interleaved,
                            9, RefScaling{});
    for (size_t i = 0; i < f_buf.size(); ++i) { NNOPS_EXPECT_NEAR(f_buf[i], f_ref[i], 1e-4f); }
}

NNOPS_TEST(rope_position_offset_row_shift) {
    // A one-row call at offset k must equal row k of a run starting at 0.
    const int64_t run_shape[] = {9, 8};
    auto [run_vec, run_view] = test::make_random_tensor(run_shape, -2.0f, 2.0f, 301);

    RoPEAttributes run_attrs;
    auto d_run = run_view.desc();
    const TensorDesc run_da[] = {d_run};
    auto run_desc = rope_desc(run_da);
    std::vector<float> run_out(static_cast<size_t>(run_desc[0].numel()), 0.0f);
    auto run_y = test::make_channel_first(run_desc[0], run_out.data());
    const TensorView run_ins[] = {run_view};
    rope_run(run_attrs, run_y, run_ins);

    const int64_t row_shape[] = {1, 8};
    const int64_t row = 6;
    std::vector<float> row_in(run_vec.begin() + row * 8, run_vec.begin() + row * 8 + 8);

    TensorView row_view(row_shape, DataType::f32, row_in.data());
    RoPEAttributes row_attrs;
    row_attrs.position_offset = row;
    auto d_row = row_view.desc();
    const TensorDesc row_da[] = {d_row};
    auto row_desc = rope_desc(row_da);
    std::vector<float> row_out(static_cast<size_t>(row_desc[0].numel()), 0.0f);
    auto row_y = test::make_channel_first(row_desc[0], row_out.data());
    const TensorView row_ins[] = {row_view};
    rope_run(row_attrs, row_y, row_ins);

    for (int64_t d = 0; d < 8; ++d) {
        NNOPS_EXPECT_NEAR(row_out[static_cast<size_t>(d)],
                          run_out[static_cast<size_t>(row * 8 + d)], 1e-5f);
    }
}

NNOPS_TEST(rope_linear_scaling) {
    RoPEAttributes attrs;
    attrs.scaling_type = RoPEScalingType::Linear;
    attrs.scaling_factor = 4.0f;

    RefScaling ref;
    ref.type = RoPEScalingType::Linear;
    ref.factor = 4.0f;

    check_rope_scaled(attrs, {6, 16}, 0, ref);
}

NNOPS_TEST(rope_dynamic_ntk) {
    RoPEAttributes attrs;
    attrs.scaling_type = RoPEScalingType::Dynamic;
    attrs.scaling_factor = 8.0f;
    attrs.original_max_position = 16;

    RefScaling ref;
    ref.type = RoPEScalingType::Dynamic;
    ref.factor = 8.0f;
    ref.orig = 16;

    // The run reaches position 31, past the original 16, so the base grows.
    check_rope_scaled(attrs, {32, 16}, 0, ref);
}

NNOPS_TEST(rope_dynamic_ntk_short_run_keeps_base) {
    // A run ending below original_max_position must rotate exactly like
    // unscaled RoPE.
    RoPEAttributes scaled;
    scaled.scaling_type = RoPEScalingType::Dynamic;
    scaled.scaling_factor = 8.0f;
    scaled.original_max_position = 64;

    check_rope_scaled(scaled, {8, 16}, 0, RefScaling{});
}

NNOPS_TEST(rope_yarn) {
    RoPEAttributes attrs;
    attrs.scaling_type = RoPEScalingType::YaRN;
    attrs.scaling_factor = 4.0f;
    attrs.original_max_position = 16;
    attrs.yarn_beta_fast = 32.0f;
    attrs.yarn_beta_slow = 1.0f;

    RefScaling ref;
    ref.type = RoPEScalingType::YaRN;
    ref.factor = 4.0f;
    ref.orig = 16;

    check_rope_scaled(attrs, {32, 32}, 0, ref);
}

NNOPS_TEST(rope_yarn_explicit_attention_factor) {
    RoPEAttributes attrs;
    attrs.scaling_type = RoPEScalingType::YaRN;
    attrs.scaling_factor = 4.0f;
    attrs.original_max_position = 16;
    attrs.attention_factor = 0.707f;

    RefScaling ref;
    ref.type = RoPEScalingType::YaRN;
    ref.factor = 4.0f;
    ref.orig = 16;
    ref.attention_factor = 0.707f;

    check_rope_scaled(attrs, {16, 16}, 0, ref);
}

NNOPS_TEST(rope_llama3_scaling) {
    RoPEAttributes attrs;
    attrs.scaling_type = RoPEScalingType::Llama3;
    attrs.scaling_factor = 8.0f;
    attrs.original_max_position = 64;
    attrs.llama3_low_freq_factor = 1.0f;
    attrs.llama3_high_freq_factor = 4.0f;

    RefScaling ref;
    ref.type = RoPEScalingType::Llama3;
    ref.factor = 8.0f;
    ref.orig = 64;

    // base 10000 over 32 dims sweeps the wavelengths across both band edges
    // (2*pi at pair 0, ~600 at pair 15), so all three regions are covered.
    check_rope_scaled(attrs, {16, 32}, 0, ref);
}

NNOPS_TEST(rope_scaling_with_offset) {
    // The chunked-decode shape: one new token at a real position well past the
    // pretraining window, with YaRN active.
    RoPEAttributes attrs;
    attrs.position_offset = 4096;
    attrs.scaling_type = RoPEScalingType::YaRN;
    attrs.scaling_factor = 8.0f;
    attrs.original_max_position = 1024;

    RefScaling ref;
    ref.type = RoPEScalingType::YaRN;
    ref.factor = 8.0f;
    ref.orig = 1024;

    check_rope_scaled(attrs, {2, 2, 32}, 4096, ref);
}

NNOPS_TEST(rope_mrope_with_offset) {
    // One mRoPE section over the whole head is plain RoPE, so the offset must
    // reach the sectioned table build too.
    RoPEAttributes attrs;
    attrs.position_offset = 77;
    attrs.mrope_section_dims = {16};

    check_rope_scaled(attrs, {3, 16}, 77, RefScaling{});
}

// ============================================================
// Partial rotary and the fused Q/K norm
// ============================================================

NNOPS_TEST(rope_partial_rotary_splithalf) {
    // half = rotary_dim/2, so the pairs live inside [0, 16); lanes 16..31 copy.
    RoPEAttributes attrs;
    attrs.interleaved = false;
    attrs.rotary_dim = 16;

    check_rope_scaled(attrs, {4, 3, 32}, 0, RefScaling{});
}

NNOPS_TEST(rope_partial_rotary_interleaved) {
    RoPEAttributes attrs;
    attrs.interleaved = true;
    attrs.rotary_dim = 16;

    check_rope_scaled(attrs, {8, 32}, 0, RefScaling{});
}

NNOPS_TEST(rope_partial_rotary_with_yarn_offset) {
    // The chunked-decode shape, rotating only a prefix of each head.
    RoPEAttributes attrs;
    attrs.rotary_dim = 32;
    attrs.position_offset = 512;
    attrs.scaling_type = RoPEScalingType::YaRN;
    attrs.scaling_factor = 8.0f;
    attrs.original_max_position = 1024;

    RefScaling ref;
    ref.type = RoPEScalingType::YaRN;
    ref.factor = 8.0f;
    ref.orig = 1024;

    check_rope_scaled(attrs, {2, 2, 64}, 512, ref);
}

NNOPS_TEST(rope_mrope_section_covers_rotary_dim_only) {
    // The section sum must equal rotary_dim, not head_dim — the tail is not
    // part of any section.
    RoPEAttributes attrs;
    attrs.rotary_dim = 16;
    attrs.mrope_section_dims = {16};

    check_rope_scaled(attrs, {3, 32}, 0, RefScaling{});
}

NNOPS_TEST(rope_active_rotary_pairs) {
    // Gemma 4 proportional RoPE: pairs past active_rotary_pairs keep theta=0
    // (cos=1, sin=0) while the rotary_dim denominator is unchanged.
    const int64_t S = 4, D = 8;
    auto [in_vec, in_view] = test::make_random_tensor({S, D}, -2.0f, 2.0f, 501);
    RoPEAttributes attrs;
    attrs.interleaved = false;
    attrs.rotary_dim = 8;
    attrs.active_rotary_pairs = 2;
    attrs.base = 10000.0f;

    const TensorDesc da[] = {in_view.desc()};
    auto descs = rope_desc(da);
    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {in_view};
    NNOPS_EXPECT_TRUE(rope_run(attrs, y, ins) == Status::ok);

    const int64_t half = D / 2;
    for (int64_t pos = 0; pos < S; ++pos) {
        for (int64_t p = 0; p < half; ++p) {
            const float x0 = in_vec[static_cast<size_t>(pos * D + p)];
            const float x1 = in_vec[static_cast<size_t>(pos * D + p + half)];
            float y0 = x0, y1 = x1;
            if (p < attrs.active_rotary_pairs) {
                const float theta = static_cast<float>(pos) /
                    std::pow(attrs.base, 2.0f * static_cast<float>(p) /
                                              static_cast<float>(attrs.rotary_dim));
                y0 = x0 * std::cos(theta) - x1 * std::sin(theta);
                y1 = x1 * std::cos(theta) + x0 * std::sin(theta);
            }
            NNOPS_EXPECT_NEAR(out_buf[static_cast<size_t>(pos * D + p)], y0, 1e-4f);
            NNOPS_EXPECT_NEAR(out_buf[static_cast<size_t>(pos * D + p + half)], y1, 1e-4f);
        }
    }
}

NNOPS_TEST(rope_longrope_factors) {
    // MiniCPM3 LongRoPE: each pair's wavelength ratio is multiplied by its
    // per-pair factor on top of the plain base^(2p/rotary_dim).
    const int64_t S = 3, D = 8;
    auto [in_vec, in_view] = test::make_random_tensor({S, D}, -2.0f, 2.0f, 503);
    RoPEAttributes attrs;
    attrs.interleaved = false;
    attrs.rotary_dim = 8;
    attrs.base = 10000.0f;
    attrs.inv_freq_factors = {1.5f, 0.5f, 2.0f, 0.75f};

    const TensorDesc da[] = {in_view.desc()};
    auto descs = rope_desc(da);
    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {in_view};
    NNOPS_EXPECT_TRUE(rope_run(attrs, y, ins) == Status::ok);

    const int64_t half = D / 2;
    for (int64_t pos = 0; pos < S; ++pos) {
        for (int64_t p = 0; p < half; ++p) {
            const float ratio =
                std::pow(attrs.base, 2.0f * static_cast<float>(p) /
                                         static_cast<float>(attrs.rotary_dim)) *
                attrs.inv_freq_factors[static_cast<size_t>(p)];
            const float theta = static_cast<float>(pos) / ratio;
            const float x0 = in_vec[static_cast<size_t>(pos * D + p)];
            const float x1 = in_vec[static_cast<size_t>(pos * D + p + half)];
            const float y0 = x0 * std::cos(theta) - x1 * std::sin(theta);
            const float y1 = x1 * std::cos(theta) + x0 * std::sin(theta);
            NNOPS_EXPECT_NEAR(out_buf[static_cast<size_t>(pos * D + p)], y0, 1e-4f);
            NNOPS_EXPECT_NEAR(out_buf[static_cast<size_t>(pos * D + p + half)], y1, 1e-4f);
        }
    }
}

NNOPS_TEST(rope_fused_qk_norm) {
    RoPEAttributes attrs;
    attrs.interleaved = false;
    attrs.rotary_dim = 16;
    attrs.norm_epsilon = 1e-6f;

    const int64_t head_dim = 32;
    std::vector<float> gamma(static_cast<size_t>(head_dim));
    std::vector<float> beta(static_cast<size_t>(head_dim));
    for (int64_t d = 0; d < head_dim; ++d) {
        gamma[static_cast<size_t>(d)] = 0.5f + 0.05f * static_cast<float>(d % 7);
        beta[static_cast<size_t>(d)]  = -0.1f + 0.01f * static_cast<float>(d % 5);
    }

    check_rope_scaled(attrs, {4, head_dim}, 0, RefScaling{},
                      1e-4f, 401, &gamma, &beta);
}

NNOPS_TEST(rope_fused_qk_norm_no_bias) {
    RoPEAttributes attrs;
    attrs.interleaved = true;

    const int64_t head_dim = 16;
    std::vector<float> gamma(static_cast<size_t>(head_dim));
    for (int64_t d = 0; d < head_dim; ++d) {
        gamma[static_cast<size_t>(d)] = 0.5f + 0.05f * static_cast<float>(d % 7);
    }

    check_rope_scaled(attrs, {6, head_dim}, 0, RefScaling{},
                      1e-4f, 402, &gamma, nullptr);
}

NNOPS_TEST(rope_fused_qk_norm_f16) {
    const int64_t seq_len = 4;
    const int64_t head_dim = 32;
    const int64_t shape[] = {seq_len, head_dim};
    const int64_t vec_shape[] = {head_dim};
    const int N = static_cast<int>(seq_len * head_dim);

    auto [f32_vec, _] = test::make_random_tensor(shape, -2.0f, 2.0f, 403);
    auto [gamma_vec, __] = test::make_random_tensor(vec_shape, 0.5f, 1.5f, 404);
    auto [beta_vec, ___] = test::make_random_tensor(vec_shape, -0.5f, 0.5f, 405);

    auto x16 = test::f32_to_f16(f32_vec);
    auto g16 = test::f32_to_f16(gamma_vec);
    auto b16 = test::f32_to_f16(beta_vec);

    TensorView x(shape, DataType::f16, x16.data());
    TensorView g(vec_shape, DataType::f16, g16.data());
    TensorView b(vec_shape, DataType::f16, b16.data());

    RoPEAttributes attrs;
    attrs.interleaved = false;
    attrs.rotary_dim = 16;
    attrs.norm_epsilon = 1e-6f;

    auto d_x = x.desc();
    const TensorDesc da[] = {d_x};
    auto descs = rope_desc(da);

    std::vector<nnops::backend::cpu::half> out_buf(static_cast<size_t>(descs[0].numel()));
    auto y = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {x, g, b};
    rope_run(attrs, y, ins);

    std::vector<float> ref(static_cast<size_t>(N), 0.0f);
    compute_rope_ref_scaled(f32_vec.data(), ref.data(), seq_len, head_dim,
                            10000.0f, false, 0, RefScaling{},
                            attrs.rotary_dim, gamma_vec.data(), beta_vec.data(),
                            attrs.norm_epsilon);

    for (int i = 0; i < N; ++i) {
        const float result = simd::s_load(&out_buf[static_cast<size_t>(i)]);
        NNOPS_EXPECT_TRUE(std::isfinite(result));
        NNOPS_EXPECT_NEAR(result, ref[static_cast<size_t>(i)], 5e-2f);
    }
}

NNOPS_TEST(rope_partial_rotary_validation) {
    const int64_t shape[] = {2, 16};
    float x_data[32] = {};
    TensorView x(shape, DataType::f32, x_data);
    auto d_x = x.desc();
    const TensorDesc ins[] = {d_x};
    const TensorDesc outs[] = {d_x};

    RoPEAttributes odd_dim;
    odd_dim.rotary_dim = 7;
    NNOPS_EXPECT_TRUE(rope_validate(odd_dim, ins, outs)
                      == Status::invalid_argument);

    RoPEAttributes too_wide;
    too_wide.rotary_dim = 18;
    NNOPS_EXPECT_TRUE(rope_validate(too_wide, ins, outs)
                      == Status::invalid_argument);

    // mRoPE sections partition rotary_dim, so a sum equal to head_dim is wrong
    // once a tail is left unrotated.
    RoPEAttributes sections_overflow;
    sections_overflow.rotary_dim = 8;
    sections_overflow.mrope_section_dims = {16};
    NNOPS_EXPECT_TRUE(rope_validate(sections_overflow, ins, outs) == Status::invalid_argument);

    RoPEAttributes sections_ok;
    sections_ok.rotary_dim = 8;
    sections_ok.mrope_section_dims = {4, 4};
    NNOPS_EXPECT_TRUE(rope_validate(sections_ok, ins, outs)
                      == Status::ok);

    RoPEAttributes active_too_many;
    active_too_many.rotary_dim = 8;
    active_too_many.active_rotary_pairs = 5;
    NNOPS_EXPECT_TRUE(rope_validate(active_too_many, ins, outs) == Status::invalid_argument);

    RoPEAttributes bad_factors;
    bad_factors.rotary_dim = 8;
    bad_factors.inv_freq_factors = {1.0f, 1.0f, 1.0f};
    NNOPS_EXPECT_TRUE(rope_validate(bad_factors, ins, outs) == Status::invalid_argument);

    RoPEAttributes good_factors;
    good_factors.rotary_dim = 8;
    good_factors.active_rotary_pairs = 2;
    good_factors.inv_freq_factors = {1.0f, 1.0f, 1.0f, 1.0f};
    NNOPS_EXPECT_TRUE(rope_validate(good_factors, ins, outs) == Status::ok);

    RoPEAttributes bad_eps;
    bad_eps.norm_epsilon = 0.0f;
    NNOPS_EXPECT_TRUE(rope_validate(bad_eps, ins, outs)
                      == Status::invalid_argument);

    // The fused norm vectors are head_dim wide and share X's dtype.
    const int64_t short_shape[] = {8};
    float g_data[8] = {};
    TensorView g_short(short_shape, DataType::f32, g_data);
    auto d_g = g_short.desc();
    const TensorDesc bad_ins[] = {d_x, d_g};
    NNOPS_EXPECT_TRUE(rope_validate(RoPEAttributes{}, bad_ins, outs) == Status::invalid_argument);

    const int64_t full_shape[] = {16};
    float g_full[16] = {};
    TensorView g_full_view(full_shape, DataType::f32, g_full);
    auto d_gf = g_full_view.desc();
    const TensorDesc good_ins[] = {d_x, d_gf};
    NNOPS_EXPECT_TRUE(rope_validate(RoPEAttributes{}, good_ins, outs) == Status::ok);
}

NNOPS_TEST(rope_scaling_validation) {
    const int64_t shape[] = {2, 8};
    float x_data[16] = {};
    TensorView x(shape, DataType::f32, x_data);
    auto d_x = x.desc();
    const TensorDesc ins[] = {d_x};
    const TensorDesc outs[] = {d_x};

    RoPEAttributes dynamic_no_orig;
    dynamic_no_orig.scaling_type = RoPEScalingType::Dynamic;
    NNOPS_EXPECT_TRUE(rope_validate(dynamic_no_orig, ins, outs)
                      == Status::invalid_argument);

    RoPEAttributes zero_factor;
    zero_factor.scaling_type = RoPEScalingType::Linear;
    zero_factor.scaling_factor = 0.0f;
    NNOPS_EXPECT_TRUE(rope_validate(zero_factor, ins, outs)
                      == Status::invalid_argument);

    RoPEAttributes negative_offset;
    negative_offset.position_offset = -1;
    NNOPS_EXPECT_TRUE(rope_validate(negative_offset, ins, outs)
                      == Status::invalid_argument);

    RoPEAttributes inverted_bands;
    inverted_bands.scaling_type = RoPEScalingType::Llama3;
    inverted_bands.original_max_position = 128;
    inverted_bands.llama3_low_freq_factor = 4.0f;
    inverted_bands.llama3_high_freq_factor = 4.0f;
    NNOPS_EXPECT_TRUE(rope_validate(inverted_bands, ins, outs)
                      == Status::invalid_argument);

    RoPEAttributes valid_yarn;
    valid_yarn.scaling_type = RoPEScalingType::YaRN;
    valid_yarn.scaling_factor = 2.0f;
    valid_yarn.original_max_position = 128;
    NNOPS_EXPECT_TRUE(rope_validate(valid_yarn, ins, outs)
                      == Status::ok);
}

// ============================================================
// Edge cases
// ============================================================

NNOPS_TEST(rope_zero_input) {
    const int64_t shape[] = {1, 4};
    float x_data[] = {0.0f, 0.0f, 0.0f, 0.0f};

    TensorView x(shape, DataType::f32, x_data);

    RoPEAttributes attrs;

    auto dx = x.desc();
    const TensorDesc da[] = {dx};
    auto d = rope_desc(da);
    std::vector<float> out_buf(static_cast<size_t>(d[0].numel()), 0.0f);
    auto y = test::make_channel_first(d[0], out_buf.data());
    const TensorView ins[] = {x};
    rope_run(attrs, y, ins);

    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_NEAR(out_buf[i], 0.0f, 1e-6f);
    }
}

NNOPS_TEST(rope_single_position) {
    const int64_t shape[] = {1, 8};
    float x_data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};

    TensorView x(shape, DataType::f32, x_data);

    RoPEAttributes attrs;

    auto dx = x.desc();
    const TensorDesc da[] = {dx};
    auto d = rope_desc(da);
    std::vector<float> out_buf(static_cast<size_t>(d[0].numel()), 0.0f);
    auto y = test::make_channel_first(d[0], out_buf.data());
    const TensorView ins[] = {x};
    rope_run(attrs, y, ins);

    // pos=0 → identity
    for (int i = 0; i < 8; ++i) {
        NNOPS_EXPECT_NEAR(out_buf[static_cast<size_t>(i)], x_data[i], 1e-5f);
    }
}

NNOPS_TEST(rope_large_head_dim) {
    const int64_t shape[] = {2, 64};
    auto [in_vec, in_view] = test::make_random_tensor(shape, -2.0f, 2.0f, 105);

    RoPEAttributes attrs;
    attrs.interleaved = false;

    auto dx = in_view.desc();
    const TensorDesc da[] = {dx};
    auto d = rope_desc(da);
    std::vector<float> out_buf(static_cast<size_t>(d[0].numel()), 0.0f);
    auto y = test::make_channel_first(d[0], out_buf.data());
    const TensorView ins[] = {in_view};
    rope_run(attrs, y, ins);

    std::vector<float> ref(static_cast<size_t>(2 * 64), 0.0f);
    compute_rope_ref(in_vec.data(), ref.data(), 2, 64, 10000.0f, false);

    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_NEAR(out_buf[i], ref[i], 1e-4f);
    }
}

NNOPS_TEST(rope_class_api) {
    const int64_t shape[] = {1, 4};
    float x_data[] = {1.0f, 0.0f, 2.0f, 0.0f};
    float out_data[4] = {};

    TensorView x(shape, DataType::f32, x_data);
    TensorView y(shape, DataType::f32, out_data);

    RoPEAttributes attrs;
    attrs.base = 1.0f;
    ComputeContext ctx;
    ctx.backend = Backend::CPU;

    const TensorView ins[] = {x};
    rope_run(attrs, y, ins, ctx);

    // pos=0 → identity
    NNOPS_EXPECT_NEAR(out_data[0], 1.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_data[1], 0.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_data[2], 2.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_data[3], 0.0f, 1e-5f);
}

NNOPS_TEST(rope_random_interleaved_f16) {
    const int64_t seq_len = 6;
    const int64_t head_dim = 16;
    const int64_t shape[] = {seq_len, head_dim};
    const int N = seq_len * head_dim;

    auto [f32_vec, _] = test::make_random_tensor(shape, -2.0f, 2.0f, 1000);
    auto f16_vec = test::f32_to_f16(f32_vec);

    TensorView x(shape, DataType::f16, f16_vec.data());

    RoPEAttributes attrs;
    attrs.base = 10000.0f;
    attrs.interleaved = true;

    auto d_x = x.desc();
    const TensorDesc da[] = {d_x};
    auto descs = rope_desc(da);

    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);

    std::vector<nnops::backend::cpu::half> out_buf(static_cast<size_t>(descs[0].numel()));
    auto y = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {x};
    rope_run(attrs, y, ins);

    std::vector<float> ref(static_cast<size_t>(N), 0.0f);
    compute_rope_ref(f32_vec.data(), ref.data(), seq_len, head_dim,
                     10000.0f, true);

    for (int i = 0; i < N; ++i) {
        float result = simd::s_load(&out_buf[i]);
        NNOPS_EXPECT_TRUE(std::isfinite(result));
        NNOPS_EXPECT_NEAR(result, ref[i], 5e-2f);
    }
}

// ============================================================
// Caller-supplied cos/sin tables
// ============================================================

/// Rotation driven by an explicit table pair: the same pairs the computed
/// route uses — (2p, 2p+1) interleaved, (p, p+half) split-half — with the
/// angles whatever the caller encoded. Lanes past rotary_dim copy through.
static void rotate_with_tables(const float* x, float* y,
                               int64_t seq_len, int64_t outer,
                               int64_t head_dim, int64_t rotary_dim,
                               bool interleaved,
                               const std::vector<float>& cos_t,
                               const std::vector<float>& sin_t,
                               const float* gamma = nullptr,
                               const float* beta = nullptr,
                               float eps = 1e-5f) {
    const int64_t half = rotary_dim / 2;
    std::vector<float> row_buf(static_cast<size_t>(head_dim));

    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t pos = 0; pos < seq_len; ++pos) {
            const int64_t r = o * seq_len + pos;
            const float* src = x + r * head_dim;
            float* dst = y + r * head_dim;

            if (gamma) {
                // The fused pre-norm the operator applies before the rotation.
                float sum_sq = 0.0f;
                for (int64_t d = 0; d < head_dim; ++d) { sum_sq += src[d] * src[d]; }
                const float inv = 1.0f / std::sqrt(
                    sum_sq / static_cast<float>(head_dim) + eps);
                for (int64_t d = 0; d < head_dim; ++d) {
                    row_buf[static_cast<size_t>(d)] =
                        src[d] * inv * gamma[d] + (beta ? beta[d] : 0.0f);
                }
                src = row_buf.data();
            }

            for (int64_t d = 0; d < head_dim; ++d) { dst[d] = src[d]; }
            for (int64_t p = 0; p < half; ++p) {
                const float c = cos_t[static_cast<size_t>(pos * half + p)];
                const float s = sin_t[static_cast<size_t>(pos * half + p)];
                const int64_t i0 = interleaved ? 2 * p : p;
                const int64_t i1 = interleaved ? 2 * p + 1 : p + half;
                dst[i0] = src[i0] * c - src[i1] * s;
                dst[i1] = src[i1] * c + src[i0] * s;
            }
        }
    }
}

/// The tables themselves: an axial 2D-style schedule, deliberately unlike any
/// base/factor formula the computed route can produce.
static void build_axial_tables(int64_t seq_len, int64_t half,
                               std::vector<float>& cos_t,
                               std::vector<float>& sin_t) {
    cos_t.resize(static_cast<size_t>(seq_len * half));
    sin_t.resize(static_cast<size_t>(seq_len * half));
    for (int64_t pos = 0; pos < seq_len; ++pos) {
        for (int64_t p = 0; p < half; ++p) {
            const float theta = 0.37f * static_cast<float>(pos)
                              * (1.0f + 0.25f * static_cast<float>(p))
                              + 0.11f * static_cast<float>(p % 3);
            cos_t[static_cast<size_t>(pos * half + p)] = std::cos(theta);
            sin_t[static_cast<size_t>(pos * half + p)] = std::sin(theta);
        }
    }
}

// A caller-supplied pair replaces the angle computation: every table row is
// consumed in order, so base, position_offset and the scaling types are dead
// settings on this route. The slots after the activation may be left empty, so
// the pair does not force a dummy scale and bias.
NNOPS_TEST(rope_precomputed_tables) {
    const int64_t outer = 2, seq_len = 5, head_dim = 16, rotary_dim = 12;
    const int64_t half = rotary_dim / 2;
    const int64_t shape[] = {outer, seq_len, head_dim};
    auto [in_vec, in_view] = test::make_random_tensor(shape, -2.0f, 2.0f, 501);

    std::vector<float> cos_t, sin_t;
    build_axial_tables(seq_len, half, cos_t, sin_t);
    const int64_t t_shape[] = {seq_len, half};
    TensorView cosv(t_shape, DataType::f32, cos_t.data());
    TensorView sinv(t_shape, DataType::f32, sin_t.data());

    for (int interleaved = 0; interleaved < 2; ++interleaved) {
        RoPEAttributes attrs;
        attrs.interleaved = interleaved != 0;
        attrs.rotary_dim = rotary_dim;
        // Ignored on the table route — set to a value that would change the
        // computed angles if it were read.
        attrs.base = 3.0f;
        attrs.position_offset = 97;
        attrs.scaling_type = RoPEScalingType::Linear;
        attrs.scaling_factor = 8.0f;

        const TensorDesc da[] = {in_view.desc()};
        auto descs = rope_desc(da);

        std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
        auto y = test::make_channel_first(descs[0], out_buf.data());
        const TensorView ins[] = {in_view, TensorView{}, TensorView{}, cosv, sinv};
        NNOPS_EXPECT_TRUE(rope_run(attrs, y, ins) == Status::ok);

        std::vector<float> ref(out_buf.size(), 0.0f);
        rotate_with_tables(in_vec.data(), ref.data(), seq_len, outer,
                           head_dim, rotary_dim, attrs.interleaved, cos_t, sin_t);
        for (size_t i = 0; i < out_buf.size(); ++i) {
            NNOPS_EXPECT_NEAR(out_buf[i], ref[i], 1e-5f);
        }
    }
}

// The table route still runs the fused pre-norm before rotating.
NNOPS_TEST(rope_precomputed_tables_with_norm) {
    const int64_t seq_len = 4, head_dim = 16;
    const int64_t shape[] = {seq_len, head_dim};
    auto [in_vec, in_view] = test::make_random_tensor(shape, -2.0f, 2.0f, 502);

    const int64_t half = head_dim / 2;
    std::vector<float> cos_t, sin_t;
    build_axial_tables(seq_len, half, cos_t, sin_t);
    const int64_t t_shape[] = {seq_len, half};
    TensorView cosv(t_shape, DataType::f32, cos_t.data());
    TensorView sinv(t_shape, DataType::f32, sin_t.data());

    std::vector<float> gamma(static_cast<size_t>(head_dim));
    std::vector<float> beta(static_cast<size_t>(head_dim));
    for (int64_t d = 0; d < head_dim; ++d) {
        gamma[static_cast<size_t>(d)] = 0.5f + 0.05f * static_cast<float>(d % 7);
        beta[static_cast<size_t>(d)]  = -0.1f + 0.01f * static_cast<float>(d % 5);
    }
    const int64_t g_shape[] = {head_dim};
    TensorView gammav(g_shape, DataType::f32, gamma.data());
    TensorView betav(g_shape, DataType::f32, beta.data());

    RoPEAttributes attrs;
    attrs.interleaved = false;
    attrs.norm_epsilon = 1e-6f;

    const TensorDesc da[] = {in_view.desc()};
    auto descs = rope_desc(da);
    std::vector<float> out_buf(static_cast<size_t>(descs[0].numel()), 0.0f);
    auto y = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {in_view, gammav, betav, cosv, sinv};
    NNOPS_EXPECT_TRUE(rope_run(attrs, y, ins) == Status::ok);

    std::vector<float> ref(out_buf.size(), 0.0f);
    rotate_with_tables(in_vec.data(), ref.data(), seq_len, 1, head_dim,
                       head_dim, attrs.interleaved, cos_t, sin_t,
                       gamma.data(), beta.data(), attrs.norm_epsilon);
    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_NEAR(out_buf[i], ref[i], 1e-4f);
    }
}

// Everything in f16 — activation, norm vectors and the tables. The table is
// widened once per call, so the reference rotates the f16-rounded operands.
NNOPS_TEST(rope_precomputed_tables_f16) {
    const int64_t seq_len = 4, head_dim = 16;
    const int64_t shape[] = {seq_len, head_dim};
    auto [in_vec, in_view] = test::make_random_tensor(shape, -2.0f, 2.0f, 503);

    const int64_t half = head_dim / 2;
    std::vector<float> cos_t, sin_t;
    build_axial_tables(seq_len, half, cos_t, sin_t);

    std::vector<float> gamma(static_cast<size_t>(head_dim));
    std::vector<float> beta(static_cast<size_t>(head_dim));
    for (int64_t d = 0; d < head_dim; ++d) {
        gamma[static_cast<size_t>(d)] = 0.5f + 0.05f * static_cast<float>(d % 7);
        beta[static_cast<size_t>(d)]  = -0.1f + 0.01f * static_cast<float>(d % 5);
    }

    auto x16  = test::f32_to_f16(in_vec);
    auto c16  = test::f32_to_f16(cos_t);
    auto s16  = test::f32_to_f16(sin_t);
    auto g16  = test::f32_to_f16(gamma);
    auto b16  = test::f32_to_f16(beta);

    const int64_t t_shape[] = {seq_len, half};
    const int64_t g_shape[] = {head_dim};
    TensorView xv(shape, DataType::f16, x16.data());
    TensorView cosv(t_shape, DataType::f16, c16.data());
    TensorView sinv(t_shape, DataType::f16, s16.data());
    TensorView gammav(g_shape, DataType::f16, g16.data());
    TensorView betav(g_shape, DataType::f16, b16.data());

    RoPEAttributes attrs;
    attrs.interleaved = true;
    attrs.norm_epsilon = 1e-6f;

    const TensorDesc da[] = {xv.desc()};
    auto descs = rope_desc(da);
    NNOPS_EXPECT_EQ(descs[0].dtype, DataType::f16);
    std::vector<nnops::backend::cpu::half> out_buf(
        static_cast<size_t>(descs[0].numel()));
    auto y = test::make_channel_first(descs[0], out_buf.data());
    const TensorView ins[] = {xv, gammav, betav, cosv, sinv};
    NNOPS_EXPECT_TRUE(rope_run(attrs, y, ins) == Status::ok);

    const auto x_r = test::f16_to_f32(x16);
    const auto c_r = test::f16_to_f32(c16);
    const auto s_r = test::f16_to_f32(s16);
    const auto g_r = test::f16_to_f32(g16);
    const auto b_r = test::f16_to_f32(b16);

    std::vector<float> ref(out_buf.size(), 0.0f);
    rotate_with_tables(x_r.data(), ref.data(), seq_len, 1, head_dim,
                       head_dim, attrs.interleaved, c_r, s_r,
                       g_r.data(), b_r.data(), attrs.norm_epsilon);
    for (size_t i = 0; i < out_buf.size(); ++i) {
        NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[i]), ref[i], 5e-2f);
    }
}

// The pair is all-or-nothing and must be [S, rotary_dim/2].
NNOPS_TEST(rope_precomputed_tables_reject) {
    const int64_t seq_len = 3, head_dim = 8;
    const int64_t shape[] = {seq_len, head_dim};
    std::vector<float> xd(static_cast<size_t>(seq_len * head_dim), 0.5f);
    std::vector<float> cosd(static_cast<size_t>(seq_len * 4), 1.0f);
    std::vector<float> sind(static_cast<size_t>(seq_len * 4), 0.0f);
    TensorView x(shape, DataType::f32, xd.data());
    const int64_t t_shape[] = {seq_len, 4};
    TensorView cosv(t_shape, DataType::f32, cosd.data());
    TensorView sinv(t_shape, DataType::f32, sind.data());
    std::vector<float> out(static_cast<size_t>(seq_len * head_dim), 0.0f);
    TensorView y(shape, DataType::f32, out.data());


    // cos without sin.
    {
        const TensorView ins[] = {x, TensorView{}, TensorView{}, cosv};
        TensorView outs[] = {y};
        NNOPS_EXPECT_TRUE(rope_run(RoPEAttributes{}, outs, ins) == Status::invalid_argument);
    }
    // Wrong table width.
    {
        const int64_t bad_shape[] = {seq_len, 3};
        TensorView bad_cos(bad_shape, DataType::f32, cosd.data());
        const TensorView ins[] = {x, TensorView{}, TensorView{}, bad_cos, sinv};
        TensorView outs[] = {y};
        NNOPS_EXPECT_TRUE(rope_run(RoPEAttributes{}, outs, ins) == Status::invalid_argument);
    }
    // Wrong row count.
    {
        const int64_t bad_shape[] = {seq_len + 1, 4};
        TensorView bad_cos(bad_shape, DataType::f32, cosd.data());
        const TensorView ins[] = {x, TensorView{}, TensorView{}, bad_cos, sinv};
        TensorView outs[] = {y};
        NNOPS_EXPECT_TRUE(rope_run(RoPEAttributes{}, outs, ins) == Status::invalid_argument);
    }
}
#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_general_test_rope_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::cg;



// =========================================================================
//  RoPE
// =========================================================================

NNOPS_TEST(cuda_rope_modes) {
    // [outer, S, D]: the last axis is the head width and the second-to-last
    // the sequence, so this is two outer rows of four positions.
    HostTensor x = cg_rand_t({1, 2, 4, 8}, DataType::f32, false, 359, -1.0f, 1.0f);
    for (bool interleaved : {true, false}) {
        RoPEAttributes a;
        a.interleaved = interleaved;
        a.position_offset = 3;
        cg_check(test::rope_op(a), {&x}, 1e-6, "rope base");

        a.rotary_dim = 4;
        cg_check(test::rope_op(a), {&x}, 1e-6, "rope partial");

        RoPEAttributes active = a;
        active.rotary_dim = 8;
        active.active_rotary_pairs = 2;
        cg_check(test::rope_op(active), {&x}, 1e-6, "rope active pairs");

        RoPEAttributes factors = a;
        factors.rotary_dim = 8;
        factors.inv_freq_factors = {1.0f, 1.5f, 0.5f, 2.0f};
        cg_check(test::rope_op(factors), {&x}, 1e-6, "rope longrope factors");

        // Fused RMSNorm before the rotation.
        HostTensor g = cg_rand_t({8}, DataType::f32, false, 367, -1.0f, 1.0f);
        HostTensor be = cg_rand_t({8}, DataType::f32, false, 373, -1.0f, 1.0f);
        RoPEAttributes n = a;
        n.rotary_dim = 8;
        cg_check(test::rope_op(n), {&x, &g, &be}, 1e-6, "rope fused norm");

        // A caller's cos/sin pair replaces the angle schedule.
        HostTensor cs = cg_rand_t({4, 4}, DataType::f32, false, 379, -1.0f, 1.0f);
        HostTensor sn = cg_rand_t({4, 4}, DataType::f32, false, 383, -1.0f, 1.0f);
        RoPEAttributes t = a;
        t.rotary_dim = 8;
        cg_check(test::rope_op(t), {&x, nullptr, nullptr, &cs, &sn}, 1e-6,
              "rope supplied table");

        // per-batch first positions.
        HostTensor ids = cg_int_t({1}, DataType::s64, 389, 5, 5);
        cg_check(test::rope_op(t), {&x, nullptr, nullptr, nullptr, nullptr, &ids}, 1e-6,
              "rope position_ids");
    }

    // Long-context scaling modes.
    RoPEAttributes s;
    s.original_max_position = 16;
    s.scaling_factor = 2.0f;
    for (RoPEScalingType type :
         {RoPEScalingType::Linear, RoPEScalingType::Dynamic, RoPEScalingType::YaRN,
          RoPEScalingType::Llama3}) {
        s.scaling_type = type;
        cg_check(test::rope_op(s), {&x}, 1e-6, "rope scaling");
    }

    HostTensor hx = cg_rand_t({1, 2, 4, 8}, DataType::f16, false, 397, -1.0f, 1.0f);
    RoPEAttributes h;
        cg_check(test::rope_op(h), {&hx}, 0.0, "rope f16");
}

}  // namespace cuda_merged_general_test_rope_cpp
#endif  // NNOPS_HAS_CUDA
