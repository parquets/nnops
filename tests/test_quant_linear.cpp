/// @file test_quant_linear.cpp
/// @brief QuantizeLinear / DequantizeLinear tests (CPU and CUDA backends) — saturation,
///        zero point, the three granularities, and a quantize/dequantize
///        roundtrip.
///
/// Quantize rounds half-to-even (ONNX default), not half-up. Granularity comes
/// from the scale shape and `axis` (resolve_quant_granularity): a scalar scale
/// is PerTensor, axis < 0 (the default) is PerToken with one param per
/// innermost row — [2, 2, 2] is four rows of two — and axis >= 0 is
/// PerChannel, one param per index along that axis, intended for weights
/// (axis=0 over an [OC, IC] matrix). Quantize results saturate to the output
/// dtype's range: s8 [-128, 127], u8 [0, 255].
///
/// The random QuantizeLinear oracle uses std::lround (ties away from zero), so
/// it agrees with the kernel except on exact ties — the hand-built
/// quantize_linear_2d_per_channel case pins those. The roundtrip allows
/// 0.55 * scale: nearest rounding bounds the error by scale/2.

#include "nnops/ops/quant_linear.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "common/random_tensor.hpp"

#include <vector>
#include <cmath>
#include <cstdint>
#include <random>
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

// ============================================================
// QuantizeLinear tests
// ============================================================

NNOPS_TEST(quantize_linear_i8_basic) {
    const int64_t shape[] = {3};
    float in_data[] = {0.0f, 1.0f, 2.0f};
    TensorView input(shape, DataType::f32, in_data);

    QuantLinearAttributes attrs;
    attrs.output_dtype = DataType::s8;

    const TensorDesc in_arr[] = {input.desc()};
    TensorDesc desc0;
    quantize_linear_output_desc(attrs, in_arr, desc0);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::s8);
    NNOPS_EXPECT_EQ(desc0.rank, 1);
    NNOPS_EXPECT_EQ(desc0.dims[0], 3);

    std::vector<int8_t> out_buf(3);
    TensorView output(shape, DataType::s8, out_buf.data());

    float scale_data[] = {1.0f};
    int8_t zp_data[] = {0};
    const int64_t s_shape[] = {1};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::s8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    quantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[0]), 0);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[1]), 1);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[2]), 2);
}

NNOPS_TEST(quantize_linear_i8_scale) {
    const int64_t shape[] = {3};
    float in_data[] = {0.0f, 2.0f, 4.0f};
    TensorView input(shape, DataType::f32, in_data);

    QuantLinearAttributes attrs;
    attrs.output_dtype = DataType::s8;

    std::vector<int8_t> out_buf(3);
    TensorView output(shape, DataType::s8, out_buf.data());

    float scale_data[] = {2.0f};
    int8_t zp_data[] = {0};
    const int64_t s_shape[] = {1};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::s8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    quantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[0]), 0);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[1]), 1);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[2]), 2);
}

NNOPS_TEST(quantize_linear_i8_zero_point) {
    const int64_t shape[] = {3};
    float in_data[] = {0.0f, 1.0f, 2.0f};
    TensorView input(shape, DataType::f32, in_data);

    QuantLinearAttributes attrs;
    attrs.output_dtype = DataType::s8;

    std::vector<int8_t> out_buf(3);
    TensorView output(shape, DataType::s8, out_buf.data());

    float scale_data[] = {1.0f};
    int8_t zp_data[] = {100};
    const int64_t s_shape[] = {1};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::s8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    quantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[0]), 100);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[1]), 101);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[2]), 102);
}

NNOPS_TEST(quantize_linear_i8_clamp) {
    const int64_t shape[] = {3};
    float in_data[] = {0.0f, 200.0f, -200.0f};
    TensorView input(shape, DataType::f32, in_data);

    QuantLinearAttributes attrs;
    attrs.output_dtype = DataType::s8;

    std::vector<int8_t> out_buf(3);
    TensorView output(shape, DataType::s8, out_buf.data());

    float scale_data[] = {1.0f};
    int8_t zp_data[] = {0};
    const int64_t s_shape[] = {1};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::s8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    quantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[0]), 0);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[1]), 127);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[2]), -128);
}

NNOPS_TEST(quantize_linear_u8_basic) {
    const int64_t shape[] = {4};
    float in_data[] = {-1.0f, 0.0f, 1.0f, 300.0f};
    TensorView input(shape, DataType::f32, in_data);

    QuantLinearAttributes attrs;
    attrs.output_dtype = DataType::u8;

    std::vector<uint8_t> out_buf(4);
    TensorView output(shape, DataType::u8, out_buf.data());

    float scale_data[] = {1.0f};
    uint8_t zp_data[] = {0};
    const int64_t s_shape[] = {1};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::u8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    quantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[0]), 0);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[1]), 0);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[2]), 1);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[3]), 255);
}

NNOPS_TEST(quantize_linear_u8_zp) {
    const int64_t shape[] = {3};
    float in_data[] = {0.0f, 1.0f, -1.0f};
    TensorView input(shape, DataType::f32, in_data);

    QuantLinearAttributes attrs;
    attrs.output_dtype = DataType::u8;

    std::vector<uint8_t> out_buf(3);
    TensorView output(shape, DataType::u8, out_buf.data());

    float scale_data[] = {1.0f};
    uint8_t zp_data[] = {128};
    const int64_t s_shape[] = {1};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::u8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    quantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[0]), 128);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[1]), 129);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[2]), 127);
}

/// QuantizeLinear is `saturate(round(x / scale) + zero_point)`: the quotient is
/// rounded first, the (integer) zero point added after. Folding the zero point
/// into the scaling fma computes `round(x / scale + zp)` instead; with a large
/// zp the f32 sum cannot carry the fraction the rounding needs.
///
/// This is the MobileNetV3 SE value that used to flip a code: x = 0.05834212,
/// scale = 0.007778957, zp = 124. The quotient is 7.4999924, so the code is
/// 7 + 124 = 131. The fma form rounds f32(7.4999924 + 124) = 131.5 to even and
/// produces 132 — one code, which then propagates through the fc1 layer.
///
/// Three lengths cover the 32-wide, 16-wide and scalar-tail paths.
NNOPS_TEST(quantize_linear_round_before_zero_point) {
    constexpr float kScale = 0.007778957f;
    constexpr float kX = 0.05834212f;
    constexpr uint8_t kZp = 124;

    for (const int64_t n : {32, 16, 8}) {
        std::vector<float> in_buf(static_cast<size_t>(n), 0.0f);
        in_buf[0] = kX;
        const int64_t shape[] = {n};
        TensorView input(shape, DataType::f32, in_buf.data());

        QuantLinearAttributes attrs;
        attrs.output_dtype = DataType::u8;

        std::vector<uint8_t> out_buf(static_cast<size_t>(n));
        TensorView output(shape, DataType::u8, out_buf.data());

        float scale_data[] = {kScale};
        uint8_t zp_data[] = {kZp};
        const int64_t s_shape[] = {1};
        TensorView scale(s_shape, DataType::f32, scale_data);
        TensorView zp(s_shape, DataType::u8, zp_data);

        const TensorView ins[] = {input, scale, zp};
        quantize_linear(attrs, output, ins[0], ins[1], ins[2]);

        NNOPS_EXPECT_EQ(static_cast<int>(out_buf[0]), 131);
        for (int64_t i = 1; i < n; ++i) {
            NNOPS_EXPECT_EQ(static_cast<int>(out_buf[static_cast<size_t>(i)]), 124);
        }
    }
}

NNOPS_TEST(quantize_linear_2d_per_channel) {
    const int64_t shape[] = {2, 3};
    float in_data[] = {0.0f, 1.0f, 2.0f, 10.0f, 11.0f, 12.0f};
    TensorView input(shape, DataType::f32, in_data);

    QuantLinearAttributes attrs;
    attrs.axis = 1;
    attrs.output_dtype = DataType::s8;

    std::vector<int8_t> out_buf(6);
    TensorView output(shape, DataType::s8, out_buf.data());

    float scale_data[] = {1.0f, 2.0f, 3.0f};
    int8_t zp_data[] = {0, 0, 0};
    const int64_t s_shape[] = {3};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::s8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    quantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[0]), 0);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[3]), 10);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[1]), 0);  // round(0.5)=0 (half-to-even)
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[4]), 6);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[2]), 1);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[5]), 4);
}

NNOPS_TEST(quantize_linear_2d_per_token) {
    const int64_t shape[] = {2, 3};
    float in_data[] = {0.0f, 1.0f, 2.0f, 10.0f, 20.0f, 30.0f};
    TensorView input(shape, DataType::f32, in_data);

    QuantLinearAttributes attrs;
    attrs.axis = -1;
    attrs.output_dtype = DataType::s8;

    std::vector<int8_t> out_buf(6);
    TensorView output(shape, DataType::s8, out_buf.data());

    float scale_data[] = {1.0f, 10.0f};
    int8_t zp_data[] = {0, 0};
    const int64_t s_shape[] = {2};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::s8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    quantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    // Row 0 (scale=1): 0,1,2
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[0]), 0);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[1]), 1);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[2]), 2);
    // Row 1 (scale=10): 1,2,3
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[3]), 1);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[4]), 2);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[5]), 3);
}

NNOPS_TEST(quantize_linear_3d_per_token) {
    const int64_t shape[] = {2, 2, 2};
    float in_data[] = {0.0f, 1.0f, 2.0f, 4.0f, 10.0f, 20.0f, 30.0f, 40.0f};
    TensorView input(shape, DataType::f32, in_data);

    QuantLinearAttributes attrs;
    attrs.axis = -1;
    attrs.output_dtype = DataType::s8;

    std::vector<int8_t> out_buf(8);
    TensorView output(shape, DataType::s8, out_buf.data());

    float scale_data[] = {1.0f, 2.0f, 5.0f, 10.0f};
    int8_t zp_data[] = {0, 0, 0, 0};
    const int64_t s_shape[] = {4};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::s8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    quantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    // Row 0 (scale=1): 0,1
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[0]), 0);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[1]), 1);
    // Row 1 (scale=2): 1,2
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[2]), 1);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[3]), 2);
    // Row 2 (scale=5): 2,4
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[4]), 2);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[5]), 4);
    // Row 3 (scale=10): 3,4
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[6]), 3);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[7]), 4);
}

NNOPS_TEST(quantize_linear_per_channel_axis0_weights) {
    const int64_t shape[] = {2, 4};
    float in_data[] = {0.0f, 1.0f, 2.0f, 3.0f, 10.0f, 20.0f, 30.0f, 40.0f};
    TensorView input(shape, DataType::f32, in_data);

    QuantLinearAttributes attrs;
    attrs.axis = 0;
    attrs.output_dtype = DataType::s8;

    std::vector<int8_t> out_buf(8);
    TensorView output(shape, DataType::s8, out_buf.data());

    float scale_data[] = {1.0f, 10.0f};
    int8_t zp_data[] = {0, 0};
    const int64_t s_shape[] = {2};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::s8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    quantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    // Channel 0 (scale=1): 0,1,2,3
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[0]), 0);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[1]), 1);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[2]), 2);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[3]), 3);
    // Channel 1 (scale=10): 1,2,3,4
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[4]), 1);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[5]), 2);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[6]), 3);
    NNOPS_EXPECT_EQ(static_cast<int>(out_buf[7]), 4);
}

NNOPS_TEST(quantize_linear_random) {
    auto [in_vec, input] = test::make_random_tensor({4, 8}, -10.0f, 10.0f);

    QuantLinearAttributes attrs;
    attrs.output_dtype = DataType::s8;

    std::vector<int8_t> out_buf(32);
    const int64_t shape[] = {4, 8};
    TensorView output(shape, DataType::s8, out_buf.data());

    float scale_data[] = {0.5f};
    int8_t zp_data[] = {0};
    const int64_t s_shape[] = {1};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::s8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    quantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    for (int i = 0; i < 32; ++i) {
        int32_t expected = static_cast<int32_t>(std::lround(in_vec[i] / 0.5f));
        expected = std::max(-128, std::min(127, expected));
        NNOPS_EXPECT_EQ(static_cast<int32_t>(out_buf[i]), expected);
    }
}

// ============================================================
// DequantizeLinear tests
// ============================================================

NNOPS_TEST(dequantize_linear_i8_basic) {
    const int64_t shape[] = {3};
    int8_t in_data[] = {0, 1, -1};
    TensorView input(shape, DataType::s8, in_data);

    QuantLinearAttributes attrs;
    attrs.output_dtype = DataType::f32;

    std::vector<float> out_buf(3);
    TensorView output(shape, DataType::f32, out_buf.data());

    float scale_data[] = {1.0f};
    int8_t zp_data[] = {0};
    const int64_t s_shape[] = {1};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::s8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    dequantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    NNOPS_EXPECT_NEAR(out_buf[0], 0.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 1.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], -1.0f, 1e-5f);
}

NNOPS_TEST(dequantize_linear_i8_scale_zp) {
    const int64_t shape[] = {3};
    int8_t in_data[] = {100, 101, 102};
    TensorView input(shape, DataType::s8, in_data);

    QuantLinearAttributes attrs;
    attrs.output_dtype = DataType::f32;

    std::vector<float> out_buf(3);
    TensorView output(shape, DataType::f32, out_buf.data());

    float scale_data[] = {2.0f};
    int8_t zp_data[] = {100};
    const int64_t s_shape[] = {1};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::s8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    dequantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    NNOPS_EXPECT_NEAR(out_buf[0], 0.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 2.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 4.0f, 1e-5f);
}

NNOPS_TEST(dequantize_linear_u8_basic) {
    const int64_t shape[] = {3};
    uint8_t in_data[] = {128, 129, 127};
    TensorView input(shape, DataType::u8, in_data);

    QuantLinearAttributes attrs;
    attrs.output_dtype = DataType::f32;

    std::vector<float> out_buf(3);
    TensorView output(shape, DataType::f32, out_buf.data());

    float scale_data[] = {0.5f};
    uint8_t zp_data[] = {128};
    const int64_t s_shape[] = {1};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::u8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    dequantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    NNOPS_EXPECT_NEAR(out_buf[0], 0.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 0.5f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], -0.5f, 1e-5f);
}

NNOPS_TEST(dequantize_linear_2d_per_channel) {
    const int64_t shape[] = {2, 3};
    int8_t in_data[] = {0, 0, 1, 10, 5, 4};
    TensorView input(shape, DataType::s8, in_data);

    QuantLinearAttributes attrs;
    attrs.axis = 1;
    attrs.output_dtype = DataType::f32;

    std::vector<float> out_buf(6);
    TensorView output(shape, DataType::f32, out_buf.data());

    float scale_data[] = {1.0f, 2.0f, 3.0f};
    int8_t zp_data[] = {0, 0, 0};
    const int64_t s_shape[] = {3};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::s8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    dequantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    NNOPS_EXPECT_NEAR(out_buf[0], 0.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[3], 10.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 0.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[4], 10.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 3.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[5], 12.0f, 1e-5f);
}

NNOPS_TEST(dequantize_linear_2d_per_token) {
    const int64_t shape[] = {2, 3};
    int8_t in_data[] = {1, 2, 3, 4, 5, 6};
    TensorView input(shape, DataType::s8, in_data);

    QuantLinearAttributes attrs;
    attrs.axis = -1;
    attrs.output_dtype = DataType::f32;

    std::vector<float> out_buf(6);
    TensorView output(shape, DataType::f32, out_buf.data());

    float scale_data[] = {0.5f, 2.0f};
    int8_t zp_data[] = {0, 0};
    const int64_t s_shape[] = {2};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::s8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    dequantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    // Row 0 (scale=0.5): 0.5, 1.0, 1.5
    NNOPS_EXPECT_NEAR(out_buf[0], 0.5f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 1.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 1.5f, 1e-5f);
    // Row 1 (scale=2.0): 8.0, 10.0, 12.0
    NNOPS_EXPECT_NEAR(out_buf[3], 8.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[4], 10.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[5], 12.0f, 1e-5f);
}

NNOPS_TEST(dequantize_linear_random) {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(-128, 127);

    const int64_t shape[] = {4, 8};
    std::vector<int8_t> in_buf(32);
    for (auto& v : in_buf) {
        v = static_cast<int8_t>(dist(rng));
    }
    TensorView input(shape, DataType::s8, in_buf.data());

    QuantLinearAttributes attrs;
    attrs.output_dtype = DataType::f32;

    std::vector<float> out_buf(32);
    TensorView output(shape, DataType::f32, out_buf.data());

    float scale_data[] = {1.5f};
    int8_t zp_data[] = {-3};
    const int64_t s_shape[] = {1};
    TensorView scale(s_shape, DataType::f32, scale_data);
    TensorView zp(s_shape, DataType::s8, zp_data);

    const TensorView ins[] = {input, scale, zp};
    dequantize_linear(attrs, output, ins[0], ins[1], ins[2]);

    for (int i = 0; i < 32; ++i) {
        float expected = (static_cast<float>(in_buf[i]) - static_cast<float>(-3)) * 1.5f;
        NNOPS_EXPECT_NEAR(out_buf[i], expected, 1e-4f);
    }
}

NNOPS_TEST(quant_dequant_roundtrip_i8) {
    auto [in_vec, input] = test::make_random_tensor({4, 8}, -5.0f, 5.0f);

    float scale_val = 0.1f;
    int8_t zp_val = 0;

    QuantLinearAttributes q_attrs;
    q_attrs.output_dtype = DataType::s8;

    std::vector<int8_t> q_buf(32);
    const int64_t shape[] = {4, 8};
    TensorView q_out(shape, DataType::s8, q_buf.data());

    float q_scale_data[] = {scale_val};
    int8_t q_zp_data[] = {zp_val};
    const int64_t s_shape[] = {1};
    TensorView q_scale(s_shape, DataType::f32, q_scale_data);
    TensorView q_zp(s_shape, DataType::s8, q_zp_data);
    const TensorView q_ins[] = {input, q_scale, q_zp};
    quantize_linear(q_attrs, q_out, q_ins[0], q_ins[1], q_ins[2]);

    QuantLinearAttributes dq_attrs;
    dq_attrs.output_dtype = DataType::f32;

    std::vector<float> dq_buf(32);
    TensorView dq_out(shape, DataType::f32, dq_buf.data());
    const TensorView dq_ins[] = {q_out, q_scale, q_zp};
    dequantize_linear(dq_attrs, dq_out, dq_ins[0], dq_ins[1], dq_ins[2]);

    for (int i = 0; i < 32; ++i) {
        float err = std::abs(dq_buf[i] - in_vec[i]);
        NNOPS_EXPECT_TRUE(err <= scale_val * 0.55f);
    }
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_general_test_quant_linear_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::cg;



// =========================================================================
//  Quantize / Dequantize
// =========================================================================

NNOPS_TEST(cuda_quantize_linear_granularities) {
    const std::vector<int64_t> x_shape = {4, 6};
    HostTensor x = make_host_random(x_shape, DataType::f32, false, 181, -2.0f, 2.0f);

    // Per-tensor (a scalar scale makes the granularity per-tensor whatever the
    // axis says).
    {
        HostTensor scale = cg_rand_t({1}, DataType::f32, false, 191, 0.01f, 0.05f);
        HostTensor zp = cg_int_t({1}, DataType::s8, 193, -5, 5);
        QuantLinearAttributes a;
        a.output_dtype = DataType::s8;
        cg_check(free_op(a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return quantize_linear_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return quantize_linear(a, o[0], i[0], i[1], i[2], c); }), {&x, &scale, &zp}, 0.0,
              "quantize per-tensor");
    }
    // Per-token: one scale per row, u8 zero point and output.
    {
        HostTensor scale = cg_rand_t({4}, DataType::f32, false, 197, 0.01f, 0.05f);
        HostTensor zp = cg_int_t({4}, DataType::u8, 199, 100, 160);
        QuantLinearAttributes a;
        a.axis = -1;
        a.output_dtype = DataType::u8;
        cg_check(free_op(a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return quantize_linear_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return quantize_linear(a, o[0], i[0], i[1], i[2], c); }), {&x, &scale, &zp}, 0.0,
              "quantize per-token");
    }
    // Per-channel along axis 1.
    {
        HostTensor scale = cg_rand_t({6}, DataType::f32, false, 211, 0.01f, 0.05f);
        HostTensor zp = cg_int_t({6}, DataType::s8, 223, -5, 5);
        QuantLinearAttributes a;
        a.axis = 1;
        a.output_dtype = DataType::s8;
        cg_check(free_op(a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return quantize_linear_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return quantize_linear(a, o[0], i[0], i[1], i[2], c); }), {&x, &scale, &zp}, 0.0,
              "quantize per-channel");
    }
    // f16 activation, per-token.
    {
        HostTensor hx = make_host_random(x_shape, DataType::f16, false, 227, -2.0f, 2.0f);
        HostTensor scale = cg_rand_t({4}, DataType::f32, false, 229, 0.01f, 0.05f);
        HostTensor zp = cg_int_t({4}, DataType::s8, 233, -5, 5);
        QuantLinearAttributes a;
        a.axis = -1;
        a.output_dtype = DataType::s8;
        cg_check(free_op(a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return quantize_linear_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return quantize_linear(a, o[0], i[0], i[1], i[2], c); }), {&hx, &scale, &zp}, 0.0,
              "quantize f16 per-token");
    }
}


NNOPS_TEST(cuda_dequantize_linear_granularities) {
    const std::vector<int64_t> x_shape = {4, 6};
    HostTensor x8 = cg_make_host_int(x_shape, DataType::s8, 239, -128, 127);
    {
        HostTensor scale = cg_rand_t({4}, DataType::f32, false, 241, 0.01f, 0.05f);
        HostTensor zp = cg_int_t({4}, DataType::s8, 251, -5, 5);
        QuantLinearAttributes a;
        a.axis = -1;
        a.output_dtype = DataType::f32;
        cg_check(free_op(a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return dequantize_linear_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return dequantize_linear(a, o[0], i[0], i[1], i[2], c); }), {&x8, &scale, &zp},
              1e-6, "dequantize per-token f32");
    }
    {
        HostTensor xu = cg_make_host_int(x_shape, DataType::u8, 257, 0, 255);
        HostTensor scale = cg_rand_t({6}, DataType::f32, false, 263, 0.01f, 0.05f);
        HostTensor zp = cg_int_t({6}, DataType::u8, 269, 100, 160);
        QuantLinearAttributes a;
        a.axis = 1;
        a.output_dtype = DataType::f16;
        cg_check(free_op(a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return dequantize_linear_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return dequantize_linear(a, o[0], i[0], i[1], i[2], c); }), {&xu, &scale, &zp},
              0.0, "dequantize per-channel f16");
    }
    {
        HostTensor scale = cg_rand_t({1}, DataType::f32, false, 271, 0.01f, 0.05f);
        HostTensor zp = cg_int_t({1}, DataType::s8, 277, -5, 5);
        QuantLinearAttributes a;
        a.output_dtype = DataType::f32;
        cg_check(free_op(a, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return dequantize_linear_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return dequantize_linear(a, o[0], i[0], i[1], i[2], c); }), {&x8, &scale, &zp},
              1e-6, "dequantize per-tensor");
    }
}

}  // namespace cuda_merged_general_test_quant_linear_cpp
#endif  // NNOPS_HAS_CUDA
