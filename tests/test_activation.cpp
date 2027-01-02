/// @file test_activation.cpp
/// @brief Activation (CPU and CUDA): f32 activations against closed-form values, the f16
/// path, and the fused dequant → activation → quant route.

#include "nnops/ops/activation.hpp"
#include "ops/validate_api.hpp"
#include "common/test_harness.hpp"
#include "common/random_tensor.hpp"
#include "common/compare.hpp"
#include "common/test_helpers.hpp"
#include "common/channel_last.hpp"

#include <vector>
#include <cmath>
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/eltwise.hpp"
#include "nnops/ops/unary.hpp"
#include "common/cuda_test_helper.hpp"
#include "common/cuda_test_helper.hpp"
#include "common/cuda_elementwise_helpers.hpp"

using namespace nnops;

NNOPS_TEST(activation_relu) {
    const int64_t shape[] = {8};
    float in_data[]  = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, -0.5f, 10.0f, -10.0f};
    float expected[]  = { 0.0f,  0.0f, 0.0f, 1.0f, 2.0f,  0.0f, 10.0f,  0.0f};

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    ActivationAttributes attrs;
    attrs.type = ActivationType::Relu;

    const TensorDesc arr[] = {d};
    TensorDesc desc0;
    activation_output_desc(attrs, arr, desc0);

    NNOPS_EXPECT_TRUE(desc0.rank == 1);
    NNOPS_EXPECT_TRUE(desc0.dims[0] == 8);
    NNOPS_EXPECT_TRUE(desc0.layout == TensorLayout::Dense);
    NNOPS_EXPECT_TRUE(desc0.dtype == DataType::f32);

    std::vector<float> buf(static_cast<size_t>(desc0.numel()));
    auto out = nnops::test::make_channel_first(desc0, buf.data());

    const TensorView ins[] = {input};
    activation(attrs, out, ins[0], {});

    for (int i = 0; i < 8; ++i) {
        NNOPS_EXPECT_NEAR(buf[i], expected[i], 1e-6f);
    }
}

NNOPS_TEST(activation_leaky_relu) {
    const int64_t shape[] = {4};
    float in_data[]  = {-2.0f, 0.0f, 1.0f, -1.0f};
    const float alpha = 0.01f;

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    ActivationAttributes attrs;
    attrs.type = ActivationType::LeakyRelu;
    attrs.alpha = alpha;

    const TensorDesc arr[] = {d};
    TensorDesc desc0;
    activation_output_desc(attrs, arr, desc0);

    NNOPS_EXPECT_TRUE(desc0.rank == 1);
    NNOPS_EXPECT_TRUE(desc0.dims[0] == 4);
    NNOPS_EXPECT_TRUE(desc0.layout == TensorLayout::Dense);
    NNOPS_EXPECT_TRUE(desc0.dtype == DataType::f32);

    std::vector<float> buf(static_cast<size_t>(desc0.numel()));
    auto out = nnops::test::make_channel_first(desc0, buf.data());

    const TensorView ins[] = {input};
    activation(attrs, out, ins[0], {});

    NNOPS_EXPECT_NEAR(buf[0], alpha * (-2.0f), 1e-6f);
    NNOPS_EXPECT_NEAR(buf[1], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(buf[2], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(buf[3], alpha * (-1.0f), 1e-6f);
}

NNOPS_TEST(activation_sigmoid) {
    const int64_t shape[] = {3};
    float in_data[]  = {0.0f, 10.0f, -10.0f};

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    ActivationAttributes attrs;
    attrs.type = ActivationType::Sigmoid;

    const TensorDesc arr[] = {d};
    TensorDesc desc0;
    activation_output_desc(attrs, arr, desc0);

    NNOPS_EXPECT_TRUE(desc0.rank == 1);
    NNOPS_EXPECT_TRUE(desc0.dims[0] == 3);
    NNOPS_EXPECT_TRUE(desc0.layout == TensorLayout::Dense);
    NNOPS_EXPECT_TRUE(desc0.dtype == DataType::f32);

    std::vector<float> buf(static_cast<size_t>(desc0.numel()));
    auto out = nnops::test::make_channel_first(desc0, buf.data());

    const TensorView ins[] = {input};
    activation(attrs, out, ins[0], {});

    NNOPS_EXPECT_NEAR(buf[0], 0.5f, 1e-6f);       // sigmoid(0)
    NNOPS_EXPECT_NEAR(buf[1], 0.99995f, 1e-4f);   // sigmoid(10)
    NNOPS_EXPECT_NEAR(buf[2], 0.000045f, 1e-4f);  // sigmoid(-10)
}

NNOPS_TEST(activation_tanh) {
    const int64_t shape[] = {3};
    float in_data[]  = {0.0f, 2.0f, -2.0f};

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    ActivationAttributes attrs;
    attrs.type = ActivationType::Tanh;

    const TensorDesc arr[] = {d};
    TensorDesc desc0;
    activation_output_desc(attrs, arr, desc0);

    NNOPS_EXPECT_TRUE(desc0.rank == 1);
    NNOPS_EXPECT_TRUE(desc0.dims[0] == 3);
    NNOPS_EXPECT_TRUE(desc0.layout == TensorLayout::Dense);
    NNOPS_EXPECT_TRUE(desc0.dtype == DataType::f32);

    std::vector<float> buf(static_cast<size_t>(desc0.numel()));
    auto out = nnops::test::make_channel_first(desc0, buf.data());

    const TensorView ins[] = {input};
    activation(attrs, out, ins[0], {});

    NNOPS_EXPECT_NEAR(buf[0], 0.0f, 1e-6f);     // tanh(0)
    NNOPS_EXPECT_NEAR(buf[1], 0.9640f, 1e-3f);  // tanh(2)
    NNOPS_EXPECT_NEAR(buf[2], -0.9640f, 1e-3f); // tanh(-2)
}

NNOPS_TEST(activation_gelu) {
    const int64_t shape[] = {2};
    float in_data[]  = {0.0f, 1.0f};

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    ActivationAttributes attrs;
    attrs.type = ActivationType::Gelu;

    const TensorDesc arr[] = {d};
    TensorDesc desc0;
    activation_output_desc(attrs, arr, desc0);

    NNOPS_EXPECT_TRUE(desc0.rank == 1);
    NNOPS_EXPECT_TRUE(desc0.dims[0] == 2);
    NNOPS_EXPECT_TRUE(desc0.layout == TensorLayout::Dense);
    NNOPS_EXPECT_TRUE(desc0.dtype == DataType::f32);

    std::vector<float> buf(static_cast<size_t>(desc0.numel()));
    auto out = nnops::test::make_channel_first(desc0, buf.data());

    const TensorView ins[] = {input};
    activation(attrs, out, ins[0], {});

    NNOPS_EXPECT_NEAR(buf[0], 0.0f, 1e-3f);    // GELU(0)
    NNOPS_EXPECT_NEAR(buf[1], 0.8413f, 1e-3f); // GELU(1)
}

NNOPS_TEST(activation_silu) {
    const int64_t shape[] = {2};
    float in_data[]  = {0.0f, 1.0f};

    TensorView input(shape, DataType::f32, in_data);
    auto d = input.desc();

    ActivationAttributes attrs;
    attrs.type = ActivationType::Silu;

    const TensorDesc arr[] = {d};
    TensorDesc desc0;
    activation_output_desc(attrs, arr, desc0);

    NNOPS_EXPECT_TRUE(desc0.rank == 1);
    NNOPS_EXPECT_TRUE(desc0.dims[0] == 2);
    NNOPS_EXPECT_TRUE(desc0.layout == TensorLayout::Dense);
    NNOPS_EXPECT_TRUE(desc0.dtype == DataType::f32);

    std::vector<float> buf(static_cast<size_t>(desc0.numel()));
    auto out = nnops::test::make_channel_first(desc0, buf.data());

    const TensorView ins[] = {input};
    activation(attrs, out, ins[0], {});

    NNOPS_EXPECT_NEAR(buf[0], 0.0f, 1e-6f);    // SiLU(0)
    NNOPS_EXPECT_NEAR(buf[1], 0.7311f, 1e-3f); // SiLU(1)
}

NNOPS_TEST(activation_random_relu) {
    auto [in_vec, input] = test::make_random_tensor({1000}, -5.0f, 5.0f);
    auto d = input.desc();

    ActivationAttributes attrs;
    attrs.type = ActivationType::Relu;

    const TensorDesc arr[] = {d};
    TensorDesc desc0;
    activation_output_desc(attrs, arr, desc0);

    NNOPS_EXPECT_TRUE(desc0.rank == 1);
    NNOPS_EXPECT_TRUE(desc0.dims[0] == 1000);
    NNOPS_EXPECT_TRUE(desc0.layout == TensorLayout::Dense);
    NNOPS_EXPECT_TRUE(desc0.dtype == DataType::f32);

    std::vector<float> out_buf(static_cast<size_t>(desc0.numel()));
    auto out = nnops::test::make_channel_first(desc0, out_buf.data());

    const TensorView ins[] = {input};
    activation(attrs, out, ins[0], {});

    for (int i = 0; i < 1000; ++i) {
        NNOPS_EXPECT_TRUE(out_buf[i] >= 0.0f);
    }
}

// ============================================================
// f16 tests — exercise the SIMD f16 code path
// ============================================================

NNOPS_TEST(activation_random_relu_f16) {
    auto [f32_vec, _] = test::make_random_tensor({500}, -5.0f, 5.0f, 800);

    auto f16_vec = test::f32_to_f16(f32_vec);

    const int64_t shape[] = {500};
    TensorView input(shape, DataType::f16, f16_vec.data());

    ActivationAttributes attrs;
    attrs.type = ActivationType::Relu;

    auto d = input.desc();
    const TensorDesc arr[] = {d};
    TensorDesc desc0;
    activation_output_desc(attrs, arr, desc0);

    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f16);

    std::vector<nnops::backend::cpu::half> out_buf(500);
    auto out = nnops::test::make_channel_first(desc0, out_buf.data());

    const TensorView ins[] = {input};
    activation(attrs, out, ins[0], {});

    for (int i = 0; i < 500; ++i) {
        float result = simd::s_load(&out_buf[i]);
        NNOPS_EXPECT_TRUE(result >= -1e-5f);  // ReLU: >= 0
        float expected = f32_vec[i] > 0.0f ? f32_vec[i] : 0.0f;
        NNOPS_EXPECT_NEAR(result, expected, 1e-2f);
    }
}

// ============================================================
// Quantized input/output tests (fused dequant → activation → quant)
// ============================================================

NNOPS_TEST(activation_quant_per_tensor_relu_s8) {
    const int64_t shape[] = {6};
    int8_t in_data[] = {-4, -2, 0, 2, 4, 6};

    QuantParams qp;
    qp.scale = 0.5f;
    qp.granularity = QuantGranularity::PerTensor;
    TensorView input(shape, DataType::s8, in_data, TensorLayout::Dense, qp);

    ActivationAttributes attrs;
    attrs.type = ActivationType::Relu;

    int8_t out_buf[6] = {};
    TensorView output(shape, DataType::s8, out_buf, TensorLayout::Dense, qp);

    const TensorView ins[] = {input};
    activation(attrs, output, ins[0], {});

    // dequant: [-2,-1,0,1,2,3] → relu: [0,0,0,1,2,3] → /0.5: [0,0,0,2,4,6]
    const int8_t expected[] = {0, 0, 0, 2, 4, 6};
    for (int i = 0; i < 6; ++i) {
        NNOPS_EXPECT_EQ(out_buf[i], expected[i]);
    }
}

NNOPS_TEST(activation_quant_per_tensor_sigmoid_s8) {
    const int64_t shape[] = {2};
    int8_t in_data[] = {0, 2};

    QuantParams qp;
    qp.scale = 1.0f;
    qp.granularity = QuantGranularity::PerTensor;
    TensorView input(shape, DataType::s8, in_data, TensorLayout::Dense, qp);

    ActivationAttributes attrs;
    attrs.type = ActivationType::Sigmoid;

    int8_t out_buf[2] = {};
    TensorView output(shape, DataType::s8, out_buf, TensorLayout::Dense, qp);

    const TensorView ins[] = {input};
    activation(attrs, output, ins[0], {});

    // sigmoid(0)=0.5 → ties-to-even → 0; sigmoid(2)=0.8808 → 1
    NNOPS_EXPECT_EQ(out_buf[0], 0);
    NNOPS_EXPECT_EQ(out_buf[1], 1);
}

NNOPS_TEST(activation_quant_per_tensor_relu_u8) {
    const int64_t shape[] = {4};
    uint8_t in_data[] = {126, 127, 128, 129};

    QuantParams qp;
    qp.scale = 0.5f;
    qp.zero_point = 128;
    qp.granularity = QuantGranularity::PerTensor;
    TensorView input(shape, DataType::u8, in_data, TensorLayout::Dense, qp);

    ActivationAttributes attrs;
    attrs.type = ActivationType::Relu;

    uint8_t out_buf[4] = {};
    TensorView output(shape, DataType::u8, out_buf, TensorLayout::Dense, qp);

    const TensorView ins[] = {input};
    activation(attrs, output, ins[0], {});

    // dequant: [-1,-0.5,0,0.5] → relu: [0,0,0,0.5] → /0.5+128: [128,128,128,129]
    NNOPS_EXPECT_EQ(out_buf[0], 128);
    NNOPS_EXPECT_EQ(out_buf[1], 128);
    NNOPS_EXPECT_EQ(out_buf[2], 128);
    NNOPS_EXPECT_EQ(out_buf[3], 129);
}

// ============================================================
// Graph-support set — the closed form is recomputed here in double-free fp32
// arithmetic, so a wrong branch (or a mixed-up alpha/beta) shows up directly.
// ============================================================

template <class F>
static void check_activation_f32(const std::vector<int64_t>& shape,
                                 const ActivationAttributes& attrs, F&& ref,
                                 float tol = 1e-4f)
{
    auto [in_vec, input] = test::make_random_tensor(shape, -3.0f, 3.0f);
    const TensorDesc in_desc[] = {input.desc()};
    TensorDesc desc0;
    activation_output_desc(attrs, in_desc, desc0);

    std::vector<float> buf(static_cast<size_t>(desc0.numel()));
    auto out = nnops::test::make_channel_first(desc0, buf.data());

    const TensorView ins[] = {input};
    NNOPS_EXPECT_TRUE(is_ok(activation(attrs, out, ins[0], {})));

    for (int64_t i = 0; i < input.numel(); ++i) {
        NNOPS_EXPECT_NEAR(buf[static_cast<size_t>(i)],
                          ref(in_vec[static_cast<size_t>(i)]), tol);
    }
}

NNOPS_TEST(activation_hard_sigmoid) {
    ActivationAttributes attrs;
    attrs.type  = ActivationType::HardSigmoid;
    attrs.alpha = 0.2f;
    attrs.beta  = 0.5f;
    check_activation_f32({257}, attrs, [](float x) {
        return std::min(std::max(0.2f * x + 0.5f, 0.0f), 1.0f);
    });
}

NNOPS_TEST(activation_softplus) {
    ActivationAttributes attrs;
    attrs.type = ActivationType::Softplus;
    attrs.beta = 2.0f;
    check_activation_f32({257}, attrs, [](float x) {
        const float z = 2.0f * x;
        return (std::max(z, 0.0f) + std::log1p(std::exp(-std::fabs(z)))) / 2.0f;
    });
}

NNOPS_TEST(activation_selu) {
    const float alpha = 1.6732632f;
    const float scale = 1.0507010f;
    ActivationAttributes attrs;
    attrs.type  = ActivationType::Selu;
    attrs.alpha = alpha;
    attrs.beta  = scale;
    check_activation_f32({257}, attrs, [=](float x) {
        return scale * (x > 0.0f ? x : alpha * (std::exp(x) - 1.0f));
    });
}

NNOPS_TEST(activation_mish) {
    ActivationAttributes attrs;
    attrs.type = ActivationType::Mish;
    check_activation_f32({257}, attrs, [](float x) {
        return x * std::tanh(std::max(x, 0.0f) +
                             std::log1p(std::exp(-std::fabs(x))));
    });
}

NNOPS_TEST(activation_gelu_exact_saturates) {
    // Past |x| = 6 erf is ±1 to a fraction of an ulp, so the tail is exactly x
    // or 0; the centre and NaN are the other two edges of the fit.
    const int64_t shape[] = {6};
    float in_data[] = {8.0f, -8.0f, 0.0f, 0.5f, -0.5f, NAN};
    TensorView input(shape, DataType::f32, in_data);

    ActivationAttributes attrs;
    attrs.type = ActivationType::GeluExact;
    const TensorDesc in_desc[] = {input.desc()};
    TensorDesc desc0;
    activation_output_desc(attrs, in_desc, desc0);
    std::vector<float> buf(static_cast<size_t>(desc0.numel()));
    auto out = nnops::test::make_channel_first(desc0, buf.data());
    const TensorView ins[] = {input};
    NNOPS_EXPECT_TRUE(is_ok(activation(attrs, out, ins[0], {})));

    NNOPS_EXPECT_NEAR(buf[0], 8.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(buf[1], 0.0f, 1e-6f);
    NNOPS_EXPECT_EQ(buf[2], 0.0f);
    for (int i = 3; i < 5; ++i) {
        NNOPS_EXPECT_NEAR(buf[static_cast<size_t>(i)],
                          0.5f * in_data[i] * (1.0f + std::erf(in_data[i] * 0.7071067811865476f)),
                          1e-6f);
    }
    NNOPS_EXPECT_TRUE(std::isnan(buf[5]));
}

NNOPS_TEST(activation_gelu_exact) {
    ActivationAttributes attrs;
    attrs.type = ActivationType::GeluExact;
    check_activation_f32({257}, attrs, [](float x) {
        return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f));
    });
}

NNOPS_TEST(activation_quick_gelu) {
    ActivationAttributes attrs;
    attrs.type  = ActivationType::QuickGelu;
    attrs.alpha = 1.702f;
    check_activation_f32({257}, attrs, [](float x) {
        return x / (1.0f + std::exp(-1.702f * x));
    });
}

NNOPS_TEST(activation_celu) {
    ActivationAttributes attrs;
    attrs.type  = ActivationType::CELU;
    attrs.alpha = 1.5f;
    check_activation_f32({257}, attrs, [](float x) {
        return x < 0.0f ? 1.5f * (std::exp(x / 1.5f) - 1.0f) : x;
    });
}

NNOPS_TEST(activation_shrink) {
    ActivationAttributes attrs;
    attrs.type  = ActivationType::Shrink;
    attrs.alpha = 0.25f;  // bias
    attrs.beta  = 1.0f;   // lambda
    check_activation_f32({257}, attrs, [](float x) {
        return x < -1.0f ? x + 0.25f : (x > 1.0f ? x - 0.25f : 0.0f);
    });
}

NNOPS_TEST(activation_threshold) {
    ActivationAttributes attrs;
    attrs.type  = ActivationType::Threshold;
    attrs.alpha = 0.25f;
    check_activation_f32({257}, attrs, [](float x) {
        return x > 0.25f ? 1.0f : 0.0f;
    });
}

NNOPS_TEST(activation_bnll) {
    ActivationAttributes attrs;
    attrs.type = ActivationType::BNLL;
    check_activation_f32({257}, attrs, [](float x) {
        return std::max(x, 0.0f) + std::log1p(std::exp(-std::fabs(x)));
    });
}

// ============================================================
// PRelu — the slope is a second input, one per logical channel (the last dim)
// ============================================================

NNOPS_TEST(activation_prelu_nhwc) {
    constexpr int64_t N = 2, C = 5, H = 4, W = 6;
    auto [in_vec, in_channel_first] = test::make_random_tensor({N, C, H, W}, -4.0f, 4.0f);
    float slope_data[C];
    for (int64_t c = 0; c < C; ++c) { slope_data[c] = 0.1f * (c + 1); }

    auto cl = test::to_channel_last<float>(in_vec, N, C, H * W);
    // Logical dims are already channel-last: [N, H, W, C].
    const int64_t in_shape[] = {N, H, W, C};
    TensorView input(in_shape, DataType::f32, cl.data(), TensorLayout::NHWC);

    const int64_t sshape[] = {C};
    TensorView slope(sshape, DataType::f32, slope_data);

    ActivationAttributes attrs;
    attrs.type = ActivationType::PRelu;

    const TensorDesc in_descs[] = {input.desc(), slope.desc()};
    TensorDesc out_desc;
    activation_output_desc(attrs, in_descs, out_desc);
    NNOPS_EXPECT_TRUE(out_desc.layout == TensorLayout::NHWC);

    std::vector<float> buf(static_cast<size_t>(out_desc.numel()));
    TensorView out(std::span<const int64_t>(in_shape, 4), DataType::f32,
                   buf.data(), TensorLayout::NHWC);

    NNOPS_EXPECT_TRUE(is_ok(activation(attrs, out, input, slope)));

    const auto got = test::to_channel_first<float>(buf, N, C, H * W);
    for (int64_t i = 0; i < N * C * H * W; ++i) {
        const int64_t c = (i / (H * W)) % C;
        const float x = in_vec[static_cast<size_t>(i)];
        const float expected = x > 0.0f ? x : slope_data[c] * x;
        NNOPS_EXPECT_NEAR(got[static_cast<size_t>(i)], expected, 1e-6f);
    }
}

NNOPS_TEST(activation_prelu_single_slope) {
    constexpr int64_t N = 1, C = 4, H = 3, W = 3;
    auto [in_vec, input_cf] = test::make_random_tensor({N, C, H, W}, -4.0f, 4.0f);
    (void)input_cf;
    auto cl = test::to_channel_last<float>(in_vec, N, C, H * W);
    const int64_t in_shape[] = {N, H, W, C};
    TensorView input(in_shape, DataType::f32, cl.data(), TensorLayout::NHWC);

    float slope_data[] = {0.25f};
    const int64_t sshape[] = {1};
    TensorView slope(sshape, DataType::f32, slope_data);

    ActivationAttributes attrs;
    attrs.type = ActivationType::PRelu;

    std::vector<float> buf(static_cast<size_t>(input.numel()));
    TensorView out(in_shape, DataType::f32, buf.data(), TensorLayout::NHWC);

    NNOPS_EXPECT_TRUE(is_ok(activation(attrs, out, input, slope)));

    const auto got = test::to_channel_first<float>(buf, N, C, H * W);
    for (int64_t i = 0; i < N * C * H * W; ++i) {
        const float x = in_vec[static_cast<size_t>(i)];
        NNOPS_EXPECT_NEAR(got[static_cast<size_t>(i)],
                          x > 0.0f ? x : 0.25f * x, 1e-6f);
    }
}

NNOPS_TEST(activation_prelu_rejects_bad_slope) {
    TensorDesc x;
    x.rank = 4; x.layout = TensorLayout::Dense; x.dtype = DataType::f32;
    for (int64_t d : {1, 3, 4, 4}) { x.dims.push_back(d); }

    TensorDesc slope;
    slope.rank = 1; slope.layout = TensorLayout::Dense; slope.dtype = DataType::f32;
    slope.dims.push_back(2);  // neither 3 nor 1

    ActivationAttributes attrs;
    attrs.type = ActivationType::PRelu;

    TensorDesc out = x;
    const TensorDesc ins[] = {x, slope};
    const TensorDesc outs[] = {out};
    NNOPS_EXPECT_TRUE(activation_validate(attrs, ins, outs) == Status::invalid_argument);
}
#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_elem_test_activation_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::ce;


NNOPS_TEST(cuda_activation_lanes_and_tail) {
    // f32 of 37: row bases 148 B apart, so odd rows are off the 16 B bound and
    // fall back to the scalar loop.
    run_activation(ActivationType::Relu, {64, 37}, DataType::f32, false, TensorLayout::NHWC,
                   false, "cuda_activation_relu_37");
    // The same width with the graph's 32 B pitch: every base is aligned and only
    // the tail (37 = 4·9 + 1) takes the scalar loop.
    run_activation(ActivationType::Silu, {64, 37}, DataType::f32, true, TensorLayout::NHWC,
                   false, "cuda_activation_silu_37_pitched");
    run_activation(ActivationType::Gelu, {8, 1024}, DataType::f32, true, TensorLayout::NHWC,
                   false, "cuda_activation_gelu");
    run_activation(ActivationType::Sigmoid, {8, 1024}, DataType::f32, true,
                   TensorLayout::NHWC, false, "cuda_activation_sigmoid");
    run_activation(ActivationType::HardSwish, {8, 1024}, DataType::f32, true,
                   TensorLayout::NHWC, false, "cuda_activation_hardswish");
    // A rank-1 tensor takes the flat kernel, whose grid is sized in lanes.
    run_activation(ActivationType::Relu, {100003}, DataType::f32, false, TensorLayout::Dense,
                   false, "cuda_activation_flat_odd");
    run_activation(ActivationType::Silu, {100003}, DataType::f16, false, TensorLayout::Dense,
                   false, "cuda_activation_flat_odd_f16");
}


NNOPS_TEST(cuda_activation_f16_and_add_to) {
    // f16 lanes are 8 wide, so a 37-wide row leaves 5 elements on the tail.
    run_activation(ActivationType::Elu, {64, 37}, DataType::f16, true, TensorLayout::NHWC,
                   false, "cuda_activation_elu_37_pitched");
    run_activation(ActivationType::LeakyRelu, {8, 1024}, DataType::f16, true,
                   TensorLayout::NHWC, false, "cuda_activation_leaky_f16");
    run_activation(ActivationType::Silu, {8, 1024}, DataType::f16, true, TensorLayout::NHWC,
                   true, "cuda_activation_silu_add_to");
    // NHWC rows are one spatial line of W·C, which is the last dim the
    // kernel is handed.
    run_activation(ActivationType::Relu, {2, 7, 5, 8}, DataType::f32, false,
                   TensorLayout::NHWC, false, "cuda_activation");
}

NNOPS_TEST(cuda_activation_quant_per_tensor) {
    const std::vector<int64_t> shape = {3, 7, 32};
    HostTensor x = make_host_int(std::span<const int64_t>(shape), DataType::s8, 311, -128, 127);
    const QuantParams xq = per_tensor(0.02f, -4);
    const QuantParams yq = per_tensor(0.05f, 10);
    const TensorView xv = with_quant_params(x.view, xq);
    const TensorView ins[] = {xv};
    const HostTensor* owners[] = {&x};

    for (ActivationType t : {ActivationType::Relu, ActivationType::Sigmoid,
                             ActivationType::LeakyRelu}) {
        ActivationAttributes attrs;
        attrs.type = t;
        run_quant_op(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return activation_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return activation(a, o[0], i[0], {}, c); }),
                     std::span<const TensorView>(ins, 1),
                     std::span<const HostTensor* const>(owners, 1), yq, 1.0f,
                     "activation quant per-tensor");
    }
}


NNOPS_TEST(cuda_activation_quant_pairs_and_tokens) {
    // u8 both sides, a zero point in the middle of the range.
    {
        HostTensor x = make_host_int(std::vector<int64_t>{2, 5, 64}, DataType::u8, 313, 0, 255);
        const QuantParams xq = per_tensor(0.01f, 128);
        const QuantParams yq = per_tensor(0.02f, 120);
        const TensorView xv = with_quant_params(x.view, xq);
        const TensorView ins[] = {xv};
        const HostTensor* owners[] = {&x};
        ActivationAttributes attrs;
        attrs.type = ActivationType::HardSwish;
        run_quant_op(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return activation_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return activation(a, o[0], i[0], {}, c); }),
                     std::span<const TensorView>(ins, 1),
                     std::span<const HostTensor* const>(owners, 1), yq, 1.0f,
                     "activation quant u8");
    }
    // s8 in, u8 out — the pair the fused route carries.
    {
        HostTensor x = make_host_int(std::vector<int64_t>{16}, DataType::s8, 317, -128, 127);
        const QuantParams xq = per_tensor(0.03f, 0);
        const QuantParams yq = per_tensor(0.04f, 100);
        const TensorView xv = with_quant_params(x.view, xq);
        const TensorView ins[] = {xv};
        const HostTensor* owners[] = {&x};
        ActivationAttributes attrs;
        attrs.type = ActivationType::Elu;
        run_quant_op(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return activation_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return activation(a, o[0], i[0], {}, c); }),
                     std::span<const TensorView>(ins, 1),
                     std::span<const HostTensor* const>(owners, 1), yq, 1.0f,
                     "activation quant s8 to u8");
    }
    // Per-token: one scale pair per row, on a row that leaves a scalar tail.
    {
        const int64_t rows = 5, cols = 40;
        HostTensor x = make_host_int(std::vector<int64_t>{rows, cols}, DataType::s8, 319, -128, 127);
        std::vector<float> xs, ys;
        std::vector<int32_t> xz, yz;
        QuantParams xq, yq;
        fill_per_token(rows, 321, xs, xz, xq);
        fill_per_token(rows, 323, ys, yz, yq);
        const TensorView xv = with_quant_params(x.view, xq);
        const TensorView ins[] = {xv};
        const HostTensor* owners[] = {&x};
        ActivationAttributes attrs;
        attrs.type = ActivationType::Gelu;
        run_quant_op(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return activation_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return activation(a, o[0], i[0], {}, c); }),
                     std::span<const TensorView>(ins, 1),
                     std::span<const HostTensor* const>(owners, 1), yq, 1.0f,
                     "activation quant per-token");
    }
}

}  // namespace cuda_merged_elem_test_activation_cpp
#endif  // NNOPS_HAS_CUDA

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_elem_test_activation_graph {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::ce;

NNOPS_TEST(cuda_activation_celu_shrink_threshold_bnll) {
    const ActivationType types[] = {ActivationType::CELU, ActivationType::Shrink,
                                    ActivationType::Threshold, ActivationType::BNLL};
    for (ActivationType t : types) {
        // Non-neutral parameters as the CPU tests use them: CELU alpha, Shrink
        // bias/lambda, Threshold cutoff.
        ActivationAttributes attrs;
        attrs.type = t;
        attrs.alpha = t == ActivationType::Threshold ? 0.3f : 0.7f;
        attrs.beta = 0.5f;
        HostTensor x = make_host_random(std::vector<int64_t>{7, 37}, DataType::f32, true, 401,
                                        -2.0f, 2.0f, TensorLayout::NHWC);
        const HostTensor ins[] = {x};
        run_op_close(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return activation_output_desc(at, d, o); },
                        [](auto& a, auto o, auto i, auto& c) { return activation(a, o[0], i[0], {}, c); }),
                     ins, kF32Abs, kF32Rel, "cuda activation graph type f32");

        HostTensor h = make_host_random(std::vector<int64_t>{7, 37}, DataType::f16, false, 403,
                                        -2.0f, 2.0f, TensorLayout::NHWC);
        const HostTensor hins[] = {h};
        run_op_close(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return activation_output_desc(at, d, o); },
                        [](auto& a, auto o, auto i, auto& c) { return activation(a, o[0], i[0], {}, c); }),
                     hins, kF16Abs, kF16Rel, "cuda activation graph type f16");

        HostTensor q = make_host_int(std::vector<int64_t>{3, 32}, DataType::s8, 405, -128, 127);
        const QuantParams xq = per_tensor(0.02f, 1);
        const QuantParams yq = per_tensor(0.03f, -2);
        const TensorView qv = with_quant_params(q.view, xq);
        const TensorView qins[] = {qv};
        const HostTensor* owners[] = {&q};
        run_quant_op(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return activation_output_desc(at, d, o); },
                        [](auto& a, auto o, auto i, auto& c) { return activation(a, o[0], i[0], {}, c); }),
                     std::span<const TensorView>(qins, 1),
                     std::span<const HostTensor* const>(owners, 1), yq, 1.0f,
                     "cuda activation graph type quantized");
    }
}

}  // namespace cuda_merged_elem_test_activation_graph
#endif
