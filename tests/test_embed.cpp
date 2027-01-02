/// @file test_embed.cpp
/// @brief Embed tests — descriptor inference, row copy and per-row integer
/// dequantization for the embedding-table gather.
///
/// The contract under test: output[...] = weight[clamp(idx, 0, V-1)], the index
/// dims leading and the weight's trailing dims following, so a [B, S] index makes
/// a rank-3 output. Out-of-range indices clamp instead of failing — below 0 to
/// row 0, at or past V to row V-1 — in both the fp and the int8/u8 paths.
///
/// An integer weight dequantizes per row (PerToken, or PerChannel on a [V, D]
/// table, where axis 0 is the vocab entry and so the same axis), with or without
/// a zero point, and writes f16 directly when asked. Asking means overwriting
/// desc0.dtype after getOutputTensorDesc, which reports f32 for an integer
/// weight.

#include "nnops/ops/embed.hpp"
#include "common/test_harness.hpp"
#include "common/random_tensor.hpp"
#include "common/test_helpers.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "nnops/detail/q4.hpp"

#include <vector>
#include <algorithm>
#include <cstring>
#include "nnops/nnops.hpp"
#include "nnops/ops/cast.hpp"   // not in the umbrella header
#include "nnops/ops/cumsum.hpp" // ditto
#include "nnops/ops/reduce.hpp"
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/topk.hpp"
#include "nnops/ops/pool1d.hpp" // not in the umbrella header
#include "common/cuda_test_helper.hpp"
#include <cmath>
#include <stdexcept>
#include <string>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_general_helpers.hpp"

using namespace nnops;

NNOPS_TEST(embed_basic) {
    float weight_data[] = {
        0.1f, 0.2f, 0.3f,   // token 0
        1.1f, 1.2f, 1.3f,   // token 1
        2.1f, 2.2f, 2.3f,   // token 2
        3.1f, 3.2f, 3.3f,   // token 3
    };
    const int64_t w_shape[] = {4, 3};
    TensorView weight(w_shape, DataType::f32, weight_data);

    int64_t idx_data[] = {1, 3};  // tokens 1, 3
    const int64_t idx_shape[] = {2};
    TensorView indices(idx_shape, DataType::s64, idx_data);


    const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
    TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, 2);
    NNOPS_EXPECT_EQ(desc0.dims[0], 2);
    NNOPS_EXPECT_EQ(desc0.dims[1], 3);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    std::vector<float> out_buf(6);
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {weight, indices};
    embed(EmbedAttributes{}, output, ins[0], ins[1]);

    NNOPS_EXPECT_NEAR(out_buf[0], 1.1f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 1.2f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 1.3f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[3], 3.1f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[4], 3.2f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[5], 3.3f, 1e-5f);
}

NNOPS_TEST(embed_out_of_bounds) {
    float weight_data[] = {
        0.1f, 0.2f,   // token 0
        1.1f, 1.2f,   // token 1
        2.1f, 2.2f,   // token 2
    };
    const int64_t w_shape[] = {3, 2};
    TensorView weight(w_shape, DataType::f32, weight_data);

    int64_t idx_data[] = {-1, 5};  // clamped to 0 and to V-1 = 2
    const int64_t idx_shape[] = {2};
    TensorView indices(idx_shape, DataType::s64, idx_data);

    const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
    TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);

    std::vector<float> out_buf(4);
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {weight, indices};
    embed(EmbedAttributes{}, output, ins[0], ins[1]);

    NNOPS_EXPECT_NEAR(out_buf[0], 0.1f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 0.2f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 2.1f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[3], 2.2f, 1e-5f);
}

NNOPS_TEST(embed_random_f32) {
    const int64_t V = 50, D = 8, N = 200;
    auto [w_vec, weight] = test::make_random_tensor({V, D}, -1.0f, 1.0f, 111);

    std::vector<int64_t> idx_vec(N);
    for (int64_t i = 0; i < N; ++i) {
        idx_vec[i] = static_cast<int64_t>(i * 7 % V);  // spread over [0, V-1]
    }
    const int64_t idx_shape[] = {N};
    TensorView indices(idx_shape, DataType::s64, idx_vec.data());

    const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
    TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, 2);
    NNOPS_EXPECT_EQ(desc0.dims[0], N);
    NNOPS_EXPECT_EQ(desc0.dims[1], D);

    std::vector<float> out_buf(static_cast<size_t>(N * D));
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {weight, indices};
    embed(EmbedAttributes{}, output, ins[0], ins[1]);

    for (int64_t n = 0; n < N; ++n) {
        int64_t idx = idx_vec[n];
        for (int64_t d = 0; d < D; ++d) {
            float expected = w_vec[static_cast<size_t>(idx * D + d)];
            float result = out_buf[static_cast<size_t>(n * D + d)];
            NNOPS_EXPECT_NEAR(result, expected, 1e-5f);
        }
    }
}

NNOPS_TEST(embed_random_f16) {
    const int64_t V = 20, D = 4, N = 30;
    auto [w_vec, _] = test::make_random_tensor({V, D}, -1.0f, 1.0f, 222);

    std::vector<nnops::backend::cpu::half> w_half(static_cast<size_t>(V * D));
    for (size_t i = 0; i < w_half.size(); ++i) {
        simd::s_store(&w_half[i], w_vec[i]);
    }

    const int64_t w_shape[] = {V, D};
    TensorView weight(w_shape, DataType::f16, w_half.data());

    std::vector<int64_t> idx_vec(N);
    for (int64_t i = 0; i < N; ++i) {
        idx_vec[i] = static_cast<int64_t>(i % V);
    }
    const int64_t idx_shape[] = {N};
    TensorView indices(idx_shape, DataType::s64, idx_vec.data());

    const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
    TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f16);

    std::vector<nnops::backend::cpu::half> out_buf(static_cast<size_t>(N * D));
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {weight, indices};
    embed(EmbedAttributes{}, output, ins[0], ins[1]);

    for (int64_t n = 0; n < N; ++n) {
        int64_t idx = idx_vec[n];
        for (int64_t d = 0; d < D; ++d) {
            float expected = w_vec[static_cast<size_t>(idx * D + d)];
            float result = simd::s_load(&out_buf[static_cast<size_t>(n * D + d)]);
            NNOPS_EXPECT_NEAR(result, expected, 5e-3f);  // f16 tolerance
        }
    }
}

NNOPS_TEST(embed_batch_indices) {
    const int64_t V = 10, D = 3, B = 2, S = 4;
    auto [w_vec, weight] = test::make_random_tensor({V, D}, -1.0f, 1.0f, 333);

    int64_t idx_data[] = {0, 1, 2, 3,  4, 5, 6, 7};
    const int64_t idx_shape[] = {B, S};
    TensorView indices(idx_shape, DataType::s64, idx_data);

    const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
    TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, 3);
    NNOPS_EXPECT_EQ(desc0.dims[0], B);
    NNOPS_EXPECT_EQ(desc0.dims[1], S);
    NNOPS_EXPECT_EQ(desc0.dims[2], D);

    std::vector<float> out_buf(static_cast<size_t>(B * S * D));
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {weight, indices};
    embed(EmbedAttributes{}, output, ins[0], ins[1]);

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t s = 0; s < S; ++s) {
            int64_t idx = idx_data[b * S + s];
            for (int64_t d = 0; d < D; ++d) {
                float expected = w_vec[static_cast<size_t>(idx * D + d)];
                float result = out_buf[static_cast<size_t>((b * S + s) * D + d)];
                NNOPS_EXPECT_NEAR(result, expected, 1e-5f);
            }
        }
    }
}

NNOPS_TEST(embed_zero_dim) {
    float weight_data[] = {10.0f, 20.0f, 30.0f};  // D = 1
    const int64_t w_shape[] = {3, 1};
    TensorView weight(w_shape, DataType::f32, weight_data);

    int64_t idx_data[] = {0, 2};
    const int64_t idx_shape[] = {2};
    TensorView indices(idx_shape, DataType::s64, idx_data);

    const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
    TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, 2);
    NNOPS_EXPECT_EQ(desc0.dims[0], 2);
    NNOPS_EXPECT_EQ(desc0.dims[1], 1);

    float out_buf[2] = {};
    TensorView output = test::make_channel_first(desc0, out_buf);
    const TensorView ins[] = {weight, indices};
    embed(EmbedAttributes{}, output, ins[0], ins[1]);

    NNOPS_EXPECT_NEAR(out_buf[0], 10.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[1], 30.0f, 1e-5f);
}

NNOPS_TEST(embed_shape_inference) {
    const int64_t w_shape[] = {100, 64};
    const int64_t i_shape[] = {2, 5};
    float w_dummy[1] = {};
    int64_t i_dummy[1] = {};
    TensorView weight(w_shape, DataType::f32, w_dummy);
    TensorView indices(i_shape, DataType::s64, i_dummy);

    const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
    TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, 3);  // indices.rank(2) + weight.rank-1(1) = 3
    NNOPS_EXPECT_EQ(desc0.dims[0], 2);
    NNOPS_EXPECT_EQ(desc0.dims[1], 5);
    NNOPS_EXPECT_EQ(desc0.dims[2], 64);
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);
    NNOPS_EXPECT_EQ(desc0.layout, TensorLayout::Dense);
}

NNOPS_TEST(embed_class_api) {
    float weight_data[] = {
        0.1f, 0.2f, 0.3f,
        1.1f, 1.2f, 1.3f,
    };
    const int64_t w_shape[] = {2, 3};
    TensorView weight(w_shape, DataType::f32, weight_data);

    int64_t idx_data[] = {1, 0};
    const int64_t idx_shape[] = {2};
    TensorView indices(idx_shape, DataType::s64, idx_data);

    std::vector<float> out_class(6);
    {
            const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
        TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);
        TensorView output = test::make_channel_first(desc0, out_class.data());
        const TensorView ins[] = {weight, indices};
        embed(EmbedAttributes{}, output, ins[0], ins[1]);
    }

    std::vector<float> out_func(6);
    {
            const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
        TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);
        TensorView output = test::make_channel_first(desc0, out_func.data());
        const TensorView ins[] = {weight, indices};
        embed(EmbedAttributes{}, output, ins[0], ins[1]);
    }

    for (size_t i = 0; i < 6; ++i) {
        NNOPS_EXPECT_NEAR(out_class[i], out_func[i], 1e-5f);
    }
}

NNOPS_TEST(embed_int8_per_token_f32) {
    // [2, 4] int8, per-token scale, no zero point: row 0 → 0.25, row 1 → 1.0
    const int64_t V = 2, D = 4;
    int8_t w_data[] = {10, 20, 30, 40, 5, 10, 15, 20};
    const int64_t w_shape[] = {V, D};

    float scale_data[] = {0.25f, 1.0f};

    QuantParams qp;
    qp.granularity = QuantGranularity::PerToken;
    qp.scale_data = scale_data;
    qp.num_scales = V;

    TensorView weight(w_shape, DataType::s8, w_data, TensorLayout::Dense, qp);

    int64_t idx_data[] = {0, 1, 0};
    const int64_t idx_shape[] = {3};
    TensorView indices(idx_shape, DataType::s64, idx_data);

    const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
    TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);

    std::vector<float> out_buf(static_cast<size_t>(3 * D));
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {weight, indices};
    embed(EmbedAttributes{}, output, ins[0], ins[1]);

    NNOPS_EXPECT_NEAR(out_buf[0], 2.5f, 1e-5f);   // index 0: w * 0.25
    NNOPS_EXPECT_NEAR(out_buf[1], 5.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 7.5f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[3], 10.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[4], 5.0f, 1e-5f);   // index 1: w * 1.0
    NNOPS_EXPECT_NEAR(out_buf[5], 10.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[6], 15.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[7], 20.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[8], 2.5f, 1e-5f);   // index 0 again
    NNOPS_EXPECT_NEAR(out_buf[9], 5.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[10], 7.5f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[11], 10.0f, 1e-5f);
}

NNOPS_TEST(embed_int8_with_zero_point) {
    // Asymmetric: w_int = round(w_float/scale) + zp. Row 0 → 0.5, 10; row 1 → 1.0, 5
    const int64_t V = 2, D = 3;
    int8_t w_data[] = {10, 20, 30, 5, 15, 25};
    const int64_t w_shape[] = {V, D};

    float scale_data[] = {0.5f, 1.0f};
    int32_t zp_data[] = {10, 5};

    QuantParams qp;
    qp.granularity = QuantGranularity::PerToken;
    qp.scale_data = scale_data;
    qp.zero_point_data = zp_data;
    qp.num_scales = V;

    TensorView weight(w_shape, DataType::s8, w_data, TensorLayout::Dense, qp);

    int64_t idx_data[] = {0, 1};
    const int64_t idx_shape[] = {2};
    TensorView indices(idx_shape, DataType::s64, idx_data);

    const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
    TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);

    std::vector<float> out_buf(static_cast<size_t>(2 * D));
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {weight, indices};
    embed(EmbedAttributes{}, output, ins[0], ins[1]);

    NNOPS_EXPECT_NEAR(out_buf[0], 0.0f, 1e-5f);   // index 0: (w - 10) * 0.5
    NNOPS_EXPECT_NEAR(out_buf[1], 5.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 10.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[3], 0.0f, 1e-5f);   // index 1: (w - 5) * 1.0
    NNOPS_EXPECT_NEAR(out_buf[4], 10.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[5], 20.0f, 1e-5f);
}

NNOPS_TEST(embed_int8_per_channel_f32) {
    // [2, 4] int8, PerChannel (per-row) scale, no zero point: row 0 → 0.25, row 1 → 1.0
    const int64_t V = 2, D = 4;
    int8_t w_data[] = {10, 20, 30, 40, 5, 10, 15, 20};
    const int64_t w_shape[] = {V, D};

    float scale_data[] = {0.25f, 1.0f};

    QuantParams qp;
    qp.granularity = QuantGranularity::PerChannel;
    qp.scale_data = scale_data;
    qp.num_scales = V;

    TensorView weight(w_shape, DataType::s8, w_data, TensorLayout::Dense, qp);

    int64_t idx_data[] = {0, 1, 0};
    const int64_t idx_shape[] = {3};
    TensorView indices(idx_shape, DataType::s64, idx_data);

    const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
    TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    std::vector<float> out_buf(static_cast<size_t>(3 * D));
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {weight, indices};
    embed(EmbedAttributes{}, output, ins[0], ins[1]);

    NNOPS_EXPECT_NEAR(out_buf[0], 2.5f, 1e-5f);   // index 0: w * 0.25
    NNOPS_EXPECT_NEAR(out_buf[1], 5.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 7.5f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[3], 10.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[4], 5.0f, 1e-5f);   // index 1: w * 1.0
    NNOPS_EXPECT_NEAR(out_buf[5], 10.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[6], 15.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[7], 20.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[8], 2.5f, 1e-5f);   // index 0 again
    NNOPS_EXPECT_NEAR(out_buf[9], 5.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[10], 7.5f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[11], 10.0f, 1e-5f);
}

NNOPS_TEST(embed_uint8_per_channel_zp) {
    // [2, 3] uint8, PerChannel (per-row) scale and zero point
    const int64_t V = 2, D = 3;
    uint8_t w_data[] = {10, 20, 30, 100, 150, 200};
    const int64_t w_shape[] = {V, D};

    float scale_data[] = {0.5f, 1.0f};
    int32_t zp_data[] = {10, 100};

    QuantParams qp;
    qp.granularity = QuantGranularity::PerChannel;
    qp.scale_data = scale_data;
    qp.zero_point_data = zp_data;
    qp.num_scales = V;

    TensorView weight(w_shape, DataType::u8, w_data, TensorLayout::Dense, qp);

    int64_t idx_data[] = {0, 1};
    const int64_t idx_shape[] = {2};
    TensorView indices(idx_shape, DataType::s64, idx_data);

    const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
    TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    std::vector<float> out_buf(static_cast<size_t>(2 * D));
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {weight, indices};
    embed(EmbedAttributes{}, output, ins[0], ins[1]);

    NNOPS_EXPECT_NEAR(out_buf[0], 0.0f, 1e-5f);   // index 0: (w - 10) * 0.5
    NNOPS_EXPECT_NEAR(out_buf[1], 5.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 10.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[3], 0.0f, 1e-5f);   // index 1: (w - 100) * 1.0
    NNOPS_EXPECT_NEAR(out_buf[4], 50.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[5], 100.0f, 1e-5f);
}

NNOPS_TEST(embed_int8_output_f16) {
    // Per-token scale, f16 output
    const int64_t V = 2, D = 4;
    int8_t w_data[] = {0, 20, 40, 60, -10, 10, 30, 50};
    const int64_t w_shape[] = {V, D};

    float scale_data[] = {0.1f, 0.1f};
    QuantParams qp;
    qp.granularity = QuantGranularity::PerToken;
    qp.scale_data = scale_data;
    qp.num_scales = V;

    TensorView weight(w_shape, DataType::s8, w_data, TensorLayout::Dense, qp);

    int64_t idx_data[] = {0, 1};
    const int64_t idx_shape[] = {2};
    TensorView indices(idx_shape, DataType::s64, idx_data);


    auto dw = weight.desc();
    auto di = indices.desc();
    const TensorDesc in_arr[] = {dw, di};
    TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);
    // An integer weight reports f32; override the desc to ask for f16
    desc0.dtype = DataType::f16;

    using nnops::backend::cpu::half;
    std::vector<half> out_buf(static_cast<size_t>(2 * D));
    TensorView output = test::make_channel_first(desc0, out_buf.data());

    const TensorView ins[] = {weight, indices};
    embed(EmbedAttributes{}, output, ins[0], ins[1]);

    NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[0]), 0.0f, 1e-3f);   // index 0: w * 0.1
    NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[1]), 2.0f, 1e-3f);
    NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[2]), 4.0f, 1e-3f);
    NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[3]), 6.0f, 1e-3f);
    NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[4]), -1.0f, 1e-3f);   // index 1: w * 0.1
    NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[5]), 1.0f, 1e-3f);
    NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[6]), 3.0f, 1e-3f);
    NNOPS_EXPECT_NEAR(simd::s_load(&out_buf[7]), 5.0f, 1e-3f);
}

NNOPS_TEST(embed_int8_out_of_bounds) {
    // The clamp lives in the int8 path too
    const int64_t V = 3, D = 2;
    int8_t w_data[] = {1, 2, 3, 4, 5, 6};
    const int64_t w_shape[] = {V, D};

    float scale_data[] = {2.0f, 2.0f, 2.0f};
    QuantParams qp;
    qp.granularity = QuantGranularity::PerToken;
    qp.scale_data = scale_data;
    qp.num_scales = V;

    TensorView weight(w_shape, DataType::s8, w_data, TensorLayout::Dense, qp);

    int64_t idx_data[] = {-1, 10};  // clamped to 0 and to V-1 = 2
    const int64_t idx_shape[] = {2};
    TensorView indices(idx_shape, DataType::s64, idx_data);

    const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
    TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);

    std::vector<float> out_buf(static_cast<size_t>(2 * D));
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {weight, indices};
    embed(EmbedAttributes{}, output, ins[0], ins[1]);

    NNOPS_EXPECT_NEAR(out_buf[0], 2.0f, 1e-5f);   // row 0: [1,2] * 2.0
    NNOPS_EXPECT_NEAR(out_buf[1], 4.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 10.0f, 1e-5f);   // row 2: [5,6] * 2.0
    NNOPS_EXPECT_NEAR(out_buf[3], 12.0f, 1e-5f);
}

NNOPS_TEST(embed_int8_uint8_weight) {
    // uint8 weight, per-token scale
    const int64_t V = 2, D = 3;
    uint8_t w_data[] = {0, 128, 255, 50, 100, 200};
    const int64_t w_shape[] = {V, D};

    float scale_data[] = {0.02f, 0.02f};
    QuantParams qp;
    qp.granularity = QuantGranularity::PerToken;
    qp.scale_data = scale_data;
    qp.num_scales = V;

    TensorView weight(w_shape, DataType::u8, w_data, TensorLayout::Dense, qp);

    int64_t idx_data[] = {0, 1};
    const int64_t idx_shape[] = {2};
    TensorView indices(idx_shape, DataType::s64, idx_data);

    const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
    TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);

    std::vector<float> out_buf(static_cast<size_t>(2 * D));
    TensorView output = test::make_channel_first(desc0, out_buf.data());
    const TensorView ins[] = {weight, indices};
    embed(EmbedAttributes{}, output, ins[0], ins[1]);

    NNOPS_EXPECT_NEAR(out_buf[0], 0.0f, 1e-5f);   // index 0: w * 0.02
    NNOPS_EXPECT_NEAR(out_buf[1], 2.56f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[2], 5.1f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[3], 1.0f, 1e-5f);   // index 1: w * 0.02
    NNOPS_EXPECT_NEAR(out_buf[4], 2.0f, 1e-5f);
    NNOPS_EXPECT_NEAR(out_buf[5], 4.0f, 1e-5f);
}

NNOPS_TEST(embed_int8_repeat_agrees) {
    const int64_t V = 2, D = 2;
    int8_t w_data[] = {10, 20, 30, 40};
    const int64_t w_shape[] = {V, D};

    float scale_data[] = {0.1f, 0.1f};
    QuantParams qp;
    qp.granularity = QuantGranularity::PerToken;
    qp.scale_data = scale_data;
    qp.num_scales = V;

    TensorView weight(w_shape, DataType::s8, w_data, TensorLayout::Dense, qp);

    int64_t idx_data[] = {0, 1};
    const int64_t idx_shape[] = {2};
    TensorView indices(idx_shape, DataType::s64, idx_data);

    const TensorDesc in_arr[] = {weight.desc(), indices.desc()};
    TensorDesc desc0;
    embed_output_desc(EmbedAttributes{}, in_arr, desc0);
    std::vector<float> out_class(static_cast<size_t>(desc0.numel()));
    TensorView out1 = test::make_channel_first(desc0, out_class.data());
    const TensorView ins1[] = {weight, indices};
    embed(EmbedAttributes{}, out1, ins1[0], ins1[1]);

    std::vector<float> out_func(static_cast<size_t>(desc0.numel()));
    TensorView out2 = test::make_channel_first(desc0, out_func.data());
    embed(EmbedAttributes{}, out2, ins1[0], ins1[1]);

    for (size_t i = 0; i < out_class.size(); ++i) {
        NNOPS_EXPECT_NEAR(out_class[i], out_func[i], 1e-5f);
    }
}
NNOPS_TEST(embed_block_packed) {
    // Packed q4_0/q4_1/q8_0 tables gather a row of blocks and dequantize to
    // f16 with the same formulas as matmul's block decode.
    const int64_t V = 2, D = 64;  // two 32-value blocks per row
    const int64_t w_shape[] = {V, D};
    const int64_t idx_data[] = {0};
    const int64_t idx_shape[] = {1};

    // q4_0: 18 bytes/block
    std::vector<q4_0_block> q40(static_cast<size_t>(V * (D / 32)));
    std::vector<float> ref40(static_cast<size_t>(V * D));
    for (int64_t v = 0; v < V; ++v) {
        for (int64_t b = 0; b < D / 32; ++b) {
            q4_0_block& blk = q40[static_cast<size_t>(v * 2 + b)];
            blk.d = half_to_bits(float_to_half(0.125f));
            for (int j = 0; j < 16; ++j) {
                const int lo = static_cast<int>((v * 5 + b * 3 + j) % 16);
                const int hi = static_cast<int>((v * 7 + b * 2 + j + 5) % 16);
                blk.qs[j] = static_cast<uint8_t>(lo | (hi << 4));
                ref40[static_cast<size_t>(v * D + b * 32 + j)] = 0.125f * (lo - 8);
                ref40[static_cast<size_t>(v * D + b * 32 + j + 16)] = 0.125f * (hi - 8);
            }
        }
    }
    TensorView w40(w_shape, DataType::q4_0, q40.data());
    TensorView indices(idx_shape, DataType::s64, const_cast<int64_t*>(idx_data));
    const TensorDesc in40[] = {w40.desc(), indices.desc()};
    TensorDesc d40;
    embed_output_desc(EmbedAttributes{}, in40, d40);
    NNOPS_EXPECT_EQ(d40.dtype, DataType::f16);
    std::vector<nnops::backend::cpu::half> out40(static_cast<size_t>(D));
    TensorView o40(d40.dims, DataType::f16, out40.data());
    embed(EmbedAttributes{}, o40, w40, indices);
    for (int64_t d = 0; d < D; ++d) {
        NNOPS_EXPECT_NEAR(simd::s_load(&out40[static_cast<size_t>(d)]),
                          ref40[static_cast<size_t>(d)], 1e-4f);
    }

    // q4_1: 20 bytes/block, value = d*q + m
    std::vector<q4_1_block> q41(static_cast<size_t>(V * (D / 32)));
    std::vector<float> ref41(static_cast<size_t>(V * D));
    for (int64_t v = 0; v < V; ++v) {
        for (int64_t b = 0; b < 2; ++b) {
            q4_1_block& blk = q41[static_cast<size_t>(v * 2 + b)];
            blk.d = half_to_bits(float_to_half(0.25f));
            blk.m = half_to_bits(float_to_half(-1.0f));
            for (int j = 0; j < 16; ++j) {
                const int lo = static_cast<int>((v * 3 + b + j * 2) % 16);
                const int hi = static_cast<int>((v * 9 + b + j + 3) % 16);
                blk.qs[j] = static_cast<uint8_t>(lo | (hi << 4));
                ref41[static_cast<size_t>(v * D + b * 32 + j)] = 0.25f * lo - 1.0f;
                ref41[static_cast<size_t>(v * D + b * 32 + j + 16)] = 0.25f * hi - 1.0f;
            }
        }
    }
    TensorView w41(w_shape, DataType::q4_1, q41.data());
    const TensorDesc in41[] = {w41.desc(), indices.desc()};
    TensorDesc d41;
    embed_output_desc(EmbedAttributes{}, in41, d41);
    std::vector<nnops::backend::cpu::half> out41(static_cast<size_t>(D));
    TensorView o41(d41.dims, DataType::f16, out41.data());
    embed(EmbedAttributes{}, o41, w41, indices);
    for (int64_t d = 0; d < D; ++d) {
        NNOPS_EXPECT_NEAR(simd::s_load(&out41[static_cast<size_t>(d)]),
                          ref41[static_cast<size_t>(d)], 1e-4f);
    }

    // q8_0: 34 bytes/block, value = d*q
    std::vector<q8_0_block> q80(static_cast<size_t>(V * 2));
    std::vector<float> ref80(static_cast<size_t>(V * D));
    for (int64_t v = 0; v < V; ++v) {
        for (int64_t b = 0; b < 2; ++b) {
            q8_0_block& blk = q80[static_cast<size_t>(v * 2 + b)];
            blk.d = half_to_bits(float_to_half(0.0625f));
            for (int j = 0; j < 32; ++j) {
                const int q = static_cast<int>((v * 17 + b * 7 + j * 3) % 255) - 127;
                blk.qs[j] = static_cast<int8_t>(q);
                ref80[static_cast<size_t>(v * D + b * 32 + j)] = 0.0625f * q;
            }
        }
    }
    TensorView w80(w_shape, DataType::q8_0, q80.data());
    const TensorDesc in80[] = {w80.desc(), indices.desc()};
    TensorDesc d80;
    embed_output_desc(EmbedAttributes{}, in80, d80);
    std::vector<nnops::backend::cpu::half> out80(static_cast<size_t>(D));
    TensorView o80(d80.dims, DataType::f16, out80.data());
    embed(EmbedAttributes{}, o80, w80, indices);
    for (int64_t d = 0; d < D; ++d) {
        NNOPS_EXPECT_NEAR(simd::s_load(&out80[static_cast<size_t>(d)]),
                          ref80[static_cast<size_t>(d)], 1e-4f);
    }
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_general_test_embed_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::cg;



// =========================================================================
//  Embed
// =========================================================================

NNOPS_TEST(cuda_embed_fp_and_indices) {
    HostTensor w = cg_rand_t({16, 8}, DataType::f32, false, 149, -1.0f, 1.0f);
    HostTensor idx = cg_int_t({2, 3}, DataType::s64, 151, -2, 20); // clamped
    cg_check(free_op(EmbedAttributes{}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return embed_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return embed(a, o[0], i[0], i[1], c); }), {&w, &idx}, 0.0,
          "embed f32 s64");

    HostTensor hw = cg_rand_t({11, 5}, DataType::f16, false, 157, -1.0f, 1.0f);
    HostTensor i32 = cg_int_t({7}, DataType::s32, 163, 0, 10);
    cg_check(free_op(EmbedAttributes{}, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return embed_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return embed(a, o[0], i[0], i[1], c); }), {&hw, &i32}, 0.0,
          "embed f16 s32");
}


NNOPS_TEST(cuda_embed_int8_per_row) {
    const int64_t V = 12, D = 6;
    HostTensor w8 = cg_int_t({V, D}, DataType::s8, 167, -128, 127);
    std::vector<float> scale(static_cast<size_t>(V));
    std::vector<int32_t> zp(static_cast<size_t>(V));
    XorShift128 rng(173);
    for (int64_t v = 0; v < V; ++v) {
        scale[static_cast<size_t>(v)] = 0.002f + 0.006f * rng.next_float(0.0f, 1.0f);
        zp[static_cast<size_t>(v)] = static_cast<int32_t>(rng.next_u64() % 9) - 4;
    }
    QuantParams qp;
    qp.granularity = QuantGranularity::PerToken;
    qp.scale_data = scale.data();
    qp.zero_point_data = zp.data();
    qp.num_scales = V;

    const int64_t ws[2] = {V, D};
    TensorView wv(std::span<const int64_t>(ws, 2), DataType::s8, w8.bytes.data(),
                  TensorLayout::Dense, qp);

    HostTensor idx = cg_int_t({2, 4}, DataType::s32, 179, 0, V - 1);
    // The device view has to carry the same QuantParams (the backend stages
    // the host arrays), which `to_device` does not copy.
    const int64_t os[3] = {2, 4, D};
    HostTensor out = make_host_zeroed(std::span<const int64_t>(os, 3), DataType::f32, false);

    std::vector<TensorDesc> descs = {wv.desc(), idx.view.desc()};
    TensorDesc embed_out_d;
    if (!is_ok(embed_output_desc(EmbedAttributes{}, descs, embed_out_d))) {
        throw std::runtime_error("embed int8: no output desc");
    }
    const std::vector<TensorDesc> odescs = {embed_out_d};
    std::vector<HostTensor> ref;
    std::vector<HostTensor> got;
    ref.push_back(make_host_zeroed(odescs[0].dims, odescs[0].dtype, false));
    got.push_back(make_host_zeroed(odescs[0].dims, odescs[0].dtype, false));
    std::vector<TensorView> rv = {ref[0].view};
    std::vector<TensorView> gv = {got[0].view};
    if (embed(EmbedAttributes{}, rv[0], wv, idx.view, cpu_context()) != Status::ok) {
        throw std::runtime_error("embed int8: cpu compute failed");
    }

    DeviceTensor dw = to_device(w8);
    dw.view = TensorView(std::span<const int64_t>(ws, 2), DataType::s8, dw.buf.data(),
                         TensorLayout::Dense, qp);
    DeviceTensor di = to_device(idx);
    DeviceTensor dout = alloc_like(gv[0], got[0]);
    std::vector<TensorView> dv = {dw.view, di.view};
    std::vector<TensorView> do_views = {dout.view};
    const Status st = embed(EmbedAttributes{}, do_views[0], dv[0], dv[1], cuda_context());
    if (st != Status::ok) {
        throw std::runtime_error(std::string("embed int8: cuda compute returned ") +
                                 to_string(st));
    }
    CudaBuffer::sync();
    from_device(dout, got[0]);
    cg_expect_close_any(got[0], ref[0], 1e-6, "embed s8 per-row dequant");
    (void)out;
}

}  // namespace cuda_merged_general_test_embed_cpp
#endif  // NNOPS_HAS_CUDA
