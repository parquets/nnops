/// @file test_split.cpp
/// @brief Split tests — explicit lengths, an even split, a negative axis, and
/// the rejection of lengths that do not cover the axis.
///
/// Every output is a contiguous region of the input along `axis`, so the sums of
/// the slice lengths must equal the axis extent. With `split` empty the axis is
/// divided evenly across num_outputs.

#include "nnops/ops/split.hpp"
#include "common/test_harness.hpp"
#include "common/test_helpers.hpp"
#include "nnops/detail/simd/simd.hpp"
#include "ops/validate_api.hpp"

#include <vector>
#include "nnops/ops/concat.hpp"
#include "nnops/ops/pad.hpp"
#include "nnops/ops/permute.hpp"
#include "nnops/ops/slice.hpp"
#include "nnops/ops/tile.hpp"
#include "common/cuda_test_helper.hpp"
#include <span>
#include <utility>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_move_helpers.hpp"

using namespace nnops;

NNOPS_TEST(split_explicit_lengths) {
    float data[] = {0, 1, 2, 3, 4, 5, 6, 7};
    const int64_t shape[] = {2, 4};
    TensorView in(shape, DataType::f32, data);

    SplitAttributes attrs;
    attrs.axis = 1;
    attrs.split = {1, 3};

    const TensorDesc in_arr[] = {in.desc()};
    std::vector<TensorDesc> descs(static_cast<size_t>(attrs.output_count()));
    NNOPS_EXPECT_TRUE(is_ok(split_output_desc(attrs, in_arr, descs)));
    NNOPS_EXPECT_EQ(descs.size(), 2u);
    NNOPS_EXPECT_EQ(descs[0].dims[1], 1);
    NNOPS_EXPECT_EQ(descs[1].dims[1], 3);

    std::vector<float> b0(static_cast<size_t>(descs[0].numel()));
    std::vector<float> b1(static_cast<size_t>(descs[1].numel()));
    TensorView outs[] = {test::make_channel_first(descs[0], b0.data()),
                         test::make_channel_first(descs[1], b1.data())};
    const TensorView ins[] = {in};
    NNOPS_EXPECT_TRUE(split(attrs, std::span<TensorView>(outs), ins[0]) == Status::ok);

    NNOPS_EXPECT_NEAR(b0[0], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(b0[1], 4.0f, 1e-6f);
    const float want1[6] = {1, 2, 3, 5, 6, 7};
    for (int i = 0; i < 6; ++i) { NNOPS_EXPECT_NEAR(b1[i], want1[i], 1e-6f); }
}

NNOPS_TEST(split_even_and_negative_axis) {
    float data[] = {0, 1, 2, 3, 4, 5};
    const int64_t shape[] = {2, 3};
    TensorView in(shape, DataType::f32, data);

    SplitAttributes attrs;
    attrs.axis = -1;
    attrs.num_outputs = 3;

    const TensorDesc in_arr[] = {in.desc()};
    std::vector<TensorDesc> descs(static_cast<size_t>(attrs.output_count()));
    NNOPS_EXPECT_TRUE(is_ok(split_output_desc(attrs, in_arr, descs)));
    NNOPS_EXPECT_EQ(descs.size(), 3u);
    for (const auto& d : descs) { NNOPS_EXPECT_EQ(d.dims[1], 1); }

    std::vector<float> b[3];
    TensorView outs[3];
    for (int j = 0; j < 3; ++j) {
        b[j].assign(static_cast<size_t>(descs[j].numel()), -1.0f);
        outs[j] = test::make_channel_first(descs[j], b[j].data());
    }
    const TensorView ins[] = {in};
    NNOPS_EXPECT_TRUE(split(attrs, std::span<TensorView>(outs, 3), ins[0]) == Status::ok);

    const float want[3][2] = {{0, 3}, {1, 4}, {2, 5}};
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 2; ++i) {
            NNOPS_EXPECT_NEAR(b[j][i], want[j][i], 1e-6f);
        }
    }
}

NNOPS_TEST(split_f16_exact) {
    using nnops::backend::cpu::half;
    using nnops::backend::cpu::half_to_bits;
    half data[4];
    const float vals[4] = {0.5f, -1.25f, 3.0f, 42.0f};
    for (int i = 0; i < 4; ++i) { simd::s_store(&data[i], vals[i]); }

    const int64_t shape[] = {4};
    TensorView in(shape, DataType::f16, data);

    SplitAttributes attrs;
    attrs.axis = 0;
    attrs.split = {2, 2};

    const TensorDesc in_arr[] = {in.desc()};
    std::vector<TensorDesc> descs(static_cast<size_t>(attrs.output_count()));
    NNOPS_EXPECT_TRUE(is_ok(split_output_desc(attrs, in_arr, descs)));

    half b0[2], b1[2];
    TensorView outs[] = {test::make_channel_first(descs[0], b0),
                         test::make_channel_first(descs[1], b1)};
    const TensorView ins[] = {in};
    NNOPS_EXPECT_TRUE(split(attrs, std::span<TensorView>(outs), ins[0]) == Status::ok);

    NNOPS_EXPECT_EQ(half_to_bits(b0[0]), half_to_bits(data[0]));
    NNOPS_EXPECT_EQ(half_to_bits(b0[1]), half_to_bits(data[1]));
    NNOPS_EXPECT_EQ(half_to_bits(b1[0]), half_to_bits(data[2]));
    NNOPS_EXPECT_EQ(half_to_bits(b1[1]), half_to_bits(data[3]));
}

NNOPS_TEST(split_rejects_bad_lengths) {
    float data[] = {0, 1, 2, 3, 4, 5};
    const int64_t shape[] = {2, 3};
    TensorView in(shape, DataType::f32, data);
    const TensorDesc in_arr[] = {in.desc()};

    {
        SplitAttributes attrs;
        attrs.axis = 1;
        attrs.split = {1, 1};  // sums to 2, the axis is 3
            std::vector<TensorDesc> descs(static_cast<size_t>(attrs.output_count()));
    NNOPS_EXPECT_TRUE(is_ok(split_output_desc(attrs, in_arr, descs)));
        NNOPS_EXPECT_TRUE(split_validate(attrs, in_arr, descs) == Status::invalid_argument);
    }
    {
        SplitAttributes attrs;
        attrs.axis = 1;
        attrs.num_outputs = 2;  // 3 does not divide evenly
            std::vector<TensorDesc> descs(static_cast<size_t>(attrs.output_count()));
    NNOPS_EXPECT_TRUE(is_ok(split_output_desc(attrs, in_arr, descs)));
        NNOPS_EXPECT_TRUE(split_validate(attrs, in_arr, descs) == Status::invalid_argument);
    }
}
#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_move_test_split_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::mv;



NNOPS_TEST(cuda_split_int_dtypes) {
    for (DataType dt : {DataType::s8, DataType::u8, DataType::s32, DataType::s64}) {
        HostTensor a = mv_raw({5, 4}, dt);
        const HostTensor in[] = {std::move(a)};
        run_op_both([] {
            SplitAttributes attrs;
            attrs.axis = 0;
            attrs.split = {2, 3};
            return free_op_variadic(
                attrs,
                [](const SplitAttributes& a, std::span<const TensorDesc> d) {
                    std::vector<TensorDesc> outs(static_cast<size_t>(a.output_count()));
                    return is_ok(split_output_desc(a, d, outs)) ? outs
                                                                    : std::vector<TensorDesc>{};
                },
                [](auto& a, auto o, auto i, auto& c) { return split(a, o, i[0], c); });
        }(), std::span<const HostTensor>(in), "cuda_split_int");
    }
    {
        HostTensor a = mv_raw({2, 6}, DataType::s64);
        const HostTensor in[] = {std::move(a)};
        run_op_both([] {
            SplitAttributes attrs;
            attrs.axis = -1;
            attrs.split = {1, 2, 3};
            return free_op_variadic(
                attrs,
                [](const SplitAttributes& a, std::span<const TensorDesc> d) {
                    std::vector<TensorDesc> outs(static_cast<size_t>(a.output_count()));
                    return is_ok(split_output_desc(a, d, outs)) ? outs
                                                                    : std::vector<TensorDesc>{};
                },
                [](auto& a, auto o, auto i, auto& c) { return split(a, o, i[0], c); });
        }(), std::span<const HostTensor>(in), "cuda_split_int_last_axis");
    }
}


NNOPS_TEST(cuda_split_axis0) {
    HostTensor a = mv_rnd({5, 4});
    const HostTensor in[] = {std::move(a)};
    run_op_both([] {
        SplitAttributes attrs;
        attrs.axis = 0;
        attrs.split = {2, 3};
        return free_op_variadic(
            attrs,
            [](const SplitAttributes& a, std::span<const TensorDesc> d) {
                std::vector<TensorDesc> outs(static_cast<size_t>(a.output_count()));
                return is_ok(split_output_desc(a, d, outs)) ? outs
                                                                : std::vector<TensorDesc>{};
            },
            [](auto& a, auto o, auto i, auto& c) { return split(a, o, i[0], c); });
    }(), std::span<const HostTensor>(in), "cuda_split_axis0");
}


NNOPS_TEST(cuda_split_equal_and_negative_axis) {
    HostTensor a = mv_rnd({2, 6}, DataType::f16);
    const HostTensor in[] = {std::move(a)};
    run_op_both([] {
        SplitAttributes attrs;
        attrs.axis = 1;
        attrs.split = {1, 2, 3};
        return free_op_variadic(
            attrs,
            [](const SplitAttributes& a, std::span<const TensorDesc> d) {
                std::vector<TensorDesc> outs(static_cast<size_t>(a.output_count()));
                return is_ok(split_output_desc(a, d, outs)) ? outs
                                                                : std::vector<TensorDesc>{};
            },
            [](auto& a, auto o, auto i, auto& c) { return split(a, o, i[0], c); });
    }(), std::span<const HostTensor>(in), "cuda_split_axis1");

    run_op_both([] {
        SplitAttributes attrs;
        attrs.axis = -1;
        attrs.num_outputs = 2;
        return free_op_variadic(
            attrs,
            [](const SplitAttributes& a, std::span<const TensorDesc> d) {
                std::vector<TensorDesc> outs(static_cast<size_t>(a.output_count()));
                return is_ok(split_output_desc(a, d, outs)) ? outs
                                                                : std::vector<TensorDesc>{};
            },
            [](auto& a, auto o, auto i, auto& c) { return split(a, o, i[0], c); });
    }(), std::span<const HostTensor>(in), "cuda_split_equal");
}

}  // namespace cuda_merged_move_test_split_cpp
#endif  // NNOPS_HAS_CUDA
