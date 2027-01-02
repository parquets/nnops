/// Unit tests for CumSum (CPU and CUDA): inclusive/exclusive, reverse, and a scan over a
/// middle axis. Each case asks cumsum_output_desc() for the shape, allocates the
/// caller-owned output and runs cumsum().

#include "nnops/ops/cumsum.hpp"
#include "common/test_harness.hpp"
#include "common/random_tensor.hpp"
#include "common/test_helpers.hpp"

#include <vector>
#include "nnops/nnops.hpp"
#include "nnops/ops/cast.hpp"   // not in the umbrella header
#include "nnops/ops/cumsum.hpp" // ditto
#include "nnops/ops/reduce.hpp"
#include "nnops/ops/softmax.hpp"
#include "nnops/ops/topk.hpp"
#include "nnops/ops/pool1d.hpp" // not in the umbrella header
#include "common/cuda_test_helper.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include "common/cuda_test_helper.hpp"
#include "common/cuda_general_helpers.hpp"

using namespace nnops;

NNOPS_TEST(cumsum_1d_inclusive) {
    const int64_t shape[] = {5};
    float in_data[]  = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    float out_data[5] = {};

    TensorView input(shape, DataType::f32, in_data);

    CumSumAttributes attrs;
    auto d = input.desc();
    const TensorDesc desc_arr[] = {d};
    TensorDesc desc0;
    cumsum_output_desc(attrs, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, int64_t(1));
    NNOPS_EXPECT_EQ(desc0.dims[0], int64_t(5));
    NNOPS_EXPECT_EQ(static_cast<int>(desc0.layout), static_cast<int>(TensorLayout::Dense));
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    auto out = test::make_channel_first(desc0, out_data);

    const TensorView ins[] = {input};
    cumsum(attrs, out, ins[0]);

    NNOPS_EXPECT_NEAR(out_data[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[1], 3.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[2], 6.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[3], 10.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[4], 15.0f, 1e-6f);
}

NNOPS_TEST(cumsum_1d_exclusive) {
    const int64_t shape[] = {4};
    float in_data[]  = {2.0f, 4.0f, 6.0f, 8.0f};
    float out_data[4] = {};

    TensorView input(shape, DataType::f32, in_data);

    CumSumAttributes attrs;
    attrs.exclusive = true;

    auto d = input.desc();
    const TensorDesc desc_arr[] = {d};
    TensorDesc desc0;
    cumsum_output_desc(attrs, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, int64_t(1));
    NNOPS_EXPECT_EQ(desc0.dims[0], int64_t(4));
    NNOPS_EXPECT_EQ(static_cast<int>(desc0.layout), static_cast<int>(TensorLayout::Dense));
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    auto out = test::make_channel_first(desc0, out_data);

    const TensorView ins[] = {input};
    cumsum(attrs, out, ins[0]);

    NNOPS_EXPECT_NEAR(out_data[0], 0.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[1], 2.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[2], 6.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[3], 12.0f, 1e-6f);
}

NNOPS_TEST(cumsum_1d_reverse) {
    const int64_t shape[] = {4};
    float in_data[]  = {1.0f, 2.0f, 3.0f, 4.0f};
    float out_data[4] = {};

    TensorView input(shape, DataType::f32, in_data);

    CumSumAttributes attrs;
    attrs.reverse = true;

    auto d = input.desc();
    const TensorDesc desc_arr[] = {d};
    TensorDesc desc0;
    cumsum_output_desc(attrs, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, int64_t(1));
    NNOPS_EXPECT_EQ(desc0.dims[0], int64_t(4));
    NNOPS_EXPECT_EQ(static_cast<int>(desc0.layout), static_cast<int>(TensorLayout::Dense));
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    auto out = test::make_channel_first(desc0, out_data);

    const TensorView ins[] = {input};
    cumsum(attrs, out, ins[0]);

    NNOPS_EXPECT_NEAR(out_data[0], 10.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[1], 9.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[2], 7.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[3], 4.0f, 1e-6f);
}

NNOPS_TEST(cumsum_2d_axis_1) {
    const int64_t shape[] = {2, 3};
    float in_data[]  = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    float out_data[6] = {};

    TensorView input(shape, DataType::f32, in_data);

    CumSumAttributes attrs;
    attrs.axis = 1;

    auto d = input.desc();
    const TensorDesc desc_arr[] = {d};
    TensorDesc desc0;
    cumsum_output_desc(attrs, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, int64_t(2));
    NNOPS_EXPECT_EQ(desc0.dims[0], int64_t(2));
    NNOPS_EXPECT_EQ(desc0.dims[1], int64_t(3));
    NNOPS_EXPECT_EQ(static_cast<int>(desc0.layout), static_cast<int>(TensorLayout::Dense));
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    auto out = test::make_channel_first(desc0, out_data);

    const TensorView ins[] = {input};
    cumsum(attrs, out, ins[0]);

    NNOPS_EXPECT_NEAR(out_data[0], 1.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[1], 3.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[2], 6.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[3], 4.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[4], 9.0f, 1e-6f);
    NNOPS_EXPECT_NEAR(out_data[5], 15.0f, 1e-6f);
}

NNOPS_TEST(cumsum_random) {
    auto [in_vec, input] = test::make_random_tensor({3, 10}, -1.0f, 1.0f);

    CumSumAttributes attrs;
    attrs.axis = 1;

    auto d = input.desc();
    const TensorDesc desc_arr[] = {d};
    TensorDesc desc0;
    cumsum_output_desc(attrs, desc_arr, desc0);

    NNOPS_EXPECT_EQ(desc0.rank, int64_t(2));
    NNOPS_EXPECT_EQ(desc0.dims[0], int64_t(3));
    NNOPS_EXPECT_EQ(desc0.dims[1], int64_t(10));
    NNOPS_EXPECT_EQ(static_cast<int>(desc0.layout), static_cast<int>(TensorLayout::Dense));
    NNOPS_EXPECT_EQ(desc0.dtype, DataType::f32);

    std::vector<float> out_buf(static_cast<size_t>(desc0.numel()));
    auto out = test::make_channel_first(desc0, out_buf.data());

    const TensorView ins[] = {input};
    cumsum(attrs, out, ins[0]);

    for (int r = 0; r < 3; ++r) {
        NNOPS_EXPECT_NEAR(out_buf[r * 10], in_vec[r * 10], 1e-5f);
        for (int c = 1; c < 10; ++c) {
            float diff = out_buf[r * 10 + c] - out_buf[r * 10 + c - 1];
            NNOPS_EXPECT_NEAR(diff, in_vec[r * 10 + c], 1e-5f);
        }
    }
}

/// A rank-3 scan over the middle axis: the lower dims are independent lanes, so
/// each carries its own running sum. A single shared sum walks the row instead
/// and only agrees when the axis is the last one.
NNOPS_TEST(cumsum_3d_axis_1) {
    auto [in_vec, input] = test::make_random_tensor({2, 4, 3}, -1.0f, 1.0f);

    for (bool reverse : {false, true}) {
        CumSumAttributes attrs;
        attrs.axis = 1;
        attrs.reverse = reverse;
    
        auto d = input.desc();
        const TensorDesc desc_arr[] = {d};
        TensorDesc desc0;
        cumsum_output_desc(attrs, desc_arr, desc0);

        std::vector<float> out_buf(static_cast<size_t>(desc0.numel()));
        auto out = test::make_channel_first(desc0, out_buf.data());

        const TensorView ins[] = {input};
        cumsum(attrs, out, ins[0]);

        for (int n = 0; n < 2; ++n) {
            for (int s = 0; s < 3; ++s) {
                const int k_first = reverse ? 3 : 0;
                const int k_step = reverse ? -1 : 1;
                float running = 0.0f;
                for (int k = k_first; k >= 0 && k < 4; k += k_step) {
                    running += in_vec[static_cast<size_t>((n * 4 + k) * 3 + s)];
                    NNOPS_EXPECT_NEAR(out_buf[static_cast<size_t>((n * 4 + k) * 3 + s)],
                                      running, 1e-5f);
                }
            }
        }
    }
}
// Both vectorized exact-order layouts: an innermost-axis scan over enough rows
// to take the lockstep path, and a middle-axis scan whose lower extent crosses a
// full 64-lane chunk and leaves a scalar tail.
NNOPS_TEST(cumsum_vector_paths) {
    const auto check = [](const std::vector<float>& in_vec, const std::vector<int64_t>& shape,
                          int64_t axis, bool reverse, bool exclusive) {
        TensorView input(std::span<const int64_t>(shape.data(), shape.size()), DataType::f32,
                         const_cast<float*>(in_vec.data()));
        CumSumAttributes attrs;
        attrs.axis = axis;
        attrs.reverse = reverse;
        attrs.exclusive = exclusive;
        const TensorDesc d = input.desc();
        const TensorDesc desc_arr[] = {d};
        TensorDesc desc0;
        cumsum_output_desc(attrs, desc_arr, desc0);
        std::vector<float> out(static_cast<size_t>(desc0.numel()), 0.0f);
        TensorView out_view(std::span<const int64_t>(desc0.dims.data(), desc0.rank),
                            desc0.dtype, out.data());
        const TensorView ins[] = {input};
        NNOPS_EXPECT_EQ(cumsum(attrs, out_view, ins[0]), Status::ok);

        const int64_t rank = static_cast<int64_t>(shape.size());
        const int64_t dim = shape[static_cast<size_t>(axis)];
        int64_t upper = 1, lower = 1;
        for (int64_t i = 0; i < axis; ++i) upper *= shape[static_cast<size_t>(i)];
        for (int64_t i = axis + 1; i < rank; ++i) lower *= shape[static_cast<size_t>(i)];
        // Logical row-major strides of the dense tensor.
        std::vector<int64_t> stride(static_cast<size_t>(rank), 1);
        for (int64_t i = rank - 2; i >= 0; --i) {
            stride[static_cast<size_t>(i)] =
                stride[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
        }
        const auto off = [&](int64_t u, int64_t k, int64_t l) {
            // Decompose u over axes < axis and l over axes > axis.
            int64_t base = 0;
            int64_t rem = u;
            for (int64_t i = axis - 1; i >= 0; --i) {
                const int64_t n = shape[static_cast<size_t>(i)];
                base += (rem % n) * stride[static_cast<size_t>(i)];
                rem /= n;
            }
            base += k * stride[static_cast<size_t>(axis)];
            int64_t lrem = l;
            for (int64_t i = rank - 1; i > axis; --i) {
                const int64_t n = shape[static_cast<size_t>(i)];
                base += (lrem % n) * stride[static_cast<size_t>(i)];
                lrem /= n;
            }
            return base;
        };
        for (int64_t u = 0; u < upper; ++u) {
            for (int64_t l = 0; l < lower; ++l) {
                float running = 0.0f;
                const int64_t k0 = reverse ? dim - 1 : 0;
                const int64_t step = reverse ? -1 : 1;
                for (int64_t k = k0; k >= 0 && k < dim; k += step) {
                    const int64_t o = off(u, k, l);
                    if (exclusive) {
                        NNOPS_EXPECT_NEAR(out[static_cast<size_t>(o)], running, 1e-4f);
                    }
                    running += in_vec[static_cast<size_t>(o)];
                    if (!exclusive) {
                        NNOPS_EXPECT_NEAR(out[static_cast<size_t>(o)], running, 1e-4f);
                    }
                }
            }
        }
    };

    auto [lock_in, _a] = test::make_random_tensor({6, 129}, -1.0f, 1.0f, 71);
    check(lock_in, {6, 129}, 1, false, false);
    check(lock_in, {6, 129}, 1, true, true);

    auto [lane_in, _b] = test::make_random_tensor({2, 5, 70}, -1.0f, 1.0f, 72);
    check(lane_in, {2, 5, 70}, 1, false, true);
    check(lane_in, {2, 5, 70}, 1, true, false);
}

#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_general_test_cumsum_cpp {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::cg;



NNOPS_TEST(cuda_cumsum_modes) {
    for (int64_t axis : {0, 1}) {
        for (bool reverse : {false, true}) {
            for (bool exclusive : {false, true}) {
                HostTensor a = make_host_random(std::vector<int64_t>{17, 13}, DataType::f32, false, 331,
                                                -1.0f, 1.0f);
                CumSumAttributes attrs;
                attrs.axis = axis;
                attrs.reverse = reverse;
                attrs.exclusive = exclusive;
                cg_check(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return cumsum_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return cumsum(a, o[0], i[0], c); }), {&a}, 4e-5,
                      "cumsum");
            }
        }
    }
    // A row wider than one block chunk, so the chunk prefix and its boundary
    // are what the scan has to get right; the block scan reorders the addition,
    // so the budget is the reassociation error, not bit identity.
    HostTensor big = make_host_random(std::vector<int64_t>{3, 600}, DataType::f32, false, 333,
                                      -1.0f, 1.0f);
    for (bool reverse : {false, true}) {
        for (bool exclusive : {false, true}) {
            CumSumAttributes attrs;
            attrs.axis = 1;
            attrs.reverse = reverse;
            attrs.exclusive = exclusive;
            cg_check(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return cumsum_output_desc(at, d, o); },
                [](auto& a, auto o, auto i, auto& c) { return cumsum(a, o[0], i[0], c); }), {&big}, 1e-3,
                  "cumsum long row");
        }
    }
}

}  // namespace cuda_merged_general_test_cumsum_cpp
#endif  // NNOPS_HAS_CUDA


#ifdef NNOPS_HAS_CUDA
namespace cuda_merged_general_test_cumsum_pitch {
using namespace nnops;
using namespace nnops::test;
using namespace nnops::test::cg;

NNOPS_TEST(cuda_cumsum_pitched_and_non_adjacent) {
    // A pitched row on axis 1: the outer slice strides and the input/output
    // axis strides all differ, and both backends must walk their own.
    {
        HostTensor a = make_host_random(std::vector<int64_t>{4, 5, 6}, DataType::f32, true, 341,
                                        -1.0f, 1.0f, TensorLayout::Dense);
        for (int64_t axis : {int64_t{1}, int64_t{2}}) {
            for (bool rev : {false, true}) {
                CumSumAttributes attrs;
                attrs.axis = axis;
                attrs.reverse = rev;
                cg_check(free_op(attrs, [](const auto& at, std::span<const TensorDesc> d, TensorDesc& o) { return cumsum_output_desc(at, d, o); },
                    [](auto& a, auto o, auto i, auto& c) { return cumsum(a, o[0], i[0], c); }), {&a}, 4e-4,
                      "cumsum pitched");
            }
        }
    }
    // Axis 0 over pitched rows has a non-adjacent lower axis: both refuse.
    {
        HostTensor a = make_host_random(std::vector<int64_t>{2, 4, 5}, DataType::f32, true, 343,
                                        -1.0f, 1.0f, TensorLayout::Dense);
        const std::vector<int64_t> shape = {2, 4, 5};
        HostTensor out = make_host_zeroed(shape, DataType::f32, true, TensorLayout::Dense);
        CumSumAttributes attrs;
        attrs.axis = 0;
        TensorView ov = out.view;
        const TensorView ins[] = {a.view};
        NNOPS_EXPECT_EQ(cumsum(attrs, ov, ins[0]), Status::unsupported);
        NNOPS_EXPECT_EQ(cumsum(attrs, ov, ins[0], cuda_context()), Status::unsupported);
    }
}

}  // namespace cuda_merged_general_test_cumsum_pitch
#endif
